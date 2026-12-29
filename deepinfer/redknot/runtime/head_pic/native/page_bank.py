"""Leased KV pages plus native context segments, without dense bank copies.

Reused pages carry actual handles and position provenance. Unreused native
context stays in explicit segments. The attention operator combines segment
partials with one bank denominator; it never concatenates a complete KV bank.
"""
from contextlib import ExitStack
from dataclasses import asdict
from ..model import digest
from .index_map import normalize_native_indices
from .split_attention import BankInput, BankSegment, SegmentedBankInput
from .position import validate_position_resolution


class PageBankProvider:
    def __init__(self, store, leases_by_rank, layouts, inputs, *, unpackers=None,
                 fresh_component=None, position_correctors=None, position_resolver=None):
        self.store, self.leases, self.layouts = store, dict(leases_by_rank), dict(layouts)
        self.inputs, self.unpackers = dict(inputs), dict(unpackers or {})
        self.fresh_component = fresh_component
        self.position_correctors = dict(position_correctors or {})
        self.position_resolver = position_resolver
        self.stack, self.borrowed, self.cached = ExitStack(), {}, {}
        self.closed = False

    def _page(self, rows, spec, source, key):
        import torch
        unpacker=self.unpackers.get(spec.name)
        if unpacker is not None:
            kv,unpack=unpacker(rows,spec,source)
            if not isinstance(unpack,dict) or unpack.get('actual_native_unpack') is not True:
                raise ValueError('Actual native unpack completion required')
        else:
            if not rows.is_floating_point() or spec.position_policy not in ('already_positioned_unpacked','fixture_already_positioned'):
                raise ValueError('Packed KV requires the authoritative native unpacker')
            kv=rows[:,None,:];unpack=dict(kind='already_positioned_unpacked',actual_native_unpack=False)
        if (not isinstance(kv,torch.Tensor) or kv.ndim!=3 or kv.shape[:2]!=(rows.shape[0],1)
                or not kv.is_floating_point() or kv.device!=rows.device):
            raise ValueError('Unpacker must preserve exact page rows and physical KV group')
        corrector=self.position_correctors.get(spec.name)
        if self.position_resolver is not None:
            kv,position=self.position_resolver(kv,spec,source,(key,))
            validate_position_resolution(source,(key,),position)
        elif corrector is not None:
            kv,position=corrector(kv,spec,source)
            if position.get('actual_position_correction') is not True:
                raise ValueError('Actual request-position transform receipt required')
        else:
            if spec.position_policy not in ('already_positioned_unpacked','fixture_already_positioned') or key.variant_id!=source['request_variant_id']:
                raise ValueError('No native position resolver or exact positioned variant')
            position=dict(kind='exact_request_positioned_variant',request_variant_id=source['request_variant_id'])
        if (not isinstance(kv,torch.Tensor) or kv.ndim!=3 or kv.shape[:2]!=(rows.shape[0],1)
                or not kv.is_floating_point() or kv.device!=rows.device):
            raise ValueError('Position transform changed authoritative page geometry')
        return kv,unpack,position

    def __call__(self, batch):
        import torch
        if self.closed:raise RuntimeError('Page provider has closed its native borrow scope')
        if batch['mode']=='compute':
            if self.fresh_component is None:raise ValueError('Fresh native component producer is missing')
            value=self.fresh_component(batch)
            if value.provenance.get('source')!='fresh_component':raise ValueError('Fresh producer provenance required')
            return value
        rank,layer,bank=batch['rank'],batch['layer'],batch['bank']
        identity=(rank,layer,bank,batch['token_start'],batch['token_end'],tuple(batch.get('required_pages',())),tuple(batch.get('work_ids',())))
        if identity in self.cached:return self.cached[identity]
        lease=self.leases[rank]
        if rank not in self.borrowed:self.borrowed[rank]=self.stack.enter_context(self.store.borrow(lease))
        source=self.inputs[(layer,bank,batch['token_start'],batch['token_end'])]
        if 'variants' in source:
            signature=digest([asdict(k) for k in sorted(batch.get('required_pages',()))])
            source=source['variants'].get(signature)
            if source is None:raise ValueError('No native bank descriptor for this exact head KV variant')
        layout=self.layouts[layer]
        specs=[s for s in layout.components if s.bank==bank and s.kind in ('kv','latent')]
        if len(specs)!=1:raise ValueError('Exactly one actual KV representation per native bank required')
        spec=specs[0];keys=tuple(source['page_keys']);required=tuple(batch.get('required_pages',()))
        if not keys or len(set(keys))!=len(keys) or not required:
            raise ValueError('Unique producer page order and actual work dependencies required')
        direct={k for k in required if k.component==spec.name}
        if set(keys)!=direct or set(required)-direct:
            raise ValueError('Bank pages must match this batch, including explicitly consumed dependencies')
        geometry=source.get('index_geometry',{});order_sha=digest([asdict(k) for k in keys])
        if geometry.get('page_order_sha256')!=order_sha or not geometry.get('mapping_evidence_ref'):
            raise ValueError('Exact physical page order and native index evidence required')
        if not source.get('request_variant_id'):raise ValueError('Target position variant required')
        paged={};page_receipts=[];handles=[];workspace={}
        for key in keys:
            if (key not in self.borrowed[rank] or key.component!=spec.name
                    or key.layer!=(layer if spec.source_layer is None else spec.source_layer)):
                raise ValueError('Page is outside the actual work lease/producer layer')
            rows=self.borrowed[rank][key]
            page_source=dict(source,page_keys=(key,))
            if 'position_bindings' in source:
                page_source['position_bindings']=tuple(p for p in source['position_bindings'] if p.page_key==key)
            if 'page_positions' in source:page_source['page_positions']={key:source['page_positions'][key]}
            kv,unpack,position=self._page(rows,spec,page_source,key);paged[key]=kv
            handles.append(self.store.allocator.lookup(rank,key).backend_handle)
            workspace[kv.untyped_storage().data_ptr()]=kv.untyped_storage().nbytes() if kv.untyped_storage().data_ptr()!=rows.untyped_storage().data_ptr() else 0
            page_receipts.append(dict(key=asdict(key),unpack_receipt=unpack,position_receipt=position))
        description=source.get('segments')
        if description is not None and (not description or source.get('complete_native_bank') is not True or not source.get('native_bank_evidence')):
            raise ValueError('Segment assembly requires complete native-bank provenance')
        description=description or tuple(dict(kind='pages',page_keys=(k,)) for k in keys)
        segments=[];assembly=[];used=set();cursor=0;native_bytes=0
        for item in description:
            kind=item.get('kind')
            if kind=='pages':
                selected=tuple(item.get('page_keys',()))
                if not selected or any(k not in paged for k in selected):raise ValueError('Assembly page outside actual reused dependencies')
                for key in selected:
                    kv=paged[key];end=cursor+kv.shape[0]
                    proof=dict(kind='page',key=asdict(key),rows=kv.shape[0])
                    segments.append(BankSegment(kv,kv,cursor,end,proof));assembly.append(proof);cursor=end;used.add(key)
            elif kind in ('native','native_packed'):
                if (not item.get('producer_event_ref') or item.get('position_variant')!=source['request_variant_id']):
                    raise ValueError('Native segment needs current producer and target-position evidence')
                if kind=='native_packed':
                    rows=item.get('rows');unpacker=self.unpackers.get(spec.name)
                    if unpacker is None:raise ValueError('Packed native segment requires native unpacker')
                    kv,unpack=unpacker(rows,spec,dict(source,**item,page_keys=()))
                    if unpack.get('actual_native_unpack') is not True:raise ValueError('Packed native segment was not unpacked')
                    workspace[kv.untyped_storage().data_ptr()]=kv.untyped_storage().nbytes()
                else:kv=item.get('kv')
                sample=next(iter(paged.values()))
                if (not isinstance(kv,torch.Tensor) or kv.ndim!=3 or kv.shape[1:]!=sample.shape[1:]
                        or kv.device!=sample.device or not kv.is_floating_point()):
                    raise ValueError('Native context segment has different actual KV geometry/device')
                end=cursor+kv.shape[0];nbytes=kv.numel()*kv.element_size();native_bytes+=nbytes
                proof=dict(kind=kind,rows=kv.shape[0],native_input_bytes=nbytes,producer_event_ref=item['producer_event_ref'],position_variant=item['position_variant'])
                segments.append(BankSegment(kv,kv,cursor,end,proof));assembly.append(proof);cursor=end
            else:raise ValueError('Unknown full-bank segment kind')
        if used!=set(keys):raise ValueError('Assembly did not consume all declared reuse pages')
        if geometry.get('assembled_rows')!=cursor:raise ValueError('Complete segmented bank rows differ from native indices')
        indices=source['indices']
        if geometry.get('coordinate_system')=='native_bank_rows':
            indices,index_receipt=normalize_native_indices(indices,native_capacity_rows=geometry['native_capacity_rows'],assembled_rows=cursor,native_to_assembled=geometry['native_to_assembled'],phase=geometry['phase'],evidence_ref=geometry['mapping_evidence_ref'])
        elif geometry.get('coordinate_system')=='assembled_page_rows':
            from .accel_backend import allow_sync
            with allow_sync():
                oob = bool(((indices < -1)|(indices>=cursor)).any().item())
            if oob:raise ValueError('Indices outside complete bank rows')
            index_receipt=dict(geometry)
        else:raise ValueError('Explicit native-to-assembled index coordinates required')
        proof=dict(source='tensor_pages',physical_page_handles=handles,
            physical_pages=[dict(key=asdict(k),handle=h) for k,h in zip(keys,handles)],
            exact_current_work_ids=list(batch['work_ids']),assembled_page_order_sha256=order_sha,
            index_geometry=index_receipt,physical_page_count=len(keys),physical_nbytes=sum(spec.nbytes(k) for k in keys),
            actual_page_data_consumed=True,page_materialization_receipts=page_receipts,
            canonical_pages_mutated=False,transient_workspace_peak_bytes=sum(workspace.values()),
            persistent_page_bytes=sum(spec.nbytes(k) for k in keys),original_bank=bank,physical_head_groups=1,
            borrowed_live_lease_id=lease.lease_id,complete_native_bank=source.get('complete_native_bank',False),
            native_bank_evidence=source.get('native_bank_evidence'),complete_bank_rows=cursor,
            paged_rows=sum(v.shape[0] for v in paged.values()),nonreused_native_KV_input_bytes=native_bytes,
            native_bank_assembly=assembly,KV_concatenation_bytes=0)
        if len(segments)==1:
            s=segments[0];result=BankInput(bank,s.keys,s.values,indices,spec.q_to_physical,proof)
        else:result=SegmentedBankInput(bank,tuple(segments),indices,spec.q_to_physical,proof)
        self.cached[identity]=result;return result

    def close(self):
        self.cached.clear();self.borrowed.clear();self.stack.close();self.closed=True
