"""Actual CP-worker handler joining material pages, CoW and head TP.

Three explicit arms: native_prefix uses no handler, tp_prefix uses identical
head TP with all native banks, redknot additionally publishes/reuses qualified
material pages. PIC is approximate across histories; no numerical reference
model is run. Official task acceptance owns the quality comparison.
"""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import asdict,replace
import gc
import json
from pathlib import Path
import time

from ..cow import CowPageManager,CowPolicy
from ..integration.adapter import (EventBoundDocument,HeadRequestEnvelope,LogicalHeadView,
    PhysicalPageRequest,head_request_digest,token_digest)
from ..model import ComponentSpec,HeadLayout,HeadWork,PhysicalPageKey,digest
from ..pages import HeadPageAllocator,PageError
from ..tp import RankBudget,TPHeadScheduler
from .cow_store import CowTensorPageStore
from .cp_page_store import CPPageStore
from .cp_head_bridge import NativeCPLayout,gather_native_cp_queries,bind_cp_query_spans,restore_native_cp_rows
from .material_registry import MechanismKVRegistry,synchronize_native_batch_sidecar
from .position import PagePositionBinding
from .split_attention import BankSegment,SegmentedBankInput
from .tp_executor import execute_tp_plan
from .unified_runtime import UnifiedHeadRuntime,UnifiedBankPolicy,CowMutation
from .v41_callbacks import V41Callbacks
from .v41_selective_swa import NativeSWAReusePlan,NativeSWAReuseSpan


def banks_global_pointer(prepared):
    return next(b for b in prepared.banks if b.bank=='global').segments[0]['kv'].untyped_storage().data_ptr()


class NativeUnifiedHandler:
    def __init__(self,cfg):
        self.cfg=cfg;self.strategy=cfg['strategy']
        if self.strategy not in ('redknot','tp_prefix'):raise ValueError('Native-prefix has no replacement handler')
        self.model_id=cfg.get('model_id')
        if not self.model_id:raise ValueError('Actual loaded model identity required')
        self.receipt_dir=Path(cfg['receipt_dir']);self.receipt_dir.mkdir(parents=True,exist_ok=True)
        self.num_layers=cfg.get('num_hidden_layers')
        if type(self.num_layers) is not int or self.num_layers<=0:raise ValueError('Actual model layer count required')
        self._initialized=False;self._batch=None;self._plans={};self._plan_leases={};self._resolved={}
        self._managers={};self._members=[];self._receipts=[];self._global_owner=None;self._global_events={}
        self._calibrated_hbm_budget=None
        mode=cfg.get('pic_compute_mode','bank')
        if mode not in ('off','bank','full'):raise ValueError('Explicit PIC compute mode must be off, bank or full')
        if mode=='off' and self.strategy!='tp_prefix':raise ValueError('PIC-off is the explicit fresh TP-prefix arm')
        self.full_compute_runtime=None
        if mode=='full':
            if self.strategy!='redknot':raise ValueError('Full-compute PIC requires the redknot strategy')
            from .full_compute_runtime import FullComputeRuntime
            self.full_compute_runtime=FullComputeRuntime(self,cfg)

    def _ensure(self):
        if self._initialized:return
        import torch
        import torch.distributed as dist
        if self.cfg.get('cpu_fixture') is True:
            self.group=self.cfg['fixture_group'];self.device=torch.device('cpu')
        else:
            from deepinfer.model_executor.parallel_utils.parallel_state import PG
            from .accel_backend import current_accel_device
            self.group=PG.context_parallel_group();self.device=current_accel_device()
        self.rank=dist.get_rank(self.group);self.world=dist.get_world_size(self.group)
        if self.world<2:raise PageError('Unified native head TP requires the actual CP2+ worker group')
        devices=[None]*self.world;dist.all_gather_object(devices,str(self.device),group=metadata_group(self.group))
        budget=int(self.cfg.get('head_cache_bytes',self.cfg.get('cache_budget_bytes',512<<20)))
        self.allocator=HeadPageAllocator({r:budget for r in range(self.world)})
        local=CowTensorPageStore(self.allocator,{r:devices[r] for r in range(self.world)}, {})
        self.store=CPPageStore(local,group=self.group)
        self.registry=MechanismKVRegistry(self.allocator,self.store,self.model_id,self.rank)
        self.planner=TPHeadScheduler([RankBudget(r,load_bytes_per_cost_unit=1e20,peer_bytes_per_cost_unit=1e20)
            for r in range(self.world)],self.allocator,cost_unit='analytical_attention_operations')
        self._initialized=True

    def calibrate_hbm_budget(self,*,reserve_bytes=4<<30,min_bytes=256<<20,
                             max_bytes=None,align_bytes=16<<20,mem_info_fn=None):
        """Probe post-warmup free HBM across all CP ranks and maximize uniform cache capacity."""
        import torch
        import torch.distributed as dist
        self._ensure()
        used_now=int(self.allocator.rank_budgets()[self.rank]['used_bytes'])
        from .accel_backend import is_accel_device, mem_get_info
        if mem_info_fn is not None:
            free_bytes,total_bytes=mem_info_fn(self.device)
        elif is_accel_device(self.device):
            free_bytes,total_bytes=mem_get_info(self.device)
        else:
            cur_cap=int(self.allocator.rank_budgets()[self.rank]['capacity_bytes'])
            free_bytes,total_bytes=cur_cap,cur_cap
        additional_usable=max(0,int(free_bytes)-int(reserve_bytes))
        raw_usable=used_now+additional_usable
        if align_bytes and align_bytes>0:
            raw_usable=max(used_now,(raw_usable//int(align_bytes))*int(align_bytes))
        local_budget=max(used_now,raw_usable)
        if max_bytes is not None:
            local_budget=min(local_budget,max(used_now,int(max_bytes)))
        local_info=dict(
            rank=self.rank,
            device=str(self.device),
            free_bytes=int(free_bytes),
            total_bytes=int(total_bytes),
            used_bytes=used_now,
            candidate_budget_bytes=int(local_budget),
        )
        gathered=[None]*self.world
        dist.all_gather_object(gathered,local_info,group=metadata_group(self.group))
        uniform_budget=min(int(row['candidate_budget_bytes']) for row in gathered)
        rank_budgets=self.allocator.set_rank_capacities({r:uniform_budget for r in range(self.world)})
        self.cfg['head_cache_bytes']=uniform_budget
        self._calibrated_hbm_budget=uniform_budget
        # Pre-compile SM90 Triton dual-bank sparse MLA kernels across all CP ranks at startup
        # so the very first compacted inference batch suffers zero Triton JIT tail spike.
        triton_warmup=dict(warmed=False,reason='skipped')
        if is_accel_device(self.device) and getattr(self.device,'type',None)=='cuda':
            try:
                from pathlib import Path
                import sys
                repo_root=str(Path(__file__).resolve().parents[5])
                if repo_root not in sys.path:
                    sys.path.insert(0,repo_root)
                from deepinfer.model_executor.layers.redknot_attention.kernels import warmup_redknot_kernels
                triton_warmup=warmup_redknot_kernels(self.device,head_num=64,head_dim=512)
            except Exception as exc:
                triton_warmup=dict(warmed=False,error=repr(exc))
        return dict(
            schema='redknot-hbm-budget-calibration-v1',
            cp_rank=self.rank,
            world_size=self.world,
            reserve_bytes=int(reserve_bytes),
            uniform_budget_bytes=uniform_budget,
            per_rank_memory=gathered,
            rank_budgets=rank_budgets,
            triton_warmup=triton_warmup,
        )

    def release_task(self,run_id,*,empty_cache=False,delete_ssd=True):
        """Collectively release all HBM (and optionally SSD) pages belonging to ``run_id`` across all CP ranks."""
        import torch
        import torch.distributed as dist
        target=str(run_id)
        if not self._initialized:
            return dict(
                run_id=target,
                initialized=False,
                evicted_bundles=0,
                evicted_pages=0,
                released_bytes_local=0,
                released_bytes_all_ranks=0,
                empty_cache_called=False,
            )
        self.store.synchronize_directory()
        fc_receipt=None
        if self.full_compute_runtime is not None and self.full_compute_runtime.registry is not None:
            fc_receipt=self.full_compute_runtime.registry.evict_run(
                target,include_uncompleted=True,delete_ssd=bool(delete_ssd))
        bank_receipt=self.registry.evict_run(target)
        empty_called=False
        if empty_cache:
            gc.collect(0)
            from .accel_backend import is_accel_device, empty_cache as accel_empty_cache
            if is_accel_device(self.device):
                accel_empty_cache(self.device)
                empty_called=True
        released_local=(
            (fc_receipt['released_bytes_local'] if fc_receipt else 0)
            + bank_receipt['released_bytes_local']
        )
        evicted_bundles=fc_receipt['evicted_bundles'] if fc_receipt else 0
        evicted_pages=(fc_receipt['evicted_pages'] if fc_receipt else 0)+bank_receipt['evicted_pages']
        local_summary=dict(
            rank=self.rank,
            evicted_bundles=evicted_bundles,
            evicted_pages=evicted_pages,
            released_bytes_local=released_local,
            skipped_pinned=list(fc_receipt['skipped_pinned']) if fc_receipt else [],
            pending_bundles=list(fc_receipt['pending_bundles']) if fc_receipt else [],
            bank_skipped_pinned=int(bank_receipt.get('skipped_pinned',0)),
            bank_pending_pages=int(bank_receipt.get('pending_pages',0)),
            allocator_budget=self.allocator.rank_budgets()[self.rank],
        )
        gathered=[None]*self.world
        dist.all_gather_object(gathered,local_summary,group=metadata_group(self.group))
        return dict(
            schema='redknot-task-hbm-release-v1',
            run_id=target,
            initialized=True,
            evicted_bundles=evicted_bundles,
            evicted_pages=evicted_pages,
            released_bytes_local=released_local,
            released_bytes_all_ranks=sum(int(r['released_bytes_local']) for r in gathered),
            skipped_pinned=sorted({bid for r in gathered for bid in r['skipped_pinned']}),
            pending_bundles=sorted({bid for r in gathered for bid in r['pending_bundles']}),
            bank_skipped_pinned=sum(int(r['bank_skipped_pinned']) for r in gathered),
            bank_pending_pages=sum(int(r['bank_pending_pages']) for r in gathered),
            empty_cache_called=empty_called,
            per_rank=gathered,
            rank_budgets=self.allocator.rank_budgets(),
        )

    def demote_run_to_ssd(self,run_id,*,completed_requests=(),empty_cache=False,async_write=True):
        """Offload completed HBM donor bundles of `run_id` to per-rank SSD `.safetensors` and free GPU HBM."""
        import torch.distributed as dist
        target=str(run_id)
        if not self._initialized or self.full_compute_runtime is None or self.full_compute_runtime.registry is None:
            return dict(run_id=target,initialized=bool(self._initialized),ssd_enabled=False,
                        offloaded_bundles=0,ssd_bytes_all_ranks=0,released_hbm_bytes_all_ranks=0,
                        async_write=bool(async_write),pending_ssd_writes_all_ranks=0)
        reg=self.full_compute_runtime.registry
        if completed_requests:
            reg.apply_completions({'completed_requests':completed_requests})
        self.store.synchronize_directory()
        local_rec=reg.offload_run_to_ssd(target,evict_from_hbm=True,async_write=bool(async_write))
        empty_called=False
        if empty_cache:
            gc.collect(0)
            from .accel_backend import is_accel_device, empty_cache as accel_empty_cache
            if is_accel_device(self.device):
                accel_empty_cache(self.device)
                empty_called=True
        local_summary=dict(
            rank=self.rank,
            ssd_enabled=bool(local_rec.get('ssd_enabled',False)),
            offloaded_bundles=int(local_rec.get('offloaded_bundles',0)),
            ssd_bytes_local=int(local_rec.get('ssd_bytes_local',0)),
            released_hbm_bytes_local=int(local_rec.get('released_hbm_bytes_local',0)),
            evicted_hbm_pages=int(local_rec.get('evicted_hbm_pages',0)),
            async_write=bool(local_rec.get('async_write',False)),
            pending_ssd_writes=int(local_rec.get('pending_ssd_writes',0)),
        )
        gathered=[None]*self.world
        dist.all_gather_object(gathered,local_summary,group=metadata_group(self.group))
        return dict(
            schema='redknot-worker-hbm-to-ssd-demote-v1',
            run_id=target,
            initialized=True,
            ssd_enabled=all(r['ssd_enabled'] for r in gathered),
            offloaded_bundles=max(r['offloaded_bundles'] for r in gathered),
            ssd_bytes_all_ranks=sum(r['ssd_bytes_local'] for r in gathered),
            released_hbm_bytes_all_ranks=sum(r['released_hbm_bytes_local'] for r in gathered),
            async_write=all(r['async_write'] for r in gathered),
            pending_ssd_writes_all_ranks=sum(r['pending_ssd_writes'] for r in gathered),
            empty_cache_called=empty_called,
            per_rank=gathered,
            rank_budgets=self.allocator.rank_budgets(),
        )

    def prefetch_ssd_run(self,run_id):
        """Asynchronously prefetch SSD `.safetensors` blobs for `run_id` across all CP ranks."""
        import torch.distributed as dist
        target=str(run_id)
        if not self._initialized or self.full_compute_runtime is None or self.full_compute_runtime.registry is None:
            return dict(run_id=target,initialized=bool(self._initialized),tickets_all_ranks=0)
        local_rec=self.full_compute_runtime.registry.prefetch_ssd_run(target)
        gathered=[None]*self.world
        dist.all_gather_object(gathered,dict(rank=self.rank,**local_rec),group=metadata_group(self.group))
        return dict(
            schema='redknot-worker-ssd-prefetch-v1',
            run_id=target,
            initialized=True,
            tickets_all_ranks=sum(int(r.get('tickets',0)) for r in gathered),
            per_rank=gathered,
        )

    def gc_ssd(self,*,ttl_s=None,force_expire=False):
        """Run KVLifecycleReaper SSD expiry sweep in lockstep across all CP ranks."""
        import torch.distributed as dist
        if not self._initialized or self.full_compute_runtime is None or self.full_compute_runtime.registry is None:
            return dict(initialized=bool(self._initialized),deleted_bundles=0,
                        freed_ssd_bytes_all_ranks=0,fully_expired_runs=())
        local_rec=self.full_compute_runtime.registry.gc_ssd(ttl_s=ttl_s,force_expire=force_expire)
        gathered=[None]*self.world
        dist.all_gather_object(gathered,dict(rank=self.rank,**local_rec),group=metadata_group(self.group))
        expired_runs=sorted({r_id for row in gathered for r_id in row.get('fully_expired_runs',())})
        return dict(
            schema='redknot-worker-ssd-gc-v1',
            initialized=True,
            deleted_bundles=max(int(r.get('deleted_bundles',0)) for r in gathered),
            freed_ssd_bytes_all_ranks=sum(int(r.get('freed_ssd_bytes_local',0)) for r in gathered),
            remaining_ssd_bundles=max(int(r.get('remaining_ssd_bundles',0)) for r in gathered),
            fully_expired_runs=expired_runs,
            per_rank=gathered,
        )

    def hbm_stats(self):
        from .accel_backend import OPERATOR_SSOT
        if not self._initialized:
            return dict(
                initialized=False,
                operator_ssot=OPERATOR_SSOT,
                configured_head_cache_bytes=int(self.cfg.get('head_cache_bytes',0)),
                calibrated_hbm_budget_bytes=self._calibrated_hbm_budget,
            )
        fc_stats=(
            self.full_compute_runtime.registry.snapshot_stats()
            if self.full_compute_runtime is not None and self.full_compute_runtime.registry is not None
            else None
        )
        return dict(
            initialized=True,
            operator_ssot=OPERATOR_SSOT,
            cp_rank=self.rank,
            world_size=self.world,
            configured_head_cache_bytes=int(self.cfg.get('head_cache_bytes',0)),
            calibrated_hbm_budget_bytes=self._calibrated_hbm_budget,
            rank_budgets=self.allocator.rank_budgets(),
            full_compute_registry=fc_stats,
        )

    def runtime_for_native_forward(self,module,metadata):
        if not metadata.is_prompt:return None
        self._ensure()
        if module.layer_idx==0:
            batch=synchronize_native_batch_sidecar(self.group,required=False)
            if batch is None:
                self._batch=None
                return None
            self._begin_batch(batch,metadata)
        if self._batch is None:return None
        if self.full_compute_runtime is not None:return None
        return self

    def _begin_batch(self,batch,metadata):
        if self._plans or self._plan_leases or self._managers:
            raise PageError('Previous native batch has unresolved page ownership')
        frames=batch['frames'];cursor=0;members=[]
        for frame in frames:
            n=frame['q_end']-frame['q_start']
            if not frame.get('is_prompt') or n<=0:continue
            expected=[cursor,cursor+n]
            if 'native_rows' in frame and list(frame['native_rows'])!=expected:raise PageError('Host and native varlen batch ranges disagree')
            frame=dict(frame,native_rows=expected);members.append(frame);cursor+=n
        if cursor!=metadata.total_q:raise PageError('Actual engine frames do not cover native total_q')
        self._batch=batch;self._members=members;self._receipts=[];self._global_owner=None;self._global_events={}
        if self.strategy=='redknot' and self.full_compute_runtime is None:
            self.registry.apply_completions(batch)
        if self.full_compute_runtime is None:
            self.store.synchronize_directory()
            self._dir_synced_batch_id=batch.get('batch_id')
        else:
            self._dir_synced_batch_id=None
        if self.strategy=='redknot' and self.full_compute_runtime is None:
            # Fork all previously completed source layers once. Source pins then
            # survive consumer layers; private global generations can be shared
            # across actual native aliases without repeating their clone.
            records=self.registry.page_records()
            for frame in members:
                candidates={}
                for doc in frame.get('documents',()):
                    for layer,bank in sorted({(p.key.layer,p.key.component) for p in records}):
                        for a,z,page in self.registry.eligible(frame,doc,layer,bank,native_prefix_tokens=frame['native_prefix_tokens']):
                            if self.store.all_ranks_ready((page.key,)):candidates[page.key]=page
                if not candidates:continue
                manager=CowPageManager(self.allocator,CowPolicy((),('swa','global')),
                    distributed_private_namespace=digest(dict(model=self.model_id,request_uid=frame['request_uid'],native_request_id=frame['native_request_id'])))
                keys=tuple(sorted(candidates))
                manager.fork_request(frame['request_uid'],self.rank,{0:keys},{k:k.component for k in keys},
                    {k:'event-qualified approximate PIC; native positions resolved, no latent-equivalence claim' for k in keys})
                self._managers[frame['request_uid']]=manager

    def native_producer_event_ref(self,module,metadata):
        return 'native:'+self._batch['batch_id']+':layer:'+str(module.layer_idx)+':prefill'

    def _target_variant(self,uid,layer):
        return 'native-target:'+digest(dict(model=self.model_id,request_uid=uid,layer=layer,batch=self._batch['batch_id']))

    def _resolver(self,module):
        native=V41Callbacks(module)
        def resolve(kv,spec,source,keys):
            if len(keys)==1:
                cached=self._resolved.get((keys[0],source['request_variant_id']))
                if cached is not None:
                    value,receipt=cached
                    return value,dict(receipt,transform_calls=0,enqueue_elapsed_s=0.,correction_temporary_bytes=0,
                        retained_prior_materialization_bytes=value.numel()*value.element_size(),prior_materialization_reused=True)
            return native.position_resolver(kv,spec,source,keys)
        return resolve

    def swa_reuse_plan(self,module,metadata):
        import torch
        if self.strategy!='redknot':return None
        if module.layer_idx in self._plans:return self._plans[module.layer_idx]
        positions=metadata.positions_cp if self.world>1 else metadata.positions
        spans=[];pages=[];rows=[]
        for frame in self._members:
            manager=self._managers.get(frame['request_uid'])
            if manager is None:continue
            allowed=manager.get_request(frame['request_uid']).bindings
            used=set()
            for doc in frame.get('documents',()):
                for a,z,page in self.registry.eligible(frame,doc,module.layer_idx,'swa',native_prefix_tokens=frame['native_prefix_tokens']):
                    if page.key in used or page.key not in allowed or not self.store.all_ranks_ready((page.key,)):continue
                    original=frame['native_rows'][0]+a-frame['q_start'];end=original+z-a
                    pages.append(page);rows.append((frame,doc,a,z,original,end,page));used.add(page.key)
        if not rows:return None
        lease=self.registry.pin(pages,'native-SWA-plan:'+self._batch['batch_id']+':'+str(module.layer_idx)+':'+str(self.rank))
        stack=ExitStack();values=stack.enter_context(self.store.borrow(lease));self._plan_leases[module.layer_idx]=(lease,stack)
        resolver=V41Callbacks(module).position_resolver
        for frame,doc,a,z,start,end,page in rows:
            variant=self._target_variant(frame['request_uid'],module.layer_idx)
            target=positions[start:end]
            source=dict(request_variant_id=variant,native_producer_event_ref=self.native_producer_event_ref(module,metadata),
                position_bindings=(PagePositionBinding(page.key,page.position_variant,page.producer_event_ref),),
                page_positions={page.key:dict(source_positions=page.source_positions,target_positions=target,
                    source_position_variant=page.position_variant,target_position_variant=variant,
                    provenance_ref=page.source_event_ref,native_producer_event_ref=page.producer_event_ref,
                    position_already_materialized=False)})
            spec=ComponentSpec('swa',1,(0,)*module.num_heads,module.qk_head_dim,values[page.key].element_size(),
                bank='swa',position_policy='already_positioned_unpacked',source_layer=module.layer_idx)
            value,receipt=resolver(values[page.key][:,None,:],spec,source,(page.key,))
            self._resolved[page.key,variant]=(value,receipt)
            segment=dict(kind='native',kv=value,row_count=end-start,producer_event_ref=page.producer_event_ref,
                position_variant=variant,reuse_page_key=page.key,request_uid=frame['request_uid'],
                source_event_ref=page.source_event_ref,target_event_ref=doc['source_event_ref'],
                source_position_record=source['page_positions'][page.key],position_resolution_receipt=receipt)
            spans.append(NativeSWAReuseSpan(start,end,(segment,),(page.key,),page.material_start,page.material_end,
                page.source_event_ref,doc['source_event_ref'],'approximate-position-corrected-SWA-PIC',
                page.source_positions,target,request_uid=frame['request_uid'],native_request_id=frame['native_request_id']))
        spans=tuple(sorted(spans,key=lambda s:s.original_start))
        plan=NativeSWAReusePlan('batch:'+self._batch['batch_id'],'step:'+self._batch['batch_id'],module.layer_idx,
            spans,'event-qualified approximation; same model/version; actual native RoPE; all SWA heads',True,
            tuple(range(module.num_heads)),tuple(range(module.num_heads)))
        self._plans[module.layer_idx]=plan
        return plan

    def materialize_swa_reused_rows(self,module,metadata,plan,original_row_ids):
        import torch
        result=torch.empty((len(original_row_ids),1,module.qk_head_dim),device=self.device,
            dtype=next(iter(plan.spans[0].segments))['kv'].dtype)
        for span in plan.spans:
            mask=(original_row_ids>=span.original_start)&(original_row_ids<span.original_end)
            selected=torch.nonzero(mask,as_tuple=False).flatten()
            if not selected.numel():continue
            if len(span.segments)!=1:raise PageError('Native ring needs explicit one-page source span')
            from .accel_backend import safe_index_select
            result.index_copy_(0,selected,safe_index_select(span.segments[0]['kv'],0,original_row_ids[selected]-span.original_start))
        return result,dict(actual_source_page_consumption=True,request_uid=plan.request_uid,
            native_batch_scope=True,source_pages=[asdict(k) for s in plan.spans for k in s.source_page_keys])

    def _specs(self,module,prepared):
        if module.has_packed_kv:
            if not module.use_shared_kv or module.is_kv_source:
                self._global_owner=module.layer_idx
                native=next(b for b in prepared.banks if b.bank=='global')
                self._global_events[self._global_owner]=(native.producer_event_ref,
                    native.segments[0]['kv'].untyped_storage().data_ptr())
            if self._global_owner is None:raise PageError('Native global alias producer was not observed')
        result={}
        for bank in prepared.banks:
            source_layer=module.layer_idx if bank.bank=='swa' else self._global_owner
            spec=ComponentSpec(bank.bank,1,(0,)*module.num_heads,module.qk_head_dim,
                bank.segments[0]['kv'].element_size(),tokens_per_row=1 if bank.bank=='swa' else module.kv_compress_ratio,
                bank=bank.bank,position_policy='already_positioned_unpacked',source_layer=source_layer)
            result[bank.bank]=spec;self.store.store.specs[bank.bank]=spec
        return result

    def _publish(self,module,prepared,metadata,specs):
        if self.strategy!='redknot':return
        from .v41_material_rows import publication_spans
        for row in publication_spans(module,prepared,metadata,self._members):
            spec=specs[row['bank']]
            if row['bank']=='global' and spec.source_layer!=module.layer_idx:continue
            self.registry.publish(frame=row['frame'],document=row['document'],layer=spec.source_layer,
                spec=spec,material_start=row['material_start'],material_end=row['material_end'],
                payload=row['kv2d'],source_positions=row['positions'],
                position_variant=row.get('position_variant',self._target_variant(row['frame']['request_uid'],spec.source_layer)),
                producer_event_ref=row['producer_event_ref'])

    def _native_bank(self,bank,original_start,original_end,variant):
        segments=[];cursor=0
        for item in bank.segments:
            value=item['kv'];end=cursor+value.shape[0]
            proof=dict(kind='native',producer_event_ref=item['producer_event_ref'],position_variant=variant)
            segments.append(BankSegment(value,value,cursor,end,proof));cursor=end
        return SegmentedBankInput(bank.bank,tuple(segments),bank.indices[original_start:original_end],
            (0,)*self._heads,dict(source='fresh_component',complete_native_bank=True,
                native_bank_evidence=bank.producer_event_ref,KV_concatenation_bytes=0,
                native_unreused_context=True,native_upstream_evidence=bank.evidence))

    def _original_bank_indices(self,bank,prepared):
        import torch
        import torch.distributed as dist
        local=bank.indices
        if local.ndim!=2 or local.shape[0]!=prepared.query.shape[0]:
            raise PageError('Audited native bank indices must use the actual CP mirror query rows')
        # Native FlashMLA prefill treats positive >=bank rows as invalid.
        local=torch.where(local>=bank.total_rows,torch.full_like(local,-1),local).contiguous()
        wire=local.view(torch.uint8).reshape(-1)
        payload=torch.empty(wire.numel()*self.world,device=wire.device,dtype=torch.uint8)
        dist.all_gather_into_tensor(payload,wire,group=self.group)
        mirrored=payload.view(local.dtype).view(self.world*local.shape[0],local.shape[1])
        from .accel_backend import safe_index_select
        full=safe_index_select(mirrored,0,prepared.query_original_to_gathered)
        return replace(bank,indices=full,evidence=dict(bank.evidence,
            original_native_query_index_layout='CP-mirror-local-padded',query_index_layout='original-varlen',
            actual_native_index_all_gather=True,native_index_wire_bytes=wire.numel(),
            native_index_gather_buffer_bytes=payload.numel(),native_index_original_order_bytes=full.numel()*full.element_size(),
            prefill_positive_OOB_normalized=True))

    def _frame_envelope(self,module,prepared,metadata,frame,specs):
        # Event material intervals define credit; the complement remains native
        # query work. Every current-Q row/head/bank executes exactly once.
        uid=frame['request_uid'];variant=self._target_variant(uid,module.layer_idx)
        candidates={};bank_inputs={};mutations=[]
        plan=self._plans.get(module.layer_idx)
        if plan is not None:
            for span in plan.spans:
                item=span.segments[0]
                if item.get('request_uid')!=uid:continue
                key=item['reuse_page_key'];a=frame['q_start']+span.original_start-frame['native_rows'][0]
                page=next(p for p in self.registry.page_records() if p.key==key)
                candidates.setdefault('swa',[]).append(dict(key=key,page=page,start=a,end=a+span.original_end-span.original_start,
                    position=item['source_position_record'],native_segment=item))
        # Global source/target pairing must come from actual native row metadata.
        if self.strategy=='redknot' and 'global' in specs:
            from .v41_material_rows import target_global_rows
            used_global=set();global_variant=self._target_variant(uid,specs['global'].source_layer)
            for doc in frame.get('documents',()):
                for a,z,page in self.registry.eligible(frame,doc,specs['global'].source_layer,'global',native_prefix_tokens=frame['native_prefix_tokens']):
                    if page.key in used_global or not self.store.all_ranks_ready((page.key,)):continue
                    fresh=target_global_rows(module,prepared,metadata,self._members,frame,doc,page)
                    if fresh is None:continue
                    owner_event,pointer=self._global_events[specs['global'].source_layer]
                    if banks_global_pointer(prepared)!=pointer:raise PageError('Native global alias storage changed without a producer')
                    event=owner_event+':material:'+digest(dict(uid=uid,key=asdict(page.key)))
                    target=fresh['kv2d'];position=fresh['positions'];used_global.add(page.key)
                    def modify(tensor,target=target,event=event,uid=uid,variant=global_variant):
                        tensor.copy_(target)
                        return dict(request_uid=uid,native_producer_event_ref=event,target_position_variant=variant,
                            operation_complete=True,actual_global_fresh_rows=target.shape[0],KV_build_skipped=False)
                    mutations.append(CowMutation(page.key,'native-global-fresh:'+event,modify,global_variant,event,'fresh_recompute'))
                    candidates.setdefault('global',[]).append(dict(key=page.key,page=page,start=a,end=z,
                        native_row_start=fresh['native_row_start'],native_row_end=fresh['native_row_end'],
                        position=dict(source_positions=page.source_positions,target_positions=position,
                            source_position_variant=page.position_variant,target_position_variant=global_variant,
                            provenance_ref=page.source_event_ref,native_producer_event_ref=page.producer_event_ref,
                            position_already_materialized=False)))
        banks={b.bank:b for b in prepared.banks};boundaries={frame['q_start'],frame['q_end']}
        for rows in candidates.values():
            for row in rows:boundaries.update((row['start'],row['end']))
        cuts=sorted(boundaries);works=[];views=[];full=[];execution=[];view_work=[];pages={}
        layout=HeadLayout(self.model_id,module.layer_idx,module.num_heads,tuple(specs.values()),
            'actual native V4Attention flags, shape, dtype and source layer')
        for bank,rows in candidates.items():
            pagekeys=tuple(dict.fromkeys(r['key'] for r in rows));native=banks[bank];description=[]
            bank_variant=self._target_variant(uid,specs[bank].source_layer)
            if bank=='swa':
                for item in native.segments:
                    if item.get('reuse_page_key') in pagekeys and item.get('request_uid')==uid:
                        description.append(dict(kind='pages',page_keys=(item['reuse_page_key'],)))
                    else:description.append(dict(kind='native',kv=item['kv'],producer_event_ref=item['producer_event_ref'],position_variant=bank_variant))
            else:
                raw=native.segments[0]['kv'];cursor=0
                for row in sorted(rows,key=lambda x:x['native_row_start']):
                    a,z=row['native_row_start'],row['native_row_end']
                    if a<cursor:raise PageError('Global material regions overlap actual native rows')
                    if a>cursor:description.append(dict(kind='native',kv=raw[cursor:a],producer_event_ref=native.producer_event_ref,position_variant=bank_variant))
                    description.append(dict(kind='pages',page_keys=(row['key'],)));cursor=z
                if cursor<raw.shape[0]:description.append(dict(kind='native',kv=raw[cursor:],producer_event_ref=native.producer_event_ref,position_variant=bank_variant))
            geometry=dict(coordinate_system='assembled_page_rows',assembled_rows=native.total_rows,
                page_order_sha256=digest([asdict(k) for k in pagekeys]),mapping_evidence_ref=native.producer_event_ref+':complete-original-native-indices')
            base=dict(page_keys=pagekeys,request_variant_id=bank_variant,complete_native_bank=True,
                native_bank_evidence=native.producer_event_ref,native_producer_event_ref=native.producer_event_ref,
                segments=tuple(description),index_geometry=geometry,page_positions={r['key']:r['position'] for r in rows})
            for a,z in zip(cuts,cuts[1:]):
                start=frame['native_rows'][0]+a-frame['q_start'];end=start+z-a
                bank_inputs[module.layer_idx,bank,a,z]=dict(base,indices=native.indices[start:end])
            for row in rows:
                k=row['key'];pages[k]=PhysicalPageRequest(k,specs[bank].nbytes(k),'kv','already_positioned_unpacked',bank)
        for a,z in zip(cuts,cuts[1:]):
            for bank,native in banks.items():
                dependencies=tuple(sorted({r['key'] for r in candidates.get(bank,())}))
                cost=float((z-a)*native.indices.shape[1]*module.qk_head_dim*2)
                for head in range(module.num_heads):
                    wid=f'{module.layer_idx}:{bank}:{head}:{a}-{z}'
                    works.append(HeadWork(wid,module.layer_idx,head,a,z,dependencies,cost,cost,bank=bank,allow_reuse=bool(dependencies)))
                    execution.append(LogicalHeadView(module.layer_idx,bank,head,'native-request:'+uid,a,z,a,z,dependencies))
                    for row in candidates.get(bank,()):
                        if row['start']<=a<z<=row['end']:
                            p=row['page'];m=p.material_start+a-row['start']
                            view=LogicalHeadView(module.layer_idx,bank,head,p.mechanism_material_key,a,z,m,m+z-a,(p.key,))
                            views.append(view);view_work.append((view.view_id,wid))
        docs=[]
        fields=EventBoundDocument.__dataclass_fields__
        for doc in frame.get('documents',()):
            docs.append(EventBoundDocument(**{k:doc[k] for k in fields}))
        # Full requirements include nonreused banks for event-qualified spans;
        # partial SWA storage reuse must not become whole-token KV credit.
        for doc in docs:
            a=max(doc.input_start,frame['q_start'],frame['native_prefix_tokens']);z=min(doc.input_end,frame['q_end'])
            if a>=z:continue
            for bank in banks:
                for head in range(module.num_heads):
                    selected=sorted((v for v in views if v.bank==bank and v.query_head==head
                        and v.material_id==doc.material_id and a<=v.input_start<v.input_end<=z),key=lambda v:v.input_start)
                    cursor=a
                    def fresh_requirement(lo,hi):
                        m=doc.material_start+lo-doc.input_start
                        k=PhysicalPageKey(self.model_id,specs[bank].source_layer,bank,0,doc.material_id,doc.material_version,'native-fresh:'+uid,m,m+hi-lo)
                        return LogicalHeadView(module.layer_idx,bank,head,doc.material_id,lo,hi,m,m+hi-lo,(k,))
                    for v in selected:
                        if cursor<v.input_start:full.append(fresh_requirement(cursor,v.input_start))
                        full.append(v);cursor=v.input_end
                    if cursor<z:full.append(fresh_requirement(cursor,z))
        envelope=HeadRequestEnvelope(uid,self.model_id,frame['input_ids_sha256'],frame['native_prefix_tokens'],len(frame['input_ids']),
            tuple(docs),(layout,),tuple(views),tuple(pages[k] for k in sorted(pages)),tuple(full),tuple(execution),True,
            tuple(works),tuple(view_work),self.allocator.snapshot(),self.planner.plan(works),(),None,None)
        return envelope,bank_inputs,mutations,variant

    def prefill_native(self,module,prepared,metadata,cross_layer_runtime):
        import torch
        prepared=replace(prepared,banks=tuple(self._original_bank_indices(bank,prepared) for bank in prepared.banks))
        specs=self._specs(module,prepared);self._heads=module.num_heads
        layout=NativeCPLayout(metadata.total_q,prepared.query.shape[0],self.rank,self.world,
            prepared.query_mirror_to_original,prepared.query_original_to_gathered,self.group,
            self.native_producer_event_ref(module,metadata)+':actual-CP-mirror-layout')
        members=[dict(request_uid=f['request_uid'],native_request_id=f['native_request_id'],native_rows=f['native_rows'],input_start=f['q_start']) for f in self._members]
        gathered=gather_native_cp_queries(prepared.query,layout,
            batch_context=dict(batch_uid=self._batch['batch_id'],native_step_id=self._batch.get('native_step_id',self._batch['batch_id']),evidence_ref=self.native_producer_event_ref(module,metadata)),batch_members=members)
        full=prepared.query.new_empty((metadata.total_q,module.num_heads,module.qk_head_dim))
        resolver=self._resolver(module)
        for frame in self._members:
            envelope,inputs,mutations,variant=self._frame_envelope(module,prepared,metadata,frame,specs)
            sink={};banks={b.bank:b for b in prepared.banks}
            def fresh(batch):
                a=frame['native_rows'][0]+batch['token_start']-frame['q_start'];z=a+batch['token_end']-batch['token_start']
                return self._native_bank(banks[batch['bank']],a,z,self._target_variant(frame['request_uid'],specs[batch['bank']].source_layer))
            def dispatch(plan,leases,context):
                provider=context.page_provider(leases)
                try:
                    result,receipt=execute_tp_plan(plan,context.queries,provider,device=self.device,group=self.group,
                        sinks={module.layer_idx:prepared.sinks},required_banks={module.layer_idx:tuple(banks)},
                        request_context=context.request_context,attention_scales=context.attention_scales,
                        replicated_query_receipt=context.replicated_query_receipt)
                    sink.update(result);return receipt
                finally:provider.close()
            def abort(plan,leases,context,error):
                # This dispatcher is synchronous. No background worker is created.
                from .accel_backend import is_accel_device, sync_accel_stream
                is_acc=is_accel_device(self.device)
                if is_acc:sync_accel_stream(self.device)
                return dict(backend_kind='real_backend' if is_acc else 'cpu_fixture',execution_quiescent=True)
            runtime=UnifiedHeadRuntime(self.allocator,self.store,self.planner,dispatch=dispatch,abort_dispatch=abort,
                position_resolver=resolver,synchronize_residencies=self.store.synchronize_directory,
                private_namespace=digest(dict(model=self.model_id,uid=frame['request_uid'],rid=frame['native_request_id'])))
            def bind(bound):
                spans=[]
                for key in sorted({(w.layer,w.token_start,w.token_end) for w in bound.head_works}):
                    a=frame['native_rows'][0]+key[1]-frame['q_start'];spans.append((key,a,a+key[2]-key[1]))
                return bind_cp_query_spans(gathered,spans,request_context=dict(request_uid=frame['request_uid'],native_request_id=frame['native_request_id'],head_request_digest=head_request_digest(bound)))
            result=runtime.execute(envelope,source_rank=self.rank,
                policy=UnifiedBankPolicy('private_recompute' if any(m.logical_page.component=='global' for m in mutations) else 'compute',
                    'shared_reuse' if any(v.bank=='swa' for v in envelope.views) else 'compute',
                    'event-qualified approximate PIC; native position operators; actual global fresh producer'),
                bank_inputs=inputs,mutations=mutations,native_request_id=frame['native_request_id'],queries=None,
                attention_scales={module.layer_idx:prepared.softmax_scale},sinks=prepared.sinks,fresh_component=fresh,
                query_binding=bind,cow_manager=self._managers.get(frame['request_uid']))
            if not result.cleanup_complete:raise PageError('Per-layer unified execution cleanup is unresolved')
            for key,row in sink.items():
                a=frame['native_rows'][0]+key[1]-frame['q_start'];full[a:a+key[2]-key[1]]=row['context'].to(full.dtype)
            sink.clear()
            del banks, runtime
            packing={};kernel_calls=0
            for batch in result.execution.execution_receipt['execution_batches']:
                work=batch.get('actual_kernel',{});rank=batch['rank'];slot=packing.setdefault(rank,dict(host_syncs=0,dispatch_wall_s=0.))
                slot['host_syncs']+=work.get('index_packing_host_syncs',0)
                slot['dispatch_wall_s']+=work.get('index_packing_dispatch_wall_s',0.)
                kernel_calls+=work.get('segment_kernel_calls',1)
            self._receipts.append(dict(actual_request_uid=frame['request_uid'],native_request_id=frame['native_request_id'],
                layer=module.layer_idx,native_rows=frame['native_rows'],q_start=frame['q_start'],q_end=frame['q_end'],
                policy_approximation=True,native_batch_projection_skip_evidence=[b.evidence for b in prepared.banks if b.bank=='swa'],
                qualified_reused_original_rows_for_this_request=sum(s.original_end-s.original_start for s in
                    (() if prepared.swa_reuse_plan is None else prepared.swa_reuse_plan.spans) if s.request_uid==frame['request_uid']),
                SWA_position_materialization=[dict(page=asdict(s.source_page_keys[0]),receipt=s.segments[0]['position_resolution_receipt'])
                    for s in (() if prepared.swa_reuse_plan is None else prepared.swa_reuse_plan.spans) if s.request_uid==frame['request_uid']],
                accounting=result.accounting,actual_head_work=len(result.execution.execution_receipt['work']),
                actual_head_batches=len(result.execution.execution_receipt['execution_batches']),
                kernel_head_padding=result.execution.execution_receipt['kernel_head_padding'],
                rank_index_packing=packing,actual_segment_kernel_calls=kernel_calls,
                native_pool_slots_replaced=0,native_global_build_skipped=False,
                query_compute_skipped=False,attention_compute_skipped=False,FFN_compute_skipped=False))
        self._publish(module,prepared,metadata,specs)
        held=self._plan_leases.pop(module.layer_idx,None)
        if held is not None:
            held[1].close();self.allocator.release_lease(held[0].lease_id)
        self._plans.pop(module.layer_idx,None);self._resolved.clear()
        if module.layer_idx==self.num_layers-1:
            for uid,manager in self._managers.items():
                released=manager.release_request(uid)
                self.store.retire_private_keys(uid,released.private_keys)
            self._managers.clear()
            path=self.receipt_dir/(self._batch['batch_id']+'-cp'+str(self.rank)+'.json')
            path.write_text(json.dumps(dict(schema='actual-native-unified-batch-v1',strategy=self.strategy,
                model_id=self.model_id,batch_id=self._batch['batch_id'],frames=[{k:f[k] for k in ('request_uid','native_request_id','engine_seq_id','engine_state_id','q_start','q_end','native_prefix_tokens')} for f in self._members],
                native_layers=self._receipts,actual_extra_model_forwards=0,numerical_reference_model_passes=0,
                resident_page_inventory=self.store.inventory(),page_allocator=self.allocator.snapshot()),default=str)+'\n')
        out=restore_native_cp_rows(full,gathered)
        del full, gathered, prepared
        return out

from .control_plane import metadata_group
