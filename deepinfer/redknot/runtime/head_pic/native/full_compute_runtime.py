"""Native deep-state PIC lifecycle, capture and receiver attention hooks.

The native model loop owns first-layer work, physical row compaction and final
sampler layout. This module owns the real completed source bank and the deep
attention/cache path. No reference model or hidden-state equality check runs.
"""
from __future__ import annotations
from .compute_compaction import _host_tensor, _mirror_geometry

import atexit
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass,field
import json
from pathlib import Path
import threading
from types import MethodType
import os
import time

from ..cow import CowPageManager,CowPolicy
from ..model import digest
from ..pages import PageError
from .cp_head_bridge import NativeCPLayout,gather_native_cp_queries
from .full_compute_registry import FullComputeRegistry, _doc_tokens


_CP0_REUSE_LOCK = threading.Lock()
_CP0_REQUEST_REUSE: dict[str, list] = {}
_CP0_REUSE_ORDER: list[str] = []
_RECEIPT_WRITER: ThreadPoolExecutor | None = None
_RECEIPT_WRITER_LOCK = threading.Lock()


def record_cp0_request_reuse(batch_id: str, request_reuse: list) -> None:
    with _CP0_REUSE_LOCK:
        if batch_id not in _CP0_REQUEST_REUSE:
            _CP0_REUSE_ORDER.append(batch_id)
        _CP0_REQUEST_REUSE[batch_id] = request_reuse
        while len(_CP0_REUSE_ORDER) > 512:
            old = _CP0_REUSE_ORDER.pop(0)
            _CP0_REQUEST_REUSE.pop(old, None)


def pop_cp0_request_reuse(batch_id: str):
    with _CP0_REUSE_LOCK:
        return _CP0_REQUEST_REUSE.pop(batch_id, None)


def _submit_async_receipt_write(path: Path, payload: str) -> None:
    global _RECEIPT_WRITER
    with _RECEIPT_WRITER_LOCK:
        if _RECEIPT_WRITER is None:
            _RECEIPT_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rk-receipt")
            atexit.register(flush_async_receipts)
        writer = _RECEIPT_WRITER
    writer.submit(path.write_text, payload)


def flush_async_receipts() -> None:
    global _RECEIPT_WRITER
    with _RECEIPT_WRITER_LOCK:
        writer = _RECEIPT_WRITER
        _RECEIPT_WRITER = None
    if writer is not None:
        writer.shutdown(wait=True)


def gather_native_rows(value,layout,*,event_ref):
    """Transport actual source/selected rows using its authoritative CP map."""
    if value is None:return None
    if layout is None or layout.world_size==1:return value
    import torch
    import torch.distributed as dist
    from .accel_backend import safe_index_select
    shape=value.shape
    contiguous=value.contiguous()
    wire=contiguous.view(torch.uint8).reshape(-1)
    need_bytes=wire.numel()*layout.world_size
    scratch=getattr(layout,"_gather_scratch",None)
    if scratch is None or scratch.device!=wire.device or scratch.numel()<need_bytes:
        scratch=torch.empty(need_bytes,dtype=torch.uint8,device=wire.device)
        try:
            object.__setattr__(layout,"_gather_scratch",scratch)
        except Exception:
            pass
    gathered=scratch[:need_bytes]
    if wire.numel():
        _ag = getattr(dist, 'all_gather_single', None) or dist.all_gather_into_tensor
        _ag(gathered,wire,group=layout.group)
    mirror=gathered.view(value.dtype).view(layout.world_size*layout.local_rows,*shape[1:])
    return safe_index_select(mirror,0,layout.reverse_index)


@dataclass
class FullComputeContext:
    batch_id:str
    frames:tuple
    full_metadata:object
    source_layout:object
    reusable_documents:tuple
    plan:object=None
    compact_state:object=None
    source_lease:object=None
    source_values:object=None
    source_stack:object=None
    managers:dict=field(default_factory=dict)
    global_banks:dict=field(default_factory=dict)
    executed_layers:list=field(default_factory=list)
    events:list=field(default_factory=list)
    internal_state_write:bool=False
    finished:bool=False
    started_wall_s:float=field(default_factory=time.perf_counter)
    prepared_writes:list=field(default_factory=list)
    source_page_bins:dict=field(default_factory=dict)
    capture_work:dict=field(default_factory=dict)


class FullComputeRuntime:
    def __init__(self,owner,cfg):
        self.owner=owner;self.cfg=cfg;self.ctx=None;self.model=None;self.registry=None
        self.first_layer=int(cfg.get('full_pic_first_layer',3))
        self.last_layer=int(cfg['num_hidden_layers'])-1
        is_cpu_fixture=cfg.get('cpu_fixture') is True
        self.tail=int(cfg.get('full_pic_retained_tail_tokens',128))
        self.retained_tail_tokens=self.tail
        self.head=int(cfg.get('full_pic_retained_head_tokens',0 if is_cpu_fixture else 128))
        self.retained_head_tokens=self.head
        self.selective_recompute_ratio=float(cfg.get('full_pic_selective_recompute_ratio',0.0 if is_cpu_fixture else 0.06))
        self.selective_block_size=max(8,int(cfg.get('full_pic_selective_block_size',256)))
        self.boundary_sketch_dim=max(8,int(cfg.get('full_pic_boundary_sketch_dim',64)))
        self.span_divergence_threshold=float(cfg.get('full_pic_span_divergence_threshold',0.0))
        self.block_divergence_threshold=float(cfg.get('full_pic_block_divergence_threshold',0.0))
        self.min_compaction_skip_rows=int(cfg.get('min_compaction_skip_rows',0 if is_cpu_fixture else 256))
        self.min_compaction_skip_ratio=float(cfg.get('min_compaction_skip_ratio',0.0 if is_cpu_fixture else 0.20))
        self.min_capture_tokens=int(cfg.get('min_capture_tokens',0 if is_cpu_fixture else 256))
        self.page_rows=int(cfg.get('full_pic_page_rows',128 if is_cpu_fixture else 4096))
        self.sharded_capture=bool(cfg.get('sharded_capture',not is_cpu_fixture))
        self.async_receipts=bool(cfg.get('async_receipts',not is_cpu_fixture))
        self._hooks=[];self._capture_frame=None;self._global_sources={};self._global_owner={};self._jl_sign_cache={}

    def bind_model(self,model):
        if self.model is model:return self
        if self.model is not None:raise PageError('Full-compute runtime already owns another native model')
        self.owner._ensure()
        layers=tuple(model.layers)
        if len(layers)!=self.last_layer+1:raise PageError('Actual native model layer count differs')
        owner=None;windows=set()
        for i,layer in enumerate(layers):
            attn=layer.self_attn
            if getattr(attn,'is_kv_source',False):owner=i
            self._global_owner[i]=owner
            if i<self.first_layer:continue
            if (not attn.use_swa or getattr(attn,'yoco_swa_share_hidden',True)
                    or getattr(attn,'kv_compress_ratio',None) not in (1,2)):
                raise PageError('Full-compute native SWA/global topology is unsupported; no skip installed')
            windows.add(attn.window_size)
            if attn.is_kv_source:self._global_sources[i]=attn.kv_compress_ratio
        if len(windows)!=1 or self.tail<max(windows):
            raise PageError('Retained tail must cover the actual common native SWA window')
        self.model=model
        world=int(getattr(self.owner,'world',1) or 1)
        is_cpu_fixture=self.cfg.get('cpu_fixture') is True
        ssd_dir=self.cfg.get('worker_ssd_kv_dir')
        if not ssd_dir and not is_cpu_fixture and self.cfg.get('receipt_dir'):
            ssd_dir=str(Path(self.cfg['receipt_dir']).parent/'worker_ssd_kv')
        self.registry=FullComputeRegistry(self.owner.allocator,self.owner.store,
            model_id=self.owner.model_id,rank=self.owner.rank,first_layer=self.first_layer,
            last_layer=self.last_layer,window_size=next(iter(windows)),
            retained_tail_tokens=self.tail,retained_head_tokens=self.head,
            global_sources=self._global_sources,
            cross_run_reuse=self.cfg.get('cross_run_reuse',False),
            page_rows=self.page_rows,
            sharded_capture=bool(self.sharded_capture and world>1),
            ssd_dir=ssd_dir,
            ssd_idle_ttl_s=float(self.cfg.get('ssd_idle_ttl_s',1800.0)),
            ssd_quota_bytes=int(self.cfg.get('ssd_quota_bytes',200<<30)),
            device=getattr(self.owner,'device',None))
        for layer in layers[self.first_layer:]:self._install_attention(layer.self_attn)
        return self

    def _patch(self,obj,name,method):
        original=getattr(obj,name)
        self._hooks.append((obj,name,original))
        setattr(obj,name,MethodType(method,obj))
        return original

    def _install_attention(self,module):
        runtime=self;original=module.forward
        def forward(attn,hidden_states,kv_cache,input_metadata,hidden_states_bf16,cross_layer_runtime,**kwargs):
            ctx=runtime.ctx
            if ctx is None or not input_metadata.is_prompt:
                return original(hidden_states,kv_cache,input_metadata,hidden_states_bf16,cross_layer_runtime,**kwargs)
            if ctx.compact_state is not None:
                packed=hidden_states.move() if callable(getattr(hidden_states,'move',None)) else hidden_states
                bf16=hidden_states_bf16.move() if callable(getattr(hidden_states_bf16,'move',None)) else hidden_states_bf16
                return runtime.deep_attention(attn,packed,bf16,kv_cache,input_metadata,cross_layer_runtime,ctx)
            runtime._capture_frame=(attn,input_metadata)
            try:return original(hidden_states,kv_cache,input_metadata,hidden_states_bf16,cross_layer_runtime,**kwargs)
            finally:runtime._capture_frame=None
        self._patch(module,'forward',forward)
        prepare=module._prepare_swa_kv
        def swa(attn,raw,cache,metadata,use_cp,*,out=None):
            if runtime.ctx is not None and runtime.ctx.compact_state is None and raw is not None:
                runtime._capture_swa(attn,raw,metadata)
            if out is not None:
                return prepare(raw,cache,metadata,use_cp,out=out)
            return prepare(raw,cache,metadata,use_cp)
        self._patch(module,'_prepare_swa_kv',swa)
        if module.layer_idx not in self._global_sources:return
        project=module._project_current_hidden_inputs
        def current(attn,*args,**kwargs):
            value=project(*args,**kwargs)
            if runtime._capture_frame is not None and value[0] is not None:
                runtime._capture_global_raw(attn,value[0],runtime._capture_frame[1])
            return value
        self._patch(module,'_project_current_hidden_inputs',current)
        shared=getattr(module,'shared_hidden_kv_proj',None)
        if shared is not None:
            shared_forward=shared.forward
            def shared_projection(projection,*args,**kwargs):
                value=shared_forward(*args,**kwargs)
                if runtime._capture_frame is not None:
                    runtime._capture_global_raw(module,value,runtime._capture_frame[1])
                return value
            self._patch(shared,'forward',shared_projection)
        compressor=module.PackedWkv
        use_store_hook=False
        if hasattr(compressor,'forward_store_kv_cache'):
            import inspect
            try:
                sig_params=list(inspect.signature(compressor.forward_store_kv_cache).parameters)
                # Newer DeepInfer (Ascend 950DT 38da790616): forward_store_kv_cache(kv_pre_norm, kv_cache, metadata, ...)
                # Older DeepInfer (H800 NativeSnapshot): forward_store_kv_cache(projected_kv, kv_cache, state_cache, input_metadata, ...)
                # which internally invokes self.forward_pre_norm(projected_kv, state_cache, input_metadata).
                use_store_hook=(len(sig_params)>=3 and sig_params[0]=='kv_pre_norm')
            except (TypeError,ValueError):
                use_store_hook=not hasattr(compressor,'forward_pre_norm')
        if use_store_hook:
            store_kv=compressor.forward_store_kv_cache
            def store_hook(projection,kv_pre_norm,kv_cache,metadata,*args,**kwargs):
                if runtime.ctx is not None and runtime.ctx.compact_state is None:
                    runtime._capture_global_prenorm(module,kv_pre_norm,metadata)
                return store_kv(kv_pre_norm,kv_cache,metadata,*args,**kwargs)
            self._patch(compressor,'forward_store_kv_cache',store_hook)
        else:
            pre_norm=compressor.forward_pre_norm
            def compressed(projection,raw,state,metadata):
                value=pre_norm(raw,state,metadata)
                if runtime.ctx is not None and runtime.ctx.compact_state is None:
                    runtime._capture_global_prenorm(module,value,metadata)
                return value
            self._patch(compressor,'forward_pre_norm',compressed)

    def _estimate_bytes_per_token(self):
        dim=int(getattr(self.model.layers[self.first_layer].self_attn,'qk_head_dim',512))
        swa_layers=self.last_layer-self.first_layer+1
        world=max(1,int(getattr(self.owner,'world',1) or 1))
        shard_div=world if (self.sharded_capture and world>1) else 1
        total=(swa_layers*dim*2+shard_div-1)//shard_div  # BF16 swa_normalized (sharded across CP)
        for ratio in self._global_sources.values():
            if ratio==1:
                # C1 global_prenorm shares the identical BF16 global_raw page (replicated).
                total+=dim*2
            else:
                # C2 global_raw (2*dim FP32, sharded) + global_prenorm (dim BF16 / ratio, replicated).
                total+=(2*dim*4+shard_div-1)//shard_div+(dim*2+ratio-1)//ratio
        if self._boundary_sketch_enabled():
            total+=self.boundary_sketch_dim*2  # Replicated BF16 JL boundary sketch (~0.3% of donor HBM)
        return total

    def _boundary_sketch_enabled(self):
        return (self.selective_recompute_ratio > 0.0
                or self.span_divergence_threshold > 0.0
                or self.block_divergence_threshold > 0.0)

    def batch_intent(self, frames):
        """Deterministically inspect sidecar frames (bit-identical across all CP ranks)."""
        has_reuse=False
        has_fresh=False
        for f in frames:
            q_start=int(f['q_start']);q_end=int(f['q_end'])
            pfx=int(f.get('native_prefix_tokens',0))
            for d in f.get('documents',()):
                ak=d.get('auto_kind')
                a=int(d['input_start']);z=int(d['input_end'])
                ma=int(d.get('material_start',0))
                if ak!='fresh_publish':
                    eff_head=self.head if (a>0 or ma>0) else 0
                    if max(a+eff_head,q_start,pfx)<min(z-self.tail,q_end):
                        has_reuse=True
                if ak!='reuse':
                    if (z-a)>=self.min_capture_tokens and min(q_end,z)>max(q_start,a):
                        has_fresh=True
                if has_reuse and has_fresh:
                    return True,True
        return has_reuse,has_fresh

    def maintain_state_only(self, batch):
        """Lightweight pure-Python completion & draining cleanup on zero-work fast-path steps."""
        if self.registry is None or batch is None:
            return
        self.registry.set_logical_step(batch.get('native_step',0))
        if batch.get('completed_requests'):
            self.registry.apply_completions(batch)
        draining_runs=tuple(sorted(set(batch.get('draining_runs',())) | self.registry._draining_runs))
        if draining_runs:
            active_runs=tuple(sorted({f.get('run_id') for f in self.owner._members if f.get('run_id')}))
            for run_id in draining_runs:
                if run_id not in active_runs:
                    self.registry.evict_run(run_id,include_uncompleted=True)

    def _jl_signs(self, dim, device):
        key=(int(dim),str(device))
        cached=self._jl_sign_cache.get(key)
        if cached is not None:
            return cached
        import torch
        # Deterministic Rademacher ±1 signs (Knuth multiplicative hash) for unbiased JL L2 preservation.
        vals=[1.0 if (((i*2654435761)>>16)&1)==0 else -1.0 for i in range(int(dim))]
        t=torch.tensor(vals,dtype=torch.float32,device=device)
        self._jl_sign_cache[key]=t
        return t

    def extract_boundary_sketch(self, hidden, lazy):
        """Extract a compact Rademacher-JL BF16 sketch of post-L2 (Attn+MoE) hidden states."""
        import math
        import torch
        from .accel_backend import is_fp8_dtype
        src=None
        if lazy is not None:
            res=getattr(lazy,'residual',None)
            if isinstance(res,torch.Tensor) and res.is_floating_point() and not is_fp8_dtype(res.dtype):
                if res.ndim==4:
                    src=res[0].float().mean(dim=1)
                elif res.ndim==3:
                    src=res[0].float()
        h=hidden[0] if isinstance(hidden,tuple) else hidden
        if isinstance(h,torch.Tensor) and h.ndim==2 and h.is_floating_point() and not is_fp8_dtype(h.dtype):
            hf=h.float()
            if src is None:
                src=hf
            elif src.shape==hf.shape:
                src=src+hf
        elif src is None and isinstance(h,torch.Tensor) and h.ndim==2:
            src=h.to(torch.float32)
        if src is None or src.ndim!=2:
            return None
        n,d=src.shape
        k=self.boundary_sketch_dim
        if n==0:
            return src.new_empty((0,k),dtype=torch.bfloat16)
        if d>=k:
            group=d//k
            usable=group*k
            signs=self._jl_signs(usable,src.device)
            proj=(src[:,:usable]*signs).reshape(n,k,group).sum(dim=-1)*(1.0/math.sqrt(group))
        else:
            pad=src.new_zeros((n,k-d))
            proj=torch.cat([src,pad],dim=-1)
        return proj.to(torch.bfloat16).contiguous()

    def _gather_boundary_sketch(self, ctx, hidden, lazy):
        cached=ctx.capture_work.get('_boundary_sketch_full')
        if cached is not None:
            return cached
        local=self.extract_boundary_sketch(hidden,lazy)
        if local is None:
            return None
        full=gather_native_rows(local,ctx.source_layout,
            event_ref='native:'+ctx.batch_id+':layer:'+str(self.first_layer)+':boundary-sketch')
        ctx.capture_work['_boundary_sketch_full']=full
        return full

    def capture_boundary_sketch(self, ctx, hidden, lazy):
        """Publish compact L2-boundary JL sketches for fresh donor documents before compaction."""
        if not self._boundary_sketch_enabled():
            return
        _,has_fresh=self.batch_intent(ctx.frames)
        if not has_fresh:
            return
        # Gather collectively across all CP ranks in lockstep (has_fresh is identical on all ranks).
        full=self._gather_boundary_sketch(ctx,hidden,lazy)
        if full is None:
            return
        reusable_keys={(d['request_uid'],d['input_start'],d['input_end'],d.get('mechanism_material_key'))
                       for d in ctx.reusable_documents}
        work=[
            item for item in self._capture_work(ctx,'boundary_sketch')
            if (item[0]['request_uid'],item[1]['input_start'],item[1]['input_end'],
                item[1].get('mechanism_material_key')) not in reusable_keys
        ]
        if not work:
            return
        positions=getattr(ctx.full_metadata,'positions_cp',None)
        if positions is None:
            positions=ctx.full_metadata.positions
        ev_ref='native:'+ctx.batch_id+':layer:'+str(self.first_layer)+':boundary-sketch'
        for frame,doc,(a,z,native,material) in work:
            self.registry.publish(
                frame=frame,document=doc,kind='boundary_sketch',layer=self.first_layer,
                payload=full[native:native+(z-a)],
                row_material_positions=range(material,material+(z-a)),
                source_positions=positions[native:native+(z-a)],
                producer_event_ref=ev_ref,
            )

    def select_divergence_rows(self, ctx, documents, hidden, lazy, *, group=None):
        """Score L2-boundary prefix divergence vs donor sketches; retain top-divergent interior blocks.

        Rank 0 computes block scores and broadcasts the exact kept-doc indices and
        extra retained rows via metadata_group all_gather_object so all CP ranks
        construct the bit-identical FullComputePlan digest.
        """
        if not self._boundary_sketch_enabled():
            return documents, ()
        has_reuse,_=self.batch_intent(ctx.frames)
        if not has_reuse:
            return documents, ()
        import math
        import torch
        import torch.distributed as dist
        from .compute_compaction import metadata_group
        from .accel_backend import allow_sync

        began=time.perf_counter()
        full=self._gather_boundary_sketch(ctx,hidden,lazy)
        if full is None:
            return documents, ()
        layout=ctx.source_layout
        world=int(layout.world_size) if layout is not None else 1
        rank=int(layout.rank) if layout is not None else 0
        decision=None
        if rank==0:
            by_uid={f['request_uid']:f for f in ctx.frames}
            kept_keys=[]
            extra_rows=[]
            telemetry=[]
            block_sz=self.selective_block_size
            ratio=self.selective_recompute_ratio
            span_th=self.span_divergence_threshold
            block_th=self.block_divergence_threshold
            for doc_idx,doc in enumerate(documents):
                dkey=(doc['request_uid'],int(doc['input_start']),int(doc['input_end']),doc.get('state_receipt_ref'))
                frame=by_uid.get(doc['request_uid'])
                if frame is None:
                    kept_keys.append(dkey);continue
                start,end=int(doc['input_start']),int(doc['input_end'])
                eff_head=self.head if (start>0 or int(doc.get('material_start',0) or 0)>0) else 0
                skip_lo=max(start+eff_head,int(frame['q_start']))
                skip_hi=min(end-self.tail,int(frame['q_end']))
                if skip_lo>=skip_hi:
                    kept_keys.append(dkey);continue
                mat_lo=int(doc['material_start'])+(skip_lo-start)
                mat_hi=int(doc['material_start'])+(skip_hi-start)
                bundle=self.registry.bundle(doc['state_receipt_ref'])
                pages=[
                    p for p in self.registry.state_pages(bundle,'boundary_sketch',self.first_layer)
                    if p.material_start<mat_hi and p.material_end>mat_lo
                ]
                if not pages:
                    kept_keys.append(dkey);continue
                # Verify contiguous coverage of [mat_lo, mat_hi)
                cursor=mat_lo;segs=[]
                for p in pages:
                    pa,pz=max(cursor,p.material_start),min(mat_hi,p.material_end)
                    if pa>cursor:break
                    if pa<pz:
                        segs.append((p,pa,pz,pa-mat_lo,pz-mat_lo))
                        cursor=pz
                    if cursor==mat_hi:break
                if cursor!=mat_hi:
                    kept_keys.append(dkey);continue
                keys=tuple(dict.fromkeys(p.key for p,_,_,_,_ in segs))
                lease=self.owner.allocator.acquire_view(self.owner.rank,{0:keys},
                    'boundary-sketch-read:'+ctx.batch_id+':'+str(doc_idx))
                a_row=int(frame['native_rows'][0])+(skip_lo-int(frame['q_start']))
                n_int=mat_hi-mat_lo
                try:
                    with self.owner.store.borrow(lease) as vals:
                        if len(segs)==1:
                            p0,pa0,pz0,_,_=segs[0]
                            don_t=vals[p0.key][pa0-p0.material_start:pz0-p0.material_start]
                        else:
                            don_t=full.new_empty((n_int,full.shape[1]))
                            for p,pa,pz,da,dz in segs:
                                don_t[da:dz].copy_(vals[p.key][pa-p.material_start:pz-p.material_start])
                        tgt_f=full[a_row:a_row+n_int].float()
                        don_f=don_t.float()
                        diff_norm=torch.linalg.vector_norm(tgt_f-don_f,dim=-1)
                        don_norm=torch.linalg.vector_norm(don_f,dim=-1).clamp_min(1e-5)
                        rel_div=diff_norm/don_norm
                finally:
                    self.owner.allocator.release_lease(lease.lease_id)
                # Partition interior into 8-aligned blocks BEFORE device-to-host sync so we only
                # transfer O(num_blocks) (~400) scalars instead of O(n_int) (~26,000) floats.
                bounds=[]
                pos=skip_lo
                while pos<skip_hi:
                    next_aligned=((pos//block_sz)+1)*block_sz
                    b_hi=min(skip_hi,next_aligned)
                    if b_hi<skip_hi and (b_hi%8)!=0:
                        snapped=(b_hi//8)*8
                        if snapped>pos:
                            b_hi=snapped
                    bounds.append((pos,b_hi))
                    pos=b_hi
                med_div=0.0;p90_div=0.0;max_div=0.0
                if span_th>0.0:
                    sorted_t,_=torch.sort(rel_div)
                    idx_m=n_int//2
                    idx_90=min(n_int-1,int(0.90*n_int))
                    with allow_sync():
                        stats_cpu=torch.stack([sorted_t[idx_m],sorted_t[idx_90],sorted_t[-1]]).cpu().tolist()
                    med_div,p90_div,max_div=float(stats_cpu[0]),float(stats_cpu[1]),float(stats_cpu[2])
                    if med_div>span_th:
                        telemetry.append(dict(
                            request_uid=doc['request_uid'],input_span=[start,end],
                            interior_tokens=n_int,median_div=round(med_div,4),
                            p90_div=round(p90_div,4),max_div=round(max_div,4),
                            action='span_rejected_high_l2_divergence',retained_interior_rows=n_int,
                        ))
                        continue
                kept_keys.append(dkey)
                # Vectorized on-device block scoring for contiguous uniform interior blocks.
                n_b=len(bounds)
                u_start=0
                while u_start<n_b and (bounds[u_start][1]-bounds[u_start][0])!=block_sz:
                    u_start+=1
                u_end=u_start
                while u_end<n_b and (bounds[u_end][1]-bounds[u_end][0])==block_sz:
                    u_end+=1
                mean_parts=[];max_parts=[]
                for b_pos,b_hi in bounds[:u_start]:
                    seg_t=rel_div[b_pos-skip_lo:b_hi-skip_lo]
                    mean_parts.append(seg_t.mean().unsqueeze(0))
                    max_parts.append(seg_t.amax().unsqueeze(0))
                if u_end>u_start:
                    i0=bounds[u_start][0]-skip_lo
                    i1=bounds[u_end-1][1]-skip_lo
                    mid_2d=rel_div[i0:i1].reshape(u_end-u_start,block_sz)
                    mean_parts.append(mid_2d.mean(dim=1))
                    max_parts.append(mid_2d.amax(dim=1))
                for b_pos,b_hi in bounds[u_end:]:
                    seg_t=rel_div[b_pos-skip_lo:b_hi-skip_lo]
                    mean_parts.append(seg_t.mean().unsqueeze(0))
                    max_parts.append(seg_t.amax().unsqueeze(0))
                means_t=mean_parts[0] if len(mean_parts)==1 else torch.cat(mean_parts,dim=0)
                maxs_t=max_parts[0] if len(max_parts)==1 else torch.cat(max_parts,dim=0)
                scores_t=means_t+0.5*maxs_t
                with allow_sync():
                    packed_cpu=torch.stack([scores_t,means_t],dim=0).cpu().tolist()
                scores_cpu,means_cpu=packed_cpu[0],packed_cpu[1]
                blocks=[(float(scores_cpu[bi]),float(means_cpu[bi]),bounds[bi][0],bounds[bi][1]) for bi in range(n_b)]
                n_blocks=len(blocks)
                n_keep=int(math.ceil(ratio*n_blocks)) if (ratio>0.0 and n_blocks>1) else 0
                ranked=sorted(range(n_blocks),key=lambda idx:(-blocks[idx][0],blocks[idx][2]))
                chosen_idx=set(ranked[:n_keep])
                if block_th>0.0:
                    for idx,(_,b_mean,_,_) in enumerate(blocks):
                        if b_mean>block_th:
                            chosen_idx.add(idx)
                kept_for_doc=0
                native_base=int(frame['native_rows'][0])-int(frame['q_start'])
                for idx in sorted(chosen_idx):
                    _,_,b_lo,b_hi=blocks[idx]
                    for p_abs in range(b_lo,b_hi):
                        extra_rows.append(native_base+p_abs)
                    kept_for_doc+=(b_hi-b_lo)
                telemetry.append(dict(
                    request_uid=doc['request_uid'],input_span=[start,end],
                    interior_tokens=n_int,num_blocks=n_blocks,
                    selected_blocks=len(chosen_idx),retained_interior_rows=kept_for_doc,
                    median_div=round(med_div,4),p90_div=round(p90_div,4),max_div=round(max_div,4),
                    action='selective_interior_retention',
                ))
            decision=(tuple(kept_keys),tuple(sorted(set(extra_rows))),tuple(telemetry))
        if world>1:
            gathered=[None]*world
            dist.all_gather_object(gathered,decision,group=metadata_group(group if group is not None else layout.group))
            decision=gathered[0]
        kept_keys,extra_rows,telemetry=decision
        kept_set=set(kept_keys)
        filtered_docs=tuple(
            d for d in documents
            if (d['request_uid'],int(d['input_start']),int(d['input_end']),d.get('state_receipt_ref')) in kept_set
        )
        if telemetry:
            ctx.events.append(dict(
                event='boundary_divergence_selection',
                wall_s=round(time.perf_counter()-began,6),
                retained_head_tokens=self.head,
                selective_recompute_ratio=self.selective_recompute_ratio,
                selective_block_size=self.selective_block_size,
                total_extra_keep_rows=len(extra_rows),
                rejected_docs=len(documents)-len(filtered_docs),
                docs=list(telemetry),
            ))
        return filtered_docs, extra_rows

    def begin_model(self,model,caches,metadata,sidecar=None,source_layout=None):
        if self.ctx is not None:raise PageError('Overlapping full-compute model context')
        batch=sidecar if sidecar is not None else self.owner._batch
        if batch is None or not metadata.is_prompt:return None
        self.bind_model(model)
        frames=tuple(self.owner._members)
        if not frames:return None
        self.registry.set_logical_step(batch.get('native_step',0))
        self.registry.apply_completions(batch)
        has_reuse,has_fresh=self.batch_intent(frames)
        # 1) reclaim any draining/finished tasks BEFORE donor qualification so
        #    cross-run reuse never selects a bundle about to be evicted;
        active_runs=tuple(sorted({f.get('run_id') for f in frames if f.get('run_id')}))
        draining_runs=tuple(sorted(set(batch.get('draining_runs',())) | self.registry._draining_runs))
        draining_to_evict=tuple(r for r in draining_runs if r not in active_runs)
        if has_reuse or bool(draining_to_evict) or self.cfg.get('cpu_fixture') is True:
            self.registry.ensure_directory_synced(owner=self.owner,batch_id=batch.get('batch_id'))
        for run_id in draining_to_evict:
            self.registry.evict_run(run_id,include_uncompleted=True)
        reusable=self.registry.reusable_documents(frames)
        protected=tuple({d['state_receipt_ref'] for d in reusable})
        fresh_tokens=0
        for f in frames:
            if self.registry.is_run_draining(f.get('run_id')):continue
            for d in f.get('documents',()):
                if d.get('auto_kind')=='reuse':continue
                if (d['input_end']-d['input_start'])<self.min_capture_tokens:continue
                if self.registry.has_complete_document(
                        f.get('run_id'),d,_doc_tokens(f,d)):
                    continue
                fresh_tokens+=max(0,min(f['q_end'],d['input_end'])-max(f['q_start'],d['input_start']))
        is_cpu_fixture=(self.cfg.get('cpu_fixture') is True)
        cow_margin=(
            sum(
                sum(p.nbytes for p in self._possible_private_pages(d,next(f for f in frames if f['request_uid']==d['request_uid'])))
                for d in reusable
            )
            if is_cpu_fixture else 0
        )
        budgets=self.owner.allocator.rank_budgets()
        cap_budget=min(int(v['capacity_bytes']) for v in budgets.values())
        margin=min(64<<20, max(1<<20, cap_budget//16)) if fresh_tokens>0 else 0
        est_need=int(fresh_tokens*self._estimate_bytes_per_token()+cow_margin+margin)
        # Lockstep HBM pressure check across all CP ranks (gated strictly by deterministic
        # has_fresh / is_cpu_fixture: pure production consumer-reuse steps perform zero CoW
        # clones and zero fresh captures, so est_need==0 deterministically on all CP ranks).
        if has_fresh or (is_cpu_fixture and has_reuse):
            mgrp,world=self.registry._cp_metadata_group()
            if mgrp is not None:
                import torch.distributed as dist
                local_self_free=(
                    int(budgets[self.registry.rank]['free_bytes'])
                    if self.registry.rank in budgets
                    else min(int(v['free_bytes']) for v in budgets.values())
                )
                gathered=[None]*world
                dist.all_gather_object(
                    gathered,
                    (local_self_free,est_need,cap_budget,protected),
                    group=mgrp,
                )
                min_free=min(int(x[0]) for x in gathered)
                est_need=max(int(x[1]) for x in gathered)
                cap_budget=min(int(x[2]) for x in gathered)
                protected=tuple(sorted({bid for x in gathered for bid in x[3]}))
            else:
                min_free=min(int(v['free_bytes']) for v in budgets.values())
            if est_need>0 and min_free<est_need:
                self.registry.ensure_directory_synced(owner=self.owner,batch_id=batch.get('batch_id'))
                target_free=min(est_need,cap_budget)
                evict_rec=self.registry.evict_lru_to_free(
                    target_free,
                    protect_bundle_ids=protected,
                    active_run_ids=active_runs,
                    draining_run_ids=draining_runs,
                )
                # Avoid synchronous NPU stream-draining empty_cache() on eviction; the
                # caching allocator immediately reuses freed blocks without host stalls.
        reusable,capacity=self._admit_capacity(reusable,frames)
        ctx=FullComputeContext(batch['batch_id'],frames,metadata,source_layout,reusable)
        ctx.events.append(dict(event='actual_full_compute_context',qualified_materials=len(reusable),
            native_total_rows=metadata.total_q,first_layer=self.first_layer,last_layer=self.last_layer,
            approximation_policy='source-history-dependent deep latent reuse; no equality claim',
            numerical_reference_model_passes=0))
        ctx.events.append(capacity)
        self.ctx=ctx
        return ctx

    def _possible_private_pages(self,document,frame,*,selected_rows=None):
        lo=document['material_start']+max(frame['q_start'],document['input_start'])-document['input_start']
        hi=document['material_start']+min(frame['q_end'],document['input_end'])-document['input_start']
        bundle=self.registry.bundle(document['state_receipt_ref'])
        out=[]
        for layer in self._global_sources:
            for p in self.registry.state_pages(bundle,'global_prenorm',layer):
                if p.material_start<hi+2 and p.material_end>lo-2:
                    out.append(p)
        if selected_rows is None:
            return tuple(out)
        # Narrow CoW pre-reservation to pages that actually overlap selected rows
        # or a cross-chunk carry boundary, avoiding unnecessary HBM reservations.
        a_in=max(frame['q_start'],document['input_start'])
        z_in=min(frame['q_end'],document['input_end'])
        native_base=frame['native_rows'][0]-frame['q_start']
        dirty_intervals=[]
        if frame['q_start']>0 and frame['q_start']>=document['input_start'] and frame['q_start']<document['input_end']:
            dirty_intervals.append((lo,lo+2))
        run_a=run_b=None
        for pos in range(a_in,z_in):
            if (native_base+pos) in selected_rows:
                mp=document['material_start']+(pos-document['input_start'])
                if run_a is None:
                    run_a=run_b=mp
                elif mp==run_b+1:
                    run_b=mp
                else:
                    dirty_intervals.append((run_a-2,run_b+3))
                    run_a=run_b=mp
        if run_a is not None:
            dirty_intervals.append((run_a-2,run_b+3))
        if not dirty_intervals:
            return ()
        return tuple(
            p for p in out
            if any(p.material_start<d_hi and p.material_end>d_lo for d_lo,d_hi in dirty_intervals)
        )

    def _admit_capacity(self,documents,frames):
        budgets=self.owner.allocator.rank_budgets()
        available=min(v['free_bytes'] for v in budgets.values())
        by_uid={f['request_uid']:f for f in frames};accepted=[];claimed=0;misses=[]
        for doc in documents:
            frame=by_uid[doc['request_uid']]
            # Estimate worst-case CoW reservation: include head + tail pages, and all
            # chunk global_prenorm pages whenever selective interior retention is enabled.
            lo=doc['material_start']+max(frame['q_start'],doc['input_start'])-doc['input_start']
            hi=doc['material_start']+min(frame['q_end'],doc['input_end'])-doc['input_start']
            head_hi=min(hi,doc['material_start']+self.head+2)
            tail_lo=max(lo,min(doc['material_end']-self.tail,hi-128)-2)
            pages=self._possible_private_pages(doc,frame)
            if self.selective_recompute_ratio>0.0 or self.block_divergence_threshold>0.0:
                dirty_est=pages
            else:
                dirty_est=[
                    p for p in pages
                    if (p.material_start<max(lo+2,head_hi) and p.material_end>lo-2)
                    or (p.material_start<hi+2 and p.material_end>tail_lo)
                ]
            worst=sum(p.nbytes for p in (dirty_est if dirty_est else pages))
            if claimed+worst>available:
                misses.append(dict(request_uid=doc['request_uid'],state_receipt_ref=doc['state_receipt_ref'],
                    worst_private_bytes=worst,reason='insufficient actual all-rank CoW reservation capacity'))
                continue
            accepted.append(doc);claimed+=worst
        return tuple(accepted),dict(event='full_compute_private_capacity_admission',
            all_rank_minimum_free_bytes=available,worst_private_reservation_bytes=claimed,
            accepted_materials=len(accepted),rejected_materials=misses,
            check_before_physical_decoder_compaction=True)

    def activate_compaction(self,ctx,plan,compact_state):
        if ctx is not self.ctx or ctx.finished or ctx.compact_state is not None:
            raise PageError('Full-compute activation requires this live native model context')
        if (not ctx.reusable_documents or plan.first_layer!=self.first_layer or plan.last_layer!=self.last_layer
                or compact_state.plan.digest!=plan.digest
                or compact_state.receipt.get('actual_hidden_and_four_mhc_fields_compacted') is not True):
            raise PageError('Deep skip requires the actual all-state plan and physical compaction receipt')
        allowed={d['state_receipt_ref'] for d in ctx.reusable_documents}
        if any(d.get('state_receipt_ref') not in allowed for d in plan.materials):
            raise PageError('Compaction references an unqualified source deep-state bundle')
        by_uid={f['request_uid']:f for f in ctx.frames}
        if any(self.registry.missing_for_chunk(d,by_uid[d['request_uid']]) for d in plan.materials if d['request_uid'] in by_uid):
            raise PageError('A previously qualified deep source page is no longer READY')
        lease=self.registry.pin_for_materials(plan.materials,ctx.frames,'full-compute:'+ctx.batch_id+':'+str(self.owner.rank))
        if lease is None:
            bundles=tuple({d['state_receipt_ref']:self.registry.bundle(d['state_receipt_ref'])
                           for d in plan.materials}.values())
            lease=self.registry.pin(bundles,'full-compute:'+ctx.batch_id+':'+str(self.owner.rank))
        stack=ExitStack()
        try:values=stack.enter_context(self.owner.store.borrow(lease))
        except BaseException:
            self.owner.allocator.release_lease(lease.lease_id);raise
        ctx.source_lease=lease;ctx.source_stack=stack;ctx.source_values=values
        if self.cfg.get('cpu_fixture') is True:
            selected_set=set(plan.selected_original_rows)
            for doc in plan.materials:
                uid=self.private_owner_id(doc)
                frame=by_uid[doc['request_uid']]
                all_priv_pages=self._possible_private_pages(doc,frame)
                pages=tuple(dict.fromkeys(p.key for p in all_priv_pages))
                if not pages:continue
                manager=CowPageManager(self.owner.allocator,CowPolicy(('swa',),('global',)),
                    distributed_private_namespace=digest(dict(model=self.owner.model_id,batch=ctx.batch_id,
                        request_uid=doc['request_uid'],native_request_id=doc['native_request_id'],
                        target_material_input_start=doc['input_start'],state_receipt_ref=doc['state_receipt_ref'],full_compute=True)))
                banks={k:'global' for k in pages}
                manager.fork_request(uid,self.owner.rank,{0:pages},banks,
                    {k:'actual completed native state; approximate source-history PIC' for k in pages})
                ctx.managers[uid]=manager
                dirty_pages=self._possible_private_pages(doc,frame,selected_rows=selected_set)
                for page in dirty_pages:
                    prepared=manager.prepare_write(uid,page.key,'full-global:'+str(page.layer)+':'+ctx.batch_id)
                    ctx.prepared_writes.append((manager,prepared.operation_id))
        ctx.plan=plan;ctx.compact_state=compact_state
        ctx.events.append(dict(event='physical_deep_row_compaction_activated',plan_digest=plan.digest,
            full_rows=plan.total_original_rows,selected_rows=len(plan.selected_original_rows),
            skipped_rows_per_deep_layer=plan.total_original_rows-len(plan.selected_original_rows),
            compute_saved_claimed=False,reason='actual decoder execution must finish before savings credit'))

    def _frame_rows(self,frame,doc,*,lo=None,hi=None):
        a=max(frame['q_start'],doc['input_start'],doc['input_start'] if lo is None else lo)
        z=min(frame['q_end'],doc['input_end'],doc['input_end'] if hi is None else hi)
        if a>=z:return None
        native=frame['native_rows'][0]+a-frame['q_start']
        material=doc['material_start']+a-doc['input_start']
        return a,z,native,material

    def _capture_work(self,ctx,kind):
        # The native owner broadcast the same frame ranges to all CP ranks.
        # Fresh capture work is identical across 'boundary_sketch', 'swa', and 'global';
        # compute once per batch to avoid repeated has_complete_document scans.
        cached=ctx.capture_work.get('_shared_fresh_work')
        if cached is None:
            work=[]
            for frame in ctx.frames:
                if self.registry.is_run_draining(frame.get('run_id')):continue
                for doc in frame.get('documents',()):
                    if doc.get('auto_kind')=='reuse':continue
                    if (doc['input_end']-doc['input_start'])<self.min_capture_tokens:continue
                    if self.registry.has_complete_document(
                            frame.get('run_id'),doc,_doc_tokens(frame,doc)):
                        continue
                    end=doc['input_end']
                    bounds=self._frame_rows(frame,doc,hi=end)
                    if bounds is not None:
                        work.append((frame,doc,bounds))
            cached=tuple(work)
            ctx.capture_work['_shared_fresh_work']=cached
        return cached

    def _sharded_doc_runs(self,ctx,kind):
        """Deterministically partition each captured document across CP ranks with zero communication."""
        cache_key=('sharded_runs',kind)
        if cache_key in ctx.capture_work:
            return ctx.capture_work[cache_key]
        layout=ctx.source_layout
        if not (self.sharded_capture and layout is not None and layout.world_size>1):
            ctx.capture_work[cache_key]=None
            return None
        cu=(0,*(int(f['native_rows'][1]) for f in ctx.frames))
        if cu[-1]!=layout.total_q:
            ctx.capture_work[cache_key]=None
            return None
        world=layout.world_size
        ratio=int(getattr(layout,'layout_compress_ratio',1) or 1)
        q_starts=tuple(int(f['q_start']) for f in ctx.frames) if ratio>1 else None
        min_w=int(getattr(layout,'padded_local_width',0) or 0)
        peers,_=_mirror_geometry(cu,world,q_starts=q_starts,layout_compress_ratio=ratio,min_local_width=min_w)
        work=self._capture_work(ctx,kind)
        plan_items=[]
        for frame,doc,(a,z,native,material) in work:
            span=z-a;end_native=native+span;mat_delta=material-native
            per_peer=[]
            for peer in range(world):
                runs=[]
                run_s0=run_s1=run_o0=run_o1=None
                for slot,orig in enumerate(peers[peer]):
                    if native<=orig<end_native:
                        if run_s0 is None:
                            run_s0=run_s1=slot;run_o0=run_o1=orig
                        elif slot==run_s1+1 and orig==run_o1+1:
                            run_s1=slot;run_o1=orig
                        else:
                            runs.append((run_s0,run_s1+1,run_o0,run_o1+1,run_o0+mat_delta,run_o1+1+mat_delta))
                            run_s0=run_s1=slot;run_o0=run_o1=orig
                if run_s0 is not None:
                    runs.append((run_s0,run_s1+1,run_o0,run_o1+1,run_o0+mat_delta,run_o1+1+mat_delta))
                if runs:
                    per_peer.append((peer,tuple(runs)))
            plan_items.append((frame,doc,tuple(per_peer)))
        result=tuple(plan_items)
        ctx.capture_work[cache_key]=result
        return result

    @staticmethod
    def _slice_positions(metadata,source_layout,slot_a,slot_z,orig_a,orig_z):
        pos_cp=getattr(metadata,'positions_cp',None)
        if pos_cp is not None:
            return pos_cp[orig_a:orig_z]
        pos=metadata.positions
        if source_layout is not None and pos.shape[0]==source_layout.local_rows and source_layout.world_size>1:
            return pos[slot_a:slot_z]
        return pos[orig_a:orig_z]

    def _capture_swa(self,module,raw,metadata):
        from .full_compute_attention import _ops
        began=time.perf_counter();ops=_ops(self)
        ctx=self.ctx
        work=self._capture_work(ctx,'swa')
        if not work:
            return
        sharded=self._sharded_doc_runs(ctx,'swa')
        if sharded is not None:
            ev_ref=self._event(module,'native-SWA-normalized')
            nbytes_per_row=int(module.qk_head_dim)*2
            for frame,doc,per_peer in sharded:
                for peer,runs in per_peer:
                    if peer==self.owner.rank:
                        for slot_a,slot_z,orig_a,orig_z,mat_a,mat_z in runs:
                            local_raw=raw[slot_a:slot_z]
                            normalized=ops.normalize_swa(module,local_raw)
                            pos_slice=self._slice_positions(metadata,ctx.source_layout,slot_a,slot_z,orig_a,orig_z)
                            self.registry.publish(frame=frame,document=doc,kind='swa_normalized',layer=module.layer_idx,
                                payload=normalized.reshape(mat_z-mat_a,-1),row_material_positions=range(mat_a,mat_z),
                                source_positions=pos_slice,producer_event_ref=ev_ref,owner_rank=peer)
                    else:
                        for _,_,_,_,mat_a,mat_z in runs:
                            self.registry.publish_sharded_remote(frame=frame,document=doc,kind='swa_normalized',
                                layer=module.layer_idx,material_start=mat_a,material_end=mat_z,
                                producer_event_ref=ev_ref,owner_rank=peer,nbytes_per_row=nbytes_per_row)
            ctx.events.append(dict(event='actual_source_SWA_capture_completed',layer=module.layer_idx,
                capture_dispatch_wall_s=time.perf_counter()-began,sharded_capture=True,
                normalized_state_retained_for_arbitrary_target_chunk_halos=True))
            return
        full=gather_native_rows(raw,ctx.source_layout,event_ref=self._event(module,'source-swa-raw'))
        positions=getattr(metadata,'positions_cp',None)
        if positions is None:positions=metadata.positions
        for frame,doc,(a,z,native,material) in work:
            normalized=ops.normalize_swa(module,full[native:native+z-a])
            self.registry.publish(frame=frame,document=doc,kind='swa_normalized',layer=module.layer_idx,
                payload=normalized.reshape(z-a,-1),row_material_positions=range(material,material+z-a),
                source_positions=positions[native:native+z-a],producer_event_ref=self._event(module,'native-SWA-normalized'))
        ctx.events.append(dict(event='actual_source_SWA_capture_completed',layer=module.layer_idx,
            capture_dispatch_wall_s=time.perf_counter()-began,sharded_capture=False,
            normalized_state_retained_for_arbitrary_target_chunk_halos=True))

    def _capture_global_raw(self,module,raw,metadata):
        ctx=self.ctx
        if ctx.compact_state is not None:return
        # Layer 20 (C1, ratio=1): global_prenorm is an exact identity on global_raw and is
        # captured directly from PackedWkv without an extra all-gather or duplicate HBM copy.
        if self.registry.share_c1_global_raw and module.kv_compress_ratio==1:
            return
        work=self._capture_work(ctx,'global')
        if not work:
            return
        sharded=self._sharded_doc_runs(ctx,'global')
        if sharded is not None:
            ev_ref=self._event(module,'native-global-raw')
            nbytes_per_row=int(raw.shape[1])*int(raw.element_size())
            for frame,doc,per_peer in sharded:
                for peer,runs in per_peer:
                    if peer==self.owner.rank:
                        for slot_a,slot_z,orig_a,orig_z,mat_a,mat_z in runs:
                            pos_slice=self._slice_positions(metadata,ctx.source_layout,slot_a,slot_z,orig_a,orig_z)
                            self.registry.publish(frame=frame,document=doc,kind='global_raw',layer=module.layer_idx,
                                payload=raw[slot_a:slot_z],row_material_positions=range(mat_a,mat_z),
                                source_positions=pos_slice,producer_event_ref=ev_ref,owner_rank=peer)
                    else:
                        for _,_,_,_,mat_a,mat_z in runs:
                            self.registry.publish_sharded_remote(frame=frame,document=doc,kind='global_raw',
                                layer=module.layer_idx,material_start=mat_a,material_end=mat_z,
                                producer_event_ref=ev_ref,owner_rank=peer,nbytes_per_row=nbytes_per_row)
            return
        full=gather_native_rows(raw,ctx.source_layout,event_ref=self._event(module,'source-global-raw'))
        positions=getattr(metadata,'positions_cp',None)
        if positions is None:positions=metadata.positions
        for frame,doc,(a,z,native,material) in work:
            self.registry.publish(frame=frame,document=doc,kind='global_raw',layer=module.layer_idx,
                payload=full[native:native+z-a],row_material_positions=range(material,material+z-a),
                source_positions=positions[native:native+z-a],producer_event_ref=self._event(module,'native-global-raw'))

    def _capture_global_prenorm(self,module,value,metadata,*,fresh_only=False):
        ctx=self.ctx;ratio=module.kv_compress_ratio
        offsets=compressed_offsets(ctx.frames,ratio)
        positions=metadata.positions_c[module.ratio_key]
        for index,frame in enumerate(ctx.frames):
            if self.registry.is_run_draining(frame.get('run_id')):continue
            base=offsets[index];first=frame['q_start']//ratio;stop=frame['q_end']//ratio
            documents=(tuple(d for f,d in self.fresh_source_documents(ctx) if f['request_uid']==frame['request_uid'])
                       if fresh_only else frame.get('documents',()))
            for doc in documents:
                if doc.get('auto_kind')=='reuse':continue
                if (doc['input_end']-doc['input_start'])<self.min_capture_tokens:continue
                begin=max(first,(doc['input_start']+ratio-1)//ratio)
                end=min(stop,doc['input_end']//ratio)
                if begin>=end:continue
                a=base+begin-first;z=a+end-begin
                material=doc['material_start']+begin*ratio-doc['input_start']
                self.registry.publish(frame=frame,document=doc,kind='global_prenorm',layer=module.layer_idx,
                    payload=value[a:z],row_material_positions=range(material,material+(z-a)*ratio,ratio),
                    source_positions=positions[a:z],producer_event_ref=self._event(module,'native-global-compressed-prenorm'),
                    tokens_per_row=ratio)

    def fresh_source_documents(self,ctx):
        if ctx.plan is None:return ()
        cached=ctx.capture_work.get('fresh_selected')
        if cached is not None:return cached
        reused={(d['request_uid'],d['input_start'],d['input_end'],d['mechanism_material_key']) for d in ctx.plan.materials}
        selected=set(ctx.plan.selected_original_rows);result=[]
        for frame in ctx.frames:
            if self.registry.is_run_draining(frame.get('run_id')):continue
            for doc in frame.get('documents',()):
                if doc.get('auto_kind')=='reuse':continue
                if (doc['input_end']-doc['input_start'])<self.min_capture_tokens:continue
                if (frame['request_uid'],doc['input_start'],doc['input_end'],doc.get('mechanism_material_key')) in reused:continue
                if self.registry.has_complete_document(
                        frame.get('run_id'),doc,_doc_tokens(frame,doc)):
                    continue
                bounds=self._frame_rows(frame,doc)
                if bounds is None:continue
                a,z,native,material=bounds
                if all(old in selected for old in range(native,native+z-a)):
                    result.append((frame,doc))
        cached=tuple(result)
        ctx.capture_work['fresh_selected']=cached
        return cached

    def capture_selected_source(self,module,kind,value,ctx,ops=None):
        """Publish real fresh material from a mixed hot/cold native batch."""
        import torch
        if kind=='global_raw' and self.registry.share_c1_global_raw and module.kv_compress_ratio==1:
            return
        started=time.perf_counter()
        lookup=ctx.capture_work.get('selected_lookup')
        if lookup is None:
            lookup={old:new for new,old in enumerate(ctx.plan.selected_original_rows)}
            ctx.capture_work['selected_lookup']=lookup
        positions=getattr(ctx.full_metadata,'positions_cp',None)
        if positions is None:positions=ctx.full_metadata.positions
        world=int(getattr(self.owner,'world',1) or 1)
        use_shard=bool(self.sharded_capture and world>1 and kind in ('swa_normalized','global_raw'))
        ev_ref=self._event(module,'actual-fresh-selected-'+kind)
        count=0
        for frame,doc in self.fresh_source_documents(ctx):
            hi=doc['input_end']
            bounds=self._frame_rows(frame,doc,hi=max(doc['input_start'],hi))
            if bounds is None:continue
            a,z,native,material=bounds
            span=z-a
            if use_shard:
                # Partition mixed-batch cold documents evenly across CP ranks (1/world HBM per rank).
                base_chunk=max(1,(span+world-1)//world)
                nbytes_per_row=(int(module.qk_head_dim)*2 if kind=='swa_normalized'
                                else int(value.shape[1])*int(value.element_size()))
                for peer in range(world):
                    off_a=peer*base_chunk
                    off_z=min(span,off_a+base_chunk)
                    if off_a>=off_z:continue
                    mat_a,mat_z=material+off_a,material+off_z
                    if peer==self.owner.rank:
                        selected=_host_tensor([lookup[i] for i in range(native+off_a,native+off_z)],
                                              device=value.device,dtype=torch.long)
                        from .accel_backend import safe_index_select
                        payload=safe_index_select(value,0,selected)
                        if kind=='swa_normalized':payload=ops.normalize_swa(module,payload)
                        self.registry.publish(frame=frame,document=doc,kind=kind,layer=module.layer_idx,
                            payload=payload.reshape(off_z-off_a,-1),row_material_positions=range(mat_a,mat_z),
                            source_positions=positions[native+off_a:native+off_z],
                            producer_event_ref=ev_ref,owner_rank=peer)
                    else:
                        self.registry.publish_sharded_remote(frame=frame,document=doc,kind=kind,
                            layer=module.layer_idx,material_start=mat_a,material_end=mat_z,
                            producer_event_ref=ev_ref,owner_rank=peer,nbytes_per_row=nbytes_per_row)
            else:
                selected=_host_tensor([lookup[i] for i in range(native,native+span)],device=value.device,dtype=torch.long)
                from .accel_backend import safe_index_select
                payload=safe_index_select(value,0,selected)
                if kind=='swa_normalized':payload=ops.normalize_swa(module,payload)
                self.registry.publish(frame=frame,document=doc,kind=kind,layer=module.layer_idx,
                    payload=payload.reshape(span,-1),row_material_positions=range(material,material+span),
                    source_positions=positions[native:native+span],
                    producer_event_ref=ev_ref)
            count+=span
        if count:ctx.events.append(dict(event='actual_fresh_material_capture_in_mixed_batch',layer=module.layer_idx,
            kind=kind,actual_source_rows=count,capture_dispatch_wall_s=time.perf_counter()-started,
            sharded_capture=use_shard,
            source_rows_physically_executed=True,extra_model_forwards=0))

    def _event(self,module,kind):
        return 'native:'+self.ctx.batch_id+':layer:'+str(module.layer_idx)+':'+kind

    @staticmethod
    def private_owner_id(document):
        return document['request_uid']+':full-pic-material:'+digest(dict(
            input_start=document['input_start'],input_end=document['input_end'],
            state_receipt_ref=document['state_receipt_ref']))

    def try_source_location(self,ctx,document,kind,layer,material_position):
        """Zero-exception lookup of a pinned donor page row; returns None on phase miss."""
        if ctx.source_lease is None or ctx.source_values is None:
            raise RuntimeError('Source lookup requires a live borrowed bundle')
        cache_key=(document['state_receipt_ref'],kind,layer)
        bins=ctx.source_page_bins.get(cache_key)
        if bins is None:
            bundle=self.registry.bundle(document['state_receipt_ref'])
            bins={}
            for page in self.registry.state_pages(bundle,kind,layer):
                if page.key not in ctx.source_values:
                    continue
                for bucket in range(page.material_start//128,(page.material_end-1)//128+1):
                    bins.setdefault(bucket,[]).append(page)
            ctx.source_page_bins[cache_key]=bins
        for page in bins.get(material_position//128,()):
            if (page.material_start<=material_position<page.material_end
                    and (material_position-page.material_start)%page.tokens_per_row==0):
                index=(material_position-page.material_start)//page.tokens_per_row
                return page,index
        return None

    def source_location(self,ctx,document,kind,layer,material_position):
        # Peers collectively hold these published pages until finish_model.
        # Bins contain only page descriptors, in the registry's original order
        # so an overlap or rephased compression group keeps the same donor.
        loc=FullComputeRuntime.try_source_location(self,ctx,document,kind,layer,material_position)
        if loc is not None:
            return loc
        raise PageError('Required actual source '+kind+' row is absent from the pinned bundle')

    def get_prefetched_swa_halo(self,ctx,layer,doc_runs,total_halo,dim,dtype,device):
        """Batch-gather all deep layers' SWA donor halos in ONE CP all_reduce instead of 37."""
        if not doc_runs or total_halo<=0 or ctx.source_lease is None or ctx.source_values is None:
            return None
        cache_key=('_prefetched_swa_halos',total_halo,dim)
        cached=ctx.capture_work.get(cache_key)
        if cached is not None:
            if cached is False:
                return None
            idx=layer-self.first_layer
            if 0<=idx<cached.shape[0]:
                return cached[idx]
            return None
        num_layers=self.last_layer-self.first_layer+1
        if num_layers<=1:
            ctx.capture_work[cache_key]=False
            return None
        # Plan all layers up front; fall back cleanly if any layer is absent (e.g. partial fixture).
        per_layer_segs=[]
        has_sharded=False
        sample_dtype=dtype
        for lyr in range(self.first_layer,self.last_layer+1):
            layer_segs=[]
            for document,start,end,dst_start in doc_runs:
                if start>=end:
                    continue
                bundle=self.registry.bundle(document['state_receipt_ref'])
                cursor=start
                for page in self.registry.state_pages(bundle,'swa_normalized',lyr):
                    a,z=max(cursor,page.material_start),min(end,page.material_end)
                    if a>=z:continue
                    if a>cursor or page.tokens_per_row!=1:
                        ctx.capture_work[cache_key]=False
                        return None
                    if page.owner_rank is not None:
                        has_sharded=True
                    elif page.key in ctx.source_values:
                        sample_dtype=ctx.source_values[page.key].dtype
                    if page.owner_rank==self.owner.rank and page.key in ctx.source_values:
                        sample_dtype=ctx.source_values[page.key].dtype
                    layer_segs.append((page,a,z,dst_start+a-start,dst_start+z-start))
                    cursor=z
                    if cursor==end:break
                if cursor!=end:
                    ctx.capture_work[cache_key]=False
                    return None
            per_layer_segs.append(layer_segs)
        import torch
        buf=torch.zeros((num_layers,total_halo,dim),dtype=sample_dtype,device=device) if has_sharded else torch.empty((num_layers,total_halo,dim),dtype=sample_dtype,device=device)
        for li,layer_segs in enumerate(per_layer_segs):
            dst_layer=buf[li]
            if not has_sharded:
                for page,a,z,dst_a,dst_z in layer_segs:
                    dst_layer[dst_a:dst_z].copy_(
                        ctx.source_values[page.key][a-page.material_start:z-page.material_start])
            else:
                for page,a,z,dst_a,dst_z in layer_segs:
                    if page.owner_rank==self.owner.rank or (page.owner_rank is None and self.owner.rank==0):
                        dst_layer[dst_a:dst_z].copy_(
                            ctx.source_values[page.key][a-page.material_start:z-page.material_start])
        if has_sharded:
            group=(ctx.compact_state.layout.group if ctx.compact_state is not None
                   else (ctx.source_layout.group if ctx.source_layout is not None else None))
            from .accel_backend import reduce_sum_in_place
            reduce_sum_in_place(buf,group)
        ctx.capture_work[cache_key]=buf
        idx=layer-self.first_layer
        return buf[idx] if 0<=idx<buf.shape[0] else None

    def source_row(self,ctx,document,kind,layer,material_position,*,with_page=False):
        page,index=self.source_location(ctx,document,kind,layer,material_position)
        row=ctx.source_values[page.key][index]
        return (row,page,index) if with_page else row

    def gather_source_intervals(self,ctx,doc_runs,kind,layer,destination):
        """Materialize one or more donor intervals into ``destination``, handling CP-sharded pages."""
        if not doc_runs:
            return
        planned=[]
        has_sharded=False
        for document,start,end,destination_start in doc_runs:
            if start>=end:
                continue
            bundle=self.registry.bundle(document['state_receipt_ref'])
            cursor=start
            segs=[]
            for page in self.registry.state_pages(bundle,kind,layer):
                a,z=max(cursor,page.material_start),min(end,page.material_end)
                if a>=z:continue
                if a>cursor or page.tokens_per_row!=1:
                    raise PageError('Source interval has an unqualified gap or compressed row geometry')
                if page.owner_rank is not None:
                    has_sharded=True
                segs.append((page,a,z,destination_start+a-start,destination_start+z-start))
                cursor=z
                if cursor==end:break
            if cursor!=end:
                raise PageError('Required actual source interval is absent from the pinned bundle')
            planned.extend(segs)
        if not has_sharded:
            for page,a,z,dst_a,dst_z in planned:
                destination[dst_a:dst_z].copy_(
                    ctx.source_values[page.key][a-page.material_start:z-page.material_start])
            return
        destination.zero_()
        for page,a,z,dst_a,dst_z in planned:
            if page.owner_rank==self.owner.rank or (page.owner_rank is None and self.owner.rank==0):
                destination[dst_a:dst_z].copy_(
                    ctx.source_values[page.key][a-page.material_start:z-page.material_start])
        group=(ctx.compact_state.layout.group if ctx.compact_state is not None
               else (ctx.source_layout.group if ctx.source_layout is not None else None))
        from .accel_backend import reduce_sum_in_place
        reduce_sum_in_place(destination,group)

    def copy_source_interval(self,ctx,document,kind,layer,start,end,destination,destination_start):
        self.gather_source_intervals(ctx,((document,start,end,destination_start),),kind,layer,destination)

    def deep_attention(self,module,packed,bf16,cache,metadata,cross,ctx):
        from .full_compute_attention import deep_attention
        return deep_attention(self,module,packed,bf16,cache,metadata,cross,ctx)

    def record_executed_layer(self,ctx,layer_idx,actual_local_rows=None):
        if ctx is None:return
        if ctx is not self.ctx or ctx.finished:raise PageError('Decoder accounting is outside the native model context')
        ctx.executed_layers.append(layer_idx)
        if ctx.compact_state is not None and layer_idx>=self.first_layer and (
                self.cfg.get('cpu_fixture') is True or os.environ.get('REDKNOT_VERBOSE_EVENTS')=='1'):
            ctx.events.append(dict(event='actual_compact_decoder_layer_completed',layer=layer_idx,
                original_global_rows=ctx.plan.total_original_rows,
                actual_global_decoder_rows=len(ctx.plan.selected_original_rows),
                actual_local_decoder_rows=actual_local_rows,
                deep_Q_attention_FFN_rows_skipped=ctx.plan.total_original_rows-len(ctx.plan.selected_original_rows),
                interpretation='rows physically absent from this completed decoder call; not a measured FLOP/s or latency gain'))

    def finish_model(self,ctx,executed_layers=(),success=True):
        if ctx is None:return None
        if ctx is not self.ctx or ctx.finished:raise PageError('Full-compute model context is not live')
        errors=[]
        # Drop aliases, prefetched halo slabs, and the canonical read lease before
        # exact private retirement. The CP store owns collective all-rank ACKs.
        ctx.global_banks.clear();ctx.source_page_bins.clear();ctx.capture_work.clear();ctx.source_values=None
        if hasattr(ctx,'_swa_halo_plan_cache'):
            ctx._swa_halo_plan_cache.clear()
        if ctx.source_stack is not None:
            try:ctx.source_stack.close()
            except BaseException as error:errors.append(type(error).__name__+': '+str(error))
            finally:ctx.source_stack=None
        if ctx.source_lease is not None:
            try:self.owner.allocator.release_lease(ctx.source_lease.lease_id)
            except BaseException as error:errors.append(type(error).__name__+': '+str(error))
            finally:ctx.source_lease=None
        for manager,operation_id in ctx.prepared_writes:
            plan=manager.get_plan(operation_id)
            try:
                if plan.status=='PREPARED':manager.abort_write(operation_id)
                elif plan.status=='ISSUED':self.owner.store.cleanup_write(manager,plan)
            except BaseException as error:errors.append(type(error).__name__+': '+str(error))
        if ctx.managers:
            sorted_mgrs=sorted(ctx.managers.items())
            batch_rel=getattr(self.owner.store,'release_requests_batch',None)
            if callable(batch_rel) and len(sorted_mgrs)>1:
                try:batch_rel(sorted_mgrs)
                except BaseException as error:errors.append(type(error).__name__+': '+str(error))
            else:
                for uid,manager in sorted_mgrs:
                    try:self.owner.store.release_request(manager,uid)
                    except BaseException as error:errors.append(type(error).__name__+': '+str(error))
        completed=set(ctx.executed_layers)|set(executed_layers)
        expected=set(range(self.first_layer,self.last_layer+1))
        full_completed=success and expected<=completed
        saved=(ctx.plan.total_original_rows-len(ctx.plan.selected_original_rows))*len(expected) if ctx.compact_state is not None and full_completed else 0
        from deepinfer.redknot.runtime.service.model_observation import observed_rows
        is_cpu_fixture=self.cfg.get('cpu_fixture') is True
        pub_events=list(self.registry.events)
        receipt=dict(schema='actual-native-full-compute-PIC-v1',batch_id=ctx.batch_id,
            request_reuse=observed_rows(ctx,full_completed,success and not errors),
            cp_rank=self.owner.rank,logical_requests=len(ctx.frames),success=bool(success),
            actual_deep_decoder_complete=full_completed,full_compute_pic_active=ctx.compact_state is not None,
            deep_decoder_row_layer_executions_skipped=saved,
            original_model_first_layers_retained=self.first_layer,
            source_capture_reference_forwards=0,extra_numerical_model_checks=0,
            elapsed_accounting_is_not_a_QPS_measurement=True,
            actual_model_context_wall_s=time.perf_counter()-ctx.started_wall_s,
            row_layer_savings_are_not_full_prefill_FLOPs=True,
            canonical_cache_resident_bytes=self.owner.allocator.canonical_resident_bytes(self.owner.rank),
            events=ctx.events if (ctx.compact_state is not None or is_cpu_fixture) else [],
            private_cleanup_errors=errors,
            state_publication_event_count=len(pub_events),
            state_publication_events=pub_events if is_cpu_fixture else [])
        self.registry.events.clear();ctx.finished=True;self.ctx=None
        self.owner._batch=None;self.owner._members=[]
        if self.owner.rank==0:
            record_cp0_request_reuse(ctx.batch_id,receipt['request_reuse'])
        if self.owner.rank==0 or is_cpu_fixture or self.cfg.get('write_all_rank_receipts',False):
            destination=Path(self.owner.receipt_dir)/('full-compute-'+digest(ctx.batch_id)[:20]+'-cp'+str(self.owner.rank)+'.json')
            if is_cpu_fixture or not self.async_receipts:
                destination.write_text(json.dumps(receipt,ensure_ascii=False,separators=(',',':'))+'\n')
            else:
                def _write_receipt(dest=destination,rec=receipt):
                    dest.write_text(json.dumps(rec,ensure_ascii=False,separators=(',',':'))+'\n')
                global _RECEIPT_WRITER
                with _RECEIPT_WRITER_LOCK:
                    if _RECEIPT_WRITER is None:
                        _RECEIPT_WRITER=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rk-receipt')
                        atexit.register(flush_async_receipts)
                    writer=_RECEIPT_WRITER
                writer.submit(_write_receipt)
        if errors:raise PageError('Full-compute private cleanup incomplete: '+str(errors))
        return receipt


from .control_plane import compressed_offsets, state_slots
