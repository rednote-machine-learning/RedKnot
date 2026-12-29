"""One native CP8/EP8/DP1 engine with bounded continuous HTTP admission."""
from __future__ import annotations

from dataclasses import dataclass,field
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import uuid

from .engine_bridge import NativeEnginePort,TokenRequest,token_digest
from .parallel_prefix import ParallelNativePrefix,load_bridge
from deepinfer.redknot.runtime.service.native_live_stream import accepted


@dataclass
class Pending:
    request:TokenRequest
    context:dict
    result:queue.Queue=field(default_factory=queue.Queue)
    output_ids:list=field(default_factory=list)
    admitted_epoch_ns:int|None=None
    first_token_epoch_ns:int|None=None
    scheduled_P:int=0
    sequence_id:int|None=None


@dataclass
class _ReleaseTaskCmd:
    run_id:str
    reason:str='explicit_task_end'
    result:queue.Queue=field(default_factory=queue.Queue)


@dataclass
class _DemoteRunCmd:
    run_id:str
    reason:str='hbm_to_ssd_demote'
    async_write:bool=True
    result:queue.Queue=field(default_factory=queue.Queue)


@dataclass
class _PrefetchSsdCmd:
    run_id:str
    result:queue.Queue|None=None


@dataclass
class _GcSsdCmd:
    ttl_s:float|None=None
    force_expire:bool=False
    result:queue.Queue=field(default_factory=queue.Queue)


@dataclass
class _AbortRequestCmd:
    request_uid:str


class NativeOwner:
    def __init__(self,config,record,*,on_task_release=None):
        self.config=config;self.record=record;self.on_task_release=on_task_release
        self.pending=queue.Queue();self.active={}
        self.completed=[];self._unbroadcast_completed=[];self._completed_by_run={};self.failed=None;self.stopping=False;self.step_number=0
        self.max_num_seqs=int(config.get('max_num_seqs',4))
        self.task_idle_ttl_s=float(config.get('task_idle_ttl_s',0.0) or 0.0)
        self.demote_on_idle_ttl=bool(config.get('demote_on_idle_ttl',False))
        self._task_last_activity={}
        self._demoted_runs=set()
        self._draining_tasks={}
        self._hbm_calibration=None
        repo_root=str(Path(__file__).resolve().parents[4])
        if repo_root not in sys.path:
            sys.path.insert(0,repo_root)
        try:
            from deepinfer.redknot.KVCacheManager import CompactionAwareAdmissionQueue
        except Exception:
            from deepinfer.redknot.runtime.head_pic.native.head_brick_router import CompactionAwareAdmissionQueue
        self._admission_queue=CompactionAwareAdmissionQueue()
        self.auto_matcher=None
        if config.get('auto_reuse_enabled',True) and config.get('strategy')=='native_prefix_plus_unified':
            from deepinfer.redknot.runtime.service.auto_span_matcher import AutoSpanMatcher
            self.auto_matcher=AutoSpanMatcher(
                anchor_len=int(config.get('auto_anchor_len',32)),
                anchor_stride=int(config.get('auto_anchor_stride',32)),
                retained_head_tokens=int(config.get('full_pic_retained_head_tokens',128)),
                retained_tail_tokens=int(config.get('full_pic_retained_tail_tokens',128)),
                min_skip_tokens=int(config.get('auto_min_skip_tokens',32)),
                min_publish_tokens=int(config.get('auto_min_publish_tokens',256)),
                cross_run_reuse=bool(config.get('cross_run_reuse',False)),
            )
        self._operator_deep_skips={}
        self._total_operator_deep_skipped=0
        self._total_requests_completed=0
        self._total_prompt_tokens=0
        self._total_prefix_tokens=0
        self._released_tasks_count=0
        self._total_released_hbm_bytes=0
        self._total_released_prefix_bytes=0

    def initialize(self,config_path):
        cfg=self.config
        # These settings precede any torch/CUDA/model import and are identical
        # in prefix-only and unified arms.
        os.environ['REDKNOT_NATIVE_SERVICE_CONFIG']=str(Path(config_path).resolve())
        for p in (cfg['gated_repo'],cfg['native_repo'],cfg['package_root'],str(Path(cfg['native_repo'])/'examples')):
            if p and p not in sys.path:
                sys.path.insert(0,p)
        from deepinfer.redknot.runtime.head_pic.native.accel_backend import sync_visible_devices
        sync_visible_devices(cfg['GPU_resources']['device_ids'])
        os.environ['DEEPINFER_NUM_STATE_SLOTS_RATIO']=str(cfg['native_state_slots_ratio'])
        os.environ['DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE']='off'
        from _config import create_llm,setup_common_env
        setup_common_env(model_name=cfg['model_path'],sampler_force_topk=1024,
                         set_override_experts=False,enable_eplb=False)
        from . import worker_bootstrap
        worker_bootstrap.install()
        import deepinfer.engine.llm_engine as engine_module
        engine_module._spawn_worker=worker_bootstrap.cp_worker
        begun=time.time_ns()
        self.llm=create_llm(cfg['model_path'],0,ep_size=8,cp_size=8,data_parallel_size=1,
            max_num_seqs=self.max_num_seqs,max_num_batched_tokens=cfg.get('max_num_batched_tokens',8192),
            max_model_len=cfg.get('max_model_len',270336),
            gpu_memory_utilization=cfg.get('gpu_memory_utilization',.60),
            env={'DEEPINFER_NUM_STATE_SLOTS_RATIO':str(cfg['native_state_slots_ratio']),
                 'DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE':'off'})
        self.engine=self.llm.llm_engine;self.port=NativeEnginePort(self.engine)
        actual_parallel=self.engine.parallel_config
        actual_slots=int(self.engine.scheduler_config.max_num_seqs)
        if (actual_parallel.context_parallel_size!=8 or actual_parallel.data_parallel_size!=1
                or actual_parallel.expert_parallel_size!=8 or actual_slots!=self.max_num_seqs):
            raise RuntimeError(f'Initialized native engine differs from CP8/EP8/DP1 slots{self.max_num_seqs}')
        bootstrap_files=[Path(cfg['receipt_dir'])/('worker-bootstrap-cp'+str(rank)+'.json') for rank in range(8)]
        if not all(p.is_file() for p in bootstrap_files):raise RuntimeError('Not every actual CP worker installed the native hook')
        mode=cfg.get('pic_compute_mode','off');full=mode=='full'
        reports=[json.loads(p.read_text()) for p in bootstrap_files]
        if any(r.get('pic_compute_mode')!=mode or
                r.get('full_compute_model_hook',{}).get('installed') is not full for r in reports):
            raise RuntimeError('Actual CP worker full-compute hook installation differs from strategy')
        capture_files=[Path(cfg['receipt_dir'])/('capture-cp'+str(rank)+'.json') for rank in range(8)]
        deadline=time.monotonic()+60
        while not all(p.is_file() for p in capture_files) and time.monotonic()<deadline:
            time.sleep(.05)
        captures=[json.loads((Path(cfg['receipt_dir'])/('capture-cp'+str(rank)+'.json')).read_text()) for rank in range(8)]
        if any(r['cp_rank']!=rank or r['nextn']!=5 or not r['main_captured'] or not r['draft_captured']
               for rank,r in enumerate(captures)):
            raise RuntimeError('Incomplete per-rank native speculative graph capture')
        self.bridge=load_bridge(cfg['prefix_host_bridge'])
        self.prefix=ParallelNativePrefix(self.engine,self.bridge,
            budget_bytes=cfg['native_prefix_budget_bytes'],
            cross_scope_reuse=bool(cfg.get('cross_run_reuse',False)))
        self.record(event='actual_cold_native_prefix',native_anchor_count=len(self.prefix.anchors),
                    native_anchor_bytes=self.prefix._usage()['bytes'],process_pid=os.getpid())
        if (cfg.get('head_cache_mode','fixed')=='auto_hbm'
                and cfg['strategy'] in ('native_prefix_plus_unified','tp_prefix')):
            self._hbm_calibration=self.engine.driver_worker.run_workers(
                'redknot_calibrate_hbm_budget',
                reserve_bytes=int(cfg.get('hbm_reserve_bytes',4<<30)),
                min_bytes=int(cfg.get('head_cache_min_bytes',256<<20)),
                max_bytes=cfg.get('head_cache_max_bytes'),
            )
            if isinstance(self._hbm_calibration,dict) and 'uniform_budget_bytes' in self._hbm_calibration:
                self.config['head_cache_bytes']=int(self._hbm_calibration['uniform_budget_bytes'])
            self.record(event='actual_hbm_budget_calibrated',calibration=self._hbm_calibration)
        self.original_step=self.engine._execute_model_async_step
        self.engine._execute_model_async_step=self._observe_step
        self.thread=threading.Thread(target=self._run,name='native-CP8-owner',daemon=True)
        self.thread.start()
        return dict(native_engine_initialized=True,CP=8,EP=8,DP=1,actual_max_num_seqs=actual_slots,
            initialized_epoch_ns=time.time_ns(),initialization_started_epoch_ns=begun,
            direct_or_S1_runtime_installed=False,numerical_reference_model_passes=0,
            native_prefix_enabled=True,batching='native_continuous_admission_single_owner',
            pic_compute_mode=mode,full_compute_model_hook_installed=full,
            head_cache_mode=cfg.get('head_cache_mode','fixed'),
            calibrated_head_cache_bytes_per_rank=(
                self._hbm_calibration.get('uniform_budget_bytes')
                if isinstance(self._hbm_calibration,dict) else cfg.get('head_cache_bytes')
            ),
            task_lifecycle_release=True,
            task_idle_ttl_s=self.task_idle_ttl_s,
            actual_full_compute_worker_hooks=sum(r['full_compute_model_hook']['installed'] is True for r in reports),
            actual_CP_worker_hook_receipts=[str(p) for p in bootstrap_files])

    def _observe_step(self,seqs,outputs):
        is_prompt=bool(outputs.prompt_run);frames=[];captures=[];native_row=0
        # Native LLMEngine.step passes SequenceMetadata here.  Its corresponding
        # live ownership objects are SchedulerOutputs.scheduled_seqs, emitted
        # in exactly the same schedule order (llm_engine.py:910-912).  Bridge
        # state/fork ownership accepts Sequence, never SequenceMetadata.
        if len(seqs)!=len(outputs.scheduled_seqs):
            raise RuntimeError('Native metadata/live Sequence batch lengths differ')
        for metadata,sequence in zip(seqs,outputs.scheduled_seqs):
            if metadata.is_placeholder:continue
            if (metadata.request_id!=sequence.request_id or
                    int(metadata.seq_id)!=int(sequence.seq_id)):
                raise RuntimeError('Native metadata/live Sequence binding differs')
            uid=metadata.request_id
            if uid not in self.active:
                continue
            item=self.active[uid];desc=dict(self.bridge.sequence_descriptor(sequence))
            lo,hi=int(metadata.seqlen_k-metadata.seqlen_q),int(metadata.seqlen_k)
            if is_prompt:self.prefix.active[uid].ranges.append(dict(q_start=lo,q_end=hi))
            base=(item.context if is_prompt else {k:item.context.get(k) for k in
                ('run_id','session_id','agent_role','model_id')})
            frame=dict(base,request_uid=uid,native_request_id=uid,
                engine_seq_id=int(sequence.seq_id),engine_state_id=int(desc['state_id']),
                q_start=lo,q_end=hi,is_prompt=is_prompt,native_prefix_tokens=item.scheduled_P,
                input_start=lo,input_end=hi,native_rows=[native_row,native_row+int(metadata.seqlen_q)],
                evidence_ref='native-scheduled-sequence:'+str(self.step_number)+':'+str(sequence.seq_id),
                input_ids_sha256=item.context.get('input_ids_sha256') or token_digest(item.request.prompt_token_ids))
            native_row+=int(metadata.seqlen_q)
            if is_prompt:
                ptoks=item.request.prompt_token_ids
                frame['prompt_len']=len(ptoks)
                docs=frame.get('documents') or ()
                if docs:
                    compact_docs=[]
                    for d in docs:
                        da=int(d['input_start']);dz=int(d['input_end'])
                        if min(hi,dz)>max(lo,da):
                            cd=dict(d)
                            span_sha=d.get('span_token_ids_sha256')
                            donor_uid=d.get('donor_request_uid')
                            if d.get('auto_kind')=='reuse' and donor_uid and d.get('material_version'):
                                # AutoSpanMatcher already verified exact token-by-token equality against donor_uid[mat_start:mat_end].
                                cd['_verified_donor_slice']=(donor_uid,int(d['material_start']),int(d['material_end']),d['material_version'])
                            elif (d.get('auto_kind')=='reuse' and span_sha
                                    and span_sha==d.get('material_version')):
                                cd['_token_ids_sha256_verified']=span_sha
                            else:
                                import array as _arr
                                cd['_token_ids_u32']=_arr.array('I',ptoks[da:dz]).tobytes()
                            compact_docs.append(cd)
                    frame['documents']=compact_docs
                frame['input_ids']=()
            frames.append(frame)
            if is_prompt:captures.append((dict(self.bridge.metadata_descriptor(metadata)),sequence))
        is_unified_prompt=is_prompt and self.config['strategy'] in ('native_prefix_plus_unified','tp_prefix')
        delta_completed=list(self._unbroadcast_completed) if is_unified_prompt else []
        sidecar=dict(schema='head-pic-native-batch-sidecar-v1',
            batch_id='native-step-'+str(self.step_number),native_step=self.step_number,
            batch_uid='native-step-'+str(self.step_number),native_step_id='native-step-'+str(self.step_number),
            evidence_ref='actual-LLMEngine._execute_model_async_step:'+str(self.step_number),
            strategy=self.config['strategy'],model_id=self.config['model_id'],
            started_epoch_ns=time.time_ns(),frames=frames,completed_requests=delta_completed,
            draining_runs=sorted(self._draining_tasks))
        if is_unified_prompt:
            self._unbroadcast_completed.clear()
            from deepinfer.redknot.runtime.head_pic.native.material_registry import set_native_batch_sidecar
            set_native_batch_sidecar(sidecar)
        self.record(event='native_step_scheduled',batch_id=sidecar['batch_id'],
            native_step=self.step_number,is_prompt=is_prompt,
            frames=[{k:f[k] for k in ('request_uid','native_request_id','engine_seq_id',
                'engine_state_id','q_start','q_end','native_prefix_tokens','input_ids_sha256')}
                for f in frames])
        result=self.original_step(seqs,outputs)
        if captures and getattr(self.engine.driver_worker,'prev_step_state',None) is not None:
            needs_commit=any(
                (act:=self.prefix.active.get(seq.request_id)) is not None
                and int(meta['seqlen_k']) in act.targets
                and meta['is_prompt'] and not meta['is_placeholder']
                for meta,seq in captures
            )
            if needs_commit and hasattr(self.engine,'flush_inflight_reqs'):
                import numpy as np
                flushed=self.engine.flush_inflight_reqs()
                if len(flushed):
                    result=np.concatenate((result,flushed)) if len(result) else flushed
        for metadata,sequence in captures:self.prefix.capture(metadata,sequence)
        if is_prompt and self.config.get('pic_compute_mode')=='full':
            try:
                from deepinfer.redknot.runtime.head_pic.native.full_compute_runtime import pop_cp0_request_reuse
                reuse_rows=pop_cp0_request_reuse(sidecar['batch_id'])
                if reuse_rows is None:
                    from deepinfer.redknot.runtime.head_pic.model import digest as _rk_digest
                    rpath=Path(self.config['receipt_dir'])/('full-compute-'+_rk_digest(sidecar['batch_id'])[:20]+'-cp0.json')
                    if rpath.is_file():
                        reuse_rows=json.loads(rpath.read_text()).get('request_reuse',())
                for row in (reuse_rows or ()):
                    if row.get('operator_verified_deep_skip'):
                        sk=sum(b-a for a,b in row.get('deep_skipped_target_spans',()))
                        if sk>0:
                            ruid=row['request_uid']
                            self._operator_deep_skips[ruid]=self._operator_deep_skips.get(ruid,0)+sk
            except Exception as exc:
                self.record(event='operator_receipt_parse_error',batch_id=sidecar.get('batch_id'),error=repr(exc))
        self.step_number+=1
        return result

    def submit(self,request,context):
        if self.failed:raise RuntimeError(self.failed)
        request.validate(self.config.get('max_model_len',270336))
        item=Pending(request,context);self.pending.put(item)
        while True:
            try:
                result=item.result.get(timeout=1)
                break
            except queue.Empty:
                if self.failed or not self.thread.is_alive():
                    raise RuntimeError(self.failed or 'Native engine owner thread exited')
        if isinstance(result,BaseException):raise result
        return result

    def release_task(self,run_id,*,reason='explicit_task_end'):
        """Synchronously drain and release all HBM/control-plane KV cache for ``run_id``."""
        target=str(run_id or '').strip()
        if not target:raise ValueError('Nonempty run_id/task is required for task KV release')
        if self.failed:raise RuntimeError(self.failed)
        cmd=_ReleaseTaskCmd(target,reason)
        self.pending.put(cmd)
        while True:
            try:
                result=cmd.result.get(timeout=1)
                break
            except queue.Empty:
                thread=getattr(self,'thread',None)
                if self.failed or (thread is not None and not thread.is_alive()):
                    raise RuntimeError(self.failed or 'Native engine owner thread exited')
        if isinstance(result,BaseException):raise result
        return result

    def _wait_cmd(self,cmd):
        self.pending.put(cmd)
        while True:
            try:
                result=cmd.result.get(timeout=1)
                break
            except queue.Empty:
                thread=getattr(self,'thread',None)
                if self.failed or (thread is not None and not thread.is_alive()):
                    raise RuntimeError(self.failed or 'Native engine owner thread exited')
        if isinstance(result,BaseException):raise result
        return result

    def demote_run_to_ssd(self,run_id,*,reason='http_hbm_to_ssd_demote',async_write=True):
        """Offload completed HBM KV bundles of `run_id` to per-rank SSD and free GPU HBM (keeping SSD warm)."""
        target=str(run_id or '').strip()
        if not target:raise ValueError('Nonempty run_id required for HBM->SSD demote')
        if self.failed:raise RuntimeError(self.failed)
        return self._wait_cmd(_DemoteRunCmd(target,reason,bool(async_write)))

    def prefetch_ssd_run(self,run_id,*,wait=False):
        """Dispatch async SSD -> host prefetch on all 8 CP workers for `run_id`."""
        target=str(run_id or '').strip()
        if not target or self.failed:
            return dict(run_id=target,dispatched=False)
        if not wait:
            self.pending.put(_PrefetchSsdCmd(target,result=None))
            return dict(run_id=target,dispatched=True,async_queued=True)
        return self._wait_cmd(_PrefetchSsdCmd(target,result=queue.Queue()))

    def gc_ssd(self,*,ttl_s=None,force_expire=False):
        """Run KVLifecycleReaper SSD expiry sweep across all 8 CP workers and clean expired AutoSpanMatcher scopes."""
        if self.failed:raise RuntimeError(self.failed)
        return self._wait_cmd(_GcSsdCmd(ttl_s=ttl_s,force_expire=bool(force_expire)))

    def abort_request(self,request_uid):
        """Non-blocking abort of a disconnected client request to immediately reclaim its engine slot."""
        uid=str(request_uid or '').strip()
        if not uid or self.stopping or self.failed:
            return
        self.pending.put(_AbortRequestCmd(uid))

    def _execute_demote_run(self,run_id,reason,*,async_write=True):
        target=str(run_id)
        if target in self._active_runs():
            return dict(run_id=target,status='busy_active_run',offloaded_bundles=0,
                        ssd_bytes_all_ranks=0,released_hbm_bytes_all_ranks=0)
        began=time.perf_counter()
        prefix_receipt=None
        if hasattr(self,'prefix') and hasattr(self.prefix,'release_scope'):
            prefix_receipt=self.prefix.release_scope(target)
        worker_receipt=dict(run_id=target,skipped=True,offloaded_bundles=0,
                            ssd_bytes_all_ranks=0,released_hbm_bytes_all_ranks=0)
        engine=getattr(self,'engine',None)
        driver=getattr(engine,'driver_worker',None) if engine is not None else None
        if (driver is not None and hasattr(driver,'run_workers')
                and self.config.get('strategy') in ('native_prefix_plus_unified','tp_prefix')):
            worker_receipt=driver.run_workers(
                'redknot_demote_run_to_ssd',
                run_id=target,
                completed_requests=list(self.completed),
                empty_cache=self._should_empty_cache_on_release(),
                async_write=bool(async_write),
            )
        if int((worker_receipt or {}).get('offloaded_bundles',0))>0:
            self._demoted_runs.add(target)
        receipt=dict(
            schema='redknot-task-hbm-to-ssd-demote-v1',
            run_id=target,reason=reason,status='demoted_to_ssd',
            elapsed_s=round(time.perf_counter()-began,6),
            prefix=prefix_receipt,
            auto_matcher_retained=True,
            worker_ssd_demote=worker_receipt,
        )
        self.record(event='task_kv_demoted_to_ssd',receipt=receipt)
        return receipt

    def _execute_prefetch_ssd(self,run_id):
        target=str(run_id)
        engine=getattr(self,'engine',None)
        driver=getattr(engine,'driver_worker',None) if engine is not None else None
        if (driver is not None and hasattr(driver,'run_workers')
                and self.config.get('strategy') in ('native_prefix_plus_unified','tp_prefix')):
            return driver.run_workers('redknot_prefetch_ssd_run',run_id=target)
        return dict(run_id=target,skipped=True,tickets_all_ranks=0)

    def _execute_gc_ssd(self,ttl_s,force_expire):
        engine=getattr(self,'engine',None)
        driver=getattr(engine,'driver_worker',None) if engine is not None else None
        worker_rec=dict(skipped=True,deleted_bundles=0,freed_ssd_bytes_all_ranks=0,fully_expired_runs=[])
        if (driver is not None and hasattr(driver,'run_workers')
                and self.config.get('strategy') in ('native_prefix_plus_unified','tp_prefix')):
            worker_rec=driver.run_workers('redknot_gc_ssd',ttl_s=ttl_s,force_expire=bool(force_expire))
        expired_runs=list((worker_rec or {}).get('fully_expired_runs') or ())
        for rid in expired_runs:
            self._demoted_runs.discard(rid)
            self._task_last_activity.pop(rid,None)
            if self.auto_matcher is not None:
                self.auto_matcher.release_run(rid)
        return dict(schema='redknot-worker-ssd-gc-receipt-v1',worker_gc=worker_rec,
                    auto_matcher_cleaned_runs=expired_runs)

    def _dispatch_control_cmd(self,item):
        if isinstance(item,_ReleaseTaskCmd):
            self._handle_release_cmd(item)
            return True
        if isinstance(item,_DemoteRunCmd):
            item.result.put(self._execute_demote_run(item.run_id,item.reason,async_write=item.async_write))
            return True
        if isinstance(item,_PrefetchSsdCmd):
            res=self._execute_prefetch_ssd(item.run_id)
            if item.result is not None:
                item.result.put(res)
            return True
        if isinstance(item,_GcSsdCmd):
            item.result.put(self._execute_gc_ssd(item.ttl_s,item.force_expire))
            return True
        if isinstance(item,_AbortRequestCmd):
            self._execute_abort_request(item.request_uid)
            return True
        return False

    def _execute_abort_request(self,uid):
        buf=getattr(self._admission_queue,'_buffer',None)
        if buf:
            new_buf=[(ts,it) for ts,it in buf if getattr(getattr(it,'request',None),'request_id',None)!=uid]
            if len(new_buf)!=len(buf):
                self._admission_queue._buffer=new_buf
                self.record(event='native_request_aborted',request_uid=uid,stage='queued')
                return
        item=self.active.pop(uid,None)
        if item is not None:
            try:
                if hasattr(self.engine,'abort_request'):
                    self.engine.abort_request(uid)
            except Exception as exc:
                self.record(event='native_request_abort_warn',request_uid=uid,error=repr(exc))
            self.prefix.active.pop(uid,None)
            self._operator_deep_skips.pop(uid,None)
            self.record(event='native_request_aborted',request_uid=uid,stage='active')

    def _active_runs(self):
        return {
            (item.context.get('run_id') or item.request.prefix_scope or 'global')
            for item in self.active.values()
        }

    def _execute_release_task(self,run_id,reason,*,empty_cache=False):
        target=str(run_id)
        began=time.perf_counter()
        prefix_receipt=None
        if hasattr(self,'prefix') and hasattr(self.prefix,'release_scope'):
            prefix_receipt=self.prefix.release_scope(target)
        matcher_receipt=self.auto_matcher.release_run(target) if self.auto_matcher is not None else None
        worker_receipt=dict(
            run_id=target,skipped=True,evicted_bundles=0,evicted_pages=0,
            released_bytes_local=0,released_bytes_all_ranks=0,empty_cache_called=False,
        )
        engine=getattr(self,'engine',None)
        driver=getattr(engine,'driver_worker',None) if engine is not None else None
        if (driver is not None and hasattr(driver,'run_workers')
                and self.config.get('strategy') in ('native_prefix_plus_unified','tp_prefix')):
            worker_receipt=driver.run_workers(
                'redknot_release_task',run_id=target,empty_cache=bool(empty_cache))
        external_receipt=self.on_task_release(target) if callable(self.on_task_release) else None
        released_uids=self._completed_by_run.pop(target,set())
        if released_uids:
            self.completed=[c for c in self.completed if c['request_uid'] not in released_uids]
        has_pending=bool(
            (worker_receipt or {}).get('pending_bundles')
            or (worker_receipt or {}).get('skipped_pinned')
            or (worker_receipt or {}).get('bank_pending_pages')
            or (worker_receipt or {}).get('bank_skipped_pinned')
        )
        if not has_pending:
            self._task_last_activity.pop(target,None)
            self._released_tasks_count+=1
        hbm_freed=int((worker_receipt or {}).get('released_bytes_all_ranks',0))
        prefix_freed=int((prefix_receipt or {}).get('freed_bytes',0))
        self._total_released_hbm_bytes+=hbm_freed
        self._total_released_prefix_bytes+=prefix_freed
        receipt=dict(
            schema='redknot-task-kv-release-receipt-v1',
            run_id=target,
            reason=reason,
            status='pending' if has_pending else 'released',
            elapsed_s=round(time.perf_counter()-began,6),
            empty_cache=bool(empty_cache),
            prefix=prefix_receipt,
            auto_matcher=matcher_receipt,
            worker_hbm=worker_receipt,
            external_metadata=external_receipt,
            released_completed_records=len(released_uids),
        )
        self.record(event='task_kv_released',receipt=receipt)
        return receipt

    def _should_empty_cache_on_release(self):
        from deepinfer.redknot.runtime.head_pic.native.accel_backend import is_npu_env
        return True if is_npu_env() else (not self.active)

    def _handle_release_cmd(self,cmd):
        target=cmd.run_id
        if target in self._active_runs():
            slot=self._draining_tasks.setdefault(target,dict(reason=cmd.reason,waiters=[]))
            slot['waiters'].append(cmd.result)
            self.record(event='task_kv_release_draining',run_id=target,reason=cmd.reason,
                        active_request_ids=list(self.active))
            return
        receipt=self._execute_release_task(target,cmd.reason,empty_cache=self._should_empty_cache_on_release())
        cmd.result.put(receipt)

    def _flush_ready_draining_tasks(self):
        if not self._draining_tasks:return
        live_runs=self._active_runs()
        ready=[run_id for run_id in list(self._draining_tasks) if run_id not in live_runs]
        for run_id in ready:
            slot=self._draining_tasks.pop(run_id)
            receipt=self._execute_release_task(run_id,slot['reason'],empty_cache=self._should_empty_cache_on_release())
            for waiter in slot['waiters']:
                waiter.put(receipt)

    def _expire_idle_tasks(self):
        if self.task_idle_ttl_s<=0 or not self._task_last_activity:return
        now=time.monotonic()
        live_runs=self._active_runs()
        expired=[
            run_id for run_id,ts in list(self._task_last_activity.items())
            if run_id not in live_runs and run_id not in self._draining_tasks
            and (now-ts)>=self.task_idle_ttl_s
        ]
        for run_id in expired:
            if self.demote_on_idle_ttl and run_id not in self._demoted_runs:
                dem=self._execute_demote_run(run_id,'idle_ttl_demote_to_ssd')
                if int((dem.get('worker_ssd_demote') or {}).get('offloaded_bundles',0))>0:
                    self._task_last_activity.pop(run_id,None)
                    continue
            self._execute_release_task(run_id,'idle_ttl',empty_cache=self._should_empty_cache_on_release())

    def _admit(self,item):
        uid=item.request.request_id
        if uid in self.active:raise RuntimeError('Duplicate actual HTTP request identity')
        run_id=item.context.get('run_id') or item.request.prefix_scope or 'global'
        self._task_last_activity[run_id]=time.monotonic()
        item.admitted_epoch_ns=time.time_ns();item.scheduled_P=self.prefix.begin(item.request)
        auto_summary=None
        if self.auto_matcher is not None:
            reuse_docs,fresh_docs,auto_summary=self.auto_matcher.plan_spans(
                request_uid=uid,
                run_id=run_id,
                input_ids=item.request.prompt_token_ids,
                prefix_tokens=item.scheduled_P,
                existing_docs=item.context.get('documents',()),
                model_id=self.config['model_id'],
                now_ns=item.admitted_epoch_ns,
            )
            item.context['documents']=list(item.context.get('documents',()))+reuse_docs+fresh_docs
            item.context['auto_reuse_summary']=auto_summary
        seq=self.prefix.submit(item.request,self.port)
        item.sequence_id=int(seq.seq_id);self.active[uid]=item
        self.record(event='native_request_admitted',request_uid=uid,native_request_id=uid,
            run_id=run_id,
            engine_seq_id=item.sequence_id,native_prefix_tokens=item.scheduled_P,
            auto_reuse_summary=auto_summary,
            admitted_epoch_ns=item.admitted_epoch_ns,active_request_ids=list(self.active),
            max_num_seqs=self.max_num_seqs)

    def _run(self):
        import torch
        from deepinfer.redknot.runtime.head_pic.native.accel_backend import set_accel_device
        try:
            set_accel_device(0)
            poll_s=(min(1.0,max(0.05,self.task_idle_ttl_s/4.0))
                    if self.task_idle_ttl_s>0 else 1.0)
            while not self.stopping:
                if not self.active and not len(self._admission_queue):
                    self._flush_ready_draining_tasks()
                    self._expire_idle_tasks()
                    try:
                        item=self.pending.get(timeout=poll_s)
                    except queue.Empty:
                        continue
                    if item is None:break
                    if self._dispatch_control_cmd(item):
                        continue
                    self._admission_queue.push(item)
                # Drain any immediately queued arrivals into the compaction/affinity queue.
                while True:
                    try:item=self.pending.get_nowait()
                    except queue.Empty:break
                    if item is None:self.stopping=True;break
                    if self._dispatch_control_cmd(item):
                        continue
                    self._admission_queue.push(item)
                while len(self.active)<self.max_num_seqs and len(self._admission_queue):
                    chosen=self._admission_queue.pop_best(
                        active_runs=self._active_runs(),
                        warm_runs=set(self._task_last_activity),
                    )
                    if chosen is None:break
                    self._admit(chosen)
                if not self.active:
                    continue
                if self.step_number % 64 == 0:
                    self._expire_idle_tasks()
                unfinished=self.port.has_unfinished()
                outputs=self.port.advance(unfinished)
                arrived=time.time_ns()
                for output in outputs:
                    uid=output['request_id'];item=self.active.get(uid)
                    if item is None:continue
                    if item.first_token_epoch_ns is None:item.first_token_epoch_ns=arrived
                    item.output_ids.append(output['token_id'])
                    accepted(uid,output['token_id'],output['finished'],arrived)
                    if output['finished']:
                        prefix=self.prefix.finish(uid)
                        run_id=item.context.get('run_id') or item.request.prefix_scope or 'global'
                        completed=dict(request_uid=uid,native_request_id=uid,finished_epoch_ns=arrived)
                        self.completed.append(completed)
                        self._unbroadcast_completed.append(completed)
                        self._completed_by_run.setdefault(run_id,set()).add(uid)
                        self._task_last_activity[run_id]=time.monotonic()
                        if self.auto_matcher is not None and run_id not in self._draining_tasks:
                            self.auto_matcher.commit(
                                request_uid=uid,
                                run_id=run_id,
                                input_ids=item.request.prompt_token_ids,
                                documents=item.context.get('documents',()),
                                finished_epoch_ns=arrived,
                            )
                        op_skipped=self._operator_deep_skips.pop(uid,0)
                        self._total_requests_completed+=1
                        self._total_prompt_tokens+=prefix['N']
                        self._total_prefix_tokens+=prefix['P']
                        self._total_operator_deep_skipped+=op_skipped
                        report=dict(schema='unified-native-logical-request-v1',**completed,
                            run_id=run_id,
                            received_epoch_ns=item.context['received_epoch_ns'],
                            admitted_epoch_ns=item.admitted_epoch_ns,
                            first_raw_token_epoch_ns=item.first_token_epoch_ns,
                            engine_seq_id=item.sequence_id,output_ids=item.output_ids,
                            output_tokens=len(item.output_ids),finish_reason=output['finish_reason'],
                            strategy=self.config['strategy'],**prefix,
                            auto_reuse_summary=item.context.get('auto_reuse_summary'),
                            operator_verified_deep_skipped_tokens=op_skipped,
                            logical_model_request=True,internal_request=False,replay=False,
                            numerical_reference_model_passes=0)
                        self.record(event='native_request_complete',report=report)
                        item.result.put(report);del self.active[uid]
                if not unfinished and self.active:
                    raise RuntimeError('Native engine drained without logical terminal outputs')
                if not self.active:
                    # Complete the native ZOS tail before this engine becomes
                    # idle. No extra inference request or reference pass.
                    while True:
                        tail_pending=self.port.has_unfinished()
                        tail=self.port.advance(tail_pending)
                        if tail:raise RuntimeError('Late native token after logical terminal')
                        if not tail_pending:break
                self._flush_ready_draining_tasks()
        except BaseException as error:
            self.failed=repr(error);self.record(event='native_owner_failed',error=self.failed)
            for item in self.active.values():item.result.put(error)
            for slot in self._draining_tasks.values():
                for waiter in slot['waiters']:waiter.put(error)
            self._draining_tasks.clear()
            while True:
                chosen=self._admission_queue.pop_best(active_runs=set(),warm_runs=set())
                if chosen is None:break
                chosen.result.put(error)
            while True:
                try:item=self.pending.get_nowait()
                except queue.Empty:break
                if item is not None:item.result.put(error)

    def stats(self):
        tot=self._total_prompt_tokens
        from . import worker_bootstrap
        worker_hbm=worker_bootstrap.hbm_stats()
        return dict(
            requests_completed=self._total_requests_completed,
            total_prompt_tokens=tot,
            total_prefix_tokens=self._total_prefix_tokens,
            total_operator_deep_skipped_tokens=self._total_operator_deep_skipped,
            overall_verified_reuse_ratio=(
                round((self._total_prefix_tokens+self._total_operator_deep_skipped)/tot,4)
                if tot>0 else 0.0
            ),
            prefix_anchors=len(self.prefix.anchors) if hasattr(self,'prefix') else 0,
            prefix_retained_bytes=self.prefix._usage()['bytes'] if hasattr(self,'prefix') else 0,
            auto_matcher=self.auto_matcher.snapshot_stats() if self.auto_matcher is not None else None,
            admission_router=dict(self._admission_queue.stats,queued=len(self._admission_queue)),
            head_cache_mode=self.config.get('head_cache_mode','fixed'),
            calibrated_head_cache_bytes_per_rank=(
                self._hbm_calibration.get('uniform_budget_bytes')
                if isinstance(self._hbm_calibration,dict) else self.config.get('head_cache_bytes')
            ),
            active_tasks=sorted(self._task_last_activity),
            draining_tasks=sorted(self._draining_tasks),
            released_tasks_count=self._released_tasks_count,
            total_released_hbm_bytes=self._total_released_hbm_bytes,
            total_released_prefix_bytes=self._total_released_prefix_bytes,
            worker_hbm=worker_hbm,
        )

    def close(self):
        self.stopping=True;self.pending.put(None);self.thread.join(timeout=30)
        if self.thread.is_alive():raise RuntimeError('Native owner still executing')
        try:
            from deepinfer.redknot.runtime.head_pic.native.full_compute_runtime import flush_async_receipts
            flush_async_receipts()
        except Exception:
            pass
        self.engine._execute_model_async_step=self.original_step
        self.prefix.close();self.engine.close()
