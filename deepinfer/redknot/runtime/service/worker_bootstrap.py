"""Same pre-weight unfused setup in the native CP driver and spawned workers."""
import importlib
import json
import os
from pathlib import Path

_installed = False
_runtime = None
_configuration = None


def config():
    global _configuration
    if _configuration is None:
        _configuration=json.loads(Path(os.environ['REDKNOT_NATIVE_SERVICE_CONFIG']).read_text())
    return _configuration


def runtime():
    global _runtime
    cfg=config()
    if cfg['strategy']=='native_prefix_only':
        return None
    if _runtime is None:
        module,name=cfg['unified_runtime_factory'].split(':',1)
        native_cfg=dict(cfg,strategy=('redknot' if cfg['strategy']=='native_prefix_plus_unified' else cfg['strategy']))
        _runtime=getattr(importlib.import_module(module),name)(native_cfg)
    return _runtime


def runtime_getter(module, metadata):
    value=runtime()
    return None if value is None else value.runtime_for_native_forward(module,metadata)


def _install_worker_rpc_hooks():
    """Attach task-release and HBM-calibration RPC methods to WorkerBase for CP broadcasts."""
    try:
        from deepinfer.worker.base import WorkerBase
    except ImportError:
        return dict(installed=False,reason='deepinfer_worker_base_unavailable')
    if not getattr(WorkerBase,'_redknot_task_rpc_installed',False):
        def redknot_calibrate_hbm_budget(self,reserve_bytes=4<<30,min_bytes=256<<20,max_bytes=None):
            return calibrate_hbm_budget(
                reserve_bytes=reserve_bytes,min_bytes=min_bytes,max_bytes=max_bytes)
        def redknot_release_task(self,run_id,empty_cache=False,delete_ssd=True):
            return release_task(run_id,empty_cache=empty_cache,delete_ssd=delete_ssd)
        def redknot_demote_run_to_ssd(self,run_id,completed_requests=(),empty_cache=False,async_write=True):
            return demote_run_to_ssd(run_id,completed_requests=completed_requests,empty_cache=empty_cache,async_write=async_write)
        def redknot_prefetch_ssd_run(self,run_id):
            return prefetch_ssd_run(run_id)
        def redknot_gc_ssd(self,ttl_s=None,force_expire=False):
            return gc_ssd(ttl_s=ttl_s,force_expire=force_expire)
        WorkerBase.redknot_calibrate_hbm_budget=redknot_calibrate_hbm_budget
        WorkerBase.redknot_release_task=redknot_release_task
        WorkerBase.redknot_demote_run_to_ssd=redknot_demote_run_to_ssd
        WorkerBase.redknot_prefetch_ssd_run=redknot_prefetch_ssd_run
        WorkerBase.redknot_gc_ssd=redknot_gc_ssd
        WorkerBase._redknot_task_rpc_installed=True
    return dict(installed=True,methods=[
        'redknot_calibrate_hbm_budget','redknot_release_task',
        'redknot_demote_run_to_ssd','redknot_prefetch_ssd_run','redknot_gc_ssd',
    ])


def calibrate_hbm_budget(*,reserve_bytes=4<<30,min_bytes=256<<20,max_bytes=None):
    value=runtime()
    if value is None:
        return dict(skipped=True,reason='strategy_has_no_head_runtime')
    return value.calibrate_hbm_budget(
        reserve_bytes=reserve_bytes,min_bytes=min_bytes,max_bytes=max_bytes)


def release_task(run_id,*,empty_cache=False,delete_ssd=True):
    value=runtime()
    if value is None:
        return dict(run_id=str(run_id),skipped=True,evicted_bundles=0,evicted_pages=0,
                    released_bytes_local=0,released_bytes_all_ranks=0)
    return value.release_task(run_id,empty_cache=empty_cache,delete_ssd=delete_ssd)


def demote_run_to_ssd(run_id,*,completed_requests=(),empty_cache=False,async_write=True):
    value=runtime()
    if value is None:
        return dict(run_id=str(run_id),skipped=True,offloaded_bundles=0,
                    ssd_bytes_all_ranks=0,released_hbm_bytes_all_ranks=0,async_write=bool(async_write))
    return value.demote_run_to_ssd(run_id,completed_requests=completed_requests,empty_cache=empty_cache,async_write=async_write)


def prefetch_ssd_run(run_id):
    value=runtime()
    if value is None:
        return dict(run_id=str(run_id),skipped=True,tickets_all_ranks=0)
    return value.prefetch_ssd_run(run_id)


def gc_ssd(*,ttl_s=None,force_expire=False):
    value=runtime()
    if value is None:
        return dict(skipped=True,deleted_bundles=0,freed_ssd_bytes_all_ranks=0,fully_expired_runs=())
    return value.gc_ssd(ttl_s=ttl_s,force_expire=force_expire)


def hbm_stats():
    if _runtime is None:
        return None
    if hasattr(_runtime,'hbm_stats'):
        return _runtime.hbm_stats()
    return None


def install(cp_rank=0):
    global _installed
    if _installed:return
    cfg=config();mode=cfg.get('pic_compute_mode','off')
    if mode not in ('off','full') or (mode=='full' and cfg['strategy']!='native_prefix_plus_unified'):
        raise ValueError('Whole-row PIC is configured only for the unified strategy')
    from deepinfer.redknot.runtime.head_pic.native.v41_cp_collectives import install as install_cp_collectives
    from deepinfer.redknot.runtime.head_pic.native.accel_backend import (
        OPERATOR_SSOT,
        install_ascend_cp_bucket_fix,
        install_sm90_dynamic_attention_fix,
        install_sm90_paged_indexer_fix,
    )
    if os.environ.get('REDKNOT_CAPTURE_MODEL_SETTINGS')=='1':
        from deepinfer.redknot.runtime.service.model_observation import observe_graph_capture
        observe_graph_capture(cfg)
    cp_collectives=install_cp_collectives()
    sm90_indexer_fix=install_sm90_paged_indexer_fix()
    sm90_attention_fix=install_sm90_dynamic_attention_fix()
    ascend_cp_bucket_fix=install_ascend_cp_bucket_fix(max_num_batched_tokens=cfg.get('max_num_batched_tokens'))
    from deepinfer.redknot.runtime.head_pic.native.v41_producer import (
        install_unfused_constructor,install_native_prefill_hook)
    constructor=install_unfused_constructor(split_swa_projection=True)
    forward=install_native_prefill_hook(runtime_getter)
    model_hook=dict(installed=False,enabled=False,installation_is_not_model_execution=True)
    if mode=='full':
        from deepinfer.redknot.runtime.head_pic.native.full_compute_model import install_full_compute_model_hook
        model_hook=install_full_compute_model_hook(runtime)
        if model_hook.get('installed') is not True:
            raise RuntimeError('Requested full-compute model hook was not installed')
    worker_rpc=_install_worker_rpc_hooks()
    _installed=True
    directory=Path(cfg['receipt_dir']);directory.mkdir(parents=True,exist_ok=True)
    fields=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    receipt=dict(cp_rank=cp_rank,pid=os.getpid(),start_ticks=int(fields[19]),
        constructor=constructor,forward=forward,CP_collectives=cp_collectives,
        sm90_indexer_fix=sm90_indexer_fix,
        sm90_attention_fix=sm90_attention_fix,
        ascend_cp_bucket_fix=ascend_cp_bucket_fix,
        operator_ssot=OPERATOR_SSOT,
        pic_compute_mode=mode,full_compute_model_hook=model_hook,
        worker_rpc=worker_rpc,
        numerical_reference_model_passes=0,
        hook_installation_only=True)
    (directory/('worker-bootstrap-cp'+str(cp_rank)+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')


def cp_worker(*args):
    from deepinfer.redknot.runtime.head_pic.native.accel_backend import sync_visible_devices
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        sync_visible_devices(os.environ['CUDA_VISIBLE_DEVICES'])
    from deepinfer.worker.runtime_config import expose_all_gpus_to_cuda_driver
    expose_all_gpus_to_cuda_driver()
    install(int(args[6]))
    from deepinfer.worker.worker import Worker
    Worker(*args)


def set_owner_context(context):
    value=runtime()
    if value is not None:
        value.set_native_batch_sidecar(context)


def complete_owner_requests(records):
    value=runtime()
    if value is not None and hasattr(value,'complete_native_requests'):
        value.complete_native_requests(records)
