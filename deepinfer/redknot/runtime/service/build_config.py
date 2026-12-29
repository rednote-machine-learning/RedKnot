"""Create new pure-native configs from a narrow, non-executable asset subset."""
import argparse
import hashlib
import json
from pathlib import Path

ASSETS=('native_repo','gated_repo','model_path','encoder_path','tokenizer_path',
        'thinking_mode','reasoning_effort','model_name','prefix_host_bridge')
STRATEGIES=('native_prefix_only','native_prefix_plus_unified','tp_prefix')


def build(source_config,output,*,strategy,port,output_dir,package_root,receipt_dir,
          host='127.0.0.1',
          gpu_memory_utilization=.60,max_model_len=270336,max_num_seqs=4,
          max_num_batched_tokens=8192,
          native_prefix_budget_bytes=1<<30,head_cache_bytes=1<<30,
          head_cache_mode='auto_hbm',hbm_reserve_bytes=4<<30,
          head_cache_min_bytes=256<<20,head_cache_max_bytes=None,
          task_idle_ttl_s=600.0,auto_reuse_enabled=True,cross_run_reuse=False,
          min_compaction_skip_rows=256,min_compaction_skip_ratio=0.20,
          full_pic_page_rows=4096,min_capture_tokens=256,auto_min_publish_tokens=256,
          full_pic_retained_head_tokens=128,full_pic_retained_tail_tokens=128,
          full_pic_selective_recompute_ratio=0.10,full_pic_selective_block_size=64,
          full_pic_boundary_sketch_dim=64,full_pic_span_divergence_threshold=0.0,
          full_pic_block_divergence_threshold=0.0,
          use_native_sparse_attention=True,sharded_capture=True,async_receipts=True):
    if head_cache_mode not in ('auto_hbm','fixed'):
        raise ValueError('head_cache_mode must be auto_hbm or fixed')
    source=json.loads(Path(source_config).read_text())
    source=source.get('runtime_config',source)
    model_config=json.loads((Path(source['model_path'])/'config.json').read_text())
    text_config=model_config.get('text_config',model_config)
    num_layers=text_config.get('num_hidden_layers')
    if type(num_layers) is not int or num_layers<=0:raise ValueError('Actual HF text layer count unavailable')
    cfg={k:source[k] for k in ASSETS}
    cfg.update(schema='pure-native-unified-head-service-config-v1',strategy=strategy,
        pic_compute_mode='full' if strategy=='native_prefix_plus_unified' else 'off',
        host=str(host),port=port,output_dir=str(Path(output_dir).resolve()),
        package_root=str(Path(package_root).resolve()),
        model_id='deepseek-v4.1-flash:'+hashlib.sha256((Path(source['model_path'])/'config.json').read_bytes()).hexdigest(),
        model_identity=dict(model_name=source['model_name'],
            checkpoint_config_sha256=hashlib.sha256((Path(source['model_path'])/'config.json').read_bytes()).hexdigest(),
            tokenizer_sha256=hashlib.sha256(Path(source['tokenizer_path']).read_bytes()).hexdigest()),
        GPU_resources=dict(device_ids=list(range(8)),
            budget_id=f'8GPU-CP8-EP8-DP1-pool{int(round(gpu_memory_utilization*100))}pct-head{head_cache_mode}-{head_cache_bytes>>30}GiB-v3'),
        ep=8,cp=8,dp=1,max_num_seqs=int(max_num_seqs),max_num_batched_tokens=int(max_num_batched_tokens),
        max_model_len=int(max_model_len),gpu_memory_utilization=float(gpu_memory_utilization),
        num_hidden_layers=num_layers,native_state_slots_ratio=8,
        native_prefix_budget_bytes=int(native_prefix_budget_bytes),head_cache_bytes=int(head_cache_bytes),
        head_cache_mode=head_cache_mode,hbm_reserve_bytes=int(hbm_reserve_bytes),
        head_cache_min_bytes=int(head_cache_min_bytes),
        head_cache_max_bytes=None if head_cache_max_bytes is None else int(head_cache_max_bytes),
        task_idle_ttl_s=float(task_idle_ttl_s),
        auto_reuse_enabled=bool(auto_reuse_enabled),cross_run_reuse=bool(cross_run_reuse),
        min_compaction_skip_rows=int(min_compaction_skip_rows),
        min_compaction_skip_ratio=float(min_compaction_skip_ratio),
        full_pic_page_rows=int(full_pic_page_rows),
        min_capture_tokens=int(min_capture_tokens),
        auto_min_publish_tokens=int(auto_min_publish_tokens),
        full_pic_retained_head_tokens=int(full_pic_retained_head_tokens),
        full_pic_retained_tail_tokens=int(full_pic_retained_tail_tokens),
        full_pic_selective_recompute_ratio=float(full_pic_selective_recompute_ratio),
        full_pic_selective_block_size=int(full_pic_selective_block_size),
        full_pic_boundary_sketch_dim=int(full_pic_boundary_sketch_dim),
        full_pic_span_divergence_threshold=float(full_pic_span_divergence_threshold),
        full_pic_block_divergence_threshold=float(full_pic_block_divergence_threshold),
        use_native_sparse_attention=bool(use_native_sparse_attention),
        sharded_capture=bool(sharded_capture),
        async_receipts=bool(async_receipts),
        receipt_dir=str(Path(receipt_dir).resolve()),
        unified_runtime_factory='deepinfer.redknot.runtime.head_pic.native.native_handler:create_native_handler',
        scope_sha256=hashlib.sha256((str(Path(source_config).resolve())+'\n'+strategy).encode()).hexdigest(),
        live_numerical_reference_passes=0,standalone_prebuilds_enabled=False,
        initialize_direct_or_S1_runtime=False,
        source_asset_config_ref=dict(path=str(Path(source_config).resolve()),
            sha256=hashlib.sha256(Path(source_config).read_bytes()).hexdigest()),
        asset_copy_policy='Only explicit model/codec/host-prefix asset keys; no old profiles/qualification inputs/runtime initializer')
    target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as sink:json.dump(cfg,sink,indent=2);sink.write('\n')
    return cfg


def main():
    p=argparse.ArgumentParser()
    for name in ('source-config','output','output-dir','package-root','receipt-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--strategy',choices=STRATEGIES,required=True);p.add_argument('--port',type=int,required=True)
    a=p.parse_args();v=build(a.source_config,a.output,strategy=a.strategy,port=a.port,
        output_dir=a.output_dir,package_root=a.package_root,receipt_dir=a.receipt_dir)
    print(json.dumps(dict(config=str(a.output),config_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
        strategy=a.strategy,model_tasks_submitted=0,model_service_started=False),indent=2))


if __name__=='__main__':main()
