"""Real V4.1 bank production before the legacy combined-KV allocation.

The producer preserves native projection, compressor, index and cache writes.
It exposes complete causal SWA/global banks to the unified consumer; this first
hook does not claim that those upstream computations or native pool slots were
eliminated. A consumer must account for these costs alongside its page pool.
"""
from dataclasses import dataclass, field
import functools
import hashlib
import inspect
import textwrap


@dataclass(frozen=True)
class NativeBank:
    bank: str
    segments: tuple
    indices: object
    index_length: object
    row_positions: object
    producer_event_ref: str
    evidence: dict
    native_metadata: dict = field(default_factory=dict)

    @property
    def total_rows(self):
        return sum(x['row_count'] if 'row_count' in x else x['kv'].shape[0]
                   for x in self.segments)


@dataclass(frozen=True)
class NativePrefillBanks:
    query: object
    banks: tuple
    query_positions: object
    query_mirror_to_original: object
    query_original_to_gathered: object
    original_positions: object
    softmax_scale: float
    sinks: object
    evidence: dict
    swa_reuse_plan: object = None


def prepare_native_banks(module, q_b, kv_swa, wait_kv_swa, kv_ca_index,
                         kv_cache, metadata, cross_layer_runtime, *, producer_event_ref,
                         selective_swa=None):
    """Load actual native packed caches into separate complete bank segments.

    Called inside the existing CP session, after Q/native compressed/index
    production. It replaces the allocation of [SWA history|SWA cur|global].
    No model re-execution, numerical reference or donor-prebuild is performed.
    """
    import torch
    from deepinfer.model_executor.layers.tilelang_ops.gather import gather
    from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
    from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
    from deepinfer.model_executor.parallel_utils.parallel_state import PG
    if not metadata.is_prompt or not producer_event_ref:
        raise ValueError('An actual prompt producer event is required')
    if module.use_fused_norm_rope_attn_rope_cast:
        raise ValueError('Install the unfused constructor before creating model weights')
    cp = PG.context_parallel_group().size() > 1
    if cross_layer_runtime.consumer_full_metadata is not None:
        raise ValueError('First unified native path requires YOCO compaction disabled')
    original_positions = metadata.positions_cp if cp else metadata.positions
    banks = []
    if module.use_swa:
        count = metadata.total_k_swa
        cached = q_b.new_empty((count, 1, module.qk_head_dim))
        if count:
            load_paged_kv_cache(kv_cache.swa_cache, metadata.load_segments_swa, count, out=cached)
        if selective_swa is not None:
            from .v41_selective_swa import finish_selective_swa
            segments,swa_indices,selective_evidence=finish_selective_swa(module,selective_swa,
                metadata,kv_cache,cached,producer_event_ref+':swa-cache-load')
            current_rows=metadata.total_q
        else:
            current = (gather(wait_kv_swa(), metadata.mirror_cp_reverse_index)
                       if cp else kv_swa)
            if current is None or current.shape[0] != original_positions.shape[0]:
                raise ValueError('Actual current SWA rows do not match original varlen metadata')
            # Native ring stores happen only after old ring rows have been read.
            store_kv_cache(current, kv_cache.swa_cache, metadata.slot_mapping_store_swa)
            segments = []
            if count:
                segments.append(dict(kind='native', kv=cached,
                    producer_event_ref=producer_event_ref+':swa-cache-load',
                    position_variant='native-current-history',row_count=count))
            if current.shape[0]:
                segments.append(dict(kind='native', kv=current,
                    producer_event_ref=producer_event_ref+':swa-current-norm-rope-cast',
                    position_variant='native-current-request',row_count=current.shape[0]))
            from .accel_backend import unremap_cp_swa_indices
            swa_indices=unremap_cp_swa_indices(metadata.kv_swa_full_index,metadata,count)
            current_rows=current.shape[0]
            selective_evidence=dict(projection_skipped_local_rows=0,
                projection_executed_local_rows=q_b.shape[0],native_pool_slots_replaced=0)
        banks.append(NativeBank('swa', tuple(segments), swa_indices,
            None, None, producer_event_ref+':swa',
            dict(complete_native_bank=True, native_layer=module.layer_idx,
                cached_rows=count, current_rows=current_rows,
                index_source='InputMetadataV4.kv_swa_full_index',
                native_cache_write_executed=True,**selective_evidence),
            dict(current_row_positions=original_positions,
                 cached_load_segments=metadata.load_segments_swa,
                 fresh_original_row_ids=None if selective_swa is None else selective_swa['fresh_original_ids'])))
    if module.has_packed_kv:
        count = metadata.total_k_compressed[module.ratio_key]
        if module.use_shared_kv and not module.is_kv_source:
            loaded = getattr(cross_layer_runtime, '_head_pic_loaded_main', None)
            if loaded is None or loaded.shape[0] != count:
                raise ValueError('Actual shared main-KV producer was not observed before consumer')
            global_kv = loaded
        else:
            global_kv = q_b.new_empty((count, 1, module.qk_head_dim))
            if count:
                load_paged_kv_cache(kv_cache.ca_cache,
                    metadata.load_segments_ca[module.ratio_key], count, out=global_kv)
            if module.use_shared_kv:
                cross_layer_runtime._head_pic_loaded_main = global_kv
        length = None if module.is_sparse else metadata.kv_ca_index_len[module.ratio_key]
        indices = kv_ca_index
        if length is not None:
            # Dense global indices are padded to max_model_len//ratio (e.g. 65536);
            # all columns >= count are provably -1, so trim before CP gather & split_attention.
            trim = min(indices.shape[1], max(1, count))
            if trim < indices.shape[1]:
                indices = indices[:, :trim].contiguous()
            # Preserve native dense topk_length semantics, including repeated
            # valid entries; the new exact-head backend accepts explicit -1.
            columns = torch.arange(indices.shape[1], device=indices.device)
            indices = torch.where(columns[None, :] < length[:, None], indices,
                                  torch.full_like(indices, -1))
        banks.append(NativeBank('global', (dict(kind='native', kv=global_kv,
                producer_event_ref=producer_event_ref+':global-native-load',
                position_variant='native-current-request'),),
            indices, length, None, producer_event_ref+':global',
            dict(complete_native_bank=True, native_layer=module.layer_idx,
                compressed_rows=count, compress_ratio=module.kv_compress_ratio,
                index_source='native sparse indexer' if module.is_sparse else 'InputMetadataV4.kv_ca_index',
                native_compressor_and_state_executed=True,
                native_pool_slots_replaced=0),
            dict(cache_load_segments=metadata.load_segments_ca[module.ratio_key],
                 current_compressed_positions=metadata.positions_c[module.ratio_key])))
    return NativePrefillBanks(q_b, tuple(banks), metadata.positions,
        metadata.mirror_cp_index if cp else None,
        metadata.mirror_cp_reverse_index if cp else None,
        original_positions, module.softmax_scale, module.attn_sink_params,
        dict(producer_event_ref=producer_event_ref, native_layer=module.layer_idx,
             complete_query_layout='CP-mirror local' if cp else 'original-varlen',
             complete_native_banks=True, legacy_combined_KV_allocation_bypassed=True,
             native_global_compression_and_pool_costs_retained=True,
             selective_SWA_projection=selective_swa is not None,
             extra_model_forwards=0, reference_model_forwards=0),
        None if selective_swa is None else selective_swa['plan'])


def install_unfused_constructor(*, split_swa_projection=True):
    """Call before model construction in BOTH comparison arms."""
    from deepinfer.model_executor.models.v4_modules.attn import V4AttentionBase, V4Attention
    original = V4AttentionBase.__init__
    if getattr(original, '_head_pic_force_unfused', False):
        if original._head_pic_split_swa_policy != split_swa_projection:
            raise ValueError('Native constructor was already installed with another split policy')
        return dict(installed=True, already_installed=True)
    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        # V4Attention then creates Q/Wv weights; disabling here prevents their
        # fused-only permutation, unlike changing the flag after model load.
        self.use_fused_norm_rope_attn_rope_cast = False
    initialize._head_pic_force_unfused = True
    initialize._head_pic_split_swa_policy = split_swa_projection
    V4AttentionBase.__init__ = initialize
    if split_swa_projection:
        def projections(self, attn_module, cfg):
            from deepinfer.model_executor.layers.linear import ReplicatedLinear
            from deepinfer.model_executor.models.v4_modules.utils import merge_linear_weights
            # merge_linear_weights CONSUMES its input data and SF storages.
            # Do not run the old fused initializer first and then reread Wq.A:
            # its original quantization scales have already been resized to 0.
            # Each source A is consumed once into its own native projection.
            self.q_a_kv_swa_proj = ReplicatedLinear(cfg.hidden_size, self.q_lora_rank,
                weight=merge_linear_weights([attn_module.Wq.A.weight]))
            if self.use_swa:
                swa_proj = ReplicatedLinear(cfg.hidden_size, self.qk_head_dim,
                    weight=merge_linear_weights([attn_module.Wkv.A.weight]))
                if self.yoco_swa_share_hidden:
                    self.kv_swa_proj = swa_proj
                self._head_pic_swa_proj = swa_proj
            self.fuse_kv_swa = False
            self._head_pic_split_swa_projection = True
            # Preserve the original Q.B/index construction exactly, once.
            self.has_local_index = self.is_sparse and self.is_index_source
            q_b_out_dim = self.num_heads * self.qk_head_dim
            q_b_weights = [attn_module.Wq.B.weight]
            if self.has_local_index:
                self.index_n_head = attn_module.index_attn.n_head
                self.index_head_dim = attn_module.index_attn.head_dim
                q_b_out_dim += self.index_n_head * self.index_head_dim
                q_b_weights.append(attn_module.index_attn.q_B.weight)
            self.q_b_proj = ReplicatedLinear(self.q_lora_rank, q_b_out_dim,
                weight=merge_linear_weights(q_b_weights))
            if self.use_fused_norm_rope_attn_rope_cast:
                self._permute_q_b_proj_for_fused()
        def project(self, hidden_states, shared_hidden_bf16):
            q_a = self.q_a_kv_swa_proj(hidden_states)
            if not self.use_swa:
                return q_a, None
            x = shared_hidden_bf16 if self.yoco_swa_share_hidden else hidden_states
            if x is None:
                raise ValueError('Actual shared hidden input missing for native SWA')
            return q_a, self._head_pic_swa_proj(x)
        V4Attention._init_q_projections = projections
        V4Attention._project_q_and_swa = project
    return dict(installed=True, before_Q_Wv_initialization=True,
        split_swa_projection=split_swa_projection,
        combined_A_weight_retained=False if split_swa_projection else None,
        model_reference_forwards=0)


def install_native_prefill_hook(runtime_getter):
    """Install an assembly-before-consumption branch, preserving native output.

    runtime_getter(module, metadata) returns None for the baseline or an object
    exposing prefill_native(module, banks, metadata, cross_layer_runtime).
    That method must return this rank's actual native Q-row context.
    """
    from deepinfer.model_executor.models.v4_modules.attn import V4Attention
    original = V4Attention.forward
    if getattr(original, '_head_pic_native_hook', False):
        raise ValueError('Native prefill hook is already installed in this worker')
    source = textwrap.dedent(inspect.getsource(original))
    original_source_sha=hashlib.sha256(source.encode()).hexdigest()
    candidates = [line for line in source.splitlines(keepends=True)
                  if line.strip() in (
                      'del wait_projected_kv, projected_kv, index_weights, index_q_b',
                      'del wait_kv_pre_norm, projected_kv, index_weights, index_q_b',
                  )]
    if len(candidates) != 1:
        raise ValueError('Audited native projection/assembly hook source changed')
    needle = candidates[0]
    newer_api = 'wait_kv_pre_norm' in needle
    prefix = needle[:len(needle)-len(needle.lstrip())]
    wv_call = 'self._wv_and_o_proj(_head_pic_context, input_metadata.positions, is_prompt=input_metadata.is_prompt)' if newer_api else 'self._wv_and_o_proj(_head_pic_context, input_metadata.positions)'
    addition = f'''if input_metadata.is_prompt and _head_pic_runtime is not None:
    _head_pic_banks = _head_pic_prepare_native_banks(
        self, q_b, kv_swa, wait_kv_swa, kv_ca_index,
        kv_cache, input_metadata, cross_layer_runtime,
        producer_event_ref=_head_pic_runtime.native_producer_event_ref(self, input_metadata),
        selective_swa=_head_pic_swa_state)
    _head_pic_context = _head_pic_runtime.prefill_native(
        self, _head_pic_banks, input_metadata, cross_layer_runtime)
    return {wv_call}
'''
    if newer_api:
        # Newer DeepInfer (38da790616): pre-allocates kv buffer + async copy_all_gather_result.
        # Keep the exact original native path when _head_pic_runtime is None (baseline & full-PIC cold),
        # and route through prepare_or_native_swa only when a bank-mode runtime is active (tp_prefix).
        proj_needle = 'q_a, kv_swa = self._project_q_and_swa(\n'
        projection_start = source.index(proj_needle)
        projection_indent = source[source.rfind('\n', 0, projection_start) + 1:projection_start]
        init_line = textwrap.indent('_head_pic_runtime = _head_pic_runtime_getter(self, input_metadata)\n_head_pic_swa_state = None\n', projection_indent)
        source = source[:source.rfind('\n', 0, projection_start) + 1] + init_line + source[source.rfind('\n', 0, projection_start) + 1:]
        # Skip unused prefill KV buffer allocation & async SWA copy when bank-mode runtime intercepts.
        old_prefill_kv = 'swa_out = None\n' + projection_indent + 'if input_metadata.is_prompt:\n'
        if old_prefill_kv in source:
            source = source.replace(
                old_prefill_kv,
                'swa_out = None\n' + projection_indent + 'if input_metadata.is_prompt and _head_pic_runtime is None:\n',
                1,
            )
        old_copy_if = 'if input_metadata.is_prompt and self.use_swa and use_cp:\n'
        if old_copy_if in source:
            source = source.replace(
                old_copy_if,
                'if input_metadata.is_prompt and self.use_swa and use_cp and _head_pic_runtime is None:\n',
                1,
            )
    else:
        projection_start=source.index('q_a, kv_swa = self._project_q_and_swa(')
        projection_indent=source[source.rfind('\n',0,projection_start)+1:projection_start]
        # Match the audited complete projection/preparation block after dedenting.
        old_projection='''q_a, kv_swa = self._project_q_and_swa(
    hidden_states,
    shared_hidden_bf16,
)
del hidden_states, hidden_states_bf16, shared_hidden_bf16
kv_swa, wait_kv_swa = self._prepare_swa_kv(
    kv_swa,
    kv_cache.swa_cache,
    input_metadata,
    use_cp,
)
'''
        old_projection=textwrap.indent(old_projection,projection_indent)
        if source.count(old_projection)!=1:
            raise ValueError('Audited native SWA projection/preparation block changed')
        new_projection='''_head_pic_runtime = _head_pic_runtime_getter(self, input_metadata)
q_a, kv_swa, wait_kv_swa, _head_pic_swa_state = _head_pic_prepare_or_native_swa(
    self, hidden_states, hidden_states_bf16, shared_hidden_bf16,
    kv_cache, input_metadata, use_cp, _head_pic_runtime)
del hidden_states, hidden_states_bf16, shared_hidden_bf16
'''
        source=source.replace(old_projection,textwrap.indent(new_projection,projection_indent))
    from .v41_selective_swa import prepare_or_native_swa
    namespace = dict(original.__globals__,
        _head_pic_runtime_getter=runtime_getter,
        _head_pic_prepare_native_banks=prepare_native_banks,
        _head_pic_prepare_or_native_swa=prepare_or_native_swa)
    exec(compile(source.replace(needle, needle+textwrap.indent(addition, prefix)),
                 '<head-pic-native-prefill>', 'exec'), namespace)
    patched = namespace[original.__name__]
    patched._head_pic_native_hook = True
    V4Attention.forward = patched
    return dict(installed=True, hook='after native Q/global/index, before combined KV allocation',
        original_forward_source_sha256=original_source_sha,
        extra_model_forwards=0, reference_model_forwards=0)
