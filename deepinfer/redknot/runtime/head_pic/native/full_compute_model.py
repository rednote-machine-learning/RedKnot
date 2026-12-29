"""Insert whole-row PIC at the native decoder boundary.

The original model's embedding, CP mirror, ngram fetch, decoder loop, mHC head,
normalization and sampler output ABI are retained. Only a real, event-qualified
full-compute runtime may compact decoder state. There is no reference forward.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import functools
import inspect
import os
import sys
import textwrap
import time

_PROFILE_BREAKDOWN = os.environ.get("REDKNOT_PROFILE_BREAKDOWN", "").strip().lower() in ("1", "2", "true", "yes")
_PROFILE_SYNC = os.environ.get("REDKNOT_PROFILE_BREAKDOWN", "").strip() == "2"


def _prof_now():
    if _PROFILE_SYNC:
        from .accel_backend import sync_accel_device
        sync_accel_device()
    return time.perf_counter()


@dataclass
class ModelFrame:
    runtime: object
    context: object
    original_metadata: object
    source_layout: object
    executed_layers: list
    plan: object = None
    compact_state: object = None
    dflash_expanded: bool = False
    layer_receipts: list = field(default_factory=list)
    profile_marks: dict = field(default_factory=dict)


class FullComputeModelHook:
    """One native worker's model hook; never runs a second model invocation."""

    def __init__(self, handler_getter):
        if not callable(handler_getter):
            raise TypeError('An actual worker handler getter is required')
        self.handler_getter = handler_getter
        self.active = {}

    def at_boundary(self, model, caches, metadata, hidden, lazy, cross, hooks,
                    dflash_input, dflash_metadata, dflash, executed_layers):
        handler = self.handler_getter()
        runtime = getattr(handler, 'full_compute_runtime', None)
        # Native startup/capture has no actual serving sidecar. The layer-0
        # runtime has already synchronized that fact across the real CP group.
        if runtime is None or getattr(handler, '_batch', None) is None:
            return hidden, lazy, metadata, cross, hooks, dflash_input, None
        if id(model) in self.active:
            raise RuntimeError('Overlapping full-compute native model frames')
        if getattr(model, 'yoco_boundary_layer_idx', None) is not None:
            raise ValueError('Whole-row PIC requires the same YOCO-off baseline in both arms')
        from .compute_compaction import (
            CompactionContractMismatchError,
            build_compaction_manifest,
            prepare_full_compute_plan, make_compact_cp_layout,
            compact_native_state, metadata_group, selected_engram_hook,
            redistribute_token_tensor,
        )
        from .cp_head_bridge import NativeCPLayout, prepare_native_cp_layout
        import torch
        import torch.distributed as dist

        runtime.bind_model(model)
        is_cpu_fixture = (getattr(runtime, 'cfg', None) or {}).get('cpu_fixture') is True
        if not is_cpu_fixture and hasattr(runtime, 'batch_intent') and getattr(metadata, 'is_prompt', False):
            _has_reuse, _has_fresh = runtime.batch_intent(getattr(handler, '_members', ()))
            if not _has_reuse and not _has_fresh:
                runtime.maintain_state_only(handler._batch)
                handler._batch = None
                handler._members = []
                return hidden, lazy, metadata, cross, hooks, dflash_input, None
        hidden = hidden.move() if callable(getattr(hidden, 'move', None)) else hidden
        group = getattr(handler, 'group', None)
        world = dist.get_world_size(group) if dist.is_initialized() else 1
        rank = dist.get_rank(group) if dist.is_initialized() else 0
        source_layout = (prepare_native_cp_layout(metadata, group=group,
            evidence_ref='native-full-compute-source:' + handler._batch['batch_id'])
            if world > 1 else None)
        if source_layout is None:
            tensor = hidden
            tensor = tensor[0] if isinstance(tensor, tuple) else tensor
            ids = torch.arange(metadata.total_q, device=tensor.device, dtype=torch.int64)
            source_layout = NativeCPLayout(metadata.total_q, metadata.total_q, 0, 1,
                ids, ids, group, 'actual-native-CP1-original-query-layout')
        _t0 = _prof_now() if _PROFILE_BREAKDOWN else 0.0
        context = runtime.begin_model(model, caches, metadata,
            sidecar=handler._batch, source_layout=source_layout)
        if context is None:
            return hidden, lazy, metadata, cross, hooks, dflash_input, None
        frame = ModelFrame(runtime, context, metadata, source_layout, executed_layers)
        if _PROFILE_BREAKDOWN:
            frame.profile_marks["begin_model_ms"] = (_prof_now() - _t0) * 1e3
            frame.profile_marks["_t_bds0"] = _prof_now()
        self.active[id(model)] = frame
        capture_sketch = getattr(runtime, 'capture_boundary_sketch', None)
        if callable(capture_sketch):
            capture_sketch(context, hidden, lazy)
        documents = context.reusable_documents
        extra_keep_rows = ()
        select_div = getattr(runtime, 'select_divergence_rows', None)
        if callable(select_div):
            documents, extra_keep_rows = select_div(context, documents, hidden, lazy, group=group)
        plan = None
        local_want_compact = False
        if documents:
            first = getattr(runtime, 'first_layer', 3)
            if executed_layers != list(range(first)):
                raise ValueError('Compaction boundary does not follow the actual full native layers')
            last = int(model.num_layers) - 1
            head = int(getattr(runtime, 'retained_head_tokens', 0))
            tail = int(getattr(runtime, 'retained_tail_tokens', 128))
            windows = [int(getattr(layer.self_attn, 'window_size', 0))
                       for layer in model.layers[first:]]
            if dflash is not None:
                windows.append(int(dflash.window_size))
            if tail < max(windows, default=0):
                raise ValueError('Retained correction tail does not cover the native SWA/DFlash window')
            plan = prepare_full_compute_plan(metadata, context.frames, documents,
                first_layer=first, last_layer=last, retained_head_tokens=head,
                retained_tail_tokens=tail, extra_keep_rows=extra_keep_rows)
            if not plan.selected_original_rows:
                raise ValueError('Actual request sampler rows must survive compaction')
            min_skip_rows = int(getattr(runtime, 'min_compaction_skip_rows', 0))
            min_skip_ratio = float(getattr(runtime, 'min_compaction_skip_ratio', 0.0))
            skip_ratio = plan.skipped_rows / max(1, plan.total_original_rows)
            if (len(plan.selected_original_rows) < plan.total_original_rows
                    and plan.skipped_rows >= min_skip_rows
                    and skip_ratio >= min_skip_ratio):
                local_want_compact = True
            elif plan.skipped_rows > 0:
                context.events.append(dict(
                    event='compaction_bypassed_cost_gate',
                    total_original_rows=plan.total_original_rows,
                    candidate_skipped_rows=plan.skipped_rows,
                    candidate_skip_ratio=round(skip_ratio, 4),
                    min_compaction_skip_rows=min_skip_rows,
                    min_compaction_skip_ratio=min_skip_ratio,
                ))
        if dflash_input is not None and dflash_metadata is not metadata:
            raise ValueError('DFlash input must retain its original native full-row metadata')
        _extra_in = {"dflash_input": dflash_input} if dflash_input is not None else None
        has_reuse_hint = runtime.batch_intent(context.frames)[0] if hasattr(runtime, 'batch_intent') else True
        local_manifest = (
            build_compaction_manifest(hidden, lazy, cross, metadata,
                                      source_local_rows=source_layout.local_rows, extra_tensors=_extra_in)
            if (local_want_compact and plan is not None) else None
        )
        contract_verified = False
        if world > 1 and has_reuse_hint:
            votes = [None] * world
            dist.all_gather_object(
                votes,
                (local_want_compact, plan.digest if (local_want_compact and plan is not None) else None, local_manifest),
                group=metadata_group(group),
            )
            plan_agree = all(v[0] and v[1] == votes[0][1] for v in votes)
            if not plan_agree:
                if local_want_compact:
                    context.events.append(dict(event='compaction_bypassed_cp_plan_disagreement'))
                return hidden, lazy, metadata, cross, hooks, dflash_input, frame
            manifest_agree = all(v[2] == votes[0][2] for v in votes)
            if not manifest_agree:
                context.events.append(dict(
                    event='compaction_bypassed_cp_manifest_mismatch',
                    total_original_rows=plan.total_original_rows,
                    candidate_skipped_rows=plan.skipped_rows,
                ))
                return hidden, lazy, metadata, cross, hooks, dflash_input, frame
            contract_verified = True
        elif not local_want_compact:
            return hidden, lazy, metadata, cross, hooks, dflash_input, frame
        tensor = hidden
        tensor = tensor[0] if isinstance(tensor, tuple) else tensor
        target_layout = make_compact_cp_layout(plan, world_size=world, rank=rank,
            device=tensor.device, group=group)
        _tc0 = _prof_now() if _PROFILE_BREAKDOWN else 0.0
        try:
            state = compact_native_state(hidden, lazy, cross, metadata, plan,
                source_layout=source_layout, target_layout=target_layout, group=group,
                extra_tensors=_extra_in, contract_verified=contract_verified)
        except CompactionContractMismatchError:
            context.events.append(dict(
                event='compaction_bypassed_cp_manifest_mismatch',
                total_original_rows=plan.total_original_rows,
                candidate_skipped_rows=plan.skipped_rows,
            ))
            return hidden, lazy, metadata, cross, hooks, dflash_input, frame
        if _PROFILE_BREAKDOWN:
            frame.profile_marks["cns_ms"] = round((_prof_now() - _tc0) * 1e3, 2)
            _ta0 = _prof_now()
        frame.plan, frame.compact_state = plan, state
        runtime.activate_compaction(context, plan, state)
        if _PROFILE_BREAKDOWN:
            frame.profile_marks["act_ms"] = round((_prof_now() - _ta0) * 1e3, 2)
        selected_hooks = dict(hooks)
        for layer_id, original in hooks.items():
            if first <= layer_id <= last:
                selected_hooks[layer_id] = selected_engram_hook(original, plan,
                    source_layout=source_layout, target_layout=state.layout, group=group,
                    transport=state.transport)
        if dflash_input is not None:
            dflash_input = state.extra_tensors["dflash_input"]
        if _PROFILE_BREAKDOWN:
            frame.profile_marks["compact_and_activate_ms"] = (_prof_now() - frame.profile_marks["_t_bds0"]) * 1e3
            frame.profile_marks["dflash_redistr_ms"] = 0.0
            frame.profile_marks["_t_last_layer"] = _prof_now()
            frame.profile_marks["layer_ms"] = {}
        return state.hidden, state.lazy, state.metadata, state.cross, selected_hooks, dflash_input, frame

    def record_layer(self, frame, layer_idx, hidden):
        if frame is None:
            return
        value = hidden[0] if isinstance(hidden, tuple) else hidden
        rows = int(value.shape[0])
        if frame.plan is not None and rows != frame.compact_state.layout.local_rows:
            raise ValueError('Native deep decoder returned uncompressed row geometry')
        frame.layer_receipts.append(dict(layer=layer_idx, actual_decoder_local_rows=rows,
            deep_rows_physically_compacted=frame.plan is not None,
            model_reference_forwards=0))
        if _PROFILE_BREAKDOWN and "_t_last_layer" in frame.profile_marks:
            _now = _prof_now()
            frame.profile_marks["layer_ms"][layer_idx] = round((_now - frame.profile_marks["_t_last_layer"]) * 1e3, 2)
            frame.profile_marks["_t_last_layer"] = _now
        method = getattr(frame.runtime, 'record_executed_layer', None)
        if method is not None:
            method(frame.context, layer_idx, actual_local_rows=rows)

    def dflash_full_input(self, frame, features, metadata):
        if frame is None or frame.plan is None:
            return features
        if metadata is not frame.original_metadata:
            raise ValueError('Original DFlash state/store metadata must remain reachable')
        if frame.dflash_expanded:
            raise ValueError('DFlash feature state was already restored for this native forward')
        from .compute_compaction import expand_compact_rows
        _tdf = _prof_now() if _PROFILE_BREAKDOWN else 0.0
        value = expand_compact_rows(features, frame.plan,
            source_layout=frame.source_layout, target_layout=frame.compact_state.layout,
            group=frame.compact_state.layout.group, token_axis=0,
            transport=frame.compact_state.transport)
        if _PROFILE_BREAKDOWN:
            frame.profile_marks["dflash_expand_ms"] = round((_prof_now() - _tdf) * 1e3, 2)
        frame.dflash_expanded = True
        # This is feature movement plus the native DFlash projection/store, not
        # a second LLM request. Removed rows are not claimed as saved DFlash work.
        return value

    def finish(self, model, frame, hidden, executed_layers):
        if frame is None:
            return hidden
        if executed_layers != list(range(int(model.num_layers))):
            raise ValueError('Cannot commit a partial native decoder execution as a completed model')
        _tfin0 = _prof_now() if _PROFILE_BREAKDOWN else 0.0
        if frame.plan is not None:
            from .compute_compaction import restore_sampler_rows
            # Native CP all-gather has already restored compact varlen order.
            # Only output slots are expanded; no removed decoder/FFN row runs.
            hidden = restore_sampler_rows(hidden, frame.plan,
                output_rows=frame.plan.total_original_rows)
        if _PROFILE_BREAKDOWN and frame.plan is not None:
            frame.profile_marks["restore_sampler_ms"] = round((_prof_now() - _tfin0) * 1e3, 2)
            _tfin1 = _prof_now()
        _ams = dict(frame.context.capture_work.get("_prof_attn_ms", {})) if (_PROFILE_BREAKDOWN and frame.plan is not None) else {}
        self.active.pop(id(model), None)
        frame.runtime.finish_model(frame.context, tuple(executed_layers), True)
        if _PROFILE_BREAKDOWN and frame.plan is not None and frame.source_layout.rank == 0:
            fin_ms = round((_prof_now() - _tfin1) * 1e3, 2)
            lms = frame.profile_marks.get("layer_ms", {})
            key_layers = {k: lms.get(k) for k in (3, 4, 8, 14, 15, 20, 24, 32, 39) if k in lms}
            other_vals = [v for k, v in lms.items() if k not in (3, 8, 14, 20)]
            avg_other = round(sum(other_vals) / max(1, len(other_vals)), 2)
            tot_layers = round(sum(lms.values()), 2)
            _attn_tot = sum(_ams.values())
            _pm = frame.profile_marks
            print(
                f"[RK_PROF] sel={frame.plan.total_selected_rows} loc={frame.compact_state.layout.local_rows} "
                f"begin={_pm.get('begin_model_ms',0):.1f}ms "
                f"comp={_pm.get('compact_and_activate_ms',0):.1f}ms(cns={_pm.get('cns_ms',0)},act={_pm.get('act_ms',0)}) "
                f"df_in={_pm.get('dflash_redistr_ms',0):.1f}ms "
                f"attn37={_attn_tot:.1f}ms(L3a={_ams.get(3,0):.1f},L4a={_ams.get(4,0):.1f},L8a={_ams.get(8,0):.1f},L14a={_ams.get(14,0):.1f},L20a={_ams.get(20,0):.1f}) "
                f"layers3_39={tot_layers:.1f}ms(avg_other={avg_other}ms,key={key_layers}) "
                f"df_out={_pm.get('dflash_expand_ms',0):.1f}ms "
                f"samp={_pm.get('restore_sampler_ms',0):.1f}ms "
                f"finish={fin_ms:.1f}ms",
                file=sys.stderr, flush=True,
            )
        return hidden

    def abort(self, model):
        frame = self.active.pop(id(model), None)
        if frame is not None:
            frame.runtime.finish_model(frame.context, tuple(frame.executed_layers), False)


def _is_decoder_call(node):
    if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
        return False
    function = node.value.func
    return (isinstance(function, ast.Subscript)
        and isinstance(function.value, ast.Attribute)
        and isinstance(function.value.value, ast.Name)
        and function.value.value.id == 'self' and function.value.attr == 'layers')


def transform_native_model_source(source):
    """Patch the inspected native loop, preserving its original operators/ABI."""
    tree = ast.parse(textwrap.dedent(source))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('One actual native model forward function is required')
    function = tree.body[0]
    names = [a.arg for a in function.args.args]
    if names != ['self', 'kv_caches', 'input_metadata', 'hidden_states', 'dflash']:
        raise ValueError('Actual native model forward ABI changed')
    loops = [n for n in function.body if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'i']
    if len(loops) != 1:
        raise ValueError('Actual native decoder loop was not uniquely located')
    loop = loops[0]
    decoder = [n for n in loop.body if _is_decoder_call(n)]
    if len(decoder) != 1:
        raise ValueError('Actual native decoder invocation was not uniquely located')
    boundary = ast.parse('''
if input_metadata.is_prompt and i == 3:
    hidden_states, residual, input_metadata, cross_layer_runtime, ngram_embed_hooks, dflash_input, _head_pic_frame = _head_pic_full_boundary(
        self, kv_caches, input_metadata, hidden_states, residual, cross_layer_runtime,
        ngram_embed_hooks, dflash_input, dflash_metadata, dflash, _head_pic_executed)
''').body
    loop.body[0:0] = boundary
    index = loop.body.index(decoder[0]) + 1
    loop.body[index:index] = ast.parse('''
_head_pic_executed.append(i)
_head_pic_full_record(_head_pic_frame, i, hidden_states)
''').body
    dflash_calls = [n for n in ast.walk(function) if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute) and n.func.attr == 'update_main_cache'
        and isinstance(n.func.value, ast.Name) and n.func.value.id == 'dflash']
    if len(dflash_calls) != 1 or len(dflash_calls[0].args) != 3:
        raise ValueError('Actual native DFlash feature consumer changed')
    call = dflash_calls[0]
    call.args[0] = ast.Call(func=ast.Name(id='_head_pic_full_dflash', ctx=ast.Load()),
        args=[ast.Name(id='_head_pic_frame', ctx=ast.Load()), call.args[0], call.args[1]], keywords=[])
    returns = [n for n in function.body if isinstance(n, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, ast.Call):
        raise ValueError('Actual native model output ABI changed')
    out = returns[0].value
    slots = [k for k in out.keywords if k.arg == 'hidden_states']
    if len(slots) != 1:
        raise ValueError('Actual native hidden output field changed')
    slots[0].value = ast.Call(func=ast.Name(id='_head_pic_full_finish', ctx=ast.Load()),
        args=[ast.Name(id='self', ctx=ast.Load()), ast.Name(id='_head_pic_frame', ctx=ast.Load()),
              slots[0].value, ast.Name(id='_head_pic_executed', ctx=ast.Load())], keywords=[])
    start = ast.parse('_head_pic_frame = None\n_head_pic_executed = []').body
    # Preserve a possible native function docstring before the executable body.
    doc = function.body[:1] if function.body and isinstance(function.body[0], ast.Expr) \
        and isinstance(function.body[0].value, ast.Constant) \
        and isinstance(function.body[0].value.value, str) else []
    body = function.body[len(doc):]
    failure = ast.ExceptHandler(type=ast.Name(id='BaseException', ctx=ast.Load()), name=None,
        body=ast.parse('_head_pic_full_abort(self)\nraise').body)
    function.body = doc + start + [ast.Try(body=body, handlers=[failure], orelse=[], finalbody=[])]
    function.decorator_list = []
    return ast.fix_missing_locations(tree)


def install_full_compute_model_hook(handler_getter, *, model_type=None):
    """Install before any request, without constructing weights or running CUDA."""
    if model_type is None:
        from deepinfer.model_executor.models.deepseek import DeepseekModel
        model_type = DeepseekModel
    original = model_type.forward
    if getattr(original, '_head_pic_full_compute_model', False):
        return dict(installed=True, already_installed=True, model_reference_forwards=0)
    hook = FullComputeModelHook(handler_getter)
    tree = transform_native_model_source(inspect.getsource(original))
    namespace = dict(original.__globals__)
    namespace.update(_head_pic_full_boundary=hook.at_boundary,
        _head_pic_full_record=hook.record_layer, _head_pic_full_dflash=hook.dflash_full_input,
        _head_pic_full_finish=hook.finish, _head_pic_full_abort=hook.abort)
    # Annotation evaluation follows the native module's future-annotations ABI.
    import __future__
    exec(compile(tree, original.__code__.co_filename + ':full-compute-pic', 'exec',
        flags=__future__.annotations.compiler_flag), namespace)
    compiled = namespace[original.__name__]
    @functools.wraps(original)
    def changed(self, kv_caches, input_metadata, hidden_states=None, dflash=None):
        # Native decode and its CUDA-graph capture keep the original function.
        if not input_metadata.is_prompt:
            return original(self, kv_caches, input_metadata, hidden_states, dflash)
        return compiled(self, kv_caches, input_metadata, hidden_states, dflash)
    changed._head_pic_full_compute_model = True
    changed._head_pic_full_compute_hook = hook
    model_type.forward = changed
    return dict(installed=True, original_native_decoder_loop=True,
        full_layers_before_compaction=3, physical_deep_decoder_row_compaction=True,
        original_ngram_hashes=True, original_DFlash_store=True,
        sampler_output_ABI_preserved=True, model_reference_forwards=0,
        installation_is_not_model_execution=True)
