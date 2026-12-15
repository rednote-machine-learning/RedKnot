"""One request per expert rank. Only the native prompt entry point is replaced."""
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import inspect
import os
from types import SimpleNamespace
import torch
from .device_backend import assert_device_true, current_stream, new_event
from .runtime.s1_runtime import _index_select_rows, compact_metadata, gather_hidden, normalize_metadata_views, unwrap
from .selector import DEFAULT_KEEP_PCT, Selector, score_suffix

LAZY_FIELDS = ("residual", "post_layer_mix", "comb_res_mix", "pre_layer_mix")


def take_lazy(value, indices):
    result = copy(value)
    for key in LAZY_FIELDS:
        field = getattr(value, key)
        setattr(result, key, _index_select_rows(field, indices, torch, dim=1) if field is not None else None)
    return result


def combine(old, new, old_dest, new_dest, size, axis=0):
    shape = list(new.shape)
    shape[axis] = size
    result = new.new_empty(shape)
    result.index_copy_(axis, old_dest, old)
    result.index_copy_(axis, new_dest, new)
    return result


def ensure_ngram_token_ids(model, meta):
    """Populate contiguous `meta.ngram_token_ids` on DeepInfer builds with deferred preparation."""
    if model.engram_runtime is None:
        return None
    existing = getattr(meta, "ngram_token_ids", None)
    if existing is not None:
        return existing
    if hasattr(meta, "prepare_ngram_token_ids"):
        from deepinfer.model_executor.models.v4_modules.engram import CompressedTokenizer

        ngram_ids = meta.prepare_ngram_token_ids(
            ngram_size=model.cfg.engram.engram_max_ngram_size,
            pad_token=CompressedTokenizer.compressed_pad_token,
            image_sentinel=CompressedTokenizer.IMAGE_SENTINEL,
        )
        meta.ngram_token_ids = ngram_ids
        return ngram_ids
    return None


def embed_hooks(model, meta, wanted=None):
    if model.engram_runtime is None:
        return {}
    if hasattr(model, "ngram_multipliers"):
        import tile_kernels

        keys = tile_kernels.engram.engram_hash(
            meta.ngram_token_ids,
            model.ngram_multipliers,
            model.ngram_vocab_sizes,
            model.ngram_offsets,
            getattr(meta, "images_seq_mask", None),
        )
        hooks = model.engram_runtime.fetch(keys)
    else:
        ngram_token_ids = ensure_ngram_token_ids(model, meta)
        hooks = model.engram_runtime.fetch(
            ngram_token_ids,
            getattr(meta, "images_seq_mask", None),
            is_prompt=meta.is_prompt,
        )
    if wanted is not None:
        for i in tuple(hooks):
            if i not in wanted:
                hooks.pop(i)()
    return hooks


def compact(meta, positions):
    result = compact_metadata(meta, positions, meta.cu_seqlens_q.new_tensor([0, len(positions)]))
    result.input_ids = _index_select_rows(meta.input_ids, positions, torch)
    return result


def sequence_view(seq, api, tokens, frame, runner):
    from math import ceil
    import numpy as np

    ids = np.asarray(tokens, dtype=np.int32)
    encoded = api.CompressedTokenizer.encode(ids) if runner.model_config.use_compressed_tokenizer else ids
    # The prompt API exposes the allocator's [page, begin, end, destination] plan.
    segments = frame.load_segments_ca["1"].tolist()
    pages = [row[0] for row in sorted(segments, key=lambda s: s[3]) if row[2] > row[1]]
    if len(pages) != ceil(len(ids) / runner.block_size):
        raise RuntimeError("Native page plan does not cover the complete prompt.")
    return api.SequenceMetadata(
        request_id=seq.request_id,
        seq_id=seq.seq_id,
        is_prompt=True,
        seq_data=api.SequenceData(ids),
        compressed_seq_data=api.SequenceData(encoded),
        multi_modal_data=None,
        sampling_params=seq.sampling_params,
        block_table=pages,
        seqlen_q=len(ids),
        seqlen_k=len(ids),
        last_output_token=0,
        last_accepted_token=[],
        last_next_n_token=[],
        state_id=int(frame.state_block_idx[0]),
    )


def position_rows(available, needed):
    if needed.numel() == 0:
        return torch.empty(0, device=available.device, dtype=torch.long)
    if available.numel() == 0:
        raise RuntimeError("Required positions absent.")
    ix = torch.searchsorted(available, needed)
    assert_device_true(
        available[ix.clamp(max=len(available) - 1)] == needed,
        "Required positions absent.",
        torch_module=torch,
    )
    return ix


class PromptEmbedding:
    """Own the dense or FP8 layer-14 Engram prompt embedding until promotion finishes."""

    def __init__(self, length):
        self.length = length
        self.storage = None

    def append(self, offset, result):
        embedding = unwrap(result)
        packed = isinstance(embedding, tuple)
        values = embedding if packed else (embedding,)
        if self.storage is None:
            self.packed = packed
            self.storage = tuple(v.new_empty((self.length, *v.shape[1:])) for v in values)
        if packed != self.packed or len(values) != len(self.storage):
            raise ValueError("Engram layout changed across prompt chunks.")
        for dest, value in zip(self.storage, values):
            dest[offset : offset + value.shape[0]].copy_(value)

    def get(self, rows):
        value = self.storage if self.packed else self.storage[0]
        return gather_hidden(value, rows, torch)


class HostTransferPool:
    """Per-rank host offload pool with pinned-memory fast path and safe pageable fallback."""

    def __init__(self, *, allow_pinned=True, empty_fn=None):
        self.free = {}
        self.staging = {}
        self.allocated_bytes = self.peak_bytes = self.allocations = 0
        self.in_use = 0
        self.pinned_enabled = bool(allow_pinned)
        self.fallback_reason = None
        self._empty_fn = empty_fn or torch.empty

    def _allocate(self, elements, dtype):
        if self.pinned_enabled:
            try:
                buf = self._empty_fn(elements, dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError as exc:
                self.pinned_enabled = False
                self.fallback_reason = str(exc)
                buf = self._empty_fn(elements, dtype=dtype, device="cpu", pin_memory=False)
        else:
            buf = self._empty_fn(elements, dtype=dtype, device="cpu", pin_memory=False)
        self.allocations += 1
        self.allocated_bytes += buf.numel() * buf.element_size()
        self.peak_bytes = max(self.peak_bytes, self.allocated_bytes)
        return buf

    def borrow(self, template):
        slots = self.free.setdefault(template.dtype, [])
        size = template.numel()
        if slots:
            index = min(
                range(len(slots)),
                key=lambda i: (slots[i][0].numel() < size, abs(slots[i][0].numel() - size)),
            )
            buf, event = slots.pop(index)
            if event is not None:
                event.synchronize()
            if buf.numel() < size:
                self.allocated_bytes -= buf.numel() * buf.element_size()
                del buf
                buf = self._allocate(size, template.dtype)
        else:
            buf = self._allocate(size, template.dtype)
        self.in_use += 1
        return buf, buf[:size].view(template.shape)

    def give_back(self, buf, event):
        self.free[buf.dtype].append((buf, event))
        self.in_use -= 1

    def gather(self, tensor, dim, indices, device):
        # Double buffering bounds live H2D sources while the next CPU gather proceeds.
        slots = self.staging.setdefault(tensor.dtype, [None, None])
        slot = slots.pop(0)
        if slot is not None:
            buf, pending = slot
            if pending is not None:
                pending.synchronize()
        else:
            buf = None
        if buf is None or buf.numel() < tensor.numel():
            if buf is not None:
                self.allocated_bytes -= buf.numel() * buf.element_size()
                del buf
            buf = self._allocate(tensor.numel(), tensor.dtype)
        shape = list(tensor.shape)
        shape[dim] = len(indices)
        elements = tensor.numel() // tensor.shape[dim] * len(indices)
        view = buf[:elements].view(shape)
        use_async = bool(buf.is_pinned()) and getattr(device, "type", str(device)) != "cpu"
        done = None
        try:
            torch.index_select(tensor, dim, indices, out=view)
            return view.to(device, non_blocking=use_async)
        finally:
            if use_async:
                done = new_event(torch)
                done.record(current_stream(device, torch))
            slots.append((buf, done))

    def stats(self):
        return dict(
            mode="pinned" if self.pinned_enabled else "pageable_fallback",
            pinned_enabled=self.pinned_enabled,
            allocated_bytes=self.allocated_bytes,
            peak_bytes=self.peak_bytes,
            allocations=self.allocations,
            fallback_reason=self.fallback_reason,
        )

    def clear(self):
        if self.in_use:
            raise RuntimeError("Cannot clear a host pool with borrowed frames.")
        for slots in [*self.free.values(), *self.staging.values()]:
            for slot in slots:
                if slot is not None and slot[1] is not None:
                    slot[1].synchronize()
        self.free.clear()
        self.staging.clear()
        self.allocated_bytes = 0


PinnedHostPool = HostTransferPool
HOST_POOL = HostTransferPool()


class FrontFrames:
    def __init__(self, offload, *, pool=None):
        self.columns = []
        self.offload = offload
        self.borrowed = []
        self.pool = HOST_POOL if pool is None else pool

    def append(self, hidden, lazy, topk):
        values = [hidden, *(getattr(lazy, k) for k in LAZY_FIELDS), topk]
        if self.offload:
            copies = []
            owned = []
            any_async = False
            try:
                for src in values:
                    if src is None:
                        copies.append(None)
                    else:
                        buf, dst = self.pool.borrow(src)
                        owned.append(buf)
                        copies.append(dst)
                        use_async = bool(buf.is_pinned()) and src.device.type != "cpu"
                        any_async = any_async or use_async
                        dst.copy_(src, non_blocking=use_async)
            finally:
                event = None
                if any_async:
                    event = new_event(torch)
                    event.record()
                self.borrowed.extend((buf, event) for buf in owned)
        else:
            copies, event = values, None
        self.columns.append((copies, event, type(lazy)))

    def select(self, positions):
        gathered = [[] for _ in range(6)]
        start = 0
        for tensors, event, lazy_type in self.columns:
            end = start + len(tensors[0])
            local = positions[(positions >= start) & (positions < end)] - start
            if event is not None:
                event.synchronize()
            if self.offload:
                local = local.cpu()
            for j, tensor in enumerate(tensors):
                if tensor is None:
                    continue
                dim = 1 if 1 <= j <= 4 else 0
                value = (
                    self.pool.gather(tensor, dim, local, positions.device)
                    if self.offload
                    else tensor.index_select(dim, local)
                )
                gathered[j].append(value)
            start = end
        vals = [torch.cat(col, dim=1 if 1 <= i <= 4 else 0) if col else None for i, col in enumerate(gathered)]
        return vals[0], lazy_type(**dict(zip(LAZY_FIELDS, vals[1:5]))), vals[5]

    def release(self):
        self.columns.clear()
        for buf, event in self.borrowed:
            self.pool.give_back(buf, event)
        self.borrowed.clear()


@dataclass
class PassResult:
    pos: torch.Tensor
    hidden: torch.Tensor
    lazy: object
    topk: torch.Tensor
    layers: dict


class DirectPrefill:
    def __init__(
        self,
        runner,
        profile,
        bank,
        documents,
        length,
        keep_pct=DEFAULT_KEEP_PCT,
        *,
        tokens,
        window=None,
        head=None,
        score_start=None,
        complete_consumer=True,
        release_after_final_selection=True,
        release_layer_temporaries=True,
    ):
        self.runner = runner
        self.model = runner.model.model
        self.profile = profile
        self.bank = bank
        self.length = length
        self.tokens = tokens
        self.device = self.model.embed_tokens.weight.device
        self.selector = Selector(documents, length, keep_pct, self.device, window, head)
        self.frames = FrontFrames(profile.offload_l2_residuals)
        self.masks = []
        self.front_work = 0
        self.layer14_embedding = (
            PromptEmbedding(length)
            if not profile.offload_l2_residuals and self.model.layers[14].engram is not None
            else None
        )
        self.dflash = runner.model.MTP_module
        if not self.dflash or any(i < 21 for i in self.dflash.target_layer_ids):
            raise ValueError("This direct tail requires DFlash targets in layers 21 and above.")
        attn_probe = self.model.layers[3].self_attn
        self._prefill_attn_takes_runtime = (
            "cross_layer_runtime" in inspect.signature(attn_probe._prefill_attention).parameters
        )
        self._wv_takes_is_prompt = "is_prompt" in inspect.signature(attn_probe._wv_and_o_proj).parameters
        self.suffix = documents[-1].end if score_start is None else score_start
        if not documents[-1].end <= self.suffix < length:
            raise ValueError(
                f"Causal suffix scoring requires documents[-1].end <= score_start < length, "
                f"got score_start={self.suffix}, doc_end={documents[-1].end}, length={length}."
            )
        self.front_scores = torch.full((length // 2,), -float("inf"), device=self.device)
        self.index_keys = {}
        self.ended = False
        self.release_after_final_selection = release_after_final_selection
        self.release_layer_temporaries = release_layer_temporaries
        self.selection_complete = False
        self.complete_consumer = complete_consumer
        self.consumer_work = None
        self.consumer_extra = None
        self.consumer_added = None

    def with_required_consumer(self, selected, full, added=None):
        # The last ranking has already completed. Keep its original mask and promotion budget.
        required = full.yoco_consumer_positions.long()
        ix = torch.searchsorted(selected, required).clamp_max(len(selected) - 1)
        self.consumer_extra = required[selected[ix] != required].unique(sorted=True)
        self.consumer_added = added
        self.consumer_work = {}
        if not len(self.consumer_extra):
            return selected, added
        execution = torch.cat((selected, self.consumer_extra)).sort().values
        if added is not None:
            added = torch.cat((added, self.consumer_extra)).sort().values
        return execution, added

    def consumer_receipt(self, ranked):
        import numpy as np

        extra = self.consumer_extra.tolist()
        selected = np.asarray(ranked, dtype=np.int64)
        changed = None if self.consumer_added is None else self.consumer_added.tolist()
        reuse = bool(changed)
        baseline, measured = {}, {}
        for layer in range(3, 21):
            if reuse and layer < 8:
                lo = np.searchsorted(changed, selected - 127)
                hi = np.searchsorted(changed, selected, side="right")
                changed = selected[hi > lo]
                base = len(changed)
            else:
                base = len(selected)
            baseline[str(layer)] = base
            measured[str(layer)] = self.consumer_work[layer]
        delta = {key: measured[key] - base for key, base in baseline.items()}
        assert all(value >= 0 for value in delta.values())
        assert extra or sum(delta.values()) == 0
        return dict(
            extra_positions=extra,
            ranked_rows=len(selected),
            execution_rows=len(selected) + len(extra),
            baseline_layer_rows=baseline,
            measured_layer_rows=measured,
            extra_layer_rows=delta,
            total_extra_layer_rows=sum(delta.values()),
        )

    def engram_hook(self, layer, meta, positions):
        if layer == 14 and self.layer14_embedding is not None:
            return lambda: self.layer14_embedding.get(positions)
        return embed_hooks(self.model, meta, {layer}).get(layer)

    def prepare_keys(self):
        # Materialize each anchor index projection once per request before scoring.
        for layer in (14, 20)[: len(self.selector.fractions) - 1]:
            self.index_keys[layer] = self.bank.index_keys(layer)

    def front(self, meta, caches):
        from unittest.mock import patch
        from deepinfer.model_executor.models.v4_modules.cross_layer import CrossLayerRuntime

        cross = CrossLayerRuntime()
        hooks = embed_hooks(self.model, meta, {0, 1, 2, 14} if self.layer14_embedding is not None else range(3))
        h, lazy = self.model.embed_tokens(meta.input_ids), None
        for i in range(3):
            layer = self.model.layers[i]
            if i != 2:
                h, lazy = layer(h, caches[i], meta, lazy, embed_hook=hooks.get(i), cross_layer_runtime=cross)
                continue
            # Tap L2's actual index logits once; scoring uses the native query and key layout.
            indexer = layer.self_attn.index_attn
            original = indexer._compute_prefill_p_sum
            start = self.front_work

            def reduce_suffix(q, kv, weights, m, chunk, candidates, block_size, runtime):
                logits = original(q, kv, weights, m, chunk, candidates, block_size, runtime)
                a, z, _ = chunk.indices(m.total_q)
                first = max(0, self.suffix - start - a)
                if first < z - a:
                    width = min(len(self.front_scores), len(kv[0]), logits.shape[1])
                    ends = m.ke[indexer.ratio_key][a + first : z]
                    valid = torch.arange(width, device=logits.device)[None, :] < ends[:, None]
                    vals = logits[first:, :width].masked_fill(~valid, -float("inf")).amax(0)
                    self.front_scores[:width] = torch.maximum(self.front_scores[:width], vals)
                return logits

            with patch.object(indexer, "_compute_prefill_p_sum", reduce_suffix):
                h, lazy = layer(h, caches[i], meta, lazy, embed_hook=hooks.get(i), cross_layer_runtime=cross)
        if self.layer14_embedding is not None:
            self.layer14_embedding.append(self.front_work, hooks[14]())
        self.frames.append(h, lazy, cross.topk_indices)
        self.front_work += meta.total_q

    def suffix_scores(self, layer, previous, full, caches):
        a = self.model.layers[layer].self_attn
        pos = previous.pos[previous.pos >= self.suffix]
        loc = position_rows(previous.pos, pos)
        lm = compact(full, pos)
        mod = self.model.layers[layer]
        hook = self.engram_hook(layer, lm, pos) if mod.engram is not None else None
        intervention = (
            (lambda trunk: mod.engram(trunk, hook, getattr(lm, "images_seq_mask", None))) if hook is not None else None
        )
        packed, bf, _ = mod.attn_norm_forward(previous.hidden[loc], take_lazy(previous.lazy, loc), intervention)
        qa, _ = a._project_q_and_swa(packed, bf if a.yoco_swa_share_hidden else None)
        _, iq = a._project_q_b(qa, lm.positions)
        _, weights = a._project_current_hidden_inputs(bf)
        keys = self.index_keys[layer]
        smeta = compact(full, pos.long())
        return score_suffix(a.index_attn, iq, weights, keys, smeta, ((pos + 1) // a.kv_compress_ratio).int())

    def group(self, start, end, state, full, caches, former=None, added=None):
        from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
        from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
        from deepinfer.model_executor.models.v4_modules.cross_layer import CrossLayerRuntime

        p, h, lazy, topk = state.pos, state.hidden, state.lazy, state.topk
        records = {} if self.selection_complete else dict(state.layers)
        if self.release_layer_temporaries:
            state.hidden = state.lazy = state.topk = None
        changed = added
        native = CrossLayerRuntime()
        mem_global = None
        for i in range(start, end):
            layer = self.model.layers[i]
            a = layer.self_attn
            reuse = former is not None and i in former.layers and i < 8
            if reuse:
                # Causal changes spread by at most 127 tokens per local step before source L8.
                lower = torch.searchsorted(changed, p - 127)
                upper = torch.searchsorted(changed, p, right=True)
                active = torch.where(upper > lower)[0]
                changed = p[active]
            else:
                active = torch.arange(len(p), device=p.device)
            if self.consumer_work is not None:
                self.consumer_work[i] = len(active)
            qp = p[active]
            m = compact(full, qp)
            rh = h.index_select(0, active) if reuse else h
            rl = take_lazy(lazy, active) if reuse else lazy
            hook = self.engram_hook(i, m, qp) if layer.engram is not None else None
            inv = (lambda x: layer.engram(x, hook, getattr(m, "images_seq_mask", None))) if hook is not None else None
            packed, bf, carry = layer.attn_norm_forward(rh, copy(rl), inv)
            qa, raw_swa = a._project_q_and_swa(packed, bf if a.yoco_swa_share_hidden else None)
            q, iq = a._project_q_b(qa, m.positions)
            raw, w = a._project_current_hidden_inputs(bf)
            if i == 20 and raw is None:
                raw = a.shared_hidden_kv_proj(bf)
            new_swa, wait = a._prepare_swa_kv(raw_swa, caches[i].swa_cache, m, False)
            if wait is not None:
                raise ValueError("The direct path requires CP1.")
            if reuse:
                keep = torch.ones(len(p), device=p.device, dtype=torch.bool)
                keep[active] = False
                stay = torch.where(keep)[0]
                before = position_rows(former.pos, p[stay])
                prev = former.layers.pop(i) if self.release_layer_temporaries else former.layers[i]
                swa = combine(prev[2][before], new_swa, stay, active, len(p))
            else:
                swa = new_swa
            if i in (8, 14, 20):
                self.bank.write_global(i, p, raw, caches[i], full)
            source = 2 if i < 8 else 8 if i < 14 else 14 if i < 20 else 20
            if mem_global is None or i == source:
                size = full.total_k_compressed[a.ratio_key]
                mem_global = bf.new_empty((size, 1, 512))
                load_paged_kv_cache(caches[source].ca_cache, full.load_segments_ca[a.ratio_key], size, out=mem_global)
            if a.has_local_index:
                topk = a.index_attn(
                    w,
                    iq,
                    None,
                    kv_cache=caches[source].ica_cache,
                    state_cache=caches[source].ica_state,
                    input_metadata=m,
                    store_kv=False,
                    cross_layer_runtime=native,
                )
            tk = topk.index_select(0, active) if reuse else topk
            min_key_pos = 0
            if i == 20 and getattr(full, "yoco_compaction_enabled", False):
                keep_tokens = int(os.environ.get("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "140"))
                min_key_pos = max(0, self.length - keep_tokens)
            memory, idx, lookup = self.bank.swa_memory(i, p, swa, qp, min_key_pos=min_key_pos)
            joint = torch.cat((memory, mem_global))
            if hasattr(native, "prefill_kv_index"):
                native.prefill_kv_index = None
            if self._prefill_attn_takes_runtime:
                ctx = a._prefill_attention(q, joint, tk, idx, 0, len(memory), m, native)
            else:
                ctx = a._prefill_attention(q, joint, tk, idx, 0, len(memory), m)
            out = (
                a._wv_and_o_proj(ctx, m.positions, is_prompt=True)
                if self._wv_takes_is_prompt
                else a._wv_and_o_proj(ctx, m.positions)
            )
            wanted = torch.arange(max(0, self.length - 128), self.length, device=p.device)
            block = caches[i].swa_cache.shape[1]
            base = full.slot_mapping_store_swa[-1] - (self.length - 1) % block
            store_kv_cache(memory.index_select(0, lookup[wanted]), caches[i].swa_cache, (base + wanted % block).int())
            if i == 20:
                cm = full.get_consumer_view()
                tail = position_rows(p, cm.positions.long())
                self.shared_hidden = bf.index_select(0, tail).clone()
                out, carry = out.index_select(0, tail), take_lazy(carry, tail)
                m = cm
                native.topk_indices = tk.index_select(0, tail)
                if native.block_candidate_idxs is not None:
                    native.block_candidate_idxs = native.block_candidate_idxs.index_select(0, tail)
                    native.candidate_mqa_lens = None
                    native.candidate_mqa_schedule_metadata.clear()
                self.tail_runtime = native
                p = cm.positions.long()
            fp, fb, rl = layer.ffn_norm_forward(out, carry)
            if self.selection_complete or self.release_layer_temporaries:
                del joint, memory, ctx, q, qa, iq, raw_swa, packed, bf, raw, w, idx, lookup, out, carry
            if self.release_layer_temporaries:
                del rh, hook, inv, new_swa
            nh = layer.mlp(fp, fb, m)
            if self.release_layer_temporaries:
                del fp, fb
            if reuse:
                h = combine(prev[0][before], nh, stay, active, len(p))
                lazy = copy(rl)
                for key in LAZY_FIELDS:
                    current = getattr(rl, key)
                    v = (
                        combine(getattr(prev[1], key).index_select(1, before), current, stay, active, len(p), 1)
                        if current is not None
                        else None
                    )
                    setattr(lazy, key, v)
            else:
                h, lazy = nh, rl
            if i < 8 and not self.selection_complete:
                records[i] = (h, lazy, swa)
            if reuse and self.release_layer_temporaries:
                del prev
        return PassResult(p, h, lazy, topk, records)

    def from_front(self, pos, *, final=False):
        h, lazy, topk = self.frames.select(pos)
        if final and self.release_after_final_selection:
            self.frames.release()
            self.index_keys.clear()
            self.front_scores = None
            self.selection_complete = True
        return PassResult(pos, h, lazy, topk, {})

    def tail(self, state, full, caches):
        from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
        from deepinfer.model_executor.model_output import CausalLMForwardOutput
        from deepinfer.model_executor.models.v4_modules.hc import HCLayerMixin
        from deepinfer.model_executor.models.v4_modules.mhc_ops import mhc_pre_apply_mix

        cm = full.get_consumer_view()
        cross = self.tail_runtime
        cross.shared_hidden = self.shared_hidden
        mod = self.model.layers[20].self_attn
        size = cm.total_k_compressed[mod.ratio_key]
        offset = cm.total_k_swa + cm.total_q
        cross.loaded_prefill_kv = state.hidden.new_empty((offset + size, 1, 512))
        cross.loaded_prefill_kv_main_offset = offset
        load_paged_kv_cache(
            caches[20].ca_cache, cm.load_segments_ca[mod.ratio_key], size, out=cross.loaded_prefill_kv[offset:]
        )
        h, lazy = state.hidden, state.lazy
        features = h.new_empty((cm.total_q, self.model.dflash_input_size))
        for i in range(21, self.model.num_layers):
            h, lazy = self.model.layers[i](h, caches[i], cm, lazy, cross_layer_runtime=cross, dflash_input=features)
        self.dflash.update_main_cache(features, cm, caches)
        if h.ndim == 2:
            h = HCLayerMixin.hc_post(h, lazy)
        if self.model.hc_shifted:
            h = mhc_pre_apply_mix(h, lazy.pre_layer_mix)
        else:
            h = self.model.hc_head(h)
        return CausalLMForwardOutput(hidden_states=self.model.output_norm(h))

    @contextmanager
    def installed(self):
        from deepinfer.utils import allow_cuda_sync
        import deepinfer.worker.model_runner as api

        original = self.runner.execute_main_model

        def execute(seqs, caches, metadata_zos=None, total_q=None):
            if not seqs or not seqs[0].is_prompt:
                return original(seqs, caches, metadata_zos, total_q)
            if len(seqs) != 1 or self.ended or seqs[0].is_placeholder:
                raise ValueError(
                    f"Unexpected native prompt batch: count={len(seqs)}, "
                    f"prefill_complete={self.ended}, placeholder={seqs[0].is_placeholder}, "
                    f"front_rows={self.front_work}, input_rows={self.length}."
                )
            with torch.inference_mode(), allow_cuda_sync():
                frame, _, _, _, graph_size = self.runner._prepare_input_driver(seqs, metadata_zos, total_q)
                self.front(frame, caches)
                if self.front_work < self.length:
                    cm = frame.get_consumer_view()
                    result = self.model.allocate_output(cm.total_q)
                else:
                    if self.front_work != self.length:
                        raise ValueError("Prompt length differs from the bound document layout.")
                    if frame.total_q == self.length:
                        full = frame
                    else:
                        from deepinfer.ve.schema import free_deferred_pool_handles

                        allseq = sequence_view(seqs[0], api, self.tokens, frame, self.runner)
                        free_deferred_pool_handles()
                        full = self.runner._prepare_input_driver([allseq], None, self.length)[0]
                    probe = self.model.layers[2].self_attn
                    full.compute_attn_info(
                        probe.max_model_len,
                        probe.window_size,
                        caches[2].ca_cache.shape[1] * probe.kv_compress_ratio,
                    )
                    ensure_ngram_token_ids(self.model, full)
                    normalize_metadata_views(full, torch)
                    pos = self.selector.first(self.front_scores)
                    self.masks = [pos]
                    stages = len(self.selector.fractions)
                    if self.complete_consumer and stages == 1:
                        pos, _ = self.with_required_consumer(pos, full)
                    initial = self.from_front(pos, final=stages == 1)
                    for stage, next_layer in enumerate((14, 20)[: stages - 1], 1):
                        previous = self.group(3 if stage == 1 else 14, next_layer, initial, full, caches)
                        if self.release_layer_temporaries:
                            del initial
                        scores = self.suffix_scores(next_layer, previous, full, caches)
                        union, added = self.selector.promote(pos, scores, stage)
                        self.masks.append(union)
                        # Every expert rank enters the same layer collectives even when tails cover the budget.
                        reuse = previous if len(added) else None
                        final = stage == stages - 1
                        if self.complete_consumer and final:
                            union, added = self.with_required_consumer(union, full, added)
                        if self.release_layer_temporaries or (final and self.release_after_final_selection):
                            if reuse is not None:
                                reuse = SimpleNamespace(pos=previous.pos, layers=dict(previous.layers))
                            del previous, scores
                            if not self.release_layer_temporaries:
                                del initial
                        initial = self.group(
                            3, next_layer, self.from_front(union, final=final), full, caches, reuse, added
                        )
                        if self.selection_complete or self.release_layer_temporaries:
                            del reuse
                        pos = union
                    first_layer = 3 if stages == 1 else 14 if stages == 2 else 20
                    result = self.tail(self.group(first_layer, 21, initial, full, caches), full, caches)
                    frame_positions = frame.get_consumer_view().positions.long()
                    rows = position_rows(full.get_consumer_view().positions.long(), frame_positions)
                    result = type(result)(hidden_states=result.hidden_states.index_select(0, rows))
                    self.layer14_embedding = None
                    self.ended = True
                return api.MainModelOutput(model_output=result, input_metadata=frame, graph_size=graph_size)

        self.runner.execute_main_model = execute
        try:
            yield self
        finally:
            self.runner.execute_main_model = original
            self.frames.release()
