"""Pinned checkpoint-owned V4.1 chat/tool codec; no substitute chat template."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from bisect import bisect_left, bisect_right
from pathlib import Path
import queue
from types import FunctionType

try:
    from .engine_bridge import token_digest
except ImportError:
    from engine_bridge import token_digest

ENCODER_SHA256 = "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2"


def load_encoder(path):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ENCODER_SHA256:
        raise ValueError("checkpoint chat encoder source changed")
    spec = importlib.util.spec_from_file_location("s2_checkpoint_encoding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_newline_chunk_safe_tokenizer(backend):
    """Return True iff splitting on `\n` before non-whitespace non-`<` chars is bit-exact for this Rust tokenizer."""
    to_str = getattr(backend, "to_str", None)
    if not callable(to_str) or not hasattr(backend, "encode_batch"):
        return False
    try:
        spec = json.loads(to_str())
    except Exception:
        return False
    norm = spec.get("normalizer")
    if norm is not None:
        if norm.get("type") != "Sequence" or norm.get("normalizers"):
            return False
    for tok in spec.get("added_tokens") or ():
        c = tok.get("content", "")
        if "\n" in c or "\r" in c:
            return False
    pt = spec.get("pre_tokenizer") or {}
    if pt.get("type") != "Sequence":
        return False
    pts = pt.get("pretokenizers") or []
    if not pts or pts[-1].get("type") != "ByteLevel":
        return False
    if pts[-1].get("add_prefix_space", False) or pts[-1].get("use_regex", False):
        return False
    # Verify every Split regex either excludes newlines or terminates matches after [\r\n]
    for sub in pts[:-1]:
        if sub.get("type") != "Split" or sub.get("behavior") != "Isolated":
            return False
    # Explicitly match the pinned DeepSeek V4.1 Sequence pre_tokenizer pattern
    regexes = [sub.get("pattern", {}).get("Regex", "") for sub in pts[:-1]]
    if len(regexes) == 3 and "[^\r\n" in regexes[2] and "[\r\n]+" in regexes[2]:
        return True
    return False


def _newline_safe_cuts(text, num_chunks=8, min_len=32768):
    n = len(text)
    if n < min_len or num_chunks <= 1:
        return (0, n)
    step = n // num_chunks
    cuts = [0]
    pos = 0
    while pos + step < n:
        idx = text.find("\n", pos + step)
        found = -1
        while idx >= 0 and idx + 1 < n:
            nxt = text[idx + 1]
            if not nxt.isspace() and nxt != "<":
                found = idx + 1
                break
            idx = text.find("\n", idx + 1)
        if found < 0:
            break
        cuts.append(found)
        pos = found
    if cuts[-1] != n:
        cuts.append(n)
    return tuple(cuts)


class _LazyChunkOffsets:
    """O(1)-construction offset view over Rust Encoding chunks; materializes tuples only if iterated."""
    __slots__ = ("_encs", "_cuts", "_tok_bases", "_total", "_cached")

    def __init__(self, encs, cuts, tok_bases, total):
        self._encs = encs
        self._cuts = cuts
        self._tok_bases = tok_bases
        self._total = total
        self._cached = None

    def __len__(self):
        return self._total

    def _materialize(self):
        if self._cached is None:
            out = []
            for enc, cut in zip(self._encs, self._cuts):
                if cut == 0:
                    out.extend(enc.offsets)
                else:
                    out.extend((a + cut, b + cut) for a, b in enc.offsets)
            self._cached = tuple(out)
        return self._cached

    def __iter__(self):
        return iter(self._materialize())

    def __getitem__(self, idx):
        return self._materialize()[idx]

    def span_to_token_range(self, start, end):
        if start >= end or self._total == 0:
            return -1, -1
        cuts = self._cuts
        encs = self._encs
        bases = self._tok_bases
        n_chunks = len(encs)
        ci_lo = bisect_right(cuts, start) - 1
        if ci_lo < 0:
            ci_lo = 0
        elif ci_lo >= n_chunks:
            return -1, -1
        # Locate first token with start <= a < b <= end
        t_lo = None
        ci = ci_lo
        while ci < n_chunks and cuts[ci] < end:
            c_start = cuts[ci]
            rel_s = max(0, start - c_start)
            enc = encs[ci]
            c_len = len(enc)
            if c_len == 0:
                ci += 1
                continue
            cand = enc.char_to_token(rel_s)
            if cand is None:
                # Scan forward for first mapped char in this chunk within [start, end)
                c_end = min(end, cuts[ci + 1]) - c_start
                p = rel_s + 1
                while p < c_end and cand is None:
                    cand = enc.char_to_token(p)
                    p += 1
            if cand is not None:
                while cand < c_len:
                    ab = enc.token_to_chars(cand)
                    if ab is None:
                        cand += 1
                        continue
                    a, b = ab[0] + c_start, ab[1] + c_start
                    if a >= end:
                        return -1, -1
                    if start <= a < b <= end:
                        t_lo = bases[ci] + cand
                        break
                    if b > end:
                        return -1, -1
                    cand += 1
                if t_lo is not None:
                    break
            ci += 1
        if t_lo is None:
            return -1, -1
        # Locate last token with start <= a < b <= end
        ci_hi = bisect_right(cuts, end - 1) - 1
        if ci_hi >= n_chunks:
            ci_hi = n_chunks - 1
        t_hi = None
        ci = ci_hi
        while ci >= ci_lo:
            c_start = cuts[ci]
            enc = encs[ci]
            c_len = len(enc)
            if c_len == 0:
                ci -= 1
                continue
            rel_e = min(cuts[ci + 1], end) - c_start - 1
            if rel_e < 0:
                ci -= 1
                continue
            cand = enc.char_to_token(rel_e)
            if cand is None:
                p = rel_e - 1
                min_p = max(0, start - c_start)
                while p >= min_p and cand is None:
                    cand = enc.char_to_token(p)
                    p -= 1
            if cand is not None:
                while cand >= 0:
                    ab = enc.token_to_chars(cand)
                    if ab is None:
                        cand -= 1
                        continue
                    a, b = ab[0] + c_start, ab[1] + c_start
                    if b <= start:
                        break
                    if start <= a < b <= end:
                        t_hi = bases[ci] + cand + 1
                        break
                    cand -= 1
                if t_hi is not None:
                    break
            ci -= 1
        if t_hi is None or t_hi <= t_lo:
            return -1, -1
        return t_lo, t_hi


def token_encoding(tokenizer, text):
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    if hasattr(backend, "encode_batch"):
        encoded = backend.encode_batch([text], add_special_tokens=False)[0]
    else:
        encoded = backend.encode(text, add_special_tokens=False)
    if not hasattr(encoded, "ids") or not hasattr(encoded, "offsets"):
        raise TypeError("fast tokenizer offsets required for explicit document spans")
    return tuple(encoded.ids), tuple(encoded.offsets)


def decode_ids(tokenizer, ids):
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    return backend.decode(list(ids), skip_special_tokens=False)


class CheckpointCodec:
    def __init__(self, encoder_path, tokenizer, *, thinking_mode="thinking", reasoning_effort=75):
        if thinking_mode not in ("thinking", "chat"):
            raise ValueError("unsupported thinking mode")
        self.encoder = load_encoder(encoder_path)
        self.tokenizer, self.thinking_mode, self.reasoning_effort = tokenizer, thinking_mode, reasoning_effort
        backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        self._fast_backend_json = None
        self._chunk_safe = False
        self._tok_pool = None
        if hasattr(backend, "encode_batch") and callable(getattr(backend, "to_str", None)):
            try:
                from tokenizers import Tokenizer as _RustTokenizer
                if isinstance(backend, _RustTokenizer):
                    self._fast_backend_json = backend.to_str()
                    self._chunk_safe = _is_newline_chunk_safe_tokenizer(backend)
                    pool = queue.SimpleQueue()
                    pool.put(backend)
                    for _ in range(7):
                        pool.put(_RustTokenizer.from_str(self._fast_backend_json))
                    self._tok_pool = pool
            except Exception:
                self._fast_backend_json = None
                self._chunk_safe = False
                self._tok_pool = None

    def _encode_prompt_fast(self, prompt):
        if self._tok_pool is not None:
            try:
                backend = self._tok_pool.get_nowait()
                borrowed = True
            except queue.Empty:
                backend = getattr(self.tokenizer, "backend_tokenizer", self.tokenizer)
                borrowed = False
            try:
                if self._chunk_safe and len(prompt) >= 32768:
                    n_chunks = 24 if len(prompt) >= 262144 else (16 if len(prompt) >= 131072 else 8)
                    cuts = _newline_safe_cuts(prompt, num_chunks=n_chunks, min_len=32768)
                    chunks = [prompt[a:b] for a, b in zip(cuts, cuts[1:])]
                    encs = backend.encode_batch(chunks, add_special_tokens=False)
                else:
                    cuts = (0, len(prompt))
                    encs = backend.encode_batch([prompt], add_special_tokens=False)
            finally:
                if borrowed:
                    self._tok_pool.put(backend)
            if len(encs) == 1:
                ids = tuple(encs[0].ids)
                tok_bases = (0, len(ids))
            else:
                merged = []
                tok_bases_list = [0]
                for e in encs:
                    e_ids = e.ids
                    merged.extend(e_ids)
                    tok_bases_list.append(len(merged))
                ids = tuple(merged)
                tok_bases = tuple(tok_bases_list)
            offsets = _LazyChunkOffsets(tuple(encs), cuts, tok_bases, len(ids))
            return ids, offsets
        return token_encoding(self.tokenizer, prompt)

    def _render(self, messages, *, encoder=None):
        encode = self.encoder.encode_messages if encoder is None else encoder
        text, media = encode(messages, thinking_mode=self.thinking_mode,
            reasoning_effort=self.reasoning_effort, return_multi_modal_data=True)
        if media.get("images"):
            raise ValueError("S2 code-agent service is text-only")
        return text

    def normalize_messages(self, payload):
        """Validate the request and prepare checkpoint-owned chat/tool inputs."""
        effort = payload.get("reasoning_effort")
        normalized_effort = {"low": 50, "high": 75, "max": 100}.get(effort, effort)
        if effort is not None and normalized_effort != self.reasoning_effort:
            raise ValueError("request reasoning effort differs from frozen service configuration")
        if payload.get("response_format") not in (None, {"type": "text"}):
            raise ValueError("structured response formatting is not silently ignored")
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("nonempty messages required")
        messages = [
            dict(m, content=[dict(b) if isinstance(b, dict) else b for b in m["content"]])
            if isinstance(m, dict) and isinstance(m.get("content"), list)
            else (dict(m) if isinstance(m, dict) else m)
            for m in raw_messages
        ]
        if not isinstance(messages, list) or not messages:
            raise ValueError("nonempty messages required")
        for message in messages:
            if message.get("role") not in ("system", "user", "assistant", "tool"):
                raise ValueError("unsupported message role")
            content = message.get("content")
            if content is not None and not isinstance(content, (str, list)):
                raise ValueError("unsupported message content")
            if isinstance(content, list):
                if any(not isinstance(b, dict) or b.get("type") != "text"
                       or not isinstance(b.get("text"), str) for b in content):
                    raise ValueError("only text content blocks supported")
                if message["role"] in ("system", "assistant"):
                    message["content"] = "\n\n".join(b["text"] for b in content)
        tools = payload.get("tools") or []
        if any(t.get("type") != "function" or not isinstance(t.get("function"), dict) for t in tools):
            raise ValueError("only function tools supported")
        if tools:
            if messages[0]["role"] != "system":
                messages.insert(0, dict(role="system", content=""))
            messages[0]["tools"] = copy.deepcopy(tools)
        if payload.get("tool_choice") not in (None, "auto"):
            raise ValueError("tool_choice forcing is not supported by checkpoint codec")
        if payload.get("stop") not in (None, [], ""):
            raise ValueError("custom stop strings are not silently ignored")
        return messages, tools

    def render(self, payload):
        messages, tools = self.normalize_messages(payload)
        prompt = self._render(messages)
        ids, offsets = self._encode_prompt_fast(prompt)
        if not ids or ids[0] != 0:
            raise ValueError("checkpoint prompt must have exactly its own BOS")

        # Source-to-render mapping is proven by a second marker pass. No search
        # for a guessed occurrence of the body; duplicate bodies stay distinct.
        marked = [
            dict(m, content=[dict(b) for b in m["content"]]) if isinstance(m.get("content"), list) else dict(m)
            for m in messages
        ]
        sources = []
        nonce = hashlib.sha256(prompt.encode()).hexdigest()
        for mi, message in enumerate(marked):
            if message["role"] in ("system", "user", "tool") and isinstance(message.get("content"), str):
                origin = dict(message_index=mi, role=message["role"],
                    source_kind={"system":"system_body", "user":"user_body", "tool":"tool_result"}[message["role"]])
                if message["role"] == "tool":
                    origin["tool_call_id"] = message.get("tool_call_id")
                sources.append((message, "content", origin))
            elif message["role"] in ("user", "tool") and isinstance(message.get("content"), list):
                for bi, block in enumerate(message["content"]):
                    origin = dict(message_index=mi, content_block_index=bi, role=message["role"],
                        source_kind=message["role"]+"_text_block")
                    if message["role"] == "tool":
                        origin["tool_call_id"] = message.get("tool_call_id")
                    sources.append((block, "text", origin))
        markers = {}
        def mark(body, origin):
            ordinal = len(markers)
            start, end = f"S2START{nonce}X{ordinal}Z", f"S2END{nonce}X{ordinal}Z"
            if start in prompt or end in prompt:
                raise ValueError("source marker collision")
            markers[start] = (end, origin, body)
            return start + body + end
        for obj, key, origin in sources:
            obj[key] = mark(obj[key], origin)
        # The provider appends a generated tool instruction/schema block outside
        # system content. Map that explicit renderer return value in a private
        # CPU-only function namespace; never patch the original encoder module.
        namespace = dict(vars(self.encoder))
        for name, fn in vars(self.encoder).items():
            if isinstance(fn, FunctionType) and fn.__module__ == self.encoder.__name__:
                copied = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
                copied.__kwdefaults__ = fn.__kwdefaults__
                namespace[name] = copied
        original_tools = self.encoder.render_tools
        def mapped_tools(values):
            body = original_tools(values)
            schema_sha = hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False,
                separators=(",", ":")).encode()).hexdigest()
            return mark(body, dict(role="system", source_kind="checkpoint_tool_template",
                tool_schema_sha256=schema_sha, tool_function_count=len(values)))
        namespace["render_tools"] = mapped_tools
        mapped = self._render(marked, encoder=namespace["encode_messages"])
        pieces, spans, cursor, output_chars = [], [], 0, 0
        while markers:
            found = [(mapped.find(start, cursor), start) for start in markers]
            if any(pos < 0 for pos, _ in found):
                raise ValueError("encoder dropped a source marker")
            pos, start = min(found)
            end, origin, expected_body = markers.pop(start)
            end_pos = mapped.find(end, pos + len(start))
            if end_pos < 0:
                raise ValueError("encoder dropped a source end marker")
            prefix, body = mapped[cursor:pos], mapped[pos+len(start):end_pos]
            if body != expected_body:
                raise ValueError("encoder transformed a cacheable source body")
            pieces += [prefix, body]
            begin = output_chars + len(prefix)
            spans.append((begin, begin+len(body), origin))
            output_chars = begin + len(body)
            cursor = end_pos + len(end)
        pieces.append(mapped[cursor:])
        if "".join(pieces) != prompt:
            raise ValueError("marked source reconstruction differs from actual prompt")
        documents = []
        full_ids_digest = token_digest(ids)
        use_lazy = isinstance(offsets, _LazyChunkOffsets)
        offset_starts = None if use_lazy else [a for a, _ in offsets]
        n_offsets = len(offsets)
        for start, end, origin in spans:
            # Boundary-crossing BPE tokens stay mandatory online, never added to
            # independent content cache. The actual request IDs are unchanged.
            if use_lazy:
                lo, hi = offsets.span_to_token_range(start, end)
            else:
                idx0 = bisect_left(offset_starts, start)
                lo = -1
                hi = -1
                i = idx0
                while i < n_offsets:
                    a, b = offsets[i]
                    if a >= end:
                        break
                    if start <= a < b <= end:
                        if lo < 0:
                            lo = i
                        elif i != hi:
                            raise ValueError("noncontiguous token span")
                        hi = i + 1
                    i += 1
            if lo < 0:
                continue
            key = full_ids_digest if (lo == 0 and hi == len(ids)) else token_digest(ids[lo:hi])
            documents.append(dict(input_start=lo, input_end=hi, tokens=hi-lo,
                token_ids_sha256=key, document_id=key, offline_position=0,
                online_position=lo, origin=dict(**origin, character_start=start,
                    character_end=end, source_mapping="marker_roundtrip_plus_full_prompt_token_offsets")))
        return dict(prompt=prompt, input_ids=ids, documents=documents, messages=messages,
            tools=tools, encoder_sha256=ENCODER_SHA256, input_ids_sha256=full_ids_digest,
            cache_span_policy="natural_system_user_tool_bodies_and_checkpoint_rendered_tool_template_v1",
            original_encoder_unmodified=True, actual_input_ids_unchanged=True)

    def completion_stream(self, request_id):
        return CompletionStream(self, request_id)


def safe_prefix(text, delimiters):
    """Hold incomplete special-token spelling and unfinished UTF-8 decoding."""
    text = text.rstrip("\ufffd")
    hold = 0
    for delimiter in delimiters:
        for size in range(1, min(len(delimiter), len(text))+1):
            if text.endswith(delimiter[:size]):
                hold = max(hold, size)
    return text[:-hold] if hold else text


class CompletionStream:
    def __init__(self, codec, request_id):
        self.codec, self.request_id = codec, request_id
        self.ids, self.emitted = [], {"reasoning_content": "", "content": ""}
        self.closed = False

    def feed(self, token_id, *, finished=False, finish_reason=""):
        if self.closed:
            raise ValueError("completion already closed")
        self.ids.append(token_id)
        text = decode_ids(self.codec.tokenizer, self.ids)
        encoder = self.codec.encoder
        call_start = "\n\n<｜DSML｜ calls"
        fields = {"reasoning_content": "", "content": ""}
        content = text
        if self.codec.thinking_mode == "thinking":
            if "</think>" in text:
                fields["reasoning_content"], content = text.split("</think>", 1)
            else:
                fields["reasoning_content"] = safe_prefix(text, ["</think>"])
                content = ""
        stops = [position for marker in (call_start, encoder.eos_token)
                 if (position := content.find(marker)) >= 0]
        fields["content"] = content[:min(stops)] if stops else safe_prefix(content, [call_start, encoder.eos_token])
        parsed = None
        if finished and finish_reason == "stop":
            # The checkpoint parser, not our incremental filter, owns final
            # DSML/JSON validation and complete assistant-message semantics.
            parsed = encoder.parse_message_from_completion_text(text, self.codec.thinking_mode)
            fields = {key: parsed.get(key, "") for key in self.emitted}
        elif finished and finish_reason != "length":
            raise ValueError("unsuccessful native completion")
        deltas = []
        for key, value in fields.items():
            if not value.startswith(self.emitted[key]):
                raise ValueError("decoder changed already streamed text")
            delta = value[len(self.emitted[key]):]
            if delta:
                deltas.append({key: delta})
            self.emitted[key] = value
        if parsed:
            calls = parsed.get("tool_calls", [])
            for index, call in enumerate(calls):
                call = copy.deepcopy(call)
                call.update(index=index, id=f"call_{self.request_id}_{index}")
                # Invalid JSON must fail before the agent can execute the call.
                json.loads(call["function"]["arguments"])
                deltas.append(dict(tool_calls=[call]))
            finish_reason = "tool_calls" if calls else finish_reason
        if finished:
            self.closed = True
            deltas.append(dict(finish_reason=finish_reason))
        return deltas
