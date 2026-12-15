"""Unified keep-pct parsing and causal suffix selection on the two-token C2 grid."""
from dataclasses import dataclass
from decimal import Decimal
import math

DEFAULT_KEEP_PCT = "9+3"
DEFAULT_BENCH_KEEP_PCTS = ("9+3", "12+4+4")
FULL_LABEL = "full"
STAGE_LAYERS = (2, 14, 20)
HEAD128_THRESHOLD = 98304
SPAN_THRESHOLD = 98304
DEFAULT_SPAN_WINDOW = (8, 24)


def _fmt_pct(value):
    rounded = round(float(value), 6)
    if rounded <= 0.0:
        raise ValueError(f"Stage percentage {value!r} is too small (must be >= 0.000001).")
    if rounded.is_integer():
        return str(int(rounded))
    return format(Decimal(f"{rounded:.6f}").normalize(), "f")


@dataclass(frozen=True)
class KeepPctSpec:
    """Normalized incremental stage keep percentages for L2 -> L14 -> L20 selection."""

    stages: tuple
    cumulative_fractions: tuple
    normalized: str

    @property
    def num_stages(self):
        return len(self.stages)

    @property
    def total_pct(self):
        return round(sum(self.stages), 6)

    @property
    def anchor_layers(self):
        return STAGE_LAYERS[: self.num_stages]


def parse_keep_pct(spec):
    """Parse `Stage1[+Stage2[+Stage3]]` incremental keep percentages.

    Examples:
      - ``"9+3"`` -> two-stage L2 (9%) + L14 (+3% = 12% total)
      - ``"12+4+4"`` -> three-stage L2 (12%) + L14 (+4% = 16%) + L20 (+4% = 20%)
      - ``"20"`` or ``"20+0"`` -> single-stage L2 (20%)
    """
    if isinstance(spec, KeepPctSpec):
        return spec
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(
            f"Invalid --keep-pct {spec!r}; expected 'Stage1[+Stage2[+Stage3]]' "
            "(e.g. '9+3', '12+4+4', '20')."
        )
    parts = [part.strip() for part in spec.strip().split("+")]
    if not 1 <= len(parts) <= len(STAGE_LAYERS) or not all(parts):
        raise ValueError(
            f"Invalid --keep-pct {spec!r}; expected 1 to {len(STAGE_LAYERS)} '+'-separated "
            "percentages (e.g. '9+3', '12+4+4', '20')."
        )
    values = []
    for part in parts:
        try:
            num = float(part)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --keep-pct {spec!r}; percentages must be numbers "
                "(e.g. '9+3', '12+4+4', '20'; use --skip-full to toggle dense full prefill)."
            ) from exc
        if not math.isfinite(num) or num < 0.0:
            raise ValueError(f"Invalid --keep-pct {spec!r}; each stage must be finite and >= 0.")
        values.append(num)
    if values[0] <= 0.0:
        raise ValueError(f"Invalid --keep-pct {spec!r}; Stage1 must be > 0.")
    while len(values) > 1 and values[-1] == 0.0:
        values.pop()
    if any(v == 0.0 for v in values):
        raise ValueError(
            f"Invalid --keep-pct {spec!r}; non-trailing zero stage is not supported "
            "(layer 14 mid-bridge cannot be skipped)."
        )
    labels = tuple(_fmt_pct(v) for v in values)
    canonical = tuple(float(label) for label in labels)
    running = 0.0
    cumulative = []
    for pct in canonical:
        running = round(running + pct, 9)
        cumulative.append(running / 100.0)
    if running > 100.0:
        raise ValueError(f"Invalid --keep-pct {spec!r}; sum of stages ({running:g}%) exceeds 100%.")
    return KeepPctSpec(stages=canonical, cumulative_fractions=tuple(cumulative), normalized="+".join(labels))


def parse_keep_pct_list(raw, *, allow_empty=False):
    """Parse a comma-separated string or iterable of keep-pct specs, rejecting duplicates."""
    if isinstance(raw, str):
        stripped = raw.strip()
        items = [part.strip() for part in stripped.split(",")] if stripped else []
    else:
        items = list(raw)
    if not items:
        if allow_empty:
            return ()
        raise ValueError("Expected at least one --keep-pct entry (e.g. '9+3' or '9+3,12+4+4').")
    specs = []
    seen = {}
    for item in items:
        parsed = parse_keep_pct(item)
        if parsed.normalized in seen:
            raise ValueError(
                f"Duplicate --keep-pct entry {item!r} (normalizes to {parsed.normalized!r}, "
                f"same as {seen[parsed.normalized]!r})."
            )
        seen[parsed.normalized] = item
        specs.append(parsed)
    return tuple(specs)


def keep_pct_tag(label):
    """Return a deterministic, filesystem-safe suffix tag for a normalized label."""
    if label == FULL_LABEL:
        return FULL_LABEL
    normalized = parse_keep_pct(label).normalized
    return normalized.replace(".", "_").replace("+", "p")


@dataclass(frozen=True)
class Document:
    key: str
    start: int
    end: int


class Selector:
    def __init__(self, documents, length, keep_pct=DEFAULT_KEEP_PCT, device=None, window=None, head=None):
        import torch

        self.spec = parse_keep_pct(keep_pct)
        self.keep_pct = self.spec.normalized
        self.fractions = self.spec.cumulative_fractions
        self.length = length
        self.docs = tuple(documents)
        if not self.docs or self.docs[-1].end >= length:
            raise ValueError("Expected at least one cacheable document followed by query tokens.")
        if window is not None:
            if len(window) != 2 or any(type(v) is not int or v < 0 for v in window):
                raise ValueError(f"Invalid smoothing window {window!r}; expected two non-negative integers.")
            self.window = (window[0], window[1])
        else:
            self.window = DEFAULT_SPAN_WINDOW if length >= SPAN_THRESHOLD else (0, 0)
        if head is not None:
            if type(head) is not int or head < 0:
                raise ValueError(f"Invalid online_head {head!r}; expected a non-negative integer.")
            width = head
        else:
            width = 128 if length >= HEAD128_THRESHOLD else 64
        self.head_width = width
        self.body = torch.zeros(length, device=device, dtype=torch.bool)
        self.head = torch.zeros_like(self.body)
        self.tail = torch.zeros_like(self.body)
        self.pairs = torch.zeros(length // 2, device=device, dtype=torch.bool)
        previous = 0
        for doc in self.docs:
            if not previous <= doc.start < doc.end <= length or doc.end - doc.start < 256:
                raise ValueError("Cacheable spans must be sorted, disjoint and at least 256 tokens.")
            self.body[doc.start : doc.end] = True
            self.head[doc.start : min(doc.end, doc.start + width)] = True
            self.tail[doc.end - 128 : doc.end] = True
            self.pairs[(doc.start + 1) // 2 : doc.end // 2] = True
            previous = doc.end
        self.body_tokens = sum(d.end - d.start for d in self.docs)
        self.tail_tokens = len(self.docs) * 128
        self.budgets = []

    def smooth(self, scores):
        import torch.nn.functional as F

        left, right = self.window
        if not left and not right:
            return scores
        result = scores.clone()
        for d in self.docs:
            a, z = (d.start + 1) // 2, d.end // 2
            values = scores[a:z].view(1, 1, -1)
            padded = F.pad(values, (right, left), value=-math.inf)
            result[a:z] = F.max_pool1d(padded, left + right + 1, stride=1).flatten()
        return result

    def first(self, scores):
        import torch
        import torch.nn.functional as F

        if scores.shape != self.pairs.shape:
            raise ValueError("L2 scores must use the full causal C2 grid.")
        smoothed = self.smooth(scores)
        candidates = torch.where(self.body & ~self.tail)[0]
        ranked = candidates[
            torch.argsort(F.pad(smoothed, (0, 1), value=-math.inf)[candidates // 2], descending=True, stable=True)
        ]
        self.budgets = []
        for i, fraction in enumerate(self.fractions):
            eligible = max(0, math.ceil(fraction * self.body_tokens) - self.tail_tokens)
            selected = self.tail.clone()
            selected[ranked[:eligible]] = True
            if i == 0:
                self.before_head = torch.where(selected | ~self.body)[0]
            selected |= self.head
            self.budgets.append(int(selected.sum().item()))
            if i == 0:
                first = torch.where(selected | ~self.body)[0]
        return first

    def promote(self, old, scores, stage):
        import torch
        import torch.nn.functional as F

        if scores.numel() == self.length:
            scores = scores[: self.length // 2 * 2].reshape(-1, 2).amax(dim=1)
        if scores.shape != self.pairs.shape:
            raise ValueError("Promotion scores must use C2 pairs or the absolute token grid.")
        mask = torch.zeros_like(self.body)
        mask[old] = True
        valid = self.pairs & ~mask[: 2 * len(self.pairs)].reshape(-1, 2).any(dim=1)
        smoothed = self.smooth(scores.masked_fill(~valid, -math.inf))
        candidates = torch.where(valid)[0]
        ranked = candidates[torch.argsort(smoothed[candidates], descending=True, stable=True)]
        count = self.budgets[stage] - self.budgets[stage - 1]
        if count <= 2 * len(ranked):
            pairs = 2 * ranked[: (count + 1) // 2]
            added = torch.stack((pairs, pairs + 1), dim=1).flatten()[:count].sort().values
        else:
            # Fallback only when extreme budgets (e.g. 50+50) exhaust complete C2 pairs on odd boundaries.
            full_pairs = 2 * ranked
            full_tokens = torch.stack((full_pairs, full_pairs + 1), dim=1).flatten()
            taken = mask.clone()
            taken[full_tokens] = True
            leftover = torch.where(self.body & ~taken)[0]
            need = count - len(full_tokens)
            if need > len(leftover):
                raise ValueError("Too few eligible tokens for this promotion budget.")
            padded_scores = F.pad(self.smooth(scores), (0, 1), value=-math.inf)
            extra = leftover[torch.argsort(padded_scores[leftover // 2], descending=True, stable=True)][:need]
            added = torch.cat((full_tokens, extra)).sort().values
        mask[added] = True
        return torch.where(mask)[0], added


def score_suffix(indexer, queries, weights, keys, meta, ends, tile=128):
    """Score candidate keys using DeepInfer's native Q/K layout across CUDA and Ascend NPU.

    Note: Ascend NPU index_attn omits `use_unaligned_ks=True`, so `local.ks` must stay
    zero-initialized (aligned) with int32 dtype.
    """
    from copy import copy
    import torch
    from deepinfer.model_executor.models.v4_modules.index_attn import _align_mqa_weights

    q = indexer._quantize_q(queries, meta)
    weights = _align_mqa_weights(weights)
    count = len(keys[0])
    local = copy(meta)
    local.ks = {indexer.ratio_key: torch.zeros_like(ends, dtype=torch.int32)}
    local.ke = {indexer.ratio_key: ends.int()}
    columns = torch.arange(count, device=ends.device)
    result = torch.full((count,), -math.inf, device=ends.device)
    for start in range(0, len(ends), tile):
        sl = slice(start, min(start + tile, len(ends)))
        logits = indexer._compute_prefill_p_sum(q, keys, weights, local, sl, None, 1, None)
        causal = columns[None, :] < ends[sl, None]
        result = torch.maximum(result, logits[:, :count].masked_fill(~causal, -math.inf).amax(0))
    return result
