"""Decode profile environment settings and CUDA graph replay accounting."""
from dataclasses import dataclass
from .contract import require


@dataclass(frozen=True)
class DecodeProfile:
    name: str

    def __post_init__(self):
        require(self.name in ("base", "dspark"), "only base and dspark profiles are registered")

    @property
    def mtp_tokens(self):
        return 0 if self.name == "base" else 5

    @property
    def keep_tokens(self):
        return 140

    @property
    def cuda_graphs(self):
        return self.name == "dspark"

    @property
    def mtp_varlen(self):
        return self.name == "dspark"

    def environment(self, args=None):
        require(
            getattr(args, "batch_invariant", 1) == 1 and getattr(args, "prefill_attempt_interval", 1) == 1,
            "direct prefill fixes batch invariance and prefill intervals to one",
        )
        return {
            "DEEPINFER_USE_NEXTN_DECODE": str(self.mtp_tokens),
            "DEEPINFER_ENABLE_MTP_VARLEN": str(int(self.mtp_varlen)),
            "DEEPINFER_MAX_BACKTRACKING_TOKENS": str(self.mtp_tokens + 1),
            "DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE": "compact",
            "DEEPINFER_YOCO_PREFILL_KEEP_TOKENS": "140",
            "DEEPINFER_ENFORCE_EAGER": str(int(not self.cuda_graphs)),
            "DEEPINFER_DFLASH_ENFORCE_EAGER": str(int(not self.cuda_graphs)),
            "DEEPINFER_ZERO_OVERHEAD_SCHEDULING": "1",
            "DEEPINFER_BATCH_INVARIANT": "1",
            "DEEPINFER_PREFILL_ATTEMPT_INTERVAL": "1",
            "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL": "1",
            "DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL": "0",
            "DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE": "0",
            "DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS": "0",
        }

    def llm_kwargs(self):
        return dict(lookahead_tokens=min(1, self.mtp_tokens), chunked_prefill=True, decode_sequence=False)


class GraphReplayMeter:
    """Count successful calls to the native CUDA graph runners without GPU reads."""

    def __init__(self, model_runner):
        self.entries = {}
        for name, attr in (("main", "cuda_graph_runner"), ("dflash", "dflash_cuda_graph_runner")):
            runner = getattr(model_runner, attr, None)
            if runner is None:
                self.entries[name] = dict(runner=None, calls=0, captured=[])
                continue
            original = runner.replay
            entry = dict(
                runner=runner,
                original=original,
                override=runner.__dict__.get("replay"),
                had_override="replay" in runner.__dict__,
                calls=0,
                captured=sorted((getattr(runner, "graphs", None) or {}).keys()),
            )

            def counted(*args, _entry=entry, **kwargs):
                result = _entry["original"](*args, **kwargs)
                _entry["calls"] += 1
                return result

            entry["hook"] = counted
            runner.replay = counted
            self.entries[name] = entry

    def snapshot(self):
        return {
            name: dict(
                runner_present=e["runner"] is not None,
                captured_graph_sizes=e["captured"],
                successful_replay_calls=e["calls"],
            )
            for name, e in self.entries.items()
        }

    def close(self):
        for entry in self.entries.values():
            runner = entry["runner"]
            if runner is None:
                continue
            require(runner.__dict__.get("replay") is entry["hook"], "graph meter ownership changed")
            if entry["had_override"]:
                runner.replay = entry["override"]
            else:
                del runner.replay
