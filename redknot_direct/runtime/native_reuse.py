"""Bind the installed native SWA normalization and RoPE operators."""
import math
from .contract import require

DIM = 512


class NativeReuseOps:
    """Bind the installed native SWA normalization and RoPE operators."""

    @classmethod
    def from_deepinfer(cls):
        import torch
        from deepinfer import PLATFORM
        from deepinfer.model_executor.layers.linear import ReplicatedLinear
        from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
            CastArgs,
            NormArgs,
            RopeArgs,
            fused_norm_rope_hadamard_cast_store_kvcache,
        )
        from deepinfer.model_executor.parallel_utils.parallel_state import PG

        require(
            PLATFORM.compute_capability in ((9, 0), (10, 3)) and PG.context_parallel_group().size() == 1,
            "native cache operators require SM90 or SM103 with CP1",
        )
        obj = cls()
        obj.torch, obj.Linear, obj.PG = torch, ReplicatedLinear, PG
        obj.NormArgs, obj.RopeArgs, obj.CastArgs = NormArgs, RopeArgs, CastArgs
        obj.transform = fused_norm_rope_hadamard_cast_store_kvcache
        obj.devices = set()
        return obj

    def validate_tensor(self, value, rows=None):
        t = self.torch
        require(
            isinstance(value, t.Tensor)
            and value.is_cuda
            and value.dtype == t.bfloat16
            and value.ndim == 2
            and value.shape[1] == DIM
            and (rows is None or value.shape[0] == rows),
            "native canonical KV tensor shape/dtype/device mismatch",
        )
        t._assert_async(t.isfinite(value).all(), "nonfinite native canonical KV")
        self.devices.add(value.device)

    def normalize(self, module, raw):
        self.validate_tensor(raw)
        epsilon = module.kv_swa_norm.variance_epsilon
        require(
            type(epsilon) in (int, float)
            and math.isfinite(epsilon)
            and epsilon > 0
            and getattr(module.kv_swa_norm, "out_scale", 1.0) == 1.0,
            "finite positive native norm epsilon and unit output scale required",
        )
        # weight=None is a legal native unweighted RMSNorm, not a missing KV.
        result = self.transform(
            raw,
            norm_args=self.NormArgs(module.kv_swa_norm.weight, epsilon),
            rope_args=None,
            cast_args=None,
            out_args=None,
        )
        self.validate_tensor(result, raw.shape[0])
        return result

    def postprocess(self, module, canonical, metadata):
        self.validate_tensor(canonical, metadata.total_q)
        result = self.transform(
            canonical,
            norm_args=None,
            rope_args=self.RopeArgs(
                metadata.positions,
                module.rotary_emb.cos_sin_cache,
                64,
                module.rotary_emb.is_neox_style,
                offset=448,
            ),
            cast_args=self.CastArgs(
                "e4m3",
                module.swa_cache_num_per_channels,
                round_sf=True,
                sf_format="ue8m0",
                cast_back=True,
            ),
            out_args=None,
        )
        self.validate_tensor(result, metadata.total_q)
        return result.reshape(result.shape[0], 1, DIM), None
