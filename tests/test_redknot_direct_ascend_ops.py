"""Ascend 950DT hardware integration tests (Gate G1: single-NPU ops, ABI, and DeepInfer interfaces).

Auto-skipped on machines without an Ascend 950DT NPU and DeepInfer runtime.
"""
import dataclasses
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


def _has_ascend_npu():
    if not os.path.exists("/dev/davinci_manager"):
        return False
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("deepinfer") is None:
        return False
    try:
        os.environ.setdefault("DEEPINFER_ACCELERATOR", "ascend")
        import deepinfer  # noqa: F401
        import torch

        return bool(getattr(deepinfer.PLATFORM, "is_npu", False) and hasattr(torch, "npu") and torch.npu.is_available())
    except Exception:
        return False


@unittest.skipUnless(_has_ascend_npu(), "Requires Ascend 950DT NPU with DeepInfer runtime")
class Ascend950OpsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("DEEPINFER_ACCELERATOR", "ascend")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0")
        import deepinfer  # noqa: F401
        import torch

        cls.torch = torch
        cls.dev = torch.device("npu:0")

    def test_profile_and_deepinfer_interfaces(self):
        import numpy as np
        from deepinfer import PLATFORM
        from deepinfer.model_executor.models.v4_modules import attn as v4_attn
        from deepinfer.model_executor.models.v4_modules import compress as v4_compress
        from deepinfer.worker import model_runner as mr
        from redknot_direct.bench_repro import _locate_examples_dir
        from redknot_direct.device_backend import is_npu
        from redknot_direct.hardware_profile import HardwareProfile, resolve_execution_config

        self.assertTrue(PLATFORM.is_npu and is_npu(self.torch))
        profile = HardwareProfile.detect(expert_parallel_size=8)
        self.assertEqual(profile.backend, "ascend")
        self.assertEqual(profile.front_chunk_tokens, 8192)
        self.assertTrue(profile.offload_l2_residuals)
        self.assertEqual(profile.bank_residency, "host")
        self.assertEqual(profile.default_stage_capacity, 20480)
        self.assertAlmostEqual(profile.default_memory_fraction, 0.90)

        cfg = resolve_execution_config(profile=profile, length=131072)
        self.assertEqual(
            (cfg.front_chunk_tokens, cfg.stage_capacity, cfg.memory_fraction, cfg.bank_residency),
            (8192, 20480, 0.90, "host"),
        )

        examples_dir = _locate_examples_dir()
        if examples_dir.is_dir() and str(examples_dir) not in sys.path:
            sys.path.insert(0, str(examples_dir))
        import _config as ex_cfg

        self.assertTrue(callable(ex_cfg.create_llm))
        self.assertTrue(callable(ex_cfg.setup_cuda_visible_devices))

        attn_cls = next(
            obj for _, obj in inspect.getmembers(v4_attn, inspect.isclass) if hasattr(obj, "_prepare_swa_kv")
        )
        for method in (
            "_project_q_and_swa",
            "_project_q_b",
            "_project_current_hidden_inputs",
            "_prepare_swa_kv",
            "_prefill_attention",
            "_wv_and_o_proj",
        ):
            self.assertTrue(hasattr(attn_cls, method), f"Missing {method} on {attn_cls.__name__}")
        comp_cls = next(
            obj for _, obj in inspect.getmembers(v4_compress, inspect.isclass) if hasattr(obj, "forward_pre_norm")
        )
        self.assertTrue(callable(comp_cls.forward_pre_norm))

        arr = np.arange(16, dtype=np.int32)
        seq_capture = mr.SequenceMetadata(
            request_id="g1-bank",
            seq_id=1,
            is_prompt=True,
            seq_data=mr.SequenceData(arr),
            compressed_seq_data=mr.SequenceData(arr),
            multi_modal_data=None,
            sampling_params=mr.SamplingParams(temperature=0.0, max_tokens=1),
            block_table=[1],
            seqlen_q=16,
            seqlen_k=16,
            last_output_token=0,
            last_accepted_token=[],
            last_next_n_token=[],
            mtp_info_write_slot=1,
            state_id=1,
        )
        self.assertEqual(seq_capture.seqlen_q, 16)

    def test_pack_unpack_int4_npu_vs_cpu_exact(self):
        torch = self.torch
        from redknot_direct.bank_store import pack_int4, unpack_int4

        torch.manual_seed(0)
        x_cpu = torch.randn((128, 512), dtype=torch.bfloat16)
        x_npu = x_cpu.to(self.dev)
        p_npu, s_npu = pack_int4(x_npu)
        p_cpu, s_cpu = pack_int4(x_cpu)
        self.assertTrue(torch.equal(p_npu.cpu(), p_cpu))

        idx_cpu = torch.tensor([0, 17, 63, 127], dtype=torch.long)
        rec_npu = unpack_int4(p_npu, s_npu, idx_cpu.to(self.dev))
        rec_cpu = unpack_int4(p_cpu, s_cpu, idx_cpu)
        self.assertEqual(rec_npu.dtype, torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(rec_npu.float(), x_npu[idx_cpu.to(self.dev)].float(), dim=-1).min().item()
        self.assertGreater(cos, 0.96)
        self.assertGreater(float((rec_npu < 0).float().mean().item()), 0.3)
        self.assertLessEqual((rec_npu.cpu().float() - rec_cpu.float()).abs().max().item(), 1e-3)

    def test_fused_transform_four_patterns_and_store_kv_cache(self):
        torch = self.torch
        from deepinfer.model_executor.layers.tilelang_ops import cache_common as cc
        from deepinfer.model_executor.layers.tilelang_ops import fused_transform as ft
        from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
        from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
        from redknot_direct.device_backend import norm_weight_or_ones, resolve_fused_transform

        fn = resolve_fused_transform(ft)
        ref = ft.fused_norm_rope_cast_store_kvcache_ref
        kv_out_fields = {f.name for f in dataclasses.fields(ft.KVCacheOutArgs)}

        n_tok = 64
        torch.manual_seed(1)
        raw = torch.randn((n_tok, 512), dtype=torch.bfloat16, device=self.dev)
        w = torch.ones(512, dtype=torch.bfloat16, device=self.dev)
        pos = torch.arange(n_tok, dtype=torch.int32, device=self.dev)
        angles = torch.linspace(0, 1, 256 * 32, dtype=torch.float32, device=self.dev).reshape(256, 32)
        cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

        # 1. normalize_swa (unit, random, and unweighted norm_weight_or_ones)
        out_norm = fn(raw, norm_args=ft.NormArgs(w, 1e-6))
        ref_norm = ref(raw, norm_args=ft.NormArgs(w, 1e-6))
        self.assertLess((out_norm.float() - ref_norm.float()).abs().max().item(), 1e-2)

        w_rand = (1.0 + 0.25 * torch.randn(512, dtype=torch.bfloat16, device=self.dev)).contiguous()
        out_norm_rand = fn(raw, norm_args=ft.NormArgs(w_rand, 1e-6))
        ref_norm_rand = ref(raw, norm_args=ft.NormArgs(w_rand, 1e-6))
        self.assertLess((out_norm_rand.float() - ref_norm_rand.float()).abs().max().item(), 1e-2)

        w_unit = norm_weight_or_ones(None, 512, raw.dtype, raw.device, torch_module=torch)
        out_norm_none = fn(raw, norm_args=ft.NormArgs(w_unit, 1e-6))
        self.assertLess((out_norm_none.float() - ref_norm.float()).abs().max().item(), 1e-2)

        # 2. prepare_swa (RoPE + e4m3 cast_back)
        out_swa = fn(
            out_norm,
            norm_args=None,
            rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=448),
            cast_args=ft.CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0", cast_back=True),
            out_args=None,
        )
        ref_swa = ref(
            out_norm,
            norm_args=None,
            rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=448),
            cast_args=ft.CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0", cast_back=True),
            out_args=None,
        )
        swa_cos = torch.nn.functional.cosine_similarity(out_swa.float(), ref_swa.float(), dim=-1).min().item()
        self.assertGreater(swa_cos, 0.995)

        # 3. store_main_and_index (V41_FP4_FORMAT) + load_paged_kv_cache
        kv_cache = cc.alloc_kv_cache(cc.V41_FP4_FORMAT, 4, 64, device=self.dev)
        slots = torch.arange(n_tok, dtype=torch.int32, device=self.dev)
        out_norm_side = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=self.dev)
        out_kwargs = dict(out=out_norm_side, out_stage="norm")
        if "layout" in kv_out_fields:
            out_kwargs["layout"] = cc.V41_FP4_FORMAT
        fn(
            raw.unsqueeze(1),
            norm_args=ft.NormArgs(w, 1e-6),
            rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=448),
            cast_args=ft.CastArgs.from_cache_format(cc.V41_FP4_FORMAT),
            out_args=ft.KVCacheOutArgs(kv_cache, slots, **out_kwargs),
        )
        self.assertLess((out_norm_side[:, 0].float() - ref_norm.float()).abs().max().item(), 1e-2)
        load_segs = torch.tensor([[0, 0, n_tok, 0]], dtype=torch.int32, device=self.dev)
        loaded = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=self.dev)
        load_paged_kv_cache(kv_cache, load_segs, n_tok, out=loaded)
        self.assertTrue(bool(torch.isfinite(loaded).all().item()))

        # 4. index_keys (FP4_INDEX_KV_FORMAT -> int16 2D sf)
        ik = torch.randn((n_tok, 128), dtype=torch.bfloat16, device=self.dev)
        w_ik = (1.0 + 0.25 * torch.randn(128, dtype=torch.bfloat16, device=self.dev)).contiguous()
        ik_packed, ik_sf = fn(
            ik,
            norm_args=ft.NormArgs(w_ik, 1e-6),
            rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=64),
            cast_args=ft.CastArgs.from_cache_format(cc.FP4_INDEX_KV_FORMAT),
        )
        self.assertEqual(ik_sf.dtype, torch.int16)
        self.assertEqual(ik_sf.shape[0], n_tok)

        # 5. store_kv_cache for SWA ring + readback
        swa_cache = cc.alloc_kv_cache(cc.V41_FORMAT, 2, 64, device=self.dev)
        store_kv_cache(out_swa.unsqueeze(1), swa_cache, slots)
        swa_readback = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=self.dev)
        load_paged_kv_cache(swa_cache, load_segs, n_tok, out=swa_readback)
        self.assertLess((swa_readback[:, 0].float() - out_swa.float()).abs().max().item(), 1e-2)

    def test_fp8_int16_sf_gather_and_non_zero_offset_view(self):
        torch = self.torch
        from redknot_direct.device_backend import fp8_sf_dtype
        from redknot_direct.runtime.s1_runtime import _index_select_rows, gather_packed_token_rows

        self.assertEqual(fp8_sf_dtype(torch), torch.int16)
        data_fp8 = torch.zeros((32, 512), dtype=torch.float8_e4m3fn, device=self.dev)
        sf_src = torch.arange(32 * 8, dtype=torch.int32, device=self.dev).to(torch.int16).reshape(8, 32).transpose(0, 1)
        ids = torch.tensor([1, 5, 13, 21, 30], dtype=torch.int64, device=self.dev)
        _, g_sf0 = gather_packed_token_rows((data_fp8, sf_src), ids, torch_module=torch, align_bytes=0)
        _, g_sf16 = gather_packed_token_rows((data_fp8, sf_src), ids, torch_module=torch, align_bytes=16)
        self.assertEqual(g_sf0.stride(), (1, 5))
        self.assertEqual(g_sf16.stride(), (1, 8))
        self.assertTrue(torch.equal(g_sf0, sf_src.index_select(0, ids)))
        self.assertTrue(torch.equal(g_sf16, sf_src.index_select(0, ids)))

        # Non-zero storage_offset view into shared arena must succeed via _index_select_rows on NPU.
        arena = torch.arange(64, dtype=torch.int32, device=self.dev)
        view = arena[8:40]
        self.assertGreater(view.storage_offset(), 0)
        sel = _index_select_rows(view, torch.tensor([0, 3, 15], dtype=torch.int64, device=self.dev), torch)
        self.assertEqual(sel.cpu().tolist(), [8, 11, 23])

    def test_host_pool_npu_meter_and_streaming_write_global(self):
        torch = self.torch
        from redknot_direct.bank_store import BoundBank
        from redknot_direct.direct_prefill import HostTransferPool
        from redknot_direct.selector import Document
        from redknot_direct.telemetry import Meter

        src_t = torch.randn((64, 512), dtype=torch.bfloat16, device=self.dev)
        sel = torch.tensor([0, 3, 19, 63], dtype=torch.long)

        pool_pin = HostTransferPool(allow_pinned=True)
        b1, dst1 = pool_pin.borrow(src_t)
        dst1.copy_(src_t, non_blocking=b1.is_pinned())
        torch.npu.synchronize()
        out_pin = pool_pin.gather(dst1, 0, sel, self.dev)
        pool_pin.give_back(b1, None)
        pool_pin.clear()

        pool_pg = HostTransferPool(allow_pinned=False)
        b2, dst2 = pool_pg.borrow(src_t)
        dst2.copy_(src_t, non_blocking=False)
        out_pg = pool_pg.gather(dst2, 0, sel, self.dev)
        pool_pg.give_back(b2, None)
        pool_pg.clear()
        self.assertTrue(torch.equal(out_pin, src_t[sel.to(self.dev)]))
        self.assertTrue(torch.equal(out_pg, out_pin))

        meter = Meter()
        meter.start()
        _ = torch.empty((1024, 1024), dtype=torch.bfloat16, device=self.dev)
        hw = meter.finish()
        meter.close()
        self.assertEqual(hw["backend"], "ascend")
        self.assertGreater(hw["device_used_peak_sampled_bytes"], 0)

        length = 65
        docs = [Document("d0", 4, 52)]
        host_global = torch.randn((48, 1024), dtype=torch.bfloat16)
        positions = torch.tensor(list(range(0, 4)) + [10, 31] + list(range(52, 65)), dtype=torch.long, device=self.dev)
        online_raw = torch.randn((len(positions), 1024), dtype=torch.float32, device=self.dev)
        seen_chunks, carry_seen = [], []

        class FakeOps:
            def compress_canonical(self, mod, chunk_raw):
                seen_chunks.append(chunk_raw.clone())
                return chunk_raw

            def store_main_and_index(self, mod, canonical, cache, view):
                pass

            def update_compressor_carry(self, mod, raw_tail, cache, meta, end):
                carry_seen.append((raw_tail.clone(), end))

        fake_layer = SimpleNamespace(self_attn=SimpleNamespace(kv_compress_ratio=2, ratio_key="2"))
        fake_cache = SimpleNamespace(ca_state=torch.zeros((1, 2, 2, 512), dtype=torch.float32, device=self.dev))
        fake_meta = SimpleNamespace(
            positions_c={"2": torch.arange(32, dtype=torch.int32, device=self.dev)},
            slot_mapping_store_ca={"2": torch.arange(32, dtype=torch.int32, device=self.dev)},
        )
        bank = BoundBank(
            {8: fake_layer},
            docs,
            length,
            {"d0": {"global_raw.8": host_global}},
            ops=FakeOps(),
            write_chunk_compressed=8,
        )
        bank.write_global(8, positions, online_raw, fake_cache, fake_meta)
        dense = bank.global_raw(8, self.dev)
        dense.index_copy_(0, positions, online_raw)
        streamed = torch.cat(seen_chunks, dim=0)
        self.assertEqual(tuple(streamed.shape), (64, 1024))
        self.assertTrue(torch.equal(streamed, dense[:64]))
        self.assertEqual(carry_seen[0][1], 65)
        self.assertTrue(torch.equal(carry_seen[0][0], dense[63:65]))


if __name__ == "__main__":
    unittest.main()
