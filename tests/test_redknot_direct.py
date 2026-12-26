"""Offline CPU unit tests for redknot_direct (no GPU/NPU or checkpoint required)."""
import ast
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import redknot_direct
from redknot_direct.__main__ import (
    build_parser as build_launcher_parser,
    build_plan as build_launcher_plan,
    default_max_model_len,
    default_stage_capacity,
)
from redknot_direct.bank_store import BankStore, chunks, converge_rank_errors, token_digest
from redknot_direct.bench_repro import (
    bind_cases,
    build_parser as build_bench_parser,
    format_summary_table,
    load_and_bind_bank,
    main as bench_main,
    parse_span_window,
    resolve_checkpoint_id,
    resolve_group_arms,
    stage_buffer_context,
    summarize,
    verified_row_digests,
)
from redknot_direct.hardware_profile import (
    HardwareProfile,
    check_stage_capacity,
    estimate_max_stage_rows,
    resolve_execution_config,
)
from redknot_direct.prepare_public_cases import (
    CASES_SCHEMA_VERSION,
    Tokenizer,
    build_parser as build_prep_parser,
    main as prep_main,
)
from redknot_direct.production_route import route_plan
from redknot_direct.quality import evaluate, first_difference, score_ruler_case
from redknot_direct.runtime.decode_profile import DecodeProfile, GraphReplayMeter
from redknot_direct.runtime.engine_bridge import NativeEnginePort
from redknot_direct.selector import (
    DEFAULT_KEEP_PCT,
    Document,
    FULL_LABEL,
    keep_pct_tag,
    parse_keep_pct,
    parse_keep_pct_list,
)
from redknot_direct.telemetry import NpuMeter

REPO_ROOT = Path(__file__).resolve().parent.parent
DIRECT_DIR = REPO_ROOT / "redknot_direct"
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _write_byte_level_bpe_tokenizer(path: Path) -> Path:
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [b for b in range(256) if b not in direct]
    byte_map = {**{b: chr(b) for b in direct}, **{b: chr(256 + i) for i, b in enumerate(extra)}}
    vocab = {byte_map[b]: b for b in range(256)}
    space_a = byte_map[ord(" ")] + byte_map[ord("A")]
    vocab[space_a] = 256
    payload = {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [[byte_map[ord(" ")], byte_map[ord("A")]]],
        },
        "added_tokens": [{"id": 257, "content": "</think>"}],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "behavior": "Isolated",
                    "invert": False,
                    "pattern": {"Regex": r" A"},
                },
                {
                    "type": "ByteLevel",
                    "use_regex": False,
                    "add_prefix_space": False,
                },
            ],
        },
    }
    tok_path = path / "tokenizer.json"
    tok_path.write_text(json.dumps(payload))
    return tok_path


class KeepPctParsingTests(unittest.TestCase):
    def test_valid_single_two_and_three_stage_specs(self):
        s1 = parse_keep_pct("20")
        self.assertEqual(s1.normalized, "20")
        self.assertEqual(s1.stages, (20.0,))
        self.assertEqual(s1.cumulative_fractions, (0.20,))
        self.assertEqual(s1.anchor_layers, (2,))

        s1_zero = parse_keep_pct("20+0")
        self.assertEqual(s1_zero, s1)
        self.assertEqual(parse_keep_pct("20 + 0 + 0"), s1)

        s2 = parse_keep_pct(DEFAULT_KEEP_PCT)
        self.assertEqual(s2.normalized, "9+3")
        self.assertEqual(s2.stages, (9.0, 3.0))
        self.assertEqual(s2.cumulative_fractions, (0.09, 0.12))
        self.assertEqual(s2.anchor_layers, (2, 14))
        self.assertEqual(parse_keep_pct("9.0+3.0+0"), s2)

        s3 = parse_keep_pct("12+4+4")
        self.assertEqual(s3.normalized, "12+4+4")
        self.assertEqual(s3.stages, (12.0, 4.0, 4.0))
        self.assertEqual(s3.cumulative_fractions, (0.12, 0.16, 0.20))
        self.assertEqual(s3.anchor_layers, (2, 14, 20))
        self.assertEqual(s3.total_pct, 20.0)

        frac = parse_keep_pct("7.5+2.25")
        self.assertEqual(frac.normalized, "7.5+2.25")
        self.assertEqual(frac.cumulative_fractions, (0.075, 0.0975))
        self.assertIs(parse_keep_pct(frac), frac)

    def test_invalid_specs_rejected(self):
        bad_values = [
            "",
            "   ",
            "0",
            "0+12",
            "9+0+3",
            "-5+12",
            "9+-3",
            "9+",
            "+3",
            "5+5+5+5",
            "60+50",
            "33.4+33.4+33.4",
            "nan",
            "inf",
            "full",
            "V2",
            "V2.3-12",
            "Deep3-Turbo",
            "1e-9",
            None,
        ]
        for raw in bad_values:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_keep_pct(raw)

    def test_list_parsing_and_duplicate_rejection(self):
        specs = parse_keep_pct_list("9+3, 12+4+4, 20+0")
        self.assertEqual([s.normalized for s in specs], ["9+3", "12+4+4", "20"])
        self.assertEqual(parse_keep_pct_list("", allow_empty=True), ())
        with self.assertRaises(ValueError):
            parse_keep_pct_list("")
        for dup in ("20,20+0", "9+3,9.0+3+0", "12+4+4, 12+4+4"):
            with self.subTest(dup=dup):
                with self.assertRaises(ValueError):
                    parse_keep_pct_list(dup)

    def test_tags_are_safe_and_distinct(self):
        self.assertEqual(keep_pct_tag(FULL_LABEL), "full")
        self.assertEqual(keep_pct_tag("20+0"), "20")
        self.assertEqual(keep_pct_tag("9+3"), "9p3")
        self.assertEqual(keep_pct_tag("12+4+4"), "12p4p4")
        self.assertEqual(keep_pct_tag("9.5+2.5"), "9_5p2_5")


class HardwareAndRoutingTests(unittest.TestCase):
    def test_hardware_profile_defaults_and_validation(self):
        h200 = HardwareProfile.for_device("H200", (9, 0), 141 * 2**30, 8)
        self.assertEqual(h200.front_chunk_tokens, 32768)
        self.assertTrue(h200.offload_l2_residuals)
        self.assertEqual(h200.bank_residency, "device")
        self.assertEqual(h200.default_stage_capacity, 65536)
        self.assertAlmostEqual(h200.default_memory_fraction, 0.60)

        b300 = HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 4)
        self.assertEqual(b300.front_chunk_tokens, 65536)
        self.assertFalse(b300.offload_l2_residuals)
        self.assertEqual(b300.bank_residency, "device")

        ascend = HardwareProfile.for_device("Ascend950DT_9582", ("ascend", 950), 92 * 2**30, 8)
        self.assertEqual(ascend.backend, "ascend")
        self.assertEqual(ascend.front_chunk_tokens, 8192)
        self.assertEqual(ascend.default_stage_capacity, 20480)
        self.assertAlmostEqual(ascend.default_memory_fraction, 0.90)
        self.assertEqual(ascend.bank_residency, "host")
        self.assertTrue(ascend.offload_l2_residuals)

        override = HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 8, chunk=16384, offload=True)
        self.assertEqual(override.front_chunk_tokens, 16384)
        self.assertTrue(override.offload_l2_residuals)

        # Reject unsupported CUDA EP/arch/chunk, unknown Ascend chips, and non-EP8 Ascend.
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("H200", (9, 0), 141 * 2**30, 2)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("A100", (8, 0), 80 * 2**30, 8)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 8, chunk=1000)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("Ascend910B4", ("ascend", 910), 64 * 2**30, 8)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("Ascend950DT", ("ascend", 950), 92 * 2**30, 4)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("Ascend950DT", ("ascend", 950), 92 * 2**30, 16)

    def test_unified_execution_config_and_stage_capacity_preflight(self):
        ascend_profile = HardwareProfile.for_device("Ascend950DT", ("ascend", 950), 92 * 2**30, 8)
        cfg_worker = resolve_execution_config(profile=ascend_profile, length=131072)
        cfg_launcher = resolve_execution_config(length=131072, env={"DEEPINFER_ACCELERATOR": "ascend"})
        self.assertEqual(cfg_worker, cfg_launcher)
        self.assertEqual(
            (cfg_worker.front_chunk_tokens, cfg_worker.stage_capacity, cfg_worker.memory_fraction, cfg_worker.bank_residency),
            (8192, 20480, 0.90, "host"),
        )

        # User explicit overrides take effect identically on both paths.
        cfg_override = resolve_execution_config(
            profile=ascend_profile,
            length=131072,
            front_chunk=4096,
            stage_capacity=24576,
            memory_fraction=0.85,
            bank_residency="device",
        )
        self.assertEqual(
            (cfg_override.front_chunk_tokens, cfg_override.stage_capacity, cfg_override.memory_fraction, cfg_override.bank_residency),
            (4096, 24576, 0.85, "device"),
        )

        # CUDA defaults stay unchanged.
        cuda_128k = resolve_execution_config(length=131072, env={})
        cuda_512k = resolve_execution_config(length=524288, env={})
        self.assertEqual((cuda_128k.stage_capacity, cuda_128k.memory_fraction, cuda_128k.bank_residency), (65536, 0.60, "device"))
        self.assertEqual((cuda_512k.stage_capacity, cuda_512k.memory_fraction, cuda_512k.bank_residency), (106496, 0.60, "device"))

        # Preflight capacity check: 128K multi-doc 9+3 fits in 20480, while 12+4+4 fails fast before bank build.
        docs_128k = [{"input_start": 32 + i * 16352, "input_end": 32 + (i + 1) * 16352} for i in range(8)]
        row_128k = {"index": 1, "input_ids": [0] * 131072, "documents": docs_128k}
        rows_9p3 = estimate_max_stage_rows(131072, docs_128k, "9+3")
        rows_12p4p4 = estimate_max_stage_rows(131072, docs_128k, "12+4+4")
        self.assertLessEqual(rows_9p3, 20480)
        self.assertGreater(rows_12p4p4, 20480)
        check_stage_capacity("g-128k", [row_128k], ["full", "9+3"], 20480)
        with self.assertRaises(ValueError) as ctx:
            check_stage_capacity("g-128k", [row_128k], ["full", "12+4+4"], 20480)
        self.assertIn("20480", str(ctx.exception))
        self.assertIn(str(rows_12p4p4), str(ctx.exception))

    def test_route_plan_splits_mixed_wave_preserving_owners(self):
        plan = {
            "checkpoint_id": "ckpt",
            "groups": [
                {
                    "name": "g0",
                    "records": ["a.json.gz", "b.json.gz", "c.json.gz", "d.json.gz"],
                    "targets": [1, 2, 3, 4],
                    "include_full": True,
                    "keep_pcts": ["9+3"],
                }
            ],
        }
        samples = [
            {"owner_file": "a.json.gz", "index": 1, "executed_tokens": 131072},
            {"owner_file": "b.json.gz", "index": 2, "executed_tokens": 500000},
            {"owner_file": "c.json.gz", "index": 3, "executed_tokens": 262144},
            {"owner_file": "d.json.gz", "index": 4, "executed_tokens": 512000},
        ]
        routed = route_plan(plan, samples, 450560)
        self.assertEqual(routed["resident"]["groups"][0]["records"], ["a.json.gz", "a.json.gz", "c.json.gz", "a.json.gz"])
        self.assertEqual(routed["resident"]["groups"][0]["targets"], [1, 3])
        self.assertEqual(routed["resident"]["groups"][0]["keep_pcts"], ["9+3"])
        self.assertEqual(
            routed["pooled_offload"]["groups"][0]["records"], ["b.json.gz", "b.json.gz", "b.json.gz", "d.json.gz"]
        )
        self.assertEqual(routed["pooled_offload"]["groups"][0]["targets"], [2, 4])

    def test_bank_chunks_and_digest(self):
        ids = list(range(600))
        parts = list(chunks(ids, 256, left_overlap=256))
        self.assertEqual([(s, e, trim) for s, e, _, trim in parts], [(0, 256, 0), (256, 512, 256), (512, 600, 256)])
        self.assertEqual(parts[1][2][parts[1][3] :], ids[256:512])
        self.assertEqual(len(token_digest(ids)), 64)
        with self.assertRaises(ValueError):
            list(chunks(ids, 128, left_overlap=0))
        with self.assertRaises(ValueError):
            list(chunks(ids, 256, left_overlap=128))

    def test_bind_cases_source_isolation_and_legacy_compatibility(self):
        ids = list(range(1200))
        with tempfile.TemporaryDirectory() as tmp:
            store = BankStore(tmp, "ckpt-v41", "int4")

            # 1. Same-source contiguous: borrows left_overlap=256 cleanly.
            same_contig = [
                {
                    "index": 1,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 0, "input_end": 300, "source_id": "srcA", "source_offset": 0},
                        {
                            "input_start": 300,
                            "input_end": 600,
                            "source_id": "srcA",
                            "source_offset": 300,
                            "document_id": token_digest(ids[300:600]),
                        },
                    ],
                }
            ]
            layout, unique = bind_cases(same_contig, store, left_overlap=256)
            self.assertEqual(len(layout[0]), 2)
            second_tokens, second_trim = unique[layout[0][1].key]
            self.assertEqual(second_trim, 256)
            self.assertEqual(second_tokens[second_trim:], ids[300:600])

            # 2. Same-source non-contiguous (gap in source_offset): must NOT borrow.
            same_gap = [
                {
                    "index": 2,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 0, "input_end": 300, "source_id": "srcA", "source_offset": 0},
                        {"input_start": 300, "input_end": 600, "source_id": "srcA", "source_offset": 400},
                    ],
                }
            ]
            layout_gap, unique_gap = bind_cases(same_gap, store, left_overlap=256)
            self.assertEqual(unique_gap[layout_gap[0][1].key][1], 0)

            # 3. Cross-source adjacent: must NEVER borrow across distinct sources.
            cross_adj = [
                {
                    "index": 3,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 0, "input_end": 300, "source_id": "srcA", "source_offset": 0},
                        {"input_start": 300, "input_end": 600, "source_id": "srcB", "source_offset": 0},
                    ],
                }
            ]
            layout_cross, unique_cross = bind_cases(cross_adj, store, left_overlap=256)
            self.assertEqual(unique_cross[layout_cross[0][1].key][1], 0)

            # 4. Legacy manifest (no source_id/source_offset): accepted without overlap, explicit migration error with overlap.
            legacy = [
                {
                    "index": 4,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 0, "input_end": 300},
                        {"input_start": 300, "input_end": 600},
                    ],
                }
            ]
            layout_leg0, unique_leg0 = bind_cases(legacy, store, left_overlap=None, cases_path=Path("/data/old/cases.json"))
            self.assertEqual(unique_leg0[layout_leg0[0][1].key][1], 0)
            layout_leg_zero, _ = bind_cases(legacy, store, left_overlap=0, cases_path=Path("/data/old/cases.json"))
            self.assertEqual(len(layout_leg_zero[0]), 2)

            with self.assertRaises(ValueError) as ctx_ov:
                bind_cases(legacy, store, left_overlap=256, cases_path=Path("/data/old/cases.json"))
            self.assertIn("/data/old/cases.json", str(ctx_ov.exception))
            self.assertIn("source_id", str(ctx_ov.exception))
            self.assertIn("case 4", str(ctx_ov.exception))

            legacy_trim = [
                {
                    "index": 5,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 0, "input_end": 300},
                        {"input_start": 300, "input_end": 600, "left_trim": 128},
                    ],
                }
            ]
            with self.assertRaises(ValueError) as ctx_tr:
                bind_cases(legacy_trim, store, cases_path=Path("/data/old/cases.json"))
            self.assertIn("/data/old/cases.json", str(ctx_tr.exception))
            self.assertIn("source_id", str(ctx_tr.exception))

            # Prompt digest mismatch rejected.
            bad = [dict(same_contig[0], input_ids_sha256="0" * 64)]
            with self.assertRaises(ValueError):
                bind_cases(bad, store)


class BenchAndQualityHelperTests(unittest.TestCase):
    def test_cli_surface_contract(self):
        launcher_opts = set(build_launcher_parser()._option_string_actions)
        bench_opts = set(build_bench_parser()._option_string_actions)
        prep_opts = set(build_prep_parser()._option_string_actions)

        # Public launcher keeps exact upstream flag surface (zero experimental/debug flags).
        expected_launcher = {
            "-h",
            "--help",
            "--model-path",
            "--model",
            "--keep-pct",
            "--skip-full",
            "--ep-size",
            "--length",
            "--per-task",
            "--seed",
            "--haystack",
            "--essay-archive",
            "--files",
            "--question",
            "--cases",
            "--output-dir",
            "--bank",
            "--span-window",
            "--online-head",
            "--left-overlap",
            "--swa-precision",
            "--front-chunk",
            "--stage-capacity",
            "--offload",
            "--no-offload",
            "--memory-fraction",
            "--max-model-len",
            "--complete-consumer",
            "--no-complete-consumer",
            "--release-layer-temporaries",
            "--no-release-layer-temporaries",
            "--release-after-final-selection",
            "--no-release-after-final-selection",
            "--bank-per-group",
            "--group",
            "--evaluator-cache",
            "--dry-run",
        }
        self.assertEqual(launcher_opts, expected_launcher)

        for removed in (
            "--method",
            "--methods",
            "--stage-layers",
            "--decode-profile",
            "--nextn",
            "--batch-invariant",
            "--logprobs",
            "--debug-device-assert",
        ):
            self.assertNotIn(removed, launcher_opts)
            self.assertNotIn(removed, bench_opts)
            self.assertNotIn(removed, prep_opts)

        # Benchmark-only flags live exclusively on bench_repro.
        for bench_only in ("--bank-residency", "--warmup", "--repeats", "--fixed"):
            self.assertIn(bench_only, bench_opts)
            self.assertNotIn(bench_only, launcher_opts)
            self.assertNotIn(bench_only, prep_opts)

    def test_resolve_group_arms(self):
        group = {"name": "g", "include_full": True, "keep_pcts": ["9+3", "12+4+4"]}
        self.assertEqual(resolve_group_arms(group), ["full", "9+3", "12+4+4"])
        self.assertEqual(resolve_group_arms(group, skip_full=True), ["9+3", "12+4+4"])
        self.assertEqual(resolve_group_arms(group, keep_pct_override="20+0"), ["full", "20"])
        self.assertEqual(resolve_group_arms({"name": "g"}), ["full", "9+3"])
        self.assertEqual(resolve_group_arms({"name": "g", "keep_pcts": []}, has_documents=False), ["full"])
        with self.assertRaises(ValueError):
            resolve_group_arms(group, keep_pct_override="9+3", has_documents=False)
        with self.assertRaises(ValueError):
            resolve_group_arms({"name": "g", "keep_pcts": []}, skip_full=True, has_documents=False)

    def test_span_window_stage_buffer_and_checkpoint_id(self):
        self.assertIsNone(parse_span_window(None))
        self.assertEqual(parse_span_window("2,6"), (2, 6))
        self.assertEqual(parse_span_window("0, 0"), (0, 0))
        for bad in ("2", "2,6,8", "-1,4", "a,b", "2,"):
            with self.assertRaises(ValueError):
                parse_span_window(bad)
        with stage_buffer_context(32768, 32768):
            pass
        with self.assertRaises(ValueError):
            stage_buffer_context(32768, 16384)
        with self.assertRaises(ValueError):
            stage_buffer_context(32768, 32769)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text('{"arch":"v4"}')
            cid = resolve_checkpoint_id({}, tmp)
            self.assertEqual(len(cid), 64)
            self.assertEqual(resolve_checkpoint_id({"checkpoint_id": "explicit"}, tmp), "explicit")
            self.assertEqual(resolve_checkpoint_id({"checkpoint_sha256": "legacy-id"}, tmp), "legacy-id")

    def test_ruler_scoring_evaluate_and_summarize_deduplicates_padding(self):
        score = score_ruler_case("Answer: ALP, BEX.", ["ALP", "BEX"])
        self.assertEqual(score["part_recall"], 1.0)
        self.assertTrue(score["all_gold_present"])
        self.assertEqual(first_difference([1, 2, 3], [1, 4, 3]), 2)
        self.assertIsNone(first_difference([1, 2], [1, 2]))

        fake_tok = SimpleNamespace(
            token_to_id=lambda s: 99,
            decode=lambda ids, skip_special_tokens=True: "424242",
        )
        ev = evaluate(
            {"objective_gold": ["424242"]},
            {"output_ids": [1, 2], "output_sha256": "a", "stop": "eos", "masks": []},
            "9+3",
            fake_tok,
        )
        self.assertEqual(ev["quality"]["ruler"]["part_recall"], 1.0)

        hw = {
            "device_used_peak_sampled_bytes": 100 * 2**30,
            "torch_peak_allocated_bytes": 90 * 2**30,
            "gpm": None,
        }
        waves = [
            {
                "group": "g0",
                "targets": [1, 2],
                "rep": -1,
                "keep_pct": "full",
                "limit": 64,
                "ranks": [{"index": 1, "ttft_s": 99.0, "drained_s": 99.0, "hardware": hw}],
            },
            {
                "group": "g0",
                "targets": [1, 2],
                "rep": 0,
                "keep_pct": "full",
                "limit": 64,
                "cold_all_s": 10.0,
                "ranks": [
                    {"index": 1, "ttft_s": 2.0, "drained_s": 3.0, "hardware": hw, "quality": {"ruler": {"part_recall": 1.0}}},
                    {"index": 2, "ttft_s": 2.0, "drained_s": 3.0, "hardware": hw, "quality": {"ruler": {"part_recall": 1.0}}},
                    {"index": 1, "ttft_s": 2.0, "drained_s": 3.0, "hardware": hw, "quality": {"ruler": {"part_recall": 0.0}}},
                ],
            },
            {
                "group": "g0",
                "targets": [1, 2],
                "rep": 0,
                "keep_pct": "9+3",
                "limit": 64,
                "cold_all_s": 6.0,
                "ranks": [
                    {"index": 1, "ttft_s": 1.0, "drained_s": 1.5, "hardware": hw, "quality": {"ruler": {"part_recall": 1.0}}},
                    {"index": 2, "ttft_s": 1.0, "drained_s": 1.5, "hardware": hw, "quality": {"ruler": {"part_recall": 0.5}}},
                    {"index": 1, "ttft_s": 1.0, "drained_s": 1.5, "hardware": hw, "quality": {"ruler": {"part_recall": 0.0}}},
                ],
            },
        ]
        summary = summarize(waves)
        by_arm = {row["keep_pct"]: row for row in summary}
        self.assertIsNone(by_arm["full"]["cold_build_and_bind_s"])
        self.assertAlmostEqual(by_arm["9+3"]["ttft_speedup"], 2.0)
        self.assertAlmostEqual(by_arm["9+3"]["wall_speedup"], 2.0)
        self.assertEqual(by_arm["9+3"]["break_even_waves"], 4)
        self.assertEqual(by_arm["9+3"]["ruler_string_match_all"], 75.0)
        self.assertEqual(by_arm["full"]["ruler_string_match_all"], 100.0)
        table = format_summary_table(summary)
        self.assertIn("9+3", table)
        self.assertIn("RULER 75.00", table)

    def test_runtime_adapters_npu_meter_and_package_syntax(self):
        profile = DecodeProfile("dspark")
        self.assertEqual(profile.mtp_tokens, 5)
        self.assertEqual(profile.environment()["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"], "140")
        with self.assertRaises(ValueError):
            DecodeProfile("unknown")

        class FakeGraphRunner:
            graphs = {1: object()}

            def replay(self, x):
                return x + 1

        model_runner = SimpleNamespace(cuda_graph_runner=FakeGraphRunner(), dflash_cuda_graph_runner=None)
        meter = GraphReplayMeter(model_runner)
        self.assertEqual(model_runner.cuda_graph_runner.replay(4), 5)
        self.assertEqual(meter.snapshot()["main"]["successful_replay_calls"], 1)
        meter.close()
        self.assertNotIn("replay", model_runner.cuda_graph_runner.__dict__)

        fake_ptrs = SimpleNamespace(tolist=lambda: [7])
        fake_engine = SimpleNamespace(has_unfinished_requests=lambda: True, step=lambda: fake_ptrs)
        fake_api = SimpleNamespace(
            get_request_id=lambda p: f"r-{p}",
            get_token_id=lambda p: 11,
            get_prompt_len=lambda p: 32,
            get_finished=lambda p: True,
            get_finish_reason=lambda p: "stop",
            get_token_logprobs=lambda p: -0.1,
        )
        port = NativeEnginePort(fake_engine, output_api=fake_api, array_factory=list, params_factory=dict)
        self.assertTrue(port.has_unfinished())
        self.assertEqual(port.advance(True)[0]["request_id"], "r-7")

        # NpuMeter schema parity without requiring real NPU hardware.
        fake_npu_ns = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=lambda dev=0: (30 * 2**30, 92 * 2**30),
            reset_peak_memory_stats=lambda dev=0: None,
            max_memory_allocated=lambda dev=0: 40 * 2**30,
            max_memory_reserved=lambda dev=0: 50 * 2**30,
        )
        fake_torch = SimpleNamespace(npu=fake_npu_ns)
        npu_meter = NpuMeter(torch_module=fake_torch, interval_s=0.01)
        npu_meter.start()
        hw = npu_meter.finish()
        npu_meter.close()
        self.assertEqual(hw["backend"], "ascend")
        self.assertIsNone(hw["gpm"])
        self.assertEqual(hw["device_used_peak_sampled_bytes"], 62 * 2**30)
        self.assertEqual(hw["torch_peak_allocated_bytes"], 40 * 2**30)

        for py_file in sorted(DIRECT_DIR.rglob("*.py")):
            ast.parse(py_file.read_text(), filename=str(py_file))
        self.assertEqual(redknot_direct.DEFAULT_KEEP_PCT, "9+3")

    def test_single_rank_bind_failure_converges_across_all_ranks(self):
        class FakeDist:
            def __init__(self, world, inbox):
                self.world = world
                self.inbox = inbox
                self.barriers = 0

            def is_initialized(self):
                return True

            def get_world_size(self):
                return self.world

            def all_gather_object(self, out, obj):
                for r in range(self.world):
                    out[r] = self.inbox[r]

            def barrier(self):
                self.barriers += 1

        # Simulate rank 2 failing inside BoundBank while ranks 0, 1, 3 succeed.
        class FlakyStore:
            def load(self, docs, device, residency="host"):
                return {}

        def make_bank(fail):
            def _ctor(*args, **kwargs):
                if fail:
                    raise ValueError("corrupted tensor on rank 2")
                return SimpleNamespace()

            return _ctor

        # First gather errors by running each rank's local path.
        local_errs = [None, None, ("ValueError", "corrupted tensor on rank 2"), None]
        for r in range(4):
            dist = FakeDist(4, local_errs)
            with self.assertRaises(ValueError) as ctx:
                load_and_bind_bank(
                    FlakyStore(),
                    [],
                    [],
                    1024,
                    "cpu",
                    residency="host",
                    dist_mod=dist,
                    rank=r,
                    group_name="g0",
                    bound_bank_cls=make_bank(r == 2),
                )
            self.assertIn("first rank 2", str(ctx.exception))
            self.assertIn("corrupted tensor on rank 2", str(ctx.exception))
            self.assertEqual(dist.barriers, 0)

        # FileNotFoundError across all ranks preserves FileNotFoundError.
        dist_fnf = FakeDist(2, [("FileNotFoundError", "missing a"), ("FileNotFoundError", "missing b")])
        with self.assertRaises(FileNotFoundError):
            converge_rank_errors(dist_fnf, True, 0, ("FileNotFoundError", "missing a"), "load")


class ResumeIntegrityTests(unittest.TestCase):
    def _run_mocked_bench(self, cases_path, bank_dir, out_dir, model_dir, *, extra_args=(), call_counter=None):
        import redknot_direct.bench_repro as br

        counter = call_counter if call_counter is not None else {"waves": 0}
        hw = {
            "backend": "ascend",
            "device_used_peak_sampled_bytes": 50 * 2**30,
            "torch_peak_allocated_bytes": 40 * 2**30,
            "gpm": None,
        }
        profile = HardwareProfile.for_device("Ascend950DT", ("ascend", 950), 92 * 2**30, 8)
        exec_cfg = resolve_execution_config(profile=profile, length=1024)

        class FakeDist:
            def is_initialized(self):
                return False

            def barrier(self):
                pass

            def all_gather_object(self, out, obj):
                out[0] = obj

        fake_torch = SimpleNamespace(distributed=FakeDist())
        fake_llm = SimpleNamespace(shutdown=lambda: None)
        fake_runner = SimpleNamespace(
            model=SimpleNamespace(model=SimpleNamespace(layers=[], embed_tokens=SimpleNamespace(weight=SimpleNamespace(device="cpu"))))
        )

        class FakeStore:
            def __init__(self, directory, model_id, precision):
                self.directory = Path(directory)
                self.directory.mkdir(parents=True, exist_ok=True)
                self.model_id = model_id
                self.swa_precision = precision

            def key(self, tokens, trim):
                return token_digest([trim, *tokens])

            def build(self, tokens, trim, capture):
                k = self.key(tokens, trim)
                (self.directory / (k + ".safetensors")).write_bytes(b"ok")
                return k

            def load(self, docs, device, residency="host"):
                return {}

        class FakeMeter:
            def start(self):
                pass

            def finish(self):
                return hw

            def close(self):
                pass

        def fake_one_wave(engine, runner, prof, bank, docs, row, arm, limit, fixed, meter, window, *, input_sha=None):
            counter["waves"] += 1
            return dict(
                consumer_supplement=None,
                index=row["index"],
                input_sha256=input_sha or token_digest(row["input_ids"]),
                input_tokens=len(row["input_ids"]),
                keep_pct=arm,
                output_ids=[42],
                stop="eos",
                ttft_s=0.1,
                completion_s=0.2,
                drained_s=0.2,
                hardware=hw,
                masks=[],
                output_sha256=token_digest([42]),
                graphs={},
                before_head_sha256=None,
            )

        fake_tok = SimpleNamespace(
            token_to_id=lambda s: 99,
            decode=lambda ids, skip_special_tokens=True: "GOLD_ALPHA",
        )

        parser = build_bench_parser()
        args = parser.parse_args(
            [
                "--model",
                str(model_dir),
                "--cases",
                str(cases_path),
                "--bank",
                str(bank_dir),
                "--output",
                str(out_dir),
                "--skip-full",
                "--keep-pct",
                "9+3",
                *extra_args,
            ]
        )

        fake_bank_mod = SimpleNamespace(
            BankStore=FakeStore,
            BoundBank=lambda *a, **kw: SimpleNamespace(),
            document_capture=lambda *a, **kw: {},
            CAPTURE_SCHEMA_VERSION=br.CAPTURE_SCHEMA_VERSION,
            converge_rank_errors=converge_rank_errors,
            token_digest=token_digest,
        )
        fake_tel_mod = SimpleNamespace(Meter=FakeMeter)

        with patch.object(
            br,
            "init",
            return_value=(fake_llm, object(), fake_runner, profile, exec_cfg, 16384, 0, 1),
        ), patch.object(br, "_load_tokenizer", return_value=fake_tok), patch.object(
            br, "one_wave", side_effect=fake_one_wave
        ), patch.object(br, "synchronize", lambda *a, **kw: None), patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "redknot_direct.bank_store": fake_bank_mod,
                "redknot_direct.telemetry": fake_tel_mod,
            },
        ):
            bench_main(args)
        return counter["waves"]

    def test_resume_rejects_preset_code_stale_digest_and_rescores_changed_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}")
            _write_byte_level_bpe_tokenizer(model_dir)
            cases_dir = root / "cases"
            cases_dir.mkdir()
            bank_dir = root / "bank"
            out_dir = root / "out"

            ids = list(range(1024))
            row_path = cases_dir / "1.json"

            def write_case(*, prompt_ids=ids, digest=None, gold=("GOLD_ALPHA",), group_extra=None, repeats=1):
                rec = {
                    "index": 1,
                    "input_ids": list(prompt_ids),
                    "input_ids_sha256": digest if digest is not None else token_digest(prompt_ids),
                    "documents": [
                        {"input_start": 16, "input_end": 900, "source_id": "s1", "source_offset": 0}
                    ],
                    "objective_gold": list(gold),
                }
                row_path.write_text(json.dumps(rec))
                group = {
                    "name": "g0",
                    "records": ["1.json"],
                    "targets": [1],
                    "include_full": False,
                    "keep_pcts": ["9+3"],
                    "limits": [32],
                    "warmup": 0,
                    "repeats": repeats,
                    "fixed": False,
                }
                if group_extra:
                    group.update(group_extra)
                (cases_dir / "cases.json").write_text(json.dumps({"checkpoint_id": "ckpt", "groups": [group]}))

            write_case()
            counter = {"waves": 0}
            # Initial run executes 1 wave.
            self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertEqual(counter["waves"], 1)
            s1 = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual(s1["measurements"][0]["ruler_string_match_all"], 100.0)

            # 1. Exact same input + config: full-group skip reuses receipt (waves stays 1).
            self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertEqual(counter["waves"], 1)

            # 2. Change gold answer with identical input/config: reuses cached outputs (waves=1) AND re-scores to 0.0!
            write_case(gold=("GOLD_BETA",))
            self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertEqual(counter["waves"], 1)
            s2 = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual(s2["measurements"][0]["ruler_string_match_all"], 0.0)
            write_case()

            # 3. Add preset="code" without explicit window: must reject stale receipt (window changed to (2, 6)).
            write_case(group_extra={"preset": "code"})
            with self.assertRaises(ValueError) as ctx_code:
                self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertIn("fingerprint mismatch", str(ctx_code.exception))
            self.assertEqual(counter["waves"], 1)

            # 4. Mutate last token while leaving old input_ids_sha256: must reject BEFORE checking receipts.
            mutated = list(ids)
            mutated[-1] = 99999
            write_case(prompt_ids=mutated, digest=token_digest(ids))
            with self.assertRaises(ValueError) as ctx_stale:
                self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertIn("Prompt digest mismatch", str(ctx_stale.exception))
            self.assertEqual(counter["waves"], 1)

            # 5. Update input_ids_sha256 to match mutated input: must reject with Resume input mismatch.
            write_case(prompt_ids=mutated, digest=token_digest(mutated))
            with self.assertRaises(ValueError) as ctx_inp:
                self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertIn("Resume input mismatch", str(ctx_inp.exception))
            self.assertEqual(counter["waves"], 1)

            # 6. Partial resume (repeats=2 with rep 0 cached, rep 1 missing): validates rep 0 & executes only rep 1.
            write_case(repeats=2)
            self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertEqual(counter["waves"], 2)

            # Partial resume also rejects mismatched config when one receipt exists.
            (out_dir / "g0_9p3_32_1.json").unlink()
            write_case(repeats=2, group_extra={"preset": "code"})
            with self.assertRaises(ValueError) as ctx_part:
                self._run_mocked_bench(cases_dir / "cases.json", bank_dir, out_dir, model_dir, call_counter=counter)
            self.assertIn("fingerprint mismatch", str(ctx_part.exception))


class PreparePublicCasesTests(unittest.TestCase):
    def test_offline_ruler_and_custom_generation_emit_schema_v2_and_source_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _write_byte_level_bpe_tokenizer(root)
            tok = Tokenizer(tok_path)
            self.assertEqual(tok.decode(tok.encode("Hello A A</think>!")), "Hello A A</think>!")

            ruler_out = root / "ruler"
            prep_main(
                [
                    "--model",
                    str(root),
                    "--output",
                    str(ruler_out),
                    "--mode",
                    "ruler",
                    "--haystack",
                    "noise",
                    "--length",
                    "2048",
                    "--per-task",
                    "2",
                    "--ep-size",
                    "4",
                    "--keep-pct",
                    "9+3,12+4+4,20+0",
                ]
            )
            cases = json.loads((ruler_out / "cases.json").read_text())
            manifest = json.loads((ruler_out / "manifest.json").read_text())
            self.assertEqual(cases["cases_schema_version"], CASES_SCHEMA_VERSION)
            self.assertEqual(manifest["cases_schema_version"], CASES_SCHEMA_VERSION)
            self.assertEqual(len(cases["groups"]), 2)
            for group in cases["groups"]:
                self.assertEqual(len(group["records"]), 4)
                self.assertTrue(group["include_full"])
                self.assertEqual(group["keep_pcts"], ["9+3", "12+4+4", "20"])
                self.assertNotIn("methods", group)
                row = json.loads(gzip.decompress((ruler_out / group["records"][0]).read_bytes()))
                self.assertEqual(row["input_tokens"], 2048)
                self.assertTrue(row["documents"])
                self.assertIn("source_id", row["documents"][0])
                self.assertEqual(row["documents"][0]["source_offset"], 0)

            doc_file = root / "sample.txt"
            doc_file.write_text("alpha beta gamma " * 40)
            custom_out = root / "custom"
            prep_main(
                [
                    "--model",
                    str(tok_path),
                    "--output",
                    str(custom_out),
                    "--mode",
                    "custom",
                    "--length",
                    "2048",
                    "--ep-size",
                    "4",
                    "--files",
                    str(doc_file),
                    "--question",
                    "Summarize.",
                    "--keep-pct",
                    "9+3",
                    "--skip-full",
                ]
            )
            custom_cases = json.loads((custom_out / "cases.json").read_text())
            self.assertFalse(custom_cases["groups"][0]["include_full"])
            self.assertEqual(custom_cases["groups"][0]["keep_pcts"], ["9+3"])

            with self.assertRaises(SystemExit):
                prep_main(
                    [
                        "--model",
                        str(tok_path),
                        "--output",
                        str(root / "dup"),
                        "--mode",
                        "custom",
                        "--files",
                        str(doc_file),
                        "--keep-pct",
                        "20,20+0",
                    ]
                )

    def test_one_command_launcher_plan_reuse_ascend_and_v1_cache_regeneration(self):
        self.assertEqual(default_max_model_len(131072), 139264)
        self.assertEqual(default_max_model_len(262144), 270336)
        self.assertEqual(default_max_model_len(524288), 540672)
        self.assertEqual(default_stage_capacity(131072), 65536)
        self.assertEqual(default_stage_capacity(524288), 106496)
        self.assertEqual(default_stage_capacity(131072, backend="ascend"), 20480)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            _write_byte_level_bpe_tokenizer(model_dir)
            (model_dir / "config.json").write_text("{}")
            out_dir = root / "out"

            args = build_launcher_parser().parse_args(
                ["--model-path", str(model_dir), "--output-dir", str(out_dir), "--keep-pct", "9+3,20+0", "--length", "2048", "--ep-size", "4"]
            )
            plan = build_launcher_plan(args, python_executable="/usr/bin/python3.12", base_env={})
            self.assertEqual(plan["env"]["DEEPINFER_OWN_RENDEZVOUS"], "1")
            self.assertEqual(
                plan["launch_cmd"][:9],
                [
                    "/usr/bin/python3.12",
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=4",
                    "--no-python",
                    "env",
                    "TORCHELASTIC_USE_AGENT_STORE=False",
                    "/usr/bin/python3.12",
                ],
            )
            self.assertIn("9+3,20", plan["launch_cmd"])
            # Launcher must NOT pre-inject stage-capacity or memory-fraction unless user passed them.
            self.assertNotIn("--stage-capacity", plan["launch_cmd"])
            self.assertNotIn("--memory-fraction", plan["launch_cmd"])
            self.assertIsNotNone(plan["prepare_argv"])
            self.assertIsNone(plan["stale_cache_dir"])
            self.assertEqual(plan["results_dir"], out_dir.resolve() / "results-ruler-noise-2048-n4-ep4-s42")

            # Ascend auto-plan resolves 8192/20480/0.90/host and forwards only user overrides.
            ascend_args = build_launcher_parser().parse_args(
                ["--model-path", str(model_dir), "--output-dir", str(out_dir), "--length", "131072", "--ep-size", "8"]
            )
            ascend_plan = build_launcher_plan(ascend_args, base_env={"DEEPINFER_ACCELERATOR": "ascend"})
            self.assertEqual(ascend_plan["resolved_config"].backend, "ascend")
            self.assertEqual(ascend_plan["resolved_config"].front_chunk_tokens, 8192)
            self.assertEqual(ascend_plan["resolved_config"].stage_capacity, 20480)
            self.assertAlmostEqual(ascend_plan["resolved_config"].memory_fraction, 0.90)
            self.assertEqual(ascend_plan["resolved_config"].bank_residency, "host")
            self.assertNotIn("--stage-capacity", ascend_plan["launch_cmd"])
            self.assertNotIn("--memory-fraction", ascend_plan["launch_cmd"])

            # Explicit user overrides ARE forwarded.
            override_args = build_launcher_parser().parse_args(
                [
                    "--model-path",
                    str(model_dir),
                    "--output-dir",
                    str(out_dir),
                    "--stage-capacity",
                    "24576",
                    "--memory-fraction",
                    "0.85",
                ]
            )
            override_plan = build_launcher_plan(override_args, base_env={"DEEPINFER_ACCELERATOR": "ascend"})
            self.assertIn("--stage-capacity", override_plan["launch_cmd"])
            self.assertIn("24576", override_plan["launch_cmd"])
            self.assertIn("--memory-fraction", override_plan["launch_cmd"])
            self.assertIn("0.85", override_plan["launch_cmd"])

            # Prepare v2 cases and verify reuse works.
            prep_main(plan["prepare_argv"])
            reused = build_launcher_plan(args, python_executable="/usr/bin/python3.12", base_env={"DEEPINFER_OWN_RENDEZVOUS": "0"})
            self.assertIsNone(reused["prepare_argv"])
            self.assertIsNone(reused["stale_cache_dir"])
            self.assertNotIn("--no-python", reused["launch_cmd"])

            # Downgrade manifest to v1 (no cases_schema_version) and verify auto-cache regeneration is triggered.
            manifest_path = reused["cases_path"].parent / "manifest.json"
            manifest_obj = json.loads(manifest_path.read_text())
            manifest_obj.pop("cases_schema_version", None)
            manifest_path.write_text(json.dumps(manifest_obj))
            regen = build_launcher_plan(args, base_env={})
            self.assertEqual(regen["stale_cache_dir"], reused["cases_path"].parent)
            self.assertIsNotNone(regen["prepare_argv"])

            tuned_args = build_launcher_parser().parse_args(
                ["--model-path", str(model_dir), "--output-dir", str(out_dir), "--span-window", "2,6", "--swa-precision", "bf16"]
            )
            tuned = build_launcher_plan(tuned_args, base_env={})
            self.assertEqual(tuned["results_dir"], out_dir.resolve() / "results-ruler-noise-131072-n8-ep8-s42-w2x6-bf16")

            dup_args = build_launcher_parser().parse_args(["--model-path", str(model_dir), "--keep-pct", "20,20+0"])
            with self.assertRaises(ValueError):
                build_launcher_plan(dup_args, base_env={})

            missing_args = build_launcher_parser().parse_args(["--model-path", str(root / "missing")])
            with self.assertRaises(FileNotFoundError):
                build_launcher_plan(missing_args, base_env={})


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this Python environment")
class TorchSelectorAndBankTests(unittest.TestCase):
    def test_pack_unpack_int4_twos_complement_and_selector_three_stage(self):
        import torch
        from redknot_direct.bank_store import pack_int4, unpack_int4
        from redknot_direct.selector import Selector

        rows = torch.linspace(-1.0, 1.0, 32 * 16).reshape(32, 16).bfloat16()
        packed, scale = pack_int4(rows)
        self.assertEqual(packed.shape, (32, 8))
        idx = torch.tensor([0, 7, 31], dtype=torch.long)
        restored = unpack_int4(packed, scale, idx)
        self.assertEqual(restored.dtype, torch.bfloat16)
        self.assertLess((restored.float() - rows[idx].float()).abs().max().item(), 0.2)
        # Negative values must survive two's-complement packing without clamping to zero.
        self.assertLess(restored[0, 0].item(), -0.5)
        with self.assertRaises(ValueError):
            pack_int4(torch.tensor([[float("nan"), 1.0]]))

        # Odd-boundary document exercising 50+50 promotion fallback cleanly.
        docs = [Document("d0", 1, 514)]
        length = 530
        sel = Selector(docs, length, keep_pct="50+50", device="cpu")
        scores = torch.arange(length // 2, dtype=torch.float32)
        first = sel.first(scores)
        union, added = sel.promote(first, scores.flip(0), stage=1)
        self.assertEqual(int(union.numel()), length)
        self.assertEqual(int(added.numel()), length - int(first.numel()))

        sel3 = Selector([Document("d0", 0, 512)], 544, keep_pct="12+4+4", device="cpu")
        p0 = sel3.first(torch.arange(272, dtype=torch.float32))
        p1, a1 = sel3.promote(p0, torch.arange(272, dtype=torch.float32).flip(0), stage=1)
        p2, a2 = sel3.promote(p1, torch.arange(544, dtype=torch.float32), stage=2)
        self.assertEqual(len(p1), len(p0) + len(a1))
        self.assertEqual(len(p2), len(p1) + len(a2))

    def test_unconditional_missing_row_guards_left_pack_duplicate_docs_and_write_global(self):
        import torch
        from redknot_direct.bank_store import BoundBank, pack_int4
        from redknot_direct.direct_prefill import HostTransferPool, position_rows
        from redknot_direct.runtime.s1_runtime import _index_select_rows, gather_packed_token_rows

        # 1. position_rows unconditionally fails on missing row; handles empty inputs cleanly.
        avail = torch.tensor([0, 2, 5, 9], dtype=torch.long)
        self.assertEqual(position_rows(avail, torch.tensor([2, 9], dtype=torch.long)).tolist(), [1, 3])
        self.assertEqual(position_rows(avail, torch.empty(0, dtype=torch.long)).numel(), 0)
        with self.assertRaises(RuntimeError):
            position_rows(avail, torch.tensor([2, 7], dtype=torch.long))
        with self.assertRaises(RuntimeError):
            position_rows(torch.empty(0, dtype=torch.long), torch.tensor([0], dtype=torch.long))

        # 2. BoundBank.swa_memory: q<127 left-packing, duplicate d.key, and unconditional missing-row guard.
        torch.manual_seed(0)
        raw_doc = torch.randn((32, 512), dtype=torch.bfloat16)
        packed_doc, scale_doc = pack_int4(raw_doc)

        class FakeOps:
            def prepare_swa(self, mod, raw, pos):
                return raw.unsqueeze(1)

            def compress_canonical(self, mod, chunk_raw):
                self.chunks.append(chunk_raw.clone())
                return chunk_raw

            def store_main_and_index(self, mod, canonical, cache, view):
                pass

            def update_compressor_carry(self, mod, raw_tail, cache, meta, end):
                self.carries.append((raw_tail.clone(), end))

        ops = FakeOps()
        ops.chunks, ops.carries = [], []
        layers = {
            3: SimpleNamespace(self_attn=SimpleNamespace()),
            8: SimpleNamespace(self_attn=SimpleNamespace(kv_compress_ratio=2, ratio_key="2")),
        }
        # Two documents sharing the SAME key!
        docs = [Document("dup", 4, 36), Document("dup", 36, 68)]
        tensors = {"dup": {"swa_full.3": packed_doc, "swa_full.3.scale": scale_doc, "global_raw.8": torch.randn((32, 1024), dtype=torch.bfloat16)}}
        bank = BoundBank(layers, docs, 75, tensors, ops=ops, write_chunk_compressed=8)
        online_pos = torch.tensor(list(range(0, 4)) + list(range(68, 75)), dtype=torch.long)
        prepared = torch.zeros((len(online_pos), 1, 512), dtype=torch.bfloat16)
        query = torch.tensor([0, 3, 20, 74], dtype=torch.long)
        memory, idx, lookup = bank.swa_memory(3, online_pos, prepared, query)
        # Row q=0 must have valid index at column 0 and -1 padding afterward (left-packed!).
        self.assertGreaterEqual(int(idx[0, 0].item()), 0)
        self.assertTrue(bool((idx[0, 1:] == -1).all().item()))
        # Row q=3 has 4 valid indices at columns 0..3 and -1 afterward.
        self.assertTrue(bool((idx[1, :4] >= 0).all().item()))
        self.assertTrue(bool((idx[1, 4:] == -1).all().item()))

        # Drop non-doc position 1 from online_pos -> must fail unconditionally!
        missing_pos = torch.tensor([0, 2, 3, *range(68, 75)], dtype=torch.long)
        with self.assertRaises(RuntimeError) as ctx_miss:
            bank.swa_memory(3, missing_pos, torch.zeros((len(missing_pos), 1, 512), dtype=torch.bfloat16), query)
        self.assertIn("Missing non-document online KV", str(ctx_miss.exception))

        # 3. Streaming write_global matches dense global_raw on odd length (75) and fails on uncovered gaps.
        online_raw = torch.randn((len(online_pos), 1024), dtype=torch.float32)
        fake_cache = SimpleNamespace(ca_state=torch.zeros((1, 2, 2, 512), dtype=torch.float32))
        fake_meta = SimpleNamespace(
            positions_c={"2": torch.arange(37, dtype=torch.int32)},
            slot_mapping_store_ca={"2": torch.arange(37, dtype=torch.int32)},
        )
        bank.write_global(8, online_pos, online_raw, fake_cache, fake_meta)
        dense = bank.global_raw(8, torch.device("cpu"))
        dense.index_copy_(0, online_pos, online_raw)
        self.assertTrue(torch.equal(torch.cat(ops.chunks, dim=0), dense[:74]))
        self.assertEqual(ops.carries[0][1], 75)
        self.assertTrue(torch.equal(ops.carries[0][0], dense[73:75]))
        with self.assertRaises(RuntimeError):
            bank.write_global(8, missing_pos, torch.zeros((len(missing_pos), 1024)), fake_cache, fake_meta)

        # 4. HostTransferPool pinned failure falls back cleanly to pageable memory.
        def failing_pin(*args, pin_memory=False, **kwargs):
            if pin_memory:
                raise RuntimeError("pin_memory unsupported")
            return torch.empty(*args, pin_memory=False, **kwargs)

        pool = HostTransferPool(allow_pinned=True, empty_fn=failing_pin)
        src = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        buf, dst = pool.borrow(src)
        dst.copy_(src)
        self.assertFalse(pool.pinned_enabled)
        self.assertIn("pin_memory", pool.fallback_reason)
        gathered = pool.gather(dst, 0, torch.tensor([1, 4]), torch.device("cpu"))
        self.assertTrue(torch.equal(gathered, src[[1, 4]]))
        pool.give_back(buf, None)
        pool.clear()

        # 5. gather_packed_token_rows supports int16 (Ascend) and int32 (CUDA); _index_select_rows handles stride==0.
        data = torch.zeros((8, 16), dtype=torch.uint8)
        sf16 = torch.arange(8 * 4, dtype=torch.int16).reshape(4, 8).transpose(0, 1)
        g_d, g_sf = gather_packed_token_rows(
            (data, sf16), torch.tensor([1, 3, 6], dtype=torch.int64), torch_module=torch, sf_dtype=torch.int16, align_bytes=0
        )
        self.assertEqual(g_sf.stride(), (1, 3))
        self.assertTrue(torch.equal(g_sf, sf16[[1, 3, 6]]))
        bcast = torch.tensor([7], dtype=torch.int32).expand(10)
        self.assertEqual(_index_select_rows(bcast, torch.tensor([0, 2, 5]), torch).tolist(), [7, 7, 7])


if __name__ == "__main__":
    unittest.main()
