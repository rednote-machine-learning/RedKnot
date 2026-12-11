"""Offline CPU unit tests for redknot_direct (no GPU or checkpoint required)."""
import ast
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import redknot_direct
from redknot_direct.__main__ import (
    build_parser as build_launcher_parser,
    build_plan as build_launcher_plan,
    default_max_model_len,
    default_stage_capacity,
)
from redknot_direct.bank_store import BankStore, chunks, token_digest
from redknot_direct.bench_repro import (
    bind_cases,
    build_parser as build_bench_parser,
    format_summary_table,
    parse_span_window,
    resolve_checkpoint_id,
    resolve_group_arms,
    stage_buffer_context,
    summarize,
)
from redknot_direct.hardware_profile import HardwareProfile
from redknot_direct.prepare_public_cases import Tokenizer, build_parser as build_prep_parser, main as prep_main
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

        b300 = HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 4)
        self.assertEqual(b300.front_chunk_tokens, 65536)
        self.assertFalse(b300.offload_l2_residuals)

        override = HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 8, chunk=16384, offload=True)
        self.assertEqual(override.front_chunk_tokens, 16384)
        self.assertTrue(override.offload_l2_residuals)

        with self.assertRaises(ValueError):
            HardwareProfile.for_device("H200", (9, 0), 141 * 2**30, 2)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("A100", (8, 0), 80 * 2**30, 8)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 8, chunk=1000)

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

    def test_bind_cases_overlap_and_optional_prompt_digest(self):
        ids = list(range(700))
        with tempfile.TemporaryDirectory() as tmp:
            store = BankStore(tmp, "ckpt-v41", "int4")
            rows = [
                {
                    "index": 1,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 0, "input_end": 300},
                        {"input_start": 300, "input_end": 600, "document_id": token_digest(ids[300:600])},
                    ],
                }
            ]
            layout, unique = bind_cases(rows, store, left_overlap=256)
            self.assertEqual(len(layout[0]), 2)
            second_tokens, second_trim = unique[layout[0][1].key]
            self.assertEqual(second_trim, 256)
            self.assertEqual(second_tokens[second_trim:], ids[300:600])

            bad = [dict(rows[0], input_ids_sha256="0" * 64)]
            with self.assertRaises(ValueError):
                bind_cases(bad, store)


class BenchAndQualityHelperTests(unittest.TestCase):
    def test_cli_has_no_method_flag(self):
        bench_opts = set(build_bench_parser()._option_string_actions)
        prep_opts = set(build_prep_parser()._option_string_actions)
        self.assertIn("--keep-pct", bench_opts)
        self.assertIn("--skip-full", bench_opts)
        self.assertNotIn("--method", bench_opts)
        self.assertNotIn("--methods", bench_opts)
        self.assertIn("--keep-pct", prep_opts)
        self.assertIn("--skip-full", prep_opts)
        self.assertNotIn("--method", prep_opts)
        self.assertNotIn("--methods", prep_opts)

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

    def test_runtime_adapters_and_package_syntax(self):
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

        for py_file in sorted(DIRECT_DIR.rglob("*.py")):
            ast.parse(py_file.read_text(), filename=str(py_file))
        self.assertEqual(redknot_direct.DEFAULT_KEEP_PCT, "9+3")


class PreparePublicCasesTests(unittest.TestCase):
    def test_offline_ruler_and_custom_generation_emit_keep_pcts(self):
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
            self.assertEqual(len(cases["groups"]), 2)
            for group in cases["groups"]:
                self.assertEqual(len(group["records"]), 4)
                self.assertTrue(group["include_full"])
                self.assertEqual(group["keep_pcts"], ["9+3", "12+4+4", "20"])
                self.assertNotIn("methods", group)
                row = json.loads(gzip.decompress((ruler_out / group["records"][0]).read_bytes()))
                self.assertEqual(row["input_tokens"], 2048)
                self.assertTrue(row["documents"])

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

    def test_one_command_launcher_plan_and_reuse(self):
        self.assertEqual(default_max_model_len(131072), 139264)
        self.assertEqual(default_max_model_len(262144), 270336)
        self.assertEqual(default_max_model_len(524288), 540672)
        self.assertEqual(default_stage_capacity(131072), 65536)
        self.assertEqual(default_stage_capacity(524288), 106496)

        opts = set(build_launcher_parser()._option_string_actions)
        self.assertNotIn("--method", opts)
        self.assertNotIn("--methods", opts)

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
            self.assertIsNotNone(plan["prepare_argv"])
            self.assertEqual(plan["results_dir"], out_dir.resolve() / "results-ruler-noise-2048-n4-ep4-s42")

            prep_main(plan["prepare_argv"])
            reused = build_launcher_plan(args, python_executable="/usr/bin/python3.12", base_env={"DEEPINFER_OWN_RENDEZVOUS": "0"})
            self.assertIsNone(reused["prepare_argv"])
            self.assertNotIn("--no-python", reused["launch_cmd"])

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
    def test_pack_unpack_int4_and_selector_three_stage(self):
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


if __name__ == "__main__":
    unittest.main()
