"""Paired EP4/EP8 benchmark runner with one live request on every expert rank."""
import argparse
from collections import defaultdict
from contextlib import closing, nullcontext
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time
from .bank_store import token_digest
from .selector import (
    DEFAULT_KEEP_PCT,
    FULL_LABEL,
    Document,
    keep_pct_tag,
    parse_keep_pct,
    parse_keep_pct_list,
)


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def load_case(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def parse_span_window(raw):
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid --span-window {raw!r}; expected 'LEFT,RIGHT' (e.g. '8,24', '2,6', '0,0').")
    try:
        left, right = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid --span-window {raw!r}; values must be integers.") from exc
    if left < 0 or right < 0:
        raise ValueError(f"Invalid --span-window {raw!r}; values must be >= 0.")
    return (left, right)


def resolve_group_arms(group, *, keep_pct_override=None, skip_full=False, has_documents=True):
    """Return ordered normalized execution labels ('full' plus deduplicated keep-pct specs)."""
    if keep_pct_override is not None:
        specs = parse_keep_pct_list(keep_pct_override, allow_empty=not skip_full)
        if specs and not has_documents:
            raise ValueError(
                f"Group {group['name']!r} contains a case with no cacheable documents; cannot apply --keep-pct."
            )
    else:
        if "keep_pcts" in group:
            raw = group["keep_pcts"]
            specs = parse_keep_pct_list(raw, allow_empty=True)
        else:
            specs = parse_keep_pct_list((DEFAULT_KEEP_PCT,)) if has_documents else ()
        if specs and not has_documents:
            raise ValueError(
                f"Group {group['name']!r} specifies keep_pcts {group.get('keep_pcts')!r} without cacheable documents."
            )
    include_full = (not skip_full) and bool(group.get("include_full", True))
    arms = ([FULL_LABEL] if include_full else []) + [spec.normalized for spec in specs]
    if not arms:
        raise ValueError(f"Group {group['name']!r} has nothing to run; provide --keep-pct or omit --skip-full.")
    return arms


def resolve_checkpoint_id(spec, model_path):
    checkpoint_id = spec.get("checkpoint_id") or spec.get("checkpoint_sha256")
    if checkpoint_id:
        return checkpoint_id
    path = Path(model_path).expanduser()
    config = path / "config.json"
    if config.is_file():
        return hashlib.sha256(config.read_bytes()).hexdigest()
    return str(model_path)


def stage_buffer_context(front_chunk, capacity):
    """Size native expert and embedding buffers for a complete selected-row stage."""
    if capacity < front_chunk or capacity % 128:
        raise ValueError("Stage capacity must be page aligned and cover the front chunk.")
    if capacity == front_chunk:
        return nullcontext()
    from unittest.mock import patch
    from deepinfer.model_executor.models import deepseek

    finalize_native = deepseek.finalize_model_config

    def reserve_for_stages(model_config):
        result = finalize_native(model_config)
        result.gpt.max_num_prefilling_tokens = max(result.gpt.max_num_prefilling_tokens, capacity)
        return result

    return patch.object(deepseek, "finalize_model_config", reserve_for_stages)


def init(args, lanes=1):
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    os.environ.setdefault("DEEPINFER_OWN_RENDEZVOUS", "1")
    if os.environ["DEEPINFER_OWN_RENDEZVOUS"] == "1":
        # Override TORCHELASTIC_USE_AGENT_STORE=True injected by torch.distributed.run --standalone.
        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = "False"
    from _config import create_llm, get_actual_num_gpus, setup_common_env, setup_cuda_visible_devices
    from .hardware_profile import HardwareProfile
    from .runtime.decode_profile import DecodeProfile

    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != int(os.environ["LOCAL_WORLD_SIZE"]):
        raise ValueError("Run the single-host EP4 or EP8 protocol.")
    setup_cuda_visible_devices(rank, 1, get_actual_num_gpus())
    profile = HardwareProfile.detect(world, args.front_chunk, args.offload)
    if profile.architecture == (9, 0) and world == 8 and args.stage_capacity > 8192:
        from .h200_dispatch import install_sm90_prefill_dispatch

        install_sm90_prefill_dispatch()
    decode = DecodeProfile("dspark")
    env = decode.environment()
    env.update(DEEPINFER_NUM_STATE_SLOTS_RATIO="2", DEEPINFER_LOGGING_INTERVAL_STEP="0")
    setup_common_env(model_name=args.model, sampler_force_topk=1024, set_override_experts=False, enable_eplb=False)
    os.environ.update(env)
    with stage_buffer_context(profile.front_chunk_tokens, args.stage_capacity):
        llm = create_llm(
            args.model,
            rank,
            ep_size=world,
            cp_size=1,
            data_parallel_size=world,
            env=env,
            max_num_batched_tokens=profile.front_chunk_tokens,
            max_model_len=args.max_model_len,
            max_num_seqs=lanes,
            gpu_memory_utilization=args.memory_fraction,
            **decode.llm_kwargs(),
        )
    engine = llm.llm_engine
    runner = engine.driver_worker.model_runner
    if (
        not runner.cuda_graph_runner.graphs
        or not runner.dflash_cuda_graph_runner.graphs
        or engine.driver_worker.nextn != 5
    ):
        raise RuntimeError("Both DFlash graphs and five draft tokens are required.")
    return llm, engine, runner, profile, rank, world


def bind_cases(rows, store, *, left_overlap=None):
    result, unique = [], {}
    for row in rows:
        ids = row["input_ids"]
        expected_sha = row.get("input_ids_sha256")
        if expected_sha is not None and token_digest(ids) != expected_sha:
            raise ValueError(f"Prompt digest mismatch for {row['index']}.")
        docs = []
        source_start = 0
        for d in row["documents"]:
            a, z = d["input_start"], d["input_end"]
            trim = d.get("left_trim", 0)
            if left_overlap is not None:
                if left_overlap not in (0, 256, 512):
                    raise ValueError("Unsupported capture overlap.")
                previous_end = docs[-1].end if docs else None
                # The first slice of each source never borrows an unrelated prefix.
                trim = min(left_overlap, a - source_start) if previous_end == a else 0
            if not docs or docs[-1].end != a:
                source_start = a
            if not 0 <= a - trim <= a < z <= len(ids):
                raise ValueError("Invalid document coordinates.")
            tokens = ids[a - trim : z]
            if "document_id" in d and token_digest(ids[a:z]) != d["document_id"]:
                raise ValueError("Document digest mismatch.")
            key = store.key(tokens, trim)
            docs.append(Document(key, a, z))
            unique.setdefault(key, (tokens, trim))
        result.append(docs)
    return result, unique


def one_wave(engine, runner, profile, bank, docs, row, arm, limit, fixed, meter, window):
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.utils import allow_cuda_sync
    import numpy as np
    import torch
    from .direct_prefill import DirectPrefill
    from .runtime.decode_profile import GraphReplayMeter
    from .runtime.engine_bridge import NativeEnginePort

    port = NativeEnginePort(engine)
    ids = np.asarray(row["input_ids"], dtype=np.int32)
    input_sha = row.get("input_ids_sha256") or token_digest(row["input_ids"])
    params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=limit, ignore_eos=fixed, seq_seed=0)
    rid = str(row["index"]) + "-" + str(time.monotonic_ns())
    mm = dict(image_bytes=[], image_sizes=[]) if engine.multi_modal_processor is not None else None
    first = finish = reason = None
    output = []
    runner_obj = None
    with allow_cuda_sync(), torch.inference_mode():
        torch.cuda.synchronize()
        torch.distributed.barrier()
        meter.start()
        start = time.perf_counter()
        if arm != FULL_LABEL:
            runner_obj = DirectPrefill(
                runner,
                profile,
                bank,
                docs,
                len(ids),
                arm,
                tokens=ids,
                window=window,
                head=row.get("online_head"),
                score_start=row.get("score_start"),
                complete_consumer=row.get("complete_consumer", True),
                release_after_final_selection=row.get("release_after_final_selection", True),
                release_layer_temporaries=row.get("release_layer_temporaries", True),
            )
            runner_obj.prepare_keys()
        with closing(GraphReplayMeter(runner)) as graphs, (runner_obj.installed() if runner_obj else nullcontext()):
            seq = engine.add_request(
                user_id="redknot-direct",
                request_id=rid,
                sampling_params=params,
                prompt_token_ids=ids,
                multi_modal_data=mm,
            )
            if seq is None or seq.num_cached_tokens:
                raise RuntimeError("Paired controls require newly admitted prompts.")
            input_adapter = engine.multi_modal_processor
            if input_adapter is not None:
                while input_adapter.has_pending():
                    input_adapter.fetch()
                    if input_adapter.has_pending():
                        time.sleep(0.001)
            while True:
                active = port.has_unfinished()
                events = port.advance(active)
                now = time.perf_counter()
                for event in events:
                    if event["request_id"] != rid or finish is not None:
                        raise RuntimeError("Unexpected scheduler output.")
                    output.append(event["token_id"])
                    if first is None:
                        first = now
                    if event["finished"]:
                        reason, finish = event["finish_reason"], now
                if not active:
                    break
            graph_evidence = graphs.snapshot()
        torch.cuda.synchronize()
        end = time.perf_counter()
        hw = meter.finish()
        if finish is None or fixed and (len(output) != limit or reason != "length"):
            raise RuntimeError("Incomplete generation.")
        masks = [m.tolist() for m in runner_obj.masks] if runner_obj else []
        supplement = (
            runner_obj.consumer_receipt(masks[-1])
            if runner_obj is not None and runner_obj.complete_consumer
            else None
        )
        return dict(
            consumer_supplement=supplement,
            index=row["index"],
            input_sha256=input_sha,
            input_tokens=len(ids),
            keep_pct=runner_obj.selector.keep_pct if runner_obj else FULL_LABEL,
            output_ids=output,
            stop=reason,
            ttft_s=first - start,
            completion_s=finish - start,
            drained_s=end - start,
            hardware=hw,
            masks=[dict(rows=len(m), sha256=token_digest(m)) for m in masks],
            output_sha256=token_digest(output),
            graphs=graph_evidence,
            before_head_sha256=token_digest(runner_obj.selector.before_head.tolist()) if runner_obj else None,
        )


def _percentile(values, pct):
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def aggregate_hardware(waves):
    """Report GPU percentages per device and summed, directional NVLink bandwidth per host."""
    samples = [rank["hardware"] for wave in waves for rank in wave["ranks"]]
    out = {
        "device_hbm_peak_gib": max(s["device_used_peak_sampled_bytes"] for s in samples) / 2**30,
        "torch_allocated_peak_gib": max(s["torch_peak_allocated_bytes"] for s in samples) / 2**30,
    }
    for key in ("sm_active", "graphics_busy", "dram"):
        values = [(s.get("gpm") or {}).get(key, {}).get("value") for s in samples]
        available = [v for v in values if v is not None]
        out[key + "_mean_percent"] = mean(available) if available else None
        out[key + "_valid_samples"] = len(available)
    busy = out["graphics_busy_mean_percent"]
    out["graphics_idle_mean_percent"] = 100 - busy if busy is not None else None
    scales = {"MiB/s": 2**20 / 1e9, "MB/s": 1e-3, "GiB/s": 2**30 / 1e9, "GB/s": 1.0}
    for key in ("nvlink_rx", "nvlink_tx"):
        totals = []
        for wave in waves:
            metrics = [(r["hardware"].get("gpm") or {}).get(key, {}) for r in wave["ranks"]]
            if all(m.get("unit") in scales and m.get("value") is not None for m in metrics):
                totals.append(sum(m["value"] * scales[m["unit"]] for m in metrics))
        out[key + "_node_mean_gb_per_s"] = mean(totals) if totals else None
        out[key + "_valid_waves"] = len(totals)
    return out


def _target_ranks(wave):
    targets = wave.get("targets")
    if not targets:
        return wave["ranks"]
    wanted = set(targets)
    picked = []
    seen = set()
    for rank in wave["ranks"]:
        idx = rank["index"]
        if idx in wanted and idx not in seen:
            seen.add(idx)
            picked.append(rank)
    return picked


def summarize(waves):
    groups = defaultdict(list)
    for wave in waves:
        if wave["rep"] >= 0:
            groups[wave["group"], wave["limit"], wave["keep_pct"]].append(wave)
    result = []
    for (name, n, arm), measured in groups.items():
        reqs = [r for w in measured for r in w["ranks"]]
        walls = [max(r["drained_s"] for r in w["ranks"]) for w in measured]
        ttfts = [r["ttft_s"] for r in reqs]
        full = groups.get((name, n, FULL_LABEL), [])
        full_reqs = [r for wave in full for r in wave["ranks"]]
        full_walls = [max(r["drained_s"] for r in w["ranks"]) for w in full]
        cold = measured[0].get("cold_all_s") if arm != FULL_LABEL else None
        delta = median(full_walls) - median(walls) if full else None
        qps = len(reqs) / sum(walls)
        scored = [r for w in measured for r in _target_ranks(w)]
        ruler_recalls = [
            r["quality"]["ruler"]["part_recall"]
            for r in scored
            if isinstance(r.get("quality"), dict) and "ruler" in r["quality"]
        ]
        qa_scores = [
            r["quality"]["qa_score"]
            for r in scored
            if isinstance(r.get("quality"), dict) and "qa_score" in r["quality"]
        ]
        entry = dict(
            group=name,
            n=n,
            keep_pct=arm,
            waves=len(measured),
            requests=len(reqs),
            ttft_p50_s=median(ttfts),
            ttft_p95_s=_percentile(ttfts, 95),
            wall_p50_s=median(walls),
            wall_p95_s=_percentile(walls, 95),
            qps=qps,
            ttft_speedup=median(r["ttft_s"] for r in full_reqs) / median(ttfts) if full else None,
            wall_speedup=median(full_walls) / median(walls) if full else None,
            qps_speedup=qps / (len(full_reqs) / sum(full_walls)) if full else None,
            cold_build_and_bind_s=cold,
            break_even_waves=math.ceil(cold / delta) if cold and delta and delta > 0 else None,
            hardware=aggregate_hardware(measured),
        )
        if ruler_recalls:
            entry["ruler_string_match_all"] = round(mean(ruler_recalls) * 100.0, 2)
        if qa_scores:
            entry["qa_score_mean"] = round(mean(qa_scores), 2)
        result.append(entry)
    return result


def format_summary_table(rows):
    if not rows:
        return "No measured waves."
    lines = ["group | n | keep_pct | ttft_p50_s | ttft_x | wall_p50_s | wall_x | hbm_gib | score"]
    lines.append("--- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---")
    for r in rows:
        ttft_x = f"{r['ttft_speedup']:.2f}x" if r["ttft_speedup"] is not None else "-"
        wall_x = f"{r['wall_speedup']:.2f}x" if r["wall_speedup"] is not None else "-"
        score = "-"
        if "ruler_string_match_all" in r:
            score = f"RULER {r['ruler_string_match_all']:.2f}"
        elif "qa_score_mean" in r:
            score = f"QA {r['qa_score_mean']:.2f}"
        lines.append(
            f"{r['group']} | {r['n']} | {r['keep_pct']} | {r['ttft_p50_s']:.3f} | {ttft_x} | "
            f"{r['wall_p50_s']:.3f} | {wall_x} | {r['hardware']['device_hbm_peak_gib']:.2f} | {score}"
        )
    return "\n".join(lines)


def main(args):
    keep_pct_override = (
        parse_keep_pct_list(args.keep_pct, allow_empty=not args.skip_full) if args.keep_pct is not None else None
    )
    window_override = parse_span_window(args.span_window)
    if args.online_head is not None and args.online_head < 0:
        raise ValueError("--online-head must be >= 0.")
    if args.stage_capacity < 128 or args.stage_capacity % 128:
        raise ValueError("--stage-capacity must be a positive multiple of 128.")
    spec = json.loads(args.cases.read_text())
    selected_groups = [g for g in spec["groups"] if not args.group or g["name"] in args.group]
    if not selected_groups:
        raise ValueError("No matching groups in --cases.")
    group_arms = {}
    for group in selected_groups:
        rows_preview = [load_case(args.cases.parent / f) for f in group["records"]]
        has_docs = all(bool(r.get("documents")) for r in rows_preview)
        group_arms[group["name"]] = resolve_group_arms(
            group,
            keep_pct_override=keep_pct_override,
            skip_full=args.skip_full,
            has_documents=has_docs,
        )
    evaluator = None
    if args.evaluator_cache:
        from .quality import load_longbench_evaluator

        evaluator = load_longbench_evaluator(args.evaluator_cache)
    llm, engine, runner, profile, rank, world = init(args)
    from tokenizers import Tokenizer
    import torch
    from .bank_store import BankStore, BoundBank, document_capture
    from .quality import evaluate
    from .telemetry import Meter

    args.output.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    checkpoint_id = resolve_checkpoint_id(spec, args.model)
    seen = []
    try:
        for group in selected_groups:
            rows = [load_case(args.cases.parent / f) for f in group["records"]]
            if len(rows) != world or len({math.ceil(len(r["input_ids"]) / profile.front_chunk_tokens) for r in rows}) != 1:
                raise ValueError("Each wave needs one owner per rank, with equal front chunk counts.")
            arms = group_arms[group["name"]]
            hashes = [r.get("input_ids_sha256") or token_digest(r["input_ids"]) for r in rows]
            previous = [
                args.output / f"{group['name']}_{keep_pct_tag(arm)}_{n}_{rep}.json"
                for n in group["limits"]
                for rep in range(-int(group.get("warmup", 1)), int(group.get("repeats", 3)))
                for arm in arms
            ]
            if all(path.is_file() for path in previous):
                if rank == 0:
                    for path in previous:
                        receipt = json.loads(path.read_bytes())
                        if [r["input_sha256"] for r in receipt["ranks"]] != hashes:
                            raise ValueError(f"Resume input mismatch in {path.name}")
                        seen.append(receipt)
                continue
            head_value = args.online_head if args.online_head is not None else group.get("head")
            for row in rows:
                row["complete_consumer"] = args.complete_consumer
                row["release_after_final_selection"] = args.release_after_final_selection
                row["release_layer_temporaries"] = args.release_layer_temporaries
                if head_value is not None:
                    row["online_head"] = head_value
            bank_dir = args.bank / group["name"] if args.bank_per_group else args.bank
            precision = args.swa_precision or group.get("swa_precision", "int4")
            overlap = args.left_overlap if args.left_overlap is not None else group.get("left_overlap")
            store = BankStore(bank_dir, checkpoint_id, precision)
            layout, unique = bind_cases(rows, store, left_overlap=overlap)
            bank = None
            cold = None
            if any(arm != FULL_LABEL for arm in arms):
                torch.distributed.barrier()
                unique_new = sum(not (store.directory / (k + ".safetensors")).exists() for k in unique)
                start = time.perf_counter()
                for tokens, trim in unique.values():
                    store.build(tokens, trim, lambda v: document_capture(engine, v, profile.front_chunk_tokens))
                torch.cuda.synchronize()
                torch.distributed.barrier()
                built = time.perf_counter()
                payload = store.load(layout[rank], runner.model.model.embed_tokens.weight.device)
                bank = BoundBank(runner.model.model.layers, layout[rank], len(rows[rank]["input_ids"]), payload)
                torch.cuda.synchronize()
                torch.distributed.barrier()
                cost = time.perf_counter() - start
                cold = cost if unique_new == len(unique) else None
                bank_receipt = args.output / (group["name"] + "-bank.json")
                if rank == 0 and not bank_receipt.exists():
                    save(
                        bank_receipt,
                        dict(
                            unique=len(unique),
                            new=unique_new,
                            build_and_bind_s=cost,
                            build_s=built - start,
                            bind_s=cost - (built - start),
                            all_cold=cold is not None,
                            swa_precision=precision,
                            file_bytes=sum((store.directory / (k + ".safetensors")).stat().st_size for k in unique),
                        ),
                    )
            group_windows = {
                parse_keep_pct(k).normalized: tuple(v) for k, v in group.get("windows", {}).items()
            }
            meter = Meter()
            try:
                for n in group["limits"]:
                    for rep in range(-int(group.get("warmup", 1)), int(group.get("repeats", 3))):
                        offset = (rep + 1) % len(arms)
                        for arm in arms[offset:] + arms[:offset]:
                            receipt_path = args.output / f"{group['name']}_{keep_pct_tag(arm)}_{n}_{rep}.json"
                            if receipt_path.is_file():
                                receipt = json.loads(receipt_path.read_bytes())
                                if [r["input_sha256"] for r in receipt["ranks"]] != hashes:
                                    raise ValueError("Resume receipt has different inputs")
                                if rank == 0:
                                    seen.append(receipt)
                                continue
                            win = window_override if window_override is not None else group_windows.get(arm)
                            if win is None and group.get("preset") == "code":
                                win = (2, 6)
                            limit = n or args.max_model_len - len(rows[rank]["input_ids"]) - 16
                            r = one_wave(
                                engine,
                                runner,
                                profile,
                                bank,
                                layout[rank],
                                rows[rank],
                                arm,
                                limit,
                                group.get("fixed", False),
                                meter,
                                win,
                            )
                            if not group.get("fixed"):
                                r.update(evaluate(rows[rank], r, arm, tok, evaluator))
                            gathered = [None] * world
                            torch.distributed.all_gather_object(gathered, r)
                            if rank == 0:
                                wave = dict(
                                    group=group["name"],
                                    targets=group.get("targets"),
                                    rep=rep,
                                    keep_pct=arm,
                                    limit=n,
                                    ranks=gathered,
                                    cold_all_s=cold,
                                )
                                save(receipt_path, wave)
                                seen.append(wave)
            finally:
                meter.close()
                if bank is not None:
                    del bank, payload
        if rank == 0:
            measurements = summarize(seen)
            save(
                args.output / "summary.json",
                dict(
                    profile=asdict(profile),
                    stage_capacity=args.stage_capacity,
                    measurements=measurements,
                    direct_prefill_sha256=hashlib.sha256(
                        Path(__file__).with_name("direct_prefill.py").read_bytes()
                    ).hexdigest(),
                ),
            )
            print(format_summary_table(measurements), flush=True)
    finally:
        llm.shutdown() if hasattr(llm, "shutdown") else llm.llm_engine.close()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--keep-pct",
        help="Comma-separated incremental stage keep percentages (e.g. '9+3', '12+4+4', '20'); overrides cases.json.",
    )
    p.add_argument("--skip-full", action="store_true", help="Skip the dense full-prefill baseline.")
    p.add_argument(
        "--span-window",
        help="Override C2 smoothing window as 'LEFT,RIGHT' (e.g. '2,6' for dense code, '0,0' to disable).",
    )
    p.add_argument(
        "--online-head",
        type=int,
        help="Override per-document online chunk-head refresh width (default: 64 <96K, 128 >=96K).",
    )
    p.add_argument(
        "--left-overlap",
        type=int,
        choices=(0, 256, 512),
        help="Capture overlap trimmed after offline encoding for contiguous single-document chunks.",
    )
    p.add_argument("--swa-precision", choices=("int4", "bf16"), help="Offline SWA bank storage precision (default: int4).")
    p.add_argument("--front-chunk", type=int)
    p.add_argument(
        "--stage-capacity",
        type=int,
        default=65536,
        help="Native per-rank token capacity for a complete sparse stage.",
    )
    p.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--memory-fraction", type=float, default=0.60)
    p.add_argument("--max-model-len", type=int, default=270336)
    p.add_argument(
        "--complete-consumer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ensure YoCo's trailing 140 consumer rows are included after final ranking (default: enabled).",
    )
    p.add_argument(
        "--release-layer-temporaries",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Release consumed per-layer attention scratch before MoE and unused promotion history (default: enabled).",
    )
    p.add_argument(
        "--release-after-final-selection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Discard dense L2 frames and index keys after final sparse selection (default: enabled).",
    )
    p.add_argument("--bank-per-group", action="store_true", help="Build a separate cold bank for each group.")
    p.add_argument("--group", action="append")
    p.add_argument(
        "--evaluator-cache",
        type=Path,
        help="Optional cache directory for LongBench QA scoring via test/longbench21/scoring.py.",
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
