"""Paired single-host EP4/EP8 benchmark runner with one live request on every expert rank."""
import argparse
from collections import defaultdict
from contextlib import closing, nullcontext
from dataclasses import asdict
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import tempfile
import time
from .bank_store import CAPTURE_SCHEMA_VERSION, converge_rank_errors, token_digest
from .device_backend import synchronize
from .hardware_profile import (
    check_stage_capacity,
    default_max_model_len,
    resolve_execution_config,
)
from .prepare_public_cases import resolve_model_checkpoint_id
from .selector import (
    DEFAULT_KEEP_PCT,
    DEFAULT_SPAN_WINDOW,
    FULL_LABEL,
    HEAD128_THRESHOLD,
    SPAN_THRESHOLD,
    Document,
    keep_pct_tag,
    parse_keep_pct,
    parse_keep_pct_list,
)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_case(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def verified_row_digests(rows):
    """Recompute prompt token digests from actual input_ids and reject any stale manifest digest."""
    hashes = []
    for row in rows:
        actual = token_digest(row["input_ids"])
        expected = row.get("input_ids_sha256")
        if expected is not None and actual != expected:
            raise ValueError(f"Prompt digest mismatch for {row['index']}.")
        hashes.append(actual)
    return hashes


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
    return resolve_model_checkpoint_id(model_path)


def package_code_digests():
    """Return per-file SHA-256 provenance metadata for redknot_direct (not part of run_fingerprint)."""
    root = Path(__file__).resolve().parent
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        for p in sorted(root.rglob("*.py"))
    }


def resolve_arm_execution_params(group, rows, arms, *, window_override=None, online_head_override=None):
    """Resolve effective smoothing windows and online heads once for both fingerprinting and execution."""
    group_windows = {
        parse_keep_pct(k).normalized: tuple(int(x) for x in v)
        for k, v in group.get("windows", {}).items()
    }
    head_override = online_head_override if online_head_override is not None else group.get("head")
    effective_heads = []
    for row in rows:
        length = len(row["input_ids"])
        if head_override is not None:
            effective_heads.append(int(head_override))
        elif row.get("online_head") is not None:
            effective_heads.append(int(row["online_head"]))
        else:
            effective_heads.append(128 if length >= HEAD128_THRESHOLD else 64)

    raw_windows = {}
    effective_windows = {}
    for arm in arms:
        if arm == FULL_LABEL:
            raw_windows[arm] = None
            effective_windows[arm] = None
            continue
        win = window_override if window_override is not None else group_windows.get(arm)
        if win is None and group.get("preset") == "code":
            win = (2, 6)
        raw_windows[arm] = win
        effective_windows[arm] = [
            list(win)
            if win is not None
            else (list(DEFAULT_SPAN_WINDOW) if len(row["input_ids"]) >= SPAN_THRESHOLD else [0, 0])
            for row in rows
        ]
    return dict(
        raw_windows=raw_windows,
        effective_windows=effective_windows,
        head_override=head_override,
        effective_heads=effective_heads,
    )


def compute_documents_digest(rows, layout):
    payload = [
        [(d.key, d.start, d.end) for d in docs]
        for docs in layout
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def compute_run_fingerprint(
    *,
    backend,
    checkpoint_id,
    world_size,
    front_chunk_tokens,
    stage_capacity,
    bank_residency,
    arm,
    swa_precision,
    left_overlap,
    effective_windows,
    effective_heads,
    fixed,
    max_model_len,
    documents_digest,
    complete_consumer,
    release_layer_temporaries,
    release_after_final_selection,
):
    """Hash all execution-affecting parameters for one (group, arm) so resume never accepts stale runs."""
    payload = dict(
        schema=2,
        backend=backend,
        checkpoint_id=checkpoint_id,
        world_size=int(world_size),
        front_chunk_tokens=int(front_chunk_tokens),
        stage_capacity=int(stage_capacity),
        bank_residency=bank_residency,
        decode_profile="dspark",
        mtp_tokens=5,
        batch_invariant=1,
        arm=arm,
        swa_precision=swa_precision,
        left_overlap=left_overlap,
        effective_windows=effective_windows,
        effective_heads=list(effective_heads),
        fixed=bool(fixed),
        max_model_len=int(max_model_len),
        documents_digest=documents_digest,
        complete_consumer=bool(complete_consumer),
        release_layer_temporaries=bool(release_layer_temporaries),
        release_after_final_selection=bool(release_after_final_selection),
        capture_version=CAPTURE_SCHEMA_VERSION,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _load_and_validate_receipt(
    path,
    *,
    expected_hashes,
    expected_arm,
    expected_limit,
    expected_rep,
    expected_fp,
    rows,
    tok,
    evaluator,
    fixed,
):
    """Single receipt validator shared by full-group skip and partial-wave resume.

    Always re-evaluates quality on cached output_ids when not fixed so updated references,
    rubrics, or evaluators never reuse stale scores.
    """
    receipt = json.loads(path.read_bytes())
    observed_hashes = [r.get("input_sha256") for r in receipt.get("ranks", ())]
    if observed_hashes != expected_hashes:
        raise ValueError(f"Resume input mismatch in {path.name}.")
    if (
        receipt.get("keep_pct") != expected_arm
        or receipt.get("limit") != expected_limit
        or receipt.get("rep") != expected_rep
    ):
        raise ValueError(
            f"Resume wave identity mismatch in {path.name}: "
            f"got ({receipt.get('keep_pct')}, {receipt.get('limit')}, {receipt.get('rep')}), "
            f"expected ({expected_arm}, {expected_limit}, {expected_rep})."
        )
    if receipt.get("run_fingerprint") != expected_fp:
        raise ValueError(
            f"Resume execution fingerprint mismatch in {path.name} "
            f"(cached={receipt.get('run_fingerprint')!r}, current={expected_fp!r}). "
            "Use a new --output directory or remove stale receipts."
        )
    if not fixed and tok is not None:
        from .quality import evaluate

        for row, rank_rec in zip(rows, receipt["ranks"]):
            rank_rec.update(evaluate(row, rank_rec, expected_arm, tok, evaluator))
    return receipt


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


def _locate_examples_dir():
    candidates = [
        Path(os.environ["DEEPINFER_EXAMPLES_DIR"]) if os.environ.get("DEEPINFER_EXAMPLES_DIR") else None,
        Path(__file__).resolve().parent.parent / "examples",
        Path("/opt/deepinfer/examples"),
        Path("/opt/deepinfer-source/examples"),
    ]
    for candidate in candidates:
        if candidate is not None and (candidate / "_config.py").is_file():
            return candidate
    return candidates[1]


def _call_setup_common_env(fn, **kwargs):
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def init(args, lanes=1, *, max_prompt_len=None, max_model_len=None, preflight_groups=None):
    examples_dir = _locate_examples_dir()
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    if os.path.exists("/dev/davinci_manager"):
        os.environ.setdefault("DEEPINFER_ACCELERATOR", "ascend")
    os.environ.setdefault("DEEPINFER_OWN_RENDEZVOUS", "1")
    if os.environ["DEEPINFER_OWN_RENDEZVOUS"] == "1":
        # Override TORCHELASTIC_USE_AGENT_STORE=True injected by torch.distributed.run --standalone.
        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = "False"
    from _config import create_llm, get_actual_num_gpus, setup_common_env, setup_cuda_visible_devices
    # Keep a built /opt/deepinfer checkout ahead of an unbuilt /opt/deepinfer-source tree.
    if Path("/opt/deepinfer/deepinfer").is_dir():
        sys.path = [p for p in sys.path if p != "/opt/deepinfer-source"]
        if "/opt/deepinfer" in sys.path:
            sys.path.remove("/opt/deepinfer")
        sys.path.insert(0, "/opt/deepinfer")
    from .hardware_profile import HardwareProfile
    from .runtime.decode_profile import DecodeProfile

    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != int(os.environ["LOCAL_WORLD_SIZE"]):
        raise ValueError("Run the single-host EP4 or EP8 protocol.")
    # Bind device visibility before importing deepinfer/torch on Ascend ACL.
    setup_cuda_visible_devices(rank, 1, get_actual_num_gpus())
    decode = DecodeProfile("dspark")
    env = decode.environment()
    env.update(DEEPINFER_NUM_STATE_SLOTS_RATIO="2", DEEPINFER_LOGGING_INTERVAL_STEP="0")
    _call_setup_common_env(
        setup_common_env,
        model_name=args.model,
        sampler_force_topk=1024,
        set_override_experts=False,
        enable_eplb=False,
    )
    os.environ.update(env)
    # Import deepinfer before HardwareProfile.detect() imports torch so PlatformNPU sets
    # PYTORCH_NPU_ALLOC_CONF and torch_npu hooks prior to ACL context initialization.
    import deepinfer  # noqa: F401

    residency = None if getattr(args, "bank_residency", "auto") == "auto" else args.bank_residency
    profile = HardwareProfile.detect(world, args.front_chunk, args.offload, residency=residency)
    exec_cfg = resolve_execution_config(
        profile=profile,
        length=max_prompt_len,
        front_chunk=args.front_chunk,
        stage_capacity=args.stage_capacity,
        memory_fraction=args.memory_fraction,
        bank_residency=getattr(args, "bank_residency", "auto"),
    )
    if preflight_groups:
        for group_name, rows, arms, head_value in preflight_groups:
            check_stage_capacity(
                group_name,
                rows,
                arms,
                exec_cfg.stage_capacity,
                online_head=head_value,
                complete_consumer=args.complete_consumer,
            )
    if profile.backend == "cuda" and profile.architecture == (9, 0) and world == 8 and exec_cfg.stage_capacity > 8192:
        from .h200_dispatch import install_sm90_prefill_dispatch

        install_sm90_prefill_dispatch()
    resolved_max_model_len = (
        max_model_len
        if max_model_len is not None
        else (
            args.max_model_len
            if args.max_model_len is not None
            else default_max_model_len(max_prompt_len or 262144)
        )
    )
    with stage_buffer_context(exec_cfg.front_chunk_tokens, exec_cfg.stage_capacity):
        llm = create_llm(
            args.model,
            rank,
            ep_size=world,
            cp_size=1,
            data_parallel_size=world,
            env=env,
            max_num_batched_tokens=exec_cfg.front_chunk_tokens,
            max_model_len=resolved_max_model_len,
            max_num_seqs=lanes,
            gpu_memory_utilization=exec_cfg.memory_fraction,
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
    return llm, engine, runner, profile, exec_cfg, resolved_max_model_len, rank, world


def bind_cases(rows, store, *, left_overlap=None, cases_path=None):
    """Bind prompt documents to bank keys with strict cross-source isolation.

    Never infers same-source continuity from prompt coordinate adjacency alone.
    Legacy cases.json files without source_id/source_offset are accepted when no overlap
    is requested, and raise an explicit migration error when overlap or positive left_trim
    is requested on adjacent documents lacking source provenance.
    """
    source_file = str(cases_path) if cases_path is not None else "<cases.json>"
    result, unique = [], {}
    for row in rows:
        ids = row["input_ids"]
        expected_sha = row.get("input_ids_sha256")
        if expected_sha is not None and token_digest(ids) != expected_sha:
            raise ValueError(f"Prompt digest mismatch for {row['index']}.")
        docs = []
        source_start = 0
        prev_raw = None
        for doc_idx, d in enumerate(row["documents"]):
            a, z = d["input_start"], d["input_end"]
            trim = d.get("left_trim", 0)
            if type(trim) is not int or trim < 0:
                raise ValueError(f"Invalid left_trim={trim!r}; expected non-negative integer.")
            cur_src = d.get("source_id")
            cur_off = d.get("source_offset")
            if cur_src is not None and cur_off is None:
                raise ValueError(
                    f"Case {row['index']} document {doc_idx} ({a}:{z}) in {source_file} has source_id={cur_src!r} "
                    "without integer source_offset to verify continuity."
                )
            if cur_off is not None and (type(cur_off) is not int or cur_off < 0):
                raise ValueError(f"Invalid source_offset={cur_off!r}; expected non-negative integer.")
            explicit_same = d.get("same_source") is True
            contiguous_prompt = prev_raw is not None and docs[-1].end == a
            has_cur_provenance = (cur_src is not None and cur_off is not None) or explicit_same
            has_prev_provenance = (
                prev_raw is not None
                and prev_raw.get("source_id") is not None
                and prev_raw.get("source_offset") is not None
            )
            same_source = False
            if explicit_same:
                if not contiguous_prompt:
                    raise ValueError(
                        "Conflicting document metadata: same_source=True requires a contiguous preceding document."
                    )
                prev_src = prev_raw.get("source_id")
                prev_off = prev_raw.get("source_offset")
                if cur_src is not None and prev_src is not None and cur_src != prev_src:
                    raise ValueError(
                        f"Conflicting document metadata: same_source=True with distinct source_id ({prev_src!r} vs {cur_src!r})."
                    )
                if cur_off is not None and prev_off is not None:
                    if prev_off + (prev_raw["input_end"] - prev_raw["input_start"]) != cur_off:
                        raise ValueError(
                            "Conflicting document metadata: same_source=True with non-contiguous source_offset."
                        )
                same_source = True
            elif contiguous_prompt and has_cur_provenance and has_prev_provenance:
                prev_src = prev_raw.get("source_id")
                prev_off = prev_raw.get("source_offset")
                same_source = (
                    cur_src == prev_src
                    and prev_off + (prev_raw["input_end"] - prev_raw["input_start"]) == cur_off
                )

            if left_overlap is not None:
                if left_overlap not in (0, 256, 512):
                    raise ValueError("Unsupported capture overlap.")
                if left_overlap > 0 and contiguous_prompt and not explicit_same and not (
                    has_cur_provenance and has_prev_provenance
                ):
                    raise ValueError(
                        f"Legacy cases manifest {source_file} case {row['index']} document {doc_idx} [{a}:{z}) "
                        f"requests left_overlap={left_overlap} across adjacent spans without source provenance. "
                        "Regenerate with prepare_public_cases (cases_schema_version>=2), add matching "
                        "'source_id' and 'source_offset' (or 'same_source': true) to contiguous same-source "
                        "documents, or run with --left-overlap 0."
                    )
                # Only borrow left overlap within the same logical source document.
                trim = min(left_overlap, a - source_start) if same_source else 0
            elif trim > 0:
                if contiguous_prompt and not explicit_same and not (has_cur_provenance and has_prev_provenance):
                    raise ValueError(
                        f"Legacy cases manifest {source_file} case {row['index']} document {doc_idx} [{a}:{z}) "
                        f"specifies left_trim={trim} without source provenance. "
                        "Add matching 'source_id' and 'source_offset' (or 'same_source': true) to contiguous "
                        "same-source documents, or set left_trim=0."
                    )
                if not same_source or a - trim < source_start:
                    raise ValueError(
                        "Non-zero left_trim cannot cross into an unrelated or non-contiguous preceding document."
                    )
            if not same_source:
                source_start = a
            if not 0 <= a - trim <= a < z <= len(ids):
                raise ValueError("Invalid document coordinates.")
            tokens = ids[a - trim : z]
            if "document_id" in d and token_digest(ids[a:z]) != d["document_id"]:
                raise ValueError("Document digest mismatch.")
            key = store.key(tokens, trim)
            docs.append(Document(key, a, z))
            unique.setdefault(key, (tokens, trim))
            prev_raw = d
        result.append(docs)
    return result, unique


def load_and_bind_bank(
    store,
    layers,
    docs,
    length,
    device,
    *,
    residency,
    dist_mod,
    rank,
    group_name,
    sync_fn=None,
    bound_bank_cls=None,
):
    """Load bank tensors, construct BoundBank, and synchronize under collective error convergence."""
    if bound_bank_cls is None:
        from .bank_store import BoundBank as bound_bank_cls

    payload = None
    bank = None
    local_err = None
    try:
        payload = store.load(docs, device, residency=residency)
        bank = bound_bank_cls(layers, docs, length, payload)
        if sync_fn is not None:
            sync_fn()
    except Exception as exc:
        local_err = (type(exc).__name__, str(exc))
    group = bool(dist_mod is not None and dist_mod.is_initialized())
    converge_rank_errors(
        dist_mod,
        group,
        rank,
        local_err,
        f"Bank load/bind failed for group {group_name!r}",
    )
    if group:
        dist_mod.barrier()
    return payload, bank


def one_wave(engine, runner, profile, bank, docs, row, arm, limit, fixed, meter, window, *, input_sha=None):
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.utils import allow_cuda_sync
    import numpy as np
    import torch
    from .direct_prefill import DirectPrefill
    from .runtime.decode_profile import GraphReplayMeter
    from .runtime.engine_bridge import NativeEnginePort

    port = NativeEnginePort(engine)
    ids = np.asarray(row["input_ids"], dtype=np.int32)
    verified_sha = input_sha if input_sha is not None else token_digest(row["input_ids"])
    params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=limit, ignore_eos=fixed, seq_seed=0)
    rid = str(row["index"]) + "-" + str(time.monotonic_ns())
    mm = dict(image_bytes=[], image_sizes=[]) if engine.multi_modal_processor is not None else None
    first = finish = reason = None
    output = []
    runner_obj = None
    with allow_cuda_sync(), torch.inference_mode():
        synchronize(torch)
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
        synchronize(torch)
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
            input_sha256=verified_sha,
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
    """Report device HBM peaks and (when available) NVML GPM metrics."""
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


def _load_tokenizer(model_path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(model_path) / "tokenizer.json"))


def main(args):
    keep_pct_override = (
        parse_keep_pct_list(args.keep_pct, allow_empty=not args.skip_full) if args.keep_pct is not None else None
    )
    window_override = parse_span_window(args.span_window)
    if args.online_head is not None and args.online_head < 0:
        raise ValueError("--online-head must be >= 0.")
    if args.stage_capacity is not None and (args.stage_capacity < 128 or args.stage_capacity % 128):
        raise ValueError("--stage-capacity must be a positive multiple of 128.")
    if args.warmup is not None and args.warmup < 0:
        raise ValueError("--warmup must be >= 0.")
    if args.repeats is not None and args.repeats < 1:
        raise ValueError("--repeats must be >= 1.")
    spec = json.loads(args.cases.read_text())
    selected_groups = [g for g in spec["groups"] if not args.group or g["name"] in args.group]
    if not selected_groups:
        raise ValueError("No matching groups in --cases.")
    group_rows = {}
    group_hashes = {}
    group_arms = {}
    preflight_groups = []
    max_prompt_len = 0
    for group in selected_groups:
        rows_preview = [load_case(args.cases.parent / f) for f in group["records"]]
        # Always recompute actual input token digests before checking any cached receipts.
        group_hashes[group["name"]] = verified_row_digests(rows_preview)
        group_rows[group["name"]] = rows_preview
        max_prompt_len = max(max_prompt_len, *(len(r["input_ids"]) for r in rows_preview))
        has_docs = all(bool(r.get("documents")) for r in rows_preview)
        arms = resolve_group_arms(
            group,
            keep_pct_override=keep_pct_override,
            skip_full=args.skip_full,
            has_documents=has_docs,
        )
        group_arms[group["name"]] = arms
        head_value = args.online_head if args.online_head is not None else group.get("head")
        preflight_groups.append((group["name"], rows_preview, arms, head_value))
    evaluator = None
    if args.evaluator_cache:
        from .quality import load_longbench_evaluator

        evaluator = load_longbench_evaluator(args.evaluator_cache)
    max_model_len = args.max_model_len if args.max_model_len is not None else default_max_model_len(max_prompt_len)
    llm, engine, runner, profile, exec_cfg, max_model_len, rank, world = init(
        args,
        max_prompt_len=max_prompt_len,
        max_model_len=max_model_len,
        preflight_groups=preflight_groups,
    )
    import torch
    from .bank_store import BankStore, BoundBank, document_capture
    from .quality import evaluate
    from .telemetry import Meter

    args.output.mkdir(parents=True, exist_ok=True)
    tok = _load_tokenizer(args.model)
    checkpoint_id = resolve_checkpoint_id(spec, args.model)
    code_digests = package_code_digests()
    seen = []
    try:
        for group in selected_groups:
            rows = group_rows[group["name"]]
            hashes = group_hashes[group["name"]]
            if (
                len(rows) != world
                or len({math.ceil(len(r["input_ids"]) / exec_cfg.front_chunk_tokens) for r in rows}) != 1
            ):
                raise ValueError("Each wave needs one owner per rank, with equal front chunk counts.")
            arms = group_arms[group["name"]]
            warmup = args.warmup if args.warmup is not None else int(group.get("warmup", 1))
            repeats = args.repeats if args.repeats is not None else int(group.get("repeats", 3))
            fixed = args.fixed if args.fixed is not None else bool(group.get("fixed", False))
            arm_params = resolve_arm_execution_params(
                group,
                rows,
                arms,
                window_override=window_override,
                online_head_override=args.online_head,
            )
            head_value = arm_params["head_override"]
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
            layout, unique = bind_cases(rows, store, left_overlap=overlap, cases_path=args.cases)
            docs_digest = compute_documents_digest(rows, layout)
            arm_fingerprints = {
                arm: compute_run_fingerprint(
                    backend=exec_cfg.backend,
                    checkpoint_id=checkpoint_id,
                    world_size=world,
                    front_chunk_tokens=exec_cfg.front_chunk_tokens,
                    stage_capacity=exec_cfg.stage_capacity,
                    bank_residency=exec_cfg.bank_residency,
                    arm=arm,
                    swa_precision=precision,
                    left_overlap=overlap,
                    effective_windows=arm_params["effective_windows"][arm],
                    effective_heads=arm_params["effective_heads"],
                    fixed=fixed,
                    max_model_len=max_model_len,
                    documents_digest=docs_digest,
                    complete_consumer=args.complete_consumer,
                    release_layer_temporaries=args.release_layer_temporaries,
                    release_after_final_selection=args.release_after_final_selection,
                )
                for arm in arms
            }
            expected_waves = [
                (args.output / f"{group['name']}_{keep_pct_tag(arm)}_{n}_{rep}.json", arm, n, rep)
                for n in group["limits"]
                for rep in range(-warmup, repeats)
                for arm in arms
            ]
            all_present = all(path.is_file() for path, _, _, _ in expected_waves)
            if torch.distributed.is_initialized():
                present_all = [False] * world
                torch.distributed.all_gather_object(present_all, all_present)
                all_present = all(present_all)
            if all_present:
                loaded_group = []
                resume_err = None
                try:
                    for path, arm, n, rep in expected_waves:
                        receipt = _load_and_validate_receipt(
                            path,
                            expected_hashes=hashes,
                            expected_arm=arm,
                            expected_limit=n,
                            expected_rep=rep,
                            expected_fp=arm_fingerprints[arm],
                            rows=rows,
                            tok=tok if rank == 0 else None,
                            evaluator=evaluator if rank == 0 else None,
                            fixed=fixed,
                        )
                        if rank == 0:
                            loaded_group.append(receipt)
                except Exception as exc:
                    resume_err = (type(exc).__name__, str(exc))
                converge_rank_errors(
                    torch.distributed,
                    torch.distributed.is_initialized(),
                    rank,
                    resume_err,
                    f"Resume validation failed for group {group['name']!r}",
                )
                if rank == 0:
                    seen.extend(loaded_group)
                continue
            payload = None
            bank = None
            cold = None
            if any(arm != FULL_LABEL for arm in arms):
                torch.distributed.barrier()
                unique_new = sum(not (store.directory / (k + ".safetensors")).exists() for k in unique)
                start = time.perf_counter()
                for tokens, trim in unique.values():
                    store.build(
                        tokens,
                        trim,
                        lambda v: document_capture(
                            engine,
                            v,
                            exec_cfg.front_chunk_tokens,
                            swa_precision=precision,
                        ),
                    )
                synchronize(torch)
                torch.distributed.barrier()
                built = time.perf_counter()
                payload, bank = load_and_bind_bank(
                    store,
                    runner.model.model.layers,
                    layout[rank],
                    len(rows[rank]["input_ids"]),
                    runner.model.model.embed_tokens.weight.device,
                    residency=exec_cfg.bank_residency,
                    dist_mod=torch.distributed,
                    rank=rank,
                    group_name=group["name"],
                    sync_fn=lambda: synchronize(torch),
                    bound_bank_cls=BoundBank,
                )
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
                            bank_residency=exec_cfg.bank_residency,
                            file_bytes=sum((store.directory / (k + ".safetensors")).stat().st_size for k in unique),
                        ),
                    )
            meter = Meter()
            try:
                for n in group["limits"]:
                    for rep in range(-warmup, repeats):
                        offset = (rep + 1) % len(arms)
                        for arm in arms[offset:] + arms[:offset]:
                            receipt_path = args.output / f"{group['name']}_{keep_pct_tag(arm)}_{n}_{rep}.json"
                            has_receipt = receipt_path.is_file()
                            if torch.distributed.is_initialized():
                                has_all = [False] * world
                                torch.distributed.all_gather_object(has_all, has_receipt)
                                has_receipt = all(has_all)
                            if has_receipt:
                                wave_err = None
                                receipt = None
                                try:
                                    receipt = _load_and_validate_receipt(
                                        receipt_path,
                                        expected_hashes=hashes,
                                        expected_arm=arm,
                                        expected_limit=n,
                                        expected_rep=rep,
                                        expected_fp=arm_fingerprints[arm],
                                        rows=rows,
                                        tok=tok if rank == 0 else None,
                                        evaluator=evaluator if rank == 0 else None,
                                        fixed=fixed,
                                    )
                                except Exception as exc:
                                    wave_err = (type(exc).__name__, str(exc))
                                converge_rank_errors(
                                    torch.distributed,
                                    torch.distributed.is_initialized(),
                                    rank,
                                    wave_err,
                                    f"Resume validation failed for {receipt_path.name}",
                                )
                                if rank == 0:
                                    seen.append(receipt)
                                continue
                            win = arm_params["raw_windows"][arm]
                            limit = n or max_model_len - len(rows[rank]["input_ids"]) - 16
                            r = one_wave(
                                engine,
                                runner,
                                profile,
                                bank,
                                layout[rank],
                                rows[rank],
                                arm,
                                limit,
                                fixed,
                                meter,
                                win,
                                input_sha=hashes[rank],
                            )
                            if not fixed:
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
                                    run_fingerprint=arm_fingerprints[arm],
                                    code_digests=code_digests,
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
                    execution_config=asdict(exec_cfg),
                    stage_capacity=exec_cfg.stage_capacity,
                    memory_fraction=exec_cfg.memory_fraction,
                    max_model_len=max_model_len,
                    bank_residency=exec_cfg.bank_residency,
                    measurements=measurements,
                    direct_prefill_sha256=hashlib.sha256(
                        Path(__file__).with_name("direct_prefill.py").read_bytes()
                    ).hexdigest(),
                    code_digests=code_digests,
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
    p.add_argument(
        "--bank-residency",
        choices=("auto", "host", "device"),
        default="auto",
        help="Where bound offline KV bank tensors reside ('auto': 'host' on Ascend 950DT, 'device' on CUDA).",
    )
    p.add_argument("--front-chunk", type=int)
    p.add_argument(
        "--stage-capacity",
        type=int,
        default=None,
        help="Native per-rank token capacity for a complete sparse stage (auto: 20480 on Ascend 950DT, 65536/106496 on CUDA).",
    )
    p.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--memory-fraction",
        type=float,
        default=None,
        help="Device memory fraction (auto: 0.90 on Ascend 950DT, 0.60 on CUDA).",
    )
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--warmup", type=int, default=None, help="Override warmup waves per group.")
    p.add_argument("--repeats", type=int, default=None, help="Override measured waves per group.")
    p.add_argument(
        "--fixed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override fixed-length decoding (ignore_eos) for timing sweeps.",
    )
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
