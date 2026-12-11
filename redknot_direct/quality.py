"""Post-generation scoring executed outside timed request waves."""
import importlib.util
import json
from pathlib import Path
import posixpath
import re

_LB21_SCORING = None


def _load_lb21_scoring_module():
    global _LB21_SCORING
    if _LB21_SCORING is not None:
        return _LB21_SCORING
    path = Path(__file__).resolve().parent.parent / "test" / "longbench21" / "scoring.py"
    if not path.is_file():
        raise FileNotFoundError(f"LongBench scoring helper not found at {path}.")
    spec = importlib.util.spec_from_file_location("redknot_direct._lb21_scoring", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LB21_SCORING = module
    return module


def load_longbench_evaluator(cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return _load_lb21_scoring_module().load_evaluator(cache_dir)


def score_ruler_case(answer, references):
    """Score a decoded prediction against expected gold substrings (RULER string_match_all)."""
    if not references:
        raise ValueError("Each RULER case must have at least one gold answer.")
    prediction = answer.strip().lower()
    gold = [str(item).lower() for item in references]
    hits = [item in prediction for item in gold]
    words = re.findall(r"[^\W_]+", prediction, flags=re.UNICODE)
    return {
        "part_recall": sum(hits) / len(hits),
        "all_gold_present": all(hits),
        "strict_em": sorted(gold) == sorted(words),
        "ordered_em": gold == words,
    }


def first_difference(expected, observed):
    return next(
        (i for i, (x, y) in enumerate(zip(expected, observed), 1) if x != y),
        min(len(expected), len(observed)) + 1 if len(expected) != len(observed) else None,
    )


def evaluate(row, obs, keep_pct, tok, evaluator=None):
    ids = obs["output_ids"]
    answer_ids = ids
    answers = {}
    if row.get("thinking"):
        marker = tok.token_to_id("</think>")
        closed = marker in ids
        answer_ids = ids[ids.index(marker) + 1 :] if closed else []
        answers["thinking_closed"] = closed
        answers["thinking_tokens"] = ids.index(marker) if closed else len(ids)
    answer = tok.decode(answer_ids, skip_special_tokens=True).strip()
    gold = row.get("rubric")
    if gold:
        try:
            obj = json.loads(answer)
        except ValueError:
            obj = None
        valid = (
            isinstance(obj, dict)
            and isinstance(obj.get("file"), str)
            and isinstance(obj.get("symbol"), str)
            and isinstance(obj.get("points"), list)
            and all(isinstance(k, str) for k in obj["points"])
        )
        pred = obj if valid else {"file": "", "symbol": "", "points": []}
        points = {k.strip().split(".")[-1] for k in pred["points"] if k.strip()}
        keys = set(gold["keys"])
        file_hit = posixpath.normpath(pred["file"].strip()) == gold["path"]
        symbol_hit = pred["symbol"].strip() in gold["symbols"]
        denom = len(points) + len(keys)
        answers.update(
            valid_json=valid,
            file_hit=file_hit,
            symbol_hit=symbol_hit,
            joint_hit=file_hit and symbol_hit,
            points_f1=(2 * len(keys & points) / denom) if denom else 1.0,
        )
    elif row.get("objective_gold"):
        answers["ruler"] = score_ruler_case(answer, row["objective_gold"])
    elif evaluator is not None and row.get("references"):
        scoring = _load_lb21_scoring_module()
        classes = row.get("all_classes", row.get("original_raw_metadata", {}).get("all_classes"))
        answers["qa_score"] = (
            100.0 * scoring.per_question(evaluator, row["dataset"], answer, row["references"], classes)
            if answer
            else 0.0
        )
    expected = row.get("expected", {}).get(keep_pct, {})
    cmp = {}
    for k, actual in [
        ("output", obs["output_sha256"]),
        ("stop", obs["stop"]),
        ("initial", obs.get("before_head_sha256")),
        ("final", obs["masks"][-1]["sha256"] if obs["masks"] else None),
    ]:
        if k in expected:
            cmp[k + "_equal"] = expected[k] == actual
    if "middle" in expected and len(obs["masks"]) == 3:
        cmp["middle_equal"] = expected["middle"] == obs["masks"][1]["sha256"]
    if "output_ids" in expected:
        cmp["first_different_token_1based"] = first_difference(expected["output_ids"], ids)
    if "score" in expected and "qa_score" in answers:
        cmp["qa_delta"] = answers["qa_score"] - expected["score"]
    return dict(answer=answer, quality=answers, reference=cmp)
