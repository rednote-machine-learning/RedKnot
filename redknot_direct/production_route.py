"""Construct homogeneous EP waves for a deterministic token-length offload policy."""
import argparse
import json
from pathlib import Path


def route_plan(plan, samples, threshold):
    """Preserve each original owner rank. Padding peers in a split wave do not score."""
    by_file = {row["owner_file"]: row for row in samples}
    output = {"resident": [], "pooled_offload": []}
    for group in plan["groups"]:
        rows = [by_file[name] for name in group["records"]]
        for mode, offload in [("resident", False), ("pooled_offload", True)]:
            slots = [i for i, row in enumerate(rows) if (row["executed_tokens"] > threshold) == offload]
            if not slots:
                continue
            keep = {rows[i]["index"] for i in slots}
            records = [name if i in slots else group["records"][slots[0]] for i, name in enumerate(group["records"])]
            targets = [i for i in group["targets"] if i in keep]
            routed = dict(group, records=records, targets=targets, warmup=int(not output[mode]))
            output[mode].append(routed)
    return {mode: dict(plan, groups=groups) for mode, groups in output.items() if groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offload-above-tokens", type=int, default=450560)
    args = parser.parse_args()
    result = route_plan(
        json.loads(args.cases.read_bytes()),
        json.loads(args.index.read_bytes()),
        args.offload_above_tokens,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for mode, value in result.items():
        (args.output_dir / (mode + ".json")).write_text(json.dumps(value))


if __name__ == "__main__":
    main()
