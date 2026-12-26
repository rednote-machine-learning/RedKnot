"""Prepare deterministic byte-level BPE inputs for redknot_direct benchmarks.

Python 3.9+, standard library only; --model accepts the model directory or its
tokenizer.json. Pass --haystack noise for fully offline RULER generation, or
cache the public Paul Graham essay ZIP with --essay-archive.
"""
import argparse
import functools
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import string
import tempfile
import unicodedata
import urllib.request
import zipfile
from .selector import DEFAULT_BENCH_KEEP_PCTS, parse_keep_pct_list

ESSAY_URL = "https://codeload.github.com/gkamradt/LLMTest_NeedleInAHaystack/zip/021385d68d3202e37893e9d3cd29011c569abe30"
ESSAY_HASH = "156d5e8381b3db152189ae802aeeeb3ac1672cbefbd9b16ea8a3b4558423a02a"
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
CASES_SCHEMA_VERSION = 2


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _safetensors_shard_aux_fingerprint(path: Path):
    """Auxiliary shard fingerprint (size + safetensors header + 64 KiB boundary samples)."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        if size <= 131072:
            digest.update(handle.read())
        else:
            head = handle.read(65536)
            digest.update(head)
            if len(head) >= 8:
                header_len = int.from_bytes(head[:8], "little")
                if 0 < header_len <= min(64 * 1024 * 1024, size - 8) and 8 + header_len > len(head):
                    handle.seek(len(head))
                    remaining = 8 + header_len - len(head)
                    while remaining > 0:
                        chunk = handle.read(min(65536, remaining))
                        if not chunk:
                            break
                        digest.update(chunk)
                        remaining -= len(chunk)
            handle.seek(max(0, size - 65536))
            digest.update(handle.read(65536))
    return (path.name, size, digest.hexdigest())


def resolve_model_checkpoint_id(model_path):
    """Derive a checkpoint fingerprint preferring immutable metadata with auxiliary shard signatures."""
    path = Path(model_path).expanduser()
    if not path.is_dir():
        return sha(path.read_bytes()) if path.is_file() else str(model_path)
    parts = {}
    # Prefer immutable model metadata and index descriptors.
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json", "generation_config.json"):
        candidate = path / name
        if candidate.is_file():
            parts[name] = sha(candidate.read_bytes())
    # Record HuggingFace immutable snapshot commit hash when inside a snapshots/<rev> directory.
    resolved = path.resolve()
    if resolved.parent.name == "snapshots" and len(resolved.name) >= 7:
        parts["hf_snapshot_revision"] = resolved.name
    # Auxiliary shard header/boundary signatures distinguish mutated local weights.
    shards = sorted(
        _safetensors_shard_aux_fingerprint(p)
        for p in path.iterdir()
        if p.is_file() and p.suffix == ".safetensors"
    )
    if shards:
        parts["safetensors_shards_aux"] = shards
    if not parts:
        return str(resolved)
    return sha(encoded(parts))


@functools.lru_cache(None)
def category_ranges(category):
    ranges = []
    left = None
    for i in range(0x110001):
        match = i < 0x110000 and unicodedata.category(chr(i))[0] == category
        if match and left is None:
            left = i
        if not match and left is not None:
            ranges.append(re.escape(chr(left)) + ("-" + re.escape(chr(i - 1)) if i - 1 > left else ""))
            left = None
    return "".join(ranges)


class Tokenizer:
    def __init__(self, path):
        raw = path.read_bytes()
        self.identity = sha(raw)
        obj = json.loads(raw)
        model = obj["model"]
        if model["type"] != "BPE" or model.get("dropout") or obj.get("normalizer") not in (
            None,
            {"type": "Sequence", "normalizers": []},
        ):
            raise ValueError("Expected unnormalized deterministic byte-level BPE")
        self.vocab = model["vocab"]
        self.ranks = {tuple(m.split(" ") if isinstance(m, str) else m): i for i, m in enumerate(model["merges"])}
        direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        extra = [b for b in range(256) if b not in direct]
        self.bytes = {**{b: chr(b) for b in direct}, **{b: chr(256 + i) for i, b in enumerate(extra)}}
        self.added = {t["content"]: t["id"] for t in obj["added_tokens"]}
        self.inverse_vocab = {i: s for s, i in self.vocab.items()}
        self.inverse_added = {i: s for s, i in self.added.items()}
        self.inverse_bytes = {s: b for b, s in self.bytes.items()}
        if any(t.get("lstrip") or t.get("rstrip") or t.get("single_word") for t in obj["added_tokens"]):
            raise ValueError("Unsupported added-token normalization")
        self.special = (
            re.compile("(" + "|".join(re.escape(x) for x in sorted(self.added, key=len, reverse=True)) + ")")
            if self.added
            else None
        )
        parts = obj["pre_tokenizer"]["pretokenizers"]
        if parts[-1]["type"] != "ByteLevel" or parts[-1]["use_regex"] or parts[-1]["add_prefix_space"]:
            raise ValueError("Unsupported byte-level split profile")
        self.parts = []
        for part in parts[:-1]:
            if (part["type"], part["behavior"], part["invert"]) != ("Split", "Isolated", False):
                raise ValueError("Unsupported pretokenizer")
            pattern = part["pattern"]["Regex"]
            # A Unicode property is either an entire atom or inside a character class.
            if pattern.startswith(r"\p{N}"):
                pattern = pattern.replace(r"\p{N}", "[" + category_ranges("N") + "]")
            pattern = re.sub(r"\\p\{([LMPSN])\}", lambda m: category_ranges(m[1]), pattern)
            self.parts.append(re.compile("(" + pattern + ")"))

    @functools.lru_cache(maxsize=65536)
    def piece(self, text):
        symbols = [self.bytes[b] for b in text.encode()]
        while len(symbols) > 1:
            pair = min(zip(symbols, symbols[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            i = 0
            merged = []
            while i < len(symbols):
                if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return tuple(self.vocab[s] for s in symbols)

    def decode(self, ids):
        output = bytearray()
        for i in ids:
            if i in self.inverse_added:
                output.extend(self.inverse_added[i].encode())
            else:
                output.extend(self.inverse_bytes[c] for c in self.inverse_vocab[i])
        return output.decode("utf-8", errors="replace")

    def encode(self, text):
        chunks = self.special.split(text) if self.special else [text]
        ids = []
        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self.added:
                ids.append(self.added[chunk])
                continue
            parts = [chunk]
            for pattern in self.parts:
                parts = [segment for p in parts for segment in pattern.split(p) if segment]
            for part in parts:
                ids.extend(self.piece(part))
        return ids


def corpus(archive):
    if archive:
        source = archive
    else:
        with urllib.request.urlopen(ESSAY_URL, timeout=90) as response:
            source = io.BytesIO(response.read())
    with zipfile.ZipFile(source) as z:
        names = sorted(n for n in z.namelist() if "/PaulGrahamEssays/" in n and n.endswith(".txt"))
        digest = hashlib.sha256()
        texts = []
        for n in names:
            raw = z.read(n)
            digest.update(n.rsplit("/", 1)[1].encode() + b"\0" + raw + b"\0")
            texts.append(" ".join(raw.decode("utf-8-sig").split()))
    if digest.hexdigest() != ESSAY_HASH:
        raise ValueError("Public corpus digest differs")
    return texts


def doc_spans(start, end, ids, *, source_id=None):
    if end - start < 256:
        return []
    count = max(1, (end - start + 16383) // 16384)
    edges = [start + (end - start) * i // count for i in range(count + 1)]
    src = source_id or sha(encoded(ids[start:end]))
    return [
        dict(
            input_start=a,
            input_end=b,
            document_id=sha(encoded(ids[a:b])),
            source_id=src,
            source_offset=a - start,
        )
        for a, b in zip(edges, edges[1:])
    ]


def row(index, prefix, body, suffix, gold, kind):
    ids = prefix + body + suffix
    return dict(
        index=index,
        dataset=kind,
        input_ids=ids,
        input_tokens=len(ids),
        input_ids_sha256=sha(encoded(ids)),
        documents=doc_spans(len(prefix), len(prefix) + len(body), ids),
        references=[],
        objective_gold=gold,
    )


def ruler_cases(args, tok):
    essays = corpus(args.essay_archive) if args.haystack == "essay" else [NOISE]
    essay_ids = [t for text in essays for t in tok.encode("\n" + text + "\n")]
    noise = tok.encode(("\n" + NOISE) * 1024)
    adjectives = (
        "amber brisk cobalt coral crisp dusty faint gentle golden hazy ivory keen lilac "
        "lunar mellow misty pale quiet rustic silver steady swift violet vivid"
    ).split()
    nouns = (
        "atlas beacon bridge canal candle cedar compass crane delta dune fern harbor "
        "lantern maple meadow mirror orchid pebble planet raven ridge river stone willow"
    ).split()
    keys = [a + "-" + n for a in adjectives for n in nouns]
    for kind in ("niah_multikey_1", "variable_tracking"):
        for i in range(args.per_task):
            rng = random.Random(f"ruler-v1/{args.seed}/{kind}/{i}")
            if kind == "niah_multikey_1":
                terms = rng.sample(keys, 4)
                values = rng.sample(range(1000000, 10000000), 4)
                q = rng.randrange(4)
                prefix = "Read the following essays and remember the special magic numbers.\n"
                suffix = f"\nWhat is the special magic number for {terms[q]}? The special magic number for {terms[q]} is"
                facts = [f"\nOne of the special magic numbers for {term} is: {v}.\n" for term, v in zip(terms, values)]
                rng.shuffle(facts)
                depths = sorted(rng.sample([round(j * 100 / 39) / 100 for j in range(40)], 4))
                gold = [str(values[q])]
                background = essay_ids if args.haystack == "essay" else noise
            else:
                names = []
                while len(names) < 5:
                    name = "".join(rng.choices(string.ascii_uppercase, k=5))
                    if name not in names:
                        names.append(name)
                v = str(rng.randrange(10000, 99999))
                prefix = (
                    "Memorize the variable assignment chain. List all variables assigned the specified value.\n"
                    "Example: VAR ALP = 12345; VAR BEX = VAR ALP. For 12345 the answer is ALP, BEX.\n"
                )
                suffix = f"\nFind all variables assigned the value {v}. The five variables are:"
                facts = [f"\nVAR {names[0]} = {v}\n"] + [
                    f"\nVAR {b} = VAR {a}\n" for a, b in zip(names, names[1:])
                ]
                depths = sorted(rng.random() for _ in facts)
                gold = names
                background = noise
            head, tail = tok.encode(prefix), tok.encode(suffix)
            insertions = [tok.encode(f) for f in facts]
            n = args.length - len(head) - len(tail) - sum(map(len, insertions)) - 128
            if n < 512:
                raise ValueError("Requested prompt length is too short")
            bg = (background * ((n + len(background) - 1) // len(background)))[:n]
            stops = set(tok.encode(".") + tok.encode("\n"))
            body = []
            prev = 0
            for d, ins in zip(depths, insertions):
                idx = min(n, max(prev, round(n * d)))
                while idx < n and idx > 0 and bg[idx - 1] not in stops:
                    idx += 1
                body.extend(bg[prev:idx])
                body.extend(ins)
                prev = idx
            body.extend(bg[prev:])
            index = (710000 if kind == "niah_multikey_1" else 720000) + i
            context = tok.decode(body)
            natural = " The sky is blue. The grass is green."
            gap = args.length - len(tok.encode(prefix + context + suffix))
            if gap < 0:
                raise ValueError("Insufficient canonicalization reserve")
            n_sent = max(0, (gap - 12) // len(tok.encode(natural)))
            context += natural * n_sent
            gap = args.length - len(tok.encode(prefix + context + suffix))
            if gap < 0 or tok.encode(" A A") != tok.encode(" A") * 2 or len(tok.encode(" A")) != 1:
                raise ValueError("Unsupported exact length padding")
            text = prefix + context + " A" * gap + suffix
            ids = tok.encode(text)
            if len(ids) != args.length:
                gap += args.length - len(ids)
                text = prefix + context + " A" * gap + suffix
                ids = tok.encode(text)
            if len(ids) != args.length or tok.decode(ids) != text:
                raise ValueError("Canonical prompt mismatch")
            # The two guard tokens at each text boundary keep instructions and query online.
            left = len(head) + 2
            right = len(ids) - len(tail) - 2
            x = row(index, ids[:left], ids[left:right], ids[right:], gold, kind)
            x["prompt_text_sha256"] = sha(text.encode())
            yield kind, x


def customs(args, tok):
    index = 730000
    for path in args.files:
        if path.suffix.lower() == ".jsonl":
            items = (json.loads(v) for v in path.read_text().splitlines() if v.strip())
        else:
            items = [dict(text=path.read_text())]
        for item in items:
            text = item.get("context", item.get("text", item.get("input")))
            if not isinstance(text, str):
                raise ValueError("JSONL requires context, text or input")
            q = item.get("question", item.get("input", args.question) if "context" in item else args.question)
            gold = item.get("outputs", item.get("answers", item.get("answer", [])))
            if isinstance(gold, str):
                gold = [gold]
            if isinstance(gold, dict):
                gold = gold.get("text", [])
            body = tok.encode(text)
            suffix = tok.encode("\n" + q + "\nAnswer:")
            if len(body) + len(suffix) > args.length:
                raise ValueError("Custom input exceeds --length")
            yield "custom", row(index, [], body, suffix, gold, "custom")
            index += 1


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("ruler", "custom"), required=True)
    parser.add_argument("--length", type=int, default=131072)
    parser.add_argument("--per-task", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ep-size", type=int, choices=(4, 8), default=8)
    parser.add_argument(
        "--keep-pct",
        default=",".join(DEFAULT_BENCH_KEEP_PCTS),
        help="Comma-separated incremental keep percentages (default: '9+3,12+4+4').",
    )
    parser.add_argument("--skip-full", action="store_true", help="Exclude the dense full-prefill baseline.")
    parser.add_argument("--haystack", choices=("essay", "noise"), default="essay")
    parser.add_argument("--essay-archive", type=Path)
    parser.add_argument(
        "--checkpoint-id",
        help="Bank namespace key for the checkpoint. Defaults to an immutable metadata + shard fingerprint.",
    )
    parser.add_argument("--files", type=Path, nargs="*", default=[])
    parser.add_argument("--question", default="Summarize the document briefly.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.per_task < 1 or args.length < 1 or (args.mode == "custom" and not args.files):
        parser.error("Provide positive sizes and custom input files")
    try:
        keep_pcts = tuple(spec.normalized for spec in parse_keep_pct_list(args.keep_pct, allow_empty=not args.skip_full))
    except ValueError as exc:
        parser.error(str(exc))
    if args.skip_full and not keep_pcts:
        parser.error("Provide at least one --keep-pct entry or omit --skip-full")
    dst = args.output
    if dst.exists() and any(dst.iterdir()):
        parser.error("Output directory must be empty")
    dst.mkdir(exist_ok=True, parents=True)
    tok = Tokenizer(args.model / "tokenizer.json" if args.model.is_dir() else args.model)
    data = ruler_cases(args, tok) if args.mode == "ruler" else customs(args, tok)
    include_full = not args.skip_full
    groups = []
    manifest = []
    buckets = {}
    for kind, x in data:
        name = str(x["index"]) + ".json.gz"
        raw = gzip.compress(encoded(x), compresslevel=4, mtime=0)
        # Normalize gzip OS header byte across platforms.
        raw = raw[:9] + bytes([255]) + raw[10:]
        _atomic_write_bytes(dst / name, raw)
        manifest.append(
            dict(
                index=x["index"],
                task=kind,
                prompt_tokens=x["input_tokens"],
                input_sha256=x["input_ids_sha256"],
                blob_sha256=sha(raw),
                gold=x["objective_gold"],
            )
        )
        row_keep_pcts = keep_pcts if x["documents"] else ()
        if not include_full and not row_keep_pcts:
            raise ValueError(f"Case {x['index']} has no cacheable documents (>=256 tokens) and --skip-full is set.")
        # Keep equal front-chunk counts within each EP wave.
        bucket = (x["input_tokens"] - 1) // 8192
        buckets.setdefault((kind, row_keep_pcts, bucket), []).append((name, x["index"]))
    width = args.ep_size
    for (kind, row_keep_pcts, bucket), records in buckets.items():
        for offset in range(0, len(records), width):
            part = records[offset : offset + width]
            batch = [part[i % len(part)][0] for i in range(width)]
            limit = 128 if kind == "niah_multikey_1" else 64 if kind == "variable_tracking" else 128
            groups.append(
                dict(
                    name=f"{kind}-b{bucket}-{offset}",
                    records=batch,
                    targets=[i for _, i in part],
                    include_full=include_full,
                    keep_pcts=list(row_keep_pcts),
                    limits=[limit],
                    warmup=0,
                    repeats=1,
                    fixed=False,
                )
            )
    if not groups:
        raise ValueError("No inputs")
    checkpoint_id = args.checkpoint_id or resolve_model_checkpoint_id(args.model)
    cases_bytes = encoded(
        dict(
            cases_schema_version=CASES_SCHEMA_VERSION,
            checkpoint_id=checkpoint_id,
            groups=groups,
        )
    )
    _atomic_write_bytes(dst / "cases.json", cases_bytes)
    _atomic_write_bytes(
        dst / "manifest.json",
        encoded(
            dict(
                cases_schema_version=CASES_SCHEMA_VERSION,
                mode=args.mode,
                seed=args.seed,
                ep_size=width,
                include_full=include_full,
                keep_pcts=list(keep_pcts),
                checkpoint_id=checkpoint_id,
                tokenizer_sha256=tok.identity,
                corpus_mode=args.haystack if args.mode == "ruler" else None,
                corpus_sha256=(ESSAY_HASH if args.haystack == "essay" else sha(NOISE.encode()))
                if args.mode == "ruler"
                else None,
                rows=manifest,
                cases_sha256=sha(cases_bytes),
            )
        ),
    )
    print(f"{len(manifest)} cases, {len(groups)} EP{width} groups")


if __name__ == "__main__":
    main()
