#!/usr/bin/env python3
"""DeepInfer OpenAI-Compatible Agent-Transparent RedKnot-MLA Gateway Entrypoint.

Exposes a standard `/v1/chat/completions` proxy that transparently intercepts arbitrary
multi-agent frameworks (OpenCode, Pi Agent, GPT-Researcher, Claude Code, AutoGen, etc.)
with ZERO agent code modifications:
  - Splits prompts into complete semantic units (files, documents, message blocks)
  - Computes content hashes and maps recurring cross-prefix units via HashMap registry
  - Offloads inactive KV units to local SSD with lookahead prefetching & TTL expiration

Example:
  python -m deepinfer.entrypoints.redknot_gateway \\
      --upstream http://127.0.0.1:18410/v1 \\
      --host 127.0.0.1 --port 18420 \\
      --model deepseek-v4.1-flash \\
      --ssd-cache-dir /data/temp/redknot_gateway_ssd
"""
from __future__ import annotations

import argparse
import signal
import sys
import time

from deepinfer.redknot.TransparentModule import TransparentMessageKVGateway


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DeepInfer RedKnot-MLA Agent-Transparent HTTP Gateway")
    ap.add_argument("--upstream", type=str, default="http://127.0.0.1:18410/v1", help="Upstream DeepInfer OpenAI URL")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18420)
    ap.add_argument("--model", type=str, default="deepseek-v4.1-flash")
    ap.add_argument("--ssd-cache-dir", type=str, default="/tmp/deepinfer_redknot_ssd")
    ap.add_argument("--min-unit-chars", type=int, default=2048)
    ap.add_argument("--ssd-idle-ttl-s", type=float, default=1800.0)
    ap.add_argument("--gc-interval-s", type=float, default=120.0)
    args = ap.parse_args(argv)

    gw = TransparentMessageKVGateway(
        upstream_url=args.upstream,
        model_name=args.model,
        ssd_cache_dir=args.ssd_cache_dir,
        min_unit_chars=args.min_unit_chars,
        ssd_idle_ttl_s=args.ssd_idle_ttl_s,
        gc_interval_s=args.gc_interval_s,
    )
    bound_port = gw.start(host=args.host, port=args.port)
    print(
        f"[DeepInfer/RedKnotGateway] Listening on http://{args.host}:{bound_port}/v1 "
        f"-> upstream={args.upstream} (ssd={args.ssd_cache_dir}, min_unit_chars={args.min_unit_chars})",
        flush=True,
    )

    stop = False

    def _handle_sig(_sig, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    try:
        while not stop:
            time.sleep(0.5)
    finally:
        gw.stop()
        print("[DeepInfer/RedKnotGateway] Stopped cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
