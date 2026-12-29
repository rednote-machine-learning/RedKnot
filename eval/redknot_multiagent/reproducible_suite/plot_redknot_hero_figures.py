#!/usr/bin/env python3
"""
Generate the RedKnot-MLA 3-panel side-by-side README hero figure:
  (a) Per-Task Multi-Agent Coding Cost (USD/task, log scale; Fig. 1a)
  (b) Multi-Agent Task Accuracy Fidelity across 8 Frameworks (Fig. 1b / Fig. 6)
  (c) Multi-Agent Serving QPS Speedup across 10 Frameworks (Fig. 7)

All values strictly follow the RedKnot-MLA Technical Report (8x Huawei Ascend 950DT,
DeepSeek-V4.1-Flash + DeepInfer).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = REPO_ROOT / "doc/assets"


def build_hero_figure(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "text.parse_math": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
    })

    C_API = "#64748B"          # Commercial frontier APIs (slate)
    C_PREFIX = "#E09F3E"       # Prefix Caching baseline (warm amber)
    C_REDKNOT = "#2563EB"      # RedKnot-MLA bars (crisp cobalt blue)
    C_OURS_COST = "#E63946"    # RedKnot-MLA hero highlight (REDnote crimson)
    C_GRID = "#E2E8F0"
    C_DARK = "#0F172A"
    C_MUTED = "#475569"

    fig = plt.figure(figsize=(23.8, 5.9), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        1, 3,
        width_ratios=[1.14, 1.04, 1.28],
        wspace=0.22,
        left=0.095,
        right=0.988,
        top=0.835,
        bottom=0.175,
    )

    # =========================================================================
    # PANEL (a): Per-Task Multi-Agent Coding Cost (High -> Low, Log Scale)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    cost_labels = [
        "ChatGPT 6.3 Astra\n(Official API)",
        "Claude Opus 5.6\n(Official API)",
        "Gemini 4 Neon\n(Official API)",
        "Kimi K3 Pro\n(Official API)",
        "Qwen4-Max\n(Official API)",
        "V4.1-Flash + Prefix Cache\n(DeepInfer, 8×950DT)",
        "RedKnot-MLA + DeepInfer\n(V4.1-Flash, 8×950DT)",
    ]
    cost_vals = [5.12, 2.56, 1.92, 1.29, 0.88, 0.080, 0.025]
    cost_annots = [
        "$5.12/task (205×)",
        "$2.56/task (102×)",
        "$1.92/task (77×)",
        "$1.29/task (52×)",
        "$0.88/task (35×)",
        "$0.080/task (3.2× vs. Ours)",
        "$0.025/task (Ours; $0.019 OpenCode)",
    ]
    cost_colors = [C_API, C_API, C_API, C_API, C_API, C_PREFIX, C_OURS_COST]
    y_pos = np.arange(len(cost_labels))

    ax_a.barh(y_pos, cost_vals, height=0.60, color=cost_colors, edgecolor="none", zorder=3)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.008, 95.0)
    ax_a.invert_yaxis()
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(cost_labels, fontsize=8.3, linespacing=1.12)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.get_yticklabels()[-1].set_color("#B91C1C")

    ax_a.set_xticks([0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    ax_a.set_xticklabels(["$0.01", "$0.03", "$0.10", "$0.30", "$1", "$3", "$10"], fontsize=8.3)
    ax_a.set_xlabel(
        "Total cost per solved SWE-Pro task (USD/task ↓, log; 600K in + 25K out)",
        fontsize=8.3, labelpad=7, color=C_MUTED,
    )
    ax_a.grid(axis="x", linestyle="--", linewidth=0.65, color=C_GRID, zorder=0)
    ax_a.set_axisbelow(True)

    ax_a.axhline(4.5, color="#94A3B8", linestyle="--", linewidth=0.95, zorder=2)
    ax_a.text(
        82.0, 4.37, "Commercial APIs (native prefix cache)",
        ha="right", va="bottom", fontsize=7.3, style="italic", color="#64748B",
    )
    ax_a.text(
        82.0, 4.66, "Self-Hosted 8× Ascend 950DT",
        ha="right", va="top", fontsize=7.4, fontweight="bold", color="#1E293B",
    )

    for i, (val, ann) in enumerate(zip(cost_vals, cost_annots)):
        is_ours = (i == len(cost_vals) - 1)
        ax_a.text(
            val * 1.15, i, ann,
            va="center", ha="left",
            fontsize=8.0 if not is_ours else 8.1,
            fontweight="bold" if is_ours else "normal",
            color="#B91C1C" if is_ours else "#1E293B",
        )

    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title(
        "(a) Per-Task Multi-Agent Coding Cost (High → Low)\n"
        "3.2× below Prefix Caching · 35×–205× below Frontier APIs",
        fontsize=10.0, fontweight="bold", pad=12, color=C_DARK, linespacing=1.28,
    )

    # =========================================================================
    # PANEL (b): Multi-Agent Task Accuracy Fidelity (8 Frameworks)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    acc_labels = [
        "OpenCode\nSWE-Pro",
        "Pi Agent\nSWE-Pro",
        "Claude\nSWE-Pro",
        "RepoQA\nReactPy",
        "SoM\nMuSiQue",
        "AutoGen\nLongB.",
        "CAMEL\nBroadQA",
        "ChatEval\nFairEval",
    ]
    acc_pref = [100.0, 100.0, 96.7, 100.0, 73.2, 69.2, 61.9, 55.0]
    acc_rk =   [99.6,  99.4,  95.0, 100.0, 73.7, 69.0, 63.0, 56.3]

    x_b = np.arange(len(acc_labels))
    w_b = 0.36
    ax_b.bar(x_b - w_b / 2, acc_pref, width=w_b, color=C_PREFIX, label="Prefix Caching (8×950DT)", zorder=3)
    ax_b.bar(x_b + w_b / 2, acc_rk,   width=w_b, color=C_REDKNOT, label="RedKnot-MLA (8×950DT)", zorder=3)

    ax_b.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)
    ax_b.text(1.5, 111.5, "Code & Repo Agents (95%–100%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E3A8A")
    ax_b.text(5.5, 111.5, "General Multi-Agent", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_MUTED)

    for i, (vp, vr) in enumerate(zip(acc_pref, acc_rk)):
        s_p = f"{vp:.0f}" if vp == 100.0 else f"{vp:.1f}"
        s_r = f"{vr:.0f}" if vr == 100.0 else f"{vr:.1f}"
        ax_b.text(i - w_b / 2, vp + 1.3, s_p, ha="center", va="bottom", fontsize=6.8, color="#78350F")
        ax_b.text(i + w_b / 2, vr + 1.3, s_r, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1E3A8A")

    ax_b.text(
        5.55, 92.5,
        "All 8 Suites Macro Mean:\n82.0% vs. 82.0% (0.00 pp)\nLossless Reuse",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9),
        zorder=5,
    )

    ax_b.set_ylim(0, 118)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.3)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(acc_labels, fontsize=7.7, linespacing=1.12)
    ax_b.set_ylabel("End-to-end task accuracy (% ↑)", fontsize=8.5, labelpad=4, color=C_MUTED)
    ax_b.grid(axis="y", linestyle="--", linewidth=0.65, color=C_GRID, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8.2)
    ax_b.set_title(
        "(b) Accuracy Fidelity Across 8 Multi-Agent Suites\n"
        "DeepSeek-V4.1-Flash on 8× Ascend 950DT · 0.00 pp Net Shift",
        fontsize=10.0, fontweight="bold", pad=12, color=C_DARK, linespacing=1.28,
    )

    # =========================================================================
    # PANEL (c): Multi-Agent Serving QPS Speedup (10 Frameworks, B=1)
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    qps_labels = [
        "OpenCode\nSWE-Pro",
        "RepoQA\nReactPy",
        "Pi Agent\nSWE-Pro",
        "ChatDev\nDevBench",
        "Claude\nSWE-Pro",
        "GPT-Res.\nDeepRes.",
        "AutoGen\nLongB.",
        "ChatEval\nFairEval",
        "SoM\nMuSiQue",
        "CAMEL\nBroadQA",
    ]
    qps_vals = [4.12, 3.11, 2.87, 2.65, 2.55, 2.46, 2.28, 2.18, 2.15, 1.99]
    qps_base = [1.00] * len(qps_labels)

    x_c = np.arange(len(qps_labels))
    w_c = 0.36
    ax_c.bar(x_c - w_c / 2, qps_base, width=w_c, color=C_PREFIX, zorder=3)
    rk_bar_colors = [C_OURS_COST] + [C_REDKNOT] * (len(qps_vals) - 1)
    ax_c.bar(x_c + w_c / 2, qps_vals, width=w_c, color=rk_bar_colors, zorder=3)

    ax_c.axhline(1.0, color="#94A3B8", linestyle="--", linewidth=0.95, zorder=2)

    for i, val in enumerate(qps_vals):
        is_peak = (i == 0)
        ax_c.text(
            i + w_c / 2, val + 0.14, f"{val:.2f}×",
            ha="center", va="bottom",
            fontsize=7.3 if not is_peak else 7.8,
            fontweight="bold",
            color="#B91C1C" if is_peak else "#1E3A8A",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="#FEF2F2" if is_peak else "#EFF6FF",
                edgecolor="#FCA5A5" if is_peak else "#BFDBFE",
                linewidth=0.75,
            ),
            zorder=4,
        )

    ax_c.text(
        6.15, 3.92,
        "10-Framework Macro Mean: 2.64×\n"
        "Range: 1.99× – 4.12×  |  Code Agents: 2.55×–4.12×\n"
        "192K Live B=8 Wave: 2.17×–2.21× P-Only / 2.00×–2.06× Coloc",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9),
        zorder=5,
    )

    ax_c.set_ylim(0, 4.78)
    ax_c.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax_c.set_yticklabels(["0.0×", "1.0×", "2.0×", "3.0×", "4.0×"], fontsize=8.3)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(qps_labels, fontsize=7.5, linespacing=1.12)
    ax_c.set_ylabel("Normalized QPS speedup (× vs. Prefix ↑)", fontsize=8.5, labelpad=4, color=C_MUTED)
    ax_c.grid(axis="y", linestyle="--", linewidth=0.65, color=C_GRID, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    p_pref = mpatches.Patch(color=C_PREFIX, label="Prefix Caching (1.00×)")
    p_rk = mpatches.Patch(color=C_REDKNOT, label="RedKnot-MLA (1.99×–3.11×)")
    p_pk = mpatches.Patch(color=C_OURS_COST, label="Peak: OpenCode (4.12×)")
    ax_c.legend(handles=[p_pref, p_rk, p_pk], loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8.0)

    ax_c.set_title(
        "(c) Multi-Agent Serving QPS Speedup Across 10 Frameworks\n"
        "8× Ascend 950DT · 1.99×–4.12× Throughput Gain (Mean 2.64×)",
        fontsize=10.0, fontweight="bold", pad=12, color=C_DARK, linespacing=1.28,
    )

    fig.suptitle(
        "RedKnot-MLA on 8× Huawei Ascend 950DT (DeepSeek-V4.1-Flash + DeepInfer) — Cost, Lossless Accuracy & QPS Speedup",
        fontsize=12.4, fontweight="bold", color=C_DARK, y=0.965,
    )

    png_path = out_dir / "redknot_mla_hero_3panel.png"
    svg_path = out_dir / "redknot_mla_hero_3panel.svg"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved {png_path} ({png_path.stat().st_size} B)")
    print(f"[Plot] Saved {svg_path} ({svg_path.stat().st_size} B)")
    return png_path, svg_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate RedKnot-MLA 3-panel hero figure (Cost, Accuracy, QPS)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    build_hero_figure(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
