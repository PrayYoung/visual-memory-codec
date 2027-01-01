#!/usr/bin/env python3
"""Generate 4-panel publication figure for HL latent entropy coding results.

Strictly uses binary IEC units: 1 KiB = 1,024 B everywhere.
Outputs: results/hl_latent_n288/figure_hl_latent_n288.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results/hl_latent_n288/figure_hl_latent_n288.png"


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _curve(rows: list[dict], method: str, x_col: str = "stored_bytes_mean", y_col: str = "scene_qa_accuracy_mean"):
    sub = [r for r in rows if r["method_name"] == method]
    sub.sort(key=lambda r: float(r[x_col]))
    x = np.array([float(r[x_col]) / 1024.0 for r in sub], dtype=np.float64)
    y = np.array([float(r[y_col]) * 100.0 for r in sub], dtype=np.float64)
    lo = np.array([float(r["scene_qa_accuracy_ci95_low"]) * 100.0 for r in sub], dtype=np.float64) if sub and "scene_qa_accuracy_ci95_low" in sub[0] else None
    hi = np.array([float(r["scene_qa_accuracy_ci95_high"]) * 100.0 for r in sub], dtype=np.float64) if sub and "scene_qa_accuracy_ci95_high" in sub[0] else None
    return x, y, lo, hi, sub


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Color palette (colorblind-safe)
    c_hl = "#0F766E"       # deep teal (HL-rANS / HL-temporal)
    c_dct = "#2563EB"      # royal blue (baseline DCT-rANS)
    c_webp = "#D97706"     # amber (WebP)
    c_avif = "#9333EA"     # purple (AVIF feasible subset)
    c_rvq = "#DC2626"      # crimson (zero-decode RVQ-rANS)

    # ------------------------------------------------------------------
    # Panel A: Pure Lossless 4-bit SD-VAE Latent Compression (0.00 dB loss)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ll_val = _read_csv(REPO_ROOT / "results/hl_latent_n288/hl_lossless_4bit_benchmark.csv")
    ll_test = _read_csv(REPO_ROOT / "results/hl_latent_n288/lossless_4bit_test_n288.csv")

    methods_a = [
        ("raw_4bit", "Raw 4-bit"),
        ("zlib_9", "zlib-9"),
        ("hl_gen1_med_rans", "Gen1 MED\n(val)"),
        ("hl_gen2_xch_grad_rans", "Gen2 Xch\n(val)"),
        ("hl_gen3_evolved_ctx_rans", "Gen3 Ord\n(val)"),
        ("hl_gen4_temp_nc", "Gen4 Temp\n(N=288*)"),
    ]
    x_pos = np.arange(len(methods_a))
    w_bar = 0.36

    def _get_ll_pct(method: str, split_key: str) -> float:
        if method in ("raw_4bit", "zlib_9", "hl_gen4_temp_nc"):
            src = ll_test
        else:
            src = ll_val
        for r in src:
            if r["method"] == method and r["split"].startswith(split_key):
                return float(r["bytes_mean"])
        return 0.0

    # Express as % of raw 4-bit (100% = raw)
    vals_256 = [_get_ll_pct(m, "256px") / 2048.0 * 100.0 for m, _ in methods_a]
    vals_384 = [_get_ll_pct(m, "384px") / 4608.0 * 100.0 for m, _ in methods_a]

    b1 = ax.bar(x_pos - w_bar / 2, vals_256, width=w_bar, color="#14B8A6", edgecolor="white", label="256px (4×32×32, raw=2.0 KiB)")
    b2 = ax.bar(x_pos + w_bar / 2, vals_384, width=w_bar, color="#115E59", edgecolor="white", label="384px (4×48×48, raw=4.5 KiB)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, rotation=0)

    ax.axhline(vals_256[1], color="#64748B", ls="--", lw=0.8, alpha=0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in methods_a], fontsize=7.6)
    ax.set_ylim(55, 112)
    ax.set_ylabel("Size Relative to Raw 4-bit (%)")
    ax.set_title("A. Pure Lossless 4-bit SD-VAE Latents (0.00 dB loss)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    # Annotate exact % vs zlib-9 on Gen4 bars
    z256 = _get_ll_pct("zlib_9", "256px")
    g256 = _get_ll_pct("hl_gen4_temp_nc", "256px")
    z384 = _get_ll_pct("zlib_9", "384px")
    g384 = _get_ll_pct("hl_gen4_temp_nc", "384px")
    ax.text(
        0.02, 0.04,
        f"*Held-out N=288 bit-exact (576/576): vs zlib-9 "
        f"{(g256-z256)/z256*100:+.1f}% (256px), {(g384-z384)/z384*100:+.1f}% (384px)",
        transform=ax.transAxes, fontsize=7.1, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8),
    )

    # ------------------------------------------------------------------
    # Panel B: Canonical N=288 384px Rate-QA
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ng_384 = _read_csv(REPO_ROOT / "results/nextgen_n288/aggregate_384.csv")
    hl_384 = _read_csv(REPO_ROOT / "results/hl_latent_n288/aggregate_hl_n288_384.csv")
    bd_384 = json.loads((REPO_ROOT / "results/hl_latent_n288/bd_rate_hl_n288_384.json").read_text())

    for rows_src, mname, label, color, marker, ls in [
        (hl_384, "latent_hl_rans_384", "latent_hl_rans (ours, 384px)", c_hl, "o", "-"),
        (ng_384, "latent_dct_rans_384", "latent_dct_rans (384px)", c_dct, "s", "--"),
        (ng_384, "webp_psnr_fine_384", "webp_psnr_fine (384px)", c_webp, "^", "-."),
    ]:
        x, y, lo, hi, _ = _curve(rows_src, mname)
        ax.plot(x, y, label=label, color=color, marker=marker, ls=ls, lw=2.0, markersize=6)
        if lo is not None and hi is not None:
            ax.fill_between(x, lo, hi, color=color, alpha=0.10)

    # Reference raw oracle line if present
    raw_384 = [r for r in ng_384 if r["method_name"] == "original_raw_oracle_384"]
    if raw_384:
        oracle_qa = float(raw_384[0]["scene_qa_accuracy_mean"]) * 100.0
        ax.axhline(oracle_qa, color="#475569", ls=":", lw=1.2, label=f"Raw 384px Oracle ({oracle_qa:.1f}%)")

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Mean Stored Size (KiB, 1 KiB = 1,024 B)")
    ax.set_ylabel("QA Accuracy (%, 6-group, N=288 / 1,152 Qs)")
    ax.set_title("B. Canonical N=288 384px Track (Qwen2.5-VL-3B)")
    ax.set_ylim(28, 63)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    vs_dct384 = bd_384["latent_hl_rans_384__vs__latent_dct_rans_384"]
    vs_wp384 = bd_384["latent_hl_rans_384__vs__webp_psnr_fine_384"]
    ax.text(
        0.03, 0.95,
        f"vs dct_rans: PSNR BD-R {vs_dct384['psnr_bd_rate_pct']['bd_rate_pct']:+.1f}% "
        f"(+{vs_dct384['psnr_bd_quality_db']['bd_quality']:.2f} dB)\n"
        f"  QA BD-Q {vs_dct384['bd_quality']*100:+.2f} pp (no-cnt {vs_dct384['nocount_bd_quality']['bd_quality']*100:+.2f} pp)\n"
        f"vs WebP: QA BD-R {vs_wp384['bd_rate_pct']:+.1f}% ({vs_wp384['bd_quality']*100:+.2f} pp)*",
        transform=ax.transAxes, va="top", fontsize=7.2, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8),
    )

    # ------------------------------------------------------------------
    # Panel C: Canonical N=288 256px Rate-QA (+ AVIF ref + Zero-Decode RVQ)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ng_256 = _read_csv(REPO_ROOT / "results/nextgen_n288/aggregate_256.csv")
    zd_256 = _read_csv(REPO_ROOT / "results/zero_decode_n288/aggregate_n288_256.csv")
    hl_256 = _read_csv(REPO_ROOT / "results/hl_latent_n288/aggregate_hl_n288_256.csv")
    bd_256 = json.loads((REPO_ROOT / "results/hl_latent_n288/bd_rate_hl_n288_256.json").read_text())

    for rows_src, mname, label, color, marker, ls, fill in [
        (zd_256, "rvq_rans_k32_v2", "rvq_rans_k32_v2 (zero-decode)", c_rvq, "D", "-", False),
        (hl_256, "latent_hl_rans", "latent_hl_rans (ours, 256px)", c_hl, "o", "-", True),
        (ng_256, "latent_dct_rans", "latent_dct_rans (256px)", c_dct, "s", "--", False),
        (ng_256, "webp_psnr_fine", "webp_psnr_fine (256px)", c_webp, "^", "-.", False),
    ]:
        x, y, lo, hi, _ = _curve(rows_src, mname)
        ax.plot(x, y, label=label, color=color, marker=marker, ls=ls, lw=2.0, markersize=5.8)
        if fill and lo is not None and hi is not None:
            ax.fill_between(x, lo, hi, color=color, alpha=0.11)

    # AVIF feasible subset (open purple markers to show partial coverage)
    x_av, y_av, _, _, sub_av = _curve(zd_256, "avif_psnr_fine")
    ax.plot(x_av, y_av, label="avif_psnr_fine (n=161–284)", color=c_avif, marker="v", mfc="white", ls=":", lw=1.6, markersize=5.8)

    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    ax.set_xlabel("Mean Stored Size (KiB, 1 KiB = 1,024 B)")
    ax.set_ylabel("QA Accuracy (%, 6-group, N=288 / 1,152 Qs)")
    ax.set_title("C. Canonical N=288 256px Track (vs Zero-Decode RVQ)")
    ax.set_ylim(16, 68)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    vs_dct256 = bd_256["latent_hl_rans__vs__latent_dct_rans"]
    vs_wp256 = bd_256["latent_hl_rans__vs__webp_psnr_fine"]
    ax.text(
        0.03, 0.96,
        f"vs dct_rans: QA BD-R {vs_dct256['bd_rate_pct']:+.1f}% ({vs_dct256['bd_quality']*100:+.2f} pp)*\n"
        f"  PSNR BD-R {vs_dct256['psnr_bd_rate_pct']['bd_rate_pct']:+.1f}% (+{vs_dct256['psnr_bd_quality_db']['bd_quality']:.2f} dB)\n"
        f"vs WebP: QA BD-R {vs_wp256['bd_rate_pct']:+.1f}% ({vs_wp256['bd_quality']*100:+.2f} pp)*",
        transform=ax.transAxes, va="top", fontsize=7.1, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8),
    )

    # ------------------------------------------------------------------
    # Panel D: Video-NIAH 32f & 64f Streaming Episodic Memory
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    v32_base = _read_csv(REPO_ROOT / "results/zero_decode_n288/video_niah_32f_summary.csv")
    v32_hl = _read_csv(REPO_ROOT / "results/hl_latent_n288/video_niah_hl_32f_summary.csv")
    v64_base = _read_csv(REPO_ROOT / "results/zero_decode_n288/video_niah_64f_summary.csv")
    v64_hl = _read_csv(REPO_ROOT / "results/hl_latent_n288/video_niah_hl_64f_summary.csv")

    budgets_k = np.array([4.0, 8.0, 16.0])
    def _v_qa(rows_src: list[dict], method: str) -> list[float]:
        out = []
        for b in (4096, 8192, 16384):
            hits = [float(r["needle_qa_accuracy_mean"]) * 100.0 for r in rows_src if r["method_name"] == method and int(float(r["total_budget_bytes"])) == b]
            out.append(hits[0] if hits else float("nan"))
        return out

    # Grouped bar comparison at B=4, 8, 16 KiB across 32f (solid) and 64f (hatched)
    series_d = [
        ("latent_hl_temporal", "HL Temporal (ours)", c_hl, v32_hl, v64_hl),
        ("latent_dct_dedup", "DCT Dedup", c_dct, v32_base, v64_base),
        ("webp_dedup", "WebP Dedup", c_webp, v32_base, v64_base),
        ("neural_zero_decode_delta", "ZD Delta (VLM)", c_rvq, v32_base, v64_base),
    ]
    grp_x = np.arange(3)
    slot_w = 0.105
    for idx, (mname, label, col, r32, r64) in enumerate(series_d):
        y32 = _v_qa(r32, mname)
        y64 = _v_qa(r64, mname)
        off = (idx - 1.5) * (2 * slot_w + 0.015)
        ax.bar(grp_x + off - slot_w / 2, y32, width=slot_w, color=col, edgecolor="white", label=f"{label} (32f)")
        ax.bar(grp_x + off + slot_w / 2, y64, width=slot_w, color=col, alpha=0.58, hatch="//", edgecolor="white")

    # Compact custom legend separating method color and 32f/64f hatch
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=col, label=lbl) for _, lbl, col, _, _ in series_d]
    handles += [
        Patch(facecolor="#64748B", label="32f (solid)"),
        Patch(facecolor="#64748B", alpha=0.58, hatch="//", edgecolor="white", label="64f (hatched)"),
    ]
    ax.set_xticks(grp_x)
    ax.set_xticklabels(["4 KiB\n(128 / 64 B/f)", "8 KiB\n(256 / 128 B/f)", "16 KiB\n(512 / 256 B/f)"])
    ax.set_ylim(0, 66)
    ax.set_ylabel("Needle QA Accuracy (%, 16 streams)")
    ax.set_xlabel("Total Stream Memory Budget (KiB, 1 KiB = 1,024 B)")
    ax.set_title("D. Streaming Video-NIAH (32f & 64f, Identical Keyframes)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=handles, loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.suptitle(
        "Heuristic Learning Entropy Coding for SD-VAE Visual Memory (Zero Data Leakage, N=288 Canonical Eval)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    print(f"Saved figure -> {OUT_PATH}")


if __name__ == "__main__":
    main()
