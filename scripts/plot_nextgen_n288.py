#!/usr/bin/env python3
"""Generate publication-quality 3-panel rate-QA figure for canonical N=288 results."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_agg(path: Path) -> dict[str, list[dict]]:
    by_m: dict[str, list[dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("stored_bytes_mean") in (None, "") or r.get("scene_qa_accuracy_mean") in (None, ""):
                continue
            by_m[r["method_name"]].append({
                "budget": int(float(r["budget_bytes"])),
                "bytes": float(r["stored_bytes_mean"]),
                "qa": float(r["scene_qa_accuracy_mean"]),
                "lo": float(r["scene_qa_accuracy_ci95_low"]),
                "hi": float(r["scene_qa_accuracy_ci95_high"]),
            })
    for m in by_m:
        by_m[m].sort(key=lambda x: x["budget"])
    return by_m


def _plot_curve(ax, pts: list[dict], label: str, color: str, marker: str, ls: str = "-", lw: float = 2.0, alpha: float = 0.95) -> None:
    xs = [p["bytes"] for p in pts]
    ys = [p["qa"] for p in pts]
    ylo = [p["qa"] - p["lo"] for p in pts]
    yhi = [p["hi"] - p["qa"] for p in pts]
    ax.errorbar(
        xs, ys, yerr=[ylo, yhi],
        label=label, color=color, marker=marker, linestyle=ls,
        linewidth=lw, markersize=5.6, capsize=2.8, alpha=alpha,
        elinewidth=1.1,
    )


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    n288_dir = repo / "results/nextgen_n288"
    smol_dir = repo / "results/nextgen_n288_smolvlm"
    p1_dir = repo / "results/formal_benchmark/canonical_n288"

    p1 = load_agg(p1_dir / "aggregate_metrics.csv")
    agg256 = load_agg(n288_dir / "aggregate_256.csv")
    agg384 = load_agg(n288_dir / "aggregate_384.csv")
    agg_smol = load_agg(smol_dir / "aggregate_384.csv")
    bd256 = json.loads((n288_dir / "bd_rate_256.json").read_text(encoding="utf-8"))
    bd384 = json.loads((n288_dir / "bd_rate_384.json").read_text(encoding="utf-8"))
    bd_smol = json.loads((smol_dir / "bd_rate_384.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.6,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.6, 5.2), dpi=220, sharey=True)
    fig.patch.set_facecolor("white")

    # Panel A: 256px (Qwen2.5-VL-3B, canonical N=288)
    _plot_curve(ax1, p1["visual_latent_memory"], "Legacy latent (Paper 1)", "#94a3b8", "s", ls="--", lw=1.6)
    _plot_curve(ax1, p1["webp"], "WebP lex (Paper 1)", "#64748b", "v", ls=":", lw=1.6)
    _plot_curve(ax1, agg256["webp_psnr_fine"], "WebP PSNR-fine (anchor)", "#1f2937", "o", ls="-", lw=2.0)
    _plot_curve(ax1, agg256["latent_dct_rans"], "SD-VAE DCT-rANS", "#0f766e", "D", ls="-", lw=2.3)
    _plot_curve(ax1, agg256["latent_rwht_e8"], "SD-VAE RWHT-E8", "#d97706", "^", ls="-", lw=2.0)

    ora256 = agg256["original_raw_oracle"][0]["qa"]
    ax1.axhline(ora256, color="#475569", linestyle="--", linewidth=1.2, alpha=0.8)
    ax1.text(8800, ora256 + 0.008, f"256px oracle ({ora256:.3f})", fontsize=8.0, color="#334155", ha="right")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([256, 512, 1024, 2048, 4096, 8192])
    ax1.set_xticklabels(["256 B", "512 B", "1 KiB", "2 KiB", "4 KiB", "8 KiB"])
    ax1.set_xlim(150, 9600)
    ax1.set_ylim(0.11, 0.62)
    ax1.set_xlabel("Actual mean stored bytes (log2 scale)")
    ax1.set_ylabel("GQA Scene-QA accuracy")
    ax1.set_title("A. 256×256 — Qwen2.5-VL-3B (N=288)")
    ax1.grid(True, which="major", linestyle=":", alpha=0.45)

    dct_bd = bd256["latent_dct_rans"]
    e8_bd = bd256["latent_rwht_e8"]
    box256 = (
        f"BD-Rate vs WebP PSNR-fine:\n"
        f"  DCT-rANS: {dct_bd['bd_rate_pct']:+.1f}% [{dct_bd['bd_rate_ci95_low']:+.1f}, {dct_bd['bd_rate_ci95_high']:+.1f}]\n"
        f"  RWHT-E8:  {e8_bd['bd_rate_pct']:+.1f}% [{e8_bd['bd_rate_ci95_low']:+.1f}, {e8_bd['bd_rate_ci95_high']:+.1f}]"
    )
    ax1.text(
        0.97, 0.04, box256, transform=ax1.transAxes,
        ha="right", va="bottom", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0")

    # Panel B: 384px (Qwen2.5-VL-3B, canonical N=288)
    _plot_curve(ax2, agg384["webp_psnr_fine_384"], "WebP PSNR-fine 384px (anchor)", "#1f2937", "o", ls="-", lw=2.1)
    _plot_curve(ax2, agg384["latent_dct_rans_384"], "SD-VAE DCT-rANS 384px", "#0f766e", "D", ls="-", lw=2.4)

    ora384 = agg384["original_raw_oracle_384"][0]["qa"]
    ax2.axhline(ora384, color="#475569", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(920, ora384 + 0.008, f"384px oracle ({ora384:.3f})", fontsize=8.0, color="#334155")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1024, 2048, 4096, 8192])
    ax2.set_xticklabels(["1 KiB", "2 KiB", "4 KiB", "8 KiB"])
    ax2.set_xlim(850, 9600)
    ax2.set_xlabel("Actual mean stored bytes (log2 scale)")
    ax2.set_title("B. 384×384 — Qwen2.5-VL-3B (N=288)")
    ax2.grid(True, which="major", linestyle=":", alpha=0.45)

    d384 = bd384["latent_dct_rans_384"]
    box384 = (
        f"DCT-rANS vs WebP PSNR-fine:\n"
        f"  BD-Rate:    {d384['bd_rate_pct']:+.1f}% [{d384['bd_rate_ci95_low']:+.1f}, {d384['bd_rate_ci95_high']:+.1f}]\n"
        f"  BD-Quality: {d384['bd_quality']:+.3f} [{d384['bd_quality_ci95_low']:+.3f}, {d384['bd_quality_ci95_high']:+.3f}]"
    )
    ax2.text(
        0.97, 0.04, box384, transform=ax2.transAxes,
        ha="right", va="bottom", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0")

    # Panel C: 384px Cross-Family Judge (SmolVLM-Instruct, canonical N=288)
    _plot_curve(ax3, agg_smol["webp_psnr_fine_384"], "WebP PSNR-fine 384px (anchor)", "#1f2937", "o", ls="-", lw=2.1)
    _plot_curve(ax3, agg_smol["latent_dct_rans_384"], "SD-VAE DCT-rANS 384px", "#0f766e", "D", ls="-", lw=2.4)

    ora_s = agg_smol["original_raw_oracle_384"][0]["qa"]
    ax3.axhline(ora_s, color="#475569", linestyle="--", linewidth=1.2, alpha=0.8)
    ax3.text(920, ora_s + 0.008, f"SmolVLM oracle ({ora_s:.3f})", fontsize=8.0, color="#334155")

    ax3.set_xscale("log", base=2)
    ax3.set_xticks([1024, 2048, 4096, 8192])
    ax3.set_xticklabels(["1 KiB", "2 KiB", "4 KiB", "8 KiB"])
    ax3.set_xlim(850, 9600)
    ax3.set_xlabel("Actual mean stored bytes (log2 scale)")
    ax3.set_title("C. 384×384 — SmolVLM-Instruct (N=288)")
    ax3.grid(True, which="major", linestyle=":", alpha=0.45)

    ds = bd_smol["latent_dct_rans_384"]
    box_s = (
        f"DCT-rANS vs WebP PSNR-fine:\n"
        f"  BD-Rate:    {ds['bd_rate_pct']:+.1f}% [{ds['bd_rate_ci95_low']:+.1f}, {ds['bd_rate_ci95_high']:+.1f}]\n"
        f"  BD-Quality: {ds['bd_quality']:+.3f} [{ds['bd_quality_ci95_low']:+.3f}, {ds['bd_quality_ci95_high']:+.3f}]"
    )
    ax3.text(
        0.97, 0.04, box_s, transform=ax3.transAxes,
        ha="right", va="bottom", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax3.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0")

    fig.suptitle(
        "Full-Resolution Entropy-Coded SD-VAE Latents vs. WebP on Frozen GQA (Canonical N=288, 1,152 Qs, 95% Image Bootstrap CIs)",
        fontsize=12.4, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = n288_dir / "figure_nextgen_n288.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
