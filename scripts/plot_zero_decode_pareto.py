#!/usr/bin/env python3
"""Generate 4-panel publication figure for Zero-Decode Native Visual Memory Codec.

Panels:
  A. Canonical N=288 256px Rate-QA (256 B – 8 KiB): Zero-Decode vs WebP, AVIF, DCT-rANS, Oracle
  B. Canonical N=288 384px Rate-QA (256 B – 8 KiB): Zero-Decode vs WebP-384, AVIF-384, DCT-rANS-384, Oracle
  C. 3D Pareto — End-to-End Query Latency (1Q ms, decode + ViT + LLM) vs QA Accuracy
  D. Streaming Video-NIAH (32f & 64f): Needle-QA Accuracy & Latency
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


def _load_agg(path: Path) -> dict[str, list[dict]]:
    if not path.is_file():
        return {}
    out: dict[str, list[dict]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m = r["method_name"]
            out.setdefault(m, []).append({
                "budget": int(r["budget_bytes"]),
                "bytes": float(r["stored_bytes_mean"]),
                "qa": float(r["scene_qa_accuracy_mean"]),
                "lo": float(r["scene_qa_accuracy_ci95_low"]),
                "hi": float(r["scene_qa_accuracy_ci95_high"]),
            })
    for m in out:
        out[m].sort(key=lambda x: x["bytes"])
    return out


def _plot_curve(ax, pts: list[dict], label: str, color: str, marker: str, ls: str = "-", lw: float = 2.1, fill: bool = False):
    if not pts:
        return
    xs = np.array([p["bytes"] / 1024.0 for p in pts], dtype=float)
    ys = np.array([p["qa"] for p in pts], dtype=float)
    los = np.array([p["lo"] for p in pts], dtype=float)
    his = np.array([p["hi"] for p in pts], dtype=float)
    ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=5.5, zorder=4)
    if fill:
        ax.fill_between(xs, los, his, color=color, alpha=0.14, zorder=2)


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
    })

    n288_dir = REPO_ROOT / "results/nextgen_n288"
    zd_dir = REPO_ROOT / "results/zero_decode_n288"
    n48_dir = REPO_ROOT / "results/zero_decode_n48"

    base_256 = _load_agg(n288_dir / "aggregate_256.csv")
    base_384 = _load_agg(n288_dir / "aggregate_384.csv")
    zd_256 = _load_agg(zd_dir / "aggregate_n288_256.csv")
    zd_384 = _load_agg(zd_dir / "aggregate_n288_384.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)
    fig.subplots_adjust(hspace=0.34, wspace=0.25, left=0.07, right=0.97, top=0.90, bottom=0.08)

    # Panel A: Canonical N=288 256px
    ax = axes[0, 0]
    if "original_raw_oracle" in base_256:
        ora = base_256["original_raw_oracle"][0]["qa"]
        ax.axhline(ora, color="#475569", linestyle=":", linewidth=1.3, label=f"Raw Oracle ({ora:.3f})")
    _plot_curve(ax, base_256.get("webp_psnr_fine", []), "WebP (PSNR-fine)", "#64748b", "s", ls="--")
    if "avif_psnr_fine" in zd_256:
        _plot_curve(ax, zd_256["avif_psnr_fine"], "AVIF (PSNR-fine)", "#94a3b8", "^", ls="-.")
    _plot_curve(ax, base_256.get("latent_dct_rans", []), "SD-VAE DCT-rANS (256px)", "#2563eb", "o")
    for k, pts in sorted(zd_256.items()):
        if k.startswith("avif_"):
            continue
        _plot_curve(ax, pts, f"Zero-Decode {k} (ours)", "#dc2626", "D", lw=2.5, fill=True)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["128 B", "256 B", "512 B", "1 KiB", "2 KiB", "4 KiB", "8 KiB"])
    ax.set_xlim(0.10, 9.2)
    ax.set_ylim(0.15, 0.60)
    ax.set_xlabel("Stored Payload Size (KiB = 1,024 B)")
    ax.set_ylabel("QA Accuracy (N=288, 1,152 Qs)")
    ax.set_title("A. Canonical N=288 Rate–QA (256px)")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Canonical N=288 384px
    ax = axes[0, 1]
    if "original_raw_oracle_384" in base_384:
        ora384 = base_384["original_raw_oracle_384"][0]["qa"]
        ax.axhline(ora384, color="#475569", linestyle=":", linewidth=1.3, label=f"Raw Oracle 384 ({ora384:.3f})")
    _plot_curve(ax, base_384.get("webp_psnr_fine_384", []), "WebP-384 (PSNR-fine)", "#64748b", "s", ls="--")
    if "avif_psnr_fine_384" in zd_384:
        _plot_curve(ax, zd_384["avif_psnr_fine_384"], "AVIF-384 (PSNR-fine)", "#94a3b8", "^", ls="-.")
    _plot_curve(ax, base_384.get("latent_dct_rans_384", []), "SD-VAE DCT-rANS (384px)", "#2563eb", "o")
    for k, pts in sorted(zd_384.items()):
        if k.startswith("avif_"):
            continue
        _plot_curve(ax, pts, f"Zero-Decode {k} (ours)", "#dc2626", "D", lw=2.5, fill=True)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["128 B", "256 B", "512 B", "1 KiB", "2 KiB", "4 KiB", "8 KiB"])
    ax.set_xlim(0.10, 9.2)
    ax.set_ylim(0.15, 0.60)
    ax.set_xlabel("Stored Payload Size (KiB = 1,024 B)")
    ax.set_ylabel("QA Accuracy (N=288, 1,152 Qs)")
    ax.set_title("B. Canonical N=288 Rate–QA (384px)")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True, framealpha=0.92)

    # Panel C: Latency vs QA Accuracy (3D Pareto projection)
    ax = axes[1, 0]
    lat_path = zd_dir / "latency_bench_256.csv"
    if not lat_path.is_file():
        lat_path = n48_dir / "latency_bench_256.csv"
    lat_map: dict[str, float] = {}
    if lat_path.is_file():
        with lat_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lat_map[r["method_name"]] = float(r["total_1q_ms"])

    # Plot N=288 accuracies where available with explicit non-overlapping offsets
    label_offsets = {
        ("webp_psnr_fine", 256): (9, -8),
        ("webp_psnr_fine", 1024): (9, -12),
        ("webp_psnr_fine", 2048): (9, 6),
        ("latent_dct_rans", 256): (-8, -16),
        ("latent_dct_rans", 1024): (-88, -6),
        ("latent_dct_rans", 2048): (-88, 6),
    }
    for m, lbl, col in [
        ("webp_psnr_fine", "WebP", "#64748b"),
        ("latent_dct_rans", "DCT-rANS", "#2563eb"),
    ]:
        if m in lat_map and m in base_256:
            for b, mk in [(256, "v"), (1024, "o"), (2048, "s")]:
                match = [p for p in base_256[m] if p["budget"] == b]
                if match:
                    x, y = lat_map[m], match[0]["qa"]
                    ax.scatter(x, y, color=col, marker=mk, s=90 if b == 2048 else 65, edgecolor="white", linewidth=0.8, zorder=5)
                    dx, dy = label_offsets.get((m, b), (8, 0))
                    btxt = f"{b // 1024} KiB" if b >= 1024 else f"{b} B"
                    ax.annotate(f"{lbl} {btxt}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.1, color=col, fontweight="semibold")

    for k in sorted(zd_256.keys()):
        if k.startswith("avif_"):
            continue
        if k in lat_map:
            zd_offsets = {256: (10, -14), 1024: (10, 4)}
            for b, mk in [(256, "v"), (1024, "D")]:
                match = [p for p in zd_256[k] if p["budget"] == b]
                if match:
                    x, y = lat_map[k], match[0]["qa"]
                    ax.scatter(x, y, color="#dc2626", marker=mk, s=105, edgecolor="white", linewidth=0.9, zorder=6)
                    dx, dy = zd_offsets[b]
                    btxt = "136 B" if b == 256 else "904–1,951 B"
                    ax.annotate(f"Zero-Decode\n{btxt}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color="#dc2626", fontweight="bold")

    # PCA pilot reference if latency exists
    if "vlm_soft_prefix_pca" in lat_map:
        pca_agg = _load_agg(REPO_ROOT / "results/nextgen_pilot/aggregate_256.csv").get("vlm_soft_prefix_pca", [])
        for b, dy in [(1024, -12), (2048, 5)]:
            match = [p for p in pca_agg if p["budget"] == b]
            if match:
                x, y = lat_map["vlm_soft_prefix_pca"], match[0]["qa"]
                ax.scatter(x, y, color="#f59e0b", marker="^", s=70, edgecolor="white", linewidth=0.8, zorder=4)
                ax.annotate(f"PCA {b // 1024} KiB", (x, y), xytext=(8, dy), textcoords="offset points", fontsize=7.0, color="#b45309", fontweight="semibold")

    if "webp_psnr_fine" in lat_map:
        ax.axvline(lat_map["webp_psnr_fine"] / 2.5, color="#16a34a", linestyle="--", linewidth=1.2, alpha=0.8, label="2.5× speedup vs WebP")
    ax.set_xlabel("Warmed Single-Query Latency on T4 (ms: Decode + ViT + LLM)")
    ax.set_ylabel("QA Accuracy")
    ax.set_title("C. Speed–Accuracy Pareto (Zero-Decode vs RGB/Latent)")
    ax.set_xlim(65, 495)
    ax.set_ylim(0.18, 0.605)
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)

    # Panel D: Video-NIAH 32f & 64f
    ax = axes[1, 1]
    groups = []
    labels = []
    for tag, sl_lbl in [("32f", "32f"), ("64f", "64f")]:
        sp = zd_dir / f"video_niah_{tag}_summary.csv"
        if not sp.is_file():
            continue
        by_m: dict[str, dict[int, float]] = {}
        lat_m: dict[str, list[float]] = {}
        with sp.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                by_m.setdefault(r["method_name"], {})[int(r["total_budget_bytes"])] = float(r["needle_qa_accuracy_mean"])
                lat_m.setdefault(r["method_name"], []).append(float(r["query_latency_ms_mean"]))
        for b in (4096, 8192, 16384):
            groups.append((tag, b, by_m, lat_m))
            labels.append(f"{sl_lbl}\n{b // 1024} KiB")

    if groups:
        method_order = [
            ("webp_per_frame", "WebP/frame", "#94a3b8"),
            ("webp_dedup", "WebP+dedup", "#64748b"),
            ("latent_dct_dedup", "DCT+dedup", "#2563eb"),
            ("soft_prefix_pca_dedup", "PCA+dedup", "#f59e0b"),
            ("neural_zero_decode_delta", "ZD-Delta (ours)", "#dc2626"),
        ]
        avail = [(m, l, c) for m, l, c in method_order if any(m in g[2] for g in groups)]
        x = np.arange(len(groups))
        w = 0.82 / max(1, len(avail))
        for i, (m, l, c) in enumerate(avail):
            vals = [g[2].get(m, {}).get(g[1], 0.0) for g in groups]
            ax.bar(x + (i - (len(avail) - 1) / 2.0) * w, vals, width=w, color=c, label=l, edgecolor="white", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_ylim(0.0, 0.72)
        ax.set_ylabel("Needle-QA Accuracy")
        ax.set_title("D. Streaming Video-NIAH (32f & 64f, Partial Changes)")
        ax.legend(fontsize=7.3, loc="upper left", ncol=2, frameon=True)
    else:
        ax.text(0.5, 0.5, "Video-NIAH pending", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle(
        "Zero-Decode Native Visual Memory Codec (Qwen2.5-VL-3B, Colab T4, Strict Zero-Leakage)",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    out_path = zd_dir / "figure_zero_decode_pareto.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
