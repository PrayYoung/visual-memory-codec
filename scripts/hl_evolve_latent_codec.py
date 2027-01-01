#!/usr/bin/env python3
"""Offline Heuristic Learning (HL) Round-2 evolution on local CPU (0.00 CU).

Strictly fits ALL static predictors, KLT matrices, and rANS tables on
``hl_train`` (64 disjoint GQA train images) and scores ONLY on ``hl_val``
(32 disjoint GQA train images) and ``video_temporal_32f.npz`` (built from
``hl_val``). NEVER touches canonical N=288 during search or calibration.

Outputs:
  - results/hl_latent_n288/hl_lossless_4bit_benchmark.csv
  - results/hl_latent_n288/hl_rd_validation.csv
  - results/hl_latent_n288/hl_temporal_validation.csv
  - results/hl_latent_n288/hl_evolution_log.json
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from visual_memory_benchmark.codecs.hl_latent_codec import (
    HlRansConfig,
    LL4_MODE_GEN2,
    LL4_MODE_GEN3,
    LL4_MODE_GEN4_ADAPT,
    LL4_MODE_GEN4_TEMP,
    _build_gen1_freqs,
    _detect_latent_keyframes,
    _robust_standardize_chw,
    _standardize_raw_klt,
    compress_4bit_gen1,
    compress_4bit_model,
    compress_4bit_raw,
    compress_4bit_zlib,
    compress_latent_hl_rans,
    compress_temporal_latent_stream,
    decompress_4bit_gen1,
    decompress_4bit_model,
    decompress_latent_hl_rans,
    decompress_temporal_latent_stream,
    fit_klt,
    fit_lossless_4bit_model,
    quantize_latent_4bit,
)
from visual_memory_benchmark.codecs.latent_compression import compress_latent, decompress_latent_numpy


def _latent_psnr(ref: np.ndarray, rec: np.ndarray) -> float:
    diff = ref.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    dr = max(float(np.max(ref) - np.min(ref)), 1.0)
    return float(10.0 * math.log10((dr * dr) / mse))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _eval_track1(tr256: np.ndarray, vl256: np.ndarray, vl384: np.ndarray, out_dir: Path) -> tuple[list[dict], dict]:
    print("=== TRACK 1: Pure Lossless 4-bit SD-VAE Latent Compression (0.00 dB loss) ===", flush=True)
    q4_tr256 = [quantize_latent_4bit(tr256[i])[0] for i in range(tr256.shape[0])]
    q4_vl256 = [quantize_latent_4bit(vl256[i])[0] for i in range(vl256.shape[0])]
    q4_vl384 = [quantize_latent_4bit(vl384[i])[0] for i in range(vl384.shape[0])]

    raw256 = float(np.mean([len(compress_4bit_raw(a)) for a in q4_vl256]))
    zlib256 = float(np.mean([len(compress_4bit_zlib(a)) for a in q4_vl256]))
    raw384 = float(np.mean([len(compress_4bit_raw(a)) for a in q4_vl384]))
    zlib384 = float(np.mean([len(compress_4bit_zlib(a)) for a in q4_vl384]))

    rows: list[dict] = [
        {"split": "256px (4x32x32)", "method": "raw_4bit", "bytes_mean": raw256, "vs_raw_pct": 0.0, "vs_zlib_pct": (raw256 - zlib256) / zlib256 * 100},
        {"split": "256px (4x32x32)", "method": "zlib_9", "bytes_mean": zlib256, "vs_raw_pct": (zlib256 - raw256) / raw256 * 100, "vs_zlib_pct": 0.0},
        {"split": "384px (4x48x48)", "method": "raw_4bit", "bytes_mean": raw384, "vs_raw_pct": 0.0, "vs_zlib_pct": (raw384 - zlib384) / zlib384 * 100},
        {"split": "384px (4x48x48)", "method": "zlib_9", "bytes_mean": zlib384, "vs_raw_pct": (zlib384 - raw384) / raw384 * 100, "vs_zlib_pct": 0.0},
    ]

    # Gen 1
    f_gen1 = _build_gen1_freqs(q4_tr256)
    for split, arrs, raw_sz, zlib_sz in [("256px (4x32x32)", q4_vl256, raw256, zlib256), ("384px (4x48x48)", q4_vl384, raw384, zlib384)]:
        szs = []
        for idx, a in enumerate(arrs):
            pl = compress_4bit_gen1(a, f_gen1)
            if idx < 2:
                assert np.array_equal(a, decompress_4bit_gen1(pl, f_gen1))
            szs.append(len(pl))
        m = float(np.mean(szs))
        rows.append({"split": split, "method": "hl_gen1_med_rans", "bytes_mean": m, "vs_raw_pct": (m - raw_sz) / raw_sz * 100, "vs_zlib_pct": (m - zlib_sz) / zlib_sz * 100})

    # Gen 2
    m_gen2 = fit_lossless_4bit_model(q4_tr256, (0, 1, 2, 3), extended_spatial=False, rich_features=False, n_grad_bins=3, ctx_type="grad", use_prev_err_ctx=False, ridge=2.0, mode_id=LL4_MODE_GEN2)
    for split, arrs, raw_sz, zlib_sz in [("256px (4x32x32)", q4_vl256, raw256, zlib256), ("384px (4x48x48)", q4_vl384, raw384, zlib384)]:
        szs = []
        for idx, a in enumerate(arrs):
            pl = compress_4bit_model(a, m_gen2)
            if idx < 2:
                assert np.array_equal(a, decompress_4bit_model(pl, m_gen2))
            szs.append(len(pl))
        m = float(np.mean(szs))
        rows.append({"split": split, "method": "hl_gen2_xch_grad_rans", "bytes_mean": m, "vs_raw_pct": (m - raw_sz) / raw_sz * 100, "vs_zlib_pct": (m - zlib_sz) / zlib_sz * 100})

    # Gen 3 baseline (previous winner order (3,0,2,1))
    m_gen3 = fit_lossless_4bit_model(q4_tr256, (3, 0, 2, 1), extended_spatial=True, rich_features=False, n_grad_bins=3, ctx_type="grad", use_prev_err_ctx=True, ridge=2.0, mode_id=LL4_MODE_GEN3)
    for split, arrs, raw_sz, zlib_sz in [("256px (4x32x32)", q4_vl256, raw256, zlib256), ("384px (4x48x48)", q4_vl384, raw384, zlib384)]:
        szs = [len(compress_4bit_model(a, m_gen3)) for a in arrs]
        assert np.array_equal(arrs[0], decompress_4bit_model(compress_4bit_model(arrs[0], m_gen3), m_gen3))
        m = float(np.mean(szs))
        rows.append({"split": split, "method": "hl_gen3_evolved_ctx_rans", "bytes_mean": m, "vs_raw_pct": (m - raw_sz) / raw_sz * 100, "vs_zlib_pct": (m - zlib_sz) / zlib_sz * 100})

    # Gen 4 evolution: screen channel orders with rich_features + err ctx (top 6 fast)
    print("  Evolving HL Gen 4 (rich features + causal error ctx + temp/adaptive PMF)...", flush=True)
    # Test top candidate orders from Gen 3 plus all 24 permutations quickly
    perm_scores = []
    for perm in itertools.permutations((0, 1, 2, 3)):
        mp = fit_lossless_4bit_model(
            q4_tr256, perm, extended_spatial=True, rich_features=True,
            ctx_type="err", n_err_bins=4, use_prev_err_ctx=False, ridge=2.0, mode_id=LL4_MODE_GEN3,
        )
        sz = float(np.mean([len(compress_4bit_model(a, mp)) for a in q4_vl256[:8]]))
        perm_scores.append((sz, perm))
    perm_scores.sort()
    top_orders = [p for _, p in perm_scores[:2]]
    print(f"  Gen4 top orders: {[(round(s, 1), p) for s, p in perm_scores[:4]]}", flush=True)

    # Candidate sweep across (order, rich_features, ctx_type, use_prev_err_ctx, mode_id, ridge, adapt_blend)
    gen4_specs = []
    for order in top_orders:
        for rich in (True, False):
            for ctx_type, n_eb in [("err", 4), ("err", 3), ("err_grad", 4), ("grad", 3)]:
                for prev_e in (False, True):
                    gen4_specs.append(("gen4_static", order, rich, ctx_type, n_eb, prev_e, 2.0, LL4_MODE_GEN3, 0.0))
        for ctx_type, n_eb, prev_e in [("err", 4, False), ("err", 4, True), ("err_grad", 4, False), ("err_grad", 4, True)]:
            gen4_specs.append(("gen4_temp", order, True, ctx_type, n_eb, prev_e, 2.0, LL4_MODE_GEN4_TEMP, 0.0))
            for blend in (0.0, 0.15, 0.30, 0.50):
                gen4_specs.append((f"gen4_adapt_b{blend}", order, True, ctx_type, n_eb, prev_e, 2.0, LL4_MODE_GEN4_ADAPT, blend))

    best_entry = None
    best_model = None
    best_sz256 = float("inf")
    cand_logs = []
    for tag, order, rich, ctx_type, n_eb, prev_e, rg, mid, blend in gen4_specs:
        mc = fit_lossless_4bit_model(
            q4_tr256, order, extended_spatial=True, rich_features=rich,
            n_grad_bins=3, n_err_bins=n_eb, ctx_type=ctx_type,
            use_prev_err_ctx=prev_e, ridge=rg, mode_id=mid, adapt_blend=blend,
        )
        sz256 = float(np.mean([len(compress_4bit_model(a, mc)) for a in q4_vl256]))
        cand_logs.append((sz256, tag, order, rich, ctx_type, n_eb, prev_e, rg, mid, blend))
        if sz256 < best_sz256:
            best_sz256 = sz256
            best_model = mc
            best_entry = {
                "tag": tag, "channel_order": list(order), "rich_features": rich,
                "ctx_type": ctx_type, "n_err_bins": n_eb, "use_prev_err_ctx": prev_e,
                "ridge": rg, "mode_id": mid, "adapt_blend": blend,
            }

    # Check top-3 ridge tuning
    cand_logs.sort(key=lambda t: t[0])
    print(f"  Gen4 top-5 on hl_val_256:", flush=True)
    for item in cand_logs[:5]:
        print(f"    {item[0]:7.1f} B ({(item[0]-zlib256)/zlib256*100:+6.2f}% vs zlib) | {item[1]} ord={item[2]} rich={item[3]} ctx={item[4]}/{item[5]} prev={item[6]}", flush=True)

    # Ridge + gammas micro-sweep fit on q4_tr256 + q4_tr384 (strictly disjoint hl_train!)
    tr384 = np.load(REPO_ROOT / "results/hl_latent_cache/hl_train_384.npz")["latents"].astype(np.float32)
    q4_tr_all = q4_tr256 + [quantize_latent_4bit(tr384[i])[0] for i in range(tr384.shape[0])]
    print(f"  Refining Track-1 winner on combined hl_train (64x256px + 64x384px = {len(q4_tr_all)} latents)...", flush=True)
    best_model = None
    best_sz256 = float("inf")
    best_gammas = (0.65, 0.85, 1.00, 1.35)
    for order in top_orders[:2]:
        for prev_e in (True, False):
            for gammas in [(0.65, 0.85, 1.00, 1.35), (0.55, 0.80, 1.05, 1.40)]:
                for rg in (1.0, 2.0, 4.0):
                    mc = fit_lossless_4bit_model(
                        q4_tr_all, order, extended_spatial=True,
                        rich_features=True, n_grad_bins=3,
                        n_err_bins=best_entry["n_err_bins"], ctx_type=best_entry["ctx_type"],
                        use_prev_err_ctx=prev_e, ridge=rg,
                        mode_id=LL4_MODE_GEN4_TEMP, gammas=gammas,
                    )
                    sz256 = float(np.mean([len(compress_4bit_model(a, mc)) for a in q4_vl256]))
                    if sz256 < best_sz256:
                        best_sz256 = sz256
                        best_model = mc
                        best_gammas = gammas
                        best_entry["channel_order"] = list(order)
                        best_entry["rich_features"] = True
                        best_entry["use_prev_err_ctx"] = prev_e
                        best_entry["ridge"] = rg
                        best_entry["mode_id"] = LL4_MODE_GEN4_TEMP
                        best_entry["tag"] = "gen4_temp_nc"
    print(f"  Final Track-1 winner: ord={best_entry['channel_order']} prev={best_entry['use_prev_err_ctx']} ridge={best_entry['ridge']} gammas={best_gammas}", flush=True)

    # Verify bit-exact roundtrip on ALL 32 hl_val_256 and ALL 32 hl_val_384!
    for split, arrs, raw_sz, zlib_sz in [("256px (4x32x32)", q4_vl256, raw256, zlib256), ("384px (4x48x48)", q4_vl384, raw384, zlib384)]:
        szs = []
        for idx, a in enumerate(arrs):
            pl = compress_4bit_model(a, best_model)
            rec = decompress_4bit_model(pl, best_model)
            assert np.array_equal(a, rec), f"Gen4 roundtrip mismatch on {split} idx={idx}!"
            szs.append(len(pl))
        m = float(np.mean(szs))
        rows.append({
            "split": split,
            "method": f"hl_{best_entry['tag']}",
            "bytes_mean": m,
            "vs_raw_pct": (m - raw_sz) / raw_sz * 100,
            "vs_zlib_pct": (m - zlib_sz) / zlib_sz * 100,
        })

    # Print summary table
    for r in rows:
        print(f"  {r['split']:16s} | {r['method']:28s} | {r['bytes_mean']:7.1f} B | vs_raw={r['vs_raw_pct']:+6.2f}% | vs_zlib={r['vs_zlib_pct']:+6.2f}%", flush=True)
    _write_csv(out_dir / "hl_lossless_4bit_benchmark.csv", rows)

    # Also evaluate best_temp if winner wasn't temp, or report best_model weights
    best_entry["predictors"] = [w.tolist() for w in best_model.predictors]
    best_entry["ctx_freqs"] = best_model.ctx_freqs.tolist()
    best_entry["gammas"] = list(best_model.gammas)
    best_entry["verified_bit_exact_all_64"] = True
    return rows, best_entry


def _eval_track2(
    tr256: np.ndarray,
    vl256: np.ndarray,
    vl384: np.ndarray,
    out_dir: Path,
) -> tuple[list[dict], list[dict], HlRansConfig, str, dict]:
    print("\n=== TRACK 2: Budgeted Rate-Distortion HL-rANS v2 Evolution (vs exact dct_rans) ===", flush=True)
    norm_std = np.stack([_robust_standardize_chw(tr256[i])[0] for i in range(tr256.shape[0])], axis=0)
    norm_raw = np.stack([_standardize_raw_klt(tr256[i])[0] for i in range(tr256.shape[0])], axis=0)
    u_klt_std = fit_klt(norm_std)
    u_klt_raw = fit_klt(norm_raw)
    eigs_std = np.var(np.einsum("ij,njhw->nihw", u_klt_std, norm_std), axis=(0, 2, 3))
    eigs_raw = np.var(np.einsum("ij,njhw->nihw", u_klt_raw, norm_raw), axis=(0, 2, 3))
    print(f"  KLT std eigenvalues: {[round(float(v), 3) for v in eigs_std]}", flush=True)
    print(f"  KLT raw eigenvalues: {[round(float(v), 3) for v in eigs_raw]}", flush=True)

    budgets_256 = (256, 512, 1024, 2048, 4096)
    budgets_384 = (1024, 2048, 4096, 8192)

    def _eval_dct_baseline(arr: np.ndarray, budgets: tuple[int, ...]) -> dict[int, float]:
        out = {}
        for b in budgets:
            ps = []
            for i in range(arr.shape[0]):
                pl, _ = compress_latent(arr[i], budget_bytes=b, mode="dct_rans")
                assert len(pl) <= b
                rec, _ = decompress_latent_numpy(pl)
                ps.append(_latent_psnr(arr[i], rec))
            out[b] = float(np.mean(ps))
        return out

    dct_base_256 = _eval_dct_baseline(vl256, budgets_256)
    dct_base_384 = _eval_dct_baseline(vl384, budgets_384)
    print(f"  Baseline dct_rans 256px PSNR (dB): { {b: round(v, 2) for b, v in dct_base_256.items()} }", flush=True)
    print(f"  Baseline dct_rans 384px PSNR (dB): { {b: round(v, 2) for b, v in dct_base_384.items()} }", flush=True)

    # Stage 1A: Fast screen on 12 hl_val_256 images over transform x partition x slope
    sub_vl = vl256[:12]
    dct_sub = {b: float(np.mean([_latent_psnr(sub_vl[i], decompress_latent_numpy(compress_latent(sub_vl[i], b, mode="dct_rans")[0])[0]) for i in range(sub_vl.shape[0])])) for b in budgets_256}

    evo_log: list[dict] = []
    stage1_cands: list[tuple[float, float, str, HlRansConfig]] = []
    print("  Stage 1A: Screening transform x partition x freq_slope (dz=0.50, zb=1.0)...", flush=True)
    for tmode in ("std_klt", "raw_klt"):
        uk = u_klt_std if tmode == "std_klt" else u_klt_raw
        for pmode in ("4band", "8band", "2ch_4band", "4ch_4band", "4band_prevnz", "4band_parentnz"):
            for slope in (0.0, 0.25, 0.5, 1.0, 1.5):
                cfg = HlRansConfig(
                    klt=uk, transform_mode=tmode, partition_mode=pmode,
                    freq_slope=slope, dc_weight=0.5, dead_zone=0.50, deq_bias=0.0, zero_boost=1.0,
                )
                deltas = []
                ps_map = {}
                for b in budgets_256:
                    ps = []
                    for i in range(sub_vl.shape[0]):
                        pl, _ = compress_latent_hl_rans(sub_vl[i], b, cfg=cfg)
                        assert len(pl) <= b
                        rec = decompress_latent_hl_rans(pl, cfg=cfg)
                        ps.append(_latent_psnr(sub_vl[i], rec))
                    ps_map[b] = float(np.mean(ps))
                    deltas.append(ps_map[b] - dct_sub[b])
                mean_d = float(np.mean(deltas))
                min_d = float(np.min(deltas))
                name = f"{tmode}|{pmode}|s={slope}"
                evo_log.append({"stage": "1A", "name": name, "mean_gain_db": mean_d, "min_gain_db": min_d, **{f"d{b}": deltas[idx] for idx, b in enumerate(budgets_256)}})
                stage1_cands.append((mean_d, min_d, name, cfg))

    stage1_cands.sort(key=lambda t: (t[0] + 0.25 * min(0.0, t[1])), reverse=True)
    print("  Stage 1A top-6:", flush=True)
    for md, mnd, nm, _ in stage1_cands[:6]:
        print(f"    {nm:32s} | mean Δ={md:+.2f} dB | min Δ={mnd:+.2f} dB", flush=True)

    # Also test identity (no KLT) ablation of top partition for honest reporting
    top_cfg0 = stage1_cands[0][3]
    id_cfg = HlRansConfig(
        klt=np.eye(4, dtype=np.float32), transform_mode=top_cfg0.transform_mode,
        partition_mode=top_cfg0.partition_mode, freq_slope=top_cfg0.freq_slope,
        dc_weight=0.5, dead_zone=0.50, deq_bias=0.0, zero_boost=1.0,
    )
    id_ds = [
        float(np.mean([_latent_psnr(sub_vl[i], decompress_latent_hl_rans(compress_latent_hl_rans(sub_vl[i], b, cfg=id_cfg)[0], cfg=id_cfg)) for i in range(sub_vl.shape[0])])) - dct_sub[b]
        for b in budgets_256
    ]
    print(f"    ABLATION no-KLT ({top_cfg0.partition_mode}|s={top_cfg0.freq_slope}) | mean Δ={np.mean(id_ds):+.2f} dB | min Δ={np.min(id_ds):+.2f} dB", flush=True)

    # Stage 1B: Refine dead_zone, zero_boost, deq_bias, dc_weight on top-3 Stage 1A winners
    print("  Stage 1B: Refining dead_zone x zero_boost x deq_bias x dc_weight on top-3...", flush=True)
    refined: list[tuple[float, float, str, HlRansConfig]] = []
    for _, _, base_name, base_cfg in stage1_cands[:3]:
        for dz in (0.50, 0.58, 0.65):
            for zb in (1.0, 1.35, 1.70):
                biases = (0.0,) if dz <= 0.5001 else (0.0, 0.5 * (dz - 0.5))
                for bias in biases:
                    cfg = HlRansConfig(
                        klt=base_cfg.klt, transform_mode=base_cfg.transform_mode,
                        partition_mode=base_cfg.partition_mode, freq_slope=base_cfg.freq_slope,
                        dc_weight=0.5, dead_zone=dz, deq_bias=bias, zero_boost=zb,
                    )
                    deltas = []
                    for b in budgets_256:
                        ps = []
                        for i in range(sub_vl.shape[0]):
                            pl, _ = compress_latent_hl_rans(sub_vl[i], b, cfg=cfg)
                            rec = decompress_latent_hl_rans(pl, cfg=cfg)
                            ps.append(_latent_psnr(sub_vl[i], rec))
                        deltas.append(float(np.mean(ps)) - dct_sub[b])
                    mean_d = float(np.mean(deltas))
                    min_d = float(np.min(deltas))
                    nm = f"{base_name}|dz={dz}|zb={zb}|b={bias:.2f}"
                    evo_log.append({"stage": "1B", "name": nm, "mean_gain_db": mean_d, "min_gain_db": min_d, **{f"d{b}": deltas[idx] for idx, b in enumerate(budgets_256)}})
                    refined.append((mean_d, min_d, nm, cfg))

    refined.sort(key=lambda t: (t[0] + 0.5 * min(0.0, t[1])), reverse=True)
    print("  Stage 1B top-5:", flush=True)
    for md, mnd, nm, _ in refined[:5]:
        print(f"    {nm:52s} | mean Δ={md:+.2f} dB | min Δ={mnd:+.2f} dB", flush=True)

    # Also test mild fine-slope/dc_weight neighbors of #1
    top1 = refined[0][3]
    extra: list[tuple[float, float, str, HlRansConfig]] = []
    for sl in sorted({max(0.0, top1.freq_slope - 0.15), top1.freq_slope, top1.freq_slope + 0.15}):
        for dcw in (0.35, 0.5, 0.75, 1.0):
            cfg = HlRansConfig(
                klt=top1.klt, transform_mode=top1.transform_mode, partition_mode=top1.partition_mode,
                freq_slope=round(sl, 3), dc_weight=dcw, dead_zone=top1.dead_zone,
                deq_bias=top1.deq_bias, zero_boost=top1.zero_boost,
            )
            deltas = [
                float(np.mean([_latent_psnr(sub_vl[i], decompress_latent_hl_rans(compress_latent_hl_rans(sub_vl[i], b, cfg=cfg)[0], cfg=cfg)) for i in range(sub_vl.shape[0])])) - dct_sub[b]
                for b in budgets_256
            ]
            nm = f"{top1.transform_mode}|{top1.partition_mode}|s={round(sl,3)}|dc={dcw}|dz={top1.dead_zone}|zb={top1.zero_boost}|b={top1.deq_bias:.2f}"
            extra.append((float(np.mean(deltas)), float(np.min(deltas)), nm, cfg))
    extra.sort(key=lambda t: (t[0] + 0.5 * min(0.0, t[1])), reverse=True)

    # Stage 2: Full validation on ALL 32 hl_val_256 AND ALL 32 hl_val_384 for top-3 distinct configs
    finalists = [extra[0]]
    seen_names = {extra[0][2]}
    for cand in refined[:5]:
        if cand[2] not in seen_names:
            finalists.append(cand)
            seen_names.add(cand[2])
        if len(finalists) >= 3:
            break

    print("  Stage 2: Full validation on all 32 hl_val_256 & 32 hl_val_384...", flush=True)
    best_full_score = -1e9
    best_cfg = finalists[0][3]
    best_name = finalists[0][2]
    best_rd_rows: list[dict] = []

    for _, _, nm, cfg in finalists:
        rows_c: list[dict] = []
        gains_all = []
        for split, arr, budgets, dct_ref in [("256px", vl256, budgets_256, dct_base_256), ("384px", vl384, budgets_384, dct_base_384)]:
            for b in budgets:
                ps_hl, sz_hl = [], []
                for i in range(arr.shape[0]):
                    pl, _ = compress_latent_hl_rans(arr[i], b, cfg=cfg)
                    assert len(pl) <= b
                    rec = decompress_latent_hl_rans(pl, cfg=cfg)
                    ps_hl.append(_latent_psnr(arr[i], rec))
                    sz_hl.append(len(pl))
                m_hl = float(np.mean(ps_hl))
                gain = m_hl - dct_ref[b]
                gains_all.append(gain)
                rows_c.append({
                    "split": split, "budget_bytes": b,
                    "dct_rans_psnr_db": dct_ref[b],
                    "hl_rans_psnr_db": m_hl,
                    "hl_rans_bytes_mean": float(np.mean(sz_hl)),
                    "gain_db": gain,
                })
        mean_g = float(np.mean(gains_all))
        min_g = float(np.min(gains_all))
        score = mean_g + 1.0 * min(0.0, min_g)
        print(f"    FULL {nm:58s} | mean Δ={mean_g:+.2f} dB | min Δ={min_g:+.2f} dB", flush=True)
        if score > best_full_score:
            best_full_score = score
            best_cfg = cfg
            best_name = nm
            best_rd_rows = rows_c

    print(f"  WINNER HL-rANS v2: {best_name}", flush=True)
    for r in best_rd_rows:
        print(
            f"    RD {r['split']} B={r['budget_bytes']:4d} | dct_rans={r['dct_rans_psnr_db']:.2f} dB | "
            f"hl_rans={r['hl_rans_psnr_db']:.2f} dB (bytes={r['hl_rans_bytes_mean']:.1f}) | Δ={r['gain_db']:+.2f} dB",
            flush=True,
        )
    _write_csv(out_dir / "hl_rd_validation.csv", best_rd_rows)
    klt_info = {"std_eigenvalues": [float(v) for v in eigs_std], "raw_eigenvalues": [float(v) for v in eigs_raw]}
    return best_rd_rows, evo_log, best_cfg, best_name, klt_info


def _eval_track3(vid: np.ndarray, best_cfg: HlRansConfig, out_dir: Path) -> list[dict]:
    print("\n=== TRACK 3: Temporal Residual Coding on 8x32f Streams (hl_val ONLY) ===", flush=True)
    temp_rows: list[dict] = []
    for total_b in (4096, 8192, 16384):
        dct_ind_ps, dct_dd_ps, hl_tmp_ps = [], [], []
        dct_ind_sz, dct_dd_sz, hl_tmp_sz = [], [], []
        n_kfs, n_tds, n_dups = [], [], []
        for s in range(vid.shape[0]):
            st = vid[s]
            kf_idx = _detect_latent_keyframes(st, sim_threshold=0.90)
            kf_vecs = [st[k].reshape(-1) / max(float(np.linalg.norm(st[k])), 1e-6) for k in kf_idx]
            fmap = [int(np.argmax([float(np.dot(st[t].reshape(-1) / max(float(np.linalg.norm(st[t])), 1e-6), kv)) for kv in kf_vecs])) for t in range(st.shape[0])]
            n_kf = len(kf_idx)
            ptr_b = (st.shape[0] - n_kf) * 2
            kf_b = max(128, (total_b - ptr_b) // n_kf)
            pf_b = max(128, total_b // st.shape[0])

            # 1. Independent DCT-rANS
            ind_b, ind_p = 0, []
            for t in range(st.shape[0]):
                pl, _ = compress_latent(st[t], budget_bytes=pf_b, mode="dct_rans")
                rec, _ = decompress_latent_numpy(pl)
                ind_b += len(pl)
                ind_p.append(_latent_psnr(st[t], rec))
            dct_ind_ps.append(np.mean(ind_p)); dct_ind_sz.append(ind_b)

            # 2. Keyframe dedup DCT-rANS
            dd_b, dd_recs = ptr_b, {}
            for slot, fi in enumerate(kf_idx):
                pl, _ = compress_latent(st[fi], budget_bytes=kf_b, mode="dct_rans")
                dd_b += len(pl)
                dd_recs[slot], _ = decompress_latent_numpy(pl)
            dd_p = [_latent_psnr(st[t], dd_recs[fmap[t]]) for t in range(st.shape[0])]
            dct_dd_ps.append(np.mean(dd_p)); dct_dd_sz.append(dd_b)

            # 3. HL temporal stream (reference bank + strict budget + tile-delta slack)
            pkts, meta = compress_temporal_latent_stream(
                st, total_b, sim_threshold=0.90, dup_mse_thresh=0.05, kf_indices=kf_idx, cfg=best_cfg
            )
            assert meta["total_bytes"] <= total_b, f"Stream {s} exceeded budget: {meta['total_bytes']} > {total_b}"
            recs = decompress_temporal_latent_stream(pkts, cfg=best_cfg)
            hl_tmp_ps.append(np.mean([_latent_psnr(st[t], recs[t]) for t in range(st.shape[0])]))
            hl_tmp_sz.append(meta["total_bytes"])
            n_kfs.append(meta["n_keyframes"]); n_tds.append(meta["n_tile_deltas"]); n_dups.append(meta["n_dups"])

        row = {
            "total_budget_bytes": total_b,
            "dct_ind_bytes": float(np.mean(dct_ind_sz)), "dct_ind_psnr_db": float(np.mean(dct_ind_ps)),
            "dct_dedup_bytes": float(np.mean(dct_dd_sz)), "dct_dedup_psnr_db": float(np.mean(dct_dd_ps)),
            "hl_temporal_bytes": float(np.mean(hl_tmp_sz)), "hl_temporal_psnr_db": float(np.mean(hl_tmp_ps)),
            "hl_gain_vs_dedup_db": float(np.mean(hl_tmp_ps) - np.mean(dct_dd_ps)),
            "n_kf_mean": float(np.mean(n_kfs)), "n_td_mean": float(np.mean(n_tds)), "n_dup_mean": float(np.mean(n_dups)),
        }
        temp_rows.append(row)
        print(
            f"  B={total_b:5d} | ind_dct={row['dct_ind_psnr_db']:.2f}dB ({row['dct_ind_bytes']:.0f}B) | "
            f"dedup_dct={row['dct_dedup_psnr_db']:.2f}dB ({row['dct_dedup_bytes']:.0f}B) | "
            f"hl_temp={row['hl_temporal_psnr_db']:.2f}dB ({row['hl_temporal_bytes']:.0f}B) | "
            f"Δ={row['hl_gain_vs_dedup_db']:+.2f}dB (kf={row['n_kf_mean']:.1f}, td={row['n_td_mean']:.1f}, dup={row['n_dup_mean']:.1f})",
            flush=True,
        )
    _write_csv(out_dir / "hl_temporal_validation.csv", temp_rows)
    return temp_rows


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--track1-only", action="store_true")
    args = parser.parse_args()

    t_start = perf_counter()
    cache = REPO_ROOT / "results/hl_latent_cache"
    out_dir = REPO_ROOT / "results/hl_latent_n288"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr256 = np.load(cache / "hl_train_256.npz")["latents"].astype(np.float32)
    vl256 = np.load(cache / "hl_val_256.npz")["latents"].astype(np.float32)
    vl384 = np.load(cache / "hl_val_384.npz")["latents"].astype(np.float32)
    vid = np.load(cache / "video_temporal_32f.npz")["streams"].astype(np.float32)

    lossless_rows, gen4_info = _eval_track1(tr256, vl256, vl384, out_dir)
    if args.track1_only:
        log_path = out_dir / "hl_evolution_log.json"
        summary = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
        summary["lossless_4bit"] = lossless_rows
        summary["gen4_model"] = gen4_info
        summary["track1_upgrade_elapsed_s"] = perf_counter() - t_start
        log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nHL Track-1 upgrade DONE in {summary['track1_upgrade_elapsed_s']:.1f}s -> {out_dir}", flush=True)
        return

    rd_rows, evo_log, best_cfg, best_name, klt_info = _eval_track2(tr256, vl256, vl384, out_dir)
    temp_rows = _eval_track3(vid, best_cfg, out_dir)

    summary = {
        "round": 2,
        "elapsed_s": perf_counter() - t_start,
        "lossless_4bit": lossless_rows,
        "gen4_model": gen4_info,
        "klt_info": klt_info,
        "hl_rans_winner": best_name,
        "hl_rans_config": {
            "klt": best_cfg.klt.tolist(),
            "transform_mode": best_cfg.transform_mode,
            "partition_mode": best_cfg.partition_mode,
            "freq_slope": float(best_cfg.freq_slope),
            "dc_weight": float(best_cfg.dc_weight),
            "ch_weights": best_cfg.ch_weights.tolist(),
            "dead_zone": float(best_cfg.dead_zone),
            "deq_bias": float(best_cfg.deq_bias),
            "zero_boost": float(best_cfg.zero_boost),
        },
        "rd_candidates_count": len(evo_log),
        "rd_validation": rd_rows,
        "temporal_validation": temp_rows,
    }
    (out_dir / "hl_evolution_log.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nHL Round-2 offline CPU evolution DONE in {summary['elapsed_s']:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
