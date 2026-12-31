#!/usr/bin/env python3
"""Streaming Multi-Frame Video-NIAH Benchmark with Cross-Frame Delta Tokens.

Supports both 32-frame (16 streams, 3 needles) and 64-frame (16 streams,
4 needles + partial-change frames where a sub-region changes) streams under
identical total stream byte budgets [4096, 8192, 16384].

Compares 5 streaming methods with GPU kernel warmup:
  1. webp_per_frame           : uniform B // T WebP per frame
  2. webp_dedup               : cosine keyframe dedup + WebP
  3. latent_dct_dedup         : cosine keyframe dedup + SD-VAE DCT-rANS
  4. soft_prefix_pca_dedup    : cosine keyframe dedup + linear PCA soft-prefix
  5. neural_zero_decode_delta : cross-frame semantic residual / delta-token coding
                                (dup pointer / changed-token bitmask / keyframe)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageEnhance

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from colab_nextgen_benchmark import bootstrap_ci, normalize_answer, write_csv_rows
from run_real_video_niah import _jitter_frame, detect_keyframes
from visual_memory_benchmark.codecs.image_memory import FINE_QUALITIES, FINE_RESOLUTIONS, PillowImageCodec
from visual_memory_benchmark.codecs.neural_visual_memory import load_neural_codec_checkpoint
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.codecs.vlm_soft_prefix import (
    PcaBasis,
    compress_visual_tokens,
    decompress_visual_tokens,
)
from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa
from visual_memory_benchmark.types import SceneSample

STREAM_BUDGETS = (4096, 8192, 16384)
SEED = 20261231


def _partial_change_frame(base: Image.Image, patch_src: Image.Image, rng: random.Random) -> Image.Image:
    """Paste a mid-sized crop from patch_src onto base to simulate local scene change."""
    out = base.copy()
    w, h = base.size
    pw = rng.randint(w // 3, w // 2)
    ph = rng.randint(h // 3, h // 2)
    sx = rng.randint(0, w - pw)
    sy = rng.randint(0, h - ph)
    dx = rng.randint(0, w - pw)
    dy = rng.randint(0, h - ph)
    patch = patch_src.crop((sx, sy, sx + pw, sy + ph))
    out.paste(patch, (dx, dy))
    return out


def _build_streams(
    root: Path,
    manifest: dict,
    staged_ids: list[str],
    n_streams: int,
    stream_len: int,
    n_needles: int,
    sim_threshold: float,
    include_partial_changes: bool,
) -> list[dict]:
    item_by_id = {str(x["image_id"]): x for x in manifest["images"]}
    rng = random.Random(SEED + stream_len)
    streams: list[dict] = []
    for e in range(n_streams):
        n_bg = 3 if stream_len >= 64 else 2
        chosen = rng.sample(staged_ids, k=n_needles + n_bg)
        needle_ids = chosen[:n_needles]
        bg_ids = chosen[n_needles:]
        needle_positions = sorted(rng.sample(range(2, stream_len - 2), k=n_needles))
        needle_pos_map = dict(zip(needle_positions, needle_ids))

        bg_imgs = [
            Image.open(root / item_by_id[bid]["image_relpath"]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
            for bid in bg_ids
        ]
        # Optional partial-change window positions (between bg transitions)
        partial_positions: set[int] = set()
        if include_partial_changes:
            cands = [t for t in range(4, stream_len - 4) if t not in needle_pos_map]
            partial_positions = set(rng.sample(cands, k=min(4, len(cands))))

        frames: list[Image.Image] = []
        needles_meta: list[dict] = []
        for t in range(stream_len):
            if t in needle_pos_map:
                nid = needle_pos_map[t]
                img = Image.open(root / item_by_id[nid]["image_relpath"]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
                frames.append(img)
                q = item_by_id[nid]["qa"][e % len(item_by_id[nid]["qa"])]
                needles_meta.append({"frame_idx": t, "image_id": nid, "question": q})
            else:
                bg_idx = min(n_bg - 1, (t * n_bg) // stream_len)
                fr = _jitter_frame(bg_imgs[bg_idx], t, rng)
                if t in partial_positions:
                    other_bg = bg_imgs[(bg_idx + 1) % n_bg]
                    fr = _partial_change_frame(fr, other_bg, rng)
                frames.append(fr)

        kf_indices, frame_map = detect_keyframes(frames, sim_threshold=sim_threshold)
        streams.append({
            "stream_id": f"stream_{stream_len}f_{e:02d}",
            "frames": frames,
            "needles": needles_meta,
            "kf_indices": kf_indices,
            "frame_map": frame_map,
        })
    return streams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method-label", default="neural_zero_decode_delta")
    parser.add_argument("--output", default="results/zero_decode_n288")
    parser.add_argument("--eval-subset", default="results/nextgen_pilot/eval_subset.json")
    parser.add_argument("--pca-path", default="results/nextgen_pilot/pca_basis.npz")
    parser.add_argument("--stream-len", type=int, default=32)
    parser.add_argument("--n-streams", type=int, default=16)
    parser.add_argument("--n-needles", type=int, default=0)
    parser.add_argument("--sim-threshold", type=float, default=0.94)
    parser.add_argument("--dup-thresh", type=float, default=0.92)
    parser.add_argument("--kf-thresh", type=float, default=0.68)
    args = parser.parse_args()

    import torch

    root = REPO_ROOT
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    n_needles = args.n_needles if args.n_needles > 0 else (4 if args.stream_len >= 64 else 3)
    include_partial = args.stream_len >= 64

    manifest = json.loads((root / "data/gqa/formal_n288_manifest.json").read_text(encoding="utf-8"))
    subset_path = Path(args.eval_subset)
    if subset_path.is_file():
        staged_ids = [str(x) for x in json.loads(subset_path.read_text(encoding="utf-8"))["eval_image_ids"]]
    else:
        staged_ids = [str(x["image_id"]) for x in manifest["images"] if (root / x["image_relpath"]).is_file()]
    item_by_id = {str(x["image_id"]): x for x in manifest["images"]}
    staged_ids = [i for i in staged_ids if i in item_by_id and (root / item_by_id[i]["image_relpath"]).is_file()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zd_model = load_neural_codec_checkpoint(args.checkpoint, device=device)

    pca_basis = None
    pca_path = Path(args.pca_path)
    if pca_path.is_file():
        z = np.load(pca_path)
        pca_basis = PcaBasis(mean=z["mean"], components=z["components"])

    qa = Qwen25VlMemoryQa()
    webp_codec = PillowImageCodec("webp_per_frame", 256, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr")
    dct_codec = RealVisualLatentCodec("latent_dct_dedup", 256, compression_mode="dct_rans")

    streams = _build_streams(
        root, manifest, staged_ids, args.n_streams, args.stream_len, n_needles, args.sim_threshold, include_partial
    )
    avg_kfs = float(np.mean([len(s["kf_indices"]) for s in streams]))
    print(
        f"Built {len(streams)} streams x {args.stream_len} frames (needles={n_needles}, partial={include_partial}) | avg_kf={avg_kfs:.2f}/{args.stream_len}",
        flush=True,
    )

    # Warm up all GPU kernels
    w_frame = streams[0]["frames"][0]
    w_q = streams[0]["needles"][0]["question"]["question"]
    w_samp = SceneSample("warmup", w_frame, None, {})
    _ = qa.answer(w_q, image=w_frame)
    _ = dct_codec.decode(dct_codec.encode(w_samp, 2048))
    w_toks, w_info = qa.extract_visual_tokens(w_frame)
    w_gh, w_gw = int(w_info["grid_thw"][0][1]) // 2, int(w_info["grid_thw"][0][2]) // 2
    w_p, _ = zd_model.encode_tokens(w_toks, 1024, grid_hw=(w_gh, w_gw))
    w_e, w_dm = zd_model.decode_payload(w_p)
    _ = qa.answer_from_visual_embeds(w_q, w_e, grid_hw=w_dm.get("pooled_grid_hw"))
    if pca_basis is not None:
        wp, wm = compress_visual_tokens(w_toks, 1024, pca_basis=pca_basis, grid_hw=(w_gh, w_gw))
        we = decompress_visual_tokens(wp, pca_basis=pca_basis)
        _ = qa.answer_from_visual_embeds(w_q, we, grid_hw=wm.get("pooled_grid_hw"))
    print("GPU warmup done.", flush=True)

    rows: list[dict] = []
    for st in streams:
        sid = st["stream_id"]
        frames = st["frames"]
        kf_indices = st["kf_indices"]
        frame_map = st["frame_map"]
        n_kf = len(kf_indices)
        ptr_bytes = (args.stream_len - n_kf) * 2

        # Cache ViT tokens for keyframes (shared by PCA & Zero-Decode)
        kf_vit: dict[int, tuple[np.ndarray, tuple[int, int]]] = {}
        for slot, f_idx in enumerate(kf_indices):
            toks, info = qa.extract_visual_tokens(frames[f_idx])
            gh, gw = int(info["grid_thw"][0][1]) // 2, int(info["grid_thw"][0][2]) // 2
            kf_vit[slot] = (toks, (gh, gw))

        # Pre-compute neural discrete latent state for each keyframe once
        kf_z: dict[int, np.ndarray] = {
            slot: zd_model.encode_latent_state(toks, grid_hw=ghw)
            for slot, (toks, ghw) in kf_vit.items()
        }

        for total_budget in STREAM_BUDGETS:
            # 1. webp_per_frame
            per_frame_b = max(64, total_budget // args.stream_len)
            w_bytes = 0
            w_arts = {}
            w_feasible = True
            for t, fr in enumerate(frames):
                try:
                    art = webp_codec.encode(SceneSample(f"{sid}_f{t}", fr, None, {}), per_frame_b)
                    w_bytes += art.stored_bytes
                    w_arts[t] = art
                except ValueError:
                    w_feasible = False
                    break
            if w_feasible:
                w_corr, w_lat = 0, 0.0
                for nd in st["needles"]:
                    t0 = perf_counter()
                    dec = webp_codec.decode(w_arts[nd["frame_idx"]])
                    raw = qa.answer(nd["question"]["question"], image=dec)
                    w_lat += (perf_counter() - t0) * 1000.0
                    w_corr += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
                rows.append({
                    "stream_id": sid, "stream_len": args.stream_len, "method_name": "webp_per_frame",
                    "total_budget_bytes": total_budget, "stored_bytes": w_bytes, "keyframes_stored": args.stream_len,
                    "needle_qa_accuracy": w_corr / n_needles, "query_latency_ms": w_lat / n_needles,
                })

            # 2. webp_dedup
            kf_budget = max(128, (total_budget - ptr_bytes) // n_kf)
            wd_bytes = ptr_bytes
            wd_arts = {}
            for slot, f_idx in enumerate(kf_indices):
                art = webp_codec.encode(SceneSample(f"{sid}_f{f_idx}", frames[f_idx], None, {}), kf_budget)
                wd_bytes += art.stored_bytes
                wd_arts[slot] = art
            wd_corr, wd_lat = 0, 0.0
            for nd in st["needles"]:
                slot = frame_map[nd["frame_idx"]]
                t0 = perf_counter()
                dec = webp_codec.decode(wd_arts[slot])
                raw = qa.answer(nd["question"]["question"], image=dec)
                wd_lat += (perf_counter() - t0) * 1000.0
                wd_corr += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
            rows.append({
                "stream_id": sid, "stream_len": args.stream_len, "method_name": "webp_dedup",
                "total_budget_bytes": total_budget, "stored_bytes": wd_bytes, "keyframes_stored": n_kf,
                "needle_qa_accuracy": wd_corr / n_needles, "query_latency_ms": wd_lat / n_needles,
            })

            # 3. latent_dct_dedup
            d_bytes = ptr_bytes
            d_arts = {}
            for slot, f_idx in enumerate(kf_indices):
                art = dct_codec.encode(SceneSample(f"{sid}_kf{slot}", frames[f_idx], None, {}), kf_budget)
                d_bytes += art.stored_bytes
                d_arts[slot] = art
            d_corr, d_lat = 0, 0.0
            for nd in st["needles"]:
                slot = frame_map[nd["frame_idx"]]
                t0 = perf_counter()
                dec = dct_codec.decode(d_arts[slot])
                raw = qa.answer(nd["question"]["question"], image=dec)
                d_lat += (perf_counter() - t0) * 1000.0
                d_corr += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
            rows.append({
                "stream_id": sid, "stream_len": args.stream_len, "method_name": "latent_dct_dedup",
                "total_budget_bytes": total_budget, "stored_bytes": d_bytes, "keyframes_stored": n_kf,
                "needle_qa_accuracy": d_corr / n_needles, "query_latency_ms": d_lat / n_needles,
            })

            # 4. soft_prefix_pca_dedup
            if pca_basis is not None:
                sp_bytes = ptr_bytes
                sp_payloads, sp_metas = {}, {}
                sp_ok = True
                for slot in range(n_kf):
                    toks, ghw = kf_vit[slot]
                    try:
                        pl, mt = compress_visual_tokens(toks, kf_budget, pca_basis=pca_basis, grid_hw=ghw)
                        sp_bytes += len(pl)
                        sp_payloads[slot] = pl
                        sp_metas[slot] = mt
                    except ValueError:
                        sp_ok = False
                        break
                if sp_ok:
                    sp_corr, sp_lat = 0, 0.0
                    for nd in st["needles"]:
                        slot = frame_map[nd["frame_idx"]]
                        t0 = perf_counter()
                        emb = decompress_visual_tokens(sp_payloads[slot], pca_basis=pca_basis)
                        raw, _ = qa.answer_from_visual_embeds(nd["question"]["question"], emb, grid_hw=sp_metas[slot].get("pooled_grid_hw"))
                        sp_lat += (perf_counter() - t0) * 1000.0
                        sp_corr += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
                    rows.append({
                        "stream_id": sid, "stream_len": args.stream_len, "method_name": "soft_prefix_pca_dedup",
                        "total_budget_bytes": total_budget, "stored_bytes": sp_bytes, "keyframes_stored": n_kf,
                        "needle_qa_accuracy": sp_corr / n_needles, "query_latency_ms": sp_lat / n_needles,
                    })

            # 5. neural_zero_decode_delta (cross-frame semantic residual / delta-token coding)
            zd_bytes = ptr_bytes
            zd_pkts: dict[int, tuple[bytes, int | None]] = {}
            zd_z_rec: dict[int, np.ndarray] = {}
            prev_slot: int | None = None
            n_delta = 0
            n_full = 0
            for slot in range(n_kf):
                if prev_slot is None:
                    toks, ghw = kf_vit[slot]
                    pkt, _ = zd_model.encode_tokens(toks, kf_budget, grid_hw=ghw)
                    _, z_rec = zd_model.decode_delta_tokens(pkt, None)
                    zd_pkts[slot] = (pkt, None)
                    zd_z_rec[slot] = z_rec
                    zd_bytes += len(pkt)
                    prev_slot = slot
                    n_full += 1
                else:
                    # Try delta-coding against the most recent full keyframe
                    pkt, dm = zd_model.encode_delta_tokens(
                        kf_z[slot],
                        zd_z_rec[prev_slot],
                        kf_budget,
                        slot_id=prev_slot,
                        dup_thresh=args.dup_thresh,
                        kf_thresh=args.kf_thresh,
                    )
                    ft = dm["frame_type"]
                    ref_s = prev_slot if ft in ("dup", "delta") else None
                    _, z_rec = zd_model.decode_delta_tokens(pkt, zd_z_rec[ref_s] if ref_s is not None else None)
                    zd_pkts[slot] = (pkt, ref_s)
                    zd_z_rec[slot] = z_rec
                    zd_bytes += len(pkt)
                    if ft == "delta":
                        n_delta += 1
                    elif ft == "keyframe":
                        n_full += 1
                        prev_slot = slot

            zd_corr, zd_lat = 0, 0.0
            for nd in st["needles"]:
                slot = frame_map[nd["frame_idx"]]
                pkt, ref_s = zd_pkts[slot]
                t0 = perf_counter()
                emb, _ = zd_model.decode_delta_tokens(pkt, zd_z_rec[ref_s] if ref_s is not None else None)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                raw, _ = qa.answer_from_visual_embeds(nd["question"]["question"], emb, grid_hw=zd_model.query_grid_hw)
                zd_lat += (perf_counter() - t0) * 1000.0
                zd_corr += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
            rows.append({
                "stream_id": sid, "stream_len": args.stream_len, "method_name": args.method_label,
                "total_budget_bytes": total_budget, "stored_bytes": zd_bytes, "keyframes_stored": n_full,
                "delta_frames": n_delta,
                "needle_qa_accuracy": zd_corr / n_needles, "query_latency_ms": zd_lat / n_needles,
            })

        print(f"  Completed {sid} (n_kf={n_kf}/{args.stream_len})", flush=True)

    # Summarize
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["method_name"], int(r["total_budget_bytes"]))].append(r)
    summary: list[dict] = []
    for (method, budget), grp in sorted(grouped.items()):
        accs = [x["needle_qa_accuracy"] for x in grp]
        lo, hi = bootstrap_ci(accs, f"zd_vniah:{args.stream_len}:{method}:{budget}")
        summary.append({
            "stream_len": args.stream_len,
            "method_name": method,
            "total_budget_bytes": budget,
            "avg_bytes_per_frame": float(np.mean([x["stored_bytes"] for x in grp])) / args.stream_len,
            "stored_bytes_mean": float(np.mean([x["stored_bytes"] for x in grp])),
            "keyframes_stored_mean": float(np.mean([x["keyframes_stored"] for x in grp])),
            "needle_qa_accuracy_mean": float(np.mean(accs)),
            "needle_qa_ci95_low": lo,
            "needle_qa_ci95_high": hi,
            "query_latency_ms_mean": float(np.mean([x["query_latency_ms"] for x in grp])),
        })

    tag = f"{args.stream_len}f"
    write_csv_rows(out / f"video_niah_{tag}_summary.csv", summary)
    (out / f"video_niah_{tag}_results.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\n=== Video-NIAH {tag} Summary ===", flush=True)
    for r in summary:
        print(
            f"  {r['method_name']:26s} | B={r['total_budget_bytes']:5d} ({r['avg_bytes_per_frame']:5.0f}B/f) | "
            f"kf={r['keyframes_stored_mean']:4.1f}/{args.stream_len} | QA={r['needle_qa_accuracy_mean']:.3f} [{r['needle_qa_ci95_low']:.3f},{r['needle_qa_ci95_high']:.3f}] | "
            f"lat={r['query_latency_ms_mean']:.1f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
