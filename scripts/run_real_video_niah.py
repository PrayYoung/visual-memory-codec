#!/usr/bin/env python3
"""Streaming Multi-Frame Visual Memory NIAH Benchmark (Improvement 3b).

Builds E=16 deterministic 32-frame visual streams from real staged GQA images:
  - 3 distinct "needle" scenes inserted at distinct timestamps (with frozen QA).
  - 29 temporally correlated background frames (gentle pan/crop/brightness jitter
    of 2 distractor scenes, mimicking continuous camera streams with high
    temporal redundancy).

Evaluates 3 streaming codecs under total stream byte budgets [4096, 8192, 16384]:
  1. webp_per_frame     : uniform B // 32 WebP per frame (no temporal dedup)
  2. latent_dct_dedup   : keyframe cosine dedup + latent_dct_rans at B // K_kf
  3. soft_prefix_dedup  : keyframe cosine dedup + vlm_soft_prefix_pca at B // K_kf
                          (direct answer_from_visual_embeds — zero RGB decode / ViT)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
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
from visual_memory_benchmark.codecs.image_memory import FINE_QUALITIES, FINE_RESOLUTIONS, PillowImageCodec
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.codecs.vlm_soft_prefix import (
    PcaBasis,
    compress_visual_tokens,
    decompress_visual_tokens,
)
from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa
from visual_memory_benchmark.types import SceneSample

STREAM_BUDGETS = (4096, 8192, 16384)
STREAM_LEN = 32
N_NEEDLES = 3
SEED = 20261230


def _jitter_frame(base: Image.Image, step: int, rng: random.Random) -> Image.Image:
    """Create a temporally correlated frame (gentle crop/pan + mild brightness shift)."""
    w, h = base.size
    max_shift = max(2, w // 32)
    dx = rng.randint(-max_shift, max_shift)
    dy = rng.randint(-max_shift, max_shift)
    pad = max_shift + 2
    crop_box = (
        max(0, pad + dx),
        max(0, pad + dy),
        min(w, w - pad + dx),
        min(h, h - pad + dy),
    )
    cropped = base.crop(crop_box).resize((w, h), Image.Resampling.BILINEAR)
    factor = 1.0 + rng.uniform(-0.04, 0.04)
    return ImageEnhance.Brightness(cropped).enhance(factor)


def _thumb_vec(img: Image.Image, size: int = 16) -> np.ndarray:
    arr = np.asarray(img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-6)


def detect_keyframes(frames: list[Image.Image], sim_threshold: float = 0.94) -> tuple[list[int], list[int]]:
    """Return ``(keyframe_indices, frame_to_keyframe_slot)`` using cosine sim."""
    kf_indices: list[int] = []
    kf_vecs: list[np.ndarray] = []
    mapping: list[int] = []
    for i, frame in enumerate(frames):
        vec = _thumb_vec(frame)
        if not kf_vecs:
            kf_indices.append(i)
            kf_vecs.append(vec)
            mapping.append(0)
            continue
        sims = [float(np.dot(vec, kv)) for kv in kf_vecs]
        best_slot = int(np.argmax(sims))
        if sims[best_slot] >= sim_threshold:
            mapping.append(best_slot)
        else:
            kf_indices.append(i)
            kf_vecs.append(vec)
            mapping.append(len(kf_indices) - 1)
    return kf_indices, mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/gqa/formal_n288_manifest.json")
    parser.add_argument("--pca-path", default="results/nextgen_pilot/pca_basis.npz")
    parser.add_argument("--eval-subset", default="results/nextgen_pilot/eval_subset.json")
    parser.add_argument("--output", default="results/nextgen_pilot")
    parser.add_argument("--n-streams", type=int, default=16)
    parser.add_argument("--sim-threshold", type=float, default=0.94)
    args = parser.parse_args()

    root = REPO_ROOT
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((root / args.manifest).read_text(encoding="utf-8"))
    item_by_id = {x["image_id"]: x for x in manifest["images"]}

    subset_path = Path(args.eval_subset)
    if subset_path.is_file():
        staged_ids = json.loads(subset_path.read_text(encoding="utf-8"))["eval_image_ids"]
    else:
        staged_ids = [x["image_id"] for x in manifest["images"] if (root / x["image_relpath"]).is_file()]
    staged_ids = [i for i in staged_ids if i in item_by_id and (root / item_by_id[i]["image_relpath"]).is_file()]
    if len(staged_ids) < 6:
        raise RuntimeError(f"Need at least 6 staged GQA images for Video NIAH, found {len(staged_ids)}")

    pca_basis = None
    pca_path = Path(args.pca_path)
    if pca_path.is_file():
        z = np.load(pca_path)
        pca_basis = PcaBasis(mean=z["mean"], components=z["components"])

    qa = Qwen25VlMemoryQa()
    webp_codec = PillowImageCodec("webp_per_frame", 256, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr")
    dct_codec = RealVisualLatentCodec("latent_dct_dedup", 256, compression_mode="dct_rans")

    rng = random.Random(SEED)
    # Build deterministic 32-frame streams
    streams: list[dict] = []
    for e in range(args.n_streams):
        chosen = rng.sample(staged_ids, k=5)  # 3 needles + 2 background distractors
        needle_ids = chosen[:N_NEEDLES]
        bg_ids = chosen[N_NEEDLES:]
        needle_positions = sorted(rng.sample(range(2, STREAM_LEN - 2), k=N_NEEDLES))
        needle_pos_map = dict(zip(needle_positions, needle_ids))

        bg_imgs = [Image.open(root / item_by_id[bid]["image_relpath"]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS) for bid in bg_ids]
        frames: list[Image.Image] = []
        needles_meta: list[dict] = []
        for t in range(STREAM_LEN):
            if t in needle_pos_map:
                nid = needle_pos_map[t]
                img = Image.open(root / item_by_id[nid]["image_relpath"]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
                frames.append(img)
                # Pick 1 question per needle (deterministic)
                q = item_by_id[nid]["qa"][e % len(item_by_id[nid]["qa"])]
                needles_meta.append({"frame_idx": t, "image_id": nid, "question": q})
            else:
                bg_idx = 0 if t < STREAM_LEN // 2 else 1
                frames.append(_jitter_frame(bg_imgs[bg_idx], t, rng))
        kf_indices, frame_map = detect_keyframes(frames, sim_threshold=args.sim_threshold)
        streams.append({
            "stream_id": f"stream_{e:02d}",
            "frames": frames,
            "needles": needles_meta,
            "kf_indices": kf_indices,
            "frame_map": frame_map,
        })

    avg_kfs = float(np.mean([len(s["kf_indices"]) for s in streams]))
    print(f"Built {len(streams)} streams x {STREAM_LEN} frames | avg keyframes = {avg_kfs:.2f}/{STREAM_LEN} (threshold={args.sim_threshold})", flush=True)

    # Warm up GPU kernels so no method pays cold-start latency on stream_00.
    print("Warming up GPU inference kernels...", flush=True)
    w_frame = streams[0]["frames"][0]
    w_q = streams[0]["needles"][0]["question"]["question"]
    w_samp = SceneSample("warmup", w_frame, None, {})
    _ = qa.answer(w_q, image=w_frame)
    _ = dct_codec.decode(dct_codec.encode(w_samp, 2048))
    if pca_basis is not None:
        w_toks, w_info = qa.extract_visual_tokens(w_frame)
        w_gh, w_gw = int(w_info["grid_thw"][0][1]) // 2, int(w_info["grid_thw"][0][2]) // 2
        w_grid = (w_gh, w_gw) if w_gh * w_gw == w_toks.shape[0] else None
        w_payload, w_meta = compress_visual_tokens(w_toks, 2048, pca_basis=pca_basis, grid_hw=w_grid)
        w_embeds = decompress_visual_tokens(w_payload, pca_basis=pca_basis)
        _ = qa.answer_from_visual_embeds(w_q, w_embeds, grid_hw=w_meta.get("pooled_grid_hw"))
    print("Warmup done.", flush=True)

    rows: list[dict] = []
    for st in streams:
        sid = st["stream_id"]
        frames = st["frames"]
        kf_indices = st["kf_indices"]
        frame_map = st["frame_map"]
        n_kf = len(kf_indices)
        ptr_bytes = (STREAM_LEN - n_kf) * 2  # 2-byte reference index per duplicate frame

        for total_budget in STREAM_BUDGETS:
            # 1. Per-frame WebP (no temporal deduplication)
            per_frame_b = total_budget // STREAM_LEN
            t_bytes = 0
            w_arts = {}
            for t, fr in enumerate(frames):
                samp = SceneSample(f"{sid}_f{t}", fr, None, {})
                art = webp_codec.encode(samp, per_frame_b)
                t_bytes += art.stored_bytes
                w_arts[t] = art
            w_correct = 0
            w_q_ms = 0.0
            for nd in st["needles"]:
                t0 = perf_counter()
                dec = webp_codec.decode(w_arts[nd["frame_idx"]])
                raw = qa.answer(nd["question"]["question"], image=dec)
                w_q_ms += (perf_counter() - t0) * 1000.0
                w_correct += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
            rows.append({
                "stream_id": sid, "method_name": "webp_per_frame", "total_budget_bytes": total_budget,
                "stored_bytes": t_bytes, "keyframes_stored": STREAM_LEN,
                "needle_qa_accuracy": w_correct / len(st["needles"]),
                "query_latency_ms": w_q_ms / len(st["needles"]),
            })

            # 2. Fair control: WebP + identical keyframe deduplication
            kf_budget = max(128, (total_budget - ptr_bytes) // n_kf)
            wd_bytes = ptr_bytes
            wd_arts = {}
            for slot, f_idx in enumerate(kf_indices):
                # Reuse the same sample_id as webp_per_frame so _candidate_cache hits!
                samp = SceneSample(f"{sid}_f{f_idx}", frames[f_idx], None, {})
                art = webp_codec.encode(samp, kf_budget)
                wd_bytes += art.stored_bytes
                wd_arts[slot] = art
            wd_correct = 0
            wd_q_ms = 0.0
            for nd in st["needles"]:
                slot = frame_map[nd["frame_idx"]]
                t0 = perf_counter()
                dec = webp_codec.decode(wd_arts[slot])
                raw = qa.answer(nd["question"]["question"], image=dec)
                wd_q_ms += (perf_counter() - t0) * 1000.0
                wd_correct += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
            rows.append({
                "stream_id": sid, "method_name": "webp_dedup", "total_budget_bytes": total_budget,
                "stored_bytes": wd_bytes, "keyframes_stored": n_kf,
                "needle_qa_accuracy": wd_correct / len(st["needles"]),
                "query_latency_ms": wd_q_ms / len(st["needles"]),
            })

            # 3. Latent DCT + keyframe dedup
            d_bytes = ptr_bytes
            d_arts = {}
            for slot, f_idx in enumerate(kf_indices):
                samp = SceneSample(f"{sid}_kf{slot}", frames[f_idx], None, {})
                art = dct_codec.encode(samp, kf_budget)
                d_bytes += art.stored_bytes
                d_arts[slot] = art
            d_correct = 0
            d_q_ms = 0.0
            for nd in st["needles"]:
                slot = frame_map[nd["frame_idx"]]
                t0 = perf_counter()
                dec = dct_codec.decode(d_arts[slot])
                raw = qa.answer(nd["question"]["question"], image=dec)
                d_q_ms += (perf_counter() - t0) * 1000.0
                d_correct += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
            rows.append({
                "stream_id": sid, "method_name": "latent_dct_dedup", "total_budget_bytes": total_budget,
                "stored_bytes": d_bytes, "keyframes_stored": n_kf,
                "needle_qa_accuracy": d_correct / len(st["needles"]),
                "query_latency_ms": d_q_ms / len(st["needles"]),
            })

            # 4. Direct VLM Soft-Prefix + keyframe dedup
            if pca_basis is not None:
                sp_bytes = ptr_bytes
                sp_payloads = {}
                sp_metas = {}
                for slot, f_idx in enumerate(kf_indices):
                    toks, info = qa.extract_visual_tokens(frames[f_idx])
                    gh, gw = int(info["grid_thw"][0][1]) // 2, int(info["grid_thw"][0][2]) // 2
                    in_grid = (gh, gw) if gh * gw == toks.shape[0] else None
                    payload, meta = compress_visual_tokens(toks, kf_budget, pca_basis=pca_basis, grid_hw=in_grid)
                    sp_bytes += len(payload)
                    sp_payloads[slot] = payload
                    sp_metas[slot] = meta
                sp_correct = 0
                sp_q_ms = 0.0
                for nd in st["needles"]:
                    slot = frame_map[nd["frame_idx"]]
                    t0 = perf_counter()
                    embeds = decompress_visual_tokens(sp_payloads[slot], pca_basis=pca_basis)
                    raw, _ = qa.answer_from_visual_embeds(
                        nd["question"]["question"],
                        embeds,
                        grid_hw=sp_metas[slot].get("pooled_grid_hw"),
                    )
                    sp_q_ms += (perf_counter() - t0) * 1000.0
                    sp_correct += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
                rows.append({
                    "stream_id": sid, "method_name": "soft_prefix_dedup", "total_budget_bytes": total_budget,
                    "stored_bytes": sp_bytes, "keyframes_stored": n_kf,
                    "needle_qa_accuracy": sp_correct / len(st["needles"]),
                    "query_latency_ms": sp_q_ms / len(st["needles"]),
                })

        print(f"  Completed {sid} (n_kf={n_kf}/{STREAM_LEN})", flush=True)

    # Summarize
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["method_name"], int(r["total_budget_bytes"]))].append(r)
    summary: list[dict] = []
    for (method, budget), grp in sorted(grouped.items()):
        accs = [x["needle_qa_accuracy"] for x in grp]
        lo, hi = bootstrap_ci(accs, f"vniah:{method}:{budget}")
        summary.append({
            "method_name": method,
            "total_budget_bytes": budget,
            "avg_bytes_per_frame": float(np.mean([x["stored_bytes"] for x in grp])) / STREAM_LEN,
            "stored_bytes_mean": float(np.mean([x["stored_bytes"] for x in grp])),
            "keyframes_stored_mean": float(np.mean([x["keyframes_stored"] for x in grp])),
            "needle_qa_accuracy_mean": float(np.mean(accs)),
            "needle_qa_ci95_low": lo,
            "needle_qa_ci95_high": hi,
            "query_latency_ms_mean": float(np.mean([x["query_latency_ms"] for x in grp])),
        })

    # Decompose dedup gain (webp_dedup - webp_per_frame) vs codec gain (latent_dct_dedup - webp_dedup)
    by_mb: dict[tuple[str, int], float] = {
        (r["method_name"], int(r["total_budget_bytes"])): float(r["needle_qa_accuracy_mean"])
        for r in summary
    }
    decomposition: list[dict] = []
    for budget in STREAM_BUDGETS:
        w_pf = by_mb.get(("webp_per_frame", budget))
        w_dd = by_mb.get(("webp_dedup", budget))
        l_dd = by_mb.get(("latent_dct_dedup", budget))
        if w_pf is not None and w_dd is not None and l_dd is not None:
            decomposition.append({
                "total_budget_bytes": budget,
                "webp_per_frame": w_pf,
                "webp_dedup": w_dd,
                "latent_dct_dedup": l_dd,
                "dedup_gain": w_dd - w_pf,
                "codec_gain": l_dd - w_dd,
                "total_gain": l_dd - w_pf,
            })

    write_csv_rows(out / "video_niah_summary.csv", summary)
    (out / "video_niah_results.json").write_text(
        json.dumps({"rows": rows, "summary": summary, "decomposition": decomposition}, indent=2)
    )
    print("\n--- Video NIAH Summary ---", flush=True)
    for r in summary:
        print(
            f"  {r['method_name']:18s} | B={r['total_budget_bytes']:5d} ({r['avg_bytes_per_frame']:5.0f}B/f) | "
            f"kf={r['keyframes_stored_mean']:4.1f}/32 | needle_QA={r['needle_qa_accuracy_mean']:.3f} | "
            f"lat={r['query_latency_ms_mean']:.1f}ms",
            flush=True,
        )
    if decomposition:
        print("\n--- Dedup vs Codec Gain Decomposition ---", flush=True)
        for d in decomposition:
            print(
                f"  B={d['total_budget_bytes']:5d} | dedup_gain={d['dedup_gain']:+.3f} (webp_dedup {d['webp_dedup']:.3f} - webp_pf {d['webp_per_frame']:.3f}) | "
                f"codec_gain={d['codec_gain']:+.3f} (dct_dedup {d['latent_dct_dedup']:.3f} - webp_dedup {d['webp_dedup']:.3f}) | "
                f"total={d['total_gain']:+.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
