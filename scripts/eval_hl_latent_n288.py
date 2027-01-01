#!/usr/bin/env python3
"""Evaluate Heuristic Learning (HL) SD-VAE latent entropy codecs on N=288 & Video-NIAH.

Modes:
  - ``--eval-lossless-n288``: Pure CPU check of frozen Track-1 ``hl_gen4_temp_nc``
    vs ``raw_4bit`` and ``zlib_9`` on held-out ``eval_n288_{256,384}.npz``
    (verifying bit-exact roundtrip on ALL 288 x 2 = 576 latents).
  - ``--track 256|384``: Canonical N=288 QA + RGB/latent PSNR evaluation of
    ``latent_hl_rans`` (Qwen2.5-VL-3B, 8/8 batch parity gate, JSONL checkpointing).
  - ``--video-niah``: Exact same 16 streams x {32f, 64f} Video-NIAH benchmark
    evaluating ``latent_hl_temporal`` with ``kf_indices=stream['kf_indices']``
    under total stream budgets [4096, 8192, 16384] B.
  - ``--finalize``: Pure CPU aggregation + 10,000-draw paired image bootstrap
    BD-Rate / BD-Quality vs ``latent_dct_rans``, ``webp_psnr_fine``,
    ``avif_psnr_fine``, and ``rvq_rans_k32_v2`` (full 6-group + 5-group no-count).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from colab_nextgen_benchmark import bootstrap_ci, normalize_answer, psnr_pil, write_csv_rows
from visual_memory_benchmark.codecs.hl_latent_codec import (
    FROZEN_HL_CONFIG,
    FROZEN_LOSSLESS_4BIT_MODEL,
    compress_4bit_model,
    compress_4bit_raw,
    compress_4bit_zlib,
    compress_temporal_latent_stream,
    decompress_4bit_model,
    decompress_temporal_latent_stream,
    quantize_latent_4bit,
)
from visual_memory_benchmark.codecs.latent_compression import compress_latent, decompress_latent
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.eval.bd_rate import bd_quality, bd_rate, paired_bootstrap_bd_rate
from visual_memory_benchmark.types import SceneSample

SEED = 20260820
N_RESAMPLES = 10000
BUDGETS_256 = (256, 512, 1024, 2048, 4096)
BUDGETS_384 = (1024, 2048, 4096, 8192)
STREAM_BUDGETS = (4096, 8192, 16384)


def _latent_psnr(ref: np.ndarray, rec: np.ndarray) -> float:
    diff = ref.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    dr = max(float(np.max(ref) - np.min(ref)), 1.0)
    return float(10.0 * math.log10((dr * dr) / mse))


def _load_completed(jsonl_path: Path) -> set[str]:
    if not jsonl_path.is_file():
        return set()
    done: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("record_type") == "sample_done":
                    done.add(rec["sample_id"])
            except json.JSONDecodeError:
                continue
    return done


def _bootstrap_ci_arr(values: np.ndarray, seed: str, n_resamples: int = N_RESAMPLES) -> tuple[float, float]:
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    n = values.size
    means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, 2000):
        end = min(start + 2000, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        means[start:end] = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def eval_lossless_n288(out: Path) -> None:
    """Pure CPU held-out N=288 verification of Track-1 frozen lossless 4-bit codec."""
    out.mkdir(parents=True, exist_ok=True)
    cache = REPO_ROOT / "results/hl_latent_cache"
    rows: list[dict] = []
    for label, fname in [("256px (4x32x32)", "eval_n288_256.npz"), ("384px (4x48x48)", "eval_n288_384.npz")]:
        lats = np.load(cache / fname)["latents"].astype(np.float32)
        n = lats.shape[0]
        raw_sz, zlib_sz, hl_sz = [], [], []
        t0 = perf_counter()
        for i in range(n):
            q4, _, _ = quantize_latent_4bit(lats[i])
            raw_b = compress_4bit_raw(q4)
            z_b = compress_4bit_zlib(q4, level=9)
            hl_b = compress_4bit_model(q4, FROZEN_LOSSLESS_4BIT_MODEL)
            rec = decompress_4bit_model(hl_b, FROZEN_LOSSLESS_4BIT_MODEL)
            assert np.array_equal(q4, rec), f"BIT-EXACT MISMATCH on {label} idx={i}!"
            raw_sz.append(len(raw_b))
            zlib_sz.append(len(z_b))
            hl_sz.append(len(hl_b))
        elapsed = perf_counter() - t0
        mr, mz, mh = float(np.mean(raw_sz)), float(np.mean(zlib_sz)), float(np.mean(hl_sz))
        for mname, mb in [("raw_4bit", mr), ("zlib_9", mz), ("hl_gen4_temp_nc", mh)]:
            rows.append({
                "split": label,
                "n_images": n,
                "method": mname,
                "bytes_mean": mb,
                "bytes_std": float(np.std(raw_sz if mname == "raw_4bit" else (zlib_sz if mname == "zlib_9" else hl_sz))),
                "vs_raw_pct": (mb - mr) / mr * 100.0,
                "vs_zlib_pct": (mb - mz) / mz * 100.0,
                "bit_exact_verified": True,
            })
        print(
            f"  [TEST N={n}] {label:16s} | raw={mr:7.1f} B | zlib_9={mz:7.1f} B | "
            f"hl_gen4_temp_nc={mh:7.1f} B ({(mh-mr)/mr*100:+.2f}% vs raw, {(mh-mz)/mz*100:+.2f}% vs zlib) "
            f"| 100% bit-exact ({elapsed:.1f}s)",
            flush=True,
        )
    write_csv_rows(out / "lossless_4bit_test_n288.csv", rows)


def _eval_questions(qa, image: Image.Image, qs: list[dict], use_batch: bool) -> tuple[float, list[dict], float]:
    q_texts = [q["question"] for q in qs]
    if use_batch:
        t0 = perf_counter()
        raws = qa.answer_batch(q_texts, image=image)
        ms = (perf_counter() - t0) * 1000.0
    else:
        raws = []
        ms = 0.0
        for q in q_texts:
            raws.append(qa.answer(q, image=image))
            ms += qa.last_timing_ms.get("end_to_end_ms", 0.0)
    items = []
    correct = 0
    for q, raw in zip(qs, raws):
        pred = normalize_answer(raw, q["answer"])
        ok = pred == q["answer"]
        correct += int(ok)
        items.append({"group": q["group"], "correct": int(ok), "prediction": pred, "expected": q["answer"]})
    return correct / len(qs), items, ms


def run_track(track: str, max_new: int, out: Path) -> None:
    import torch
    from run_nextgen_n288 import _check_batch_parity, stage_canonical_n288
    from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa

    manifest, _ = stage_canonical_n288(REPO_ROOT)
    out.mkdir(parents=True, exist_ok=True)
    image_size = 384 if track == "384" else 256
    budgets = BUDGETS_384 if track == "384" else BUDGETS_256
    method_name = "latent_hl_rans_384" if track == "384" else "latent_hl_rans"
    jsonl_path = out / f"per_scene_hl_{track}.jsonl"
    done_ids = _load_completed(jsonl_path)

    samples: list[SceneSample] = []
    for it in manifest["images"]:
        img = Image.open(REPO_ROOT / it["image_relpath"]).convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
        samples.append(SceneSample(sample_id=f"gqa_{it['image_id']}", image=img, objects=None, metadata={"qa": it["qa"], "image_id": it["image_id"]}))

    pending = [s for s in samples if s.sample_id not in done_ids]
    if max_new > 0:
        pending = pending[:max_new]
    print(f"HL Track {track}px ({method_name}): {len(done_ids)}/{len(samples)} done, running {len(pending)}", flush=True)
    if not pending:
        return

    qa = Qwen25VlMemoryQa()
    use_batch = _check_batch_parity(qa, samples[:2], out)
    codec = RealVisualLatentCodec(method_name=method_name, image_size=image_size, compression_mode="hl_rans")

    t_start = perf_counter()
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for i, s in enumerate(pending, start=1):
            qs = s.metadata["qa"]
            # Encode SD-VAE latent once per image
            lat_t = codec.vae.encode(s.image, image_size=image_size)
            codec._latent_cache[s.sample_id] = lat_t
            lat_np = lat_t.detach().cpu().numpy()[0]

            for b in budgets:
                t0 = perf_counter()
                payload, meta = compress_latent(lat_np, budget_bytes=b, mode="hl_rans")
                enc_ms = (perf_counter() - t0) * 1000.0
                assert len(payload) <= b

                t1 = perf_counter()
                rec_t = decompress_latent(payload)
                rec_np = rec_t.detach().cpu().numpy()[0]
                dec_img = codec.vae.decode(rec_t)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dec_ms = (perf_counter() - t1) * 1000.0

                rgb_psnr = psnr_pil(s.image, dec_img)
                lat_psnr = _latent_psnr(lat_np, rec_np)
                acc, qitems, qms = _eval_questions(qa, dec_img, qs, use_batch)
                row = {
                    "record_type": "row",
                    "sample_id": s.sample_id,
                    "method_name": method_name,
                    "budget_bytes": b,
                    "stored_bytes": len(payload),
                    "latent_h": int(meta["latent_hw"][0]),
                    "scene_qa_accuracy": acc,
                    "psnr": rgb_psnr,
                    "latent_psnr": lat_psnr,
                    "encode_ms": enc_ms,
                    "decode_ms": dec_ms,
                    "qa_ms": qms,
                    "group_results": qitems,
                }
                fh.write(json.dumps(row) + "\n")
            codec._latent_cache.pop(s.sample_id, None)
            fh.write(json.dumps({"record_type": "sample_done", "sample_id": s.sample_id}) + "\n")
            fh.flush()
            if i % 24 == 0 or i == len(pending):
                el = perf_counter() - t_start
                print(f"  [{track}px] {len(done_ids)+i}/{len(samples)} imgs ({el:.1f}s)", flush=True)


def run_video_niah(out: Path) -> None:
    import torch
    from run_nextgen_n288 import stage_canonical_n288
    from run_zero_decode_video_niah import _build_streams
    from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa, SdvVaeAdapter

    manifest, _ = stage_canonical_n288(REPO_ROOT)
    out.mkdir(parents=True, exist_ok=True)
    subset_path = REPO_ROOT / "results/nextgen_pilot/eval_subset.json"
    if subset_path.is_file():
        staged_ids = [str(x) for x in json.loads(subset_path.read_text(encoding="utf-8"))["eval_image_ids"]]
    else:
        staged_ids = [str(x["image_id"]) for x in manifest["images"] if (REPO_ROOT / x["image_relpath"]).is_file()]
    item_by_id = {str(x["image_id"]): x for x in manifest["images"]}
    staged_ids = [i for i in staged_ids if i in item_by_id and (REPO_ROOT / item_by_id[i]["image_relpath"]).is_file()]

    vae = SdvVaeAdapter()
    qa = Qwen25VlMemoryQa()

    # Warmup GPU kernels
    dummy_img = Image.new("RGB", (256, 256), color=(128, 128, 128))
    _ = qa.answer("What is this?", image=dummy_img)
    _ = vae.decode(vae.encode(dummy_img, image_size=256))
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for stream_len, n_needles, include_partial in [(32, 3, False), (64, 4, True)]:
        print(f"\n=== HL Video-NIAH {stream_len}f (16 streams, {n_needles} needles) ===", flush=True)
        streams = _build_streams(REPO_ROOT, manifest, staged_ids, 16, stream_len, n_needles, 0.94, include_partial)
        rows: list[dict] = []
        for s_idx, st in enumerate(streams):
            sid = st["stream_id"]
            frames = st["frames"]
            kf_indices = st["kf_indices"]
            # Encode unique frames into SD-VAE latents once per stream (huge speedup on repeated bg frames)
            f_cache: dict[str, np.ndarray] = {}
            lat_list: list[np.ndarray] = []
            for fr in frames:
                fkey = hashlib.md5(fr.tobytes()).hexdigest()
                arr = f_cache.get(fkey)
                if arr is None:
                    arr = vae.encode(fr, image_size=256).detach().cpu().numpy()[0]
                    f_cache[fkey] = arr
                lat_list.append(arr)
            lats = np.stack(lat_list, axis=0)
            from visual_memory_benchmark.models.hf_adapters import _device
            dev = _device()
            for total_b in STREAM_BUDGETS:
                pkts, meta = compress_temporal_latent_stream(
                    lats,
                    total_b,
                    sim_threshold=0.94,
                    dup_mse_thresh=0.05,
                    kf_indices=kf_indices,
                    cfg=FROZEN_HL_CONFIG,
                )
                assert meta["total_bytes"] <= total_b
                t_dec_all = decompress_temporal_latent_stream(pkts, cfg=FROZEN_HL_CONFIG)
                corr = 0
                lat_ms = 0.0
                for nd in st["needles"]:
                    fidx = nd["frame_idx"]
                    t0 = perf_counter()
                    rec_t = torch.from_numpy(t_dec_all[fidx : fidx + 1]).to(dev)
                    dec_img = vae.decode(rec_t)
                    raw = qa.answer(nd["question"]["question"], image=dec_img)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    lat_ms += (perf_counter() - t0) * 1000.0
                    corr += int(normalize_answer(raw, nd["question"]["answer"]) == nd["question"]["answer"])
                rows.append({
                    "stream_id": sid,
                    "stream_len": stream_len,
                    "method_name": "latent_hl_temporal",
                    "total_budget_bytes": total_b,
                    "stored_bytes": meta["total_bytes"],
                    "keyframes_stored": meta["n_keyframes"],
                    "tile_delta_frames": meta["n_tile_deltas"],
                    "dup_frames": meta["n_dups"],
                    "needle_qa_accuracy": corr / n_needles,
                    "query_latency_ms": lat_ms / n_needles,
                })
            if (s_idx + 1) % 4 == 0:
                print(f"  Completed {s_idx+1}/16 streams ({stream_len}f)", flush=True)

        grouped: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            grouped[int(r["total_budget_bytes"])].append(r)
        summary: list[dict] = []
        for budget in sorted(grouped):
            grp = grouped[budget]
            accs = [x["needle_qa_accuracy"] for x in grp]
            lo, hi = bootstrap_ci(accs, f"hl_vniah:{stream_len}:{budget}")
            rec = {
                "stream_len": stream_len,
                "method_name": "latent_hl_temporal",
                "total_budget_bytes": budget,
                "avg_bytes_per_frame": float(np.mean([x["stored_bytes"] for x in grp])) / stream_len,
                "stored_bytes_mean": float(np.mean([x["stored_bytes"] for x in grp])),
                "keyframes_stored_mean": float(np.mean([x["keyframes_stored"] for x in grp])),
                "tile_delta_frames_mean": float(np.mean([x["tile_delta_frames"] for x in grp])),
                "dup_frames_mean": float(np.mean([x["dup_frames"] for x in grp])),
                "needle_qa_accuracy_mean": float(np.mean(accs)),
                "needle_qa_ci95_low": lo,
                "needle_qa_ci95_high": hi,
                "query_latency_ms_mean": float(np.mean([x["query_latency_ms"] for x in grp])),
            }
            summary.append(rec)
            print(
                f"  latent_hl_temporal | B={budget:5d} ({rec['avg_bytes_per_frame']:5.1f}B/f) | "
                f"kf={rec['keyframes_stored_mean']:.2f} td={rec['tile_delta_frames_mean']:.2f} dup={rec['dup_frames_mean']:.2f} | "
                f"QA={rec['needle_qa_accuracy_mean']:.3f} [{lo:.3f},{hi:.3f}] | lat={rec['query_latency_ms_mean']:.1f}ms",
                flush=True,
            )
        write_csv_rows(out / f"video_niah_hl_{stream_len}f_summary.csv", summary)
        (out / f"video_niah_hl_{stream_len}f_results.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")


def _load_csv_per_scene(path: Path, method_names: set[str]) -> dict[str, dict[int, dict[str, dict]]]:
    out: dict[str, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m = r["method_name"]
            if m not in method_names:
                continue
            if r.get("status") == "infeasible" or not r.get("scene_qa_accuracy"):
                continue
            out[m][int(float(r["budget_bytes"]))][r["sample_id"]] = {
                "stored_bytes": float(r["stored_bytes"]),
                "scene_qa_accuracy": float(r["scene_qa_accuracy"]),
                "psnr": float(r["psnr"]) if r.get("psnr") else None,
            }
    return out


def _load_nocount_curve(func_csv: Path, method_name: str) -> tuple[list[float], list[float]]:
    if not func_csv.is_file():
        return [], []
    by_b: dict[int, tuple[float, float]] = {}
    with func_csv.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method_name"] != method_name or r["functional_group"] == "count":
                continue
            b = int(float(r["budget_bytes"]))
            nq = float(r.get("n_questions") or r.get("n_images") or 0.0)
            acc = float(r["qa_accuracy_mean"])
            w_sum, q_sum = by_b.get(b, (0.0, 0.0))
            by_b[b] = (w_sum + nq * acc, q_sum + nq)
    bs = sorted(by_b)
    return [float(b) for b in bs], [by_b[b][0] / by_b[b][1] for b in bs]


def finalize(out: Path) -> None:
    """Aggregate JSONL -> CSVs + 10k paired bootstrap BD-Rate / BD-Quality (6g + 5g no-count)."""
    for track in ("256", "384"):
        jsonl_path = out / f"per_scene_hl_{track}.jsonl"
        if not jsonl_path.is_file():
            continue
        rows_map: dict[tuple[str, int], dict] = {}
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("record_type") == "row":
                    rows_map[(rec["sample_id"], int(rec["budget_bytes"]))] = rec
        rows = list(rows_map.values())
        method_name = "latent_hl_rans_384" if track == "384" else "latent_hl_rans"

        flat_rows = [
            {k: v for k, v in r.items() if k not in ("record_type", "group_results")}
            for r in sorted(rows, key=lambda x: (int(x["budget_bytes"]), x["sample_id"]))
        ]
        write_csv_rows(out / f"per_scene_hl_n288_{track}.csv", flat_rows)

        # Functional group summary
        fg_map: dict[tuple[int, str], list[tuple[str, int]]] = defaultdict(list)
        by_b: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            b = int(r["budget_bytes"])
            by_b[b].append(r)
            for item in r.get("group_results", []):
                fg_map[(b, item["group"])].append((r["sample_id"], int(item["correct"])))

        fg_rows: list[dict] = []
        nocount_by_b: dict[int, float] = {}
        for b in sorted(by_b):
            nc_hits, nc_n = 0, 0
            for grp_name in sorted({g for bb, g in fg_map if bb == b}):
                vals = np.array([c for _, c in fg_map[(b, grp_name)]], dtype=np.float64)
                lo, hi = _bootstrap_ci_arr(vals, f"{SEED}:hl:{track}:{b}:{grp_name}")
                fg_rows.append({
                    "method_name": method_name,
                    "budget_bytes": b,
                    "functional_group": grp_name,
                    "n_questions": int(vals.size),
                    "qa_accuracy_mean": float(vals.mean()),
                    "ci95_low": lo,
                    "ci95_high": hi,
                })
                if grp_name != "count":
                    nc_hits += int(vals.sum())
                    nc_n += int(vals.size)
            nocount_by_b[b] = nc_hits / max(1, nc_n)
        write_csv_rows(out / f"functional_group_hl_n288_{track}.csv", fg_rows)

        agg_rows: list[dict] = []
        for b in sorted(by_b):
            grp = by_b[b]
            qas = np.array([float(x["scene_qa_accuracy"]) for x in grp], dtype=np.float64)
            lo, hi = _bootstrap_ci_arr(qas, f"{SEED}:hl:{track}:{b}")
            agg_rows.append({
                "method_name": method_name,
                "budget_bytes": b,
                "n_images": len(grp),
                "stored_bytes_mean": float(np.mean([float(x["stored_bytes"]) for x in grp])),
                "scene_qa_accuracy_mean": float(qas.mean()),
                "scene_qa_accuracy_ci95_low": lo,
                "scene_qa_accuracy_ci95_high": hi,
                "nocount_qa_accuracy_mean": nocount_by_b[b],
                "psnr_mean": float(np.mean([float(x["psnr"]) for x in grp])),
                "latent_psnr_mean": float(np.mean([float(x["latent_psnr"]) for x in grp])),
                "encode_ms_mean": float(np.mean([float(x["encode_ms"]) for x in grp])),
                "decode_ms_mean": float(np.mean([float(x["decode_ms"]) for x in grp])),
                "qa_ms_mean": float(np.mean([float(x["qa_ms"]) for x in grp])),
            })
        write_csv_rows(out / f"aggregate_hl_n288_{track}.csv", agg_rows)

        # BD-Rate & BD-Quality against canonical baselines
        ext_ng = _load_csv_per_scene(
            REPO_ROOT / f"results/nextgen_n288/per_scene_{track}.csv",
            {"latent_dct_rans_384", "webp_psnr_fine_384"} if track == "384" else {"latent_dct_rans", "webp_psnr_fine"},
        )
        ext_zd = _load_csv_per_scene(
            REPO_ROOT / f"results/zero_decode_n288/per_scene_n288_{track}.csv",
            {"avif_psnr_fine_384"} if track == "384" else {"avif_psnr_fine", "rvq_rans_k32_v2"},
        )
        hl_map: dict[int, dict[str, dict]] = defaultdict(dict)
        for r in rows:
            hl_map[int(r["budget_bytes"])][r["sample_id"]] = {
                "stored_bytes": float(r["stored_bytes"]),
                "scene_qa_accuracy": float(r["scene_qa_accuracy"]),
                "psnr": float(r["psnr"]),
            }

        anchors: dict[str, tuple[dict[int, dict[str, dict]], Path]] = {}
        for k, v in ext_ng.items():
            anchors[k] = (v, REPO_ROOT / f"results/nextgen_n288/functional_group_{track}.csv")
        for k, v in ext_zd.items():
            anchors[k] = (v, REPO_ROOT / f"results/zero_decode_n288/functional_group_n288_{track}.csv")

        bd_report: dict[str, dict] = {}
        for anc_name, (anc_map, anc_fg_csv) in anchors.items():
            common_b = sorted(set(hl_map) & set(anc_map))
            kept_b = [b for b in common_b if len(set(hl_map[b]) & set(anc_map[b])) >= 230]
            if len(kept_b) < 2:
                continue
            shared_ids = sorted(set.intersection(*(set(hl_map[b]) & set(anc_map[b]) for b in kept_b)))
            if len(shared_ids) < 200:
                continue
            r_hl = np.array([[hl_map[b][sid]["stored_bytes"] for b in kept_b] for sid in shared_ids], dtype=np.float64)
            q_hl = np.array([[hl_map[b][sid]["scene_qa_accuracy"] for b in kept_b] for sid in shared_ids], dtype=np.float64)
            r_anc = np.array([[anc_map[b][sid]["stored_bytes"] for b in kept_b] for sid in shared_ids], dtype=np.float64)
            q_anc = np.array([[anc_map[b][sid]["scene_qa_accuracy"] for b in kept_b] for sid in shared_ids], dtype=np.float64)
            res = paired_bootstrap_bd_rate(
                r_anc, q_anc, r_hl, q_hl,
                n_resamples=N_RESAMPLES,
                seed=int(hashlib.sha256(f"{SEED}:hl_bd:{track}:{anc_name}".encode()).hexdigest()[:8], 16),
            )
            res["anchor"] = anc_name
            res["budgets"] = kept_b
            res["n_paired"] = len(shared_ids)

            # RGB PSNR BD-Rate / BD-PSNR when anchor has PSNR
            if all(anc_map[b][sid].get("psnr") is not None for b in kept_b for sid in shared_ids[:10]):
                try:
                    p_hl = np.mean([[hl_map[b][sid]["psnr"] for sid in shared_ids] for b in kept_b], axis=1)
                    p_anc = np.mean([[anc_map[b][sid]["psnr"] for sid in shared_ids] for b in kept_b], axis=1)
                    rr_hl = r_hl.mean(axis=0)
                    rr_anc = r_anc.mean(axis=0)
                    res["psnr_bd_rate_pct"] = bd_rate(rr_anc, p_anc, rr_hl, p_hl)
                    res["psnr_bd_quality_db"] = bd_quality(rr_anc, p_anc, rr_hl, p_hl)
                except Exception:
                    pass

            # De-confounded 5-group no-count BD-Quality (point estimate from functional_group CSVs)
            anc_bs, anc_nc = _load_nocount_curve(anc_fg_csv, anc_name)
            nc_common = [b for b in kept_b if b in set(int(x) for x in anc_bs)]
            if len(nc_common) >= 2:
                anc_nc_map = {int(b): v for b, v in zip(anc_bs, anc_nc)}
                rr_hl = r_hl.mean(axis=0)[[kept_b.index(b) for b in nc_common]]
                rr_anc = r_anc.mean(axis=0)[[kept_b.index(b) for b in nc_common]]
                qq_hl = np.array([nocount_by_b[b] for b in nc_common], dtype=np.float64)
                qq_anc = np.array([anc_nc_map[b] for b in nc_common], dtype=np.float64)
                res["nocount_bd_quality"] = bd_quality(rr_anc, qq_anc, rr_hl, qq_hl)
                res["nocount_bd_rate_pct"] = bd_rate(rr_anc, qq_anc, rr_hl, qq_hl)

            bd_report[f"{method_name}__vs__{anc_name}"] = res

        (out / f"bd_rate_hl_n288_{track}.json").write_text(json.dumps(bd_report, indent=2), encoding="utf-8")
        print(f"\n=== HL N=288 {track}px Aggregate ===", flush=True)
        for r in agg_rows:
            print(
                f"  B={r['budget_bytes']:4d} | bytes={r['stored_bytes_mean']:6.1f} | QA={r['scene_qa_accuracy_mean']:.4f} "
                f"(no-cnt={r['nocount_qa_accuracy_mean']:.4f}) | rgbPSNR={r['psnr_mean']:.2f}dB | latPSNR={r['latent_psnr_mean']:.2f}dB",
                flush=True,
            )
        print(f"=== HL N=288 {track}px BD-Rate / BD-Quality ===", flush=True)
        for k, v in bd_report.items():
            print(
                f"  {k}: BD-Q={v.get('bd_quality')} [{v.get('bd_quality_ci95_low')},{v.get('bd_quality_ci95_high')}] "
                f"| BD-R={v.get('bd_rate_pct')} | PSNR-BD-R={v.get('psnr_bd_rate_pct')} | PSNR-BD-Q={v.get('psnr_bd_quality_db')} "
                f"| nocnt-BD-Q={v.get('nocount_bd_quality')}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-lossless-n288", action="store_true")
    parser.add_argument("--track", choices=("256", "384"), default="")
    parser.add_argument("--video-niah", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument("--output", default="results/hl_latent_n288")
    args = parser.parse_args()

    out = Path(args.output)
    if args.eval_lossless_n288:
        eval_lossless_n288(out)
    if args.track:
        run_track(args.track, args.max_new, out)
    if args.video_niah:
        run_video_niah(out)
    if args.finalize:
        finalize(out)


if __name__ == "__main__":
    main()
