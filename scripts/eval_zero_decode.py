#!/usr/bin/env python3
"""Evaluate Zero-Decode Native Visual Memory Codecs (N=48 ablation & N=288 formal).

Supports:
  - --subset n48|n288 at --track 256|384
  - Multiple --checkpoints name=path.pt evaluated in one pass (sharing ViT extraction!)
  - Optional --eval-avif to run avif_psnr_fine anchor on the same subset/track
  - Optional --bench-latency to measure warmed single-Q and 4-Q end-to-end latencies
    across webp_psnr_fine, latent_dct_rans, vlm_soft_prefix_pca, and neural zero-decode
  - Automatic 8/8 batch-vs-sequential parity gate for answer_batch_from_visual_embeds
  - Per-image JSONL checkpointing with auto-resume (--max-new) and --finalize
    (10,000-draw paired bootstrap BD-Rate & BD-Quality against external baseline CSVs).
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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from colab_nextgen_benchmark import normalize_answer, psnr_pil, write_csv_rows
from visual_memory_benchmark.codecs.image_memory import (
    FINE_QUALITIES,
    FINE_RESOLUTIONS,
    PillowImageCodec,
)
from visual_memory_benchmark.codecs.neural_visual_memory import load_neural_codec_checkpoint
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.eval.bd_rate import paired_bootstrap_bd_rate
from visual_memory_benchmark.types import SceneSample

SEED = 20260820
N_RESAMPLES = 10000
ZD_BUDGETS = (256, 512, 1024, 2048, 4096)
AVIF_BUDGETS_256 = (256, 512, 1024, 2048, 4096, 8192)
AVIF_BUDGETS_384 = (1024, 2048, 4096, 8192)


def _load_completed(jsonl_path: Path, method_tag: str) -> set[str]:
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
                if rec.get("record_type") == "sample_done" and rec.get("method_name") == method_tag:
                    done.add(rec["sample_id"])
            except json.JSONDecodeError:
                continue
    return done


def _bootstrap_ci(values: np.ndarray, seed: str, n_resamples: int = N_RESAMPLES) -> tuple[float, float]:
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    n = values.size
    means = np.empty(n_resamples, dtype=np.float64)
    step = 2000
    for start in range(0, n_resamples, step):
        end = min(start + step, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        means[start:end] = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _load_samples(subset: str, image_size: int) -> list[SceneSample]:
    manifest = json.loads((REPO_ROOT / "data/gqa/formal_n288_manifest.json").read_text(encoding="utf-8"))
    if subset == "n48":
        sub = json.loads((REPO_ROOT / "results/nextgen_pilot/eval_subset.json").read_text(encoding="utf-8"))
        keep = set(str(x) for x in sub["eval_image_ids"])
        items = [it for it in manifest["images"] if str(it["image_id"]) in keep]
        assert len(items) == 48, f"Expected 48 N48 images, found {len(items)}"
    else:
        items = manifest["images"]
        assert len(items) == 288, f"Expected 288 N288 images, found {len(items)}"

    samples: list[SceneSample] = []
    for it in items:
        img = Image.open(REPO_ROOT / it["image_relpath"]).convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
        samples.append(SceneSample(sample_id=f"gqa_{it['image_id']}", image=img, objects=None, metadata={"qa": it["qa"], "image_id": it["image_id"]}))
    return samples


def _check_embed_batch_parity(qa, model, sample_pair: list[tuple[SceneSample, np.ndarray, tuple[int, int]]], out: Path, tag: str) -> bool:
    parity_path = out / f"embed_batch_parity_{tag}.json"
    if parity_path.is_file():
        return bool(json.loads(parity_path.read_text(encoding="utf-8")).get("use_batch", False))

    matches = 0
    total = 0
    seq_ms = 0.0
    bat_ms = 0.0
    details = []
    for s, toks, ghw in sample_pair[:2]:
        payload, _ = model.encode_tokens(toks, 1024, grid_hw=ghw)
        embeds, dmeta = model.decode_payload(payload)
        pghw = dmeta.get("pooled_grid_hw")
        qs = s.metadata["qa"]
        q_texts = [q["question"] for q in qs]

        t0 = perf_counter()
        seq_raw = [qa.answer_from_visual_embeds(q, embeds, grid_hw=pghw)[0] for q in q_texts]
        seq_ms += (perf_counter() - t0) * 1000.0
        t1 = perf_counter()
        bat_raw, _ = qa.answer_batch_from_visual_embeds(q_texts, embeds, grid_hw=pghw)
        bat_ms += (perf_counter() - t1) * 1000.0
        for q, sr, br in zip(qs, seq_raw, bat_raw):
            ok = normalize_answer(sr, q["answer"]) == normalize_answer(br, q["answer"])
            matches += int(ok)
            total += 1
            details.append({"sample_id": s.sample_id, "q": q["question"], "seq": sr, "bat": br, "match": ok})

    use_batch = (matches == total) and (bat_ms < seq_ms)
    report = {
        "matches": matches, "total": total, "seq_ms": seq_ms, "bat_ms": bat_ms,
        "speedup": seq_ms / max(bat_ms, 1e-6), "use_batch": use_batch, "details": details,
    }
    parity_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Embed batch parity [{tag}]: {matches}/{total} exact | seq={seq_ms:.0f}ms vs bat={bat_ms:.0f}ms ({report['speedup']:.2f}x) -> use_batch={use_batch}", flush=True)
    return use_batch


def _eval_embeds(qa, embeds: np.ndarray, grid_hw: tuple[int, int] | None, qs: list[dict], use_batch: bool) -> tuple[float, list[dict], float]:
    q_texts = [q["question"] for q in qs]
    if use_batch:
        raws, timing = qa.answer_batch_from_visual_embeds(q_texts, embeds, grid_hw=grid_hw)
        ms = float(timing["prefill_and_gen_ms"])
    else:
        raws = []
        ms = 0.0
        for q in q_texts:
            r, t = qa.answer_from_visual_embeds(q, embeds, grid_hw=grid_hw)
            raws.append(r)
            ms += float(t["prefill_and_gen_ms"])
    items = []
    correct = 0
    for q, raw in zip(qs, raws):
        pred = normalize_answer(raw, q["answer"])
        ok = pred == q["answer"]
        correct += int(ok)
        items.append({"group": q["group"], "correct": int(ok), "prediction": pred, "expected": q["answer"]})
    return correct / len(qs), items, ms


def run_zero_decode_eval(args: argparse.Namespace) -> None:
    from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa

    image_size = 384 if args.track == "384" else 256
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args.subset, image_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: list[tuple[str, object]] = []
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        m = load_neural_codec_checkpoint(path, device=device)
        models.append((name, m))

    qa = Qwen25VlMemoryQa()
    jsonl_path = out / f"per_scene_{args.subset}_{args.track}.jsonl"

    # Pre-check which (method, sample) pairs need work
    pending_by_method: dict[str, set[str]] = {}
    all_needed_sids: set[str] = set()
    for name, _ in models:
        done = _load_completed(jsonl_path, name)
        pend = [s.sample_id for s in samples if s.sample_id not in done]
        if args.max_new > 0:
            pend = pend[: args.max_new]
        pending_by_method[name] = set(pend)
        all_needed_sids.update(pend)
        print(f"Method {name} ({args.subset}, {args.track}px): {len(done)}/{len(samples)} done, running {len(pend)} now", flush=True)

    if not all_needed_sids:
        return

    # Extract ViT tokens once per needed sample (shared across all checkpoints!)
    use_batch_map: dict[str, bool] = {}
    tok_map: dict[str, tuple[np.ndarray, tuple[int, int], float]] = {}
    for s in samples[:2]:
        arr, info = qa.extract_visual_tokens(s.image)
        gh, gw = int(info["grid_thw"][0][1]) // 2, int(info["grid_thw"][0][2]) // 2
        tok_map[s.sample_id] = (arr, (gh, gw), float(info["vit_ms"]))

    for name, m in models:
        pair = [(s, tok_map[s.sample_id][0], tok_map[s.sample_id][1]) for s in samples[:2]]
        use_batch_map[name] = False if args.no_batch else _check_embed_batch_parity(qa, m, pair, out, name)

    t_start = perf_counter()
    processed = 0
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for s in samples:
            active_models = [(name, m) for name, m in models if s.sample_id in pending_by_method[name]]
            if not active_models:
                continue
            if s.sample_id not in tok_map:
                arr, info = qa.extract_visual_tokens(s.image)
                gh, gw = int(info["grid_thw"][0][1]) // 2, int(info["grid_thw"][0][2]) // 2
                tok_map[s.sample_id] = (arr, (gh, gw), float(info["vit_ms"]))
            toks, ghw, vit_ms = tok_map[s.sample_id]
            qs = s.metadata["qa"]

            for name, m in active_models:
                ub = use_batch_map[name]
                cache: dict[str, tuple[float, list[dict], float, float]] = {}
                for b in ZD_BUDGETS:
                    t0 = perf_counter()
                    payload, meta = m.encode_tokens(toks, b, grid_hw=ghw)
                    enc_ms = (perf_counter() - t0) * 1000.0
                    h = hashlib.sha1(payload).hexdigest()
                    if h in cache:
                        acc, qitems, qms, dec_ms = cache[h]
                    else:
                        t1 = perf_counter()
                        embeds, dmeta = m.decode_payload(payload)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        dec_ms = (perf_counter() - t1) * 1000.0
                        acc, qitems, qms = _eval_embeds(qa, embeds, dmeta.get("pooled_grid_hw"), qs, ub)
                        cache[h] = (acc, qitems, qms, dec_ms)
                    row = {
                        "record_type": "row",
                        "sample_id": s.sample_id,
                        "method_name": name,
                        "budget_bytes": b,
                        "stored_bytes": len(payload),
                        "scene_qa_accuracy": acc,
                        "psnr": None,
                        "encode_ms": enc_ms,
                        "decode_ms": dec_ms,
                        "qa_ms": qms,
                        "vit_ms": vit_ms,
                        "num_visual_tokens": meta.get("num_visual_tokens"),
                        "group_results": qitems,
                    }
                    fh.write(json.dumps(row) + "\n")
                fh.write(json.dumps({"record_type": "sample_done", "method_name": name, "sample_id": s.sample_id}) + "\n")
            fh.flush()
            processed += 1
            # Free token array immediately unless needed for parity check
            if s.sample_id not in {samples[0].sample_id, samples[1].sample_id}:
                tok_map.pop(s.sample_id, None)
            if processed % 16 == 0 or processed == len(all_needed_sids):
                elapsed = perf_counter() - t_start
                print(f"  Zero-decode progress: {processed}/{len(all_needed_sids)} imgs ({elapsed:.0f}s)", flush=True)


def run_avif_anchor(args: argparse.Namespace) -> None:
    from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa

    image_size = 384 if args.track == "384" else 256
    budgets = AVIF_BUDGETS_384 if args.track == "384" else AVIF_BUDGETS_256
    method_name = "avif_psnr_fine_384" if args.track == "384" else "avif_psnr_fine"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args.subset, image_size)
    jsonl_path = out / f"per_scene_{args.subset}_{args.track}.jsonl"

    # Verify AVIF support in Pillow
    try:
        import pillow_avif  # noqa: F401
    except ImportError:
        pass
    if "AVIF" not in Image.registered_extensions().values():
        # Force check via BytesIO save
        from io import BytesIO
        buf = BytesIO()
        Image.new("RGB", (16, 16)).save(buf, format="AVIF", quality=50)

    done = _load_completed(jsonl_path, method_name)
    pending = [s for s in samples if s.sample_id not in done]
    if args.max_new > 0:
        pending = pending[: args.max_new]
    print(f"AVIF anchor {method_name} ({args.subset}): {len(done)}/{len(samples)} done, running {len(pending)}", flush=True)
    if not pending:
        return

    qa = Qwen25VlMemoryQa()
    codec = PillowImageCodec(
        method_name,
        image_size,
        "AVIF",
        resolutions=FINE_RESOLUTIONS,
        qualities=(100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 1),
        selection_mode="psnr",
    )
    t_start = perf_counter()
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for i, s in enumerate(pending, start=1):
            qs = s.metadata["qa"]
            cache: dict[str, tuple[float, list[dict], float, float, float]] = {}
            for b in budgets:
                t0 = perf_counter()
                try:
                    art = codec.encode(s, b)
                except ValueError:
                    # Infeasible budget for AVIF (e.g., 256 B) — log explicitly without crashing
                    fh.write(json.dumps({
                        "record_type": "row", "sample_id": s.sample_id, "method_name": method_name,
                        "budget_bytes": b, "stored_bytes": None, "scene_qa_accuracy": None,
                        "status": "infeasible", "group_results": [],
                    }) + "\n")
                    continue
                enc_ms = (perf_counter() - t0) * 1000.0
                h = hashlib.sha1(art.payload).hexdigest()
                if h in cache:
                    acc, qitems, qms, pval, dec_ms = cache[h]
                else:
                    t1 = perf_counter()
                    rec = codec.decode(art)
                    dec_ms = (perf_counter() - t1) * 1000.0
                    raws = qa.answer_batch([q["question"] for q in qs], image=rec)
                    qms = float(qa.last_timing_ms.get("end_to_end_ms", 0.0))
                    qitems = []
                    corr = 0
                    for q, raw in zip(qs, raws):
                        pred = normalize_answer(raw, q["answer"])
                        ok = pred == q["answer"]
                        corr += int(ok)
                        qitems.append({"group": q["group"], "correct": int(ok), "prediction": pred, "expected": q["answer"]})
                    acc = corr / len(qs)
                    pval = psnr_pil(s.image, rec)
                    cache[h] = (acc, qitems, qms, pval, dec_ms)
                fh.write(json.dumps({
                    "record_type": "row", "sample_id": s.sample_id, "method_name": method_name,
                    "budget_bytes": b, "stored_bytes": art.stored_bytes, "scene_qa_accuracy": acc,
                    "status": "ok", "psnr": pval, "encode_ms": enc_ms, "decode_ms": dec_ms, "qa_ms": qms,
                    "group_results": qitems,
                }) + "\n")
            fh.write(json.dumps({"record_type": "sample_done", "method_name": method_name, "sample_id": s.sample_id}) + "\n")
            fh.flush()
            if i % 24 == 0 or i == len(pending):
                print(f"  AVIF progress: {len(done)+i}/{len(samples)} ({perf_counter()-t_start:.0f}s)", flush=True)


def run_latency_bench(args: argparse.Namespace) -> None:
    """Apples-to-apples warmed single-Q and 4-Q query latency benchmark on the SAME GPU."""
    from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa
    from visual_memory_benchmark.codecs.vlm_soft_prefix import PcaBasis, compress_visual_tokens, decompress_visual_tokens

    image_size = 384 if args.track == "384" else 256
    samples = _load_samples("n48", image_size)[:16]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    qa = Qwen25VlMemoryQa()
    webp_codec = PillowImageCodec("webp_psnr_fine", image_size, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr")
    dct_codec = RealVisualLatentCodec("latent_dct_rans", image_size, compression_mode="dct_rans")

    pca_basis = None
    pca_path = REPO_ROOT / "results/nextgen_pilot/pca_basis.npz"
    if pca_path.is_file():
        z = np.load(pca_path)
        pca_basis = PcaBasis(mean=z["mean"], components=z["components"])

    models = []
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        models.append((name, load_neural_codec_checkpoint(path, device=device)))

    # Warm up all kernels on sample 0
    s0 = samples[0]
    q0 = s0.metadata["qa"][0]["question"]
    w_art0 = webp_codec.encode(s0, 2048)
    _ = qa.answer(q0, image=webp_codec.decode(w_art0))
    d_art0 = dct_codec.encode(s0, 2048)
    _ = qa.answer(q0, image=dct_codec.decode(d_art0))
    t0_arr, info0 = qa.extract_visual_tokens(s0.image)
    gh0, gw0 = int(info0["grid_thw"][0][1]) // 2, int(info0["grid_thw"][0][2]) // 2
    for _, m in models:
        p0, _ = m.encode_tokens(t0_arr, 2048, grid_hw=(gh0, gw0))
        e0, dm0 = m.decode_payload(p0)
        _ = qa.answer_from_visual_embeds(q0, e0, grid_hw=dm0.get("pooled_grid_hw"))

    rows: list[dict] = []
    budget = 2048

    def _measure_rgb(label: str, codec) -> None:
        dec_list, qa1_list, qa4_list = [], [], []
        for s in samples:
            art = codec.encode(s, budget)
            qs = [q["question"] for q in s.metadata["qa"]]
            t0 = perf_counter()
            img = codec.decode(art)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dec_ms = (perf_counter() - t0) * 1000.0
            _ = qa.answer(qs[0], image=img)
            qa1_ms = float(qa.last_timing_ms["end_to_end_ms"])
            _ = qa.answer_batch(qs, image=img)
            qa4_ms = float(qa.last_timing_ms["end_to_end_ms"])
            dec_list.append(dec_ms)
            qa1_list.append(qa1_ms)
            qa4_list.append(qa4_ms)
        rows.append({
            "method_name": label,
            "track": image_size,
            "budget_bytes": budget,
            "decode_ms": float(np.mean(dec_list)),
            "qa_1q_ms": float(np.mean(qa1_list)),
            "total_1q_ms": float(np.mean(dec_list) + np.mean(qa1_list)),
            "total_4q_batched_ms": float(np.mean(dec_list) + np.mean(qa4_list)),
        })

    _measure_rgb(f"webp_psnr_fine{'_384' if image_size == 384 else ''}", webp_codec)
    _measure_rgb(f"latent_dct_rans{'_384' if image_size == 384 else ''}", dct_codec)

    if pca_basis is not None:
        dec_list, qa1_list, qa4_list = [], [], []
        for s in samples:
            arr, info = qa.extract_visual_tokens(s.image)
            gh, gw = int(info["grid_thw"][0][1]) // 2, int(info["grid_thw"][0][2]) // 2
            payload, meta = compress_visual_tokens(arr, budget, pca_basis=pca_basis, grid_hw=(gh, gw))
            qs = [q["question"] for q in s.metadata["qa"]]
            t0 = perf_counter()
            emb = decompress_visual_tokens(payload, pca_basis=pca_basis)
            dec_ms = (perf_counter() - t0) * 1000.0
            _, t1 = qa.answer_from_visual_embeds(qs[0], emb, grid_hw=meta.get("pooled_grid_hw"))
            _, t4 = qa.answer_batch_from_visual_embeds(qs, emb, grid_hw=meta.get("pooled_grid_hw"))
            dec_list.append(dec_ms)
            qa1_list.append(float(t1["prefill_and_gen_ms"]))
            qa4_list.append(float(t4["prefill_and_gen_ms"]))
        rows.append({
            "method_name": "vlm_soft_prefix_pca",
            "track": image_size,
            "budget_bytes": budget,
            "decode_ms": float(np.mean(dec_list)),
            "qa_1q_ms": float(np.mean(qa1_list)),
            "total_1q_ms": float(np.mean(dec_list) + np.mean(qa1_list)),
            "total_4q_batched_ms": float(np.mean(dec_list) + np.mean(qa4_list)),
        })

    for name, m in models:
        dec_list, qa1_list, qa4_list = [], [], []
        for s in samples:
            arr, info = qa.extract_visual_tokens(s.image)
            gh, gw = int(info["grid_thw"][0][1]) // 2, int(info["grid_thw"][0][2]) // 2
            payload, _ = m.encode_tokens(arr, budget, grid_hw=(gh, gw))
            qs = [q["question"] for q in s.metadata["qa"]]
            t0 = perf_counter()
            emb, dm = m.decode_payload(payload)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dec_ms = (perf_counter() - t0) * 1000.0
            _, t1 = qa.answer_from_visual_embeds(qs[0], emb, grid_hw=dm.get("pooled_grid_hw"))
            _, t4 = qa.answer_batch_from_visual_embeds(qs, emb, grid_hw=dm.get("pooled_grid_hw"))
            dec_list.append(dec_ms)
            qa1_list.append(float(t1["prefill_and_gen_ms"]))
            qa4_list.append(float(t4["prefill_and_gen_ms"]))
        rows.append({
            "method_name": name,
            "track": image_size,
            "budget_bytes": budget,
            "decode_ms": float(np.mean(dec_list)),
            "qa_1q_ms": float(np.mean(qa1_list)),
            "total_1q_ms": float(np.mean(dec_list) + np.mean(qa1_list)),
            "total_4q_batched_ms": float(np.mean(dec_list) + np.mean(qa4_list)),
        })

    out_path = out / f"latency_bench_{image_size}.csv"
    write_csv_rows(out_path, rows)
    print(f"\n=== Warmed Latency Bench ({image_size}px, B={budget}B, 16 imgs) ===", flush=True)
    webp_1q = rows[0]["total_1q_ms"]
    dct_1q = rows[1]["total_1q_ms"]
    for r in rows:
        print(
            f"  {r['method_name']:24s} | dec={r['decode_ms']:6.2f}ms | 1Q={r['total_1q_ms']:6.1f}ms ({webp_1q/r['total_1q_ms']:.2f}x vs WebP, {dct_1q/r['total_1q_ms']:.2f}x vs DCT) | 4Q_bat={r['total_4q_batched_ms']:6.1f}ms",
            flush=True,
        )


def _load_external_baseline(csv_path: Path, keep_methods: set[str], keep_ids: set[str] | None = None) -> list[dict]:
    if not csv_path.is_file():
        return []
    out = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method_name"] not in keep_methods:
                continue
            if keep_ids is not None and r["sample_id"] not in keep_ids:
                continue
            if r.get("scene_qa_accuracy") in ("", None):
                continue
            out.append({
                "sample_id": r["sample_id"],
                "method_name": r["method_name"],
                "budget_bytes": int(r["budget_bytes"]),
                "stored_bytes": float(r["stored_bytes"]),
                "scene_qa_accuracy": float(r["scene_qa_accuracy"]),
                "qa_ms": float(r["qa_ms"]) if r.get("qa_ms") not in ("", None) else None,
                "decode_ms": float(r["decode_ms"]) if r.get("decode_ms") not in ("", None) else None,
            })
    return out


def finalize_results(args: argparse.Namespace) -> None:
    out = Path(args.output)
    image_size = 384 if args.track == "384" else 256
    jsonl_path = out / f"per_scene_{args.subset}_{args.track}.jsonl"
    if not jsonl_path.is_file():
        print(f"No JSONL found at {jsonl_path}", flush=True)
        return

    rows: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("record_type") == "row":
                rows.append(rec)

    dedup: dict[tuple[str, str, int], dict] = {}
    for r in rows:
        dedup[(r["sample_id"], r["method_name"], int(r["budget_bytes"]))] = r
    rows = list(dedup.values())

    # Save flat CSV
    flat_rows = [{k: v for k, v in r.items() if k not in ("record_type", "group_results")} for r in sorted(rows, key=lambda x: (x["method_name"], int(x["budget_bytes"]), x["sample_id"]))]
    write_csv_rows(out / f"per_scene_{args.subset}_{args.track}.csv", flat_rows)

    # Aggregate valid rows
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("status") == "infeasible" or r.get("scene_qa_accuracy") is None:
            continue
        grouped[(r["method_name"], int(r["budget_bytes"]))].append(r)

    agg_rows: list[dict] = []
    for (method, budget), grp in sorted(grouped.items()):
        qas = np.array([float(x["scene_qa_accuracy"]) for x in grp], dtype=np.float64)
        lo, hi = _bootstrap_ci(qas, f"{SEED}:{args.subset}:{args.track}:{method}:{budget}")
        rec = {
            "method_name": method,
            "budget_bytes": budget,
            "n_images": len(grp),
            "stored_bytes_mean": float(np.mean([float(x["stored_bytes"]) for x in grp])),
            "scene_qa_accuracy_mean": float(qas.mean()),
            "scene_qa_accuracy_ci95_low": lo,
            "scene_qa_accuracy_ci95_high": hi,
        }
        for col in ("decode_ms", "encode_ms", "qa_ms", "vit_ms", "num_visual_tokens"):
            vals = [float(x[col]) for x in grp if x.get(col) is not None]
            rec[f"{col}_mean"] = float(np.mean(vals)) if vals else None
        agg_rows.append(rec)
    write_csv_rows(out / f"aggregate_{args.subset}_{args.track}.csv", agg_rows)

    # Join external canonical baselines for BD-Rate / BD-Quality
    if args.subset == "n48":
        sub = json.loads((REPO_ROOT / "results/nextgen_pilot/eval_subset.json").read_text(encoding="utf-8"))
        keep_ids = {f"gqa_{x}" for x in sub["eval_image_ids"]}
        base_csv = REPO_ROOT / f"results/nextgen_pilot/per_scene_{args.track}.csv"
    else:
        keep_ids = None
        base_csv = REPO_ROOT / f"results/nextgen_n288/per_scene_{args.track}.csv"

    anchor_names = (
        {"webp_psnr_fine_384", "latent_dct_rans_384", "original_raw_oracle_384"}
        if args.track == "384"
        else {"webp_psnr_fine", "latent_dct_rans", "latent_rwht_e8", "original_raw_oracle"}
    )
    ext_rows = _load_external_baseline(base_csv, anchor_names, keep_ids)

    by_mb: dict[str, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r.get("status") == "infeasible" or r.get("scene_qa_accuracy") is None:
            continue
        by_mb[r["method_name"]][int(r["budget_bytes"])][r["sample_id"]] = {
            "stored_bytes": float(r["stored_bytes"]),
            "scene_qa_accuracy": float(r["scene_qa_accuracy"]),
        }
    for r in ext_rows:
        by_mb[r["method_name"]][int(r["budget_bytes"])][r["sample_id"]] = {
            "stored_bytes": float(r["stored_bytes"]),
            "scene_qa_accuracy": float(r["scene_qa_accuracy"]),
        }

    # Include AVIF anchor if present in rows
    possible_anchors = [
        "webp_psnr_fine_384" if args.track == "384" else "webp_psnr_fine",
        "latent_dct_rans_384" if args.track == "384" else "latent_dct_rans",
        "avif_psnr_fine_384" if args.track == "384" else "avif_psnr_fine",
    ]
    anchors = [a for a in possible_anchors if a in by_mb]
    test_methods = sorted({r["method_name"] for r in rows if not r["method_name"].startswith("avif_")})

    bd_report: dict[str, dict] = {}
    for tm in test_methods:
        for anc in anchors:
            common_b = sorted(set(by_mb[tm].keys()) & set(by_mb[anc].keys()))
            if len(common_b) < 2:
                continue
            # Require identical image sets across common budgets
            id_sets = [set(by_mb[tm][b]) & set(by_mb[anc][b]) for b in common_b]
            # Drop budgets where anchor has <80% coverage (e.g., AVIF at 512 B)
            min_n = int(0.8 * (48 if args.subset == "n48" else 288))
            kept_b = [b for b, s in zip(common_b, id_sets) if len(s) >= min_n]
            if len(kept_b) < 2:
                continue
            common_ids = sorted(set.intersection(*(set(by_mb[tm][b]) & set(by_mb[anc][b]) for b in kept_b)))
            ar = np.array([[by_mb[anc][b][s]["stored_bytes"] for b in kept_b] for s in common_ids], dtype=np.float64)
            aq = np.array([[by_mb[anc][b][s]["scene_qa_accuracy"] for b in kept_b] for s in common_ids], dtype=np.float64)
            tr = np.array([[by_mb[tm][b][s]["stored_bytes"] for b in kept_b] for s in common_ids], dtype=np.float64)
            tq = np.array([[by_mb[tm][b][s]["scene_qa_accuracy"] for b in kept_b] for s in common_ids], dtype=np.float64)
            res = paired_bootstrap_bd_rate(ar, aq, tr, tq, n_resamples=N_RESAMPLES, seed=SEED)
            res["anchor"] = anc
            res["budgets"] = kept_b
            res["n_paired"] = len(common_ids)
            bd_report[f"{tm}__vs__{anc}"] = res

    (out / f"bd_rate_{args.subset}_{args.track}.json").write_text(json.dumps(bd_report, indent=2), encoding="utf-8")

    # Functional-group breakdown (for N=288)
    fg: dict[tuple[str, int, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for gi in r.get("group_results", []):
            fg[(r["method_name"], int(r["budget_bytes"]), gi["group"])][r["sample_id"]].append(float(gi["correct"]))
    fg_rows = []
    for (method, budget, group), by_img in sorted(fg.items()):
        sids = sorted(by_img)
        vals = np.array([sum(by_img[s]) / len(by_img[s]) for s in sids], dtype=np.float64)
        lo, hi = _bootstrap_ci(vals, f"{SEED}:fg:{args.subset}:{args.track}:{method}:{budget}:{group}", n_resamples=2000)
        fg_rows.append({
            "method_name": method, "budget_bytes": budget, "functional_group": group,
            "n_images": len(sids), "qa_accuracy_mean": float(np.mean([v for xs in by_img.values() for v in xs])),
            "ci95_low": lo, "ci95_high": hi,
        })
    write_csv_rows(out / f"functional_group_{args.subset}_{args.track}.csv", fg_rows)

    print(f"\n=== FINALIZED {args.subset.upper()} {args.track}px ===", flush=True)
    for r in agg_rows:
        print(f"  {r['method_name']:24s} | B={r['budget_bytes']:4d} | bytes={r['stored_bytes_mean']:7.1f} | QA={r['scene_qa_accuracy_mean']:.4f} [{r['scene_qa_accuracy_ci95_low']:.4f},{r['scene_qa_accuracy_ci95_high']:.4f}] | n={r['n_images']}", flush=True)
    print("--- BD-Rate ---", flush=True)
    for key, res in bd_report.items():
        if res.get("valid"):
            print(f"  {key:48s} | BD-Rate={res['bd_rate_pct']:+6.2f}% [{res['bd_rate_ci95_low']:+6.2f},{res['bd_rate_ci95_high']:+6.2f}] | BD-QA={res['bd_quality']:+.4f} [{res['bd_quality_ci95_low']:+.4f},{res['bd_quality_ci95_high']:+.4f}] (n={res['n_paired']}, B={res['budgets']})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=("n48", "n288"), default="n48")
    parser.add_argument("--track", choices=("256", "384"), default="256")
    parser.add_argument("--output", default="results/zero_decode_n48")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument("--no-batch", action="store_true")
    parser.add_argument("--eval-avif", action="store_true")
    parser.add_argument("--bench-latency", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()

    if args.checkpoints and not args.bench_latency:
        run_zero_decode_eval(args)
    if args.eval_avif:
        run_avif_anchor(args)
    if args.bench_latency:
        run_latency_bench(args)
    if args.finalize:
        finalize_results(args)


if __name__ == "__main__":
    main()
