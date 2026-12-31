#!/usr/bin/env python3
"""Checkpointed full canonical N=288 benchmark runner (256px + 384px).

Features:
  - Exact frozen N=288 GQA/Visual Genome manifest (1,152 Qs across 6 groups).
  - HTTP-range GQA val JSON download (remotezip) + parallel VG image staging.
  - Automatic 8/8 batch-vs-sequential parity gate for Qwen25VlMemoryQa.answer_batch.
  - Per-image JSONL checkpointing with auto-resume across Colab exec chunks.
  - Per-sample SHA-1 payload dedup cache to skip redundant decode/QA calls.
  - Finalization with 10,000-resample paired image bootstrap BD-Rate, BD-Quality,
    per-budget paired contrasts, functional-group breakdowns, and direct join
    against canonical Paper 1 N=288 per-scene results.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_formal_gqa
from colab_nextgen_benchmark import normalize_answer, psnr_pil, write_csv_rows
from visual_memory_benchmark.codecs.image_memory import (
    FINE_QUALITIES,
    FINE_RESOLUTIONS,
    OriginalRawCodec,
    PillowImageCodec,
)
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.eval.bd_rate import paired_bootstrap_bd_rate
from visual_memory_benchmark.types import SceneSample

SEED = 20260820
N_RESAMPLES = 10000
EXPECTED_GROUPS = {
    "existence": 216,
    "count": 216,
    "attribute": 144,
    "spatial": 216,
    "state": 144,
    "relational_reasoning": 216,
}
BUDGETS_384 = (1024, 2048, 4096, 8192)
BUDGETS_256 = (256, 512, 1024, 2048, 4096, 8192)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_gqa_val_jsons(root: Path) -> tuple[Path, Path]:
    raw = root / "data/gqa/raw"
    raw.mkdir(parents=True, exist_ok=True)
    qpath = raw / "val_balanced_questions.json"
    gpath = raw / "val_sceneGraphs.json"
    if qpath.is_file() and gpath.is_file():
        return qpath, gpath

    from remotezip import RemoteZip

    if not qpath.is_file():
        print("Fetching val_balanced_questions.json via remotezip...", flush=True)
        with RemoteZip("https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip") as rz:
            target = next(n for n in rz.namelist() if n.endswith("val_balanced_questions.json"))
            qpath.write_bytes(rz.read(target))
    if not gpath.is_file():
        print("Fetching val_sceneGraphs.json via remotezip...", flush=True)
        with RemoteZip("https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip") as rz:
            target = next(n for n in rz.namelist() if n.endswith("val_sceneGraphs.json"))
            gpath.write_bytes(rz.read(target))
    return qpath, gpath


def _fetch_vg_image(root: Path, image_id: str) -> Path:
    target = root / "data/gqa/images" / f"{image_id}.jpg"
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in (
        f"https://cs.stanford.edu/people/rak248/VG_100K/{image_id}.jpg",
        f"https://cs.stanford.edu/people/rak248/VG_100K_2/{image_id}.jpg",
    ):
        try:
            with urlopen(url, timeout=60) as resp:
                data = resp.read()
            if data:
                target.write_bytes(data)
                with Image.open(target) as im:
                    im.verify()
                return target
        except (HTTPError, OSError, Exception) as exc:
            last_err = exc
    raise RuntimeError(f"Failed to fetch VG image {image_id}: {last_err}")


def stage_canonical_n288(root: Path) -> tuple[dict, Path]:
    _ensure_gqa_val_jsons(root)
    manifest_path = root / "data/gqa/formal_n288_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        print("Building canonical N=288 GQA manifest...", flush=True)
        manifest = prepare_formal_gqa.manifest(root)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if manifest["n_images"] != 288 or manifest["n_questions"] != 1152:
        raise RuntimeError(f"Manifest count mismatch: {manifest['n_images']} images, {manifest['n_questions']} Qs")
    if manifest["group_question_counts"] != EXPECTED_GROUPS:
        raise RuntimeError(f"Manifest group mismatch: {manifest['group_question_counts']} != {EXPECTED_GROUPS}")

    missing = [it["image_id"] for it in manifest["images"] if not (root / it["image_relpath"]).is_file()]
    if missing:
        print(f"Downloading {len(missing)}/{manifest['n_images']} Visual Genome images (8 workers)...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(_fetch_vg_image, root, img_id): img_id for img_id in missing}
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 48 == 0 or done == len(missing):
                    print(f"  staged {done}/{len(missing)}", flush=True)
    else:
        print("All 288 Visual Genome images already staged.", flush=True)
    return manifest, manifest_path


def _load_completed_samples(jsonl_path: Path) -> set[str]:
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


def _check_batch_parity(qa, samples: list[SceneSample], out: Path) -> bool:
    parity_path = out / "batch_parity.json"
    if parity_path.is_file():
        info = json.loads(parity_path.read_text(encoding="utf-8"))
        return bool(info.get("use_batch", False))

    matches = 0
    total = 0
    seq_ms = 0.0
    bat_ms = 0.0
    details = []
    for s in samples[:2]:
        qs = s.metadata["qa"]
        q_texts = [q["question"] for q in qs]
        t0 = perf_counter()
        seq_raw = [qa.answer(q, image=s.image) for q in q_texts]
        seq_ms += (perf_counter() - t0) * 1000.0
        t1 = perf_counter()
        bat_raw = qa.answer_batch(q_texts, image=s.image)
        bat_ms += (perf_counter() - t1) * 1000.0
        for q, sr, br in zip(qs, seq_raw, bat_raw):
            sn = normalize_answer(sr, q["answer"])
            bn = normalize_answer(br, q["answer"])
            ok = sn == bn
            matches += int(ok)
            total += 1
            details.append({"sample_id": s.sample_id, "q": q["question"], "seq": sr, "bat": br, "match": ok})

    use_batch = (matches == total) and (bat_ms < seq_ms)
    report = {
        "matches": matches,
        "total": total,
        "seq_ms": seq_ms,
        "bat_ms": bat_ms,
        "speedup": (seq_ms / max(bat_ms, 1e-6)),
        "use_batch": use_batch,
        "details": details,
    }
    out.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Batch parity gate: {matches}/{total} exact | seq={seq_ms:.0f}ms vs bat={bat_ms:.0f}ms ({report['speedup']:.2f}x) -> use_batch={use_batch}", flush=True)
    return use_batch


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


def _write_manifest_meta(out: Path, manifest: dict, mpath: Path, evaluator: str, evaluator_model: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "n_images": manifest["n_images"],
        "n_questions": manifest["n_questions"],
        "manifest_sha256": _sha256(mpath),
        "source_sha256": manifest.get("source_sha256"),
        "evaluator": evaluator,
        "evaluator_model": evaluator_model,
    }
    (out / "manifest_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run_track(track: str, max_new: int, out: Path, no_batch: bool, evaluator: str = "qwen25vl") -> None:
    import torch
    from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa, SmolVlmMemoryQa

    root = REPO_ROOT
    manifest, mpath = stage_canonical_n288(root)
    out.mkdir(parents=True, exist_ok=True)

    image_size = 384 if track == "384" else 256
    budgets = BUDGETS_384 if track == "384" else BUDGETS_256
    jsonl_path = out / f"per_scene_{track}.jsonl"
    done_ids = _load_completed_samples(jsonl_path)

    samples: list[SceneSample] = []
    for item in manifest["images"]:
        sid = f"gqa_{item['image_id']}"
        img = Image.open(root / item["image_relpath"]).convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
        samples.append(SceneSample(sample_id=sid, image=img, objects=None, metadata={"qa": item["qa"], "image_id": item["image_id"]}))

    if evaluator == "smolvlm":
        qa = SmolVlmMemoryQa()
    else:
        qa = Qwen25VlMemoryQa()
    _write_manifest_meta(out, manifest, mpath, evaluator=evaluator, evaluator_model=qa.model_name)

    print(f"=== TRACK {track}px ({evaluator}: {qa.model_name}): {len(done_ids)}/288 done, {len(samples) - len(done_ids)} pending (max_new={max_new}) ===", flush=True)
    pending = [s for s in samples if s.sample_id not in done_ids]
    if not pending:
        return

    use_batch = False if no_batch else _check_batch_parity(qa, samples, out)

    if track == "384":
        oracle_name = "original_raw_oracle_384"
        oracle_codec = OriginalRawCodec(oracle_name, 384)
        codecs = [
            ("webp_psnr_fine_384", PillowImageCodec("webp_psnr_fine_384", 384, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr"), False),
            ("latent_dct_rans_384", RealVisualLatentCodec("latent_dct_rans_384", 384, compression_mode="dct_rans"), True),
        ]
    else:
        oracle_name = "original_raw_oracle"
        oracle_codec = OriginalRawCodec(oracle_name, 256)
        codecs = [
            ("webp_psnr_fine", PillowImageCodec("webp_psnr_fine", 256, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr"), False),
            ("latent_dct_rans", RealVisualLatentCodec("latent_dct_rans", 256, compression_mode="dct_rans"), True),
            ("latent_rwht_e8", RealVisualLatentCodec("latent_rwht_e8", 256, compression_mode="rwht_e8"), True),
        ]

    batch_slice = pending[:max_new] if max_new > 0 else pending
    t_start = perf_counter()
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for i, s in enumerate(batch_slice, start=1):
            qs = s.metadata["qa"]
            sample_rows: list[dict] = []

            # Oracle
            oa = oracle_codec.encode(s, 9999999)
            oacc, oitems, oms = _eval_questions(qa, s.image, qs, use_batch)
            for b in budgets:
                sample_rows.append({
                    "record_type": "row", "sample_id": s.sample_id, "method_name": oracle_name,
                    "budget_bytes": b, "stored_bytes": oa.stored_bytes, "scene_qa_accuracy": oacc,
                    "psnr": 99.0, "encode_ms": 0.0, "decode_ms": 0.0, "qa_ms": oms,
                    "group_results": oitems,
                })

            # Codecs with per-sample SHA-1 payload cache
            cache: dict[str, tuple[float, list[dict], float, float, float]] = {}
            for name, codec, sync_cuda in codecs:
                for b in budgets:
                    t0 = perf_counter()
                    art = codec.encode(s, b)
                    enc_ms = (perf_counter() - t0) * 1000.0
                    h = hashlib.sha1(art.payload).hexdigest()
                    if h in cache:
                        acc, qitems, qms, pval, dec_ms = cache[h]
                    else:
                        t1 = perf_counter()
                        rec = codec.decode(art)
                        if sync_cuda and torch.cuda.is_available():
                            torch.cuda.synchronize()
                        dec_ms = (perf_counter() - t1) * 1000.0
                        acc, qitems, qms = _eval_questions(qa, rec, qs, use_batch)
                        pval = psnr_pil(s.image, rec)
                        cache[h] = (acc, qitems, qms, pval, dec_ms)
                    lh = art.aux.get("latent_hw", (None,))[0]
                    sample_rows.append({
                        "record_type": "row", "sample_id": s.sample_id, "method_name": name,
                        "budget_bytes": b, "stored_bytes": art.stored_bytes, "scene_qa_accuracy": acc,
                        "psnr": pval, "encode_ms": enc_ms, "decode_ms": dec_ms, "qa_ms": qms,
                        "latent_h": lh, "group_results": qitems,
                    })

            for row in sample_rows:
                fh.write(json.dumps(row) + "\n")
            fh.write(json.dumps({"record_type": "sample_done", "sample_id": s.sample_id}) + "\n")
            fh.flush()

            if i % 16 == 0 or i == len(batch_slice):
                elapsed = perf_counter() - t_start
                rate = i / max(elapsed, 1e-6)
                rem = (len(batch_slice) - i) / max(rate, 1e-6)
                print(f"  Track {track}px progress: {len(done_ids) + i}/288 (chunk {i}/{len(batch_slice)}, {elapsed:.0f}s elapsed, ~{rem:.0f}s left in chunk)", flush=True)


def _bootstrap_ci(values: np.ndarray, seed: str, n_resamples: int = N_RESAMPLES) -> tuple[float, float]:
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    n = values.size
    # Process in chunks to keep RAM modest at 10,000 x 288
    means = np.empty(n_resamples, dtype=np.float64)
    step = 2000
    for start in range(0, n_resamples, step):
        end = min(start + step, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        means[start:end] = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _finalize_track(out: Path, track: str, budgets: tuple[int, ...], anchor: str) -> list[dict] | None:
    jsonl_path = out / f"per_scene_{track}.jsonl"
    if not jsonl_path.is_file():
        return None
    done_ids = _load_completed_samples(jsonl_path)
    if len(done_ids) != 288:
        print(f"WARNING: Track {track}px has {len(done_ids)}/288 completed images; skipping finalize.", flush=True)
        return None

    rows: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("record_type") == "row" and rec["sample_id"] in done_ids:
                rows.append(rec)

    # Deduplicate by (sample_id, method_name, budget_bytes) keeping last write
    dedup: dict[tuple[str, str, int], dict] = {}
    for r in rows:
        dedup[(r["sample_id"], r["method_name"], int(r["budget_bytes"]))] = r
    rows = list(dedup.values())

    # Write flat per-scene CSV (without nested group_results)
    flat_rows = []
    for r in sorted(rows, key=lambda x: (x["method_name"], int(x["budget_bytes"]), x["sample_id"])):
        fr = {k: v for k, v in r.items() if k not in ("record_type", "group_results")}
        flat_rows.append(fr)
    write_csv_rows(out / f"per_scene_{track}.csv", flat_rows)

    # Aggregate CSV (10,000-resample image bootstrap CIs)
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["method_name"], int(r["budget_bytes"]))].append(r)

    agg_rows: list[dict] = []
    for (method, budget), grp in sorted(grouped.items()):
        qas = np.array([float(x["scene_qa_accuracy"]) for x in grp], dtype=np.float64)
        lo, hi = _bootstrap_ci(qas, f"{SEED}:{track}:{method}:{budget}")
        rec: dict = {
            "method_name": method,
            "budget_bytes": budget,
            "n_images": len(grp),
            "stored_bytes_mean": float(np.mean([x["stored_bytes"] for x in grp])),
            "scene_qa_accuracy_mean": float(qas.mean()),
            "scene_qa_accuracy_ci95_low": lo,
            "scene_qa_accuracy_ci95_high": hi,
        }
        for col in ("psnr", "encode_ms", "decode_ms", "qa_ms", "latent_h"):
            vals = [float(x[col]) for x in grp if x.get(col) is not None]
            rec[f"{col}_mean"] = float(np.mean(vals)) if vals else None
        agg_rows.append(rec)
    write_csv_rows(out / f"aggregate_{track}.csv", agg_rows)

    # BD-Rate & BD-Quality (10,000 paired bootstrap draws)
    by_mb: dict[str, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by_mb[r["method_name"]][int(r["budget_bytes"])][r["sample_id"]] = r

    bd_report: dict[str, dict] = {}
    for method in sorted(by_mb.keys()):
        if method == anchor:
            continue
        common_b = [b for b in budgets if b in by_mb[method] and b in by_mb[anchor]]
        common_ids = sorted(set.intersection(*(set(by_mb[method][b]) & set(by_mb[anchor][b]) for b in common_b)))
        ar = np.array([[by_mb[anchor][b][sid]["stored_bytes"] for b in common_b] for sid in common_ids], dtype=np.float64)
        aq = np.array([[by_mb[anchor][b][sid]["scene_qa_accuracy"] for b in common_b] for sid in common_ids], dtype=np.float64)
        tr = np.array([[by_mb[method][b][sid]["stored_bytes"] for b in common_b] for sid in common_ids], dtype=np.float64)
        tq = np.array([[by_mb[method][b][sid]["scene_qa_accuracy"] for b in common_b] for sid in common_ids], dtype=np.float64)
        res = paired_bootstrap_bd_rate(ar, aq, tr, tq, n_resamples=N_RESAMPLES, seed=SEED)
        res["anchor"] = anchor
        res["budgets"] = common_b
        bd_report[method] = res
    (out / f"bd_rate_{track}.json").write_text(json.dumps(bd_report, indent=2), encoding="utf-8")

    # Per-budget paired contrasts vs anchor
    paired_rows: list[dict] = []
    for b in budgets:
        ref_map = by_mb[anchor][b]
        for method in sorted(by_mb.keys()):
            if method == anchor:
                continue
            cur_map = by_mb[method][b]
            sids = sorted(set(ref_map) & set(cur_map))
            diffs = np.array([cur_map[s]["scene_qa_accuracy"] - ref_map[s]["scene_qa_accuracy"] for s in sids], dtype=np.float64)
            dbytes = float(np.mean([cur_map[s]["stored_bytes"] - ref_map[s]["stored_bytes"] for s in sids]))
            lo, hi = _bootstrap_ci(diffs, f"{SEED}:paired:{track}:{method}:{anchor}:{b}")
            paired_rows.append({
                "method_name": method, "reference": anchor, "budget_bytes": b,
                "n_paired": len(sids), "qa_diff_mean": float(diffs.mean()),
                "qa_diff_ci95_low": lo, "qa_diff_ci95_high": hi,
                "bytes_diff_mean": dbytes,
            })
    write_csv_rows(out / f"paired_contrasts_{track}.csv", paired_rows)

    # Functional-group breakdown
    fg: dict[tuple[str, int, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for gi in r.get("group_results", []):
            fg[(r["method_name"], int(r["budget_bytes"]), gi["group"])][r["sample_id"]].append(float(gi["correct"]))
    fg_rows: list[dict] = []
    for (method, budget, group), by_img in sorted(fg.items()):
        sids = sorted(by_img)
        vals = np.array([sum(by_img[s]) / len(by_img[s]) for s in sids], dtype=np.float64)
        lo, hi = _bootstrap_ci(vals, f"{SEED}:fg:{track}:{method}:{budget}:{group}", n_resamples=4000)
        fg_rows.append({
            "method_name": method, "budget_bytes": budget, "functional_group": group,
            "n_images": len(sids), "n_questions": sum(len(by_img[s]) for s in sids),
            "qa_accuracy_mean": float(np.mean([v for xs in by_img.values() for v in xs])),
            "ci95_low": lo, "ci95_high": hi,
        })
    write_csv_rows(out / f"functional_group_{track}.csv", fg_rows)

    print(f"\n=== FINALIZED TRACK {track}px (N=288, anchor={anchor}) ===", flush=True)
    for r in agg_rows:
        print(f"  {r['method_name']:24s} | B={r['budget_bytes']:4d} | bytes={r['stored_bytes_mean']:8.1f} | QA={r['scene_qa_accuracy_mean']:.4f} [{r['scene_qa_accuracy_ci95_low']:.4f},{r['scene_qa_accuracy_ci95_high']:.4f}]", flush=True)
    print(f"--- BD-Rate vs {anchor} ---", flush=True)
    for m, res in bd_report.items():
        if res["valid"]:
            print(f"  {m:24s} | BD-Rate={res['bd_rate_pct']:+6.2f}% [{res['bd_rate_ci95_low']:+6.2f},{res['bd_rate_ci95_high']:+6.2f}] | BD-QA={res['bd_quality']:+.4f} [{res['bd_quality_ci95_low']:+.4f},{res['bd_quality_ci95_high']:+.4f}]", flush=True)
    return flat_rows


def _join_paper1_canonical(out: Path) -> None:
    p1_path = REPO_ROOT / "results/formal_benchmark/canonical_n288/per_scene_metrics.csv"
    new_path = out / "per_scene_256.csv"
    if not (p1_path.is_file() and new_path.is_file()):
        return

    by_mb: dict[str, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    with p1_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("status") != "ok":
                continue
            if r["method_name"] in ("visual_latent_memory", "webp"):
                by_mb[f"paper1_{r['method_name']}"][int(r["budget_bytes"])][r["sample_id"]] = {
                    "stored_bytes": float(r["stored_bytes"]),
                    "scene_qa_accuracy": float(r["scene_qa_accuracy"]),
                }
    with new_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method_name"] in ("latent_dct_rans", "latent_rwht_e8", "webp_psnr_fine"):
                by_mb[r["method_name"]][int(r["budget_bytes"])][r["sample_id"]] = {
                    "stored_bytes": float(r["stored_bytes"]),
                    "scene_qa_accuracy": float(r["scene_qa_accuracy"]),
                }

    comparisons: dict[str, dict] = {}
    for test_m in ("latent_dct_rans", "latent_rwht_e8"):
        for anchor_m in ("paper1_visual_latent_memory", "paper1_webp"):
            common_ids = sorted(set.intersection(*(set(by_mb[test_m][b]) & set(by_mb[anchor_m][b]) for b in BUDGETS_256)))
            if len(common_ids) != 288:
                continue
            ar = np.array([[by_mb[anchor_m][b][s]["stored_bytes"] for b in BUDGETS_256] for s in common_ids], dtype=np.float64)
            aq = np.array([[by_mb[anchor_m][b][s]["scene_qa_accuracy"] for b in BUDGETS_256] for s in common_ids], dtype=np.float64)
            tr = np.array([[by_mb[test_m][b][s]["stored_bytes"] for b in BUDGETS_256] for s in common_ids], dtype=np.float64)
            tq = np.array([[by_mb[test_m][b][s]["scene_qa_accuracy"] for b in BUDGETS_256] for s in common_ids], dtype=np.float64)
            comparisons[f"{test_m}__vs__{anchor_m}"] = paired_bootstrap_bd_rate(ar, aq, tr, tq, n_resamples=N_RESAMPLES, seed=SEED)
    (out / "vs_canonical_paper1_256.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/nextgen_n288")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--track", choices=("384", "256"))
    parser.add_argument("--evaluator", choices=("qwen25vl", "smolvlm"), default="qwen25vl")
    parser.add_argument("--max-new", type=int, default=96)
    parser.add_argument("--no-batch", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()

    out = Path(args.output)
    if args.stage_only:
        manifest, mpath = stage_canonical_n288(REPO_ROOT)
        _write_manifest_meta(out, manifest, mpath, evaluator=args.evaluator)
        print(json.dumps({"n_images": manifest["n_images"], "n_questions": manifest["n_questions"], "manifest_sha256": _sha256(mpath)}, indent=2))
        return
    if args.track:
        run_track(args.track, args.max_new, out, args.no_batch, evaluator=args.evaluator)
    if args.finalize:
        _finalize_track(out, "384", BUDGETS_384, "webp_psnr_fine_384")
        _finalize_track(out, "256", BUDGETS_256, "webp_psnr_fine")
        _join_paper1_canonical(out)
        mpath = REPO_ROOT / "data/gqa/formal_n288_manifest.json"
        meta_path = out / "manifest_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        manifest_sha = _sha256(mpath) if mpath.is_file() else meta.get("manifest_sha256")
        parity = json.loads((out / "batch_parity.json").read_text()) if (out / "batch_parity.json").is_file() else None
        proto = {
            "n_images": 288,
            "n_questions": 1152,
            "group_question_counts": EXPECTED_GROUPS,
            "manifest_sha256": manifest_sha,
            "source_sha256": meta.get("source_sha256"),
            "evaluator": meta.get("evaluator", args.evaluator),
            "evaluator_model": meta.get("evaluator_model"),
            "bootstrap": {"resamples": N_RESAMPLES, "seed": SEED, "unit": "image"},
            "batch_parity": {k: parity[k] for k in ("matches", "total", "speedup", "use_batch")} if parity else None,
        }
        (out / "protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
