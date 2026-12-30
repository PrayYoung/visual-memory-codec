#!/usr/bin/env python3
"""Colab GPU Next-Gen Visual Memory Codec Benchmark (Improvements 1–4).

Covers:
  - Part A (256px head-to-head): original_raw_oracle, webp_lex, webp_psnr_fine,
    latent_legacy, latent_lloyd_max, latent_dct_rans, latent_rwht_e8,
    vlm_soft_prefix_pca (out-of-sample PCA basis fit on strictly disjoint images).
  - Part B (384px scaling check): original_raw_oracle_384, webp_psnr_fine_384,
    latent_dct_rans_384 on 4x48x48 SD-VAE latents.
  - Part C (cross-family judge): SmolVLM-Instruct (SigLIP + SmolLM2) on exact
    decoded 256px images from original_raw_oracle, webp_psnr_fine, latent_legacy,
    latent_dct_rans.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import urlopen, urlretrieve
import zipfile

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_formal_gqa
from visual_memory_benchmark.codecs.image_memory import (
    FINE_QUALITIES,
    FINE_RESOLUTIONS,
    OriginalRawCodec,
    PillowImageCodec,
)
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.codecs.vlm_soft_prefix import (
    PcaBasis,
    compress_visual_tokens,
    decompress_visual_tokens,
)
from visual_memory_benchmark.eval.bd_rate import bd_quality, bd_rate, paired_bootstrap_bd_rate
from visual_memory_benchmark.types import SceneSample

SEED = 20260820
BUDGETS_256 = (256, 512, 1024, 2048, 4096, 8192)
BUDGETS_384 = (1024, 2048, 4096, 8192)
BUDGETS_CROSS_FAMILY = (1024, 2048, 4096)


def normalize_answer(answer: str, expected: str) -> str:
    value = re.sub(r"[^a-z0-9 ]+", " ", answer.lower()).strip()
    value = re.sub(r"\s+", " ", value)
    expected = re.sub(r"[^a-z0-9 ]+", " ", expected.lower()).strip()
    words = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
    if expected.isdigit():
        match = re.search(r"\b[0-9]+\b", value)
        if match:
            return match.group(0)
        return words.get(value, value)
    if expected in {"yes", "no"}:
        match = re.search(r"\b(yes|no)\b", value)
        return match.group(1) if match else value
    for prefix in ("the answer is ", "answer is ", "it is ", "it s ", "a ", "an ", "the "):
        if value.startswith(prefix):
            value = value[len(prefix) :]
    return expected if value == expected or value.endswith(" " + expected) else value


def psnr_pil(ref: Image.Image, recon: Image.Image) -> float:
    a = np.asarray(ref.convert("RGB"), dtype=np.float32)
    b_img = recon.convert("RGB")
    if b_img.size != ref.size:
        b_img = b_img.resize(ref.size, Image.Resampling.BICUBIC)
    b = np.asarray(b_img, dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def write_csv_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: list[float], seed: str, n_resamples: int = 4000) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(abs(hash(seed)) % (2**32))
    n = arr.size
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _ensure_gqa_raw(root: Path) -> tuple[Path, Path]:
    raw_dir = root / "data/gqa/raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    qpath = raw_dir / "val_balanced_questions.json"
    gpath = raw_dir / "val_sceneGraphs.json"

    if not qpath.is_file():
        zpath = raw_dir / "questions1.2.zip"
        print("Downloading GQA questions1.2.zip...", flush=True)
        urlretrieve("https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip", zpath)
        with zipfile.ZipFile(zpath) as zf:
            target = next(n for n in zf.namelist() if n.endswith("val_balanced_questions.json"))
            qpath.write_bytes(zf.read(target))
        zpath.unlink(missing_ok=True)

    if not gpath.is_file():
        zpath = raw_dir / "sceneGraphs.zip"
        print("Downloading GQA sceneGraphs.zip...", flush=True)
        urlretrieve("https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip", zpath)
        with zipfile.ZipFile(zpath) as zf:
            target = next(n for n in zf.namelist() if n.endswith("val_sceneGraphs.json"))
            gpath.write_bytes(zf.read(target))
        zpath.unlink(missing_ok=True)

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
    raise RuntimeError(f"Failed to download VG image {image_id}: {last_err}")


def stage_gqa_eval_and_cal(
    root: Path,
    n_images: int,
    n_cal: int,
    seed: int = SEED,
) -> tuple[list[dict], list[str], dict]:
    """Build deterministic frozen N=288 manifest, balanced eval subset, and strictly disjoint cal set."""
    qpath, gpath = _ensure_gqa_raw(root)
    manifest_path = root / "data/gqa/formal_n288_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        print("Building formal N=288 GQA manifest...", flush=True)
        manifest = prepare_formal_gqa.manifest(root)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Select balanced subset stratified by template (A=50%, B=25%, C=25%) to preserve all 6 groups.
    rng = random.Random(seed)
    by_template: dict[str, list[dict]] = defaultdict(list)
    for item in manifest["images"]:
        by_template[item["template"]].append(item)
    for t in by_template:
        by_template[t].sort(key=lambda x: int(x["image_id"]))
        rng.shuffle(by_template[t])

    if n_images >= len(manifest["images"]):
        eval_items = list(manifest["images"])
    else:
        n_a = n_images // 2
        n_b = n_images // 4
        n_c = n_images - n_a - n_b
        eval_items = by_template["A"][:n_a] + by_template["B"][:n_b] + by_template["C"][:n_c]
        eval_items.sort(key=lambda x: int(x["image_id"]))

    # Strictly disjoint calibration image IDs from GQA val sceneGraphs.
    all_288_ids = {item["image_id"] for item in manifest["images"]}
    graphs = json.loads(gpath.read_text(encoding="utf-8"))
    cal_pool = sorted(set(graphs.keys()) - all_288_ids, key=lambda x: int(x) if x.isdigit() else x)
    rng_cal = random.Random(seed + 101)
    rng_cal.shuffle(cal_pool)
    cal_ids = cal_pool[: max(n_cal * 2, n_cal + 16)]  # buffer for any broken image download
    assert set(cal_ids).isdisjoint(all_288_ids), "Calibration set must be strictly disjoint from formal N=288!"

    # Download eval images in parallel.
    needed_eval_ids = [item["image_id"] for item in eval_items]
    print(f"Staging {len(needed_eval_ids)} eval images + {n_cal} disjoint calibration images...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_fetch_vg_image, root, img_id): img_id for img_id in needed_eval_ids}
        for fut in as_completed(futs):
            fut.result()

    # Download calibration images (take first n_cal that succeed).
    staged_cal_ids: list[str] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_fetch_vg_image, root, img_id): img_id for img_id in cal_ids}
        for fut in as_completed(futs):
            try:
                p = fut.result()
                staged_cal_ids.append(p.stem)
                if len(staged_cal_ids) >= n_cal:
                    break
            except Exception:
                continue
    staged_cal_ids = sorted(staged_cal_ids)[:n_cal]
    assert len(staged_cal_ids) == n_cal, f"Only staged {len(staged_cal_ids)}/{n_cal} calibration images"
    assert set(staged_cal_ids).isdisjoint(all_288_ids)
    return eval_items, staged_cal_ids, manifest


def load_samples(root: Path, items: list[dict], image_size: int) -> list[SceneSample]:
    samples: list[SceneSample] = []
    for item in items:
        path = root / item["image_relpath"]
        img = Image.open(path).convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
        samples.append(
            SceneSample(
                sample_id=f"gqa_{item['image_id']}",
                image=img,
                objects=None,
                metadata={"gqa_image_id": item["image_id"], "qa": item["qa"]},
                source_path=str(path),
            )
        )
    return samples


def fit_pca_basis(qa_adapter, root: Path, cal_ids: list[str], image_size: int, max_rank: int = 256) -> PcaBasis:
    token_chunks: list[np.ndarray] = []
    for img_id in cal_ids:
        path = root / "data/gqa/images" / f"{img_id}.jpg"
        img = Image.open(path).convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
        toks, _ = qa_adapter.extract_visual_tokens(img)
        token_chunks.append(toks.astype(np.float32))
    mat = np.concatenate(token_chunks, axis=0)
    mean = mat.mean(axis=0).astype(np.float32)
    centered = mat - mean[None, :]
    # Fast covariance eigendecomposition instead of full SVD on (16k, 2048)
    cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    rank = min(max_rank, eigvecs.shape[1])
    components = eigvecs[:, :rank].astype(np.float32)
    total = float(eigvals.sum())
    ev = {k: float(eigvals[:k].sum() / max(total, 1e-12)) for k in (16, 32, 64, 128, 256) if k <= eigvals.size}
    print(f"Fit out-of-sample PCA basis on {len(cal_ids)} disjoint images ({mat.shape[0]} tokens, D={mat.shape[1]}), explained_var={ev}", flush=True)
    return PcaBasis(mean=mean, components=components)


def compute_bd_report(rows: list[dict], budgets: tuple[int, ...], anchor_name: str) -> dict:
    by_method: dict[str, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by_method[r["method_name"]][int(r["budget_bytes"])][r["sample_id"]] = r

    if anchor_name not in by_method:
        return {}

    report: dict[str, dict] = {}
    anchor_budgets = sorted(by_method[anchor_name].keys())
    for method in sorted(by_method.keys()):
        if method == anchor_name:
            continue
        common_budgets = [b for b in budgets if b in by_method[method] and b in anchor_budgets]
        if len(common_budgets) < 2:
            continue
        # Require paired images across all common budgets
        common_ids = sorted(
            set.intersection(
                *(set(by_method[method][b].keys()) & set(by_method[anchor_name][b].keys()) for b in common_budgets)
            )
        )
        if len(common_ids) < 2:
            continue
        ar = np.array([[by_method[anchor_name][b][sid]["stored_bytes"] for b in common_budgets] for sid in common_ids], dtype=np.float64)
        aq = np.array([[by_method[anchor_name][b][sid]["scene_qa_accuracy"] for b in common_budgets] for sid in common_ids], dtype=np.float64)
        tr = np.array([[by_method[method][b][sid]["stored_bytes"] for b in common_budgets] for sid in common_ids], dtype=np.float64)
        tq = np.array([[by_method[method][b][sid]["scene_qa_accuracy"] for b in common_budgets] for sid in common_ids], dtype=np.float64)

        res = paired_bootstrap_bd_rate(ar, aq, tr, tq, n_resamples=1000, seed=SEED)
        res["anchor"] = anchor_name
        res["budgets"] = common_budgets
        report[method] = res
    return report


def summarize_rows(rows: list[dict], out_path: Path) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["method_name"], int(r["budget_bytes"]))].append(r)
    summary: list[dict] = []
    for (method, budget), grp in sorted(grouped.items()):
        qas = [float(x["scene_qa_accuracy"]) for x in grp]
        lo, hi = bootstrap_ci(qas, f"{method}:{budget}")
        rec: dict = {
            "method_name": method,
            "budget_bytes": budget,
            "n_images": len(grp),
            "stored_bytes_mean": float(np.mean([x["stored_bytes"] for x in grp])),
            "scene_qa_accuracy_mean": float(np.mean(qas)),
            "scene_qa_accuracy_ci95_low": lo,
            "scene_qa_accuracy_ci95_high": hi,
        }
        for col in ("psnr", "encode_ms", "decode_ms", "qa_ms", "num_visual_tokens", "latent_h"):
            vals = [float(x[col]) for x in grp if x.get(col) is not None]
            rec[f"{col}_mean"] = float(np.mean(vals)) if vals else None
        summary.append(rec)
    write_csv_rows(out_path, summary)
    return summary


def run_smoke(root: Path, out: Path) -> None:
    from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa, SmolVlmMemoryQa

    eval_items, cal_ids, _ = stage_gqa_eval_and_cal(root, n_images=4, n_cal=4)
    samples = load_samples(root, eval_items[:2], 256)
    print(f"\n=== SMOKE TEST: {len(samples)} images ===", flush=True)

    # 1. Verify fine-grid PSNR WebP and all latent codecs across all budgets
    webp_psnr = PillowImageCodec("webp_psnr_fine", 256, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr")
    codecs = {
        "latent_legacy": RealVisualLatentCodec("latent_legacy", 256, compression_mode="legacy_bilinear_uint8"),
        "latent_lloyd_max": RealVisualLatentCodec("latent_lloyd_max", 256, compression_mode="fullres_lloyd_max"),
        "latent_dct_rans": RealVisualLatentCodec("latent_dct_rans", 256, compression_mode="dct_rans"),
        "latent_rwht_e8": RealVisualLatentCodec("latent_rwht_e8", 256, compression_mode="rwht_e8"),
    }
    sample = samples[0]
    for b in BUDGETS_256:
        wa = webp_psnr.encode(sample, b)
        wimg = webp_psnr.decode(wa)
        line = f"  B={b:4d} | webp_psnr:{wa.stored_bytes:4d}B/{psnr_pil(sample.image, wimg):5.2f}dB"
        for cname, c in codecs.items():
            art = c.encode(sample, b)
            assert art.stored_bytes <= b, f"{cname} exceeded {b}: {art.stored_bytes}"
            rec = c.decode(art)
            lh = art.aux.get("latent_hw", (None,))[0]
            line += f" | {cname.replace('latent_', '')}:{art.stored_bytes:4d}B/{psnr_pil(sample.image, rec):5.2f}dB(h={lh})"
        print(line, flush=True)

    # 2. Verify uncompressed soft-prefix matches image QA
    qa = Qwen25VlMemoryQa()
    print("\n--- Qwen2.5-VL answer(image) vs answer_from_visual_embeds(uncompressed) ---", flush=True)
    matches = 0
    total = 0
    for s in samples:
        toks, info = qa.extract_visual_tokens(s.image)
        gh, gw = int(info["grid_thw"][0][1]) // 2, int(info["grid_thw"][0][2]) // 2
        grid_hw = (gh, gw) if gh * gw == toks.shape[0] else None
        print(f"Sample {s.sample_id}: tokens={toks.shape}, grid_hw={grid_hw}, vit_ms={info['vit_ms']:.1f}", flush=True)
        for q in s.metadata["qa"]:
            raw_img = qa.answer(q["question"], image=s.image)
            t_img = qa.last_timing_ms.get("end_to_end_ms", 0.0)
            raw_sp, sp_info = qa.answer_from_visual_embeds(q["question"], toks, grid_hw=grid_hw)
            p_img = normalize_answer(raw_img, q["answer"])
            p_sp = normalize_answer(raw_sp, q["answer"])
            ok = p_img == p_sp
            matches += int(ok)
            total += 1
            print(
                f"  Q: {q['question']} | gt={q['answer']!r} | img={raw_img!r}({t_img:.0f}ms) | "
                f"sp={raw_sp!r}({sp_info['prefill_and_gen_ms']:.0f}ms, mrope={sp_info['mrope_used']}) | {'MATCH' if ok else 'DIFF'}",
                flush=True,
            )
    print(f"Soft-prefix vs Image match: {matches}/{total}", flush=True)

    # Free Qwen before loading SmolVLM
    del qa
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Verify SmolVLM-Instruct loads and answers
    print("\n--- SmolVLM-Instruct smoke ---", flush=True)
    smol = SmolVlmMemoryQa()
    for q in samples[0].metadata["qa"][:2]:
        ans = smol.answer(q["question"], image=samples[0].image)
        print(f"  Q: {q['question']} | gt={q['answer']!r} | smol={ans!r} ({smol.last_timing_ms.get('end_to_end_ms', 0.0):.0f}ms)", flush=True)
    print("=== SMOKE TEST PASSED ===", flush=True)


def run_benchmark(args) -> None:
    import torch
    from visual_memory_benchmark.models.hf_adapters import (
        Qwen25VlMemoryQa,
        SmolVlmMemoryQa,
        _load_qwen25_vl,
        _load_smolvlm,
        _load_vae,
    )

    root = REPO_ROOT
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)", flush=True)

    if args.smoke_only:
        run_smoke(root, out)
        return

    eval_items, cal_ids, manifest = stage_gqa_eval_and_cal(root, n_images=args.n_images, n_cal=args.n_cal)
    samples_256 = load_samples(root, eval_items, 256)
    (out / "eval_subset.json").write_text(json.dumps({
        "n_images": len(eval_items),
        "n_cal": len(cal_ids),
        "eval_image_ids": [x["image_id"] for x in eval_items],
        "cal_image_ids": cal_ids,
        "seed": SEED,
    }, indent=2))

    # ------------------------------------------------------------------
    # PART A: 256px Main Head-to-Head
    # ------------------------------------------------------------------
    print(f"\n=== PART A: 256px Head-to-Head (N={len(samples_256)}) ===", flush=True)
    qa = Qwen25VlMemoryQa()

    # Fit out-of-sample PCA basis on strictly disjoint calibration images
    pca_path = out / "pca_basis.npz"
    if pca_path.is_file():
        z = np.load(pca_path)
        pca_basis = PcaBasis(mean=z["mean"], components=z["components"])
        print(f"Loaded cached PCA basis from {pca_path}", flush=True)
    else:
        pca_basis = fit_pca_basis(qa, root, cal_ids, 256, max_rank=256)
        np.savez_compressed(pca_path, mean=pca_basis.mean, components=pca_basis.components)

    # Pre-encode all SD-VAE latents and Qwen visual tokens once for speed & clean timing
    vae_codecs = {
        "latent_legacy": RealVisualLatentCodec("latent_legacy", 256, compression_mode="legacy_bilinear_uint8"),
        "latent_lloyd_max": RealVisualLatentCodec("latent_lloyd_max", 256, compression_mode="fullres_lloyd_max"),
        "latent_dct_rans": RealVisualLatentCodec("latent_dct_rans", 256, compression_mode="dct_rans"),
        "latent_rwht_e8": RealVisualLatentCodec("latent_rwht_e8", 256, compression_mode="rwht_e8"),
    }
    img_codecs = {
        "webp_lex": PillowImageCodec("webp_lex", 256, "WEBP", selection_mode="lexicographic"),
        "webp_psnr_fine": PillowImageCodec("webp_psnr_fine", 256, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr"),
    }
    oracle_codec = OriginalRawCodec("original_raw_oracle", 256)

    # Save exact reconstructions for cross-family judge in Part C
    recon_cache_dir = out / "recons_256"
    recon_cache_dir.mkdir(parents=True, exist_ok=True)
    save_for_cf = {"original_raw_oracle", "webp_psnr_fine", "latent_legacy", "latent_dct_rans"}

    rows_256: list[dict] = []
    payload_eval_cache: dict[tuple[str, str], tuple[float, float, float, float, Image.Image]] = {}
    import hashlib

    def _eval_image_qa(image: Image.Image, questions: list[dict]) -> tuple[float, float]:
        correct = 0
        ms = 0.0
        for q in questions:
            raw = qa.answer(q["question"], image=image)
            ms += qa.last_timing_ms.get("end_to_end_ms", 0.0)
            pred = normalize_answer(raw, q["answer"])
            correct += int(pred == q["answer"])
        return correct / len(questions), ms

    for idx, s in enumerate(samples_256, start=1):
        qs = s.metadata["qa"]
        # 1. Original raw oracle (reported across all budgets for easy reference)
        ora_art = oracle_codec.encode(s, 999999)
        ora_acc, ora_qa_ms = _eval_image_qa(s.image, qs)
        p_ora = recon_cache_dir / "original_raw_oracle" / f"{s.sample_id}.png"
        p_ora.parent.mkdir(parents=True, exist_ok=True)
        s.image.save(p_ora)
        for b in BUDGETS_256:
            rows_256.append({
                "sample_id": s.sample_id, "method_name": "original_raw_oracle", "budget_bytes": b,
                "stored_bytes": ora_art.stored_bytes, "scene_qa_accuracy": ora_acc,
                "psnr": 99.0, "encode_ms": 0.0, "decode_ms": 0.0, "qa_ms": ora_qa_ms,
            })

        # 2. Image codecs (WebP lex & PSNR fine)
        for name, codec in img_codecs.items():
            for b in BUDGETS_256:
                t0 = perf_counter()
                art = codec.encode(s, b)
                enc_ms = (perf_counter() - t0) * 1000.0
                ckey = (s.sample_id, hashlib.sha1(art.payload).hexdigest())
                if ckey in payload_eval_cache:
                    acc, qa_ms, p_val, dec_ms, rec = payload_eval_cache[ckey]
                else:
                    t1 = perf_counter()
                    rec = codec.decode(art)
                    dec_ms = (perf_counter() - t1) * 1000.0
                    acc, qa_ms = _eval_image_qa(rec, qs)
                    p_val = psnr_pil(s.image, rec)
                    payload_eval_cache[ckey] = (acc, qa_ms, p_val, dec_ms, rec)
                rows_256.append({
                    "sample_id": s.sample_id, "method_name": name, "budget_bytes": b,
                    "stored_bytes": art.stored_bytes, "scene_qa_accuracy": acc,
                    "psnr": p_val, "encode_ms": enc_ms, "decode_ms": dec_ms, "qa_ms": qa_ms,
                })
                if name in save_for_cf and b in BUDGETS_CROSS_FAMILY:
                    p = recon_cache_dir / name / str(b) / f"{s.sample_id}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    rec.save(p)

        # 3. SD-VAE latent codecs
        for name, codec in vae_codecs.items():
            for b in BUDGETS_256:
                t0 = perf_counter()
                art = codec.encode(s, b)
                enc_ms = (perf_counter() - t0) * 1000.0
                ckey = (s.sample_id, hashlib.sha1(art.payload).hexdigest())
                if ckey in payload_eval_cache:
                    acc, qa_ms, p_val, dec_ms, rec = payload_eval_cache[ckey]
                else:
                    t1 = perf_counter()
                    rec = codec.decode(art)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dec_ms = (perf_counter() - t1) * 1000.0
                    acc, qa_ms = _eval_image_qa(rec, qs)
                    p_val = psnr_pil(s.image, rec)
                    payload_eval_cache[ckey] = (acc, qa_ms, p_val, dec_ms, rec)
                lh = art.aux.get("latent_hw", (None,))[0]
                rows_256.append({
                    "sample_id": s.sample_id, "method_name": name, "budget_bytes": b,
                    "stored_bytes": art.stored_bytes, "scene_qa_accuracy": acc,
                    "psnr": p_val, "encode_ms": enc_ms, "decode_ms": dec_ms,
                    "qa_ms": qa_ms, "latent_h": lh,
                })
                if name in save_for_cf and b in BUDGETS_CROSS_FAMILY:
                    p = recon_cache_dir / name / str(b) / f"{s.sample_id}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    rec.save(p)

        # Clear per-sample cached PIL images to keep RAM tiny
        payload_eval_cache.clear()

        # 4. Direct VLM Soft-Prefix (PCA basis fit strictly on disjoint cal set)
        toks, tok_info = qa.extract_visual_tokens(s.image)
        gh, gw = int(tok_info["grid_thw"][0][1]) // 2, int(tok_info["grid_thw"][0][2]) // 2
        in_grid = (gh, gw) if gh * gw == toks.shape[0] else None
        for b in BUDGETS_256:
            t0 = perf_counter()
            payload, meta = compress_visual_tokens(toks, b, pca_basis=pca_basis, grid_hw=in_grid)
            enc_ms = (perf_counter() - t0) * 1000.0
            t1 = perf_counter()
            embeds = decompress_visual_tokens(payload, pca_basis=pca_basis)
            dec_ms = (perf_counter() - t1) * 1000.0
            correct = 0
            qa_ms = 0.0
            for q in qs:
                raw, sp_info = qa.answer_from_visual_embeds(q["question"], embeds, grid_hw=meta.get("pooled_grid_hw"))
                qa_ms += sp_info["prefill_and_gen_ms"]
                pred = normalize_answer(raw, q["answer"])
                correct += int(pred == q["answer"])
            rows_256.append({
                "sample_id": s.sample_id, "method_name": "vlm_soft_prefix_pca", "budget_bytes": b,
                "stored_bytes": len(payload), "scene_qa_accuracy": correct / len(qs),
                "psnr": None, "encode_ms": enc_ms, "decode_ms": dec_ms, "qa_ms": qa_ms,
                "num_visual_tokens": meta["num_visual_tokens"],
            })

        if idx % 4 == 0 or idx == len(samples_256):
            print(f"  Part A progress: {idx}/{len(samples_256)}", flush=True)

    write_csv_rows(out / "per_scene_256.csv", rows_256)
    summary_256 = summarize_rows(rows_256, out / "aggregate_256.csv")
    bd_256 = {
        "vs_webp_psnr_fine": compute_bd_report(rows_256, BUDGETS_256, "webp_psnr_fine"),
        "vs_webp_lex": compute_bd_report(rows_256, BUDGETS_256, "webp_lex"),
    }
    (out / "bd_rate_256.json").write_text(json.dumps(bd_256, indent=2))
    print("\n--- Part A Summary (256px) ---", flush=True)
    for r in summary_256:
        print(f"  {r['method_name']:22s} | B={r['budget_bytes']:4d} | bytes={r['stored_bytes_mean']:7.1f} | QA={r['scene_qa_accuracy_mean']:.3f} [{r['scene_qa_accuracy_ci95_low']:.3f},{r['scene_qa_accuracy_ci95_high']:.3f}] | qa_ms={r['qa_ms_mean']:.1f}", flush=True)

    # ------------------------------------------------------------------
    # PART B: 384px Scaling Check
    # ------------------------------------------------------------------
    if not args.skip_384:
        print(f"\n=== PART B: 384px High-Res Scaling Check (N={len(eval_items)}) ===", flush=True)
        samples_384 = load_samples(root, eval_items, 384)
        ora_384 = OriginalRawCodec("original_raw_oracle_384", 384)
        webp_384 = PillowImageCodec("webp_psnr_fine_384", 384, "WEBP", resolutions=FINE_RESOLUTIONS, qualities=FINE_QUALITIES, selection_mode="psnr")
        dct_384 = RealVisualLatentCodec("latent_dct_rans_384", 384, compression_mode="dct_rans")
        rows_384: list[dict] = []
        for idx, s in enumerate(samples_384, start=1):
            qs = s.metadata["qa"]
            oa = ora_384.encode(s, 9999999)
            oacc, oqa_ms = _eval_image_qa(s.image, qs)
            for b in BUDGETS_384:
                rows_384.append({
                    "sample_id": s.sample_id, "method_name": "original_raw_oracle_384", "budget_bytes": b,
                    "stored_bytes": oa.stored_bytes, "scene_qa_accuracy": oacc,
                    "psnr": 99.0, "encode_ms": 0.0, "decode_ms": 0.0, "qa_ms": oqa_ms,
                })
            cache_384: dict[str, tuple[float, float, float, float]] = {}
            for name, codec in (("webp_psnr_fine_384", webp_384), ("latent_dct_rans_384", dct_384)):
                for b in BUDGETS_384:
                    t0 = perf_counter()
                    art = codec.encode(s, b)
                    enc_ms = (perf_counter() - t0) * 1000.0
                    h = hashlib.sha1(art.payload).hexdigest()
                    if h in cache_384:
                        acc, qa_ms, p_val, dec_ms = cache_384[h]
                    else:
                        t1 = perf_counter()
                        rec = codec.decode(art)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        dec_ms = (perf_counter() - t1) * 1000.0
                        acc, qa_ms = _eval_image_qa(rec, qs)
                        p_val = psnr_pil(s.image, rec)
                        cache_384[h] = (acc, qa_ms, p_val, dec_ms)
                    rows_384.append({
                        "sample_id": s.sample_id, "method_name": name, "budget_bytes": b,
                        "stored_bytes": art.stored_bytes, "scene_qa_accuracy": acc,
                        "psnr": p_val, "encode_ms": enc_ms, "decode_ms": dec_ms, "qa_ms": qa_ms,
                    })
            if idx % 8 == 0 or idx == len(samples_384):
                print(f"  Part B progress: {idx}/{len(samples_384)}", flush=True)
        write_csv_rows(out / "per_scene_384.csv", rows_384)
        summarize_rows(rows_384, out / "aggregate_384.csv")
        (out / "bd_rate_384.json").write_text(json.dumps(compute_bd_report(rows_384, BUDGETS_384, "webp_psnr_fine_384"), indent=2))

    # Free Qwen + VAE before SmolVLM
    _load_qwen25_vl.cache_clear()
    _load_vae.cache_clear()
    del qa
    del vae_codecs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART C: Cross-Family VLM Judge (SmolVLM-Instruct)
    # ------------------------------------------------------------------
    if not args.skip_cross_family:
        print(f"\n=== PART C: Cross-Family Judge SmolVLM-Instruct (N={len(eval_items)}) ===", flush=True)
        smol = SmolVlmMemoryQa()
        # Map stored bytes from rows_256
        rate_map = {(r["sample_id"], r["method_name"], int(r["budget_bytes"])): int(r["stored_bytes"]) for r in rows_256}
        rows_cf: list[dict] = []
        for idx, s in enumerate(samples_256, start=1):
            qs = s.metadata["qa"]
            # Oracle
            ora_img = Image.open(recon_cache_dir / "original_raw_oracle" / f"{s.sample_id}.png").convert("RGB")
            correct = sum(int(normalize_answer(smol.answer(q["question"], image=ora_img), q["answer"]) == q["answer"]) for q in qs)
            for b in BUDGETS_CROSS_FAMILY:
                rows_cf.append({
                    "sample_id": s.sample_id, "method_name": "original_raw_oracle", "budget_bytes": b,
                    "stored_bytes": rate_map[(s.sample_id, "original_raw_oracle", b)],
                    "scene_qa_accuracy": correct / len(qs),
                })
            for name in ("webp_psnr_fine", "latent_legacy", "latent_dct_rans"):
                for b in BUDGETS_CROSS_FAMILY:
                    im_path = recon_cache_dir / name / str(b) / f"{s.sample_id}.png"
                    rec = Image.open(im_path).convert("RGB")
                    correct = sum(int(normalize_answer(smol.answer(q["question"], image=rec), q["answer"]) == q["answer"]) for q in qs)
                    rows_cf.append({
                        "sample_id": s.sample_id, "method_name": name, "budget_bytes": b,
                        "stored_bytes": rate_map[(s.sample_id, name, b)],
                        "scene_qa_accuracy": correct / len(qs),
                    })
            if idx % 8 == 0 or idx == len(samples_256):
                print(f"  Part C progress: {idx}/{len(samples_256)}", flush=True)
        write_csv_rows(out / "cross_family_per_scene.csv", rows_cf)
        summarize_rows(rows_cf, out / "cross_family_smolvlm.csv")
        cf_bd = compute_bd_report(rows_cf, BUDGETS_CROSS_FAMILY, "webp_psnr_fine")
        # Also compute paired diffs vs webp_psnr_fine per budget
        paired: list[dict] = []
        by_mb: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
        for r in rows_cf:
            by_mb[(r["method_name"], int(r["budget_bytes"]))][r["sample_id"]] = float(r["scene_qa_accuracy"])
        for b in BUDGETS_CROSS_FAMILY:
            ref = by_mb[("webp_psnr_fine", b)]
            for m in ("latent_legacy", "latent_dct_rans", "original_raw_oracle"):
                cur = by_mb[(m, b)]
                sids = sorted(set(ref) & set(cur))
                diffs = [cur[sid] - ref[sid] for sid in sids]
                lo, hi = bootstrap_ci(diffs, f"cf:{m}:{b}")
                paired.append({
                    "method_name": m, "reference": "webp_psnr_fine", "budget_bytes": b,
                    "n_paired": len(sids), "diff_mean": float(np.mean(diffs)),
                    "ci95_low": lo, "ci95_high": hi,
                })
        (out / "cross_family_contrasts.json").write_text(json.dumps({"bd_rate": cf_bd, "paired": paired}, indent=2))
        _load_smolvlm.cache_clear()
        del smol
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== ALL NEXTGEN BENCHMARKS COMPLETE ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-images", type=int, default=64)
    parser.add_argument("--n-cal", type=int, default=64)
    parser.add_argument("--output", default="results/nextgen_pilot")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-384", action="store_true")
    parser.add_argument("--skip-cross-family", action="store_true")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
