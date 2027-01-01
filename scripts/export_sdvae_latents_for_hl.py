#!/usr/bin/env python3
"""Export real SD-VAE latents for offline Heuristic Learning (HL) entropy synthesis.

Exports strictly disjoint GQA splits:
  - hl_train_256.npz / hl_train_384.npz : N=64 GQA train images (fit/calibration ONLY)
  - hl_val_256.npz   / hl_val_384.npz   : N=32 GQA train images (HL evolution scoring ONLY)
  - video_temporal_32f.npz              : 8x32-frame streams built ONLY from hl_val images
  - eval_n288_256.npz / eval_n288_384.npz : canonical N=288 eval latents (for offline RD check;
                                            NEVER touched during HL evolution or calibration!)

Enforces hardcoded assert_disjoint_image_ids against ALL 10,234 GQA val IDs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageEnhance
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_formal_gqa
from train_zero_decode_vlm import _fetch_remotezip_member, _fetch_vg_image, _requests_session
from visual_memory_benchmark.codecs.neural_visual_memory import assert_disjoint_image_ids

SEED = 20261232


def _jitter_frame(base: Image.Image, rng: random.Random) -> Image.Image:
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


@torch.no_grad()
def _encode_images_batched(vae, images: list[Image.Image], image_size: int, batch_size: int = 16) -> np.ndarray:
    device = next(vae.parameters()).device
    dtype = next(vae.parameters()).dtype
    scale = float(vae.config.scaling_factor)
    chunks: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch_imgs = images[start : start + batch_size]
        arrs = []
        for im in batch_imgs:
            rgb = im.convert("RGB")
            if rgb.size != (image_size, image_size):
                rgb = rgb.resize((image_size, image_size), Image.Resampling.LANCZOS)
            a = np.asarray(rgb, dtype=np.float32) / 255.0
            a = a * 2.0 - 1.0
            arrs.append(np.transpose(a, (2, 0, 1)))
        x = torch.from_numpy(np.stack(arrs, axis=0)).to(device=device, dtype=dtype)
        lat = vae.encode(x).latent_dist.mean * scale
        chunks.append(lat.detach().to("cpu", dtype=torch.float16).numpy())
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results/hl_latent_cache")
    parser.add_argument("--n-hl-train", type=int, default=64)
    parser.add_argument("--n-hl-val", type=int, default=32)
    parser.add_argument("--n-video-streams", type=int, default=8)
    parser.add_argument("--stream-len", type=int, default=32)
    args = parser.parse_args()

    t0 = perf_counter()
    root = REPO_ROOT
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = root / "data/gqa/raw"
    raw.mkdir(parents=True, exist_ok=True)

    val_q_path = raw / "val_balanced_questions.json"
    val_sg_path = raw / "val_sceneGraphs.json"
    train_q_path = raw / "train_balanced_questions.json"
    _fetch_remotezip_member("https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip", "val_balanced_questions.json", val_q_path)
    _fetch_remotezip_member("https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip", "val_sceneGraphs.json", val_sg_path)
    _fetch_remotezip_member("https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip", "train_balanced_questions.json", train_q_path)

    eval_manifest_path = root / "data/gqa/formal_n288_manifest.json"
    if eval_manifest_path.is_file():
        eval_manifest = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    else:
        eval_manifest = prepare_formal_gqa.manifest(root)
        eval_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        eval_manifest_path.write_text(json.dumps(eval_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    eval_n288_ids = [str(it["image_id"]) for it in eval_manifest["images"]]
    eval_n288_set = set(eval_n288_ids)
    assert len(eval_n288_set) == 288

    val_qs = json.loads(val_q_path.read_text(encoding="utf-8"))
    val_all_ids = {str(q["imageId"]) for q in val_qs.values()}
    forbidden = eval_n288_set | val_all_ids
    del val_qs

    need_total = args.n_hl_train + args.n_hl_val
    train_qs = json.loads(train_q_path.read_text(encoding="utf-8"))
    cand_pool = sorted({str(q["imageId"]) for q in train_qs.values()} - forbidden)
    del train_qs

    rng = random.Random(SEED)
    rng.shuffle(cand_pool)

    sess = _requests_session()
    # Stage HL train+val images
    staged_hl_ids: list[str] = []
    ptr = 0
    while len(staged_hl_ids) < need_total and ptr < len(cand_pool):
        chunk = cand_pool[ptr : ptr + (need_total - len(staged_hl_ids) + 24)]
        ptr += len(chunk)
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_fetch_vg_image, sess, root, iid): iid for iid in chunk}
            for fut in as_completed(futs):
                if fut.result():
                    staged_hl_ids.append(futs[fut])
        staged_hl_ids = sorted(set(staged_hl_ids))
    staged_hl_ids = staged_hl_ids[:need_total]
    rng.shuffle(staged_hl_ids)
    hl_train_ids = sorted(staged_hl_ids[: args.n_hl_train])
    hl_val_ids = sorted(staged_hl_ids[args.n_hl_train : need_total])

    # HARD ZERO-LEAKAGE ASSERTIONS
    assert_disjoint_image_ids(hl_train_ids, eval_n288_ids, context="hl_train vs N288")
    assert_disjoint_image_ids(hl_val_ids, eval_n288_ids, context="hl_val vs N288")
    assert_disjoint_image_ids(hl_train_ids, hl_val_ids, context="hl_train vs hl_val")
    assert_disjoint_image_ids(hl_train_ids + hl_val_ids, val_all_ids, context="hl_train+val vs all GQA val")
    print(f"PROVEN ZERO LEAKAGE: |hl_train|={len(hl_train_ids)}, |hl_val|={len(hl_val_ids)}, |eval_N288|={len(eval_n288_ids)}, |val_all|={len(val_all_ids)}, overlaps=0", flush=True)

    # Stage canonical N=288 eval images
    eval_missing = [iid for iid in eval_n288_ids if not (root / f"data/gqa/images/{iid}.jpg").is_file()]
    if eval_missing:
        print(f"Downloading {len(eval_missing)}/288 canonical eval images...", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_fetch_vg_image, sess, root, iid): iid for iid in eval_missing}
            for fut in as_completed(futs):
                if not fut.result():
                    raise RuntimeError(f"Failed to download eval image {futs[fut]}")

    # Load frozen SD-VAE-ft-mse on GPU FP16
    from diffusers import AutoencoderKL

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading stabilityai/sd-vae-ft-mse on {device} ({dtype})...", flush=True)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()

    def _load_pils(ids: list[str]) -> list[Image.Image]:
        return [Image.open(root / f"data/gqa/images/{iid}.jpg").convert("RGB") for iid in ids]

    print("Encoding hl_train (64) & hl_val (32) at 256px and 384px...", flush=True)
    hl_train_imgs = _load_pils(hl_train_ids)
    hl_val_imgs = _load_pils(hl_val_ids)
    np.savez_compressed(
        out_dir / "hl_train_256.npz",
        latents=_encode_images_batched(vae, hl_train_imgs, 256),
        image_ids=np.asarray(hl_train_ids),
    )
    np.savez_compressed(
        out_dir / "hl_train_384.npz",
        latents=_encode_images_batched(vae, hl_train_imgs, 384),
        image_ids=np.asarray(hl_train_ids),
    )
    np.savez_compressed(
        out_dir / "hl_val_256.npz",
        latents=_encode_images_batched(vae, hl_val_imgs, 256),
        image_ids=np.asarray(hl_val_ids),
    )
    np.savez_compressed(
        out_dir / "hl_val_384.npz",
        latents=_encode_images_batched(vae, hl_val_imgs, 384),
        image_ids=np.asarray(hl_val_ids),
    )

    print("Encoding canonical N=288 eval latents at 256px and 384px...", flush=True)
    eval_imgs = _load_pils(eval_n288_ids)
    np.savez_compressed(
        out_dir / "eval_n288_256.npz",
        latents=_encode_images_batched(vae, eval_imgs, 256),
        image_ids=np.asarray(eval_n288_ids),
    )
    np.savez_compressed(
        out_dir / "eval_n288_384.npz",
        latents=_encode_images_batched(vae, eval_imgs, 384),
        image_ids=np.asarray(eval_n288_ids),
    )

    print(f"Encoding {args.n_video_streams}x{args.stream_len}f temporal streams (from hl_val ONLY)...", flush=True)
    vrng = random.Random(SEED + 99)
    all_streams = []
    for e in range(args.n_video_streams):
        chosen_idx = vrng.sample(range(len(hl_val_imgs)), k=5)  # 3 needles + 2 bg
        needle_imgs = [hl_val_imgs[i].resize((256, 256), Image.Resampling.LANCZOS) for i in chosen_idx[:3]]
        bg_imgs = [hl_val_imgs[i].resize((256, 256), Image.Resampling.LANCZOS) for i in chosen_idx[3:]]
        needle_pos = sorted(vrng.sample(range(2, args.stream_len - 2), k=3))
        nmap = dict(zip(needle_pos, needle_imgs))
        frames = []
        for t in range(args.stream_len):
            if t in nmap:
                frames.append(nmap[t])
            else:
                bg_idx = 0 if t < args.stream_len // 2 else 1
                frames.append(_jitter_frame(bg_imgs[bg_idx], vrng))
        stream_lat = _encode_images_batched(vae, frames, 256, batch_size=16)
        all_streams.append(stream_lat)
    np.savez_compressed(
        out_dir / "video_temporal_32f.npz",
        streams=np.stack(all_streams, axis=0),  # (S, T, 4, 32, 32) fp16
    )

    meta = {
        "n_hl_train": len(hl_train_ids),
        "n_hl_val": len(hl_val_ids),
        "n_eval_n288": len(eval_n288_ids),
        "hl_train_ids": hl_train_ids,
        "hl_val_ids": hl_val_ids,
        "disjoint_from_val_all": True,
        "elapsed_s": perf_counter() - t0,
    }
    (out_dir / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sizes = {p.name: round(p.stat().st_size / (1024 * 1024), 2) for p in sorted(out_dir.glob("*.npz"))}
    print(f"Export DONE in {meta['elapsed_s']:.1f}s | sizes (MB): {sizes}", flush=True)


if __name__ == "__main__":
    main()
