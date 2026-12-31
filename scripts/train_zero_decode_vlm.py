#!/usr/bin/env python3
"""Zero-Decode Native Visual Memory Compressor training script (T4-friendly).

Subcommands:
  --stage-train   : Fetch GQA val/train JSONs via remotezip + stage strictly
                    disjoint train VG images and canonical N=288 eval images.
  --build-cache   : Run 1-sample Qwen2.5-VL sanity check, then pre-extract
                    post-merger ViT tokens (50% 256px / 50% 384px) and frozen
                    teacher top-64 first-answer logits for all train pairs.
  --train         : Stage 1 (fast feature alignment) and optional Stage 2
                    (frozen FP16 Qwen2.5-VL KL + Next-Token CE distillation)
                    with FP32 compressor, gradient checkpointing & GradScaler.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_formal_gqa
from visual_memory_benchmark.codecs.neural_visual_memory import (
    DEFAULT_BUDGETS,
    NeuralVisualMemoryModel,
    assert_disjoint_image_ids,
    pool_tokens_2d,
)

SEED = 20261231
INSTRUCTION_TEXT = (
    "Answer the question using only the supplied memory. Reply with only the short answer, "
    "without explanation. For a count reply with one integer; for yes/no reply yes or no; "
    "for a left/right question reply left or right. If unsupported, reply unknown.\n"
)


def _requests_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    sess = requests.Session()
    retry = Retry(
        total=6,
        backoff_factor=2.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _fetch_remotezip_member(zip_url: str, member_suffix: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    from remotezip import RemoteZip

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {member_suffix} from {zip_url}...", flush=True)
    sess = _requests_session()
    with RemoteZip(zip_url, session=sess, initial_buffer_size=2 * 1024 * 1024) as rz:
        target = next(n for n in rz.namelist() if n.endswith(member_suffix))
        data = rz.read(target)
    dest.write_bytes(data)
    print(f"  saved {dest} ({len(data) / (1024 * 1024):.1f} MB)", flush=True)


def _fetch_vg_image(sess, root: Path, image_id: str) -> bool:
    target = root / "data/gqa/images" / f"{image_id}.jpg"
    if target.is_file() and target.stat().st_size > 0:
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    for url in (
        f"https://cs.stanford.edu/people/rak248/VG_100K/{image_id}.jpg",
        f"https://cs.stanford.edu/people/rak248/VG_100K_2/{image_id}.jpg",
    ):
        try:
            r = sess.get(url, timeout=45)
            if r.status_code == 200 and len(r.content) > 512:
                target.write_bytes(r.content)
                with Image.open(target) as im:
                    im.verify()
                return True
        except Exception:
            continue
    return False


def stage_train_and_eval(root: Path, n_train: int, train_manifest_path: Path) -> None:
    raw = root / "data/gqa/raw"
    raw.mkdir(parents=True, exist_ok=True)
    val_q_path = raw / "val_balanced_questions.json"
    val_sg_path = raw / "val_sceneGraphs.json"
    train_q_path = raw / "train_balanced_questions.json"
    train_sg_path = raw / "train_sceneGraphs.json"

    _fetch_remotezip_member(
        "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip",
        "val_balanced_questions.json",
        val_q_path,
    )
    _fetch_remotezip_member(
        "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip",
        "val_sceneGraphs.json",
        val_sg_path,
    )
    _fetch_remotezip_member(
        "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip",
        "train_balanced_questions.json",
        train_q_path,
    )
    _fetch_remotezip_member(
        "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip",
        "train_sceneGraphs.json",
        train_sg_path,
    )

    # 1. Build/verify canonical N=288 eval manifest
    eval_manifest_path = root / "data/gqa/formal_n288_manifest.json"
    if eval_manifest_path.is_file():
        eval_manifest = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    else:
        eval_manifest = prepare_formal_gqa.manifest(root)
        eval_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        eval_manifest_path.write_text(json.dumps(eval_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    eval_n288_ids = {str(it["image_id"]) for it in eval_manifest["images"]}
    assert len(eval_n288_ids) == 288, f"Expected 288 eval IDs, got {len(eval_n288_ids)}"

    # Exclude ALL val image IDs too (strict split separation)
    val_qs = json.loads(val_q_path.read_text(encoding="utf-8"))
    val_all_ids = {str(q["imageId"]) for q in val_qs.values()}
    forbidden_ids = eval_n288_ids | val_all_ids
    print(f"Forbidden eval/val IDs: N288={len(eval_n288_ids)}, val_all={len(val_all_ids)}, union={len(forbidden_ids)}", flush=True)

    # Reuse existing train manifest prefix if expanding from e.g. 1500 -> 2500
    existing_items: list[dict] = []
    if train_manifest_path.is_file():
        old = json.loads(train_manifest_path.read_text(encoding="utf-8"))
        existing_items = list(old.get("images", []))
    existing_ids = {str(it["image_id"]) for it in existing_items}
    assert_disjoint_image_ids(existing_ids, eval_n288_ids, context="existing train vs N288")
    assert_disjoint_image_ids(existing_ids, val_all_ids, context="existing train vs all val")

    need_more = n_train - len(existing_items)
    train_sgs = json.loads(train_sg_path.read_text(encoding="utf-8")) if train_sg_path.is_file() else {}
    # Backfill 1 scene-graph count question onto existing train items missing count
    # (for strict 6-group balance matching the evaluation benchmark, zero val overlap!)
    backfilled = 0
    for it in existing_items:
        if any(q.get("group") == "count" for q in it.get("qa", [])):
            continue
        iid = str(it["image_id"])
        if iid in train_sgs:
            ci = prepare_formal_gqa.count_item(iid, train_sgs[iid])
            if ci is not None:
                it["qa"].append({
                    "question_id": f"sg_count_{iid}",
                    "group": "count",
                    "question": ci["question"],
                    "answer": ci["answer"],
                })
                backfilled += 1
    if backfilled:
        print(f"Backfilled {backfilled} train_sceneGraphs count questions onto existing train images.", flush=True)

    if need_more > 0:
        print(f"Scanning train_balanced_questions.json to select {need_more} more disjoint images (target={n_train})...", flush=True)
        train_qs = json.loads(train_q_path.read_text(encoding="utf-8"))
        by_img: dict[str, dict[str, list[dict]]] = {}
        for qid, q in train_qs.items():
            img_id = str(q["imageId"])
            if img_id in forbidden_ids or img_id in existing_ids:
                continue
            grp = prepare_formal_gqa.classify(q)
            if grp is None:
                continue
            ans = " ".join(str(q["answer"]).lower().split())
            if not ans or len(ans) > 20:
                continue
            by_img.setdefault(img_id, {}).setdefault(grp, []).append({
                "question_id": qid,
                "group": grp,
                "question": q["question"],
                "answer": ans,
            })

        # Add scene-graph count questions for strict 6-group coverage
        for img_id, gmap in by_img.items():
            if img_id in train_sgs:
                ci = prepare_formal_gqa.count_item(img_id, train_sgs[img_id])
                if ci is not None:
                    gmap.setdefault("count", []).append({
                        "question_id": f"sg_count_{img_id}",
                        "group": "count",
                        "question": ci["question"],
                        "answer": ci["answer"],
                    })

        # Prefer images with >= 3 distinct functional groups (rich multi-group coverage)
        rich_pool = sorted(img_id for img_id, gmap in by_img.items() if len(gmap) >= 3)
        rng = random.Random(SEED)
        rng.shuffle(rich_pool)
        if len(rich_pool) < need_more:
            extra = sorted(img_id for img_id, gmap in by_img.items() if len(gmap) == 2)
            rng.shuffle(extra)
            rich_pool.extend(extra)
        if len(rich_pool) < need_more:
            extra = sorted(img_id for img_id, gmap in by_img.items() if len(gmap) == 1)
            rng.shuffle(extra)
            rich_pool.extend(extra)

        sess = _requests_session()
        added: list[dict] = []
        # Download in batches until we hit need_more verified images
        ptr = 0
        while len(added) < need_more and ptr < len(rich_pool):
            chunk_sz = min(max(64, (need_more - len(added)) + 32), len(rich_pool) - ptr)
            cand_ids = rich_pool[ptr : ptr + chunk_sz]
            ptr += chunk_sz
            ok_ids: list[str] = []
            with ThreadPoolExecutor(max_workers=16) as pool:
                futs = {pool.submit(_fetch_vg_image, sess, root, iid): iid for iid in cand_ids}
                for fut in as_completed(futs):
                    iid = futs[fut]
                    if fut.result():
                        ok_ids.append(iid)
            for iid in sorted(ok_ids):
                if len(added) >= need_more:
                    break
                gmap = by_img[iid]
                grps = sorted(gmap.keys())
                rng.shuffle(grps)
                selected_qa = []
                # Prioritize underrepresented fine-grained groups (count, attribute, state)
                for prio in ("count", "attribute", "state"):
                    if prio in gmap and len(selected_qa) < 3:
                        selected_qa.append(rng.choice(gmap[prio]))
                for g in grps:
                    if len(selected_qa) >= 2 and (len(selected_qa) >= 3 or g in ("count", "attribute", "state")):
                        continue
                    if any(sq["group"] == g for sq in selected_qa):
                        continue
                    selected_qa.append(rng.choice(gmap[g]))
                if len(selected_qa) < 2:
                    all_q = [q for qs in gmap.values() for q in qs]
                    if len(all_q) >= 2:
                        selected_qa = rng.sample(all_q, 2)
                    else:
                        selected_qa = all_q
                added.append({
                    "image_id": iid,
                    "image_relpath": f"data/gqa/images/{iid}.jpg",
                    "qa": selected_qa,
                })
            print(f"  train staging progress: {len(existing_items) + len(added)}/{n_train}", flush=True)

        existing_items.extend(added)

    # Also ensure all 288 eval images are staged locally
    eval_missing = [it["image_id"] for it in eval_manifest["images"] if not (root / it["image_relpath"]).is_file()]
    if eval_missing:
        print(f"Downloading {len(eval_missing)}/288 canonical eval images...", flush=True)
        sess = _requests_session()
        done = 0
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_fetch_vg_image, sess, root, iid): iid for iid in eval_missing}
            for fut in as_completed(futs):
                ok = fut.result()
                if not ok:
                    raise RuntimeError(f"Failed to stage eval image {futs[fut]}")
                done += 1
                if done % 48 == 0 or done == len(eval_missing):
                    print(f"  eval staged {done}/{len(eval_missing)}", flush=True)

    train_ids = {str(it["image_id"]) for it in existing_items}
    # HARD ZERO-LEAKAGE ASSERTS
    assert train_ids.isdisjoint(eval_n288_ids), "CRITICAL: train overlaps N288 eval!"
    assert_disjoint_image_ids(train_ids, eval_n288_ids, context="final train vs N288")
    assert_disjoint_image_ids(train_ids, val_all_ids, context="final train vs all val")

    payload = {
        "schema_version": 1,
        "seed": SEED,
        "n_images": len(existing_items),
        "n_questions": sum(len(x["qa"]) for x in existing_items),
        "disjoint_from_formal_n288": True,
        "disjoint_from_gqa_val": True,
        "images": existing_items[:n_train],
    }
    train_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    train_manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Staged train manifest: {payload['n_images']} images, {payload['n_questions']} Qs -> {train_manifest_path}", flush=True)


def _compute_mrope_pos_ids(rope_owner, input_ids: torch.Tensor, image_grid_thw: torch.Tensor, attention_mask: torch.Tensor, image_pad_id: int) -> torch.Tensor | None:
    import inspect
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "image_grid_thw": image_grid_thw,
        "attention_mask": attention_mask,
    }
    if "mm_token_type_ids" in inspect.signature(rope_owner.get_rope_index).parameters:
        kwargs["mm_token_type_ids"] = (input_ids == image_pad_id).to(dtype=torch.int32)
    rope_out = rope_owner.get_rope_index(**kwargs)
    return rope_out[0] if isinstance(rope_out, tuple) else rope_out


def _prompt_for_k(question: str, k: int) -> str:
    placeholders = "<|vision_start|>" + ("<|image_pad|>" * k) + "<|vision_end|>"
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{placeholders}{INSTRUCTION_TEXT}Question: {question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _extract_tokens_batch(processor, model, images: list[Image.Image]) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
    """Extract post-merger visual tokens (FP16 CPU) for one image at a time cleanly."""
    tokens_out: list[torch.Tensor] = []
    grids_out: list[tuple[int, int]] = []
    for img in images:
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ""}]}]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        pixel_values = inputs["pixel_values"].to(device=model.device, dtype=model.dtype)
        image_grid_thw = inputs["image_grid_thw"]
        with torch.no_grad():
            feat_out = model.get_image_features(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
            if isinstance(feat_out, torch.Tensor):
                embeds = feat_out
            elif isinstance(feat_out, (tuple, list)):
                embeds = feat_out[0]
            elif hasattr(feat_out, "pooler_output") and feat_out.pooler_output is not None:
                po = feat_out.pooler_output
                embeds = po[0] if isinstance(po, (tuple, list)) else po
            else:
                embeds = feat_out.last_hidden_state
        if embeds.ndim == 3 and embeds.shape[0] == 1:
            embeds = embeds[0]
        gh = int(image_grid_thw[0, 1].item()) // 2
        gw = int(image_grid_thw[0, 2].item()) // 2
        tokens_out.append(embeds.detach().to("cpu", dtype=torch.float16))
        grids_out.append((gh, gw))
    return tokens_out, grids_out


def build_cache(root: Path, train_manifest_path: Path, cache_dir: Path, max_images: int = 0) -> None:
    from visual_memory_benchmark.models.hf_adapters import _load_qwen25_vl, Qwen25VlMemoryQa

    eval_manifest = json.loads((root / "data/gqa/formal_n288_manifest.json").read_text(encoding="utf-8"))
    eval_n288_ids = {str(it["image_id"]) for it in eval_manifest["images"]}
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    items = train_manifest["images"]
    if max_images > 0:
        items = items[:max_images]
    assert_disjoint_image_ids([x["image_id"] for x in items], eval_n288_ids, context="build_cache vs N288")

    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "vit_tokens.pt"
    teacher_path = cache_dir / "teacher_top64.pt"

    qa = Qwen25VlMemoryQa()
    processor, model = _load_qwen25_vl(qa.model_name)
    tokenizer = processor.tokenizer
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    rope_owner = model if hasattr(model, "get_rope_index") else getattr(model, "model", None)

    # 1-sample sanity check on GPU before spending time building cache
    print("=== Running 1-sample T4 sanity check ===", flush=True)
    s0 = items[0]
    im0 = Image.open(root / s0["image_relpath"]).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    q0 = s0["qa"][0]["question"]
    ans_img = qa.answer(q0, image=im0)
    t0_arr, info0 = qa.extract_visual_tokens(im0)
    gh0, gw0 = int(info0["grid_thw"][0][1]) // 2, int(info0["grid_thw"][0][2]) // 2
    ans_emb, timing0 = qa.answer_from_visual_embeds(q0, t0_arr, grid_hw=(gh0, gw0))
    print(f"  sanity parity: img_ans={ans_img!r} vs embed_ans={ans_emb!r} | tokens={t0_arr.shape} | grid={(gh0, gw0)} | mrope={timing0['mrope_used']}", flush=True)

    # Verify gradient flow through frozen FP16 Qwen2.5-VL with gradient checkpointing + GradScaler
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.train()  # needed for gradient checkpointing to engage in some HF versions
    prompt_t = _prompt_for_k(q0, t0_arr.shape[0])
    enc_t = tokenizer(prompt_t, return_tensors="pt", add_special_tokens=False).to(model.device)
    pad_mask = enc_t["input_ids"] == image_pad_id
    image_grid_thw = torch.tensor([[1, gh0 * 2, gw0 * 2]], device=model.device, dtype=torch.long)
    pos_ids = _compute_mrope_pos_ids(rope_owner, enc_t["input_ids"], image_grid_thw, enc_t["attention_mask"], image_pad_id)
    vis_probe = torch.from_numpy(t0_arr).to(device=model.device, dtype=model.dtype).detach().requires_grad_(True)
    inp_emb = model.get_input_embeddings()(enc_t["input_ids"]).clone()
    inp_emb[pad_mask] = vis_probe
    scaler = torch.amp.GradScaler("cuda", init_scale=16.0, growth_interval=10000)
    out_probe = model(inputs_embeds=inp_emb, attention_mask=enc_t["attention_mask"], position_ids=pos_ids, use_cache=False)
    loss_probe = out_probe.logits[:, -1, :].float().pow(2).mean()
    scaler.scale(loss_probe).backward()
    grad_ok = (vis_probe.grad is not None) and bool(torch.isfinite(vis_probe.grad).all().item()) and float(vis_probe.grad.abs().sum().item()) > 0.0
    print(f"  sanity grad check: grad_ok={grad_ok}, grad_norm={float(vis_probe.grad.float().norm().item()) if vis_probe.grad is not None else 0.0:.6f}, peak_vram_gb={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)
    model.eval()
    model.gradient_checkpointing_disable()
    if not grad_ok:
        raise RuntimeError("Sanity check failed: zero or non-finite gradients through frozen FP16 Qwen2.5-VL!")
    del out_probe, loss_probe, vis_probe, inp_emb
    torch.cuda.empty_cache()

    # Load existing cache to allow incremental expansion (1500 -> 2500)
    existing_tok: dict[str, dict[str, Any]] = torch.load(tok_path, map_location="cpu", weights_only=False) if tok_path.is_file() else {}
    existing_teacher: list[dict[str, Any]] = torch.load(teacher_path, map_location="cpu", weights_only=False) if teacher_path.is_file() else []
    done_pairs = {(r["image_id"], r["question_id"]) for r in existing_teacher}

    rng = random.Random(SEED)
    t_start = perf_counter()
    new_imgs = 0
    for idx, it in enumerate(items, start=1):
        iid = str(it["image_id"])
        if iid not in existing_tok:
            # 50% 256px / 50% 384px so one model generalizes to both tracks
            sz = 256 if (idx % 2 == 0) else 384
            img = Image.open(root / it["image_relpath"]).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
            toks_list, grids_list = _extract_tokens_batch(processor, model, [img])
            existing_tok[iid] = {"tokens": toks_list[0], "grid_hw": grids_list[0], "resize": sz}
            new_imgs += 1
        if idx % 100 == 0 or idx == len(items):
            print(f"  ViT token cache: {idx}/{len(items)} (added={new_imgs}, elapsed={perf_counter()-t_start:.0f}s)", flush=True)

    # Save ViT tokens early before computing teacher logits
    torch.save(existing_tok, tok_path)

    # Collect pending QA pairs for batched teacher top-64 first-answer logit extraction
    pending_qa: list[tuple[str, str, str, str, str]] = []
    for it in items:
        iid = str(it["image_id"])
        for q in it["qa"]:
            qid = str(q["question_id"])
            if (iid, qid) not in done_pairs:
                pending_qa.append((iid, qid, q["group"], q["question"], q["answer"]))

    print(f"Computing teacher top-64 logits for {len(pending_qa)} pending QA pairs (cached={len(existing_teacher)})...", flush=True)
    embed_layer = model.get_input_embeddings()
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    t1 = perf_counter()
    bsz = 8
    try:
        for start in range(0, len(pending_qa), bsz):
            batch = pending_qa[start : start + bsz]
            # Group by N_tokens if ever heterogeneous (normally all 256)
            sub_groups: dict[int, list[tuple[str, str, str, str, str]]] = {}
            for rec in batch:
                n_tok = int(existing_tok[rec[0]]["tokens"].shape[0])
                sub_groups.setdefault(n_tok, []).append(rec)
            for n_tok, grp in sub_groups.items():
                prompts = [_prompt_for_k(rec[3], n_tok) for rec in grp]
                enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                input_ids = enc["input_ids"]
                attention_mask = enc["attention_mask"]
                pad_mask = input_ids == image_pad_id
                grid_thws = torch.tensor(
                    [[1, existing_tok[rec[0]]["grid_hw"][0] * 2, existing_tok[rec[0]]["grid_hw"][1] * 2] for rec in grp],
                    device=model.device,
                    dtype=torch.long,
                )
                pos_ids = _compute_mrope_pos_ids(rope_owner, input_ids, grid_thws, attention_mask, image_pad_id)
                with torch.no_grad():
                    inp_emb = embed_layer(input_ids).clone()
                    vis_cat = torch.cat([existing_tok[rec[0]]["tokens"].to(device=model.device, dtype=inp_emb.dtype) for rec in grp], dim=0)
                    inp_emb[pad_mask] = vis_cat
                    out = model(inputs_embeds=inp_emb, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False)
                    last_logits = out.logits[:, -1, :].float()  # left-padded -> last position is always next token
                    vals, idxs = torch.topk(last_logits, k=64, dim=-1)
                vals_cpu = vals.to("cpu", dtype=torch.float16)
                idxs_cpu = idxs.to("cpu", dtype=torch.int32)
                for j, rec in enumerate(grp):
                    existing_teacher.append({
                        "image_id": rec[0],
                        "question_id": rec[1],
                        "group": rec[2],
                        "question": rec[3],
                        "answer": rec[4],
                        "top64_vals": vals_cpu[j],
                        "top64_ids": idxs_cpu[j],
                    })
            if ((start + bsz) % 400 < bsz) or (start + bsz >= len(pending_qa)):
                print(f"  teacher logits: {min(start + bsz, len(pending_qa))}/{len(pending_qa)} ({perf_counter()-t1:.0f}s)", flush=True)
            if ((start + bsz) % 800 < bsz) and (start + bsz < len(pending_qa)):
                torch.save(existing_teacher, teacher_path)
    finally:
        tokenizer.padding_side = old_side

    torch.save(existing_teacher, teacher_path)
    sz_tok = tok_path.stat().st_size / (1024 * 1024)
    sz_tch = teacher_path.stat().st_size / (1024 * 1024)
    print(f"Saved cache: vit_tokens.pt={sz_tok:.1f} MB ({len(existing_tok)} imgs), teacher_top64.pt={sz_tch:.1f} MB ({len(existing_teacher)} pairs)", flush=True)


def _feature_align_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.float()
    t = target.float()
    mse = F.mse_loss(p, t)
    cos = 1.0 - F.cosine_similarity(p, t, dim=-1).mean()
    return mse + cos


def _sample_rate_kwargs(model: NeuralVisualMemoryModel, rng: random.Random) -> dict[str, Any]:
    if model.quantizer_type == "mlfq":
        b = rng.choice(list(model.quantizer.budgets))
        return {"budget_bytes": b}
    return {"s_active": rng.choice([1, 2, 4, 8, 16])}


@torch.no_grad()
def _calibrate_static_entropy(
    model: NeuralVisualMemoryModel,
    tok_cache: dict[str, dict[str, Any]],
    image_ids: list[str],
    device: torch.device,
) -> None:
    model.eval()
    sample_ids = image_ids[:256]
    if model.quantizer_type == "mlfq":
        bit_arrays: list[np.ndarray] = []
        for iid in sample_ids:
            rec = tok_cache[iid]
            t_in = rec["tokens"].unsqueeze(0).to(device=device, dtype=torch.float32)
            out = model(t_in, grid_hw=rec["grid_hw"], d_active=model.quantizer.d_max_bits, return_full_recon=False)
            bit_arrays.append((out["z_code"][0].cpu().numpy() > 0).astype(np.uint8))
        freqs = model.quantizer.calibrate_rans4(bit_arrays)
        p = freqs / float(freqs.sum())
        ent = float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))
        print(f"Calibrated MLFQ 4-bit nibble rANS table (H={ent:.3f}/4.000 bits)", flush=True)
    else:
        idx_arrays: list[np.ndarray] = []
        for iid in sample_ids:
            rec = tok_cache[iid]
            t_in = rec["tokens"].unsqueeze(0).to(device=device, dtype=torch.float32)
            out = model(t_in, grid_hw=rec["grid_hw"], s_active=model.rvq_stages, return_full_recon=False)
            idx_arrays.append(out["z_code"][0].cpu().numpy().astype(np.uint8))
        freqs = model.quantizer.calibrate_rans(idx_arrays)
        p = freqs / float(freqs.sum())
        ent = float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))
        print(f"Calibrated RVQ 256-sym rANS table (H={ent:.3f}/8.000 bits)", flush=True)


def _save_ckpt(model: NeuralVisualMemoryModel, path: Path, extra: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config_dict(), "state_dict": model.state_dict(), **extra}, path)


def train_model(args: argparse.Namespace) -> None:
    root = REPO_ROOT
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Zero-leakage verification even at train time
    eval_manifest = json.loads((root / "data/gqa/formal_n288_manifest.json").read_text(encoding="utf-8"))
    eval_n288_ids = {str(it["image_id"]) for it in eval_manifest["images"]}
    tok_cache: dict[str, dict[str, Any]] = torch.load(cache_dir / "vit_tokens.pt", map_location="cpu", weights_only=False)
    train_ids = sorted(tok_cache.keys())
    if args.max_train_images > 0:
        train_ids = train_ids[: args.max_train_images]
    assert_disjoint_image_ids(train_ids, eval_n288_ids, context="train_model vs N288")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    model = NeuralVisualMemoryModel(
        quantizer_type=args.quantizer,
        in_dim=2048,
        d_model=args.d_model,
        num_queries=args.num_queries,
        num_heads=8,
        enc_layers=2,
        dec_layers=2,
        rvq_groups=4,
        rvq_stages=16,
        rvq_codebook_size=256,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Training {args.run_name}: q={args.quantizer}, K={args.num_queries}, d={args.d_model}, params={n_params/1e6:.2f}M, train_imgs={len(train_ids)} ===", flush=True)

    # -------------------- Stage 1: Fast Feature Alignment --------------------
    ckpt_s1 = out_dir / f"{args.run_name}_stage1.pt"
    if args.resume_stage1 and Path(args.resume_stage1).is_file():
        s1_state = torch.load(args.resume_stage1, map_location=device, weights_only=False)
        model.load_state_dict(s1_state["state_dict"], strict=True)
        print(f"Loaded Stage 1 checkpoint from {args.resume_stage1} (skipping Stage 1)", flush=True)
    else:
        opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr_stage1, weight_decay=1e-2)
        s1_steps_per_ep = math.ceil(len(train_ids) / args.s1_batch_size)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, args.s1_epochs * s1_steps_per_ep))

        model.train()
        t0 = perf_counter()
        for ep in range(1, args.s1_epochs + 1):
            rng.shuffle(train_ids)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, len(train_ids), args.s1_batch_size):
                b_ids = train_ids[start : start + args.s1_batch_size]
                grp_map: dict[tuple[int, int], list[torch.Tensor]] = {}
                for iid in b_ids:
                    r = tok_cache[iid]
                    grp_map.setdefault(tuple(r["grid_hw"]), []).append(r["tokens"])
                opt1.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=device)
                for ghw, t_list in grp_map.items():
                    x = torch.stack(t_list, dim=0).to(device=device, dtype=torch.float32)
                    rk = _sample_rate_kwargs(model, rng)
                    out = model(x, grid_hw=ghw, return_full_recon=True, **rk)
                    l_full = _feature_align_loss(out["pred_full"], x) if out["pred_full"].shape[1] == x.shape[1] else _feature_align_loss(pool_tokens_2d(out["pred_full"], (16, 16), ghw), x)
                    tgt_prefix = pool_tokens_2d(x, ghw, model.query_grid_hw)
                    l_pref = _feature_align_loss(out["pred_prefix"], tgt_prefix)
                    weight = float(len(t_list)) / float(len(b_ids))
                    total_loss = total_loss + weight * (l_full + 0.5 * l_pref + out["q_loss"])
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt1.step()
                sched1.step()
                ep_loss += float(total_loss.item())
                n_batches += 1
            if ep == 1 or ep % 5 == 0 or ep == args.s1_epochs:
                print(f"  [Stage 1] ep={ep:2d}/{args.s1_epochs} | loss={ep_loss/max(1,n_batches):.4f} | elapsed={perf_counter()-t0:.1f}s", flush=True)

        _calibrate_static_entropy(model, tok_cache, train_ids, device)
        _save_ckpt(model, ckpt_s1, {"stage": 1, "run_name": args.run_name, "n_train_images": len(train_ids)})
        del opt1, sched1
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    if args.s2_epochs <= 0:
        final_ckpt = out_dir / f"{args.run_name}.pt"
        _save_ckpt(model, final_ckpt, {"stage": 1, "run_name": args.run_name, "n_train_images": len(train_ids)})
        print(f"Saved Stage-1-only checkpoint: {final_ckpt}", flush=True)
        return

    # -------------------- Stage 2: Frozen-VLM KL + Next-Token CE --------------------
    from visual_memory_benchmark.models.hf_adapters import _load_qwen25_vl

    teacher_all: list[dict[str, Any]] = torch.load(cache_dir / "teacher_top64.pt", map_location="cpu", weights_only=False)
    train_id_set = set(train_ids)
    qa_pairs = [r for r in teacher_all if str(r["image_id"]) in train_id_set]
    assert_disjoint_image_ids([r["image_id"] for r in qa_pairs], eval_n288_ids, context="stage2_qa vs N288")
    print(f"Starting Stage 2 distillation on {len(qa_pairs)} QA pairs ({args.s2_epochs} epochs, micro_bs={args.micro_batch}, grad_accum={args.grad_accum})...", flush=True)

    processor, vlm = _load_qwen25_vl("Qwen/Qwen2.5-VL-3B-Instruct")
    tokenizer = processor.tokenizer
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rope_owner = vlm if hasattr(vlm, "get_rope_index") else getattr(vlm, "model", None)
    embed_layer = vlm.get_input_embeddings()

    for p in vlm.parameters():
        p.requires_grad_(False)
    vlm.gradient_checkpointing_enable()
    vlm.train()

    opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr_stage2, weight_decay=1e-2)
    total_opt_steps = math.ceil((len(qa_pairs) * args.s2_epochs) / (args.micro_batch * args.grad_accum))
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, total_opt_steps))
    scaler = torch.amp.GradScaler("cuda", init_scale=16.0, growth_interval=10000)

    k_vis = args.num_queries
    qh, qw = model.query_grid_hw
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else im_end_id
    T_kl = args.kl_temp
    t_s2 = perf_counter()
    global_step = 0
    best_loss = float("inf")
    final_ckpt = out_dir / f"{args.run_name}.pt"

    try:
        for ep in range(1, args.s2_epochs + 1):
            rng.shuffle(qa_pairs)
            model.train()
            opt2.zero_grad(set_to_none=True)
            ep_stats = {"tot": 0.0, "kl": 0.0, "ce": 0.0, "rec": 0.0, "n": 0}
            accum_cnt = 0

            for start in range(0, len(qa_pairs), args.micro_batch):
                batch = qa_pairs[start : start + args.micro_batch]
                bsz = len(batch)
                # Build right-padded [prompt + answer + <|im_end|>] sequences
                prompt_id_lists = [
                    tokenizer(_prompt_for_k(r["question"], k_vis), add_special_tokens=False)["input_ids"]
                    for r in batch
                ]
                ans_id_lists = [
                    (tokenizer(r["answer"], add_special_tokens=False)["input_ids"][:6] + [im_end_id])
                    for r in batch
                ]
                full_seqs = [p + a for p, a in zip(prompt_id_lists, ans_id_lists)]
                max_len = max(len(s) for s in full_seqs)
                input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                for j, seq in enumerate(full_seqs):
                    input_ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_mask[j, : len(seq)] = 1

                pad_mask = input_ids == image_pad_id
                image_grid_thw = torch.tensor([[1, qh * 2, qw * 2]] * bsz, dtype=torch.long, device=device)
                pos_ids = _compute_mrope_pos_ids(rope_owner, input_ids, image_grid_thw, attn_mask, image_pad_id)

                # Compress batch visual tokens (handle identical grid_hw cleanly)
                rk = _sample_rate_kwargs(model, rng)
                x_list = [tok_cache[r["image_id"]]["tokens"] for r in batch]
                g_list = [tuple(tok_cache[r["image_id"]]["grid_hw"]) for r in batch]
                if len(set(g_list)) == 1:
                    x_batch = torch.stack(x_list, dim=0).to(device=device, dtype=torch.float32)
                    out_c = model(x_batch, grid_hw=g_list[0], return_full_recon=True, **rk)
                    pred_prefix = out_c["pred_prefix"]
                    l_rec = _feature_align_loss(out_c["pred_full"], x_batch) if out_c["pred_full"].shape[1] == x_batch.shape[1] else _feature_align_loss(pool_tokens_2d(out_c["pred_full"], (16, 16), g_list[0]), x_batch)
                    l_pref = _feature_align_loss(pred_prefix, pool_tokens_2d(x_batch, g_list[0], model.query_grid_hw))
                    q_loss = out_c["q_loss"]
                else:
                    prefs, recs, prefs_al, qls = [], [], [], []
                    for xb, ghb in zip(x_list, g_list):
                        xt = xb.unsqueeze(0).to(device=device, dtype=torch.float32)
                        oc = model(xt, grid_hw=ghb, return_full_recon=True, **rk)
                        prefs.append(oc["pred_prefix"][0])
                        pf = oc["pred_full"] if oc["pred_full"].shape[1] == xt.shape[1] else pool_tokens_2d(oc["pred_full"], (16, 16), ghb)
                        recs.append(_feature_align_loss(pf, xt))
                        prefs_al.append(_feature_align_loss(oc["pred_prefix"], pool_tokens_2d(xt, ghb, model.query_grid_hw)))
                        qls.append(oc["q_loss"])
                    pred_prefix = torch.stack(prefs, dim=0)
                    l_rec = torch.stack(recs).mean()
                    l_pref = torch.stack(prefs_al).mean()
                    q_loss = torch.stack(qls).mean()

                # Inject FP16 soft-prefix into frozen Qwen2.5-VL
                with torch.no_grad():
                    base_emb = embed_layer(input_ids).detach()
                inp_emb = base_emb.clone()
                inp_emb[pad_mask] = pred_prefix.to(inp_emb.dtype).reshape(bsz * k_vis, -1)

                vlm_out = vlm(inputs_embeds=inp_emb, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
                logits = vlm_out.logits  # (B, L, V)

                # Sparse Top-64 KL at first answer token + exact Answer CE over answer tokens
                kl_sum = torch.zeros((), device=device, dtype=torch.float32)
                ce_sum = torch.zeros((), device=device, dtype=torch.float32)
                for j, r in enumerate(batch):
                    p_len = len(prompt_id_lists[j])
                    a_ids = ans_id_lists[j]
                    # First answer token prediction sits at index p_len - 1
                    t_ids = r["top64_ids"].to(device=device, dtype=torch.long)
                    t_vals = r["top64_vals"].to(device=device, dtype=torch.float32)
                    s_first = logits[j, p_len - 1, t_ids].float()
                    p_t = F.softmax(t_vals / T_kl, dim=-1)
                    log_p_s = F.log_softmax(s_first / T_kl, dim=-1)
                    kl_sum = kl_sum + F.kl_div(log_p_s, p_t, reduction="sum") * (T_kl * T_kl)

                    a_tgt = torch.tensor(a_ids, dtype=torch.long, device=device)
                    s_ans = logits[j, p_len - 1 : p_len - 1 + len(a_ids), :].float()
                    ce_sum = ce_sum + F.cross_entropy(s_ans, a_tgt)

                l_kl = kl_sum / float(bsz)
                l_ce = ce_sum / float(bsz)
                loss = args.w_kl * l_kl + args.w_ce * l_ce + args.w_rec * l_rec + args.w_pref * l_pref + q_loss

                scaler.scale(loss / float(args.grad_accum)).backward()
                accum_cnt += 1

                ep_stats["tot"] += float(loss.item())
                ep_stats["kl"] += float(l_kl.item())
                ep_stats["ce"] += float(l_ce.item())
                ep_stats["rec"] += float(l_rec.item())
                ep_stats["n"] += 1

                if accum_cnt == args.grad_accum or (start + args.micro_batch >= len(qa_pairs)):
                    scaler.unscale_(opt2)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if global_step == 0:
                        gn = float(grad_norm.item())
                        print(f"  [Stage 2 step 0 check] grad_norm={gn:.4f}, loss={loss.item():.4f} (kl={l_kl.item():.4f}, ce={l_ce.item():.4f}), peak_vram_gb={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)
                        if not math.isfinite(gn) or gn <= 0.0:
                            raise RuntimeError(f"Step-0 gradient norm invalid: {gn}")
                    scaler.step(opt2)
                    scaler.update()
                    sched2.step()
                    opt2.zero_grad(set_to_none=True)
                    accum_cnt = 0
                    global_step += 1

                    if global_step % 50 == 0:
                        n_s = max(1, ep_stats["n"])
                        print(
                            f"  [Stage 2] ep={ep}/{args.s2_epochs} step={global_step}/{total_opt_steps} | "
                            f"tot={ep_stats['tot']/n_s:.3f} kl={ep_stats['kl']/n_s:.3f} ce={ep_stats['ce']/n_s:.3f} rec={ep_stats['rec']/n_s:.3f} | "
                            f"elapsed={perf_counter()-t_s2:.0f}s",
                            flush=True,
                        )

            n_s = max(1, ep_stats["n"])
            mean_tot = ep_stats["tot"] / n_s
            print(
                f"=== [Stage 2] ep={ep}/{args.s2_epochs} DONE | tot={mean_tot:.4f} kl={ep_stats['kl']/n_s:.4f} "
                f"ce={ep_stats['ce']/n_s:.4f} rec={ep_stats['rec']/n_s:.4f} | elapsed={perf_counter()-t_s2:.0f}s ===",
                flush=True,
            )
            if mean_tot < best_loss:
                best_loss = mean_tot
                _calibrate_static_entropy(model, tok_cache, train_ids, device)
                _save_ckpt(model, final_ckpt, {"stage": 2, "epoch": ep, "best_loss": best_loss, "run_name": args.run_name, "n_train_images": len(train_ids)})
                # Restore train mode after calibration
                model.train()
    finally:
        tokenizer.padding_side = old_side
        vlm.gradient_checkpointing_disable()
        vlm.eval()

    print(f"Finished training {args.run_name} -> {final_ckpt} (best_loss={best_loss:.4f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-train", action="store_true")
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--train-manifest", default="data/gqa/train_disjoint_manifest.json")
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--cache-dir", default="results/zero_decode_cache/teacher_cache")
    parser.add_argument("--max-cache-images", type=int, default=0)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--run-name", default="mlfq_k32_distill")
    parser.add_argument("--output-dir", default="results/zero_decode_cache/checkpoints")
    parser.add_argument("--quantizer", choices=("mlfq", "rvq_rans"), default="mlfq")
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--max-train-images", type=int, default=0)
    parser.add_argument("--s1-epochs", type=int, default=15)
    parser.add_argument("--s1-batch-size", type=int, default=32)
    parser.add_argument("--lr-stage1", type=float, default=5e-4)
    parser.add_argument("--s2-epochs", type=int, default=2)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-stage2", type=float, default=3e-4)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--w-kl", type=float, default=1.0)
    parser.add_argument("--w-ce", type=float, default=1.0)
    parser.add_argument("--w-rec", type=float, default=0.25)
    parser.add_argument("--w-pref", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume-stage1", default="")
    args = parser.parse_args()

    if args.stage_train:
        stage_train_and_eval(REPO_ROOT, args.n_train, REPO_ROOT / args.train_manifest)
    if args.build_cache:
        build_cache(REPO_ROOT, REPO_ROOT / args.train_manifest, Path(args.cache_dir), max_images=args.max_cache_images)
    if args.train:
        train_model(args)


if __name__ == "__main__":
    main()
