from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any
import math
import zlib

import numpy as np
from PIL import Image


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pil_to_uint8(image: Image.Image, size: int | None = None) -> Image.Image:
    if size is not None and image.size != (size, size):
        return image.resize((size, size), Image.Resampling.LANCZOS)
    return image.convert("RGB")


@lru_cache(maxsize=1)
def _load_blip(model_name: str):
    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model.to(_device())
    model.eval()
    return processor, model


class BlipCaptioner:
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base") -> None:
        self.model_name = model_name

    def caption(self, image: Image.Image, prompt: str | None = None, max_new_tokens: int = 80) -> str:
        import torch

        processor, model = _load_blip(self.model_name)
        image = _pil_to_uint8(image)
        text = prompt if prompt else ""
        inputs = processor(images=image, text=text, return_tensors="pt")
        inputs = {k: v.to(_device()) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
        return processor.decode(generated[0], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def _load_qwen25_vl(model_name: str):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = torch.float16 if _device() != "cpu" else torch.float32
    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=256 * 28 * 28,
        max_pixels=768 * 28 * 28,
    )
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            device_map={"": _device()},
        )
    except Exception:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        model.to(_device())
    model.eval()
    return processor, model


class Qwen25VlFactExtractor:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct") -> None:
        self.model_name = model_name

    def analyze_image(self, image_path: str, prompt: str, max_new_tokens: int = 192) -> str:
        import torch

        processor, model = _load_qwen25_vl(self.model_name)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        self.last_inference_info = {
            "model_name": self.model_name,
            "cuda_available": torch.cuda.is_available(),
            "model_device": str(model.device),
            "input_device": str(inputs.input_ids.device),
            "generated_ids_device": str(generated_ids.device),
            "gpu_name": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else None,
        }
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0].strip()


class Qwen25VlMemoryQa:
    """Frozen evaluator: answers from a stored text payload, decoded image, or both."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct") -> None:
        self.model_name = model_name
        self.last_timing_ms: dict[str, float] = {}

    def extract_visual_tokens(self, image: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
        """Run only the processor + Qwen2.5-VL visual tower and return post-merger (N, D) tokens."""
        from time import perf_counter
        import torch

        processor, model = _load_qwen25_vl(self.model_name)
        image_rgb = _pil_to_uint8(image)
        t0 = perf_counter()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_rgb},
                    {"type": "text", "text": ""},
                ],
            }
        ]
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
            if hasattr(model, "get_image_features"):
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
            else:
                visual = getattr(model, "visual", None) or model.model.visual
                embeds = visual(pixel_values.type(visual.dtype), grid_thw=image_grid_thw)
        if embeds.device.type == "cuda":
            torch.cuda.synchronize(embeds.device)
        vit_ms = (perf_counter() - t0) * 1000.0
        tokens = embeds.detach().to("cpu", dtype=torch.float32).numpy()
        if tokens.ndim == 3 and tokens.shape[0] == 1:
            tokens = tokens[0]
        grid = image_grid_thw.detach().to("cpu").tolist()
        info = {
            "vit_ms": float(vit_ms),
            "num_visual_tokens": int(tokens.shape[0]),
            "hidden_dim": int(tokens.shape[1]),
            "grid_thw": grid,
        }
        self.last_timing_ms = {"vit_ms": float(vit_ms)}
        return np.ascontiguousarray(tokens, dtype=np.float32), info

    def answer_from_visual_embeds(
        self,
        question: str,
        visual_embeds: np.ndarray,
        *,
        grid_hw: tuple[int, int] | None = None,
        max_new_tokens: int = 8,
    ) -> tuple[str, dict[str, Any]]:
        """Answer a question directly from compressed post-merger visual tokens (zero ViT/RGB decode)."""
        from time import perf_counter
        import torch

        processor, model = _load_qwen25_vl(self.model_name)
        arr = np.asarray(visual_embeds, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValueError(f"Expected 2D visual_embeds (K, D), got {arr.shape}")
        k = int(arr.shape[0])

        instruction = (
            "Answer the question using only the supplied memory. Reply with only the short answer, "
            "without explanation. For a count reply with one integer; for yes/no reply yes or no; "
            "for a left/right question reply left or right. If unsupported, reply unknown.\n"
            f"Question: {question}"
        )
        # Build exact chat prompt containing exactly K <|image_pad|> placeholders.
        placeholders = "<|vision_start|>" + ("<|image_pad|>" * k) + "<|vision_end|>"
        prompt_text = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{placeholders}{instruction}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        tokenizer = processor.tokenizer
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(model.device)
        attention_mask = encoded["attention_mask"].to(model.device)

        image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        pad_mask = input_ids == image_pad_id
        n_pads = int(pad_mask.sum().item())
        if n_pads != k:
            raise RuntimeError(f"Placeholder count mismatch: expected {k} <|image_pad|> tokens, got {n_pads}")

        gen_kwargs: dict[str, Any] = {}
        rope_used = False
        rope_owner = model if hasattr(model, "get_rope_index") else getattr(model, "model", None)
        if grid_hw is not None and int(grid_hw[0]) * int(grid_hw[1]) == k and rope_owner is not None and hasattr(rope_owner, "get_rope_index"):
            try:
                import inspect
                image_grid_thw = torch.tensor(
                    [[1, int(grid_hw[0]) * 2, int(grid_hw[1]) * 2]],
                    device=model.device,
                    dtype=torch.long,
                )
                rope_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "image_grid_thw": image_grid_thw,
                    "attention_mask": attention_mask,
                }
                if "mm_token_type_ids" in inspect.signature(rope_owner.get_rope_index).parameters:
                    rope_kwargs["mm_token_type_ids"] = pad_mask.to(dtype=torch.int32)
                rope_out = rope_owner.get_rope_index(**rope_kwargs)
                if isinstance(rope_out, tuple) and rope_out[0] is not None:
                    gen_kwargs["position_ids"] = rope_out[0]
                    rope_used = True
            except Exception:
                rope_used = False

        t0 = perf_counter()
        embed_layer = model.get_input_embeddings()
        with torch.no_grad():
            inputs_embeds = embed_layer(input_ids).clone()
            vis_tensor = torch.from_numpy(arr).to(device=model.device, dtype=inputs_embeds.dtype)
            inputs_embeds[pad_mask] = vis_tensor
            try:
                generated = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    **gen_kwargs,
                )
            except Exception:
                if not rope_used:
                    raise
                rope_used = False
                generated = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
        if inputs_embeds.device.type == "cuda":
            torch.cuda.synchronize(inputs_embeds.device)
        gen_ms = (perf_counter() - t0) * 1000.0
        # HF generate with inputs_embeds returns only newly generated token IDs (or full in older versions).
        if generated.shape[1] > input_ids.shape[1] and torch.equal(generated[:, : input_ids.shape[1]], input_ids):
            trimmed = generated[:, input_ids.shape[1] :]
        else:
            trimmed = generated
        text = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        timing = {
            "prefill_and_gen_ms": float(gen_ms),
            "num_visual_tokens": k,
            "mrope_used": rope_used,
        }
        self.last_timing_ms = dict(timing)
        return text, timing

    def answer_batch_from_visual_embeds(
        self,
        questions: list[str],
        visual_embeds: np.ndarray,
        *,
        grid_hw: tuple[int, int] | None = None,
        max_new_tokens: int = 8,
    ) -> tuple[list[str], dict[str, Any]]:
        """Batched greedy direct-injection QA for multiple questions sharing one compressed prefix."""
        from time import perf_counter
        import torch

        if not questions:
            return [], {"prefill_and_gen_ms": 0.0, "num_visual_tokens": 0, "mrope_used": False}
        if len(questions) == 1:
            ans, timing = self.answer_from_visual_embeds(
                questions[0], visual_embeds, grid_hw=grid_hw, max_new_tokens=max_new_tokens
            )
            return [ans], timing

        processor, model = _load_qwen25_vl(self.model_name)
        arr = np.asarray(visual_embeds, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValueError(f"Expected 2D visual_embeds (K, D), got {arr.shape}")
        k = int(arr.shape[0])
        bsz = len(questions)

        placeholders = "<|vision_start|>" + ("<|image_pad|>" * k) + "<|vision_end|>"
        prompts: list[str] = []
        for question in questions:
            instruction = (
                "Answer the question using only the supplied memory. Reply with only the short answer, "
                "without explanation. For a count reply with one integer; for yes/no reply yes or no; "
                "for a left/right question reply left or right. If unsupported, reply unknown.\n"
                f"Question: {question}"
            )
            prompts.append(
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{placeholders}{instruction}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        tokenizer = processor.tokenizer
        old_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            input_ids = encoded["input_ids"].to(model.device)
            attention_mask = encoded["attention_mask"].to(model.device)

            image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            pad_mask = input_ids == image_pad_id
            per_row = pad_mask.sum(dim=1)
            if not bool((per_row == k).all().item()):
                raise RuntimeError(f"Placeholder count mismatch in batch: expected {k}, got {per_row.tolist()}")

            gen_kwargs: dict[str, Any] = {}
            rope_used = False
            rope_owner = model if hasattr(model, "get_rope_index") else getattr(model, "model", None)
            if grid_hw is not None and int(grid_hw[0]) * int(grid_hw[1]) == k and rope_owner is not None and hasattr(rope_owner, "get_rope_index"):
                try:
                    import inspect
                    image_grid_thw = torch.tensor(
                        [[1, int(grid_hw[0]) * 2, int(grid_hw[1]) * 2]] * bsz,
                        device=model.device,
                        dtype=torch.long,
                    )
                    rope_kwargs: dict[str, Any] = {
                        "input_ids": input_ids,
                        "image_grid_thw": image_grid_thw,
                        "attention_mask": attention_mask,
                    }
                    if "mm_token_type_ids" in inspect.signature(rope_owner.get_rope_index).parameters:
                        rope_kwargs["mm_token_type_ids"] = pad_mask.to(dtype=torch.int32)
                    rope_out = rope_owner.get_rope_index(**rope_kwargs)
                    if isinstance(rope_out, tuple) and rope_out[0] is not None:
                        gen_kwargs["position_ids"] = rope_out[0]
                        rope_used = True
                except Exception:
                    rope_used = False

            t0 = perf_counter()
            embed_layer = model.get_input_embeddings()
            with torch.no_grad():
                inputs_embeds = embed_layer(input_ids).clone()
                vis_tensor = torch.from_numpy(arr).to(device=model.device, dtype=inputs_embeds.dtype)
                vis_batch = vis_tensor.unsqueeze(0).expand(bsz, -1, -1).reshape(bsz * k, -1)
                inputs_embeds[pad_mask] = vis_batch
                try:
                    generated = model.generate(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        **gen_kwargs,
                    )
                except Exception:
                    if not rope_used:
                        raise
                    rope_used = False
                    generated = model.generate(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
            if inputs_embeds.device.type == "cuda":
                torch.cuda.synchronize(inputs_embeds.device)
            gen_ms = (perf_counter() - t0) * 1000.0
            in_len = input_ids.shape[1]
            if generated.shape[1] > in_len and torch.equal(generated[:, :in_len], input_ids):
                trimmed = generated[:, in_len:]
            else:
                trimmed = generated
            decoded = processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            timing = {
                "prefill_and_gen_ms": float(gen_ms),
                "num_visual_tokens": k,
                "mrope_used": rope_used,
            }
            self.last_timing_ms = dict(timing)
            return [s.strip() for s in decoded], timing
        finally:
            tokenizer.padding_side = old_side

    def answer(self, question: str, *, text: str | None = None, image: Image.Image | None = None) -> str:
        from time import perf_counter
        import torch

        if text is None and image is None:
            raise ValueError("QA needs stored text and/or a decoded image")
        processor, model = _load_qwen25_vl(self.model_name)
        instruction = (
            "Answer the question using only the supplied memory. Reply with only the short answer, "
            "without explanation. For a count reply with one integer; for yes/no reply yes or no; "
            "for a left/right question reply left or right. If unsupported, reply unknown.\n"
            f"Question: {question}"
        )
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        if text is not None:
            content.append({"type": "text", "text": f"Stored memory:\n{text}\n\n{instruction}"})
        else:
            content.append({"type": "text", "text": instruction})
        t0 = perf_counter()
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        if inputs.input_ids.device.type == "cuda":
            torch.cuda.synchronize(inputs.input_ids.device)
        self.last_timing_ms = {"end_to_end_ms": float((perf_counter() - t0) * 1000.0)}
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def answer_batch(self, questions: list[str], *, image: Image.Image) -> list[str]:
        """Batched greedy QA for multiple questions sharing the same image."""
        from time import perf_counter
        import torch

        if not questions:
            return []
        if len(questions) == 1:
            return [self.answer(questions[0], image=image)]

        processor, model = _load_qwen25_vl(self.model_name)
        img_rgb = _pil_to_uint8(image)
        texts: list[str] = []
        for question in questions:
            instruction = (
                "Answer the question using only the supplied memory. Reply with only the short answer, "
                "without explanation. For a count reply with one integer; for yes/no reply yes or no; "
                "for a left/right question reply left or right. If unsupported, reply unknown.\n"
                f"Question: {question}"
            )
            content = [{"type": "image", "image": img_rgb}, {"type": "text", "text": instruction}]
            texts.append(
                processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
            )

        tokenizer = processor.tokenizer
        old_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            t0 = perf_counter()
            inputs = processor(
                text=texts,
                images=[img_rgb] * len(questions),
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            if inputs.input_ids.device.type == "cuda":
                torch.cuda.synchronize(inputs.input_ids.device)
            self.last_timing_ms = {"end_to_end_ms": float((perf_counter() - t0) * 1000.0)}
            in_len = inputs.input_ids.shape[1]
            trimmed = generated[:, in_len:]
            decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            return [s.strip() for s in decoded]
        finally:
            tokenizer.padding_side = old_side


@lru_cache(maxsize=1)
def _load_smolvlm(model_name: str):
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as _AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as _AutoVLM

    dev = _device()
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if dev != "cpu" else torch.float32)
    processor = AutoProcessor.from_pretrained(model_name)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
        processor.image_processor.do_image_splitting = False
    model = _AutoVLM.from_pretrained(
        model_name,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(dev)
    model.eval()
    return processor, model


class SmolVlmMemoryQa:
    """Cross-family frozen evaluator (SigLIP + SmolLM2; independent of Qwen2.5-VL)."""

    def __init__(self, model_name: str = "HuggingFaceTB/SmolVLM-Instruct") -> None:
        self.model_name = model_name
        self.last_timing_ms: dict[str, float] = {}

    def answer(self, question: str, *, text: str | None = None, image: Image.Image | None = None) -> str:
        from time import perf_counter
        import torch

        if text is None and image is None:
            raise ValueError("QA needs stored text and/or a decoded image")
        processor, model = _load_smolvlm(self.model_name)
        instruction = (
            "Answer the question using only the supplied memory. Reply with only the short answer, "
            "without explanation. For a count reply with one integer; for yes/no reply yes or no; "
            "for a left/right question reply left or right. If unsupported, reply unknown.\n"
            f"Question: {question}"
        )
        content = []
        images_arg = None
        if image is not None:
            content.append({"type": "image"})
            images_arg = [_pil_to_uint8(image)]
        if text is not None:
            content.append({"type": "text", "text": f"Stored memory:\n{text}\n\n{instruction}"})
        else:
            content.append({"type": "text", "text": instruction})

        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
        )
        t0 = perf_counter()
        if images_arg is not None:
            inputs = processor(text=prompt, images=images_arg, return_tensors="pt")
        else:
            inputs = processor(text=prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        if inputs["input_ids"].device.type == "cuda":
            torch.cuda.synchronize(inputs["input_ids"].device)
        self.last_timing_ms = {"end_to_end_ms": float((perf_counter() - t0) * 1000.0)}
        in_len = inputs["input_ids"].shape[1]
        trimmed = generated[:, in_len:]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def answer_batch(self, questions: list[str], *, image: Image.Image) -> list[str]:
        """Batched greedy QA for multiple questions sharing the same image."""
        from time import perf_counter
        import torch

        if not questions:
            return []
        if len(questions) == 1:
            return [self.answer(questions[0], image=image)]

        processor, model = _load_smolvlm(self.model_name)
        img_rgb = _pil_to_uint8(image)
        prompts: list[str] = []
        for question in questions:
            instruction = (
                "Answer the question using only the supplied memory. Reply with only the short answer, "
                "without explanation. For a count reply with one integer; for yes/no reply yes or no; "
                "for a left/right question reply left or right. If unsupported, reply unknown.\n"
                f"Question: {question}"
            )
            content = [{"type": "image"}, {"type": "text", "text": instruction}]
            prompts.append(
                processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    add_generation_prompt=True,
                )
            )

        tokenizer = processor.tokenizer
        old_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            t0 = perf_counter()
            inputs = processor(
                text=prompts,
                images=[[img_rgb] for _ in questions],
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            if inputs["input_ids"].device.type == "cuda":
                torch.cuda.synchronize(inputs["input_ids"].device)
            self.last_timing_ms = {"end_to_end_ms": float((perf_counter() - t0) * 1000.0)}
            in_len = inputs["input_ids"].shape[1]
            trimmed = generated[:, in_len:]
            decoded = processor.batch_decode(trimmed, skip_special_tokens=True)
            return [s.strip() for s in decoded]
        finally:
            tokenizer.padding_side = old_side


@lru_cache(maxsize=1)
def _load_sd_turbo(model_name: str):
    import torch
    from diffusers import AutoPipelineForText2Image

    dtype = torch.float16 if _device() != "cpu" else torch.float32
    pipe = AutoPipelineForText2Image.from_pretrained(model_name, torch_dtype=dtype)
    pipe.to(_device())
    pipe.set_progress_bar_config(disable=True)
    return pipe


class SdTurboGenerator:
    def __init__(self, model_name: str = "stabilityai/sd-turbo", num_inference_steps: int = 2, guidance_scale: float = 0.0) -> None:
        self.model_name = model_name
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale

    def generate(self, prompt: str, image_size: int, seed: int = 0) -> Image.Image:
        import torch

        pipe = _load_sd_turbo(self.model_name)
        generator = torch.Generator(device=_device()).manual_seed(seed)
        result = pipe(
            prompt=prompt,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            height=image_size,
            width=image_size,
            generator=generator,
        )
        return result.images[0].convert("RGB")


@lru_cache(maxsize=1)
def _load_vae(model_name: str):
    import torch
    from diffusers import AutoencoderKL

    dtype = torch.float16 if _device() != "cpu" else torch.float32
    vae = AutoencoderKL.from_pretrained(model_name, torch_dtype=dtype)
    vae.to(_device())
    vae.eval()
    return vae


def _image_to_tensor(image: Image.Image, image_size: int, dtype=None):
    import torch

    image = _pil_to_uint8(image, size=image_size)
    arr = np.asarray(image).astype(np.float32) / 255.0
    arr = arr * 2.0 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    target_dtype = dtype if dtype is not None else torch.float32
    return tensor.to(device=_device(), dtype=target_dtype)


def _tensor_to_image(tensor) -> Image.Image:
    import torch

    tensor = tensor.detach().to("cpu")
    if tensor.ndim == 4:
        tensor = tensor[0]
    tensor = tensor.clamp(-1.0, 1.0)
    arr = ((tensor.permute(1, 2, 0).numpy() + 1.0) * 127.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


class SdvVaeAdapter:
    def __init__(self, model_name: str = "stabilityai/sd-vae-ft-mse") -> None:
        self.model_name = model_name

    def encode(self, image: Image.Image, image_size: int):
        import torch

        vae = _load_vae(self.model_name)
        vae_dtype = next(vae.parameters()).dtype
        tensor = _image_to_tensor(image, image_size=image_size, dtype=vae_dtype)
        with torch.no_grad():
            latent_dist = vae.encode(tensor).latent_dist
            latent = latent_dist.mean * float(vae.config.scaling_factor)
        return latent

    def decode(self, latent):
        import torch
        import torch.nn.functional as F

        vae = _load_vae(self.model_name)
        vae_dtype = next(vae.parameters()).dtype
        latent = latent.to(device=_device(), dtype=vae_dtype)
        with torch.no_grad():
            decoded = vae.decode(latent / float(vae.config.scaling_factor)).sample
        return _tensor_to_image(decoded)


@dataclass
class QuantizedLatent:
    quantized: np.ndarray
    mins: np.ndarray
    maxs: np.ndarray
    shape: tuple[int, int, int]


def quantize_latent(latent_tensor, target_hw: tuple[int, int]) -> QuantizedLatent:
    import torch
    import torch.nn.functional as F

    resized = F.interpolate(latent_tensor, size=target_hw, mode="bilinear", align_corners=False)
    arr = resized.detach().to("cpu").numpy()[0].astype(np.float32)
    mins = arr.reshape(arr.shape[0], -1).min(axis=1)
    maxs = arr.reshape(arr.shape[0], -1).max(axis=1)
    scales = np.maximum(maxs - mins, 1e-6)
    normalized = (arr - mins[:, None, None]) / scales[:, None, None]
    quantized = np.clip(np.round(normalized * 255.0), 0, 255).astype(np.uint8)
    return QuantizedLatent(quantized=quantized, mins=mins.astype(np.float16), maxs=maxs.astype(np.float16), shape=quantized.shape)


def serialize_quantized_latent(q: QuantizedLatent) -> bytes:
    import struct

    channels, height, width = q.shape
    header = struct.pack(">BBB", channels, height, width)
    stats = q.mins.tobytes() + q.maxs.tobytes()
    body = q.quantized.tobytes()
    return zlib.compress(header + stats + body, level=9)


def deserialize_quantized_latent(payload: bytes):
    import struct
    import torch

    raw = zlib.decompress(payload)
    channels, height, width = struct.unpack(">BBB", raw[:3])
    stat_bytes = channels * 2
    mins = np.frombuffer(raw[3 : 3 + stat_bytes], dtype=np.float16).astype(np.float32)
    maxs = np.frombuffer(raw[3 + stat_bytes : 3 + 2 * stat_bytes], dtype=np.float16).astype(np.float32)
    body = raw[3 + 2 * stat_bytes :]
    quantized = np.frombuffer(body, dtype=np.uint8).reshape(channels, height, width).astype(np.float32)
    scales = np.maximum(maxs - mins, 1e-6)
    arr = mins[:, None, None] + (quantized / 255.0) * scales[:, None, None]
    tensor = torch.from_numpy(arr).unsqueeze(0).to(_device())
    return tensor


@lru_cache(maxsize=4)
def _load_semantic_model(model_name: str):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(_device())
    model.eval()
    return processor, model


class SemanticImageSimilarity:
    def __init__(self, model_name: str = "google/siglip-base-patch16-224") -> None:
        self.model_name = model_name

    def image_similarity(self, image_a: Image.Image, image_b: Image.Image) -> float:
        import torch

        processor, model = _load_semantic_model(self.model_name)
        inputs = processor(images=[_pil_to_uint8(image_a), _pil_to_uint8(image_b)], return_tensors="pt")
        inputs = {k: v.to(_device()) for k, v in inputs.items()}
        with torch.no_grad():
            features = _extract_semantic_image_features(model, inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        return float((features[0] * features[1]).sum().detach().cpu().item())


def _extract_semantic_image_features(model, inputs):
    import torch

    if hasattr(model, "get_image_features"):
        features = model.get_image_features(**inputs)
        if isinstance(features, torch.Tensor):
            return features
        if hasattr(features, "image_embeds") and isinstance(features.image_embeds, torch.Tensor):
            return features.image_embeds
        if hasattr(features, "pooler_output") and isinstance(features.pooler_output, torch.Tensor):
            return features.pooler_output
        if hasattr(features, "last_hidden_state") and isinstance(features.last_hidden_state, torch.Tensor):
            return features.last_hidden_state[:, 0]
        raise TypeError(f"Unsupported get_image_features() return type: {type(features)!r}")

    outputs = model(**inputs)
    if hasattr(outputs, "image_embeds") and isinstance(outputs.image_embeds, torch.Tensor):
        return outputs.image_embeds
    if hasattr(outputs, "last_hidden_state") and isinstance(outputs.last_hidden_state, torch.Tensor):
        return outputs.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported semantic model output type: {type(outputs)!r}")


@lru_cache(maxsize=1)
def _load_dino(model_name: str):
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(_device())
    model.eval()
    return processor, model


class DinoSimilarity:
    def __init__(self, model_name: str = "facebook/dinov2-base") -> None:
        self.model_name = model_name

    def image_similarity(self, image_a: Image.Image, image_b: Image.Image) -> float:
        import torch

        processor, model = _load_dino(self.model_name)
        inputs = processor(images=[_pil_to_uint8(image_a), _pil_to_uint8(image_b)], return_tensors="pt")
        inputs = {k: v.to(_device()) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            feats = outputs.last_hidden_state[:, 0]
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return float((feats[0] * feats[1]).sum().detach().cpu().item())


@lru_cache(maxsize=1)
def _load_detr(model_name: str):
    from transformers import DetrForObjectDetection, DetrImageProcessor

    processor = DetrImageProcessor.from_pretrained(model_name)
    model = DetrForObjectDetection.from_pretrained(model_name)
    model.to(_device())
    model.eval()
    return processor, model


class DetrObjectDetector:
    def __init__(self, model_name: str = "facebook/detr-resnet-50", threshold: float = 0.7) -> None:
        self.model_name = model_name
        self.threshold = threshold

    def detect(self, image: Image.Image) -> list[dict[str, Any]]:
        import torch

        processor, model = _load_detr(self.model_name)
        image = _pil_to_uint8(image)
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(_device()) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        results = processor.post_process_object_detection(
            outputs,
            threshold=self.threshold,
            target_sizes=[(image.height, image.width)],
        )[0]
        labels = model.config.id2label
        detections: list[dict[str, Any]] = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            detections.append(
                {
                    "label": labels[int(label)],
                    "score": float(score.detach().cpu().item()),
                    "bbox": [float(x) for x in box.detach().cpu().tolist()],
                }
            )
        return detections
