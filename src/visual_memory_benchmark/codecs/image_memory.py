from __future__ import annotations

from io import BytesIO
import math

import numpy as np
from PIL import Image

from visual_memory_benchmark.codecs.base import BaseCodec
from visual_memory_benchmark.types import EncodedArtifact, SceneSample


# Frozen before the pilot rerun. Fidelity is ordered lexicographically by this
# grid: larger decoded resolution first, then larger codec quality. No QA,
# metric, or per-image content signal participates in selection.
RATE_CONTROLLED_RESOLUTIONS = (256, 224, 192, 160, 128, 96, 64, 48, 32, 24, 16)
RATE_CONTROLLED_QUALITIES = (100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 1)

FINE_RESOLUTIONS = (512, 448, 384, 320, 256, 224, 192, 160, 128, 96, 80, 64, 48, 32, 24, 16)
FINE_QUALITIES = tuple(range(100, 0, -5)) + (1,)


def _psnr_rgb(ref: np.ndarray, test: np.ndarray) -> float:
    diff = ref.astype(np.float32) - test.astype(np.float32)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


class OriginalRawCodec(BaseCodec):
    def encode(self, sample: SceneSample, budget_bytes: int) -> EncodedArtifact:
        image = sample.image.convert("RGB")
        return EncodedArtifact(self.method_name, image.tobytes(), {"size": image.size, "mode": "RGB"})

    def decode(self, artifact: EncodedArtifact) -> Image.Image:
        return Image.frombytes(artifact.aux["mode"], artifact.aux["size"], artifact.payload)


class PillowImageCodec(BaseCodec):
    def __init__(
        self,
        method_name: str,
        image_size: int,
        fmt: str,
        resolutions: tuple[int, ...] = RATE_CONTROLLED_RESOLUTIONS,
        qualities: tuple[int, ...] = RATE_CONTROLLED_QUALITIES,
        selection_mode: str = "lexicographic",
    ) -> None:
        super().__init__(method_name, image_size)
        self.fmt = fmt
        self.resolutions = tuple(size for size in resolutions if 0 < size <= image_size)
        self.qualities = tuple(qualities)
        if selection_mode not in ("lexicographic", "psnr"):
            raise ValueError(f"Unsupported selection_mode: {selection_mode!r}")
        self.selection_mode = selection_mode
        if not self.resolutions or not self.qualities:
            raise ValueError("codec grid must contain at least one resolution and quality")
        self._candidate_cache: dict[str, list[tuple[int, int, bytes, float]]] = {}

    def encode(self, sample: SceneSample, budget_bytes: int) -> EncodedArtifact:
        if budget_bytes <= 0:
            raise ValueError("budget must be positive")
        candidates = self._candidate_cache.get(sample.sample_id)
        if candidates is None:
            candidates = self._encode_grid(sample.image)
            self._candidate_cache[sample.sample_id] = candidates
        if self.selection_mode == "psnr":
            feasible = [c for c in candidates if len(c[2]) <= budget_bytes]
            if feasible:
                resolution, quality, payload, enc_psnr = max(feasible, key=lambda c: (c[3], -len(c[2])))
                with Image.open(BytesIO(payload)) as decoded:
                    decoded.convert("RGB").load()
                return EncodedArtifact(
                    self.method_name,
                    payload,
                    {
                        "format": self.fmt,
                        "quality": quality,
                        "encoded_resolution": resolution,
                        "encoder_psnr": enc_psnr,
                        "selection_mode": "psnr",
                        "rate_controlled": len(self.resolutions) > 1,
                    },
                )
        else:
            for resolution, quality, payload, _enc_psnr in candidates:
                if len(payload) <= budget_bytes:
                    with Image.open(BytesIO(payload)) as decoded:
                        decoded.convert("RGB").load()
                    return EncodedArtifact(
                        self.method_name,
                        payload,
                        {
                            "format": self.fmt,
                            "quality": quality,
                            "encoded_resolution": resolution,
                            "selection_mode": "lexicographic",
                            "rate_controlled": len(self.resolutions) > 1,
                        },
                    )
        raise ValueError(f"No {self.fmt} grid encoding fits {budget_bytes} B")

    def _encode_grid(self, source: Image.Image) -> list[tuple[int, int, bytes, float]]:
        image = source.convert("RGB")
        if image.size != (self.image_size, self.image_size):
            ref_img = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        else:
            ref_img = image
        ref_arr = np.asarray(ref_img) if self.selection_mode == "psnr" else None
        candidates: list[tuple[int, int, bytes, float]] = []
        for resolution in self.resolutions:
            resized = ref_img.resize((resolution, resolution), Image.Resampling.LANCZOS)
            for quality in self.qualities:
                buf = BytesIO()
                kwargs = {"format": self.fmt, "quality": quality}
                if self.fmt == "WEBP":
                    kwargs["method"] = 6
                resized.save(buf, **kwargs)
                payload = buf.getvalue()
                enc_psnr = 0.0
                if ref_arr is not None:
                    with Image.open(BytesIO(payload)) as dec:
                        dec_rgb = dec.convert("RGB")
                        if dec_rgb.size != (self.image_size, self.image_size):
                            dec_rgb = dec_rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
                        enc_psnr = _psnr_rgb(ref_arr, np.asarray(dec_rgb))
                candidates.append((resolution, quality, payload, enc_psnr))
        return candidates

    def decode(self, artifact: EncodedArtifact) -> Image.Image:
        with Image.open(BytesIO(artifact.payload)) as image:
            return image.convert("RGB").copy()
