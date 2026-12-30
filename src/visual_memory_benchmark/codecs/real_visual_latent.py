from __future__ import annotations

from visual_memory_benchmark.codecs.base import BaseCodec
from visual_memory_benchmark.codecs.latent_compression import compress_latent, decompress_latent
from visual_memory_benchmark.models.hf_adapters import (
    SdvVaeAdapter,
    deserialize_quantized_latent,
    quantize_latent,
    serialize_quantized_latent,
)
from visual_memory_benchmark.types import EncodedArtifact, SceneSample


class RealVisualLatentCodec(BaseCodec):
    def __init__(
        self,
        method_name: str,
        image_size: int,
        vae_model_name: str = "stabilityai/sd-vae-ft-mse",
        min_spatial_size: int = 4,
        compression_mode: str = "legacy_bilinear_uint8",
        **compression_kwargs,
    ) -> None:
        super().__init__(method_name=method_name, image_size=image_size)
        self.vae = SdvVaeAdapter(model_name=vae_model_name)
        self.min_spatial_size = min_spatial_size
        self.compression_mode = compression_mode
        self.compression_kwargs = compression_kwargs
        self._latent_cache = {}

    def encode(self, sample: SceneSample, budget_bytes: int) -> EncodedArtifact:
        latent = self._latent_cache.get(sample.sample_id)
        if latent is None:
            latent = self.vae.encode(sample.image, image_size=self.image_size)
            self._latent_cache[sample.sample_id] = latent

        if self.compression_mode != "legacy_bilinear_uint8":
            payload, meta = compress_latent(
                latent,
                budget_bytes=budget_bytes,
                mode=self.compression_mode,
                min_spatial_size=self.min_spatial_size,
                **self.compression_kwargs,
            )
            return EncodedArtifact(
                method_name=self.method_name,
                payload=payload,
                aux=meta,
            )

        latent_h = int(latent.shape[-2])
        best_payload = None
        best_shape = None
        for size in range(latent_h, self.min_spatial_size - 1, -2):
            q = quantize_latent(latent, target_hw=(size, size))
            payload = serialize_quantized_latent(q)
            if len(payload) <= budget_bytes:
                best_payload = payload
                best_shape = (size, size)
                break

        if best_payload is None:
            raise ValueError(
                f"No valid visual latent representation fits budget {budget_bytes} bytes for sample {sample.sample_id}."
            )

        return EncodedArtifact(
            method_name=self.method_name,
            payload=best_payload,
            aux={"latent_hw": best_shape},
        )

    def decode(self, artifact: EncodedArtifact):
        import torch.nn.functional as F

        target_h = self.image_size // 8
        if self.compression_mode != "legacy_bilinear_uint8":
            latent = decompress_latent(artifact.payload)
            if latent.shape[-2:] != (target_h, target_h):
                latent = F.interpolate(latent, size=(target_h, target_h), mode="bilinear", align_corners=False)
            return self.vae.decode(latent)

        latent = deserialize_quantized_latent(artifact.payload)
        if latent.shape[-2:] != (target_h, target_h):
            latent = F.interpolate(latent, size=(target_h, target_h), mode="bilinear", align_corners=False)
        return self.vae.decode(latent)
