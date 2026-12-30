"""Direct VLM soft-prefix visual token compression codec (Improvement 3a).

Skips SD-VAE RGB decoding and ViT re-encoding by compressing post-merger VLM
visual tokens ``(N_tokens, D)`` directly into exact byte budgets using:
- Adaptive 1D token pooling from ``N_tokens`` down to ``K`` tokens.
- Optional out-of-sample PCA projection ``(D -> d_pca)`` when a basis is supplied.
- Per-token robust L2-norm + sign-flipped RWHT + exact N(0, 1) Lloyd-Max
  quantization (choosing smaller of Gaussian rANS and tight bit-packing).

All encoded payloads strictly satisfy ``len(payload) <= budget_bytes``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import struct
from time import perf_counter
from typing import Any

import numpy as np

from visual_memory_benchmark.codecs.base import BaseCodec
from visual_memory_benchmark.codecs.entropy import (
    RANS_PROB_SCALE,
    pack_bits,
    quantize_pmf,
    rans_decode,
    rans_encode,
    unpack_bits,
)
from visual_memory_benchmark.codecs.latent_compression import gaussian_lloyd_max
from visual_memory_benchmark.types import EncodedArtifact, SceneSample

SP_MAGIC = b"SP"
SP_MODE_RWHT_PACKED = 1
SP_MODE_RWHT_RANS = 2
SP_MODE_PCA_PACKED = 3
SP_MODE_PCA_RANS = 4
_SP_SEED = 20261230


@dataclass
class PcaBasis:
    """Out-of-sample linear projection basis for VLM visual tokens."""

    mean: np.ndarray        # (D,) float32
    components: np.ndarray  # (D, d_pca) orthonormal columns float32

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float32).reshape(-1)
        self.components = np.asarray(self.components, dtype=np.float32)
        if self.components.ndim != 2 or self.components.shape[0] != self.mean.shape[0]:
            raise ValueError(
                f"PCA components shape {self.components.shape} incompatible with mean {self.mean.shape}"
            )

    @property
    def input_dim(self) -> int:
        return int(self.mean.shape[0])

    @property
    def latent_dim(self) -> int:
        return int(self.components.shape[1])


def _pool_tokens(
    tokens: np.ndarray,
    k: int,
    grid_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Pool ``(N, D)`` tokens into ``(k, D)`` using 2D block averaging when feasible.

    When ``grid_hw=(gh, gw)`` matches ``N == gh * gw`` and ``k == m * m <= N``,
    reshapes to ``(gh, gw, D)`` and applies 2D area-average pooling to ``(m, m, D)``
    to preserve 2D spatial layout. Falls back to contiguous 1D chunk means otherwise.
    """
    n, d = tokens.shape
    if k >= n:
        return tokens.astype(np.float32, copy=False)
    if k <= 0:
        raise ValueError("k must be positive")

    if grid_hw is not None:
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        m = int(round(k ** 0.5))
        if gh > 0 and gw > 0 and gh * gw == n and m * m == k and m <= gh and m <= gw:
            grid = tokens.astype(np.float32, copy=False).reshape(gh, gw, d)
            h_edges = np.linspace(0, gh, m + 1)
            w_edges = np.linspace(0, gw, m + 1)
            out = np.empty((m, m, d), dtype=np.float32)
            for iy in range(m):
                y0 = int(np.floor(h_edges[iy]))
                y1 = min(gh, max(y0 + 1, int(np.ceil(h_edges[iy + 1]))))
                for ix in range(m):
                    x0 = int(np.floor(w_edges[ix]))
                    x1 = min(gw, max(x0 + 1, int(np.ceil(w_edges[ix + 1]))))
                    out[iy, ix] = grid[y0:y1, x0:x1].mean(axis=(0, 1))
            return out.reshape(k, d)

    edges = np.linspace(0, n, k + 1)
    out = np.empty((k, d), dtype=np.float32)
    for i in range(k):
        a = int(np.floor(edges[i]))
        b = int(np.ceil(edges[i + 1]))
        b = max(b, a + 1)
        b = min(b, n)
        out[i] = tokens[a:b].mean(axis=0)
    return out


def _pad_pow2(dim: int) -> int:
    p = 1
    while p < dim:
        p <<= 1
    return p


@lru_cache(maxsize=32)
def _sp_signs(padded_dim: int, seed: int = _SP_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=padded_dim).astype(np.float32)


def _fwht_rows(x: np.ndarray) -> np.ndarray:
    h = np.asarray(x, dtype=np.float32).copy()
    n = h.shape[-1]
    step = 1
    while step < n:
        h = h.reshape(h.shape[0], -1, 2 * step)
        a = h[..., :step].copy()
        b = h[..., step:].copy()
        h[..., :step] = a + b
        h[..., step:] = a - b
        h = h.reshape(x.shape)
        step <<= 1
    h *= float(n) ** -0.5
    return h


def _rot_forward(x: np.ndarray) -> tuple[np.ndarray, int]:
    d = x.shape[1]
    p = _pad_pow2(d)
    if p != d:
        padded = np.zeros((x.shape[0], p), dtype=np.float32)
        padded[:, :d] = x
    else:
        padded = x
    signs = _sp_signs(p)
    return _fwht_rows(padded * signs), p


def _rot_inverse(y: np.ndarray, orig_dim: int) -> np.ndarray:
    p = y.shape[1]
    signs = _sp_signs(p)
    return (_fwht_rows(y) * signs)[:, :orig_dim].astype(np.float32)


@lru_cache(maxsize=8)
def _sp_gauss_freqs(bits: int) -> np.ndarray:
    _, _, probs = gaussian_lloyd_max(bits)
    return quantize_pmf(probs, total=RANS_PROB_SCALE)


def _encode_candidate(
    proj: np.ndarray,
    orig_dim: int,
    bits: int,
    is_pca: bool,
) -> bytes:
    k, d_eff = proj.shape
    norms = np.linalg.norm(proj, axis=1).astype(np.float16)
    norms_f = np.maximum(norms.astype(np.float32), 1e-6)
    # Unit-sphere coordinates rotated by RWHT have per-coordinate std ≈ 1 / sqrt(d_eff)
    unit = proj / norms_f[:, None]
    rot, _ = _rot_forward(unit)
    d_rot = rot.shape[1]
    # Scale to unit variance for Gaussian Lloyd-Max
    scaled = rot * np.sqrt(float(d_rot))
    _, boundaries, _ = gaussian_lloyd_max(bits)
    indices = np.searchsorted(boundaries, scaled.reshape(-1)).astype(np.uint8)

    norms_bytes = norms.tobytes()
    if is_pca:
        mode_packed, mode_rans = SP_MODE_PCA_PACKED, SP_MODE_PCA_RANS
    else:
        mode_packed, mode_rans = SP_MODE_RWHT_PACKED, SP_MODE_RWHT_RANS

    # Header: magic(2) + mode(1) + k(2) + orig_dim(2) + d_eff(2) + bits(1) = 10 bytes
    hdr_p = SP_MAGIC + struct.pack(">BHHHB", mode_packed, k, orig_dim, d_eff, bits)
    body_p = pack_bits(indices, bits)
    cand_p = hdr_p + norms_bytes + body_p

    hdr_r = SP_MAGIC + struct.pack(">BHHHB", mode_rans, k, orig_dim, d_eff, bits)
    body_r = rans_encode(indices, _sp_gauss_freqs(bits))
    cand_r = hdr_r + norms_bytes + body_r

    return cand_r if len(cand_r) < len(cand_p) else cand_p


def _default_k_candidates(n_tokens: int, grid_hw: tuple[int, int] | None = None) -> list[int]:
    """Ordered descending candidate token counts for pooling (includes 2D squares)."""
    base = [n_tokens, 64, 49, 48, 36, 32, 25, 24, 16, 12, 9, 8, 6, 4, 3, 2, 1]
    if grid_hw is not None:
        m_max = min(int(grid_hw[0]), int(grid_hw[1]))
        base.extend(m * m for m in range(m_max, 0, -1))
    seen: set[int] = set()
    out: list[int] = []
    for k in base:
        if 1 <= k <= n_tokens and k not in seen:
            seen.add(k)
            out.append(k)
    return sorted(out, reverse=True)


def _default_pca_dims(max_dim: int) -> list[int]:
    base = [max_dim, 512, 384, 256, 192, 128, 96, 64, 48, 32, 24, 16]
    return sorted({d for d in base if 1 <= d <= max_dim}, reverse=True)


def compress_visual_tokens(
    tokens: np.ndarray,
    budget_bytes: int,
    *,
    pca_basis: PcaBasis | None = None,
    grid_hw: tuple[int, int] | None = None,
    k_candidates: list[int] | None = None,
    bit_candidates: tuple[int, ...] = (4, 3, 2, 1),
    prefer: str = "tokens",
) -> tuple[bytes, dict[str, Any]]:
    """Compress ``(N, D)`` post-merger VLM visual tokens strictly into ``budget_bytes``.

    When ``pca_basis`` is supplied, projects ``(x - mean) @ components[:, :d_pca]``
    and searches ``(k, d_pca, bits)`` maximizing retained information.
    When ``grid_hw=(gh, gw)`` is supplied, square ``k = m*m`` uses 2D area-average
    pooling to preserve spatial layout.
    """
    if budget_bytes <= 0:
        raise ValueError(f"budget_bytes must be positive, got {budget_bytes}")
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2D token matrix (N, D), got {arr.shape}")
    n_tokens, orig_dim = arr.shape
    ks = k_candidates if k_candidates is not None else _default_k_candidates(n_tokens, grid_hw=grid_hw)

    best: tuple[tuple[int, int, int], bytes, dict[str, Any]] | None = None

    if pca_basis is not None:
        if pca_basis.input_dim != orig_dim:
            raise ValueError(f"PCA basis input_dim {pca_basis.input_dim} != token dim {orig_dim}")
        dims = _default_pca_dims(pca_basis.latent_dim)
        for k in ks:
            pooled = _pool_tokens(arr, k, grid_hw=grid_hw)
            centered = pooled - pca_basis.mean[None, :]
            full_proj = centered @ pca_basis.components
            for d_eff in dims:
                proj = full_proj[:, :d_eff]
                for bits in bit_candidates:
                    # Fast lower-bound prefilter before encoding
                    min_est = 10 + 2 * k + (k * d_eff * bits) // 16
                    if min_est > budget_bytes * 2:
                        continue
                    payload = _encode_candidate(proj, orig_dim, bits, is_pca=True)
                    if len(payload) <= budget_bytes:
                        # Score by retained total elements/bits (proxy for mutual info)
                        if prefer == "tokens":
                            score = (k * d_eff * bits, k, bits)
                        else:
                            score = (bits * k * d_eff, bits, k)
                        if best is None or score > best[0]:
                            m = int(round(k ** 0.5))
                            out_grid = (m, m) if (grid_hw is not None and m * m == k) else None
                            best = (
                                score,
                                payload,
                                {
                                    "mode": "pca_rwht_lloyd",
                                    "num_visual_tokens": k,
                                    "pooled_grid_hw": out_grid,
                                    "orig_tokens": n_tokens,
                                    "orig_dim": orig_dim,
                                    "pca_dim": d_eff,
                                    "bits": bits,
                                    "stored_bytes": len(payload),
                                },
                            )
                        break
    else:
        for k in ks:
            pooled = _pool_tokens(arr, k, grid_hw=grid_hw)
            for bits in bit_candidates:
                est_bytes = 10 + 2 * k + (k * _pad_pow2(orig_dim) * bits + 7) // 8
                if est_bytes > int(budget_bytes * 1.15) and k > 1:
                    continue
                payload = _encode_candidate(pooled, orig_dim, bits, is_pca=False)
                if len(payload) <= budget_bytes:
                    score = (k * bits, k, bits) if prefer == "tokens" else (bits * k, bits, k)
                    if best is None or score > best[0]:
                        m = int(round(k ** 0.5))
                        out_grid = (m, m) if (grid_hw is not None and m * m == k) else None
                        best = (
                            score,
                            payload,
                            {
                                "mode": "rwht_lloyd",
                                "num_visual_tokens": k,
                                "pooled_grid_hw": out_grid,
                                "orig_tokens": n_tokens,
                                "orig_dim": orig_dim,
                                "bits": bits,
                                "stored_bytes": len(payload),
                            },
                        )
                    break

    if best is None:
        raise ValueError(
            f"Cannot compress visual tokens {arr.shape} into {budget_bytes} bytes "
            f"(provide a PcaBasis for ultra-low budgets like {budget_bytes} B when D={orig_dim})"
        )

    payload, meta = best[1], best[2]
    if len(payload) > budget_bytes:
        raise RuntimeError(f"Soft-prefix payload exceeded budget: {len(payload)} > {budget_bytes}")
    return payload, meta


def decompress_visual_tokens(
    payload: bytes,
    *,
    pca_basis: PcaBasis | None = None,
) -> np.ndarray:
    """Decode soft-prefix bytes back into ``(K, D)`` float32 visual embeddings."""
    if len(payload) < 10 or payload[:2] != SP_MAGIC:
        raise ValueError("Invalid soft-prefix header magic")
    mode_id, k, orig_dim, d_eff, bits = struct.unpack(">BHHHB", payload[2:10])
    pos = 10
    norm_bytes = k * 2
    norms = np.frombuffer(payload[pos : pos + norm_bytes], dtype=np.float16).astype(np.float32)
    pos += norm_bytes
    body = payload[pos:]

    d_rot = _pad_pow2(d_eff)
    count = k * d_rot
    if mode_id in (SP_MODE_RWHT_PACKED, SP_MODE_PCA_PACKED):
        indices = unpack_bits(body, count, bits)
    elif mode_id in (SP_MODE_RWHT_RANS, SP_MODE_PCA_RANS):
        indices = rans_decode(body, count, _sp_gauss_freqs(bits))
    else:
        raise ValueError(f"Unknown soft-prefix mode id: {mode_id}")

    centroids, _, _ = gaussian_lloyd_max(bits)
    scaled = centroids[indices].reshape(k, d_rot)
    rot = scaled / np.sqrt(float(d_rot))
    unit = _rot_inverse(rot, d_eff)
    proj = unit * norms[:, None]

    if mode_id in (SP_MODE_PCA_PACKED, SP_MODE_PCA_RANS):
        if pca_basis is None:
            raise ValueError("Decoding PCA-compressed soft-prefix payload requires matching pca_basis")
        if pca_basis.input_dim != orig_dim or d_eff > pca_basis.latent_dim:
            raise ValueError("PCA basis shape mismatch during soft-prefix decode")
        recon = proj @ pca_basis.components[:, :d_eff].T + pca_basis.mean[None, :]
        return recon.astype(np.float32)

    return proj.astype(np.float32)


class VlmSoftPrefixCodec(BaseCodec):
    """Stores compressed post-merger VLM visual tokens directly (zero RGB decode)."""

    def __init__(
        self,
        method_name: str = "vlm_soft_prefix",
        image_size: int = 256,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        pca_basis: PcaBasis | None = None,
        prefer: str = "tokens",
    ) -> None:
        super().__init__(method_name=method_name, image_size=image_size)
        self.model_name = model_name
        self.pca_basis = pca_basis
        self.prefer = prefer
        self._qa_adapter = None
        self._token_cache: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}

    def _get_adapter(self):
        if self._qa_adapter is None:
            from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa

            self._qa_adapter = Qwen25VlMemoryQa(model_name=self.model_name)
        return self._qa_adapter

    def encode(self, sample: SceneSample, budget_bytes: int) -> EncodedArtifact:
        t0 = perf_counter()
        cached = self._token_cache.get(sample.sample_id)
        if cached is None:
            tokens, info = self._get_adapter().extract_visual_tokens(sample.image)
            cached = (tokens, info)
            self._token_cache[sample.sample_id] = cached
        tokens, info = cached
        grid_thw = info.get("grid_thw")
        grid_hw = None
        if grid_thw and len(grid_thw) > 0 and len(grid_thw[0]) == 3:
            gh, gw = int(grid_thw[0][1]) // 2, int(grid_thw[0][2]) // 2
            if gh * gw == tokens.shape[0]:
                grid_hw = (gh, gw)
        payload, meta = compress_visual_tokens(
            tokens,
            budget_bytes,
            pca_basis=self.pca_basis,
            grid_hw=grid_hw,
            prefer=self.prefer,
        )
        encode_ms = (perf_counter() - t0) * 1000.0
        aux = {
            **meta,
            "vit_ms": info.get("vit_ms"),
            "encode_ms": encode_ms,
            "grid_thw": info.get("grid_thw"),
        }
        return EncodedArtifact(method_name=self.method_name, payload=payload, aux=aux)

    def decode(self, artifact: EncodedArtifact) -> np.ndarray:
        t0 = perf_counter()
        embeds = decompress_visual_tokens(artifact.payload, pca_basis=self.pca_basis)
        artifact.aux["decode_ms"] = (perf_counter() - t0) * 1000.0
        return embeds
