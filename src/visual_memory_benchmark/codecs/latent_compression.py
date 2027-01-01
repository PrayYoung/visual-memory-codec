"""Full-resolution SD-VAE latent compression codecs (Improvements 1 & 2).

Modes:
- ``fullres_lloyd_max``: Robust per-channel percentile standardization + exact
  1D standard-Gaussian Lloyd-Max quantization (1..8 bits), selecting the
  smaller of Gaussian-PMF rANS and tight bit-packing per bit-depth. Never
  spatially downsamples while any bit-depth >= 1 fits at full (H, W).
- ``dct_rans``: Per-channel robust standardization + orthonormal 2D-DCT +
  radial frequency-weighted quantization across 4 bands + discrete-Laplace rANS,
  binary-searching quantization step to strictly fit ``budget_bytes`` at 100%
  full spatial resolution across all budgets.
- ``rwht_e8``: Per-channel robust standardization + sign-flipped block-64 FWHT +
  exact Conway-Sloane E8 lattice vector quantization + parity-free discrete-Laplace
  rANS + packed coset bits, binary-searching step to strictly fit ``budget_bytes``
  at 100% full spatial resolution.

All modes enforce ``len(payload) <= budget_bytes`` and return metadata dicts.
"""
from __future__ import annotations

from functools import lru_cache
import struct
from typing import Any

import numpy as np
from scipy.fft import dctn, idctn

from visual_memory_benchmark.codecs.entropy import (
    RANS_PROB_SCALE,
    decode_laplace_rans,
    encode_laplace_rans,
    pack_bits,
    quantize_pmf,
    rans_decode,
    rans_encode,
    unpack_bits,
)

# Magic header bytes (2 bytes) + mode ID (1 byte)
MAGIC = b"VL"
MODE_LLOYD_PACKED = 1
MODE_LLOYD_RANS = 2
MODE_DCT_RANS = 3
MODE_RWHT_E8 = 4
MODE_HL_RANS = 5

SUPPORTED_MODES = ("fullres_lloyd_max", "dct_rans", "rwht_e8", "hl_rans")

_RWHT_BLOCK = 64
_RWHT_SEED = 20261229


def _to_chw_float32(latent_tensor) -> np.ndarray:
    if hasattr(latent_tensor, "detach"):
        arr = latent_tensor.detach().to("cpu").float().numpy()
    else:
        arr = np.asarray(latent_tensor, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected latent shape (C, H, W) or (1, C, H, W), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _robust_standardize(arr: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel winsorized mean/std so single outliers do not blow out scale."""
    c = arr.shape[0]
    flat = arr.reshape(c, -1)
    lo = np.percentile(flat, low_pct, axis=1)
    hi = np.percentile(flat, high_pct, axis=1)
    clipped = np.clip(flat, lo[:, None], hi[:, None])
    mu = clipped.mean(axis=1).astype(np.float16)
    sigma = np.maximum(clipped.std(axis=1), 1e-4).astype(np.float16)
    mu_f = mu.astype(np.float32)
    sigma_f = np.maximum(sigma.astype(np.float32), 1e-4)
    normed = (arr - mu_f[:, None, None]) / sigma_f[:, None, None]
    return normed.astype(np.float32), mu, sigma


def _destandardize(normed: np.ndarray, mu_f16: np.ndarray, sigma_f16: np.ndarray) -> np.ndarray:
    mu = mu_f16.astype(np.float32)
    sigma = np.maximum(sigma_f16.astype(np.float32), 1e-4)
    return (normed * sigma[:, None, None] + mu[:, None, None]).astype(np.float32)


def _resize_chw_bilinear(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    if (arr.shape[1], arr.shape[2]) == target_hw:
        return arr
    t = torch.from_numpy(arr).unsqueeze(0)
    out = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return out[0].numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Exact 1D Standard-Gaussian N(0, 1) Lloyd-Max quantizer
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def gaussian_lloyd_max(bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(centroids, boundaries, probs)`` for b-bit N(0, 1) Lloyd-Max quantizer."""
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in 1..8, got {bits}")
    n_levels = 1 << bits
    # Fine deterministic integration grid on [-6, 6]
    grid = np.linspace(-6.0, 6.0, 4001, dtype=np.float64)
    weights = np.exp(-0.5 * grid * grid)
    weights /= weights.sum()

    if n_levels == 2:
        c = np.sqrt(2.0 / np.pi)
        centroids = np.array([-c, c], dtype=np.float64)
    else:
        # Initialize symmetrically using Gaussian CDF-like quantiles via erf approximation.
        from scipy.special import ndtri

        q_edges = (np.arange(n_levels, dtype=np.float64) + 0.5) / n_levels
        centroids = ndtri(q_edges).astype(np.float64)

    for _ in range(250):
        boundaries = 0.5 * (centroids[:-1] + centroids[1:])
        # Enforce strict symmetry around 0 to eliminate numerical drift.
        idx = np.searchsorted(boundaries, grid)
        new_c = centroids.copy()
        for k in range(n_levels):
            m = idx == k
            ws = float(weights[m].sum())
            if ws > 0.0:
                new_c[k] = float((grid[m] * weights[m]).sum() / ws)
        new_c = 0.5 * (new_c - new_c[::-1])
        if np.max(np.abs(new_c - centroids)) < 1e-9:
            centroids = new_c
            break
        centroids = new_c

    boundaries = 0.5 * (centroids[:-1] + centroids[1:])
    idx = np.searchsorted(boundaries, grid)
    probs = np.array([float(weights[idx == k].sum()) for k in range(n_levels)], dtype=np.float64)
    # Guarantee every level has non-zero probability mass.
    probs = np.maximum(probs, 1e-6)
    probs /= probs.sum()
    return centroids.astype(np.float32), boundaries.astype(np.float32), probs


@lru_cache(maxsize=8)
def _gaussian_lloyd_freqs(bits: int) -> np.ndarray:
    _, _, probs = gaussian_lloyd_max(bits)
    return quantize_pmf(probs, total=RANS_PROB_SCALE)


def _encode_lloyd_at_shape(
    normed: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    bits: int,
    orig_hw: tuple[int, int],
) -> tuple[bytes, str]:
    c, h, w = normed.shape
    _, boundaries, _ = gaussian_lloyd_max(bits)
    indices = np.searchsorted(boundaries, normed.reshape(-1)).astype(np.uint8)
    stats = mu.tobytes() + sigma.tobytes()

    # Option A: tight bit-packing (9-byte header including magic)
    packed_body = pack_bits(indices, bits)
    packed_hdr = MAGIC + struct.pack(">BBBBBBB", MODE_LLOYD_PACKED, c, h, w, bits, orig_hw[0], orig_hw[1])
    packed_payload = packed_hdr + stats + packed_body

    # Option B: Gaussian-PMF rANS
    freqs = _gaussian_lloyd_freqs(bits)
    rans_body = rans_encode(indices, freqs)
    rans_hdr = MAGIC + struct.pack(">BBBBBBB", MODE_LLOYD_RANS, c, h, w, bits, orig_hw[0], orig_hw[1])
    rans_payload = rans_hdr + stats + rans_body

    if len(rans_payload) < len(packed_payload):
        return rans_payload, "rans"
    return packed_payload, "packed"


def _compress_fullres_lloyd_max(
    arr: np.ndarray,
    budget_bytes: int,
    min_spatial_size: int = 4,
    **_kwargs,
) -> tuple[bytes, dict[str, Any]]:
    c, h, w = arr.shape
    normed_full, mu_full, sigma_full = _robust_standardize(arr)

    # First try full resolution across all bit-depths 8 -> 1 (never downsample first!)
    for bits in range(8, 0, -1):
        payload, coding = _encode_lloyd_at_shape(normed_full, mu_full, sigma_full, bits, (h, w))
        if len(payload) <= budget_bytes:
            return payload, {
                "mode": "fullres_lloyd_max",
                "coding": coding,
                "bits": bits,
                "latent_hw": (h, w),
                "orig_hw": (h, w),
                "stored_bytes": len(payload),
            }

    # Only if full-res 1-bit exceeds budget (e.g. 256 B / 512 B for 4x32x32),
    # fall back to largest even spatial size where 1-bit (or higher) fits.
    max_s = min(h, w) - 2
    for s in range(max_s, min_spatial_size - 1, -2):
        resized = _resize_chw_bilinear(arr, (s, s))
        normed_s, mu_s, sigma_s = _robust_standardize(resized)
        for bits in range(8, 0, -1):
            payload, coding = _encode_lloyd_at_shape(normed_s, mu_s, sigma_s, bits, (h, w))
            if len(payload) <= budget_bytes:
                return payload, {
                    "mode": "fullres_lloyd_max",
                    "coding": coding,
                    "bits": bits,
                    "latent_hw": (s, s),
                    "orig_hw": (h, w),
                    "stored_bytes": len(payload),
                }

    raise ValueError(f"fullres_lloyd_max cannot fit {arr.shape} within {budget_bytes} bytes")


# ---------------------------------------------------------------------------
# 2D-DCT + Frequency-Weighted Radial Band Quantization + Discrete-Laplace rANS
# ---------------------------------------------------------------------------

_DCT_BAND_EDGES = (0.20, 0.45, 0.75)


@lru_cache(maxsize=16)
def _dct_band_masks_and_weights(h: int, w: int, freq_slope: float) -> tuple[list[np.ndarray], np.ndarray]:
    u = np.arange(h, dtype=np.float32)[:, None] / max(h, 1)
    v = np.arange(w, dtype=np.float32)[None, :] / max(w, 1)
    r = np.hypot(u, v)
    weights = 1.0 + float(freq_slope) * r
    weights[0, 0] = 0.5
    e0, e1, e2 = _DCT_BAND_EDGES
    masks = [
        r < e0,
        (r >= e0) & (r < e1),
        (r >= e1) & (r < e2),
        r >= e2,
    ]
    return masks, weights.astype(np.float32)


def _encode_dct_with_step(
    coeffs: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    step: float,
    freq_slope: float,
    deadzone: float,
) -> bytes:
    c, h, w = coeffs.shape
    masks, weights = _dct_band_masks_and_weights(h, w, freq_slope)
    step_f16 = np.float16(step)
    slope_f16 = np.float16(freq_slope)
    step_used = float(step_f16)
    slope_used = float(slope_f16)
    _, weights = _dct_band_masks_and_weights(h, w, slope_used)
    q_scale = np.maximum(step_used * weights, 1e-5)

    scaled = coeffs / q_scale[None, :, :]
    if deadzone > 0.0:
        mag = np.abs(scaled)
        q = np.sign(scaled) * np.maximum(0.0, np.floor(mag - deadzone + 0.5))
        q_int = q.astype(np.int32)
    else:
        q_int = np.round(scaled).astype(np.int32)

    band_blobs: list[bytes] = []
    for mask in masks:
        band_vals = q_int[:, mask].reshape(-1)
        band_blobs.append(encode_laplace_rans(band_vals))

    hdr = MAGIC + struct.pack(
        ">BBBB2s2s",
        MODE_DCT_RANS,
        c,
        h,
        w,
        step_f16.tobytes(),
        slope_f16.tobytes(),
    )
    stats = mu.tobytes() + sigma.tobytes()
    band_lengths = struct.pack(">HHHH", *(len(b) for b in band_blobs))
    return hdr + stats + band_lengths + b"".join(band_blobs)


def _compress_dct_rans(
    arr: np.ndarray,
    budget_bytes: int,
    freq_slope: float = 2.0,
    deadzone: float = 0.0,
    **_kwargs,
) -> tuple[bytes, dict[str, Any]]:
    c, h, w = arr.shape
    normed, mu, sigma = _robust_standardize(arr)
    coeffs = np.stack([dctn(normed[i], type=2, norm="ortho") for i in range(c)], axis=0).astype(np.float32)

    # Bracket upper bound sohi fits budget_bytes.
    lo = 0.01
    hi = 25.0
    best_payload: bytes | None = None
    best_step: float | None = None

    for _ in range(4):
        cand = _encode_dct_with_step(coeffs, mu, sigma, hi, freq_slope, deadzone)
        if len(cand) <= budget_bytes:
            best_payload = cand
            best_step = hi
            break
        hi *= 4.0

    if best_payload is None:
        raise ValueError(f"dct_rans cannot fit {arr.shape} within {budget_bytes} bytes even at step={hi}")

    # Binary search smallest step fitting budget_bytes (14 iterations).
    # First check lo in case budget is huge.
    cand_lo = _encode_dct_with_step(coeffs, mu, sigma, lo, freq_slope, deadzone)
    if len(cand_lo) <= budget_bytes:
        best_payload = cand_lo
        best_step = lo
    else:
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            cand = _encode_dct_with_step(coeffs, mu, sigma, mid, freq_slope, deadzone)
            if len(cand) <= budget_bytes:
                best_payload = cand
                best_step = mid
                hi = mid
            else:
                lo = mid

    return best_payload, {
        "mode": "dct_rans",
        "step": float(best_step),
        "freq_slope": float(freq_slope),
        "latent_hw": (h, w),
        "orig_hw": (h, w),
        "stored_bytes": len(best_payload),
    }


# ---------------------------------------------------------------------------
# Sign-flipped Block-64 FWHT + Exact Conway-Sloane E8 Lattice VQ
# ---------------------------------------------------------------------------

def _fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along the last axis (power-of-2)."""
    h = np.asarray(x, dtype=np.float32).copy()
    n = h.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a power of 2, got {n}")
    step = 1
    while step < n:
        h = h.reshape(*h.shape[:-1], -1, 2 * step)
        a = h[..., :step].copy()
        b = h[..., step:].copy()
        h[..., :step] = a + b
        h[..., step:] = a - b
        h = h.reshape(*x.shape)
        step <<= 1
    h *= float(n) ** -0.5
    return h


@lru_cache(maxsize=16)
def _rwht_signs(block_size: int = _RWHT_BLOCK, seed: int = _RWHT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=block_size).astype(np.float32)


def rwht_forward(x: np.ndarray, block_size: int = _RWHT_BLOCK, seed: int = _RWHT_SEED) -> np.ndarray:
    """Apply deterministic sign-flipped orthonormal FWHT in blocks of ``block_size``."""
    signs = _rwht_signs(block_size, seed)
    return _fwht_last_axis(x * signs)


def rwht_inverse(y: np.ndarray, block_size: int = _RWHT_BLOCK, seed: int = _RWHT_SEED) -> np.ndarray:
    """Inverse of ``rwht_forward``."""
    signs = _rwht_signs(block_size, seed)
    return _fwht_last_axis(y) * signs


def _nearest_d8_even(x: np.ndarray) -> np.ndarray:
    """Nearest point in D8 lattice (integers with even sum) for shape (..., 8)."""
    r = np.round(x)
    parity = (np.sum(r, axis=-1).astype(np.int64) & 1) != 0
    if not np.any(parity):
        return r
    delta = x - r
    # Flip coordinate farthest from its rounded integer toward x.
    worst_idx = np.argmax(np.abs(delta), axis=-1)
    rows = np.flatnonzero(parity)
    r_flat = r.reshape(-1, 8)
    d_flat = delta.reshape(-1, 8)
    w_flat = worst_idx.reshape(-1)[rows]
    step_dir = np.where(d_flat[rows, w_flat] >= 0.0, 1.0, -1.0)
    r_flat[rows, w_flat] += step_dir
    return r_flat.reshape(x.shape)


def e8_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Conway-Sloane E8 nearest-lattice-point quantizer.

    Input ``x`` has shape ``(N, 8)``.
    Returns ``(q, u_int, coset)`` where:
      - ``q``: (N, 8) float32 E8 lattice point
      - ``u_int``: (N, 8) int32 integer coordinates with guaranteed EVEN sum
        (``q = u_int + 0.5 * coset``)
      - ``coset``: (N,) uint8 in {0, 1}
    """
    pts = np.asarray(x, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 8:
        raise ValueError(f"Expected (N, 8) array, got {pts.shape}")
    u0 = _nearest_d8_even(pts)
    u1 = _nearest_d8_even(pts - 0.5)
    q0 = u0
    q1 = u1 + 0.5
    d0 = np.sum((pts - q0) ** 2, axis=1)
    d1 = np.sum((pts - q1) ** 2, axis=1)
    choose_half = d1 < d0
    coset = choose_half.astype(np.uint8)
    u_int = np.where(choose_half[:, None], u1, u0).astype(np.int32)
    q = np.where(choose_half[:, None], q1, q0).astype(np.float32)
    return q, u_int, coset


def e8_pack_indices(u_int: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Parity-free E8 integer coordinates: ``u[:, :7]`` and ``u[:, 7] // 2``."""
    u = np.asarray(u_int, dtype=np.int32)
    u07 = u[:, :7].reshape(-1)
    # Since sum(u) is even, u[:, 7] and sum(u[:, :7]) have the same parity.
    # For signed integer u7, floor_div by 2 uniquely recovers u7 given parity.
    u7_half = (u[:, 7] >> 1).astype(np.int32)
    return u07, u7_half


def e8_unpack_indices(u07: np.ndarray, u7_half: np.ndarray) -> np.ndarray:
    """Reconstruct exact even-sum E8 integer coordinates from parity-free representation."""
    n = u7_half.size
    u = np.empty((n, 8), dtype=np.int32)
    u[:, :7] = np.asarray(u07, dtype=np.int32).reshape(n, 7)
    parity = (np.sum(u[:, :7], axis=1) & 1).astype(np.int32)
    u[:, 7] = (np.asarray(u7_half, dtype=np.int32) << 1) | parity
    return u


def _encode_rwht_e8_with_step(
    rwht_blocks: np.ndarray,
    c: int,
    h: int,
    w: int,
    mu: np.ndarray,
    sigma: np.ndarray,
    step: float,
) -> bytes:
    step_f16 = np.float16(step)
    step_used = float(step_f16)
    pts = (rwht_blocks.reshape(-1, 8) / max(step_used, 1e-5)).astype(np.float32)
    _, u_int, coset = e8_quantize(pts)
    u07, u7_half = e8_pack_indices(u_int)

    blob_u07 = encode_laplace_rans(u07)
    blob_u7 = encode_laplace_rans(u7_half)
    blob_coset = pack_bits(coset, 1)

    hdr = MAGIC + struct.pack(">BBBB2s", MODE_RWHT_E8, c, h, w, step_f16.tobytes())
    stats = mu.tobytes() + sigma.tobytes()
    lengths = struct.pack(">HH", len(blob_u07), len(blob_u7))
    return hdr + stats + lengths + blob_u07 + blob_u7 + blob_coset


def _compress_rwht_e8(
    arr: np.ndarray,
    budget_bytes: int,
    **_kwargs,
) -> tuple[bytes, dict[str, Any]]:
    c, h, w = arr.shape
    normed, mu, sigma = _robust_standardize(arr)
    flat = normed.reshape(-1)
    pad = (-flat.size) % _RWHT_BLOCK
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
    blocks = flat.reshape(-1, _RWHT_BLOCK)
    rwht_blocks = rwht_forward(blocks, block_size=_RWHT_BLOCK, seed=_RWHT_SEED)

    lo = 0.05
    hi = 20.0
    best_payload: bytes | None = None
    best_step: float | None = None

    for _ in range(4):
        cand = _encode_rwht_e8_with_step(rwht_blocks, c, h, w, mu, sigma, hi)
        if len(cand) <= budget_bytes:
            best_payload = cand
            best_step = hi
            break
        hi *= 4.0

    if best_payload is None:
        raise ValueError(f"rwht_e8 cannot fit {arr.shape} within {budget_bytes} bytes even at step={hi}")

    cand_lo = _encode_rwht_e8_with_step(rwht_blocks, c, h, w, mu, sigma, lo)
    if len(cand_lo) <= budget_bytes:
        best_payload = cand_lo
        best_step = lo
    else:
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            cand = _encode_rwht_e8_with_step(rwht_blocks, c, h, w, mu, sigma, mid)
            if len(cand) <= budget_bytes:
                best_payload = cand
                best_step = mid
                hi = mid
            else:
                lo = mid

    return best_payload, {
        "mode": "rwht_e8",
        "step": float(best_step),
        "latent_hw": (h, w),
        "orig_hw": (h, w),
        "stored_bytes": len(best_payload),
    }


# ---------------------------------------------------------------------------
# Unified public entrypoints
# ---------------------------------------------------------------------------

def compress_latent(
    latent_tensor,
    budget_bytes: int,
    mode: str = "dct_rans",
    **kwargs,
) -> tuple[bytes, dict[str, Any]]:
    """Compress a latent tensor ``(1, C, H, W)`` or ``(C, H, W)`` within ``budget_bytes``."""
    if budget_bytes <= 0:
        raise ValueError(f"budget_bytes must be positive, got {budget_bytes}")
    arr = _to_chw_float32(latent_tensor)
    if mode == "fullres_lloyd_max":
        payload, meta = _compress_fullres_lloyd_max(arr, budget_bytes, **kwargs)
    elif mode == "dct_rans":
        payload, meta = _compress_dct_rans(arr, budget_bytes, **kwargs)
    elif mode == "rwht_e8":
        payload, meta = _compress_rwht_e8(arr, budget_bytes, **kwargs)
    elif mode == "hl_rans":
        from visual_memory_benchmark.codecs.hl_latent_codec import compress_latent_hl_rans

        hl_cfg = kwargs.get("cfg")
        payload, meta = compress_latent_hl_rans(arr, budget_bytes, cfg=hl_cfg)
    else:
        raise ValueError(f"Unknown latent compression mode: {mode!r}; expected one of {SUPPORTED_MODES}")

    if len(payload) > budget_bytes:
        raise RuntimeError(f"{mode} exceeded budget: {len(payload)} > {budget_bytes}")
    return payload, meta


def decompress_latent_numpy(payload: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    """Decode compressed latent bytes into ``(arr_chw_float32, orig_hw)``."""
    if len(payload) < 4 or payload[:2] != MAGIC:
        raise ValueError("Invalid latent compression header magic")
    mode_id = payload[2]

    if mode_id in (MODE_LLOYD_PACKED, MODE_LLOYD_RANS):
        if len(payload) < 9:
            raise ValueError("Truncated Lloyd-Max header")
        _, c, h, w, bits, orig_h, orig_w = struct.unpack(">BBBBBBB", payload[2:9])
        pos = 9
        stat_bytes = c * 2
        mu = np.frombuffer(payload[pos : pos + stat_bytes], dtype=np.float16)
        pos += stat_bytes
        sigma = np.frombuffer(payload[pos : pos + stat_bytes], dtype=np.float16)
        pos += stat_bytes
        count = c * h * w
        body = payload[pos:]
        if mode_id == MODE_LLOYD_PACKED:
            indices = unpack_bits(body, count, bits)
        else:
            freqs = _gaussian_lloyd_freqs(bits)
            indices = rans_decode(body, count, freqs)
        centroids, _, _ = gaussian_lloyd_max(bits)
        normed = centroids[indices].reshape(c, h, w)
        arr = _destandardize(normed, mu, sigma)
        return arr, (orig_h, orig_w)

    if mode_id == MODE_DCT_RANS:
        if len(payload) < 10:
            raise ValueError("Truncated DCT rANS header")
        _, c, h, w, step_b, slope_b = struct.unpack(">BBBB2s2s", payload[2:10])
        step = float(np.frombuffer(step_b, dtype=np.float16)[0])
        slope = float(np.frombuffer(slope_b, dtype=np.float16)[0])
        pos = 10
        stat_bytes = c * 2
        mu = np.frombuffer(payload[pos : pos + stat_bytes], dtype=np.float16)
        pos += stat_bytes
        sigma = np.frombuffer(payload[pos : pos + stat_bytes], dtype=np.float16)
        pos += stat_bytes
        band_lens = struct.unpack(">HHHH", payload[pos : pos + 8])
        pos += 8
        masks, weights = _dct_band_masks_and_weights(h, w, slope)
        q_int = np.zeros((c, h, w), dtype=np.int32)
        for mask, blen in zip(masks, band_lens):
            n_band = c * int(mask.sum())
            vals = decode_laplace_rans(payload[pos : pos + blen], n_band)
            pos += blen
            q_int[:, mask] = vals.reshape(c, -1)
        if pos != len(payload):
            raise ValueError(f"Trailing bytes in DCT payload ({pos} != {len(payload)})")
        coeffs = q_int.astype(np.float32) * (step * weights)[None, :, :]
        normed = np.stack([idctn(coeffs[i], type=2, norm="ortho") for i in range(c)], axis=0).astype(np.float32)
        arr = _destandardize(normed, mu, sigma)
        return arr, (h, w)

    if mode_id == MODE_RWHT_E8:
        if len(payload) < 8:
            raise ValueError("Truncated RWHT-E8 header")
        _, c, h, w, step_b = struct.unpack(">BBBB2s", payload[2:8])
        step = float(np.frombuffer(step_b, dtype=np.float16)[0])
        pos = 8
        stat_bytes = c * 2
        mu = np.frombuffer(payload[pos : pos + stat_bytes], dtype=np.float16)
        pos += stat_bytes
        sigma = np.frombuffer(payload[pos : pos + stat_bytes], dtype=np.float16)
        pos += stat_bytes
        len_u07, len_u7 = struct.unpack(">HH", payload[pos : pos + 4])
        pos += 4

        raw_size = c * h * w
        padded_size = raw_size + ((-raw_size) % _RWHT_BLOCK)
        n_e8 = padded_size // 8
        u07 = decode_laplace_rans(payload[pos : pos + len_u07], n_e8 * 7)
        pos += len_u07
        u7_half = decode_laplace_rans(payload[pos : pos + len_u7], n_e8)
        pos += len_u7
        coset = unpack_bits(payload[pos:], n_e8, 1).astype(np.float32)
        u_int = e8_unpack_indices(u07, u7_half)
        q = (u_int.astype(np.float32) + 0.5 * coset[:, None]) * step
        blocks = q.reshape(-1, _RWHT_BLOCK)
        normed_flat = rwht_inverse(blocks, block_size=_RWHT_BLOCK, seed=_RWHT_SEED).reshape(-1)[:raw_size]
        normed = normed_flat.reshape(c, h, w)
        arr = _destandardize(normed, mu, sigma)
        return arr, (h, w)

    if mode_id == MODE_HL_RANS:
        from visual_memory_benchmark.codecs.hl_latent_codec import decompress_latent_hl_rans

        arr = decompress_latent_hl_rans(payload)
        return arr, (int(arr.shape[1]), int(arr.shape[2]))

    raise ValueError(f"Unknown latent compression mode id: {mode_id}")


def decompress_latent(payload: bytes):
    """Decode compressed latent bytes into a ``torch.Tensor`` of shape ``(1, C, orig_H, orig_W)``."""
    import torch
    import torch.nn.functional as F
    from visual_memory_benchmark.models.hf_adapters import _device

    arr, (orig_h, orig_w) = decompress_latent_numpy(payload)
    tensor = torch.from_numpy(arr).unsqueeze(0).to(_device())
    if tensor.shape[-2:] != (orig_h, orig_w):
        tensor = F.interpolate(tensor, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    return tensor
