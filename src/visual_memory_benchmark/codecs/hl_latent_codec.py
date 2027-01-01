"""Heuristic Learning (HL) domain-specific entropy codecs for SD-VAE latents.

Zero-LLM, pure NumPy/SciPy codecs built on exact 32-bit rANS:
  1. Pure lossless 4-bit spatial latent compressors (0.00 dB loss, bit-exact):
     - ``raw_4bit``: tight 4-bit nibble packing baseline.
     - ``zlib_9``: generic deflate baseline (Paper 1).
     - ``hl_gen1_med_rans``: causal 2D MED prediction + mod-16 single-context rANS.
     - ``hl_gen2_xch_ctx_rans``: cross-channel causal linear prediction +
       gradient-conditioned multi-context mod-16 rANS.
     - ``hl_gen3_evolved_ctx_rans``: HL-selected channel order + extended causal
       spatio-channel predictor + gradient/prev-err multi-context mod-16 rANS.
     - ``hl_gen4_temp_ctx_rans``: richer causal spatio-channel predictor (with
       cross-channel MED edge delta) + causal neighbor prediction-error context
       + 1-byte per-channel static temperature selector across 4 gamma tables.
     - ``hl_gen4_adapt_lap_rans``: same richer causal predictor + causal error
       context + per-context adaptive uint8 folded discrete-Laplace PMF rANS
       (optionally blended with static empirical prior).
  2. Budgeted full-resolution transform + HL context-rANS (``hl_rans`` v2):
     - Static orthogonal 4x4 cross-channel KLT (fit strictly on disjoint ``hl_train``).
     - Orthonormal 2D-DCT with frequency-weighted dead-zone quantization.
     - Single-stream multi-context adaptive zero-inflated discrete-Laplace rANS
       with active-context bitmask skipping all-zero bands/contexts + varint escapes.
  3. Cross-frame spatio-temporal residual stream codec (``hl_temporal_residual``):
     - Reference bank of decoded keyframes + strict remaining-budget tracking.
     - Exact dup pointer (3 B) / 8x8 tile-skip residual / full ``hl_rans`` keyframe.

All static matrices/tables fit strictly on disjoint ``hl_train`` and are baked
as tiny (~2-6 KB) module constants below once evolved (zero external weights).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import struct
from typing import Any
import zlib

import numpy as np
from scipy.fft import dctn, idctn

from visual_memory_benchmark.codecs.entropy import (
    LAPLACE_MAX_ABS,
    RANS_BYTE_L,
    RANS_PROB_BITS,
    RANS_PROB_SCALE,
    _decode_signed_varints,
    _encode_signed_varints,
    fit_laplace_p,
    pack_bits,
    quantize_pmf,
    rans_decode,
    rans_encode,
    unpack_bits,
)

# Header constants compatible with latent_compression.py
VL_MAGIC = b"VL"
MODE_HL_RANS = 5

LL4_MAGIC = b"L4"
LL4_MODE_GEN1 = 1
LL4_MODE_GEN2 = 2
LL4_MODE_GEN3 = 3
LL4_MODE_GEN4_TEMP = 4
LL4_MODE_GEN4_ADAPT = 5

TD_MAGIC_DUP = b"TD"
TD_MAGIC_TILE = b"TT"
TD_MAGIC_KEY = b"TK"

_DEFAULT_GAMMAS = (0.65, 0.85, 1.00, 1.35)


# ---------------------------------------------------------------------------
# Shared multi-context 32-bit rANS (single stream, uint16 emission)
# ---------------------------------------------------------------------------

def _multi_ctx_rans_encode(syms: np.ndarray, ctxs: np.ndarray, ctx_freqs: np.ndarray) -> bytes:
    """Exact reverse-order multi-context 32-bit rANS (uint16 stream)."""
    n = int(syms.size)
    if n == 0:
        return struct.pack(">I", RANS_BYTE_L)
    cums = np.zeros((ctx_freqs.shape[0], ctx_freqs.shape[1] + 1), dtype=np.int64)
    np.cumsum(ctx_freqs, axis=1, out=cums[:, 1:])
    freqs_l = ctx_freqs.astype(np.int64).tolist()
    cums_l = cums.tolist()
    syms_l = syms.astype(np.int32).tolist()
    ctxs_l = ctxs.astype(np.int32).tolist()

    state = RANS_BYTE_L
    renorm_scale = (RANS_BYTE_L >> RANS_PROB_BITS) << 16
    out_words: list[int] = []
    for i in range(n - 1, -1, -1):
        ci = ctxs_l[i]
        s = syms_l[i]
        f = freqs_l[ci][s]
        c = cums_l[ci][s]
        x_max = renorm_scale * f
        while state >= x_max:
            out_words.append(state & 0xFFFF)
            state >>= 16
        state = ((state // f) << RANS_PROB_BITS) + (state % f) + c
    out_words.reverse()
    body = np.asarray(out_words, dtype=">u2").tobytes() if out_words else b""
    return struct.pack(">I", state) + body


class _MultiCtxRansDecoder:
    def __init__(self, data: bytes, ctx_freqs: np.ndarray) -> None:
        self.L = RANS_BYTE_L
        self.prob_bits = RANS_PROB_BITS
        self.mask = RANS_PROB_SCALE - 1
        self.n_ctx = ctx_freqs.shape[0]
        self.freqs = ctx_freqs.astype(np.int64).tolist()
        cums = np.zeros((self.n_ctx, ctx_freqs.shape[1] + 1), dtype=np.int64)
        np.cumsum(ctx_freqs, axis=1, out=cums[:, 1:])
        self.cums = cums.tolist()
        self.luts = [
            np.repeat(np.arange(ctx_freqs.shape[1], dtype=np.int32), ctx_freqs[i]).tolist()
            for i in range(self.n_ctx)
        ]
        (self.state,) = struct.unpack(">I", data[:4])
        rem = data[4:]
        self.words = np.frombuffer(rem, dtype=">u2").tolist() if rem else []
        self.pos = 0
        self.n_words = len(self.words)

    def read(self, ctx_id: int) -> int:
        slot = self.state & self.mask
        s = self.luts[ctx_id][slot]
        f = self.freqs[ctx_id][s]
        c = self.cums[ctx_id][s]
        st = f * (self.state >> self.prob_bits) + slot - c
        while st < self.L and self.pos < self.n_words:
            st = (st << 16) | self.words[self.pos]
            self.pos += 1
        self.state = st
        return s

    def finish(self) -> None:
        if self.pos != self.n_words:
            raise ValueError(f"Multi-context rANS trailing bytes: {self.pos} != {self.n_words}")


def _multi_ctx_rans_decode_batch(data: bytes, ctxs: np.ndarray, ctx_freqs: np.ndarray) -> np.ndarray:
    """Fast batch decode when all context IDs are known upfront."""
    n = int(ctxs.size)
    if n == 0:
        if len(data) != 4:
            raise ValueError("Expected empty rANS stream for 0 symbols")
        return np.empty(0, dtype=np.int32)
    dec = _MultiCtxRansDecoder(data, ctx_freqs)
    ctxs_l = ctxs.astype(np.int32).tolist()
    out = [dec.read(ci) for ci in ctxs_l]
    dec.finish()
    return np.asarray(out, dtype=np.int32)


# ---------------------------------------------------------------------------
# Track 1: Pure Lossless 4-bit Spatial Latent Compression (0.00 dB loss)
# ---------------------------------------------------------------------------

def _mod16_wrap_diff(q: int, pred: int) -> int:
    return (q - pred) & 15


def _mod16_unwrap(sym: int, pred: int) -> int:
    return (pred + sym) & 15


def _mod16_abs_err(sym: int) -> int:
    """Shortest distance around mod-16 ring (0..8)."""
    return sym if sym <= 8 else 16 - sym


def _mod16_signed(sym: int) -> int:
    """Map mod-16 symbol 0..15 into [-7, +8]."""
    return sym if sym <= 8 else sym - 16


def quantize_latent_4bit(latent_chw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic per-channel min/max 4-bit uniform quantization (0..15)."""
    arr = np.asarray(latent_chw, dtype=np.float32)
    c = arr.shape[0]
    flat = arr.reshape(c, -1)
    mins = flat.min(axis=1).astype(np.float16)
    maxs = flat.max(axis=1).astype(np.float16)
    mf = mins.astype(np.float32)
    xf = maxs.astype(np.float32)
    scales = np.maximum(xf - mf, 1e-6)
    norm = (arr - mf[:, None, None]) / scales[:, None, None]
    q4 = np.clip(np.round(norm * 15.0), 0, 15).astype(np.uint8)
    return q4, mins, maxs


def dequantize_latent_4bit(q4: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    mf = mins.astype(np.float32)
    xf = maxs.astype(np.float32)
    scales = np.maximum(xf - mf, 1e-6)
    return (mf[:, None, None] + (q4.astype(np.float32) / 15.0) * scales[:, None, None]).astype(np.float32)


def compress_4bit_raw(q4: np.ndarray) -> bytes:
    return pack_bits(q4.reshape(-1), 4)


def compress_4bit_zlib(q4: np.ndarray, level: int = 9) -> bytes:
    return zlib.compress(pack_bits(q4.reshape(-1), 4), level=level)


def _med_predict(a: int, b: int, c: int) -> int:
    mn = a if a < b else b
    mx = a if a > b else b
    if c >= mx:
        return mn
    if c <= mn:
        return mx
    return a + b - c


def _spatial_neighbors_1ch(plane: np.ndarray, y: int, x: int) -> tuple[int, int, int]:
    a = int(plane[y, x - 1]) if x > 0 else (int(plane[y - 1, x]) if y > 0 else 8)
    b = int(plane[y - 1, x]) if y > 0 else a
    c = int(plane[y - 1, x - 1]) if (y > 0 and x > 0) else (a if x > 0 else b)
    return a, b, c


def _build_gen1_freqs(q4_list: list[np.ndarray]) -> np.ndarray:
    counts = np.ones(16, dtype=np.float64)
    for q4 in q4_list:
        c, h, w = q4.shape
        for ch in range(c):
            pl = q4[ch]
            for y in range(h):
                for x in range(w):
                    a, b, tl = _spatial_neighbors_1ch(pl, y, x)
                    pred = _med_predict(a, b, tl)
                    counts[_mod16_wrap_diff(int(pl[y, x]), pred)] += 1.0
    return quantize_pmf(counts, total=RANS_PROB_SCALE)


def compress_4bit_gen1(q4: np.ndarray, freqs: np.ndarray) -> bytes:
    c, h, w = q4.shape
    syms = np.empty(c * h * w, dtype=np.int32)
    idx = 0
    for ch in range(c):
        pl = q4[ch]
        for y in range(h):
            for x in range(w):
                a, b, tl = _spatial_neighbors_1ch(pl, y, x)
                pred = _med_predict(a, b, tl)
                syms[idx] = _mod16_wrap_diff(int(pl[y, x]), pred)
                idx += 1
    hdr = LL4_MAGIC + struct.pack(">BBBB", LL4_MODE_GEN1, c, h, w)
    return hdr + rans_encode(syms, freqs)


def decompress_4bit_gen1(payload: bytes, freqs: np.ndarray) -> np.ndarray:
    if payload[:2] != LL4_MAGIC or payload[2] != LL4_MODE_GEN1:
        raise ValueError("Invalid LL4 Gen1 header")
    c, h, w = struct.unpack(">BBB", payload[3:6])
    syms = rans_decode(payload[6:], c * h * w, freqs)
    out = np.empty((c, h, w), dtype=np.uint8)
    idx = 0
    for ch in range(c):
        pl = out[ch]
        for y in range(h):
            for x in range(w):
                a, b, tl = _spatial_neighbors_1ch(pl, y, x)
                pred = _med_predict(a, b, tl)
                pl[y, x] = _mod16_unwrap(int(syms[idx]), pred)
                idx += 1
    return out


# ---------------------------------------------------------------------------
# Gen 2, Gen 3 & Gen 4: Cross-channel causal ridge predictor + ctx rANS
# ---------------------------------------------------------------------------

@dataclass
class Lossless4BitModel:
    channel_order: tuple[int, ...]
    predictors: list[np.ndarray]           # fixed-point (1/256) ridge weights per channel step
    ctx_freqs: np.ndarray                  # (n_ctx, 16) int32 summing to RANS_PROB_SCALE
    n_grad_bins: int = 3
    use_prev_err_ctx: bool = False
    mode_id: int = LL4_MODE_GEN3
    extended_spatial: bool = True
    rich_features: bool = False            # Gen4: add MED, prior tr/ptl, cross-ch edge delta
    ctx_type: str = "grad"                 # "grad" | "err" | "err_grad"
    n_err_bins: int = 4
    gammas: tuple[float, ...] = _DEFAULT_GAMMAS
    temp_ctx_freqs: np.ndarray | None = None  # (len(gammas), n_ctx, 16) for LL4_MODE_GEN4_TEMP
    adapt_blend: float = 0.0               # for LL4_MODE_GEN4_ADAPT: weight on static prior (0..1)


def _extract_step_matrix(
    q4_list: list[np.ndarray],
    order: tuple[int, ...],
    step: int,
    extended_spatial: bool,
    rich_features: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized causal feature extraction for one channel step."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    gs: list[np.ndarray] = []
    es: list[np.ndarray] = []
    for q4 in q4_list:
        q_ord = q4[list(order)].astype(np.float64)
        _, h, w = q_ord.shape
        pl = q_ord[step]
        a = np.empty_like(pl)
        b = np.empty_like(pl)
        tl = np.empty_like(pl)
        a[:, 1:] = pl[:, :-1]
        a[1:, 0] = pl[:-1, 0]
        a[0, 0] = 8.0
        b[1:, :] = pl[:-1, :]
        b[0, :] = a[0, :]
        tl[1:, 1:] = pl[:-1, :-1]
        tl[1:, 0] = b[1:, 0]
        tl[0, 1:] = a[0, 1:]
        tl[0, 0] = b[0, 0]

        cols = [np.ones_like(pl), a, b, tl]
        if extended_spatial or rich_features:
            tr = np.empty_like(pl)
            tr[1:, :-1] = pl[:-1, 1:]
            tr[1:, -1] = b[1:, -1]
            tr[0, :] = b[0, :]
            a2 = np.empty_like(pl)
            a2[:, 2:] = pl[:, :-2]
            a2[:, :2] = a[:, :2]
            b2 = np.empty_like(pl)
            b2[2:, :] = pl[:-2, :]
            b2[:2, :] = b[:2, :]
            cols.extend([tr, a2, b2])
        if rich_features:
            mn = np.minimum(a, b)
            mx = np.maximum(a, b)
            med = np.where(tl >= mx, mn, np.where(tl <= mn, mx, a + b - tl))
            cols.append(med)

        gmag = np.abs(a - tl) + np.abs(b - tl)
        perr = np.zeros_like(pl)
        for p in range(step):
            pp = q_ord[p]
            pa = np.empty_like(pp)
            pb = np.empty_like(pp)
            ptl = np.empty_like(pp)
            pa[:, 1:] = pp[:, :-1]
            pa[1:, 0] = pp[:-1, 0]
            pa[0, 0] = 8.0
            pb[1:, :] = pp[:-1, :]
            pb[0, :] = pa[0, :]
            ptl[1:, 1:] = pp[:-1, :-1]
            ptl[1:, 0] = pb[1:, 0]
            ptl[0, 1:] = pa[0, 1:]
            ptl[0, 0] = pb[0, 0]
            mn_p = np.minimum(pa, pb)
            mx_p = np.maximum(pa, pb)
            pmed = np.where(ptl >= mx_p, mn_p, np.where(ptl <= mn_p, mx_p, pa + pb - ptl))
            if rich_features:
                ptr = np.empty_like(pp)
                ptr[1:, :-1] = pp[:-1, 1:]
                ptr[1:, -1] = pb[1:, -1]
                ptr[0, :] = pb[0, :]
                pright = np.empty_like(pp)
                pright[:, :-1] = pp[:, 1:]
                pright[:, -1] = pp[:, -1]
                pbot = np.empty_like(pp)
                pbot[:-1, :] = pp[1:, :]
                pbot[-1, :] = pp[-1, :]
                plap = pp - 0.25 * (pa + pright + pb + pbot)
                cols.extend([pp, pa, pb, ptl, ptr, pp - pmed, pright, pbot, plap])
            else:
                cols.extend([pp, pa, pb])
            if p == step - 1:
                perr = np.abs(pp - pmed)

        xs.append(np.stack([col.reshape(-1) for col in cols], axis=1))
        ys.append(pl.reshape(-1))
        gs.append(gmag.reshape(-1))
        es.append(perr.reshape(-1))
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(gs, axis=0),
        np.concatenate(es, axis=0),
    )


def _err_bin(err_mag: int, n_err_bins: int) -> int:
    if err_mag == 0:
        return 0
    if n_err_bins <= 2:
        return 1
    if err_mag == 1:
        return 1
    if n_err_bins == 3:
        return 2
    if err_mag <= 3:
        return 2
    return 3


def _compute_step_ctx_ids(
    syms_hw: np.ndarray,
    gmag_hw: np.ndarray,
    perr_hw: np.ndarray,
    step: int,
    model: Lossless4BitModel,
) -> np.ndarray:
    """Vectorized strictly-causal context computation for one channel (H, W)."""
    h, w = syms_hw.shape
    prev_mult = 2 if model.use_prev_err_ctx else 1
    if model.ctx_type == "grad":
        gb = np.where(gmag_hw <= 1, 0, np.where(gmag_hw <= 4, 1, min(2, model.n_grad_bins - 1))).astype(np.int32)
        base = step * (model.n_grad_bins * prev_mult)
        if model.use_prev_err_ctx and step > 0:
            eb = (perr_hw >= 2).astype(np.int32)
            return base + gb * 2 + eb
        return base + gb

    # Causal neighbor absolute prediction error: |err_left| + |err_top|
    aerr = np.minimum(syms_hw, 16 - syms_hw)
    err_l = np.zeros_like(aerr)
    err_t = np.zeros_like(aerr)
    err_l[:, 1:] = aerr[:, :-1]
    err_t[1:, :] = aerr[:-1, :]
    emag = err_l + err_t
    if model.n_err_bins == 4:
        nb = np.where(emag == 0, 0, np.where(emag == 1, 1, np.where(emag <= 3, 2, 3))).astype(np.int32)
    elif model.n_err_bins == 3:
        nb = np.where(emag == 0, 0, np.where(emag == 1, 1, 2)).astype(np.int32)
    else:
        nb = (emag >= 1).astype(np.int32)

    if model.ctx_type == "err":
        base = step * (model.n_err_bins * prev_mult)
        if model.use_prev_err_ctx and step > 0:
            pb = (perr_hw >= 2).astype(np.int32)
            return base + nb * 2 + pb
        return base + nb

    # "err_grad": cross 2-bin err with 2-bin grad (4 spatial contexts per step)
    eb2 = (emag >= 2).astype(np.int32)
    gb2 = (gmag_hw >= 3).astype(np.int32)
    sp = eb2 * 2 + gb2
    base = step * (4 * prev_mult)
    if model.use_prev_err_ctx and step > 0:
        pb = (perr_hw >= 2).astype(np.int32)
        return base + sp * 2 + pb
    return base + sp


def _n_ctx_for_spec(c: int, ctx_type: str, n_grad_bins: int, n_err_bins: int, use_prev_err_ctx: bool) -> int:
    prev_mult = 2 if use_prev_err_ctx else 1
    if ctx_type == "grad":
        return c * n_grad_bins * prev_mult
    if ctx_type == "err":
        return c * n_err_bins * prev_mult
    if ctx_type == "err_grad":
        return c * 4 * prev_mult
    raise ValueError(f"Unknown ctx_type: {ctx_type!r}")


def _build_temp_ctx_freqs(ctx_freqs: np.ndarray, gammas: tuple[float, ...]) -> np.ndarray:
    """Build (len(gammas), n_ctx, 16) temperature-scaled PMF tables."""
    out = np.empty((len(gammas), ctx_freqs.shape[0], ctx_freqs.shape[1]), dtype=np.int32)
    base_p = np.maximum(ctx_freqs.astype(np.float64) / float(RANS_PROB_SCALE), 1e-6)
    for gi, gamma in enumerate(gammas):
        for ci in range(ctx_freqs.shape[0]):
            scaled = np.power(base_p[ci], float(gamma))
            out[gi, ci] = quantize_pmf(scaled, total=RANS_PROB_SCALE)
    return out


@lru_cache(maxsize=256)
def _folded_laplace_mod16_pmf(p_u8: int) -> np.ndarray:
    """Return normalized 16-bin float64 PMF on mod-16 symbols 0..15."""
    p = float(np.clip(p_u8 / 255.0, 0.01, 0.98))
    dists = np.array([_mod16_abs_err(s) for s in range(16)], dtype=np.float64)
    probs = np.power(p, dists)
    probs /= probs.sum()
    return probs


def _build_adapt_ctx_freqs(
    p_u8_by_ctx: np.ndarray,
    static_ctx_freqs: np.ndarray,
    blend: float,
) -> np.ndarray:
    n_ctx = static_ctx_freqs.shape[0]
    out = np.empty((n_ctx, 16), dtype=np.int32)
    b = float(np.clip(blend, 0.0, 1.0))
    for ci in range(n_ctx):
        lap_p = _folded_laplace_mod16_pmf(int(p_u8_by_ctx[ci]))
        if b > 0.0:
            st_p = static_ctx_freqs[ci].astype(np.float64) / float(RANS_PROB_SCALE)
            pmf = b * st_p + (1.0 - b) * lap_p
        else:
            pmf = lap_p
        out[ci] = quantize_pmf(pmf, total=RANS_PROB_SCALE)
    return out


def fit_lossless_4bit_model(
    q4_train: list[np.ndarray],
    channel_order: tuple[int, ...] = (0, 1, 2, 3),
    *,
    extended_spatial: bool = True,
    rich_features: bool = False,
    n_grad_bins: int = 3,
    n_err_bins: int = 4,
    ctx_type: str = "grad",
    use_prev_err_ctx: bool = True,
    ridge: float = 1.0,
    mode_id: int = LL4_MODE_GEN3,
    gammas: tuple[float, ...] = _DEFAULT_GAMMAS,
    adapt_blend: float = 0.25,
) -> Lossless4BitModel:
    """Fit cross-channel causal ridge predictor + multi-context mod-16 rANS tables."""
    c = len(channel_order)
    predictors: list[np.ndarray] = []
    n_ctx = _n_ctx_for_spec(c, ctx_type, n_grad_bins, n_err_bins, use_prev_err_ctx)
    counts = np.ones((n_ctx, 16), dtype=np.float64)

    dummy_model = Lossless4BitModel(
        channel_order=channel_order,
        predictors=[],
        ctx_freqs=np.zeros((n_ctx, 16), dtype=np.int32),
        n_grad_bins=n_grad_bins,
        use_prev_err_ctx=use_prev_err_ctx,
        mode_id=mode_id,
        extended_spatial=extended_spatial,
        rich_features=rich_features,
        ctx_type=ctx_type,
        n_err_bins=n_err_bins,
        gammas=gammas,
        adapt_blend=adapt_blend,
    )

    for step in range(c):
        X, y, gmag, perr = _extract_step_matrix(q4_train, channel_order, step, extended_spatial, rich_features)
        reg = np.eye(X.shape[1], dtype=np.float64) * ridge
        reg[0, 0] = 0.0
        w = np.linalg.solve(X.T @ X + reg, X.T @ y)
        w_q = np.round(w * 256.0) / 256.0
        predictors.append(w_q)

        # Compute per-image causal contexts so border wrap-around never leaks across images
        offset = 0
        for q4 in q4_train:
            _, h, w_img = q4.shape
            n_pix = h * w_img
            Xs = X[offset : offset + n_pix]
            ys = y[offset : offset + n_pix]
            gs = gmag[offset : offset + n_pix].reshape(h, w_img)
            ps = perr[offset : offset + n_pix].reshape(h, w_img)
            offset += n_pix
            preds = np.clip(np.round(Xs @ w_q), 0, 15).astype(np.int32)
            syms = (ys.astype(np.int32) - preds) & 15
            ctxs = _compute_step_ctx_ids(syms.reshape(h, w_img), gs, ps, step, dummy_model).reshape(-1)
            for ci in np.unique(ctxs).tolist():
                counts[ci] += np.bincount(syms[ctxs == ci], minlength=16)

    ctx_freqs = np.stack([quantize_pmf(counts[i], total=RANS_PROB_SCALE) for i in range(n_ctx)], axis=0)
    temp_freqs = _build_temp_ctx_freqs(ctx_freqs, gammas) if mode_id == LL4_MODE_GEN4_TEMP else None
    return Lossless4BitModel(
        channel_order=channel_order,
        predictors=predictors,
        ctx_freqs=ctx_freqs,
        n_grad_bins=n_grad_bins,
        use_prev_err_ctx=use_prev_err_ctx,
        mode_id=mode_id,
        extended_spatial=extended_spatial,
        rich_features=rich_features,
        ctx_type=ctx_type,
        n_err_bins=n_err_bins,
        gammas=gammas,
        temp_ctx_freqs=temp_freqs,
        adapt_blend=adapt_blend,
    )


def _ctx_index_pixel(
    step: int,
    gmag: int,
    err_mag: int,
    prev_err: int,
    model: Lossless4BitModel,
) -> int:
    prev_mult = 2 if model.use_prev_err_ctx else 1
    if model.ctx_type == "grad":
        gb = 0 if gmag <= 1 else (1 if gmag <= 4 else min(2, model.n_grad_bins - 1))
        base = step * (model.n_grad_bins * prev_mult)
        if model.use_prev_err_ctx and step > 0:
            return base + gb * 2 + (1 if prev_err >= 2 else 0)
        return base + gb
    if model.ctx_type == "err":
        nb = _err_bin(err_mag, model.n_err_bins)
        base = step * (model.n_err_bins * prev_mult)
        if model.use_prev_err_ctx and step > 0:
            return base + nb * 2 + (1 if prev_err >= 2 else 0)
        return base + nb
    # err_grad
    sp = (2 if err_mag >= 2 else 0) + (1 if gmag >= 3 else 0)
    base = step * (4 * prev_mult)
    if model.use_prev_err_ctx and step > 0:
        return base + sp * 2 + (1 if prev_err >= 2 else 0)
    return base + sp


def _features_dot_pixel(
    q_ord: list[list[list[int]]],
    step: int,
    y: int,
    x: int,
    h: int,
    w: int,
    w_list: list[float],
    extended_spatial: bool,
    rich_features: bool,
) -> tuple[float, int, int]:
    """Fast pure-Python causal feature dot product (matches _extract_step_matrix exactly)."""
    pl = q_ord[step]
    a = pl[y][x - 1] if x > 0 else (pl[y - 1][x] if y > 0 else 8)
    b = pl[y - 1][x] if y > 0 else a
    tl = pl[y - 1][x - 1] if (y > 0 and x > 0) else (a if x > 0 else b)
    acc = w_list[0] + w_list[1] * a + w_list[2] * b + w_list[3] * tl
    wi = 4
    if extended_spatial or rich_features:
        tr = pl[y - 1][x + 1] if (y > 0 and x + 1 < w) else b
        a2 = pl[y][x - 2] if x > 1 else a
        b2 = pl[y - 2][x] if y > 1 else b
        acc += w_list[wi] * tr + w_list[wi + 1] * a2 + w_list[wi + 2] * b2
        wi += 3
    if rich_features:
        mn = a if a < b else b
        mx = a if a > b else b
        med = mn if tl >= mx else (mx if tl <= mn else (a + b - tl))
        acc += w_list[wi] * med
        wi += 1
    gmag = abs(a - tl) + abs(b - tl)
    prev_err = 0
    for p in range(step):
        pp = q_ord[p]
        pv = pp[y][x]
        pa = pp[y][x - 1] if x > 0 else (pp[y - 1][x] if y > 0 else 8)
        pb = pp[y - 1][x] if y > 0 else pa
        ptl = pp[y - 1][x - 1] if (y > 0 and x > 0) else (pa if x > 0 else pb)
        if rich_features:
            ptr = pp[y - 1][x + 1] if (y > 0 and x + 1 < w) else pb
            pright = pp[y][x + 1] if x + 1 < w else pp[y][x]
            pbot = pp[y + 1][x] if y + 1 < h else pp[y][x]
            mn_p = pa if pa < pb else pb
            mx_p = pa if pa > pb else pb
            pmed = mn_p if ptl >= mx_p else (mx_p if ptl <= mn_p else (pa + pb - ptl))
            plap = pv - 0.25 * (pa + pright + pb + pbot)
            acc += (
                w_list[wi] * pv
                + w_list[wi + 1] * pa
                + w_list[wi + 2] * pb
                + w_list[wi + 3] * ptl
                + w_list[wi + 4] * ptr
                + w_list[wi + 5] * (pv - pmed)
                + w_list[wi + 6] * pright
                + w_list[wi + 7] * pbot
                + w_list[wi + 8] * plap
            )
            wi += 9
            if p == step - 1:
                prev_err = abs(pv - pmed)
        else:
            acc += w_list[wi] * pv + w_list[wi + 1] * pa + w_list[wi + 2] * pb
            wi += 3
            if p == step - 1:
                mn_p = pa if pa < pb else pb
                mx_p = pa if pa > pb else pb
                pmed = mn_p if ptl >= mx_p else (mx_p if ptl <= mn_p else (pa + pb - ptl))
                prev_err = abs(pv - pmed)
    return acc, gmag, prev_err


def _encode_4bit_syms_and_ctxs(q4: np.ndarray, model: Lossless4BitModel) -> tuple[np.ndarray, np.ndarray]:
    c, h, w = q4.shape
    n_pix = h * w
    syms = np.empty(c * n_pix, dtype=np.int32)
    ctxs = np.empty(c * n_pix, dtype=np.int32)
    for step in range(c):
        X, y, gmag, perr = _extract_step_matrix(
            [q4], model.channel_order, step, model.extended_spatial, model.rich_features
        )
        w_q = model.predictors[step]
        preds = np.clip(np.round(X @ w_q), 0, 15).astype(np.int32)
        s_step = (y.astype(np.int32) - preds) & 15
        c_step = _compute_step_ctx_ids(
            s_step.reshape(h, w), gmag.reshape(h, w), perr.reshape(h, w), step, model
        ).reshape(-1)
        syms[step * n_pix : (step + 1) * n_pix] = s_step
        ctxs[step * n_pix : (step + 1) * n_pix] = c_step
    return syms, ctxs


def compress_4bit_model(
    q4: np.ndarray,
    model: Lossless4BitModel,
    *,
    extended_spatial: bool | None = None,
) -> bytes:
    """Losslessly compress quantized 4-bit (C, H, W) latent using a Lossless4BitModel."""
    if extended_spatial is not None and extended_spatial != model.extended_spatial:
        # Backward compat with callers passing extended_spatial explicitly
        model = Lossless4BitModel(
            channel_order=model.channel_order,
            predictors=model.predictors,
            ctx_freqs=model.ctx_freqs,
            n_grad_bins=model.n_grad_bins,
            use_prev_err_ctx=model.use_prev_err_ctx,
            mode_id=model.mode_id,
            extended_spatial=extended_spatial,
            rich_features=model.rich_features,
            ctx_type=model.ctx_type,
            n_err_bins=model.n_err_bins,
            gammas=model.gammas,
            temp_ctx_freqs=model.temp_ctx_freqs,
            adapt_blend=model.adapt_blend,
        )

    c, h, w = q4.shape
    n_pix = h * w
    syms, ctxs = _encode_4bit_syms_and_ctxs(q4, model)
    hdr = LL4_MAGIC + struct.pack(">BBBB", model.mode_id, c, h, w)

    if model.mode_id == LL4_MODE_GEN4_TEMP:
        tf = model.temp_ctx_freqs
        if tf is None:
            tf = _build_temp_ctx_freqs(model.ctx_freqs, model.gammas)
        n_g = tf.shape[0]
        n_ctx = model.ctx_freqs.shape[0]
        # Pack per-channel gamma choice (2 bits each, 4 channels = 1 byte)
        log2_p = np.log2(np.maximum(tf.astype(np.float64) / float(RANS_PROB_SCALE), 1e-9))
        gamma_idxs = []
        merged_freqs = np.empty_like(model.ctx_freqs)
        gamma_byte = 0
        # Shift ctx indices into a per-channel temperature-selected merged table
        # Note: ctxs are partitioned strictly by step (each step uses a disjoint slice of ctxs!)
        step_ctxs = n_ctx // c
        for step in range(c):
            ss = syms[step * n_pix : (step + 1) * n_pix]
            cs = ctxs[step * n_pix : (step + 1) * n_pix]
            best_g = 0
            best_bits = float("inf")
            for gi in range(n_g):
                bits = -float(np.sum(log2_p[gi, cs, ss]))
                if bits < best_bits:
                    best_bits = bits
                    best_g = gi
            gamma_idxs.append(best_g)
            gamma_byte |= (best_g & 0x03) << (step * 2)
            merged_freqs[step * step_ctxs : (step + 1) * step_ctxs] = tf[best_g, step * step_ctxs : (step + 1) * step_ctxs]
        return hdr + bytes([gamma_byte]) + _multi_ctx_rans_encode(syms, ctxs, merged_freqs)

    if model.mode_id == LL4_MODE_GEN4_ADAPT:
        n_ctx = model.ctx_freqs.shape[0]
        p_u8 = np.full(n_ctx, 128, dtype=np.uint8)
        abs_syms = np.minimum(syms, 16 - syms).astype(np.float64)
        for ci in range(n_ctx):
            m = ctxs == ci
            if np.any(m):
                mean_abs = float(np.mean(abs_syms[m]))
                p = mean_abs / (1.0 + mean_abs) if mean_abs > 0.0 else 0.01
                p_u8[ci] = int(np.clip(round(p * 255.0), 3, 250))
        adapt_freqs = _build_adapt_ctx_freqs(p_u8, model.ctx_freqs, model.adapt_blend)
        return hdr + p_u8.tobytes() + _multi_ctx_rans_encode(syms, ctxs, adapt_freqs)

    return hdr + _multi_ctx_rans_encode(syms, ctxs, model.ctx_freqs)


def decompress_4bit_model(
    payload: bytes,
    model: Lossless4BitModel,
    *,
    extended_spatial: bool | None = None,
) -> np.ndarray:
    """Exact bit-for-bit inverse of ``compress_4bit_model``."""
    if payload[:2] != LL4_MAGIC or payload[2] != model.mode_id:
        raise ValueError(f"Invalid LL4 model header (got {payload[2] if len(payload) > 2 else None}, expected {model.mode_id})")
    ext_sp = model.extended_spatial if extended_spatial is None else extended_spatial
    rich = model.rich_features
    c, h, w = struct.unpack(">BBB", payload[3:6])
    pos = 6

    if model.mode_id == LL4_MODE_GEN4_TEMP:
        tf = model.temp_ctx_freqs
        if tf is None:
            tf = _build_temp_ctx_freqs(model.ctx_freqs, model.gammas)
        gamma_byte = payload[pos]
        pos += 1
        step_ctxs = model.ctx_freqs.shape[0] // c
        freqs = np.empty_like(model.ctx_freqs)
        for step in range(c):
            gi = (gamma_byte >> (step * 2)) & 0x03
            freqs[step * step_ctxs : (step + 1) * step_ctxs] = tf[gi, step * step_ctxs : (step + 1) * step_ctxs]
    elif model.mode_id == LL4_MODE_GEN4_ADAPT:
        n_ctx = model.ctx_freqs.shape[0]
        p_u8 = np.frombuffer(payload[pos : pos + n_ctx], dtype=np.uint8)
        pos += n_ctx
        freqs = _build_adapt_ctx_freqs(p_u8, model.ctx_freqs, model.adapt_blend)
    else:
        freqs = model.ctx_freqs

    dec = _MultiCtxRansDecoder(payload[pos:], freqs)
    q_ord = [[[0] * w for _ in range(h)] for _ in range(c)]
    for step in range(c):
        w_list = model.predictors[step].tolist()
        pl = q_ord[step]
        err_row_prev = [0] * w
        for y in range(h):
            err_row_cur = [0] * w
            err_left = 0
            for x in range(w):
                acc, gmag, prev_err = _features_dot_pixel(q_ord, step, y, x, h, w, w_list, ext_sp, rich)
                # Match np.round (round-to-even) exactly!
                pred = int(round(acc))
                if pred < 0:
                    pred = 0
                elif pred > 15:
                    pred = 15
                err_mag = err_left + err_row_prev[x]
                ci = _ctx_index_pixel(step, gmag, err_mag, prev_err, model)
                sym = dec.read(ci)
                pl[y][x] = (pred + sym) & 15
                aerr = sym if sym <= 8 else 16 - sym
                err_left = aerr
                err_row_cur[x] = aerr
            err_row_prev = err_row_cur
    dec.finish()
    out = np.empty((c, h, w), dtype=np.uint8)
    for step, orig_ch in enumerate(model.channel_order):
        out[orig_ch] = np.asarray(q_ord[step], dtype=np.uint8)
    return out


# ---------------------------------------------------------------------------
# Track 2: Budgeted Full-Res KLT + 2D-DCT + Multi-Context Adaptive Laplace rANS
# ---------------------------------------------------------------------------

def fit_klt(latents_nchw: np.ndarray) -> np.ndarray:
    """Fit 4x4 orthogonal cross-channel KLT matrix strictly on training latents."""
    x = np.asarray(latents_nchw, dtype=np.float64)
    c = x.shape[1]
    flat = np.transpose(x, (1, 0, 2, 3)).reshape(c, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    cov = (flat @ flat.T) / max(1, flat.shape[1] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(-eigvals)
    u = eigvecs[:, order].T.astype(np.float32)
    for i in range(c):
        if u[i, np.argmax(np.abs(u[i]))] < 0:
            u[i] = -u[i]
    return u


def _standardize_raw_klt(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel winsorized mean (8 B) + 1 global robust scale (2 B) = 10 B."""
    c = arr.shape[0]
    flat = arr.reshape(c, -1)
    lo = np.percentile(flat, 0.5, axis=1)
    hi = np.percentile(flat, 99.5, axis=1)
    clipped = np.clip(flat, lo[:, None], hi[:, None])
    mu = clipped.mean(axis=1).astype(np.float16)
    centered = clipped - mu.astype(np.float32)[:, None]
    sigma_g = np.float16(max(float(centered.std()), 1e-4))
    normed = (arr - mu.astype(np.float32)[:, None, None]) / max(float(sigma_g), 1e-4)
    return normed.astype(np.float32), mu, np.array([sigma_g], dtype=np.float16)


def _robust_standardize_chw(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel winsorized mean (8 B) + per-channel robust scale (8 B) = 16 B."""
    c = arr.shape[0]
    flat = arr.reshape(c, -1)
    lo = np.percentile(flat, 0.5, axis=1)
    hi = np.percentile(flat, 99.5, axis=1)
    clipped = np.clip(flat, lo[:, None], hi[:, None])
    mu = clipped.mean(axis=1).astype(np.float16)
    sigma = np.maximum(clipped.std(axis=1), 1e-4).astype(np.float16)
    normed = (arr - mu.astype(np.float32)[:, None, None]) / np.maximum(sigma.astype(np.float32), 1e-4)[:, None, None]
    return normed.astype(np.float32), mu, sigma


def _destandardize_stats(normed: np.ndarray, mu: np.ndarray, sigma: np.ndarray, transform_mode: str) -> np.ndarray:
    mu_f = mu.astype(np.float32)
    if transform_mode == "raw_klt":
        sig = max(float(sigma[0]), 1e-4)
        return (normed * sig + mu_f[:, None, None]).astype(np.float32)
    sig_f = np.maximum(sigma.astype(np.float32), 1e-4)
    return (normed * sig_f[:, None, None] + mu_f[:, None, None]).astype(np.float32)


@lru_cache(maxsize=64)
def _radial_r(h: int, w: int) -> np.ndarray:
    u = np.arange(h, dtype=np.float32)[:, None] / max(h, 1)
    v = np.arange(w, dtype=np.float32)[None, :] / max(w, 1)
    return np.hypot(u, v).astype(np.float32)


@lru_cache(maxsize=64)
def _zigzag_order(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    key = (yy + xx) * max(h, w) * 2 + yy
    return np.argsort(key.reshape(-1), kind="mergesort")


@lru_cache(maxsize=128)
def _partition_info(c: int, h: int, w: int, partition_mode: str) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    """Return ``(n_ctx, static_ctx_chw, band4_hw)`` for the given partition mode."""
    r = _radial_r(h, w)
    b4 = np.zeros((h, w), dtype=np.int32)
    b4[(r >= 0.20) & (r < 0.45)] = 1
    b4[(r >= 0.45) & (r < 0.75)] = 2
    b4[r >= 0.75] = 3

    if partition_mode == "4band":
        return 4, np.broadcast_to(b4[None, :, :], (c, h, w)).copy(), b4
    if partition_mode == "8band":
        edges = (0.12, 0.24, 0.36, 0.50, 0.65, 0.82, 1.00)
        b8 = np.zeros((h, w), dtype=np.int32)
        for bi, e in enumerate(edges, start=1):
            b8[r >= e] = bi
        return 8, np.broadcast_to(b8[None, :, :], (c, h, w)).copy(), b4
    if partition_mode == "2ch_4band":
        ctx = np.empty((c, h, w), dtype=np.int32)
        for ch in range(c):
            cg = 0 if ch < (c // 2) else 1
            ctx[ch] = cg * 4 + b4
        return 8, ctx, b4
    if partition_mode == "4ch_4band":
        ctx = np.empty((c, h, w), dtype=np.int32)
        for ch in range(c):
            ctx[ch] = min(ch, 3) * 4 + b4
        return 16, ctx, b4
    if partition_mode in ("4band_prevnz", "4band_parentnz"):
        return 8, None, b4
    raise ValueError(f"Unknown partition_mode: {partition_mode!r}")


@lru_cache(maxsize=2048)
def _zero_inflated_laplace_freqs(q_p_u8: int, zero_boost_q100: int, max_abs: int = LAPLACE_MAX_ABS) -> np.ndarray:
    """Discrete-Laplace frequencies with zero-bin inflation and escape symbol."""
    p = float(np.clip(q_p_u8 / 255.0, 0.005, 0.99))
    zb = max(0.25, zero_boost_q100 / 100.0)
    num_in_range = 2 * max_abs + 1
    probs = np.empty(num_in_range + 1, dtype=np.float64)
    k = np.arange(-max_abs, max_abs + 1, dtype=np.float64)
    probs[:num_in_range] = np.power(p, np.abs(k))
    probs[max_abs] *= zb
    tail_mass = 2.0 * (p ** (max_abs + 1)) / max(1.0 - p, 1e-6)
    probs[num_in_range] = max(tail_mass, 1e-3 * float(probs[:num_in_range].sum()))
    return quantize_pmf(probs, total=RANS_PROB_SCALE)


def _quantize_coeffs_dz(coeffs: np.ndarray, step_map: np.ndarray, dead_zone: float) -> np.ndarray:
    scaled = coeffs / step_map
    if dead_zone <= 0.5001:
        return np.round(scaled).astype(np.int32)
    az = np.abs(scaled)
    q = np.where(az < dead_zone, 0.0, np.sign(scaled) * np.floor(az - dead_zone + 1.0))
    return q.astype(np.int32)


def _dequantize_coeffs_dz(q: np.ndarray, step_map: np.ndarray, dead_zone: float, deq_bias: float) -> np.ndarray:
    if dead_zone <= 0.5001 or deq_bias == 0.0:
        return (q.astype(np.float32) * step_map).astype(np.float32)
    qf = q.astype(np.float32)
    rec = np.where(q == 0, 0.0, qf + np.sign(qf) * float(deq_bias))
    return (rec * step_map).astype(np.float32)


def _build_adaptive_ctxs(q_int: np.ndarray, partition_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Build flattened ``(vals, ctxs)`` in causal radial-zigzag order for adaptive modes."""
    c, h, w = q_int.shape
    _, _, b4 = _partition_info(c, h, w, partition_mode)
    order = _zigzag_order(h, w)
    bflat = b4.reshape(-1)[order]
    n_pix = h * w
    vals = np.empty(c * n_pix, dtype=np.int32)
    ctxs = np.empty(c * n_pix, dtype=np.int32)
    if partition_mode == "4band_prevnz":
        for ch in range(c):
            qf = q_int[ch].reshape(-1)[order]
            prev_nz = np.zeros(n_pix, dtype=np.int32)
            prev_nz[1:] = (qf[:-1] != 0).astype(np.int32)
            vals[ch * n_pix : (ch + 1) * n_pix] = qf
            ctxs[ch * n_pix : (ch + 1) * n_pix] = bflat * 2 + prev_nz
    else:
        # 4band_parentnz: parent of (u, v) is (u // 2, v // 2) (0 for (0,0))
        yy, xx = np.mgrid[0:h, 0:w]
        py = (yy >> 1).reshape(-1)[order]
        px = (xx >> 1).reshape(-1)[order]
        is_dc = ((yy == 0) & (xx == 0)).reshape(-1)[order]
        for ch in range(c):
            plane = q_int[ch]
            qf = plane.reshape(-1)[order]
            par_nz = (plane[py, px] != 0).astype(np.int32)
            par_nz[is_dc] = 0
            vals[ch * n_pix : (ch + 1) * n_pix] = qf
            ctxs[ch * n_pix : (ch + 1) * n_pix] = bflat * 2 + par_nz
    return vals, ctxs


def _encode_multictx_laplace_rans(
    q_int: np.ndarray,
    partition_mode: str,
    zero_boost: float,
    max_abs: int = LAPLACE_MAX_ABS,
) -> bytes:
    """Single-stream multi-context adaptive zero-inflated discrete-Laplace rANS."""
    c, h, w = q_int.shape
    n_ctx, static_ctx, _ = _partition_info(c, h, w, partition_mode)
    zb_q = int(round(float(zero_boost) * 100.0))

    if static_ctx is not None:
        all_vals = q_int.reshape(-1)
        all_ctxs = static_ctx.reshape(-1)
    else:
        all_vals, all_ctxs = _build_adaptive_ctxs(q_int, partition_mode)

    # Determine active contexts (bit k = 1 iff context k contains at least one nonzero)
    active_mask = 0
    active_p_u8: list[int] = []
    ctx_freqs = np.zeros((n_ctx, 2 * max_abs + 2), dtype=np.int32)
    keep = np.zeros(all_vals.size, dtype=bool)
    for k in range(n_ctx):
        mk = all_ctxs == k
        if np.any(all_vals[mk] != 0):
            active_mask |= (1 << k)
            p_raw = fit_laplace_p(all_vals[mk])
            q_p = int(np.clip(round(p_raw * 255.0), 1, 254))
            active_p_u8.append(q_p)
            ctx_freqs[k] = _zero_inflated_laplace_freqs(q_p, zb_q, max_abs=max_abs)
            keep |= mk

    mask_bytes = struct.pack(">B", active_mask) if n_ctx <= 8 else struct.pack(">H", active_mask)
    p_bytes = bytes(active_p_u8)

    if active_mask == 0:
        return mask_bytes + p_bytes + struct.pack(">H", 0)

    vals_act = all_vals[keep]
    ctxs_act = all_ctxs[keep]
    escape_sym = 2 * max_abs + 1
    in_range = (vals_act >= -max_abs) & (vals_act <= max_abs)
    syms = np.where(in_range, vals_act + max_abs, escape_sym).astype(np.int32)
    rans_bytes = _multi_ctx_rans_encode(syms, ctxs_act, ctx_freqs)
    esc_vals = vals_act[~in_range].tolist()
    esc_bytes = _encode_signed_varints(esc_vals) if esc_vals else b""
    return mask_bytes + p_bytes + struct.pack(">H", len(rans_bytes)) + rans_bytes + esc_bytes


def _decode_multictx_laplace_rans(
    data: bytes,
    c: int,
    h: int,
    w: int,
    partition_mode: str,
    zero_boost: float,
    max_abs: int = LAPLACE_MAX_ABS,
) -> np.ndarray:
    n_ctx, static_ctx, _ = _partition_info(c, h, w, partition_mode)
    zb_q = int(round(float(zero_boost) * 100.0))
    pos = 0
    if n_ctx <= 8:
        (active_mask,) = struct.unpack(">B", data[pos : pos + 1])
        pos += 1
    else:
        (active_mask,) = struct.unpack(">H", data[pos : pos + 2])
        pos += 2

    ctx_freqs = np.zeros((n_ctx, 2 * max_abs + 2), dtype=np.int32)
    active_flags = [(active_mask >> k) & 1 for k in range(n_ctx)]
    for k in range(n_ctx):
        if active_flags[k]:
            q_p = data[pos]
            pos += 1
            ctx_freqs[k] = _zero_inflated_laplace_freqs(q_p, zb_q, max_abs=max_abs)

    (rans_len,) = struct.unpack(">H", data[pos : pos + 2])
    pos += 2
    if active_mask == 0:
        if rans_len != 0 or pos != len(data):
            raise ValueError("Non-empty payload for all-zero active_mask")
        return np.zeros((c, h, w), dtype=np.int32)

    rans_bytes = data[pos : pos + rans_len]
    esc_bytes = data[pos + rans_len :]
    escape_sym = 2 * max_abs + 1

    if static_ctx is not None:
        all_ctxs = static_ctx.reshape(-1)
        keep = np.zeros(all_ctxs.size, dtype=bool)
        for k in range(n_ctx):
            if active_flags[k]:
                keep |= (all_ctxs == k)
        syms = _multi_ctx_rans_decode_batch(rans_bytes, all_ctxs[keep], ctx_freqs)
        vals = syms - max_abs
        esc_idx = np.flatnonzero(syms == escape_sym)
        if esc_idx.size > 0:
            vals[esc_idx] = np.asarray(_decode_signed_varints(esc_bytes, int(esc_idx.size)), dtype=np.int32)
        elif esc_bytes:
            raise ValueError("Unexpected escape bytes with no escape symbols")
        out_flat = np.zeros(c * h * w, dtype=np.int32)
        out_flat[keep] = vals
        return out_flat.reshape(c, h, w)

    # Adaptive causal decode in exact radial-zigzag order
    _, _, b4 = _partition_info(c, h, w, partition_mode)
    order = _zigzag_order(h, w)
    order_l = order.tolist()
    bflat_l = b4.reshape(-1)[order].tolist()
    n_pix = h * w
    dec = _MultiCtxRansDecoder(rans_bytes, ctx_freqs)
    esc_positions: list[tuple[int, int]] = []
    out = np.zeros((c, h, w), dtype=np.int32)

    if partition_mode == "4band_prevnz":
        for ch in range(c):
            plane_flat = out[ch].reshape(-1)
            prev_nz = 0
            for idx in range(n_pix):
                k = bflat_l[idx] * 2 + prev_nz
                if not active_flags[k]:
                    prev_nz = 0
                    continue
                s = dec.read(k)
                if s == escape_sym:
                    esc_positions.append((ch, order_l[idx]))
                    prev_nz = 1
                else:
                    v = s - max_abs
                    plane_flat[order_l[idx]] = v
                    prev_nz = 1 if v != 0 else 0
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        py_l = (yy >> 1).reshape(-1)[order].tolist()
        px_l = (xx >> 1).reshape(-1)[order].tolist()
        dc_l = ((yy == 0) & (xx == 0)).reshape(-1)[order].tolist()
        for ch in range(c):
            plane = out[ch]
            plane_flat = plane.reshape(-1)
            for idx in range(n_pix):
                if dc_l[idx]:
                    par_nz = 0
                else:
                    par_nz = 1 if plane[py_l[idx], px_l[idx]] != 0 else 0
                k = bflat_l[idx] * 2 + par_nz
                if not active_flags[k]:
                    continue
                s = dec.read(k)
                if s == escape_sym:
                    esc_positions.append((ch, order_l[idx]))
                    plane_flat[order_l[idx]] = 1  # nonzero sentinel for children; overwritten by esc_val
                else:
                    plane_flat[order_l[idx]] = s - max_abs

    dec.finish()
    if esc_positions:
        esc_vals = _decode_signed_varints(esc_bytes, len(esc_positions))
        for (ch, fidx), ev in zip(esc_positions, esc_vals):
            out[ch].reshape(-1)[fidx] = ev
    elif esc_bytes:
        raise ValueError("Unexpected escape bytes with no escape symbols")
    return out


@dataclass
class HlRansConfig:
    klt: np.ndarray
    transform_mode: str = "std_klt"      # "std_klt" (16B stats) | "raw_klt" (10B stats)
    partition_mode: str = "4band"        # "4band"|"8band"|"2ch_4band"|"4ch_4band"|"4band_prevnz"|"4band_parentnz"
    freq_slope: float = 0.5
    dc_weight: float = 0.5
    ch_weights: np.ndarray = field(default_factory=lambda: np.ones(4, dtype=np.float32))
    dead_zone: float = 0.50
    deq_bias: float = 0.0
    zero_boost: float = 1.0

    def __post_init__(self) -> None:
        self.klt = np.asarray(self.klt, dtype=np.float32)
        self.ch_weights = np.asarray(self.ch_weights, dtype=np.float32)


# Frozen HL Round-2 winning configs (fit strictly on disjoint hl_train)
FROZEN_HL_CONFIG = HlRansConfig(
    klt=np.array([
        [ 0.50543743,  0.76969111, -0.28718585, -0.26388046],
        [ 0.66240972, -0.05965497,  0.48131284,  0.57095760],
        [-0.46902895,  0.57157385,  0.67226040,  0.03716387],
        [-0.29284498,  0.27806520, -0.48366123,  0.77652645],
    ], dtype=np.float32),
    transform_mode="raw_klt",
    partition_mode="4ch_4band",
    freq_slope=0.0,
    dc_weight=0.5,
    ch_weights=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
    dead_zone=0.65,
    deq_bias=0.075,
    zero_boost=1.35,
)

_FROZEN_GEN4_CTX_FREQS = np.array([
    [1337, 690, 296, 145, 59, 27, 7, 3, 2, 3, 6, 20, 57, 138, 378, 928],
    [1119, 691, 364, 178, 74, 29, 11, 5, 1, 2, 7, 21, 61, 172, 426, 935],
    [900, 698, 444, 236, 104, 43, 15, 5, 2, 3, 11, 32, 86, 217, 476, 824],
    [722, 644, 486, 305, 163, 71, 29, 9, 6, 9, 25, 58, 142, 288, 481, 658],
    [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256],
    [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256],
    [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256],
    [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256],
    [1941, 858, 145, 30, 11, 5, 1, 1, 1, 2, 3, 3, 18, 49, 181, 847],
    [1431, 847, 290, 93, 43, 14, 11, 2, 1, 2, 4, 10, 42, 104, 326, 876],
    [1668, 857, 219, 56, 20, 7, 2, 1, 1, 1, 1, 4, 22, 72, 255, 910],
    [1267, 834, 336, 124, 46, 16, 5, 2, 2, 2, 4, 12, 41, 134, 374, 897],
    [1250, 838, 347, 126, 39, 14, 4, 2, 1, 1, 4, 14, 47, 146, 391, 872],
    [1041, 804, 423, 187, 73, 26, 8, 3, 2, 2, 5, 18, 63, 187, 443, 811],
    [805, 730, 493, 269, 113, 46, 14, 5, 3, 2, 10, 39, 110, 266, 483, 708],
    [765, 688, 511, 294, 130, 59, 18, 8, 3, 5, 14, 42, 121, 271, 477, 690],
    [1840, 1114, 232, 47, 15, 3, 2, 1, 1, 1, 4, 6, 16, 57, 147, 610],
    [1353, 951, 325, 89, 28, 12, 2, 1, 1, 5, 5, 18, 46, 134, 333, 793],
    [1538, 1145, 302, 69, 18, 6, 2, 2, 1, 1, 2, 11, 28, 74, 213, 684],
    [1223, 927, 358, 109, 30, 11, 2, 1, 2, 2, 7, 23, 55, 154, 373, 819],
    [1208, 1005, 415, 130, 41, 11, 4, 1, 2, 1, 5, 19, 55, 141, 337, 721],
    [1042, 830, 414, 152, 55, 15, 3, 2, 1, 4, 12, 33, 85, 208, 452, 788],
    [803, 735, 500, 240, 98, 31, 10, 4, 3, 7, 22, 60, 135, 278, 482, 688],
    [774, 686, 447, 228, 105, 37, 12, 4, 5, 12, 28, 73, 157, 316, 508, 704],
    [2023, 744, 180, 43, 13, 2, 1, 2, 2, 1, 1, 3, 13, 46, 171, 851],
    [1261, 848, 354, 128, 41, 17, 5, 2, 2, 3, 6, 19, 44, 146, 365, 855],
    [1580, 874, 257, 71, 19, 6, 1, 2, 1, 1, 2, 6, 21, 68, 257, 930],
    [1167, 856, 408, 138, 45, 14, 7, 1, 2, 2, 4, 15, 47, 145, 389, 856],
    [1241, 855, 372, 129, 39, 13, 3, 2, 1, 2, 3, 14, 46, 130, 364, 882],
    [998, 812, 430, 187, 68, 21, 6, 2, 2, 2, 6, 22, 76, 196, 446, 822],
    [862, 722, 451, 231, 99, 36, 9, 4, 3, 1, 9, 39, 110, 256, 523, 741],
    [791, 683, 467, 244, 113, 47, 17, 4, 2, 6, 15, 50, 128, 292, 504, 733],
], dtype=np.int32)

_FROZEN_GEN4_GAMMAS = (0.65, 0.85, 1.0, 1.35)

FROZEN_LOSSLESS_4BIT_MODEL = Lossless4BitModel(
    channel_order=(3, 0, 2, 1),
    predictors=[
        np.array([1.1953125, 0.09375, 0.1171875, 0.08203125, 0.1015625, 0.19921875, 0.17578125, 0.0703125], dtype=np.float64),
        np.array([1.58984375, 0.18359375, 0.1328125, 0.08203125, 0.125, 0.1171875, 0.09765625, 0.12109375, 0.19140625, -0.1484375, -0.046875, -0.00390625, -0.04296875, -0.0078125, 0.01171875, -0.04296875, 0.25], dtype=np.float64),
        np.array([0.8984375, 0.09765625, 0.0859375, 0.11328125, 0.13671875, 0.15234375, 0.15625, 0.15625, 0.17578125, -0.07421875, -0.10546875, -0.01171875, -0.05859375, -0.01953125, 0.08203125, 0.0078125, 0.19921875, -0.015625, 0.0546875, 0.0078125, 0.01171875, -0.01953125, -0.01171875, -0.03125, -0.015625, -0.01953125], dtype=np.float64),
        np.array([2.1875, 0.0859375, 0.0625, 0.1015625, 0.09765625, 0.109375, 0.1171875, 0.20703125, 0.046875, -0.03515625, -0.0859375, 0.03515625, 0.01953125, -0.015625, -0.1015625, -0.00390625, 0.1015625, 0.03515625, 0.015625, 0.07421875, -0.06640625, -0.00390625, -0.01171875, 0.0390625, 0.0234375, -0.00390625, -0.1015625, 0.00390625, 0.01953125, 0.046875, 0.0, -0.0078125, 0.046875, -0.078125, -0.09765625], dtype=np.float64),
    ],
    ctx_freqs=_FROZEN_GEN4_CTX_FREQS,
    n_grad_bins=3,
    use_prev_err_ctx=True,
    mode_id=LL4_MODE_GEN4_TEMP,
    extended_spatial=True,
    rich_features=True,
    ctx_type="err",
    n_err_bins=4,
    gammas=_FROZEN_GEN4_GAMMAS,
    temp_ctx_freqs=_build_temp_ctx_freqs(_FROZEN_GEN4_CTX_FREQS, _FROZEN_GEN4_GAMMAS),
    adapt_blend=0.0,
)


def _weight_map_chw(c: int, h: int, w: int, cfg: HlRansConfig) -> np.ndarray:
    r = _radial_r(h, w)
    weights = (1.0 + float(cfg.freq_slope) * r).astype(np.float32)
    weights[0, 0] = float(cfg.dc_weight)
    return (cfg.ch_weights[:c, None, None] * weights[None, :, :]).astype(np.float32)


def compress_latent_hl_rans(
    latent_chw: np.ndarray,
    budget_bytes: int,
    *,
    cfg: HlRansConfig | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Compress full-res SD-VAE latent (C, H, W) strictly into ``budget_bytes``."""
    if cfg is None:
        cfg = FROZEN_HL_CONFIG
    arr = np.asarray(latent_chw, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    c, h, w = arr.shape
    if cfg.transform_mode == "raw_klt":
        normed, mu, sigma = _standardize_raw_klt(arr)
    else:
        normed, mu, sigma = _robust_standardize_chw(arr)

    klt_arr = np.einsum("ij,jhw->ihw", cfg.klt[:c, :c], normed)
    coeffs = np.stack([dctn(klt_arr[ch], type=2, norm="ortho") for ch in range(c)], axis=0).astype(np.float32)
    w_map = _weight_map_chw(c, h, w, cfg)
    stats_bytes = mu.tobytes() + sigma.tobytes()

    def _try_step(step: float) -> tuple[bytes, np.ndarray, float]:
        step_f16 = np.float16(max(step, 1e-4))
        s_used = float(step_f16)
        smap = np.maximum(s_used * w_map, 1e-5)
        q = _quantize_coeffs_dz(coeffs, smap, cfg.dead_zone)
        body = _encode_multictx_laplace_rans(q, cfg.partition_mode, cfg.zero_boost)
        hdr = VL_MAGIC + struct.pack(">BBBB2s", MODE_HL_RANS, c, h, w, step_f16.tobytes())
        return hdr + stats_bytes + body, q, s_used

    lo_s = 0.0005
    hi_s = 25.0
    best_payload: bytes | None = None
    best_q: np.ndarray | None = None
    best_step = hi_s

    for _ in range(5):
        cand, q_c, s_c = _try_step(hi_s)
        if len(cand) <= budget_bytes:
            best_payload, best_q, best_step = cand, q_c, s_c
            break
        hi_s *= 3.0

    if best_payload is None:
        # Ultra-sparse DC-only fallback guaranteed to fit tiny budgets
        q_zero = np.zeros_like(coeffs, dtype=np.int32)
        q_zero[:, 0, 0] = np.round(coeffs[:, 0, 0] / max(hi_s, 1.0)).astype(np.int32)
        body = _encode_multictx_laplace_rans(q_zero, cfg.partition_mode, cfg.zero_boost)
        hdr = VL_MAGIC + struct.pack(">BBBB2s", MODE_HL_RANS, c, h, w, np.float16(max(hi_s, 1.0)).tobytes())
        best_payload, best_q, best_step = hdr + stats_bytes + body, q_zero, float(np.float16(max(hi_s, 1.0)))
        if len(best_payload) > budget_bytes:
            raise ValueError(f"HL-rANS cannot fit budget {budget_bytes} B (min={len(best_payload)} B)")
    else:
        cand_lo, q_lo, s_lo = _try_step(lo_s)
        if len(cand_lo) <= budget_bytes:
            best_payload, best_q, best_step = cand_lo, q_lo, s_lo
        else:
            for _ in range(16):
                mid = math.sqrt(lo_s * hi_s)
                cand, q_m, s_m = _try_step(mid)
                if len(cand) <= budget_bytes:
                    best_payload, best_q, best_step = cand, q_m, s_m
                    hi_s = mid
                else:
                    lo_s = mid

    nnz = int(np.count_nonzero(best_q))
    return best_payload, {
        "mode": "hl_rans",
        "latent_hw": (h, w),
        "orig_hw": (h, w),
        "stored_bytes": len(best_payload),
        "step": best_step,
        "nnz_coeffs": nnz,
        "sparsity": 1.0 - nnz / float(best_q.size),
    }


def decompress_latent_hl_rans(
    payload: bytes,
    *,
    cfg: HlRansConfig | None = None,
) -> np.ndarray:
    """Decode ``MODE_HL_RANS`` bytes back into ``(C, H, W)`` float32 latent."""
    if cfg is None:
        cfg = FROZEN_HL_CONFIG
    if len(payload) < 8 or payload[:2] != VL_MAGIC or payload[2] != MODE_HL_RANS:
        raise ValueError("Invalid HL-rANS payload header")
    c, h, w, step_b = struct.unpack(">BBB2s", payload[3:8])
    step = float(np.frombuffer(step_b, dtype=np.float16)[0])
    pos = 8
    mu_b = c * 2
    sig_b = 2 if cfg.transform_mode == "raw_klt" else c * 2
    mu = np.frombuffer(payload[pos : pos + mu_b], dtype=np.float16)
    pos += mu_b
    sigma = np.frombuffer(payload[pos : pos + sig_b], dtype=np.float16)
    pos += sig_b

    q = _decode_multictx_laplace_rans(payload[pos:], c, h, w, cfg.partition_mode, cfg.zero_boost)
    w_map = _weight_map_chw(c, h, w, cfg)
    smap = np.maximum(step * w_map, 1e-5)
    coeffs_rec = _dequantize_coeffs_dz(q, smap, cfg.dead_zone, cfg.deq_bias)
    klt_rec = np.stack([idctn(coeffs_rec[ch], type=2, norm="ortho") for ch in range(c)], axis=0).astype(np.float32)
    normed = np.einsum("ji,jhw->ihw", cfg.klt[:c, :c], klt_rec)
    return _destandardize_stats(normed, mu, sigma, cfg.transform_mode)


# ---------------------------------------------------------------------------
# Track 3: Cross-Frame Spatio-Temporal Reference Bank + Tile-Skip Residual
# ---------------------------------------------------------------------------

def compress_temporal_latent_delta(
    lat_cur: np.ndarray,
    lat_ref: np.ndarray,
    budget_bytes: int,
    *,
    slot_id: int = 0,
    tile_size: int = 8,
    dup_mse_thresh: float = 0.05,
    allow_keyframe_fallback: bool = True,
    cfg: HlRansConfig | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Compress ``lat_cur`` conditioned on ``lat_ref`` strictly inside ``budget_bytes``."""
    if cfg is None:
        cfg = FROZEN_HL_CONFIG
    cur = np.asarray(lat_cur, dtype=np.float32)
    ref = np.asarray(lat_ref, dtype=np.float32)
    if cur.ndim == 4:
        cur = cur[0]
    if ref.ndim == 4:
        ref = ref[0]
    c, h, w = cur.shape
    diff = cur - ref
    mse = float(np.mean(diff * diff))
    if mse <= dup_mse_thresh:
        pkt = TD_MAGIC_DUP + struct.pack(">B", int(slot_id) & 0xFF)
        return pkt, {"frame_type": "dup", "mse": mse, "stored_bytes": len(pkt), "n_active_tiles": 0}

    th = h // tile_size
    tw = w // tile_size
    n_tiles = th * tw
    mask_bytes = (n_tiles + 7) // 8

    tile_energies = np.empty(n_tiles, dtype=np.float32)
    for ty in range(th):
        for tx in range(tw):
            patch = diff[:, ty * tile_size : (ty + 1) * tile_size, tx * tile_size : (tx + 1) * tile_size]
            tile_energies[ty * tw + tx] = float(np.mean(patch * patch))
    mean_e = max(float(tile_energies.mean()), 1e-6)
    active_ids = [i for i in range(n_tiles) if tile_energies[i] > 0.25 * mean_e]
    if 0 < len(active_ids) <= int(0.65 * n_tiles) and (h % tile_size == 0) and (w % tile_size == 0):
        mask = np.zeros(n_tiles, dtype=np.uint8)
        mask[active_ids] = 1
        mask_packed = np.packbits(mask, bitorder="big").tobytes()
        patches = [
            diff[:, (tid // tw) * tile_size : (tid // tw + 1) * tile_size, (tid % tw) * tile_size : (tid % tw + 1) * tile_size]
            for tid in active_ids
        ]
        packed_diff = np.concatenate(patches, axis=2)
        hdr_len = 7 + mask_bytes
        sub_budget = budget_bytes - hdr_len
        if sub_budget >= 48:
            try:
                res_pl, _ = compress_latent_hl_rans(packed_diff, sub_budget, cfg=cfg)
                hdr = TD_MAGIC_TILE + struct.pack(">BBBBB", int(slot_id) & 0xFF, c, h, w, tile_size)
                pkt = hdr + mask_packed + res_pl
                if len(pkt) <= budget_bytes:
                    # Only keep tile delta if it actually lowers MSE vs keeping ref!
                    rec = decompress_temporal_latent_delta(pkt, ref, cfg=cfg)
                    rec_mse = float(np.mean((cur - rec) ** 2))
                    if rec_mse < mse:
                        return pkt, {
                            "frame_type": "tile_delta",
                            "mse": rec_mse,
                            "n_active_tiles": len(active_ids),
                            "stored_bytes": len(pkt),
                        }
            except ValueError:
                pass

    if not allow_keyframe_fallback:
        pkt = TD_MAGIC_DUP + struct.pack(">B", int(slot_id) & 0xFF)
        return pkt, {"frame_type": "dup", "mse": mse, "stored_bytes": len(pkt), "n_active_tiles": 0}

    kf_pl, _ = compress_latent_hl_rans(cur, budget_bytes - 2, cfg=cfg)
    pkt = TD_MAGIC_KEY + kf_pl
    if len(pkt) > budget_bytes:
        raise ValueError(f"Temporal keyframe exceeded budget: {len(pkt)} > {budget_bytes}")
    return pkt, {"frame_type": "keyframe", "mse": mse, "n_active_tiles": n_tiles, "stored_bytes": len(pkt)}


def decompress_temporal_latent_delta(
    payload: bytes,
    lat_ref: np.ndarray | None = None,
    *,
    cfg: HlRansConfig | None = None,
) -> np.ndarray:
    magic = payload[:2]
    if magic == TD_MAGIC_DUP:
        if lat_ref is None:
            raise ValueError("dup packet requires lat_ref")
        return np.asarray(lat_ref, dtype=np.float32).copy()
    if magic == TD_MAGIC_KEY:
        return decompress_latent_hl_rans(payload[2:], cfg=cfg)
    if magic == TD_MAGIC_TILE:
        if lat_ref is None:
            raise ValueError("tile_delta packet requires lat_ref")
        _slot, c, h, w, ts = struct.unpack(">BBBBB", payload[2:7])
        th, tw = h // ts, w // ts
        n_tiles = th * tw
        mask_bytes = (n_tiles + 7) // 8
        mask_bits = np.unpackbits(np.frombuffer(payload[7 : 7 + mask_bytes], dtype=np.uint8), bitorder="big")[:n_tiles]
        active_ids = np.flatnonzero(mask_bits == 1).tolist()
        diff_packed = decompress_latent_hl_rans(payload[7 + mask_bytes :], cfg=cfg)
        out = np.asarray(lat_ref, dtype=np.float32).copy()
        if out.ndim == 4:
            out = out[0]
        for k, tid in enumerate(active_ids):
            ty, tx = tid // tw, tid % tw
            out[:, ty * ts : (ty + 1) * ts, tx * ts : (tx + 1) * ts] += diff_packed[:, :, k * ts : (k + 1) * ts]
        return out
    raise ValueError(f"Unknown temporal delta magic: {magic!r}")


def _detect_latent_keyframes(latents_tchw: np.ndarray, sim_threshold: float = 0.90) -> list[int]:
    kf_idx: list[int] = []
    kf_vecs: list[np.ndarray] = []
    for t in range(latents_tchw.shape[0]):
        v = latents_tchw[t].reshape(-1).astype(np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-6)
        if not kf_vecs:
            kf_idx.append(t)
            kf_vecs.append(v)
            continue
        if max(float(np.dot(v, kv)) for kv in kf_vecs) < sim_threshold:
            kf_idx.append(t)
            kf_vecs.append(v)
    return kf_idx


def compress_temporal_latent_stream(
    latents_tchw: np.ndarray,
    total_budget_bytes: int,
    *,
    sim_threshold: float = 0.90,
    dup_mse_thresh: float = 0.05,
    kf_indices: list[int] | None = None,
    tile_size: int = 8,
    cfg: HlRansConfig | None = None,
) -> tuple[list[bytes], dict[str, Any]]:
    """Compress a temporal latent sequence (T, C, H, W) strictly inside ``total_budget_bytes``.

    Maintains a reference bank of decoded keyframes and tracks exact remaining
    bytes (reserving 3 B per remaining future frame) so total stored bytes NEVER
    exceed ``total_budget_bytes``.
    """
    if cfg is None:
        cfg = FROZEN_HL_CONFIG
    st = np.asarray(latents_tchw, dtype=np.float32)
    if st.ndim != 4:
        raise ValueError(f"Expected (T, C, H, W) latent stream, got {st.shape}")
    T = st.shape[0]
    if kf_indices is None:
        kf_list = _detect_latent_keyframes(st, sim_threshold=sim_threshold)
    else:
        kf_list = sorted(set(int(i) for i in kf_indices if 0 <= i < T))
        if 0 not in kf_list:
            kf_list = [0] + kf_list
    kf_set = set(kf_list)

    packets: list[bytes] = []
    refs: list[np.ndarray] = []
    bytes_used = 0
    counts = {"keyframe": 0, "tile_delta": 0, "dup": 0}

    for t in range(T):
        remaining = total_budget_bytes - bytes_used
        reserve = 3 * (T - 1 - t)
        avail = remaining - reserve
        n_kf_left = sum(1 for k in kf_list if k >= t)

        if t in kf_set or not refs:
            kf_budget = max(48, avail // max(1, n_kf_left))
            kf_budget = min(kf_budget, avail)
            kf_pl, _ = compress_latent_hl_rans(st[t], kf_budget - 2, cfg=cfg)
            pkt = TD_MAGIC_KEY + kf_pl
            rec = decompress_latent_hl_rans(kf_pl, cfg=cfg)
            refs.append(rec)
            counts["keyframe"] += 1
        else:
            # Match against closest decoded keyframe in reference bank
            best_slot = 0
            best_mse = float("inf")
            for si, rlat in enumerate(refs):
                d = st[t] - rlat
                m = float(np.mean(d * d))
                if m < best_mse:
                    best_mse = m
                    best_slot = si
            # If frame is a partial change AND we have slack beyond min keyframe budget, try tile-delta
            min_future_kf = n_kf_left * 192
            slack = avail - min_future_kf
            if best_mse > dup_mse_thresh and slack >= 96:
                delta_budget = min(256, slack // 2)
                pkt, dm = compress_temporal_latent_delta(
                    st[t],
                    refs[best_slot],
                    delta_budget,
                    slot_id=best_slot,
                    tile_size=tile_size,
                    dup_mse_thresh=dup_mse_thresh,
                    allow_keyframe_fallback=False,
                    cfg=cfg,
                )
                counts[dm["frame_type"]] += 1
            else:
                pkt = TD_MAGIC_DUP + struct.pack(">B", best_slot & 0xFF)
                counts["dup"] += 1

        bytes_used += len(pkt)
        packets.append(pkt)

    if bytes_used > total_budget_bytes:
        raise RuntimeError(f"Temporal stream exceeded budget: {bytes_used} > {total_budget_bytes}")

    return packets, {
        "total_bytes": bytes_used,
        "budget_bytes": total_budget_bytes,
        "n_frames": T,
        "n_keyframes": counts["keyframe"],
        "n_tile_deltas": counts["tile_delta"],
        "n_dups": counts["dup"],
    }


def decompress_temporal_latent_stream(
    packets: list[bytes],
    *,
    cfg: HlRansConfig | None = None,
) -> np.ndarray:
    """Decode stream packets produced by ``compress_temporal_latent_stream``."""
    refs: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    for pkt in packets:
        magic = pkt[:2]
        if magic == TD_MAGIC_KEY:
            rec = decompress_latent_hl_rans(pkt[2:], cfg=cfg)
            refs.append(rec)
            frames.append(rec)
        elif magic == TD_MAGIC_DUP:
            slot = int(pkt[2])
            frames.append(refs[slot].copy())
        elif magic == TD_MAGIC_TILE:
            slot = int(pkt[2])
            frames.append(decompress_temporal_latent_delta(pkt, refs[slot], cfg=cfg))
        else:
            raise ValueError(f"Unknown temporal stream magic: {magic!r}")
    return np.stack(frames, axis=0)
