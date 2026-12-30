"""Exact zero-dependency 32-bit rANS entropy coder and bit-packing helpers.

Implements:
- Standard 32-bit rANS with renormalization threshold L = 1 << 16, probability
  scale M = 1 << 12 (4096), and uint16 stream emissions.
- PMF quantization guaranteeing positive frequencies summing to ``total``.
- Discrete-Laplace (two-sided geometric) rANS with escape symbols encoded as
  signed zigzag LEB128 varints for signed integer arrays (DCT / E8 lattice).
- Tight bit-packing / unpacking for 1..8 bit symbol indices.
"""
from __future__ import annotations

import struct
from typing import Sequence

import numpy as np

RANS_BYTE_L = 1 << 16
RANS_PROB_BITS = 12
RANS_PROB_SCALE = 1 << RANS_PROB_BITS  # 4096
LAPLACE_MAX_ABS = 63
LAPLACE_ESCAPE_SYM = 2 * LAPLACE_MAX_ABS + 1  # 127
LAPLACE_NUM_SYMS = LAPLACE_ESCAPE_SYM + 1  # 128


def quantize_pmf(probs: np.ndarray, total: int = RANS_PROB_SCALE) -> np.ndarray:
    """Quantize a non-negative probability vector to integer freqs summing to ``total``.

    Every symbol with ``probs[i] > 0`` receives frequency >= 1 (provided there
    are at most ``total`` active symbols).
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("probs must be a non-empty 1D array")
    p = np.maximum(p, 0.0)
    s = float(p.sum())
    if s <= 0.0:
        p = np.ones_like(p)
        s = float(p.size)
    p = p / s

    active = p > 0.0
    n_active = int(active.sum())
    if n_active > total:
        raise ValueError(f"More active symbols ({n_active}) than probability scale ({total})")

    freqs = np.zeros(p.size, dtype=np.int64)
    scaled = p * total
    base = np.floor(scaled).astype(np.int64)
    freqs[active] = np.maximum(base[active], 1)

    diff = int(total - freqs.sum())
    if diff > 0:
        # Allocate remaining mass to largest fractional remainders.
        remainders = scaled - np.floor(scaled)
        order = np.argsort(-remainders, kind="mergesort")
        for idx in order:
            if diff == 0:
                break
            if active[idx]:
                freqs[idx] += 1
                diff -= 1
    elif diff < 0:
        # Trim excess mass from symbols with freq > 1, preferring smallest remainders.
        remainders = scaled - np.floor(scaled)
        order = np.argsort(remainders, kind="mergesort")
        need = -diff
        while need > 0:
            changed = False
            for idx in order:
                if need == 0:
                    break
                if freqs[idx] > 1:
                    freqs[idx] -= 1
                    need -= 1
                    changed = True
            if not changed:
                raise RuntimeError("Failed to rebalance quantized PMF")

    if int(freqs.sum()) != total:
        raise RuntimeError(f"PMF sum mismatch: {int(freqs.sum())} != {total}")
    return freqs.astype(np.int32)


def _build_cum_and_lut(freqs: np.ndarray, total: int = RANS_PROB_SCALE) -> tuple[np.ndarray, np.ndarray]:
    freqs_i = np.asarray(freqs, dtype=np.int64)
    if freqs_i.ndim != 1 or int(freqs_i.sum()) != total or np.any(freqs_i < 0):
        raise ValueError(f"freqs must be 1D non-negative integers summing to {total}")
    cum = np.zeros(freqs_i.size + 1, dtype=np.int64)
    np.cumsum(freqs_i, out=cum[1:])
    lut = np.repeat(np.arange(freqs_i.size, dtype=np.int32), freqs_i)
    return cum, lut


def rans_encode(symbols: np.ndarray, freqs: np.ndarray, prob_bits: int = RANS_PROB_BITS) -> bytes:
    """Encode 1D integer symbol array with 32-bit rANS (uint16 emission)."""
    syms = np.asarray(symbols, dtype=np.int64).reshape(-1)
    total = 1 << prob_bits
    freqs_i = np.asarray(freqs, dtype=np.int64)
    if int(freqs_i.sum()) != total:
        raise ValueError(f"freqs must sum to {total}, got {int(freqs_i.sum())}")
    if syms.size == 0:
        return struct.pack(">I", RANS_BYTE_L)
    if np.any(syms < 0) or np.any(syms >= freqs_i.size):
        raise ValueError("symbol out of range for freqs")

    cum = np.zeros(freqs_i.size + 1, dtype=np.int64)
    np.cumsum(freqs_i, out=cum[1:])

    freqs_list = freqs_i.tolist()
    cum_list = cum.tolist()
    # Verify no zero-frequency symbols are encoded.
    for s in np.unique(syms).tolist():
        if freqs_list[s] <= 0:
            raise ValueError(f"Encountered symbol {s} with zero frequency")

    state = RANS_BYTE_L
    out_words: list[int] = []
    # x_max = ((RANS_BYTE_L >> prob_bits) << 16) * freq
    renorm_scale = (RANS_BYTE_L >> prob_bits) << 16
    mask16 = 0xFFFF

    # Encode in reverse order so decoder reads forward.
    for s in syms[::-1].tolist():
        f = freqs_list[s]
        c = cum_list[s]
        x_max = renorm_scale * f
        while state >= x_max:
            out_words.append(state & mask16)
            state >>= 16
        state = ((state // f) << prob_bits) + (state % f) + c

    out_words.reverse()
    header = struct.pack(">I", state)
    if out_words:
        body = np.asarray(out_words, dtype=">u2").tobytes()
    else:
        body = b""
    return header + body


def rans_decode(data: bytes, count: int, freqs: np.ndarray, prob_bits: int = RANS_PROB_BITS) -> np.ndarray:
    """Decode ``count`` symbols encoded by ``rans_encode``."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if len(data) < 4:
        raise ValueError("rANS payload too short")
    total = 1 << prob_bits
    cum, lut = _build_cum_and_lut(freqs, total=total)
    freqs_list = np.asarray(freqs, dtype=np.int64).tolist()
    cum_list = cum.tolist()
    lut_list = lut.tolist()

    (state,) = struct.unpack(">I", data[:4])
    rem = data[4:]
    if len(rem) % 2 != 0:
        raise ValueError("rANS uint16 stream length must be even")
    words = np.frombuffer(rem, dtype=">u2").tolist() if rem else []
    pos = 0
    n_words = len(words)

    mask = total - 1
    out = [0] * count
    for i in range(count):
        slot = state & mask
        s = lut_list[slot]
        out[i] = s
        f = freqs_list[s]
        c = cum_list[s]
        state = f * (state >> prob_bits) + slot - c
        while state < RANS_BYTE_L and pos < n_words:
            state = (state << 16) | words[pos]
            pos += 1

    if pos != n_words:
        raise ValueError(f"rANS decode did not consume full stream ({pos} != {n_words})")
    return np.asarray(out, dtype=np.int32)


def _zigzag_encode(v: int) -> int:
    return (v << 1) if v >= 0 else ((-v << 1) - 1)


def _zigzag_decode(u: int) -> int:
    return (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)


def _encode_signed_varints(values: Sequence[int]) -> bytes:
    buf = bytearray()
    for val in values:
        u = _zigzag_encode(int(val))
        while u >= 0x80:
            buf.append((u & 0x7F) | 0x80)
            u >>= 7
        buf.append(u)
    return bytes(buf)


def _decode_signed_varints(data: bytes, count: int) -> list[int]:
    out: list[int] = []
    pos = 0
    n = len(data)
    for _ in range(count):
        shift = 0
        u = 0
        while True:
            if pos >= n:
                raise ValueError("Truncated LEB128 varint stream")
            b = data[pos]
            pos += 1
            u |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
        out.append(_zigzag_decode(u))
    if pos != n:
        raise ValueError(f"Unexpected trailing bytes in varint stream ({pos} != {n})")
    return out


def discrete_laplace_freqs(p: float, max_abs: int = LAPLACE_MAX_ABS, total: int = RANS_PROB_SCALE) -> np.ndarray:
    """Build quantized discrete-Laplace frequencies on [-max_abs, max_abs] + escape."""
    p_clamped = float(np.clip(p, 0.005, 0.99))
    num_in_range = 2 * max_abs + 1
    probs = np.empty(num_in_range + 1, dtype=np.float64)
    k = np.arange(-max_abs, max_abs + 1, dtype=np.float64)
    probs[:num_in_range] = np.power(p_clamped, np.abs(k))
    # Tail probability mass: 2 * sum_{j=max_abs+1}^\infty p^j = 2 * p^(max_abs+1) / (1 - p)
    tail_mass = 2.0 * (p_clamped ** (max_abs + 1)) / max(1.0 - p_clamped, 1e-6)
    # Reserve at least a small positive escape probability so any outlier is encodable.
    probs[num_in_range] = max(tail_mass, 1e-3 * float(probs[:num_in_range].sum()))
    return quantize_pmf(probs, total=total)


def fit_laplace_p(values: np.ndarray) -> float:
    """MLE parameter p for two-sided geometric / discrete-Laplace distribution."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.02
    mean_abs = float(np.mean(np.abs(arr)))
    if mean_abs <= 0.0:
        return 0.02
    p = mean_abs / (1.0 + mean_abs)
    return float(np.clip(p, 0.02, 0.98))


def encode_laplace_rans(values: np.ndarray, max_abs: int = LAPLACE_MAX_ABS) -> bytes:
    """Encode signed int32 array using discrete-Laplace rANS + varint escapes.

    Wire format:
      - ``p_f16`` (2 bytes, float16)
      - ``rans_len`` (4 bytes, big-endian uint32)
      - ``rans_bytes`` (``rans_len`` bytes)
      - ``escape_varints`` (remaining bytes, only if escapes present)
    """
    vals = np.asarray(values, dtype=np.int32).reshape(-1)
    p_raw = fit_laplace_p(vals)
    p_f16 = np.float16(p_raw)
    p_used = float(p_f16)
    freqs = discrete_laplace_freqs(p_used, max_abs=max_abs, total=RANS_PROB_SCALE)
    escape_sym = 2 * max_abs + 1

    in_range = (vals >= -max_abs) & (vals <= max_abs)
    syms = np.where(in_range, vals + max_abs, escape_sym).astype(np.int32)
    rans_bytes = rans_encode(syms, freqs)

    escape_vals = vals[~in_range].tolist()
    escape_bytes = _encode_signed_varints(escape_vals) if escape_vals else b""
    return struct.pack(">2sI", p_f16.tobytes(), len(rans_bytes)) + rans_bytes + escape_bytes


def decode_laplace_rans(data: bytes, count: int, max_abs: int = LAPLACE_MAX_ABS) -> np.ndarray:
    """Decode signed int32 array written by ``encode_laplace_rans``."""
    if len(data) < 6:
        raise ValueError("Laplace rANS payload too short")
    p_bytes, rans_len = struct.unpack(">2sI", data[:6])
    p_used = float(np.frombuffer(p_bytes, dtype=np.float16)[0])
    rans_end = 6 + rans_len
    if rans_end > len(data):
        raise ValueError("Laplace rANS payload truncated")
    rans_bytes = data[6:rans_end]
    escape_bytes = data[rans_end:]

    freqs = discrete_laplace_freqs(p_used, max_abs=max_abs, total=RANS_PROB_SCALE)
    escape_sym = 2 * max_abs + 1
    syms = rans_decode(rans_bytes, count, freqs)

    vals = syms - max_abs
    esc_idx = np.flatnonzero(syms == escape_sym)
    if esc_idx.size > 0:
        esc_vals = _decode_signed_varints(escape_bytes, int(esc_idx.size))
        vals[esc_idx] = np.asarray(esc_vals, dtype=np.int32)
    elif escape_bytes:
        raise ValueError("Unexpected escape bytes with no escape symbols")
    return vals.astype(np.int32)


def pack_bits(indices: np.ndarray, bits: int) -> bytes:
    """Tightly pack unsigned integers in ``[0, 2**bits)`` into bytes (big-endian bitstream)."""
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in 1..8, got {bits}")
    arr = np.asarray(indices, dtype=np.uint64).reshape(-1)
    if arr.size == 0:
        return b""
    max_val = (1 << bits) - 1
    if np.any(arr > max_val):
        raise ValueError(f"Index value exceeds {bits}-bit range [0, {max_val}]")
    if bits == 8:
        return arr.astype(np.uint8).tobytes()
    if bits == 4:
        n = arr.size
        pad = n % 2
        if pad:
            arr = np.concatenate([arr, np.zeros(1, dtype=np.uint64)])
        hi = (arr[0::2].astype(np.uint8) << 4)
        lo = arr[1::2].astype(np.uint8)
        return (hi | lo).tobytes()
    if bits == 2:
        n = arr.size
        pad = (-n) % 4
        if pad:
            arr = np.concatenate([arr, np.zeros(pad, dtype=np.uint64)])
        a = arr.astype(np.uint8)
        packed = (a[0::4] << 6) | (a[1::4] << 4) | (a[2::4] << 2) | a[3::4]
        return packed.tobytes()
    if bits == 1:
        return np.packbits(arr.astype(np.uint8), bitorder="big").tobytes()

    # General bits in {3, 5, 6, 7}: vectorized bit expansion + packbits.
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    bit_matrix = ((arr[:, None] >> shifts[None, :]) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bit_matrix, bitorder="big").tobytes()


def unpack_bits(data: bytes, count: int, bits: int) -> np.ndarray:
    """Unpack ``count`` unsigned integers packed by ``pack_bits``."""
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in 1..8, got {bits}")
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    expected_bytes = (count * bits + 7) // 8
    if len(data) < expected_bytes:
        raise ValueError(f"Packed data too short: {len(data)} < {expected_bytes}")
    raw = np.frombuffer(data[:expected_bytes], dtype=np.uint8)
    if bits == 8:
        return raw[:count].copy()
    if bits == 4:
        hi = (raw >> 4) & 0x0F
        lo = raw & 0x0F
        out = np.empty(raw.size * 2, dtype=np.uint8)
        out[0::2] = hi
        out[1::2] = lo
        return out[:count].copy()
    if bits == 2:
        out = np.empty(raw.size * 4, dtype=np.uint8)
        out[0::4] = (raw >> 6) & 0x03
        out[1::4] = (raw >> 4) & 0x03
        out[2::4] = (raw >> 2) & 0x03
        out[3::4] = raw & 0x03
        return out[:count].copy()
    if bits == 1:
        return np.unpackbits(raw, bitorder="big")[:count].copy()

    bit_stream = np.unpackbits(raw, bitorder="big")[: count * bits].reshape(count, bits)
    weights = (1 << np.arange(bits - 1, -1, -1, dtype=np.uint16))
    return (bit_stream.astype(np.uint16) @ weights).astype(np.uint8)
