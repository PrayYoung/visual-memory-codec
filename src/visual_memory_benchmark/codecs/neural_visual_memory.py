"""Zero-Decode Native Visual Memory Codec (Perceiver Resampler + MLFQ / Group-RVQ + rANS).

Compresses frozen VLM post-merger visual tokens ``(N, 2048)`` into compact 1D
semantic tokens ``(K, d_model)`` quantized with either:
  - ``mlfq``: Matryoshka Lookup-Free Quantization (±1 binary, STE) with exact
    prefix-truncatable bit widths and 1-bit packing vs 4-bit nibble rANS.
  - ``rvq_rans``: Group-Residual Vector Quantization (G=4 groups, C=256 codes,
    EMA updates + dead-code restart) with static calibrated 256-symbol rANS.

Decodes directly back to LLM soft-prefix embeddings ``(K, 2048)`` for injection
into ``Qwen25VlMemoryQa.answer_from_visual_embeds`` /
``answer_batch_from_visual_embeds`` — completely skipping SD-VAE RGB decoding
and ViT re-encoding.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from visual_memory_benchmark.codecs.base import BaseCodec
from visual_memory_benchmark.codecs.entropy import (
    RANS_PROB_SCALE,
    pack_bits,
    quantize_pmf,
    rans_decode,
    rans_encode,
    unpack_bits,
)
from visual_memory_benchmark.types import EncodedArtifact, SceneSample

# Bitstream magics and modes
ZV_MAGIC = b"ZV"
MODE_MLFQ_PACKED = 1
MODE_MLFQ_RANS4 = 2
MODE_RVQ_RAW = 3
MODE_RVQ_RANS = 4

DELTA_MAGIC_DUP = b"ZD"     # 3-byte pointer to ref slot
DELTA_MAGIC_PARTIAL = b"ZP" # 8-byte header + bitmask + changed token payloads
DELTA_MAGIC_FULL = b"ZV"    # standard full keyframe bitstream

DEFAULT_BUDGETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096)

MLFQ_BIT_TABLE: dict[int, dict[int, int]] = {
    8: {256: 248, 512: 504, 1024: 1016, 2048: 2040, 4096: 2040},
    16: {256: 120, 512: 248, 1024: 504, 2048: 1016, 4096: 2040},
    32: {256: 60, 512: 124, 1024: 252, 2048: 508, 4096: 1020},
    64: {256: 30, 512: 62, 1024: 126, 2048: 254, 4096: 508},
}

QUERY_GRID_TABLE: dict[int, tuple[int, int]] = {
    8: (2, 4),
    16: (4, 4),
    32: (4, 8),
    64: (8, 8),
}

HEADER_BYTES = 8
MAX_RVQ_DEPTH_LEVELS = 8  # supports rate_emb indices 0..7


def assert_disjoint_image_ids(
    train_ids: Iterable[str],
    eval_ids: Iterable[str],
    *,
    context: str = "train vs eval",
) -> None:
    """Hard zero-leakage guard: fail immediately on any train/eval ID overlap."""
    t_set = {str(x) for x in train_ids}
    e_set = {str(x) for x in eval_ids}
    overlap = sorted(t_set & e_set)
    if overlap:
        sample = ", ".join(overlap[:10])
        raise AssertionError(
            f"DATA LEAKAGE DETECTED ({context}): {len(overlap)} overlapping image IDs (e.g. {sample})"
        )


def query_grid_for_k(k: int) -> tuple[int, int]:
    """Return balanced 2D spatial grid (qh, qw) with qh * qw == k."""
    if k in QUERY_GRID_TABLE:
        return QUERY_GRID_TABLE[k]
    qh = int(math.floor(math.sqrt(k)))
    while qh > 1 and (k % qh) != 0:
        qh -= 1
    return (qh, k // qh)


def mlfq_bit_schedule(k: int) -> dict[int, int]:
    """Return exact per-budget active bit widths ensuring 8 + ceil(K * d / 8) <= B."""
    if k in MLFQ_BIT_TABLE:
        return dict(MLFQ_BIT_TABLE[k])
    out: dict[int, int] = {}
    for b in DEFAULT_BUDGETS:
        # Leave 8 bytes for header and ensure even bit count.
        d = ((b - HEADER_BYTES) * 8) // k
        d = max(4, (d // 2) * 2)
        out[b] = min(d, 2040)
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x.float() * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h = hidden_dim if hidden_dim is not None else int(dim * 8 / 3)
        h = ((h + 31) // 32) * 32
        self.w12 = nn.Linear(dim, h * 2, bias=False)
        self.w3 = nn.Linear(h, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class PerceiverBlock(nn.Module):
    """Pre-LN Cross-Attention + Self-Attention + SwiGLU block."""

    def __init__(self, d_model: int, num_heads: int = 8) -> None:
        super().__init__()
        self.q_norm_x = RMSNorm(d_model)
        self.kv_norm_x = RMSNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm_s = RMSNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.q_norm_x(q)
        kvn = self.kv_norm_x(kv)
        q = q + self.cross_attn(qn, kvn, kvn, need_weights=False)[0]
        qs = self.norm_s(q)
        q = q + self.self_attn(qs, qs, qs, need_weights=False)[0]
        q = q + self.ffn(self.norm_f(q))
        return q


class TransformerBlock(nn.Module):
    """Pre-LN Self-Attention + SwiGLU block."""

    def __init__(self, d_model: int, num_heads: int = 8) -> None:
        super().__init__()
        self.norm_s = RMSNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = self.norm_s(x)
        x = x + self.self_attn(xs, xs, xs, need_weights=False)[0]
        x = x + self.ffn(self.norm_f(x))
        return x


def _interp_2d_pos(pos_grid: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Interpolate learned (1, H, W, D) 2D pos embedding to (1, th, tw, D)."""
    th, tw = target_hw
    if pos_grid.shape[1] == th and pos_grid.shape[2] == tw:
        return pos_grid
    p = pos_grid.permute(0, 3, 1, 2)  # (1, D, H, W)
    p = F.interpolate(p, size=(th, tw), mode="bilinear", align_corners=False)
    return p.permute(0, 2, 3, 1)


def pool_tokens_2d(tokens: torch.Tensor, grid_hw: tuple[int, int], target_hw: tuple[int, int]) -> torch.Tensor:
    """Area-average pool ``(B, gh*gw, D)`` tokens to ``(B, th*tw, D)``."""
    bsz, n, d = tokens.shape
    gh, gw = grid_hw
    if gh * gw != n:
        raise ValueError(f"grid_hw={grid_hw} does not match N={n}")
    x = tokens.view(bsz, gh, gw, d).permute(0, 3, 1, 2)  # (B, D, gh, gw)
    y = F.adaptive_avg_pool2d(x, output_size=target_hw)
    return y.permute(0, 2, 3, 1).reshape(bsz, target_hw[0] * target_hw[1], d)


class PerceiverResampler(nn.Module):
    """Spatially-anchored Perceiver Resampler: (B, N, in_dim) -> (B, K, d_model)."""

    def __init__(
        self,
        in_dim: int = 2048,
        d_model: int = 512,
        num_queries: int = 32,
        num_heads: int = 8,
        num_layers: int = 2,
        base_grid_hw: tuple[int, int] = (16, 16),
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.num_queries = num_queries
        self.base_grid_hw = base_grid_hw
        self.query_grid_hw = query_grid_for_k(num_queries)

        self.in_norm = RMSNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_in = nn.Parameter(torch.randn(1, base_grid_hw[0], base_grid_hw[1], d_model) * 0.02)
        self.query_embed = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.blocks = nn.ModuleList([PerceiverBlock(d_model, num_heads) for _ in range(num_layers)])
        self.out_norm = RMSNorm(d_model)

    def forward(self, tokens: torch.Tensor, grid_hw: tuple[int, int] | None = None) -> torch.Tensor:
        bsz, n, _ = tokens.shape
        if grid_hw is None:
            side = int(round(math.sqrt(n)))
            if side * side == n:
                grid_hw = (side, side)
            else:
                raise ValueError(f"Cannot infer 2D grid_hw for N={n}; pass grid_hw explicitly")
        x = self.in_proj(self.in_norm(tokens))
        pos = _interp_2d_pos(self.pos_in, grid_hw).reshape(1, n, self.d_model).to(x.dtype)
        kv = x + pos

        # Spatially-anchored query init preserves left/right/top/bottom structure from step 0.
        q_anchor = pool_tokens_2d(kv, grid_hw, self.query_grid_hw)
        q = q_anchor + self.query_embed.to(x.dtype)
        for blk in self.blocks:
            q = blk(q, kv)
        return self.out_norm(q)


class MlfqBottleneck(nn.Module):
    """Matryoshka Lookup-Free Quantization (±1 binary with STE + prefix rate masking)."""

    def __init__(self, d_model: int, num_queries: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries
        self.bit_table = mlfq_bit_schedule(num_queries)
        self.budgets = sorted(self.bit_table.keys())
        self.d_max_bits = max(self.bit_table.values())
        self.to_latent = nn.Linear(d_model, self.d_max_bits)
        self.from_latent = nn.Linear(self.d_max_bits, d_model)
        # Default uniform 4-bit nibble PMF (16 symbols summing to RANS_PROB_SCALE=4096)
        default_freqs = quantize_pmf(np.ones(16, dtype=np.float64), total=RANS_PROB_SCALE)
        self.register_buffer("rans4_freqs", torch.from_numpy(default_freqs.astype(np.int32)))

    def bits_for_budget(self, budget_bytes: int) -> tuple[int, int]:
        """Return (level_idx, d_active_bits) for largest schedule entry fitting budget_bytes."""
        chosen_idx = 0
        chosen_bits = self.bit_table[self.budgets[0]]
        for idx, b in enumerate(self.budgets):
            bits = self.bit_table[b]
            if HEADER_BYTES + (self.num_queries * bits + 7) // 8 <= budget_bytes:
                chosen_idx = idx
                chosen_bits = bits
        return chosen_idx, chosen_bits

    def level_for_bits(self, d_active: int) -> int:
        best_idx = 0
        best_diff = 1 << 30
        for idx, b in enumerate(self.budgets):
            diff = abs(self.bit_table[b] - d_active)
            if diff < best_diff:
                best_diff = diff
                best_idx = idx
        return best_idx

    def forward(
        self,
        h: torch.Tensor,
        *,
        d_active: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize ``(B, K, d_model)`` -> ``(h_out, z_bin_masked, q_loss, z_cont)``."""
        d_eff = self.d_max_bits if d_active is None else int(d_active)
        if not (1 <= d_eff <= self.d_max_bits):
            raise ValueError(f"d_active={d_eff} out of range [1, {self.d_max_bits}]")

        z_cont = self.to_latent(h.float())
        z_bin = torch.where(z_cont >= 0.0, torch.ones_like(z_cont), -torch.ones_like(z_cont))
        z_ste = z_cont + (z_bin - z_cont).detach()

        # Prefix masking + variance-preserving scale
        if d_eff < self.d_max_bits:
            mask = torch.zeros(1, 1, self.d_max_bits, device=h.device, dtype=z_ste.dtype)
            mask[..., :d_eff] = 1.0
            scale = math.sqrt(float(self.d_max_bits) / float(d_eff))
            z_masked = z_ste * mask * scale
            z_cont_active = z_cont[..., :d_eff]
            z_bin_active = z_bin[..., :d_eff]
        else:
            z_masked = z_ste
            z_cont_active = z_cont
            z_bin_active = z_bin

        # Commitment + bit-balance entropy loss (only on active prefix channels)
        commit_loss = F.mse_loss(z_cont_active, z_bin_active.detach())
        bit_mean = torch.tanh(z_cont_active).mean(dim=(0, 1))
        balance_loss = (bit_mean ** 2).mean()
        q_loss = 0.05 * commit_loss + 0.02 * balance_loss

        h_out = self.from_latent(z_masked).to(h.dtype)
        return h_out, z_bin[..., :d_eff], q_loss, z_cont[..., :d_eff]

    def decode_bits(self, bits_01: np.ndarray, d_active: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Convert unpacked ``(B, K, d_active)`` {0, 1} bits back into ``(B, K, d_model)``."""
        arr = np.asarray(bits_01, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        bsz, k, d_eff = arr.shape
        if d_eff != d_active:
            raise ValueError(f"Expected {d_active} bits per token, got {d_eff}")
        z = torch.zeros((bsz, k, self.d_max_bits), device=device, dtype=torch.float32)
        vals = torch.from_numpy(arr * 2.0 - 1.0).to(device=device, dtype=torch.float32)
        scale = math.sqrt(float(self.d_max_bits) / float(d_active)) if d_active < self.d_max_bits else 1.0
        z[..., :d_active] = vals * scale
        return self.from_latent(z).to(dtype)

    @torch.no_grad()
    def calibrate_rans4(self, bit_arrays: list[np.ndarray]) -> np.ndarray:
        """Fit static 16-symbol nibble frequency table from binary {0,1} samples."""
        counts = np.ones(16, dtype=np.float64)  # Laplace smoothing guarantees all symbols >= 1
        for arr in bit_arrays:
            flat = np.asarray(arr, dtype=np.uint8).reshape(-1)
            n = (flat.size // 4) * 4
            if n == 0:
                continue
            nibbles = (
                (flat[:n:4] << 3)
                | (flat[1:n:4] << 2)
                | (flat[2:n:4] << 1)
                | flat[3:n:4]
            )
            counts += np.bincount(nibbles, minlength=16)
        freqs = quantize_pmf(counts, total=RANS_PROB_SCALE)
        self.rans4_freqs.copy_(torch.from_numpy(freqs.astype(np.int32)).to(self.rans4_freqs.device))
        return freqs

    def serialize_bits(self, bits_01: np.ndarray, d_active: int, level_idx: int) -> bytes:
        """Pack (K, d_active) binary {0,1} symbols choosing smaller of 1-bit pack and 4-bit rANS."""
        flat = np.asarray(bits_01, dtype=np.uint8).reshape(-1)
        k = bits_01.shape[0]
        packed = pack_bits(flat, 1)
        hdr_p = ZV_MAGIC + struct.pack(">BBHBB", MODE_MLFQ_PACKED, k, d_active, level_idx, 0)
        cand_p = hdr_p + packed

        best = cand_p
        if (flat.size % 4) == 0:
            nibbles = (
                (flat[0::4] << 3)
                | (flat[1::4] << 2)
                | (flat[2::4] << 1)
                | flat[3::4]
            )
            freqs = self.rans4_freqs.detach().cpu().numpy().astype(np.int32)
            rans_body = rans_encode(nibbles, freqs)
            hdr_r = ZV_MAGIC + struct.pack(">BBHBB", MODE_MLFQ_RANS4, k, d_active, level_idx, 0)
            cand_r = hdr_r + rans_body
            if len(cand_r) < len(best):
                best = cand_r
        return best

    def deserialize_bits(self, payload: bytes) -> tuple[np.ndarray, int, int]:
        """Return ``(bits_01 (K, d_active), d_active, level_idx)``."""
        if len(payload) < HEADER_BYTES or payload[:2] != ZV_MAGIC:
            raise ValueError("Invalid MLFQ bitstream magic")
        mode, k, d_active, level_idx, _flags = struct.unpack(">BBHBB", payload[2:8])
        body = payload[HEADER_BYTES:]
        count = k * d_active
        if mode == MODE_MLFQ_PACKED:
            flat = unpack_bits(body, count, 1)
        elif mode == MODE_MLFQ_RANS4:
            freqs = self.rans4_freqs.detach().cpu().numpy().astype(np.int32)
            nibbles = rans_decode(body, count // 4, freqs)
            flat = np.empty(count, dtype=np.uint8)
            flat[0::4] = (nibbles >> 3) & 1
            flat[1::4] = (nibbles >> 2) & 1
            flat[2::4] = (nibbles >> 1) & 1
            flat[3::4] = nibbles & 1
        else:
            raise ValueError(f"Unsupported MLFQ mode {mode}")
        return flat.reshape(k, d_active), int(d_active), int(level_idx)


class GroupRvqBottleneck(nn.Module):
    """Group-Residual Vector Quantization (G=4 groups, C=256 codes, EMA + dead-code restart)."""

    def __init__(
        self,
        d_model: int = 512,
        num_queries: int = 32,
        num_groups: int = 4,
        num_stages: int = 16,
        codebook_size: int = 256,
        ema_decay: float = 0.99,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if d_model % num_groups != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_groups={num_groups}")
        self.d_model = d_model
        self.num_queries = num_queries
        self.num_groups = num_groups
        self.group_dim = d_model // num_groups
        self.num_stages = num_stages
        self.codebook_size = codebook_size
        self.ema_decay = ema_decay
        self.eps = eps

        self.in_norm = RMSNorm(d_model)
        # Codebooks: (S, G, C, d_g)
        cb = torch.randn(num_stages, num_groups, codebook_size, self.group_dim) * 0.1
        self.register_buffer("codebooks", cb)
        self.register_buffer("ema_cluster_size", torch.ones(num_stages, num_groups, codebook_size))
        self.register_buffer("ema_embed_sum", cb.clone())
        self.register_buffer("initialized", torch.zeros(num_stages, dtype=torch.bool))

        # Static calibrated 256-symbol rANS frequency table (default uniform -> sum 4096)
        default_freqs = quantize_pmf(np.ones(codebook_size, dtype=np.float64), total=RANS_PROB_SCALE)
        self.register_buffer("rans_freqs", torch.from_numpy(default_freqs.astype(np.int32)))

    def level_for_stages(self, s_active: int) -> int:
        # Map s in {1..16} into 0..MAX_RVQ_DEPTH_LEVELS-1
        if s_active <= 1:
            return 0
        if s_active <= 2:
            return 1
        if s_active <= 4:
            return 2
        if s_active <= 6:
            return 3
        if s_active <= 8:
            return 4
        if s_active <= 12:
            return 5
        if s_active <= 15:
            return 6
        return 7

    @torch.no_grad()
    def _ema_update_stage(self, stage: int, residual: torch.Tensor, indices: torch.Tensor) -> None:
        # residual: (N_tok, G, d_g), indices: (N_tok, G)
        g = self.num_groups
        c = self.codebook_size
        d_g = self.group_dim
        if not bool(self.initialized[stage].item()):
            n_tok = residual.shape[0]
            for gi in range(g):
                pick = torch.randint(0, n_tok, (c,), device=residual.device)
                init_vecs = residual[pick, gi].float()
                self.codebooks[stage, gi].copy_(init_vecs)
                self.ema_embed_sum[stage, gi].copy_(init_vecs)
                self.ema_cluster_size[stage, gi].fill_(1.0)
            self.initialized[stage] = True
            return

        for gi in range(g):
            x_g = residual[:, gi].float()  # (N_tok, d_g)
            idx_g = indices[:, gi]         # (N_tok,)
            one_hot = F.one_hot(idx_g, num_classes=c).float()  # (N_tok, C)
            counts = one_hot.sum(dim=0)                        # (C,)
            embed_sum = one_hot.t() @ x_g                      # (C, d_g)

            cs = self.ema_cluster_size[stage, gi]
            es = self.ema_embed_sum[stage, gi]
            cs.mul_(self.ema_decay).add_(counts, alpha=1.0 - self.ema_decay)
            es.mul_(self.ema_decay).add_(embed_sum, alpha=1.0 - self.ema_decay)

            # Dead-code restart
            dead = cs < 0.05
            if bool(dead.any().item()) and x_g.shape[0] > 0:
                n_dead = int(dead.sum().item())
                pick = torch.randint(0, x_g.shape[0], (n_dead,), device=x_g.device)
                repl = x_g[pick]
                es[dead] = repl
                cs[dead] = 1.0

            n_total = cs.sum()
            cs_norm = (cs + self.eps) / (n_total + c * self.eps) * n_total
            self.codebooks[stage, gi].copy_(es / cs_norm.unsqueeze(-1))

    def forward(
        self,
        h: torch.Tensor,
        *,
        s_active: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize ``(B, K, d_model)`` -> ``(h_q_ste, indices (B, K, S, G), q_loss)``."""
        bsz, k, _ = h.shape
        s_eff = self.num_stages if s_active is None else int(s_active)
        if not (1 <= s_eff <= self.num_stages):
            raise ValueError(f"s_active={s_eff} out of range [1, {self.num_stages}]")

        x = self.in_norm(h).float().reshape(bsz * k, self.num_groups, self.group_dim)
        residual = x
        q_sum = torch.zeros_like(x)
        all_indices: list[torch.Tensor] = []
        commit_loss = torch.zeros((), device=h.device, dtype=torch.float32)

        for s in range(s_eff):
            # Distances per group: ||r - c||^2 = ||r||^2 + ||c||^2 - 2 r·c
            cb_s = self.codebooks[s].float()  # (G, C, d_g)
            r_norm = residual.pow(2).sum(dim=-1, keepdim=True)  # (N, G, 1)
            c_norm = cb_s.pow(2).sum(dim=-1).unsqueeze(0)       # (1, G, C)
            dots = torch.einsum("ngd,gcd->ngc", residual, cb_s)
            dists = r_norm + c_norm - 2.0 * dots
            idx = dists.argmin(dim=-1)  # (N, G)

            if self.training:
                self._ema_update_stage(s, residual.detach(), idx.detach())

            # Gather quantized vectors
            q_s = torch.stack(
                [F.embedding(idx[:, gi], self.codebooks[s, gi].float()) for gi in range(self.num_groups)],
                dim=1,
            )  # (N, G, d_g)
            commit_loss = commit_loss + F.mse_loss(residual, q_s.detach())
            residual = residual - q_s.detach()
            q_sum = q_sum + q_s
            all_indices.append(idx)

        q_loss = 0.25 * (commit_loss / float(s_eff))
        q_ste = x + (q_sum - x).detach()
        indices = torch.stack(all_indices, dim=1).view(bsz, k, s_eff, self.num_groups)
        return q_ste.view(bsz, k, self.d_model).to(h.dtype), indices, q_loss

    def decode_indices(self, indices: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Reconstruct ``(B, K, d_model)`` from ``(B, K, S, G)`` uint8 codebook indices."""
        arr = np.asarray(indices, dtype=np.int64)
        if arr.ndim == 3:
            arr = arr[None, :, :, :]
        bsz, k, s_eff, g = arr.shape
        if g != self.num_groups or s_eff > self.num_stages:
            raise ValueError(f"Invalid RVQ index shape {arr.shape}")
        idx_t = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        q_sum = torch.zeros((bsz, k, self.num_groups, self.group_dim), device=device, dtype=torch.float32)
        for s in range(s_eff):
            for gi in range(self.num_groups):
                q_sum[:, :, gi] += F.embedding(idx_t[:, :, s, gi], self.codebooks[s, gi].float())
        return q_sum.view(bsz, k, self.d_model).to(dtype)

    @torch.no_grad()
    def calibrate_rans(self, index_arrays: list[np.ndarray]) -> np.ndarray:
        """Fit static 256-symbol rANS frequency table from training RVQ indices."""
        counts = np.ones(self.codebook_size, dtype=np.float64)
        for arr in index_arrays:
            flat = np.asarray(arr, dtype=np.int64).reshape(-1)
            counts += np.bincount(flat, minlength=self.codebook_size)
        freqs = quantize_pmf(counts, total=RANS_PROB_SCALE)
        self.rans_freqs.copy_(torch.from_numpy(freqs.astype(np.int32)).to(self.rans_freqs.device))
        return freqs

    def serialize_indices(self, indices_ksg: np.ndarray, budget_bytes: int) -> tuple[bytes, int]:
        """Serialize largest stage prefix ``s <= S`` fitting ``budget_bytes``."""
        arr = np.asarray(indices_ksg, dtype=np.uint8)
        k, s_max, g = arr.shape
        freqs = self.rans_freqs.detach().cpu().numpy().astype(np.int32)
        for s in range(s_max, 0, -1):
            sub = arr[:, :s, :].reshape(-1)
            raw = sub.tobytes()
            level_idx = self.level_for_stages(s)
            hdr_raw = ZV_MAGIC + struct.pack(">BBHBB", MODE_RVQ_RAW, k, s, level_idx, g)
            cand_raw = hdr_raw + raw

            cand = cand_raw
            if len(raw) >= 16:
                rans_body = rans_encode(sub, freqs)
                hdr_rans = ZV_MAGIC + struct.pack(">BBHBB", MODE_RVQ_RANS, k, s, level_idx, g)
                cand_rans = hdr_rans + rans_body
                if len(cand_rans) < len(cand):
                    cand = cand_rans
            if len(cand) <= budget_bytes:
                return cand, s
        raise ValueError(
            f"Cannot fit even 1 RVQ stage (K={k}, G={g}, raw={k * g}B) into {budget_bytes}B"
        )

    def deserialize_indices(self, payload: bytes) -> tuple[np.ndarray, int, int]:
        """Return ``(indices (K, s, G), s_active, level_idx)``."""
        if len(payload) < HEADER_BYTES or payload[:2] != ZV_MAGIC:
            raise ValueError("Invalid RVQ bitstream magic")
        mode, k, s_active, level_idx, g = struct.unpack(">BBHBB", payload[2:8])
        body = payload[HEADER_BYTES:]
        count = k * s_active * g
        if mode == MODE_RVQ_RAW:
            flat = np.frombuffer(body[:count], dtype=np.uint8).copy()
        elif mode == MODE_RVQ_RANS:
            freqs = self.rans_freqs.detach().cpu().numpy().astype(np.int32)
            flat = rans_decode(body, count, freqs).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported RVQ mode {mode}")
        return flat.reshape(k, s_active, g), int(s_active), int(level_idx)


class SoftPrefixDecoder(nn.Module):
    """Decodes quantized ``(B, K, d_model)`` latents into LLM soft-prefix ``(B, K, 2048)``."""

    def __init__(
        self,
        d_model: int = 512,
        out_dim: int = 2048,
        num_queries: int = 32,
        num_heads: int = 8,
        num_layers: int = 2,
        num_rate_levels: int = MAX_RVQ_DEPTH_LEVELS,
        recon_grid_hw: tuple[int, int] = (16, 16),
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.out_dim = out_dim
        self.num_queries = num_queries
        self.recon_grid_hw = recon_grid_hw
        qh, qw = query_grid_for_k(num_queries)
        self.query_grid_hw = (qh, qw)

        self.rate_emb = nn.Embedding(num_rate_levels, d_model)
        nn.init.zeros_(self.rate_emb.weight)
        self.pos_dec = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads) for _ in range(num_layers)])
        self.out_norm = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.skip = nn.Linear(d_model, out_dim)

        # Auxiliary training-only full-grid reconstructor (skipped at inference)
        n_full = recon_grid_hw[0] * recon_grid_hw[1]
        self.recon_queries = nn.Parameter(torch.randn(1, n_full, d_model) * 0.02)
        self.recon_q_norm = RMSNorm(d_model)
        self.recon_kv_norm = RMSNorm(d_model)
        self.recon_cross_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.recon_proj = nn.Linear(d_model, out_dim)

    def forward(
        self,
        h_q: torch.Tensor,
        level_idx: int | torch.Tensor,
        *,
        return_full_recon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz = h_q.shape[0]
        if isinstance(level_idx, int):
            lvl = torch.full((bsz,), level_idx, device=h_q.device, dtype=torch.long)
        else:
            lvl = level_idx.to(device=h_q.device, dtype=torch.long)
        r_emb = self.rate_emb(lvl).unsqueeze(1).to(h_q.dtype)
        x = h_q + r_emb + self.pos_dec.to(h_q.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)
        pred_prefix = self.mlp(x) + self.skip(x)

        pred_full = None
        if return_full_recon:
            rq = self.recon_q_norm(self.recon_queries.expand(bsz, -1, -1).to(x.dtype))
            rkv = self.recon_kv_norm(x)
            rec = self.recon_cross_attn(rq, rkv, rkv, need_weights=False)[0]
            pred_full = self.recon_proj(rec)
        return pred_prefix, pred_full


class NeuralVisualMemoryModel(nn.Module):
    """End-to-end differentiable Zero-Decode Visual Memory Compressor."""

    def __init__(
        self,
        *,
        quantizer_type: str = "mlfq",
        in_dim: int = 2048,
        d_model: int = 512,
        num_queries: int = 32,
        num_heads: int = 8,
        enc_layers: int = 2,
        dec_layers: int = 2,
        rvq_groups: int = 4,
        rvq_stages: int = 16,
        rvq_codebook_size: int = 256,
    ) -> None:
        super().__init__()
        if quantizer_type not in ("mlfq", "rvq_rans"):
            raise ValueError(f"Unsupported quantizer_type: {quantizer_type!r}")
        self.quantizer_type = quantizer_type
        self.in_dim = in_dim
        self.d_model = d_model
        self.num_queries = num_queries
        self.query_grid_hw = query_grid_for_k(num_queries)
        self.rvq_groups = rvq_groups
        self.rvq_stages = rvq_stages
        self.rvq_codebook_size = rvq_codebook_size

        self.encoder = PerceiverResampler(
            in_dim=in_dim,
            d_model=d_model,
            num_queries=num_queries,
            num_heads=num_heads,
            num_layers=enc_layers,
        )
        if quantizer_type == "mlfq":
            self.quantizer: nn.Module = MlfqBottleneck(d_model=d_model, num_queries=num_queries)
            num_levels = len(self.quantizer.budgets)
        else:
            self.quantizer = GroupRvqBottleneck(
                d_model=d_model,
                num_queries=num_queries,
                num_groups=rvq_groups,
                num_stages=rvq_stages,
                codebook_size=rvq_codebook_size,
            )
            num_levels = MAX_RVQ_DEPTH_LEVELS

        self.decoder = SoftPrefixDecoder(
            d_model=d_model,
            out_dim=in_dim,
            num_queries=num_queries,
            num_heads=num_heads,
            num_layers=dec_layers,
            num_rate_levels=num_levels,
        )

    def config_dict(self) -> dict[str, Any]:
        return {
            "quantizer_type": self.quantizer_type,
            "in_dim": self.in_dim,
            "d_model": self.d_model,
            "num_queries": self.num_queries,
            "query_grid_hw": list(self.query_grid_hw),
            "rvq_groups": self.rvq_groups,
            "rvq_stages": self.rvq_stages,
            "rvq_codebook_size": self.rvq_codebook_size,
        }

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        grid_hw: tuple[int, int] | None = None,
        budget_bytes: int | None = None,
        d_active: int | None = None,
        s_active: int | None = None,
        return_full_recon: bool = True,
    ) -> dict[str, Any]:
        h = self.encoder(tokens, grid_hw=grid_hw)
        if self.quantizer_type == "mlfq":
            q_mod: MlfqBottleneck = self.quantizer  # type: ignore[assignment]
            if d_active is None:
                lvl_idx, d_eff = q_mod.bits_for_budget(budget_bytes or 1024)
            else:
                d_eff = d_active
                lvl_idx = q_mod.level_for_bits(d_eff)
            h_q, z_code, q_loss, _ = q_mod(h, d_active=d_eff)
        else:
            r_mod: GroupRvqBottleneck = self.quantizer  # type: ignore[assignment]
            s_eff = s_active if s_active is not None else r_mod.num_stages
            lvl_idx = r_mod.level_for_stages(s_eff)
            h_q, z_code, q_loss = r_mod(h, s_active=s_eff)

        pred_prefix, pred_full = self.decoder(h_q, lvl_idx, return_full_recon=return_full_recon)
        return {
            "pred_prefix": pred_prefix,
            "pred_full": pred_full,
            "q_loss": q_loss,
            "z_code": z_code,
            "level_idx": lvl_idx,
            "grid_hw": self.query_grid_hw,
        }

    @torch.no_grad()
    def encode_tokens(
        self,
        tokens: np.ndarray,
        budget_bytes: int,
        *,
        grid_hw: tuple[int, int] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Encode single image tokens ``(N, D)`` strictly within ``budget_bytes``."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        t_in = torch.from_numpy(np.asarray(tokens, dtype=np.float32)).unsqueeze(0).to(device=device, dtype=dtype)
        h = self.encoder(t_in, grid_hw=grid_hw)

        if self.quantizer_type == "mlfq":
            q_mod: MlfqBottleneck = self.quantizer  # type: ignore[assignment]
            lvl_idx, d_eff = q_mod.bits_for_budget(budget_bytes)
            _, z_bin, _, _ = q_mod(h, d_active=d_eff)
            bits_01 = (z_bin[0].detach().cpu().numpy() > 0).astype(np.uint8)
            payload = q_mod.serialize_bits(bits_01, d_eff, lvl_idx)
            # If rANS unexpectedly inflated? No, serialize_bits takes min(packed, rans).
            if len(payload) > budget_bytes:
                raise RuntimeError(f"MLFQ payload exceeded budget: {len(payload)} > {budget_bytes}")
            meta = {
                "quantizer_type": "mlfq",
                "num_visual_tokens": self.num_queries,
                "pooled_grid_hw": self.query_grid_hw,
                "d_active_bits": d_eff,
                "level_idx": lvl_idx,
                "stored_bytes": len(payload),
                "mode": "mlfq_rans4" if payload[2] == MODE_MLFQ_RANS4 else "mlfq_packed",
            }
            return payload, meta

        r_mod: GroupRvqBottleneck = self.quantizer  # type: ignore[assignment]
        _, idx_t, _ = r_mod(h, s_active=r_mod.num_stages)
        idx_np = idx_t[0].detach().cpu().numpy().astype(np.uint8)
        payload, s_used = r_mod.serialize_indices(idx_np, budget_bytes)
        if len(payload) > budget_bytes:
            raise RuntimeError(f"RVQ payload exceeded budget: {len(payload)} > {budget_bytes}")
        meta = {
            "quantizer_type": "rvq_rans",
            "num_visual_tokens": self.num_queries,
            "pooled_grid_hw": self.query_grid_hw,
            "s_active": s_used,
            "level_idx": r_mod.level_for_stages(s_used),
            "stored_bytes": len(payload),
            "mode": "rvq_rans" if payload[2] == MODE_RVQ_RANS else "rvq_raw",
        }
        return payload, meta

    @torch.no_grad()
    def decode_payload(self, payload: bytes) -> tuple[np.ndarray, dict[str, Any]]:
        """Decode bitstream payload directly into ``(K, 2048)`` float32 soft-prefix embeddings."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if self.quantizer_type == "mlfq":
            q_mod: MlfqBottleneck = self.quantizer  # type: ignore[assignment]
            bits_01, d_eff, lvl_idx = q_mod.deserialize_bits(payload)
            h_q = q_mod.decode_bits(bits_01, d_eff, device=device, dtype=dtype)
            pred_prefix, _ = self.decoder(h_q, lvl_idx, return_full_recon=False)
            arr = pred_prefix[0].detach().to("cpu", dtype=torch.float32).numpy()
            return np.ascontiguousarray(arr), {
                "num_visual_tokens": self.num_queries,
                "pooled_grid_hw": self.query_grid_hw,
                "d_active_bits": d_eff,
                "level_idx": lvl_idx,
            }

        r_mod: GroupRvqBottleneck = self.quantizer  # type: ignore[assignment]
        idx_np, s_used, lvl_idx = r_mod.deserialize_indices(payload)
        h_q = r_mod.decode_indices(idx_np, device=device, dtype=dtype)
        pred_prefix, _ = self.decoder(h_q, lvl_idx, return_full_recon=False)
        arr = pred_prefix[0].detach().to("cpu", dtype=torch.float32).numpy()
        return np.ascontiguousarray(arr), {
            "num_visual_tokens": self.num_queries,
            "pooled_grid_hw": self.query_grid_hw,
            "s_active": s_used,
            "level_idx": lvl_idx,
        }

    @torch.no_grad()
    def encode_latent_state(self, tokens: np.ndarray, *, grid_hw: tuple[int, int] | None = None) -> np.ndarray:
        """Return raw discrete per-token latent state for cross-frame delta comparison.

        - For ``mlfq``: ``(K, d_max_bits)`` uint8 {0, 1}.
        - For ``rvq_rans``: ``(K, S_max, G)`` uint8 codebook indices.
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        t_in = torch.from_numpy(np.asarray(tokens, dtype=np.float32)).unsqueeze(0).to(device=device, dtype=dtype)
        h = self.encoder(t_in, grid_hw=grid_hw)
        if self.quantizer_type == "mlfq":
            q_mod: MlfqBottleneck = self.quantizer  # type: ignore[assignment]
            _, z_bin, _, _ = q_mod(h, d_active=q_mod.d_max_bits)
            return (z_bin[0].detach().cpu().numpy() > 0).astype(np.uint8)
        r_mod: GroupRvqBottleneck = self.quantizer  # type: ignore[assignment]
        _, idx_t, _ = r_mod(h, s_active=r_mod.num_stages)
        return idx_t[0].detach().cpu().numpy().astype(np.uint8)

    @torch.no_grad()
    def decode_latent_state(self, z_state: np.ndarray, *, d_active: int | None = None, s_active: int | None = None) -> np.ndarray:
        """Decode discrete latent state ``z_state`` into ``(K, 2048)`` soft-prefix embeddings."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if self.quantizer_type == "mlfq":
            q_mod: MlfqBottleneck = self.quantizer  # type: ignore[assignment]
            d_eff = q_mod.d_max_bits if d_active is None else int(d_active)
            lvl_idx = q_mod.level_for_bits(d_eff)
            h_q = q_mod.decode_bits(z_state[:, :d_eff], d_eff, device=device, dtype=dtype)
        else:
            r_mod: GroupRvqBottleneck = self.quantizer  # type: ignore[assignment]
            s_eff = r_mod.num_stages if s_active is None else int(s_active)
            lvl_idx = r_mod.level_for_stages(s_eff)
            h_q = r_mod.decode_indices(z_state[:, :s_eff, :], device=device, dtype=dtype)
        pred_prefix, _ = self.decoder(h_q, lvl_idx, return_full_recon=False)
        return np.ascontiguousarray(pred_prefix[0].detach().to("cpu", dtype=torch.float32).numpy())

    @torch.no_grad()
    def encode_delta_tokens(
        self,
        z_cur: np.ndarray,
        z_ref: np.ndarray,
        budget_bytes: int,
        *,
        slot_id: int = 0,
        dup_thresh: float = 0.94,
        kf_thresh: float = 0.72,
    ) -> tuple[bytes, dict[str, Any]]:
        """Cross-frame semantic residual / delta-token encoder strictly within ``budget_bytes``.

        - Duplicate frame (sim >= dup_thresh): 3-byte pointer (``b"ZD"``).
        - Partial change (kf_thresh <= sim < dup_thresh): 8-byte header + bitmask +
          top-changed tokens fitting strictly inside ``budget_bytes`` (``b"ZP"``).
        - Scene cut (sim < kf_thresh): full keyframe (``b"ZV"``).
        """
        k = int(z_cur.shape[0])
        if self.quantizer_type == "mlfq":
            d_cur = int(z_cur.shape[1])
            d_ref = int(z_ref.shape[1])
            d_cmp = min(d_cur, d_ref)
            diff_mat = z_cur[:, :d_cmp] != z_ref[:, :d_cmp]
            per_tok_diff = diff_mat.mean(axis=1).astype(np.float32)  # fraction of flipped bits
            # Exact binary cosine similarity in {-1, +1}: 1 - 2 * hamming_frac
            sim = float(1.0 - 2.0 * diff_mat.mean())
        else:
            s_cmp = min(int(z_cur.shape[1]), int(z_ref.shape[1]))
            match_mat = (z_cur[:, :s_cmp, :] == z_ref[:, :s_cmp, :]).astype(np.float32)
            # Early stages carry coarser semantics -> weight them slightly higher
            weights = np.linspace(1.5, 0.5, s_cmp, dtype=np.float32)[None, :, None]
            sim = float((match_mat * weights).sum() / max(float((np.ones_like(match_mat) * weights).sum()), 1e-6))
            per_tok_diff = (1.0 - match_mat).mean(axis=(1, 2)).astype(np.float32)

        if sim >= dup_thresh:
            payload = DELTA_MAGIC_DUP + struct.pack(">B", int(slot_id) & 0xFF)
            return payload, {"frame_type": "dup", "sim": sim, "n_changed": 0, "stored_bytes": len(payload)}

        mask_bytes = (k + 7) // 8
        avail_body = budget_bytes - HEADER_BYTES - mask_bytes
        if sim >= kf_thresh and avail_body >= 8:
            # Select top-changed tokens whose per-token update fits strictly inside avail_body.
            order = np.argsort(-per_tok_diff, kind="mergesort")
            n_nonzero = int(np.sum(per_tok_diff > 0.0))
            if self.quantizer_type == "mlfq":
                q_mod: MlfqBottleneck = self.quantizer  # type: ignore[assignment]
                d_bits = min(d_ref, d_cur, q_mod.d_max_bits)
                # Try keeping full d_bits for fewer tokens first, else shrink d_bits
                chosen_k = 0
                chosen_d = d_bits
                for cand_d in (d_bits, d_bits // 2, d_bits // 4):
                    cand_d = max(8, (cand_d // 8) * 8)
                    bytes_per_tok = max(1, (cand_d + 7) // 8)
                    max_tok = min(n_nonzero, avail_body // bytes_per_tok)
                    if max_tok >= max(1, min(n_nonzero, 2)):
                        chosen_k = max_tok
                        chosen_d = cand_d
                        break
                if chosen_k > 0:
                    sel = sorted(order[:chosen_k].tolist())
                    mask = np.zeros(k, dtype=np.uint8)
                    mask[sel] = 1
                    mask_packed = np.packbits(mask, bitorder="big").tobytes()
                    sel_bits = z_cur[sel, :chosen_d].reshape(-1)
                    body = pack_bits(sel_bits, 1)
                    hdr = DELTA_MAGIC_PARTIAL + struct.pack(">BBBBH", MODE_MLFQ_PACKED, k, chosen_k, int(slot_id) & 0xFF, chosen_d)
                    payload = hdr + mask_packed + body
                    if len(payload) <= budget_bytes:
                        return payload, {
                            "frame_type": "delta",
                            "sim": sim,
                            "n_changed": chosen_k,
                            "changed_indices": sel,
                            "d_active_delta": chosen_d,
                            "stored_bytes": len(payload),
                        }
            else:
                r_mod: GroupRvqBottleneck = self.quantizer  # type: ignore[assignment]
                s_max = min(int(z_cur.shape[1]), int(z_ref.shape[1]))
                g = int(z_cur.shape[2])
                chosen_k = 0
                chosen_s = 0
                for cand_s in (s_max, max(1, s_max // 2), max(1, s_max // 4), 1):
                    bytes_per_tok = cand_s * g
                    max_tok = min(n_nonzero, avail_body // bytes_per_tok)
                    if max_tok >= max(1, min(n_nonzero, 2)):
                        chosen_k = max_tok
                        chosen_s = cand_s
                        break
                if chosen_k > 0:
                    sel = sorted(order[:chosen_k].tolist())
                    mask = np.zeros(k, dtype=np.uint8)
                    mask[sel] = 1
                    mask_packed = np.packbits(mask, bitorder="big").tobytes()
                    body = z_cur[sel, :chosen_s, :].astype(np.uint8).tobytes()
                    hdr = DELTA_MAGIC_PARTIAL + struct.pack(">BBBBH", MODE_RVQ_RAW, k, chosen_k, int(slot_id) & 0xFF, chosen_s)
                    payload = hdr + mask_packed + body
                    if len(payload) <= budget_bytes:
                        return payload, {
                            "frame_type": "delta",
                            "sim": sim,
                            "n_changed": chosen_k,
                            "changed_indices": sel,
                            "s_active_delta": chosen_s,
                            "stored_bytes": len(payload),
                        }

        # Fallback: full keyframe within budget_bytes
        if self.quantizer_type == "mlfq":
            q_mod = self.quantizer  # type: ignore[assignment]
            lvl_idx, d_eff = q_mod.bits_for_budget(budget_bytes)
            payload = q_mod.serialize_bits(z_cur[:, :d_eff], d_eff, lvl_idx)
        else:
            r_mod = self.quantizer  # type: ignore[assignment]
            payload, _ = r_mod.serialize_indices(z_cur, budget_bytes)
        if len(payload) > budget_bytes:
            raise RuntimeError(f"Delta fallback keyframe exceeded budget: {len(payload)} > {budget_bytes}")
        return payload, {"frame_type": "keyframe", "sim": sim, "n_changed": k, "stored_bytes": len(payload)}

    @torch.no_grad()
    def decode_delta_tokens(self, payload: bytes, z_ref: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Decode delta/dup/keyframe packet.

        Returns ``(soft_prefix_embeds (K, 2048), updated_z_state)``.
        """
        magic = payload[:2]
        if magic == DELTA_MAGIC_DUP:
            if z_ref is None:
                raise ValueError("Decoding duplicate frame packet requires z_ref")
            return self.decode_latent_state(z_ref), z_ref.copy()

        if magic == DELTA_MAGIC_PARTIAL:
            if z_ref is None:
                raise ValueError("Decoding delta frame packet requires z_ref")
            mode, k, n_changed, _slot_id, param16 = struct.unpack(">BBBBH", payload[2:8])
            mask_bytes = (k + 7) // 8
            mask_bits = np.unpackbits(np.frombuffer(payload[8 : 8 + mask_bytes], dtype=np.uint8), bitorder="big")[:k]
            sel = np.flatnonzero(mask_bits == 1)
            if sel.size != n_changed:
                raise ValueError(f"Delta mask count mismatch: {sel.size} != {n_changed}")
            body = payload[8 + mask_bytes :]
            z_out = z_ref.copy()
            if mode == MODE_MLFQ_PACKED:
                d_delta = int(param16)
                vals = unpack_bits(body, n_changed * d_delta, 1).reshape(n_changed, d_delta)
                z_out[sel, :d_delta] = vals
                return self.decode_latent_state(z_out), z_out
            if mode == MODE_RVQ_RAW:
                s_delta = int(param16)
                g = int(z_ref.shape[2])
                vals = np.frombuffer(body[: n_changed * s_delta * g], dtype=np.uint8).reshape(n_changed, s_delta, g)
                z_out[sel, :s_delta, :] = vals
                return self.decode_latent_state(z_out), z_out
            raise ValueError(f"Unsupported delta mode {mode}")

        if magic == DELTA_MAGIC_FULL:
            embeds, _ = self.decode_payload(payload)
            if self.quantizer_type == "mlfq":
                q_mod: MlfqBottleneck = self.quantizer  # type: ignore[assignment]
                bits_01, d_eff, _ = q_mod.deserialize_bits(payload)
                z_new = np.zeros((self.num_queries, q_mod.d_max_bits), dtype=np.uint8)
                z_new[:, :d_eff] = bits_01
                return embeds, z_new
            r_mod: GroupRvqBottleneck = self.quantizer  # type: ignore[assignment]
            idx_np, _, _ = r_mod.deserialize_indices(payload)
            return embeds, idx_np

        raise ValueError(f"Unknown delta packet magic: {magic!r}")


def load_neural_codec_checkpoint(path: str, device: str | torch.device = "cpu") -> NeuralVisualMemoryModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = NeuralVisualMemoryModel(
        quantizer_type=cfg["quantizer_type"],
        in_dim=cfg["in_dim"],
        d_model=cfg["d_model"],
        num_queries=cfg["num_queries"],
        rvq_groups=cfg.get("rvq_groups", 4),
        rvq_stages=cfg.get("rvq_stages", 16),
        rvq_codebook_size=cfg.get("rvq_codebook_size", 256),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


@dataclass
class _CachedTokens:
    tokens: np.ndarray
    grid_hw: tuple[int, int]
    vit_ms: float


class ZeroDecodeVisualMemoryCodec(BaseCodec):
    """BaseCodec wrapper for Zero-Decode Neural Visual Memory Compression."""

    def __init__(
        self,
        model: NeuralVisualMemoryModel,
        method_name: str = "neural_zero_decode",
        image_size: int = 256,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    ) -> None:
        super().__init__(method_name=method_name, image_size=image_size)
        self.model = model
        self.model_name = model_name
        self._qa_adapter = None
        self._token_cache: dict[str, _CachedTokens] = {}

    def _get_adapter(self):
        if self._qa_adapter is None:
            from visual_memory_benchmark.models.hf_adapters import Qwen25VlMemoryQa

            self._qa_adapter = Qwen25VlMemoryQa(model_name=self.model_name)
        return self._qa_adapter

    def _extract(self, sample: SceneSample) -> _CachedTokens:
        cached = self._token_cache.get(sample.sample_id)
        if cached is not None:
            return cached
        tokens, info = self._get_adapter().extract_visual_tokens(sample.image)
        grid_thw = info.get("grid_thw")
        if grid_thw and len(grid_thw) > 0 and len(grid_thw[0]) == 3:
            grid_hw = (int(grid_thw[0][1]) // 2, int(grid_thw[0][2]) // 2)
        else:
            side = int(round(math.sqrt(tokens.shape[0])))
            grid_hw = (side, side)
        cached = _CachedTokens(tokens=tokens, grid_hw=grid_hw, vit_ms=float(info.get("vit_ms", 0.0)))
        self._token_cache[sample.sample_id] = cached
        return cached

    def encode(self, sample: SceneSample, budget_bytes: int) -> EncodedArtifact:
        t0 = perf_counter()
        feat = self._extract(sample)
        payload, meta = self.model.encode_tokens(feat.tokens, budget_bytes, grid_hw=feat.grid_hw)
        meta["vit_ms"] = feat.vit_ms
        meta["encode_ms"] = (perf_counter() - t0) * 1000.0
        return EncodedArtifact(method_name=self.method_name, payload=payload, aux=meta)

    def decode(self, artifact: EncodedArtifact) -> np.ndarray:
        t0 = perf_counter()
        embeds, meta = self.model.decode_payload(artifact.payload)
        artifact.aux["decode_ms"] = (perf_counter() - t0) * 1000.0
        artifact.aux.update(meta)
        return embeds
