from __future__ import annotations

import numpy as np

from visual_memory_benchmark.codecs.vlm_soft_prefix import (
    PcaBasis,
    compress_visual_tokens,
    decompress_visual_tokens,
)


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    return float(np.mean(np.sum(an * bn, axis=1)))


def test_soft_prefix_zero_training_budgets():
    rng = np.random.default_rng(10)
    # Typical Qwen2.5-VL 256x256 token grid: ~81 tokens, D=2048 -> at >=512 B full D fits
    tokens = rng.standard_normal((64, 512)).astype(np.float32)
    for budget in (256, 512, 1024, 2048, 4096, 8192):
        payload, meta = compress_visual_tokens(tokens, budget_bytes=budget)
        assert len(payload) <= budget
        recon = decompress_visual_tokens(payload)
        assert recon.shape == (meta["num_visual_tokens"], 512)
        assert np.all(np.isfinite(recon))

    # At high budget (8192 B), reconstructed pooled tokens should have high cosine similarity
    payload, meta = compress_visual_tokens(tokens, budget_bytes=8192)
    recon = decompress_visual_tokens(payload)
    # Re-pool reference with identical k
    k = meta["num_visual_tokens"]
    edges = np.linspace(0, tokens.shape[0], k + 1)
    ref = np.stack([tokens[int(np.floor(edges[i])):max(int(np.ceil(edges[i + 1])), int(np.floor(edges[i])) + 1)].mean(axis=0) for i in range(k)])
    assert _cosine_mean(ref, recon) > 0.75


def test_soft_prefix_pca_basis_all_budgets():
    rng = np.random.default_rng(2026)
    d = 512
    true_rank = 64
    # Low-rank subspace tokens simulating correlated visual embeddings
    q, _ = np.linalg.qr(rng.standard_normal((d, true_rank)).astype(np.float32))
    mean = rng.standard_normal((d,)).astype(np.float32) * 0.2
    coeffs = rng.standard_normal((64, true_rank)).astype(np.float32)
    tokens = coeffs @ q.T + mean[None, :]
    basis = PcaBasis(mean=mean, components=q)

    for budget in (256, 512, 1024, 2048, 4096, 8192):
        payload, meta = compress_visual_tokens(tokens, budget_bytes=budget, pca_basis=basis)
        assert len(payload) <= budget
        recon = decompress_visual_tokens(payload, pca_basis=basis)
        assert recon.shape == (meta["num_visual_tokens"], d)
        assert np.all(np.isfinite(recon))

    # At 8192 B all 64 tokens x 64 PCA dims should reconstruct near-losslessly
    payload, meta = compress_visual_tokens(tokens, budget_bytes=8192, pca_basis=basis)
    recon = decompress_visual_tokens(payload, pca_basis=basis)
    assert meta["num_visual_tokens"] == 64
    assert _cosine_mean(tokens, recon) > 0.90


def test_soft_prefix_2d_spatial_pooling():
    from visual_memory_benchmark.codecs.vlm_soft_prefix import _pool_tokens

    # 8x8 spatial grid where each 2x2 block has a distinct constant vector
    grid = np.zeros((8, 8, 4), dtype=np.float32)
    for by in range(4):
        for bx in range(4):
            val = by * 4 + bx + 1
            grid[by * 2 : by * 2 + 2, bx * 2 : bx * 2 + 2, :] = float(val)
    tokens = grid.reshape(64, 4)
    pooled = _pool_tokens(tokens, 16, grid_hw=(8, 8))
    assert pooled.shape == (16, 4)
    expected = np.arange(1, 17, dtype=np.float32)[:, None] * np.ones((1, 4), dtype=np.float32)
    assert np.allclose(pooled, expected, atol=1e-6)
