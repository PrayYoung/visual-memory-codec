from __future__ import annotations

import numpy as np
import pytest
import torch

from visual_memory_benchmark.codecs.neural_visual_memory import (
    NeuralVisualMemoryModel,
    assert_disjoint_image_ids,
    mlfq_bit_schedule,
    query_grid_for_k,
)


def _tiny_model(quantizer_type: str, num_queries: int) -> NeuralVisualMemoryModel:
    torch.manual_seed(42)
    return NeuralVisualMemoryModel(
        quantizer_type=quantizer_type,
        in_dim=64,
        d_model=64,
        num_queries=num_queries,
        num_heads=4,
        enc_layers=1,
        dec_layers=1,
        rvq_groups=4,
        rvq_stages=16,
        rvq_codebook_size=256,
    )


@pytest.mark.parametrize("k", [8, 16, 32, 64])
def test_mlfq_budgets_and_roundtrip(k: int):
    model = _tiny_model("mlfq", k)
    model.eval()
    rng = np.random.default_rng(100 + k)
    tokens = rng.standard_normal((256, 64)).astype(np.float32)

    budgets = (256, 512, 1024, 2048, 4096) if k != 8 else (256, 512, 1024, 2048)
    for b in budgets:
        payload, meta = model.encode_tokens(tokens, b, grid_hw=(16, 16))
        assert len(payload) <= b, f"K={k}, B={b}: {len(payload)} > {b}"
        assert meta["stored_bytes"] == len(payload)
        decoded, dmeta = model.decode_payload(payload)
        assert decoded.shape == (k, 64)
        assert dmeta["d_active_bits"] == meta["d_active_bits"]

        # Exact forward-pass parity for the active prefix bit width
        with torch.no_grad():
            t_in = torch.from_numpy(tokens).unsqueeze(0)
            out = model(t_in, grid_hw=(16, 16), d_active=meta["d_active_bits"], return_full_recon=False)
            fwd = out["pred_prefix"][0].numpy()
        assert np.allclose(decoded, fwd, atol=1e-5)


@pytest.mark.parametrize("k", [16, 32])
def test_rvq_rans_budgets_and_roundtrip(k: int):
    model = _tiny_model("rvq_rans", k)
    model.eval()
    rng = np.random.default_rng(200 + k)
    tokens = rng.standard_normal((256, 64)).astype(np.float32)

    for b in (256, 512, 1024, 2048, 4096):
        payload, meta = model.encode_tokens(tokens, b, grid_hw=(16, 16))
        assert len(payload) <= b, f"RVQ K={k}, B={b}: {len(payload)} > {b}"
        decoded, dmeta = model.decode_payload(payload)
        assert decoded.shape == (k, 64)
        assert dmeta["s_active"] == meta["s_active"]

        with torch.no_grad():
            t_in = torch.from_numpy(tokens).unsqueeze(0)
            out = model(t_in, grid_hw=(16, 16), s_active=meta["s_active"], return_full_recon=False)
            fwd = out["pred_prefix"][0].numpy()
        assert np.allclose(decoded, fwd, atol=1e-5)


@pytest.mark.parametrize("qtype", ["mlfq", "rvq_rans"])
def test_ste_gradient_flow(qtype: str):
    model = _tiny_model(qtype, 32)
    model.train()
    x = torch.randn(2, 256, 64)
    if qtype == "mlfq":
        out = model(x, grid_hw=(16, 16), d_active=124, return_full_recon=True)
    else:
        out = model(x, grid_hw=(16, 16), s_active=4, return_full_recon=True)

    loss = out["pred_prefix"].pow(2).mean() + out["pred_full"].pow(2).mean() + out["q_loss"]
    loss.backward()

    enc_grad = model.encoder.in_proj.weight.grad
    dec_grad = model.decoder.skip.weight.grad
    assert enc_grad is not None and torch.isfinite(enc_grad).all() and enc_grad.abs().sum().item() > 0.0
    assert dec_grad is not None and torch.isfinite(dec_grad).all() and dec_grad.abs().sum().item() > 0.0


def test_mlfq_delta_tokens_roundtrip():
    model = _tiny_model("mlfq", 16)
    model.eval()
    rng = np.random.default_rng(7)
    d_max = model.quantizer.d_max_bits
    z_ref = rng.integers(0, 2, size=(16, d_max), dtype=np.uint8)

    # Case 1: duplicate frame -> 3-byte pointer
    pkt_dup, meta_dup = model.encode_delta_tokens(z_ref.copy(), z_ref, budget_bytes=256, slot_id=3)
    assert meta_dup["frame_type"] == "dup"
    assert len(pkt_dup) == 3
    emb_dup, z_dup = model.decode_delta_tokens(pkt_dup, z_ref)
    assert np.array_equal(z_dup, z_ref)
    assert emb_dup.shape == (16, 64)

    # Case 2: partial change (2 of 16 tokens flipped -> ~87.5% global sim -> delta packet)
    z_cur = z_ref.copy()
    z_cur[2] ^= 1
    z_cur[11] ^= 1
    pkt_delta, meta_delta = model.encode_delta_tokens(z_cur, z_ref, budget_bytes=512, slot_id=1)
    assert meta_delta["frame_type"] == "delta"
    assert len(pkt_delta) <= 512
    _, z_rec = model.decode_delta_tokens(pkt_delta, z_ref)
    # Unchanged tokens must stay identical to z_ref
    for idx in range(16):
        if idx not in meta_delta["changed_indices"]:
            assert np.array_equal(z_rec[idx], z_ref[idx])
    # Changed tokens updated on active prefix
    d_d = meta_delta["d_active_delta"]
    for idx in meta_delta["changed_indices"]:
        assert np.array_equal(z_rec[idx, :d_d], z_cur[idx, :d_d])

    # Case 3: scene cut (all bits inverted -> sim=-1.0 -> full keyframe)
    z_cut = z_ref ^ 1
    pkt_kf, meta_kf = model.encode_delta_tokens(z_cut, z_ref, budget_bytes=512, slot_id=2)
    assert meta_kf["frame_type"] == "keyframe"
    assert len(pkt_kf) <= 512
    emb_kf, _ = model.decode_delta_tokens(pkt_kf, z_ref)
    assert emb_kf.shape == (16, 64)


def test_rvq_delta_tokens_roundtrip():
    model = _tiny_model("rvq_rans", 16)
    model.eval()
    rng = np.random.default_rng(19)
    z_ref = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
    z_cur = z_ref.copy()
    z_cur[0] = (z_cur[0] + 1) % 256
    z_cur[5] = (z_cur[5] + 2) % 256

    pkt_delta, meta_delta = model.encode_delta_tokens(z_cur, z_ref, budget_bytes=256, slot_id=0)
    assert meta_delta["frame_type"] == "delta"
    assert len(pkt_delta) <= 256
    _, z_rec = model.decode_delta_tokens(pkt_delta, z_ref)
    for idx in range(16):
        if idx not in meta_delta["changed_indices"]:
            assert np.array_equal(z_rec[idx], z_ref[idx])
    s_d = meta_delta["s_active_delta"]
    for idx in meta_delta["changed_indices"]:
        assert np.array_equal(z_rec[idx, :s_d, :], z_cur[idx, :s_d, :])


def test_zero_leakage_guard():
    assert_disjoint_image_ids(["1", "2", "3"], ["4", "5", "6"])
    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        assert_disjoint_image_ids(["1", "2", "3"], ["3", "4", "5"])


def test_query_grid_and_mlfq_schedule():
    assert query_grid_for_k(8) == (2, 4)
    assert query_grid_for_k(16) == (4, 4)
    assert query_grid_for_k(32) == (4, 8)
    assert query_grid_for_k(64) == (8, 8)
    for k in (8, 16, 32, 64):
        sched = mlfq_bit_schedule(k)
        for budget, bits in sched.items():
            assert 8 + (k * bits + 7) // 8 <= budget
