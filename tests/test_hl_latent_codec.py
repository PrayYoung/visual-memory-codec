from __future__ import annotations

from unittest import mock

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch

from visual_memory_benchmark.codecs.hl_latent_codec import (
    FROZEN_HL_CONFIG,
    FROZEN_LOSSLESS_4BIT_MODEL,
    LL4_MODE_GEN2,
    LL4_MODE_GEN3,
    _build_gen1_freqs,
    _decode_multictx_laplace_rans,
    _encode_multictx_laplace_rans,
    compress_4bit_gen1,
    compress_4bit_model,
    compress_4bit_raw,
    compress_latent_hl_rans,
    compress_temporal_latent_stream,
    decompress_4bit_gen1,
    decompress_4bit_model,
    decompress_latent_hl_rans,
    decompress_temporal_latent_stream,
    fit_lossless_4bit_model,
    quantize_latent_4bit,
)
from visual_memory_benchmark.codecs.latent_compression import (
    SUPPORTED_MODES,
    compress_latent,
    decompress_latent_numpy,
)
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.types import SceneSample


def _make_smooth_latent(shape: tuple[int, int, int] = (4, 32, 32), seed: int = 7, sigma: float = 1.8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal(shape).astype(np.float32)
    out = np.empty_like(raw)
    # Induce realistic cross-channel correlation
    base = gaussian_filter(raw[0], sigma=sigma)
    for c in range(shape[0]):
        smoothed = gaussian_filter(raw[c], sigma=sigma)
        mixed = 0.65 * smoothed + 0.35 * ((-1) ** c) * base
        out[c] = (mixed - mixed.mean()) / max(mixed.std(), 1e-6)
    return out


def _latent_psnr(ref: np.ndarray, rec: np.ndarray) -> float:
    mse = float(np.mean((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    dr = max(float(ref.max() - ref.min()), 1.0)
    return float(10.0 * np.log10((dr * dr) / mse))


def test_lossless_4bit_frozen_and_generations_bit_exact():
    train = [quantize_latent_4bit(_make_smooth_latent((4, 32, 32), seed=i))[0] for i in range(4)]
    f_g1 = _build_gen1_freqs(train)
    m_g2 = fit_lossless_4bit_model(train, (0, 1, 2, 3), extended_spatial=False, rich_features=False, use_prev_err_ctx=False, mode_id=LL4_MODE_GEN2)
    m_g3 = fit_lossless_4bit_model(train, (3, 0, 2, 1), extended_spatial=True, rich_features=False, use_prev_err_ctx=True, mode_id=LL4_MODE_GEN3)

    for hw in ((32, 32), (48, 48)):
        q4, _, _ = quantize_latent_4bit(_make_smooth_latent((4, hw[0], hw[1]), seed=101))
        assert np.array_equal(q4, decompress_4bit_gen1(compress_4bit_gen1(q4, f_g1), f_g1))
        assert np.array_equal(q4, decompress_4bit_model(compress_4bit_model(q4, m_g2), m_g2))
        assert np.array_equal(q4, decompress_4bit_model(compress_4bit_model(q4, m_g3), m_g3))
        pl_g4 = compress_4bit_model(q4, FROZEN_LOSSLESS_4BIT_MODEL)
        assert np.array_equal(q4, decompress_4bit_model(pl_g4, FROZEN_LOSSLESS_4BIT_MODEL))
        assert len(pl_g4) < len(compress_4bit_raw(q4))


def test_multictx_laplace_rans_escapes_and_all_zero_and_all_partitions():
    for pmode in ("4band", "8band", "2ch_4band", "4ch_4band", "4band_prevnz", "4band_parentnz"):
        # All zeros
        zeros = np.zeros((4, 16, 16), dtype=np.int32)
        blob_z = _encode_multictx_laplace_rans(zeros, pmode, 1.35)
        assert np.array_equal(zeros, _decode_multictx_laplace_rans(blob_z, 4, 16, 16, pmode, 1.35))

        # Large escape values (> 63 and < -63), including DC parent (0, 0) for 4band_parentnz
        q = np.zeros((4, 16, 16), dtype=np.int32)
        q[0, 0, 0] = 250
        q[0, 0, 1] = -140
        q[1, 1, 1] = 80
        q[2, 5, 7] = -75
        q[3, 12, 10] = 3
        blob = _encode_multictx_laplace_rans(q, pmode, 1.35)
        rec = _decode_multictx_laplace_rans(blob, 4, 16, 16, pmode, 1.35)
        assert np.array_equal(q, rec), f"Mismatch for partition_mode={pmode}"


def test_hl_rans_wired_budget_and_monotonic_psnr():
    assert "hl_rans" in SUPPORTED_MODES
    lat = _make_smooth_latent((4, 32, 32), seed=55)
    prev_psnr = -1.0
    for b in (256, 512, 1024, 2048, 4096):
        pl, meta = compress_latent(lat, budget_bytes=b, mode="hl_rans")
        assert len(pl) <= b
        assert meta["mode"] == "hl_rans"
        rec, orig_hw = decompress_latent_numpy(pl)
        assert orig_hw == (32, 32)
        assert rec.shape == (4, 32, 32)
        p = _latent_psnr(lat, rec)
        assert p > prev_psnr, f"PSNR did not improve at B={b}: {p:.2f} <= {prev_psnr:.2f}"
        prev_psnr = p

    lat384 = _make_smooth_latent((4, 48, 48), seed=77)
    for b in (1024, 2048, 4096, 8192):
        pl, _ = compress_latent_hl_rans(lat384, b, cfg=FROZEN_HL_CONFIG)
        assert len(pl) <= b
        rec = decompress_latent_hl_rans(pl, cfg=FROZEN_HL_CONFIG)
        assert rec.shape == (4, 48, 48)
        assert np.isfinite(rec).all()


def test_real_visual_latent_codec_hl_rans_mocked_vae():
    lat_t = torch.from_numpy(_make_smooth_latent((4, 32, 32), seed=9)).unsqueeze(0)
    fake_img = Image.new("RGB", (256, 256), color=(120, 140, 160))
    with mock.patch("visual_memory_benchmark.codecs.real_visual_latent.SdvVaeAdapter") as mock_vae_cls:
        mock_vae = mock_vae_cls.return_value
        mock_vae.encode.return_value = lat_t
        mock_vae.decode.return_value = fake_img
        codec = RealVisualLatentCodec(method_name="latent_hl_rans", image_size=256, compression_mode="hl_rans")
        sample = SceneSample(sample_id="s0", image=fake_img, objects=None, metadata={})
        art = codec.encode(sample, budget_bytes=1024)
        assert len(art.payload) <= 1024
        assert art.aux["mode"] == "hl_rans"
        out_img = codec.decode(art)
        assert out_img.size == (256, 256)
        assert mock_vae.decode.call_count == 1


def test_temporal_latent_stream_budget_and_packet_types():
    base_a = _make_smooth_latent((4, 32, 32), seed=1)
    base_b = _make_smooth_latent((4, 32, 32), seed=2)
    # Build a 10-frame stream with exact dup, partial spatial change (tile_delta), and scene cut (keyframe)
    partial = base_a.copy()
    partial[:, :8, :8] += 2.5
    stream = np.stack([
        base_a,
        base_a + 0.01,   # dup
        partial,         # partial change -> tile_delta when slack available
        base_a,          # dup
        base_b,          # keyframe (scene cut)
        base_b + 0.01,   # dup
        base_b,          # dup
        base_a,          # dup back to ref 0
        partial,         # tile_delta or dup
        base_b,          # dup
    ], axis=0).astype(np.float32)

    for total_b in (2048, 4096):
        pkts, meta = compress_temporal_latent_stream(
            stream, total_b, sim_threshold=0.90, dup_mse_thresh=0.02, kf_indices=[0, 4], cfg=FROZEN_HL_CONFIG
        )
        assert len(pkts) == stream.shape[0]
        assert sum(len(p) for p in pkts) == meta["total_bytes"]
        assert meta["total_bytes"] <= total_b
        assert meta["n_keyframes"] == 2
        assert meta["n_tile_deltas"] >= 1
        assert meta["n_dups"] >= 1
        recs = decompress_temporal_latent_stream(pkts, cfg=FROZEN_HL_CONFIG)
        assert recs.shape == stream.shape
        assert np.isfinite(recs).all()
