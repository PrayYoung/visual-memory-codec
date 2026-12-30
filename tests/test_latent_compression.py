from __future__ import annotations

from unittest import mock

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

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
from visual_memory_benchmark.codecs.latent_compression import (
    compress_latent,
    decompress_latent_numpy,
    e8_pack_indices,
    e8_quantize,
    e8_unpack_indices,
    gaussian_lloyd_max,
    rwht_forward,
    rwht_inverse,
)
from visual_memory_benchmark.codecs.real_visual_latent import RealVisualLatentCodec
from visual_memory_benchmark.models.hf_adapters import (
    deserialize_quantized_latent,
    quantize_latent,
    serialize_quantized_latent,
)
from visual_memory_benchmark.types import SceneSample


def _make_correlated_latent(shape: tuple[int, int, int] = (4, 32, 32), seed: int = 42, sigma: float = 1.6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal(shape).astype(np.float32)
    out = np.empty_like(raw)
    for c in range(shape[0]):
        smoothed = gaussian_filter(raw[c], sigma=sigma)
        smoothed = (smoothed - smoothed.mean()) / max(smoothed.std(), 1e-6)
        out[c] = smoothed
    # Inject a realistic outlier to test winsorized scaling
    out[0, 3, 5] = 8.5
    out[2, 20, 11] = -7.2
    return out


def _snr_db(ref: np.ndarray, recon: np.ndarray) -> float:
    sig = float(np.mean(ref.astype(np.float64) ** 2))
    err = float(np.mean((ref.astype(np.float64) - recon.astype(np.float64)) ** 2))
    return 10.0 * np.log10(sig / max(err, 1e-12))


def test_rans_roundtrip_edge_cases():
    rng = np.random.default_rng(123)
    cases = [
        ("zeros", np.zeros(512, dtype=np.int32), np.array([0.99, 0.01])),
        ("constant", np.full(256, 2, dtype=np.int32), np.array([0.1, 0.2, 0.5, 0.2])),
        ("uniform", rng.integers(0, 16, size=2000, dtype=np.int32), np.full(16, 1.0 / 16)),
        ("skewed", rng.choice(8, size=4096, p=[0.45, 0.25, 0.12, 0.08, 0.04, 0.03, 0.02, 0.01]),
         np.array([0.45, 0.25, 0.12, 0.08, 0.04, 0.03, 0.02, 0.01])),
    ]
    for name, syms, probs in cases:
        freqs = quantize_pmf(probs, total=RANS_PROB_SCALE)
        assert int(freqs.sum()) == RANS_PROB_SCALE
        blob = rans_encode(syms, freqs)
        decoded = rans_decode(blob, syms.size, freqs)
        assert np.array_equal(decoded, syms), f"rANS mismatch on {name}"


def test_laplace_rans_roundtrip_with_escapes():
    rng = np.random.default_rng(7)
    cases = [
        np.zeros(512, dtype=np.int32),
        np.full(128, -3, dtype=np.int32),
        np.round(rng.laplace(0.0, 2.5, size=2048)).astype(np.int32),
        np.array([0, 1, -1, 63, -63, 64, -64, 500, -1024, 12345, -99999, 0], dtype=np.int32),
    ]
    for vals in cases:
        blob = encode_laplace_rans(vals)
        decoded = decode_laplace_rans(blob, vals.size)
        assert np.array_equal(decoded, vals)


def test_bit_packing_roundtrip_all_widths():
    rng = np.random.default_rng(99)
    for bits in range(1, 9):
        for n in (1, 7, 8, 13, 255, 4096):
            arr = rng.integers(0, 1 << bits, size=n, dtype=np.uint8)
            packed = pack_bits(arr, bits)
            assert len(packed) == (n * bits + 7) // 8
            unpacked = unpack_bits(packed, n, bits)
            assert np.array_equal(unpacked, arr), f"pack/unpack failed for bits={bits}, n={n}"


def test_gaussian_lloyd_max_symmetry_and_monotonic_mse():
    rng = np.random.default_rng(0)
    z = rng.standard_normal(50000).astype(np.float32)
    prev_mse = float("inf")
    for bits in range(1, 7):
        centroids, boundaries, probs = gaussian_lloyd_max(bits)
        assert np.allclose(centroids, -centroids[::-1], atol=1e-5)
        assert np.isclose(probs.sum(), 1.0, atol=1e-5)
        idx = np.searchsorted(boundaries, z)
        mse = float(np.mean((z - centroids[idx]) ** 2))
        assert mse < prev_mse, f"MSE did not decrease at bits={bits}"
        prev_mse = mse


def test_rwht_and_e8_lattice_membership_and_exact_roundtrip():
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    y = rwht_forward(x)
    x_rec = rwht_inverse(y)
    assert np.allclose(x, x_rec, atol=1e-4)

    pts = rng.standard_normal((512, 8)).astype(np.float32) * 2.0
    q, u_int, coset = e8_quantize(pts)
    # Check E8 membership: either all integers with even sum, or all half-integers with even sum.
    for i in range(q.shape[0]):
        if coset[i] == 0:
            assert np.allclose(q[i], np.round(q[i]), atol=1e-5)
            assert int(np.round(q[i].sum())) % 2 == 0
        else:
            assert np.allclose(q[i] - 0.5, np.round(q[i] - 0.5), atol=1e-5)
            assert int(np.round(q[i].sum())) % 2 == 0
    # Verify lossless parity-free packing/unpacking including negative odd u7.
    u07, u7_half = e8_pack_indices(u_int)
    u_rec = e8_unpack_indices(u07, u7_half)
    assert np.array_equal(u_rec, u_int)


def test_fullres_modes_budget_shape_and_beat_legacy():
    budgets = [256, 512, 1024, 2048, 4096, 8192]
    for shape in ((4, 32, 32), (4, 48, 48)):
        lat = _make_correlated_latent(shape=shape, seed=42)
        lat_t = torch.from_numpy(lat).unsqueeze(0)
        for mode in ("fullres_lloyd_max", "dct_rans", "rwht_e8"):
            for budget in budgets:
                if shape == (4, 48, 48) and mode == "rwht_e8" and budget == 256:
                    # 4*48*48 = 9216 dims -> 1152 coset bits = 144 bytes alone; still check it fits or raises cleanly
                    try:
                        payload, meta = compress_latent(lat_t, budget, mode=mode)
                        assert len(payload) <= budget
                    except ValueError:
                        continue
                else:
                    payload, meta = compress_latent(lat_t, budget, mode=mode)
                    assert len(payload) <= budget, f"{mode} exceeded {budget}: {len(payload)}"
                    recon, orig_hw = decompress_latent_numpy(payload)
                    assert orig_hw == (shape[1], shape[2])
                    if mode in ("dct_rans", "rwht_e8"):
                        assert recon.shape == shape
                    else:
                        # fullres_lloyd_max keeps full resolution whenever >= 1-bit fits
                        if (shape[0] * shape[1] * shape[2]) // 8 + 32 <= budget:
                            assert recon.shape == shape
                        assert recon.shape[0] == shape[0]
                    assert np.all(np.isfinite(recon))

    # Compare SNR on (4, 32, 32) at 1 KB and 2 KB against legacy bilinear uint8
    lat = _make_correlated_latent((4, 32, 32), seed=42)
    lat_t = torch.from_numpy(lat).unsqueeze(0)
    for budget in (1024, 2048):
        legacy_payload = None
        for s in range(32, 3, -2):
            q = quantize_latent(lat_t, (s, s))
            p = serialize_quantized_latent(q)
            if len(p) <= budget:
                legacy_payload = p
                break
        assert legacy_payload is not None
        legacy_t = deserialize_quantized_latent(legacy_payload).cpu()
        legacy_up = torch.nn.functional.interpolate(legacy_t, size=(32, 32), mode="bilinear", align_corners=False)
        legacy_snr = _snr_db(lat, legacy_up[0].numpy())

        dct_payload, _ = compress_latent(lat_t, budget, mode="dct_rans")
        dct_rec, _ = decompress_latent_numpy(dct_payload)
        dct_snr = _snr_db(lat, dct_rec)

        lm_payload, _ = compress_latent(lat_t, budget, mode="fullres_lloyd_max")
        lm_rec, _ = decompress_latent_numpy(lm_payload)
        lm_snr = _snr_db(lat, lm_rec)

        assert dct_snr > legacy_snr + 5.0, f"At {budget}B, dct_rans ({dct_snr:.2f} dB) should beat legacy ({legacy_snr:.2f} dB)"
        if budget >= 2048:
            assert lm_snr > legacy_snr, f"At {budget}B, fullres_lloyd_max ({lm_snr:.2f} dB) should beat legacy ({legacy_snr:.2f} dB)"
        else:
            # Verify full-res 2-bit Lloyd-Max keeps full spatial resolution and valid SNR at 1 KB
            assert lm_snr > 8.0


def test_real_visual_latent_codec_dct_rans_mocked_vae():
    lat = _make_correlated_latent((4, 32, 32), seed=11)
    lat_t = torch.from_numpy(lat).unsqueeze(0)
    dummy_img = Image.new("RGB", (256, 256), color=(120, 140, 160))
    sample = SceneSample(sample_id="s0", image=dummy_img, objects=None, metadata={})

    class _FakeVae:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name
            self.decoded_shapes = []

        def encode(self, image, image_size: int):
            return lat_t

        def decode(self, latent):
            self.decoded_shapes.append(tuple(latent.shape))
            return dummy_img

    with mock.patch("visual_memory_benchmark.codecs.real_visual_latent.SdvVaeAdapter", _FakeVae):
        codec = RealVisualLatentCodec("latent_dct", image_size=256, compression_mode="dct_rans")
        art = codec.encode(sample, 2048)
        assert art.stored_bytes <= 2048
        assert art.aux["mode"] == "dct_rans"
        assert art.aux["latent_hw"] == (32, 32)
        out_img = codec.decode(art)
        assert out_img.size == (256, 256)
        assert codec.vae.decoded_shapes == [(1, 4, 32, 32)]
