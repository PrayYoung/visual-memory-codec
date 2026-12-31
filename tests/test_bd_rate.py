from __future__ import annotations

import math

import numpy as np
from PIL import Image

from visual_memory_benchmark.codecs.image_memory import (
    FINE_QUALITIES,
    FINE_RESOLUTIONS,
    PillowImageCodec,
    _psnr_rgb,
)
from visual_memory_benchmark.eval.bd_rate import bd_quality, bd_rate, paired_bootstrap_bd_rate
from visual_memory_benchmark.types import SceneSample


def test_bd_rate_identical_and_half_rate():
    rates = [256.0, 512.0, 1024.0, 2048.0, 4096.0]
    qualities = [0.25, 0.35, 0.43, 0.48, 0.52]

    same = bd_rate(rates, qualities, rates, qualities)
    assert same["valid"] is True
    assert math.isclose(same["bd_rate_pct"], 0.0, abs_tol=1e-6)

    half_rates = [r * 0.5 for r in rates]
    better = bd_rate(rates, qualities, half_rates, qualities)
    assert better["valid"] is True
    assert math.isclose(better["bd_rate_pct"], -50.0, abs_tol=1e-4)

    double_rates = [r * 2.0 for r in rates]
    worse = bd_rate(rates, qualities, double_rates, qualities)
    assert worse["valid"] is True
    assert math.isclose(worse["bd_rate_pct"], 100.0, abs_tol=1e-4)


def test_bd_rate_non_overlapping_and_quality():
    r1 = [100.0, 200.0, 400.0]
    q1 = [0.1, 0.2, 0.3]
    r2 = [100.0, 200.0, 400.0]
    q2 = [0.5, 0.6, 0.7]
    no_ov = bd_rate(r1, q1, r2, q2)
    assert no_ov["valid"] is False
    assert no_ov["bd_rate_pct"] is None

    bq = bd_quality(r1, q1, r2, q2)
    assert bq["valid"] is True
    assert math.isclose(bq["bd_quality"], 0.4, abs_tol=1e-6)


def test_paired_bootstrap_bd_rate():
    rng = np.random.default_rng(7)
    base_rates = np.array([512.0, 1024.0, 2048.0, 4096.0])
    ar = np.tile(base_rates, (40, 1))
    tr = ar * 0.75
    base_q = np.array([0.30, 0.40, 0.46, 0.50])
    noise = rng.normal(0.0, 0.01, size=(40, 4))
    aq = np.clip(base_q + noise, 0.0, 1.0)
    tq = aq.copy()
    res = paired_bootstrap_bd_rate(ar, aq, tr, tq, n_resamples=200, seed=123)
    assert res["valid"] is True
    assert math.isclose(res["bd_rate_pct"], -25.0, abs_tol=1e-3)
    assert res["bd_rate_ci95_low"] is not None
    assert res["bd_rate_ci95_high"] is not None


def test_bd_rate_plateau_uses_lowest_rate():
    # Test reaches 0.5 quality at 2000 B and plateaus at 4000 B.
    # Pareto-frontier semantics must keep 2000 B (not geometric mean 2828 B),
    # yielding an exact -50.0% BD-Rate against anchor [2000, 4000] -> [0.4, 0.5].
    anchor_r = [2000.0, 4000.0]
    anchor_q = [0.4, 0.5]
    test_r = [1000.0, 2000.0, 4000.0]
    test_q = [0.4, 0.5, 0.5]
    res = bd_rate(anchor_r, anchor_q, test_r, test_q)
    assert res["valid"] is True
    assert res["note"] == "monotone_envelope"
    assert math.isclose(res["bd_rate_pct"], -50.0, abs_tol=1e-4)


def test_pillow_codec_psnr_selection_mode():
    rng = np.random.default_rng(5)
    # Build a textured 256x256 synthetic image where resolution/quality tradeoff matters
    y, x = np.mgrid[0:256, 0:256]
    pattern = 127.5 + 80.0 * np.sin(x / 6.0) * np.cos(y / 6.0) + rng.normal(0, 18.0, (256, 256))
    rgb = np.stack([pattern, np.roll(pattern, 20, axis=0), np.roll(pattern, 20, axis=1)], axis=-1)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    sample = SceneSample(sample_id="tex0", image=img, objects=None, metadata={})

    lex = PillowImageCodec("webp_lex", 256, "WEBP", selection_mode="lexicographic")
    psnr_c = PillowImageCodec(
        "webp_psnr",
        256,
        "WEBP",
        resolutions=FINE_RESOLUTIONS,
        qualities=FINE_QUALITIES,
        selection_mode="psnr",
    )

    for budget in (1024, 2048, 4096):
        a_lex = lex.encode(sample, budget)
        a_psnr = psnr_c.encode(sample, budget)
        assert a_lex.stored_bytes <= budget
        assert a_psnr.stored_bytes <= budget
        d_lex = lex.decode(a_lex).resize((256, 256), Image.Resampling.BICUBIC)
        d_psnr = psnr_c.decode(a_psnr).resize((256, 256), Image.Resampling.BICUBIC)
        p_lex = _psnr_rgb(rgb, np.asarray(d_lex))
        p_psnr = _psnr_rgb(rgb, np.asarray(d_psnr))
        assert p_psnr >= p_lex - 1e-6, f"At {budget}B, psnr selection ({p_psnr:.2f}) < lex ({p_lex:.2f})"
