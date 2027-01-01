# Heuristic Learning (HL) Entropy Coding for SD-VAE Visual Memory

**Branch:** `exp/hl-latent-entropy-codec` (cut from `exp/zero-decode-vlm-memory` / `9feec2b`)
**Units:** Strict binary IEC units throughout (`1 KiB = 1,024 B`).
**Compute:** Local Mac CPU for all offline HL evolution and lossless tests (`0.00 CU`); Colab **Tesla T4** only (no A100/L4): `0.05 CU` Phase-0 latent export + `1.44 CU` Phase-2 canonical N=288 & Video-NIAH evaluation (`1.49 CU` total; **`5.06 CU` remaining**, 0 active sessions).

## 1. Overview & Strict Zero-Leakage Protocol

Instead of relying on generic `zlib-9` or a single global Laplace rANS model for SD-VAE latents (`4×32×32` at 256px, `4×48×48` at 384px), we evolved compact, zero-LLM, domain-specific entropy codecs offline via **Heuristic Learning (HL)** across three tracks:

1. **Track 1 — Pure Lossless 4-bit Spatial Latents (`0.00 dB` loss, bit-exact):** Cross-channel causal ridge predictor + evolved channel decode order + causal neighbor prediction-error context + 1-byte per-channel static temperature selector across 4 re-quantized rANS tables (`LL4_MODE_GEN4_TEMP`).
2. **Track 2 — Budgeted Rate–Distortion (`compression_mode="hl_rans"`, `MODE_HL_RANS = 5`):** Static orthogonal `4×4` cross-channel KLT (`raw_klt`: per-channel winsorized mean + 1 global scale = `10 B` header) + orthonormal 2D-DCT + dead-zone quantization (`dz=0.65`, MMSE bias `0.075`) + single-stream multi-context adaptive zero-inflated discrete-Laplace rANS (`4ch_4band`, `zero_boost=1.35`, active-context bitmask skipping all-zero contexts, zigzag-LEB128 escape varints, log-space binary search with `lo_s=0.0005`).
3. **Track 3 — Streaming Episodic Memory (`compress_temporal_latent_stream`):** Decoded-keyframe reference bank + exact 3-byte dup pointers + `8×8` tile-skip residual deltas (when slack is available and MSE improves) + full `hl_rans` keyframes under strict remaining-budget tracking.

**Zero-Leakage Guarantee (`assert_disjoint_image_ids`):**
- `hl_train`: `64` GQA train images (`hl_train_256.npz`, `hl_train_384.npz`).
- `hl_val`: `32` GQA train images (`hl_val_256.npz`, `hl_val_384.npz`).
- `eval_N288`: `288` canonical GQA val images (disjoint from all `hl_train`/`hl_val`, and all `10,234` GQA val IDs verified disjoint from `hl_train` ∪ `hl_val`, `overlaps = 0`).
- All offline HL search, KLT fitting, ridge regression, and PMF calibration ran strictly on `hl_train` → `hl_val`. Canonical N=288 was touched **only once** at final frozen evaluation.

---

## 2. Track 1 — Pure Lossless 4-bit SD-VAE Latents (0.00 dB Loss, Bit-Exact)

Frozen Track-1 model (`FROZEN_LOSSLESS_4BIT_MODEL` in [hl_latent_codec.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/src/visual_memory_benchmark/codecs/hl_latent_codec.py)): channel order `(3, 0, 2, 1)`, fixed-point `1/256` ridge weights using causal spatial neighbors + full 4-connected neighbors and Laplacian residual on already-decoded prior channels, 4-bin causal neighbor prediction-error context crossed with previous-channel error, and 1-byte per-channel temperature selector (`gammas = (0.65, 0.85, 1.0, 1.35)`).

### Offline Evolution (`hl_val`, 32 images each)

| Method | 256px (`4×32×32`) Mean B | vs Raw | vs `zlib-9` | 384px (`4×48×48`) Mean B | vs Raw | vs `zlib-9` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_4bit` | 2,048.0 B | 0.00% | +16.10% | 4,608.0 B | 0.00% | +23.38% |
| `zlib_9` | 1,763.9 B | -13.87% | 0.00% | 3,734.8 B | -18.95% | 0.00% |
| `hl_gen1_med_rans` | 1,742.6 B | -14.91% | -1.21% | 3,730.1 B | -19.05% | -0.13% |
| `hl_gen2_xch_grad_rans` | 1,563.6 B | -23.65% | -11.36% | 3,306.7 B | -28.24% | -11.46% |
| `hl_gen3_evolved_ctx_rans` | 1,533.0 B | -25.15% | -13.09% | 3,229.4 B | -29.92% | -13.53% |
| **`hl_gen4_temp_nc`** | **1,518.2 B** | **-25.87%** | **-13.93%** | **3,183.6 B** | **-30.91%** | **-14.76%** |

### Held-Out Canonical N=288 Test (`576/576` Bit-Exact Roundtrips, 9.0 s CPU)

| Split | `raw_4bit` | `zlib_9` | **`hl_gen4_temp_nc`** | vs Raw | vs `zlib-9` | Bit-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| 256px (`4×32×32`, N=288) | 2,048.0 B | 1,766.0 B | **1,517.3 B** | **-25.91%** | **-14.08%** | 288/288 |
| 384px (`4×48×48`, N=288) | 4,608.0 B | 3,730.6 B | **3,174.4 B** | **-31.11%** | **-14.91%** | 288/288 |

Zero overfitting: held-out N=288 compression actually slightly outperformed `hl_val` on both resolutions.

---

## 3. Track 2 — Budgeted Rate–Distortion (`latent_hl_rans`)

### Offline Validation (`hl_val`, 32 images each, latent PSNR)
Winner: `raw_klt | 4ch_4band | freq_slope=0.0 | dc_weight=0.5 | dead_zone=0.65 | zero_boost=1.35 | deq_bias=0.075`.
Across all 9 `(resolution, budget)` validation points, `hl_rans` v2 beat `dct_rans` by **`+1.71 dB` mean** (`min = +0.92 dB`, `max = +2.29 dB`):
- 256px: `256 B` (`+0.92 dB`), `512 B` (`+1.68 dB`), `1,024 B` (`+2.29 dB`), `2,048 B` (`+1.55 dB`), `4,096 B` (`+1.90 dB`).
- 384px: `1,024 B` (`+1.54 dB`), `2,048 B` (`+2.20 dB`), `4,096 B` (`+1.49 dB`), `8,192 B` (`+1.78 dB`).
- KLT ablation (Stage 1A, `2ch_4band`, `s=0.0`): `+1.35 dB` with `raw_klt` vs `+1.01 dB` without KLT (`+0.34 dB` attributable directly to orthogonal cross-channel KLT; eigenvalues `[1.703, 1.188, 0.623, 0.577]`).

### Canonical N=288 End-to-End Evaluation (Qwen2.5-VL-3B, 8/8 Batch Parity Gate)

#### 256px Track (`latent_hl_rans`, `[256..4096]` B, N=288 / 1,152 Qs)

| Budget (B) | Mean Bytes | QA (6-grp) | 95% CI | QA (5-grp no-cnt) | RGB PSNR | Latent PSNR |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 256 | 255.8 | 22.57% | [19.9%, 25.3%] | 26.39% | 17.62 dB | 21.50 dB |
| 512 | 512.0 | 33.68% | [30.6%, 36.8%] | 37.71% | 18.71 dB | 23.90 dB |
| 1,024 | 1,024.0 | 48.44% | [45.5%, 51.4%] | 53.53% | 21.27 dB | 29.35 dB |
| 2,048 | 2,048.0 | 50.35% | [47.3%, 53.3%] | 56.30% | 23.82 dB | 41.45 dB |
| 4,096 | 4,095.4 | 49.74% | [46.7%, 52.8%] | 55.02% | 24.10 dB | 61.27 dB |

#### 384px Track (`latent_hl_rans_384`, `[1024..8192]` B, N=288 / 1,152 Qs)

| Budget (B) | Mean Bytes | QA (6-grp) | 95% CI | QA (5-grp no-cnt) | RGB PSNR | Latent PSNR |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1,024 | 1,023.9 | 34.81% | [31.9%, 37.7%] | 39.64% | 19.35 dB | 25.12 dB |
| 2,048 | 2,048.0 | 48.96% | [46.0%, 51.9%] | 54.49% | 21.66 dB | 29.84 dB |
| 4,096 | 4,095.9 | 53.47% | [50.5%, 56.4%] | 59.72% | 24.40 dB | 40.55 dB |
| 8,192 | 8,191.1 | 54.08% | [51.2%, 57.0%] | 60.26% | 24.86 dB | 60.25 dB |

### 10,000-Draw Paired Image Bootstrap BD-Rate & BD-Quality

| Comparison | QA BD-Rate (95% CI) | QA BD-Quality (95% CI) | 5-grp `no-count` BD-Q | RGB PSNR BD-Rate / BD-Q |
| :--- | :---: | :---: | :---: | :---: |
| **256px:** `hl_rans` vs `dct_rans` | **-20.29%** [-28.38%, -10.94%] | **+2.11 pp** [+1.00, +3.12] | **+2.27 pp** | **-25.36%** / **+0.68 dB** |
| **256px:** `hl_rans` vs `webp_psnr_fine` | **-24.44%** [-36.81%, -8.33%] | **+2.16 pp** [+0.66, +3.72] | **+3.47 pp** | +95.78% / -2.20 dB |
| **256px:** `hl_rans` vs `rvq_rans_k32_v2` | N/A (45 valid draws) | -16.59 pp [-19.04, -14.17] | -10.14 pp | N/A (zero-decode) |
| **384px:** `hl_rans` vs `dct_rans` | -5.71% [-17.48%, +5.23%] | +0.80 pp [-0.35, +1.90] | **+1.46 pp** | **-20.65%** / **+0.74 dB** |
| **384px:** `hl_rans` vs `webp_psnr_fine` | **-38.87%** [-51.66%, -22.33%] | **+3.87 pp** [+2.25, +5.46] | **+4.93 pp** | +89.45% / -2.25 dB |

*(Note on AVIF: at 256px, `avif_psnr_fine` is feasible on only `161/288` images at 512 B, `180/288` at 1 KiB, `194/288` at 2 KiB, and `282–284/288` at 4–8 KiB, so it is plotted as a reference curve with open markers rather than a paired N=288 BD-Rate anchor. At 4–8 KiB 256px, `latent_hl_rans` matches or exceeds `avif_psnr_fine` on QA while remaining 100% feasible down to 256 B.)*

---

## 4. Track 3 — Streaming Video-NIAH (16 Streams × 32f & 64f, Identical Keyframes)

Evaluated with `kf_indices=stream['kf_indices']` (`sim_threshold=0.94`, `SEED=20261231`) for exact apples-to-apples comparison against `results/zero_decode_n288/video_niah_{32f,64f}_summary.csv`.

| Stream | Total Budget (B/f) | `webp_dedup` | `latent_dct_dedup` | **`latent_hl_temporal`** | `neural_zero_decode_delta` | HL Latency |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 32f | 4 KiB (128 B/f) | 22.9% | 31.3% | **37.5%** [22.9, 54.2] | 43.8% | 428.5 ms |
| 32f | 8 KiB (256 B/f) | 29.2% | 37.5% | **47.9%** [33.3, 62.5] | 43.8% | 428.7 ms |
| 32f | 16 KiB (512 B/f) | 37.5% | 45.8% | **47.9%** [33.3, 62.5] | 41.7% | 433.2 ms |
| 64f | 4 KiB (64 B/f) | 29.7% | 34.4% | **34.4%** [21.9, 48.4] | 53.1% | 427.8 ms |
| 64f | 8 KiB (128 B/f) | 40.6% | 37.5% | **51.6%** [37.5, 64.1] | 51.6% | 433.6 ms |
| 64f | 16 KiB (256 B/f) | 39.1% | 46.9% | **50.0%** [35.9, 64.1] | 53.1% | 432.9 ms |

*(All `latent_hl_temporal` streams stayed strictly within budget: `4,095.0–16,383.5 B`. On 64f streams, tile-delta packets activated naturally at 8 KiB [`0.38/stream`] and 16 KiB [`1.00/stream`].)*

---

## 5. Honest Limitations & Key Takeaways

1. **VLM-agnostic HL entropy coding works remarkably well:** Without training a single neural parameter or touching Qwen2.5-VL weights, Heuristic Learning reduced lossless 4-bit SD-VAE latent size by **`-14.08% / -14.91%` vs `zlib-9`**, reduced RGB PSNR BD-Rate by **`-25.36% / -20.65%`** vs `latent_dct_rans`, achieved statistically significant QA BD-Rate gains vs **both** `latent_dct_rans` (`-20.29%` at 256px) and `webp_psnr_fine` (`-24.44%` at 256px, **`-38.87%` at 384px**), and jumped Video-NIAH needle QA by **`+10.4 pp` (32f 8 KiB)** and **`+14.1 pp` (64f 8 KiB)** over `latent_dct_dedup`.
2. **Complementary to zero-decode VLM codecs:** Because `latent_hl_rans` still decodes SD-VAE latents to RGB before ViT re-encoding (~428 ms query latency on Video-NIAH) and does not optimize directly for VLM cross-entropy/count tokens, it trails the VLM-coupled zero-decode `rvq_rans_k32_v2` codec (`-16.59 pp` 6-group / `-10.14 pp` 5-group `no-count` at 256px, ~120 ms query latency). However, `latent_hl_rans` is **completely model-agnostic** (works with any VLM or image consumer) and reaches near-oracle RGB/semantic quality at 4–8 KiB on 384px (`53.5%–54.1%` vs raw oracle `54.4%`).
3. **Pixel PSNR vs VLM QA gap persists:** `webp_psnr_fine` still holds `+2.20 to +2.25 dB` higher RGB PSNR than `latent_hl_rans`, yet loses `-2.16 to -3.87 pp` in QA BD-Quality (`-3.47 to -4.93 pp` excluding `count`).

![HL Latent Entropy Coding N=288 Results](../results/hl_latent_n288/figure_hl_latent_n288.png)

## 6. Artifacts & Reproducibility

- Codec: [hl_latent_codec.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/src/visual_memory_benchmark/codecs/hl_latent_codec.py), wired via `MODE_HL_RANS = 5` in [latent_compression.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/src/visual_memory_benchmark/codecs/latent_compression.py).
- Scripts: [export_sdvae_latents_for_hl.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/scripts/export_sdvae_latents_for_hl.py), [hl_evolve_latent_codec.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/scripts/hl_evolve_latent_codec.py), [eval_hl_latent_n288.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/scripts/eval_hl_latent_n288.py), [plot_hl_latent_n288.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/scripts/plot_hl_latent_n288.py).
- Tests: [test_hl_latent_codec.py](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/tests/test_hl_latent_codec.py).
- Figure: [figure_hl_latent_n288.png](file:///Users/peiyan1/Desktop/Projects/visual-memory-codec/results/hl_latent_n288/figure_hl_latent_n288.png).
- Results directory: `results/hl_latent_n288/` (`lossless_4bit_test_n288.csv`, `aggregate_hl_n288_{256,384}.csv`, `functional_group_hl_n288_{256,384}.csv`, `per_scene_hl_n288_{256,384}.csv`, `bd_rate_hl_n288_{256,384}.json`, `video_niah_hl_{32f,64f}_summary.csv`).
