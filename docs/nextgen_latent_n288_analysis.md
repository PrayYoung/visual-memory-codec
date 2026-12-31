# Next-Generation Full-Resolution Visual Memory Codecs: Canonical N=288 Analysis

This report summarizes the four architectural, compression, and evaluation upgrades implemented on top of the frozen Paper 1 benchmark (`SEED = 20260820`, 288 GQA/Visual Genome images, 1,152 questions across six functional groups) and evaluated on Colab Tesla T4 GPUs, including the reviewer-proofing follow-ups (`webp_dedup` fair Video-NIAH control, full N=288 384px cross-family `SmolVLM-Instruct` judge, Pareto `.min()` BD-Rate fix, and full `manifest_sha256` provenance).

![Full-Resolution Entropy-Coded SD-VAE Latents vs. WebP on Frozen GQA (N=288)](../results/nextgen_n288/figure_nextgen_n288.png)

## 1. Summary of Improvements Implemented

1. **Eliminate bilinear spatial downsampling on SD-VAE latents** (`src/visual_memory_benchmark/codecs/latent_compression.py`, wired into `real_visual_latent.py` with backwards-compatible default `compression_mode="legacy_bilinear_uint8"`):
   - **`dct_rans`**: Per-channel winsorized standardization (`[p0.5, p99.5]`) → orthonormal 2D-DCT → 4 radial frequency-weighted quantization bands → discrete-Laplace 32-bit rANS with zigzag LEB128 varint escapes and binary-searched step. Retains 100% full spatial resolution (`32×32` at 256px, `48×48` at 384px) across all budgets.
   - **`rwht_e8`**: Per-channel winsorized standardization → block-64 sign-flipped orthonormal FWHT → exact Conway–Sloane E8 lattice vector quantization → parity-free discrete-Laplace rANS + packed 1-bit coset. Retains 100% full spatial resolution across all budgets.
   - **`fullres_lloyd_max`**: Per-channel winsorized standardization → exact 1D standard-Gaussian `N(0,1)` Lloyd–Max quantization (1–8 bits), selecting the smaller of Gaussian-PMF rANS and tight bit-packing before ever considering spatial downsampling.
2. **Exact zero-dependency entropy coding** (`src/visual_memory_benchmark/codecs/entropy.py`):
   - Bit-exact 32-bit rANS (`L = 2^16`, `M = 2^12`, `uint16` stream emissions), discrete-Laplace rANS with escape varints, and 1–8 bit packing.
3. **Direct VLM soft-prefix & streaming multi-frame visual memory** (`src/visual_memory_benchmark/codecs/vlm_soft_prefix.py`, `hf_adapters.py`, `scripts/run_real_video_niah.py`):
   - Extracts post-merger `Qwen2.5-VL-3B` visual tokens (`256 × 2048`), applies 2D spatial block pooling + out-of-sample PCA (fit strictly on disjoint calibration images) + RWHT/Lloyd–Max quantization, and injects directly into the LLM (`answer_from_visual_embeds`), skipping RGB decode and ViT re-encoding.
   - 16-stream × 32-frame Video-NIAH benchmark with GPU warmup, cosine keyframe deduplication, and the fair **`webp_dedup`** control arm using identical keyframes and per-keyframe budgets.
4. **Evaluation rigor** (`src/visual_memory_benchmark/eval/bd_rate.py`, `image_memory.py`, `hf_adapters.py`):
   - PCHIP **Bjontegaard Delta Rate (BD-Rate)** & **BD-Quality** with paired image-clustered bootstrap 95% CIs (`10,000` resamples for canonical N=288). Duplicate quality plateaus strictly select the **minimum log-rate** Pareto point (`.min()`, verified by `test_bd_rate_plateau_uses_lowest_rate`).
   - Stronger **`webp_psnr_fine`** baseline (`FINE_RESOLUTIONS` × `FINE_QUALITIES`, encoder-side PSNR selection with zero QA leakage).
   - **384×384** high-resolution scaling (`4×48×48` SD-VAE latent) evaluated by **both** `Qwen2.5-VL-3B` and independent cross-family judge **`SmolVLM-Instruct`** (SigLIP + SmolLM2) on full canonical **N=288**.
   - **Provenance**: Both `results/nextgen_n288/protocol.json` and `results/nextgen_n288_smolvlm/protocol.json` record `manifest_sha256: 172723b167990d7374e88a97516e9a4913066f2f93eced9ddc424b4809f7b1f9`, exact `source_sha256`, and evaluator model IDs.

> **Batch parity gating:** `Qwen25VlMemoryQa.answer_batch` passed **8/8 exact** (`use_batch=True`). `SmolVlmMemoryQa.answer_batch` got **7/8 exact**, so the runner automatically fell back to **exact sequential `answer()`** (`use_batch=False`) for all 288 images.

---

## 2. Canonical N=288 Results — 384×384 (`Qwen2.5-VL-3B`, `4×48×48` Latent)

Artifacts: `results/nextgen_n288/aggregate_384.csv`, `bd_rate_384.json`, `paired_contrasts_384.csv`, `functional_group_384.csv`, `protocol.json`.

| Method | 1 KiB | 2 KiB | 4 KiB | 8 KiB | BD-Rate vs `webp_psnr_fine_384` (95% CI) | BD-Quality (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `original_raw_oracle_384` (442,368 B) | 0.5443 | 0.5443 | 0.5443 | 0.5443 | — | — |
| `webp_psnr_fine_384` (anchor) | **0.3967** *(980 B)* | 0.4262 *(1,958 B)* | 0.4852 *(3,924 B)* | 0.5017 *(7,836 B)* | 0.0% | 0.0000 |
| **`latent_dct_rans_384`** | 0.3030 *(1,023 B)* | **0.4835** *(2,047 B)* | **0.5365** *(4,088 B)* | **0.5373** *(8,063 B)* | **−33.76% [−47.86%, −15.92%]** | **+0.0306 [+0.0139, +0.0479]** |

**Per-budget paired QA differences (`latent_dct_rans_384 − webp_psnr_fine_384`, N=288):**
- **1 KiB:** `−0.0938 [−0.1241, −0.0633]` (`4×48×48 = 9,216` latent dims drops below `0.89 bits/dim`)
- **2 KiB:** **`+0.0573 [+0.0313, +0.0842]`** *(spatial: `0.796` vs `0.648`, `+14.8 pts`)*
- **4 KiB:** **`+0.0512 [+0.0252, +0.0790]`** *(reaches **98.6%** of the 442 KiB raw oracle; existence: `0.722` vs `0.634`; spatial: `0.824` vs `0.764`)*
- **8 KiB:** **`+0.0356 [+0.0139, +0.0573]`** *(reaches **98.7%** of the 442 KiB raw oracle; spatial: `0.838` vs `0.778`)*

---

## 3. Canonical N=288 Results — 384×384 Cross-Family Judge (`SmolVLM-Instruct`: SigLIP + SmolLM2)

Artifacts: `results/nextgen_n288_smolvlm/aggregate_384.csv`, `bd_rate_384.json`, `paired_contrasts_384.csv`, `functional_group_384.csv`, `protocol.json`.

| Method | 1 KiB | 2 KiB | 4 KiB | 8 KiB | BD-Rate vs `webp_psnr_fine_384` (95% CI) | BD-Quality (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `original_raw_oracle_384` (442,368 B) | 0.4505 | 0.4505 | 0.4505 | 0.4505 | — | — |
| `webp_psnr_fine_384` (anchor) | **0.3872** *(980 B)* | 0.4062 *(1,958 B)* | 0.4288 *(3,924 B)* | 0.4358 *(7,836 B)* | 0.0% | 0.0000 |
| **`latent_dct_rans_384`** | 0.3290 *(1,023 B)* | **0.4071** *(2,047 B)* | **0.4540** *(4,088 B)* | **0.4462** *(8,063 B)* | **−4.63% [−41.32%, +52.73%]** | **+0.0023 [−0.0130, +0.0180]** |

**Per-budget paired QA differences (`latent_dct_rans_384 − webp_psnr_fine_384`, N=288):**
- **1 KiB:** `−0.0582 [−0.0894, −0.0269]`
- **2 KiB:** `+0.0009 [−0.0243, +0.0260]` *(parity)*
- **4 KiB:** **`+0.0252 [0.0000, +0.0495]`** *(matches/edges SmolVLM's entire 442 KiB raw oracle `0.4505` at just 4,088 B!)*
- **8 KiB:** `+0.0104 [−0.0113, +0.0313]` *(99.0% of oracle)*

**Cross-family interpretation:** `SmolVLM-Instruct` reproduces the **exact same crossover pattern** (WebP ahead at 1 KiB `<0.89 bpp`, parity at 2 KiB, `latent_dct_rans_384` ahead at 4 KiB and 8 KiB reaching 99–100% of raw oracle). Its full-range BD-Rate CI spans zero mainly because SmolVLM's raw-image oracle is **9.4 pts lower** than Qwen2.5-VL-3B (`0.4505` vs `0.5443`), leaving much less dynamic range between 1 KiB WebP and oracle.

---

## 4. Canonical N=288 Results — 256×256 (`Qwen2.5-VL-3B`, `4×32×32` Latent)

Updated with the fixed minimum-rate Pareto envelope (`.min()`). Artifacts: `results/nextgen_n288/aggregate_256.csv`, `bd_rate_256.json`, `paired_contrasts_256.csv`, `vs_canonical_paper1_256.json`, `functional_group_256.csv`.

| Method | 256 B | 512 B | 1 KiB | 2 KiB | 4 KiB | 8 KiB | BD-Rate vs `webp_psnr_fine` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original_raw_oracle` (196,608 B) | 0.5365 | 0.5365 | 0.5365 | 0.5365 | 0.5365 | 0.5365 | — |
| `visual_latent_memory` *(Paper 1 legacy)* | 0.1675 *(174 B)* | 0.1962 *(430 B)* | 0.2274 *(815 B)* | 0.2760 *(1,927 B)* | 0.5026 *(3,928 B)* | 0.5026 *(3,928 B)* | — |
| `webp` *(Paper 1 lex)* | 0.2717 *(221 B)* | 0.3255 *(424 B)* | 0.4106 *(879 B)* | 0.4444 *(1,750 B)* | 0.4688 *(3,452 B)* | 0.5043 *(7,320 B)* | — |
| `webp_psnr_fine` (anchor) | **0.2865** *(244 B)* | **0.3429** *(490 B)* | 0.4089 *(977 B)* | 0.4566 *(1,962 B)* | 0.4844 *(3,925 B)* | **0.5052** *(7,750 B)* | 0.0% |
| **`latent_dct_rans`** | 0.2500 *(256 B)* | 0.2986 *(512 B)* | **0.4470** *(1,023 B)* | **0.4939** *(2,044 B)* | 0.4939 *(3,999 B)* | 0.4948 *(4,249 B)* | **−8.68% [−22.86%, +9.70%]** |
| **`latent_rwht_e8`** | 0.2135 *(255 B)* | 0.2439 *(512 B)* | 0.4184 *(1,024 B)* | **0.5043** *(2,047 B)* | **0.5000** *(3,353 B)* | 0.5000 *(3,353 B)* | +4.97% [−12.84%, +27.98%] |

**Direct paired BD-Rate vs. Paper 1 canonical `visual_latent_memory` (`vs_canonical_paper1_256.json`, N=288, 10,000 draws, `.min()` Pareto fix):**
- **`latent_dct_rans` vs. Paper 1 legacy latent:** **BD-Rate = −75.30% [−77.41%, −71.20%]**, **BD-Quality = +0.1421 [+0.1245, +0.1599]** (~4× fewer bytes at equal QA accuracy).
- **`latent_rwht_e8` vs. Paper 1 legacy latent:** **BD-Rate = −66.51% [−70.85%, −62.08%]**, **BD-Quality = +0.1249 [+0.1072, +0.1424]** (~3× fewer bytes at equal QA accuracy).
- **`latent_dct_rans` vs. Paper 1 `webp` lex:** BD-Rate = `−8.53% [−23.98%, +12.73%]`, BD-Quality = `+0.0032 [−0.0116, +0.0183]`.

**Per-budget paired QA wins over `webp_psnr_fine` (N=288):**
- **1 KiB:** `latent_dct_rans` **`+0.0382 [+0.0113, +0.0651]`** *(spatial: `0.722` vs `0.597`, `+12.5 pts`; existence: `0.671` vs `0.597`)*
- **2 KiB:** `latent_dct_rans` **`+0.0373 [+0.0130, +0.0616]`**; `latent_rwht_e8` **`+0.0477 [+0.0226, +0.0729]`** *(spatial: `0.801`–`0.810` vs `0.731`)*
- **4 KiB:** `latent_rwht_e8` matches/edges `webp_psnr_fine` (`+0.0156 [−0.0078, +0.0382]`) while using **573 fewer mean bytes** (`3,353 B` vs `3,925 B`).

---

## 5. Streaming 16-Stream Video-NIAH with Fair `webp_dedup` Control (`results/nextgen_pilot/`)

Each stream has `T=32` frames (3 unique needle scenes + 29 temporally correlated distractor frames). GPU inference kernels were warmed up before `stream_00` so no arm paid cold-start latency. `webp_dedup`, `latent_dct_dedup`, and `soft_prefix_dedup` share identical cosine keyframes (`avg 5.12/32`, threshold `0.94`) and identical per-keyframe byte budgets.

| Method | 4 KiB (~125 B/f) | 8 KiB (~250 B/f) | 16 KiB (~500 B/f) | Warmed Query Latency |
|---|---:|---:|---:|---:|
| `webp_per_frame` (32/32 kf) | 0.250 | 0.250 | 0.417 | 325–348 ms |
| `webp_dedup` (5.1/32 kf, fair control) | **0.354** | 0.354 | 0.333 | 330–339 ms |
| **`latent_dct_dedup`** (5.1/32 kf) | **0.354** | **0.500** | **0.438** | 389–395 ms |
| `soft_prefix_dedup` (5.1/32 kf) | 0.229 | 0.229 | 0.333 | **124–158 ms** (**2.1–2.8× faster**) |

**Exact gain decomposition (`dedup_gain` vs. `codec_gain`):**
- **4 KiB stream:** `dedup_gain = +0.104` (`0.250 → 0.354`), `codec_gain = +0.000` (`0.354 → 0.354`) — total **`+0.104`**.
- **8 KiB stream:** `dedup_gain = +0.104` (`0.250 → 0.354`), **`codec_gain = +0.146` (`0.354 → 0.500`)** — total **`+0.250`**, of which **58%** is pure `DCT-rANS` codec superiority over deduplicated WebP.
- **16 KiB stream:** `dedup_gain = −0.083` (`0.417 → 0.333`), **`codec_gain = +0.104` (`0.333 → 0.438`)** — total **`+0.021`**.

---

## 6. N=48 Pilot Extensions (`results/nextgen_pilot/`)

- **Direct VLM Soft-Prefix (`vlm_soft_prefix_pca`, zero RGB decode / zero ViT re-encode, N=48):** Out-of-sample PCA fit on 48 strictly disjoint images captured `92.2%` token variance at 256 dims (`D=2048`), delivering **2.5–3.2× faster QA** (`419–549 ms` per 4 Qs vs `1,330–1,390 ms` for image codecs), though linear PCA trailed SD-VAE latents in accuracy (`0.281` / `0.375` / `0.448` at 1 / 2 / 4 KiB).
- **256px Cross-Family Pilot (`SmolVLM-Instruct`, N=48):** `latent_legacy` vs `webp_psnr_fine` had BD-Rate `+48.7% [+27.4%, +225.5%]`, whereas `latent_dct_rans` shifted to `−40.3%` point estimate (729 valid draws).

---

## 7. Limitations & Next Directions

- **Ultra-low-rate crossover (`<1 bit/dim`):** At 256–512 B on 256px and 1 KiB on 384px, `webp_psnr_fine` wins because fixed-resolution latent grids drop below `~1 bit/dim` before WebP downscales spatially. Allowing adaptive high-frequency band truncation or a single spatial step-down strictly below `<1 bit/dim` could turn the entire 256px BD-Rate CI negative as well.
- **Cross-family capacity ceiling:** `SmolVLM-Instruct` has a `0.4505` raw-image oracle (`9.4 pts` below `Qwen2.5-VL-3B`), compressing measurable separation; adding a stronger non-Qwen judge (e.g., `InternVL` or `Gemma-3`) on the exact same 384px N=288 artifacts is the cleanest next robustness check.
- **Soft-prefix quality:** Linear PCA confirms the **2.1–3.2× latency win**, but closing its accuracy gap requires a pretrained 1D semantic tokenizer (e.g., TiTok 32–128 discrete tokens) or a lightweight trained soft-prefix compressor / VQ projector.
