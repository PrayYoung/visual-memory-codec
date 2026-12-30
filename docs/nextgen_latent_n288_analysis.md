# Next-Generation Full-Resolution Visual Memory Codecs: Canonical N=288 Analysis

This report summarizes the four architectural, compression, and evaluation upgrades implemented on top of the frozen Paper 1 benchmark (`SEED = 20260820`, 288 GQA/Visual Genome images, 1,152 questions across six functional groups) and evaluated on Colab Tesla T4 GPUs.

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
   - 16-stream × 32-frame Video NIAH benchmark with lightweight cosine keyframe deduplication.
4. **Evaluation rigor** (`src/visual_memory_benchmark/eval/bd_rate.py`, `image_memory.py`, `hf_adapters.py`):
   - PCHIP **Bjontegaard Delta Rate (BD-Rate)** & **BD-Quality** with paired image-clustered bootstrap 95% CIs (`10,000` resamples for canonical N=288).
   - Stronger **`webp_psnr_fine`** baseline (`FINE_RESOLUTIONS` × `FINE_QUALITIES`, encoder-side PSNR selection with zero QA leakage).
   - **384×384** high-resolution scaling (`4×48×48` SD-VAE latent) and cross-family judge **`SmolVLM-Instruct`** (SigLIP + SmolLM2, independent of Qwen2.5-VL).

> **Execution note:** `Qwen25VlMemoryQa.answer_batch` passed the strict 8/8 exact batch-vs-sequential parity gate (`results/nextgen_n288/batch_parity.json`) and was used for canonical N=288 evaluation.

---

## 2. Canonical N=288 Results — 384×384 (`4×48×48` SD-VAE Latent)

Artifacts: `results/nextgen_n288/aggregate_384.csv`, `bd_rate_384.json`, `paired_contrasts_384.csv`, `functional_group_384.csv`.

| Method | 1 KB | 2 KB | 4 KB | 8 KB | BD-Rate vs `webp_psnr_fine_384` (95% CI) | BD-Quality (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `original_raw_oracle_384` (442 KB) | 0.5443 | 0.5443 | 0.5443 | 0.5443 | — | — |
| `webp_psnr_fine_384` (anchor) | **0.3967** *(980 B)* | 0.4262 *(1,958 B)* | 0.4852 *(3,924 B)* | 0.5017 *(7,836 B)* | 0.0% | 0.0000 |
| **`latent_dct_rans_384`** | 0.3030 *(1,023 B)* | **0.4835** *(2,047 B)* | **0.5365** *(4,088 B)* | **0.5373** *(8,063 B)* | **−33.76% [−49.55%, −17.44%]** | **+0.0306 [+0.0139, +0.0479]** |

**Per-budget paired QA differences (`latent_dct_rans_384 − webp_psnr_fine_384`, N=288):**
- **1 KB:** `−0.0938 [−0.1241, −0.0633]` (`4×48×48 = 9,216` latent dims compresses to `<0.89 bits/dim`)
- **2 KB:** **`+0.0573 [+0.0313, +0.0842]`** (spatial: `0.796` vs `0.648`, `+14.8 pts`)
- **4 KB:** **`+0.0512 [+0.0252, +0.0790]`** (reaches **98.6%** of the 442 KB raw oracle; existence: `0.722` vs `0.634`; spatial: `0.824` vs `0.764`)
- **8 KB:** **`+0.0356 [+0.0139, +0.0573]`** (reaches **98.7%** of the 442 KB raw oracle; spatial: `0.838` vs `0.778`)

---

## 3. Canonical N=288 Results — 256×256 (`4×32×32` SD-VAE Latent)

Artifacts: `results/nextgen_n288/aggregate_256.csv`, `bd_rate_256.json`, `paired_contrasts_256.csv`, `vs_canonical_paper1_256.json`, `functional_group_256.csv`.

| Method | 256 B | 512 B | 1 KB | 2 KB | 4 KB | 8 KB | BD-Rate vs `webp_psnr_fine` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original_raw_oracle` (196 KB) | 0.5365 | 0.5365 | 0.5365 | 0.5365 | 0.5365 | 0.5365 | — |
| `visual_latent_memory` *(Paper 1 legacy)* | 0.1675 *(174 B)* | 0.1962 *(430 B)* | 0.2274 *(815 B)* | 0.2760 *(1,927 B)* | 0.5026 *(3,928 B)* | 0.5026 *(3,928 B)* | — |
| `webp` *(Paper 1 lex)* | 0.2717 *(221 B)* | 0.3255 *(424 B)* | 0.4106 *(879 B)* | 0.4444 *(1,750 B)* | 0.4688 *(3,452 B)* | 0.5043 *(7,320 B)* | — |
| `webp_psnr_fine` (anchor) | **0.2865** *(244 B)* | **0.3429** *(490 B)* | 0.4089 *(977 B)* | 0.4566 *(1,962 B)* | 0.4844 *(3,925 B)* | **0.5052** *(7,750 B)* | 0.0% |
| **`latent_dct_rans`** | 0.2500 *(256 B)* | 0.2986 *(512 B)* | **0.4470** *(1,023 B)* | **0.4939** *(2,044 B)* | 0.4939 *(3,999 B)* | 0.4948 *(4,249 B)* | **−7.15% [−21.68%, +11.91%]** |
| **`latent_rwht_e8`** | 0.2135 *(255 B)* | 0.2439 *(512 B)* | 0.4184 *(1,024 B)* | **0.5043** *(2,047 B)* | **0.5000** *(3,353 B)* | 0.5000 *(3,353 B)* | +8.47% [−11.34%, +30.71%] |

**Direct paired BD-Rate vs. Paper 1 canonical `visual_latent_memory` (`vs_canonical_paper1_256.json`, N=288, 10,000 draws):**
- **`latent_dct_rans` vs. Paper 1 legacy latent:** **BD-Rate = −74.95% [−77.18%, −70.73%]**, **BD-Quality = +0.1421 [+0.1245, +0.1599]** (~4× fewer bytes at equal QA accuracy).
- **`latent_rwht_e8` vs. Paper 1 legacy latent:** **BD-Rate = −65.74% [−70.54%, −61.30%]**, **BD-Quality = +0.1249 [+0.1072, +0.1424]** (~3× fewer bytes at equal QA accuracy).
- **`latent_dct_rans` vs. Paper 1 `webp` lex:** BD-Rate = `−7.10% [−23.14%, +13.61%]`, BD-Quality = `+0.0032 [−0.0116, +0.0183]`.

**Per-budget paired QA wins over `webp_psnr_fine` (N=288):**
- **1 KB:** `latent_dct_rans` **`+0.0382 [+0.0113, +0.0651]`** *(spatial: `0.722` vs `0.597`, `+12.5 pts`; existence: `0.671` vs `0.597`)*
- **2 KB:** `latent_dct_rans` **`+0.0373 [+0.0130, +0.0616]`**; `latent_rwht_e8` **`+0.0477 [+0.0226, +0.0729]`** *(spatial: `0.801`–`0.810` vs `0.731`)*
- **4 KB:** `latent_rwht_e8` matches/edges `webp_psnr_fine` (`+0.0156 [−0.0078, +0.0382]`) while using **573 fewer mean bytes** (`3,353 B` vs `3,925 B`).

---

## 4. N=48 Pilot Extensions (`results/nextgen_pilot/`)

1. **Cross-Family Judge (`SmolVLM-Instruct`: SigLIP + SmolLM2, N=48, 256px reconstructions):**
   - `latent_legacy` vs `webp_psnr_fine`: BD-Rate **`+48.7% [+27.4%, +225.5%]`**, BD-Quality **`−0.082 [−0.135, −0.031]`** (significantly worse at 1 KB and 2 KB).
   - `latent_dct_rans` vs `webp_psnr_fine`: BD-Rate **`−40.3%`** *(729 valid draws; CI `[−57.9%, +124.1%]`)*, BD-Quality **`+0.013`** — `0.396` at 1 KB (vs WebP `0.385`, legacy `0.260`) and `0.417` at 2 KB (94% of SmolVLM's `0.443` raw oracle; vs WebP `0.391`, legacy `0.302`).
2. **Direct VLM Soft-Prefix (`vlm_soft_prefix_pca`, zero RGB decode / zero ViT re-encode, N=48):**
   - Out-of-sample PCA fit on 48 strictly disjoint images captured `92.2%` token variance at 256 dims (`D=2048`).
   - Achieved **2.5–3.2× faster QA latency** (`419–549 ms` per 4 Qs vs `1,330–1,390 ms` for image codecs).
   - Linear PCA trailed decoded latent codecs on accuracy (`0.281` at 1 KB, `0.375` at 2 KB, `0.448` at 4 KB; BD-Rate `+191.7%` vs `webp_psnr_fine`), motivating learned 1D semantic tokenizers or VQ soft-prefix projectors.
3. **Streaming 16-Stream Video NIAH (`T=32` frames, 3 needles, cosine dedup threshold `0.94`, avg `5.12/32` keyframes):**
   - **4 KB stream (~128 B/frame):** `latent_dct_dedup` **`0.354`** vs `webp_per_frame` `0.250` (`+10.4 pts`) vs `soft_prefix_dedup` `0.229` (`131 ms`).
   - **8 KB stream (~255 B/frame):** `latent_dct_dedup` **`0.500`** vs `webp_per_frame` `0.250` (**`+25.0 pts`, 2× accuracy**) vs `soft_prefix_dedup` `0.229` (`148 ms`).
   - **16 KB stream (~508 B/frame):** `latent_dct_dedup` **`0.438`** vs `webp_per_frame` `0.417` vs `soft_prefix_dedup` `0.333` (`160 ms`).
   - `soft_prefix_dedup` answered **2.0–2.9× faster** (`131–160 ms` vs `311–323 ms` warm WebP / `375–383 ms` DCT-rANS).

---

## 5. Limitations & Next Directions

- **Single-image 256px ceiling & ultra-low-rate crossover:** At 256–512 B on 256px (and 1 KB on 384px), `webp_psnr_fine` outperforms entropy-coded SD-VAE latents because fixed-resolution latent tensors drop below ~1 bit/dim before WebP sacrifices spatial resolution. Hybrid rate-controlled latent resolution (or adaptive DC-only band truncation) could close the 256–512 B regime.
- **Cross-family judge scale:** The `SmolVLM-Instruct` check ran at N=48; scaling it to the full N=288 384px reconstructions is a straightforward follow-up to tighten its BD-Rate CI.
- **Soft-prefix quality:** Pure linear PCA over frozen `Qwen2.5-VL` visual tokens validates the 2.5–3.2× latency gain but underperforms SD-VAE latents in QA accuracy. Pretrained 1D semantic tokenizers (e.g., TiTok 32–128 discrete tokens) or a lightweight trained soft-prefix compressor/VQ projector are the highest-leverage next step for zero-decode visual memory.
- **Encoding latency:** On CPU, the `webp_psnr_fine` grid search is slow; in production, a single quality estimate or codec-level R-D model avoids exhaustive search, while `dct_rans` / `rwht_e8` encode in `10–145 ms`.
