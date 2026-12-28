# dpa4-mtt-s5000

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-4338CA?style=for-the-badge" alt="MITNC-1.0" /></a>
</p>

High-performance native MUSA C++ (`mp_31`) training, legal `fp16x6` Ozaki FP32 + FP64 inference, 4-bank MTGPU MIR register recoloring, and GPU-resident molecular dynamics engine for **DPA4C Nano** interatomic potentials on **Moore Threads MTT S5000** (`v19`).

> **Third Prize (5th Place Overall)** — *DPA × Moore Threads MTT S5000 Accelerated Materials Science Challenge* (AISI × Moore Threads, Dec 2026 · 273 participating accounts, 1,949 submissions).

---

## Highlights & Verified Official Speedups

Evaluated on **Moore Threads MTT S5000** (`mp_31`, offline whitebox build from source with **644/644 kernels verified zero register spill** and zero prebuilt binaries, submission `#174184`):

### Official 50-Card Hidden Split-B Final Leaderboard (Revised 2026-12-24)

Geometric mean across **50 independent physical MTT S5000 GPUs** under the official randomized pre/post-baseline sandwich protocol (`A_pre → 50 candidates → A_post`, 100% OCI rollback, hidden `test-B` up to 16,384 atoms):

| Category | Official 50-Card Split-B Result | Notes |
| --- | ---: | --- |
| **Final Rank & Award** | **#5 Overall (Third Prize)** | 50-card rank range `#5–6` · cross-card `CV = 2.19%` |
| **Combined (`S_total`)** | **`139.28x`** | `√(S_train × S_infer)` geometric mean across 50 independent GPUs |
| **Training (`S_train`)** | **`606.99x`** | Official standardized hidden training benchmark (`A01` / `A08` / `G06`) |
| **Inference & MD (`S_infer`)** | **`31.96x`** | 9 hidden `test-B` configurations (`A01`/`A08`/`G06` × `S`/`M`/`L`), L1–L4 gates passed |

### Official Public Split-A Breakdown

| Category | Official Public Split-A Result | Breakdown |
| --- | ---: | --- |
| **Combined (`S_total`)** | **`141.49x`** | Geometric mean of training & inference speedups (`141.4925x`) |
| **Training (`S_train`)** | **`612.12x`** | `A08`: `781.97x` · `G06`: `601.57x` · `A01`: `487.56x` |
| **Inference & MD (`S_infer`)** | **`32.71x`** | `G06-S`: `37.85x` · `A01-L`: `36.57x` · `A08-L`: `36.29x` · `G06-L`: `35.69x` · `G06-M`: `34.92x` · `A08-S`: `30.09x` · `A08-M`: `29.39x` · `A01-M`: `29.04x` · `A01-S`: `26.63x` |
| **Scientific Applications (`App`)** | **`95.30 / 100`** | `G06` (Monolayer InSe): `100.00` · `A01` (Liquid CrCoNi): `94.65` · `A08` (Liquid Ag–Pd): `91.25` |

### Core Architectural Principles

1. **Strict Legal Inference Precision (`fp16x6` Ozaki FP32 + FP64 Energy/Virial Isolation)**
   - Disables TF32, AMP, and MUSA double-cast unconditionally (`TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0`, `TORCH_USE_MUSA_DOUBLE_CAST=0`, `TRITON_F32_DEFAULT=ieee`, `DP_AMP_INFER=0`, `DP_TF32_INFER=0`).
   - Uses legal 3-slice × 6-term `fp16x6` Ozaki FP32 emulation (zero `fp16x3` / TF32 / fast-math shortcuts) paired with FP64 global energy and virial accumulation.
   - Guarantees identical force kernels across single-point inference (`predict.sh`), microcanonical NVE (`short_nve`), and production NVT MD (`dw_e0e1 = 0`).

2. **Automated 644/644 Multi-TU Zero-Spill Build + 4-Bank MTGPU MIR Register Recoloring**
   - Includes a static MTGPU MIR register recolorer (`mir_recolor_4bank_v2.py`) that eliminates register-bank conflicts and prevents local-memory spilling across heavy fused `mp_31` kernels.
   - Enforces mandatory zero-spill verification (`audit_mubin_notes.py`) across all 6 compiled `.mubin` archives (**644/644 kernels with `0 B` spill**):
     - `infer_engine`: `dpa4c_kernels.mubin` (220 kernels) + `dpa4c_v7_kernels.mubin` (203 kernels)
     - `gpu_md`: `dpa4c_md_kernels.mubin` (42 kernels)
     - `train_engine`: `dpa4c_train_kernels.mubin` (35) + `dpa4c_train_v6.mubin` (8) + `dpa4c_train_v7.mubin` (136)

3. **Regime-Specialized Fused MUSA Training (`opt_src/train_engine/`, V5 / V6 / V7 + Direct-C11)**
   - Explicit single-task `dp --pt-expt` backend registration (`install_pt_expt_training.py`) keeping upstream DeepMD-kit CLI parsing, full 17-parameter fine-tuning, `validation_data.numb_btch=1`, and standard `.pt2` freezing intact.
   - Task-regime fused kernel graphs with C11 MUSA Driver API direct dispatch (`dpa4c_train*_launcher.c`) and MUSAGraph replay:
     - **`A08` (`781.97x` cloud)**: 3-launch `PackMode=0` + Direct-C11 (`v18_units/a08_al3_b{0,3,4}.mu`).
     - **`G06` (`601.57x` cloud)**: 3-launch `B0/B3/B45` + 11-bit IEEE FP16 FMMA16 backmix + Single-Tail `STG.B128` + Direct-C11 (`v18_units/g06_ag5_b{0,3,4,5}.mu`).
     - **`A01` (`487.56x` cloud)**: 5-launch FMMA16 backmix + `b4_sreg8_pf2_om` + `b5_te_burst5` + `MG-500` (`a01_lead.mu`, `dpa4c_train_v7_kernels.mu`).
     - Automatic general-path fallback (`dpa4c_train_kernels.mu`, `astra4/*.mu`, `triton_double_bwd.py`, stock `pt-expt`) outside specialized regimes.

4. **Tier-Specialized Inference & Pure-GPU Resident MD (`opt_src/infer_engine/`, `opt_src/gpu_md/`)**
   - Automatic router (`router.py`, `cand_musa.py`) dispatching size- and chemistry-specialized `mp_31` kernels:
     - **L-tier**: `ce42` + `vecro` S1 + `ALanes=16` K3 + `eff_sigma=5.5` (`dpa4c_v18_ltier_x6.mu`, `dpa4c_v19_lm_x6.mu`); `G06-L` 2-Buffer `vecro 90r` S1 + `1808B` K3 (`dpa4c_v18_g06.mu`).
     - **M-tier**: `G06-M` 2-launch `sq54` + specialized `v12`/`v19` fused kernels.
     - **S-tier**: `A01-S` 144K 2-Buffer `sq48_cub` + `ce42 v2f32` K3 (`dpa4c_v19_stier.mu`) and `G06-S` `fast8te` fused kernel.
   - **GPU-Resident MD (`gpu_md/`)**: Pure-GPU Velocity Verlet (NVE) and delayed BAOAB Langevin (NVT) integrators with multi-step MUSAGraph capture, 3D Morton spatial reordering, neighbor-skin refresh with overflow rollback, and durable `os.fsync()` asynchronous audit emission.

---

## Repository Structure

```text
.
├── train/
│   ├── run_train.sh                      # Fine-tuning & frozen .pt2 export entrypoint (`dp --pt-expt`)
│   └── recipes/                          # Original competition recipes (A01.json, A08.json, G06.json)
├── infer/
│   ├── predict.sh                        # Single-point streaming JSON inference server
│   └── md.sh                             # Controlled NVE / production NVT MD runner
├── application/
│   ├── A01/run_app_a01.py                # Liquid CrCoNi (2684 K) pRDF, PCG64 null model & Holm analysis
│   ├── A08/run_app_a08.py                # Liquid Ag–Pd (3063 K) NPT/NVT RDF & 3D Einstein MSD diffusion
│   └── G06/run_app_g06.py                # Monolayer InSe (300/500 K) Green–Kubo κ(T) & phonon forces
├── opt_src/
│   ├── infer_engine/                     # Native MUSA C++ (mp_31) fp16x6 Ozaki inference engine & router
│   │   └── cand_musa_src/                # build_mubin.sh, C11 launcher, *.mu kernels, 4-bank MIR recolorer
│   ├── gpu_md/                           # GPU-resident Velocity Verlet (NVE) & BAOAB (NVT) MD engine
│   │   └── musa_src/                     # build_md_mubin.sh, dpa4c_md_kernels.mu, dpa4c_md_launcher.c
│   ├── train_engine/                     # Native MUSA C++ (mp_31) V5/V6/V7 fused training engine
│   │   └── musa_src/                     # build_train*.sh, C11 launchers, *.mu, astra4/, v18_units/
│   └── bench_scripts/                    # DeepMD hook installer, SHA-256 MUSA SDK extractor & spill auditor
├── Dockerfile.example                    # Sanitized whitebox container build template
├── LICENSE                               # MIT + NO CLAUDE License (MITNC-1.0)
├── README.md                             # English documentation
└── README.zh-CN.md                       # Simplified Chinese documentation
```

---

## Requirements & Quick Start

### Environment & Building `.mubin` Archives from Source

- **Hardware**: Moore Threads MTT S5000 (`mp_31`)
- **Software**: MUSA 5.2 (`mcc`, `libmusa`), PyTorch-MUSA (`torch_musa`), Triton-MUSA, DeepMD-kit (`pt-expt`), NumPy, ASE, and LAMMPS-MUSA (for `application/` scripts).
- See [`Dockerfile.example`](Dockerfile.example) for the complete offline whitebox build sequence (compiling all 6 `.mubin` archives and running `audit_mubin_notes.py` for 644/644 zero-spill enforcement).

```bash
export TORCH_MUSA_ARCH_LIST=31 ENABLE_COMPILE_FP64=1 DPA4C_REQUIRE_ZERO_SPILL=1
bash opt_src/infer_engine/cand_musa_src/build_mubin.sh
bash opt_src/train_engine/musa_src/build_train_mubin.sh
bash opt_src/gpu_md/musa_src/build_md_mubin.sh
python3 opt_src/bench_scripts/audit_mubin_notes.py --root opt_src
```

### Training

```bash
bash train/run_train.sh \
  --task A01 \
  --recipe train/recipes/A01.json \
  --data /path/to/dataset \
  --pretrained-model /path/to/pretrained.pt \
  --output /path/to/output_dir
```

### Single-Point Inference (Streaming JSON Server)

```bash
bash infer/predict.sh --serve --model /path/to/model.pt
```

### Controlled Molecular Dynamics

```bash
bash infer/md.sh \
  --controlled-production \
  --model /path/to/model.pt \
  --config /path/to/md_config.json \
  --output /path/to/output_dir
```

### Application Analysis Pipelines

Datasets, initial `.extxyz` structures, and fine-tuned checkpoints are not included in this repository. With your own structures and checkpoints:

```bash
python3 application/A01/run_app_a01.py --model "$A01_MODEL" --init /path/to/CrCoNi.extxyz --seeds 101 202 303 --out work/A01
python3 application/A08/run_app_a08.py --model "$A08_MODEL" --init-dir /path/to/A08_inits --out work/A08
python3 application/G06/run_app_g06.py --model "$G06_MODEL" --init-dir /path/to/G06_inits --step all --out work/G06
```

---

## License & Third-Party Dependencies

- All original source files in this repository are licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`Copyright (c) 2026 Dakara-Official`).
- **Runtime Dependencies**: This codebase interfaces at runtime with third-party scientific computing libraries — including [DeepMD-kit](https://github.com/deepmodeling/deepmd-kit) (LGPL-3.0), PyTorch / `torch_musa`, Triton-MUSA, ASE, and LAMMPS. No third-party source code, proprietary datasets, prebuilt `.mubin`/`.so` binaries, or pretrained model weights are bundled in this repository; each external dependency remains governed by its own license.
- **Related Work**: The cross-chip optimization principles and zero-spill methodology discovered in this competition directly seeded the foundation layer of [**EvoMatter**](https://github.com/Dakara-Official/EvoMatter).
