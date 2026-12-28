# dpa4-mtt-s5000

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/协议-MITNC--1.0-4338CA?style=for-the-badge" alt="MITNC-1.0" /></a>
</p>

面向 **摩尔线程 MTT S5000 (`mp_31`)** 的 **DPA4C Nano** 大原子模型原生 MUSA C++ 高性能训练、严格合法 `fp16x6` Ozaki FP32 + FP64 推理、4-Bank MTGPU MIR 寄存器重着色与纯 GPU 驻留分子动力学引擎（`v19` 获奖封板源码）。

> **三等奖（总成绩第 5 名 / Third Prize）** — *国产全功能 GPU 科学应用挑战赛（DPA × 摩尔线程 MTT S5000）*（北京科学智能研究院 AISI × 摩尔线程，2026 年 12 月 · 共 273 个参赛账号、1,949 笔提交）。

---

## 官方实测成绩总览

基于 **摩尔线程 MTT S5000**（`mp_31`，全量白盒从源码编译，零预编译二进制，强制校验 **644/644 核零寄存器溢出**，最优提交 `#174184`）：

### 官方 50 卡隐藏 B 榜终评成绩（2026-12-24 终审更新版）

在 **50 张独立物理 MTT S5000** 上按官方乱序前后双基线“夹心”协议（`A_pre → 50 候选 → A_post`，100% OCI 环境隔离回滚，隐藏 `test-B` 最高 16,384 原子）取几何均值：

| 评测维度 | 官方 50 卡 B 榜成绩 | 说明 |
| --- | ---: | --- |
| **最终排名与奖项** | **第 5 名（三等奖）** | 50 卡位次区间 `#5–6` · 跨卡变异系数 `CV = 2.19%` |
| **综合总加速比 (`S_total`)** | **`139.28x`** | 跨 50 张独立物理卡 `√(训练 × 推理)` 几何均值 |
| **训练加速比 (`S_train`)** | **`606.99x`** | 官方统一标准隐藏训练评测（`A01` / `A08` / `G06` 三体系） |
| **推理与 MD 加速比 (`S_infer`)** | **`31.96x`** | 隐藏 `test-B` 9 组尺度（`A01`/`A08`/`G06` × `S`/`M`/`L`），L1–L4 黑盒门禁全过 |

### 官方公开 A 榜分项成绩

| 评测维度 | 官方 Split-A 实测成绩 | 子项明细 |
| --- | ---: | --- |
| **综合总加速比 (`S_total`)** | **`141.49x`** | 训练与推理总加速比几何均值（`141.4925x`） |
| **训练加速比 (`S_train`)** | **`612.12x`** | `A08`: `781.97x` · `G06`: `601.57x` · `A01`: `487.56x` |
| **推理与 MD 加速比 (`S_infer`)** | **`32.71x`** | `G06-S`: `37.85x` · `A01-L`: `36.57x` · `A08-L`: `36.29x` · `G06-L`: `35.69x` · `G06-M`: `34.92x` · `A08-S`: `30.09x` · `A08-M`: `29.39x` · `A01-M`: `29.04x` · `A01-S`: `26.63x` |
| **科学应用复算分 (`App`)** | **`95.30 / 100`** | `G06`（单层 InSe）: `100.00` · `A01`（液态 CrCoNi）: `94.65` · `A08`（液态 Ag–Pd）: `91.25` |

### 核心架构与关键技术创新

1. **严格合法的推理数值精度（`fp16x6` Ozaki FP32 + FP64 能量/维里隔离）**
   - 强制禁用 TF32、AMP 与 MUSA Double-Cast（`TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0`、`TORCH_USE_MUSA_DOUBLE_CAST=0`、`TRITON_F32_DEFAULT=ieee`、`DP_AMP_INFER=0`、`DP_TF32_INFER=0`）。
   - 采用严格合法的 3-slice × 6-term `fp16x6` Ozaki FP32 仿真与 FP64 全局能量/维里累加（零 `fp16x3`/TF32/fast-math 近似）。
   - 单点推理（`predict.sh`）、微正则 NVE（`short_nve`）与生产 NVT 轨迹严格共用同一套力核（`dw_e0e1 = 0`）。

2. **644/644 多编译单元零溢出构建 + 4-Bank MTGPU MIR 寄存器重着色**
   - 内置静态 MTGPU MIR 4-Bank 寄存器重着色器（`mir_recolor_4bank_v2.py`），自动消除 `mp_31` 高寄存器压力融合核的 Bank Conflict 与本地内存溢出。
   - 构建期通过 `audit_mubin_notes.py` 对全部 6 个原生 `.mubin` 产物执行严格 `.note` 审计，强制校验 **644/644 核均为 `0 B` 寄存器溢出**：
     - `infer_engine`：`dpa4c_kernels.mubin`（220 核）+ `dpa4c_v7_kernels.mubin`（203 核）
     - `gpu_md`：`dpa4c_md_kernels.mubin`（42 核）
     - `train_engine`：`dpa4c_train_kernels.mubin`（35 核）+ `dpa4c_train_v6.mubin`（8 核）+ `dpa4c_train_v7.mubin`（136 核）

3. **分体裁原生融合训练引擎（`opt_src/train_engine/`，V5 / V6 / V7 + Direct-C11）**
   - 显式调用 `dp --pt-expt` 并通过轻量钩子（`install_pt_expt_training.py`）接入原生后端，完整保留上游配置解析、全部 17 组参数全量微调、`validation_data.numb_btch=1` 与标准 `.pt2` 导出。
   - 通过 C11 MUSA Driver API 直连发射器（`dpa4c_train*_launcher.c`）与 MUSAGraph 复放，针对三类体系特化融合核图：
     - **`A08`（云端 `781.97x`）**：3-launch `PackMode=0` + Direct-C11（`v18_units/a08_al3_b{0,3,4}.mu`）。
     - **`G06`（云端 `601.57x`）**：3-launch `B0/B3/B45` + 11-bit IEEE FP16 FMMA16 回传融合 + Single-Tail `STG.B128` + Direct-C11（`v18_units/g06_ag5_b{0,3,4,5}.mu`）。
     - **`A01`（云端 `487.56x`）**：5-launch FMMA16 回传融合 + `b4_sreg8_pf2_om` + `b5_te_burst5` + `MG-500`（`a01_lead.mu`、`dpa4c_train_v7_kernels.mu`）。
     - 支持通用融合路径与原生 `pt-expt` 自动回退，覆盖任意尺寸与元素组合。

4. **分尺度推理核与纯 GPU 驻留分子动力学引擎（`opt_src/infer_engine/`、`opt_src/gpu_md/`）**
   - 自动路由（`router.py`、`cand_musa.py`）按体系规模与元素特征派发特化 `mp_31` 核：L-tier `ce42`+`vecro` S1+`ALanes=16` K3+`eff_sigma=5.5`、G06-L 双缓冲 `vecro 90r` S1+`1808B` K3、G06-M 2L `sq54`、S-tier `A01-S` 144K 双缓冲 `sq48_cub`+`ce42 v2f32` K3 与 `G06-S` `fast8te`。
   - **纯 GPU 驻留 MD（`gpu_md/`）**：Velocity Verlet（NVE）与延迟 BAOAB Langevin（NVT）积分器，集成多步 MUSAGraph、3D Morton 空间重排、Verlet 邻居表溢出回滚以及保留 `os.fsync()` 的持久化异步审计输出。

---

## 仓库目录结构

```text
.
├── train/
│   ├── run_train.sh                      # 微调训练与 frozen .pt2 导出入口（显式调用 dp --pt-expt）
│   └── recipes/                          # 三题原始训练配方（A01.json、A08.json、G06.json）
├── infer/
│   ├── predict.sh                        # 单点流式 JSON 推理服务入口
│   └── md.sh                             # 受控 NVE / 生产 NVT 分子动力学入口
├── application/
│   ├── A01/run_app_a01.py                # 液态 CrCoNi（2684 K）pRDF、PCG64 零模型与 Holm 校正
│   ├── A08/run_app_a08.py                # 液态 Ag–Pd（3063 K）NPT/NVT RDF 与三维 Einstein MSD 扩散
│   └── G06/run_app_g06.py                # 单层 InSe（300/500 K）Green–Kubo 热导率与声子力计算
├── opt_src/
│   ├── infer_engine/                     # 原生 MUSA C++ (mp_31) fp16x6 Ozaki 推理引擎与路由
│   │   └── cand_musa_src/                # build_mubin.sh、C11 发射器、*.mu 核与 4-Bank MIR 重着色器
│   ├── gpu_md/                           # 纯 GPU 驻留 Velocity Verlet (NVE) 与 BAOAB (NVT) 引擎
│   │   └── musa_src/                     # build_md_mubin.sh、dpa4c_md_kernels.mu、dpa4c_md_launcher.c
│   ├── train_engine/                     # 原生 MUSA C++ (mp_31) V5/V6/V7 融合训练引擎
│   │   └── musa_src/                     # build_train*.sh、C11 发射器、*.mu、astra4/、v18_units/
│   └── bench_scripts/                    # DeepMD 钩子安装、SHA-256 锁定 MUSA SDK 提取与零溢出审计脚本
├── Dockerfile.example                    # 脱敏独立白盒镜像构建模板
├── LICENSE                               # MIT + NO CLAUDE 协议（MITNC-1.0）
├── README.md                             # 英文文档
└── README.zh-CN.md                       # 简体中文文档
```

---

## 环境依赖与快速上手

### 从源码编译 6 个 `.mubin` 与零溢出校验

- **硬件**：摩尔线程 MTT S5000（`mp_31`）
- **软件**：MUSA 5.2（`mcc`、`libmusa`）、PyTorch-MUSA（`torch_musa`）、Triton-MUSA、DeepMD-kit（`pt-expt`）、NumPy、ASE 与 LAMMPS-MUSA（`application/` 复现脚本所需）。
- 完整白盒容器构建步骤参见 [`Dockerfile.example`](Dockerfile.example)。

```bash
export TORCH_MUSA_ARCH_LIST=31 ENABLE_COMPILE_FP64=1 DPA4C_REQUIRE_ZERO_SPILL=1
bash opt_src/infer_engine/cand_musa_src/build_mubin.sh
bash opt_src/train_engine/musa_src/build_train_mubin.sh
bash opt_src/gpu_md/musa_src/build_md_mubin.sh
python3 opt_src/bench_scripts/audit_mubin_notes.py --root opt_src
```

### 模型训练

```bash
bash train/run_train.sh \
  --task A01 \
  --recipe train/recipes/A01.json \
  --data /path/to/dataset \
  --pretrained-model /path/to/pretrained.pt \
  --output /path/to/output_dir
```

### 单点推理（流式 JSON 服务）

```bash
bash infer/predict.sh --serve --model /path/to/model.pt
```

### 受控分子动力学

```bash
bash infer/md.sh \
  --controlled-production \
  --model /path/to/model.pt \
  --config /path/to/md_config.json \
  --output /path/to/output_dir
```

### 科学应用分析复现

本仓库不包含原始数据集、初始 `.extxyz` 构型与微调权重文件；在备齐您自己的结构与权重后可直接运行：

```bash
python3 application/A01/run_app_a01.py --model "$A01_MODEL" --init /path/to/CrCoNi.extxyz --seeds 101 202 303 --out work/A01
python3 application/A08/run_app_a08.py --model "$A08_MODEL" --init-dir /path/to/A08_inits --out work/A08
python3 application/G06/run_app_g06.py --model "$G06_MODEL" --init-dir /path/to/G06_inits --step all --out work/G06
```

---

## 开源协议与第三方依赖声明

- 本仓库全部原创代码与文档采用 **[MIT + NO CLAUDE 协议（MITNC-1.0）](LICENSE)**（`Copyright (c) 2026 Dakara-Official`）。
- **运行时外部依赖**：本项目在运行时调用 [DeepMD-kit](https://github.com/deepmodeling/deepmd-kit)（LGPL-3.0）、PyTorch / `torch_musa`、Triton-MUSA、ASE 与 LAMMPS 等第三方科学计算库。本仓库未打包任何第三方源码、私有数据集、预编译二进制或预训练权重，各外部依赖均受其原有协议约束。
- **延伸项目**：本赛题沉淀的跨芯片算子优化与零溢出方法论已作为算力知识底座注入开源项目 [**EvoMatter**](https://github.com/Dakara-Official/EvoMatter)。
