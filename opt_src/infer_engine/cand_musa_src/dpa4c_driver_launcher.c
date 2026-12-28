// Pure C11 MUSA Driver API Launcher for DPA4C Nano Device-Only `.mubin` (mp_31).
//
// Zero dependency on MUSA headers or `libmusart.so`: dynamically resolves
// `muCtxGetCurrent`, `muModuleLoadData`, `muModuleLoad`, `muModuleGetFunction`,
// and `muLaunchKernel` from the host driver's `libmusa.so` via `dlsym`/`dlopen`
// (identical to Triton 3.6.0's proven Driver API path on MTT S5000).
//
// ABI 2707 keeps the 220 v6 kernels and the 43-slot descriptor unchanged.
// The 138 companion kernels use DESC or fixed device addresses.
// Every device argument buffer fits in 164 B (<= 24 parameters).
//
// :v6 (ABI 2622) K2 dispatch modes via `k2_warps` + Jet/Spline (`use_jet` in {0..26}):
//   - 1, 2, 4, 8 : P0+RC4 1-Wave32/atom AS1 + Pointer-Induct K4-packed gvec4 FittingNet (`w1..w8`)
//   - 3          : P1a+RC4 3-Wave Split-N K2 (`sn3`, 96T, U4 pointer-induct, EXP2_FF SiLU)
//   - 6          : Wave 3/4 6-Wave Split-K2 (`sn6`, 192T, EXP2_FF SiLU, 0 B spill)
//   - 12         : Fused K1+Split-N3 K2 (`k12[_jet]`; auto-promotes to `k12[_spline]_sn6` if k1_blk==192)
//   - 16, 48     : Wave 6 SHFL_SYNC B4W4 (e0: DS1_LMS=0, 13,232 B -> 4 CTAs/MP; e1: 4 CTAs/MP, 0 B spill)
//   - 18         : Fused S-Tier `k12_spline_sn6_b192` (2,224 B LMS) or `k12_sn6_jet_b192` (fallback K1+sn6)
//   - 20         : Wave 5/6 Fused M-Tier `k12_spline_w2_b64` (2 atoms/CTA, 2,352 B LMS; fallback K1+w2)
//   - 24         : RC3/4 Register-batched 2-atoms/warp static-LMS K2 (`b2w4`, 8 atoms/CTA)
//   - 28         : Wave 6 SHFL_SYNC B4W2 (e0: DS1_LMS=0, 6,704 B -> 8 CTAs/MP; full_e1/e1: 8/7 CTAs/MP, 0 B spill)
//   - 32, 64     : P3b/c Dynamic-LMS XOR-swizzled K2 (`lms32` 117,152 B / `lms64` 135,840 B, fallback `b4w4`)
//   - 34         : Wave 7 Double-Buffered SMEM-Weight K2 `a16w6` (16 atoms/CTA, 192T, 13,360 B LMS, 0 B512, 0 B spill)
//   - 36         : Wave 7 Double-Buffered SMEM-Weight K2 `a32w6` (32 atoms/CTA, 192T, 19,504 B LMS, 0 B512, 0 B spill)
//   - 38, 40, 42 : Wave 8 Vectorized Double-Buffered K2_T4X4 (`t4x4_m8` 96T, `t4x4_m16` 96T, `t4x4_m32` 192T, saved s_ro)
//   - 44, 46     : Wave 8 Activation-Stationary 3-Warp K2_ASTAT (`astat_m8` 96T, `astat_m16` 96T, 6 barriers, saved s_ro)
//   - 50         : Wave 9 Track A Upgraded Native `.mu` muBLAS Companion (16 atoms/CTA fvec4 `k2m_*`, B1 `addmm_`)
//   - 52, 54     : Round-3 Fused Warp-SoA K2 (`wsoa_b2` 64T 4a/CTA, `wsoa_b4` 128T 16a/CTA, 0 B dyn LMS)
//   - 56, 58     : Round-3 Decoupled 3-Launch Warp-SoA K2 (`fit_wsoa_b4` 16a/CTA, `fit_wsoa_b8` 32a/CTA, 0 CTA barriers)
//   - 60         : Round-3 Fused ASTAT v2 (`astat8_v2` 96T 8a/CTA, outer-product FMA + 2-stage LD128 prefetch)
//   - 62         : Round-3 Decoupled 3-Launch ASTAT v2 (`fit_astat16_v2` 192T 16a/CTA, 2x L1 weight reuse)
//   - 66, 68     : Round-4 Decoupled DS-in-LMS Warp-SoA (`fit_wsoa_b4_u1_dslms`, `fit_wsoa_b4_u2_dslms`, 128T 16a/CTA, 0 DS HBM)
//   - 70, 72     : Round-4 M-Tier Fused Warp-SoA (`wsoa_b2_u4` 64T 4a/CTA, `wsoa_b1_ilp2` 64T 2a/CTA 2-acc ILP)
//   - 74         : Round-4 Decoupled DS-in-LMS M-Tier (`fit_wsoa_b2` 64T 4a/CTA, 0 barriers, 0 DS HBM)
//   - 76, 78     : Round-4 Decoupled SMEM-Weight (`fit_smemw_m32_k24` 256T 32a/CTA, `fit_smemw_m16_k32` 128T 16a/CTA)
//   - 80, 82, 84 : Round-5 SIMT readout with decoupled fitting
//   - 90, 92, 94 : Fused 8-atom K2 (two independent warps, or three cooperating warps for 94)
//   - use_jet=0,5: 8-lane No-Jet recompute K3 (0-ULP baseline)
//   - use_jet=1..4, 6..11: Wave 4 exact-MLP cached-JET paths (AoS / SoA / 4TE / ILP2)
//   - use_jet=12 : Wave 5/6 Zero-JET 2-Zone Radial Cubic Spline (`k1_spline_1te` / `k12_spline_*` + `k3_spline_1te`)
//   - use_jet=13 : Wave 6 Zero-JET Spline + 4-atoms/CTA K1_x4 (when k1_blk==128) + K3 BAOAB f0 x4
//   - use_jet=14 : Wave 7 Zero-JET Spline + K1_x4 + Newton-3rd-Law K3_noGredJ (2^32 u64 atomicAdd) + Self-Zeroing K4
//   - use_jet=15 : Wave 7 Plan-B Zero-JET Spline + K1_x4 + non-atomic hoisted-prefetch K3_x4_v2
//   - use_jet=16..19: Wave 8 Chessboard Half-List K1_HALF_X4 (16:a16, 17:a16_edr, 18:a32, 19:a32_edr) + K3_HALF_X4 + K4
//   - use_jet=20,21: Wave 9 Track B2 Non-Atomic Spline-First K3_OPT (`j20`: x4 4 atoms/CTA, `j21`: x2w2 2 atoms/CTA 64L/atom)
//   - use_jet=22 : Round-3 Compacted K1_OPT (`dpa4c_k1_opt_x4_b128`) + K3_OPT_X4
//   - use_jet=23 : Round-4 Fast K1_X4_REV[_CHK] + Standard K2 + Atomic-Free K3_LOCAL + K4_TRANS_V2
//   - use_jet=24 : Round-4 Fused RO_FWD ONLY (`K1_X4_REV_RO[_CHK]` -> decoupled FIT + RO_BWD -> K3_LOCAL -> K4_TRANS_V2)
//   - use_jet=25 : Round-4 Full 4-Kernel Fused RO_FWD+RO_BWD (`K1_X4_REV_RO[_CHK]` -> decoupled FIT -> K3_LOCAL_RO -> K4_TRANS_V2)
//   - use_jet=26 : Round-4 Fused RO_BWD ONLY (`K1_X4_REV[_CHK]` -> RO_FWD + decoupled FIT -> K3_LOCAL_RO -> K4_TRANS_V2)
//
// Hot launch path (`dpa4c_musa_step_efv` / `dpa4c_musa_step_baoab`):
//   - Zero host allocations, zero stream synchronizations, lock-free context cache hit.
//   - 100% `torch.musa.MUSAGraph`-capturable when `dpa4c_musa_ensure_loaded()` is
//     called during `prepare_context()` prior to capture.

#include <dlfcn.h>
#include <errno.h>
#ifndef RTLD_DEFAULT
#define RTLD_DEFAULT ((void *)0)
#endif
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int MUresult;
typedef void* MUcontext;
typedef void* MUmodule;
typedef void* MUfunction;
typedef void* MUstream;

typedef MUresult (*pfn_muCtxGetCurrent)(MUcontext* pctx);
typedef MUresult (*pfn_muModuleLoadData)(MUmodule* module, const void* image);
typedef MUresult (*pfn_muModuleLoad)(MUmodule* module, const char* fname);
typedef MUresult (*pfn_muModuleUnload)(MUmodule hmod);
typedef MUresult (*pfn_muModuleGetFunction)(MUfunction* hfunc, MUmodule hmod, const char* name);
typedef MUresult (*pfn_muFuncSetAttribute)(MUfunction hfunc, int attrib, int value);
typedef MUresult (*pfn_muLaunchKernel)(
    MUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    MUstream hStream,
    void** kernelParams,
    void** extra
);
typedef MUresult (*pfn_muTensorDescriptorEncode)(
    void* tensorMap, int tensorDataType, uint32_t tensorRank,
    void* globalAddress, const uint64_t* globalDim, const uint64_t* globalStrides,
    int interleave, uint64_t oobFill
);

#define MU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES 8
#define K2_LMS32_SHMEM_BYTES    117152u
#define K2_LMS64_SHMEM_BYTES    135840u

enum {
    KFN_K1_B128                         = 0,
    KFN_K1_B256                         = 1,
    KFN_K1_GEN_B128                     = 2,
    KFN_K1_JET_B128                     = 3,
    KFN_K1_JET_B256                     = 4,
    KFN_K1_JET_FAST_B128                = 5,
    KFN_K1_JET_FAST_B256                = 6,
    KFN_K1_JET_FAST_U8_B128             = 7,
    KFN_K1_JET_FAST_SOA_B128            = 8,
    KFN_K1_JET_4TE_AOS_B128             = 9,
    KFN_K1_JET_4TE_SOA_B128             = 10,
    KFN_K1_JET_ILP2_AOS_B128            = 11,
    KFN_K1_JET_ILP2_SOA_B128            = 12,
    KFN_K2_W1_E0                        = 13,
    KFN_K2_W1_E1                        = 14,
    KFN_K2_W2_E0                        = 15,
    KFN_K2_W2_E1                        = 16,
    KFN_K2_W4_E0                        = 17,
    KFN_K2_W4_E1                        = 18,
    KFN_K2_W8_E0                        = 19,
    KFN_K2_W8_E1                        = 20,
    KFN_K2_SN3_E0                       = 21,
    KFN_K2_SN3_E1                       = 22,
    KFN_K2_SN6_E0                       = 23,
    KFN_K2_SN6_E1                       = 24,
    KFN_K12_B128_E0                     = 25,
    KFN_K12_B128_E1                     = 26,
    KFN_K12_B256_E0                     = 27,
    KFN_K12_B256_E1                     = 28,
    KFN_K12_JET_B128_E0                 = 29,
    KFN_K12_JET_B128_E1                 = 30,
    KFN_K12_JET_B256_E0                 = 31,
    KFN_K12_JET_B256_E1                 = 32,
    KFN_K12_SN6_JET_B192_E0             = 33,
    KFN_K12_SN6_JET_B192_E1             = 34,
    KFN_K2_B2W4_E0                      = 35,
    KFN_K2_B2W4_E1                      = 36,
    KFN_K2_B4W4_E0                      = 37,
    KFN_K2_B4W4_E1                      = 38,
    KFN_K2_B4W4_FULL_E0                 = 39,
    KFN_K2_B4W4_FULL_E1                 = 40,
    KFN_K2_B4W2_E0                      = 41,
    KFN_K2_B4W2_E1                      = 42,
    KFN_K2_B4W2_FULL_E0                 = 43,
    KFN_K2_B4W2_FULL_E1                 = 44,
    KFN_K2_LMS32_E0                     = 45,
    KFN_K2_LMS32_E1                     = 46,
    KFN_K2_LMS64_E0                     = 47,
    KFN_K2_LMS64_E1                     = 48,
    KFN_K3_EFV_V0_B128                  = 49,
    KFN_K3_EFV_V1_B128                  = 50,
    KFN_K3_EFV_V0_B256                  = 51,
    KFN_K3_EFV_V1_B256                  = 52,
    KFN_K3_BAOAB_F0_B128                = 53,
    KFN_K3_BAOAB_F1_B128                = 54,
    KFN_K3_BAOAB_F0_B256                = 55,
    KFN_K3_BAOAB_F1_B256                = 56,
    KFN_K3_EFV_GEN_V0_B128              = 57,
    KFN_K3_EFV_GEN_V1_B128              = 58,
    KFN_K3_BAOAB_GEN_F0_B128            = 59,
    KFN_K3_BAOAB_GEN_F1_B128            = 60,
    KFN_K3_JET_EFV_V0_B128              = 61,
    KFN_K3_JET_EFV_V1_B128              = 62,
    KFN_K3_JET_EFV_V0_B256              = 63,
    KFN_K3_JET_EFV_V1_B256              = 64,
    KFN_K3_JET_BAOAB_F0_B128            = 65,
    KFN_K3_JET_BAOAB_F1_B128            = 66,
    KFN_K3_JET_BAOAB_F0_B256            = 67,
    KFN_K3_JET_BAOAB_F1_B256            = 68,
    KFN_K3_JET_FAST_EFV_V0_B128         = 69,
    KFN_K3_JET_FAST_EFV_V0_B256         = 70,
    KFN_K3_JET_FAST_BAOAB_F0_B128       = 71,
    KFN_K3_JET_FAST_BAOAB_F1_B128       = 72,
    KFN_K3_JET_FAST_BAOAB_F0_B256       = 73,
    KFN_K3_JET_FAST_BAOAB_F1_B256       = 74,
    KFN_K3_JET_1TE_EFV_V0_B64           = 75,
    KFN_K3_JET_1TE_EFV_V1_B64           = 76,
    KFN_K3_JET_1TE_EFV_V0_B96           = 77,
    KFN_K3_JET_1TE_EFV_V1_B96           = 78,
    KFN_K3_JET_1TE_EFV_V0_B128          = 79,
    KFN_K3_JET_1TE_EFV_V1_B128          = 80,
    KFN_K3_JET_1TE_BAOAB_F0_B64         = 81,
    KFN_K3_JET_1TE_BAOAB_F1_B64         = 82,
    KFN_K3_JET_1TE_BAOAB_F0_B96         = 83,
    KFN_K3_JET_1TE_BAOAB_F1_B96         = 84,
    KFN_K3_JET_1TE_BAOAB_F0_B128        = 85,
    KFN_K3_JET_1TE_BAOAB_F1_B128        = 86,
    KFN_K3_JET_1TE_EFV_V0_B64_AOS       = 87,
    KFN_K3_JET_1TE_EFV_V1_B64_AOS       = 88,
    KFN_K3_JET_1TE_EFV_V0_B96_AOS       = 89,
    KFN_K3_JET_1TE_EFV_V1_B96_AOS       = 90,
    KFN_K3_JET_1TE_EFV_V0_B128_AOS      = 91,
    KFN_K3_JET_1TE_EFV_V1_B128_AOS      = 92,
    KFN_K3_JET_1TE_BAOAB_F0_B64_AOS     = 93,
    KFN_K3_JET_1TE_BAOAB_F1_B64_AOS     = 94,
    KFN_K3_JET_1TE_BAOAB_F0_B96_AOS     = 95,
    KFN_K3_JET_1TE_BAOAB_F1_B96_AOS     = 96,
    KFN_K3_JET_1TE_BAOAB_F0_B128_AOS    = 97,
    KFN_K3_JET_1TE_BAOAB_F1_B128_AOS    = 98,
    KFN_K4                              = 99,
    KFN_K1_SPLINE_1TE_B64               = 100,
    KFN_K1_SPLINE_1TE_B96               = 101,
    KFN_K1_SPLINE_1TE_B128              = 102,
    KFN_K12_SPLINE_SN6_B192_E0          = 103,
    KFN_K12_SPLINE_SN6_B192_E1          = 104,
    KFN_K12_SPLINE_W2_B64_E0            = 105,
    KFN_K12_SPLINE_W2_B64_E1            = 106,
    KFN_K3_SPLINE_1TE_EFV_V0_B64        = 107,
    KFN_K3_SPLINE_1TE_EFV_V1_B64        = 108,
    KFN_K3_SPLINE_1TE_EFV_V0_B96        = 109,
    KFN_K3_SPLINE_1TE_EFV_V1_B96        = 110,
    KFN_K3_SPLINE_1TE_EFV_V0_B128       = 111,
    KFN_K3_SPLINE_1TE_EFV_V1_B128       = 112,
    KFN_K3_SPLINE_1TE_BAOAB_F0_B64      = 113,
    KFN_K3_SPLINE_1TE_BAOAB_F1_B64      = 114,
    KFN_K3_SPLINE_1TE_BAOAB_F0_B96      = 115,
    KFN_K3_SPLINE_1TE_BAOAB_F1_B96      = 116,
    KFN_K3_SPLINE_1TE_BAOAB_F0_B128     = 117,
    KFN_K3_SPLINE_1TE_BAOAB_F1_B128     = 118,
    KFN_K3_SPLINE_1TE_BAOAB_F0_B128_X4      = 119,
    KFN_K1_SPLINE_1TE_B128_X4               = 120,
    KFN_K2_A32W6_E0                         = 121,
    KFN_K2_A32W6_E1                         = 122,
    KFN_K2_A16W6_E0                         = 123,
    KFN_K2_A16W6_E1                         = 124,
    KFN_K3_NOGREDJ_SPLINE_B128_X4           = 125,
    KFN_K3_NOGREDJ_SPLINE_B64_X2            = 126,
    KFN_K3_NOGREDJ_SPLINE_EFV_V1_B128_X4    = 127,
    KFN_K4_BAOAB_UNPACK_F0_B128             = 128,
    KFN_K4_BAOAB_UNPACK_F1_B128             = 129,
    KFN_K4_EFV_UNPACK_B128                  = 130,
    KFN_K3_SPLINE_1TE_BAOAB_F0_B128_X4_V2   = 131,
    KFN_K2_T4X4_M8_E0                       = 132,
    KFN_K2_T4X4_M8_E1                       = 133,
    KFN_K2_T4X4_M16_E0                      = 134,
    KFN_K2_T4X4_M16_E1                      = 135,
    KFN_K2_T4X4_M32_E0                      = 136,
    KFN_K2_T4X4_M32_E1                      = 137,
    KFN_K2_ASTAT_M8_E0                      = 138,
    KFN_K2_ASTAT_M8_E1                      = 139,
    KFN_K2_ASTAT_M16_E0                     = 140,
    KFN_K2_ASTAT_M16_E1                     = 141,
    KFN_K2M_READOUT_FWD_B128                = 142,
    KFN_K2M_EP0_B128                        = 143,
    KFN_K2M_EP1_B128                        = 144,
    KFN_K2M_EP2_E0_B128                     = 145,
    KFN_K2M_EP2_E1_B128                     = 146,
    KFN_K2M_EP3_B128                        = 147,
    KFN_K2M_EP4_B128                        = 148,
    KFN_K2M_READOUT_BWD_B128                = 149,
    KFN_K1_HALF_SPLINE_B128_X4_A16          = 150,
    KFN_K1_HALF_SPLINE_B128_X4_A16_EDR      = 151,
    KFN_K1_HALF_SPLINE_B128_X4_A32          = 152,
    KFN_K1_HALF_SPLINE_B128_X4_A32_EDR      = 153,
    KFN_K3_HALF_SPLINE_B128_X4              = 154,
    KFN_K3_HALF_SPLINE_B64_X2               = 155,
    KFN_K3_HALF_SPLINE_EDR_B128_X4          = 156,
    KFN_K3_HALF_SPLINE_EDR_B64_X2           = 157,
    KFN_K3_HALF_SPLINE_EFV_V1_B128_X4       = 158,
    KFN_K3_OPT_X4_EFV_V0_B128               = 159,
    KFN_K3_OPT_X4_EFV_V1_B128               = 160,
    KFN_K3_OPT_X4_BAOAB_F0_B128             = 161,
    KFN_K3_OPT_X4_BAOAB_F1_B128             = 162,
    KFN_K3_OPT_X2W2_EFV_V0_B128             = 163,
    KFN_K3_OPT_X2W2_EFV_V1_B128             = 164,
    KFN_K3_OPT_X2W2_BAOAB_F0_B128           = 165,
    KFN_K3_OPT_X2W2_BAOAB_F1_B128           = 166,
    KFN_K2_RO_FWD_DESC_B128                 = 167,
    KFN_K2_RO_BWD_DESC_B128                 = 168,
    KFN_K2_WSOA_B2_E0                       = 169,
    KFN_K2_WSOA_B2_E1                       = 170,
    KFN_K2_WSOA_B4_E0                       = 171,
    KFN_K2_WSOA_B4_E1                       = 172,
    KFN_K2_FIT_WSOA_B4_E0                   = 173,
    KFN_K2_FIT_WSOA_B4_E1                   = 174,
    KFN_K2_FIT_WSOA_B8_E0                   = 175,
    KFN_K2_FIT_WSOA_B8_E1                   = 176,
    KFN_K2_ASTAT8_V2_E0                     = 177,
    KFN_K2_ASTAT8_V2_E1                     = 178,
    KFN_K2_FIT_ASTAT16_V2_E0                = 179,
    KFN_K2_FIT_ASTAT16_V2_E1                = 180,
    KFN_K1_OPT_X4_B128                      = 181,
    KFN_K1_OPT_REV_X4_B128                  = 182,
    KFN_K3_LOCAL_X4_V0_B128                 = 183,
    KFN_K3_LOCAL_X4_V1_B128                 = 184,
    KFN_K4_TRANS_EFV_B128                   = 185,
    KFN_K4_TRANS_BAOAB_F0_B128              = 186,
    KFN_K4_TRANS_BAOAB_F1_B128              = 187,
    KFN_K1_X4_REV_B128                      = 188,
    KFN_K1_X4_REV_CHK_B128                  = 189,
    KFN_K1_X4_REV_RO_B128                   = 190,
    KFN_K1_X4_REV_RO_CHK_B128               = 191,
    KFN_K3_LOCAL_RO_X4_V0_B128              = 192,
    KFN_K3_LOCAL_RO_X4_V1_B128              = 193,
    KFN_K2_FIT_WSOA_B4_U1_DSLMS_E0          = 194,
    KFN_K2_FIT_WSOA_B4_U1_DSLMS_E1          = 195,
    KFN_K2_FIT_WSOA_B4_U2_DSLMS_E0          = 196,
    KFN_K2_FIT_WSOA_B4_U2_DSLMS_E1          = 197,
    KFN_K2_WSOA_B2_U4_E0                    = 198,
    KFN_K2_WSOA_B2_U4_E1                    = 199,
    KFN_K2_WSOA_B1_ILP2_E0                  = 200,
    KFN_K2_WSOA_B1_ILP2_E1                  = 201,
    KFN_K2_FIT_WSOA_B2_E0                   = 202,
    KFN_K2_FIT_WSOA_B2_E1                   = 203,
    KFN_K2_FIT_SMEMW_M32_K24_E0             = 204,
    KFN_K2_FIT_SMEMW_M32_K24_E1             = 205,
    KFN_K2_FIT_SMEMW_M16_K32_E0             = 206,
    KFN_K2_FIT_SMEMW_M16_K32_E1             = 207,
    // Round-5 (:v5-rc5, ABI 2617) 1-Thread-Per-Atom SIMT Readout + FIT_WSOA_B8/B4_64T (6 kernels -> 214 total)
    KFN_K2_RO_FWD_SIMT_B64                  = 208,
    KFN_K2_RO_BWD_SIMT_B64                  = 209,
    KFN_K2_FIT_WSOA_B8_DSLMS_E0             = 210,
    KFN_K2_FIT_WSOA_B8_DSLMS_E1             = 211,
    KFN_K2_FIT_WSOA_B4_64T_DSLMS_E0         = 212,
    KFN_K2_FIT_WSOA_B4_64T_DSLMS_E1         = 213,
    KFN_K2_RO8_B4_E0                        = 214,
    KFN_K2_RO8_B4_E1                        = 215,
    KFN_K2_RO8_B4_LMSD0_E0                  = 216,
    KFN_K2_RO8_B4_LMSD0_E1                  = 217,
    KFN_K2_C3W_B8_E0                        = 218,
    KFN_K2_C3W_B8_E1                        = 219,
    KFN_COUNT                               = 220
};

static const char* const kKernelNames[KFN_COUNT] = {
    "dpa4c_k1_edge_fwd_b128",
    "dpa4c_k1_edge_fwd_b256",
    "dpa4c_k1_edge_fwd_gen_b128",
    "dpa4c_k1_jet_b128",
    "dpa4c_k1_jet_b256",
    "dpa4c_k1_jet_fast_b128",
    "dpa4c_k1_jet_fast_b256",
    "dpa4c_k1_jet_fast_u8_b128",
    "dpa4c_k1_jet_fast_soa_b128",
    "dpa4c_k1_jet_4te_aos_b128",
    "dpa4c_k1_jet_4te_soa_b128",
    "dpa4c_k1_jet_ilp2_aos_b128",
    "dpa4c_k1_jet_ilp2_soa_b128",
    "dpa4c_k2_w1_e0",
    "dpa4c_k2_w1_e1",
    "dpa4c_k2_w2_e0",
    "dpa4c_k2_w2_e1",
    "dpa4c_k2_w4_e0",
    "dpa4c_k2_w4_e1",
    "dpa4c_k2_w8_e0",
    "dpa4c_k2_w8_e1",
    "dpa4c_k2_sn3_e0",
    "dpa4c_k2_sn3_e1",
    "dpa4c_k2_sn6_e0",
    "dpa4c_k2_sn6_e1",
    "dpa4c_k12_b128_e0",
    "dpa4c_k12_b128_e1",
    "dpa4c_k12_b256_e0",
    "dpa4c_k12_b256_e1",
    "dpa4c_k12_jet_b128_e0",
    "dpa4c_k12_jet_b128_e1",
    "dpa4c_k12_jet_b256_e0",
    "dpa4c_k12_jet_b256_e1",
    "dpa4c_k12_sn6_jet_b192_e0",
    "dpa4c_k12_sn6_jet_b192_e1",
    "dpa4c_k2_b2w4_e0",
    "dpa4c_k2_b2w4_e1",
    "dpa4c_k2_b4w4_e0",
    "dpa4c_k2_b4w4_e1",
    "dpa4c_k2_b4w4_full_e0",
    "dpa4c_k2_b4w4_full_e1",
    "dpa4c_k2_b4w2_e0",
    "dpa4c_k2_b4w2_e1",
    "dpa4c_k2_b4w2_full_e0",
    "dpa4c_k2_b4w2_full_e1",
    "dpa4c_k2_lms32_e0",
    "dpa4c_k2_lms32_e1",
    "dpa4c_k2_lms64_e0",
    "dpa4c_k2_lms64_e1",
    "dpa4c_k3_efv_v0_b128",
    "dpa4c_k3_efv_v1_b128",
    "dpa4c_k3_efv_v0_b256",
    "dpa4c_k3_efv_v1_b256",
    "dpa4c_k3_baoab_f0_b128",
    "dpa4c_k3_baoab_f1_b128",
    "dpa4c_k3_baoab_f0_b256",
    "dpa4c_k3_baoab_f1_b256",
    "dpa4c_k3_efv_gen_v0_b128",
    "dpa4c_k3_efv_gen_v1_b128",
    "dpa4c_k3_baoab_gen_f0_b128",
    "dpa4c_k3_baoab_gen_f1_b128",
    "dpa4c_k3_jet_efv_v0_b128",
    "dpa4c_k3_jet_efv_v1_b128",
    "dpa4c_k3_jet_efv_v0_b256",
    "dpa4c_k3_jet_efv_v1_b256",
    "dpa4c_k3_jet_baoab_f0_b128",
    "dpa4c_k3_jet_baoab_f1_b128",
    "dpa4c_k3_jet_baoab_f0_b256",
    "dpa4c_k3_jet_baoab_f1_b256",
    "dpa4c_k3_jet_fast_efv_v0_b128",
    "dpa4c_k3_jet_fast_efv_v0_b256",
    "dpa4c_k3_jet_fast_baoab_f0_b128",
    "dpa4c_k3_jet_fast_baoab_f1_b128",
    "dpa4c_k3_jet_fast_baoab_f0_b256",
    "dpa4c_k3_jet_fast_baoab_f1_b256",
    "dpa4c_k3_jet_1te_efv_v0_b64",
    "dpa4c_k3_jet_1te_efv_v1_b64",
    "dpa4c_k3_jet_1te_efv_v0_b96",
    "dpa4c_k3_jet_1te_efv_v1_b96",
    "dpa4c_k3_jet_1te_efv_v0_b128",
    "dpa4c_k3_jet_1te_efv_v1_b128",
    "dpa4c_k3_jet_1te_baoab_f0_b64",
    "dpa4c_k3_jet_1te_baoab_f1_b64",
    "dpa4c_k3_jet_1te_baoab_f0_b96",
    "dpa4c_k3_jet_1te_baoab_f1_b96",
    "dpa4c_k3_jet_1te_baoab_f0_b128",
    "dpa4c_k3_jet_1te_baoab_f1_b128",
    "dpa4c_k3_jet_1te_efv_v0_b64_aos",
    "dpa4c_k3_jet_1te_efv_v1_b64_aos",
    "dpa4c_k3_jet_1te_efv_v0_b96_aos",
    "dpa4c_k3_jet_1te_efv_v1_b96_aos",
    "dpa4c_k3_jet_1te_efv_v0_b128_aos",
    "dpa4c_k3_jet_1te_efv_v1_b128_aos",
    "dpa4c_k3_jet_1te_baoab_f0_b64_aos",
    "dpa4c_k3_jet_1te_baoab_f1_b64_aos",
    "dpa4c_k3_jet_1te_baoab_f0_b96_aos",
    "dpa4c_k3_jet_1te_baoab_f1_b96_aos",
    "dpa4c_k3_jet_1te_baoab_f0_b128_aos",
    "dpa4c_k3_jet_1te_baoab_f1_b128_aos",
    "dpa4c_k4_reduce_ev",
    "dpa4c_k1_spline_1te_b64",
    "dpa4c_k1_spline_1te_b96",
    "dpa4c_k1_spline_1te_b128",
    "dpa4c_k12_spline_sn6_b192_e0",
    "dpa4c_k12_spline_sn6_b192_e1",
    "dpa4c_k12_spline_w2_b64_e0",
    "dpa4c_k12_spline_w2_b64_e1",
    "dpa4c_k3_spline_1te_efv_v0_b64",
    "dpa4c_k3_spline_1te_efv_v1_b64",
    "dpa4c_k3_spline_1te_efv_v0_b96",
    "dpa4c_k3_spline_1te_efv_v1_b96",
    "dpa4c_k3_spline_1te_efv_v0_b128",
    "dpa4c_k3_spline_1te_efv_v1_b128",
    "dpa4c_k3_spline_1te_baoab_f0_b64",
    "dpa4c_k3_spline_1te_baoab_f1_b64",
    "dpa4c_k3_spline_1te_baoab_f0_b96",
    "dpa4c_k3_spline_1te_baoab_f1_b96",
    "dpa4c_k3_spline_1te_baoab_f0_b128",
    "dpa4c_k3_spline_1te_baoab_f1_b128",
    "dpa4c_k3_spline_1te_baoab_f0_b128_x4",
    "dpa4c_k1_spline_1te_b128_x4",
    "dpa4c_k2_a32w6_e0",
    "dpa4c_k2_a32w6_e1",
    "dpa4c_k2_a16w6_e0",
    "dpa4c_k2_a16w6_e1",
    "dpa4c_k3_nogredj_spline_b128_x4",
    "dpa4c_k3_nogredj_spline_b64_x2",
    "dpa4c_k3_nogredj_spline_efv_v1_b128_x4",
    "dpa4c_k4_baoab_unpack_f0_b128",
    "dpa4c_k4_baoab_unpack_f1_b128",
    "dpa4c_k4_efv_unpack_b128",
    "dpa4c_k3_spline_1te_baoab_f0_b128_x4_v2",
    "dpa4c_k2_t4x4_m8_e0",
    "dpa4c_k2_t4x4_m8_e1",
    "dpa4c_k2_t4x4_m16_e0",
    "dpa4c_k2_t4x4_m16_e1",
    "dpa4c_k2_t4x4_m32_e0",
    "dpa4c_k2_t4x4_m32_e1",
    "dpa4c_k2_astat_m8_e0",
    "dpa4c_k2_astat_m8_e1",
    "dpa4c_k2_astat_m16_e0",
    "dpa4c_k2_astat_m16_e1",
    "dpa4c_k2m_readout_fwd_b128",
    "dpa4c_k2m_ep0_b128",
    "dpa4c_k2m_ep1_b128",
    "dpa4c_k2m_ep2_e0_b128",
    "dpa4c_k2m_ep2_e1_b128",
    "dpa4c_k2m_ep3_b128",
    "dpa4c_k2m_ep4_b128",
    "dpa4c_k2m_readout_bwd_b128",
    "dpa4c_k1_half_spline_b128_x4_a16",
    "dpa4c_k1_half_spline_b128_x4_a16_edr",
    "dpa4c_k1_half_spline_b128_x4_a32",
    "dpa4c_k1_half_spline_b128_x4_a32_edr",
    "dpa4c_k3_half_spline_b128_x4",
    "dpa4c_k3_half_spline_b64_x2",
    "dpa4c_k3_half_spline_edr_b128_x4",
    "dpa4c_k3_half_spline_edr_b64_x2",
    "dpa4c_k3_half_spline_efv_v1_b128_x4",
    "dpa4c_k3_opt_x4_efv_v0_b128",
    "dpa4c_k3_opt_x4_efv_v1_b128",
    "dpa4c_k3_opt_x4_baoab_f0_b128",
    "dpa4c_k3_opt_x4_baoab_f1_b128",
    "dpa4c_k3_opt_x2w2_efv_v0_b128",
    "dpa4c_k3_opt_x2w2_efv_v1_b128",
    "dpa4c_k3_opt_x2w2_baoab_f0_b128",
    "dpa4c_k3_opt_x2w2_baoab_f1_b128",
    "dpa4c_k2_ro_fwd_desc_b128",
    "dpa4c_k2_ro_bwd_desc_b128",
    "dpa4c_k2_wsoa_b2_e0",
    "dpa4c_k2_wsoa_b2_e1",
    "dpa4c_k2_wsoa_b4_e0",
    "dpa4c_k2_wsoa_b4_e1",
    "dpa4c_k2_fit_wsoa_b4_e0",
    "dpa4c_k2_fit_wsoa_b4_e1",
    "dpa4c_k2_fit_wsoa_b8_e0",
    "dpa4c_k2_fit_wsoa_b8_e1",
    "dpa4c_k2_astat8_v2_e0",
    "dpa4c_k2_astat8_v2_e1",
    "dpa4c_k2_fit_astat16_v2_e0",
    "dpa4c_k2_fit_astat16_v2_e1",
    "dpa4c_k1_opt_x4_b128",
    "dpa4c_k1_opt_rev_x4_b128",
    "dpa4c_k3_local_x4_v0_b128",
    "dpa4c_k3_local_x4_v1_b128",
    "dpa4c_k4_trans_efv_b128",
    "dpa4c_k4_trans_baoab_f0_b128",
    "dpa4c_k4_trans_baoab_f1_b128",
    "dpa4c_k1_x4_rev_b128",
    "dpa4c_k1_x4_rev_chk_b128",
    "dpa4c_k1_x4_rev_ro_b128",
    "dpa4c_k1_x4_rev_ro_chk_b128",
    "dpa4c_k3_local_ro_x4_v0_b128",
    "dpa4c_k3_local_ro_x4_v1_b128",
    "dpa4c_k2_fit_wsoa_b4_u1_dslms_e0",
    "dpa4c_k2_fit_wsoa_b4_u1_dslms_e1",
    "dpa4c_k2_fit_wsoa_b4_u2_dslms_e0",
    "dpa4c_k2_fit_wsoa_b4_u2_dslms_e1",
    "dpa4c_k2_wsoa_b2_u4_e0",
    "dpa4c_k2_wsoa_b2_u4_e1",
    "dpa4c_k2_wsoa_b1_ilp2_e0",
    "dpa4c_k2_wsoa_b1_ilp2_e1",
    "dpa4c_k2_fit_wsoa_b2_e0",
    "dpa4c_k2_fit_wsoa_b2_e1",
    "dpa4c_k2_fit_smemw_m32_k24_e0",
    "dpa4c_k2_fit_smemw_m32_k24_e1",
    "dpa4c_k2_fit_smemw_m16_k32_e0",
    "dpa4c_k2_fit_smemw_m16_k32_e1",
    "dpa4c_k2_ro_fwd_simt_b64",
    "dpa4c_k2_ro_bwd_simt_b64",
    "dpa4c_k2_fit_wsoa_b8_dslms_e0",
    "dpa4c_k2_fit_wsoa_b8_dslms_e1",
    "dpa4c_k2_fit_wsoa_b4_64t_dslms_e0",
    "dpa4c_k2_fit_wsoa_b4_64t_dslms_e1",
    "dpa4c_k2_ro8_b4_e0",
    "dpa4c_k2_ro8_b4_e1",
    "dpa4c_k2_ro8_b4_lmsd0_e0",
    "dpa4c_k2_ro8_b4_lmsd0_e1",
    "dpa4c_k2_c3w_b8_e0",
    "dpa4c_k2_c3w_b8_e1"
};

#define DPA4C_MUSA_ABI_VERSION 2710

enum {
    V7_SN6 = 96, V7_KPART_U2 = 98, V7_KPART_REGD = 100, V7_RO8 = 102, V7_RO8_PD0 = 104,
    V7_S1_128 = 106, V7_K12_WAVE32 = 108, V7_K12_REGD = 110, V7_S1_OPT = 112,
    V7_K12_NS12 = 114, V7_K12_A08_REGD = 116, V7_S1_STEP1 = 118,
    V7_K12_OWNER_NS6_B2 = 120, V7_K12_OWNER4_B4 = 122
};

enum {
    V7_A08, V7_LOWREG, V7_REG8, V7_SN6_E0, V7_SN6_E1,
    V10_K12_SN6_P2_FWD3_E0,
    V7_E2A_V0, V7_E2A_V1, V7_E2C_V0, V7_E2C_V1,
    V7_S16_E2C_V0, V7_S16_E2C_V1, V7_S16_E2C_BAOAB_F0, V7_S16_E2C_BAOAB_F1,
    V7_S16_P1_V0, V7_S8_P1_V1,
    V7_REGD_E0, V7_REGD_E1, V7_U2_E0, V7_U2_E1,
    V7_ID_E0, V7_ID_E1, V7_PD0_E0, V7_PD0_E1, V7_S1_128_E0, V7_S1_128_E1,
    V7_S1_REPL_E0, V7_S1_LIVE_E1,
    V7_K12_WAVE32_E0, V7_K12_WAVE32_E1, V7_K12_REGD_E0, V7_K12_REGD_E1,
    V7_K12_NS12_E0, V7_K12_NS12_E1, V7_K12_A08_REGD_E0, V7_K12_A08_REGD_E1,
    V7_E2C_BAOAB_F0, V7_E2C_BAOAB_F1, V7_SYM_1TE_V0, V7_SYM_1TE_V1,
    V7_SYM_1TE_BAOAB_F0, V7_SYM_1TE_BAOAB_F1,
    V7_A08_GEOM16, V7_LOWREG_GEOM16, V7_S16_P1_GEOM16_V0,
    V7_S1_STEP1_E0, V7_S1_STEP1_E1,
    V7_K12_OWNER_NS6_B2_E0, V7_K12_OWNER_NS6_B2_E1,
    V7_K12_OWNER4_B4_E0, V7_K12_OWNER4_B4_E1,
    V10_PHILOX_TILE32_GEN,
    V10_K3_S16_E2C_TAPE_BAOAB_F0,
    V10_K3_SYM_1TE_TAPE_BAOAB_F0,
    V10_K3_E2C_TAPE_BAOAB_F0,
    V10_BAOAB_S21_TAPE,
    V10_K12_OWNER_NS6_B2_S32_E0,
    V10_K12_OWNER_NS6_B2_S32_E1,
    V10_K1_A08_NOGEOM,
    V10_NB_ASSIGN_OWNER_SLOTS,
    V10_NB_ASSIGN_OWNER_SLOTS_PACK,
    V10_K1_A08_HALFGEOM,
    V10_K1_GEN_HALFGEOM,
    V10_K1_A08_HALFGEOM_PACK,
    V10_K1_GEN_HALFGEOM_PACK,
    V10_K3_HALF_S16_SA,
    V10_K3_HALF_S8_SA,
    V10_BAOAB_GATHER_SA_W4_TAPE,
    V10_K12_SN6_RO3W_E0,
    V10_K12_SN6_RO3W_E1,
    V10_K12_SN6_RO3W_FWD3_E0,
    V10_K12_NS12_RO3W_E0,
    V10_K12_NS12_RO3W_E1,
    V10_K12_OWNER_NS6_S32_RO3W_E0,
    V10_K12_OWNER_NS6_S32_RO3W_E1,
    V10_K12_OWNER4_WAVE32_RO_E0,
    V10_K12_OWNER4_WAVE32_RO_E1,
    V10_K3_S16_PAR2_TAPE_BAOAB_F0,
    V10_K3_S16_PAR2_C128_TAPE_BAOAB_F0,
    V10_K3_ORDER16_W32_C160_TAPE_BAOAB_F0,
    V10_K3_ORDER16_W32_C128_TAPE_BAOAB_F0,
    V10_K2_RO8_B4_KPART2_128T_E0,
    V10_K2_RO8_B4_KPART2_128T_E1,
    V10_G06L_K12_P2_E0,
    V10_K12_O4_WARP9_A08M_E0,
    V10_K12_O4_WARP9_A01M_E0,
    V10_K12_O4_WARP9_TYPED_A01M_E0,
    V11_K2_B8_RFIRST_SCOPE_E0,
    V11_K2_B8_RFIRST_SCOPE_E1,
    V11_K12_O4_WARP9_EDGE16_A01M_E0,
    V11_K12_O4_WARP9_EDGE16_TYPED_A01M_E0,
    V11_K12_O4_WARP9_EDGE16_A08M_E0,
    V11_G06L_K12_P2_EDGE16_E0,
    V11_K3_ORDER16_EDGE16_C128_TAPE_BAOAB_F0,
    V11_K3_ORDER16_EDGE16_C128_TAPE_BAOAB_F1,
    V11_K3_ORDER16_EDGE16_C160_TAPE_BAOAB_F0,
    V11_K3_ORDER16_EDGE16_C160_TAPE_BAOAB_F1,
    V11_G06L_K3_S16_EDGE16_TAPE_BAOAB_F0,
    V11_G06L_K3_S16_EDGE16_TAPE_BAOAB_F1,
    V11_K12_SN6_RO3W_FWD3_EDGE16_E0,
    V11_K12_SN6_P2_FWD3_EDGE16_E0,
    V11_K12_NS12_RO3W_EDGE16_E0,
    V11_K12_OWNER_NS6_S32_RO3W_EDGE16_E0,
    V11_K3_SYM_1TE_EDGE16_TAPE_BAOAB_F0,
    V11_K3_SYM_1TE_EDGE16_TAPE_BAOAB_F1,
    V11_K3_E2C_EDGE16_TAPE_BAOAB_F0,
    V11_K3_E2C_EDGE16_TAPE_BAOAB_F1,
    V11_K12_A01S_NS12_WSK_E0,
    V11_K12_O4_WSK4_EDGE16_C128_A08M_E0,
    V11_K12_O4_WARP9_EDGE16_C192_A08M_E0,
    V11_K12_O4_WARP9_EDGE16_C128_TYPED_T2_E0,
    V11_K12_O4_WARP9_EDGE16_C192_TYPED_T2_E0,
    V11_K12_O4_WARP9_EDGE16_C192_A01M_E0,
    V11_K12_O4_WARP9_EDGE16_C192_TYPED_A01M_E0,
    V11_K3_ORDER16_EDGE16_C192_T2_TAPE_BAOAB_F0,
    V11_K3_ORDER16_EDGE16_C192_T2_TAPE_BAOAB_F1,
    V11_K3_ORDER16_EDGE16_C192_T3_TAPE_BAOAB_F0,
    V11_K3_ORDER16_EDGE16_C192_T3_TAPE_BAOAB_F1,
    V11_MD_NBLIST_TRICLINIC_MASK,
    V11_NB_ASSIGN_OWNER_SLOTS_M192,
    V11_NB_ASSIGN_OWNER_SLOTS_M192_PACK,
    V11_K1_COMPACT_M192_PACK,
    V11_K1_WIDE_M192_PACK,
    V11_K1_GENERAL_M192_PACK,
    V11_K1_GENERAL_M192,
    V11_K3_HALF_S8_M192,
    V11_K3_HALF_S16_M192,
    V11_BAOAB_GATHER_SA_W4_M192_TAPE,
    V12_K2_S1_ROBWDV2_64T_E0,
    V12_G06L_K12_P2_EDGE16_ROBWDV2_E0,
    V12_K12_O4_WSK4_EDGE16_C128_A08M_RO2_E0,
    V12_K12_O4_WSK4_EDGE16_C128_TYPED_T2_RO2_E0,
    V12_K12_O4_WSK4_EDGE16_C160_A01M_RO2_E0,
    V12_K12_O4_WSK4_EDGE16_C160_TYPED_A01M_RO2_E0,
    V12_K12_O4_WSK4_EDGE16_C192_A01M_RO2_E0,
    V12_K12_O4_WSK4_EDGE16_C192_TYPED_A01M_RO2_E0,
    V12_K12_OWNER_NS6_S32_ROBWDV2_EDGE16_E0,
    V12_K2_S1_3K_RO_FWD_SAVE,
    V12_K2_S1_3K_FIT_Q6_64T,
    V12_K2_S1_3K_RO_BWD_LOAD,
    V12_K2_S1_3K_FIT_Q6_128T,
    V12_K1_HALF_COMPACT_E16_SLINE_T2,
    V12_K1_HALF_COMPACT_E16_SLINE_T3,
    V12_K3_HALF_E16_S8,
    V12_K3_HALF_E16_S16_F3,
    V12_K3_HALF_E16_CTAPACK_S16_F3,
    V12_K3_HALF_E16_CTAPACK_S8_F3,
    V12_BAOAB_GATHER_SA_W8_SHFL64_TAPE,
    V12_G06L_K3_S16_0BAR_TAPE_BAOAB_F0,
    V12_K3_HALF_E16_PURE95_HF2_S16,
    V12_K3_HALF_E16_PURE95_S8,
    V12_K3_HALF_E16_WSCAN_CHUNK_S16,
    V12_K3_HALF_E16_WSCAN_CHUNK_S8,
    V12_UBER768_P8_B3_K1P4_FWD3_PACK_E0,
    V12_K3_SYM_1TE_64T_1BAR_F0,
    V12_K12_SN6_768T_P8_B3_K1P2_FWD3_E0,
    V12_K12_SN6_768T_P8_B3_WPRE_FWD3_E0,
    V12_K12_A01S_NS12_PAIR10_E0,
    V12_K3_SYM_1TE_LMS_64T_POST_F0,
    V18_G06L_K1_P1RSQ_CUB,
    V18_G06L_S1_48W_RT,
    V18_G06L_K3_S16_PKT_F0,
    V18_G06L_K3_S16_PKT_F1,
    V18_G06L_K3_S16_PKT_EFV_V0,
    V18_G06L_K3_S16_PKT_EFV_V1,
    V18_G06M_K12_SQ54_1B_E0,
    V18_G06M_K12_SQ54_1B_E1,
    V18_G06M_K3_O16_CUB_F0,
    V18_G06M_K3_O16_CUB_F1,
    V18_G06M_K3_O16_CUB_EFV_V0,
    V18_G06M_K3_O16_CUB_EFV_V1,
    V18_ASSIGN160_B1,
    V18_ASSIGN160_B2,
    V18_K1_CUB_RSQ_T2,
    V18_K1_PKT_RSQ_T3,
    V18_K1_PKT_RSQ_T3_C192,
    V18_S1_48W_NORED_E0,
    V18_S1_48W_NORED_E1,
    V18_K3_PURE95_PKT_RSQ_E0,
    V18_K3_PURE95_PKT_RSQ_E1,
    V18_K3_PURE95_CUB_RSQ_E0,
    V18_K3_PURE95_CUB_RSQ_E1,
    V18_K4_BAOAB_MAIL4V4,
    V18_K4_EFV_MAIL4V4,
    V19_STIER_A1S_SQ48_CUB_E0,
    V19_STIER_A1S_SQ48_CUB_E1,
    V19_STIER_K3_1TE_2A128T_CUB,
    V19_STIER_K3_C4_W8_256T_CUB,
    V19_STIER_G6S_UB_FAST8TE,
    V19_ASSIGN160_ALL,
    V19_K1_CE42_P1RSQ_T3,
    V19_K1_CE42_P1RSQ_T2,
    V19_K3_ARC8_CE42_R80_E0,
    V19_K3_ARC8_CE42_R80_E1,
    V19_M_K1_CE42_TYPED_T3,
    V19_M_K1_CE42_TYPED_T2,
    V19_M_K1_CE42_UNTYPED_T3,
    V19_M_K1_CE42_UNTYPED_T2,
    V19_M_S1_48W_2B_RT,
    V19_M_K3_4A32L_CE42_BAOAB_F0,
    V19_M_K3_4A32L_CE42_BAOAB_F1,
    V19_M_K3_4A32L_CE42_EFV_V0,
    V19_M_K3_4A32L_CE42_EFV_V1,
    V7_COUNT
};
_Static_assert(V7_COUNT == 203, "v7 companion kernel count");
static const char* const kV7Names[V7_COUNT] = {
    "v7_k1_compact_a08_p1",
    "v7_k1_lowreg_x4_p1",
    "v7_k1_compact_reg8_p1",
    "v7_k12_sn6_p2_fp64_e0", "v7_k12_sn6_p2_fp64_e1",
    "v10_k12_sn6_p2_fwd3_e0",
    "v7_k3_e2a_dual_acc_efv_v0", "v7_k3_e2a_dual_acc_efv_v1",
    "v7_k3_e2c_warp_direct_efv_v0", "v7_k3_e2c_warp_direct_efv_v1",
    "v7_k3_s16_e2c_efv_v0", "v7_k3_s16_e2c_efv_v1",
    "v7_k3_s16_e2c_baoab_f0", "v7_k3_s16_e2c_baoab_f1",
    "v7_k3_s16_p1_v0", "v7_k3_s8_128t_p1_v1",
    "v7_k2_ro8_b4_kpart4_regd_p1_e0", "v7_k2_ro8_b4_kpart4_regd_p1_e1",
    "v7_k2_ro8_b4_kpart4_u2_p1_e0", "v7_k2_ro8_b4_kpart4_u2_p1_e1",
    "v7_k2_ro8_u2_p1_id_e0", "v7_k2_ro8_u2_p1_id_e1",
    "v7_k2_ro8_u2_pd0_p1_id_e0", "v7_k2_ro8_u2_pd0_p1_id_e1",
    "v7_k2_s1_128_e0", "v7_k2_s1_128_e1",
    "v7_k2_s1_repl_e0", "v7_k2_s1_live_e1",
    "v7_k12_wave32_b4_e0", "v7_k12_wave32_b4_e1",
    "v7_k12_regd_b4_e0", "v7_k12_regd_b4_e1",
    "v7_k12_ns12_b4_e0", "v7_k12_ns12_b4_e1",
    "v7_k12_a08_regd_b4_e0", "v7_k12_a08_regd_b4_e1",
    "v7_k3_e2c_baoab_f0", "v7_k3_e2c_baoab_f1",
    "v7_k3_sym_1te_efv_v0", "v7_k3_sym_1te_efv_v1",
    "v7_k3_sym_1te_baoab_f0", "v7_k3_sym_1te_baoab_f1",
    "v7_k1_a08_geom16", "v7_k1_lowreg_geom16", "v7_k3_s16_p1_geom16_v0",
    "v7_k2_s1_step1_direct_e0", "v7_k2_s1_step1_direct_e1",
    "v7_k12_owner_ns6_b2_e0", "v7_k12_owner_ns6_b2_e1",
    "v7_k12_owner4_b4_e0", "v7_k12_owner4_b4_e1",
    "v10_philox_tile32_gen",
    "v10_k3_s16_e2c_tape_baoab_f0",
    "v10_k3_sym_1te_tape_baoab_f0",
    "v10_k3_e2c_tape_baoab_f0",
    "v10_baoab_s21_tape",
    "v10_k12_owner_ns6_b2_s32_e0",
    "v10_k12_owner_ns6_b2_s32_e1",
    "v10_k1_a08_nogeom",
    "v10_nb_assign_owner_slots",
    "v10_nb_assign_owner_slots_pack",
    "v10_k1_a08_halfgeom",
    "v10_k1_gen_halfgeom",
    "v10_k1_a08_halfgeom_pack",
    "v10_k1_gen_halfgeom_pack",
    "v10_k3_half_s16_sa",
    "v10_k3_half_s8_sa",
    "v10_baoab_gather_sa_w4_tape",
    "v10_k12_sn6_ro3w_e0",
    "v10_k12_sn6_ro3w_e1",
    "v10_k12_sn6_ro3w_fwd3_e0",
    "v10_k12_ns12_ro3w_e0",
    "v10_k12_ns12_ro3w_e1",
    "v10_k12_owner_ns6_s32_ro3w_e0",
    "v10_k12_owner_ns6_s32_ro3w_e1",
    "v10_k12_owner4_wave32_ro_e0",
    "v10_k12_owner4_wave32_ro_e1",
    "v10_k3_s16_par2_tape_baoab_f0",
    "v10_k3_s16_par2_c128_tape_baoab_f0",
    "v10_k3_order16_w32_c160_tape_baoab_f0",
    "v10_k3_order16_w32_c128_tape_baoab_f0",
    "v10_k2_ro8_b4_kpart2_128t_e0",
    "v10_k2_ro8_b4_kpart2_128t_e1",
    "v10_g06l_k12_p2_e0",
    "v10_k12_o4_warp9_a08m_e0",
    "v10_k12_o4_warp9_a01m_e0",
    "v10_k12_o4_warp9_typed_a01m_e0",
    "v11_k2_b8_rfirst_scope_e0",
    "v11_k2_b8_rfirst_scope_e1",
    "v11_k12_o4_warp9_edge16_a01m_e0",
    "v11_k12_o4_warp9_edge16_typed_a01m_e0",
    "v11_k12_o4_warp9_edge16_a08m_e0",
    "v11_g06l_k12_p2_edge16_e0",
    "v11_k3_order16_edge16_c128_tape_baoab_f0",
    "v11_k3_order16_edge16_c128_tape_baoab_f1",
    "v11_k3_order16_edge16_c160_tape_baoab_f0",
    "v11_k3_order16_edge16_c160_tape_baoab_f1",
    "v11_g06l_k3_s16_edge16_tape_baoab_f0",
    "v11_g06l_k3_s16_edge16_tape_baoab_f1",
    "v11_k12_sn6_ro3w_fwd3_edge16_e0",
    "v11_k12_sn6_p2_fwd3_edge16_e0",
    "v11_k12_ns12_ro3w_edge16_e0",
    "v11_k12_owner_ns6_s32_ro3w_edge16_e0",
    "v11_k3_sym_1te_edge16_tape_baoab_f0",
    "v11_k3_sym_1te_edge16_tape_baoab_f1",
    "v11_k3_e2c_edge16_tape_baoab_f0",
    "v11_k3_e2c_edge16_tape_baoab_f1",
    "v11_k12_a01s_ns12_wsk_e0",
    "v11_k12_o4_wsk4_edge16_c128_a08m_e0",
    "v11_k12_o4_warp9_edge16_c192_a08m_e0",
    "v11_k12_o4_warp9_edge16_c128_typed_t2_e0",
    "v11_k12_o4_warp9_edge16_c192_typed_t2_e0",
    "v11_k12_o4_warp9_edge16_c192_a01m_e0",
    "v11_k12_o4_warp9_edge16_c192_typed_a01m_e0",
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f0",
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f1",
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f0",
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f1",
    "v11_md_nblist_triclinic_mask",
    "v11_nb_assign_owner_slots_m192",
    "v11_nb_assign_owner_slots_m192_pack",
    "v11_k1_compact_m192_pack",
    "v11_k1_wide_m192_pack",
    "v11_k1_general_m192_pack",
    "v11_k1_general_m192",
    "v11_k3_half_s8_m192",
    "v11_k3_half_s16_m192",
    "v11_baoab_gather_sa_w4_m192_tape",
    "v12_k2_s1_robwdv2_64t_e0",
    "v12_g06l_k12_p2_edge16_robwdv2_e0",
    "v12_k12_o4_wsk4_edge16_c128_a08m_ro2_e0",
    "v12_k12_o4_wsk4_edge16_c128_typed_t2_ro2_e0",
    "v12_k12_o4_wsk4_edge16_c160_a01m_ro2_e0",
    "v12_k12_o4_wsk4_edge16_c160_typed_a01m_ro2_e0",
    "v12_k12_o4_wsk4_edge16_c192_a01m_ro2_e0",
    "v12_k12_o4_wsk4_edge16_c192_typed_a01m_ro2_e0",
    "v12_k12_owner_ns6_s32_robwdv2_edge16_e0",
    "v12_k2_s1_3k_ro_fwd_save",
    "v12_k2_s1_3k_fit_q6_64t",
    "v12_k2_s1_3k_ro_bwd_load",
    "v12_k2_s1_3k_fit_q6_128t",
    "v12_k1_half_compact_e16_sline_t2",
    "v12_k1_half_compact_e16_sline_t3",
    "v12_k3_half_e16_s8",
    "v12_k3_half_e16_s16_f3",
    "v12_k3_half_e16_ctapack_s16_f3",
    "v12_k3_half_e16_ctapack_s8_f3",
    "v12_baoab_gather_sa_w8_shfl64_tape",
    "v12_g06l_k3_s16_0bar_tape_baoab_f0",
    "v12_k3_half_e16_pure95_hf2_s16",
    "v12_k3_half_e16_pure95_s8",
    "v12_k3_half_e16_wscan_chunk_s16",
    "v12_k3_half_e16_wscan_chunk_s8",
    "v12_uber768_p8_b3_k1p4_fwd3_pack_e0",
    "v12_k3_sym_1te_64t_1bar_f0",
    "v12_k12_sn6_768t_p8_b3_k1p2_fwd3_e0",
    "v12_k12_sn6_768t_p8_b3_wpre_fwd3_e0",
    "v12_k12_a01s_ns12_pair10_e0",
    "v12_k3_sym_1te_lms_64t_post_f0",
    "v18_g06l_k1_p1rsq_cub",
    "v18_g06l_s1_48w_rt",
    "v18_g06l_k3_s16_pkt_f0",
    "v18_g06l_k3_s16_pkt_f1",
    "v18_g06l_k3_s16_pkt_efv_v0",
    "v18_g06l_k3_s16_pkt_efv_v1",
    "v18_g06m_k12_sq54_1b_e0",
    "v18_g06m_k12_sq54_1b_e1",
    "v18_g06m_k3_o16_cub_f0",
    "v18_g06m_k3_o16_cub_f1",
    "v18_g06m_k3_o16_cub_efv_v0",
    "v18_g06m_k3_o16_cub_efv_v1",
    "v18_assign160_b1",
    "v18_assign160_b2",
    "v18_k1_cub_rsq_t2",
    "v18_k1_pkt_rsq_t3",
    "v18_k1_pkt_rsq_t3_c192",
    "v18_s1_48w_nored_e0",
    "v18_s1_48w_nored_e1",
    "v18_k3_pure95_pkt_rsq_e0",
    "v18_k3_pure95_pkt_rsq_e1",
    "v18_k3_pure95_cub_rsq_e0",
    "v18_k3_pure95_cub_rsq_e1",
    "v18_k4_baoab_mail4v4",
    "v18_k4_efv_mail4v4",
    "v19_stier_a1s_sq48_cub_e0",
    "v19_stier_a1s_sq48_cub_e1",
    "v19_stier_k3_1te_2a128t_cub",
    "v19_stier_k3_c4_w8_256t_cub",
    "v19_stier_g6s_ub_fast8te",
    "v19_assign160_all",
    "v19_k1_ce42_p1rsq_t3",
    "v19_k1_ce42_p1rsq_t2",
    "v19_k3_arc8_ce42_r80_e0",
    "v19_k3_arc8_ce42_r80_e1",
    "v19_m_k1_ce42_typed_t3",
    "v19_m_k1_ce42_typed_t2",
    "v19_m_k1_ce42_untyped_t3",
    "v19_m_k1_ce42_untyped_t2",
    "v19_m_s1_48w_2b_rt",
    "v19_m_k3_4a32l_ce42_baoab_f0",
    "v19_m_k3_4a32l_ce42_baoab_f1",
    "v19_m_k3_4a32l_ce42_efv_v0",
    "v19_m_k3_4a32l_ce42_efv_v1",
};

// Host storage owned by CandMusaContext. The graph captures the device addresses by value.
typedef struct {
    void *scale, *shift, *pairs, *act_nbr, *act_cnt, *err;
    void *a1, *a2, *wp2, *b0_type, *fb1, *fb2, *fw3, *out_bias, *red, *g_red, *atom_e;
    void *fw0_pk4, *fw1_pk4, *fw2_pk4, *fw2_t_pk4, *fw1_t_pk4, *fw0_t64_pk4;
    void *spline_tab, *vir_soa;
    float *geom16;
    const float *fw0_own4_pk4, *fw1_own4_pk4, *fw2_own4_pk4;
    const float *fw2_t_own4_pk4, *fw1_t_own4_pk4, *fw0_t64_own4_pk4;
    float *work_buf;
    const float *fw0_ns12_wsk, *fw1_ns12_wsk, *fw2_ns12_wsk;
    const float *fw2_t_ns12_wsk, *fw1_t_ns12_wsk, *fw0_t64_ns12_wsk;
    const float *fw0_o4_wsk4, *fw1_o4_wsk4, *fw2_o4_wsk4;
    const float *fw2_t_o4_wsk4, *fw1_t_o4_wsk4, *fw0_t64_o4_wsk4;
    const float *fw0_pairk, *fw1_pairk, *fw2_pairk;
    const float *fw2_t_pairk, *fw1_t_pairk, *fw0_t64_pairk;
    const void *pkt9k_tab, *sq_tme_desc, *sq_bias, *sq_scales;
    int *v18_nbr_slot, *v18_in_cnt;
    double *v18_local;
    float *v18_mail;
    double *v18_partial_ev;
    int *v18_packet, *v18_status;
    int *v18_bound_nbr_slot, *v18_bound_in_cnt;
    const void *v18_bound_nbr;
    int *v18_md_packet;
    const void *cub_e42k_s16;
    uint64_t v18_flags;
} Dpa4cV7Ptrs;
_Static_assert(sizeof(Dpa4cV7Ptrs) == 68 * 8, "P1 host pointer ABI");

#define MAX_CTX_SLOTS 16
#define MAX_PATH_LEN  1024
#define MAX_ERR_LEN   512

typedef struct {
    MUcontext ctx;
    MUmodule mod;
    MUfunction fns[KFN_COUNT];
    MUmodule v7_mod;
    MUfunction v7[V7_COUNT];
    int lms32_ok[2];
    int lms64_ok[2];
} CtxSlot;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pfn_muCtxGetCurrent g_muCtxGetCurrent = NULL;
static pfn_muModuleLoadData g_muModuleLoadData = NULL;
static pfn_muModuleLoad g_muModuleLoad = NULL;
static pfn_muModuleUnload g_muModuleUnload = NULL;
static pfn_muModuleGetFunction g_muModuleGetFunction = NULL;
static pfn_muFuncSetAttribute g_muFuncSetAttribute = NULL;
static pfn_muLaunchKernel g_muLaunchKernel = NULL;
static pfn_muTensorDescriptorEncode g_muTensorDescriptorEncode = NULL;

static unsigned char* g_mubin_bytes = NULL;
static char g_mubin_path[MAX_PATH_LEN] = {0};
static unsigned char* g_v7_bytes = NULL;
static char g_v7_path[MAX_PATH_LEN] = {0};

static CtxSlot g_slots[MAX_CTX_SLOTS];
static int g_num_slots = 0;

static _Thread_local char g_last_err[MAX_ERR_LEN] = {0};

static void set_err(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
    g_last_err[sizeof(g_last_err) - 1] = '\0';
}

static int bind_driver_from_handle(void* handle) {
    pfn_muCtxGetCurrent fn_ctx = NULL;
    pfn_muModuleLoadData fn_load_data = NULL;
    pfn_muModuleLoad fn_load = NULL;
    pfn_muModuleUnload fn_unload = NULL;
    pfn_muModuleGetFunction fn_get_fn = NULL;
    pfn_muFuncSetAttribute fn_set_attr = NULL;
    pfn_muLaunchKernel fn_launch = NULL;

    void* sym_ctx = dlsym(handle, "muCtxGetCurrent");
    void* sym_load_data = dlsym(handle, "muModuleLoadData");
    void* sym_load = dlsym(handle, "muModuleLoad");
    void* sym_unload = dlsym(handle, "muModuleUnload");
    void* sym_get_fn = dlsym(handle, "muModuleGetFunction");
    void* sym_set_attr = dlsym(handle, "muFuncSetAttribute");
    void* sym_launch = dlsym(handle, "muLaunchKernel");
    void* sym_tme = dlsym(handle, "muTensorDescriptorEncode");

    memcpy(&fn_ctx, &sym_ctx, sizeof(fn_ctx));
    memcpy(&fn_load_data, &sym_load_data, sizeof(fn_load_data));
    memcpy(&fn_load, &sym_load, sizeof(fn_load));
    memcpy(&fn_unload, &sym_unload, sizeof(fn_unload));
    memcpy(&fn_get_fn, &sym_get_fn, sizeof(fn_get_fn));
    memcpy(&fn_set_attr, &sym_set_attr, sizeof(fn_set_attr));
    memcpy(&fn_launch, &sym_launch, sizeof(fn_launch));

    if (!fn_ctx || (!fn_load_data && !fn_load) || !fn_get_fn || !fn_launch) {
        return 0;
    }
    g_muCtxGetCurrent = fn_ctx;
    g_muModuleLoadData = fn_load_data;
    g_muModuleLoad = fn_load;
    g_muModuleUnload = fn_unload;
    g_muModuleGetFunction = fn_get_fn;
    g_muFuncSetAttribute = fn_set_attr;
    g_muLaunchKernel = fn_launch;
    if (sym_tme) {
        pfn_muTensorDescriptorEncode fn_tme = NULL;
        memcpy(&fn_tme, &sym_tme, sizeof(fn_tme));
        g_muTensorDescriptorEncode = fn_tme;
    }
    return 1;
}

static int resolve_libmusa_locked(const char* libmusa_hint) {
    if (g_muLaunchKernel != NULL) {
        return 0;
    }

    // 1. Check already-loaded process symbols (e.g. loaded by torch_musa)
    if (bind_driver_from_handle(RTLD_DEFAULT)) {
        return 0;
    }

    // 2. Build candidate list of libmusa.so paths
    char env_triton_buf[MAX_PATH_LEN];
    char env_home_buf[MAX_PATH_LEN];
    const char* candidates[12];
    int n_cand = 0;

    if (libmusa_hint != NULL && libmusa_hint[0] != '\0') {
        candidates[n_cand++] = libmusa_hint;
    }
    const char* triton_lib = getenv("TRITON_LIBMUSA_PATH");
    if (triton_lib != NULL && triton_lib[0] != '\0' && strlen(triton_lib) <= 400) {
        int n = snprintf(env_triton_buf, sizeof(env_triton_buf), "%.400s/libmusa.so", triton_lib);
        if (n > 0 && (size_t)n < sizeof(env_triton_buf)) {
            candidates[n_cand++] = env_triton_buf;
        }
    }
    const char* musa_home = getenv("MUSA_HOME");
    if (musa_home != NULL && musa_home[0] != '\0' && strlen(musa_home) <= 400) {
        int n = snprintf(env_home_buf, sizeof(env_home_buf), "%.400s/lib/libmusa.so", musa_home);
        if (n > 0 && (size_t)n < sizeof(env_home_buf)) {
            candidates[n_cand++] = env_home_buf;
        }
    }
    candidates[n_cand++] = "libmusa.so";
    candidates[n_cand++] = "libmusa.so.1";
    candidates[n_cand++] = "/usr/local/musa/lib/libmusa.so";
    candidates[n_cand++] = "/opt/dpa-fast/triton-musa-home/lib/libmusa.so";
    candidates[n_cand++] = "/usr/lib/x86_64-linux-gnu/libmusa.so";
    candidates[n_cand++] = "/usr/lib/x86_64-linux-gnu/libmusa.so.1";
    candidates[n_cand++] = "/usr/lib64/libmusa.so";

    for (int i = 0; i < n_cand; ++i) {
        void* h = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h != NULL) {
            if (bind_driver_from_handle(h)) {
                return 0;
            }
            dlclose(h);
        }
    }

    const char* dle = dlerror();
    set_err("Failed to resolve MUSA Driver API symbols from libmusa.so (dlerror=%s)",
            dle ? dle : "none");
    return -1001;
}

static int load_module(const unsigned char* image, const char* path, MUmodule* mod,
                       MUfunction* fns, const char* const* names, int count) {
    int rc = g_muModuleLoadData ? g_muModuleLoadData(mod, image) : -1;
    if ((rc || !*mod) && g_muModuleLoad) rc = g_muModuleLoad(mod, path);
    if (rc || !*mod) {
        set_err("Cannot load %.400s (rc=%d)", path, rc);
        return rc ? rc : -1005;
    }
    for (int k = 0; k < count; ++k) {
        rc = g_muModuleGetFunction(&fns[k], *mod, names[k]);
        if (rc || !fns[k]) {
            set_err("muModuleGetFunction('%s') failed (rc=%d)", names[k], rc);
            return rc ? rc : -1006;
        }
    }
    return 0;
}

static int ensure_ctx_slot(CtxSlot** out_slot) {
    if (g_muCtxGetCurrent == NULL || g_mubin_bytes == NULL) {
        set_err("dpa4c_musa_init must be called before launching kernels");
        return -1002;
    }

    MUcontext cur_ctx = NULL;
    MUresult rc = g_muCtxGetCurrent(&cur_ctx);
    if (rc != 0 || cur_ctx == NULL) {
        set_err("muCtxGetCurrent failed (rc=%d, ctx=%p)", rc, cur_ctx);
        return (rc != 0) ? rc : -1003;
    }

    // Lock-free fast path (hot inference / MUSAGraph capture)
    int n_cached = __atomic_load_n(&g_num_slots, __ATOMIC_ACQUIRE);
    for (int s = 0; s < n_cached; ++s) {
        if (g_slots[s].ctx == cur_ctx) {
            *out_slot = &g_slots[s];
            return 0;
        }
    }

    // Slow cold-load path (executes once per MUcontext during prepare_context)
    pthread_mutex_lock(&g_lock);
    for (int s = 0; s < g_num_slots; ++s) {
        if (g_slots[s].ctx == cur_ctx) {
            *out_slot = &g_slots[s];
            pthread_mutex_unlock(&g_lock);
            return 0;
        }
    }
    if (g_num_slots >= MAX_CTX_SLOTS) {
        set_err("Exceeded MAX_CTX_SLOTS (%d) MUSA contexts", MAX_CTX_SLOTS);
        pthread_mutex_unlock(&g_lock);
        return -1004;
    }

    int idx = g_num_slots;
    CtxSlot* slot = &g_slots[idx];
    slot->ctx = cur_ctx;
    rc = load_module(g_mubin_bytes, g_mubin_path, &slot->mod, slot->fns, kKernelNames, KFN_COUNT);
    if (!rc && g_v7_bytes) {
        rc = load_module(g_v7_bytes, g_v7_path, &slot->v7_mod, slot->v7, kV7Names, V7_COUNT);
    }
    if (rc) {
        if (g_muModuleUnload) {
            if (slot->v7_mod) (void)g_muModuleUnload(slot->v7_mod);
            if (slot->mod) (void)g_muModuleUnload(slot->mod);
        }
        memset(slot, 0, sizeof(*slot));
        pthread_mutex_unlock(&g_lock);
        return rc;
    }

    // Opt-in to >48 KiB dynamic LMS for P3b/c (`lms32` 117,152 B, `lms64` 135,840 B).
    // Never fail module load on older drivers: unsupported modes fall back seamlessly to `b4w4`.
    if (g_muFuncSetAttribute != NULL) {
        MUresult r32_0 = g_muFuncSetAttribute(
            g_slots[idx].fns[KFN_K2_LMS32_E0],
            MU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            (int)K2_LMS32_SHMEM_BYTES
        );
        MUresult r32_1 = g_muFuncSetAttribute(
            g_slots[idx].fns[KFN_K2_LMS32_E1],
            MU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            (int)K2_LMS32_SHMEM_BYTES
        );
        g_slots[idx].lms32_ok[0] = (r32_0 == 0) ? 1 : 0;
        g_slots[idx].lms32_ok[1] = (r32_1 == 0) ? 1 : 0;

        MUresult r64_0 = g_muFuncSetAttribute(
            g_slots[idx].fns[KFN_K2_LMS64_E0],
            MU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            (int)K2_LMS64_SHMEM_BYTES
        );
        MUresult r64_1 = g_muFuncSetAttribute(
            g_slots[idx].fns[KFN_K2_LMS64_E1],
            MU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            (int)K2_LMS64_SHMEM_BYTES
        );
        g_slots[idx].lms64_ok[0] = (r64_0 == 0) ? 1 : 0;
        g_slots[idx].lms64_ok[1] = (r64_1 == 0) ? 1 : 0;
    }

    __atomic_store_n(&g_num_slots, idx + 1, __ATOMIC_RELEASE);
    *out_slot = &g_slots[idx];
    pthread_mutex_unlock(&g_lock);
    return 0;
}

static inline int validate_dims(int N, int T_ACT, int CAP, int NS, int check_cap_ns) {
    if (N < 0 || N >= (1 << 21)) {
        set_err("Invalid N=%d (expected in [0, 2^21))", N);
        return -1030;
    }
    if (T_ACT <= 0 || T_ACT > 1048576) {
        set_err("Invalid T_ACT=%d (expected in [1, 1048576] when N=%d)", T_ACT, N);
        return -1031;
    }
    if (check_cap_ns) {
        if (CAP < 0) {
            set_err("Invalid CAP=%d (expected >= 0)", CAP);
            return -1032;
        }
        if (NS < 1 || NS > 1024) {
            set_err("Invalid NS=%d (expected in [1, 1024])", NS);
            return -1033;
        }
    }
    return 0;
}

static inline int is_fast_path(int N, int T_ACT, int NS) {
    return (N > 0 && N <= 16384 && T_ACT > 0 && T_ACT <= 32 && NS >= 1 && NS <= 1024) ? 1 : 0;
}

static inline int is_jet_fast_bounded(int N, int T_ACT, int CAP, int NS) {
    return (N > 0 && N <= 16384 && T_ACT > 0 && T_ACT <= 8 && CAP > 0 && CAP <= 256 && NS >= 1 && NS <= 1024) ? 1 : 0;
}

static inline int validate_k1_blk(int k1_blk) {
    if (k1_blk == 64 || k1_blk == 96 || k1_blk == 128 || k1_blk == 192 || k1_blk == 256) return 0;
    set_err("Invalid k1_blk=%d (expected 64, 96, 128, 192, or 256)", k1_blk);
    return -1020;
}

static inline int validate_k2_mode(int k2_mode) {
    if (k2_mode == 1 || k2_mode == 2 || k2_mode == 3 || k2_mode == 4
        || k2_mode == 6 || k2_mode == 8 || k2_mode == 12 || k2_mode == 16
        || k2_mode == 18 || k2_mode == 20 || k2_mode == 24 || k2_mode == 28
        || k2_mode == 32 || k2_mode == 34 || k2_mode == 36
        || k2_mode == 38 || k2_mode == 40 || k2_mode == 42
        || k2_mode == 44 || k2_mode == 46
        || k2_mode == 48 || k2_mode == 52 || k2_mode == 54
        || k2_mode == 56 || k2_mode == 58 || k2_mode == 60
        || k2_mode == 62 || k2_mode == 64 || k2_mode == 66
        || k2_mode == 68 || k2_mode == 70 || k2_mode == 72
        || k2_mode == 74 || k2_mode == 76 || k2_mode == 78
        || k2_mode == 80 || k2_mode == 82 || k2_mode == 84
        || k2_mode == 90 || k2_mode == 92 || k2_mode == 94) {
        return 0;
    }
    set_err("Invalid k2_warps=%d (expected 1, 2, 3, 4, 6, 8, 12, 16, 18, 20, 24, 28, 32, 34, 36, 38, 40, 42, 44, 46, 48, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 90, 92, or 94)", k2_mode);
    return -1021;
}

static inline int is_decoupled_k2_mode(int k2_mode) {
    return (k2_mode == 56 || k2_mode == 58 || k2_mode == 62
            || k2_mode == 66 || k2_mode == 68 || k2_mode == 74
            || k2_mode == 76 || k2_mode == 78
            || k2_mode == 80 || k2_mode == 82 || k2_mode == 84) ? 1 : 0;
}

static inline int is_simt_ro_k2_mode(int k2_mode) {
    return (k2_mode == 80 || k2_mode == 82 || k2_mode == 84) ? 1 : 0;
}

static inline int validate_k3_blk(int k3_blk, int err_code) {
    if (k3_blk == 64 || k3_blk == 96 || k3_blk == 128 || k3_blk == 256) return 0;
    set_err("Invalid k3_blk=%d (expected 64, 96, 128, or 256)", k3_blk);
    return err_code;
}

static inline int validate_use_jet(int use_jet) {
    if (use_jet >= 0 && use_jet <= 26) return 0;
    set_err("Invalid use_jet=%d (expected 0..26)", use_jet);
    return -1024;
}

static inline int is_spline_mode(int use_jet) {
    return (use_jet >= 12 && use_jet <= 26) ? 1 : 0;
}

static inline int is_rev_mode(int use_jet) {
    return (use_jet >= 23 && use_jet <= 26) ? 1 : 0;
}

static inline int is_fuse_ro_fwd_mode(int use_jet) {
    return (use_jet == 24 || use_jet == 25) ? 1 : 0;
}

static inline int is_fuse_ro_bwd_mode(int use_jet) {
    return (use_jet == 25 || use_jet == 26) ? 1 : 0;
}

static inline int is_half_spline_mode(int use_jet) {
    return (use_jet >= 16 && use_jet <= 19) ? 1 : 0;
}

static inline int is_jet_mode(int use_jet) {
    return (use_jet >= 1 && use_jet <= 11 && use_jet != 5) ? 1 : 0;
}

static inline int is_soa_jet_mode(int use_jet) {
    return (use_jet == 3 || use_jet == 7 || use_jet == 9 || use_jet == 11) ? 1 : 0;
}

static inline int is_1te_aos_mode(int use_jet) {
    return (use_jet == 4 || use_jet == 6 || use_jet == 8 || use_jet == 10) ? 1 : 0;
}

static inline int pick_k1_idx(
    int k1_blk, int N, int fast, int spline_fast, int do_jet, int jet_fast, int use_jet, int full_verify,
    unsigned int* out_grid, unsigned int* out_blk
) {
    *out_grid = (unsigned int)N;
    if (!fast) {
        *out_blk = 128u;
        return KFN_K1_GEN_B128;
    }
    if (spline_fast) {
        if (use_jet == 22) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K1_OPT_X4_B128;
        }
        if (use_jet == 23 || use_jet == 26) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return full_verify ? KFN_K1_X4_REV_CHK_B128 : KFN_K1_X4_REV_B128;
        }
        if (use_jet == 24 || use_jet == 25) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return full_verify ? KFN_K1_X4_REV_RO_CHK_B128 : KFN_K1_X4_REV_RO_B128;
        }
        if (use_jet == 16) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K1_HALF_SPLINE_B128_X4_A16;
        }
        if (use_jet == 17) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K1_HALF_SPLINE_B128_X4_A16_EDR;
        }
        if (use_jet == 18) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K1_HALF_SPLINE_B128_X4_A32;
        }
        if (use_jet == 19) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K1_HALF_SPLINE_B128_X4_A32_EDR;
        }
        if (k1_blk == 64) {
            *out_blk = 64u;
            return KFN_K1_SPLINE_1TE_B64;
        }
        if (k1_blk == 96) {
            *out_blk = 96u;
            return KFN_K1_SPLINE_1TE_B96;
        }
        if (use_jet >= 13 && k1_blk == 128) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K1_SPLINE_1TE_B128_X4;
        }
        *out_blk = 128u;
        return KFN_K1_SPLINE_1TE_B128;
    }
    if (jet_fast && use_jet == 8) {
        *out_blk = 128u;
        return KFN_K1_JET_4TE_AOS_B128;
    }
    if (jet_fast && use_jet == 9) {
        *out_blk = 128u;
        return KFN_K1_JET_4TE_SOA_B128;
    }
    if (jet_fast && use_jet == 10) {
        *out_blk = 128u;
        return KFN_K1_JET_ILP2_AOS_B128;
    }
    if (jet_fast && use_jet == 11) {
        *out_blk = 128u;
        return KFN_K1_JET_ILP2_SOA_B128;
    }
    if (jet_fast && (use_jet == 3 || use_jet == 7)) {
        *out_blk = 128u;
        return KFN_K1_JET_FAST_SOA_B128;
    }
    if (jet_fast) {
        if (k1_blk == 256) {
            *out_blk = 256u;
            return KFN_K1_JET_FAST_B256;
        }
        *out_blk = 128u;
        return (use_jet == 2) ? KFN_K1_JET_FAST_U8_B128 : KFN_K1_JET_FAST_B128;
    }
    if (do_jet) {
        if (k1_blk == 256) {
            *out_blk = 256u;
            return KFN_K1_JET_B256;
        }
        *out_blk = 128u;
        return KFN_K1_JET_B128;
    }
    if (k1_blk == 256) {
        *out_blk = 256u;
        return KFN_K1_B256;
    }
    *out_blk = 128u;
    return KFN_K1_B128;
}

static inline int pick_k12_idx(
    int k1_blk, int do_e, int N, int do_jet, int fuse_spline_sn6, int fuse_spline_w2, int fuse_sn6,
    unsigned int* out_grid, unsigned int* out_blk
) {
    if (fuse_spline_sn6) {
        *out_grid = (unsigned int)N;
        *out_blk = 192u;
        return do_e ? KFN_K12_SPLINE_SN6_B192_E1 : KFN_K12_SPLINE_SN6_B192_E0;
    }
    if (fuse_spline_w2) {
        *out_grid = (unsigned int)((N + 1) / 2);
        *out_blk = 64u;
        return do_e ? KFN_K12_SPLINE_W2_B64_E1 : KFN_K12_SPLINE_W2_B64_E0;
    }
    *out_grid = (unsigned int)N;
    if (fuse_sn6) {
        *out_blk = 192u;
        return do_e ? KFN_K12_SN6_JET_B192_E1 : KFN_K12_SN6_JET_B192_E0;
    }
    if (do_jet) {
        if (k1_blk == 256) {
            *out_blk = 256u;
            return do_e ? KFN_K12_JET_B256_E1 : KFN_K12_JET_B256_E0;
        }
        *out_blk = 128u;
        return do_e ? KFN_K12_JET_B128_E1 : KFN_K12_JET_B128_E0;
    }
    if (k1_blk == 256) {
        *out_blk = 256u;
        return do_e ? KFN_K12_B256_E1 : KFN_K12_B256_E0;
    }
    *out_blk = 128u;
    return do_e ? KFN_K12_B128_E1 : KFN_K12_B128_E0;
}

static inline int pick_k2_idx(
    const CtxSlot* slot, int k2_mode, int do_e, int N,
    unsigned int* out_grid, unsigned int* out_blk, unsigned int* out_shmem
) {
    *out_shmem = 0u;
    if (k2_mode == 1) {
        *out_grid = (unsigned int)N;
        *out_blk = 32u;
        return do_e ? KFN_K2_W1_E1 : KFN_K2_W1_E0;
    }
    if (k2_mode == 2 || k2_mode == 20) {
        *out_grid = (unsigned int)((N + 1) / 2);
        *out_blk = 64u;
        return do_e ? KFN_K2_W2_E1 : KFN_K2_W2_E0;
    }
    if (k2_mode == 3 || k2_mode == 12) {
        *out_grid = (unsigned int)N;
        *out_blk = 96u;
        return do_e ? KFN_K2_SN3_E1 : KFN_K2_SN3_E0;
    }
    if (k2_mode == 4) {
        *out_grid = (unsigned int)((N + 3) / 4);
        *out_blk = 128u;
        return do_e ? KFN_K2_W4_E1 : KFN_K2_W4_E0;
    }
    if (k2_mode == 6 || k2_mode == 18) {
        *out_grid = (unsigned int)N;
        *out_blk = 192u;
        return do_e ? KFN_K2_SN6_E1 : KFN_K2_SN6_E0;
    }
    if (k2_mode == 8) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = 256u;
        return do_e ? KFN_K2_W8_E1 : KFN_K2_W8_E0;
    }
    if (k2_mode == 24) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = 128u;
        return do_e ? KFN_K2_B2W4_E1 : KFN_K2_B2W4_E0;
    }
    if (k2_mode == 28) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = 64u;
        if ((N & 7) == 0) {
            return do_e ? KFN_K2_B4W2_FULL_E1 : KFN_K2_B4W2_FULL_E0;
        }
        return do_e ? KFN_K2_B4W2_E1 : KFN_K2_B4W2_E0;
    }
    if (k2_mode == 32 && slot->lms32_ok[do_e ? 1 : 0]) {
        *out_grid = (unsigned int)((N + 31) / 32);
        *out_blk = 256u;
        *out_shmem = K2_LMS32_SHMEM_BYTES;
        return do_e ? KFN_K2_LMS32_E1 : KFN_K2_LMS32_E0;
    }
    if (k2_mode == 64 && slot->lms64_ok[do_e ? 1 : 0]) {
        *out_grid = (unsigned int)((N + 63) / 64);
        *out_blk = 512u;
        *out_shmem = K2_LMS64_SHMEM_BYTES;
        return do_e ? KFN_K2_LMS64_E1 : KFN_K2_LMS64_E0;
    }
    if (k2_mode == 34) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 192u;
        return do_e ? KFN_K2_A16W6_E1 : KFN_K2_A16W6_E0;
    }
    if (k2_mode == 36) {
        *out_grid = (unsigned int)((N + 31) / 32);
        *out_blk = 192u;
        return do_e ? KFN_K2_A32W6_E1 : KFN_K2_A32W6_E0;
    }
    if (k2_mode == 38) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = 96u;
        return do_e ? KFN_K2_T4X4_M8_E1 : KFN_K2_T4X4_M8_E0;
    }
    if (k2_mode == 40) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 96u;
        return do_e ? KFN_K2_T4X4_M16_E1 : KFN_K2_T4X4_M16_E0;
    }
    if (k2_mode == 42) {
        *out_grid = (unsigned int)((N + 31) / 32);
        *out_blk = 192u;
        return do_e ? KFN_K2_T4X4_M32_E1 : KFN_K2_T4X4_M32_E0;
    }
    if (k2_mode == 44) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = 96u;
        return do_e ? KFN_K2_ASTAT_M8_E1 : KFN_K2_ASTAT_M8_E0;
    }
    if (k2_mode == 46) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 96u;
        return do_e ? KFN_K2_ASTAT_M16_E1 : KFN_K2_ASTAT_M16_E0;
    }
    if (k2_mode == 52) {
        *out_grid = (unsigned int)((N + 3) / 4);
        *out_blk = 64u;
        return do_e ? KFN_K2_WSOA_B2_E1 : KFN_K2_WSOA_B2_E0;
    }
    if (k2_mode == 54) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 128u;
        return do_e ? KFN_K2_WSOA_B4_E1 : KFN_K2_WSOA_B4_E0;
    }
    if (k2_mode == 56) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 128u;
        return do_e ? KFN_K2_FIT_WSOA_B4_E1 : KFN_K2_FIT_WSOA_B4_E0;
    }
    if (k2_mode == 58) {
        *out_grid = (unsigned int)((N + 31) / 32);
        *out_blk = 128u;
        return do_e ? KFN_K2_FIT_WSOA_B8_E1 : KFN_K2_FIT_WSOA_B8_E0;
    }
    if (k2_mode == 60) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = 96u;
        return do_e ? KFN_K2_ASTAT8_V2_E1 : KFN_K2_ASTAT8_V2_E0;
    }
    if (k2_mode == 62) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 192u;
        return do_e ? KFN_K2_FIT_ASTAT16_V2_E1 : KFN_K2_FIT_ASTAT16_V2_E0;
    }
    if (k2_mode == 66) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 128u;
        return do_e ? KFN_K2_FIT_WSOA_B4_U1_DSLMS_E1 : KFN_K2_FIT_WSOA_B4_U1_DSLMS_E0;
    }
    if (k2_mode == 68) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 128u;
        return do_e ? KFN_K2_FIT_WSOA_B4_U2_DSLMS_E1 : KFN_K2_FIT_WSOA_B4_U2_DSLMS_E0;
    }
    if (k2_mode == 70) {
        *out_grid = (unsigned int)((N + 3) / 4);
        *out_blk = 64u;
        return do_e ? KFN_K2_WSOA_B2_U4_E1 : KFN_K2_WSOA_B2_U4_E0;
    }
    if (k2_mode == 72) {
        *out_grid = (unsigned int)((N + 1) / 2);
        *out_blk = 64u;
        return do_e ? KFN_K2_WSOA_B1_ILP2_E1 : KFN_K2_WSOA_B1_ILP2_E0;
    }
    if (k2_mode == 74) {
        *out_grid = (unsigned int)((N + 3) / 4);
        *out_blk = 64u;
        return do_e ? KFN_K2_FIT_WSOA_B2_E1 : KFN_K2_FIT_WSOA_B2_E0;
    }
    if (k2_mode == 76) {
        *out_grid = (unsigned int)((N + 31) / 32);
        *out_blk = 256u;
        return do_e ? KFN_K2_FIT_SMEMW_M32_K24_E1 : KFN_K2_FIT_SMEMW_M32_K24_E0;
    }
    if (k2_mode == 78) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 128u;
        return do_e ? KFN_K2_FIT_SMEMW_M16_K32_E1 : KFN_K2_FIT_SMEMW_M16_K32_E0;
    }
    if (k2_mode == 80) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 128u;
        return do_e ? KFN_K2_FIT_WSOA_B4_U1_DSLMS_E1 : KFN_K2_FIT_WSOA_B4_U1_DSLMS_E0;
    }
    if (k2_mode == 82) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 64u;
        return do_e ? KFN_K2_FIT_WSOA_B8_DSLMS_E1 : KFN_K2_FIT_WSOA_B8_DSLMS_E0;
    }
    if (k2_mode == 84) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = 64u;
        return do_e ? KFN_K2_FIT_WSOA_B4_64T_DSLMS_E1 : KFN_K2_FIT_WSOA_B4_64T_DSLMS_E0;
    }
    if (k2_mode == 90 || k2_mode == 92 || k2_mode == 94) {
        *out_grid = (unsigned int)((N + 7) / 8);
        *out_blk = (k2_mode == 94) ? 96u : 64u;
        if (k2_mode == 90) return do_e ? KFN_K2_RO8_B4_E1 : KFN_K2_RO8_B4_E0;
        if (k2_mode == 92) return do_e ? KFN_K2_RO8_B4_LMSD0_E1 : KFN_K2_RO8_B4_LMSD0_E0;
        return do_e ? KFN_K2_C3W_B8_E1 : KFN_K2_C3W_B8_E0;
    }
    if (k2_mode == 16 || k2_mode == 32 || k2_mode == 48 || k2_mode == 64) {
        *out_grid = (unsigned int)((N + 15) / 16);
        *out_blk = 128u;
        if ((N & 15) == 0) {
            return do_e ? KFN_K2_B4W4_FULL_E1 : KFN_K2_B4W4_FULL_E0;
        }
        return do_e ? KFN_K2_B4W4_E1 : KFN_K2_B4W4_E0;
    }
    set_err("Invalid k2_warps=%d (expected 1, 2, 3, 4, 6, 8, 12, 16, 18, 20, 24, 28, 32, 34, 36, 38, 40, 42, 44, 46, 48, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 90, 92, or 94)", k2_mode);
    return -1021;
}

static int launch_k1_kernel(
    const CtxSlot* slot,
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT,
    const double* SHIFTS, const uint64_t* DESC, int32_t* ERR_FLAG,
    float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS,
    int k1_blk, int fast, int spline_fast, int do_jet, int jet_fast, int use_jet, int full_verify,
    MUstream stream, const char* ctx_tag
) {
    unsigned int grid1 = 0u, blk1 = 0u;
    int k1_idx = pick_k1_idx(k1_blk, N, fast, spline_fast, do_jet, jet_fast, use_jet, full_verify, &grid1, &blk1);
    int rc = 0;
    if (k1_idx == KFN_K1_X4_REV_RO_B128 || k1_idx == KFN_K1_X4_REV_RO_CHK_B128) {
        // 14 params = 88 B: X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS
        void* k1_ro_args[14] = {
            (void*)&X, (void*)&ATYPE, (void*)&NBR, (void*)&CNT, (void*)&REV_SLOT,
            (void*)&SHIFTS, (void*)&DESC, (void*)&ERR_FLAG,
            (void*)&MEAN_DIV0, (void*)&MEAN_DIVP,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k1_idx], grid1, 1u, 1u, blk1, 1u, 1u,
            0u, stream, k1_ro_args, NULL
        );
    } else if (k1_idx == KFN_K1_OPT_REV_X4_B128
               || k1_idx == KFN_K1_X4_REV_B128
               || k1_idx == KFN_K1_X4_REV_CHK_B128) {
        // 12 params = 80 B
        void* k1_rev_args[12] = {
            (void*)&X, (void*)&ATYPE, (void*)&NBR, (void*)&CNT, (void*)&REV_SLOT,
            (void*)&SHIFTS, (void*)&DESC, (void*)&ERR_FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k1_idx], grid1, 1u, 1u, blk1, 1u, 1u,
            0u, stream, k1_rev_args, NULL
        );
    } else {
        // 11 params = 72 B
        void* k1_args[11] = {
            (void*)&X, (void*)&ATYPE, (void*)&NBR, (void*)&CNT,
            (void*)&SHIFTS, (void*)&DESC, (void*)&ERR_FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k1_idx], grid1, 1u, 1u, blk1, 1u, 1u,
            0u, stream, k1_args, NULL
        );
    }
    if (rc != 0) {
        set_err("muLaunchKernel(%s%s) failed (rc=%d)", kKernelNames[k1_idx], ctx_tag, rc);
    }
    return rc;
}

static int launch_k2_dispatch(
    const CtxSlot* slot, const int32_t* ATYPE, const uint64_t* DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int do_e, int k2_mode, int stage_mask, MUstream stream, const char* ctx_tag
) {
    if (stage_mask < 1 || stage_mask > 7) {
        set_err("Invalid K2 stage_mask=%d (expected 1..7)", stage_mask);
        return -1025;
    }
    unsigned int grid2 = 0u, blk2 = 0u, shmem2 = 0u;
    int k2_idx = pick_k2_idx(slot, k2_mode, do_e, N, &grid2, &blk2, &shmem2);
    if (k2_idx < 0) return k2_idx;

    void* k2_args[7] = {
        (void*)&ATYPE, (void*)&DESC,
        (void*)&FB3_val, (void*)&MEAN_DIV0, (void*)&MEAN_DIVP,
        (void*)&N, (void*)&T_ACT
    };

    if (is_decoupled_k2_mode(k2_mode)) {
        int use_simt_ro = is_simt_ro_k2_mode(k2_mode);
        unsigned int grid_ro = use_simt_ro ? (unsigned int)((N + 63) / 64) : (unsigned int)((N + 3) / 4);
        unsigned int blk_ro  = use_simt_ro ? 64u : 128u;
        int ro_fwd_idx = use_simt_ro ? KFN_K2_RO_FWD_SIMT_B64 : KFN_K2_RO_FWD_DESC_B128;
        int ro_bwd_idx = use_simt_ro ? KFN_K2_RO_BWD_SIMT_B64 : KFN_K2_RO_BWD_DESC_B128;
        if (stage_mask & 1) {
            int rc = g_muLaunchKernel(
                slot->fns[ro_fwd_idx], grid_ro, 1u, 1u, blk_ro, 1u, 1u,
                0u, stream, k2_args, NULL
            );
            if (rc != 0) {
                set_err("muLaunchKernel(%s%s) failed (rc=%d)", kKernelNames[ro_fwd_idx], ctx_tag, rc);
                return rc;
            }
        }
        if (stage_mask & 2) {
            int rc = g_muLaunchKernel(
                slot->fns[k2_idx], grid2, 1u, 1u, blk2, 1u, 1u,
                shmem2, stream, k2_args, NULL
            );
            if (rc != 0) {
                set_err("muLaunchKernel(%s%s) failed (rc=%d)", kKernelNames[k2_idx], ctx_tag, rc);
                return rc;
            }
        }
        if (stage_mask & 4) {
            int rc = g_muLaunchKernel(
                slot->fns[ro_bwd_idx], grid_ro, 1u, 1u, blk_ro, 1u, 1u,
                0u, stream, k2_args, NULL
            );
            if (rc != 0) {
                set_err("muLaunchKernel(%s%s) failed (rc=%d)", kKernelNames[ro_bwd_idx], ctx_tag, rc);
                return rc;
            }
        }
        return 0;
    }

    if (stage_mask != 7) {
        set_err("Non-decoupled k2_warps=%d requires stage_mask=7 (got %d)", k2_mode, stage_mask);
        return -1021;
    }
    int rc = g_muLaunchKernel(
        slot->fns[k2_idx], grid2, 1u, 1u, blk2, 1u, 1u,
        shmem2, stream, k2_args, NULL
    );
    if (rc != 0) {
        set_err("muLaunchKernel(%s%s) failed (rc=%d)", kKernelNames[k2_idx], ctx_tag, rc);
        return rc;
    }
    return 0;
}

static inline int pick_k3_efv_idx(
    int k3_blk, int do_v, int N, int fast, int spline_fast, int do_jet, int jet_fast, int use_jet,
    unsigned int* out_grid, unsigned int* out_blk
) {
    *out_grid = (unsigned int)N;
    if (!fast) {
        *out_blk = 128u;
        return do_v ? KFN_K3_EFV_GEN_V1_B128 : KFN_K3_EFV_GEN_V0_B128;
    }
    if (spline_fast) {
        if (use_jet == 20 || use_jet == 22) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return do_v ? KFN_K3_OPT_X4_EFV_V1_B128 : KFN_K3_OPT_X4_EFV_V0_B128;
        }
        if (use_jet == 21) {
            *out_grid = (unsigned int)((N + 1) / 2);
            *out_blk = 128u;
            return do_v ? KFN_K3_OPT_X2W2_EFV_V1_B128 : KFN_K3_OPT_X2W2_EFV_V0_B128;
        }
        if (k3_blk == 64) {
            *out_blk = 64u;
            return do_v ? KFN_K3_SPLINE_1TE_EFV_V1_B64 : KFN_K3_SPLINE_1TE_EFV_V0_B64;
        }
        if (k3_blk == 96) {
            *out_blk = 96u;
            return do_v ? KFN_K3_SPLINE_1TE_EFV_V1_B96 : KFN_K3_SPLINE_1TE_EFV_V0_B96;
        }
        *out_blk = 128u;
        return do_v ? KFN_K3_SPLINE_1TE_EFV_V1_B128 : KFN_K3_SPLINE_1TE_EFV_V0_B128;
    }
    if (jet_fast && is_soa_jet_mode(use_jet)) {
        if (k3_blk == 64) {
            *out_blk = 64u;
            return do_v ? KFN_K3_JET_1TE_EFV_V1_B64 : KFN_K3_JET_1TE_EFV_V0_B64;
        }
        if (k3_blk == 96) {
            *out_blk = 96u;
            return do_v ? KFN_K3_JET_1TE_EFV_V1_B96 : KFN_K3_JET_1TE_EFV_V0_B96;
        }
        *out_blk = 128u;
        return do_v ? KFN_K3_JET_1TE_EFV_V1_B128 : KFN_K3_JET_1TE_EFV_V0_B128;
    }
    if (jet_fast && is_1te_aos_mode(use_jet)) {
        if (k3_blk == 64) {
            *out_blk = 64u;
            return do_v ? KFN_K3_JET_1TE_EFV_V1_B64_AOS : KFN_K3_JET_1TE_EFV_V0_B64_AOS;
        }
        if (k3_blk == 96) {
            *out_blk = 96u;
            return do_v ? KFN_K3_JET_1TE_EFV_V1_B96_AOS : KFN_K3_JET_1TE_EFV_V0_B96_AOS;
        }
        *out_blk = 128u;
        return do_v ? KFN_K3_JET_1TE_EFV_V1_B128_AOS : KFN_K3_JET_1TE_EFV_V0_B128_AOS;
    }
    if (jet_fast && !do_v) {
        if (k3_blk == 256) {
            *out_blk = 256u;
            return KFN_K3_JET_FAST_EFV_V0_B256;
        }
        *out_blk = 128u;
        return KFN_K3_JET_FAST_EFV_V0_B128;
    }
    if (do_jet) {
        if (k3_blk == 256) {
            *out_blk = 256u;
            return do_v ? KFN_K3_JET_EFV_V1_B256 : KFN_K3_JET_EFV_V0_B256;
        }
        *out_blk = 128u;
        return do_v ? KFN_K3_JET_EFV_V1_B128 : KFN_K3_JET_EFV_V0_B128;
    }
    if (k3_blk == 256) {
        *out_blk = 256u;
        return do_v ? KFN_K3_EFV_V1_B256 : KFN_K3_EFV_V0_B256;
    }
    *out_blk = 128u;
    return do_v ? KFN_K3_EFV_V1_B128 : KFN_K3_EFV_V0_B128;
}

static inline int pick_k3_baoab_idx(
    int k3_blk, int is_final, int N, int fast, int spline_fast, int do_jet, int jet_fast, int use_jet,
    unsigned int* out_grid, unsigned int* out_blk
) {
    *out_grid = (unsigned int)N;
    if (!fast) {
        *out_blk = 128u;
        return is_final ? KFN_K3_BAOAB_GEN_F1_B128 : KFN_K3_BAOAB_GEN_F0_B128;
    }
    if (spline_fast) {
        if (use_jet == 20 || use_jet == 22) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return is_final ? KFN_K3_OPT_X4_BAOAB_F1_B128 : KFN_K3_OPT_X4_BAOAB_F0_B128;
        }
        if (use_jet == 21) {
            *out_grid = (unsigned int)((N + 1) / 2);
            *out_blk = 128u;
            return is_final ? KFN_K3_OPT_X2W2_BAOAB_F1_B128 : KFN_K3_OPT_X2W2_BAOAB_F0_B128;
        }
        if (!is_final && use_jet == 15) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K3_SPLINE_1TE_BAOAB_F0_B128_X4_V2;
        }
        if (!is_final && use_jet == 13) {
            *out_grid = (unsigned int)((N + 3) / 4);
            *out_blk = 128u;
            return KFN_K3_SPLINE_1TE_BAOAB_F0_B128_X4;
        }
        if (k3_blk == 64) {
            *out_blk = 64u;
            return is_final ? KFN_K3_SPLINE_1TE_BAOAB_F1_B64 : KFN_K3_SPLINE_1TE_BAOAB_F0_B64;
        }
        if (k3_blk == 96) {
            *out_blk = 96u;
            return is_final ? KFN_K3_SPLINE_1TE_BAOAB_F1_B96 : KFN_K3_SPLINE_1TE_BAOAB_F0_B96;
        }
        *out_blk = 128u;
        return is_final ? KFN_K3_SPLINE_1TE_BAOAB_F1_B128 : KFN_K3_SPLINE_1TE_BAOAB_F0_B128;
    }
    if (jet_fast && is_soa_jet_mode(use_jet)) {
        if (k3_blk == 64) {
            *out_blk = 64u;
            return is_final ? KFN_K3_JET_1TE_BAOAB_F1_B64 : KFN_K3_JET_1TE_BAOAB_F0_B64;
        }
        if (k3_blk == 96) {
            *out_blk = 96u;
            return is_final ? KFN_K3_JET_1TE_BAOAB_F1_B96 : KFN_K3_JET_1TE_BAOAB_F0_B96;
        }
        *out_blk = 128u;
        return is_final ? KFN_K3_JET_1TE_BAOAB_F1_B128 : KFN_K3_JET_1TE_BAOAB_F0_B128;
    }
    if (jet_fast && is_1te_aos_mode(use_jet)) {
        if (k3_blk == 64) {
            *out_blk = 64u;
            return is_final ? KFN_K3_JET_1TE_BAOAB_F1_B64_AOS : KFN_K3_JET_1TE_BAOAB_F0_B64_AOS;
        }
        if (k3_blk == 96) {
            *out_blk = 96u;
            return is_final ? KFN_K3_JET_1TE_BAOAB_F1_B96_AOS : KFN_K3_JET_1TE_BAOAB_F0_B96_AOS;
        }
        *out_blk = 128u;
        return is_final ? KFN_K3_JET_1TE_BAOAB_F1_B128_AOS : KFN_K3_JET_1TE_BAOAB_F0_B128_AOS;
    }
    if (jet_fast) {
        if (k3_blk == 256) {
            *out_blk = 256u;
            return is_final ? KFN_K3_JET_FAST_BAOAB_F1_B256 : KFN_K3_JET_FAST_BAOAB_F0_B256;
        }
        *out_blk = 128u;
        return is_final ? KFN_K3_JET_FAST_BAOAB_F1_B128 : KFN_K3_JET_FAST_BAOAB_F0_B128;
    }
    if (do_jet) {
        if (k3_blk == 256) {
            *out_blk = 256u;
            return is_final ? KFN_K3_JET_BAOAB_F1_B256 : KFN_K3_JET_BAOAB_F0_B256;
        }
        *out_blk = 128u;
        return is_final ? KFN_K3_JET_BAOAB_F1_B128 : KFN_K3_JET_BAOAB_F0_B128;
    }
    if (k3_blk == 256) {
        *out_blk = 256u;
        return is_final ? KFN_K3_BAOAB_F1_B256 : KFN_K3_BAOAB_F0_B256;
    }
    *out_blk = 128u;
    return is_final ? KFN_K3_BAOAB_F1_B128 : KFN_K3_BAOAB_F0_B128;
}

// ---------------------------------------------------------------------------
// Public C ABI Lifecycle Functions
// ---------------------------------------------------------------------------

int dpa4c_musa_abi_version(void) {
    return DPA4C_MUSA_ABI_VERSION;
}

int dpa4c_musa_encode_tme_1d(const void* dev_ptr, uint64_t num_elems, uint8_t* out64) {
    if (!dev_ptr || !num_elems || !out64 || (((uintptr_t)dev_ptr) & 63u)) return -1034;
    if (!g_muTensorDescriptorEncode) {
        pthread_mutex_lock(&g_lock);
        if (!g_muTensorDescriptorEncode) {
            (void)resolve_libmusa_locked(NULL);
            void* sym = dlsym(RTLD_DEFAULT, "muTensorDescriptorEncode");
            if (!sym) {
                static const char* const tme_libs[] = {
                    "/usr/local/musa/lib/libmusa.so",
                    "libmusa.so",
                    "libmusa.so.1",
                    "/opt/dpa-fast/triton-musa-home/lib/libmusa.so",
                    "/usr/lib/x86_64-linux-gnu/libmusa.so",
                };
                for (int i = 0; i < 5 && !sym; ++i) {
                    void* h = dlopen(tme_libs[i], RTLD_LAZY | RTLD_LOCAL);
                    if (h) {
                        sym = dlsym(h, "muTensorDescriptorEncode");
                        if (!sym) dlclose(h);
                    }
                }
            }
            if (sym) {
                memcpy(&g_muTensorDescriptorEncode, &sym, sizeof(g_muTensorDescriptorEncode));
            }
        }
        pthread_mutex_unlock(&g_lock);
    }
    if (!g_muTensorDescriptorEncode) return -1021;
    uint8_t buf[128];
    memset(buf, 0, sizeof(buf));
    uintptr_t addr = (uintptr_t)buf;
    size_t off = (64u - (addr & 63u)) & 63u;
    uint64_t dim[1] = { num_elems };
    uint64_t str[1] = { 4u };
    MUresult rc = g_muTensorDescriptorEncode(
        (void*)(buf + off), 8, 1u, (void*)dev_ptr, dim, str, 0, 0u
    );
    if (rc != 0) return (int)rc;
    memcpy(out64, buf + off, 64u);
    return 0;
}

int dpa4c_musa_lms_caps(void) {
    CtxSlot* slot = NULL;
    if (ensure_ctx_slot(&slot) != 0 || slot == NULL) {
        return 0;
    }
    int ok32 = (slot->lms32_ok[0] && slot->lms32_ok[1]) ? 1 : 0;
    int ok64 = (slot->lms64_ok[0] && slot->lms64_ok[1]) ? 2 : 0;
    return ok32 | ok64;
}

const char* dpa4c_musa_last_error(void) {
    return g_last_err;
}

static int read_image(const char* mubin_path, unsigned char** image, int optional) {
    FILE* fp = fopen(mubin_path, "rb");
    if (fp == NULL) {
        if (optional && errno == ENOENT) return 0;
        set_err("Unable to open mubin file: %.400s", mubin_path);
        return -1012;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        set_err("fseek failed on mubin file: %.400s", mubin_path);
        return -1013;
    }
    long fsz = ftell(fp);
    if (fsz <= 64 || fsz > (64L * 1024L * 1024L)) {
        fclose(fp);
        set_err("Invalid mubin file size (%ld bytes): %.400s", fsz, mubin_path);
        return -1014;
    }
    rewind(fp);

    unsigned char* buf = (unsigned char*)malloc((size_t)fsz);
    if (buf == NULL) {
        fclose(fp);
        set_err("malloc(%ld) failed reading mubin", fsz);
        return -1015;
    }
    size_t nread = fread(buf, 1, (size_t)fsz, fp);
    fclose(fp);
    if (nread != (size_t)fsz) {
        free(buf);
        set_err("Short read (%zu / %ld) on mubin file: %.400s", nread, fsz, mubin_path);
        return -1016;
    }
    if (!(buf[0] == 0x7f && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F')) {
        free(buf);
        set_err("mubin file is not an ELF binary: %.400s", mubin_path);
        return -1017;
    }

    *image = buf;
    return 0;
}

static int read_companion(const char* base, unsigned char** image) {
    const char* enabled = getenv("DPA4C_V7");
    if (enabled && strcmp(enabled, "0") == 0) return 0;
    const char* path = getenv("DPA4C_V7_MUBIN_PATH");
    if (path && *path) {
        if (strlen(path) >= sizeof(g_v7_path)) goto too_long;
        strcpy(g_v7_path, path);
    } else {
        const char* slash = strrchr(base, '/');
        size_t prefix = slash ? (size_t)(slash + 1 - base) : 0;
        const char file[] = "dpa4c_v7_kernels.mubin";
        if (prefix + sizeof(file) > sizeof(g_v7_path)) goto too_long;
        memcpy(g_v7_path, base, prefix);
        memcpy(g_v7_path + prefix, file, sizeof(file));
    }
    // Match the Python loader when the C launcher is used directly.
    const char* required = getenv("DPA4C_REQUIRE_V7");
    const char* cache = getenv("TRITON_CACHE_FILES");
    int mandatory = (enabled && strcmp(enabled, "1") == 0) ||
                    (required && strcmp(required, "1") == 0) ||
                    (cache && strcmp(cache, "0") == 0);
    return read_image(g_v7_path, image, !mandatory);
too_long:
    set_err("V7 mubin path too long");
    return -1011;
}

int dpa4c_musa_init(const char* mubin_path, const char* libmusa_hint) {
    if (mubin_path == NULL || mubin_path[0] == '\0') {
        set_err("mubin_path is empty");
        return -1010;
    }
    if (strlen(mubin_path) >= sizeof(g_mubin_path)) {
        set_err("mubin_path exceeds %zu bytes", sizeof(g_mubin_path));
        return -1011;
    }

    pthread_mutex_lock(&g_lock);
    int rc = resolve_libmusa_locked(libmusa_hint);
    if (rc != 0) {
        pthread_mutex_unlock(&g_lock);
        return rc;
    }

    if (g_mubin_bytes != NULL && strcmp(g_mubin_path, mubin_path) == 0) {
        pthread_mutex_unlock(&g_lock);
        return 0;
    }
    if (g_mubin_bytes != NULL && g_num_slots > 0) {
        set_err("Cannot replace loaded mubin while %d MUSA context(s) are active", g_num_slots);
        pthread_mutex_unlock(&g_lock);
        return -1018;
    }

    unsigned char *buf = NULL, *v7 = NULL;
    rc = read_image(mubin_path, &buf, 0);
    if (!rc) rc = read_companion(mubin_path, &v7);
    if (rc) {
        free(buf);
        pthread_mutex_unlock(&g_lock);
        return rc;
    }
    free(g_v7_bytes);
    g_v7_bytes = v7;
    free(g_mubin_bytes);
    g_mubin_bytes = buf;
    strncpy(g_mubin_path, mubin_path, sizeof(g_mubin_path) - 1);
    g_mubin_path[sizeof(g_mubin_path) - 1] = '\0';
    __atomic_store_n(&g_num_slots, 0, __ATOMIC_RELEASE);
    g_last_err[0] = '\0';

    pthread_mutex_unlock(&g_lock);
    return 0;
}

int dpa4c_musa_v7_loaded(void) {
    CtxSlot* slot = NULL;
    return ensure_ctx_slot(&slot) == 0 && slot->v7_mod != NULL;
}

int dpa4c_musa_ensure_loaded(void) {
    CtxSlot* slot = NULL;
    return ensure_ctx_slot(&slot);
}

// ---------------------------------------------------------------------------
// Public C ABI Kernel Launchers (100% MUSAGraph-capturable)
// ---------------------------------------------------------------------------

static int launch_v7(const CtxSlot* slot, int idx, unsigned grid, unsigned block,
                     MUstream stream, void** args) {
    int rc = g_muLaunchKernel(slot->v7[idx], grid, 1, 1, block, 1, 1, 0, stream, args, NULL);
    if (rc) set_err("muLaunchKernel(%s) failed (rc=%d)", kV7Names[idx], rc);
    return rc;
}

static int is_v7_k12(int mode) {
    return mode == V7_SN6 || mode == V7_K12_WAVE32 || mode == V7_K12_REGD ||
           mode == V7_K12_NS12 || mode == V7_K12_A08_REGD ||
           mode == V7_K12_OWNER_NS6_B2 || mode == V7_K12_OWNER4_B4;
}

// Host-only bindings. The driver copies the selected arguments into each
// graph node. status points at {rebuild_flag, nb_err, slot_err, dyn_gate}.
typedef struct {
    void *atype, *nbr, *cnt, *shifts, *desc, *x_ref, *vel, *force;
    void *mass, *inv_mass, *sqrt_invm, *perm, *ke_accum, *params, *seed;
    void *rng_state, *status, *tape, *nbr_slot, *in_cnt, *local, *mail, *mail_ovf;
    void* nbr_fast;
    const char* front_symbol;
    int n, t, cap, ns, mode, capacity;
    float fb3, mean0, meanp;
    int edge16_k3;
    int w2_flags;
    const char *w2_k3, *w2_gather;
    void *x0, *x1;
} Dpa4cV10MD;
_Static_assert(sizeof(Dpa4cV10MD) == 280, "v10 graph bindings");

enum FrontPath { FRONT_DIRECTED, FRONT_TAPED, FRONT_OWNED };

static int pack_tj(int ns, int t) {
    return ns <= 32 && t <= 4;
}

enum { W2_E16 = 1, W2_K3_CTAPACK = 2, W2_STIER_SN6 = 4, W2_STIER_A01S = 8, W15_P95 = 16, W15_CHUNK = 32, W2_STIER_UBER = 64, W2_V18_X6 = 128, W2_V19_STIER = 256, W2_V19_LTIER = 512 };

static inline int use_v18_ltier(int N, int T, int CAP, int NS, const Dpa4cV7Ptrs* v7) {
    const int max_cap = (T <= 2) ? 160 : 192;
    return (v7 && (v7->v18_flags & 1ull) &&
            N > 4096 && N <= 16384 && T >= 1 && T <= 3 &&
            CAP >= 1 && CAP <= max_cap && NS >= 1 && NS <= 32 &&
            v7->spline_tab && (T <= 2 || v7->pkt9k_tab) &&
            v7->sq_tme_desc && v7->sq_scales && v7->sq_bias &&
            v7->geom16 && v7->act_cnt && v7->red && v7->g_red && v7->atom_e &&
            v7->err && v7->a1 && v7->a2 && v7->wp2 && v7->b0_type && v7->out_bias &&
            v7->scale && v7->shift) ? 1 : 0;
}

static inline int use_v19_ltier(int N, int T, int CAP, int NS, const Dpa4cV7Ptrs* v7) {
    return (v7 && (v7->v18_flags & 1ull) && (v7->v18_flags & 16ull) &&
            N > 4096 && N <= 16384 && T >= 1 && T <= 3 &&
            CAP >= 1 && CAP <= 160 && NS >= 1 && NS <= 32 &&
            v7->cub_e42k_s16 &&
            v7->sq_tme_desc && v7->sq_scales && v7->sq_bias &&
            v7->geom16 && v7->act_cnt && v7->red && v7->g_red && v7->atom_e &&
            v7->err && v7->a1 && v7->a2 && v7->wp2 && v7->b0_type && v7->out_bias &&
            v7->scale && v7->shift) ? 1 : 0;
}

// Select one compatible front/back pair before graph capture. Keep the
// original mailbox overflow ABI and wider or unpacked rows intact.
static int ltier_flags(const Dpa4cV10MD* m) {
    if (!m || !m->mail || m->mail_ovf || !pack_tj(m->ns, m->t) || m->cap > 160 ||
        m->mode != V7_S1_STEP1 || m->n <= 4096 || m->n > 16384 || m->t > 3)
        return 0;
    return m->w2_flags & (W2_E16 | W2_K3_CTAPACK);
}

static int v18_g06_enabled(void) {
    const char* e = getenv("DPA4C_V18_G06");
    return !e || e[0] != '0';
}

static int v18_g06m_enabled(void) {
    const char* e = getenv("DPA4C_V18_G06M");
    return !e || e[0] != '0';
}

static int launch_v7_front(
    const CtxSlot* slot, Dpa4cV7Ptrs* p, const double* X, const int32_t* ATYPE,
    const int32_t* NBR, const int32_t* CNT, const double* SHIFTS, const uint64_t* DESC,
    float fb3, float mean0, float meanp, int N, int T, int CAP, int NS,
    int mode, int jet, int do_e, MUstream stream, Dpa4cV10MD* md, int allow_v18, int* wrote_geom16
) {
    *wrote_geom16 = 0;
    enum FrontPath path = !md ? FRONT_DIRECTED : md->mail ? FRONT_OWNED : FRONT_TAPED;
    if (md) md->front_symbol = NULL;
    int w22 = path == FRONT_TAPED && !do_e && NS >= 1 && NS <= 1024;
    // A padded shift table can have more entries than a packed 10-bit sid
    // can address. Keep those taped calls on the banked front.
    if (path == FRONT_TAPED && (mode == V7_RO8 || mode == V7_K12_OWNER4_B4) && NS > 1024)
        NS = 1024;
    if (!slot->v7_mod || !is_jet_fast_bounded(N, T, CAP, NS) || (!p->err && !is_v7_k12(mode)) ||
        jet != ((mode == V7_SN6 || mode == V7_K12_NS12) ? 12 : 20)) {
        set_err("Invalid v7 spline launch (mode=%d, jet=%d, N=%d, T=%d, CAP=%d, NS=%d)",
                mode, jet, N, T, CAP, NS);
        return -1021;
    }
    // :v19 G06-L (N in (2560, 4096], T<=2, CAP<=64, NS<=1024): 3L AY64 K1 + 54-CTA 768T fp16x6 SQMMA S1 + AY96 s16 K3
    // Runtime eflag guarantees exact 0-bit force invariance (dw_e0e1==0) across MD (do_e=0) & audit/short_nve/predict (do_e=1)!
    if (allow_v18 && v18_g06_enabled() && mode == V7_RO8 &&
        N > 2560 && N <= 4096 && T <= 2 && CAP <= 64 && NS >= 1 && NS <= 1024 &&
        p->red && p->geom16 && p->spline_tab && p->pkt9k_tab &&
        p->sq_tme_desc && p->sq_bias && p->sq_scales) {
        void* v18_g06l_k1_args[] = {
            &X, &ATYPE, &NBR, &CNT, &SHIFTS, &DESC, &p->err, &p->spline_tab,
            &N, &T, &CAP, &NS
        };
        int rc = launch_v7(slot, V18_G06L_K1_P1RSQ_CUB, (unsigned)((N + 3) / 4), 128u, stream, v18_g06l_k1_args);
        if (rc) return rc;
        int eflag = !!do_e;
        void* v18_g06l_s1_args[] = {
            &ATYPE, &DESC, &p->sq_tme_desc, &p->sq_bias, &p->sq_scales,
            &fb3, &mean0, &meanp, &N, &T, &eflag
        };
        rc = launch_v7(slot, V18_G06L_S1_48W_RT, (unsigned)((N + 63) / 64), 768u, stream, v18_g06l_s1_args);
        if (!rc) {
            *wrote_geom16 = 2;
            if (md) md->front_symbol = kV7Names[V18_G06L_S1_48W_RT];
        }
        return rc;
    }
    // :v19 G06-M (N in (640, 1280], T<=2, CAP<=64, NS<=1024): 2L 54-CTA 512T Mega-Fused fp16x6 SQMMA 1b + AY96 o16 K3
    // Default ON under DPA4C_V18_G06=1 (DPA4C_V18_G06=0 or DPA4C_V18_G06M=0 -> exact :v17 fallback), dw_e0e1==0!
    if (allow_v18 && v18_g06_enabled() && v18_g06m_enabled() && mode == V7_K12_OWNER_NS6_B2 &&
        N > 640 && N <= 1280 && T <= 2 && CAP <= 64 && NS >= 1 && NS <= 1024 &&
        p->geom16 && p->spline_tab && p->sq_tme_desc && p->sq_bias && p->sq_scales) {
        int idx = V18_G06M_K12_SQ54_1B_E0 + !!do_e;
        void* v18_g06m_sq_args[] = {
            &X, &ATYPE, &NBR, &CNT, &SHIFTS, &DESC, &p->err, &p->spline_tab,
            &p->sq_tme_desc, &p->sq_bias, &p->sq_scales,
            &fb3, &mean0, &meanp, &N, &T, &CAP, &NS
        };
        int rc = launch_v7(slot, idx, (unsigned)((N + 15) / 16), 512u, stream, v18_g06m_sq_args);
        if (!rc) {
            *wrote_geom16 = 3;
            if (md) md->front_symbol = kV7Names[idx];
        }
        return rc;
    }
    // :v19 M-tier (A01-M / A08-M, N in (1280, 2240], T<=3, CAP<=(T<=2?128:160)):
    // 3L AY K1(ce42) + 2-Buf 768T fp16x6 SQMMA S1 (runtime eflag, dw_e0e1==0) + AY 4a/32L K3(ce42).
    if (allow_v18 && (p->v18_flags & 32ull) && mode == V7_K12_OWNER4_B4 &&
        N > 1280 && N <= 2240 && T >= 1 && T <= 3 &&
        CAP >= 1 && CAP <= ((T <= 2) ? 128 : 160) && NS >= 1 && NS <= 1024 &&
        p->cub_e42k_s16 && p->geom16 && p->act_cnt && p->red && p->g_red &&
        p->atom_e && p->err && p->a1 && p->a2 && p->wp2 && p->b0_type &&
        p->out_bias && p->scale && p->shift &&
        p->sq_tme_desc && p->sq_bias && p->sq_scales) {
        const int typed = (md && md->nbr_fast && md->nbr_fast != NBR) ? 1 : 0;
        const int32_t* nbr_in = typed ? (const int32_t*)md->nbr_fast : NBR;
        int k1_idx = typed
            ? ((T <= 2) ? V19_M_K1_CE42_TYPED_T2 : V19_M_K1_CE42_TYPED_T3)
            : ((T <= 2) ? V19_M_K1_CE42_UNTYPED_T2 : V19_M_K1_CE42_UNTYPED_T3);
        void* v19_mk1_args[] = {
            &X, &ATYPE, &nbr_in, &CNT, &SHIFTS, &p->scale, &p->shift,
            &p->cub_e42k_s16, &p->act_cnt, &p->red, &p->err, &p->geom16,
            &N, &T, &CAP, &NS
        };
        int rc = launch_v7(slot, k1_idx, (unsigned)((N + 3) / 4), 128u, stream, v19_mk1_args);
        if (rc) return rc;
        int atom_off = 0, atom_end = N, eflag = !!do_e;
        void* v19_ms1_args[] = {
            &ATYPE, &p->b0_type, &p->sq_bias, &p->sq_tme_desc, &p->sq_scales,
            &p->out_bias, &p->atom_e, &p->a1, &p->a2, &p->wp2, &p->red, &p->g_red,
            &fb3, &mean0, &meanp, &atom_off, &atom_end, &N, &T, &eflag
        };
        rc = launch_v7(slot, V19_M_S1_48W_2B_RT, (unsigned)((N + 63) / 64), 768u, stream, v19_ms1_args);
        if (!rc) {
            *wrote_geom16 = 5;
            if (md) md->front_symbol = kV7Names[V19_M_S1_48W_2B_RT];
        }
        return rc;
    }
    if (mode == V7_SN6) {
        void* sn6_args[] = {
            &X, &ATYPE, &NBR, &CNT, &SHIFTS, &DESC, &p->err,
            &fb3, &mean0, &meanp, &N, &T, &CAP, &NS
        };
        // Only the taped force path uses the cooperative forward readout.
        if (path == FRONT_TAPED && !do_e) {
            if ((md->w2_flags & W2_STIER_SN6) && p->geom16 && T <= 4 && N <= 384 && CAP <= 160 &&
                NS >= 1 && NS <= 1024) {
                int idx = CAP <= 128 ? V12_K12_SN6_768T_P8_B3_K1P2_FWD3_E0 : V12_K12_SN6_768T_P8_B3_WPRE_FWD3_E0;
                int rc = launch_v7(slot, idx, (unsigned)((N + 2) / 3), 768, stream, sn6_args);
                if (!rc) {
                    *wrote_geom16 = 1;
                    md->front_symbol = kV7Names[idx];
                }
                return rc;
            }
            int idx = N <= 224 ? V10_K12_SN6_RO3W_FWD3_E0 : V10_K12_SN6_P2_FWD3_E0;
            // RO3W stages two edge warps, P2 stages four. Keep explicit mode
            // overrides above the SN6 size range on the frozen front.
            int packed = p->geom16 && T <= 4 && N <= 384 && CAP <= (N <= 224 ? 64 : 128);
            if (packed)
                idx = N <= 224 ? V11_K12_SN6_RO3W_FWD3_EDGE16_E0 : V11_K12_SN6_P2_FWD3_EDGE16_E0;
            int rc = launch_v7(slot, idx, N, 192, stream, sn6_args);
            if (!rc) {
                *wrote_geom16 = packed;
                md->front_symbol = kV7Names[idx];
            }
            return rc;
        }
        return launch_v7(slot, (N <= 224 ? V10_K12_SN6_RO3W_E0 : V7_SN6_E0) + !!do_e, N, 192, stream, sn6_args);
    }

    unsigned grid = (N + 3) / 4;
    // The small E2C back consumes ACT_NBR even under an explicit owner4 override.
    int edge16 = w22 && p->geom16 && N > 1280;
    int fuse_p2 = w22 && mode == V7_RO8 && N > 2560 && N <= 3584 && T <= 2 && CAP <= 64;
    if (fuse_p2 || is_v7_k12(mode)) {
        void* fused_args[] = {
            &X, &ATYPE, &NBR, &CNT, &SHIFTS, &DESC, &p->err, &p->scale, &p->shift, &p->pairs,
            &p->fw0_pk4, &p->fw1_pk4, &p->fw2_pk4, &p->fw2_t_pk4, &p->fw1_t_pk4, &p->fw0_t64_pk4,
            &fb3, &mean0, &meanp, &N, &T, &CAP, &NS
        };
        if (fuse_p2) {
            int has_o4_wsk4 = (p->fw0_o4_wsk4 && p->fw1_o4_wsk4 && p->fw2_o4_wsk4 &&
                               p->fw2_t_o4_wsk4 && p->fw1_t_o4_wsk4 && p->fw0_t64_o4_wsk4);
            int use_o8_wsk4 = edge16 && has_o4_wsk4;
            int idx = use_o8_wsk4 ? V12_G06L_K12_P2_EDGE16_ROBWDV2_E0 : V10_G06L_K12_P2_E0;
            if (use_o8_wsk4) {
                fused_args[10] = &p->fw0_o4_wsk4;
                fused_args[11] = &p->fw1_o4_wsk4;
                fused_args[12] = &p->fw2_o4_wsk4;
                fused_args[13] = &p->fw2_t_o4_wsk4;
                fused_args[14] = &p->fw1_t_o4_wsk4;
                fused_args[15] = &p->fw0_t64_o4_wsk4;
            }
            *wrote_geom16 = use_o8_wsk4;
            md->front_symbol = kV7Names[idx];
            return launch_v7(slot, idx, (N + 7) / 8, 128, stream, fused_args);
        }
        if (mode == V7_K12_NS12 || mode == V7_K12_OWNER_NS6_B2) {
            int ns12 = mode == V7_K12_NS12;
            int bounded = T <= 4 && CAP <= (ns12 ? 160 : 64);
            int taped = path == FRONT_TAPED && !do_e;
            int packed = taped && bounded && p->geom16;
            int idx, threads;
            if (ns12) {
                if (packed && md && (md->w2_flags & W2_STIER_A01S) && (md->w2_flags & W2_V19_STIER) &&
                    NS >= 1 && NS <= 1024 && N <= 16384 &&
                    p->spline_tab && p->cub_e42k_s16 && p->sq_tme_desc && p->sq_bias && p->sq_scales) {
                    void* v19_sq_args[] = {
                        &X, &ATYPE, &NBR, &CNT, &SHIFTS, &DESC, &p->err, &p->spline_tab,
                        &p->sq_tme_desc, &p->sq_bias, &p->sq_scales,
                        &fb3, &mean0, &meanp, &N, &T, &CAP, &NS
                    };
                    int sq_idx = V19_STIER_A1S_SQ48_CUB_E0;
                    int rc = launch_v7(slot, sq_idx, (unsigned)((N + 11) / 12), 768u, stream, v19_sq_args);
                    if (!rc) {
                        *wrote_geom16 = 4;
                        md->front_symbol = kV7Names[sq_idx];
                    }
                    return rc;
                }
                if (packed && p->fw0_ns12_wsk && p->fw1_ns12_wsk && p->fw2_ns12_wsk &&
                    p->fw2_t_ns12_wsk && p->fw1_t_ns12_wsk && p->fw0_t64_ns12_wsk) {
                    fused_args[10] = &p->fw0_ns12_wsk;
                    fused_args[11] = &p->fw1_ns12_wsk;
                    fused_args[12] = &p->fw2_ns12_wsk;
                    fused_args[13] = &p->fw2_t_ns12_wsk;
                    fused_args[14] = &p->fw1_t_ns12_wsk;
                    fused_args[15] = &p->fw0_t64_ns12_wsk;
                    idx = (md && (md->w2_flags & W2_STIER_A01S))
                          ? V12_K12_A01S_NS12_PAIR10_E0
                          : V11_K12_A01S_NS12_WSK_E0;
                } else {
                    idx = packed ? V11_K12_NS12_RO3W_EDGE16_E0 :
                          (taped || bounded) ? V10_K12_NS12_RO3W_E0 : V7_K12_NS12_E0;
                }
                threads = 384;
            } else if (bounded) {
                const int has_o4_wsk4 = p->fw0_o4_wsk4 && p->fw1_o4_wsk4 && p->fw2_o4_wsk4 &&
                                        p->fw2_t_o4_wsk4 && p->fw1_t_o4_wsk4 && p->fw0_t64_o4_wsk4;
                if (packed && has_o4_wsk4) {
                    fused_args[10] = &p->fw0_o4_wsk4;
                    fused_args[11] = &p->fw1_o4_wsk4;
                    fused_args[12] = &p->fw2_o4_wsk4;
                    fused_args[13] = &p->fw2_t_o4_wsk4;
                    fused_args[14] = &p->fw1_t_o4_wsk4;
                    fused_args[15] = &p->fw0_t64_o4_wsk4;
                    idx = V12_K12_OWNER_NS6_S32_ROBWDV2_EDGE16_E0;
                    threads = 128;
                } else {
                    packed = 0;
                    idx = V10_K12_OWNER_NS6_S32_RO3W_E0;
                    threads = 192;
                }
                grid = (N + 1) / 2;
            } else {
                // Frozen S32 also has only two edge warps and 32 FiLM columns per row.
                idx = V7_K12_WAVE32_E0;
                threads = 128;
            }
            int rc = launch_v7(slot, idx + !!do_e, grid, threads, stream, fused_args);
            if (!rc && taped) {
                *wrote_geom16 = packed;
                md->front_symbol = kV7Names[idx];
            }
            return rc;
        }
        if (mode == V7_K12_OWNER4_B4 && T <= 4 &&
            p->fw0_own4_pk4 && p->fw1_own4_pk4 && p->fw2_own4_pk4 &&
            p->fw2_t_own4_pk4 && p->fw1_t_own4_pk4 && p->fw0_t64_own4_pk4) {
            fused_args[10] = &p->fw0_own4_pk4;
            fused_args[11] = &p->fw1_own4_pk4;
            fused_args[12] = &p->fw2_own4_pk4;
            fused_args[13] = &p->fw2_t_own4_pk4;
            fused_args[14] = &p->fw1_t_own4_pk4;
            fused_args[15] = &p->fw0_t64_own4_pk4;
            const int has_o4_wsk4 = p->fw0_o4_wsk4 && p->fw1_o4_wsk4 && p->fw2_o4_wsk4 &&
                                    p->fw2_t_o4_wsk4 && p->fw1_t_o4_wsk4 && p->fw0_t64_o4_wsk4;
            // Only a verified typed sidecar opts into the extended range.
            // Preserve the original two-species readout and matching K3.
            const int lift = w22 && N > 2016 && N <= 2240 && md->nbr_fast && md->nbr_fast != NBR;
            if (lift && edge16 && T <= 2 && CAP <= 192) {
                int idx = CAP <= 128 ? V11_K12_O4_WARP9_EDGE16_C128_TYPED_T2_E0 :
                                       V11_K12_O4_WARP9_EDGE16_C192_TYPED_T2_E0;
                if (CAP <= 128 && has_o4_wsk4) {
                    fused_args[10] = &p->fw0_o4_wsk4;
                    fused_args[11] = &p->fw1_o4_wsk4;
                    fused_args[12] = &p->fw2_o4_wsk4;
                    fused_args[13] = &p->fw2_t_o4_wsk4;
                    fused_args[14] = &p->fw1_t_o4_wsk4;
                    fused_args[15] = &p->fw0_t64_o4_wsk4;
                    idx = V12_K12_O4_WSK4_EDGE16_C128_TYPED_T2_RO2_E0;
                }
                fused_args[2] = &md->nbr_fast;
                *wrote_geom16 = 1;
                md->front_symbol = kV7Names[idx];
                return launch_v7(slot, idx, grid, 128, stream, fused_args);
            }
            if (w22 && (N <= 2016 || lift) && T <= 3 && CAP <= (edge16 ? 192 : 160)) {
                const int typed = md->nbr_fast && md->nbr_fast != NBR;
                if (typed) fused_args[2] = &md->nbr_fast;
                int idx;
                if (edge16 && has_o4_wsk4) {
                    fused_args[10] = &p->fw0_o4_wsk4;
                    fused_args[11] = &p->fw1_o4_wsk4;
                    fused_args[12] = &p->fw2_o4_wsk4;
                    fused_args[13] = &p->fw2_t_o4_wsk4;
                    fused_args[14] = &p->fw1_t_o4_wsk4;
                    fused_args[15] = &p->fw0_t64_o4_wsk4;
                    idx = CAP <= 160
                          ? (typed ? V12_K12_O4_WSK4_EDGE16_C160_TYPED_A01M_RO2_E0
                                   : V12_K12_O4_WSK4_EDGE16_C160_A01M_RO2_E0)
                          : (typed ? V12_K12_O4_WSK4_EDGE16_C192_TYPED_A01M_RO2_E0
                                   : V12_K12_O4_WSK4_EDGE16_C192_A01M_RO2_E0);
                } else if (typed) {
                    idx = CAP > 160 ? V11_K12_O4_WARP9_EDGE16_C192_TYPED_A01M_E0 :
                          edge16 ? V11_K12_O4_WARP9_EDGE16_TYPED_A01M_E0 : V10_K12_O4_WARP9_TYPED_A01M_E0;
                } else {
                    idx = CAP > 160 ? V11_K12_O4_WARP9_EDGE16_C192_A01M_E0 :
                          edge16 ? V11_K12_O4_WARP9_EDGE16_A01M_E0 : V10_K12_O4_WARP9_A01M_E0;
                }
                *wrote_geom16 = edge16;
                md->front_symbol = kV7Names[idx];
                return launch_v7(slot, idx, grid, 128, stream, fused_args);
            }
            // Keep the 128-row tile within its bound. Wider rows use a separate
            // two-species instantiation and the matching C192 T2 kick.
            if (edge16 && N > 2016 && T <= 2 && CAP > 128 && CAP <= 192) {
                int idx = V11_K12_O4_WARP9_EDGE16_C192_A08M_E0;
                *wrote_geom16 = 1;
                md->front_symbol = kV7Names[idx];
                return launch_v7(slot, idx, grid, 128, stream, fused_args);
            }
            if (w22 && N > 2016 && T <= 2 && CAP <= 128) {
                *wrote_geom16 = edge16 && N <= 2240;
                int idx = *wrote_geom16 ? V11_K12_O4_WARP9_EDGE16_A08M_E0 : V10_K12_O4_WARP9_A08M_E0;
                if (*wrote_geom16 && has_o4_wsk4) {
                    fused_args[10] = &p->fw0_o4_wsk4;
                    fused_args[11] = &p->fw1_o4_wsk4;
                    fused_args[12] = &p->fw2_o4_wsk4;
                    fused_args[13] = &p->fw2_t_o4_wsk4;
                    fused_args[14] = &p->fw1_t_o4_wsk4;
                    fused_args[15] = &p->fw0_t64_o4_wsk4;
                    idx = V12_K12_O4_WSK4_EDGE16_C128_A08M_RO2_E0;
                }
                md->front_symbol = kV7Names[idx];
                return launch_v7(slot, idx, grid, 128, stream, fused_args);
            }
            // The wave32 readout fits 504 CTAs. Keep the 560-CTA owner above that cliff.
            if (N <= 2016)
                return launch_v7(slot, V10_K12_OWNER4_WAVE32_RO_E0 + !!do_e, grid, 128, stream, fused_args);
            if (w22 && !p->geom16 && T <= 2 && CAP > 128 && CAP <= 192)
                md->front_symbol = kV7Names[V7_K12_OWNER4_B4_E0];
            return launch_v7(slot, V7_K12_OWNER4_B4_E0 + !!do_e, grid, 128, stream, fused_args);
        }
        if (mode == V7_K12_A08_REGD) {
            // A08 stages eight FiLM channels per species in 32 columns.
            int idx = (T <= 4) ? V7_K12_A08_REGD_E0 : V7_K12_REGD_E0;
            return launch_v7(slot, idx + !!do_e, grid, 128, stream, fused_args);
        }
        int idx = mode == V7_K12_WAVE32 ? V7_K12_WAVE32_E0 : V7_K12_REGD_E0;
        return launch_v7(slot, idx + !!do_e, grid, 128, stream, fused_args);
    }

    int k2;
    switch (mode) {
        case V7_KPART_U2:   k2 = V7_U2_E0; break;
        case V7_KPART_REGD: k2 = V7_REGD_E0; break;
        case V7_RO8:        k2 = V7_ID_E0; break;
        case V7_RO8_PD0:    k2 = V7_PD0_E0; break;
        case V7_S1_128:     k2 = V7_S1_128_E0; break;
        case V7_S1_OPT:     k2 = V7_S1_REPL_E0; break;
        case V7_S1_STEP1:   k2 = V7_S1_STEP1_E0 + !!do_e; break;
        default: set_err("Unknown v7 K2 mode %d", mode); return -1021;
    }
    int rc;
    // Keep N<=1024 (A01-S=576) on legacy K1; route N>1024 (incl. G06-L=3456) to v7 K1.
    if (N > 1024) {
        // The compact producer stages two species, the general one and K3 stage three.
        if (mode == V7_RO8 && N > 2560 && N <= 4096 && CAP <= 128 && T <= 2) {
            void* nogeom_args[] = {
                &X, &ATYPE, &NBR, &CNT, &SHIFTS, &p->scale, &p->shift, &p->pairs,
                &p->act_nbr, &p->act_cnt, &p->red, &p->err, &N, &T, &CAP, &NS
            };
            rc = launch_v7(slot, V10_K1_A08_NOGEOM, grid, 128, stream, nogeom_args);
        } else if (p->geom16 && T <= 3) {
            void* geom_args[] = {
                &X, &ATYPE, &NBR, &CNT, &SHIFTS, &p->scale, &p->shift, &p->pairs,
                &p->act_nbr, &p->act_cnt, &p->red, &p->err, &p->geom16, &N, &T, &CAP, &NS
            };
            int compact = CAP <= 128 && T <= 2;
            int idx = compact ? V7_A08_GEOM16 : V7_LOWREG_GEOM16;
            if (path == FRONT_OWNED) {
                if (md->mail_ovf) {
                    if (!pack_tj(NS, T)) idx = V11_K1_GENERAL_M192;
                    else if (compact) idx = V11_K1_COMPACT_M192_PACK;
                    else if (T <= 2 && CAP <= 192) idx = V11_K1_WIDE_M192_PACK;
                    else idx = V11_K1_GENERAL_M192_PACK;
                } else if (pack_tj(NS, T))
                    idx = compact ? V10_K1_A08_HALFGEOM_PACK : V10_K1_GEN_HALFGEOM_PACK;
                else
                    idx = compact ? V10_K1_A08_HALFGEOM : V10_K1_GEN_HALFGEOM;
            }
            const int flags = path == FRONT_OWNED ? ltier_flags(md) : 0;
            if (flags & W2_E16) {
                void* compact_args[] = {
                    &X, &ATYPE, &NBR, &CNT, &SHIFTS, &p->scale, &p->shift, &p->pairs,
                    &p->act_cnt, &p->red, &p->err, &p->geom16, &N, &T, &CAP, &NS
                };
                compact_args[7] = &p->spline_tab;
                idx = compact ? V12_K1_HALF_COMPACT_E16_SLINE_T2 : V12_K1_HALF_COMPACT_E16_SLINE_T3;
                rc = launch_v7(slot, idx, grid, 128, stream, compact_args);
            } else {
                rc = launch_v7(slot, idx, grid, 128, stream, geom_args);
            }
            if (path == FRONT_OWNED) md->front_symbol = kV7Names[idx];
            *wrote_geom16 = !rc && path != FRONT_TAPED;
        } else if (N <= 2560 && CAP > 128 && CAP <= 160) {
            void* reg8_args[] = {
                &X, &ATYPE, &NBR, &CNT, &SHIFTS, &p->act_nbr, &p->act_cnt, &p->red,
                &p->pairs, &p->scale, &p->shift, &p->err, &N, &T, &CAP, &NS
            };
            rc = launch_v7(slot, V7_REG8, grid, 128, stream, reg8_args);
        } else {
            void* lowreg_args[] = {
                &X, &ATYPE, &NBR, &CNT, &SHIFTS, &p->scale, &p->shift, &p->pairs,
                &p->act_nbr, &p->act_cnt, &p->red, &p->err, &N, &T, &CAP, &NS
            };
            rc = launch_v7(slot, CAP <= 128 ? V7_A08 : V7_LOWREG, grid, 128, stream, lowreg_args);
        }
    } else {
        rc = launch_k1_kernel(slot, X, ATYPE, NBR, CNT, NULL, SHIFTS, DESC, p->err,
                              mean0, meanp, N, T, CAP, NS, 128, 1, 1, 0, 0, 20, 1, stream, "");
    }
    if (rc) return rc;

    void* p1_args[] = {
        &ATYPE, &p->a1, &p->a2, &p->wp2, &p->b0_type, &p->fb1, &p->fb2, &p->fw3,
        &p->out_bias, &p->red, &p->g_red, &p->atom_e, &p->fw0_pk4, &p->fw1_pk4,
        &p->fw2_pk4, &p->fw2_t_pk4, &p->fw1_t_pk4, &p->fw0_t64_pk4,
        &fb3, &mean0, &meanp, &N, &T
    };
    if (mode == V7_S1_STEP1 && !do_e) {
        const char* env_3k = getenv("DPA4C_V17_S1_3K");
        int use_3k = (!env_3k || env_3k[0] != '0');
        if (use_3k && p->work_buf && p->fw0_pairk && p->fw1_pairk && p->fw2_pairk &&
            p->fw2_t_pairk && p->fw1_t_pairk && p->fw0_t64_pairk) {
            const int chunk_n = N < 16384 ? N : 16384;
            const size_t n_w8 = (size_t)((chunk_n + 7) / 8);
            const size_t n_w4 = (size_t)((chunk_n + 3) / 4);
            const size_t off_fp = ((n_w8 * 384u * 4u) + 63u) & ~(size_t)63u;
            const size_t off_gf = off_fp + (((n_w8 * 128u * 4u) + 63u) & ~(size_t)63u);
            const size_t off_rs = off_gf + (((n_w8 * 128u * 4u) + 63u) & ~(size_t)63u);
            float* d_chunk   = p->work_buf;
            float* feat_pair = p->work_buf + off_fp;
            float* g_feat    = p->work_buf + off_gf;
            float* ro_state  = p->work_buf + off_rs;
            for (int atom_off = 0; atom_off < N; atom_off += chunk_n) {
                int atom_end = atom_off + chunk_n;
                if (atom_end > N) atom_end = N;
                unsigned clen = (unsigned)(atom_end - atom_off);
                unsigned g128 = (clen + 15u) / 16u;
                unsigned b128 = (clen + 31u) / 32u;
                unsigned rem128 = b128 % 56u;
                unsigned eff128 = rem128 ? rem128 : 56u;
                int use_fit128 = (b128 >= 56u && b128 <= 616u && eff128 >= 28u);
                void* s1_ro_fwd_args[] = {
                    &p->a1, &p->a2, &p->wp2, &p->red, &feat_pair, &ro_state,
                    &mean0, &meanp, &atom_off, &atom_end, &N
                };
                rc = launch_v7(slot, V12_K2_S1_3K_RO_FWD_SAVE, g128, 128, stream, s1_ro_fwd_args);
                if (rc) return rc;
                void* s1_fit_args[] = {
                    &ATYPE, &p->b0_type, &p->fb1, &p->fb2, &p->fw3,
                    &feat_pair, &g_feat, &d_chunk,
                    &p->fw0_pairk, &p->fw1_pairk, &p->fw2_pairk,
                    &p->fw2_t_pairk, &p->fw1_t_pairk, &p->fw0_t64_pairk,
                    &atom_off, &atom_end, &N, &T
                };
                rc = launch_v7(slot, use_fit128 ? V12_K2_S1_3K_FIT_Q6_128T : V12_K2_S1_3K_FIT_Q6_64T,
                               use_fit128 ? b128 : g128, use_fit128 ? 128 : 64, stream, s1_fit_args);
                if (rc) return rc;
                void* s1_ro_bwd_args[] = {
                    &p->a1, &p->a2, &p->wp2, &p->red, &g_feat, &ro_state,
                    &p->g_red, &atom_off, &atom_end, &N
                };
                rc = launch_v7(slot, V12_K2_S1_3K_RO_BWD_LOAD, g128, 128, stream, s1_ro_bwd_args);
                if (rc) return rc;
            }
            return 0;
        }
        return launch_v7(slot, V12_K2_S1_ROBWDV2_64T_E0, (unsigned)(N + 7) / 8, 64, stream, p1_args);
    }
    if (mode == V7_S1_STEP1 && N <= 16128 && p->work_buf) {
        // mp_31 rounds 19,472 B LMS up to 20 KiB. Stay within 56 x 9 CTAs.
        void* b8_args[] = {
            &ATYPE, &p->a1, &p->a2, &p->wp2, &p->b0_type, &p->fb1, &p->fb2, &p->fw3,
            &DESC, &p->red, &p->g_red, &p->work_buf, &p->fw0_pk4, &p->fw1_pk4,
            &p->fw2_pk4, &p->fw2_t_pk4, &p->fw1_t_pk4, &p->fw0_t64_pk4,
            &fb3, &mean0, &meanp, &N, &T
        };
        return launch_v7(slot, V11_K2_B8_RFIRST_SCOPE_E0 + !!do_e, (N + 31) / 32, 128, stream, b8_args);
    }
    if (mode == V7_S1_128 || mode == V7_S1_OPT || mode == V7_S1_STEP1) {
        unsigned blocks = (unsigned)(N + 15) / 16;
        // Above two waves of 504 CTAs the smaller live e1 schedule wins.
        if (do_e && mode != V7_S1_STEP1) k2 = mode == V7_S1_OPT && blocks > 1008 ? V7_S1_LIVE_E1 : V7_S1_128_E1;
        return launch_v7(slot, k2, blocks, 128, stream, p1_args);
    }
    // One wave on mp_31 fits 448 CTAs of eight atoms each.
    if (mode == V7_RO8 && N <= 3584)
        return launch_v7(slot, V10_K2_RO8_B4_KPART2_128T_E0 + !!do_e, (N + 7) / 8, 128, stream, p1_args);
    int split = (mode == V7_KPART_U2 || mode == V7_KPART_REGD);
    return launch_v7(slot, k2 + !!do_e, split ? grid : (unsigned)(N + 7) / 8,
                     split ? 128 : 64, stream, p1_args);
}

int dpa4c_musa_v11_nblist_triclinic_mask(
    const double* x, const double* shifts, const double* r_list_sq, int* nbr, int* cnt,
    int* err, const int* gate, const double* planes,
    int n, int ns, int zero_shift_id, int cap, MUstream stream
) {
    if (!x || !shifts || !r_list_sq || !nbr || !cnt || !err || !gate || !planes ||
        n < 1 || n > (INT32_MAX >> 10) || ns < 1 || ns > 1024 ||
        zero_shift_id < 0 || zero_shift_id >= ns || cap <= 0) {
        set_err("Invalid triclinic neighbor bindings");
        return -1034;
    }
    CtxSlot* slot;
    int rc = ensure_ctx_slot(&slot);
    if (rc) return rc;
    if (!slot->v7_mod) return -1021;
    void* mask_args[] = {
        &x, &shifts, &r_list_sq, &nbr, &cnt, &err, &gate, &planes, &n, &ns, &zero_shift_id, &cap
    };
    return launch_v7(slot, V11_MD_NBLIST_TRICLINIC_MASK, n, 128, stream, mask_args);
}

static int v10_slot(Dpa4cV10MD* m, CtxSlot** slot) {
    // Philox and standalone step21 have no compact-neighbor limit.
    // The K1/K2/K3 launch below still requires the bounded spline layout.
    if (!m || m->n <= 0 || m->capacity < 1 || m->capacity > 65535 ||
        3LL * m->capacity * ((m->n + 31LL) & ~31LL) > INT32_MAX ||
        !m->atype || !m->nbr || !m->cnt || !m->shifts || !m->desc || !m->x_ref || !m->vel ||
        !m->force || !m->mass || !m->inv_mass || !m->sqrt_invm || !m->perm || !m->ke_accum ||
        !m->params || !m->seed || !m->rng_state || !m->status || !m->tape ||
        ((uintptr_t)m->tape & 15) ||
        (m->mail_ovf && (!m->mail || m->mail == m->mail_ovf || ((uintptr_t)m->mail_ovf & 15))) ||
        (m->mail && (!is_jet_fast_bounded(m->n, m->t, m->cap, m->ns) ||
                     m->mode != V7_S1_STEP1 || m->n <= 4096 || m->t > 3 ||
                     !m->local || !m->nbr_slot || !m->in_cnt || ((uintptr_t)m->mail & 15)))) {
        set_err("Invalid v10 MD bindings");
        return -1034;
    }
    int rc = ensure_ctx_slot(slot);
    if (rc) return rc;
    if (!(*slot)->v7_mod) {
        set_err("Missing ABI 2710 companion");
        return -1021;
    }
    return 0;
}

int dpa4c_musa_v10_generate(Dpa4cV10MD* m, int steps, MUstream stream) {
    CtxSlot* slot;
    int rc = v10_slot(m, &slot);
    if (rc) return rc;
    if (steps < 1 || steps > m->capacity) {
        set_err("Invalid tape length %d", steps);
        return -1021;
    }
    int pitch = (m->n + 31) & ~31;
    void* gen_args[] = { &m->perm, &m->seed, &m->rng_state, &m->tape, &m->n, &pitch, &steps };
    rc = g_muLaunchKernel(slot->v7[V10_PHILOX_TILE32_GEN], (m->n + 127) / 128, steps, 1,
                          128, 1, 1, 0, stream, gen_args, NULL);
    if (rc) set_err("v10 Philox launch failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_v10_assign(Dpa4cV10MD* m, int gated, MUstream stream) {
    CtxSlot* slot;
    int rc = v10_slot(m, &slot);
    if (rc) return rc;
    if (!m->mail) {
        set_err("Owner slots require a half-edge workspace");
        return -1034;
    }
    int cap = 0, ns = gated ? -m->ns : m->ns;
    void* assign_args[] = {
        &m->nbr, &m->cnt, &m->nbr_slot, &m->in_cnt, &m->status, &m->n, &cap, &ns
    };
    void* assign_pack_args[] = {
        &m->nbr, &m->cnt, &m->nbr_slot, &m->in_cnt, &m->status, &m->atype, &m->n, &cap, &ns, &m->t
    };
    int pack = pack_tj(m->ns, m->t);
    int idx = pack ? V10_NB_ASSIGN_OWNER_SLOTS_PACK : V10_NB_ASSIGN_OWNER_SLOTS;
    if ((m->w2_flags & W2_V19_LTIER) && !m->mail_ovf &&
        m->n > 4096 && m->n <= 16384 && m->t >= 1 && m->t <= 3 &&
        m->cap >= 1 && m->cap <= 160 && m->ns >= 1 && m->ns <= 32) {
        pack = 1;
        idx = V19_ASSIGN160_ALL;
    } else if ((m->w2_flags & W2_V18_X6) && !m->mail_ovf &&
        m->n > 4096 && m->n <= 16384 && m->t >= 1 && m->t <= 3 &&
        m->cap >= 1 && m->cap <= ((m->t <= 2) ? 160 : 192) && m->ns >= 1 && m->ns <= 32) {
        pack = 1;
        idx = (m->t <= 2) ? V18_ASSIGN160_B2 : V18_ASSIGN160_B1;
    } else if (m->mail_ovf) {
        idx = pack ? V11_NB_ASSIGN_OWNER_SLOTS_M192_PACK : V11_NB_ASSIGN_OWNER_SLOTS_M192;
    }
    void** args = pack ? assign_pack_args : assign_args;
    rc = launch_v7(slot, idx, (m->n + 127) / 128, 128, stream, args);
    if (rc) return rc;
    cap = m->cap;
    return launch_v7(slot, idx, (m->n + 3) / 4, 128, stream, args);
}

// Eager preflight only. Reuse the production K1/K2 dispatch without
// launching any mailbox reader, integrator or tape generator.
int dpa4c_musa_w2_probe(Dpa4cV10MD* m, Dpa4cV7Ptrs* p, double* x, MUstream stream) {
    CtxSlot* slot;
    int rc = v10_slot(m, &slot), wrote;
    if (rc) return rc;
    if (!m->mail || m->mail_ovf || !p || !p->geom16 || !p->err || !x) {
        set_err("Invalid W2 probe bindings");
        return -1021;
    }
    return launch_v7_front(slot, p, x, m->atype, m->nbr_slot, m->cnt, m->shifts, m->desc,
                           m->fb3, m->mean0, m->meanp, m->n, m->t, m->cap, m->ns,
                           m->mode, 20, 0, stream, m, 0, &wrote);
}

// sub_step is the next noise row, or the one-past-end row for a final
// force export. The edge just evaluated always belongs to sub_step - 1.
int dpa4c_musa_v10_step(Dpa4cV10MD* m, Dpa4cV7Ptrs* p, double* x, double* x_out,
                        int sub_step, int steps, int final, int advance_steps, MUstream stream) {
    CtxSlot* slot;
    int rc = v10_slot(m, &slot);
    if (rc) return rc;
    int directed_final = final == 2 && !m->mail && !x_out && m->n <= 4096;
    if (((x_out || m->mail || directed_final) && (!p || !p->err)) ||
        !x || sub_step < 1 || sub_step > steps || steps > m->capacity ||
        final < 0 || final > 2 || (!final && sub_step == steps) || (final && !m->mail && !directed_final) ||
        (final == 2 ? (advance_steps < 1 || advance_steps > sub_step) : advance_steps != 0) ||
        (m->mail && (!p->geom16 || x_out)) ||
        (x_out && (x_out == x || m->n > 4096))) {
        set_err("Invalid v10 step %d/%d", sub_step, steps);
        return -1021;
    }
    int flags = directed_final ? 7 : final == 2 ? 11 : final == 1 ? 4 : 3;
    if (!x_out && !m->mail && !directed_final) {
        // The directed EFV call has already written the full FP64 force.
        void* s21_args[] = {
            &x, &m->x_ref, &m->vel, &m->force, &m->mass, &m->inv_mass, &m->sqrt_invm,
            &m->tape, &m->ke_accum, &m->params, &m->rng_state, &m->status, &m->n, &sub_step, &flags
        };
        return launch_v7(slot, V10_BAOAB_S21_TAPE, (m->n + 255) / 256, 256, stream, s21_args);
    }
    if ((m->w2_flags & W2_STIER_UBER) && m->x0 && (x_out || directed_final) && !m->mail) {
        if (!p->geom16 || !is_jet_fast_bounded(m->n, m->t, m->cap, m->ns) ||
            m->mode != V7_SN6 || m->n > 384 || m->cap > 64 || m->t > 4 || m->ns > 1024 ||
            !m->x1 || !p->pairs ||
            (x_out ? !((x == m->x0 && x_out == m->x1) || (x == m->x1 && x_out == m->x0))
                   : !(x == m->x0 || x == m->x1))) {
            set_err("Invalid S-tier Uber bindings");
            return -1021;
        }
        int idx = (m->w2_flags & W2_V19_STIER)
                  ? V19_STIER_G6S_UB_FAST8TE
                  : V12_UBER768_P8_B3_K1P4_FWD3_PACK_E0;
        unsigned grid = (unsigned)((m->n + 2) / 3);
        int phase = 0;
        void* nbr_or_force = m->nbr;
        const void* pairs_or_params = p->pairs;
        const double* shifts_or_ref = m->shifts;
        int* err_or_status = p->err;
        const int64_t* tape = directed_final ? (const int64_t*)m->rng_state : m->tape;
        if (directed_final) sub_step = advance_steps;
        void* uber_args[] = {
            &x, &m->atype, &nbr_or_force, &m->cnt, &shifts_or_ref, &m->desc, &err_or_status,
            &x_out, &m->vel, &m->mass, &m->inv_mass, &m->sqrt_invm, &m->ke_accum, &pairs_or_params, &tape,
            &m->n, &m->t, &m->cap, &m->ns, &m->mean0, &m->meanp, &phase, &sub_step, &flags
        };
        rc = launch_v7(slot, idx, grid, 768u, stream, uber_args);
        if (rc) return rc;
        phase = 1;
        nbr_or_force = m->force;
        pairs_or_params = m->params;
        shifts_or_ref = m->x_ref;
        err_or_status = m->status;
        m->front_symbol = kV7Names[idx];
        m->edge16_k3 = idx;
        m->w2_k3 = kV7Names[idx];
        return launch_v7(slot, idx, grid, 768u, stream, uber_args);
    }
    if ((m->w2_flags & W2_V18_X6) && m->mail && !m->mail_ovf && !x_out &&
        (use_v19_ltier(m->n, m->t, m->cap, m->ns, p) || use_v18_ltier(m->n, m->t, m->cap, m->ns, p)) &&
        p->v18_md_packet && p->v18_partial_ev) {
        const int use_v19 = ((m->w2_flags & W2_V19_LTIER) && use_v19_ltier(m->n, m->t, m->cap, m->ns, p)) ? 1 : 0;
        const int use_cub = (m->t <= 2);
        const void* rad_tab = use_v19 ? (const void*)p->cub_e42k_s16
                                      : (use_cub ? (const void*)p->spline_tab : (const void*)p->pkt9k_tab);
        int k1_idx = use_v19
            ? ((use_cub && m->cap <= 128) ? V19_K1_CE42_P1RSQ_T2 : V19_K1_CE42_P1RSQ_T3)
            : (use_cub ? V18_K1_CUB_RSQ_T2
                       : (m->cap <= 160 ? V18_K1_PKT_RSQ_T3 : V18_K1_PKT_RSQ_T3_C192));
        void* v18_k1_args[] = {
            &x, &m->atype, &m->nbr_slot, &m->cnt, &m->shifts, &p->scale, &p->shift,
            &rad_tab, &p->act_cnt, &p->red, &p->err, &p->geom16,
            &m->n, &m->t, &m->cap, &m->ns
        };
        rc = launch_v7(slot, k1_idx, (unsigned)((m->n + 3) / 4), 128u, stream, v18_k1_args);
        if (rc) return rc;
        int atom_off = 0, atom_end = m->n;
        void* v18_s1_args[] = {
            &m->atype, &p->b0_type, &p->sq_bias, &p->sq_tme_desc, &p->sq_scales,
            &p->out_bias, &p->atom_e, &p->a1, &p->a2, &p->wp2, &p->red, &p->g_red,
            &m->fb3, &m->mean0, &m->meanp, &atom_off, &atom_end, &m->n, &m->t
        };
        rc = launch_v7(slot, V18_S1_48W_NORED_E0, (unsigned)((m->n + 63) / 64), 768u, stream, v18_s1_args);
        if (rc) return rc;
        int k3_idx = use_v19 ? V19_K3_ARC8_CE42_R80_E0
                             : (use_cub ? V18_K3_PURE95_CUB_RSQ_E0 : V18_K3_PURE95_PKT_RSQ_E0);
        void* v18_k3_args[] = {
            &m->atype, &rad_tab, &p->act_cnt, &p->scale, &p->shift, &p->g_red,
            &p->geom16, &m->local, &m->mail, &p->err, &p->v18_md_packet,
            &p->atom_e, &p->v18_partial_ev, &m->n, &m->t, &m->cap
        };
        rc = launch_v7(slot, k3_idx, (unsigned)(use_v19 ? ((m->n + 7) / 8) : ((m->n + 15) / 16)), 128u, stream, v18_k3_args);
        if (rc) return rc;
        if (final == 2) sub_step = advance_steps;
        void* v18_k4_args[] = {
            &x, &m->x_ref, &m->vel, &m->force, &m->mass, &m->inv_mass, &m->sqrt_invm,
            &m->tape, &m->ke_accum, &m->params, &m->rng_state, &m->status,
            &m->local, &m->mail, &m->in_cnt, &p->v18_md_packet,
            &m->n, &sub_step, &flags
        };
        m->front_symbol = kV7Names[k1_idx];
        m->w2_k3 = kV7Names[k3_idx];
        m->w2_gather = kV7Names[V18_K4_BAOAB_MAIL4V4];
        return launch_v7(slot, V18_K4_BAOAB_MAIL4V4, (unsigned)((m->n + 63) / 64), 256u, stream, v18_k4_args);
    }
    int jet12 = m->mode == V7_SN6 || m->mode == V7_K12_NS12;
    int wrote_geom16;
    rc = launch_v7_front(slot, p, x, m->atype, m->mail ? m->nbr_slot : m->nbr, m->cnt,
                         m->shifts, m->desc, m->fb3, m->mean0, m->meanp, m->n, m->t, m->cap, m->ns,
                         m->mode, jet12 ? 12 : 20, 0, stream, m, 1, &wrote_geom16);
    if (rc) return rc;
    if (x_out || directed_final) {
        int pitch = (m->n + 31) & ~31;
        void* tape_args[] = {
            &x, &m->atype, &m->shifts, &m->desc, &m->force, &x_out, &m->x_ref, &m->vel,
            &m->mass, &m->inv_mass, &m->sqrt_invm, &m->perm, &m->ke_accum, &m->params,
            &m->tape, &m->rng_state, &m->status, &m->n, &m->t, &m->cap, &m->ns, &sub_step, &pitch, &flags
        };
        // Restore the frozen 17-pointer + 7-scalar BAOAB ABI for f1. It consumes
        // no noise row, exports the force and advances only RNG_STEP[0].
        if (directed_final) {
            tape_args[14] = &m->seed;
            tape_args[22] = &advance_steps;
        }
        // Record the dispatched index in the host binding's former tail padding.
        m->edge16_k3 = -1;
        if (wrote_geom16 == 2) {
            tape_args[2] = &p->pkt9k_tab;
            int idx = V18_G06L_K3_S16_PKT_F0 + directed_final;
            m->edge16_k3 = idx;
            if (!directed_final || !m->w2_k3) m->w2_k3 = kV7Names[idx];
            return launch_v7(slot, idx, (unsigned)((m->n + 7) / 8), 128u, stream, tape_args);
        }
        if (wrote_geom16 == 3) {
            int idx = V18_G06M_K3_O16_CUB_F0 + directed_final;
            m->edge16_k3 = idx;
            if (!directed_final || !m->w2_k3) m->w2_k3 = kV7Names[idx];
            return launch_v7(slot, idx, (unsigned)((m->n + 3) / 4), 128u, stream, tape_args);
        }
        if (wrote_geom16 == 4) {
            tape_args[2] = &p->cub_e42k_s16;
            int stier_k3 = V19_STIER_K3_1TE_2A128T_CUB;
            m->edge16_k3 = stier_k3;
            m->w2_k3 = kV7Names[stier_k3];
            return launch_v7(slot, stier_k3, (unsigned)((m->n + 1) / 2), 128u, stream, tape_args);
        }
        if (wrote_geom16 == 5) {
            tape_args[2] = &p->cub_e42k_s16;
            int idx = V19_M_K3_4A32L_CE42_BAOAB_F0 + directed_final;
            m->edge16_k3 = idx;
            if (!directed_final || !m->w2_k3) m->w2_k3 = kV7Names[idx];
            return launch_v7(slot, idx, (unsigned)((m->n + 3) / 4), 128u, stream, tape_args);
        }
        if (wrote_geom16) {
            if ((m->w2_flags & W2_STIER_SN6) && m->mode == V7_SN6 &&
                m->t <= 4 && m->n <= 384 && m->cap <= 160 && m->ns >= 1 && m->ns <= 1024) {
                int stier_k3 = (m->w2_flags & W2_V19_STIER)
                               ? V19_STIER_K3_C4_W8_256T_CUB
                               : V12_K3_SYM_1TE_64T_1BAR_F0;
                m->edge16_k3 = stier_k3;
                m->w2_k3 = kV7Names[stier_k3];
                return launch_v7(slot, stier_k3, (unsigned)m->n, 256u, stream, tape_args);
            }
            if ((m->w2_flags & W2_STIER_A01S) && m->mode == V7_K12_NS12 &&
                m->t <= 4 && m->cap <= 160 && m->ns >= 1 && m->ns <= 1024) {
                int stier_k3 = V12_K3_SYM_1TE_LMS_64T_POST_F0;
                m->edge16_k3 = stier_k3;
                m->w2_k3 = kV7Names[stier_k3];
                return launch_v7(slot, stier_k3, (unsigned)m->n, 64u, stream, tape_args);
            }
            int g06l = m->mode == V7_RO8;
            int back;
            if (jet12)
                back = V11_K3_SYM_1TE_EDGE16_TAPE_BAOAB_F0;
            else if (m->mode == V7_K12_OWNER_NS6_B2)
                back = m->t <= 2 && m->cap <= 128 ? V11_K3_ORDER16_EDGE16_C128_TAPE_BAOAB_F0 :
                                                    V11_K3_E2C_EDGE16_TAPE_BAOAB_F0;
            else if (g06l)
                back = V11_G06L_K3_S16_EDGE16_TAPE_BAOAB_F0;
            else if (m->t <= 2)
                back = m->cap <= 128 ? V11_K3_ORDER16_EDGE16_C128_TAPE_BAOAB_F0 :
                                       V11_K3_ORDER16_EDGE16_C192_T2_TAPE_BAOAB_F0;
            else
                back = m->cap <= 160 ? V11_K3_ORDER16_EDGE16_C160_TAPE_BAOAB_F0 :
                                       V11_K3_ORDER16_EDGE16_C192_T3_TAPE_BAOAB_F0;
            unsigned grid = jet12 ? m->n : g06l ? (m->n + 7) / 8 : (m->n + 3) / 4;
            m->edge16_k3 = back + directed_final;
            if (!directed_final || !m->w2_k3) m->w2_k3 = kV7Names[m->edge16_k3];
            return launch_v7(slot, m->edge16_k3, grid, jet12 ? 64 : 128, stream, tape_args);
        }
        if (m->mode == V7_SN6) {
            int back = directed_final ? V7_SYM_1TE_BAOAB_F1 : V10_K3_SYM_1TE_TAPE_BAOAB_F0;
            return launch_v7(slot, back, m->n, 64, stream, tape_args);
        }
        if (m->mode == V7_K12_NS12 || m->mode == V7_K12_OWNER_NS6_B2 || m->n <= 1280) {
            int back = directed_final ? V7_E2C_BAOAB_F1 : V10_K3_E2C_TAPE_BAOAB_F0;
            return launch_v7(slot, back, (m->n + 3) / 4, 128, stream, tape_args);
        }
        if (directed_final)
            return launch_v7(slot, V7_S16_E2C_BAOAB_F1, (m->n + 7) / 8, 128, stream, tape_args);
        // One warp per center. Keep the certified grid, capacity and FiLM bounds.
        if (m->n <= 2240 && m->cap <= 128 && m->t <= 2)
            return launch_v7(slot, V10_K3_ORDER16_W32_C128_TAPE_BAOAB_F0, (m->n + 3) / 4, 128, stream, tape_args);
        if (m->n <= 2016 && m->cap <= 160 && m->t <= 3)
            return launch_v7(slot, V10_K3_ORDER16_W32_C160_TAPE_BAOAB_F0, (m->n + 3) / 4, 128, stream, tape_args);
        return launch_v7(slot, V10_K3_S16_E2C_TAPE_BAOAB_F0, (m->n + 7) / 8, 128, stream, tape_args);
    }
    int epoch_offset = sub_step - 1 - steps;
    void* owned_args[] = {
        &m->atype, &p->spline_tab, &p->act_nbr, &p->act_cnt, &p->scale, &p->shift, &p->g_red,
        &p->geom16, &m->local, &m->mail, &p->err, &m->rng_state, &m->n, &m->t, &m->cap, &m->ns, &epoch_offset
    };
    int use_s16 = m->t <= 2;
    int width = use_s16 ? 8 : 16;
    int k3 = use_s16 ? V10_K3_HALF_S16_SA : V10_K3_HALF_S8_SA;
    void* owned_ovf_args[] = {
        &m->atype, &p->spline_tab, &p->act_nbr, &p->act_cnt, &p->scale, &p->shift, &p->g_red,
        &p->geom16, &m->local, &m->mail, &m->mail_ovf, &p->err, &m->rng_state,
        &m->n, &m->t, &m->cap, &m->ns, &epoch_offset
    };
    if (m->mail_ovf) k3 = use_s16 ? V11_K3_HALF_S16_M192 : V11_K3_HALF_S8_M192;
    const int w2_k3_flags = ltier_flags(m);
    if (w2_k3_flags & W2_E16) {
        void* packed_args[] = {
            &m->atype, &p->spline_tab, &p->act_cnt, &p->scale, &p->shift, &p->g_red, &p->geom16,
            &m->local, &m->mail, &p->err, &m->rng_state, &m->n, &m->t, &m->cap, &epoch_offset
        };
        // Pre-capture host selection. Both sides of recovery use exactly
        // the same numerical lane count, packed ABI, grid and mailbox layout.
        const int ws = m->w2_flags & (W15_P95 | W15_CHUNK);
        if (ws && (w2_k3_flags & W2_K3_CTAPACK)) {
            if (ws == (W15_P95 | W15_CHUNK) || m->t < 1 || m->cap < 1 ||
                m->ns < 1 || !p->err || !p->geom16 || !m->status ||
                (void*)p->err != (void*)((int*)m->status + 4)) {
                set_err("Invalid WScan route or EFV status binding");
                return -1021;
            }
            if (ws == W15_CHUNK)
                k3 = use_s16 ? V12_K3_HALF_E16_WSCAN_CHUNK_S16 : V12_K3_HALF_E16_WSCAN_CHUNK_S8;
            else if (use_s16) {
                k3 = V12_K3_HALF_E16_PURE95_HF2_S16;
                width = 16;
            } else if (m->t >= 3 && m->cap > 128 && m->n <= 16384) {
                k3 = V12_K3_HALF_E16_PURE95_S8;
                width = 16;
            } else {
                k3 = V12_K3_HALF_E16_WSCAN_CHUNK_S8;
            }
        } else if (w2_k3_flags & W2_K3_CTAPACK)
            k3 = use_s16 ? V12_K3_HALF_E16_CTAPACK_S16_F3 : V12_K3_HALF_E16_CTAPACK_S8_F3;
        else
            k3 = use_s16 ? V12_K3_HALF_E16_S16_F3 : V12_K3_HALF_E16_S8;
        rc = launch_v7(slot, k3, (m->n + width - 1) / width, 128, stream, packed_args);
    } else {
        rc = launch_v7(slot, k3, (m->n + width - 1) / width, 128, stream,
                       m->mail_ovf ? owned_ovf_args : owned_args);
    }
    m->w2_k3 = kV7Names[k3];
    if (rc) return rc;
    // Epoch uses the tape index above. Only the fused final needs the segment length.
    if (final == 2) sub_step = advance_steps;
    if (m->mail_ovf) {
        void* gather_ovf_args[] = {
            &x, &m->x_ref, &m->vel, &m->force, &m->mass, &m->inv_mass, &m->sqrt_invm, &m->tape,
            &m->ke_accum, &m->params, &m->rng_state, &m->status, &m->local, &m->mail, &m->mail_ovf,
            &m->in_cnt, &m->n, &sub_step, &flags, &epoch_offset
        };
        m->w2_gather = kV7Names[V11_BAOAB_GATHER_SA_W4_M192_TAPE];
        return launch_v7(slot, V11_BAOAB_GATHER_SA_W4_M192_TAPE, (m->n + 31) / 32, 128, stream, gather_ovf_args);
    }
    void* gather_args[] = {
        &x, &m->x_ref, &m->vel, &m->force, &m->mass, &m->inv_mass, &m->sqrt_invm, &m->tape,
        &m->ke_accum, &m->params, &m->rng_state, &m->status, &m->local, &m->mail, &m->in_cnt,
        &m->n, &sub_step, &flags, &epoch_offset
    };
    int g_k4 = !(flags & (4 | 8)) ? V12_BAOAB_GATHER_SA_W8_SHFL64_TAPE : V10_BAOAB_GATHER_SA_W4_TAPE;
    if (!final || !m->w2_gather) m->w2_gather = kV7Names[g_k4];
    int g_blk = (g_k4 == V12_BAOAB_GATHER_SA_W8_SHFL64_TAPE) ? 64 : 128;
    int g_div = (g_k4 == V12_BAOAB_GATHER_SA_W8_SHFL64_TAPE) ? 16 : 32;
    return launch_v7(slot, g_k4, (m->n + g_div - 1) / g_div, g_blk, stream, gather_args);
}

int dpa4c_musa_step_efv_v7(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT,
    const double* SHIFTS, const uint64_t* DESC, double* FORCE_OUT, double* E_OUT, double* V_OUT, int32_t* ERR_FLAG,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int do_e, int do_v, int k1_blk, int k2_warps, int k3_blk, int use_jet, void* raw_stream, Dpa4cV7Ptrs* v7
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }

    int rc = validate_dims(N, T_ACT, CAP, NS, 1);
    if (rc != 0) return rc;
    if (!X || !ATYPE || (CAP > 0 && !NBR) || !CNT || !SHIFTS || !DESC || !FORCE_OUT || (do_e && !E_OUT) || (do_v && !V_OUT)) {
        set_err("dpa4c_musa_step_efv received NULL required device pointer");
        return -1034;
    }
    if (is_rev_mode(use_jet) && CAP > 0 && !REV_SLOT) {
        set_err("dpa4c_musa_step_efv(use_jet=%d) received NULL REV_SLOT pointer", use_jet);
        return -1034;
    }

    // Validate ALL launch configs BEFORE touching GPU or enqueueing any kernel (atomic failure)
    if ((rc = validate_k1_blk(k1_blk)) != 0) return rc;
    if (!v7 && (rc = validate_k2_mode(k2_warps)) != 0) return rc;
    if (v7 && (k1_blk != (k2_warps == V7_SN6 ? 192 : 128) ||
               k3_blk != ((k2_warps == V7_SN6 || k2_warps == V7_K12_NS12) ? 64 : 128))) {
        set_err("Invalid v7 launch geometry for mode %d", k2_warps);
        return -1021;
    }
    if ((rc = validate_k3_blk(k3_blk, -1022)) != 0) return rc;
    if ((rc = validate_use_jet(use_jet)) != 0) return rc;
    if ((is_fuse_ro_fwd_mode(use_jet) || is_fuse_ro_bwd_mode(use_jet)) && !is_decoupled_k2_mode(k2_warps)) {
        set_err("dpa4c_musa_step_efv: use_jet=%d requires decoupled k2_warps (56, 58, 62, 66, 68, 74, 76, 78, 80, 82, 84; got %d)",
                use_jet, k2_warps);
        return -1021;
    }
    if (is_simt_ro_k2_mode(k2_warps) && (use_jet == 24 || use_jet == 26)) {
        set_err("dpa4c_musa_step_efv: SIMT RO k2_warps=%d (80/82/84) is incompatible with use_jet=%d "
                "(j24 skips global RED needed by RO_BWD_SIMT; j26 K3_LOCAL_RO reads unwritten FIT_RO)",
                k2_warps, use_jet);
        return -1021;
    }

    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    int fast = is_fast_path(N, T_ACT, NS);
    int bounded = is_jet_fast_bounded(N, T_ACT, CAP, NS);
    int spline_fast = (is_spline_mode(use_jet) && fast && bounded) ? 1 : 0;
    int want_jet = is_jet_mode(use_jet);
    int do_jet = (want_jet && fast && CAP > 0) ? 1 : 0;
    int jet_fast = (do_jet && bounded) ? 1 : 0;
    int soa_jet = (jet_fast && is_soa_jet_mode(use_jet)) ? 1 : 0;
    int half_spline = (is_half_spline_mode(use_jet) && spline_fast) ? 1 : 0;
    int opt_k1_spline = (spline_fast && (use_jet == 22 || is_rev_mode(use_jet))) ? 1 : 0;
    int fuse_spline_sn6 = (spline_fast && !half_spline && !opt_k1_spline && (k2_warps == 18 || (k2_warps == 12 && k1_blk == 192))) ? 1 : 0;
    int fuse_spline_w2  = (spline_fast && !half_spline && !opt_k1_spline && k2_warps == 20) ? 1 : 0;
    int fuse_sn6 = (jet_fast && !soa_jet && (k2_warps == 18 || (k2_warps == 12 && k1_blk == 192))) ? 1 : 0;
    int fuse_sn3 = (k2_warps == 12 && fast && !soa_jet && !spline_fast && !fuse_sn6) ? 1 : 0;

    MUstream stream = (MUstream)raw_stream;

    // Unified :v18/:v19 L-tier x6 EFV path: identical K1 -> S1(fp16x6) -> K3 -> K4(mail4v4)
    // force math across regular MD, audit_steps, window endpoints, short_nve, and standalone EFV!
    if (v7 && (use_v19_ltier(N, T_ACT, CAP, NS, v7) || use_v18_ltier(N, T_ACT, CAP, NS, v7)) &&
        v7->v18_local && v7->v18_mail && v7->v18_partial_ev && v7->v18_packet &&
        v7->v18_nbr_slot && v7->v18_in_cnt && v7->v18_status) {
        const int use_v19 = use_v19_ltier(N, T_ACT, CAP, NS, v7);
        int* use_slot = v7->v18_nbr_slot;
        int* use_in_cnt = v7->v18_in_cnt;
        if ((v7->v18_flags & 8ull) && v7->v18_bound_nbr_slot && v7->v18_bound_in_cnt &&
            (const void*)NBR == v7->v18_bound_nbr) {
            use_slot = v7->v18_bound_nbr_slot;
            use_in_cnt = v7->v18_bound_in_cnt;
        } else {
            int as_idx = use_v19 ? V19_ASSIGN160_ALL
                                 : ((T_ACT <= 2) ? V18_ASSIGN160_B2 : V18_ASSIGN160_B1);
            int cap0 = 0;
            void* v18_as_args[] = {
                &NBR, &CNT, &use_slot, &use_in_cnt, &v7->v18_status, &ATYPE,
                &N, &cap0, &NS, &T_ACT
            };
            rc = launch_v7(slot, as_idx, (unsigned)((N + 127) / 128), 128u, stream, v18_as_args);
            if (rc) return rc;
            cap0 = CAP;
            rc = launch_v7(slot, as_idx, (unsigned)((N + 3) / 4), 128u, stream, v18_as_args);
            if (rc) return rc;
        }
        int32_t* err_p = ERR_FLAG ? ERR_FLAG : (int32_t*)v7->err;
        const int use_cub = (T_ACT <= 2);
        const void* rad_tab = use_v19 ? (const void*)v7->cub_e42k_s16
                                      : (use_cub ? (const void*)v7->spline_tab : (const void*)v7->pkt9k_tab);
        int k1_idx = use_v19
            ? ((use_cub && CAP <= 128) ? V19_K1_CE42_P1RSQ_T2 : V19_K1_CE42_P1RSQ_T3)
            : (use_cub ? V18_K1_CUB_RSQ_T2
                       : (CAP <= 160 ? V18_K1_PKT_RSQ_T3 : V18_K1_PKT_RSQ_T3_C192));
        void* v18_ek1_args[] = {
            &X, &ATYPE, &use_slot, &CNT, &SHIFTS, &v7->scale, &v7->shift,
            &rad_tab, &v7->act_cnt, &v7->red, &err_p, &v7->geom16,
            &N, &T_ACT, &CAP, &NS
        };
        rc = launch_v7(slot, k1_idx, (unsigned)((N + 3) / 4), 128u, stream, v18_ek1_args);
        if (rc) return rc;
        int atom_off = 0, atom_end = N;
        int s1_idx = do_e ? V18_S1_48W_NORED_E1 : V18_S1_48W_NORED_E0;
        void* v18_es1_args[] = {
            &ATYPE, &v7->b0_type, &v7->sq_bias, &v7->sq_tme_desc, &v7->sq_scales,
            &v7->out_bias, &v7->atom_e, &v7->a1, &v7->a2, &v7->wp2, &v7->red, &v7->g_red,
            &FB3_val, &MEAN_DIV0, &MEAN_DIVP, &atom_off, &atom_end, &N, &T_ACT
        };
        rc = launch_v7(slot, s1_idx, (unsigned)((N + 63) / 64), 768u, stream, v18_es1_args);
        if (rc) return rc;
        int k3_idx = use_v19
            ? ((do_e || do_v) ? V19_K3_ARC8_CE42_R80_E1 : V19_K3_ARC8_CE42_R80_E0)
            : (use_cub ? ((do_e || do_v) ? V18_K3_PURE95_CUB_RSQ_E1 : V18_K3_PURE95_CUB_RSQ_E0)
                       : ((do_e || do_v) ? V18_K3_PURE95_PKT_RSQ_E1 : V18_K3_PURE95_PKT_RSQ_E0));
        void* v18_ek3_args[] = {
            &ATYPE, &rad_tab, &v7->act_cnt, &v7->scale, &v7->shift, &v7->g_red,
            &v7->geom16, &v7->v18_local, &v7->v18_mail, &err_p, &v7->v18_packet,
            &v7->atom_e, &v7->v18_partial_ev, &N, &T_ACT, &CAP
        };
        rc = launch_v7(slot, k3_idx, (unsigned)(use_v19 ? ((N + 7) / 8) : ((N + 15) / 16)), 128u, stream, v18_ek3_args);
        if (rc) return rc;
        int efv_flags = (do_e ? 1 : 0) | (do_v ? 2 : 0) | (use_v19 ? 4 : 0);
        unsigned k4_grid = (unsigned)((N + 63) / 64) + ((efv_flags & 3) ? 10u : 0u);
        void* v18_efv_args[] = {
            &v7->v18_local, &v7->v18_mail, &use_in_cnt, &v7->v18_partial_ev,
            &E_OUT, &V_OUT, &FORCE_OUT, &v7->v18_packet, &err_p,
            &N, &efv_flags
        };
        return launch_v7(slot, V18_K4_EFV_MAIL4V4, k4_grid, 256u, stream, v18_efv_args);
    }

    int wrote_geom16;
    if (v7) {
        rc = launch_v7_front(slot, v7, X, ATYPE, NBR, CNT, SHIFTS, DESC,
                             FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS,
                             k2_warps, use_jet, do_e, stream, NULL, 1, &wrote_geom16);
        if (rc) return rc;
    } else if (fuse_spline_sn6 || fuse_spline_w2 || fuse_sn6 || fuse_sn3) {
        // Fused K12[_spline][_sn6/_w2/_jet]: 14 params = 84 B
        unsigned int grid12 = 0u, blk12 = 0u;
        int k12_idx = pick_k12_idx(k1_blk, do_e, N, do_jet, fuse_spline_sn6, fuse_spline_w2, fuse_sn6, &grid12, &blk12);
        void* k12_args[14] = {
            (void*)&X, (void*)&ATYPE, (void*)&NBR, (void*)&CNT,
            (void*)&SHIFTS, (void*)&DESC, (void*)&ERR_FLAG,
            (void*)&FB3_val, (void*)&MEAN_DIV0, (void*)&MEAN_DIVP,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k12_idx], grid12, 1u, 1u, blk12, 1u, 1u,
            0u, stream, k12_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k12_idx], rc);
            return rc;
        }
    } else {
        // EFV path always runs FULL_REV_VERIFY=1 (_chk) for use_jet in 23..26
        rc = launch_k1_kernel(
            slot, X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG,
            MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS,
            k1_blk, fast, spline_fast, do_jet, jet_fast, use_jet, /*full_verify=*/1,
            stream, ""
        );
        if (rc != 0) return rc;

        // K2: fused (1 launch) or decoupled (1..3 launches depending on RO_FWD / RO_BWD fusion)
        int stage_mask = 7;
        if (spline_fast) {
            if (is_fuse_ro_fwd_mode(use_jet)) stage_mask &= ~1;
            if (is_fuse_ro_bwd_mode(use_jet)) stage_mask &= ~4;
        }
        rc = launch_k2_dispatch(
            slot, ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, do_e, k2_warps, stage_mask, stream, ""
        );
        if (rc != 0) return rc;
    }

    // K3: Atomic-Free K3_LOCAL[_RO] + K4_TRANS_V2 (`use_jet=23..26`), Half-List / noGredJ (`14,16..19`), or Standard K3
    if (spline_fast && is_rev_mode(use_jet)) {
        unsigned int grid_x4 = (unsigned int)((N + 3) / 4);
        int k3_loc_idx = is_fuse_ro_bwd_mode(use_jet)
            ? (do_v ? KFN_K3_LOCAL_RO_X4_V1_B128 : KFN_K3_LOCAL_RO_X4_V0_B128)
            : (do_v ? KFN_K3_LOCAL_X4_V1_B128 : KFN_K3_LOCAL_X4_V0_B128);
        void* k3_loc_args[9] = {
            (void*)&X, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&ERR_FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k3_loc_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k3_loc_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_loc_idx], rc);
            return rc;
        }
        void* k4t_args[4] = { (void*)&DESC, (void*)&FORCE_OUT, (void*)&N, (void*)&CAP };
        rc = g_muLaunchKernel(
            slot->fns[KFN_K4_TRANS_EFV_B128], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k4t_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(dpa4c_k4_trans_efv_b128) failed (rc=%d)", rc);
            return rc;
        }
    } else if (spline_fast && (is_half_spline_mode(use_jet) || use_jet == 14)) {
        if (!slot->fns[KFN_K4_EFV_UNPACK_B128]) {
            set_err("dpa4c_k4_efv_unpack_b128 handle is NULL");
            return -1013;
        }
        unsigned int grid3 = (!do_v && k3_blk == 64) ? (unsigned int)((N + 1) / 2) : (unsigned int)((N + 3) / 4);
        unsigned int blk3_ngj = (!do_v && k3_blk == 64) ? 64u : 128u;
        int k3_ngj_idx;
        if (is_half_spline_mode(use_jet)) {
            int use_edr = (use_jet == 17 || use_jet == 19) ? 1 : 0;
            if (do_v) {
                k3_ngj_idx = KFN_K3_HALF_SPLINE_EFV_V1_B128_X4;
            } else if (k3_blk == 64) {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B64_X2 : KFN_K3_HALF_SPLINE_B64_X2;
            } else {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B128_X4 : KFN_K3_HALF_SPLINE_B128_X4;
            }
        } else {
            k3_ngj_idx = do_v ? KFN_K3_NOGREDJ_SPLINE_EFV_V1_B128_X4
                              : ((k3_blk == 64) ? KFN_K3_NOGREDJ_SPLINE_B64_X2 : KFN_K3_NOGREDJ_SPLINE_B128_X4);
        }
        void* k3_ngj_args[9] = {
            (void*)&X, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&ERR_FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k3_ngj_idx], grid3, 1u, 1u, blk3_ngj, 1u, 1u,
            0u, stream, k3_ngj_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_ngj_idx], rc);
            return rc;
        }
        unsigned int grid4u = (unsigned int)((N + 127) / 128);
        void* k4u_args[3] = { (void*)&DESC, (void*)&FORCE_OUT, (void*)&N };
        rc = g_muLaunchKernel(
            slot->fns[KFN_K4_EFV_UNPACK_B128], grid4u, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k4u_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(dpa4c_k4_efv_unpack_b128) failed (rc=%d)", rc);
            return rc;
        }
    } else {
        // K3: dpa4c_k3[_jet/_spline/_opt]_efv[_gen]_v{0,1}_b{64,96,128,256} (9 params = 56 B)
        void* k3_args[9] = {
            (void*)&X, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC,
            (void*)&FORCE_OUT,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        if (v7 && wrote_geom16 == 2) {
            void* v18_efv_args[10] = {
                &X, &ATYPE, &SHIFTS, &v7->pkt9k_tab, &DESC, &FORCE_OUT,
                &N, &T_ACT, &CAP, &NS
            };
            rc = launch_v7(slot, V18_G06L_K3_S16_PKT_EFV_V0 + !!do_v, (unsigned)((N + 7) / 8), 128u, stream, v18_efv_args);
        } else if (v7 && wrote_geom16 == 3) {
            rc = launch_v7(slot, V18_G06M_K3_O16_CUB_EFV_V0 + !!do_v, (unsigned)((N + 3) / 4), 128u, stream, k3_args);
        } else if (v7 && wrote_geom16 == 5) {
            int32_t* err_p = ERR_FLAG ? ERR_FLAG : (int32_t*)v7->err;
            void* v19_m_efv_args[13] = {
                &ATYPE, &v7->cub_e42k_s16, &v7->act_cnt, &v7->scale, &v7->shift,
                &v7->g_red, &v7->geom16, &FORCE_OUT, &v7->vir_soa, &err_p,
                &N, &T_ACT, &CAP
            };
            rc = launch_v7(slot, V19_M_K3_4A32L_CE42_EFV_V0 + !!do_v, (unsigned)((N + 3) / 4), 128u, stream, v19_m_efv_args);
        } else if (v7 && spline_fast && use_jet == 12 && k3_blk == 64) {
            rc = launch_v7(slot, V7_SYM_1TE_V0 + !!do_v, (unsigned)N, 64, stream, k3_args);
        } else if (v7 && spline_fast && use_jet == 20 && N <= 1280) {
            rc = launch_v7(slot, V7_E2C_V0 + !!do_v, (unsigned)(N + 3) / 4, 128, stream, k3_args);
        } else if (v7 && spline_fast && use_jet == 20 && N > 1280) {
            unsigned grid_s16 = (unsigned)(N + 7) / 8;
            void* k3_p1_args[15] = {
                &X, &ATYPE, &SHIFTS, &v7->spline_tab, &v7->act_nbr, &v7->act_cnt,
                &v7->scale, &v7->shift, &v7->g_red, &FORCE_OUT, &v7->vir_soa,
                &N, &T_ACT, &CAP, &NS
            };
            if (do_v) {
                if (N > 2560) {
                    unsigned grid_s8 = (unsigned)(N + 15) / 16;
                    rc = launch_v7(slot, V7_S8_P1_V1, grid_s8, 128, stream, k3_p1_args);
                } else {
                    rc = launch_v7(slot, V7_S16_E2C_V1, grid_s16, 128, stream, k3_args);
                }
            } else if (wrote_geom16) {
                void* k3_geom_args[] = {
                    &X, &ATYPE, &SHIFTS, &v7->spline_tab, &v7->act_nbr, &v7->act_cnt,
                    &v7->scale, &v7->shift, &v7->g_red, &FORCE_OUT, &v7->vir_soa,
                    &v7->geom16, &N, &T_ACT, &CAP, &NS
                };
                rc = launch_v7(slot, V7_S16_P1_GEOM16_V0, grid_s16, 128, stream, k3_geom_args);
            } else {
                rc = launch_v7(slot, V7_S16_P1_V0, grid_s16, 128, stream, k3_p1_args);
            }
        } else {
            unsigned int grid3 = 0u, blk3 = 0u;
            int k3_idx = pick_k3_efv_idx(k3_blk, do_v, N, fast, spline_fast, do_jet, jet_fast, use_jet, &grid3, &blk3);
            rc = g_muLaunchKernel(
                slot->fns[k3_idx], grid3, 1u, 1u, blk3, 1u, 1u,
                0u, stream, k3_args, NULL
            );
            if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_idx], rc);
        }
        if (rc) return rc;
    }

    // K4: dpa4c_k4_reduce_ev (6 params = 36 B)
    if (do_e || do_v) {
        unsigned int grid4 = (do_e ? 1u : 0u) + (do_v ? 9u : 0u);
        void* k4_args[6] = {
            (void*)&DESC, (void*)&E_OUT, (void*)&V_OUT,
            (void*)&N, (void*)&do_e, (void*)&do_v
        };
        rc = g_muLaunchKernel(
            slot->fns[KFN_K4], grid4, 1u, 1u, 256u, 1u, 1u,
            0u, stream, k4_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(dpa4c_k4_reduce_ev) failed (rc=%d)", rc);
            return rc;
        }
    }

    return 0;
}

int dpa4c_musa_step_efv_rev(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT,
    const double* SHIFTS, const uint64_t* DESC, double* FORCE_OUT, double* E_OUT, double* V_OUT, int32_t* ERR_FLAG,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int do_e, int do_v, int k1_blk, int k2_warps, int k3_blk, int use_jet, void* raw_stream
) {
    return dpa4c_musa_step_efv_v7(
        X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, FORCE_OUT, E_OUT, V_OUT, ERR_FLAG,
        FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS, do_e, do_v, k1_blk, k2_warps, k3_blk, use_jet, raw_stream, NULL
    );
}

int dpa4c_musa_step_efv_ex(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const double* SHIFTS,
    const uint64_t* DESC, double* FORCE_OUT, double* E_OUT, double* V_OUT,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int do_e, int do_v, int k1_blk, int k2_warps, int k3_blk, int use_jet, void* raw_stream
) {
    if (is_rev_mode(use_jet)) {
        set_err("dpa4c_musa_step_efv_ex does not support use_jet=%d; use dpa4c_musa_step_efv_rev with REV_SLOT", use_jet);
        return -1034;
    }
    return dpa4c_musa_step_efv_v7(
        X, ATYPE, NBR, CNT, NULL, SHIFTS, DESC, FORCE_OUT, E_OUT, V_OUT, NULL,
        FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS, do_e, do_v, k1_blk, k2_warps, k3_blk, use_jet, raw_stream, NULL
    );
}

int dpa4c_musa_step_efv(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const double* SHIFTS,
    const uint64_t* DESC, double* FORCE_OUT, double* E_OUT, double* V_OUT,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int do_e, int do_v, int k1_blk, int k2_warps, int k3_blk, void* raw_stream, Dpa4cV7Ptrs* v7
) {
    return dpa4c_musa_step_efv_v7(
        X, ATYPE, NBR, CNT, NULL, SHIFTS, DESC, FORCE_OUT, E_OUT, V_OUT, NULL,
        FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS, do_e, do_v, k1_blk, k2_warps, k3_blk,
        v7 ? ((k2_warps == V7_SN6 || k2_warps == V7_K12_NS12) ? 12 : 20) : 0, raw_stream, v7
    );
}

int dpa4c_musa_step_baoab_v7(
    const double* X_IN, double* X_OUT, const double* X_REF, double* VEL, double* FORCE_OUT,
    const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT, const double* SHIFTS,
    const uint64_t* DESC,
    const double* MASS, const double* INV_MASS, const double* SQRT_INVM, const int64_t* PERM,
    double* KE_ACCUM, const double* PARAMS, const int64_t* SEED_I64, int32_t* RNG_STEP, int32_t* FLAG,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int k1_blk, int k2_warps, int k3_blk,
    int32_t sub_step, int32_t advance_steps, int is_final, int accum_ke, int check_disp, int write_forces,
    int use_jet, void* raw_stream, Dpa4cV7Ptrs* v7
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }

    int rc = validate_dims(N, T_ACT, CAP, NS, 1);
    if (rc != 0) return rc;
    if (!X_IN || !X_OUT || !X_REF || !VEL || !FORCE_OUT || !ATYPE || (CAP > 0 && !NBR) || !CNT || !SHIFTS || !DESC
        || !MASS || !INV_MASS || !SQRT_INVM || !PERM || !KE_ACCUM || !PARAMS || !SEED_I64 || !RNG_STEP || !FLAG) {
        set_err("dpa4c_musa_step_baoab received NULL required device pointer");
        return -1034;
    }
    if (is_rev_mode(use_jet) && CAP > 0 && !REV_SLOT) {
        set_err("dpa4c_musa_step_baoab(use_jet=%d) received NULL REV_SLOT pointer", use_jet);
        return -1034;
    }

    // Validate ALL launch configs BEFORE touching GPU or enqueueing any kernel (atomic failure)
    if ((rc = validate_k1_blk(k1_blk)) != 0) return rc;
    if (!v7 && (rc = validate_k2_mode(k2_warps)) != 0) return rc;
    if (v7 && (k1_blk != (k2_warps == V7_SN6 ? 192 : 128) ||
               k3_blk != ((k2_warps == V7_SN6 || k2_warps == V7_K12_NS12) ? 64 : 128))) {
        set_err("Invalid v7 launch geometry for mode %d", k2_warps);
        return -1021;
    }
    if ((rc = validate_k3_blk(k3_blk, -1023)) != 0) return rc;
    if ((rc = validate_use_jet(use_jet)) != 0) return rc;
    if ((is_fuse_ro_fwd_mode(use_jet) || is_fuse_ro_bwd_mode(use_jet)) && !is_decoupled_k2_mode(k2_warps)) {
        set_err("dpa4c_musa_step_baoab: use_jet=%d requires decoupled k2_warps (56, 58, 62, 66, 68, 74, 76, 78, 80, 82, 84; got %d)",
                use_jet, k2_warps);
        return -1021;
    }
    if (is_simt_ro_k2_mode(k2_warps) && (use_jet == 24 || use_jet == 26)) {
        set_err("dpa4c_musa_step_baoab: SIMT RO k2_warps=%d (80/82/84) is incompatible with use_jet=%d "
                "(j24 skips global RED needed by RO_BWD_SIMT; j26 K3_LOCAL_RO reads unwritten FIT_RO)",
                k2_warps, use_jet);
        return -1021;
    }

    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    int fast = is_fast_path(N, T_ACT, NS);
    int bounded = is_jet_fast_bounded(N, T_ACT, CAP, NS);
    int spline_fast = (is_spline_mode(use_jet) && fast && bounded) ? 1 : 0;
    int want_jet = is_jet_mode(use_jet);
    int do_jet = (want_jet && fast && CAP > 0) ? 1 : 0;
    int jet_fast = (do_jet && bounded) ? 1 : 0;
    int soa_jet = (jet_fast && is_soa_jet_mode(use_jet)) ? 1 : 0;
    int half_spline = (is_half_spline_mode(use_jet) && spline_fast) ? 1 : 0;
    int opt_k1_spline = (spline_fast && (use_jet == 22 || is_rev_mode(use_jet))) ? 1 : 0;
    int fuse_spline_sn6 = (spline_fast && !half_spline && !opt_k1_spline && (k2_warps == 18 || (k2_warps == 12 && k1_blk == 192))) ? 1 : 0;
    int fuse_spline_w2  = (spline_fast && !half_spline && !opt_k1_spline && k2_warps == 20) ? 1 : 0;
    int fuse_sn6 = (jet_fast && !soa_jet && (k2_warps == 18 || (k2_warps == 12 && k1_blk == 192))) ? 1 : 0;
    int fuse_sn3 = (k2_warps == 12 && fast && !soa_jet && !spline_fast && !fuse_sn6) ? 1 : 0;

    MUstream stream = (MUstream)raw_stream;

    int wrote_geom16;
    if (v7) {
        rc = launch_v7_front(slot, v7, X_IN, ATYPE, NBR, CNT, SHIFTS, DESC,
                             FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS,
                             k2_warps, use_jet, 0, stream, NULL, 0, &wrote_geom16);
        if (rc) return rc;
    } else if (fuse_spline_sn6 || fuse_spline_w2 || fuse_sn6 || fuse_sn3) {
        // Fused K12[_spline][_sn6/_w2/_jet] (2 launches/step total in fused BAOAB MD! 14 params = 84 B)
        unsigned int grid12 = 0u, blk12 = 0u;
        int k12_idx = pick_k12_idx(k1_blk, 0, N, do_jet, fuse_spline_sn6, fuse_spline_w2, fuse_sn6, &grid12, &blk12);
        void* k12_args[14] = {
            (void*)&X_IN, (void*)&ATYPE, (void*)&NBR, (void*)&CNT,
            (void*)&SHIFTS, (void*)&DESC, (void*)&FLAG,
            (void*)&FB3_val, (void*)&MEAN_DIV0, (void*)&MEAN_DIVP,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k12_idx], grid12, 1u, 1u, blk12, 1u, 1u,
            0u, stream, k12_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s/baoab) failed (rc=%d)", kKernelNames[k12_idx], rc);
            return rc;
        }
    } else {
        // MD BAOAB path uses fast O(1) bounds/row-ownership check (full_verify=0) on pre-verified rev_slot
        rc = launch_k1_kernel(
            slot, X_IN, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, FLAG,
            MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS,
            k1_blk, fast, spline_fast, do_jet, jet_fast, use_jet, /*full_verify=*/0,
            stream, "/baoab"
        );
        if (rc != 0) return rc;

        int stage_mask = 7;
        if (spline_fast) {
            if (is_fuse_ro_fwd_mode(use_jet)) stage_mask &= ~1;
            if (is_fuse_ro_bwd_mode(use_jet)) stage_mask &= ~4;
        }
        rc = launch_k2_dispatch(
            slot, ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, 0, k2_warps, stage_mask, stream, "/baoab"
        );
        if (rc != 0) return rc;
    }

    // K3: Atomic-Free K3_LOCAL[_RO] + K4_TRANS_V2 (`use_jet=23..26`), Half-List / noGredJ (`14,16..19`), or Standard K3
    int32_t baoab_flags = (accum_ke ? 1 : 0) | (check_disp ? 2 : 0) | (write_forces ? 4 : 0);
    if (spline_fast && is_rev_mode(use_jet)) {
        unsigned int grid_x4 = (unsigned int)((N + 3) / 4);
        int k3_loc_idx = is_fuse_ro_bwd_mode(use_jet) ? KFN_K3_LOCAL_RO_X4_V0_B128 : KFN_K3_LOCAL_X4_V0_B128;
        void* k3_loc_args[9] = {
            (void*)&X_IN, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k3_loc_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k3_loc_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_loc_idx], rc);
            return rc;
        }
        int k4t_idx = is_final ? KFN_K4_TRANS_BAOAB_F1_B128 : KFN_K4_TRANS_BAOAB_F0_B128;
        void* k4t_args[20] = {
            (void*)&X_IN, (void*)&DESC, (void*)&FORCE_OUT, (void*)&X_OUT, (void*)&X_REF,
            (void*)&VEL, (void*)&MASS, (void*)&INV_MASS, (void*)&SQRT_INVM, (void*)&PERM,
            (void*)&KE_ACCUM, (void*)&PARAMS, (void*)&SEED_I64, (void*)&RNG_STEP, (void*)&FLAG,
            (void*)&N, (void*)&CAP, (void*)&sub_step, (void*)&advance_steps, (void*)&baoab_flags
        };
        rc = g_muLaunchKernel(
            slot->fns[k4t_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k4t_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k4t_idx], rc);
            return rc;
        }
    } else if (spline_fast && (is_half_spline_mode(use_jet) || use_jet == 14)) {
        int k4_idx = is_final ? KFN_K4_BAOAB_UNPACK_F1_B128 : KFN_K4_BAOAB_UNPACK_F0_B128;
        if (!slot->fns[k4_idx]) {
            set_err("%s handle is NULL", kKernelNames[k4_idx]);
            return -1013;
        }
        unsigned int g3 = (k3_blk == 64) ? (unsigned int)((N + 1) / 2) : (unsigned int)((N + 3) / 4);
        unsigned int b3 = (k3_blk == 64) ? 64u : 128u;
        int k3_ngj_idx;
        if (is_half_spline_mode(use_jet)) {
            int use_edr = (use_jet == 17 || use_jet == 19) ? 1 : 0;
            if (k3_blk == 64) {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B64_X2 : KFN_K3_HALF_SPLINE_B64_X2;
            } else {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B128_X4 : KFN_K3_HALF_SPLINE_B128_X4;
            }
        } else {
            k3_ngj_idx = (k3_blk == 64) ? KFN_K3_NOGREDJ_SPLINE_B64_X2 : KFN_K3_NOGREDJ_SPLINE_B128_X4;
        }
        void* k3_ngj_args[9] = {
            (void*)&X_IN, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k3_ngj_idx], g3, 1u, 1u, b3, 1u, 1u,
            0u, stream, k3_ngj_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_ngj_idx], rc);
            return rc;
        }
        unsigned int g4 = (unsigned int)((N + 127) / 128);
        void* k4_args[19] = {
            (void*)&X_IN, (void*)&DESC, (void*)&FORCE_OUT, (void*)&X_OUT, (void*)&X_REF,
            (void*)&VEL, (void*)&MASS, (void*)&INV_MASS, (void*)&SQRT_INVM, (void*)&PERM,
            (void*)&KE_ACCUM, (void*)&PARAMS, (void*)&SEED_I64, (void*)&RNG_STEP, (void*)&FLAG,
            (void*)&N, (void*)&sub_step, (void*)&advance_steps, (void*)&baoab_flags
        };
        rc = g_muLaunchKernel(
            slot->fns[k4_idx], g4, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k4_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k4_idx], rc);
            return rc;
        }
    } else {
        // K3: dpa4c_k3[_jet/_spline]_baoab[_gen]_f{0,1}_b{64,96,128,256}[_x4] (24 params = 164 B)
        void* k3_args[24] = {
            (void*)&X_IN, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC,
            (void*)&FORCE_OUT, (void*)&X_OUT, (void*)&X_REF, (void*)&VEL,
            (void*)&MASS, (void*)&INV_MASS, (void*)&SQRT_INVM, (void*)&PERM,
            (void*)&KE_ACCUM, (void*)&PARAMS, (void*)&SEED_I64, (void*)&RNG_STEP,
            (void*)&FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS,
            (void*)&sub_step, (void*)&advance_steps, (void*)&baoab_flags
        };
        if (v7 && spline_fast && use_jet == 12 && k3_blk == 64) {
            return launch_v7(slot, V7_SYM_1TE_BAOAB_F0 + !!is_final, (unsigned)N, 64, stream, k3_args);
        }
        if (v7 && spline_fast && use_jet == 20 && N <= 1280) {
            return launch_v7(slot, V7_E2C_BAOAB_F0 + !!is_final, (unsigned)(N + 3) / 4, 128, stream, k3_args);
        }
        if (v7 && spline_fast && use_jet == 20 && N > 1280) {
            unsigned grid_s16 = (unsigned)(N + 7) / 8;
            return launch_v7(slot, V7_S16_E2C_BAOAB_F0 + !!is_final, grid_s16, 128, stream, k3_args);
        }
        unsigned int grid3 = 0u, blk3 = 0u;
        int k3_idx = pick_k3_baoab_idx(k3_blk, is_final, N, fast, spline_fast, do_jet, jet_fast, use_jet, &grid3, &blk3);
        rc = g_muLaunchKernel(
            slot->fns[k3_idx], grid3, 1u, 1u, blk3, 1u, 1u,
            0u, stream, k3_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_idx], rc);
            return rc;
        }
    }

    return 0;
}

int dpa4c_musa_step_baoab_rev(
    const double* X_IN, double* X_OUT, const double* X_REF, double* VEL, double* FORCE_OUT,
    const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT, const double* SHIFTS,
    const uint64_t* DESC,
    const double* MASS, const double* INV_MASS, const double* SQRT_INVM, const int64_t* PERM,
    double* KE_ACCUM, const double* PARAMS, const int64_t* SEED_I64, int32_t* RNG_STEP, int32_t* FLAG,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int k1_blk, int k2_warps, int k3_blk,
    int32_t sub_step, int32_t advance_steps, int is_final, int accum_ke, int check_disp, int write_forces,
    int use_jet, void* raw_stream
) {
    return dpa4c_musa_step_baoab_v7(
        X_IN, X_OUT, X_REF, VEL, FORCE_OUT, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC,
        MASS, INV_MASS, SQRT_INVM, PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
        FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS, k1_blk, k2_warps, k3_blk,
        sub_step, advance_steps, is_final, accum_ke, check_disp, write_forces, use_jet, raw_stream, NULL
    );
}

int dpa4c_musa_step_baoab_ex(
    const double* X_IN, double* X_OUT, const double* X_REF, double* VEL, double* FORCE_OUT,
    const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const double* SHIFTS,
    const uint64_t* DESC,
    const double* MASS, const double* INV_MASS, const double* SQRT_INVM, const int64_t* PERM,
    double* KE_ACCUM, const double* PARAMS, const int64_t* SEED_I64, int32_t* RNG_STEP, int32_t* FLAG,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int k1_blk, int k2_warps, int k3_blk,
    int32_t sub_step, int32_t advance_steps, int is_final, int accum_ke, int check_disp, int write_forces,
    int use_jet, void* raw_stream
) {
    if (is_rev_mode(use_jet)) {
        set_err("dpa4c_musa_step_baoab_ex does not support use_jet=%d; use dpa4c_musa_step_baoab_rev with REV_SLOT", use_jet);
        return -1034;
    }
    return dpa4c_musa_step_baoab_v7(
        X_IN, X_OUT, X_REF, VEL, FORCE_OUT, ATYPE, NBR, CNT, NULL, SHIFTS, DESC,
        MASS, INV_MASS, SQRT_INVM, PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
        FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS, k1_blk, k2_warps, k3_blk,
        sub_step, advance_steps, is_final, accum_ke, check_disp, write_forces, use_jet, raw_stream, NULL
    );
}

int dpa4c_musa_step_baoab(
    const double* X_IN, double* X_OUT, const double* X_REF, double* VEL, double* FORCE_OUT,
    const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const double* SHIFTS,
    const uint64_t* DESC,
    const double* MASS, const double* INV_MASS, const double* SQRT_INVM, const int64_t* PERM,
    double* KE_ACCUM, const double* PARAMS, const int64_t* SEED_I64, int32_t* RNG_STEP, int32_t* FLAG,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int k1_blk, int k2_warps, int k3_blk,
    int32_t sub_step, int32_t advance_steps, int is_final, int accum_ke, int check_disp, int write_forces,
    void* raw_stream, Dpa4cV7Ptrs* v7
) {
    return dpa4c_musa_step_baoab_v7(
        X_IN, X_OUT, X_REF, VEL, FORCE_OUT, ATYPE, NBR, CNT, NULL, SHIFTS, DESC,
        MASS, INV_MASS, SQRT_INVM, PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
        FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS, k1_blk, k2_warps, k3_blk,
        sub_step, advance_steps, is_final, accum_ke, check_disp, write_forces,
        v7 ? ((k2_warps == V7_SN6 || k2_warps == V7_K12_NS12) ? 12 : 20) : 0, raw_stream, v7
    );
}

static int k1_only_impl(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT,
    const double* SHIFTS, const uint64_t* DESC, int32_t* ERR_FLAG,
    float MEAN_DIV0, float MEAN_DIVP, int has_ro_params, int full_verify,
    int N, int T_ACT, int CAP, int NS, int k1_blk, int use_jet, void* raw_stream
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }
    int rc = validate_dims(N, T_ACT, CAP, NS, 1);
    if (rc != 0) return rc;
    if (!X || !ATYPE || (CAP > 0 && !NBR) || !CNT || !SHIFTS || !DESC) {
        set_err("dpa4c_musa_k1_only received NULL required device pointer");
        return -1034;
    }
    if ((rc = validate_k1_blk(k1_blk)) != 0) return rc;
    if ((rc = validate_use_jet(use_jet)) != 0) return rc;
    if (is_rev_mode(use_jet) && CAP > 0 && !REV_SLOT) {
        set_err("dpa4c_musa_k1(use_jet=%d) received NULL REV_SLOT pointer", use_jet);
        return -1034;
    }
    if (is_fuse_ro_fwd_mode(use_jet) && !has_ro_params) {
        set_err("dpa4c_musa_k1(use_jet=%d) requires dpa4c_musa_k1_flag_ro_rev with MEAN_DIV0/MEAN_DIVP", use_jet);
        return -1034;
    }

    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    int fast = is_fast_path(N, T_ACT, NS);
    int bounded = is_jet_fast_bounded(N, T_ACT, CAP, NS);
    int spline_fast = (is_spline_mode(use_jet) && fast && bounded) ? 1 : 0;
    int want_jet = is_jet_mode(use_jet);
    int do_jet = (want_jet && fast && CAP > 0) ? 1 : 0;
    int jet_fast = (do_jet && bounded) ? 1 : 0;
    return launch_k1_kernel(
        slot, X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG,
        MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS,
        k1_blk, fast, spline_fast, do_jet, jet_fast, use_jet, full_verify,
        (MUstream)raw_stream, ""
    );
}

int dpa4c_musa_k1_flag_ro_rev(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT,
    const double* SHIFTS, const uint64_t* DESC, int32_t* ERR_FLAG,
    float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS, int k1_blk, int use_jet, int full_verify, void* raw_stream
) {
    return k1_only_impl(
        X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG,
        MEAN_DIV0, MEAN_DIVP, /*has_ro_params=*/1, full_verify,
        N, T_ACT, CAP, NS, k1_blk, use_jet, raw_stream
    );
}

int dpa4c_musa_k1_only_rev(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT,
    const double* SHIFTS, const uint64_t* DESC, int N, int T_ACT, int CAP, int NS, int k1_blk, int use_jet, void* raw_stream
) {
    return k1_only_impl(
        X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, NULL,
        0.0f, 0.0f, /*has_ro_params=*/0, /*full_verify=*/0,
        N, T_ACT, CAP, NS, k1_blk, use_jet, raw_stream
    );
}

int dpa4c_musa_k1_only_ex(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const double* SHIFTS,
    const uint64_t* DESC, int N, int T_ACT, int CAP, int NS, int k1_blk, int use_jet, void* raw_stream
) {
    if (is_rev_mode(use_jet)) {
        set_err("dpa4c_musa_k1_only_ex does not support use_jet=%d; use dpa4c_musa_k1_flag_ro_rev with REV_SLOT", use_jet);
        return -1034;
    }
    return k1_only_impl(
        X, ATYPE, NBR, CNT, NULL, SHIFTS, DESC, NULL,
        0.0f, 0.0f, /*has_ro_params=*/0, /*full_verify=*/0,
        N, T_ACT, CAP, NS, k1_blk, use_jet, raw_stream
    );
}

int dpa4c_musa_k1_only(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const double* SHIFTS,
    const uint64_t* DESC, int N, int T_ACT, int CAP, int NS, int k1_blk, void* raw_stream
) {
    return k1_only_impl(
        X, ATYPE, NBR, CNT, NULL, SHIFTS, DESC, NULL,
        0.0f, 0.0f, /*has_ro_params=*/0, /*full_verify=*/0,
        N, T_ACT, CAP, NS, k1_blk, 0, raw_stream
    );
}

int dpa4c_musa_k2_stage_only(
    const int32_t* ATYPE, const uint64_t* DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int do_e, int k2_warps, int stage_mask, void* raw_stream
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }
    int rc = validate_dims(N, T_ACT, 0, 1, 0);
    if (rc != 0) return rc;
    if (!ATYPE || !DESC) {
        set_err("dpa4c_musa_k2_stage_only received NULL required device pointer");
        return -1034;
    }
    // In a staged K12 pass, k1_flag_ex already launched the entire fit.
    // Individual readout/fit masks cannot be timed independently for K12.
    if (is_v7_k12(k2_warps)) {
        if (stage_mask == 7 && dpa4c_musa_v7_loaded()) return 0;
        set_err("Fused K12 requires a loaded companion and stage_mask=7");
        return -1021;
    }
    if ((rc = validate_k2_mode(k2_warps)) != 0) return rc;

    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    return launch_k2_dispatch(
        slot, ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, do_e, k2_warps, stage_mask, (MUstream)raw_stream, ""
    );
}

int dpa4c_musa_k2_only(
    const int32_t* ATYPE, const uint64_t* DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int do_e, int k2_warps, void* raw_stream
) {
    if (is_v7_k12(k2_warps)) {
        set_err("K12 has no standalone K2. Launch the fused stage via dpa4c_musa_k1_flag_ex.");
        return -1021;
    }
    return dpa4c_musa_k2_stage_only(
        ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, do_e, k2_warps, 7, raw_stream
    );
}

int dpa4c_musa_k3_only_ex(
    const double* X, const int32_t* ATYPE, const double* SHIFTS,
    const uint64_t* DESC, double* FORCE_OUT,
    int N, int T_ACT, int CAP, int NS, int do_v, int k3_blk, int use_jet, void* raw_stream
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }
    int rc = validate_dims(N, T_ACT, CAP, NS, 1);
    if (rc != 0) return rc;
    if (!X || !ATYPE || !SHIFTS || !DESC || !FORCE_OUT) {
        set_err("dpa4c_musa_k3_only received NULL required device pointer");
        return -1034;
    }
    if ((rc = validate_k3_blk(k3_blk, -1022)) != 0) return rc;
    if ((rc = validate_use_jet(use_jet)) != 0) return rc;

    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    int fast = is_fast_path(N, T_ACT, NS);
    int bounded = is_jet_fast_bounded(N, T_ACT, CAP, NS);
    int spline_fast = (is_spline_mode(use_jet) && fast && bounded) ? 1 : 0;
    int want_jet = is_jet_mode(use_jet);
    int do_jet = (want_jet && fast && CAP > 0) ? 1 : 0;
    int jet_fast = (do_jet && bounded) ? 1 : 0;
    if (spline_fast && is_rev_mode(use_jet)) {
        int32_t* null_flag = NULL;
        unsigned int grid_x4 = (unsigned int)((N + 3) / 4);
        int k3_loc_idx = is_fuse_ro_bwd_mode(use_jet)
            ? (do_v ? KFN_K3_LOCAL_RO_X4_V1_B128 : KFN_K3_LOCAL_RO_X4_V0_B128)
            : (do_v ? KFN_K3_LOCAL_X4_V1_B128 : KFN_K3_LOCAL_X4_V0_B128);
        void* k3_loc_args[9] = {
            (void*)&X, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&null_flag,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k3_loc_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, (MUstream)raw_stream, k3_loc_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_loc_idx], rc);
            return rc;
        }
        void* k4t_args[4] = { (void*)&DESC, (void*)&FORCE_OUT, (void*)&N, (void*)&CAP };
        rc = g_muLaunchKernel(
            slot->fns[KFN_K4_TRANS_EFV_B128], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, (MUstream)raw_stream, k4t_args, NULL
        );
        if (rc != 0) set_err("muLaunchKernel(dpa4c_k4_trans_efv_b128) failed (rc=%d)", rc);
        return rc;
    }
    if (spline_fast && (is_half_spline_mode(use_jet) || use_jet == 14)) {
        if (!slot->fns[KFN_K4_EFV_UNPACK_B128]) {
            set_err("dpa4c_k4_efv_unpack_b128 handle is NULL");
            return -1013;
        }
        int32_t* null_flag = NULL;
        unsigned int g3 = (!do_v && k3_blk == 64) ? (unsigned int)((N + 1) / 2) : (unsigned int)((N + 3) / 4);
        unsigned int b3 = (!do_v && k3_blk == 64) ? 64u : 128u;
        int k3_ngj_idx;
        if (is_half_spline_mode(use_jet)) {
            int use_edr = (use_jet == 17 || use_jet == 19) ? 1 : 0;
            if (do_v) {
                k3_ngj_idx = KFN_K3_HALF_SPLINE_EFV_V1_B128_X4;
            } else if (k3_blk == 64) {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B64_X2 : KFN_K3_HALF_SPLINE_B64_X2;
            } else {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B128_X4 : KFN_K3_HALF_SPLINE_B128_X4;
            }
        } else {
            k3_ngj_idx = do_v ? KFN_K3_NOGREDJ_SPLINE_EFV_V1_B128_X4
                              : ((k3_blk == 64) ? KFN_K3_NOGREDJ_SPLINE_B64_X2 : KFN_K3_NOGREDJ_SPLINE_B128_X4);
        }
        void* k3_ngj_args[9] = {
            (void*)&X, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&null_flag,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k3_ngj_idx], g3, 1u, 1u, b3, 1u, 1u,
            0u, (MUstream)raw_stream, k3_ngj_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_ngj_idx], rc);
            return rc;
        }
        unsigned int g4 = (unsigned int)((N + 127) / 128);
        void* k4u_args[3] = { (void*)&DESC, (void*)&FORCE_OUT, (void*)&N };
        rc = g_muLaunchKernel(
            slot->fns[KFN_K4_EFV_UNPACK_B128], g4, 1u, 1u, 128u, 1u, 1u,
            0u, (MUstream)raw_stream, k4u_args, NULL
        );
        if (rc != 0) set_err("muLaunchKernel(dpa4c_k4_efv_unpack_b128) failed (rc=%d)", rc);
        return rc;
    }

    unsigned int grid3 = 0u, blk3 = 0u;
    int k3_idx = pick_k3_efv_idx(k3_blk, do_v, N, fast, spline_fast, do_jet, jet_fast, use_jet, &grid3, &blk3);

    void* k3_args[9] = {
        (void*)&X, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC,
        (void*)&FORCE_OUT,
        (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
    };
    rc = g_muLaunchKernel(
        slot->fns[k3_idx], grid3, 1u, 1u, blk3, 1u, 1u,
        0u, (MUstream)raw_stream, k3_args, NULL
    );
    if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_idx], rc);
    return rc;
}

int dpa4c_musa_k3_only(
    const double* X, const int32_t* ATYPE, const double* SHIFTS,
    const uint64_t* DESC, double* FORCE_OUT,
    int N, int T_ACT, int CAP, int NS, int do_v, int k3_blk, void* raw_stream
) {
    return dpa4c_musa_k3_only_ex(X, ATYPE, SHIFTS, DESC, FORCE_OUT, N, T_ACT, CAP, NS, do_v, k3_blk, 0, raw_stream);
}

int dpa4c_musa_k1_flag_rev(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const int32_t* REV_SLOT,
    const double* SHIFTS, const uint64_t* DESC, int32_t* ERR_FLAG,
    int N, int T_ACT, int CAP, int NS, int k1_blk, int use_jet, void* raw_stream
) {
    return k1_only_impl(
        X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG,
        0.0f, 0.0f, /*has_ro_params=*/0, /*full_verify=*/0,
        N, T_ACT, CAP, NS, k1_blk, use_jet, raw_stream
    );
}

// Fused stage timing needs both the raw neighbor inputs and the P1 fitting
// table. Non-fused probes keep a standalone K1 and pass a null table.
int dpa4c_musa_k1_flag_ex(
    const double* X, const int32_t* ATYPE, const int32_t* NBR, const int32_t* CNT, const double* SHIFTS,
    const uint64_t* DESC, int32_t* ERR_FLAG, int N, int T_ACT, int CAP, int NS, int k1_blk, int use_jet,
    void* raw_stream, float fb3, float mean0, float meanp, int do_e, int k2_warps, const Dpa4cV7Ptrs* v7
) {
    if (!v7 && !is_v7_k12(k2_warps)) {
        if (is_rev_mode(use_jet)) {
            set_err("dpa4c_musa_k1_flag_ex does not support use_jet=%d; use dpa4c_musa_k1_flag_ro_rev with REV_SLOT", use_jet);
            return -1034;
        }
        return k1_only_impl(
            X, ATYPE, NBR, CNT, NULL, SHIFTS, DESC, ERR_FLAG,
            0.0f, 0.0f, /*has_ro_params=*/0, /*full_verify=*/0,
            N, T_ACT, CAP, NS, k1_blk, use_jet, raw_stream
        );
    }
    if (!N) return 0;
    if (!v7 || !is_v7_k12(k2_warps) || k1_blk != (k2_warps == V7_SN6 ? 192 : 128)
        || !X || !ATYPE || !NBR || !CNT || !SHIFTS || !DESC) {
        set_err("Invalid fused K12 stage arguments (mode=%d)", k2_warps);
        return -1034;
    }
    int rc = validate_dims(N, T_ACT, CAP, NS, 1);
    if (rc) return rc;
    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc) return rc;
    Dpa4cV7Ptrs inputs = *v7;
    inputs.err = ERR_FLAG;
    int wrote_geom16;
    return launch_v7_front(slot, &inputs, X, ATYPE, NBR, CNT, SHIFTS, DESC,
                           fb3, mean0, meanp, N, T_ACT, CAP, NS,
                           k2_warps, use_jet, do_e, (MUstream)raw_stream, NULL, 0, &wrote_geom16);
}

int dpa4c_musa_k4_reduce_ev_only(
    const uint64_t* DESC, double* E_OUT, double* V_OUT, int N, int do_e, int do_v, void* raw_stream
) {
    if (N <= 0 || (!do_e && !do_v)) return 0;
    if (!DESC || (do_e && !E_OUT) || (do_v && !V_OUT)) {
        set_err("dpa4c_musa_k4_reduce_ev_only received NULL required device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    unsigned int grid4 = (do_e ? 1u : 0u) + (do_v ? 9u : 0u);
    void* k4_args[6] = {
        (void*)&DESC, (void*)&E_OUT, (void*)&V_OUT,
        (void*)&N, (void*)&do_e, (void*)&do_v
    };
    rc = g_muLaunchKernel(
        slot->fns[KFN_K4], grid4, 1u, 1u, 256u, 1u, 1u,
        0u, (MUstream)raw_stream, k4_args, NULL
    );
    if (rc != 0) set_err("muLaunchKernel(dpa4c_k4_reduce_ev) failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_k2m_readout_fwd(
    const uint64_t* DESC, float* FIT_DESC64, float* FIT_RO,
    float MEAN_DIV0, float MEAN_DIVP, int N, void* raw_stream
) {
    if (N <= 0) return 0;
    if (!DESC || !FIT_DESC64 || !FIT_RO) {
        set_err("dpa4c_musa_k2m_readout_fwd received NULL device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    unsigned int g = (unsigned int)((N + 3) / 4);
    void* args[6] = { (void*)&DESC, (void*)&FIT_DESC64, (void*)&FIT_RO, (void*)&MEAN_DIV0, (void*)&MEAN_DIVP, (void*)&N };
    rc = g_muLaunchKernel(slot->fns[KFN_K2M_READOUT_FWD_B128], g, 1u, 1u, 128u, 1u, 1u, 0u, (MUstream)raw_stream, args, NULL);
    if (rc != 0) set_err("muLaunchKernel(dpa4c_k2m_readout_fwd_b128) failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_k2m_ep0(
    const int32_t* ATYPE, const uint64_t* DESC, const float* Z_IN,
    float* H0_OUT, float* DS0_OUT, int N, int T_ACT, void* raw_stream
) {
    if (N <= 0) return 0;
    if (!ATYPE || !DESC || !Z_IN || !H0_OUT || !DS0_OUT) {
        set_err("dpa4c_musa_k2m_ep0 received NULL device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    unsigned int g = (unsigned int)((N + 15) / 16);
    void* args[7] = { (void*)&ATYPE, (void*)&DESC, (void*)&Z_IN, (void*)&H0_OUT, (void*)&DS0_OUT, (void*)&N, (void*)&T_ACT };
    rc = g_muLaunchKernel(slot->fns[KFN_K2M_EP0_B128], g, 1u, 1u, 128u, 1u, 1u, 0u, (MUstream)raw_stream, args, NULL);
    if (rc != 0) set_err("muLaunchKernel(dpa4c_k2m_ep0_b128) failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_k2m_ep1(
    const uint64_t* DESC, const float* Z_IN, const float* H0_IN,
    float* H1_OUT, float* DS1_OUT, int N, void* raw_stream
) {
    if (N <= 0) return 0;
    if (!DESC || !Z_IN || !H0_IN || !H1_OUT || !DS1_OUT) {
        set_err("dpa4c_musa_k2m_ep1 received NULL device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    unsigned int g = (unsigned int)((N + 15) / 16);
    void* args[6] = { (void*)&DESC, (void*)&Z_IN, (void*)&H0_IN, (void*)&H1_OUT, (void*)&DS1_OUT, (void*)&N };
    rc = g_muLaunchKernel(slot->fns[KFN_K2M_EP1_B128], g, 1u, 1u, 128u, 1u, 1u, 0u, (MUstream)raw_stream, args, NULL);
    if (rc != 0) set_err("muLaunchKernel(dpa4c_k2m_ep1_b128) failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_k2m_ep2(
    const int32_t* ATYPE, const uint64_t* DESC, const float* Z_IN, const float* H1_IN,
    float* GZ2_OUT, float FB3_val, int N, int T_ACT, int do_e, void* raw_stream
) {
    if (N <= 0) return 0;
    if (!ATYPE || !DESC || !Z_IN || !H1_IN || !GZ2_OUT) {
        set_err("dpa4c_musa_k2m_ep2 received NULL device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    int idx = do_e ? KFN_K2M_EP2_E1_B128 : KFN_K2M_EP2_E0_B128;
    unsigned int g = (unsigned int)((N + 15) / 16);
    void* args[8] = { (void*)&ATYPE, (void*)&DESC, (void*)&Z_IN, (void*)&H1_IN, (void*)&GZ2_OUT, (void*)&FB3_val, (void*)&N, (void*)&T_ACT };
    rc = g_muLaunchKernel(slot->fns[idx], g, 1u, 1u, 128u, 1u, 1u, 0u, (MUstream)raw_stream, args, NULL);
    if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[idx], rc);
    return rc;
}

int dpa4c_musa_k2m_ep3(
    const uint64_t* DESC, const float* TMP_IN, const float* DS1_IN,
    float* GH1_OUT, float* GZ1_OUT, int N, void* raw_stream
) {
    if (N <= 0) return 0;
    if (!DESC || !TMP_IN || !DS1_IN || !GH1_OUT || !GZ1_OUT) {
        set_err("dpa4c_musa_k2m_ep3 received NULL device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    unsigned int g = (unsigned int)((N + 15) / 16);
    void* args[6] = { (void*)&DESC, (void*)&TMP_IN, (void*)&DS1_IN, (void*)&GH1_OUT, (void*)&GZ1_OUT, (void*)&N };
    rc = g_muLaunchKernel(slot->fns[KFN_K2M_EP3_B128], g, 1u, 1u, 128u, 1u, 1u, 0u, (MUstream)raw_stream, args, NULL);
    if (rc != 0) set_err("muLaunchKernel(dpa4c_k2m_ep3_b128) failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_k2m_ep4(
    const float* GH0_IN, const float* DS0_IN, float* GZ0_OUT, int N, void* raw_stream
) {
    if (N <= 0) return 0;
    if (!GH0_IN || !DS0_IN || !GZ0_OUT) {
        set_err("dpa4c_musa_k2m_ep4 received NULL device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    unsigned int g = (unsigned int)((N + 15) / 16);
    void* args[4] = { (void*)&GH0_IN, (void*)&DS0_IN, (void*)&GZ0_OUT, (void*)&N };
    rc = g_muLaunchKernel(slot->fns[KFN_K2M_EP4_B128], g, 1u, 1u, 128u, 1u, 1u, 0u, (MUstream)raw_stream, args, NULL);
    if (rc != 0) set_err("muLaunchKernel(dpa4c_k2m_ep4_b128) failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_k2m_readout_bwd(
    const uint64_t* DESC, const float* GDESC64_IN, const float* FIT_RO_IN, int N, void* raw_stream
) {
    if (N <= 0) return 0;
    if (!DESC || !GDESC64_IN || !FIT_RO_IN) {
        set_err("dpa4c_musa_k2m_readout_bwd received NULL device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;
    unsigned int g = (unsigned int)((N + 3) / 4);
    void* args[4] = { (void*)&DESC, (void*)&GDESC64_IN, (void*)&FIT_RO_IN, (void*)&N };
    rc = g_muLaunchKernel(slot->fns[KFN_K2M_READOUT_BWD_B128], g, 1u, 1u, 128u, 1u, 1u, 0u, (MUstream)raw_stream, args, NULL);
    if (rc != 0) set_err("muLaunchKernel(dpa4c_k2m_readout_bwd_b128) failed (rc=%d)", rc);
    return rc;
}

int dpa4c_musa_k3_baoab_only_ex(
    const double* X_IN, double* X_OUT, const double* X_REF, double* VEL, double* FORCE_OUT,
    const int32_t* ATYPE, const double* SHIFTS, const uint64_t* DESC,
    const double* MASS, const double* INV_MASS, const double* SQRT_INVM, const int64_t* PERM,
    double* KE_ACCUM, const double* PARAMS, const int64_t* SEED_I64, int32_t* RNG_STEP, int32_t* FLAG,
    int N, int T_ACT, int CAP, int NS, int k3_blk,
    int32_t sub_step, int32_t advance_steps, int is_final, int accum_ke, int check_disp, int write_forces,
    int use_jet, void* raw_stream
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }
    int rc = validate_dims(N, T_ACT, CAP, NS, 1);
    if (rc != 0) return rc;
    if (!X_IN || !X_OUT || !X_REF || !VEL || !FORCE_OUT || !ATYPE || !SHIFTS || !DESC
        || !MASS || !INV_MASS || !SQRT_INVM || !PERM || !KE_ACCUM || !PARAMS || !SEED_I64 || !RNG_STEP || !FLAG) {
        set_err("dpa4c_musa_k3_baoab_only_ex received NULL required device pointer");
        return -1034;
    }
    if ((rc = validate_k3_blk(k3_blk, -1023)) != 0) return rc;
    if ((rc = validate_use_jet(use_jet)) != 0) return rc;

    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    int fast = is_fast_path(N, T_ACT, NS);
    int bounded = is_jet_fast_bounded(N, T_ACT, CAP, NS);
    int spline_fast = (is_spline_mode(use_jet) && fast && bounded) ? 1 : 0;
    int want_jet = is_jet_mode(use_jet);
    int do_jet = (want_jet && fast && CAP > 0) ? 1 : 0;
    int jet_fast = (do_jet && bounded) ? 1 : 0;
    int32_t baoab_flags = (accum_ke ? 1 : 0) | (check_disp ? 2 : 0) | (write_forces ? 4 : 0);
    MUstream stream = (MUstream)raw_stream;

    if (spline_fast && is_rev_mode(use_jet)) {
        unsigned int grid_x4 = (unsigned int)((N + 3) / 4);
        int k3_loc_idx = is_fuse_ro_bwd_mode(use_jet) ? KFN_K3_LOCAL_RO_X4_V0_B128 : KFN_K3_LOCAL_X4_V0_B128;
        void* k3_loc_args[9] = {
            (void*)&X_IN, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(
            slot->fns[k3_loc_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k3_loc_args, NULL
        );
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_loc_idx], rc);
            return rc;
        }
        int k4t_idx = is_final ? KFN_K4_TRANS_BAOAB_F1_B128 : KFN_K4_TRANS_BAOAB_F0_B128;
        void* k4t_args[20] = {
            (void*)&X_IN, (void*)&DESC, (void*)&FORCE_OUT, (void*)&X_OUT, (void*)&X_REF,
            (void*)&VEL, (void*)&MASS, (void*)&INV_MASS, (void*)&SQRT_INVM, (void*)&PERM,
            (void*)&KE_ACCUM, (void*)&PARAMS, (void*)&SEED_I64, (void*)&RNG_STEP, (void*)&FLAG,
            (void*)&N, (void*)&CAP, (void*)&sub_step, (void*)&advance_steps, (void*)&baoab_flags
        };
        rc = g_muLaunchKernel(
            slot->fns[k4t_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
            0u, stream, k4t_args, NULL
        );
        if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k4t_idx], rc);
        return rc;
    }

    if (spline_fast && (is_half_spline_mode(use_jet) || use_jet == 14)) {
        int k4_idx = is_final ? KFN_K4_BAOAB_UNPACK_F1_B128 : KFN_K4_BAOAB_UNPACK_F0_B128;
        if (!slot->fns[k4_idx]) {
            set_err("%s handle is NULL", kKernelNames[k4_idx]);
            return -1013;
        }
        unsigned int g3 = (k3_blk == 64) ? (unsigned int)((N + 1) / 2) : (unsigned int)((N + 3) / 4);
        unsigned int b3 = (k3_blk == 64) ? 64u : 128u;
        int k3_ngj_idx;
        if (is_half_spline_mode(use_jet)) {
            int use_edr = (use_jet == 17 || use_jet == 19) ? 1 : 0;
            if (k3_blk == 64) {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B64_X2 : KFN_K3_HALF_SPLINE_B64_X2;
            } else {
                k3_ngj_idx = use_edr ? KFN_K3_HALF_SPLINE_EDR_B128_X4 : KFN_K3_HALF_SPLINE_B128_X4;
            }
        } else {
            k3_ngj_idx = (k3_blk == 64) ? KFN_K3_NOGREDJ_SPLINE_B64_X2 : KFN_K3_NOGREDJ_SPLINE_B128_X4;
        }
        void* k3_ngj_args[9] = {
            (void*)&X_IN, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&FLAG,
            (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
        };
        rc = g_muLaunchKernel(slot->fns[k3_ngj_idx], g3, 1u, 1u, b3, 1u, 1u, 0u, stream, k3_ngj_args, NULL);
        if (rc != 0) {
            set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_ngj_idx], rc);
            return rc;
        }
        unsigned int g4 = (unsigned int)((N + 127) / 128);
        void* k4_args[19] = {
            (void*)&X_IN, (void*)&DESC, (void*)&FORCE_OUT, (void*)&X_OUT, (void*)&X_REF,
            (void*)&VEL, (void*)&MASS, (void*)&INV_MASS, (void*)&SQRT_INVM, (void*)&PERM,
            (void*)&KE_ACCUM, (void*)&PARAMS, (void*)&SEED_I64, (void*)&RNG_STEP, (void*)&FLAG,
            (void*)&N, (void*)&sub_step, (void*)&advance_steps, (void*)&baoab_flags
        };
        rc = g_muLaunchKernel(slot->fns[k4_idx], g4, 1u, 1u, 128u, 1u, 1u, 0u, stream, k4_args, NULL);
        if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k4_idx], rc);
        return rc;
    }

    unsigned int grid3 = 0u, blk3 = 0u;
    int k3_idx = pick_k3_baoab_idx(k3_blk, is_final, N, fast, spline_fast, do_jet, jet_fast, use_jet, &grid3, &blk3);
    void* k3_args[24] = {
        (void*)&X_IN, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC,
        (void*)&FORCE_OUT, (void*)&X_OUT, (void*)&X_REF, (void*)&VEL,
        (void*)&MASS, (void*)&INV_MASS, (void*)&SQRT_INVM, (void*)&PERM,
        (void*)&KE_ACCUM, (void*)&PARAMS, (void*)&SEED_I64, (void*)&RNG_STEP,
        (void*)&FLAG,
        (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS,
        (void*)&sub_step, (void*)&advance_steps, (void*)&baoab_flags
    };
    rc = g_muLaunchKernel(slot->fns[k3_idx], grid3, 1u, 1u, blk3, 1u, 1u, 0u, stream, k3_args, NULL);
    if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_idx], rc);
    return rc;
}

int dpa4c_musa_k3_local_only(
    const double* X, const int32_t* ATYPE, const double* SHIFTS,
    const uint64_t* DESC, int32_t* FLAG,
    int N, int T_ACT, int CAP, int NS, int do_v, int use_jet, void* raw_stream
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }
    int rc = validate_dims(N, T_ACT, CAP, NS, 1);
    if (rc != 0) return rc;
    if (!X || !ATYPE || !SHIFTS || !DESC) {
        set_err("dpa4c_musa_k3_local_only received NULL required device pointer");
        return -1034;
    }
    if (!is_rev_mode(use_jet)) {
        set_err("dpa4c_musa_k3_local_only requires use_jet in 23..26 (got %d)", use_jet);
        return -1024;
    }
    if (!is_fast_path(N, T_ACT, NS) || !is_jet_fast_bounded(N, T_ACT, CAP, NS)) {
        set_err("dpa4c_musa_k3_local_only requires spline_fast bounds (N=%d, T_ACT=%d, CAP=%d, NS=%d)", N, T_ACT, CAP, NS);
        return -1034;
    }
    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    unsigned int grid_x4 = (unsigned int)((N + 3) / 4);
    int k3_loc_idx = is_fuse_ro_bwd_mode(use_jet)
        ? (do_v ? KFN_K3_LOCAL_RO_X4_V1_B128 : KFN_K3_LOCAL_RO_X4_V0_B128)
        : (do_v ? KFN_K3_LOCAL_X4_V1_B128 : KFN_K3_LOCAL_X4_V0_B128);
    void* k3_loc_args[9] = {
        (void*)&X, (void*)&ATYPE, (void*)&SHIFTS, (void*)&DESC, (void*)&FLAG,
        (void*)&N, (void*)&T_ACT, (void*)&CAP, (void*)&NS
    };
    rc = g_muLaunchKernel(
        slot->fns[k3_loc_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
        0u, (MUstream)raw_stream, k3_loc_args, NULL
    );
    if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k3_loc_idx], rc);
    return rc;
}

int dpa4c_musa_k4_trans_baoab_only(
    const double* X_IN, const uint64_t* DESC, double* FORCE_OUT, double* X_OUT, const double* X_REF,
    double* VEL, const double* MASS, const double* INV_MASS, const double* SQRT_INVM, const int64_t* PERM,
    double* KE_ACCUM, const double* PARAMS, const int64_t* SEED_I64, int32_t* RNG_STEP, int32_t* FLAG,
    int N, int CAP, int32_t sub_step, int32_t advance_steps, int32_t baoab_flags, int is_final, void* raw_stream
) {
    if (N == 0) return 0;
    if (N < 0) {
        set_err("Invalid N=%d (expected >= 0)", N);
        return -1030;
    }
    int rc = validate_dims(N, 1, CAP, 1, 1);
    if (rc != 0) return rc;
    if (!X_IN || !DESC || !FORCE_OUT || !X_OUT || !X_REF || !VEL
        || !MASS || !INV_MASS || !SQRT_INVM || !PERM
        || !KE_ACCUM || !PARAMS || !SEED_I64 || !RNG_STEP || !FLAG) {
        set_err("dpa4c_musa_k4_trans_baoab_only received NULL required device pointer");
        return -1034;
    }
    CtxSlot* slot = NULL;
    rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    unsigned int grid_x4 = (unsigned int)((N + 3) / 4);
    int k4t_idx = is_final ? KFN_K4_TRANS_BAOAB_F1_B128 : KFN_K4_TRANS_BAOAB_F0_B128;
    void* k4t_args[20] = {
        (void*)&X_IN, (void*)&DESC, (void*)&FORCE_OUT, (void*)&X_OUT, (void*)&X_REF,
        (void*)&VEL, (void*)&MASS, (void*)&INV_MASS, (void*)&SQRT_INVM, (void*)&PERM,
        (void*)&KE_ACCUM, (void*)&PARAMS, (void*)&SEED_I64, (void*)&RNG_STEP, (void*)&FLAG,
        (void*)&N, (void*)&CAP, (void*)&sub_step, (void*)&advance_steps, (void*)&baoab_flags
    };
    rc = g_muLaunchKernel(
        slot->fns[k4t_idx], grid_x4, 1u, 1u, 128u, 1u, 1u,
        0u, (MUstream)raw_stream, k4t_args, NULL
    );
    if (rc != 0) set_err("muLaunchKernel(%s) failed (rc=%d)", kKernelNames[k4t_idx], rc);
    return rc;
}
