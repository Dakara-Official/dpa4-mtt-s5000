// Native MTT S5000 (PH1 / mp_31) Wave32 MUSA C++ Inference & Fused BAOAB Kernels for DPA4C Nano.
//
// Architecture (ABI 2615 — Round-3 High-Occupancy Zero-Branch K2_WARP_SOA/ASTAT_V2 + Compacted K1_OPT + Atomic-Free K3_LOCAL/K4_TRANSPOSE, 188 Kernels):
//   - Round-3 (:v5-rc3, ABI 2615) High-Occupancy Zero-Branch K2 Family (14 kernels, <= 18.6 KiB static LMS, 0 dyn LMS, 0 inner if, 0 B spill):
//       - `dpa4c_k2_ro_{fwd,bwd}_desc_b128`: DESC-backed 4-atoms/CTA fvec4 ReadoutFwd/Bwd companions (36 B schema).
//       - `dpa4c_k2_wsoa_b2_e{0,1}` (`k2=52`, Fused 64T, 4 atoms/CTA, 6.5 KiB static LMS, uniform LDS64 broadcast, 2-stage LD128 prefetch).
//       - `dpa4c_k2_wsoa_b4_e{0,1}` (`k2=54`, Fused 128T, 16 atoms/CTA, 18.6 KiB static LMS, uniform LDS128 broadcast, 0 SHFL, 40 W/MP).
//       - `dpa4c_k2_fit_wsoa_b4_e{0,1}` (`k2=56`, Decoupled 128T, 16 atoms/CTA, 6.1 KiB static LMS, 0 CTA barriers, LLC-hot ds0/ds1, 48+ W/MP).
//       - `dpa4c_k2_fit_wsoa_b8_e{0,1}` (`k2=58`, Decoupled 128T, 32 atoms/CTA, 12.3 KiB static LMS, 0 CTA barriers, 2x weight reuse, 89.7% FMA mix).
//       - `dpa4c_k2_astat8_v2_e{0,1}` (`k2=60`, Fused 96T, 8 atoms/CTA, 7.8 KiB static LMS, feature-major outer-product FMA + 2-stage LD128 prefetch).
//       - `dpa4c_k2_fit_astat16_v2_e{0,1}` (`k2=62`, Decoupled 192T, 16 atoms/CTA, 6.4 KiB static LMS, 2x L1 weight reuse, reg d0/d1, 60 W/MP).
//   - Round-3 (:v5-rc3, ABI 2615) Compacted K1_OPT + Atomic-Free K3_LOCAL/K4_TRANSPOSE (7 kernels, 0 atomics, 0 G_RED[j], 0 B spill):
//       - `dpa4c_k1_opt_x4_b128` (`use_jet=22`, 128T, 4 atoms/CTA, s_shifts[81] + 32-lane warp-compaction queue, FP64 cutoff).
//       - `dpa4c_k1_opt_rev_x4_b128` (`use_jet=23`, 128T, 4 atoms/CTA, warp-compaction + REV_SLOT -> ACT_REV_P + zero !keep F_EDGE).
//       - `dpa4c_k3_local_x4_v{0,1}_b128` (`use_jet=23`, 128T, 3.5 KiB LMS, single-sided D_ij -> F_EDGE + F_LOCAL + exact -1.0 FP64 virial).
//       - `dpa4c_k4_trans_{efv,baoab_f0,baoab_f1}_b128` (`use_jet=23`, 128T, 0 B LMS, coalesced ACT_REV_P -> F_EDGE gather -> F = F_LOCAL - sum D_ji).
//   - Wave 9 Track A Upgraded Native `.mu` muBLAS Companion Family (`k2m_*`, k2_mode = 50):
//       - `dpa4c_k2m_readout_{fwd,bwd}_b128`: 4 atoms/CTA (128T), vectorized `fvec4` (`LSU.LD/ST.B128`) w/ `s_ro[4][112]`.
//       - `dpa4c_k2m_ep{0,1,2_e0,2_e1,3,4}_b128`: 16 atoms/CTA (128T, grid=(N+15)/16, 8 lanes/atom x 3 fvec4 = 100% coalesced
//         128B lines), convergent `sum_8` in `ep2_e1`, and 3-ptr `ep4` (28 B) paired with in-place B1 `fit_h1.addmm_(fit_h0, w.fw1_t)`.
//   - Wave 9 Track B2 Non-Atomic Spline-First K3_OPT Family (8 kernels, 0 atomics, 0 K4, treg <= 128, 0 B spill):
//       - CTA-cached `s_shifts[81]`, hoisted `G_RED[j]` scalar prefetch, spline-first `c=0..7 + jd` BEFORE `l=0..7`
//         (frees ~16 VGPRs before harmonic loop), minimal anti-B512 fences (7 vs 13), exact FP64 `-0.5` virial:
//       - `use_jet=20`: `dpa4c_k3_opt_x4_{efv_v0,efv_v1,baoab_f0,baoab_f1}_b128`   (4 atoms/CTA, 1W/atom, grid=(N+3)/4)
//       - `use_jet=21`: `dpa4c_k3_opt_x2w2_{efv_v0,efv_v1,baoab_f0,baoab_f1}_b128` (2 atoms/CTA, 2W/atom=64 lanes/atom, grid=(N+1)/2)
//   - Wave 8 (:v5-rc1, ABI 2613) K2_T4X4 (`38/40/42`), K2_ASTAT (`44/46`), Half-List K1/K3 (`j16..19`) preserved.
//   - Wave 8 Vectorized Double-Buffered K2_T4X4 Family (`t4x4_m{8,16,32}_e{0,1}`, k2_mode = 38, 40, 42):
//       - 4x4 (M16/M32, 8.0 FMAs/LDS) & 4x2 (M8, 4.0 FMAs/LDS) register outer-product tiles with bank-conflict-free
//         fvec4/fvec2 LMS (`s_act[96*M_STRIDE]`, `s_w[2*16*96]`, K_TILE=16 -> 42 barriers), saved `s_ro[M][108]`
//         (0 duplicate ReadoutFwd), 0 SHFL in GEMM, 0 B512, 0 BST4, 0 B spill.
//   - Wave 8 Activation-Stationary 3-Warp K2_ASTAT Family (`astat_m{8,16}_e{0,1}`, k2_mode = 44, 46):
//       - 96T (3 warps = 32 cols/warp), M=8/16 atoms in registers reading packed `FW*_PK4` (`LSU_LD_B128`),
//         32-way LMS broadcast `s_act[M][96]`, only 6 CTA barriers total, saved `s_ro[M][108]`, 0 B spill.
//   - Wave 8 Native `.mu` muBLAS Companion Family (`k2m_{readout_fwd,ep0..ep4,readout_bwd}`, k2_mode = 50):
//       - Zero Triton JIT (`TRITON_CACHE=0`), strict FP32 `torch.mm(..., out=)` (`allow_tf32=False`) + 8 tiny native
//         `.mu` ReadoutFwd/epilogue/ReadoutBwd kernels, 100% MUSAGraph-capturable.
//   - Wave 8 Chessboard Half-List K1 + K3 Family (`use_jet = 16, 17, 18, 19`):
//       - `dpa4c_k1_half_spline_b128_x4_{a16,a32}[_edr]`: full-list RED accumulation (16-acc or 32-acc 0-inner-shfl),
//         CTA-shared `s_shifts[27]` & `s_scale8/s_shift8`, compacts exact half-list (chessboard parity for i!=j,
//         lex-positive shift S>0 for self-images i==j), optional FP64-subtracted `EDGE_DR[N, CAP]` `fvec4(ux,uy,uz,r)`.
//       - `dpa4c_k3_half_spline[_edr]_{b128_x4,b64_x2}` + `dpa4c_k3_half_spline_efv_v1_b128_x4`:
//         half edges (`E/2`), full symmetric pair force `f_ij`, exact 2^32 `u64` atomicAdd (`|sumF| == 0.0`),
//         uniform `-1.0` FP64 virial (do_v=1 ALWAYS recomputes exact FP64 d0..d2), paired with self-zeroing K4 unpack.
//   - Wave 7 (:v4-rc2) Double-Buffered SMEM-Weight Transposed K2 Family (`a16w6_e{0,1}`, `a32w6_e{0,1}`):
//       - Cooperative K_TILE=8 double-buffered LSU_LD_B128 weight staging (`u.sw[2 * 832]`, stride-13 inner reads ->
//         0 LSU_LD_B512, 0 LMA_LD_B128_BST4, 0 GEMM SHFL) + 6-warp parallel 32-lane `k2_readout_{fwd,bwd}_wave32` (unioned LMS).
//       - `a16w6`: 16 atoms/CTA, 6 warps (192T), 12 half-warps x 8 cols (1 atom/lane), 13,360 B LMS, <=121 TREG, 0 B spill.
//       - `a32w6`: 32 atoms/CTA, 6 warps (192T), 12 half-warps x 8 cols (2 atoms/lane), 19,504 B LMS, <=132 TREG, 0 B spill.
//   - Wave 7 Newton-3rd-Law Zero-G_RED[j]-Gather K3 + Self-Zeroing K4 Family (`use_jet=14`):
//       - `dpa4c_k3_nogredj_spline_{b128_x4,b64_x2,efv_v1_b128_x4}`: single-sided force g_ij = dE_i/dr_ij (0 G_RED[j] loads,
//         0 s_sc_ji/s_sh_ji, half FLOPs), exact 2^32 fixed-point unsigned 64-bit native atomicAdd (`LSU_ATOM_64_ADD`) on SoA
//         `F_I64[4, P]` (<=512 KiB L2-resident: rows 0..2 forces, row 3 per-atom overflow/NaN flag) -> 100% bit-deterministic.
//       - `dpa4c_k4_{baoab_unpack_f0,baoab_unpack_f1,efv_unpack}_b128`: reads `F_I64[0..2, i]`, zeroes in-place (0 memset launches
//         inside MUSAGraph!), scales by 2^-32 in FP64, and executes exact BAOAB / force writeback.
//       - `dpa4c_k3_spline_1te_baoab_f0_b128_x4_v2` (`use_jet=15`): non-atomic Plan-B hoisted `G_RED[j]` prefetch + slimmed fences.
//   - Wave 5/6 Zero-JET 2-Zone Radial Cubic Hermite Spline Family (512 coarse bins [0,6] + 1024 fine short-r
//     bins [0,1), 192 KiB total, 128 B/bin = 1 L1 line; only 48 KiB hot in L1 for r >= 1.5 A,
//     physical displacement s = r - r_i, 0 HBM JET traffic, bounded N<=16384, T_ACT<=8, CAP<=256, NS<=1024):
//       - `dpa4c_k1_spline_1te_b{64,96,128}`: single-pass 1TE K1, 26-acc early-fold + 43-shuffle reduce-scatter,
//         deferred ACT_NBR scatter with 1 CTA barrier, 944-1,328 B LMS, <=112 TREG, 0 B spill.
//       - `dpa4c_k1_spline_1te_b128_x4`: Wave 6 4-atoms/CTA K1 (1 warp/atom, 0 CTA barriers, 2,064 B LMS, 106 TREG, 0 B spill).
//       - `dpa4c_k12_spline_sn6_b192_e{0,1}`: 2-launch S-tier weapon, unioned 2,224/2,608 B LMS, <=100 TREG, 0 B spill.
//       - `dpa4c_k12_spline_w2_b64_e{0,1}`: 2-launch M-tier weapon (2 atoms/CTA, 1 warp/atom, 0 Stage A/B/C barriers),
//         2,352 B LMS, <=114 TREG, 0 B spill.
//       - `dpa4c_k3_spline_1te_{efv_v0,efv_v1,baoab_f0,baoab_f1}_b{64,96,128}` + `dpa4c_k3_spline_1te_baoab_f0_b128_x4`
//         (4 atoms/CTA, 1 warp/atom, 4-lane amortized Philox+Box-Muller; matches b64/b96/b128 within FP64 reduction
//         associativity <= 5e-16 eV/A): direct derivative contraction, 0 B spill.
//   - Wave 6 SHFL_SYNC K2_B4 Family (`b4w4[_full]_e{0,1}`, `b4w2[_full]_e{0,1}`):
//       - Restores S5000-verified `SHFL_SYNC` PK4 GEMMs (0 `LMA_LD_B128_BST4`) + slim hybrid derivative staging:
//         `e0`/`full_e0` (`DS1_LMS=0`): `B4W4 = 13,232 B (4 CTAs/MP)`, `B4W2 = 6,704 B (8 CTAs/MP)`, 124-128 TREG, 0 B spill;
//         `full_e1` (`DS1_LMS=2`) & `e1` (`DS1_LMS=6`): `B4W4 = 14,256/16,304 B (4 CTAs/MP)`, `B4W2 = 7,216/8,240 B (8/7 CTAs/MP)`.
//   - Full Wave 4 Exact-MLP Fallback Family preserved (`use_jet = 0..11`, 100 existing kernels) for unverified checkpoints.
//
// Compliance:
//   - Strict IEEE FP32 (zero TF32, zero fast-math, zero BF16/FP16) + FP64 coords/forces/E/virial/BAOAB.
//   - MUSA 4.3.8 E-438-2 safe reciprocal & exact Bessel; strict 3-arg `__shfl*_sync` only.
//   - Zero local stack arrays (`private_memory_size == 0` across all 188 kernels).
//   - 100% MUSAGraph-capturable, zero runtime Triton JIT, every kernel param buffer <= 164 B.

#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>

enum Dpa4cDescSlot {
    DESC_FREQS       = 0,
    DESC_W1G         = 1,
    DESC_W1V         = 2,
    DESC_W2          = 3,
    DESC_SCALE8      = 4,
    DESC_SHIFT8      = 5,
    DESC_A1          = 6,
    DESC_A2          = 7,
    DESC_WP2         = 8,
    DESC_FW0_S62     = 9,
    DESC_FW0_S62_T64 = 10,
    DESC_B0_TYPE     = 11,
    DESC_FW1         = 12,
    DESC_FW1_T       = 13,
    DESC_FB1         = 14,
    DESC_FW2         = 15,
    DESC_FW2_T       = 16,
    DESC_FB2         = 17,
    DESC_FW3         = 18,
    DESC_OUT_BIAS    = 19,
    DESC_ACT_NBR     = 20,
    DESC_ACT_CNT     = 21,
    DESC_RED         = 22,
    DESC_G_RED       = 23,
    DESC_ATOM_E      = 24,
    DESC_VIR_SOA     = 25,
    DESC_FW0_PK4     = 26,
    DESC_FW1_PK4     = 27,
    DESC_FW2_PK4     = 28,
    DESC_FW2_T_PK4   = 29,
    DESC_FW1_T_PK4   = 30,
    DESC_FW0_T64_PK4 = 31,
    DESC_JET         = 32,
    DESC_SPLINE_TAB  = 33,
    DESC_F_I64       = 34,
    DESC_EDGE_DR     = 35,
    DESC_ACT_REV_P   = 36,
    DESC_F_EDGE      = 37,
    DESC_F_LOCAL     = 38,
    DESC_FIT_DESC64  = 39,
    DESC_FIT_RO      = 40,
    DESC_FIT_DS0     = 41,
    DESC_FIT_DS1     = 42,
    DESC_COUNT       = 43
};

// Explicit global address-space scalar & 64/128-bit vector types for mp_31 (eliminates AS0 checks!)
typedef float fvec2 __attribute__((ext_vector_type(2), aligned(8), may_alias));
typedef float fvec4 __attribute__((ext_vector_type(4), aligned(16), may_alias));
#if defined(__MUSA_ARCH__) || defined(DPA4C_DEVICE_ONLY)
typedef float   gfloat  __attribute__((address_space(1)));
typedef double  gdouble __attribute__((address_space(1)));
typedef int32_t gint32  __attribute__((address_space(1)));
typedef fvec2   gvec2   __attribute__((address_space(1)));
typedef fvec4   gvec4   __attribute__((address_space(1)));
#else
typedef float   gfloat;
typedef double  gdouble;
typedef int32_t gint32;
typedef fvec2   gvec2;
typedef fvec4   gvec4;
#endif

namespace {

static_assert(sizeof(uintptr_t) == sizeof(uint64_t), "Expected 64-bit device pointers");

template <typename PtrT>
__device__ __forceinline__ PtrT desc_ptr(const uint64_t* __restrict__ desc, int slot) {
    return reinterpret_cast<PtrT>(static_cast<uintptr_t>(desc[slot]));
}

// ---------------------------------------------------------------------------
// Safe 3-argument Wave32 & 8-lane subgroup shuffle primitives (MUSA 4.3.8/5.2)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float shfl_8(float val, int src_lane8) {
    int base = (threadIdx.x & 31) & ~7;
    return __shfl_sync(0xffffffffu, val, base | src_lane8);
}

__device__ __forceinline__ float shfl_4(float val, int src_lane4) {
    int base = (threadIdx.x & 31) & ~3;
    return __shfl_sync(0xffffffffu, val, base | src_lane4);
}

// Standard C99/IEEE exp2f lowers to native mp_31 hardware EXP2_FF (6 ops vs 22-op software expf!)
// Verified on 2M points in [-20, 20]: max |exp2f_sig - f64| = 9.10e-8 (<= expf's 9.15e-8!).
__device__ __forceinline__ float sigmoid_fast(float g) {
    return 1.0f / (1.0f + exp2f(-g * 1.4426950408889634f));
}

__device__ __forceinline__ float sum_8(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    return val;
}

__device__ __forceinline__ float sum_32(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    return val;
}

// FP64 shuffles use two 32-bit transfers. Subgroups keep the atom bits fixed.
template<int First, int End>
__device__ __forceinline__ double xor_sum64(double x) {
    #pragma unroll
    for (int m = First; m < End; m <<= 1) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), m);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), m);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

__device__ __forceinline__ double wsum64_3arg(double x) {
    return xor_sum64<1, 32>(x);
}

__device__ __forceinline__ double energy_product(float h2, float w3) {
    return static_cast<double>(h2) * static_cast<double>(w3);
}

__device__ __forceinline__ double energy_96(float a, float b, float c, float wa, float wb, float wc) {
    return wsum64_3arg(energy_product(a, wa) + energy_product(b, wb) + energy_product(c, wc));
}

// Map 0..15 to ternary digits 0/1. No three offsets form a wide LMS burst.
__device__ __forceinline__ int energy_slot(int i) {
    return (i & 1) + 3 * ((i >> 1) & 1) + 9 * ((i >> 2) & 1) + 27 * (i >> 3);
}

template <bool WARP_SYNC_ONLY>
__device__ __forceinline__ void k2_barrier() {
    if constexpr (WARP_SYNC_ONLY) {
        __syncwarp(0xffffffffu);
    } else {
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Exact branchless E-438-2-safe Bessel basis & derivative (|z| < 0.25 Taylor)
// ---------------------------------------------------------------------------
template <bool JET>
__device__ __forceinline__ float bessel_core(
    float r, float fk, bool valid, float& dphi_out
) {
    float k = valid ? fk : 0.0f;
    float z = (valid ? r : 0.0f) * k;
    bool sm = fabsf(z) < 0.25f;
    float x = sm ? z : 0.0f;
    float y = sm ? 1.0f : z;  // E-438-2 safe non-zero denominator
    float t = x * x;
    float rbf_t = 1.0f + t * (-1.0f / 6.0f + t * (1.0f / 120.0f
                 + t * (-1.0f / 5040.0f + t * (1.0f / 362880.0f))));
    float sz = sinf(y);
    float inv_y = 1.0f / y;
    float val = sm ? rbf_t : (sz * inv_y);
    if constexpr (JET) {
        float drbf_t = x * (-1.0f / 3.0f + t * (1.0f / 30.0f
                      + t * (-1.0f / 840.0f + t * (1.0f / 45360.0f))));
        float cz = cosf(y);
        float drbf_s = (y * cz - sz) * (inv_y * inv_y);
        dphi_out = valid ? ((k * k) * (sm ? drbf_t : drbf_s)) : 0.0f;
    }
    return valid ? (k * val) : 0.0f;
}

__device__ __forceinline__ float bessel_primal(float r, float fk, bool valid) {
    float unused = 0.0f;
    return bessel_core<false>(r, fk, valid, unused);
}

__device__ __forceinline__ void bessel_jet(
    float r, float fk, bool valid, float& phi, float& dphi
) {
    phi = bessel_core<true>(r, fk, valid, dphi);
}

// 0-ULP identical Bessel jet with unlikely Taylor guard (0 Taylor ops on physical r >= 0.5 A) + sincosf
__device__ __forceinline__ void bessel_jet_exact(
    float r, float fk, float fk2, bool valid, float& phi, float& dphi
) {
    float k = valid ? fk : 0.0f;
    float z = (valid ? r : 0.0f) * k;
    bool sm = fabsf(z) < 0.25f;
    float val, drbf;
    if (__builtin_expect(sm, 0)) {
        float t = z * z;
        val = 1.0f + t * (-1.0f / 6.0f + t * (1.0f / 120.0f
              + t * (-1.0f / 5040.0f + t * (1.0f / 362880.0f))));
        drbf = z * (-1.0f / 3.0f + t * (1.0f / 30.0f
              + t * (-1.0f / 840.0f + t * (1.0f / 45360.0f))));
    } else {
        float y = sm ? 1.0f : z;  // E-438-2 safe non-zero denominator even under if-convert
        float sz, cz;
        sincosf(y, &sz, &cz);
        float inv_y = 1.0f / y;
        val = sz * inv_y;
        drbf = (y * cz - sz) * (inv_y * inv_y);
    }
    phi  = valid ? (k * val) : 0.0f;
    dphi = valid ? (fk2 * drbf) : 0.0f;
}

// Branchless spherical harmonic evaluation for lane l in [0..7]
__device__ __forceinline__ float harmonic_lane(int l, float ux, float uy, float uz) {
    float h0 = ux;
    float h1 = uy;
    float h2 = uz;
    float h3 = 1.7320508075688772f * ux * uy;
    float h4 = 1.7320508075688772f * uy * uz;
    float h5 = 0.5f * (3.0f * uz * uz - (ux * ux + uy * uy + uz * uz));
    float h6 = 1.7320508075688772f * ux * uz;
    float h7 = 0.8660254037844386f * (ux * ux - uy * uy);
    float lo = (l < 2) ? ((l == 0) ? h0 : h1) : ((l == 2) ? h2 : h3);
    float hi = (l < 6) ? ((l == 4) ? h4 : h5) : ((l == 6) ? h6 : h7);
    return (l < 4) ? lo : hi;
}

// Branchless packed-integer upper-triangular 4x4 pair index helpers (0 <= ca <= cb <= 3 <-> idx in [0..9])
__device__ __forceinline__ void tri4_unpack(int idx, int& ca, int& cb) {
    constexpr uint32_t CA = (1u << 8)  | (1u << 10) | (1u << 12)
                          | (2u << 14) | (2u << 16) | (3u << 18);
    constexpr uint32_t CB = (1u << 2)  | (2u << 4)  | (3u << 6)
                          | (1u << 8)  | (2u << 10) | (3u << 12)
                          | (2u << 14) | (3u << 16) | (3u << 18);
    int sh = idx << 1;
    ca = static_cast<int>((CA >> sh) & 3u);
    cb = static_cast<int>((CB >> sh) & 3u);
}

__device__ __forceinline__ int tri4_pack_ordered(int ca, int cb) {
    return cb + ((ca * (7 - ca)) >> 1);
}

__device__ __forceinline__ int tri4_pack_sym(int c1, int c2) {
    int lo = (c1 < c2) ? c1 : c2;
    int hi = (c1 < c2) ? c2 : c1;
    return tri4_pack_ordered(lo, hi);
}

// FIT_RO[96..107] is {inv_d0, inv_dp, p[5], q[5]}. Pin the shared
// vector reads so LSO cannot regroup p and q at a 20-byte pitch.
struct K2PQ {
    float p0, p1, p2, p3, p4;
    float q0, q1, q2, q3, q4;
};

__device__ __forceinline__ K2PQ k2_load_pq(const float* spq) {
    const fvec2 a = *reinterpret_cast<const fvec2*>(spq + 2);
    asm volatile("" ::: "memory");
    const fvec4 b = *reinterpret_cast<const fvec4*>(spq + 4);
    const fvec4 c = *reinterpret_cast<const fvec4*>(spq + 8);
    return {a.x, a.y, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w};
}

// Traceless symmetric 3x3 quadrupole tensor Q row (`axis` in {0=x, 1=y, 2=z}) from 5 irrep coords
__device__ __forceinline__ void q_row_from_pq(
    const K2PQ& pq, int r, int axis, float& qx, float& qy, float& qz
) {
    const float inv_s2 = 0.7071067811865475f;
    const float inv_s6 = 0.4082482904638631f;
    float p0 = r ? pq.q0 : pq.p0, p1 = r ? pq.q1 : pq.p1, p2 = r ? pq.q2 : pq.p2;
    float p3 = r ? pq.q3 : pq.p3, p4 = r ? pq.q4 : pq.p4;
    float q_xy = p0 * inv_s2;
    float q_yz = p1 * inv_s2;
    float q_xz = p3 * inv_s2;
    float q_xx = -p2 * inv_s6 + p4 * inv_s2;
    float q_yy = -p2 * inv_s6 - p4 * inv_s2;
    float q_zz = 2.0f * p2 * inv_s6;
    qx = (axis == 0) ? q_xx : ((axis == 1) ? q_xy : q_xz);
    qy = (axis == 0) ? q_xy : ((axis == 1) ? q_yy : q_yz);
    qz = (axis == 0) ? q_xz : ((axis == 1) ? q_yz : q_zz);
}

__device__ __forceinline__ unsigned long long f32_to_u64_rn(float v) {
#if defined(__MUSA_ARCH__) || defined(DPA4C_DEVICE_ONLY)
    return static_cast<unsigned long long>(__float2ll_rn(v));
#else
    return static_cast<unsigned long long>(llrintf(v));
#endif
}

__device__ __forceinline__ unsigned long long wsum_u64_3arg(unsigned long long u) {
    uint32_t lo = static_cast<uint32_t>(u);
    uint32_t hi = static_cast<uint32_t>(u >> 32);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        uint32_t olo = __shfl_xor_sync(0xffffffffu, lo, off);
        uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi, off);
        u += (static_cast<unsigned long long>(ohi) << 32) | static_cast<unsigned long long>(olo);
        lo = static_cast<uint32_t>(u);
        hi = static_cast<uint32_t>(u >> 32);
    }
    return u;
}

// ---------------------------------------------------------------------------
// Bit-exact Random123 Philox-4x32-10 + FP32 Box-Muller -> 3 FP64 Gaussians
// ---------------------------------------------------------------------------
__device__ __forceinline__ void philox4x32_10_gauss3(
    int64_t idx_i64, uint32_t step_u32, int64_t seed_lo_i64, int64_t seed_hi_i64,
    double& z0, double& z1, double& z2
) {
    uint32_t c0 = static_cast<uint32_t>(idx_i64);
    uint32_t c1 = step_u32;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed_lo_i64);
    uint32_t k1 = static_cast<uint32_t>(seed_hi_i64);

    const uint64_t m0 = 0xD2511F53ULL;
    const uint64_t m1 = 0xCD9E8D57ULL;
    const uint32_t w0 = 0x9E3779B9u;
    const uint32_t w1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(c0) * m0;
        uint64_t p1 = static_cast<uint64_t>(c2) * m1;
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += w0;
        k1 += w1;
    }

    const double inv2p32 = 2.3283064365386963e-10;
    float u1 = fminf(fmaxf(static_cast<float>((static_cast<double>(c0) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);
    float u2 = fminf(fmaxf(static_cast<float>((static_cast<double>(c1) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);
    float u3 = fminf(fmaxf(static_cast<float>((static_cast<double>(c2) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);
    float u4 = fminf(fmaxf(static_cast<float>((static_cast<double>(c3) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);

    const float two_pi = 6.283185307179586f;
    float r1 = sqrtf(-2.0f * logf(u1));
    float th1 = two_pi * u2;
    float r2 = sqrtf(-2.0f * logf(u3));
    float th2 = two_pi * u4;

    z0 = static_cast<double>(r1 * cosf(th1));
    z1 = static_cast<double>(r1 * sinf(th1));
    z2 = static_cast<double>(r2 * cosf(th2));
}

// ===========================================================================
// Kernel 1 Core: Edge Forward (AS1 + __ballot_sync/__popc + Warp-Tail Break)
//   - WRITE_RED_GLOBAL=true : writes RED[i, 48] to global memory (standalone K1)
//   - WRITE_RED_GLOBAL=false: writes RED[0..41] to LMS `s_red_out` (fused K12!)
//   - WRITE_JET=true        : P4 Cached Radial Jet -> coalesced `gvec2{rad_c, drad_c}`
// ===========================================================================
template <int BLK_T, bool FAST_PATH, bool WRITE_RED_GLOBAL, bool WRITE_JET>
__device__ __forceinline__ void k1_edge_fwd_core(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS,
    float* s_freqs,
    float* s_w1g,
    float* s_w1v,
    float* s_w2,
    float* s_sc_ij,
    float* s_sh_ij,
    int* s_warp_tot,
    int32_t* s_act_tj,
    float* s_act_dx,
    float* s_act_dy,
    float* s_act_dz,
    float* s_out,
    float* s_red_out,
    int& ti_out
) {
    constexpr int NUM_WARPS = BLK_T / 32;
    constexpr int GROUPS = BLK_T / 8;

    int i = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int64_t i64 = static_cast<int64_t>(i);
    int64_t cap64 = static_cast<int64_t>(CAP);

    const gfloat* __restrict__ FREQS   = desc_ptr<const gfloat*>(DESC, DESC_FREQS);
    const gfloat* __restrict__ W1G     = desc_ptr<const gfloat*>(DESC, DESC_W1G);
    const gfloat* __restrict__ W1V     = desc_ptr<const gfloat*>(DESC, DESC_W1V);
    const gfloat* __restrict__ W2      = desc_ptr<const gfloat*>(DESC, DESC_W2);
    const gfloat* __restrict__ SCALE8  = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8  = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    gint32* __restrict__ ACT_NBR       = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32* __restrict__ ACT_CNT       = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gfloat* __restrict__ RED           = desc_ptr<gfloat*>(DESC, DESC_RED);
    gvec2*  __restrict__ JET_V2        = WRITE_JET ? desc_ptr<gvec2*>(DESC, DESC_JET) : nullptr;

    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    ti_out = ti;
    if (!ti_ok && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);

    const bool cache_pair = FAST_PATH ? true : (T_ACT > 0 && T_ACT <= 32);
    const bool pack_tj    = FAST_PATH ? true : ((N <= 16384) && (T_ACT > 0) && (T_ACT <= 256));

    // Preload radial weights (976 floats = 3.8 KiB) + row `ti` of SCALE8/SHIFT8
    if (tid < 16) s_freqs[tid] = FREQS[tid];
    for (int k = tid; k < 384; k += BLK_T) {
        s_w1g[k] = W1G[k];
        s_w1v[k] = W1V[k];
    }
    for (int k = tid; k < 192; k += BLK_T) {
        s_w2[k] = W2[k];
    }
    if (cache_pair) {
        int n_pair = T_ACT * 8;
        int64_t row_off = static_cast<int64_t>(ti) * n_pair;
        for (int k = tid; k < n_pair; k += BLK_T) {
            s_sc_ij[k] = SCALE8[row_off + k];
            s_sh_ij[k] = SHIFT8[row_off + k];
        }
    }
    __syncthreads();

    double xi = X[i64 * 3 + 0];
    double yi = X[i64 * 3 + 1];
    double zi = X[i64 * 3 + 2];
    int cnt_raw = CNT[i];
    if ((cnt_raw < 0 || cnt_raw > CAP) && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    int64_t cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? cap64 : static_cast<int64_t>(cnt_raw));

    // Pass 1: 2-barrier-per-tile ballot/popcount active-edge compaction
    const uint32_t lane_incl_mask = 0xffffffffu >> (31 - lane);
    int carry = 0;
    for (int64_t base = 0; base < cnt; base += BLK_T) {
        int64_t p = base + tid;
        int keep = 0;
        int32_t act_packed = 0;
        int tj = 0;
        float dx_f = 0.0f, dy_f = 0.0f, dz_f = 0.0f;
        if (p < cnt) {
            int32_t packed = NBR[i64 * cap64 + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            if (idx_ok) {
                double dx64 = (X[static_cast<int64_t>(j) * 3 + 0] - xi) + SHIFTS[static_cast<int64_t>(sid) * 3 + 0];
                double dy64 = (X[static_cast<int64_t>(j) * 3 + 1] - yi) + SHIFTS[static_cast<int64_t>(sid) * 3 + 1];
                double dz64 = (X[static_cast<int64_t>(j) * 3 + 2] - zi) + SHIFTS[static_cast<int64_t>(sid) * 3 + 2];
                double r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;
                keep = (r2_64 > 0.0 && r2_64 <= 36.0) ? 1 : 0;
                if (keep) {
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    tj = tj_ok ? tj_raw : 0;
                    dx_f = static_cast<float>(dx64);
                    dy_f = static_cast<float>(dy64);
                    dz_f = static_cast<float>(dz64);
                    act_packed = pack_tj
                        ? static_cast<int32_t>(
                            (static_cast<uint32_t>(tj) << 24)
                            | (static_cast<uint32_t>(j) << 10)
                            | static_cast<uint32_t>(sid)
                          )
                        : packed;
                }
            } else if (ERR_FLAG != nullptr) {
                atomicMax(ERR_FLAG, 3);
            }
        }

        // Single-instruction Wave32 ballot + popcount inclusive scan (replaces 5 shfl_up!)
        uint32_t bmask = __ballot_sync(0xffffffffu, keep);
        int w_scan = __popc(bmask & lane_incl_mask);
        if (lane == 31) s_warp_tot[warp] = __popc(bmask);
        __syncthreads();  // Barrier #1: warp totals visible

        int prev = 0;
        int tile_tot = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            int wt = s_warp_tot[w];
            if (w < warp) prev += wt;
            tile_tot += wt;
        }
        int prefix = prev + w_scan;
        if (keep) {
            int64_t dst = static_cast<int64_t>(carry) + prefix - 1;
            if (dst < cap64) {
                ACT_NBR[i64 * cap64 + dst] = act_packed;
                if (dst < 256) {
                    s_act_tj[dst] = tj;
                    s_act_dx[dst] = dx_f;
                    s_act_dy[dst] = dy_f;
                    s_act_dz[dst] = dz_f;
                }
            }
        }
        carry += tile_tot;
        __syncthreads();  // Barrier #2: protects s_warp_tot & commits s_act_*
    }

    int act_cnt = (carry < CAP) ? carry : CAP;
    if (tid == 0) ACT_CNT[i] = act_cnt;

    // Pass 2: 8-lane-per-edge radial MLP + exact 8x4 angular moments
    int grp = tid >> 3;  // 0..(GROUPS-1)
    int l = tid & 7;     // 0..7
    int warp_grp0 = grp & ~3;  // Uniform across all 32 lanes of a Wave32 (4 groups/warp)

    float acc_d0 = 0.0f;
    float acc_dp = 0.0f;
    float acc_s0 = 0.0f;
    float acc_ang0 = 0.0f;
    float acc_ang1 = 0.0f;
    float acc_ang2 = 0.0f;
    float acc_ang3 = 0.0f;

    float fk0 = s_freqs[l];
    float fk1 = s_freqs[l + 8];

    int64_t act_cnt64 = static_cast<int64_t>(act_cnt);
    for (int64_t e_base = 0; e_base < act_cnt64; e_base += GROUPS) {
        // Warp-uniform tail exit: skips completely empty trailing waves without losing convergence!
        if (e_base + warp_grp0 >= act_cnt64) break;

        int64_t e = e_base + grp;
        bool valid = (e < act_cnt64);
        int tj = 0;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        if (valid) {
            if (e < 256) {
                tj = s_act_tj[e];
                dx = s_act_dx[e];
                dy = s_act_dy[e];
                dz = s_act_dz[e];
            } else {
                uint32_t ap = static_cast<uint32_t>(ACT_NBR[i64 * cap64 + e]);
                int j = pack_tj ? static_cast<int>((ap >> 10) & 0x3FFFu) : static_cast<int>(ap >> 10);
                int sid = static_cast<int>(ap & 0x3FFu);
                int64_t j64 = static_cast<int64_t>(j);
                dx = static_cast<float>((X[j64 * 3 + 0] - xi) + SHIFTS[static_cast<int64_t>(sid) * 3 + 0]);
                dy = static_cast<float>((X[j64 * 3 + 1] - yi) + SHIFTS[static_cast<int64_t>(sid) * 3 + 1]);
                dz = static_cast<float>((X[j64 * 3 + 2] - zi) + SHIFTS[static_cast<int64_t>(sid) * 3 + 2]);
                if (pack_tj) {
                    tj = static_cast<int>(ap >> 24);
                } else {
                    int tj_raw = ATYPE[j64];
                    tj = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT)) ? tj_raw : 0;
                }
            }
        }
        float r2 = dx * dx + dy * dy + dz * dz;
        float safe_r = sqrtf(valid ? (r2 + 1.0e-14f) : 1.0f);
        float inv_r = valid ? (1.0f / safe_r) : 0.0f;
        float ux = dx * inv_r;
        float uy = dy * inv_r;
        float uz = dz * inv_r;

        float u = fminf(fmaxf((6.0f - safe_r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - u;
        float u2 = u * u;
        float u4 = u2 * u2;
        float env = valid ? (u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;

        float rad_c = 0.0f;
        if constexpr (WRITE_JET) {
            float phi0, dphi0, phi1, dphi1;
            bessel_jet(safe_r, fk0, valid, phi0, dphi0);
            bessel_jet(safe_r, fk1, valid, phi1, dphi1);

            // Layer 1: 16 -> 24 gate + 24 val (primal + radial tangent)
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f;
            float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f;
            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float p0 = shfl_8(phi0, src);
                float dp0 = shfl_8(dphi0, src);
                float p1 = shfl_8(phi1, src);
                float dp1 = shfl_8(dphi1, src);

                int off0 = src * 24 + l;
                float wg00 = s_w1g[off0 + 0], wg01 = s_w1g[off0 + 8], wg02 = s_w1g[off0 + 16];
                float wv00 = s_w1v[off0 + 0], wv01 = s_w1v[off0 + 8], wv02 = s_w1v[off0 + 16];
                g0 = fmaf(p0, wg00, g0); g1 = fmaf(p0, wg01, g1); g2 = fmaf(p0, wg02, g2);
                v0 = fmaf(p0, wv00, v0); v1 = fmaf(p0, wv01, v1); v2 = fmaf(p0, wv02, v2);
                dg0 = fmaf(dp0, wg00, dg0); dg1 = fmaf(dp0, wg01, dg1); dg2 = fmaf(dp0, wg02, dg2);
                dv0 = fmaf(dp0, wv00, dv0); dv1 = fmaf(dp0, wv01, dv1); dv2 = fmaf(dp0, wv02, dv2);

                int off1 = (src + 8) * 24 + l;
                float wg10 = s_w1g[off1 + 0], wg11 = s_w1g[off1 + 8], wg12 = s_w1g[off1 + 16];
                float wv10 = s_w1v[off1 + 0], wv11 = s_w1v[off1 + 8], wv12 = s_w1v[off1 + 16];
                g0 = fmaf(p1, wg10, g0); g1 = fmaf(p1, wg11, g1); g2 = fmaf(p1, wg12, g2);
                v0 = fmaf(p1, wv10, v0); v1 = fmaf(p1, wv11, v1); v2 = fmaf(p1, wv12, v2);
                dg0 = fmaf(dp1, wg10, dg0); dg1 = fmaf(dp1, wg11, dg1); dg2 = fmaf(dp1, wg12, dg2);
                dv0 = fmaf(dp1, wv10, dv0); dv1 = fmaf(dp1, wv11, dv1); dv2 = fmaf(dp1, wv12, dv2);
            }

            float sg0 = 1.0f / (1.0f + expf(-g0));
            float sg1 = 1.0f / (1.0f + expf(-g1));
            float sg2 = 1.0f / (1.0f + expf(-g2));
            float a0 = g0 * sg0, da0 = sg0 * (1.0f + g0 * (1.0f - sg0)) * dg0;
            float a1 = g1 * sg1, da1 = sg1 * (1.0f + g1 * (1.0f - sg1)) * dg1;
            float a2 = g2 * sg2, da2 = sg2 * (1.0f + g2 * (1.0f - sg2)) * dg2;

            float h0 = a0 * v0, dh0 = fmaf(da0, v0, a0 * dv0);
            float h1 = a1 * v1, dh1 = fmaf(da1, v1, a1 * dv1);
            float h2 = a2 * v2, dh2 = fmaf(da2, v2, a2 * dv2);

            // Layer 2: 24 -> 8 (primal + radial tangent)
            float drad_c = 0.0f;
            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float sh0 = shfl_8(h0, src), sdh0 = shfl_8(dh0, src);
                float sh1 = shfl_8(h1, src), sdh1 = shfl_8(dh1, src);
                float sh2 = shfl_8(h2, src), sdh2 = shfl_8(dh2, src);
                float w0 = s_w2[(src + 0) * 8 + l];
                float w1 = s_w2[(src + 8) * 8 + l];
                float w2 = s_w2[(src + 16) * 8 + l];
                rad_c  = fmaf(sh0, w0, rad_c);
                rad_c  = fmaf(sh1, w1, rad_c);
                rad_c  = fmaf(sh2, w2, rad_c);
                drad_c = fmaf(sdh0, w0, drad_c);
                drad_c = fmaf(sdh1, w1, drad_c);
                drad_c = fmaf(sdh2, w2, drad_c);
            }
            if (valid) {
                JET_V2[(i64 * cap64 + e) * 8 + l] = fvec2{rad_c, drad_c};
            }
        } else {
            float phi0 = bessel_primal(safe_r, fk0, valid);
            float phi1 = bessel_primal(safe_r, fk1, valid);

            // Layer 1: 16 -> 24 gate + 24 val (3 neurons per lane)
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float p0 = shfl_8(phi0, src);
                float p1 = shfl_8(phi1, src);
                int off0 = src * 24 + l;
                int off1 = (src + 8) * 24 + l;
                g0 = fmaf(p0, s_w1g[off0 + 0], g0);
                g1 = fmaf(p0, s_w1g[off0 + 8], g1);
                g2 = fmaf(p0, s_w1g[off0 + 16], g2);
                v0 = fmaf(p0, s_w1v[off0 + 0], v0);
                v1 = fmaf(p0, s_w1v[off0 + 8], v1);
                v2 = fmaf(p0, s_w1v[off0 + 16], v2);

                g0 = fmaf(p1, s_w1g[off1 + 0], g0);
                g1 = fmaf(p1, s_w1g[off1 + 8], g1);
                g2 = fmaf(p1, s_w1g[off1 + 16], g2);
                v0 = fmaf(p1, s_w1v[off1 + 0], v0);
                v1 = fmaf(p1, s_w1v[off1 + 8], v1);
                v2 = fmaf(p1, s_w1v[off1 + 16], v2);
            }

            float sg0 = 1.0f / (1.0f + expf(-g0));
            float sg1 = 1.0f / (1.0f + expf(-g1));
            float sg2 = 1.0f / (1.0f + expf(-g2));
            float h0 = (g0 * sg0) * v0;
            float h1 = (g1 * sg1) * v1;
            float h2 = (g2 * sg2) * v2;

            // Layer 2: 24 -> 8
            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float a0 = shfl_8(h0, src);
                float a1 = shfl_8(h1, src);
                float a2 = shfl_8(h2, src);
                rad_c = fmaf(a0, s_w2[(src + 0) * 8 + l], rad_c);
                rad_c = fmaf(a1, s_w2[(src + 8) * 8 + l], rad_c);
                rad_c = fmaf(a2, s_w2[(src + 16) * 8 + l], rad_c);
            }
        }

        float sc = 0.0f, sh = 0.0f;
        if (cache_pair) {
            int k_off = tj * 8 + l;
            sc = valid ? s_sc_ij[k_off] : 0.0f;
            sh = valid ? s_sh_ij[k_off] : 0.0f;
        } else if (valid) {
            int64_t off = (static_cast<int64_t>(ti) * T_ACT + tj) * 8 + l;
            sc = SCALE8[off];
            sh = SHIFT8[off];
        }
        float amp_c = valid ? (fmaf(rad_c, sc, sh) * env) : 0.0f;

        acc_s0 += amp_c;
        if (l == 0) {
            float e2 = env * env;
            acc_d0 += e2;
            acc_dp += e2 * e2;
        }

        float ae_c = amp_c * env;
        float ae0 = shfl_8(ae_c, 0);
        float ae1 = shfl_8(ae_c, 1);
        float ae2 = shfl_8(ae_c, 2);
        float ae3 = shfl_8(ae_c, 3);
        float bl = harmonic_lane(l, ux, uy, uz);
        acc_ang0 = fmaf(bl, ae0, acc_ang0);
        acc_ang1 = fmaf(bl, ae1, acc_ang1);
        acc_ang2 = fmaf(bl, ae2, acc_ang2);
        acc_ang3 = fmaf(bl, ae3, acc_ang3);
    }

    // Deterministic reduction across GROUPS edge-groups -> RED[i, 48] or s_red_out[48]
    int base_o = grp * 48;
    s_out[base_o + l * 4 + 0] = acc_ang0;
    s_out[base_o + l * 4 + 1] = acc_ang1;
    s_out[base_o + l * 4 + 2] = acc_ang2;
    s_out[base_o + l * 4 + 3] = acc_ang3;
    s_out[base_o + 32 + l] = acc_s0;
    if (l == 0) {
        s_out[base_o + 40] = acc_d0;
        s_out[base_o + 41] = acc_dp;
    }
    __syncthreads();

    if (tid < 48) {
        float val = 0.0f;
        if (tid < 42) {
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                val += s_out[g * 48 + tid];
            }
        }
        if constexpr (WRITE_RED_GLOBAL) {
            RED[i64 * 48 + tid] = val;
        } else {
            s_red_out[tid] = val;
        }
    }
}

// ===========================================================================
// Wave 4 (:v3-rc4) Slim Bounded 8-Lane K1 Jet Core (`N<=16384, T_ACT<=8, CAP<=256`)
//   - Unioned LMS (7,776 B AoS / 8,800 B SoA), fvec4 w1p[8][24], EXP2_FF SwiGLU,
//     exact sincosf + unlikely Taylor Bessel, warp-XOR partial reduction!
//   - Shared with fused `dpa4c_k12_sn6_jet_b192_e{0,1}` (`FUSE_K2=true`, 192T = 6 warps).
// ===========================================================================
template <int BLK_T>
union __align__(16) K1FastLms {
    struct __align__(16) {
        float freqs[16];
        fvec4 w1p[8][24];
        float w2[24 * 8];
        float sc_ij[64];
        float sh_ij[64];
        float dx[256];
        float dy[256];
        float dz[256];
        uint8_t tj[256];
        int warp_tot[BLK_T / 32];
    } w;
    float out[BLK_T / 32][42];
};

template <int BLK_T, bool UNROLL_FULL, bool SOA_JET, bool FUSE_K2>
__device__ __forceinline__ void k1_edge_fwd_bounded_jet_core(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS,
    K1FastLms<BLK_T>& u,
    float (*jr)[SOA_JET ? (BLK_T / 8) : 1],
    float (*jd)[SOA_JET ? (BLK_T / 8) : 1],
    float* s_red,
    int& type_i_out
) {
    constexpr int NUM_WARPS = BLK_T / 32;
    constexpr int GROUPS = BLK_T / 8;

    int i = blockIdx.x;
    if (i >= N) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row = i * CAP;  // Guaranteed <= 16383 * 256 = 4,194,048 (signed int32 safe)

    const gfloat* __restrict__ FREQS  = desc_ptr<const gfloat*>(DESC, DESC_FREQS);
    const gfloat* __restrict__ W1G    = desc_ptr<const gfloat*>(DESC, DESC_W1G);
    const gfloat* __restrict__ W1V    = desc_ptr<const gfloat*>(DESC, DESC_W1V);
    const gfloat* __restrict__ W2     = desc_ptr<const gfloat*>(DESC, DESC_W2);
    const gfloat* __restrict__ SCALE8 = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8 = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    gint32* __restrict__ ACT_NBR      = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32* __restrict__ ACT_CNT      = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gfloat* __restrict__ RED          = desc_ptr<gfloat*>(DESC, DESC_RED);
    gvec2*  __restrict__ JET_V2       = desc_ptr<gvec2*>(DESC, DESC_JET);

    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    if (!ti_ok && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    type_i_out = ti;

    if (tid < 16) u.w.freqs[tid] = FREQS[tid];
    for (int k = tid; k < 192; k += BLK_T) {
        int s = k / 24;
        int h = k - s * 24;
        u.w.w1p[s][h] = fvec4{
            W1G[s * 24 + h], W1V[s * 24 + h],
            W1G[(s + 8) * 24 + h], W1V[(s + 8) * 24 + h]
        };
    }
    for (int k = tid; k < 192; k += BLK_T) {
        u.w.w2[k] = W2[k];
    }
    {
        int n_pair = T_ACT * 8;
        int row_off = ti * n_pair;
        if (tid < n_pair) {
            u.w.sc_ij[tid] = SCALE8[row_off + tid];
            u.w.sh_ij[tid] = SHIFT8[row_off + tid];
        }
    }
    __syncthreads();

    double xi = X[i * 3 + 0];
    double yi = X[i * 3 + 1];
    double zi = X[i * 3 + 2];
    int cnt_raw = CNT[i];
    if ((cnt_raw < 0 || cnt_raw > CAP) && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);

    // Pass 1: 2-barrier-per-tile ballot/popcount active-edge compaction (CAP <= 256 -> always fits in LMS)
    const uint32_t lane_incl_mask = 0xffffffffu >> (31 - lane);
    int carry = 0;
    for (int base = 0; base < cnt; base += BLK_T) {
        int p = base + tid;
        int keep = 0;
        int32_t act_packed = 0;
        int tj = 0;
        float dx_f = 0.0f, dy_f = 0.0f, dz_f = 0.0f;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            if (idx_ok) {
                double dx64 = (X[j * 3 + 0] - xi) + SHIFTS[sid * 3 + 0];
                double dy64 = (X[j * 3 + 1] - yi) + SHIFTS[sid * 3 + 1];
                double dz64 = (X[j * 3 + 2] - zi) + SHIFTS[sid * 3 + 2];
                double r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;
                keep = (r2_64 > 0.0 && r2_64 <= 36.0) ? 1 : 0;
                if (keep) {
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    tj = tj_ok ? tj_raw : 0;
                    dx_f = static_cast<float>(dx64);
                    dy_f = static_cast<float>(dy64);
                    dz_f = static_cast<float>(dz64);
                    act_packed = static_cast<int32_t>(
                        (static_cast<uint32_t>(tj) << 24)
                        | (static_cast<uint32_t>(j) << 10)
                        | static_cast<uint32_t>(sid)
                    );
                }
            } else if (ERR_FLAG != nullptr) {
                atomicMax(ERR_FLAG, 3);
            }
        }

        uint32_t bmask = __ballot_sync(0xffffffffu, keep);
        int w_scan = __popc(bmask & lane_incl_mask);
        if (lane == 31) u.w.warp_tot[warp] = __popc(bmask);
        __syncthreads();

        int prev = 0;
        int tile_tot = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            int wt = u.w.warp_tot[w];
            if (w < warp) prev += wt;
            tile_tot += wt;
        }
        int prefix = prev + w_scan;
        if (keep) {
            int dst = carry + prefix - 1;
            if (dst < CAP) {
                ACT_NBR[row + dst] = act_packed;
                u.w.tj[dst] = static_cast<uint8_t>(tj);
                u.w.dx[dst] = dx_f;
                u.w.dy[dst] = dy_f;
                u.w.dz[dst] = dz_f;
            }
        }
        carry += tile_tot;
        __syncthreads();
    }

    int act_cnt = (carry < CAP) ? carry : CAP;
    if (tid == 0) ACT_CNT[i] = act_cnt;

    // Pass 2: Bounded LMS-only radial jet + exact 8x4 angular moments
    int grp = tid >> 3;
    int l = tid & 7;
    int warp_grp0 = grp & ~3;

    float acc_d0 = 0.0f;
    float acc_dp = 0.0f;
    float acc_s0 = 0.0f;
    float acc_ang0 = 0.0f;
    float acc_ang1 = 0.0f;
    float acc_ang2 = 0.0f;
    float acc_ang3 = 0.0f;

    float fk0 = u.w.freqs[l],     fk2_0 = fk0 * fk0;
    float fk1 = u.w.freqs[l + 8], fk2_1 = fk1 * fk1;

    for (int e_base = 0; e_base < act_cnt; e_base += GROUPS) {
        if constexpr (!SOA_JET) {
            if (e_base + warp_grp0 >= act_cnt) break;
        }

        int e = e_base + grp;
        bool valid = (e < act_cnt);
        int ix = valid ? e : 0;  // Safe: loop executes only when act_cnt > 0 -> slot 0 initialized!
        int tj = static_cast<int>(u.w.tj[ix]);
        float dx = u.w.dx[ix];
        float dy = u.w.dy[ix];
        float dz = u.w.dz[ix];

        float r2 = dx * dx + dy * dy + dz * dz;
        float safe_r = sqrtf(valid ? (r2 + 1.0e-14f) : 1.0f);
        float inv_r = valid ? (1.0f / safe_r) : 0.0f;
        float ux = dx * inv_r;
        float uy = dy * inv_r;
        float uz = dz * inv_r;

        float u_c = fminf(fmaxf((6.0f - safe_r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - u_c;
        float u2 = u_c * u_c;
        float u4 = u2 * u2;
        float env = valid ? (u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;

        float phi0, dphi0, phi1, dphi1;
        bessel_jet_exact(safe_r, fk0, fk2_0, valid, phi0, dphi0);
        bessel_jet_exact(safe_r, fk1, fk2_1, valid, phi1, dphi1);

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f;
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f;

        if constexpr (UNROLL_FULL) {
            #pragma unroll
            for (int src = 0; src < 8; ++src) {
                float p0 = shfl_8(phi0, src), dp0 = shfl_8(dphi0, src);
                float p1 = shfl_8(phi1, src), dp1 = shfl_8(dphi1, src);
                fvec4 q0 = u.w.w1p[src][l + 0];
                fvec4 q1 = u.w.w1p[src][l + 8];
                fvec4 q2 = u.w.w1p[src][l + 16];
                g0 = fmaf(p0, q0.x, g0); g1 = fmaf(p0, q1.x, g1); g2 = fmaf(p0, q2.x, g2);
                v0 = fmaf(p0, q0.y, v0); v1 = fmaf(p0, q1.y, v1); v2 = fmaf(p0, q2.y, v2);
                dg0 = fmaf(dp0, q0.x, dg0); dg1 = fmaf(dp0, q1.x, dg1); dg2 = fmaf(dp0, q2.x, dg2);
                dv0 = fmaf(dp0, q0.y, dv0); dv1 = fmaf(dp0, q1.y, dv1); dv2 = fmaf(dp0, q2.y, dv2);
                g0 = fmaf(p1, q0.z, g0); g1 = fmaf(p1, q1.z, g1); g2 = fmaf(p1, q2.z, g2);
                v0 = fmaf(p1, q0.w, v0); v1 = fmaf(p1, q1.w, v1); v2 = fmaf(p1, q2.w, v2);
                dg0 = fmaf(dp1, q0.z, dg0); dg1 = fmaf(dp1, q1.z, dg1); dg2 = fmaf(dp1, q2.z, dg2);
                dv0 = fmaf(dp1, q0.w, dv0); dv1 = fmaf(dp1, q1.w, dv1); dv2 = fmaf(dp1, q2.w, dv2);
            }
        } else {
            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float p0 = shfl_8(phi0, src), dp0 = shfl_8(dphi0, src);
                float p1 = shfl_8(phi1, src), dp1 = shfl_8(dphi1, src);
                fvec4 q0 = u.w.w1p[src][l + 0];
                fvec4 q1 = u.w.w1p[src][l + 8];
                fvec4 q2 = u.w.w1p[src][l + 16];
                g0 = fmaf(p0, q0.x, g0); g1 = fmaf(p0, q1.x, g1); g2 = fmaf(p0, q2.x, g2);
                v0 = fmaf(p0, q0.y, v0); v1 = fmaf(p0, q1.y, v1); v2 = fmaf(p0, q2.y, v2);
                dg0 = fmaf(dp0, q0.x, dg0); dg1 = fmaf(dp0, q1.x, dg1); dg2 = fmaf(dp0, q2.x, dg2);
                dv0 = fmaf(dp0, q0.y, dv0); dv1 = fmaf(dp0, q1.y, dv1); dv2 = fmaf(dp0, q2.y, dv2);
                g0 = fmaf(p1, q0.z, g0); g1 = fmaf(p1, q1.z, g1); g2 = fmaf(p1, q2.z, g2);
                v0 = fmaf(p1, q0.w, v0); v1 = fmaf(p1, q1.w, v1); v2 = fmaf(p1, q2.w, v2);
                dg0 = fmaf(dp1, q0.z, dg0); dg1 = fmaf(dp1, q1.z, dg1); dg2 = fmaf(dp1, q2.z, dg2);
                dv0 = fmaf(dp1, q0.w, dv0); dv1 = fmaf(dp1, q1.w, dv1); dv2 = fmaf(dp1, q2.w, dv2);
            }
        }

        float sg0 = sigmoid_fast(g0);
        float sg1 = sigmoid_fast(g1);
        float sg2 = sigmoid_fast(g2);
        float a0 = g0 * sg0, da0 = sg0 * (1.0f + g0 * (1.0f - sg0)) * dg0;
        float a1 = g1 * sg1, da1 = sg1 * (1.0f + g1 * (1.0f - sg1)) * dg1;
        float a2 = g2 * sg2, da2 = sg2 * (1.0f + g2 * (1.0f - sg2)) * dg2;

        float h0 = a0 * v0, dh0 = fmaf(da0, v0, a0 * dv0);
        float h1 = a1 * v1, dh1 = fmaf(da1, v1, a1 * dv1);
        float h2 = a2 * v2, dh2 = fmaf(da2, v2, a2 * dv2);

        float rad_c = 0.0f;
        float drad_c = 0.0f;
        if constexpr (UNROLL_FULL) {
            #pragma unroll
            for (int src = 0; src < 8; ++src) {
                float sh0 = shfl_8(h0, src), sdh0 = shfl_8(dh0, src);
                float sh1 = shfl_8(h1, src), sdh1 = shfl_8(dh1, src);
                float sh2 = shfl_8(h2, src), sdh2 = shfl_8(dh2, src);
                float w0 = u.w.w2[(src + 0) * 8 + l];
                float w1 = u.w.w2[(src + 8) * 8 + l];
                float w2 = u.w.w2[(src + 16) * 8 + l];
                rad_c  = fmaf(sh0, w0, rad_c);  rad_c  = fmaf(sh1, w1, rad_c);  rad_c  = fmaf(sh2, w2, rad_c);
                drad_c = fmaf(sdh0, w0, drad_c); drad_c = fmaf(sdh1, w1, drad_c); drad_c = fmaf(sdh2, w2, drad_c);
            }
        } else {
            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float sh0 = shfl_8(h0, src), sdh0 = shfl_8(dh0, src);
                float sh1 = shfl_8(h1, src), sdh1 = shfl_8(dh1, src);
                float sh2 = shfl_8(h2, src), sdh2 = shfl_8(dh2, src);
                float w0 = u.w.w2[(src + 0) * 8 + l];
                float w1 = u.w.w2[(src + 8) * 8 + l];
                float w2 = u.w.w2[(src + 16) * 8 + l];
                rad_c  = fmaf(sh0, w0, rad_c);  rad_c  = fmaf(sh1, w1, rad_c);  rad_c  = fmaf(sh2, w2, rad_c);
                drad_c = fmaf(sdh0, w0, drad_c); drad_c = fmaf(sdh1, w1, drad_c); drad_c = fmaf(sdh2, w2, drad_c);
            }
        }
        if constexpr (SOA_JET) {
            static_assert(BLK_T == 128, "SOA_JET 16-edge XOR transpose requires BLK_T == 128");
            int b = grp ^ ((l >> 1) << 2);
            jr[l][b] = rad_c;
            jd[l][b] = drad_c;
            __syncthreads();
            int c_w = tid >> 4;
            int eg_w = tid & 15;
            int k = eg_w ^ ((c_w >> 1) << 2);
            int e_w = e_base + eg_w;
            if (e_w < act_cnt) {
                JET_V2[row * 8 + c_w * CAP + e_w] = fvec2{jr[c_w][k], jd[c_w][k]};
            }
            __syncthreads();
        } else {
            if (valid) {
                JET_V2[(row + e) * 8 + l] = fvec2{rad_c, drad_c};
            }
        }

        int k_off = tj * 8 + l;
        float sc = u.w.sc_ij[k_off];
        float sh = u.w.sh_ij[k_off];
        float amp_c = valid ? (fmaf(rad_c, sc, sh) * env) : 0.0f;

        acc_s0 += amp_c;
        if (l == 0) {
            float e2 = env * env;
            acc_d0 += e2;
            acc_dp += e2 * e2;
        }

        float ae_c = amp_c * env;
        float ae0 = shfl_8(ae_c, 0);
        float ae1 = shfl_8(ae_c, 1);
        float ae2 = shfl_8(ae_c, 2);
        float ae3 = shfl_8(ae_c, 3);
        float bl = harmonic_lane(l, ux, uy, uz);
        acc_ang0 = fmaf(bl, ae0, acc_ang0);
        acc_ang1 = fmaf(bl, ae1, acc_ang1);
        acc_ang2 = fmaf(bl, ae2, acc_ang2);
        acc_ang3 = fmaf(bl, ae3, acc_ang3);
    }

    // Warp-XOR reduce across the 4 groups in each Wave32 -> unioned u.out[NUM_WARPS][42] (0 extra LMS!)
    acc_ang0 += __shfl_xor_sync(0xffffffffu, acc_ang0, 8); acc_ang0 += __shfl_xor_sync(0xffffffffu, acc_ang0, 16);
    acc_ang1 += __shfl_xor_sync(0xffffffffu, acc_ang1, 8); acc_ang1 += __shfl_xor_sync(0xffffffffu, acc_ang1, 16);
    acc_ang2 += __shfl_xor_sync(0xffffffffu, acc_ang2, 8); acc_ang2 += __shfl_xor_sync(0xffffffffu, acc_ang2, 16);
    acc_ang3 += __shfl_xor_sync(0xffffffffu, acc_ang3, 8); acc_ang3 += __shfl_xor_sync(0xffffffffu, acc_ang3, 16);
    acc_s0   += __shfl_xor_sync(0xffffffffu, acc_s0,   8); acc_s0   += __shfl_xor_sync(0xffffffffu, acc_s0,   16);
    acc_d0   += __shfl_xor_sync(0xffffffffu, acc_d0,   8); acc_d0   += __shfl_xor_sync(0xffffffffu, acc_d0,   16);
    acc_dp   += __shfl_xor_sync(0xffffffffu, acc_dp,   8); acc_dp   += __shfl_xor_sync(0xffffffffu, acc_dp,   16);
    __syncthreads();  // u.w is now dead; safely reuse union storage as u.out[NUM_WARPS][42]

    if (lane < 8) {
        u.out[warp][lane * 4 + 0] = acc_ang0;
        u.out[warp][lane * 4 + 1] = acc_ang1;
        u.out[warp][lane * 4 + 2] = acc_ang2;
        u.out[warp][lane * 4 + 3] = acc_ang3;
        u.out[warp][32 + lane] = acc_s0;
        if (lane == 0) {
            u.out[warp][40] = acc_d0;
            u.out[warp][41] = acc_dp;
        }
    }
    __syncthreads();

    if (tid < 48) {
        float val = 0.0f;
        if (tid < 42) {
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                val += u.out[w][tid];
            }
        }
        if constexpr (FUSE_K2) {
            s_red[tid] = val;
        } else {
            RED[i * 48 + tid] = val;
        }
    }
}

// ===========================================================================
// Wave 4 Packed 4-Lane-Per-Edge (4TE) K1 Jet Core (128T, 32 edges/iter)
//   - Half shuffles vs 8TE, fvec4 w1p[8][24] + branchless unrolled-by-2 w2p[12][4]
//   - Preserves EXACT original W1 & W2 FMA summation order!
//   - AoS: 1 aligned gvec4 (LSU_ST_B128) per lane -> 512 B/wave coalesced!
//   - SoA: 0-bank-conflict XOR transpose jr[8][32], jd[8][32] -> 256 B/wave!
// ===========================================================================
template <bool SOA_JET>
__device__ __forceinline__ void k1_4te_packed_core(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS
) {
    constexpr int BLK_T = 128;
    constexpr int NUM_WARPS = 4;
    constexpr int GROUPS = 32;

    int i = blockIdx.x;
    if (i >= N) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row = i * CAP;

    __shared__ union __align__(16) {
        struct __align__(16) {
            float freqs[16];
            fvec4 w1p[8][24];
            fvec4 w2p[12][4];
            float sc_ij[64];
            float sh_ij[64];
            float dx[256];
            float dy[256];
            float dz[256];
            uint8_t tj[256];
            int warp_tot[NUM_WARPS];
        } w;
        float out[NUM_WARPS][42];
    } u;
    __shared__ __align__(16) float jr[SOA_JET ? 8 : 1][SOA_JET ? 32 : 1];
    __shared__ __align__(16) float jd[SOA_JET ? 8 : 1][SOA_JET ? 32 : 1];

    const gfloat* __restrict__ FREQS  = desc_ptr<const gfloat*>(DESC, DESC_FREQS);
    const gfloat* __restrict__ W1G    = desc_ptr<const gfloat*>(DESC, DESC_W1G);
    const gfloat* __restrict__ W1V    = desc_ptr<const gfloat*>(DESC, DESC_W1V);
    const gfloat* __restrict__ W2     = desc_ptr<const gfloat*>(DESC, DESC_W2);
    const gfloat* __restrict__ SCALE8 = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8 = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    gint32* __restrict__ ACT_NBR      = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32* __restrict__ ACT_CNT      = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gfloat* __restrict__ RED          = desc_ptr<gfloat*>(DESC, DESC_RED);
    gvec2*  __restrict__ JET_V2       = desc_ptr<gvec2*>(DESC, DESC_JET);
    gvec4*  __restrict__ JET_V4       = desc_ptr<gvec4*>(DESC, DESC_JET);

    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    if (!ti_ok && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);

    if (tid < 16) u.w.freqs[tid] = FREQS[tid];
    for (int k = tid; k < 192; k += BLK_T) {
        int s = k / 24;
        int h = k - s * 24;
        u.w.w1p[s][h] = fvec4{
            W1G[s * 24 + h], W1V[s * 24 + h],
            W1G[(s + 8) * 24 + h], W1V[(s + 8) * 24 + h]
        };
    }
    if (tid < 48) {
        int p = tid >> 2;
        int lc = tid & 3;
        int q0 = 2 * p, q1 = 2 * p + 1;
        int h0 = (q0 / 3) + 8 * (q0 % 3);
        int h1 = (q1 / 3) + 8 * (q1 % 3);
        u.w.w2p[p][lc] = fvec4{
            W2[h0 * 8 + 2 * lc], W2[h0 * 8 + 2 * lc + 1],
            W2[h1 * 8 + 2 * lc], W2[h1 * 8 + 2 * lc + 1]
        };
    }
    {
        int n_pair = T_ACT * 8;
        int row_off = ti * n_pair;
        if (tid < n_pair) {
            u.w.sc_ij[tid] = SCALE8[row_off + tid];
            u.w.sh_ij[tid] = SHIFT8[row_off + tid];
        }
    }
    __syncthreads();

    double xi = X[i * 3 + 0];
    double yi = X[i * 3 + 1];
    double zi = X[i * 3 + 2];
    int cnt_raw = CNT[i];
    if ((cnt_raw < 0 || cnt_raw > CAP) && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);

    const uint32_t lane_incl_mask = 0xffffffffu >> (31 - lane);
    int carry = 0;
    for (int base = 0; base < cnt; base += BLK_T) {
        int p = base + tid;
        int keep = 0;
        int32_t act_packed = 0;
        int tj = 0;
        float dx_f = 0.0f, dy_f = 0.0f, dz_f = 0.0f;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            if (idx_ok) {
                double dx64 = (X[j * 3 + 0] - xi) + SHIFTS[sid * 3 + 0];
                double dy64 = (X[j * 3 + 1] - yi) + SHIFTS[sid * 3 + 1];
                double dz64 = (X[j * 3 + 2] - zi) + SHIFTS[sid * 3 + 2];
                double r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;
                keep = (r2_64 > 0.0 && r2_64 <= 36.0) ? 1 : 0;
                if (keep) {
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    tj = tj_ok ? tj_raw : 0;
                    dx_f = static_cast<float>(dx64);
                    dy_f = static_cast<float>(dy64);
                    dz_f = static_cast<float>(dz64);
                    act_packed = static_cast<int32_t>(
                        (static_cast<uint32_t>(tj) << 24)
                        | (static_cast<uint32_t>(j) << 10)
                        | static_cast<uint32_t>(sid)
                    );
                }
            } else if (ERR_FLAG != nullptr) {
                atomicMax(ERR_FLAG, 3);
            }
        }
        uint32_t bmask = __ballot_sync(0xffffffffu, keep);
        int w_scan = __popc(bmask & lane_incl_mask);
        if (lane == 31) u.w.warp_tot[warp] = __popc(bmask);
        __syncthreads();
        int prev = 0, tile_tot = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            int wt = u.w.warp_tot[w];
            if (w < warp) prev += wt;
            tile_tot += wt;
        }
        if (keep) {
            int dst = carry + prev + w_scan - 1;
            if (dst < CAP) {
                ACT_NBR[row + dst] = act_packed;
                u.w.tj[dst] = static_cast<uint8_t>(tj);
                u.w.dx[dst] = dx_f;
                u.w.dy[dst] = dy_f;
                u.w.dz[dst] = dz_f;
            }
        }
        carry += tile_tot;
        __syncthreads();
    }
    int act_cnt = (carry < CAP) ? carry : CAP;
    if (tid == 0) ACT_CNT[i] = act_cnt;

    int grp = tid >> 2;  // 0..31
    int l = tid & 3;     // 0..3
    int warp_grp0 = grp & ~7;

    float fk_a0 = u.w.freqs[l],      fk2_a0 = fk_a0 * fk_a0;
    float fk_a1 = u.w.freqs[l + 8],  fk2_a1 = fk_a1 * fk_a1;
    float fk_b0 = u.w.freqs[l + 4],  fk2_b0 = fk_b0 * fk_b0;
    float fk_b1 = u.w.freqs[l + 12], fk2_b1 = fk_b1 * fk_b1;

    float acc_d0 = 0.0f, acc_dp = 0.0f;
    float acc_s0_0 = 0.0f, acc_s0_1 = 0.0f;
    float acc_a00 = 0.0f, acc_a01 = 0.0f, acc_a02 = 0.0f, acc_a03 = 0.0f;
    float acc_a10 = 0.0f, acc_a11 = 0.0f, acc_a12 = 0.0f, acc_a13 = 0.0f;

    #pragma unroll 1
    for (int e_base = 0; e_base < act_cnt; e_base += GROUPS) {
        if constexpr (!SOA_JET) {
            if (e_base + warp_grp0 >= act_cnt) break;
        }
        int e = e_base + grp;
        bool valid = (e < act_cnt);
        int ix = valid ? e : 0;
        float dx = u.w.dx[ix], dy = u.w.dy[ix], dz = u.w.dz[ix];
        float safe_r = sqrtf(valid ? (dx * dx + dy * dy + dz * dz + 1.0e-14f) : 1.0f);

        float pa0, dpa0, pa1, dpa1, pb0, dpb0, pb1, dpb1;
        bessel_jet_exact(safe_r, fk_a0, fk2_a0, valid, pa0, dpa0);
        bessel_jet_exact(safe_r, fk_a1, fk2_a1, valid, pa1, dpa1);
        bessel_jet_exact(safe_r, fk_b0, fk2_b0, valid, pb0, dpb0);
        bessel_jet_exact(safe_r, fk_b1, fk2_b1, valid, pb1, dpb1);

        float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0;
        float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0;
        float dg0=0,dg1=0,dg2=0,dg3=0,dg4=0,dg5=0;
        float dv0=0,dv1=0,dv2=0,dv3=0,dv4=0,dv5=0;

        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            float p0 = shfl_4(pa0, s), dp0 = shfl_4(dpa0, s);
            float p1 = shfl_4(pa1, s), dp1 = shfl_4(dpa1, s);
            const fvec4* wr = u.w.w1p[s] + l;
            fvec4 q0 = wr[0],  q1 = wr[4],  q2 = wr[8];
            fvec4 q3 = wr[12], q4 = wr[16], q5 = wr[20];
            g0 = fmaf(p0, q0.x, g0); v0 = fmaf(p0, q0.y, v0); dg0 = fmaf(dp0, q0.x, dg0); dv0 = fmaf(dp0, q0.y, dv0);
            g1 = fmaf(p0, q1.x, g1); v1 = fmaf(p0, q1.y, v1); dg1 = fmaf(dp0, q1.x, dg1); dv1 = fmaf(dp0, q1.y, dv1);
            g2 = fmaf(p0, q2.x, g2); v2 = fmaf(p0, q2.y, v2); dg2 = fmaf(dp0, q2.x, dg2); dv2 = fmaf(dp0, q2.y, dv2);
            g3 = fmaf(p0, q3.x, g3); v3 = fmaf(p0, q3.y, v3); dg3 = fmaf(dp0, q3.x, dg3); dv3 = fmaf(dp0, q3.y, dv3);
            g4 = fmaf(p0, q4.x, g4); v4 = fmaf(p0, q4.y, v4); dg4 = fmaf(dp0, q4.x, dg4); dv4 = fmaf(dp0, q4.y, dv4);
            g5 = fmaf(p0, q5.x, g5); v5 = fmaf(p0, q5.y, v5); dg5 = fmaf(dp0, q5.x, dg5); dv5 = fmaf(dp0, q5.y, dv5);
            g0 = fmaf(p1, q0.z, g0); v0 = fmaf(p1, q0.w, v0); dg0 = fmaf(dp1, q0.z, dg0); dv0 = fmaf(dp1, q0.w, dv0);
            g1 = fmaf(p1, q1.z, g1); v1 = fmaf(p1, q1.w, v1); dg1 = fmaf(dp1, q1.z, dg1); dv1 = fmaf(dp1, q1.w, dv1);
            g2 = fmaf(p1, q2.z, g2); v2 = fmaf(p1, q2.w, v2); dg2 = fmaf(dp1, q2.z, dg2); dv2 = fmaf(dp1, q2.w, dv2);
            g3 = fmaf(p1, q3.z, g3); v3 = fmaf(p1, q3.w, v3); dg3 = fmaf(dp1, q3.z, dg3); dv3 = fmaf(dp1, q3.w, dv3);
            g4 = fmaf(p1, q4.z, g4); v4 = fmaf(p1, q4.w, v4); dg4 = fmaf(dp1, q4.z, dg4); dv4 = fmaf(dp1, q4.w, dv4);
            g5 = fmaf(p1, q5.z, g5); v5 = fmaf(p1, q5.w, v5); dg5 = fmaf(dp1, q5.z, dg5); dv5 = fmaf(dp1, q5.w, dv5);
        }
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            float p0 = shfl_4(pb0, s), dp0 = shfl_4(dpb0, s);
            float p1 = shfl_4(pb1, s), dp1 = shfl_4(dpb1, s);
            const fvec4* wr = u.w.w1p[s + 4] + l;
            fvec4 q0 = wr[0],  q1 = wr[4],  q2 = wr[8];
            fvec4 q3 = wr[12], q4 = wr[16], q5 = wr[20];
            g0 = fmaf(p0, q0.x, g0); v0 = fmaf(p0, q0.y, v0); dg0 = fmaf(dp0, q0.x, dg0); dv0 = fmaf(dp0, q0.y, dv0);
            g1 = fmaf(p0, q1.x, g1); v1 = fmaf(p0, q1.y, v1); dg1 = fmaf(dp0, q1.x, dg1); dv1 = fmaf(dp0, q1.y, dv1);
            g2 = fmaf(p0, q2.x, g2); v2 = fmaf(p0, q2.y, v2); dg2 = fmaf(dp0, q2.x, dg2); dv2 = fmaf(dp0, q2.y, dv2);
            g3 = fmaf(p0, q3.x, g3); v3 = fmaf(p0, q3.y, v3); dg3 = fmaf(dp0, q3.x, dg3); dv3 = fmaf(dp0, q3.y, dv3);
            g4 = fmaf(p0, q4.x, g4); v4 = fmaf(p0, q4.y, v4); dg4 = fmaf(dp0, q4.x, dg4); dv4 = fmaf(dp0, q4.y, dv4);
            g5 = fmaf(p0, q5.x, g5); v5 = fmaf(p0, q5.y, v5); dg5 = fmaf(dp0, q5.x, dg5); dv5 = fmaf(dp0, q5.y, dv5);
            g0 = fmaf(p1, q0.z, g0); v0 = fmaf(p1, q0.w, v0); dg0 = fmaf(dp1, q0.z, dg0); dv0 = fmaf(dp1, q0.w, dv0);
            g1 = fmaf(p1, q1.z, g1); v1 = fmaf(p1, q1.w, v1); dg1 = fmaf(dp1, q1.z, dg1); dv1 = fmaf(dp1, q1.w, dv1);
            g2 = fmaf(p1, q2.z, g2); v2 = fmaf(p1, q2.w, v2); dg2 = fmaf(dp1, q2.z, dg2); dv2 = fmaf(dp1, q2.w, dv2);
            g3 = fmaf(p1, q3.z, g3); v3 = fmaf(p1, q3.w, v3); dg3 = fmaf(dp1, q3.z, dg3); dv3 = fmaf(dp1, q3.w, dv3);
            g4 = fmaf(p1, q4.z, g4); v4 = fmaf(p1, q4.w, v4); dg4 = fmaf(dp1, q4.z, dg4); dv4 = fmaf(dp1, q4.w, dv4);
            g5 = fmaf(p1, q5.z, g5); v5 = fmaf(p1, q5.w, v5); dg5 = fmaf(dp1, q5.z, dg5); dv5 = fmaf(dp1, q5.w, dv5);
        }

        auto swiglu = [](float g, float v, float dg, float dv, float& h, float& dh) {
            float sg = sigmoid_fast(g);
            float a = g * sg;
            float da = sg * (1.0f + g * (1.0f - sg)) * dg;
            h = a * v;
            dh = fmaf(da, v, a * dv);
        };
        float h0,dh0, h1,dh1, h2,dh2, h3,dh3, h4,dh4, h5,dh5;
        swiglu(g0,v0,dg0,dv0, h0,dh0); swiglu(g1,v1,dg1,dv1, h1,dh1); swiglu(g2,v2,dg2,dv2, h2,dh2);
        swiglu(g3,v3,dg3,dv3, h3,dh3); swiglu(g4,v4,dg4,dv4, h4,dh4); swiglu(g5,v5,dg5,dv5, h5,dh5);

        // Branchless unrolled-by-2 W2: 12 LMA_LD_B128 total (25% fewer W2 LMS loads, exact FMA order!)
        float r0 = 0.0f, dr0 = 0.0f, r1 = 0.0f, dr1 = 0.0f;
        #pragma unroll 1
        for (int tp = 0; tp < 2; ++tp) {
            int s0 = tp * 2, s1 = s0 + 1;
            int p0 = tp * 3;
            fvec4 w0 = u.w.w2p[p0 + 0][l];
            fvec4 w1 = u.w.w2p[p0 + 1][l];
            fvec4 w2 = u.w.w2p[p0 + 2][l];
            float a0 = shfl_4(h0, s0), da0 = shfl_4(dh0, s0);
            float a1 = shfl_4(h2, s0), da1 = shfl_4(dh2, s0);
            float a2 = shfl_4(h4, s0), da2 = shfl_4(dh4, s0);
            r0 = fmaf(a0, w0.x, r0); r1 = fmaf(a0, w0.y, r1); dr0 = fmaf(da0, w0.x, dr0); dr1 = fmaf(da0, w0.y, dr1);
            r0 = fmaf(a1, w0.z, r0); r1 = fmaf(a1, w0.w, r1); dr0 = fmaf(da1, w0.z, dr0); dr1 = fmaf(da1, w0.w, dr1);
            r0 = fmaf(a2, w1.x, r0); r1 = fmaf(a2, w1.y, r1); dr0 = fmaf(da2, w1.x, dr0); dr1 = fmaf(da2, w1.y, dr1);
            float b0 = shfl_4(h0, s1), db0 = shfl_4(dh0, s1);
            float b1 = shfl_4(h2, s1), db1 = shfl_4(dh2, s1);
            float b2 = shfl_4(h4, s1), db2 = shfl_4(dh4, s1);
            r0 = fmaf(b0, w1.z, r0); r1 = fmaf(b0, w1.w, r1); dr0 = fmaf(db0, w1.z, dr0); dr1 = fmaf(db0, w1.w, dr1);
            r0 = fmaf(b1, w2.x, r0); r1 = fmaf(b1, w2.y, r1); dr0 = fmaf(db1, w2.x, dr0); dr1 = fmaf(db1, w2.y, dr1);
            r0 = fmaf(b2, w2.z, r0); r1 = fmaf(b2, w2.w, r1); dr0 = fmaf(db2, w2.z, dr0); dr1 = fmaf(db2, w2.w, dr1);
        }
        #pragma unroll 1
        for (int tp = 0; tp < 2; ++tp) {
            int s0 = tp * 2, s1 = s0 + 1;
            int p0 = 6 + tp * 3;
            fvec4 w0 = u.w.w2p[p0 + 0][l];
            fvec4 w1 = u.w.w2p[p0 + 1][l];
            fvec4 w2 = u.w.w2p[p0 + 2][l];
            float a0 = shfl_4(h1, s0), da0 = shfl_4(dh1, s0);
            float a1 = shfl_4(h3, s0), da1 = shfl_4(dh3, s0);
            float a2 = shfl_4(h5, s0), da2 = shfl_4(dh5, s0);
            r0 = fmaf(a0, w0.x, r0); r1 = fmaf(a0, w0.y, r1); dr0 = fmaf(da0, w0.x, dr0); dr1 = fmaf(da0, w0.y, dr1);
            r0 = fmaf(a1, w0.z, r0); r1 = fmaf(a1, w0.w, r1); dr0 = fmaf(da1, w0.z, dr0); dr1 = fmaf(da1, w0.w, dr1);
            r0 = fmaf(a2, w1.x, r0); r1 = fmaf(a2, w1.y, r1); dr0 = fmaf(da2, w1.x, dr0); dr1 = fmaf(da2, w1.y, dr1);
            float b0 = shfl_4(h1, s1), db0 = shfl_4(dh1, s1);
            float b1 = shfl_4(h3, s1), db1 = shfl_4(dh3, s1);
            float b2 = shfl_4(h5, s1), db2 = shfl_4(dh5, s1);
            r0 = fmaf(b0, w1.z, r0); r1 = fmaf(b0, w1.w, r1); dr0 = fmaf(db0, w1.z, dr0); dr1 = fmaf(db0, w1.w, dr1);
            r0 = fmaf(b1, w2.x, r0); r1 = fmaf(b1, w2.y, r1); dr0 = fmaf(db1, w2.x, dr0); dr1 = fmaf(db1, w2.y, dr1);
            r0 = fmaf(b2, w2.z, r0); r1 = fmaf(b2, w2.w, r1); dr0 = fmaf(db2, w2.z, dr0); dr1 = fmaf(db2, w2.w, dr1);
        }

        if constexpr (SOA_JET) {
            int c0 = 2 * l, c1 = 2 * l + 1;
            int b0 = grp ^ (c0 << 2);
            int b1 = grp ^ (c1 << 2);
            jr[c0][b0] = r0; jd[c0][b0] = dr0;
            jr[c1][b1] = r1; jd[c1][b1] = dr1;
            __syncthreads();
            if (e_base + lane < act_cnt) {
                int cw0 = warp;
                int cw1 = warp + 4;
                int k0 = lane ^ (cw0 << 2);
                int k1 = lane ^ (cw1 << 2);
                JET_V2[row * 8 + cw0 * CAP + e_base + lane] = fvec2{jr[cw0][k0], jd[cw0][k0]};
                JET_V2[row * 8 + cw1 * CAP + e_base + lane] = fvec2{jr[cw1][k1], jd[cw1][k1]};
            }
            __syncthreads();
        } else {
            if (valid) JET_V4[(row + e) * 4 + l] = fvec4{r0, dr0, r1, dr1};
        }

        float inv_r = valid ? (1.0f / safe_r) : 0.0f;
        float ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
        float u_c = fminf(fmaxf((6.0f - safe_r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - u_c; float u2 = u_c * u_c;
        float env = valid ? (u2 * u2 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;
        int tj = static_cast<int>(u.w.tj[ix]);
        int c0 = 2 * l, c1 = 2 * l + 1;
        float amp0 = valid ? (fmaf(r0, u.w.sc_ij[tj * 8 + c0], u.w.sh_ij[tj * 8 + c0]) * env) : 0.0f;
        float amp1 = valid ? (fmaf(r1, u.w.sc_ij[tj * 8 + c1], u.w.sh_ij[tj * 8 + c1]) * env) : 0.0f;
        acc_s0_0 += amp0; acc_s0_1 += amp1;
        if (l == 0) { float e2 = env * env; acc_d0 += e2; acc_dp += e2 * e2; }

        float ae_lo = amp0 * env, ae_hi = amp1 * env;
        float ae0 = shfl_4(ae_lo, 0), ae1 = shfl_4(ae_hi, 0);
        float ae2 = shfl_4(ae_lo, 1), ae3 = shfl_4(ae_hi, 1);
        float h_0 = harmonic_lane(c0, ux, uy, uz);
        float h_1 = harmonic_lane(c1, ux, uy, uz);
        acc_a00 = fmaf(h_0, ae0, acc_a00); acc_a01 = fmaf(h_0, ae1, acc_a01);
        acc_a02 = fmaf(h_0, ae2, acc_a02); acc_a03 = fmaf(h_0, ae3, acc_a03);
        acc_a10 = fmaf(h_1, ae0, acc_a10); acc_a11 = fmaf(h_1, ae1, acc_a11);
        acc_a12 = fmaf(h_1, ae2, acc_a12); acc_a13 = fmaf(h_1, ae3, acc_a13);
    }

    auto wred4 = [](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        return v;
    };
    acc_a00 = wred4(acc_a00); acc_a01 = wred4(acc_a01); acc_a02 = wred4(acc_a02); acc_a03 = wred4(acc_a03);
    acc_a10 = wred4(acc_a10); acc_a11 = wred4(acc_a11); acc_a12 = wred4(acc_a12); acc_a13 = wred4(acc_a13);
    acc_s0_0 = wred4(acc_s0_0); acc_s0_1 = wred4(acc_s0_1);
    acc_d0 = wred4(acc_d0); acc_dp = wred4(acc_dp);
    __syncthreads();
    if (lane < 4) {
        int c0 = 2 * lane, c1 = 2 * lane + 1;
        u.out[warp][c0 * 4 + 0] = acc_a00; u.out[warp][c0 * 4 + 1] = acc_a01;
        u.out[warp][c0 * 4 + 2] = acc_a02; u.out[warp][c0 * 4 + 3] = acc_a03;
        u.out[warp][c1 * 4 + 0] = acc_a10; u.out[warp][c1 * 4 + 1] = acc_a11;
        u.out[warp][c1 * 4 + 2] = acc_a12; u.out[warp][c1 * 4 + 3] = acc_a13;
        u.out[warp][32 + c0] = acc_s0_0;
        u.out[warp][32 + c1] = acc_s0_1;
        if (lane == 0) { u.out[warp][40] = acc_d0; u.out[warp][41] = acc_dp; }
    }
    __syncthreads();
    if (tid < 48) {
        float val = 0.0f;
        if (tid < 42) {
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) val += u.out[w][tid];
        }
        RED[i * 48 + tid] = val;
    }
}

// ===========================================================================
// Wave 4 Packed 8-Lane Dual-Edge ILP K1 Jet Core (128T, 32 edges/iter)
//   - Reuses EVERY fvec4 w1p[8][24] & w2p[2][3][8] LMS load across 2 edges
//   - Warp-uniform single-edge tail for AoS (zero wasted e1 on low-degree G06!)
//   - 0-bank-conflict 32-edge XOR transpose for SoA (256 B/wave coalesced!)
// ===========================================================================
template <bool SOA_JET>
__device__ __forceinline__ void k1_8te_ilp2_packed_core(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS
) {
    constexpr int BLK_T = 128;
    constexpr int NUM_WARPS = 4;
    constexpr int GROUPS = 16;

    int i = blockIdx.x;
    if (i >= N) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row = i * CAP;

    __shared__ union __align__(16) {
        struct __align__(16) {
            float freqs[16];
            fvec4 w1p[8][24];
            fvec4 w2p[2][3][8];
            float sc_ij[64];
            float sh_ij[64];
            float dx[256];
            float dy[256];
            float dz[256];
            uint8_t tj[256];
            int warp_tot[NUM_WARPS];
        } w;
        float out[NUM_WARPS][42];
    } u;
    __shared__ __align__(16) float jr[SOA_JET ? 8 : 1][SOA_JET ? 32 : 1];
    __shared__ __align__(16) float jd[SOA_JET ? 8 : 1][SOA_JET ? 32 : 1];

    const gfloat* __restrict__ FREQS  = desc_ptr<const gfloat*>(DESC, DESC_FREQS);
    const gfloat* __restrict__ W1G    = desc_ptr<const gfloat*>(DESC, DESC_W1G);
    const gfloat* __restrict__ W1V    = desc_ptr<const gfloat*>(DESC, DESC_W1V);
    const gfloat* __restrict__ W2     = desc_ptr<const gfloat*>(DESC, DESC_W2);
    const gfloat* __restrict__ SCALE8 = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8 = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    gint32* __restrict__ ACT_NBR      = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32* __restrict__ ACT_CNT      = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gfloat* __restrict__ RED          = desc_ptr<gfloat*>(DESC, DESC_RED);
    gvec2*  __restrict__ JET_V2       = desc_ptr<gvec2*>(DESC, DESC_JET);

    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    if (!ti_ok && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);

    if (tid < 16) u.w.freqs[tid] = FREQS[tid];
    for (int k = tid; k < 192; k += BLK_T) {
        int s = k / 24;
        int h = k - s * 24;
        u.w.w1p[s][h] = fvec4{
            W1G[s * 24 + h], W1V[s * 24 + h],
            W1G[(s + 8) * 24 + h], W1V[(s + 8) * 24 + h]
        };
    }
    if (tid < 48) {
        int half = tid / 24;
        int rem  = tid - half * 24;
        int band = rem >> 3;
        int lc   = rem & 7;
        int base_r = band * 8 + half * 4;
        u.w.w2p[half][band][lc] = fvec4{
            W2[(base_r + 0) * 8 + lc], W2[(base_r + 1) * 8 + lc],
            W2[(base_r + 2) * 8 + lc], W2[(base_r + 3) * 8 + lc]
        };
    }
    {
        int n_pair = T_ACT * 8;
        int row_off = ti * n_pair;
        if (tid < n_pair) {
            u.w.sc_ij[tid] = SCALE8[row_off + tid];
            u.w.sh_ij[tid] = SHIFT8[row_off + tid];
        }
    }
    __syncthreads();

    double xi = X[i * 3 + 0];
    double yi = X[i * 3 + 1];
    double zi = X[i * 3 + 2];
    int cnt_raw = CNT[i];
    if ((cnt_raw < 0 || cnt_raw > CAP) && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);

    const uint32_t lane_incl_mask = 0xffffffffu >> (31 - lane);
    int carry = 0;
    for (int base = 0; base < cnt; base += BLK_T) {
        int p = base + tid;
        int keep = 0;
        int32_t act_packed = 0;
        int tj = 0;
        float dx_f = 0.0f, dy_f = 0.0f, dz_f = 0.0f;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            if (idx_ok) {
                double dx64 = (X[j * 3 + 0] - xi) + SHIFTS[sid * 3 + 0];
                double dy64 = (X[j * 3 + 1] - yi) + SHIFTS[sid * 3 + 1];
                double dz64 = (X[j * 3 + 2] - zi) + SHIFTS[sid * 3 + 2];
                double r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;
                keep = (r2_64 > 0.0 && r2_64 <= 36.0) ? 1 : 0;
                if (keep) {
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    tj = tj_ok ? tj_raw : 0;
                    dx_f = static_cast<float>(dx64);
                    dy_f = static_cast<float>(dy64);
                    dz_f = static_cast<float>(dz64);
                    act_packed = static_cast<int32_t>(
                        (static_cast<uint32_t>(tj) << 24)
                        | (static_cast<uint32_t>(j) << 10)
                        | static_cast<uint32_t>(sid)
                    );
                }
            } else if (ERR_FLAG != nullptr) {
                atomicMax(ERR_FLAG, 3);
            }
        }
        uint32_t bmask = __ballot_sync(0xffffffffu, keep);
        int w_scan = __popc(bmask & lane_incl_mask);
        if (lane == 31) u.w.warp_tot[warp] = __popc(bmask);
        __syncthreads();
        int prev = 0, tile_tot = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            int wt = u.w.warp_tot[w];
            if (w < warp) prev += wt;
            tile_tot += wt;
        }
        if (keep) {
            int dst = carry + prev + w_scan - 1;
            if (dst < CAP) {
                ACT_NBR[row + dst] = act_packed;
                u.w.tj[dst] = static_cast<uint8_t>(tj);
                u.w.dx[dst] = dx_f;
                u.w.dy[dst] = dy_f;
                u.w.dz[dst] = dz_f;
            }
        }
        carry += tile_tot;
        __syncthreads();
    }
    int act_cnt = (carry < CAP) ? carry : CAP;
    if (tid == 0) ACT_CNT[i] = act_cnt;

    int grp = tid >> 3;
    int l = tid & 7;
    int warp_grp0 = grp & ~3;
    float fk0 = u.w.freqs[l],     fk2_0 = fk0 * fk0;
    float fk1 = u.w.freqs[l + 8], fk2_1 = fk1 * fk1;

    float acc_d0 = 0.0f, acc_dp = 0.0f, acc_s0 = 0.0f;
    float acc_ang0 = 0.0f, acc_ang1 = 0.0f, acc_ang2 = 0.0f, acc_ang3 = 0.0f;

    auto swiglu = [](float g, float v, float dg, float dv, float& h, float& dh) {
        float sg = sigmoid_fast(g);
        float a = g * sg;
        float da = sg * (1.0f + g * (1.0f - sg)) * dg;
        h = a * v;
        dh = fmaf(da, v, a * dv);
    };

    #pragma unroll 1
    for (int e_base = 0; e_base < act_cnt; e_base += 2 * GROUPS) {
        if constexpr (!SOA_JET) {
            if (e_base + warp_grp0 >= act_cnt) break;
            // Warp-uniform single-edge tail when second half (e1) is completely empty for this warp
            if (e_base + GROUPS + warp_grp0 >= act_cnt) {
                int e0 = e_base + grp;
                bool val0 = (e0 < act_cnt);
                int ix0 = val0 ? e0 : 0;
                float dx0 = u.w.dx[ix0], dy0 = u.w.dy[ix0], dz0 = u.w.dz[ix0];
                float r0 = sqrtf(val0 ? (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 + 1.0e-14f) : 1.0f);
                float p00, dp00, p01, dp01;
                bessel_jet_exact(r0, fk0, fk2_0, val0, p00, dp00);
                bessel_jet_exact(r0, fk1, fk2_1, val0, p01, dp01);
                float g00=0,g01=0,g02=0, v00=0,v01=0,v02=0, dg00=0,dg01=0,dg02=0, dv00=0,dv01=0,dv02=0;
                #pragma unroll 1
                for (int src = 0; src < 8; ++src) {
                    float ap0 = shfl_8(p00, src), adp0 = shfl_8(dp00, src);
                    float ap1 = shfl_8(p01, src), adp1 = shfl_8(dp01, src);
                    fvec4 q0 = u.w.w1p[src][l + 0], q1 = u.w.w1p[src][l + 8], q2 = u.w.w1p[src][l + 16];
                    g00 = fmaf(ap0, q0.x, g00); g01 = fmaf(ap0, q1.x, g01); g02 = fmaf(ap0, q2.x, g02);
                    v00 = fmaf(ap0, q0.y, v00); v01 = fmaf(ap0, q1.y, v01); v02 = fmaf(ap0, q2.y, v02);
                    dg00 = fmaf(adp0, q0.x, dg00); dg01 = fmaf(adp0, q1.x, dg01); dg02 = fmaf(adp0, q2.x, dg02);
                    dv00 = fmaf(adp0, q0.y, dv00); dv01 = fmaf(adp0, q1.y, dv01); dv02 = fmaf(adp0, q2.y, dv02);
                    g00 = fmaf(ap1, q0.z, g00); g01 = fmaf(ap1, q1.z, g01); g02 = fmaf(ap1, q2.z, g02);
                    v00 = fmaf(ap1, q0.w, v00); v01 = fmaf(ap1, q1.w, v01); v02 = fmaf(ap1, q2.w, v02);
                    dg00 = fmaf(adp1, q0.z, dg00); dg01 = fmaf(adp1, q1.z, dg01); dg02 = fmaf(adp1, q2.z, dg02);
                    dv00 = fmaf(adp1, q0.w, dv00); dv01 = fmaf(adp1, q1.w, dv01); dv02 = fmaf(adp1, q2.w, dv02);
                }
                float h00,dh00, h01,dh01, h02,dh02;
                swiglu(g00,v00,dg00,dv00, h00,dh00); swiglu(g01,v01,dg01,dv01, h01,dh01); swiglu(g02,v02,dg02,dv02, h02,dh02);
                float rad0 = 0.0f, drad0 = 0.0f;
                #pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    fvec4 wb0 = u.w.w2p[half][0][l], wb1 = u.w.w2p[half][1][l], wb2 = u.w.w2p[half][2][l];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int src = half * 4 + r;
                        float w0 = wb0[r], w1 = wb1[r], w2 = wb2[r];
                        rad0  = fmaf(shfl_8(h00, src), w0, rad0);  rad0  = fmaf(shfl_8(h01, src), w1, rad0);  rad0  = fmaf(shfl_8(h02, src), w2, rad0);
                        drad0 = fmaf(shfl_8(dh00, src), w0, drad0); drad0 = fmaf(shfl_8(dh01, src), w1, drad0); drad0 = fmaf(shfl_8(dh02, src), w2, drad0);
                    }
                }
                if (val0) JET_V2[(row + e0) * 8 + l] = fvec2{rad0, drad0};
                float ir0 = val0 ? (1.0f / r0) : 0.0f;
                float u_c = fminf(fmaxf((6.0f - r0) * (1.0f / 6.0f), 0.0f), 1.0f);
                float xx = 1.0f - u_c; float u2 = u_c * u_c;
                float env = val0 ? (u2 * u2 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;
                int k_off = static_cast<int>(u.w.tj[ix0]) * 8 + l;
                float amp = val0 ? (fmaf(rad0, u.w.sc_ij[k_off], u.w.sh_ij[k_off]) * env) : 0.0f;
                acc_s0 += amp;
                if (l == 0) { float e2 = env * env; acc_d0 += e2; acc_dp += e2 * e2; }
                float ae = amp * env;
                float bl = harmonic_lane(l, dx0 * ir0, dy0 * ir0, dz0 * ir0);
                acc_ang0 = fmaf(bl, shfl_8(ae, 0), acc_ang0); acc_ang1 = fmaf(bl, shfl_8(ae, 1), acc_ang1);
                acc_ang2 = fmaf(bl, shfl_8(ae, 2), acc_ang2); acc_ang3 = fmaf(bl, shfl_8(ae, 3), acc_ang3);
                break;
            }
        }

        int e0 = e_base + grp;
        int e1 = e0 + GROUPS;
        bool val0 = (e0 < act_cnt);
        bool val1 = (e1 < act_cnt);
        int ix0 = val0 ? e0 : 0;
        int ix1 = val1 ? e1 : 0;

        float dx0 = u.w.dx[ix0], dy0 = u.w.dy[ix0], dz0 = u.w.dz[ix0];
        float dx1 = u.w.dx[ix1], dy1 = u.w.dy[ix1], dz1 = u.w.dz[ix1];
        float r0 = sqrtf(val0 ? (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 + 1.0e-14f) : 1.0f);
        float r1 = sqrtf(val1 ? (dx1 * dx1 + dy1 * dy1 + dz1 * dz1 + 1.0e-14f) : 1.0f);

        float p00, dp00, p01, dp01, p10, dp10, p11, dp11;
        bessel_jet_exact(r0, fk0, fk2_0, val0, p00, dp00);
        bessel_jet_exact(r0, fk1, fk2_1, val0, p01, dp01);
        bessel_jet_exact(r1, fk0, fk2_0, val1, p10, dp10);
        bessel_jet_exact(r1, fk1, fk2_1, val1, p11, dp11);

        float g00=0,g01=0,g02=0, v00=0,v01=0,v02=0, dg00=0,dg01=0,dg02=0, dv00=0,dv01=0,dv02=0;
        float g10=0,g11=0,g12=0, v10=0,v11=0,v12=0, dg10=0,dg11=0,dg12=0, dv10=0,dv11=0,dv12=0;

        #pragma unroll 1
        for (int src = 0; src < 8; ++src) {
            float ap0 = shfl_8(p00, src), adp0 = shfl_8(dp00, src);
            float ap1 = shfl_8(p01, src), adp1 = shfl_8(dp01, src);
            float bp0 = shfl_8(p10, src), bdp0 = shfl_8(dp10, src);
            float bp1 = shfl_8(p11, src), bdp1 = shfl_8(dp11, src);
            fvec4 q0 = u.w.w1p[src][l + 0];
            fvec4 q1 = u.w.w1p[src][l + 8];
            fvec4 q2 = u.w.w1p[src][l + 16];
            g00 = fmaf(ap0, q0.x, g00); g01 = fmaf(ap0, q1.x, g01); g02 = fmaf(ap0, q2.x, g02);
            v00 = fmaf(ap0, q0.y, v00); v01 = fmaf(ap0, q1.y, v01); v02 = fmaf(ap0, q2.y, v02);
            dg00 = fmaf(adp0, q0.x, dg00); dg01 = fmaf(adp0, q1.x, dg01); dg02 = fmaf(adp0, q2.x, dg02);
            dv00 = fmaf(adp0, q0.y, dv00); dv01 = fmaf(adp0, q1.y, dv01); dv02 = fmaf(adp0, q2.y, dv02);
            g10 = fmaf(bp0, q0.x, g10); g11 = fmaf(bp0, q1.x, g11); g12 = fmaf(bp0, q2.x, g12);
            v10 = fmaf(bp0, q0.y, v10); v11 = fmaf(bp0, q1.y, v11); v12 = fmaf(bp0, q2.y, v12);
            dg10 = fmaf(bdp0, q0.x, dg10); dg11 = fmaf(bdp0, q1.x, dg11); dg12 = fmaf(bdp0, q2.x, dg12);
            dv10 = fmaf(bdp0, q0.y, dv10); dv11 = fmaf(bdp0, q1.y, dv11); dv12 = fmaf(bdp0, q2.y, dv12);

            g00 = fmaf(ap1, q0.z, g00); g01 = fmaf(ap1, q1.z, g01); g02 = fmaf(ap1, q2.z, g02);
            v00 = fmaf(ap1, q0.w, v00); v01 = fmaf(ap1, q1.w, v01); v02 = fmaf(ap1, q2.w, v02);
            dg00 = fmaf(adp1, q0.z, dg00); dg01 = fmaf(adp1, q1.z, dg01); dg02 = fmaf(adp1, q2.z, dg02);
            dv00 = fmaf(adp1, q0.w, dv00); dv01 = fmaf(adp1, q1.w, dv01); dv02 = fmaf(adp1, q2.w, dv02);
            g10 = fmaf(bp1, q0.z, g10); g11 = fmaf(bp1, q1.z, g11); g12 = fmaf(bp1, q2.z, g12);
            v10 = fmaf(bp1, q0.w, v10); v11 = fmaf(bp1, q1.w, v11); v12 = fmaf(bp1, q2.w, v12);
            dg10 = fmaf(bdp1, q0.z, dg10); dg11 = fmaf(bdp1, q1.z, dg11); dg12 = fmaf(bdp1, q2.z, dg12);
            dv10 = fmaf(bdp1, q0.w, dv10); dv11 = fmaf(bdp1, q1.w, dv11); dv12 = fmaf(bdp1, q2.w, dv12);
        }

        float h00,dh00, h01,dh01, h02,dh02, h10,dh10, h11,dh11, h12,dh12;
        swiglu(g00,v00,dg00,dv00, h00,dh00); swiglu(g01,v01,dg01,dv01, h01,dh01); swiglu(g02,v02,dg02,dv02, h02,dh02);
        swiglu(g10,v10,dg10,dv10, h10,dh10); swiglu(g11,v11,dg11,dv11, h11,dh11); swiglu(g12,v12,dg12,dv12, h12,dh12);

        float rad0 = 0.0f, drad0 = 0.0f, rad1 = 0.0f, drad1 = 0.0f;
        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            fvec4 wb0 = u.w.w2p[half][0][l];
            fvec4 wb1 = u.w.w2p[half][1][l];
            fvec4 wb2 = u.w.w2p[half][2][l];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int src = half * 4 + r;
                float w0 = wb0[r], w1 = wb1[r], w2 = wb2[r];
                rad0  = fmaf(shfl_8(h00, src), w0, rad0);  rad0  = fmaf(shfl_8(h01, src), w1, rad0);  rad0  = fmaf(shfl_8(h02, src), w2, rad0);
                drad0 = fmaf(shfl_8(dh00, src), w0, drad0); drad0 = fmaf(shfl_8(dh01, src), w1, drad0); drad0 = fmaf(shfl_8(dh02, src), w2, drad0);
                rad1  = fmaf(shfl_8(h10, src), w0, rad1);  rad1  = fmaf(shfl_8(h11, src), w1, rad1);  rad1  = fmaf(shfl_8(h12, src), w2, rad1);
                drad1 = fmaf(shfl_8(dh10, src), w0, drad1); drad1 = fmaf(shfl_8(dh11, src), w1, drad1); drad1 = fmaf(shfl_8(dh12, src), w2, drad1);
            }
        }

        if constexpr (SOA_JET) {
            int b0 = grp ^ (l << 2);
            int b1 = (grp + GROUPS) ^ (l << 2);
            jr[l][b0] = rad0; jd[l][b0] = drad0;
            jr[l][b1] = rad1; jd[l][b1] = drad1;
            __syncthreads();
            if (e_base + lane < act_cnt) {
                int cw0 = warp;
                int cw1 = warp + 4;
                int k0 = lane ^ (cw0 << 2);
                int k1 = lane ^ (cw1 << 2);
                JET_V2[row * 8 + cw0 * CAP + e_base + lane] = fvec2{jr[cw0][k0], jd[cw0][k0]};
                JET_V2[row * 8 + cw1 * CAP + e_base + lane] = fvec2{jr[cw1][k1], jd[cw1][k1]};
            }
            __syncthreads();
        } else {
            if (val0) JET_V2[(row + e0) * 8 + l] = fvec2{rad0, drad0};
            if (val1) JET_V2[(row + e1) * 8 + l] = fvec2{rad1, drad1};
        }

        {
            float ir0 = val0 ? (1.0f / r0) : 0.0f;
            float u_c = fminf(fmaxf((6.0f - r0) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - u_c; float u2 = u_c * u_c;
            float env = val0 ? (u2 * u2 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;
            int k_off = static_cast<int>(u.w.tj[ix0]) * 8 + l;
            float amp = val0 ? (fmaf(rad0, u.w.sc_ij[k_off], u.w.sh_ij[k_off]) * env) : 0.0f;
            acc_s0 += amp;
            if (l == 0) { float e2 = env * env; acc_d0 += e2; acc_dp += e2 * e2; }
            float ae = amp * env;
            float bl = harmonic_lane(l, u.w.dx[ix0] * ir0, u.w.dy[ix0] * ir0, u.w.dz[ix0] * ir0);
            acc_ang0 = fmaf(bl, shfl_8(ae, 0), acc_ang0); acc_ang1 = fmaf(bl, shfl_8(ae, 1), acc_ang1);
            acc_ang2 = fmaf(bl, shfl_8(ae, 2), acc_ang2); acc_ang3 = fmaf(bl, shfl_8(ae, 3), acc_ang3);
        }
        {
            float ir1 = val1 ? (1.0f / r1) : 0.0f;
            float u_c = fminf(fmaxf((6.0f - r1) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - u_c; float u2 = u_c * u_c;
            float env = val1 ? (u2 * u2 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;
            int k_off = static_cast<int>(u.w.tj[ix1]) * 8 + l;
            float amp = val1 ? (fmaf(rad1, u.w.sc_ij[k_off], u.w.sh_ij[k_off]) * env) : 0.0f;
            acc_s0 += amp;
            if (l == 0) { float e2 = env * env; acc_d0 += e2; acc_dp += e2 * e2; }
            float ae = amp * env;
            float bl = harmonic_lane(l, u.w.dx[ix1] * ir1, u.w.dy[ix1] * ir1, u.w.dz[ix1] * ir1);
            acc_ang0 = fmaf(bl, shfl_8(ae, 0), acc_ang0); acc_ang1 = fmaf(bl, shfl_8(ae, 1), acc_ang1);
            acc_ang2 = fmaf(bl, shfl_8(ae, 2), acc_ang2); acc_ang3 = fmaf(bl, shfl_8(ae, 3), acc_ang3);
        }
    }

    acc_ang0 += __shfl_xor_sync(0xffffffffu, acc_ang0, 8); acc_ang0 += __shfl_xor_sync(0xffffffffu, acc_ang0, 16);
    acc_ang1 += __shfl_xor_sync(0xffffffffu, acc_ang1, 8); acc_ang1 += __shfl_xor_sync(0xffffffffu, acc_ang1, 16);
    acc_ang2 += __shfl_xor_sync(0xffffffffu, acc_ang2, 8); acc_ang2 += __shfl_xor_sync(0xffffffffu, acc_ang2, 16);
    acc_ang3 += __shfl_xor_sync(0xffffffffu, acc_ang3, 8); acc_ang3 += __shfl_xor_sync(0xffffffffu, acc_ang3, 16);
    acc_s0   += __shfl_xor_sync(0xffffffffu, acc_s0,   8); acc_s0   += __shfl_xor_sync(0xffffffffu, acc_s0,   16);
    acc_d0   += __shfl_xor_sync(0xffffffffu, acc_d0,   8); acc_d0   += __shfl_xor_sync(0xffffffffu, acc_d0,   16);
    acc_dp   += __shfl_xor_sync(0xffffffffu, acc_dp,   8); acc_dp   += __shfl_xor_sync(0xffffffffu, acc_dp,   16);
    __syncthreads();
    if (lane < 8) {
        u.out[warp][lane * 4 + 0] = acc_ang0; u.out[warp][lane * 4 + 1] = acc_ang1;
        u.out[warp][lane * 4 + 2] = acc_ang2; u.out[warp][lane * 4 + 3] = acc_ang3;
        u.out[warp][32 + lane] = acc_s0;
        if (lane == 0) { u.out[warp][40] = acc_d0; u.out[warp][41] = acc_dp; }
    }
    __syncthreads();
    if (tid < 48) {
        float val = 0.0f;
        if (tid < 42) {
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) val += u.out[w][tid];
        }
        RED[i * 48 + tid] = val;
    }
}

}  // namespace

// Parameter size: 7 ptrs (56 B) + 4 ints (16 B) = 72 B (0 padding)
#define DPA4C_DEFINE_K1_ENTRY(NAME, BLK_T, FAST_BOOL, JET_BOOL)                    \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X,                                                  \
    const int32_t* __restrict__ ATYPE,                                             \
    const int32_t* __restrict__ NBR,                                               \
    const int32_t* __restrict__ CNT,                                               \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    int32_t* __restrict__ ERR_FLAG,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    if (blockIdx.x >= N) return;                                                   \
    __shared__ __align__(16) float s_freqs[16];                                                  \
    __shared__ __align__(16) float s_w1g[16 * 24];                                               \
    __shared__ __align__(16) float s_w1v[16 * 24];                                               \
    __shared__ __align__(16) float s_w2[24 * 8];                                                 \
    __shared__ __align__(16) float s_sc_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ij[32 * 8];                                              \
    __shared__ __align__(16) int s_warp_tot[BLK_T / 32];                                         \
    __shared__ __align__(16) int32_t s_act_tj[256];                                              \
    __shared__ __align__(16) float s_act_dx[256];                                                \
    __shared__ __align__(16) float s_act_dy[256];                                                \
    __shared__ __align__(16) float s_act_dz[256];                                                \
    __shared__ __align__(16) float s_out[(BLK_T / 8) * 48];                                      \
    int unused_ti = 0;                                                             \
    k1_edge_fwd_core<BLK_T, FAST_BOOL, true, JET_BOOL>(                            \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS,             \
        s_freqs, s_w1g, s_w1v, s_w2, s_sc_ij, s_sh_ij, s_warp_tot,                 \
        s_act_tj, s_act_dx, s_act_dy, s_act_dz, s_out, nullptr, unused_ti          \
    );                                                                             \
}

#define DPA4C_DEFINE_K1_JET_FAST_ENTRY(NAME, BLK_T, UNROLL_FULL_BOOL, SOA_BOOL)    \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X,                                                  \
    const int32_t* __restrict__ ATYPE,                                             \
    const int32_t* __restrict__ NBR,                                               \
    const int32_t* __restrict__ CNT,                                               \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    int32_t* __restrict__ ERR_FLAG,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    __shared__ __align__(16) K1FastLms<BLK_T> u;                                                 \
    __shared__ __align__(16) float jr[SOA_BOOL ? 8 : 1][SOA_BOOL ? (BLK_T / 8) : 1];             \
    __shared__ __align__(16) float jd[SOA_BOOL ? 8 : 1][SOA_BOOL ? (BLK_T / 8) : 1];             \
    int unused_ti = 0;                                                             \
    k1_edge_fwd_bounded_jet_core<BLK_T, UNROLL_FULL_BOOL, SOA_BOOL, false>(        \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS,             \
        u, jr, jd, nullptr, unused_ti                                              \
    );                                                                             \
}

#define DPA4C_DEFINE_K1_4TE_ENTRY(NAME, SOA_BOOL)                                  \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const double* __restrict__ X,                                                  \
    const int32_t* __restrict__ ATYPE,                                             \
    const int32_t* __restrict__ NBR,                                               \
    const int32_t* __restrict__ CNT,                                               \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    int32_t* __restrict__ ERR_FLAG,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    k1_4te_packed_core<SOA_BOOL>(                                                  \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS              \
    );                                                                             \
}

#define DPA4C_DEFINE_K1_ILP2_ENTRY(NAME, SOA_BOOL)                                 \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const double* __restrict__ X,                                                  \
    const int32_t* __restrict__ ATYPE,                                             \
    const int32_t* __restrict__ NBR,                                               \
    const int32_t* __restrict__ CNT,                                               \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    int32_t* __restrict__ ERR_FLAG,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    k1_8te_ilp2_packed_core<SOA_BOOL>(                                             \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS              \
    );                                                                             \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 1
DPA4C_DEFINE_K1_ENTRY(dpa4c_k1_edge_fwd_b128, 128, true,  false)
DPA4C_DEFINE_K1_ENTRY(dpa4c_k1_edge_fwd_b256, 256, true,  false)
DPA4C_DEFINE_K1_ENTRY(dpa4c_k1_edge_fwd_gen_b128, 128, false, false)
DPA4C_DEFINE_K1_ENTRY(dpa4c_k1_jet_b128, 128, true,  true)
DPA4C_DEFINE_K1_ENTRY(dpa4c_k1_jet_b256, 256, true,  true)
DPA4C_DEFINE_K1_JET_FAST_ENTRY(dpa4c_k1_jet_fast_b128,     128, false, false)
DPA4C_DEFINE_K1_JET_FAST_ENTRY(dpa4c_k1_jet_fast_b256,     256, false, false)
DPA4C_DEFINE_K1_JET_FAST_ENTRY(dpa4c_k1_jet_fast_u8_b128,  128, true,  false)
DPA4C_DEFINE_K1_JET_FAST_ENTRY(dpa4c_k1_jet_fast_soa_b128, 128, false, true)
DPA4C_DEFINE_K1_4TE_ENTRY(dpa4c_k1_jet_4te_aos_b128,  false)
DPA4C_DEFINE_K1_4TE_ENTRY(dpa4c_k1_jet_4te_soa_b128,  true)
DPA4C_DEFINE_K1_ILP2_ENTRY(dpa4c_k1_jet_ilp2_aos_b128, false)
DPA4C_DEFINE_K1_ILP2_ENTRY(dpa4c_k1_jet_ilp2_soa_b128, true)
#endif
#undef DPA4C_DEFINE_K1_ENTRY
#undef DPA4C_DEFINE_K1_JET_FAST_ENTRY
#undef DPA4C_DEFINE_K1_4TE_ENTRY
#undef DPA4C_DEFINE_K1_ILP2_ENTRY

namespace {

// ===========================================================================
// Shared Single-Source-Of-Truth Wave32 ReadoutFwd & ReadoutBwd Helpers
//   - Used by ALL K2 architectures (P0 w1..w8, P1 sn3/k12, P3 b4w4/lms32/lms64)
//   - Zero duplicate math, zero drift, 0-bit identical arithmetic!
// ===========================================================================
template <bool WARP_SYNC_ONLY, typename RedPtrT>
__device__ __forceinline__ void k2_readout_fwd_wave32(
    RedPtrT red_i,
    const float* s_a1,
    const float* s_a2,
    const float* s_wp2,
    float MEAN_DIV0,
    float MEAN_DIVP,
    int lane,
    float* df,
    float* sm,
    float* sm0,
    float* svt,
    float* spq,
    float* su
) {
    const float sqrt2   = 1.4142135623730951f;
    const float sqrt3   = 1.7320508075688772f;
    const float c112    = -0.4472135954999579f;
    const float c112_s2 = -0.6324555320336759f;
    const float c1      = 0.23904572186687872f;
    const float c2      = 0.20701966780270625f;

    float d0 = red_i[40];
    float dp = red_i[41];
    float div0 = sqrtf(d0 + 0.25f);
    float divp = sqrtf(dp + 0.25f);
    float inv_d0 = 1.0f / div0;
    float inv_dp = 1.0f / divp;

    sm[lane] = red_i[lane] * inv_dp;
    if (lane < 8) {
        float m0_c = red_i[32 + lane] * inv_d0;
        df[lane] = m0_c;
        sm0[lane] = m0_c;
    } else if (lane == 8) {
        spq[0] = inv_d0;
        spq[1] = inv_dp;
        df[60] = div0 - MEAN_DIV0;
        df[61] = divp - MEAN_DIVP;
        df[62] = 0.0f;
        df[63] = 0.0f;
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase A1 (all 32 lanes): V[3,4] (0..11) and T[5,4] (12..31)
    {
        int row = lane >> 2;
        int col = lane & 3;
        const float* Amat = (lane < 12) ? s_a1 : s_a2;
        const float* mrow = &sm[row * 4];
        svt[lane] = mrow[0] * Amat[0 * 4 + col]
                  + mrow[1] * Amat[1 * 4 + col]
                  + mrow[2] * Amat[2 * 4 + col]
                  + mrow[3] * Amat[3 * 4 + col];
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase A2 (30 lanes): G1[10], G2[10], p/q[10]
    if (lane < 10) {
        int ca, cb;
        tri4_unpack(lane, ca, cb);
        float dot = svt[0 * 4 + ca] * svt[0 * 4 + cb]
                  + svt[1 * 4 + ca] * svt[1 * 4 + cb]
                  + svt[2 * 4 + ca] * svt[2 * 4 + cb];
        df[8 + lane] = (ca == cb) ? dot : (dot * sqrt2);
    } else if (lane < 20) {
        int idx = lane - 10;
        int ca, cb;
        tri4_unpack(idx, ca, cb);
        const float* t = &svt[12];
        float dot = t[0 * 4 + ca] * t[0 * 4 + cb]
                  + t[1 * 4 + ca] * t[1 * 4 + cb]
                  + t[2 * 4 + ca] * t[2 * 4 + cb]
                  + t[3 * 4 + ca] * t[3 * 4 + cb]
                  + t[4 * 4 + ca] * t[4 * 4 + cb];
        df[18 + idx] = (ca == cb) ? dot : (dot * sqrt2);
    } else if (lane < 30) {
        int pq_idx = lane - 20;
        int r = (pq_idx >= 5) ? 1 : 0;
        int comp = pq_idx - r * 5;
        const float* trow = &svt[12 + comp * 4];
        spq[2 + pq_idx] = trow[0] * s_wp2[0 * 2 + r]
                        + trow[1] * s_wp2[1 * 2 + r]
                        + trow[2] * s_wp2[2 * 2 + r]
                        + trow[3] * s_wp2[3 * 2 + r];
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase A3 (28 lanes): U[2,3,4] (0..23) + B222[0..3] (24..27)
    if (lane < 24) {
        int r = (lane >= 12) ? 1 : 0;
        int rem = lane - r * 12;
        int axis = rem >> 2;
        int c = rem & 3;
        float qx, qy, qz;
        q_row_from_pq(k2_load_pq(spq), r, axis, qx, qy, qz);
        su[lane] = qx * svt[0 * 4 + c] + qy * svt[1 * 4 + c] + qz * svt[2 * 4 + c];
    } else if (lane < 28) {
        const auto [p0, p1, p2, p3, p4, q0, q1, q2, q3, q4] = k2_load_pq(spq);
        float val = 0.0f;
        if (lane == 24) {
            val = c1 * (3.0f * (p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3)) * p2 - p2 * p2 * p2)
                + c2 * (3.0f * (p1 * p1 - p3 * p3) * p4 - 6.0f * p0 * p1 * p3);
        } else if (lane == 25) {
            val = (c1 * ((p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3)) * q2
                         + 2.0f * (p0 * q0 + p4 * q4 - 0.5f * (p1 * q1 + p3 * q3)) * p2 - p2 * p2 * q2)
                 + c2 * ((p1 * p1 - p3 * p3) * q4 + 2.0f * (p1 * q1 - p3 * q3) * p4
                         - 2.0f * (p0 * (p1 * q3 + p3 * q1) + q0 * p1 * p3))) * sqrt3;
        } else if (lane == 26) {
            val = (c1 * ((q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3)) * p2
                         + 2.0f * (q0 * p0 + q4 * p4 - 0.5f * (q1 * p1 + q3 * p3)) * q2 - q2 * q2 * p2)
                 + c2 * ((q1 * q1 - q3 * q3) * p4 + 2.0f * (q1 * p1 - q3 * p3) * q4
                         - 2.0f * (q0 * (q1 * p3 + q3 * p1) + p0 * q1 * q3))) * sqrt3;
        } else {
            val = c1 * (3.0f * (q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3)) * q2 - q2 * q2 * q2)
                + c2 * (3.0f * (q1 * q1 - q3 * q3) * q4 - 6.0f * q0 * q1 * q3);
        }
        df[48 + (lane - 24)] = val;
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase A4 (28 lanes): B112[20] (0..19) + Q_norm[8] (20..27)
    if (lane < 20) {
        int pair_idx = lane >> 1;
        int r = lane & 1;
        int ca, cb;
        tri4_unpack(pair_idx, ca, cb);
        const float* ur = &su[r * 12];
        float dot = svt[0 * 4 + ca] * ur[0 * 4 + cb]
                  + svt[1 * 4 + ca] * ur[1 * 4 + cb]
                  + svt[2 * 4 + ca] * ur[2 * 4 + cb];
        df[28 + lane] = dot * ((ca == cb) ? c112 : c112_s2);
    } else if (lane < 28) {
        int k = lane - 20;
        int r = k >> 2;
        int c = k & 3;
        const float* ur = &su[r * 12];
        float ux = ur[0 * 4 + c], uy = ur[1 * 4 + c], uz = ur[2 * 4 + c];
        df[52 + k] = ux * ux + uy * uy + uz * uz;
    }
}

template <bool WARP_SYNC_ONLY, typename GRedPtrT>
__device__ __forceinline__ void k2_readout_bwd_wave32(
    const float* gd,
    const float* s_a1,
    const float* s_a2,
    const float* s_wp2,
    const float* sm,
    const float* sm0,
    const float* svt,
    const float* spq,
    const float* su,
    float* act_w,
    GRedPtrT gred,
    int lane,
    bool valid_atom
) {
    const float sqrt2   = 1.4142135623730951f;
    const float sqrt3   = 1.7320508075688772f;
    const float inv_s2  = 0.7071067811865475f;
    const float inv_s6  = 0.4082482904638631f;
    const float c112    = -0.4472135954999579f;
    const float c112_s2 = -0.6324555320336759f;
    const float c1      = 0.23904572186687872f;
    const float c2      = 0.20701966780270625f;

    float c_inv_d0 = spq[0];
    float c_inv_dp = spq[1];

    // Keep the 88-float allocation. C3 reuses C1's partials after the C2 fence.
    float* gQ = act_w + 24;
    float* gm0 = act_w + 40;
    float* gPQ = gm0;
    float* gVT = act_w + 56;

    // Phase C1 (all 32 lanes): gU[24] (0..23) + S0 grad & d0 partials (24..31)
    if (lane < 24) {
        int r = (lane >= 12) ? 1 : 0;
        int rem = lane - r * 12;
        int axis = rem >> 2;
        int c = rem & 3;
        float gu = (2.0f * gd[52 + r * 4 + c]) * su[lane];
        #pragma unroll
        for (int ca = 0; ca < 4; ++ca) {
            if (ca <= c) {
                int pidx = tri4_pack_ordered(ca, c);
                float sc = (ca == c) ? c112 : c112_s2;
                gu += (gd[28 + pidx * 2 + r] * sc) * svt[axis * 4 + ca];
            }
        }
        act_w[lane] = gu;
    } else {
        int c = lane - 24;
        float gm0_c = gd[c];
        if (valid_atom) gred[32 + c] = gm0_c * c_inv_d0;
        gm0[c] = gm0_c * sm0[c];
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase C2 (25 lanes): gV[12] + gQ[12] + gred[40]
    if (lane < 12) {
        int axis = lane >> 2;
        int c = lane & 3;
        float gv = 0.0f;
        #pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            int pidx = tri4_pack_sym(c, cb);
            float gg1 = ((c == cb) ? 2.0f : sqrt2) * gd[8 + pidx];
            gv += gg1 * svt[axis * 4 + cb];
        }
        #pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            if (cb >= c) {
                int pidx = tri4_pack_ordered(c, cb);
                float sc = (c == cb) ? c112 : c112_s2;
                gv += (gd[28 + pidx * 2 + 0] * sc) * su[0 * 12 + axis * 4 + cb];
                gv += (gd[28 + pidx * 2 + 1] * sc) * su[1 * 12 + axis * 4 + cb];
            }
        }
        float q0x, q0y, q0z, q1x, q1y, q1z;
        const K2PQ pq = k2_load_pq(spq);
        q_row_from_pq(pq, 0, axis, q0x, q0y, q0z);
        q_row_from_pq(pq, 1, axis, q1x, q1y, q1z);
        gv += q0x * act_w[0 * 12 + 0 * 4 + c]
            + q0y * act_w[0 * 12 + 1 * 4 + c]
            + q0z * act_w[0 * 12 + 2 * 4 + c]
            + q1x * act_w[1 * 12 + 0 * 4 + c]
            + q1y * act_w[1 * 12 + 1 * 4 + c]
            + q1z * act_w[1 * 12 + 2 * 4 + c];
        gVT[lane] = gv;
    } else if (lane < 24) {
        int k = lane - 12;
        int r = (k >= 6) ? 1 : 0;
        int sym = k - r * 6;
        int a = (sym == 0 || sym == 3 || sym == 5) ? 0 : ((sym == 1 || sym == 4) ? 1 : 2);
        int b = (sym == 0) ? 0 : ((sym == 1 || sym == 3) ? 1 : 2);
        float gq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (sym < 3) {
                gq += act_w[r * 12 + a * 4 + c] * svt[a * 4 + c];
            } else {
                gq += act_w[r * 12 + a * 4 + c] * svt[b * 4 + c]
                    + act_w[r * 12 + b * 4 + c] * svt[a * 4 + c];
            }
        }
        gQ[r * 8 + sym] = gq;
    } else if (lane == 24) {
        float g_d0_from_m0 = gm0[0] + gm0[1] + gm0[2] + gm0[3]
                           + gm0[4] + gm0[5] + gm0[6] + gm0[7];
        if (valid_atom) {
            gred[40] = (gd[60] - g_d0_from_m0 * c_inv_d0) * (0.5f * c_inv_d0);
        }
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase C3 (10 lanes): gp[0..4] + gq[0..4]
    if (lane < 10) {
        int r = (lane >= 5) ? 1 : 0;
        int comp = lane - r * 5;
        const auto [p0, p1, p2, p3, p4, q0, q1, q2, q3, q4] = k2_load_pq(spq);

        float pp = 0.0f, pq = 0.0f, qq = 0.0f;
        if (comp == 0) {
            pp = 2.0f * (c1 * p0 * p2 - c2 * p1 * p3);
            pq = c1 * (p0 * q2 + q0 * p2) - c2 * (p1 * q3 + p3 * q1);
            qq = 2.0f * (c1 * q0 * q2 - c2 * q1 * q3);
        } else if (comp == 1) {
            pp = -c1 * p1 * p2 + 2.0f * c2 * (p1 * p4 - p0 * p3);
            pq = -0.5f * c1 * (p1 * q2 + q1 * p2) + c2 * (p1 * q4 + q1 * p4 - p0 * q3 - q0 * p3);
            qq = -c1 * q1 * q2 + 2.0f * c2 * (q1 * q4 - q0 * q3);
        } else if (comp == 2) {
            pp = c1 * (p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3) - p2 * p2);
            pq = c1 * (p0 * q0 + p4 * q4 - 0.5f * (p1 * q1 + p3 * q3) - p2 * q2);
            qq = c1 * (q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3) - q2 * q2);
        } else if (comp == 3) {
            pp = -c1 * p3 * p2 - 2.0f * c2 * (p3 * p4 + p0 * p1);
            pq = -0.5f * c1 * (p3 * q2 + q3 * p2) + c2 * (-p3 * q4 - q3 * p4 - p0 * q1 - q0 * p1);
            qq = -c1 * q3 * q2 - 2.0f * c2 * (q3 * q4 + q0 * q1);
        } else {
            pp = 2.0f * c1 * p4 * p2 + c2 * (p1 * p1 - p3 * p3);
            pq = c1 * (p4 * q2 + q4 * p2) + c2 * (p1 * q1 - p3 * q3);
            qq = 2.0f * c1 * q4 * q2 + c2 * (q1 * q1 - q3 * q3);
        }

        const float* gQr = gQ + r * 8;
        float gQ_term = (comp == 0) ? (gQr[3] * inv_s2)
                      : ((comp == 1) ? (gQr[4] * inv_s2)
                      : ((comp == 2) ? ((-gQr[0] - gQr[1] + 2.0f * gQr[2]) * inv_s6)
                      : ((comp == 3) ? (gQr[5] * inv_s2)
                      : ((gQr[0] - gQr[1]) * inv_s2))));

        const fvec4 gb = *reinterpret_cast<const fvec4*>(gd + 48);
        float gb0 = gb.x, gb1 = gb.y * sqrt3, gb2 = gb.z * sqrt3, gb3 = gb.w;
        float gpq = (r == 0)
            ? (gQ_term + 3.0f * gb0 * pp + 2.0f * gb1 * pq + gb2 * qq)
            : (gQ_term + gb1 * pp + 2.0f * gb2 * pq + 3.0f * gb3 * qq);
        gPQ[r * 8 + comp] = gpq;
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase C4 (20 lanes): gT[5,4] follows gV[3,4]
    if (lane < 20) {
        int comp = lane >> 2;
        int c = lane & 3;
        float gt = gPQ[comp] * s_wp2[c * 2 + 0]
                 + gPQ[8 + comp] * s_wp2[c * 2 + 1];
        #pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            int pidx = tri4_pack_sym(c, cb);
            float gg2 = ((c == cb) ? 2.0f : sqrt2) * gd[18 + pidx];
            gt += gg2 * svt[12 + comp * 4 + cb];
        }
        gVT[12 + lane] = gt;
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase C5 (all 32 lanes): gm = gVT @ A^T -> coalesced 128B G_RED[ii, 0..31] + gred[41..47]
    {
        int row = lane >> 2;
        int c = lane & 3;
        const float* Amat = (lane < 12) ? s_a1 : s_a2;
        const float* gvt_row = gVT + row * 4;
        float gm = gvt_row[0] * Amat[c * 4 + 0]
                 + gvt_row[1] * Amat[c * 4 + 1]
                 + gvt_row[2] * Amat[c * 4 + 2]
                 + gvt_row[3] * Amat[c * 4 + 3];
        if (valid_atom) {
            gred[lane] = gm * c_inv_dp;
        }
        float g_dp_from_m = sum_32(gm * sm[lane]);
        if (valid_atom) {
            if (lane == 0) {
                gred[41] = (gd[61] - g_dp_from_m * c_inv_dp) * (0.5f * c_inv_dp);
            } else if (lane <= 6) {
                gred[41 + lane] = 0.0f;
            }
        }
    }
}

// ===========================================================================
// P0 + RC3: Pointer-Induction Guarded K4-Packed Explicit-AS1 gvec4 Matvecs
//   - Guarded `[K/4 + 1, N, 4]` tensors eliminate past-the-end pointer UB
//   - W2: 29-31 ops/4K (-18%); SN3 U4: 6.5 ops/4K (-63.9%!), 0-bit FMA order
// ===========================================================================
template <int P, int K_LIM, int STRIDE>
__device__ __forceinline__ void fit32_3out_pk4(
    float h, const gvec4* __restrict__ W_pk4, int lane,
    float& a, float& b, float& c
) {
    constexpr int T_FULL = K_LIM / 4;
    const gvec4* wp = W_pk4 + (P * 8) * STRIDE + lane;
    #pragma unroll 1
    for (int t = 0; t < T_FULL; ++t) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        fvec4 q2 = wp[64];
        float x0 = __shfl_sync(0xffffffffu, h, t * 4 + 0);
        float x1 = __shfl_sync(0xffffffffu, h, t * 4 + 1);
        float x2 = __shfl_sync(0xffffffffu, h, t * 4 + 2);
        float x3 = __shfl_sync(0xffffffffu, h, t * 4 + 3);
        a = fmaf(x0, q0.x, a); b = fmaf(x0, q1.x, b); c = fmaf(x0, q2.x, c);
        a = fmaf(x1, q0.y, a); b = fmaf(x1, q1.y, b); c = fmaf(x1, q2.y, c);
        a = fmaf(x2, q0.z, a); b = fmaf(x2, q1.z, b); c = fmaf(x2, q2.z, c);
        a = fmaf(x3, q0.w, a); b = fmaf(x3, q1.w, b); c = fmaf(x3, q2.w, c);
        wp += STRIDE;
    }
    if constexpr ((K_LIM & 3) == 2) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        fvec4 q2 = wp[64];
        float x0 = __shfl_sync(0xffffffffu, h, T_FULL * 4 + 0);
        float x1 = __shfl_sync(0xffffffffu, h, T_FULL * 4 + 1);
        a = fmaf(x0, q0.x, a); b = fmaf(x0, q1.x, b); c = fmaf(x0, q2.x, c);
        a = fmaf(x1, q0.y, a); b = fmaf(x1, q1.y, b); c = fmaf(x1, q2.y, c);
    }
}

template <int P, int STRIDE>
__device__ __forceinline__ void fit32_2out_pk4(
    float h, const gvec4* __restrict__ W_pk4, int lane,
    float& a, float& b
) {
    const gvec4* wp = W_pk4 + (P * 8) * STRIDE + lane;
    #pragma unroll 1
    for (int t = 0; t < 8; ++t) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        float x0 = __shfl_sync(0xffffffffu, h, t * 4 + 0);
        float x1 = __shfl_sync(0xffffffffu, h, t * 4 + 1);
        float x2 = __shfl_sync(0xffffffffu, h, t * 4 + 2);
        float x3 = __shfl_sync(0xffffffffu, h, t * 4 + 3);
        a = fmaf(x0, q0.x, a); b = fmaf(x0, q1.x, b);
        a = fmaf(x1, q0.y, a); b = fmaf(x1, q1.y, b);
        a = fmaf(x2, q0.z, a); b = fmaf(x2, q1.z, b);
        a = fmaf(x3, q0.w, a); b = fmaf(x3, q1.w, b);
        wp += STRIDE;
    }
}

// ===========================================================================
// Kernel 2 (P0): 1-Wave32/Atom + AS1 Packed-K4 gvec4 FittingNet (W=1,2,4,8)
// ===========================================================================
template <int WARPS_PER_BLK, bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_node_fused_impl(
    const gfloat* __restrict__ RED,
    const int32_t* __restrict__ ATYPE,
    const gfloat* __restrict__ A1,
    const gfloat* __restrict__ A2,
    const gfloat* __restrict__ WP2,
    const gvec4* __restrict__ FW0_PK4,
    const gvec4* __restrict__ FW0_T64_PK4,
    const gfloat* __restrict__ B0_TYPE,
    const gvec4* __restrict__ FW1_PK4,
    const gvec4* __restrict__ FW1_T_PK4,
    const gfloat* __restrict__ FB1,
    const gvec4* __restrict__ FW2_PK4,
    const gvec4* __restrict__ FW2_T_PK4,
    const gfloat* __restrict__ FB2,
    const gfloat* __restrict__ FW3,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    const gdouble* __restrict__ OUT_BIAS,
    gfloat* __restrict__ G_RED,
    gdouble* __restrict__ ATOM_E,
    int N,
    int T_ACT,
    float* s_a1,
    float* s_a2,
    float* s_wp2,
    float (*s_feat)[64],
    float (*s_act)[88],
    float (*s_m)[32],
    float (*s_m0)[8],
    float (*s_vt)[32],
    float (*s_pq)[12],
    float (*s_u)[24]
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int i = blockIdx.x * WARPS_PER_BLK + warp;
    bool valid_atom = (i < N);
    int64_t ii = valid_atom ? static_cast<int64_t>(i) : 0;

    if (tid < 16) s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    if (tid < 8) s_wp2[tid] = WP2[tid];
    __syncthreads();  // Ensure s_a1/s_a2/s_wp2 visible to all warps before ReadoutFwd

    // Stage A: Wave32-Parallel ReadoutFwd (warp-local sync, zero cross-warp stall!)
    k2_readout_fwd_wave32<true>(
        RED + ii * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        s_feat[warp], s_m[warp], s_m0[warp], s_vt[warp], s_pq[warp], s_u[warp]
    );
    __syncwarp(0xffffffffu);

    // Stage B (P0): Zero-Barrier AS1 Packed-K4 gvec4 Register-Shuffle FittingNet
    int ti_raw = ATYPE[ii];
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;
    float feat_lo = s_feat[warp][lane];
    float feat_hi = s_feat[warp][lane + 32];

    // Layer 0: 62 -> 96
    int64_t b0_off = static_cast<int64_t>(ti) * 96;
    float z0_0 = B0_TYPE[b0_off + lane];
    float z0_1 = B0_TYPE[b0_off + lane + 32];
    float z0_2 = B0_TYPE[b0_off + lane + 64];
    fit32_3out_pk4<0, 32, 96>(feat_lo, FW0_PK4, lane, z0_0, z0_1, z0_2);
    fit32_3out_pk4<1, 30, 96>(feat_hi, FW0_PK4, lane, z0_0, z0_1, z0_2);
    float s0_0 = sigmoid_fast(z0_0);
    float s0_1 = sigmoid_fast(z0_1);
    float s0_2 = sigmoid_fast(z0_2);
    float h0_0 = z0_0 * s0_0, d0_0 = s0_0 * (1.0f + z0_0 * (1.0f - s0_0));
    float h0_1 = z0_1 * s0_1, d0_1 = s0_1 * (1.0f + z0_1 * (1.0f - s0_1));
    float h0_2 = z0_2 * s0_2, d0_2 = s0_2 * (1.0f + z0_2 * (1.0f - s0_2));

    // Layer 1: 96 -> 96 + SiLU + ResNet
    float z1_0 = FB1[lane];
    float z1_1 = FB1[lane + 32];
    float z1_2 = FB1[lane + 64];
    fit32_3out_pk4<0, 32, 96>(h0_0, FW1_PK4, lane, z1_0, z1_1, z1_2);
    fit32_3out_pk4<1, 32, 96>(h0_1, FW1_PK4, lane, z1_0, z1_1, z1_2);
    fit32_3out_pk4<2, 32, 96>(h0_2, FW1_PK4, lane, z1_0, z1_1, z1_2);
    float s1_0 = sigmoid_fast(z1_0);
    float s1_1 = sigmoid_fast(z1_1);
    float s1_2 = sigmoid_fast(z1_2);
    float h1_0 = z1_0 * s1_0 + h0_0, d1_0 = s1_0 * (1.0f + z1_0 * (1.0f - s1_0));
    float h1_1 = z1_1 * s1_1 + h0_1, d1_1 = s1_1 * (1.0f + z1_1 * (1.0f - s1_1));
    float h1_2 = z1_2 * s1_2 + h0_2, d1_2 = s1_2 * (1.0f + z1_2 * (1.0f - s1_2));

    // Layer 2: 96 -> 96 + SiLU + ResNet
    float z2_0 = FB2[lane];
    float z2_1 = FB2[lane + 32];
    float z2_2 = FB2[lane + 64];
    fit32_3out_pk4<0, 32, 96>(h1_0, FW2_PK4, lane, z2_0, z2_1, z2_2);
    fit32_3out_pk4<1, 32, 96>(h1_1, FW2_PK4, lane, z2_0, z2_1, z2_2);
    fit32_3out_pk4<2, 32, 96>(h1_2, FW2_PK4, lane, z2_0, z2_1, z2_2);
    float s2_0 = sigmoid_fast(z2_0);
    float s2_1 = sigmoid_fast(z2_1);
    float s2_2 = sigmoid_fast(z2_2);
    float w3_0 = FW3[lane];
    float w3_1 = FW3[lane + 32];
    float w3_2 = FW3[lane + 64];

    if constexpr (COMPUTE_ENERGY) {
        float h2_0 = z2_0 * s2_0 + h1_0;
        float h2_1 = z2_1 * s2_1 + h1_1;
        float h2_2 = z2_2 * s2_2 + h1_2;
        double y = energy_96(h2_0, h2_1, h2_2, w3_0, w3_1, w3_2);
        if (lane == 0 && valid_atom) {
            ATOM_E[ii] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti];
        }
    }

    // Backward Layer 2
    float gz2_0 = w3_0 * (s2_0 * (1.0f + z2_0 * (1.0f - s2_0)));
    float gz2_1 = w3_1 * (s2_1 * (1.0f + z2_1 * (1.0f - s2_1)));
    float gz2_2 = w3_2 * (s2_2 * (1.0f + z2_2 * (1.0f - s2_2)));
    float gh1_0 = w3_0, gh1_1 = w3_1, gh1_2 = w3_2;
    fit32_3out_pk4<0, 32, 96>(gz2_0, FW2_T_PK4, lane, gh1_0, gh1_1, gh1_2);
    fit32_3out_pk4<1, 32, 96>(gz2_1, FW2_T_PK4, lane, gh1_0, gh1_1, gh1_2);
    fit32_3out_pk4<2, 32, 96>(gz2_2, FW2_T_PK4, lane, gh1_0, gh1_1, gh1_2);

    // Backward Layer 1
    float gz1_0 = gh1_0 * d1_0;
    float gz1_1 = gh1_1 * d1_1;
    float gz1_2 = gh1_2 * d1_2;
    float gh0_0 = gh1_0, gh0_1 = gh1_1, gh0_2 = gh1_2;
    fit32_3out_pk4<0, 32, 96>(gz1_0, FW1_T_PK4, lane, gh0_0, gh0_1, gh0_2);
    fit32_3out_pk4<1, 32, 96>(gz1_1, FW1_T_PK4, lane, gh0_0, gh0_1, gh0_2);
    fit32_3out_pk4<2, 32, 96>(gz1_2, FW1_T_PK4, lane, gh0_0, gh0_1, gh0_2);

    // Backward Layer 0 -> g_desc62 in s_feat[warp][0..61]
    float gz0_0 = gh0_0 * d0_0;
    float gz0_1 = gh0_1 * d0_1;
    float gz0_2 = gh0_2 * d0_2;
    float gd0 = 0.0f, gd1 = 0.0f;
    fit32_2out_pk4<0, 64>(gz0_0, FW0_T64_PK4, lane, gd0, gd1);
    fit32_2out_pk4<1, 64>(gz0_1, FW0_T64_PK4, lane, gd0, gd1);
    fit32_2out_pk4<2, 64>(gz0_2, FW0_T64_PK4, lane, gd0, gd1);
    s_feat[warp][lane] = gd0;
    s_feat[warp][lane + 32] = gd1;
    __syncwarp(0xffffffffu);

    // Stage C: Wave32-Parallel ReadoutBwd -> G_RED[ii, 48]
    k2_readout_bwd_wave32<true>(
        s_feat[warp], s_a1, s_a2, s_wp2,
        s_m[warp], s_m0[warp], s_vt[warp], s_pq[warp], s_u[warp],
        s_act[warp], G_RED + ii * 48, lane, valid_atom
    );
}

// ===========================================================================
// P1 + RC3: 3-Wave Split-N FittingNet Core (Pointer-Induct + U4 -> 6.5 ops/4K!)
//   - Used by BOTH standalone `dpa4c_k2_sn3_e{0,1}` (96T) AND fused `dpa4c_k12`!
// ===========================================================================
template <int K_DIM, int STRIDE>
__device__ __forceinline__ float fit_sn3_pk4(
    const float* s_in, const gvec4* __restrict__ W_pk4, int n, float acc
) {
    constexpr int T_FULL = K_DIM / 4;
    const gvec4* wp = W_pk4 + n;
    #pragma unroll 4
    for (int t = 0; t < T_FULL; ++t) {
        fvec4 q = *wp;
        acc = fmaf(s_in[t * 4 + 0], q.x, acc);
        acc = fmaf(s_in[t * 4 + 1], q.y, acc);
        acc = fmaf(s_in[t * 4 + 2], q.z, acc);
        acc = fmaf(s_in[t * 4 + 3], q.w, acc);
        wp += STRIDE;
    }
    if constexpr ((K_DIM & 3) == 2) {
        fvec4 q = *wp;
        acc = fmaf(s_in[T_FULL * 4 + 0], q.x, acc);
        acc = fmaf(s_in[T_FULL * 4 + 1], q.y, acc);
    }
    return acc;
}

template <bool COMPUTE_ENERGY, typename RedPtrT>
__device__ __forceinline__ void k2_split_n3_core(
    RedPtrT red_i,
    int ti,
    int64_t ii,
    const uint64_t* __restrict__ DESC,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    float* s_a1,
    float* s_a2,
    float* s_wp2,
    float* s_feat,
    float* s_act_a,
    float* s_act_b,
    float* s_m,
    float* s_m0,
    float* s_vt,
    float* s_pq,
    float* s_u,
    double* s_ew
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const gfloat* __restrict__ A1          = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2          = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2         = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    const gvec4*  __restrict__ FW0_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4);
    const gvec4*  __restrict__ FW0_T64_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4);
    const gfloat* __restrict__ B0_TYPE     = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gvec4*  __restrict__ FW1_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4);
    const gvec4*  __restrict__ FW1_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4);
    const gfloat* __restrict__ FB1         = desc_ptr<const gfloat*>(DESC, DESC_FB1);
    const gvec4*  __restrict__ FW2_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4);
    const gvec4*  __restrict__ FW2_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4);
    const gfloat* __restrict__ FB2         = desc_ptr<const gfloat*>(DESC, DESC_FB2);
    const gfloat* __restrict__ FW3         = desc_ptr<const gfloat*>(DESC, DESC_FW3);
    const gdouble* __restrict__ OUT_BIAS   = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
    gfloat* __restrict__ G_RED             = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    gdouble* __restrict__ ATOM_E           = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);

    // Stage A: Wave 0 loads A1/A2/WP2 and runs Wave32-parallel ReadoutFwd -> s_feat[0..63]
    if (warp == 0) {
        if (lane < 16) s_a1[lane] = A1[lane];
        else           s_a2[lane - 16] = A2[lane - 16];
        if (lane < 8)  s_wp2[lane] = WP2[lane];
        __syncwarp(0xffffffffu);
        k2_readout_fwd_wave32<true>(
            red_i, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            s_feat, s_m, s_m0, s_vt, s_pq, s_u
        );
    }
    __syncthreads();  // Barrier #1: s_feat[0..63] visible to Waves 0..2

    // Stage B: 3-Wave Split-N (Waves 0..2 own neurons 0..95, 1 neuron per lane!)
    float h0 = 0.0f, d0 = 0.0f, h1 = 0.0f, d1 = 0.0f;
    float z2 = 0.0f, s2 = 0.0f, w3 = 0.0f;
    if (tid < 96) {
        // Layer 0: 62 -> 96
        float z0 = fit_sn3_pk4<62, 96>(s_feat, FW0_PK4, tid, B0_TYPE[static_cast<int64_t>(ti) * 96 + tid]);
        float s0 = sigmoid_fast(z0);
        h0 = z0 * s0;
        d0 = s0 * (1.0f + z0 * (1.0f - s0));
        s_act_a[tid] = h0;
    }
    __syncthreads();  // Barrier #2: h0[0..95] ready

    if (tid < 96) {
        // Layer 1: 96 -> 96 + SiLU + ResNet
        float z1 = fit_sn3_pk4<96, 96>(s_act_a, FW1_PK4, tid, FB1[tid]);
        float s1 = sigmoid_fast(z1);
        h1 = z1 * s1 + h0;
        d1 = s1 * (1.0f + z1 * (1.0f - s1));
        s_act_b[tid] = h1;
    }
    __syncthreads();  // Barrier #3: h1[0..95] ready

    if (tid < 96) {
        // Layer 2: 96 -> 96 + SiLU + ResNet + Energy + gz2
        z2 = fit_sn3_pk4<96, 96>(s_act_b, FW2_PK4, tid, FB2[tid]);
        s2 = sigmoid_fast(z2);
        w3 = FW3[tid];
        if constexpr (COMPUTE_ENERGY) {
            float h2 = z2 * s2 + h1;
            double wave = wsum64_3arg(energy_product(h2, w3));
            if (lane == 0) s_ew[energy_slot(warp)] = wave;
        }
        s_act_a[tid] = w3 * (s2 * (1.0f + z2 * (1.0f - s2)));
    }
    __syncthreads();  // Barrier #4: gz2 and the three warp sums are ready

    if constexpr (COMPUTE_ENERGY) {
        if (tid == 0)
            ATOM_E[ii] = (s_ew[0] + s_ew[1] + s_ew[3]) + static_cast<double>(FB3_val) + OUT_BIAS[ti];
    }

    if (tid < 96) {
        // Backward Layer 2: 96 -> 96
        float gh1 = fit_sn3_pk4<96, 96>(s_act_a, FW2_T_PK4, tid, w3);
        s_act_b[tid] = gh1 * d1;
        // Keep gh1 in z2 register (dead!) for residual skip in Backward Layer 1
        z2 = gh1;
    }
    __syncthreads();  // Barrier #5: gz1[0..95] ready

    if (tid < 96) {
        // Backward Layer 1: 96 -> 96
        float gh0 = fit_sn3_pk4<96, 96>(s_act_b, FW1_T_PK4, tid, z2);
        s_act_a[tid] = gh0 * d0;
    }
    __syncthreads();  // Barrier #6: gz0[0..95] ready

    if (tid < 64) {
        // Backward Layer 0: 96 -> 64 (Waves 0..1)
        s_feat[tid] = fit_sn3_pk4<96, 64>(s_act_a, FW0_T64_PK4, tid, 0.0f);
    }
    __syncthreads();  // Barrier #7: s_feat[0..61] (g_desc62) ready for Wave 0 Stage C

    // Stage C: Wave 0 runs Wave32-parallel ReadoutBwd reusing s_act_a[0..87]
    if (warp == 0) {
        k2_readout_bwd_wave32<true>(
            s_feat, s_a1, s_a2, s_wp2,
            s_m, s_m0, s_vt, s_pq, s_u,
            s_act_a, G_RED + ii * 48, lane, true
        );
    }
}

// ===========================================================================
// RC3 B2W4: Register-Batched 2-Atoms/Warp Static-LMS K2 (8 atoms/CTA, 94/103 regs!)
//   - 24 FP32 FMAs per 3 LSU_LD_B128 weight loads, 40 waves/MP, ZERO Stage-B barriers
// ===========================================================================
template <int P, int K_LIM, int STRIDE>
__device__ __forceinline__ void fit32_b2_3out_pk4(
    float h0, float h1,
    const gvec4* __restrict__ W_pk4, int lane,
    float& a0, float& b0, float& c0,
    float& a1, float& b1, float& c1
) {
    constexpr int T_FULL = K_LIM / 4;
    const gvec4* wp = W_pk4 + (P * 8) * STRIDE + lane;
    #pragma unroll 1
    for (int t = 0; t < T_FULL; ++t) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        fvec4 q2 = wp[64];
        float x00 = __shfl_sync(0xffffffffu, h0, t * 4 + 0);
        float x10 = __shfl_sync(0xffffffffu, h1, t * 4 + 0);
        a0 = fmaf(x00, q0.x, a0); b0 = fmaf(x00, q1.x, b0); c0 = fmaf(x00, q2.x, c0);
        a1 = fmaf(x10, q0.x, a1); b1 = fmaf(x10, q1.x, b1); c1 = fmaf(x10, q2.x, c1);

        float x01 = __shfl_sync(0xffffffffu, h0, t * 4 + 1);
        float x11 = __shfl_sync(0xffffffffu, h1, t * 4 + 1);
        a0 = fmaf(x01, q0.y, a0); b0 = fmaf(x01, q1.y, b0); c0 = fmaf(x01, q2.y, c0);
        a1 = fmaf(x11, q0.y, a1); b1 = fmaf(x11, q1.y, b1); c1 = fmaf(x11, q2.y, c1);

        float x02 = __shfl_sync(0xffffffffu, h0, t * 4 + 2);
        float x12 = __shfl_sync(0xffffffffu, h1, t * 4 + 2);
        a0 = fmaf(x02, q0.z, a0); b0 = fmaf(x02, q1.z, b0); c0 = fmaf(x02, q2.z, c0);
        a1 = fmaf(x12, q0.z, a1); b1 = fmaf(x12, q1.z, b1); c1 = fmaf(x12, q2.z, c1);

        float x03 = __shfl_sync(0xffffffffu, h0, t * 4 + 3);
        float x13 = __shfl_sync(0xffffffffu, h1, t * 4 + 3);
        a0 = fmaf(x03, q0.w, a0); b0 = fmaf(x03, q1.w, b0); c0 = fmaf(x03, q2.w, c0);
        a1 = fmaf(x13, q0.w, a1); b1 = fmaf(x13, q1.w, b1); c1 = fmaf(x13, q2.w, c1);
        wp += STRIDE;
    }
    if constexpr ((K_LIM & 3) == 2) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        fvec4 q2 = wp[64];
        float x00 = __shfl_sync(0xffffffffu, h0, T_FULL * 4 + 0);
        float x10 = __shfl_sync(0xffffffffu, h1, T_FULL * 4 + 0);
        a0 = fmaf(x00, q0.x, a0); b0 = fmaf(x00, q1.x, b0); c0 = fmaf(x00, q2.x, c0);
        a1 = fmaf(x10, q0.x, a1); b1 = fmaf(x10, q1.x, b1); c1 = fmaf(x10, q2.x, c1);

        float x01 = __shfl_sync(0xffffffffu, h0, T_FULL * 4 + 1);
        float x11 = __shfl_sync(0xffffffffu, h1, T_FULL * 4 + 1);
        a0 = fmaf(x01, q0.y, a0); b0 = fmaf(x01, q1.y, b0); c0 = fmaf(x01, q2.y, c0);
        a1 = fmaf(x11, q0.y, a1); b1 = fmaf(x11, q1.y, b1); c1 = fmaf(x11, q2.y, c1);
    }
}

template <int P, int STRIDE>
__device__ __forceinline__ void fit32_b2_2out_pk4(
    float h0, float h1,
    const gvec4* __restrict__ W_pk4, int lane,
    float& a0, float& b0,
    float& a1, float& b1
) {
    const gvec4* wp = W_pk4 + (P * 8) * STRIDE + lane;
    #pragma unroll 1
    for (int t = 0; t < 8; ++t) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        float x00 = __shfl_sync(0xffffffffu, h0, t * 4 + 0);
        float x10 = __shfl_sync(0xffffffffu, h1, t * 4 + 0);
        a0 = fmaf(x00, q0.x, a0); b0 = fmaf(x00, q1.x, b0);
        a1 = fmaf(x10, q0.x, a1); b1 = fmaf(x10, q1.x, b1);

        float x01 = __shfl_sync(0xffffffffu, h0, t * 4 + 1);
        float x11 = __shfl_sync(0xffffffffu, h1, t * 4 + 1);
        a0 = fmaf(x01, q0.y, a0); b0 = fmaf(x01, q1.y, b0);
        a1 = fmaf(x11, q0.y, a1); b1 = fmaf(x11, q1.y, b1);

        float x02 = __shfl_sync(0xffffffffu, h0, t * 4 + 2);
        float x12 = __shfl_sync(0xffffffffu, h1, t * 4 + 2);
        a0 = fmaf(x02, q0.z, a0); b0 = fmaf(x02, q1.z, b0);
        a1 = fmaf(x12, q0.z, a1); b1 = fmaf(x12, q1.z, b1);

        float x03 = __shfl_sync(0xffffffffu, h0, t * 4 + 3);
        float x13 = __shfl_sync(0xffffffffu, h1, t * 4 + 3);
        a0 = fmaf(x03, q0.w, a0); b0 = fmaf(x03, q1.w, b0);
        a1 = fmaf(x13, q0.w, a1); b1 = fmaf(x13, q1.w, b1);
        wp += STRIDE;
    }
}

template <int WARPS_PER_BLK, bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_batched2_impl(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    int N,
    int T_ACT,
    float* s_a1,        // [16]
    float* s_a2,        // [16]
    float* s_wp2,       // [8]
    float* s_saved,     // [2 * WARPS_PER_BLK * 112]
    float* s_wbuf       // [WARPS_PER_BLK * 152]
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const gfloat* __restrict__ RED         = desc_ptr<const gfloat*>(DESC, DESC_RED);
    const gfloat* __restrict__ A1          = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2          = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2         = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    const gfloat* __restrict__ B0_TYPE     = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* __restrict__ FB1         = desc_ptr<const gfloat*>(DESC, DESC_FB1);
    const gfloat* __restrict__ FB2         = desc_ptr<const gfloat*>(DESC, DESC_FB2);
    const gfloat* __restrict__ FW3         = desc_ptr<const gfloat*>(DESC, DESC_FW3);
    const gdouble* __restrict__ OUT_BIAS   = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
    gfloat* __restrict__ G_RED             = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    gdouble* __restrict__ ATOM_E           = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
    const gvec4*  __restrict__ FW0_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4);
    const gvec4*  __restrict__ FW1_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4);
    const gvec4*  __restrict__ FW2_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4);
    const gvec4*  __restrict__ FW2_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4);
    const gvec4*  __restrict__ FW1_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4);
    const gvec4*  __restrict__ FW0_T64_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4);

    if (tid < 16) s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    if (tid < 8) s_wp2[tid] = WP2[tid];
    __syncthreads();

    int base_atom = blockIdx.x * (WARPS_PER_BLK * 2) + wid;
    int i0 = base_atom;
    int i1 = base_atom + WARPS_PER_BLK;
    bool v0 = (i0 < N), v1 = (i1 < N);
    int64_t ii0 = v0 ? static_cast<int64_t>(i0) : 0;
    int64_t ii1 = v1 ? static_cast<int64_t>(i1) : 0;

    float* df_w = s_wbuf + wid * 152;
    float* act_w = df_w + 64;
    float* sv0 = s_saved + (wid * 2 + 0) * 112;
    float* sv1 = s_saved + (wid * 2 + 1) * 112;

    // Stage A: Sequential warp-local ReadoutFwd for the 2 atoms (RAW + WAR syncwarp around df_w)
    float flo0, fhi0, flo1, fhi1;
    k2_readout_fwd_wave32<true>(RED + ii0 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_w, sv0, sv0 + 32, sv0 + 44, sv0 + 76, sv0 + 88);
    __syncwarp(0xffffffffu);
    flo0 = df_w[lane]; fhi0 = df_w[lane + 32];
    __syncwarp(0xffffffffu);

    k2_readout_fwd_wave32<true>(RED + ii1 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_w, sv1, sv1 + 32, sv1 + 44, sv1 + 76, sv1 + 88);
    __syncwarp(0xffffffffu);
    flo1 = df_w[lane]; fhi1 = df_w[lane + 32];

    int ti0 = ATYPE[ii0]; ti0 = (static_cast<uint32_t>(ti0) < static_cast<uint32_t>(T_ACT)) ? ti0 : 0;
    int ti1 = ATYPE[ii1]; ti1 = (static_cast<uint32_t>(ti1) < static_cast<uint32_t>(T_ACT)) ? ti1 : 0;

    // Stage B: Batched 2-Atoms/Warp FittingNet (zero barriers!)
    int64_t b0_0 = static_cast<int64_t>(ti0) * 96;
    int64_t b0_1 = static_cast<int64_t>(ti1) * 96;
    float a0 = B0_TYPE[b0_0 + lane], b0 = B0_TYPE[b0_0 + lane + 32], c0 = B0_TYPE[b0_0 + lane + 64];
    float a1 = B0_TYPE[b0_1 + lane], b1 = B0_TYPE[b0_1 + lane + 32], c1 = B0_TYPE[b0_1 + lane + 64];
    fit32_b2_3out_pk4<0, 32, 96>(flo0, flo1, FW0_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<1, 30, 96>(fhi0, fhi1, FW0_PK4, lane, a0, b0, c0, a1, b1, c1);
    float s;
    s = sigmoid_fast(a0); float h0_00 = a0 * s, d0_00 = s * (1.0f + a0 * (1.0f - s));
    s = sigmoid_fast(b0); float h0_01 = b0 * s, d0_01 = s * (1.0f + b0 * (1.0f - s));
    s = sigmoid_fast(c0); float h0_02 = c0 * s, d0_02 = s * (1.0f + c0 * (1.0f - s));
    s = sigmoid_fast(a1); float h0_10 = a1 * s, d0_10 = s * (1.0f + a1 * (1.0f - s));
    s = sigmoid_fast(b1); float h0_11 = b1 * s, d0_11 = s * (1.0f + b1 * (1.0f - s));
    s = sigmoid_fast(c1); float h0_12 = c1 * s, d0_12 = s * (1.0f + c1 * (1.0f - s));

    float fb1_0 = FB1[lane], fb1_1 = FB1[lane + 32], fb1_2 = FB1[lane + 64];
    a0 = fb1_0; b0 = fb1_1; c0 = fb1_2;
    a1 = fb1_0; b1 = fb1_1; c1 = fb1_2;
    fit32_b2_3out_pk4<0, 32, 96>(h0_00, h0_10, FW1_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<1, 32, 96>(h0_01, h0_11, FW1_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<2, 32, 96>(h0_02, h0_12, FW1_PK4, lane, a0, b0, c0, a1, b1, c1);
    s = sigmoid_fast(a0); float h1_00 = a0 * s + h0_00, d1_00 = s * (1.0f + a0 * (1.0f - s));
    s = sigmoid_fast(b0); float h1_01 = b0 * s + h0_01, d1_01 = s * (1.0f + b0 * (1.0f - s));
    s = sigmoid_fast(c0); float h1_02 = c0 * s + h0_02, d1_02 = s * (1.0f + c0 * (1.0f - s));
    s = sigmoid_fast(a1); float h1_10 = a1 * s + h0_10, d1_10 = s * (1.0f + a1 * (1.0f - s));
    s = sigmoid_fast(b1); float h1_11 = b1 * s + h0_11, d1_11 = s * (1.0f + b1 * (1.0f - s));
    s = sigmoid_fast(c1); float h1_12 = c1 * s + h0_12, d1_12 = s * (1.0f + c1 * (1.0f - s));

    float fb2_0 = FB2[lane], fb2_1 = FB2[lane + 32], fb2_2 = FB2[lane + 64];
    a0 = fb2_0; b0 = fb2_1; c0 = fb2_2;
    a1 = fb2_0; b1 = fb2_1; c1 = fb2_2;
    fit32_b2_3out_pk4<0, 32, 96>(h1_00, h1_10, FW2_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<1, 32, 96>(h1_01, h1_11, FW2_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<2, 32, 96>(h1_02, h1_12, FW2_PK4, lane, a0, b0, c0, a1, b1, c1);
    float w3_0 = FW3[lane], w3_1 = FW3[lane + 32], w3_2 = FW3[lane + 64];

    float gz2_00, gz2_01, gz2_02, gz2_10, gz2_11, gz2_12;
    {
        float s00 = sigmoid_fast(a0), s01 = sigmoid_fast(b0), s02 = sigmoid_fast(c0);
        if constexpr (COMPUTE_ENERGY) {
            double y = energy_96(a0 * s00 + h1_00, b0 * s01 + h1_01, c0 * s02 + h1_02, w3_0, w3_1, w3_2);
            if (lane == 0 && v0) ATOM_E[ii0] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti0];
        }
        gz2_00 = w3_0 * (s00 * (1.0f + a0 * (1.0f - s00)));
        gz2_01 = w3_1 * (s01 * (1.0f + b0 * (1.0f - s01)));
        gz2_02 = w3_2 * (s02 * (1.0f + c0 * (1.0f - s02)));

        float s10 = sigmoid_fast(a1), s11 = sigmoid_fast(b1), s12 = sigmoid_fast(c1);
        if constexpr (COMPUTE_ENERGY) {
            double y = energy_96(a1 * s10 + h1_10, b1 * s11 + h1_11, c1 * s12 + h1_12, w3_0, w3_1, w3_2);
            if (lane == 0 && v1) ATOM_E[ii1] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti1];
        }
        gz2_10 = w3_0 * (s10 * (1.0f + a1 * (1.0f - s10)));
        gz2_11 = w3_1 * (s11 * (1.0f + b1 * (1.0f - s11)));
        gz2_12 = w3_2 * (s12 * (1.0f + c1 * (1.0f - s12)));
    }

    a0 = w3_0; b0 = w3_1; c0 = w3_2;
    a1 = w3_0; b1 = w3_1; c1 = w3_2;
    fit32_b2_3out_pk4<0, 32, 96>(gz2_00, gz2_10, FW2_T_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<1, 32, 96>(gz2_01, gz2_11, FW2_T_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<2, 32, 96>(gz2_02, gz2_12, FW2_T_PK4, lane, a0, b0, c0, a1, b1, c1);

    float gz1_00 = a0 * d1_00, gz1_01 = b0 * d1_01, gz1_02 = c0 * d1_02;
    float gz1_10 = a1 * d1_10, gz1_11 = b1 * d1_11, gz1_12 = c1 * d1_12;
    fit32_b2_3out_pk4<0, 32, 96>(gz1_00, gz1_10, FW1_T_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<1, 32, 96>(gz1_01, gz1_11, FW1_T_PK4, lane, a0, b0, c0, a1, b1, c1);
    fit32_b2_3out_pk4<2, 32, 96>(gz1_02, gz1_12, FW1_T_PK4, lane, a0, b0, c0, a1, b1, c1);

    float gz0_00 = a0 * d0_00, gz0_01 = b0 * d0_01, gz0_02 = c0 * d0_02;
    float gz0_10 = a1 * d0_10, gz0_11 = b1 * d0_11, gz0_12 = c1 * d0_12;
    float gd00 = 0.0f, gd01 = 0.0f, gd10 = 0.0f, gd11 = 0.0f;
    fit32_b2_2out_pk4<0, 64>(gz0_00, gz0_10, FW0_T64_PK4, lane, gd00, gd01, gd10, gd11);
    fit32_b2_2out_pk4<1, 64>(gz0_01, gz0_11, FW0_T64_PK4, lane, gd00, gd01, gd10, gd11);
    fit32_b2_2out_pk4<2, 64>(gz0_02, gz0_12, FW0_T64_PK4, lane, gd00, gd01, gd10, gd11);

    // Stage C: Sequential warp-local ReadoutBwd for the 2 atoms
    df_w[lane] = gd00; df_w[lane + 32] = gd01; __syncwarp(0xffffffffu);
    k2_readout_bwd_wave32<true>(df_w, s_a1, s_a2, s_wp2, sv0, sv0 + 32, sv0 + 44, sv0 + 76, sv0 + 88, act_w, G_RED + ii0 * 48, lane, v0);
    __syncwarp(0xffffffffu);

    df_w[lane] = gd10; df_w[lane + 32] = gd11; __syncwarp(0xffffffffu);
    k2_readout_bwd_wave32<true>(df_w, s_a1, s_a2, s_wp2, sv1, sv1 + 32, sv1 + 44, sv1 + 76, sv1 + 88, act_w, G_RED + ii1 * 48, lane, v1);
}

// ===========================================================================
// P3a + RC3: Pointer-Induction 4-Atoms/Warp Static-LMS K2 (16 atoms/CTA)
//   - 48 FP32 FMAs per 3 LSU_LD_B128 weight loads, ZERO Stage-B barriers!
// ===========================================================================
template <int P, int K_LIM, int STRIDE>
__device__ __forceinline__ void fit32_b4_3out_pk4(
    float h0, float h1, float h2, float h3,
    const gvec4* __restrict__ W_pk4, int lane,
    float& a0, float& b0, float& c0,
    float& a1, float& b1, float& c1,
    float& a2, float& b2, float& c2,
    float& a3, float& b3, float& c3
) {
    constexpr int T_FULL = K_LIM / 4;
    const gvec4* wp = W_pk4 + (P * 8) * STRIDE + lane;
    #pragma unroll 1
    for (int t = 0; t < T_FULL; ++t) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        fvec4 q2 = wp[64];
        float x00 = __shfl_sync(0xffffffffu, h0, t * 4 + 0);
        float x10 = __shfl_sync(0xffffffffu, h1, t * 4 + 0);
        float x20 = __shfl_sync(0xffffffffu, h2, t * 4 + 0);
        float x30 = __shfl_sync(0xffffffffu, h3, t * 4 + 0);
        a0 = fmaf(x00, q0.x, a0); b0 = fmaf(x00, q1.x, b0); c0 = fmaf(x00, q2.x, c0);
        a1 = fmaf(x10, q0.x, a1); b1 = fmaf(x10, q1.x, b1); c1 = fmaf(x10, q2.x, c1);
        a2 = fmaf(x20, q0.x, a2); b2 = fmaf(x20, q1.x, b2); c2 = fmaf(x20, q2.x, c2);
        a3 = fmaf(x30, q0.x, a3); b3 = fmaf(x30, q1.x, b3); c3 = fmaf(x30, q2.x, c3);

        float x01 = __shfl_sync(0xffffffffu, h0, t * 4 + 1);
        float x11 = __shfl_sync(0xffffffffu, h1, t * 4 + 1);
        float x21 = __shfl_sync(0xffffffffu, h2, t * 4 + 1);
        float x31 = __shfl_sync(0xffffffffu, h3, t * 4 + 1);
        a0 = fmaf(x01, q0.y, a0); b0 = fmaf(x01, q1.y, b0); c0 = fmaf(x01, q2.y, c0);
        a1 = fmaf(x11, q0.y, a1); b1 = fmaf(x11, q1.y, b1); c1 = fmaf(x11, q2.y, c1);
        a2 = fmaf(x21, q0.y, a2); b2 = fmaf(x21, q1.y, b2); c2 = fmaf(x21, q2.y, c2);
        a3 = fmaf(x31, q0.y, a3); b3 = fmaf(x31, q1.y, b3); c3 = fmaf(x31, q2.y, c3);

        float x02 = __shfl_sync(0xffffffffu, h0, t * 4 + 2);
        float x12 = __shfl_sync(0xffffffffu, h1, t * 4 + 2);
        float x22 = __shfl_sync(0xffffffffu, h2, t * 4 + 2);
        float x32 = __shfl_sync(0xffffffffu, h3, t * 4 + 2);
        a0 = fmaf(x02, q0.z, a0); b0 = fmaf(x02, q1.z, b0); c0 = fmaf(x02, q2.z, c0);
        a1 = fmaf(x12, q0.z, a1); b1 = fmaf(x12, q1.z, b1); c1 = fmaf(x12, q2.z, c1);
        a2 = fmaf(x22, q0.z, a2); b2 = fmaf(x22, q1.z, b2); c2 = fmaf(x22, q2.z, c2);
        a3 = fmaf(x32, q0.z, a3); b3 = fmaf(x32, q1.z, b3); c3 = fmaf(x32, q2.z, c3);

        float x03 = __shfl_sync(0xffffffffu, h0, t * 4 + 3);
        float x13 = __shfl_sync(0xffffffffu, h1, t * 4 + 3);
        float x23 = __shfl_sync(0xffffffffu, h2, t * 4 + 3);
        float x33 = __shfl_sync(0xffffffffu, h3, t * 4 + 3);
        a0 = fmaf(x03, q0.w, a0); b0 = fmaf(x03, q1.w, b0); c0 = fmaf(x03, q2.w, c0);
        a1 = fmaf(x13, q0.w, a1); b1 = fmaf(x13, q1.w, b1); c1 = fmaf(x13, q2.w, c1);
        a2 = fmaf(x23, q0.w, a2); b2 = fmaf(x23, q1.w, b2); c2 = fmaf(x23, q2.w, c2);
        a3 = fmaf(x33, q0.w, a3); b3 = fmaf(x33, q1.w, b3); c3 = fmaf(x33, q2.w, c3);
        wp += STRIDE;
    }
    if constexpr ((K_LIM & 3) == 2) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        fvec4 q2 = wp[64];
        float x00 = __shfl_sync(0xffffffffu, h0, T_FULL * 4 + 0);
        float x10 = __shfl_sync(0xffffffffu, h1, T_FULL * 4 + 0);
        float x20 = __shfl_sync(0xffffffffu, h2, T_FULL * 4 + 0);
        float x30 = __shfl_sync(0xffffffffu, h3, T_FULL * 4 + 0);
        a0 = fmaf(x00, q0.x, a0); b0 = fmaf(x00, q1.x, b0); c0 = fmaf(x00, q2.x, c0);
        a1 = fmaf(x10, q0.x, a1); b1 = fmaf(x10, q1.x, b1); c1 = fmaf(x10, q2.x, c1);
        a2 = fmaf(x20, q0.x, a2); b2 = fmaf(x20, q1.x, b2); c2 = fmaf(x20, q2.x, c2);
        a3 = fmaf(x30, q0.x, a3); b3 = fmaf(x30, q1.x, b3); c3 = fmaf(x30, q2.x, c3);

        float x01 = __shfl_sync(0xffffffffu, h0, T_FULL * 4 + 1);
        float x11 = __shfl_sync(0xffffffffu, h1, T_FULL * 4 + 1);
        float x21 = __shfl_sync(0xffffffffu, h2, T_FULL * 4 + 1);
        float x31 = __shfl_sync(0xffffffffu, h3, T_FULL * 4 + 1);
        a0 = fmaf(x01, q0.y, a0); b0 = fmaf(x01, q1.y, b0); c0 = fmaf(x01, q2.y, c0);
        a1 = fmaf(x11, q0.y, a1); b1 = fmaf(x11, q1.y, b1); c1 = fmaf(x11, q2.y, c1);
        a2 = fmaf(x21, q0.y, a2); b2 = fmaf(x21, q1.y, b2); c2 = fmaf(x21, q2.y, c2);
        a3 = fmaf(x31, q0.y, a3); b3 = fmaf(x31, q1.y, b3); c3 = fmaf(x31, q2.y, c3);
    }
}

template <int P, int STRIDE>
__device__ __forceinline__ void fit32_b4_2out_pk4(
    float h0, float h1, float h2, float h3,
    const gvec4* __restrict__ W_pk4, int lane,
    float& a0, float& b0,
    float& a1, float& b1,
    float& a2, float& b2,
    float& a3, float& b3
) {
    const gvec4* wp = W_pk4 + (P * 8) * STRIDE + lane;
    #pragma unroll 1
    for (int t = 0; t < 8; ++t) {
        fvec4 q0 = wp[0];
        fvec4 q1 = wp[32];
        float x00 = __shfl_sync(0xffffffffu, h0, t * 4 + 0);
        float x10 = __shfl_sync(0xffffffffu, h1, t * 4 + 0);
        float x20 = __shfl_sync(0xffffffffu, h2, t * 4 + 0);
        float x30 = __shfl_sync(0xffffffffu, h3, t * 4 + 0);
        a0 = fmaf(x00, q0.x, a0); b0 = fmaf(x00, q1.x, b0);
        a1 = fmaf(x10, q0.x, a1); b1 = fmaf(x10, q1.x, b1);
        a2 = fmaf(x20, q0.x, a2); b2 = fmaf(x20, q1.x, b2);
        a3 = fmaf(x30, q0.x, a3); b3 = fmaf(x30, q1.x, b3);

        float x01 = __shfl_sync(0xffffffffu, h0, t * 4 + 1);
        float x11 = __shfl_sync(0xffffffffu, h1, t * 4 + 1);
        float x21 = __shfl_sync(0xffffffffu, h2, t * 4 + 1);
        float x31 = __shfl_sync(0xffffffffu, h3, t * 4 + 1);
        a0 = fmaf(x01, q0.y, a0); b0 = fmaf(x01, q1.y, b0);
        a1 = fmaf(x11, q0.y, a1); b1 = fmaf(x11, q1.y, b1);
        a2 = fmaf(x21, q0.y, a2); b2 = fmaf(x21, q1.y, b2);
        a3 = fmaf(x31, q0.y, a3); b3 = fmaf(x31, q1.y, b3);

        float x02 = __shfl_sync(0xffffffffu, h0, t * 4 + 2);
        float x12 = __shfl_sync(0xffffffffu, h1, t * 4 + 2);
        float x22 = __shfl_sync(0xffffffffu, h2, t * 4 + 2);
        float x32 = __shfl_sync(0xffffffffu, h3, t * 4 + 2);
        a0 = fmaf(x02, q0.z, a0); b0 = fmaf(x02, q1.z, b0);
        a1 = fmaf(x12, q0.z, a1); b1 = fmaf(x12, q1.z, b1);
        a2 = fmaf(x22, q0.z, a2); b2 = fmaf(x22, q1.z, b2);
        a3 = fmaf(x32, q0.z, a3); b3 = fmaf(x32, q1.z, b3);

        float x03 = __shfl_sync(0xffffffffu, h0, t * 4 + 3);
        float x13 = __shfl_sync(0xffffffffu, h1, t * 4 + 3);
        float x23 = __shfl_sync(0xffffffffu, h2, t * 4 + 3);
        float x33 = __shfl_sync(0xffffffffu, h3, t * 4 + 3);
        a0 = fmaf(x03, q0.w, a0); b0 = fmaf(x03, q1.w, b0);
        a1 = fmaf(x13, q0.w, a1); b1 = fmaf(x13, q1.w, b1);
        a2 = fmaf(x23, q0.w, a2); b2 = fmaf(x23, q1.w, b2);
        a3 = fmaf(x33, q0.w, a3); b3 = fmaf(x33, q1.w, b3);
        wp += STRIDE;
    }
}

// ===========================================================================
// P3b/c: XOR Bank-Conflict-Free LMS-Resident 4-Atom/Warp Matvec Helpers
//   - Single `sw[256*96]` serves BOTH forward and transposed backward!
//   - Store: `sw[row * 96 + (col ^ (row & 31))]` (`row_base` in {0, 64, 160})
//   - Fwd:   `sw[(base + k) * 96 + ((chunk*32 + lane) ^ (k & 31))]`
//   - Bwd:   `sw[(base + chunk*32 + lane) * 96 + (k ^ lane)]`
// ===========================================================================
template <int ROW_BASE, int P, int K_LIM>
__device__ __forceinline__ void fit32_b4_3out_lms_fwd(
    float h0, float h1, float h2, float h3,
    const float* sw, int lane,
    float& a0, float& b0, float& c0,
    float& a1, float& b1, float& c1,
    float& a2, float& b2, float& c2,
    float& a3, float& b3, float& c3
) {
    #pragma unroll 2
    for (int s = 0; s < K_LIM; ++s) {
        int r = ROW_BASE + P * 32 + s;
        int col0 = lane ^ s;
        const float* wr = sw + r * 96;
        float w0 = wr[col0];
        float w1 = wr[32 + col0];
        float w2 = wr[64 + col0];
        float x0 = __shfl_sync(0xffffffffu, h0, s);
        float x1 = __shfl_sync(0xffffffffu, h1, s);
        float x2 = __shfl_sync(0xffffffffu, h2, s);
        float x3 = __shfl_sync(0xffffffffu, h3, s);
        a0 = fmaf(x0, w0, a0); b0 = fmaf(x0, w1, b0); c0 = fmaf(x0, w2, c0);
        a1 = fmaf(x1, w0, a1); b1 = fmaf(x1, w1, b1); c1 = fmaf(x1, w2, c1);
        a2 = fmaf(x2, w0, a2); b2 = fmaf(x2, w1, b2); c2 = fmaf(x2, w2, c2);
        a3 = fmaf(x3, w0, a3); b3 = fmaf(x3, w1, b3); c3 = fmaf(x3, w2, c3);
    }
}

template <int ROW_BASE, int P>
__device__ __forceinline__ void fit32_b4_3out_lms_bwd(
    float h0, float h1, float h2, float h3,
    const float* sw, int lane,
    float& a0, float& b0, float& c0,
    float& a1, float& b1, float& c1,
    float& a2, float& b2, float& c2,
    float& a3, float& b3, float& c3
) {
    const float* wr0 = sw + (ROW_BASE + lane) * 96;
    const float* wr1 = sw + (ROW_BASE + 32 + lane) * 96;
    const float* wr2 = sw + (ROW_BASE + 64 + lane) * 96;
    #pragma unroll 2
    for (int s = 0; s < 32; ++s) {
        int col = P * 32 + (s ^ lane);
        float w0 = wr0[col];
        float w1 = wr1[col];
        float w2 = wr2[col];
        float x0 = __shfl_sync(0xffffffffu, h0, s);
        float x1 = __shfl_sync(0xffffffffu, h1, s);
        float x2 = __shfl_sync(0xffffffffu, h2, s);
        float x3 = __shfl_sync(0xffffffffu, h3, s);
        a0 = fmaf(x0, w0, a0); b0 = fmaf(x0, w1, b0); c0 = fmaf(x0, w2, c0);
        a1 = fmaf(x1, w0, a1); b1 = fmaf(x1, w1, b1); c1 = fmaf(x1, w2, c1);
        a2 = fmaf(x2, w0, a2); b2 = fmaf(x2, w1, b2); c2 = fmaf(x2, w2, c2);
        a3 = fmaf(x3, w0, a3); b3 = fmaf(x3, w1, b3); c3 = fmaf(x3, w2, c3);
    }
}

template <int ROW_BASE, int P>
__device__ __forceinline__ void fit32_b4_2out_lms_bwd(
    float h0, float h1, float h2, float h3,
    const float* sw, int lane,
    float& a0, float& b0,
    float& a1, float& b1,
    float& a2, float& b2,
    float& a3, float& b3
) {
    const float* wr0 = sw + (ROW_BASE + lane) * 96;
    const float* wr1 = sw + (ROW_BASE + 32 + lane) * 96;
    #pragma unroll 2
    for (int s = 0; s < 32; ++s) {
        int col = P * 32 + (s ^ lane);
        float w0 = wr0[col];
        float w1 = wr1[col];
        float x0 = __shfl_sync(0xffffffffu, h0, s);
        float x1 = __shfl_sync(0xffffffffu, h1, s);
        float x2 = __shfl_sync(0xffffffffu, h2, s);
        float x3 = __shfl_sync(0xffffffffu, h3, s);
        a0 = fmaf(x0, w0, a0); b0 = fmaf(x0, w1, b0);
        a1 = fmaf(x1, w0, a1); b1 = fmaf(x1, w1, b1);
        a2 = fmaf(x2, w0, a2); b2 = fmaf(x2, w1, b2);
        a3 = fmaf(x3, w0, a3); b3 = fmaf(x3, w1, b3);
    }
}

// ===========================================================================
// Unified 4-Atoms/Warp Multi-Atom K2 Implementation (Wave 6 4/8-CTA/MP SHFL_SYNC B4W4/B4W2 & LMS)
//   - `USE_LMS_WEIGHTS == false, STAGE_DERIV_LMS == true`:
//       Proven S5000 `SHFL_SYNC` PK4 GEMM + hybrid derivative staging (`ds0` in LMS, `DS1_LMS` = 0/2/6
//       for e0/full_e1/e1):
//         * B4W4 e0 / full_e0: 13,232 B LMS, 124-128 TREG -> 4 CTAs/MP (0 ds1 LMS!)
//         * B4W4 full_e1 / e1: 14,256 / 16,304 B LMS, 126-128 TREG -> 4 CTAs/MP!
//         * B4W2 e0 / full_e0:  6,704 B LMS, 124-128 TREG -> 8 CTAs/MP (0 ds1 LMS!)
//         * B4W2 full_e1 / e1:  7,216 /  8,240 B LMS, 126-128 TREG -> 8 / 7 CTAs/MP!
//   - `USE_LMS_WEIGHTS == true, STAGE_DERIV_LMS == false`:
//       LMS32 / LMS64 dynamic LMS, reads XOR-swizzled `sw`
// ===========================================================================
template <int WARPS_PER_BLK, bool COMPUTE_ENERGY, bool USE_LMS_WEIGHTS, bool STAGE_DERIV_LMS, bool FULL_TILE>
__device__ __forceinline__ void k2_batched4_impl(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    int N,
    int T_ACT,
    float* sw,              // [256*96] iff USE_LMS_WEIGHTS else nullptr
    float* s_a1,            // [16]
    float* s_a2,            // [16]
    float* s_wp2,           // [8]
    float* s_saved,         // [4 * WARPS_PER_BLK * 108]: m[0..31], vt[32..63], u[64..87], m0[88..95], inv/pq[96..107]
    float* s_wbuf           // [WARPS_PER_BLK * (STAGE_DERIV_LMS ? (384 + DS1_LMS*32) : 152)]
) {
    constexpr int BLK_T = WARPS_PER_BLK * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const gfloat* __restrict__ RED         = desc_ptr<const gfloat*>(DESC, DESC_RED);
    const gfloat* __restrict__ A1          = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2          = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2         = desc_ptr<const gfloat*>(DESC, DESC_WP2);

    if (tid < 16) s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    if (tid < 8) s_wp2[tid] = WP2[tid];

    if constexpr (USE_LMS_WEIGHTS) {
        const gfloat* __restrict__ FW0_S62 = desc_ptr<const gfloat*>(DESC, DESC_FW0_S62);
        const gfloat* __restrict__ FW1     = desc_ptr<const gfloat*>(DESC, DESC_FW1);
        const gfloat* __restrict__ FW2     = desc_ptr<const gfloat*>(DESC, DESC_FW2);
        for (int idx = tid; idx < 256 * 96; idx += BLK_T) {
            int r = idx / 96;
            int c = idx - r * 96;
            float val = 0.0f;
            if (r < 62) {
                val = FW0_S62[r * 96 + c];
            } else if (r >= 64 && r < 160) {
                val = FW1[(r - 64) * 96 + c];
            } else if (r >= 160) {
                val = FW2[(r - 160) * 96 + c];
            }
            sw[r * 96 + (c ^ (r & 31))] = val;
        }
    }
    __syncthreads();  // ONLY CTA barrier in the entire kernel!

    int base_atom = blockIdx.x * (WARPS_PER_BLK * 4) + wid;
    int i0 = base_atom;
    int i1 = base_atom + WARPS_PER_BLK;
    int i2 = base_atom + WARPS_PER_BLK * 2;
    int i3 = base_atom + WARPS_PER_BLK * 3;
    const bool v0 = FULL_TILE ? true : (i0 < N);
    const bool v1 = FULL_TILE ? true : (i1 < N);
    const bool v2 = FULL_TILE ? true : (i2 < N);
    const bool v3 = FULL_TILE ? true : (i3 < N);
    int64_t ii0 = FULL_TILE ? static_cast<int64_t>(i0) : (v0 ? static_cast<int64_t>(i0) : 0);
    int64_t ii1 = FULL_TILE ? static_cast<int64_t>(i1) : (v1 ? static_cast<int64_t>(i1) : 0);
    int64_t ii2 = FULL_TILE ? static_cast<int64_t>(i2) : (v2 ? static_cast<int64_t>(i2) : 0);
    int64_t ii3 = FULL_TILE ? static_cast<int64_t>(i3) : (v3 ? static_cast<int64_t>(i3) : 0);

    constexpr int DS1_LMS = (!STAGE_DERIV_LMS) ? 0
                          : (USE_LMS_WEIGHTS ? 12
                          : (!COMPUTE_ENERGY ? 0 : (FULL_TILE ? 2 : 6)));
    constexpr int WBUF_SZ = STAGE_DERIV_LMS ? (384 + DS1_LMS * 32) : 152;
    float* df_w = s_wbuf + wid * WBUF_SZ;
    float* act_w = df_w + 64;
    float* sv0 = s_saved + (wid * 4 + 0) * 108;
    float* sv1 = s_saved + (wid * 4 + 1) * 108;
    float* sv2 = s_saved + (wid * 4 + 2) * 108;
    float* sv3 = s_saved + (wid * 4 + 3) * 108;
    volatile float* ds0 = STAGE_DERIV_LMS ? reinterpret_cast<volatile float*>(df_w + lane) : nullptr;
    volatile float* ds1 = (DS1_LMS > 0) ? reinterpret_cast<volatile float*>(df_w + 384 + lane) : nullptr;

    // Stage A: Sequential warp-local ReadoutFwd for the 4 atoms -> registers (feat_lo/hi[0..3])
    float flo0, fhi0, flo1, fhi1, flo2, fhi2, flo3, fhi3;
    k2_readout_fwd_wave32<true>(RED + ii0 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_w, sv0, sv0 + 88, sv0 + 32, sv0 + 96, sv0 + 64);
    __syncwarp(0xffffffffu);
    flo0 = df_w[lane]; fhi0 = df_w[lane + 32];
    __syncwarp(0xffffffffu);

    k2_readout_fwd_wave32<true>(RED + ii1 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_w, sv1, sv1 + 88, sv1 + 32, sv1 + 96, sv1 + 64);
    __syncwarp(0xffffffffu);
    flo1 = df_w[lane]; fhi1 = df_w[lane + 32];
    __syncwarp(0xffffffffu);

    k2_readout_fwd_wave32<true>(RED + ii2 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_w, sv2, sv2 + 88, sv2 + 32, sv2 + 96, sv2 + 64);
    __syncwarp(0xffffffffu);
    flo2 = df_w[lane]; fhi2 = df_w[lane + 32];
    __syncwarp(0xffffffffu);

    k2_readout_fwd_wave32<true>(RED + ii3 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_w, sv3, sv3 + 88, sv3 + 32, sv3 + 96, sv3 + 64);
    __syncwarp(0xffffffffu);
    flo3 = df_w[lane]; fhi3 = df_w[lane + 32];
    if constexpr (STAGE_DERIV_LMS) __syncwarp(0xffffffffu);  // df_w dead -> safe to reuse as ds0/ds1!

    int ti0 = ATYPE[ii0]; ti0 = (static_cast<uint32_t>(ti0) < static_cast<uint32_t>(T_ACT)) ? ti0 : 0;
    int ti1 = ATYPE[ii1]; ti1 = (static_cast<uint32_t>(ti1) < static_cast<uint32_t>(T_ACT)) ? ti1 : 0;
    int ti2 = ATYPE[ii2]; ti2 = (static_cast<uint32_t>(ti2) < static_cast<uint32_t>(T_ACT)) ? ti2 : 0;
    int ti3 = ATYPE[ii3]; ti3 = (static_cast<uint32_t>(ti3) < static_cast<uint32_t>(T_ACT)) ? ti3 : 0;

    // Stage B: Batched 4-Atoms/Warp FittingNet (zero CTA barriers! Late-unpack DESC ptrs to keep treg<=128!)
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    int64_t b0_0 = static_cast<int64_t>(ti0) * 96;
    int64_t b0_1 = static_cast<int64_t>(ti1) * 96;
    int64_t b0_2 = static_cast<int64_t>(ti2) * 96;
    int64_t b0_3 = static_cast<int64_t>(ti3) * 96;
    float a0 = B0_TYPE[b0_0 + lane], b0 = B0_TYPE[b0_0 + lane + 32], c0 = B0_TYPE[b0_0 + lane + 64];
    float a1 = B0_TYPE[b0_1 + lane], b1 = B0_TYPE[b0_1 + lane + 32], c1 = B0_TYPE[b0_1 + lane + 64];
    float a2 = B0_TYPE[b0_2 + lane], b2 = B0_TYPE[b0_2 + lane + 32], c2 = B0_TYPE[b0_2 + lane + 64];
    float a3 = B0_TYPE[b0_3 + lane], b3 = B0_TYPE[b0_3 + lane + 32], c3 = B0_TYPE[b0_3 + lane + 64];
    if constexpr (USE_LMS_WEIGHTS) {
        fit32_b4_3out_lms_fwd<0, 0, 32>(flo0, flo1, flo2, flo3, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_fwd<0, 1, 30>(fhi0, fhi1, fhi2, fhi3, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    } else {
        const gvec4* __restrict__ FW0_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4);
        fit32_b4_3out_pk4<0, 32, 96>(flo0, flo1, flo2, flo3, FW0_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<1, 30, 96>(fhi0, fhi1, fhi2, fhi3, FW0_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    }
    float d0_00 = 0.0f, d0_01 = 0.0f, d0_02 = 0.0f;
    float d0_10 = 0.0f, d0_11 = 0.0f, d0_12 = 0.0f;
    float d0_20 = 0.0f, d0_21 = 0.0f, d0_22 = 0.0f;
    float d0_30 = 0.0f, d0_31 = 0.0f, d0_32 = 0.0f;
    float s, dv;
    s = sigmoid_fast(a0); float h0_00 = a0 * s; dv = s * (1.0f + a0 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[0 * 32]  = dv; else d0_00 = dv;
    s = sigmoid_fast(b0); float h0_01 = b0 * s; dv = s * (1.0f + b0 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[1 * 32]  = dv; else d0_01 = dv;
    s = sigmoid_fast(c0); float h0_02 = c0 * s; dv = s * (1.0f + c0 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[2 * 32]  = dv; else d0_02 = dv;
    s = sigmoid_fast(a1); float h0_10 = a1 * s; dv = s * (1.0f + a1 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[3 * 32]  = dv; else d0_10 = dv;
    s = sigmoid_fast(b1); float h0_11 = b1 * s; dv = s * (1.0f + b1 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[4 * 32]  = dv; else d0_11 = dv;
    s = sigmoid_fast(c1); float h0_12 = c1 * s; dv = s * (1.0f + c1 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[5 * 32]  = dv; else d0_12 = dv;
    s = sigmoid_fast(a2); float h0_20 = a2 * s; dv = s * (1.0f + a2 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[6 * 32]  = dv; else d0_20 = dv;
    s = sigmoid_fast(b2); float h0_21 = b2 * s; dv = s * (1.0f + b2 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[7 * 32]  = dv; else d0_21 = dv;
    s = sigmoid_fast(c2); float h0_22 = c2 * s; dv = s * (1.0f + c2 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[8 * 32]  = dv; else d0_22 = dv;
    s = sigmoid_fast(a3); float h0_30 = a3 * s; dv = s * (1.0f + a3 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[9 * 32]  = dv; else d0_30 = dv;
    s = sigmoid_fast(b3); float h0_31 = b3 * s; dv = s * (1.0f + b3 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[10 * 32] = dv; else d0_31 = dv;
    s = sigmoid_fast(c3); float h0_32 = c3 * s; dv = s * (1.0f + c3 * (1.0f - s)); if constexpr (STAGE_DERIV_LMS) ds0[11 * 32] = dv; else d0_32 = dv;

    // Layer 1: 96 -> 96 + SiLU + ResNet
    asm volatile("" ::: "memory");
    const gfloat* __restrict__ FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
    float fb1_0 = FB1[lane], fb1_1 = FB1[lane + 32], fb1_2 = FB1[lane + 64];
    a0 = fb1_0; b0 = fb1_1; c0 = fb1_2;
    a1 = fb1_0; b1 = fb1_1; c1 = fb1_2;
    a2 = fb1_0; b2 = fb1_1; c2 = fb1_2;
    a3 = fb1_0; b3 = fb1_1; c3 = fb1_2;
    if constexpr (USE_LMS_WEIGHTS) {
        fit32_b4_3out_lms_fwd<64, 0, 32>(h0_00, h0_10, h0_20, h0_30, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_fwd<64, 1, 32>(h0_01, h0_11, h0_21, h0_31, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_fwd<64, 2, 32>(h0_02, h0_12, h0_22, h0_32, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    } else {
        const gvec4* __restrict__ FW1_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4);
        fit32_b4_3out_pk4<0, 32, 96>(h0_00, h0_10, h0_20, h0_30, FW1_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<1, 32, 96>(h0_01, h0_11, h0_21, h0_31, FW1_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<2, 32, 96>(h0_02, h0_12, h0_22, h0_32, FW1_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    }
    float d1_00 = 0.0f, d1_01 = 0.0f, d1_02 = 0.0f;
    float d1_10 = 0.0f, d1_11 = 0.0f, d1_12 = 0.0f;
    float d1_20 = 0.0f, d1_21 = 0.0f, d1_22 = 0.0f;
    float d1_30 = 0.0f, d1_31 = 0.0f, d1_32 = 0.0f;
    s = sigmoid_fast(a0); float h1_00 = a0 * s + h0_00; dv = s * (1.0f + a0 * (1.0f - s)); if constexpr (DS1_LMS > 0)  ds1[0 * 32]  = dv; else d1_00 = dv;
    s = sigmoid_fast(b0); float h1_01 = b0 * s + h0_01; dv = s * (1.0f + b0 * (1.0f - s)); if constexpr (DS1_LMS > 1)  ds1[1 * 32]  = dv; else d1_01 = dv;
    s = sigmoid_fast(c0); float h1_02 = c0 * s + h0_02; dv = s * (1.0f + c0 * (1.0f - s)); if constexpr (DS1_LMS > 2)  ds1[2 * 32]  = dv; else d1_02 = dv;
    s = sigmoid_fast(a1); float h1_10 = a1 * s + h0_10; dv = s * (1.0f + a1 * (1.0f - s)); if constexpr (DS1_LMS > 3)  ds1[3 * 32]  = dv; else d1_10 = dv;
    s = sigmoid_fast(b1); float h1_11 = b1 * s + h0_11; dv = s * (1.0f + b1 * (1.0f - s)); if constexpr (DS1_LMS > 4)  ds1[4 * 32]  = dv; else d1_11 = dv;
    s = sigmoid_fast(c1); float h1_12 = c1 * s + h0_12; dv = s * (1.0f + c1 * (1.0f - s)); if constexpr (DS1_LMS > 5)  ds1[5 * 32]  = dv; else d1_12 = dv;
    s = sigmoid_fast(a2); float h1_20 = a2 * s + h0_20; dv = s * (1.0f + a2 * (1.0f - s)); if constexpr (DS1_LMS > 6)  ds1[6 * 32]  = dv; else d1_20 = dv;
    s = sigmoid_fast(b2); float h1_21 = b2 * s + h0_21; dv = s * (1.0f + b2 * (1.0f - s)); if constexpr (DS1_LMS > 7)  ds1[7 * 32]  = dv; else d1_21 = dv;
    s = sigmoid_fast(c2); float h1_22 = c2 * s + h0_22; dv = s * (1.0f + c2 * (1.0f - s)); if constexpr (DS1_LMS > 8)  ds1[8 * 32]  = dv; else d1_22 = dv;
    s = sigmoid_fast(a3); float h1_30 = a3 * s + h0_30; dv = s * (1.0f + a3 * (1.0f - s)); if constexpr (DS1_LMS > 9)  ds1[9 * 32]  = dv; else d1_30 = dv;
    s = sigmoid_fast(b3); float h1_31 = b3 * s + h0_31; dv = s * (1.0f + b3 * (1.0f - s)); if constexpr (DS1_LMS > 10) ds1[10 * 32] = dv; else d1_31 = dv;
    s = sigmoid_fast(c3); float h1_32 = c3 * s + h0_32; dv = s * (1.0f + c3 * (1.0f - s)); if constexpr (DS1_LMS > 11) ds1[11 * 32] = dv; else d1_32 = dv;

    // Layer 2: 96 -> 96 + SiLU + ResNet
    asm volatile("" ::: "memory");
    const gfloat* __restrict__ FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
    float fb2_0 = FB2[lane], fb2_1 = FB2[lane + 32], fb2_2 = FB2[lane + 64];
    a0 = fb2_0; b0 = fb2_1; c0 = fb2_2;
    a1 = fb2_0; b1 = fb2_1; c1 = fb2_2;
    a2 = fb2_0; b2 = fb2_1; c2 = fb2_2;
    a3 = fb2_0; b3 = fb2_1; c3 = fb2_2;
    if constexpr (USE_LMS_WEIGHTS) {
        fit32_b4_3out_lms_fwd<160, 0, 32>(h1_00, h1_10, h1_20, h1_30, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_fwd<160, 1, 32>(h1_01, h1_11, h1_21, h1_31, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_fwd<160, 2, 32>(h1_02, h1_12, h1_22, h1_32, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    } else {
        const gvec4* __restrict__ FW2_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4);
        fit32_b4_3out_pk4<0, 32, 96>(h1_00, h1_10, h1_20, h1_30, FW2_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<1, 32, 96>(h1_01, h1_11, h1_21, h1_31, FW2_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<2, 32, 96>(h1_02, h1_12, h1_22, h1_32, FW2_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    }
    const gfloat* __restrict__ FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
    float w3_0 = FW3[lane], w3_1 = FW3[lane + 32], w3_2 = FW3[lane + 64];
    const gdouble* __restrict__ OUT_BIAS = COMPUTE_ENERGY ? desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS) : nullptr;
    gdouble* __restrict__ ATOM_E         = COMPUTE_ENERGY ? desc_ptr<gdouble*>(DESC, DESC_ATOM_E) : nullptr;

    float gz2_00, gz2_01, gz2_02, gz2_10, gz2_11, gz2_12, gz2_20, gz2_21, gz2_22, gz2_30, gz2_31, gz2_32;
    {
        float s00 = sigmoid_fast(a0), s01 = sigmoid_fast(b0), s02 = sigmoid_fast(c0);
        if constexpr (COMPUTE_ENERGY) {
            double y = energy_96(a0 * s00 + h1_00, b0 * s01 + h1_01, c0 * s02 + h1_02, w3_0, w3_1, w3_2);
            if (lane == 0 && v0) ATOM_E[ii0] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti0];
        }
        gz2_00 = w3_0 * (s00 * (1.0f + a0 * (1.0f - s00)));
        gz2_01 = w3_1 * (s01 * (1.0f + b0 * (1.0f - s01)));
        gz2_02 = w3_2 * (s02 * (1.0f + c0 * (1.0f - s02)));

        float s10 = sigmoid_fast(a1), s11 = sigmoid_fast(b1), s12 = sigmoid_fast(c1);
        if constexpr (COMPUTE_ENERGY) {
            double y = energy_96(a1 * s10 + h1_10, b1 * s11 + h1_11, c1 * s12 + h1_12, w3_0, w3_1, w3_2);
            if (lane == 0 && v1) ATOM_E[ii1] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti1];
        }
        gz2_10 = w3_0 * (s10 * (1.0f + a1 * (1.0f - s10)));
        gz2_11 = w3_1 * (s11 * (1.0f + b1 * (1.0f - s11)));
        gz2_12 = w3_2 * (s12 * (1.0f + c1 * (1.0f - s12)));

        float s20 = sigmoid_fast(a2), s21 = sigmoid_fast(b2), s22 = sigmoid_fast(c2);
        if constexpr (COMPUTE_ENERGY) {
            double y = energy_96(a2 * s20 + h1_20, b2 * s21 + h1_21, c2 * s22 + h1_22, w3_0, w3_1, w3_2);
            if (lane == 0 && v2) ATOM_E[ii2] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti2];
        }
        gz2_20 = w3_0 * (s20 * (1.0f + a2 * (1.0f - s20)));
        gz2_21 = w3_1 * (s21 * (1.0f + b2 * (1.0f - s21)));
        gz2_22 = w3_2 * (s22 * (1.0f + c2 * (1.0f - s22)));

        float s30 = sigmoid_fast(a3), s31 = sigmoid_fast(b3), s32 = sigmoid_fast(c3);
        if constexpr (COMPUTE_ENERGY) {
            double y = energy_96(a3 * s30 + h1_30, b3 * s31 + h1_31, c3 * s32 + h1_32, w3_0, w3_1, w3_2);
            if (lane == 0 && v3) ATOM_E[ii3] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti3];
        }
        gz2_30 = w3_0 * (s30 * (1.0f + a3 * (1.0f - s30)));
        gz2_31 = w3_1 * (s31 * (1.0f + b3 * (1.0f - s31)));
        gz2_32 = w3_2 * (s32 * (1.0f + c3 * (1.0f - s32)));
    }

    // Backward Layer 2: gh1 = w3 + gz2 @ FW2^T
    asm volatile("" ::: "memory");
    a0 = w3_0; b0 = w3_1; c0 = w3_2;
    a1 = w3_0; b1 = w3_1; c1 = w3_2;
    a2 = w3_0; b2 = w3_1; c2 = w3_2;
    a3 = w3_0; b3 = w3_1; c3 = w3_2;
    if constexpr (USE_LMS_WEIGHTS) {
        fit32_b4_3out_lms_bwd<160, 0>(gz2_00, gz2_10, gz2_20, gz2_30, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_bwd<160, 1>(gz2_01, gz2_11, gz2_21, gz2_31, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_bwd<160, 2>(gz2_02, gz2_12, gz2_22, gz2_32, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    } else {
        const gvec4* __restrict__ FW2_T_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4);
        fit32_b4_3out_pk4<0, 32, 96>(gz2_00, gz2_10, gz2_20, gz2_30, FW2_T_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<1, 32, 96>(gz2_01, gz2_11, gz2_21, gz2_31, FW2_T_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<2, 32, 96>(gz2_02, gz2_12, gz2_22, gz2_32, FW2_T_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    }

    // Backward Layer 1: gh0 = gh1 + (gh1 * d1) @ FW1^T
    asm volatile("" ::: "memory");
    float gz1_00 = a0 * ((DS1_LMS > 0)  ? ds1[0 * 32]  : d1_00);
    float gz1_01 = b0 * ((DS1_LMS > 1)  ? ds1[1 * 32]  : d1_01);
    float gz1_02 = c0 * ((DS1_LMS > 2)  ? ds1[2 * 32]  : d1_02);
    float gz1_10 = a1 * ((DS1_LMS > 3)  ? ds1[3 * 32]  : d1_10);
    float gz1_11 = b1 * ((DS1_LMS > 4)  ? ds1[4 * 32]  : d1_11);
    float gz1_12 = c1 * ((DS1_LMS > 5)  ? ds1[5 * 32]  : d1_12);
    float gz1_20 = a2 * ((DS1_LMS > 6)  ? ds1[6 * 32]  : d1_20);
    float gz1_21 = b2 * ((DS1_LMS > 7)  ? ds1[7 * 32]  : d1_21);
    float gz1_22 = c2 * ((DS1_LMS > 8)  ? ds1[8 * 32]  : d1_22);
    float gz1_30 = a3 * ((DS1_LMS > 9)  ? ds1[9 * 32]  : d1_30);
    float gz1_31 = b3 * ((DS1_LMS > 10) ? ds1[10 * 32] : d1_31);
    float gz1_32 = c3 * ((DS1_LMS > 11) ? ds1[11 * 32] : d1_32);
    if constexpr (USE_LMS_WEIGHTS) {
        fit32_b4_3out_lms_bwd<64, 0>(gz1_00, gz1_10, gz1_20, gz1_30, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_bwd<64, 1>(gz1_01, gz1_11, gz1_21, gz1_31, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_lms_bwd<64, 2>(gz1_02, gz1_12, gz1_22, gz1_32, sw, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    } else {
        const gvec4* __restrict__ FW1_T_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4);
        fit32_b4_3out_pk4<0, 32, 96>(gz1_00, gz1_10, gz1_20, gz1_30, FW1_T_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<1, 32, 96>(gz1_01, gz1_11, gz1_21, gz1_31, FW1_T_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
        fit32_b4_3out_pk4<2, 32, 96>(gz1_02, gz1_12, gz1_22, gz1_32, FW1_T_PK4, lane, a0,b0,c0, a1,b1,c1, a2,b2,c2, a3,b3,c3);
    }

    // Backward Layer 0: g_desc62 = (gh0 * d0) @ FW0^T
    asm volatile("" ::: "memory");
    float gz0_00, gz0_01, gz0_02, gz0_10, gz0_11, gz0_12;
    float gz0_20, gz0_21, gz0_22, gz0_30, gz0_31, gz0_32;
    if constexpr (STAGE_DERIV_LMS) {
        gz0_00 = a0 * ds0[0 * 32];  gz0_01 = b0 * ds0[1 * 32];  gz0_02 = c0 * ds0[2 * 32];
        gz0_10 = a1 * ds0[3 * 32];  gz0_11 = b1 * ds0[4 * 32];  gz0_12 = c1 * ds0[5 * 32];
        gz0_20 = a2 * ds0[6 * 32];  gz0_21 = b2 * ds0[7 * 32];  gz0_22 = c2 * ds0[8 * 32];
        gz0_30 = a3 * ds0[9 * 32];  gz0_31 = b3 * ds0[10 * 32]; gz0_32 = c3 * ds0[11 * 32];
        __syncwarp(0xffffffffu);  // ds0/ds1 dead -> safe to reuse per-warp scratch as df_w/act_w!
    } else {
        gz0_00 = a0 * d0_00; gz0_01 = b0 * d0_01; gz0_02 = c0 * d0_02;
        gz0_10 = a1 * d0_10; gz0_11 = b1 * d0_11; gz0_12 = c1 * d0_12;
        gz0_20 = a2 * d0_20; gz0_21 = b2 * d0_21; gz0_22 = c2 * d0_22;
        gz0_30 = a3 * d0_30; gz0_31 = b3 * d0_31; gz0_32 = c3 * d0_32;
    }
    float gd00 = 0.0f, gd01 = 0.0f, gd10 = 0.0f, gd11 = 0.0f;
    float gd20 = 0.0f, gd21 = 0.0f, gd30 = 0.0f, gd31 = 0.0f;
    if constexpr (USE_LMS_WEIGHTS) {
        fit32_b4_2out_lms_bwd<0, 0>(gz0_00, gz0_10, gz0_20, gz0_30, sw, lane, gd00,gd01, gd10,gd11, gd20,gd21, gd30,gd31);
        fit32_b4_2out_lms_bwd<0, 1>(gz0_01, gz0_11, gz0_21, gz0_31, sw, lane, gd00,gd01, gd10,gd11, gd20,gd21, gd30,gd31);
        fit32_b4_2out_lms_bwd<0, 2>(gz0_02, gz0_12, gz0_22, gz0_32, sw, lane, gd00,gd01, gd10,gd11, gd20,gd21, gd30,gd31);
    } else {
        const gvec4* __restrict__ FW0_T64_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4);
        fit32_b4_2out_pk4<0, 64>(gz0_00, gz0_10, gz0_20, gz0_30, FW0_T64_PK4, lane, gd00,gd01, gd10,gd11, gd20,gd21, gd30,gd31);
        fit32_b4_2out_pk4<1, 64>(gz0_01, gz0_11, gz0_21, gz0_31, FW0_T64_PK4, lane, gd00,gd01, gd10,gd11, gd20,gd21, gd30,gd31);
        fit32_b4_2out_pk4<2, 64>(gz0_02, gz0_12, gz0_22, gz0_32, FW0_T64_PK4, lane, gd00,gd01, gd10,gd11, gd20,gd21, gd30,gd31);
    }

    // Stage C: Sequential warp-local ReadoutBwd for the 4 atoms
    // Recompute atom indices here so ii0..ii3 aren't held live across all 6 FittingNet GEMMs in e0!
    {
        gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
        int c_base = blockIdx.x * (WARPS_PER_BLK * 4) + wid;
        int ci0 = c_base;
        int ci1 = c_base + WARPS_PER_BLK;
        int ci2 = c_base + WARPS_PER_BLK * 2;
        int ci3 = c_base + WARPS_PER_BLK * 3;
        bool cv0 = FULL_TILE ? true : (ci0 < N);
        bool cv1 = FULL_TILE ? true : (ci1 < N);
        bool cv2 = FULL_TILE ? true : (ci2 < N);
        bool cv3 = FULL_TILE ? true : (ci3 < N);
        int64_t g0 = FULL_TILE ? static_cast<int64_t>(ci0) : (cv0 ? static_cast<int64_t>(ci0) : 0);
        int64_t g1 = FULL_TILE ? static_cast<int64_t>(ci1) : (cv1 ? static_cast<int64_t>(ci1) : 0);
        int64_t g2 = FULL_TILE ? static_cast<int64_t>(ci2) : (cv2 ? static_cast<int64_t>(ci2) : 0);
        int64_t g3 = FULL_TILE ? static_cast<int64_t>(ci3) : (cv3 ? static_cast<int64_t>(ci3) : 0);

        df_w[lane] = gd00; df_w[lane + 32] = gd01; __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(df_w, s_a1, s_a2, s_wp2, sv0, sv0 + 88, sv0 + 32, sv0 + 96, sv0 + 64, act_w, G_RED + g0 * 48, lane, cv0);
        __syncwarp(0xffffffffu);

        df_w[lane] = gd10; df_w[lane + 32] = gd11; __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(df_w, s_a1, s_a2, s_wp2, sv1, sv1 + 88, sv1 + 32, sv1 + 96, sv1 + 64, act_w, G_RED + g1 * 48, lane, cv1);
        __syncwarp(0xffffffffu);

        df_w[lane] = gd20; df_w[lane + 32] = gd21; __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(df_w, s_a1, s_a2, s_wp2, sv2, sv2 + 88, sv2 + 32, sv2 + 96, sv2 + 64, act_w, G_RED + g2 * 48, lane, cv2);
        __syncwarp(0xffffffffu);

        df_w[lane] = gd30; df_w[lane + 32] = gd31; __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(df_w, s_a1, s_a2, s_wp2, sv3, sv3 + 88, sv3 + 32, sv3 + 96, sv3 + 64, act_w, G_RED + g3 * 48, lane, cv3);
    }
}

}  // namespace

// ===========================================================================
// Kernel 2 Entrypoints: P0 (w1/w2/w4/w8), P1 (sn3 + fused k12), P3 (b4w4 + lms32/64)
// Parameter size: K2 = 36 B, K12 = 84 B (all << 256 B)
// ===========================================================================
#define DPA4C_DEFINE_K2_ENTRY(NAME, W, E_BOOL, BLK_T)                             \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                         \
    const int32_t* __restrict__ ATYPE,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT                                                                     \
) {                                                                               \
    __shared__ __align__(16) float s_a1[16];                                                    \
    __shared__ __align__(16) float s_a2[16];                                                    \
    __shared__ __align__(16) float s_wp2[8];                                                    \
    __shared__ __align__(16) float s_feat[W][64];                                               \
    __shared__ __align__(16) float s_act[W][88];                                                \
    __shared__ __align__(16) float s_m[W][32];                                                  \
    __shared__ __align__(16) float s_m0[W][8];                                                  \
    __shared__ __align__(16) float s_vt[W][32];                                                 \
    __shared__ __align__(16) float s_pq[W][12];                                                 \
    __shared__ __align__(16) float s_u[W][24];                                                  \
    k2_node_fused_impl<W, E_BOOL>(                                                \
        desc_ptr<const gfloat*>(DESC, DESC_RED),                                  \
        ATYPE,                                                                    \
        desc_ptr<const gfloat*>(DESC, DESC_A1),                                   \
        desc_ptr<const gfloat*>(DESC, DESC_A2),                                   \
        desc_ptr<const gfloat*>(DESC, DESC_WP2),                                  \
        desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4),                               \
        desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4),                           \
        desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE),                              \
        desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4),                               \
        desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4),                             \
        desc_ptr<const gfloat*>(DESC, DESC_FB1),                                  \
        desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4),                               \
        desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4),                             \
        desc_ptr<const gfloat*>(DESC, DESC_FB2),                                  \
        desc_ptr<const gfloat*>(DESC, DESC_FW3),                                  \
        FB3_val, MEAN_DIV0, MEAN_DIVP,                                            \
        desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS),                            \
        desc_ptr<gfloat*>(DESC, DESC_G_RED),                                      \
        desc_ptr<gdouble*>(DESC, DESC_ATOM_E),                                    \
        N, T_ACT, s_a1, s_a2, s_wp2, s_feat, s_act, s_m, s_m0, s_vt, s_pq, s_u    \
    );                                                                            \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 2
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w1_e0, 1, false, 32)
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w1_e1, 1, true,  32)
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w2_e0, 2, false, 64)
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w2_e1, 2, true,  64)
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w4_e0, 4, false, 128)
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w4_e1, 4, true,  128)
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w8_e0, 8, false, 256)
DPA4C_DEFINE_K2_ENTRY(dpa4c_k2_w8_e1, 8, true,  256)
#undef DPA4C_DEFINE_K2_ENTRY

// P1a: Standalone 3-Wave Split-N K2 (96T, 53/57 regs, 1,992/2,376 B static LMS)
#define DPA4C_DEFINE_K2_SN3_ENTRY(NAME, E_BOOL)                                   \
extern "C" __global__ __launch_bounds__(96) void NAME(                            \
    const int32_t* __restrict__ ATYPE,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT                                                                     \
) {                                                                               \
    int i = blockIdx.x;                                                           \
    if (i >= N) return;                                                           \
    int64_t ii = static_cast<int64_t>(i);                                         \
    int ti_raw = ATYPE[ii];                                                       \
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0; \
    __shared__ __align__(16) float s_a1[16];                                                    \
    __shared__ __align__(16) float s_a2[16];                                                    \
    __shared__ __align__(16) float s_wp2[8];                                                    \
    __shared__ __align__(16) float s_feat[64];                                                  \
    __shared__ __align__(16) float s_act_a[96];                                                 \
    __shared__ __align__(16) float s_act_b[96];                                                 \
    __shared__ __align__(16) float s_m[32];                                                     \
    __shared__ __align__(16) float s_m0[8];                                                     \
    __shared__ __align__(16) float s_vt[32];                                                    \
    __shared__ __align__(16) float s_pq[12];                                                    \
    __shared__ __align__(16) float s_u[24];                                                     \
    __shared__ __align__(16) double s_ew[4];                                       \
    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);     \
    k2_split_n3_core<E_BOOL>(                                                     \
        RED + ii * 48, ti, ii, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP,               \
        s_a1, s_a2, s_wp2, s_feat, s_act_a, s_act_b, s_m, s_m0, s_vt, s_pq, s_u, s_ew \
    );                                                                            \
}

DPA4C_DEFINE_K2_SN3_ENTRY(dpa4c_k2_sn3_e0, false)
DPA4C_DEFINE_K2_SN3_ENTRY(dpa4c_k2_sn3_e1, true)
#undef DPA4C_DEFINE_K2_SN3_ENTRY

// P1b + P4: Fused K1 + Split-N3 K2 (84 B params, optional Cached Radial Jet, 0 extra LMS!)
#define DPA4C_DEFINE_K12_ENTRY(NAME, BLK_T, E_BOOL, JET_BOOL)                     \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                         \
    const double* __restrict__ X,                                                 \
    const int32_t* __restrict__ ATYPE,                                            \
    const int32_t* __restrict__ NBR,                                              \
    const int32_t* __restrict__ CNT,                                              \
    const double* __restrict__ SHIFTS,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    int32_t* __restrict__ ERR_FLAG,                                               \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT,                                                                    \
    int CAP,                                                                      \
    int NS                                                                        \
) {                                                                               \
    if (blockIdx.x >= N) return;                                                  \
    __shared__ __align__(16) float s_red[48];                                                   \
    __shared__ union __align__(16) {                                                            \
        struct {                                                                  \
            float s_freqs[16];                                                    \
            float s_w1g[16 * 24];                                                 \
            float s_w1v[16 * 24];                                                 \
            float s_w2[24 * 8];                                                   \
            float s_sc_ij[32 * 8];                                                \
            float s_sh_ij[32 * 8];                                                \
            int s_warp_tot[BLK_T / 32];                                           \
            __align__(16) int32_t s_act_tj[256];                                                \
            float s_act_dx[256];                                                  \
            float s_act_dy[256];                                                  \
            float s_act_dz[256];                                                  \
            float s_out[(BLK_T / 8) * 48];                                        \
        } k1;                                                                     \
        struct __align__(16) {                                                    \
            float s_a1[16];                                                       \
            float s_a2[16];                                                       \
            float s_wp2[8];                                                       \
            float s_feat[64];                                                     \
            float s_act_a[96];                                                    \
            float s_act_b[96];                                                    \
            float s_m[32];                                                        \
            float s_m0[8];                                                        \
            float s_vt[32];                                                       \
            float s_pq[12];                                                       \
            float s_u[24];                                                        \
            __align__(16) double s_ew[4];                                          \
        } k2;                                                                     \
    } u_smem;                                                                     \
    int ti = 0;                                                                   \
    k1_edge_fwd_core<BLK_T, true, false, JET_BOOL>(                               \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS,            \
        u_smem.k1.s_freqs, u_smem.k1.s_w1g, u_smem.k1.s_w1v, u_smem.k1.s_w2,      \
        u_smem.k1.s_sc_ij, u_smem.k1.s_sh_ij, u_smem.k1.s_warp_tot,               \
        u_smem.k1.s_act_tj, u_smem.k1.s_act_dx, u_smem.k1.s_act_dy,               \
        u_smem.k1.s_act_dz, u_smem.k1.s_out, s_red, ti                            \
    );                                                                            \
    __syncthreads();                                                              \
    k2_split_n3_core<E_BOOL>(                                                     \
        static_cast<const float*>(s_red), ti, static_cast<int64_t>(blockIdx.x),   \
        DESC, FB3_val, MEAN_DIV0, MEAN_DIVP,                                      \
        u_smem.k2.s_a1, u_smem.k2.s_a2, u_smem.k2.s_wp2, u_smem.k2.s_feat,        \
        u_smem.k2.s_act_a, u_smem.k2.s_act_b, u_smem.k2.s_m, u_smem.k2.s_m0,      \
        u_smem.k2.s_vt, u_smem.k2.s_pq, u_smem.k2.s_u, u_smem.k2.s_ew             \
    );                                                                            \
}

DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_b128_e0, 128, false, false)
DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_b128_e1, 128, true,  false)
DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_b256_e0, 256, false, false)
DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_b256_e1, 256, true,  false)
DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_jet_b128_e0, 128, false, true)
DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_jet_b128_e1, 128, true,  true)
DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_jet_b256_e0, 256, false, true)
DPA4C_DEFINE_K12_ENTRY(dpa4c_k12_jet_b256_e1, 256, true,  true)
#endif
#undef DPA4C_DEFINE_K12_ENTRY

// RC3 B2W4: Register-Batched 2-Atoms/Warp Static-LMS K2 (128T = 8 atoms/CTA, 6,124 B LMS, 94/103 regs)
#define DPA4C_DEFINE_K2_B2W4_ENTRY(NAME, E_BOOL)                                  \
extern "C" __global__ __launch_bounds__(128) void NAME(                           \
    const int32_t* __restrict__ ATYPE,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT                                                                     \
) {                                                                               \
    __shared__ __align__(16) float s_a1[16];                                                    \
    __shared__ __align__(16) float s_a2[16];                                                    \
    __shared__ __align__(16) float s_wp2[8];                                                    \
    __shared__ __align__(16) float s_saved[8 * 112];                                            \
    __shared__ __align__(16) float s_wbuf[4 * 152];                                             \
    k2_batched2_impl<4, E_BOOL>(                                                  \
        ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT,                     \
        s_a1, s_a2, s_wp2, s_saved, s_wbuf                                        \
    );                                                                            \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 3
DPA4C_DEFINE_K2_B2W4_ENTRY(dpa4c_k2_b2w4_e0, false)
DPA4C_DEFINE_K2_B2W4_ENTRY(dpa4c_k2_b2w4_e1, true)
#undef DPA4C_DEFINE_K2_B2W4_ENTRY

// Wave 6 SHFL_SYNC B4W4 & B4W2: Proven S5000 SHFL_SYNC PK4 GEMM + Slim Hybrid Deriv Staging
//   - e0 / full_e0 (MD hot-path): 384 floats/warp (DS1_LMS=0!) -> B4W4 = 13,232 B (4 CTAs/MP!), B4W2 = 6,704 B (8 CTAs/MP!), 124-128 TREG, 0 B spill!
//   - full_e1 (EFV aligned):      448 floats/warp (DS1_LMS=2)  -> B4W4 = 14,256 B (4 CTAs/MP!), B4W2 = 7,216 B (8 CTAs/MP!), 126 TREG, 0 B spill!
//   - e1 (EFV unaligned):         576 floats/warp (DS1_LMS=6)  -> B4W4 = 16,304 B (4 CTAs/MP!), B4W2 = 8,240 B (7 CTAs/MP!), 128 TREG, 0 B spill!
#define DPA4C_DEFINE_K2_B4_ENTRY(NAME, W, E_BOOL, FULL_BOOL)                      \
extern "C" __global__ __launch_bounds__((W) * 32) void NAME(                      \
    const int32_t* __restrict__ ATYPE,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT                                                                     \
) {                                                                               \
    constexpr int kDs1 = (E_BOOL) ? ((FULL_BOOL) ? 2 : 6) : 0;                    \
    __shared__ __align__(16) float s_a1[16];                                      \
    __shared__ __align__(16) float s_a2[16];                                      \
    __shared__ __align__(16) float s_wp2[8];                                      \
    __shared__ __align__(16) float s_saved[(W) * 4 * 108];                        \
    __shared__ __align__(16) float s_scratch[(W) * (384 + kDs1 * 32)];            \
    k2_batched4_impl<W, E_BOOL, false, true, FULL_BOOL>(                          \
        ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT,                     \
        nullptr, s_a1, s_a2, s_wp2, s_saved, s_scratch                            \
    );                                                                            \
}

DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w4_e0,      4, false, false)
DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w4_e1,      4, true,  false)
DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w4_full_e0, 4, false, true)
DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w4_full_e1, 4, true,  true)
DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w2_e0,      2, false, false)
DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w2_e1,      2, true,  false)
DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w2_full_e0, 2, false, true)
DPA4C_DEFINE_K2_B4_ENTRY(dpa4c_k2_b4w2_full_e1, 2, true,  true)
#undef DPA4C_DEFINE_K2_B4_ENTRY

// P3b/c: Dynamic-LMS XOR-Swizzled Multi-Atom K2 (32 atoms/CTA 117,152 B; 64 atoms/CTA 135,840 B)
#define DPA4C_DEFINE_K2_LMS_ENTRY(NAME, W, E_BOOL, BLK_T)                         \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                         \
    const int32_t* __restrict__ ATYPE,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT                                                                     \
) {                                                                               \
    extern __shared__ __align__(16) float s_dyn[];                                \
    float* sw      = s_dyn;                                                       \
    float* s_a1    = sw + 256 * 96;                                               \
    float* s_a2    = s_a1 + 16;                                                   \
    float* s_wp2   = s_a2 + 16;                                                   \
    float* s_saved = s_wp2 + 8;                                                   \
    float* s_wbuf  = s_saved + (W * 4) * 108;                                     \
    k2_batched4_impl<W, E_BOOL, true, false, false>(                              \
        ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT,                     \
        sw, s_a1, s_a2, s_wp2, s_saved, s_wbuf                                    \
    );                                                                            \
}

DPA4C_DEFINE_K2_LMS_ENTRY(dpa4c_k2_lms32_e0, 8,  false, 256)
DPA4C_DEFINE_K2_LMS_ENTRY(dpa4c_k2_lms32_e1, 8,  true,  256)
DPA4C_DEFINE_K2_LMS_ENTRY(dpa4c_k2_lms64_e0, 16, false, 512)
DPA4C_DEFINE_K2_LMS_ENTRY(dpa4c_k2_lms64_e1, 16, true,  512)
#endif
#undef DPA4C_DEFINE_K2_LMS_ENTRY

namespace {

// ===========================================================================
// Wave 3 K2_sn6: 6-Wave (192T) Split-K2 FittingNet (62/69 regs, 0 B spill)
//   - Waves 0..2 own low K-half (0..31 / 0..47), Waves 3..5 own high K-half
//     (32..61 / 48..95), combining via `s_other[96]` for half K-depth latency.
// ===========================================================================
template <bool COMPUTE_ENERGY, typename RedPtrT>
__device__ __forceinline__ void k2_sn6_core(
    RedPtrT red_i,
    int ti,
    int64_t ii,
    const uint64_t* __restrict__ DESC,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    float* s_a1,
    float* s_a2,
    float* s_wp2,
    float* s_feat,
    float* s_act_a,
    float* s_act_b,
    float* s_m,
    float* s_m0,
    float* s_vt,
    float* s_pq,
    float* s_u,
    double* s_ew,
    float* s_other
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const gfloat* __restrict__ A1          = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2          = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2         = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    const gvec4*  __restrict__ FW0_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4);
    const gvec4*  __restrict__ FW0_T64_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4);
    const gfloat* __restrict__ B0_TYPE     = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gvec4*  __restrict__ FW1_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4);
    const gvec4*  __restrict__ FW1_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4);
    const gfloat* __restrict__ FB1         = desc_ptr<const gfloat*>(DESC, DESC_FB1);
    const gvec4*  __restrict__ FW2_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4);
    const gvec4*  __restrict__ FW2_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4);
    const gfloat* __restrict__ FB2         = desc_ptr<const gfloat*>(DESC, DESC_FB2);
    const gfloat* __restrict__ FW3         = desc_ptr<const gfloat*>(DESC, DESC_FW3);
    const gdouble* __restrict__ OUT_BIAS   = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
    gfloat* __restrict__ G_RED             = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    gdouble* __restrict__ ATOM_E           = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);

    if (warp == 0) {
        if (lane < 16) s_a1[lane] = A1[lane];
        else           s_a2[lane - 16] = A2[lane - 16];
        if (lane < 8)  s_wp2[lane] = WP2[lane];
        __syncwarp(0xffffffffu);
        k2_readout_fwd_wave32<true>(
            red_i, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            s_feat, s_m, s_m0, s_vt, s_pq, s_u
        );
    }
    __syncthreads();

    bool high = (tid >= 96);
    int n = high ? (tid - 96) : tid;
    float h0 = 0.0f, h1 = 0.0f, d0 = 0.0f, d1 = 0.0f, w3 = 0.0f, skip = 0.0f, z = 0.0f;

    // Layer 0: 62 -> 96 split across low (0..31) & high (32..61)
    if (high) {
        s_other[n] = fit_sn3_pk4<30, 96>(s_feat + 32, FW0_PK4 + 8 * 96, n, 0.0f);
    } else {
        z = fit_sn3_pk4<32, 96>(s_feat, FW0_PK4, n, B0_TYPE[static_cast<int64_t>(ti) * 96 + n]);
    }
    __syncthreads();
    if (!high) {
        z += s_other[n];
        float s = sigmoid_fast(z);
        h0 = z * s;
        s_act_a[n] = h0;
        d0 = s * (1.0f + z * (1.0f - s));
    }
    __syncthreads();

    // Layer 1: 96 -> 96 split across 0..47 & 48..95
    z = fit_sn3_pk4<48, 96>(s_act_a + (high ? 48 : 0), FW1_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : FB1[n]);
    if (high) s_other[n] = z;
    __syncthreads();
    if (!high) {
        z += s_other[n];
        float s = sigmoid_fast(z);
        h1 = z * s + h0;
        s_act_b[n] = h1;
        d1 = s * (1.0f + z * (1.0f - s));
    }
    __syncthreads();

    // Layer 2: 96 -> 96 split across 0..47 & 48..95
    z = fit_sn3_pk4<48, 96>(s_act_b + (high ? 48 : 0), FW2_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : FB2[n]);
    if (high) s_other[n] = z;
    __syncthreads();
    if (!high) {
        z += s_other[n];
        float s = sigmoid_fast(z);
        w3 = FW3[n];
        if constexpr (COMPUTE_ENERGY) {
            double wave = wsum64_3arg(static_cast<double>(z * s + h1) * static_cast<double>(w3));
            if (lane == 0) s_ew[energy_slot(warp)] = wave;
        }
        s_act_a[n] = w3 * (s * (1.0f + z * (1.0f - s)));
    }
    __syncthreads();

    if constexpr (COMPUTE_ENERGY) {
        if (tid == 0) {
            ATOM_E[ii] = (s_ew[0] + s_ew[1] + s_ew[3]) + static_cast<double>(FB3_val) + OUT_BIAS[ti];
        }
    }

    // Bwd Layer 2: 96 -> 96
    z = fit_sn3_pk4<48, 96>(s_act_a + (high ? 48 : 0), FW2_T_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : w3);
    if (high) s_other[n] = z;
    __syncthreads();
    if (!high) {
        z += s_other[n];
        skip = z;
        s_act_b[n] = z * d1;
    }
    __syncthreads();

    // Bwd Layer 1: 96 -> 96
    z = fit_sn3_pk4<48, 96>(s_act_b + (high ? 48 : 0), FW1_T_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : skip);
    if (high) s_other[n] = z;
    __syncthreads();
    if (!high) {
        z += s_other[n];
        s_act_a[n] = z * d0;
    }
    __syncthreads();

    // Bwd Layer 0: 96 -> 64
    if (n < 64) {
        z = fit_sn3_pk4<48, 64>(s_act_a + (high ? 48 : 0), FW0_T64_PK4 + (high ? 12 * 64 : 0), n, 0.0f);
        if (high) s_other[n] = z;
    }
    __syncthreads();
    if (tid < 64) {
        z += s_other[n];
        s_feat[n] = z;
    }
    __syncthreads();

    if (warp == 0) {
        k2_readout_bwd_wave32<true>(
            s_feat, s_a1, s_a2, s_wp2,
            s_m, s_m0, s_vt, s_pq, s_u,
            s_act_a, G_RED + ii * 48, lane, true
        );
    }
}

}  // namespace

// Wave 3/4 K2_sn6: 6-Wave Split-K2 (192T, EXP2_FF SiLU, 0 B spill)
#define DPA4C_DEFINE_K2_SN6_ENTRY(NAME, E_BOOL)                                   \
extern "C" __global__ __launch_bounds__(192) void NAME(                           \
    const int32_t* __restrict__ ATYPE,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT                                                                     \
) {                                                                               \
    int i = blockIdx.x;                                                           \
    if (i >= N) return;                                                           \
    int64_t ii = static_cast<int64_t>(i);                                         \
    int ti_raw = ATYPE[ii];                                                       \
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0; \
    __shared__ __align__(16) float s_a1[16];                                                    \
    __shared__ __align__(16) float s_a2[16];                                                    \
    __shared__ __align__(16) float s_wp2[8];                                                    \
    __shared__ __align__(16) float s_feat[64];                                                  \
    __shared__ __align__(16) float s_act_a[96];                                                 \
    __shared__ __align__(16) float s_act_b[96];                                                 \
    __shared__ __align__(16) float s_m[32];                                                     \
    __shared__ __align__(16) float s_m0[8];                                                     \
    __shared__ __align__(16) float s_vt[32];                                                    \
    __shared__ __align__(16) float s_pq[12];                                                    \
    __shared__ __align__(16) float s_u[24];                                                     \
    __shared__ __align__(16) double s_ew[4];                                      \
    __shared__ __align__(16) float s_other[96];                                                 \
    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);     \
    k2_sn6_core<E_BOOL>(                                                          \
        RED + ii * 48, ti, ii, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP,               \
        s_a1, s_a2, s_wp2, s_feat, s_act_a, s_act_b,                              \
        s_m, s_m0, s_vt, s_pq, s_u, s_ew, s_other                                 \
    );                                                                            \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 3
DPA4C_DEFINE_K2_SN6_ENTRY(dpa4c_k2_sn6_e0, false)
DPA4C_DEFINE_K2_SN6_ENTRY(dpa4c_k2_sn6_e1, true)
#undef DPA4C_DEFINE_K2_SN6_ENTRY

// Wave 4 Fused S-Tier Weapon K12_sn6_jet_b192: 192T = 6 warps (24 8-lane K1 groups + 6-warp SN6!)
//   - 100% warp utilization across BOTH K1 & K2, 7,968 B LMS, AoS JET -> pairs with K3_jet_1te_*_aos
//     for 2 kernel launches/step total in fused BAOAB MD! Parameter buffer: 14 params = 84 B.
#define DPA4C_DEFINE_K12_SN6_JET_ENTRY(NAME, E_BOOL)                              \
extern "C" __global__ __launch_bounds__(192) void NAME(                           \
    const double* __restrict__ X,                                                 \
    const int32_t* __restrict__ ATYPE,                                            \
    const int32_t* __restrict__ NBR,                                              \
    const int32_t* __restrict__ CNT,                                              \
    const double* __restrict__ SHIFTS,                                            \
    const uint64_t* __restrict__ DESC,                                            \
    int32_t* __restrict__ ERR_FLAG,                                               \
    float FB3_val,                                                                \
    float MEAN_DIV0,                                                              \
    float MEAN_DIVP,                                                              \
    int N,                                                                        \
    int T_ACT,                                                                    \
    int CAP,                                                                      \
    int NS                                                                        \
) {                                                                               \
    if (blockIdx.x >= N) return;                                                  \
    __shared__ __align__(16) float s_red[48];                                                   \
    __shared__ union __align__(16) {                                                            \
        K1FastLms<192> k1;                                                        \
        struct __align__(16) {                                                    \
            float s_a1[16];                                                       \
            float s_a2[16];                                                       \
            float s_wp2[8];                                                       \
            float s_feat[64];                                                     \
            float s_act_a[96];                                                    \
            float s_act_b[96];                                                    \
            float s_m[32];                                                        \
            float s_m0[8];                                                        \
            float s_vt[32];                                                       \
            float s_pq[12];                                                       \
            float s_u[24];                                                        \
            __align__(16) double s_ew[4];                                         \
            float s_other[96];                                                    \
        } k2;                                                                     \
    } u_smem;                                                                     \
    int ti = 0;                                                                   \
    k1_edge_fwd_bounded_jet_core<192, false, false, true>(                        \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS,            \
        u_smem.k1, nullptr, nullptr, s_red, ti                                    \
    );                                                                            \
    __syncthreads();                                                              \
    k2_sn6_core<E_BOOL>(                                                          \
        static_cast<const float*>(s_red), ti, static_cast<int64_t>(blockIdx.x),   \
        DESC, FB3_val, MEAN_DIV0, MEAN_DIVP,                                      \
        u_smem.k2.s_a1, u_smem.k2.s_a2, u_smem.k2.s_wp2, u_smem.k2.s_feat,        \
        u_smem.k2.s_act_a, u_smem.k2.s_act_b, u_smem.k2.s_m, u_smem.k2.s_m0,      \
        u_smem.k2.s_vt, u_smem.k2.s_pq, u_smem.k2.s_u, u_smem.k2.s_ew,            \
        u_smem.k2.s_other                                                         \
    );                                                                            \
}

DPA4C_DEFINE_K12_SN6_JET_ENTRY(dpa4c_k12_sn6_jet_b192_e0, false)
DPA4C_DEFINE_K12_SN6_JET_ENTRY(dpa4c_k12_sn6_jet_b192_e1, true)
#endif
#undef DPA4C_DEFINE_K12_SN6_JET_ENTRY

namespace {

// ===========================================================================
// Shared Single-Source-Of-Truth K3 Force Write & Fused FP64 BAOAB Epilogue
// ===========================================================================
template <bool DO_BAOAB, bool IS_FINAL>
__device__ __forceinline__ void k3_write_forces_or_baoab(
    int i,
    int64_t i64,
    double xi,
    double yi,
    double zi,
    double fx_tot,
    double fy_tot,
    double fz_tot,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int32_t SUB_STEP,
    int32_t ADVANCE_STEPS,
    int ACCUM_KE,
    int CHECK_DISP,
    int WRITE_FORCES
) {
    if constexpr (!DO_BAOAB) {
        FORCE_OUT[i64 * 3 + 0] = fx_tot;
        FORCE_OUT[i64 * 3 + 1] = fy_tot;
        FORCE_OUT[i64 * 3 + 2] = fz_tot;
    } else {
        if (WRITE_FORCES) {
            FORCE_OUT[i64 * 3 + 0] = fx_tot;
            FORCE_OUT[i64 * 3 + 1] = fy_tot;
            FORCE_OUT[i64 * 3 + 2] = fz_tot;
        }
        double half_dt_ftm2v = PARAMS[2];
        double invm = INV_MASS[i64];
        double k = half_dt_ftm2v * invm;
        double dvx = k * fx_tot;
        double dvy = k * fy_tot;
        double dvz = k * fz_tot;

        double v_end_x = VEL[i64 * 3 + 0] + dvx;
        double v_end_y = VEL[i64 * 3 + 1] + dvy;
        double v_end_z = VEL[i64 * 3 + 2] + dvz;

        if (ACCUM_KE) {
            double mass = MASS[i64];
            double ke_i = 0.5 * mass * (v_end_x * v_end_x + v_end_y * v_end_y + v_end_z * v_end_z);
            KE_ACCUM[i64] = KE_ACCUM[i64] + ke_i;
        }

        if constexpr (IS_FINAL) {
            VEL[i64 * 3 + 0] = v_end_x;
            VEL[i64 * 3 + 1] = v_end_y;
            VEL[i64 * 3 + 2] = v_end_z;

            if (CHECK_DISP) {
                double thresh_sq = PARAMS[5];
                double half_skin_sq = PARAMS[6];
                double dx = xi - X_REF[i64 * 3 + 0];
                double dy = yi - X_REF[i64 * 3 + 1];
                double dz = zi - X_REF[i64 * 3 + 2];
                double d2 = dx * dx + dy * dy + dz * dz;
                bool bad_num = ((d2 - d2) != 0.0)
                            || ((v_end_x - v_end_x) != 0.0)
                            || ((v_end_y - v_end_y) != 0.0)
                            || ((v_end_z - v_end_z) != 0.0);
                int32_t flag_val = bad_num ? 3 : ((d2 >= half_skin_sq) ? 2 : ((d2 >= thresh_sq) ? 1 : 0));
                if (flag_val > 0) atomicMax(FLAG, flag_val);
            }
            if (i == 0) {
                atomicAdd(RNG_STEP, ADVANCE_STEPS);
            }
        } else {
            double half_dt = PARAMS[1];
            double c1_ba = PARAMS[3];
            double c2_pref = PARAMS[4];
            double sqrt_invm = SQRT_INVM[i64];

            double v1x = v_end_x + dvx;
            double v1y = v_end_y + dvy;
            double v1z = v_end_z + dvz;

            double c2_ba = c2_pref * sqrt_invm;
            int64_t atom_id = PERM[i64];
            uint32_t step_val = static_cast<uint32_t>(RNG_STEP[0]) + static_cast<uint32_t>(SUB_STEP);
            double gx, gy, gz;
            philox4x32_10_gauss3(atom_id, step_val, SEED_I64[0], SEED_I64[1], gx, gy, gz);

            double v2x = c1_ba * v1x + c2_ba * gx;
            double v2y = c1_ba * v1y + c2_ba * gy;
            double v2z = c1_ba * v1z + c2_ba * gz;

            double x_new = xi + half_dt * (v1x + v2x);
            double y_new = yi + half_dt * (v1y + v2y);
            double z_new = zi + half_dt * (v1z + v2z);

            X_OUT[i64 * 3 + 0] = x_new;
            X_OUT[i64 * 3 + 1] = y_new;
            X_OUT[i64 * 3 + 2] = z_new;
            VEL[i64 * 3 + 0] = v2x;
            VEL[i64 * 3 + 1] = v2y;
            VEL[i64 * 3 + 2] = v2z;

            if (CHECK_DISP) {
                double half_skin_sq = PARAMS[6];
                double dx = x_new - X_REF[i64 * 3 + 0];
                double dy = y_new - X_REF[i64 * 3 + 1];
                double dz = z_new - X_REF[i64 * 3 + 2];
                double d2 = dx * dx + dy * dy + dz * dz;
                bool bad_num = ((d2 - d2) != 0.0)
                            || ((v2x - v2x) != 0.0)
                            || ((v2y - v2y) != 0.0)
                            || ((v2z - v2z) != 0.0);
                int32_t flag_val = bad_num ? 3 : ((d2 >= half_skin_sq) ? 2 : 0);
                if (flag_val > 0) atomicMax(FLAG, flag_val);
            }
        }
    }
}

// ===========================================================================
// Kernel 3 (P2 + P4): Specialized Edge Backward + Genuine gvec4 LSU_LD_B128
//                     + Optional P4 Cached Radial Jet (READ_JET) + FP64 BAOAB
// ===========================================================================
template <int BLK_T, bool FAST_PATH, bool COMPUTE_VIRIAL, bool DO_BAOAB, bool IS_FINAL, bool READ_JET>
__device__ __forceinline__ void k3_edge_bwd_impl(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const gint32* __restrict__ ACT_NBR,
    const gint32* __restrict__ ACT_CNT,
    const double* __restrict__ SHIFTS,
    const gfloat* __restrict__ FREQS,
    const gfloat* __restrict__ W1G,
    const gfloat* __restrict__ W1V,
    const gfloat* __restrict__ W2,
    const gfloat* __restrict__ SCALE8,
    const gfloat* __restrict__ SHIFT8,
    const gfloat* __restrict__ G_RED,
    const gvec2* __restrict__ JET_V2,
    double* __restrict__ FORCE_OUT,
    gdouble* __restrict__ VIR_SOA,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS,
    int32_t SUB_STEP,
    int32_t ADVANCE_STEPS,
    int ACCUM_KE,
    int CHECK_DISP,
    int WRITE_FORCES,
    float* s_freqs,
    float* s_w1g,
    float* s_w1v,
    float* s_w2,
    float* s_sc_ij,
    float* s_sh_ij,
    float* s_sc_ji,
    float* s_sh_ji,
    float* s_gi,
    double (*s_f64)[COMPUTE_VIRIAL ? 12 : 4]
) {
    constexpr int GROUPS = BLK_T / 8;

    int i = blockIdx.x;
    if (i >= N) return;
    int tid = threadIdx.x;
    int64_t i64 = static_cast<int64_t>(i);
    int64_t cap64 = static_cast<int64_t>(CAP);

    int ti_raw = ATYPE[i];
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;
    const bool cache_pair = FAST_PATH ? true : (T_ACT > 0 && T_ACT <= 32);
    const bool pack_tj    = FAST_PATH ? true : ((N <= 16384) && (T_ACT > 0) && (T_ACT <= 256));

    if (tid < 48) s_gi[tid] = G_RED[i64 * 48 + tid];
    if constexpr (!READ_JET) {
        if (tid < 16) s_freqs[tid] = FREQS[tid];
        for (int k = tid; k < 384; k += BLK_T) {
            s_w1g[k] = W1G[k];
            s_w1v[k] = W1V[k];
        }
        for (int k = tid; k < 192; k += BLK_T) {
            s_w2[k] = W2[k];
        }
    }
    if (cache_pair) {
        int n_pair = T_ACT * 8;
        int64_t row_off = static_cast<int64_t>(ti) * n_pair;
        for (int k = tid; k < n_pair; k += BLK_T) {
            s_sc_ij[k] = SCALE8[row_off + k];
            s_sh_ij[k] = SHIFT8[row_off + k];
            int tj_c = k >> 3;
            int lc = k & 7;
            int64_t col_off = (static_cast<int64_t>(tj_c) * T_ACT + ti) * 8 + lc;
            s_sc_ji[k] = SCALE8[col_off];
            s_sh_ji[k] = SHIFT8[col_off];
        }
    }
    __syncthreads();

    double xi = X_IN[i64 * 3 + 0];
    double yi = X_IN[i64 * 3 + 1];
    double zi = X_IN[i64 * 3 + 2];
    int act_raw = ACT_CNT[i];
    int64_t act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? cap64 : static_cast<int64_t>(act_raw));

    int grp = tid >> 3;
    int l = tid & 7;
    int warp_grp0 = grp & ~3;
    float sgn = (l < 3) ? -1.0f : 1.0f;

    fvec4 gi_a = *reinterpret_cast<const fvec4*>(&s_gi[l * 4]);
    float gi_s0 = s_gi[32 + l];
    float gi_d0 = s_gi[40];
    float gi_dp = s_gi[41];

    float fk0 = 0.0f, fk1 = 0.0f;
    if constexpr (!READ_JET) {
        fk0 = s_freqs[l];
        fk1 = s_freqs[l + 8];
    }

    double acc_fx = 0.0, acc_fy = 0.0, acc_fz = 0.0;
    double w00 = 0.0, w01 = 0.0, w02 = 0.0;
    double w10 = 0.0, w11 = 0.0, w12 = 0.0;
    double w20 = 0.0, w21 = 0.0, w22 = 0.0;

    for (int64_t e_base = 0; e_base < act_cnt; e_base += GROUPS) {
        if (e_base + warp_grp0 >= act_cnt) break;

        int64_t e = e_base + grp;
        bool valid = (e < act_cnt);
        uint32_t ap = valid ? static_cast<uint32_t>(ACT_NBR[i64 * cap64 + e]) : 0u;
        int j   = pack_tj ? static_cast<int>((ap >> 10) & 0x3FFFu) : static_cast<int>(ap >> 10);
        int sid = static_cast<int>(ap & 0x3FFu);
        int tj  = pack_tj ? static_cast<int>(ap >> 24) : 0;
        valid = valid
             && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
             && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
        int64_t j64 = valid ? static_cast<int64_t>(j) : 0;
        int64_t sid_safe = valid ? static_cast<int64_t>(sid) : 0;

        if constexpr (!FAST_PATH) {
            if (!pack_tj) {
                int tj_raw = valid ? ATYPE[j64] : 0;
                tj = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT)) ? tj_raw : 0;
            } else {
                tj = (valid && (static_cast<uint32_t>(tj) < static_cast<uint32_t>(T_ACT))) ? tj : 0;
            }
        } else {
            tj = (valid && (static_cast<uint32_t>(tj) < static_cast<uint32_t>(T_ACT))) ? tj : 0;
        }

        // Genuine 128-bit LSU_LD_B128 via explicit AS1 `gvec4` hoisted before geometry + radial jet!
        const gfloat* gj_row = G_RED + j64 * 48;
        fvec4 gj_a = *reinterpret_cast<const gvec4*>(gj_row + l * 4);
        float gj_s0 = gj_row[32 + l];
        float gj_d0 = gj_row[40];
        float gj_dp = gj_row[41];

        fvec2 jet_v{0.0f, 0.0f};
        if constexpr (READ_JET) {
            if (valid) {
                jet_v = JET_V2[(i64 * cap64 + e) * 8 + l];
            }
        }

        double dx64 = (X_IN[j64 * 3 + 0] - xi) + SHIFTS[sid_safe * 3 + 0];
        double dy64 = (X_IN[j64 * 3 + 1] - yi) + SHIFTS[sid_safe * 3 + 1];
        double dz64 = (X_IN[j64 * 3 + 2] - zi) + SHIFTS[sid_safe * 3 + 2];
        if constexpr (!FAST_PATH) {
            double r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;
            valid = valid && (r2_64 > 0.0) && (r2_64 <= 36.0);
        }

        float dx = valid ? static_cast<float>(dx64) : 0.0f;
        float dy = valid ? static_cast<float>(dy64) : 0.0f;
        float dz = valid ? static_cast<float>(dz64) : 0.0f;
        float r2 = dx * dx + dy * dy + dz * dz;
        float safe_r = sqrtf(valid ? (r2 + 1.0e-14f) : 1.0f);
        float inv_r = valid ? (1.0f / safe_r) : 0.0f;
        float ux = dx * inv_r;
        float uy = dy * inv_r;
        float uz = dz * inv_r;

        float u = fminf(fmaxf((6.0f - safe_r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - u;
        float u2 = u * u;
        float u3 = u2 * u;
        float u4 = u2 * u2;
        float xx2 = xx * xx;
        float env = valid ? (u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;
        float denv_dr = (valid && safe_r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float rad_c = 0.0f;
        float drad_c = 0.0f;
        if constexpr (READ_JET) {
            // P4 Cached Radial Jet: zero Bessel trig/div, zero 1,920-FMA MLP, 0-ULP identical!
            rad_c = jet_v.x;
            drad_c = jet_v.y;
        } else {
            // 8-lane branchless forward-mode Radial SwiGLU Jet
            float phi0, dphi0, phi1, dphi1;
            bessel_jet(safe_r, fk0, valid, phi0, dphi0);
            bessel_jet(safe_r, fk1, valid, phi1, dphi1);

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f;
            float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f;

            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float p0 = shfl_8(phi0, src);
                float dp0 = shfl_8(dphi0, src);
                float p1 = shfl_8(phi1, src);
                float dp1 = shfl_8(dphi1, src);

                int off0 = src * 24 + l;
                float wg00 = s_w1g[off0 + 0], wg01 = s_w1g[off0 + 8], wg02 = s_w1g[off0 + 16];
                float wv00 = s_w1v[off0 + 0], wv01 = s_w1v[off0 + 8], wv02 = s_w1v[off0 + 16];
                g0 = fmaf(p0, wg00, g0); g1 = fmaf(p0, wg01, g1); g2 = fmaf(p0, wg02, g2);
                v0 = fmaf(p0, wv00, v0); v1 = fmaf(p0, wv01, v1); v2 = fmaf(p0, wv02, v2);
                dg0 = fmaf(dp0, wg00, dg0); dg1 = fmaf(dp0, wg01, dg1); dg2 = fmaf(dp0, wg02, dg2);
                dv0 = fmaf(dp0, wv00, dv0); dv1 = fmaf(dp0, wv01, dv1); dv2 = fmaf(dp0, wv02, dv2);

                int off1 = (src + 8) * 24 + l;
                float wg10 = s_w1g[off1 + 0], wg11 = s_w1g[off1 + 8], wg12 = s_w1g[off1 + 16];
                float wv10 = s_w1v[off1 + 0], wv11 = s_w1v[off1 + 8], wv12 = s_w1v[off1 + 16];
                g0 = fmaf(p1, wg10, g0); g1 = fmaf(p1, wg11, g1); g2 = fmaf(p1, wg12, g2);
                v0 = fmaf(p1, wv10, v0); v1 = fmaf(p1, wv11, v1); v2 = fmaf(p1, wv12, v2);
                dg0 = fmaf(dp1, wg10, dg0); dg1 = fmaf(dp1, wg11, dg1); dg2 = fmaf(dp1, wg12, dg2);
                dv0 = fmaf(dp1, wv10, dv0); dv1 = fmaf(dp1, wv11, dv1); dv2 = fmaf(dp1, wv12, dv2);
            }

            float sg0 = 1.0f / (1.0f + expf(-g0));
            float sg1 = 1.0f / (1.0f + expf(-g1));
            float sg2 = 1.0f / (1.0f + expf(-g2));
            float a0 = g0 * sg0, da0 = sg0 * (1.0f + g0 * (1.0f - sg0)) * dg0;
            float a1 = g1 * sg1, da1 = sg1 * (1.0f + g1 * (1.0f - sg1)) * dg1;
            float a2 = g2 * sg2, da2 = sg2 * (1.0f + g2 * (1.0f - sg2)) * dg2;

            float h0 = a0 * v0, dh0 = fmaf(da0, v0, a0 * dv0);
            float h1 = a1 * v1, dh1 = fmaf(da1, v1, a1 * dv1);
            float h2 = a2 * v2, dh2 = fmaf(da2, v2, a2 * dv2);

            #pragma unroll 2
            for (int src = 0; src < 8; ++src) {
                float sh0 = shfl_8(h0, src), sdh0 = shfl_8(dh0, src);
                float sh1 = shfl_8(h1, src), sdh1 = shfl_8(dh1, src);
                float sh2 = shfl_8(h2, src), sdh2 = shfl_8(dh2, src);
                float w0 = s_w2[(src + 0) * 8 + l];
                float w1 = s_w2[(src + 8) * 8 + l];
                float w2 = s_w2[(src + 16) * 8 + l];
                rad_c  = fmaf(sh0, w0, rad_c);
                rad_c  = fmaf(sh1, w1, rad_c);
                rad_c  = fmaf(sh2, w2, rad_c);
                drad_c = fmaf(sdh0, w0, drad_c);
                drad_c = fmaf(sdh1, w1, drad_c);
                drad_c = fmaf(sdh2, w2, drad_c);
            }
        }

        float sc1 = 0.0f, sh1 = 0.0f, sc2 = 0.0f, sh2 = 0.0f;
        if (cache_pair) {
            int k_off = tj * 8 + l;
            sc1 = valid ? s_sc_ij[k_off] : 0.0f;
            sh1 = valid ? s_sh_ij[k_off] : 0.0f;
            sc2 = valid ? s_sc_ji[k_off] : 0.0f;
            sh2 = valid ? s_sh_ji[k_off] : 0.0f;
        } else if (valid) {
            int64_t off_ij = (static_cast<int64_t>(ti) * T_ACT + tj) * 8 + l;
            int64_t off_ji = (static_cast<int64_t>(tj) * T_ACT + ti) * 8 + l;
            sc1 = SCALE8[off_ij];
            sh1 = SHIFT8[off_ij];
            sc2 = SCALE8[off_ji];
            sh2 = SHIFT8[off_ji];
        }
        float raw1 = fmaf(rad_c, sc1, sh1);
        float amp1 = raw1 * env;
        float raw2 = fmaf(rad_c, sc2, sh2);
        float amp2 = raw2 * env;

        float gj_ax = valid ? gj_a.x : 0.0f;
        float gj_ay = valid ? gj_a.y : 0.0f;
        float gj_az = valid ? gj_a.z : 0.0f;
        float gj_aw = valid ? gj_a.w : 0.0f;
        gj_s0 = valid ? gj_s0 : 0.0f;
        gj_d0 = valid ? gj_d0 : 0.0f;
        gj_dp = valid ? gj_dp : 0.0f;

        float bl = harmonic_lane(l, ux, uy, uz);
        float bl_sgn = bl * sgn;

        float h_gi_0 = sum_8(bl * gi_a.x);
        float h_gi_1 = sum_8(bl * gi_a.y);
        float h_gi_2 = sum_8(bl * gi_a.z);
        float h_gi_3 = sum_8(bl * gi_a.w);

        float h_gj_0 = sum_8(bl_sgn * gj_ax);
        float h_gj_1 = sum_8(bl_sgn * gj_ay);
        float h_gj_2 = sum_8(bl_sgn * gj_az);
        float h_gj_3 = sum_8(bl_sgn * gj_aw);

        float h_gi_c = (l == 0) ? h_gi_0 : ((l == 1) ? h_gi_1 : ((l == 2) ? h_gi_2 : ((l == 3) ? h_gi_3 : 0.0f)));
        float h_gj_c = (l == 0) ? h_gj_0 : ((l == 1) ? h_gj_1 : ((l == 2) ? h_gj_2 : ((l == 3) ? h_gj_3 : 0.0f)));

        float g_amp1_c = gi_s0 + env * h_gi_c;
        float g_amp2_c = gj_s0 + env * h_gj_c;
        float g_rad_comb_c = env * (g_amp1_c * sc1 + g_amp2_c * sc2);

        float g_r_rad = sum_8(g_rad_comb_c * drad_c);

        float amp1_0 = shfl_8(amp1, 0), amp1_1 = shfl_8(amp1, 1);
        float amp1_2 = shfl_8(amp1, 2), amp1_3 = shfl_8(amp1, 3);
        float amp2_0 = shfl_8(amp2, 0), amp2_1 = shfl_8(amp2, 1);
        float amp2_2 = shfl_8(amp2, 2), amp2_3 = shfl_8(amp2, 3);

        float g_env_raw = sum_8(g_amp1_c * raw1 + g_amp2_c * raw2);
        float dot_ang = (amp1_0 * h_gi_0 + amp1_1 * h_gi_1 + amp1_2 * h_gi_2 + amp1_3 * h_gi_3)
                      + (amp2_0 * h_gj_0 + amp2_1 * h_gj_1 + amp2_2 * h_gj_2 + amp2_3 * h_gj_3);
        float env3 = env * env * env;
        float g_env_tot = 2.0f * env * (gi_d0 + gj_d0) + 4.0f * env3 * (gi_dp + gj_dp)
                        + g_env_raw + dot_ang;
        float g_r_comb = g_env_tot * denv_dr + g_r_rad;

        float gb1_l = env * (amp1_0 * gi_a.x + amp1_1 * gi_a.y + amp1_2 * gi_a.z + amp1_3 * gi_a.w);
        float gb2_l = env * (amp2_0 * gj_ax  + amp2_1 * gj_ay  + amp2_2 * gj_az  + amp2_3 * gj_aw);
        float cb_l = gb1_l + sgn * gb2_l;

        const float s3 = 1.7320508075688772f;
        float dux_l = (l < 4)
            ? ((l == 0) ? 1.0f : ((l == 3) ? (s3 * uy) : 0.0f))
            : ((l == 5) ? (-ux) : ((l == 6) ? (s3 * uz) : ((l == 7) ? (s3 * ux) : 0.0f)));
        float duy_l = (l < 4)
            ? ((l == 1) ? 1.0f : ((l == 3) ? (s3 * ux) : 0.0f))
            : ((l == 4) ? (s3 * uz) : ((l == 5) ? (-uy) : ((l == 7) ? (-s3 * uy) : 0.0f)));
        float duz_l = (l < 4)
            ? ((l == 2) ? 1.0f : 0.0f)
            : ((l == 4) ? (s3 * uy) : ((l == 5) ? (2.0f * uz) : ((l == 6) ? (s3 * ux) : 0.0f)));

        float gux = sum_8(cb_l * dux_l);
        float guy = sum_8(cb_l * duy_l);
        float guz = sum_8(cb_l * duz_l);

        if (l == 0 && valid) {
            float g_dot_u = gux * ux + guy * uy + guz * uz;
            double fx64 = static_cast<double>(g_r_comb * ux + (gux - g_dot_u * ux) * inv_r);
            double fy64 = static_cast<double>(g_r_comb * uy + (guy - g_dot_u * uy) * inv_r);
            double fz64 = static_cast<double>(g_r_comb * uz + (guz - g_dot_u * uz) * inv_r);
            acc_fx += fx64;
            acc_fy += fy64;
            acc_fz += fz64;
            if constexpr (COMPUTE_VIRIAL) {
                w00 += dx64 * fx64; w01 += dx64 * fy64; w02 += dx64 * fz64;
                w10 += dy64 * fx64; w11 += dy64 * fy64; w12 += dy64 * fz64;
                w20 += dz64 * fx64; w21 += dz64 * fy64; w22 += dz64 * fz64;
            }
        }
    }

    // Deterministic FP64 reduction across GROUPS edge-groups
    if (l == 0) {
        double* dst = s_f64[grp];
        dst[0] = acc_fx;
        dst[1] = acc_fy;
        dst[2] = acc_fz;
        if constexpr (COMPUTE_VIRIAL) {
            dst[3]  = w00; dst[4]  = w01; dst[5]  = w02;
            dst[6]  = w10; dst[7]  = w11; dst[8]  = w12;
            dst[9]  = w20; dst[10] = w21; dst[11] = w22;
        }
    }
    __syncthreads();

    if constexpr (!DO_BAOAB && COMPUTE_VIRIAL) {
        if (tid < 9) {
            double vw = 0.0;
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                vw += s_f64[g][3 + tid];
            }
            VIR_SOA[static_cast<int64_t>(tid) * N + i64] = -0.5 * vw;
        }
    }

    if (tid == 0) {
        double fx_tot = 0.0, fy_tot = 0.0, fz_tot = 0.0;
        // With 32 groups, full unrolling pairs XY with the next YZ (40/104-byte pitch).
        #pragma unroll 16
        for (int g = 0; g < GROUPS; ++g) {
            fx_tot += s_f64[g][0];
            fy_tot += s_f64[g][1];
            fz_tot += s_f64[g][2];
        }
        k3_write_forces_or_baoab<DO_BAOAB, IS_FINAL>(
            i, i64, xi, yi, zi, fx_tot, fy_tot, fz_tot,
            FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
            KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
            SUB_STEP, ADVANCE_STEPS, ACCUM_KE, CHECK_DISP, WRITE_FORCES
        );
    }
}

// ===========================================================================
// RC3 Staged-XYZ + Branchless + Distributed-XYZ K3 Jet Core (Non-Virial)
//   - Bounded `N <= 16384, T_ACT <= 8, CAP <= 256, NS <= 1024`, 0-ULP exact!
//   - Stage 1: cooperative 1-thread/edge FP64->FP32 XYZ materialization + sentinel
//   - Stage 2: flat linear angular selectors + distributed `l < 3` FP64 accum
//   - Cuts edge loop 569->307 ops (-46%), 29->3 branches (-90%), 101->~83 regs!
// ===========================================================================
template <int BLK_T, bool DO_BAOAB, bool IS_FINAL>
__device__ __forceinline__ void k3_jet_staged_bwd_impl(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const gint32* __restrict__ ACT_NBR,
    const gint32* __restrict__ ACT_CNT,
    const double* __restrict__ SHIFTS,
    const gfloat* __restrict__ SCALE8,
    const gfloat* __restrict__ SHIFT8,
    const gfloat* __restrict__ G_RED,
    const gvec2* __restrict__ JET_V2,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS,
    int32_t SUB_STEP,
    int32_t ADVANCE_STEPS,
    int ACCUM_KE,
    int CHECK_DISP,
    int WRITE_FORCES
) {
    constexpr int GROUPS = BLK_T / 8;

    int i = blockIdx.x;
    if (i >= N) return;
    int tid = threadIdx.x;
    int64_t i64 = static_cast<int64_t>(i);
    int row = i * CAP;  // Guaranteed <= 16383 * 256 = 4,194,048 (signed int32 safe)

    __shared__ __align__(16) float s_sc_ij[8 * 8];
    __shared__ __align__(16) float s_sh_ij[8 * 8];
    __shared__ __align__(16) float s_sc_ji[8 * 8];
    __shared__ __align__(16) float s_sh_ji[8 * 8];
    __shared__ __align__(16) float s_gi[48];
    __shared__ __align__(16) uint32_t s_ap[256];
    __shared__ __align__(16) float s_gx[256];
    __shared__ __align__(16) float s_gy[256];
    __shared__ __align__(16) float s_gz[256];
    __shared__ __align__(16) double s_f64[GROUPS][4];

    int ti_raw = ATYPE[i];
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;

    if (tid < 48) s_gi[tid] = G_RED[i * 48 + tid];
    {
        int n_pair = T_ACT * 8;
        int row_off = ti * n_pair;
        if (tid < n_pair) {
            s_sc_ij[tid] = SCALE8[row_off + tid];
            s_sh_ij[tid] = SHIFT8[row_off + tid];
            int tj_c = tid >> 3;
            int lc = tid & 7;
            int col_off = (tj_c * T_ACT + ti) * 8 + lc;
            s_sc_ji[tid] = SCALE8[col_off];
            s_sh_ji[tid] = SHIFT8[col_off];
        }
    }

    double xi = X_IN[i * 3 + 0];
    double yi = X_IN[i * 3 + 1];
    double zi = X_IN[i * 3 + 2];
    int act_raw = ACT_CNT[i];
    int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);

    // Stage 1: Cooperative 1-thread/edge FP64 displacement -> FP32 LMS staging (with invalid sentinel)
    for (int e = tid; e < act_cnt; e += BLK_T) {
        uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
        int j   = static_cast<int>((ap >> 10) & 0x3FFFu);
        int sid = static_cast<int>(ap & 0x3FFu);
        int tj  = static_cast<int>(ap >> 24);
        bool ok = (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
               && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
        if (ok) {
            int tj_safe = (static_cast<uint32_t>(tj) < static_cast<uint32_t>(T_ACT)) ? tj : 0;
            s_ap[e] = (static_cast<uint32_t>(tj_safe) << 24)
                    | (static_cast<uint32_t>(j) << 10)
                    | static_cast<uint32_t>(sid);
            s_gx[e] = static_cast<float>((X_IN[j * 3 + 0] - xi) + SHIFTS[sid * 3 + 0]);
            s_gy[e] = static_cast<float>((X_IN[j * 3 + 1] - yi) + SHIFTS[sid * 3 + 1]);
            s_gz[e] = static_cast<float>((X_IN[j * 3 + 2] - zi) + SHIFTS[sid * 3 + 2]);
        } else {
            s_ap[e] = 0xFFFFFFFFu;  // Valid tj_safe < 8 so top byte can never be 0xFF
            s_gx[e] = 0.0f;
            s_gy[e] = 0.0f;
            s_gz[e] = 0.0f;
        }
    }
    __syncthreads();

    int grp = tid >> 3;
    int l = tid & 7;
    int warp_grp0 = grp & ~3;
    float sgn = (l < 3) ? -1.0f : 1.0f;

    fvec4 gi_a = *reinterpret_cast<const fvec4*>(&s_gi[l * 4]);
    float gi_s0 = s_gi[32 + l];
    float gi_d0 = s_gi[40];
    float gi_dp = s_gi[41];

    // Stage 2: Distributed `l < 3` FP64 force accumulation (2 regs vs 6 regs!)
    double acc_comp = 0.0;

    for (int e_base = 0; e_base < act_cnt; e_base += GROUPS) {
        if (e_base + warp_grp0 >= act_cnt) break;

        int e = e_base + grp;
        bool in_range = (e < act_cnt);
        int ix = in_range ? e : 0;  // Safe: loop executes only when act_cnt > 0 -> slot 0 initialized!
        uint32_t ap = s_ap[ix];
        bool valid = in_range && (ap != 0xFFFFFFFFu);

        int j  = valid ? static_cast<int>((ap >> 10) & 0x3FFFu) : 0;
        int tj = valid ? static_cast<int>(ap >> 24) : 0;

        // Genuine 128-bit LSU_LD_B128 for G_RED[j] + 64-bit LSU_LD_B64 for JET_V2[row+e]
        const gfloat* gj_row = G_RED + j * 48;
        fvec4 gj_a = *reinterpret_cast<const gvec4*>(gj_row + l * 4);
        float gj_s0 = gj_row[32 + l];
        float gj_d0 = gj_row[40];
        float gj_dp = gj_row[41];

        fvec2 jet_v{0.0f, 0.0f};
        if (valid) {
            jet_v = JET_V2[(row + e) * 8 + l];
        }

        float dx = valid ? s_gx[ix] : 0.0f;
        float dy = valid ? s_gy[ix] : 0.0f;
        float dz = valid ? s_gz[ix] : 0.0f;
        float r2 = dx * dx + dy * dy + dz * dz;
        float safe_r = sqrtf(valid ? (r2 + 1.0e-14f) : 1.0f);
        float inv_r = valid ? (1.0f / safe_r) : 0.0f;
        float ux = dx * inv_r;
        float uy = dy * inv_r;
        float uz = dz * inv_r;

        float u = fminf(fmaxf((6.0f - safe_r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - u;
        float u2 = u * u;
        float u3 = u2 * u;
        float u4 = u2 * u2;
        float xx2 = xx * xx;
        float env = valid ? (u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))))) : 0.0f;
        float denv_dr = (valid && safe_r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float rad_c = jet_v.x;
        float drad_c = jet_v.y;

        int k_off = tj * 8 + l;
        float sc1 = valid ? s_sc_ij[k_off] : 0.0f;
        float sh1 = valid ? s_sh_ij[k_off] : 0.0f;
        float sc2 = valid ? s_sc_ji[k_off] : 0.0f;
        float sh2 = valid ? s_sh_ji[k_off] : 0.0f;

        float raw1 = fmaf(rad_c, sc1, sh1);
        float amp1 = raw1 * env;
        float raw2 = fmaf(rad_c, sc2, sh2);
        float amp2 = raw2 * env;

        float gj_ax = valid ? gj_a.x : 0.0f;
        float gj_ay = valid ? gj_a.y : 0.0f;
        float gj_az = valid ? gj_a.z : 0.0f;
        float gj_aw = valid ? gj_a.w : 0.0f;
        gj_s0 = valid ? gj_s0 : 0.0f;
        gj_d0 = valid ? gj_d0 : 0.0f;
        gj_dp = valid ? gj_dp : 0.0f;

        float bl = harmonic_lane(l, ux, uy, uz);
        float bl_sgn = bl * sgn;

        float h_gi_0 = sum_8(bl * gi_a.x);
        float h_gi_1 = sum_8(bl * gi_a.y);
        float h_gi_2 = sum_8(bl * gi_a.z);
        float h_gi_3 = sum_8(bl * gi_a.w);

        float h_gj_0 = sum_8(bl_sgn * gj_ax);
        float h_gj_1 = sum_8(bl_sgn * gj_ay);
        float h_gj_2 = sum_8(bl_sgn * gj_az);
        float h_gj_3 = sum_8(bl_sgn * gj_aw);

        float h_gi_c = (l == 0) ? h_gi_0 : 0.0f;
        h_gi_c = (l == 1) ? h_gi_1 : h_gi_c;
        h_gi_c = (l == 2) ? h_gi_2 : h_gi_c;
        h_gi_c = (l == 3) ? h_gi_3 : h_gi_c;

        float h_gj_c = (l == 0) ? h_gj_0 : 0.0f;
        h_gj_c = (l == 1) ? h_gj_1 : h_gj_c;
        h_gj_c = (l == 2) ? h_gj_2 : h_gj_c;
        h_gj_c = (l == 3) ? h_gj_3 : h_gj_c;

        float g_amp1_c = gi_s0 + env * h_gi_c;
        float g_amp2_c = gj_s0 + env * h_gj_c;
        float g_rad_comb_c = env * (g_amp1_c * sc1 + g_amp2_c * sc2);

        float g_r_rad = sum_8(g_rad_comb_c * drad_c);

        float amp1_0 = shfl_8(amp1, 0), amp1_1 = shfl_8(amp1, 1);
        float amp1_2 = shfl_8(amp1, 2), amp1_3 = shfl_8(amp1, 3);
        float amp2_0 = shfl_8(amp2, 0), amp2_1 = shfl_8(amp2, 1);
        float amp2_2 = shfl_8(amp2, 2), amp2_3 = shfl_8(amp2, 3);

        float g_env_raw = sum_8(g_amp1_c * raw1 + g_amp2_c * raw2);
        float dot_ang = (amp1_0 * h_gi_0 + amp1_1 * h_gi_1 + amp1_2 * h_gi_2 + amp1_3 * h_gi_3)
                      + (amp2_0 * h_gj_0 + amp2_1 * h_gj_1 + amp2_2 * h_gj_2 + amp2_3 * h_gj_3);
        float env3 = env * env * env;
        float g_env_tot = 2.0f * env * (gi_d0 + gj_d0) + 4.0f * env3 * (gi_dp + gj_dp)
                        + g_env_raw + dot_ang;
        float g_r_comb = g_env_tot * denv_dr + g_r_rad;

        float gb1_l = env * (amp1_0 * gi_a.x + amp1_1 * gi_a.y + amp1_2 * gi_a.z + amp1_3 * gi_a.w);
        float gb2_l = env * (amp2_0 * gj_ax  + amp2_1 * gj_ay  + amp2_2 * gj_az  + amp2_3 * gj_aw);
        float cb_l = gb1_l + sgn * gb2_l;

        // Flat branchless linear angular derivative selectors (eliminates nested branch trees!)
        const float s3 = 1.7320508075688772f;
        float tx = s3 * ux;
        float ty = s3 * uy;
        float tz = s3 * uz;

        float dux_l = (l == 0) ? 1.0f : 0.0f;
        dux_l = (l == 3) ? ty   : dux_l;
        dux_l = (l == 5) ? -ux  : dux_l;
        dux_l = (l == 6) ? tz   : dux_l;
        dux_l = (l == 7) ? tx   : dux_l;

        float duy_l = (l == 1) ? 1.0f : 0.0f;
        duy_l = (l == 3) ? tx   : duy_l;
        duy_l = (l == 4) ? tz   : duy_l;
        duy_l = (l == 5) ? -uy  : duy_l;
        duy_l = (l == 7) ? -ty  : duy_l;

        float duz_l = (l == 2) ? 1.0f : 0.0f;
        duz_l = (l == 4) ? ty          : duz_l;
        duz_l = (l == 5) ? (2.0f * uz) : duz_l;
        duz_l = (l == 6) ? tx          : duz_l;

        float gux = sum_8(cb_l * dux_l);
        float guy = sum_8(cb_l * duy_l);
        float guz = sum_8(cb_l * duz_l);

        // Distributed FP64 force accumulation across lanes l=0(fx), l=1(fy), l=2(fz)
        // Exact 0-ULP identical per-axis summation order because sum_8/shfl_8 are lane-uniform!
        float g_dot_u = gux * ux + guy * uy + guz * uz;
        float fx_f = g_r_comb * ux + (gux - g_dot_u * ux) * inv_r;
        float fy_f = g_r_comb * uy + (guy - g_dot_u * uy) * inv_r;
        float fz_f = g_r_comb * uz + (guz - g_dot_u * uz) * inv_r;
        float f_xy = (l == 0) ? fx_f : fy_f;
        float f_comp = (l == 2) ? fz_f : f_xy;
        if (l < 3 && valid) {
            acc_comp += static_cast<double>(f_comp);
        }
    }

    if (l < 3) {
        s_f64[grp][l] = acc_comp;
    }
    __syncthreads();

    if (tid == 0) {
        double fx_tot = 0.0, fy_tot = 0.0, fz_tot = 0.0;
        #pragma unroll 4
        for (int g = 0; g < GROUPS; ++g) {
            fx_tot += s_f64[g][0];
            fy_tot += s_f64[g][1];
            fz_tot += s_f64[g][2];
        }
        k3_write_forces_or_baoab<DO_BAOAB, IS_FINAL>(
            i, i64, xi, yi, zi, fx_tot, fy_tot, fz_tot,
            FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
            KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
            SUB_STEP, ADVANCE_STEPS, ACCUM_KE, CHECK_DISP, WRITE_FORCES
        );
    }
}

}  // namespace

// Parameter size: 5 ptrs (40 B) + 4 ints (16 B) = 56 B (0 padding)
#define DPA4C_DEFINE_K3_EFV_ENTRY(NAME, BLK_T, FAST_BOOL, V_BOOL)                  \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    __shared__ __align__(16) float s_freqs[16];                                                  \
    __shared__ __align__(16) float s_w1g[16 * 24];                                               \
    __shared__ __align__(16) float s_w1v[16 * 24];                                               \
    __shared__ __align__(16) float s_w2[24 * 8];                                                 \
    __shared__ __align__(16) float s_sc_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sc_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_gi[48];                                       \
    __shared__ __align__(16) double s_f64[BLK_T / 8][V_BOOL ? 12 : 4];                           \
    k3_edge_bwd_impl<BLK_T, FAST_BOOL, V_BOOL, false, false, false>(               \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        desc_ptr<const gfloat*>(DESC, DESC_FREQS),                                 \
        desc_ptr<const gfloat*>(DESC, DESC_W1G),                                   \
        desc_ptr<const gfloat*>(DESC, DESC_W1V),                                   \
        desc_ptr<const gfloat*>(DESC, DESC_W2),                                    \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        nullptr,                                                                   \
        FORCE_OUT,                                                                 \
        desc_ptr<gdouble*>(DESC, DESC_VIR_SOA),                                    \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        N, T_ACT, CAP, NS, 0, 0, 0, 0, 1,                                          \
        s_freqs, s_w1g, s_w1v, s_w2, s_sc_ij, s_sh_ij, s_sc_ji, s_sh_ji,           \
        s_gi, s_f64                                                                \
    );                                                                             \
}

// Parameter size: 17 ptrs (136 B) + 7 ints (28 B) = 164 B (0 padding)
#define DPA4C_DEFINE_K3_BAOAB_ENTRY(NAME, BLK_T, FAST_BOOL, F_BOOL)                \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    double* __restrict__ X_OUT,                                                    \
    const double* __restrict__ X_REF,                                              \
    double* __restrict__ VEL,                                                      \
    const double* __restrict__ MASS,                                               \
    const double* __restrict__ INV_MASS,                                           \
    const double* __restrict__ SQRT_INVM,                                          \
    const int64_t* __restrict__ PERM,                                              \
    double* __restrict__ KE_ACCUM,                                                 \
    const double* __restrict__ PARAMS,                                             \
    const int64_t* __restrict__ SEED_I64,                                          \
    int32_t* __restrict__ RNG_STEP,                                                \
    int32_t* __restrict__ FLAG,                                                    \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS,                                                                        \
    int32_t SUB_STEP,                                                              \
    int32_t ADVANCE_STEPS,                                                         \
    int32_t BAOAB_FLAGS                                                            \
) {                                                                                \
    __shared__ __align__(16) float s_freqs[16];                                                  \
    __shared__ __align__(16) float s_w1g[16 * 24];                                               \
    __shared__ __align__(16) float s_w1v[16 * 24];                                               \
    __shared__ __align__(16) float s_w2[24 * 8];                                                 \
    __shared__ __align__(16) float s_sc_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sc_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_gi[48];                                       \
    __shared__ __align__(16) double s_f64[BLK_T / 8][4];                                         \
    int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;                                  \
    int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;                                  \
    int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;                                  \
    k3_edge_bwd_impl<BLK_T, FAST_BOOL, false, true, F_BOOL, false>(                \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        desc_ptr<const gfloat*>(DESC, DESC_FREQS),                                 \
        desc_ptr<const gfloat*>(DESC, DESC_W1G),                                   \
        desc_ptr<const gfloat*>(DESC, DESC_W1V),                                   \
        desc_ptr<const gfloat*>(DESC, DESC_W2),                                    \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        nullptr,                                                                   \
        FORCE_OUT,                                                                 \
        nullptr,                                                                   \
        X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,                        \
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,                                \
        N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS,                                \
        accum_ke, check_disp, write_forces,                                        \
        s_freqs, s_w1g, s_w1v, s_w2, s_sc_ij, s_sh_ij, s_sc_ji, s_sh_ji,           \
        s_gi, s_f64                                                                \
    );                                                                             \
}

// P4 Cached-Jet K3 Entrypoints: omits s_freqs/s_w1g/s_w1v/s_w2 (-3,904 B static LMS!)
// Parameter size: EFV = 56 B, BAOAB = 164 B (0 padding)
#define DPA4C_DEFINE_K3_JET_EFV_ENTRY(NAME, BLK_T, V_BOOL)                         \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    __shared__ __align__(16) float s_sc_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sc_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_gi[48];                                       \
    __shared__ __align__(16) double s_f64[BLK_T / 8][V_BOOL ? 12 : 4];                           \
    k3_edge_bwd_impl<BLK_T, true, V_BOOL, false, false, true>(                     \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        nullptr, nullptr, nullptr, nullptr,                                        \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        desc_ptr<const gvec2*>(DESC, DESC_JET),                                    \
        FORCE_OUT,                                                                 \
        desc_ptr<gdouble*>(DESC, DESC_VIR_SOA),                                    \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        N, T_ACT, CAP, NS, 0, 0, 0, 0, 1,                                          \
        nullptr, nullptr, nullptr, nullptr, s_sc_ij, s_sh_ij, s_sc_ji, s_sh_ji,    \
        s_gi, s_f64                                                                \
    );                                                                             \
}

#define DPA4C_DEFINE_K3_JET_BAOAB_ENTRY(NAME, BLK_T, F_BOOL)                       \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    double* __restrict__ X_OUT,                                                    \
    const double* __restrict__ X_REF,                                              \
    double* __restrict__ VEL,                                                      \
    const double* __restrict__ MASS,                                               \
    const double* __restrict__ INV_MASS,                                           \
    const double* __restrict__ SQRT_INVM,                                          \
    const int64_t* __restrict__ PERM,                                              \
    double* __restrict__ KE_ACCUM,                                                 \
    const double* __restrict__ PARAMS,                                             \
    const int64_t* __restrict__ SEED_I64,                                          \
    int32_t* __restrict__ RNG_STEP,                                                \
    int32_t* __restrict__ FLAG,                                                    \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS,                                                                        \
    int32_t SUB_STEP,                                                              \
    int32_t ADVANCE_STEPS,                                                         \
    int32_t BAOAB_FLAGS                                                            \
) {                                                                                \
    __shared__ __align__(16) float s_sc_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ij[32 * 8];                                              \
    __shared__ __align__(16) float s_sc_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_sh_ji[32 * 8];                                              \
    __shared__ __align__(16) float s_gi[48];                                       \
    __shared__ __align__(16) double s_f64[BLK_T / 8][4];                                         \
    int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;                                  \
    int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;                                  \
    int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;                                  \
    k3_edge_bwd_impl<BLK_T, true, false, true, F_BOOL, true>(                      \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        nullptr, nullptr, nullptr, nullptr,                                        \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        desc_ptr<const gvec2*>(DESC, DESC_JET),                                    \
        FORCE_OUT,                                                                 \
        nullptr,                                                                   \
        X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,                        \
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,                                \
        N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS,                                \
        accum_ke, check_disp, write_forces,                                        \
        nullptr, nullptr, nullptr, nullptr, s_sc_ij, s_sh_ij, s_sc_ji, s_sh_ji,    \
        s_gi, s_f64                                                                \
    );                                                                             \
}

// RC3 Staged-XYZ K3 Jet Entrypoints (bounded N<=16384, T_ACT<=8, CAP<=256, non-virial)
// Parameter size: EFV = 56 B, BAOAB = 164 B (0 padding)
#define DPA4C_DEFINE_K3_JET_FAST_EFV_ENTRY(NAME, BLK_T)                            \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    k3_jet_staged_bwd_impl<BLK_T, false, false>(                                   \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        desc_ptr<const gvec2*>(DESC, DESC_JET),                                    \
        FORCE_OUT,                                                                 \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        N, T_ACT, CAP, NS, 0, 0, 0, 0, 1                                           \
    );                                                                             \
}

#define DPA4C_DEFINE_K3_JET_FAST_BAOAB_ENTRY(NAME, BLK_T, F_BOOL)                  \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    double* __restrict__ X_OUT,                                                    \
    const double* __restrict__ X_REF,                                              \
    double* __restrict__ VEL,                                                      \
    const double* __restrict__ MASS,                                               \
    const double* __restrict__ INV_MASS,                                           \
    const double* __restrict__ SQRT_INVM,                                          \
    const int64_t* __restrict__ PERM,                                              \
    double* __restrict__ KE_ACCUM,                                                 \
    const double* __restrict__ PARAMS,                                             \
    const int64_t* __restrict__ SEED_I64,                                          \
    int32_t* __restrict__ RNG_STEP,                                                \
    int32_t* __restrict__ FLAG,                                                    \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS,                                                                        \
    int32_t SUB_STEP,                                                              \
    int32_t ADVANCE_STEPS,                                                         \
    int32_t BAOAB_FLAGS                                                            \
) {                                                                                \
    int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;                                  \
    int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;                                  \
    int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;                                  \
    k3_jet_staged_bwd_impl<BLK_T, true, F_BOOL>(                                   \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        desc_ptr<const gvec2*>(DESC, DESC_JET),                                    \
        FORCE_OUT,                                                                 \
        X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,                        \
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,                                \
        N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS,                                \
        accum_ke, check_disp, write_forces                                         \
    );                                                                             \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 4
DPA4C_DEFINE_K3_EFV_ENTRY(dpa4c_k3_efv_v0_b128, 128, true,  false)
DPA4C_DEFINE_K3_EFV_ENTRY(dpa4c_k3_efv_v1_b128, 128, true,  true)
DPA4C_DEFINE_K3_EFV_ENTRY(dpa4c_k3_efv_v0_b256, 256, true,  false)
DPA4C_DEFINE_K3_EFV_ENTRY(dpa4c_k3_efv_v1_b256, 256, true,  true)
DPA4C_DEFINE_K3_BAOAB_ENTRY(dpa4c_k3_baoab_f0_b128, 128, true,  false)
DPA4C_DEFINE_K3_BAOAB_ENTRY(dpa4c_k3_baoab_f1_b128, 128, true,  true)
DPA4C_DEFINE_K3_BAOAB_ENTRY(dpa4c_k3_baoab_f0_b256, 256, true,  false)
DPA4C_DEFINE_K3_BAOAB_ENTRY(dpa4c_k3_baoab_f1_b256, 256, true,  true)
DPA4C_DEFINE_K3_EFV_ENTRY(dpa4c_k3_efv_gen_v0_b128, 128, false, false)
DPA4C_DEFINE_K3_EFV_ENTRY(dpa4c_k3_efv_gen_v1_b128, 128, false, true)
DPA4C_DEFINE_K3_BAOAB_ENTRY(dpa4c_k3_baoab_gen_f0_b128, 128, false, false)
DPA4C_DEFINE_K3_BAOAB_ENTRY(dpa4c_k3_baoab_gen_f1_b128, 128, false, true)
#endif
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 5
DPA4C_DEFINE_K3_JET_EFV_ENTRY(dpa4c_k3_jet_efv_v0_b128, 128, false)
DPA4C_DEFINE_K3_JET_EFV_ENTRY(dpa4c_k3_jet_efv_v1_b128, 128, true)
DPA4C_DEFINE_K3_JET_EFV_ENTRY(dpa4c_k3_jet_efv_v0_b256, 256, false)
DPA4C_DEFINE_K3_JET_EFV_ENTRY(dpa4c_k3_jet_efv_v1_b256, 256, true)
DPA4C_DEFINE_K3_JET_BAOAB_ENTRY(dpa4c_k3_jet_baoab_f0_b128, 128, false)
DPA4C_DEFINE_K3_JET_BAOAB_ENTRY(dpa4c_k3_jet_baoab_f1_b128, 128, true)
DPA4C_DEFINE_K3_JET_BAOAB_ENTRY(dpa4c_k3_jet_baoab_f0_b256, 256, false)
DPA4C_DEFINE_K3_JET_BAOAB_ENTRY(dpa4c_k3_jet_baoab_f1_b256, 256, true)
DPA4C_DEFINE_K3_JET_FAST_EFV_ENTRY(dpa4c_k3_jet_fast_efv_v0_b128, 128)
DPA4C_DEFINE_K3_JET_FAST_EFV_ENTRY(dpa4c_k3_jet_fast_efv_v0_b256, 256)
DPA4C_DEFINE_K3_JET_FAST_BAOAB_ENTRY(dpa4c_k3_jet_fast_baoab_f0_b128, 128, false)
DPA4C_DEFINE_K3_JET_FAST_BAOAB_ENTRY(dpa4c_k3_jet_fast_baoab_f1_b128, 128, true)
DPA4C_DEFINE_K3_JET_FAST_BAOAB_ENTRY(dpa4c_k3_jet_fast_baoab_f0_b256, 256, false)
DPA4C_DEFINE_K3_JET_FAST_BAOAB_ENTRY(dpa4c_k3_jet_fast_baoab_f1_b256, 256, true)
#endif
#undef DPA4C_DEFINE_K3_EFV_ENTRY
#undef DPA4C_DEFINE_K3_BAOAB_ENTRY
#undef DPA4C_DEFINE_K3_JET_EFV_ENTRY
#undef DPA4C_DEFINE_K3_JET_BAOAB_ENTRY
#undef DPA4C_DEFINE_K3_JET_FAST_EFV_ENTRY
#undef DPA4C_DEFINE_K3_JET_FAST_BAOAB_ENTRY

namespace {

// ===========================================================================
// Wave 3 1-Thread-Per-Edge (1TE) K3 Jet Core (Bounded N<=16384, T_ACT<=8, CAP<=256)
//   - 32 edges/Wave32, 0 intra-edge shuffles, 14.75 ops/edge (6.1x fewer than 8-lane!),
//     8x fewer SFU ops, 1,280-1,616 B LMS, strict 3-arg Wave32 FP64 reduction.
//   - Coalesced SoA (`AOS_JET=false`): `JET_V2[row*8 + c*CAP + e]` (256 B/wave!).
//   - AoS A/B mode (`AOS_JET=true`): `JET_V2[(row+e)*8 + c]`.
// ===========================================================================
template <int BLK_T, bool DO_BAOAB, bool IS_FINAL, bool DO_VIRIAL, bool AOS_JET>
__device__ __forceinline__ void k3_jet_1te_core(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const gint32* __restrict__ ACT_NBR,
    const gint32* __restrict__ ACT_CNT,
    const double* __restrict__ SHIFTS,
    const gfloat* __restrict__ SCALE8,
    const gfloat* __restrict__ SHIFT8,
    const gfloat* __restrict__ G_RED,
    const gvec2* __restrict__ JET_V2,
    double* __restrict__ FORCE_OUT,
    gdouble* __restrict__ VIR_SOA,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS,
    int32_t SUB_STEP,
    int32_t ADVANCE_STEPS,
    int ACCUM_KE,
    int CHECK_DISP,
    int WRITE_FORCES
) {
    constexpr int GROUPS = BLK_T / 32;

    int i = blockIdx.x;
    if (i >= N) return;
    int tid = threadIdx.x;
    int64_t i64 = static_cast<int64_t>(i);
    int row = i * CAP;  // Guaranteed <= 16383 * 256 = 4,194,048 (signed int32 safe)

    __shared__ __align__(16) float s_sc_ij[64];
    __shared__ __align__(16) float s_sh_ij[64];
    __shared__ __align__(16) float s_sc_ji[64];
    __shared__ __align__(16) float s_sh_ji[64];
    __shared__ __align__(16) float s_gi[48];
    __shared__ __align__(16) double s_f64[GROUPS][4];
    __shared__ __align__(16) double s_vw[DO_VIRIAL ? GROUPS : 1][10];

    int ti_raw = ATYPE[i];
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;

    if (tid < 48) s_gi[tid] = G_RED[i64 * 48 + tid];
    {
        int n_pair = T_ACT * 8;  // T_ACT <= 8 => n_pair <= 64 <= BLK_T
        int row_off = ti * n_pair;
        if (tid < n_pair) {
            s_sc_ij[tid] = SCALE8[row_off + tid];
            s_sh_ij[tid] = SHIFT8[row_off + tid];
            int tj_c = tid >> 3;
            int lc = tid & 7;
            int col_off = (tj_c * T_ACT + ti) * 8 + lc;
            s_sc_ji[tid] = SCALE8[col_off];
            s_sh_ji[tid] = SHIFT8[col_off];
        }
    }

    double xi = X_IN[i64 * 3 + 0];
    double yi = X_IN[i64 * 3 + 1];
    double zi = X_IN[i64 * 3 + 2];
    int act_raw = ACT_CNT[i];
    int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);

    __syncthreads();

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw[9] = {};

    #pragma unroll 1
    for (int base = 0; base < act_cnt; base += BLK_T) {
        if (base + (tid & ~31) >= act_cnt) break;  // warp-uniform early exit
        int e = base + tid;
        if (e >= act_cnt) continue;
        uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
        int j = static_cast<int>((ap >> 10) & 16383u);
        int sid = static_cast<int>(ap & 1023u);
        int tj = static_cast<int>(ap >> 24);
        if (j >= N || sid >= NS) continue;
        if (tj >= T_ACT) tj = 0;

        double d0 = (X_IN[3 * j + 0] - xi) + SHIFTS[3 * sid + 0];
        double d1 = (X_IN[3 * j + 1] - yi) + SHIFTS[3 * sid + 1];
        double d2 = (X_IN[3 * j + 2] - zi) + SHIFTS[3 * sid + 2];
        float dx = static_cast<float>(d0);
        float dy = static_cast<float>(d1);
        float dz = static_cast<float>(d2);
        float q = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
        float r = sqrtf(q);
        float inv = 1.0f / r;
        float x = dx * inv;
        float y = dy * inv;
        float z = dz * inv;
        float u = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - u;
        float u2 = u * u;
        float u3 = u2 * u;
        float u4 = u2 * u2;
        float xx2 = xx * xx;
        float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
        float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j);
        const gvec2* jp = JET_V2 + (row * 8 + e);
        const gvec4* j4 = reinterpret_cast<const gvec4*>(JET_V2) + (row + e) * 4;
        int col = 8 * tj;
        float raw1[4], raw2[4], amp1[4], amp2[4], dr[4];
        if constexpr (AOS_JET) {
            fvec4 q0 = j4[0];
            fvec4 q1 = j4[1];
            float rx[4] = {q0.x, q0.z, q1.x, q1.z};
            float ry[4] = {q0.y, q0.w, q1.y, q1.w};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s1c = s_sc_ij[col + c];
                float s2c = s_sc_ji[col + c];
                raw1[c] = fmaf(rx[c], s1c, s_sh_ij[col + c]);
                raw2[c] = fmaf(rx[c], s2c, s_sh_ji[col + c]);
                amp1[c] = env * raw1[c];
                amp2[c] = env * raw2[c];
                dr[c] = ry[c];
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                fvec2 a = jp[c * CAP];
                float s1c = s_sc_ij[col + c];
                float s2c = s_sc_ji[col + c];
                raw1[c] = fmaf(a.x, s1c, s_sh_ij[col + c]);
                raw2[c] = fmaf(a.x, s2c, s_sh_ji[col + c]);
                amp1[c] = env * raw1[c];
                amp2[c] = env * raw2[c];
                dr[c] = a.y;
            }
        }

        float hi[4] = {}, hj[4] = {};
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        const float sq3 = 1.7320508075688772f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            if (l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
            float h = harmonic_lane(l, x, y, z);
            float sign = (l < 3) ? -1.0f : 1.0f;
            fvec4 vi = *reinterpret_cast<const fvec4*>(s_gi + 4 * l);
            fvec4 vj = gj[l];
            float bi = 0.0f, bj = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                hi[c] = fmaf(h, vi[c], hi[c]);
                hj[c] = fmaf(h * sign, vj[c], hj[c]);
                bi = fmaf(amp1[c], vi[c], bi);
                bj = fmaf(amp2[c], vj[c], bj);
            }
            float cb = env * bi + sign * (env * bj);
            if (l == 0) gx = cb;
            if (l == 1) gy = cb;
            if (l == 2) gz = cb;
            if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
            if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
            if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
            if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
            if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
        }

        asm volatile("" ::: "memory");
        float gr = 0.0f, ge = 0.0f, ang1 = 0.0f, ang2 = 0.0f;
        fvec4 js = gj[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float ai = fmaf(env, hi[c], s_gi[32 + c]);
            float aj = fmaf(env, hj[c], js[c]);
            float s1c = s_sc_ij[col + c];
            float s2c = s_sc_ji[col + c];
            gr = fmaf(env * (ai * s1c + aj * s2c), dr[c], gr);
            ge += ai * raw1[c] + aj * raw2[c];
            ang1 = fmaf(amp1[c], hi[c], ang1);
            ang2 = fmaf(amp2[c], hj[c], ang2);
        }

        js = gj[9];
        if constexpr (AOS_JET) {
            asm volatile("" ::: "memory");
            fvec4 q2 = j4[2];
            fvec4 q3 = j4[3];
            float rx[4] = {q2.x, q2.z, q3.x, q3.z};
            float ry[4] = {q2.y, q2.w, q3.y, q3.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = 4 + k;
                float si = s_sc_ij[col + c];
                float sj = s_sc_ji[col + c];
                float ri = fmaf(rx[k], si, s_sh_ij[col + c]);
                float rj = fmaf(rx[k], sj, s_sh_ji[col + c]);
                float ai = s_gi[32 + c];
                float aj = js[k];
                gr = fmaf(env * (ai * si + aj * sj), ry[k], gr);
                ge += ai * ri + aj * rj;
            }
        } else {
            #pragma unroll
            for (int c = 4; c < 8; ++c) {
                if (c == 6) asm volatile("" ::: "memory");
                fvec2 a = jp[c * CAP];
                float si = s_sc_ij[col + c];
                float sj = s_sc_ji[col + c];
                float ri = fmaf(a.x, si, s_sh_ij[col + c]);
                float rj = fmaf(a.x, sj, s_sh_ji[col + c]);
                float ai = s_gi[32 + c];
                float aj = js[c - 4];
                gr = fmaf(env * (ai * si + aj * sj), a.y, gr);
                ge += ai * ri + aj * rj;
            }
        }

        fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j + 40);
        float gt = 2.0f * env * (s_gi[40] + jd.x) + 4.0f * (env * env * env) * (s_gi[41] + jd.y) + ge + (ang1 + ang2);
        float gc = fmaf(gt, de, gr);
        float dot = gx * x + gy * y + gz * z;
        double f0 = static_cast<double>(gc * x + (gx - dot * x) * inv);
        double f1 = static_cast<double>(gc * y + (gy - dot * y) * inv);
        double f2 = static_cast<double>(gc * z + (gz - dot * z) * inv);
        ax += f0;
        ay += f1;
        az += f2;
        if constexpr (DO_VIRIAL) {
            vw[0] += d0 * f0;
            vw[1] += d0 * f1;
            vw[2] += d0 * f2;
            vw[3] += d1 * f0;
            vw[4] += d1 * f1;
            vw[5] += d1 * f2;
            vw[6] += d2 * f0;
            vw[7] += d2 * f1;
            vw[8] += d2 * f2;
        }
    }

    // Skip expensive FP64 shuffle reductions in wholly empty waves (every wave still reaches __syncthreads)
    int w_id = tid >> 5;
    if ((tid & ~31) < act_cnt) {
        ax = wsum64_3arg(ax);
        ay = wsum64_3arg(ay);
        az = wsum64_3arg(az);
        if ((tid & 31) == 0) {
            s_f64[w_id][0] = ax;
            s_f64[w_id][1] = ay;
            s_f64[w_id][2] = az;
        }
        if constexpr (DO_VIRIAL) {
            #pragma unroll
            for (int a = 0; a < 9; ++a) {
                double v = wsum64_3arg(vw[a]);
                if ((tid & 31) == 0) s_vw[w_id][a] = v;
            }
        }
    } else if ((tid & 31) == 0) {
        s_f64[w_id][0] = 0.0;
        s_f64[w_id][1] = 0.0;
        s_f64[w_id][2] = 0.0;
        if constexpr (DO_VIRIAL) {
            #pragma unroll
            for (int a = 0; a < 9; ++a) s_vw[w_id][a] = 0.0;
        }
    }
    __syncthreads();

    if constexpr (DO_VIRIAL) {
        if (tid < 9) {
            double q = 0.0;
            #pragma unroll
            for (int w = 0; w < GROUPS; ++w) q += s_vw[w][tid];
            VIR_SOA[static_cast<int64_t>(tid) * N + i64] = -0.5 * q;
        }
    }
    if (tid == 0) {
        double fx_tot = 0.0, fy_tot = 0.0, fz_tot = 0.0;
        #pragma unroll 4
        for (int g = 0; g < GROUPS; ++g) {
            fx_tot += s_f64[g][0];
            fy_tot += s_f64[g][1];
            fz_tot += s_f64[g][2];
        }
        k3_write_forces_or_baoab<DO_BAOAB, IS_FINAL>(
            i, i64, xi, yi, zi, fx_tot, fy_tot, fz_tot,
            FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
            KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
            SUB_STEP, ADVANCE_STEPS, ACCUM_KE, CHECK_DISP, WRITE_FORCES
        );
    }
}

}  // namespace

#define DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(NAME, BLK_T, VIR_BOOL, AOS_BOOL)         \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS                                                                         \
) {                                                                                \
    k3_jet_1te_core<BLK_T, false, false, VIR_BOOL, AOS_BOOL>(                      \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        desc_ptr<const gvec2*>(DESC, DESC_JET),                                    \
        FORCE_OUT,                                                                 \
        VIR_BOOL ? desc_ptr<gdouble*>(DESC, DESC_VIR_SOA) : nullptr,               \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                      \
        N, T_ACT, CAP, NS, 0, 0, 0, 0, 1                                           \
    );                                                                             \
}

#define DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(NAME, BLK_T, F_BOOL, AOS_BOOL)         \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    double* __restrict__ X_OUT,                                                    \
    const double* __restrict__ X_REF,                                              \
    double* __restrict__ VEL,                                                      \
    const double* __restrict__ MASS,                                               \
    const double* __restrict__ INV_MASS,                                           \
    const double* __restrict__ SQRT_INVM,                                          \
    const int64_t* __restrict__ PERM,                                              \
    double* __restrict__ KE_ACCUM,                                                 \
    const double* __restrict__ PARAMS,                                             \
    const int64_t* __restrict__ SEED_I64,                                          \
    int32_t* __restrict__ RNG_STEP,                                                \
    int32_t* __restrict__ FLAG,                                                    \
    int N,                                                                         \
    int T_ACT,                                                                     \
    int CAP,                                                                       \
    int NS,                                                                        \
    int32_t SUB_STEP,                                                              \
    int32_t ADVANCE_STEPS,                                                         \
    int32_t BAOAB_FLAGS                                                            \
) {                                                                                \
    int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;                                  \
    int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;                                  \
    int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;                                  \
    k3_jet_1te_core<BLK_T, true, F_BOOL, false, AOS_BOOL>(                         \
        X_IN, ATYPE,                                                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_NBR),                               \
        desc_ptr<const gint32*>(DESC, DESC_ACT_CNT),                               \
        SHIFTS,                                                                    \
        desc_ptr<const gfloat*>(DESC, DESC_SCALE8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_SHIFT8),                                \
        desc_ptr<const gfloat*>(DESC, DESC_G_RED),                                 \
        desc_ptr<const gvec2*>(DESC, DESC_JET),                                    \
        FORCE_OUT, nullptr,                                                        \
        X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,                        \
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,                                \
        N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS,                                \
        accum_ke, check_disp, write_forces                                         \
    );                                                                             \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 6
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v0_b64,      64,  false, false)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v1_b64,      64,  true,  false)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v0_b96,      96,  false, false)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v1_b96,      96,  true,  false)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v0_b128,     128, false, false)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v1_b128,     128, true,  false)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f0_b64,  64,  false, false)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f1_b64,  64,  true,  false)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f0_b96,  96,  false, false)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f1_b96,  96,  true,  false)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f0_b128, 128, false, false)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f1_b128, 128, true,  false)
#endif
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 7
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v0_b64_aos,      64,  false, true)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v1_b64_aos,      64,  true,  true)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v0_b96_aos,      96,  false, true)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v1_b96_aos,      96,  true,  true)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v0_b128_aos,     128, false, true)
DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY(dpa4c_k3_jet_1te_efv_v1_b128_aos,     128, true,  true)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f0_b64_aos,  64,  false, true)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f1_b64_aos,  64,  true,  true)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f0_b96_aos,  96,  false, true)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f1_b96_aos,  96,  true,  true)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f0_b128_aos, 128, false, true)
DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY(dpa4c_k3_jet_1te_baoab_f1_b128_aos, 128, true,  true)
#endif
#undef DPA4C_DEFINE_K3_JET_1TE_EFV_ENTRY
#undef DPA4C_DEFINE_K3_JET_1TE_BAOAB_ENTRY

// ===========================================================================
// Wave 5: Zero-JET 2-Zone Radial Cubic Hermite Spline Family (512 coarse + 1024 fine [0,1), 128 B/bin)
//   - Eliminates 100% of radial Bessel+SwiGLU MLP FLOPs AND 100% of JET HBM traffic!
//   - Coarse bins [0..511]: [0, 6.0] A, h = 6/512 (only bins 128..511 = 48 KiB hot in L1 for r >= 1.5 A).
//   - Fine bins [512..1535]: [0, 1.0) A, h_f = 1/1024 = 2^-10 (exact binary float, cold branch).
//   - Physical displacement coordinate s = r - r_i in [0, h] with exact FP32 knot fix.
//   - 21 zero-spill kernels:
//       * K1_SPLINE_1TE b{64,96,128} (3): 26-acc early-fold, 43-shfl reduce-scatter, 1 barrier
//       * K1_SPLINE_1TE_B128_X4      (1): 4 atoms/CTA, 1 warp/atom, 0 CTA barriers, 2,064 B LMS
//       * K12_SPLINE_SN6 b192 e{0,1} (2): 2-launch S-tier, 2,224/2,608 B union LMS
//       * K12_SPLINE_W2 b64 e{0,1}   (2): 2-launch M-tier, 2 atoms/CTA, 2,352 B LMS
//       * K3_SPLINE_1TE {efv_v0,efv_v1,baoab_f0,baoab_f1} b{64,96,128} (12): direct contraction
//       * K3_SPLINE_1TE_BAOAB_F0_B128_X4 (1): 4 atoms/CTA, 4-lane amortized Philox+BoxMuller
// ===========================================================================
namespace {

constexpr int   SPLINE_M        = 512;
constexpr int   SPLINE_FINE_M   = 1024;
constexpr float SPLINE_H        = 6.0f / 512.0f;
constexpr float SPLINE_INV_H    = 512.0f / 6.0f;
constexpr float SPLINE_FINE_H   = 1.0f / 1024.0f;
constexpr float SPLINE_FINE_INV = 1024.0f;

__device__ __forceinline__ int spline_bin_and_s(float r, float& s_out) {
    float rtab = fminf(fmaxf(r, 0.0f), 6.0f);
    if (__builtin_expect(rtab < 1.0f, 0)) {
        int b = static_cast<int>(rtab * SPLINE_FINE_INV);
        if (b < 0) b = 0;
        if (b > (SPLINE_FINE_M - 1)) b = SPLINE_FINE_M - 1;
        float sf = fmaf(-static_cast<float>(b), SPLINE_FINE_H, rtab);
        int pf = (sf < 0.0f) ? 1 : 0;
        b -= pf;
        if (b < 0) b = 0;
        sf += pf ? SPLINE_FINE_H : 0.0f;
        s_out = sf;
        return SPLINE_M + b;
    }
    int bin = static_cast<int>(rtab * SPLINE_INV_H);
    if (bin > (SPLINE_M - 1)) bin = SPLINE_M - 1;
    float s = fmaf(-static_cast<float>(bin), SPLINE_H, rtab);
    int prev = (s < 0.0f) ? 1 : 0;
    bin -= prev;
    if (bin < 0) bin = 0;
    s += prev ? SPLINE_H : 0.0f;
    s_out = s;
    return bin;
}

template <int M>
__device__ __forceinline__ float fold_pair_xor(float a, float b, int lane) {
    bool hi = (lane & M) != 0;
    float keep = hi ? b : a;
    float send = hi ? a : b;
    return keep + __shfl_xor_sync(0xffffffffu, send, M);
}

template <int W>
struct __align__(16) K1SplineLms {
    float sc[64];
    float sh[64];
    int counts[8];
    float partial[W][48];
};

struct __align__(16) K2Sn6SplineLms {
    float s_a1[16];
    float s_a2[16];
    float s_wp2[8];
    float s_feat[64];
    float s_act_a[96];
    float s_act_b[96];
    float s_m[32];
    float s_m0[8];
    float s_vt[32];
    float s_pq[12];
    float s_u[24];
    float s_other[96];
    __align__(16) double s_ew[4];
};

template <int BLK_T, bool WRITE_SMEM_RED>
__device__ __forceinline__ void k1_spline_1te_core(
    int i,
    int& ti_out,
    int64_t row,
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N,
    int T_ACT,
    int CAP,
    int NS,
    K1SplineLms<BLK_T / 32>& lms,
    float* red_smem
) {
    constexpr int W = BLK_T / 32;
    constexpr int MAX_TILES_W = (256 + BLK_T - 1) / BLK_T;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    bool odd = (lane & 1) != 0;

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    gint32*       __restrict__ ACT_NBR    = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32*       __restrict__ ACT_CNT    = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gfloat*       __restrict__ RED        = desc_ptr<gfloat*>(DESC, DESC_RED);

    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    if (!ti_ok && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    ti_out = ti;

    int film_len = 8 * T_ACT;
    for (int k = tid; k < film_len; k += BLK_T) {
        int idx = (ti * T_ACT) * 8 + k;
        lms.sc[k] = SCALE8[idx];
        lms.sh[k] = SHIFT8[idx];
    }
    if (tid < 8) lms.counts[tid] = 0;
    __syncthreads();

    double xi = X[3 * static_cast<int64_t>(i) + 0];
    double yi = X[3 * static_cast<int64_t>(i) + 1];
    double zi = X[3 * static_cast<int64_t>(i) + 2];
    int cnt_raw = CNT[i];
    if ((cnt_raw < 0 || cnt_raw > CAP) && tid == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);
    int ntiles = (cnt + 31) >> 5;

    float acc_ang[16] = {};
    float acc_sc[8]   = {};
    float acc_d0 = 0.0f, acc_dp = 0.0f;

    uint32_t saved_ap[MAX_TILES_W];
    uint32_t saved_mask[MAX_TILES_W];
    #pragma unroll
    for (int u = 0; u < MAX_TILES_W; ++u) {
        saved_ap[u] = 0u;
        saved_mask[u] = 0u;
    }

    #pragma unroll
    for (int u = 0; u < MAX_TILES_W; ++u) {
        int tile = warp + u * W;
        if (tile >= ntiles) break;
        int p = tile * 32 + lane;
        bool keep = false;
        uint32_t ap = 0u;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            if (idx_ok) {
                double d0 = (X[3 * static_cast<int64_t>(j) + 0] - xi) + SHIFTS[3 * static_cast<int64_t>(sid) + 0];
                double d1 = (X[3 * static_cast<int64_t>(j) + 1] - yi) + SHIFTS[3 * static_cast<int64_t>(sid) + 1];
                double d2 = (X[3 * static_cast<int64_t>(j) + 2] - zi) + SHIFTS[3 * static_cast<int64_t>(sid) + 2];
                double r2_64 = d0 * d0 + d1 * d1 + d2 * d2;
                if (r2_64 > 0.0 && r2_64 <= 36.0) {
                    keep = true;
                    dx = static_cast<float>(d0);
                    dy = static_cast<float>(d1);
                    dz = static_cast<float>(d2);
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    tj = tj_ok ? tj_raw : 0;
                    ap = (static_cast<uint32_t>(tj) << 24)
                       | (static_cast<uint32_t>(j) << 10)
                       | static_cast<uint32_t>(sid);
                }
            } else if (ERR_FLAG != nullptr) {
                atomicMax(ERR_FLAG, 3);
            }
        }
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        saved_ap[u] = ap;
        saved_mask[u] = mask;
        if (lane == 0) lms.counts[tile] = __popc(mask);
        if (mask == 0u) continue;

        float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (keep) {
            float q = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
            float r = sqrtf(q);
            float inv = 1.0f / r;
            x = dx * inv; y = dy * inv; z = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc;
            float u4 = u2 * u2;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float e2 = env * env;
            acc_d0 += e2;
            acc_dp += e2 * e2;

            float s;
            int bin = spline_bin_and_s(r, s);
            const gvec4* sp = SPLINE_TAB + bin * 8;
            int col = tj * 8;
            {
                fvec4 q0 = sp[0]; fvec4 q1 = sp[1];
                float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
                float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
                float a0 = env * fmaf(r0, lms.sc[col + 0], lms.sh[col + 0]);
                float a1 = env * fmaf(r1, lms.sc[col + 1], lms.sh[col + 1]);
                acc_sc[0] += a0; acc_sc[1] += a1;
                ae0 = a0 * env; ae1 = a1 * env;
            }
            {
                fvec4 q2 = sp[2]; fvec4 q3 = sp[3];
                float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
                float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
                float a2 = env * fmaf(r2, lms.sc[col + 2], lms.sh[col + 2]);
                float a3 = env * fmaf(r3, lms.sc[col + 3], lms.sh[col + 3]);
                acc_sc[2] += a2; acc_sc[3] += a3;
                ae2 = a2 * env; ae3 = a3 * env;
            }
            {
                fvec4 q4 = sp[4]; fvec4 q5 = sp[5];
                float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
                float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
                acc_sc[4] += env * fmaf(r4, lms.sc[col + 4], lms.sh[col + 4]);
                acc_sc[5] += env * fmaf(r5, lms.sc[col + 5], lms.sh[col + 5]);
            }
            {
                fvec4 q6 = sp[6]; fvec4 q7 = sp[7];
                float r6 = fmaf(fmaf(fmaf(q6.w, s, q6.z), s, q6.y), s, q6.x);
                float r7 = fmaf(fmaf(fmaf(q7.w, s, q7.z), s, q7.y), s, q7.x);
                acc_sc[6] += env * fmaf(r6, lms.sc[col + 6], lms.sh[col + 6]);
                acc_sc[7] += env * fmaf(r7, lms.sc[col + 7], lms.sh[col + 7]);
            }
        }

        float own0 = odd ? ae1 : ae0;
        float tx0  = odd ? ae0 : ae1;
        float own1 = odd ? ae3 : ae2;
        float tx1  = odd ? ae2 : ae3;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float h = harmonic_lane(l, x, y, z);
            acc_ang[2 * l + 0] += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
            acc_ang[2 * l + 1] += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
        }
    }

    float a8[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) a8[l] = fold_pair_xor<2>(acc_ang[2 * l + 0], acc_ang[2 * l + 1], lane);
    float a4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) a4[k] = fold_pair_xor<4>(a8[2 * k + 0], a8[2 * k + 1], lane);
    float a2[2];
    a2[0] = fold_pair_xor<8>(a4[0], a4[1], lane);
    a2[1] = fold_pair_xor<8>(a4[2], a4[3], lane);
    lms.partial[warp][lane] = fold_pair_xor<16>(a2[0], a2[1], lane);

    float s4[4];
    s4[0] = fold_pair_xor<1>(acc_sc[0], acc_sc[1], lane);
    s4[1] = fold_pair_xor<1>(acc_sc[2], acc_sc[3], lane);
    s4[2] = fold_pair_xor<1>(acc_sc[4], acc_sc[5], lane);
    s4[3] = fold_pair_xor<1>(acc_sc[6], acc_sc[7], lane);
    float s2[2];
    s2[0] = fold_pair_xor<2>(s4[0], s4[1], lane);
    s2[1] = fold_pair_xor<2>(s4[2], s4[3], lane);
    float s1 = fold_pair_xor<4>(s2[0], s2[1], lane);
    float d1 = fold_pair_xor<1>(acc_d0, acc_dp, lane);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 4);
    float sd = fold_pair_xor<8>(s1, d1, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 10) lms.partial[warp][32 + lane] = sd;

    __syncthreads();

    uint32_t lane_below = (lane == 0) ? 0u : ((1u << lane) - 1u);
    #pragma unroll
    for (int u = 0; u < MAX_TILES_W; ++u) {
        int tile = warp + u * W;
        if (tile >= ntiles) break;
        uint32_t mask = saved_mask[u];
        if ((mask >> lane) & 1u) {
            int prefix = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tile) prefix += lms.counts[k];
            }
            int dst = prefix + __popc(mask & lane_below);
            ACT_NBR[row + dst] = static_cast<int32_t>(saved_ap[u]);
        }
    }

    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += lms.counts[k];
        ACT_CNT[i] = tot;
    }

    if (tid < 42) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < W; ++w) val += lms.partial[w][tid];
        if constexpr (WRITE_SMEM_RED) red_smem[tid] = val;
        else RED[static_cast<int64_t>(i) * 48 + tid] = val;
    } else if (tid < 48) {
        if constexpr (WRITE_SMEM_RED) red_smem[tid] = 0.0f;
        else RED[static_cast<int64_t>(i) * 48 + tid] = 0.0f;
    }
}

template <typename RedPtrT>
__device__ __forceinline__ void k1_spline_single_wave(
    int i, int ti, int64_t row,
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N, int T_ACT, int CAP, int NS,
    int lane,
    float* s_sc, float* s_sh, RedPtrT red_out
) {
    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    gint32*       __restrict__ ACT_NBR    = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32*       __restrict__ ACT_CNT    = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);

    int film_len = 8 * T_ACT;
    for (int k = lane; k < film_len; k += 32) {
        int idx = (ti * T_ACT) * 8 + k;
        s_sc[k] = SCALE8[idx];
        s_sh[k] = SHIFT8[idx];
    }
    __syncwarp(0xffffffffu);

    double xi = X[3 * static_cast<int64_t>(i) + 0];
    double yi = X[3 * static_cast<int64_t>(i) + 1];
    double zi = X[3 * static_cast<int64_t>(i) + 2];
    int cnt_raw = CNT[i];
    if ((cnt_raw < 0 || cnt_raw > CAP) && lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);

    bool odd = (lane & 1) != 0;
    float acc_ang[16] = {};
    float acc_sc[8] = {};
    float acc_d0 = 0.0f, acc_dp = 0.0f;
    int act_off = 0;
    uint32_t lane_below = (lane == 0) ? 0u : ((1u << lane) - 1u);

    #pragma unroll 1
    for (int base = 0; base < cnt; base += 32) {
        int p = base + lane;
        bool keep = false;
        uint32_t ap = 0u;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            if (idx_ok) {
                double d0 = (X[3 * static_cast<int64_t>(j) + 0] - xi) + SHIFTS[3 * static_cast<int64_t>(sid) + 0];
                double d1 = (X[3 * static_cast<int64_t>(j) + 1] - yi) + SHIFTS[3 * static_cast<int64_t>(sid) + 1];
                double d2 = (X[3 * static_cast<int64_t>(j) + 2] - zi) + SHIFTS[3 * static_cast<int64_t>(sid) + 2];
                double r2_64 = d0 * d0 + d1 * d1 + d2 * d2;
                if (r2_64 > 0.0 && r2_64 <= 36.0) {
                    keep = true;
                    dx = static_cast<float>(d0);
                    dy = static_cast<float>(d1);
                    dz = static_cast<float>(d2);
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    tj = tj_ok ? tj_raw : 0;
                    ap = (static_cast<uint32_t>(tj) << 24)
                       | (static_cast<uint32_t>(j) << 10)
                       | static_cast<uint32_t>(sid);
                }
            } else if (ERR_FLAG != nullptr) {
                atomicMax(ERR_FLAG, 3);
            }
        }
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            ACT_NBR[row + act_off + __popc(mask & lane_below)] = static_cast<int32_t>(ap);
        }
        act_off += __popc(mask);
        if (mask == 0u) continue;

        float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (keep) {
            float q = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
            float r = sqrtf(q);
            float inv = 1.0f / r;
            x = dx * inv; y = dy * inv; z = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc;
            float u4 = u2 * u2;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float e2 = env * env;
            acc_d0 += e2; acc_dp += e2 * e2;

            float s;
            int bin = spline_bin_and_s(r, s);
            const gvec4* sp = SPLINE_TAB + bin * 8;
            int col = tj * 8;
            {
                fvec4 q0 = sp[0]; fvec4 q1 = sp[1];
                float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
                float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
                float a0 = env * fmaf(r0, s_sc[col + 0], s_sh[col + 0]);
                float a1 = env * fmaf(r1, s_sc[col + 1], s_sh[col + 1]);
                acc_sc[0] += a0; acc_sc[1] += a1; ae0 = a0 * env; ae1 = a1 * env;
            }
            {
                fvec4 q2 = sp[2]; fvec4 q3 = sp[3];
                float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
                float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
                float a2 = env * fmaf(r2, s_sc[col + 2], s_sh[col + 2]);
                float a3 = env * fmaf(r3, s_sc[col + 3], s_sh[col + 3]);
                acc_sc[2] += a2; acc_sc[3] += a3; ae2 = a2 * env; ae3 = a3 * env;
            }
            {
                fvec4 q4 = sp[4]; fvec4 q5 = sp[5];
                float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
                float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
                acc_sc[4] += env * fmaf(r4, s_sc[col + 4], s_sh[col + 4]);
                acc_sc[5] += env * fmaf(r5, s_sc[col + 5], s_sh[col + 5]);
            }
            {
                fvec4 q6 = sp[6]; fvec4 q7 = sp[7];
                float r6 = fmaf(fmaf(fmaf(q6.w, s, q6.z), s, q6.y), s, q6.x);
                float r7 = fmaf(fmaf(fmaf(q7.w, s, q7.z), s, q7.y), s, q7.x);
                acc_sc[6] += env * fmaf(r6, s_sc[col + 6], s_sh[col + 6]);
                acc_sc[7] += env * fmaf(r7, s_sc[col + 7], s_sh[col + 7]);
            }
        }
        float own0 = odd ? ae1 : ae0; float tx0 = odd ? ae0 : ae1;
        float own1 = odd ? ae3 : ae2; float tx1 = odd ? ae2 : ae3;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float h = harmonic_lane(l, x, y, z);
            acc_ang[2 * l + 0] += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
            acc_ang[2 * l + 1] += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
        }
    }
    if (lane == 0) ACT_CNT[i] = act_off;

    float a8[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) a8[l] = fold_pair_xor<2>(acc_ang[2 * l + 0], acc_ang[2 * l + 1], lane);
    float a4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) a4[k] = fold_pair_xor<4>(a8[2 * k + 0], a8[2 * k + 1], lane);
    float a2[2];
    a2[0] = fold_pair_xor<8>(a4[0], a4[1], lane);
    a2[1] = fold_pair_xor<8>(a4[2], a4[3], lane);
    red_out[lane] = fold_pair_xor<16>(a2[0], a2[1], lane);

    float s4[4];
    s4[0] = fold_pair_xor<1>(acc_sc[0], acc_sc[1], lane);
    s4[1] = fold_pair_xor<1>(acc_sc[2], acc_sc[3], lane);
    s4[2] = fold_pair_xor<1>(acc_sc[4], acc_sc[5], lane);
    s4[3] = fold_pair_xor<1>(acc_sc[6], acc_sc[7], lane);
    float s2[2];
    s2[0] = fold_pair_xor<2>(s4[0], s4[1], lane);
    s2[1] = fold_pair_xor<2>(s4[2], s4[3], lane);
    float s1 = fold_pair_xor<4>(s2[0], s2[1], lane);
    float d1 = fold_pair_xor<1>(acc_d0, acc_dp, lane);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 4);
    float sd = fold_pair_xor<8>(s1, d1, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 10) red_out[32 + lane] = sd;
    else if (lane < 16) red_out[32 + lane] = 0.0f;
    __syncwarp(0xffffffffu);
}

template <int W, bool COMPUTE_ENERGY>
__device__ __forceinline__ void k12_spline_w_impl(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    int N,
    int T_ACT,
    int CAP,
    int NS
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int i = static_cast<int>(blockIdx.x) * W + wid;

    __shared__ __align__(16) float s_a1[16];
    __shared__ __align__(16) float s_a2[16];
    __shared__ __align__(16) float s_wp2[8];
    // Per-warp 272-float workspace (disjoint across Stage A / A2 / C):
    //   Stage A:  s_red[0..47], s_sc[48..111], s_sh[112..175]
    //   Stage A2: reads s_red[0..47], writes s_feat[48..111] & saved s_m..s_pq[160..271]
    //   Stage C:  df_w[0..63], act_w[64..151], reads saved s_m..s_pq[160..271]
    __shared__ __align__(16) float s_wbuf[W][272];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16) s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    if (tid < 8) s_wp2[tid] = WP2[tid];
    __syncthreads();

    if (i >= N) return;
    int64_t i64 = static_cast<int64_t>(i);
    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    if (!ti_ok && lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);

    float* wb = s_wbuf[wid];
    float* s_red = wb + 0;
    float* s_sc  = wb + 48;
    float* s_sh  = wb + 112;
    k1_spline_single_wave(
        i, ti, i64 * static_cast<int64_t>(CAP),
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS, lane,
        s_sc, s_sh, s_red
    );

    float* s_feat = wb + 48;
    float* s_m    = wb + 160;
    float* s_vt   = wb + 192;
    float* s_u    = wb + 224;
    float* s_m0   = wb + 248;
    float* s_pq   = wb + 260;
    k2_readout_fwd_wave32<true>(
        static_cast<const float*>(s_red), s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        s_feat, s_m, s_m0, s_vt, s_pq, s_u
    );
    __syncwarp(0xffffffffu);
    float flo = s_feat[lane];
    float fhi = s_feat[lane + 32];
    __syncwarp(0xffffffffu);

    const gvec4*  __restrict__ FW0_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4);
    const gvec4*  __restrict__ FW0_T64_PK4 = desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4);
    const gfloat* __restrict__ B0_TYPE     = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gvec4*  __restrict__ FW1_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4);
    const gvec4*  __restrict__ FW1_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4);
    const gfloat* __restrict__ FB1         = desc_ptr<const gfloat*>(DESC, DESC_FB1);
    const gvec4*  __restrict__ FW2_PK4     = desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4);
    const gvec4*  __restrict__ FW2_T_PK4   = desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4);
    const gfloat* __restrict__ FB2         = desc_ptr<const gfloat*>(DESC, DESC_FB2);
    const gfloat* __restrict__ FW3         = desc_ptr<const gfloat*>(DESC, DESC_FW3);
    const gdouble* __restrict__ OUT_BIAS   = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
    gfloat* __restrict__ G_RED             = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    gdouble* __restrict__ ATOM_E           = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);

    int64_t b0_off = static_cast<int64_t>(ti) * 96;
    float a0 = B0_TYPE[b0_off + lane], a1 = B0_TYPE[b0_off + lane + 32], a2 = B0_TYPE[b0_off + lane + 64];
    fit32_3out_pk4<0, 32, 96>(flo, FW0_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<1, 30, 96>(fhi, FW0_PK4, lane, a0, a1, a2);
    float s0 = sigmoid_fast(a0), s1 = sigmoid_fast(a1), s2 = sigmoid_fast(a2);
    float h0_0 = a0 * s0, h0_1 = a1 * s1, h0_2 = a2 * s2;
    float d0_0 = s0 * (1.0f + a0 * (1.0f - s0));
    float d0_1 = s1 * (1.0f + a1 * (1.0f - s1));
    float d0_2 = s2 * (1.0f + a2 * (1.0f - s2));

    a0 = FB1[lane]; a1 = FB1[lane + 32]; a2 = FB1[lane + 64];
    fit32_3out_pk4<0, 32, 96>(h0_0, FW1_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<1, 32, 96>(h0_1, FW1_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<2, 32, 96>(h0_2, FW1_PK4, lane, a0, a1, a2);
    s0 = sigmoid_fast(a0); s1 = sigmoid_fast(a1); s2 = sigmoid_fast(a2);
    float h1_0 = a0 * s0 + h0_0, h1_1 = a1 * s1 + h0_1, h1_2 = a2 * s2 + h0_2;
    float d1_0 = s0 * (1.0f + a0 * (1.0f - s0));
    float d1_1 = s1 * (1.0f + a1 * (1.0f - s1));
    float d1_2 = s2 * (1.0f + a2 * (1.0f - s2));

    a0 = FB2[lane]; a1 = FB2[lane + 32]; a2 = FB2[lane + 64];
    fit32_3out_pk4<0, 32, 96>(h1_0, FW2_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<1, 32, 96>(h1_1, FW2_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<2, 32, 96>(h1_2, FW2_PK4, lane, a0, a1, a2);
    s0 = sigmoid_fast(a0); s1 = sigmoid_fast(a1); s2 = sigmoid_fast(a2);
    float w3_0 = FW3[lane], w3_1 = FW3[lane + 32], w3_2 = FW3[lane + 64];
    if constexpr (COMPUTE_ENERGY) {
        double y = energy_96(a0 * s0 + h1_0, a1 * s1 + h1_1, a2 * s2 + h1_2, w3_0, w3_1, w3_2);
        if (lane == 0) ATOM_E[i64] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti];
    }
    float gz2_0 = w3_0 * (s0 * (1.0f + a0 * (1.0f - s0)));
    float gz2_1 = w3_1 * (s1 * (1.0f + a1 * (1.0f - s1)));
    float gz2_2 = w3_2 * (s2 * (1.0f + a2 * (1.0f - s2)));

    a0 = w3_0; a1 = w3_1; a2 = w3_2;
    fit32_3out_pk4<0, 32, 96>(gz2_0, FW2_T_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<1, 32, 96>(gz2_1, FW2_T_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<2, 32, 96>(gz2_2, FW2_T_PK4, lane, a0, a1, a2);

    float gz1_0 = a0 * d1_0, gz1_1 = a1 * d1_1, gz1_2 = a2 * d1_2;
    fit32_3out_pk4<0, 32, 96>(gz1_0, FW1_T_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<1, 32, 96>(gz1_1, FW1_T_PK4, lane, a0, a1, a2);
    fit32_3out_pk4<2, 32, 96>(gz1_2, FW1_T_PK4, lane, a0, a1, a2);

    float gz0_0 = a0 * d0_0, gz0_1 = a1 * d0_1, gz0_2 = a2 * d0_2;
    float gd0 = 0.0f, gd1 = 0.0f;
    fit32_2out_pk4<0, 64>(gz0_0, FW0_T64_PK4, lane, gd0, gd1);
    fit32_2out_pk4<1, 64>(gz0_1, FW0_T64_PK4, lane, gd0, gd1);
    fit32_2out_pk4<2, 64>(gz0_2, FW0_T64_PK4, lane, gd0, gd1);

    float* df_w  = wb + 0;
    float* act_w = wb + 64;
    df_w[lane] = gd0;
    df_w[lane + 32] = gd1;
    __syncwarp(0xffffffffu);
    k2_readout_bwd_wave32<true>(
        df_w, s_a1, s_a2, s_wp2, s_m, s_m0, s_vt, s_pq, s_u, act_w, G_RED + i64 * 48, lane, true
    );
}

template <int BLK_T, bool DO_VIRIAL, bool DO_BAOAB, bool IS_FINAL>
__device__ __forceinline__ void k3_spline_1te_core(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int ACCUM_KE, int CHECK_DISP, int WRITE_FORCES
) {
    constexpr int GROUPS = BLK_T / 32;
    int i = static_cast<int>(blockIdx.x);
    if (i >= N) return;
    int tid = static_cast<int>(threadIdx.x);
    int64_t i64 = static_cast<int64_t>(i);
    int row = i * CAP;  // Bounded N<=16384, CAP<=256 -> row <= 4,194,048 (signed int32 safe)

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32* __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32* __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gfloat* __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    gdouble*      __restrict__ VIR_SOA    = desc_ptr<gdouble*>(DESC, DESC_VIR_SOA);

    __shared__ __align__(16) float s_sc_ij[64];
    __shared__ __align__(16) float s_sh_ij[64];
    __shared__ __align__(16) float s_sc_ji[64];
    __shared__ __align__(16) float s_sh_ji[64];
    __shared__ __align__(16) float s_gi[48];
    __shared__ __align__(16) double s_f64[GROUPS][4];
    __shared__ __align__(16) double s_vw[DO_VIRIAL ? GROUPS : 1][10];

    int ti = ATYPE[i];
    if (static_cast<uint32_t>(ti) >= static_cast<uint32_t>(T_ACT)) ti = 0;
    double xi = X_IN[3 * i64 + 0];
    double yi = X_IN[3 * i64 + 1];
    double zi = X_IN[3 * i64 + 2];

    if (tid < 48) s_gi[tid] = G_RED[48 * i64 + tid];
    int film_len = 8 * T_ACT;
    for (int k = tid; k < film_len; k += BLK_T) {
        int tj = k >> 3; int c = k & 7;
        int ij_idx = (ti * T_ACT + tj) * 8 + c;
        int ji_idx = (tj * T_ACT + ti) * 8 + c;
        s_sc_ij[k] = SCALE8[ij_idx]; s_sh_ij[k] = SHIFT8[ij_idx];
        s_sc_ji[k] = SCALE8[ji_idx]; s_sh_ji[k] = SHIFT8[ji_idx];
    }
    int act_raw = ACT_CNT[i];
    int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
    __syncthreads();

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw[9] = {};

    #pragma unroll 1
    for (int base = 0; base < act_cnt; base += BLK_T) {
        if (base + (tid & ~31) >= act_cnt) break;
        int e = base + tid;
        if (e >= act_cnt) continue;
        uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
        int j = static_cast<int>((ap >> 10) & 16383u);
        int sid = static_cast<int>(ap & 1023u);
        int tj = static_cast<int>(ap >> 24);
        if (j >= N || sid >= NS) continue;
        if (tj >= T_ACT) tj = 0;

        double d0 = (X_IN[3 * j + 0] - xi) + SHIFTS[3 * sid + 0];
        double d1 = (X_IN[3 * j + 1] - yi) + SHIFTS[3 * sid + 1];
        double d2 = (X_IN[3 * j + 2] - zi) + SHIFTS[3 * sid + 2];
        float dx = static_cast<float>(d0);
        float dy = static_cast<float>(d1);
        float dz = static_cast<float>(d2);
        float q = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
        float r = sqrtf(q);
        float inv = 1.0f / r;
        float x = dx * inv; float y = dy * inv; float z = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u3 = u2 * uc; float u4 = u2 * u2;
        float xx2 = xx * xx;
        float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
        float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float s;
        int bin = spline_bin_and_s(r, s);
        float s15 = 1.5f * s;
        float s2  = 2.0f * s;
        const gvec4* sp = SPLINE_TAB + bin * 8;
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j);
        int col = 8 * tj;

        float Bi[4], Bj[4], dBi[4], dBj[4];
        float gc = 0.0f;
        fvec4 js0 = gj[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            asm volatile("" ::: "memory");
            fvec4 qc = sp[c];
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = s_sc_ij[col + c]; float sj = s_sc_ji[col + c];
            float Ri = fmaf(p, si, s_sh_ij[col + c]);
            float Rj = fmaf(p, sj, s_sh_ji[col + c]);
            float Ai = env * Ri;
            float Aj = env * Rj;
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            gc = fmaf(s_gi[32 + c], dAi, gc);
            gc = fmaf(js0[c], dAj, gc);
            Bi[c]  = env * Ai;
            Bj[c]  = env * Aj;
            dBi[c] = fmaf(de, Ai, env * dAi);
            dBj[c] = fmaf(de, Aj, env * dAj);
        }

        asm volatile("" ::: "memory");
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        const float sq3 = 1.7320508075688772f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            if (l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
            float h = harmonic_lane(l, x, y, z);
            float sign = (l < 3) ? -1.0f : 1.0f;
            fvec4 vi = *reinterpret_cast<const fvec4*>(s_gi + 4 * l);
            fvec4 vj = gj[l];
            float cb = (vi.x * Bi[0] + vi.y * Bi[1] + vi.z * Bi[2] + vi.w * Bi[3])
                     + sign * (vj.x * Bj[0] + vj.y * Bj[1] + vj.z * Bj[2] + vj.w * Bj[3]);
            float dl = (vi.x * dBi[0] + vi.y * dBi[1] + vi.z * dBi[2] + vi.w * dBi[3])
                     + sign * (vj.x * dBj[0] + vj.y * dBj[1] + vj.z * dBj[2] + vj.w * dBj[3]);
            gc = fmaf(h, dl, gc);
            if (l == 0) gx = cb;
            if (l == 1) gy = cb;
            if (l == 2) gz = cb;
            if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
            if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
            if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
            if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
            if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
        }

        asm volatile("" ::: "memory");
        fvec4 js1 = gj[9];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            asm volatile("" ::: "memory");
            int c = 4 + k;
            fvec4 qc = sp[c];
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = s_sc_ij[col + c]; float sj = s_sc_ji[col + c];
            float Ri = fmaf(p, si, s_sh_ij[col + c]);
            float Rj = fmaf(p, sj, s_sh_ji[col + c]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            gc = fmaf(s_gi[32 + c], dAi, gc);
            gc = fmaf(js1[k], dAj, gc);
        }

        fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j + 40);
        float dens = 2.0f * env * (s_gi[40] + jd.x) + 4.0f * (env * env * env) * (s_gi[41] + jd.y);
        gc = fmaf(dens, de, gc);
        float dot = gx * x + gy * y + gz * z;
        double f0 = static_cast<double>(gc * x + (gx - dot * x) * inv);
        double f1 = static_cast<double>(gc * y + (gy - dot * y) * inv);
        double f2 = static_cast<double>(gc * z + (gz - dot * z) * inv);
        ax += f0; ay += f1; az += f2;
        if constexpr (DO_VIRIAL) {
            vw[0] += d0 * f0; vw[1] += d0 * f1; vw[2] += d0 * f2;
            vw[3] += d1 * f0; vw[4] += d1 * f1; vw[5] += d1 * f2;
            vw[6] += d2 * f0; vw[7] += d2 * f1; vw[8] += d2 * f2;
        }
    }

    int w_id = tid >> 5;
    if ((tid & ~31) < act_cnt) {
        ax = wsum64_3arg(ax); ay = wsum64_3arg(ay); az = wsum64_3arg(az);
        if ((tid & 31) == 0) {
            s_f64[w_id][0] = ax; s_f64[w_id][1] = ay; s_f64[w_id][2] = az;
        }
        if constexpr (DO_VIRIAL) {
            #pragma unroll
            for (int a = 0; a < 9; ++a) {
                double v = wsum64_3arg(vw[a]);
                if ((tid & 31) == 0) s_vw[w_id][a] = v;
            }
        }
    } else if ((tid & 31) == 0) {
        s_f64[w_id][0] = 0.0; s_f64[w_id][1] = 0.0; s_f64[w_id][2] = 0.0;
        if constexpr (DO_VIRIAL) {
            #pragma unroll
            for (int a = 0; a < 9; ++a) s_vw[w_id][a] = 0.0;
        }
    }
    __syncthreads();

    if constexpr (DO_VIRIAL) {
        if (tid < 9) {
            double q = 0.0;
            #pragma unroll
            for (int w = 0; w < GROUPS; ++w) q += s_vw[w][tid];
            VIR_SOA[static_cast<int64_t>(tid) * N + i64] = -0.5 * q;
        }
    }
    if (tid == 0) {
        double fx_tot = 0.0, fy_tot = 0.0, fz_tot = 0.0;
        #pragma unroll 4
        for (int g = 0; g < GROUPS; ++g) {
            fx_tot += s_f64[g][0]; fy_tot += s_f64[g][1]; fz_tot += s_f64[g][2];
        }
        k3_write_forces_or_baoab<DO_BAOAB, IS_FINAL>(
            i, i64, xi, yi, zi, fx_tot, fy_tot, fz_tot,
            FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
            KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
            SUB_STEP, ADVANCE_STEPS, ACCUM_KE, CHECK_DISP, WRITE_FORCES
        );
    }
}

}  // namespace

// Parameter size: K1 = 72 B (7 ptrs + 4 ints)
#define DPA4C_DEFINE_K1_SPLINE_ENTRY(NAME, BLK_T)                                  \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X,                                                  \
    const int32_t* __restrict__ ATYPE,                                             \
    const int32_t* __restrict__ NBR,                                               \
    const int32_t* __restrict__ CNT,                                               \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    int32_t* __restrict__ ERR_FLAG,                                                \
    int N, int T_ACT, int CAP, int NS                                              \
) {                                                                                \
    int i = static_cast<int>(blockIdx.x);                                          \
    if (i >= N) return;                                                            \
    __shared__ __align__(16) K1SplineLms<(BLK_T) / 32> lms;                                      \
    int ti = 0;                                                                    \
    k1_spline_1te_core<BLK_T, false>(                                              \
        i, ti, static_cast<int64_t>(i) * static_cast<int64_t>(CAP),                \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS,             \
        lms, nullptr                                                               \
    );                                                                             \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 8
DPA4C_DEFINE_K1_SPLINE_ENTRY(dpa4c_k1_spline_1te_b64,  64)
DPA4C_DEFINE_K1_SPLINE_ENTRY(dpa4c_k1_spline_1te_b96,  96)
DPA4C_DEFINE_K1_SPLINE_ENTRY(dpa4c_k1_spline_1te_b128, 128)
#undef DPA4C_DEFINE_K1_SPLINE_ENTRY

// Wave 6 4-atoms/CTA K1 Spline (1 warp/atom, 0 CTA barriers, 2,064 B LMS, 106 TREG, 0 B spill)
// Parameter size: K1 = 72 B (7 ptrs + 4 ints)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_spline_1te_b128_x4(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N, int T_ACT, int CAP, int NS
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int i = static_cast<int>(blockIdx.x) * 4 + wid;
    if (i >= N) return;

    __shared__ __align__(16) float s_sc[4][64];
    __shared__ __align__(16) float s_sh[4][64];

    int64_t i64 = static_cast<int64_t>(i);
    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    if (!ti_ok && lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);

    gfloat* __restrict__ RED = desc_ptr<gfloat*>(DESC, DESC_RED);
    k1_spline_single_wave(
        i, ti, i64 * static_cast<int64_t>(CAP),
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS, lane,
        s_sc[wid], s_sh[wid], RED + i64 * 48
    );
}

// Parameter size: K12 = 84 B (7 ptrs + 7 scalars)
#define DPA4C_DEFINE_K12_SPLINE_SN6_ENTRY(NAME, E_BOOL)                            \
extern "C" __global__ __launch_bounds__(192) void NAME(                            \
    const double* __restrict__ X,                                                  \
    const int32_t* __restrict__ ATYPE,                                             \
    const int32_t* __restrict__ NBR,                                               \
    const int32_t* __restrict__ CNT,                                               \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    int32_t* __restrict__ ERR_FLAG,                                                \
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,                               \
    int N, int T_ACT, int CAP, int NS                                              \
) {                                                                                \
    int i = static_cast<int>(blockIdx.x);                                          \
    if (i >= N) return;                                                            \
    __shared__ __align__(16) float s_red[48];                                      \
    __shared__ union __align__(16) {                                                             \
        K1SplineLms<6> edge;                                                       \
        K2Sn6SplineLms node;                                                       \
    } u_sc;                                                                        \
    int ti = 0;                                                                    \
    k1_spline_1te_core<192, true>(                                                 \
        i, ti, static_cast<int64_t>(i) * static_cast<int64_t>(CAP),                \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS,             \
        u_sc.edge, s_red                                                           \
    );                                                                             \
    __syncthreads();                                                               \
    k2_sn6_core<E_BOOL>(                                                           \
        static_cast<const float*>(s_red), ti, static_cast<int64_t>(i), DESC,       \
        FB3_val, MEAN_DIV0, MEAN_DIVP,                                             \
        u_sc.node.s_a1, u_sc.node.s_a2, u_sc.node.s_wp2, u_sc.node.s_feat,         \
        u_sc.node.s_act_a, u_sc.node.s_act_b, u_sc.node.s_m, u_sc.node.s_m0,       \
        u_sc.node.s_vt, u_sc.node.s_pq, u_sc.node.s_u, u_sc.node.s_ew,             \
        u_sc.node.s_other                                                          \
    );                                                                             \
}

DPA4C_DEFINE_K12_SPLINE_SN6_ENTRY(dpa4c_k12_spline_sn6_b192_e0, false)
DPA4C_DEFINE_K12_SPLINE_SN6_ENTRY(dpa4c_k12_spline_sn6_b192_e1, true)
#undef DPA4C_DEFINE_K12_SPLINE_SN6_ENTRY

#define DPA4C_DEFINE_K12_SPLINE_W2_ENTRY(NAME, E_BOOL)                             \
extern "C" __global__ __launch_bounds__(64) void NAME(                             \
    const double* __restrict__ X,                                                  \
    const int32_t* __restrict__ ATYPE,                                             \
    const int32_t* __restrict__ NBR,                                               \
    const int32_t* __restrict__ CNT,                                               \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    int32_t* __restrict__ ERR_FLAG,                                                \
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,                               \
    int N, int T_ACT, int CAP, int NS                                              \
) {                                                                                \
    k12_spline_w_impl<2, E_BOOL>(                                                  \
        X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG,                                \
        FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS                           \
    );                                                                             \
}

DPA4C_DEFINE_K12_SPLINE_W2_ENTRY(dpa4c_k12_spline_w2_b64_e0, false)
DPA4C_DEFINE_K12_SPLINE_W2_ENTRY(dpa4c_k12_spline_w2_b64_e1, true)
#endif
#undef DPA4C_DEFINE_K12_SPLINE_W2_ENTRY

// Parameter size: K3 EFV = 56 B (5 ptrs + 4 ints), K3 BAOAB = 164 B (17 ptrs + 7 ints)
#define DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY(NAME, BLK_T, VIR_BOOL)                \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    int N, int T_ACT, int CAP, int NS                                              \
) {                                                                                \
    k3_spline_1te_core<BLK_T, VIR_BOOL, false, false>(                             \
        X_IN, ATYPE, SHIFTS, DESC, FORCE_OUT,                                      \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,             \
        nullptr, nullptr, nullptr, nullptr, nullptr,                               \
        N, T_ACT, CAP, NS, 0, 0, 0, 0, 1                                           \
    );                                                                             \
}

#define DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY(NAME, BLK_T, F_BOOL)                \
extern "C" __global__ __launch_bounds__(BLK_T) void NAME(                          \
    const double* __restrict__ X_IN,                                               \
    const int32_t* __restrict__ ATYPE,                                             \
    const double* __restrict__ SHIFTS,                                             \
    const uint64_t* __restrict__ DESC,                                             \
    double* __restrict__ FORCE_OUT,                                                \
    double* __restrict__ X_OUT,                                                    \
    const double* __restrict__ X_REF,                                              \
    double* __restrict__ VEL,                                                      \
    const double* __restrict__ MASS,                                               \
    const double* __restrict__ INV_MASS,                                           \
    const double* __restrict__ SQRT_INVM,                                          \
    const int64_t* __restrict__ PERM,                                              \
    double* __restrict__ KE_ACCUM,                                                 \
    const double* __restrict__ PARAMS,                                             \
    const int64_t* __restrict__ SEED_I64,                                          \
    int32_t* __restrict__ RNG_STEP,                                                \
    int32_t* __restrict__ FLAG,                                                    \
    int N, int T_ACT, int CAP, int NS,                                             \
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS                   \
) {                                                                                \
    int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;                                  \
    int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;                                  \
    int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;                                  \
    k3_spline_1te_core<BLK_T, false, true, F_BOOL>(                                \
        X_IN, ATYPE, SHIFTS, DESC, FORCE_OUT,                                      \
        X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,                        \
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,                                \
        N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS,                                \
        accum_ke, check_disp, write_forces                                         \
    );                                                                             \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 9
DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY(dpa4c_k3_spline_1te_efv_v0_b64,      64,  false)
DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY(dpa4c_k3_spline_1te_efv_v1_b64,      64,  true)
DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY(dpa4c_k3_spline_1te_efv_v0_b96,      96,  false)
DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY(dpa4c_k3_spline_1te_efv_v1_b96,      96,  true)
DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY(dpa4c_k3_spline_1te_efv_v0_b128,     128, false)
DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY(dpa4c_k3_spline_1te_efv_v1_b128,     128, true)
DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY(dpa4c_k3_spline_1te_baoab_f0_b64,  64,  false)
DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY(dpa4c_k3_spline_1te_baoab_f1_b64,  64,  true)
DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY(dpa4c_k3_spline_1te_baoab_f0_b96,  96,  false)
DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY(dpa4c_k3_spline_1te_baoab_f1_b96,  96,  true)
DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY(dpa4c_k3_spline_1te_baoab_f0_b128, 128, false)
DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY(dpa4c_k3_spline_1te_baoab_f1_b128, 128, true)
#undef DPA4C_DEFINE_K3_SPLINE_1TE_EFV_ENTRY
#undef DPA4C_DEFINE_K3_SPLINE_1TE_BAOAB_ENTRY

// 4-Atoms/CTA Zero-JET K3 BAOAB f0 (1 wave/atom, 30 shuffles/atom, 4-lane amortized Philox+BoxMuller)
// Grid = (N + 3) / 4, Block = 128, Parameter size = 164 B (exact K3 BAOAB schema)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_spline_1te_baoab_f0_b128_x4(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int i = static_cast<int>(blockIdx.x) * 4 + wid;
    const bool active_atom = (i < N);
    int64_t i64 = active_atom ? static_cast<int64_t>(i) : 0;
    int row = active_atom ? (i * CAP) : 0;

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32* __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32* __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gfloat* __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);

    __shared__ __align__(16) float s_sc_ij[4][64];
    __shared__ __align__(16) float s_sh_ij[4][64];
    __shared__ __align__(16) float s_sc_ji[4][64];
    __shared__ __align__(16) float s_sh_ji[4][64];
    __shared__ __align__(16) float s_gi[4][48];
    __shared__ __align__(16) double s_f64[4][4];
    __shared__ __align__(16) double s_xyz[4][3];

    if (active_atom) {
        int ti = ATYPE[i];
        if (static_cast<uint32_t>(ti) >= static_cast<uint32_t>(T_ACT)) ti = 0;
        double xi = X_IN[3 * i64 + 0];
        double yi = X_IN[3 * i64 + 1];
        double zi = X_IN[3 * i64 + 2];
        if (lane == 0) { s_xyz[wid][0] = xi; s_xyz[wid][1] = yi; s_xyz[wid][2] = zi; }
        for (int k = lane; k < 48; k += 32) s_gi[wid][k] = G_RED[48 * i64 + k];
        int film_len = 8 * T_ACT;
        for (int k = lane; k < film_len; k += 32) {
            int tj = k >> 3; int c = k & 7;
            int ij_idx = (ti * T_ACT + tj) * 8 + c;
            int ji_idx = (tj * T_ACT + ti) * 8 + c;
            s_sc_ij[wid][k] = SCALE8[ij_idx]; s_sh_ij[wid][k] = SHIFT8[ij_idx];
            s_sc_ji[wid][k] = SCALE8[ji_idx]; s_sh_ji[wid][k] = SHIFT8[ji_idx];
        }
        __syncwarp(0xffffffffu);

        int act_raw = ACT_CNT[i];
        int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
        double ax = 0.0, ay = 0.0, az = 0.0;
        #pragma unroll 1
        for (int e = lane; e < act_cnt; e += 32) {
            uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
            int j = static_cast<int>((ap >> 10) & 16383u);
            int sid = static_cast<int>(ap & 1023u);
            int tj = static_cast<int>(ap >> 24);
            if (j >= N || sid >= NS) continue;
            if (tj >= T_ACT) tj = 0;
            double d0 = (X_IN[3 * j + 0] - xi) + SHIFTS[3 * sid + 0];
            double d1 = (X_IN[3 * j + 1] - yi) + SHIFTS[3 * sid + 1];
            double d2 = (X_IN[3 * j + 2] - zi) + SHIFTS[3 * sid + 2];
            float dx = static_cast<float>(d0), dy = static_cast<float>(d1), dz = static_cast<float>(d2);
            float r = sqrtf((dx * dx + dy * dy + dz * dz) + 1.0e-14f);
            float inv = 1.0f / r;
            float x = dx * inv, y = dy * inv, z = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc; float u3 = u2 * uc; float u4 = u2 * u2; float xx2 = xx * xx;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = spline_bin_and_s(r, s);
            float s15 = 1.5f * s; float s2 = 2.0f * s;
            const gvec4* sp = SPLINE_TAB + bin * 8;
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j);
            int col = 8 * tj;
            float Bi[4], Bj[4], dBi[4], dBj[4];
            float gc = 0.0f;
            fvec4 js0 = gj[8];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                asm volatile("" ::: "memory");
                fvec4 qc = sp[c];
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float si = s_sc_ij[wid][col + c], sj = s_sc_ji[wid][col + c];
                float Ri = fmaf(p, si, s_sh_ij[wid][col + c]);
                float Rj = fmaf(p, sj, s_sh_ji[wid][col + c]);
                float Ai = env * Ri, Aj = env * Rj;
                float dAi = fmaf(de, Ri, env * si * dp);
                float dAj = fmaf(de, Rj, env * sj * dp);
                gc = fmaf(s_gi[wid][32 + c], dAi, gc);
                gc = fmaf(js0[c], dAj, gc);
                Bi[c] = env * Ai; Bj[c] = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi); dBj[c] = fmaf(de, Aj, env * dAj);
            }
            asm volatile("" ::: "memory");
            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            const volatile fvec4* s_gi_v4 = reinterpret_cast<const volatile fvec4*>(s_gi[wid]);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
                float h = harmonic_lane(l, x, y, z);
                float sign = (l < 3) ? -1.0f : 1.0f;
                fvec4 vi = s_gi_v4[l];
                fvec4 vj = gj[l];
                float cb = (vi.x * Bi[0] + vi.y * Bi[1] + vi.z * Bi[2] + vi.w * Bi[3])
                         + sign * (vj.x * Bj[0] + vj.y * Bj[1] + vj.z * Bj[2] + vj.w * Bj[3]);
                float dl = (vi.x * dBi[0] + vi.y * dBi[1] + vi.z * dBi[2] + vi.w * dBi[3])
                         + sign * (vj.x * dBj[0] + vj.y * dBj[1] + vj.z * dBj[2] + vj.w * dBj[3]);
                gc = fmaf(h, dl, gc);
                if (l == 0) gx = cb;
                if (l == 1) gy = cb;
                if (l == 2) gz = cb;
                if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
                if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
                if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
                if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
                if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
            }
            asm volatile("" ::: "memory");
            fvec4 js1 = gj[9];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                asm volatile("" ::: "memory");
                int c = 4 + k; fvec4 qc = sp[c];
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float si = s_sc_ij[wid][col + c], sj = s_sc_ji[wid][col + c];
                float Ri = fmaf(p, si, s_sh_ij[wid][col + c]);
                float Rj = fmaf(p, sj, s_sh_ji[wid][col + c]);
                gc = fmaf(s_gi[wid][32 + c], fmaf(de, Ri, env * si * dp), gc);
                gc = fmaf(js1[k], fmaf(de, Rj, env * sj * dp), gc);
            }
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j + 40);
            gc = fmaf(2.0f * env * (s_gi[wid][40] + jd.x) + 4.0f * (env * env * env) * (s_gi[wid][41] + jd.y), de, gc);
            float dot = gx * x + gy * y + gz * z;
            ax += static_cast<double>(gc * x + (gx - dot * x) * inv);
            ay += static_cast<double>(gc * y + (gy - dot * y) * inv);
            az += static_cast<double>(gc * z + (gz - dot * z) * inv);
        }
        ax = wsum64_3arg(ax); ay = wsum64_3arg(ay); az = wsum64_3arg(az);
        if (lane == 0) { s_f64[wid][0] = ax; s_f64[wid][1] = ay; s_f64[wid][2] = az; }
    }
    __syncthreads();
    if (tid < 4) {
        int atom_id = static_cast<int>(blockIdx.x) * 4 + tid;
        if (atom_id < N) {
            int64_t a64 = static_cast<int64_t>(atom_id);
            int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;
            int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;
            int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;
            k3_write_forces_or_baoab<true, false>(
                atom_id, a64, s_xyz[tid][0], s_xyz[tid][1], s_xyz[tid][2],
                s_f64[tid][0], s_f64[tid][1], s_f64[tid][2],
                FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
                KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
                SUB_STEP, ADVANCE_STEPS, accum_ke, check_disp, write_forces
            );
        }
    }
}
#endif

// ===========================================================================
// Wave 7 (:v4-rc2, ABI 2612) Double-Buffered SMEM-Weight Transposed K2 Family
//   - Cooperative K_TILE=8 double-buffered LSU_LD_B128 weight staging (`u.sw[2 * 832]`)
//     -> 0 LSU_LD_B512, 0 LMA_LD_B128_BST4, 0 GEMM SHFL, bank-conflict-free GEMM broadcasts!
//   - Stage A & C execute proven 32-lane `k2_readout_{fwd,bwd}_wave32` across ALL 6 warps
//     in parallel (unioned inside `u.ro[6][264]` = 6,336 B <= 6,656 B -> 0 B extra LMS!).
//   - `dpa4c_k2_a16w6_e{0,1}`: 16 atoms/CTA, 192T (6W), 1 atom/lane x 8 cols, 13,360 B LMS.
//   - `dpa4c_k2_a32w6_e{0,1}`: 32 atoms/CTA, 192T (6W), 2 atoms/lane x 8 cols, 19,504 B LMS.
// ===========================================================================
namespace {

// The column loops are fully unrolled. Keep the two four-column loads
// independent so LSO cannot turn an eight-float bias or head into B256.
__device__ __forceinline__ float k2_smemw_column(const gfloat* row, int r) {
    if (r == 4) asm volatile("" ::: "memory");
    return row[r];
}

template <int ATOMS, bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_smemw_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    int N,
    int T_ACT
) {
    static_assert(ATOMS == 16 || ATOMS == 32, "Supported ATOMS: 16 or 32");
    constexpr int S_STRIDE = ATOMS + 1;  // 17 or 33 -> coprime to 32 (conflict-free act reads!)
    constexpr int SW_BUF_STRIDE = 8 * 8 * 13;  // 832 floats per double-buffer tile

    const int tid  = threadIdx.x;        // 0..191 (6 warps)
    const int wid  = tid >> 5;           // 0..5
    const int lane = tid & 31;           // 0..31
    const int half = lane >> 4;          // 0..1
    const int a0   = lane & 15;          // 0..15
    const int a1   = a0 + 16;            // 16..31 (used when ATOMS == 32)
    const int grp  = (wid << 1) + half;  // 0..11 (12 half-warps x 8 cols = 96 outputs)
    const int base = static_cast<int>(blockIdx.x) * ATOMS;

    __shared__ __align__(16) float s_act[96 * S_STRIDE];
    __shared__ __align__(16) float s_a1[16];
    __shared__ __align__(16) float s_a2[16];
    __shared__ __align__(16) float s_wp2[8];
    union SharedStage {
        float sw[2 * SW_BUF_STRIDE];  // 6,656 B: double-buffered K=8 weight tiles, flat 1D [buf][kk][c][grp]
        float ro[6][264];             // 6,336 B: 6-warp parallel 32-lane ReadoutFwd/Bwd scratch (88-float dfact!)
        __align__(16) double ey[12][ATOMS];
    };
    __shared__ __align__(16) SharedStage u;

    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);

    if (tid < 16) s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();

    // Stage A: ALL 6 warps in parallel run proven 32-lane k2_readout_fwd_wave32!
    #pragma unroll 1
    for (int aa = wid; aa < ATOMS; aa += 6) {
        int ag = base + aa;
        int64_t ag64 = (ag < N) ? static_cast<int64_t>(ag) : 0;
        float* rw  = u.ro[wid];
        float* df  = rw;        // [64]
        float* sm  = rw + 64;   // [32]
        float* sm0 = rw + 96;   // [12]
        float* svt = rw + 108;  // [32]
        float* spq = rw + 140;  // [12]
        float* su  = rw + 152;  // [24]
        k2_readout_fwd_wave32<true>(
            RED + ag64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            df, sm, sm0, svt, spq, su
        );
        __syncwarp(0xffffffffu);
        s_act[lane * S_STRIDE + aa] = df[lane];
        if (lane < 30) s_act[(32 + lane) * S_STRIDE + aa] = df[32 + lane];
        else           s_act[(32 + lane) * S_STRIDE + aa] = 0.0f;  // zero pad rows 62..63 for K=64 F0
        __syncwarp(0xffffffffu);
    }
    __syncthreads();

    // Stage B: Double-Buffered SMEM-Weight Transposed 6-GEMM FittingNet (0 SHFL, 0 B512, 0 BST4!)
    const int atom0 = base + a0;
    const bool valid0 = (atom0 < N);
    const int64_t a0_64 = valid0 ? static_cast<int64_t>(atom0) : 0;
    const int ti0_raw = ATYPE[a0_64];
    const int ti0 = (static_cast<uint32_t>(ti0_raw) < static_cast<uint32_t>(T_ACT)) ? ti0_raw : 0;

    int ti1 = 0;
    if constexpr (ATOMS == 32) {
        const int atom1 = base + a1;
        const int64_t a1_64 = (atom1 < N) ? static_cast<int64_t>(atom1) : 0;
        const int ti1_raw = ATYPE[a1_64];
        ti1 = (static_cast<uint32_t>(ti1_raw) < static_cast<uint32_t>(T_ACT)) ? ti1_raw : 0;
    }

    const int nbase  = grp * 8;
    const int row96  = tid / 24;          // 0..7
    const int cv4_96 = tid - row96 * 24;  // 0..23
    const int gw96   = cv4_96 >> 1;       // 0..11
    const int cb96   = (cv4_96 & 1) << 2; // 0 or 4
    const int sw_wr96 = row96 * 104 + cb96 * 13 + gw96;

    float acc0[8], d0_0[8], d1_0[8];
    float acc1[8], d0_1[8], d1_1[8];
    if constexpr (ATOMS == 16) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) { acc1[r] = 0.0f; d0_1[r] = 0.0f; d1_1[r] = 0.0f; }
    }

    auto gemm96 = [&](const gvec4* __restrict__ W, int K_pad, int K_valid) {
        {
            fvec4 wv = (row96 < K_valid) ? W[row96 * 24 + cv4_96] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            u.sw[sw_wr96 + 0]  = wv.x;
            u.sw[sw_wr96 + 13] = wv.y;
            u.sw[sw_wr96 + 26] = wv.z;
            u.sw[sw_wr96 + 39] = wv.w;
        }
        __syncthreads();
        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K_pad; k0 += 8) {
            fvec4 next_wv = {0.0f, 0.0f, 0.0f, 0.0f};
            int next_k = k0 + 8 + row96;
            if (k0 + 8 < K_pad && next_k < K_valid) {
                next_wv = W[next_k * 24 + cv4_96];
            }
            const float* pa = s_act + k0 * S_STRIDE + a0;
            const float* pw = u.sw + buf * SW_BUF_STRIDE + grp;
            #pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                float x0 = pa[0];
                float w0 = pw[0],  w1 = pw[13], w2 = pw[26], w3 = pw[39];
                float w4 = pw[52], w5 = pw[65], w6 = pw[78], w7 = pw[91];
                acc0[0] = fmaf(x0, w0, acc0[0]); acc0[1] = fmaf(x0, w1, acc0[1]);
                acc0[2] = fmaf(x0, w2, acc0[2]); acc0[3] = fmaf(x0, w3, acc0[3]);
                acc0[4] = fmaf(x0, w4, acc0[4]); acc0[5] = fmaf(x0, w5, acc0[5]);
                acc0[6] = fmaf(x0, w6, acc0[6]); acc0[7] = fmaf(x0, w7, acc0[7]);
                if constexpr (ATOMS == 32) {
                    float x1 = pa[16];
                    acc1[0] = fmaf(x1, w0, acc1[0]); acc1[1] = fmaf(x1, w1, acc1[1]);
                    acc1[2] = fmaf(x1, w2, acc1[2]); acc1[3] = fmaf(x1, w3, acc1[3]);
                    acc1[4] = fmaf(x1, w4, acc1[4]); acc1[5] = fmaf(x1, w5, acc1[5]);
                    acc1[6] = fmaf(x1, w6, acc1[6]); acc1[7] = fmaf(x1, w7, acc1[7]);
                }
                pa += S_STRIDE;
                pw += 104;
            }
            if (k0 + 8 < K_pad) {
                int nb = buf ^ 1;
                int dst = nb * SW_BUF_STRIDE + sw_wr96;
                u.sw[dst + 0]  = next_wv.x;
                u.sw[dst + 13] = next_wv.y;
                u.sw[dst + 26] = next_wv.z;
                u.sw[dst + 39] = next_wv.w;
                __syncthreads();
                buf = nb;
            }
        }
    };

    // F0: [ATOMS, 62] x [62, 96] + B0_TYPE[ti]
    {
        const gfloat* B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
        const gfloat* b0p0 = B0_TYPE + static_cast<int64_t>(ti0) * 96 + nbase;
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc0[r] = k2_smemw_column(b0p0, r);
        if constexpr (ATOMS == 32) {
            const gfloat* b0p1 = B0_TYPE + static_cast<int64_t>(ti1) * 96 + nbase;
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc1[r] = k2_smemw_column(b0p1, r);
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW0_S62), 64, 62);
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float z = acc0[r]; float s = sigmoid_fast(z);
        s_act[(nbase + r) * S_STRIDE + a0] = z * s;
        d0_0[r] = s * (1.0f + z * (1.0f - s));
        if constexpr (ATOMS == 32) {
            float z1 = acc1[r]; float s1 = sigmoid_fast(z1);
            s_act[(nbase + r) * S_STRIDE + a1] = z1 * s1;
            d0_1[r] = s1 * (1.0f + z1 * (1.0f - s1));
        }
    }
    __syncthreads();

    // F1: [ATOMS, 96] x [96, 96] + FB1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float b = k2_smemw_column(FB1 + nbase, r);
            acc0[r] = b;
            if constexpr (ATOMS == 32) acc1[r] = b;
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW1), 96, 96);
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float z = acc0[r]; float s = sigmoid_fast(z);
        s_act[(nbase + r) * S_STRIDE + a0] = z * s + s_act[(nbase + r) * S_STRIDE + a0];
        d1_0[r] = s * (1.0f + z * (1.0f - s));
        if constexpr (ATOMS == 32) {
            float z1 = acc1[r]; float s1 = sigmoid_fast(z1);
            s_act[(nbase + r) * S_STRIDE + a1] = z1 * s1 + s_act[(nbase + r) * S_STRIDE + a1];
            d1_1[r] = s1 * (1.0f + z1 * (1.0f - s1));
        }
    }
    __syncthreads();

    // F2: [ATOMS, 96] x [96, 96] + FB2 -> energy + initial backward g2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float b = k2_smemw_column(FB2 + nbase, r);
            acc0[r] = b;
            if constexpr (ATOMS == 32) acc1[r] = b;
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW2), 96, 96);
    }
    __syncthreads();
    {
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        double yp0 = 0.0, yp1 = 0.0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float w3 = k2_smemw_column(FW3 + nbase, r);
            float z = acc0[r]; float s = sigmoid_fast(z);
            if constexpr (COMPUTE_ENERGY) yp0 += energy_product(z * s + s_act[(nbase + r) * S_STRIDE + a0], w3);
            s_act[(nbase + r) * S_STRIDE + a0] = w3 * (s * (1.0f + z * (1.0f - s)));
            if constexpr (ATOMS == 32) {
                float z1 = acc1[r]; float s1 = sigmoid_fast(z1);
                if constexpr (COMPUTE_ENERGY) yp1 += energy_product(z1 * s1 + s_act[(nbase + r) * S_STRIDE + a1], w3);
                s_act[(nbase + r) * S_STRIDE + a1] = w3 * (s1 * (1.0f + z1 * (1.0f - s1)));
            }
        }
        if constexpr (COMPUTE_ENERGY) {
            u.ey[grp][a0] = yp0;
            if constexpr (ATOMS == 32) u.ey[grp][a1] = yp1;
        }
    }
    __syncthreads();
    if constexpr (COMPUTE_ENERGY) {
        if (wid == 0 && lane < ATOMS) {
            int ag = base + lane;
            if (ag < N) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                int tia_raw = ATYPE[ag];
                int tia = (static_cast<uint32_t>(tia_raw) < static_cast<uint32_t>(T_ACT)) ? tia_raw : 0;
                double y = 0.0;
                #pragma unroll 1
                for (int g = 0; g < 12; ++g) y += u.ey[g][lane];
                ATOM_E[static_cast<int64_t>(ag)] = y + static_cast<double>(FB3_val) + OUT_BIAS[tia];
            }
        }
        __syncthreads();
    }

    // B2: [ATOMS, 96] x FW2_T + FW3 -> * d1
    {
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float w3 = k2_smemw_column(FW3 + nbase, r);
            acc0[r] = w3;
            if constexpr (ATOMS == 32) acc1[r] = w3;
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW2_T), 96, 96);
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_act[(nbase + r) * S_STRIDE + a0] = acc0[r] * d1_0[r];
        if constexpr (ATOMS == 32) s_act[(nbase + r) * S_STRIDE + a1] = acc1[r] * d1_1[r];
    }
    __syncthreads();

    // B1: [ATOMS, 96] x FW1_T + acc(residual) -> * d0
    gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW1_T), 96, 96);
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_act[(nbase + r) * S_STRIDE + a0] = acc0[r] * d0_0[r];
        if constexpr (ATOMS == 32) s_act[(nbase + r) * S_STRIDE + a1] = acc1[r] * d0_1[r];
    }
    __syncthreads();

    // B0: [ATOMS, 96] x FW0_S62_T64 ([96, 64]) -> 8 half-warps (grp=0..7) x 8 cols = 64 cols!
    {
        const gvec4* W0T = desc_ptr<const gvec4*>(DESC, DESC_FW0_S62_T64);
        const int row64  = tid >> 4;          // 0..7 for tid < 128
        const int cv4_64 = tid & 15;          // 0..15
        const int gw64   = cv4_64 >> 1;       // 0..7
        const int cb64   = (cv4_64 & 1) << 2; // 0 or 4
        const int sw_wr64 = row64 * 104 + cb64 * 13 + gw64;
        if (tid < 128) {
            fvec4 wv = W0T[row64 * 16 + cv4_64];
            u.sw[sw_wr64 + 0]  = wv.x;
            u.sw[sw_wr64 + 13] = wv.y;
            u.sw[sw_wr64 + 26] = wv.z;
            u.sw[sw_wr64 + 39] = wv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc0[r] = 0.0f;
            if constexpr (ATOMS == 32) acc1[r] = 0.0f;
        }
        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < 96; k0 += 8) {
            fvec4 next_wv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (k0 + 8 < 96 && tid < 128) {
                next_wv = W0T[(k0 + 8 + row64) * 16 + cv4_64];
            }
            if (grp < 8) {
                const float* pa = s_act + k0 * S_STRIDE + a0;
                const float* pw = u.sw + buf * SW_BUF_STRIDE + grp;
                #pragma unroll 2
                for (int kk = 0; kk < 8; ++kk) {
                    float x0 = pa[0];
                    float w0 = pw[0],  w1 = pw[13], w2 = pw[26], w3 = pw[39];
                    float w4 = pw[52], w5 = pw[65], w6 = pw[78], w7 = pw[91];
                    acc0[0] = fmaf(x0, w0, acc0[0]); acc0[1] = fmaf(x0, w1, acc0[1]);
                    acc0[2] = fmaf(x0, w2, acc0[2]); acc0[3] = fmaf(x0, w3, acc0[3]);
                    acc0[4] = fmaf(x0, w4, acc0[4]); acc0[5] = fmaf(x0, w5, acc0[5]);
                    acc0[6] = fmaf(x0, w6, acc0[6]); acc0[7] = fmaf(x0, w7, acc0[7]);
                    if constexpr (ATOMS == 32) {
                        float x1 = pa[16];
                        acc1[0] = fmaf(x1, w0, acc1[0]); acc1[1] = fmaf(x1, w1, acc1[1]);
                        acc1[2] = fmaf(x1, w2, acc1[2]); acc1[3] = fmaf(x1, w3, acc1[3]);
                        acc1[4] = fmaf(x1, w4, acc1[4]); acc1[5] = fmaf(x1, w5, acc1[5]);
                        acc1[6] = fmaf(x1, w6, acc1[6]); acc1[7] = fmaf(x1, w7, acc1[7]);
                    }
                    pa += S_STRIDE;
                    pw += 104;
                }
            }
            if (k0 + 8 < 96) {
                int nb = buf ^ 1;
                if (tid < 128) {
                    int dst = nb * SW_BUF_STRIDE + sw_wr64;
                    u.sw[dst + 0]  = next_wv.x;
                    u.sw[dst + 13] = next_wv.y;
                    u.sw[dst + 26] = next_wv.z;
                    u.sw[dst + 39] = next_wv.w;
                }
                __syncthreads();
                buf = nb;
            }
        }
        __syncthreads();
        if (grp < 8) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_act[(nbase + r) * S_STRIDE + a0] = acc0[r];
                if constexpr (ATOMS == 32) s_act[(nbase + r) * S_STRIDE + a1] = acc1[r];
            }
        }
    }
    __syncthreads();

    // Stage C: ALL 6 warps in parallel run proven 32-lane ReadoutFwd + ReadoutBwd!
    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    #pragma unroll 1
    for (int aa = wid; aa < ATOMS; aa += 6) {
        int ag = base + aa;
        bool val_a = (ag < N);
        int64_t ag64 = val_a ? static_cast<int64_t>(ag) : 0;
        float* rw    = u.ro[wid];
        float* gd    = rw;        // [64]
        float* dfact = rw + 64;   // [88] (df_tmp[62] during fwd, act_w[0..87] during bwd!)
        float* sm    = rw + 152;  // [32]
        float* sm0   = rw + 184;  // [12]
        float* svt   = rw + 196;  // [32]
        float* spq   = rw + 228;  // [12]
        float* su    = rw + 240;  // [24] (ends at 264!)
        gd[lane] = s_act[lane * S_STRIDE + aa];
        if (lane < 30) gd[32 + lane] = s_act[(32 + lane) * S_STRIDE + aa];
        __syncwarp(0xffffffffu);
        k2_readout_fwd_wave32<true>(
            RED + ag64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            dfact, sm, sm0, svt, spq, su
        );
        __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(
            gd, s_a1, s_a2, s_wp2, sm, sm0, svt, spq, su, dfact,
            G_RED + ag64 * 48, lane, val_a
        );
        __syncwarp(0xffffffffu);
    }
}

// ===========================================================================
// Wave 7 (:v4-rc1) Newton-3rd-Law Zero-G_RED[j]-Gather K3 Spline Core
//   - Single-sided force g_ij = dE_i/dr_ij (0 G_RED[j] loads, 0 s_sc_ji/s_sh_ji)
//   - Exact 2^32 fixed-point unsigned 64-bit native atomicAdd on SoA F_I64[4, P]
//   - Self-image (j == i): skips force update (exact 0), preserves exact FP64 virial
// ===========================================================================
template <int ATOMS_PER_CTA, bool DO_VIRIAL>
__device__ __forceinline__ void k3_nogredj_spline_core(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG,
    int N, int T_ACT, int CAP, int NS
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int i = static_cast<int>(blockIdx.x) * ATOMS_PER_CTA + wid;
    if (i >= N) return;
    const int64_t i64 = static_cast<int64_t>(i);
    const int row = i * CAP;
    const int64_t p_stride = static_cast<int64_t>((N + 31) & ~31);

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32* __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32* __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gfloat* __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    unsigned long long* __restrict__ F_I64 = desc_ptr<unsigned long long*>(DESC, DESC_F_I64);
    gdouble* __restrict__ VIR_SOA          = DO_VIRIAL ? desc_ptr<gdouble*>(DESC, DESC_VIR_SOA) : nullptr;

    __shared__ __align__(16) float s_sc_ij[ATOMS_PER_CTA][64];
    __shared__ __align__(16) float s_sh_ij[ATOMS_PER_CTA][64];
    __shared__ __align__(16) float s_gi[ATOMS_PER_CTA][48];

    int ti_raw = ATYPE[i];
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;
    double xi = X_IN[3 * i64 + 0];
    double yi = X_IN[3 * i64 + 1];
    double zi = X_IN[3 * i64 + 2];
    for (int k = lane; k < 48; k += 32) s_gi[wid][k] = G_RED[48 * i64 + k];
    int film_len = 8 * T_ACT;
    for (int k = lane; k < film_len; k += 32) {
        int ij_idx = (ti * T_ACT + (k >> 3)) * 8 + (k & 7);
        s_sc_ij[wid][k] = SCALE8[ij_idx];
        s_sh_ij[wid][k] = SHIFT8[ij_idx];
    }
    __syncwarp(0xffffffffu);

    int act_raw = ACT_CNT[i];
    int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
    unsigned long long ax = 0ULL, ay = 0ULL, az = 0ULL;
    double vw0 = 0.0, vw1 = 0.0, vw2 = 0.0;
    double vw3 = 0.0, vw4 = 0.0, vw5 = 0.0;
    double vw6 = 0.0, vw7 = 0.0, vw8 = 0.0;
    const float FSCALE = 4294967296.0f;  // 2^32 exact power-of-two scale (res 2.33e-10 eV/A)
    const float FCAP   = 2097152.0f;     // 2^21 eV/A ceiling (512 * 2^53 = 2^62 < INT64_MAX)

    #pragma unroll 1
    for (int e = lane; e < act_cnt; e += 32) {
        uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
        int j   = static_cast<int>((ap >> 10) & 16383u);
        int sid = static_cast<int>(ap & 1023u);
        int tj  = static_cast<int>(ap >> 24);
        if (static_cast<uint32_t>(j) >= static_cast<uint32_t>(N)
            || static_cast<uint32_t>(sid) >= static_cast<uint32_t>(NS)) {
            if (FLAG != nullptr) atomicMax(FLAG, 3);
            atomicAdd(F_I64 + 3 * p_stride + i64, 1ULL);
            if constexpr (DO_VIRIAL) {
                const double qnan = __hiloint2double(0x7ff80000, 0x00000000);
                vw0 = qnan; vw1 = qnan; vw2 = qnan;
                vw3 = qnan; vw4 = qnan; vw5 = qnan;
                vw6 = qnan; vw7 = qnan; vw8 = qnan;
            }
            continue;
        }
        if (static_cast<uint32_t>(tj) >= static_cast<uint32_t>(T_ACT)) tj = 0;
        double d0 = (X_IN[3 * j + 0] - xi) + SHIFTS[3 * sid + 0];
        double d1 = (X_IN[3 * j + 1] - yi) + SHIFTS[3 * sid + 1];
        double d2 = (X_IN[3 * j + 2] - zi) + SHIFTS[3 * sid + 2];
        float dx = static_cast<float>(d0), dy = static_cast<float>(d1), dz = static_cast<float>(d2);
        float r = sqrtf((dx * dx + dy * dy + dz * dz) + 1.0e-14f);
        float inv = 1.0f / r;
        float x = dx * inv, y = dy * inv, z = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u3 = u2 * uc; float u4 = u2 * u2; float xx2 = xx * xx;
        float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
        float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float s;
        int bin = spline_bin_and_s(r, s);
        float s15 = 1.5f * s; float s2 = 2.0f * s;
        const gvec4* sp = SPLINE_TAB + bin * 8;
        int col = 8 * tj;
        float Bi[4], dBi[4];
        float gc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            asm volatile("" ::: "memory");
            fvec4 qc = sp[c];
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = s_sc_ij[wid][col + c];
            float Ri = fmaf(p, si, s_sh_ij[wid][col + c]);
            float Ai = env * Ri;
            float dAi = fmaf(de, Ri, env * si * dp);
            gc = fmaf(s_gi[wid][32 + c], dAi, gc);
            Bi[c] = env * Ai;
            dBi[c] = fmaf(de, Ai, env * dAi);
        }
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        const float sq3 = 1.7320508075688772f;
        const volatile float* sg = s_gi[wid];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float h = harmonic_lane(l, x, y, z);
            float vi0 = sg[4 * l + 0];
            float vi1 = sg[4 * l + 1];
            float vi2 = sg[4 * l + 2];
            float vi3 = sg[4 * l + 3];
            float cb = vi0 * Bi[0] + vi1 * Bi[1] + vi2 * Bi[2] + vi3 * Bi[3];
            float dl = vi0 * dBi[0] + vi1 * dBi[1] + vi2 * dBi[2] + vi3 * dBi[3];
            gc = fmaf(h, dl, gc);
            if (l == 0) gx = cb;
            if (l == 1) gy = cb;
            if (l == 2) gz = cb;
            if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
            if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
            if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
            if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
            if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            asm volatile("" ::: "memory");
            int c = 4 + k; fvec4 qc = sp[c];
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = s_sc_ij[wid][col + c];
            float Ri = fmaf(p, si, s_sh_ij[wid][col + c]);
            gc = fmaf(s_gi[wid][32 + c], fmaf(de, Ri, env * si * dp), gc);
        }
        gc = fmaf(2.0f * env * s_gi[wid][40] + 4.0f * (env * env * env) * s_gi[wid][41], de, gc);
        float dot = gx * x + gy * y + gz * z;
        float fx = gc * x + (gx - dot * x) * inv;
        float fy = gc * y + (gy - dot * y) * inv;
        float fz = gc * z + (gz - dot * z) * inv;

        if (!(fabsf(fx) <= FCAP && fabsf(fy) <= FCAP && fabsf(fz) <= FCAP)) {
            if (FLAG != nullptr) atomicMax(FLAG, 3);
            atomicAdd(F_I64 + 3 * p_stride + i64, 1ULL);
            if (j != i) atomicAdd(F_I64 + 3 * p_stride + static_cast<int64_t>(j), 1ULL);
            if constexpr (DO_VIRIAL) {
                const double qnan = __hiloint2double(0x7ff80000, 0x00000000);
                vw0 = qnan; vw1 = qnan; vw2 = qnan;
                vw3 = qnan; vw4 = qnan; vw5 = qnan;
                vw6 = qnan; vw7 = qnan; vw8 = qnan;
            }
            continue;
        }
        if constexpr (DO_VIRIAL) {
            double fx64 = static_cast<double>(fx);
            double fy64 = static_cast<double>(fy);
            double fz64 = static_cast<double>(fz);
            vw0 += d0 * fx64; vw1 += d0 * fy64; vw2 += d0 * fz64;
            vw3 += d1 * fx64; vw4 += d1 * fy64; vw5 += d1 * fz64;
            vw6 += d2 * fx64; vw7 += d2 * fy64; vw8 += d2 * fz64;
        }
        if (j != i) {
            unsigned long long qx = f32_to_u64_rn(fx * FSCALE);
            unsigned long long qy = f32_to_u64_rn(fy * FSCALE);
            unsigned long long qz = f32_to_u64_rn(fz * FSCALE);
            ax += qx; ay += qy; az += qz;
            int64_t j64 = static_cast<int64_t>(j);
            atomicAdd(F_I64 + j64, 0ULL - qx);
            atomicAdd(F_I64 + p_stride + j64, 0ULL - qy);
            atomicAdd(F_I64 + 2 * p_stride + j64, 0ULL - qz);
        }
    }
    ax = wsum_u64_3arg(ax); ay = wsum_u64_3arg(ay); az = wsum_u64_3arg(az);
    if (lane == 0 && (ax != 0ULL || ay != 0ULL || az != 0ULL)) {
        atomicAdd(F_I64 + i64, ax);
        atomicAdd(F_I64 + p_stride + i64, ay);
        atomicAdd(F_I64 + 2 * p_stride + i64, az);
    }
    if constexpr (DO_VIRIAL) {
        vw0 = wsum64_3arg(vw0); vw1 = wsum64_3arg(vw1); vw2 = wsum64_3arg(vw2);
        vw3 = wsum64_3arg(vw3); vw4 = wsum64_3arg(vw4); vw5 = wsum64_3arg(vw5);
        vw6 = wsum64_3arg(vw6); vw7 = wsum64_3arg(vw7); vw8 = wsum64_3arg(vw8);
        if (lane == 0) {
            int64_t n64 = static_cast<int64_t>(N);
            VIR_SOA[0 * n64 + i64] = -vw0; VIR_SOA[1 * n64 + i64] = -vw1; VIR_SOA[2 * n64 + i64] = -vw2;
            VIR_SOA[3 * n64 + i64] = -vw3; VIR_SOA[4 * n64 + i64] = -vw4; VIR_SOA[5 * n64 + i64] = -vw5;
            VIR_SOA[6 * n64 + i64] = -vw6; VIR_SOA[7 * n64 + i64] = -vw7; VIR_SOA[8 * n64 + i64] = -vw8;
        }
    }
}

template <bool IS_FINAL>
__device__ __forceinline__ void k4_baoab_unpack_core(
    const double* __restrict__ X_IN,
    const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N, int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    int i = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
    if (i >= N) return;
    int64_t i64 = static_cast<int64_t>(i);
    int64_t p_stride = static_cast<int64_t>((N + 31) & ~31);
    unsigned long long* __restrict__ F_I64 = desc_ptr<unsigned long long*>(DESC, DESC_F_I64);

    // Load fixed-point forces & per-atom error row and immediately zero F_I64 in-place (0 extra memset launches!)
    unsigned long long ux   = F_I64[i64];
    unsigned long long uy   = F_I64[p_stride + i64];
    unsigned long long uz   = F_I64[2 * p_stride + i64];
    unsigned long long ubad = F_I64[3 * p_stride + i64];
    F_I64[i64]                = 0ULL;
    F_I64[p_stride + i64]     = 0ULL;
    F_I64[2 * p_stride + i64] = 0ULL;
    F_I64[3 * p_stride + i64] = 0ULL;

    const double INV_FSCALE = 1.0 / 4294967296.0;  // exact 2^-32
    double fx = static_cast<double>(static_cast<int64_t>(ux)) * INV_FSCALE;
    double fy = static_cast<double>(static_cast<int64_t>(uy)) * INV_FSCALE;
    double fz = static_cast<double>(static_cast<int64_t>(uz)) * INV_FSCALE;
    if (ubad != 0ULL) {
        if (FLAG != nullptr) atomicMax(FLAG, 3);
        const double qnan = __hiloint2double(0x7ff80000, 0x00000000);
        fx = qnan; fy = qnan; fz = qnan;
    }

    double xi = X_IN[3 * i64 + 0];
    double yi = X_IN[3 * i64 + 1];
    double zi = X_IN[3 * i64 + 2];

    int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;
    int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;
    int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;
    k3_write_forces_or_baoab<true, IS_FINAL>(
        i, i64, xi, yi, zi, fx, fy, fz,
        FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
        SUB_STEP, ADVANCE_STEPS, accum_ke, check_disp, write_forces
    );
}

}  // namespace

// Parameter size: K2 = 36 B (identical to all existing K2 kernels)
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 10
extern "C" __global__ __launch_bounds__(192, 3) void dpa4c_k2_a32w6_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_smemw_core<32, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(192, 3) void dpa4c_k2_a32w6_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_smemw_core<32, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(192, 4) void dpa4c_k2_a16w6_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_smemw_core<16, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(192, 4) void dpa4c_k2_a16w6_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_smemw_core<16, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

// Parameter size: K3_noGredJ = 56 B (5 ptrs + 4 ints)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_nogredj_spline_b128_x4(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_nogredj_spline_core<4, false>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k3_nogredj_spline_b64_x2(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_nogredj_spline_core<2, false>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_nogredj_spline_efv_v1_b128_x4(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_nogredj_spline_core<4, true>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }

// Parameter size: K4_baoab_unpack = 136 B (15 ptrs + 4 ints)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k4_baoab_unpack_f0_b128(
    const double* __restrict__ X_IN, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT, const double* __restrict__ X_REF,
    double* __restrict__ VEL, const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP, int32_t* __restrict__ FLAG,
    int N, int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    k4_baoab_unpack_core<false>(
        X_IN, DESC, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, N, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS
    );
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_k4_baoab_unpack_f1_b128(
    const double* __restrict__ X_IN, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT, const double* __restrict__ X_REF,
    double* __restrict__ VEL, const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP, int32_t* __restrict__ FLAG,
    int N, int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    k4_baoab_unpack_core<true>(
        X_IN, DESC, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, N, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS
    );
}

// Parameter size: K4_efv_unpack = 20 B (2 ptrs + 1 int)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k4_efv_unpack_b128(
    const uint64_t* __restrict__ DESC, double* __restrict__ FORCE_OUT, int N
) {
    int i = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
    if (i >= N) return;
    int64_t i64 = static_cast<int64_t>(i);
    int64_t p_stride = static_cast<int64_t>((N + 31) & ~31);
    unsigned long long* __restrict__ F_I64 = desc_ptr<unsigned long long*>(DESC, DESC_F_I64);
    unsigned long long ux   = F_I64[i64];
    unsigned long long uy   = F_I64[p_stride + i64];
    unsigned long long uz   = F_I64[2 * p_stride + i64];
    unsigned long long ubad = F_I64[3 * p_stride + i64];
    F_I64[i64]                = 0ULL;
    F_I64[p_stride + i64]     = 0ULL;
    F_I64[2 * p_stride + i64] = 0ULL;
    F_I64[3 * p_stride + i64] = 0ULL;
    const double INV_FSCALE = 1.0 / 4294967296.0;
    if (ubad != 0ULL) {
        const double qnan = __hiloint2double(0x7ff80000, 0x00000000);
        FORCE_OUT[3 * i64 + 0] = qnan;
        FORCE_OUT[3 * i64 + 1] = qnan;
        FORCE_OUT[3 * i64 + 2] = qnan;
    } else {
        FORCE_OUT[3 * i64 + 0] = static_cast<double>(static_cast<int64_t>(ux)) * INV_FSCALE;
        FORCE_OUT[3 * i64 + 1] = static_cast<double>(static_cast<int64_t>(uy)) * INV_FSCALE;
        FORCE_OUT[3 * i64 + 2] = static_cast<double>(static_cast<int64_t>(uz)) * INV_FSCALE;
    }
}

// Plan-B Non-Atomic K3_x4 v2 (use_jet=15): hoisted G_RED[j] prefetch + minimal anti-BST4 fences
// Parameter size: 164 B (exact K3 BAOAB schema)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_spline_1te_baoab_f0_b128_x4_v2(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int i = static_cast<int>(blockIdx.x) * 4 + wid;
    const bool active_atom = (i < N);
    int64_t i64 = active_atom ? static_cast<int64_t>(i) : 0;
    int row = active_atom ? (i * CAP) : 0;

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32* __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32* __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gfloat* __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);

    __shared__ __align__(16) float s_sc_ij[4][64];
    __shared__ __align__(16) float s_sh_ij[4][64];
    __shared__ __align__(16) float s_sc_ji[4][64];
    __shared__ __align__(16) float s_sh_ji[4][64];
    __shared__ __align__(16) float s_gi[4][48];
    __shared__ __align__(16) double s_f64[4][4];
    __shared__ __align__(16) double s_xyz[4][3];

    if (active_atom) {
        int ti = ATYPE[i];
        if (static_cast<uint32_t>(ti) >= static_cast<uint32_t>(T_ACT)) ti = 0;
        double xi = X_IN[3 * i64 + 0];
        double yi = X_IN[3 * i64 + 1];
        double zi = X_IN[3 * i64 + 2];
        if (lane == 0) { s_xyz[wid][0] = xi; s_xyz[wid][1] = yi; s_xyz[wid][2] = zi; }
        for (int k = lane; k < 48; k += 32) s_gi[wid][k] = G_RED[48 * i64 + k];
        int film_len = 8 * T_ACT;
        for (int k = lane; k < film_len; k += 32) {
            int tj = k >> 3; int c = k & 7;
            int ij_idx = (ti * T_ACT + tj) * 8 + c;
            int ji_idx = (tj * T_ACT + ti) * 8 + c;
            s_sc_ij[wid][k] = SCALE8[ij_idx]; s_sh_ij[wid][k] = SHIFT8[ij_idx];
            s_sc_ji[wid][k] = SCALE8[ji_idx]; s_sh_ji[wid][k] = SHIFT8[ji_idx];
        }
        __syncwarp(0xffffffffu);

        int act_raw = ACT_CNT[i];
        int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
        double ax = 0.0, ay = 0.0, az = 0.0;
        #pragma unroll 1
        for (int e = lane; e < act_cnt; e += 32) {
            uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
            int j = static_cast<int>((ap >> 10) & 16383u);
            int sid = static_cast<int>(ap & 1023u);
            int tj = static_cast<int>(ap >> 24);
            if (j >= N || sid >= NS) continue;
            if (tj >= T_ACT) tj = 0;
            // Hoist G_RED[j] scalar gradient prefetch ahead of geometry & spline math!
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j);
            fvec4 js0 = gj[8];
            double d0 = (X_IN[3 * j + 0] - xi) + SHIFTS[3 * sid + 0];
            double d1 = (X_IN[3 * j + 1] - yi) + SHIFTS[3 * sid + 1];
            double d2 = (X_IN[3 * j + 2] - zi) + SHIFTS[3 * sid + 2];
            float dx = static_cast<float>(d0), dy = static_cast<float>(d1), dz = static_cast<float>(d2);
            float r = sqrtf((dx * dx + dy * dy + dz * dz) + 1.0e-14f);
            float inv = 1.0f / r;
            float x = dx * inv, y = dy * inv, z = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc; float u3 = u2 * uc; float u4 = u2 * u2; float xx2 = xx * xx;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = spline_bin_and_s(r, s);
            float s15 = 1.5f * s; float s2 = 2.0f * s;
            const gvec4* sp = SPLINE_TAB + bin * 8;
            int col = 8 * tj;
            const volatile float* sc_ij_p = s_sc_ij[wid] + col;
            const volatile float* sh_ij_p = s_sh_ij[wid] + col;
            const volatile float* sc_ji_p = s_sc_ji[wid] + col;
            const volatile float* sh_ji_p = s_sh_ji[wid] + col;
            float Bi[4], Bj[4], dBi[4], dBj[4];
            float gc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                asm volatile("" ::: "memory");
                fvec4 qc = sp[c];
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float si = sc_ij_p[c], sj = sc_ji_p[c];
                float Ri = fmaf(p, si, sh_ij_p[c]);
                float Rj = fmaf(p, sj, sh_ji_p[c]);
                float Ai = env * Ri, Aj = env * Rj;
                float dAi = fmaf(de, Ri, env * si * dp);
                float dAj = fmaf(de, Rj, env * sj * dp);
                gc = fmaf(s_gi[wid][32 + c], dAi, gc);
                gc = fmaf(js0[c], dAj, gc);
                Bi[c] = env * Ai; Bj[c] = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi); dBj[c] = fmaf(de, Aj, env * dAj);
            }
            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            const volatile float* sg = s_gi[wid];
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float h = harmonic_lane(l, x, y, z);
                float sign = (l < 3) ? -1.0f : 1.0f;
                float vi0 = sg[4 * l + 0], vi1 = sg[4 * l + 1], vi2 = sg[4 * l + 2], vi3 = sg[4 * l + 3];
                fvec4 vj = gj[l];
                float cb = (vi0 * Bi[0] + vi1 * Bi[1] + vi2 * Bi[2] + vi3 * Bi[3])
                         + sign * (vj.x * Bj[0] + vj.y * Bj[1] + vj.z * Bj[2] + vj.w * Bj[3]);
                float dl = (vi0 * dBi[0] + vi1 * dBi[1] + vi2 * dBi[2] + vi3 * dBi[3])
                         + sign * (vj.x * dBj[0] + vj.y * dBj[1] + vj.z * dBj[2] + vj.w * dBj[3]);
                gc = fmaf(h, dl, gc);
                if (l == 0) gx = cb;
                if (l == 1) gy = cb;
                if (l == 2) gz = cb;
                if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
                if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
                if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
                if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
                if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
            }
            fvec4 js1 = gj[9];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                asm volatile("" ::: "memory");
                int c = 4 + k; fvec4 qc = sp[c];
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float si = sc_ij_p[c], sj = sc_ji_p[c];
                float Ri = fmaf(p, si, sh_ij_p[c]);
                float Rj = fmaf(p, sj, sh_ji_p[c]);
                gc = fmaf(s_gi[wid][32 + c], fmaf(de, Ri, env * si * dp), gc);
                gc = fmaf(js1[k], fmaf(de, Rj, env * sj * dp), gc);
            }
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j + 40);
            gc = fmaf(2.0f * env * (s_gi[wid][40] + jd.x) + 4.0f * (env * env * env) * (s_gi[wid][41] + jd.y), de, gc);
            float dot = gx * x + gy * y + gz * z;
            ax += static_cast<double>(gc * x + (gx - dot * x) * inv);
            ay += static_cast<double>(gc * y + (gy - dot * y) * inv);
            az += static_cast<double>(gc * z + (gz - dot * z) * inv);
        }
        ax = wsum64_3arg(ax); ay = wsum64_3arg(ay); az = wsum64_3arg(az);
        if (lane == 0) { s_f64[wid][0] = ax; s_f64[wid][1] = ay; s_f64[wid][2] = az; }
    }
    __syncthreads();
    if (tid < 4) {
        int atom_id = static_cast<int>(blockIdx.x) * 4 + tid;
        if (atom_id < N) {
            int64_t a64 = static_cast<int64_t>(atom_id);
            int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;
            int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;
            int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;
            k3_write_forces_or_baoab<true, false>(
                atom_id, a64, s_xyz[tid][0], s_xyz[tid][1], s_xyz[tid][2],
                s_f64[tid][0], s_f64[tid][1], s_f64[tid][2],
                FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
                KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
                SUB_STEP, ADVANCE_STEPS, accum_ke, check_disp, write_forces
            );
        }
    }
}

// ===========================================================================
// Kernel 4: Deterministic Tree FP64 Reduction for Energy + 3x3 Virial
// Parameter size: 3 ptrs (24 B) + 3 ints (12 B) = 36 B (0 padding)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_k4_reduce_ev(
    const uint64_t* __restrict__ DESC,
    double* __restrict__ E_OUT,
    double* __restrict__ V_OUT,
    int N,
    int DO_ENERGY,
    int DO_VIRIAL
) {
    if (N <= 0) return;
    int pid = blockIdx.x;
    int t = threadIdx.x;
    __shared__ __align__(16) double s_buf[256];

    const gdouble* ATOM_E = desc_ptr<const gdouble*>(DESC, DESC_ATOM_E);
    const gdouble* VIR_SOA = desc_ptr<const gdouble*>(DESC, DESC_VIR_SOA);

    const gdouble* src = nullptr;
    double* dst = nullptr;
    if (DO_ENERGY && pid == 0) {
        src = ATOM_E;
        dst = E_OUT;
    } else if (DO_VIRIAL) {
        int comp = DO_ENERGY ? (pid - 1) : pid;
        if (comp >= 0 && comp < 9) {
            src = VIR_SOA + static_cast<int64_t>(comp) * N;
            dst = V_OUT + comp;
        }
    }
    if (src == nullptr) return;

    double acc = 0.0;
    for (int idx = t; idx < N; idx += 256) {
        acc += src[idx];
    }
    s_buf[t] = acc;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (t < d) s_buf[t] += s_buf[t + d];
        __syncthreads();
    }
    if (t == 0) *dst = s_buf[0];
}
#endif

// ===========================================================================
// Wave 8 (:v5, ABI 2613) Vectorized Double-Buffered K2_T4X4 Family (M = 8, 16, 32)
//   - M=32: 192T (6W), 4x4/th (8.0 FMAs/LDS), s_act[96*32], s_ro[32][108] saved, 38,688 B LMS (4 CTAs/MP)
//   - M=16:  96T (3W), 4x4/th (8.0 FMAs/LDS), s_act[96*20], s_ro[16][108] saved, 27,104 B LMS (7 CTAs/MP)
//   - M=8 :  96T (3W), 4x2/th (4.0 FMAs/LDS), s_act[96*12], s_ro[ 8][108] saved, 20,544 B LMS (9 CTAs/MP)
//   - Zero LMS bank conflicts, 0 duplicate ReadoutFwd, 0 GEMM SHFL, 0 B512, 0 BST4, 0 B spill!
// ===========================================================================
namespace {

template <int ATOMS, bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_t4x4_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    int N,
    int T_ACT
) {
    static_assert(ATOMS == 8 || ATOMS == 16 || ATOMS == 32, "Supported ATOMS: 8, 16, or 32");
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    constexpr int NW       = (ATOMS == 32) ? 6 : 3;
    constexpr int M_STRIDE = (ATOMS == 32) ? 32 : ((ATOMS == 16) ? 20 : 12);
    constexpr int NC       = (ATOMS == 8) ? 2 : 4;
    constexpr int NW_B0    = (ATOMS == 32) ? 4 : 2;
    constexpr int ROW_STEP = (NW == 6) ? 8 : 4;
    constexpr int W_ITERS  = 16 / ROW_STEP;  // 2 for M32 (192T), 4 for M16/M8 (96T)

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int m_grp = (ATOMS == 32) ? (lane & 7) : ((ATOMS == 16) ? (lane & 3) : (lane & 1));
    const int n_sub = (ATOMS == 32) ? (lane >> 3) : ((ATOMS == 16) ? (lane >> 2) : (lane >> 1));
    const int m0    = m_grp * 4;
    const int n0    = wid * ((ATOMS == 32) ? 16 : 32) + n_sub * NC;
    const int base  = static_cast<int>(blockIdx.x) * ATOMS;

    __shared__ __align__(16) float   s_act[96 * M_STRIDE];
    __shared__ __align__(16) float   s_ro[ATOMS][108];
    __shared__ __align__(16) float   s_a1[16];
    __shared__ __align__(16) float   s_a2[16];
    __shared__ __align__(16) float   s_wp2[8];
    __shared__ __align__(16) int32_t s_ti[ATOMS];
    union T4x4Stage {
        float sw[2 * 16 * 96];      // 12,288 B: double-buffered [2][16][96] (or [2][16][64] for B0)
        float ro_tmp[NW][152];      // <= 3,648 B: df[64] + act_w[88] per warp
        __align__(16) double ey[11][ATOMS / 4][6];
    };
    __shared__ __align__(16) T4x4Stage u;

    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);

    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    if (tid < ATOMS) {
        int ag = base + tid;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[tid] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncthreads();

    // Stage A: Parallel Wave32 ReadoutFwd across all NW warps (saves s_ro[aa] for Stage C!)
    #pragma unroll 1
    for (int aa = wid; aa < ATOMS; aa += NW) {
        int ag = base + aa;
        int64_t ag64 = (ag < N) ? static_cast<int64_t>(ag) : 0;
        float* df = u.ro_tmp[wid];
        float* ro = s_ro[aa];  // sm[0..31], svt[32..63], su[64..87], sm0[88..95], inv/pq[96..107]
        k2_readout_fwd_wave32<true>(
            RED + ag64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            df, ro + 0, ro + 88, ro + 32, ro + 96, ro + 64
        );
        __syncwarp(0xffffffffu);
        s_act[lane * M_STRIDE + aa] = df[lane];
        s_act[(32 + lane) * M_STRIDE + aa] = (lane < 30) ? df[32 + lane] : 0.0f;
        __syncwarp(0xffffffffu);
    }
    __syncthreads();

    // Stage B: 6-GEMM Vectorized Double-Buffered FittingNet (K_TILE = 16)
    const int r0_96 = tid / 24;          // 0..7 (M32) or 0..3 (M16/M8)
    const int c4_96 = tid - r0_96 * 24;  // 0..23

    float acc[4][NC];
    float d0[4][NC];
    float d1[4][NC];

    auto gemm96 = [&](const gvec4* __restrict__ W, int K_pad, int K_valid) {
        fvec4* sw_v4 = reinterpret_cast<fvec4*>(u.sw);
        #pragma unroll
        for (int p = 0; p < W_ITERS; ++p) {
            int rk = r0_96 + p * ROW_STEP;
            sw_v4[rk * 24 + c4_96] = (rk < K_valid) ? W[rk * 24 + c4_96] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        }
        __syncthreads();
        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K_pad; k0 += 16) {
            fvec4 pref[W_ITERS];
            if (k0 + 16 < K_pad) {
                #pragma unroll
                for (int p = 0; p < W_ITERS; ++p) {
                    int nk = k0 + 16 + r0_96 + p * ROW_STEP;
                    pref[p] = (nk < K_valid) ? W[nk * 24 + c4_96] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
            const float* pa = s_act + k0 * M_STRIDE + m0;
            const float* pw = u.sw + buf * (16 * 96) + n0;
            #pragma unroll 2
            for (int kk = 0; kk < 16; ++kk) {
                fvec4 a = *reinterpret_cast<const fvec4*>(pa);
                if constexpr (NC == 4) {
                    fvec4 b = *reinterpret_cast<const fvec4*>(pw);
                    acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
                    acc[0][2] = fmaf(a.x, b.z, acc[0][2]); acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
                    acc[1][0] = fmaf(a.y, b.x, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
                    acc[1][2] = fmaf(a.y, b.z, acc[1][2]); acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
                    acc[2][0] = fmaf(a.z, b.x, acc[2][0]); acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
                    acc[2][2] = fmaf(a.z, b.z, acc[2][2]); acc[2][3] = fmaf(a.z, b.w, acc[2][3]);
                    acc[3][0] = fmaf(a.w, b.x, acc[3][0]); acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
                    acc[3][2] = fmaf(a.w, b.z, acc[3][2]); acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
                } else {
                    fvec2 b = *reinterpret_cast<const fvec2*>(pw);
                    acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
                    acc[1][0] = fmaf(a.y, b.x, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
                    acc[2][0] = fmaf(a.z, b.x, acc[2][0]); acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
                    acc[3][0] = fmaf(a.w, b.x, acc[3][0]); acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
                }
                pa += M_STRIDE;
                pw += 96;
            }
            if (k0 + 16 < K_pad) {
                int nb = buf ^ 1;
                fvec4* dst_v4 = sw_v4 + nb * (16 * 24);
                #pragma unroll
                for (int p = 0; p < W_ITERS; ++p) {
                    dst_v4[(r0_96 + p * ROW_STEP) * 24 + c4_96] = pref[p];
                }
                __syncthreads();
                buf = nb;
            }
        }
    };

    // F0: [ATOMS, 62] x [62, 96] + B0_TYPE[ti]
    {
        const gfloat* B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const gfloat* bp = B0_TYPE + static_cast<int64_t>(s_ti[m0 + r]) * 96 + n0;
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[r][c] = bp[c];
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW0_S62), 64, 62);
    }
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        float h_tmp[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float z = acc[r][c];
            float s = sigmoid_fast(z);
            h_tmp[r] = z * s;
            d0[r][c] = s * (1.0f + z * (1.0f - s));
        }
        *reinterpret_cast<fvec4*>(s_act + (n0 + c) * M_STRIDE + m0) = fvec4{h_tmp[0], h_tmp[1], h_tmp[2], h_tmp[3]};
    }
    __syncthreads();

    // F1: [ATOMS, 96] x [96, 96] + FB1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float b = FB1[n0 + c];
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[r][c] = b;
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW1), 96, 96);
    }
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        fvec4 h0v = *reinterpret_cast<const fvec4*>(s_act + (n0 + c) * M_STRIDE + m0);
        float h_tmp[4];
        float h0a[4] = {h0v.x, h0v.y, h0v.z, h0v.w};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float z = acc[r][c];
            float s = sigmoid_fast(z);
            h_tmp[r] = z * s + h0a[r];
            d1[r][c] = s * (1.0f + z * (1.0f - s));
        }
        *reinterpret_cast<fvec4*>(s_act + (n0 + c) * M_STRIDE + m0) = fvec4{h_tmp[0], h_tmp[1], h_tmp[2], h_tmp[3]};
    }
    __syncthreads();

    // F2: [ATOMS, 96] x [96, 96] + FB2 -> optional FP64 energy + initial backward gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float b = FB2[n0 + c];
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[r][c] = b;
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW2), 96, 96);
    }
    __syncthreads();
    {
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        double yp[4] = {};
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float w3 = FW3[n0 + c];
            fvec4 h1v = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (COMPUTE_ENERGY) {
                h1v = *reinterpret_cast<const fvec4*>(s_act + (n0 + c) * M_STRIDE + m0);
            }
            float g_tmp[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float z = acc[r][c];
                float s = sigmoid_fast(z);
                if constexpr (COMPUTE_ENERGY) {
                    float h1r = (r == 0) ? h1v.x : ((r == 1) ? h1v.y : ((r == 2) ? h1v.z : h1v.w));
                    yp[r] += energy_product(z * s + h1r, w3);
                }
                g_tmp[r] = w3 * (s * (1.0f + z * (1.0f - s)));
            }
            *reinterpret_cast<fvec4*>(s_act + (n0 + c) * M_STRIDE + m0) = fvec4{g_tmp[0], g_tmp[1], g_tmp[2], g_tmp[3]};
        }
        if constexpr (!COMPUTE_ENERGY) { (void)yp; }
        if constexpr (COMPUTE_ENERGY) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                double e = xor_sum64<ATOMS / 4, 32>(yp[r]);
                if (n_sub == 0) u.ey[energy_slot(wid)][m_grp][energy_slot(r)] = e;
            }
        }
    }
    __syncthreads();
    if constexpr (COMPUTE_ENERGY) {
        if (wid == 0 && lane < ATOMS) {
            int ag = base + lane;
            if (ag < N) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                double y = 0.0;
                #pragma unroll
                for (int w = 0; w < NW; ++w) y += u.ey[energy_slot(w)][lane >> 2][energy_slot(lane & 3)];
                ATOM_E[static_cast<int64_t>(ag)] = y + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[lane]];
            }
        }
        __syncthreads();
    }

    // B2: [ATOMS, 96] x FW2_T + FW3 -> gh1 (kept in acc!) and gz1 = gh1 * d1
    {
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float w3 = FW3[n0 + c];
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[r][c] = w3;
        }
        gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW2_T), 96, 96);
    }
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        *reinterpret_cast<fvec4*>(s_act + (n0 + c) * M_STRIDE + m0) = fvec4{
            acc[0][c] * d1[0][c], acc[1][c] * d1[1][c], acc[2][c] * d1[2][c], acc[3][c] * d1[3][c]
        };
    }
    __syncthreads();

    // B1: [ATOMS, 96] x FW1_T + gh1 (residual already in acc!) -> gz0 = gh0 * d0
    gemm96(desc_ptr<const gvec4*>(DESC, DESC_FW1_T), 96, 96);
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        *reinterpret_cast<fvec4*>(s_act + (n0 + c) * M_STRIDE + m0) = fvec4{
            acc[0][c] * d0[0][c], acc[1][c] * d0[1][c], acc[2][c] * d0[2][c], acc[3][c] * d0[3][c]
        };
    }
    __syncthreads();

    // B0: [ATOMS, 96] x FW0_S62_T64 ([96, 64]) -> active warps wid < NW_B0 (4 for M32, 2 for M16/M8)
    {
        const gvec4* W0T = desc_ptr<const gvec4*>(DESC, DESC_FW0_S62_T64);
        fvec4* sw_v4 = reinterpret_cast<fvec4*>(u.sw);
        const bool b0_active = (wid < NW_B0);
        const int r0_64 = tid >> 4;   // 0..7 (M32) or 0..3 (M16/M8) for b0_active
        const int c4_64 = tid & 15;   // 0..15

        if (b0_active) {
            #pragma unroll
            for (int p = 0; p < W_ITERS; ++p) {
                int rk = r0_64 + p * ROW_STEP;
                sw_v4[rk * 16 + c4_64] = W0T[rk * 16 + c4_64];
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
            }
        }
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < 96; k0 += 16) {
            fvec4 pref[W_ITERS];
            if (k0 + 16 < 96 && b0_active) {
                #pragma unroll
                for (int p = 0; p < W_ITERS; ++p) {
                    pref[p] = W0T[(k0 + 16 + r0_64 + p * ROW_STEP) * 16 + c4_64];
                }
            }
            if (b0_active) {
                const float* pa = s_act + k0 * M_STRIDE + m0;
                const float* pw = u.sw + buf * (16 * 64) + n0;
                #pragma unroll 2
                for (int kk = 0; kk < 16; ++kk) {
                    fvec4 a = *reinterpret_cast<const fvec4*>(pa);
                    if constexpr (NC == 4) {
                        fvec4 b = *reinterpret_cast<const fvec4*>(pw);
                        acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
                        acc[0][2] = fmaf(a.x, b.z, acc[0][2]); acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
                        acc[1][0] = fmaf(a.y, b.x, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
                        acc[1][2] = fmaf(a.y, b.z, acc[1][2]); acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
                        acc[2][0] = fmaf(a.z, b.x, acc[2][0]); acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
                        acc[2][2] = fmaf(a.z, b.z, acc[2][2]); acc[2][3] = fmaf(a.z, b.w, acc[2][3]);
                        acc[3][0] = fmaf(a.w, b.x, acc[3][0]); acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
                        acc[3][2] = fmaf(a.w, b.z, acc[3][2]); acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
                    } else {
                        fvec2 b = *reinterpret_cast<const fvec2*>(pw);
                        acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
                        acc[1][0] = fmaf(a.y, b.x, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
                        acc[2][0] = fmaf(a.z, b.x, acc[2][0]); acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
                        acc[3][0] = fmaf(a.w, b.x, acc[3][0]); acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
                    }
                    pa += M_STRIDE;
                    pw += 64;
                }
            }
            if (k0 + 16 < 96) {
                int nb = buf ^ 1;
                if (b0_active) {
                    fvec4* dst_v4 = sw_v4 + nb * (16 * 16);
                    #pragma unroll
                    for (int p = 0; p < W_ITERS; ++p) {
                        dst_v4[(r0_64 + p * ROW_STEP) * 16 + c4_64] = pref[p];
                    }
                }
                __syncthreads();
                buf = nb;
            }
        }
        __syncthreads();
        if (b0_active) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                fvec4 gdv = {acc[0][c], acc[1][c], acc[2][c], acc[3][c]};
                *reinterpret_cast<fvec4*>(s_act + (n0 + c) * M_STRIDE + m0) = gdv;
            }
        }
    }
    __syncthreads();

    // Stage C: Parallel Wave32 ReadoutBwd reading SAVED s_ro[aa] (0 duplicate ReadoutFwd!)
    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    #pragma unroll 1
    for (int aa = wid; aa < ATOMS; aa += NW) {
        int ag = base + aa;
        bool val_a = (ag < N);
        int64_t ag64 = val_a ? static_cast<int64_t>(ag) : 0;
        float* gd    = u.ro_tmp[wid];
        float* act_w = u.ro_tmp[wid] + 64;
        const float* ro = s_ro[aa];
        gd[lane] = s_act[lane * M_STRIDE + aa];
        if (lane < 30) gd[32 + lane] = s_act[(32 + lane) * M_STRIDE + aa];
        __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(
            gd, s_a1, s_a2, s_wp2, ro + 0, ro + 88, ro + 32, ro + 96, ro + 64,
            act_w, G_RED + ag64 * 48, lane, val_a
        );
        __syncwarp(0xffffffffu);
    }
}

// ===========================================================================
// Wave 8 (:v5, ABI 2613) Activation-Stationary 3-Warp K2_ASTAT Family (M = 8, 16)
//   - 96T (3 warps = 32 output channels/warp), M=8/16 atoms resident in registers
//   - Reads packed FW*_PK4 (1 LSU_LD_B128 / 4*M FMAs), 32-way LMS broadcast s_act[M][96]
//   - Only 6 CTA barriers across all 6 GEMMs, saved s_ro[M][108], 0 bank conflicts, 0 B spill!
// ===========================================================================
template <int ATOMS, bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_astat_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val,
    float MEAN_DIV0,
    float MEAN_DIVP,
    int N,
    int T_ACT
) {
    static_assert(ATOMS == 8 || ATOMS == 16, "Supported ATOMS: 8 or 16");
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid  = threadIdx.x;        // 0..95 (3 warps)
    const int wid  = tid >> 5;           // 0..2
    const int lane = tid & 31;           // 0..31
    const int col  = wid * 32 + lane;    // 0..95
    const int base = static_cast<int>(blockIdx.x) * ATOMS;

    __shared__ __align__(16) float   s_act[ATOMS][96];
    __shared__ __align__(16) float   s_ro[ATOMS][108];
    __shared__ __align__(16) float   s_a1[16];
    __shared__ __align__(16) float   s_a2[16];
    __shared__ __align__(16) float   s_wp2[8];
    __shared__ __align__(16) int32_t s_ti[ATOMS];
    union AstatStage {
        float act_w[3][88];    // 1,056 B: Stage C ReadoutBwd scratch per warp
        __align__(16) double ey[4][ATOMS == 8 ? 14 : 42];
    };
    __shared__ __align__(16) AstatStage u;

    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);

    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    if (tid < ATOMS) {
        int ag = base + tid;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[tid] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncthreads();

    // Stage A: Parallel 3-warp ReadoutFwd directly into s_act[aa][0..63] & s_ro[aa][0..107]!
    #pragma unroll 1
    for (int aa = wid; aa < ATOMS; aa += 3) {
        int ag = base + aa;
        int64_t ag64 = (ag < N) ? static_cast<int64_t>(ag) : 0;
        float* ro = s_ro[aa];
        k2_readout_fwd_wave32<true>(
            RED + ag64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            s_act[aa], ro + 0, ro + 88, ro + 32, ro + 96, ro + 64
        );
        __syncwarp(0xffffffffu);
    }
    __syncthreads();

    float acc[ATOMS];
    float d0[ATOMS];
    float d1[ATOMS];

    auto gemm_pk4 = [&](const gvec4* __restrict__ W_pk4, int K_dim, int N_stride) {
        const int t_full = K_dim >> 2;
        const gvec4* wp = W_pk4 + col;
        #pragma unroll 1
        for (int t = 0; t < t_full; ++t) {
            fvec4 q = wp[0];
            #pragma unroll
            for (int a = 0; a < ATOMS; ++a) {
                fvec4 x = reinterpret_cast<const fvec4*>(s_act[a])[t];
                acc[a] = fmaf(x.x, q.x, acc[a]);
                acc[a] = fmaf(x.y, q.y, acc[a]);
                acc[a] = fmaf(x.z, q.z, acc[a]);
                acc[a] = fmaf(x.w, q.w, acc[a]);
            }
            wp += N_stride;
        }
        if ((K_dim & 3) == 2) {
            fvec4 q = wp[0];
            int k0 = t_full * 4;
            #pragma unroll
            for (int a = 0; a < ATOMS; ++a) {
                acc[a] = fmaf(s_act[a][k0 + 0], q.x, acc[a]);
                acc[a] = fmaf(s_act[a][k0 + 1], q.y, acc[a]);
            }
        }
    };

    // F0: [ATOMS, 62] x FW0_PK4 + B0_TYPE[ti]
    {
        const gfloat* B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
        #pragma unroll
        for (int a = 0; a < ATOMS; ++a) acc[a] = B0_TYPE[static_cast<int64_t>(s_ti[a]) * 96 + col];
        gemm_pk4(desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), 62, 96);
    }
    __syncthreads();
    #pragma unroll
    for (int a = 0; a < ATOMS; ++a) {
        float z = acc[a];
        float s = sigmoid_fast(z);
        s_act[a][col] = z * s;
        d0[a] = s * (1.0f + z * (1.0f - s));
    }
    __syncthreads();

    // F1: [ATOMS, 96] x FW1_PK4 + FB1 + residual
    {
        float b = desc_ptr<const gfloat*>(DESC, DESC_FB1)[col];
        #pragma unroll
        for (int a = 0; a < ATOMS; ++a) acc[a] = b;
        gemm_pk4(desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), 96, 96);
    }
    __syncthreads();
    #pragma unroll
    for (int a = 0; a < ATOMS; ++a) {
        float z = acc[a];
        float s = sigmoid_fast(z);
        s_act[a][col] = z * s + s_act[a][col];
        d1[a] = s * (1.0f + z * (1.0f - s));
    }
    __syncthreads();

    // F2: [ATOMS, 96] x FW2_PK4 + FB2 -> optional FP64 energy + gz2
    {
        float b = desc_ptr<const gfloat*>(DESC, DESC_FB2)[col];
        #pragma unroll
        for (int a = 0; a < ATOMS; ++a) acc[a] = b;
        gemm_pk4(desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), 96, 96);
    }
    __syncthreads();
    {
        float w3 = desc_ptr<const gfloat*>(DESC, DESC_FW3)[col];
        #pragma unroll
        for (int a = 0; a < ATOMS; ++a) {
            float z = acc[a];
            float s = sigmoid_fast(z);
            if constexpr (COMPUTE_ENERGY) {
                double y_part = wsum64_3arg(energy_product(z * s + s_act[a][col], w3));
                if (lane == 0) u.ey[energy_slot(wid)][energy_slot(a)] = y_part;
            }
            s_act[a][col] = w3 * (s * (1.0f + z * (1.0f - s)));
        }
    }
    __syncthreads();
    if constexpr (COMPUTE_ENERGY) {
        if (wid == 0 && lane < ATOMS) {
            int ag = base + lane;
            if (ag < N) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                int k = energy_slot(lane);
                double y = u.ey[0][k] + u.ey[1][k] + u.ey[3][k];
                ATOM_E[static_cast<int64_t>(ag)] = y + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[lane]];
            }
        }
    }

    // B2: [ATOMS, 96] x FW2_T_PK4 + FW3 -> gh1 (in acc!) and gz1 = gh1 * d1
    {
        float w3 = desc_ptr<const gfloat*>(DESC, DESC_FW3)[col];
        #pragma unroll
        for (int a = 0; a < ATOMS; ++a) acc[a] = w3;
        gemm_pk4(desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), 96, 96);
    }
    __syncthreads();
    #pragma unroll
    for (int a = 0; a < ATOMS; ++a) s_act[a][col] = acc[a] * d1[a];
    __syncthreads();

    // B1: [ATOMS, 96] x FW1_T_PK4 + gh1 (already in acc!) -> gz0 = gh0 * d0
    gemm_pk4(desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), 96, 96);
    __syncthreads();
    #pragma unroll
    for (int a = 0; a < ATOMS; ++a) s_act[a][col] = acc[a] * d0[a];
    __syncthreads();

    // B0: [ATOMS, 96] x FW0_T64_PK4 -> warps 0..1 compute g_desc[a][0..63]
    if (wid < 2) {
        #pragma unroll
        for (int a = 0; a < ATOMS; ++a) acc[a] = 0.0f;
        gemm_pk4(desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), 96, 64);
    }
    __syncthreads();
    if (wid < 2) {
        #pragma unroll
        for (int a = 0; a < ATOMS; ++a) s_act[a][col] = acc[a];
    }
    __syncthreads();

    // Stage C: Parallel 3-warp ReadoutBwd reading s_act[aa][0..63] & saved s_ro[aa]!
    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    #pragma unroll 1
    for (int aa = wid; aa < ATOMS; aa += 3) {
        int ag = base + aa;
        bool val_a = (ag < N);
        int64_t ag64 = val_a ? static_cast<int64_t>(ag) : 0;
        const float* ro = s_ro[aa];
        k2_readout_bwd_wave32<true>(
            s_act[aa], s_a1, s_a2, s_wp2, ro + 0, ro + 88, ro + 32, ro + 96, ro + 64,
            u.act_w[wid], G_RED + ag64 * 48, lane, val_a
        );
        __syncwarp(0xffffffffu);
    }
}

// ===========================================================================
// Wave 8 (:v5, ABI 2613) Half-List K1 Spline Core (4 atoms/CTA, 128T)
//   - Full-list RED accumulation (zero atomics in K1), CTA-shared s_shifts[27] + s_scale8/s_shift8
//   - Compacts exact half-list ACT_NBR (chessboard parity i!=j, lex-positive shift S>0 for i==j)
//   - ACC32=false: 16-acc; ACC32=true: 32-acc zero inner-loop shuffles
//   - WRITE_EDR=true: writes FP64-subtracted EDGE_DR[N, CAP] fvec4{ux, uy, uz, r} for half-edges
// ===========================================================================
template <bool ACC32, bool WRITE_EDR>
__device__ __forceinline__ void k1_half_spline_x4_core(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N, int T_ACT, int CAP, int NS
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    gint32*       __restrict__ ACT_NBR    = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32*       __restrict__ ACT_CNT    = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gfloat*       __restrict__ RED        = desc_ptr<gfloat*>(DESC, DESC_RED);
    gvec4*        __restrict__ EDGE_DR    = WRITE_EDR ? desc_ptr<gvec4*>(DESC, DESC_EDGE_DR) : nullptr;

    __shared__ __align__(16) double s_shifts[81];   // 27 * 3 = 648 B
    __shared__ __align__(16) float  s_scale8[512];  // <= 8*8*8 = 2,048 B
    __shared__ __align__(16) float  s_shift8[512];  // <= 8*8*8 = 2,048 B

    const bool cache_shifts = (NS <= 27);
    if (cache_shifts) {
        int n_sh = NS * 3;
        for (int k = tid; k < n_sh; k += 128) s_shifts[k] = SHIFTS[k];
    }
    int film_tot = (T_ACT <= 8) ? (T_ACT * T_ACT * 8) : 512;
    for (int k = tid; k < film_tot; k += 128) {
        s_scale8[k] = SCALE8[k];
        s_shift8[k] = SHIFT8[k];
    }
    __syncthreads();

    const int i = static_cast<int>(blockIdx.x) * 4 + wid;
    if (i >= N) return;

    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t row = i64 * static_cast<int64_t>(CAP);
    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    if (!ti_ok && lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);

    const volatile float* s_sc = s_scale8 + (ti * T_ACT) * 8;
    const volatile float* s_sh = s_shift8 + (ti * T_ACT) * 8;

    const double xi = X[3 * i64 + 0];
    const double yi = X[3 * i64 + 1];
    const double zi = X[3 * i64 + 2];
    int cnt_raw = CNT[i];
    if ((cnt_raw < 0 || cnt_raw > CAP) && lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);

    constexpr int ANG_N = ACC32 ? 32 : 16;
    float acc_ang[ANG_N];
    #pragma unroll
    for (int k = 0; k < ANG_N; ++k) acc_ang[k] = 0.0f;
    float acc_sc[8] = {};
    float acc_d0 = 0.0f, acc_dp = 0.0f;
    int act_off = 0;
    const uint32_t lane_below = (lane == 0) ? 0u : ((1u << lane) - 1u);

    #pragma unroll 1
    for (int base = 0; base < cnt; base += 32) {
        int p = base + lane;
        bool keep = false;
        bool half_keep = false;
        uint32_t ap = 0u;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            if (idx_ok) {
                int64_t j64 = static_cast<int64_t>(j);
                double sx = cache_shifts ? s_shifts[3 * sid + 0] : SHIFTS[3 * static_cast<int64_t>(sid) + 0];
                double sy = cache_shifts ? s_shifts[3 * sid + 1] : SHIFTS[3 * static_cast<int64_t>(sid) + 1];
                double sz = cache_shifts ? s_shifts[3 * sid + 2] : SHIFTS[3 * static_cast<int64_t>(sid) + 2];
                double d0 = (X[3 * j64 + 0] - xi) + sx;
                double d1 = (X[3 * j64 + 1] - yi) + sy;
                double d2 = (X[3 * j64 + 2] - zi) + sz;
                double r2_64 = d0 * d0 + d1 * d1 + d2 * d2;
                if (r2_64 > 0.0 && r2_64 <= 36.0) {
                    keep = true;
                    dx = static_cast<float>(d0);
                    dy = static_cast<float>(d1);
                    dz = static_cast<float>(d2);
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    tj = tj_ok ? tj_raw : 0;
                    ap = (static_cast<uint32_t>(tj) << 24)
                       | (static_cast<uint32_t>(j) << 10)
                       | static_cast<uint32_t>(sid);
                    if (j != i) {
                        half_keep = (((i < j) ? 1 : 0) == ((((i ^ j) & 1) == 0) ? 1 : 0));
                    } else {
                        half_keep = (sx > 0.0) || (sx == 0.0 && (sy > 0.0 || (sy == 0.0 && sz > 0.0)));
                    }
                }
            } else if (ERR_FLAG != nullptr) {
                atomicMax(ERR_FLAG, 3);
            }
        }
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (mask == 0u) continue;

        float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
        float x = 0.0f, y = 0.0f, z = 0.0f, r = 0.0f;
        if (keep) {
            float q = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
            r = sqrtf(q);
            float inv = 1.0f / r;
            x = dx * inv; y = dy * inv; z = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc;
            float u4 = u2 * u2;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float e2 = env * env;
            acc_d0 += e2; acc_dp += e2 * e2;

            float s;
            int bin = spline_bin_and_s(r, s);
            const gvec4* sp = SPLINE_TAB + bin * 8;
            int col = tj * 8;
            {
                fvec4 q0 = sp[0]; fvec4 q1 = sp[1];
                float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
                float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
                float a0 = env * fmaf(r0, s_sc[col + 0], s_sh[col + 0]);
                float a1 = env * fmaf(r1, s_sc[col + 1], s_sh[col + 1]);
                acc_sc[0] += a0; acc_sc[1] += a1; ae0 = a0 * env; ae1 = a1 * env;
            }
            asm volatile("" ::: "memory");
            {
                fvec4 q2 = sp[2]; fvec4 q3 = sp[3];
                float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
                float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
                float a2 = env * fmaf(r2, s_sc[col + 2], s_sh[col + 2]);
                float a3 = env * fmaf(r3, s_sc[col + 3], s_sh[col + 3]);
                acc_sc[2] += a2; acc_sc[3] += a3; ae2 = a2 * env; ae3 = a3 * env;
            }
            asm volatile("" ::: "memory");
            {
                fvec4 q4 = sp[4]; fvec4 q5 = sp[5];
                float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
                float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
                acc_sc[4] += env * fmaf(r4, s_sc[col + 4], s_sh[col + 4]);
                acc_sc[5] += env * fmaf(r5, s_sc[col + 5], s_sh[col + 5]);
            }
            asm volatile("" ::: "memory");
            {
                fvec4 q6 = sp[6]; fvec4 q7 = sp[7];
                float r6 = fmaf(fmaf(fmaf(q6.w, s, q6.z), s, q6.y), s, q6.x);
                float r7 = fmaf(fmaf(fmaf(q7.w, s, q7.z), s, q7.y), s, q7.x);
                acc_sc[6] += env * fmaf(r6, s_sc[col + 6], s_sh[col + 6]);
                acc_sc[7] += env * fmaf(r7, s_sc[col + 7], s_sh[col + 7]);
            }
        }
        uint32_t hmask = __ballot_sync(0xffffffffu, half_keep);
        if (half_keep) {
            int64_t pos = row + static_cast<int64_t>(act_off + __popc(hmask & lane_below));
            ACT_NBR[pos] = static_cast<int32_t>(ap);
            if constexpr (WRITE_EDR) {
                EDGE_DR[pos] = fvec4{x, y, z, r};
            }
        }
        act_off += __popc(hmask);

        if constexpr (ACC32) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float h = harmonic_lane(l, x, y, z);
                acc_ang[4 * l + 0] = fmaf(h, ae0, acc_ang[4 * l + 0]);
                acc_ang[4 * l + 1] = fmaf(h, ae1, acc_ang[4 * l + 1]);
                acc_ang[4 * l + 2] = fmaf(h, ae2, acc_ang[4 * l + 2]);
                acc_ang[4 * l + 3] = fmaf(h, ae3, acc_ang[4 * l + 3]);
            }
        } else {
            const bool odd = (lane & 1) != 0;
            float own0 = odd ? ae1 : ae0; float tx0 = odd ? ae0 : ae1;
            float own1 = odd ? ae3 : ae2; float tx1 = odd ? ae2 : ae3;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float h = harmonic_lane(l, x, y, z);
                acc_ang[2 * l + 0] += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
                acc_ang[2 * l + 1] += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
            }
        }
    }
    if (lane == 0) ACT_CNT[i] = act_off;

    gfloat* red_out = RED + i64 * 48;
    float a8[8];
    if constexpr (ACC32) {
        float a16[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) a16[k] = fold_pair_xor<1>(acc_ang[2 * k + 0], acc_ang[2 * k + 1], lane);
        #pragma unroll
        for (int l = 0; l < 8; ++l)  a8[l]  = fold_pair_xor<2>(a16[2 * l + 0], a16[2 * l + 1], lane);
    } else {
        #pragma unroll
        for (int l = 0; l < 8; ++l)  a8[l]  = fold_pair_xor<2>(acc_ang[2 * l + 0], acc_ang[2 * l + 1], lane);
    }
    float a4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) a4[k] = fold_pair_xor<4>(a8[2 * k + 0], a8[2 * k + 1], lane);
    float a2[2];
    a2[0] = fold_pair_xor<8>(a4[0], a4[1], lane);
    a2[1] = fold_pair_xor<8>(a4[2], a4[3], lane);
    red_out[lane] = fold_pair_xor<16>(a2[0], a2[1], lane);

    float s4[4];
    s4[0] = fold_pair_xor<1>(acc_sc[0], acc_sc[1], lane);
    s4[1] = fold_pair_xor<1>(acc_sc[2], acc_sc[3], lane);
    s4[2] = fold_pair_xor<1>(acc_sc[4], acc_sc[5], lane);
    s4[3] = fold_pair_xor<1>(acc_sc[6], acc_sc[7], lane);
    float s2[2];
    s2[0] = fold_pair_xor<2>(s4[0], s4[1], lane);
    s2[1] = fold_pair_xor<2>(s4[2], s4[3], lane);
    float s1 = fold_pair_xor<4>(s2[0], s2[1], lane);
    float d1 = fold_pair_xor<1>(acc_d0, acc_dp, lane);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 4);
    float sd = fold_pair_xor<8>(s1, d1, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 10) red_out[32 + lane] = sd;
    else if (lane < 16) red_out[32 + lane] = 0.0f;
}

// ===========================================================================
// Wave 8 (:v5, ABI 2613) Chessboard Half-List K3 Spline Core (E/2 edges!)
//   - Computes full symmetric pair force f_ij = g_ij - g_ji on half-list ACT_NBR
//   - Exact 2^32 u64 atomicAdd force scatter on SoA F_I64[4, P] (|sumF| == 0.0)
//   - USE_EDR=true (DO_VIRIAL=false only!): reads EDGE_DR 1xB128 (0 X[j]/SHIFTS/sqrtf, 0-ULP exact!)
//   - DO_VIRIAL=true: ALWAYS exact FP64 d0..d2 + uniform -1.0 FP64 virial (both i!=j & self-image i==j)
// ===========================================================================
template <int ATOMS_PER_CTA, bool DO_VIRIAL, bool USE_EDR>
__device__ __forceinline__ void k3_half_spline_core(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG,
    int N, int T_ACT, int CAP, int NS
) {
    static_assert(!(DO_VIRIAL && USE_EDR), "DO_VIRIAL must ALWAYS compute exact FP64 d0..d2 without EDGE_DR");
    constexpr int BLK_T = ATOMS_PER_CTA * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32* __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32* __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gfloat* __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const gvec4*  __restrict__ EDGE_DR    = USE_EDR ? desc_ptr<const gvec4*>(DESC, DESC_EDGE_DR) : nullptr;
    unsigned long long* __restrict__ F_I64 = desc_ptr<unsigned long long*>(DESC, DESC_F_I64);
    gdouble* __restrict__ VIR_SOA          = DO_VIRIAL ? desc_ptr<gdouble*>(DESC, DESC_VIR_SOA) : nullptr;

    __shared__ __align__(16) double s_shifts[USE_EDR ? 1 : 81];
    __shared__ __align__(16) float  s_scale8[512];
    __shared__ __align__(16) float  s_shift8[512];
    __shared__ __align__(16) float  s_gi[ATOMS_PER_CTA][48];

    const bool cache_shifts = (!USE_EDR) && (NS <= 27);
    if constexpr (!USE_EDR) {
        if (cache_shifts) {
            int n_sh = NS * 3;
            for (int k = tid; k < n_sh; k += BLK_T) s_shifts[k] = SHIFTS[k];
        }
    }
    int film_tot = (T_ACT <= 8) ? (T_ACT * T_ACT * 8) : 512;
    for (int k = tid; k < film_tot; k += BLK_T) {
        s_scale8[k] = SCALE8[k];
        s_shift8[k] = SHIFT8[k];
    }
    __syncthreads();

    const int i = static_cast<int>(blockIdx.x) * ATOMS_PER_CTA + wid;
    if (i >= N) return;
    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t row = i64 * static_cast<int64_t>(CAP);
    const int64_t p_stride = static_cast<int64_t>((N + 31) & ~31);

    int ti_raw = ATYPE[i];
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;
    double xi = 0.0, yi = 0.0, zi = 0.0;
    if constexpr (!USE_EDR) {
        xi = X_IN[3 * i64 + 0];
        yi = X_IN[3 * i64 + 1];
        zi = X_IN[3 * i64 + 2];
    }
    if constexpr (USE_EDR) {
        (void)X_IN; (void)SHIFTS;
    }
    for (int k = lane; k < 48; k += 32) s_gi[wid][k] = G_RED[48 * i64 + k];
    __syncwarp(0xffffffffu);

    int act_raw = ACT_CNT[i];
    int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
    unsigned long long ax = 0ULL, ay = 0ULL, az = 0ULL;
    double vw0 = 0.0, vw1 = 0.0, vw2 = 0.0;
    double vw3 = 0.0, vw4 = 0.0, vw5 = 0.0;
    double vw6 = 0.0, vw7 = 0.0, vw8 = 0.0;
    const float FSCALE = 4294967296.0f;  // 2^32 exact power-of-two scale (res 2.33e-10 eV/A)
    const float FCAP   = 2097152.0f;     // 2^21 eV/A ceiling

    #pragma unroll 1
    for (int e = lane; e < act_cnt; e += 32) {
        uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
        int j   = static_cast<int>((ap >> 10) & 16383u);
        int sid = static_cast<int>(ap & 1023u);
        int tj  = static_cast<int>(ap >> 24);
        if (static_cast<uint32_t>(j) >= static_cast<uint32_t>(N)
            || static_cast<uint32_t>(sid) >= static_cast<uint32_t>(NS)) {
            if (FLAG != nullptr) atomicMax(FLAG, 3);
            atomicAdd(F_I64 + 3 * p_stride + i64, 1ULL);
            if constexpr (DO_VIRIAL) {
                const double qnan = __hiloint2double(0x7ff80000, 0x00000000);
                vw0 = qnan; vw1 = qnan; vw2 = qnan;
                vw3 = qnan; vw4 = qnan; vw5 = qnan;
                vw6 = qnan; vw7 = qnan; vw8 = qnan;
            }
            continue;
        }
        if (static_cast<uint32_t>(tj) >= static_cast<uint32_t>(T_ACT)) tj = 0;

        int64_t j64 = static_cast<int64_t>(j);
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
        fvec4 js0 = gj[8];  // Hoist scalar gradient prefetch!

        double d0 = 0.0, d1 = 0.0, d2 = 0.0;
        float x, y, z, r, inv;
        if constexpr (USE_EDR) {
            fvec4 dr = EDGE_DR[row + e];
            x = dr.x; y = dr.y; z = dr.z; r = dr.w;
            inv = 1.0f / r;
        } else {
            double sx = cache_shifts ? s_shifts[3 * sid + 0] : SHIFTS[3 * static_cast<int64_t>(sid) + 0];
            double sy = cache_shifts ? s_shifts[3 * sid + 1] : SHIFTS[3 * static_cast<int64_t>(sid) + 1];
            double sz = cache_shifts ? s_shifts[3 * sid + 2] : SHIFTS[3 * static_cast<int64_t>(sid) + 2];
            d0 = (X_IN[3 * j64 + 0] - xi) + sx;
            d1 = (X_IN[3 * j64 + 1] - yi) + sy;
            d2 = (X_IN[3 * j64 + 2] - zi) + sz;
            float dx = static_cast<float>(d0), dy = static_cast<float>(d1), dz = static_cast<float>(d2);
            r = sqrtf((dx * dx + dy * dy + dz * dz) + 1.0e-14f);
            inv = 1.0f / r;
            x = dx * inv; y = dy * inv; z = dz * inv;
        }

        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u3 = u2 * uc; float u4 = u2 * u2; float xx2 = xx * xx;
        float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
        float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float s;
        int bin = spline_bin_and_s(r, s);
        float s15 = 1.5f * s; float s2 = 2.0f * s;
        const gvec4* sp = SPLINE_TAB + bin * 8;
        int ij_base = (ti * T_ACT + tj) * 8;
        int ji_base = (tj * T_ACT + ti) * 8;
        const volatile float* sc_ij_p = s_scale8 + ij_base;
        const volatile float* sh_ij_p = s_shift8 + ij_base;
        const volatile float* sc_ji_p = s_scale8 + ji_base;
        const volatile float* sh_ji_p = s_shift8 + ji_base;

        const volatile float* sg = s_gi[wid];
        float Bi[4], Bj[4], dBi[4], dBj[4];
        float gc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c == 2) asm volatile("" ::: "memory");
            fvec4 qc = sp[c];
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = sc_ij_p[c], sj = sc_ji_p[c];
            float Ri = fmaf(p, si, sh_ij_p[c]);
            float Rj = fmaf(p, sj, sh_ji_p[c]);
            float Ai = env * Ri, Aj = env * Rj;
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            gc = fmaf(sg[32 + c], dAi, gc);
            gc = fmaf(js0[c], dAj, gc);
            Bi[c] = env * Ai; Bj[c] = env * Aj;
            dBi[c] = fmaf(de, Ai, env * dAi); dBj[c] = fmaf(de, Aj, env * dAj);
        }

        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        const float sq3 = 1.7320508075688772f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            if (l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
            float h = harmonic_lane(l, x, y, z);
            float sign = (l < 3) ? -1.0f : 1.0f;
            float vi0 = sg[4 * l + 0], vi1 = sg[4 * l + 1], vi2 = sg[4 * l + 2], vi3 = sg[4 * l + 3];
            fvec4 vj = gj[l];
            float cb = (vi0 * Bi[0] + vi1 * Bi[1] + vi2 * Bi[2] + vi3 * Bi[3])
                     + sign * (vj.x * Bj[0] + vj.y * Bj[1] + vj.z * Bj[2] + vj.w * Bj[3]);
            float dl = (vi0 * dBi[0] + vi1 * dBi[1] + vi2 * dBi[2] + vi3 * dBi[3])
                     + sign * (vj.x * dBj[0] + vj.y * dBj[1] + vj.z * dBj[2] + vj.w * dBj[3]);
            gc = fmaf(h, dl, gc);
            if (l == 0) gx = cb;
            if (l == 1) gy = cb;
            if (l == 2) gz = cb;
            if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
            if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
            if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
            if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
            if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
        }

        fvec4 js1 = gj[9];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k == 2) asm volatile("" ::: "memory");
            int c = 4 + k;
            fvec4 qc = sp[c];
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = sc_ij_p[c], sj = sc_ji_p[c];
            float Ri = fmaf(p, si, sh_ij_p[c]);
            float Rj = fmaf(p, sj, sh_ji_p[c]);
            gc = fmaf(sg[32 + c], fmaf(de, Ri, env * si * dp), gc);
            gc = fmaf(js1[k], fmaf(de, Rj, env * sj * dp), gc);
        }

        fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
        gc = fmaf(2.0f * env * (sg[40] + jd.x) + 4.0f * (env * env * env) * (sg[41] + jd.y), de, gc);
        float dot = gx * x + gy * y + gz * z;
        float fx = gc * x + (gx - dot * x) * inv;
        float fy = gc * y + (gy - dot * y) * inv;
        float fz = gc * z + (gz - dot * z) * inv;

        if (!(fabsf(fx) <= FCAP && fabsf(fy) <= FCAP && fabsf(fz) <= FCAP)) {
            if (FLAG != nullptr) atomicMax(FLAG, 3);
            atomicAdd(F_I64 + 3 * p_stride + i64, 1ULL);
            if (j != i) atomicAdd(F_I64 + 3 * p_stride + j64, 1ULL);
            if constexpr (DO_VIRIAL) {
                const double qnan = __hiloint2double(0x7ff80000, 0x00000000);
                vw0 = qnan; vw1 = qnan; vw2 = qnan;
                vw3 = qnan; vw4 = qnan; vw5 = qnan;
                vw6 = qnan; vw7 = qnan; vw8 = qnan;
            }
            continue;
        }
        if constexpr (DO_VIRIAL) {
            double fx64 = static_cast<double>(fx);
            double fy64 = static_cast<double>(fy);
            double fz64 = static_cast<double>(fz);
            vw0 += d0 * fx64; vw1 += d0 * fy64; vw2 += d0 * fz64;
            vw3 += d1 * fx64; vw4 += d1 * fy64; vw5 += d1 * fz64;
            vw6 += d2 * fx64; vw7 += d2 * fy64; vw8 += d2 * fz64;
        }
        if (j != i) {
            unsigned long long qx = f32_to_u64_rn(fx * FSCALE);
            unsigned long long qy = f32_to_u64_rn(fy * FSCALE);
            unsigned long long qz = f32_to_u64_rn(fz * FSCALE);
            ax += qx; ay += qy; az += qz;
            atomicAdd(F_I64 + j64, 0ULL - qx);
            atomicAdd(F_I64 + p_stride + j64, 0ULL - qy);
            atomicAdd(F_I64 + 2 * p_stride + j64, 0ULL - qz);
        }
    }

    ax = wsum_u64_3arg(ax); ay = wsum_u64_3arg(ay); az = wsum_u64_3arg(az);
    if (lane == 0 && (ax != 0ULL || ay != 0ULL || az != 0ULL)) {
        atomicAdd(F_I64 + i64, ax);
        atomicAdd(F_I64 + p_stride + i64, ay);
        atomicAdd(F_I64 + 2 * p_stride + i64, az);
    }
    if constexpr (DO_VIRIAL) {
        vw0 = wsum64_3arg(vw0); vw1 = wsum64_3arg(vw1); vw2 = wsum64_3arg(vw2);
        vw3 = wsum64_3arg(vw3); vw4 = wsum64_3arg(vw4); vw5 = wsum64_3arg(vw5);
        vw6 = wsum64_3arg(vw6); vw7 = wsum64_3arg(vw7); vw8 = wsum64_3arg(vw8);
        if (lane == 0) {
            int64_t n64 = static_cast<int64_t>(N);
            VIR_SOA[0 * n64 + i64] = -vw0; VIR_SOA[1 * n64 + i64] = -vw1; VIR_SOA[2 * n64 + i64] = -vw2;
            VIR_SOA[3 * n64 + i64] = -vw3; VIR_SOA[4 * n64 + i64] = -vw4; VIR_SOA[5 * n64 + i64] = -vw5;
            VIR_SOA[6 * n64 + i64] = -vw6; VIR_SOA[7 * n64 + i64] = -vw7; VIR_SOA[8 * n64 + i64] = -vw8;
        }
    }
}

__device__ __forceinline__ fvec4 silu_v4(fvec4 z, fvec4& ds_out) {
    float s0 = sigmoid_fast(z.x);
    float s1 = sigmoid_fast(z.y);
    float s2 = sigmoid_fast(z.z);
    float s3 = sigmoid_fast(z.w);
    ds_out = fvec4{
        s0 * (1.0f + z.x * (1.0f - s0)),
        s1 * (1.0f + z.y * (1.0f - s1)),
        s2 * (1.0f + z.z * (1.0f - s2)),
        s3 * (1.0f + z.w * (1.0f - s3))
    };
    return fvec4{z.x * s0, z.y * s1, z.z * s2, z.w * s3};
}

// Wave 9 Track A: 16 atoms/CTA (128T, 8 lanes/atom x 3 fvec4 = 100% coalesced 128B lines)
// Convergent `sum_8` executes unconditionally across all 32 warp lanes (0 tail-CTA shfl hazard).
template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2m_ep2_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    const float* __restrict__ Z_IN,
    const float* __restrict__ H1_IN,
    float* __restrict__ GZ2_OUT,
    float FB3_val,
    int N,
    int T_ACT
) {
    const int tid  = threadIdx.x;
    const int c8   = tid & 7;
    const int i    = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    const bool active = (i < N);
    const int64_t i64 = active ? static_cast<int64_t>(i) : 0;
    const int64_t off4 = i64 * 24;

    const gvec4* __restrict__ FB2_v4 = desc_ptr<const gvec4*>(DESC, DESC_FB2);
    const gvec4* __restrict__ FW3_v4 = desc_ptr<const gvec4*>(DESC, DESC_FW3);
    const fvec4* __restrict__ Z_v4   = reinterpret_cast<const fvec4*>(Z_IN);
    const fvec4* __restrict__ H1_v4  = reinterpret_cast<const fvec4*>(H1_IN);
    fvec4*       __restrict__ GZ2_v4 = reinterpret_cast<fvec4*>(GZ2_OUT);

    double yp = 0.0;
    if (active) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int c4 = c8 + k * 8;
            fvec4 zv = Z_v4[off4 + c4];
            fvec4 bv = FB2_v4[c4];
            fvec4 z  = fvec4{zv.x + bv.x, zv.y + bv.y, zv.z + bv.z, zv.w + bv.w};
            fvec4 ds;
            fvec4 h2 = silu_v4(z, ds);
            fvec4 w3 = FW3_v4[c4];
            GZ2_v4[off4 + c4] = fvec4{w3.x * ds.x, w3.y * ds.y, w3.z * ds.z, w3.w * ds.w};
            if constexpr (COMPUTE_ENERGY) {
                fvec4 h1 = H1_v4[off4 + c4];
                yp += energy_product(h2.x + h1.x, w3.x);
                yp += energy_product(h2.y + h1.y, w3.y);
                yp += energy_product(h2.z + h1.z, w3.z);
                yp += energy_product(h2.w + h1.w, w3.w);
            }
        }
    }
    if constexpr (COMPUTE_ENERGY) {
        double y = xor_sum64<1, 8>(yp);
        if (active && c8 == 0) {
            int ti_raw = ATYPE[i];
            int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;
            const gdouble* __restrict__ OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
            gdouble* __restrict__ ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
            ATOM_E[i64] = y + static_cast<double>(FB3_val) + OUT_BIAS[ti];
        }
    } else {
        (void)ATYPE; (void)H1_v4; (void)H1_IN; (void)FB3_val; (void)T_ACT; (void)yp;
    }
}

}  // namespace

// Wave 8 K2_T4X4 Entrypoints — Parameter size: 36 B (exact K2 schema)
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 11
extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_t4x4_m8_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_t4x4_core<8, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_t4x4_m8_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_t4x4_core<8, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_t4x4_m16_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_t4x4_core<16, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_t4x4_m16_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_t4x4_core<16, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(192, 3) void dpa4c_k2_t4x4_m32_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_t4x4_core<32, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(192, 3) void dpa4c_k2_t4x4_m32_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_t4x4_core<32, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

// Wave 8 K2_ASTAT Entrypoints — Parameter size: 36 B (exact K2 schema)
extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_astat_m8_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_astat_core<8, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_astat_m8_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_astat_core<8, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_astat_m16_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_astat_core<16, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96, 4) void dpa4c_k2_astat_m16_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_astat_core<16, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

// Wave 9 Track A Upgraded Native `.mu` muBLAS Companion Entrypoints (0 Triton JIT, fvec4 LSU.LD/ST.B128!)
// Parameter size: 36 B (3 ptrs + 2 floats + 1 int)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_readout_fwd_b128(
    const uint64_t* __restrict__ DESC,
    float* __restrict__ FIT_DESC64,
    float* __restrict__ FIT_RO,
    float MEAN_DIV0, float MEAN_DIVP, int N
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) float s_df[4][64];
    __shared__ __align__(16) float s_ro[4][112];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();

    const int i = static_cast<int>(blockIdx.x) * 4 + wid;
    if (i >= N) return;
    const int64_t i64 = static_cast<int64_t>(i);
    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    float* ro = s_ro[wid];
    k2_readout_fwd_wave32<true>(
        RED + i64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        s_df[wid], ro + 0, ro + 88, ro + 32, ro + 96, ro + 64
    );
    if (lane >= 30) s_df[wid][32 + lane] = 0.0f;
    if (lane < 4)   ro[108 + lane] = 0.0f;
    __syncwarp(0xffffffffu);

    if (lane < 16) {
        reinterpret_cast<fvec4*>(FIT_DESC64 + i64 * 64)[lane] = reinterpret_cast<const fvec4*>(s_df[wid])[lane];
    }
    if (lane < 28) {
        reinterpret_cast<fvec4*>(FIT_RO + i64 * 112)[lane] = reinterpret_cast<const fvec4*>(ro)[lane];
    }
}

// Parameter size: 48 B (5 ptrs + 2 ints); Grid = (N + 15) / 16, Block = 128 (16 atoms/CTA, 8 lanes/atom x 3 fvec4)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_ep0_b128(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    const float* __restrict__ Z_IN,
    float* __restrict__ H0_OUT,
    float* __restrict__ DS0_OUT,
    int N, int T_ACT
) {
    const int tid = threadIdx.x;
    const int c8  = tid & 7;
    const int i   = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    if (i >= N) return;
    const int64_t off4 = static_cast<int64_t>(i) * 24;
    int ti_raw = ATYPE[i];
    int ti = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT)) ? ti_raw : 0;
    const gvec4* __restrict__ B0_v4  = desc_ptr<const gvec4*>(DESC, DESC_B0_TYPE) + static_cast<int64_t>(ti) * 24;
    const fvec4* __restrict__ Z_v4   = reinterpret_cast<const fvec4*>(Z_IN);
    fvec4*       __restrict__ H0_v4  = reinterpret_cast<fvec4*>(H0_OUT);
    fvec4*       __restrict__ DS0_v4 = reinterpret_cast<fvec4*>(DS0_OUT);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = c8 + k * 8;
        fvec4 zv = Z_v4[off4 + c4];
        fvec4 bv = B0_v4[c4];
        fvec4 z  = fvec4{zv.x + bv.x, zv.y + bv.y, zv.z + bv.z, zv.w + bv.w};
        fvec4 ds;
        H0_v4[off4 + c4]  = silu_v4(z, ds);
        DS0_v4[off4 + c4] = ds;
    }
}

// Parameter size: 44 B (5 ptrs + 1 int); Grid = (N + 15) / 16, Block = 128
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_ep1_b128(
    const uint64_t* __restrict__ DESC,
    const float* __restrict__ Z_IN,
    const float* __restrict__ H0_IN,
    float* __restrict__ H1_OUT,
    float* __restrict__ DS1_OUT,
    int N
) {
    const int tid = threadIdx.x;
    const int c8  = tid & 7;
    const int i   = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    if (i >= N) return;
    const int64_t off4 = static_cast<int64_t>(i) * 24;
    const gvec4* __restrict__ FB1_v4 = desc_ptr<const gvec4*>(DESC, DESC_FB1);
    const fvec4* __restrict__ Z_v4   = reinterpret_cast<const fvec4*>(Z_IN);
    const fvec4* __restrict__ H0_v4  = reinterpret_cast<const fvec4*>(H0_IN);
    fvec4*       __restrict__ H1_v4  = reinterpret_cast<fvec4*>(H1_OUT);
    fvec4*       __restrict__ DS1_v4 = reinterpret_cast<fvec4*>(DS1_OUT);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = c8 + k * 8;
        fvec4 zv = Z_v4[off4 + c4];
        fvec4 bv = FB1_v4[c4];
        fvec4 h0 = H0_v4[off4 + c4];
        fvec4 z  = fvec4{zv.x + bv.x, zv.y + bv.y, zv.z + bv.z, zv.w + bv.w};
        fvec4 ds;
        fvec4 h1 = silu_v4(z, ds);
        H1_v4[off4 + c4]  = fvec4{h1.x + h0.x, h1.y + h0.y, h1.z + h0.z, h1.w + h0.w};
        DS1_v4[off4 + c4] = ds;
    }
}

// Parameter size: 52 B (5 ptrs + 1 float + 2 ints); Grid = (N + 15) / 16, Block = 128
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_ep2_e0_b128(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    const float* __restrict__ Z_IN, const float* __restrict__ H1_IN,
    float* __restrict__ GZ2_OUT, float FB3_val, int N, int T_ACT
) { k2m_ep2_core<false>(ATYPE, DESC, Z_IN, H1_IN, GZ2_OUT, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_ep2_e1_b128(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    const float* __restrict__ Z_IN, const float* __restrict__ H1_IN,
    float* __restrict__ GZ2_OUT, float FB3_val, int N, int T_ACT
) { k2m_ep2_core<true>(ATYPE, DESC, Z_IN, H1_IN, GZ2_OUT, FB3_val, N, T_ACT); }

// Parameter size: 44 B (5 ptrs + 1 int); Grid = (N + 15) / 16, Block = 128
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_ep3_b128(
    const uint64_t* __restrict__ DESC,
    const float* __restrict__ TMP_IN,
    const float* __restrict__ DS1_IN,
    float* __restrict__ GH1_OUT,
    float* __restrict__ GZ1_OUT,
    int N
) {
    const int tid = threadIdx.x;
    const int c8  = tid & 7;
    const int i   = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    if (i >= N) return;
    const int64_t off4 = static_cast<int64_t>(i) * 24;
    const gvec4* __restrict__ FW3_v4 = desc_ptr<const gvec4*>(DESC, DESC_FW3);
    const fvec4* __restrict__ TMP_v4 = reinterpret_cast<const fvec4*>(TMP_IN);
    const fvec4* __restrict__ DS1_v4 = reinterpret_cast<const fvec4*>(DS1_IN);
    fvec4*       __restrict__ GH1_v4 = reinterpret_cast<fvec4*>(GH1_OUT);
    fvec4*       __restrict__ GZ1_v4 = reinterpret_cast<fvec4*>(GZ1_OUT);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = c8 + k * 8;
        fvec4 tv = TMP_v4[off4 + c4];
        fvec4 w3 = FW3_v4[c4];
        fvec4 d1 = DS1_v4[off4 + c4];
        fvec4 gh1 = fvec4{tv.x + w3.x, tv.y + w3.y, tv.z + w3.z, tv.w + w3.w};
        GH1_v4[off4 + c4] = gh1;
        GZ1_v4[off4 + c4] = fvec4{gh1.x * d1.x, gh1.y * d1.y, gh1.z * d1.z, gh1.w * d1.w};
    }
}

// Parameter size: 28 B (3 ptrs + 1 int); Grid = (N + 15) / 16, Block = 128
// Paired with in-place B1 `fit_h1.addmm_(fit_h0, w.fw1_t)` -> eliminates 1 full [N,96] HBM R+W!
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_ep4_b128(
    const float* __restrict__ GH0_IN,
    const float* __restrict__ DS0_IN,
    float* __restrict__ GZ0_OUT,
    int N
) {
    const int tid = threadIdx.x;
    const int c8  = tid & 7;
    const int i   = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    if (i >= N) return;
    const int64_t off4 = static_cast<int64_t>(i) * 24;
    const fvec4* __restrict__ GH0_v4 = reinterpret_cast<const fvec4*>(GH0_IN);
    const fvec4* __restrict__ DS0_v4 = reinterpret_cast<const fvec4*>(DS0_IN);
    fvec4*       __restrict__ GZ0_v4 = reinterpret_cast<fvec4*>(GZ0_OUT);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = c8 + k * 8;
        fvec4 g0 = GH0_v4[off4 + c4];
        fvec4 d0 = DS0_v4[off4 + c4];
        GZ0_v4[off4 + c4] = fvec4{g0.x * d0.x, g0.y * d0.y, g0.z * d0.z, g0.w * d0.w};
    }
}

// Parameter size: 28 B (3 ptrs + 1 int); Grid = (N + 3) / 4, Block = 128 (fvec4 LSU.LD.B128!)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2m_readout_bwd_b128(
    const uint64_t* __restrict__ DESC,
    const float* __restrict__ GDESC64_IN,
    const float* __restrict__ FIT_RO_IN,
    int N
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) float s_gd[4][64];
    __shared__ __align__(16) float s_ro[4][112];
    __shared__ __align__(16) float s_act[4][88];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();

    const int i = static_cast<int>(blockIdx.x) * 4 + wid;
    if (i >= N) return;
    const int64_t i64 = static_cast<int64_t>(i);
    float* ro = s_ro[wid];

    if (lane < 16) {
        reinterpret_cast<fvec4*>(s_gd[wid])[lane] = reinterpret_cast<const fvec4*>(GDESC64_IN + i64 * 64)[lane];
    }
    if (lane < 28) {
        reinterpret_cast<fvec4*>(ro)[lane] = reinterpret_cast<const fvec4*>(FIT_RO_IN + i64 * 112)[lane];
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    k2_readout_bwd_wave32<true>(
        s_gd[wid], s_a1, s_a2, s_wp2, ro + 0, ro + 88, ro + 32, ro + 96, ro + 64,
        s_act[wid], G_RED + i64 * 48, lane, true
    );
}
#endif

// Wave 8 Half-List K1 Entrypoints — Parameter size: 72 B (exact K1 schema)
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 12
extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_half_spline_b128_x4_a16(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_half_spline_x4_core<false, false>(X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_half_spline_b128_x4_a16_edr(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_half_spline_x4_core<false, true>(X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_half_spline_b128_x4_a32(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_half_spline_x4_core<true, false>(X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_half_spline_b128_x4_a32_edr(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_half_spline_x4_core<true, true>(X, ATYPE, NBR, CNT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS); }

// Wave 8 Half-List K3 Entrypoints — Parameter size: 56 B (exact K3_noGredJ schema)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_half_spline_b128_x4(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_half_spline_core<4, false, false>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k3_half_spline_b64_x2(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_half_spline_core<2, false, false>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_half_spline_edr_b128_x4(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_half_spline_core<4, false, true>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k3_half_spline_edr_b64_x2(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_half_spline_core<2, false, true>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_half_spline_efv_v1_b128_x4(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS
) { k3_half_spline_core<4, true, false>(X_IN, ATYPE, SHIFTS, DESC, FLAG, N, T_ACT, CAP, NS); }
#endif

// ===========================================================================
// Round-3 (:v5-rc3, ABI 2615) High-Occupancy Zero-Branch K2_WARP_SOA + ASTAT_V2,
// Compacted K1_OPT, and Atomic-Free K3_LOCAL + K4_TRANSPOSE Core Implementations
//   - Strict <= 48 KiB static LMS only (0 dynamic LMS, 0 B private memory / 0 spills)
//   - Zero `if` branches inside GEMM inner K loops (peeled last step, S5000 branch-drain law)
//   - Uniform warp-address broadcast LDS64/LDS128 (0 SHFL_SYNC, 0 BST4, 0 B512)
// ===========================================================================
namespace {

// ---------------------------------------------------------------------------
// 1. K2_WARP_SOA_B2 (2 atoms/warp, fvec2 uniform broadcast + 2-stage LD128 prefetch)
// ---------------------------------------------------------------------------
template <int K_DIM, int N_CHUNKS, int STRIDE, int UNROLL = 2>
__device__ __forceinline__ void wsoa_b2_gemm(
    const fvec2* __restrict__ sa,
    const gvec4* __restrict__ W_pk4,
    int lane,
    float& a0, float& b0, float& c0,
    float& a1, float& b1, float& c1
) {
    constexpr int T_FULL = K_DIM / 4;
    const gvec4* wp = W_pk4 + lane;
    fvec4 q0 = wp[0];
    fvec4 q1 = wp[32];
    fvec4 q2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (N_CHUNKS == 3) q2 = wp[64];
    wp += STRIDE;

    auto body_t = [&](int t) {
        fvec4 nq0 = wp[0];
        fvec4 nq1 = wp[32];
        fvec4 nq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (N_CHUNKS == 3) nq2 = wp[64];
        wp += STRIDE;

        int k = t * 4;
        fvec2 x0 = sa[k + 0];
        fvec2 x1 = sa[k + 1];
        fvec2 x2 = sa[k + 2];
        fvec2 x3 = sa[k + 3];

        a0 = fmaf(x0.x, q0.x, a0); b0 = fmaf(x0.x, q1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x0.x, q2.x, c0);
        a1 = fmaf(x0.y, q0.x, a1); b1 = fmaf(x0.y, q1.x, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x0.y, q2.x, c1);

        a0 = fmaf(x1.x, q0.y, a0); b0 = fmaf(x1.x, q1.y, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x1.x, q2.y, c0);
        a1 = fmaf(x1.y, q0.y, a1); b1 = fmaf(x1.y, q1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x1.y, q2.y, c1);

        a0 = fmaf(x2.x, q0.z, a0); b0 = fmaf(x2.x, q1.z, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x2.x, q2.z, c0);
        a1 = fmaf(x2.y, q0.z, a1); b1 = fmaf(x2.y, q1.z, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x2.y, q2.z, c1);

        a0 = fmaf(x3.x, q0.w, a0); b0 = fmaf(x3.x, q1.w, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x3.x, q2.w, c0);
        a1 = fmaf(x3.y, q0.w, a1); b1 = fmaf(x3.y, q1.w, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x3.y, q2.w, c1);

        q0 = nq0; q1 = nq1; q2 = nq2;
    };
    if constexpr (UNROLL == 4) {
        #pragma unroll 4
        for (int t = 0; t < T_FULL - 1; ++t) body_t(t);
    } else if constexpr (UNROLL == 1) {
        #pragma unroll 1
        for (int t = 0; t < T_FULL - 1; ++t) body_t(t);
    } else {
        #pragma unroll 2
        for (int t = 0; t < T_FULL - 1; ++t) body_t(t);
    }

    fvec4 tq0 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq1 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr ((K_DIM & 3) == 2) {
        tq0 = wp[0];
        tq1 = wp[32];
        if constexpr (N_CHUNKS == 3) tq2 = wp[64];
    }
    {
        constexpr int k = (T_FULL - 1) * 4;
        fvec2 x0 = sa[k + 0];
        fvec2 x1 = sa[k + 1];
        fvec2 x2 = sa[k + 2];
        fvec2 x3 = sa[k + 3];

        a0 = fmaf(x0.x, q0.x, a0); b0 = fmaf(x0.x, q1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x0.x, q2.x, c0);
        a1 = fmaf(x0.y, q0.x, a1); b1 = fmaf(x0.y, q1.x, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x0.y, q2.x, c1);

        a0 = fmaf(x1.x, q0.y, a0); b0 = fmaf(x1.x, q1.y, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x1.x, q2.y, c0);
        a1 = fmaf(x1.y, q0.y, a1); b1 = fmaf(x1.y, q1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x1.y, q2.y, c1);

        a0 = fmaf(x2.x, q0.z, a0); b0 = fmaf(x2.x, q1.z, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x2.x, q2.z, c0);
        a1 = fmaf(x2.y, q0.z, a1); b1 = fmaf(x2.y, q1.z, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x2.y, q2.z, c1);

        a0 = fmaf(x3.x, q0.w, a0); b0 = fmaf(x3.x, q1.w, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x3.x, q2.w, c0);
        a1 = fmaf(x3.y, q0.w, a1); b1 = fmaf(x3.y, q1.w, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x3.y, q2.w, c1);
    }
    if constexpr ((K_DIM & 3) == 2) {
        constexpr int k = T_FULL * 4;
        fvec2 x0 = sa[k + 0];
        fvec2 x1 = sa[k + 1];

        a0 = fmaf(x0.x, tq0.x, a0); b0 = fmaf(x0.x, tq1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x0.x, tq2.x, c0);
        a1 = fmaf(x0.y, tq0.x, a1); b1 = fmaf(x0.y, tq1.x, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x0.y, tq2.x, c1);

        a0 = fmaf(x1.x, tq0.y, a0); b0 = fmaf(x1.x, tq1.y, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x1.x, tq2.y, c0);
        a1 = fmaf(x1.y, tq0.y, a1); b1 = fmaf(x1.y, tq1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x1.y, tq2.y, c1);
    }
    (void)c0; (void)c1;
}

template <bool COMPUTE_ENERGY, int UNROLL = 2>
__device__ __forceinline__ void k2_wsoa_b2_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) fvec2 s_act[2][96];
    __shared__ __align__(16) fvec2 s_d0[2][96];
    __shared__ __align__(16) fvec2 s_d1[2][96];
    __shared__ __align__(16) float s_ro[4][108];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();  // ONLY CTA barrier in the entire kernel!

    const int i0 = static_cast<int>(blockIdx.x) * 4 + wid * 2;
    const int i1 = i0 + 1;
    const bool v0 = (i0 < N);
    const bool v1 = (i1 < N);
    const int64_t ii0 = v0 ? static_cast<int64_t>(i0) : 0;
    const int64_t ii1 = v1 ? static_cast<int64_t>(i1) : 0;
    int t0_r = v0 ? ATYPE[ii0] : 0;
    int t1_r = v1 ? ATYPE[ii1] : 0;
    const int ti0 = (static_cast<uint32_t>(t0_r) < static_cast<uint32_t>(T_ACT)) ? t0_r : 0;
    const int ti1 = (static_cast<uint32_t>(t1_r) < static_cast<uint32_t>(T_ACT)) ? t1_r : 0;

    // Stage A: ReadoutFwd (saves s_ro directly; zero Stage-C recompute!)
    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    float* df_tmp = reinterpret_cast<float*>(s_d0[wid]);
    float* ro0 = s_ro[wid * 2 + 0];
    float* ro1 = s_ro[wid * 2 + 1];
    k2_readout_fwd_wave32<true>(
        RED + ii0 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_tmp, ro0 + 0, ro0 + 88, ro0 + 32, ro0 + 96, ro0 + 64
    );
    __syncwarp(0xffffffffu);
    float lo0 = df_tmp[lane];
    float hi0 = (lane < 30) ? df_tmp[32 + lane] : 0.0f;
    __syncwarp(0xffffffffu);
    k2_readout_fwd_wave32<true>(
        RED + ii1 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        df_tmp, ro1 + 0, ro1 + 88, ro1 + 32, ro1 + 96, ro1 + 64
    );
    __syncwarp(0xffffffffu);
    float lo1 = df_tmp[lane];
    float hi1 = (lane < 30) ? df_tmp[32 + lane] : 0.0f;
    s_act[wid][0  + lane] = fvec2{lo0, lo1};
    s_act[wid][32 + lane] = fvec2{hi0, hi1};
    __syncwarp(0xffffffffu);

    // Stage B: 6-GEMM FittingNet (0 CTA barriers, 0 SHFL_SYNC, 0 inner if branches!)
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* bp0 = B0_TYPE + static_cast<int64_t>(ti0) * 96;
    const gfloat* bp1 = B0_TYPE + static_cast<int64_t>(ti1) * 96;
    float a0 = bp0[lane], b0 = bp0[32 + lane], c0 = bp0[64 + lane];
    float a1 = bp1[lane], b1 = bp1[32 + lane], c1 = bp1[64 + lane];
    wsoa_b2_gemm<62, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane, a0, b0, c0, a1, b1, c1);
    {
        float s;
        s = sigmoid_fast(a0); float h_a0 = a0 * s; float d_a0 = s * (1.0f + a0 * (1.0f - s));
        s = sigmoid_fast(a1); float h_a1 = a1 * s; float d_a1 = s * (1.0f + a1 * (1.0f - s));
        s = sigmoid_fast(b0); float h_b0 = b0 * s; float d_b0 = s * (1.0f + b0 * (1.0f - s));
        s = sigmoid_fast(b1); float h_b1 = b1 * s; float d_b1 = s * (1.0f + b1 * (1.0f - s));
        s = sigmoid_fast(c0); float h_c0 = c0 * s; float d_c0 = s * (1.0f + c0 * (1.0f - s));
        s = sigmoid_fast(c1); float h_c1 = c1 * s; float d_c1 = s * (1.0f + c1 * (1.0f - s));
        s_act[wid][0  + lane] = fvec2{h_a0, h_a1}; s_d0[wid][0  + lane] = fvec2{d_a0, d_a1};
        s_act[wid][32 + lane] = fvec2{h_b0, h_b1}; s_d0[wid][32 + lane] = fvec2{d_b0, d_b1};
        s_act[wid][64 + lane] = fvec2{h_c0, h_c1}; s_d0[wid][64 + lane] = fvec2{d_c0, d_c1};
    }
    __syncwarp(0xffffffffu);

    // F1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fb_a = FB1[lane], fb_b = FB1[32 + lane], fb_c = FB1[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        wsoa_b2_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane, a0, b0, c0, a1, b1, c1);
        fvec2 h0_a = s_act[wid][0  + lane];
        fvec2 h0_b = s_act[wid][32 + lane];
        fvec2 h0_c = s_act[wid][64 + lane];
        float s;
        s = sigmoid_fast(a0); float h_a0 = a0 * s + h0_a.x; float d_a0 = s * (1.0f + a0 * (1.0f - s));
        s = sigmoid_fast(a1); float h_a1 = a1 * s + h0_a.y; float d_a1 = s * (1.0f + a1 * (1.0f - s));
        s = sigmoid_fast(b0); float h_b0 = b0 * s + h0_b.x; float d_b0 = s * (1.0f + b0 * (1.0f - s));
        s = sigmoid_fast(b1); float h_b1 = b1 * s + h0_b.y; float d_b1 = s * (1.0f + b1 * (1.0f - s));
        s = sigmoid_fast(c0); float h_c0 = c0 * s + h0_c.x; float d_c0 = s * (1.0f + c0 * (1.0f - s));
        s = sigmoid_fast(c1); float h_c1 = c1 * s + h0_c.y; float d_c1 = s * (1.0f + c1 * (1.0f - s));
        s_act[wid][0  + lane] = fvec2{h_a0, h_a1}; s_d1[wid][0  + lane] = fvec2{d_a0, d_a1};
        s_act[wid][32 + lane] = fvec2{h_b0, h_b1}; s_d1[wid][32 + lane] = fvec2{d_b0, d_b1};
        s_act[wid][64 + lane] = fvec2{h_c0, h_c1}; s_d1[wid][64 + lane] = fvec2{d_c0, d_c1};
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fb_a = FB2[lane], fb_b = FB2[32 + lane], fb_c = FB2[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        wsoa_b2_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane, a0, b0, c0, a1, b1, c1);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        fvec2 h1_a = COMPUTE_ENERGY ? s_act[wid][0  + lane] : fvec2{0.0f, 0.0f};
        fvec2 h1_b = COMPUTE_ENERGY ? s_act[wid][32 + lane] : fvec2{0.0f, 0.0f};
        fvec2 h1_c = COMPUTE_ENERGY ? s_act[wid][64 + lane] : fvec2{0.0f, 0.0f};
        float s;
        s = sigmoid_fast(a0); float y0_a = a0 * s + h1_a.x; float g_a0 = w3_a * (s * (1.0f + a0 * (1.0f - s)));
        s = sigmoid_fast(a1); float y1_a = a1 * s + h1_a.y; float g_a1 = w3_a * (s * (1.0f + a1 * (1.0f - s)));
        s = sigmoid_fast(b0); float y0_b = b0 * s + h1_b.x; float g_b0 = w3_b * (s * (1.0f + b0 * (1.0f - s)));
        s = sigmoid_fast(b1); float y1_b = b1 * s + h1_b.y; float g_b1 = w3_b * (s * (1.0f + b1 * (1.0f - s)));
        s = sigmoid_fast(c0); float y0_c = c0 * s + h1_c.x; float g_c0 = w3_c * (s * (1.0f + c0 * (1.0f - s)));
        s = sigmoid_fast(c1); float y1_c = c1 * s + h1_c.y; float g_c1 = w3_c * (s * (1.0f + c1 * (1.0f - s)));
        s_act[wid][0  + lane] = fvec2{g_a0, g_a1};
        s_act[wid][32 + lane] = fvec2{g_b0, g_b1};
        s_act[wid][64 + lane] = fvec2{g_c0, g_c1};
        if constexpr (COMPUTE_ENERGY) {
            const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
            gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
            double e0 = energy_96(y0_a, y0_b, y0_c, w3_a, w3_b, w3_c);
            if (lane == 0 && v0) ATOM_E[ii0] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[ti0];
            __syncwarp(0xffffffffu);
            double e1 = energy_96(y1_a, y1_b, y1_c, w3_a, w3_b, w3_c);
            if (lane == 0 && v1) ATOM_E[ii1] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[ti1];
            __syncwarp(0xffffffffu);
        }
        // B2 init: preload FW3 into acc (gh1 stays in acc for B1 residual!)
        a0 = w3_a; b0 = w3_b; c0 = w3_c;
        a1 = w3_a; b1 = w3_b; c1 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2: gh1 in acc -> gz1 = gh1 * s_d1 in s_act
    wsoa_b2_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane, a0, b0, c0, a1, b1, c1);
    {
        fvec2 d1_a = s_d1[wid][0  + lane];
        fvec2 d1_b = s_d1[wid][32 + lane];
        fvec2 d1_c = s_d1[wid][64 + lane];
        s_act[wid][0  + lane] = fvec2{a0 * d1_a.x, a1 * d1_a.y};
        s_act[wid][32 + lane] = fvec2{b0 * d1_b.x, b1 * d1_b.y};
        s_act[wid][64 + lane] = fvec2{c0 * d1_c.x, c1 * d1_c.y};
    }
    __syncwarp(0xffffffffu);

    // B1: gh0 = gh1 (already in acc!) + gz1 @ FW1_T -> gz0 = gh0 * s_d0 in s_act
    wsoa_b2_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane, a0, b0, c0, a1, b1, c1);
    {
        fvec2 d0_a = s_d0[wid][0  + lane];
        fvec2 d0_b = s_d0[wid][32 + lane];
        fvec2 d0_c = s_d0[wid][64 + lane];
        s_act[wid][0  + lane] = fvec2{a0 * d0_a.x, a1 * d0_a.y};
        s_act[wid][32 + lane] = fvec2{b0 * d0_b.x, b1 * d0_b.y};
        s_act[wid][64 + lane] = fvec2{c0 * d0_c.x, c1 * d0_c.y};
    }
    __syncwarp(0xffffffffu);

    // B0: g_desc[0..63]
    a0 = 0.0f; b0 = 0.0f; c0 = 0.0f;
    a1 = 0.0f; b1 = 0.0f; c1 = 0.0f;
    wsoa_b2_gemm<96, 2, 64, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane, a0, b0, c0, a1, b1, c1);
    s_act[wid][0  + lane] = fvec2{a0, a1};
    s_act[wid][32 + lane] = fvec2{b0, b1};
    __syncwarp(0xffffffffu);

    // Stage C: ReadoutBwd using saved s_ro (0 recompute!)
    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    float* gd    = reinterpret_cast<float*>(s_d0[wid]);
    float* act_w = gd + 64;
    gd[lane]      = s_act[wid][0  + lane].x;
    gd[32 + lane] = (lane < 30) ? s_act[wid][32 + lane].x : 0.0f;
    __syncwarp(0xffffffffu);
    k2_readout_bwd_wave32<true>(
        gd, s_a1, s_a2, s_wp2, ro0 + 0, ro0 + 88, ro0 + 32, ro0 + 96, ro0 + 64,
        act_w, G_RED + ii0 * 48, lane, v0
    );
    __syncwarp(0xffffffffu);
    gd[lane]      = s_act[wid][0  + lane].y;
    gd[32 + lane] = (lane < 30) ? s_act[wid][32 + lane].y : 0.0f;
    __syncwarp(0xffffffffu);
    k2_readout_bwd_wave32<true>(
        gd, s_a1, s_a2, s_wp2, ro1 + 0, ro1 + 88, ro1 + 32, ro1 + 96, ro1 + 64,
        act_w, G_RED + ii1 * 48, lane, v1
    );
}

// ---------------------------------------------------------------------------
// 2. K2_WARP_SOA_B4 (4 atoms/warp, fvec4 uniform broadcast + 2-stage LD128 prefetch)
// ---------------------------------------------------------------------------
template <int K_DIM, int N_CHUNKS, int STRIDE, int UNROLL = 1>
__device__ __forceinline__ void wsoa_b4_gemm(
    const fvec4* __restrict__ sa,
    const gvec4* __restrict__ W_pk4,
    int lane,
    float& a0, float& b0, float& c0,
    float& a1, float& b1, float& c1,
    float& a2, float& b2, float& c2,
    float& a3, float& b3, float& c3
) {
    constexpr int T_FULL = K_DIM / 4;
    const gvec4* wp = W_pk4 + lane;
    fvec4 q0 = wp[0];
    fvec4 q1 = wp[32];
    fvec4 q2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (N_CHUNKS == 3) q2 = wp[64];
    wp += STRIDE;

    auto body_t = [&](int t) {
        fvec4 nq0 = wp[0];
        fvec4 nq1 = wp[32];
        fvec4 nq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (N_CHUNKS == 3) nq2 = wp[64];
        wp += STRIDE;

        int k = t * 4;
        {
            fvec4 x0 = sa[k + 0];
            fvec4 x1 = sa[k + 1];
            a0 = fmaf(x0.x, q0.x, a0); b0 = fmaf(x0.x, q1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x0.x, q2.x, c0);
            a1 = fmaf(x0.y, q0.x, a1); b1 = fmaf(x0.y, q1.x, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x0.y, q2.x, c1);
            a2 = fmaf(x0.z, q0.x, a2); b2 = fmaf(x0.z, q1.x, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x0.z, q2.x, c2);
            a3 = fmaf(x0.w, q0.x, a3); b3 = fmaf(x0.w, q1.x, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x0.w, q2.x, c3);

            a0 = fmaf(x1.x, q0.y, a0); b0 = fmaf(x1.x, q1.y, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x1.x, q2.y, c0);
            a1 = fmaf(x1.y, q0.y, a1); b1 = fmaf(x1.y, q1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x1.y, q2.y, c1);
            a2 = fmaf(x1.z, q0.y, a2); b2 = fmaf(x1.z, q1.y, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x1.z, q2.y, c2);
            a3 = fmaf(x1.w, q0.y, a3); b3 = fmaf(x1.w, q1.y, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x1.w, q2.y, c3);
        }
        {
            fvec4 x2 = sa[k + 2];
            fvec4 x3 = sa[k + 3];
            a0 = fmaf(x2.x, q0.z, a0); b0 = fmaf(x2.x, q1.z, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x2.x, q2.z, c0);
            a1 = fmaf(x2.y, q0.z, a1); b1 = fmaf(x2.y, q1.z, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x2.y, q2.z, c1);
            a2 = fmaf(x2.z, q0.z, a2); b2 = fmaf(x2.z, q1.z, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x2.z, q2.z, c2);
            a3 = fmaf(x2.w, q0.z, a3); b3 = fmaf(x2.w, q1.z, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x2.w, q2.z, c3);

            a0 = fmaf(x3.x, q0.w, a0); b0 = fmaf(x3.x, q1.w, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x3.x, q2.w, c0);
            a1 = fmaf(x3.y, q0.w, a1); b1 = fmaf(x3.y, q1.w, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x3.y, q2.w, c1);
            a2 = fmaf(x3.z, q0.w, a2); b2 = fmaf(x3.z, q1.w, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x3.z, q2.w, c2);
            a3 = fmaf(x3.w, q0.w, a3); b3 = fmaf(x3.w, q1.w, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x3.w, q2.w, c3);
        }
        q0 = nq0; q1 = nq1; q2 = nq2;
    };
    if constexpr (UNROLL == 2) {
        #pragma unroll 2
        for (int t = 0; t < T_FULL - 1; ++t) body_t(t);
    } else {
        #pragma unroll 1
        for (int t = 0; t < T_FULL - 1; ++t) body_t(t);
    }

    fvec4 tq0 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq1 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr ((K_DIM & 3) == 2) {
        tq0 = wp[0];
        tq1 = wp[32];
        if constexpr (N_CHUNKS == 3) tq2 = wp[64];
    }
    {
        constexpr int k = (T_FULL - 1) * 4;
        fvec4 x0 = sa[k + 0];
        fvec4 x1 = sa[k + 1];
        a0 = fmaf(x0.x, q0.x, a0); b0 = fmaf(x0.x, q1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x0.x, q2.x, c0);
        a1 = fmaf(x0.y, q0.x, a1); b1 = fmaf(x0.y, q1.x, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x0.y, q2.x, c1);
        a2 = fmaf(x0.z, q0.x, a2); b2 = fmaf(x0.z, q1.x, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x0.z, q2.x, c2);
        a3 = fmaf(x0.w, q0.x, a3); b3 = fmaf(x0.w, q1.x, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x0.w, q2.x, c3);

        a0 = fmaf(x1.x, q0.y, a0); b0 = fmaf(x1.x, q1.y, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x1.x, q2.y, c0);
        a1 = fmaf(x1.y, q0.y, a1); b1 = fmaf(x1.y, q1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x1.y, q2.y, c1);
        a2 = fmaf(x1.z, q0.y, a2); b2 = fmaf(x1.z, q1.y, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x1.z, q2.y, c2);
        a3 = fmaf(x1.w, q0.y, a3); b3 = fmaf(x1.w, q1.y, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x1.w, q2.y, c3);

        fvec4 x2 = sa[k + 2];
        fvec4 x3 = sa[k + 3];
        a0 = fmaf(x2.x, q0.z, a0); b0 = fmaf(x2.x, q1.z, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x2.x, q2.z, c0);
        a1 = fmaf(x2.y, q0.z, a1); b1 = fmaf(x2.y, q1.z, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x2.y, q2.z, c1);
        a2 = fmaf(x2.z, q0.z, a2); b2 = fmaf(x2.z, q1.z, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x2.z, q2.z, c2);
        a3 = fmaf(x2.w, q0.z, a3); b3 = fmaf(x2.w, q1.z, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x2.w, q2.z, c3);

        a0 = fmaf(x3.x, q0.w, a0); b0 = fmaf(x3.x, q1.w, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x3.x, q2.w, c0);
        a1 = fmaf(x3.y, q0.w, a1); b1 = fmaf(x3.y, q1.w, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x3.y, q2.w, c1);
        a2 = fmaf(x3.z, q0.w, a2); b2 = fmaf(x3.z, q1.w, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x3.z, q2.w, c2);
        a3 = fmaf(x3.w, q0.w, a3); b3 = fmaf(x3.w, q1.w, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x3.w, q2.w, c3);
    }
    if constexpr ((K_DIM & 3) == 2) {
        constexpr int k = T_FULL * 4;
        fvec4 x0 = sa[k + 0];
        fvec4 x1 = sa[k + 1];

        a0 = fmaf(x0.x, tq0.x, a0); b0 = fmaf(x0.x, tq1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x0.x, tq2.x, c0);
        a1 = fmaf(x0.y, tq0.x, a1); b1 = fmaf(x0.y, tq1.x, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x0.y, tq2.x, c1);
        a2 = fmaf(x0.z, tq0.x, a2); b2 = fmaf(x0.z, tq1.x, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x0.z, tq2.x, c2);
        a3 = fmaf(x0.w, tq0.x, a3); b3 = fmaf(x0.w, tq1.x, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x0.w, tq2.x, c3);

        a0 = fmaf(x1.x, tq0.y, a0); b0 = fmaf(x1.x, tq1.y, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x1.x, tq2.y, c0);
        a1 = fmaf(x1.y, tq0.y, a1); b1 = fmaf(x1.y, tq1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x1.y, tq2.y, c1);
        a2 = fmaf(x1.z, tq0.y, a2); b2 = fmaf(x1.z, tq1.y, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(x1.z, tq2.y, c2);
        a3 = fmaf(x1.w, tq0.y, a3); b3 = fmaf(x1.w, tq1.y, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(x1.w, tq2.y, c3);
    }
    (void)c0; (void)c1; (void)c2; (void)c3;
}

template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_wsoa_b4_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float   s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) int32_t s_ti[4][4];
    __shared__ __align__(16) fvec4   s_act[4][96];  // 6,144 B
    __shared__ __align__(16) fvec4   s_d0[4][96];   // 6,144 B (also Stage A/C ro_tmp[4][264] = 4,224 B!)
    __shared__ __align__(16) fvec4   s_d1[4][96];   // 6,144 B -> total 18,656 B static LMS (10 CTAs/MP = 40 W/MP!)

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    const int base_w = static_cast<int>(blockIdx.x) * 16 + wid * 4;
    if (lane < 4) {
        int ag = base_w + lane;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[wid][lane] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncthreads();  // ONLY CTA barrier in the entire kernel!

    // Stage A: Wave32 ReadoutFwd for 4 atoms into s_act[wid]
    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    float* tmp_w = reinterpret_cast<float*>(s_d0[wid]);
    float* df_w  = tmp_w + 0;    // 64 floats
    float* ro_w  = tmp_w + 64;   // 108 floats
    float lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
    auto run_ro_a = [&](int a_off, float& lo_out, float& hi_out) {
        int ag = base_w + a_off;
        int64_t ag64 = (ag < N) ? static_cast<int64_t>(ag) : 0;
        k2_readout_fwd_wave32<true>(
            RED + ag64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            df_w, ro_w + 0, ro_w + 88, ro_w + 32, ro_w + 96, ro_w + 64
        );
        __syncwarp(0xffffffffu);
        lo_out = df_w[lane];
        hi_out = (lane < 30) ? df_w[32 + lane] : 0.0f;
        __syncwarp(0xffffffffu);
    };
    run_ro_a(0, lo0, hi0);
    run_ro_a(1, lo1, hi1);
    run_ro_a(2, lo2, hi2);
    run_ro_a(3, lo3, hi3);
    s_act[wid][0  + lane] = fvec4{lo0, lo1, lo2, lo3};
    s_act[wid][32 + lane] = fvec4{hi0, hi1, hi2, hi3};
    __syncwarp(0xffffffffu);

    // Stage B: 6-GEMM FittingNet (0 CTA barriers, 0 SHFL_SYNC, 0 inner if!)
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* bp0 = B0_TYPE + static_cast<int64_t>(s_ti[wid][0]) * 96;
    const gfloat* bp1 = B0_TYPE + static_cast<int64_t>(s_ti[wid][1]) * 96;
    const gfloat* bp2 = B0_TYPE + static_cast<int64_t>(s_ti[wid][2]) * 96;
    const gfloat* bp3 = B0_TYPE + static_cast<int64_t>(s_ti[wid][3]) * 96;
    float a0 = bp0[lane], b0 = bp0[32 + lane], c0 = bp0[64 + lane];
    float a1 = bp1[lane], b1 = bp1[32 + lane], c1 = bp1[64 + lane];
    float a2 = bp2[lane], b2 = bp2[32 + lane], c2 = bp2[64 + lane];
    float a3 = bp3[lane], b3 = bp3[32 + lane], c3 = bp3[64 + lane];
    wsoa_b4_gemm<62, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 ds_a, ds_b, ds_c;
        s_act[wid][0  + lane] = silu_v4(fvec4{a0, a1, a2, a3}, ds_a); s_d0[wid][0  + lane] = ds_a;
        s_act[wid][32 + lane] = silu_v4(fvec4{b0, b1, b2, b3}, ds_b); s_d0[wid][32 + lane] = ds_b;
        s_act[wid][64 + lane] = silu_v4(fvec4{c0, c1, c2, c3}, ds_c); s_d0[wid][64 + lane] = ds_c;
    }
    __syncwarp(0xffffffffu);

    // F1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fb_a = FB1[lane], fb_b = FB1[32 + lane], fb_c = FB1[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane,
                                a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        fvec4 h0_a = s_act[wid][0  + lane], ds_a;
        fvec4 h0_b = s_act[wid][32 + lane], ds_b;
        fvec4 h0_c = s_act[wid][64 + lane], ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{s_a.x + h0_a.x, s_a.y + h0_a.y, s_a.z + h0_a.z, s_a.w + h0_a.w};
        s_act[wid][32 + lane] = fvec4{s_b.x + h0_b.x, s_b.y + h0_b.y, s_b.z + h0_b.z, s_b.w + h0_b.w};
        s_act[wid][64 + lane] = fvec4{s_c.x + h0_c.x, s_c.y + h0_c.y, s_c.z + h0_c.z, s_c.w + h0_c.w};
        s_d1[wid][0  + lane] = ds_a;
        s_d1[wid][32 + lane] = ds_b;
        s_d1[wid][64 + lane] = ds_c;
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fb_a = FB2[lane], fb_b = FB2[32 + lane], fb_c = FB2[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane,
                                a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        fvec4 h1_a = COMPUTE_ENERGY ? s_act[wid][0  + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_b = COMPUTE_ENERGY ? s_act[wid][32 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_c = COMPUTE_ENERGY ? s_act[wid][64 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 ds_a, ds_b, ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{w3_a * ds_a.x, w3_a * ds_a.y, w3_a * ds_a.z, w3_a * ds_a.w};
        s_act[wid][32 + lane] = fvec4{w3_b * ds_b.x, w3_b * ds_b.y, w3_b * ds_b.z, w3_b * ds_b.w};
        s_act[wid][64 + lane] = fvec4{w3_c * ds_c.x, w3_c * ds_c.y, w3_c * ds_c.z, w3_c * ds_c.w};
        if constexpr (COMPUTE_ENERGY) {
            const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
            gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
            double e0 = energy_96(s_a.x + h1_a.x, s_b.x + h1_b.x, s_c.x + h1_c.x, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 0 < N) ATOM_E[static_cast<int64_t>(base_w + 0)] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][0]];
            __syncwarp(0xffffffffu);
            double e1 = energy_96(s_a.y + h1_a.y, s_b.y + h1_b.y, s_c.y + h1_c.y, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 1 < N) ATOM_E[static_cast<int64_t>(base_w + 1)] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][1]];
            __syncwarp(0xffffffffu);
            double e2 = energy_96(s_a.z + h1_a.z, s_b.z + h1_b.z, s_c.z + h1_c.z, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 2 < N) ATOM_E[static_cast<int64_t>(base_w + 2)] = e2 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][2]];
            __syncwarp(0xffffffffu);
            double e3 = energy_96(s_a.w + h1_a.w, s_b.w + h1_b.w, s_c.w + h1_c.w, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 3 < N) ATOM_E[static_cast<int64_t>(base_w + 3)] = e3 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][3]];
            __syncwarp(0xffffffffu);
        }
        a0 = w3_a; b0 = w3_b; c0 = w3_c;
        a1 = w3_a; b1 = w3_b; c1 = w3_c;
        a2 = w3_a; b2 = w3_b; c2 = w3_c;
        a3 = w3_a; b3 = w3_b; c3 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2 -> gh1 in acc, gz1 in s_act
    wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 d1_a = s_d1[wid][0  + lane];
        fvec4 d1_b = s_d1[wid][32 + lane];
        fvec4 d1_c = s_d1[wid][64 + lane];
        s_act[wid][0  + lane] = fvec4{a0 * d1_a.x, a1 * d1_a.y, a2 * d1_a.z, a3 * d1_a.w};
        s_act[wid][32 + lane] = fvec4{b0 * d1_b.x, b1 * d1_b.y, b2 * d1_b.z, b3 * d1_b.w};
        s_act[wid][64 + lane] = fvec4{c0 * d1_c.x, c1 * d1_c.y, c2 * d1_c.z, c3 * d1_c.w};
    }
    __syncwarp(0xffffffffu);

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_act
    wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 d0_a = s_d0[wid][0  + lane];
        fvec4 d0_b = s_d0[wid][32 + lane];
        fvec4 d0_c = s_d0[wid][64 + lane];
        s_act[wid][0  + lane] = fvec4{a0 * d0_a.x, a1 * d0_a.y, a2 * d0_a.z, a3 * d0_a.w};
        s_act[wid][32 + lane] = fvec4{b0 * d0_b.x, b1 * d0_b.y, b2 * d0_b.z, b3 * d0_b.w};
        s_act[wid][64 + lane] = fvec4{c0 * d0_c.x, c1 * d0_c.y, c2 * d0_c.z, c3 * d0_c.w};
    }
    __syncwarp(0xffffffffu);

    // B0 -> g_desc[0..63]
    a0 = 0.0f; b0 = 0.0f; c0 = 0.0f;
    a1 = 0.0f; b1 = 0.0f; c1 = 0.0f;
    a2 = 0.0f; b2 = 0.0f; c2 = 0.0f;
    a3 = 0.0f; b3 = 0.0f; c3 = 0.0f;
    wsoa_b4_gemm<96, 2, 64>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    s_act[wid][0  + lane] = fvec4{a0, a1, a2, a3};
    s_act[wid][32 + lane] = fvec4{b0, b1, b2, b3};
    __syncwarp(0xffffffffu);

    // Stage C: L2-hot ReadoutFwd + ReadoutBwd in unioned s_d0[wid] (0 extra LMS -> 40 W/MP!)
    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    float* gd_w  = tmp_w + 0;    // 64 floats
    float* ro_c  = tmp_w + 64;   // 108 floats
    float* act_w = tmp_w + 172;  // 88 floats (total 260 floats = 1,040 B <= 1,536 B)
    auto run_ro_c = [&](int a_off) {
        int ag = base_w + a_off;
        bool val_a = (ag < N);
        int64_t ag64 = val_a ? static_cast<int64_t>(ag) : 0;
        fvec4 g_lo = s_act[wid][0  + lane];
        fvec4 g_hi = s_act[wid][32 + lane];
        float v_lo = (a_off == 0) ? g_lo.x : ((a_off == 1) ? g_lo.y : ((a_off == 2) ? g_lo.z : g_lo.w));
        float v_hi = (a_off == 0) ? g_hi.x : ((a_off == 1) ? g_hi.y : ((a_off == 2) ? g_hi.z : g_hi.w));
        gd_w[lane]      = v_lo;
        gd_w[32 + lane] = (lane < 30) ? v_hi : 0.0f;
        k2_readout_fwd_wave32<true>(
            RED + ag64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            act_w, ro_c + 0, ro_c + 88, ro_c + 32, ro_c + 96, ro_c + 64
        );
        __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(
            gd_w, s_a1, s_a2, s_wp2, ro_c + 0, ro_c + 88, ro_c + 32, ro_c + 96, ro_c + 64,
            act_w, G_RED + ag64 * 48, lane, val_a
        );
        __syncwarp(0xffffffffu);
    };
    run_ro_c(0);
    run_ro_c(1);
    run_ro_c(2);
    run_ro_c(3);
}

// ---------------------------------------------------------------------------
// 3. Decoupled K2_FIT_WSOA_B4 (128T, 16 atoms/CTA, 6.1 KiB static LMS, 0 CTA barriers!)
// ---------------------------------------------------------------------------
template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_fit_wsoa_b4_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int base_w = static_cast<int>(blockIdx.x) * 16 + wid * 4;

    __shared__ __align__(16) fvec4   s_act[4][96];  // 6,144 B static LMS ONLY!
    __shared__ __align__(16) int32_t s_ti[4][4];

    if (lane < 4) {
        int ag = base_w + lane;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[wid][lane] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    gfloat* __restrict__ FIT_DS0    = desc_ptr<gfloat*>(DESC, DESC_FIT_DS0);
    gfloat* __restrict__ FIT_DS1    = desc_ptr<gfloat*>(DESC, DESC_FIT_DS1);

    const bool v0 = (base_w + 0 < N);
    const bool v1 = (base_w + 1 < N);
    const bool v2 = (base_w + 2 < N);
    const bool v3 = (base_w + 3 < N);
    const int64_t r0 = v0 ? static_cast<int64_t>(base_w + 0) : 0;
    const int64_t r1 = v1 ? static_cast<int64_t>(base_w + 1) : 0;
    const int64_t r2 = v2 ? static_cast<int64_t>(base_w + 2) : 0;
    const int64_t r3 = v3 ? static_cast<int64_t>(base_w + 3) : 0;

    s_act[wid][0  + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + lane] : 0.0f,
                                  v1 ? FIT_DESC64[r1 * 64 + lane] : 0.0f,
                                  v2 ? FIT_DESC64[r2 * 64 + lane] : 0.0f,
                                  v3 ? FIT_DESC64[r3 * 64 + lane] : 0.0f};
    s_act[wid][32 + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + 32 + lane] : 0.0f,
                                  v1 ? FIT_DESC64[r1 * 64 + 32 + lane] : 0.0f,
                                  v2 ? FIT_DESC64[r2 * 64 + 32 + lane] : 0.0f,
                                  v3 ? FIT_DESC64[r3 * 64 + 32 + lane] : 0.0f};
    __syncwarp(0xffffffffu);

    // F0
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* bp0 = B0_TYPE + static_cast<int64_t>(s_ti[wid][0]) * 96;
    const gfloat* bp1 = B0_TYPE + static_cast<int64_t>(s_ti[wid][1]) * 96;
    const gfloat* bp2 = B0_TYPE + static_cast<int64_t>(s_ti[wid][2]) * 96;
    const gfloat* bp3 = B0_TYPE + static_cast<int64_t>(s_ti[wid][3]) * 96;
    float a0 = bp0[lane], b0 = bp0[32 + lane], c0 = bp0[64 + lane];
    float a1 = bp1[lane], b1 = bp1[32 + lane], c1 = bp1[64 + lane];
    float a2 = bp2[lane], b2 = bp2[32 + lane], c2 = bp2[64 + lane];
    float a3 = bp3[lane], b3 = bp3[32 + lane], c3 = bp3[64 + lane];
    wsoa_b4_gemm<62, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 ds_a, ds_b, ds_c;
        s_act[wid][0  + lane] = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        s_act[wid][32 + lane] = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        s_act[wid][64 + lane] = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        if (base_w + 0 < N) { gfloat* p = FIT_DS0 + r0 * 96; p[lane] = ds_a.x; p[32 + lane] = ds_b.x; p[64 + lane] = ds_c.x; }
        if (base_w + 1 < N) { gfloat* p = FIT_DS0 + r1 * 96; p[lane] = ds_a.y; p[32 + lane] = ds_b.y; p[64 + lane] = ds_c.y; }
        if (base_w + 2 < N) { gfloat* p = FIT_DS0 + r2 * 96; p[lane] = ds_a.z; p[32 + lane] = ds_b.z; p[64 + lane] = ds_c.z; }
        if (base_w + 3 < N) { gfloat* p = FIT_DS0 + r3 * 96; p[lane] = ds_a.w; p[32 + lane] = ds_b.w; p[64 + lane] = ds_c.w; }
    }
    __syncwarp(0xffffffffu);

    // F1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fb_a = FB1[lane], fb_b = FB1[32 + lane], fb_c = FB1[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane,
                                a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        fvec4 h0_a = s_act[wid][0  + lane], ds_a;
        fvec4 h0_b = s_act[wid][32 + lane], ds_b;
        fvec4 h0_c = s_act[wid][64 + lane], ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{s_a.x + h0_a.x, s_a.y + h0_a.y, s_a.z + h0_a.z, s_a.w + h0_a.w};
        s_act[wid][32 + lane] = fvec4{s_b.x + h0_b.x, s_b.y + h0_b.y, s_b.z + h0_b.z, s_b.w + h0_b.w};
        s_act[wid][64 + lane] = fvec4{s_c.x + h0_c.x, s_c.y + h0_c.y, s_c.z + h0_c.z, s_c.w + h0_c.w};
        if (base_w + 0 < N) { gfloat* p = FIT_DS1 + r0 * 96; p[lane] = ds_a.x; p[32 + lane] = ds_b.x; p[64 + lane] = ds_c.x; }
        if (base_w + 1 < N) { gfloat* p = FIT_DS1 + r1 * 96; p[lane] = ds_a.y; p[32 + lane] = ds_b.y; p[64 + lane] = ds_c.y; }
        if (base_w + 2 < N) { gfloat* p = FIT_DS1 + r2 * 96; p[lane] = ds_a.z; p[32 + lane] = ds_b.z; p[64 + lane] = ds_c.z; }
        if (base_w + 3 < N) { gfloat* p = FIT_DS1 + r3 * 96; p[lane] = ds_a.w; p[32 + lane] = ds_b.w; p[64 + lane] = ds_c.w; }
    }
    __syncwarp(0xffffffffu);

    // F2 + optional energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fb_a = FB2[lane], fb_b = FB2[32 + lane], fb_c = FB2[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane,
                                a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        fvec4 h1_a = COMPUTE_ENERGY ? s_act[wid][0  + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_b = COMPUTE_ENERGY ? s_act[wid][32 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_c = COMPUTE_ENERGY ? s_act[wid][64 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 ds_a, ds_b, ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{w3_a * ds_a.x, w3_a * ds_a.y, w3_a * ds_a.z, w3_a * ds_a.w};
        s_act[wid][32 + lane] = fvec4{w3_b * ds_b.x, w3_b * ds_b.y, w3_b * ds_b.z, w3_b * ds_b.w};
        s_act[wid][64 + lane] = fvec4{w3_c * ds_c.x, w3_c * ds_c.y, w3_c * ds_c.z, w3_c * ds_c.w};
        if constexpr (COMPUTE_ENERGY) {
            const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
            gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
            double e0 = energy_96(s_a.x + h1_a.x, s_b.x + h1_b.x, s_c.x + h1_c.x, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 0 < N) ATOM_E[r0] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][0]];
            __syncwarp(0xffffffffu);
            double e1 = energy_96(s_a.y + h1_a.y, s_b.y + h1_b.y, s_c.y + h1_c.y, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 1 < N) ATOM_E[r1] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][1]];
            __syncwarp(0xffffffffu);
            double e2 = energy_96(s_a.z + h1_a.z, s_b.z + h1_b.z, s_c.z + h1_c.z, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 2 < N) ATOM_E[r2] = e2 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][2]];
            __syncwarp(0xffffffffu);
            double e3 = energy_96(s_a.w + h1_a.w, s_b.w + h1_b.w, s_c.w + h1_c.w, w3_a, w3_b, w3_c);
            if (lane == 0 && base_w + 3 < N) ATOM_E[r3] = e3 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][3]];
            __syncwarp(0xffffffffu);
        }
        a0 = w3_a; b0 = w3_b; c0 = w3_c;
        a1 = w3_a; b1 = w3_b; c1 = w3_c;
        a2 = w3_a; b2 = w3_b; c2 = w3_c;
        a3 = w3_a; b3 = w3_b; c3 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2 -> gh1 in acc, gz1 in s_act
    wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        const gfloat* p0 = FIT_DS1 + r0 * 96; const gfloat* p1 = FIT_DS1 + r1 * 96;
        const gfloat* p2 = FIT_DS1 + r2 * 96; const gfloat* p3 = FIT_DS1 + r3 * 96;
        s_act[wid][0  + lane] = fvec4{v0 ? a0 * p0[lane]      : 0.0f, v1 ? a1 * p1[lane]      : 0.0f, v2 ? a2 * p2[lane]      : 0.0f, v3 ? a3 * p3[lane]      : 0.0f};
        s_act[wid][32 + lane] = fvec4{v0 ? b0 * p0[32 + lane] : 0.0f, v1 ? b1 * p1[32 + lane] : 0.0f, v2 ? b2 * p2[32 + lane] : 0.0f, v3 ? b3 * p3[32 + lane] : 0.0f};
        s_act[wid][64 + lane] = fvec4{v0 ? c0 * p0[64 + lane] : 0.0f, v1 ? c1 * p1[64 + lane] : 0.0f, v2 ? c2 * p2[64 + lane] : 0.0f, v3 ? c3 * p3[64 + lane] : 0.0f};
    }
    __syncwarp(0xffffffffu);

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_act
    wsoa_b4_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        const gfloat* p0 = FIT_DS0 + r0 * 96; const gfloat* p1 = FIT_DS0 + r1 * 96;
        const gfloat* p2 = FIT_DS0 + r2 * 96; const gfloat* p3 = FIT_DS0 + r3 * 96;
        s_act[wid][0  + lane] = fvec4{v0 ? a0 * p0[lane]      : 0.0f, v1 ? a1 * p1[lane]      : 0.0f, v2 ? a2 * p2[lane]      : 0.0f, v3 ? a3 * p3[lane]      : 0.0f};
        s_act[wid][32 + lane] = fvec4{v0 ? b0 * p0[32 + lane] : 0.0f, v1 ? b1 * p1[32 + lane] : 0.0f, v2 ? b2 * p2[32 + lane] : 0.0f, v3 ? b3 * p3[32 + lane] : 0.0f};
        s_act[wid][64 + lane] = fvec4{v0 ? c0 * p0[64 + lane] : 0.0f, v1 ? c1 * p1[64 + lane] : 0.0f, v2 ? c2 * p2[64 + lane] : 0.0f, v3 ? c3 * p3[64 + lane] : 0.0f};
    }
    __syncwarp(0xffffffffu);

    // B0 -> coalesced write back to FIT_DESC64
    a0 = 0.0f; b0 = 0.0f; c0 = 0.0f;
    a1 = 0.0f; b1 = 0.0f; c1 = 0.0f;
    a2 = 0.0f; b2 = 0.0f; c2 = 0.0f;
    a3 = 0.0f; b3 = 0.0f; c3 = 0.0f;
    wsoa_b4_gemm<96, 2, 64>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane,
                            a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    if (base_w + 0 < N) { FIT_DESC64[r0 * 64 + lane] = a0; FIT_DESC64[r0 * 64 + 32 + lane] = b0; }
    if (base_w + 1 < N) { FIT_DESC64[r1 * 64 + lane] = a1; FIT_DESC64[r1 * 64 + 32 + lane] = b1; }
    if (base_w + 2 < N) { FIT_DESC64[r2 * 64 + lane] = a2; FIT_DESC64[r2 * 64 + 32 + lane] = b2; }
    if (base_w + 3 < N) { FIT_DESC64[r3 * 64 + lane] = a3; FIT_DESC64[r3 * 64 + 32 + lane] = b3; }
}

// ---------------------------------------------------------------------------
// 4. Decoupled K2_FIT_WSOA_B8 (128T, 8 atoms/warp = 32 atoms/CTA, 12.4 KiB static LMS, 0 barriers!)
//    96 FMAs per 3 LD128 + 8 LDS128 (89.7% FMA mix!), 2x weight reuse (402 MB vs 805 MB on A08-L!)
// ---------------------------------------------------------------------------
template <int K_DIM, int N_CHUNKS, int STRIDE>
__device__ __forceinline__ void wsoa_b8_gemm(
    const fvec4* __restrict__ sa_lo,
    const fvec4* __restrict__ sa_hi,
    const gvec4* __restrict__ W_pk4,
    int lane,
    float& a0, float& a1, float& a2, float& a3, float& a4, float& a5, float& a6, float& a7,
    float& b0, float& b1, float& b2, float& b3, float& b4, float& b5, float& b6, float& b7,
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6, float& c7
) {
    auto step_k = [&](int k_idx, float w0, float w1, float w2) {
        fvec4 xl = sa_lo[k_idx];
        fvec4 xh = sa_hi[k_idx];
        a0 = fmaf(xl.x, w0, a0); b0 = fmaf(xl.x, w1, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(xl.x, w2, c0);
        a1 = fmaf(xl.y, w0, a1); b1 = fmaf(xl.y, w1, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(xl.y, w2, c1);
        a2 = fmaf(xl.z, w0, a2); b2 = fmaf(xl.z, w1, b2); if constexpr (N_CHUNKS == 3) c2 = fmaf(xl.z, w2, c2);
        a3 = fmaf(xl.w, w0, a3); b3 = fmaf(xl.w, w1, b3); if constexpr (N_CHUNKS == 3) c3 = fmaf(xl.w, w2, c3);
        a4 = fmaf(xh.x, w0, a4); b4 = fmaf(xh.x, w1, b4); if constexpr (N_CHUNKS == 3) c4 = fmaf(xh.x, w2, c4);
        a5 = fmaf(xh.y, w0, a5); b5 = fmaf(xh.y, w1, b5); if constexpr (N_CHUNKS == 3) c5 = fmaf(xh.y, w2, c5);
        a6 = fmaf(xh.z, w0, a6); b6 = fmaf(xh.z, w1, b6); if constexpr (N_CHUNKS == 3) c6 = fmaf(xh.z, w2, c6);
        a7 = fmaf(xh.w, w0, a7); b7 = fmaf(xh.w, w1, b7); if constexpr (N_CHUNKS == 3) c7 = fmaf(xh.w, w2, c7);
        (void)w2;
    };

    constexpr int T_FULL = K_DIM / 4;
    const gvec4* wp = W_pk4 + lane;
    fvec4 q0 = wp[0];
    fvec4 q1 = wp[32];
    fvec4 q2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (N_CHUNKS == 3) q2 = wp[64];
    wp += STRIDE;

    #pragma unroll 1
    for (int t = 0; t < T_FULL - 1; ++t) {
        fvec4 nq0 = wp[0];
        fvec4 nq1 = wp[32];
        fvec4 nq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (N_CHUNKS == 3) nq2 = wp[64];
        wp += STRIDE;

        int k = t * 4;
        step_k(k + 0, q0.x, q1.x, q2.x);
        step_k(k + 1, q0.y, q1.y, q2.y);
        step_k(k + 2, q0.z, q1.z, q2.z);
        step_k(k + 3, q0.w, q1.w, q2.w);
        q0 = nq0; q1 = nq1; q2 = nq2;
    }

    fvec4 tq0 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq1 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr ((K_DIM & 3) == 2) {
        tq0 = wp[0];
        tq1 = wp[32];
        if constexpr (N_CHUNKS == 3) tq2 = wp[64];
    }
    {
        constexpr int k = (T_FULL - 1) * 4;
        step_k(k + 0, q0.x, q1.x, q2.x);
        step_k(k + 1, q0.y, q1.y, q2.y);
        step_k(k + 2, q0.z, q1.z, q2.z);
        step_k(k + 3, q0.w, q1.w, q2.w);
    }
    if constexpr ((K_DIM & 3) == 2) {
        constexpr int k = T_FULL * 4;
        step_k(k + 0, tq0.x, tq1.x, tq2.x);
        step_k(k + 1, tq0.y, tq1.y, tq2.y);
    }
    (void)c0; (void)c1; (void)c2; (void)c3; (void)c4; (void)c5; (void)c6; (void)c7;
}

template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_fit_wsoa_b8_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int base_w = (static_cast<int>(blockIdx.x) * 4 + wid) * 8;

    __shared__ __align__(16) fvec4   s_act_lo[4][96];  // 6,144 B
    __shared__ __align__(16) fvec4   s_act_hi[4][96];  // 6,144 B
    __shared__ __align__(16) int32_t s_ti[4][8];       //   128 B -> total 12,416 B static LMS, 0 CTA barriers!

    if (lane < 8) {
        int ag = base_w + lane;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[wid][lane] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    gfloat* __restrict__ FIT_DS0    = desc_ptr<gfloat*>(DESC, DESC_FIT_DS0);
    gfloat* __restrict__ FIT_DS1    = desc_ptr<gfloat*>(DESC, DESC_FIT_DS1);

    auto ld_desc_safe = [&](int k, int col_off) -> float {
        int ag = base_w + k;
        return (ag < N) ? FIT_DESC64[static_cast<int64_t>(ag) * 64 + col_off] : 0.0f;
    };

    // Load FIT_DESC64[0..63] coalesced into s_act_lo / s_act_hi (strictly guarded on tail CTAs)
    s_act_lo[wid][0  + lane] = fvec4{ld_desc_safe(0, lane), ld_desc_safe(1, lane),
                                     ld_desc_safe(2, lane), ld_desc_safe(3, lane)};
    s_act_hi[wid][0  + lane] = fvec4{ld_desc_safe(4, lane), ld_desc_safe(5, lane),
                                     ld_desc_safe(6, lane), ld_desc_safe(7, lane)};
    s_act_lo[wid][32 + lane] = fvec4{ld_desc_safe(0, 32 + lane), ld_desc_safe(1, 32 + lane),
                                     ld_desc_safe(2, 32 + lane), ld_desc_safe(3, 32 + lane)};
    s_act_hi[wid][32 + lane] = fvec4{ld_desc_safe(4, 32 + lane), ld_desc_safe(5, 32 + lane),
                                     ld_desc_safe(6, 32 + lane), ld_desc_safe(7, 32 + lane)};
    __syncwarp(0xffffffffu);

    // 24 explicit scalar accumulators (0 local arrays -> guaranteed 0 B private memory!)
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    float c0, c1, c2, c3, c4, c5, c6, c7;

    // F0
    {
        const gfloat* B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
        auto ld_b0 = [&](int k, float& va, float& vb, float& vc) {
            const gfloat* bp = B0_TYPE + static_cast<int64_t>(s_ti[wid][k]) * 96;
            va = bp[lane]; vb = bp[32 + lane]; vc = bp[64 + lane];
        };
        ld_b0(0, a0, b0, c0); ld_b0(1, a1, b1, c1); ld_b0(2, a2, b2, c2); ld_b0(3, a3, b3, c3);
        ld_b0(4, a4, b4, c4); ld_b0(5, a5, b5, c5); ld_b0(6, a6, b6, c6); ld_b0(7, a7, b7, c7);
        wsoa_b8_gemm<62, 3, 96>(s_act_lo[wid], s_act_hi[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane,
                                a0, a1, a2, a3, a4, a5, a6, a7,
                                b0, b1, b2, b3, b4, b5, b6, b7,
                                c0, c1, c2, c3, c4, c5, c6, c7);
        auto act_f0 = [&](int k, float& va, float& vb, float& vc) {
            float sa = sigmoid_fast(va), dsa = sa * (1.0f + va * (1.0f - sa)); va *= sa;
            float sb = sigmoid_fast(vb), dsb = sb * (1.0f + vb * (1.0f - sb)); vb *= sb;
            float sc = sigmoid_fast(vc), dsc = sc * (1.0f + vc * (1.0f - sc)); vc *= sc;
            int ag = base_w + k;
            if (ag < N) {
                gfloat* dp = FIT_DS0 + static_cast<int64_t>(ag) * 96;
                dp[lane] = dsa; dp[32 + lane] = dsb; dp[64 + lane] = dsc;
            }
        };
        act_f0(0, a0, b0, c0); act_f0(1, a1, b1, c1); act_f0(2, a2, b2, c2); act_f0(3, a3, b3, c3);
        act_f0(4, a4, b4, c4); act_f0(5, a5, b5, c5); act_f0(6, a6, b6, c6); act_f0(7, a7, b7, c7);
        s_act_lo[wid][0  + lane] = fvec4{a0, a1, a2, a3}; s_act_hi[wid][0  + lane] = fvec4{a4, a5, a6, a7};
        s_act_lo[wid][32 + lane] = fvec4{b0, b1, b2, b3}; s_act_hi[wid][32 + lane] = fvec4{b4, b5, b6, b7};
        s_act_lo[wid][64 + lane] = fvec4{c0, c1, c2, c3}; s_act_hi[wid][64 + lane] = fvec4{c4, c5, c6, c7};
    }
    __syncwarp(0xffffffffu);

    // F1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fa = FB1[lane], fb = FB1[32 + lane], fc = FB1[64 + lane];
        a0 = fa; a1 = fa; a2 = fa; a3 = fa; a4 = fa; a5 = fa; a6 = fa; a7 = fa;
        b0 = fb; b1 = fb; b2 = fb; b3 = fb; b4 = fb; b5 = fb; b6 = fb; b7 = fb;
        c0 = fc; c1 = fc; c2 = fc; c3 = fc; c4 = fc; c5 = fc; c6 = fc; c7 = fc;
        wsoa_b8_gemm<96, 3, 96>(s_act_lo[wid], s_act_hi[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane,
                                a0, a1, a2, a3, a4, a5, a6, a7,
                                b0, b1, b2, b3, b4, b5, b6, b7,
                                c0, c1, c2, c3, c4, c5, c6, c7);
        auto act_f1_4 = [&](int k_off, fvec4* dst_s, float& v0, float& v1, float& v2, float& v3,
                            float& w0, float& w1, float& w2, float& w3, float& u0, float& u1, float& u2, float& u3) {
            fvec4 h0_a = dst_s[0  + lane], ds_a;
            fvec4 h0_b = dst_s[32 + lane], ds_b;
            fvec4 h0_c = dst_s[64 + lane], ds_c;
            fvec4 s_a = silu_v4(fvec4{v0, v1, v2, v3}, ds_a);
            fvec4 s_b = silu_v4(fvec4{w0, w1, w2, w3}, ds_b);
            fvec4 s_c = silu_v4(fvec4{u0, u1, u2, u3}, ds_c);
            dst_s[0  + lane] = fvec4{s_a.x + h0_a.x, s_a.y + h0_a.y, s_a.z + h0_a.z, s_a.w + h0_a.w};
            dst_s[32 + lane] = fvec4{s_b.x + h0_b.x, s_b.y + h0_b.y, s_b.z + h0_b.z, s_b.w + h0_b.w};
            dst_s[64 + lane] = fvec4{s_c.x + h0_c.x, s_c.y + h0_c.y, s_c.z + h0_c.z, s_c.w + h0_c.w};
            if (base_w + k_off + 0 < N) { gfloat* p = FIT_DS1 + static_cast<int64_t>(base_w + k_off + 0) * 96; p[lane] = ds_a.x; p[32 + lane] = ds_b.x; p[64 + lane] = ds_c.x; }
            if (base_w + k_off + 1 < N) { gfloat* p = FIT_DS1 + static_cast<int64_t>(base_w + k_off + 1) * 96; p[lane] = ds_a.y; p[32 + lane] = ds_b.y; p[64 + lane] = ds_c.y; }
            if (base_w + k_off + 2 < N) { gfloat* p = FIT_DS1 + static_cast<int64_t>(base_w + k_off + 2) * 96; p[lane] = ds_a.z; p[32 + lane] = ds_b.z; p[64 + lane] = ds_c.z; }
            if (base_w + k_off + 3 < N) { gfloat* p = FIT_DS1 + static_cast<int64_t>(base_w + k_off + 3) * 96; p[lane] = ds_a.w; p[32 + lane] = ds_b.w; p[64 + lane] = ds_c.w; }
        };
        act_f1_4(0, s_act_lo[wid], a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3);
        act_f1_4(4, s_act_hi[wid], a4, a5, a6, a7, b4, b5, b6, b7, c4, c5, c6, c7);
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fa = FB2[lane], fb = FB2[32 + lane], fc = FB2[64 + lane];
        a0 = fa; a1 = fa; a2 = fa; a3 = fa; a4 = fa; a5 = fa; a6 = fa; a7 = fa;
        b0 = fb; b1 = fb; b2 = fb; b3 = fb; b4 = fb; b5 = fb; b6 = fb; b7 = fb;
        c0 = fc; c1 = fc; c2 = fc; c3 = fc; c4 = fc; c5 = fc; c6 = fc; c7 = fc;
        wsoa_b8_gemm<96, 3, 96>(s_act_lo[wid], s_act_hi[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane,
                                a0, a1, a2, a3, a4, a5, a6, a7,
                                b0, b1, b2, b3, b4, b5, b6, b7,
                                c0, c1, c2, c3, c4, c5, c6, c7);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        auto act_f2_4 = [&](int k_off, fvec4* dst_s, float v0, float v1, float v2, float v3,
                            float w0, float w1, float w2, float w3, float u0, float u1, float u2, float u3) {
            fvec4 h1_a = COMPUTE_ENERGY ? dst_s[0  + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 h1_b = COMPUTE_ENERGY ? dst_s[32 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 h1_c = COMPUTE_ENERGY ? dst_s[64 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 ds_a, ds_b, ds_c;
            fvec4 s_a = silu_v4(fvec4{v0, v1, v2, v3}, ds_a);
            fvec4 s_b = silu_v4(fvec4{w0, w1, w2, w3}, ds_b);
            fvec4 s_c = silu_v4(fvec4{u0, u1, u2, u3}, ds_c);
            dst_s[0  + lane] = fvec4{w3_a * ds_a.x, w3_a * ds_a.y, w3_a * ds_a.z, w3_a * ds_a.w};
            dst_s[32 + lane] = fvec4{w3_b * ds_b.x, w3_b * ds_b.y, w3_b * ds_b.z, w3_b * ds_b.w};
            dst_s[64 + lane] = fvec4{w3_c * ds_c.x, w3_c * ds_c.y, w3_c * ds_c.z, w3_c * ds_c.w};
            if constexpr (COMPUTE_ENERGY) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                double e0 = energy_96(s_a.x + h1_a.x, s_b.x + h1_b.x, s_c.x + h1_c.x, w3_a, w3_b, w3_c);
                if (lane == 0 && base_w + k_off + 0 < N) ATOM_E[static_cast<int64_t>(base_w + k_off + 0)] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][k_off + 0]];
                __syncwarp(0xffffffffu);
                double e1 = energy_96(s_a.y + h1_a.y, s_b.y + h1_b.y, s_c.y + h1_c.y, w3_a, w3_b, w3_c);
                if (lane == 0 && base_w + k_off + 1 < N) ATOM_E[static_cast<int64_t>(base_w + k_off + 1)] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][k_off + 1]];
                __syncwarp(0xffffffffu);
                double e2 = energy_96(s_a.z + h1_a.z, s_b.z + h1_b.z, s_c.z + h1_c.z, w3_a, w3_b, w3_c);
                if (lane == 0 && base_w + k_off + 2 < N) ATOM_E[static_cast<int64_t>(base_w + k_off + 2)] = e2 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][k_off + 2]];
                __syncwarp(0xffffffffu);
                double e3 = energy_96(s_a.w + h1_a.w, s_b.w + h1_b.w, s_c.w + h1_c.w, w3_a, w3_b, w3_c);
                if (lane == 0 && base_w + k_off + 3 < N) ATOM_E[static_cast<int64_t>(base_w + k_off + 3)] = e3 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][k_off + 3]];
                __syncwarp(0xffffffffu);
            }
        };
        act_f2_4(0, s_act_lo[wid], a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3);
        act_f2_4(4, s_act_hi[wid], a4, a5, a6, a7, b4, b5, b6, b7, c4, c5, c6, c7);
        a0 = w3_a; a1 = w3_a; a2 = w3_a; a3 = w3_a; a4 = w3_a; a5 = w3_a; a6 = w3_a; a7 = w3_a;
        b0 = w3_b; b1 = w3_b; b2 = w3_b; b3 = w3_b; b4 = w3_b; b5 = w3_b; b6 = w3_b; b7 = w3_b;
        c0 = w3_c; c1 = w3_c; c2 = w3_c; c3 = w3_c; c4 = w3_c; c5 = w3_c; c6 = w3_c; c7 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2 -> gh1 in acc (kept for B1 residual!), gz1 in s_act_lo / s_act_hi
    wsoa_b8_gemm<96, 3, 96>(s_act_lo[wid], s_act_hi[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane,
                            a0, a1, a2, a3, a4, a5, a6, a7,
                            b0, b1, b2, b3, b4, b5, b6, b7,
                            c0, c1, c2, c3, c4, c5, c6, c7);
    {
        auto mul_ds_4 = [&](int k_off, const gfloat* DS_BUF, fvec4* dst_s,
                            float v0, float v1, float v2, float v3,
                            float w0, float w1, float w2, float w3,
                            float u0, float u1, float u2, float u3) {
            bool ok0 = (base_w + k_off + 0 < N), ok1 = (base_w + k_off + 1 < N);
            bool ok2 = (base_w + k_off + 2 < N), ok3 = (base_w + k_off + 3 < N);
            const gfloat* p0 = DS_BUF + (ok0 ? static_cast<int64_t>(base_w + k_off + 0) : 0) * 96;
            const gfloat* p1 = DS_BUF + (ok1 ? static_cast<int64_t>(base_w + k_off + 1) : 0) * 96;
            const gfloat* p2 = DS_BUF + (ok2 ? static_cast<int64_t>(base_w + k_off + 2) : 0) * 96;
            const gfloat* p3 = DS_BUF + (ok3 ? static_cast<int64_t>(base_w + k_off + 3) : 0) * 96;
            dst_s[0  + lane] = fvec4{ok0 ? v0 * p0[lane]      : 0.0f, ok1 ? v1 * p1[lane]      : 0.0f, ok2 ? v2 * p2[lane]      : 0.0f, ok3 ? v3 * p3[lane]      : 0.0f};
            dst_s[32 + lane] = fvec4{ok0 ? w0 * p0[32 + lane] : 0.0f, ok1 ? w1 * p1[32 + lane] : 0.0f, ok2 ? w2 * p2[32 + lane] : 0.0f, ok3 ? w3 * p3[32 + lane] : 0.0f};
            dst_s[64 + lane] = fvec4{ok0 ? u0 * p0[64 + lane] : 0.0f, ok1 ? u1 * p1[64 + lane] : 0.0f, ok2 ? u2 * p2[64 + lane] : 0.0f, ok3 ? u3 * p3[64 + lane] : 0.0f};
        };
        mul_ds_4(0, FIT_DS1, s_act_lo[wid], a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3);
        mul_ds_4(4, FIT_DS1, s_act_hi[wid], a4, a5, a6, a7, b4, b5, b6, b7, c4, c5, c6, c7);
    }
    __syncwarp(0xffffffffu);

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_act_lo / s_act_hi
    wsoa_b8_gemm<96, 3, 96>(s_act_lo[wid], s_act_hi[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane,
                            a0, a1, a2, a3, a4, a5, a6, a7,
                            b0, b1, b2, b3, b4, b5, b6, b7,
                            c0, c1, c2, c3, c4, c5, c6, c7);
    {
        auto mul_ds_4 = [&](int k_off, const gfloat* DS_BUF, fvec4* dst_s,
                            float v0, float v1, float v2, float v3,
                            float w0, float w1, float w2, float w3,
                            float u0, float u1, float u2, float u3) {
            bool ok0 = (base_w + k_off + 0 < N), ok1 = (base_w + k_off + 1 < N);
            bool ok2 = (base_w + k_off + 2 < N), ok3 = (base_w + k_off + 3 < N);
            const gfloat* p0 = DS_BUF + (ok0 ? static_cast<int64_t>(base_w + k_off + 0) : 0) * 96;
            const gfloat* p1 = DS_BUF + (ok1 ? static_cast<int64_t>(base_w + k_off + 1) : 0) * 96;
            const gfloat* p2 = DS_BUF + (ok2 ? static_cast<int64_t>(base_w + k_off + 2) : 0) * 96;
            const gfloat* p3 = DS_BUF + (ok3 ? static_cast<int64_t>(base_w + k_off + 3) : 0) * 96;
            dst_s[0  + lane] = fvec4{ok0 ? v0 * p0[lane]      : 0.0f, ok1 ? v1 * p1[lane]      : 0.0f, ok2 ? v2 * p2[lane]      : 0.0f, ok3 ? v3 * p3[lane]      : 0.0f};
            dst_s[32 + lane] = fvec4{ok0 ? w0 * p0[32 + lane] : 0.0f, ok1 ? w1 * p1[32 + lane] : 0.0f, ok2 ? w2 * p2[32 + lane] : 0.0f, ok3 ? w3 * p3[32 + lane] : 0.0f};
            dst_s[64 + lane] = fvec4{ok0 ? u0 * p0[64 + lane] : 0.0f, ok1 ? u1 * p1[64 + lane] : 0.0f, ok2 ? u2 * p2[64 + lane] : 0.0f, ok3 ? u3 * p3[64 + lane] : 0.0f};
        };
        mul_ds_4(0, FIT_DS0, s_act_lo[wid], a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3);
        mul_ds_4(4, FIT_DS0, s_act_hi[wid], a4, a5, a6, a7, b4, b5, b6, b7, c4, c5, c6, c7);
    }
    __syncwarp(0xffffffffu);

    // B0 -> coalesced write back to FIT_DESC64
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f; a4 = 0.0f; a5 = 0.0f; a6 = 0.0f; a7 = 0.0f;
    b0 = 0.0f; b1 = 0.0f; b2 = 0.0f; b3 = 0.0f; b4 = 0.0f; b5 = 0.0f; b6 = 0.0f; b7 = 0.0f;
    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f; c4 = 0.0f; c5 = 0.0f; c6 = 0.0f; c7 = 0.0f;
    wsoa_b8_gemm<96, 2, 64>(s_act_lo[wid], s_act_hi[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane,
                            a0, a1, a2, a3, a4, a5, a6, a7,
                            b0, b1, b2, b3, b4, b5, b6, b7,
                            c0, c1, c2, c3, c4, c5, c6, c7);
    auto st_gd = [&](int k, float va, float vb) {
        int ag = base_w + k;
        if (ag < N) {
            gfloat* dp = FIT_DESC64 + static_cast<int64_t>(ag) * 64;
            dp[lane] = va; dp[32 + lane] = vb;
        }
    };
    st_gd(0, a0, b0); st_gd(1, a1, b1); st_gd(2, a2, b2); st_gd(3, a3, b3);
    st_gd(4, a4, b4); st_gd(5, a5, b5); st_gd(6, a6, b6); st_gd(7, a7, b7);
}

// ---------------------------------------------------------------------------
// 5. K2_ASTAT8_V2 (Fused 96T, M=8) & K2_FIT_ASTAT16_V2 (Decoupled 192T, M=16)
//    Feature-major s_act_lo/hi[96], outer-product 8-way independent FMA (0 RAW!),
//    2-stage LD128 q/nq weight prefetch, peeled last step (0 inner if branches!), treg <= 60!
// ---------------------------------------------------------------------------
template <int K_DIM, int N_STRIDE>
__device__ __forceinline__ void astat8_v2_gemm(
    const fvec4* __restrict__ sa_lo,
    const fvec4* __restrict__ sa_hi,
    const gvec4* __restrict__ W_pk4,
    int col,
    float& a0, float& a1, float& a2, float& a3,
    float& a4, float& a5, float& a6, float& a7
) {
    auto step_k = [&](int k_idx, float w) {
        fvec4 xl = sa_lo[k_idx];
        fvec4 xh = sa_hi[k_idx];
        a0 = fmaf(xl.x, w, a0); a1 = fmaf(xl.y, w, a1); a2 = fmaf(xl.z, w, a2); a3 = fmaf(xl.w, w, a3);
        a4 = fmaf(xh.x, w, a4); a5 = fmaf(xh.y, w, a5); a6 = fmaf(xh.z, w, a6); a7 = fmaf(xh.w, w, a7);
    };

    constexpr int T_FULL = K_DIM / 4;
    const gvec4* wp = W_pk4 + col;
    fvec4 q = wp[0];
    wp += N_STRIDE;

    #pragma unroll 2
    for (int t = 0; t < T_FULL - 1; ++t) {
        fvec4 nq = wp[0];
        wp += N_STRIDE;
        int k = t * 4;
        step_k(k + 0, q.x);
        step_k(k + 1, q.y);
        step_k(k + 2, q.z);
        step_k(k + 3, q.w);
        q = nq;
    }

    fvec4 tq = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr ((K_DIM & 3) == 2) {
        tq = wp[0];
    }
    {
        constexpr int k = (T_FULL - 1) * 4;
        step_k(k + 0, q.x);
        step_k(k + 1, q.y);
        step_k(k + 2, q.z);
        step_k(k + 3, q.w);
    }
    if constexpr ((K_DIM & 3) == 2) {
        constexpr int k = T_FULL * 4;
        step_k(k + 0, tq.x);
        step_k(k + 1, tq.y);
    }
}

template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_astat8_v2_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid  = threadIdx.x;        // 0..95 (3 warps)
    const int wid  = tid >> 5;           // 0..2
    const int lane = tid & 31;           // 0..31
    const int col  = wid * 32 + lane;    // 0..95
    const int base = static_cast<int>(blockIdx.x) * 8;

    __shared__ __align__(16) float   s_act_lo_f[96][4];  // 1,536 B (atoms 0..3)
    __shared__ __align__(16) float   s_act_hi_f[96][4];  // 1,536 B (atoms 4..7)
    __shared__ __align__(16) float   s_ro[8][108];       // 3,456 B (saved ReadoutFwd!)
    __shared__ __align__(16) float   s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) int32_t s_ti[8];
    union AstatV2Stage {
        float df_tmp[3][64];   //   768 B (Stage A/C df/gd)
        float act_w[3][152];   // 1,824 B (Stage C gd[64] + act_w[88])
        __align__(16) double ey[4][14];
    };
    __shared__ __align__(16) AstatV2Stage u;

    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    if (tid < 8) {
        int ag = base + tid;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[tid] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncthreads();

    // Stage A: Parallel 3-warp ReadoutFwd -> feature-major s_act_lo_f / s_act_hi_f
    #pragma unroll 1
    for (int aa = wid; aa < 8; aa += 3) {
        int ag = base + aa;
        int64_t ag64 = (ag < N) ? static_cast<int64_t>(ag) : 0;
        float* ro = s_ro[aa];
        float* df = u.df_tmp[wid];
        k2_readout_fwd_wave32<true>(
            RED + ag64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
            df, ro + 0, ro + 88, ro + 32, ro + 96, ro + 64
        );
        __syncwarp(0xffffffffu);
        float d_lo = df[lane];
        float d_hi = (lane < 30) ? df[32 + lane] : 0.0f;
        if (aa < 4) {
            s_act_lo_f[lane][aa]      = d_lo;
            s_act_lo_f[32 + lane][aa] = d_hi;
        } else {
            s_act_hi_f[lane][aa - 4]      = d_lo;
            s_act_hi_f[32 + lane][aa - 4] = d_hi;
        }
        __syncwarp(0xffffffffu);
    }
    __syncthreads();

    fvec4* s_lo = reinterpret_cast<fvec4*>(s_act_lo_f);
    fvec4* s_hi = reinterpret_cast<fvec4*>(s_act_hi_f);

    float a0, a1, a2, a3, a4, a5, a6, a7;
    float d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7;
    float d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7;

    // F0
    {
        const gfloat* B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
        a0 = B0_TYPE[static_cast<int64_t>(s_ti[0]) * 96 + col];
        a1 = B0_TYPE[static_cast<int64_t>(s_ti[1]) * 96 + col];
        a2 = B0_TYPE[static_cast<int64_t>(s_ti[2]) * 96 + col];
        a3 = B0_TYPE[static_cast<int64_t>(s_ti[3]) * 96 + col];
        a4 = B0_TYPE[static_cast<int64_t>(s_ti[4]) * 96 + col];
        a5 = B0_TYPE[static_cast<int64_t>(s_ti[5]) * 96 + col];
        a6 = B0_TYPE[static_cast<int64_t>(s_ti[6]) * 96 + col];
        a7 = B0_TYPE[static_cast<int64_t>(s_ti[7]) * 96 + col];
        astat8_v2_gemm<62, 96>(s_lo, s_hi, desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
    }
    __syncthreads();
    {
        fvec4 ds_lo, ds_hi;
        s_lo[col] = silu_v4(fvec4{a0, a1, a2, a3}, ds_lo);
        s_hi[col] = silu_v4(fvec4{a4, a5, a6, a7}, ds_hi);
        d0_0 = ds_lo.x; d0_1 = ds_lo.y; d0_2 = ds_lo.z; d0_3 = ds_lo.w;
        d0_4 = ds_hi.x; d0_5 = ds_hi.y; d0_6 = ds_hi.z; d0_7 = ds_hi.w;
    }
    __syncthreads();

    // F1 + residual
    {
        float b = desc_ptr<const gfloat*>(DESC, DESC_FB1)[col];
        a0 = b; a1 = b; a2 = b; a3 = b; a4 = b; a5 = b; a6 = b; a7 = b;
        astat8_v2_gemm<96, 96>(s_lo, s_hi, desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
    }
    __syncthreads();
    {
        fvec4 h0_lo = s_lo[col], h0_hi = s_hi[col], ds_lo, ds_hi;
        fvec4 s0_lo = silu_v4(fvec4{a0, a1, a2, a3}, ds_lo);
        fvec4 s0_hi = silu_v4(fvec4{a4, a5, a6, a7}, ds_hi);
        s_lo[col] = fvec4{s0_lo.x + h0_lo.x, s0_lo.y + h0_lo.y, s0_lo.z + h0_lo.z, s0_lo.w + h0_lo.w};
        s_hi[col] = fvec4{s0_hi.x + h0_hi.x, s0_hi.y + h0_hi.y, s0_hi.z + h0_hi.z, s0_hi.w + h0_hi.w};
        d1_0 = ds_lo.x; d1_1 = ds_lo.y; d1_2 = ds_lo.z; d1_3 = ds_lo.w;
        d1_4 = ds_hi.x; d1_5 = ds_hi.y; d1_6 = ds_hi.z; d1_7 = ds_hi.w;
    }
    __syncthreads();

    // F2 + optional FP64 energy + gz2
    {
        float b = desc_ptr<const gfloat*>(DESC, DESC_FB2)[col];
        a0 = b; a1 = b; a2 = b; a3 = b; a4 = b; a5 = b; a6 = b; a7 = b;
        astat8_v2_gemm<96, 96>(s_lo, s_hi, desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
    }
    __syncthreads();
    {
        float w3 = desc_ptr<const gfloat*>(DESC, DESC_FW3)[col];
        fvec4 h1_lo = COMPUTE_ENERGY ? s_lo[col] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_hi = COMPUTE_ENERGY ? s_hi[col] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 ds_lo, ds_hi;
        fvec4 s2_lo = silu_v4(fvec4{a0, a1, a2, a3}, ds_lo);
        fvec4 s2_hi = silu_v4(fvec4{a4, a5, a6, a7}, ds_hi);
        s_lo[col] = fvec4{w3 * ds_lo.x, w3 * ds_lo.y, w3 * ds_lo.z, w3 * ds_lo.w};
        s_hi[col] = fvec4{w3 * ds_hi.x, w3 * ds_hi.y, w3 * ds_hi.z, w3 * ds_hi.w};
        if constexpr (COMPUTE_ENERGY) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float h2 = k < 4 ? s2_lo[k] + h1_lo[k] : s2_hi[k-4] + h1_hi[k-4];
                double e = wsum64_3arg(energy_product(h2, w3));
                if (lane == 0) u.ey[energy_slot(wid)][energy_slot(k)] = e;
                __syncwarp(0xffffffffu);
            }
        }
        a0 = w3; a1 = w3; a2 = w3; a3 = w3; a4 = w3; a5 = w3; a6 = w3; a7 = w3;
    }
    __syncthreads();
    if constexpr (COMPUTE_ENERGY) {
        if (wid == 0 && lane < 8) {
            int ag = base + lane;
            if (ag < N) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                int k = energy_slot(lane);
                double y = u.ey[0][k] + u.ey[1][k] + u.ey[3][k];
                ATOM_E[static_cast<int64_t>(ag)] = y + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[lane]];
            }
        }
    }

    // B2 -> gh1 in acc, gz1 in s_lo/s_hi
    astat8_v2_gemm<96, 96>(s_lo, s_hi, desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), col,
                           a0, a1, a2, a3, a4, a5, a6, a7);
    __syncthreads();
    s_lo[col] = fvec4{a0 * d1_0, a1 * d1_1, a2 * d1_2, a3 * d1_3};
    s_hi[col] = fvec4{a4 * d1_4, a5 * d1_5, a6 * d1_6, a7 * d1_7};
    __syncthreads();

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_lo/s_hi
    astat8_v2_gemm<96, 96>(s_lo, s_hi, desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), col,
                           a0, a1, a2, a3, a4, a5, a6, a7);
    __syncthreads();
    s_lo[col] = fvec4{a0 * d0_0, a1 * d0_1, a2 * d0_2, a3 * d0_3};
    s_hi[col] = fvec4{a4 * d0_4, a5 * d0_5, a6 * d0_6, a7 * d0_7};
    __syncthreads();

    // B0 -> warps 0..1 compute g_desc[0..63]
    if (wid < 2) {
        a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f; a4 = 0.0f; a5 = 0.0f; a6 = 0.0f; a7 = 0.0f;
        astat8_v2_gemm<96, 64>(s_lo, s_hi, desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
    }
    __syncthreads();
    if (wid < 2) {
        s_lo[col] = fvec4{a0, a1, a2, a3};
        s_hi[col] = fvec4{a4, a5, a6, a7};
    }
    __syncthreads();

    // Stage C: Parallel 3-warp ReadoutBwd reading saved s_ro[aa]
    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    #pragma unroll 1
    for (int aa = wid; aa < 8; aa += 3) {
        int ag = base + aa;
        bool val_a = (ag < N);
        int64_t ag64 = val_a ? static_cast<int64_t>(ag) : 0;
        float* gd    = u.act_w[wid] + 0;
        float* act_w = u.act_w[wid] + 64;
        if (aa < 4) {
            gd[lane]      = s_act_lo_f[lane][aa];
            gd[32 + lane] = (lane < 30) ? s_act_lo_f[32 + lane][aa] : 0.0f;
        } else {
            gd[lane]      = s_act_hi_f[lane][aa - 4];
            gd[32 + lane] = (lane < 30) ? s_act_hi_f[32 + lane][aa - 4] : 0.0f;
        }
        __syncwarp(0xffffffffu);
        const float* ro = s_ro[aa];
        k2_readout_bwd_wave32<true>(
            gd, s_a1, s_a2, s_wp2, ro + 0, ro + 88, ro + 32, ro + 96, ro + 64,
            act_w, G_RED + ag64 * 48, lane, val_a
        );
        __syncwarp(0xffffffffu);
    }
}

template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_fit_astat16_v2_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid    = threadIdx.x;          // 0..191 (6 warps)
    const int wid    = tid >> 5;             // 0..5
    const int lane   = tid & 31;             // 0..31
    const int m_half = (wid >= 3) ? 1 : 0;   // 0 = atoms 0..7, 1 = atoms 8..15
    const int w_col  = wid - m_half * 3;     // 0..2
    const int col    = w_col * 32 + lane;    // 0..95
    const int base   = static_cast<int>(blockIdx.x) * 16;
    const int base_h = base + m_half * 8;

    __shared__ __align__(16) fvec4   s_lo[2][96];  // 3,072 B
    __shared__ __align__(16) fvec4   s_hi[2][96];  // 3,072 B
    __shared__ __align__(16) int32_t s_ti[2][8];   //    64 B
    __shared__ __align__(16) double  s_ey[2][4][14];

    if (tid < 16) {
        int ag = base + tid;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[tid >> 3][tid & 7] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    auto row_h = [&](int k) -> int64_t {
        int ag = base_h + k;
        return (ag < N) ? static_cast<int64_t>(ag) : 0;
    };
    auto ld_h = [&](int k) -> float {
        int ag = base_h + k;
        return (ag < N) ? FIT_DESC64[static_cast<int64_t>(ag) * 64 + col] : 0.0f;
    };
    if (w_col < 2) {
        s_lo[m_half][col] = fvec4{ld_h(0), ld_h(1), ld_h(2), ld_h(3)};
        s_hi[m_half][col] = fvec4{ld_h(4), ld_h(5), ld_h(6), ld_h(7)};
    }
    __syncthreads();

    float a0, a1, a2, a3, a4, a5, a6, a7;
    float d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7;
    float d1_0, d1_1, d1_2, d1_3, d1_4, d1_5, d1_6, d1_7;

    // F0
    {
        const gfloat* B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
        a0 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][0]) * 96 + col];
        a1 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][1]) * 96 + col];
        a2 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][2]) * 96 + col];
        a3 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][3]) * 96 + col];
        a4 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][4]) * 96 + col];
        a5 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][5]) * 96 + col];
        a6 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][6]) * 96 + col];
        a7 = B0_TYPE[static_cast<int64_t>(s_ti[m_half][7]) * 96 + col];
        astat8_v2_gemm<62, 96>(s_lo[m_half], s_hi[m_half], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
    }
    __syncthreads();
    {
        fvec4 ds_lo, ds_hi;
        s_lo[m_half][col] = silu_v4(fvec4{a0, a1, a2, a3}, ds_lo);
        s_hi[m_half][col] = silu_v4(fvec4{a4, a5, a6, a7}, ds_hi);
        d0_0 = ds_lo.x; d0_1 = ds_lo.y; d0_2 = ds_lo.z; d0_3 = ds_lo.w;
        d0_4 = ds_hi.x; d0_5 = ds_hi.y; d0_6 = ds_hi.z; d0_7 = ds_hi.w;
    }
    __syncthreads();

    // F1 + residual
    {
        float b = desc_ptr<const gfloat*>(DESC, DESC_FB1)[col];
        a0 = b; a1 = b; a2 = b; a3 = b; a4 = b; a5 = b; a6 = b; a7 = b;
        astat8_v2_gemm<96, 96>(s_lo[m_half], s_hi[m_half], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
    }
    __syncthreads();
    {
        fvec4 h0_lo = s_lo[m_half][col], h0_hi = s_hi[m_half][col], ds_lo, ds_hi;
        fvec4 s0_lo = silu_v4(fvec4{a0, a1, a2, a3}, ds_lo);
        fvec4 s0_hi = silu_v4(fvec4{a4, a5, a6, a7}, ds_hi);
        s_lo[m_half][col] = fvec4{s0_lo.x + h0_lo.x, s0_lo.y + h0_lo.y, s0_lo.z + h0_lo.z, s0_lo.w + h0_lo.w};
        s_hi[m_half][col] = fvec4{s0_hi.x + h0_hi.x, s0_hi.y + h0_hi.y, s0_hi.z + h0_hi.z, s0_hi.w + h0_hi.w};
        d1_0 = ds_lo.x; d1_1 = ds_lo.y; d1_2 = ds_lo.z; d1_3 = ds_lo.w;
        d1_4 = ds_hi.x; d1_5 = ds_hi.y; d1_6 = ds_hi.z; d1_7 = ds_hi.w;
    }
    __syncthreads();

    // F2 + optional FP64 energy + gz2
    {
        float b = desc_ptr<const gfloat*>(DESC, DESC_FB2)[col];
        a0 = b; a1 = b; a2 = b; a3 = b; a4 = b; a5 = b; a6 = b; a7 = b;
        astat8_v2_gemm<96, 96>(s_lo[m_half], s_hi[m_half], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
    }
    __syncthreads();
    {
        float w3 = desc_ptr<const gfloat*>(DESC, DESC_FW3)[col];
        fvec4 h1_lo = COMPUTE_ENERGY ? s_lo[m_half][col] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_hi = COMPUTE_ENERGY ? s_hi[m_half][col] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 ds_lo, ds_hi;
        fvec4 s2_lo = silu_v4(fvec4{a0, a1, a2, a3}, ds_lo);
        fvec4 s2_hi = silu_v4(fvec4{a4, a5, a6, a7}, ds_hi);
        s_lo[m_half][col] = fvec4{w3 * ds_lo.x, w3 * ds_lo.y, w3 * ds_lo.z, w3 * ds_lo.w};
        s_hi[m_half][col] = fvec4{w3 * ds_hi.x, w3 * ds_hi.y, w3 * ds_hi.z, w3 * ds_hi.w};
        if constexpr (COMPUTE_ENERGY) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float h2 = k < 4 ? s2_lo[k] + h1_lo[k] : s2_hi[k-4] + h1_hi[k-4];
                double e = wsum64_3arg(energy_product(h2, w3));
                if (lane == 0) s_ey[m_half][energy_slot(w_col)][energy_slot(k)] = e;
                __syncwarp(0xffffffffu);
            }
        }
        a0 = w3; a1 = w3; a2 = w3; a3 = w3; a4 = w3; a5 = w3; a6 = w3; a7 = w3;
    }
    __syncthreads();
    if constexpr (COMPUTE_ENERGY) {
        if (tid < 16) {
            int ag = base + tid;
            if (ag < N) {
                int h = tid >> 3;
                int k = tid & 7;
                int slot = energy_slot(k);
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                double y = s_ey[h][0][slot] + s_ey[h][1][slot] + s_ey[h][3][slot];
                ATOM_E[static_cast<int64_t>(ag)] = y + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[h][k]];
            }
        }
    } else {
        (void)s_ey;
    }

    // B2 -> gh1 in acc, gz1 in s_lo/s_hi
    astat8_v2_gemm<96, 96>(s_lo[m_half], s_hi[m_half], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), col,
                           a0, a1, a2, a3, a4, a5, a6, a7);
    __syncthreads();
    s_lo[m_half][col] = fvec4{a0 * d1_0, a1 * d1_1, a2 * d1_2, a3 * d1_3};
    s_hi[m_half][col] = fvec4{a4 * d1_4, a5 * d1_5, a6 * d1_6, a7 * d1_7};
    __syncthreads();

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_lo/s_hi
    astat8_v2_gemm<96, 96>(s_lo[m_half], s_hi[m_half], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), col,
                           a0, a1, a2, a3, a4, a5, a6, a7);
    __syncthreads();
    s_lo[m_half][col] = fvec4{a0 * d0_0, a1 * d0_1, a2 * d0_2, a3 * d0_3};
    s_hi[m_half][col] = fvec4{a4 * d0_4, a5 * d0_5, a6 * d0_6, a7 * d0_7};
    __syncthreads();

    // B0 -> coalesced write back to FIT_DESC64
    if (w_col < 2) {
        a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f; a4 = 0.0f; a5 = 0.0f; a6 = 0.0f; a7 = 0.0f;
        astat8_v2_gemm<96, 64>(s_lo[m_half], s_hi[m_half], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), col,
                               a0, a1, a2, a3, a4, a5, a6, a7);
        if (base_h + 0 < N) FIT_DESC64[row_h(0) * 64 + col] = a0;
        if (base_h + 1 < N) FIT_DESC64[row_h(1) * 64 + col] = a1;
        if (base_h + 2 < N) FIT_DESC64[row_h(2) * 64 + col] = a2;
        if (base_h + 3 < N) FIT_DESC64[row_h(3) * 64 + col] = a3;
        if (base_h + 4 < N) FIT_DESC64[row_h(4) * 64 + col] = a4;
        if (base_h + 5 < N) FIT_DESC64[row_h(5) * 64 + col] = a5;
        if (base_h + 6 < N) FIT_DESC64[row_h(6) * 64 + col] = a6;
        if (base_h + 7 < N) FIT_DESC64[row_h(7) * 64 + col] = a7;
    }
}

// ---------------------------------------------------------------------------
// 6. P1b Compacted K1_OPT_X4 (`use_jet = 22` non-rev & `use_jet = 23` rev_slot)
//    - CTA-cached s_shifts[81] + 32-lane warp-compaction queue (eliminates dead-lane math!)
//    - Exact FP64 `r2_64 > 0.0 && r2_64 <= 36.0` cutoff
//    - USE_REV_SLOT: packs `(p << 22) | rev_slot` into ACT_REV_P, zeroes !keep F_EDGE (0 memset!)
// ---------------------------------------------------------------------------
template <bool V>
struct R3BoolTag { static constexpr bool value = V; };

template <bool USE_REV_SLOT>
__device__ __forceinline__ void k1_opt_x4_core(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const int32_t* __restrict__ REV_SLOT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    int N, int T_ACT, int CAP, int NS
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    gint32*       __restrict__ ACT_NBR    = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32*       __restrict__ ACT_CNT    = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gfloat*       __restrict__ RED        = desc_ptr<gfloat*>(DESC, DESC_RED);
    gint32*       __restrict__ ACT_REV_P  = USE_REV_SLOT ? desc_ptr<gint32*>(DESC, DESC_ACT_REV_P) : nullptr;
    gvec4*        __restrict__ F_EDGE     = USE_REV_SLOT ? desc_ptr<gvec4*>(DESC, DESC_F_EDGE) : nullptr;

    __shared__ __align__(16) double  s_shifts[81];    //   648 B
    __shared__ __align__(16) float   s_sc[4][64];     // 1,024 B
    __shared__ __align__(16) float   s_sh[4][64];     // 1,024 B
    __shared__ __align__(16) float   s_q_dx[4][32];   //   512 B
    __shared__ __align__(16) float   s_q_dy[4][32];   //   512 B
    __shared__ __align__(16) float   s_q_dz[4][32];   //   512 B
    __shared__ __align__(16) int32_t s_q_tj[4][32];   //   512 B -> total 4,744 B static LMS!

    const bool cache_shifts = (NS <= 27);
    if (cache_shifts && tid < NS * 3) {
        s_shifts[tid] = SHIFTS[tid];
    }

    const int i = static_cast<int>(blockIdx.x) * 4 + wid;
    const bool active_atom = (i < N);
    int ti = 0;
    bool any_bad = false;
    if (active_atom) {
        int ti_raw = ATYPE[i];
        bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
        ti = ti_ok ? ti_raw : 0;
        if (!ti_ok) {
            any_bad = true;
            if (lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
        }
        int film_len = 8 * T_ACT;
        for (int k = lane; k < film_len; k += 32) {
            int idx = (ti * T_ACT) * 8 + k;
            s_sc[wid][k] = SCALE8[idx];
            s_sh[wid][k] = SHIFT8[idx];
        }
    }
    __syncthreads();  // ONLY CTA barrier in K1_OPT!
    if (!active_atom) return;

    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t row = i64 * static_cast<int64_t>(CAP);
    const int64_t max_edges = static_cast<int64_t>(N) * static_cast<int64_t>(CAP);
    const double xi = X[3 * i64 + 0];
    const double yi = X[3 * i64 + 1];
    const double zi = X[3 * i64 + 2];
    int cnt_raw = CNT[i];
    if (cnt_raw < 0 || cnt_raw > CAP) {
        any_bad = true;
        if (lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    }
    const int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);

    const bool odd = (lane & 1) != 0;
    const uint32_t lane_below = (lane == 0) ? 0u : ((1u << lane) - 1u);
    float acc_ang[16] = {};
    float acc_sc[8] = {};
    float acc_d0 = 0.0f, acc_dp = 0.0f;
    int act_off = 0;
    int q_len = 0;

    float*   qdx = s_q_dx[wid];
    float*   qdy = s_q_dy[wid];
    float*   qdz = s_q_dz[wid];
    int32_t* qtj = s_q_tj[wid];
    const float* sc_w = s_sc[wid];
    const float* sh_w = s_sh[wid];

    auto process_queue = [&](int n_valid, auto full_tag) {
        constexpr bool IS_FULL = decltype(full_tag)::value;
        float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (IS_FULL || lane < n_valid) {
            float dx = qdx[lane];
            float dy = qdy[lane];
            float dz = qdz[lane];
            int tj   = qtj[lane];
            float q  = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
            float r  = sqrtf(q);
            float inv = 1.0f / r;
            x = dx * inv; y = dy * inv; z = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc;
            float u4 = u2 * u2;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float e2 = env * env;
            acc_d0 += e2; acc_dp += e2 * e2;

            float s;
            int bin = spline_bin_and_s(r, s);
            const gvec4* sp = SPLINE_TAB + bin * 8;
            int col = tj * 8;
            // Separate B128 loads to avoid B256 destination/base register overlap.
            {
                fvec4 q0 = sp[0];
                asm volatile("" ::: "memory");
                fvec4 q1 = sp[1];
                float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
                float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
                float a0 = env * fmaf(r0, sc_w[col + 0], sh_w[col + 0]);
                float a1 = env * fmaf(r1, sc_w[col + 1], sh_w[col + 1]);
                acc_sc[0] += a0; acc_sc[1] += a1; ae0 = a0 * env; ae1 = a1 * env;
            }
            {
                asm volatile("" ::: "memory");
                fvec4 q2 = sp[2];
                asm volatile("" ::: "memory");
                fvec4 q3 = sp[3];
                float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
                float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
                float a2 = env * fmaf(r2, sc_w[col + 2], sh_w[col + 2]);
                float a3 = env * fmaf(r3, sc_w[col + 3], sh_w[col + 3]);
                acc_sc[2] += a2; acc_sc[3] += a3; ae2 = a2 * env; ae3 = a3 * env;
            }
            {
                asm volatile("" ::: "memory");
                fvec4 q4 = sp[4];
                asm volatile("" ::: "memory");
                fvec4 q5 = sp[5];
                float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
                float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
                acc_sc[4] += env * fmaf(r4, sc_w[col + 4], sh_w[col + 4]);
                acc_sc[5] += env * fmaf(r5, sc_w[col + 5], sh_w[col + 5]);
            }
            {
                asm volatile("" ::: "memory");
                fvec4 q6 = sp[6];
                asm volatile("" ::: "memory");
                fvec4 q7 = sp[7];
                float r6 = fmaf(fmaf(fmaf(q6.w, s, q6.z), s, q6.y), s, q6.x);
                float r7 = fmaf(fmaf(fmaf(q7.w, s, q7.z), s, q7.y), s, q7.x);
                acc_sc[6] += env * fmaf(r6, sc_w[col + 6], sh_w[col + 6]);
                acc_sc[7] += env * fmaf(r7, sc_w[col + 7], sh_w[col + 7]);
            }
        }
        float own0 = odd ? ae1 : ae0; float tx0 = odd ? ae0 : ae1;
        float own1 = odd ? ae3 : ae2; float tx1 = odd ? ae2 : ae3;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float h = harmonic_lane(l, x, y, z);
            acc_ang[2 * l + 0] += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
            acc_ang[2 * l + 1] += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
        }
    };

    #pragma unroll 1
    for (int base = 0; base < cnt; base += 32) {
        int p = base + lane;
        bool keep = false;
        uint32_t ap = 0u;
        uint32_t rev_p = 0u;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            double sx = 0.0, sy = 0.0, sz = 0.0;
            if (idx_ok) {
                sx = cache_shifts ? s_shifts[3 * sid + 0] : SHIFTS[3 * static_cast<int64_t>(sid) + 0];
                sy = cache_shifts ? s_shifts[3 * sid + 1] : SHIFTS[3 * static_cast<int64_t>(sid) + 1];
                sz = cache_shifts ? s_shifts[3 * sid + 2] : SHIFTS[3 * static_cast<int64_t>(sid) + 2];
                double d0 = (X[3 * static_cast<int64_t>(j) + 0] - xi) + sx;
                double d1 = (X[3 * static_cast<int64_t>(j) + 1] - yi) + sy;
                double d2 = (X[3 * static_cast<int64_t>(j) + 2] - zi) + sz;
                double r2_64 = d0 * d0 + d1 * d1 + d2 * d2;
                if (r2_64 > 0.0 && r2_64 <= 36.0) {
                    keep = true;
                    dx = static_cast<float>(d0);
                    dy = static_cast<float>(d1);
                    dz = static_cast<float>(d2);
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok) {
                        any_bad = true;
                        if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    }
                    tj = tj_ok ? tj_raw : 0;
                    ap = (static_cast<uint32_t>(tj) << 24)
                       | (static_cast<uint32_t>(j) << 10)
                       | static_cast<uint32_t>(sid);
                }
            } else {
                any_bad = true;
                if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
            }
            if constexpr (USE_REV_SLOT) {
                if (keep) {
                    int32_t rev_raw = REV_SLOT[row + p];
                    int64_t rev_lo = static_cast<int64_t>(j) * static_cast<int64_t>(CAP);
                    int64_t rev_hi = rev_lo + static_cast<int64_t>(CAP);
                    bool rev_ok = (rev_raw >= 0)
                               && (static_cast<int64_t>(rev_raw) >= rev_lo)
                               && (static_cast<int64_t>(rev_raw) < rev_hi)
                               && (static_cast<int64_t>(rev_raw) < max_edges);
                    if (rev_ok) {
                        int32_t cnt_j = CNT[j];
                        if (cnt_j > CAP) cnt_j = CAP;
                        int32_t p_back = rev_raw - static_cast<int32_t>(rev_lo);
                        int32_t pk_back = NBR[rev_raw];
                        int32_t j_back = static_cast<int32_t>(static_cast<uint32_t>(pk_back) >> 10);
                        int32_t sid_back = pk_back & 1023;
                        int32_t rev_back = REV_SLOT[rev_raw];
                        bool shift_ok = false;
                        if (pk_back >= 0 && static_cast<uint32_t>(sid_back) < static_cast<uint32_t>(NS)) {
                            double sx_b = cache_shifts ? s_shifts[3 * sid_back + 0] : SHIFTS[3 * static_cast<int64_t>(sid_back) + 0];
                            double sy_b = cache_shifts ? s_shifts[3 * sid_back + 1] : SHIFTS[3 * static_cast<int64_t>(sid_back) + 1];
                            double sz_b = cache_shifts ? s_shifts[3 * sid_back + 2] : SHIFTS[3 * static_cast<int64_t>(sid_back) + 2];
                            double dsx = sx + sx_b, dsy = sy + sy_b, dsz = sz + sz_b;
                            shift_ok = ((dsx * dsx + dsy * dsy + dsz * dsz) <= 1.0e-22);
                        }
                        rev_ok = (p_back < cnt_j)
                              && (j_back == i)
                              && shift_ok
                              && (rev_back == static_cast<int32_t>(row + p));
                    }
                    if (!rev_ok) {
                        if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                        any_bad = true;
                        rev_raw = 0;
                    }
                    rev_p = (static_cast<uint32_t>(p) << 22) | (static_cast<uint32_t>(rev_raw) & 0x3fffffu);
                } else {
                    // Strictly zero inactive edge slot -> zero stale F_EDGE across cutoff crossings/rebuilds!
                    F_EDGE[row + p] = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
        }
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        int n_keep = __popc(mask);
        if (n_keep == 0) continue;
        int rank = __popc(mask & lane_below);
        if (keep) {
            int64_t dst = row + static_cast<int64_t>(act_off + rank);
            ACT_NBR[dst] = static_cast<int32_t>(ap);
            if constexpr (USE_REV_SLOT) {
                ACT_REV_P[dst] = static_cast<int32_t>(rev_p);
            }
        }
        act_off += n_keep;

        if (q_len + n_keep < 32) {
            if (keep) {
                int s = q_len + rank;
                qdx[s] = dx; qdy[s] = dy; qdz[s] = dz; qtj[s] = tj;
            }
            q_len += n_keep;
            __syncwarp(0xffffffffu);
        } else {
            int need = 32 - q_len;
            if (keep && rank < need) {
                int s = q_len + rank;
                qdx[s] = dx; qdy[s] = dy; qdz[s] = dz; qtj[s] = tj;
            }
            __syncwarp(0xffffffffu);
            process_queue(32, R3BoolTag<true>{});
            __syncwarp(0xffffffffu);
            if (keep && rank >= need) {
                int s = rank - need;
                qdx[s] = dx; qdy[s] = dy; qdz[s] = dz; qtj[s] = tj;
            }
            q_len = n_keep - need;
            __syncwarp(0xffffffffu);
        }
    }
    if (q_len > 0) {
        process_queue(q_len, R3BoolTag<false>{});
    }
    if (lane == 0) ACT_CNT[i] = act_off;
    if (any_bad) {
        union { uint32_t u; float f; } qn;
        qn.u = 0x7fc00000u;
        acc_d0 = qn.f;
    }
    if constexpr (!USE_REV_SLOT) {
        (void)REV_SLOT; (void)ACT_REV_P; (void)F_EDGE; (void)max_edges;
    }

    gfloat* red_out = RED + 48 * i64;
    float a8[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) a8[l] = fold_pair_xor<2>(acc_ang[2 * l + 0], acc_ang[2 * l + 1], lane);
    float a4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) a4[k] = fold_pair_xor<4>(a8[2 * k + 0], a8[2 * k + 1], lane);
    float a2[2];
    a2[0] = fold_pair_xor<8>(a4[0], a4[1], lane);
    a2[1] = fold_pair_xor<8>(a4[2], a4[3], lane);
    red_out[lane] = fold_pair_xor<16>(a2[0], a2[1], lane);

    float s4[4];
    s4[0] = fold_pair_xor<1>(acc_sc[0], acc_sc[1], lane);
    s4[1] = fold_pair_xor<1>(acc_sc[2], acc_sc[3], lane);
    s4[2] = fold_pair_xor<1>(acc_sc[4], acc_sc[5], lane);
    s4[3] = fold_pair_xor<1>(acc_sc[6], acc_sc[7], lane);
    float s2[2];
    s2[0] = fold_pair_xor<2>(s4[0], s4[1], lane);
    s2[1] = fold_pair_xor<2>(s4[2], s4[3], lane);
    float s1 = fold_pair_xor<4>(s2[0], s2[1], lane);
    float d1 = fold_pair_xor<1>(acc_d0, acc_dp, lane);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 4);
    float sd = fold_pair_xor<8>(s1, d1, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 10) red_out[32 + lane] = sd;
    else if (lane < 16) red_out[32 + lane] = 0.0f;
}

// ---------------------------------------------------------------------------
// 7. P1 Atomic-Free K3_LOCAL (`use_jet = 23..26`, 128T, 4 atoms/CTA, 3.5/7.7 KiB LMS, 0 G_RED[j]!)
//    Computes single-sided directed force D_ij = dE_i / d(d_ij), writes F_EDGE[row + p] (ST128),
//    accumulates F_LOCAL[i] = +sum D_ij (FP64), and exact W = -1.0 * sum(d_ij (x) D_ij) (FP64).
//    When FUSE_RO_BWD=true, computes s_gi[wid][48] directly in LMS from FIT_DESC64 + FIT_RO!
// ---------------------------------------------------------------------------
template <bool EN> struct K3RoLms { float dummy[1]; };
template <> struct K3RoLms<true> {
    float s_a1[16];
    float s_a2[16];
    float s_wp2[8];
    float s_gd[4][64];
    float s_ro[4][112];
    float s_act[4][88];
};

template <bool DO_VIRIAL, bool FUSE_RO_BWD = false>
__device__ __forceinline__ void k3_local_x4_core(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int N, int T_ACT, int CAP, int NS
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int i    = static_cast<int>(blockIdx.x) * 4 + wid;
    const bool active_atom = (i < N);

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32* __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32* __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gint32* __restrict__ ACT_REV_P  = desc_ptr<const gint32*>(DESC, DESC_ACT_REV_P);
    gvec4*        __restrict__ F_EDGE     = desc_ptr<gvec4*>(DESC, DESC_F_EDGE);
    gdouble*      __restrict__ F_LOCAL    = desc_ptr<gdouble*>(DESC, DESC_F_LOCAL);
    gdouble*      __restrict__ VIR_SOA    = DO_VIRIAL ? desc_ptr<gdouble*>(DESC, DESC_VIR_SOA) : nullptr;

    __shared__ __align__(16) double s_shifts[81];   //   648 B
    __shared__ __align__(16) float  s_sc_ij[4][64]; // 1,024 B
    __shared__ __align__(16) float  s_sh_ij[4][64]; // 1,024 B
    __shared__ __align__(16) float  s_gi[4][48];    //   768 B -> total 3,464 B static LMS (+4,384 B if FUSE_RO_BWD)
    __shared__ __align__(16) K3RoLms<FUSE_RO_BWD> ro_lms;

    const bool cache_shifts = (NS <= 27);
    if (cache_shifts && tid < NS * 3) {
        s_shifts[tid] = SHIFTS[tid];
    }
    if constexpr (FUSE_RO_BWD) {
        const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
        const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
        const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
        if (tid < 16)      ro_lms.s_a1[tid] = A1[tid];
        else if (tid < 32) ro_lms.s_a2[tid - 16] = A2[tid - 16];
        else if (tid < 40) ro_lms.s_wp2[tid - 32] = WP2[tid - 32];
    }

    int64_t i64 = 0;
    double xi = 0.0, yi = 0.0, zi = 0.0;
    int act_cnt = 0;
    if (active_atom) {
        i64 = static_cast<int64_t>(i);
        int ti = ATYPE[i];
        if (static_cast<uint32_t>(ti) >= static_cast<uint32_t>(T_ACT)) ti = 0;
        xi = X_IN[3 * i64 + 0];
        yi = X_IN[3 * i64 + 1];
        zi = X_IN[3 * i64 + 2];
        if constexpr (!FUSE_RO_BWD) {
            const gfloat* __restrict__ G_RED = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
            for (int k = lane; k < 48; k += 32) {
                s_gi[wid][k] = G_RED[48 * i64 + k];
            }
        }
        int film_len = 8 * T_ACT;
        for (int k = lane; k < film_len; k += 32) {
            int ij_idx = (ti * T_ACT) * 8 + k;
            s_sc_ij[wid][k] = SCALE8[ij_idx];
            s_sh_ij[wid][k] = SHIFT8[ij_idx];
        }
        int act_raw = ACT_CNT[i];
        act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
    }
    __syncthreads();  // ONLY CTA barrier in K3_LOCAL!
    if (!active_atom) return;

    if constexpr (FUSE_RO_BWD) {
        const gvec4* __restrict__ FIT_DESC64 = desc_ptr<const gvec4*>(DESC, DESC_FIT_DESC64);
        const gvec4* __restrict__ FIT_RO     = desc_ptr<const gvec4*>(DESC, DESC_FIT_RO);
        float* gd_w = ro_lms.s_gd[wid];
        float* ro_w = ro_lms.s_ro[wid];
        if (lane < 16) reinterpret_cast<fvec4*>(gd_w)[lane] = FIT_DESC64[i64 * 16 + lane];
        if (lane < 28) reinterpret_cast<fvec4*>(ro_w)[lane] = FIT_RO[i64 * 28 + lane];
        __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(
            gd_w, ro_lms.s_a1, ro_lms.s_a2, ro_lms.s_wp2,
            ro_w + 0, ro_w + 88, ro_w + 32, ro_w + 96, ro_w + 64,
            ro_lms.s_act[wid], s_gi[wid], lane, true
        );
        __syncwarp(0xffffffffu);
    } else {
        (void)ro_lms;
    }

    const int64_t row = i64 * static_cast<int64_t>(CAP);
    const volatile fvec4* s_gi_v4 = reinterpret_cast<const volatile fvec4*>(s_gi[wid]);
    const float gi40 = s_gi[wid][40];
    const float gi41 = s_gi[wid][41];

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw0 = 0.0, vw1 = 0.0, vw2 = 0.0;
    double vw3 = 0.0, vw4 = 0.0, vw5 = 0.0;
    double vw6 = 0.0, vw7 = 0.0, vw8 = 0.0;

    #pragma unroll 1
    for (int e = lane; e < act_cnt; e += 32) {
        uint32_t ap    = static_cast<uint32_t>(ACT_NBR[row + e]);
        uint32_t rev_p = static_cast<uint32_t>(ACT_REV_P[row + e]);
        int p   = static_cast<int>(rev_p >> 22);
        int j   = static_cast<int>((ap >> 10) & 16383u);
        int sid = static_cast<int>(ap & 1023u);
        int tj  = static_cast<int>(ap >> 24);
        if (j >= N || sid >= NS || p >= CAP) continue;
        if (tj >= T_ACT) tj = 0;

        const int64_t j64 = static_cast<int64_t>(j);
        double xj = X_IN[3 * j64 + 0];
        double yj = X_IN[3 * j64 + 1];
        double zj = X_IN[3 * j64 + 2];
        double sx = cache_shifts ? s_shifts[3 * sid + 0] : SHIFTS[3 * static_cast<int64_t>(sid) + 0];
        double sy = cache_shifts ? s_shifts[3 * sid + 1] : SHIFTS[3 * static_cast<int64_t>(sid) + 1];
        double sz = cache_shifts ? s_shifts[3 * sid + 2] : SHIFTS[3 * static_cast<int64_t>(sid) + 2];
        double d0 = (xj - xi) + sx;
        double d1 = (yj - yi) + sy;
        double d2 = (zj - zi) + sz;
        float dx = static_cast<float>(d0);
        float dy = static_cast<float>(d1);
        float dz = static_cast<float>(d2);
        float q   = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
        float r = sqrtf(q);
        float inv = 1.0f / r;
        float x   = dx * inv;
        float y   = dy * inv;
        float z   = dz * inv;

        float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx  = 1.0f - uc;
        float u2  = uc * uc;
        float u3  = u2 * uc;
        float u4  = u2 * u2;
        float xx2 = xx * xx;
        float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
        float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float s;
        int bin = spline_bin_and_s(r, s);
        float s15 = 1.5f * s;
        float s2  = 2.0f * s;
        const gvec4* sp = SPLINE_TAB + bin * 8;
        int col = tj << 3;

        // Spline-First Phase 1 (single-sided i ONLY -> half FLOPs, 0 Bj/dBj, 0 G_RED[j]!)
        float Bi[4], dBi[4];
        float gc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c == 2) asm volatile("" ::: "memory");
            fvec4 qc = sp[c];
            float p_val = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp    = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si    = s_sc_ij[wid][col + c];
            float Ri    = fmaf(p_val, si, s_sh_ij[wid][col + c]);
            float Ai    = env * Ri;
            float dAi   = fmaf(de, Ri, env * si * dp);
            gc = fmaf(s_gi[wid][32 + c], dAi, gc);
            Bi[c]  = env * Ai;
            dBi[c] = fmaf(de, Ai, env * dAi);
        }

        // Spline-First Phase 2: c = 4..7 + density gi40/gi41
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k == 0 || k == 2) asm volatile("" ::: "memory");
            int c = 4 + k;
            fvec4 qc = sp[c];
            float p_val = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp    = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si    = s_sc_ij[wid][col + c];
            float Ri    = fmaf(p_val, si, s_sh_ij[wid][col + c]);
            gc = fmaf(s_gi[wid][32 + c], fmaf(de, Ri, env * si * dp), gc);
        }
        float env2 = env * env;
        gc = fmaf(2.0f * env * gi40 + 4.0f * (env2 * env) * gi41, de, gc);

        // Phase 3: Harmonics l = 0..7 (100% LMS s_gi, 0 global loads!)
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        const float sq3 = 1.7320508075688772f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float h = harmonic_lane(l, x, y, z);
            fvec4 vi = fvec4{s_gi_v4[l].x, s_gi_v4[l].y, s_gi_v4[l].z, s_gi_v4[l].w};
            float cb = vi.x * Bi[0] + vi.y * Bi[1] + vi.z * Bi[2] + vi.w * Bi[3];
            float dl = vi.x * dBi[0] + vi.y * dBi[1] + vi.z * dBi[2] + vi.w * dBi[3];
            gc = fmaf(h, dl, gc);
            if (l == 0) gx = cb;
            if (l == 1) gy = cb;
            if (l == 2) gz = cb;
            if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
            if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
            if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
            if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
            if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
        }

        float dot = gx * x + gy * y + gz * z;
        float fx_f = gc * x + (gx - dot * x) * inv;
        float fy_f = gc * y + (gy - dot * y) * inv;
        float fz_f = gc * z + (gz - dot * z) * inv;
        F_EDGE[row + static_cast<int64_t>(p)] = fvec4{fx_f, fy_f, fz_f, 0.0f};

        double f0 = static_cast<double>(fx_f);
        double f1 = static_cast<double>(fy_f);
        double f2 = static_cast<double>(fz_f);
        ax += f0; ay += f1; az += f2;
        if constexpr (DO_VIRIAL) {
            vw0 += d0 * f0; vw1 += d0 * f1; vw2 += d0 * f2;
            vw3 += d1 * f0; vw4 += d1 * f1; vw5 += d1 * f2;
            vw6 += d2 * f0; vw7 += d2 * f1; vw8 += d2 * f2;
        }
    }

    ax = wsum64_3arg(ax);
    ay = wsum64_3arg(ay);
    az = wsum64_3arg(az);
    if (lane == 0) {
        F_LOCAL[3 * i64 + 0] = ax;
        F_LOCAL[3 * i64 + 1] = ay;
        F_LOCAL[3 * i64 + 2] = az;
    }
    if constexpr (DO_VIRIAL) {
        vw0 = wsum64_3arg(vw0); vw1 = wsum64_3arg(vw1); vw2 = wsum64_3arg(vw2);
        vw3 = wsum64_3arg(vw3); vw4 = wsum64_3arg(vw4); vw5 = wsum64_3arg(vw5);
        vw6 = wsum64_3arg(vw6); vw7 = wsum64_3arg(vw7); vw8 = wsum64_3arg(vw8);
        if (lane == 0) {
            int64_t n64 = static_cast<int64_t>(N);
            VIR_SOA[0 * n64 + i64] = -vw0; VIR_SOA[1 * n64 + i64] = -vw1; VIR_SOA[2 * n64 + i64] = -vw2;
            VIR_SOA[3 * n64 + i64] = -vw3; VIR_SOA[4 * n64 + i64] = -vw4; VIR_SOA[5 * n64 + i64] = -vw5;
            VIR_SOA[6 * n64 + i64] = -vw6; VIR_SOA[7 * n64 + i64] = -vw7; VIR_SOA[8 * n64 + i64] = -vw8;
        }
    } else {
        (void)VIR_SOA;
        (void)vw0; (void)vw1; (void)vw2; (void)vw3; (void)vw4; (void)vw5; (void)vw6; (void)vw7; (void)vw8;
    }
}

// ---------------------------------------------------------------------------
// 8. P1 Atomic-Free K4_TRANSPOSE (`use_jet = 23`, 128T, 4 atoms/CTA, 0 B LMS, 0 barriers!)
//    Gathers reverse directed edge forces D_ji from LLC-hot F_EDGE[rev] (LSU.LD.B128),
//    computes F_i = F_LOCAL[i] - sum D_ji in exact FP64, and writes FORCE_OUT or executes BAOAB!
// ---------------------------------------------------------------------------
template <bool DO_BAOAB, bool IS_FINAL>
__device__ __forceinline__ void k4_trans_core(
    const double* __restrict__ X_IN,
    const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N, int CAP,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int i    = static_cast<int>(blockIdx.x) * 4 + wid;
    if (i >= N) return;

    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t row = i64 * static_cast<int64_t>(CAP);
    const int64_t max_edges = static_cast<int64_t>(N) * static_cast<int64_t>(CAP);

    const gint32*  __restrict__ ACT_CNT   = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gint32*  __restrict__ ACT_REV_P = desc_ptr<const gint32*>(DESC, DESC_ACT_REV_P);
    const gvec4*   __restrict__ F_EDGE    = desc_ptr<const gvec4*>(DESC, DESC_F_EDGE);
    const gdouble* __restrict__ F_LOCAL   = desc_ptr<const gdouble*>(DESC, DESC_F_LOCAL);

    int act_raw = ACT_CNT[i];
    int act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);

    double rx0 = 0.0, ry0 = 0.0, rz0 = 0.0;
    double rx1 = 0.0, ry1 = 0.0, rz1 = 0.0;
    int e = lane;
    #pragma unroll 1
    for (; e + 32 < act_cnt; e += 64) {
        int64_t r0 = static_cast<int64_t>(static_cast<uint32_t>(ACT_REV_P[row + e]) & 0x3fffffu);
        int64_t r1 = static_cast<int64_t>(static_cast<uint32_t>(ACT_REV_P[row + e + 32]) & 0x3fffffu);
        fvec4 f0 = (r0 < max_edges) ? F_EDGE[r0] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 f1 = (r1 < max_edges) ? F_EDGE[r1] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        rx0 += static_cast<double>(f0.x);
        ry0 += static_cast<double>(f0.y);
        rz0 += static_cast<double>(f0.z);
        rx1 += static_cast<double>(f1.x);
        ry1 += static_cast<double>(f1.y);
        rz1 += static_cast<double>(f1.z);
    }
    if (e < act_cnt) {
        int64_t r0 = static_cast<int64_t>(static_cast<uint32_t>(ACT_REV_P[row + e]) & 0x3fffffu);
        if (r0 < max_edges) {
            fvec4 f0 = F_EDGE[r0];
            rx0 += static_cast<double>(f0.x);
            ry0 += static_cast<double>(f0.y);
            rz0 += static_cast<double>(f0.z);
        }
    }
    double rx = wsum64_3arg(rx0 + rx1);
    double ry = wsum64_3arg(ry0 + ry1);
    double rz = wsum64_3arg(rz0 + rz1);

    if (lane == 0) {
        double fx = F_LOCAL[3 * i64 + 0] - rx;
        double fy = F_LOCAL[3 * i64 + 1] - ry;
        double fz = F_LOCAL[3 * i64 + 2] - rz;
        if constexpr (DO_BAOAB) {
            double xi = X_IN[3 * i64 + 0];
            double yi = X_IN[3 * i64 + 1];
            double zi = X_IN[3 * i64 + 2];
            int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;
            int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;
            int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;
            k3_write_forces_or_baoab<true, IS_FINAL>(
                i, i64, xi, yi, zi, fx, fy, fz,
                FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
                KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
                SUB_STEP, ADVANCE_STEPS, accum_ke, check_disp, write_forces
            );
        } else {
            FORCE_OUT[3 * i64 + 0] = fx;
            FORCE_OUT[3 * i64 + 1] = fy;
            FORCE_OUT[3 * i64 + 2] = fz;
        }
    }
}

// ===========================================================================
// Wave 9 (:v5-rc2, ABI 2614) Track B2: Non-Atomic Spline-First K3_OPT Core
//   - Zero atomics, zero K4 unpack, CTA-cached `s_shifts[81]`, hoisted `G_RED[j]` scalar prefetch
//   - Spline-first ordering (`c=0..3`, `c=4..7`, `jd` BEFORE `l=0..7`) frees ~16 VGPRs before harmonics
//   - 7 minimal anti-B512 fences (down from 13) -> `treg <= 128`, 0 B spill, 0 B512, 0 BST4
//   - Exact FP64 `-0.5` virial when `DO_VIRIAL=true`, full `efv_v{0,1}` + `baoab_f{0,1}` coverage
// ===========================================================================
template <int ATOMS_PER_CTA, int WARPS_PER_ATOM, bool DO_VIRIAL, bool DO_BAOAB, bool IS_FINAL>
__device__ __forceinline__ void k3_opt_core(
    const double* __restrict__ X_IN,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ VEL,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    static_assert(ATOMS_PER_CTA * WARPS_PER_ATOM == 4, "Expected 128T CTA (4 warps)");
    constexpr int ALANES = WARPS_PER_ATOM * 32;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int aslot = (WARPS_PER_ATOM == 1) ? wid : (tid >> 6);
    const int alane = (WARPS_PER_ATOM == 1) ? lane : (tid & 63);
    const int base_atom = static_cast<int>(blockIdx.x) * ATOMS_PER_CTA;
    const int i = base_atom + aslot;
    const bool active_atom = (i < N);
    const int64_t i64 = active_atom ? static_cast<int64_t>(i) : 0;
    const int64_t row = active_atom ? (i64 * CAP) : 0;

    const gfloat*  __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat*  __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*   __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32*  __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32*  __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gfloat*  __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    gdouble*       __restrict__ VIR_SOA    = DO_VIRIAL ? desc_ptr<gdouble*>(DESC, DESC_VIR_SOA) : nullptr;

    __shared__ __align__(16) double s_shifts[81];
    __shared__ __align__(16) float  s_sc_ij[ATOMS_PER_CTA][64];
    __shared__ __align__(16) float  s_sh_ij[ATOMS_PER_CTA][64];
    __shared__ __align__(16) float  s_sc_ji[ATOMS_PER_CTA][64];
    __shared__ __align__(16) float  s_sh_ji[ATOMS_PER_CTA][64];
    __shared__ __align__(16) float  s_gi[ATOMS_PER_CTA][48];
    __shared__ __align__(16) double s_f64[4][4];
    __shared__ __align__(16) double s_xyz[ATOMS_PER_CTA][3];
    __shared__ __align__(16) double s_vw[4][10];

    const bool cache_shifts = (NS <= 27);
    if (cache_shifts && tid < NS * 3) {
        s_shifts[tid] = SHIFTS[tid];
    }

    double xi = 0.0, yi = 0.0, zi = 0.0;
    int act_cnt = 0;
    if (active_atom) {
        int ti = ATYPE[i];
        if (static_cast<uint32_t>(ti) >= static_cast<uint32_t>(T_ACT)) ti = 0;
        xi = X_IN[3 * i64 + 0];
        yi = X_IN[3 * i64 + 1];
        zi = X_IN[3 * i64 + 2];
        if (alane == 0) {
            s_xyz[aslot][0] = xi;
            s_xyz[aslot][1] = yi;
            s_xyz[aslot][2] = zi;
        }
        for (int k = alane; k < 48; k += ALANES) {
            s_gi[aslot][k] = G_RED[48 * i64 + k];
        }
        int film_len = 8 * T_ACT;
        for (int k = alane; k < film_len; k += ALANES) {
            int tj = k >> 3;
            int c  = k & 7;
            int ij_idx = (ti * T_ACT + tj) * 8 + c;
            int ji_idx = (tj * T_ACT + ti) * 8 + c;
            s_sc_ij[aslot][k] = SCALE8[ij_idx];
            s_sh_ij[aslot][k] = SHIFT8[ij_idx];
            s_sc_ji[aslot][k] = SCALE8[ji_idx];
            s_sh_ji[aslot][k] = SHIFT8[ji_idx];
        }
        int act_raw = ACT_CNT[i];
        act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
    }
    __syncthreads();

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw0 = 0.0, vw1 = 0.0, vw2 = 0.0;
    double vw3 = 0.0, vw4 = 0.0, vw5 = 0.0;
    double vw6 = 0.0, vw7 = 0.0, vw8 = 0.0;

    if (active_atom) {
        const volatile fvec4* s_gi_v4 = reinterpret_cast<const volatile fvec4*>(s_gi[aslot]);
        const float gi40 = s_gi[aslot][40];
        const float gi41 = s_gi[aslot][41];
        #pragma unroll 1
        for (int e = alane; e < act_cnt; e += ALANES) {
            uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
            int j   = static_cast<int>((ap >> 10) & 16383u);
            int sid = static_cast<int>(ap & 1023u);
            int tj  = static_cast<int>(ap >> 24);
            if (j >= N || sid >= NS) continue;
            if (tj >= T_ACT) tj = 0;

            const int64_t j64 = static_cast<int64_t>(j);
            // Hoist neighbor coordinates and scalar G_RED[j] slices ahead of sqrtf/spline math!
            double xj = X_IN[3 * j64 + 0];
            double yj = X_IN[3 * j64 + 1];
            double zj = X_IN[3 * j64 + 2];
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            fvec4 js0 = gj[8];
            fvec4 js1 = gj[9];
            fvec2 jd  = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);

            double sx = cache_shifts ? s_shifts[3 * sid + 0] : SHIFTS[3 * sid + 0];
            double sy = cache_shifts ? s_shifts[3 * sid + 1] : SHIFTS[3 * sid + 1];
            double sz = cache_shifts ? s_shifts[3 * sid + 2] : SHIFTS[3 * sid + 2];
            double d0 = (xj - xi) + sx;
            double d1 = (yj - yi) + sy;
            double d2 = (zj - zi) + sz;
            float dx = static_cast<float>(d0);
            float dy = static_cast<float>(d1);
            float dz = static_cast<float>(d2);
            float r   = sqrtf((dx * dx + dy * dy + dz * dz) + 1.0e-14f);
            float inv = 1.0f / r;
            float x   = dx * inv;
            float y   = dy * inv;
            float z   = dz * inv;

            float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx  = 1.0f - uc;
            float u2  = uc * uc;
            float u3  = u2 * uc;
            float u4  = u2 * u2;
            float xx2 = xx * xx;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = spline_bin_and_s(r, s);
            float s15 = 1.5f * s;
            float s2  = 2.0f * s;
            const gvec4* sp = SPLINE_TAB + bin * 8;
            int col = tj << 3;

            // Spline-First Phase 1: c = 0..3 -> Bi/Bj/dBi/dBj + scalar gc[0..3]
            float Bi[4], Bj[4], dBi[4], dBj[4];
            float gc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c == 2) asm volatile("" ::: "memory");
                fvec4 qc = sp[c];
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float si = s_sc_ij[aslot][col + c];
                float sj = s_sc_ji[aslot][col + c];
                float Ri = fmaf(p, si, s_sh_ij[aslot][col + c]);
                float Rj = fmaf(p, sj, s_sh_ji[aslot][col + c]);
                float Ai = env * Ri;
                float Aj = env * Rj;
                float dAi = fmaf(de, Ri, env * si * dp);
                float dAj = fmaf(de, Rj, env * sj * dp);
                gc = fmaf(s_gi[aslot][32 + c], dAi, gc);
                gc = fmaf(js0[c], dAj, gc);
                Bi[c]  = env * Ai;
                Bj[c]  = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi);
                dBj[c] = fmaf(de, Aj, env * dAj);
            }

            // Spline-First Phase 2: c = 4..7 + density jd BEFORE harmonics (frees ~16 VGPRs!)
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k == 0 || k == 2) asm volatile("" ::: "memory");
                int c = 4 + k;
                fvec4 qc = sp[c];
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float si = s_sc_ij[aslot][col + c];
                float sj = s_sc_ji[aslot][col + c];
                float Ri = fmaf(p, si, s_sh_ij[aslot][col + c]);
                float Rj = fmaf(p, sj, s_sh_ji[aslot][col + c]);
                gc = fmaf(s_gi[aslot][32 + c], fmaf(de, Ri, env * si * dp), gc);
                gc = fmaf(js1[k], fmaf(de, Rj, env * sj * dp), gc);
            }
            float env2 = env * env;
            gc = fmaf(2.0f * env * (gi40 + jd.x) + 4.0f * (env2 * env) * (gi41 + jd.y), de, gc);

            // Phase 3: Harmonics l = 0..7 (pairwise gj[l] prefetch, 0 B512, low VGPR footprint!)
            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (l == 0 || l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
                float h = harmonic_lane(l, x, y, z);
                float sign = (l < 3) ? -1.0f : 1.0f;
                fvec4 vi = s_gi_v4[l];
                fvec4 vj = gj[l];
                float cb = (vi.x * Bi[0] + vi.y * Bi[1] + vi.z * Bi[2] + vi.w * Bi[3])
                         + sign * (vj.x * Bj[0] + vj.y * Bj[1] + vj.z * Bj[2] + vj.w * Bj[3]);
                float dl = (vi.x * dBi[0] + vi.y * dBi[1] + vi.z * dBi[2] + vi.w * dBi[3])
                         + sign * (vj.x * dBj[0] + vj.y * dBj[1] + vj.z * dBj[2] + vj.w * dBj[3]);
                gc = fmaf(h, dl, gc);
                if (l == 0) gx = cb;
                if (l == 1) gy = cb;
                if (l == 2) gz = cb;
                if (l == 3) { gx = fmaf(cb, sq3 * y, gx); gy = fmaf(cb, sq3 * x, gy); }
                if (l == 4) { gy = fmaf(cb, sq3 * z, gy); gz = fmaf(cb, sq3 * y, gz); }
                if (l == 5) { gx = fmaf(cb, -x, gx);      gy = fmaf(cb, -y, gy);      gz = fmaf(cb, 2.0f * z, gz); }
                if (l == 6) { gx = fmaf(cb, sq3 * z, gx); gz = fmaf(cb, sq3 * x, gz); }
                if (l == 7) { gx = fmaf(cb, sq3 * x, gx); gy = fmaf(cb, -sq3 * y, gy); }
            }

            float dot = gx * x + gy * y + gz * z;
            double f0 = static_cast<double>(gc * x + (gx - dot * x) * inv);
            double f1 = static_cast<double>(gc * y + (gy - dot * y) * inv);
            double f2 = static_cast<double>(gc * z + (gz - dot * z) * inv);
            ax += f0;
            ay += f1;
            az += f2;
            if constexpr (DO_VIRIAL) {
                vw0 += d0 * f0; vw1 += d0 * f1; vw2 += d0 * f2;
                vw3 += d1 * f0; vw4 += d1 * f1; vw5 += d1 * f2;
                vw6 += d2 * f0; vw7 += d2 * f1; vw8 += d2 * f2;
            }
        }
    }

    // Convergent warp-level FP64 reduction across all 4 warps
    ax = wsum64_3arg(ax);
    ay = wsum64_3arg(ay);
    az = wsum64_3arg(az);
    if (lane == 0) {
        s_f64[wid][0] = ax;
        s_f64[wid][1] = ay;
        s_f64[wid][2] = az;
    }
    if constexpr (DO_VIRIAL) {
        vw0 = wsum64_3arg(vw0); vw1 = wsum64_3arg(vw1); vw2 = wsum64_3arg(vw2);
        vw3 = wsum64_3arg(vw3); vw4 = wsum64_3arg(vw4); vw5 = wsum64_3arg(vw5);
        vw6 = wsum64_3arg(vw6); vw7 = wsum64_3arg(vw7); vw8 = wsum64_3arg(vw8);
        if (lane == 0) {
            s_vw[wid][0] = vw0; s_vw[wid][1] = vw1; s_vw[wid][2] = vw2;
            s_vw[wid][3] = vw3; s_vw[wid][4] = vw4; s_vw[wid][5] = vw5;
            s_vw[wid][6] = vw6; s_vw[wid][7] = vw7; s_vw[wid][8] = vw8;
        }
    } else {
        (void)VIR_SOA; (void)s_vw;
        (void)vw0; (void)vw1; (void)vw2; (void)vw3; (void)vw4; (void)vw5; (void)vw6; (void)vw7; (void)vw8;
    }
    __syncthreads();

    if constexpr (DO_VIRIAL) {
        if (tid < ATOMS_PER_CTA * 9) {
            int a = tid / 9;
            int c = tid - a * 9;
            int atom_id = base_atom + a;
            if (atom_id < N) {
                double q = (WARPS_PER_ATOM == 1) ? s_vw[a][c] : (s_vw[2 * a][c] + s_vw[2 * a + 1][c]);
                VIR_SOA[static_cast<int64_t>(c) * N + static_cast<int64_t>(atom_id)] = -0.5 * q;
            }
        }
    }
    if (tid < ATOMS_PER_CTA) {
        int atom_id = base_atom + tid;
        if (atom_id < N) {
            int64_t a64 = static_cast<int64_t>(atom_id);
            double fx = (WARPS_PER_ATOM == 1) ? s_f64[tid][0] : (s_f64[2 * tid][0] + s_f64[2 * tid + 1][0]);
            double fy = (WARPS_PER_ATOM == 1) ? s_f64[tid][1] : (s_f64[2 * tid][1] + s_f64[2 * tid + 1][1]);
            double fz = (WARPS_PER_ATOM == 1) ? s_f64[tid][2] : (s_f64[2 * tid][2] + s_f64[2 * tid + 1][2]);
            int accum_ke     = (BAOAB_FLAGS & 1) ? 1 : 0;
            int check_disp   = (BAOAB_FLAGS & 2) ? 1 : 0;
            int write_forces = (BAOAB_FLAGS & 4) ? 1 : 0;
            k3_write_forces_or_baoab<DO_BAOAB, IS_FINAL>(
                atom_id, a64, s_xyz[tid][0], s_xyz[tid][1], s_xyz[tid][2],
                fx, fy, fz,
                FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
                KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
                SUB_STEP, ADVANCE_STEPS, accum_ke, check_disp, write_forces
            );
        }
    }
}

// ===========================================================================
// Round-4 (:v5-rc4, ABI 2616) High-Throughput Strict-FP32/FP64 Inference Cores
//   1. Fast K1_X4_REV (built on lean 106-treg K1_x4, 0 compaction queue, s_shifts LMS, sqrtf)
//      with optional fused RO_FWD epilogue (`FUSE_RO_FWD`) & EFV 4-axiom verifier (`FULL_REV_VERIFY`)
//   2. P0b: FIT_WSOA_B4_U{1,2}_DSLMS (128T, 18.1 KiB static LMS, 0 barriers, 0 DS0/DS1 HBM!)
//   3. P1b: WSOA_B1_ILP2 (64T, 1 atom/warp, 2-acc ILP) & FIT_WSOA_B2 (64T, 4.5 KiB LMS, 0 barriers)
//   4. P2:  FIT_SMEMW_M32_K24 (256T, 30.8 KiB LMS, 16 bars) & FIT_SMEMW_M16_K32 (128T, 30.8 KiB, 12 bars)
// ===========================================================================
template <bool EN> struct K1RoLms { float dummy[1]; };
template <> struct K1RoLms<true> {
    float s_a1[16];
    float s_a2[16];
    float s_wp2[8];
    float s_red[4][48];
    float s_df[4][64];
    float s_ro[4][112];
};

template <bool FUSE_RO_FWD, bool FULL_REV_VERIFY>
__device__ __forceinline__ void k1_x4_rev_core(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR,
    const int32_t* __restrict__ CNT,
    const int32_t* __restrict__ REV_SLOT,
    const double* __restrict__ SHIFTS,
    const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG,
    float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int i    = static_cast<int>(blockIdx.x) * 4 + wid;
    const bool active_atom = (i < N);

    __shared__ __align__(16) double s_shifts[81];  //   648 B (NS <= 27)
    __shared__ __align__(16) float  s_sc[4][64];   // 1,024 B
    __shared__ __align__(16) float  s_sh[4][64];   // 1,024 B
    __shared__ __align__(16) K1RoLms<FUSE_RO_FWD> ro_lms;

    const bool cache_shifts = (NS <= 27);
    if (cache_shifts && tid < NS * 3) {
        s_shifts[tid] = SHIFTS[tid];
    }
    if constexpr (FUSE_RO_FWD) {
        const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
        const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
        const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
        if (tid < 16)      ro_lms.s_a1[tid] = A1[tid];
        else if (tid < 32) ro_lms.s_a2[tid - 16] = A2[tid - 16];
        else if (tid < 40) ro_lms.s_wp2[tid - 32] = WP2[tid - 32];
    }
    __syncthreads();  // ONLY CTA barrier in K1_X4_REV!
    if (!active_atom) return;

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    gint32*       __restrict__ ACT_NBR    = desc_ptr<gint32*>(DESC, DESC_ACT_NBR);
    gint32*       __restrict__ ACT_CNT    = desc_ptr<gint32*>(DESC, DESC_ACT_CNT);
    gint32*       __restrict__ ACT_REV_P  = desc_ptr<gint32*>(DESC, DESC_ACT_REV_P);
    gvec4*        __restrict__ F_EDGE     = desc_ptr<gvec4*>(DESC, DESC_F_EDGE);

    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t row = i64 * static_cast<int64_t>(CAP);
    const int64_t max_edges = static_cast<int64_t>(N) * static_cast<int64_t>(CAP);

    int ti_raw = ATYPE[i];
    bool ti_ok = (static_cast<uint32_t>(ti_raw) < static_cast<uint32_t>(T_ACT));
    int ti = ti_ok ? ti_raw : 0;
    bool any_bad = !ti_ok;
    if (!ti_ok && lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);

    int film_len = 8 * T_ACT;
    for (int k = lane; k < film_len; k += 32) {
        int idx = (ti * T_ACT) * 8 + k;
        s_sc[wid][k] = SCALE8[idx];
        s_sh[wid][k] = SHIFT8[idx];
    }
    __syncwarp(0xffffffffu);

    double xi = X[3 * i64 + 0];
    double yi = X[3 * i64 + 1];
    double zi = X[3 * i64 + 2];
    int cnt_raw = CNT[i];
    if (cnt_raw < 0 || cnt_raw > CAP || cnt_raw > 1024) {
        any_bad = true;
        if (lane == 0 && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
    }
    int cnt = (cnt_raw < 0) ? 0 : ((cnt_raw > CAP) ? CAP : cnt_raw);
    if (cnt > 1024) cnt = 1024;

    bool odd = (lane & 1) != 0;
    float acc_ang[16] = {};
    float acc_sc[8] = {};
    float acc_d0 = 0.0f, acc_dp = 0.0f;
    int act_off = 0;
    uint32_t lane_below = (lane == 0) ? 0u : ((1u << lane) - 1u);

    #pragma unroll 1
    for (int base = 0; base < cnt; base += 32) {
        int p = base + lane;
        bool keep = false;
        uint32_t ap = 0u;
        uint32_t rev_p = 0u;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        if (p < cnt) {
            int32_t packed = NBR[row + p];
            int j = static_cast<int>(static_cast<uint32_t>(packed) >> 10);
            int sid = packed & 1023;
            bool idx_ok = (packed >= 0)
                       && (static_cast<uint32_t>(j) < static_cast<uint32_t>(N))
                       && (static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS));
            double sx = 0.0, sy = 0.0, sz = 0.0;
            if (idx_ok) {
                sx = cache_shifts ? s_shifts[3 * sid + 0] : SHIFTS[3 * static_cast<int64_t>(sid) + 0];
                sy = cache_shifts ? s_shifts[3 * sid + 1] : SHIFTS[3 * static_cast<int64_t>(sid) + 1];
                sz = cache_shifts ? s_shifts[3 * sid + 2] : SHIFTS[3 * static_cast<int64_t>(sid) + 2];
                double d0 = (X[3 * static_cast<int64_t>(j) + 0] - xi) + sx;
                double d1 = (X[3 * static_cast<int64_t>(j) + 1] - yi) + sy;
                double d2 = (X[3 * static_cast<int64_t>(j) + 2] - zi) + sz;
                double r2_64 = d0 * d0 + d1 * d1 + d2 * d2;
                if (r2_64 > 0.0 && r2_64 <= 36.0) {
                    keep = true;
                    dx = static_cast<float>(d0);
                    dy = static_cast<float>(d1);
                    dz = static_cast<float>(d2);
                    int tj_raw = ATYPE[j];
                    bool tj_ok = (static_cast<uint32_t>(tj_raw) < static_cast<uint32_t>(T_ACT));
                    if (!tj_ok) {
                        any_bad = true;
                        if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    }
                    tj = tj_ok ? tj_raw : 0;
                    ap = (static_cast<uint32_t>(tj) << 24)
                       | (static_cast<uint32_t>(j) << 10)
                       | static_cast<uint32_t>(sid);
                }
            } else {
                any_bad = true;
                if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
            }
            if (keep) {
                int32_t rev_raw = REV_SLOT[row + p];
                int64_t rev_lo = static_cast<int64_t>(j) * static_cast<int64_t>(CAP);
                int64_t rev_hi = rev_lo + static_cast<int64_t>(CAP);
                bool rev_ok = (rev_raw >= 0)
                           && (static_cast<int64_t>(rev_raw) >= rev_lo)
                           && (static_cast<int64_t>(rev_raw) < rev_hi)
                           && (static_cast<int64_t>(rev_raw) < max_edges)
                           && (max_edges <= (1LL << 22));
                if constexpr (FULL_REV_VERIFY) {
                    if (rev_ok) {
                        int32_t cnt_j = CNT[j];
                        if (cnt_j > CAP) cnt_j = CAP;
                        int32_t p_back = rev_raw - static_cast<int32_t>(rev_lo);
                        int32_t pk_back = NBR[rev_raw];
                        int32_t j_back = static_cast<int32_t>(static_cast<uint32_t>(pk_back) >> 10);
                        int32_t sid_back = pk_back & 1023;
                        int32_t rev_back = REV_SLOT[rev_raw];
                        bool shift_ok = false;
                        if (pk_back >= 0 && static_cast<uint32_t>(sid_back) < static_cast<uint32_t>(NS)) {
                            double sx_b = cache_shifts ? s_shifts[3 * sid_back + 0] : SHIFTS[3 * static_cast<int64_t>(sid_back) + 0];
                            double sy_b = cache_shifts ? s_shifts[3 * sid_back + 1] : SHIFTS[3 * static_cast<int64_t>(sid_back) + 1];
                            double sz_b = cache_shifts ? s_shifts[3 * sid_back + 2] : SHIFTS[3 * static_cast<int64_t>(sid_back) + 2];
                            double dsx = sx + sx_b, dsy = sy + sy_b, dsz = sz + sz_b;
                            shift_ok = ((dsx * dsx + dsy * dsy + dsz * dsz) <= 1.0e-22);
                        }
                        rev_ok = (p_back < cnt_j)
                              && (j_back == i)
                              && shift_ok
                              && (rev_back == static_cast<int32_t>(row + p));
                    }
                }
                if (!rev_ok) {
                    if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 3);
                    any_bad = true;
                    rev_raw = 0;
                }
                rev_p = (static_cast<uint32_t>(p) << 22) | (static_cast<uint32_t>(rev_raw) & 0x3fffffu);
            } else {
                F_EDGE[row + p] = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            int64_t dst = row + static_cast<int64_t>(act_off + __popc(mask & lane_below));
            ACT_NBR[dst]   = static_cast<int32_t>(ap);
            ACT_REV_P[dst] = static_cast<int32_t>(rev_p);
        }
        act_off += __popc(mask);
        if (mask == 0u) continue;

        float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (keep) {
            float q = (dx * dx + dy * dy + dz * dz) + 1.0e-14f;
            float r = sqrtf(q);
            float inv = 1.0f / r;
            x = dx * inv; y = dy * inv; z = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc;
            float u4 = u2 * u2;
            float env = u4 * (1.0f + xx * (4.0f + xx * (10.0f + xx * (20.0f + xx * 35.0f))));
            float e2 = env * env;
            acc_d0 += e2; acc_dp += e2 * e2;

            float s;
            int bin = spline_bin_and_s(r, s);
            const gvec4* sp = SPLINE_TAB + bin * 8;
            int col = tj * 8;
            {
                fvec4 q0 = sp[0]; fvec4 q1 = sp[1];
                float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
                float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
                float a0 = env * fmaf(r0, s_sc[wid][col + 0], s_sh[wid][col + 0]);
                float a1 = env * fmaf(r1, s_sc[wid][col + 1], s_sh[wid][col + 1]);
                acc_sc[0] += a0; acc_sc[1] += a1; ae0 = a0 * env; ae1 = a1 * env;
            }
            {
                fvec4 q2 = sp[2]; fvec4 q3 = sp[3];
                float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
                float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
                float a2 = env * fmaf(r2, s_sc[wid][col + 2], s_sh[wid][col + 2]);
                float a3 = env * fmaf(r3, s_sc[wid][col + 3], s_sh[wid][col + 3]);
                acc_sc[2] += a2; acc_sc[3] += a3; ae2 = a2 * env; ae3 = a3 * env;
            }
            {
                fvec4 q4 = sp[4]; fvec4 q5 = sp[5];
                float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
                float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
                acc_sc[4] += env * fmaf(r4, s_sc[wid][col + 4], s_sh[wid][col + 4]);
                acc_sc[5] += env * fmaf(r5, s_sc[wid][col + 5], s_sh[wid][col + 5]);
            }
            {
                fvec4 q6 = sp[6]; fvec4 q7 = sp[7];
                float r6 = fmaf(fmaf(fmaf(q6.w, s, q6.z), s, q6.y), s, q6.x);
                float r7 = fmaf(fmaf(fmaf(q7.w, s, q7.z), s, q7.y), s, q7.x);
                acc_sc[6] += env * fmaf(r6, s_sc[wid][col + 6], s_sh[wid][col + 6]);
                acc_sc[7] += env * fmaf(r7, s_sc[wid][col + 7], s_sh[wid][col + 7]);
            }
        }
        float own0 = odd ? ae1 : ae0; float tx0 = odd ? ae0 : ae1;
        float own1 = odd ? ae3 : ae2; float tx1 = odd ? ae2 : ae3;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float h = harmonic_lane(l, x, y, z);
            acc_ang[2 * l + 0] += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
            acc_ang[2 * l + 1] += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
        }
    }
    if (lane == 0) ACT_CNT[i] = act_off;
    if (any_bad) {
        union { uint32_t u; float f; } qn;
        qn.u = 0x7fc00000u;
        acc_d0 = qn.f;
    }

    float a8[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) a8[l] = fold_pair_xor<2>(acc_ang[2 * l + 0], acc_ang[2 * l + 1], lane);
    float a4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) a4[k] = fold_pair_xor<4>(a8[2 * k + 0], a8[2 * k + 1], lane);
    float a2[2];
    a2[0] = fold_pair_xor<8>(a4[0], a4[1], lane);
    a2[1] = fold_pair_xor<8>(a4[2], a4[3], lane);
    float ang_val = fold_pair_xor<16>(a2[0], a2[1], lane);

    float s4[4];
    s4[0] = fold_pair_xor<1>(acc_sc[0], acc_sc[1], lane);
    s4[1] = fold_pair_xor<1>(acc_sc[2], acc_sc[3], lane);
    s4[2] = fold_pair_xor<1>(acc_sc[4], acc_sc[5], lane);
    s4[3] = fold_pair_xor<1>(acc_sc[6], acc_sc[7], lane);
    float s2[2];
    s2[0] = fold_pair_xor<2>(s4[0], s4[1], lane);
    s2[1] = fold_pair_xor<2>(s4[2], s4[3], lane);
    float s1 = fold_pair_xor<4>(s2[0], s2[1], lane);
    float d1 = fold_pair_xor<1>(acc_d0, acc_dp, lane);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 4);
    float sd = fold_pair_xor<8>(s1, d1, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);

    if constexpr (FUSE_RO_FWD) {
        float* sr = ro_lms.s_red[wid];
        sr[lane] = ang_val;
        if (lane < 10) sr[32 + lane] = sd;
        else if (lane < 16) sr[32 + lane] = 0.0f;
        __syncwarp(0xffffffffu);

        float* df_w = ro_lms.s_df[wid];
        float* ro_w = ro_lms.s_ro[wid];
        k2_readout_fwd_wave32<true>(
            static_cast<const float*>(sr), ro_lms.s_a1, ro_lms.s_a2, ro_lms.s_wp2,
            MEAN_DIV0, MEAN_DIVP, lane,
            df_w, ro_w + 0, ro_w + 88, ro_w + 32, ro_w + 96, ro_w + 64
        );
        if (lane >= 30) df_w[32 + lane] = 0.0f;
        if (lane < 4)   ro_w[108 + lane] = 0.0f;
        __syncwarp(0xffffffffu);

        gvec4* __restrict__ FIT_DESC64 = desc_ptr<gvec4*>(DESC, DESC_FIT_DESC64);
        gvec4* __restrict__ FIT_RO     = desc_ptr<gvec4*>(DESC, DESC_FIT_RO);
        if (lane < 16) FIT_DESC64[i64 * 16 + lane] = reinterpret_cast<const fvec4*>(df_w)[lane];
        if (lane < 28) FIT_RO[i64 * 28 + lane]     = reinterpret_cast<const fvec4*>(ro_w)[lane];
    } else {
        (void)MEAN_DIV0; (void)MEAN_DIVP; (void)ro_lms;
        gfloat* red_out = desc_ptr<gfloat*>(DESC, DESC_RED) + 48 * i64;
        red_out[lane] = ang_val;
        if (lane < 10) red_out[32 + lane] = sd;
        else if (lane < 16) red_out[32 + lane] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// P0b: FIT_WSOA_B4_U{1,2}_DSLMS (WARPS_PER_CTA=4 -> 128T/16 atoms/18.1 KiB; WARPS_PER_CTA=2 -> 64T/8 atoms/9.0 KiB)
// ---------------------------------------------------------------------------
template <int UNROLL, bool COMPUTE_ENERGY, int WARPS_PER_CTA = 4>
__device__ __forceinline__ void k2_fit_wsoa_b4_dslms_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int base_w = static_cast<int>(blockIdx.x) * (WARPS_PER_CTA * 4) + wid * 4;

    __shared__ __align__(16) fvec4   s_act[WARPS_PER_CTA][96];  // 6,144 B (w4) / 3,072 B (w2)
    __shared__ __align__(16) fvec4   s_d0[WARPS_PER_CTA][96];   // 6,144 B (w4) / 3,072 B (w2)
    __shared__ __align__(16) fvec4   s_d1[WARPS_PER_CTA][96];   // 6,144 B (w4) / 3,072 B (w2)
    __shared__ __align__(16) int32_t s_ti[WARPS_PER_CTA][4];    //    64 B (w4) /    32 B (w2) -> 0 CTA barriers!

    if (lane < 4) {
        int ag = base_w + lane;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[wid][lane] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    const bool v0 = (base_w + 0 < N), v1 = (base_w + 1 < N), v2 = (base_w + 2 < N), v3 = (base_w + 3 < N);
    const int64_t r0 = v0 ? static_cast<int64_t>(base_w + 0) : 0;
    const int64_t r1 = v1 ? static_cast<int64_t>(base_w + 1) : 0;
    const int64_t r2 = v2 ? static_cast<int64_t>(base_w + 2) : 0;
    const int64_t r3 = v3 ? static_cast<int64_t>(base_w + 3) : 0;

    s_act[wid][0  + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + lane]      : 0.0f,
                                  v1 ? FIT_DESC64[r1 * 64 + lane]      : 0.0f,
                                  v2 ? FIT_DESC64[r2 * 64 + lane]      : 0.0f,
                                  v3 ? FIT_DESC64[r3 * 64 + lane]      : 0.0f};
    s_act[wid][32 + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + 32 + lane] : 0.0f,
                                  v1 ? FIT_DESC64[r1 * 64 + 32 + lane] : 0.0f,
                                  v2 ? FIT_DESC64[r2 * 64 + 32 + lane] : 0.0f,
                                  v3 ? FIT_DESC64[r3 * 64 + 32 + lane] : 0.0f};
    __syncwarp(0xffffffffu);

    // F0 -> s_act, s_d0 in LMS
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* bp0 = B0_TYPE + static_cast<int64_t>(s_ti[wid][0]) * 96;
    const gfloat* bp1 = B0_TYPE + static_cast<int64_t>(s_ti[wid][1]) * 96;
    const gfloat* bp2 = B0_TYPE + static_cast<int64_t>(s_ti[wid][2]) * 96;
    const gfloat* bp3 = B0_TYPE + static_cast<int64_t>(s_ti[wid][3]) * 96;
    float a0 = bp0[lane], b0 = bp0[32 + lane], c0 = bp0[64 + lane];
    float a1 = bp1[lane], b1 = bp1[32 + lane], c1 = bp1[64 + lane];
    float a2 = bp2[lane], b2 = bp2[32 + lane], c2 = bp2[64 + lane];
    float a3 = bp3[lane], b3 = bp3[32 + lane], c3 = bp3[64 + lane];
    wsoa_b4_gemm<62, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane,
                                    a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 ds_a, ds_b, ds_c;
        s_act[wid][0  + lane] = silu_v4(fvec4{a0, a1, a2, a3}, ds_a); s_d0[wid][0  + lane] = ds_a;
        s_act[wid][32 + lane] = silu_v4(fvec4{b0, b1, b2, b3}, ds_b); s_d0[wid][32 + lane] = ds_b;
        s_act[wid][64 + lane] = silu_v4(fvec4{c0, c1, c2, c3}, ds_c); s_d0[wid][64 + lane] = ds_c;
    }
    __syncwarp(0xffffffffu);

    // F1 + residual -> s_act, s_d1 in LMS
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fb_a = FB1[lane], fb_b = FB1[32 + lane], fb_c = FB1[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        wsoa_b4_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane,
                                        a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        fvec4 h0_a = s_act[wid][0  + lane], ds_a;
        fvec4 h0_b = s_act[wid][32 + lane], ds_b;
        fvec4 h0_c = s_act[wid][64 + lane], ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{s_a.x + h0_a.x, s_a.y + h0_a.y, s_a.z + h0_a.z, s_a.w + h0_a.w};
        s_act[wid][32 + lane] = fvec4{s_b.x + h0_b.x, s_b.y + h0_b.y, s_b.z + h0_b.z, s_b.w + h0_b.w};
        s_act[wid][64 + lane] = fvec4{s_c.x + h0_c.x, s_c.y + h0_c.y, s_c.z + h0_c.z, s_c.w + h0_c.w};
        s_d1[wid][0  + lane] = ds_a;
        s_d1[wid][32 + lane] = ds_b;
        s_d1[wid][64 + lane] = ds_c;
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fb_a = FB2[lane], fb_b = FB2[32 + lane], fb_c = FB2[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        wsoa_b4_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane,
                                        a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        fvec4 h1_a = COMPUTE_ENERGY ? s_act[wid][0  + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_b = COMPUTE_ENERGY ? s_act[wid][32 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_c = COMPUTE_ENERGY ? s_act[wid][64 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 ds_a, ds_b, ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{w3_a * ds_a.x, w3_a * ds_a.y, w3_a * ds_a.z, w3_a * ds_a.w};
        s_act[wid][32 + lane] = fvec4{w3_b * ds_b.x, w3_b * ds_b.y, w3_b * ds_b.z, w3_b * ds_b.w};
        s_act[wid][64 + lane] = fvec4{w3_c * ds_c.x, w3_c * ds_c.y, w3_c * ds_c.z, w3_c * ds_c.w};
        if constexpr (COMPUTE_ENERGY) {
            const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
            gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
            double e0 = energy_96(s_a.x + h1_a.x, s_b.x + h1_b.x, s_c.x + h1_c.x, w3_a, w3_b, w3_c);
            if (lane == 0 && v0) ATOM_E[r0] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][0]];
            __syncwarp(0xffffffffu);
            double e1 = energy_96(s_a.y + h1_a.y, s_b.y + h1_b.y, s_c.y + h1_c.y, w3_a, w3_b, w3_c);
            if (lane == 0 && v1) ATOM_E[r1] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][1]];
            __syncwarp(0xffffffffu);
            double e2 = energy_96(s_a.z + h1_a.z, s_b.z + h1_b.z, s_c.z + h1_c.z, w3_a, w3_b, w3_c);
            if (lane == 0 && v2) ATOM_E[r2] = e2 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][2]];
            __syncwarp(0xffffffffu);
            double e3 = energy_96(s_a.w + h1_a.w, s_b.w + h1_b.w, s_c.w + h1_c.w, w3_a, w3_b, w3_c);
            if (lane == 0 && v3) ATOM_E[r3] = e3 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][3]];
            __syncwarp(0xffffffffu);
        }
        a0 = w3_a; b0 = w3_b; c0 = w3_c;
        a1 = w3_a; b1 = w3_b; c1 = w3_c;
        a2 = w3_a; b2 = w3_b; c2 = w3_c;
        a3 = w3_a; b3 = w3_b; c3 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2 -> gh1 in acc, gz1 in s_act (uses LMS s_d1!)
    wsoa_b4_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane,
                                    a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 d1_a = s_d1[wid][0  + lane];
        fvec4 d1_b = s_d1[wid][32 + lane];
        fvec4 d1_c = s_d1[wid][64 + lane];
        s_act[wid][0  + lane] = fvec4{a0 * d1_a.x, a1 * d1_a.y, a2 * d1_a.z, a3 * d1_a.w};
        s_act[wid][32 + lane] = fvec4{b0 * d1_b.x, b1 * d1_b.y, b2 * d1_b.z, b3 * d1_b.w};
        s_act[wid][64 + lane] = fvec4{c0 * d1_c.x, c1 * d1_c.y, c2 * d1_c.z, c3 * d1_c.w};
    }
    __syncwarp(0xffffffffu);

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_act (uses LMS s_d0!)
    wsoa_b4_gemm<96, 3, 96, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane,
                                    a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 d0_a = s_d0[wid][0  + lane];
        fvec4 d0_b = s_d0[wid][32 + lane];
        fvec4 d0_c = s_d0[wid][64 + lane];
        s_act[wid][0  + lane] = fvec4{a0 * d0_a.x, a1 * d0_a.y, a2 * d0_a.z, a3 * d0_a.w};
        s_act[wid][32 + lane] = fvec4{b0 * d0_b.x, b1 * d0_b.y, b2 * d0_b.z, b3 * d0_b.w};
        s_act[wid][64 + lane] = fvec4{c0 * d0_c.x, c1 * d0_c.y, c2 * d0_c.z, c3 * d0_c.w};
    }
    __syncwarp(0xffffffffu);

    // B0 -> coalesced write back to FIT_DESC64
    a0 = 0.0f; b0 = 0.0f; c0 = 0.0f;
    a1 = 0.0f; b1 = 0.0f; c1 = 0.0f;
    a2 = 0.0f; b2 = 0.0f; c2 = 0.0f;
    a3 = 0.0f; b3 = 0.0f; c3 = 0.0f;
    wsoa_b4_gemm<96, 2, 64, UNROLL>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane,
                                    a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    if (v0) { FIT_DESC64[r0 * 64 + lane] = a0; FIT_DESC64[r0 * 64 + 32 + lane] = b0; }
    if (v1) { FIT_DESC64[r1 * 64 + lane] = a1; FIT_DESC64[r1 * 64 + 32 + lane] = b1; }
    if (v2) { FIT_DESC64[r2 * 64 + lane] = a2; FIT_DESC64[r2 * 64 + 32 + lane] = b2; }
    if (v3) { FIT_DESC64[r3 * 64 + lane] = a3; FIT_DESC64[r3 * 64 + 32 + lane] = b3; }
}

// ---------------------------------------------------------------------------
// Round-5 (ABI 2617): FIT_WSOA_B8_DSLMS (64T, 2 warps x 8 atoms = 16 atoms/CTA, 18.1 KiB LMS, 0 barriers!)
//   - Reuses silicon-proven `wsoa_b8_gemm` (2x weight reuse vs WSOA_B4 -> half L1/L2 weight bandwidth!)
//   - Identical 18,496 B static LMS to FIT_B4_U1_DL, zero DS0/DS1 HBM traffic!
// ---------------------------------------------------------------------------
template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_fit_wsoa_b8_dslms_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int base_w = static_cast<int>(blockIdx.x) * 16 + wid * 8;

    __shared__ __align__(16) fvec4   s_act0[2][96]; // 3,072 B
    __shared__ __align__(16) fvec4   s_act1[2][96]; // 3,072 B
    __shared__ __align__(16) fvec4   s_d0_0[2][96]; // 3,072 B
    __shared__ __align__(16) fvec4   s_d0_1[2][96]; // 3,072 B
    __shared__ __align__(16) fvec4   s_d1_0[2][96]; // 3,072 B
    __shared__ __align__(16) fvec4   s_d1_1[2][96]; // 3,072 B
    __shared__ __align__(16) int32_t s_ti[2][8];    //    64 B -> 18,496 B (18.1 KiB), 0 CTA barriers!

    if (lane < 8) {
        int ag = base_w + lane;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[wid][lane] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    const bool v0 = (base_w + 0 < N), v1 = (base_w + 1 < N), v2 = (base_w + 2 < N), v3 = (base_w + 3 < N);
    const bool v4 = (base_w + 4 < N), v5 = (base_w + 5 < N), v6 = (base_w + 6 < N), v7 = (base_w + 7 < N);
    const int64_t r0 = v0 ? static_cast<int64_t>(base_w + 0) : 0;
    const int64_t r1 = v1 ? static_cast<int64_t>(base_w + 1) : 0;
    const int64_t r2 = v2 ? static_cast<int64_t>(base_w + 2) : 0;
    const int64_t r3 = v3 ? static_cast<int64_t>(base_w + 3) : 0;
    const int64_t r4 = v4 ? static_cast<int64_t>(base_w + 4) : 0;
    const int64_t r5 = v5 ? static_cast<int64_t>(base_w + 5) : 0;
    const int64_t r6 = v6 ? static_cast<int64_t>(base_w + 6) : 0;
    const int64_t r7 = v7 ? static_cast<int64_t>(base_w + 7) : 0;

    s_act0[wid][0  + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + lane]      : 0.0f,
                                   v1 ? FIT_DESC64[r1 * 64 + lane]      : 0.0f,
                                   v2 ? FIT_DESC64[r2 * 64 + lane]      : 0.0f,
                                   v3 ? FIT_DESC64[r3 * 64 + lane]      : 0.0f};
    s_act0[wid][32 + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + 32 + lane] : 0.0f,
                                   v1 ? FIT_DESC64[r1 * 64 + 32 + lane] : 0.0f,
                                   v2 ? FIT_DESC64[r2 * 64 + 32 + lane] : 0.0f,
                                   v3 ? FIT_DESC64[r3 * 64 + 32 + lane] : 0.0f};
    s_act1[wid][0  + lane] = fvec4{v4 ? FIT_DESC64[r4 * 64 + lane]      : 0.0f,
                                   v5 ? FIT_DESC64[r5 * 64 + lane]      : 0.0f,
                                   v6 ? FIT_DESC64[r6 * 64 + lane]      : 0.0f,
                                   v7 ? FIT_DESC64[r7 * 64 + lane]      : 0.0f};
    s_act1[wid][32 + lane] = fvec4{v4 ? FIT_DESC64[r4 * 64 + 32 + lane] : 0.0f,
                                   v5 ? FIT_DESC64[r5 * 64 + 32 + lane] : 0.0f,
                                   v6 ? FIT_DESC64[r6 * 64 + 32 + lane] : 0.0f,
                                   v7 ? FIT_DESC64[r7 * 64 + 32 + lane] : 0.0f};
    __syncwarp(0xffffffffu);

    // F0 -> s_act{0,1}, s_d0_{0,1} in LMS
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* bp0 = B0_TYPE + static_cast<int64_t>(s_ti[wid][0]) * 96;
    const gfloat* bp1 = B0_TYPE + static_cast<int64_t>(s_ti[wid][1]) * 96;
    const gfloat* bp2 = B0_TYPE + static_cast<int64_t>(s_ti[wid][2]) * 96;
    const gfloat* bp3 = B0_TYPE + static_cast<int64_t>(s_ti[wid][3]) * 96;
    const gfloat* bp4 = B0_TYPE + static_cast<int64_t>(s_ti[wid][4]) * 96;
    const gfloat* bp5 = B0_TYPE + static_cast<int64_t>(s_ti[wid][5]) * 96;
    const gfloat* bp6 = B0_TYPE + static_cast<int64_t>(s_ti[wid][6]) * 96;
    const gfloat* bp7 = B0_TYPE + static_cast<int64_t>(s_ti[wid][7]) * 96;
    float a0 = bp0[lane], b0 = bp0[32 + lane], c0 = bp0[64 + lane];
    float a1 = bp1[lane], b1 = bp1[32 + lane], c1 = bp1[64 + lane];
    float a2 = bp2[lane], b2 = bp2[32 + lane], c2 = bp2[64 + lane];
    float a3 = bp3[lane], b3 = bp3[32 + lane], c3 = bp3[64 + lane];
    float a4 = bp4[lane], b4 = bp4[32 + lane], c4 = bp4[64 + lane];
    float a5 = bp5[lane], b5 = bp5[32 + lane], c5 = bp5[64 + lane];
    float a6 = bp6[lane], b6 = bp6[32 + lane], c6 = bp6[64 + lane];
    float a7 = bp7[lane], b7 = bp7[32 + lane], c7 = bp7[64 + lane];
    wsoa_b8_gemm<62, 3, 96>(
        s_act0[wid], s_act1[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane,
        a0, a1, a2, a3, a4, a5, a6, a7,
        b0, b1, b2, b3, b4, b5, b6, b7,
        c0, c1, c2, c3, c4, c5, c6, c7
    );
    {
        fvec4 ds_a, ds_b, ds_c;
        s_act0[wid][0  + lane] = silu_v4(fvec4{a0, a1, a2, a3}, ds_a); s_d0_0[wid][0  + lane] = ds_a;
        s_act0[wid][32 + lane] = silu_v4(fvec4{b0, b1, b2, b3}, ds_b); s_d0_0[wid][32 + lane] = ds_b;
        s_act0[wid][64 + lane] = silu_v4(fvec4{c0, c1, c2, c3}, ds_c); s_d0_0[wid][64 + lane] = ds_c;
        s_act1[wid][0  + lane] = silu_v4(fvec4{a4, a5, a6, a7}, ds_a); s_d0_1[wid][0  + lane] = ds_a;
        s_act1[wid][32 + lane] = silu_v4(fvec4{b4, b5, b6, b7}, ds_b); s_d0_1[wid][32 + lane] = ds_b;
        s_act1[wid][64 + lane] = silu_v4(fvec4{c4, c5, c6, c7}, ds_c); s_d0_1[wid][64 + lane] = ds_c;
    }
    __syncwarp(0xffffffffu);

    // F1 + residual -> s_act{0,1}, s_d1_{0,1} in LMS
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fb_a = FB1[lane], fb_b = FB1[32 + lane], fb_c = FB1[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c; a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c; a3 = fb_a; b3 = fb_b; c3 = fb_c;
        a4 = fb_a; b4 = fb_b; c4 = fb_c; a5 = fb_a; b5 = fb_b; c5 = fb_c;
        a6 = fb_a; b6 = fb_b; c6 = fb_c; a7 = fb_a; b7 = fb_b; c7 = fb_c;
        wsoa_b8_gemm<96, 3, 96>(
            s_act0[wid], s_act1[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane,
            a0, a1, a2, a3, a4, a5, a6, a7,
            b0, b1, b2, b3, b4, b5, b6, b7,
            c0, c1, c2, c3, c4, c5, c6, c7
        );
        fvec4 ds_a, ds_b, ds_c;
        {
            fvec4 h0_a = s_act0[wid][0  + lane], s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
            fvec4 h0_b = s_act0[wid][32 + lane], s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
            fvec4 h0_c = s_act0[wid][64 + lane], s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
            s_act0[wid][0  + lane] = fvec4{s_a.x + h0_a.x, s_a.y + h0_a.y, s_a.z + h0_a.z, s_a.w + h0_a.w};
            s_act0[wid][32 + lane] = fvec4{s_b.x + h0_b.x, s_b.y + h0_b.y, s_b.z + h0_b.z, s_b.w + h0_b.w};
            s_act0[wid][64 + lane] = fvec4{s_c.x + h0_c.x, s_c.y + h0_c.y, s_c.z + h0_c.z, s_c.w + h0_c.w};
            s_d1_0[wid][0  + lane] = ds_a; s_d1_0[wid][32 + lane] = ds_b; s_d1_0[wid][64 + lane] = ds_c;
        }
        {
            fvec4 h0_a = s_act1[wid][0  + lane], s_a = silu_v4(fvec4{a4, a5, a6, a7}, ds_a);
            fvec4 h0_b = s_act1[wid][32 + lane], s_b = silu_v4(fvec4{b4, b5, b6, b7}, ds_b);
            fvec4 h0_c = s_act1[wid][64 + lane], s_c = silu_v4(fvec4{c4, c5, c6, c7}, ds_c);
            s_act1[wid][0  + lane] = fvec4{s_a.x + h0_a.x, s_a.y + h0_a.y, s_a.z + h0_a.z, s_a.w + h0_a.w};
            s_act1[wid][32 + lane] = fvec4{s_b.x + h0_b.x, s_b.y + h0_b.y, s_b.z + h0_b.z, s_b.w + h0_b.w};
            s_act1[wid][64 + lane] = fvec4{s_c.x + h0_c.x, s_c.y + h0_c.y, s_c.z + h0_c.z, s_c.w + h0_c.w};
            s_d1_1[wid][0  + lane] = ds_a; s_d1_1[wid][32 + lane] = ds_b; s_d1_1[wid][64 + lane] = ds_c;
        }
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fb_a = FB2[lane], fb_b = FB2[32 + lane], fb_c = FB2[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c; a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c; a3 = fb_a; b3 = fb_b; c3 = fb_c;
        a4 = fb_a; b4 = fb_b; c4 = fb_c; a5 = fb_a; b5 = fb_b; c5 = fb_c;
        a6 = fb_a; b6 = fb_b; c6 = fb_c; a7 = fb_a; b7 = fb_b; c7 = fb_c;
        wsoa_b8_gemm<96, 3, 96>(
            s_act0[wid], s_act1[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane,
            a0, a1, a2, a3, a4, a5, a6, a7,
            b0, b1, b2, b3, b4, b5, b6, b7,
            c0, c1, c2, c3, c4, c5, c6, c7
        );
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        fvec4 ds_a, ds_b, ds_c;
        {
            fvec4 h1_a = COMPUTE_ENERGY ? s_act0[wid][0  + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 h1_b = COMPUTE_ENERGY ? s_act0[wid][32 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 h1_c = COMPUTE_ENERGY ? s_act0[wid][64 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
            fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
            fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
            s_act0[wid][0  + lane] = fvec4{w3_a * ds_a.x, w3_a * ds_a.y, w3_a * ds_a.z, w3_a * ds_a.w};
            s_act0[wid][32 + lane] = fvec4{w3_b * ds_b.x, w3_b * ds_b.y, w3_b * ds_b.z, w3_b * ds_b.w};
            s_act0[wid][64 + lane] = fvec4{w3_c * ds_c.x, w3_c * ds_c.y, w3_c * ds_c.z, w3_c * ds_c.w};
            if constexpr (COMPUTE_ENERGY) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                double e0 = energy_96(s_a.x + h1_a.x, s_b.x + h1_b.x, s_c.x + h1_c.x, w3_a, w3_b, w3_c);
                if (lane == 0 && v0) ATOM_E[r0] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][0]];
                __syncwarp(0xffffffffu);
                double e1 = energy_96(s_a.y + h1_a.y, s_b.y + h1_b.y, s_c.y + h1_c.y, w3_a, w3_b, w3_c);
                if (lane == 0 && v1) ATOM_E[r1] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][1]];
                __syncwarp(0xffffffffu);
                double e2 = energy_96(s_a.z + h1_a.z, s_b.z + h1_b.z, s_c.z + h1_c.z, w3_a, w3_b, w3_c);
                if (lane == 0 && v2) ATOM_E[r2] = e2 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][2]];
                __syncwarp(0xffffffffu);
                double e3 = energy_96(s_a.w + h1_a.w, s_b.w + h1_b.w, s_c.w + h1_c.w, w3_a, w3_b, w3_c);
                if (lane == 0 && v3) ATOM_E[r3] = e3 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][3]];
                __syncwarp(0xffffffffu);
            }
        }
        {
            fvec4 h1_a = COMPUTE_ENERGY ? s_act1[wid][0  + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 h1_b = COMPUTE_ENERGY ? s_act1[wid][32 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 h1_c = COMPUTE_ENERGY ? s_act1[wid][64 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
            fvec4 s_a = silu_v4(fvec4{a4, a5, a6, a7}, ds_a);
            fvec4 s_b = silu_v4(fvec4{b4, b5, b6, b7}, ds_b);
            fvec4 s_c = silu_v4(fvec4{c4, c5, c6, c7}, ds_c);
            s_act1[wid][0  + lane] = fvec4{w3_a * ds_a.x, w3_a * ds_a.y, w3_a * ds_a.z, w3_a * ds_a.w};
            s_act1[wid][32 + lane] = fvec4{w3_b * ds_b.x, w3_b * ds_b.y, w3_b * ds_b.z, w3_b * ds_b.w};
            s_act1[wid][64 + lane] = fvec4{w3_c * ds_c.x, w3_c * ds_c.y, w3_c * ds_c.z, w3_c * ds_c.w};
            if constexpr (COMPUTE_ENERGY) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                double e4 = energy_96(s_a.x + h1_a.x, s_b.x + h1_b.x, s_c.x + h1_c.x, w3_a, w3_b, w3_c);
                if (lane == 0 && v4) ATOM_E[r4] = e4 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][4]];
                __syncwarp(0xffffffffu);
                double e5 = energy_96(s_a.y + h1_a.y, s_b.y + h1_b.y, s_c.y + h1_c.y, w3_a, w3_b, w3_c);
                if (lane == 0 && v5) ATOM_E[r5] = e5 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][5]];
                __syncwarp(0xffffffffu);
                double e6 = energy_96(s_a.z + h1_a.z, s_b.z + h1_b.z, s_c.z + h1_c.z, w3_a, w3_b, w3_c);
                if (lane == 0 && v6) ATOM_E[r6] = e6 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][6]];
                __syncwarp(0xffffffffu);
                double e7 = energy_96(s_a.w + h1_a.w, s_b.w + h1_b.w, s_c.w + h1_c.w, w3_a, w3_b, w3_c);
                if (lane == 0 && v7) ATOM_E[r7] = e7 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][7]];
                __syncwarp(0xffffffffu);
            }
        }
        a0 = w3_a; b0 = w3_b; c0 = w3_c; a1 = w3_a; b1 = w3_b; c1 = w3_c;
        a2 = w3_a; b2 = w3_b; c2 = w3_c; a3 = w3_a; b3 = w3_b; c3 = w3_c;
        a4 = w3_a; b4 = w3_b; c4 = w3_c; a5 = w3_a; b5 = w3_b; c5 = w3_c;
        a6 = w3_a; b6 = w3_b; c6 = w3_c; a7 = w3_a; b7 = w3_b; c7 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2 -> gh1 in acc, gz1 in s_act{0,1}
    wsoa_b8_gemm<96, 3, 96>(
        s_act0[wid], s_act1[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane,
        a0, a1, a2, a3, a4, a5, a6, a7,
        b0, b1, b2, b3, b4, b5, b6, b7,
        c0, c1, c2, c3, c4, c5, c6, c7
    );
    {
        fvec4 d_a = s_d1_0[wid][0  + lane], d_b = s_d1_0[wid][32 + lane], d_c = s_d1_0[wid][64 + lane];
        s_act0[wid][0  + lane] = fvec4{a0 * d_a.x, a1 * d_a.y, a2 * d_a.z, a3 * d_a.w};
        s_act0[wid][32 + lane] = fvec4{b0 * d_b.x, b1 * d_b.y, b2 * d_b.z, b3 * d_b.w};
        s_act0[wid][64 + lane] = fvec4{c0 * d_c.x, c1 * d_c.y, c2 * d_c.z, c3 * d_c.w};
        d_a = s_d1_1[wid][0  + lane]; d_b = s_d1_1[wid][32 + lane]; d_c = s_d1_1[wid][64 + lane];
        s_act1[wid][0  + lane] = fvec4{a4 * d_a.x, a5 * d_a.y, a6 * d_a.z, a7 * d_a.w};
        s_act1[wid][32 + lane] = fvec4{b4 * d_b.x, b5 * d_b.y, b6 * d_b.z, b7 * d_b.w};
        s_act1[wid][64 + lane] = fvec4{c4 * d_c.x, c5 * d_c.y, c6 * d_c.z, c7 * d_c.w};
    }
    __syncwarp(0xffffffffu);

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_act{0,1}
    wsoa_b8_gemm<96, 3, 96>(
        s_act0[wid], s_act1[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane,
        a0, a1, a2, a3, a4, a5, a6, a7,
        b0, b1, b2, b3, b4, b5, b6, b7,
        c0, c1, c2, c3, c4, c5, c6, c7
    );
    {
        fvec4 d_a = s_d0_0[wid][0  + lane], d_b = s_d0_0[wid][32 + lane], d_c = s_d0_0[wid][64 + lane];
        s_act0[wid][0  + lane] = fvec4{a0 * d_a.x, a1 * d_a.y, a2 * d_a.z, a3 * d_a.w};
        s_act0[wid][32 + lane] = fvec4{b0 * d_b.x, b1 * d_b.y, b2 * d_b.z, b3 * d_b.w};
        s_act0[wid][64 + lane] = fvec4{c0 * d_c.x, c1 * d_c.y, c2 * d_c.z, c3 * d_c.w};
        d_a = s_d0_1[wid][0  + lane]; d_b = s_d0_1[wid][32 + lane]; d_c = s_d0_1[wid][64 + lane];
        s_act1[wid][0  + lane] = fvec4{a4 * d_a.x, a5 * d_a.y, a6 * d_a.z, a7 * d_a.w};
        s_act1[wid][32 + lane] = fvec4{b4 * d_b.x, b5 * d_b.y, b6 * d_b.z, b7 * d_b.w};
        s_act1[wid][64 + lane] = fvec4{c4 * d_c.x, c5 * d_c.y, c6 * d_c.z, c7 * d_c.w};
    }
    __syncwarp(0xffffffffu);

    // B0 -> coalesced write back to FIT_DESC64
    a0 = 0.0f; b0 = 0.0f; c0 = 0.0f; a1 = 0.0f; b1 = 0.0f; c1 = 0.0f;
    a2 = 0.0f; b2 = 0.0f; c2 = 0.0f; a3 = 0.0f; b3 = 0.0f; c3 = 0.0f;
    a4 = 0.0f; b4 = 0.0f; c4 = 0.0f; a5 = 0.0f; b5 = 0.0f; c5 = 0.0f;
    a6 = 0.0f; b6 = 0.0f; c6 = 0.0f; a7 = 0.0f; b7 = 0.0f; c7 = 0.0f;
    wsoa_b8_gemm<96, 2, 64>(
        s_act0[wid], s_act1[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane,
        a0, a1, a2, a3, a4, a5, a6, a7,
        b0, b1, b2, b3, b4, b5, b6, b7,
        c0, c1, c2, c3, c4, c5, c6, c7
    );
    if (v0) { FIT_DESC64[r0 * 64 + lane] = a0; FIT_DESC64[r0 * 64 + 32 + lane] = b0; }
    if (v1) { FIT_DESC64[r1 * 64 + lane] = a1; FIT_DESC64[r1 * 64 + 32 + lane] = b1; }
    if (v2) { FIT_DESC64[r2 * 64 + lane] = a2; FIT_DESC64[r2 * 64 + 32 + lane] = b2; }
    if (v3) { FIT_DESC64[r3 * 64 + lane] = a3; FIT_DESC64[r3 * 64 + 32 + lane] = b3; }
    if (v4) { FIT_DESC64[r4 * 64 + lane] = a4; FIT_DESC64[r4 * 64 + 32 + lane] = b4; }
    if (v5) { FIT_DESC64[r5 * 64 + lane] = a5; FIT_DESC64[r5 * 64 + 32 + lane] = b5; }
    if (v6) { FIT_DESC64[r6 * 64 + lane] = a6; FIT_DESC64[r6 * 64 + 32 + lane] = b6; }
    if (v7) { FIT_DESC64[r7 * 64 + lane] = a7; FIT_DESC64[r7 * 64 + 32 + lane] = b7; }
}

// ---------------------------------------------------------------------------
// Round-5 (ABI 2617): 1-Thread-Per-Atom SIMT Coalesced RO_FWD & RO_BWD (64T, 64 atoms/CTA)
//   - Replaces 6.25%-SIMD Wave32 Readout + eliminates 14.6 MB FIT_RO HBM round-trip!
//   - Each feature row holds 32 atoms plus one pad to avoid LMS bank conflicts.
//   - 100% lockstep SIMT (0 branch divergence, 0 inner barriers, 0 B private spill).
// ---------------------------------------------------------------------------
// The extra column separates successive features by 33 floats, preventing
// LSO from coalescing adjacent components into misaligned wide loads.
struct K2SimtColumn {
    float (*data)[33];
    int atom;
    __device__ __forceinline__ float& operator[](int k) const { return data[k][atom]; }
};

__device__ __forceinline__ void k2_ro_fwd_simt_b64_core(
    const uint64_t* __restrict__ DESC,
    float MEAN_DIV0, float MEAN_DIVP, int N
) {
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int base_w = static_cast<int>(blockIdx.x) * 64 + wid * 32;
    int cnt_w = N - base_w;
    if (cnt_w > 32) cnt_w = 32;
    if (cnt_w < 0)  cnt_w = 0;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8]; //    160 B
    __shared__ __align__(16) float s_red[2][44][33];
    __shared__ __align__(16) float s_df[2][64][33];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();

    if (cnt_w == 0) return;

    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    #pragma unroll 1
    for (int a = 0; a < cnt_w; ++a) {
        int64_t r = static_cast<int64_t>(base_w + a) * 48;
        s_red[wid][lane][a] = RED[r + lane];
        if (lane < 10) s_red[wid][32 + lane][a] = RED[r + 32 + lane];
    }
    __syncwarp(0xffffffffu);

    if (lane < cnt_w) {
        const float sqrt2   = 1.4142135623730951f;
        const float sqrt3   = 1.7320508075688772f;
        const float inv_s2  = 0.7071067811865475f;
        const float inv_s6  = 0.4082482904638631f;
        const float c112    = -0.4472135954999579f;
        const float c112_s2 = -0.6324555320336759f;
        const float c1      = 0.23904572186687872f;
        const float c2      = 0.20701966780270625f;

        K2SimtColumn my_red{s_red[wid], lane};
        K2SimtColumn my_df{s_df[wid], lane};

        float d0 = my_red[40];
        float dp = my_red[41];
        float div0 = sqrtf(d0 + 0.25f);
        float divp = sqrtf(dp + 0.25f);
        float inv_d0 = 1.0f / div0;
        float inv_dp = 1.0f / divp;

        #pragma unroll
        for (int c = 0; c < 8; ++c) my_df[c] = my_red[32 + c] * inv_d0;
        my_df[60] = div0 - MEAN_DIV0;
        my_df[61] = divp - MEAN_DIVP;
        my_df[62] = 0.0f;
        my_df[63] = 0.0f;

        // V[3][4] -> G1[10]
        float V[3][4];
        #pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            float m0 = my_red[ax * 4 + 0] * inv_dp;
            float m1 = my_red[ax * 4 + 1] * inv_dp;
            float m2 = my_red[ax * 4 + 2] * inv_dp;
            float m3 = my_red[ax * 4 + 3] * inv_dp;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                V[ax][c] = m0 * s_a1[0 * 4 + c] + m1 * s_a1[1 * 4 + c]
                         + m2 * s_a1[2 * 4 + c] + m3 * s_a1[3 * 4 + c];
            }
        }
        #pragma unroll
        for (int ca = 0; ca < 4; ++ca) {
            #pragma unroll
            for (int cb = ca; cb < 4; ++cb) {
                float dot = V[0][ca] * V[0][cb] + V[1][ca] * V[1][cb] + V[2][ca] * V[2][cb];
                my_df[8 + tri4_pack_ordered(ca, cb)] = (ca == cb) ? dot : (dot * sqrt2);
            }
        }

        const fvec4* a2 = reinterpret_cast<const fvec4*>(s_a2);
        // Stream T[comp][0..3] row-by-row -> G2[10] + p[5], q[5] (0 T[20] register pressure!)
        float g2[10];
        #pragma unroll
        for (int idx = 0; idx < 10; ++idx) g2[idx] = 0.0f;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f, p4 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
        #pragma unroll
        for (int comp = 0; comp < 5; ++comp) {
            float m0 = my_red[12 + comp * 4 + 0] * inv_dp;
            float m1 = my_red[12 + comp * 4 + 1] * inv_dp;
            float m2 = my_red[12 + comp * 4 + 2] * inv_dp;
            float m3 = my_red[12 + comp * 4 + 3] * inv_dp;
            float t[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                t[c] = m0 * a2[0][c] + m1 * a2[1][c]
                     + m2 * a2[2][c] + m3 * a2[3][c];
            }
            #pragma unroll
            for (int ca = 0; ca < 4; ++ca) {
                #pragma unroll
                for (int cb = ca; cb < 4; ++cb) {
                    g2[tri4_pack_ordered(ca, cb)] += t[ca] * t[cb];
                }
            }
            float pv = t[0] * s_wp2[0] + t[1] * s_wp2[2] + t[2] * s_wp2[4] + t[3] * s_wp2[6];
            float qv = t[0] * s_wp2[1] + t[1] * s_wp2[3] + t[2] * s_wp2[5] + t[3] * s_wp2[7];
            if (comp == 0)      { p0 = pv; q0 = qv; }
            else if (comp == 1) { p1 = pv; q1 = qv; }
            else if (comp == 2) { p2 = pv; q2 = qv; }
            else if (comp == 3) { p3 = pv; q3 = qv; }
            else                { p4 = pv; q4 = qv; }
        }
        #pragma unroll
        for (int ca = 0; ca < 4; ++ca) {
            #pragma unroll
            for (int cb = ca; cb < 4; ++cb) {
                int idx = tri4_pack_ordered(ca, cb);
                my_df[18 + idx] = (ca == cb) ? g2[idx] : (g2[idx] * sqrt2);
            }
        }

        // B222[0..3]
        my_df[48] = c1 * (3.0f * (p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3)) * p2 - p2 * p2 * p2)
                  + c2 * (3.0f * (p1 * p1 - p3 * p3) * p4 - 6.0f * p0 * p1 * p3);
        my_df[49] = (c1 * ((p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3)) * q2
                           + 2.0f * (p0 * q0 + p4 * q4 - 0.5f * (p1 * q1 + p3 * q3)) * p2 - p2 * p2 * q2)
                   + c2 * ((p1 * p1 - p3 * p3) * q4 + 2.0f * (p1 * q1 - p3 * q3) * p4
                           - 2.0f * (p0 * (p1 * q3 + p3 * q1) + q0 * p1 * p3))) * sqrt3;
        my_df[50] = (c1 * ((q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3)) * p2
                           + 2.0f * (q0 * p0 + q4 * p4 - 0.5f * (q1 * p1 + q3 * p3)) * q2 - q2 * q2 * p2)
                   + c2 * ((q1 * q1 - q3 * q3) * p4 + 2.0f * (q1 * p1 - q3 * p3) * q4
                           - 2.0f * (q0 * (q1 * p3 + q3 * p1) + p0 * q1 * q3))) * sqrt3;
        my_df[51] = c1 * (3.0f * (q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3)) * q2 - q2 * q2 * q2)
                  + c2 * (3.0f * (q1 * q1 - q3 * q3) * q4 - 6.0f * q0 * q1 * q3);

        // B112[20] + Q_norm[8] streamed per r in {0, 1}, per column cb in {0..3}
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float r0 = (r == 0) ? p0 : q0;
            float r1 = (r == 0) ? p1 : q1;
            float r2 = (r == 0) ? p2 : q2;
            float r3 = (r == 0) ? p3 : q3;
            float r4 = (r == 0) ? p4 : q4;
            float q_xy = r0 * inv_s2;
            float q_yz = r1 * inv_s2;
            float q_xz = r3 * inv_s2;
            float q_xx = -r2 * inv_s6 + r4 * inv_s2;
            float q_yy = -r2 * inv_s6 - r4 * inv_s2;
            float q_zz = 2.0f * r2 * inv_s6;
            #pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                float ux = q_xx * V[0][cb] + q_xy * V[1][cb] + q_xz * V[2][cb];
                float uy = q_xy * V[0][cb] + q_yy * V[1][cb] + q_yz * V[2][cb];
                float uz = q_xz * V[0][cb] + q_yz * V[1][cb] + q_zz * V[2][cb];
                my_df[52 + r * 4 + cb] = ux * ux + uy * uy + uz * uz;
                #pragma unroll
                for (int ca = 0; ca <= cb; ++ca) {
                    float dot = V[0][ca] * ux + V[1][ca] * uy + V[2][ca] * uz;
                    my_df[28 + tri4_pack_ordered(ca, cb) * 2 + r] = dot * ((ca == cb) ? c112 : c112_s2);
                }
            }
        }
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    #pragma unroll 1
    for (int a = 0; a < cnt_w; ++a) {
        int64_t r = static_cast<int64_t>(base_w + a) * 64;
        FIT_DESC64[r + lane]      = s_df[wid][lane][a];
        FIT_DESC64[r + 32 + lane] = s_df[wid][32 + lane][a];
    }
}

__device__ __forceinline__ void k2_ro_bwd_simt_b64_core(
    const uint64_t* __restrict__ DESC, int N
) {
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int base_w = static_cast<int>(blockIdx.x) * 64 + wid * 32;
    int cnt_w = N - base_w;
    if (cnt_w > 32) cnt_w = 32;
    if (cnt_w < 0)  cnt_w = 0;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8]; //    160 B
    __shared__ __align__(16) float s_red[2][44][33];
    __shared__ __align__(16) float s_gd[2][64][33];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();

    if (cnt_w == 0) return;

    const gfloat* __restrict__ RED        = desc_ptr<const gfloat*>(DESC, DESC_RED);
    const gfloat* __restrict__ FIT_DESC64 = desc_ptr<const gfloat*>(DESC, DESC_FIT_DESC64);
    #pragma unroll 1
    for (int a = 0; a < cnt_w; ++a) {
        int64_t r48 = static_cast<int64_t>(base_w + a) * 48;
        int64_t r64 = static_cast<int64_t>(base_w + a) * 64;
        s_red[wid][lane][a] = RED[r48 + lane];
        if (lane < 10) s_red[wid][32 + lane][a] = RED[r48 + 32 + lane];
        s_gd[wid][lane][a]      = FIT_DESC64[r64 + lane];
        s_gd[wid][32 + lane][a] = FIT_DESC64[r64 + 32 + lane];
    }
    __syncwarp(0xffffffffu);

    if (lane < cnt_w) {
        const float sqrt2   = 1.4142135623730951f;
        const float sqrt3   = 1.7320508075688772f;
        const float inv_s2  = 0.7071067811865475f;
        const float inv_s6  = 0.4082482904638631f;
        const float c112    = -0.4472135954999579f;
        const float c112_s2 = -0.6324555320336759f;
        const float c1      = 0.23904572186687872f;
        const float c2      = 0.20701966780270625f;

        K2SimtColumn my_red{s_red[wid], lane};
        K2SimtColumn my_gd{s_gd[wid], lane};

        float d0 = my_red[40];
        float dp = my_red[41];
        float inv_d0 = 1.0f / sqrtf(d0 + 0.25f);
        float inv_dp = 1.0f / sqrtf(dp + 0.25f);

        // Step 1: S0 (m0[0..7]) & d0 grad -> overwrite my_red[32..40] in-place
        float g_d0_from_m0 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float m0_c = my_red[32 + c] * inv_d0;
            float gm0_c = my_gd[c];
            my_red[32 + c] = gm0_c * inv_d0;
            g_d0_from_m0 += gm0_c * m0_c;
        }
        my_red[40] = (my_gd[60] - g_d0_from_m0 * inv_d0) * (0.5f * inv_d0);

        // Step 2: Recompute V[3][4] and p[5], q[5] from LLC-hot RED (0 FIT_RO traffic!)
        float V[3][4];
        #pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            float m0 = my_red[ax * 4 + 0] * inv_dp;
            float m1 = my_red[ax * 4 + 1] * inv_dp;
            float m2 = my_red[ax * 4 + 2] * inv_dp;
            float m3 = my_red[ax * 4 + 3] * inv_dp;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                V[ax][c] = m0 * s_a1[0 * 4 + c] + m1 * s_a1[1 * 4 + c]
                         + m2 * s_a1[2 * 4 + c] + m3 * s_a1[3 * 4 + c];
            }
        }
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f, p4 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
        #pragma unroll
        for (int comp = 0; comp < 5; ++comp) {
            float m0 = my_red[12 + comp * 4 + 0] * inv_dp;
            float m1 = my_red[12 + comp * 4 + 1] * inv_dp;
            float m2 = my_red[12 + comp * 4 + 2] * inv_dp;
            float m3 = my_red[12 + comp * 4 + 3] * inv_dp;
            float t0 = m0 * s_a2[0] + m1 * s_a2[4] + m2 * s_a2[8]  + m3 * s_a2[12];
            float t1 = m0 * s_a2[1] + m1 * s_a2[5] + m2 * s_a2[9]  + m3 * s_a2[13];
            float t2 = m0 * s_a2[2] + m1 * s_a2[6] + m2 * s_a2[10] + m3 * s_a2[14];
            float t3 = m0 * s_a2[3] + m1 * s_a2[7] + m2 * s_a2[11] + m3 * s_a2[15];
            float pv = t0 * s_wp2[0] + t1 * s_wp2[2] + t2 * s_wp2[4] + t3 * s_wp2[6];
            float qv = t0 * s_wp2[1] + t1 * s_wp2[3] + t2 * s_wp2[5] + t3 * s_wp2[7];
            if (comp == 0)      { p0 = pv; q0 = qv; }
            else if (comp == 1) { p1 = pv; q1 = qv; }
            else if (comp == 2) { p2 = pv; q2 = qv; }
            else if (comp == 3) { p3 = pv; q3 = qv; }
            else                { p4 = pv; q4 = qv; }
        }

        // Step 3: Initialize gV[3][4] from G1 grad
        float gV[3][4];
        #pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gv = 0.0f;
                #pragma unroll
                for (int cb = 0; cb < 4; ++cb) {
                    int pidx = tri4_pack_sym(c, cb);
                    float gg1 = ((c == cb) ? 2.0f : sqrt2) * my_gd[8 + pidx];
                    gv += gg1 * V[ax][cb];
                }
                gV[ax][c] = gv;
            }
        }

        // Step 4: Stream r in {0, 1}, column cb in {0..3} -> gU_r, gV (B112 + Q*gU), gQ_r -> gp/gq
        float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f, gp4 = 0.0f;
        float gq0 = 0.0f, gq1 = 0.0f, gq2 = 0.0f, gq3 = 0.0f, gq4 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float r0 = (r == 0) ? p0 : q0;
            float r1 = (r == 0) ? p1 : q1;
            float r2 = (r == 0) ? p2 : q2;
            float r3 = (r == 0) ? p3 : q3;
            float r4 = (r == 0) ? p4 : q4;
            float q_xy = r0 * inv_s2;
            float q_yz = r1 * inv_s2;
            float q_xz = r3 * inv_s2;
            float q_xx = -r2 * inv_s6 + r4 * inv_s2;
            float q_yy = -r2 * inv_s6 - r4 * inv_s2;
            float q_zz = 2.0f * r2 * inv_s6;

            float gQ0 = 0.0f, gQ1 = 0.0f, gQ2 = 0.0f, gQ3 = 0.0f, gQ4 = 0.0f, gQ5 = 0.0f;
            #pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                float ux = q_xx * V[0][cb] + q_xy * V[1][cb] + q_xz * V[2][cb];
                float uy = q_xy * V[0][cb] + q_yy * V[1][cb] + q_yz * V[2][cb];
                float uz = q_xz * V[0][cb] + q_yz * V[1][cb] + q_zz * V[2][cb];

                float w_qn = 2.0f * my_gd[52 + r * 4 + cb];
                float gux = w_qn * ux;
                float guy = w_qn * uy;
                float guz = w_qn * uz;
                #pragma unroll
                for (int ca = 0; ca <= cb; ++ca) {
                    int pidx = tri4_pack_ordered(ca, cb);
                    float coeff = my_gd[28 + pidx * 2 + r] * ((ca == cb) ? c112 : c112_s2);
                    gux += coeff * V[0][ca];
                    guy += coeff * V[1][ca];
                    guz += coeff * V[2][ca];
                    gV[0][ca] += coeff * ux;
                    gV[1][ca] += coeff * uy;
                    gV[2][ca] += coeff * uz;
                }
                gV[0][cb] += q_xx * gux + q_xy * guy + q_xz * guz;
                gV[1][cb] += q_xy * gux + q_yy * guy + q_yz * guz;
                gV[2][cb] += q_xz * gux + q_yz * guy + q_zz * guz;

                gQ0 += gux * V[0][cb];
                gQ1 += guy * V[1][cb];
                gQ2 += guz * V[2][cb];
                gQ3 += gux * V[1][cb] + guy * V[0][cb];
                gQ4 += guy * V[2][cb] + guz * V[1][cb];
                gQ5 += gux * V[2][cb] + guz * V[0][cb];
            }
            float t0 = gQ3 * inv_s2;
            float t1 = gQ4 * inv_s2;
            float t2 = (-gQ0 - gQ1 + 2.0f * gQ2) * inv_s6;
            float t3 = gQ5 * inv_s2;
            float t4 = (gQ0 - gQ1) * inv_s2;
            if (r == 0) { gp0 = t0; gp1 = t1; gp2 = t2; gp3 = t3; gp4 = t4; }
            else        { gq0 = t0; gq1 = t1; gq2 = t2; gq3 = t3; gq4 = t4; }
        }

        // Step 5: Add B222 grad to gp[0..4] and gq[0..4]
        {
            float gb0 = my_gd[48];
            float gb1 = my_gd[49] * sqrt3;
            float gb2 = my_gd[50] * sqrt3;
            float gb3 = my_gd[51];
            float pp, pq, qq;

            pp = 2.0f * (c1 * p0 * p2 - c2 * p1 * p3);
            pq = c1 * (p0 * q2 + q0 * p2) - c2 * (p1 * q3 + p3 * q1);
            qq = 2.0f * (c1 * q0 * q2 - c2 * q1 * q3);
            gp0 += 3.0f * gb0 * pp + 2.0f * gb1 * pq + gb2 * qq;
            gq0 += gb1 * pp + 2.0f * gb2 * pq + 3.0f * gb3 * qq;

            pp = -c1 * p1 * p2 + 2.0f * c2 * (p1 * p4 - p0 * p3);
            pq = -0.5f * c1 * (p1 * q2 + q1 * p2) + c2 * (p1 * q4 + q1 * p4 - p0 * q3 - q0 * p3);
            qq = -c1 * q1 * q2 + 2.0f * c2 * (q1 * q4 - q0 * q3);
            gp1 += 3.0f * gb0 * pp + 2.0f * gb1 * pq + gb2 * qq;
            gq1 += gb1 * pp + 2.0f * gb2 * pq + 3.0f * gb3 * qq;

            pp = c1 * (p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3) - p2 * p2);
            pq = c1 * (p0 * q0 + p4 * q4 - 0.5f * (p1 * q1 + p3 * q3) - p2 * q2);
            qq = c1 * (q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3) - q2 * q2);
            gp2 += 3.0f * gb0 * pp + 2.0f * gb1 * pq + gb2 * qq;
            gq2 += gb1 * pp + 2.0f * gb2 * pq + 3.0f * gb3 * qq;

            pp = -c1 * p3 * p2 - 2.0f * c2 * (p3 * p4 + p0 * p1);
            pq = -0.5f * c1 * (p3 * q2 + q3 * p2) + c2 * (-p3 * q4 - q3 * p4 - p0 * q1 - q0 * p1);
            qq = -c1 * q3 * q2 - 2.0f * c2 * (q3 * q4 + q0 * q1);
            gp3 += 3.0f * gb0 * pp + 2.0f * gb1 * pq + gb2 * qq;
            gq3 += gb1 * pp + 2.0f * gb2 * pq + 3.0f * gb3 * qq;

            pp = 2.0f * c1 * p4 * p2 + c2 * (p1 * p1 - p3 * p3);
            pq = c1 * (p4 * q2 + q4 * p2) + c2 * (p1 * q1 - p3 * q3);
            qq = 2.0f * c1 * q4 * q2 + c2 * (q1 * q1 - q3 * q3);
            gp4 += 3.0f * gb0 * pp + 2.0f * gb1 * pq + gb2 * qq;
            gq4 += gb1 * pp + 2.0f * gb2 * pq + 3.0f * gb3 * qq;
        }

        // Step 6: gV -> gM[0..11], accumulate g_dp_from_m, overwrite my_red[0..11]
        float g_dp_from_m = 0.0f;
        #pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gm = gV[ax][0] * s_a1[c * 4 + 0] + gV[ax][1] * s_a1[c * 4 + 1]
                         + gV[ax][2] * s_a1[c * 4 + 2] + gV[ax][3] * s_a1[c * 4 + 3];
                float sm_val = my_red[ax * 4 + c] * inv_dp;
                g_dp_from_m += gm * sm_val;
                my_red[ax * 4 + c] = gm * inv_dp;
            }
        }

        // Step 7: Stream comp=0..4 -> T_row -> gT_row -> gM_row, accumulate g_dp_from_m, overwrite my_red[12..31]
        #pragma unroll
        for (int comp = 0; comp < 5; ++comp) {
            float gpc = (comp == 0) ? gp0 : ((comp == 1) ? gp1 : ((comp == 2) ? gp2 : ((comp == 3) ? gp3 : gp4)));
            float gqc = (comp == 0) ? gq0 : ((comp == 1) ? gq1 : ((comp == 2) ? gq2 : ((comp == 3) ? gq3 : gq4)));
            float m[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) m[c] = my_red[12 + comp * 4 + c] * inv_dp;
            float t[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                t[c] = m[0] * s_a2[0 * 4 + c] + m[1] * s_a2[1 * 4 + c]
                     + m[2] * s_a2[2 * 4 + c] + m[3] * s_a2[3 * 4 + c];
            }
            float gt[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v = gpc * s_wp2[c * 2 + 0] + gqc * s_wp2[c * 2 + 1];
                #pragma unroll
                for (int cb = 0; cb < 4; ++cb) {
                    int pidx = tri4_pack_sym(c, cb);
                    float gg2 = ((c == cb) ? 2.0f : sqrt2) * my_gd[18 + pidx];
                    v += gg2 * t[cb];
                }
                gt[c] = v;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gm = gt[0] * s_a2[c * 4 + 0] + gt[1] * s_a2[c * 4 + 1]
                         + gt[2] * s_a2[c * 4 + 2] + gt[3] * s_a2[c * 4 + 3];
                g_dp_from_m += gm * m[c];
                my_red[12 + comp * 4 + c] = gm * inv_dp;
            }
        }

        // Step 8: dp grad
        my_red[41] = (my_gd[61] - g_dp_from_m * inv_dp) * (0.5f * inv_dp);
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    #pragma unroll 1
    for (int a = 0; a < cnt_w; ++a) {
        int64_t r = static_cast<int64_t>(base_w + a) * 48;
        G_RED[r + lane] = s_red[wid][lane][a];
        if (lane < 16) G_RED[r + 32 + lane] = (lane < 10) ? s_red[wid][32 + lane][a] : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// P1b: Dedicated M-Tier WSOA_B1_ILP2 (64T, 2 atoms/CTA = 1 atom/warp, 2-acc ILP, 4.4 KiB LMS)
// ---------------------------------------------------------------------------
template <int K_DIM, int N_CHUNKS, int STRIDE>
__device__ __forceinline__ void wsoa_b1_ilp2_gemm(
    const float* __restrict__ sa,
    const gvec4* __restrict__ W_pk4,
    int lane,
    float& a_out, float& b_out, float& c_out
) {
    constexpr int T_FULL = K_DIM / 4;
    const fvec4* sa4 = reinterpret_cast<const fvec4*>(sa);
    const gvec4* wp = W_pk4 + lane;
    fvec4 q0 = wp[0];
    fvec4 q1 = wp[32];
    fvec4 q2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (N_CHUNKS == 3) q2 = wp[64];
    wp += STRIDE;

    float a0 = a_out, a1 = 0.0f;
    float b0 = b_out, b1 = 0.0f;
    float c0 = c_out, c1 = 0.0f;

    #pragma unroll 4
    for (int t = 0; t < T_FULL - 1; ++t) {
        fvec4 nq0 = wp[0];
        fvec4 nq1 = wp[32];
        fvec4 nq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (N_CHUNKS == 3) nq2 = wp[64];
        wp += STRIDE;

        fvec4 x = sa4[t];
        a0 = fmaf(x.x, q0.x, a0); b0 = fmaf(x.x, q1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x.x, q2.x, c0);
        a1 = fmaf(x.y, q0.y, a1); b1 = fmaf(x.y, q1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x.y, q2.y, c1);
        a0 = fmaf(x.z, q0.z, a0); b0 = fmaf(x.z, q1.z, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x.z, q2.z, c0);
        a1 = fmaf(x.w, q0.w, a1); b1 = fmaf(x.w, q1.w, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x.w, q2.w, c1);
        q0 = nq0; q1 = nq1; q2 = nq2;
    }

    fvec4 tq0 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq1 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    fvec4 tq2 = fvec4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr ((K_DIM & 3) == 2) {
        tq0 = wp[0];
        tq1 = wp[32];
        if constexpr (N_CHUNKS == 3) tq2 = wp[64];
    }
    {
        fvec4 x = sa4[T_FULL - 1];
        a0 = fmaf(x.x, q0.x, a0); b0 = fmaf(x.x, q1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x.x, q2.x, c0);
        a1 = fmaf(x.y, q0.y, a1); b1 = fmaf(x.y, q1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x.y, q2.y, c1);
        a0 = fmaf(x.z, q0.z, a0); b0 = fmaf(x.z, q1.z, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x.z, q2.z, c0);
        a1 = fmaf(x.w, q0.w, a1); b1 = fmaf(x.w, q1.w, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x.w, q2.w, c1);
    }
    if constexpr ((K_DIM & 3) == 2) {
        float x0 = sa[T_FULL * 4 + 0];
        float x1 = sa[T_FULL * 4 + 1];
        a0 = fmaf(x0, tq0.x, a0); b0 = fmaf(x0, tq1.x, b0); if constexpr (N_CHUNKS == 3) c0 = fmaf(x0, tq2.x, c0);
        a1 = fmaf(x1, tq0.y, a1); b1 = fmaf(x1, tq1.y, b1); if constexpr (N_CHUNKS == 3) c1 = fmaf(x1, tq2.y, c1);
    }
    a_out = a0 + a1;
    b_out = b0 + b1;
    if constexpr (N_CHUNKS == 3) c_out = c0 + c1;
    (void)c0; (void)c1;
}

template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_wsoa_b1_ilp2_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) float s_act[2][96];   //   768 B
    __shared__ __align__(16) float s_d0[2][96];    //   768 B
    __shared__ __align__(16) float s_d1[2][96];    //   768 B
    __shared__ __align__(16) float s_ro[2][108];   //   864 B
    __shared__ __align__(16) float s_tmp[2][152];  // 1,216 B -> 4,544 B static LMS!

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();  // ONLY CTA barrier!

    const int i0 = static_cast<int>(blockIdx.x) * 2 + wid;
    const bool v0 = (i0 < N);
    if (!v0) return;
    const int64_t ii0 = static_cast<int64_t>(i0);
    int t0_r = ATYPE[ii0];
    const int ti0 = (static_cast<uint32_t>(t0_r) < static_cast<uint32_t>(T_ACT)) ? t0_r : 0;

    const gfloat* __restrict__ RED = desc_ptr<const gfloat*>(DESC, DESC_RED);
    float* ro0 = s_ro[wid];
    k2_readout_fwd_wave32<true>(
        RED + ii0 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        s_act[wid], ro0 + 0, ro0 + 88, ro0 + 32, ro0 + 96, ro0 + 64
    );
    if (lane >= 30) s_act[wid][32 + lane] = 0.0f;
    __syncwarp(0xffffffffu);

    // F0
    const gfloat* bp0 = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE) + static_cast<int64_t>(ti0) * 96;
    float a = bp0[lane], b = bp0[32 + lane], c = bp0[64 + lane];
    wsoa_b1_ilp2_gemm<62, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane, a, b, c);
    {
        float s;
        s = sigmoid_fast(a); s_act[wid][0  + lane] = a * s; s_d0[wid][0  + lane] = s * (1.0f + a * (1.0f - s));
        s = sigmoid_fast(b); s_act[wid][32 + lane] = b * s; s_d0[wid][32 + lane] = s * (1.0f + b * (1.0f - s));
        s = sigmoid_fast(c); s_act[wid][64 + lane] = c * s; s_d0[wid][64 + lane] = s * (1.0f + c * (1.0f - s));
    }
    __syncwarp(0xffffffffu);

    // F1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        a = FB1[lane]; b = FB1[32 + lane]; c = FB1[64 + lane];
        wsoa_b1_ilp2_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane, a, b, c);
        float h0_a = s_act[wid][0 + lane], h0_b = s_act[wid][32 + lane], h0_c = s_act[wid][64 + lane];
        float s;
        s = sigmoid_fast(a); s_act[wid][0  + lane] = a * s + h0_a; s_d1[wid][0  + lane] = s * (1.0f + a * (1.0f - s));
        s = sigmoid_fast(b); s_act[wid][32 + lane] = b * s + h0_b; s_d1[wid][32 + lane] = s * (1.0f + b * (1.0f - s));
        s = sigmoid_fast(c); s_act[wid][64 + lane] = c * s + h0_c; s_d1[wid][64 + lane] = s * (1.0f + c * (1.0f - s));
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        a = FB2[lane]; b = FB2[32 + lane]; c = FB2[64 + lane];
        wsoa_b1_ilp2_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane, a, b, c);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        float h1_a = COMPUTE_ENERGY ? s_act[wid][0  + lane] : 0.0f;
        float h1_b = COMPUTE_ENERGY ? s_act[wid][32 + lane] : 0.0f;
        float h1_c = COMPUTE_ENERGY ? s_act[wid][64 + lane] : 0.0f;
        float sa = sigmoid_fast(a), y_a = a * sa + h1_a; s_act[wid][0  + lane] = w3_a * (sa * (1.0f + a * (1.0f - sa)));
        float sb = sigmoid_fast(b), y_b = b * sb + h1_b; s_act[wid][32 + lane] = w3_b * (sb * (1.0f + b * (1.0f - sb)));
        float sc = sigmoid_fast(c), y_c = c * sc + h1_c; s_act[wid][64 + lane] = w3_c * (sc * (1.0f + c * (1.0f - sc)));
        if constexpr (COMPUTE_ENERGY) {
            double e_lane = static_cast<double>(y_a) * static_cast<double>(w3_a)
                          + static_cast<double>(y_b) * static_cast<double>(w3_b)
                          + static_cast<double>(y_c) * static_cast<double>(w3_c);
            double e0 = wsum64_3arg(e_lane);
            if (lane == 0) {
                const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
                gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
                ATOM_E[ii0] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[ti0];
            }
        }
        a = w3_a; b = w3_b; c = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2 -> gh1 in (a,b,c), gz1 in s_act
    wsoa_b1_ilp2_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane, a, b, c);
    s_act[wid][0  + lane] = a * s_d1[wid][0  + lane];
    s_act[wid][32 + lane] = b * s_d1[wid][32 + lane];
    s_act[wid][64 + lane] = c * s_d1[wid][64 + lane];
    __syncwarp(0xffffffffu);

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_act
    wsoa_b1_ilp2_gemm<96, 3, 96>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane, a, b, c);
    s_act[wid][0  + lane] = a * s_d0[wid][0  + lane];
    s_act[wid][32 + lane] = b * s_d0[wid][32 + lane];
    s_act[wid][64 + lane] = c * s_d0[wid][64 + lane];
    __syncwarp(0xffffffffu);

    // B0 -> g_desc[0..61] into s_tmp[wid][0..63]
    a = 0.0f; b = 0.0f; c = 0.0f;
    wsoa_b1_ilp2_gemm<96, 2, 64>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane, a, b, c);
    float* gd    = s_tmp[wid];
    float* act_w = gd + 64;
    gd[lane]      = a;
    gd[32 + lane] = (lane < 30) ? b : 0.0f;
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    k2_readout_bwd_wave32<true>(
        gd, s_a1, s_a2, s_wp2, ro0 + 0, ro0 + 88, ro0 + 32, ro0 + 96, ro0 + 64,
        act_w, G_RED + ii0 * 48, lane, true
    );
}

// ---------------------------------------------------------------------------
// P1b: Decoupled FIT_WSOA_B2 (64T, 4 atoms/CTA, 4.6 KiB LMS, 0 barriers, 0 DS0/DS1 HBM!)
// ---------------------------------------------------------------------------
template <bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_fit_wsoa_b2_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) fvec2 s_act[2][96];  // 1,536 B
    __shared__ __align__(16) fvec2 s_d0[2][96];   // 1,536 B
    __shared__ __align__(16) fvec2 s_d1[2][96];   // 1,536 B -> 4,608 B static LMS, 0 CTA barriers!

    const int i0 = static_cast<int>(blockIdx.x) * 4 + wid * 2;
    const int i1 = i0 + 1;
    const bool v0 = (i0 < N);
    const bool v1 = (i1 < N);
    if (!v0 && !v1) return;
    const int64_t ii0 = v0 ? static_cast<int64_t>(i0) : 0;
    const int64_t ii1 = v1 ? static_cast<int64_t>(i1) : 0;
    int t0_r = v0 ? ATYPE[ii0] : 0;
    int t1_r = v1 ? ATYPE[ii1] : 0;
    const int ti0 = (static_cast<uint32_t>(t0_r) < static_cast<uint32_t>(T_ACT)) ? t0_r : 0;
    const int ti1 = (static_cast<uint32_t>(t1_r) < static_cast<uint32_t>(T_ACT)) ? t1_r : 0;

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    s_act[wid][0  + lane] = fvec2{v0 ? FIT_DESC64[ii0 * 64 + lane]      : 0.0f,
                                  v1 ? FIT_DESC64[ii1 * 64 + lane]      : 0.0f};
    s_act[wid][32 + lane] = fvec2{v0 ? FIT_DESC64[ii0 * 64 + 32 + lane] : 0.0f,
                                  v1 ? FIT_DESC64[ii1 * 64 + 32 + lane] : 0.0f};
    __syncwarp(0xffffffffu);

    // F0
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* bp0 = B0_TYPE + static_cast<int64_t>(ti0) * 96;
    const gfloat* bp1 = B0_TYPE + static_cast<int64_t>(ti1) * 96;
    float a0 = bp0[lane], b0 = bp0[32 + lane], c0 = bp0[64 + lane];
    float a1 = bp1[lane], b1 = bp1[32 + lane], c1 = bp1[64 + lane];
    wsoa_b2_gemm<62, 3, 96, 2>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane, a0, b0, c0, a1, b1, c1);
    {
        float s;
        s = sigmoid_fast(a0); float h_a0 = a0 * s; float d_a0 = s * (1.0f + a0 * (1.0f - s));
        s = sigmoid_fast(a1); float h_a1 = a1 * s; float d_a1 = s * (1.0f + a1 * (1.0f - s));
        s = sigmoid_fast(b0); float h_b0 = b0 * s; float d_b0 = s * (1.0f + b0 * (1.0f - s));
        s = sigmoid_fast(b1); float h_b1 = b1 * s; float d_b1 = s * (1.0f + b1 * (1.0f - s));
        s = sigmoid_fast(c0); float h_c0 = c0 * s; float d_c0 = s * (1.0f + c0 * (1.0f - s));
        s = sigmoid_fast(c1); float h_c1 = c1 * s; float d_c1 = s * (1.0f + c1 * (1.0f - s));
        s_act[wid][0  + lane] = fvec2{h_a0, h_a1}; s_d0[wid][0  + lane] = fvec2{d_a0, d_a1};
        s_act[wid][32 + lane] = fvec2{h_b0, h_b1}; s_d0[wid][32 + lane] = fvec2{d_b0, d_b1};
        s_act[wid][64 + lane] = fvec2{h_c0, h_c1}; s_d0[wid][64 + lane] = fvec2{d_c0, d_c1};
    }
    __syncwarp(0xffffffffu);

    // F1 + residual
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fb_a = FB1[lane], fb_b = FB1[32 + lane], fb_c = FB1[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        wsoa_b2_gemm<96, 3, 96, 2>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), lane, a0, b0, c0, a1, b1, c1);
        fvec2 h0_a = s_act[wid][0  + lane];
        fvec2 h0_b = s_act[wid][32 + lane];
        fvec2 h0_c = s_act[wid][64 + lane];
        float s;
        s = sigmoid_fast(a0); float h_a0 = a0 * s + h0_a.x; float d_a0 = s * (1.0f + a0 * (1.0f - s));
        s = sigmoid_fast(a1); float h_a1 = a1 * s + h0_a.y; float d_a1 = s * (1.0f + a1 * (1.0f - s));
        s = sigmoid_fast(b0); float h_b0 = b0 * s + h0_b.x; float d_b0 = s * (1.0f + b0 * (1.0f - s));
        s = sigmoid_fast(b1); float h_b1 = b1 * s + h0_b.y; float d_b1 = s * (1.0f + b1 * (1.0f - s));
        s = sigmoid_fast(c0); float h_c0 = c0 * s + h0_c.x; float d_c0 = s * (1.0f + c0 * (1.0f - s));
        s = sigmoid_fast(c1); float h_c1 = c1 * s + h0_c.y; float d_c1 = s * (1.0f + c1 * (1.0f - s));
        s_act[wid][0  + lane] = fvec2{h_a0, h_a1}; s_d1[wid][0  + lane] = fvec2{d_a0, d_a1};
        s_act[wid][32 + lane] = fvec2{h_b0, h_b1}; s_d1[wid][32 + lane] = fvec2{d_b0, d_b1};
        s_act[wid][64 + lane] = fvec2{h_c0, h_c1}; s_d1[wid][64 + lane] = fvec2{d_c0, d_c1};
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fb_a = FB2[lane], fb_b = FB2[32 + lane], fb_c = FB2[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        wsoa_b2_gemm<96, 3, 96, 2>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), lane, a0, b0, c0, a1, b1, c1);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        fvec2 h1_a = COMPUTE_ENERGY ? s_act[wid][0  + lane] : fvec2{0.0f, 0.0f};
        fvec2 h1_b = COMPUTE_ENERGY ? s_act[wid][32 + lane] : fvec2{0.0f, 0.0f};
        fvec2 h1_c = COMPUTE_ENERGY ? s_act[wid][64 + lane] : fvec2{0.0f, 0.0f};
        float s;
        s = sigmoid_fast(a0); float y0_a = a0 * s + h1_a.x; float g_a0 = w3_a * (s * (1.0f + a0 * (1.0f - s)));
        s = sigmoid_fast(a1); float y1_a = a1 * s + h1_a.y; float g_a1 = w3_a * (s * (1.0f + a1 * (1.0f - s)));
        s = sigmoid_fast(b0); float y0_b = b0 * s + h1_b.x; float g_b0 = w3_b * (s * (1.0f + b0 * (1.0f - s)));
        s = sigmoid_fast(b1); float y1_b = b1 * s + h1_b.y; float g_b1 = w3_b * (s * (1.0f + b1 * (1.0f - s)));
        s = sigmoid_fast(c0); float y0_c = c0 * s + h1_c.x; float g_c0 = w3_c * (s * (1.0f + c0 * (1.0f - s)));
        s = sigmoid_fast(c1); float y1_c = c1 * s + h1_c.y; float g_c1 = w3_c * (s * (1.0f + c1 * (1.0f - s)));
        s_act[wid][0  + lane] = fvec2{g_a0, g_a1};
        s_act[wid][32 + lane] = fvec2{g_b0, g_b1};
        s_act[wid][64 + lane] = fvec2{g_c0, g_c1};
        if constexpr (COMPUTE_ENERGY) {
            const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
            gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
            double e0 = energy_96(y0_a, y0_b, y0_c, w3_a, w3_b, w3_c);
            if (lane == 0 && v0) ATOM_E[ii0] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[ti0];
            __syncwarp(0xffffffffu);
            double e1 = energy_96(y1_a, y1_b, y1_c, w3_a, w3_b, w3_c);
            if (lane == 0 && v1) ATOM_E[ii1] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[ti1];
            __syncwarp(0xffffffffu);
        }
        a0 = w3_a; b0 = w3_b; c0 = w3_c;
        a1 = w3_a; b1 = w3_b; c1 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2 -> gh1 in acc, gz1 in s_act
    wsoa_b2_gemm<96, 3, 96, 2>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), lane, a0, b0, c0, a1, b1, c1);
    {
        fvec2 d1_a = s_d1[wid][0  + lane];
        fvec2 d1_b = s_d1[wid][32 + lane];
        fvec2 d1_c = s_d1[wid][64 + lane];
        s_act[wid][0  + lane] = fvec2{a0 * d1_a.x, a1 * d1_a.y};
        s_act[wid][32 + lane] = fvec2{b0 * d1_b.x, b1 * d1_b.y};
        s_act[wid][64 + lane] = fvec2{c0 * d1_c.x, c1 * d1_c.y};
    }
    __syncwarp(0xffffffffu);

    // B1 -> gh0 = gh1 + gz1 @ FW1_T, gz0 in s_act
    wsoa_b2_gemm<96, 3, 96, 2>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), lane, a0, b0, c0, a1, b1, c1);
    {
        fvec2 d0_a = s_d0[wid][0  + lane];
        fvec2 d0_b = s_d0[wid][32 + lane];
        fvec2 d0_c = s_d0[wid][64 + lane];
        s_act[wid][0  + lane] = fvec2{a0 * d0_a.x, a1 * d0_a.y};
        s_act[wid][32 + lane] = fvec2{b0 * d0_b.x, b1 * d0_b.y};
        s_act[wid][64 + lane] = fvec2{c0 * d0_c.x, c1 * d0_c.y};
    }
    __syncwarp(0xffffffffu);

    // B0 -> write FIT_DESC64
    a0 = 0.0f; b0 = 0.0f; c0 = 0.0f;
    a1 = 0.0f; b1 = 0.0f; c1 = 0.0f;
    wsoa_b2_gemm<96, 2, 64, 2>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane, a0, b0, c0, a1, b1, c1);
    if (v0) { FIT_DESC64[ii0 * 64 + lane] = a0; FIT_DESC64[ii0 * 64 + 32 + lane] = b0; }
    if (v1) { FIT_DESC64[ii1 * 64 + lane] = a1; FIT_DESC64[ii1 * 64 + 32 + lane] = b1; }
}

// ---------------------------------------------------------------------------
// P2: Modified Shared-W Ping-Pong Middle-4-Layer K2_FIT_SMEMW
//     - FIT_SMEMW_M32_K24 (256T, 8 warps = 32 atoms/CTA, 30.8 KiB LMS, 16 barriers total!)
//     - FIT_SMEMW_M16_K32_HYBRID (128T, 4 warps = 16 atoms/CTA, 30.8 KiB LMS, 12 barriers total!)
//     Direct PK4 on W0/W0^T; lane-contiguous double-buffered PK4 LMS on W1/W2/W2^T/W1^T!
// ---------------------------------------------------------------------------
template <int WARPS, int K_TILE>
__device__ __forceinline__ void smemw_b4_gemm96(
    const fvec4* __restrict__ sa,
    const gvec4* __restrict__ W_pk4,
    fvec4 (*s_w)[(K_TILE / 4) * 96],
    int tid, int lane, int& wbuf,
    float& a0, float& b0, float& c0,
    float& a1, float& b1, float& c1,
    float& a2, float& b2, float& c2,
    float& a3, float& b3, float& c3
) {
    constexpr int R_TILE   = K_TILE / 4;
    constexpr int N_TILES  = 96 / K_TILE;
    constexpr int ELEMS    = R_TILE * 96;
    constexpr int NTHREADS = WARPS * 32;

    int cur = wbuf;
    for (int idx = tid; idx < ELEMS; idx += NTHREADS) {
        s_w[cur][idx] = W_pk4[idx];
    }
    __syncthreads();

    #pragma unroll 1
    for (int tile = 0; tile < N_TILES; ++tile) {
        int nxt = cur ^ 1;
        if (tile + 1 < N_TILES) {
            const gvec4* W_nxt = W_pk4 + (tile + 1) * ELEMS;
            for (int idx = tid; idx < ELEMS; idx += NTHREADS) {
                s_w[nxt][idx] = W_nxt[idx];
            }
        }
        const fvec4* sw_base = s_w[cur];
        const int k_tile_base = tile * K_TILE;
        #pragma unroll 2
        for (int r = 0; r < R_TILE; ++r) {
            const fvec4* sw = sw_base + r * 96;
            fvec4 q0 = sw[lane];
            fvec4 q1 = sw[32 + lane];
            fvec4 q2 = sw[64 + lane];
            int k = k_tile_base + r * 4;
            {
                fvec4 x0 = sa[k + 0];
                fvec4 x1 = sa[k + 1];
                a0 = fmaf(x0.x, q0.x, a0); b0 = fmaf(x0.x, q1.x, b0); c0 = fmaf(x0.x, q2.x, c0);
                a1 = fmaf(x0.y, q0.x, a1); b1 = fmaf(x0.y, q1.x, b1); c1 = fmaf(x0.y, q2.x, c1);
                a2 = fmaf(x0.z, q0.x, a2); b2 = fmaf(x0.z, q1.x, b2); c2 = fmaf(x0.z, q2.x, c2);
                a3 = fmaf(x0.w, q0.x, a3); b3 = fmaf(x0.w, q1.x, b3); c3 = fmaf(x0.w, q2.x, c3);

                a0 = fmaf(x1.x, q0.y, a0); b0 = fmaf(x1.x, q1.y, b0); c0 = fmaf(x1.x, q2.y, c0);
                a1 = fmaf(x1.y, q0.y, a1); b1 = fmaf(x1.y, q1.y, b1); c1 = fmaf(x1.y, q2.y, c1);
                a2 = fmaf(x1.z, q0.y, a2); b2 = fmaf(x1.z, q1.y, b2); c2 = fmaf(x1.z, q2.y, c2);
                a3 = fmaf(x1.w, q0.y, a3); b3 = fmaf(x1.w, q1.y, b3); c3 = fmaf(x1.w, q2.y, c3);
            }
            {
                fvec4 x2 = sa[k + 2];
                fvec4 x3 = sa[k + 3];
                a0 = fmaf(x2.x, q0.z, a0); b0 = fmaf(x2.x, q1.z, b0); c0 = fmaf(x2.x, q2.z, c0);
                a1 = fmaf(x2.y, q0.z, a1); b1 = fmaf(x2.y, q1.z, b1); c1 = fmaf(x2.y, q2.z, c1);
                a2 = fmaf(x2.z, q0.z, a2); b2 = fmaf(x2.z, q1.z, b2); c2 = fmaf(x2.z, q2.z, c2);
                a3 = fmaf(x2.w, q0.z, a3); b3 = fmaf(x2.w, q1.z, b3); c3 = fmaf(x2.w, q2.z, c3);

                a0 = fmaf(x3.x, q0.w, a0); b0 = fmaf(x3.x, q1.w, b0); c0 = fmaf(x3.x, q2.w, c0);
                a1 = fmaf(x3.y, q0.w, a1); b1 = fmaf(x3.y, q1.w, b1); c1 = fmaf(x3.y, q2.w, c1);
                a2 = fmaf(x3.z, q0.w, a2); b2 = fmaf(x3.z, q1.w, b2); c2 = fmaf(x3.z, q2.w, c2);
                a3 = fmaf(x3.w, q0.w, a3); b3 = fmaf(x3.w, q1.w, b3); c3 = fmaf(x3.w, q2.w, c3);
            }
        }
        if (tile + 1 < N_TILES) {
            __syncthreads();
            cur = nxt;
        }
    }
    wbuf = cur ^ 1;
}

template <int WARPS, int K_TILE, bool COMPUTE_ENERGY>
__device__ __forceinline__ void k2_fit_smemw_core(
    const int32_t* __restrict__ ATYPE,
    const uint64_t* __restrict__ DESC,
    float FB3_val, int N, int T_ACT
) {
    if constexpr (!COMPUTE_ENERGY) { (void)FB3_val; }
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int base_w = static_cast<int>(blockIdx.x) * (WARPS * 4) + wid * 4;

    __shared__ __align__(16) fvec4   s_act[WARPS][96];
    __shared__ __align__(16) fvec4   s_w[2][(K_TILE / 4) * 96];
    __shared__ __align__(16) int32_t s_ti[WARPS][4];

    if (lane < 4) {
        int ag = base_w + lane;
        int tr = (ag < N) ? ATYPE[ag] : 0;
        s_ti[wid][lane] = (static_cast<uint32_t>(tr) < static_cast<uint32_t>(T_ACT)) ? tr : 0;
    }
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ FIT_DESC64 = desc_ptr<gfloat*>(DESC, DESC_FIT_DESC64);
    gfloat* __restrict__ FIT_DS0    = desc_ptr<gfloat*>(DESC, DESC_FIT_DS0);
    gfloat* __restrict__ FIT_DS1    = desc_ptr<gfloat*>(DESC, DESC_FIT_DS1);

    const bool v0 = (base_w + 0 < N), v1 = (base_w + 1 < N), v2 = (base_w + 2 < N), v3 = (base_w + 3 < N);
    const int64_t r0 = v0 ? static_cast<int64_t>(base_w + 0) : 0;
    const int64_t r1 = v1 ? static_cast<int64_t>(base_w + 1) : 0;
    const int64_t r2 = v2 ? static_cast<int64_t>(base_w + 2) : 0;
    const int64_t r3 = v3 ? static_cast<int64_t>(base_w + 3) : 0;

    s_act[wid][0  + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + lane]      : 0.0f,
                                  v1 ? FIT_DESC64[r1 * 64 + lane]      : 0.0f,
                                  v2 ? FIT_DESC64[r2 * 64 + lane]      : 0.0f,
                                  v3 ? FIT_DESC64[r3 * 64 + lane]      : 0.0f};
    s_act[wid][32 + lane] = fvec4{v0 ? FIT_DESC64[r0 * 64 + 32 + lane] : 0.0f,
                                  v1 ? FIT_DESC64[r1 * 64 + 32 + lane] : 0.0f,
                                  v2 ? FIT_DESC64[r2 * 64 + 32 + lane] : 0.0f,
                                  v3 ? FIT_DESC64[r3 * 64 + 32 + lane] : 0.0f};
    __syncwarp(0xffffffffu);

    // F0: direct PK4 (0 CTA barriers)
    const gfloat* __restrict__ B0_TYPE = desc_ptr<const gfloat*>(DESC, DESC_B0_TYPE);
    const gfloat* bp0 = B0_TYPE + static_cast<int64_t>(s_ti[wid][0]) * 96;
    const gfloat* bp1 = B0_TYPE + static_cast<int64_t>(s_ti[wid][1]) * 96;
    const gfloat* bp2 = B0_TYPE + static_cast<int64_t>(s_ti[wid][2]) * 96;
    const gfloat* bp3 = B0_TYPE + static_cast<int64_t>(s_ti[wid][3]) * 96;
    float a0 = bp0[lane], b0 = bp0[32 + lane], c0 = bp0[64 + lane];
    float a1 = bp1[lane], b1 = bp1[32 + lane], c1 = bp1[64 + lane];
    float a2 = bp2[lane], b2 = bp2[32 + lane], c2 = bp2[64 + lane];
    float a3 = bp3[lane], b3 = bp3[32 + lane], c3 = bp3[64 + lane];
    wsoa_b4_gemm<62, 3, 96, 1>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_PK4), lane,
                               a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        fvec4 ds_a, ds_b, ds_c;
        s_act[wid][0  + lane] = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        s_act[wid][32 + lane] = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        s_act[wid][64 + lane] = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        if (v0) { gfloat* p = FIT_DS0 + r0 * 96; p[lane] = ds_a.x; p[32 + lane] = ds_b.x; p[64 + lane] = ds_c.x; }
        if (v1) { gfloat* p = FIT_DS0 + r1 * 96; p[lane] = ds_a.y; p[32 + lane] = ds_b.y; p[64 + lane] = ds_c.y; }
        if (v2) { gfloat* p = FIT_DS0 + r2 * 96; p[lane] = ds_a.z; p[32 + lane] = ds_b.z; p[64 + lane] = ds_c.z; }
        if (v3) { gfloat* p = FIT_DS0 + r3 * 96; p[lane] = ds_a.w; p[32 + lane] = ds_b.w; p[64 + lane] = ds_c.w; }
    }
    __syncwarp(0xffffffffu);

    int wbuf = 0;

    // F1 + residual: shared-W ping-pong
    {
        const gfloat* FB1 = desc_ptr<const gfloat*>(DESC, DESC_FB1);
        float fb_a = FB1[lane], fb_b = FB1[32 + lane], fb_c = FB1[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        smemw_b4_gemm96<WARPS, K_TILE>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_PK4), s_w, tid, lane, wbuf,
                                       a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        fvec4 h0_a = s_act[wid][0  + lane], ds_a;
        fvec4 h0_b = s_act[wid][32 + lane], ds_b;
        fvec4 h0_c = s_act[wid][64 + lane], ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{s_a.x + h0_a.x, s_a.y + h0_a.y, s_a.z + h0_a.z, s_a.w + h0_a.w};
        s_act[wid][32 + lane] = fvec4{s_b.x + h0_b.x, s_b.y + h0_b.y, s_b.z + h0_b.z, s_b.w + h0_b.w};
        s_act[wid][64 + lane] = fvec4{s_c.x + h0_c.x, s_c.y + h0_c.y, s_c.z + h0_c.z, s_c.w + h0_c.w};
        if (v0) { gfloat* p = FIT_DS1 + r0 * 96; p[lane] = ds_a.x; p[32 + lane] = ds_b.x; p[64 + lane] = ds_c.x; }
        if (v1) { gfloat* p = FIT_DS1 + r1 * 96; p[lane] = ds_a.y; p[32 + lane] = ds_b.y; p[64 + lane] = ds_c.y; }
        if (v2) { gfloat* p = FIT_DS1 + r2 * 96; p[lane] = ds_a.z; p[32 + lane] = ds_b.z; p[64 + lane] = ds_c.z; }
        if (v3) { gfloat* p = FIT_DS1 + r3 * 96; p[lane] = ds_a.w; p[32 + lane] = ds_b.w; p[64 + lane] = ds_c.w; }
    }
    __syncwarp(0xffffffffu);

    // F2 + optional FP64 energy + gz2: shared-W ping-pong
    {
        const gfloat* FB2 = desc_ptr<const gfloat*>(DESC, DESC_FB2);
        const gfloat* FW3 = desc_ptr<const gfloat*>(DESC, DESC_FW3);
        float fb_a = FB2[lane], fb_b = FB2[32 + lane], fb_c = FB2[64 + lane];
        a0 = fb_a; b0 = fb_b; c0 = fb_c;
        a1 = fb_a; b1 = fb_b; c1 = fb_c;
        a2 = fb_a; b2 = fb_b; c2 = fb_c;
        a3 = fb_a; b3 = fb_b; c3 = fb_c;
        smemw_b4_gemm96<WARPS, K_TILE>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_PK4), s_w, tid, lane, wbuf,
                                       a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
        float w3_a = FW3[lane], w3_b = FW3[32 + lane], w3_c = FW3[64 + lane];
        fvec4 h1_a = COMPUTE_ENERGY ? s_act[wid][0  + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_b = COMPUTE_ENERGY ? s_act[wid][32 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 h1_c = COMPUTE_ENERGY ? s_act[wid][64 + lane] : fvec4{0.0f, 0.0f, 0.0f, 0.0f};
        fvec4 ds_a, ds_b, ds_c;
        fvec4 s_a = silu_v4(fvec4{a0, a1, a2, a3}, ds_a);
        fvec4 s_b = silu_v4(fvec4{b0, b1, b2, b3}, ds_b);
        fvec4 s_c = silu_v4(fvec4{c0, c1, c2, c3}, ds_c);
        s_act[wid][0  + lane] = fvec4{w3_a * ds_a.x, w3_a * ds_a.y, w3_a * ds_a.z, w3_a * ds_a.w};
        s_act[wid][32 + lane] = fvec4{w3_b * ds_b.x, w3_b * ds_b.y, w3_b * ds_b.z, w3_b * ds_b.w};
        s_act[wid][64 + lane] = fvec4{w3_c * ds_c.x, w3_c * ds_c.y, w3_c * ds_c.z, w3_c * ds_c.w};
        if constexpr (COMPUTE_ENERGY) {
            const gdouble* OUT_BIAS = desc_ptr<const gdouble*>(DESC, DESC_OUT_BIAS);
            gdouble* ATOM_E         = desc_ptr<gdouble*>(DESC, DESC_ATOM_E);
            double e0 = energy_96(s_a.x + h1_a.x, s_b.x + h1_b.x, s_c.x + h1_c.x, w3_a, w3_b, w3_c);
            if (lane == 0 && v0) ATOM_E[r0] = e0 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][0]];
            __syncwarp(0xffffffffu);
            double e1 = energy_96(s_a.y + h1_a.y, s_b.y + h1_b.y, s_c.y + h1_c.y, w3_a, w3_b, w3_c);
            if (lane == 0 && v1) ATOM_E[r1] = e1 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][1]];
            __syncwarp(0xffffffffu);
            double e2 = energy_96(s_a.z + h1_a.z, s_b.z + h1_b.z, s_c.z + h1_c.z, w3_a, w3_b, w3_c);
            if (lane == 0 && v2) ATOM_E[r2] = e2 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][2]];
            __syncwarp(0xffffffffu);
            double e3 = energy_96(s_a.w + h1_a.w, s_b.w + h1_b.w, s_c.w + h1_c.w, w3_a, w3_b, w3_c);
            if (lane == 0 && v3) ATOM_E[r3] = e3 + static_cast<double>(FB3_val) + OUT_BIAS[s_ti[wid][3]];
            __syncwarp(0xffffffffu);
        }
        a0 = w3_a; b0 = w3_b; c0 = w3_c;
        a1 = w3_a; b1 = w3_b; c1 = w3_c;
        a2 = w3_a; b2 = w3_b; c2 = w3_c;
        a3 = w3_a; b3 = w3_b; c3 = w3_c;
    }
    __syncwarp(0xffffffffu);

    // B2: shared-W ping-pong
    smemw_b4_gemm96<WARPS, K_TILE>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW2_T_PK4), s_w, tid, lane, wbuf,
                                   a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        const gfloat* p0 = FIT_DS1 + r0 * 96; const gfloat* p1 = FIT_DS1 + r1 * 96;
        const gfloat* p2 = FIT_DS1 + r2 * 96; const gfloat* p3 = FIT_DS1 + r3 * 96;
        s_act[wid][0  + lane] = fvec4{v0 ? a0 * p0[lane]      : 0.0f, v1 ? a1 * p1[lane]      : 0.0f, v2 ? a2 * p2[lane]      : 0.0f, v3 ? a3 * p3[lane]      : 0.0f};
        s_act[wid][32 + lane] = fvec4{v0 ? b0 * p0[32 + lane] : 0.0f, v1 ? b1 * p1[32 + lane] : 0.0f, v2 ? b2 * p2[32 + lane] : 0.0f, v3 ? b3 * p3[32 + lane] : 0.0f};
        s_act[wid][64 + lane] = fvec4{v0 ? c0 * p0[64 + lane] : 0.0f, v1 ? c1 * p1[64 + lane] : 0.0f, v2 ? c2 * p2[64 + lane] : 0.0f, v3 ? c3 * p3[64 + lane] : 0.0f};
    }
    __syncwarp(0xffffffffu);

    // B1: shared-W ping-pong
    smemw_b4_gemm96<WARPS, K_TILE>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW1_T_PK4), s_w, tid, lane, wbuf,
                                   a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    {
        const gfloat* p0 = FIT_DS0 + r0 * 96; const gfloat* p1 = FIT_DS0 + r1 * 96;
        const gfloat* p2 = FIT_DS0 + r2 * 96; const gfloat* p3 = FIT_DS0 + r3 * 96;
        s_act[wid][0  + lane] = fvec4{v0 ? a0 * p0[lane]      : 0.0f, v1 ? a1 * p1[lane]      : 0.0f, v2 ? a2 * p2[lane]      : 0.0f, v3 ? a3 * p3[lane]      : 0.0f};
        s_act[wid][32 + lane] = fvec4{v0 ? b0 * p0[32 + lane] : 0.0f, v1 ? b1 * p1[32 + lane] : 0.0f, v2 ? b2 * p2[32 + lane] : 0.0f, v3 ? b3 * p3[32 + lane] : 0.0f};
        s_act[wid][64 + lane] = fvec4{v0 ? c0 * p0[64 + lane] : 0.0f, v1 ? c1 * p1[64 + lane] : 0.0f, v2 ? c2 * p2[64 + lane] : 0.0f, v3 ? c3 * p3[64 + lane] : 0.0f};
    }
    __syncwarp(0xffffffffu);

    // B0: direct PK4 (0 CTA barriers) -> write FIT_DESC64
    a0 = 0.0f; b0 = 0.0f; c0 = 0.0f;
    a1 = 0.0f; b1 = 0.0f; c1 = 0.0f;
    a2 = 0.0f; b2 = 0.0f; c2 = 0.0f;
    a3 = 0.0f; b3 = 0.0f; c3 = 0.0f;
    wsoa_b4_gemm<96, 2, 64, 1>(s_act[wid], desc_ptr<const gvec4*>(DESC, DESC_FW0_T64_PK4), lane,
                               a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3);
    if (v0) { FIT_DESC64[r0 * 64 + lane] = a0; FIT_DESC64[r0 * 64 + 32 + lane] = b0; }
    if (v1) { FIT_DESC64[r1 * 64 + lane] = a1; FIT_DESC64[r1 * 64 + 32 + lane] = b1; }
    if (v2) { FIT_DESC64[r2 * 64 + lane] = a2; FIT_DESC64[r2 * 64 + 32 + lane] = b2; }
    if (v3) { FIT_DESC64[r3 * 64 + lane] = a3; FIT_DESC64[r3 * 64 + 32 + lane] = b3; }
}

}  // namespace

// Round-3 (:v5-rc3, ABI 2615) DESC-Backed Readout Companions + K2_WARP_SOA + ASTAT_V2 Entrypoints (36 B exact K2 schema)
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 12
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_ro_fwd_desc_b128(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    (void)ATYPE; (void)FB3_val; (void)T_ACT;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) float s_df[4][64];
    __shared__ __align__(16) float s_ro[4][112];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();

    const int i = static_cast<int>(blockIdx.x) * 4 + wid;
    if (i >= N) return;
    const int64_t i64 = static_cast<int64_t>(i);
    const gfloat* __restrict__ RED        = desc_ptr<const gfloat*>(DESC, DESC_RED);
    gvec4*        __restrict__ FIT_DESC64 = desc_ptr<gvec4*>(DESC, DESC_FIT_DESC64);
    gvec4*        __restrict__ FIT_RO     = desc_ptr<gvec4*>(DESC, DESC_FIT_RO);
    float* ro = s_ro[wid];
    k2_readout_fwd_wave32<true>(
        RED + i64 * 48, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
        s_df[wid], ro + 0, ro + 88, ro + 32, ro + 96, ro + 64
    );
    if (lane >= 30) s_df[wid][32 + lane] = 0.0f;
    if (lane < 4)   ro[108 + lane] = 0.0f;
    __syncwarp(0xffffffffu);

    if (lane < 16) FIT_DESC64[i64 * 16 + lane] = reinterpret_cast<const fvec4*>(s_df[wid])[lane];
    if (lane < 28) FIT_RO[i64 * 28 + lane]     = reinterpret_cast<const fvec4*>(ro)[lane];
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_ro_bwd_desc_b128(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    (void)ATYPE; (void)FB3_val; (void)MEAN_DIV0; (void)MEAN_DIVP; (void)T_ACT;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_a1[16], s_a2[16], s_wp2[8];
    __shared__ __align__(16) float s_gd[4][64];
    __shared__ __align__(16) float s_ro[4][112];
    __shared__ __align__(16) float s_act[4][88];

    const gfloat* __restrict__ A1  = desc_ptr<const gfloat*>(DESC, DESC_A1);
    const gfloat* __restrict__ A2  = desc_ptr<const gfloat*>(DESC, DESC_A2);
    const gfloat* __restrict__ WP2 = desc_ptr<const gfloat*>(DESC, DESC_WP2);
    if (tid < 16)      s_a1[tid] = A1[tid];
    else if (tid < 32) s_a2[tid - 16] = A2[tid - 16];
    else if (tid < 40) s_wp2[tid - 32] = WP2[tid - 32];
    __syncthreads();

    const int i = static_cast<int>(blockIdx.x) * 4 + wid;
    if (i >= N) return;
    const int64_t i64 = static_cast<int64_t>(i);
    const gvec4* __restrict__ FIT_DESC64 = desc_ptr<const gvec4*>(DESC, DESC_FIT_DESC64);
    const gvec4* __restrict__ FIT_RO     = desc_ptr<const gvec4*>(DESC, DESC_FIT_RO);
    float* ro = s_ro[wid];

    if (lane < 16) reinterpret_cast<fvec4*>(s_gd[wid])[lane] = FIT_DESC64[i64 * 16 + lane];
    if (lane < 28) reinterpret_cast<fvec4*>(ro)[lane]        = FIT_RO[i64 * 28 + lane];
    __syncwarp(0xffffffffu);

    gfloat* __restrict__ G_RED = desc_ptr<gfloat*>(DESC, DESC_G_RED);
    k2_readout_bwd_wave32<true>(
        s_gd[wid], s_a1, s_a2, s_wp2, ro + 0, ro + 88, ro + 32, ro + 96, ro + 64,
        s_act[wid], G_RED + i64 * 48, lane, true
    );
}

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_wsoa_b2_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b2_core<false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_wsoa_b2_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b2_core<true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_wsoa_b4_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b4_core<false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_wsoa_b4_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b4_core<true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b4_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_core<false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b4_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_core<true>(ATYPE, DESC, FB3_val, N, T_ACT); }
#endif

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 13
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b8_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b8_core<false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b8_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b8_core<true>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96) void dpa4c_k2_astat8_v2_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_astat8_v2_core<false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(96) void dpa4c_k2_astat8_v2_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_astat8_v2_core<true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(192) void dpa4c_k2_fit_astat16_v2_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_astat16_v2_core<false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(192) void dpa4c_k2_fit_astat16_v2_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_astat16_v2_core<true>(ATYPE, DESC, FB3_val, N, T_ACT); }

// Round-3 (:v5-rc3, ABI 2615) P1b Compacted K1_OPT Entrypoints — 72 B (non-rev) & 80 B (rev_slot)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_opt_x4_b128(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_opt_x4_core<false>(X, ATYPE, NBR, CNT, nullptr, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_opt_rev_x4_b128(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const int32_t* __restrict__ REV_SLOT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_opt_x4_core<true>(X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG, N, T_ACT, CAP, NS); }

// Round-3 (:v5-rc3, ABI 2615) P1 Atomic-Free K3_LOCAL (56 B) + K4_TRANSPOSE (24 B / 140 B) Entrypoints
extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_local_x4_v0_b128(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG_UNUSED, int N, int T_ACT, int CAP, int NS
) { (void)FLAG_UNUSED; k3_local_x4_core<false>(X_IN, ATYPE, SHIFTS, DESC, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_local_x4_v1_b128(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG_UNUSED, int N, int T_ACT, int CAP, int NS
) { (void)FLAG_UNUSED; k3_local_x4_core<true>(X_IN, ATYPE, SHIFTS, DESC, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k4_trans_efv_b128(
    const uint64_t* __restrict__ DESC, double* __restrict__ FORCE_OUT, int N, int CAP
) {
    k4_trans_core<false, false>(
        nullptr, DESC, FORCE_OUT, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, N, CAP, 0, 0, 0
    );
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_k4_trans_baoab_f0_b128(
    const double* __restrict__ X_IN, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int CAP,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    k4_trans_core<true, false>(
        X_IN, DESC, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, N, CAP, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS
    );
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_k4_trans_baoab_f1_b128(
    const double* __restrict__ X_IN, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int CAP,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    k4_trans_core<true, true>(
        X_IN, DESC, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, N, CAP, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS
    );
}
#endif

// Wave 9 Track B2 Non-Atomic K3_OPT Entrypoints — EFV: 56 B, BAOAB: 164 B
#define DPA4C_DEFINE_K3_OPT_EFV_ENTRY(NAME, ATOMS_CTA, W_ATOM, DO_V)               \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,            \
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,          \
    double* __restrict__ FORCE_OUT, int N, int T_ACT, int CAP, int NS              \
) {                                                                                \
    k3_opt_core<ATOMS_CTA, W_ATOM, DO_V, false, false>(                            \
        X_IN, ATYPE, SHIFTS, DESC, FORCE_OUT,                                      \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,             \
        nullptr, nullptr, nullptr, nullptr, nullptr,                               \
        N, T_ACT, CAP, NS, 0, 0, 0                                                 \
    );                                                                             \
}

#define DPA4C_DEFINE_K3_OPT_BAOAB_ENTRY(NAME, ATOMS_CTA, W_ATOM, IS_FIN)           \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,            \
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,          \
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,                    \
    const double* __restrict__ X_REF, double* __restrict__ VEL,                    \
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,          \
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,        \
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,              \
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,          \
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,                 \
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS                   \
) {                                                                                \
    k3_opt_core<ATOMS_CTA, W_ATOM, false, true, IS_FIN>(                           \
        X_IN, ATYPE, SHIFTS, DESC, FORCE_OUT, X_OUT, X_REF, VEL,                   \
        MASS, INV_MASS, SQRT_INVM, PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP,     \
        FLAG, N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS              \
    );                                                                             \
}

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 14
DPA4C_DEFINE_K3_OPT_EFV_ENTRY(dpa4c_k3_opt_x4_efv_v0_b128,     4, 1, false)
DPA4C_DEFINE_K3_OPT_EFV_ENTRY(dpa4c_k3_opt_x4_efv_v1_b128,     4, 1, true)
DPA4C_DEFINE_K3_OPT_BAOAB_ENTRY(dpa4c_k3_opt_x4_baoab_f0_b128, 4, 1, false)
DPA4C_DEFINE_K3_OPT_BAOAB_ENTRY(dpa4c_k3_opt_x4_baoab_f1_b128, 4, 1, true)

DPA4C_DEFINE_K3_OPT_EFV_ENTRY(dpa4c_k3_opt_x2w2_efv_v0_b128,     2, 2, false)
DPA4C_DEFINE_K3_OPT_EFV_ENTRY(dpa4c_k3_opt_x2w2_efv_v1_b128,     2, 2, true)
DPA4C_DEFINE_K3_OPT_BAOAB_ENTRY(dpa4c_k3_opt_x2w2_baoab_f0_b128, 2, 2, false)
DPA4C_DEFINE_K3_OPT_BAOAB_ENTRY(dpa4c_k3_opt_x2w2_baoab_f1_b128, 2, 2, true)
#undef DPA4C_DEFINE_K3_OPT_EFV_ENTRY
#undef DPA4C_DEFINE_K3_OPT_BAOAB_ENTRY

// ===========================================================================
// Round-4 (:v5-rc4, ABI 2616) Entrypoints (20 new kernels -> 208 total!)
// ===========================================================================
// 1. Fast K1_X4_REV (80 B) & K1_X4_REV_RO (88 B) — lean K1_x4 base + rev_slot + optional fused RO_FWD
extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_x4_rev_b128(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const int32_t* __restrict__ REV_SLOT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_x4_rev_core<false, false>(X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG, 0.0f, 0.0f, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_x4_rev_chk_b128(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const int32_t* __restrict__ REV_SLOT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, int N, int T_ACT, int CAP, int NS
) { k1_x4_rev_core<false, true>(X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG, 0.0f, 0.0f, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_x4_rev_ro_b128(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const int32_t* __restrict__ REV_SLOT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS
) { k1_x4_rev_core<true, false>(X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k1_x4_rev_ro_chk_b128(
    const double* __restrict__ X, const int32_t* __restrict__ ATYPE,
    const int32_t* __restrict__ NBR, const int32_t* __restrict__ CNT,
    const int32_t* __restrict__ REV_SLOT,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ ERR_FLAG, float MEAN_DIV0, float MEAN_DIVP,
    int N, int T_ACT, int CAP, int NS
) { k1_x4_rev_core<true, true>(X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG, MEAN_DIV0, MEAN_DIVP, N, T_ACT, CAP, NS); }

// 2. Fused RO_BWD -> K3_LOCAL_RO (56 B exact K3_LOCAL schema)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_local_ro_x4_v0_b128(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG_UNUSED, int N, int T_ACT, int CAP, int NS
) { (void)FLAG_UNUSED; k3_local_x4_core<false, true>(X_IN, ATYPE, SHIFTS, DESC, N, T_ACT, CAP, NS); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k3_local_ro_x4_v1_b128(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    int32_t* __restrict__ FLAG_UNUSED, int N, int T_ACT, int CAP, int NS
) { (void)FLAG_UNUSED; k3_local_x4_core<true, true>(X_IN, ATYPE, SHIFTS, DESC, N, T_ACT, CAP, NS); }

// 3. Round-4 K2 Entrypoints (36 B exact K2 schema)
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b4_u1_dslms_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_dslms_core<1, false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b4_u1_dslms_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_dslms_core<1, true>(ATYPE, DESC, FB3_val, N, T_ACT); }
#endif

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 15
extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b4_u2_dslms_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_dslms_core<2, false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_wsoa_b4_u2_dslms_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_dslms_core<2, true>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_wsoa_b2_u4_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b2_core<false, 4>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_wsoa_b2_u4_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b2_core<true, 4>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_wsoa_b1_ilp2_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b1_ilp2_core<false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_wsoa_b1_ilp2_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { k2_wsoa_b1_ilp2_core<true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_fit_wsoa_b2_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b2_core<false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_fit_wsoa_b2_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b2_core<true>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(256) void dpa4c_k2_fit_smemw_m32_k24_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_smemw_core<8, 24, false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(256) void dpa4c_k2_fit_smemw_m32_k24_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_smemw_core<8, 24, true>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_smemw_m16_k32_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_smemw_core<4, 32, false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(128) void dpa4c_k2_fit_smemw_m16_k32_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_smemw_core<4, 32, true>(ATYPE, DESC, FB3_val, N, T_ACT); }

// 4. Round-5 (ABI 2617) 1-Thread-Per-Atom SIMT Readout + FIT_WSOA_B8/B4_64T Entrypoints (36 B exact K2 schema)
extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_ro_fwd_simt_b64(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)ATYPE; (void)FB3_val; (void)T_ACT; k2_ro_fwd_simt_b64_core(DESC, MEAN_DIV0, MEAN_DIVP, N); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_ro_bwd_simt_b64(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)ATYPE; (void)FB3_val; (void)MEAN_DIV0; (void)MEAN_DIVP; (void)T_ACT; k2_ro_bwd_simt_b64_core(DESC, N); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_fit_wsoa_b8_dslms_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b8_dslms_core<false>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_fit_wsoa_b8_dslms_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b8_dslms_core<true>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_fit_wsoa_b4_64t_dslms_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_dslms_core<1, false, 2>(ATYPE, DESC, FB3_val, N, T_ACT); }

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_fit_wsoa_b4_64t_dslms_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) { (void)MEAN_DIV0; (void)MEAN_DIVP; k2_fit_wsoa_b4_dslms_core<1, true, 2>(ATYPE, DESC, FB3_val, N, T_ACT); }
#endif

// ===========================================================================
// :v6 (ABI 2618) fused eight-atom K2 and direct four-atom K3
// ===========================================================================
namespace v6_prod {

__device__ __forceinline__ int clamp_type(int raw_t, int T_ACT) {
    return (static_cast<uint32_t>(raw_t) < static_cast<uint32_t>(T_ACT)) ? raw_t : 0;
}

struct alignas(16) ROWeights {
    float a[32], wp2[8];

    // RO8 passes a lane index per warp. C3W stages one copy per block.
    __device__ __forceinline__ void load(const uint64_t* D, int lane) {
        if (lane < 16) {
            a[lane] = desc_ptr<const gfloat*>(D, DESC_A1)[lane];
            a[16 + lane] = desc_ptr<const gfloat*>(D, DESC_A2)[lane];
        }
        if (lane < 8) wp2[lane] = desc_ptr<const gfloat*>(D, DESC_WP2)[lane];
    }
};

struct alignas(16) ROStateFull {
    static constexpr bool cache_normalized = true;
    float normalized[40], transformed[32], pq[16], inv_div[2], pad[2];
};

struct alignas(16) ROStateCompact {
    static constexpr bool cache_normalized = false;
    float transformed[32], pq[16], inv_div[2], pad[2];

    // Three aligned 8-byte gaps hold the C3W energy partials until the CTA sums them.
    __device__ __forceinline__ float* partial_slot(int warp) {
        return warp == 2 ? pad : pq + 8*warp + 6;
    }

    __device__ __forceinline__ void store_partial(int warp, double value) {
        __builtin_memcpy(partial_slot(warp), &value, sizeof(value));
    }

    __device__ __forceinline__ double load_partial(int warp) {
        double value;
        __builtin_memcpy(&value, partial_slot(warp), sizeof(value));
        return value;
    }
};

static_assert(sizeof(ROWeights) == 160, "staged readout weights");
static_assert(sizeof(ROStateFull) == 368 && sizeof(ROStateCompact) == 208, "readout states");

constexpr float rt2 = 1.4142135623730951f, rt3 = 1.7320508075688772f;
constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
constexpr float c112 = -0.4472135954999579f, c112_s2 = -0.6324555320336759f;
constexpr float c1 = 0.23904572186687872f, c2 = 0.20701966780270625f;

struct XYZ { float x, y, z; };
static_assert(sizeof(XYZ) == 12 && alignof(XYZ) == 4, "scalar readout scratch");

// pq stores (p0,p1,p2,pad,p3,p4,pad,pad) per radial channel so both pairs
// (p0,p1) at +0 and (p3,p4) at +16 are 8B-aligned and r=0,1 are 32B apart.
__device__ __forceinline__ XYZ q_times_v(const float* p, XYZ v) {
    float xy = p[0] * inv_s2, yz = p[1] * inv_s2, xz = p[4] * inv_s2;
    float xx = -p[2] * inv_s6 + p[5] * inv_s2;
    float yy = -p[2] * inv_s6 - p[5] * inv_s2;
    float zz = 2.0f * p[2] * inv_s6;
    return {xx*v.x + xy*v.y + xz*v.z, xy*v.x + yy*v.y + yz*v.z,
            xz*v.x + yz*v.y + zz*v.z};
}

__device__ __forceinline__ XYZ column(const float* v, int c) {
    return {v[c], v[4+c], v[8+c]};
}

__device__ __forceinline__ float dot3(XYZ a, XYZ b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

// Four lanes evaluate ppp, ppq, qqp and qqq. Swap p and q for lanes 2 and 3.
__device__ __forceinline__ float cubic(const float* p, const float* q, bool mixed) {
    float s = p[0]*p[0] + p[5]*p[5] - 0.5f*(p[1]*p[1] + p[4]*p[4]);
    float t = p[1]*p[1] - p[4]*p[4];
    if (!mixed)
        return c1*(3.0f*s*p[2] - p[2]*p[2]*p[2]) + c2*(3.0f*t*p[5] - 6.0f*p[0]*p[1]*p[4]);
    float u = p[0]*q[0] + p[5]*q[5] - 0.5f*(p[1]*q[1] + p[4]*q[4]);
    float v = p[1]*q[1] - p[4]*q[4];
    return rt3 * (c1*(s*q[2] + 2.0f*u*p[2] - p[2]*p[2]*q[2])
                + c2*(t*q[5] + 2.0f*v*p[5] - 2.0f*(p[0]*(p[1]*q[4] + p[4]*q[1]) + q[0]*p[1]*p[4])));
}

// Each feature is a float4 with one atom per eight-lane group.
template<int STRIDE> struct Features {
    float* data;
    __device__ __forceinline__ float& operator[](int k) const { return data[STRIDE*k]; }
};

template<typename State>
__device__ __forceinline__ void ro_fwd(
    const ROWeights& row_w, const gfloat* red, State& state, Features<4> f,
    float mean0, float meanp, int lane
) {
    const int ch = lane & 7, row = 4*ch;
    float* v = state.transformed;
    float* pq = state.pq;
    {
        float d0 = sqrtf(red[40] + 0.25f), dp = sqrtf(red[41] + 0.25f);
        float inv0 = 1.0f/d0, invp = 1.0f/dp;
        const float scalar = red[32+ch]*inv0;
        f[ch] = scalar;
        if constexpr (State::cache_normalized) state.normalized[32+ch] = scalar;
        if (ch == 0) {
            state.inv_div[0] = inv0;
            state.inv_div[1] = invp;
            f[60] = d0 - mean0;
            f[61] = dp - meanp;
            f[62] = f[63] = 0.0f;
        }
        const float* ap = row_w.a + (ch < 3 ? 0 : 16);
        float m[4], t[4];
        #pragma unroll
        for (int k=0; k<4; ++k) {
            m[k] = red[row+k]*invp;
            if constexpr (State::cache_normalized) state.normalized[row+k] = m[k];
        }
        #pragma unroll
        for (int c=0; c<4; ++c)
            v[row+c] = t[c] = m[0]*ap[c] + m[1]*ap[4+c] + m[2]*ap[8+c] + m[3]*ap[12+c];
        if (ch >= 3) {
            const float* wp = row_w.wp2;
            int m = ch - 3;
            int slot = (m >= 3) ? (m + 1) : m;
            #pragma unroll
            for (int r=0; r<2; ++r)
                pq[8*r+slot] = t[0]*wp[r] + t[1]*wp[r+2] + t[2]*wp[r+4] + t[3]*wp[r+6];
        }
    }
    __syncwarp(0xffffffffu);
    {
        #pragma unroll
        for (int idx=ch; idx<10; idx+=8) {
            int a,b;
            tri4_unpack(idx,a,b);
            float scale = a == b ? 1.0f : rt2;
            f[8+idx] = dot3(column(v,a),column(v,b))*scale;
            float gram = 0.0f;
            #pragma unroll
            for (int l=3; l<8; ++l) gram += v[4*l+a]*v[4*l+b];
            f[18+idx] = gram*scale;
        }
        int r = ch >> 2, b = ch & 3;
        XYZ u = q_times_v(pq + 8*r, column(v,b));
        f[52+ch] = dot3(u,u);
        #pragma unroll
        for (int a=0; a<4; ++a)
            if (a <= b) f[28+2*tri4_pack_ordered(a,b)+r] = dot3(column(v,a),u)*(a==b ? c112 : c112_s2);
        if (ch < 4)
            f[48+ch] = cubic(pq + (ch>=2 ? 8 : 0), pq + (ch>=2 ? 0 : 8), ch==1 || ch==2);
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void cubic_grad(
    int comp, const float* spq, float& pp, float& pq, float& qq
) {
    float p0 = spq[0], p1 = spq[1], p2 = spq[2], p3 = spq[4], p4 = spq[5];
    float q0 = spq[8], q1 = spq[9], q2 = spq[10], q3 = spq[12], q4 = spq[13];

    pp = pq = qq = 0.0f;
    if (comp == 0) {
        pp = 2.0f * (c1 * p0 * p2 - c2 * p1 * p3);
        pq = c1 * (p0 * q2 + q0 * p2) - c2 * (p1 * q3 + p3 * q1);
        qq = 2.0f * (c1 * q0 * q2 - c2 * q1 * q3);
    } else if (comp == 1) {
        pp = -c1 * p1 * p2 + 2.0f * c2 * (p1 * p4 - p0 * p3);
        pq = -0.5f * c1 * (p1 * q2 + q1 * p2) + c2 * (p1 * q4 + q1 * p4 - p0 * q3 - q0 * p3);
        qq = -c1 * q1 * q2 + 2.0f * c2 * (q1 * q4 - q0 * q3);
    } else if (comp == 2) {
        pp = c1 * (p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3) - p2 * p2);
        pq = c1 * (p0 * q0 + p4 * q4 - 0.5f * (p1 * q1 + p3 * q3) - p2 * q2);
        qq = c1 * (q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3) - q2 * q2);
    } else if (comp == 3) {
        pp = -c1 * p3 * p2 - 2.0f * c2 * (p3 * p4 + p0 * p1);
        pq = -0.5f * c1 * (p3 * q2 + q3 * p2) + c2 * (-p3 * q4 - q3 * p4 - p0 * q1 - q0 * p1);
        qq = -c1 * q3 * q2 - 2.0f * c2 * (q3 * q4 + q0 * q1);
    } else {
        pp = 2.0f * c1 * p4 * p2 + c2 * (p1 * p1 - p3 * p3);
        pq = c1 * (p4 * q2 + q4 * p2) + c2 * (p1 * q1 - p3 * q3);
        qq = 2.0f * c1 * q4 * q2 + c2 * (q1 * q1 - q3 * q3);
    }
}

__device__ __forceinline__ float q_grad(int m, XYZ g, XYZ v) {
    if (m == 0) return (g.x*v.y + g.y*v.x)*inv_s2;
    if (m == 1) return (g.y*v.z + g.z*v.y)*inv_s2;
    if (m == 2) return (-g.x*v.x - g.y*v.y + 2.0f*g.z*v.z)*inv_s6;
    if (m == 3) return (g.x*v.z + g.z*v.x)*inv_s2;
    return (g.x*v.x - g.y*v.y)*inv_s2;
}

template<typename State>
__device__ __forceinline__ void ro_bwd(
    const uint64_t* D, const ROWeights& row_w, int i, int lane, int N,
    const State& state, Features<4> g, XYZ* tmp
) {
    int ch = lane & 7, c = ch & 3, r = ch >> 2;
    const float* v = state.transformed;
    const float* pq = state.pq;
    // Each atom owns 24 triples for U, dU and Q*dU.
    {
        XYZ u = q_times_v(pq+8*r, column(v,c));
        float w = 2.0f*g[52+ch];
        XYZ du{w*u.x, w*u.y, w*u.z};
        #pragma unroll
        for (int a=0; a<4; ++a) {
            if (a <= c) {
                float k = g[28+2*tri4_pack_ordered(a,c)+r]*(a==c ? c112 : c112_s2);
                du.x += k*v[a]; du.y += k*v[4+a]; du.z += k*v[8+a];
            }
        }
        tmp[ch] = u;
        tmp[8+ch] = du;
        tmp[16+ch] = q_times_v(pq+8*r,du);
    }
    __syncwarp(0xffffffffu);
    float vt_grad[4] = {};
    {
        if (ch >= 3) {
            float pp, mix, qq;
            cubic_grad(ch-3,pq,pp,mix,qq);
            float gp = 0.0f, gq = 0.0f;
            #pragma unroll
            for (int b=0; b<4; ++b) {
                XYZ vb = column(v,b);
                gp += q_grad(ch-3,tmp[8+b],vb);
                gq += q_grad(ch-3,tmp[12+b],vb);
            }
            gp += 3.0f*g[48]*pp + 2.0f*(g[49]*rt3)*mix + (g[50]*rt3)*qq;
            gq += (g[49]*rt3)*pp + 2.0f*(g[50]*rt3)*mix + 3.0f*g[51]*qq;
            const float* wp = row_w.wp2;
            #pragma unroll
            for (int a=0; a<4; ++a) vt_grad[a] = gp*wp[2*a] + gq*wp[2*a+1];
        }
        #pragma unroll
        for (int a=0; a<4; ++a) {
            #pragma unroll
            for (int b=0; b<4; ++b) {
                float w = (a==b ? 2.0f : rt2)*g[(ch<3 ? 8 : 18)+tri4_pack_sym(a,b)];
                vt_grad[a] += w*v[4*ch+b];
            }
        }
        if (ch < 3) {
            const float* x = reinterpret_cast<const float*>(tmp)+ch;
            #pragma unroll
            for (int a=0; a<4; ++a) {
                #pragma unroll
                for (int b=a; b<4; ++b) {
                    int k = 28+2*tri4_pack_ordered(a,b);
                    float scale = a==b ? c112 : c112_s2;
                    vt_grad[a] += g[k]*scale*x[3*b];
                    vt_grad[a] += g[k+1]*scale*x[3*(b+4)];
                }
                vt_grad[a] += x[3*(16+a)] + x[3*(20+a)];
            }
        }
    }
    const float* ap = row_w.a + (ch < 3 ? 0 : 16);
    float inv0 = state.inv_div[0], invp = state.inv_div[1];
    fvec4 rm;
    float rs;
    if constexpr (State::cache_normalized) {
        rs = state.normalized[32+ch];
    } else {
        const gfloat* red = desc_ptr<const gfloat*>(D, DESC_RED) + 48*(i < N ? i : 0);
        rm = *reinterpret_cast<const gvec4*>(red + 4*ch);
        rs = red[32+ch]*inv0;
    }
    float gs = g[ch]*inv0, proj = 0.0f;
    fvec4 ga;
    #pragma unroll
    for (int k=0; k<4; ++k) {
        float dm = vt_grad[0]*ap[4*k] + vt_grad[1]*ap[4*k+1]
                 + vt_grad[2]*ap[4*k+2] + vt_grad[3]*ap[4*k+3];
        if constexpr (State::cache_normalized) proj += dm*state.normalized[4*ch+k];
        else proj += dm*(rm[k]*invp);
        ga[k] = dm*invp;
    }
    float gd0 = (g[60]-sum_8(g[ch]*rs)*inv0)*(0.5f*inv0);
    float gdp = (g[61]-sum_8(proj)*invp)*(0.5f*invp);
    if (i < N) {
        gfloat* out = desc_ptr<gfloat*>(D, DESC_G_RED) + 48*i;
        *reinterpret_cast<gvec4*>(out+4*ch) = ga;
        out[32+ch] = gs;
        out[40 + ch] = (ch == 0) ? gd0 : ((ch == 1) ? gdp : 0.0f);
    }
}

__device__ __forceinline__ float silu(float x, float& deriv) {
    float s = sigmoid_fast(x);
    deriv = s*(1.0f + x*(1.0f-s));
    return x*s;
}

template<int B, int K, int NC>
__device__ __forceinline__ void wsoa_gemm(
    const fvec4* __restrict__ act, const gvec4* __restrict__ weights,
    int lane, fvec4 (&acc)[3]
) {
    // [K/4 + 1, NC*32, 4]. v5 supplies a zero guard tile and pads W0 to K=64.
    const gvec4* wp = weights + lane;
    fvec4 q[NC];
    #pragma unroll
    for (int n=0; n<NC; ++n) q[n] = wp[32*n];
    #pragma unroll 1
    for (int t=0; t<K/4; ++t) {
        wp += NC*32;
        fvec4 next[NC];
        #pragma unroll
        for (int n=0; n<NC; ++n) next[n] = wp[32*n];
        #pragma unroll
        for (int k=0; k<4; ++k) {
            fvec4 x = act[4*t+k];
            #pragma unroll
            for (int n=0; n<NC; ++n) {
                #pragma unroll
                for (int b=0; b<B; ++b) acc[n][b] = fmaf(x[b],q[n][k],acc[n][b]);
            }
        }
        #pragma unroll
        for (int n=0; n<NC; ++n) q[n] = next[n];
    }
}

template<int B, bool LMS_D0, bool ENERGY>
__device__ __forceinline__ void fit(
    const uint64_t* D, const int32_t* types, int base, int N, int T,
    int lane, float fb3, fvec4 (&act)[2][96], fvec4* saved
) {
    static_assert(B == 4, "one float4 per feature");
    fvec4 acc[3], d0[3], d1[3];
    const gfloat* bias = desc_ptr<const gfloat*>(D, DESC_B0_TYPE);
    #pragma unroll
    for (int b=0; b<B; ++b) {
        int raw_t = base + b < N ? types[base + b] : 0;
        int ti = clamp_type(raw_t, T);
        #pragma unroll
        for (int n=0; n<3; ++n) acc[n][b] = bias[96*ti+32*n+lane];
    }
    wsoa_gemm<B,64,3>(act[0],desc_ptr<const gvec4*>(D, DESC_FW0_PK4),lane,acc);
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        fvec4 h, ds;
        #pragma unroll
        for (int b=0; b<B; ++b) {
            float d;
            h[b] = silu(acc[n][b],d);
            ds[b] = d;
        }
        act[1][j] = h;
        if constexpr (LMS_D0) saved[j] = ds;
        else d0[n] = ds;
        acc[n] = (fvec4)desc_ptr<const gfloat*>(D, DESC_FB1)[j];
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,3>(act[1],desc_ptr<const gvec4*>(D, DESC_FW1_PK4),lane,acc);
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        fvec4 h = act[1][j];
        #pragma unroll
        for (int b=0; b<B; ++b) {
            float d;
            h[b] += silu(acc[n][b],d);
            d1[n][b] = d;
        }
        act[0][j] = h;
        acc[n] = (fvec4)desc_ptr<const gfloat*>(D, DESC_FB2)[j];
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,3>(act[0],desc_ptr<const gvec4*>(D, DESC_FW2_PK4),lane,acc);
    double energy[B] = {};
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        float w = desc_ptr<const gfloat*>(D, DESC_FW3)[j];
        fvec4 gz;
        #pragma unroll
        for (int b=0; b<B; ++b) {
            float d;
            float h = silu(acc[n][b],d);
            gz[b] = w*d;
            if constexpr (ENERGY) energy[b] += double(h+act[0][j][b])*double(w);
        }
        act[1][j] = gz;
        acc[n] = (fvec4)w;
    }
    if constexpr (ENERGY) {
        #pragma unroll
        for (int b=0; b<B; ++b) {
            double e = wsum64_3arg(energy[b]);
            if (lane == 0 && base + b < N) {
                int ti = clamp_type(types[base + b], T);
                desc_ptr<gdouble*>(D, DESC_ATOM_E)[base + b] =
                    e + double(fb3) + desc_ptr<const gdouble*>(D, DESC_OUT_BIAS)[ti];
            }
            __syncwarp(0xffffffffu);
        }
    } else {
        __syncwarp(0xffffffffu);
    }
    // B2. Retain gh1 as the residual seed for B1.
    wsoa_gemm<B,96,3>(act[1],desc_ptr<const gvec4*>(D, DESC_FW2_T_PK4),lane,acc);
    #pragma unroll
    for (int n=0; n<3; ++n) act[0][lane+32*n] = acc[n]*d1[n];
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,3>(act[0],desc_ptr<const gvec4*>(D, DESC_FW1_T_PK4),lane,acc);
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        if constexpr (LMS_D0) act[1][j] = acc[n]*saved[j];
        else act[1][j] = acc[n]*d0[n];
        acc[n] = fvec4{};
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,2>(act[1],desc_ptr<const gvec4*>(D, DESC_FW0_T64_PK4),lane,acc);
    act[0][lane] = acc[0];
    act[0][lane+32] = acc[1];
    __syncwarp(0xffffffffu);
}

// Allocate the derivative tile only in the LMS specialization.
template<bool EN> struct D0Lms {
    static __device__ __forceinline__ fvec4* get(int wid) {
        if constexpr (EN) {
            __shared__ __align__(16) fvec4 d0[2][96];
            static_assert(sizeof(d0) == 3072, "RO8 derivative LMS");
            return d0[wid];
        } else {
            return nullptr;
        }
    }
};

template<bool LMS_D0, bool ENERGY>
__device__ __forceinline__ void ro8_b4(
    const int32_t* ATYPE, const uint64_t* D, float fb3, float mean0, float meanp, int N, int T
) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = 8*blockIdx.x + 4*wid;
    if (base >= N) return;

    __shared__ __align__(16) ROWeights row_w[2];
    __shared__ __align__(16) ROStateFull states[2][4];
    __shared__ __align__(16) fvec4 act[2][2][96];
    static_assert(sizeof(row_w) + sizeof(states) + sizeof(act) == 9408, "RO8 base LMS");
    row_w[wid].load(D, lane);
    __syncwarp(0xffffffffu);

    // Inactive groups still participate in all warp operations.
    const int group = lane >> 3, i = base + group;
    Features<4> f{reinterpret_cast<float*>(act[wid][0]) + group};
    const gfloat* red = desc_ptr<const gfloat*>(D, DESC_RED) + 48*(i < N ? i : base);
    ro_fwd(row_w[wid], red, states[wid][group], f, mean0, meanp, lane);
    fit<4, LMS_D0, ENERGY>(D, ATYPE, base, N, T, lane, fb3, act[wid], D0Lms<LMS_D0>::get(wid));

    XYZ* tmp = reinterpret_cast<XYZ*>(act[wid][1]) + group*24;
    ro_bwd(D, row_w[wid], i, lane, N, states[wid][group], f, tmp);
}

// Finish the FP64 shuffle chain for one atom before starting the next.
template<int B>
__device__ __forceinline__ void write_energy(
    const uint64_t* D, const int32_t* types, int base, int N, int T,
    int wid, int lane, float fb3, const double (&energy)[B], ROStateCompact (&states)[B]
) {
    #pragma unroll
    for (int b=0; b<B; ++b) {
        double e = wsum64_3arg(energy[b]);
        if (lane == 0) states[b].store_partial(wid, e);
        __syncwarp(0xffffffffu);
    }
    __syncthreads();
    const int tid = threadIdx.x, i = base + tid;
    if (tid < B && i < N) {
        ROStateCompact& state = states[tid];
        const double e = state.load_partial(0) + state.load_partial(1) + state.load_partial(2);
        const int ti = clamp_type(types[i], T);
        const gdouble* out_bias = desc_ptr<const gdouble*>(D, DESC_OUT_BIAS);
        desc_ptr<gdouble*>(D, DESC_ATOM_E)[i] = e + double(fb3) + out_bias[ti];
    }
}

// Each of the first two warps also handles four atoms of readout.
template<int B> struct alignas(16) C3Tile {
    fvec4 act[B/4][2][96];
    ROStateCompact states[B];
};
static_assert(sizeof(C3Tile<8>) + sizeof(ROWeights) == 7968, "C3W B8 LMS payload");

template<int K, int C, int G>
__device__ __forceinline__ void c3w_gemm(
    const fvec4 (&act)[G][2][96], int src, const gvec4* __restrict__ weights,
    int col, fvec4 (&acc)[G]
) {
    const gvec4* wp = weights + col;
    fvec4 q = *wp;
    #pragma unroll 1
    for (int t=0; t<K/4; ++t) {
        wp += C;
        fvec4 next = *wp;
        #pragma unroll
        for (int k=0; k<4; ++k) {
            #pragma unroll
            for (int g=0; g<G; ++g) {
                fvec4 x = act[g][src][4*t+k];
                #pragma unroll
                for (int b=0; b<4; ++b) acc[g][b] = fmaf(x[b],q[k],acc[g][b]);
            }
        }
        q = next;
    }
}

template<int B, bool ENERGY>
__device__ __forceinline__ void c3w(
    const int32_t* types, const uint64_t* D, float fb3, float mean0, float meanp, int N, int T
) {
    constexpr int G = B/4;
    __shared__ __align__(16) ROWeights row_w;
    __shared__ __align__(16) C3Tile<B> tile;
    static_assert(B == 8, "two readout warps per C3W tile");
    row_w.load(D, threadIdx.x);
    __syncthreads();

    int col = threadIdx.x, wid = col >> 5, lane = col & 31;
    int base = B*blockIdx.x, group = lane >> 3, atom = 4*wid + group, i = base+atom;
    auto& act = tile.act;
    if (wid < G) {
        Features<4> f{reinterpret_cast<float*>(act[wid][0])+group};
        const gfloat* red = desc_ptr<const gfloat*>(D, DESC_RED) + 48*(i<N ? i : 0);
        ro_fwd(row_w,red,tile.states[atom],f,mean0,meanp,lane);
    }
    __syncthreads();

    fvec4 acc[G], d0[G], d1[G];
    const gfloat* bias = desc_ptr<const gfloat*>(D, DESC_B0_TYPE);
    #pragma unroll
    for (int b=0; b<B; ++b) {
        int raw_t = base + b < N ? types[base + b] : 0;
        acc[b/4][b%4] = bias[96*clamp_type(raw_t, T)+col];
    }
    c3w_gemm<64,96>(act,0,desc_ptr<const gvec4*>(D, DESC_FW0_PK4),col,acc);
    float bias1 = desc_ptr<const gfloat*>(D, DESC_FB1)[col];
    #pragma unroll
    for (int g=0; g<G; ++g) {
        fvec4 h;
        #pragma unroll
        for (int b=0; b<4; ++b) {
            float d;
            h[b] = silu(acc[g][b],d);
            d0[g][b] = d;
        }
        act[g][1][col] = h;
        acc[g] = (fvec4)bias1;
    }
    __syncthreads();
    c3w_gemm<96,96>(act,1,desc_ptr<const gvec4*>(D, DESC_FW1_PK4),col,acc);
    float bias2 = desc_ptr<const gfloat*>(D, DESC_FB2)[col];
    #pragma unroll
    for (int g=0; g<G; ++g) {
        fvec4 h = act[g][1][col];
        #pragma unroll
        for (int b=0; b<4; ++b) {
            float d;
            h[b] += silu(acc[g][b],d);
            d1[g][b] = d;
        }
        act[g][0][col] = h;
        acc[g] = (fvec4)bias2;
    }
    __syncthreads();
    c3w_gemm<96,96>(act,0,desc_ptr<const gvec4*>(D, DESC_FW2_PK4),col,acc);
    double energy[B] = {};
    float w = desc_ptr<const gfloat*>(D, DESC_FW3)[col];
    #pragma unroll
    for (int g=0; g<G; ++g) {
        fvec4 gz;
        #pragma unroll
        for (int b=0; b<4; ++b) {
            float d;
            float h = silu(acc[g][b],d);
            gz[b] = w*d;
            if constexpr (ENERGY) energy[4*g+b] = double(h+act[g][0][col][b])*double(w);
        }
        act[g][1][col] = gz;
        acc[g] = (fvec4)w;
    }
    if constexpr (ENERGY) write_energy<B>(D,types,base,N,T,wid,lane,fb3,energy,tile.states);
    else __syncthreads();

    c3w_gemm<96,96>(act,1,desc_ptr<const gvec4*>(D, DESC_FW2_T_PK4),col,acc);
    #pragma unroll
    for (int g=0; g<G; ++g) act[g][0][col] = acc[g]*d1[g];
    __syncthreads();
    c3w_gemm<96,96>(act,0,desc_ptr<const gvec4*>(D, DESC_FW1_T_PK4),col,acc);
    #pragma unroll
    for (int g=0; g<G; ++g) {
        act[g][1][col] = acc[g]*d0[g];
        acc[g] = fvec4{};
    }
    __syncthreads();
    if (wid < 2) {
        c3w_gemm<96,64>(act,1,desc_ptr<const gvec4*>(D, DESC_FW0_T64_PK4),col,acc);
        #pragma unroll
        for (int g=0; g<G; ++g) act[g][0][col] = acc[g];
    }
    __syncthreads();
    if (wid < G) {
        Features<4> grad{reinterpret_cast<float*>(act[wid][0])+group};
        XYZ* tmp = reinterpret_cast<XYZ*>(act[wid][1]) + group*24;
        ro_bwd(D,row_w,i,lane,N,tile.states[atom],grad,tmp);
    }
}

}  // namespace v6_prod

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 16
extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_ro8_b4_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    v6_prod::ro8_b4<false, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT);
}

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_ro8_b4_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    v6_prod::ro8_b4<false, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT);
}

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_ro8_b4_lmsd0_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    v6_prod::ro8_b4<true, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT);
}

extern "C" __global__ __launch_bounds__(64) void dpa4c_k2_ro8_b4_lmsd0_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    v6_prod::ro8_b4<true, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT);
}

extern "C" __global__ __launch_bounds__(96) void dpa4c_k2_c3w_b8_e0(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    v6_prod::c3w<8, false>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT);
}

extern "C" __global__ __launch_bounds__(96) void dpa4c_k2_c3w_b8_e1(
    const int32_t* __restrict__ ATYPE, const uint64_t* __restrict__ DESC,
    float FB3_val, float MEAN_DIV0, float MEAN_DIVP, int N, int T_ACT
) {
    v6_prod::c3w<8, true>(ATYPE, DESC, FB3_val, MEAN_DIV0, MEAN_DIVP, N, T_ACT);
}
#endif

// ===========================================================================
// Device-Only Build Guard (ABI 2622 uses build_mubin.sh + libdpa4c_driver.so)
// ===========================================================================
#ifndef DPA4C_DEVICE_ONLY
#error "DPA4C ABI 2622 requires device-only compilation (-DDPA4C_DEVICE_ONLY) via build_mubin.sh + libdpa4c_driver.so"
#endif  // DPA4C_DEVICE_ONLY
