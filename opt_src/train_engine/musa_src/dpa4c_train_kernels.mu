// Native MTT S5000 (PH1 / mp_31) Wave32 MUSA C++17 Wave 6 (:v3-rc6, ABI 2609) Training Kernels
// for DPA4C Nano (12-kernel barrier-lean fused suite: 384T SN12-IW & 192T SN6-IW 6-barrier
// ping-pong F1/F3a + 48/24-edge warp-XOR K02/K07 + fused setup + persistent 32-lane Readout,
// float4{ux,uy,uz,inv_r} LSU_LD_B128 geometry, 1-barrier-setup zero-gather F2, register-dfreq
// bank-swizzled 16-edge F3b & 192T 24-edge SN6-IW F3_full, 90x256T 16x32 K32 / 31-CTA Rad /
// 4-owner 16-kg Disjoint PairFiLM F4, 38x768T 1-elem/th Fit + Split-K4 PF_CACHE F5, and 1-CTA
// exact FP64 eval_metrics epilogue; zero-atomic, zero-muBLAS, strict IEEE FP32/FP64).
//
// Uniform 32-byte kernel ABI (all 12 extern "C" __global__ entrypoints):
//   (const uint64_t* __restrict__ desc, int N, int nat, int emax, int B, int T, int mode)
//   Block sizes: K00/F2/F3b/F4b=128, F1_sn6/F3a_sn6/F3_full=192, F4/eval_metrics=256,
//                F1/F3a=384, F5=768.

#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>

#include "dpa4c_train_abi.h"

namespace {

static_assert(sizeof(uintptr_t) == sizeof(uint64_t), "Expected 64-bit device pointers");

/* Explicit global address_space(1) types (eliminates generic AS0 branch checks in mcc 5.2.0) */
typedef float             gfloat             __attribute__((address_space(1)));
typedef double            gdouble            __attribute__((address_space(1)));
typedef int32_t           gint32             __attribute__((address_space(1)));
typedef uint32_t          guint32            __attribute__((address_space(1)));
typedef uint64_t          guint64            __attribute__((address_space(1)));
typedef TrainConfig       gTrainConfig       __attribute__((address_space(1)));
typedef TrainStepSnapshot gTrainStepSnapshot __attribute__((address_space(1)));
typedef TrainGradStats    gTrainGradStats    __attribute__((address_space(1)));
typedef float             fvec2              __attribute__((ext_vector_type(2), aligned(8), may_alias));
typedef fvec2             gvec2              __attribute__((address_space(1)));
typedef float             fvec4              __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef fvec4             gvec4              __attribute__((address_space(1)));
typedef uint32_t          uvec4              __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef uvec4             guvec4             __attribute__((address_space(1)));
typedef int32_t           ivec4              __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef ivec4             givec4             __attribute__((address_space(1)));

__device__ __forceinline__ fvec2 zero_v2() {
    fvec2 z = {0.0f, 0.0f};
    return z;
}

__device__ __forceinline__ fvec4 zero_v4() {
    fvec4 z = {0.0f, 0.0f, 0.0f, 0.0f};
    return z;
}

template <typename PtrT>
__device__ __forceinline__ PtrT desc_ptr(const uint64_t* __restrict__ desc, int slot) {
    const guint64* gdesc = reinterpret_cast<const guint64*>(reinterpret_cast<uintptr_t>(desc));
    return reinterpret_cast<PtrT>(static_cast<uintptr_t>(gdesc[slot]));
}

/* ---------------------------------------------------------------------------
 * Wave32, 8-lane Subgroup, & Bit-Exact Split-32 FP64 Shuffle Primitives
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ float shfl_8(float val, int src_lane8) {
    int base = (static_cast<int>(threadIdx.x) & 31) & ~7;
    return __shfl_sync(0xffffffffu, val, base | src_lane8);
}

__device__ __forceinline__ float sum_8(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    return val;
}

__device__ __forceinline__ double shfl_xor_f64(double val, int mask) {
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_xor_sync(0xffffffffu, lo, mask);
    hi = __shfl_xor_sync(0xffffffffu, hi, mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double sum_32_f64(double val) {
    val += shfl_xor_f64(val, 16);
    val += shfl_xor_f64(val, 8);
    val += shfl_xor_f64(val, 4);
    val += shfl_xor_f64(val, 2);
    val += shfl_xor_f64(val, 1);
    return val;
}

/* Standard C99/IEEE exp2f lowers to native mp_31 hardware EXP2_FF (6 ops vs 22-op software expf!) */
__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ void silu_d01(float x, float& s0, float& s1) {
    float sig = sigmoid_f32(x);
    s0 = x * sig;
    s1 = sig * (1.0f + x * (1.0f - sig));
}

__device__ __forceinline__ void silu_d012(float x, float& s0, float& s1, float& s2) {
    float sig = sigmoid_f32(x);
    float oms = 1.0f - sig;
    s0 = x * sig;
    s1 = sig * (1.0f + x * oms);
    s2 = sig * oms * (2.0f + x * (1.0f - 2.0f * sig));
}

__device__ __forceinline__ int decode_k11_split(int mode) {
    int s = (mode & TR_MODE_K11_SPLIT_MASK) >> TR_MODE_K11_SPLIT_SHIFT;
    return (s == 4) ? 4 : ((s == 2) ? 2 : 1);
}

__device__ __forceinline__ int decode_k11_shift(int k11_split) {
    return (k11_split == 4) ? 2 : ((k11_split == 2) ? 1 : 0);
}

/* Zero-storage bijective involution distributing 4x 8-lane edges across all 32 LDS banks */
__device__ __forceinline__ int k11_swiz_mask(int es) {
    return ((es >> 1) & 1) << 3;
}

/* Exact Bessel basis + radial derivative + optional sin/cos (unlikely pure-poly Taylor |z|<0.25 + sincosf) */
template <bool NEED_SC>
__device__ __forceinline__ void bessel_eval(
    float r, float fk, bool valid,
    float& rbf, float& drbf_dr, float& cos_z, float& sin_z
) {
    float z = valid ? (r * fk) : 1.0f;
    bool sm = fabsf(z) < 0.25f;
    float val, drbf;
    float sz = 0.0f, cz = 0.0f;
    if (__builtin_expect(sm, 0)) {
        float z2 = z * z;
        float z4 = z2 * z2;
        val  = 1.0f - z2 * (1.0f / 6.0f) + z4 * (1.0f / 120.0f) - (z4 * z2) * (1.0f / 5040.0f);
        drbf = z * (-1.0f / 3.0f + z2 * (1.0f / 30.0f - z2 * (1.0f / 840.0f - z2 * (1.0f / 45360.0f))));
        if constexpr (NEED_SC) {
            sz = z * val;
            cz = 1.0f - z2 * 0.5f + z4 * (1.0f / 24.0f) - (z4 * z2) * (1.0f / 720.0f);
        }
    } else {
        float y = sm ? 1.0f : z;  /* E-438-2 safe non-zero denominator even under if-convert */
        sincosf(y, &sz, &cz);
        float inv_y = 1.0f / y;
        val  = sz * inv_y;
        drbf = (y * cz - sz) * (inv_y * inv_y);
    }
    rbf     = valid ? (fk * val) : 0.0f;
    drbf_dr = valid ? ((fk * fk) * drbf) : 0.0f;
    if constexpr (NEED_SC) {
        cos_z = valid ? cz : 0.0f;
        sin_z = valid ? sz : 0.0f;
    }
}

__device__ __forceinline__ float harmonic_lane(int l, float ux, float uy, float uz) {
    if (l == 0) return ux;
    if (l == 1) return uy;
    if (l == 2) return uz;
    if (l == 3) return 1.7320508075688772f * ux * uy;
    if (l == 4) return 1.7320508075688772f * uy * uz;
    if (l == 5) return 0.5f * (3.0f * uz * uz - (ux * ux + uy * uy + uz * uz));
    if (l == 6) return 1.7320508075688772f * ux * uz;
    return 0.8660254037844386f * (ux * ux - uy * uy);
}

__device__ __forceinline__ float d_harmonic_lane(
    int l, float ux, float uy, float uz, float dux, float duy, float duz
) {
    if (l == 0) return dux;
    if (l == 1) return duy;
    if (l == 2) return duz;
    if (l == 3) return 1.7320508075688772f * (dux * uy + ux * duy);
    if (l == 4) return 1.7320508075688772f * (duy * uz + uy * duz);
    if (l == 5) return 2.0f * uz * duz - ux * dux - uy * duy;
    if (l == 6) return 1.7320508075688772f * (dux * uz + ux * duz);
    return 1.7320508075688772f * (ux * dux - uy * duy);
}

/* Bounds-safe radial weights loader for any CTA >= 192 threads (guards tid < 192!) */
__device__ __forceinline__ void load_radial_weights_lds_ge192(
    const gfloat* __restrict__ flat_p, const gTrainConfig* __restrict__ cfg,
    float s_freq[16], fvec4 s_w1p[8][25], float s_w1[24][9], int tid
) {
    if (tid < 16) {
        s_freq[tid] = flat_p[cfg->off_freqs + tid];
    }
    if (tid < 192) {
        const gfloat* rw0 = flat_p + cfg->off_rad_w0;
        int a = tid / 24;
        int b = tid - a * 24;
        fvec4 qv = { rw0[a * 48 + b], rw0[a * 48 + 24 + b], rw0[(a + 8) * 48 + b], rw0[(a + 8) * 48 + 24 + b] };
        s_w1p[a][b] = qv;
        const gfloat* rw1 = flat_p + cfg->off_rad_w1;
        s_w1[tid >> 3][tid & 7] = rw1[tid];
    }
}

/* Bounds-safe radial weights loader for 128T standalone F3b */
__device__ __forceinline__ void load_radial_weights_lds_128(
    const gfloat* __restrict__ flat_p, const gTrainConfig* __restrict__ cfg,
    float s_freq[16], fvec4 s_w1p[8][25], float s_w1[24][9], int tid
) {
    if (tid < 16) {
        s_freq[tid] = flat_p[cfg->off_freqs + tid];
    }
    const gfloat* rw0 = flat_p + cfg->off_rad_w0;
    const gfloat* rw1 = flat_p + cfg->off_rad_w1;
    for (int q = tid; q < 192; q += 128) {
        int a = q / 24;
        int b = q - a * 24;
        fvec4 qv = { rw0[a * 48 + b], rw0[a * 48 + 24 + b], rw0[(a + 8) * 48 + b], rw0[(a + 8) * 48 + 24 + b] };
        s_w1p[a][b] = qv;
        s_w1[q >> 3][q & 7] = rw1[q];
    }
}

/* 8-lane-per-edge Fused Dual-Pass 16->24->8 Radial SwiGLU Forward + JVP using packed fvec4 w1p[8][25] */
__device__ __forceinline__ void rad_mlp_fwd_jvp_dual_8(
    float r0, float r1, float dr0, float dr1, int ch,
    const fvec4 s_w1p[8][25], const float s_w1[24][9],
    float& rad, float& drad_dr
) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f;
    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        float x_lo  = shfl_8(r0, s);
        float x_hi  = shfl_8(r1, s);
        float dx_lo = shfl_8(dr0, s);
        float dx_hi = shfl_8(dr1, s);
        fvec4 q = s_w1p[s][ch];
        g0 = fmaf(x_lo, q.x, g0); dg0 = fmaf(dx_lo, q.x, dg0);
        v0 = fmaf(x_lo, q.y, v0); dv0 = fmaf(dx_lo, q.y, dv0);
        g0 = fmaf(x_hi, q.z, g0); dg0 = fmaf(dx_hi, q.z, dg0);
        v0 = fmaf(x_hi, q.w, v0); dv0 = fmaf(dx_hi, q.w, dv0);
        q = s_w1p[s][ch + 8];
        g1 = fmaf(x_lo, q.x, g1); dg1 = fmaf(dx_lo, q.x, dg1);
        v1 = fmaf(x_lo, q.y, v1); dv1 = fmaf(dx_lo, q.y, dv1);
        g1 = fmaf(x_hi, q.z, g1); dg1 = fmaf(dx_hi, q.z, dg1);
        v1 = fmaf(x_hi, q.w, v1); dv1 = fmaf(dx_hi, q.w, dv1);
        q = s_w1p[s][ch + 16];
        g2 = fmaf(x_lo, q.x, g2); dg2 = fmaf(dx_lo, q.x, dg2);
        v2 = fmaf(x_lo, q.y, v2); dv2 = fmaf(dx_lo, q.y, dv2);
        g2 = fmaf(x_hi, q.z, g2); dg2 = fmaf(dx_hi, q.z, dg2);
        v2 = fmaf(x_hi, q.w, v2); dv2 = fmaf(dx_hi, q.w, dv2);
    }
    float p0_0, p1_0, p0_1, p1_1, p0_2, p1_2;
    silu_d01(g0, p0_0, p1_0);
    silu_d01(g1, p0_1, p1_1);
    silu_d01(g2, p0_2, p1_2);
    float h0 = p0_0 * v0, h1 = p0_1 * v1, h2 = p0_2 * v2;
    float dh0 = fmaf(p1_0 * v0, dg0, p0_0 * dv0);
    float dh1 = fmaf(p1_1 * v1, dg1, p0_1 * dv1);
    float dh2 = fmaf(p1_2 * v2, dg2, p0_2 * dv2);
    rad = 0.0f;
    drad_dr = 0.0f;
    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        float x0 = shfl_8(h0, s),  dx0 = shfl_8(dh0, s);
        float x1 = shfl_8(h1, s),  dx1 = shfl_8(dh1, s);
        float x2 = shfl_8(h2, s),  dx2 = shfl_8(dh2, s);
        float w0 = s_w1[s][ch];      rad = fmaf(x0, w0, rad); drad_dr = fmaf(dx0, w0, drad_dr);
        float w1 = s_w1[s + 8][ch];  rad = fmaf(x1, w1, rad); drad_dr = fmaf(dx1, w1, drad_dr);
        float w2 = s_w1[s + 16][ch]; rad = fmaf(x2, w2, rad); drad_dr = fmaf(dx2, w2, drad_dr);
    }
}

/* 8-lane-per-edge Fused Dual-Pass 16->24 Radial Layer-1 Forward + JVP using packed fvec4 w1p[8][25] (K11) */
__device__ __forceinline__ void rad_l1_dual_8(
    float r0, float r1, float dr0, float dr1, int ch,
    const fvec4 s_w1p[8][25],
    float& v0, float& v1, float& v2,
    float& p0_0, float& p0_1, float& p0_2,
    float& p1_0, float& p1_1, float& p1_2,
    float& p2_0, float& p2_1, float& p2_2,
    float& h0, float& h1, float& h2,
    float& dg0, float& dg1, float& dg2,
    float& dv0, float& dv1, float& dv2,
    float& dh0, float& dh1, float& dh2
) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f;
    dg0 = 0.0f; dg1 = 0.0f; dg2 = 0.0f;
    dv0 = 0.0f; dv1 = 0.0f; dv2 = 0.0f;
    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        float x_lo  = shfl_8(r0, s);
        float x_hi  = shfl_8(r1, s);
        float dx_lo = shfl_8(dr0, s);
        float dx_hi = shfl_8(dr1, s);
        fvec4 q = s_w1p[s][ch];
        g0 = fmaf(x_lo, q.x, g0); dg0 = fmaf(dx_lo, q.x, dg0);
        v0 = fmaf(x_lo, q.y, v0); dv0 = fmaf(dx_lo, q.y, dv0);
        g0 = fmaf(x_hi, q.z, g0); dg0 = fmaf(dx_hi, q.z, dg0);
        v0 = fmaf(x_hi, q.w, v0); dv0 = fmaf(dx_hi, q.w, dv0);
        q = s_w1p[s][ch + 8];
        g1 = fmaf(x_lo, q.x, g1); dg1 = fmaf(dx_lo, q.x, dg1);
        v1 = fmaf(x_lo, q.y, v1); dv1 = fmaf(dx_lo, q.y, dv1);
        g1 = fmaf(x_hi, q.z, g1); dg1 = fmaf(dx_hi, q.z, dg1);
        v1 = fmaf(x_hi, q.w, v1); dv1 = fmaf(dx_hi, q.w, dv1);
        q = s_w1p[s][ch + 16];
        g2 = fmaf(x_lo, q.x, g2); dg2 = fmaf(dx_lo, q.x, dg2);
        v2 = fmaf(x_lo, q.y, v2); dv2 = fmaf(dx_lo, q.y, dv2);
        g2 = fmaf(x_hi, q.z, g2); dg2 = fmaf(dx_hi, q.z, dg2);
        v2 = fmaf(x_hi, q.w, v2); dv2 = fmaf(dx_hi, q.w, dv2);
    }
    silu_d012(g0, p0_0, p1_0, p2_0);
    silu_d012(g1, p0_1, p1_1, p2_1);
    silu_d012(g2, p0_2, p1_2, p2_2);
    h0 = p0_0 * v0;
    h1 = p0_1 * v1;
    h2 = p0_2 * v2;
    dh0 = fmaf(p1_0 * v0, dg0, p0_0 * dv0);
    dh1 = fmaf(p1_1 * v1, dg1, p0_1 * dv1);
    dh2 = fmaf(p1_2 * v2, dg2, p0_2 * dv2);
}

/* 8-lane-per-edge Fused Dual-Pass Radial W1^T projection using 0-bank-conflict s_w1[24][9] */
__device__ __forceinline__ void rad_w1_trans_dual_8(
    float g_rad1, float tg_rad, int ch, const float s_w1[24][9],
    float& gh1_0, float& gh1_1, float& gh1_2,
    float& tgh_0, float& tgh_1, float& tgh_2
) {
    gh1_0 = 0.0f; gh1_1 = 0.0f; gh1_2 = 0.0f;
    tgh_0 = 0.0f; tgh_1 = 0.0f; tgh_2 = 0.0f;
    #pragma unroll 2
    for (int c = 0; c < 8; ++c) {
        float gy1 = shfl_8(g_rad1, c);
        float tgy = shfl_8(tg_rad, c);
        float w0 = s_w1[ch][c];      gh1_0 = fmaf(gy1, w0, gh1_0); tgh_0 = fmaf(tgy, w0, tgh_0);
        float w1 = s_w1[ch + 8][c];  gh1_1 = fmaf(gy1, w1, gh1_1); tgh_1 = fmaf(tgy, w1, tgh_1);
        float w2 = s_w1[ch + 16][c]; gh1_2 = fmaf(gy1, w2, gh1_2); tgh_2 = fmaf(tgy, w2, tgh_2);
    }
}

/* 8-lane-per-edge Fused Dual-Pass Radial W0^T projection using packed fvec4 w1p[8][25] */
__device__ __forceinline__ void rad_w0_trans_dual_8(
    float gg0, float gg1, float gg2, float gv0, float gv1, float gv2,
    float tgg0, float tgg1, float tgg2, float tgv0, float tgv1, float tgv2,
    int ch, const fvec4 s_w1p[8][25],
    float& gr0, float& gr1, float& tgr0, float& tgr1
) {
    gr0 = 0.0f; gr1 = 0.0f; tgr0 = 0.0f; tgr1 = 0.0f;
    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        float ug, tug, uv, tuv;
        fvec4 q;

        ug = shfl_8(gg0, s); tug = shfl_8(tgg0, s);
        uv = shfl_8(gv0, s); tuv = shfl_8(tgv0, s);
        q = s_w1p[ch][s];
        gr0  = fmaf(uv,  q.y, fmaf(ug,  q.x, gr0));
        tgr0 = fmaf(tuv, q.y, fmaf(tug, q.x, tgr0));
        gr1  = fmaf(uv,  q.w, fmaf(ug,  q.z, gr1));
        tgr1 = fmaf(tuv, q.w, fmaf(tug, q.z, tgr1));

        ug = shfl_8(gg1, s); tug = shfl_8(tgg1, s);
        uv = shfl_8(gv1, s); tuv = shfl_8(tgv1, s);
        q = s_w1p[ch][s + 8];
        gr0  = fmaf(uv,  q.y, fmaf(ug,  q.x, gr0));
        tgr0 = fmaf(tuv, q.y, fmaf(tug, q.x, tgr0));
        gr1  = fmaf(uv,  q.w, fmaf(ug,  q.z, gr1));
        tgr1 = fmaf(tuv, q.w, fmaf(tug, q.z, tgr1));

        ug = shfl_8(gg2, s); tug = shfl_8(tgg2, s);
        uv = shfl_8(gv2, s); tuv = shfl_8(tgv2, s);
        q = s_w1p[ch][s + 16];
        gr0  = fmaf(uv,  q.y, fmaf(ug,  q.x, gr0));
        tgr0 = fmaf(tuv, q.y, fmaf(tug, q.x, tgr0));
        gr1  = fmaf(uv,  q.w, fmaf(ug,  q.z, gr1));
        tgr1 = fmaf(tuv, q.w, fmaf(tug, q.z, tgr1));
    }
}

/* Intra-Warp K-Split K4-Packed gvec4 FittingNet GEMV (ZERO inter-warp reduction barrier!)
 *   - BLK_T == 384 (SN12-IW): 12 warps x 8 cols/warp x 4 k-quarters/col (exact 128B coalesced, XOR 8/16!)
 *   - BLK_T == 192 (SN6-IW) :  6 warps x 16 cols/warp x 2 k-halves/col  (exact 2x128B coalesced, XOR 16!)
 *   - `init_acc` MUST be non-zero ONLY for `k_slice == 0` so the intra-warp sum adds bias/skip exactly once. */
template <int K_GROUPS, int STRIDE, int BLK_T>
__device__ __forceinline__ float fit_iw_pk4(
    const float* __restrict__ s_in,
    const gvec4* __restrict__ W_k4,
    int k_slice, int col, float acc
) {
    const int col_safe = (STRIDE == 96) ? col : ((col < STRIDE) ? col : (STRIDE - 1));
    if constexpr (BLK_T == 384) {
        if constexpr ((K_GROUPS % 4) == 0) {
            constexpr int QTR_G = K_GROUPS / 4;
            const int g_base = k_slice * QTR_G;
            const gvec4* wp = W_k4 + g_base * STRIDE + col_safe;
            const float* xp = s_in + (g_base << 2);
            #pragma unroll
            for (int i = 0; i < QTR_G; ++i) {
                fvec4 w = wp[i * STRIDE];
                acc = fmaf(xp[0], w.x, acc);
                acc = fmaf(xp[1], w.y, acc);
                acc = fmaf(xp[2], w.z, acc);
                acc = fmaf(xp[3], w.w, acc);
                xp += 4;
            }
        } else {
            /* K_GROUPS == 18 (Layer 0): 4 full strided groups + 1 predicated group for k_slice < 2 */
            constexpr int FULL_IT = K_GROUPS / 4;
            constexpr int REM_G   = K_GROUPS - FULL_IT * 4;
            #pragma unroll
            for (int it = 0; it < FULL_IT; ++it) {
                int g = k_slice + it * 4;
                fvec4 w = W_k4[g * STRIDE + col_safe];
                const float* xp = s_in + (g << 2);
                acc = fmaf(xp[0], w.x, acc);
                acc = fmaf(xp[1], w.y, acc);
                acc = fmaf(xp[2], w.z, acc);
                acc = fmaf(xp[3], w.w, acc);
            }
            if (k_slice < REM_G) {
                int g = FULL_IT * 4 + k_slice;
                fvec4 w = W_k4[g * STRIDE + col_safe];
                const float* xp = s_in + (g << 2);
                acc = fmaf(xp[0], w.x, acc);
                acc = fmaf(xp[1], w.y, acc);
                acc = fmaf(xp[2], w.z, acc);
                acc = fmaf(xp[3], w.w, acc);
            }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        return acc;
    } else {
        static_assert(BLK_T == 192 && (K_GROUPS % 2) == 0, "SN6-IW requires BLK_T==192 and even K_GROUPS");
        constexpr int HALF_G = K_GROUPS / 2;
        const int g_base = k_slice * HALF_G;
        const gvec4* wp = W_k4 + g_base * STRIDE + col_safe;
        const float* xp = s_in + (g_base << 2);
        #pragma unroll 4
        for (int i = 0; i < HALF_G; ++i) {
            fvec4 w = wp[i * STRIDE];
            acc = fmaf(xp[0], w.x, acc);
            acc = fmaf(xp[1], w.y, acc);
            acc = fmaf(xp[2], w.z, acc);
            acc = fmaf(xp[3], w.w, acc);
            xp += 4;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        return acc;
    }
}

__device__ __forceinline__ uint32_t check_bad_f32(float g, float max_norm) {
    bool is_nan = (g != g);
    float lim = (max_norm > 0.0f) ? 1.0e38f : 1.0e18f;
    return (is_nan || fabsf(g) >= lim) ? 1u : 0u;
}

/* Exact 1-barrier Wave32 FP64 shuffle tree (128-thread CTA; used by F4b) */
__device__ __forceinline__ void emit_cta_grad_stats_w32(
    gTrainGradStats* __restrict__ stats_out, int stat_idx,
    double local_nsq, uint32_t local_bad, int tid,
    double s_nsq[128], uint32_t s_bad[128]
) {
    s_nsq[tid] = local_nsq;
    s_bad[tid] = local_bad;
    __syncthreads();
    if (tid < 32) {
        double v = (s_nsq[tid] + s_nsq[tid + 64]) + (s_nsq[tid + 32] + s_nsq[tid + 96]);
        uint32_t b = (s_bad[tid] | s_bad[tid + 64]) | (s_bad[tid + 32] | s_bad[tid + 96]);
        v += shfl_xor_f64(v, 16); b |= __shfl_xor_sync(0xffffffffu, b, 16);
        v += shfl_xor_f64(v, 8);  b |= __shfl_xor_sync(0xffffffffu, b, 8);
        v += shfl_xor_f64(v, 4);  b |= __shfl_xor_sync(0xffffffffu, b, 4);
        v += shfl_xor_f64(v, 2);  b |= __shfl_xor_sync(0xffffffffu, b, 2);
        v += shfl_xor_f64(v, 1);  b |= __shfl_xor_sync(0xffffffffu, b, 1);
        if (tid == 0) {
            stats_out[stat_idx].norm_sq = v;
            stats_out[stat_idx].bad     = b;
            stats_out[stat_idx].pad0    = 0u;
        }
    }
}

/* Exact 1-barrier Wave32 FP64 shuffle tree (256-thread CTA; used by 90x256 F4) */
__device__ __forceinline__ void emit_cta_grad_stats_w32_256(
    gTrainGradStats* __restrict__ stats_out, int stat_idx,
    double local_nsq, uint32_t local_bad, int tid,
    double s_nsq[256], uint32_t s_bad[256]
) {
    s_nsq[tid] = local_nsq;
    s_bad[tid] = local_bad;
    __syncthreads();
    if (tid < 32) {
        double v = ((s_nsq[tid]       + s_nsq[tid + 64])  + (s_nsq[tid + 32]  + s_nsq[tid + 96]))
                 + ((s_nsq[tid + 128] + s_nsq[tid + 192]) + (s_nsq[tid + 160] + s_nsq[tid + 224]));
        uint32_t b = ((s_bad[tid]       | s_bad[tid + 64])  | (s_bad[tid + 32]  | s_bad[tid + 96]))
                   | ((s_bad[tid + 128] | s_bad[tid + 192]) | (s_bad[tid + 160] | s_bad[tid + 224]));
        v += shfl_xor_f64(v, 16); b |= __shfl_xor_sync(0xffffffffu, b, 16);
        v += shfl_xor_f64(v, 8);  b |= __shfl_xor_sync(0xffffffffu, b, 8);
        v += shfl_xor_f64(v, 4);  b |= __shfl_xor_sync(0xffffffffu, b, 4);
        v += shfl_xor_f64(v, 2);  b |= __shfl_xor_sync(0xffffffffu, b, 2);
        v += shfl_xor_f64(v, 1);  b |= __shfl_xor_sync(0xffffffffu, b, 1);
        if (tid == 0) {
            stats_out[stat_idx].norm_sq = v;
            stats_out[stat_idx].bad     = b;
            stats_out[stat_idx].pad0    = 0u;
        }
    }
}

/* Helper: Write K4-packed W_k4 and WT_k4 from 16x32 LDS tile (128T for K00) */
__device__ __forceinline__ void write_fit_k4_from_tile(
    const float tile[16][33],
    gvec4* __restrict__ dst_wk4,
    gvec4* __restrict__ dst_wtk4,
    int tr, int tc, int k_groups, int out_cols, int tid
) {
    int kg_loc = tid >> 5;  /* 0..3 */
    int c_l    = tid & 31;  /* 0..31 */
    int kg_glb = tr * 4 + kg_loc;
    if (kg_glb < k_groups) {
        fvec4 v = {
            tile[kg_loc * 4 + 0][c_l],
            tile[kg_loc * 4 + 1][c_l],
            tile[kg_loc * 4 + 2][c_l],
            tile[kg_loc * 4 + 3][c_l]
        };
        dst_wk4[kg_glb * 96 + tc * 32 + c_l] = v;
    }
    int cg_loc = tid >> 4;  /* 0..7 */
    int r_l    = tid & 15;  /* 0..15 */
    int out_c  = tr * 16 + r_l;
    if (out_c < out_cols) {
        int cg_glb = tc * 8 + cg_loc;
        fvec4 vt = {
            tile[r_l][cg_loc * 4 + 0],
            tile[r_l][cg_loc * 4 + 1],
            tile[r_l][cg_loc * 4 + 2],
            tile[r_l][cg_loc * 4 + 3]
        };
        dst_wtk4[cg_glb * out_cols + out_c] = vt;
    }
}

/* Pure-ALU upper-triangular index helpers (zero constant-memory loads) */
__device__ __forceinline__ int ro_tri_i(int idx) {
    return (idx < 4) ? 0 : ((idx < 7) ? 1 : ((idx < 9) ? 2 : 3));
}
__device__ __forceinline__ int ro_tri_j(int idx) {
    return (idx < 4) ? idx : ((idx < 7) ? (idx - 3) : ((idx < 9) ? (idx - 5) : 3));
}
__device__ __forceinline__ int ro_sym_pair(int a, int b) {
    int lo = (a < b) ? a : b;
    int hi = (a < b) ? b : a;
    return (lo == 0) ? hi : ((lo == 1) ? (3 + hi) : ((lo == 2) ? (5 + hi) : 9));
}

/* Bilinear B222 gradient kernel H_mc(a, b) for mc in 0..4 (shared by K05, K08, K10) */
__device__ __forceinline__ float ro_b222_H(int mc, const float a[5], const float b[5]) {
    const float c1 = 0.23904572186687872f;
    const float c2 = 0.20701966780270625f;
    if (mc == 0) return c1 * (a[0]*b[2] + b[0]*a[2]) - c2 * (a[1]*b[3] + a[3]*b[1]);
    if (mc == 1) return -0.5f * c1 * (a[1]*b[2] + b[1]*a[2]) + c2 * (a[1]*b[4] + b[1]*a[4] - a[0]*b[3] - b[0]*a[3]);
    if (mc == 2) return c1 * (a[0]*b[0] + a[4]*b[4] - 0.5f * (a[1]*b[1] + a[3]*b[3]) - a[2]*b[2]);
    if (mc == 3) return -0.5f * c1 * (a[3]*b[2] + b[3]*a[2]) + c2 * (-a[3]*b[4] - b[3]*a[4] - a[0]*b[1] - b[0]*a[1]);
    return c1 * (a[4]*b[2] + b[4]*a[2]) + c2 * (a[1]*b[1] - a[3]*b[3]);
}

/* Persistent F1 readout quantities (424 B; kept across K04 so K05 skips ALL forward recomputation!) */
struct RoF1Persist {
    float a1[4][4];
    float a2[4][4];
    float wp[4][2];
    float v[3][4];
    float t2[5][4];
    float p[5];
    float q[5];
    float u_probe[2][4][3];
};

/* Overlaid LDS scratch for K05 inside F1 union (668 B) */
struct RoF1Work {
    float gb_s[62];
    float gv[3][4];
    float gp[5];
    float gq[5];
    float gt[5][4];
    float g_dp_part[17];
    float gred[48];
};

/* Helper: Warp-0-Only Readout Forward (K03: 32/32 full-lane v/t2, pre-loaded a1/a2/wp, persistent output) */
__device__ __forceinline__ void readout_fwd_w32(
    const float* __restrict__ mb,
    const gfloat* __restrict__ mean,
    const gfloat* __restrict__ invs,
    const gfloat* __restrict__ t_emb,
    float div0, float divp, int32_t ti,
    RoF1Persist& rp,
    float* __restrict__ out,
    int tid
) {
    /* Step 1 (32/32 lanes active): v[3][4] (0..11) + t2[5][4] (12..31) + scalar M0/type_emb/div features */
    if (tid < 8) {
        out[tid] = (mb[tid] - mean[tid]) * invs[tid];
        out[62 + tid] = (t_emb[ti * 8 + tid] - mean[62 + tid]) * invs[62 + tid];
    }
    if (tid == 0) {
        out[60] = (div0 - mean[60]) * invs[60];
        out[61] = (divp - mean[61]) * invs[61];
        out[70] = 0.0f;
        out[71] = 0.0f;
    }
    if (tid < 12) {
        int co = tid >> 2, j = tid & 3;
        const float* mr = mb + 8 + co * 4;
        rp.v[co][j] = mr[0]*rp.a1[0][j] + mr[1]*rp.a1[1][j] + mr[2]*rp.a1[2][j] + mr[3]*rp.a1[3][j];
    } else {
        int q = tid - 12, mc = q >> 2, j = q & 3;
        const float* mr = mb + 20 + mc * 4;
        rp.t2[mc][j] = mr[0]*rp.a2[0][j] + mr[1]*rp.a2[1][j] + mr[2]*rp.a2[2][j] + mr[3]*rp.a2[3][j];
    }
    __syncwarp(0xffffffffu);

    /* Step 2 (30 lanes): G1[10] (0..9) + G2[10] (10..19) + p/q[10] (20..29) */
    const float sqrt2  = 1.4142135623730951f;
    const float inv_s2 = 0.7071067811865475f;
    const float inv_s6 = 0.4082482904638631f;
    if (tid < 10) {
        int i = ro_tri_i(tid), j = ro_tri_j(tid);
        float d = rp.v[0][i]*rp.v[0][j] + rp.v[1][i]*rp.v[1][j] + rp.v[2][i]*rp.v[2][j];
        if (i != j) d *= sqrt2;
        out[8 + tid] = (d - mean[8 + tid]) * invs[8 + tid];
    } else if (tid < 20) {
        int idx = tid - 10;
        int i = ro_tri_i(idx), j = ro_tri_j(idx);
        float d = 0.0f;
        #pragma unroll
        for (int mc = 0; mc < 5; ++mc) d += rp.t2[mc][i] * rp.t2[mc][j];
        if (i != j) d *= sqrt2;
        out[18 + idx] = (d - mean[18 + idx]) * invs[18 + idx];
    } else if (tid < 30) {
        int pq = tid - 20;
        int k = (pq >= 5) ? 1 : 0;
        int mc = pq - k * 5;
        float val = rp.t2[mc][0]*rp.wp[0][k] + rp.t2[mc][1]*rp.wp[1][k]
                  + rp.t2[mc][2]*rp.wp[2][k] + rp.t2[mc][3]*rp.wp[3][k];
        if (k == 0) rp.p[mc] = val;
        else        rp.q[mc] = val;
    }
    __syncwarp(0xffffffffu);

    /* Step 3 (12 lanes): u_probe[2][4][3] + Quartic[8] (0..7) + B222[4] (8..11) */
    if (tid < 8) {
        int k = tid >> 2, j = tid & 3;
        const float* pk = (k == 0) ? rp.p : rp.q;
        float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
        float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
        float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
        float ux = Q_xx*vx + Q_xy*vy + Q_xz*vz;
        float uy = Q_xy*vx + Q_yy*vy + Q_yz*vz;
        float uz = Q_xz*vx + Q_yz*vy + Q_zz*vz;
        rp.u_probe[k][j][0] = ux;
        rp.u_probe[k][j][1] = uy;
        rp.u_probe[k][j][2] = uz;
        int qb = 52 + k * 4 + j;
        out[qb] = (ux*ux + uy*uy + uz*uz - mean[qb]) * invs[qb];
    } else if (tid < 12) {
        const float c1 = 0.23904572186687872f, c2 = 0.20701966780270625f, sqrt3 = 1.7320508075688772f;
        int bi = tid - 8;
        float p0 = rp.p[0], p1 = rp.p[1], p2 = rp.p[2], p3 = rp.p[3], p4 = rp.p[4];
        float q0 = rp.q[0], q1 = rp.q[1], q2 = rp.q[2], q3 = rp.q[3], q4 = rp.q[4];
        float bv;
        if (bi == 0) {
            bv = c1 * (3.0f*(p0*p0 + p4*p4 - 0.5f*(p1*p1 + p3*p3))*p2 - p2*p2*p2)
               + c2 * (3.0f*(p1*p1 - p3*p3)*p4 - 6.0f*p0*p1*p3);
        } else if (bi == 1) {
            bv = (c1 * ((p0*p0 + p4*p4 - 0.5f*(p1*p1 + p3*p3))*q2 + 2.0f*(p0*q0 + p4*q4 - 0.5f*(p1*q1 + p3*q3))*p2 - p2*p2*q2)
                + c2 * ((p1*p1 - p3*p3)*q4 + 2.0f*(p1*q1 - p3*q3)*p4 - 2.0f*(p0*(p1*q3 + p3*q1) + q0*p1*p3))) * sqrt3;
        } else if (bi == 2) {
            bv = (c1 * ((q0*q0 + q4*q4 - 0.5f*(q1*q1 + q3*q3))*p2 + 2.0f*(q0*p0 + q4*p4 - 0.5f*(q1*p1 + q3*p3))*q2 - q2*q2*p2)
                + c2 * ((q1*q1 - q3*q3)*p4 + 2.0f*(q1*p1 - q3*p3)*q4 - 2.0f*(q0*(q1*p3 + q3*p1) + p0*q1*q3))) * sqrt3;
        } else {
            bv = c1 * (3.0f*(q0*q0 + q4*q4 - 0.5f*(q1*q1 + q3*q3))*q2 - q2*q2*q2)
               + c2 * (3.0f*(q1*q1 - q3*q3)*q4 - 6.0f*q0*q1*q3);
        }
        out[48 + bi] = (bv - mean[48 + bi]) * invs[48 + bi];
    }
    __syncwarp(0xffffffffu);

    /* Step 4 (20 lanes): B112[20] */
    if (tid < 20) {
        const float c112 = -0.4472135954999579f, c112_s2 = -0.6324555320336759f;
        int pair_idx = tid >> 1, k = tid & 1;
        int i = ro_tri_i(pair_idx), j = ro_tri_j(pair_idx);
        float sc = (i == j) ? c112 : c112_s2;
        float d = rp.v[0][i]*rp.u_probe[k][j][0] + rp.v[1][i]*rp.u_probe[k][j][1] + rp.v[2][i]*rp.u_probe[k][j][2];
        int slot = 28 + pair_idx * 2 + k;
        out[slot] = (d * sc - mean[slot]) * invs[slot];
    }
}

/* Helper: Warp-0-Only Readout 1st-Order Backward (K05: ZERO forward recomputation + 20-lane l=2!) */
__device__ __forceinline__ void readout_bwd1_w32(
    const float* __restrict__ mb,
    const float* __restrict__ gb,
    const gfloat* __restrict__ invs,
    float amask, float inv_d0, float inv_dp,
    const RoF1Persist& rp,
    RoF1Work& wk,
    int tid
) {
    float* ob = wk.gred;
    /* Step 0: Pre-scale gb_s[0..61] ONCE + convergent M0/div0 */
    float g_lo = gb[tid] * (invs[tid] * amask);
    wk.gb_s[tid] = g_lo;
    if (tid < 30) {
        wk.gb_s[tid + 32] = gb[tid + 32] * (invs[tid + 32] * amask);
    }
    float m0_term = 0.0f;
    if (tid < 8) {
        ob[32 + tid] = g_lo * inv_d0;
        m0_term = g_lo * mb[tid];
    }
    float m0_dot = sum_8(m0_term);
    __syncwarp(0xffffffffu);

    if (tid == 0) {
        ob[40] = (wk.gb_s[60] - m0_dot * inv_d0) * (0.5f * inv_d0);
    }

    /* Step 1 (ALL parallel — u_probe/v/p/q are already persistent!): B112+Quartic (0..7) + G1 (8..19) + B222 (20..24) */
    const float sqrt2  = 1.4142135623730951f;
    const float sqrt3  = 1.7320508075688772f;
    const float inv_s2 = 0.7071067811865475f;
    const float inv_s6 = 0.4082482904638631f;
    const float c112   = -0.4472135954999579f;
    const float c112_s2 = -0.6324555320336759f;

    float gQ_xx = 0.0f, gQ_yy = 0.0f, gQ_zz = 0.0f, gQ_xy = 0.0f, gQ_yz = 0.0f, gQ_xz = 0.0f;
    float gvx = 0.0f, gvy = 0.0f, gvz = 0.0f;
    if (tid < 8) {
        int k = tid >> 2, j = tid & 3;
        float ux = rp.u_probe[k][j][0], uy = rp.u_probe[k][j][1], uz = rp.u_probe[k][j][2];
        int qb = 52 + k * 4 + j;
        float gq = 2.0f * wk.gb_s[qb];
        float gux = gq * ux, guy = gq * uy, guz = gq * uz;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int sl = 28 + ro_sym_pair(j, m) * 2 + k;
            float sm = wk.gb_s[sl] * ((m == j) ? c112 : c112_s2);
            if (m <= j) {
                gux += sm * rp.v[0][m];
                guy += sm * rp.v[1][m];
                guz += sm * rp.v[2][m];
            }
            if (m >= j) {
                gvx += sm * rp.u_probe[k][m][0];
                gvy += sm * rp.u_probe[k][m][1];
                gvz += sm * rp.u_probe[k][m][2];
            }
        }
        const float* pk = (k == 0) ? rp.p : rp.q;
        float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
        float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
        gvx += Q_xx*gux + Q_xy*guy + Q_xz*guz;
        gvy += Q_xy*gux + Q_yy*guy + Q_yz*guz;
        gvz += Q_xz*gux + Q_yz*guy + Q_zz*guz;
        float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
        gQ_xx = gux * vx; gQ_yy = guy * vy; gQ_zz = guz * vz;
        gQ_xy = gux * vy + guy * vx;
        gQ_yz = guy * vz + guz * vy;
        gQ_xz = gux * vz + guz * vx;
    } else if (tid < 20) {
        int q = tid - 8, co = q >> 2, j = q & 3;
        float val = 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int sl = 8 + ro_sym_pair(j, m);
            float w = (m == j) ? 2.0f : sqrt2;
            val += (w * wk.gb_s[sl]) * rp.v[co][m];
        }
        wk.gv[co][j] = val;
    } else if (tid < 25) {
        int mc = tid - 20;
        float gb0 = wk.gb_s[48];
        float gb1 = wk.gb_s[49] * sqrt3;
        float gb2 = wk.gb_s[50] * sqrt3;
        float gb3 = wk.gb_s[51];
        float h_pp = ro_b222_H(mc, rp.p, rp.p);
        float h_pq = ro_b222_H(mc, rp.p, rp.q);
        float h_qq = ro_b222_H(mc, rp.q, rp.q);
        wk.gp[mc] = 3.0f*gb0*h_pp + 2.0f*gb1*h_pq + gb2*h_qq;
        wk.gq[mc] = gb1*h_pp + 2.0f*gb2*h_pq + 3.0f*gb3*h_qq;
    }
    gQ_xx += __shfl_xor_sync(0xffffffffu, gQ_xx, 1); gQ_xx += __shfl_xor_sync(0xffffffffu, gQ_xx, 2);
    gQ_yy += __shfl_xor_sync(0xffffffffu, gQ_yy, 1); gQ_yy += __shfl_xor_sync(0xffffffffu, gQ_yy, 2);
    gQ_zz += __shfl_xor_sync(0xffffffffu, gQ_zz, 1); gQ_zz += __shfl_xor_sync(0xffffffffu, gQ_zz, 2);
    gQ_xy += __shfl_xor_sync(0xffffffffu, gQ_xy, 1); gQ_xy += __shfl_xor_sync(0xffffffffu, gQ_xy, 2);
    gQ_yz += __shfl_xor_sync(0xffffffffu, gQ_yz, 1); gQ_yz += __shfl_xor_sync(0xffffffffu, gQ_yz, 2);
    gQ_xz += __shfl_xor_sync(0xffffffffu, gQ_xz, 1); gQ_xz += __shfl_xor_sync(0xffffffffu, gQ_xz, 2);
    gvx += __shfl_xor_sync(0xffffffffu, gvx, 4);
    gvy += __shfl_xor_sync(0xffffffffu, gvy, 4);
    gvz += __shfl_xor_sync(0xffffffffu, gvz, 4);
    __syncwarp(0xffffffffu);
    if (tid == 0 || tid == 4) {
        float* tgt = (tid == 0) ? wk.gp : wk.gq;
        tgt[0] += gQ_xy * inv_s2;
        tgt[1] += gQ_yz * inv_s2;
        tgt[2] += (-gQ_xx - gQ_yy + 2.0f * gQ_zz) * inv_s6;
        tgt[3] += gQ_xz * inv_s2;
        tgt[4] += (gQ_xx - gQ_yy) * inv_s2;
    }
    if (tid < 4) {
        wk.gv[0][tid] += gvx;
        wk.gv[1][tid] += gvy;
        wk.gv[2][tid] += gvz;
    }
    __syncwarp(0xffffffffu);

    /* Step 2 (32/32 lanes): gm1 (0..11) + 20-lane l=2 gt[5][4] (12..31) */
    if (tid < 12) {
        int co = tid >> 2, c = tid & 3;
        float gm1 = wk.gv[co][0]*rp.a1[c][0] + wk.gv[co][1]*rp.a1[c][1]
                  + wk.gv[co][2]*rp.a1[c][2] + wk.gv[co][3]*rp.a1[c][3];
        ob[tid] = gm1 * inv_dp;
        wk.g_dp_part[tid] = gm1 * mb[8 + tid];
    } else {
        int q = tid - 12, mc = q >> 2, j = q & 3;
        float val = wk.gp[mc]*rp.wp[j][0] + wk.gq[mc]*rp.wp[j][1];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int sl = 18 + ro_sym_pair(j, m);
            float w = (m == j) ? 2.0f : sqrt2;
            val += (w * wk.gb_s[sl]) * rp.t2[mc][m];
        }
        wk.gt[mc][j] = val;
    }
    __syncwarp(0xffffffffu);

    /* Step 3 (20 lanes + convergent XOR 1,2): gm2[20] + dp dot reduction */
    float dp_t = 0.0f;
    if (tid < 20) {
        int mc = tid >> 2, c = tid & 3;
        float gm2 = wk.gt[mc][0]*rp.a2[c][0] + wk.gt[mc][1]*rp.a2[c][1]
                  + wk.gt[mc][2]*rp.a2[c][2] + wk.gt[mc][3]*rp.a2[c][3];
        ob[12 + tid] = gm2 * inv_dp;
        dp_t = gm2 * mb[20 + tid];
    }
    dp_t += __shfl_xor_sync(0xffffffffu, dp_t, 1);
    dp_t += __shfl_xor_sync(0xffffffffu, dp_t, 2);
    if (tid < 20 && (tid & 3) == 0) {
        wk.g_dp_part[12 + (tid >> 2)] = dp_t;
    }
    __syncwarp(0xffffffffu);

    if (tid == 0) {
        float g_dp_from_m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 17; ++i) g_dp_from_m += wk.g_dp_part[i];
        ob[41] = (wk.gb_s[61] - g_dp_from_m * inv_dp) * (0.5f * inv_dp);
        ob[42] = 0.0f; ob[43] = 0.0f; ob[44] = 0.0f; ob[45] = 0.0f; ob[46] = 0.0f; ob[47] = 0.0f;
    }
    __syncwarp(0xffffffffu);
}

/* Shared warp-convergent Split-K4 PairFiLM L2 helper (bit-exact across K00 and F5!) */
template <typename W1PtrT>
__device__ __forceinline__ void pf_l2_split_k4_w32(
    const float* __restrict__ h_pair,
    W1PtrT w1,
    const float* __restrict__ emb_a,
    const float* __restrict__ emb_b,
    gfloat* __restrict__ pfc,
    int lane
) {
    const int c  = lane & 7;
    const int ks = lane >> 3;  /* 0..3 */
    const int k0 = ks * 12;
    float xs = 0.0f, xd = 0.0f;
    #pragma unroll 4
    for (int k = k0; k < k0 + 12; ++k) {
        float hk = h_pair[k];
        xs = fmaf(hk, w1[k * 16 + c],     xs);
        xd = fmaf(hk, w1[k * 16 + 8 + c], xd);
    }
    xs += __shfl_xor_sync(0xffffffffu, xs, 8);
    xs += __shfl_xor_sync(0xffffffffu, xs, 16);
    xd += __shfl_xor_sync(0xffffffffu, xd, 8);
    xd += __shfl_xor_sync(0xffffffffu, xd, 16);
    if (ks == 0) {
        float th_s = tanhf(0.1f * xs);
        float th_d = tanhf(0.1f * xd);
        pfc[0 + c]   = 1.0f + th_s;
        pfc[8 + c]   = emb_a[c] + emb_b[c] + th_d;
        pfc[176 + c] = th_s;
        pfc[184 + c] = th_d;
    }
}

}  // namespace

/* ===========================================================================
 * K00: One-Time / Eval / Post-Restore Cache Builder (K4-packed W/WT + PF_CACHE + T_ACT_EMB)
 * Grid: (52 + T*T), Block: 128
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(128)
void dpa4c_v3_k00_init_cache(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)N; (void)nat; (void)emax;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const gfloat* flat_p      = desc_ptr<const gfloat*>(desc, TD_FLAT_P);
    const gTrainConfig* cfg   = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gint32* type_ids    = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);

    if (bid == 0) {
        if (tid < T * 8) {
            gfloat* t_act_emb = desc_ptr<gfloat*>(desc, TD_T_ACT_EMB);
            int a = tid >> 3;
            int c = tid & 7;
            int ga = type_ids[a];
            t_act_emb[tid] = flat_p[cfg->off_type_emb + ga * 8 + c];
        }
        if ((mode & TR_MODE_EVAL_ONLY) == 0) {
            const gint32* step_idx_p = desc_ptr<const gint32*>(desc, TD_STEP_IDX);
            const gint32* nonfin_p   = desc_ptr<const gint32*>(desc, TD_NONFINITE);
            int32_t raw_step = step_idx_p[0];
            int32_t clamped = raw_step;
            if (clamped < 0) clamped = 0;
            if (clamped > cfg->max_step) clamped = cfg->max_step;
            if (tid == 0) {
                gTrainStepSnapshot* snap = desc_ptr<gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
                const gfloat* lr_s  = desc_ptr<const gfloat*>(desc, TD_LR_SCHED);
                const gfloat* ss_s  = desc_ptr<const gfloat*>(desc, TD_STEP_SIZE_SCHED);
                const gfloat* bc2_s = desc_ptr<const gfloat*>(desc, TD_INV_SQRT_BC2_SCHED);
                const gfloat* pe_s  = desc_ptr<const gfloat*>(desc, TD_PREF_E_SCHED);
                const gfloat* pf_s  = desc_ptr<const gfloat*>(desc, TD_PREF_F_SCHED);
                int p_idx = (mode & TR_MODE_LOAD_SCHED) ? clamped : 0;
                snap->raw_step       = raw_step;
                snap->prev_nonfinite = nonfin_p[0];
                snap->lr             = lr_s[clamped];
                snap->step_size      = ss_s[clamped];
                snap->inv_sqrt_bc2   = bc2_s[clamped];
                snap->pref_e         = pe_s[p_idx];
                snap->pref_f         = pf_s[p_idx];
                snap->pad0           = 0;
            }
            if (mode & TR_MODE_LOAD_SCHED) {
                const gint32* f_sched = desc_ptr<const gint32*>(desc, TD_FRAME_SCHED);
                gint32* batch_fids    = desc_ptr<gint32*>(desc, TD_BATCH_FIDS);
                for (int64_t bi = tid; bi < static_cast<int64_t>(B); bi += 128) {
                    batch_fids[bi] = f_sched[static_cast<int64_t>(clamped) * B + bi];
                }
            }
        }
        return;
    }

    if (bid <= 51) {
        __shared__ float tile[16][33];
        gfloat* fit_wt = desc_ptr<gfloat*>(desc, TD_FIT_WT);
        const gfloat* src_w = nullptr;
        gvec4* dst_wk4 = nullptr;
        gvec4* dst_wtk4 = nullptr;
        int rows = 96, k_groups = 24, out_cols = 96, t_idx = 0;
        if (bid <= 15) {
            t_idx = bid - 1;
            src_w = flat_p + cfg->off_fit_w0;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
            rows = 70; k_groups = 18; out_cols = 72;
        } else if (bid <= 33) {
            t_idx = bid - 16;
            src_w = flat_p + cfg->off_fit_w1;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        } else {
            t_idx = bid - 34;
            src_w = flat_p + cfg->off_fit_w2;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        }
        const int tr = t_idx / 3;
        const int tc = t_idx - tr * 3;
        const int r_loc0 = tid >> 5;
        const int c_loc  = tid & 31;
        const int c_glb  = tc * 32 + c_loc;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r_loc = r_loc0 + j * 4;
            int r_glb = tr * 16 + r_loc;
            tile[r_loc][c_loc] = (r_glb < rows) ? src_w[r_glb * 96 + c_glb] : 0.0f;
        }
        __syncthreads();
        write_fit_k4_from_tile(tile, dst_wk4, dst_wtk4, tr, tc, k_groups, out_cols, tid);
        return;
    }

    const int pair = bid - 52;
    if (pair >= T * T) return;
    __shared__ float s_z[16];
    __shared__ float s_h[48];
    gfloat* pf_cache = desc_ptr<gfloat*>(desc, TD_PF_CACHE) + static_cast<int64_t>(pair) * 192;
    int a = pair / T;
    int b = pair - a * T;
    int ga = type_ids[a];
    int gb = type_ids[b];
    if (tid < 8) {
        float ta = flat_p[cfg->off_type_emb + ga * 8 + tid];
        s_z[tid] = ta;
        pf_cache[16 + tid] = ta;
    } else if (tid < 16) {
        float tb = flat_p[cfg->off_type_emb + gb * 8 + (tid - 8)];
        s_z[tid] = tb;
        pf_cache[16 + tid] = tb;
    }
    __syncthreads();

    if (tid < 48) {
        const gfloat* w0 = flat_p + cfg->off_pf_w0;
        float g = 0.0f, v = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float zk = s_z[k];
            g = fmaf(zk, w0[k * 96 + tid],      g);
            v = fmaf(zk, w0[k * 96 + 48 + tid], v);
        }
        float h = (g * sigmoid_f32(g)) * v;
        s_h[tid] = h;
        pf_cache[32 + tid]  = g;
        pf_cache[80 + tid]  = v;
        pf_cache[128 + tid] = h;
    }
    __syncthreads();

    if (tid < 32) {
        pf_l2_split_k4_w32(s_h, flat_p + cfg->off_pf_w1, s_z, s_z + 8, pf_cache, tid);
    }
}

namespace {

/* ===========================================================================
 * Templated F1 Core: SN12-IW (BLK_T=384, 48 edges/iter) & SN6-IW (BLK_T=192, 24 edges/iter)
 *   - 1-barrier fused setup (metadata + radial weights + PF_CACHE + a1/a2/wp)
 *   - Separate s_out[WARPS][40] -> 0 barrier before warp dump, Warp-0 fold directly into K03
 *   - 6-barrier ping-pong Intra-Warp FittingNet (down from 12 barriers!)
 *   - Persistent RoF1Persist across K04 -> K05 skips ALL forward recomputation!
 * =========================================================================== */
template <int BLK_T>
__device__ __forceinline__ void f1_fwd_bwd1_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    constexpr int WARPS          = BLK_T / 32;
    constexpr int EDGES_PER_ITER = BLK_T / 8;
    constexpr int COLS_PER_WARP  = 96 / WARPS;
    constexpr int WARPS_72       = (BLK_T == 384) ? 9 : 5;

    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;
    const int ch      = tid & 7;
    const int b       = idx / nat;
    const int a       = idx - b * nat;
    const bool save_planes   = (mode & TR_MODE_EVAL_ONLY) == 0;
    const bool load_sched    = (mode & TR_MODE_LOAD_SCHED) != 0;
    const bool is_merged     = (mode & TR_MODE_IS_MERGED) != 0;
    const bool single_merged = is_merged && (B == 1);

    /* Persistent per-atom metadata + s_out + persistent Readout state */
    __shared__ float s_m[40];
    __shared__ float s_desc[72];
    __shared__ float s_gdesc[72];
    __shared__ float s_out[WARPS][40];
    __shared__ RoF1Persist ro_p;
    __shared__ int   s_lo, s_hi, s_fid, s_ti, s_skip_atom;
    __shared__ float s_amask, s_div0, s_divp, s_inv_d0, s_inv_dp;

    /* Overlaid per-phase work arena (~5.1 KiB max) */
    __shared__ union {
        struct {
            float freq[16];
            fvec4 w1p[8][25];
            float w1[24][9];
            float pf_gb[16][17];
        } k02;
        struct {
            float buf[2][96];
            float head[12];
        } k04;
        RoF1Work ro_w;
    } u;

    const gfloat* flat_p    = desc_ptr<const gfloat*>(desc, TD_FLAT_P);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* pf_c      = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
    const bool pf_in_lds    = (T <= 4);

    /* Step 0 (Fused 1-barrier setup): snapshot/sched + atom metadata + radial weights + PF + a1/a2/wp! */
    if (idx == 0) {
        int32_t raw_step = 0, clamped = 0;
        if (save_planes || load_sched) {
            raw_step = desc_ptr<const gint32*>(desc, TD_STEP_IDX)[0];
            clamped = raw_step;
            if (clamped < 0) clamped = 0;
            if (clamped > cfg->max_step) clamped = cfg->max_step;
        }
        if (save_planes && tid == 0) {
            gTrainStepSnapshot* snap = desc_ptr<gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
            const gfloat* lr_s  = desc_ptr<const gfloat*>(desc, TD_LR_SCHED);
            const gfloat* ss_s  = desc_ptr<const gfloat*>(desc, TD_STEP_SIZE_SCHED);
            const gfloat* bc2_s = desc_ptr<const gfloat*>(desc, TD_INV_SQRT_BC2_SCHED);
            const gfloat* pe_s  = desc_ptr<const gfloat*>(desc, TD_PREF_E_SCHED);
            const gfloat* pf_s  = desc_ptr<const gfloat*>(desc, TD_PREF_F_SCHED);
            int p_idx = load_sched ? clamped : 0;
            snap->raw_step       = raw_step;
            snap->prev_nonfinite = desc_ptr<const gint32*>(desc, TD_NONFINITE)[0];
            snap->lr             = lr_s[clamped];
            snap->step_size      = ss_s[clamped];
            snap->inv_sqrt_bc2   = bc2_s[clamped];
            snap->pref_e         = pe_s[p_idx];
            snap->pref_f         = pf_s[p_idx];
            snap->pad0           = 0;
        }
        if (load_sched) {
            const gint32* f_sched = desc_ptr<const gint32*>(desc, TD_FRAME_SCHED);
            gint32* batch_fids    = desc_ptr<gint32*>(desc, TD_BATCH_FIDS);
            for (int64_t bi = tid; bi < static_cast<int64_t>(B); bi += BLK_T) {
                batch_fids[bi] = f_sched[static_cast<int64_t>(clamped) * B + bi];
            }
        }
    }

    if (tid == 0) {
        int fid;
        if (load_sched) {
            int32_t clamped = desc_ptr<const gint32*>(desc, TD_STEP_IDX)[0];
            if (clamped < 0) clamped = 0;
            if (clamped > cfg->max_step) clamped = cfg->max_step;
            fid = desc_ptr<const gint32*>(desc, TD_FRAME_SCHED)[static_cast<int64_t>(clamped) * B + b];
        } else {
            fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        }
        int skip_a = 0;
        if (single_merged) {
            int n_true = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (a >= n_true) skip_a = 1;
        }
        s_skip_atom = skip_a;
        s_fid = fid;
        if (!skip_a) {
            int64_t fa = static_cast<int64_t>(fid) * nat + a;
            int32_t ti;
            float amask;
            if (is_merged) {
                ti    = desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[fa];
                amask = desc_ptr<const gfloat*>(desc, TD_ATOM_MASK_SRC)[fa];
            } else {
                ti    = desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[a];
                amask = 1.0f;
            }
            float div0 = desc_ptr<const gfloat*>(desc, TD_DIV0_SRC)[fa];
            float divp = desc_ptr<const gfloat*>(desc, TD_DIVP_SRC)[fa];
            desc_ptr<gint32*>(desc, TD_B_ATYPE)[idx] = ti;
            desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx] = amask;
            desc_ptr<gfloat*>(desc, TD_B_DIV0)[idx]  = div0;
            desc_ptr<gfloat*>(desc, TD_B_DIVP)[idx]  = divp;
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            s_ti = ti;
            s_amask  = amask;
            s_div0   = div0;
            s_divp   = divp;
            s_inv_d0 = 1.0f / div0;
            s_inv_dp = 1.0f / divp;
        } else {
            desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx] = 0.0f;
            desc_ptr<gdouble*>(desc, TD_ATOM_E)[idx] = 0.0;
        }
    }

    /* Independent read-only weight staging overlaps with tid==0 metadata (eliminates Barrier #2!) */
    load_radial_weights_lds_ge192(flat_p, cfg, u.k02.freq, u.k02.w1p, u.k02.w1, tid);
    if (pf_in_lds) {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k02.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        ro_p.a1[r][c] = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        ro_p.a2[r][c] = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
    }
    if (tid < 8) {
        ro_p.wp[tid >> 1][tid & 1] = flat_p[cfg->off_wp2 + tid];
    }
    __syncthreads();
    if (s_skip_atom) return;

    /* -----------------------------------------------------------------------
     * Phase 1 (K02): Register-Accumulated Warp-XOR Edge Forward (48 or 24 edges/iter, gvec4 u_invr!)
     * ----------------------------------------------------------------------- */
    {
        const int lo = s_lo, hi = s_hi;
        const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
        const int64_t jet_base = static_cast<int64_t>(b) * emax;
        const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
        const gfloat* r_p      = desc_ptr<const gfloat*>(desc, TD_R);
        const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
        const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
        gvec2* edge_jet_v2     = reinterpret_cast<gvec2*>(desc_ptr<gfloat*>(desc, TD_EDGE_JET));
        const float fk0 = u.k02.freq[ch];
        const float fk1 = u.k02.freq[ch + 8];

        float acc_s0 = 0.0f;
        float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;
        for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
            if (p_base + (warp_id << 2) >= hi) break;
            int p = p_base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? env_p[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);

            float r   = valid ? r_p[ep] : 1.0f;
            fvec4 ui  = valid ? uinv_v4[ep] : zero_v4();
            int pid   = valid ? pid_p[ep] : 0;

            float r0, dr0, cz0, fsz0, r1, dr1, cz1, fsz1;
            bessel_eval<false>(r, fk0, valid, r0, dr0, cz0, fsz0);
            bessel_eval<false>(r, fk1, valid, r1, dr1, cz1, fsz1);

            float rad, drad_dr;
            rad_mlp_fwd_jvp_dual_8(
                r0, r1, dr0, dr1, ch, u.k02.w1p, u.k02.w1, rad, drad_dr
            );
            if (valid) {
                fvec2 jv = {rad, drad_dr};
                edge_jet_v2[(jet_base + p) * 8 + ch] = jv;
            }

            float gam = 0.0f, bet = 0.0f;
            if (valid) {
                if (pf_in_lds) {
                    gam = u.k02.pf_gb[pid][ch];
                    bet = u.k02.pf_gb[pid][8 + ch];
                } else {
                    const gfloat* pfp = pf_c + static_cast<int64_t>(pid) * 192;
                    gam = pfp[ch];
                    bet = pfp[8 + ch];
                }
            }
            float phi = valid ? (fmaf(rad, gam, bet) * env) : 0.0f;

            acc_s0 += phi;
            float h_l = valid ? (harmonic_lane(ch, ui.x, ui.y, ui.z) * env) : 0.0f;
            acc_a0 = fmaf(h_l, shfl_8(phi, 0), acc_a0);
            acc_a1 = fmaf(h_l, shfl_8(phi, 1), acc_a1);
            acc_a2 = fmaf(h_l, shfl_8(phi, 2), acc_a2);
            acc_a3 = fmaf(h_l, shfl_8(phi, 3), acc_a3);
        }

        acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
        acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
        acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
        acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
        acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);

        /* s_out is outside union u -> zero barrier needed before warp write! */
        if (lane < 8) {
            s_out[warp_id][lane] = acc_s0;
            s_out[warp_id][8 + lane * 4 + 0] = acc_a0;
            s_out[warp_id][8 + lane * 4 + 1] = acc_a1;
            s_out[warp_id][8 + lane * 4 + 2] = acc_a2;
            s_out[warp_id][8 + lane * 4 + 3] = acc_a3;
        }
        __syncthreads();
    }

    /* -----------------------------------------------------------------------
     * Phase 2 (Warp-0 Fold + K03): Warp 0 folds s_out -> s_m (gvec4 TD_M_BUF) & runs K03 directly!
     * ----------------------------------------------------------------------- */
    if (warp_id == 0) {
        auto fold_col = [&](int c) -> float {
            if constexpr (WARPS == 12) {
                float s0 = ((s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]));
                float s1 = ((s_out[4][c] + s_out[5][c]) + (s_out[6][c] + s_out[7][c]));
                float s2 = ((s_out[8][c] + s_out[9][c]) + (s_out[10][c] + s_out[11][c]));
                return (s0 + s1) + s2;
            } else {
                return ((s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]))
                     + (s_out[4][c] + s_out[5][c]);
            }
        };
        float inv_d0 = s_inv_d0, inv_dp = s_inv_dp;
        s_m[lane] = fold_col(lane) * ((lane < 8) ? inv_d0 : inv_dp);
        if (lane < 8) {
            s_m[32 + lane] = fold_col(32 + lane) * inv_dp;
        }
        __syncwarp(0xffffffffu);
        if (save_planes && lane < 10) {
            gvec4* dst_m = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_M_BUF) + static_cast<int64_t>(idx) * 40);
            int o = lane * 4;
            fvec4 mv = { s_m[o + 0], s_m[o + 1], s_m[o + 2], s_m[o + 3] };
            dst_m[lane] = mv;
        }
        readout_fwd_w32(
            s_m,
            desc_ptr<const gfloat*>(desc, TD_MEAN),
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            desc_ptr<const gfloat*>(desc, TD_T_ACT_EMB),
            s_div0, s_divp, s_ti,
            ro_p, s_desc, lane
        );
    }
    __syncthreads();

    if (save_planes && tid < 18) {
        gvec4* dst_d = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DESC) + static_cast<int64_t>(idx) * 72);
        int o = tid * 4;
        fvec4 dv = { s_desc[o + 0], s_desc[o + 1], s_desc[o + 2], s_desc[o + 3] };
        dst_d[tid] = dv;
    }

    /* -----------------------------------------------------------------------
     * Phase 3 (K04): 6-Barrier Ping-Pong Intra-Warp FittingNet Forward + Bwd1
     * ----------------------------------------------------------------------- */
    {
        const gfloat* fit_wt   = desc_ptr<const gfloat*>(desc, TD_FIT_WT);
        const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
        const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
        const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
        const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
        const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const int64_t atom_off = static_cast<int64_t>(idx) * 96;
        gvec2* sc0_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC0 * stride_n) : nullptr;
        gvec2* sc1_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC1 * stride_n) : nullptr;
        gvec2* sc2_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC2 * stride_n) : nullptr;
        const float amask      = s_amask;
        const int c_in_warp    = lane & (COLS_PER_WARP - 1);
        const int k_slice      = (BLK_T == 384) ? (lane >> 3) : (lane >> 4);
        const int col          = warp_id * COLS_PER_WARP + c_in_warp;

        float h0 = 0.0f, s01 = 0.0f, s02 = 0.0f;
        float h1 = 0.0f, s11 = 0.0f, s12 = 0.0f;
        float h2 = 0.0f, s21 = 0.0f, s22 = 0.0f;

        /* Layer 0 Forward: s_desc[0..71] -> u.k04.buf[0][0..95] (1 barrier!) */
        float b0_i = (k_slice == 0) ? flat_p[cfg->off_fit_b0 + col] : 0.0f;
        float z0   = fit_iw_pk4<18, 96, BLK_T>(s_desc, w0_k4, k_slice, col, b0_i);
        if (k_slice == 0) {
            silu_d012(z0, h0, s01, s02);
            h0 *= amask;
            u.k04.buf[0][col] = h0;
            if (save_planes) {
                planes[FP_H0 * stride_n + atom_off + col] = h0;
            }
        }
        __syncthreads();

        /* Layer 1 Forward: buf[0] -> buf[1] (1 barrier!) */
        float b1_i = (k_slice == 0) ? flat_p[cfg->off_fit_b1 + col] : 0.0f;
        float z1   = fit_iw_pk4<24, 96, BLK_T>(u.k04.buf[0], w1_k4, k_slice, col, b1_i);
        if (k_slice == 0) {
            float t1;
            silu_d012(z1, t1, s11, s12);
            h1 = fmaf(t1, amask, h0);
            u.k04.buf[1][col] = h1;
            if (save_planes) {
                planes[FP_H1 * stride_n + atom_off + col] = h1;
            }
        }
        __syncthreads();

        /* Layer 2 Forward + Head + Layer 2 Bwd1: buf[1] -> buf[0] (1 barrier!) */
        float b2_i = (k_slice == 0) ? flat_p[cfg->off_fit_b2 + col] : 0.0f;
        float z2   = fit_iw_pk4<24, 96, BLK_T>(u.k04.buf[1], w2_k4, k_slice, col, b2_i);
        float gh2  = 0.0f;
        float ew   = 0.0f;
        if (k_slice == 0) {
            float w3_val = flat_p[cfg->off_fit_w3 + col];
            float t2;
            silu_d012(z2, t2, s21, s22);
            h2 = fmaf(t2, amask, h1);
            if (save_planes) {
                planes[FP_H2 * stride_n + atom_off + col] = h2;
            }
            ew  = h2 * w3_val;
            gh2 = w3_val * amask;
            float gz2 = gh2 * s21;
            u.k04.buf[0][col] = gz2;
            if (save_planes) {
                fvec2 sc2_v = {s21, gh2 * s22};
                sc2_v2[atom_off + col] = sc2_v;
                planes[FP_GZ2 * stride_n + atom_off + col] = gz2;
            }
        }
        /* Convergent full-warp head reduction (k_slice > 0 contribute 0.0f) */
        ew += __shfl_xor_sync(0xffffffffu, ew, 1);
        ew += __shfl_xor_sync(0xffffffffu, ew, 2);
        ew += __shfl_xor_sync(0xffffffffu, ew, 4);
        if constexpr (BLK_T == 192) {
            ew += __shfl_xor_sync(0xffffffffu, ew, 8);
        }
        if (lane == 0) {
            u.k04.head[warp_id] = ew;
        }
        __syncthreads();

        if (tid == 0) {
            float s0, s1, s2;
            if constexpr (WARPS == 12) {
                s0 = (u.k04.head[0] + u.k04.head[1]) + (u.k04.head[2] + u.k04.head[3]);
                s1 = (u.k04.head[4] + u.k04.head[5]) + (u.k04.head[6] + u.k04.head[7]);
                s2 = (u.k04.head[8] + u.k04.head[9]) + (u.k04.head[10] + u.k04.head[11]);
            } else {
                s0 = u.k04.head[0] + u.k04.head[1];
                s1 = u.k04.head[2] + u.k04.head[3];
                s2 = u.k04.head[4] + u.k04.head[5];
            }
            float y_sum = ((s0 + s1) + s2) + flat_p[cfg->off_fit_b3];
            const gdouble* out_bias = desc_ptr<const gdouble*>(desc, TD_OUT_BIAS);
            double ob = (amask > 0.0f) ? out_bias[s_ti] : 0.0;
            desc_ptr<gdouble*>(desc, TD_ATOM_E)[idx] = (static_cast<double>(y_sum) + ob) * static_cast<double>(amask);
        }

        /* Layer 1 Bwd1: buf[0] -> buf[1] (gh2 pre-folded only on k_slice==0; 1 barrier!) */
        float gh1_val = fit_iw_pk4<24, 96, BLK_T>(u.k04.buf[0], w2t_k4, k_slice, col, (k_slice == 0) ? gh2 : 0.0f);
        float gh1 = 0.0f;
        if (k_slice == 0) {
            gh1 = gh1_val;
            float gz1 = gh1 * s11;
            u.k04.buf[1][col] = gz1;
            if (save_planes) {
                fvec2 sc1_v = {s11, gh1 * s12};
                sc1_v2[atom_off + col] = sc1_v;
                planes[FP_GZ1 * stride_n + atom_off + col] = gz1;
            }
        }
        __syncthreads();

        /* Layer 0 Bwd1: buf[1] -> buf[0] (gh1 pre-folded only on k_slice==0; 1 barrier!) */
        float gh0_val = fit_iw_pk4<24, 96, BLK_T>(u.k04.buf[1], w1t_k4, k_slice, col, (k_slice == 0) ? gh1 : 0.0f);
        if (k_slice == 0) {
            float gz0 = gh0_val * s01;
            u.k04.buf[0][col] = gz0;
            if (save_planes) {
                fvec2 sc0_v = {s01, gh0_val * s02};
                sc0_v2[atom_off + col] = sc0_v;
                planes[FP_GZ0 * stride_n + atom_off + col] = gz0;
            }
        }
        __syncthreads();

        /* Input Bwd1: buf[0] -> s_gdesc[0..71] (warp-uniform warp_id < WARPS_72; 1 barrier!) */
        if (warp_id < WARPS_72) {
            float gd_val = fit_iw_pk4<24, 72, BLK_T>(u.k04.buf[0], w0t_k4, k_slice, col, 0.0f);
            if (k_slice == 0 && col < 72) {
                s_gdesc[col] = (col < 70) ? gd_val : 0.0f;
            }
        }
        __syncthreads();
    }

    /* Non-zero warps exit immediately; Warp 0 stores gvec4 TD_G_DESC & runs K05! */
    if (warp_id != 0) return;

    if (save_planes && lane < 18) {
        gvec4* dst_gd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx) * 72);
        int o = lane * 4;
        fvec4 gv = { s_gdesc[o + 0], s_gdesc[o + 1], s_gdesc[o + 2], s_gdesc[o + 3] };
        dst_gd[lane] = gv;
    }

    /* -----------------------------------------------------------------------
     * Phase 4 (K05): Warp-0-Only Persistent Readout 1st-Order Backward -> TD_G_RED[idx, 48]
     * ----------------------------------------------------------------------- */
    readout_bwd1_w32(
        s_m, s_gdesc,
        desc_ptr<const gfloat*>(desc, TD_INV_STD),
        s_amask, s_inv_d0, s_inv_dp,
        ro_p, u.ro_w, lane
    );

    if (lane < 12) {
        gvec4* dst_gr = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_RED) + static_cast<int64_t>(idx) * 48);
        int o = lane * 4;
        fvec4 v = { u.ro_w.gred[o + 0], u.ro_w.gred[o + 1], u.ro_w.gred[o + 2], u.ro_w.gred[o + 3] };
        dst_gr[lane] = v;
    }
}

}  // namespace

/* F1 Entrypoint 1: 384T SN12-IW (A01/A08 default) */
extern "C" __global__ __launch_bounds__(DPA4C_V3_F1_BLOCK_THREADS)
void dpa4c_v3_f1_fwd_bwd1(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_fwd_bwd1_impl<DPA4C_V3_F1_BLOCK_THREADS>(desc, N, nat, emax, B, T, mode);
}

/* F1 Entrypoint 2: 192T SN6-IW (G06 default / A/B sweepable) */
extern "C" __global__ __launch_bounds__(DPA4C_V3_F1_SN6_BLOCK_THREADS)
void dpa4c_v3_f1_sn6_fwd_bwd1(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_fwd_bwd1_impl<DPA4C_V3_F1_SN6_BLOCK_THREADS>(desc, N, nat, emax, B, T, mode);
}

/* ===========================================================================
 * F2 (K06): 1-Thread-Per-Edge Dual-Direction Edge Bwd1 Force + Exact FP64 EnergyLoss (gE, gF)
 *   - 1-barrier fused setup (independent G_RED/PF loads overlapped with fid/row_ptr lookup!)
 *   - Single LSU_LD_B128 gvec4{ux,uy,uz,inv_r} + zero-gather pid_ji = (pid_ij - ti*T)*T + ti
 *   - Bank-conflict-free s_pf_gb[16][17] + 96 B warp-XOR FP64 force reduction
 * Grid: (N + B) [or (N) in EVAL_ONLY], Block: 128
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(128)
void dpa4c_v3_f2_edge_force_loss(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const gTrainStepSnapshot* snap = desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
    const gint32* batch_fids       = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS);
    const bool is_merged           = (mode & TR_MODE_IS_MERGED) != 0;
    const bool single_merged       = is_merged && (B == 1);

    /* CTAs N..N+B-1: Deterministic FP64 energy reduction -> gE[b] (warp-XOR + 1-barrier 4-warp fold!) */
    if (bid >= N) {
        int b = bid - N;
        if (b >= B) return;
        __shared__ double s_ew[4];
        int fid = batch_fids[b];
        int a_lim = nat;
        if (single_merged) {
            int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (nt < a_lim) a_lim = nt;
        }
        const gdouble* atom_e = desc_ptr<const gdouble*>(desc, TD_ATOM_E) + static_cast<int64_t>(b) * nat;
        double acc = 0.0;
        for (int64_t a = tid; a < static_cast<int64_t>(a_lim); a += 128) {
            acc += atom_e[a];
        }
        acc = sum_32_f64(acc);
        if (lane == 0) s_ew[warp_id] = acc;
        __syncthreads();
        if (tid == 0) {
            double v = (s_ew[0] + s_ew[1]) + (s_ew[2] + s_ew[3]);
            double e_lbl = desc_ptr<const gdouble*>(desc, TD_ENERGY_LBL)[fid];
            double nat_f = is_merged
                ? static_cast<double>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid])
                : static_cast<double>(nat);
            double pe = static_cast<double>(snap->pref_e);
            double gE_val = (nat_f > 0.0)
                ? (((2.0 * pe) / (static_cast<double>(B) * nat_f)) * (v - e_lbl))
                : static_cast<double>(0.0f / 0.0f);
            desc_ptr<gfloat*>(desc, TD_GE)[b] = static_cast<float>(gE_val);
        }
        return;
    }

    const int idx = bid;
    const int b = idx / nat;
    const int a = idx - b * nat;
    const int atom_base = b * nat;

    __shared__ float  s_gi_ang[8][4];
    __shared__ float  s_gi_s0[8];
    __shared__ float  s_pf_gb[16][17];
    __shared__ float  s_gi_d0, s_gi_dp, s_amask;
    __shared__ int    s_lo, s_hi, s_fid, s_ti, s_skip_atom;
    __shared__ double s_f_w[3][4];  /* 96 B (down from 3,072 B!) */

    /* Fused 1-barrier setup: all independent idx/PF loads run in parallel with tid==0 fid/row_ptr lookup! */
    const gfloat* g_red_all = desc_ptr<const gfloat*>(desc, TD_G_RED);
    const gfloat* gi_p      = g_red_all + static_cast<int64_t>(idx) * 48;
    const gvec4*  gi_v4     = reinterpret_cast<const gvec4*>(gi_p);
    const gfloat* pf_c      = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);

    if (tid == 0) {
        int fid = batch_fids[b];
        int skip_a = 0;
        if (single_merged) {
            int n_true = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (a >= n_true) skip_a = 1;
        }
        s_skip_atom = skip_a;
        s_fid = fid;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            s_ti = desc_ptr<const gint32*>(desc, TD_B_ATYPE)[idx];
            s_amask = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx];
            s_gi_d0 = gi_p[40];
            s_gi_dp = gi_p[41];
        } else {
            fvec4 z4 = zero_v4();
            if (mode & TR_MODE_SAVE_FPRED) {
                reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_F_PRED))[idx] = z4;
            }
            if ((mode & TR_MODE_EVAL_ONLY) == 0) {
                reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_GF))[idx] = z4;
            }
        }
    }
    if (tid < 10 && (!single_merged || desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx] > 0.0f)) {
        fvec4 v = gi_v4[tid];
        if (tid < 8) {
            s_gi_ang[tid][0] = v.x; s_gi_ang[tid][1] = v.y;
            s_gi_ang[tid][2] = v.z; s_gi_ang[tid][3] = v.w;
        } else {
            int o = (tid - 8) * 4;
            s_gi_s0[o + 0] = v.x; s_gi_s0[o + 1] = v.y;
            s_gi_s0[o + 2] = v.z; s_gi_s0[o + 3] = v.w;
        }
    }
    if (T <= 4) {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += 128) {
            s_pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    __syncthreads();
    if (s_skip_atom) return;

    /* 1-Thread-Per-Edge Force Pass: gvec4 u_invr + zero b_atype[j] gather + staged 4x gvec4 jet */
    const int lo = s_lo, hi = s_hi, ti = s_ti;
    const int ti_T = ti * T;
    const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
    const int64_t jet_base = static_cast<int64_t>(b) * emax;
    const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
    const gfloat* denv_p   = desc_ptr<const gfloat*>(desc, TD_DENV);
    const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
    const gint32* src_p    = desc_ptr<const gint32*>(desc, TD_SRC);
    const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
    const gvec4* edge_jet_v4 = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET));
    const float   sqrt3    = 1.7320508075688772f;
    const bool    single_type = (T == 1);
    const bool    pf_in_lds   = (T <= 4);

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    for (int p = lo + tid; p < hi; p += 128) {
        int64_t ep = e_base + p;
        float env = env_p[ep];
        if (!(env > 0.0f)) continue;
        int j_local = src_p[ep];
        if (j_local == a) continue;  /* preserve A08 periodic self-image force exclusion! */

        int j = atom_base + j_local;
        int pid_ij = single_type ? 0 : pid_p[ep];
        int tj     = single_type ? 0 : (pid_ij - ti_T);
        int pid_ji = single_type ? 0 : (tj * T + ti);
        bool same_pair = single_type || (pid_ji == pid_ij);

        fvec4 ui   = uinv_v4[ep];
        float ux   = ui.x, uy = ui.y, uz = ui.z, inv_r = ui.w;
        float denv = denv_p[ep];

        const gvec4*  jet_v4 = edge_jet_v4 + (jet_base + p) * 4;
        const gfloat* gj_p   = g_red_all + static_cast<int64_t>(j) * 48;
        const gvec4*  gj_v4  = reinterpret_cast<const gvec4*>(gj_p);
        const gfloat* pfp_ij = pf_c + static_cast<int64_t>(pid_ij) * 192;
        const gfloat* pfp_ji = pf_c + static_cast<int64_t>(pid_ji) * 192;

        /* Step 1: Load channels 0..3 via 2x LSU_LD_B128 */
        fvec4 j01 = jet_v4[0];
        fvec4 j23 = jet_v4[1];
        float raw1_0, raw1_1, raw1_2, raw1_3, raw2_0, raw2_1, raw2_2, raw2_3;
        #define F2_STAGE_RAW4(C_IDX, RAD_V, OUT1, OUT2) do { \
            float gm1_ = pf_in_lds ? s_pf_gb[pid_ij][(C_IDX)]     : pfp_ij[(C_IDX)]; \
            float bt1_ = pf_in_lds ? s_pf_gb[pid_ij][8 + (C_IDX)] : pfp_ij[8 + (C_IDX)]; \
            float r1_  = fmaf((RAD_V), gm1_, bt1_); \
            (OUT1) = r1_; \
            if (same_pair) { \
                (OUT2) = r1_; \
            } else { \
                float gm2_ = pf_in_lds ? s_pf_gb[pid_ji][(C_IDX)]     : pfp_ji[(C_IDX)]; \
                float bt2_ = pf_in_lds ? s_pf_gb[pid_ji][8 + (C_IDX)] : pfp_ji[8 + (C_IDX)]; \
                (OUT2) = fmaf((RAD_V), gm2_, bt2_); \
            } \
        } while (0)
        F2_STAGE_RAW4(0, j01.x, raw1_0, raw2_0);
        F2_STAGE_RAW4(1, j01.z, raw1_1, raw2_1);
        F2_STAGE_RAW4(2, j23.x, raw1_2, raw2_2);
        F2_STAGE_RAW4(3, j23.z, raw1_3, raw2_3);
        #undef F2_STAGE_RAW4

        /* Step 2: Single-pass l=0..7 harmonic contraction + angular gradient */
        float env2 = env * env;
        float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
        float h2_0 = 0.0f, h2_1 = 0.0f, h2_2 = 0.0f, h2_3 = 0.0f;
        float gux = 0.0f, guy = 0.0f, guz = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float bl = harmonic_lane(l, ux, uy, uz);
            float sgn = (l < 3) ? -1.0f : 1.0f;
            float bneg = sgn * bl;
            float g0 = s_gi_ang[l][0], g1 = s_gi_ang[l][1], g2 = s_gi_ang[l][2], g3 = s_gi_ang[l][3];
            fvec4 gj = gj_v4[l];
            h1_0 = fmaf(bl, g0, h1_0);     h1_1 = fmaf(bl, g1, h1_1);
            h1_2 = fmaf(bl, g2, h1_2);     h1_3 = fmaf(bl, g3, h1_3);
            h2_0 = fmaf(bneg, gj.x, h2_0); h2_1 = fmaf(bneg, gj.y, h2_1);
            h2_2 = fmaf(bneg, gj.z, h2_2); h2_3 = fmaf(bneg, gj.w, h2_3);
            float gb1 = env2 * (raw1_0 * g0 + raw1_1 * g1 + raw1_2 * g2 + raw1_3 * g3);
            float gb2 = env2 * (raw2_0 * gj.x + raw2_1 * gj.y + raw2_2 * gj.z + raw2_3 * gj.w);
            float cb  = gb1 + sgn * gb2;
            if (l == 0) {
                gux += cb;
            } else if (l == 1) {
                guy += cb;
            } else if (l == 2) {
                guz += cb;
            } else if (l == 3) {
                gux = fmaf(sqrt3 * uy, cb, gux);
                guy = fmaf(sqrt3 * ux, cb, guy);
            } else if (l == 4) {
                guy = fmaf(sqrt3 * uz, cb, guy);
                guz = fmaf(sqrt3 * uy, cb, guz);
            } else if (l == 5) {
                gux = fmaf(-ux, cb, gux);
                guy = fmaf(-uy, cb, guy);
                guz = fmaf(2.0f * uz, cb, guz);
            } else if (l == 6) {
                gux = fmaf(sqrt3 * uz, cb, gux);
                guz = fmaf(sqrt3 * ux, cb, guz);
            } else {
                gux = fmaf(sqrt3 * ux, cb, gux);
                guy = fmaf(-sqrt3 * uy, cb, guy);
            }
        }

        /* Step 3: Combined radial + envelope gradient over c=0..7 */
        fvec4 gj_s0_lo = gj_v4[8];
        fvec4 gj_s0_hi = gj_v4[9];
        fvec4 gj_div   = gj_v4[10];
        float g_env_sum = 0.0f;
        float g_r_rad   = 0.0f;
        #define F2_ACC_CH_ANG_STAGED(C_IDX, RAW1V, RAW2V, DRAD_V, H1V, H2V, GJS0) do { \
            float gm1_ = pf_in_lds ? s_pf_gb[pid_ij][(C_IDX)] : pfp_ij[(C_IDX)]; \
            float gm2_ = same_pair ? gm1_ : (pf_in_lds ? s_pf_gb[pid_ji][(C_IDX)] : pfp_ji[(C_IDX)]); \
            float amp1_ = (RAW1V) * env; \
            float amp2_ = (RAW2V) * env; \
            float g_amp1_ = s_gi_s0[(C_IDX)] + env * (H1V); \
            float g_amp2_ = (GJS0) + env * (H2V); \
            g_env_sum = fmaf(g_amp1_, (RAW1V), fmaf(amp1_, (H1V), g_env_sum)); \
            g_env_sum = fmaf(g_amp2_, (RAW2V), fmaf(amp2_, (H2V), g_env_sum)); \
            float g_rad_tot_ = (g_amp1_ * gm1_ + g_amp2_ * gm2_) * env; \
            g_r_rad = fmaf(g_rad_tot_, (DRAD_V), g_r_rad); \
        } while (0)
        F2_ACC_CH_ANG_STAGED(0, raw1_0, raw2_0, j01.y, h1_0, h2_0, gj_s0_lo.x);
        F2_ACC_CH_ANG_STAGED(1, raw1_1, raw2_1, j01.w, h1_1, h2_1, gj_s0_lo.y);
        F2_ACC_CH_ANG_STAGED(2, raw1_2, raw2_2, j23.y, h1_2, h2_2, gj_s0_lo.z);
        F2_ACC_CH_ANG_STAGED(3, raw1_3, raw2_3, j23.w, h1_3, h2_3, gj_s0_lo.w);
        #undef F2_ACC_CH_ANG_STAGED

        fvec4 j45 = jet_v4[2];
        fvec4 j67 = jet_v4[3];
        #define F2_ACC_CH_SCALAR(C_IDX, RAD_V, DRAD_V, GJS0) do { \
            float gm1_ = pf_in_lds ? s_pf_gb[pid_ij][(C_IDX)]     : pfp_ij[(C_IDX)]; \
            float bt1_ = pf_in_lds ? s_pf_gb[pid_ij][8 + (C_IDX)] : pfp_ij[8 + (C_IDX)]; \
            float raw1_ = fmaf((RAD_V), gm1_, bt1_); \
            float gm2_, raw2_; \
            if (same_pair) { \
                gm2_ = gm1_; raw2_ = raw1_; \
            } else { \
                gm2_ = pf_in_lds ? s_pf_gb[pid_ji][(C_IDX)]     : pfp_ji[(C_IDX)]; \
                float bt2_ = pf_in_lds ? s_pf_gb[pid_ji][8 + (C_IDX)] : pfp_ji[8 + (C_IDX)]; \
                raw2_ = fmaf((RAD_V), gm2_, bt2_); \
            } \
            float g_amp1_ = s_gi_s0[(C_IDX)]; \
            float g_amp2_ = (GJS0); \
            g_env_sum = fmaf(g_amp2_, raw2_, fmaf(g_amp1_, raw1_, g_env_sum)); \
            float g_rad_tot_ = (g_amp1_ * gm1_ + g_amp2_ * gm2_) * env; \
            g_r_rad = fmaf(g_rad_tot_, (DRAD_V), g_r_rad); \
        } while (0)
        F2_ACC_CH_SCALAR(4, j45.x, j45.y, gj_s0_hi.x);
        F2_ACC_CH_SCALAR(5, j45.z, j45.w, gj_s0_hi.y);
        F2_ACC_CH_SCALAR(6, j67.x, j67.y, gj_s0_hi.z);
        F2_ACC_CH_SCALAR(7, j67.z, j67.w, gj_s0_hi.w);
        #undef F2_ACC_CH_SCALAR

        float gj_d0 = gj_div.x;
        float gj_dp = gj_div.y;
        float g_env_tot = 2.0f * env * (s_gi_d0 + gj_d0)
                        + 4.0f * env * env * env * (s_gi_dp + gj_dp)
                        + g_env_sum;
        float g_r_comb = g_env_tot * denv + g_r_rad;
        float gdu = gux * ux + guy * uy + guz * uz;
        fx_acc += static_cast<double>(g_r_comb * ux + (gux - gdu * ux) * inv_r);
        fy_acc += static_cast<double>(g_r_comb * uy + (guy - gdu * uy) * inv_r);
        fz_acc += static_cast<double>(g_r_comb * uz + (guz - gdu * uz) * inv_r);
    }

    /* Degree-specialized deterministic FP64 reduction (<=32: 0-barrier; >32: warp-XOR first -> 96 B LDS!) */
    const int deg = hi - lo;
    double vx = sum_32_f64(fx_acc);
    double vy = sum_32_f64(fy_acc);
    double vz = sum_32_f64(fz_acc);
    if (deg <= 32) {
        if (tid != 0) return;
    } else if (deg <= 64) {
        if (warp_id < 2 && lane == 0) {
            s_f_w[0][warp_id] = vx;
            s_f_w[1][warp_id] = vy;
            s_f_w[2][warp_id] = vz;
        }
        __syncthreads();
        if (tid != 0) return;
        vx = s_f_w[0][0] + s_f_w[0][1];
        vy = s_f_w[1][0] + s_f_w[1][1];
        vz = s_f_w[2][0] + s_f_w[2][1];
    } else {
        if (lane == 0) {
            s_f_w[0][warp_id] = vx;
            s_f_w[1][warp_id] = vy;
            s_f_w[2][warp_id] = vz;
        }
        __syncthreads();
        if (tid != 0) return;
        vx = (s_f_w[0][0] + s_f_w[0][1]) + (s_f_w[0][2] + s_f_w[0][3]);
        vy = (s_f_w[1][0] + s_f_w[1][1]) + (s_f_w[1][2] + s_f_w[1][3]);
        vz = (s_f_w[2][0] + s_f_w[2][1]) + (s_f_w[2][2] + s_f_w[2][3]);
    }

    float am = s_amask;
    float fp0 = static_cast<float>(vx) * am;
    float fp1 = static_cast<float>(vy) * am;
    float fp2 = static_cast<float>(vz) * am;
    if (mode & TR_MODE_SAVE_FPRED) {
        fvec4 fp4 = {fp0, fp1, fp2, 0.0f};
        reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_F_PRED))[idx] = fp4;
    }
    if ((mode & TR_MODE_EVAL_ONLY) == 0) {
        double nat_f = is_merged
            ? static_cast<double>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[s_fid])
            : static_cast<double>(nat);
        double pf = static_cast<double>(snap->pref_f);
        double f_coef = (nat_f > 0.0)
            ? ((2.0 * pf) / (3.0 * static_cast<double>(B) * nat_f))
            : static_cast<double>(0.0f / 0.0f);
        const gdouble* flbl = desc_ptr<const gdouble*>(desc, TD_FORCE_LBL)
                            + (static_cast<int64_t>(s_fid) * nat + a) * 3;
        double dam = static_cast<double>(am);
        fvec4 gf4 = {
            static_cast<float>(f_coef * (vx * dam - flbl[0]) * dam),
            static_cast<float>(f_coef * (vy * dam - flbl[1]) * dam),
            static_cast<float>(f_coef * (vz * dam - flbl[2]) * dam),
            0.0f
        };
        reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_GF))[idx] = gf4;
    }
}

namespace {

/* Persistent F3 readout quantities (688 B; kept across K09 so K10 skips ALL JVP/forward recomputation!) */
struct RoF3Persist {
    float a1[4][4];
    float a2[4][4];
    float wp[4][2];
    float v[3][4];
    float dv[3][4];
    float t2[5][4];
    float dt2[5][4];
    float p[5], dp[5], q[5], dq[5];
    float u_p[2][4][3];
    float du_p[2][4][3];
};

/* Overlaid LDS scratch for K10 inside F3 union (1,184 B; eliminates da2_mc[5][16]!) */
struct RoF3Work {
    float gb1_s[62];
    float tgb_s[62];
    float gv[3][4];
    float tgv[3][4];
    float gp[5], tgp[5], gq[5], tgq[5];
    float gt[5][4];
    float tgt[5][4];
    float dwp_mc[5][8];
    float po[48];
};

/* Helper: Warp-0-Only Readout Tangent (K08: 32/32 full-lane v/dv + t2/dt2, pre-loaded a1/a2/wp, persistent output) */
__device__ __forceinline__ void readout_jvp_w32(
    const float* __restrict__ mb,
    const float* __restrict__ dmb,
    const float* __restrict__ dd,
    const gfloat* __restrict__ invs,
    RoF3Persist& rp,
    float* __restrict__ ob,
    int tid
) {
    /* Step 1 (32/32 lanes): v/dv (0..11) + t2/dt2 (12..31) + scalar M0/div/type_emb tangents */
    if (tid < 8) {
        ob[tid] = dmb[tid] * invs[tid];
    }
    if (tid < 10) {
        ob[62 + tid] = 0.0f;
    }
    if (tid == 0) {
        ob[60] = dd[0] * invs[60];
        ob[61] = dd[1] * invs[61];
    }
    if (tid < 12) {
        int co = tid >> 2, j = tid & 3;
        const float* mr  = mb  + 8 + co * 4;
        const float* dmr = dmb + 8 + co * 4;
        rp.v[co][j]  = mr[0]*rp.a1[0][j]  + mr[1]*rp.a1[1][j]  + mr[2]*rp.a1[2][j]  + mr[3]*rp.a1[3][j];
        rp.dv[co][j] = dmr[0]*rp.a1[0][j] + dmr[1]*rp.a1[1][j] + dmr[2]*rp.a1[2][j] + dmr[3]*rp.a1[3][j];
    } else {
        int q = tid - 12, mc = q >> 2, j = q & 3;
        const float* mr  = mb  + 20 + mc * 4;
        const float* dmr = dmb + 20 + mc * 4;
        rp.t2[mc][j]  = mr[0]*rp.a2[0][j]  + mr[1]*rp.a2[1][j]  + mr[2]*rp.a2[2][j]  + mr[3]*rp.a2[3][j];
        rp.dt2[mc][j] = dmr[0]*rp.a2[0][j] + dmr[1]*rp.a2[1][j] + dmr[2]*rp.a2[2][j] + dmr[3]*rp.a2[3][j];
    }
    __syncwarp(0xffffffffu);

    /* Step 2 (30 lanes): G1[10] (0..9) + G2[10] (10..19) + p/dp/q/dq[10] (20..29) */
    const float sqrt2  = 1.4142135623730951f;
    const float sqrt3  = 1.7320508075688772f;
    const float inv_s2 = 0.7071067811865475f;
    const float inv_s6 = 0.4082482904638631f;
    if (tid < 10) {
        int i = ro_tri_i(tid), j = ro_tri_j(tid);
        float d = (rp.dv[0][i]*rp.v[0][j] + rp.v[0][i]*rp.dv[0][j])
                + (rp.dv[1][i]*rp.v[1][j] + rp.v[1][i]*rp.dv[1][j])
                + (rp.dv[2][i]*rp.v[2][j] + rp.v[2][i]*rp.dv[2][j]);
        if (i != j) d *= sqrt2;
        ob[8 + tid] = d * invs[8 + tid];
    } else if (tid < 20) {
        int idx = tid - 10;
        int i = ro_tri_i(idx), j = ro_tri_j(idx);
        float d = 0.0f;
        #pragma unroll
        for (int mc = 0; mc < 5; ++mc) {
            d += rp.dt2[mc][i]*rp.t2[mc][j] + rp.t2[mc][i]*rp.dt2[mc][j];
        }
        if (i != j) d *= sqrt2;
        ob[18 + idx] = d * invs[18 + idx];
    } else if (tid < 30) {
        int pq = tid - 20;
        int k = (pq >= 5) ? 1 : 0;
        int mc = pq - k * 5;
        float pv  = rp.t2[mc][0]*rp.wp[0][k]  + rp.t2[mc][1]*rp.wp[1][k]  + rp.t2[mc][2]*rp.wp[2][k]  + rp.t2[mc][3]*rp.wp[3][k];
        float dpv = rp.dt2[mc][0]*rp.wp[0][k] + rp.dt2[mc][1]*rp.wp[1][k] + rp.dt2[mc][2]*rp.wp[2][k] + rp.dt2[mc][3]*rp.wp[3][k];
        if (k == 0) { rp.p[mc] = pv; rp.dp[mc] = dpv; }
        else        { rp.q[mc] = pv; rp.dq[mc] = dpv; }
    }
    __syncwarp(0xffffffffu);

    /* Step 3 (12 lanes): u_p/du_p + Quartic[8] (0..7) + B222[4] (8..11) */
    if (tid < 8) {
        int k = tid >> 2, j = tid & 3;
        const float* pk  = (k == 0) ? rp.p  : rp.q;
        const float* dpk = (k == 0) ? rp.dp : rp.dq;
        float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
        float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
        float dQ_xy = dpk[0]*inv_s2, dQ_yz = dpk[1]*inv_s2, dQ_xz = dpk[3]*inv_s2;
        float dQ_xx = -dpk[2]*inv_s6 + dpk[4]*inv_s2, dQ_yy = -dpk[2]*inv_s6 - dpk[4]*inv_s2, dQ_zz = 2.0f*dpk[2]*inv_s6;
        float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
        float dvx = rp.dv[0][j], dvy = rp.dv[1][j], dvz = rp.dv[2][j];
        float ux = Q_xx*vx + Q_xy*vy + Q_xz*vz;
        float uy = Q_xy*vx + Q_yy*vy + Q_yz*vz;
        float uz = Q_xz*vx + Q_yz*vy + Q_zz*vz;
        float dux = dQ_xx*vx + dQ_xy*vy + dQ_xz*vz + Q_xx*dvx + Q_xy*dvy + Q_xz*dvz;
        float duy = dQ_xy*vx + dQ_yy*vy + dQ_yz*vz + Q_xy*dvx + Q_yy*dvy + Q_yz*dvz;
        float duz = dQ_xz*vx + dQ_yz*vy + dQ_zz*vz + Q_xz*dvx + Q_yz*dvy + Q_zz*dvz;
        rp.u_p[k][j][0] = ux; rp.u_p[k][j][1] = uy; rp.u_p[k][j][2] = uz;
        rp.du_p[k][j][0] = dux; rp.du_p[k][j][1] = duy; rp.du_p[k][j][2] = duz;
        int qb = 52 + k * 4 + j;
        ob[qb] = (2.0f * (dux*ux + duy*uy + duz*uz)) * invs[qb];
    } else if (tid < 12) {
        int bi = tid - 8;
        float s = 0.0f;
        #pragma unroll
        for (int mc = 0; mc < 5; ++mc) {
            if (bi == 0) {
                s += 3.0f * ro_b222_H(mc, rp.p, rp.p) * rp.dp[mc];
            } else if (bi == 1) {
                s += sqrt3 * (2.0f * ro_b222_H(mc, rp.p, rp.q) * rp.dp[mc] + ro_b222_H(mc, rp.p, rp.p) * rp.dq[mc]);
            } else if (bi == 2) {
                s += sqrt3 * (ro_b222_H(mc, rp.q, rp.q) * rp.dp[mc] + 2.0f * ro_b222_H(mc, rp.p, rp.q) * rp.dq[mc]);
            } else {
                s += 3.0f * ro_b222_H(mc, rp.q, rp.q) * rp.dq[mc];
            }
        }
        ob[48 + bi] = s * invs[48 + bi];
    }
    __syncwarp(0xffffffffu);

    /* Step 4 (20 lanes): B112[20] */
    if (tid < 20) {
        const float c112 = -0.4472135954999579f, c112_s2 = -0.6324555320336759f;
        int pair_idx = tid >> 1, k = tid & 1;
        int i = ro_tri_i(pair_idx), j = ro_tri_j(pair_idx);
        float sc = (i == j) ? c112 : c112_s2;
        float d = (rp.dv[0][i]*rp.u_p[k][j][0] + rp.v[0][i]*rp.du_p[k][j][0])
                + (rp.dv[1][i]*rp.u_p[k][j][1] + rp.v[1][i]*rp.du_p[k][j][1])
                + (rp.dv[2][i]*rp.u_p[k][j][2] + rp.v[2][i]*rp.du_p[k][j][2]);
        int slot = 28 + pair_idx * 2 + k;
        ob[slot] = sc * d * invs[slot];
    }
}

/* Helper: Warp-0-Only Readout 2nd-Order Backward (K10: ZERO JVP recomputation + pre-scaled LDS + 20-lane l=2!) */
__device__ __forceinline__ void readout_bwd2_w32(
    const float* __restrict__ mb,
    const float* __restrict__ dmb,
    const gfloat* __restrict__ gb1,
    const float* __restrict__ tgb,
    const gfloat* __restrict__ gr1,
    const float* __restrict__ dd,
    const gfloat* __restrict__ invs,
    float amask, float inv_d0, float inv_dp,
    const RoF3Persist& rp,
    RoF3Work& wk,
    float* __restrict__ tgo,
    int tid
) {
    const float dot_div0 = dd[0], dot_divp = dd[1];

    /* Step 0: Pre-scale gb1_s[0..61] & tgb_s[0..61] ONCE (0 global gb1 loads in Steps 1-3!) + M0 + type_emb */
    {
        float sc_lo = invs[tid] * amask;
        wk.gb1_s[tid] = gb1[tid] * sc_lo;
        wk.tgb_s[tid] = tgb[tid] * sc_lo;
        if (tid < 30) {
            float sc_hi = invs[tid + 32] * amask;
            wk.gb1_s[tid + 32] = gb1[tid + 32] * sc_hi;
            wk.tgb_s[tid + 32] = tgb[tid + 32] * sc_hi;
        }
        if (tid < 8) {
            wk.po[40 + tid] = tgb[62 + tid] * (invs[62 + tid] * amask);
            tgo[tid] = (wk.tgb_s[tid] - gr1[32 + tid] * dot_div0) * inv_d0;
        }
    }
    __syncwarp(0xffffffffu);

    /* Step 1 (ALL parallel — u_p/du_p/v/dv/p/dp/q/dq already persistent!): B112+Quartic (0..7) + G1 (8..19) + B222 (20..24) */
    const float sqrt2   = 1.4142135623730951f;
    const float sqrt3   = 1.7320508075688772f;
    const float inv_s2  = 0.7071067811865475f;
    const float inv_s6  = 0.4082482904638631f;
    const float c112    = -0.4472135954999579f;
    const float c112_s2 = -0.6324555320336759f;

    float gQ_xx = 0.0f, gQ_yy = 0.0f, gQ_zz = 0.0f, gQ_xy = 0.0f, gQ_yz = 0.0f, gQ_xz = 0.0f;
    float tgQ_xx = 0.0f, tgQ_yy = 0.0f, tgQ_zz = 0.0f, tgQ_xy = 0.0f, tgQ_yz = 0.0f, tgQ_xz = 0.0f;
    float gvx = 0.0f, gvy = 0.0f, gvz = 0.0f;
    float tgvx = 0.0f, tgvy = 0.0f, tgvz = 0.0f;
    if (tid < 8) {
        int k = tid >> 2, j = tid & 3;
        float ux = rp.u_p[k][j][0], uy = rp.u_p[k][j][1], uz = rp.u_p[k][j][2];
        float dux = rp.du_p[k][j][0], duy = rp.du_p[k][j][1], duz = rp.du_p[k][j][2];
        int qb = 52 + k * 4 + j;
        float gq = 2.0f * wk.gb1_s[qb], tgq = 2.0f * wk.tgb_s[qb];
        float gux = gq*ux, guy = gq*uy, guz = gq*uz;
        float tgux = tgq*ux + gq*dux, tguy = tgq*uy + gq*duy, tguz = tgq*uz + gq*duz;
        #pragma unroll 1
        for (int m = 0; m < 4; ++m) {
            int sl = 28 + ro_sym_pair(j, m) * 2 + k;
            float cf = (m == j) ? c112 : c112_s2;
            float sm = wk.gb1_s[sl] * cf, tsm = wk.tgb_s[sl] * cf;
            if (m <= j) {
                gux  += sm * rp.v[0][m];  guy  += sm * rp.v[1][m];  guz  += sm * rp.v[2][m];
                tgux += tsm * rp.v[0][m] + sm * rp.dv[0][m];
                tguy += tsm * rp.v[1][m] + sm * rp.dv[1][m];
                tguz += tsm * rp.v[2][m] + sm * rp.dv[2][m];
            }
            if (m >= j) {
                gvx  += sm * rp.u_p[k][m][0];  gvy  += sm * rp.u_p[k][m][1];  gvz  += sm * rp.u_p[k][m][2];
                tgvx += tsm * rp.u_p[k][m][0] + sm * rp.du_p[k][m][0];
                tgvy += tsm * rp.u_p[k][m][1] + sm * rp.du_p[k][m][1];
                tgvz += tsm * rp.u_p[k][m][2] + sm * rp.du_p[k][m][2];
            }
        }
        const float* pk  = (k == 0) ? rp.p  : rp.q;
        const float* dpk = (k == 0) ? rp.dp : rp.dq;
        float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
        float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
        float dQ_xy = dpk[0]*inv_s2, dQ_yz = dpk[1]*inv_s2, dQ_xz = dpk[3]*inv_s2;
        float dQ_xx = -dpk[2]*inv_s6 + dpk[4]*inv_s2, dQ_yy = -dpk[2]*inv_s6 - dpk[4]*inv_s2, dQ_zz = 2.0f*dpk[2]*inv_s6;
        gvx  += Q_xx*gux + Q_xy*guy + Q_xz*guz;
        gvy  += Q_xy*gux + Q_yy*guy + Q_yz*guz;
        gvz  += Q_xz*gux + Q_yz*guy + Q_zz*guz;
        tgvx += Q_xx*tgux + Q_xy*tguy + Q_xz*tguz + dQ_xx*gux + dQ_xy*guy + dQ_xz*guz;
        tgvy += Q_xy*tgux + Q_yy*tguy + Q_yz*tguz + dQ_xy*gux + dQ_yy*guy + dQ_yz*guz;
        tgvz += Q_xz*tgux + Q_yz*tguy + Q_zz*tguz + dQ_xz*gux + dQ_yz*guy + dQ_zz*guz;
        float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
        float dvx = rp.dv[0][j], dvy = rp.dv[1][j], dvz = rp.dv[2][j];
        gQ_xx  = gux*vx;  gQ_yy  = guy*vy;  gQ_zz  = guz*vz;
        gQ_xy  = gux*vy + guy*vx;  gQ_yz  = guy*vz + guz*vy;  gQ_xz  = gux*vz + guz*vx;
        tgQ_xx = tgux*vx + gux*dvx; tgQ_yy = tguy*vy + guy*dvy; tgQ_zz = tguz*vz + guz*dvz;
        tgQ_xy = tgux*vy + gux*dvy + tguy*vx + guy*dvx;
        tgQ_yz = tguy*vz + guy*dvz + tguz*vy + guz*dvy;
        tgQ_xz = tgux*vz + gux*dvz + tguz*vx + guz*dvx;
    } else if (tid < 20) {
        int q = tid - 8, co = q >> 2, j = q & 3;
        float gv_v = 0.0f, tgv_v = 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int sl = 8 + ro_sym_pair(j, m);
            float w = (m == j) ? 2.0f : sqrt2;
            float gg = wk.gb1_s[sl] * w, tgg = wk.tgb_s[sl] * w;
            gv_v  += gg * rp.v[co][m];
            tgv_v += tgg * rp.v[co][m] + gg * rp.dv[co][m];
        }
        wk.gv[co][j]  = gv_v;
        wk.tgv[co][j] = tgv_v;
    } else if (tid < 25) {
        int mc = tid - 20;
        float a0 = wk.gb1_s[48],       ta0 = wk.tgb_s[48];
        float a1 = wk.gb1_s[49]*sqrt3, ta1 = wk.tgb_s[49]*sqrt3;
        float a2 = wk.gb1_s[50]*sqrt3, ta2 = wk.tgb_s[50]*sqrt3;
        float a3 = wk.gb1_s[51],       ta3 = wk.tgb_s[51];
        float h_pp  = ro_b222_H(mc, rp.p, rp.p);
        float h_pq  = ro_b222_H(mc, rp.p, rp.q);
        float h_qq  = ro_b222_H(mc, rp.q, rp.q);
        float h_pdp = ro_b222_H(mc, rp.p, rp.dp);
        float h_mix = ro_b222_H(mc, rp.q, rp.dp) + ro_b222_H(mc, rp.p, rp.dq);
        float h_qdq = ro_b222_H(mc, rp.q, rp.dq);
        wk.gp[mc]  = 3.0f*a0*h_pp + 2.0f*a1*h_pq + a2*h_qq;
        wk.gq[mc]  = a1*h_pp + 2.0f*a2*h_pq + 3.0f*a3*h_qq;
        wk.tgp[mc] = 3.0f*ta0*h_pp + 2.0f*ta1*h_pq + ta2*h_qq + 6.0f*a0*h_pdp + 2.0f*a1*h_mix + 2.0f*a2*h_qdq;
        wk.tgq[mc] = ta1*h_pp + 2.0f*ta2*h_pq + 3.0f*ta3*h_qq + 2.0f*a1*h_pdp + 2.0f*a2*h_mix + 6.0f*a3*h_qdq;
    }
    #define RO_SUM4(V) do { (V) += __shfl_xor_sync(0xffffffffu, (V), 1); (V) += __shfl_xor_sync(0xffffffffu, (V), 2); } while (0)
    RO_SUM4(gQ_xx);  RO_SUM4(gQ_yy);  RO_SUM4(gQ_zz);  RO_SUM4(gQ_xy);  RO_SUM4(gQ_yz);  RO_SUM4(gQ_xz);
    RO_SUM4(tgQ_xx); RO_SUM4(tgQ_yy); RO_SUM4(tgQ_zz); RO_SUM4(tgQ_xy); RO_SUM4(tgQ_yz); RO_SUM4(tgQ_xz);
    #undef RO_SUM4
    gvx  += __shfl_xor_sync(0xffffffffu, gvx,  4);
    gvy  += __shfl_xor_sync(0xffffffffu, gvy,  4);
    gvz  += __shfl_xor_sync(0xffffffffu, gvz,  4);
    tgvx += __shfl_xor_sync(0xffffffffu, tgvx, 4);
    tgvy += __shfl_xor_sync(0xffffffffu, tgvy, 4);
    tgvz += __shfl_xor_sync(0xffffffffu, tgvz, 4);
    __syncwarp(0xffffffffu);
    if (tid == 0 || tid == 4) {
        float* tgt_g  = (tid == 0) ? wk.gp  : wk.gq;
        float* tgt_tg = (tid == 0) ? wk.tgp : wk.tgq;
        tgt_g[0]  += gQ_xy * inv_s2;
        tgt_g[1]  += gQ_yz * inv_s2;
        tgt_g[2]  += (-gQ_xx - gQ_yy + 2.0f * gQ_zz) * inv_s6;
        tgt_g[3]  += gQ_xz * inv_s2;
        tgt_g[4]  += (gQ_xx - gQ_yy) * inv_s2;
        tgt_tg[0] += tgQ_xy * inv_s2;
        tgt_tg[1] += tgQ_yz * inv_s2;
        tgt_tg[2] += (-tgQ_xx - tgQ_yy + 2.0f * tgQ_zz) * inv_s6;
        tgt_tg[3] += tgQ_xz * inv_s2;
        tgt_tg[4] += (tgQ_xx - tgQ_yy) * inv_s2;
    }
    if (tid < 4) {
        wk.gv[0][tid]  += gvx;  wk.gv[1][tid]  += gvy;  wk.gv[2][tid]  += gvz;
        wk.tgv[0][tid] += tgvx; wk.tgv[1][tid] += tgvy; wk.tgv[2][tid] += tgvz;
    }
    __syncwarp(0xffffffffu);

    /* Step 2 (32/32 lanes): tgM1 (0..11) + 20-lane l=2 gt/tgt/dwp_mc (12..31) */
    if (tid < 12) {
        int co = tid >> 2, c1 = tid & 3;
        float s = wk.tgv[co][0]*rp.a1[c1][0] + wk.tgv[co][1]*rp.a1[c1][1]
                + wk.tgv[co][2]*rp.a1[c1][2] + wk.tgv[co][3]*rp.a1[c1][3];
        tgo[8 + tid] = (s - gr1[tid] * dot_divp) * inv_dp;
    } else {
        int q = tid - 12, mc = q >> 2, j = q & 3;
        float gv_v  = wk.gp[mc]*rp.wp[j][0]  + wk.gq[mc]*rp.wp[j][1];
        float tgv_v = wk.tgp[mc]*rp.wp[j][0] + wk.tgq[mc]*rp.wp[j][1];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int sl = 18 + ro_sym_pair(j, m);
            float w = (m == j) ? 2.0f : sqrt2;
            float gg = wk.gb1_s[sl] * w, tgg = wk.tgb_s[sl] * w;
            gv_v  += gg * rp.t2[mc][m];
            tgv_v += tgg * rp.t2[mc][m] + gg * rp.dt2[mc][m];
        }
        wk.gt[mc][j]  = gv_v;
        wk.tgt[mc][j] = tgv_v;
        wk.dwp_mc[mc][j * 2 + 0] = rp.t2[mc][j]*wk.tgp[mc] + rp.dt2[mc][j]*wk.gp[mc];
        wk.dwp_mc[mc][j * 2 + 1] = rp.t2[mc][j]*wk.tgq[mc] + rp.dt2[mc][j]*wk.gq[mc];
    }
    __syncwarp(0xffffffffu);

    /* Step 3 (32/32 lanes): dWa1[16] (0..15) + direct dWa2[16] (16..31, zero da2_mc!) */
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        wk.po[tid] = mb[8 + r]*wk.tgv[0][c]  + mb[12 + r]*wk.tgv[1][c]  + mb[16 + r]*wk.tgv[2][c]
                   + dmb[8 + r]*wk.gv[0][c]  + dmb[12 + r]*wk.gv[1][c]  + dmb[16 + r]*wk.gv[2][c];
    } else {
        int q = tid - 16, r = q >> 2, c = q & 3;
        float acc = 0.0f;
        #pragma unroll
        for (int mc = 0; mc < 5; ++mc) {
            int om = 20 + mc * 4 + r;
            acc += mb[om] * wk.tgt[mc][c] + dmb[om] * wk.gt[mc][c];
        }
        wk.po[16 + q] = acc;
    }

    /* Step 4 (28 lanes): 20-lane tgM2 (0..19) + 8-lane dWp2 fold (20..27) */
    if (tid < 20) {
        int mc = tid >> 2, r = tid & 3;
        float s = wk.tgt[mc][0]*rp.a2[r][0] + wk.tgt[mc][1]*rp.a2[r][1]
                + wk.tgt[mc][2]*rp.a2[r][2] + wk.tgt[mc][3]*rp.a2[r][3];
        tgo[20 + tid] = (s - gr1[12 + tid] * dot_divp) * inv_dp;
    } else if (tid < 28) {
        int w = tid - 20;
        wk.po[32 + w] = wk.dwp_mc[0][w] + wk.dwp_mc[1][w] + wk.dwp_mc[2][w] + wk.dwp_mc[3][w] + wk.dwp_mc[4][w];
    }
    __syncwarp(0xffffffffu);
}

/* Templated LDS tile block for K11 edge 2nd-order backward (NO dfreq_e -> register-resident FP64!) */
template <int TILE_E>
struct K11TilesLds {
    float rbf[TILE_E][16];
    float drbf[TILE_E][16];
    float hid[TILE_E][24];
    float dhid[TILE_E][24];
    float grad1[TILE_E][8];
    float tgrad[TILE_E][8];
    float gz1[TILE_E][48];
    float tgz[TILE_E][48];
    float pf_e[TILE_E][16];
    int   tj[TILE_E];
};

/* Helper: Templated K11 edge 2nd-order backward core (BLK_T=128/16-edge for F3b, BLK_T=192/24-edge for F3_full)
 *   - Register-resident FP64 dfreq (zero dfreq_e LDS, zero Stage-4 dfreq loop!)
 *   - Zero-gather tj = pid - ti*T + gvec4 u_invr + zero-storage XOR bank swizzle + s_w1[24][9] */
template <int BLK_T>
__device__ __forceinline__ void edge_bwd2_core(
    const uint64_t* __restrict__ desc,
    int b, int atom_base, int lo, int hi, int fid, int ti, int emax, int T,
    int k11_split, int split_idx, int row_out,
    float gfi_x, float gfi_y, float gfi_z,
    const float s_freq[16], const fvec4 s_w1p[8][25], const float s_w1[24][9],
    const float s_pf_gam[16][8],
    const float s_gr0[8], const float s_gang[8][4],
    const float s_tgr0[8], const float s_tgang[8][4],
    K11TilesLds<BLK_T / 8>& tl,
    double s_df_warp[BLK_T / 32][16],
    int tid
) {
    constexpr int WARPS  = BLK_T / 32;
    constexpr int TILE_E = BLK_T / 8;

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;
    const int ch      = tid & 7;
    const int ti_T    = ti * T;
    const int64_t e_base   = static_cast<int64_t>(fid) * emax;
    const int64_t jet_base = static_cast<int64_t>(b) * emax;
    const bool pf_in_lds   = (T <= 4);

    /* Hoist global pointers outside edge loop */
    const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
    const gfloat* denv_p   = desc_ptr<const gfloat*>(desc, TD_DENV);
    const gfloat* r_p      = desc_ptr<const gfloat*>(desc, TD_R);
    const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
    const gint32* src_p    = desc_ptr<const gint32*>(desc, TD_SRC);
    const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
    const gfloat* pf_c     = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
    const gvec4*  gf_v4    = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF));
    const gvec2*  edge_jet_v2 = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET));
    const float fk0 = s_freq[ch];
    const float fk1 = s_freq[ch + 8];
    const double f0_64 = static_cast<double>(fk0);
    const double f1_64 = static_cast<double>(fk1);
    const int sw_prod  = k11_swiz_mask(e_slot);

    /* Stage-4 exact bijective thread mappings:
     *   - 128T: 6 W0 + 3 W1 + 64T PF
     *   - 192T: 4 W0 + 2 W1 + 64T PF
     *   - 256T: 3 W0 + 192T W1 (1/th!) + 64T PF (1/th!) simultaneous! */
    const int pf_tot     = T * 16;
    const bool pf_ov     = (T <= 4);
    const int pf_ov_base = (BLK_T == 128) ? 64 : ((BLK_T == 192) ? 96 : 192);
    const int pf_ov_slot = tid - pf_ov_base;
    const int pf_ov_t    = pf_ov_slot >> 4;
    const int pf_ov_c    = pf_ov_slot & 15;
    const int pf_t0      = tid >> 4, pf_c0 = tid & 15;
    const int pf_p1      = tid + BLK_T;
    const int pf_t1      = pf_p1 >> 4, pf_c1 = pf_p1 & 15;

    /* 128T W0/W1 indices */
    const int w0_r0_128 = tid >> 4, w0_r1_128 = w0_r0_128 + 8;
    const int w0_c0_128 = tid & 15, w0_c1_128 = w0_c0_128 + 16, w0_c2_128 = w0_c0_128 + 32;
    const int w1_r0_128 = tid >> 3, w1_r1_128 = w1_r0_128 + 8, w1_r2_128 = w1_r0_128 + 16, w1_c_128 = tid & 7;

    /* 192T W0/W1 indices (Astra verified 192x4=768 & 96x2=192 bijections) */
    const int w0_seg_192 = (warp_id >= 3) ? (warp_id - 3) : warp_id;
    const int w0_c_192   = w0_seg_192 * 16 + (lane & 15);
    const int w0_rb_192  = ((warp_id >= 3) ? 8 : 0) + (lane >> 4);
    const int w1_r0_192  = tid >> 3, w1_r1_192 = w1_r0_192 + 12, w1_c_192 = tid & 7;

    /* 256T W0/W1 indices (256x3=768 W0 bijection; 192x1=192 W1 + 64T PF simultaneous!) */
    const int w0_r_256   = tid >> 4;
    const int w0_c0_256  = tid & 15, w0_c1_256 = w0_c0_256 + 16, w0_c2_256 = w0_c0_256 + 32;
    const int w1_r_256   = tid >> 3, w1_c_256  = tid & 7;

    float w0_a0 = 0.0f, w0_a1 = 0.0f, w0_a2 = 0.0f;
    float w0_a3 = 0.0f, w0_a4 = 0.0f, w0_a5 = 0.0f;
    float w1_acc0 = 0.0f, w1_acc1 = 0.0f, w1_acc2 = 0.0f;
    double df_lo = 0.0, df_hi = 0.0;
    double pf_acc0 = 0.0, pf_acc1 = 0.0;

    const int stride_e = TILE_E * k11_split;
    for (int base = lo + split_idx * TILE_E; base < hi; base += stride_e) {
        int tile_n = hi - base;
        if (tile_n > TILE_E) tile_n = TILE_E;

        if ((warp_id << 2) < tile_n) {
            /* Stage 1: Geometry (gvec4 u_invr, zero b_atype gather) + Angular Contractions */
            int p = base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? env_p[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);

            int j_local = valid ? src_p[ep] : 0;
            int j       = atom_base + j_local;
            int pid     = valid ? pid_p[ep] : 0;
            int tj      = valid ? (pid - ti_T) : -1;
            if (ch == 0) {
                tl.tj[e_slot] = tj;
            }

            float dot_r, dot_env, g_phi1, tg_phi, g_rad1_v, tg_rad_v;
            {
                fvec4 ui   = valid ? uinv_v4[ep] : zero_v4();
                float ux   = ui.x, uy = ui.y, uz = ui.z;
                float inv_r = valid ? ui.w : 1.0f;
                float denv = valid ? denv_p[ep] : 0.0f;

                fvec4 gfj = valid ? gf_v4[j] : zero_v4();
                float drx = valid ? (gfi_x - gfj.x) : 0.0f;
                float dry = valid ? (gfi_y - gfj.y) : 0.0f;
                float drz = valid ? (gfi_z - gfj.z) : 0.0f;
                dot_r   = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
                dot_env = denv * dot_r;
                float dux = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
                float duy = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
                float duz = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;

                float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
                float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
                float ha1_c = 0.0f, hatg_c = 0.0f, hadu_c = 0.0f;
                #pragma unroll 2
                for (int l = 0; l < 8; ++l) {
                    float bl  = shfl_8(B_l, l);
                    float dbl = shfl_8(dB_l, l);
                    if (ch < 4) {
                        ha1_c  = fmaf(bl,  s_gang[l][ch],  ha1_c);
                        hatg_c = fmaf(bl,  s_tgang[l][ch], hatg_c);
                        hadu_c = fmaf(dbl, s_gang[l][ch],  hadu_c);
                    }
                }
                g_phi1 = valid ? (s_gr0[ch] + env * ha1_c) : 0.0f;
                tg_phi = valid ? (s_tgr0[ch] + env * hatg_c + dot_env * ha1_c + env * hadu_c) : 0.0f;
                tl.pf_e[e_slot][(8 + ch) ^ sw_prod] = valid ? (tg_phi * env + g_phi1 * dot_env) : 0.0f;

                float gam = valid ? (pf_in_lds ? s_pf_gam[pid][ch] : pf_c[static_cast<int64_t>(pid) * 192 + ch]) : 0.0f;
                g_rad1_v = valid ? ((env * gam) * g_phi1) : 0.0f;
                tg_rad_v = valid ? (gam * (env * tg_phi + dot_env * g_phi1)) : 0.0f;
                tl.grad1[e_slot][ch] = g_rad1_v;
                tl.tgrad[e_slot][ch] = tg_rad_v;
            }

            /* Stage 2: Bessel (sincosf + Taylor) + Dual-Pass Radial L1 + L2 Jet */
            float r = valid ? r_p[ep] : 1.0f;
            float r0, dr0, cz0, fsz0, r1, dr1, cz1, fsz1;
            bessel_eval<true>(r, fk0, valid, r0, dr0, cz0, fsz0);
            bessel_eval<true>(r, fk1, valid, r1, dr1, cz1, fsz1);
            float drbf0 = dr0 * dot_r;
            float drbf1 = dr1 * dot_r;
            tl.rbf[e_slot][ch ^ sw_prod]        = r0;
            tl.rbf[e_slot][(ch + 8) ^ sw_prod]  = r1;
            tl.drbf[e_slot][ch ^ sw_prod]       = drbf0;
            tl.drbf[e_slot][(ch + 8) ^ sw_prod] = drbf1;

            float v0, v1, v2, p00, p01, p02, p10, p11, p12, p20, p21, p22, h0, h1, h2;
            float dg0, dg1, dg2, dv0, dv1, dv2, dh0, dh1, dh2;
            rad_l1_dual_8(
                r0, r1, drbf0, drbf1, ch, s_w1p,
                v0, v1, v2, p00, p01, p02, p10, p11, p12, p20, p21, p22,
                h0, h1, h2, dg0, dg1, dg2, dv0, dv1, dv2, dh0, dh1, dh2
            );
            fvec2 jet     = valid ? edge_jet_v2[(jet_base + p) * 8 + ch] : zero_v2();
            float rad     = jet.x;
            float dot_rad = jet.y * dot_r;

            tl.hid[e_slot][ch]       = valid ? h0 : 0.0f;
            tl.hid[e_slot][ch + 8]   = valid ? h1 : 0.0f;
            tl.hid[e_slot][ch + 16]  = valid ? h2 : 0.0f;
            tl.dhid[e_slot][ch]      = valid ? dh0 : 0.0f;
            tl.dhid[e_slot][ch + 8]  = valid ? dh1 : 0.0f;
            tl.dhid[e_slot][ch + 16] = valid ? dh2 : 0.0f;
            tl.pf_e[e_slot][ch ^ sw_prod] = valid ? (tg_phi * (env * rad) + g_phi1 * (dot_env * rad + env * dot_rad)) : 0.0f;

            /* Stage 3: Dual-Pass Radial Layer-2 & SwiGLU mixed reverse -> Register FP64 dfreqs */
            float gh1_0, gh1_1, gh1_2, tgh_0, tgh_1, tgh_2;
            rad_w1_trans_dual_8(
                g_rad1_v, tg_rad_v, ch, s_w1,
                gh1_0, gh1_1, gh1_2, tgh_0, tgh_1, tgh_2
            );

            float gv1_0 = valid ? (gh1_0 * p00) : 0.0f;
            float gv1_1 = valid ? (gh1_1 * p01) : 0.0f;
            float gv1_2 = valid ? (gh1_2 * p02) : 0.0f;
            float gg1_0 = valid ? (gh1_0 * v0 * p10) : 0.0f;
            float gg1_1 = valid ? (gh1_1 * v1 * p11) : 0.0f;
            float gg1_2 = valid ? (gh1_2 * v2 * p12) : 0.0f;

            float tgv_0 = valid ? (tgh_0 * p00 + gh1_0 * p10 * dg0) : 0.0f;
            float tgv_1 = valid ? (tgh_1 * p01 + gh1_1 * p11 * dg1) : 0.0f;
            float tgv_2 = valid ? (tgh_2 * p02 + gh1_2 * p12 * dg2) : 0.0f;
            float tgg_0 = valid ? (tgh_0 * v0 * p10 + gh1_0 * (p20 * v0 * dg0 + p10 * dv0)) : 0.0f;
            float tgg_1 = valid ? (tgh_1 * v1 * p11 + gh1_1 * (p21 * v1 * dg1 + p11 * dv1)) : 0.0f;
            float tgg_2 = valid ? (tgh_2 * v2 * p12 + gh1_2 * (p22 * v2 * dg2 + p12 * dv2)) : 0.0f;

            tl.gz1[e_slot][ch ^ sw_prod]        = gg1_0;
            tl.gz1[e_slot][(ch + 8) ^ sw_prod]  = gg1_1;
            tl.gz1[e_slot][(ch + 16) ^ sw_prod] = gg1_2;
            tl.gz1[e_slot][(24 + ch) ^ sw_prod] = gv1_0;
            tl.gz1[e_slot][(32 + ch) ^ sw_prod] = gv1_1;
            tl.gz1[e_slot][(40 + ch) ^ sw_prod] = gv1_2;
            tl.tgz[e_slot][ch ^ sw_prod]        = tgg_0;
            tl.tgz[e_slot][(ch + 8) ^ sw_prod]  = tgg_1;
            tl.tgz[e_slot][(ch + 16) ^ sw_prod] = tgg_2;
            tl.tgz[e_slot][(24 + ch) ^ sw_prod] = tgv_0;
            tl.tgz[e_slot][(32 + ch) ^ sw_prod] = tgv_1;
            tl.tgz[e_slot][(40 + ch) ^ sw_prod] = tgv_2;

            float gr0, gr1, tgr0, tgr1;
            rad_w0_trans_dual_8(
                gg1_0, gg1_1, gg1_2, gv1_0, gv1_1, gv1_2,
                tgg_0, tgg_1, tgg_2, tgv_0, tgv_1, tgv_2,
                ch, s_w1p, gr0, gr1, tgr0, tgr1
            );
            if (valid) {
                double dr64 = static_cast<double>(dot_r);
                df_lo += static_cast<double>(tgr0) * static_cast<double>(cz0) - static_cast<double>(gr0) * (f0_64 * static_cast<double>(fsz0) * dr64);
                df_hi += static_cast<double>(tgr1) * static_cast<double>(cz1) - static_cast<double>(gr1) * (f1_64 * static_cast<double>(fsz1) * dr64);
            }
        }
        __syncthreads();

        /* Stage 4a: Bank-swizzled W0 outer-product fold (all BLK_T threads) */
        if constexpr (BLK_T == 128) {
            #pragma unroll 4
            for (int es = 0; es < tile_n; ++es) {
                int sw  = k11_swiz_mask(es);
                float ra  = tl.rbf[es][w0_r0_128 ^ sw],  rb  = tl.rbf[es][w0_r1_128 ^ sw];
                float dra = tl.drbf[es][w0_r0_128 ^ sw], drb = tl.drbf[es][w0_r1_128 ^ sw];
                float t0  = tl.tgz[es][w0_c0_128 ^ sw],  t1  = tl.tgz[es][w0_c1_128 ^ sw],  t2 = tl.tgz[es][w0_c2_128 ^ sw];
                float g0  = tl.gz1[es][w0_c0_128 ^ sw],  g1  = tl.gz1[es][w0_c1_128 ^ sw],  g2 = tl.gz1[es][w0_c2_128 ^ sw];
                w0_a0 = fmaf(ra,  t0, fmaf(dra, g0, w0_a0));
                w0_a1 = fmaf(ra,  t1, fmaf(dra, g1, w0_a1));
                w0_a2 = fmaf(ra,  t2, fmaf(dra, g2, w0_a2));
                w0_a3 = fmaf(rb,  t0, fmaf(drb, g0, w0_a3));
                w0_a4 = fmaf(rb,  t1, fmaf(drb, g1, w0_a4));
                w0_a5 = fmaf(rb,  t2, fmaf(drb, g2, w0_a5));
            }
        } else if constexpr (BLK_T == 192) {
            #pragma unroll 4
            for (int es = 0; es < tile_n; ++es) {
                int sw   = k11_swiz_mask(es);
                float tv = tl.tgz[es][w0_c_192 ^ sw];
                float gv = tl.gz1[es][w0_c_192 ^ sw];
                w0_a0 = fmaf(tl.rbf[es][(w0_rb_192 + 0) ^ sw], tv, fmaf(tl.drbf[es][(w0_rb_192 + 0) ^ sw], gv, w0_a0));
                w0_a1 = fmaf(tl.rbf[es][(w0_rb_192 + 2) ^ sw], tv, fmaf(tl.drbf[es][(w0_rb_192 + 2) ^ sw], gv, w0_a1));
                w0_a2 = fmaf(tl.rbf[es][(w0_rb_192 + 4) ^ sw], tv, fmaf(tl.drbf[es][(w0_rb_192 + 4) ^ sw], gv, w0_a2));
                w0_a3 = fmaf(tl.rbf[es][(w0_rb_192 + 6) ^ sw], tv, fmaf(tl.drbf[es][(w0_rb_192 + 6) ^ sw], gv, w0_a3));
            }
        } else {
            #pragma unroll 4
            for (int es = 0; es < tile_n; ++es) {
                int sw    = k11_swiz_mask(es);
                float ra  = tl.rbf[es][w0_r_256 ^ sw];
                float dra = tl.drbf[es][w0_r_256 ^ sw];
                float t0  = tl.tgz[es][w0_c0_256 ^ sw], t1 = tl.tgz[es][w0_c1_256 ^ sw], t2 = tl.tgz[es][w0_c2_256 ^ sw];
                float g0  = tl.gz1[es][w0_c0_256 ^ sw], g1 = tl.gz1[es][w0_c1_256 ^ sw], g2 = tl.gz1[es][w0_c2_256 ^ sw];
                w0_a0 = fmaf(ra, t0, fmaf(dra, g0, w0_a0));
                w0_a1 = fmaf(ra, t1, fmaf(dra, g1, w0_a1));
                w0_a2 = fmaf(ra, t2, fmaf(dra, g2, w0_a2));
            }
        }

        /* Stage 4b: 2-Way Parallel W1 + PF (ALL T <= 4 overlap 100% since dfreq is register-resident!) */
        if constexpr (BLK_T == 128) {
            if (tid < 64) {
                #pragma unroll 4
                for (int es = 0; es < tile_n; ++es) {
                    float tg = tl.tgrad[es][w1_c_128];
                    float g1 = tl.grad1[es][w1_c_128];
                    w1_acc0 = fmaf(tl.hid[es][w1_r0_128], tg, fmaf(tl.dhid[es][w1_r0_128], g1, w1_acc0));
                    w1_acc1 = fmaf(tl.hid[es][w1_r1_128], tg, fmaf(tl.dhid[es][w1_r1_128], g1, w1_acc1));
                    w1_acc2 = fmaf(tl.hid[es][w1_r2_128], tg, fmaf(tl.dhid[es][w1_r2_128], g1, w1_acc2));
                }
            } else if (pf_ov && pf_ov_slot < pf_tot) {
                if (T == 1) {
                    #pragma unroll 4
                    for (int es = 0; es < tile_n; ++es) {
                        pf_acc0 += static_cast<double>(tl.pf_e[es][pf_ov_c ^ k11_swiz_mask(es)]);
                    }
                } else {
                    #pragma unroll 4
                    for (int es = 0; es < tile_n; ++es) {
                        pf_acc0 += (tl.tj[es] == pf_ov_t) ? static_cast<double>(tl.pf_e[es][pf_ov_c ^ k11_swiz_mask(es)]) : 0.0;
                    }
                }
            }
        } else if constexpr (BLK_T == 192) {
            if (tid < 96) {
                #pragma unroll 4
                for (int es = 0; es < tile_n; ++es) {
                    float tg = tl.tgrad[es][w1_c_192];
                    float g1 = tl.grad1[es][w1_c_192];
                    w1_acc0 = fmaf(tl.hid[es][w1_r0_192], tg, fmaf(tl.dhid[es][w1_r0_192], g1, w1_acc0));
                    w1_acc1 = fmaf(tl.hid[es][w1_r1_192], tg, fmaf(tl.dhid[es][w1_r1_192], g1, w1_acc1));
                }
            } else if (pf_ov && pf_ov_slot >= 0 && pf_ov_slot < pf_tot) {
                if (T == 1) {
                    #pragma unroll 4
                    for (int es = 0; es < tile_n; ++es) {
                        pf_acc0 += static_cast<double>(tl.pf_e[es][pf_ov_c ^ k11_swiz_mask(es)]);
                    }
                } else {
                    #pragma unroll 4
                    for (int es = 0; es < tile_n; ++es) {
                        pf_acc0 += (tl.tj[es] == pf_ov_t) ? static_cast<double>(tl.pf_e[es][pf_ov_c ^ k11_swiz_mask(es)]) : 0.0;
                    }
                }
            }
        } else {
            if (tid < 192) {
                #pragma unroll 4
                for (int es = 0; es < tile_n; ++es) {
                    float tg = tl.tgrad[es][w1_c_256];
                    float g1 = tl.grad1[es][w1_c_256];
                    w1_acc0 = fmaf(tl.hid[es][w1_r_256], tg, fmaf(tl.dhid[es][w1_r_256], g1, w1_acc0));
                }
            } else if (pf_ov && pf_ov_slot < pf_tot) {
                if (T == 1) {
                    #pragma unroll 4
                    for (int es = 0; es < tile_n; ++es) {
                        pf_acc0 += static_cast<double>(tl.pf_e[es][pf_ov_c ^ k11_swiz_mask(es)]);
                    }
                } else {
                    #pragma unroll 4
                    for (int es = 0; es < tile_n; ++es) {
                        pf_acc0 += (tl.tj[es] == pf_ov_t) ? static_cast<double>(tl.pf_e[es][pf_ov_c ^ k11_swiz_mask(es)]) : 0.0;
                    }
                }
            }
        }
        if (!pf_ov) {
            if (tid < pf_tot) {
                #pragma unroll 4
                for (int es = 0; es < tile_n; ++es) {
                    pf_acc0 += (tl.tj[es] == pf_t0) ? static_cast<double>(tl.pf_e[es][pf_c0 ^ k11_swiz_mask(es)]) : 0.0;
                }
            }
            if constexpr (BLK_T < 256) {
                if (pf_p1 < pf_tot) {
                    #pragma unroll 4
                    for (int es = 0; es < tile_n; ++es) {
                        pf_acc1 += (tl.tj[es] == pf_t1) ? static_cast<double>(tl.pf_e[es][pf_c1 ^ k11_swiz_mask(es)]) : 0.0;
                    }
                }
            }
        }
        if (base + stride_e < hi) __syncthreads();
    }

    /* Fold register-resident FP64 dfreqs across 4 edges/warp -> s_df_warp[WARPS][16] */
    df_lo += shfl_xor_f64(df_lo, 8); df_lo += shfl_xor_f64(df_lo, 16);
    df_hi += shfl_xor_f64(df_hi, 8); df_hi += shfl_xor_f64(df_hi, 16);
    if (lane < 8) {
        s_df_warp[warp_id][lane]     = df_lo;
        s_df_warp[warp_id][8 + lane] = df_hi;
    }

    /* Overlap global W0/W1/PF writes BEFORE the dfreq warp-fold barrier! */
    gfloat* pr = desc_ptr<gfloat*>(desc, TD_PARTIAL_RAD) + static_cast<int64_t>(row_out) * 992;
    if constexpr (BLK_T == 128) {
        pr[32 + w0_r0_128 * 48 + w0_c0_128] = w0_a0;
        pr[32 + w0_r0_128 * 48 + w0_c1_128] = w0_a1;
        pr[32 + w0_r0_128 * 48 + w0_c2_128] = w0_a2;
        pr[32 + w0_r1_128 * 48 + w0_c0_128] = w0_a3;
        pr[32 + w0_r1_128 * 48 + w0_c1_128] = w0_a4;
        pr[32 + w0_r1_128 * 48 + w0_c2_128] = w0_a5;
        if (tid < 64) {
            pr[800 + w1_r0_128 * 8 + w1_c_128] = w1_acc0;
            pr[800 + w1_r1_128 * 8 + w1_c_128] = w1_acc1;
            pr[800 + w1_r2_128 * 8 + w1_c_128] = w1_acc2;
        }
    } else if constexpr (BLK_T == 192) {
        pr[32 + (w0_rb_192 + 0) * 48 + w0_c_192] = w0_a0;
        pr[32 + (w0_rb_192 + 2) * 48 + w0_c_192] = w0_a1;
        pr[32 + (w0_rb_192 + 4) * 48 + w0_c_192] = w0_a2;
        pr[32 + (w0_rb_192 + 6) * 48 + w0_c_192] = w0_a3;
        if (tid < 96) {
            pr[800 + w1_r0_192 * 8 + w1_c_192] = w1_acc0;
            pr[800 + w1_r1_192 * 8 + w1_c_192] = w1_acc1;
        }
    } else {
        pr[32 + w0_r_256 * 48 + w0_c0_256] = w0_a0;
        pr[32 + w0_r_256 * 48 + w0_c1_256] = w0_a1;
        pr[32 + w0_r_256 * 48 + w0_c2_256] = w0_a2;
        if (tid < 192) {
            pr[800 + w1_r_256 * 8 + w1_c_256] = w1_acc0;
        }
    }

    gdouble* ppf = desc_ptr<gdouble*>(desc, TD_PARTIAL_PF) + static_cast<int64_t>(row_out) * pf_tot;
    if (pf_ov) {
        if (pf_ov_slot >= 0 && pf_ov_slot < pf_tot) ppf[pf_ov_slot] = pf_acc0;
    } else {
        if (tid < pf_tot) ppf[tid] = pf_acc0;
        if constexpr (BLK_T < 256) {
            if (pf_p1 < pf_tot) ppf[pf_p1] = pf_acc1;
        }
    }
    __syncthreads();

    if (tid < 16) {
        double df_tot;
        if constexpr (WARPS == 4) {
            df_tot = (s_df_warp[0][tid] + s_df_warp[1][tid]) + (s_df_warp[2][tid] + s_df_warp[3][tid]);
        } else if constexpr (WARPS == 6) {
            df_tot = ((s_df_warp[0][tid] + s_df_warp[1][tid]) + (s_df_warp[2][tid] + s_df_warp[3][tid]))
                   + (s_df_warp[4][tid] + s_df_warp[5][tid]);
        } else {
            df_tot = ((s_df_warp[0][tid] + s_df_warp[1][tid]) + (s_df_warp[2][tid] + s_df_warp[3][tid]))
                   + ((s_df_warp[4][tid] + s_df_warp[5][tid]) + (s_df_warp[6][tid] + s_df_warp[7][tid]));
        }
        reinterpret_cast<gdouble*>(pr)[tid] = df_tot;
    }
}

/* ===========================================================================
 * Templated F3a Core: SN12-IW (384T, 48 edges/iter) & SN6-IW (192T, 24 edges/iter)
 *   - 1-barrier fused setup + separate s_out + Warp-0 fold directly into K08
 *   - 6-barrier ping-pong Intra-Warp K09 + top-of-K09 packed gvec2 SC prefetch
 *   - Persistent RoF3Persist across K09 -> K10 skips ALL forward/JVP recomputation!
 * =========================================================================== */
template <int BLK_T>
__device__ __forceinline__ void f3a_jvp_ro_fit_bwd2_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    constexpr int WARPS          = BLK_T / 32;
    constexpr int EDGES_PER_ITER = BLK_T / 8;
    constexpr int COLS_PER_WARP  = 96 / WARPS;
    constexpr int WARPS_72       = (BLK_T == 384) ? 9 : 5;

    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;
    const int ch      = tid & 7;
    const int b       = idx / nat;
    const int a       = idx - b * nat;
    const int atom_base = b * nat;
    const bool single_merged = ((mode & TR_MODE_IS_MERGED) != 0) && (B == 1);

    /* Persistent per-atom metadata + s_out + persistent Readout state */
    __shared__ float s_m[40];
    __shared__ float s_dm[40];
    __shared__ float s_dd[2];
    __shared__ float s_dot_desc[72];
    __shared__ float s_tg_desc[72];
    __shared__ float s_tg_red[40];
    __shared__ float s_out[WARPS][42];
    __shared__ RoF3Persist ro_p;
    __shared__ int   s_lo, s_hi, s_fid, s_skip_atom;
    __shared__ float s_amask, s_inv_d0, s_inv_dp, s_gfi_x, s_gfi_y, s_gfi_z, s_gE_i;

    /* Overlaid phase work arena (~1.2 KiB max) */
    __shared__ union {
        struct {
            float pf_gb[16][17];
        } k07;
        struct {
            float buf[2][96];
        } k09;
        RoF3Work ro_w;
    } u;

    const gfloat* flat_p    = desc_ptr<const gfloat*>(desc, TD_FLAT_P);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* pf_c      = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
    const gvec4*  gf_v4     = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF));
    const bool pf_in_lds    = (T <= 4);

    /* Fused 1-barrier setup: metadata + s_m + PF_CACHE + a1/a2/wp all in parallel! */
    if (tid == 0) {
        int fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        int skip_a = 0;
        if (single_merged) {
            int n_true = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (a >= n_true) skip_a = 1;
        }
        s_skip_atom = skip_a;
        s_fid = fid;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            float am = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx];
            s_amask  = am;
            s_inv_d0 = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIV0)[idx];
            s_inv_dp = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIVP)[idx];
            fvec4 gfi = gf_v4[idx];
            s_gfi_x = gfi.x;
            s_gfi_y = gfi.y;
            s_gfi_z = gfi.z;
            s_gE_i  = desc_ptr<const gfloat*>(desc, TD_GE)[b] * am;
        }
    }
    if (tid < 40 && (!single_merged || desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx] > 0.0f)) {
        s_m[tid] = desc_ptr<const gfloat*>(desc, TD_M_BUF)[static_cast<int64_t>(idx) * 40 + tid];
    }
    if (pf_in_lds) {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k07.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        ro_p.a1[r][c] = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        ro_p.a2[r][c] = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
    }
    if (tid < 8) {
        ro_p.wp[tid >> 1][tid & 1] = flat_p[cfg->off_wp2 + tid];
    }
    __syncthreads();
    if (s_skip_atom) return;

    /* -----------------------------------------------------------------------
     * Phase A (K07): Register-Accumulated Warp-XOR Edge Tangent (48 or 24 edges/iter, gvec4 u_invr!)
     * ----------------------------------------------------------------------- */
    {
        const int lo = s_lo, hi = s_hi;
        const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
        const int64_t jet_base = static_cast<int64_t>(b) * emax;
        const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
        const gfloat* denv_p   = desc_ptr<const gfloat*>(desc, TD_DENV);
        const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
        const gint32* src_p    = desc_ptr<const gint32*>(desc, TD_SRC);
        const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
        const gvec2* edge_jet_v2 = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET));

        float acc_s0 = 0.0f;
        float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;
        float acc_d0 = 0.0f, acc_dp = 0.0f;
        for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
            if (p_base + (warp_id << 2) >= hi) break;
            int p = p_base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? env_p[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);

            int j_local = valid ? src_p[ep] : 0;
            int j       = atom_base + j_local;
            int pid     = valid ? pid_p[ep] : 0;

            fvec4 ui   = valid ? uinv_v4[ep] : zero_v4();
            float ux   = ui.x, uy = ui.y, uz = ui.z;
            float inv_r = valid ? ui.w : 1.0f;
            float denv = valid ? denv_p[ep] : 0.0f;

            fvec4 gfj = valid ? gf_v4[j] : zero_v4();
            float drx = valid ? (s_gfi_x - gfj.x) : 0.0f;
            float dry = valid ? (s_gfi_y - gfj.y) : 0.0f;
            float drz = valid ? (s_gfi_z - gfj.z) : 0.0f;
            float dot_r = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
            float dux   = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
            float duy   = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
            float duz   = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;
            float dot_env = denv * dot_r;

            fvec2 jet     = valid ? edge_jet_v2[(jet_base + p) * 8 + ch] : zero_v2();
            float rad     = jet.x;
            float dot_rad = jet.y * dot_r;

            float gam = 0.0f, bet = 0.0f;
            if (valid) {
                if (pf_in_lds) {
                    gam = u.k07.pf_gb[pid][ch];
                    bet = u.k07.pf_gb[pid][8 + ch];
                } else {
                    const gfloat* pfp = pf_c + static_cast<int64_t>(pid) * 192;
                    gam = pfp[ch];
                    bet = pfp[8 + ch];
                }
            }
            float raw = fmaf(rad, gam, bet);
            float phi = valid ? (raw * env) : 0.0f;
            float dot_phi = valid ? fmaf(env * gam, dot_rad, dot_env * raw) : 0.0f;

            acc_s0 += dot_phi;
            float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
            float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
            float w1_c = fmaf(dot_env, phi, env * dot_phi);
            float w2_c = env * phi;
            acc_a0 = fmaf(B_l, shfl_8(w1_c, 0), fmaf(dB_l, shfl_8(w2_c, 0), acc_a0));
            acc_a1 = fmaf(B_l, shfl_8(w1_c, 1), fmaf(dB_l, shfl_8(w2_c, 1), acc_a1));
            acc_a2 = fmaf(B_l, shfl_8(w1_c, 2), fmaf(dB_l, shfl_8(w2_c, 2), acc_a2));
            acc_a3 = fmaf(B_l, shfl_8(w1_c, 3), fmaf(dB_l, shfl_8(w2_c, 3), acc_a3));
            if (ch == 0 && valid) {
                float e_de = env * dot_env;
                acc_d0 += 2.0f * e_de;
                acc_dp += 4.0f * (env * env) * e_de;
            }
        }

        acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
        acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
        acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
        acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
        acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
        acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 8); acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 16);
        acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 8); acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 16);

        if (lane < 8) {
            s_out[warp_id][lane] = acc_s0;
            s_out[warp_id][8 + lane * 4 + 0] = acc_a0;
            s_out[warp_id][8 + lane * 4 + 1] = acc_a1;
            s_out[warp_id][8 + lane * 4 + 2] = acc_a2;
            s_out[warp_id][8 + lane * 4 + 3] = acc_a3;
            if (lane == 0) {
                s_out[warp_id][40] = acc_d0;
                s_out[warp_id][41] = acc_dp;
            }
        }
        __syncthreads();
    }

    /* -----------------------------------------------------------------------
     * Phase B (Warp-0 Fold + K08): Warp 0 folds s_dd & s_dm via __syncwarp & runs K08 directly!
     * ----------------------------------------------------------------------- */
    if (warp_id == 0) {
        auto fold_col = [&](int c) -> float {
            if constexpr (WARPS == 12) {
                float s0 = ((s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]));
                float s1 = ((s_out[4][c] + s_out[5][c]) + (s_out[6][c] + s_out[7][c]));
                float s2 = ((s_out[8][c] + s_out[9][c]) + (s_out[10][c] + s_out[11][c]));
                return (s0 + s1) + s2;
            } else {
                return ((s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]))
                     + (s_out[4][c] + s_out[5][c]);
            }
        };
        float am = s_amask, inv_d0 = s_inv_d0, inv_dp = s_inv_dp;
        if (lane == 0) {
            s_dd[0] = fold_col(40) * (0.5f * inv_d0) * am;
        } else if (lane == 1) {
            s_dd[1] = fold_col(41) * (0.5f * inv_dp) * am;
        }
        __syncwarp(0xffffffffu);
        float dd0 = s_dd[0], ddp = s_dd[1];
        {
            float dd = (lane < 8) ? dd0 : ddp;
            float id = (lane < 8) ? inv_d0 : inv_dp;
            s_dm[lane] = (fold_col(lane) - s_m[lane] * dd) * id * am;
        }
        if (lane < 8) {
            int c2 = 32 + lane;
            s_dm[c2] = (fold_col(c2) - s_m[c2] * ddp) * inv_dp * am;
        }
        __syncwarp(0xffffffffu);

        readout_jvp_w32(
            s_m, s_dm, s_dd,
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            ro_p, s_dot_desc, lane
        );
    }
    __syncthreads();

    if (tid < 18) {
        gvec4* dst_dd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DOT_DESC) + static_cast<int64_t>(idx) * 72);
        int o = tid * 4;
        fvec4 v = { s_dot_desc[o + 0], s_dot_desc[o + 1], s_dot_desc[o + 2], s_dot_desc[o + 3] };
        dst_dd[tid] = v;
    }

    /* -----------------------------------------------------------------------
     * Phase C (K09): 6-Barrier Ping-Pong Intra-Warp FittingNet JVP + Bwd2
     *   - Prefetches packed gvec2 SC0/SC1/SC2 + w3_val upfront!
     * ----------------------------------------------------------------------- */
    {
        const gfloat* fit_wt   = desc_ptr<const gfloat*>(desc, TD_FIT_WT);
        const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
        const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
        const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
        const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
        const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const int64_t atom_off = static_cast<int64_t>(idx) * 96;
        const gvec2* sc0_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC0 * stride_n);
        const gvec2* sc1_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC1 * stride_n);
        const gvec2* sc2_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC2 * stride_n);
        const float amask      = s_amask;
        const int c_in_warp    = lane & (COLS_PER_WARP - 1);
        const int k_slice      = (BLK_T == 384) ? (lane >> 3) : (lane >> 4);
        const int col          = warp_id * COLS_PER_WARP + c_in_warp;

        fvec2 sc0 = zero_v2(), sc1 = zero_v2(), sc2 = zero_v2();
        float tgh2 = 0.0f;
        if (k_slice == 0) {
            sc0  = sc0_v2[atom_off + col];
            sc1  = sc1_v2[atom_off + col];
            sc2  = sc2_v2[atom_off + col];
            tgh2 = s_gE_i * flat_p[cfg->off_fit_w3 + col];
        }

        float dz0 = 0.0f, dz1 = 0.0f, dz2 = 0.0f;
        float dh0 = 0.0f, dh1 = 0.0f;

        /* JVP Layer 0: s_dot_desc -> buf[0] (1 barrier!) */
        float z0 = fit_iw_pk4<18, 96, BLK_T>(s_dot_desc, w0_k4, k_slice, col, 0.0f);
        if (k_slice == 0) {
            dz0 = z0 * amask;
            dh0 = sc0.x * dz0;
            planes[FP_DH0 * stride_n + atom_off + col] = dh0;
            u.k09.buf[0][col] = dh0;
        }
        __syncthreads();

        /* JVP Layer 1: buf[0] -> buf[1] (1 barrier!) */
        float z1 = fit_iw_pk4<24, 96, BLK_T>(u.k09.buf[0], w1_k4, k_slice, col, 0.0f);
        if (k_slice == 0) {
            dz1 = z1;
            dh1 = fmaf(sc1.x, dz1, dh0);
            planes[FP_DH1 * stride_n + atom_off + col] = dh1;
            u.k09.buf[1][col] = dh1;
        }
        __syncthreads();

        /* JVP Layer 2 + Bwd2 Layer 2: buf[1] -> buf[0] (1 barrier!) */
        float z2 = fit_iw_pk4<24, 96, BLK_T>(u.k09.buf[1], w2_k4, k_slice, col, 0.0f);
        if (k_slice == 0) {
            dz2 = z2;
            planes[FP_DH2 * stride_n + atom_off + col] = fmaf(sc2.x, dz2, dh1);
            float tgz2 = fmaf(tgh2, sc2.x, sc2.y * dz2);
            planes[FP_TGZ2 * stride_n + atom_off + col] = tgz2;
            u.k09.buf[0][col] = tgz2;
        }
        __syncthreads();

        /* Bwd2 Layer 1: buf[0] -> buf[1] (tgh2 pre-folded on k_slice==0; 1 barrier!) */
        float tgh1_val = fit_iw_pk4<24, 96, BLK_T>(u.k09.buf[0], w2t_k4, k_slice, col, (k_slice == 0) ? tgh2 : 0.0f);
        float tgh1 = 0.0f;
        if (k_slice == 0) {
            tgh1 = tgh1_val;
            float tgz1 = fmaf(tgh1, sc1.x, sc1.y * dz1);
            planes[FP_TGZ1 * stride_n + atom_off + col] = tgz1;
            u.k09.buf[1][col] = tgz1;
        }
        __syncthreads();

        /* Bwd2 Layer 0: buf[1] -> buf[0] (tgh1 pre-folded on k_slice==0; 1 barrier!) */
        float tgh0_val = fit_iw_pk4<24, 96, BLK_T>(u.k09.buf[1], w1t_k4, k_slice, col, (k_slice == 0) ? tgh1 : 0.0f);
        if (k_slice == 0) {
            float tgz0 = fmaf(tgh0_val, sc0.x, sc0.y * dz0);
            planes[FP_TGZ0 * stride_n + atom_off + col] = tgz0;
            u.k09.buf[0][col] = tgz0;
        }
        __syncthreads();

        /* Bwd2 Input: buf[0] -> s_tg_desc[0..71] (1 barrier!) */
        if (warp_id < WARPS_72) {
            float tgd_val = fit_iw_pk4<24, 72, BLK_T>(u.k09.buf[0], w0t_k4, k_slice, col, 0.0f);
            if (k_slice == 0 && col < 72) {
                s_tg_desc[col] = (col < 70) ? tgd_val : 0.0f;
            }
        }
        __syncthreads();
    }

    /* Non-zero warps exit immediately; Warp 0 runs K10 + vectorized gvec4 stores! */
    if (warp_id != 0) return;

    readout_bwd2_w32(
        s_m, s_dm,
        desc_ptr<const gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx) * 72,
        s_tg_desc,
        desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx) * 48,
        s_dd,
        desc_ptr<const gfloat*>(desc, TD_INV_STD),
        s_amask, s_inv_d0, s_inv_dp,
        ro_p, u.ro_w, s_tg_red, lane
    );

    if (lane < 12) {
        gvec4* dst_po = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx) * 48);
        int o = lane * 4;
        fvec4 v = { u.ro_w.po[o + 0], u.ro_w.po[o + 1], u.ro_w.po[o + 2], u.ro_w.po[o + 3] };
        dst_po[lane] = v;
    }
    if (lane < 10) {
        gvec4* dst_tg = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_TG_RED) + static_cast<int64_t>(idx) * 40);
        int o = lane * 4;
        fvec4 v = { s_tg_red[o + 0], s_tg_red[o + 1], s_tg_red[o + 2], s_tg_red[o + 3] };
        dst_tg[lane] = v;
    }
}

}  // namespace

/* F3a Entrypoint 1: 384T SN12-IW (A01/A08 default) */
extern "C" __global__ __launch_bounds__(DPA4C_V3_F3A_BLOCK_THREADS)
void dpa4c_v3_f3a_jvp_ro_fit_bwd2(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_jvp_ro_fit_bwd2_impl<DPA4C_V3_F3A_BLOCK_THREADS>(desc, N, nat, emax, B, T, mode);
}

/* F3a Entrypoint 2: 192T SN6-IW (G06 split candidate / A/B sweepable) */
extern "C" __global__ __launch_bounds__(DPA4C_V3_F3A_SN6_BLOCK_THREADS)
void dpa4c_v3_f3a_sn6_jvp_ro_fit_bwd2(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_jvp_ro_fit_bwd2_impl<DPA4C_V3_F3A_SN6_BLOCK_THREADS>(desc, N, nat, emax, B, T, mode);
}

/* ===========================================================================
 * F3b: Standalone Split-Edge K11 Edge 2nd-Order Backward (128T, 16-edge, S in {1, 2, 4})
 *   - 6 W0 accs/th + 3 W1 + 64T PF simultaneous + register FP64 dfreq!
 *   - Zero-gather tj = pid - ti*T + gvec4 u_invr + XOR bank swizzle + s_w1[24][9]
 * Grid: (N * S,), Block: 128 -> writes PARTIAL_RAD[bid] & PARTIAL_PF[bid]
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(DPA4C_V3_F3B_BLOCK_THREADS)
void dpa4c_v3_f3b_edge_bwd2(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int k11_split = decode_k11_split(mode);
    const int shift_s   = decode_k11_shift(k11_split);
    const int bid = static_cast<int>(blockIdx.x);
    const int idx = bid >> shift_s;
    if (idx >= N) return;
    const int split_idx = bid & (k11_split - 1);
    const int tid = static_cast<int>(threadIdx.x);
    const int b = idx / nat;
    const int a = idx - b * nat;
    const int atom_base = b * nat;
    const bool single_merged = ((mode & TR_MODE_IS_MERGED) != 0) && (B == 1);

    __shared__ union {
        struct {
            float  s_freq[16];
            fvec4  s_w1p[8][25];
            float  s_w1[24][9];
        } r;
        double s_df_warp[4][16];
    } wu;
    __shared__ float  s_pf_gam[16][8];
    __shared__ float  s_gr0[8], s_gang[8][4], s_tgr0[8], s_tgang[8][4];
    __shared__ int    s_lo, s_hi, s_fid, s_ti, s_skip_atom;
    __shared__ float  s_gfi_x, s_gfi_y, s_gfi_z;
    __shared__ K11TilesLds<16> tl;

    const gvec4* gf_v4 = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF));
    if (tid == 0) {
        int fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        int skip_a = 0;
        if (single_merged) {
            int n_true = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (a >= n_true) skip_a = 1;
        }
        s_skip_atom = skip_a;
        s_fid = fid;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            s_ti = desc_ptr<const gint32*>(desc, TD_B_ATYPE)[idx];
            fvec4 gfi = gf_v4[idx];
            s_gfi_x = gfi.x;
            s_gfi_y = gfi.y;
            s_gfi_z = gfi.z;
        }
    }
    __syncthreads();
    if (s_skip_atom) return;

    /* Fast path when this edge-split slice has zero edges: vectorized gvec4 zero of PARTIAL_RAD */
    if (s_lo + split_idx * 16 >= s_hi) {
        gvec4* pr_v4 = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RAD) + static_cast<int64_t>(bid) * 992);
        fvec4 z4 = zero_v4();
        for (int i = tid; i < 248; i += 128) pr_v4[i] = z4;
        const int pf_tot = T * 16;
        gdouble* ppf = desc_ptr<gdouble*>(desc, TD_PARTIAL_PF) + static_cast<int64_t>(bid) * pf_tot;
        for (int q = tid; q < pf_tot; q += 128) ppf[q] = 0.0;
        return;
    }

    const gfloat* flat_p    = desc_ptr<const gfloat*>(desc, TD_FLAT_P);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    load_radial_weights_lds_128(flat_p, cfg, wu.r.s_freq, wu.r.s_w1p, wu.r.s_w1, tid);
    if (T <= 4) {
        const gfloat* pf_c = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
        const int p_tot = T * T * 8;
        if (tid < p_tot) {
            s_pf_gam[tid >> 3][tid & 7] = pf_c[static_cast<int64_t>(tid >> 3) * 192 + (tid & 7)];
        }
    }

    const gfloat* gi_p  = desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx) * 48;
    const gfloat* tgi_p = desc_ptr<const gfloat*>(desc, TD_TG_RED) + static_cast<int64_t>(idx) * 40;
    if (tid < 32) {
        s_gang[tid >> 2][tid & 3]  = gi_p[tid];
        s_tgang[tid >> 2][tid & 3] = tgi_p[8 + tid];
    } else if (tid < 40) {
        int c = tid - 32;
        s_gr0[c]  = gi_p[32 + c];
        s_tgr0[c] = tgi_p[c];
    }
    __syncthreads();

    edge_bwd2_core<DPA4C_V3_F3B_BLOCK_THREADS>(
        desc, b, atom_base, s_lo, s_hi, s_fid, s_ti, emax, T,
        k11_split, split_idx, bid,
        s_gfi_x, s_gfi_y, s_gfi_z,
        wu.r.s_freq, wu.r.s_w1p, wu.r.s_w1, s_pf_gam,
        s_gr0, s_gang, s_tgr0, s_tgang,
        tl, wu.s_df_warp, tid
    );
}

/* ===========================================================================
 * F3_full: 192T All-in-One Fused K07 (24-edge) + K08 + K09 (6-barrier SN6-IW!)
 *          + K10 (Persistent Readout) + K11 (24-edge, register-dfreq, XOR swizzle!)
 *   - 5-launch path tailor-made for G06 (98-100% of atoms have deg <= 24 -> 1-pass K07 & K11!)
 * Grid: (N,), Block: 192
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(DPA4C_V3_F3_FULL_BLOCK_THREADS)
void dpa4c_v3_f3_full_jvp_bwd2(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;   /* 0..23 */
    const int ch      = tid & 7;
    const int b       = idx / nat;
    const int a       = idx - b * nat;
    const int atom_base = b * nat;
    const bool single_merged = ((mode & TR_MODE_IS_MERGED) != 0) && (B == 1);

    /* Persistent per-atom metadata + packed radial weights for K11 */
    __shared__ float  s_freq[16];
    __shared__ fvec4  s_w1p[8][25];
    __shared__ float  s_w1[24][9];
    __shared__ float  s_pf_gam[16][8];
    __shared__ float  s_gr0[8], s_gang[8][4], s_tgr0[8], s_tgang[8][4];
    __shared__ float  s_m[40];
    __shared__ float  s_dm[40];
    __shared__ float  s_dd[2];
    __shared__ float  s_dot_desc[72];
    __shared__ float  s_tg_desc[72];
    __shared__ float  s_tg_red[40];
    __shared__ float  s_out[6][42];
    __shared__ RoF3Persist ro_p;
    __shared__ int    s_lo, s_hi, s_fid, s_ti, s_skip_atom;
    __shared__ float  s_amask, s_inv_d0, s_inv_dp, s_gfi_x, s_gfi_y, s_gfi_z, s_gE_i;
    __shared__ double s_df_warp[6][16];

    /* Overlaid phase work arena (~20.0 KiB max for 24-edge K11TilesLds -> ~28.5 KiB total << 192 KiB LMS!) */
    __shared__ union {
        struct {
            float pf_gb[16][17];
        } k07;
        struct {
            float buf[2][96];
        } k09;
        RoF3Work ro_w;
        K11TilesLds<24> k11;
    } u;

    const gfloat* flat_p    = desc_ptr<const gfloat*>(desc, TD_FLAT_P);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* pf_c      = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
    const gvec4*  gf_v4     = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF));
    const bool pf_in_lds    = (T <= 4);

    /* Fused 1-barrier setup: metadata + s_m + radial weights + G_RED + PF + a1/a2/wp! */
    if (tid == 0) {
        int fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        int skip_a = 0;
        if (single_merged) {
            int n_true = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (a >= n_true) skip_a = 1;
        }
        s_skip_atom = skip_a;
        s_fid = fid;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            s_ti = desc_ptr<const gint32*>(desc, TD_B_ATYPE)[idx];
            float am = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx];
            s_amask  = am;
            s_inv_d0 = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIV0)[idx];
            s_inv_dp = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIVP)[idx];
            fvec4 gfi = gf_v4[idx];
            s_gfi_x = gfi.x;
            s_gfi_y = gfi.y;
            s_gfi_z = gfi.z;
            s_gE_i  = desc_ptr<const gfloat*>(desc, TD_GE)[b] * am;
        }
    }
    load_radial_weights_lds_ge192(flat_p, cfg, s_freq, s_w1p, s_w1, tid);
    if (tid < 40 && (!single_merged || desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx] > 0.0f)) {
        s_m[tid] = desc_ptr<const gfloat*>(desc, TD_M_BUF)[static_cast<int64_t>(idx) * 40 + tid];
        const gfloat* gi_p = desc_ptr<const gfloat*>(desc, TD_G_RED) + static_cast<int64_t>(idx) * 48;
        if (tid < 32) {
            s_gang[tid >> 2][tid & 3] = gi_p[tid];
        } else {
            s_gr0[tid - 32] = gi_p[tid];
        }
    }
    if (pf_in_lds) {
        const int p_tot16 = T * T * 16;
        for (int q = tid; q < p_tot16; q += 192) {
            int pr = q >> 4, cc = q & 15;
            float pv = pf_c[static_cast<int64_t>(pr) * 192 + cc];
            u.k07.pf_gb[pr][cc] = pv;
            if (cc < 8) s_pf_gam[pr][cc] = pv;
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        ro_p.a1[r][c] = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        ro_p.a2[r][c] = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
    }
    if (tid < 8) {
        ro_p.wp[tid >> 1][tid & 1] = flat_p[cfg->off_wp2 + tid];
    }
    __syncthreads();
    if (s_skip_atom) return;

    /* Phase A (K07): 24-edge Register-Accumulated Warp-XOR Edge Tangent */
    {
        const int lo = s_lo, hi = s_hi;
        const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
        const int64_t jet_base = static_cast<int64_t>(b) * emax;
        const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
        const gfloat* denv_p   = desc_ptr<const gfloat*>(desc, TD_DENV);
        const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
        const gint32* src_p    = desc_ptr<const gint32*>(desc, TD_SRC);
        const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
        const gvec2* edge_jet_v2 = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET));

        float acc_s0 = 0.0f;
        float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;
        float acc_d0 = 0.0f, acc_dp = 0.0f;
        for (int p_base = lo; p_base < hi; p_base += 24) {
            if (p_base + (warp_id << 2) >= hi) break;
            int p = p_base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? env_p[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);

            int j_local = valid ? src_p[ep] : 0;
            int j       = atom_base + j_local;
            int pid     = valid ? pid_p[ep] : 0;

            fvec4 ui   = valid ? uinv_v4[ep] : zero_v4();
            float ux   = ui.x, uy = ui.y, uz = ui.z;
            float inv_r = valid ? ui.w : 1.0f;
            float denv = valid ? denv_p[ep] : 0.0f;

            fvec4 gfj = valid ? gf_v4[j] : zero_v4();
            float drx = valid ? (s_gfi_x - gfj.x) : 0.0f;
            float dry = valid ? (s_gfi_y - gfj.y) : 0.0f;
            float drz = valid ? (s_gfi_z - gfj.z) : 0.0f;
            float dot_r = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
            float dux   = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
            float duy   = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
            float duz   = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;
            float dot_env = denv * dot_r;

            fvec2 jet     = valid ? edge_jet_v2[(jet_base + p) * 8 + ch] : zero_v2();
            float rad     = jet.x;
            float dot_rad = jet.y * dot_r;

            float gam = 0.0f, bet = 0.0f;
            if (valid) {
                if (pf_in_lds) {
                    gam = u.k07.pf_gb[pid][ch];
                    bet = u.k07.pf_gb[pid][8 + ch];
                } else {
                    const gfloat* pfp = pf_c + static_cast<int64_t>(pid) * 192;
                    gam = pfp[ch];
                    bet = pfp[8 + ch];
                }
            }
            float raw = fmaf(rad, gam, bet);
            float phi = valid ? (raw * env) : 0.0f;
            float dot_phi = valid ? fmaf(env * gam, dot_rad, dot_env * raw) : 0.0f;

            acc_s0 += dot_phi;
            float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
            float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
            float w1_c = fmaf(dot_env, phi, env * dot_phi);
            float w2_c = env * phi;
            acc_a0 = fmaf(B_l, shfl_8(w1_c, 0), fmaf(dB_l, shfl_8(w2_c, 0), acc_a0));
            acc_a1 = fmaf(B_l, shfl_8(w1_c, 1), fmaf(dB_l, shfl_8(w2_c, 1), acc_a1));
            acc_a2 = fmaf(B_l, shfl_8(w1_c, 2), fmaf(dB_l, shfl_8(w2_c, 2), acc_a2));
            acc_a3 = fmaf(B_l, shfl_8(w1_c, 3), fmaf(dB_l, shfl_8(w2_c, 3), acc_a3));
            if (ch == 0 && valid) {
                float e_de = env * dot_env;
                acc_d0 += 2.0f * e_de;
                acc_dp += 4.0f * (env * env) * e_de;
            }
        }

        acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
        acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
        acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
        acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
        acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
        acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 8); acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 16);
        acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 8); acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 16);

        if (lane < 8) {
            s_out[warp_id][lane] = acc_s0;
            s_out[warp_id][8 + lane * 4 + 0] = acc_a0;
            s_out[warp_id][8 + lane * 4 + 1] = acc_a1;
            s_out[warp_id][8 + lane * 4 + 2] = acc_a2;
            s_out[warp_id][8 + lane * 4 + 3] = acc_a3;
            if (lane == 0) {
                s_out[warp_id][40] = acc_d0;
                s_out[warp_id][41] = acc_dp;
            }
        }
        __syncthreads();
    }

    /* Phase B (Warp-0 Fold + K08) */
    if (warp_id == 0) {
        auto fold_col = [&](int c) -> float {
            return ((s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]))
                 + (s_out[4][c] + s_out[5][c]);
        };
        float am = s_amask, inv_d0 = s_inv_d0, inv_dp = s_inv_dp;
        if (lane == 0) s_dd[0] = fold_col(40) * (0.5f * inv_d0) * am;
        else if (lane == 1) s_dd[1] = fold_col(41) * (0.5f * inv_dp) * am;
        __syncwarp(0xffffffffu);
        float dd0 = s_dd[0], ddp = s_dd[1];
        {
            float dd = (lane < 8) ? dd0 : ddp;
            float id = (lane < 8) ? inv_d0 : inv_dp;
            s_dm[lane] = (fold_col(lane) - s_m[lane] * dd) * id * am;
        }
        if (lane < 8) {
            int c2 = 32 + lane;
            s_dm[c2] = (fold_col(c2) - s_m[c2] * ddp) * inv_dp * am;
        }
        __syncwarp(0xffffffffu);
        readout_jvp_w32(
            s_m, s_dm, s_dd,
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            ro_p, s_dot_desc, lane
        );
    }
    __syncthreads();

    if (tid < 18) {
        gvec4* dst_dd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DOT_DESC) + static_cast<int64_t>(idx) * 72);
        int o = tid * 4;
        fvec4 v = { s_dot_desc[o + 0], s_dot_desc[o + 1], s_dot_desc[o + 2], s_dot_desc[o + 3] };
        dst_dd[tid] = v;
    }

    /* Phase C (K09): 6-Barrier Ping-Pong SN6-IW FittingNet JVP + Bwd2 */
    {
        const gfloat* fit_wt   = desc_ptr<const gfloat*>(desc, TD_FIT_WT);
        const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
        const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
        const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
        const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
        const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const int64_t atom_off = static_cast<int64_t>(idx) * 96;
        const gvec2* sc0_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC0 * stride_n);
        const gvec2* sc1_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC1 * stride_n);
        const gvec2* sc2_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC2 * stride_n);
        const float amask      = s_amask;
        const int k_slice      = lane >> 4;
        const int col          = warp_id * 16 + (lane & 15);

        fvec2 sc0 = zero_v2(), sc1 = zero_v2(), sc2 = zero_v2();
        float tgh2 = 0.0f;
        if (k_slice == 0) {
            sc0  = sc0_v2[atom_off + col];
            sc1  = sc1_v2[atom_off + col];
            sc2  = sc2_v2[atom_off + col];
            tgh2 = s_gE_i * flat_p[cfg->off_fit_w3 + col];
        }

        float dz0 = 0.0f, dz1 = 0.0f, dz2 = 0.0f;
        float dh0 = 0.0f, dh1 = 0.0f;

        float z0 = fit_iw_pk4<18, 96, 192>(s_dot_desc, w0_k4, k_slice, col, 0.0f);
        if (k_slice == 0) {
            dz0 = z0 * amask;
            dh0 = sc0.x * dz0;
            planes[FP_DH0 * stride_n + atom_off + col] = dh0;
            u.k09.buf[0][col] = dh0;
        }
        __syncthreads();

        float z1 = fit_iw_pk4<24, 96, 192>(u.k09.buf[0], w1_k4, k_slice, col, 0.0f);
        if (k_slice == 0) {
            dz1 = z1;
            dh1 = fmaf(sc1.x, dz1, dh0);
            planes[FP_DH1 * stride_n + atom_off + col] = dh1;
            u.k09.buf[1][col] = dh1;
        }
        __syncthreads();

        float z2 = fit_iw_pk4<24, 96, 192>(u.k09.buf[1], w2_k4, k_slice, col, 0.0f);
        if (k_slice == 0) {
            dz2 = z2;
            planes[FP_DH2 * stride_n + atom_off + col] = fmaf(sc2.x, dz2, dh1);
            float tgz2 = fmaf(tgh2, sc2.x, sc2.y * dz2);
            planes[FP_TGZ2 * stride_n + atom_off + col] = tgz2;
            u.k09.buf[0][col] = tgz2;
        }
        __syncthreads();

        float tgh1_val = fit_iw_pk4<24, 96, 192>(u.k09.buf[0], w2t_k4, k_slice, col, (k_slice == 0) ? tgh2 : 0.0f);
        float tgh1 = 0.0f;
        if (k_slice == 0) {
            tgh1 = tgh1_val;
            float tgz1 = fmaf(tgh1, sc1.x, sc1.y * dz1);
            planes[FP_TGZ1 * stride_n + atom_off + col] = tgz1;
            u.k09.buf[1][col] = tgz1;
        }
        __syncthreads();

        float tgh0_val = fit_iw_pk4<24, 96, 192>(u.k09.buf[1], w1t_k4, k_slice, col, (k_slice == 0) ? tgh1 : 0.0f);
        if (k_slice == 0) {
            float tgz0 = fmaf(tgh0_val, sc0.x, sc0.y * dz0);
            planes[FP_TGZ0 * stride_n + atom_off + col] = tgz0;
            u.k09.buf[0][col] = tgz0;
        }
        __syncthreads();

        if (warp_id < 5) {
            float tgd_val = fit_iw_pk4<24, 72, 192>(u.k09.buf[0], w0t_k4, k_slice, col, 0.0f);
            if (k_slice == 0 && col < 72) {
                s_tg_desc[col] = (col < 70) ? tgd_val : 0.0f;
            }
        }
        __syncthreads();
    }

    /* Phase D (K10): Persistent Readout 2nd-Order Backward -> s_tg_red[40] + TD_PARTIAL_RO */
    if (warp_id == 0) {
        readout_bwd2_w32(
            s_m, s_dm,
            desc_ptr<const gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx) * 72,
            s_tg_desc,
            desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx) * 48,
            s_dd,
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            s_amask, s_inv_d0, s_inv_dp,
            ro_p, u.ro_w, s_tg_red, lane
        );
        if (lane < 12) {
            gvec4* dst_po = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx) * 48);
            int o = lane * 4;
            fvec4 v = { u.ro_w.po[o + 0], u.ro_w.po[o + 1], u.ro_w.po[o + 2], u.ro_w.po[o + 3] };
            dst_po[lane] = v;
        }
    }
    __syncthreads();

    /* Phase E (K11): Stage s_tg_red -> s_tgr0/s_tgang & run 24-edge 192T edge_bwd2_core */
    if (tid < 32) {
        s_tgang[tid >> 2][tid & 3] = s_tg_red[8 + tid];
    } else if (tid < 40) {
        s_tgr0[tid - 32] = s_tg_red[tid - 32];
    }
    __syncthreads();

    edge_bwd2_core<192>(
        desc, b, atom_base, s_lo, s_hi, s_fid, s_ti, emax, T,
        1, 0, idx,
        s_gfi_x, s_gfi_y, s_gfi_z,
        s_freq, s_w1p, s_w1, s_pf_gam,
        s_gr0, s_gang, s_tgr0, s_tgang,
        u.k11, s_df_warp, tid
    );
}

/* ===========================================================================
 * F4: 90-CTA x 256-Thread Strict-FP64 Parallel Wgrad Reduction (:v3-rc6, ABI 2609!)
 *   - Grid (T <= 4): 90 CTAs = 51 (16x32 K_TILE=32, 2 FP64 accs/th Fit W0[15]/W1[18]/W2[18])
 *                             + 3 (8-way k-split Fit W3/b0..3)
 *                             + 31 (1 FP64-freq 16-kg + 30 pure-FP32-rad 8-kg = 976)
 *                             + 1 (4-way k-split RO 40)
 *                             + 4 (Disjoint 16-kg T<=3 / 8-kg T==4 PairFiLM + TypeEmb)
 *   - Grid (T > 4) : 86 + T + T*T CTAs (16-way k-split PF_ADJ for F4b fallback)
 * Block: 256
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(256)
void dpa4c_v3_f4_wgrad_reduce(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)emax;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    gfloat* flat_g          = desc_ptr<gfloat*>(desc, TD_FLAT_G);
    gTrainGradStats* stats  = desc_ptr<gTrainGradStats*>(desc, TD_GRAD_STATS);

    __shared__ double   s_nsq[256];
    __shared__ uint32_t s_bad[256];

    /* Overlaid disjoint-CTA work arena (~19.7 KiB max -> ~22.8 KiB total LDS, 8 CTAs/MP on 192 KiB!) */
    __shared__ union {
        struct {
            float X[32][17];
            float DX[32][17];
            float GZ[32][33];
            float TGZ[32][33];
        } a;
        struct {
            double red[8][4][32];
            double b3_red[8];
        } b;
        struct {
            double red[8][32];
        } c;
        double ro_red[4][40];
        struct {
            double pf_sum[16][16];
            double center[4][8];
            union {
                struct {
                    double pf_kred[2048];   /* 8 warps x <=16 pairs x 16 ch = 16,384 B */
                    double cen_kred[128];   /* 4 warps x 4 types x 8 ch = 1,024 B */
                } k;
                float pf_adj[16][136];
            } stage;
        } e;
        struct {
            double pf[16][16];
            float  dth_s[8];
            float  dth_d[8];
            float  dg[48];
            float  dv[48];
        } fb;
    } sh;

    int n_eff = N;
    if (((mode & TR_MODE_IS_MERGED) != 0) && (B == 1)) {
        int fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[0];
        int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
        if (nt < 0) nt = 0;
        if (nt > N) nt = N;
        n_eff = nt;
    }
    const int k11_split  = decode_k11_split(mode);
    const int shift_s    = decode_k11_shift(k11_split);
    const int n_rad_rows = n_eff * k11_split;

    /* -----------------------------------------------------------------------
     * Range A: CTAs 0..50 -> FittingNet W0 (15), W1 (18), W2 (18) 16x32 K_TILE=32 (2 FP64 accs/th!)
     * ----------------------------------------------------------------------- */
    if (bid < 51) {
        const gfloat* planes   = desc_ptr<const gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const gfloat* amask_p  = desc_ptr<const gfloat*>(desc, TD_B_AMASK);

        const gfloat* x_src = nullptr;
        const gfloat* dx_src = nullptr;
        const gfloat* gz_src = nullptr;
        const gfloat* tgz_src = nullptr;
        int x_stride = 96, rows = 96, t_idx = 0, out_off = 0;
        bool mask_dx = false;

        if (bid < 15) {
            t_idx = bid;
            x_src = desc_ptr<const gfloat*>(desc, TD_DESC);
            dx_src = desc_ptr<const gfloat*>(desc, TD_DOT_DESC);
            gz_src = planes + FP_GZ0 * stride_n;
            tgz_src = planes + FP_TGZ0 * stride_n;
            x_stride = 72; rows = 70; out_off = cfg->off_fit_w0; mask_dx = true;
        } else if (bid < 33) {
            t_idx = bid - 15;
            x_src = planes + FP_H0 * stride_n;
            dx_src = planes + FP_DH0 * stride_n;
            gz_src = planes + FP_GZ1 * stride_n;
            tgz_src = planes + FP_TGZ1 * stride_n;
            out_off = cfg->off_fit_w1;
        } else {
            t_idx = bid - 33;
            x_src = planes + FP_H1 * stride_n;
            dx_src = planes + FP_DH1 * stride_n;
            gz_src = planes + FP_GZ2 * stride_n;
            tgz_src = planes + FP_TGZ2 * stride_n;
            out_off = cfg->off_fit_w2;
        }

        const int tr = t_idx / 3;
        const int tc = t_idx - tr * 3;
        const int ly = tid >> 5;   /* 0..7 (warp_id) */
        const int lx = tid & 31;   /* 0..31 (lane) */
        const int rx = tr * 16 + lx;
        const int c  = tc * 32 + lx;
        const bool lx_x  = (lx < 16);
        const bool rx_ok = lx_x && (rx < rows);

        double acc0 = 0.0, acc1 = 0.0;

        for (int k0 = 0; k0 < n_eff; k0 += 32) {
            const int k_rem = n_eff - k0;
            if (k_rem >= 32) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k_loc = ly + j * 8;
                    int64_t ka = static_cast<int64_t>(k0 + k_loc);
                    if (lx_x) {
                        float am = mask_dx ? amask_p[ka] : 1.0f;
                        sh.a.X[k_loc][lx]  = rx_ok ? x_src[ka * x_stride + rx] : 0.0f;
                        sh.a.DX[k_loc][lx] = rx_ok ? (dx_src[ka * x_stride + rx] * am) : 0.0f;
                    }
                    sh.a.GZ[k_loc][lx]  = gz_src[ka * 96 + c];
                    sh.a.TGZ[k_loc][lx] = tgz_src[ka * 96 + c];
                }
                __syncthreads();

                #pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) {
                    double gz_v  = static_cast<double>(sh.a.GZ[kk][lx]);
                    double tgz_v = static_cast<double>(sh.a.TGZ[kk][lx]);
                    acc0 += static_cast<double>(sh.a.X[kk][ly + 0]) * tgz_v + static_cast<double>(sh.a.DX[kk][ly + 0]) * gz_v;
                    acc1 += static_cast<double>(sh.a.X[kk][ly + 8]) * tgz_v + static_cast<double>(sh.a.DX[kk][ly + 8]) * gz_v;
                }
            } else {
                /* Small-N / tail fast path (zero wasted iterations for A08 N<=12!) */
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k_loc = ly + j * 8;
                    if (k_loc < k_rem) {
                        int64_t ka = static_cast<int64_t>(k0 + k_loc);
                        if (lx_x) {
                            float am = mask_dx ? amask_p[ka] : 1.0f;
                            sh.a.X[k_loc][lx]  = rx_ok ? x_src[ka * x_stride + rx] : 0.0f;
                            sh.a.DX[k_loc][lx] = rx_ok ? (dx_src[ka * x_stride + rx] * am) : 0.0f;
                        }
                        sh.a.GZ[k_loc][lx]  = gz_src[ka * 96 + c];
                        sh.a.TGZ[k_loc][lx] = tgz_src[ka * 96 + c];
                    }
                }
                __syncthreads();

                #pragma unroll 4
                for (int kk = 0; kk < k_rem; ++kk) {
                    double gz_v  = static_cast<double>(sh.a.GZ[kk][lx]);
                    double tgz_v = static_cast<double>(sh.a.TGZ[kk][lx]);
                    acc0 += static_cast<double>(sh.a.X[kk][ly + 0]) * tgz_v + static_cast<double>(sh.a.DX[kk][ly + 0]) * gz_v;
                    acc1 += static_cast<double>(sh.a.X[kk][ly + 8]) * tgz_v + static_cast<double>(sh.a.DX[kk][ly + 8]) * gz_v;
                }
            }
            if (k0 + 32 < n_eff) __syncthreads();
        }

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        const int r0 = tr * 16 + ly;
        const int r1 = r0 + 8;
        if (r0 < rows) {
            float gv = static_cast<float>(acc0);
            flat_g[out_off + r0 * 96 + c] = gv;
            l_nsq += static_cast<double>(gv) * static_cast<double>(gv);
            l_bad |= check_bad_f32(gv, cfg->max_norm);
        }
        if (r1 < rows) {
            float gv = static_cast<float>(acc1);
            flat_g[out_off + r1 * 96 + c] = gv;
            l_nsq += static_cast<double>(gv) * static_cast<double>(gv);
            l_bad |= check_bad_f32(gv, cfg->max_norm);
        }

        emit_cta_grad_stats_w32_256(stats, bid, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* -----------------------------------------------------------------------
     * Range B: CTAs 51..53 -> 3 CTAs (32 cols/CTA x 8 warps k-split) for Fit W3/b0..3
     * ----------------------------------------------------------------------- */
    if (bid < 54) {
        const int tb      = bid - 51;
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int c       = tb * 32 + lane;
        const gfloat* planes   = desc_ptr<const gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const gfloat* h2_p     = planes + FP_H2   * stride_n;
        const gfloat* dh2_p    = planes + FP_DH2  * stride_n;
        const gfloat* tgz0_p   = planes + FP_TGZ0 * stride_n;
        const gfloat* tgz1_p   = planes + FP_TGZ1 * stride_n;
        const gfloat* tgz2_p   = planes + FP_TGZ2 * stride_n;
        const gfloat* am_p     = desc_ptr<const gfloat*>(desc, TD_B_AMASK);
        const gfloat* gE_p     = desc_ptr<const gfloat*>(desc, TD_GE);
        const bool single_batch = (B == 1);
        const float gE0 = single_batch ? gE_p[0] : 0.0f;

        double aw3 = 0.0, ab0 = 0.0, ab1 = 0.0, ab2 = 0.0, ab3 = 0.0;
        #pragma unroll 4
        for (int k = warp_id; k < n_eff; k += 8) {
            float gEk_f = (single_batch ? gE0 : gE_p[k / nat]) * am_p[k];
            double gEk  = static_cast<double>(gEk_f);
            int64_t off = static_cast<int64_t>(k) * 96 + c;
            aw3 += gEk * static_cast<double>(h2_p[off]) + static_cast<double>(dh2_p[off]);
            ab0 += static_cast<double>(tgz0_p[off]);
            ab1 += static_cast<double>(tgz1_p[off]);
            ab2 += static_cast<double>(tgz2_p[off]);
            if (tb == 0 && lane == 0) ab3 += gEk;
        }
        sh.b.red[warp_id][0][lane] = aw3;
        sh.b.red[warp_id][1][lane] = ab0;
        sh.b.red[warp_id][2][lane] = ab1;
        sh.b.red[warp_id][3][lane] = ab2;
        if (tb == 0 && lane == 0) sh.b.b3_red[warp_id] = ab3;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 32) {
            double sw3 = ((sh.b.red[0][0][tid] + sh.b.red[1][0][tid]) + (sh.b.red[2][0][tid] + sh.b.red[3][0][tid]))
                       + ((sh.b.red[4][0][tid] + sh.b.red[5][0][tid]) + (sh.b.red[6][0][tid] + sh.b.red[7][0][tid]));
            double sb0 = ((sh.b.red[0][1][tid] + sh.b.red[1][1][tid]) + (sh.b.red[2][1][tid] + sh.b.red[3][1][tid]))
                       + ((sh.b.red[4][1][tid] + sh.b.red[5][1][tid]) + (sh.b.red[6][1][tid] + sh.b.red[7][1][tid]));
            double sb1 = ((sh.b.red[0][2][tid] + sh.b.red[1][2][tid]) + (sh.b.red[2][2][tid] + sh.b.red[3][2][tid]))
                       + ((sh.b.red[4][2][tid] + sh.b.red[5][2][tid]) + (sh.b.red[6][2][tid] + sh.b.red[7][2][tid]));
            double sb2 = ((sh.b.red[0][3][tid] + sh.b.red[1][3][tid]) + (sh.b.red[2][3][tid] + sh.b.red[3][3][tid]))
                       + ((sh.b.red[4][3][tid] + sh.b.red[5][3][tid]) + (sh.b.red[6][3][tid] + sh.b.red[7][3][tid]));
            float fw3 = static_cast<float>(sw3), fb0 = static_cast<float>(sb0);
            float fb1 = static_cast<float>(sb1), fb2 = static_cast<float>(sb2);
            int col = tb * 32 + tid;
            flat_g[cfg->off_fit_w3 + col] = fw3;
            flat_g[cfg->off_fit_b0 + col] = fb0;
            flat_g[cfg->off_fit_b1 + col] = fb1;
            flat_g[cfg->off_fit_b2 + col] = fb2;
            l_nsq = static_cast<double>(fw3)*fw3 + static_cast<double>(fb0)*fb0
                  + static_cast<double>(fb1)*fb1 + static_cast<double>(fb2)*fb2;
            l_bad = check_bad_f32(fw3, cfg->max_norm) | check_bad_f32(fb0, cfg->max_norm)
                  | check_bad_f32(fb1, cfg->max_norm) | check_bad_f32(fb2, cfg->max_norm);
            if (tb == 0 && tid == 0) {
                double sb3 = ((sh.b.b3_red[0] + sh.b.b3_red[1]) + (sh.b.b3_red[2] + sh.b.b3_red[3]))
                           + ((sh.b.b3_red[4] + sh.b.b3_red[5]) + (sh.b.b3_red[6] + sh.b.b3_red[7]));
                float fb3 = static_cast<float>(sb3);
                flat_g[cfg->off_fit_b3] = fb3;
                l_nsq += static_cast<double>(fb3) * fb3;
                l_bad |= check_bad_f32(fb3, cfg->max_norm);
            }
        }
        emit_cta_grad_stats_w32_256(stats, bid, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* -----------------------------------------------------------------------
     * Range C: CTAs 54..84 -> 31 CTAs (CTA 54: 16 FP64 freqs x 16 k-groups;
     *                                  CTAs 55..84: 30 x 32 pure FP32 rad_w0/w1 x 8 k-groups!)
     * ----------------------------------------------------------------------- */
    if (bid == 54) {
        const int kg    = tid >> 4;  /* 0..15 */
        const int c_loc = tid & 15;  /* 0..15 */
        const gfloat* prad = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD);
        double acc = 0.0;
        int k = kg;
        for (; k + 48 < n_rad_rows; k += 64) {
            double d0 = reinterpret_cast<const gdouble*>(prad + static_cast<int64_t>(k + 0)  * 992)[c_loc];
            double d1 = reinterpret_cast<const gdouble*>(prad + static_cast<int64_t>(k + 16) * 992)[c_loc];
            double d2 = reinterpret_cast<const gdouble*>(prad + static_cast<int64_t>(k + 32) * 992)[c_loc];
            double d3 = reinterpret_cast<const gdouble*>(prad + static_cast<int64_t>(k + 48) * 992)[c_loc];
            acc += (d0 + d1) + (d2 + d3);
        }
        for (; k < n_rad_rows; k += 16) {
            acc += reinterpret_cast<const gdouble*>(prad + static_cast<int64_t>(k) * 992)[c_loc];
        }
        acc += shfl_xor_f64(acc, 16);
        if ((tid & 16) == 0) {
            sh.c.red[tid >> 5][c_loc] = acc;
        }
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 16) {
            double sum = ((sh.c.red[0][tid] + sh.c.red[1][tid]) + (sh.c.red[2][tid] + sh.c.red[3][tid]))
                       + ((sh.c.red[4][tid] + sh.c.red[5][tid]) + (sh.c.red[6][tid] + sh.c.red[7][tid]));
            float gf = static_cast<float>(sum);
            flat_g[cfg->off_freqs + tid] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, bid, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    if (bid < 85) {
        const int rc    = bid - 55;  /* 0..29 (30 CTAs x 32 cols x 8 k-groups = 960 rad_w0/w1!) */
        const int kg    = tid >> 5;  /* 0..7 */
        const int c_loc = tid & 31;  /* 0..31 */
        const int cc    = rc * 32 + c_loc;  /* 0..959 exact (768 rad_w0 + 192 rad_w1) */
        const int col_f = 32 + cc;
        const gfloat* prad = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD);
        double acc = 0.0;
        int k = kg;
        for (; k + 24 < n_rad_rows; k += 32) {
            float v0 = prad[static_cast<int64_t>(k + 0)  * 992 + col_f];
            float v1 = prad[static_cast<int64_t>(k + 8)  * 992 + col_f];
            float v2 = prad[static_cast<int64_t>(k + 16) * 992 + col_f];
            float v3 = prad[static_cast<int64_t>(k + 24) * 992 + col_f];
            acc += (static_cast<double>(v0) + static_cast<double>(v1))
                 + (static_cast<double>(v2) + static_cast<double>(v3));
        }
        for (; k < n_rad_rows; k += 8) {
            acc += static_cast<double>(prad[static_cast<int64_t>(k) * 992 + col_f]);
        }
        sh.c.red[kg][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 32) {
            double sum = ((sh.c.red[0][tid] + sh.c.red[1][tid]) + (sh.c.red[2][tid] + sh.c.red[3][tid]))
                       + ((sh.c.red[4][tid] + sh.c.red[5][tid]) + (sh.c.red[6][tid] + sh.c.red[7][tid]));
            float gf = static_cast<float>(sum);
            int g_off = (cc < 768) ? (cfg->off_rad_w0 + cc) : (cfg->off_rad_w1 + (cc - 768));
            flat_g[g_off] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, bid, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* -----------------------------------------------------------------------
     * Range D: CTA 85 -> Readout wa1[16], wa2[16], wp2[8] (40 cols x 4 k-groups)
     * ----------------------------------------------------------------------- */
    if (bid == 85) {
        const int kg    = tid >> 6;  /* 0..3 */
        const int c_loc = tid & 63;
        double acc = 0.0;
        if (c_loc < 40) {
            const gfloat* pro = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
            int k = kg;
            for (; k + 12 < n_eff; k += 16) {
                float v0 = pro[static_cast<int64_t>(k + 0)  * 48 + c_loc];
                float v1 = pro[static_cast<int64_t>(k + 4)  * 48 + c_loc];
                float v2 = pro[static_cast<int64_t>(k + 8)  * 48 + c_loc];
                float v3 = pro[static_cast<int64_t>(k + 12) * 48 + c_loc];
                acc += (static_cast<double>(v0) + static_cast<double>(v1))
                     + (static_cast<double>(v2) + static_cast<double>(v3));
            }
            for (; k < n_eff; k += 4) {
                acc += static_cast<double>(pro[static_cast<int64_t>(k) * 48 + c_loc]);
            }
        }
        if (kg > 0 && c_loc < 40) {
            sh.ro_red[kg][c_loc] = acc;
        }
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (kg == 0 && c_loc < 40) {
            float gf = static_cast<float>((acc + sh.ro_red[1][c_loc]) + (sh.ro_red[2][c_loc] + sh.ro_red[3][c_loc]));
            int g_off = (c_loc < 16) ? (cfg->off_wa1 + c_loc)
                      : ((c_loc < 32) ? (cfg->off_wa2 + (c_loc - 16))
                                      : (cfg->off_wp2 + (c_loc - 32)));
            flat_g[g_off] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, bid, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* -----------------------------------------------------------------------
     * Range E (T <= 4): CTAs 86..89 -> 4-Owner Disjoint 16-kg (T<=3) / 8-kg (T==4) PairFiLM + TypeEmb
     *   - owner 0: pf_w0[0..767]     (skips center red & dz!)
     *   - owner 1: pf_w0[768..1535]  (skips center red & dz!)
     *   - owner 2: pf_w1[0..767]     (skips center red, dg/dv & dz!)
     *   - owner 3: type_emb[T*8]     (skips pf_w0 & pf_w1!)
     * ----------------------------------------------------------------------- */
    if (T <= 4) {
        const int owner = bid - DPA4C_V3_F4_BASE_FB_STATS;
        if (owner >= 4) return;
        const int P = T * T;

        const gdouble* ppf     = desc_ptr<const gdouble*>(desc, TD_PARTIAL_PF);
        const gfloat* pro      = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
        const gint32* b_atype  = desc_ptr<const gint32*>(desc, TD_B_ATYPE);
        const gfloat* pf_cache = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
        const gfloat* flat_p   = desc_ptr<const gfloat*>(desc, TD_FLAT_P);
        const int pf_stride    = T * 16;

        /* Step E1: 16 k-groups for T <= 3 (4x fewer iters on A01 T=3!), 8 k-groups for T == 4 */
        if (T == 1) {
            const int g  = tid >> 4;  /* 0..15 */
            const int ch = tid & 15;
            double a00 = 0.0;
            #pragma unroll 2
            for (int r = g; r < n_rad_rows; r += 16) {
                int ar = b_atype[r >> shift_s];
                double v = ppf[static_cast<int64_t>(r) * 16 + ch];
                a00 += (ar == 0) ? v : 0.0;
            }
            a00 += shfl_xor_f64(a00, 16);
            if ((tid & 16) == 0) {
                sh.e.stage.k.pf_kred[((tid >> 5) * 1 + 0) * 16 + ch] = a00;
            }
        } else if (T == 2) {
            const int g  = tid >> 4;  /* 0..15 */
            const int ch = tid & 15;
            double a00 = 0.0, a01 = 0.0, a10 = 0.0, a11 = 0.0;
            #pragma unroll 2
            for (int r = g; r < n_rad_rows; r += 16) {
                int ar = b_atype[r >> shift_s];
                const gdouble* row = ppf + static_cast<int64_t>(r) * 32 + ch;
                double v0 = row[0], v1 = row[16];
                bool m0 = (ar == 0), m1 = (ar == 1);
                a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0;
                a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0;
            }
            a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16);
            a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16);
            if ((tid & 16) == 0) {
                int wb = (tid >> 5) * 4;
                sh.e.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
                sh.e.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
                sh.e.stage.k.pf_kred[(wb + 2) * 16 + ch] = a10;
                sh.e.stage.k.pf_kred[(wb + 3) * 16 + ch] = a11;
            }
        } else if (T == 3) {
            const int g  = tid >> 4;  /* 0..15 (cuts A01 S=2 from 54 -> 14 iters!) */
            const int ch = tid & 15;
            double a00 = 0.0, a01 = 0.0, a02 = 0.0;
            double a10 = 0.0, a11 = 0.0, a12 = 0.0;
            double a20 = 0.0, a21 = 0.0, a22 = 0.0;
            #pragma unroll 2
            for (int r = g; r < n_rad_rows; r += 16) {
                int ar = b_atype[r >> shift_s];
                const gdouble* row = ppf + static_cast<int64_t>(r) * 48 + ch;
                double v0 = row[0], v1 = row[16], v2 = row[32];
                bool m0 = (ar == 0), m1 = (ar == 1), m2 = (ar == 2);
                a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0; a02 += m0 ? v2 : 0.0;
                a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0; a12 += m1 ? v2 : 0.0;
                a20 += m2 ? v0 : 0.0; a21 += m2 ? v1 : 0.0; a22 += m2 ? v2 : 0.0;
            }
            a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16); a02 += shfl_xor_f64(a02, 16);
            a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16); a12 += shfl_xor_f64(a12, 16);
            a20 += shfl_xor_f64(a20, 16); a21 += shfl_xor_f64(a21, 16); a22 += shfl_xor_f64(a22, 16);
            if ((tid & 16) == 0) {
                int wb = (tid >> 5) * 9;
                sh.e.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
                sh.e.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
                sh.e.stage.k.pf_kred[(wb + 2) * 16 + ch] = a02;
                sh.e.stage.k.pf_kred[(wb + 3) * 16 + ch] = a10;
                sh.e.stage.k.pf_kred[(wb + 4) * 16 + ch] = a11;
                sh.e.stage.k.pf_kred[(wb + 5) * 16 + ch] = a12;
                sh.e.stage.k.pf_kred[(wb + 6) * 16 + ch] = a20;
                sh.e.stage.k.pf_kred[(wb + 7) * 16 + ch] = a21;
                sh.e.stage.k.pf_kred[(wb + 8) * 16 + ch] = a22;
            }
        } else {
            /* T == 4: 8 k-groups x 2 neighbor types/thread -> exact [8][16][16] = 2048 doubles */
            const int g    = tid >> 5;
            const int lane = tid & 31;
            const int b0   = lane >> 4;  /* 0 or 1 */
            const int b1   = b0 + 2;     /* 2 or 3 */
            const int ch   = lane & 15;
            double x0 = 0.0, x1 = 0.0, x2 = 0.0, x3 = 0.0;
            double y0 = 0.0, y1 = 0.0, y2 = 0.0, y3 = 0.0;
            #pragma unroll 2
            for (int r = g; r < n_rad_rows; r += 8) {
                int ar = b_atype[r >> shift_s];
                const gdouble* row = ppf + static_cast<int64_t>(r) * pf_stride + ch;
                double v0 = row[b0 * 16], v1 = row[b1 * 16];
                x0 += (ar == 0) ? v0 : 0.0; y0 += (ar == 0) ? v1 : 0.0;
                x1 += (ar == 1) ? v0 : 0.0; y1 += (ar == 1) ? v1 : 0.0;
                x2 += (ar == 2) ? v0 : 0.0; y2 += (ar == 2) ? v1 : 0.0;
                x3 += (ar == 3) ? v0 : 0.0; y3 += (ar == 3) ? v1 : 0.0;
            }
            int wb = g * 16;
            sh.e.stage.k.pf_kred[(wb + 0 * 4 + b0) * 16 + ch] = x0;
            sh.e.stage.k.pf_kred[(wb + 1 * 4 + b0) * 16 + ch] = x1;
            sh.e.stage.k.pf_kred[(wb + 2 * 4 + b0) * 16 + ch] = x2;
            sh.e.stage.k.pf_kred[(wb + 3 * 4 + b0) * 16 + ch] = x3;
            sh.e.stage.k.pf_kred[(wb + 0 * 4 + b1) * 16 + ch] = y0;
            sh.e.stage.k.pf_kred[(wb + 1 * 4 + b1) * 16 + ch] = y1;
            sh.e.stage.k.pf_kred[(wb + 2 * 4 + b1) * 16 + ch] = y2;
            sh.e.stage.k.pf_kred[(wb + 3 * 4 + b1) * 16 + ch] = y3;
        }

        /* Only owner 3 needs center type_emb reduction! (4 full warps 0..3 -> convergent XOR 8/16!) */
        if (owner == 3 && tid < 128) {
            const int g  = tid >> 3;  /* 0..15 */
            const int ch = tid & 7;
            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
            #pragma unroll 4
            for (int k = g; k < n_eff; k += 16) {
                int ak = b_atype[k];
                double v = static_cast<double>(pro[static_cast<int64_t>(k) * 48 + 40 + ch]);
                c0 += (ak == 0) ? v : 0.0;
                if (T >= 2) c1 += (ak == 1) ? v : 0.0;
                if (T >= 3) c2 += (ak == 2) ? v : 0.0;
                if (T == 4) c3 += (ak == 3) ? v : 0.0;
            }
            c0 += shfl_xor_f64(c0, 8); c0 += shfl_xor_f64(c0, 16);
            if (T >= 2) { c1 += shfl_xor_f64(c1, 8); c1 += shfl_xor_f64(c1, 16); }
            if (T >= 3) { c2 += shfl_xor_f64(c2, 8); c2 += shfl_xor_f64(c2, 16); }
            if (T == 4) { c3 += shfl_xor_f64(c3, 8); c3 += shfl_xor_f64(c3, 16); }
            if ((tid & 31) < 8) {
                int w = tid >> 5;
                sh.e.stage.k.cen_kred[(w * 4 + 0) * 8 + ch] = c0;
                if (T >= 2) sh.e.stage.k.cen_kred[(w * 4 + 1) * 8 + ch] = c1;
                if (T >= 3) sh.e.stage.k.cen_kred[(w * 4 + 2) * 8 + ch] = c2;
                if (T == 4) sh.e.stage.k.cen_kred[(w * 4 + 3) * 8 + ch] = c3;
            }
        }
        __syncthreads();

        /* Step E2: Unified 8-warp fold into sh.e.pf_sum[pair][ch] (& sh.e.center for owner 3) */
        if (tid < P * 16) {
            int pair = tid >> 4;
            int ch   = tid & 15;
            double sum = ((sh.e.stage.k.pf_kred[(0 * P + pair) * 16 + ch] + sh.e.stage.k.pf_kred[(1 * P + pair) * 16 + ch])
                        + (sh.e.stage.k.pf_kred[(2 * P + pair) * 16 + ch] + sh.e.stage.k.pf_kred[(3 * P + pair) * 16 + ch]))
                       + ((sh.e.stage.k.pf_kred[(4 * P + pair) * 16 + ch] + sh.e.stage.k.pf_kred[(5 * P + pair) * 16 + ch])
                        + (sh.e.stage.k.pf_kred[(6 * P + pair) * 16 + ch] + sh.e.stage.k.pf_kred[(7 * P + pair) * 16 + ch]));
            sh.e.pf_sum[pair][ch] = sum;
        }
        if (owner == 3 && tid < T * 8) {
            int a  = tid >> 3;
            int ch = tid & 7;
            sh.e.center[a][ch] = (sh.e.stage.k.cen_kred[(0 * 4 + a) * 8 + ch] + sh.e.stage.k.cen_kred[(1 * 4 + a) * 8 + ch])
                               + (sh.e.stage.k.cen_kred[(2 * 4 + a) * 8 + ch] + sh.e.stage.k.cen_kred[(3 * 4 + a) * 8 + ch]);
        }
        __syncthreads();

        /* Step E3: Disjoint PairFiLM backward — each owner does STRICTLY its own dependency cone! */
        if (tid < P * 8) {
            int p = tid >> 3;
            int c = tid & 7;
            float fgam = static_cast<float>(sh.e.pf_sum[p][c]);
            float fbet = static_cast<float>(sh.e.pf_sum[p][8 + c]);
            const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
            float th_s = pfc[176 + c];
            float th_d = pfc[184 + c];
            sh.e.stage.pf_adj[p][112 + c] = fgam * 0.1f * (1.0f - th_s * th_s);
            sh.e.stage.pf_adj[p][120 + c] = fbet * 0.1f * (1.0f - th_d * th_d);
            sh.e.stage.pf_adj[p][128 + c] = fbet;
        }
        __syncthreads();

        /* Owner 2 (pf_w1[768]): skips dg/dv, dz, AND center completely! */
        if (owner == 2) {
            double l_nsq = 0.0;
            uint32_t l_bad = 0u;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                int q = j * 256 + tid;
                int r = q >> 4;
                int c = q & 15;
                double acc = 0.0;
                for (int p = 0; p < P; ++p) {
                    acc += static_cast<double>(pf_cache[static_cast<int64_t>(p) * 192 + 128 + r])
                         * static_cast<double>(sh.e.stage.pf_adj[p][112 + c]);
                }
                float gf = static_cast<float>(acc);
                flat_g[cfg->off_pf_w1 + q] = gf;
                l_nsq += static_cast<double>(gf) * gf;
                l_bad |= check_bad_f32(gf, cfg->max_norm);
            }
            emit_cta_grad_stats_w32_256(stats, DPA4C_V3_F4_BASE_FB_STATS + 2, l_nsq, l_bad, tid, s_nsq, s_bad);
            return;
        }

        /* Owners 0, 1, 3 need dg/dv */
        for (int q = tid; q < P * 48; q += 256) {
            int p = q / 48;
            int h = q - p * 48;
            const gfloat* w1  = flat_p + cfg->off_pf_w1 + h * 16;
            const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
            float dh = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                dh = fmaf(sh.e.stage.pf_adj[p][112 + c], w1[c], fmaf(sh.e.stage.pf_adj[p][120 + c], w1[8 + c], dh));
            }
            float g = pfc[32 + h];
            float v = pfc[80 + h];
            float sig = sigmoid_f32(g);
            float silu_g = g * sig;
            float s1_g = sig * (1.0f + g * (1.0f - sig));
            sh.e.stage.pf_adj[p][16 + h] = dh * v * s1_g;
            sh.e.stage.pf_adj[p][64 + h] = dh * silu_g;
        }
        __syncthreads();

        /* Owners 0 & 1 (pf_w0[0..767] & pf_w0[768..1535]): skip dz AND center completely! */
        if (owner < 2) {
            double l_nsq = 0.0;
            uint32_t l_bad = 0u;
            int base_q = owner * 768;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                int q = base_q + j * 256 + tid;
                int r = q / 96;
                int c = q - r * 96;
                double acc = 0.0;
                for (int p = 0; p < P; ++p) {
                    acc += static_cast<double>(pf_cache[static_cast<int64_t>(p) * 192 + 16 + r])
                         * static_cast<double>(sh.e.stage.pf_adj[p][16 + c]);
                }
                float gf = static_cast<float>(acc);
                flat_g[cfg->off_pf_w0 + q] = gf;
                l_nsq += static_cast<double>(gf) * gf;
                l_bad |= check_bad_f32(gf, cfg->max_norm);
            }
            emit_cta_grad_stats_w32_256(stats, DPA4C_V3_F4_BASE_FB_STATS + owner, l_nsq, l_bad, tid, s_nsq, s_bad);
            return;
        }

        /* Owner 3 (type_emb[T*8]): computes dz & final active type_emb gradients */
        if (tid < P * 16) {
            int p = tid >> 4;
            int z = tid & 15;
            const gfloat* w0 = flat_p + cfg->off_pf_w0 + z * 96;
            float dz = 0.0f;
            #pragma unroll 4
            for (int h = 0; h < 48; ++h) {
                dz = fmaf(sh.e.stage.pf_adj[p][16 + h], w0[h], fmaf(sh.e.stage.pf_adj[p][64 + h], w0[48 + h], dz));
            }
            sh.e.stage.pf_adj[p][z] = dz;
        }
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < T * 8) {
            int a = tid >> 3;
            int c = tid & 7;
            double acc = sh.e.center[a][c];
            for (int b = 0; b < T; ++b) {
                int p_ab = a * T + b;
                int p_ba = b * T + a;
                acc += static_cast<double>(sh.e.stage.pf_adj[p_ab][128 + c])
                     + static_cast<double>(sh.e.stage.pf_adj[p_ab][0   + c])
                     + static_cast<double>(sh.e.stage.pf_adj[p_ba][128 + c])
                     + static_cast<double>(sh.e.stage.pf_adj[p_ba][8   + c]);
            }
            int ga = desc_ptr<const gint32*>(desc, TD_TYPE_IDS)[a];
            float gf = static_cast<float>(acc);
            flat_g[cfg->off_type_emb + ga * 8 + c] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, DPA4C_V3_F4_BASE_FB_STATS + 3, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* -----------------------------------------------------------------------
     * Range E_fallback (T > 4): CTAs 86..86+T-1 (Center) & 86+T..86+T+P-1 (16-way k-split PF_ADJ)
     * ----------------------------------------------------------------------- */
    if (bid < DPA4C_V3_F4_BASE_FB_STATS + T) {
        const int a = bid - DPA4C_V3_F4_BASE_FB_STATS;
        if (tid < 8) {
            const gfloat* pro     = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
            const gint32* b_atype = desc_ptr<const gint32*>(desc, TD_B_ATYPE);
            double acc = 0.0;
            for (int k = 0; k < n_eff; ++k) {
                if (b_atype[k] == a) {
                    acc += static_cast<double>(pro[static_cast<int64_t>(k) * 48 + 40 + tid]);
                }
            }
            desc_ptr<gdouble*>(desc, TD_CENTER_GRAD)[a * 8 + tid] = acc;
        }
        return;
    }

    const int pair = bid - (DPA4C_V3_F4_BASE_FB_STATS + T);
    if (pair >= T * T) return;
    const int a = pair / T;
    const int b = pair - a * T;
    const int ch = tid & 15;
    const int row = tid >> 4;   /* 0..15 */
    const gdouble* ppf    = desc_ptr<const gdouble*>(desc, TD_PARTIAL_PF);
    const gint32* b_atype = desc_ptr<const gint32*>(desc, TD_B_ATYPE);
    const int pf_stride   = T * 16;

    double acc = 0.0;
    for (int r = row; r < n_rad_rows; r += 16) {
        if (b_atype[r >> shift_s] == a) {
            acc += ppf[static_cast<int64_t>(r) * pf_stride + b * 16 + ch];
        }
    }
    sh.fb.pf[row][ch] = acc;
    __syncthreads();

    const gfloat* pf_cache = desc_ptr<const gfloat*>(desc, TD_PF_CACHE) + static_cast<int64_t>(pair) * 192;
    gfloat* pf_adj         = desc_ptr<gfloat*>(desc, TD_PF_ADJ)         + static_cast<int64_t>(pair) * 136;
    const gfloat* flat_p   = desc_ptr<const gfloat*>(desc, TD_FLAT_P);

    if (tid < 8) {
        double dgam = 0.0, dbet = 0.0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            dgam += sh.fb.pf[r][tid];
            dbet += sh.fb.pf[r][8 + tid];
        }
        float fgam = static_cast<float>(dgam);
        float fbet = static_cast<float>(dbet);
        float th_s = pf_cache[176 + tid];
        float th_d = pf_cache[184 + tid];
        float ds = fgam * 0.1f * (1.0f - th_s * th_s);
        float dd = fbet * 0.1f * (1.0f - th_d * th_d);
        sh.fb.dth_s[tid] = ds;
        sh.fb.dth_d[tid] = dd;
        pf_adj[112 + tid] = ds;
        pf_adj[120 + tid] = dd;
        pf_adj[128 + tid] = fbet;
    }
    __syncthreads();

    if (tid < 48) {
        const gfloat* w1 = flat_p + cfg->off_pf_w1 + tid * 16;
        float dh = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dh = fmaf(sh.fb.dth_s[c], w1[c], fmaf(sh.fb.dth_d[c], w1[8 + c], dh));
        }
        float g = pf_cache[32 + tid];
        float v = pf_cache[80 + tid];
        float sig = sigmoid_f32(g);
        float silu_g = g * sig;
        float s1_g = sig * (1.0f + g * (1.0f - sig));
        float dg = dh * v * s1_g;
        float dv = dh * silu_g;
        sh.fb.dg[tid] = dg;
        sh.fb.dv[tid] = dv;
        pf_adj[16 + tid] = dg;
        pf_adj[64 + tid] = dv;
    }
    __syncthreads();

    if (tid < 16) {
        const gfloat* w0 = flat_p + cfg->off_pf_w0 + tid * 96;
        float dz = 0.0f;
        #pragma unroll 4
        for (int h = 0; h < 48; ++h) {
            dz = fmaf(sh.fb.dg[h], w0[h], fmaf(sh.fb.dv[h], w0[48 + h], dz));
        }
        pf_adj[tid] = dz;
    }
}

/* ===========================================================================
 * F4b: PairFiLM + TypeEmb Finish Fallback (ONLY launched when T > 4!)
 * Grid: (18 + T), Block: 128 -> emits GRAD_STATS[86 .. 104 + T - 1]
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(128)
void dpa4c_v3_f4b_pair_finish(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)N; (void)nat; (void)emax; (void)B; (void)mode;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int P = T * T;
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* pf_cache  = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
    const gfloat* pf_adj    = desc_ptr<const gfloat*>(desc, TD_PF_ADJ);
    gfloat* flat_g          = desc_ptr<gfloat*>(desc, TD_FLAT_G);
    gTrainGradStats* stats  = desc_ptr<gTrainGradStats*>(desc, TD_GRAD_STATS);

    __shared__ double   s_nsq[128];
    __shared__ uint32_t s_bad[128];

    if (bid < 12) {
        int q = bid * 128 + tid;
        int r = q / 96;
        int c = q - r * 96;
        double acc = 0.0;
        for (int p = 0; p < P; ++p) {
            acc += static_cast<double>(pf_cache[p * 192 + 16 + r]) * static_cast<double>(pf_adj[p * 136 + 16 + c]);
        }
        float gf = static_cast<float>(acc);
        flat_g[cfg->off_pf_w0 + q] = gf;
        emit_cta_grad_stats_w32(stats, DPA4C_V3_F4_BASE_FB_STATS + bid, static_cast<double>(gf) * gf, check_bad_f32(gf, cfg->max_norm), tid, s_nsq, s_bad);
        return;
    }

    if (bid < 18) {
        int q = (bid - 12) * 128 + tid;
        int r = q >> 4;
        int c = q & 15;
        double acc = 0.0;
        for (int p = 0; p < P; ++p) {
            acc += static_cast<double>(pf_cache[p * 192 + 128 + r]) * static_cast<double>(pf_adj[p * 136 + 112 + c]);
        }
        float gf = static_cast<float>(acc);
        flat_g[cfg->off_pf_w1 + q] = gf;
        emit_cta_grad_stats_w32(stats, DPA4C_V3_F4_BASE_FB_STATS + bid, static_cast<double>(gf) * gf, check_bad_f32(gf, cfg->max_norm), tid, s_nsq, s_bad);
        return;
    }

    int a = bid - 18;
    if (a >= T) return;
    double l_nsq = 0.0;
    uint32_t l_bad = 0u;
    if (tid < 8) {
        double acc = desc_ptr<const gdouble*>(desc, TD_CENTER_GRAD)[a * 8 + tid];
        for (int b = 0; b < T; ++b) {
            int p_ab = a * T + b;
            int p_ba = b * T + a;
            acc += static_cast<double>(pf_adj[p_ab * 136 + 128 + tid])
                 + static_cast<double>(pf_adj[p_ab * 136 + 0   + tid])
                 + static_cast<double>(pf_adj[p_ba * 136 + 128 + tid])
                 + static_cast<double>(pf_adj[p_ba * 136 + 8   + tid]);
        }
        int ga = desc_ptr<const gint32*>(desc, TD_TYPE_IDS)[a];
        float gf = static_cast<float>(acc);
        flat_g[cfg->off_type_emb + ga * 8 + tid] = gf;
        l_nsq = static_cast<double>(gf) * gf;
        l_bad = check_bad_f32(gf, cfg->max_norm);
    }
    emit_cta_grad_stats_w32(stats, DPA4C_V3_F4_BASE_FB_STATS + bid, l_nsq, l_bad, tid, s_nsq, s_bad);
}

namespace {

__device__ __forceinline__ float adam_update_elem(
    int o, float g_scale, float lr_f32, float step_size, float inv_sqrt_bc2,
    float beta1, float om_beta1, double beta2_64, double om_beta2_64,
    float eps, float wd, bool dec_wd, bool zero_g,
    gfloat* __restrict__ flat_p, gfloat* __restrict__ flat_g,
    gfloat* __restrict__ flat_m, gfloat* __restrict__ flat_v
) {
    float p = flat_p[o];
    float g = flat_g[o] * g_scale;
    float m = flat_m[o];
    float v = flat_v[o];
    if (wd != 0.0f) {
        if (dec_wd) {
            p = p * (1.0f - lr_f32 * wd);
        } else {
            g = g + wd * p;
        }
    }
    m = fmaf(beta1, m, om_beta1 * g);
    double g64 = static_cast<double>(g);
    double v64 = beta2_64 * static_cast<double>(v) + om_beta2_64 * (g64 * g64);
    v = static_cast<float>(v64);
    float denom = sqrtf(v) * inv_sqrt_bc2 + eps;
    p = p - step_size * (m / denom);
    flat_p[o] = p;
    flat_m[o] = m;
    flat_v[o] = v;
    if (zero_g) flat_g[o] = 0.0f;
    return p;
}

/* Write K4-packed W_k4 (tid 0..191) & WT_k4 (tid 192..383) from 24x32 LDS tile (100% disjoint, bounds-safe for 768T!) */
__device__ __forceinline__ void write_fit_k4_from_tile_24x32_768(
    const float tile[24][33],
    gvec4* __restrict__ dst_wk4,
    gvec4* __restrict__ dst_wtk4,
    int tr, int tc, int k_groups, int out_cols, int tid
) {
    if (tid < 192) {
        int kg_loc = tid >> 5;  /* 0..5 */
        int c_l    = tid & 31;  /* 0..31 */
        int kg_glb = tr * 6 + kg_loc;
        if (kg_glb < k_groups) {
            fvec4 v = {
                tile[kg_loc * 4 + 0][c_l],
                tile[kg_loc * 4 + 1][c_l],
                tile[kg_loc * 4 + 2][c_l],
                tile[kg_loc * 4 + 3][c_l]
            };
            dst_wk4[kg_glb * 96 + tc * 32 + c_l] = v;
        }
    } else if (tid < 384) {
        int t2     = tid - 192; /* 0..191 */
        int cg_loc = t2 / 24;   /* 0..7 */
        int r_l    = t2 - cg_loc * 24;
        int out_c  = tr * 24 + r_l;
        if (out_c < out_cols) {
            int cg_glb = tc * 8 + cg_loc;
            fvec4 vt = {
                tile[r_l][cg_loc * 4 + 0],
                tile[r_l][cg_loc * 4 + 1],
                tile[r_l][cg_loc * 4 + 2],
                tile[r_l][cg_loc * 4 + 3]
            };
            dst_wtk4[cg_glb * out_cols + out_c] = vt;
        }
    }
}

}  // namespace

/* ===========================================================================
 * F5: Globally-Atomic 1-Wave 38-CTA x 768-Thread Parameter-Family FusedAdam + Split-K4 PF_CACHE
 *   - 1-barrier Warp-0 stats loop (0 s_nsq/s_bad LDS -> saves 3 KiB!)
 *   - bid 0..32  : Fit W0 (0..8), W1 (9..20), W2 (21..32) 24x32 = 1 Adam update/thread!
 *   - bid 33..34 : Radial 976 params = 1 Adam update/thread!
 *   - bid 35     : Readout + Fit biases/head 425 params = 1 Adam update/thread!
 *   - bid 36     : PairFiLM (pf_w0: 2/th, pf_w1: 1/th) + Active TE -> 1-pass L1 + 1-warp/pair Split-K4 L2!
 *   - bid 37     : Inactive TE (block-stride 768T, 100% disjoint from bid 36!)
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(DPA4C_V3_F5_BLOCK_THREADS)
void dpa4c_v3_f5_adam_and_cache(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)N; (void)nat; (void)emax; (void)B;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const gTrainConfig* cfg        = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gTrainStepSnapshot* snap = desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
    const gTrainGradStats* stats   = desc_ptr<const gTrainGradStats*>(desc, TD_GRAD_STATS);

    __shared__ int   s_skip;
    __shared__ float s_gscale;

    __shared__ union {
        float tile[24][33];
        struct {
            float w0[1536];
            float w1[768];
            float t_emb[DPA4C_TRAIN_MAX_T_ACT * 8];
            float h[16][48];
        } pf;
        struct {
            int32_t act_ids[DPA4C_TRAIN_MAX_T_ACT];
        } te;
    } u;
    static_assert(sizeof(u) <= 13312, "F5 shared union must fit <= 13 KiB");

    /* Exact 1-barrier Wave32 FP64 stats reduction (bit-exact across all 37/38 CTAs!) */
    int n_stats;
    if (mode & TR_MODE_V5_ENABLE) {
        n_stats = DPA4C_V5_COMPACT_STATS;
    } else {
        n_stats = (T <= 4) ? DPA4C_V3_F4_COMPACT_STATS : (DPA4C_V3_F4_BASE_FB_STATS + 18 + T);
    }
    if (tid < 32) {
        double v = 0.0;
        uint32_t b = 0u;
        for (int i = tid; i < n_stats; i += 32) {
            v += stats[i].norm_sq;
            b |= stats[i].bad;
        }
        v += shfl_xor_f64(v, 16); b |= __shfl_xor_sync(0xffffffffu, b, 16);
        v += shfl_xor_f64(v, 8);  b |= __shfl_xor_sync(0xffffffffu, b, 8);
        v += shfl_xor_f64(v, 4);  b |= __shfl_xor_sync(0xffffffffu, b, 4);
        v += shfl_xor_f64(v, 2);  b |= __shfl_xor_sync(0xffffffffu, b, 2);
        v += shfl_xor_f64(v, 1);  b |= __shfl_xor_sync(0xffffffffu, b, 1);
        if (tid == 0) {
            float nsq_f32 = static_cast<float>(v);
            bool is_nf = (b > 0u) || ((cfg->max_norm > 0.0f) && ((nsq_f32 != nsq_f32) || (nsq_f32 >= 1.0e38f)));
            bool skip = (snap->prev_nonfinite != 0) || is_nf;
            s_skip = skip ? 1 : 0;
            float gs = 1.0f;
            if (!skip && cfg->max_norm > 0.0f) {
                float tn = sqrtf(nsq_f32);
                float cc = cfg->max_norm / (tn + 1.0e-6f);
                gs = (cc < 1.0f) ? cc : 1.0f;
            }
            s_gscale = gs;
        }
    }
    __syncthreads();

    gfloat* flat_p = desc_ptr<gfloat*>(desc, TD_FLAT_P);
    gfloat* flat_g = desc_ptr<gfloat*>(desc, TD_FLAT_G);
    gfloat* flat_m = desc_ptr<gfloat*>(desc, TD_FLAT_M);
    gfloat* flat_v = desc_ptr<gfloat*>(desc, TD_FLAT_V);

    const bool zero_g        = (mode & TR_MODE_ZERO_GRAD) != 0;
    const bool skip          = (s_skip != 0);
    const float g_scale      = s_gscale;
    const float lr_f32       = snap->lr;
    const float step_size    = snap->step_size;
    const float inv_sqrt_bc2 = snap->inv_sqrt_bc2;
    const float beta1        = cfg->beta1;
    const float om_beta1     = cfg->om_beta1;
    const double beta2_64    = cfg->beta2_f64;
    const double om_beta2_64 = 1.0 - beta2_64;
    const float eps          = cfg->eps;
    const float wd           = cfg->weight_decay;
    const bool dec_wd        = (cfg->decoupled_wd != 0);

    if (bid == 0 && tid == 0) {
        if (skip) {
            desc_ptr<gint32*>(desc, TD_NONFINITE)[0] = 1;
        }
        if ((mode & TR_MODE_INC_STEP) && snap->raw_step < 2147483647) {
            desc_ptr<gint32*>(desc, TD_STEP_IDX)[0] = snap->raw_step + 1;
        }
    }

    /* CTAs 0..32: FittingNet W0 (0..8), W1 (9..20), W2 (21..32) 24x32 = EXACTLY 1 elem/thread! */
    if (bid < 33) {
        gfloat* fit_wt = desc_ptr<gfloat*>(desc, TD_FIT_WT);
        gvec4* dst_wk4 = nullptr;
        gvec4* dst_wtk4 = nullptr;
        int base_off = 0, rows = 96, k_groups = 24, out_cols = 96, t_idx = 0;
        if (bid < 9) {
            t_idx = bid;
            base_off = cfg->off_fit_w0;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
            rows = 70; k_groups = 18; out_cols = 72;
        } else if (bid < 21) {
            t_idx = bid - 9;
            base_off = cfg->off_fit_w1;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        } else {
            t_idx = bid - 21;
            base_off = cfg->off_fit_w2;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        }
        const int tr    = t_idx / 3;
        const int tc    = t_idx - tr * 3;
        const int r_loc = tid >> 5;  /* 0..23 */
        const int c_loc = tid & 31;  /* 0..31 */
        const int r_glb = tr * 24 + r_loc;
        const int c_glb = tc * 32 + c_loc;

        if (skip) {
            if (zero_g && r_glb < rows) {
                flat_g[base_off + r_glb * 96 + c_glb] = 0.0f;
            }
            return;
        }

        if (r_glb < rows) {
            int o = base_off + r_glb * 96 + c_glb;
            u.tile[r_loc][c_loc] = adam_update_elem(
                o, g_scale, lr_f32, step_size, inv_sqrt_bc2,
                beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
                flat_p, flat_g, flat_m, flat_v
            );
        } else {
            u.tile[r_loc][c_loc] = 0.0f;
        }
        __syncthreads();
        write_fit_k4_from_tile_24x32_768(u.tile, dst_wk4, dst_wtk4, tr, tc, k_groups, out_cols, tid);
        return;
    }

    /* CTAs 33..34: freqs[16] + rad_w0[768] + rad_w1[192] = 976 params (1 elem/thread!) */
    if (bid < 35) {
        if (tid < 512) {
            int q = (bid - 33) * 512 + tid;
            if (q < 976) {
                int o = (q < 16) ? (cfg->off_freqs + q)
                      : ((q < 784) ? (cfg->off_rad_w0 + (q - 16))
                                   : (cfg->off_rad_w1 + (q - 784)));
                if (skip) {
                    if (zero_g) flat_g[o] = 0.0f;
                } else {
                    adam_update_elem(
                        o, g_scale, lr_f32, step_size, inv_sqrt_bc2,
                        beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
                        flat_p, flat_g, flat_m, flat_v
                    );
                }
            }
        }
        return;
    }

    /* CTA 35: wa1[16], wa2[16], wp2[8], fit_b0[96], fit_b1[96], fit_b2[96], fit_w3[96], fit_b3[1] = 425 (1/th!) */
    if (bid == 35) {
        if (tid < 425) {
            int o;
            if      (tid < 16)  o = cfg->off_wa1 + tid;
            else if (tid < 32)  o = cfg->off_wa2 + (tid - 16);
            else if (tid < 40)  o = cfg->off_wp2 + (tid - 32);
            else if (tid < 136) o = cfg->off_fit_b0 + (tid - 40);
            else if (tid < 232) o = cfg->off_fit_b1 + (tid - 136);
            else if (tid < 328) o = cfg->off_fit_b2 + (tid - 232);
            else if (tid < 424) o = cfg->off_fit_w3 + (tid - 328);
            else                o = cfg->off_fit_b3;
            if (skip) {
                if (zero_g) flat_g[o] = 0.0f;
            } else {
                adam_update_elem(
                    o, g_scale, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
                    flat_p, flat_g, flat_m, flat_v
                );
            }
        }
        return;
    }

    /* CTA 36: pf_w0[1536] (2/th) + pf_w1[768] (1/th) + ACTIVE type_emb[T*8] -> 1-pass L1 + Split-K4 L2 PF_CACHE! */
    if (bid == 36) {
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);
        if (skip) {
            if (zero_g) {
                flat_g[cfg->off_pf_w0 + tid]       = 0.0f;
                flat_g[cfg->off_pf_w0 + tid + 768] = 0.0f;
                flat_g[cfg->off_pf_w1 + tid]       = 0.0f;
                if (tid < T * 8) {
                    int a = tid >> 3, c = tid & 7;
                    int ga = type_ids[a];
                    flat_g[cfg->off_type_emb + ga * 8 + c] = 0.0f;
                }
            }
            return;
        }

        u.pf.w0[tid] = adam_update_elem(
            cfg->off_pf_w0 + tid, g_scale, lr_f32, step_size, inv_sqrt_bc2,
            beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
            flat_p, flat_g, flat_m, flat_v
        );
        u.pf.w0[tid + 768] = adam_update_elem(
            cfg->off_pf_w0 + tid + 768, g_scale, lr_f32, step_size, inv_sqrt_bc2,
            beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
            flat_p, flat_g, flat_m, flat_v
        );
        u.pf.w1[tid] = adam_update_elem(
            cfg->off_pf_w1 + tid, g_scale, lr_f32, step_size, inv_sqrt_bc2,
            beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
            flat_p, flat_g, flat_m, flat_v
        );
        if (tid < T * 8) {
            int a = tid >> 3, c = tid & 7;
            int ga = type_ids[a];
            float tv = adam_update_elem(
                cfg->off_type_emb + ga * 8 + c, g_scale, lr_f32, step_size, inv_sqrt_bc2,
                beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
                flat_p, flat_g, flat_m, flat_v
            );
            desc_ptr<gfloat*>(desc, TD_T_ACT_EMB)[tid] = tv;
            u.pf.t_emb[tid] = tv;
        }
        __syncthreads();

        const int P = T * T;
        gfloat* pf_cache_all = desc_ptr<gfloat*>(desc, TD_PF_CACHE);
        /* Unified 16-pair tiled L1 (<=768T) + 1-warp/pair Split-K4 L2 (1 iter / 0 reuse barriers for T<=4; <=16 tiles for T<=16!) */
        for (int p0 = 0; p0 < P; p0 += 16) {
            int cnt = P - p0;
            if (cnt > 16) cnt = 16;
            if (tid < cnt * 16) {
                int lp   = tid >> 4;
                int k    = tid & 15;
                int pair = p0 + lp;
                int a    = pair / T;
                int b    = pair - a * T;
                pf_cache_all[static_cast<int64_t>(pair) * 192 + 16 + k] =
                    (k < 8) ? u.pf.t_emb[a * 8 + k] : u.pf.t_emb[b * 8 + (k - 8)];
            }
            if (tid < cnt * 48) {
                int lp    = tid / 48;
                int h_idx = tid - lp * 48;
                int pair  = p0 + lp;
                int a     = pair / T;
                int b     = pair - a * T;
                float g = 0.0f, v = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float ta = u.pf.t_emb[a * 8 + k];
                    g = fmaf(ta, u.pf.w0[k * 96 + h_idx],      g);
                    v = fmaf(ta, u.pf.w0[k * 96 + 48 + h_idx], v);
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float tb = u.pf.t_emb[b * 8 + k];
                    g = fmaf(tb, u.pf.w0[(k + 8) * 96 + h_idx],      g);
                    v = fmaf(tb, u.pf.w0[(k + 8) * 96 + 48 + h_idx], v);
                }
                float h = (g * sigmoid_f32(g)) * v;
                u.pf.h[lp][h_idx] = h;
                gfloat* pfc = pf_cache_all + static_cast<int64_t>(pair) * 192;
                pfc[32 + h_idx]  = g;
                pfc[80 + h_idx]  = v;
                pfc[128 + h_idx] = h;
            }
            __syncthreads();

            if (tid < cnt * 32) {
                int lp   = tid >> 5;
                int lane = tid & 31;
                int pair = p0 + lp;
                int a    = pair / T;
                int b    = pair - a * T;
                pf_l2_split_k4_w32(
                    u.pf.h[lp], u.pf.w1, &u.pf.t_emb[a * 8], &u.pf.t_emb[b * 8],
                    pf_cache_all + static_cast<int64_t>(pair) * 192, lane
                );
            }
            if (p0 + 16 < P) __syncthreads();
        }
        return;
    }

    /* CTA 37: INACTIVE type_emb[n_type_emb_elems] (100% disjoint from bid 36's active T rows!) */
    if (bid == 37) {
        if ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0) return;
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);
        if (tid < T) {
            u.te.act_ids[tid] = type_ids[tid];
        }
        __syncthreads();
        const int n_te = cfg->n_type_emb_elems;
        for (int q = tid; q < n_te; q += DPA4C_V3_F5_BLOCK_THREADS) {
            int gt = q >> 3;
            bool is_act = false;
            for (int a = 0; a < T; ++a) {
                if (u.te.act_ids[a] == gt) {
                    is_act = true;
                    break;
                }
            }
            if (!is_act) {
                int o = cfg->off_type_emb + q;
                if (skip) {
                    if (zero_g) flat_g[o] = 0.0f;
                } else {
                    float p = flat_p[o];
                    float g = 0.0f;
                    float m = flat_m[o];
                    float v = flat_v[o];
                    if (wd != 0.0f) {
                        if (dec_wd) {
                            p = p * (1.0f - lr_f32 * wd);
                        } else {
                            g = wd * p;
                        }
                    }
                    m = fmaf(beta1, m, om_beta1 * g);
                    double g64 = static_cast<double>(g);
                    double v64 = beta2_64 * static_cast<double>(v) + om_beta2_64 * (g64 * g64);
                    v = static_cast<float>(v64);
                    float denom = sqrtf(v) * inv_sqrt_bc2 + eps;
                    p = p - step_size * (m / denom);
                    flat_p[o] = p;
                    flat_m[o] = m;
                    flat_v[o] = v;
                    if (zero_g) flat_g[o] = 0.0f;
                }
            }
        }
    }
}

/* ===========================================================================
 * Eval Metrics Epilogue (Kernel #11): 1-CTA x 256T Exact FP64 [l2_e, l2_f] + Optional Guard Scan
 *   - Replaces ~35 eager PyTorch MUSA ops per disp_freq display boundary with 1 native launch!
 *   - Writes TD_EVAL_OUT[3 + slot*2 + 0..1] = (l2_e, l2_f); if TR_MODE_EVAL_GUARD also writes
 *     TD_EVAL_OUT[0..2] = (nonfinite_flag, all_flat_p_finite, step_idx).
 * Grid: 1, Block: 256
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(DPA4C_V3_EVAL_METRICS_THREADS)
void dpa4c_v3_eval_metrics(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)emax; (void)T;
    if (blockIdx.x != 0) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;  /* 0..7 */
    const int lane    = tid & 31;
    const int out_slot = (mode & TR_MODE_EVAL_SLOT_MASK) >> TR_MODE_EVAL_SLOT_SHIFT;

    __shared__ double   s_we[8];
    __shared__ double   s_wf[8];
    __shared__ uint32_t s_b[8];

    const gint32*  batch_fids = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS);
    const gdouble* atom_e     = desc_ptr<const gdouble*>(desc, TD_ATOM_E);
    const gdouble* e_lbl      = desc_ptr<const gdouble*>(desc, TD_ENERGY_LBL);
    const gvec4*   f_pred_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_F_PRED));
    const gdouble* f_lbl      = desc_ptr<const gdouble*>(desc, TD_FORCE_LBL);
    gdouble*       eval_out   = desc_ptr<gdouble*>(desc, TD_EVAL_OUT);

    /* 1. Exact FP64 energy MSE over B frames */
    const int64_t nat64 = static_cast<int64_t>(nat);
    const int64_t n64   = static_cast<int64_t>(N);
    double se_e = 0.0;
    for (int b = 0; b < B; ++b) {
        const gdouble* ae = atom_e + static_cast<int64_t>(b) * nat64;
        double e_acc = 0.0;
        for (int64_t a = tid; a < nat64; a += 256) {
            e_acc += ae[a];
        }
        e_acc = sum_32_f64(e_acc);
        if (lane == 0) s_we[warp_id] = e_acc;
        __syncthreads();
        if (tid == 0) {
            double e_tot = ((s_we[0] + s_we[1]) + (s_we[2] + s_we[3]))
                         + ((s_we[4] + s_we[5]) + (s_we[6] + s_we[7]));
            double de = e_tot - e_lbl[batch_fids[b]];
            se_e += de * de;
        }
        if (b + 1 < B) __syncthreads();
    }

    /* 2. Exact FP64 force MSE over N = B * nat atoms (uses disjoint s_wf[8] -> zero race on b == B - 1!) */
    double sf_acc = 0.0;
    for (int64_t i = tid; i < n64; i += 256) {
        int64_t b = i / nat64;
        int64_t a = i - b * nat64;
        int fid = batch_fids[b];
        fvec4 fp = f_pred_v4[i];
        const gdouble* fl = f_lbl + (static_cast<int64_t>(fid) * nat64 + a) * 3;
        double dx = static_cast<double>(fp.x) - fl[0];
        double dy = static_cast<double>(fp.y) - fl[1];
        double dz = static_cast<double>(fp.z) - fl[2];
        sf_acc += dx * dx + dy * dy + dz * dz;
    }
    sf_acc = sum_32_f64(sf_acc);
    if (lane == 0) s_wf[warp_id] = sf_acc;
    __syncthreads();

    if (tid == 0) {
        double se_f = ((s_wf[0] + s_wf[1]) + (s_wf[2] + s_wf[3]))
                    + ((s_wf[4] + s_wf[5]) + (s_wf[6] + s_wf[7]));
        eval_out[3 + out_slot * 2 + 0] = se_e / static_cast<double>(B);
        eval_out[3 + out_slot * 2 + 1] = se_f / (3.0 * static_cast<double>(N));
    }

    /* 3. Optional display-boundary finite & step guard scan */
    if (mode & TR_MODE_EVAL_GUARD) {
        const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
        const gfloat* flat_p    = desc_ptr<const gfloat*>(desc, TD_FLAT_P);
        const int64_t np64      = static_cast<int64_t>(cfg->n_params);
        uint32_t bad_p = 0u;
        for (int64_t o = tid; o < np64; o += 256) {
            float pv = flat_p[o];
            if (!(pv == pv) || !(fabsf(pv) <= 3.402823466e+38f)) {
                bad_p = 1u;
            }
        }
        bad_p |= __shfl_xor_sync(0xffffffffu, bad_p, 16);
        bad_p |= __shfl_xor_sync(0xffffffffu, bad_p, 8);
        bad_p |= __shfl_xor_sync(0xffffffffu, bad_p, 4);
        bad_p |= __shfl_xor_sync(0xffffffffu, bad_p, 2);
        bad_p |= __shfl_xor_sync(0xffffffffu, bad_p, 1);
        if (lane == 0) s_b[warp_id] = bad_p;
        __syncthreads();
        if (tid == 0) {
            uint32_t any_bad = ((s_b[0] | s_b[1]) | (s_b[2] | s_b[3]))
                             | ((s_b[4] | s_b[5]) | (s_b[6] | s_b[7]));
            eval_out[0] = static_cast<double>(desc_ptr<const gint32*>(desc, TD_NONFINITE)[0]);
            eval_out[1] = (any_bad == 0u) ? 1.0 : 0.0;
            eval_out[2] = static_cast<double>(desc_ptr<const gint32*>(desc, TD_STEP_IDX)[0]);
        }
    }
}
/* ===========================================================================
 * Phase-2 (:v5.4, ABI 2614): High-Occupancy Zero-Grid-Barrier + Dual-Bank + Multi-Arch Fit Race
 *   - P0 Fix: Exact 1/nat energy adjoint in F2_edge_1a & F123a_small (matches :v4 / PyTorch FP64)
 *   - F1 & F3a (-8..-15 CTA barriers): all-warp read-only PB resolve + Warp-0 readout_w32,
 *     plus 3 FittingNet architectures selectable in one build (`DPA_TRAIN_V5_FIT_MODE`):
 *       * pipe (`768|384|192`): 2-way ILP unrolled K4 FittingNet (9 CTA barriers)
 *       * w1   (`384T`): 12-warp K02/K07 -> 1-warp 0-CTA-barrier FIT_W1_PK4 (**2 CTA barriers!**)
 *       * b2/b4 (`384T`): M in {2, 4} atoms/CTA (2x/4x FIT_WT L2 reuse, M parallel readout_w32!)
 *   - F3b4_mix_atom dual race (`256T TILE=32` 8-warp-active restored vs `128T TILE=16` occ=8 448 CTAs!)
 *   - F45_pb CTA-45 straggler fix: 512T PF + 256T center + 3-way Split-K dz + LDS w0/w1 cache
 *   - Opt-In Experimental Barrier Modes (default OFF; bit-31 flip + volatile L2 coherent reads):
 *       F45_bar (37/38 x 256T) and A08 Small-N (N<=16) F123a_small (FIT_W1) + F3b45_small (TILE=32)
 * =========================================================================== */
namespace {

/* Exact 0-ULP Bessel (rbf, drbf_dr) reconstruction from L2-cached (sin_z, cos_z) — ZERO sincosf! */
__device__ __forceinline__ void v5_bessel_from_sc(
    float r, float fk, float sz, float cz, bool valid,
    float& rbf, float& drbf_dr
) {
    float z = valid ? (r * fk) : 1.0f;
    bool sm = fabsf(z) < 0.25f;
    float val, drbf;
    if (__builtin_expect(sm, 0)) {
        float z2 = z * z;
        float z4 = z2 * z2;
        val  = 1.0f - z2 * (1.0f / 6.0f) + z4 * (1.0f / 120.0f) - (z4 * z2) * (1.0f / 5040.0f);
        drbf = z * (-1.0f / 3.0f + z2 * (1.0f / 30.0f - z2 * (1.0f / 840.0f - z2 * (1.0f / 45360.0f))));
    } else {
        float y = sm ? 1.0f : z;
        float inv_y = 1.0f / y;
        val  = sz * inv_y;
        drbf = (y * cz - sz) * (inv_y * inv_y);
    }
    rbf     = valid ? (fk * val) : 0.0f;
    drbf_dr = valid ? ((fk * fk) * drbf) : 0.0f;
}

/* Dual-bank pointer selectors (bank==0 -> canonical Bank 0; bank==1 -> provisional Bank 1) */
__device__ __forceinline__ gfloat* pb_flat_p(const uint64_t* __restrict__ desc, int bank) {
    return desc_ptr<gfloat*>(desc, bank ? TD_PB_FLAT_P : TD_FLAT_P);
}
__device__ __forceinline__ gfloat* pb_flat_m(const uint64_t* __restrict__ desc, int bank) {
    return desc_ptr<gfloat*>(desc, bank ? TD_PB_FLAT_M : TD_FLAT_M);
}
__device__ __forceinline__ gfloat* pb_flat_v(const uint64_t* __restrict__ desc, int bank) {
    return desc_ptr<gfloat*>(desc, bank ? TD_PB_FLAT_V : TD_FLAT_V);
}
__device__ __forceinline__ gfloat* pb_t_act_emb(const uint64_t* __restrict__ desc, int bank) {
    return desc_ptr<gfloat*>(desc, bank ? TD_PB_T_ACT_EMB : TD_T_ACT_EMB);
}
__device__ __forceinline__ gfloat* pb_pf_cache(const uint64_t* __restrict__ desc, int bank) {
    return desc_ptr<gfloat*>(desc, bank ? TD_PB_PF_CACHE : TD_PF_CACHE);
}
__device__ __forceinline__ gfloat* pb_fit_wt(const uint64_t* __restrict__ desc, int bank) {
    return desc_ptr<gfloat*>(desc, bank ? TD_PB_FIT_WT : TD_FIT_WT);
}

/* Pure read-only Warp-0 provisional dual-bank state resolver (ZERO write-read race across CTAs!) */
__device__ __forceinline__ void v5_pb_resolve_w0(
    const uint64_t* __restrict__ desc, bool pb_mode, int lane,
    int& out_bank, int& out_nf
) {
    int prev_nf = desc_ptr<const gint32*>(desc, TD_NONFINITE)[0];
    if (!pb_mode) {
        out_bank = 0;
        out_nf   = prev_nf;
        return;
    }
    const gint32* pb = desc_ptr<const gint32*>(desc, TD_PB_STATE);
    int cur_bank = pb[0] & 1;
    int pending  = pb[1];
    if (pending == 0) {
        out_bank = cur_bank;
        out_nf   = prev_nf;
        return;
    }
    const gTrainGradStats* stats = desc_ptr<const gTrainGradStats*>(desc, TD_GRAD_STATS);
    uint32_t b = 0u;
    for (int i = lane; i < DPA4C_V5_PB_STATS; i += 32) {
        b |= stats[i].bad;
    }
    b |= __shfl_xor_sync(0xffffffffu, b, 16);
    b |= __shfl_xor_sync(0xffffffffu, b, 8);
    b |= __shfl_xor_sync(0xffffffffu, b, 4);
    b |= __shfl_xor_sync(0xffffffffu, b, 2);
    b |= __shfl_xor_sync(0xffffffffu, b, 1);
    if (prev_nf != 0 || b != 0u) {
        out_bank = cur_bank;
        out_nf   = 1;
    } else {
        out_bank = cur_bank ^ 1;
        out_nf   = 0;
    }
}

__device__ __forceinline__ int v5_active_bank_from_snap(const uint64_t* __restrict__ desc, int mode) {
    if ((mode & TR_MODE_V5_PB_DUAL) == 0) return 0;
    return desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT)->pad0 & 1;
}

__device__ __forceinline__ int v5_load_fid(
    const uint64_t* __restrict__ desc,
    const gTrainConfig* __restrict__ cfg,
    int b, int B, bool load_sched
) {
    if (load_sched) {
        int32_t clamped = desc_ptr<const gint32*>(desc, TD_STEP_IDX)[0];
        if (clamped < 0) clamped = 0;
        if (clamped > cfg->max_step) clamped = cfg->max_step;
        return desc_ptr<const gint32*>(desc, TD_FRAME_SCHED)[static_cast<int64_t>(clamped) * B + b];
    }
    return desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
}

template <int BLK_T>
__device__ __forceinline__ void v5_write_step_snapshot_cta0(
    const uint64_t* __restrict__ desc,
    const gTrainConfig* __restrict__ cfg,
    int B, bool save_planes, bool load_sched, int eff_bank, int eff_nf, int tid
) {
    int32_t raw_step = 0, clamped = 0;
    if (save_planes || load_sched) {
        raw_step = desc_ptr<const gint32*>(desc, TD_STEP_IDX)[0];
        clamped = raw_step;
        if (clamped < 0) clamped = 0;
        if (clamped > cfg->max_step) clamped = cfg->max_step;
    }
    if (save_planes && tid == 0) {
        gTrainStepSnapshot* snap = desc_ptr<gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
        const gfloat* lr_s  = desc_ptr<const gfloat*>(desc, TD_LR_SCHED);
        const gfloat* ss_s  = desc_ptr<const gfloat*>(desc, TD_STEP_SIZE_SCHED);
        const gfloat* bc2_s = desc_ptr<const gfloat*>(desc, TD_INV_SQRT_BC2_SCHED);
        const gfloat* pe_s  = desc_ptr<const gfloat*>(desc, TD_PREF_E_SCHED);
        const gfloat* pf_s  = desc_ptr<const gfloat*>(desc, TD_PREF_F_SCHED);
        int p_idx = load_sched ? clamped : 0;
        snap->raw_step       = raw_step;
        snap->prev_nonfinite = eff_nf;
        snap->lr             = lr_s[clamped];
        snap->step_size      = ss_s[clamped];
        snap->inv_sqrt_bc2   = bc2_s[clamped];
        snap->pref_e         = pe_s[p_idx];
        snap->pref_f         = pf_s[p_idx];
        snap->pad0           = eff_bank;
    }
    if (load_sched) {
        const gint32* f_sched = desc_ptr<const gint32*>(desc, TD_FRAME_SCHED);
        gint32* batch_fids    = desc_ptr<gint32*>(desc, TD_BATCH_FIDS);
        for (int64_t bi = tid; bi < static_cast<int64_t>(B); bi += BLK_T) {
            batch_fids[bi] = f_sched[static_cast<int64_t>(clamped) * B + bi];
        }
    }
}

/* Official MUSA 5.2 bit-31 flip grid barrier (__threadfence + atomicAdd + volatile spin + __threadfence) */
__device__ __forceinline__ void v5_sync_grids_bit31(unsigned int expected, uint32_t* arrived_gen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int nb = (blockIdx.x == 0) ? (0x80000000u - (expected - 1u)) : 1u;
        __threadfence();
        unsigned int oldArrive = atomicAdd(arrived_gen, nb);
        volatile unsigned int* v_arr = arrived_gen;
        while (((oldArrive ^ *v_arr) & 0x80000000u) == 0u) {
        }
        __threadfence();
    }
    __syncthreads();
}

/* Dual-bank out-of-place Adam update (strictly disjoint src_bank != dst_bank -> reads src, writes dst) */
__device__ __forceinline__ float adam_update_elem_pb(
    int o, float g_val, float lr_f32, float step_size, float inv_sqrt_bc2,
    float beta1, float om_beta1, double beta2_64, double om_beta2_64,
    float eps, float wd, bool dec_wd, bool zero_g, bool write_g_if_nonzero,
    const gfloat* __restrict__ src_p, const gfloat* __restrict__ src_m, const gfloat* __restrict__ src_v,
    gfloat* __restrict__ dst_p, gfloat* __restrict__ dst_m, gfloat* __restrict__ dst_v,
    gfloat* __restrict__ flat_g
) {
    float p = src_p[o];
    float g = g_val;
    float m = src_m[o];
    float v = src_v[o];
    if (wd != 0.0f) {
        if (dec_wd) {
            p = p * (1.0f - lr_f32 * wd);
        } else {
            g = g + wd * p;
        }
    }
    m = fmaf(beta1, m, om_beta1 * g);
    double g64 = static_cast<double>(g);
    double v64 = beta2_64 * static_cast<double>(v) + om_beta2_64 * (g64 * g64);
    v = static_cast<float>(v64);
    float denom = sqrtf(v) * inv_sqrt_bc2 + eps;
    p = p - step_size * (m / denom);
    dst_p[o] = p;
    dst_m[o] = m;
    dst_v[o] = v;
    if (zero_g) {
        flat_g[o] = 0.0f;
    } else if (write_g_if_nonzero) {
        flat_g[o] = g_val;
    }
    return p;
}

/* Single-bank in-place Adam update (strictly disjoint flat_p/m/v/g; zero __restrict__ aliasing UB!) */
__device__ __forceinline__ float adam_update_elem_inplace(
    int o, float g_val, float lr_f32, float step_size, float inv_sqrt_bc2,
    float beta1, float om_beta1, double beta2_64, double om_beta2_64,
    float eps, float wd, bool dec_wd, bool zero_g,
    gfloat* __restrict__ flat_p, gfloat* __restrict__ flat_m, gfloat* __restrict__ flat_v,
    gfloat* __restrict__ flat_g
) {
    float p = flat_p[o];
    float g = g_val;
    float m = flat_m[o];
    float v = flat_v[o];
    if (wd != 0.0f) {
        if (dec_wd) {
            p = p * (1.0f - lr_f32 * wd);
        } else {
            g = g + wd * p;
        }
    }
    m = fmaf(beta1, m, om_beta1 * g);
    double g64 = static_cast<double>(g);
    double v64 = beta2_64 * static_cast<double>(v) + om_beta2_64 * (g64 * g64);
    v = static_cast<float>(v64);
    float denom = sqrtf(v) * inv_sqrt_bc2 + eps;
    p = p - step_size * (m / denom);
    flat_p[o] = p;
    flat_m[o] = m;
    flat_v[o] = v;
    if (zero_g) {
        flat_g[o] = 0.0f;
    }
    return p;
}

/* Write K4-packed W_k4 & WT_k4 from 24x32 LDS tile using 256T (used by F3b45_small Phase C) */
__device__ __forceinline__ void write_fit_k4_from_tile_24x32_256(
    const float tile[24][33],
    gvec4* __restrict__ dst_wk4,
    gvec4* __restrict__ dst_wtk4,
    int tr, int tc, int k_groups, int out_cols, int tid
) {
    if (tid < 192) {
        int kg_loc = tid >> 5;
        int c_l    = tid & 31;
        int kg_glb = tr * 6 + kg_loc;
        if (kg_glb < k_groups) {
            fvec4 v = {
                tile[kg_loc * 4 + 0][c_l],
                tile[kg_loc * 4 + 1][c_l],
                tile[kg_loc * 4 + 2][c_l],
                tile[kg_loc * 4 + 3][c_l]
            };
            dst_wk4[kg_glb * 96 + tc * 32 + c_l] = v;
        }
        int cg_loc = tid / 24;
        int r_l    = tid - cg_loc * 24;
        int out_c  = tr * 24 + r_l;
        if (out_c < out_cols) {
            int cg_glb = tc * 8 + cg_loc;
            fvec4 vt = {
                tile[r_l][cg_loc * 4 + 0],
                tile[r_l][cg_loc * 4 + 1],
                tile[r_l][cg_loc * 4 + 2],
                tile[r_l][cg_loc * 4 + 3]
            };
            dst_wtk4[cg_glb * out_cols + out_c] = vt;
        }
    }
}

/* Fused 3-channel Radial L1 Pre-Activation + JVP (1 shuffle pass over r0/r1/drbf0/drbf1; low reg!) */
__device__ __forceinline__ void rad_l1_pre_dual_8(
    float r0, float r1, float dr0, float dr1, int ch,
    const fvec4 s_w1p[8][25],
    float& g0, float& g1, float& g2,
    float& v0, float& v1, float& v2,
    float& dg0, float& dg1, float& dg2,
    float& dv0, float& dv1, float& dv2
) {
    g0 = 0.0f; g1 = 0.0f; g2 = 0.0f;
    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f;
    dg0 = 0.0f; dg1 = 0.0f; dg2 = 0.0f;
    dv0 = 0.0f; dv1 = 0.0f; dv2 = 0.0f;
    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        float x_lo  = shfl_8(r0, s);
        float x_hi  = shfl_8(r1, s);
        float dx_lo = shfl_8(dr0, s);
        float dx_hi = shfl_8(dr1, s);
        fvec4 q = s_w1p[s][ch];
        g0 = fmaf(x_lo, q.x, g0); dg0 = fmaf(dx_lo, q.x, dg0);
        v0 = fmaf(x_lo, q.y, v0); dv0 = fmaf(dx_lo, q.y, dv0);
        g0 = fmaf(x_hi, q.z, g0); dg0 = fmaf(dx_hi, q.z, dg0);
        v0 = fmaf(x_hi, q.w, v0); dv0 = fmaf(dx_hi, q.w, dv0);
        q = s_w1p[s][ch + 8];
        g1 = fmaf(x_lo, q.x, g1); dg1 = fmaf(dx_lo, q.x, dg1);
        v1 = fmaf(x_lo, q.y, v1); dv1 = fmaf(dx_lo, q.y, dv1);
        g1 = fmaf(x_hi, q.z, g1); dg1 = fmaf(dx_hi, q.z, dg1);
        v1 = fmaf(x_hi, q.w, v1); dv1 = fmaf(dx_hi, q.w, dv1);
        q = s_w1p[s][ch + 16];
        g2 = fmaf(x_lo, q.x, g2); dg2 = fmaf(dx_lo, q.x, dg2);
        v2 = fmaf(x_lo, q.y, v2); dv2 = fmaf(dx_lo, q.y, dv2);
        g2 = fmaf(x_hi, q.z, g2); dg2 = fmaf(dx_hi, q.z, dg2);
        v2 = fmaf(x_hi, q.w, v2); dv2 = fmaf(dx_hi, q.w, dv2);
    }
}

/* Emit CTA stats for 768T (24 warps -> s_nsq[24], s_bad[24]) */
__device__ __forceinline__ void emit_cta_grad_stats_w32_768(
    gTrainGradStats* __restrict__ stats, int stat_idx,
    double l_nsq, uint32_t l_bad, int tid,
    double s_nsq[24], uint32_t s_bad[24]
) {
    l_nsq += shfl_xor_f64(l_nsq, 16); l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 16);
    l_nsq += shfl_xor_f64(l_nsq, 8);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 8);
    l_nsq += shfl_xor_f64(l_nsq, 4);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 4);
    l_nsq += shfl_xor_f64(l_nsq, 2);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 2);
    l_nsq += shfl_xor_f64(l_nsq, 1);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 1);
    if ((tid & 31) == 0) {
        s_nsq[tid >> 5] = l_nsq;
        s_bad[tid >> 5] = l_bad;
    }
    __syncthreads();
    if (tid < 32) {
        double v   = (tid < 24) ? s_nsq[tid] : 0.0;
        uint32_t b = (tid < 24) ? s_bad[tid] : 0u;
        v += shfl_xor_f64(v, 16); b |= __shfl_xor_sync(0xffffffffu, b, 16);
        v += shfl_xor_f64(v, 8);  b |= __shfl_xor_sync(0xffffffffu, b, 8);
        v += shfl_xor_f64(v, 4);  b |= __shfl_xor_sync(0xffffffffu, b, 4);
        v += shfl_xor_f64(v, 2);  b |= __shfl_xor_sync(0xffffffffu, b, 2);
        v += shfl_xor_f64(v, 1);  b |= __shfl_xor_sync(0xffffffffu, b, 1);
        if (tid == 0) {
            stats[stat_idx].norm_sq = v;
            stats[stat_idx].bad     = b;
            stats[stat_idx].pad0    = 0u;
        }
    }
}

/* Emit CTA stats for 384T (12 warps -> s_nsq[12], s_bad[12]) */
__device__ __forceinline__ void emit_cta_grad_stats_w32_384(
    gTrainGradStats* __restrict__ stats, int stat_idx,
    double l_nsq, uint32_t l_bad, int tid,
    double s_nsq[12], uint32_t s_bad[12]
) {
    l_nsq += shfl_xor_f64(l_nsq, 16); l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 16);
    l_nsq += shfl_xor_f64(l_nsq, 8);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 8);
    l_nsq += shfl_xor_f64(l_nsq, 4);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 4);
    l_nsq += shfl_xor_f64(l_nsq, 2);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 2);
    l_nsq += shfl_xor_f64(l_nsq, 1);  l_bad |= __shfl_xor_sync(0xffffffffu, l_bad, 1);
    if ((tid & 31) == 0) {
        s_nsq[tid >> 5] = l_nsq;
        s_bad[tid >> 5] = l_bad;
    }
    __syncthreads();
    if (tid < 32) {
        double v   = (tid < 12) ? s_nsq[tid] : 0.0;
        uint32_t b = (tid < 12) ? s_bad[tid] : 0u;
        v += shfl_xor_f64(v, 8); b |= __shfl_xor_sync(0xffffffffu, b, 8);
        v += shfl_xor_f64(v, 4); b |= __shfl_xor_sync(0xffffffffu, b, 4);
        v += shfl_xor_f64(v, 2); b |= __shfl_xor_sync(0xffffffffu, b, 2);
        v += shfl_xor_f64(v, 1); b |= __shfl_xor_sync(0xffffffffu, b, 1);
        if (tid == 0) {
            stats[stat_idx].norm_sq = v;
            stats[stat_idx].bad     = b;
            stats[stat_idx].pad0    = 0u;
        }
    }
}

/* Incremental per-channel-block (m in {0, 1, 2}) Radial W0^T dual projection (cuts live gg/gv/tgg/tgv 12 -> 4 regs!) */
__device__ __forceinline__ void rad_w0_trans_ch_8(
    int m, float gg, float gv, float tgg, float tgv,
    int ch, const fvec4 s_w1p[8][25],
    float& gr0, float& gr1, float& tgr0, float& tgr1
) {
    const int off = m * 8;
    #pragma unroll 2
    for (int s = 0; s < 8; ++s) {
        float ug  = shfl_8(gg,  s);
        float tug = shfl_8(tgg, s);
        float uv  = shfl_8(gv,  s);
        float tuv = shfl_8(tgv, s);
        fvec4 q = s_w1p[ch][s + off];
        gr0  = fmaf(uv,  q.y, fmaf(ug,  q.x, gr0));
        tgr0 = fmaf(tuv, q.y, fmaf(tug, q.x, tgr0));
        gr1  = fmaf(uv,  q.w, fmaf(ug,  q.z, gr1));
        tgr1 = fmaf(tuv, q.w, fmaf(tug, q.z, tgr1));
    }
}

/* 2-way ILP Pipelined Intra-Warp K4-Packed FittingNet GEMV (768T / 384T / 192T) */
template <int K_GROUPS, int STRIDE, int BLK_T>
__device__ __forceinline__ float fit_iw_pk4_v5(
    const float* __restrict__ s_in,
    const gvec4* __restrict__ W_k4,
    int k_slice, int col, float acc0
) {
    static_assert(BLK_T == 768 || BLK_T == 384 || BLK_T == 192, "fit_iw_pk4_v5 requires BLK_T in {192, 384, 768}");
    static_assert((K_GROUPS == 18 || K_GROUPS == 24) && (STRIDE == 96 || STRIDE == 72), "fit_iw_pk4_v5 expects exact K_GROUPS/STRIDE");
    const int col_safe = (STRIDE == 96) ? col : ((col < STRIDE) ? col : (STRIDE - 1));
    float acc1 = 0.0f;
    if constexpr (BLK_T == 768) {
        if constexpr ((K_GROUPS % 8) == 0) {
            constexpr int OCT_G = K_GROUPS / 8;
            const int g_base = k_slice * OCT_G;
            const gvec4* wp = W_k4 + g_base * STRIDE + col_safe;
            const float* xp = s_in + (g_base << 2);
            #pragma unroll
            for (int i = 0; i + 1 < OCT_G; i += 2) {
                fvec4 wa = wp[i * STRIDE];
                fvec4 wb = wp[(i + 1) * STRIDE];
                acc0 = fmaf(xp[3], wa.w, fmaf(xp[2], wa.z, fmaf(xp[1], wa.y, fmaf(xp[0], wa.x, acc0))));
                acc1 = fmaf(xp[7], wb.w, fmaf(xp[6], wb.z, fmaf(xp[5], wb.y, fmaf(xp[4], wb.x, acc1))));
                xp += 8;
            }
            if constexpr ((OCT_G & 1) != 0) {
                fvec4 w = wp[(OCT_G - 1) * STRIDE];
                acc0 = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, acc0))));
            }
        } else {
            constexpr int FULL_IT = K_GROUPS / 8;
            constexpr int REM_G   = K_GROUPS - FULL_IT * 8;
            #pragma unroll
            for (int it = 0; it < FULL_IT; ++it) {
                int g = k_slice + it * 8;
                fvec4 w = W_k4[g * STRIDE + col_safe];
                const float* xp = s_in + (g << 2);
                if ((it & 1) == 0) {
                    acc0 = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, acc0))));
                } else {
                    acc1 = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, acc1))));
                }
            }
            if (k_slice < REM_G) {
                int g = FULL_IT * 8 + k_slice;
                fvec4 w = W_k4[g * STRIDE + col_safe];
                const float* xp = s_in + (g << 2);
                acc0 = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, acc0))));
            }
        }
        float acc = acc0 + acc1;
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        return acc;
    } else if constexpr (BLK_T == 384) {
        if constexpr ((K_GROUPS % 4) == 0) {
            constexpr int QTR_G = K_GROUPS / 4;
            const int g_base = k_slice * QTR_G;
            const gvec4* wp = W_k4 + g_base * STRIDE + col_safe;
            const float* xp = s_in + (g_base << 2);
            #pragma unroll
            for (int i = 0; i + 1 < QTR_G; i += 2) {
                fvec4 wa = wp[i * STRIDE];
                fvec4 wb = wp[(i + 1) * STRIDE];
                acc0 = fmaf(xp[3], wa.w, fmaf(xp[2], wa.z, fmaf(xp[1], wa.y, fmaf(xp[0], wa.x, acc0))));
                acc1 = fmaf(xp[7], wb.w, fmaf(xp[6], wb.z, fmaf(xp[5], wb.y, fmaf(xp[4], wb.x, acc1))));
                xp += 8;
            }
            if constexpr ((QTR_G & 1) != 0) {
                fvec4 w = wp[(QTR_G - 1) * STRIDE];
                acc0 = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, acc0))));
            }
        } else {
            constexpr int FULL_IT = K_GROUPS / 4;
            constexpr int REM_G   = K_GROUPS - FULL_IT * 4;
            #pragma unroll
            for (int it = 0; it + 1 < FULL_IT; it += 2) {
                int ga = k_slice + it * 4;
                int gb = ga + 4;
                fvec4 wa = W_k4[ga * STRIDE + col_safe];
                fvec4 wb = W_k4[gb * STRIDE + col_safe];
                const float* xa = s_in + (ga << 2);
                const float* xb = s_in + (gb << 2);
                acc0 = fmaf(xa[3], wa.w, fmaf(xa[2], wa.z, fmaf(xa[1], wa.y, fmaf(xa[0], wa.x, acc0))));
                acc1 = fmaf(xb[3], wb.w, fmaf(xb[2], wb.z, fmaf(xb[1], wb.y, fmaf(xb[0], wb.x, acc1))));
            }
            if (k_slice < REM_G) {
                int g = FULL_IT * 4 + k_slice;
                fvec4 w = W_k4[g * STRIDE + col_safe];
                const float* xp = s_in + (g << 2);
                acc0 = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, acc0))));
            }
        }
        float acc = acc0 + acc1;
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        return acc;
    } else {
        static_assert(BLK_T == 192 && (K_GROUPS % 2) == 0, "192T fit_iw_pk4_v5 requires even K_GROUPS");
        constexpr int HALF_G = K_GROUPS / 2;
        const int g_base = k_slice * HALF_G;
        const gvec4* wp = W_k4 + g_base * STRIDE + col_safe;
        const float* xp = s_in + (g_base << 2);
        #pragma unroll 4
        for (int i = 0; i + 1 < HALF_G; i += 2) {
            fvec4 wa = wp[i * STRIDE];
            fvec4 wb = wp[(i + 1) * STRIDE];
            acc0 = fmaf(xp[3], wa.w, fmaf(xp[2], wa.z, fmaf(xp[1], wa.y, fmaf(xp[0], wa.x, acc0))));
            acc1 = fmaf(xp[7], wb.w, fmaf(xp[6], wb.z, fmaf(xp[5], wb.y, fmaf(xp[4], wb.x, acc1))));
            xp += 8;
        }
        if constexpr ((HALF_G & 1) != 0) {
            fvec4 w = wp[(HALF_G - 1) * STRIDE];
            acc0 = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, acc0))));
        }
        float acc = acc0 + acc1;
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        return acc;
    }
}

/* 1-Warp Zero-CTA-Barrier K4-Packed FittingNet GEMV (32 lanes x 3 outputs/lane = 96; 6x MLP!) */
template <int K_GROUPS, int STRIDE>
__device__ __forceinline__ void fit_w1_pk4(
    const float* __restrict__ s_in,
    const gvec4* __restrict__ W_k4,
    int lane,
    float& a0, float& a1, float& a2
) {
    static_assert((K_GROUPS % 2) == 0, "fit_w1_pk4 requires even K_GROUPS");
    const int c0 = lane;
    const int c1 = lane + 32;
    const int c2 = (STRIDE == 96) ? (lane + 64) : ((lane < 8) ? (lane + 64) : 71);
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    #pragma unroll 4
    for (int g = 0; g < K_GROUPS; g += 2) {
        const gvec4* wp0 = W_k4 + g * STRIDE;
        const gvec4* wp1 = wp0 + STRIDE;
        fvec4 w0a = wp0[c0], w1a = wp0[c1], w2a = wp0[c2];
        fvec4 w0b = wp1[c0], w1b = wp1[c1], w2b = wp1[c2];
        const float* xp = s_in + (g << 2);
        float x00 = xp[0], x01 = xp[1], x02 = xp[2], x03 = xp[3];
        a0 = fmaf(x03, w0a.w, fmaf(x02, w0a.z, fmaf(x01, w0a.y, fmaf(x00, w0a.x, a0))));
        a1 = fmaf(x03, w1a.w, fmaf(x02, w1a.z, fmaf(x01, w1a.y, fmaf(x00, w1a.x, a1))));
        a2 = fmaf(x03, w2a.w, fmaf(x02, w2a.z, fmaf(x01, w2a.y, fmaf(x00, w2a.x, a2))));
        float x10 = xp[4], x11 = xp[5], x12 = xp[6], x13 = xp[7];
        b0 = fmaf(x13, w0b.w, fmaf(x12, w0b.z, fmaf(x11, w0b.y, fmaf(x10, w0b.x, b0))));
        b1 = fmaf(x13, w1b.w, fmaf(x12, w1b.z, fmaf(x11, w1b.y, fmaf(x10, w1b.x, b1))));
        b2 = fmaf(x13, w2b.w, fmaf(x12, w2b.z, fmaf(x11, w2b.y, fmaf(x10, w2b.x, b2))));
    }
    a0 += b0;
    a1 += b1;
    a2 += b2;
}

/* Batched M-Atom (M in {2, 4}) 384T K4-Packed FittingNet GEMV (loads each fvec4 weight ONCE for M atoms!) */
template <int K_GROUPS, int STRIDE, int IN_STRIDE, int M>
__device__ __forceinline__ void fit_iw_pk4_bm(
    const float s_in[M][IN_STRIDE],
    const gvec4* __restrict__ W_k4,
    int k_slice, int col,
    float a[M]
) {
    const int col_safe = (STRIDE == 96) ? col : ((col < STRIDE) ? col : (STRIDE - 1));
    if constexpr ((K_GROUPS % 4) == 0) {
        constexpr int QTR_G = K_GROUPS / 4;
        const int g_base = k_slice * QTR_G;
        const gvec4* wp = W_k4 + g_base * STRIDE + col_safe;
        #pragma unroll
        for (int i = 0; i < QTR_G; ++i) {
            fvec4 w = wp[i * STRIDE];
            const int off = (g_base + i) << 2;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xp = s_in[m] + off;
                a[m] = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, a[m]))));
            }
        }
    } else {
        constexpr int FULL_IT = K_GROUPS / 4;
        constexpr int REM_G   = K_GROUPS - FULL_IT * 4;
        #pragma unroll
        for (int it = 0; it < FULL_IT; ++it) {
            int g = k_slice + it * 4;
            fvec4 w = W_k4[g * STRIDE + col_safe];
            const int off = g << 2;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xp = s_in[m] + off;
                a[m] = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, a[m]))));
            }
        }
        if (k_slice < REM_G) {
            int g = FULL_IT * 4 + k_slice;
            fvec4 w = W_k4[g * STRIDE + col_safe];
            const int off = g << 2;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xp = s_in[m] + off;
                a[m] = fmaf(xp[3], w.w, fmaf(xp[2], w.z, fmaf(xp[1], w.y, fmaf(xp[0], w.x, a[m]))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        a[m] += __shfl_xor_sync(0xffffffffu, a[m], 8);
        a[m] += __shfl_xor_sync(0xffffffffu, a[m], 16);
    }
}

/* ===========================================================================
 * Track 1 V5-F1-Edge Pipe Core (Kernels #12, #13, #14): 768T / 384T / 192T
 *   - All-warp read-only PB resolve (-1 CTA barrier) + Warp-0 readout_w32 (-7 CTA barriers: 17 -> 9!)
 *   - 2-way ILP unrolled K4 FittingNet + register-trimmed K02
 * =========================================================================== */
template <int BLK_T>
__device__ __forceinline__ void f1_v5_edge_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    constexpr int WARPS          = BLK_T / 32;
    constexpr int EDGES_PER_ITER = BLK_T / 8;
    constexpr int COLS_PER_WARP  = 96 / WARPS;
    constexpr int WARPS_72       = (72 + COLS_PER_WARP - 1) / COLS_PER_WARP;

    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;
    const int ch      = tid & 7;
    const int b       = idx / nat;
    const int a       = idx - b * nat;

    const bool is_merged   = (mode & TR_MODE_IS_MERGED) != 0;
    const bool load_sched  = (mode & TR_MODE_LOAD_SCHED) != 0;
    const bool save_planes = (mode & TR_MODE_EVAL_ONLY) == 0;
    const bool pb_mode     = (mode & TR_MODE_V5_PB_DUAL) != 0;

    __shared__ float s_m[40];
    __shared__ float s_desc[72];
    __shared__ float s_gdesc[72];
    __shared__ float s_out[WARPS][40];
    __shared__ RoF1Persist ro_p;
    __shared__ int   s_fid, s_lo, s_hi, s_ti, s_skip_atom;
    __shared__ float s_amask, s_div0, s_divp, s_inv_d0, s_inv_dp;

    __shared__ union {
        struct {
            float freq[16];
            fvec4 w1p[8][25];
            float w1[24][9];
            float pf_gb[16][17];
        } k02;
        struct {
            float buf[2][96];
            float head[WARPS];
        } k04;
        RoF1Work ro_w;
    } u;

    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);

    /* All-warp read-only dual-bank resolve: 0 shared writes, 0 CTA barriers! */
    int eff_bank = 0, eff_nf = 0;
    v5_pb_resolve_w0(desc, pb_mode, lane, eff_bank, eff_nf);
    const gfloat* flat_p = pb_flat_p(desc, eff_bank);
    const gfloat* pf_c   = pb_pf_cache(desc, eff_bank);

    if (idx == 0) {
        v5_write_step_snapshot_cta0<BLK_T>(desc, cfg, B, save_planes, load_sched, eff_bank, eff_nf, tid);
    }

    if (tid == 0) {
        int fid = v5_load_fid(desc, cfg, b, B, load_sched);
        int skip_a = 0;
        if (is_merged) {
            int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (a >= nt) {
                skip_a = 1;
                desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx] = 0.0f;
                desc_ptr<gdouble*>(desc, TD_ATOM_E)[idx] = 0.0;
            }
        }
        s_skip_atom = skip_a;
        s_fid = fid;
        if (!skip_a) {
            int64_t fa = static_cast<int64_t>(fid) * nat + a;
            int ti = is_merged
                ? desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[fa]
                : desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[a];
            float am = is_merged
                ? desc_ptr<const gfloat*>(desc, TD_ATOM_MASK_SRC)[fa]
                : 1.0f;
            float d0 = desc_ptr<const gfloat*>(desc, TD_DIV0_SRC)[fa];
            float dp = desc_ptr<const gfloat*>(desc, TD_DIVP_SRC)[fa];
            desc_ptr<gint32*>(desc, TD_B_ATYPE)[idx] = ti;
            desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx] = am;
            desc_ptr<gfloat*>(desc, TD_B_DIV0)[idx]  = d0;
            desc_ptr<gfloat*>(desc, TD_B_DIVP)[idx]  = dp;
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            s_ti     = ti;
            s_amask  = am;
            s_div0   = d0;
            s_divp   = dp;
            s_inv_d0 = 1.0f / d0;
            s_inv_dp = 1.0f / dp;
        }
    }
    load_radial_weights_lds_ge192(flat_p, cfg, u.k02.freq, u.k02.w1p, u.k02.w1, tid);
    {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k02.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        ro_p.a1[r][c] = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        ro_p.a2[r][c] = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
    }
    if (tid < 8) {
        ro_p.wp[tid >> 1][tid & 1] = flat_p[cfg->off_wp2 + tid];
    }
    __syncthreads();
    if (s_skip_atom) return;

    /* Phase 1 (K02): Register-trimmed coalesced per-edge forward */
    {
        const int lo = s_lo, hi = s_hi;
        const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
        const int64_t jet_base = static_cast<int64_t>(b) * emax;
        float acc_s0 = 0.0f;
        float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;

        for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
            if (p_base + (warp_id << 2) >= hi) break;
            int p = p_base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? desc_ptr<const gfloat*>(desc, TD_ENV)[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);

            float rad, drad_dr;
            {
                float r = valid ? desc_ptr<const gfloat*>(desc, TD_R)[ep] : 1.0f;
                float r0, dr0, cz0, sz0, r1, dr1, cz1, sz1;
                bessel_eval<true>(r, u.k02.freq[ch],     valid, r0, dr0, cz0, sz0);
                bessel_eval<true>(r, u.k02.freq[ch + 8], valid, r1, dr1, cz1, sz1);
                if (valid && save_planes) {
                    gvec2* sc_out = reinterpret_cast<gvec2*>(desc_ptr<gfloat*>(desc, TD_V5_SC_CACHE));
                    int64_t jslot = jet_base + p;
                    fvec2 sc0 = { sz0, cz0 };
                    fvec2 sc1 = { sz1, cz1 };
                    sc_out[jslot * 16 + ch]     = sc0;
                    sc_out[jslot * 16 + 8 + ch] = sc1;
                }
                rad_mlp_fwd_jvp_dual_8(r0, r1, dr0, dr1, ch, u.k02.w1p, u.k02.w1, rad, drad_dr);
            }
            if (valid) {
                gvec2* edge_jet_v2 = reinterpret_cast<gvec2*>(desc_ptr<gfloat*>(desc, TD_EDGE_JET));
                fvec2 jv = { rad, drad_dr };
                edge_jet_v2[(jet_base + p) * 8 + ch] = jv;
            }

            int pid  = valid ? desc_ptr<const gint32*>(desc, TD_PID)[ep] : 0;
            fvec4 ui = valid ? reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR))[ep] : zero_v4();
            float gam = valid ? u.k02.pf_gb[pid][ch]     : 0.0f;
            float bet = valid ? u.k02.pf_gb[pid][8 + ch] : 0.0f;
            float phi = valid ? (fmaf(rad, gam, bet) * env) : 0.0f;

            acc_s0 += phi;
            float h_l = valid ? (harmonic_lane(ch, ui.x, ui.y, ui.z) * env) : 0.0f;
            acc_a0 = fmaf(h_l, shfl_8(phi, 0), acc_a0);
            acc_a1 = fmaf(h_l, shfl_8(phi, 1), acc_a1);
            acc_a2 = fmaf(h_l, shfl_8(phi, 2), acc_a2);
            acc_a3 = fmaf(h_l, shfl_8(phi, 3), acc_a3);
        }

        acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
        acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
        acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
        acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
        acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
        if (lane < 8) {
            s_out[warp_id][lane] = acc_s0;
            s_out[warp_id][8 + lane * 4 + 0] = acc_a0;
            s_out[warp_id][8 + lane * 4 + 1] = acc_a1;
            s_out[warp_id][8 + lane * 4 + 2] = acc_a2;
            s_out[warp_id][8 + lane * 4 + 3] = acc_a3;
        }
        __syncthreads();
    }

    /* Phase 2 (Warp-0 Fold + K03_w32): balanced-tree fold + non-zero-warp b0 prefetch! */
    const int c_in_warp = lane & (COLS_PER_WARP - 1);
    const int k_slice   = (BLK_T == 768) ? (lane >> 2) : ((BLK_T == 384) ? (lane >> 3) : (lane >> 4));
    const int col       = warp_id * COLS_PER_WARP + c_in_warp;
    float b0_pre        = 0.0f;
    if (warp_id == 0) {
        auto fold_w = [&](int c) -> float {
            if constexpr (WARPS == 12) {
                float s0 = (s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]);
                float s1 = (s_out[4][c] + s_out[5][c]) + (s_out[6][c] + s_out[7][c]);
                float s2 = (s_out[8][c] + s_out[9][c]) + (s_out[10][c] + s_out[11][c]);
                return (s0 + s1) + s2;
            } else if constexpr (WARPS == 6) {
                return ((s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]))
                     + (s_out[4][c] + s_out[5][c]);
            } else {
                float s0 = ((s_out[0][c]  + s_out[1][c])  + (s_out[2][c]  + s_out[3][c]))
                         + ((s_out[4][c]  + s_out[5][c])  + (s_out[6][c]  + s_out[7][c]));
                float s1 = ((s_out[8][c]  + s_out[9][c])  + (s_out[10][c] + s_out[11][c]))
                         + ((s_out[12][c] + s_out[13][c]) + (s_out[14][c] + s_out[15][c]));
                float s2 = ((s_out[16][c] + s_out[17][c]) + (s_out[18][c] + s_out[19][c]))
                         + ((s_out[20][c] + s_out[21][c]) + (s_out[22][c] + s_out[23][c]));
                return (s0 + s1) + s2;
            }
        };
        float id0 = s_inv_d0, idp = s_inv_dp;
        s_m[lane] = fold_w(lane) * ((lane < 8) ? id0 : idp);
        if (lane < 8) s_m[32 + lane] = fold_w(32 + lane) * idp;
        __syncwarp(0xffffffffu);
        if (save_planes && lane < 10) {
            gvec4* dst_m = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_M_BUF) + static_cast<int64_t>(idx) * 40);
            int o = lane * 4;
            fvec4 mv = { s_m[o + 0], s_m[o + 1], s_m[o + 2], s_m[o + 3] };
            dst_m[lane] = mv;
        }
        readout_fwd_w32(
            s_m,
            desc_ptr<const gfloat*>(desc, TD_MEAN),
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            pb_t_act_emb(desc, eff_bank),
            s_div0, s_divp, s_ti,
            ro_p, s_desc, lane
        );
    } else if (k_slice == 0) {
        b0_pre = flat_p[cfg->off_fit_b0 + col];
    }
    __syncthreads();

    if (save_planes && tid < 18) {
        gvec4* dst_d = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DESC) + static_cast<int64_t>(idx) * 72);
        int o = tid * 4;
        fvec4 dv = { s_desc[o + 0], s_desc[o + 1], s_desc[o + 2], s_desc[o + 3] };
        dst_d[tid] = dv;
    }

    /* Phase 3 (K04): 6-Barrier 2-Way ILP Pipelined FittingNet */
    {
        const gfloat* fit_wt   = pb_fit_wt(desc, eff_bank);
        const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
        const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
        const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
        const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
        const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const int64_t atom_off = static_cast<int64_t>(idx) * 96;
        gvec2* sc0_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC0 * stride_n) : nullptr;
        gvec2* sc1_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC1 * stride_n) : nullptr;
        gvec2* sc2_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC2 * stride_n) : nullptr;
        const float amask      = s_amask;
        if (warp_id == 0 && k_slice == 0) b0_pre = flat_p[cfg->off_fit_b0 + col];

        auto flush_p = [&](int fp_idx, int bi) {
            if (save_planes && tid < 24) {
                int o = tid * 4;
                fvec4 v = { u.k04.buf[bi][o], u.k04.buf[bi][o + 1], u.k04.buf[bi][o + 2], u.k04.buf[bi][o + 3] };
                reinterpret_cast<gvec4*>(planes + fp_idx * stride_n + atom_off)[tid] = v;
            }
        };

        float h0 = 0.0f, s01 = 0.0f, s02 = 0.0f;
        float h1 = 0.0f, s11 = 0.0f, s12 = 0.0f;
        float h2 = 0.0f, s21 = 0.0f, s22 = 0.0f;

        float z0 = fit_iw_pk4_v5<18, 96, BLK_T>(s_desc, w0_k4, k_slice, col, b0_pre);
        if (k_slice == 0) { silu_d012(z0, h0, s01, s02); h0 *= amask; u.k04.buf[0][col] = h0; }
        __syncthreads();
        flush_p(FP_H0, 0);

        float z1 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k04.buf[0], w1_k4, k_slice, col, (k_slice == 0) ? flat_p[cfg->off_fit_b1 + col] : 0.0f);
        if (k_slice == 0) { float t1; silu_d012(z1, t1, s11, s12); h1 = fmaf(t1, amask, h0); u.k04.buf[1][col] = h1; }
        __syncthreads();
        flush_p(FP_H1, 1);

        float z2 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k04.buf[1], w2_k4, k_slice, col, (k_slice == 0) ? flat_p[cfg->off_fit_b2 + col] : 0.0f);
        float gh2 = 0.0f, ew = 0.0f;
        if (k_slice == 0) {
            float w3v = flat_p[cfg->off_fit_w3 + col];
            float t2;
            silu_d012(z2, t2, s21, s22);
            h2 = fmaf(t2, amask, h1);
            ew = h2 * w3v; gh2 = w3v * amask;
            u.k04.buf[0][col] = gh2 * s21;
            if (save_planes) {
                planes[FP_H2 * stride_n + atom_off + col] = h2;
                fvec2 v = { s21, gh2 * s22 };
                sc2_v2[atom_off + col] = v;
            }
        }
        ew += __shfl_xor_sync(0xffffffffu, ew, 1);
        ew += __shfl_xor_sync(0xffffffffu, ew, 2);
        if constexpr (BLK_T <= 384) {
            ew += __shfl_xor_sync(0xffffffffu, ew, 4);
        }
        if constexpr (BLK_T == 192) {
            ew += __shfl_xor_sync(0xffffffffu, ew, 8);
        }
        if (lane == 0) u.k04.head[warp_id] = ew;
        __syncthreads();
        flush_p(FP_GZ2, 0);

        if (tid == 0) {
            float y_sum = flat_p[cfg->off_fit_b3];
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) y_sum += u.k04.head[w];
            const gdouble* out_bias = desc_ptr<const gdouble*>(desc, TD_OUT_BIAS);
            double ob = (amask > 0.0f) ? out_bias[s_ti] : 0.0;
            desc_ptr<gdouble*>(desc, TD_ATOM_E)[idx] = (static_cast<double>(y_sum) + ob) * static_cast<double>(amask);
        }

        float gh1 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k04.buf[0], w2t_k4, k_slice, col, (k_slice == 0) ? gh2 : 0.0f);
        if (k_slice == 0) {
            u.k04.buf[1][col] = gh1 * s11;
            if (save_planes) { fvec2 v = { s11, gh1 * s12 }; sc1_v2[atom_off + col] = v; }
        }
        __syncthreads();
        flush_p(FP_GZ1, 1);

        float gh0 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k04.buf[1], w1t_k4, k_slice, col, (k_slice == 0) ? gh1 : 0.0f);
        if (k_slice == 0) {
            u.k04.buf[0][col] = gh0 * s01;
            if (save_planes) { fvec2 v = { s01, gh0 * s02 }; sc0_v2[atom_off + col] = v; }
        }
        __syncthreads();
        flush_p(FP_GZ0, 0);

        if (warp_id < WARPS_72) {
            float gdv = fit_iw_pk4_v5<24, 72, BLK_T>(u.k04.buf[0], w0t_k4, k_slice, col, 0.0f);
            if (k_slice == 0 && col < 72) s_gdesc[col] = (col < 70) ? gdv : 0.0f;
        }
        __syncthreads();
    }

    /* Phase 4 (Warp-0 K05_w32): non-zero warps exit immediately; 0 CTA barriers! */
    if (warp_id != 0) return;

    if (save_planes && lane < 18) {
        gvec4* dst_gd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx) * 72);
        int o = lane * 4;
        fvec4 gv = { s_gdesc[o + 0], s_gdesc[o + 1], s_gdesc[o + 2], s_gdesc[o + 3] };
        dst_gd[lane] = gv;
    }
    readout_bwd1_w32(
        s_m, s_gdesc,
        desc_ptr<const gfloat*>(desc, TD_INV_STD),
        s_amask, s_inv_d0, s_inv_dp,
        ro_p, u.ro_w, lane
    );
    if (lane < 12) {
        gvec4* dst_gr = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_RED) + static_cast<int64_t>(idx) * 48);
        int o = lane * 4;
        fvec4 v = { u.ro_w.gred[o + 0], u.ro_w.gred[o + 1], u.ro_w.gred[o + 2], u.ro_w.gred[o + 3] };
        dst_gr[lane] = v;
    }
}

/* ===========================================================================
 * Track 1 V5-F1-W1 Core (Kernel #26 + F123a_small Phase 1): 384T K02 -> 1-Warp Zero-Barrier FIT_W1_PK4
 *   - ONLY 2 TOTAL CTA BARRIERS IN THE ENTIRE KERNEL (1 setup + 1 K02 fold)!
 *   - Warp 0 executes Fold -> K03_w32 -> 6-layer FIT_W1_PK4 -> K05_w32 using __syncwarp ONLY!
 * =========================================================================== */
__device__ __forceinline__ void f1_v5_w1_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    constexpr int BLK_T          = DPA4C_V5_F1_W1_THREADS;
    constexpr int WARPS          = BLK_T / 32;
    constexpr int EDGES_PER_ITER = BLK_T / 8;

    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;
    const int ch      = tid & 7;
    const int b       = idx / nat;
    const int a       = idx - b * nat;

    const bool is_merged   = (mode & TR_MODE_IS_MERGED) != 0;
    const bool load_sched  = (mode & TR_MODE_LOAD_SCHED) != 0;
    const bool save_planes = (mode & TR_MODE_EVAL_ONLY) == 0;
    const bool pb_mode     = (mode & TR_MODE_V5_PB_DUAL) != 0;

    __shared__ float s_m[40];
    __shared__ float s_desc[72];
    __shared__ float s_gdesc[72];
    __shared__ float s_out[WARPS][40];
    __shared__ RoF1Persist ro_p;
    __shared__ int   s_fid, s_lo, s_hi, s_ti, s_skip_atom;
    __shared__ float s_amask, s_div0, s_divp, s_inv_d0, s_inv_dp;

    __shared__ union {
        struct {
            float freq[16];
            fvec4 w1p[8][25];
            float w1[24][9];
            float pf_gb[16][17];
        } k02;
        struct {
            float buf[2][96];
        } k04;
        RoF1Work ro_w;
    } u;

    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    int eff_bank = 0, eff_nf = 0;
    v5_pb_resolve_w0(desc, pb_mode, lane, eff_bank, eff_nf);
    const gfloat* flat_p = pb_flat_p(desc, eff_bank);
    const gfloat* pf_c   = pb_pf_cache(desc, eff_bank);

    if (idx == 0) {
        v5_write_step_snapshot_cta0<BLK_T>(desc, cfg, B, save_planes, load_sched, eff_bank, eff_nf, tid);
    }

    if (tid == 0) {
        int fid = v5_load_fid(desc, cfg, b, B, load_sched);
        int skip_a = 0;
        if (is_merged) {
            int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
            if (a >= nt) {
                skip_a = 1;
                desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx] = 0.0f;
                desc_ptr<gdouble*>(desc, TD_ATOM_E)[idx] = 0.0;
            }
        }
        s_skip_atom = skip_a;
        s_fid = fid;
        if (!skip_a) {
            int64_t fa = static_cast<int64_t>(fid) * nat + a;
            int ti = is_merged
                ? desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[fa]
                : desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[a];
            float am = is_merged
                ? desc_ptr<const gfloat*>(desc, TD_ATOM_MASK_SRC)[fa]
                : 1.0f;
            float d0 = desc_ptr<const gfloat*>(desc, TD_DIV0_SRC)[fa];
            float dp = desc_ptr<const gfloat*>(desc, TD_DIVP_SRC)[fa];
            desc_ptr<gint32*>(desc, TD_B_ATYPE)[idx] = ti;
            desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx] = am;
            desc_ptr<gfloat*>(desc, TD_B_DIV0)[idx]  = d0;
            desc_ptr<gfloat*>(desc, TD_B_DIVP)[idx]  = dp;
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            s_ti     = ti;
            s_amask  = am;
            s_div0   = d0;
            s_divp   = dp;
            s_inv_d0 = 1.0f / d0;
            s_inv_dp = 1.0f / dp;
        }
    }
    load_radial_weights_lds_ge192(flat_p, cfg, u.k02.freq, u.k02.w1p, u.k02.w1, tid);
    {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k02.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        ro_p.a1[r][c] = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        ro_p.a2[r][c] = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
    }
    if (tid < 8) {
        ro_p.wp[tid >> 1][tid & 1] = flat_p[cfg->off_wp2 + tid];
    }
    __syncthreads();  /* Barrier #1 of 2 */
    if (s_skip_atom) return;

    /* Phase 1 (K02): 12-warp coalesced per-edge forward (48 edges/iter) */
    {
        const int lo = s_lo, hi = s_hi;
        const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
        const int64_t jet_base = static_cast<int64_t>(b) * emax;
        float acc_s0 = 0.0f;
        float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;

        for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
            if (p_base + (warp_id << 2) >= hi) break;
            int p = p_base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? desc_ptr<const gfloat*>(desc, TD_ENV)[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);

            float rad, drad_dr;
            {
                float r = valid ? desc_ptr<const gfloat*>(desc, TD_R)[ep] : 1.0f;
                float r0, dr0, cz0, sz0, r1, dr1, cz1, sz1;
                bessel_eval<true>(r, u.k02.freq[ch],     valid, r0, dr0, cz0, sz0);
                bessel_eval<true>(r, u.k02.freq[ch + 8], valid, r1, dr1, cz1, sz1);
                if (valid && save_planes) {
                    gvec2* sc_out = reinterpret_cast<gvec2*>(desc_ptr<gfloat*>(desc, TD_V5_SC_CACHE));
                    int64_t jslot = jet_base + p;
                    fvec2 sc0 = { sz0, cz0 };
                    fvec2 sc1 = { sz1, cz1 };
                    sc_out[jslot * 16 + ch]     = sc0;
                    sc_out[jslot * 16 + 8 + ch] = sc1;
                }
                rad_mlp_fwd_jvp_dual_8(r0, r1, dr0, dr1, ch, u.k02.w1p, u.k02.w1, rad, drad_dr);
            }
            if (valid) {
                gvec2* edge_jet_v2 = reinterpret_cast<gvec2*>(desc_ptr<gfloat*>(desc, TD_EDGE_JET));
                fvec2 jv = { rad, drad_dr };
                edge_jet_v2[(jet_base + p) * 8 + ch] = jv;
            }

            int pid  = valid ? desc_ptr<const gint32*>(desc, TD_PID)[ep] : 0;
            fvec4 ui = valid ? reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR))[ep] : zero_v4();
            float gam = valid ? u.k02.pf_gb[pid][ch]     : 0.0f;
            float bet = valid ? u.k02.pf_gb[pid][8 + ch] : 0.0f;
            float phi = valid ? (fmaf(rad, gam, bet) * env) : 0.0f;

            acc_s0 += phi;
            float h_l = valid ? (harmonic_lane(ch, ui.x, ui.y, ui.z) * env) : 0.0f;
            acc_a0 = fmaf(h_l, shfl_8(phi, 0), acc_a0);
            acc_a1 = fmaf(h_l, shfl_8(phi, 1), acc_a1);
            acc_a2 = fmaf(h_l, shfl_8(phi, 2), acc_a2);
            acc_a3 = fmaf(h_l, shfl_8(phi, 3), acc_a3);
        }

        acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
        acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
        acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
        acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
        acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
        if (lane < 8) {
            s_out[warp_id][lane] = acc_s0;
            s_out[warp_id][8 + lane * 4 + 0] = acc_a0;
            s_out[warp_id][8 + lane * 4 + 1] = acc_a1;
            s_out[warp_id][8 + lane * 4 + 2] = acc_a2;
            s_out[warp_id][8 + lane * 4 + 3] = acc_a3;
        }
        __syncthreads();  /* Barrier #2 of 2 (FINAL CTA barrier!) */
    }

    /* Warps 1..11 retire; Warp 0 runs Fold -> K03_w32 -> 6-layer FIT_W1_PK4 -> K05_w32 with 0 CTA barriers! */
    if (warp_id == 0) {
        auto fold_w = [&](int c) -> float {
            float s0 = (s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]);
            float s1 = (s_out[4][c] + s_out[5][c]) + (s_out[6][c] + s_out[7][c]);
            float s2 = (s_out[8][c] + s_out[9][c]) + (s_out[10][c] + s_out[11][c]);
            return (s0 + s1) + s2;
        };
        float id0 = s_inv_d0, idp = s_inv_dp;
        s_m[lane] = fold_w(lane) * ((lane < 8) ? id0 : idp);
        if (lane < 8) s_m[32 + lane] = fold_w(32 + lane) * idp;
        __syncwarp(0xffffffffu);
        if (save_planes && lane < 10) {
            gvec4* dst_m = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_M_BUF) + static_cast<int64_t>(idx) * 40);
            int o = lane * 4;
            fvec4 mv = { s_m[o + 0], s_m[o + 1], s_m[o + 2], s_m[o + 3] };
            dst_m[lane] = mv;
        }
        readout_fwd_w32(
            s_m,
            desc_ptr<const gfloat*>(desc, TD_MEAN),
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            pb_t_act_emb(desc, eff_bank),
            s_div0, s_divp, s_ti,
            ro_p, s_desc, lane
        );
        __syncwarp(0xffffffffu);

        if (save_planes && lane < 18) {
            gvec4* dst_d = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DESC) + static_cast<int64_t>(idx) * 72);
            int o = lane * 4;
            fvec4 dv = { s_desc[o + 0], s_desc[o + 1], s_desc[o + 2], s_desc[o + 3] };
            dst_d[lane] = dv;
        }

        /* 1-Warp Zero-CTA-Barrier 6-layer FittingNet (3 outputs/lane = 96; 100% 128B coalesced!) */
        {
            const gfloat* fit_wt   = pb_fit_wt(desc, eff_bank);
            const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
            const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
            const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
            const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
            const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
            const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
            gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
            const int64_t stride_n = static_cast<int64_t>(N) * 96;
            const int64_t atom_off = static_cast<int64_t>(idx) * 96;
            gvec2* sc0_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC0 * stride_n) : nullptr;
            gvec2* sc1_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC1 * stride_n) : nullptr;
            gvec2* sc2_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC2 * stride_n) : nullptr;
            const float amask      = s_amask;
            const int c0 = lane, c1 = lane + 32, c2 = lane + 64;

            /* Layer 0 Forward */
            float z0_0 = flat_p[cfg->off_fit_b0 + c0];
            float z0_1 = flat_p[cfg->off_fit_b0 + c1];
            float z0_2 = flat_p[cfg->off_fit_b0 + c2];
            fit_w1_pk4<18, 96>(s_desc, w0_k4, lane, z0_0, z0_1, z0_2);
            float h0_0, s01_0, s02_0, h0_1, s01_1, s02_1, h0_2, s01_2, s02_2;
            silu_d012(z0_0, h0_0, s01_0, s02_0); h0_0 *= amask;
            silu_d012(z0_1, h0_1, s01_1, s02_1); h0_1 *= amask;
            silu_d012(z0_2, h0_2, s01_2, s02_2); h0_2 *= amask;
            u.k04.buf[0][c0] = h0_0; u.k04.buf[0][c1] = h0_1; u.k04.buf[0][c2] = h0_2;
            if (save_planes) {
                gfloat* dst = planes + FP_H0 * stride_n + atom_off;
                dst[c0] = h0_0; dst[c1] = h0_1; dst[c2] = h0_2;
            }
            __syncwarp(0xffffffffu);

            /* Layer 1 Forward */
            float z1_0 = flat_p[cfg->off_fit_b1 + c0];
            float z1_1 = flat_p[cfg->off_fit_b1 + c1];
            float z1_2 = flat_p[cfg->off_fit_b1 + c2];
            fit_w1_pk4<24, 96>(u.k04.buf[0], w1_k4, lane, z1_0, z1_1, z1_2);
            float t1_0, s11_0, s12_0, t1_1, s11_1, s12_1, t1_2, s11_2, s12_2;
            silu_d012(z1_0, t1_0, s11_0, s12_0); float h1_0 = fmaf(t1_0, amask, h0_0);
            silu_d012(z1_1, t1_1, s11_1, s12_1); float h1_1 = fmaf(t1_1, amask, h0_1);
            silu_d012(z1_2, t1_2, s11_2, s12_2); float h1_2 = fmaf(t1_2, amask, h0_2);
            u.k04.buf[1][c0] = h1_0; u.k04.buf[1][c1] = h1_1; u.k04.buf[1][c2] = h1_2;
            if (save_planes) {
                gfloat* dst = planes + FP_H1 * stride_n + atom_off;
                dst[c0] = h1_0; dst[c1] = h1_1; dst[c2] = h1_2;
            }
            __syncwarp(0xffffffffu);

            /* Layer 2 Forward + Head + Layer 2 Bwd1 */
            float z2_0 = flat_p[cfg->off_fit_b2 + c0];
            float z2_1 = flat_p[cfg->off_fit_b2 + c1];
            float z2_2 = flat_p[cfg->off_fit_b2 + c2];
            fit_w1_pk4<24, 96>(u.k04.buf[1], w2_k4, lane, z2_0, z2_1, z2_2);
            float t2_0, s21_0, s22_0, t2_1, s21_1, s22_1, t2_2, s21_2, s22_2;
            silu_d012(z2_0, t2_0, s21_0, s22_0); float h2_0 = fmaf(t2_0, amask, h1_0);
            silu_d012(z2_1, t2_1, s21_1, s22_1); float h2_1 = fmaf(t2_1, amask, h1_1);
            silu_d012(z2_2, t2_2, s21_2, s22_2); float h2_2 = fmaf(t2_2, amask, h1_2);
            float w3_0 = flat_p[cfg->off_fit_w3 + c0];
            float w3_1 = flat_p[cfg->off_fit_w3 + c1];
            float w3_2 = flat_p[cfg->off_fit_w3 + c2];
            float ew = fmaf(h2_2, w3_2, fmaf(h2_1, w3_1, h2_0 * w3_0));
            ew += __shfl_xor_sync(0xffffffffu, ew, 16);
            ew += __shfl_xor_sync(0xffffffffu, ew, 8);
            ew += __shfl_xor_sync(0xffffffffu, ew, 4);
            ew += __shfl_xor_sync(0xffffffffu, ew, 2);
            ew += __shfl_xor_sync(0xffffffffu, ew, 1);
            if (lane == 0) {
                float y_sum = ew + flat_p[cfg->off_fit_b3];
                const gdouble* out_bias = desc_ptr<const gdouble*>(desc, TD_OUT_BIAS);
                double ob = (amask > 0.0f) ? out_bias[s_ti] : 0.0;
                desc_ptr<gdouble*>(desc, TD_ATOM_E)[idx] = (static_cast<double>(y_sum) + ob) * static_cast<double>(amask);
            }
            float gh2_0 = w3_0 * amask, gh2_1 = w3_1 * amask, gh2_2 = w3_2 * amask;
            float gz2_0 = gh2_0 * s21_0, gz2_1 = gh2_1 * s21_1, gz2_2 = gh2_2 * s21_2;
            u.k04.buf[0][c0] = gz2_0; u.k04.buf[0][c1] = gz2_1; u.k04.buf[0][c2] = gz2_2;
            if (save_planes) {
                gfloat* dh2 = planes + FP_H2 * stride_n + atom_off;
                dh2[c0] = h2_0; dh2[c1] = h2_1; dh2[c2] = h2_2;
                gfloat* dgz = planes + FP_GZ2 * stride_n + atom_off;
                dgz[c0] = gz2_0; dgz[c1] = gz2_1; dgz[c2] = gz2_2;
                fvec2 v0 = { s21_0, gh2_0 * s22_0 }; sc2_v2[atom_off + c0] = v0;
                fvec2 v1 = { s21_1, gh2_1 * s22_1 }; sc2_v2[atom_off + c1] = v1;
                fvec2 v2 = { s21_2, gh2_2 * s22_2 }; sc2_v2[atom_off + c2] = v2;
            }
            __syncwarp(0xffffffffu);

            /* Layer 1 Bwd1 */
            float gh1_0 = gh2_0, gh1_1 = gh2_1, gh1_2 = gh2_2;
            fit_w1_pk4<24, 96>(u.k04.buf[0], w2t_k4, lane, gh1_0, gh1_1, gh1_2);
            float gz1_0 = gh1_0 * s11_0, gz1_1 = gh1_1 * s11_1, gz1_2 = gh1_2 * s11_2;
            u.k04.buf[1][c0] = gz1_0; u.k04.buf[1][c1] = gz1_1; u.k04.buf[1][c2] = gz1_2;
            if (save_planes) {
                gfloat* dgz = planes + FP_GZ1 * stride_n + atom_off;
                dgz[c0] = gz1_0; dgz[c1] = gz1_1; dgz[c2] = gz1_2;
                fvec2 v0 = { s11_0, gh1_0 * s12_0 }; sc1_v2[atom_off + c0] = v0;
                fvec2 v1 = { s11_1, gh1_1 * s12_1 }; sc1_v2[atom_off + c1] = v1;
                fvec2 v2 = { s11_2, gh1_2 * s12_2 }; sc1_v2[atom_off + c2] = v2;
            }
            __syncwarp(0xffffffffu);

            /* Layer 0 Bwd1 */
            float gh0_0 = gh1_0, gh0_1 = gh1_1, gh0_2 = gh1_2;
            fit_w1_pk4<24, 96>(u.k04.buf[1], w1t_k4, lane, gh0_0, gh0_1, gh0_2);
            float gz0_0 = gh0_0 * s01_0, gz0_1 = gh0_1 * s01_1, gz0_2 = gh0_2 * s01_2;
            u.k04.buf[0][c0] = gz0_0; u.k04.buf[0][c1] = gz0_1; u.k04.buf[0][c2] = gz0_2;
            if (save_planes) {
                gfloat* dgz = planes + FP_GZ0 * stride_n + atom_off;
                dgz[c0] = gz0_0; dgz[c1] = gz0_1; dgz[c2] = gz0_2;
                fvec2 v0 = { s01_0, gh0_0 * s02_0 }; sc0_v2[atom_off + c0] = v0;
                fvec2 v1 = { s01_1, gh0_1 * s02_1 }; sc0_v2[atom_off + c1] = v1;
                fvec2 v2 = { s01_2, gh0_2 * s02_2 }; sc0_v2[atom_off + c2] = v2;
            }
            __syncwarp(0xffffffffu);

            /* Input Bwd1 (STRIDE = 72; pad cols 70, 71 to 0.0f) */
            float gd0 = 0.0f, gd1 = 0.0f, gd2 = 0.0f;
            fit_w1_pk4<24, 72>(u.k04.buf[0], w0t_k4, lane, gd0, gd1, gd2);
            s_gdesc[c0] = gd0;
            s_gdesc[c1] = gd1;
            if (lane < 8) s_gdesc[c2] = (c2 < 70) ? gd2 : 0.0f;
            __syncwarp(0xffffffffu);
        }

        if (save_planes && lane < 18) {
            gvec4* dst_gd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx) * 72);
            int o = lane * 4;
            fvec4 gv = { s_gdesc[o + 0], s_gdesc[o + 1], s_gdesc[o + 2], s_gdesc[o + 3] };
            dst_gd[lane] = gv;
        }
        readout_bwd1_w32(
            s_m, s_gdesc,
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            s_amask, s_inv_d0, s_inv_dp,
            ro_p, u.ro_w, lane
        );
        if (lane < 12) {
            gvec4* dst_gr = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_RED) + static_cast<int64_t>(idx) * 48);
            int o = lane * 4;
            fvec4 v = { u.ro_w.gred[o + 0], u.ro_w.gred[o + 1], u.ro_w.gred[o + 2], u.ro_w.gred[o + 3] };
            dst_gr[lane] = v;
        }
    }
}

/* ===========================================================================
 * Track 1 V5-F1-BM Core (Kernels #28 & #30): M in {2, 4} Atoms/CTA x 384T
 *   - 2x/4x FIT_WT L2 weight reuse, shared radial/PF staging, M parallel readout_w32 warps!
 *   - Exact N % M != 0 and B >= 1 merged phantom-atom safety; <= 16 KiB static LDS!
 * =========================================================================== */
template <int M>
__device__ __forceinline__ void f1_v5_bm_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    static_assert(M == 2 || M == 4, "f1_v5_bm_impl supports M == 2 or M == 4");
    constexpr int BLK_T          = 384;
    constexpr int WARPS          = 12;
    constexpr int WARPS_PER_ATOM = WARPS / M;
    constexpr int EDGES_PER_ITER = WARPS_PER_ATOM * 4;

    const int bid     = static_cast<int>(blockIdx.x);
    const int base_idx = bid * M;
    if (base_idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const bool is_merged   = (mode & TR_MODE_IS_MERGED) != 0;
    const bool load_sched  = (mode & TR_MODE_LOAD_SCHED) != 0;
    const bool save_planes = (mode & TR_MODE_EVAL_ONLY) == 0;
    const bool pb_mode     = (mode & TR_MODE_V5_PB_DUAL) != 0;

    __shared__ float s_m[M][40];
    __shared__ float s_desc[M][72];
    __shared__ float s_gdesc[M][72];
    __shared__ float s_out[M][WARPS_PER_ATOM][40];
    __shared__ RoF1Persist ro_p[M];
    __shared__ int   s_b[M], s_fid[M], s_lo[M], s_hi[M], s_ti[M], s_skip_atom[M];
    __shared__ float s_amask[M], s_div0[M], s_divp[M], s_inv_d0[M], s_inv_dp[M];

    __shared__ union {
        struct {
            float freq[16];
            fvec4 w1p[8][25];
            float w1[24][9];
            float pf_gb[16][17];
        } k02;
        struct {
            float buf[2][M][96];
            float s01[M][96];
            float s02[M][96];
            float s11[M][96];
            float s12[M][96];
            float head[M][WARPS];
        } k04;
        RoF1Work ro_w[M];
    } u;
    static_assert(sizeof(u) <= 10240, "f1_v5_bm_impl shared union must fit <= 10 KiB");

    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    int eff_bank = 0, eff_nf = 0;
    v5_pb_resolve_w0(desc, pb_mode, lane, eff_bank, eff_nf);
    const gfloat* flat_p = pb_flat_p(desc, eff_bank);
    const gfloat* pf_c   = pb_pf_cache(desc, eff_bank);

    if (bid == 0) {
        v5_write_step_snapshot_cta0<BLK_T>(desc, cfg, B, save_planes, load_sched, eff_bank, eff_nf, tid);
    }

    if (tid < M) {
        const int m = tid;
        const int idx_m = base_idx + m;
        if (idx_m >= N) {
            s_skip_atom[m] = 1;
            s_amask[m] = 0.0f;
            s_ti[m] = 0;
        } else {
            const int b = idx_m / nat;
            const int a = idx_m - b * nat;
            int fid = v5_load_fid(desc, cfg, b, B, load_sched);
            int skip_a = 0;
            if (is_merged) {
                int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f);
                if (a >= nt) {
                    skip_a = 1;
                    desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx_m] = 0.0f;
                    desc_ptr<gdouble*>(desc, TD_ATOM_E)[idx_m] = 0.0;
                }
            }
            s_skip_atom[m] = skip_a;
            s_b[m] = b;
            s_fid[m] = fid;
            if (!skip_a) {
                int64_t fa = static_cast<int64_t>(fid) * nat + a;
                int ti = is_merged
                    ? desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[fa]
                    : desc_ptr<const gint32*>(desc, TD_ATYPE_SRC)[a];
                float am = is_merged
                    ? desc_ptr<const gfloat*>(desc, TD_ATOM_MASK_SRC)[fa]
                    : 1.0f;
                float d0 = desc_ptr<const gfloat*>(desc, TD_DIV0_SRC)[fa];
                float dp = desc_ptr<const gfloat*>(desc, TD_DIVP_SRC)[fa];
                desc_ptr<gint32*>(desc, TD_B_ATYPE)[idx_m] = ti;
                desc_ptr<gfloat*>(desc, TD_B_AMASK)[idx_m] = am;
                desc_ptr<gfloat*>(desc, TD_B_DIV0)[idx_m]  = d0;
                desc_ptr<gfloat*>(desc, TD_B_DIVP)[idx_m]  = dp;
                int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
                const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
                s_lo[m] = rp[roff];
                s_hi[m] = rp[roff + 1];
                s_ti[m]     = ti;
                s_amask[m]  = am;
                s_div0[m]   = d0;
                s_divp[m]   = dp;
                s_inv_d0[m] = 1.0f / d0;
                s_inv_dp[m] = 1.0f / dp;
            } else {
                s_amask[m] = 0.0f;
                s_ti[m] = 0;
            }
        }
    }
    load_radial_weights_lds_ge192(flat_p, cfg, u.k02.freq, u.k02.w1p, u.k02.w1, tid);
    {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k02.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        float va1 = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        float va2 = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
        #pragma unroll
        for (int m = 0; m < M; ++m) { ro_p[m].a1[r][c] = va1; ro_p[m].a2[r][c] = va2; }
    }
    if (tid < 8) {
        float vwp = flat_p[cfg->off_wp2 + tid];
        #pragma unroll
        for (int m = 0; m < M; ++m) ro_p[m].wp[tid >> 1][tid & 1] = vwp;
    }
    __syncthreads();

    bool any_active = false;
    #pragma unroll
    for (int m = 0; m < M; ++m) any_active = any_active || (s_skip_atom[m] == 0);
    if (!any_active) return;

    /* Phase 1 (K02): M independent atom edge loops running simultaneously (WARPS_PER_ATOM warps/atom) */
    {
        const int m_atom = warp_id / WARPS_PER_ATOM;
        const int lw     = warp_id - m_atom * WARPS_PER_ATOM;
        const int e_slot = (lw << 2) | (lane >> 3);
        const int ch     = lane & 7;
        if (!s_skip_atom[m_atom]) {
            const int lo = s_lo[m_atom], hi = s_hi[m_atom];
            const int64_t e_base   = static_cast<int64_t>(s_fid[m_atom]) * emax;
            const int64_t jet_base = static_cast<int64_t>(s_b[m_atom]) * emax;
            float acc_s0 = 0.0f;
            float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;

            for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
                if (p_base + (lw << 2) >= hi) break;
                int p = p_base + e_slot;
                bool in_rng = (p < hi);
                int64_t ep = e_base + p;
                float env = in_rng ? desc_ptr<const gfloat*>(desc, TD_ENV)[ep] : 0.0f;
                bool valid = in_rng && (env > 0.0f);

                float rad, drad_dr;
                {
                    float r = valid ? desc_ptr<const gfloat*>(desc, TD_R)[ep] : 1.0f;
                    float r0, dr0, cz0, sz0, r1, dr1, cz1, sz1;
                    bessel_eval<true>(r, u.k02.freq[ch],     valid, r0, dr0, cz0, sz0);
                    bessel_eval<true>(r, u.k02.freq[ch + 8], valid, r1, dr1, cz1, sz1);
                    if (valid && save_planes) {
                        gvec2* sc_out = reinterpret_cast<gvec2*>(desc_ptr<gfloat*>(desc, TD_V5_SC_CACHE));
                        int64_t jslot = jet_base + p;
                        fvec2 sc0 = { sz0, cz0 };
                        fvec2 sc1 = { sz1, cz1 };
                        sc_out[jslot * 16 + ch]     = sc0;
                        sc_out[jslot * 16 + 8 + ch] = sc1;
                    }
                    rad_mlp_fwd_jvp_dual_8(r0, r1, dr0, dr1, ch, u.k02.w1p, u.k02.w1, rad, drad_dr);
                }
                if (valid) {
                    gvec2* edge_jet_v2 = reinterpret_cast<gvec2*>(desc_ptr<gfloat*>(desc, TD_EDGE_JET));
                    fvec2 jv = { rad, drad_dr };
                    edge_jet_v2[(jet_base + p) * 8 + ch] = jv;
                }

                int pid  = valid ? desc_ptr<const gint32*>(desc, TD_PID)[ep] : 0;
                fvec4 ui = valid ? reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR))[ep] : zero_v4();
                float gam = valid ? u.k02.pf_gb[pid][ch]     : 0.0f;
                float bet = valid ? u.k02.pf_gb[pid][8 + ch] : 0.0f;
                float phi = valid ? (fmaf(rad, gam, bet) * env) : 0.0f;

                acc_s0 += phi;
                float h_l = valid ? (harmonic_lane(ch, ui.x, ui.y, ui.z) * env) : 0.0f;
                acc_a0 = fmaf(h_l, shfl_8(phi, 0), acc_a0);
                acc_a1 = fmaf(h_l, shfl_8(phi, 1), acc_a1);
                acc_a2 = fmaf(h_l, shfl_8(phi, 2), acc_a2);
                acc_a3 = fmaf(h_l, shfl_8(phi, 3), acc_a3);
            }

            acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
            acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
            acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
            acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
            acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
            if (lane < 8) {
                s_out[m_atom][lw][lane] = acc_s0;
                s_out[m_atom][lw][8 + lane * 4 + 0] = acc_a0;
                s_out[m_atom][lw][8 + lane * 4 + 1] = acc_a1;
                s_out[m_atom][lw][8 + lane * 4 + 2] = acc_a2;
                s_out[m_atom][lw][8 + lane * 4 + 3] = acc_a3;
            }
        }
        __syncthreads();
    }

    /* Phase 2 (M Parallel Readout Warps): Warps 0..M-1 run Fold + K03_w32 simultaneously! */
    if (warp_id < M) {
        const int m = warp_id;
        const int idx_m = base_idx + m;
        if (s_skip_atom[m]) {
            s_desc[m][lane] = 0.0f;
            s_desc[m][lane + 32] = 0.0f;
            if (lane < 8) s_desc[m][lane + 64] = 0.0f;
        } else {
            auto fold_w = [&](int c) -> float {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS_PER_ATOM; ++w) sum += s_out[m][w][c];
                return sum;
            };
            float id0 = s_inv_d0[m], idp = s_inv_dp[m];
            s_m[m][lane] = fold_w(lane) * ((lane < 8) ? id0 : idp);
            if (lane < 8) s_m[m][32 + lane] = fold_w(32 + lane) * idp;
            __syncwarp(0xffffffffu);
            if (save_planes && lane < 10) {
                gvec4* dst_m = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_M_BUF) + static_cast<int64_t>(idx_m) * 40);
                int o = lane * 4;
                fvec4 mv = { s_m[m][o + 0], s_m[m][o + 1], s_m[m][o + 2], s_m[m][o + 3] };
                dst_m[lane] = mv;
            }
            readout_fwd_w32(
                s_m[m],
                desc_ptr<const gfloat*>(desc, TD_MEAN),
                desc_ptr<const gfloat*>(desc, TD_INV_STD),
                pb_t_act_emb(desc, eff_bank),
                s_div0[m], s_divp[m], s_ti[m],
                ro_p[m], s_desc[m], lane
            );
            __syncwarp(0xffffffffu);
            if (save_planes && lane < 18) {
                gvec4* dst_d = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DESC) + static_cast<int64_t>(idx_m) * 72);
                int o = lane * 4;
                fvec4 dv = { s_desc[m][o + 0], s_desc[m][o + 1], s_desc[m][o + 2], s_desc[m][o + 3] };
                dst_d[lane] = dv;
            }
        }
    }
    __syncthreads();

    /* Phase 3 (K04 Batched M-Atom FittingNet): loads each FIT_WT fvec4 ONCE for M atoms! */
    {
        const gfloat* fit_wt   = pb_fit_wt(desc, eff_bank);
        const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
        const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
        const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
        const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
        const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        gvec2* sc0_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC0 * stride_n) : nullptr;
        gvec2* sc1_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC1 * stride_n) : nullptr;
        gvec2* sc2_v2          = save_planes ? reinterpret_cast<gvec2*>(planes + FP_SC2 * stride_n) : nullptr;
        const int c_in_warp    = lane & 7;
        const int k_slice      = lane >> 3;
        const int col          = warp_id * 8 + c_in_warp;

        auto flush_p = [&](int fp_idx, int bi) {
            if (save_planes && tid < M * 24) {
                int m = tid / 24;
                int q = tid - m * 24;
                if (!s_skip_atom[m]) {
                    int idx_m = base_idx + m;
                    int o = q * 4;
                    fvec4 v = { u.k04.buf[bi][m][o], u.k04.buf[bi][m][o + 1], u.k04.buf[bi][m][o + 2], u.k04.buf[bi][m][o + 3] };
                    reinterpret_cast<gvec4*>(planes + fp_idx * stride_n + static_cast<int64_t>(idx_m) * 96)[q] = v;
                }
            }
        };

        /* Layer 0 Forward */
        float z0[M];
        {
            float b0_v = (k_slice == 0) ? flat_p[cfg->off_fit_b0 + col] : 0.0f;
            #pragma unroll
            for (int m = 0; m < M; ++m) z0[m] = b0_v;
        }
        fit_iw_pk4_bm<18, 96, 72, M>(s_desc, w0_k4, k_slice, col, z0);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float h0, s01, s02;
                silu_d012(z0[m], h0, s01, s02);
                h0 *= s_amask[m];
                u.k04.buf[0][m][col] = h0;
                u.k04.s01[m][col] = s01;
                u.k04.s02[m][col] = s02;
            }
        }
        __syncthreads();
        flush_p(FP_H0, 0);

        /* Layer 1 Forward */
        float z1[M];
        {
            float b1_v = (k_slice == 0) ? flat_p[cfg->off_fit_b1 + col] : 0.0f;
            #pragma unroll
            for (int m = 0; m < M; ++m) z1[m] = b1_v;
        }
        fit_iw_pk4_bm<24, 96, 96, M>(u.k04.buf[0], w1_k4, k_slice, col, z1);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float t1, s11, s12;
                silu_d012(z1[m], t1, s11, s12);
                u.k04.buf[1][m][col] = fmaf(t1, s_amask[m], u.k04.buf[0][m][col]);
                u.k04.s11[m][col] = s11;
                u.k04.s12[m][col] = s12;
            }
        }
        __syncthreads();
        flush_p(FP_H1, 1);

        /* Layer 2 Forward + Head + Layer 2 Bwd1 */
        float z2[M];
        {
            float b2_v = (k_slice == 0) ? flat_p[cfg->off_fit_b2 + col] : 0.0f;
            #pragma unroll
            for (int m = 0; m < M; ++m) z2[m] = b2_v;
        }
        fit_iw_pk4_bm<24, 96, 96, M>(u.k04.buf[1], w2_k4, k_slice, col, z2);
        float gh2[M], ew[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) { gh2[m] = 0.0f; ew[m] = 0.0f; }
        if (k_slice == 0) {
            float w3v = flat_p[cfg->off_fit_w3 + col];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float t2, s21, s22;
                silu_d012(z2[m], t2, s21, s22);
                float am = s_amask[m];
                float h2 = fmaf(t2, am, u.k04.buf[1][m][col]);
                ew[m] = h2 * w3v;
                gh2[m] = w3v * am;
                u.k04.buf[0][m][col] = gh2[m] * s21;
                if (save_planes && !s_skip_atom[m]) {
                    int64_t aoff = static_cast<int64_t>(base_idx + m) * 96;
                    planes[FP_H2 * stride_n + aoff + col] = h2;
                    fvec2 v = { s21, gh2[m] * s22 };
                    sc2_v2[aoff + col] = v;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            ew[m] += __shfl_xor_sync(0xffffffffu, ew[m], 1);
            ew[m] += __shfl_xor_sync(0xffffffffu, ew[m], 2);
            ew[m] += __shfl_xor_sync(0xffffffffu, ew[m], 4);
            if (lane == 0) u.k04.head[m][warp_id] = ew[m];
        }
        __syncthreads();
        flush_p(FP_GZ2, 0);

        if (tid < M && !s_skip_atom[tid]) {
            const int m = tid;
            float y_sum = flat_p[cfg->off_fit_b3];
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) y_sum += u.k04.head[m][w];
            const gdouble* out_bias = desc_ptr<const gdouble*>(desc, TD_OUT_BIAS);
            float am = s_amask[m];
            double ob = (am > 0.0f) ? out_bias[s_ti[m]] : 0.0;
            desc_ptr<gdouble*>(desc, TD_ATOM_E)[base_idx + m] = (static_cast<double>(y_sum) + ob) * static_cast<double>(am);
        }

        /* Layer 1 Bwd1 */
        float gh1[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) gh1[m] = (k_slice == 0) ? gh2[m] : 0.0f;
        fit_iw_pk4_bm<24, 96, 96, M>(u.k04.buf[0], w2t_k4, k_slice, col, gh1);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float s11 = u.k04.s11[m][col];
                u.k04.buf[1][m][col] = gh1[m] * s11;
                if (save_planes && !s_skip_atom[m]) {
                    fvec2 v = { s11, gh1[m] * u.k04.s12[m][col] };
                    sc1_v2[static_cast<int64_t>(base_idx + m) * 96 + col] = v;
                }
            }
        }
        __syncthreads();
        flush_p(FP_GZ1, 1);

        /* Layer 0 Bwd1 */
        float gh0[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) gh0[m] = (k_slice == 0) ? gh1[m] : 0.0f;
        fit_iw_pk4_bm<24, 96, 96, M>(u.k04.buf[1], w1t_k4, k_slice, col, gh0);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float s01 = u.k04.s01[m][col];
                u.k04.buf[0][m][col] = gh0[m] * s01;
                if (save_planes && !s_skip_atom[m]) {
                    fvec2 v = { s01, gh0[m] * u.k04.s02[m][col] };
                    sc0_v2[static_cast<int64_t>(base_idx + m) * 96 + col] = v;
                }
            }
        }
        __syncthreads();
        flush_p(FP_GZ0, 0);

        /* Input Bwd1 (9 warps cover 72 cols) */
        if (warp_id < 9) {
            float gdv[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) gdv[m] = 0.0f;
            fit_iw_pk4_bm<24, 72, 96, M>(u.k04.buf[0], w0t_k4, k_slice, col, gdv);
            if (k_slice == 0 && col < 72) {
                #pragma unroll
                for (int m = 0; m < M; ++m) s_gdesc[m][col] = (col < 70) ? gdv[m] : 0.0f;
            }
        }
        __syncthreads();
    }

    /* Phase 4 (M Parallel K05_w32 Warps): Warps 0..M-1 run K05 simultaneously, 0 CTA barriers! */
    if (warp_id >= M) return;
    const int m = warp_id;
    if (s_skip_atom[m]) return;
    const int idx_m = base_idx + m;

    if (save_planes && lane < 18) {
        gvec4* dst_gd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx_m) * 72);
        int o = lane * 4;
        fvec4 gv = { s_gdesc[m][o + 0], s_gdesc[m][o + 1], s_gdesc[m][o + 2], s_gdesc[m][o + 3] };
        dst_gd[lane] = gv;
    }
    readout_bwd1_w32(
        s_m[m], s_gdesc[m],
        desc_ptr<const gfloat*>(desc, TD_INV_STD),
        s_amask[m], s_inv_d0[m], s_inv_dp[m],
        ro_p[m], u.ro_w[m], lane
    );
    if (lane < 12) {
        gvec4* dst_gr = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_G_RED) + static_cast<int64_t>(idx_m) * 48);
        int o = lane * 4;
        fvec4 v = { u.ro_w[m].gred[o + 0], u.ro_w[m].gred[o + 1], u.ro_w[m].gred[o + 2], u.ro_w[m].gred[o + 3] };
        dst_gr[lane] = v;
    }
}

/* Compact low-reg F2 edge-force loop (shared by F2_edge_1a & F123a_small; <=118 treg -> occ=8!) */
template <bool COHERENT_GRED>
__device__ __forceinline__ void v5_f2_edge_atom_body(
    const uint64_t* __restrict__ desc,
    int idx, int a, int b, int atom_base, int nat, int emax, int B, int T, int mode,
    int fid, int lo, int hi, int ti, float amask, float gi_d0, float gi_dp, bool is_single_atom,
    const float s_gi_ang[8][4], const float s_gi_s0[8], const float s_pf_gb[16][17],
    double s_f_w[3][4], int tid
) {
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;

    double vx = 0.0, vy = 0.0, vz = 0.0;
    if (!is_single_atom) {
        if (tid < 128) {
            const int ti_T = ti * T;
            const int64_t e_base   = static_cast<int64_t>(fid) * emax;
            const int64_t jet_base = static_cast<int64_t>(b) * emax;
            const float sqrt3      = 1.7320508075688772f;
            const float half_s3    = 0.8660254037844386f;

            double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
            for (int p = lo + tid; p < hi; p += 128) {
                int64_t ep = e_base + p;
                float env = desc_ptr<const gfloat*>(desc, TD_ENV)[ep];
                if (!(env > 0.0f)) continue;
                int j_local = desc_ptr<const gint32*>(desc, TD_SRC)[ep];
                if (j_local == a) continue;  /* exact periodic self-image force exclusion */

                int pid_ij = desc_ptr<const gint32*>(desc, TD_PID)[ep];
                int tj     = pid_ij - ti_T;
                int pid_ji = tj * T + ti;
                int j      = atom_base + j_local;
                const gvec4* jet_v4 = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET)) + (jet_base + p) * 4;

                fvec4 ui = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR))[ep];
                float ux = ui.x, uy = ui.y, uz = ui.z, inv_r = ui.w;

                float raw1_0, raw1_1, raw1_2, raw1_3;
                float raw2_0, raw2_1, raw2_2, raw2_3;
                {
                    fvec4 j01 = jet_v4[0];
                    fvec4 j23 = jet_v4[1];
                    raw1_0 = fmaf(j01.x, s_pf_gb[pid_ij][0], s_pf_gb[pid_ij][8]);
                    raw2_0 = fmaf(j01.x, s_pf_gb[pid_ji][0], s_pf_gb[pid_ji][8]);
                    raw1_1 = fmaf(j01.z, s_pf_gb[pid_ij][1], s_pf_gb[pid_ij][9]);
                    raw2_1 = fmaf(j01.z, s_pf_gb[pid_ji][1], s_pf_gb[pid_ji][9]);
                    raw1_2 = fmaf(j23.x, s_pf_gb[pid_ij][2], s_pf_gb[pid_ij][10]);
                    raw2_2 = fmaf(j23.x, s_pf_gb[pid_ji][2], s_pf_gb[pid_ji][10]);
                    raw1_3 = fmaf(j23.z, s_pf_gb[pid_ij][3], s_pf_gb[pid_ij][11]);
                    raw2_3 = fmaf(j23.z, s_pf_gb[pid_ji][3], s_pf_gb[pid_ji][11]);
                }

                float env2 = env * env;
                float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
                float h2_0 = 0.0f, h2_1 = 0.0f, h2_2 = 0.0f, h2_3 = 0.0f;
                float gux = 0.0f, guy = 0.0f, guz = 0.0f;

                auto load_gj = [&](int l_idx) -> fvec4 {
                    if constexpr (COHERENT_GRED) {
                        const volatile float* vp = reinterpret_cast<const volatile float*>(
                            desc_ptr<const float*>(desc, TD_G_RED) + static_cast<int64_t>(j) * 48 + l_idx * 4
                        );
                        fvec4 v = { vp[0], vp[1], vp[2], vp[3] };
                        return v;
                    } else {
                        const gvec4* gj_v4 = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_G_RED) + static_cast<int64_t>(j) * 48);
                        return gj_v4[l_idx];
                    }
                };

                /* Compact non-unrolled l=0..7 loop slashes peak register pressure (~171 -> <=116 treg!) */
                #pragma unroll 1
                for (int l = 0; l < 8; ++l) {
                    float bl = 0.0f;
                    float sgn_l = (l < 3) ? -1.0f : 1.0f;
                    if      (l == 0) bl = ux;
                    else if (l == 1) bl = uy;
                    else if (l == 2) bl = uz;
                    else if (l == 3) bl = sqrt3 * ux * uy;
                    else if (l == 4) bl = sqrt3 * uy * uz;
                    else if (l == 5) bl = 0.5f * (3.0f * uz * uz - (ux * ux + uy * uy + uz * uz));
                    else if (l == 6) bl = sqrt3 * ux * uz;
                    else             bl = half_s3 * (ux * ux - uy * uy);

                    float bn = sgn_l * bl;
                    float g0 = s_gi_ang[l][0], g1 = s_gi_ang[l][1], g2 = s_gi_ang[l][2], g3 = s_gi_ang[l][3];
                    fvec4 gj = load_gj(l);
                    h1_0 = fmaf(bl, g0, h1_0);   h1_1 = fmaf(bl, g1, h1_1);
                    h1_2 = fmaf(bl, g2, h1_2);   h1_3 = fmaf(bl, g3, h1_3);
                    h2_0 = fmaf(bn, gj.x, h2_0); h2_1 = fmaf(bn, gj.y, h2_1);
                    h2_2 = fmaf(bn, gj.z, h2_2); h2_3 = fmaf(bn, gj.w, h2_3);
                    float gb1 = env2 * (raw1_0 * g0 + raw1_1 * g1 + raw1_2 * g2 + raw1_3 * g3);
                    float gb2 = env2 * (raw2_0 * gj.x + raw2_1 * gj.y + raw2_2 * gj.z + raw2_3 * gj.w);
                    float cb  = gb1 + sgn_l * gb2;
                    if      (l == 0) { gux += cb; }
                    else if (l == 1) { guy += cb; }
                    else if (l == 2) { guz += cb; }
                    else if (l == 3) { gux = fmaf(sqrt3 * uy, cb, gux); guy = fmaf(sqrt3 * ux, cb, guy); }
                    else if (l == 4) { guy = fmaf(sqrt3 * uz, cb, guy); guz = fmaf(sqrt3 * uy, cb, guz); }
                    else if (l == 5) { gux = fmaf(-ux, cb, gux); guy = fmaf(-uy, cb, guy); guz = fmaf(2.0f * uz, cb, guz); }
                    else if (l == 6) { gux = fmaf(sqrt3 * uz, cb, gux); guz = fmaf(sqrt3 * ux, cb, guz); }
                    else             { gux = fmaf(sqrt3 * ux, cb, gux); guy = fmaf(-sqrt3 * uy, cb, guy); }
                }

                float g_env_sum = 0.0f;
                float g_r_rad   = 0.0f;
                {
                    fvec4 gj_s0_lo = load_gj(8);
                    fvec4 j01 = jet_v4[0];
                    fvec4 j23 = jet_v4[1];
                    #define V5_F2E_ANG(C, R1, R2, DR, H1, H2, GJS0) do { \
                        float gm1_ = s_pf_gb[pid_ij][(C)], gm2_ = s_pf_gb[pid_ji][(C)]; \
                        float ga1_ = s_gi_s0[(C)] + env * (H1); \
                        float ga2_ = (GJS0) + env * (H2); \
                        g_env_sum = fmaf(ga1_, (R1), fmaf((R1) * env, (H1), g_env_sum)); \
                        g_env_sum = fmaf(ga2_, (R2), fmaf((R2) * env, (H2), g_env_sum)); \
                        g_r_rad   = fmaf((ga1_ * gm1_ + ga2_ * gm2_) * env, (DR), g_r_rad); \
                    } while (0)
                    V5_F2E_ANG(0, raw1_0, raw2_0, j01.y, h1_0, h2_0, gj_s0_lo.x);
                    V5_F2E_ANG(1, raw1_1, raw2_1, j01.w, h1_1, h2_1, gj_s0_lo.y);
                    V5_F2E_ANG(2, raw1_2, raw2_2, j23.y, h1_2, h2_2, gj_s0_lo.z);
                    V5_F2E_ANG(3, raw1_3, raw2_3, j23.w, h1_3, h2_3, gj_s0_lo.w);
                    #undef V5_F2E_ANG
                }
                {
                    fvec4 gj_s0_hi = load_gj(9);
                    fvec4 j45 = jet_v4[2];
                    fvec4 j67 = jet_v4[3];
                    const float s_rv[4]  = { j45.x, j45.z, j67.x, j67.z };
                    const float s_drv[4] = { j45.y, j45.w, j67.y, j67.w };
                    const float s_gj[4]  = { gj_s0_hi.x, gj_s0_hi.y, gj_s0_hi.z, gj_s0_hi.w };
                    #pragma unroll 1
                    for (int k = 0; k < 4; ++k) {
                        int c = 4 + k;
                        float gm1 = s_pf_gb[pid_ij][c], gm2 = s_pf_gb[pid_ji][c];
                        float r1  = fmaf(s_rv[k], gm1, s_pf_gb[pid_ij][8 + c]);
                        float r2  = fmaf(s_rv[k], gm2, s_pf_gb[pid_ji][8 + c]);
                        float ga1 = s_gi_s0[c], ga2 = s_gj[k];
                        g_env_sum = fmaf(ga2, r2, fmaf(ga1, r1, g_env_sum));
                        g_r_rad   = fmaf((ga1 * gm1 + ga2 * gm2) * env, s_drv[k], g_r_rad);
                    }
                }

                fvec4 gj_div = load_gj(10);
                float denv   = desc_ptr<const gfloat*>(desc, TD_DENV)[ep];
                float g_env_tot = 2.0f * env * (gi_d0 + gj_div.x)
                                + 4.0f * env * env * env * (gi_dp + gj_div.y)
                                + g_env_sum;
                float g_r_comb = g_env_tot * denv + g_r_rad;
                float gdu = gux * ux + guy * uy + guz * uz;
                fx_acc += static_cast<double>(g_r_comb * ux + (gux - gdu * ux) * inv_r);
                fy_acc += static_cast<double>(g_r_comb * uy + (guy - gdu * uy) * inv_r);
                fz_acc += static_cast<double>(g_r_comb * uz + (guz - gdu * uz) * inv_r);
            }

            vx = sum_32_f64(fx_acc);
            vy = sum_32_f64(fy_acc);
            vz = sum_32_f64(fz_acc);
            if (lane == 0) {
                s_f_w[0][warp_id] = vx; s_f_w[1][warp_id] = vy; s_f_w[2][warp_id] = vz;
            }
        }
        const int deg = hi - lo;
        if (deg > 32) {
            __syncthreads();
            if (tid == 0) {
                if (deg <= 64) {
                    vx = s_f_w[0][0] + s_f_w[0][1];
                    vy = s_f_w[1][0] + s_f_w[1][1];
                    vz = s_f_w[2][0] + s_f_w[2][1];
                } else {
                    vx = (s_f_w[0][0] + s_f_w[0][1]) + (s_f_w[0][2] + s_f_w[0][3]);
                    vy = (s_f_w[1][0] + s_f_w[1][1]) + (s_f_w[1][2] + s_f_w[1][3]);
                    vz = (s_f_w[2][0] + s_f_w[2][1]) + (s_f_w[2][2] + s_f_w[2][3]);
                }
            }
        }
    }
    if (tid != 0) return;

    float fp0 = static_cast<float>(vx) * amask;
    float fp1 = static_cast<float>(vy) * amask;
    float fp2 = static_cast<float>(vz) * amask;
    if (mode & TR_MODE_SAVE_FPRED) {
        fvec4 fp4 = { fp0, fp1, fp2, 0.0f };
        reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_F_PRED))[idx] = fp4;
    }
    if ((mode & TR_MODE_EVAL_ONLY) == 0) {
        double pf;
        if constexpr (COHERENT_GRED) {
            pf = static_cast<double>(
                reinterpret_cast<const volatile TrainStepSnapshot*>(desc_ptr<const TrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT))->pref_f
            );
        } else {
            pf = static_cast<double>(desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT)->pref_f);
        }
        double nat_f = is_merged
            ? static_cast<double>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid])
            : static_cast<double>(nat);
        double f_coef = (nat_f > 0.0)
            ? ((2.0 * pf) / (3.0 * static_cast<double>(B) * nat_f))
            : static_cast<double>(0.0f / 0.0f);
        const gdouble* flbl = desc_ptr<const gdouble*>(desc, TD_FORCE_LBL)
                            + (static_cast<int64_t>(fid) * nat + a) * 3;
        double dam = static_cast<double>(amask);
        fvec4 gf4 = {
            static_cast<float>(f_coef * (vx * dam - flbl[0]) * dam),
            static_cast<float>(f_coef * (vy * dam - flbl[1]) * dam),
            static_cast<float>(f_coef * (vz * dam - flbl[2]) * dam),
            0.0f
        };
        reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_GF))[idx] = gf4;
    }
}

/* Track 1 V5-F3a-Edge Pipe Core (Kernels #16, #17, #18): 768T / 384T / 192T
 *   - Warp-0 readout_jvp_w32 + readout_bwd2_w32 (-8 CTA barriers: 17 -> 9!)
 *   - 2-way ILP unrolled K4 FittingNet */
template <int BLK_T, bool COHERENT_GF>
__device__ __forceinline__ void f3a_v5_edge_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)B;
    constexpr int WARPS          = BLK_T / 32;
    constexpr int EDGES_PER_ITER = BLK_T / 8;
    constexpr int COLS_PER_WARP  = 96 / WARPS;
    constexpr int WARPS_72       = (72 + COLS_PER_WARP - 1) / COLS_PER_WARP;

    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;
    const int ch      = tid & 7;
    const int b       = idx / nat;
    const int a       = idx - b * nat;
    const int atom_base = b * nat;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;

    __shared__ float s_m[40];
    __shared__ float s_dm[40];
    __shared__ float s_dd[2];
    __shared__ float s_dot_desc[72];
    __shared__ float s_tg_desc[72];
    __shared__ float s_tg_red[40];
    __shared__ float s_out[WARPS][42];
    __shared__ RoF3Persist ro_p;
    __shared__ int   s_fid, s_lo, s_hi, s_skip_atom, s_is_single_atom;
    __shared__ float s_amask, s_inv_d0, s_inv_dp, s_gfi_x, s_gfi_y, s_gfi_z, s_gE_i;

    __shared__ union {
        struct {
            float pf_gb[16][17];
        } k07;
        struct {
            float buf[2][96];
        } k09;
        RoF3Work ro_w;
    } u;

    const int eff_bank      = v5_active_bank_from_snap(desc, mode);
    const gfloat* flat_p    = pb_flat_p(desc, eff_bank);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* pf_c      = pb_pf_cache(desc, eff_bank);

    auto load_gf = [&](int a_idx) -> fvec4 {
        if constexpr (COHERENT_GF) {
            const volatile float* vp = reinterpret_cast<const volatile float*>(
                desc_ptr<const float*>(desc, TD_GF) + static_cast<int64_t>(a_idx) * 4
            );
            fvec4 v = { vp[0], vp[1], vp[2], vp[3] };
            return v;
        } else {
            return reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF))[a_idx];
        }
    };

    if (tid == 0) {
        int fid = COHERENT_GF
            ? reinterpret_cast<const volatile int32_t*>(desc_ptr<const int32_t*>(desc, TD_BATCH_FIDS))[b]
            : desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        s_fid = fid;
        int nt = is_merged ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f) : nat;
        int skip_a = (is_merged && a >= nt) ? 1 : 0;
        s_skip_atom = skip_a;
        s_is_single_atom = (nt == 1) ? 1 : 0;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            float am = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx];
            s_amask  = am;
            s_inv_d0 = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIV0)[idx];
            s_inv_dp = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIVP)[idx];
            fvec4 gfi = load_gf(idx);
            s_gfi_x = gfi.x; s_gfi_y = gfi.y; s_gfi_z = gfi.z;
            float ge_b = COHERENT_GF
                ? reinterpret_cast<const volatile float*>(desc_ptr<const float*>(desc, TD_GE))[b]
                : desc_ptr<const gfloat*>(desc, TD_GE)[b];
            s_gE_i = ge_b * am;
        }
    }
    if (tid < 40) {
        s_m[tid] = desc_ptr<const gfloat*>(desc, TD_M_BUF)[static_cast<int64_t>(idx) * 40 + tid];
    }
    {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k07.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        ro_p.a1[r][c] = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        ro_p.a2[r][c] = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
    }
    if (tid < 8) {
        ro_p.wp[tid >> 1][tid & 1] = flat_p[cfg->off_wp2 + tid];
    }
    __syncthreads();
    if (s_skip_atom) {
        if (tid < 12) {
            reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx) * 48)[tid] = zero_v4();
        }
        return;
    }

    if (!s_is_single_atom) {
        const int lo = s_lo, hi = s_hi;
        const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
        const int64_t jet_base = static_cast<int64_t>(b) * emax;
        const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
        const gfloat* denv_p   = desc_ptr<const gfloat*>(desc, TD_DENV);
        const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
        const gint32* src_p    = desc_ptr<const gint32*>(desc, TD_SRC);
        const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
        const gvec2*  ejet_v2  = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET));

        float acc_s0 = 0.0f;
        float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;
        float acc_d0 = 0.0f, acc_dp = 0.0f;
        for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
            if (p_base + (warp_id << 2) >= hi) break;
            int p = p_base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? env_p[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);
            float denv = valid ? denv_p[ep] : 0.0f;
            fvec4 ui   = valid ? uinv_v4[ep] : zero_v4();
            float ux = ui.x, uy = ui.y, uz = ui.z;
            float inv_r = valid ? ui.w : 1.0f;
            int j_local = valid ? src_p[ep] : 0;
            int pid     = valid ? pid_p[ep] : 0;

            fvec4 gfj   = valid ? load_gf(atom_base + j_local) : zero_v4();
            float drx   = valid ? (s_gfi_x - gfj.x) : 0.0f;
            float dry   = valid ? (s_gfi_y - gfj.y) : 0.0f;
            float drz   = valid ? (s_gfi_z - gfj.z) : 0.0f;
            float dot_r = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
            float dux   = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
            float duy   = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
            float duz   = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;
            float dot_env = denv * dot_r;

            fvec2 jet     = valid ? ejet_v2[(jet_base + p) * 8 + ch] : zero_v2();
            float rad     = jet.x;
            float dot_rad = jet.y * dot_r;
            float gam     = valid ? u.k07.pf_gb[pid][ch] : 0.0f;
            float bet     = valid ? u.k07.pf_gb[pid][8 + ch] : 0.0f;
            float raw     = fmaf(rad, gam, bet);
            float phi     = valid ? (raw * env) : 0.0f;
            float dot_phi = valid ? fmaf(env * gam, dot_rad, dot_env * raw) : 0.0f;

            acc_s0 += dot_phi;
            float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
            float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
            float w1_c = fmaf(dot_env, phi, env * dot_phi);
            float w2_c = env * phi;
            acc_a0 = fmaf(B_l, shfl_8(w1_c, 0), fmaf(dB_l, shfl_8(w2_c, 0), acc_a0));
            acc_a1 = fmaf(B_l, shfl_8(w1_c, 1), fmaf(dB_l, shfl_8(w2_c, 1), acc_a1));
            acc_a2 = fmaf(B_l, shfl_8(w1_c, 2), fmaf(dB_l, shfl_8(w2_c, 2), acc_a2));
            acc_a3 = fmaf(B_l, shfl_8(w1_c, 3), fmaf(dB_l, shfl_8(w2_c, 3), acc_a3));
            if (ch == 0 && valid) {
                float e_de = env * dot_env;
                acc_d0 += 2.0f * e_de;
                acc_dp += 4.0f * (env * env) * e_de;
            }
        }
        acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
        acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
        acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
        acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
        acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
        acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 8); acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 16);
        acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 8); acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 16);
        if (lane < 8) {
            s_out[warp_id][lane] = acc_s0;
            s_out[warp_id][8 + lane * 4 + 0] = acc_a0;
            s_out[warp_id][8 + lane * 4 + 1] = acc_a1;
            s_out[warp_id][8 + lane * 4 + 2] = acc_a2;
            s_out[warp_id][8 + lane * 4 + 3] = acc_a3;
            if (lane == 0) { s_out[warp_id][40] = acc_d0; s_out[warp_id][41] = acc_dp; }
        }
        __syncthreads();
    }

    /* Phase 2 (Warp-0 Fold + K08_w32): balanced-tree fold + non-zero-warp sc0/1/2 + tgh2 prefetch! */
    gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
    const int64_t stride_n = static_cast<int64_t>(N) * 96;
    const int64_t atom_off = static_cast<int64_t>(idx) * 96;
    const gvec2* sc0_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC0 * stride_n);
    const gvec2* sc1_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC1 * stride_n);
    const gvec2* sc2_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC2 * stride_n);
    const int c_in_warp    = lane & (COLS_PER_WARP - 1);
    const int k_slice      = (BLK_T == 768) ? (lane >> 2) : ((BLK_T == 384) ? (lane >> 3) : (lane >> 4));
    const int col          = warp_id * COLS_PER_WARP + c_in_warp;
    fvec2 sc0 = zero_v2(), sc1 = zero_v2(), sc2 = zero_v2();
    float tgh2 = 0.0f;

    if (warp_id == 0) {
        if (s_is_single_atom) {
            s_dm[lane] = 0.0f;
            if (lane < 8) s_dm[32 + lane] = 0.0f;
            if (lane < 2) s_dd[lane] = 0.0f;
        } else {
            auto fold_w = [&](int c) -> float {
                if constexpr (WARPS == 12) {
                    float s0 = (s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]);
                    float s1 = (s_out[4][c] + s_out[5][c]) + (s_out[6][c] + s_out[7][c]);
                    float s2 = (s_out[8][c] + s_out[9][c]) + (s_out[10][c] + s_out[11][c]);
                    return (s0 + s1) + s2;
                } else if constexpr (WARPS == 6) {
                    return ((s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]))
                         + (s_out[4][c] + s_out[5][c]);
                } else {
                    float s0 = ((s_out[0][c]  + s_out[1][c])  + (s_out[2][c]  + s_out[3][c]))
                             + ((s_out[4][c]  + s_out[5][c])  + (s_out[6][c]  + s_out[7][c]));
                    float s1 = ((s_out[8][c]  + s_out[9][c])  + (s_out[10][c] + s_out[11][c]))
                             + ((s_out[12][c] + s_out[13][c]) + (s_out[14][c] + s_out[15][c]));
                    float s2 = ((s_out[16][c] + s_out[17][c]) + (s_out[18][c] + s_out[19][c]))
                             + ((s_out[20][c] + s_out[21][c]) + (s_out[22][c] + s_out[23][c]));
                    return (s0 + s1) + s2;
                }
            };
            float am = s_amask, inv_d0 = s_inv_d0, inv_dp = s_inv_dp;
            if (lane == 0) s_dd[0] = fold_w(40) * (0.5f * inv_d0) * am;
            else if (lane == 1) s_dd[1] = fold_w(41) * (0.5f * inv_dp) * am;
            __syncwarp(0xffffffffu);
            float dd0 = s_dd[0], ddp = s_dd[1];
            float dd = (lane < 8) ? dd0 : ddp;
            float id = (lane < 8) ? inv_d0 : inv_dp;
            s_dm[lane] = (fold_w(lane) - s_m[lane] * dd) * id * am;
            if (lane < 8) {
                int c2 = 32 + lane;
                s_dm[c2] = (fold_w(c2) - s_m[c2] * ddp) * inv_dp * am;
            }
        }
        __syncwarp(0xffffffffu);
        readout_jvp_w32(
            s_m, s_dm, s_dd,
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            ro_p, s_dot_desc, lane
        );
    } else if (k_slice == 0) {
        sc0  = sc0_v2[atom_off + col];
        sc1  = sc1_v2[atom_off + col];
        sc2  = sc2_v2[atom_off + col];
        tgh2 = s_gE_i * flat_p[cfg->off_fit_w3 + col];
    }
    __syncthreads();

    if (tid < 18) {
        gvec4* dst_dd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DOT_DESC) + static_cast<int64_t>(idx) * 72);
        int o = tid * 4;
        fvec4 v = { s_dot_desc[o + 0], s_dot_desc[o + 1], s_dot_desc[o + 2], s_dot_desc[o + 3] };
        dst_dd[tid] = v;
    }

    {
        const gfloat* fit_wt   = pb_fit_wt(desc, eff_bank);
        const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
        const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
        const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
        const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
        const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        const float amask      = s_amask;

        auto flush_p = [&](int fp_idx, int bi) {
            if (tid < 24) {
                int o = tid * 4;
                fvec4 v = { u.k09.buf[bi][o], u.k09.buf[bi][o + 1], u.k09.buf[bi][o + 2], u.k09.buf[bi][o + 3] };
                reinterpret_cast<gvec4*>(planes + fp_idx * stride_n + atom_off)[tid] = v;
            }
        };
        if (warp_id == 0 && k_slice == 0) {
            sc0  = sc0_v2[atom_off + col];
            sc1  = sc1_v2[atom_off + col];
            sc2  = sc2_v2[atom_off + col];
            tgh2 = s_gE_i * flat_p[cfg->off_fit_w3 + col];
        }
        float dz0 = 0.0f, dz1 = 0.0f, dz2 = 0.0f, dh0 = 0.0f, dh1 = 0.0f;

        float z0 = fit_iw_pk4_v5<18, 96, BLK_T>(s_dot_desc, w0_k4, k_slice, col, 0.0f);
        if (k_slice == 0) { dz0 = z0 * amask; dh0 = sc0.x * dz0; u.k09.buf[0][col] = dh0; }
        __syncthreads();
        flush_p(FP_DH0, 0);

        float z1 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k09.buf[0], w1_k4, k_slice, col, 0.0f);
        if (k_slice == 0) { dz1 = z1; dh1 = fmaf(sc1.x, dz1, dh0); u.k09.buf[1][col] = dh1; }
        __syncthreads();
        flush_p(FP_DH1, 1);

        float z2 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k09.buf[1], w2_k4, k_slice, col, 0.0f);
        if (k_slice == 0) {
            dz2 = z2;
            planes[FP_DH2 * stride_n + atom_off + col] = fmaf(sc2.x, dz2, dh1);
            u.k09.buf[0][col] = fmaf(tgh2, sc2.x, sc2.y * dz2);
        }
        __syncthreads();
        flush_p(FP_TGZ2, 0);

        float tgh1 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k09.buf[0], w2t_k4, k_slice, col, (k_slice == 0) ? tgh2 : 0.0f);
        if (k_slice == 0) { u.k09.buf[1][col] = fmaf(tgh1, sc1.x, sc1.y * dz1); }
        __syncthreads();
        flush_p(FP_TGZ1, 1);

        float tgh0 = fit_iw_pk4_v5<24, 96, BLK_T>(u.k09.buf[1], w1t_k4, k_slice, col, (k_slice == 0) ? tgh1 : 0.0f);
        if (k_slice == 0) { u.k09.buf[0][col] = fmaf(tgh0, sc0.x, sc0.y * dz0); }
        __syncthreads();
        flush_p(FP_TGZ0, 0);

        if (warp_id < WARPS_72) {
            float tgd = fit_iw_pk4_v5<24, 72, BLK_T>(u.k09.buf[0], w0t_k4, k_slice, col, 0.0f);
            if (k_slice == 0 && col < 72) s_tg_desc[col] = (col < 70) ? tgd : 0.0f;
        }
        __syncthreads();
    }

    /* Phase 4 (Warp-0 K10_w32): non-zero warps exit immediately; 0 CTA barriers! */
    if (warp_id != 0) return;

    readout_bwd2_w32(
        s_m, s_dm,
        desc_ptr<const gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx) * 72,
        s_tg_desc,
        desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx) * 48,
        s_dd,
        desc_ptr<const gfloat*>(desc, TD_INV_STD),
        s_amask, s_inv_d0, s_inv_dp,
        ro_p, u.ro_w, s_tg_red, lane
    );
    if (lane < 12) {
        gvec4* dst_po = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx) * 48);
        int o = lane * 4;
        fvec4 v = { u.ro_w.po[o + 0], u.ro_w.po[o + 1], u.ro_w.po[o + 2], u.ro_w.po[o + 3] };
        dst_po[lane] = v;
    }
    if (lane < 10) {
        gvec4* dst_tg = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_TG_RED) + static_cast<int64_t>(idx) * 40);
        int o = lane * 4;
        fvec4 v = { s_tg_red[o + 0], s_tg_red[o + 1], s_tg_red[o + 2], s_tg_red[o + 3] };
        dst_tg[lane] = v;
    }
}

/* ===========================================================================
 * Track 1 V5-F3a-W1 Core (Kernel #27 + F123a_small Phase 3): 384T K07 -> 1-Warp Zero-Barrier FIT_W1_PK4
 *   - ONLY 2 TOTAL CTA BARRIERS IN THE ENTIRE KERNEL!
 * =========================================================================== */
template <bool COHERENT_GF>
__device__ __forceinline__ void f3a_v5_w1_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)B;
    constexpr int BLK_T          = DPA4C_V5_F3A_W1_THREADS;
    constexpr int WARPS          = BLK_T / 32;
    constexpr int EDGES_PER_ITER = BLK_T / 8;

    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;
    const int ch      = tid & 7;
    const int b       = idx / nat;
    const int a       = idx - b * nat;
    const int atom_base = b * nat;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;

    __shared__ float s_m[40];
    __shared__ float s_dm[40];
    __shared__ float s_dd[2];
    __shared__ float s_dot_desc[72];
    __shared__ float s_tg_desc[72];
    __shared__ float s_tg_red[40];
    __shared__ float s_out[WARPS][42];
    __shared__ RoF3Persist ro_p;
    __shared__ int   s_fid, s_lo, s_hi, s_skip_atom, s_is_single_atom;
    __shared__ float s_amask, s_inv_d0, s_inv_dp, s_gfi_x, s_gfi_y, s_gfi_z, s_gE_i;

    __shared__ union {
        struct {
            float pf_gb[16][17];
        } k07;
        struct {
            float buf[2][96];
        } k09;
        RoF3Work ro_w;
    } u;

    const int eff_bank      = v5_active_bank_from_snap(desc, mode);
    const gfloat* flat_p    = pb_flat_p(desc, eff_bank);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* pf_c      = pb_pf_cache(desc, eff_bank);

    auto load_gf = [&](int a_idx) -> fvec4 {
        if constexpr (COHERENT_GF) {
            const volatile float* vp = reinterpret_cast<const volatile float*>(
                desc_ptr<const float*>(desc, TD_GF) + static_cast<int64_t>(a_idx) * 4
            );
            fvec4 v = { vp[0], vp[1], vp[2], vp[3] };
            return v;
        } else {
            return reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF))[a_idx];
        }
    };

    if (tid == 0) {
        int fid = COHERENT_GF
            ? reinterpret_cast<const volatile int32_t*>(desc_ptr<const int32_t*>(desc, TD_BATCH_FIDS))[b]
            : desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        s_fid = fid;
        int nt = is_merged ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f) : nat;
        int skip_a = (is_merged && a >= nt) ? 1 : 0;
        s_skip_atom = skip_a;
        s_is_single_atom = (nt == 1) ? 1 : 0;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo = rp[roff];
            s_hi = rp[roff + 1];
            float am = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx];
            s_amask  = am;
            s_inv_d0 = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIV0)[idx];
            s_inv_dp = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIVP)[idx];
            fvec4 gfi = load_gf(idx);
            s_gfi_x = gfi.x; s_gfi_y = gfi.y; s_gfi_z = gfi.z;
            float ge_b = COHERENT_GF
                ? reinterpret_cast<const volatile float*>(desc_ptr<const float*>(desc, TD_GE))[b]
                : desc_ptr<const gfloat*>(desc, TD_GE)[b];
            s_gE_i = ge_b * am;
        }
    }
    if (tid < 40) {
        s_m[tid] = desc_ptr<const gfloat*>(desc, TD_M_BUF)[static_cast<int64_t>(idx) * 40 + tid];
    }
    {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k07.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        ro_p.a1[r][c] = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        ro_p.a2[r][c] = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
    }
    if (tid < 8) {
        ro_p.wp[tid >> 1][tid & 1] = flat_p[cfg->off_wp2 + tid];
    }
    __syncthreads();  /* Barrier #1 of 2 */
    if (s_skip_atom) {
        if (tid < 12) {
            reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx) * 48)[tid] = zero_v4();
        }
        return;
    }

    if (!s_is_single_atom) {
        const int lo = s_lo, hi = s_hi;
        const int64_t e_base   = static_cast<int64_t>(s_fid) * emax;
        const int64_t jet_base = static_cast<int64_t>(b) * emax;
        const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
        const gfloat* denv_p   = desc_ptr<const gfloat*>(desc, TD_DENV);
        const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
        const gint32* src_p    = desc_ptr<const gint32*>(desc, TD_SRC);
        const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
        const gvec2*  ejet_v2  = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET));

        float acc_s0 = 0.0f;
        float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;
        float acc_d0 = 0.0f, acc_dp = 0.0f;
        for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
            if (p_base + (warp_id << 2) >= hi) break;
            int p = p_base + e_slot;
            bool in_rng = (p < hi);
            int64_t ep = e_base + p;
            float env = in_rng ? env_p[ep] : 0.0f;
            bool valid = in_rng && (env > 0.0f);
            float denv = valid ? denv_p[ep] : 0.0f;
            fvec4 ui   = valid ? uinv_v4[ep] : zero_v4();
            float ux = ui.x, uy = ui.y, uz = ui.z;
            float inv_r = valid ? ui.w : 1.0f;
            int j_local = valid ? src_p[ep] : 0;
            int pid     = valid ? pid_p[ep] : 0;

            fvec4 gfj   = valid ? load_gf(atom_base + j_local) : zero_v4();
            float drx   = valid ? (s_gfi_x - gfj.x) : 0.0f;
            float dry   = valid ? (s_gfi_y - gfj.y) : 0.0f;
            float drz   = valid ? (s_gfi_z - gfj.z) : 0.0f;
            float dot_r = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
            float dux   = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
            float duy   = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
            float duz   = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;
            float dot_env = denv * dot_r;

            fvec2 jet     = valid ? ejet_v2[(jet_base + p) * 8 + ch] : zero_v2();
            float rad     = jet.x;
            float dot_rad = jet.y * dot_r;
            float gam     = valid ? u.k07.pf_gb[pid][ch] : 0.0f;
            float bet     = valid ? u.k07.pf_gb[pid][8 + ch] : 0.0f;
            float raw     = fmaf(rad, gam, bet);
            float phi     = valid ? (raw * env) : 0.0f;
            float dot_phi = valid ? fmaf(env * gam, dot_rad, dot_env * raw) : 0.0f;

            acc_s0 += dot_phi;
            float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
            float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
            float w1_c = fmaf(dot_env, phi, env * dot_phi);
            float w2_c = env * phi;
            acc_a0 = fmaf(B_l, shfl_8(w1_c, 0), fmaf(dB_l, shfl_8(w2_c, 0), acc_a0));
            acc_a1 = fmaf(B_l, shfl_8(w1_c, 1), fmaf(dB_l, shfl_8(w2_c, 1), acc_a1));
            acc_a2 = fmaf(B_l, shfl_8(w1_c, 2), fmaf(dB_l, shfl_8(w2_c, 2), acc_a2));
            acc_a3 = fmaf(B_l, shfl_8(w1_c, 3), fmaf(dB_l, shfl_8(w2_c, 3), acc_a3));
            if (ch == 0 && valid) {
                float e_de = env * dot_env;
                acc_d0 += 2.0f * e_de;
                acc_dp += 4.0f * (env * env) * e_de;
            }
        }
        acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
        acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
        acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
        acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
        acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
        acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 8); acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 16);
        acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 8); acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 16);
        if (lane < 8) {
            s_out[warp_id][lane] = acc_s0;
            s_out[warp_id][8 + lane * 4 + 0] = acc_a0;
            s_out[warp_id][8 + lane * 4 + 1] = acc_a1;
            s_out[warp_id][8 + lane * 4 + 2] = acc_a2;
            s_out[warp_id][8 + lane * 4 + 3] = acc_a3;
            if (lane == 0) { s_out[warp_id][40] = acc_d0; s_out[warp_id][41] = acc_dp; }
        }
        __syncthreads();  /* Barrier #2 of 2 (FINAL CTA barrier!) */
    }

    if (warp_id == 0) {
        if (s_is_single_atom) {
            s_dm[lane] = 0.0f;
            if (lane < 8) s_dm[32 + lane] = 0.0f;
            if (lane < 2) s_dd[lane] = 0.0f;
        } else {
            auto fold_w = [&](int c) -> float {
                float s0 = (s_out[0][c] + s_out[1][c]) + (s_out[2][c] + s_out[3][c]);
                float s1 = (s_out[4][c] + s_out[5][c]) + (s_out[6][c] + s_out[7][c]);
                float s2 = (s_out[8][c] + s_out[9][c]) + (s_out[10][c] + s_out[11][c]);
                return (s0 + s1) + s2;
            };
            float am = s_amask, inv_d0 = s_inv_d0, inv_dp = s_inv_dp;
            if (lane == 0) s_dd[0] = fold_w(40) * (0.5f * inv_d0) * am;
            else if (lane == 1) s_dd[1] = fold_w(41) * (0.5f * inv_dp) * am;
            __syncwarp(0xffffffffu);
            float dd0 = s_dd[0], ddp = s_dd[1];
            float dd = (lane < 8) ? dd0 : ddp;
            float id = (lane < 8) ? inv_d0 : inv_dp;
            s_dm[lane] = (fold_w(lane) - s_m[lane] * dd) * id * am;
            if (lane < 8) {
                int c2 = 32 + lane;
                s_dm[c2] = (fold_w(c2) - s_m[c2] * ddp) * inv_dp * am;
            }
        }
        __syncwarp(0xffffffffu);
        readout_jvp_w32(
            s_m, s_dm, s_dd,
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            ro_p, s_dot_desc, lane
        );
        __syncwarp(0xffffffffu);

        if (lane < 18) {
            gvec4* dst_dd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DOT_DESC) + static_cast<int64_t>(idx) * 72);
            int o = lane * 4;
            fvec4 v = { s_dot_desc[o + 0], s_dot_desc[o + 1], s_dot_desc[o + 2], s_dot_desc[o + 3] };
            dst_dd[lane] = v;
        }

        /* 1-Warp Zero-CTA-Barrier 6-layer FittingNet JVP + Bwd2 */
        {
            const gfloat* fit_wt   = pb_fit_wt(desc, eff_bank);
            const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
            const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
            const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
            const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
            const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
            const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
            gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
            const int64_t stride_n = static_cast<int64_t>(N) * 96;
            const int64_t atom_off = static_cast<int64_t>(idx) * 96;
            const gvec2* sc0_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC0 * stride_n);
            const gvec2* sc1_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC1 * stride_n);
            const gvec2* sc2_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC2 * stride_n);
            const float amask      = s_amask;
            const int c0 = lane, c1 = lane + 32, c2 = lane + 64;

            fvec2 sc0_0 = sc0_v2[atom_off + c0], sc0_1 = sc0_v2[atom_off + c1], sc0_2 = sc0_v2[atom_off + c2];
            fvec2 sc1_0 = sc1_v2[atom_off + c0], sc1_1 = sc1_v2[atom_off + c1], sc1_2 = sc1_v2[atom_off + c2];
            fvec2 sc2_0 = sc2_v2[atom_off + c0], sc2_1 = sc2_v2[atom_off + c1], sc2_2 = sc2_v2[atom_off + c2];
            float tgh2_0 = s_gE_i * flat_p[cfg->off_fit_w3 + c0];
            float tgh2_1 = s_gE_i * flat_p[cfg->off_fit_w3 + c1];
            float tgh2_2 = s_gE_i * flat_p[cfg->off_fit_w3 + c2];

            float z0_0 = 0.0f, z0_1 = 0.0f, z0_2 = 0.0f;
            fit_w1_pk4<18, 96>(s_dot_desc, w0_k4, lane, z0_0, z0_1, z0_2);
            float dz0_0 = z0_0 * amask, dz0_1 = z0_1 * amask, dz0_2 = z0_2 * amask;
            float dh0_0 = sc0_0.x * dz0_0, dh0_1 = sc0_1.x * dz0_1, dh0_2 = sc0_2.x * dz0_2;
            u.k09.buf[0][c0] = dh0_0; u.k09.buf[0][c1] = dh0_1; u.k09.buf[0][c2] = dh0_2;
            { gfloat* d = planes + FP_DH0 * stride_n + atom_off; d[c0] = dh0_0; d[c1] = dh0_1; d[c2] = dh0_2; }
            __syncwarp(0xffffffffu);

            float dz1_0 = 0.0f, dz1_1 = 0.0f, dz1_2 = 0.0f;
            fit_w1_pk4<24, 96>(u.k09.buf[0], w1_k4, lane, dz1_0, dz1_1, dz1_2);
            float dh1_0 = fmaf(sc1_0.x, dz1_0, dh0_0);
            float dh1_1 = fmaf(sc1_1.x, dz1_1, dh0_1);
            float dh1_2 = fmaf(sc1_2.x, dz1_2, dh0_2);
            u.k09.buf[1][c0] = dh1_0; u.k09.buf[1][c1] = dh1_1; u.k09.buf[1][c2] = dh1_2;
            { gfloat* d = planes + FP_DH1 * stride_n + atom_off; d[c0] = dh1_0; d[c1] = dh1_1; d[c2] = dh1_2; }
            __syncwarp(0xffffffffu);

            float dz2_0 = 0.0f, dz2_1 = 0.0f, dz2_2 = 0.0f;
            fit_w1_pk4<24, 96>(u.k09.buf[1], w2_k4, lane, dz2_0, dz2_1, dz2_2);
            {
                gfloat* d2 = planes + FP_DH2 * stride_n + atom_off;
                d2[c0] = fmaf(sc2_0.x, dz2_0, dh1_0);
                d2[c1] = fmaf(sc2_1.x, dz2_1, dh1_1);
                d2[c2] = fmaf(sc2_2.x, dz2_2, dh1_2);
            }
            float tgz2_0 = fmaf(tgh2_0, sc2_0.x, sc2_0.y * dz2_0);
            float tgz2_1 = fmaf(tgh2_1, sc2_1.x, sc2_1.y * dz2_1);
            float tgz2_2 = fmaf(tgh2_2, sc2_2.x, sc2_2.y * dz2_2);
            u.k09.buf[0][c0] = tgz2_0; u.k09.buf[0][c1] = tgz2_1; u.k09.buf[0][c2] = tgz2_2;
            { gfloat* d = planes + FP_TGZ2 * stride_n + atom_off; d[c0] = tgz2_0; d[c1] = tgz2_1; d[c2] = tgz2_2; }
            __syncwarp(0xffffffffu);

            float tgh1_0 = tgh2_0, tgh1_1 = tgh2_1, tgh1_2 = tgh2_2;
            fit_w1_pk4<24, 96>(u.k09.buf[0], w2t_k4, lane, tgh1_0, tgh1_1, tgh1_2);
            float tgz1_0 = fmaf(tgh1_0, sc1_0.x, sc1_0.y * dz1_0);
            float tgz1_1 = fmaf(tgh1_1, sc1_1.x, sc1_1.y * dz1_1);
            float tgz1_2 = fmaf(tgh1_2, sc1_2.x, sc1_2.y * dz1_2);
            u.k09.buf[1][c0] = tgz1_0; u.k09.buf[1][c1] = tgz1_1; u.k09.buf[1][c2] = tgz1_2;
            { gfloat* d = planes + FP_TGZ1 * stride_n + atom_off; d[c0] = tgz1_0; d[c1] = tgz1_1; d[c2] = tgz1_2; }
            __syncwarp(0xffffffffu);

            float tgh0_0 = tgh1_0, tgh0_1 = tgh1_1, tgh0_2 = tgh1_2;
            fit_w1_pk4<24, 96>(u.k09.buf[1], w1t_k4, lane, tgh0_0, tgh0_1, tgh0_2);
            float tgz0_0 = fmaf(tgh0_0, sc0_0.x, sc0_0.y * dz0_0);
            float tgz0_1 = fmaf(tgh0_1, sc0_1.x, sc0_1.y * dz0_1);
            float tgz0_2 = fmaf(tgh0_2, sc0_2.x, sc0_2.y * dz0_2);
            u.k09.buf[0][c0] = tgz0_0; u.k09.buf[0][c1] = tgz0_1; u.k09.buf[0][c2] = tgz0_2;
            { gfloat* d = planes + FP_TGZ0 * stride_n + atom_off; d[c0] = tgz0_0; d[c1] = tgz0_1; d[c2] = tgz0_2; }
            __syncwarp(0xffffffffu);

            float tgd0 = 0.0f, tgd1 = 0.0f, tgd2 = 0.0f;
            fit_w1_pk4<24, 72>(u.k09.buf[0], w0t_k4, lane, tgd0, tgd1, tgd2);
            s_tg_desc[c0] = tgd0;
            s_tg_desc[c1] = tgd1;
            if (lane < 8) s_tg_desc[c2] = (c2 < 70) ? tgd2 : 0.0f;
            __syncwarp(0xffffffffu);
        }

        readout_bwd2_w32(
            s_m, s_dm,
            desc_ptr<const gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx) * 72,
            s_tg_desc,
            desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx) * 48,
            s_dd,
            desc_ptr<const gfloat*>(desc, TD_INV_STD),
            s_amask, s_inv_d0, s_inv_dp,
            ro_p, u.ro_w, s_tg_red, lane
        );
        if (lane < 12) {
            gvec4* dst_po = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx) * 48);
            int o = lane * 4;
            fvec4 v = { u.ro_w.po[o + 0], u.ro_w.po[o + 1], u.ro_w.po[o + 2], u.ro_w.po[o + 3] };
            dst_po[lane] = v;
        }
        if (lane < 10) {
            gvec4* dst_tg = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_TG_RED) + static_cast<int64_t>(idx) * 40);
            int o = lane * 4;
            fvec4 v = { s_tg_red[o + 0], s_tg_red[o + 1], s_tg_red[o + 2], s_tg_red[o + 3] };
            dst_tg[lane] = v;
        }
    }
}

/* ===========================================================================
 * Track 1 V5-F3a-BM Core (Kernels #29 & #31): M in {2, 4} Atoms/CTA x 384T
 *   - 2x/4x FIT_WT L2 weight reuse, M parallel readout_jvp_w32 & readout_bwd2_w32 warps!
 * =========================================================================== */
template <int M>
__device__ __forceinline__ void f3a_v5_bm_impl(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    static_assert(M == 2 || M == 4, "f3a_v5_bm_impl supports M == 2 or M == 4");
    (void)B;
    constexpr int BLK_T          = 384;
    constexpr int WARPS          = 12;
    constexpr int WARPS_PER_ATOM = WARPS / M;
    constexpr int EDGES_PER_ITER = WARPS_PER_ATOM * 4;

    const int bid      = static_cast<int>(blockIdx.x);
    const int base_idx = bid * M;
    if (base_idx >= N) return;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;

    __shared__ float s_m[M][40];
    __shared__ float s_dm[M][40];
    __shared__ float s_dd[M][2];
    __shared__ float s_dot_desc[M][72];
    __shared__ float s_tg_desc[M][72];
    __shared__ float s_tg_red[M][40];
    __shared__ float s_out[M][WARPS_PER_ATOM][42];
    __shared__ RoF3Persist ro_p[M];
    __shared__ int   s_b[M], s_fid[M], s_lo[M], s_hi[M], s_skip_atom[M], s_idx_valid[M], s_is_single_atom[M];
    __shared__ float s_amask[M], s_inv_d0[M], s_inv_dp[M], s_gfi_x[M], s_gfi_y[M], s_gfi_z[M], s_gE_i[M];

    __shared__ union {
        struct {
            float pf_gb[16][17];
        } k07;
        struct {
            float buf[2][M][96];
            float dz0[M][96];
            float dz1[M][96];
        } k09;
        RoF3Work ro_w[M];
    } u;
    static_assert(sizeof(u) <= 8192, "f3a_v5_bm_impl shared union must fit <= 8 KiB");

    const int eff_bank      = v5_active_bank_from_snap(desc, mode);
    const gfloat* flat_p    = pb_flat_p(desc, eff_bank);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* pf_c      = pb_pf_cache(desc, eff_bank);

    if (tid < M) {
        const int m = tid;
        const int idx_m = base_idx + m;
        if (idx_m >= N) {
            s_idx_valid[m] = 0;
            s_skip_atom[m] = 1;
            s_is_single_atom[m] = 0;
            s_amask[m] = 0.0f;
            s_gE_i[m] = 0.0f;
        } else {
            const int b = idx_m / nat;
            const int a = idx_m - b * nat;
            int fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
            int nt = is_merged ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f) : nat;
            int skip_a = (is_merged && a >= nt) ? 1 : 0;
            s_idx_valid[m] = 1;
            s_skip_atom[m] = skip_a;
            s_is_single_atom[m] = (nt == 1) ? 1 : 0;
            s_b[m] = b;
            s_fid[m] = fid;
            if (!skip_a) {
                int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
                const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
                s_lo[m] = rp[roff];
                s_hi[m] = rp[roff + 1];
                float am = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx_m];
                s_amask[m]  = am;
                s_inv_d0[m] = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIV0)[idx_m];
                s_inv_dp[m] = 1.0f / desc_ptr<const gfloat*>(desc, TD_B_DIVP)[idx_m];
                fvec4 gfi = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF))[idx_m];
                s_gfi_x[m] = gfi.x; s_gfi_y[m] = gfi.y; s_gfi_z[m] = gfi.z;
                s_gE_i[m]  = desc_ptr<const gfloat*>(desc, TD_GE)[b] * am;
            } else {
                s_amask[m] = 0.0f;
                s_gE_i[m] = 0.0f;
            }
        }
    }
    {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += BLK_T) {
            u.k07.pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    if (tid < 16) {
        int r = tid >> 2, c = tid & 3;
        float va1 = flat_p[cfg->off_wa1 + tid] + ((r == c) ? 1.0f : 0.0f);
        float va2 = flat_p[cfg->off_wa2 + tid] + ((r == c) ? 1.0f : 0.0f);
        #pragma unroll
        for (int m = 0; m < M; ++m) { ro_p[m].a1[r][c] = va1; ro_p[m].a2[r][c] = va2; }
    }
    if (tid < 8) {
        float vwp = flat_p[cfg->off_wp2 + tid];
        #pragma unroll
        for (int m = 0; m < M; ++m) ro_p[m].wp[tid >> 1][tid & 1] = vwp;
    }
    __syncthreads();

    bool any_active = false;
    #pragma unroll
    for (int m = 0; m < M; ++m) any_active = any_active || (s_skip_atom[m] == 0);
    if (!any_active) {
        if (warp_id < M && s_idx_valid[warp_id] && lane < 12) {
            reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(base_idx + warp_id) * 48)[lane] = zero_v4();
        }
        return;
    }

    /* Phase 1 (K07): M independent atom edge JVP loops (WARPS_PER_ATOM warps/atom) */
    {
        const int m_atom = warp_id / WARPS_PER_ATOM;
        const int lw     = warp_id - m_atom * WARPS_PER_ATOM;
        const int e_slot = (lw << 2) | (lane >> 3);
        const int ch     = lane & 7;
        if (!s_skip_atom[m_atom] && !s_is_single_atom[m_atom]) {
            const int lo = s_lo[m_atom], hi = s_hi[m_atom];
            const int bm = s_b[m_atom];
            const int atom_base    = bm * nat;
            const int64_t e_base   = static_cast<int64_t>(s_fid[m_atom]) * emax;
            const int64_t jet_base = static_cast<int64_t>(bm) * emax;
            const gfloat* env_p    = desc_ptr<const gfloat*>(desc, TD_ENV);
            const gfloat* denv_p   = desc_ptr<const gfloat*>(desc, TD_DENV);
            const gvec4*  uinv_v4  = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR));
            const gint32* src_p    = desc_ptr<const gint32*>(desc, TD_SRC);
            const gint32* pid_p    = desc_ptr<const gint32*>(desc, TD_PID);
            const gvec2*  ejet_v2  = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET));
            const gvec4*  gf_v4    = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF));
            const float gfi_x = s_gfi_x[m_atom], gfi_y = s_gfi_y[m_atom], gfi_z = s_gfi_z[m_atom];

            float acc_s0 = 0.0f;
            float acc_a0 = 0.0f, acc_a1 = 0.0f, acc_a2 = 0.0f, acc_a3 = 0.0f;
            float acc_d0 = 0.0f, acc_dp = 0.0f;
            for (int p_base = lo; p_base < hi; p_base += EDGES_PER_ITER) {
                if (p_base + (lw << 2) >= hi) break;
                int p = p_base + e_slot;
                bool in_rng = (p < hi);
                int64_t ep = e_base + p;
                float env = in_rng ? env_p[ep] : 0.0f;
                bool valid = in_rng && (env > 0.0f);
                float denv = valid ? denv_p[ep] : 0.0f;
                fvec4 ui   = valid ? uinv_v4[ep] : zero_v4();
                float ux = ui.x, uy = ui.y, uz = ui.z;
                float inv_r = valid ? ui.w : 1.0f;
                int j_local = valid ? src_p[ep] : 0;
                int pid     = valid ? pid_p[ep] : 0;

                fvec4 gfj   = valid ? gf_v4[atom_base + j_local] : zero_v4();
                float drx   = valid ? (gfi_x - gfj.x) : 0.0f;
                float dry   = valid ? (gfi_y - gfj.y) : 0.0f;
                float drz   = valid ? (gfi_z - gfj.z) : 0.0f;
                float dot_r = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
                float dux   = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
                float duy   = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
                float duz   = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;
                float dot_env = denv * dot_r;

                fvec2 jet     = valid ? ejet_v2[(jet_base + p) * 8 + ch] : zero_v2();
                float rad     = jet.x;
                float dot_rad = jet.y * dot_r;
                float gam     = valid ? u.k07.pf_gb[pid][ch] : 0.0f;
                float bet     = valid ? u.k07.pf_gb[pid][8 + ch] : 0.0f;
                float raw     = fmaf(rad, gam, bet);
                float phi     = valid ? (raw * env) : 0.0f;
                float dot_phi = valid ? fmaf(env * gam, dot_rad, dot_env * raw) : 0.0f;

                acc_s0 += dot_phi;
                float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
                float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
                float w1_c = fmaf(dot_env, phi, env * dot_phi);
                float w2_c = env * phi;
                acc_a0 = fmaf(B_l, shfl_8(w1_c, 0), fmaf(dB_l, shfl_8(w2_c, 0), acc_a0));
                acc_a1 = fmaf(B_l, shfl_8(w1_c, 1), fmaf(dB_l, shfl_8(w2_c, 1), acc_a1));
                acc_a2 = fmaf(B_l, shfl_8(w1_c, 2), fmaf(dB_l, shfl_8(w2_c, 2), acc_a2));
                acc_a3 = fmaf(B_l, shfl_8(w1_c, 3), fmaf(dB_l, shfl_8(w2_c, 3), acc_a3));
                if (ch == 0 && valid) {
                    float e_de = env * dot_env;
                    acc_d0 += 2.0f * e_de;
                    acc_dp += 4.0f * (env * env) * e_de;
                }
            }
            acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 8); acc_s0 += __shfl_xor_sync(0xffffffffu, acc_s0, 16);
            acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 8); acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, 16);
            acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 8); acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, 16);
            acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 8); acc_a2 += __shfl_xor_sync(0xffffffffu, acc_a2, 16);
            acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 8); acc_a3 += __shfl_xor_sync(0xffffffffu, acc_a3, 16);
            acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 8); acc_d0 += __shfl_xor_sync(0xffffffffu, acc_d0, 16);
            acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 8); acc_dp += __shfl_xor_sync(0xffffffffu, acc_dp, 16);
            if (lane < 8) {
                s_out[m_atom][lw][lane] = acc_s0;
                s_out[m_atom][lw][8 + lane * 4 + 0] = acc_a0;
                s_out[m_atom][lw][8 + lane * 4 + 1] = acc_a1;
                s_out[m_atom][lw][8 + lane * 4 + 2] = acc_a2;
                s_out[m_atom][lw][8 + lane * 4 + 3] = acc_a3;
                if (lane == 0) { s_out[m_atom][lw][40] = acc_d0; s_out[m_atom][lw][41] = acc_dp; }
            }
        }
        __syncthreads();
    }

    /* Phase 2 (M Parallel Readout Warps): Warps 0..M-1 load s_m, fold s_out, run K08_w32! */
    if (warp_id < M) {
        const int m = warp_id;
        const int idx_m = base_idx + m;
        if (s_skip_atom[m]) {
            if (s_idx_valid[m] && lane < 12) {
                reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx_m) * 48)[lane] = zero_v4();
            }
            s_dot_desc[m][lane] = 0.0f;
            s_dot_desc[m][lane + 32] = 0.0f;
            if (lane < 8) s_dot_desc[m][lane + 64] = 0.0f;
        } else {
            const gfloat* m_src = desc_ptr<const gfloat*>(desc, TD_M_BUF) + static_cast<int64_t>(idx_m) * 40;
            s_m[m][lane] = m_src[lane];
            if (lane < 8) s_m[m][32 + lane] = m_src[32 + lane];
            if (s_is_single_atom[m]) {
                s_dm[m][lane] = 0.0f;
                if (lane < 8) s_dm[m][32 + lane] = 0.0f;
                if (lane < 2) s_dd[m][lane] = 0.0f;
            } else {
                auto fold_w = [&](int c) -> float {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < WARPS_PER_ATOM; ++w) sum += s_out[m][w][c];
                    return sum;
                };
                float am = s_amask[m], inv_d0 = s_inv_d0[m], inv_dp = s_inv_dp[m];
                if (lane == 0) s_dd[m][0] = fold_w(40) * (0.5f * inv_d0) * am;
                else if (lane == 1) s_dd[m][1] = fold_w(41) * (0.5f * inv_dp) * am;
                __syncwarp(0xffffffffu);
                float dd0 = s_dd[m][0], ddp = s_dd[m][1];
                float dd = (lane < 8) ? dd0 : ddp;
                float id = (lane < 8) ? inv_d0 : inv_dp;
                s_dm[m][lane] = (fold_w(lane) - s_m[m][lane] * dd) * id * am;
                if (lane < 8) {
                    int c2 = 32 + lane;
                    s_dm[m][c2] = (fold_w(c2) - s_m[m][c2] * ddp) * inv_dp * am;
                }
            }
            __syncwarp(0xffffffffu);
            readout_jvp_w32(
                s_m[m], s_dm[m], s_dd[m],
                desc_ptr<const gfloat*>(desc, TD_INV_STD),
                ro_p[m], s_dot_desc[m], lane
            );
            __syncwarp(0xffffffffu);
            if (lane < 18) {
                gvec4* dst_dd = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_DOT_DESC) + static_cast<int64_t>(idx_m) * 72);
                int o = lane * 4;
                fvec4 v = { s_dot_desc[m][o + 0], s_dot_desc[m][o + 1], s_dot_desc[m][o + 2], s_dot_desc[m][o + 3] };
                dst_dd[lane] = v;
            }
        }
    }
    __syncthreads();

    /* Phase 3 (K09 Batched M-Atom FittingNet JVP + Bwd2): loads each FIT_WT fvec4 ONCE for M atoms! */
    {
        const gfloat* fit_wt   = pb_fit_wt(desc, eff_bank);
        const gvec4* w0_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
        const gvec4* w1_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
        const gvec4* w2_k4     = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
        const gvec4* w0t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
        const gvec4* w1t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        const gvec4* w2t_k4    = reinterpret_cast<const gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        gfloat* planes         = desc_ptr<gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const gvec2* sc0_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC0 * stride_n);
        const gvec2* sc1_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC1 * stride_n);
        const gvec2* sc2_v2    = reinterpret_cast<const gvec2*>(planes + FP_SC2 * stride_n);
        const int c_in_warp    = lane & 7;
        const int k_slice      = lane >> 3;
        const int col          = warp_id * 8 + c_in_warp;

        auto flush_p = [&](int fp_idx, int bi) {
            if (tid < M * 24) {
                int m = tid / 24;
                int q = tid - m * 24;
                if (!s_skip_atom[m]) {
                    int idx_m = base_idx + m;
                    int o = q * 4;
                    fvec4 v = { u.k09.buf[bi][m][o], u.k09.buf[bi][m][o + 1], u.k09.buf[bi][m][o + 2], u.k09.buf[bi][m][o + 3] };
                    reinterpret_cast<gvec4*>(planes + fp_idx * stride_n + static_cast<int64_t>(idx_m) * 96)[q] = v;
                }
            }
        };

        float z0[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) z0[m] = 0.0f;
        fit_iw_pk4_bm<18, 96, 72, M>(s_dot_desc, w0_k4, k_slice, col, z0);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (!s_skip_atom[m]) {
                    fvec2 sc0 = sc0_v2[static_cast<int64_t>(base_idx + m) * 96 + col];
                    float dz0 = z0[m] * s_amask[m];
                    u.k09.dz0[m][col] = dz0;
                    u.k09.buf[0][m][col] = sc0.x * dz0;
                } else {
                    u.k09.dz0[m][col] = 0.0f;
                    u.k09.buf[0][m][col] = 0.0f;
                }
            }
        }
        __syncthreads();
        flush_p(FP_DH0, 0);

        float z1[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) z1[m] = 0.0f;
        fit_iw_pk4_bm<24, 96, 96, M>(u.k09.buf[0], w1_k4, k_slice, col, z1);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (!s_skip_atom[m]) {
                    fvec2 sc1 = sc1_v2[static_cast<int64_t>(base_idx + m) * 96 + col];
                    u.k09.dz1[m][col] = z1[m];
                    u.k09.buf[1][m][col] = fmaf(sc1.x, z1[m], u.k09.buf[0][m][col]);
                } else {
                    u.k09.dz1[m][col] = 0.0f;
                    u.k09.buf[1][m][col] = 0.0f;
                }
            }
        }
        __syncthreads();
        flush_p(FP_DH1, 1);

        float z2[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) z2[m] = 0.0f;
        fit_iw_pk4_bm<24, 96, 96, M>(u.k09.buf[1], w2_k4, k_slice, col, z2);
        float tgh2[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) tgh2[m] = 0.0f;
        if (k_slice == 0) {
            float w3v = flat_p[cfg->off_fit_w3 + col];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (!s_skip_atom[m]) {
                    int64_t aoff = static_cast<int64_t>(base_idx + m) * 96;
                    fvec2 sc2 = sc2_v2[aoff + col];
                    tgh2[m] = s_gE_i[m] * w3v;
                    planes[FP_DH2 * stride_n + aoff + col] = fmaf(sc2.x, z2[m], u.k09.buf[1][m][col]);
                    u.k09.buf[0][m][col] = fmaf(tgh2[m], sc2.x, sc2.y * z2[m]);
                } else {
                    u.k09.buf[0][m][col] = 0.0f;
                }
            }
        }
        __syncthreads();
        flush_p(FP_TGZ2, 0);

        float tgh1[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) tgh1[m] = (k_slice == 0) ? tgh2[m] : 0.0f;
        fit_iw_pk4_bm<24, 96, 96, M>(u.k09.buf[0], w2t_k4, k_slice, col, tgh1);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (!s_skip_atom[m]) {
                    fvec2 sc1 = sc1_v2[static_cast<int64_t>(base_idx + m) * 96 + col];
                    u.k09.buf[1][m][col] = fmaf(tgh1[m], sc1.x, sc1.y * u.k09.dz1[m][col]);
                } else {
                    u.k09.buf[1][m][col] = 0.0f;
                }
            }
        }
        __syncthreads();
        flush_p(FP_TGZ1, 1);

        float tgh0[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) tgh0[m] = (k_slice == 0) ? tgh1[m] : 0.0f;
        fit_iw_pk4_bm<24, 96, 96, M>(u.k09.buf[1], w1t_k4, k_slice, col, tgh0);
        if (k_slice == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (!s_skip_atom[m]) {
                    fvec2 sc0 = sc0_v2[static_cast<int64_t>(base_idx + m) * 96 + col];
                    u.k09.buf[0][m][col] = fmaf(tgh0[m], sc0.x, sc0.y * u.k09.dz0[m][col]);
                } else {
                    u.k09.buf[0][m][col] = 0.0f;
                }
            }
        }
        __syncthreads();
        flush_p(FP_TGZ0, 0);

        if (warp_id < 9) {
            float tgd[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) tgd[m] = 0.0f;
            fit_iw_pk4_bm<24, 72, 96, M>(u.k09.buf[0], w0t_k4, k_slice, col, tgd);
            if (k_slice == 0 && col < 72) {
                #pragma unroll
                for (int m = 0; m < M; ++m) s_tg_desc[m][col] = (col < 70) ? tgd[m] : 0.0f;
            }
        }
        __syncthreads();
    }

    /* Phase 4 (M Parallel K10_w32 Warps): Warps 0..M-1 run K10 simultaneously, 0 CTA barriers! */
    if (warp_id >= M) return;
    const int m = warp_id;
    if (s_skip_atom[m]) return;
    const int idx_m = base_idx + m;

    readout_bwd2_w32(
        s_m[m], s_dm[m],
        desc_ptr<const gfloat*>(desc, TD_G_DESC) + static_cast<int64_t>(idx_m) * 72,
        s_tg_desc[m],
        desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx_m) * 48,
        s_dd[m],
        desc_ptr<const gfloat*>(desc, TD_INV_STD),
        s_amask[m], s_inv_d0[m], s_inv_dp[m],
        ro_p[m], u.ro_w[m], s_tg_red[m], lane
    );
    if (lane < 12) {
        gvec4* dst_po = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RO) + static_cast<int64_t>(idx_m) * 48);
        int o = lane * 4;
        fvec4 v = { u.ro_w[m].po[o + 0], u.ro_w[m].po[o + 1], u.ro_w[m].po[o + 2], u.ro_w[m].po[o + 3] };
        dst_po[lane] = v;
    }
    if (lane < 10) {
        gvec4* dst_tg = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_TG_RED) + static_cast<int64_t>(idx_m) * 40);
        int o = lane * 4;
        fvec4 v = { s_tg_red[m][o + 0], s_tg_red[m][o + 1], s_tg_red[m][o + 2], s_tg_red[m][o + 3] };
        dst_tg[lane] = v;
    }
}

__device__ __forceinline__ int decode_v5_prof(int mode) {
    return ((mode & TR_MODE_EVAL_ONLY) == 0)
        ? ((mode & TR_MODE_V5_PROF_MASK) >> TR_MODE_V5_PROF_SHIFT)
        : 0;
}

__device__ __forceinline__ void v5_load_true_atoms(
    const uint64_t* __restrict__ desc,
    int N, int nat, int B, bool is_merged,
    int s_b_nacc[9], int& s_tot_true
) {
    if (!is_merged) {
        s_tot_true = N;
        s_b_nacc[0] = 0;
        return;
    }
    const gint32* batch_fids = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS);
    const gfloat* nat_true   = desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC);
    int acc = 0;
    s_b_nacc[0] = 0;
    for (int b = 0; b < B; ++b) {
        int fid = batch_fids[b];
        int nt = static_cast<int>(nat_true[fid] + 0.5f);
        if (nt < 0) nt = 0;
        if (nt > nat) nt = nat;
        acc += nt;
        s_b_nacc[b + 1] = acc;
    }
    s_tot_true = acc;
}

__device__ __forceinline__ int64_t v5_map_true_atom(
    int k, int nat, int B, bool is_merged,
    const int s_b_nacc[9], int* out_b = nullptr
) {
    if (!is_merged || B == 1) {
        if (out_b != nullptr) *out_b = (B == 1) ? 0 : (k / nat);
        return static_cast<int64_t>(k);
    }
    int b = 0;
    while (b + 1 < B && k >= s_b_nacc[b + 1]) ++b;
    if (out_b != nullptr) *out_b = b;
    return static_cast<int64_t>(b) * nat + (k - s_b_nacc[b]);
}

/* Shared workspace for 37-CTA Fit/RO Wgrad (17,960 B <= 18 KiB) */
struct V5FitRoSh {
    int      s_b_nacc[9];
    int      s_tot_true;
    double   s_nsq[256];
    uint32_t s_bad[256];
    union {
        struct {
            float X[32][25];
            float DX[32][25];
            float GZ[32][33];
            float TGZ[32][33];
        } a;
        struct {
            double red[8][4][32];
            double b3_red[8];
        } b;
        double ro_red[4][40];
    } u;
};

/* ---------------------------------------------------------------------------
 * Helper 1: 37-CTA x 256T Fit + Readout Wgrad (fit_bid in 0..36 -> stats[0..36])
 *   - 0..32 : 24x32 K_TILE=32 Fit W0[9] / W1[12] / W2[12] (3 FP64 accs/th!)
 *   - 33..35: 3-CTA Fit W3/b0..3
 *   - 36    : 1-CTA Readout wa1/wa2/wp2 (40 cols x 4 k-groups)
 *   - Full B >= 1 merged phantom-atom skipping!
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ void v5_fit_ro_wgrad_cta(
    const uint64_t* __restrict__ desc,
    int N, int nat, int B, int mode,
    int fit_bid, int tid,
    V5FitRoSh& sh
) {
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    gfloat* flat_g          = desc_ptr<gfloat*>(desc, TD_FLAT_G);
    gTrainGradStats* stats  = desc_ptr<gTrainGradStats*>(desc, TD_GRAD_STATS);
    const bool is_merged    = (mode & TR_MODE_IS_MERGED) != 0;

    const bool dense_map    = (!is_merged || B == 1);
    int n_eff;
    if (dense_map) {
        if (!is_merged) {
            n_eff = N;
        } else {
            int fid0 = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[0];
            int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid0] + 0.5f);
            if (nt < 0) nt = 0;
            if (nt > nat) nt = nat;
            n_eff = nt;
        }
    } else {
        if (tid == 0) {
            v5_load_true_atoms(desc, N, nat, B, true, sh.s_b_nacc, sh.s_tot_true);
        }
        __syncthreads();
        n_eff = sh.s_tot_true;
    }

    /* Range A: fit_bid 0..32 -> Fit W0 (0..8), W1 (9..20), W2 (21..32), 24x32 K_TILE=32 */
    if (fit_bid < 33) {
        const gfloat* planes   = desc_ptr<const gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const gfloat* amask_p  = desc_ptr<const gfloat*>(desc, TD_B_AMASK);

        const gfloat* x_src = nullptr;
        const gfloat* dx_src = nullptr;
        const gfloat* gz_src = nullptr;
        const gfloat* tgz_src = nullptr;
        int x_stride = 96, rows = 96, t_idx = 0, out_off = 0;
        bool mask_dx = false;

        if (fit_bid < 9) {
            t_idx   = fit_bid;
            x_src   = desc_ptr<const gfloat*>(desc, TD_DESC);
            dx_src  = desc_ptr<const gfloat*>(desc, TD_DOT_DESC);
            gz_src  = planes + FP_GZ0  * stride_n;
            tgz_src = planes + FP_TGZ0 * stride_n;
            x_stride = 72; rows = 70; out_off = cfg->off_fit_w0; mask_dx = true;
        } else if (fit_bid < 21) {
            t_idx   = fit_bid - 9;
            x_src   = planes + FP_H0   * stride_n;
            dx_src  = planes + FP_DH0  * stride_n;
            gz_src  = planes + FP_GZ1  * stride_n;
            tgz_src = planes + FP_TGZ1 * stride_n;
            out_off = cfg->off_fit_w1;
        } else {
            t_idx   = fit_bid - 21;
            x_src   = planes + FP_H1   * stride_n;
            dx_src  = planes + FP_DH1  * stride_n;
            gz_src  = planes + FP_GZ2  * stride_n;
            tgz_src = planes + FP_TGZ2 * stride_n;
            out_off = cfg->off_fit_w2;
        }

        const int tr = t_idx / 3;
        const int tc = t_idx - tr * 3;
        const int ly = tid >> 5;  /* 0..7 */
        const int lx = tid & 31;  /* 0..31 */
        const int rx = tr * 24 + lx;
        const int c  = tc * 32 + lx;
        const bool lx_x  = (lx < 24);
        const bool rx_ok = lx_x && (rx < rows);

        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;

        for (int k0 = 0; k0 < n_eff; k0 += 32) {
            const int k_rem = n_eff - k0;
            if (k_rem >= 32) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k_loc = ly + j * 8;
                    int64_t ka = v5_map_true_atom(k0 + k_loc, nat, B, is_merged, sh.s_b_nacc);
                    if (lx_x) {
                        float am = mask_dx ? amask_p[ka] : 1.0f;
                        sh.u.a.X[k_loc][lx]  = rx_ok ? x_src[ka * x_stride + rx] : 0.0f;
                        sh.u.a.DX[k_loc][lx] = rx_ok ? (dx_src[ka * x_stride + rx] * am) : 0.0f;
                    }
                    sh.u.a.GZ[k_loc][lx]  = gz_src[ka * 96 + c];
                    sh.u.a.TGZ[k_loc][lx] = tgz_src[ka * 96 + c];
                }
                __syncthreads();

                #pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) {
                    double gz_v  = static_cast<double>(sh.u.a.GZ[kk][lx]);
                    double tgz_v = static_cast<double>(sh.u.a.TGZ[kk][lx]);
                    acc0 += static_cast<double>(sh.u.a.X[kk][ly + 0])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 0])  * gz_v;
                    acc1 += static_cast<double>(sh.u.a.X[kk][ly + 8])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 8])  * gz_v;
                    acc2 += static_cast<double>(sh.u.a.X[kk][ly + 16]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 16]) * gz_v;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k_loc = ly + j * 8;
                    if (k_loc < k_rem) {
                        int64_t ka = v5_map_true_atom(k0 + k_loc, nat, B, is_merged, sh.s_b_nacc);
                        if (lx_x) {
                            float am = mask_dx ? amask_p[ka] : 1.0f;
                            sh.u.a.X[k_loc][lx]  = rx_ok ? x_src[ka * x_stride + rx] : 0.0f;
                            sh.u.a.DX[k_loc][lx] = rx_ok ? (dx_src[ka * x_stride + rx] * am) : 0.0f;
                        }
                        sh.u.a.GZ[k_loc][lx]  = gz_src[ka * 96 + c];
                        sh.u.a.TGZ[k_loc][lx] = tgz_src[ka * 96 + c];
                    }
                }
                __syncthreads();

                #pragma unroll 4
                for (int kk = 0; kk < k_rem; ++kk) {
                    double gz_v  = static_cast<double>(sh.u.a.GZ[kk][lx]);
                    double tgz_v = static_cast<double>(sh.u.a.TGZ[kk][lx]);
                    acc0 += static_cast<double>(sh.u.a.X[kk][ly + 0])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 0])  * gz_v;
                    acc1 += static_cast<double>(sh.u.a.X[kk][ly + 8])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 8])  * gz_v;
                    acc2 += static_cast<double>(sh.u.a.X[kk][ly + 16]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 16]) * gz_v;
                }
            }
            if (k0 + 32 < n_eff) __syncthreads();
        }

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        const int r0 = tr * 24 + ly;
        const int r1 = r0 + 8;
        const int r2 = r0 + 16;
        if (r0 < rows) {
            float gv = static_cast<float>(acc0);
            flat_g[out_off + r0 * 96 + c] = gv;
            l_nsq += static_cast<double>(gv) * static_cast<double>(gv);
            l_bad |= check_bad_f32(gv, cfg->max_norm);
        }
        if (r1 < rows) {
            float gv = static_cast<float>(acc1);
            flat_g[out_off + r1 * 96 + c] = gv;
            l_nsq += static_cast<double>(gv) * static_cast<double>(gv);
            l_bad |= check_bad_f32(gv, cfg->max_norm);
        }
        if (r2 < rows) {
            float gv = static_cast<float>(acc2);
            flat_g[out_off + r2 * 96 + c] = gv;
            l_nsq += static_cast<double>(gv) * static_cast<double>(gv);
            l_bad |= check_bad_f32(gv, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, fit_bid, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    /* Range B: fit_bid 33..35 -> 3 CTAs (32 cols/CTA x 8 warps k-split) for Fit W3/b0..3 */
    if (fit_bid < 36) {
        const int tb      = fit_bid - 33;
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int c       = tb * 32 + lane;
        const gfloat* planes   = desc_ptr<const gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const gfloat* h2_p     = planes + FP_H2   * stride_n;
        const gfloat* dh2_p    = planes + FP_DH2  * stride_n;
        const gfloat* tgz0_p   = planes + FP_TGZ0 * stride_n;
        const gfloat* tgz1_p   = planes + FP_TGZ1 * stride_n;
        const gfloat* tgz2_p   = planes + FP_TGZ2 * stride_n;
        const gfloat* am_p     = desc_ptr<const gfloat*>(desc, TD_B_AMASK);
        const gfloat* gE_p     = desc_ptr<const gfloat*>(desc, TD_GE);
        const bool single_batch = (B == 1);
        const float gE0 = single_batch ? gE_p[0] : 0.0f;

        double aw3 = 0.0, ab0 = 0.0, ab1 = 0.0, ab2 = 0.0, ab3 = 0.0;
        #pragma unroll 4
        for (int k = warp_id; k < n_eff; k += 8) {
            int bk = 0;
            int64_t ka = v5_map_true_atom(k, nat, B, is_merged, sh.s_b_nacc, &bk);
            float gEk_f = (single_batch ? gE0 : gE_p[bk]) * am_p[ka];
            double gEk  = static_cast<double>(gEk_f);
            int64_t off = ka * 96 + c;
            aw3 += gEk * static_cast<double>(h2_p[off]) + static_cast<double>(dh2_p[off]);
            ab0 += static_cast<double>(tgz0_p[off]);
            ab1 += static_cast<double>(tgz1_p[off]);
            ab2 += static_cast<double>(tgz2_p[off]);
            if (tb == 0 && lane == 0) ab3 += gEk;
        }
        sh.u.b.red[warp_id][0][lane] = aw3;
        sh.u.b.red[warp_id][1][lane] = ab0;
        sh.u.b.red[warp_id][2][lane] = ab1;
        sh.u.b.red[warp_id][3][lane] = ab2;
        if (tb == 0 && lane == 0) sh.u.b.b3_red[warp_id] = ab3;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 32) {
            double sw3 = ((sh.u.b.red[0][0][tid] + sh.u.b.red[1][0][tid]) + (sh.u.b.red[2][0][tid] + sh.u.b.red[3][0][tid]))
                       + ((sh.u.b.red[4][0][tid] + sh.u.b.red[5][0][tid]) + (sh.u.b.red[6][0][tid] + sh.u.b.red[7][0][tid]));
            double sb0 = ((sh.u.b.red[0][1][tid] + sh.u.b.red[1][1][tid]) + (sh.u.b.red[2][1][tid] + sh.u.b.red[3][1][tid]))
                       + ((sh.u.b.red[4][1][tid] + sh.u.b.red[5][1][tid]) + (sh.u.b.red[6][1][tid] + sh.u.b.red[7][1][tid]));
            double sb1 = ((sh.u.b.red[0][2][tid] + sh.u.b.red[1][2][tid]) + (sh.u.b.red[2][2][tid] + sh.u.b.red[3][2][tid]))
                       + ((sh.u.b.red[4][2][tid] + sh.u.b.red[5][2][tid]) + (sh.u.b.red[6][2][tid] + sh.u.b.red[7][2][tid]));
            double sb2 = ((sh.u.b.red[0][3][tid] + sh.u.b.red[1][3][tid]) + (sh.u.b.red[2][3][tid] + sh.u.b.red[3][3][tid]))
                       + ((sh.u.b.red[4][3][tid] + sh.u.b.red[5][3][tid]) + (sh.u.b.red[6][3][tid] + sh.u.b.red[7][3][tid]));
            float fw3 = static_cast<float>(sw3), fb0 = static_cast<float>(sb0);
            float fb1 = static_cast<float>(sb1), fb2 = static_cast<float>(sb2);
            int col = tb * 32 + tid;
            flat_g[cfg->off_fit_w3 + col] = fw3;
            flat_g[cfg->off_fit_b0 + col] = fb0;
            flat_g[cfg->off_fit_b1 + col] = fb1;
            flat_g[cfg->off_fit_b2 + col] = fb2;
            l_nsq = static_cast<double>(fw3)*fw3 + static_cast<double>(fb0)*fb0
                  + static_cast<double>(fb1)*fb1 + static_cast<double>(fb2)*fb2;
            l_bad = check_bad_f32(fw3, cfg->max_norm) | check_bad_f32(fb0, cfg->max_norm)
                  | check_bad_f32(fb1, cfg->max_norm) | check_bad_f32(fb2, cfg->max_norm);
            if (tb == 0 && tid == 0) {
                double sb3 = ((sh.u.b.b3_red[0] + sh.u.b.b3_red[1]) + (sh.u.b.b3_red[2] + sh.u.b.b3_red[3]))
                           + ((sh.u.b.b3_red[4] + sh.u.b.b3_red[5]) + (sh.u.b.b3_red[6] + sh.u.b.b3_red[7]));
                float fb3 = static_cast<float>(sb3);
                flat_g[cfg->off_fit_b3] = fb3;
                l_nsq += static_cast<double>(fb3) * fb3;
                l_bad |= check_bad_f32(fb3, cfg->max_norm);
            }
        }
        emit_cta_grad_stats_w32_256(stats, fit_bid, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    /* Range C: fit_bid == 36 -> Readout wa1[16], wa2[16], wp2[8] (40 cols x 4 k-groups) */
    {
        const int kg    = tid >> 6;  /* 0..3 */
        const int c_loc = tid & 63;
        double acc = 0.0;
        if (c_loc < 40) {
            const gfloat* pro = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
            int k = kg;
            if (!is_merged || B == 1) {
                for (; k + 12 < n_eff; k += 16) {
                    float v0 = pro[static_cast<int64_t>(k + 0)  * 48 + c_loc];
                    float v1 = pro[static_cast<int64_t>(k + 4)  * 48 + c_loc];
                    float v2 = pro[static_cast<int64_t>(k + 8)  * 48 + c_loc];
                    float v3 = pro[static_cast<int64_t>(k + 12) * 48 + c_loc];
                    acc += (static_cast<double>(v0) + static_cast<double>(v1))
                         + (static_cast<double>(v2) + static_cast<double>(v3));
                }
                for (; k < n_eff; k += 4) {
                    acc += static_cast<double>(pro[static_cast<int64_t>(k) * 48 + c_loc]);
                }
            } else {
                for (; k < n_eff; k += 4) {
                    int64_t ka = v5_map_true_atom(k, nat, B, true, sh.s_b_nacc);
                    acc += static_cast<double>(pro[ka * 48 + c_loc]);
                }
            }
        }
        if (kg > 0 && c_loc < 40) {
            sh.u.ro_red[kg][c_loc] = acc;
        }
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (kg == 0 && c_loc < 40) {
            float gf = static_cast<float>((acc + sh.u.ro_red[1][c_loc]) + (sh.u.ro_red[2][c_loc] + sh.u.ro_red[3][c_loc]));
            int g_off = (c_loc < 16) ? (cfg->off_wa1 + c_loc)
                      : ((c_loc < 32) ? (cfg->off_wa2 + (c_loc - 16))
                                      : (cfg->off_wp2 + (c_loc - 32)));
            flat_g[g_off] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, 36, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
    }
}

/* Shared workspace for 128T Fit/RO Wgrad (16,424 B <= 17 KiB) */
struct V5FitRoSh128 {
    int      s_b_nacc[9];
    int      s_tot_true;
    double   s_nsq[128];
    uint32_t s_bad[128];
    union {
        struct {
            float X[32][25];
            float DX[32][25];
            float GZ[32][33];
            float TGZ[32][33];
        } a;
        struct {
            double red[4][4][32];
            double b3_red[4];
        } b;
        double ro_red[2][40];
    } u;
};
static_assert(sizeof(V5FitRoSh128) <= 17408, "V5FitRoSh128 must fit <= 17 KiB static LDS");

/* Helper 1b: 37-CTA x 128T Fit + Readout Wgrad (6 FP64 accs/th; pairs with 128T occ=8 Edge Bwd2!) */
__device__ __forceinline__ void v5_fit_ro_wgrad_cta_128(
    const uint64_t* __restrict__ desc,
    int N, int nat, int B, int mode,
    int fit_bid, int tid,
    V5FitRoSh128& sh
) {
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    gfloat* flat_g          = desc_ptr<gfloat*>(desc, TD_FLAT_G);
    gTrainGradStats* stats  = desc_ptr<gTrainGradStats*>(desc, TD_GRAD_STATS);
    const bool is_merged    = (mode & TR_MODE_IS_MERGED) != 0;

    const bool dense_map    = (!is_merged || B == 1);
    int n_eff;
    if (dense_map) {
        if (!is_merged) {
            n_eff = N;
        } else {
            int fid0 = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[0];
            int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid0] + 0.5f);
            if (nt < 0) nt = 0;
            if (nt > nat) nt = nat;
            n_eff = nt;
        }
    } else {
        if (tid == 0) {
            v5_load_true_atoms(desc, N, nat, B, true, sh.s_b_nacc, sh.s_tot_true);
        }
        __syncthreads();
        n_eff = sh.s_tot_true;
    }

    if (fit_bid < 33) {
        const gfloat* planes   = desc_ptr<const gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const gfloat* amask_p  = desc_ptr<const gfloat*>(desc, TD_B_AMASK);

        const gfloat* x_src = nullptr;
        const gfloat* dx_src = nullptr;
        const gfloat* gz_src = nullptr;
        const gfloat* tgz_src = nullptr;
        int x_stride = 96, rows = 96, t_idx = 0, out_off = 0;
        bool mask_dx = false;

        if (fit_bid < 9) {
            t_idx   = fit_bid;
            x_src   = desc_ptr<const gfloat*>(desc, TD_DESC);
            dx_src  = desc_ptr<const gfloat*>(desc, TD_DOT_DESC);
            gz_src  = planes + FP_GZ0  * stride_n;
            tgz_src = planes + FP_TGZ0 * stride_n;
            x_stride = 72; rows = 70; out_off = cfg->off_fit_w0; mask_dx = true;
        } else if (fit_bid < 21) {
            t_idx   = fit_bid - 9;
            x_src   = planes + FP_H0   * stride_n;
            dx_src  = planes + FP_DH0  * stride_n;
            gz_src  = planes + FP_GZ1  * stride_n;
            tgz_src = planes + FP_TGZ1 * stride_n;
            out_off = cfg->off_fit_w1;
        } else {
            t_idx   = fit_bid - 21;
            x_src   = planes + FP_H1   * stride_n;
            dx_src  = planes + FP_DH1  * stride_n;
            gz_src  = planes + FP_GZ2  * stride_n;
            tgz_src = planes + FP_TGZ2 * stride_n;
            out_off = cfg->off_fit_w2;
        }

        const int tr = t_idx / 3;
        const int tc = t_idx - tr * 3;
        const int ly = tid >> 5;  /* 0..3 */
        const int lx = tid & 31;  /* 0..31 */
        const int rx = tr * 24 + lx;
        const int c  = tc * 32 + lx;
        const bool lx_x  = (lx < 24);
        const bool rx_ok = lx_x && (rx < rows);

        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0, acc4 = 0.0, acc5 = 0.0;

        for (int k0 = 0; k0 < n_eff; k0 += 32) {
            const int k_rem = n_eff - k0;
            if (k_rem >= 32) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int k_loc = ly + j * 4;
                    int64_t ka = v5_map_true_atom(k0 + k_loc, nat, B, is_merged, sh.s_b_nacc);
                    if (lx_x) {
                        float am = mask_dx ? amask_p[ka] : 1.0f;
                        sh.u.a.X[k_loc][lx]  = rx_ok ? x_src[ka * x_stride + rx] : 0.0f;
                        sh.u.a.DX[k_loc][lx] = rx_ok ? (dx_src[ka * x_stride + rx] * am) : 0.0f;
                    }
                    sh.u.a.GZ[k_loc][lx]  = gz_src[ka * 96 + c];
                    sh.u.a.TGZ[k_loc][lx] = tgz_src[ka * 96 + c];
                }
                __syncthreads();

                #pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) {
                    double gz_v  = static_cast<double>(sh.u.a.GZ[kk][lx]);
                    double tgz_v = static_cast<double>(sh.u.a.TGZ[kk][lx]);
                    acc0 += static_cast<double>(sh.u.a.X[kk][ly + 0])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 0])  * gz_v;
                    acc1 += static_cast<double>(sh.u.a.X[kk][ly + 4])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 4])  * gz_v;
                    acc2 += static_cast<double>(sh.u.a.X[kk][ly + 8])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 8])  * gz_v;
                    acc3 += static_cast<double>(sh.u.a.X[kk][ly + 12]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 12]) * gz_v;
                    acc4 += static_cast<double>(sh.u.a.X[kk][ly + 16]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 16]) * gz_v;
                    acc5 += static_cast<double>(sh.u.a.X[kk][ly + 20]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 20]) * gz_v;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int k_loc = ly + j * 4;
                    if (k_loc < k_rem) {
                        int64_t ka = v5_map_true_atom(k0 + k_loc, nat, B, is_merged, sh.s_b_nacc);
                        if (lx_x) {
                            float am = mask_dx ? amask_p[ka] : 1.0f;
                            sh.u.a.X[k_loc][lx]  = rx_ok ? x_src[ka * x_stride + rx] : 0.0f;
                            sh.u.a.DX[k_loc][lx] = rx_ok ? (dx_src[ka * x_stride + rx] * am) : 0.0f;
                        }
                        sh.u.a.GZ[k_loc][lx]  = gz_src[ka * 96 + c];
                        sh.u.a.TGZ[k_loc][lx] = tgz_src[ka * 96 + c];
                    }
                }
                __syncthreads();

                #pragma unroll 4
                for (int kk = 0; kk < k_rem; ++kk) {
                    double gz_v  = static_cast<double>(sh.u.a.GZ[kk][lx]);
                    double tgz_v = static_cast<double>(sh.u.a.TGZ[kk][lx]);
                    acc0 += static_cast<double>(sh.u.a.X[kk][ly + 0])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 0])  * gz_v;
                    acc1 += static_cast<double>(sh.u.a.X[kk][ly + 4])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 4])  * gz_v;
                    acc2 += static_cast<double>(sh.u.a.X[kk][ly + 8])  * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 8])  * gz_v;
                    acc3 += static_cast<double>(sh.u.a.X[kk][ly + 12]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 12]) * gz_v;
                    acc4 += static_cast<double>(sh.u.a.X[kk][ly + 16]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 16]) * gz_v;
                    acc5 += static_cast<double>(sh.u.a.X[kk][ly + 20]) * tgz_v + static_cast<double>(sh.u.a.DX[kk][ly + 20]) * gz_v;
                }
            }
            if (k0 + 32 < n_eff) __syncthreads();
        }

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        const int rb = tr * 24 + ly;
        #define V5_FIT128_ST(DR, ACC) do { \
            int r_ = rb + (DR); \
            if (r_ < rows) { \
                float gv_ = static_cast<float>(ACC); \
                flat_g[out_off + r_ * 96 + c] = gv_; \
                l_nsq += static_cast<double>(gv_) * static_cast<double>(gv_); \
                l_bad |= check_bad_f32(gv_, cfg->max_norm); \
            } \
        } while (0)
        V5_FIT128_ST(0,  acc0);
        V5_FIT128_ST(4,  acc1);
        V5_FIT128_ST(8,  acc2);
        V5_FIT128_ST(12, acc3);
        V5_FIT128_ST(16, acc4);
        V5_FIT128_ST(20, acc5);
        #undef V5_FIT128_ST
        emit_cta_grad_stats_w32(stats, fit_bid, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    if (fit_bid < 36) {
        const int tb      = fit_bid - 33;
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int c       = tb * 32 + lane;
        const gfloat* planes   = desc_ptr<const gfloat*>(desc, TD_FIT_PLANES);
        const int64_t stride_n = static_cast<int64_t>(N) * 96;
        const gfloat* h2_p     = planes + FP_H2   * stride_n;
        const gfloat* dh2_p    = planes + FP_DH2  * stride_n;
        const gfloat* tgz0_p   = planes + FP_TGZ0 * stride_n;
        const gfloat* tgz1_p   = planes + FP_TGZ1 * stride_n;
        const gfloat* tgz2_p   = planes + FP_TGZ2 * stride_n;
        const gfloat* am_p     = desc_ptr<const gfloat*>(desc, TD_B_AMASK);
        const gfloat* gE_p     = desc_ptr<const gfloat*>(desc, TD_GE);
        const bool single_batch = (B == 1);
        const float gE0 = single_batch ? gE_p[0] : 0.0f;

        double aw3 = 0.0, ab0 = 0.0, ab1 = 0.0, ab2 = 0.0, ab3 = 0.0;
        #pragma unroll 4
        for (int k = warp_id; k < n_eff; k += 4) {
            int bk = 0;
            int64_t ka = v5_map_true_atom(k, nat, B, is_merged, sh.s_b_nacc, &bk);
            float gEk_f = (single_batch ? gE0 : gE_p[bk]) * am_p[ka];
            double gEk  = static_cast<double>(gEk_f);
            int64_t off = ka * 96 + c;
            aw3 += gEk * static_cast<double>(h2_p[off]) + static_cast<double>(dh2_p[off]);
            ab0 += static_cast<double>(tgz0_p[off]);
            ab1 += static_cast<double>(tgz1_p[off]);
            ab2 += static_cast<double>(tgz2_p[off]);
            if (tb == 0 && lane == 0) ab3 += gEk;
        }
        sh.u.b.red[warp_id][0][lane] = aw3;
        sh.u.b.red[warp_id][1][lane] = ab0;
        sh.u.b.red[warp_id][2][lane] = ab1;
        sh.u.b.red[warp_id][3][lane] = ab2;
        if (tb == 0 && lane == 0) sh.u.b.b3_red[warp_id] = ab3;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 32) {
            double sw3 = (sh.u.b.red[0][0][tid] + sh.u.b.red[1][0][tid]) + (sh.u.b.red[2][0][tid] + sh.u.b.red[3][0][tid]);
            double sb0 = (sh.u.b.red[0][1][tid] + sh.u.b.red[1][1][tid]) + (sh.u.b.red[2][1][tid] + sh.u.b.red[3][1][tid]);
            double sb1 = (sh.u.b.red[0][2][tid] + sh.u.b.red[1][2][tid]) + (sh.u.b.red[2][2][tid] + sh.u.b.red[3][2][tid]);
            double sb2 = (sh.u.b.red[0][3][tid] + sh.u.b.red[1][3][tid]) + (sh.u.b.red[2][3][tid] + sh.u.b.red[3][3][tid]);
            float fw3 = static_cast<float>(sw3), fb0 = static_cast<float>(sb0);
            float fb1 = static_cast<float>(sb1), fb2 = static_cast<float>(sb2);
            int col = tb * 32 + tid;
            flat_g[cfg->off_fit_w3 + col] = fw3;
            flat_g[cfg->off_fit_b0 + col] = fb0;
            flat_g[cfg->off_fit_b1 + col] = fb1;
            flat_g[cfg->off_fit_b2 + col] = fb2;
            l_nsq = static_cast<double>(fw3)*fw3 + static_cast<double>(fb0)*fb0
                  + static_cast<double>(fb1)*fb1 + static_cast<double>(fb2)*fb2;
            l_bad = check_bad_f32(fw3, cfg->max_norm) | check_bad_f32(fb0, cfg->max_norm)
                  | check_bad_f32(fb1, cfg->max_norm) | check_bad_f32(fb2, cfg->max_norm);
            if (tb == 0 && tid == 0) {
                double sb3 = (sh.u.b.b3_red[0] + sh.u.b.b3_red[1]) + (sh.u.b.b3_red[2] + sh.u.b.b3_red[3]);
                float fb3 = static_cast<float>(sb3);
                flat_g[cfg->off_fit_b3] = fb3;
                l_nsq += static_cast<double>(fb3) * fb3;
                l_bad |= check_bad_f32(fb3, cfg->max_norm);
            }
        }
        emit_cta_grad_stats_w32(stats, fit_bid, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    {
        const int kg    = tid >> 6;  /* 0..1 */
        const int c_loc = tid & 63;
        double acc = 0.0;
        if (c_loc < 40) {
            const gfloat* pro = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
            int k = kg;
            if (!is_merged || B == 1) {
                for (; k + 6 < n_eff; k += 8) {
                    float v0 = pro[static_cast<int64_t>(k + 0) * 48 + c_loc];
                    float v1 = pro[static_cast<int64_t>(k + 2) * 48 + c_loc];
                    float v2 = pro[static_cast<int64_t>(k + 4) * 48 + c_loc];
                    float v3 = pro[static_cast<int64_t>(k + 6) * 48 + c_loc];
                    acc += (static_cast<double>(v0) + static_cast<double>(v1))
                         + (static_cast<double>(v2) + static_cast<double>(v3));
                }
                for (; k < n_eff; k += 2) {
                    acc += static_cast<double>(pro[static_cast<int64_t>(k) * 48 + c_loc]);
                }
            } else {
                for (; k < n_eff; k += 2) {
                    int64_t ka = v5_map_true_atom(k, nat, B, true, sh.s_b_nacc);
                    acc += static_cast<double>(pro[ka * 48 + c_loc]);
                }
            }
        }
        if (kg == 1 && c_loc < 40) sh.u.ro_red[1][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (kg == 0 && c_loc < 40) {
            float gf = static_cast<float>(acc + sh.u.ro_red[1][c_loc]);
            int g_off = (c_loc < 16) ? (cfg->off_wa1 + c_loc)
                      : ((c_loc < 32) ? (cfg->off_wa2 + (c_loc - 16))
                                      : (cfg->off_wp2 + (c_loc - 32)));
            flat_g[g_off] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32(stats, 36, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
    }
}

/* Full 8-warp-active TILE=32 F3b Atom Workspace (<=32 KiB static LDS, 0 idle warps!) */
struct V5F3bAtomSh32 {
    float s_freq[16];
    fvec4 s_w1p[8][25];
    float s_w1[24][9];
    float s_pf_gam[16][8];
    float s_gr0[8];
    float s_gang[8][4];
    float s_tgr0[8];
    float s_tgang[8][4];
    int   s_b, s_fid, s_ti, s_lo, s_hi, s_skip_atom;
    float s_gfi_x, s_gfi_y, s_gfi_z;
    union {
        K11TilesLds<32> tl;
        double s_df_warp[8][16];
    } u;
};
static_assert(sizeof(V5F3bAtomSh32) <= 32768, "V5F3bAtomSh32 must fit <= 32 KiB static LDS");

/* Compact 4-warp-active TILE=16 F3b Atom Workspace (128T occ=8 = 448 CTAs; <=19 KiB static LDS!) */
struct V5F3bAtomSh16 {
    float s_freq[16];
    fvec4 s_w1p[8][25];
    float s_w1[24][9];
    float s_pf_gam[16][8];
    float s_gr0[8];
    float s_gang[8][4];
    float s_tgr0[8];
    float s_tgang[8][4];
    int   s_b, s_fid, s_ti, s_lo, s_hi, s_skip_atom;
    float s_gfi_x, s_gfi_y, s_gfi_z;
    union {
        K11TilesLds<16> tl;
        double s_df_warp[4][16];
    } u;
};
static_assert(sizeof(V5F3bAtomSh16) <= 19456, "V5F3bAtomSh16 must fit <= 19 KiB static LDS");

struct V5F4RadPfAtomSh {
    int      s_b_nacc[9];
    int      s_tot_true;
    double   s_nsq[256];
    uint32_t s_bad[256];
    union {
        double red[8][32];
        struct {
            double pf_sum[16][16];
            double center[4][8];
            union {
                struct {
                    double pf_kred[2048];
                    double cen_kred[128];
                } k;
                float pf_adj[16][136];
            } stage;
        } e;
    } u;
};
static_assert(sizeof(V5F4RadPfAtomSh) <= 24576, "V5F4RadPfAtomSh must fit <= 24 KiB static LDS");

/* Restored 256T TILE=32 ALL-8-WARPS-ACTIVE 0-sincosf Edge Bwd2 Core (fused 3-ch rad, 0 idle warps!) */
__device__ __forceinline__ void edge_bwd2_sc_256_t32(
    const uint64_t* __restrict__ desc,
    int atom_base, int emax, int T,
    int k11_split, int split_idx, int row_out,
    V5F3bAtomSh32& sh, int tid
) {
    const int warp_id = tid >> 5;  /* 0..7 */
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;  /* 0..31 */
    const int ch      = tid & 7;   /* 0..7 */
    const int lo      = sh.s_lo;
    const int hi      = sh.s_hi;
    const int ti_T    = sh.s_ti * T;
    const int pf_tot  = T * 16;

    float  w0_a0 = 0.0f, w0_a1 = 0.0f, w0_a2 = 0.0f;
    float  w1_acc0 = 0.0f;
    double df_lo = 0.0, df_hi = 0.0;
    double pf_acc0 = 0.0;

    const int stride_e = 32 * k11_split;
    for (int base = lo + split_idx * 32; base < hi; base += stride_e) {
        int tile_n = hi - base;
        if (tile_n > 32) tile_n = 32;

        /* ALL 8 warps (256T): 32 edges x 8 ch/edge */
        if ((warp_id << 2) < tile_n) {
            const int p = base + e_slot;
            const bool in_rng = (p < hi);
            const int64_t ep    = static_cast<int64_t>(sh.s_fid) * emax + p;
            const int64_t jslot = static_cast<int64_t>(sh.s_b)   * emax + p;
            const int sw_prod   = k11_swiz_mask(e_slot);
            const float env     = in_rng ? desc_ptr<const gfloat*>(desc, TD_ENV)[ep] : 0.0f;
            const bool valid    = in_rng && (env > 0.0f);

            float dot_r, g_rad1_v, tg_rad_v;
            {
                int j_local = valid ? desc_ptr<const gint32*>(desc, TD_SRC)[ep] : 0;
                int pid     = valid ? desc_ptr<const gint32*>(desc, TD_PID)[ep] : 0;
                if (ch == 0) {
                    sh.u.tl.tj[e_slot] = valid ? (pid - ti_T) : -1;
                }
                fvec4 ui    = valid ? reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR))[ep] : zero_v4();
                float ux    = ui.x, uy = ui.y, uz = ui.z;
                float inv_r = valid ? ui.w : 1.0f;
                float denv  = valid ? desc_ptr<const gfloat*>(desc, TD_DENV)[ep] : 0.0f;

                fvec4 gfj = valid ? reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF))[atom_base + j_local] : zero_v4();
                float drx = valid ? (sh.s_gfi_x - gfj.x) : 0.0f;
                float dry = valid ? (sh.s_gfi_y - gfj.y) : 0.0f;
                float drz = valid ? (sh.s_gfi_z - gfj.z) : 0.0f;
                dot_r = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
                float dot_env = denv * dot_r;
                float dux = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
                float duy = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
                float duz = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;

                float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
                float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
                float ha1_c = 0.0f, hatg_c = 0.0f, hadu_c = 0.0f;
                #pragma unroll 1
                for (int l = 0; l < 8; ++l) {
                    float bl  = shfl_8(B_l, l);
                    float dbl = shfl_8(dB_l, l);
                    if (ch < 4) {
                        ha1_c  = fmaf(bl,  sh.s_gang[l][ch],  ha1_c);
                        hatg_c = fmaf(bl,  sh.s_tgang[l][ch], hatg_c);
                        hadu_c = fmaf(dbl, sh.s_gang[l][ch],  hadu_c);
                    }
                }
                float g_phi1 = valid ? (sh.s_gr0[ch] + env * ha1_c) : 0.0f;
                float tg_phi = valid ? (sh.s_tgr0[ch] + env * hatg_c + dot_env * ha1_c + env * hadu_c) : 0.0f;
                sh.u.tl.pf_e[e_slot][(8 + ch) ^ sw_prod] = valid ? (tg_phi * env + g_phi1 * dot_env) : 0.0f;

                fvec2 jet = valid ? reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET))[jslot * 8 + ch] : zero_v2();
                float rad     = jet.x;
                float dot_rad = jet.y * dot_r;
                sh.u.tl.pf_e[e_slot][ch ^ sw_prod] = valid ? (tg_phi * (env * rad) + g_phi1 * (dot_env * rad + env * dot_rad)) : 0.0f;

                float gam = valid ? sh.s_pf_gam[pid][ch] : 0.0f;
                g_rad1_v = valid ? ((env * gam) * g_phi1) : 0.0f;
                tg_rad_v = valid ? (gam * (env * tg_phi + dot_env * g_phi1)) : 0.0f;
                sh.u.tl.grad1[e_slot][ch] = g_rad1_v;
                sh.u.tl.tgrad[e_slot][ch] = tg_rad_v;
            }

            /* Stage 2a: Reordered rad_w1_trans_dual_8 FIRST (kills g_rad1_v/tg_rad_v!) */
            float gh1_0, gh1_1, gh1_2, tgh_0, tgh_1, tgh_2;
            rad_w1_trans_dual_8(g_rad1_v, tg_rad_v, ch, sh.s_w1, gh1_0, gh1_1, gh1_2, tgh_0, tgh_1, tgh_2);

            /* Stage 2b: 0-sincosf Bessel + Fused 3-ch rad_l1_pre_dual_8 */
            float g0, g1, g2, v0, v1, v2, dg0, dg1, dg2, dv0, dv1, dv2;
            {
                float r = valid ? desc_ptr<const gfloat*>(desc, TD_R)[ep] : 1.0f;
                const gvec2* sc_v2 = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_V5_SC_CACHE));
                fvec2 sc0 = valid ? sc_v2[jslot * 16 + ch]     : zero_v2();
                fvec2 sc1 = valid ? sc_v2[jslot * 16 + 8 + ch] : zero_v2();
                float r0, dr0, r1, dr1;
                v5_bessel_from_sc(r, sh.s_freq[ch],     sc0.x, sc0.y, valid, r0, dr0);
                v5_bessel_from_sc(r, sh.s_freq[ch + 8], sc1.x, sc1.y, valid, r1, dr1);
                float drbf0 = dr0 * dot_r;
                float drbf1 = dr1 * dot_r;
                sh.u.tl.rbf[e_slot][ch ^ sw_prod]        = r0;
                sh.u.tl.rbf[e_slot][(ch + 8) ^ sw_prod]  = r1;
                sh.u.tl.drbf[e_slot][ch ^ sw_prod]       = drbf0;
                sh.u.tl.drbf[e_slot][(ch + 8) ^ sw_prod] = drbf1;
                rad_l1_pre_dual_8(r0, r1, drbf0, drbf1, ch, sh.s_w1p, g0, g1, g2, v0, v1, v2, dg0, dg1, dg2, dv0, dv1, dv2);
            }

            /* Stage 3: Per-channel silu_d012 + LDS stores + incremental rad_w0_trans_ch_8 */
            float gr0 = 0.0f, gr1 = 0.0f, tgr0 = 0.0f, tgr1 = 0.0f;
            auto do_ch = [&](int m, float gm, float vm, float dgm, float dvm, float gh1_m, float tgh_m) {
                float p0, p1, p2;
                silu_d012(gm, p0, p1, p2);
                float hm  = p0 * vm;
                float dhm = fmaf(p1 * vm, dgm, p0 * dvm);
                sh.u.tl.hid[e_slot][ch + m * 8]  = valid ? hm  : 0.0f;
                sh.u.tl.dhid[e_slot][ch + m * 8] = valid ? dhm : 0.0f;
                float gv1_m = valid ? (gh1_m * p0) : 0.0f;
                float gg1_m = valid ? (gh1_m * vm * p1) : 0.0f;
                float tgv_m = valid ? (tgh_m * p0 + gh1_m * p1 * dgm) : 0.0f;
                float tgg_m = valid ? (tgh_m * vm * p1 + gh1_m * (p2 * vm * dgm + p1 * dvm)) : 0.0f;
                sh.u.tl.gz1[e_slot][(ch + m * 8) ^ sw_prod]      = gg1_m;
                sh.u.tl.gz1[e_slot][(24 + ch + m * 8) ^ sw_prod] = gv1_m;
                sh.u.tl.tgz[e_slot][(ch + m * 8) ^ sw_prod]      = tgg_m;
                sh.u.tl.tgz[e_slot][(24 + ch + m * 8) ^ sw_prod] = tgv_m;
                rad_w0_trans_ch_8(m, gg1_m, gv1_m, tgg_m, tgv_m, ch, sh.s_w1p, gr0, gr1, tgr0, tgr1);
            };
            do_ch(0, g0, v0, dg0, dv0, gh1_0, tgh_0);
            do_ch(1, g1, v1, dg1, dv1, gh1_1, tgh_1);
            do_ch(2, g2, v2, dg2, dv2, gh1_2, tgh_2);

            if (valid) {
                const gvec2* sc_v2 = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_V5_SC_CACHE));
                fvec2 sc0 = sc_v2[jslot * 16 + ch];
                fvec2 sc1 = sc_v2[jslot * 16 + 8 + ch];
                double dr64 = static_cast<double>(dot_r);
                df_lo += static_cast<double>(tgr0) * static_cast<double>(sc0.y)
                       - static_cast<double>(gr0)  * (static_cast<double>(sh.s_freq[ch])     * static_cast<double>(sc0.x) * dr64);
                df_hi += static_cast<double>(tgr1) * static_cast<double>(sc1.y)
                       - static_cast<double>(gr1)  * (static_cast<double>(sh.s_freq[ch + 8]) * static_cast<double>(sc1.x) * dr64);
            }
        }
        __syncthreads();

        /* Stage 4 (ALL 256T active): W0 (3 accs/th) + W1 (192T) || PF (64T) */
        {
            const int w0_r  = tid >> 4;
            const int w0_c0 = tid & 15;
            const int w0_c1 = w0_c0 + 16;
            const int w0_c2 = w0_c0 + 32;
            #pragma unroll 4
            for (int es = 0; es < tile_n; ++es) {
                int sw    = k11_swiz_mask(es);
                float ra  = sh.u.tl.rbf[es][w0_r ^ sw];
                float dra = sh.u.tl.drbf[es][w0_r ^ sw];
                w0_a0 = fmaf(ra, sh.u.tl.tgz[es][w0_c0 ^ sw], fmaf(dra, sh.u.tl.gz1[es][w0_c0 ^ sw], w0_a0));
                w0_a1 = fmaf(ra, sh.u.tl.tgz[es][w0_c1 ^ sw], fmaf(dra, sh.u.tl.gz1[es][w0_c1 ^ sw], w0_a1));
                w0_a2 = fmaf(ra, sh.u.tl.tgz[es][w0_c2 ^ sw], fmaf(dra, sh.u.tl.gz1[es][w0_c2 ^ sw], w0_a2));
            }
            if (tid < 192) {
                const int w1_r = tid >> 3;
                const int w1_c = tid & 7;
                #pragma unroll 4
                for (int es = 0; es < tile_n; ++es) {
                    w1_acc0 = fmaf(sh.u.tl.hid[es][w1_r], sh.u.tl.tgrad[es][w1_c],
                                   fmaf(sh.u.tl.dhid[es][w1_r], sh.u.tl.grad1[es][w1_c], w1_acc0));
                }
            } else {
                const int pf_slot = tid - 192;
                if (pf_slot < pf_tot) {
                    const int pf_t = pf_slot >> 4;
                    const int pf_c = pf_slot & 15;
                    if (T == 1) {
                        #pragma unroll 4
                        for (int es = 0; es < tile_n; ++es) {
                            pf_acc0 += static_cast<double>(sh.u.tl.pf_e[es][pf_c ^ k11_swiz_mask(es)]);
                        }
                    } else {
                        #pragma unroll 4
                        for (int es = 0; es < tile_n; ++es) {
                            pf_acc0 += (sh.u.tl.tj[es] == pf_t)
                                ? static_cast<double>(sh.u.tl.pf_e[es][pf_c ^ k11_swiz_mask(es)])
                                : 0.0;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Fold register FP64 dfreqs across all 8 warps -> overlaid sh.u.s_df_warp[8][16] */
    df_lo += shfl_xor_f64(df_lo, 8); df_lo += shfl_xor_f64(df_lo, 16);
    df_hi += shfl_xor_f64(df_hi, 8); df_hi += shfl_xor_f64(df_hi, 16);
    if (lane < 8) {
        sh.u.s_df_warp[warp_id][lane]     = df_lo;
        sh.u.s_df_warp[warp_id][8 + lane] = df_hi;
    }

    gfloat* pr = desc_ptr<gfloat*>(desc, TD_PARTIAL_RAD) + static_cast<int64_t>(row_out) * 992;
    {
        const int w0_r  = tid >> 4;
        const int w0_c0 = tid & 15;
        pr[32 + w0_r * 48 + w0_c0]      = w0_a0;
        pr[32 + w0_r * 48 + w0_c0 + 16] = w0_a1;
        pr[32 + w0_r * 48 + w0_c0 + 32] = w0_a2;
        if (tid < 192) {
            pr[800 + (tid >> 3) * 8 + (tid & 7)] = w1_acc0;
        } else {
            const int pf_slot = tid - 192;
            if (pf_slot < pf_tot) {
                desc_ptr<gdouble*>(desc, TD_PARTIAL_PF)[static_cast<int64_t>(row_out) * pf_tot + pf_slot] = pf_acc0;
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        double df_tot = ((sh.u.s_df_warp[0][tid] + sh.u.s_df_warp[1][tid]) + (sh.u.s_df_warp[2][tid] + sh.u.s_df_warp[3][tid]))
                      + ((sh.u.s_df_warp[4][tid] + sh.u.s_df_warp[5][tid]) + (sh.u.s_df_warp[6][tid] + sh.u.s_df_warp[7][tid]));
        reinterpret_cast<gdouble*>(pr)[tid] = df_tot;
    }
}

/* Atom-edge setup + dispatch wrapper for 256T TILE=32 F3b4_mix_atom & F3b45_small */
__device__ __forceinline__ void v5_f3b_atom_cta_256_t32(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode,
    int k11_split, int shift_s, int split_mask, int row_out, int tid,
    V5F3bAtomSh32& sh
) {
    (void)B;
    const int idx       = row_out >> shift_s;
    const int split_idx = row_out & split_mask;
    if (idx >= N) return;

    const int b         = idx / nat;
    const int a         = idx - b * nat;
    const int atom_base = b * nat;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;
    const int eff_bank  = v5_active_bank_from_snap(desc, mode);
    const gfloat* flat_p    = pb_flat_p(desc, eff_bank);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);

    if (tid == 0) {
        int fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        int nt  = is_merged ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f) : nat;
        int skip_a = (is_merged && a >= nt) ? 1 : 0;
        sh.s_b = b;
        sh.s_fid = fid;
        sh.s_skip_atom = skip_a;
        sh.s_lo = 0;
        sh.s_hi = 0;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            sh.s_lo = rp[roff];
            sh.s_hi = rp[roff + 1];
            sh.s_ti = desc_ptr<const gint32*>(desc, TD_B_ATYPE)[idx];
            fvec4 gfi = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF))[idx];
            sh.s_gfi_x = gfi.x; sh.s_gfi_y = gfi.y; sh.s_gfi_z = gfi.z;
        }
    }
    load_radial_weights_lds_ge192(flat_p, cfg, sh.s_freq, sh.s_w1p, sh.s_w1, tid);
    {
        const gfloat* pf_c = pb_pf_cache(desc, eff_bank);
        const int p_tot8 = T * T * 8;
        if (tid < p_tot8) {
            sh.s_pf_gam[tid >> 3][tid & 7] = pf_c[static_cast<int64_t>(tid >> 3) * 192 + (tid & 7)];
        }
    }
    if (tid < 32) {
        const gfloat* gr = desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx) * 48;
        const gfloat* tg = desc_ptr<const gfloat*>(desc, TD_TG_RED) + static_cast<int64_t>(idx) * 40;
        sh.s_gang[tid >> 2][tid & 3]  = gr[tid];
        sh.s_tgang[tid >> 2][tid & 3] = tg[8 + tid];
    } else if (tid < 40) {
        int c = tid - 32;
        sh.s_gr0[c]  = desc_ptr<const gfloat*>(desc, TD_G_RED)[static_cast<int64_t>(idx) * 48 + 32 + c];
        sh.s_tgr0[c] = desc_ptr<const gfloat*>(desc, TD_TG_RED)[static_cast<int64_t>(idx) * 40 + c];
    }
    __syncthreads();

    if (sh.s_skip_atom || (sh.s_lo + split_idx * 32 >= sh.s_hi)) {
        gvec4* pr_v4 = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RAD) + static_cast<int64_t>(row_out) * 992);
        fvec4 z4 = zero_v4();
        if (tid < 248) pr_v4[tid] = z4;
        const int pf_tot = T * 16;
        if (tid < pf_tot) {
            desc_ptr<gdouble*>(desc, TD_PARTIAL_PF)[static_cast<int64_t>(row_out) * pf_tot + tid] = 0.0;
        }
        return;
    }

    edge_bwd2_sc_256_t32(desc, atom_base, emax, T, k11_split, split_idx, row_out, sh, tid);
}

/* High-Occupancy 128T TILE=16 ALL-4-WARPS-ACTIVE 0-sincosf Edge Bwd2 Core (occ=8 = 448 CTAs!) */
__device__ __forceinline__ void edge_bwd2_sc_128_t16(
    const uint64_t* __restrict__ desc,
    int atom_base, int emax, int T,
    int k11_split, int split_idx, int row_out,
    V5F3bAtomSh16& sh, int tid
) {
    const int warp_id = tid >> 5;  /* 0..3 */
    const int lane    = tid & 31;
    const int e_slot  = tid >> 3;  /* 0..15 */
    const int ch      = tid & 7;   /* 0..7 */
    const int lo      = sh.s_lo;
    const int hi      = sh.s_hi;
    const int ti_T    = sh.s_ti * T;
    const int pf_tot  = T * 16;

    float  w0_a0 = 0.0f, w0_a1 = 0.0f, w0_a2 = 0.0f;
    float  w0_a3 = 0.0f, w0_a4 = 0.0f, w0_a5 = 0.0f;
    float  w1_acc0 = 0.0f, w1_acc1 = 0.0f, w1_acc2 = 0.0f;
    double df_lo = 0.0, df_hi = 0.0;
    double pf_acc0 = 0.0;

    const int stride_e = 16 * k11_split;
    for (int base = lo + split_idx * 16; base < hi; base += stride_e) {
        int tile_n = hi - base;
        if (tile_n > 16) tile_n = 16;

        /* ALL 4 warps (128T): 16 edges x 8 ch/edge — 100% threads active! */
        if ((warp_id << 2) < tile_n) {
            const int p = base + e_slot;
            const bool in_rng = (p < hi);
            const int64_t ep    = static_cast<int64_t>(sh.s_fid) * emax + p;
            const int64_t jslot = static_cast<int64_t>(sh.s_b)   * emax + p;
            const int sw_prod   = k11_swiz_mask(e_slot);
            const float env     = in_rng ? desc_ptr<const gfloat*>(desc, TD_ENV)[ep] : 0.0f;
            const bool valid    = in_rng && (env > 0.0f);

            float dot_r, g_rad1_v, tg_rad_v;
            {
                int j_local = valid ? desc_ptr<const gint32*>(desc, TD_SRC)[ep] : 0;
                int pid     = valid ? desc_ptr<const gint32*>(desc, TD_PID)[ep] : 0;
                if (ch == 0) {
                    sh.u.tl.tj[e_slot] = valid ? (pid - ti_T) : -1;
                }
                fvec4 ui    = valid ? reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_U_INVR))[ep] : zero_v4();
                float ux    = ui.x, uy = ui.y, uz = ui.z;
                float inv_r = valid ? ui.w : 1.0f;
                float denv  = valid ? desc_ptr<const gfloat*>(desc, TD_DENV)[ep] : 0.0f;

                fvec4 gfj = valid ? reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF))[atom_base + j_local] : zero_v4();
                float drx = valid ? (sh.s_gfi_x - gfj.x) : 0.0f;
                float dry = valid ? (sh.s_gfi_y - gfj.y) : 0.0f;
                float drz = valid ? (sh.s_gfi_z - gfj.z) : 0.0f;
                dot_r = valid ? (ux * drx + uy * dry + uz * drz) : 0.0f;
                float dot_env = denv * dot_r;
                float dux = valid ? ((drx - dot_r * ux) * inv_r) : 0.0f;
                float duy = valid ? ((dry - dot_r * uy) * inv_r) : 0.0f;
                float duz = valid ? ((drz - dot_r * uz) * inv_r) : 0.0f;

                float B_l  = valid ? harmonic_lane(ch, ux, uy, uz) : 0.0f;
                float dB_l = valid ? d_harmonic_lane(ch, ux, uy, uz, dux, duy, duz) : 0.0f;
                float ha1_c = 0.0f, hatg_c = 0.0f, hadu_c = 0.0f;
                #pragma unroll 1
                for (int l = 0; l < 8; ++l) {
                    float bl  = shfl_8(B_l, l);
                    float dbl = shfl_8(dB_l, l);
                    if (ch < 4) {
                        ha1_c  = fmaf(bl,  sh.s_gang[l][ch],  ha1_c);
                        hatg_c = fmaf(bl,  sh.s_tgang[l][ch], hatg_c);
                        hadu_c = fmaf(dbl, sh.s_gang[l][ch],  hadu_c);
                    }
                }
                float g_phi1 = valid ? (sh.s_gr0[ch] + env * ha1_c) : 0.0f;
                float tg_phi = valid ? (sh.s_tgr0[ch] + env * hatg_c + dot_env * ha1_c + env * hadu_c) : 0.0f;
                sh.u.tl.pf_e[e_slot][(8 + ch) ^ sw_prod] = valid ? (tg_phi * env + g_phi1 * dot_env) : 0.0f;

                fvec2 jet = valid ? reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_EDGE_JET))[jslot * 8 + ch] : zero_v2();
                float rad     = jet.x;
                float dot_rad = jet.y * dot_r;
                sh.u.tl.pf_e[e_slot][ch ^ sw_prod] = valid ? (tg_phi * (env * rad) + g_phi1 * (dot_env * rad + env * dot_rad)) : 0.0f;

                float gam = valid ? sh.s_pf_gam[pid][ch] : 0.0f;
                g_rad1_v = valid ? ((env * gam) * g_phi1) : 0.0f;
                tg_rad_v = valid ? (gam * (env * tg_phi + dot_env * g_phi1)) : 0.0f;
                sh.u.tl.grad1[e_slot][ch] = g_rad1_v;
                sh.u.tl.tgrad[e_slot][ch] = tg_rad_v;
            }

            float gh1_0, gh1_1, gh1_2, tgh_0, tgh_1, tgh_2;
            rad_w1_trans_dual_8(g_rad1_v, tg_rad_v, ch, sh.s_w1, gh1_0, gh1_1, gh1_2, tgh_0, tgh_1, tgh_2);

            float g0, g1, g2, v0, v1, v2, dg0, dg1, dg2, dv0, dv1, dv2;
            {
                float r = valid ? desc_ptr<const gfloat*>(desc, TD_R)[ep] : 1.0f;
                const gvec2* sc_v2 = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_V5_SC_CACHE));
                fvec2 sc0 = valid ? sc_v2[jslot * 16 + ch]     : zero_v2();
                fvec2 sc1 = valid ? sc_v2[jslot * 16 + 8 + ch] : zero_v2();
                float r0, dr0, r1, dr1;
                v5_bessel_from_sc(r, sh.s_freq[ch],     sc0.x, sc0.y, valid, r0, dr0);
                v5_bessel_from_sc(r, sh.s_freq[ch + 8], sc1.x, sc1.y, valid, r1, dr1);
                float drbf0 = dr0 * dot_r;
                float drbf1 = dr1 * dot_r;
                sh.u.tl.rbf[e_slot][ch ^ sw_prod]        = r0;
                sh.u.tl.rbf[e_slot][(ch + 8) ^ sw_prod]  = r1;
                sh.u.tl.drbf[e_slot][ch ^ sw_prod]       = drbf0;
                sh.u.tl.drbf[e_slot][(ch + 8) ^ sw_prod] = drbf1;
                rad_l1_pre_dual_8(r0, r1, drbf0, drbf1, ch, sh.s_w1p, g0, g1, g2, v0, v1, v2, dg0, dg1, dg2, dv0, dv1, dv2);
            }

            float gr0 = 0.0f, gr1 = 0.0f, tgr0 = 0.0f, tgr1 = 0.0f;
            auto do_ch = [&](int m, float gm, float vm, float dgm, float dvm, float gh1_m, float tgh_m) {
                float p0, p1, p2;
                silu_d012(gm, p0, p1, p2);
                float hm  = p0 * vm;
                float dhm = fmaf(p1 * vm, dgm, p0 * dvm);
                sh.u.tl.hid[e_slot][ch + m * 8]  = valid ? hm  : 0.0f;
                sh.u.tl.dhid[e_slot][ch + m * 8] = valid ? dhm : 0.0f;
                float gv1_m = valid ? (gh1_m * p0) : 0.0f;
                float gg1_m = valid ? (gh1_m * vm * p1) : 0.0f;
                float tgv_m = valid ? (tgh_m * p0 + gh1_m * p1 * dgm) : 0.0f;
                float tgg_m = valid ? (tgh_m * vm * p1 + gh1_m * (p2 * vm * dgm + p1 * dvm)) : 0.0f;
                sh.u.tl.gz1[e_slot][(ch + m * 8) ^ sw_prod]      = gg1_m;
                sh.u.tl.gz1[e_slot][(24 + ch + m * 8) ^ sw_prod] = gv1_m;
                sh.u.tl.tgz[e_slot][(ch + m * 8) ^ sw_prod]      = tgg_m;
                sh.u.tl.tgz[e_slot][(24 + ch + m * 8) ^ sw_prod] = tgv_m;
                rad_w0_trans_ch_8(m, gg1_m, gv1_m, tgg_m, tgv_m, ch, sh.s_w1p, gr0, gr1, tgr0, tgr1);
            };
            do_ch(0, g0, v0, dg0, dv0, gh1_0, tgh_0);
            do_ch(1, g1, v1, dg1, dv1, gh1_1, tgh_1);
            do_ch(2, g2, v2, dg2, dv2, gh1_2, tgh_2);

            if (valid) {
                const gvec2* sc_v2 = reinterpret_cast<const gvec2*>(desc_ptr<const gfloat*>(desc, TD_V5_SC_CACHE));
                fvec2 sc0 = sc_v2[jslot * 16 + ch];
                fvec2 sc1 = sc_v2[jslot * 16 + 8 + ch];
                double dr64 = static_cast<double>(dot_r);
                df_lo += static_cast<double>(tgr0) * static_cast<double>(sc0.y)
                       - static_cast<double>(gr0)  * (static_cast<double>(sh.s_freq[ch])     * static_cast<double>(sc0.x) * dr64);
                df_hi += static_cast<double>(tgr1) * static_cast<double>(sc1.y)
                       - static_cast<double>(gr1)  * (static_cast<double>(sh.s_freq[ch + 8]) * static_cast<double>(sc1.x) * dr64);
            }
        }
        __syncthreads();

        /* Stage 4 (ALL 128T active): W0 (6 accs/th) + W1 (64T x 3) || PF (64T x 1) */
        {
            const int w0_r0 = tid >> 4;
            const int w0_r1 = w0_r0 + 8;
            const int w0_c0 = tid & 15;
            const int w0_c1 = w0_c0 + 16;
            const int w0_c2 = w0_c0 + 32;
            #pragma unroll 4
            for (int es = 0; es < tile_n; ++es) {
                int sw    = k11_swiz_mask(es);
                float ra  = sh.u.tl.rbf[es][w0_r0 ^ sw],  rb  = sh.u.tl.rbf[es][w0_r1 ^ sw];
                float dra = sh.u.tl.drbf[es][w0_r0 ^ sw], drb = sh.u.tl.drbf[es][w0_r1 ^ sw];
                float t0  = sh.u.tl.tgz[es][w0_c0 ^ sw],  t1  = sh.u.tl.tgz[es][w0_c1 ^ sw],  t2 = sh.u.tl.tgz[es][w0_c2 ^ sw];
                float g0  = sh.u.tl.gz1[es][w0_c0 ^ sw],  g1  = sh.u.tl.gz1[es][w0_c1 ^ sw],  g2 = sh.u.tl.gz1[es][w0_c2 ^ sw];
                w0_a0 = fmaf(ra,  t0, fmaf(dra, g0, w0_a0));
                w0_a1 = fmaf(ra,  t1, fmaf(dra, g1, w0_a1));
                w0_a2 = fmaf(ra,  t2, fmaf(dra, g2, w0_a2));
                w0_a3 = fmaf(rb,  t0, fmaf(drb, g0, w0_a3));
                w0_a4 = fmaf(rb,  t1, fmaf(drb, g1, w0_a4));
                w0_a5 = fmaf(rb,  t2, fmaf(drb, g2, w0_a5));
            }
            if (tid < 64) {
                const int w1_r0 = tid >> 3;
                const int w1_r1 = w1_r0 + 8;
                const int w1_r2 = w1_r0 + 16;
                const int w1_c  = tid & 7;
                #pragma unroll 4
                for (int es = 0; es < tile_n; ++es) {
                    float tg = sh.u.tl.tgrad[es][w1_c];
                    float g1 = sh.u.tl.grad1[es][w1_c];
                    w1_acc0 = fmaf(sh.u.tl.hid[es][w1_r0], tg, fmaf(sh.u.tl.dhid[es][w1_r0], g1, w1_acc0));
                    w1_acc1 = fmaf(sh.u.tl.hid[es][w1_r1], tg, fmaf(sh.u.tl.dhid[es][w1_r1], g1, w1_acc1));
                    w1_acc2 = fmaf(sh.u.tl.hid[es][w1_r2], tg, fmaf(sh.u.tl.dhid[es][w1_r2], g1, w1_acc2));
                }
            } else {
                const int pf_slot = tid - 64;
                if (pf_slot < pf_tot) {
                    const int pf_t = pf_slot >> 4;
                    const int pf_c = pf_slot & 15;
                    if (T == 1) {
                        #pragma unroll 4
                        for (int es = 0; es < tile_n; ++es) {
                            pf_acc0 += static_cast<double>(sh.u.tl.pf_e[es][pf_c ^ k11_swiz_mask(es)]);
                        }
                    } else {
                        #pragma unroll 4
                        for (int es = 0; es < tile_n; ++es) {
                            pf_acc0 += (sh.u.tl.tj[es] == pf_t)
                                ? static_cast<double>(sh.u.tl.pf_e[es][pf_c ^ k11_swiz_mask(es)])
                                : 0.0;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    df_lo += shfl_xor_f64(df_lo, 8); df_lo += shfl_xor_f64(df_lo, 16);
    df_hi += shfl_xor_f64(df_hi, 8); df_hi += shfl_xor_f64(df_hi, 16);
    if (lane < 8) {
        sh.u.s_df_warp[warp_id][lane]     = df_lo;
        sh.u.s_df_warp[warp_id][8 + lane] = df_hi;
    }

    gfloat* pr = desc_ptr<gfloat*>(desc, TD_PARTIAL_RAD) + static_cast<int64_t>(row_out) * 992;
    {
        const int w0_r0 = tid >> 4;
        const int w0_r1 = w0_r0 + 8;
        const int w0_c0 = tid & 15;
        pr[32 + w0_r0 * 48 + w0_c0]      = w0_a0;
        pr[32 + w0_r0 * 48 + w0_c0 + 16] = w0_a1;
        pr[32 + w0_r0 * 48 + w0_c0 + 32] = w0_a2;
        pr[32 + w0_r1 * 48 + w0_c0]      = w0_a3;
        pr[32 + w0_r1 * 48 + w0_c0 + 16] = w0_a4;
        pr[32 + w0_r1 * 48 + w0_c0 + 32] = w0_a5;
        if (tid < 64) {
            const int w1_r0 = tid >> 3;
            const int w1_c  = tid & 7;
            pr[800 + (w1_r0 + 0)  * 8 + w1_c] = w1_acc0;
            pr[800 + (w1_r0 + 8)  * 8 + w1_c] = w1_acc1;
            pr[800 + (w1_r0 + 16) * 8 + w1_c] = w1_acc2;
        } else {
            const int pf_slot = tid - 64;
            if (pf_slot < pf_tot) {
                desc_ptr<gdouble*>(desc, TD_PARTIAL_PF)[static_cast<int64_t>(row_out) * pf_tot + pf_slot] = pf_acc0;
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        double df_tot = (sh.u.s_df_warp[0][tid] + sh.u.s_df_warp[1][tid])
                      + (sh.u.s_df_warp[2][tid] + sh.u.s_df_warp[3][tid]);
        reinterpret_cast<gdouble*>(pr)[tid] = df_tot;
    }
}

/* Atom-edge setup + dispatch wrapper for 128T TILE=16 F3b4_mix_atom_128 */
__device__ __forceinline__ void v5_f3b_atom_cta_128_t16(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode,
    int k11_split, int shift_s, int split_mask, int row_out, int tid,
    V5F3bAtomSh16& sh
) {
    (void)B;
    const int idx       = row_out >> shift_s;
    const int split_idx = row_out & split_mask;
    if (idx >= N) return;

    const int b         = idx / nat;
    const int a         = idx - b * nat;
    const int atom_base = b * nat;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;
    const int eff_bank  = v5_active_bank_from_snap(desc, mode);
    const gfloat* flat_p    = pb_flat_p(desc, eff_bank);
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);

    if (tid == 0) {
        int fid = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[b];
        int nt  = is_merged ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f) : nat;
        int skip_a = (is_merged && a >= nt) ? 1 : 0;
        sh.s_b = b;
        sh.s_fid = fid;
        sh.s_skip_atom = skip_a;
        sh.s_lo = 0;
        sh.s_hi = 0;
        if (!skip_a) {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            sh.s_lo = rp[roff];
            sh.s_hi = rp[roff + 1];
            sh.s_ti = desc_ptr<const gint32*>(desc, TD_B_ATYPE)[idx];
            fvec4 gfi = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_GF))[idx];
            sh.s_gfi_x = gfi.x; sh.s_gfi_y = gfi.y; sh.s_gfi_z = gfi.z;
        }
    }
    load_radial_weights_lds_128(flat_p, cfg, sh.s_freq, sh.s_w1p, sh.s_w1, tid);
    {
        const gfloat* pf_c = pb_pf_cache(desc, eff_bank);
        const int p_tot8 = T * T * 8;
        if (tid < p_tot8) {
            sh.s_pf_gam[tid >> 3][tid & 7] = pf_c[static_cast<int64_t>(tid >> 3) * 192 + (tid & 7)];
        }
    }
    if (tid < 32) {
        const gfloat* gr = desc_ptr<const gfloat*>(desc, TD_G_RED)  + static_cast<int64_t>(idx) * 48;
        const gfloat* tg = desc_ptr<const gfloat*>(desc, TD_TG_RED) + static_cast<int64_t>(idx) * 40;
        sh.s_gang[tid >> 2][tid & 3]  = gr[tid];
        sh.s_tgang[tid >> 2][tid & 3] = tg[8 + tid];
    } else if (tid < 40) {
        int c = tid - 32;
        sh.s_gr0[c]  = desc_ptr<const gfloat*>(desc, TD_G_RED)[static_cast<int64_t>(idx) * 48 + 32 + c];
        sh.s_tgr0[c] = desc_ptr<const gfloat*>(desc, TD_TG_RED)[static_cast<int64_t>(idx) * 40 + c];
    }
    __syncthreads();

    if (sh.s_skip_atom || (sh.s_lo + split_idx * 16 >= sh.s_hi)) {
        gvec4* pr_v4 = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PARTIAL_RAD) + static_cast<int64_t>(row_out) * 992);
        fvec4 z4 = zero_v4();
        for (int q = tid; q < 248; q += 128) pr_v4[q] = z4;
        const int pf_tot = T * 16;
        if (tid < pf_tot) {
            desc_ptr<gdouble*>(desc, TD_PARTIAL_PF)[static_cast<int64_t>(row_out) * pf_tot + tid] = 0.0;
        }
        return;
    }

    edge_bwd2_sc_128_t16(desc, atom_base, emax, T, k11_split, split_idx, row_out, sh, tid);
}

/* Shared 35-CTA x 256T Rad/PF/TE reduction (reused by F4_rad_pf_atom, F45_bar, F3b45_small!) */
template <bool COHERENT_PARTIALS>
__device__ __forceinline__ void v5_f4_rad_pf_atom_cta(
    const uint64_t* __restrict__ desc,
    int N, int nat, int B, int T, int mode, int k11_split, int bid, int tid,
    V5F4RadPfAtomSh& sh
) {
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    gfloat* flat_g          = desc_ptr<gfloat*>(desc, TD_FLAT_G);
    gTrainGradStats* stats  = desc_ptr<gTrainGradStats*>(desc, TD_GRAD_STATS);
    const int shift_s       = decode_k11_shift(k11_split);
    const int split_mask    = k11_split - 1;
    const bool is_merged    = (mode & TR_MODE_IS_MERGED) != 0;
    const int eff_bank      = v5_active_bank_from_snap(desc, mode);

    if (tid == 0) {
        v5_load_true_atoms(desc, N, nat, B, is_merged, sh.s_b_nacc, sh.s_tot_true);
    }
    __syncthreads();

    const int n_eff      = sh.s_tot_true;
    const int n_rad_rows = n_eff * k11_split;
    const bool dense_map = (!is_merged || B == 1);

    auto ld_prad_f64 = [&](int64_t rr, int c_loc) -> double {
        if constexpr (COHERENT_PARTIALS) {
            return reinterpret_cast<const volatile double*>(
                desc_ptr<const float*>(desc, TD_PARTIAL_RAD) + rr * 992
            )[c_loc];
        } else {
            return reinterpret_cast<const gdouble*>(desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD) + rr * 992)[c_loc];
        }
    };
    auto ld_prad_f32 = [&](int64_t rr, int col_f) -> float {
        if constexpr (COHERENT_PARTIALS) {
            return reinterpret_cast<const volatile float*>(desc_ptr<const float*>(desc, TD_PARTIAL_RAD))[rr * 992 + col_f];
        } else {
            return desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD)[rr * 992 + col_f];
        }
    };
    auto ld_ppf_f64 = [&](int64_t idx64) -> double {
        if constexpr (COHERENT_PARTIALS) {
            return reinterpret_cast<const volatile double*>(desc_ptr<const double*>(desc, TD_PARTIAL_PF))[idx64];
        } else {
            return desc_ptr<const gdouble*>(desc, TD_PARTIAL_PF)[idx64];
        }
    };

    /* bid == 0 -> stats[37]: 16 FP64 freqs */
    if (bid == 0) {
        const int kg    = tid >> 4;
        const int c_loc = tid & 15;
        double acc = 0.0;
        for (int r = kg; r < n_rad_rows; r += 16) {
            int64_t rr = dense_map
                ? static_cast<int64_t>(r)
                : ((v5_map_true_atom(r >> shift_s, nat, B, true, sh.s_b_nacc) << shift_s) | (r & split_mask));
            acc += ld_prad_f64(rr, c_loc);
        }
        acc += shfl_xor_f64(acc, 16);
        if ((tid & 16) == 0) sh.u.red[tid >> 5][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 16) {
            double sum = ((sh.u.red[0][tid] + sh.u.red[1][tid]) + (sh.u.red[2][tid] + sh.u.red[3][tid]))
                       + ((sh.u.red[4][tid] + sh.u.red[5][tid]) + (sh.u.red[6][tid] + sh.u.red[7][tid]));
            float gf = static_cast<float>(sum);
            flat_g[cfg->off_freqs + tid] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, 37, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    /* bid 1..30 -> stats[38..67]: 30x32 rad_w0/rad_w1 */
    if (bid < 31) {
        const int rc    = bid - 1;
        const int kg    = tid >> 5;
        const int c_loc = tid & 31;
        const int cc    = rc * 32 + c_loc;
        const int col_f = 32 + cc;
        double acc = 0.0;
        if (dense_map) {
            int r = kg;
            for (; r + 24 < n_rad_rows; r += 32) {
                float v0 = ld_prad_f32(r + 0,  col_f);
                float v1 = ld_prad_f32(r + 8,  col_f);
                float v2 = ld_prad_f32(r + 16, col_f);
                float v3 = ld_prad_f32(r + 24, col_f);
                acc += (static_cast<double>(v0) + static_cast<double>(v1))
                     + (static_cast<double>(v2) + static_cast<double>(v3));
            }
            for (; r < n_rad_rows; r += 8) acc += static_cast<double>(ld_prad_f32(r, col_f));
        } else {
            for (int r = kg; r < n_rad_rows; r += 8) {
                int64_t ka = v5_map_true_atom(r >> shift_s, nat, B, true, sh.s_b_nacc);
                int64_t rr = (ka << shift_s) | (r & split_mask);
                acc += static_cast<double>(ld_prad_f32(rr, col_f));
            }
        }
        sh.u.red[kg][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 32) {
            double sum = ((sh.u.red[0][tid] + sh.u.red[1][tid]) + (sh.u.red[2][tid] + sh.u.red[3][tid]))
                       + ((sh.u.red[4][tid] + sh.u.red[5][tid]) + (sh.u.red[6][tid] + sh.u.red[7][tid]));
            float gf = static_cast<float>(sum);
            int g_off = (cc < 768) ? (cfg->off_rad_w0 + cc) : (cfg->off_rad_w1 + (cc - 768));
            flat_g[g_off] = gf;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, 37 + bid, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    /* bid 31..34 -> stats[68..71]: 4-owner disjoint PairFiLM + TypeEmb */
    const int owner        = bid - 31;
    const int P            = T * T;
    const gfloat* pro      = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
    const gint32* b_atype  = desc_ptr<const gint32*>(desc, TD_B_ATYPE);
    const gfloat* pf_cache = pb_pf_cache(desc, eff_bank);
    const gfloat* flat_p   = pb_flat_p(desc, eff_bank);

    if (T == 1) {
        const int g  = tid >> 4;
        const int ch = tid & 15;
        double a00 = 0.0;
        #pragma unroll 2
        for (int r = g; r < n_rad_rows; r += 16) {
            int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, sh.s_b_nacc);
            int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
            int ar = b_atype[ka];
            double v = ld_ppf_f64(rr * 16 + ch);
            a00 += (ar == 0) ? v : 0.0;
        }
        a00 += shfl_xor_f64(a00, 16);
        if ((tid & 16) == 0) sh.u.e.stage.k.pf_kred[(tid >> 5) * 16 + ch] = a00;
    } else if (T == 2) {
        const int g  = tid >> 4;
        const int ch = tid & 15;
        double a00 = 0.0, a01 = 0.0, a10 = 0.0, a11 = 0.0;
        #pragma unroll 2
        for (int r = g; r < n_rad_rows; r += 16) {
            int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, sh.s_b_nacc);
            int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
            int ar = b_atype[ka];
            int64_t base64 = rr * 32 + ch;
            double v0 = ld_ppf_f64(base64), v1 = ld_ppf_f64(base64 + 16);
            bool m0 = (ar == 0), m1 = (ar == 1);
            a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0;
            a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0;
        }
        a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16);
        a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16);
        if ((tid & 16) == 0) {
            int wb = (tid >> 5) * 4;
            sh.u.e.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
            sh.u.e.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
            sh.u.e.stage.k.pf_kred[(wb + 2) * 16 + ch] = a10;
            sh.u.e.stage.k.pf_kred[(wb + 3) * 16 + ch] = a11;
        }
    } else if (T == 3) {
        const int g  = tid >> 4;
        const int ch = tid & 15;
        double a00 = 0.0, a01 = 0.0, a02 = 0.0;
        double a10 = 0.0, a11 = 0.0, a12 = 0.0;
        double a20 = 0.0, a21 = 0.0, a22 = 0.0;
        #pragma unroll 2
        for (int r = g; r < n_rad_rows; r += 16) {
            int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, sh.s_b_nacc);
            int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
            int ar = b_atype[ka];
            int64_t base64 = rr * 48 + ch;
            double v0 = ld_ppf_f64(base64), v1 = ld_ppf_f64(base64 + 16), v2 = ld_ppf_f64(base64 + 32);
            bool m0 = (ar == 0), m1 = (ar == 1), m2 = (ar == 2);
            a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0; a02 += m0 ? v2 : 0.0;
            a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0; a12 += m1 ? v2 : 0.0;
            a20 += m2 ? v0 : 0.0; a21 += m2 ? v1 : 0.0; a22 += m2 ? v2 : 0.0;
        }
        a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16); a02 += shfl_xor_f64(a02, 16);
        a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16); a12 += shfl_xor_f64(a12, 16);
        a20 += shfl_xor_f64(a20, 16); a21 += shfl_xor_f64(a21, 16); a22 += shfl_xor_f64(a22, 16);
        if ((tid & 16) == 0) {
            int wb = (tid >> 5) * 9;
            sh.u.e.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
            sh.u.e.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
            sh.u.e.stage.k.pf_kred[(wb + 2) * 16 + ch] = a02;
            sh.u.e.stage.k.pf_kred[(wb + 3) * 16 + ch] = a10;
            sh.u.e.stage.k.pf_kred[(wb + 4) * 16 + ch] = a11;
            sh.u.e.stage.k.pf_kred[(wb + 5) * 16 + ch] = a12;
            sh.u.e.stage.k.pf_kred[(wb + 6) * 16 + ch] = a20;
            sh.u.e.stage.k.pf_kred[(wb + 7) * 16 + ch] = a21;
            sh.u.e.stage.k.pf_kred[(wb + 8) * 16 + ch] = a22;
        }
    } else {
        const int g    = tid >> 5;
        const int lane = tid & 31;
        const int b0   = lane >> 4;
        const int b1   = b0 + 2;
        const int ch   = lane & 15;
        double x0 = 0.0, x1 = 0.0, x2 = 0.0, x3 = 0.0;
        double y0 = 0.0, y1 = 0.0, y2 = 0.0, y3 = 0.0;
        #pragma unroll 2
        for (int r = g; r < n_rad_rows; r += 8) {
            int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, sh.s_b_nacc);
            int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
            int ar = b_atype[ka];
            int64_t base64 = rr * 64 + ch;
            double v0 = ld_ppf_f64(base64 + b0 * 16), v1 = ld_ppf_f64(base64 + b1 * 16);
            x0 += (ar == 0) ? v0 : 0.0; y0 += (ar == 0) ? v1 : 0.0;
            x1 += (ar == 1) ? v0 : 0.0; y1 += (ar == 1) ? v1 : 0.0;
            x2 += (ar == 2) ? v0 : 0.0; y2 += (ar == 2) ? v1 : 0.0;
            x3 += (ar == 3) ? v0 : 0.0; y3 += (ar == 3) ? v1 : 0.0;
        }
        int wb = g * 16;
        sh.u.e.stage.k.pf_kred[(wb + 0 * 4 + b0) * 16 + ch] = x0;
        sh.u.e.stage.k.pf_kred[(wb + 1 * 4 + b0) * 16 + ch] = x1;
        sh.u.e.stage.k.pf_kred[(wb + 2 * 4 + b0) * 16 + ch] = x2;
        sh.u.e.stage.k.pf_kred[(wb + 3 * 4 + b0) * 16 + ch] = x3;
        sh.u.e.stage.k.pf_kred[(wb + 0 * 4 + b1) * 16 + ch] = y0;
        sh.u.e.stage.k.pf_kred[(wb + 1 * 4 + b1) * 16 + ch] = y1;
        sh.u.e.stage.k.pf_kred[(wb + 2 * 4 + b1) * 16 + ch] = y2;
        sh.u.e.stage.k.pf_kred[(wb + 3 * 4 + b1) * 16 + ch] = y3;
    }

    if (owner == 3 && tid < 128) {
        const int g  = tid >> 3;
        const int ch = tid & 7;
        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
        #pragma unroll 4
        for (int k = g; k < n_eff; k += 16) {
            int64_t ka = dense_map ? static_cast<int64_t>(k) : v5_map_true_atom(k, nat, B, true, sh.s_b_nacc);
            int ak = b_atype[ka];
            double v = static_cast<double>(pro[ka * 48 + 40 + ch]);
            c0 += (ak == 0) ? v : 0.0;
            if (T >= 2) c1 += (ak == 1) ? v : 0.0;
            if (T >= 3) c2 += (ak == 2) ? v : 0.0;
            if (T == 4) c3 += (ak == 3) ? v : 0.0;
        }
        c0 += shfl_xor_f64(c0, 8); c0 += shfl_xor_f64(c0, 16);
        if (T >= 2) { c1 += shfl_xor_f64(c1, 8); c1 += shfl_xor_f64(c1, 16); }
        if (T >= 3) { c2 += shfl_xor_f64(c2, 8); c2 += shfl_xor_f64(c2, 16); }
        if (T == 4) { c3 += shfl_xor_f64(c3, 8); c3 += shfl_xor_f64(c3, 16); }
        if ((tid & 31) < 8) {
            int w = tid >> 5;
            sh.u.e.stage.k.cen_kred[(w * 4 + 0) * 8 + ch] = c0;
            if (T >= 2) sh.u.e.stage.k.cen_kred[(w * 4 + 1) * 8 + ch] = c1;
            if (T >= 3) sh.u.e.stage.k.cen_kred[(w * 4 + 2) * 8 + ch] = c2;
            if (T == 4) sh.u.e.stage.k.cen_kred[(w * 4 + 3) * 8 + ch] = c3;
        }
    }
    __syncthreads();

    if (tid < P * 16) {
        int pair = tid >> 4;
        int ch   = tid & 15;
        double sum = ((sh.u.e.stage.k.pf_kred[(0 * P + pair) * 16 + ch] + sh.u.e.stage.k.pf_kred[(1 * P + pair) * 16 + ch])
                    + (sh.u.e.stage.k.pf_kred[(2 * P + pair) * 16 + ch] + sh.u.e.stage.k.pf_kred[(3 * P + pair) * 16 + ch]))
                   + ((sh.u.e.stage.k.pf_kred[(4 * P + pair) * 16 + ch] + sh.u.e.stage.k.pf_kred[(5 * P + pair) * 16 + ch])
                    + (sh.u.e.stage.k.pf_kred[(6 * P + pair) * 16 + ch] + sh.u.e.stage.k.pf_kred[(7 * P + pair) * 16 + ch]));
        sh.u.e.pf_sum[pair][ch] = sum;
    }
    if (owner == 3 && tid < T * 8) {
        int a  = tid >> 3;
        int ch = tid & 7;
        sh.u.e.center[a][ch] = (sh.u.e.stage.k.cen_kred[(0 * 4 + a) * 8 + ch] + sh.u.e.stage.k.cen_kred[(1 * 4 + a) * 8 + ch])
                             + (sh.u.e.stage.k.cen_kred[(2 * 4 + a) * 8 + ch] + sh.u.e.stage.k.cen_kred[(3 * 4 + a) * 8 + ch]);
    }
    __syncthreads();

    if (tid < P * 8) {
        int p = tid >> 3;
        int c = tid & 7;
        float fgam = static_cast<float>(sh.u.e.pf_sum[p][c]);
        float fbet = static_cast<float>(sh.u.e.pf_sum[p][8 + c]);
        const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
        float th_s = pfc[176 + c];
        float th_d = pfc[184 + c];
        sh.u.e.stage.pf_adj[p][112 + c] = fgam * 0.1f * (1.0f - th_s * th_s);
        sh.u.e.stage.pf_adj[p][120 + c] = fbet * 0.1f * (1.0f - th_d * th_d);
        sh.u.e.stage.pf_adj[p][128 + c] = fbet;
    }
    __syncthreads();

    if (owner == 2) {
        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int q = j * 256 + tid;
            int r = q >> 4;
            int c = q & 15;
            double acc = 0.0;
            for (int p = 0; p < P; ++p) {
                acc += static_cast<double>(pf_cache[static_cast<int64_t>(p) * 192 + 128 + r])
                     * static_cast<double>(sh.u.e.stage.pf_adj[p][112 + c]);
            }
            float gf = static_cast<float>(acc);
            flat_g[cfg->off_pf_w1 + q] = gf;
            l_nsq += static_cast<double>(gf) * gf;
            l_bad |= check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, 70, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    for (int q = tid; q < P * 48; q += 256) {
        int p = q / 48;
        int h = q - p * 48;
        const gfloat* w1  = flat_p + cfg->off_pf_w1 + h * 16;
        const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
        float dh = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dh = fmaf(sh.u.e.stage.pf_adj[p][112 + c], w1[c], fmaf(sh.u.e.stage.pf_adj[p][120 + c], w1[8 + c], dh));
        }
        float g = pfc[32 + h];
        float v = pfc[80 + h];
        float sig = sigmoid_f32(g);
        float silu_g = g * sig;
        float s1_g = sig * (1.0f + g * (1.0f - sig));
        sh.u.e.stage.pf_adj[p][16 + h] = dh * v * s1_g;
        sh.u.e.stage.pf_adj[p][64 + h] = dh * silu_g;
    }
    __syncthreads();

    if (owner < 2) {
        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        int base_q = owner * 768;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int q = base_q + j * 256 + tid;
            int r = q / 96;
            int c = q - r * 96;
            double acc = 0.0;
            for (int p = 0; p < P; ++p) {
                acc += static_cast<double>(pf_cache[static_cast<int64_t>(p) * 192 + 16 + r])
                     * static_cast<double>(sh.u.e.stage.pf_adj[p][16 + c]);
            }
            float gf = static_cast<float>(acc);
            flat_g[cfg->off_pf_w0 + q] = gf;
            l_nsq += static_cast<double>(gf) * gf;
            l_bad |= check_bad_f32(gf, cfg->max_norm);
        }
        emit_cta_grad_stats_w32_256(stats, 68 + owner, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
        return;
    }

    if (tid < P * 16) {
        int p = tid >> 4;
        int z = tid & 15;
        const gfloat* w0 = flat_p + cfg->off_pf_w0 + z * 96;
        float dz = 0.0f;
        #pragma unroll 4
        for (int h = 0; h < 48; ++h) {
            dz = fmaf(sh.u.e.stage.pf_adj[p][16 + h], w0[h], fmaf(sh.u.e.stage.pf_adj[p][64 + h], w0[48 + h], dz));
        }
        sh.u.e.stage.pf_adj[p][z] = dz;
    }
    __syncthreads();

    double l_nsq = 0.0;
    uint32_t l_bad = 0u;
    if (tid < T * 8) {
        int a = tid >> 3;
        int c = tid & 7;
        double acc = sh.u.e.center[a][c];
        for (int b_t = 0; b_t < T; ++b_t) {
            int p_ab = a * T + b_t;
            int p_ba = b_t * T + a;
            acc += static_cast<double>(sh.u.e.stage.pf_adj[p_ab][128 + c])
                 + static_cast<double>(sh.u.e.stage.pf_adj[p_ab][0   + c])
                 + static_cast<double>(sh.u.e.stage.pf_adj[p_ba][128 + c])
                 + static_cast<double>(sh.u.e.stage.pf_adj[p_ba][8   + c]);
        }
        int ga = desc_ptr<const gint32*>(desc, TD_TYPE_IDS)[a];
        float gf = static_cast<float>(acc);
        flat_g[cfg->off_type_emb + ga * 8 + c] = gf;
        l_nsq = static_cast<double>(gf) * gf;
        l_bad = check_bad_f32(gf, cfg->max_norm);
    }
    emit_cta_grad_stats_w32_256(stats, 71, l_nsq, l_bad, tid, sh.s_nsq, sh.s_bad);
}

/* Shared coherent F5 Adam body for 768T (used by opt-in F45_bar Phase B) */
struct V5F5BarSh {
    int   s_skip;
    float s_gscale;
    union {
        float tile[24][33];
        struct {
            float w0[1536];
            float w1[768];
            float t_emb[DPA4C_TRAIN_MAX_T_ACT * 8];
            float h[16][48];
        } pf;
        struct {
            int32_t act_ids[DPA4C_TRAIN_MAX_T_ACT];
        } te;
    } u;
};

__device__ __forceinline__ void v5_f5_adam_coherent_cta(
    const uint64_t* __restrict__ desc,
    int T, int mode, int bid, int tid, int blk_t, V5F5BarSh& sh
) {
    const gTrainConfig* cfg        = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gTrainStepSnapshot* snap = desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
    const volatile TrainGradStats* stats = reinterpret_cast<const volatile TrainGradStats*>(
        desc_ptr<const TrainGradStats*>(desc, TD_GRAD_STATS)
    );

    if (tid < 32) {
        double v = 0.0;
        uint32_t b = 0u;
        for (int i = tid; i < DPA4C_V5_COMPACT_STATS; i += 32) {
            v += stats[i].norm_sq;
            b |= stats[i].bad;
        }
        v += shfl_xor_f64(v, 16); b |= __shfl_xor_sync(0xffffffffu, b, 16);
        v += shfl_xor_f64(v, 8);  b |= __shfl_xor_sync(0xffffffffu, b, 8);
        v += shfl_xor_f64(v, 4);  b |= __shfl_xor_sync(0xffffffffu, b, 4);
        v += shfl_xor_f64(v, 2);  b |= __shfl_xor_sync(0xffffffffu, b, 2);
        v += shfl_xor_f64(v, 1);  b |= __shfl_xor_sync(0xffffffffu, b, 1);
        if (tid == 0) {
            float nsq_f32 = static_cast<float>(v);
            bool is_nf = (b > 0u) || ((cfg->max_norm > 0.0f) && ((nsq_f32 != nsq_f32) || (nsq_f32 >= 1.0e38f)));
            bool skip = (snap->prev_nonfinite != 0) || is_nf;
            sh.s_skip = skip ? 1 : 0;
            float gs = 1.0f;
            if (!skip && cfg->max_norm > 0.0f) {
                float tn = sqrtf(nsq_f32);
                float cc = cfg->max_norm / (tn + 1.0e-6f);
                gs = (cc < 1.0f) ? cc : 1.0f;
            }
            sh.s_gscale = gs;
        }
    }
    __syncthreads();

    gfloat* flat_p = desc_ptr<gfloat*>(desc, TD_FLAT_P);
    gfloat* flat_g = desc_ptr<gfloat*>(desc, TD_FLAT_G);
    const volatile float* v_flat_g = reinterpret_cast<const volatile float*>(desc_ptr<const float*>(desc, TD_FLAT_G));
    gfloat* flat_m = desc_ptr<gfloat*>(desc, TD_FLAT_M);
    gfloat* flat_v = desc_ptr<gfloat*>(desc, TD_FLAT_V);

    const bool zero_g        = (mode & TR_MODE_ZERO_GRAD) != 0;
    const bool skip          = (sh.s_skip != 0);
    const float g_scale      = sh.s_gscale;
    const float lr_f32       = snap->lr;
    const float step_size    = snap->step_size;
    const float inv_sqrt_bc2 = snap->inv_sqrt_bc2;
    const float beta1        = cfg->beta1;
    const float om_beta1     = cfg->om_beta1;
    const double beta2_64    = cfg->beta2_f64;
    const double om_beta2_64 = 1.0 - beta2_64;
    const float eps          = cfg->eps;
    const float wd           = cfg->weight_decay;
    const bool dec_wd        = (cfg->decoupled_wd != 0);

    auto do_adam = [&](int o) -> float {
        float g_raw = v_flat_g[o] * g_scale;
        return adam_update_elem_inplace(
            o, g_raw, lr_f32, step_size, inv_sqrt_bc2,
            beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
            flat_p, flat_m, flat_v, flat_g
        );
    };

    if (bid == 0 && tid == 0) {
        if (skip) desc_ptr<gint32*>(desc, TD_NONFINITE)[0] = 1;
        if ((mode & TR_MODE_INC_STEP) && snap->raw_step < 2147483647) {
            desc_ptr<gint32*>(desc, TD_STEP_IDX)[0] = snap->raw_step + 1;
        }
    }

    if (bid < 33) {
        gfloat* fit_wt = desc_ptr<gfloat*>(desc, TD_FIT_WT);
        gvec4* dst_wk4 = nullptr;
        gvec4* dst_wtk4 = nullptr;
        int base_off = 0, rows = 96, k_groups = 24, out_cols = 96, t_idx = 0;
        if (bid < 9) {
            t_idx = bid; base_off = cfg->off_fit_w0;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W0_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W0T_K4);
            rows = 70; k_groups = 18; out_cols = 72;
        } else if (bid < 21) {
            t_idx = bid - 9; base_off = cfg->off_fit_w1;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W1_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W1T_K4);
        } else {
            t_idx = bid - 21; base_off = cfg->off_fit_w2;
            dst_wk4  = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W2_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(fit_wt + FIT_WT_OFF_W2T_K4);
        }
        const int tr = t_idx / 3;
        const int tc = t_idx - tr * 3;
        for (int q = tid; q < 768; q += blk_t) {
            int r_loc = q >> 5;
            int c_loc = q & 31;
            int r_glb = tr * 24 + r_loc;
            int c_glb = tc * 32 + c_loc;
            if (skip) {
                if (zero_g && r_glb < rows) flat_g[base_off + r_glb * 96 + c_glb] = 0.0f;
            } else {
                sh.u.tile[r_loc][c_loc] = (r_glb < rows) ? do_adam(base_off + r_glb * 96 + c_glb) : 0.0f;
            }
        }
        if (skip) return;
        __syncthreads();
        if (blk_t == 768) {
            write_fit_k4_from_tile_24x32_768(sh.u.tile, dst_wk4, dst_wtk4, tr, tc, k_groups, out_cols, tid);
        } else {
            write_fit_k4_from_tile_24x32_256(sh.u.tile, dst_wk4, dst_wtk4, tr, tc, k_groups, out_cols, tid);
        }
        return;
    }

    if (bid < 35) {
        const int start_q = (bid - 33) * 512;
        for (int d = tid; d < 512; d += blk_t) {
            int q = start_q + d;
            if (q < 976) {
                int o = (q < 16) ? (cfg->off_freqs + q)
                      : ((q < 784) ? (cfg->off_rad_w0 + (q - 16))
                                   : (cfg->off_rad_w1 + (q - 784)));
                if (skip) { if (zero_g) flat_g[o] = 0.0f; }
                else      { do_adam(o); }
            }
        }
        return;
    }

    if (bid == 35) {
        for (int q = tid; q < 425; q += blk_t) {
            int o;
            if      (q < 16)  o = cfg->off_wa1 + q;
            else if (q < 32)  o = cfg->off_wa2 + (q - 16);
            else if (q < 40)  o = cfg->off_wp2 + (q - 32);
            else if (q < 136) o = cfg->off_fit_b0 + (q - 40);
            else if (q < 232) o = cfg->off_fit_b1 + (q - 136);
            else if (q < 328) o = cfg->off_fit_b2 + (q - 232);
            else if (q < 424) o = cfg->off_fit_w3 + (q - 328);
            else              o = cfg->off_fit_b3;
            if (skip) { if (zero_g) flat_g[o] = 0.0f; }
            else      { do_adam(o); }
        }
        return;
    }

    if (bid == 36) {
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);
        if (skip) {
            if (zero_g) {
                for (int q = tid; q < 1536; q += blk_t) flat_g[cfg->off_pf_w0 + q] = 0.0f;
                for (int q = tid; q < 768;  q += blk_t) flat_g[cfg->off_pf_w1 + q] = 0.0f;
                if (tid < T * 8) {
                    int ga = type_ids[tid >> 3];
                    flat_g[cfg->off_type_emb + ga * 8 + (tid & 7)] = 0.0f;
                }
            }
            return;
        }
        for (int q = tid; q < 1536; q += blk_t) sh.u.pf.w0[q] = do_adam(cfg->off_pf_w0 + q);
        for (int q = tid; q < 768;  q += blk_t) sh.u.pf.w1[q] = do_adam(cfg->off_pf_w1 + q);
        if (tid < T * 8) {
            int ga = type_ids[tid >> 3];
            float tv = do_adam(cfg->off_type_emb + ga * 8 + (tid & 7));
            desc_ptr<gfloat*>(desc, TD_T_ACT_EMB)[tid] = tv;
            sh.u.pf.t_emb[tid] = tv;
        }
        __syncthreads();

        const int P = T * T;
        gfloat* pf_cache_all = desc_ptr<gfloat*>(desc, TD_PF_CACHE);
        for (int q = tid; q < P * 16; q += blk_t) {
            int pair = q >> 4, k = q & 15;
            int a = pair / T, b = pair - a * T;
            pf_cache_all[static_cast<int64_t>(pair) * 192 + 16 + k] =
                (k < 8) ? sh.u.pf.t_emb[a * 8 + k] : sh.u.pf.t_emb[b * 8 + (k - 8)];
        }
        for (int q = tid; q < P * 48; q += blk_t) {
            int pair = q / 48, h_idx = q - pair * 48;
            int a = pair / T, b = pair - a * T;
            float g = 0.0f, v = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ta = sh.u.pf.t_emb[a * 8 + k];
                g = fmaf(ta, sh.u.pf.w0[k * 96 + h_idx],      g);
                v = fmaf(ta, sh.u.pf.w0[k * 96 + 48 + h_idx], v);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float tb = sh.u.pf.t_emb[b * 8 + k];
                g = fmaf(tb, sh.u.pf.w0[(k + 8) * 96 + h_idx],      g);
                v = fmaf(tb, sh.u.pf.w0[(k + 8) * 96 + 48 + h_idx], v);
            }
            float h = (g * sigmoid_f32(g)) * v;
            sh.u.pf.h[pair][h_idx] = h;
            gfloat* pfc = pf_cache_all + static_cast<int64_t>(pair) * 192;
            pfc[32 + h_idx]  = g;
            pfc[80 + h_idx]  = v;
            pfc[128 + h_idx] = h;
        }
        __syncthreads();
        for (int q = tid; q < P * 32; q += blk_t) {
            int pair = q >> 5, lane = q & 31;
            int a = pair / T, b = pair - a * T;
            pf_l2_split_k4_w32(
                sh.u.pf.h[pair], sh.u.pf.w1, &sh.u.pf.t_emb[a * 8], &sh.u.pf.t_emb[b * 8],
                pf_cache_all + static_cast<int64_t>(pair) * 192, lane
            );
        }
        return;
    }

    if (bid == 37 && ((mode & TR_MODE_V5_SKIP_INACT_TE) == 0)) {
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);
        if (tid < T) sh.u.te.act_ids[tid] = type_ids[tid];
        __syncthreads();
        const int n_te = cfg->n_type_emb_elems;
        for (int q = tid; q < n_te; q += blk_t) {
            int gt = q >> 3;
            bool is_act = false;
            for (int a = 0; a < T; ++a) {
                if (sh.u.te.act_ids[a] == gt) { is_act = true; break; }
            }
            if (!is_act) {
                int o = cfg->off_type_emb + q;
                if (skip) {
                    if (zero_g) flat_g[o] = 0.0f;
                } else {
                    adam_update_elem_inplace(
                        o, 0.0f, lr_f32, step_size, inv_sqrt_bc2,
                        beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g,
                        flat_p, flat_m, flat_v, flat_g
                    );
                }
            }
        }
    }
}

}  // namespace

/* Kernel #12: Track-1 F1-Edge 768T (8-way Split-K, <=76 treg -> occ=2!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F1_EDGE_768_THREADS)
void dpa4c_v5_f1_edge_768(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_v5_edge_impl<DPA4C_V5_F1_EDGE_768_THREADS>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #13: Track-1 F1-Edge 384T (4-way Split-K, <=76 treg -> occ=4!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F1_EDGE_384_THREADS)
void dpa4c_v5_f1_edge_384(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_v5_edge_impl<DPA4C_V5_F1_EDGE_384_THREADS>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #14: Track-1 F1-Edge 192T (2-way Split-K compact warp-local, <=76 treg -> occ=8!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F1_EDGE_192_THREADS)
void dpa4c_v5_f1_edge_192(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_v5_edge_impl<DPA4C_V5_F1_EDGE_192_THREADS>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #15: Track-1 F2-Edge-1A (128T, <=118 treg -> occ=8, degree-specialized FP64 + PB commit!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F2_EDGE_1A_THREADS)
void dpa4c_v5_f2_edge_1a(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;
    const bool pb_mode   = (mode & TR_MODE_V5_PB_DUAL) != 0;
    const gint32* batch_fids = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS);
    const gTrainStepSnapshot* snap = desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);

    /* Hardware-boundary dual-bank commit in CTA 0 (zero race: F1 already finished!) */
    if (bid == 0 && tid == 0 && pb_mode && ((mode & TR_MODE_EVAL_ONLY) == 0)) {
        gint32* pb = desc_ptr<gint32*>(desc, TD_PB_STATE);
        pb[0] = snap->pad0 & 1;
        pb[1] = 0;
        if (snap->prev_nonfinite != 0) {
            desc_ptr<gint32*>(desc, TD_NONFINITE)[0] = 1;
        }
    }

    if (bid >= N) {
        if (mode & TR_MODE_EVAL_ONLY) return;
        const int b = bid - N;
        if (b >= B) return;
        const int fid = batch_fids[b];
        const int nat_true = is_merged
            ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f)
            : nat;
        const gdouble* atom_e = desc_ptr<const gdouble*>(desc, TD_ATOM_E) + static_cast<int64_t>(b) * nat;
        double e_sum = 0.0;
        for (int a = tid; a < nat_true; a += 128) e_sum += atom_e[a];
        e_sum = sum_32_f64(e_sum);
        __shared__ double s_ew[4];
        if ((tid & 31) == 0) s_ew[tid >> 5] = e_sum;
        __syncthreads();
        if (tid == 0) {
            double e_tot = (s_ew[0] + s_ew[1]) + (s_ew[2] + s_ew[3]);
            double e_lbl = desc_ptr<const gdouble*>(desc, TD_ENERGY_LBL)[fid];
            double pe    = static_cast<double>(snap->pref_e);
            double nat_f = static_cast<double>(nat_true);
            double e_coef = (nat_f > 0.0)
                ? ((2.0 * pe) / (static_cast<double>(B) * nat_f))
                : static_cast<double>(0.0f / 0.0f);
            desc_ptr<gfloat*>(desc, TD_GE)[b] = static_cast<float>(e_coef * (e_tot - e_lbl));
        }
        return;
    }

    const int idx = bid;
    const int b   = idx / nat;
    const int a   = idx - b * nat;
    const int atom_base = b * nat;

    __shared__ float  s_gi_ang[8][4];
    __shared__ float  s_gi_s0[8];
    __shared__ float  s_pf_gb[16][17];
    __shared__ float  s_gi_d0, s_gi_dp, s_amask;
    __shared__ int    s_fid, s_lo, s_hi, s_ti, s_skip_atom, s_is_single_atom;
    __shared__ double s_f_w[3][4];

    const gfloat* g_red_all = desc_ptr<const gfloat*>(desc, TD_G_RED);
    const int eff_bank      = pb_mode ? (snap->pad0 & 1) : 0;
    const gfloat* pf_c      = pb_pf_cache(desc, eff_bank);

    if (tid == 0) {
        int fid = batch_fids[b];
        s_fid = fid;
        int nt = is_merged ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f) : nat;
        int skip_a = (is_merged && a >= nt) ? 1 : 0;
        s_skip_atom = skip_a;
        s_is_single_atom = (nt == 1) ? 1 : 0;
        if (skip_a) {
            fvec4 z4 = zero_v4();
            if (mode & TR_MODE_SAVE_FPRED) reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_F_PRED))[idx] = z4;
            if ((mode & TR_MODE_EVAL_ONLY) == 0) reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_GF))[idx] = z4;
        } else {
            int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
            const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
            s_lo    = rp[roff];
            s_hi    = rp[roff + 1];
            s_ti    = desc_ptr<const gint32*>(desc, TD_B_ATYPE)[idx];
            s_amask = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx];
            const gfloat* gi_p = g_red_all + static_cast<int64_t>(idx) * 48;
            s_gi_d0 = gi_p[40];
            s_gi_dp = gi_p[41];
        }
    }
    if (tid < 10) {
        fvec4 v = reinterpret_cast<const gvec4*>(g_red_all + static_cast<int64_t>(idx) * 48)[tid];
        if (tid < 8) {
            s_gi_ang[tid][0] = v.x; s_gi_ang[tid][1] = v.y;
            s_gi_ang[tid][2] = v.z; s_gi_ang[tid][3] = v.w;
        } else {
            int o = (tid - 8) * 4;
            s_gi_s0[o + 0] = v.x; s_gi_s0[o + 1] = v.y;
            s_gi_s0[o + 2] = v.z; s_gi_s0[o + 3] = v.w;
        }
    }
    {
        const int p_tot = T * T * 16;
        for (int q = tid; q < p_tot; q += 128) {
            s_pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
        }
    }
    __syncthreads();
    if (s_skip_atom) return;

    v5_f2_edge_atom_body<false>(
        desc, idx, a, b, atom_base, nat, emax, B, T, mode,
        s_fid, s_lo, s_hi, s_ti, s_amask, s_gi_d0, s_gi_dp, (s_is_single_atom != 0),
        s_gi_ang, s_gi_s0, s_pf_gb, s_f_w, tid
    );
}

/* Kernel #16: Track-1 F3a-Edge 768T (8-way Split-K) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3A_EDGE_768_THREADS)
void dpa4c_v5_f3a_edge_768(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_v5_edge_impl<DPA4C_V5_F3A_EDGE_768_THREADS, false>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #17: Track-1 F3a-Edge 384T (4-way Split-K) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3A_EDGE_384_THREADS)
void dpa4c_v5_f3a_edge_384(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_v5_edge_impl<DPA4C_V5_F3A_EDGE_384_THREADS, false>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #18: Track-1 F3a-Edge 192T (2-way Split-K compact warp-local) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3A_EDGE_192_THREADS)
void dpa4c_v5_f3a_edge_192(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_v5_edge_impl<DPA4C_V5_F3A_EDGE_192_THREADS, false>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #19: Track-1 F3b4-Mix-Atom (Restored 256T TILE=32 ALL-8-WARPS-ACTIVE, <=32 KiB LDS!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3B4_BLOCK_THREADS)
void dpa4c_v5_f3b4_mix_atom(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int prof = decode_v5_prof(mode);
    if (prof == TR_V5_PROF_F3B4_FIT && bid >= DPA4C_V5_FIT_RO_CTAS) return;
    if (prof == TR_V5_PROF_F3B4_RAD && bid < DPA4C_V5_FIT_RO_CTAS) return;

    __shared__ union {
        V5FitRoSh     fit_ro;
        V5F3bAtomSh32 atom;
    } sh;
    static_assert(sizeof(sh) <= 32768, "dpa4c_v5_f3b4_mix_atom shared union must fit <= 32 KiB");

    if (bid < DPA4C_V5_FIT_RO_CTAS) {
        v5_fit_ro_wgrad_cta(desc, N, nat, B, mode, bid, tid, sh.fit_ro);
        return;
    }

    const int k11_split  = decode_k11_split(mode);
    const int shift_s    = decode_k11_shift(k11_split);
    const int split_mask = k11_split - 1;
    const int row_out    = bid - DPA4C_V5_FIT_RO_CTAS;
    v5_f3b_atom_cta_256_t32(desc, N, nat, emax, B, T, mode, k11_split, shift_s, split_mask, row_out, tid, sh.atom);
}

/* Kernel #20: Track-1 F4-Rad-PF-Atom (35 x 256T, kept for max_norm>0 & seq 6-launch A/B) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F4_RADPF_THREADS)
void dpa4c_v5_f4_rad_pf_atom(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)emax;
    const int bid = static_cast<int>(blockIdx.x);
    if (bid >= DPA4C_V5_RAD_PF_CTAS) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ V5F4RadPfAtomSh sh;
    v5_f4_rad_pf_atom_cta<false>(desc, N, nat, B, T, mode, decode_k11_split(mode), bid, tid, sh);
}

/* ===========================================================================
 * Kernel #21: Primary ZERO-GRID-BARRIER Provisional Dual-Bank F45_pb (46/47 x 768T)
 *   - Eliminates F4_rad_pf_atom launch completely (5 launches/step, 0 cross-CTA barriers!)
 *   - Requires cfg->max_norm == 0.0f (g_scale == 1.0f); writes provisional update src_bank -> dst_bank
 *   - Commit/rollback decided read-only on next step's F1 (or pb_sync) from TD_GRAD_STATS[0..48].bad!
 *   - CTA map (46 active / 47 with inactive TE <= 56 MPs -> 0.82 single wave!):
 *       0..32  : Fit W0 (0..8), W1 (9..20), W2 (21..32) Adam src->dst + FIT_WT[dst] K4 repack
 *       33     : wa1/wa2/wp2/fit_b0..3/fit_w3 (425 params) Adam src->dst
 *       34     : freqs[16] reduce N*S -> flat_g, stats[37], Adam src->dst
 *       35..42 : rad_w0[768] (96/CTA, 8T/elem) reduce N*S -> flat_g, stats[38..45], Adam src->dst
 *       43..44 : rad_w1[192] (96/CTA, 8T/elem) reduce N*S -> flat_g, stats[46..47], Adam src->dst
 *       45     : PARTIAL_PF + center -> pf_w0/pf_w1/active_te -> stats[48] -> Adam src->dst + PF_CACHE[dst]
 *       46     : inactive type_emb Adam src->dst (skipped when TR_MODE_V5_SKIP_INACT_TE)
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F45_PB_THREADS)
void dpa4c_v5_f45_pb(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)emax;
    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    if (bid >= DPA4C_V5_F45_PB_GRID_CTAS) return;
    const int prof = decode_v5_prof(mode);
    if (prof == TR_V5_PROF_F45_FIT   && bid >= 34) return;
    if (prof == TR_V5_PROF_F45_RAD   && (bid < 34 || bid >= 45)) return;
    if (prof == TR_V5_PROF_F45_PF_TE && bid != 45) return;

    const gTrainConfig* cfg        = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gTrainStepSnapshot* snap = desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
    gTrainGradStats* stats         = desc_ptr<gTrainGradStats*>(desc, TD_GRAD_STATS);
    gfloat* flat_g                 = desc_ptr<gfloat*>(desc, TD_FLAT_G);

    const bool run_adam      = (mode & TR_MODE_RUN_ADAM) != 0;
    const bool zero_g        = (mode & TR_MODE_ZERO_GRAD) != 0;
    const bool is_merged     = (mode & TR_MODE_IS_MERGED) != 0;
    const int  src_bank      = snap->pad0 & 1;
    const int  dst_bank      = src_bank ^ 1;
    const bool skip          = (snap->prev_nonfinite != 0);

    const gfloat* src_p = pb_flat_p(desc, src_bank);
    const gfloat* src_m = pb_flat_m(desc, src_bank);
    const gfloat* src_v = pb_flat_v(desc, src_bank);
    gfloat* dst_p       = pb_flat_p(desc, dst_bank);
    gfloat* dst_m       = pb_flat_m(desc, dst_bank);
    gfloat* dst_v       = pb_flat_v(desc, dst_bank);

    const float lr_f32       = snap->lr;
    const float step_size    = snap->step_size;
    const float inv_sqrt_bc2 = snap->inv_sqrt_bc2;
    const float beta1        = cfg->beta1;
    const float om_beta1     = cfg->om_beta1;
    const double beta2_64    = cfg->beta2_f64;
    const double om_beta2_64 = 1.0 - beta2_64;
    const float eps          = cfg->eps;
    const float wd           = cfg->weight_decay;
    const bool dec_wd        = (cfg->decoupled_wd != 0);

    __shared__ int      s_b_nacc[9];
    __shared__ int      s_tot_true;
    __shared__ double   s_nsq[24];
    __shared__ uint32_t s_bad[24];
    __shared__ union {
        float tile[24][33];
        double rad_red[8][96];
        double freq_red[24][16];
        struct {
            double pf_sum[16][16];
            double center[4][8];
            union {
                struct {
                    double pf_kred[4096];
                    double cen_kred[256];
                } k;
                struct {
                    float pf_adj[16][136];
                    float dz_part[3][16][16];
                    float w0_src[1536];
                    float w1_src[768];
                } b;
            } stage;
        } pf_r;
        struct {
            float w0[1536];
            float w1[768];
            float t_emb[DPA4C_TRAIN_MAX_T_ACT * 8];
            float h[16][48];
        } pf;
        struct {
            int32_t act_ids[DPA4C_TRAIN_MAX_T_ACT];
        } te;
    } u;
    static_assert(sizeof(u) <= 38912, "F45_pb shared union must fit <= 38 KiB");

    if (prof == TR_V5_PROF_NONE && run_adam && bid == 0 && tid == 0) {
        if (skip) {
            desc_ptr<gint32*>(desc, TD_NONFINITE)[0] = 1;
            desc_ptr<gint32*>(desc, TD_PB_STATE)[1]  = 0;
        } else {
            desc_ptr<gint32*>(desc, TD_PB_STATE)[1]  = 1;
        }
        if ((mode & TR_MODE_INC_STEP) && snap->raw_step < 2147483647) {
            desc_ptr<gint32*>(desc, TD_STEP_IDX)[0] = snap->raw_step + 1;
        }
    }

    /* CTAs 0..32: Fit W0 (0..8), W1 (9..20), W2 (21..32) — 1 elem/thread Adam src->dst + FIT_WT[dst] */
    if (bid < 33) {
        if (!run_adam) return;
        gfloat* dst_fit_wt = pb_fit_wt(desc, dst_bank);
        gvec4* dst_wk4 = nullptr;
        gvec4* dst_wtk4 = nullptr;
        int base_off = 0, rows = 96, k_groups = 24, out_cols = 96, t_idx = 0;
        if (bid < 9) {
            t_idx = bid; base_off = cfg->off_fit_w0;
            dst_wk4  = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W0_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W0T_K4);
            rows = 70; k_groups = 18; out_cols = 72;
        } else if (bid < 21) {
            t_idx = bid - 9; base_off = cfg->off_fit_w1;
            dst_wk4  = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W1_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W1T_K4);
        } else {
            t_idx = bid - 21; base_off = cfg->off_fit_w2;
            dst_wk4  = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W2_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W2T_K4);
        }
        const int tr = t_idx / 3, tc = t_idx - tr * 3;
        const int r_loc = tid >> 5, c_loc = tid & 31;
        const int r_glb = tr * 24 + r_loc, c_glb = tc * 32 + c_loc;
        if (skip) {
            if (zero_g && r_glb < rows) flat_g[base_off + r_glb * 96 + c_glb] = 0.0f;
            return;
        }
        if (r_glb < rows) {
            int o = base_off + r_glb * 96 + c_glb;
            u.tile[r_loc][c_loc] = adam_update_elem_pb(
                o, flat_g[o], lr_f32, step_size, inv_sqrt_bc2,
                beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, false,
                src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
            );
        } else {
            u.tile[r_loc][c_loc] = 0.0f;
        }
        __syncthreads();
        write_fit_k4_from_tile_24x32_768(u.tile, dst_wk4, dst_wtk4, tr, tc, k_groups, out_cols, tid);
        return;
    }

    /* CTA 33: wa1[16], wa2[16], wp2[8], fit_b0..2[288], fit_w3[96], fit_b3[1] = 425 params */
    if (bid == 33) {
        if (!run_adam) return;
        if (tid < 425) {
            int o;
            if      (tid < 16)  o = cfg->off_wa1 + tid;
            else if (tid < 32)  o = cfg->off_wa2 + (tid - 16);
            else if (tid < 40)  o = cfg->off_wp2 + (tid - 32);
            else if (tid < 136) o = cfg->off_fit_b0 + (tid - 40);
            else if (tid < 232) o = cfg->off_fit_b1 + (tid - 136);
            else if (tid < 328) o = cfg->off_fit_b2 + (tid - 232);
            else if (tid < 424) o = cfg->off_fit_w3 + (tid - 328);
            else                o = cfg->off_fit_b3;
            if (skip) {
                if (zero_g) flat_g[o] = 0.0f;
            } else {
                adam_update_elem_pb(
                    o, flat_g[o], lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, false,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
        }
        return;
    }

    /* CTA 46: Inactive type_emb (100% disjoint from CTA 45 active rows; skipped when SKIP_INACT_TE) */
    if (bid == 46) {
        if (!run_adam || ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0)) return;
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);
        if (tid < T) u.te.act_ids[tid] = type_ids[tid];
        __syncthreads();
        const int n_te = cfg->n_type_emb_elems;
        for (int q = tid; q < n_te; q += DPA4C_V5_F45_PB_THREADS) {
            int gt = q >> 3;
            bool is_act = false;
            for (int a = 0; a < T; ++a) {
                if (u.te.act_ids[a] == gt) { is_act = true; break; }
            }
            if (!is_act) {
                int o = cfg->off_type_emb + q;
                if (skip) {
                    if (zero_g) flat_g[o] = 0.0f;
                } else {
                    adam_update_elem_pb(
                        o, 0.0f, lr_f32, step_size, inv_sqrt_bc2,
                        beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, false,
                        src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                    );
                }
            }
        }
        return;
    }

    /* CTAs 34..45: Reduce PARTIAL_RAD / PARTIAL_PF -> stats[37..48] + immediate provisional Adam! */
    const int k11_split  = decode_k11_split(mode);
    const int shift_s    = decode_k11_shift(k11_split);
    const int split_mask = k11_split - 1;
    if (tid == 0) {
        v5_load_true_atoms(desc, N, nat, B, is_merged, s_b_nacc, s_tot_true);
    }
    __syncthreads();
    const int n_eff      = s_tot_true;
    const int n_rad_rows = n_eff * k11_split;
    const bool dense_map = (!is_merged || B == 1);

    /* CTA 34 -> stats[37]: 16 FP64 freqs (48 threads/freq!) + Adam src->dst */
    if (bid == 34) {
        const int kg    = tid >> 4;  /* 0..47 */
        const int c_loc = tid & 15;  /* 0..15 */
        const gfloat* prad = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD);
        double acc = 0.0;
        for (int r = kg; r < n_rad_rows; r += 48) {
            int64_t rr = dense_map
                ? static_cast<int64_t>(r)
                : ((v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc) << shift_s) | (r & split_mask));
            acc += reinterpret_cast<const gdouble*>(prad + rr * 992)[c_loc];
        }
        acc += shfl_xor_f64(acc, 16);
        if ((tid & 16) == 0) u.freq_red[tid >> 5][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 16) {
            double sum = 0.0;
            #pragma unroll 4
            for (int w = 0; w < 24; ++w) sum += u.freq_red[w][tid];
            float gf = static_cast<float>(sum);
            int o = cfg->off_freqs + tid;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, 0.0f);
            if (!run_adam) {
                flat_g[o] = gf;
            } else if (skip) {
                flat_g[o] = zero_g ? 0.0f : gf;
            } else {
                adam_update_elem_pb(
                    o, gf, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
        }
        emit_cta_grad_stats_w32_768(stats, 37, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* CTAs 35..44 -> stats[38..47]: rad_w0 (8x96) + rad_w1 (2x96) = 10 CTAs x 96 cols (8T/col!) */
    if (bid < 45) {
        const int rc    = bid - 35;  /* 0..9 */
        const int kg    = tid / 96;  /* 0..7 */
        const int c_loc = tid - kg * 96;
        const int cc    = rc * 96 + c_loc;
        const int col_f = 32 + cc;
        const gfloat* prad = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD);
        double acc = 0.0;
        if (dense_map) {
            int r = kg;
            for (; r + 24 < n_rad_rows; r += 32) {
                float v0 = prad[static_cast<int64_t>(r + 0)  * 992 + col_f];
                float v1 = prad[static_cast<int64_t>(r + 8)  * 992 + col_f];
                float v2 = prad[static_cast<int64_t>(r + 16) * 992 + col_f];
                float v3 = prad[static_cast<int64_t>(r + 24) * 992 + col_f];
                acc += (static_cast<double>(v0) + static_cast<double>(v1))
                     + (static_cast<double>(v2) + static_cast<double>(v3));
            }
            for (; r < n_rad_rows; r += 8) acc += static_cast<double>(prad[static_cast<int64_t>(r) * 992 + col_f]);
        } else {
            for (int r = kg; r < n_rad_rows; r += 8) {
                int64_t ka = v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                int64_t rr = (ka << shift_s) | (r & split_mask);
                acc += static_cast<double>(prad[rr * 992 + col_f]);
            }
        }
        u.rad_red[kg][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 96) {
            double sum = ((u.rad_red[0][tid] + u.rad_red[1][tid]) + (u.rad_red[2][tid] + u.rad_red[3][tid]))
                       + ((u.rad_red[4][tid] + u.rad_red[5][tid]) + (u.rad_red[6][tid] + u.rad_red[7][tid]));
            float gf = static_cast<float>(sum);
            int o = (cc < 768) ? (cfg->off_rad_w0 + cc) : (cfg->off_rad_w1 + (cc - 768));
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, 0.0f);
            if (!run_adam) {
                flat_g[o] = gf;
            } else if (skip) {
                flat_g[o] = zero_g ? 0.0f : gf;
            } else {
                adam_update_elem_pb(
                    o, gf, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
        }
        emit_cta_grad_stats_w32_768(stats, 38 + rc, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* CTA 45 -> stats[48]: PARTIAL_PF + center -> pf_w0/pf_w1/active_te -> Adam src->dst + PF_CACHE[dst]! */
    {
        const int P            = T * T;
        const gdouble* ppf     = desc_ptr<const gdouble*>(desc, TD_PARTIAL_PF);
        const gfloat* pro      = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
        const gint32* b_atype  = desc_ptr<const gint32*>(desc, TD_B_ATYPE);
        const gfloat* pf_cache = pb_pf_cache(desc, src_bank);
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);

        /* Stage 1 (ALL 768T active!): 512T (16W) PARTIAL_PF reduction || 256T (8W) center reduction */
        if (tid < 512) {
            if (T == 1) {
                const int g = tid >> 4, ch = tid & 15;
                double a00 = 0.0;
                for (int r = g; r < n_rad_rows; r += 32) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    a00 += (b_atype[ka] == 0) ? ppf[rr * 16 + ch] : 0.0;
                }
                a00 += shfl_xor_f64(a00, 16);
                if ((tid & 16) == 0) u.pf_r.stage.k.pf_kred[(tid >> 5) * 16 + ch] = a00;
            } else if (T == 2) {
                const int g = tid >> 4, ch = tid & 15;
                double a00 = 0.0, a01 = 0.0, a10 = 0.0, a11 = 0.0;
                for (int r = g; r < n_rad_rows; r += 32) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    int ar = b_atype[ka];
                    const gdouble* row = ppf + rr * 32 + ch;
                    double v0 = row[0], v1 = row[16];
                    bool m0 = (ar == 0), m1 = (ar == 1);
                    a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0;
                    a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0;
                }
                a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16);
                a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16);
                if ((tid & 16) == 0) {
                    int wb = (tid >> 5) * 4;
                    u.pf_r.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
                    u.pf_r.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
                    u.pf_r.stage.k.pf_kred[(wb + 2) * 16 + ch] = a10;
                    u.pf_r.stage.k.pf_kred[(wb + 3) * 16 + ch] = a11;
                }
            } else if (T == 3) {
                const int g = tid >> 4, ch = tid & 15;
                double a00 = 0.0, a01 = 0.0, a02 = 0.0;
                double a10 = 0.0, a11 = 0.0, a12 = 0.0;
                double a20 = 0.0, a21 = 0.0, a22 = 0.0;
                for (int r = g; r < n_rad_rows; r += 32) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    int ar = b_atype[ka];
                    const gdouble* row = ppf + rr * 48 + ch;
                    double v0 = row[0], v1 = row[16], v2 = row[32];
                    bool m0 = (ar == 0), m1 = (ar == 1), m2 = (ar == 2);
                    a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0; a02 += m0 ? v2 : 0.0;
                    a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0; a12 += m1 ? v2 : 0.0;
                    a20 += m2 ? v0 : 0.0; a21 += m2 ? v1 : 0.0; a22 += m2 ? v2 : 0.0;
                }
                a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16); a02 += shfl_xor_f64(a02, 16);
                a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16); a12 += shfl_xor_f64(a12, 16);
                a20 += shfl_xor_f64(a20, 16); a21 += shfl_xor_f64(a21, 16); a22 += shfl_xor_f64(a22, 16);
                if ((tid & 16) == 0) {
                    int wb = (tid >> 5) * 9;
                    u.pf_r.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
                    u.pf_r.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
                    u.pf_r.stage.k.pf_kred[(wb + 2) * 16 + ch] = a02;
                    u.pf_r.stage.k.pf_kred[(wb + 3) * 16 + ch] = a10;
                    u.pf_r.stage.k.pf_kred[(wb + 4) * 16 + ch] = a11;
                    u.pf_r.stage.k.pf_kred[(wb + 5) * 16 + ch] = a12;
                    u.pf_r.stage.k.pf_kred[(wb + 6) * 16 + ch] = a20;
                    u.pf_r.stage.k.pf_kred[(wb + 7) * 16 + ch] = a21;
                    u.pf_r.stage.k.pf_kred[(wb + 8) * 16 + ch] = a22;
                }
            } else {
                const int g = tid >> 5, lane = tid & 31, b0 = lane >> 4, b1 = b0 + 2, ch = lane & 15;
                double x0 = 0.0, x1 = 0.0, x2 = 0.0, x3 = 0.0;
                double y0 = 0.0, y1 = 0.0, y2 = 0.0, y3 = 0.0;
                for (int r = g; r < n_rad_rows; r += 16) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    int ar = b_atype[ka];
                    const gdouble* row = ppf + rr * 64 + ch;
                    double v0 = row[b0 * 16], v1 = row[b1 * 16];
                    x0 += (ar == 0) ? v0 : 0.0; y0 += (ar == 0) ? v1 : 0.0;
                    x1 += (ar == 1) ? v0 : 0.0; y1 += (ar == 1) ? v1 : 0.0;
                    x2 += (ar == 2) ? v0 : 0.0; y2 += (ar == 2) ? v1 : 0.0;
                    x3 += (ar == 3) ? v0 : 0.0; y3 += (ar == 3) ? v1 : 0.0;
                }
                int wb = g * 16;
                u.pf_r.stage.k.pf_kred[(wb + 0 * 4 + b0) * 16 + ch] = x0;
                u.pf_r.stage.k.pf_kred[(wb + 1 * 4 + b0) * 16 + ch] = x1;
                u.pf_r.stage.k.pf_kred[(wb + 2 * 4 + b0) * 16 + ch] = x2;
                u.pf_r.stage.k.pf_kred[(wb + 3 * 4 + b0) * 16 + ch] = x3;
                u.pf_r.stage.k.pf_kred[(wb + 0 * 4 + b1) * 16 + ch] = y0;
                u.pf_r.stage.k.pf_kred[(wb + 1 * 4 + b1) * 16 + ch] = y1;
                u.pf_r.stage.k.pf_kred[(wb + 2 * 4 + b1) * 16 + ch] = y2;
                u.pf_r.stage.k.pf_kred[(wb + 3 * 4 + b1) * 16 + ch] = y3;
            }
        } else {
            const int lt = tid - 512;
            const int g  = lt >> 3;  /* 0..31 */
            const int ch = lt & 7;
            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
            for (int k = g; k < n_eff; k += 32) {
                int64_t ka = dense_map ? static_cast<int64_t>(k) : v5_map_true_atom(k, nat, B, true, s_b_nacc);
                int ak = b_atype[ka];
                double v = static_cast<double>(pro[ka * 48 + 40 + ch]);
                c0 += (ak == 0) ? v : 0.0;
                if (T >= 2) c1 += (ak == 1) ? v : 0.0;
                if (T >= 3) c2 += (ak == 2) ? v : 0.0;
                if (T == 4) c3 += (ak == 3) ? v : 0.0;
            }
            c0 += shfl_xor_f64(c0, 8); c0 += shfl_xor_f64(c0, 16);
            if (T >= 2) { c1 += shfl_xor_f64(c1, 8); c1 += shfl_xor_f64(c1, 16); }
            if (T >= 3) { c2 += shfl_xor_f64(c2, 8); c2 += shfl_xor_f64(c2, 16); }
            if (T == 4) { c3 += shfl_xor_f64(c3, 8); c3 += shfl_xor_f64(c3, 16); }
            if ((lt & 31) < 8) {
                int w = lt >> 5;  /* 0..7 */
                u.pf_r.stage.k.cen_kred[(w * 4 + 0) * 8 + ch] = c0;
                if (T >= 2) u.pf_r.stage.k.cen_kred[(w * 4 + 1) * 8 + ch] = c1;
                if (T >= 3) u.pf_r.stage.k.cen_kred[(w * 4 + 2) * 8 + ch] = c2;
                if (T == 4) u.pf_r.stage.k.cen_kred[(w * 4 + 3) * 8 + ch] = c3;
            }
        }
        __syncthreads();

        if (tid < P * 16) {
            int pair = tid >> 4, ch = tid & 15;
            double s_lo = ((u.pf_r.stage.k.pf_kred[(0 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(1 * P + pair) * 16 + ch])
                         + (u.pf_r.stage.k.pf_kred[(2 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(3 * P + pair) * 16 + ch]))
                        + ((u.pf_r.stage.k.pf_kred[(4 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(5 * P + pair) * 16 + ch])
                         + (u.pf_r.stage.k.pf_kred[(6 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(7 * P + pair) * 16 + ch]));
            double s_hi = ((u.pf_r.stage.k.pf_kred[(8 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(9 * P + pair) * 16 + ch])
                         + (u.pf_r.stage.k.pf_kred[(10 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(11 * P + pair) * 16 + ch]))
                        + ((u.pf_r.stage.k.pf_kred[(12 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(13 * P + pair) * 16 + ch])
                         + (u.pf_r.stage.k.pf_kred[(14 * P + pair) * 16 + ch] + u.pf_r.stage.k.pf_kred[(15 * P + pair) * 16 + ch]));
            u.pf_r.pf_sum[pair][ch] = s_lo + s_hi;
        } else if (tid >= 256 && tid < 256 + T * 8) {
            int lt = tid - 256, a = lt >> 3, ch = lt & 7;
            double c_lo = (u.pf_r.stage.k.cen_kred[(0 * 4 + a) * 8 + ch] + u.pf_r.stage.k.cen_kred[(1 * 4 + a) * 8 + ch])
                        + (u.pf_r.stage.k.cen_kred[(2 * 4 + a) * 8 + ch] + u.pf_r.stage.k.cen_kred[(3 * 4 + a) * 8 + ch]);
            double c_hi = (u.pf_r.stage.k.cen_kred[(4 * 4 + a) * 8 + ch] + u.pf_r.stage.k.cen_kred[(5 * 4 + a) * 8 + ch])
                        + (u.pf_r.stage.k.cen_kred[(6 * 4 + a) * 8 + ch] + u.pf_r.stage.k.cen_kred[(7 * 4 + a) * 8 + ch]);
            u.pf_r.center[a][ch] = c_lo + c_hi;
        }
        __syncthreads();

        /* Preload pf_w0[1536] & pf_w1[768] into LDS in parallel with pf_adj[112..135] (0 global reads in dh/dz!) */
        u.pf_r.stage.b.w0_src[tid]       = src_p[cfg->off_pf_w0 + tid];
        u.pf_r.stage.b.w0_src[tid + 768] = src_p[cfg->off_pf_w0 + tid + 768];
        u.pf_r.stage.b.w1_src[tid]       = src_p[cfg->off_pf_w1 + tid];
        if (tid < P * 8) {
            int p = tid >> 3, c = tid & 7;
            float fgam = static_cast<float>(u.pf_r.pf_sum[p][c]);
            float fbet = static_cast<float>(u.pf_r.pf_sum[p][8 + c]);
            const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
            float th_s = pfc[176 + c], th_d = pfc[184 + c];
            u.pf_r.stage.b.pf_adj[p][112 + c] = fgam * 0.1f * (1.0f - th_s * th_s);
            u.pf_r.stage.b.pf_adj[p][120 + c] = fbet * 0.1f * (1.0f - th_d * th_d);
            u.pf_r.stage.b.pf_adj[p][128 + c] = fbet;
        }
        __syncthreads();

        if (tid < P * 48) {
            int p = tid / 48, h = tid - p * 48;
            const float* w1   = u.pf_r.stage.b.w1_src + h * 16;
            const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
            float dh = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                dh = fmaf(u.pf_r.stage.b.pf_adj[p][112 + c], w1[c], fmaf(u.pf_r.stage.b.pf_adj[p][120 + c], w1[8 + c], dh));
            }
            float g = pfc[32 + h], v = pfc[80 + h];
            float sig = sigmoid_f32(g);
            u.pf_r.stage.b.pf_adj[p][16 + h] = dh * v * (sig * (1.0f + g * (1.0f - sig)));
            u.pf_r.stage.b.pf_adj[p][64 + h] = dh * (g * sig);
        }
        __syncthreads();

        /* 3-Way Split-K dz (all 768T, 16 iters instead of 48, LDS w0_src, 0 extra barriers!) */
        {
            const int ks = tid >> 8;     /* 0, 1, 2 */
            const int pz = tid & 255;    /* 0..255 */
            const int p  = pz >> 4;      /* 0..15 */
            const int z  = pz & 15;      /* 0..15 */
            if (p < P) {
                const float* w0 = u.pf_r.stage.b.w0_src + z * 96;
                const int h0 = ks * 16;
                float dz = 0.0f;
                #pragma unroll 4
                for (int h = h0; h < h0 + 16; ++h) {
                    dz = fmaf(u.pf_r.stage.b.pf_adj[p][16 + h], w0[h],
                              fmaf(u.pf_r.stage.b.pf_adj[p][64 + h], w0[48 + h], dz));
                }
                u.pf_r.stage.b.dz_part[ks][p][z] = dz;
            }
        }
        __syncthreads();

        /* Compute all pf_w0[1536] (2/th), pf_w1[768] (1/th), active_te[T*8] grads in registers! */
        float g_w0_lo, g_w0_hi, g_w1, g_te = 0.0f;
        {
            int r0 = tid / 96, c0 = tid - r0 * 96;
            int r1 = (tid + 768) / 96, c1 = (tid + 768) - r1 * 96;
            int rw1 = tid >> 4, cw1 = tid & 15;
            double a_w0_lo = 0.0, a_w0_hi = 0.0, a_w1 = 0.0;
            for (int p = 0; p < P; ++p) {
                const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
                a_w0_lo += static_cast<double>(pfc[16 + r0])  * static_cast<double>(u.pf_r.stage.b.pf_adj[p][16 + c0]);
                a_w0_hi += static_cast<double>(pfc[16 + r1])  * static_cast<double>(u.pf_r.stage.b.pf_adj[p][16 + c1]);
                a_w1    += static_cast<double>(pfc[128 + rw1]) * static_cast<double>(u.pf_r.stage.b.pf_adj[p][112 + cw1]);
            }
            g_w0_lo = static_cast<float>(a_w0_lo);
            g_w0_hi = static_cast<float>(a_w0_hi);
            g_w1    = static_cast<float>(a_w1);
            if (tid < T * 8) {
                int a = tid >> 3, c = tid & 7;
                double ate = u.pf_r.center[a][c];
                for (int b_t = 0; b_t < T; ++b_t) {
                    int p_ab = a * T + b_t, p_ba = b_t * T + a;
                    float dz_ab = (u.pf_r.stage.b.dz_part[0][p_ab][c]     + u.pf_r.stage.b.dz_part[1][p_ab][c])
                                + u.pf_r.stage.b.dz_part[2][p_ab][c];
                    float dz_ba = (u.pf_r.stage.b.dz_part[0][p_ba][8 + c] + u.pf_r.stage.b.dz_part[1][p_ba][8 + c])
                                + u.pf_r.stage.b.dz_part[2][p_ba][8 + c];
                    ate += static_cast<double>(u.pf_r.stage.b.pf_adj[p_ab][128 + c])
                         + static_cast<double>(dz_ab)
                         + static_cast<double>(u.pf_r.stage.b.pf_adj[p_ba][128 + c])
                         + static_cast<double>(dz_ba);
                }
                g_te = static_cast<float>(ate);
            }
        }
        double l_nsq = static_cast<double>(g_w0_lo) * g_w0_lo
                     + static_cast<double>(g_w0_hi) * g_w0_hi
                     + static_cast<double>(g_w1)    * g_w1;
        uint32_t l_bad = check_bad_f32(g_w0_lo, 0.0f) | check_bad_f32(g_w0_hi, 0.0f) | check_bad_f32(g_w1, 0.0f);
        if (tid < T * 8) {
            l_nsq += static_cast<double>(g_te) * g_te;
            l_bad |= check_bad_f32(g_te, 0.0f);
        }
        emit_cta_grad_stats_w32_768(stats, 48, l_nsq, l_bad, tid, s_nsq, s_bad);
        /* Clear split-PB stats[49..51] so v5_pb_resolve_w0 (scanning 0..51) never sees stale .bad on mono fallback! */
        if (tid < 3) {
            stats[49 + tid].norm_sq = 0.0;
            stats[49 + tid].bad     = 0u;
            stats[49 + tid].pad0    = 0u;
        }
        /* Barrier ensures all threads done reading u.pf_r before overwriting union with u.pf! */
        __syncthreads();

        if (!run_adam) {
            flat_g[cfg->off_pf_w0 + tid]       = g_w0_lo;
            flat_g[cfg->off_pf_w0 + tid + 768] = g_w0_hi;
            flat_g[cfg->off_pf_w1 + tid]       = g_w1;
            if (tid < T * 8) {
                int ga = type_ids[tid >> 3];
                flat_g[cfg->off_type_emb + ga * 8 + (tid & 7)] = g_te;
            }
            return;
        }
        if (skip) {
            flat_g[cfg->off_pf_w0 + tid]       = zero_g ? 0.0f : g_w0_lo;
            flat_g[cfg->off_pf_w0 + tid + 768] = zero_g ? 0.0f : g_w0_hi;
            flat_g[cfg->off_pf_w1 + tid]       = zero_g ? 0.0f : g_w1;
            if (tid < T * 8) {
                int ga = type_ids[tid >> 3];
                flat_g[cfg->off_type_emb + ga * 8 + (tid & 7)] = zero_g ? 0.0f : g_te;
            }
            return;
        }

        u.pf.w0[tid] = adam_update_elem_pb(
            cfg->off_pf_w0 + tid, g_w0_lo, lr_f32, step_size, inv_sqrt_bc2,
            beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
            src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
        );
        u.pf.w0[tid + 768] = adam_update_elem_pb(
            cfg->off_pf_w0 + tid + 768, g_w0_hi, lr_f32, step_size, inv_sqrt_bc2,
            beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
            src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
        );
        u.pf.w1[tid] = adam_update_elem_pb(
            cfg->off_pf_w1 + tid, g_w1, lr_f32, step_size, inv_sqrt_bc2,
            beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
            src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
        );
        if (tid < T * 8) {
            int ga = type_ids[tid >> 3];
            float tv = adam_update_elem_pb(
                cfg->off_type_emb + ga * 8 + (tid & 7), g_te, lr_f32, step_size, inv_sqrt_bc2,
                beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
            );
            pb_t_act_emb(desc, dst_bank)[tid] = tv;
            u.pf.t_emb[tid] = tv;
        }
        __syncthreads();

        /* Immediate 1-pass L1 + Split-K4 L2 PF_CACHE[dst_bank] rebuild (T <= 4 -> P <= 16 = 1 pass!) */
        gfloat* dst_pfc = pb_pf_cache(desc, dst_bank);
        if (tid < P * 16) {
            int pair = tid >> 4, k = tid & 15;
            int a = pair / T, b = pair - a * T;
            dst_pfc[static_cast<int64_t>(pair) * 192 + 16 + k] =
                (k < 8) ? u.pf.t_emb[a * 8 + k] : u.pf.t_emb[b * 8 + (k - 8)];
        }
        if (tid < P * 48) {
            int pair = tid / 48, h_idx = tid - pair * 48;
            int a = pair / T, b = pair - a * T;
            float g = 0.0f, v = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ta = u.pf.t_emb[a * 8 + k];
                g = fmaf(ta, u.pf.w0[k * 96 + h_idx],      g);
                v = fmaf(ta, u.pf.w0[k * 96 + 48 + h_idx], v);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float tb = u.pf.t_emb[b * 8 + k];
                g = fmaf(tb, u.pf.w0[(k + 8) * 96 + h_idx],      g);
                v = fmaf(tb, u.pf.w0[(k + 8) * 96 + 48 + h_idx], v);
            }
            float h = (g * sigmoid_f32(g)) * v;
            u.pf.h[pair][h_idx] = h;
            gfloat* pfc = dst_pfc + static_cast<int64_t>(pair) * 192;
            pfc[32 + h_idx]  = g;
            pfc[80 + h_idx]  = v;
            pfc[128 + h_idx] = h;
        }
        __syncthreads();
        if (tid < P * 32) {
            int pair = tid >> 5, lane = tid & 31;
            int a = pair / T, b = pair - a * T;
            pf_l2_split_k4_w32(
                u.pf.h[pair], u.pf.w1, &u.pf.t_emb[a * 8], &u.pf.t_emb[b * 8],
                dst_pfc + static_cast<int64_t>(pair) * 192, lane
            );
        }
    }
}

/* Kernel #22: Provisional Dual-Bank Canonicalizer (1 x 256T; 0 bytes copied on even K!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_PB_SYNC_THREADS)
void dpa4c_v5_pb_sync(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)N; (void)nat; (void)emax; (void)B; (void)mode;
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int s_bank, s_nf;

    if (tid < 32) {
        int bk = 0, nf = 0;
        v5_pb_resolve_w0(desc, true, tid, bk, nf);
        if (tid == 0) {
            s_bank = bk;
            s_nf   = nf;
        }
    }
    __syncthreads();

    if (s_bank == 1) {
        const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
        const int n_p = cfg->n_params;
        const gfloat* sp = desc_ptr<const gfloat*>(desc, TD_PB_FLAT_P);
        const gfloat* sm = desc_ptr<const gfloat*>(desc, TD_PB_FLAT_M);
        const gfloat* sv = desc_ptr<const gfloat*>(desc, TD_PB_FLAT_V);
        gfloat* dp       = desc_ptr<gfloat*>(desc, TD_FLAT_P);
        gfloat* dm       = desc_ptr<gfloat*>(desc, TD_FLAT_M);
        gfloat* dv       = desc_ptr<gfloat*>(desc, TD_FLAT_V);
        for (int i = tid; i < n_p; i += DPA4C_V5_PB_SYNC_THREADS) {
            dp[i] = sp[i];
            dm[i] = sm[i];
            dv[i] = sv[i];
        }
        const gvec4* sw = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_PB_FIT_WT));
        gvec4* dw       = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_FIT_WT));
        for (int i = tid; i < (FIT_WT_TOTAL >> 2); i += DPA4C_V5_PB_SYNC_THREADS) {
            dw[i] = sw[i];
        }
        const int pfc_v4 = (T * T * 192) >> 2;
        const gvec4* spf = reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, TD_PB_PF_CACHE));
        gvec4* dpf       = reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_PF_CACHE));
        for (int i = tid; i < pfc_v4; i += DPA4C_V5_PB_SYNC_THREADS) {
            dpf[i] = spf[i];
        }
        if (tid < T * 8) {
            desc_ptr<gfloat*>(desc, TD_T_ACT_EMB)[tid] = desc_ptr<const gfloat*>(desc, TD_PB_T_ACT_EMB)[tid];
        }
    }
    __syncthreads();

    if (tid == 0) {
        gint32* pb = desc_ptr<gint32*>(desc, TD_PB_STATE);
        pb[0] = 0;
        pb[1] = 0;
        if (s_nf != 0) {
            desc_ptr<gint32*>(desc, TD_NONFINITE)[0] = 1;
        }
    }
}

/* Kernel #23: Opt-In Guarded 37/38-CTA Release-Acquire F45_bar (DPA_TRAIN_V5_F45=bar, default OFF) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F45_BAR_THREADS)
void dpa4c_v5_f45_bar(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)emax;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const unsigned int expected = ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0)
        ? static_cast<unsigned int>(DPA4C_V5_F45_BAR_GRID_CTAS - 1)
        : static_cast<unsigned int>(DPA4C_V5_F45_BAR_GRID_CTAS);
    if (bid >= static_cast<int>(expected)) return;

    __shared__ union {
        V5F4RadPfAtomSh f4;
        V5F5BarSh       f5;
    } sh;
    static_assert(sizeof(sh) <= 24576, "F45_bar shared union must fit <= 24 KiB");

    if (bid < DPA4C_V5_RAD_PF_CTAS) {
        v5_f4_rad_pf_atom_cta<false>(desc, N, nat, B, T, mode, decode_k11_split(mode), bid, tid, sh.f4);
    }

    if ((mode & TR_MODE_RUN_ADAM) == 0) return;

    v5_sync_grids_bit31(expected, desc_ptr<uint32_t*>(desc, TD_GRID_BARRIER) + 4);
    v5_f5_adam_coherent_cta(desc, T, mode, bid, tid, DPA4C_V5_F45_BAR_THREADS, sh.f5);
}

/* Kernel #24: Opt-In Guarded Small-N (N<=16) F1+F2+F3a Fusion (DPA_TRAIN_V5_SMALL_FUSE=1, default OFF) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F123A_SMALL_THREADS)
void dpa4c_v5_f123a_small(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= N) return;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp_id   = tid >> 5;
    const int b         = idx / nat;
    const int a         = idx - b * nat;
    const int atom_base = b * nat;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;

    /* Phase 1: F1-W1 (384T, 2 CTA barriers, Bank 0) */
    f1_v5_w1_impl(desc, N, nat, emax, B, T, mode & ~TR_MODE_V5_PB_DUAL);

    if (N > 1) {
        v5_sync_grids_bit31(static_cast<unsigned int>(N), desc_ptr<uint32_t*>(desc, TD_GRID_BARRIER) + 0);
    } else {
        __syncthreads();
    }

    /* Phase 2: F2-Edge (tid < 128) || Energy Loss gE[b] (idx < B && warp_id == 4) */
    {
        __shared__ float  s_gi_ang[8][4];
        __shared__ float  s_gi_s0[8];
        __shared__ float  s_pf_gb[16][17];
        __shared__ float  s_gi_d0, s_gi_dp, s_amask;
        __shared__ int    s_fid, s_lo, s_hi, s_ti, s_skip_atom, s_is_single_atom;
        __shared__ double s_f_w[3][4];

        const volatile int32_t* batch_fids = reinterpret_cast<const volatile int32_t*>(desc_ptr<const int32_t*>(desc, TD_BATCH_FIDS));
        const gfloat* pf_c       = desc_ptr<const gfloat*>(desc, TD_PF_CACHE);
        const volatile float* v_gred = reinterpret_cast<const volatile float*>(desc_ptr<const float*>(desc, TD_G_RED));

        if (tid == 0) {
            int fid = batch_fids[b];
            s_fid = fid;
            int nt = is_merged ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid] + 0.5f) : nat;
            int skip_a = (is_merged && a >= nt) ? 1 : 0;
            s_skip_atom = skip_a;
            s_is_single_atom = (nt == 1) ? 1 : 0;
            if (skip_a) {
                fvec4 z4 = zero_v4();
                if (mode & TR_MODE_SAVE_FPRED) reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_F_PRED))[idx] = z4;
                if ((mode & TR_MODE_EVAL_ONLY) == 0) reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(desc, TD_GF))[idx] = z4;
            } else {
                int64_t roff = static_cast<int64_t>(fid) * (nat + 1) + a;
                const gint32* rp = desc_ptr<const gint32*>(desc, TD_ROW_PTR);
                s_lo    = rp[roff];
                s_hi    = rp[roff + 1];
                s_ti    = desc_ptr<const gint32*>(desc, TD_B_ATYPE)[idx];
                s_amask = desc_ptr<const gfloat*>(desc, TD_B_AMASK)[idx];
                int64_t gi_off = static_cast<int64_t>(idx) * 48;
                s_gi_d0 = v_gred[gi_off + 40];
                s_gi_dp = v_gred[gi_off + 41];
            }
        }
        if (tid < 40) {
            float gv = v_gred[static_cast<int64_t>(idx) * 48 + tid];
            if (tid < 32) s_gi_ang[tid >> 2][tid & 3] = gv;
            else          s_gi_s0[tid - 32] = gv;
        }
        {
            const int p_tot = T * T * 16;
            for (int q = tid; q < p_tot; q += DPA4C_V5_F123A_SMALL_THREADS) {
                s_pf_gb[q >> 4][q & 15] = pf_c[static_cast<int64_t>(q >> 4) * 192 + (q & 15)];
            }
        }
        __syncthreads();

        if (idx < B && warp_id == 4 && ((mode & TR_MODE_EVAL_ONLY) == 0)) {
            const int lane = tid & 31;
            const int fid_b = batch_fids[idx];
            const int nt_b  = is_merged
                ? static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid_b] + 0.5f)
                : nat;
            const volatile double* v_ae = reinterpret_cast<const volatile double*>(
                desc_ptr<const double*>(desc, TD_ATOM_E) + static_cast<int64_t>(idx) * nat
            );
            double es = (lane < nt_b) ? v_ae[lane] : 0.0;
            es = sum_32_f64(es);
            if (lane == 0) {
                double pe = static_cast<double>(
                    reinterpret_cast<const volatile TrainStepSnapshot*>(desc_ptr<const TrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT))->pref_e
                );
                double e_lbl = desc_ptr<const gdouble*>(desc, TD_ENERGY_LBL)[fid_b];
                double nat_f = static_cast<double>(nt_b);
                double e_coef = (nat_f > 0.0)
                    ? ((2.0 * pe) / (static_cast<double>(B) * nat_f))
                    : static_cast<double>(0.0f / 0.0f);
                desc_ptr<gfloat*>(desc, TD_GE)[idx] = static_cast<float>(e_coef * (es - e_lbl));
            }
        }
        if (!s_skip_atom) {
            v5_f2_edge_atom_body<true>(
                desc, idx, a, b, atom_base, nat, emax, B, T, mode,
                s_fid, s_lo, s_hi, s_ti, s_amask, s_gi_d0, s_gi_dp, (s_is_single_atom != 0),
                s_gi_ang, s_gi_s0, s_pf_gb, s_f_w, tid
            );
        }
    }

    if (N > 1) {
        v5_sync_grids_bit31(static_cast<unsigned int>(N), desc_ptr<uint32_t*>(desc, TD_GRID_BARRIER) + 0);
    } else {
        __syncthreads();
    }

    /* Phase 3: F3a-W1 (384T, 2 CTA barriers, coherent gF/gE reads, Bank 0) */
    f3a_v5_w1_impl<true>(desc, N, nat, emax, B, T, mode & ~TR_MODE_V5_PB_DUAL);
}

/* Kernel #25: Opt-In Guarded Small-N (N<=16) F3b4+F4+F5 Fusion (TILE=32 8-warp-active, 256T, default OFF) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3B45_SMALL_THREADS)
void dpa4c_v5_f3b45_small(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const unsigned int expected = static_cast<unsigned int>(DPA4C_V5_FIT_RO_CTAS + N);
    if (bid >= static_cast<int>(expected)) return;
    const int clean_mode = mode & ~TR_MODE_V5_PB_DUAL;

    __shared__ union {
        V5FitRoSh       fit_ro;
        V5F3bAtomSh32   atom;
        V5F4RadPfAtomSh f4;
        V5F5BarSh       f5;
    } sh;
    static_assert(sizeof(sh) <= 32768, "F3b45_small shared union must fit <= 32 KiB");

    /* Phase A: Fit/RO (bid 0..36) + Restored TILE=32 Atom Edge Bwd2 (bid 37..37+N-1, S=1) */
    if (bid < DPA4C_V5_FIT_RO_CTAS) {
        v5_fit_ro_wgrad_cta(desc, N, nat, B, clean_mode, bid, tid, sh.fit_ro);
    } else {
        const int row_out = bid - DPA4C_V5_FIT_RO_CTAS;
        if (row_out < N) {
            v5_f3b_atom_cta_256_t32(desc, N, nat, emax, B, T, clean_mode, 1, 0, 0, row_out, tid, sh.atom);
        }
    }

    v5_sync_grids_bit31(expected, desc_ptr<uint32_t*>(desc, TD_GRID_BARRIER) + 2);

    /* Phase B: Rad/PF/TE Reduction (bid 0..34, coherent reads of PARTIAL_RAD/PARTIAL_PF) */
    if (bid < DPA4C_V5_RAD_PF_CTAS) {
        v5_f4_rad_pf_atom_cta<true>(desc, N, nat, B, T, clean_mode, 1, bid, tid, sh.f4);
    }

    if ((clean_mode & TR_MODE_RUN_ADAM) == 0) return;

    v5_sync_grids_bit31(expected, desc_ptr<uint32_t*>(desc, TD_GRID_BARRIER) + 2);

    /* Phase C: F5 Adam + K4/PF Cache Rebuild (bid 0..36/37, 256T coherent reads) */
    const int f5_ctas = ((clean_mode & TR_MODE_V5_SKIP_INACT_TE) != 0)
        ? (DPA4C_V3_F5_GRID_CTAS - 1)
        : DPA4C_V3_F5_GRID_CTAS;
    if (bid < f5_ctas) {
        v5_f5_adam_coherent_cta(desc, T, clean_mode, bid, tid, DPA4C_V5_F3B45_SMALL_THREADS, sh.f5);
    }
}

/* Kernel #26: ABI 2614 F1-W1 (384T K02 -> 1-Warp Zero-Barrier FIT_W1_PK4 + Readout; 2 CTA barriers!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F1_W1_THREADS)
void dpa4c_v5_f1_w1(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_v5_w1_impl(desc, N, nat, emax, B, T, mode);
}

/* Kernel #27: ABI 2614 F3a-W1 (384T K07 -> 1-Warp Zero-Barrier FIT_W1_PK4 + Readout; 2 CTA barriers!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3A_W1_THREADS)
void dpa4c_v5_f3a_w1(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_v5_w1_impl<false>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #28: ABI 2614 F1-B2 (2 Atoms/CTA x 384T; 2x FIT_WT L2 reuse + 2 parallel readout_w32!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F1_B2_THREADS)
void dpa4c_v5_f1_b2(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_v5_bm_impl<2>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #29: ABI 2614 F3a-B2 (2 Atoms/CTA x 384T; 2x FIT_WT L2 reuse + 2 parallel readout_w32!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3A_B2_THREADS)
void dpa4c_v5_f3a_b2(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_v5_bm_impl<2>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #30: ABI 2614 F1-B4 (4 Atoms/CTA x 384T; 4x FIT_WT L2 reuse + 4 parallel readout_w32!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F1_B4_THREADS)
void dpa4c_v5_f1_b4(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f1_v5_bm_impl<4>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #31: ABI 2614 F3a-B4 (4 Atoms/CTA x 384T; 4x FIT_WT L2 reuse + 4 parallel readout_w32!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3A_B4_THREADS)
void dpa4c_v5_f3a_b4(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    f3a_v5_bm_impl<4>(desc, N, nat, emax, B, T, mode);
}

/* Kernel #32: ABI 2614 F3b4-Mix-Atom-128 (128T TILE=16 ALL-4-WARPS-ACTIVE, <=19 KiB LDS, occ=8 = 448 CTAs!) */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F3B4_128_THREADS)
void dpa4c_v5_f3b4_mix_atom_128(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int prof = decode_v5_prof(mode);
    if (prof == TR_V5_PROF_F3B4_FIT && bid >= DPA4C_V5_FIT_RO_CTAS) return;
    if (prof == TR_V5_PROF_F3B4_RAD && bid < DPA4C_V5_FIT_RO_CTAS) return;

    __shared__ union {
        V5FitRoSh128  fit_ro;
        V5F3bAtomSh16 atom;
    } sh;
    static_assert(sizeof(sh) <= 19456, "dpa4c_v5_f3b4_mix_atom_128 shared union must fit <= 19 KiB");

    if (bid < DPA4C_V5_FIT_RO_CTAS) {
        v5_fit_ro_wgrad_cta_128(desc, N, nat, B, mode, bid, tid, sh.fit_ro);
        return;
    }

    const int k11_split  = decode_k11_split(mode);
    const int shift_s    = decode_k11_shift(k11_split);
    const int split_mask = k11_split - 1;
    const int row_out    = bid - DPA4C_V5_FIT_RO_CTAS;
    v5_f3b_atom_cta_128_t16(desc, N, nat, emax, B, T, mode, k11_split, shift_s, split_mask, row_out, tid, sh.atom);
}

/* ===========================================================================
 * Kernel #33: ABI 2615 Disjoint CTA-45 Split F45_pb_split (49/50 x 384T, 0 grid barriers!)
 *   - Splits monolithic 30.5 us CTA-45 straggler into 4 parallel CTAs (45..48), <= 56 MPs = 1 wave!
 *   - 384T (12W), <= 29 KiB static LDS (< 32 KiB -> 2 CTAs/MP eligible), only 3..4 barriers on CTAs 45..48!
 *   - CTA map (49 active / 50 w/ inact TE):
 *       0..32  : Fit W0 (0..8), W1 (9..20), W2 (21..32) Adam src->dst (2/th) + FIT_WT[dst] K4 repack (384T!)
 *       33     : wa1/wa2/wp2/fit_b0..3/fit_w3 (425 params) Adam src->dst (0 barriers)
 *       34     : freqs[16] reduce N*S -> flat_g, stats[37], Adam src->dst
 *       35..44 : rad_w0[768] (8x96) + rad_w1[192] (2x96) (4T/col) -> flat_g, stats[38..47], Adam src->dst
 *       45     : pf_w0 rows 0..7   (768 elems, 2/th) -> stats[48], Adam src->dst (4 barriers)
 *       46     : pf_w0 rows 8..15  (768 elems, 2/th) -> stats[49], Adam src->dst (4 barriers)
 *       47     : pf_w1             (768 elems, 2/th) -> stats[50], Adam src->dst (3 barriers)
 *       48     : active type_emb   (T*8 elems)       -> stats[51], Adam src->dst + T_ACT_EMB[dst] (4 barriers)
 *       49     : inactive type_emb Adam src->dst (skipped when TR_MODE_V5_SKIP_INACT_TE)
 *   - Followed immediately (when TR_MODE_RUN_ADAM) by Kernel #34 dpa4c_v5_pf_cache_dst (P x 64T).
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(DPA4C_V5_F45_PB_SPLIT_THREADS)
void dpa4c_v5_f45_pb_split(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)emax;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (bid >= DPA4C_V5_F45_PB_SPLIT_GRID_CTAS) return;
    const int prof = decode_v5_prof(mode);
    if (prof == TR_V5_PROF_F45_FIT   && bid >= 34) return;
    if (prof == TR_V5_PROF_F45_RAD   && (bid < 34 || bid >= 45)) return;
    if (prof == TR_V5_PROF_F45_PF_TE && (bid < 45 || bid >= 49)) return;

    const gTrainConfig* cfg        = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gTrainStepSnapshot* snap = desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
    gTrainGradStats* stats         = desc_ptr<gTrainGradStats*>(desc, TD_GRAD_STATS);
    gfloat* flat_g                 = desc_ptr<gfloat*>(desc, TD_FLAT_G);

    const bool run_adam  = (mode & TR_MODE_RUN_ADAM) != 0;
    const bool zero_g    = (mode & TR_MODE_ZERO_GRAD) != 0;
    const bool is_merged = (mode & TR_MODE_IS_MERGED) != 0;
    const int  src_bank  = snap->pad0 & 1;
    const int  dst_bank  = src_bank ^ 1;
    const bool skip      = (snap->prev_nonfinite != 0);

    const gfloat* src_p = pb_flat_p(desc, src_bank);
    const gfloat* src_m = pb_flat_m(desc, src_bank);
    const gfloat* src_v = pb_flat_v(desc, src_bank);
    gfloat* dst_p       = pb_flat_p(desc, dst_bank);
    gfloat* dst_m       = pb_flat_m(desc, dst_bank);
    gfloat* dst_v       = pb_flat_v(desc, dst_bank);

    const float lr_f32       = snap->lr;
    const float step_size    = snap->step_size;
    const float inv_sqrt_bc2 = snap->inv_sqrt_bc2;
    const float beta1        = cfg->beta1;
    const float om_beta1     = cfg->om_beta1;
    const double beta2_64    = cfg->beta2_f64;
    const double om_beta2_64 = 1.0 - beta2_64;
    const float eps          = cfg->eps;
    const float wd           = cfg->weight_decay;
    const bool dec_wd        = (cfg->decoupled_wd != 0);

    __shared__ int      s_b_nacc[9];
    __shared__ int      s_tot_true;
    __shared__ double   s_nsq[12];
    __shared__ uint32_t s_bad[12];
    __shared__ union {
        float  tile[24][33];
        double freq_red[12][16];
        double rad_red[4][96];
        struct {
            double center[4][8];
            union {
                struct {
                    double pf_kred[2048];
                    double cen_kred[128];
                } k;
                float w0_src[1536];
            } stage;
            float pf_adj[16][136];
            float w1_src[768];
        } pf_r;
        struct {
            int32_t act_ids[DPA4C_TRAIN_MAX_T_ACT];
        } te;
    } u;
    static_assert(sizeof(u) <= 30720, "F45_pb_split shared union must fit <= 30 KiB");

    /* Publish sticky skip/step immediately when already nonfinite; normal pending bank (pb[1]=1) & step
     * advance are published by Kernel #34 (dpa4c_v5_pf_cache_dst) AFTER pf_cache[dst_bank] is rebuilt! */
    if (prof == TR_V5_PROF_NONE && run_adam && skip && bid == 0 && tid == 0) {
        desc_ptr<gint32*>(desc, TD_NONFINITE)[0] = 1;
        desc_ptr<gint32*>(desc, TD_PB_STATE)[1]  = 0;
        if ((mode & TR_MODE_INC_STEP) && snap->raw_step < 2147483647) {
            desc_ptr<gint32*>(desc, TD_STEP_IDX)[0] = snap->raw_step + 1;
        }
    }

    /* CTAs 0..32: Fit W0 (0..8), W1 (9..20), W2 (21..32) — 2 elems/th Adam src->dst + FIT_WT[dst] K4 */
    if (bid < 33) {
        if (!run_adam) return;
        gfloat* dst_fit_wt = pb_fit_wt(desc, dst_bank);
        gvec4* dst_wk4 = nullptr;
        gvec4* dst_wtk4 = nullptr;
        int base_off = 0, rows = 96, k_groups = 24, out_cols = 96, t_idx = 0;
        if (bid < 9) {
            t_idx = bid; base_off = cfg->off_fit_w0;
            dst_wk4  = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W0_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W0T_K4);
            rows = 70; k_groups = 18; out_cols = 72;
        } else if (bid < 21) {
            t_idx = bid - 9; base_off = cfg->off_fit_w1;
            dst_wk4  = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W1_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W1T_K4);
        } else {
            t_idx = bid - 21; base_off = cfg->off_fit_w2;
            dst_wk4  = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W2_K4);
            dst_wtk4 = reinterpret_cast<gvec4*>(dst_fit_wt + FIT_WT_OFF_W2T_K4);
        }
        const int tr = t_idx / 3, tc = t_idx - tr * 3;
        const int r_loc0 = tid >> 5, r_loc1 = r_loc0 + 12, c_loc = tid & 31;
        const int r_glb0 = tr * 24 + r_loc0, r_glb1 = tr * 24 + r_loc1, c_glb = tc * 32 + c_loc;
        if (skip) {
            if (zero_g) {
                if (r_glb0 < rows) flat_g[base_off + r_glb0 * 96 + c_glb] = 0.0f;
                if (r_glb1 < rows) flat_g[base_off + r_glb1 * 96 + c_glb] = 0.0f;
            }
            return;
        }
        if (r_glb0 < rows) {
            int o0 = base_off + r_glb0 * 96 + c_glb;
            u.tile[r_loc0][c_loc] = adam_update_elem_pb(
                o0, flat_g[o0], lr_f32, step_size, inv_sqrt_bc2,
                beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, false,
                src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
            );
        } else {
            u.tile[r_loc0][c_loc] = 0.0f;
        }
        if (r_glb1 < rows) {
            int o1 = base_off + r_glb1 * 96 + c_glb;
            u.tile[r_loc1][c_loc] = adam_update_elem_pb(
                o1, flat_g[o1], lr_f32, step_size, inv_sqrt_bc2,
                beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, false,
                src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
            );
        } else {
            u.tile[r_loc1][c_loc] = 0.0f;
        }
        __syncthreads();
        write_fit_k4_from_tile_24x32_768(u.tile, dst_wk4, dst_wtk4, tr, tc, k_groups, out_cols, tid);
        return;
    }

    /* CTA 33: wa1[16], wa2[16], wp2[8], fit_b0..2[288], fit_w3[96], fit_b3[1] = 425 params (0 barriers) */
    if (bid == 33) {
        if (!run_adam) return;
        for (int q = tid; q < 425; q += DPA4C_V5_F45_PB_SPLIT_THREADS) {
            int o;
            if      (q < 16)  o = cfg->off_wa1 + q;
            else if (q < 32)  o = cfg->off_wa2 + (q - 16);
            else if (q < 40)  o = cfg->off_wp2 + (q - 32);
            else if (q < 136) o = cfg->off_fit_b0 + (q - 40);
            else if (q < 232) o = cfg->off_fit_b1 + (q - 136);
            else if (q < 328) o = cfg->off_fit_b2 + (q - 232);
            else if (q < 424) o = cfg->off_fit_w3 + (q - 328);
            else              o = cfg->off_fit_b3;
            if (skip) {
                if (zero_g) flat_g[o] = 0.0f;
            } else {
                adam_update_elem_pb(
                    o, flat_g[o], lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, false,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
        }
        return;
    }

    /* CTA 49: Inactive type_emb (100% disjoint from CTA 48 active rows; skipped when SKIP_INACT_TE) */
    if (bid == 49) {
        if (!run_adam || ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0)) return;
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);
        if (tid < T) u.te.act_ids[tid] = type_ids[tid];
        __syncthreads();
        const int n_te = cfg->n_type_emb_elems;
        for (int q = tid; q < n_te; q += DPA4C_V5_F45_PB_SPLIT_THREADS) {
            int gt = q >> 3;
            bool is_act = false;
            for (int a = 0; a < T; ++a) {
                if (u.te.act_ids[a] == gt) { is_act = true; break; }
            }
            if (!is_act) {
                int o = cfg->off_type_emb + q;
                if (skip) {
                    if (zero_g) flat_g[o] = 0.0f;
                } else {
                    adam_update_elem_pb(
                        o, 0.0f, lr_f32, step_size, inv_sqrt_bc2,
                        beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, false,
                        src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                    );
                }
            }
        }
        return;
    }

    /* CTAs 34..48: Fast 0-barrier n_eff for B==1/non-merged; single-barrier prefix scan for merged B>1 */
    const int k11_split  = decode_k11_split(mode);
    const int shift_s    = decode_k11_shift(k11_split);
    const int split_mask = k11_split - 1;
    const bool dense_map = (!is_merged || B == 1);
    int n_eff;
    if (dense_map) {
        if (!is_merged) {
            n_eff = N;
        } else {
            int fid0 = desc_ptr<const gint32*>(desc, TD_BATCH_FIDS)[0];
            int nt = static_cast<int>(desc_ptr<const gfloat*>(desc, TD_NAT_TRUE_SRC)[fid0] + 0.5f);
            if (nt < 0) nt = 0;
            if (nt > nat) nt = nat;
            n_eff = nt;
        }
    } else {
        if (tid == 0) {
            v5_load_true_atoms(desc, N, nat, B, true, s_b_nacc, s_tot_true);
        }
        __syncthreads();
        n_eff = s_tot_true;
    }
    const int n_rad_rows = n_eff * k11_split;

    /* CTA 34 -> stats[37]: 16 FP64 freqs (24T/freq, balanced 12-warp sum) + Adam src->dst */
    if (bid == 34) {
        const int kg    = tid >> 4;  /* 0..23 */
        const int c_loc = tid & 15;  /* 0..15 */
        const gfloat* prad = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD);
        double acc = 0.0;
        for (int r = kg; r < n_rad_rows; r += 24) {
            int64_t rr = dense_map
                ? static_cast<int64_t>(r)
                : ((v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc) << shift_s) | (r & split_mask));
            acc += reinterpret_cast<const gdouble*>(prad + rr * 992)[c_loc];
        }
        acc += shfl_xor_f64(acc, 16);
        if ((tid & 16) == 0) u.freq_red[tid >> 5][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 16) {
            double s0 = (u.freq_red[0][tid] + u.freq_red[1][tid]) + (u.freq_red[2][tid]  + u.freq_red[3][tid]);
            double s1 = (u.freq_red[4][tid] + u.freq_red[5][tid]) + (u.freq_red[6][tid]  + u.freq_red[7][tid]);
            double s2 = (u.freq_red[8][tid] + u.freq_red[9][tid]) + (u.freq_red[10][tid] + u.freq_red[11][tid]);
            float gf = static_cast<float>((s0 + s1) + s2);
            int o = cfg->off_freqs + tid;
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, 0.0f);
            if (!run_adam) {
                flat_g[o] = gf;
            } else if (skip) {
                flat_g[o] = zero_g ? 0.0f : gf;
            } else {
                adam_update_elem_pb(
                    o, gf, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
        }
        emit_cta_grad_stats_w32_384(stats, 37, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* CTAs 35..44 -> stats[38..47]: rad_w0 (8x96) + rad_w1 (2x96) = 10 CTAs x 96 cols (4T/col!) */
    if (bid < 45) {
        const int rc    = bid - 35;  /* 0..9 */
        const int kg    = tid / 96;  /* 0..3 */
        const int c_loc = tid - kg * 96;
        const int cc    = rc * 96 + c_loc;
        const int col_f = 32 + cc;
        const gfloat* prad = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RAD);
        double acc = 0.0;
        if (dense_map) {
            int r = kg;
            for (; r + 12 < n_rad_rows; r += 16) {
                float v0 = prad[static_cast<int64_t>(r + 0)  * 992 + col_f];
                float v1 = prad[static_cast<int64_t>(r + 4)  * 992 + col_f];
                float v2 = prad[static_cast<int64_t>(r + 8)  * 992 + col_f];
                float v3 = prad[static_cast<int64_t>(r + 12) * 992 + col_f];
                acc += (static_cast<double>(v0) + static_cast<double>(v1))
                     + (static_cast<double>(v2) + static_cast<double>(v3));
            }
            for (; r < n_rad_rows; r += 4) acc += static_cast<double>(prad[static_cast<int64_t>(r) * 992 + col_f]);
        } else {
            for (int r = kg; r < n_rad_rows; r += 4) {
                int64_t ka = v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                int64_t rr = (ka << shift_s) | (r & split_mask);
                acc += static_cast<double>(prad[rr * 992 + col_f]);
            }
        }
        u.rad_red[kg][c_loc] = acc;
        __syncthreads();

        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < 96) {
            double sum = (u.rad_red[0][tid] + u.rad_red[1][tid]) + (u.rad_red[2][tid] + u.rad_red[3][tid]);
            float gf = static_cast<float>(sum);
            int o = (cc < 768) ? (cfg->off_rad_w0 + cc) : (cfg->off_rad_w1 + (cc - 768));
            l_nsq = static_cast<double>(gf) * gf;
            l_bad = check_bad_f32(gf, 0.0f);
            if (!run_adam) {
                flat_g[o] = gf;
            } else if (skip) {
                flat_g[o] = zero_g ? 0.0f : gf;
            } else {
                adam_update_elem_pb(
                    o, gf, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
        }
        emit_cta_grad_stats_w32_384(stats, 38 + rc, l_nsq, l_bad, tid, s_nsq, s_bad);
        return;
    }

    /* CTAs 45..48 -> stats[48..51]: 4-Way Disjoint PairFiLM + Active TE Split (3..4 barriers!)
     *   owner 0 (bid 45): pf_w0[0..767]     -> stats[48]
     *   owner 1 (bid 46): pf_w0[768..1535]  -> stats[49]
     *   owner 2 (bid 47): pf_w1[0..767]     -> stats[50]
     *   owner 3 (bid 48): active_te[T*8]    -> stats[51] + T_ACT_EMB[dst_bank] */
    {
        const int owner        = bid - 45;  /* 0, 1, 2, 3 (CTA-uniform) */
        const int P            = T * T;
        const gdouble* ppf     = desc_ptr<const gdouble*>(desc, TD_PARTIAL_PF);
        const gfloat* pro      = desc_ptr<const gfloat*>(desc, TD_PARTIAL_RO);
        const gint32* b_atype  = desc_ptr<const gint32*>(desc, TD_B_ATYPE);
        const gfloat* pf_cache = pb_pf_cache(desc, src_bank);
        const gint32* type_ids = desc_ptr<const gint32*>(desc, TD_TYPE_IDS);

        /* Stage 1: Warps 0..7 (256T) reduce PARTIAL_PF || Warps 8..11 (128T) reduce center (owner 3) or preload w1_src (owner 0,1)! */
        if (tid < 256) {
            if (T == 1) {
                const int g = tid >> 4, ch = tid & 15;
                double a00 = 0.0;
                #pragma unroll 2
                for (int r = g; r < n_rad_rows; r += 16) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    a00 += (b_atype[ka] == 0) ? ppf[rr * 16 + ch] : 0.0;
                }
                a00 += shfl_xor_f64(a00, 16);
                if ((tid & 16) == 0) u.pf_r.stage.k.pf_kred[(tid >> 5) * 16 + ch] = a00;
            } else if (T == 2) {
                const int g = tid >> 4, ch = tid & 15;
                double a00 = 0.0, a01 = 0.0, a10 = 0.0, a11 = 0.0;
                #pragma unroll 2
                for (int r = g; r < n_rad_rows; r += 16) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    int ar = b_atype[ka];
                    const gdouble* row = ppf + rr * 32 + ch;
                    double v0 = row[0], v1 = row[16];
                    bool m0 = (ar == 0), m1 = (ar == 1);
                    a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0;
                    a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0;
                }
                a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16);
                a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16);
                if ((tid & 16) == 0) {
                    int wb = (tid >> 5) * 4;
                    u.pf_r.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
                    u.pf_r.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
                    u.pf_r.stage.k.pf_kred[(wb + 2) * 16 + ch] = a10;
                    u.pf_r.stage.k.pf_kred[(wb + 3) * 16 + ch] = a11;
                }
            } else if (T == 3) {
                const int g = tid >> 4, ch = tid & 15;
                double a00 = 0.0, a01 = 0.0, a02 = 0.0;
                double a10 = 0.0, a11 = 0.0, a12 = 0.0;
                double a20 = 0.0, a21 = 0.0, a22 = 0.0;
                #pragma unroll 2
                for (int r = g; r < n_rad_rows; r += 16) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    int ar = b_atype[ka];
                    const gdouble* row = ppf + rr * 48 + ch;
                    double v0 = row[0], v1 = row[16], v2 = row[32];
                    bool m0 = (ar == 0), m1 = (ar == 1), m2 = (ar == 2);
                    a00 += m0 ? v0 : 0.0; a01 += m0 ? v1 : 0.0; a02 += m0 ? v2 : 0.0;
                    a10 += m1 ? v0 : 0.0; a11 += m1 ? v1 : 0.0; a12 += m1 ? v2 : 0.0;
                    a20 += m2 ? v0 : 0.0; a21 += m2 ? v1 : 0.0; a22 += m2 ? v2 : 0.0;
                }
                a00 += shfl_xor_f64(a00, 16); a01 += shfl_xor_f64(a01, 16); a02 += shfl_xor_f64(a02, 16);
                a10 += shfl_xor_f64(a10, 16); a11 += shfl_xor_f64(a11, 16); a12 += shfl_xor_f64(a12, 16);
                a20 += shfl_xor_f64(a20, 16); a21 += shfl_xor_f64(a21, 16); a22 += shfl_xor_f64(a22, 16);
                if ((tid & 16) == 0) {
                    int wb = (tid >> 5) * 9;
                    u.pf_r.stage.k.pf_kred[(wb + 0) * 16 + ch] = a00;
                    u.pf_r.stage.k.pf_kred[(wb + 1) * 16 + ch] = a01;
                    u.pf_r.stage.k.pf_kred[(wb + 2) * 16 + ch] = a02;
                    u.pf_r.stage.k.pf_kred[(wb + 3) * 16 + ch] = a10;
                    u.pf_r.stage.k.pf_kred[(wb + 4) * 16 + ch] = a11;
                    u.pf_r.stage.k.pf_kred[(wb + 5) * 16 + ch] = a12;
                    u.pf_r.stage.k.pf_kred[(wb + 6) * 16 + ch] = a20;
                    u.pf_r.stage.k.pf_kred[(wb + 7) * 16 + ch] = a21;
                    u.pf_r.stage.k.pf_kred[(wb + 8) * 16 + ch] = a22;
                }
            } else {
                const int g = tid >> 5, lane = tid & 31, b0 = lane >> 4, b1 = b0 + 2, ch = lane & 15;
                double x0 = 0.0, x1 = 0.0, x2 = 0.0, x3 = 0.0;
                double y0 = 0.0, y1 = 0.0, y2 = 0.0, y3 = 0.0;
                #pragma unroll 2
                for (int r = g; r < n_rad_rows; r += 8) {
                    int64_t ka = dense_map ? static_cast<int64_t>(r >> shift_s) : v5_map_true_atom(r >> shift_s, nat, B, true, s_b_nacc);
                    int64_t rr = dense_map ? static_cast<int64_t>(r) : ((ka << shift_s) | (r & split_mask));
                    int ar = b_atype[ka];
                    const gdouble* row = ppf + rr * 64 + ch;
                    double v0 = row[b0 * 16], v1 = row[b1 * 16];
                    x0 += (ar == 0) ? v0 : 0.0; y0 += (ar == 0) ? v1 : 0.0;
                    x1 += (ar == 1) ? v0 : 0.0; y1 += (ar == 1) ? v1 : 0.0;
                    x2 += (ar == 2) ? v0 : 0.0; y2 += (ar == 2) ? v1 : 0.0;
                    x3 += (ar == 3) ? v0 : 0.0; y3 += (ar == 3) ? v1 : 0.0;
                }
                int wb = g * 16;
                u.pf_r.stage.k.pf_kred[(wb + 0 * 4 + b0) * 16 + ch] = x0;
                u.pf_r.stage.k.pf_kred[(wb + 1 * 4 + b0) * 16 + ch] = x1;
                u.pf_r.stage.k.pf_kred[(wb + 2 * 4 + b0) * 16 + ch] = x2;
                u.pf_r.stage.k.pf_kred[(wb + 3 * 4 + b0) * 16 + ch] = x3;
                u.pf_r.stage.k.pf_kred[(wb + 0 * 4 + b1) * 16 + ch] = y0;
                u.pf_r.stage.k.pf_kred[(wb + 1 * 4 + b1) * 16 + ch] = y1;
                u.pf_r.stage.k.pf_kred[(wb + 2 * 4 + b1) * 16 + ch] = y2;
                u.pf_r.stage.k.pf_kred[(wb + 3 * 4 + b1) * 16 + ch] = y3;
            }
        } else if (owner == 3) {
            const int lt = tid - 256;  /* 0..127 */
            const int g  = lt >> 3;    /* 0..15 */
            const int ch = lt & 7;
            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
            #pragma unroll 4
            for (int k = g; k < n_eff; k += 16) {
                int64_t ka = dense_map ? static_cast<int64_t>(k) : v5_map_true_atom(k, nat, B, true, s_b_nacc);
                int ak = b_atype[ka];
                double v = static_cast<double>(pro[ka * 48 + 40 + ch]);
                c0 += (ak == 0) ? v : 0.0;
                if (T >= 2) c1 += (ak == 1) ? v : 0.0;
                if (T >= 3) c2 += (ak == 2) ? v : 0.0;
                if (T == 4) c3 += (ak == 3) ? v : 0.0;
            }
            c0 += shfl_xor_f64(c0, 8); c0 += shfl_xor_f64(c0, 16);
            if (T >= 2) { c1 += shfl_xor_f64(c1, 8); c1 += shfl_xor_f64(c1, 16); }
            if (T >= 3) { c2 += shfl_xor_f64(c2, 8); c2 += shfl_xor_f64(c2, 16); }
            if (T == 4) { c3 += shfl_xor_f64(c3, 8); c3 += shfl_xor_f64(c3, 16); }
            if ((lt & 31) < 8) {
                int w = lt >> 5;  /* 0..3 */
                u.pf_r.stage.k.cen_kred[(w * 4 + 0) * 8 + ch] = c0;
                if (T >= 2) u.pf_r.stage.k.cen_kred[(w * 4 + 1) * 8 + ch] = c1;
                if (T >= 3) u.pf_r.stage.k.cen_kred[(w * 4 + 2) * 8 + ch] = c2;
                if (T == 4) u.pf_r.stage.k.cen_kred[(w * 4 + 3) * 8 + ch] = c3;
            }
        } else if (owner < 2) {
            const int lt = tid - 256;  /* 0..127 */
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                u.pf_r.w1_src[j * 128 + lt] = src_p[cfg->off_pf_w1 + j * 128 + lt];
            }
        }
        __syncthreads();  /* Barrier #1 */

        /* Stage 2: Fused 8-warp fold -> pf_adj[112..135] (+ center fold & w1_src preload for owner 3) */
        if (tid < P * 8) {
            const int p = tid >> 3, c = tid & 7;
            const int b0 = p * 16 + c, b1 = b0 + 8;
            const int sP = P * 16;
            double s_gam = ((u.pf_r.stage.k.pf_kred[0 * sP + b0] + u.pf_r.stage.k.pf_kred[1 * sP + b0])
                          + (u.pf_r.stage.k.pf_kred[2 * sP + b0] + u.pf_r.stage.k.pf_kred[3 * sP + b0]))
                         + ((u.pf_r.stage.k.pf_kred[4 * sP + b0] + u.pf_r.stage.k.pf_kred[5 * sP + b0])
                          + (u.pf_r.stage.k.pf_kred[6 * sP + b0] + u.pf_r.stage.k.pf_kred[7 * sP + b0]));
            double s_bet = ((u.pf_r.stage.k.pf_kred[0 * sP + b1] + u.pf_r.stage.k.pf_kred[1 * sP + b1])
                          + (u.pf_r.stage.k.pf_kred[2 * sP + b1] + u.pf_r.stage.k.pf_kred[3 * sP + b1]))
                         + ((u.pf_r.stage.k.pf_kred[4 * sP + b1] + u.pf_r.stage.k.pf_kred[5 * sP + b1])
                          + (u.pf_r.stage.k.pf_kred[6 * sP + b1] + u.pf_r.stage.k.pf_kred[7 * sP + b1]));
            float fgam = static_cast<float>(s_gam);
            float fbet = static_cast<float>(s_bet);
            const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
            float th_s = pfc[176 + c], th_d = pfc[184 + c];
            u.pf_r.pf_adj[p][112 + c] = fgam * 0.1f * (1.0f - th_s * th_s);
            u.pf_r.pf_adj[p][120 + c] = fbet * 0.1f * (1.0f - th_d * th_d);
            u.pf_r.pf_adj[p][128 + c] = fbet;
        } else if (owner == 3 && tid >= 128 && tid < 128 + T * 8) {
            const int lt = tid - 128, a = lt >> 3, ch = lt & 7;
            u.pf_r.center[a][ch] = (u.pf_r.stage.k.cen_kred[(0 * 4 + a) * 8 + ch] + u.pf_r.stage.k.cen_kred[(1 * 4 + a) * 8 + ch])
                                 + (u.pf_r.stage.k.cen_kred[(2 * 4 + a) * 8 + ch] + u.pf_r.stage.k.cen_kred[(3 * 4 + a) * 8 + ch]);
        }
        if (owner == 3) {
            u.pf_r.w1_src[tid]       = src_p[cfg->off_pf_w1 + tid];
            u.pf_r.w1_src[tid + 384] = src_p[cfg->off_pf_w1 + tid + 384];
        }
        __syncthreads();  /* Barrier #2 */

        /* Owner 2 (CTA 47 -> stats[50]): pf_w1[768] (2 elems/th, skips dh/dz/w0 completely -> 3 barriers!) */
        if (owner == 2) {
            const int q0 = tid, q1 = tid + 384;
            const int r0 = q0 >> 4, c0 = q0 & 15;
            const int r1 = q1 >> 4, c1 = q1 & 15;
            double a0 = 0.0, a1 = 0.0;
            for (int p = 0; p < P; ++p) {
                const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
                a0 += static_cast<double>(pfc[128 + r0]) * static_cast<double>(u.pf_r.pf_adj[p][112 + c0]);
                a1 += static_cast<double>(pfc[128 + r1]) * static_cast<double>(u.pf_r.pf_adj[p][112 + c1]);
            }
            float g0 = static_cast<float>(a0), g1 = static_cast<float>(a1);
            double l_nsq = static_cast<double>(g0) * g0 + static_cast<double>(g1) * g1;
            uint32_t l_bad = check_bad_f32(g0, 0.0f) | check_bad_f32(g1, 0.0f);
            const int o0 = cfg->off_pf_w1 + q0, o1 = cfg->off_pf_w1 + q1;
            if (!run_adam) {
                flat_g[o0] = g0; flat_g[o1] = g1;
            } else if (skip) {
                flat_g[o0] = zero_g ? 0.0f : g0;
                flat_g[o1] = zero_g ? 0.0f : g1;
            } else {
                adam_update_elem_pb(
                    o0, g0, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
                adam_update_elem_pb(
                    o1, g1, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
            emit_cta_grad_stats_w32_384(stats, 50, l_nsq, l_bad, tid, s_nsq, s_bad);
            return;
        }

        /* Stage 3 (owners 0, 1, 3): dh -> pf_adj[16..111] (+ stage.w0_src preload for owner 3; stage.k dead!) */
        for (int q = tid; q < P * 48; q += DPA4C_V5_F45_PB_SPLIT_THREADS) {
            int p = q / 48, h = q - p * 48;
            const float* w1   = u.pf_r.w1_src + h * 16;
            const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
            float dh = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                dh = fmaf(u.pf_r.pf_adj[p][112 + c], w1[c], fmaf(u.pf_r.pf_adj[p][120 + c], w1[8 + c], dh));
            }
            float g = pfc[32 + h], v = pfc[80 + h];
            float sig = sigmoid_f32(g);
            u.pf_r.pf_adj[p][16 + h] = dh * v * (sig * (1.0f + g * (1.0f - sig)));
            u.pf_r.pf_adj[p][64 + h] = dh * (g * sig);
        }
        if (owner == 3) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u.pf_r.stage.w0_src[j * 384 + tid] = src_p[cfg->off_pf_w0 + j * 384 + tid];
            }
        }
        __syncthreads();  /* Barrier #3 */

        /* Owners 0, 1 (CTAs 45, 46 -> stats[48, 49]): pf_w0[0..767] / pf_w0[768..1535] (2 elems/th -> 4 barriers!) */
        if (owner < 2) {
            const int base_q = owner * 768;
            const int q0 = base_q + tid, q1 = base_q + tid + 384;
            const int r0 = q0 / 96, c0 = q0 - r0 * 96;
            const int r1 = q1 / 96, c1 = q1 - r1 * 96;
            double a0 = 0.0, a1 = 0.0;
            for (int p = 0; p < P; ++p) {
                const gfloat* pfc = pf_cache + static_cast<int64_t>(p) * 192;
                a0 += static_cast<double>(pfc[16 + r0]) * static_cast<double>(u.pf_r.pf_adj[p][16 + c0]);
                a1 += static_cast<double>(pfc[16 + r1]) * static_cast<double>(u.pf_r.pf_adj[p][16 + c1]);
            }
            float g0 = static_cast<float>(a0), g1 = static_cast<float>(a1);
            double l_nsq = static_cast<double>(g0) * g0 + static_cast<double>(g1) * g1;
            uint32_t l_bad = check_bad_f32(g0, 0.0f) | check_bad_f32(g1, 0.0f);
            const int o0 = cfg->off_pf_w0 + q0, o1 = cfg->off_pf_w0 + q1;
            if (!run_adam) {
                flat_g[o0] = g0; flat_g[o1] = g1;
            } else if (skip) {
                flat_g[o0] = zero_g ? 0.0f : g0;
                flat_g[o1] = zero_g ? 0.0f : g1;
            } else {
                adam_update_elem_pb(
                    o0, g0, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
                adam_update_elem_pb(
                    o1, g1, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
            }
            emit_cta_grad_stats_w32_384(stats, 48 + owner, l_nsq, l_bad, tid, s_nsq, s_bad);
            return;
        }

        /* Owner 3 (CTA 48 -> stats[51]): Direct Warp-0 dz + active type_emb Adam + T_ACT_EMB[dst] (4 barriers!) */
        double l_nsq = 0.0;
        uint32_t l_bad = 0u;
        if (tid < T * 8) {
            const int a = tid >> 3, c = tid & 7;
            const float* w0_a = u.pf_r.stage.w0_src + c * 96;
            const float* w0_b = u.pf_r.stage.w0_src + (8 + c) * 96;
            double ate = u.pf_r.center[a][c];
            for (int b_t = 0; b_t < T; ++b_t) {
                int p_ab = a * T + b_t, p_ba = b_t * T + a;
                float dz_ab = 0.0f, dz_ba = 0.0f;
                #pragma unroll 4
                for (int h = 0; h < 48; ++h) {
                    dz_ab = fmaf(u.pf_r.pf_adj[p_ab][16 + h], w0_a[h], fmaf(u.pf_r.pf_adj[p_ab][64 + h], w0_a[48 + h], dz_ab));
                    dz_ba = fmaf(u.pf_r.pf_adj[p_ba][16 + h], w0_b[h], fmaf(u.pf_r.pf_adj[p_ba][64 + h], w0_b[48 + h], dz_ba));
                }
                ate += static_cast<double>(u.pf_r.pf_adj[p_ab][128 + c])
                     + static_cast<double>(dz_ab)
                     + static_cast<double>(u.pf_r.pf_adj[p_ba][128 + c])
                     + static_cast<double>(dz_ba);
            }
            float g_te = static_cast<float>(ate);
            int ga = type_ids[a];
            int o  = cfg->off_type_emb + ga * 8 + c;
            l_nsq = static_cast<double>(g_te) * g_te;
            l_bad = check_bad_f32(g_te, 0.0f);
            if (!run_adam) {
                flat_g[o] = g_te;
            } else if (skip) {
                flat_g[o] = zero_g ? 0.0f : g_te;
            } else {
                float tv = adam_update_elem_pb(
                    o, g_te, lr_f32, step_size, inv_sqrt_bc2,
                    beta1, om_beta1, beta2_64, om_beta2_64, eps, wd, dec_wd, zero_g, true,
                    src_p, src_m, src_v, dst_p, dst_m, dst_v, flat_g
                );
                pb_t_act_emb(desc, dst_bank)[tid] = tv;
            }
        }
        emit_cta_grad_stats_w32_384(stats, 51, l_nsq, l_bad, tid, s_nsq, s_bad);
    }
}

/* ===========================================================================
 * Kernel #34: ABI 2615 Dedicated Dst-Bank PairFiLM Cache Builder (P = T*T CTAs x 64T, 0 grid barriers!)
 *   - Runs immediately after Kernel #33 when TR_MODE_RUN_ADAM is set (hardware kernel boundary -> 100% L2 coherent!)
 *   - Bit-exact to K00 (same 16-FMA L1 + pf_l2_split_k4_w32 L2); 256 B static LDS!
 * =========================================================================== */
extern "C" __global__ __launch_bounds__(DPA4C_V5_PF_CACHE_DST_THREADS)
void dpa4c_v5_pf_cache_dst(
    const uint64_t* __restrict__ desc,
    int N, int nat, int emax, int B, int T, int mode
) {
    (void)N; (void)nat; (void)emax; (void)B;
    const int pair = static_cast<int>(blockIdx.x);
    if (pair >= T * T) return;
    if ((mode & TR_MODE_RUN_ADAM) == 0) return;
    const gTrainStepSnapshot* snap = desc_ptr<const gTrainStepSnapshot*>(desc, TD_STEP_SNAPSHOT);
    if (snap->prev_nonfinite != 0) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int dst_bank = (snap->pad0 & 1) ^ 1;
    const gTrainConfig* cfg = desc_ptr<const gTrainConfig*>(desc, TD_CONFIG);
    const gfloat* dst_p     = pb_flat_p(desc, dst_bank);
    const gfloat* dst_te    = pb_t_act_emb(desc, dst_bank);
    gfloat* dst_pfc         = pb_pf_cache(desc, dst_bank) + static_cast<int64_t>(pair) * 192;

    __shared__ float s_z[16];
    __shared__ float s_h[48];

    const int a = pair / T;
    const int b = pair - a * T;
    if (tid < 8) {
        float ta = dst_te[a * 8 + tid];
        s_z[tid] = ta;
        dst_pfc[16 + tid] = ta;
    } else if (tid < 16) {
        float tb = dst_te[b * 8 + (tid - 8)];
        s_z[tid] = tb;
        dst_pfc[16 + tid] = tb;
    }
    __syncthreads();

    if (tid < 48) {
        const gfloat* w0 = dst_p + cfg->off_pf_w0;
        float g = 0.0f, v = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float zk = s_z[k];
            g = fmaf(zk, w0[k * 96 + tid],      g);
            v = fmaf(zk, w0[k * 96 + 48 + tid], v);
        }
        float h = (g * sigmoid_f32(g)) * v;
        s_h[tid] = h;
        dst_pfc[32 + tid]  = g;
        dst_pfc[80 + tid]  = v;
        dst_pfc[128 + tid] = h;
    }
    __syncthreads();

    if (tid < 32) {
        pf_l2_split_k4_w32(s_h, dst_p + cfg->off_pf_w1, s_z, s_z + 8, dst_pfc, tid);
    }

    /* Publish pending provisional bank & step advance ONLY once PF_CACHE[dst_bank] is complete (0 stale-cache window!) */
    if ((mode & TR_MODE_V5_PROF_MASK) == 0 && pair == 0 && tid == 0) {
        desc_ptr<gint32*>(desc, TD_PB_STATE)[1] = 1;
        if ((mode & TR_MODE_INC_STEP) && snap->raw_step < 2147483647) {
            desc_ptr<gint32*>(desc, TD_STEP_IDX)[0] = snap->raw_step + 1;
        }
    }
}
