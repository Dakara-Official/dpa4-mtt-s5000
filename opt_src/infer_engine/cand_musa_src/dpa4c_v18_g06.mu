// ABI 2708 Group 16: Certified :v19 G06-L (N=3456) & G06-M (N=864) Breakthrough Kernels (mp_31).
//
// Units (-DV18_G06_UNIT=1..12):
//   G06-L (N=3456, CAP<=64, T<=2, NS<=1024) — 3L Championship Split (56.82 us Wave-2, +1.05% vs RC1, 5/5 ABBA):
//     1: v18_g06l_k1_p1rsq_cub      (128T, 4a/CTA, SPLINE_TAB, K_NOLICM, AY 64r [60r], 5136B LDS)
//     2: v18_g06l_s1_48w_rt         (768T, 64a/CTA, 54 CTAs, LSO=true, vecro 90r, 159744B 2-Buf LDS, sq=66, runtime eflag -> dw_e0e1==0)
//     3: v18_g06l_k3_s16_pkt_f0     (128T, 8a/CTA, LSO=true, fpc=fast, AY 96r, 1808B LDS, v2f32 cross_dot, tape BAOAB)
//     4: v18_g06l_k3_s16_pkt_f1     (128T, 8a/CTA, LSO=true, fpc=fast, AY 96r, 1808B LDS, final force+RNG advance)
//     5: v18_g06l_k3_s16_pkt_efv_v0 (128T, 8a/CTA, LSO=true, fpc=fast, 1808B LDS, 0-bit identical force to f0/f1)
//     6: v18_g06l_k3_s16_pkt_efv_v1 (128T, 8a/CTA, LSO=true, fpc=fast, 1808B LDS, 0-bit identical force + strict FP64 VIR_SOA)
//   G06-M (N=864, CAP<=64, T<=2, NS<=1024) — 2L Mega-Fused 3-slice x 6-term fp16x6 SQMMA 1b + O16 Cubic+rsqrt (~37.5 us, +19%):
//     7: v18_g06m_k12_sq54_1b_e0    (512T, 16a/CTA, 54 CTAs, LSO=true, 133r, 90112B FULL L1D, sq=66, regular MD eflag=0)
//     8: v18_g06m_k12_sq54_1b_e1    (512T, 16a/CTA, 54 CTAs, LSO=true, 133r, 90112B FULL L1D, sq=66, FP64 atom_e, dw_e0e1==0)
//     9: v18_g06m_k3_o16_cub_f0     (128T, 4a/CTA, LSO=true, AY 96r, tape BAOAB)
//    10: v18_g06m_k3_o16_cub_f1     (128T, 4a/CTA, LSO=true, AY 96r, final force+RNG advance)
//    11: v18_g06m_k3_o16_cub_efv_v0 (128T, 4a/CTA, LSO=true, 0-bit identical force to f0/f1)
//    12: v18_g06m_k3_o16_cub_efv_v1 (128T, 4a/CTA, LSO=true, 0-bit identical force + strict FP64 VIR_SOA)

#ifndef V18_G06_UNIT
#error "dpa4c_v18_g06.mu requires -DV18_G06_UNIT=1..12"
#endif

#if V18_G06_UNIT == 1 || (V18_G06_UNIT >= 3 && V18_G06_UNIT <= 6) || (V18_G06_UNIT >= 9 && V18_G06_UNIT <= 12)
#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")
#else
#define V7_GROUP 13
#define DPA4C_G13_UNIT 99
#include "dpa4c_v12_k2_v14.mu"
#include <musa.h>
#endif

extern "C" __device__ fvec2 v18g06_fma2(fvec2, fvec2, fvec2) asm("llvm.fma.v2f32");

namespace v18g06 {

// 9 KiB hot-zone radial packet decoder (P = env * p, l1 pc_word mantissa packing)
namespace pkt9k {
__device__ __forceinline__ int lookup(float r, float& s) {
    #pragma clang fp contract(off)
    float z = fminf(6.0f, fmaxf(r, 0.0f));
    bool fine = z < 1.5f;
    int row = int(z * (fine ? 1024.0f : 16.0f));
    if (!fine && row == 96) row = 95;
    s = fmaf(-float(row), fine ? 0x1p-10f : 0x1p-4f, z);
    return row + (fine ? 72 : -24);
}
__device__ __forceinline__ float word_d(float w) {
    unsigned a = unsigned(__float_as_int(w));
    return __int_as_float(int(0x4b000000u | (a >> 16))) - 8404992.0f;
}
__device__ __forceinline__ float word_e(float w) {
    unsigned b = unsigned(__float_as_int(w));
    return __int_as_float(int(0x4b000000u | (b & 65535u))) - 8421376.0f;
}
__device__ __forceinline__ float value(fvec4 q, int row, float s) {
    #pragma clang fp contract(off)
    float s2 = s * s;
    float es = row < 72 ? (s2 * s2) * 0x1p-8f : 0x1p-28f;
    float ds = s * (row < 72 ? 0x1p-7f : 8.0f);
    float d = word_d(q.w), e = word_e(q.w);
    return fmaf(e, es, fmaf(fmaf(fmaf(d, ds, q.z), s, q.y), s, q.x));
}
__device__ __forceinline__ float derivative(fvec4 q, int row, float s) {
    #pragma clang fp contract(off)
    float es = row < 72 ? ((4.0f * s) * (s * s)) * 0x1p-8f : 0.0f;
    float ds = (1.5f * s) * (row < 72 ? 0x1p-7f : 8.0f);
    float d = word_d(q.w), e = word_e(q.w);
    return fmaf(e, es, fmaf(fmaf(d, ds, q.z), 2.0f * s, q.y));
}
} // namespace pkt9k

__device__ __forceinline__ fvec2 cross_dot(fvec4 g, const float* x, const float* dx) {
    #pragma clang fp contract(fast)
    fvec2 z = fvec2{x[3], dx[3]} * fvec2{g.w, g.w};
    z = v18g06_fma2(fvec2{g.z, g.z}, fvec2{x[2], dx[2]}, z);
    z = v18g06_fma2(fvec2{g.y, g.y}, fvec2{x[1], dx[1]}, z);
    return v18g06_fma2(fvec2{g.x, g.x}, fvec2{x[0], dx[0]}, z);
}

__device__ __forceinline__ int cub_lookup(float r, float& s) {
    #pragma clang fp contract(off)
    const float x = fminf(fmaxf(r, 0.0f), 6.0f);
    const bool fine = x < 1.0f;
    const float h = fine ? SPLINE_FINE_H : SPLINE_H;
    const float inv_h = fine ? SPLINE_FINE_INV : SPLINE_INV_H;
    const int last = fine ? (SPLINE_FINE_M - 1) : (SPLINE_M - 1);
    int b = static_cast<int>(x * inv_h);
    b = b > last ? last : b;
    const float f = fmaf(-static_cast<float>(b), h, x);
    const bool prev = f < 0.0f;
    b -= int(prev);
    s = f + (prev ? h : 0.0f);
    return (fine ? SPLINE_M : 0) + (b < 0 ? 0 : b);
}

__device__ __forceinline__ float env_only_fast(float r) {
    #pragma clang fp contract(fast)
    float u = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float t = 1.0f - u, u2 = u * u;
    return (u2 * u2) * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
}

// ============================================================================
// UNIT 1: G06-L 60r AY64 2-Pass LDS-Split Standalone K1 (SPLINE_TAB + rsqrt)
// ============================================================================
#if V18_G06_UNIT == 1
__device__ __forceinline__ void add10_k1(lowreg::Angular& acc, float h, float a, float f, float cp, float gp) {
    float hp = __shfl_xor_sync(0xffffffffu, h, 1);
    acc.a = fmaf(h, a, fmaf(hp, cp, acc.a));
    acc.b = fmaf(h, f, fmaf(hp, gp, acc.b));
}

__device__ __forceinline__ void g06l_k1_p1rsq_cub_core(
    const double* __restrict__ x, const int32_t* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const uint64_t* __restrict__ D, int* __restrict__ err, const gvec4* __restrict__ rad_tab,
    int n, int types, int cap, int ns
) {
    using namespace lowreg;
    constexpr Word full = 0xffffffffu;
    constexpr int W_CTA = 4;
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31;
    const int i = int(blockIdx.x) * W_CTA + w;

    if (types < 1 || Word(types) > 4u || n < 1 || n > 16384 || ns < 1 || ns > 1024 || cap < 1 || cap > 64) {
        if (!tid && err) atomicMax(err, 1);
        return;
    }

    __shared__ __align__(16) struct alignas(16) {
        float sc[16][8];
        float sh[16][8];
        fvec4 edge[W_CTA][64];
    } tile;

    const auto sc_g = desc_ptr<const gfloat*>(D, DESC_SCALE8);
    const auto sh_g = desc_ptr<const gfloat*>(D, DESC_SHIFT8);
    if (tid < 8 * types * types) {
        tile.sc[tid >> 3][tid & 7] = sc_g[tid];
        tile.sh[tid >> 3][tid & 7] = sh_g[tid];
    }
    __syncthreads_lm();
    if (i >= n) return;

    int ti = type[i], count = cnt[i];
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane && err) atomicMax(err, 1);
        ti = count = 0;
    }

    const auto geom16  = desc_ptr<gvec4*>(D, DESC_EDGE_DR);
    const auto act_cnt = desc_ptr<gint32*>(D, DESC_ACT_CNT);
    const auto red_g   = desc_ptr<gfloat*>(D, DESC_RED);
    const int stride   = 1 + (ns >> 16);

    const int64_t row = int64_t(i) * cap;
    const double xi = x[3 * int64_t(i) + 0];
    const double yi = x[3 * int64_t(i) + 1];
    const double zi = x[3 * int64_t(i) + 2];
    const Word below = (1u << lane) - 1;

    int active = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        const int p = base + lane;
        Word tag = (p < count) ? Word(nbr[row + p]) : 0u;
        int j = int(tag >> 10), sid = int(tag & 1023u);
        bool valid = (p < count) && (j < n) && (sid < ns);
        if (p < count && !valid && err) atomicMax(err, 1);
        double vx64 = 0.0, vy64 = 0.0, vz64 = 0.0;
        {
            #pragma clang fp contract(off)
            if (valid) {
                const int64_t j64 = int64_t(j);
                vx64 = (x[3 * j64 + 0] - xi) + shifts[3 * sid + 0];
                vy64 = (x[3 * j64 + 1] - yi) + shifts[3 * sid + 1];
                vz64 = (x[3 * j64 + 2] - zi) + shifts[3 * sid + 2];
            }
        }
        float dx = float(vx64), dy = float(vy64), dz = float(vz64);
        float r2f = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        bool keep = valid && (r2f > 0.0f) && (r2f <= 36.0f);
        Word mask = __ballot_sync(full, keep);
        if (keep) {
            int tj = type[j];
            if (Word(tj) >= Word(types)) { if (err) atomicMax(err, 1); tj = 0; }
            int dst = active + __popc(mask & below);
            int word = int(tag & 0xffffffu) | (tj << 24);
            geom16[row + dst] = fvec4{dx, dy, dz, __int_as_float(word)};
            float norm2 = r2f + 1.0e-14f;
            float inv = __musa_rsqrt_rn_f(norm2);
            float r = norm2 * inv;
            float ux = dx * inv, uy = dy * inv, uz = dz * inv;
            int r_pk = (__float_as_int(r) & ~3) | (tj & 3);
            if (dst < 64) tile.edge[w][dst] = fvec4{ux, uy, uz, __int_as_float(r_pk)};
        }
        active += __popc(mask);
    }
    if (!lane) act_cnt[i] = active;
    __syncwarp(full);
    asm volatile("" ::: "memory");

    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0.0f, den2 = 0.0f;

    #pragma unroll 1
    for (int base = 0; base < active; base += 32) {
        const int eidx = base + lane;
        const bool ok = (eidx < active);
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        fvec4 b{};
        if (ok) {
            fvec4 ed = tile.edge[w][eidx];
            ux = ed.x; uy = ed.y; uz = ed.z;
            int r_pk = __float_as_int(ed.w);
            int tj = r_pk & 3;
            float r = __int_as_float(r_pk & ~3);
            float e = env_only_fast(r), e2 = e * e;
            den += e2; den2 = fmaf(e2, e2, den2);
            float sp;
            int bin = cub_lookup(r, sp);
            int ij = ti * types + tj;
            const gvec4* qbase = rad_tab + 8 * bin;
            #pragma unroll 1
            for (int pair = 0; pair < 4; ++pair) {
                fvec4 q0 = qbase[2 * pair], q1 = qbase[2 * pair + stride];
                float p0 = fmaf(fmaf(fmaf(q0.w, sp, q0.z), sp, q0.y), sp, q0.x);
                float p1 = fmaf(fmaf(fmaf(q1.w, sp, q1.z), sp, q1.y), sp, q1.x);
                float av = e * fmaf(p0, tile.sc[ij][2 * pair],     tile.sh[ij][2 * pair]);
                float dv = e * fmaf(p1, tile.sc[ij][2 * pair + 1], tile.sh[ij][2 * pair + 1]);
                float xv = lo.x + av, yv = lo.y + dv;
                lo = fvec4{lo.z, lo.w, hi.x, hi.y};
                hi = fvec4{hi.z, hi.w, xv, yv};
                if (pair < 2) b = fvec4{b.z, b.w, av * e, dv * e};
            }
        }
        asm volatile("" ::: "memory");
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        float cp = __shfl_xor_sync(full, c, 1);
        float gp = __shfl_xor_sync(full, g, 1);
        add10_k1(h0, ux, a, f, cp, gp);
        add10_k1(h1, uy, a, f, cp, gp);
        add10_k1(h2, uz, a, f, cp, gp);
        asm volatile("" ::: "memory");
        add10_k1(h3, harmonic_lane(3, ux, uy, uz), a, f, cp, gp);
        add10_k1(h4, harmonic_lane(4, ux, uy, uz), a, f, cp, gp);
        add10_k1(h5, harmonic_lane(5, ux, uy, uz), a, f, cp, gp);
        asm volatile("" ::: "memory");
        add10_k1(h6, harmonic_lane(6, ux, uy, uz), a, f, cp, gp);
        add10_k1(h7, harmonic_lane(7, ux, uy, uz), a, f, cp, gp);
    }

    float sv = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(full, density, 2);
    density += __shfl_xor_sync(full, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane), v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(sv, density, lane);
    float ang = fold_pair_xor<16>(u, v, lane);
    sd += __shfl_xor_sync(full, sd, 16);
    gfloat* rdst = red_g + 48 * int64_t(i);
    rdst[lane] = ang;
    if (lane < 16) rdst[32 + lane] = (lane < 10) ? sd : 0.0f;
}
#endif // UNIT 1

// ============================================================================
// SHARED 3-SLICE x 6-TERM fp16x6 SQMMA PRIMITIVES (Units 2, 7, 8)
// ============================================================================
#if V18_G06_UNIT == 2 || V18_G06_UNIT == 7 || V18_G06_UNIT == 8
using namespace k2ro;
#define SQD __device__ __forceinline__
using I2  = int __attribute__((ext_vector_type(2), aligned(8), may_alias));
using I4  = int __attribute__((ext_vector_type(4), aligned(16), may_alias));
using H2  = _Float16 __attribute__((ext_vector_type(2)));
using F2  = float __attribute__((ext_vector_type(2)));
using F4  = float __attribute__((ext_vector_type(4), aligned(16), may_alias));
using GI4 = I4 __attribute__((address_space(1)));
using GF  = float __attribute__((address_space(1)));
using GI  = int __attribute__((address_space(1)));
using GD  = double __attribute__((address_space(1)));

template<int V> struct IntTag { static constexpr int value = V; };
struct alignas(8) HalfPair { int hi, mid, lo; };
struct alignas(32) X6Acc { float f[8]; };
struct X6Diag { X6Acc hi, mid, lo; };
using V2F4 = F4[2];
using OverlayBack = AzBackQ;

constexpr int AW_PAD = 3584; // 57,344 B = 14 * 4096 B exact 4096B alignment!

struct alignas(16) SharedROWeights {
    float a1[16];
    float a2[16];
    float wp2[8];
};
SQD void stage_ro_weights(SharedROWeights& dst, const uint64_t* D, int tid) {
    if (tid < 40) {
        const auto a1 = desc_ptr<const gfloat*>(D, DESC_A1);
        const auto a2 = desc_ptr<const gfloat*>(D, DESC_A2);
        const auto wp2 = desc_ptr<const gfloat*>(D, DESC_WP2);
        if (tid < 16) dst.a1[tid] = a1[tid];
        else if (tid < 32) dst.a2[tid - 16] = a2[tid - 16];
        else dst.wp2[tid - 32] = wp2[tid - 32];
    }
}

SQD HalfPair split2(float x, float y) {
    #pragma clang fp contract(off)
    F2 v = F2{x, y};
    H2 h = __builtin_convertvector(v, H2);
    F2 r = (v - __builtin_convertvector(h, F2)) * 2048.f;
    H2 m = __builtin_convertvector(r, H2);
    F2 q = (r - __builtin_convertvector(m, F2)) * 2048.f;
    H2 l = __builtin_convertvector(q, H2);
    return {__builtin_bit_cast(int, h), __builtin_bit_cast(int, m), __builtin_bit_cast(int, l)};
}
SQD float x6sum(float hi, float mid, float lo) {
    #pragma clang fp contract(fast)
    return fmaf(fmaf(lo, 0x1p-11f, mid), 0x1p-11f, hi);
}
SQD X6Acc x6finish(const X6Diag& d) {
    #pragma clang fp contract(fast)
    X6Acc c;
    #pragma unroll
    for (int r = 0; r < 8; ++r) c.f[r] = x6sum(d.hi.f[r], d.mid.f[r], d.lo.f[r]);
    return c;
}
SQD F4 add4(F4 x, F4 y) {
    #pragma clang fp contract(fast)
    return {x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w};
}
SQD F4 mul4(F4 x, F4 y) {
    #pragma clang fp contract(fast)
    return {x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w};
}
SQD F4 bias4(const GF* p, int i) { return {p[i], p[i + 1], p[i + 2], p[i + 3]}; }
SQD int clamp_ty(const GI* t, int i, int n, int T) {
    if (i >= n) return 0;
    int v = t[i];
    return unsigned(v) < unsigned(T) ? v : 0;
}
SQD void silu_tanh(F4 z, F4& h, F4& d) {
    #pragma clang fp contract(fast)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float s = fmaf(0.5f, __musa_tanh_f(0.5f * z[i]), 0.5f);
        h[i] = z[i] * s;
        d[i] = s * fmaf(z[i], 1.f - s, 1.f);
    }
}
SQD double sum8(double x) {
    #pragma clang fp contract(off)
    #pragma unroll
    for (int step = 4; step > 0; step /= 2) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), step);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), step);
        x += __hiloint2double(hi, lo);
    }
    return x;
}
SQD float sum32_f(float x) {
    #pragma clang fp contract(fast)
    x += __shfl_xor_sync(0xffffffffu, x, 16);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x;
}
template<int W> SQD int sq_desc(const void* p) {
    int d; __musa_make_sqmma_desc_half(&d, (const short*)p, W * 2, 1, 3); return d;
}
template<int W> SQD X6Acc sq_mma(int x, int y, X6Acc c) {
    X6Acc d; __musa_sqmma_m32n32_mma((int*)&d, &x, &y, (const int*)&c, 0, 1, 0, 0, 1, 0, W, 2); return d;
}
template<int OFF, int WORDS>
SQD void fetch_words(I4* dst, const GI4* weight, __musa::async_barrier& bar) {
    if (int(threadIdx.x) < 32 && WORDS > 0) {
        __musa::memcpy_async(bar, dst, (const void*)weight, WORDS, OFF, 4 * WORDS);
    }
}
SQD int sq_slot_al(int i) { return i ^ (((i >> 5) & 15) * 2); }

template<int J, int W, int COHORT, int SM, int PLANE>
SQD void madd_sq_x6(const I2* s_a, const I4* s_w, int team, int gq, X6Diag& d) {
    constexpr int stride = W * 4;
    const I2* xa = s_a + (W == 64 ? 0 : COHORT * SM * 16) + team * SM * (W / 4);
    const I4* y  = s_w + (W == 64 ? 0 : 768 * J) + gq * stride * 3;
    int a = sq_desc<W>(xa), b = a + PLANE * 8, c = a + PLANE * 16;
    int u = sq_desc<W>(y),  v = u + stride * 16, w = u + stride * 32;
    d.mid = sq_mma<W>(b, u, d.mid);
    d.lo  = sq_mma<W>(c, u, d.lo);
    d.hi  = sq_mma<W>(a, u, d.hi);
    d.lo  = sq_mma<W>(b, v, d.lo);
    d.mid = sq_mma<W>(a, v, d.mid);
    d.lo  = sq_mma<W>(a, w, d.lo);
}
#endif // SQMMA primitives

// ============================================================================
// UNIT 2: G06-L 54-CTA 768T Standalone S1 (148K Dual-Init 2-Buf + vecro, 90r, LSO=true, runtime eflag -> dw_e0e1==0!)
// ============================================================================
#if V18_G06_UNIT == 2
SQD fvec4 rw_mat_row(const SharedROWeights& rw, int ch, int k) {
    const float* base = (ch < 3 ? rw.a1 : rw.a2) + 4 * k;
    return *reinterpret_cast<const fvec4*>(base);
}
SQD fvec2 rw_proj_row(const SharedROWeights& rw, int k) {
    return *reinterpret_cast<const fvec2*>(rw.wp2 + 2 * k);
}
SQD float x6sum_u2(float hi, float mid, float lo) {
    #pragma clang fp contract(off)
    return fmaf(fmaf(lo, 0x1p-11f, mid), 0x1p-11f, hi);
}
SQD X6Acc x6finish_u2(const X6Diag& d) {
    #pragma clang fp contract(off)
    X6Acc c;
    #pragma unroll
    for (int r = 0; r < 8; ++r) c.f[r] = x6sum_u2(d.hi.f[r], d.mid.f[r], d.lo.f[r]);
    return c;
}
SQD float sum_8_u2(float x, unsigned mask) {
    x += __shfl_xor_sync(mask, x, 4);
    x += __shfl_xor_sync(mask, x, 2);
    x += __shfl_xor_sync(mask, x, 1);
    return x;
}
SQD int readout_warp768(int tid) {
    return ((tid / 128) & 1) * 8 + (tid / 256) * 4 + ((tid / 32) & 3);
}

DEVICE void ro_fwd_vec_u2(
    AzFront* t, fvec4 (&z)[2], fvec4 (&saved)[2], float& saved_f0,
    const SharedROWeights& row_w, const gfloat* red_src, float mean0, float meanp,
    int base, int N
) {
    #pragma clang fp contract(fast)
    const int l = threadIdx.x & 31, g = l >> 3, ch = l & 7;
    if (base >= N) return;
    float* v = t[g].s.transformed;
    float* pq = t[g].s.pq;
    float* f = t[g].f;
    {
        const int i = base + g;
        const gfloat* row = red_src + 48 * int64_t((i < N) ? i : base);
        const fvec2 r401 = *reinterpret_cast<const gvec2*>(row + 40);
        float r40 = r401.x + 0.25f, r41 = r401.y + 0.25f;
        float f0v = row[32 + ch];
        fvec4 row4 = reinterpret_cast<const gvec4*>(row)[ch];
        float inv0 = __musa_rsqrt_rn_f(r40), invp = __musa_rsqrt_rn_f(r41);
        float d0 = r40 * inv0, dp = r41 * invp;
        f0v *= inv0;
        f[ch] = f0v; saved_f0 = f0v;
        if (ch == 0) {
            pq[6] = inv0; pq[7] = invp;
            pq[3] = pq[11] = pq[14] = pq[15] = 0.0f;
            f[60] = d0 - mean0; f[61] = dp - meanp; f[62] = f[63] = 0.0f;
        }
        float m0 = row4.x * invp, m1 = row4.y * invp, m2 = row4.z * invp, m3 = row4.w * invp;
        float tv[4];
        const fvec4 a0 = rw_mat_row(row_w, ch, 0), a1r = rw_mat_row(row_w, ch, 1);
        const fvec4 a2r = rw_mat_row(row_w, ch, 2), a3 = rw_mat_row(row_w, ch, 3);
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            v[4 * ch + c] = tv[c] = fmaf(m3, a3[c], fmaf(m2, a2r[c], fmaf(m1, a1r[c], m0 * a0[c])));
        if (ch >= 3) {
            const fvec2 w0 = rw_proj_row(row_w, 0), w1 = rw_proj_row(row_w, 1);
            const fvec2 w2 = rw_proj_row(row_w, 2), w3 = rw_proj_row(row_w, 3);
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                pq[az_slot(r, ch - 3)] = fmaf(tv[3], w3[r], fmaf(tv[2], w2[r], fmaf(tv[1], w1[r], tv[0] * w0[r])));
        }
    }
    __syncwarp(0xffffffffu);
    {
        #pragma unroll
        for (int idx = ch; idx < 10; idx += 8) {
            int a, b; tri4_unpack(idx, a, b);
            float scale = (a == b) ? 1.0f : rt2;
            f[8 + idx] = dot3_ex(column(v, a), column(v, b)) * scale;
            float gram = 0.0f;
            #pragma unroll
            for (int lv = 3; lv < 8; ++lv) gram = fmaf(v[4 * lv + a], v[4 * lv + b], gram);
            f[18 + idx] = gram * scale;
        }
        int r = ch >> 2, b = ch & 3;
        XYZ u = q_times_v_ex(pq + 8 * r, column(v, b));
        f[52 + ch] = dot3_ex(u, u);
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            if (a <= b) f[28 + 2 * tri4_pack_ordered(a, b) + r] =
                dot3_ex(column(v, a), u) * ((a == b) ? c112 : c112_s2);
        if (ch < 4)
            f[48 + ch] = cubic_ex(pq + (ch >= 2 ? 8 : 0), pq + (ch >= 2 ? 0 : 8), ch == 1 || ch == 2);
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int p = 0; p < 2; ++p)
        z[p] = reinterpret_cast<const fvec4*>(t[2 * p + (l & 1)].f)[l >> 1];
    saved[0] = reinterpret_cast<const fvec4*>(t[g].s.transformed)[ch];
    if (l < 16) saved[1] = reinterpret_cast<const fvec4*>(t[l >> 2].s.pq)[l & 3];
}

DEVICE void ro_bwd_vec_u2(
    AzBackQ* t, const fvec4 (&saved)[2], float saved_f0,
    const SharedROWeights& row_w, gfloat* g_red, int base, int N
) {
    #pragma clang fp contract(fast)
    const int lane = threadIdx.x & 31, group = lane >> 3;
    if (base >= N) return;
    const int ch = lane & 7, r = ch >> 2, c = ch & 3;
    auto& tmp = t[group];
    float* g = tmp.g;
    const float *v = tmp.v, *pq = tmp.pq;

    const fvec4 vc4 = saved[0];
    if (ch < 3) *reinterpret_cast<fvec4*>(tmp.v + 4 * ch) = vc4;
    if (lane < 16) reinterpret_cast<fvec4*>(t[lane >> 2].pq)[lane & 3] = saved[1];
    __syncwarp(0xffffffffu);
    const float g0 = g[ch], g60 = g[60], g61 = g[61];
    const fvec4 g48v = *reinterpret_cast<const fvec4*>(g + 48);
    const float g48 = g48v.x, g49 = g48v.y, g50 = g48v.z, g51 = g48v.w, g52 = g[52 + ch];
    __syncwarp(0xffffffffu);

    float gp = 0.0f, gq = 0.0f;
    {
        XYZ vc = column(v, c);
        XYZ u = q_times_v_ex(pq + 8 * r, vc);
        XYZ du{g52 * u.x, g52 * u.y, g52 * u.z};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a <= c) {
                float k = g[28 + 2 * tri4_pack_ordered(a, c) + r];
                du.x = fmaf(k, v[a], du.x); du.y = fmaf(k, v[4 + a], du.y); du.z = fmaf(k, v[8 + a], du.z);
            }
        }
        tmp.put(ch, u, q_times_v_ex(pq + 8 * r, du));
        tmp.qs[0][ch] = fmaf(du.x, vc.y, du.y * vc.x) * inv_s2;
        tmp.qs[1][ch] = fmaf(du.y, vc.z, du.z * vc.y) * inv_s2;
        tmp.qs[2][ch] = fmaf(2.0f * du.z, vc.z, -fmaf(du.x, vc.x, du.y * vc.y)) * inv_s6;
        tmp.qs[3][ch] = fmaf(du.x, vc.z, du.z * vc.x) * inv_s2;
        tmp.qs[4][ch] = fmaf(du.x, vc.x, -(du.y * vc.y)) * inv_s2;
    }
    __syncwarp(0xffffffffu);
    if (ch >= 3) {
        const fvec4 q0 = *reinterpret_cast<const fvec4*>(tmp.qs[ch - 3]);
        const fvec4 q1 = *reinterpret_cast<const fvec4*>(tmp.qs[ch - 3] + 4);
        gp += (q0.x + q0.y) + (q0.z + q0.w);
        gq += (q1.x + q1.y) + (q1.z + q1.w);
    }
    float vt_grad[4] = {};
    {
        const int comp = (ch >= 3) ? (ch - 3) : 0;
        float pp = 0.0f, mix = 0.0f, qq = 0.0f;
        auto add_term = [&](int ia, int ib, float w) {
            float pa = pq[az_slot(0, ia)], pb = pq[az_slot(0, ib)];
            float qa = pq[az_slot(1, ia)], qb = pq[az_slot(1, ib)];
            pp  = fmaf(w, pa * pb, pp);
            mix = fmaf(0.5f * w, fmaf(pa, qb, qa * pb), mix);
            qq  = fmaf(w, qa * qb, qq);
        };
        add_term((comp == 0 || comp == 2) ? 0 : (comp == 1 ? 1 : (comp == 3 ? 3 : 4)),
                 (comp == 2) ? 0 : 2,
                 (comp == 0 || comp == 4) ? (2.0f * c1) : (comp == 2 ? c1 : -c1));
        add_term((comp == 2) ? 4 : (comp == 3 ? 3 : 1),
                 (comp == 0) ? 3 : (comp == 4 ? 1 : 4),
                 (comp == 0 || comp == 3) ? (-2.0f * c2) : (comp == 1 ? (2.0f * c2) : (comp == 2 ? c1 : c2)));
        add_term((comp == 2) ? 2 : (comp == 4 ? 3 : 0),
                 (comp == 1 || comp == 4) ? 3 : (comp == 2 ? 2 : (comp == 3 ? 1 : 0)),
                 (comp == 0) ? 0.0f : ((comp == 1 || comp == 3) ? (-2.0f * c2) : (comp == 2 ? -c1 : -c2)));
        float w2_extra = (comp == 2) ? (-0.5f * c1) : 0.0f;
        float p1s = pq[az_slot(0, 1)], q1s = pq[az_slot(1, 1)];
        float p3s = pq[az_slot(0, 3)], q3s = pq[az_slot(1, 3)];
        pp  = fmaf(w2_extra, fmaf(p1s, p1s, p3s * p3s), pp);
        mix = fmaf(w2_extra, fmaf(p1s, q1s, p3s * q3s), mix);
        qq  = fmaf(w2_extra, fmaf(q1s, q1s, q3s * q3s), qq);
        if (ch >= 3) {
            gp = fmaf(g48, pp, fmaf(2.0f * g49, mix, fmaf(g50, qq, gp)));
            gq = fmaf(g49, pp, fmaf(2.0f * g50, mix, fmaf(g51, qq, gq)));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                fvec2 wp = rw_proj_row(row_w, k);
                vt_grad[k] = fmaf(gp, wp.x, gq * wp.y);
            }
        }
    }
    const int bo = (ch < 3) ? 8 : 16;
    const fvec4 p0 = *reinterpret_cast<const fvec4*>(g + bo);
    const fvec4 p1 = *reinterpret_cast<const fvec4*>(g + bo + 4);
    const fvec4 p2 = *reinterpret_cast<const fvec4*>(g + bo + 8);
    float s00, s01, s02, s03, s11, s12, s13, s22, s23, s33;
    if (ch < 3) {
        s00 = p0[0]; s01 = p0[1]; s02 = p0[2]; s03 = p0[3];
        s11 = p1[0]; s12 = p1[1]; s13 = p1[2]; s22 = p1[3]; s23 = p2[0]; s33 = p2[1];
    } else {
        s00 = p0[2]; s01 = p0[3]; s02 = p1[0]; s03 = p1[1];
        s11 = p1[2]; s12 = p1[3]; s13 = p2[0]; s22 = p2[1]; s23 = p2[2]; s33 = p2[3];
    }
    float dv0 = fmaf(s03, vc4.w, fmaf(s02, vc4.z, fmaf(s01, vc4.y, s00 * vc4.x))) + vt_grad[0];
    float dv1 = fmaf(s13, vc4.w, fmaf(s12, vc4.z, fmaf(s11, vc4.y, s01 * vc4.x))) + vt_grad[1];
    float dv2 = fmaf(s23, vc4.w, fmaf(s22, vc4.z, fmaf(s12, vc4.y, s02 * vc4.x))) + vt_grad[2];
    float dv3 = fmaf(s33, vc4.w, fmaf(s23, vc4.z, fmaf(s13, vc4.y, s03 * vc4.x))) + vt_grad[3];
    if (ch < 3) {
        const fvec4 gu0 = *reinterpret_cast<const fvec4*>(tmp.u[ch]);
        const fvec4 gu1 = *reinterpret_cast<const fvec4*>(tmp.u[ch] + 4);
        const fvec4 gq0 = *reinterpret_cast<const fvec4*>(tmp.qdu(ch));
        const fvec4 gq1 = *reinterpret_cast<const fvec4*>(tmp.qdu(ch) + 4);
        const fvec4 c0  = *reinterpret_cast<const fvec4*>(g + 28);
        const fvec4 c1v = *reinterpret_cast<const fvec4*>(g + 32);
        const fvec4 c2v = *reinterpret_cast<const fvec4*>(g + 36);
        const fvec4 c3v = *reinterpret_cast<const fvec4*>(g + 40);
        const fvec4 c4v = *reinterpret_cast<const fvec4*>(g + 44);
        dv0 = fmaf(c0.x,  gu0.x, fmaf(c0.y,  gu1.x, fmaf(c0.z,  gu0.y, fmaf(c0.w,  gu1.y,
              fmaf(c1v.x, gu0.z, fmaf(c1v.y, gu1.z, fmaf(c1v.z, gu0.w, fmaf(c1v.w, gu1.w, dv0 + gq0.x + gq1.x))))))));
        dv1 = fmaf(c2v.x, gu0.y, fmaf(c2v.y, gu1.y, fmaf(c2v.z, gu0.z, fmaf(c2v.w, gu1.z,
              fmaf(c3v.x, gu0.w, fmaf(c3v.y, gu1.w, dv1 + gq0.y + gq1.y))))));
        dv2 = fmaf(c3v.z, gu0.z, fmaf(c3v.w, gu1.z, fmaf(c4v.x, gu0.w, fmaf(c4v.y, gu1.w, dv2 + gq0.z + gq1.z))));
        dv3 = fmaf(c4v.z, gu0.w, fmaf(c4v.w, gu1.w, dv3 + gq0.w + gq1.w));
    }
    const float inv0 = pq[6], invp = pq[7];
    const float dot_v = sum_8_u2(fmaf(dv3, vc4.w, fmaf(dv2, vc4.z, fmaf(dv1, vc4.y, dv0 * vc4.x))), 0xffffffffu);
    const float dot_0 = sum_8_u2(g0 * saved_f0, 0xffffffffu);
    const float gd0 = fmaf(-dot_0, inv0, g60) * (0.5f * inv0);
    const float gdp = fmaf(-dot_v, invp, g61) * (0.5f * invp);
    const int atom = base + group;
    if (atom >= N) return;
    gvec4* g_red4 = reinterpret_cast<gvec4*>(g_red);
    const fvec4 a0 = rw_mat_row(row_w, ch, 0), a1r = rw_mat_row(row_w, ch, 1);
    const fvec4 a2r = rw_mat_row(row_w, ch, 2), a3 = rw_mat_row(row_w, ch, 3);
    fvec4 dm4{
        fmaf(dv3, a0.w, fmaf(dv2, a0.z, fmaf(dv1, a0.y, dv0 * a0.x))) * invp,
        fmaf(dv3, a1r.w, fmaf(dv2, a1r.z, fmaf(dv1, a1r.y, dv0 * a1r.x))) * invp,
        fmaf(dv3, a2r.w, fmaf(dv2, a2r.z, fmaf(dv1, a2r.y, dv0 * a2r.x))) * invp,
        fmaf(dv3, a3.w, fmaf(dv2, a3.z, fmaf(dv1, a3.y, dv0 * a3.x))) * invp,
    };
    g_red4[12 * int64_t(atom) + ch] = dm4;
    gfloat* dst = g_red + 48 * int64_t(atom) + 32;
    dst[ch] = g0 * inv0;
    if (ch == 0) { dst[8] = gd0; dst[9] = gdp; dst[10] = 0.0f; dst[11] = 0.0f; }
    if (ch == 1) { dst[12] = 0.0f; dst[13] = 0.0f; dst[14] = 0.0f; dst[15] = 0.0f; }
}

DEVICE void g06l_s1_48w_rt_core(
    const GI* __restrict__ types, const uint64_t* __restrict__ D,
    const GI4* __restrict__ weight, const GF* __restrict__ bias, const GF* __restrict__ scales,
    float fb3, float mean0, float meanp, int N, int T, int eflag
) {
    #pragma clang fp contract(off)
    constexpr int COHORT = 2, SM = 32, PLANE = 24 * SM * COHORT;
    static constexpr int L_OFF[6]   = {0, 9216, 23040, 36864, 50688, 64512};
    static constexpr int L_WORDS[6] = {9216, 13824, 13824, 13824, 13824, 9216};
    struct alignas(4096) Layout2BVec {
        union {
            struct {
                I4 w[2][AW_PAD];
                union {
                    AzFront fw[8 * COHORT][4];
                    I2 a[3 * PLANE];
                } act;
            } fit;
            AzBackQ bw[8 * COHORT][4];
        } u;
        SharedROWeights ro_w;
        double e[3 * COHORT][SM];
    };
    static_assert(__builtin_offsetof(Layout2BVec, u.fit.w) == 0);
    static_assert((AW_PAD * 16) % 4096 == 0);
    static_assert(__builtin_offsetof(Layout2BVec, u.fit.act.a) == 2 * AW_PAD * 16);
    static_assert(sizeof(AzFront) * 8 * COHORT * 4 <= 3 * PLANE * sizeof(I2));
    static_assert(sizeof(Layout2BVec) <= 159744);
    __shared__ __align__(4096) Layout2BVec s;

    const int tid = int(threadIdx.x), lane = tid & 31;
    const int team = (tid >> 7) & 1;
    const int gq = tid / 256, gr = (tid % 128) / 8, q = gq * 8 + (tid & 7);
    const int w = readout_warp768(tid);
    const bool reader = (gq < 2);
    const int base = (int(blockIdx.x) * COHORT + team) * SM;
    const int ro_base = 4 * (8 * COHORT * int(blockIdx.x) + w);

    __musa::async_barrier bar0(1), bar1(2);
    if (tid < 32) { bar0.init_arrival(24); bar1.init_arrival(24); }
    fetch_words<L_OFF[0], L_WORDS[0]>(s.u.fit.w[0], weight, bar0);
    fetch_words<L_OFF[1], L_WORDS[1]>(s.u.fit.w[1], weight, bar1);
    stage_ro_weights(s.ro_w, D, tid);
    __syncthreads_lm();

    const auto red = desc_ptr<const gfloat*>(D, DESC_RED);
    fvec4 features[2] = {}, saved[2] = {};
    float saved_f0 = 0.0f;
    if (reader) {
        ro_fwd_vec_u2(s.u.fit.act.fw[w], features, saved, saved_f0,
                      s.ro_w, red, mean0, meanp, ro_base, N);
    }
    __syncthreads_lm();

    auto stash_2b = [&](int row, int pair, F4 av) {
        HalfPair u = split2(av.x, av.y), v = split2(av.z, av.w);
        row += team * SM;
        int pos = pair < 16 ? row * 16 + pair : SM * COHORT * 16 + row * 8 + pair - 16;
        I2* dest = s.u.fit.act.a + sq_slot_al(pos);
        dest[0] = I2{u.hi, v.hi}; dest[PLANE] = I2{u.mid, v.mid}; dest[2 * PLANE] = I2{u.lo, v.lo};
    };
    if (reader) {
        const bool odd = (lane & 1) != 0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            fvec4 fx = features[j];
            stash_2b(2 * (w & 7) + j + (odd ? 16 : 0), lane >> 1, F4{fx.x, fx.y, fx.z, fx.w});
            if (!j) __syncwarp(0xffffffffu);
        }
    }

    const auto b0 = desc_ptr<const GF*>(D, DESC_B0_TYPE);
    V2F4 seed = {}, prev = {}, d0 = {}, d1 = {};
    {
        int i0 = base + 2 * gr;
        seed[0] = bias4(b0 + clamp_ty(types, i0,     N, T) * 96, q * 4);
        seed[1] = bias4(b0 + clamp_ty(types, i0 + 1, N, T) * 96, q * 4);
    }
    __syncthreads_lm();

    auto run_layer = [&](auto L_tag) {
        constexpr int l = decltype(L_tag)::value;
        X6Diag d = {};
        auto& b_cur = (l & 1) ? bar1 : bar0;
        unsigned ph = b_cur.arrive(); b_cur.wait(ph);
        madd_sq_x6<3, 64, COHORT, SM, PLANE>(s.u.fit.act.a, s.u.fit.w[l & 1], team, gq, d);
        if constexpr (l > 0) madd_sq_x6<3, 32, COHORT, SM, PLANE>(s.u.fit.act.a, s.u.fit.w[l & 1], team, gq, d);
        __musa_sqmma_wait();
        X6Acc v = x6finish_u2(d);
        V2F4 output = {*(F4*)v.f, *(F4*)(v.f + 4)};
        if constexpr (l == 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) output[1][k] = __shfl_sync(0xffffffffu, output[1][k], lane);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            F4 z = add4(output[j], seed[j]), next;
            if constexpr (l < 3) {
                F4 h, df, b = bias4(bias + 96 * l, 4 * q);
                silu_tanh(z, h, df);
                if constexpr (l < 2) {
                    #pragma unroll
                    for (int reg = 0; reg < 4; ++reg) df[reg] = __shfl_sync(0xffffffffu, df[reg], lane);
                }
                seed[j] = b;
                if constexpr (l == 0) { next = h; prev[j] = h; d0[j] = df; }
                else if constexpr (l == 1) { next = add4(prev[j], h); prev[j] = next; d1[j] = df; }
                else {
                    if (eflag) {
                        #pragma clang fp contract(off)
                        F4 h2 = add4(prev[j], h);
                        double ev = double(h2.x) * double(b.x) + double(h2.y) * double(b.y)
                                  + double(h2.z) * double(b.z) + double(h2.w) * double(b.w);
                        double tot = sum8(ev);
                        if (!(tid & 7)) s.e[team * 3 + gq][2 * gr + j] = tot;
                    }
                    next = mul4(df, b);
                }
            } else {
                next = mul4(z, (l == 3) ? d1[j] : d0[j]);
                seed[j] = z;
            }
            stash_2b(gr + 16 * j, q, next);
            if (!j) __syncwarp(0xffffffffu);
        }
        __syncthreads_lm();
        if constexpr (l <= 3) fetch_words<L_OFF[l + 2], L_WORDS[l + 2]>(s.u.fit.w[l & 1], weight, b_cur);
    };

    run_layer(IntTag<0>{});
    run_layer(IntTag<1>{});
    run_layer(IntTag<2>{});
    run_layer(IntTag<3>{});
    run_layer(IntTag<4>{});

    if (eflag) {
        #pragma clang fp contract(off)
        int local_tid = (tid & 127) + gq * 128;
        int a_idx = base + local_tid;
        if (local_tid < SM && a_idx < N) {
            const auto out_bias = desc_ptr<const GD*>(D, DESC_OUT_BIAS);
            const auto atom_e   = desc_ptr<GD*>(D, DESC_ATOM_E);
            double tot = s.e[team * 3][local_tid] + s.e[team * 3 + 1][local_tid] + s.e[team * 3 + 2][local_tid];
            atom_e[a_idx] = (tot + double(fb3)) + out_bias[clamp_ty(types, a_idx, N, T)];
        }
    }

    V2F4 out = {};
    {
        X6Diag d5 = {};
        unsigned ph5 = bar1.arrive(); bar1.wait(ph5);
        if (gq < 2) {
            madd_sq_x6<2, 64, COHORT, SM, PLANE>(s.u.fit.act.a, s.u.fit.w[1], team, gq, d5);
            madd_sq_x6<2, 32, COHORT, SM, PLANE>(s.u.fit.act.a, s.u.fit.w[1], team, gq, d5);
            __musa_sqmma_wait();
            X6Acc v5 = x6finish_u2(d5);
            out[0] = *(F4*)v5.f; out[1] = *(F4*)(v5.f + 4);
        }
        __syncthreads_lm();
    }
    if (q < 16) {
        F4 sc = bias4(scales, q * 4);
        F4 x = mul4(out[0], sc), y = mul4(out[1], sc);
        int ap = 16 * team + gr;
        reinterpret_cast<fvec4*>(s.u.bw[ap >> 1][(ap & 1) << 1].g)[q]       = fvec4{x.x, x.y, x.z, x.w};
        reinterpret_cast<fvec4*>(s.u.bw[ap >> 1][((ap & 1) << 1) + 1].g)[q] = fvec4{y.x, y.y, y.z, y.w};
    }
    __syncthreads_lm();
    if (reader) {
        ro_bwd_vec_u2(s.u.bw[w], saved, saved_f0, s.ro_w, desc_ptr<gfloat*>(D, DESC_G_RED), ro_base, N);
    }
}
#endif // UNIT 2

// ============================================================================
// UNITS 3..6: G06-L K3 S16 (pkt9k + rsqrt + v2f32 cross_dot + fpc=fast + 1808B LDS + AY 96r)
//   0-bit identical force across f0, f1, efv_v0, efv_v1 (+ strict FP64 VIR_SOA on v1)!
// ============================================================================
#if V18_G06_UNIT >= 3 && V18_G06_UNIT <= 6
template<bool DoBaoab, bool Final, bool DoVirial>
__device__ __forceinline__ void g06l_k3_s16_pkt_core(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const gvec4* __restrict__ PKT_TAB,
    const uint64_t* __restrict__ DESC, double* __restrict__ FORCE_OUT,
    double* __restrict__ X_OUT, const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    #pragma clang fp contract(fast)
    constexpr int stride = 1;
    int tid = int(threadIdx.x), aslot = tid >> 4, alane = tid & 15, i = int(blockIdx.x) * 8 + aslot;
    const auto geom16  = desc_ptr<const gvec4*>(DESC, DESC_EDGE_DR);
    const auto ACT_CNT = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const auto G_RED   = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const auto sc      = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const auto sh      = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    __shared__ __align__(16) float s_gi[8][48];
    __shared__ __align__(16) float s_scale[4][8];
    __shared__ __align__(16) float s_shift[4][8];
    if (tid < 8 * T_ACT * T_ACT && tid < 32) {
        s_scale[tid >> 3][tid & 7] = sc[tid];
        s_shift[tid >> 3][tid & 7] = sh[tid];
    }
    int safe = i < N ? i : 0;
    if (i < N) {
        for (int k = alane; k < 48; k += 16)
            s_gi[aslot][k] = G_RED[48 * int64_t(safe) + k];
    }
    __syncthreads_lm();

    double ax = 0., ay = 0., az = 0.;
    double vw0 = 0., vw1 = 0., vw2 = 0., vw3 = 0., vw4 = 0., vw5 = 0., vw6 = 0., vw7 = 0., vw8 = 0.;
    double xi_v = 0., yi_v = 0., zi_v = 0.;
    if constexpr (DoVirial) {
        if (i < N) {
            const int64_t s64 = int64_t(safe);
            xi_v = X_IN[3 * s64]; yi_v = X_IN[3 * s64 + 1]; zi_v = X_IN[3 * s64 + 2];
        }
    }
    if (i < N) {
        int ti = clamp_type(ATYPE[safe], T_ACT);
        int count = ACT_CNT[safe];
        if (count > CAP) count = CAP;
        const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi[aslot]);
        const float* scalar = s_gi[aslot] + 32;
        const float gi40 = scalar[8], gi41 = scalar[9];
        #pragma unroll 1
        for (int e = alane; e < count; e += 16) {
            #pragma clang fp contract(fast)
            fvec4 pkt = geom16[int64_t(safe) * CAP + e];
            Word tag = Word(__float_as_int(pkt.w));
            int j = int((tag >> 10) & 16383u), sid = int(tag & 1023u), tj = int(tag >> 24);
            if (j >= N || sid >= NS) continue;
            if (tj >= T_ACT) tj = 0;
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(j));
            fvec4 js0 = gj[8];
            asm volatile("" ::: "memory");
            fvec4 js1 = gj[9];
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * int64_t(j) + 40);
            float dx = pkt.x, dy = pkt.y, dz = pkt.z;
            float norm2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(norm2);
            float r   = norm2 * inv;
            float x   = dx * inv, y = dy * inv, z = dz * inv;

            float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx  = 1.0f - uc;
            float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
            float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = pkt9k::lookup(r, s);
            int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;

            float ci = 0.0f, cj = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = 4 + k;
                if (k == 2) asm volatile("" ::: "memory");
                if (c & 1) asm volatile("" ::: "memory");
                fvec4 qc = PKT_TAB[8 * bin + c * stride];
                float dp = pkt9k::derivative(qc, bin, s);
                float si = s_scale[ij][c], sj = s_scale[ji][c];
                ci = fmaf(scalar[c], fmaf(dp, si, de * s_shift[ij][c]), ci);
                cj = fmaf(js1[k],    fmaf(dp, sj, de * s_shift[ji][c]), cj);
            }
            float env2 = env * env;
            float density = fmaf(2.0f * env, gi40 + jd.x, (4.0f * (env2 * env)) * (gi41 + jd.y));

            float Bi[4], Bj[4], dBi[4], dBj[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (!(c & 1)) asm volatile("" ::: "memory");
                fvec4 qc = PKT_TAB[8 * bin + c * stride];
                float dp = pkt9k::derivative(qc, bin, s);
                float p  = pkt9k::value(qc, bin, s);
                float si = s_scale[ij][c], sj = s_scale[ji][c];
                float Ai = fmaf(p, si, env * s_shift[ij][c]);
                float Aj = fmaf(p, sj, env * s_shift[ji][c]);
                float dAi = fmaf(dp, si, de * s_shift[ij][c]);
                float dAj = fmaf(dp, sj, de * s_shift[ji][c]);
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(js0[c],    dAj, cj);
                Bi[c]  = env * Ai;
                Bj[c]  = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi);
                dBj[c] = fmaf(de, Aj, env * dAj);
            }
            float gc = fmaf(density, de, ci + cj);

            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (!(l & 1)) asm volatile("" ::: "memory");
                float h = harmonic_lane(l, x, y, z);
                fvec4 vi = s_gi_v4[l];
                fvec4 vj = gj[l * stride];
                fvec2 ib = cross_dot(vi, Bi, dBi);
                fvec2 jb = cross_dot(vj, Bj, dBj);
                float cb = (l < 3) ? (ib.x - jb.x) : (ib.x + jb.x);
                float dl = (l < 3) ? (ib.y - jb.y) : (ib.y + jb.y);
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
            float dot = fmaf(gx, x, fmaf(gy, y, gz * z));
            double f0, f1, f2;
            {
                #pragma clang fp contract(off)
                f0 = double(fmaf(gc, x, fmaf(-dot, x, gx) * inv));
                f1 = double(fmaf(gc, y, fmaf(-dot, y, gy) * inv));
                f2 = double(fmaf(gc, z, fmaf(-dot, z, gz) * inv));
                ax += f0; ay += f1; az += f2;
            }
            if constexpr (DoVirial) {
                #pragma clang fp contract(off)
                const double d0 = (X_IN[3 * int64_t(j) + 0] - xi_v) + SHIFTS[3 * sid + 0];
                const double d1 = (X_IN[3 * int64_t(j) + 1] - yi_v) + SHIFTS[3 * sid + 1];
                const double d2 = (X_IN[3 * int64_t(j) + 2] - zi_v) + SHIFTS[3 * sid + 2];
                vw0 += d0 * f0; vw1 += d0 * f1; vw2 += d0 * f2;
                vw3 += d1 * f0; vw4 += d1 * f1; vw5 += d1 * f2;
                vw6 += d2 * f0; vw7 += d2 * f1; vw8 += d2 * f2;
            }
        }
    }
    ax = wsum64_width<16>(ax);
    ay = wsum64_width<16>(ay);
    az = wsum64_width<16>(az);
    if constexpr (DoVirial) {
        vw0 = wsum64_width<16>(vw0); vw1 = wsum64_width<16>(vw1); vw2 = wsum64_width<16>(vw2);
        vw3 = wsum64_width<16>(vw3); vw4 = wsum64_width<16>(vw4); vw5 = wsum64_width<16>(vw5);
        vw6 = wsum64_width<16>(vw6); vw7 = wsum64_width<16>(vw7); vw8 = wsum64_width<16>(vw8);
    }
    if (i < N && !alane) {
        if constexpr (DoVirial) {
            #pragma clang fp contract(off)
            auto VIR_SOA = desc_ptr<gdouble*>(DESC, DESC_VIR_SOA);
            double vw[9] = {vw0, vw1, vw2, vw3, vw4, vw5, vw6, vw7, vw8};
            #pragma unroll
            for (int c = 0; c < 9; ++c) VIR_SOA[int64_t(c) * N + i] = -0.5 * vw[c];
        }
        if constexpr (DoBaoab) {
            const int64_t s64 = int64_t(safe);
            const double xi = X_IN[3 * s64], yi = X_IN[3 * s64 + 1], zi = X_IN[3 * s64 + 2];
            k3_write_forces_or_baoab<true, Final, true>(
                i, i, xi, yi, zi, ax, ay, az, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM,
                PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, SUB_STEP, ADVANCE_STEPS,
                BAOAB_FLAGS & 1, BAOAB_FLAGS & 2, BAOAB_FLAGS & 4, BAOAB_FLAGS);
        } else {
            FORCE_OUT[3 * int64_t(i) + 0] = ax;
            FORCE_OUT[3 * int64_t(i) + 1] = ay;
            FORCE_OUT[3 * int64_t(i) + 2] = az;
        }
    }
}
#endif // UNITS 3..6

// ============================================================================
// UNITS 7 & 8: G06-M 54-CTA 512T Mega-Fused 1b SQMMA (90 KiB FULL L1D, LSO=true, 32l-RO, dw_e0e1==0!)
// ============================================================================
#if V18_G06_UNIT == 7 || V18_G06_UNIT == 8
struct alignas(16) RoFwdSlot32 {
    float f[64];
    float pq[16];
    float v[32];
    float ux[8], uy[8], uz[8];
};

SQD void add10_m(lowreg::Angular& acc, float h, float a, float f, float cp, float gp) {
    #pragma clang fp contract(fast)
    float hp = __shfl_xor_sync(0xffffffffu, h, 1);
    acc.a = fmaf(h, a, fmaf(hp, cp, acc.a));
    acc.b = fmaf(h, f, fmaf(hp, gp, acc.b));
}

SQD void ro_fwd_32l(
    RoFwdSlot32& slot, const SharedROWeights& rw, const float* red_row,
    fvec4& fx_out, float& sv_v, float& sv_pq, float& sv_f0,
    float mean0, float meanp, int a_idx, int N
) {
    #pragma clang fp contract(fast)
    constexpr unsigned full = 0xffffffffu;
    if (a_idx >= N) { fx_out = fvec4{}; sv_v = 0.0f; sv_pq = 0.0f; sv_f0 = 0.0f; return; }
    const int l = threadIdx.x & 31, ch = l >> 2, c = l & 3, base4 = l & ~3;
    float* f = slot.f;
    float* pq = slot.pq;
    float* v = slot.v;

    const float r40 = red_row[40] + 0.25f, r41 = red_row[41] + 0.25f;
    const float inv0 = __musa_rsqrt_rn_f(r40), invp = __musa_rsqrt_rn_f(r41);
    const float m_l = red_row[l] * invp;
    const float m0 = __shfl_sync(full, m_l, base4 + 0);
    const float m1 = __shfl_sync(full, m_l, base4 + 1);
    const float m2 = __shfl_sync(full, m_l, base4 + 2);
    const float m3 = __shfl_sync(full, m_l, base4 + 3);
    const float* mat = (ch < 3) ? rw.a1 : rw.a2;
    const float v_reg = fmaf(m3, mat[12 + c], fmaf(m2, mat[8 + c], fmaf(m1, mat[4 + c], m0 * mat[0 + c])));
    v[l] = v_reg;
    sv_v = v_reg;

    if (l < 8) { float f0v = red_row[32 + l] * inv0; f[l] = f0v; sv_f0 = f0v; }
    if (l == 0) { f[60] = r40 * inv0 - mean0; f[61] = r41 * invp - meanp; f[62] = 0.0f; f[63] = 0.0f; }
    if (l == 30) { pq[6] = inv0; pq[7] = invp; pq[3] = pq[11] = pq[14] = pq[15] = 0.0f; }
    __syncwarp(full);

    if (l < 10) {
        int a, b; tri4_unpack(l, a, b);
        f[8 + l] = dot3_ex(column(v, a), column(v, b)) * ((a == b) ? 1.0f : rt2);
    } else if (l < 20) {
        int idx = l - 10, a, b; tri4_unpack(idx, a, b);
        float gram = 0.0f;
        #pragma unroll
        for (int lv = 3; lv < 8; ++lv) gram = fmaf(v[4 * lv + a], v[4 * lv + b], gram);
        f[18 + idx] = gram * ((a == b) ? 1.0f : rt2);
    } else if (l < 30) {
        int idx = l - 20, r = (idx >= 5) ? 1 : 0, k = idx - 5 * r, lv = 3 + k;
        pq[az_slot(r, k)] = fmaf(v[4 * lv + 3], rw.wp2[6 + r], fmaf(v[4 * lv + 2], rw.wp2[4 + r], fmaf(v[4 * lv + 1], rw.wp2[2 + r], v[4 * lv + 0] * rw.wp2[0 + r])));
    }
    __syncwarp(full);

    if (l < 8) {
        int r = l >> 2, b = l & 3;
        XYZ u = q_times_v_ex(pq + 8 * r, column(v, b));
        f[52 + l] = dot3_ex(u, u);
        slot.ux[l] = u.x; slot.uy[l] = u.y; slot.uz[l] = u.z;
    } else if (l >= 28) {
        int cid = l - 28;
        f[48 + cid] = cubic_ex(pq + (cid >= 2 ? 8 : 0), pq + (cid >= 2 ? 0 : 8), cid == 1 || cid == 2);
    }
    __syncwarp(full);

    if (l < 20) {
        int pair = l >> 1, r = l & 1, a, b; tri4_unpack(pair, a, b);
        int uid = 4 * r + b;
        XYZ u{slot.ux[uid], slot.uy[uid], slot.uz[uid]};
        f[28 + l] = dot3_ex(column(v, a), u) * ((a == b) ? c112 : c112_s2);
    }
    __syncwarp(full);

    if (l < 16) { fx_out = reinterpret_cast<const fvec4*>(f)[l]; sv_pq = pq[l]; }
}

SQD void ro_bwd_32l(
    OverlayBack& tmp, const SharedROWeights& rw,
    float sv_v, float sv_pq, float sv_f0,
    gfloat* g_red, int a_idx, int N
) {
    #pragma clang fp contract(fast)
    constexpr unsigned full = 0xffffffffu;
    if (a_idx >= N) return;
    const int l = threadIdx.x & 31, ch = l >> 2, c = l & 3, base4 = l & ~3;
    const float* g = tmp.g;

    if (l < 12) tmp.v[l] = sv_v;
    if (l < 16) tmp.pq[l] = sv_pq;
    __syncwarp(full);

    const float g0_l = (l < 8) ? g[l] : 0.0f;
    const float g60 = g[60], g61 = g[61];
    const float g48 = g[48], g49 = g[49], g50 = g[50], g51 = g[51];
    const float* v_lds = tmp.v;
    const float* pq = tmp.pq;
    __syncwarp(full);

    float gp_cub = 0.0f, gq_cub = 0.0f;
    if (l < 8) {
        const int r = l >> 2, cl = l & 3;
        const float g52 = g[52 + l];
        XYZ vc = column(v_lds, cl);
        XYZ u = q_times_v_ex(pq + 8 * r, vc);
        XYZ du{g52 * u.x, g52 * u.y, g52 * u.z};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a <= cl) {
                float k = g[28 + 2 * tri4_pack_ordered(a, cl) + r];
                du.x = fmaf(k, v_lds[a], du.x); du.y = fmaf(k, v_lds[4 + a], du.y); du.z = fmaf(k, v_lds[8 + a], du.z);
            }
        }
        tmp.put(l, u, q_times_v_ex(pq + 8 * r, du));
        tmp.qs[0][l] = fmaf(du.x, vc.y, du.y * vc.x) * inv_s2;
        tmp.qs[1][l] = fmaf(du.y, vc.z, du.z * vc.y) * inv_s2;
        tmp.qs[2][l] = fmaf(2.0f * du.z, vc.z, -fmaf(du.x, vc.x, du.y * vc.y)) * inv_s6;
        tmp.qs[3][l] = fmaf(du.x, vc.z, du.z * vc.x) * inv_s2;
        tmp.qs[4][l] = fmaf(du.x, vc.x, -(du.y * vc.y)) * inv_s2;
    } else if (l >= 12 && l < 17) {
        const int comp = l - 12;
        float pp = 0.0f, mix = 0.0f, qq = 0.0f;
        auto add_term = [&](int ia, int ib, float wv) {
            float pa = pq[az_slot(0, ia)], pb = pq[az_slot(0, ib)];
            float qa = pq[az_slot(1, ia)], qb = pq[az_slot(1, ib)];
            pp  = fmaf(wv, pa * pb, pp);
            mix = fmaf(0.5f * wv, fmaf(pa, qb, qa * pb), mix);
            qq  = fmaf(wv, qa * qb, qq);
        };
        add_term((comp == 0 || comp == 2) ? 0 : (comp == 1 ? 1 : (comp == 3 ? 3 : 4)),
                 (comp == 2) ? 0 : 2,
                 (comp == 0 || comp == 4) ? (2.0f * c1) : (comp == 2 ? c1 : -c1));
        add_term((comp == 2) ? 4 : (comp == 3 ? 3 : 1),
                 (comp == 0) ? 3 : (comp == 4 ? 1 : 4),
                 (comp == 0 || comp == 3) ? (-2.0f * c2) : (comp == 1 ? (2.0f * c2) : (comp == 2 ? c1 : c2)));
        add_term((comp == 2) ? 2 : (comp == 4 ? 3 : 0),
                 (comp == 1 || comp == 4) ? 3 : (comp == 2 ? 2 : (comp == 3 ? 1 : 0)),
                 (comp == 0) ? 0.0f : ((comp == 1 || comp == 3) ? (-2.0f * c2) : (comp == 2 ? -c1 : -c2)));
        float w2_extra = (comp == 2) ? (-0.5f * c1) : 0.0f;
        float p1s = pq[az_slot(0, 1)], q1s = pq[az_slot(1, 1)];
        float p3s = pq[az_slot(0, 3)], q3s = pq[az_slot(1, 3)];
        pp  = fmaf(w2_extra, fmaf(p1s, p1s, p3s * p3s), pp);
        mix = fmaf(w2_extra, fmaf(p1s, q1s, p3s * q3s), mix);
        qq  = fmaf(w2_extra, fmaf(q1s, q1s, q3s * q3s), qq);
        gp_cub = fmaf(g48, pp, fmaf(2.0f * g49, mix, g50 * qq));
        gq_cub = fmaf(g49, pp, fmaf(2.0f * g50, mix, g51 * qq));
    }
    __syncwarp(full);

    if (l >= 12 && l < 17) {
        const float* qv = tmp.qs[l - 12];
        gp_cub += (qv[0] + qv[1]) + (qv[2] + qv[3]);
        gq_cub += (qv[4] + qv[5]) + (qv[6] + qv[7]);
    }
    const int src_pq = (ch >= 3) ? (12 + ch - 3) : 0;
    const float gp_b = __shfl_sync(full, gp_cub, src_pq);
    const float gq_b = __shfl_sync(full, gq_cub, src_pq);
    float dv = (ch >= 3) ? fmaf(gp_b, rw.wp2[2 * c + 0], gq_b * rw.wp2[2 * c + 1]) : 0.0f;

    const float v0 = __shfl_sync(full, sv_v, base4 + 0);
    const float v1 = __shfl_sync(full, sv_v, base4 + 1);
    const float v2 = __shfl_sync(full, sv_v, base4 + 2);
    const float v3 = __shfl_sync(full, sv_v, base4 + 3);
    const int bo = (ch < 3) ? 8 : 18;
    const int i0 = (c == 0) ? 0 : ((c == 1) ? 1 : ((c == 2) ? 2 : 3));
    const int i1 = (c == 0) ? 1 : ((c == 1) ? 4 : ((c == 2) ? 5 : 6));
    const int i2 = (c == 0) ? 2 : ((c == 1) ? 5 : ((c == 2) ? 7 : 8));
    const int i3 = (c == 0) ? 3 : ((c == 1) ? 6 : ((c == 2) ? 8 : 9));
    dv = fmaf(g[bo + i0], v0, fmaf(g[bo + i1], v1, fmaf(g[bo + i2], v2, fmaf(g[bo + i3], v3, dv))));

    if (ch < 3) {
        const float* xv = tmp.u[ch];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b >= c) {
                int k = 28 + 2 * tri4_pack_ordered(c, b);
                dv = fmaf(g[k], xv[b], dv);
                dv = fmaf(g[k + 1], xv[b + 4], dv);
            }
        }
        dv += tmp.qdu(ch)[c] + tmp.qdu(ch)[c + 4];
    }

    const float inv0 = pq[6], invp = pq[7];
    const float proj_sum = sum32_f(dv * sv_v);
    const float g0_f0_sum = sum32_f((l < 8) ? (g0_l * sv_f0) : 0.0f);
    const float gd0 = fmaf(-g0_f0_sum, inv0, g60) * (0.5f * inv0);
    const float gdp = fmaf(-proj_sum, invp, g61) * (0.5f * invp);

    const float dv0 = __shfl_sync(full, dv, base4 + 0);
    const float dv1 = __shfl_sync(full, dv, base4 + 1);
    const float dv2 = __shfl_sync(full, dv, base4 + 2);
    const float dv3 = __shfl_sync(full, dv, base4 + 3);
    const float* mat = (ch < 3) ? rw.a1 : rw.a2;
    const float dm = fmaf(dv3, mat[4 * c + 3], fmaf(dv2, mat[4 * c + 2], fmaf(dv1, mat[4 * c + 1], dv0 * mat[4 * c + 0])));
    g_red[int64_t(a_idx) * 48 + l] = dm * invp;
    if (l < 16) {
        g_red[int64_t(a_idx) * 48 + 32 + l] = (l < 8) ? (g0_l * inv0) : ((l == 8) ? gd0 : ((l == 9) ? gdp : 0.0f));
    }
}

template<bool FullE>
DEVICE void g06m_sq54_512t_2b_core(
    const double* __restrict__ x_pos, const GI* __restrict__ types,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const uint64_t* __restrict__ D, int* __restrict__ err, const gvec4* __restrict__ rad_tab,
    const GI4* __restrict__ weight, const GF* __restrict__ bias, const GF* __restrict__ scales,
    float fb3, float mean0, float meanp, int N, int T, int cap, int ns
) {
    #pragma clang fp contract(fast)
    constexpr int A_CTA = 16, SM = 32, PLANE = 1024;
    static constexpr int L_OFF[6]   = {0, 9216, 23040, 36864, 50688, 64512};
    static constexpr int L_WORDS[6] = {9216, 13824, 13824, 13824, 13824, 9216};
    struct FrontNoRes {
        RoFwdSlot32 fw[A_CTA];
        float red_lds[A_CTA][48];
        float s_sc[16][8];
        float s_sh[16][8];
    };
    struct Reverse { OverlayBack bw[A_CTA]; };
    // Dual-Init 2-Buf Layout (140 KiB <= 147456B, preserving 48 KiB L1D!):
    //   w[0] = 0..56 KiB, w[1] = 56..112 KiB (BOTH 4096B aligned, 100% disjoint from FrontNoRes!)
    //   FrontNoRes (12.5 KiB) aliased directly inside act.a (24 KiB) at offset 112 KiB.
    struct alignas(4096) SqState54_2B {
        I4 w[2][AW_PAD];
        union {
            FrontNoRes front;
            I2 a[3 * PLANE];
        } act;
        double e[3][16];
        SharedROWeights rw;
    };
    union alignas(4096) Arena {
        SqState54_2B fit;
        Reverse rb;
    };
    static_assert(__builtin_offsetof(SqState54_2B, w) == 0);
    static_assert((AW_PAD * 16) % 4096 == 0);
    static_assert(__builtin_offsetof(SqState54_2B, act.a) == 2 * AW_PAD * 16);
    static_assert(sizeof(FrontNoRes) <= 3 * PLANE * sizeof(I2));
    static_assert(sizeof(Reverse) <= __builtin_offsetof(SqState54_2B, rw));
    static_assert(sizeof(Arena) <= 147456);
    __shared__ __align__(4096) Arena scratch;
    SqState54_2B& s = scratch.fit;

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if (T < 1 || Word(T) > 4u || N < 1 || N > 16384 || ns < 1 || ns > 1024 || cap < 1) {
        if (!tid && err) atomicMax(err, 1);
        return;
    }

    // Dual-Init: fire BOTH L0 (w[0], bar0) AND L1 (w[1], bar1) BEFORE K1 + RO_fwd; bar=12 sq_active-only!
    __musa::async_barrier bar0(1);
    __musa::async_barrier bar1(2);
    if (tid < 32) {
        bar0.init_arrival(12);
        bar1.init_arrival(12);
    }
    fetch_words<L_OFF[0], L_WORDS[0]>(s.w[0], weight, bar0);
    fetch_words<L_OFF[1], L_WORDS[1]>(s.w[1], weight, bar1);
    stage_ro_weights(s.rw, D, tid);

    const auto sc_g = desc_ptr<const gfloat*>(D, DESC_SCALE8);
    const auto sh_g = desc_ptr<const gfloat*>(D, DESC_SHIFT8);
    if (tid < 8 * T * T) {
        s.act.front.s_sc[tid >> 3][tid & 7] = sc_g[tid];
        s.act.front.s_sh[tid >> 3][tid & 7] = sh_g[tid];
    }
    __syncthreads_lm();

    const int cta_atom0 = int(blockIdx.x) * A_CTA;
    const int atom = cta_atom0 + warp;
    const int safe = (atom < N) ? atom : 0;
    int ti = (atom < N) ? int(types[safe]) : 0;
    int count = (atom < N) ? cnt[safe] : 0;
    if (Word(ti) >= Word(T) || Word(count) > Word(cap)) {
        if (!lane && err) atomicMax(err, 1);
        ti = count = 0;
    }

    {
        #pragma clang fp contract(fast)
        using namespace lowreg;
        constexpr Word full = 0xffffffffu;
        const Word below = (1u << lane) - 1;
        const int64_t row = int64_t(safe) * cap;
        const double xi = x_pos[3 * int64_t(safe) + 0];
        const double yi = x_pos[3 * int64_t(safe) + 1];
        const double zi = x_pos[3 * int64_t(safe) + 2];
        const auto geom16  = desc_ptr<gvec4*>(D, DESC_EDGE_DR);
        const auto act_cnt = desc_ptr<gint32*>(D, DESC_ACT_CNT);

        Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
        fvec4 lo{}, hi{};
        float den = 0.0f, den2 = 0.0f;
        int active = 0;

        Word raw_cur = (lane < count) ? Word(nbr[row + lane]) : 0u;
        #pragma unroll 1
        for (int base = 0; base < count; base += 32) {
            int p = base + lane;
            Word tag = raw_cur;
            int p_nxt = p + 32;
            raw_cur = (p_nxt < count) ? Word(nbr[row + p_nxt]) : 0u;
            int j = int(tag >> 10), sid = int(tag & 1023u);
            bool valid = (p < count) && (j < N) && (sid < ns);
            if (p < count && !valid && err) atomicMax(err, 1);
            double vx64 = 0.0, vy64 = 0.0, vz64 = 0.0;
            {
                #pragma clang fp contract(off)
                if (valid) {
                    const int64_t j64 = int64_t(j);
                    vx64 = (x_pos[3 * j64 + 0] - xi) + shifts[3 * sid + 0];
                    vy64 = (x_pos[3 * j64 + 1] - yi) + shifts[3 * sid + 1];
                    vz64 = (x_pos[3 * j64 + 2] - zi) + shifts[3 * sid + 2];
                }
            }
            float dx = float(vx64), dy = float(vy64), dz = float(vz64);
            float r2f = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            bool keep = valid && (r2f > 0.0f) && (r2f <= 36.0f);
            Word mask = __ballot_sync(full, keep);
            float ux = 0.0f, uy = 0.0f, uz = 0.0f;
            fvec4 b{};
            if (keep) {
                int tj = int(types[j]);
                if (Word(tj) >= Word(T)) { if (err) atomicMax(err, 1); tj = 0; }
                int dst = active + __popc(mask & below);
                int word = int(tag & 0xffffffu) | (tj << 24);
                geom16[row + dst] = fvec4{dx, dy, dz, __int_as_float(word)};
                float norm2 = r2f + 1.0e-14f;
                float inv = __musa_rsqrt_rn_f(norm2);
                float r = norm2 * inv;
                ux = dx * inv; uy = dy * inv; uz = dz * inv;
                float e = env_only_fast(r), e2 = e * e;
                den += e2; den2 = fmaf(e2, e2, den2);
                float sp;
                int bin = cub_lookup(r, sp);
                int ij = ti * T + tj;
                const fvec4 sc0 = *reinterpret_cast<const fvec4*>(s.act.front.s_sc[ij] + 0);
                const fvec4 sc1 = *reinterpret_cast<const fvec4*>(s.act.front.s_sc[ij] + 4);
                const fvec4 sh0 = *reinterpret_cast<const fvec4*>(s.act.front.s_sh[ij] + 0);
                const fvec4 sh1 = *reinterpret_cast<const fvec4*>(s.act.front.s_sh[ij] + 4);
                const gvec4* qbase = rad_tab + 8 * bin;
                fvec4 q0 = qbase[0], q1 = qbase[1], q2 = qbase[2], q3 = qbase[3];
                float a0 = e * fmaf(fmaf(fmaf(fmaf(q0.w, sp, q0.z), sp, q0.y), sp, q0.x), sc0.x, sh0.x);
                float a1 = e * fmaf(fmaf(fmaf(fmaf(q1.w, sp, q1.z), sp, q1.y), sp, q1.x), sc0.y, sh0.y);
                float a2 = e * fmaf(fmaf(fmaf(fmaf(q2.w, sp, q2.z), sp, q2.y), sp, q2.x), sc0.z, sh0.z);
                float a3 = e * fmaf(fmaf(fmaf(fmaf(q3.w, sp, q3.z), sp, q3.y), sp, q3.x), sc0.w, sh0.w);
                lo.x += a0; lo.y += a1; lo.z += a2; lo.w += a3;
                b = fvec4{a0 * e, a1 * e, a2 * e, a3 * e};
                fvec4 q4 = qbase[4], q5 = qbase[5], q6 = qbase[6], q7 = qbase[7];
                hi.x += e * fmaf(fmaf(fmaf(fmaf(q4.w, sp, q4.z), sp, q4.y), sp, q4.x), sc1.x, sh1.x);
                hi.y += e * fmaf(fmaf(fmaf(fmaf(q5.w, sp, q5.z), sp, q5.y), sp, q5.x), sc1.y, sh1.y);
                hi.z += e * fmaf(fmaf(fmaf(fmaf(q6.w, sp, q6.z), sp, q6.y), sp, q6.x), sc1.z, sh1.z);
                hi.w += e * fmaf(fmaf(fmaf(fmaf(q7.w, sp, q7.z), sp, q7.y), sp, q7.x), sc1.w, sh1.w);
            }
            active += __popc(mask);
            if (mask) {
                bool odd = lane & 1;
                float aa = odd ? b.y : b.x, cc = odd ? b.x : b.y;
                float ff = odd ? b.w : b.z, gg = odd ? b.z : b.w;
                float cp = __shfl_xor_sync(full, cc, 1);
                float gp = __shfl_xor_sync(full, gg, 1);
                add10_m(h0, ux, aa, ff, cp, gp);
                add10_m(h1, uy, aa, ff, cp, gp);
                add10_m(h2, uz, aa, ff, cp, gp);
                add10_m(h3, harmonic_lane(3, ux, uy, uz), aa, ff, cp, gp);
                add10_m(h4, harmonic_lane(4, ux, uy, uz), aa, ff, cp, gp);
                add10_m(h5, harmonic_lane(5, ux, uy, uz), aa, ff, cp, gp);
                add10_m(h6, harmonic_lane(6, ux, uy, uz), aa, ff, cp, gp);
                add10_m(h7, harmonic_lane(7, ux, uy, uz), aa, ff, cp, gp);
            }
        }
        if (!lane && atom < N) act_cnt[atom] = active;
        float sv_f = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
        float density = fold_pair_xor<1>(den, den2, lane);
        density += __shfl_xor_sync(full, density, 2);
        density += __shfl_xor_sync(full, density, 4);
        float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
        float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
        float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
        float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
        float uf = fold_pair_xor<8>(r0, r1, lane), vf = fold_pair_xor<8>(r2, r3, lane);
        float sd = fold_pair_xor<8>(sv_f, density, lane);
        s.act.front.red_lds[warp][lane] = fold_pair_xor<16>(uf, vf, lane);
        sd += __shfl_xor_sync(full, sd, 16);
        if (lane < 16) s.act.front.red_lds[warp][32 + lane] = (lane < 10) ? sd : 0.0f;
    }
    __syncwarp(0xffffffffu);
    asm volatile("" ::: "memory");

    fvec4 fx{};
    float sv_v = 0.0f, sv_pq = 0.0f, sv_f0 = 0.0f;
    ro_fwd_32l(s.act.front.fw[warp], s.rw, s.act.front.red_lds[warp],
               fx, sv_v, sv_pq, sv_f0, mean0, meanp, atom, N);
    __syncthreads_lm();

    auto stash_54 = [&](int row, int pair, F4 av) {
        HalfPair u = split2(av.x, av.y), v = split2(av.z, av.w);
        int pos = pair < 16 ? row * 16 + pair : 32 * 16 + row * 8 + pair - 16;
        I2* dst = s.act.a + sq_slot_al(pos);
        dst[0] = I2{u.hi, v.hi}; dst[PLANE] = I2{u.mid, v.mid}; dst[2 * PLANE] = I2{u.lo, v.lo};
    };
    if (lane < 16) stash_54(warp, lane, F4{fx.x, fx.y, fx.z, fx.w});
    if (tid < 16 * 16) {
        I2* dst = s.act.a + sq_slot_al((16 + (tid >> 4)) * 16 + (tid & 15));
        dst[0] = I2{0, 0}; dst[PLANE] = I2{0, 0}; dst[2 * PLANE] = I2{0, 0};
    } else if (tid < 16 * 16 + 16 * 8) {
        int p = tid - 16 * 16;
        I2* dst = s.act.a + sq_slot_al(32 * 16 + (16 + (p >> 3)) * 8 + (p & 7));
        dst[0] = I2{0, 0}; dst[PLANE] = I2{0, 0}; dst[2 * PLANE] = I2{0, 0};
    }

    const bool sq_active = (tid < 384);
    const int gq = sq_active ? (tid / 128) : 0;
    const int gr = sq_active ? ((tid % 128) / 8) : 0;
    const int q  = sq_active ? (gq * 8 + (tid & 7)) : 0;
    const auto b0 = desc_ptr<const GF*>(D, DESC_B0_TYPE);
    F4 seed = sq_active ? bias4(b0 + clamp_ty(types, cta_atom0 + gr, N, T) * 96, q * 4) : F4{};
    F4 prev = {}, d0 = {}, d1 = {};
    __syncthreads_lm();
    asm volatile("" ::: "memory");

    auto run_layer = [&](auto L_tag) {
        constexpr int L = decltype(L_tag)::value;
        X6Diag d = {};
        auto& b_cur = (L & 1) ? bar1 : bar0;
        if (sq_active) {
            unsigned ph = b_cur.arrive(); b_cur.wait(ph);
            madd_sq_x6<3, 64, 1, SM, PLANE>(s.act.a, s.w[L & 1], 0, gq, d);
            if constexpr (L > 0) madd_sq_x6<3, 32, 1, SM, PLANE>(s.act.a, s.w[L & 1], 0, gq, d);
            __musa_sqmma_wait();

            F4 out0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) out0[r] = x6sum(d.hi.f[r], d.mid.f[r], d.lo.f[r]);
            F4 z = add4(out0, seed), next;
            if constexpr (L < 3) {
                F4 h, dv, b = bias4(bias + 96 * L, 4 * q);
                silu_tanh(z, h, dv);
                seed = b;
                if constexpr (L == 0) { next = h; prev = h; d0 = dv; }
                else if constexpr (L == 1) { next = add4(prev, h); prev = next; d1 = dv; }
                else {
                    if constexpr (FullE) {
                        #pragma clang fp contract(off)
                        F4 h2 = add4(prev, h);
                        double ev = double(h2.x) * double(b.x) + double(h2.y) * double(b.y)
                                  + double(h2.z) * double(b.z) + double(h2.w) * double(b.w);
                        double tot = sum8(ev);
                        if (!(tid & 7)) s.e[gq][gr] = tot;
                    }
                    next = mul4(dv, b);
                }
            } else {
                next = mul4(z, (L == 3) ? d1 : d0);
                seed = z;
            }
            stash_54(gr, q, next);
        }
        __syncthreads_lm();
        if constexpr (L <= 3) {
            fetch_words<L_OFF[L + 2], L_WORDS[L + 2]>(s.w[L & 1], weight, b_cur);
        }
    };

    run_layer(IntTag<0>{});
    run_layer(IntTag<1>{});
    run_layer(IntTag<2>{});
    run_layer(IntTag<3>{});
    run_layer(IntTag<4>{});

    if constexpr (FullE) {
        if (tid < A_CTA && (cta_atom0 + tid) < N) {
            #pragma clang fp contract(off)
            const auto out_bias = desc_ptr<const GD*>(D, DESC_OUT_BIAS);
            const auto atom_e   = desc_ptr<GD*>(D, DESC_ATOM_E);
            double tot = s.e[0][tid] + s.e[1][tid] + s.e[2][tid];
            atom_e[cta_atom0 + tid] = (tot + double(fb3)) + out_bias[clamp_ty(types, cta_atom0 + tid, N, T)];
        }
    }

    X6Diag d5 = {};
    if (sq_active) {
        unsigned ph5 = bar1.arrive(); bar1.wait(ph5);
        if (gq < 2) {
            madd_sq_x6<2, 64, 1, SM, PLANE>(s.act.a, s.w[1], 0, gq, d5);
            madd_sq_x6<2, 32, 1, SM, PLANE>(s.act.a, s.w[1], 0, gq, d5);
            __musa_sqmma_wait();
        }
    }
    __syncthreads_lm();
    if (sq_active && q < 16) {
        F4 out5;
        #pragma unroll
        for (int r = 0; r < 4; ++r) out5[r] = x6sum(d5.hi.f[r], d5.mid.f[r], d5.lo.f[r]);
        F4 vx = mul4(out5, bias4(scales, q * 4));
        reinterpret_cast<fvec4*>(scratch.rb.bw[gr].g)[q] = fvec4{vx.x, vx.y, vx.z, vx.w};
    }
    __syncthreads_lm();
    asm volatile("" ::: "memory");

    ro_bwd_32l(scratch.rb.bw[warp], s.rw, sv_v, sv_pq, sv_f0, desc_ptr<gfloat*>(D, DESC_G_RED), atom, N);
}
#endif // UNITS 7..8

// ============================================================================
// UNITS 9..12: G06-M K3 Order16 Cubic + HW rsqrt + LSO + AY 96r
//   0-bit identical force across f0, f1, efv_v0, efv_v1 (+ strict FP64 VIR_SOA on v1)!
// ============================================================================
#if V18_G06_UNIT >= 9 && V18_G06_UNIT <= 12
template<bool DoBaoab, bool Final, bool DoVirial>
__device__ __forceinline__ void g06m_k3_o16_cub_core(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    #pragma clang fp contract(off)
    constexpr int W = 4;
    constexpr int stride = 1;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, i = int(blockIdx.x) * W + w;
    if (T_ACT < 1 || Word(T_ACT) > 2u) { if (!tid && FLAG) atomicMax(FLAG, 4); return; }

    const auto geom16     = desc_ptr<const gvec4*>(DESC, DESC_EDGE_DR);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const auto ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const auto G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const auto scale      = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const auto shift      = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);

    __shared__ __align__(16) fvec4 gi[W][12];
    __shared__ __align__(16) float s_sc[4][8], s_sh[4][8];
    if (tid < 8 * T_ACT * T_ACT) {
        s_sc[tid / 8][tid % 8] = scale[tid];
        s_sh[tid / 8][tid % 8] = shift[tid];
    }
    if (i < N && lane < 12)
        gi[w][lane] = reinterpret_cast<const gvec4*>(G_RED)[12 * (i < N ? i : 0) + (lane < 12 ? lane : 0)];
    __syncthreads_lm();
    if (i >= N) return;

    int ti = clamp_type(ATYPE[i], T_ACT);
    int raw = ACT_CNT[i];
    int act_cnt = raw < 0 ? 0 : (raw > CAP ? CAP : raw);
    const fvec4* s_gi_v4 = gi[w];
    const float* scalar = reinterpret_cast<const float*>(s_gi_v4 + 8);
    const float gi40 = scalar[8], gi41 = scalar[9];
    const int row = i * CAP;

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw0 = 0.0, vw1 = 0.0, vw2 = 0.0, vw3 = 0.0, vw4 = 0.0, vw5 = 0.0, vw6 = 0.0, vw7 = 0.0, vw8 = 0.0;
    double xi_v = 0.0, yi_v = 0.0, zi_v = 0.0;
    if constexpr (DoVirial) { xi_v = X_IN[3 * i]; yi_v = X_IN[3 * i + 1]; zi_v = X_IN[3 * i + 2]; }

    #pragma unroll 1
    for (int base = 0; base < act_cnt; base += 32) {
        #pragma clang fp contract(off)
        int p = base + lane;
        fvec4 pkt = (p < act_cnt) ? geom16[row + p] : fvec4{};
        Word tag = Word(__float_as_int(pkt.w));
        int j = (tag >> 10) & 16383, sid = tag & 1023, tj = tag >> 24;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        double d0v = 0.0, d1v = 0.0, d2v = 0.0;
        if (p < act_cnt && j < N && sid < NS) {
            if (tj >= T_ACT) tj = 0;
            const int64_t j64 = static_cast<int64_t>(j);
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            fvec4 js0 = gj[8];
            asm volatile("" ::: "memory");
            fvec4 js1 = gj[8 + stride];
            asm volatile("" ::: "memory");
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
            float dx = pkt.x, dy = pkt.y, dz = pkt.z;
            float norm2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(norm2);
            float r   = norm2 * inv;
            float x   = dx * inv, y = dy * inv, z = dz * inv;

            float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx  = 1.0f - uc;
            float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
            float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = cub_lookup(r, s);
            int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
            auto channel = [&](int c, float& Ri, float& Rj, float& dAi, float& dAj) {
                #pragma clang fp contract(off)
                fvec4 qc = SPLINE_TAB[8 * bin + c * stride];
                float dp = fmaf(fmaf(qc.w, 1.5f * s, qc.z), 2.0f * s, qc.y);
                float pv = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float si = s_sc[ij][c], sj = s_sc[ji][c];
                Ri = fmaf(pv, si, s_sh[ij][c]);
                Rj = fmaf(pv, sj, s_sh[ji][c]);
                dAi = fmaf(de, Ri, env * si * dp);
                dAj = fmaf(de, Rj, env * sj * dp);
            };
            float ci = 0.0f, cj = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = 4 + k;
                if (k == 2 || (k & 1)) asm volatile("" ::: "memory");
                float Ri, Rj, dAi, dAj;
                channel(c, Ri, Rj, dAi, dAj);
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(js1[k], dAj, cj);
            }
            float env2 = env * env;
            float density = fmaf(2.0f * env, gi40 + jd.x, (4.0f * (env2 * env)) * (gi41 + jd.y));

            float Bi[4], Bj[4], dBi[4], dBj[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                asm volatile("" ::: "memory");
                float Ri, Rj, dAi, dAj;
                channel(c, Ri, Rj, dAi, dAj);
                float Ai = env * Ri, Aj = env * Rj;
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(js0[c], dAj, cj);
                Bi[c]  = env * Ai;
                Bj[c]  = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi);
                dBj[c] = fmaf(de, Aj, env * dAj);
            }
            float gc = fmaf(density, de, ci + cj);

            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                asm volatile("" ::: "memory");
                float h = harmonic_lane(l, x, y, z);
                fvec4 vi = s_gi_v4[l];
                fvec4 vj = gj[l * stride];
                fvec2 ib = cross_dot(vi, Bi, dBi);
                fvec2 jb = cross_dot(vj, Bj, dBj);
                float cb = (l < 3) ? (ib.x - jb.x) : (ib.x + jb.x);
                float dl = (l < 3) ? (ib.y - jb.y) : (ib.y + jb.y);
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
            float dot = fmaf(gx, x, fmaf(gy, y, gz * z));
            fx = fmaf(gc, x, fmaf(-dot, x, gx) * inv);
            fy = fmaf(gc, y, fmaf(-dot, y, gy) * inv);
            fz = fmaf(gc, z, fmaf(-dot, z, gz) * inv);
            if constexpr (DoVirial) {
                #pragma clang fp contract(off)
                d0v = (X_IN[3 * j64 + 0] - xi_v) + SHIFTS[3 * sid + 0];
                d1v = (X_IN[3 * j64 + 1] - yi_v) + SHIFTS[3 * sid + 1];
                d2v = (X_IN[3 * j64 + 2] - zi_v) + SHIFTS[3 * sid + 2];
            }
        }
        const float ux = __shfl_down_sync(0xffffffffu, fx, 16);
        const float uy = __shfl_down_sync(0xffffffffu, fy, 16);
        const float uz = __shfl_down_sync(0xffffffffu, fz, 16);
        if (lane < 16 && p < act_cnt) {
            ax += double(fx); ay += double(fy); az += double(fz);
            if (p + 16 < act_cnt) {
                ax += double(ux); ay += double(uy); az += double(uz);
            }
        }
        if constexpr (DoVirial) {
            #pragma clang fp contract(off)
            if (p < act_cnt) {
                double f0 = double(fx), f1 = double(fy), f2 = double(fz);
                vw0 += d0v * f0; vw1 += d0v * f1; vw2 += d0v * f2;
                vw3 += d1v * f0; vw4 += d1v * f1; vw5 += d1v * f2;
                vw6 += d2v * f0; vw7 += d2v * f1; vw8 += d2v * f2;
            }
        }
    }
    ax = wsum64_width<16>(ax);
    ay = wsum64_width<16>(ay);
    az = wsum64_width<16>(az);
    if constexpr (DoVirial) {
        vw0 = wsum64_width<32>(vw0); vw1 = wsum64_width<32>(vw1); vw2 = wsum64_width<32>(vw2);
        vw3 = wsum64_width<32>(vw3); vw4 = wsum64_width<32>(vw4); vw5 = wsum64_width<32>(vw5);
        vw6 = wsum64_width<32>(vw6); vw7 = wsum64_width<32>(vw7); vw8 = wsum64_width<32>(vw8);
    }
    if (!lane) {
        if constexpr (DoVirial) {
            #pragma clang fp contract(off)
            auto VIR_SOA = desc_ptr<gdouble*>(DESC, DESC_VIR_SOA);
            double vw[9] = {vw0, vw1, vw2, vw3, vw4, vw5, vw6, vw7, vw8};
            #pragma unroll
            for (int c = 0; c < 9; ++c) VIR_SOA[c * N + i] = -0.5 * vw[c];
        }
        if constexpr (DoBaoab) {
            const double xi = X_IN[3 * i], yi = X_IN[3 * i + 1], zi = X_IN[3 * i + 2];
            k3_write_forces_or_baoab<true, Final, true>(
                i, i, xi, yi, zi, ax, ay, az, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM,
                PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, SUB_STEP, ADVANCE_STEPS,
                BAOAB_FLAGS & 1, BAOAB_FLAGS & 2, BAOAB_FLAGS & 4, BAOAB_FLAGS);
        } else {
            FORCE_OUT[3 * int64_t(i) + 0] = ax;
            FORCE_OUT[3 * int64_t(i) + 1] = ay;
            FORCE_OUT[3 * int64_t(i) + 2] = az;
        }
    }
}
#endif // UNITS 9..12

} // namespace v18g06

// ============================================================================
// EXTERN "C" __global__ ENTRY POINTS (12 kernels, ABI <= 164B)
// ============================================================================
#if V18_G06_UNIT == 1
extern "C" __global__ __launch_bounds__(128) void v18_g06l_k1_p1rsq_cub(
    const double* __restrict__ x, const int32_t* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const uint64_t* __restrict__ D, int* __restrict__ err, const gvec4* __restrict__ rad_tab,
    int n, int types, int cap, int ns) {
    v18g06::g06l_k1_p1rsq_cub_core(x, type, nbr, cnt, shifts, D, err, rad_tab, n, types, cap, ns);
}
#elif V18_G06_UNIT == 2
extern "C" __global__ __launch_bounds__(768) void v18_g06l_s1_48w_rt(
    const v18g06::GI* __restrict__ types, const uint64_t* __restrict__ D,
    const v18g06::GI4* __restrict__ weight, const v18g06::GF* __restrict__ bias, const v18g06::GF* __restrict__ scales,
    float fb3, float mean0, float meanp, int N, int T, int eflag) {
    v18g06::g06l_s1_48w_rt_core(types, D, weight, bias, scales, fb3, mean0, meanp, N, T, eflag);
}
#elif V18_G06_UNIT == 3
extern "C" __global__ __launch_bounds__(128) void v18_g06l_k3_s16_pkt_f0(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const gvec4* __restrict__ PKT_TAB, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) {
    v18g06::g06l_k3_s16_pkt_core<true, false, false>(
        X_IN, ATYPE, nullptr, PKT_TAB, DESC, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM,
        PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS);
}
#elif V18_G06_UNIT == 4
extern "C" __global__ __launch_bounds__(128) void v18_g06l_k3_s16_pkt_f1(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const gvec4* __restrict__ PKT_TAB, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) {
    v18g06::g06l_k3_s16_pkt_core<true, true, false>(
        X_IN, ATYPE, nullptr, PKT_TAB, DESC, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM,
        PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS);
}
#elif V18_G06_UNIT == 5
extern "C" __global__ __launch_bounds__(128) void v18_g06l_k3_s16_pkt_efv_v0(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const gvec4* __restrict__ PKT_TAB,
    const uint64_t* __restrict__ DESC, double* __restrict__ FORCE_OUT,
    int N, int T_ACT, int CAP, int NS) {
    v18g06::g06l_k3_s16_pkt_core<false, false, false>(
        X_IN, ATYPE, SHIFTS, PKT_TAB, DESC, FORCE_OUT, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, N, T_ACT, CAP, NS, 0, 0, 0);
}
#elif V18_G06_UNIT == 6
extern "C" __global__ __launch_bounds__(128) void v18_g06l_k3_s16_pkt_efv_v1(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const gvec4* __restrict__ PKT_TAB,
    const uint64_t* __restrict__ DESC, double* __restrict__ FORCE_OUT,
    int N, int T_ACT, int CAP, int NS) {
    v18g06::g06l_k3_s16_pkt_core<false, false, true>(
        X_IN, ATYPE, SHIFTS, PKT_TAB, DESC, FORCE_OUT, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, N, T_ACT, CAP, NS, 0, 0, 0);
}
#elif V18_G06_UNIT == 7
extern "C" __global__ __launch_bounds__(512) void v18_g06m_k12_sq54_1b_e0(
    const double* __restrict__ x, const v18g06::GI* __restrict__ types,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const uint64_t* __restrict__ D, int* __restrict__ err, const gvec4* __restrict__ rad_tab,
    const v18g06::GI4* __restrict__ weight, const v18g06::GF* __restrict__ bias, const v18g06::GF* __restrict__ scales,
    float fb3, float mean0, float meanp, int N, int T, int cap, int ns) {
    v18g06::g06m_sq54_512t_2b_core<false>(x, types, nbr, cnt, shifts, D, err, rad_tab, weight, bias, scales, fb3, mean0, meanp, N, T, cap, ns);
}
#elif V18_G06_UNIT == 8
extern "C" __global__ __launch_bounds__(512) void v18_g06m_k12_sq54_1b_e1(
    const double* __restrict__ x, const v18g06::GI* __restrict__ types,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const uint64_t* __restrict__ D, int* __restrict__ err, const gvec4* __restrict__ rad_tab,
    const v18g06::GI4* __restrict__ weight, const v18g06::GF* __restrict__ bias, const v18g06::GF* __restrict__ scales,
    float fb3, float mean0, float meanp, int N, int T, int cap, int ns) {
    v18g06::g06m_sq54_512t_2b_core<true>(x, types, nbr, cnt, shifts, D, err, rad_tab, weight, bias, scales, fb3, mean0, meanp, N, T, cap, ns);
}
#elif V18_G06_UNIT == 9
BAOAB(v18_g06m_k3_o16_cub_f0, 128, v18g06::g06m_k3_o16_cub_core<true, false, false>)
#elif V18_G06_UNIT == 10
BAOAB(v18_g06m_k3_o16_cub_f1, 128, v18g06::g06m_k3_o16_cub_core<true, true, false>)
#elif V18_G06_UNIT == 11
EFV(v18_g06m_k3_o16_cub_efv_v0, 128, v18g06::g06m_k3_o16_cub_core<false, false, false>)
#elif V18_G06_UNIT == 12
EFV(v18_g06m_k3_o16_cub_efv_v1, 128, v18g06::g06m_k3_o16_cub_core<false, false, true>)
#endif
