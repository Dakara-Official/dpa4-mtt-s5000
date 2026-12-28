// :v19 Group 19 L-tier & M-tier Production Kernels for MTT S5000 (mp_31).
// Strict compliance:
//   - Pure FP32 or full 3-slice x 6-term fp16x6 (SQMMA, sq_count == 66, sq_count % 6 == 0).
//   - ZERO mir_recolor on SQMMA unit (Unit 10); Astra-Y strictly on pure-FP32 K1/K3 units.
//   - Explicit #pragma clang fp contract(off) on 3-slice split2, x6finish, sum8, FP64 E/V/F/BAOAB.
//   - Runtime `int eflag` in Unit 10 -> identical g_red across eflag=0/1 -> dw_e0e1 == 0.
//   - Identical force kernels across MD, audit_steps, short_nve, and standalone EFV -> dw_f_md_efv == 0.
//
// Units (-DV19_LM_UNIT=1..14):
//   L-tier (1..5, cub_e42k_s16, paired w/ G17 v18_s1_48w_nored_e0/e1 & v18_k4_{baoab,efv}_mail4v4):
//     1: v19_assign160_all              (128T, 6 ptrs, 4 scals, plain llc fpc=off lso=false)
//     2: v19_k1_ce42_p1rsq_t3           (128T, 12 ptrs, 4 scals, K_NOLICM novec=F fpc=fast AY64/80)
//     3: v19_k1_ce42_p1rsq_t2           (128T, 12 ptrs, 4 scals, K_NOLICM novec=F s_shf C128 fpc=fast AY64/80)
//     4: v19_k3_arc8_ce42_r80_e0        (128T, 13 ptrs, 3 scals, ALanes=16 K_NOLICM novec=F fpc=fast AY64/80)
//     5: v19_k3_arc8_ce42_r80_e1        (128T, 13 ptrs, 3 scals, ALanes=16 K_NOLICM novec=F fpc=fast AY96/112)
//   M-tier (6..14, cub_e42k_s16, standard :v17 geom16.w format, wrote_geom16 == 5):
//     6: v19_m_k1_ce42_typed_t3         (128T, 12 ptrs, 4 scals, K_NOLICM fpc=fast AY64/80)
//     7: v19_m_k1_ce42_typed_t2         (128T, 12 ptrs, 4 scals, K_NOLICM fpc=fast AY64/80)
//     8: v19_m_k1_ce42_untyped_t3       (128T, 12 ptrs, 4 scals, K_NOLICM fpc=fast AY64/80)
//     9: v19_m_k1_ce42_untyped_t2       (128T, 12 ptrs, 4 scals, K_NOLICM fpc=fast AY64/80)
//    10: v19_m_s1_48w_2b_rt             (768T, 12 ptrs, 8 scals, SQ_BASE  fpc=fast lso=true, NO AY, sq=66)
//    11: v19_m_k3_4a32l_ce42_baoab_f0   (128T, 17 ptrs, 7 scals, K_NOLICM fpc=fast AY96)
//    12: v19_m_k3_4a32l_ce42_baoab_f1   (128T, 17 ptrs, 7 scals, K_NOLICM fpc=fast AY96/112)
//    13: v19_m_k3_4a32l_ce42_efv_v0     (128T, 10 ptrs, 3 scals, K_NOLICM fpc=fast AY96)
//    14: v19_m_k3_4a32l_ce42_efv_v1     (128T, 10 ptrs, 3 scals, K_NOLICM fpc=fast AY112/128)

#ifndef V19_LM_UNIT
#error "dpa4c_v19_lm_x6.mu requires -DV19_LM_UNIT=1..14"
#endif

// ============================================================================
// SECTION A: UNIT 10 — M-TIER 2-BUF 768T fp16x6 SQMMA S1 (NO AY, sq == 66)
// ============================================================================
#if V19_LM_UNIT == 10

#define V7_GROUP 13
#define DPA4C_G13_UNIT 99
#include "dpa4c_v12_k2_v14.mu"
#include <musa.h>
using namespace k2ro;

namespace v19lmsq {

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
using V   = F4[2];
using OverlayBack = AzBackQ;

template<int K> struct IntTag { static constexpr int value = K; };
struct alignas(8) HalfPair { int hi, mid, lo; };
struct alignas(32) X6Acc { float f[8]; };
struct X6Diag { X6Acc hi, mid, lo; };

static constexpr int L_OFF[6]   = {0, 9216, 23040, 36864, 50688, 64512};
static constexpr int L_WORDS[6] = {9216, 13824, 13824, 13824, 13824, 9216};

struct alignas(16) SharedROWeights {
    float a1[16];
    float a2[16];
    float wp2[8];
    SQD fvec4 matrix_row(int ch, int k) const {
        const float* base = (ch < 3 ? a1 : a2) + 4 * k;
        return *reinterpret_cast<const fvec4*>(base);
    }
    SQD fvec2 projection_row(int k) const {
        return *reinterpret_cast<const fvec2*>(wp2 + 2 * k);
    }
};

SQD void stage_ro_weights(SharedROWeights& rw, const gfloat* a1, const gfloat* a2, const gfloat* wp2, int tid) {
    if (tid < 16) { rw.a1[tid] = a1[tid]; rw.a2[tid] = a2[tid]; }
    if (tid < 8)  rw.wp2[tid] = wp2[tid];
}

// Strict IEEE error-free 3-slice splitting: NEVER contract!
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
SQD X6Acc x6finish(const X6Diag& d) {
    #pragma clang fp contract(off)
    X6Acc o;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        o.f[i] = fmaf(fmaf(d.lo.f[i], 0x1p-11f, d.mid.f[i]), 0x1p-11f, d.hi.f[i]);
    return o;
}
SQD F4 add4(F4 x, F4 y) { return {x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w}; }
SQD F4 mul4(F4 x, F4 y) { return {x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w}; }
SQD F4 bias4(const GF* b, int k) { return {b[k], b[k + 1], b[k + 2], b[k + 3]}; }

SQD int clamp_ty(const GI* t, int i, int n, int T) {
    if (i >= n) return 0;
    int v = t[i];
    return unsigned(v) < unsigned(T) ? v : 0;
}
SQD void silu_crosstanh(F4 z, F4& h, F4& d) {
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
SQD float sum_8(float x, unsigned mask) {
    x += __shfl_xor_sync(mask, x, 4);
    x += __shfl_xor_sync(mask, x, 2);
    x += __shfl_xor_sync(mask, x, 1);
    return x;
}

template<typename RowPtr>
DEVICE void ro_forward_ldsro(
    AzFront* t, fvec4 (&z)[2], fvec4 (&saved)[2], float& saved_f0,
    const SharedROWeights& row_w, RowPtr row, float mean0, float meanp,
    int base, int atom_end
) {
    const int l = threadIdx.x & 31, g = l >> 3, ch = l & 7;
    if (base >= atom_end) return;
    float* v  = t[g].s.transformed;
    float* pq = t[g].s.pq;
    float* f  = t[g].f;
    {
        float r40 = row[40] + 0.25f, r41 = row[41] + 0.25f;
        float inv0 = __musa_rsqrt_rn_f(r40), invp = __musa_rsqrt_rn_f(r41);
        float d0 = r40 * inv0, dp = r41 * invp;
        float f0v = row[32 + ch] * inv0;
        f[ch] = f0v; saved_f0 = f0v;
        if (ch == 0) {
            pq[6] = inv0; pq[7] = invp; pq[3] = pq[11] = pq[14] = pq[15] = 0.0f;
            f[60] = d0 - mean0; f[61] = dp - meanp; f[62] = f[63] = 0.0f;
        }
        float m[4], tv[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) m[k] = row[4 * ch + k] * invp;
        const fvec4 a0 = row_w.matrix_row(ch, 0), a1r = row_w.matrix_row(ch, 1);
        const fvec4 a2r = row_w.matrix_row(ch, 2), a3 = row_w.matrix_row(ch, 3);
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            v[4 * ch + c] = tv[c] = fmaf(m[3], a3[c], fmaf(m[2], a2r[c], fmaf(m[1], a1r[c], m[0] * a0[c])));
        if (ch >= 3) {
            const fvec2 w0 = row_w.projection_row(0), w1 = row_w.projection_row(1);
            const fvec2 w2 = row_w.projection_row(2), w3 = row_w.projection_row(3);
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

DEVICE void ro_backward_ldsro(
    OverlayBack* t, const fvec4 (&saved)[2], float saved_f0,
    const SharedROWeights& row_w, gfloat* g_red, int base, int atom_end, int N
) {
    const int lane = threadIdx.x & 31, group = lane >> 3;
    if (base >= atom_end) return;
    const int ch = lane & 7, r = ch >> 2, c = ch & 3;
    auto& tmp = t[group];
    float* g = tmp.g;
    const float *v = tmp.v, *pq = tmp.pq;
    const fvec4 vc4 = saved[0];
    if (ch < 3) *reinterpret_cast<fvec4*>(tmp.v + 4 * ch) = vc4;
    if (lane < 16) reinterpret_cast<fvec4*>(t[lane >> 2].pq)[lane & 3] = saved[1];
    __syncwarp(0xffffffffu);
    const float g0 = g[ch], g60 = g[60], g61 = g[61];
    const float g48 = g[48], g49 = g[49], g50 = g[50], g51 = g[51], g52 = g[52 + ch];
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
        const float* q = tmp.qs[ch - 3];
        #pragma unroll
        for (int k = 0; k < 4; ++k) { gp += q[k]; gq += q[4 + k]; }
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
            for (int a = 0; a < 4; ++a) {
                const fvec2 wp = row_w.projection_row(a);
                vt_grad[a] = fmaf(gp, wp[0], gq * wp[1]);
            }
        }
        float g00, g01, g02, g03, g11, g12, g13, g22, g23, g33;
        const int bo = (ch < 3) ? 8 : 16;
        const fvec4 p0 = *reinterpret_cast<const fvec4*>(g + bo);
        const fvec4 p1 = *reinterpret_cast<const fvec4*>(g + bo + 4);
        const fvec4 p2 = *reinterpret_cast<const fvec4*>(g + bo + 8);
        if (ch < 3) {
            g00 = p0[0]; g01 = p0[1]; g02 = p0[2]; g03 = p0[3];
            g11 = p1[0]; g12 = p1[1]; g13 = p1[2]; g22 = p1[3]; g23 = p2[0]; g33 = p2[1];
        } else {
            g00 = p0[2]; g01 = p0[3]; g02 = p1[0]; g03 = p1[1];
            g11 = p1[2]; g12 = p1[3]; g13 = p2[0]; g22 = p2[1]; g23 = p2[2]; g33 = p2[3];
        }
        vt_grad[0] = fmaf(g00, vc4.x, fmaf(g01, vc4.y, fmaf(g02, vc4.z, fmaf(g03, vc4.w, vt_grad[0]))));
        vt_grad[1] = fmaf(g01, vc4.x, fmaf(g11, vc4.y, fmaf(g12, vc4.z, fmaf(g13, vc4.w, vt_grad[1]))));
        vt_grad[2] = fmaf(g02, vc4.x, fmaf(g12, vc4.y, fmaf(g22, vc4.z, fmaf(g23, vc4.w, vt_grad[2]))));
        vt_grad[3] = fmaf(g03, vc4.x, fmaf(g13, vc4.y, fmaf(g23, vc4.z, fmaf(g33, vc4.w, vt_grad[3]))));
        if (ch < 3) {
            const float* x = tmp.u[ch];
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                #pragma unroll 2
                for (int b = a; b < 4; ++b) {
                    int k = 28 + 2 * tri4_pack_ordered(a, b);
                    vt_grad[a] = fmaf(g[k],     x[b],     vt_grad[a]);
                    vt_grad[a] = fmaf(g[k + 1], x[b + 4], vt_grad[a]);
                }
                vt_grad[a] += tmp.qdu(ch)[a] + tmp.qdu(ch)[a + 4];
            }
        }
    }
    const float inv0 = pq[6], invp = pq[7];
    const float gs = g0 * inv0;
    const float proj = fmaf(vt_grad[3], vc4.w, fmaf(vt_grad[2], vc4.z, fmaf(vt_grad[1], vc4.y, vt_grad[0] * vc4.x)));
    fvec4 ga;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const fvec4 w = row_w.matrix_row(ch, k);
        float dm = fmaf(vt_grad[3], w[3], fmaf(vt_grad[2], w[2], fmaf(vt_grad[1], w[1], vt_grad[0] * w[0])));
        ga[k] = dm * invp;
    }
    const float gd0 = fmaf(-sum_8(g0 * saved_f0, 0xffffffffu), inv0, g60) * (0.5f * inv0);
    const float gdp = fmaf(-sum_8(proj, 0xffffffffu), invp, g61) * (0.5f * invp);
    __syncwarp(0xffffffffu);
    reinterpret_cast<fvec4*>(g)[ch] = ga;
    g[32 + ch] = gs;
    g[40 + ch] = (ch == 0) ? gd0 : ((ch == 1) ? gdp : 0.0f);
    __syncwarp(0xffffffffu);
    gvec4* g_red4 = reinterpret_cast<gvec4*>(g_red);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int k = lane + 32 * j;
        int a_idx = base + k / 12;
        if (k < 48 && a_idx < atom_end && a_idx < N)
            g_red4[int64_t(base) * 12 + k] = reinterpret_cast<fvec4*>(t[k / 12].g)[k % 12];
    }
}

template<int W> SQD int desc_x6(const void* p) {
    int d; __musa_make_sqmma_desc_half(&d, (const short*)p, 2 * W, 1, 3); return d;
}
template<int W> SQD X6Acc sq_x6(int x, int y, X6Acc c) {
    X6Acc d; __musa_sqmma_m32n32_mma((int*)&d, &x, &y, (const int*)&c, 0, 1, 0, 0, 1, 0, W, 2); return d;
}
template<int J, int W, int SM, int PLANE>
SQD void madd_x6(const I2* sa, const I4* sw, int team, int gq, X6Diag& d) {
    constexpr int stride = W * 4;
    const I2* xa = sa + (W == 64 ? 0 : SM * 2 * 16) + team * 8 * W;
    const I4* yb = sw + (W == 64 ? 0 : 768 * J) + gq * stride * 3;
    int a = desc_x6<W>(xa), b = a + PLANE * 8, c = a + PLANE * 16;
    int u = desc_x6<W>(yb), v = u + stride * 16, wt = u + stride * 32;
    d.mid = sq_x6<W>(b, u, d.mid);
    d.lo  = sq_x6<W>(c, u, d.lo);
    d.hi  = sq_x6<W>(a, u, d.hi);
    d.lo  = sq_x6<W>(b, v, d.lo);
    d.mid = sq_x6<W>(a, v, d.mid);
    d.lo  = sq_x6<W>(a, wt, d.lo);
}
template<int WordOff, int Words>
SQD void fetch_words(I4* dst, const GI4* weight, __musa::async_barrier& bar) {
    if (threadIdx.x < 32) {
        __musa::memcpy_async(bar, dst, (const void*)weight, Words, WordOff, 4 * Words);
    }
}

DEVICE void s1_48w_2b_rt_core(
    const GI* __restrict__ types, const GF* __restrict__ b0, const GF* __restrict__ bias,
    const GI4* __restrict__ weight, const GF* __restrict__ scales,
    const GD* __restrict__ out_bias, GD* __restrict__ atom_e,
    const gfloat* __restrict__ a1, const gfloat* __restrict__ a2, const gfloat* __restrict__ wp2,
    const gfloat* __restrict__ red, gfloat* __restrict__ g_red,
    float fb3, float mean0, float meanp, int atom_off, int atom_end, int N, int T, int eflag
) {
    constexpr int SM = 32, BATCH = 64, PLANE = 24 * BATCH;
    constexpr int WARPS = 24, RWARPS = 16, AW = 3584;
    struct alignas(4096) Layout {
        union {
            struct {
                I4 reserved[2 * AW];
                AzFront fw[RWARPS][4];
            } front;
            struct { I4 w[2][AW]; I2 a[3 * PLANE]; } fit;
            OverlayBack bw[RWARPS][4];
        } u;
        SharedROWeights ro_w;
        double e[6][SM];
    };
    static_assert(__builtin_offsetof(Layout, u.fit.a) == 2 * AW * 16);
    static_assert(__builtin_offsetof(Layout, u.front.fw) == 2 * AW * 16);
    static_assert(sizeof(AzFront) * RWARPS * 4 <= sizeof(I2) * 3 * PLANE);
    static_assert(sizeof(Layout) <= 155648);
    __shared__ __align__(4096) Layout s;

    const int tid = int(threadIdx.x), lane = tid & 31;
    const int team = (tid >> 7) & 1;
    const int gq = tid / 256;
    const int gr = (tid % 128) / 8, q = gq * 8 + (tid & 7);
    const int w = ((tid / 128) & 1) * 8 + (tid / 256) * 4 + ((tid / 32) & 3);
    const int first = int(blockIdx.x) * BATCH, base = first + team * SM;

    __musa::async_barrier bar0(1), bar1(2);
    if (tid < 32) {
        bar0.init_arrival(WARPS);
        bar1.init_arrival(WARPS);
    }
    fetch_words<L_OFF[0], L_WORDS[0]>(s.u.fit.w[0], weight, bar0);
    fetch_words<L_OFF[1], L_WORDS[1]>(s.u.fit.w[1], weight, bar1);
    stage_ro_weights(s.ro_w, a1, a2, wp2, tid);
    __syncthreads_lm();

    const bool reader = gq < 2;
    const int ro_base = atom_off + first + 4 * w;
    fvec4 features[2] = {}, saved[2] = {};
    float saved_f0 = 0.0f;
    if (reader) {
        int atom_i = ro_base + (lane >> 3);
        const gfloat* row = red + 48 * int64_t((atom_i < atom_end && atom_i < N) ? atom_i : 0);
        ro_forward_ldsro(s.u.front.fw[w], features, saved, saved_f0, s.ro_w, row, mean0, meanp, ro_base, atom_end);
    }
    __syncthreads_lm();

    auto slot_a = [](int i) { return i ^ (((i >> 5) & 15) * 2); };
    auto stash_a = [&](int row, int pair, F4 a) {
        HalfPair u = split2(a.x, a.y), v = split2(a.z, a.w);
        row += team * SM;
        int pos = pair < 16 ? row * 16 + pair : BATCH * 16 + row * 8 + pair - 16;
        I2* dst = s.u.fit.a + slot_a(pos);
        dst[0] = I2{u.hi, v.hi}; dst[PLANE] = I2{u.mid, v.mid}; dst[2 * PLANE] = I2{u.lo, v.lo};
    };

    if (reader) {
        bool odd = lane & 1;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            fvec4 fx = features[j];
            stash_a(2 * (w & 7) + j + (odd ? 16 : 0), lane >> 1, F4{fx.x, fx.y, fx.z, fx.w});
            if (!j) __syncwarp(0xffffffffu);
        }
    }
    V seed = {}, prev = {}, d0 = {}, d1 = {};
    {
        int i0 = atom_off + base + 2 * gr;
        seed[0] = bias4(b0 + clamp_ty(types, i0, atom_end, T) * 96, q * 4);
        seed[1] = bias4(b0 + clamp_ty(types, i0 + 1, atom_end, T) * 96, q * 4);
    }
    __syncthreads_lm();

    auto run_layer = [&](auto L_tag) {
        constexpr int l = decltype(L_tag)::value;
        X6Diag d = {};
        if constexpr ((l & 1) == 0) {
            unsigned ph = bar0.arrive(); bar0.wait(ph);
            madd_x6<3, 64, SM, PLANE>(s.u.fit.a, s.u.fit.w[0], team, gq, d);
            if constexpr (l > 0) madd_x6<3, 32, SM, PLANE>(s.u.fit.a, s.u.fit.w[0], team, gq, d);
        } else {
            unsigned ph = bar1.arrive(); bar1.wait(ph);
            madd_x6<3, 64, SM, PLANE>(s.u.fit.a, s.u.fit.w[1], team, gq, d);
            madd_x6<3, 32, SM, PLANE>(s.u.fit.a, s.u.fit.w[1], team, gq, d);
        }
        __musa_sqmma_wait();
        X6Acc v = x6finish(d);
        V output = {*(F4*)v.f, *(F4*)(v.f + 4)};
        if constexpr (l == 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) output[1][k] = __shfl_sync(0xffffffffu, output[1][k], lane);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            F4 z = add4(output[j], seed[j]), next;
            if constexpr (l < 3) {
                F4 h, df, b = bias4(bias + 96 * l, 4 * q);
                silu_crosstanh(z, h, df);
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
            stash_a(gr + 16 * j, q, next);
            if (!j) __syncwarp(0xffffffffu);
        }
        asm volatile("" ::: "memory");
        __syncthreads_lm();
        if constexpr (l + 2 <= 5) {
            if constexpr ((l & 1) == 0) {
                fetch_words<L_OFF[l + 2], L_WORDS[l + 2]>(s.u.fit.w[0], weight, bar0);
            } else {
                fetch_words<L_OFF[l + 2], L_WORDS[l + 2]>(s.u.fit.w[1], weight, bar1);
            }
        }
    };

    run_layer(IntTag<0>{});
    run_layer(IntTag<1>{});
    run_layer(IntTag<2>{});
    run_layer(IntTag<3>{});
    run_layer(IntTag<4>{});

    if (eflag) {
        int local_a = (tid & 127) < SM ? (tid & 127) : -1;
        if (local_a >= 0 && (tid >> 8) == 0) {
            int a_idx = atom_off + base + local_a;
            if (a_idx < atom_end && a_idx < N) {
                #pragma clang fp contract(off)
                double tot = s.e[team * 3][local_a] + s.e[team * 3 + 1][local_a] + s.e[team * 3 + 2][local_a];
                atom_e[a_idx] = (tot + double(fb3)) + out_bias[clamp_ty(types, a_idx, atom_end, T)];
            }
        }
    }

    V out = {};
    {
        unsigned ph5 = bar1.arrive(); bar1.wait(ph5);
        if (gq < 2) {
            X6Diag d = {};
            madd_x6<2, 64, SM, PLANE>(s.u.fit.a, s.u.fit.w[1], team, gq, d);
            madd_x6<2, 32, SM, PLANE>(s.u.fit.a, s.u.fit.w[1], team, gq, d);
            __musa_sqmma_wait();
            X6Acc v = x6finish(d);
            out[0] = *(F4*)v.f; out[1] = *(F4*)(v.f + 4);
        }
        __syncthreads_lm();
    }
    if (q < 16) {
        F4 sc = bias4(scales, q * 4);
        F4 vx = mul4(out[0], sc), vy = mul4(out[1], sc);
        auto* dst = s.u.bw[8 * team + (gr >> 1)] + 2 * (gr & 1);
        reinterpret_cast<fvec4*>(dst[0].g)[q] = fvec4{vx.x, vx.y, vx.z, vx.w};
        reinterpret_cast<fvec4*>(dst[1].g)[q] = fvec4{vy.x, vy.y, vy.z, vy.w};
    }
    asm volatile("" ::: "memory");
    __syncthreads_lm();
    if (reader) {
        ro_backward_ldsro(s.u.bw[w], saved, saved_f0, s.ro_w, g_red, ro_base, atom_end, N);
    }
}

} // namespace v19lmsq

extern "C" __global__ __launch_bounds__(768) void v19_m_s1_48w_2b_rt(
    const v19lmsq::GI* __restrict__ types, const v19lmsq::GF* __restrict__ b0, const v19lmsq::GF* __restrict__ bias,
    const v19lmsq::GI4* __restrict__ weight, const v19lmsq::GF* __restrict__ scales,
    const v19lmsq::GD* __restrict__ out_bias, v19lmsq::GD* __restrict__ atom_e,
    const gfloat* __restrict__ a1, const gfloat* __restrict__ a2, const gfloat* __restrict__ wp2,
    const gfloat* __restrict__ red, gfloat* __restrict__ g_red,
    float fb3, float mean0, float meanp, int atom_off, int atom_end, int N, int T, int eflag
) {
    v19lmsq::s1_48w_2b_rt_core(types, b0, bias, weight, scales, out_bias, atom_e, a1, a2, wp2, red, g_red,
                               fb3, mean0, meanp, atom_off, atom_end, N, T, eflag);
}

// ============================================================================
// SECTION B: PURE-FP32 L-TIER (1..5) & M-TIER (6..9, 11..14) UNITS
// ============================================================================
#else

#define V7_GROUP 14
#define V7_NS12_STRIDED 1
#define V7_K3_FENCE_B256 1
#define V7_SYM_1TE_STRIDED 1
#define V7_E2C_STRIDED 1
#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")
#include "ltier_half.inc"

namespace v19lm {

constexpr int  MAIL_CAP = 160;
constexpr int  NO_SLOT  = 255;
constexpr Word Marker   = 0x3c000000u;
constexpr Word Payload  = 0x03ffffffu;
constexpr Word Empty    = 3u << 24;

DEVICE unsigned mail4v4_idx(int atom, int slot, int pitch) {
    return ((unsigned(slot) & ~3u) * unsigned(pitch))
         + ((unsigned(atom) & ~3u) * 4u)
         + ((unsigned(slot) & 3u) * 4u)
         + (unsigned(atom) & 3u);
}
DEVICE double shfl64_xor(double v, int delta) {
    unsigned lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), delta);
    unsigned hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), delta);
    return __hiloint2double(hi, lo);
}
DEVICE double shfl64_idx(double v, int src) {
    unsigned lo = __shfl_sync(0xffffffffu, __double2loint(v), src);
    unsigned hi = __shfl_sync(0xffffffffu, __double2hiint(v), src);
    return __hiloint2double(hi, lo);
}
template<int Lanes>
DEVICE double sum_lanes_f64(double x) {
    #pragma clang fp contract(off)
    if constexpr (Lanes >= 32) x += shfl64_xor(x, 16);
    if constexpr (Lanes >= 16) x += shfl64_xor(x, 8);
    if constexpr (Lanes >= 8)  x += shfl64_xor(x, 4);
    if constexpr (Lanes >= 4)  x += shfl64_xor(x, 2);
    if constexpr (Lanes >= 2)  x += shfl64_xor(x, 1);
    return x;
}

DEVICE float env_only(float r) {
    #pragma clang fp contract(fast)
    float u = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float t = 1.0f - u, u2 = u * u;
    return (u2 * u2) * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
}
DEVICE int ce42_bin(float r, float& s) {
    float z = fminf(6.0f, fmaxf(r, 0.0f));
    bool fine = z < 0.75f;
    int row = int(z * (fine ? 512.0f : 64.0f));
    if (!fine && row == 384) row = 383;
    s = fmaf(-float(row), fine ? 0x1p-9f : 0x1p-6f, z);
    return row + (fine ? 336 : -48);
}
DEVICE const gvec4* s16_base(const gvec4* tab, int bin) { return tab + (8 * (bin & -16) + (bin & 15)); }

extern "C" __device__ fvec2 v19lm_fma2(fvec2, fvec2, fvec2) asm("llvm.fma.v2f32");
DEVICE fvec2 cross_dot(fvec4 g, const float* x, const float* dx) {
    #pragma clang fp contract(fast)
    fvec2 z = fvec2{x[3], dx[3]} * fvec2{g.w, g.w};
    z = v19lm_fma2(fvec2{g.z, g.z}, fvec2{x[2], dx[2]}, z);
    z = v19lm_fma2(fvec2{g.y, g.y}, fvec2{x[1], dx[1]}, z);
    return v19lm_fma2(fvec2{g.x, g.x}, fvec2{x[0], dx[0]}, z);
}

// ============================================================================
// UNIT 1: L-TIER DIRECTED-ARC MAILBOX ASSIGN (128T)
// ============================================================================
#if V19_LM_UNIT == 1
DEVICE void assign160_all_core(
    const int* __restrict__ nbr, const int* __restrict__ cnt,
    int* __restrict__ nbr_slot, int* __restrict__ in_cnt,
    RebuildStatus* __restrict__ status, const int* __restrict__ type,
    int n, int cap, int ns, int ntypes
) {
    bool gated = ns < 0;
    if (gated && !status->gate) return;
    if (!cap) {
        int t = blockIdx.x * 128 + threadIdx.x;
        if (t < n) in_cnt[t] = 0;
        if (!t) status->slot_err = 0;
        return;
    }
    if (gated) ns = -ns;
    int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (i >= n) return;
    int count = cnt[i];
    if (Word(count) > Word(cap)) {
        if (!(threadIdx.x & 31)) slot_error(status, gated, 1);
        count = 0;
    }
    const int64_t row = int64_t(i) * cap;
    for (int k = threadIdx.x & 31; k < count; k += 32) {
        int slot = NO_SLOT;
        Word raw = Word(nbr[row + k]);
        int j = int(raw >> 10), sid = int(raw & 1023u);
        bool bad = j >= 16384 || j >= n || i == j || sid >= 32 || sid >= ns || Word(ntypes) > 4u;
        int tj = bad ? 0 : type[j];
        if (bad || Word(tj) >= Word(ntypes)) {
            slot_error(status, gated, 1);
            raw = 0; tj = 0;
        } else {
            slot = atomicAdd(in_cnt + j, 1);
            if (Word(slot) >= Word(MAIL_CAP)) {
                slot_error(status, gated, 2);
                slot = NO_SLOT;
            }
        }
        nbr_slot[row + k] = int((Word(slot) << 24) | (Word(tj) << 5) | raw);
    }
}
#endif

// ============================================================================
// UNITS 2, 3 (L-TIER K1) & UNITS 6..9 (M-TIER K1)
// ============================================================================
#if V19_LM_UNIT == 2 || V19_LM_UNIT == 3 || (V19_LM_UNIT >= 6 && V19_LM_UNIT <= 9)
DEVICE void add10_k1(lowreg::Angular& acc, float h, float a, float f, float cp, float gp) {
    float hp = __shfl_xor_sync(0xffffffffu, h, 1);
    acc.a = fmaf(h, a, fmaf(hp, cp, acc.a));
    acc.b = fmaf(h, f, fmaf(hp, gp, acc.b));
}
DEVICE fvec4 accum_s16_3f(const gvec4* tab, int bin, float s, float e,
                          const fvec4* sc_eo, const fvec4* sh_eo, int stride, fvec4& lo, fvec4& hi) {
    const gvec4* sp = s16_base(tab, bin);
    float b0, b1, b2, b3;
    {
        fvec4 sc = sc_eo[0], sh = sh_eo[0];
        fvec4 q0 = sp[0], q2 = sp[32 * stride];
        float a0 = fmaf(lowreg::cubic(q0, s), sc.x, e * sh.x);
        float a2 = fmaf(lowreg::cubic(q2, s), sc.y, e * sh.y);
        lo.x += a0; lo.z += a2; b0 = a0 * e; b2 = a2 * e;
        asm volatile("" ::: "memory");
        fvec4 q4 = sp[64 * stride], q6 = sp[96 * stride];
        float a4 = fmaf(lowreg::cubic(q4, s), sc.z, e * sh.z);
        float a6 = fmaf(lowreg::cubic(q6, s), sc.w, e * sh.w);
        hi.x += a4; hi.z += a6;
    }
    asm volatile("" ::: "memory");
    {
        fvec4 sc = sc_eo[stride], sh = sh_eo[stride];
        fvec4 q1 = sp[16 * stride], q3 = sp[48 * stride];
        float a1 = fmaf(lowreg::cubic(q1, s), sc.x, e * sh.x);
        float a3 = fmaf(lowreg::cubic(q3, s), sc.y, e * sh.y);
        lo.y += a1; lo.w += a3; b1 = a1 * e; b3 = a3 * e;
        asm volatile("" ::: "memory");
        fvec4 q5 = sp[80 * stride], q7 = sp[112 * stride];
        float a5 = fmaf(lowreg::cubic(q5, s), sc.z, e * sh.z);
        float a7 = fmaf(lowreg::cubic(q7, s), sc.w, e * sh.w);
        hi.y += a5; hi.w += a7;
    }
    return fvec4{b0, b1, b2, b3};
}
#endif

#if V19_LM_UNIT == 2
template<int MaxT, int C>
struct alignas(16) K1TileL {
    fvec4 edge[4][C];
    fvec4 sc4[4][MaxT][2];
    fvec4 sh4[4][MaxT][2];
    uint8_t tj_s[4][C];
};

template<int MaxT, int C>
DEVICE void k1_ltier_ce42_core(
    const double* __restrict__ x, const int* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ tab,
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err,
    gvec4* __restrict__ geom16, int n, int types, int cap, int ns
) {
    using namespace lowreg;
    constexpr Word full = 0xffffffffu;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, i = blockIdx.x * 4 + w;
    if (types < 1 || Word(types) > Word(MaxT) || n < 1 || n > 16384 || ns < 1 || ns > 32 || cap < 1 || Word(cap) > Word(C)) {
        if (!t) atomicOr(err, 1);
        return;
    }
    const int stride = 1 + (cap >> 16);
    __shared__ __align__(16) K1TileL<MaxT, C> tile;
    const int64_t row = int64_t(i) * cap, center = i < n ? 3 * int64_t(i) : 0;
    int ti = i < n ? type[i] : 0, count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) atomicOr(err, 1);
        ti = count = 0;
    }
    if (lane < 2 * types && lane < 2 * MaxT) {
        int tj0 = lane >> 1, eo = lane & 1;
        int off = 8 * (ti * types + tj0) + eo;
        tile.sc4[w][tj0][eo] = fvec4{sc[off], sc[off + 2], sc[off + 4], sc[off + 6]};
        tile.sh4[w][tj0][eo] = fvec4{sh[off], sh[off + 2], sh[off + 4], sh[off + 6]};
    }
    const double xi = x[center], yi = x[center + 1], zi = x[center + 2];
    const Word below = (1u << lane) - 1;
    int staged = 0;
    Word raw_cur = (lane < count) ? Word(nbr[row + lane]) : 0u;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        #pragma clang fp contract(off)
        const int p = base + lane;
        Word raw = raw_cur;
        int p_nxt = p + 32;
        raw_cur = (p_nxt < count) ? Word(nbr[row + p_nxt]) : 0u;
        int j = int((raw >> 10) & 16383u), sid = int(raw & 31u), tj = int((raw >> 5) & 3u), slot = int(raw >> 24);
        bool valid = p < count && j < n && sid < ns && tj < types && slot < MAIL_CAP;
        if (p < count && !valid) atomicOr(err, 1);
        D3 v{};
        if (valid) {
            const int64_t j64 = int64_t(j);
            v.x = (x[3 * j64]     - xi) + shifts[3 * sid];
            v.y = (x[3 * j64 + 1] - yi) + shifts[3 * sid + 1];
            v.z = (x[3 * j64 + 2] - zi) + shifts[3 * sid + 2];
        }
        float vx = float(v.x), vy = float(v.y), vz = float(v.z);
        float r2f = fmaf(vx, vx, fmaf(vy, vy, vz * vz));
        bool keep = valid && r2f > 0.0f && r2f <= 36.0f;
        const Word tag = keep ? Word((tj << 24) | (j << 10) | slot) : Empty;
        fvec4 g_rec{vx, vy, vz, __int_as_float(Marker | tag)};
        Word mask = __ballot_sync(full, keep);
        if (keep) {
            int pos = staged + __popc(mask & below);
            geom16[row + pos] = g_rec;
            float norm2 = fmaf(vx, vx, fmaf(vy, vy, fmaf(vz, vz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(norm2);
            tile.edge[w][pos] = fvec4{vx * inv, vy * inv, vz * inv, norm2 * inv};
            tile.tj_s[w][pos] = uint8_t(tj);
        }
        staged += __popc(mask);
    }
    if (!lane && i < n) act_cnt[i] = staged;
    __syncwarp(full);

    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0.0f, den2 = 0.0f;
    #pragma unroll 1
    for (int base = 0; base < staged; base += 32) {
        int p = base + lane;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        fvec4 b{};
        if (p < staged) {
            fvec4 rec = tile.edge[w][p];
            int tj = int(tile.tj_s[w][p]);
            ux = rec.x; uy = rec.y; uz = rec.z;
            float r = rec.w;
            float e = env_only(r), e2 = e * e;
            den += e2; den2 = fmaf(e2, e2, den2);
            float s;
            int bin = ce42_bin(r, s);
            b = accum_s16_3f(tab, bin, s, e, tile.sc4[w][tj], tile.sh4[w][tj], stride, lo, hi);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        float cp = __shfl_xor_sync(full, c, 1);
        float gp = __shfl_xor_sync(full, g, 1);
        add10_k1(h0, ux, a, f, cp, gp);
        add10_k1(h1, uy, a, f, cp, gp);
        add10_k1(h2, uz, a, f, cp, gp);
        add10_k1(h3, harmonic_lane(3, ux, uy, uz), a, f, cp, gp);
        add10_k1(h4, harmonic_lane(4, ux, uy, uz), a, f, cp, gp);
        add10_k1(h5, harmonic_lane(5, ux, uy, uz), a, f, cp, gp);
        add10_k1(h6, harmonic_lane(6, ux, uy, uz), a, f, cp, gp);
        add10_k1(h7, harmonic_lane(7, ux, uy, uz), a, f, cp, gp);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(full, density, 2);
    density += __shfl_xor_sync(full, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane), v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) out[48 * int64_t(i) + lane] = angular;
    sd += __shfl_xor_sync(full, sd, 16);
    if (i < n && lane < 16) out[48 * int64_t(i) + lane + 32] = lane < 10 ? sd : 0.0f;
}
#endif

#if V19_LM_UNIT == 3
template<int MaxT, int C>
struct alignas(16) K1TileShf {
    fvec4 edge[4][C];
    double s_shf[32][3];
    fvec4 sc4[MaxT][MaxT][2];
    fvec4 sh4[MaxT][MaxT][2];
    uint8_t tj_s[4][C];
};
static_assert(sizeof(K1TileShf<2, 128>) <= 12288);

template<int MaxT, int C>
DEVICE void k1_ltier_ce42_shf_core(
    const double* __restrict__ x, const int* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ tab,
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err,
    gvec4* __restrict__ geom16, int n, int types, int cap, int ns
) {
    using namespace lowreg;
    constexpr Word full = 0xffffffffu;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, i = blockIdx.x * 4 + w;
    if (types < 1 || Word(types) > Word(MaxT) || n < 1 || n > 16384 || ns < 1 || ns > 32 || cap < 1 || Word(cap) > Word(C)) {
        if (!t) atomicOr(err, 1);
        return;
    }
    const int stride = 1 + (cap >> 16);
    __shared__ __align__(16) K1TileShf<MaxT, C> tile;
    if (t < 3 * ns) tile.s_shf[t / 3][t % 3] = shifts[t];
    if (t < 2 * types * types) {
        int eo = t & 1, pair = t >> 1;
        int ti0 = pair / types, tj0 = pair % types;
        int off = 8 * pair + eo;
        tile.sc4[ti0][tj0][eo] = fvec4{sc[off], sc[off + 2], sc[off + 4], sc[off + 6]};
        tile.sh4[ti0][tj0][eo] = fvec4{sh[off], sh[off + 2], sh[off + 4], sh[off + 6]};
    }
    __syncthreads_lm();

    const int64_t row = int64_t(i) * cap, center = i < n ? 3 * int64_t(i) : 0;
    int ti = i < n ? type[i] : 0, count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) atomicOr(err, 1);
        ti = count = 0;
    }
    const double xi = x[center], yi = x[center + 1], zi = x[center + 2];
    const Word below = (1u << lane) - 1;
    int staged = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        #pragma clang fp contract(off)
        const int p = base + lane;
        Word raw = (p < count) ? Word(nbr[row + p]) : 0u;
        int j = int((raw >> 10) & 16383u), sid = int(raw & 31u), tj = int((raw >> 5) & 3u), slot = int(raw >> 24);
        bool valid = p < count && j < n && sid < ns && tj < types && slot < MAIL_CAP;
        if (p < count && !valid) atomicOr(err, 1);
        D3 v{};
        if (valid) {
            const int64_t j64 = int64_t(j);
            v.x = (x[3 * j64]     - xi) + tile.s_shf[sid][0];
            v.y = (x[3 * j64 + 1] - yi) + tile.s_shf[sid][1];
            v.z = (x[3 * j64 + 2] - zi) + tile.s_shf[sid][2];
        }
        float vx = float(v.x), vy = float(v.y), vz = float(v.z);
        float r2f = fmaf(vx, vx, fmaf(vy, vy, vz * vz));
        bool keep = valid && r2f > 0.0f && r2f <= 36.0f;
        const Word tag = keep ? Word((tj << 24) | (j << 10) | slot) : Empty;
        fvec4 g_rec{vx, vy, vz, __int_as_float(Marker | tag)};
        Word mask = __ballot_sync(full, keep);
        if (keep) {
            int pos = staged + __popc(mask & below);
            geom16[row + pos] = g_rec;
            float norm2 = fmaf(vx, vx, fmaf(vy, vy, fmaf(vz, vz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(norm2);
            tile.edge[w][pos] = fvec4{vx * inv, vy * inv, vz * inv, norm2 * inv};
            tile.tj_s[w][pos] = uint8_t(tj);
        }
        staged += __popc(mask);
    }
    if (!lane && i < n) act_cnt[i] = staged;
    __syncwarp(full);

    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0.0f, den2 = 0.0f;
    #pragma unroll 1
    for (int base = 0; base < staged; base += 32) {
        int p = base + lane;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        fvec4 b{};
        if (p < staged) {
            fvec4 rec = tile.edge[w][p];
            int tj = int(tile.tj_s[w][p]);
            ux = rec.x; uy = rec.y; uz = rec.z;
            float r = rec.w;
            float e = env_only(r), e2 = e * e;
            den += e2; den2 = fmaf(e2, e2, den2);
            float s;
            int bin = ce42_bin(r, s);
            b = accum_s16_3f(tab, bin, s, e, tile.sc4[ti][tj], tile.sh4[ti][tj], stride, lo, hi);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        float cp = __shfl_xor_sync(full, c, 1);
        float gp = __shfl_xor_sync(full, g, 1);
        add10_k1(h0, ux, a, f, cp, gp);
        add10_k1(h1, uy, a, f, cp, gp);
        add10_k1(h2, uz, a, f, cp, gp);
        add10_k1(h3, harmonic_lane(3, ux, uy, uz), a, f, cp, gp);
        add10_k1(h4, harmonic_lane(4, ux, uy, uz), a, f, cp, gp);
        add10_k1(h5, harmonic_lane(5, ux, uy, uz), a, f, cp, gp);
        add10_k1(h6, harmonic_lane(6, ux, uy, uz), a, f, cp, gp);
        add10_k1(h7, harmonic_lane(7, ux, uy, uz), a, f, cp, gp);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(full, density, 2);
    density += __shfl_xor_sync(full, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane), v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) out[48 * int64_t(i) + lane] = angular;
    sd += __shfl_xor_sync(full, sd, 16);
    if (i < n && lane < 16) out[48 * int64_t(i) + lane + 32] = lane < 10 ? sd : 0.0f;
}
#endif

// ============================================================================
// UNITS 4, 5: L-TIER K3 ARC8 CE42 (e0 force+mail, e1 + FP64 E/V)
// ============================================================================
#if V19_LM_UNIT == 4 || V19_LM_UNIT == 5
namespace ev_acc {
using Moments = double[9];
DEVICE void update(Moments& w, fvec4 v, Force<float> f) {
    #pragma clang fp contract(off)
    double a[3] = {v.x, v.y, v.z};
    double b[3] = {f.x, f.y, f.z};
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        #pragma unroll
        for (int k = 0; k < 3; ++k)
            w[j * 3 + k] += a[j] * b[k];
}
template<int M>
DEVICE double merge(double x, double y, int lane) {
    #pragma clang fp contract(off)
    bool high = (lane & M) != 0;
    double keep = high ? y : x, send = high ? x : y;
    int lo = __shfl_xor_sync(0xffffffffu, __double2loint(send), M);
    int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(send), M);
    return keep + __hiloint2double(hi, lo);
}
template<int M, int Live>
DEVICE void fold(Moments& v, int first, int lane) {
    #pragma unroll
    for (int c = 0; c < (M < Live ? M : Live); ++c)
        v[first + c] = merge<M>(v[first + c], c + M < Live ? v[first + c + M] : 0.0, lane);
    if constexpr (M > 1) fold<M / 2, (M < Live ? M : Live)>(v, first, lane);
}
DEVICE void emit_cta(Moments& v, const gdouble* atom_e, gdouble* out, int n, double* tree) {
    #pragma clang fp contract(off)
    constexpr int AtomsPerCTA = 8, APW = 2; // 8a/CTA (ALanes=16), 2 atoms/warp
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int group = blockIdx.x * 4 + warp;
    int i = group * APW + (lane & (APW - 1));
    double e = (lane >= 8 && lane < 8 + APW && i < n) ? atom_e[i] : 0.0;
    e = sum_lanes_f64<APW>(e);
    fold<16, 9>(v, 0, lane);
    double value = (lane == 9) ? e : (0.0 - v[0]);
    int idx = (lane == 9) ? 0 : (lane + 1);
    int slot = warp * (9 + warp);
    if (lane < 10) tree[slot + idx] = value;
    __syncthreads_lm();
    int t = threadIdx.x;
    if (t < 10) {
        double sum = (tree[t] + tree[22 + t]) + (tree[10 + t] + tree[36 + t]);
        out[t * ((n + AtomsPerCTA - 1) / AtomsPerCTA) + blockIdx.x] = sum;
    }
}
} // namespace ev_acc

DEVICE Force<float> eval_k3_arc8_ce42(
    const float (*s_scale)[8], const float (*s_shift)[8],
    const fvec4* s_gi_v4, const gvec4* TAB,
    float dx, float dy, float dz, int ij
) {
    #pragma clang fp contract(fast)
    float norm2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
    float inv = __musa_rsqrt_rn_f(norm2);
    float r = norm2 * inv;
    float x = dx * inv, y = dy * inv, z = dz * inv;

    float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float xx  = 1.0f - uc;
    float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
    float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
    float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

    float s = 0.0f;
    int bin = ce42_bin(r, s);
    const gvec4* sp = s16_base(TAB, bin);

    float ci = 0.0f;
    {
        fvec4 is1 = s_gi_v4[9];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[16 * (4 + k)];
            float dp = fmaf(fmaf(3.0f * qc.w, s, 2.0f * qc.z), s, qc.y);
            ci = fmaf(is1[k], fmaf(dp, s_scale[ij][4 + k], de * s_shift[ij][4 + k]), ci);
        }
    }
    float env2 = env * env;
    fvec2 id0 = s_gi_v4[10].xy;
    float density = fmaf(2.0f * env, id0.x, (4.0f * (env2 * env)) * id0.y);

    asm volatile("" ::: "memory");
    float Bi[4], dBi[4];
    {
        fvec4 is0 = s_gi_v4[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            fvec4 qc = sp[16 * c];
            float dp = fmaf(fmaf(3.0f * qc.w, s, 2.0f * qc.z), s, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = s_scale[ij][c], sh = s_shift[ij][c];
            float Ai  = fmaf(p,  si, env * sh);
            float dAi = fmaf(dp, si, de  * sh);
            ci = fmaf(is0[c], dAi, ci);
            Bi[c]  = env * Ai;
            dBi[c] = fmaf(de, Ai, env * dAi);
        }
    }
    float gc = fmaf(density, de, ci);
    asm volatile("" ::: "memory");
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    const float sq3 = 1.7320508075688772f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        if (l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l];
        fvec2 both = cross_dot(vi, Bi, dBi);
        float cb = both.x, dl = both.y;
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}

template<bool EfV>
DEVICE void k3_arc8_ce42_core(
    const gint32* ATYPE, const gvec4* TAB,
    const gint32* ACT_CNT, const gfloat* SCALE8, const gfloat* SHIFT8,
    const gfloat* G_RED, const gvec4* geom16,
    double* local_ptr, gvec4* mail_ptr, int* err, int* packet,
    const gdouble* atom_e, gdouble* ev, int n, int t_act, int cap
) {
    if constexpr (!EfV) { (void)atom_e; (void)ev; }
    constexpr int AtomsPerCTA = 8, ALanes = 16;
    const int tid = threadIdx.x, w = tid >> 4, e0 = tid & 15;
    const int i = blockIdx.x * AtomsPerCTA + w;
    if (t_act < 1 || Word(t_act) > 3u || cap < 1 || Word(cap) > 256u || n < 1 || n > 16384) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    union alignas(16) ArcTile {
        struct {
            fvec4 gi[AtomsPerCTA][11];
            float scale[9][8];
            float shift[9][8];
            uint32_t meta[AtomsPerCTA];
            int epoch;
        } arc;
        double tree[46];
    };
    __shared__ __align__(16) ArcTile tile;
    if (!tid) {
        int ep = packet[1] + 1;
        tile.arc.epoch = ep;
        if (!blockIdx.x) packet[0] = ep;
    }
    if (tid < 8 * t_act * t_act) {
        tile.arc.scale[tid >> 3][tid & 7] = SCALE8[tid];
        tile.arc.shift[tid >> 3][tid & 7] = SHIFT8[tid];
    }
    if (i < n) {
        const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
        #pragma unroll 1
        for (int k = e0; k < 11; k += ALanes) tile.arc.gi[w][k] = g_in[k];
    }
    if (!e0) {
        int cn = (i < n) ? ACT_CNT[i] : 0;
        int ty = (i < n) ? ATYPE[i] : 0;
        if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) { atomicOr(err, 1); cn = ty = 0; }
        tile.arc.meta[w] = (Word(ty) << 16) | Word(cn);
    }
    __syncthreads_lm();

    const int count = int(tile.arc.meta[w] & 0xffffu);
    double ax = 0.0, ay = 0.0, az = 0.0;
    ev_acc::Moments vir = {};
    #pragma unroll 1
    for (int e = e0; e < count; e += ALanes) {
        fvec4 pkt = geom16[int64_t(i) * cap + e];
        Word bits = Word(__float_as_int(pkt.w)), tag = bits & Payload;
        int tj = int(tag >> 24);
        if ((bits & ~Payload) != Marker || int((tag >> 10) & 16383u) >= n || tj >= t_act || int(tag & 1023u) >= MAIL_CAP) {
            atomicOr(err, 1);
            continue;
        }
        int ti = int(tile.arc.meta[w] >> 16);
        auto f = eval_k3_arc8_ce42(tile.arc.scale, tile.arc.shift, tile.arc.gi[w], TAB, pkt.x, pkt.y, pkt.z, ti * t_act + tj);
        {
            int j = int((tag >> 10) & 16383u), slot = int(tag & 1023u);
            int pitch = (n + 31) & ~31;
            mail_ptr[mail4v4_idx(j, slot, pitch)] = fvec4{-f.x, -f.y, -f.z, __int_as_float(tile.arc.epoch)};
        }
        {
            #pragma clang fp contract(off)
            ax += double(f.x); ay += double(f.y); az += double(f.z);
        }
        if constexpr (EfV) {
            ev_acc::update(vir, pkt, f);
        }
    }
    {
        #pragma clang fp contract(off)
        ax = sum_lanes_f64<ALanes>(ax);
        ay = sum_lanes_f64<ALanes>(ay);
        az = sum_lanes_f64<ALanes>(az);
        if (!e0 && i < n) {
            double* dst = local_ptr + 3 * int64_t(i);
            dst[0] = ax; dst[1] = ay; dst[2] = az;
        }
    }
    if constexpr (EfV) {
        __syncthreads_lm();
        ev_acc::emit_cta(vir, atom_e, ev, n, tile.tree);
    }
}
#endif

// ============================================================================
// UNITS 6..9: M-TIER K1 CE42 NO-SHF (Typed & Untyped, T=3 C=160 & T=2 C=128)
// ============================================================================
#if V19_LM_UNIT >= 6 && V19_LM_UNIT <= 9
template<int MaxT, int C>
struct alignas(16) K1TileM {
    fvec4 edge[4][C];
    fvec4 sc4[4][MaxT][2];
    fvec4 sh4[4][MaxT][2];
    uint8_t tj_s[4][C];
};

template<int MaxT, int C, bool Typed>
DEVICE void k1_mtier_ce42_core(
    const double* __restrict__ x, const int* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ tab,
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err,
    gvec4* __restrict__ geom16, int n, int types, int cap, int ns
) {
    using namespace lowreg;
    constexpr Word full = 0xffffffffu;
    const int t = int(threadIdx.x), w = t >> 5, lane = t & 31, i = int(blockIdx.x) * 4 + w;
    if (types < 1 || Word(types) > Word(MaxT) || n < 1 || n > 16384 || ns < 1 || ns > 1024 || cap < 1 || Word(cap) > Word(C)) {
        if (!t) atomicOr(err, 1);
        return;
    }
    const int stride = 1 + (cap >> 16);
    __shared__ __align__(16) K1TileM<MaxT, C> tile;
    const int64_t row = int64_t(i < n ? i : 0) * cap, center = i < n ? 3 * int64_t(i) : 0;
    int ti = i < n ? type[i] : 0, count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) atomicOr(err, 1);
        ti = count = 0;
    }
    if (lane < 2 * types && lane < 2 * MaxT) {
        int tj0 = lane >> 1, eo = lane & 1;
        int off = 8 * (ti * types + tj0) + eo;
        tile.sc4[w][tj0][eo] = fvec4{sc[off], sc[off + 2], sc[off + 4], sc[off + 6]};
        tile.sh4[w][tj0][eo] = fvec4{sh[off], sh[off + 2], sh[off + 4], sh[off + 6]};
    }
    const double xi = x[center], yi = x[center + 1], zi = x[center + 2];
    const Word below = (1u << lane) - 1;
    int staged = 0;
    Word raw_cur = (lane < count) ? Word(nbr[row + lane]) : 0u;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        #pragma clang fp contract(off)
        const int p = base + lane;
        Word raw = raw_cur;
        int p_nxt = p + 32;
        raw_cur = (p_nxt < count) ? Word(nbr[row + p_nxt]) : 0u;
        int j = Typed ? int((raw >> 10) & 16383u) : int(raw >> 10);
        int sid = int(raw & 1023u);
        bool ok_js = (p < count) && (Word(j) < Word(n)) && (sid < ns);
        int tj = Typed ? int(raw >> 24) : (ok_js ? type[j] : 0);
        bool valid = ok_js && (Word(tj) < Word(types));
        if (p < count && !valid) atomicOr(err, 1);
        D3 v{};
        if (valid) {
            const int64_t j64 = int64_t(j);
            v.x = (x[3 * j64]     - xi) + shifts[3 * sid];
            v.y = (x[3 * j64 + 1] - yi) + shifts[3 * sid + 1];
            v.z = (x[3 * j64 + 2] - zi) + shifts[3 * sid + 2];
        }
        float vx = float(v.x), vy = float(v.y), vz = float(v.z);
        float r2f = fmaf(vx, vx, fmaf(vy, vy, vz * vz));
        bool keep = valid && r2f > 0.0f && r2f <= 36.0f;
        const Word word = keep ? ((Word(tj) << 24) | ((Word(j) & 16383u) << 10) | Word(sid & 1023u)) : 0u;
        fvec4 g_rec{vx, vy, vz, __int_as_float(int(word))};
        Word mask = __ballot_sync(full, keep);
        if (keep) {
            int pos = staged + __popc(mask & below);
            geom16[row + pos] = g_rec;
            float norm2 = fmaf(vx, vx, fmaf(vy, vy, fmaf(vz, vz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(norm2);
            tile.edge[w][pos] = fvec4{vx * inv, vy * inv, vz * inv, norm2 * inv};
            tile.tj_s[w][pos] = uint8_t(tj);
        }
        staged += __popc(mask);
    }
    if (!lane && i < n) act_cnt[i] = staged;
    __syncwarp(full);

    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0.0f, den2 = 0.0f;
    #pragma unroll 1
    for (int base = 0; base < staged; base += 32) {
        int p = base + lane;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        fvec4 b{};
        if (p < staged) {
            fvec4 rec = tile.edge[w][p];
            int tj = int(tile.tj_s[w][p]);
            ux = rec.x; uy = rec.y; uz = rec.z;
            float r = rec.w;
            float e = env_only(r), e2 = e * e;
            den += e2; den2 = fmaf(e2, e2, den2);
            float s;
            int bin = ce42_bin(r, s);
            b = accum_s16_3f(tab, bin, s, e, tile.sc4[w][tj], tile.sh4[w][tj], stride, lo, hi);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        float cp = __shfl_xor_sync(full, c, 1);
        float gp = __shfl_xor_sync(full, g, 1);
        add10_k1(h0, ux, a, f, cp, gp);
        add10_k1(h1, uy, a, f, cp, gp);
        add10_k1(h2, uz, a, f, cp, gp);
        add10_k1(h3, harmonic_lane(3, ux, uy, uz), a, f, cp, gp);
        add10_k1(h4, harmonic_lane(4, ux, uy, uz), a, f, cp, gp);
        add10_k1(h5, harmonic_lane(5, ux, uy, uz), a, f, cp, gp);
        add10_k1(h6, harmonic_lane(6, ux, uy, uz), a, f, cp, gp);
        add10_k1(h7, harmonic_lane(7, ux, uy, uz), a, f, cp, gp);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(full, density, 2);
    density += __shfl_xor_sync(full, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane), v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) out[48 * int64_t(i) + lane] = angular;
    sd += __shfl_xor_sync(full, sd, 16);
    if (i < n && lane < 16) out[48 * int64_t(i) + lane + 32] = lane < 10 ? sd : 0.0f;
}
#endif

// ============================================================================
// UNITS 11..14: M-TIER K3 4a/32L CE42 (BAOAB f0/f1 & EFV v0/v1, dw_f == 0)
// ============================================================================
#if V19_LM_UNIT >= 11 && V19_LM_UNIT <= 14
DEVICE Force<float> eval_k3_ce42_1lane(
    const float (*s_scale)[8], const float (*s_shift)[8],
    const fvec4* s_gi_v4, const gvec4* gj, const gvec4* TAB,
    float dx, float dy, float dz, int ti, int tj, int T_ACT
) {
    #pragma clang fp contract(fast)
    float norm2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
    float inv = __musa_rsqrt_rn_f(norm2);
    float r = norm2 * inv;
    float x = dx * inv, y = dy * inv, z = dz * inv;

    float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float xx  = 1.0f - uc;
    float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
    float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
    float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

    float s = 0.0f;
    int bin = ce42_bin(r, s);
    const gvec4* sp = s16_base(TAB, bin);

    int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
    const int stride = 1 + (T_ACT >> 16);
    float ci = 0.0f, cj = 0.0f;
    {
        fvec4 is1 = s_gi_v4[9], js1 = gj[9];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[16 * stride * (4 + k)];
            float dp = fmaf(fmaf(3.0f * qc.w, s, 2.0f * qc.z), s, qc.y);
            ci = fmaf(is1[k], fmaf(dp, s_scale[ij][4 + k], de * s_shift[ij][4 + k]), ci);
            cj = fmaf(js1[k], fmaf(dp, s_scale[ji][4 + k], de * s_shift[ji][4 + k]), cj);
        }
    }
    float env2 = env * env;
    fvec2 id0 = s_gi_v4[10].xy, jd0 = gj[10].xy;
    float density = fmaf(2.0f * env, id0.x + jd0.x, (4.0f * (env2 * env)) * (id0.y + jd0.y));

    asm volatile("" ::: "memory");
    float Bi[4], dBi[4], Bj[4], dBj[4];
    {
        fvec4 is0 = s_gi_v4[8], js0 = gj[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            fvec4 qc = sp[16 * stride * c];
            float dp = fmaf(fmaf(3.0f * qc.w, s, 2.0f * qc.z), s, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = s_scale[ij][c], shi = s_shift[ij][c];
            float sj = s_scale[ji][c], shj = s_shift[ji][c];
            float Ai  = fmaf(p,  si, env * shi);
            float dAi = fmaf(dp, si, de  * shi);
            float Aj  = fmaf(p,  sj, env * shj);
            float dAj = fmaf(dp, sj, de  * shj);
            ci = fmaf(is0[c], dAi, ci);
            cj = fmaf(js0[c], dAj, cj);
            Bi[c]  = env * Ai;  dBi[c] = fmaf(de, Ai, env * dAi);
            Bj[c]  = env * Aj;  dBj[c] = fmaf(de, Aj, env * dAj);
        }
    }
    float gc = fmaf(density, de, ci + cj);
    asm volatile("" ::: "memory");
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    const float sq3 = 1.7320508075688772f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        if (l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l], vj = gj[l];
        fvec2 both_i = cross_dot(vi, Bi, dBi);
        fvec2 both_j = cross_dot(vj, Bj, dBj);
        float sgn = (l < 3) ? -1.0f : 1.0f;
        float cb = fmaf(sgn, both_j.x, both_i.x);
        float dl = fmaf(sgn, both_j.y, both_i.y);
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}

struct alignas(16) DirTile4 {
    fvec4 gi[4][11];
    float scale[9][8];
    float shift[9][8];
    uint32_t meta[4];
};
#endif

#if V19_LM_UNIT == 11 || V19_LM_UNIT == 12
template<bool Final>
DEVICE void baoab_3lane(
    int i, int lane, double f_axis,
    const double* __restrict__ x, double* __restrict__ force, double* __restrict__ x_out,
    const double* __restrict__ x_ref, double* __restrict__ vel, const double* __restrict__ mass,
    const double* __restrict__ inv_mass, const double* __restrict__ sqrt_invm,
    double* __restrict__ ke_accum, const double* __restrict__ params, const int64_t* __restrict__ tape,
    int32_t* __restrict__ rng_state, int32_t* __restrict__ status,
    int32_t sub_step, int32_t pitch, int32_t flags
) {
    #pragma clang fp contract(off)
    const int64_t i64 = static_cast<int64_t>(i);
    const int pstride = 1 + (flags >> 16);
    if constexpr (Final) {
        const double fx = shfl64_idx(f_axis, 0), fy = shfl64_idx(f_axis, 1), fz = shfl64_idx(f_axis, 2);
        if (lane == 0) {
            if (flags & 4) { force[3 * i64] = fx; force[3 * i64 + 1] = fy; force[3 * i64 + 2] = fz; }
            double k = params[2 * pstride] * inv_mass[i64];
            double vx = vel[3 * i64] + k * fx, vy = vel[3 * i64 + 1] + k * fy, vz = vel[3 * i64 + 2] + k * fz;
            if (flags & 1) ke_accum[i64] = ke_accum[i64] + 0.5 * mass[i64] * (vx * vx + vy * vy + vz * vz);
            vel[3 * i64] = vx; vel[3 * i64 + 1] = vy; vel[3 * i64 + 2] = vz;
            if (flags & 2) {
                double dx = x[3 * i64] - x_ref[3 * i64], dy = x[3 * i64 + 1] - x_ref[3 * i64 + 1], dz = x[3 * i64 + 2] - x_ref[3 * i64 + 2];
                double d2 = dx * dx + dy * dy + dz * dz;
                bool bad = ((d2 - d2) != 0.0) || ((vx - vx) != 0.0) || ((vy - vy) != 0.0) || ((vz - vz) != 0.0);
                int32_t fv = bad ? 3 : ((d2 >= params[6]) ? 2 : ((d2 >= params[5]) ? 1 : 0));
                if (fv > 0) atomicMax(status, fv);
            }
            if (i == 0) atomicAdd(rng_state, pitch);
        }
        return;
    }
    double end = 0.0, del = 0.0, v2 = 0.0;
    if (lane < 3) {
        const int64_t p = 3 * i64 + lane;
        if (flags & 4) force[p] = f_axis;
        const double xi = x[p], vi = vel[p], invm = inv_mass[i64];
        const double dv = (params[2 * pstride] * invm) * f_axis;
        end = vi + dv;
        const double v1 = end + dv;
        const double c1 = params[3 * pstride], c2 = params[4 * pstride] * sqrt_invm[i64];
        const int64_t pitch64 = static_cast<int64_t>(pitch);
        const auto* z_ptr = reinterpret_cast<const gfloat*>(reinterpret_cast<uintptr_t>(tape))
                          + 3 * static_cast<int64_t>(sub_step) * pitch64 + i64;
        v2 = c1 * v1 + c2 * double(z_ptr[lane * pitch64]);
        const double pos = xi + params[1 * pstride] * (v1 + v2);
        vel[p] = v2; x_out[p] = pos;
        if (flags & 2) del = pos - x_ref[p];
    }
    if (flags & 1) {
        double ke_s = end * end;
        ke_s += shfl64_xor(ke_s, 1); ke_s += shfl64_xor(ke_s, 2);
        if (lane == 0) ke_accum[i64] = ke_accum[i64] + 0.5 * mass[i64] * ke_s;
    }
    if (flags & 2) {
        double d2 = del * del;
        d2 += shfl64_xor(d2, 1); d2 += shfl64_xor(d2, 2);
        unsigned bad_m = __ballot_sync(0xffffffffu, (lane < 3) && ((v2 - v2) != 0.0));
        if (lane == 0) {
            bool bad = (bad_m != 0u) || ((d2 - d2) != 0.0);
            int32_t fv = bad ? 3 : ((d2 >= params[6]) ? 2 : 0);
            if (fv > 0) atomicMax(status, fv);
        }
    }
}

template<bool Final>
DEVICE void k3_mtier_baoab_core(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const gvec4* __restrict__ RAD_TAB, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ /*PERM*/,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    const int tid = int(threadIdx.x), aslot = tid >> 5, alane = tid & 31;
    const int i = int(blockIdx.x) * 4 + aslot;
    if (T_ACT < 1 || Word(T_ACT) > 3u || CAP < 1 || Word(CAP) > 256u || N < 1 || N > 16384 || NS < 1 || NS > 1024) {
        if (!tid && FLAG) atomicMax(FLAG, 3);
        return;
    }
    const auto geom16  = desc_ptr<const gvec4*>(DESC, DESC_EDGE_DR);
    const auto ACT_CNT = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const auto G_RED   = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const auto SCALE8  = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const auto SHIFT8  = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    __shared__ __align__(16) DirTile4 tile;
    if (tid < 8 * T_ACT * T_ACT) {
        tile.scale[tid >> 3][tid & 7] = SCALE8[tid];
        tile.shift[tid >> 3][tid & 7] = SHIFT8[tid];
    }
    if (i < N && alane < 11) {
        const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
        tile.gi[aslot][alane] = g_in[alane];
    }
    if (!alane) {
        int cn = (i < N) ? ACT_CNT[i] : 0;
        int ty = (i < N) ? ATYPE[i] : 0;
        if (Word(cn) > Word(CAP) || Word(ty) >= Word(T_ACT)) { if (FLAG) atomicMax(FLAG, 3); cn = ty = 0; }
        tile.meta[aslot] = (Word(ty) << 16) | Word(cn);
    }
    __syncthreads_lm();
    if (i >= N) return;

    const int count = int(tile.meta[aslot] & 0xffffu);
    const int ti = int(tile.meta[aslot] >> 16);
    const int64_t row = int64_t(i) * CAP;
    double ax = 0.0, ay = 0.0, az = 0.0;
    #pragma unroll 1
    for (int e = alane; e < count; e += 32) {
        fvec4 pkt = geom16[row + e];
        Word tag = Word(__float_as_int(pkt.w));
        int j = int((tag >> 10) & 16383u), sid = int(tag & 1023u), tj = int(tag >> 24);
        if (j >= N || sid >= NS || tj >= T_ACT) {
            if (FLAG) atomicMax(FLAG, 3);
            continue;
        }
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(j));
        auto f = eval_k3_ce42_1lane(tile.scale, tile.shift, tile.gi[aslot], gj, RAD_TAB, pkt.x, pkt.y, pkt.z, ti, tj, T_ACT);
        {
            #pragma clang fp contract(off)
            ax += double(f.x); ay += double(f.y); az += double(f.z);
        }
    }
    asm volatile("" ::: "memory");
    {
        #pragma clang fp contract(off)
        ax = sum_lanes_f64<32>(ax);
        ay = sum_lanes_f64<32>(ay);
        az = sum_lanes_f64<32>(az);
    }
    asm volatile("" ::: "memory");
    double f_axis = (alane == 0) ? ax : ((alane == 1) ? ay : az);
    baoab_3lane<Final>(
        i, alane, f_axis, X_IN, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM,
        KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS);
}
#endif

#if V19_LM_UNIT == 13 || V19_LM_UNIT == 14
template<bool DoVir>
DEVICE void k3_mtier_efv_core(
    const gint32* ATYPE, const gvec4* TAB,
    const gint32* ACT_CNT, const gfloat* SCALE8, const gfloat* SHIFT8,
    const gfloat* G_RED, const gvec4* geom16,
    double* force, gdouble* vir_soa, int* err, int n, int t_act, int cap
) {
    if constexpr (!DoVir) { (void)vir_soa; }
    const int tid = int(threadIdx.x), aslot = tid >> 5, alane = tid & 31;
    const int i = int(blockIdx.x) * 4 + aslot;
    if (t_act < 1 || Word(t_act) > 3u || cap < 1 || Word(cap) > 256u || n < 1 || n > 16384) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    __shared__ __align__(16) DirTile4 tile;
    if (tid < 8 * t_act * t_act) {
        tile.scale[tid >> 3][tid & 7] = SCALE8[tid];
        tile.shift[tid >> 3][tid & 7] = SHIFT8[tid];
    }
    if (i < n && alane < 11) {
        const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
        tile.gi[aslot][alane] = g_in[alane];
    }
    if (!alane) {
        int cn = (i < n) ? ACT_CNT[i] : 0;
        int ty = (i < n) ? ATYPE[i] : 0;
        if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) { atomicOr(err, 1); cn = ty = 0; }
        tile.meta[aslot] = (Word(ty) << 16) | Word(cn);
    }
    __syncthreads_lm();
    if (i >= n) return;

    const int count = int(tile.meta[aslot] & 0xffffu);
    const int ti = int(tile.meta[aslot] >> 16);
    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw[9] = {};
    #pragma unroll 1
    for (int e = alane; e < count; e += 32) {
        fvec4 pkt = geom16[int64_t(i) * cap + e];
        Word tag = Word(__float_as_int(pkt.w));
        int j = int((tag >> 10) & 16383u), tj = int(tag >> 24);
        if (j >= n || tj >= t_act) {
            atomicOr(err, 1);
            continue;
        }
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(j));
        auto f = eval_k3_ce42_1lane(tile.scale, tile.shift, tile.gi[aslot], gj, TAB, pkt.x, pkt.y, pkt.z, ti, tj, t_act);
        {
            #pragma clang fp contract(off)
            ax += double(f.x); ay += double(f.y); az += double(f.z);
        }
        if constexpr (DoVir) {
            #pragma clang fp contract(off)
            double dx = double(pkt.x), dy = double(pkt.y), dz = double(pkt.z);
            double fx = double(f.x), fy = double(f.y), fz = double(f.z);
            vw[0] += dx * fx; vw[1] += dx * fy; vw[2] += dx * fz;
            vw[3] += dy * fx; vw[4] += dy * fy; vw[5] += dy * fz;
            vw[6] += dz * fx; vw[7] += dz * fy; vw[8] += dz * fz;
        }
    }
    {
        #pragma clang fp contract(off)
        ax = sum_lanes_f64<32>(ax);
        ay = sum_lanes_f64<32>(ay);
        az = sum_lanes_f64<32>(az);
        if (!alane) {
            double* dst = force + 3 * int64_t(i);
            dst[0] = ax; dst[1] = ay; dst[2] = az;
        }
    }
    if constexpr (DoVir) {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            double vc = sum_lanes_f64<32>(vw[c]);
            if (!alane) vir_soa[int64_t(c) * n + i] = -0.5 * vc;
        }
    }
}
#endif

} // namespace v19lm

// ============================================================================
// EXTERN "C" __global__ ENTRY POINTS (Units 1..9, 11..14)
// ============================================================================
#define V19_LM_K1_ARGS \
    const double* __restrict__ x, const int* __restrict__ type, \
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts, \
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ tab, \
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err, \
    gvec4* __restrict__ geom16, int n, int types, int cap, int ns
#define V19_LM_K1_PASS x, type, nbr, cnt, shifts, sc, sh, tab, act_cnt, out, err, geom16, n, types, cap, ns

#define V19_LM_LK3_ARGS \
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ TAB, \
    const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8, \
    const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16, \
    double* __restrict__ local_ptr, gvec4* __restrict__ mail_ptr, int* __restrict__ err, int* __restrict__ packet, \
    const gdouble* __restrict__ atom_e, gdouble* __restrict__ ev, int n, int t_act, int cap
#define V19_LM_LK3_PASS ATYPE, TAB, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16, local_ptr, mail_ptr, err, packet, atom_e, ev, n, t_act, cap

#define V19_LM_MK3_BAOAB_ARGS \
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE, \
    const gvec4* __restrict__ RAD_TAB, const uint64_t* __restrict__ DESC, \
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT, \
    const double* __restrict__ X_REF, double* __restrict__ VEL, \
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS, \
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM, \
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS, \
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP, \
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS, \
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
#define V19_LM_MK3_BAOAB_PASS \
    X_IN, ATYPE, RAD_TAB, DESC, FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM, \
    KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS

#define V19_LM_MK3_EFV_ARGS \
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ TAB, \
    const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8, \
    const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16, \
    double* __restrict__ force, gdouble* __restrict__ vir_soa, int* __restrict__ err, int n, int t_act, int cap
#define V19_LM_MK3_EFV_PASS ATYPE, TAB, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16, force, vir_soa, err, n, t_act, cap

#if V19_LM_UNIT == 1
extern "C" __global__ __launch_bounds__(128) void v19_assign160_all(
    const int* __restrict__ nbr, const int* __restrict__ cnt,
    int* __restrict__ nbr_slot, int* __restrict__ in_cnt,
    RebuildStatus* __restrict__ status, const int* __restrict__ type,
    int n, int cap, int ns, int ntypes
) {
    v19lm::assign160_all_core(nbr, cnt, nbr_slot, in_cnt, status, type, n, cap, ns, ntypes);
}
#elif V19_LM_UNIT == 2
extern "C" __global__ __launch_bounds__(128) void v19_k1_ce42_p1rsq_t3(V19_LM_K1_ARGS) {
    v19lm::k1_ltier_ce42_core<3, 160>(V19_LM_K1_PASS);
}
#elif V19_LM_UNIT == 3
extern "C" __global__ __launch_bounds__(128) void v19_k1_ce42_p1rsq_t2(V19_LM_K1_ARGS) {
    v19lm::k1_ltier_ce42_shf_core<2, 128>(V19_LM_K1_PASS);
}
#elif V19_LM_UNIT == 4
extern "C" __global__ __launch_bounds__(128) void v19_k3_arc8_ce42_r80_e0(V19_LM_LK3_ARGS) {
    v19lm::k3_arc8_ce42_core<false>(V19_LM_LK3_PASS);
}
#elif V19_LM_UNIT == 5
extern "C" __global__ __launch_bounds__(128) void v19_k3_arc8_ce42_r80_e1(V19_LM_LK3_ARGS) {
    v19lm::k3_arc8_ce42_core<true>(V19_LM_LK3_PASS);
}
#elif V19_LM_UNIT == 6
extern "C" __global__ __launch_bounds__(128) void v19_m_k1_ce42_typed_t3(V19_LM_K1_ARGS) {
    v19lm::k1_mtier_ce42_core<3, 160, true>(V19_LM_K1_PASS);
}
#elif V19_LM_UNIT == 7
extern "C" __global__ __launch_bounds__(128) void v19_m_k1_ce42_typed_t2(V19_LM_K1_ARGS) {
    v19lm::k1_mtier_ce42_core<2, 128, true>(V19_LM_K1_PASS);
}
#elif V19_LM_UNIT == 8
extern "C" __global__ __launch_bounds__(128) void v19_m_k1_ce42_untyped_t3(V19_LM_K1_ARGS) {
    v19lm::k1_mtier_ce42_core<3, 160, false>(V19_LM_K1_PASS);
}
#elif V19_LM_UNIT == 9
extern "C" __global__ __launch_bounds__(128) void v19_m_k1_ce42_untyped_t2(V19_LM_K1_ARGS) {
    v19lm::k1_mtier_ce42_core<2, 128, false>(V19_LM_K1_PASS);
}
#elif V19_LM_UNIT == 11
extern "C" __global__ __launch_bounds__(128) void v19_m_k3_4a32l_ce42_baoab_f0(V19_LM_MK3_BAOAB_ARGS) {
    v19lm::k3_mtier_baoab_core<false>(V19_LM_MK3_BAOAB_PASS);
}
#elif V19_LM_UNIT == 12
extern "C" __global__ __launch_bounds__(128) void v19_m_k3_4a32l_ce42_baoab_f1(V19_LM_MK3_BAOAB_ARGS) {
    v19lm::k3_mtier_baoab_core<true>(V19_LM_MK3_BAOAB_PASS);
}
#elif V19_LM_UNIT == 13
extern "C" __global__ __launch_bounds__(128) void v19_m_k3_4a32l_ce42_efv_v0(V19_LM_MK3_EFV_ARGS) {
    v19lm::k3_mtier_efv_core<false>(V19_LM_MK3_EFV_PASS);
}
#elif V19_LM_UNIT == 14
extern "C" __global__ __launch_bounds__(128) void v19_m_k3_4a32l_ce42_efv_v1(V19_LM_MK3_EFV_ARGS) {
    v19lm::k3_mtier_efv_core<true>(V19_LM_MK3_EFV_PASS);
}
#else
#error "Invalid V19_LM_UNIT (expected 1..14)"
#endif

#endif // V19_LM_UNIT
