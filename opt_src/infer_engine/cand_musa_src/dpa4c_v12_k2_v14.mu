// ABI 2707, Group 13: Certified Pure-FP32 K2 & M/G06-L/G06-M K12 Champions (9 kernels, v15 W13+W16).
//   1. L-tier S1 K2 64T with silu12_f3 + ordered4 virial-safe RO_bwd_v2 (W16 crown: 89r / 7952 B / 0 bar / 0 fen)
//   2. G06-L P2 1-pass ilp2u + hex_silu6 edge16 K12 + ordered4 RO_bwd_v2 (W16 crown: 120r / 9696 B / 13 bar / 3 fen)
//   3. A08-M untyped WSK4 C128 Pad96 + tri_silu3 + batched B2/B1/B0 + AN RO_bwd_v2 (W16 crown: 95r / 9696 B / 8 bar / 0 fen)
//   4. A08-M typed   WSK4 C128 Pad96 + tri_silu3 + batched B2/B1/B0 + AN RO_bwd_v2 (W16 crown: 95r / 9696 B / 8 bar / 0 fen)
//   5. A01-M untyped WSK4 C160 Pad96 + tri_silu3 + batched B2/B1/B0 + AN RO_bwd_v2 (W16 crown: 95r / 12000 B / 8 bar / 0 fen)
//   6. A01-M typed   WSK4 C160 Pad96 + tri_silu3 + batched B2/B1/B0 + AN RO_bwd_v2 (W16 crown: 95r / 12000 B / 8 bar / 0 fen)
//   7. A01-M untyped WSK4 C192 Pad96 + tri_silu3 + batched B2/B1/B0 + AN RO_bwd_v2 (W16 crown: 95r / 14048 B / 8 bar / 0 fen)
//   8. A01-M typed   WSK4 C192 Pad96 + tri_silu3 + batched B2/B1/B0 + AN RO_bwd_v2 (W16 crown: 95r / 14048 B / 8 bar / 0 fen)
//   9. G06-M owner_ns6_s32 4K LMS + ilp2u + 1-warp AN QStage/DirectPQ RO_bwd_v2 (W13 crown: 57r / 3632 B / 16 bar / 3 fen)
// Strict IEEE FP32 + FP64 reductions, ZERO explicit FMA_BST builtins, ZERO FMA_BST4, ZERO volatile mem ops, priv=0B.
static_assert(V7_GROUP == 13);
#define V7_NS12_STRIDED 1
#define V7_W19_READOUT 1
#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")
#include "w29_edge.inc"

#define K2_P1_ARGS \
    const gint32* __restrict__ types, const gfloat* __restrict__ a1, const gfloat* __restrict__ a2, \
    const gfloat* __restrict__ wp2, const gfloat* __restrict__ b0_type, const gfloat* __restrict__ fb1, \
    const gfloat* __restrict__ fb2, const gfloat* __restrict__ fw3, const gdouble* __restrict__ out_bias, \
    const gfloat* __restrict__ red, gfloat* __restrict__ g_red, gdouble* __restrict__ atom_e, \
    const gvec4* __restrict__ fw0_pk4, const gvec4* __restrict__ fw1_pk4, const gvec4* __restrict__ fw2_pk4, \
    const gvec4* __restrict__ fw2_t_pk4, const gvec4* __restrict__ fw1_t_pk4, const gvec4* __restrict__ fw0_t64_pk4, \
    float fb3, float mean0, float meanp, int N, int T
#define K2_P1_PASS types,a1,a2,wp2,b0_type,fb1,fb2,fw3,out_bias,red,g_red,atom_e, \
                   fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,fb3,mean0,meanp,N,T

#define S1_3K_ROFWD_ARGS \
    const gfloat* __restrict__ a1, const gfloat* __restrict__ a2, const gfloat* __restrict__ wp2, \
    const gfloat* __restrict__ red, gvec4* __restrict__ feat_pair, gvec4* __restrict__ ro_state, \
    float mean0, float meanp, int atom_off, int atom_end, int N
#define S1_3K_ROFWD_PASS a1,a2,wp2,red,feat_pair,ro_state,mean0,meanp,atom_off,atom_end,N

#define S1_3K_FIT_ARGS \
    const gint32* __restrict__ types, const gfloat* __restrict__ b0_type, const gfloat* __restrict__ fb1, \
    const gfloat* __restrict__ fb2, const gfloat* __restrict__ fw3, \
    const gvec4* __restrict__ feat_pair, gvec4* __restrict__ g_feat, gvec4* __restrict__ d_chunk, \
    const gvec4* __restrict__ fw0_pairk, const gvec4* __restrict__ fw1_pairk, const gvec4* __restrict__ fw2_pairk, \
    const gvec4* __restrict__ fw2_t_pairk, const gvec4* __restrict__ fw1_t_pairk, const gvec4* __restrict__ fw0_t64_pairk, \
    int atom_off, int atom_end, int N, int T
#define S1_3K_FIT_PASS types,b0_type,fb1,fb2,fw3,feat_pair,g_feat,d_chunk, \
                       fw0_pairk,fw1_pairk,fw2_pairk,fw2_t_pairk,fw1_t_pairk,fw0_t64_pairk,atom_off,atom_end,N,T

#define S1_3K_ROBWD_ARGS \
    const gfloat* __restrict__ a1, const gfloat* __restrict__ a2, const gfloat* __restrict__ wp2, \
    const gfloat* __restrict__ red, const gvec4* __restrict__ g_feat, const gvec4* __restrict__ ro_state, \
    gfloat* __restrict__ g_red, int atom_off, int atom_end, int N
#define S1_3K_ROBWD_PASS a1,a2,wp2,red,g_feat,ro_state,g_red,atom_off,atom_end,N

namespace k2ro {

struct DirectRO {
    const gfloat *a1, *a2, *wp2;
    int stride;
    DEVICE fvec4 matrix_row(int ch, int r) const {
        return reinterpret_cast<const gvec4*>(ch < 3 ? a1 : a2)[r * stride];
    }
    DEVICE fvec2 projection_row(int r) const {
        return reinterpret_cast<const gvec2*>(wp2)[r * stride];
    }
};

DEVICE float dot3_ex(XYZ a, XYZ b) {
    #pragma clang fp contract(off)
    return fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x));
}

DEVICE XYZ q_times_v_ex(const float* p, XYZ v) {
    #pragma clang fp contract(off)
    float xy = p[0] * inv_s2, yz = p[1] * inv_s2, xz = p[4] * inv_s2;
    float xx = -p[2] * inv_s6 + p[5] * inv_s2;
    float yy = -p[2] * inv_s6 - p[5] * inv_s2;
    float zz = 2.0f * p[2] * inv_s6;
    return {xx * v.x + xy * v.y + xz * v.z, xy * v.x + yy * v.y + yz * v.z,
            xz * v.x + yz * v.y + zz * v.z};
}

DEVICE float cubic_ex(const float* p, const float* q, bool mixed) {
    #pragma clang fp contract(off)
    float s = p[0] * p[0] + p[5] * p[5] - 0.5f * (p[1] * p[1] + p[4] * p[4]);
    float t = p[1] * p[1] - p[4] * p[4];
    if (!mixed)
        return c1 * (3.0f * s * p[2] - p[2] * p[2] * p[2]) + c2 * (3.0f * t * p[5] - 6.0f * p[0] * p[1] * p[4]);
    float u = p[0] * q[0] + p[5] * q[5] - 0.5f * (p[1] * q[1] + p[4] * q[4]);
    float v = p[1] * q[1] - p[4] * q[4];
    return rt3 * (c1 * (s * q[2] + 2.0f * u * p[2] - p[2] * p[2] * q[2])
                + c2 * (t * q[5] + 2.0f * v * p[5] - 2.0f * (p[0] * (p[1] * q[4] + p[4] * q[1]) + q[0] * p[1] * p[4])));
}

DEVICE void tri_silu3(float x0, float x1, float x2,
                      float& h0, float& d0, float& h1, float& d1, float& h2, float& d2) {
    #pragma clang fp contract(off)
    float s0 = fmaf(0.5f, __musa_tanh_f(0.5f * x0), 0.5f);
    float s1 = fmaf(0.5f, __musa_tanh_f(0.5f * x1), 0.5f);
    float s2 = fmaf(0.5f, __musa_tanh_f(0.5f * x2), 0.5f);
    h0 = x0 * s0; d0 = s0 * fmaf(x0, 1.0f - s0, 1.0f);
    h1 = x1 * s1; d1 = s1 * fmaf(x1, 1.0f - s1, 1.0f);
    h2 = x2 * s2; d2 = s2 * fmaf(x2, 1.0f - s2, 1.0f);
}

DEVICE void hex_silu6(const float x[6], float h[6], float d[6]) {
    #pragma clang fp contract(off)
    float s[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) s[i] = fmaf(0.5f, __musa_tanh_f(0.5f * x[i]), 0.5f);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        h[i] = x[i] * s[i];
        d[i] = s[i] * fmaf(x[i], 1.0f - s[i], 1.0f);
    }
}

DEVICE void quad_silu4(fvec4 x, fvec4& h, fvec4& d) {
    #pragma clang fp contract(off)
    float s0 = fmaf(0.5f, __musa_tanh_f(0.5f * x[0]), 0.5f);
    float s1 = fmaf(0.5f, __musa_tanh_f(0.5f * x[1]), 0.5f);
    float s2 = fmaf(0.5f, __musa_tanh_f(0.5f * x[2]), 0.5f);
    float s3 = fmaf(0.5f, __musa_tanh_f(0.5f * x[3]), 0.5f);
    h = fvec4{x[0] * s0, x[1] * s1, x[2] * s2, x[3] * s3};
    d = fvec4{
        s0 * fmaf(x[0], 1.0f - s0, 1.0f),
        s1 * fmaf(x[1], 1.0f - s1, 1.0f),
        s2 * fmaf(x[2], 1.0f - s2, 1.0f),
        s3 * fmaf(x[3], 1.0f - s3, 1.0f),
    };
}

DEVICE void silu12_f3(const fvec4 (&acc)[3], fvec4 (&h)[3], fvec4 (&d)[3]) {
    #pragma clang fp contract(off)
    fvec4 s[3];
    #pragma unroll
    for (int n = 0; n < 3; ++n)
        #pragma unroll
        for (int b = 0; b < 4; ++b) s[n][b] = fmaf(0.5f, __musa_tanh_f(0.5f * acc[n][b]), 0.5f);
    #pragma unroll
    for (int n = 0; n < 3; ++n)
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float x = acc[n][b], sv = s[n][b];
            h[n][b] = x * sv;
            d[n][b] = sv * fmaf(x, 1.0f - sv, 1.0f);
        }
}

DEVICE float feature_scale_b0(int col) {
    if (col >= 8 && col < 28) {
        int t = col - (col < 18 ? 8 : 18);
        return (t == 0 || t == 4 || t == 7 || t == 9) ? 2.0f : rt2;
    }
    if (col >= 28 && col < 48) {
        int t = (col - 28) >> 1;
        return (t == 0 || t == 4 || t == 7 || t == 9) ? c112 : c112_s2;
    }
    if (col >= 48 && col < 52) return (col == 48 || col == 51) ? 3.0f : rt3;
    if (col >= 52 && col < 60) return 2.0f;
    return 1.0f;
}

// SplineMode 2 = ilp4_nf (0 fences, A08-M/A01-M); SplineMode 5 = ilp2u (3 empty fences, G06-M);
// SplineMode 6 = ilp2u with interleaved scale/bias (3 empty fences, G06-L W32 AM2).
template<int SplineMode>
DEVICE fvec4 accum_sline_k2(const gvec4* __restrict__ spline_tab, int bin, float s, float e,
                            const float* sc, const float* sh, fvec4& lo, fvec4& hi, int step) {
    #pragma clang fp contract(off)
    const gvec4* sp = spline_tab + 8 * bin;
    if constexpr (SplineMode == 2) {
        const fvec4 sc0 = *reinterpret_cast<const fvec4*>(sc);
        const fvec4 sh0 = *reinterpret_cast<const fvec4*>(sh);
        const fvec4 sc1 = *reinterpret_cast<const fvec4*>(sc + 4);
        const fvec4 sh1 = *reinterpret_cast<const fvec4*>(sh + 4);
        fvec4 q0 = sp[0], q2 = sp[2], q4 = sp[4], q6 = sp[6];
        float a0 = e * fmaf(lowreg::cubic(q0, s), sc0.x, sh0.x);
        float a2 = e * fmaf(lowreg::cubic(q2, s), sc0.z, sh0.z);
        float a4 = e * fmaf(lowreg::cubic(q4, s), sc1.x, sh1.x);
        float a6 = e * fmaf(lowreg::cubic(q6, s), sc1.z, sh1.z);
        lo.x += a0; lo.z += a2; hi.x += a4; hi.z += a6;
        const gvec4* sp1 = sp + step;
        fvec4 q1 = sp1[0], q3 = sp1[2], q5 = sp1[4], q7 = sp1[6];
        float a1 = e * fmaf(lowreg::cubic(q1, s), sc0.y, sh0.y);
        float a3 = e * fmaf(lowreg::cubic(q3, s), sc0.w, sh0.w);
        float a5 = e * fmaf(lowreg::cubic(q5, s), sc1.y, sh1.y);
        float a7 = e * fmaf(lowreg::cubic(q7, s), sc1.w, sh1.w);
        lo.y += a1; lo.w += a3; hi.y += a5; hi.w += a7;
        return fvec4{a0 * e, a1 * e, a2 * e, a3 * e};
    } else if constexpr (SplineMode == 7) {
        const fvec4 sc0 = *reinterpret_cast<const fvec4*>(sc);
        const fvec4 sh0 = *reinterpret_cast<const fvec4*>(sh);
        const fvec4 sc1 = *reinterpret_cast<const fvec4*>(sc + 4);
        const fvec4 sh1 = *reinterpret_cast<const fvec4*>(sh + 4);
        fvec4 q0 = sp[0], q4 = sp[4];
        float a0 = e * fmaf(lowreg::cubic(q0, s), sc0.x, sh0.x);
        float a4 = e * fmaf(lowreg::cubic(q4, s), sc1.x, sh1.x);
        lo.x += a0; hi.x += a4; float b0 = a0 * e;
        fvec4 q1 = sp[step], q5 = sp[4 + step];
        float a1 = e * fmaf(lowreg::cubic(q1, s), sc0.y, sh0.y);
        float a5 = e * fmaf(lowreg::cubic(q5, s), sc1.y, sh1.y);
        lo.y += a1; hi.y += a5; float b1 = a1 * e;
        fvec4 q2 = sp[2], q6 = sp[6];
        float a2 = e * fmaf(lowreg::cubic(q2, s), sc0.z, sh0.z);
        float a6 = e * fmaf(lowreg::cubic(q6, s), sc1.z, sh1.z);
        lo.z += a2; hi.z += a6; float b2 = a2 * e;
        fvec4 q3 = sp[2 + step], q7 = sp[6 + step];
        float a3 = e * fmaf(lowreg::cubic(q3, s), sc0.w, sh0.w);
        float a7 = e * fmaf(lowreg::cubic(q7, s), sc1.w, sh1.w);
        lo.w += a3; hi.w += a7;
        return fvec4{b0, b1, b2, a3 * e};
    } else if constexpr (SplineMode == 6) {
        fvec4 q0 = sp[0], q4 = sp[4];
        float a0 = e * fmaf(lowreg::cubic(q0, s), sc[0], sh[0]);
        float a4 = e * fmaf(lowreg::cubic(q4, s), sc[8], sh[8]);
        lo.x += a0; hi.x += a4; float b0 = a0 * e;
        asm volatile("" ::: "memory");
        fvec4 q1 = sp[1], q5 = sp[5];
        float a1 = e * fmaf(lowreg::cubic(q1, s), sc[2], sh[2]);
        float a5 = e * fmaf(lowreg::cubic(q5, s), sc[10], sh[10]);
        lo.y += a1; hi.y += a5; float b1 = a1 * e;
        asm volatile("" ::: "memory");
        fvec4 q2 = sp[2], q6 = sp[6];
        float a2 = e * fmaf(lowreg::cubic(q2, s), sc[4], sh[4]);
        float a6 = e * fmaf(lowreg::cubic(q6, s), sc[12], sh[12]);
        lo.z += a2; hi.z += a6; float b2 = a2 * e;
        asm volatile("" ::: "memory");
        fvec4 q3 = sp[3], q7 = sp[7];
        float a3 = e * fmaf(lowreg::cubic(q3, s), sc[6], sh[6]);
        float a7 = e * fmaf(lowreg::cubic(q7, s), sc[14], sh[14]);
        lo.w += a3; hi.w += a7;
        return fvec4{b0, b1, b2, a3 * e};
    } else {
        fvec4 q0 = sp[0], q4 = sp[4];
        float a0 = e * fmaf(lowreg::cubic(q0, s), sc[0], sh[0]);
        float a4 = e * fmaf(lowreg::cubic(q4, s), sc[4], sh[4]);
        lo.x += a0; hi.x += a4; float b0 = a0 * e;
        asm volatile("" ::: "memory");
        fvec4 q1 = sp[1], q5 = sp[5];
        float a1 = e * fmaf(lowreg::cubic(q1, s), sc[1], sh[1]);
        float a5 = e * fmaf(lowreg::cubic(q5, s), sc[5], sh[5]);
        lo.y += a1; hi.y += a5; float b1 = a1 * e;
        asm volatile("" ::: "memory");
        fvec4 q2 = sp[2], q6 = sp[6];
        float a2 = e * fmaf(lowreg::cubic(q2, s), sc[2], sh[2]);
        float a6 = e * fmaf(lowreg::cubic(q6, s), sc[6], sh[6]);
        lo.z += a2; hi.z += a6; float b2 = a2 * e;
        asm volatile("" ::: "memory");
        fvec4 q3 = sp[3], q7 = sp[7];
        float a3 = e * fmaf(lowreg::cubic(q3, s), sc[3], sh[3]);
        float a7 = e * fmaf(lowreg::cubic(q7, s), sc[7], sh[7]);
        lo.w += a3; hi.w += a7;
        return fvec4{b0, b1, b2, a3 * e};
    }
}

// W32 AM2 branchless 1-Horner spline bin (0-ULP identical to spline_bin_and_s).
DEVICE int am2_bin(float r, float& s) {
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

struct CompactViewV2 {
    float (*u)[8], (*qdu)[8]; // Backing storage has >=11 rows when QStage==true (rows 6..10 = qdu+3)
    DEVICE void put(int ch, XYZ uv, XYZ qv) {
        u[0][ch] = uv.x; u[1][ch] = uv.y; u[2][ch] = uv.z;
        qdu[0][ch] = qv.x; qdu[1][ch] = qv.y; qdu[2][ch] = qv.z;
    }
};

template<int A, int Stride, typename Red, class Weights>
DEVICE void ro_fwd_orig(const Weights& row_w, Red red, ROStateCompact& state, Features<Stride> f,
                        float mean0, float meanp, int lane) {
    constexpr unsigned mask = 0xffffffffu >> (32 - 8 * A);
    const int ch = lane & 7, row = 4 * ch;
    float* v = state.transformed;
    float* pq = state.pq;
    {
        #pragma clang fp contract(off)
        float d0 = sqrtf(red[40] + 0.25f), dp = sqrtf(red[41] + 0.25f);
        float inv0 = 1.0f / d0, invp = 1.0f / dp;
        f[ch] = red[32 + ch] * inv0;
        if (ch == 0) {
            state.inv_div[0] = inv0; state.inv_div[1] = invp;
            f[60] = d0 - mean0; f[61] = dp - meanp; f[62] = f[63] = 0.0f;
        }
        float m[4], t[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) m[k] = red[row + k] * invp;
        const fvec4 a0 = row_w.matrix_row(ch, 0), a1 = row_w.matrix_row(ch, 1);
        const fvec4 a2 = row_w.matrix_row(ch, 2), a3 = row_w.matrix_row(ch, 3);
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            v[row + c] = t[c] = fmaf(m[3], a3[c], fmaf(m[2], a2[c], fmaf(m[1], a1[c], m[0] * a0[c])));
        if (ch >= 3) {
            const fvec2 w0 = row_w.projection_row(0), w1 = row_w.projection_row(1);
            const fvec2 w2 = row_w.projection_row(2), w3 = row_w.projection_row(3);
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                pq[pq_slot(r, ch - 3)] = fmaf(t[3], w3[r], fmaf(t[2], w2[r], fmaf(t[1], w1[r], t[0] * w0[r])));
        }
    }
    __syncwarp(mask);
    {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int idx = ch; idx < 10; idx += 8) {
            int a, b; tri4_unpack(idx, a, b);
            float scale = a == b ? 1.0f : rt2;
            f[8 + idx] = dot3_ex(column(v, a), column(v, b)) * scale;
            float gram = 0.0f;
            #pragma unroll
            for (int l = 3; l < 8; ++l) gram = fmaf(v[4 * l + a], v[4 * l + b], gram);
            f[18 + idx] = gram * scale;
        }
        int r = ch >> 2, b = ch & 3;
        XYZ u = q_times_v_ex(pq + PQ_STRIDE * r, column(v, b));
        f[52 + ch] = dot3_ex(u, u);
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            if (a <= b) f[28 + 2 * tri4_pack_ordered(a, b) + r] = dot3_ex(column(v, a), u) * (a == b ? c112 : c112_s2);
        if (ch < 4)
            f[48 + ch] = cubic_ex(pq + (ch >= 2 ? PQ_STRIDE : 0), pq + (ch >= 2 ? 0 : PQ_STRIDE), ch == 1 || ch == 2);
    }
    __syncwarp(mask);
}

// 16B-aligned bo=8/16 RO_bwd_v2 with optional Astra-N QStage + DirectPQ (0-ULP identical to ordered4, 0 fences).
template<int A, int Stride, bool GlobalRed, bool PreScale, bool VecTail, bool QStage, bool DirectPQ, typename Red, class Weights>
DEVICE void ro_bwd_v2_an(gfloat* g_red, const Weights& row_w, int i, int lane, int N,
                         const ROStateCompact& state, Features<Stride> g, CompactViewV2& tmp, Red red) {
    constexpr unsigned mask = 0xffffffffu >> (32 - 8 * A);
    const int ch = lane & 7, r = ch >> 2, c = ch & 3, b0 = lane & ~7;
    const float* v = state.transformed;
    const float* pq = state.pq;
    float gp = 0.0f, gq = 0.0f;
    {
        #pragma clang fp contract(off)
        XYZ vc = column(v, c);
        XYZ u = q_times_v_ex(pq + PQ_STRIDE * r, vc);
        float w = PreScale ? g[52 + ch] : (2.0f * g[52 + ch]);
        XYZ du{w * u.x, w * u.y, w * u.z};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a <= c) {
                float k = g[28 + 2 * tri4_pack_ordered(a, c) + r];
                if constexpr (!PreScale) k *= (a == c ? c112 : c112_s2);
                du.x = fmaf(k, v[a], du.x); du.y = fmaf(k, v[4 + a], du.y); du.z = fmaf(k, v[8 + a], du.z);
            }
        }
        tmp.put(ch, u, q_times_v_ex(pq + PQ_STRIDE * r, du));
        if constexpr (QStage) {
            auto q = tmp.qdu + 3;
            q[0][ch] = (du.x * vc.y + du.y * vc.x) * inv_s2;
            q[1][ch] = (du.y * vc.z + du.z * vc.y) * inv_s2;
            q[2][ch] = (-du.x * vc.x - du.y * vc.y + 2.0f * du.z * vc.z) * inv_s6;
            q[3][ch] = (du.x * vc.z + du.z * vc.x) * inv_s2;
            q[4][ch] = (du.x * vc.x - du.y * vc.y) * inv_s2;
        } else {
            const int b4 = lane & ~3;
            auto ordered4 = [&](float x) {
                #pragma clang fp contract(off)
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += __shfl_sync(mask, x, b4 + k);
                return s;
            };
            float qg0 = ordered4((du.x * vc.y + du.y * vc.x) * inv_s2);
            float qg1 = ordered4((du.y * vc.z + du.z * vc.y) * inv_s2);
            float qg2 = ordered4((-du.x * vc.x - du.y * vc.y + 2.0f * du.z * vc.z) * inv_s6);
            float qg3 = ordered4((du.x * vc.z + du.z * vc.x) * inv_s2);
            float qg4 = ordered4((du.x * vc.x - du.y * vc.y) * inv_s2);
            float send_p = (ch == 0) ? qg1 : ((ch == 1) ? qg2 : ((ch == 2) ? qg3 : qg4));
            float recv_p = __shfl_xor_sync(mask, send_p, 4);
            gp = (ch == 3) ? qg0 : recv_p;
            float gq_loc = (ch == 4) ? qg1 : ((ch == 5) ? qg2 : ((ch == 6) ? qg3 : qg4));
            float recv_q0 = __shfl_xor_sync(mask, qg0, 4);
            gq = (ch == 3) ? recv_q0 : gq_loc;
        }
    }
    __syncwarp(mask);
    if constexpr (QStage) {
        if (ch >= 3) {
            #pragma clang fp contract(off)
            const float* q = tmp.qdu[ch]; // qdu = buf+3 -> ch=3..7 reads rows 6..10
            const int step = 1 + (N >> 30);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                gp += q[k * step];
                gq += q[(4 + k) * step];
            }
        }
    }
    float vt_grad[4] = {};
    {
        #pragma clang fp contract(off)
        const int base3 = b0 + 3;
        const int comp = (ch >= 3) ? (ch - 3) : 0;
        const float p_own = DirectPQ ? 0.0f : pq[pq_slot(0, comp)];
        const float q_own = DirectPQ ? 0.0f : pq[pq_slot(1, comp)];
        auto sh_p = [&](int idx) {
            if constexpr (DirectPQ) return pq[pq_slot(0, idx)];
            else return __shfl_sync(mask, p_own, base3 + idx);
        };
        auto sh_q = [&](int idx) {
            if constexpr (DirectPQ) return pq[pq_slot(1, idx)];
            else return __shfl_sync(mask, q_own, base3 + idx);
        };
        float pp = 0.0f, mix = 0.0f, qq = 0.0f;
        auto add_term = [&](int ia, int ib, float w) {
            float pa = sh_p(ia), pb = sh_p(ib), qa = sh_q(ia), qb = sh_q(ib);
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
        float p1s = sh_p(1), q1s = sh_q(1), p3s = sh_p(3), q3s = sh_q(3);
        pp  = fmaf(w2_extra, fmaf(p1s, p1s, p3s * p3s), pp);
        mix = fmaf(w2_extra, fmaf(p1s, q1s, p3s * q3s), mix);
        qq  = fmaf(w2_extra, fmaf(q1s, q1s, q3s * q3s), qq);

        if (ch >= 3) {
            float g48 = g[48], g49 = g[49], g50 = g[50], g51 = g[51];
            if constexpr (PreScale) {
                gp += g48 * pp + (2.0f * g49) * mix + g50 * qq;
                gq += g49 * pp + (2.0f * g50) * mix + g51 * qq;
            } else {
                gp += 3.0f * g48 * pp + 2.0f * (g49 * rt3) * mix + (g50 * rt3) * qq;
                gq += (g49 * rt3) * pp + 2.0f * (g50 * rt3) * mix + 3.0f * g51 * qq;
            }
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const fvec2 wp = row_w.projection_row(a);
                vt_grad[a] = fmaf(gp, wp[0], gq * wp[1]);
            }
        }
        const fvec4 vc4 = *reinterpret_cast<const fvec4*>(v + 4 * ch);
        float g00, g01, g02, g03, g11, g12, g13, g22, g23, g33;
        if constexpr (Stride == 1) {
            const int bo = (ch < 3) ? 8 : 16; // 16B aligned (32B / 64B) -> ZERO misaligned LMA!
            const fvec4 p0 = *reinterpret_cast<const fvec4*>(g.data + bo);
            const fvec4 p1 = *reinterpret_cast<const fvec4*>(g.data + bo + 4);
            const fvec4 p2 = *reinterpret_cast<const fvec4*>(g.data + bo + 8);
            if (ch < 3) {
                g00 = p0[0]; g01 = p0[1]; g02 = p0[2]; g03 = p0[3];
                g11 = p1[0]; g12 = p1[1]; g13 = p1[2]; g22 = p1[3]; g23 = p2[0]; g33 = p2[1];
            } else {
                g00 = p0[2]; g01 = p0[3]; g02 = p1[0]; g03 = p1[1];
                g11 = p1[2]; g12 = p1[3]; g13 = p2[0]; g22 = p2[1]; g23 = p2[2]; g33 = p2[3];
            }
        } else {
            const int gb = (ch < 3) ? 8 : 18;
            g00 = g[gb + 0]; g01 = g[gb + 1]; g02 = g[gb + 2]; g03 = g[gb + 3];
            g11 = g[gb + 4]; g12 = g[gb + 5]; g13 = g[gb + 6];
            g22 = g[gb + 7]; g23 = g[gb + 8]; g33 = g[gb + 9];
        }
        if constexpr (!PreScale) {
            g00 *= 2.0f; g01 *= rt2; g02 *= rt2; g03 *= rt2;
            g11 *= 2.0f; g12 *= rt2; g13 *= rt2;
            g22 *= 2.0f; g23 *= rt2; g33 *= 2.0f;
        }
        vt_grad[0] = fmaf(g00, vc4.x, fmaf(g01, vc4.y, fmaf(g02, vc4.z, fmaf(g03, vc4.w, vt_grad[0]))));
        vt_grad[1] = fmaf(g01, vc4.x, fmaf(g11, vc4.y, fmaf(g12, vc4.z, fmaf(g13, vc4.w, vt_grad[1]))));
        vt_grad[2] = fmaf(g02, vc4.x, fmaf(g12, vc4.y, fmaf(g22, vc4.z, fmaf(g23, vc4.w, vt_grad[2]))));
        vt_grad[3] = fmaf(g03, vc4.x, fmaf(g13, vc4.y, fmaf(g23, vc4.z, fmaf(g33, vc4.w, vt_grad[3]))));

        if (ch < 3) {
            const float* x = tmp.u[ch];
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                #pragma unroll
                for (int b = a; b < 4; ++b) {
                    int k = 28 + 2 * tri4_pack_ordered(a, b);
                    float gk0 = g[k], gk1 = g[k + 1];
                    if constexpr (!PreScale) {
                        float sc = a == b ? c112 : c112_s2;
                        gk0 *= sc; gk1 *= sc;
                    }
                    vt_grad[a] = fmaf(gk0, x[b], vt_grad[a]);
                    vt_grad[a] = fmaf(gk1, x[b + 4], vt_grad[a]);
                }
                vt_grad[a] += tmp.qdu[ch][a] + tmp.qdu[ch][a + 4];
            }
        }
    }
    float inv0 = state.inv_div[0], invp = state.inv_div[1];
    fvec4 rm{};
    if constexpr (GlobalRed) rm = *reinterpret_cast<const gvec4*>(red + 4 * ch);
    float rs = red[32 + ch] * inv0;
    float gs = g[ch] * inv0, proj = 0.0f;
    fvec4 ga;
    {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const fvec4 w = row_w.matrix_row(ch, k);
            float dm = fmaf(vt_grad[3], w[3], fmaf(vt_grad[2], w[2], fmaf(vt_grad[1], w[1], vt_grad[0] * w[0])));
            float rk = GlobalRed ? rm[k] : red[4 * ch + k];
            proj = fmaf(dm, rk * invp, proj);
            ga[k] = dm * invp;
        }
    }
    float gd0, gdp;
    {
        #pragma clang fp contract(off)
        gd0 = fmaf(-sum_8(g[ch] * rs, mask), inv0, g[60]) * (0.5f * inv0);
        gdp = fmaf(-sum_8(proj, mask), invp, g[61]) * (0.5f * invp);
    }
    if constexpr (VecTail) {
        float t0 = __shfl_sync(mask, gs, b0 + (ch == 0 ? 0 : 4));
        float t1 = __shfl_sync(mask, gs, b0 + (ch == 0 ? 1 : 5));
        float t2 = __shfl_sync(mask, gs, b0 + (ch == 0 ? 2 : 6));
        float t3 = __shfl_sync(mask, gs, b0 + (ch == 0 ? 3 : 7));
        if (i < N) {
            gfloat* out = g_red + 48 * int64_t(i);
            *reinterpret_cast<gvec4*>(out + 4 * ch) = ga;
            if (ch < 4) {
                fvec4 tail = (ch < 2) ? fvec4{t0, t1, t2, t3}
                                      : ((ch == 2) ? fvec4{gd0, gdp, 0.0f, 0.0f} : fvec4{0.0f, 0.0f, 0.0f, 0.0f});
                *reinterpret_cast<gvec4*>(out + 32 + 4 * ch) = tail;
            }
        }
    } else {
        if (i < N) {
            gfloat* out = g_red + 48 * int64_t(i);
            *reinterpret_cast<gvec4*>(out + 4 * ch) = ga;
            out[32 + ch] = gs;
            out[40 + ch] = (ch == 0) ? gd0 : ((ch == 1) ? gdp : 0.0f);
        }
    }
}

// ----------------------------------------------------------------------------
// 1. L-TIER S1 K2 WITH ORDERED4 RO_bwd_v2 (89r / 7952 B / 0 bar / 0 fen)
// ----------------------------------------------------------------------------
struct alignas(16) TileS1 {
    ROStateCompact states[4];
    fvec4 s_act[96];
    union {
        fvec4 s_d0[96];
        float scratch[4][6][8];
    };
};
static_assert(4 * sizeof(TileS1) + 16 == 15888 && 2 * sizeof(TileS1) + 16 == 7952);

template<int NC>
DEVICE void acc_panel(const fvec4* act, int t, const fvec4 (&q)[NC], fvec4 (&acc)[3]) {
    #pragma clang fp contract(off)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        fvec4 x = act[4 * t + k];
        #pragma unroll
        for (int n = 0; n < NC; ++n)
            #pragma unroll
            for (int b = 0; b < 4; ++b) acc[n][b] = fmaf(x[b], q[n][k], acc[n][b]);
    }
}

template<int K, int NC, int Step>
DEVICE void wsoa_gemm_s1(const fvec4* __restrict__ act, const gvec4* __restrict__ weights, int lane, fvec4 (&acc)[3]) {
    constexpr int panels = K / 4, pitch = NC * 32;
    const gvec4* wp = weights + lane;
    if constexpr (Step == 1) {
        #pragma unroll 1
        for (int t = 0; t < panels; ++t) {
            fvec4 q[NC];
            fetch_panel(wp + t * pitch, q);
            acc_panel<NC>(act, t, q, acc);
        }
    } else {
        fvec4 q[NC], next[NC];
        fetch_panel(wp, q);
        #pragma unroll 1
        for (int t = 0; t < panels; t += 2) {
            fetch_panel(wp + (t + 1) * pitch, next);
            acc_panel<NC>(act, t, q, acc);
            fetch_panel(wp + (t + 2) * pitch, q);
            acc_panel<NC>(act, t + 1, next, acc);
        }
    }
}

DEVICE void fit_s1_e0(const gint32* types, const gfloat* bias, const gfloat* fb1, const gfloat* fb2,
                      const gfloat* fw3, const gvec4* fw0_pk4, const gvec4* fw1_pk4, const gvec4* fw2_pk4,
                      const gvec4* fw2_t_pk4, const gvec4* fw1_t_pk4, const gvec4* fw0_t64_pk4,
                      int base, int N, int T, int lane, fvec4 (&s_act)[96], fvec4 (&s_d0)[96]) {
    #pragma clang fp contract(off)
    fvec4 acc[3], d1[3];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int ti = clamp_type(base + b < N ? types[base + b] : 0, T);
        #pragma unroll
        for (int n = 0; n < 3; ++n) acc[n][b] = bias[96 * ti + 32 * n + lane];
    }
    wsoa_gemm_s1<64, 3, 2>(s_act, fw0_pk4, lane, acc); __syncwarp(0xffffffffu);
    {
        fvec4 h[3], ds[3];
        silu12_f3(acc, h, ds);
        #pragma unroll
        for (int n = 0; n < 3; ++n) {
            int j = lane + 32 * n;
            s_act[j] = h[n]; s_d0[j] = ds[n]; acc[n] = (fvec4)fb1[j];
        }
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm_s1<96, 3, 2>(s_act, fw1_pk4, lane, acc); __syncwarp(0xffffffffu);
    {
        fvec4 h[3];
        silu12_f3(acc, h, d1);
        #pragma unroll
        for (int n = 0; n < 3; ++n) {
            int j = lane + 32 * n;
            s_act[j] = s_act[j] + h[n]; acc[n] = (fvec4)fb2[j];
        }
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm_s1<96, 3, 1>(s_act, fw2_pk4, lane, acc); __syncwarp(0xffffffffu);
    {
        fvec4 h[3], d[3];
        silu12_f3(acc, h, d);
        #pragma unroll
        for (int n = 0; n < 3; ++n) {
            int j = lane + 32 * n;
            float w = fw3[j];
            s_act[j] = d[n] * w; acc[n] = (fvec4)w;
        }
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm_s1<96, 3, 1>(s_act, fw2_t_pk4, lane, acc); __syncwarp(0xffffffffu);
    #pragma unroll
    for (int n = 0; n < 3; ++n) s_act[lane + 32 * n] = acc[n] * d1[n];
    __syncwarp(0xffffffffu);
    wsoa_gemm_s1<96, 3, 2>(s_act, fw1_t_pk4, lane, acc); __syncwarp(0xffffffffu);
    #pragma unroll
    for (int n = 0; n < 3; ++n) { int j = lane + 32 * n; s_act[j] = acc[n] * s_d0[j]; acc[n] = fvec4{}; }
    __syncwarp(0xffffffffu);
    wsoa_gemm_s1<96, 2, 2>(s_act, fw0_t64_pk4, lane, acc); __syncwarp(0xffffffffu);
    s_act[lane] = acc[0]; s_act[lane + 32] = acc[1];
    __syncwarp(0xffffffffu);
}

template<int Warps>
DEVICE void s1_robwdv2(K2_P1_ARGS) {
    #pragma clang fp contract(off)
    (void)out_bias; (void)atom_e; (void)fb3;
    DirectRO row_w{a1, a2, wp2, 1 + (N >> 20)};
    __shared__ __align__(16) TileS1 tiles[Warps];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = 4 * (Warps * blockIdx.x + wid);
    if (base >= N) return;
    const int group = lane >> 3, i = base + group;
    const gfloat* row = red + 48 * int64_t(i < N ? i : base);
    TileS1& tile = tiles[wid];
    Features<4> f{reinterpret_cast<float*>(tile.s_act) + group};
    ro_fwd_orig<4, 4>(row_w, row, tile.states[group], f, mean0, meanp, lane);
    fit_s1_e0(types, b0_type, fb1, fb2, fw3, fw0_pk4, fw1_pk4, fw2_pk4, fw2_t_pk4, fw1_t_pk4, fw0_t64_pk4,
              base, N, T, lane, tile.s_act, tile.s_d0);
    CompactViewV2 tmp{tile.scratch[group], tile.scratch[group] + 3};
    ro_bwd_v2_an<4, 4, true, false, true, false, false>(g_red, row_w, i, lane, N, tile.states[group], f, tmp, row);
}

// ----------------------------------------------------------------------------
// 2. G06-L P2 1-PASS ILP2U EDGE16 K12 + ORDERED4 RO_bwd_v2 (W12 Crown: 120r / 9696 B / 13 bar / 3 fen)
// ----------------------------------------------------------------------------
struct alignas(16) PairTileP2 {
    ROStateCompact states[4];
    float act[2][4][96];
};
struct alignas(16) EdgeSB4 { float sb[4][32]; };
struct alignas(16) FusedP2OnePass {
    union {
        EdgeSB4 edge;
        PairTileP2 tiles[2];
    };
    float red[8][48];
    ROWeights rw;
};
static_assert(sizeof(FusedP2OnePass) + 16 == 9696);

struct Deriv2 { float d0[2][3], d1[2][3]; };

template<int SplineMode>
DEVICE void compact16_1p_k2(EdgeSB4& edge, float* red, int i,
                            const double* x, const gint32* type, const int* nbr, const int* cnt,
                            const double* shifts, const gfloat* sc, const gfloat* sh,
                            const gvec4* spline, gvec4* geom16, gint32* act_cnt,
                            int* err, int n, int types, int cap, int ns) {
    #pragma clang fp contract(off)
    using namespace lowreg;
    int t = threadIdx.x, w = t >> 5, lane = t & 31;
    int ti = i < n ? type[i] : 0, count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap) || Word(cap) > 64u || Word(types) > 2u) {
        if (!lane && err) atomicMax(err, 1);
        ti = count = 0;
    }
    if (lane < 8 * types) {
        *reinterpret_cast<fvec2*>(edge.sb[w] + 2 * lane) = fvec2{sc[ti * types * 8 + lane], sh[ti * types * 8 + lane]};
    }
    __syncwarp(0xffffffffu);
    const int64_t row = int64_t(i < n ? i : 0) * cap;
    int active = 0;
    const Word below = (1u << lane) - 1;
    const int stride = 1 + (ns >> 16);
    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{}; float den = 0.0f, den2 = 0.0f;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        Word raw = p < count ? Word(nbr[row + p]) : 0;
        int j = int(raw >> 10), sid = int(raw & 1023u);
        bool valid = p < count && j < n && sid < ns;
        if (p < count && !valid && err) atomicMax(err, 1);
        D3 v{}; if (valid) v = delta(x, shifts, i, j, sid);
        double r2 = v.x * v.x + v.y * v.y + v.z * v.z;
        bool keep = r2 > 0.0 && r2 <= 36.0;
        Word mask = __ballot_sync(0xffffffffu, keep);
        float ux = 0.0f, uy = 0.0f, uz = 0.0f; fvec4 b{};
        if (keep) {
            int tj = type[j];
            if (Word(tj) >= Word(types)) { if (err) atomicMax(err, 1); tj = 0; }
            int dst = active + __popc(mask & below);
            float dx = float(v.x), dy = float(v.y), dz = float(v.z);
            geom16[row + dst] = fvec4{dx, dy, dz, __int_as_float(int(raw & 0xffffffu) | (tj << 24))};
            float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)))), inv = __musa_rcp_rn_f(r);
            ux = dx * inv; uy = dy * inv; uz = dz * inv;
            float unused, e = radial(r, unused), e2 = e * e;
            den += e2; den2 += e2 * e2;
            float s; int bin = spline_bin_and_s(r, s);
            b = accum_sline_k2<SplineMode>(spline, bin, s, e, (edge.sb[w] + 16 * tj), (edge.sb[w] + 16 * tj) + 1, lo, hi, stride);
        }
        active += __popc(mask);
        if (mask) {
            const bool odd = lane & 1;
            const float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
            const float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
            const float cp = __shfl_xor_sync(0xffffffffu, c, 1);
            const float gp = __shfl_xor_sync(0xffffffffu, g, 1);
            auto add10 = [&](Angular& dst, float h) {
                #pragma clang fp contract(off)
                float hp = __shfl_xor_sync(0xffffffffu, h, 1);
                float p0 = hp * cp, p1 = hp * gp;
                dst.a += h * a + p0;
                dst.b += h * f + p1;
            };
            add10(h0, ux); add10(h1, uy); add10(h2, uz);
            add10(h3, harmonic_lane(3, ux, uy, uz));
            add10(h4, harmonic_lane(4, ux, uy, uz));
            add10(h5, harmonic_lane(5, ux, uy, uz));
            add10(h6, harmonic_lane(6, ux, uy, uz));
            add10(h7, harmonic_lane(7, ux, uy, uz));
        }
    }
    if (!lane && i < n) act_cnt[i] = active;
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(0xffffffffu, density, 2);
    density += __shfl_xor_sync(0xffffffffu, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane), v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    red[lane] = fold_pair_xor<16>(u, v, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 10) red[lane + 32] = sd;
}

template<Layer L>
DEVICE void kpart2_layer_1p(PairTileP2& s, Deriv2& reg, const gvec4* weights,
                            const gfloat* bias, const gfloat* fw3, const gint32* types,
                            int base, int N, int T, int p, int lane) {
    #pragma clang fp contract(off)
    constexpr int K = L == F0 ? 64 : 96, C = L == B0 ? 2 : 3;
    constexpr int panels = K / 8, pitch = 32 * C, src = int(L) & 1, dst = 1 - src;
    const int first = panels * p, owner = 2 * p;
    const gvec4* wp = weights + first * pitch + lane;
    float acc[4][C] = {};
    fvec4 q[C], next[C];
    fetch_panel(wp, q);
    #pragma unroll 1
    for (int t = 0; t < panels - 2; t += 2) {
        fetch_panel(wp + (t + 1) * pitch, next);
        split_panel(s.act[src], owner, 4 * (first + t), q, acc);
        fetch_panel(wp + (t + 2) * pitch, q);
        split_panel(s.act[src], owner, 4 * (first + t + 1), next, acc);
    }
    fetch_panel(wp + (panels - 1) * pitch, next);
    split_panel(s.act[src], owner, 4 * (first + panels - 2), q, acc);
    split_panel(s.act[src], owner, 4 * (first + panels - 1), next, acc);
    #pragma unroll
    for (int b = 2; b < 4; ++b)
        #pragma unroll
        for (int n = 0; n < C; ++n) s.act[dst][owner ^ b][lane + 32 * n] = acc[b][n];
    __syncthreads_lm();
    if constexpr (L == F0 || L == F1 || L == F2) {
        const int j0 = lane, j1 = lane + 32, j2 = lane + 64;
        float x6[6], h6[6], d6[6];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int a = owner + h, i = base + a;
            int ti = (L == F0 && i < N) ? clamp_type(types[i], T) : 0;
            const gfloat* bp = (L == F0) ? (bias + 96 * ti) : bias;
            x6[3 * h + 0] = (acc[h][0] + s.act[dst][a][j0]) + bp[j0];
            x6[3 * h + 1] = (acc[h][1] + s.act[dst][a][j1]) + bp[j1];
            x6[3 * h + 2] = (acc[h][2] + s.act[dst][a][j2]) + bp[j2];
        }
        hex_silu6(x6, h6, d6);
        float w0 = (L == F2) ? fw3[j0] : 0.0f;
        float w1 = (L == F2) ? fw3[j1] : 0.0f;
        float w2 = (L == F2) ? fw3[j2] : 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int a = owner + h;
            if constexpr (L == F0) {
                reg.d0[h][0] = d6[3 * h + 0]; reg.d0[h][1] = d6[3 * h + 1]; reg.d0[h][2] = d6[3 * h + 2];
                s.act[dst][a][j0] = h6[3 * h + 0]; s.act[dst][a][j1] = h6[3 * h + 1]; s.act[dst][a][j2] = h6[3 * h + 2];
            } else if constexpr (L == F1) {
                reg.d1[h][0] = d6[3 * h + 0]; reg.d1[h][1] = d6[3 * h + 1]; reg.d1[h][2] = d6[3 * h + 2];
                s.act[dst][a][j0] = s.act[src][a][j0] + h6[3 * h + 0];
                s.act[dst][a][j1] = s.act[src][a][j1] + h6[3 * h + 1];
                s.act[dst][a][j2] = s.act[src][a][j2] + h6[3 * h + 2];
            } else {
                s.act[dst][a][j0] = w0 * d6[3 * h + 0];
                s.act[dst][a][j1] = w1 * d6[3 * h + 1];
                s.act[dst][a][j2] = w2 * d6[3 * h + 2];
            }
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int a = owner + h;
            #pragma unroll
            for (int n = 0; n < C; ++n) {
                int j = lane + 32 * n;
                float z = acc[h][n] + s.act[dst][a][j];
                float y;
                if constexpr (L == B2) {
                    float sd = fw3[j] + z; y = sd * reg.d1[h][n]; reg.d1[h][n] = sd;
                } else if constexpr (L == B1) {
                    y = (reg.d1[h][n] + z) * reg.d0[h][n];
                } else {
                    y = z;
                }
                s.act[dst][a][j] = y;
            }
        }
    }
    if constexpr (L == B0) __syncwarp(0xffffffffu);
    else __syncthreads_lm();
}

DEVICE void g06l_p2_1p_ilp2u(FUSED_ARGS) {
    #pragma clang fp contract(off)
    (void)pairs; (void)fb3;
    __shared__ __align__(16) FusedP2OnePass tile;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, p = warp & 1;
    auto& rw = tile.rw;
    rw.load(desc_ptr<const gfloat*>(D, DESC_A1), desc_ptr<const gfloat*>(D, DESC_A2),
            desc_ptr<const gfloat*>(D, DESC_WP2), threadIdx.x);
    const gvec4* sp_ptr = desc_ptr<const gvec4*>(D, DESC_SPLINE_TAB);
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        int r = 2 * warp + h;
        if (h) __syncwarp(0xffffffffu);
        compact16_1p_k2<6>(tile.edge, tile.red[r], 8 * blockIdx.x + r, x, types, nbr, cnt, shifts,
                           scale, shift, sp_ptr, desc_ptr<gvec4*>(D, DESC_EDGE_DR),
                           desc_ptr<gint32*>(D, DESC_ACT_CNT), err, N, T, cap, ns);
    }
    __syncthreads_lm();
    int pair_id = warp >> 1;
    int base = 8 * blockIdx.x + 4 * pair_id;
    int group = lane >> 3;
    auto& s = tile.tiles[pair_id];
    int a = 2 * p + group;
    const float* row = tile.red[2 * warp + (group & 1)];
    if (group < 2) ro_fwd<2>(rw, row, s.states[a], Features<1>{s.act[0][a]}, mean0, meanp, lane);
    __syncthreads_lm();
    auto b0 = desc_ptr<const gfloat*>(D, DESC_B0_TYPE);
    auto b1 = desc_ptr<const gfloat*>(D, DESC_FB1);
    auto b2 = desc_ptr<const gfloat*>(D, DESC_FB2);
    auto w3 = desc_ptr<const gfloat*>(D, DESC_FW3);
    Deriv2 reg;
    kpart2_layer_1p<F0>(s, reg, fw0_pk4,     b0,      w3, types, base, N, T, p, lane);
    kpart2_layer_1p<F1>(s, reg, fw1_pk4,     b1,      w3, types, base, N, T, p, lane);
    kpart2_layer_1p<F2>(s, reg, fw2_pk4,     b2,      w3, types, base, N, T, p, lane);
    kpart2_layer_1p<B2>(s, reg, fw2_t_pk4,   nullptr, w3, types, base, N, T, p, lane);
    kpart2_layer_1p<B1>(s, reg, fw1_t_pk4,   nullptr, w3, types, base, N, T, p, lane);
    kpart2_layer_1p<B0>(s, reg, fw0_t64_pk4, nullptr, w3, types, base, N, T, p, lane);
    if (group < 2) {
        int i = base + a;
        auto buf = reinterpret_cast<float (*)[8]>(s.act[1][a]);
        CompactViewV2 tmp{buf, buf + 3};
        ro_bwd_v2_an<2, 1, false, false, true, false, false>(
            desc_ptr<gfloat*>(D, DESC_G_RED), rw, i, lane, N, s.states[a], Features<1>{s.act[0][a]}, tmp, row);
    }
}

// ----------------------------------------------------------------------------
// 3. A08-M & A01-M WSK4 PAD96 + ILP4_NF + 1-WARP AN QSTAGE/DIRECT_PQ (W13 Crowns: 95r / 8 bar / 0 fen)
// ----------------------------------------------------------------------------
template<int Delta>
DEVICE float scatter(float a, float b, bool high) {
    float peer = __shfl_xor_sync(0xffffffffu, high ? a : b, Delta);
    return high ? peer + b : a + peer;
}
DEVICE float reduce4(fvec4 acc, int part) {
    float a = scatter<8>(acc.x, acc.y, (part & 1) != 0);
    float b = scatter<8>(acc.z, acc.w, (part & 1) != 0);
    return scatter<16>(a, b, part >= 2);
}
DEVICE float reduce4_b2(fvec2 acc, int part) {
    float s = scatter<8>(acc.x, acc.y, (part & 1) != 0);
    return s + __shfl_xor_sync(0xffffffffu, s, 16);
}

template<int MaxT, int C> struct alignas(16) Edge2PWsk {
    fvec4 packed[4][C];
    float scale[4][8 * MaxT], bias[4][8 * MaxT];
};
struct alignas(16) PlaneO4Pad96 { float x[99][4]; };
struct alignas(16) O4FitWsk {
    ROStateCompact states[4];
    union { PlaneO4Pad96 act; float grad[4][72]; };
    union { PlaneO4Pad96 next; float v2_buf[4][11][8]; };
    float d0[384], d1[384];
};
template<int MaxT, int C>
struct alignas(16) O4TileWsk {
    ROWeights rw;
    union {
        Edge2PWsk<MaxT, C> edge;
        O4FitWsk fit;
    };
    float red[4][48];
};
static_assert(sizeof(O4TileWsk<2, 128>) + 16 == 9696);
static_assert(sizeof(O4TileWsk<3, 160>) + 16 <= 12288);
static_assert(sizeof(O4TileWsk<3, 192>) + 16 <= 14336);

template<bool Typed, int MaxT, int C, int SplineMode, bool UseAm2 = false>
DEVICE void produce16_2p_k2(const double* x, const gint32* type, const int* nbr, const int* cnt,
                            const double* shifts, const gfloat* sc, const gfloat* sh, const gvec4* spline,
                            gvec4* geom16, gint32* act_cnt, int* err,
                            int n, int types, int cap, int ns, Edge2PWsk<MaxT, C>& edge, float* red,
                            int i_override = -1) {
    #pragma clang fp contract(off)
    using namespace lowreg;
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, i = (i_override >= 0) ? i_override : (blockIdx.x * 4 + w);
    int safe = i < n ? i : 0;
    int ti = type[safe], count = i < n ? cnt[safe] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap) || Word(cap) > Word(C) || Word(types) > Word(MaxT)) {
        if (!lane && err) atomicMax(err, 1);
        ti = count = 0;
    }
    const int64_t row = int64_t(safe) * cap;
    const Word below = (1u << lane) - 1;
    int active = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        Word tag = p < count ? Word(nbr[row + p]) : 0;
        int j = Typed ? ((tag >> 10) & 16383u) : (tag >> 10);
        int sid = tag & 1023;
        bool valid = p < count && j < n && sid < ns;
        if (p < count && !valid && err) atomicMax(err, 1);
        D3 v{}; if (valid) v = delta(x, shifts, i, j, sid);
        double r2 = valid ? (v.x * v.x + v.y * v.y + v.z * v.z) : 0.0;
        bool keep = r2 > 0.0 && r2 <= 36.0;
        Word mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            int tj = Typed ? int(tag >> 24) : type[j];
            if (Word(tj) >= Word(types)) { if (err) atomicMax(err, 1); tj = 0; }
            int dst = active + __popc(mask & below);
            int word = int(tag & 0xffffffu) | (tj << 24);
            float vx = float(v.x), vy = float(v.y), vz = float(v.z);
            geom16[row + dst] = fvec4{vx, vy, vz, __int_as_float(word)};
            edge.packed[w][dst] = fvec4{vx, vy, vz, __int_as_float(tj)};
        }
        active += __popc(mask);
    }
    if (!lane && i < n) act_cnt[i] = active;
    if (lane < 8 * types) {
        edge.scale[w][lane] = sc[ti * types * 8 + lane];
        edge.bias[w][lane]  = sh[ti * types * 8 + lane];
    }
    __syncwarp(0xffffffffu);
    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{}; float den = 0.0f, den2 = 0.0f;
    const int stride = 1 + (ns >> 16);
    #pragma unroll 1
    for (int base = 0; base < active; base += 32) {
        int p = base + lane; bool keep = p < active;
        float ux = 0, uy = 0, uz = 0; fvec4 b{};
        if (keep) {
            fvec4 rec = edge.packed[w][p];
            float dx = rec.x, dy = rec.y, dz = rec.z;
            int tj = __float_as_int(rec.w);
            float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)))), inv = __musa_rcp_rn_f(r);
            ux = dx * inv; uy = dy * inv; uz = dz * inv;
            float unused, e = radial(r, unused), e2 = e * e;
            den += e2; den2 += e2 * e2;
            float s; int bin = UseAm2 ? am2_bin(r, s) : spline_bin_and_s(r, s);
            b = accum_sline_k2<SplineMode>(spline, bin, s, e, edge.scale[w] + 8 * tj, edge.bias[w] + 8 * tj, lo, hi, stride);
        }
        const bool odd = lane & 1;
        const float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        const float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        const float cp = __shfl_xor_sync(0xffffffffu, c, 1);
        const float gp = __shfl_xor_sync(0xffffffffu, g, 1);
        auto add10 = [&](Angular& dst, float h) {
            #pragma clang fp contract(off)
            float hp = __shfl_xor_sync(0xffffffffu, h, 1);
            float p0 = hp * cp, p1 = hp * gp;
            dst.a += h * a + p0;
            dst.b += h * f + p1;
        };
        add10(h0, ux); add10(h1, uy); add10(h2, uz);
        add10(h3, harmonic_lane(3, ux, uy, uz));
        add10(h4, harmonic_lane(4, ux, uy, uz));
        add10(h5, harmonic_lane(5, ux, uy, uz));
        add10(h6, harmonic_lane(6, ux, uy, uz));
        add10(h7, harmonic_lane(7, ux, uy, uz));
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(0xffffffffu, density, 2);
    density += __shfl_xor_sync(0xffffffffu, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane), v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    red[lane] = fold_pair_xor<16>(u, v, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 10) red[lane + 32] = sd;
}

// W47-04 G06-L O8-WSK4 2-Pass Crown (128T / B=8 / 8 bar / 0 fen / 9760 B / 120r, +1.146 us 5/5)
struct alignas(16) PlaneO8Pad96 { float x[2][99][4]; };
struct alignas(16) O8FitWskReg {
    ROStateCompact states[8];
    union { PlaneO8Pad96 act; float grad[8][72]; };
    union { PlaneO8Pad96 next; float v2_buf[8][11][8]; };
};
template<int MaxT, int C>
struct alignas(16) O8TileWsk2P {
    ROWeights rw;
    union {
        Edge2PWsk<MaxT, C> edge;
        O8FitWskReg fit;
    };
    float red[8][44];
};
static_assert(sizeof(O8TileWsk2P<2, 64>) + 16 <= 9984);

struct DerivO8 { float d0[2][3], d1[2][3]; };

template<Layer L>
DEVICE void o8_layer_wsk_pad96_reg(O8FitWskReg& s, DerivO8& reg, const gvec4* __restrict__ weights,
                                   const gfloat* bias, const gfloat* w3, const gint32* types,
                                   int base, int N, int T, int w, int lane) {
    #pragma clang fp contract(off)
    constexpr int span = L == F0 ? 16 : 24, groups = L == B0 ? 2 : 3;
    constexpr int k_stride = span + (L == F0 ? 0 : 1);
    constexpr int panels = span / 4;
    const int kp = lane >> 3, oc = lane & 7;
    const PlaneO8Pad96& src = (int(L) & 1) ? s.next : s.act;
    PlaneO8Pad96& dst = (int(L) & 1) ? s.act : s.next;
    fvec4 acc0[groups]{}, acc1[groups]{};
    #pragma unroll 1
    for (int t = 0; t < panels; ++t) {
        fvec4 q[groups];
        fetch_panel(weights + ((t * 4 + w) * groups) * 32 + lane, q);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = kp * k_stride + 4 * t + k;
            fvec4 x0 = *reinterpret_cast<const fvec4*>(src.x[0][idx]);
            fvec4 x1 = *reinterpret_cast<const fvec4*>(src.x[1][idx]);
            #pragma unroll
            for (int g = 0; g < groups; ++g) {
                float wv = q[g][k];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    acc0[g][b] = fmaf(x0[b], wv, acc0[g][b]);
                    acc1[g][b] = fmaf(x1[b], wv, acc1[g][b]);
                }
            }
        }
    }
    if constexpr (L == F0 || L == F1 || L == F2) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
        const float w3_0 = (L == F2) ? w3[j0] : 0.0f;
        const float w3_1 = (L == F2) ? w3[j1] : 0.0f;
        const float w3_2 = (L == F2) ? w3[j2] : 0.0f;
        auto emit_fwd = [&](int h, const fvec4 (&ac)[groups]) {
            int ti = 0;
            if constexpr (L == F0) { int i = base + 4 * h + kp; ti = i < N ? clamp_type(types[i], T) : 0; }
            float z0 = reduce4(ac[0], kp) + bias[96 * ti + j0];
            float z1 = reduce4(ac[1], kp) + bias[96 * ti + j1];
            float z2 = reduce4(ac[2], kp) + bias[96 * ti + j2];
            float h0, d0v, h1, d1v, h2, d2v;
            tri_silu3(z0, z1, z2, h0, d0v, h1, d1v, h2, d2v);
            if constexpr (L == F0) {
                reg.d0[h][0] = d0v; reg.d0[h][1] = d1v; reg.d0[h][2] = d2v;
                dst.x[h][p0][kp] = h0; dst.x[h][p1][kp] = h1; dst.x[h][p2][kp] = h2;
            } else if constexpr (L == F1) {
                reg.d1[h][0] = d0v; reg.d1[h][1] = d1v; reg.d1[h][2] = d2v;
                dst.x[h][p0][kp] = src.x[h][p0][kp] + h0;
                dst.x[h][p1][kp] = src.x[h][p1][kp] + h1;
                dst.x[h][p2][kp] = src.x[h][p2][kp] + h2;
            } else {
                dst.x[h][p0][kp] = d0v * w3_0;
                dst.x[h][p1][kp] = d1v * w3_1;
                dst.x[h][p2][kp] = d2v * w3_2;
            }
        };
        emit_fwd(0, acc0);
        emit_fwd(1, acc1);
    } else if constexpr (L == B2) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
        const float w3_0 = w3[j0], w3_1 = w3[j1], w3_2 = w3[j2];
        auto emit_b2 = [&](int h, const fvec4 (&ac)[groups]) {
            float sd0 = w3_0 + reduce4(ac[0], kp);
            float sd1 = w3_1 + reduce4(ac[1], kp);
            float sd2 = w3_2 + reduce4(ac[2], kp);
            dst.x[h][p0][kp] = sd0 * reg.d1[h][0]; reg.d1[h][0] = sd0;
            dst.x[h][p1][kp] = sd1 * reg.d1[h][1]; reg.d1[h][1] = sd1;
            dst.x[h][p2][kp] = sd2 * reg.d1[h][2]; reg.d1[h][2] = sd2;
        };
        emit_b2(0, acc0);
        emit_b2(1, acc1);
    } else if constexpr (L == B1) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
        auto emit_b1 = [&](int h, const fvec4 (&ac)[groups]) {
            dst.x[h][p0][kp] = (reg.d1[h][0] + reduce4(ac[0], kp)) * reg.d0[h][0];
            dst.x[h][p1][kp] = (reg.d1[h][1] + reduce4(ac[1], kp)) * reg.d0[h][1];
            dst.x[h][p2][kp] = (reg.d1[h][2] + reduce4(ac[2], kp)) * reg.d0[h][2];
        };
        emit_b1(0, acc0);
        emit_b1(1, acc1);
    } else {
        const int j0 = (w * 2 + 0) * 8 + oc, j1 = j0 + 8;
        const float sc0 = (j0 >= 8 && j0 < 60) ? feature_scale_b0(j0) : 1.0f;
        const float sc1 = (j1 >= 8 && j1 < 60) ? feature_scale_b0(j1) : 1.0f;
        auto emit_b0 = [&](int h, const fvec4 (&ac)[groups]) {
            s.grad[4 * h + kp][j0] = reduce4(ac[0], kp) * sc0;
            s.grad[4 * h + kp][j1] = reduce4(ac[1], kp) * sc1;
        };
        emit_b0(0, acc0);
        emit_b0(1, acc1);
    }
    __syncthreads_lm();
}

DEVICE void o8_wsk_2p_g06l(FUSED_ARGS) {
    #pragma clang fp contract(off)
    (void)pairs; (void)fb3;
    __shared__ __align__(16) O8TileWsk2P<2, 64> tile;
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, base = 8 * blockIdx.x;
    tile.rw.load(desc_ptr<const gfloat*>(D, DESC_A1), desc_ptr<const gfloat*>(D, DESC_A2),
                 desc_ptr<const gfloat*>(D, DESC_WP2), threadIdx.x);
    const gvec4* sp_ptr = desc_ptr<const gvec4*>(D, DESC_SPLINE_TAB);
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        int r = 2 * w + h;
        if (h) __syncwarp(0xffffffffu);
        produce16_2p_k2<false, 2, 64, 7, true>(x, types, nbr, cnt, shifts, scale, shift, sp_ptr,
            desc_ptr<gvec4*>(D, DESC_EDGE_DR), desc_ptr<gint32*>(D, DESC_ACT_CNT), err, N, T, cap, ns,
            tile.edge, tile.red[r], base + r);
    }
    __syncthreads_lm();
    auto& s = tile.fit;
    const int group = l >> 3;
    if (group < 2) {
        const int a = 2 * w + group;
        Features<4> f{&s.act.x[a >> 2][0][0] + (a & 3)};
        ro_fwd<2>(tile.rw, tile.red[a], s.states[a], f, mean0, meanp, l);
        __syncwarp(0xffffu);
        if (base + a >= N) {
            #pragma unroll
            for (int k = l & 7; k < 64; k += 8) f[k] = 0.0f;
        }
    }
    const auto w3 = desc_ptr<const gfloat*>(D, DESC_FW3);
    __syncthreads_lm();
    DerivO8 reg{};
    o8_layer_wsk_pad96_reg<F0>(s, reg, fw0_pk4,     desc_ptr<const gfloat*>(D, DESC_B0_TYPE), w3, types, base, N, T, w, l);
    o8_layer_wsk_pad96_reg<F1>(s, reg, fw1_pk4,     desc_ptr<const gfloat*>(D, DESC_FB1),     w3, types, base, N, T, w, l);
    o8_layer_wsk_pad96_reg<F2>(s, reg, fw2_pk4,     desc_ptr<const gfloat*>(D, DESC_FB2),     w3, types, base, N, T, w, l);
    o8_layer_wsk_pad96_reg<B2>(s, reg, fw2_t_pk4,   nullptr,                                  w3, types, base, N, T, w, l);
    o8_layer_wsk_pad96_reg<B1>(s, reg, fw1_t_pk4,   nullptr,                                  w3, types, base, N, T, w, l);
    o8_layer_wsk_pad96_reg<B0>(s, reg, fw0_t64_pk4, nullptr,                                  w3, types, base, N, T, w, l);
    if (group < 2) {
        const int a = 2 * w + group;
        CompactViewV2 tmp{s.v2_buf[a], s.v2_buf[a] + 3};
        ro_bwd_v2_an<2, 1, false, true, false, true, true>(
            desc_ptr<gfloat*>(D, DESC_G_RED), tile.rw, base + a, l, N, s.states[a], Features<1>{s.grad[a]}, tmp, tile.red[a]);
    }
}

template<Layer L>
DEVICE void o4_layer_wsk_pad96(O4FitWsk& s, const gvec4* __restrict__ weights, const gfloat* bias,
                               const gfloat* w3, const gint32* types, int base, int N, int T, int w, int lane) {
    #pragma clang fp contract(off)
    constexpr int span = L == F0 ? 16 : 24, groups = L == B0 ? 2 : 3;
    constexpr int k_stride = span + (L == F0 ? 0 : 1);
    constexpr int panels = span / 4;
    const int kp = lane >> 3, oc = lane & 7;
    const PlaneO4Pad96& src = (int(L) & 1) ? s.next : s.act;
    PlaneO4Pad96& dst = (int(L) & 1) ? s.act : s.next;
    fvec4 acc[groups]{};
    #pragma unroll 2
    for (int t = 0; t < panels; ++t) {
        fvec4 q[groups];
        fetch_panel(weights + ((t * 4 + w) * groups) * 32 + lane, q);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 x = *reinterpret_cast<const fvec4*>(src.x[kp * k_stride + 4 * t + k]);
            #pragma unroll
            for (int g = 0; g < groups; ++g)
                #pragma unroll
                for (int b = 0; b < 4; ++b) acc[g][b] = fmaf(x[b], q[g][k], acc[g][b]);
        }
    }
    if constexpr (L == F0 || L == F1 || L == F2) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        int ti = 0;
        if constexpr (L == F0) { int i = base + kp; ti = i < N ? clamp_type(types[i], T) : 0; }
        float z0 = reduce4(acc[0], kp) + bias[96 * ti + j0];
        float z1 = reduce4(acc[1], kp) + bias[96 * ti + j1];
        float z2 = reduce4(acc[2], kp) + bias[96 * ti + j2];
        float h0, d0v, h1, d1v, h2, d2v;
        tri_silu3(z0, z1, z2, h0, d0v, h1, d1v, h2, d2v);
        const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
        const int s0 = 4 * j0 + kp, s1 = 4 * j1 + kp, s2 = 4 * j2 + kp;
        if constexpr (L == F0) {
            s.d0[s0] = d0v; s.d0[s1] = d1v; s.d0[s2] = d2v;
            dst.x[p0][kp] = h0; dst.x[p1][kp] = h1; dst.x[p2][kp] = h2;
        } else if constexpr (L == F1) {
            s.d1[s0] = d0v; s.d1[s1] = d1v; s.d1[s2] = d2v;
            dst.x[p0][kp] = src.x[p0][kp] + h0; dst.x[p1][kp] = src.x[p1][kp] + h1; dst.x[p2][kp] = src.x[p2][kp] + h2;
        } else {
            float w3_0 = w3[j0], w3_1 = w3[j1], w3_2 = w3[j2];
            dst.x[p0][kp] = d0v * w3_0; dst.x[p1][kp] = d1v * w3_1; dst.x[p2][kp] = d2v * w3_2;
        }
    } else if constexpr (L == B2) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
        const int s0 = 4 * j0 + kp, s1 = 4 * j1 + kp, s2 = 4 * j2 + kp;
        float z0 = reduce4(acc[0], kp), z1 = reduce4(acc[1], kp), z2 = reduce4(acc[2], kp);
        float sd0 = w3[j0] + z0, sd1 = w3[j1] + z1, sd2 = w3[j2] + z2;
        float dv0 = s.d1[s0], dv1 = s.d1[s1], dv2 = s.d1[s2];
        s.d1[s0] = sd0; s.d1[s1] = sd1; s.d1[s2] = sd2;
        dst.x[p0][kp] = sd0 * dv0; dst.x[p1][kp] = sd1 * dv1; dst.x[p2][kp] = sd2 * dv2;
    } else if constexpr (L == B1) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
        const int s0 = 4 * j0 + kp, s1 = 4 * j1 + kp, s2 = 4 * j2 + kp;
        float z0 = reduce4(acc[0], kp), z1 = reduce4(acc[1], kp), z2 = reduce4(acc[2], kp);
        dst.x[p0][kp] = (s.d1[s0] + z0) * s.d0[s0];
        dst.x[p1][kp] = (s.d1[s1] + z1) * s.d0[s1];
        dst.x[p2][kp] = (s.d1[s2] + z2) * s.d0[s2];
    } else {
        const int j0 = (w * 2 + 0) * 8 + oc, j1 = j0 + 8;
        float z0 = reduce4(acc[0], kp), z1 = reduce4(acc[1], kp);
        if (j0 >= 8 && j0 < 60) z0 *= feature_scale_b0(j0);
        if (j1 >= 8 && j1 < 60) z1 *= feature_scale_b0(j1);
        s.grad[kp][j0] = z0;
        s.grad[kp][j1] = z1;
    }
    __syncthreads_lm();
}

template<int MaxT, int C, bool Typed, int SplineMode = 2, bool UseAm2 = false, bool VecTail = true>
DEVICE void o4_wsk_pad96_anro(FUSED_ARGS) {
    #pragma clang fp contract(off)
    (void)pairs; (void)fb3;
    __shared__ __align__(16) O4TileWsk<MaxT, C> tile;
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, base = 4 * blockIdx.x;
    tile.rw.load(desc_ptr<const gfloat*>(D, DESC_A1), desc_ptr<const gfloat*>(D, DESC_A2),
                 desc_ptr<const gfloat*>(D, DESC_WP2), threadIdx.x);
    const gvec4* sp_ptr = desc_ptr<const gvec4*>(D, DESC_SPLINE_TAB);
    produce16_2p_k2<Typed, MaxT, C, SplineMode, UseAm2>(x, types, nbr, cnt, shifts, scale, shift, sp_ptr,
        desc_ptr<gvec4*>(D, DESC_EDGE_DR), desc_ptr<gint32*>(D, DESC_ACT_CNT), err, N, T, cap, ns, tile.edge, tile.red[w]);
    __syncthreads_lm();
    auto& s = tile.fit;
    if (w == 0) {
        const int a = l >> 3;
        Features<4> f{reinterpret_cast<float*>(&s.act) + a};
        ro_fwd<4>(tile.rw, tile.red[a], s.states[a], f, mean0, meanp, l);
        __syncwarp(0xffffffffu);
        if (base + a >= N) {
            #pragma unroll
            for (int k = l & 7; k < 64; k += 8) f[k] = 0.0f;
        }
    }
    const auto w3 = desc_ptr<const gfloat*>(D, DESC_FW3);
    __syncthreads_lm();
    o4_layer_wsk_pad96<F0>(s, fw0_pk4,     desc_ptr<const gfloat*>(D, DESC_B0_TYPE), w3, types, base, N, T, w, l);
    o4_layer_wsk_pad96<F1>(s, fw1_pk4,     desc_ptr<const gfloat*>(D, DESC_FB1),     w3, types, base, N, T, w, l);
    o4_layer_wsk_pad96<F2>(s, fw2_pk4,     desc_ptr<const gfloat*>(D, DESC_FB2),     w3, types, base, N, T, w, l);
    o4_layer_wsk_pad96<B2>(s, fw2_t_pk4,   nullptr,                                  w3, types, base, N, T, w, l);
    o4_layer_wsk_pad96<B1>(s, fw1_t_pk4,   nullptr,                                  w3, types, base, N, T, w, l);
    o4_layer_wsk_pad96<B0>(s, fw0_t64_pk4, nullptr,                                  w3, types, base, N, T, w, l);
    if (w == 0) {
        const int a = l >> 3;
        CompactViewV2 tmp{s.v2_buf[a], s.v2_buf[a] + 3};
        ro_bwd_v2_an<4, 1, false, true, VecTail, true, true>(
            desc_ptr<gfloat*>(D, DESC_G_RED), tile.rw, base + a, l, N, s.states[a], Features<1>{s.grad[a]}, tmp, tile.red[a]);
    }
}

// ----------------------------------------------------------------------------
// 4. G06-M O2-WSK4 BREAKTHROUGH (K12-W47-02: 128T / B=2 / 83r / 3440 B / 9 bar [-7!] / 0 fen, +3.614us +9.85%!)
// ----------------------------------------------------------------------------
template<int SplineMode>
struct Moments10K2 {
    lowreg::Angular h0, h1, h2, h3, h4, h5, h6, h7;
    fvec4 lo, hi;
    float den, den2;

    DEVICE void add(bool keep, fvec4 rec, const gvec4* spline, const float* scale,
                    const float* bias, int lane, int ns) {
        #pragma clang fp contract(off)
        using namespace lowreg;
        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (keep) {
            float dx = rec.x, dy = rec.y, dz = rec.z;
            int tj = __float_as_int(rec.w);
            float r = __musa_sqrt_f(dx * dx + dy * dy + dz * dz + 1.0e-14f), inv = __musa_rcp_rn_f(r);
            ux = dx * inv; uy = dy * inv; uz = dz * inv;
            float unused, e = radial(r, unused), e2 = e * e;
            den += e2; den2 += e2 * e2;
            float s; int bin = am2_bin(r, s);
            const int stride = 1 + (ns >> 16);
            b = accum_sline_k2<SplineMode>(spline, bin, s, e, scale + 8 * tj, bias + 8 * tj, lo, hi, stride);
        }
        const bool odd = lane & 1;
        const float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        const float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        const float cp = __shfl_xor_sync(0xffffffffu, c, 1);
        const float gp = __shfl_xor_sync(0xffffffffu, g, 1);
        auto add10 = [&](Angular& dst, float h) {
            #pragma clang fp contract(off)
            float hp = __shfl_xor_sync(0xffffffffu, h, 1);
            float p0 = hp * cp, p1 = hp * gp;
            dst.a += h * a + p0;
            dst.b += h * f + p1;
        };
        add10(h0, ux); add10(h1, uy); add10(h2, uz);
        add10(h3, harmonic_lane(3, ux, uy, uz));
        add10(h4, harmonic_lane(4, ux, uy, uz));
        add10(h5, harmonic_lane(5, ux, uy, uz));
        add10(h6, harmonic_lane(6, ux, uy, uz));
        add10(h7, harmonic_lane(7, ux, uy, uz));
    }

    DEVICE void fold(float* red, int lane) const {
        using namespace lowreg;
        float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
        float density = fold_pair_xor<1>(den, den2, lane);
        density += __shfl_xor_sync(0xffffffffu, density, 2);
        density += __shfl_xor_sync(0xffffffffu, density, 4);
        float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
        float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
        float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
        float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
        float u = fold_pair_xor<8>(r0, r1, lane), v = fold_pair_xor<8>(r2, r3, lane);
        float sd = fold_pair_xor<8>(s, density, lane);
        red[lane] = fold_pair_xor<16>(u, v, lane);
        sd += __shfl_xor_sync(0xffffffffu, sd, 16);
        if (lane < 16) red[lane + 32] = lane < 10 ? sd : 0.0f;
    }
};

struct DerivO2 { float d0[3], d1[3]; };

struct alignas(16) HalfEdgeStageO2 {
    float scale[4][32], bias[4][32];
    float part[2][2][48];
    fvec4 high[2][32];
    int counts[2][2];
};
struct alignas(16) PlaneO2Pad96 { float x[100][2]; };
struct alignas(16) O2FitWsk {
    ROStateCompact states[2];
    union { PlaneO2Pad96 act; float grad[2][72]; };
    union { PlaneO2Pad96 next; float v2_buf[2][11][8]; };
};
struct alignas(16) O2TileWsk9b {
    ROWeights rw;
    union { HalfEdgeStageO2 edge; O2FitWsk fit; };
    float red[2][48];
};
static_assert(sizeof(O2TileWsk9b) + 16 <= 4096);

template<Layer L>
DEVICE void o2_layer_wsk_pad96(O2FitWsk& s, DerivO2& reg, const gvec4* __restrict__ weights,
                               const gfloat* bias, const gfloat* w3, const gint32* types,
                               int base, int N, int T, int w, int lane) {
    #pragma clang fp contract(off)
    constexpr int span = L == F0 ? 16 : 24, groups = L == B0 ? 2 : 3;
    constexpr int k_stride = span + (L == F0 ? 0 : 1);
    constexpr int panels = span / 4;
    const int kp = lane >> 3, oc = lane & 7;
    const PlaneO2Pad96& src = (int(L) & 1) ? s.next : s.act;
    PlaneO2Pad96& dst = (int(L) & 1) ? s.act : s.next;
    fvec2 acc[groups]{};
    #pragma unroll 2
    for (int t = 0; t < panels; ++t) {
        fvec4 q[groups];
        fetch_panel(weights + ((t * 4 + w) * groups) * 32 + lane, q);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec2 xv = *reinterpret_cast<const fvec2*>(src.x[kp * k_stride + 4 * t + k]);
            #pragma unroll
            for (int g = 0; g < groups; ++g) {
                float wv = q[g][k];
                acc[g].x = fmaf(xv.x, wv, acc[g].x);
                acc[g].y = fmaf(xv.y, wv, acc[g].y);
            }
        }
    }
    if constexpr (L == F0 || L == F1 || L == F2) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        float r0 = reduce4_b2(acc[0], kp);
        float r1 = reduce4_b2(acc[1], kp);
        float r2 = reduce4_b2(acc[2], kp);
        if (kp < 2) {
            int ti = 0;
            if constexpr (L == F0) { int i = base + kp; ti = i < N ? clamp_type(types[i], T) : 0; }
            float z0 = r0 + bias[96 * ti + j0];
            float z1 = r1 + bias[96 * ti + j1];
            float z2 = r2 + bias[96 * ti + j2];
            float h0, d0v, h1, d1v, h2, d2v;
            tri_silu3(z0, z1, z2, h0, d0v, h1, d1v, h2, d2v);
            const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
            if constexpr (L == F0) {
                reg.d0[0] = d0v; reg.d0[1] = d1v; reg.d0[2] = d2v;
                dst.x[p0][kp] = h0; dst.x[p1][kp] = h1; dst.x[p2][kp] = h2;
            } else if constexpr (L == F1) {
                reg.d1[0] = d0v; reg.d1[1] = d1v; reg.d1[2] = d2v;
                dst.x[p0][kp] = src.x[p0][kp] + h0; dst.x[p1][kp] = src.x[p1][kp] + h1; dst.x[p2][kp] = src.x[p2][kp] + h2;
            } else {
                dst.x[p0][kp] = d0v * w3[j0]; dst.x[p1][kp] = d1v * w3[j1]; dst.x[p2][kp] = d2v * w3[j2];
            }
        }
    } else if constexpr (L == B2) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        float z0 = reduce4_b2(acc[0], kp), z1 = reduce4_b2(acc[1], kp), z2 = reduce4_b2(acc[2], kp);
        if (kp < 2) {
            const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
            float sd0 = w3[j0] + z0, sd1 = w3[j1] + z1, sd2 = w3[j2] + z2;
            dst.x[p0][kp] = sd0 * reg.d1[0]; reg.d1[0] = sd0;
            dst.x[p1][kp] = sd1 * reg.d1[1]; reg.d1[1] = sd1;
            dst.x[p2][kp] = sd2 * reg.d1[2]; reg.d1[2] = sd2;
        }
    } else if constexpr (L == B1) {
        const int j0 = (w * 3 + 0) * 8 + oc, j1 = j0 + 8, j2 = j0 + 16;
        float z0 = reduce4_b2(acc[0], kp), z1 = reduce4_b2(acc[1], kp), z2 = reduce4_b2(acc[2], kp);
        if (kp < 2) {
            const int p0 = j0 + w, p1 = j1 + w, p2 = j2 + w;
            dst.x[p0][kp] = (reg.d1[0] + z0) * reg.d0[0];
            dst.x[p1][kp] = (reg.d1[1] + z1) * reg.d0[1];
            dst.x[p2][kp] = (reg.d1[2] + z2) * reg.d0[2];
        }
    } else {
        const int j0 = (w * 2 + 0) * 8 + oc, j1 = j0 + 8;
        float z0 = reduce4_b2(acc[0], kp), z1 = reduce4_b2(acc[1], kp);
        if (kp < 2) {
            if (j0 >= 8 && j0 < 60) z0 *= feature_scale_b0(j0);
            if (j1 >= 8 && j1 < 60) z1 *= feature_scale_b0(j1);
            s.grad[kp][j0] = z0;
            s.grad[kp][j1] = z1;
        }
    }
    __syncthreads_lm();
}

DEVICE void g06m_o2_wsk_9b(FUSED_ARGS) {
    #pragma clang fp contract(off)
    (void)pairs; (void)fb3;
    constexpr int B = 2;
    __shared__ __align__(16) O2TileWsk9b tile;
    auto& e = tile.edge;
    auto geom16 = desc_ptr<gvec4*>(D, DESC_EDGE_DR);
    auto act_cnt = desc_ptr<gint32*>(D, DESC_ACT_CNT);
    const gvec4* sp_ptr = desc_ptr<const gvec4*>(D, DESC_SPLINE_TAB);
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int base = B * blockIdx.x;
    tile.rw.load(desc_ptr<const gfloat*>(D, DESC_A1), desc_ptr<const gfloat*>(D, DESC_A2),
                 desc_ptr<const gfloat*>(D, DESC_WP2), threadIdx.x);
    int a = w >> 1, half_id = w & 1, p = 32 * half_id + lane;
    int atom = base + a;
    int64_t row = int64_t(atom) * cap;
    int ti = atom < N ? types[atom] : 0;
    int count = atom < N ? cnt[atom] : 0;
    if (Word(ti) >= Word(T) || Word(count) > Word(cap) || Word(T) > 4u || Word(cap) > 64u) {
        if (!p && err) atomicMax(err, 1);
        ti = count = 0;
    }
    if (lane < 8 * T && Word(T) <= 4u) {
        e.scale[w][lane] = scale[ti * T * 8 + lane];
        e.bias[w][lane]  = shift[ti * T * 8 + lane];
    }
    __syncwarp(0xffffffffu);
    bool single = count <= 32;
    if (!single || !half_id) {
        Word raw = p < count ? Word(nbr[row + p]) : 0;
        fvec4 rec{};
        int j = int(raw >> 10), sid = int(raw & 1023u);
        bool valid = p < count && j < N && sid < ns;
        if (p < count && !valid && err) atomicMax(err, 1);
        bool keep = false;
        if (valid) {
            lowreg::D3 d = lowreg::delta(x, shifts, atom, j, sid);
            double rr = d.x * d.x + d.y * d.y + d.z * d.z;
            keep = rr > 0.0 && rr <= 36.0;
            if (keep) {
                int tj = types[j];
                if (Word(tj) >= Word(T)) { if (err) atomicMax(err, 1); tj = 0; }
                rec = fvec4{float(d.x), float(d.y), float(d.z), __int_as_float(tj)};
            }
        }
        Word mask = __ballot_sync(0xffffffffu, keep);
        int loc = __popc(mask & ((1u << lane) - 1));
        if (single) {
            if (keep) geom16[row + loc] = packet(rec, raw);
            if (!lane && atom < N) act_cnt[atom] = __popc(mask);
        } else {
            if (!lane) e.counts[a][half_id] = __popc(mask);
            if (keep) {
                if (half_id) e.high[a][loc] = packet(rec, raw);
                else geom16[row + loc] = packet(rec, raw);
            }
        }
        Moments10K2<7> m{};
        if (mask) m.add(keep, rec, sp_ptr, e.scale[w], e.bias[w], lane, ns);
        m.fold(single ? tile.red[a] : e.part[a][half_id], lane);
    }
    __syncthreads_lm();
    if (!single) {
        const int first = e.counts[a][0], extra = e.counts[a][1];
        if (half_id && lane < extra) geom16[row + first + lane] = e.high[a][lane];
        if (p < 48) tile.red[a][p] = e.part[a][0][p] + e.part[a][1][p];
        if (!p && atom < N) act_cnt[atom] = first + extra;
    }
    __syncthreads_lm();

    auto& s = tile.fit;
    float* plane = &s.act.x[0][0];
    if (w == 0 && lane < 16) {
        const int aa = lane >> 3;
        Features<B> f{plane + aa};
        ro_fwd<2>(tile.rw, tile.red[aa], s.states[aa], f, mean0, meanp, lane);
        __syncwarp(0xffffu);
        if (base + aa >= N) {
            #pragma unroll
            for (int k = lane & 7; k < 64; k += 8) f[k] = 0.0f;
        }
    }
    const auto w3 = desc_ptr<const gfloat*>(D, DESC_FW3);
    __syncthreads_lm();
    DerivO2 reg{};
    o2_layer_wsk_pad96<F0>(s, reg, fw0_pk4,     desc_ptr<const gfloat*>(D, DESC_B0_TYPE), w3, types, base, N, T, w, lane);
    o2_layer_wsk_pad96<F1>(s, reg, fw1_pk4,     desc_ptr<const gfloat*>(D, DESC_FB1),     w3, types, base, N, T, w, lane);
    o2_layer_wsk_pad96<F2>(s, reg, fw2_pk4,     desc_ptr<const gfloat*>(D, DESC_FB2),     w3, types, base, N, T, w, lane);
    o2_layer_wsk_pad96<B2>(s, reg, fw2_t_pk4,   nullptr,                                  w3, types, base, N, T, w, lane);
    o2_layer_wsk_pad96<B1>(s, reg, fw1_t_pk4,   nullptr,                                  w3, types, base, N, T, w, lane);
    o2_layer_wsk_pad96<B0>(s, reg, fw0_t64_pk4, nullptr,                                  w3, types, base, N, T, w, lane);
    if (w == 0 && lane < 16) {
        const int aa = lane >> 3;
        CompactViewV2 tmp{s.v2_buf[aa], s.v2_buf[aa] + 3};
        ro_bwd_v2_an<2, 1, false, true, false, true, true>(
            desc_ptr<gfloat*>(D, DESC_G_RED), tile.rw, base + aa, lane, N, s.states[aa], Features<1>{s.grad[aa]}, tmp, tile.red[aa]);
    }
}

// ----------------------------------------------------------------------------
// 10..13. W43 3-KERNEL DECOUPLED S1 (ro_fwd_fast128 [34r] + fit_dual80_f_64t [88r] /
//         fit_kout_pipe_128t [87r] + ro_bwd_azq128 [63r], STRICT 0-ULP!)
//   A08-L +19.33us (145.48us), A01-L +18.24us (138.18us) vs :v16 (36/36 0-ULP)!
// ----------------------------------------------------------------------------
struct alignas(16) AzState { float transformed[32], pq[16]; };
struct alignas(16) AzFront { AzState s; float f[64]; };
static_assert(sizeof(AzState) == 192 && sizeof(AzFront) == 448);
DEVICE int az_slot(int r, int j) { return 8 * r + j + (j >= 3); }

template<int NP>
DEVICE void pair_mac_kout(fvec4 a0, fvec4 a1, const fvec4 (&q)[NP], float (&acc)[6][4]) {
    #pragma clang fp contract(off)
    #pragma unroll
    for (int n = 0; n < NP; ++n) {
        const float w00 = q[n].z, w01 = q[n].y;
        acc[2 * n][0]     = fmaf(a0.x, w00, acc[2 * n][0]);
        acc[2 * n + 1][0] = fmaf(a0.x, w01, acc[2 * n + 1][0]);
        acc[2 * n][1]     = fmaf(a0.w, w00, acc[2 * n][1]);
        acc[2 * n + 1][1] = fmaf(a0.w, w01, acc[2 * n + 1][1]);
        acc[2 * n][2]     = fmaf(a1.x, w00, acc[2 * n][2]);
        acc[2 * n + 1][2] = fmaf(a1.x, w01, acc[2 * n + 1][2]);
        acc[2 * n][3]     = fmaf(a1.w, w00, acc[2 * n][3]);
        acc[2 * n + 1][3] = fmaf(a1.w, w01, acc[2 * n + 1][3]);
    }
    #pragma unroll
    for (int n = 0; n < NP; ++n) {
        const float w10 = q[n].x, w11 = q[n].w;
        acc[2 * n][0]     = fmaf(a0.y, w10, acc[2 * n][0]);
        acc[2 * n + 1][0] = fmaf(a0.y, w11, acc[2 * n + 1][0]);
        acc[2 * n][1]     = fmaf(a0.z, w10, acc[2 * n][1]);
        acc[2 * n + 1][1] = fmaf(a0.z, w11, acc[2 * n + 1][1]);
        acc[2 * n][2]     = fmaf(a1.y, w10, acc[2 * n][2]);
        acc[2 * n + 1][2] = fmaf(a1.y, w11, acc[2 * n + 1][2]);
        acc[2 * n][3]     = fmaf(a1.z, w10, acc[2 * n][3]);
        acc[2 * n + 1][3] = fmaf(a1.z, w11, acc[2 * n + 1][3]);
    }
}

// Mode 1: Deferred-act dense_scan<2> (W43 A08-L 64T record: +19.33us, 88r, hVP=0.856, SBP=10)
// Mode 2: True ping-pong q0/q1 gemm_kout_pipe (W43 A01-L 128T record: +18.24us, 87r)
template<int Mode, int J>
DEVICE void gemm_dual_core(const fvec4 (*src)[4], const gvec4* __restrict__ wt,
                           int P, int sub, int ap, float (&acc)[6][4]) {
    #pragma clang fp contract(off)
    constexpr int pitch = 16 * J;
    const gvec4* w = wt + sub;
    if constexpr (Mode == 1) {
        #pragma unroll 1
        for (int t = 0; t < P; t += 2) {
            fvec4 q0[J], q1[J];
            #pragma unroll
            for (int j = 0; j < J; ++j) q0[j] = w[16 * j];
            #pragma unroll
            for (int j = 0; j < J; ++j) q1[j] = w[pitch + 16 * j];
            pair_mac_kout<J>(src[t][ap],     src[t][ap + 1],     q0, acc);
            pair_mac_kout<J>(src[t + 1][ap], src[t + 1][ap + 1], q1, acc);
            w += 2 * pitch;
        }
    } else {
        fvec4 q0[J], q1[J];
        #pragma unroll
        for (int j = 0; j < J; ++j) q0[j] = w[16 * j];
        const gvec4* p = w + pitch;
        #pragma unroll 1
        for (int t = 0; t < P - 2; t += 2) {
            #pragma unroll
            for (int j = 0; j < J; ++j) q1[j] = p[16 * j];
            pair_mac_kout<J>(src[t][ap], src[t][ap + 1], q0, acc);
            #pragma unroll
            for (int j = 0; j < J; ++j) q0[j] = p[pitch + 16 * j];
            pair_mac_kout<J>(src[t + 1][ap], src[t + 1][ap + 1], q1, acc);
            p += 2 * pitch;
        }
        #pragma unroll
        for (int j = 0; j < J; ++j) q1[j] = p[16 * j];
        pair_mac_kout<J>(src[P - 2][ap], src[P - 2][ap + 1], q0, acc);
        pair_mac_kout<J>(src[P - 1][ap], src[P - 1][ap + 1], q1, acc);
    }
}

DEVICE void s1_3k_ro_fwd_save(S1_3K_ROFWD_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) AzFront buf[4][4]; // 7,168 B <= 8 KiB
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, g = l >> 3, ch = l & 7;
    const int lw4 = 4 * int(blockIdx.x) + w;
    const int base = atom_off + 4 * lw4;
    if (base >= atom_end) return;
    AzFront* t = buf[w];
    const int i = base + g;
    const gfloat* row = red + 48 * int64_t(i < N ? i : base);
    const auto row_w = DirectRO{a1, a2, wp2, 1 + (N >> 20)};

    float* v = t[g].s.transformed;
    float* pq = t[g].s.pq;
    float* f = t[g].f;
    {
        float d0 = sqrtf(row[40] + 0.25f), dp = sqrtf(row[41] + 0.25f);
        float inv0 = 1.0f / d0, invp = 1.0f / dp;
        f[ch] = row[32 + ch] * inv0;
        if (ch == 0) {
            pq[6] = inv0; pq[7] = invp;
            pq[3] = pq[11] = pq[14] = pq[15] = 0.0f;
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

    gvec4* fdst = feat_pair + int64_t(lw4) * 64;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float *x = t[2 * p].f, *y = t[2 * p + 1].f;
        fdst[p * 32 + l] = fvec4{x[2 * l], x[2 * l + 1], y[2 * l + 1], y[2 * l]};
    }
    gvec4* sdst = ro_state + int64_t(lw4) * 48;
    sdst[l] = reinterpret_cast<const fvec4*>(t[g].s.transformed)[ch];
    if (l < 16) sdst[32 + l] = reinterpret_cast<const fvec4*>(t[l >> 2].s.pq)[l & 3];
}

template<int WarpsPerCta>
DEVICE void s1_3k_fit_dual_r80(S1_3K_FIT_ARGS) {
    #pragma clang fp contract(off)
    struct alignas(16) TileFit {
        fvec4 s_pair[48][4];
    };
    __shared__ __align__(16) TileFit tiles[WarpsPerCta];

    const int lane = threadIdx.x & 31;
    const int wid0 = threadIdx.x >> 5;
    {
        const int lw0 = WarpsPerCta * int(blockIdx.x) + wid0;
        const int base = atom_off + 8 * lw0;
        if (base >= atom_end) return;
        TileFit& tile0 = tiles[wid0];
        const gvec4* fsrc = feat_pair + int64_t(lw0) * 128;
        #pragma unroll
        for (int ap = 0; ap < 4; ++ap)
            tile0.s_pair[lane][ap] = (base + 2 * ap < atom_end) ? fsrc[ap * 32 + lane] : fvec4{0.f, 0.f, 0.f, 0.f};
    }
    __syncwarp(0xffffffffu);

    float acc[6][4];
    {
        const int lw0 = WarpsPerCta * int(blockIdx.x) + wid0;
        const int base = atom_off + 8 * lw0;
        const int hw = lane >> 4, col16 = lane & 15, a_base = 4 * hw;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int ti = clamp_type(base + a_base + b < N ? types[base + a_base + b] : 0, T);
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int c0 = 32 * n + 2 * col16;
                acc[2 * n + 0][b] = b0_type[96 * ti + c0];
                acc[2 * n + 1][b] = b0_type[96 * ti + c0 + 1];
            }
        }
    }

    TileFit& tile = tiles[wid0];
    #pragma unroll 1
    for (int L = 0; L < 5; ++L) {
        const gvec4* wL = (L == 0) ? fw0_pairk : ((L == 1) ? fw1_pairk : ((L == 2) ? fw2_pairk : ((L == 3) ? fw2_t_pairk : fw1_t_pairk)));
        {
            const int col16 = lane & 15, ap0 = 2 * (lane >> 4);
            gemm_dual_core<1, 3>(tile.s_pair, wL, (L == 0) ? 32 : 48, col16, ap0, acc);
        }
        __syncwarp(0xffffffffu);
        const int col16 = lane & 15, ap0 = 2 * (lane >> 4), ap1 = ap0 + 1;
        const int lw = WarpsPerCta * int(blockIdx.x) + (int(threadIdx.x) >> 5);
        gvec4* cb = d_chunk + int64_t(lw) * 384;
        if (L < 3) {
            const gfloat* nxt_b = (L == 0) ? fb1 : ((L == 1) ? fb2 : fw3);
            gvec4* cb_dst = (L == 0) ? cb : (cb + 192);
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int p = 16 * n + col16, c0 = 2 * p;
                fvec4 z0{acc[2 * n][0], acc[2 * n][1], acc[2 * n][2], acc[2 * n][3]};
                fvec4 z1{acc[2 * n + 1][0], acc[2 * n + 1][1], acc[2 * n + 1][2], acc[2 * n + 1][3]};
                fvec4 h0, h1, dq0, dq1;
                quad_silu4(z0, h0, dq0);
                quad_silu4(z1, h1, dq1);
                const float nb0 = nxt_b[c0], nb1 = nxt_b[c0 + 1];
                if (L == 0) {
                    tile.s_pair[p][ap0] = fvec4{h0[0], h1[0], h1[1], h0[1]};
                    tile.s_pair[p][ap1] = fvec4{h0[2], h1[2], h1[3], h0[3]};
                    cb_dst[(2 * n) * 32 + lane]     = fvec4{dq0[0], dq1[0], dq1[1], dq0[1]};
                    cb_dst[(2 * n + 1) * 32 + lane] = fvec4{dq0[2], dq1[2], dq1[3], dq0[3]};
                } else if (L == 1) {
                    fvec4 pr0 = tile.s_pair[p][ap0], pr1 = tile.s_pair[p][ap1];
                    tile.s_pair[p][ap0] = fvec4{pr0.x + h0[0], pr0.y + h1[0], pr0.z + h1[1], pr0.w + h0[1]};
                    tile.s_pair[p][ap1] = fvec4{pr1.x + h0[2], pr1.y + h1[2], pr1.z + h1[3], pr1.w + h0[3]};
                    cb_dst[(2 * n) * 32 + lane]     = fvec4{dq0[0], dq1[0], dq1[1], dq0[1]};
                    cb_dst[(2 * n + 1) * 32 + lane] = fvec4{dq0[2], dq1[2], dq1[3], dq0[3]};
                } else {
                    tile.s_pair[p][ap0] = fvec4{dq0[0] * nb0, dq1[0] * nb1, dq1[1] * nb1, dq0[1] * nb0};
                    tile.s_pair[p][ap1] = fvec4{dq0[2] * nb0, dq1[2] * nb1, dq1[3] * nb1, dq0[3] * nb0};
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) { acc[2 * n][b] = nb0; acc[2 * n + 1][b] = nb1; }
                if (n < 2) __syncwarp(0xffffffffu);
            }
        } else {
            const gvec4* cb_src = (L == 3) ? (cb + 192) : cb;
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int p = 16 * n + col16;
                fvec4 d0p = cb_src[(2 * n) * 32 + lane];
                fvec4 d1p = cb_src[(2 * n + 1) * 32 + lane];
                tile.s_pair[p][ap0] = fvec4{acc[2 * n][0] * d0p.x, acc[2 * n + 1][0] * d0p.y, acc[2 * n + 1][1] * d0p.z, acc[2 * n][1] * d0p.w};
                tile.s_pair[p][ap1] = fvec4{acc[2 * n][2] * d1p.x, acc[2 * n + 1][2] * d1p.y, acc[2 * n + 1][3] * d1p.z, acc[2 * n][3] * d1p.w};
                if (L == 4) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) { acc[2 * n][b] = 0.0f; acc[2 * n + 1][b] = 0.0f; }
                }
            }
        }
        __syncwarp(0xffffffffu);
    }

    {
        const int col16 = lane & 15, ap0 = 2 * (lane >> 4);
        gemm_dual_core<1, 2>(tile.s_pair, fw0_t64_pairk, 48, col16, ap0, acc);
        const int lw = WarpsPerCta * int(blockIdx.x) + (int(threadIdx.x) >> 5);
        gvec4* dst = g_feat + int64_t(lw) * 128;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int p = 16 * j + col16;
            const float s0 = feature_scale_b0(2 * p);
            const float s1 = feature_scale_b0(2 * p + 1);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                dst[32 * (ap0 + k) + p] = fvec4{
                    acc[2 * j][2 * k] * s0,         acc[2 * j + 1][2 * k] * s1,
                    acc[2 * j + 1][2 * k + 1] * s1, acc[2 * j][2 * k + 1] * s0
                };
            }
        }
    }
}

template<int WarpsPerCta, int Mode, bool EpiFence>
DEVICE void s1_3k_fit_q6(S1_3K_FIT_ARGS) {
    #pragma clang fp contract(off)
    struct alignas(16) TileFit {
        fvec4 s_pair[48][4];
    };
    __shared__ __align__(16) TileFit tiles[WarpsPerCta];

    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int local_warp = WarpsPerCta * int(blockIdx.x) + wid;
    const int base = atom_off + 8 * local_warp;
    if (base >= atom_end) return;
    TileFit& tile = tiles[wid];

    const gvec4* fsrc = feat_pair + int64_t(local_warp) * 128;
    #pragma unroll
    for (int ap = 0; ap < 4; ++ap)
        tile.s_pair[lane][ap] = (base + 2 * ap < atom_end) ? fsrc[ap * 32 + lane] : fvec4{0.f, 0.f, 0.f, 0.f};
    __syncwarp(0xffffffffu);

    const int hw = lane >> 4, col16 = lane & 15;
    const int a_base = 4 * hw, ap0 = 2 * hw, ap1 = 2 * hw + 1;
    gvec4* cb = d_chunk + int64_t(local_warp) * 384;
    float acc[6][4];

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int ti = clamp_type(base + a_base + b < N ? types[base + a_base + b] : 0, T);
        #pragma unroll
        for (int n = 0; n < 3; ++n) {
            const int c0 = 32 * n + 2 * col16;
            acc[2 * n + 0][b] = b0_type[96 * ti + c0];
            acc[2 * n + 1][b] = b0_type[96 * ti + c0 + 1];
        }
    }

    #pragma unroll 1
    for (int L = 0; L < 5; ++L) {
        const gvec4* wL = (L == 0) ? fw0_pairk : ((L == 1) ? fw1_pairk : ((L == 2) ? fw2_pairk : ((L == 3) ? fw2_t_pairk : fw1_t_pairk)));
        gemm_dual_core<Mode, 3>(tile.s_pair, wL, (L == 0) ? 32 : 48, col16, ap0, acc);
        __syncwarp(0xffffffffu);
        if (L < 3) {
            const gfloat* nxt_b = (L == 0) ? fb1 : ((L == 1) ? fb2 : fw3);
            gvec4* cb_dst = (L == 0) ? cb : (cb + 192);
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int p = 16 * n + col16, c0 = 2 * p;
                fvec4 z0{acc[2 * n][0], acc[2 * n][1], acc[2 * n][2], acc[2 * n][3]};
                fvec4 z1{acc[2 * n + 1][0], acc[2 * n + 1][1], acc[2 * n + 1][2], acc[2 * n + 1][3]};
                fvec4 h0, h1, dq0, dq1;
                quad_silu4(z0, h0, dq0);
                quad_silu4(z1, h1, dq1);
                const float nb0 = nxt_b[c0], nb1 = nxt_b[c0 + 1];
                if (L == 0) {
                    tile.s_pair[p][ap0] = fvec4{h0[0], h1[0], h1[1], h0[1]};
                    tile.s_pair[p][ap1] = fvec4{h0[2], h1[2], h1[3], h0[3]};
                    cb_dst[(2 * n) * 32 + lane]     = fvec4{dq0[0], dq1[0], dq1[1], dq0[1]};
                    cb_dst[(2 * n + 1) * 32 + lane] = fvec4{dq0[2], dq1[2], dq1[3], dq0[3]};
                } else if (L == 1) {
                    fvec4 pr0 = tile.s_pair[p][ap0], pr1 = tile.s_pair[p][ap1];
                    tile.s_pair[p][ap0] = fvec4{pr0.x + h0[0], pr0.y + h1[0], pr0.z + h1[1], pr0.w + h0[1]};
                    tile.s_pair[p][ap1] = fvec4{pr1.x + h0[2], pr1.y + h1[2], pr1.z + h1[3], pr1.w + h0[3]};
                    cb_dst[(2 * n) * 32 + lane]     = fvec4{dq0[0], dq1[0], dq1[1], dq0[1]};
                    cb_dst[(2 * n + 1) * 32 + lane] = fvec4{dq0[2], dq1[2], dq1[3], dq0[3]};
                } else {
                    tile.s_pair[p][ap0] = fvec4{dq0[0] * nb0, dq1[0] * nb1, dq1[1] * nb1, dq0[1] * nb0};
                    tile.s_pair[p][ap1] = fvec4{dq0[2] * nb0, dq1[2] * nb1, dq1[3] * nb1, dq0[3] * nb0};
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) { acc[2 * n][b] = nb0; acc[2 * n + 1][b] = nb1; }
                if constexpr (EpiFence) {
                    if (n == 1) __syncwarp(0xffffffffu);
                }
            }
        } else {
            const gvec4* cb_src = (L == 3) ? (cb + 192) : cb;
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int p = 16 * n + col16;
                fvec4 d0p = cb_src[(2 * n) * 32 + lane];
                fvec4 d1p = cb_src[(2 * n + 1) * 32 + lane];
                tile.s_pair[p][ap0] = fvec4{acc[2 * n][0] * d0p.x, acc[2 * n + 1][0] * d0p.y, acc[2 * n + 1][1] * d0p.z, acc[2 * n][1] * d0p.w};
                tile.s_pair[p][ap1] = fvec4{acc[2 * n][2] * d1p.x, acc[2 * n + 1][2] * d1p.y, acc[2 * n + 1][3] * d1p.z, acc[2 * n][3] * d1p.w};
                if (L == 4) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) { acc[2 * n][b] = 0.0f; acc[2 * n + 1][b] = 0.0f; }
                }
            }
        }
        __syncwarp(0xffffffffu);
    }

    gemm_dual_core<Mode, 2>(tile.s_pair, fw0_t64_pairk, 48, col16, ap0, acc);
    gvec4* dst = g_feat + int64_t(local_warp) * 128;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int p = 16 * j + col16;
        const float s0 = feature_scale_b0(2 * p);
        const float s1 = feature_scale_b0(2 * p + 1);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            dst[32 * (ap0 + k) + p] = fvec4{
                acc[2 * j][2 * k] * s0,         acc[2 * j + 1][2 * k] * s1,
                acc[2 * j + 1][2 * k + 1] * s1, acc[2 * j][2 * k + 1] * s0
            };
        }
    }
}

// W53-01 A01-L 3K S1 FIT_6L Crown (128T / 79r / 12304 B / hVP=1.000 / SBP=0, +4.435 us 5/5 0-ULP)
template<int J>
DEVICE void main_k_kout(const fvec4* src, const gvec4* __restrict__ wt,
                        int P, int sub, int ap, float (&acc)[6][4]) {
    #pragma clang fp contract(off)
    constexpr int pitch = 16 * J;
    const gvec4* wp = wt + sub;
    fvec4 q0[J], q1[J];
    #pragma unroll
    for (int j = 0; j < J; ++j) q0[j] = wp[16 * j];
    const int t_end = ap + P * 4;
    #pragma unroll 1
    for (int t = ap; t < t_end; t += 8) {
        #pragma unroll
        for (int j = 0; j < J; ++j) q1[j] = wp[pitch + 16 * j];
        pair_mac_kout<J>(src[t + 0], src[t + 1], q0, acc);
        const int nxt = (t + 8 < t_end) ? (2 * pitch) : 0;
        #pragma unroll
        for (int j = 0; j < J; ++j) q0[j] = wp[nxt + 16 * j];
        pair_mac_kout<J>(src[t + 4], src[t + 5], q1, acc);
        wp += 2 * pitch;
    }
}

template<int J>
DEVICE void last_k_kout(const fvec4* src, const gvec4* __restrict__ wt,
                        int P, int sub, int ap, float (&acc)[6][4]) {
    #pragma clang fp contract(off)
    constexpr int pitch = 16 * J;
    const gvec4* wp = wt + sub;
    #pragma unroll 1
    for (int t = ap; t < ap + P * 4; t += 8) {
        fvec4 q0[J], q1[J];
        #pragma unroll
        for (int j = 0; j < J; ++j) q0[j] = wp[16 * j];
        #pragma unroll
        for (int j = 0; j < J; ++j) q1[j] = wp[pitch + 16 * j];
        pair_mac_kout<J>(src[t + 0], src[t + 1], q0, acc);
        pair_mac_kout<J>(src[t + 4], src[t + 5], q1, acc);
        wp += 2 * pitch;
    }
}

template<int WarpsPerCta>
DEVICE void s1_3k_fit_kout_128t(S1_3K_FIT_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) fvec4 cell[192 * WarpsPerCta];
    __shared__ __align__(16) const gvec4* w_tab[WarpsPerCta][8];
    __shared__ __align__(16) const gfloat* b_tab[WarpsPerCta][4];
    const int lane = threadIdx.x & 31;
    const int wid0 = threadIdx.x >> 5;
    if (lane < 6) {
        w_tab[wid0][lane] = (lane == 0) ? fw0_pairk : ((lane == 1) ? fw1_pairk : ((lane == 2) ? fw2_pairk :
                            ((lane == 3) ? fw2_t_pairk : ((lane == 4) ? fw1_t_pairk : fw0_t64_pairk))));
    }
    if (lane < 3) {
        b_tab[wid0][lane] = (lane == 0) ? fb1 : ((lane == 1) ? fb2 : fw3);
    }
    {
        const int lw0 = WarpsPerCta * int(blockIdx.x) + wid0;
        const int base = atom_off + 8 * lw0;
        if (base >= atom_end) return;
        fvec4* const tile0 = cell + 192 * wid0;
        const gvec4* fsrc = feat_pair + int64_t(lw0) * 128;
        #pragma unroll
        for (int ap = 0; ap < 4; ++ap)
            tile0[4 * lane + ap] = (base + 2 * ap < atom_end) ? fsrc[ap * 32 + lane] : fvec4{0.f, 0.f, 0.f, 0.f};
    }
    __syncwarp(0xffffffffu);

    float acc[6][4];
    {
        const int lw0 = WarpsPerCta * int(blockIdx.x) + wid0;
        const int base = atom_off + 8 * lw0;
        const int hw = lane >> 4, col16 = lane & 15, a_base = 4 * hw;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int ti = clamp_type(base + a_base + b < N ? types[base + a_base + b] : 0, T);
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int c0 = 32 * n + 2 * col16;
                acc[2 * n + 0][b] = b0_type[96 * ti + c0];
                acc[2 * n + 1][b] = b0_type[96 * ti + c0 + 1];
            }
        }
    }

    fvec4 (*const tile)[4] = reinterpret_cast<fvec4 (*)[4]>(cell + 192 * wid0);
    #pragma unroll 1
    for (int L = 0; L < 5; ++L) {
        const gvec4* wL = w_tab[wid0][L];
        {
            const int col16 = lane & 15, ap0 = 2 * (lane >> 4);
            main_k_kout<3>(cell, wL, (L == 0) ? 32 : 48, col16, 192 * wid0 + ap0, acc);
        }
        __syncwarp(0xffffffffu);
        const int col16 = lane & 15, ap0 = 2 * (lane >> 4), ap1 = ap0 + 1;
        const int wid = int(threadIdx.x) >> 5;
        const int lw = WarpsPerCta * int(blockIdx.x) + wid;
        gvec4* cb = d_chunk + int64_t(lw) * 384;
        if (L < 3) {
            const gfloat* nxt_b = b_tab[wid][L];
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int p = 16 * n + col16, c0 = 2 * p;
                fvec4 z0{acc[2 * n][0], acc[2 * n][1], acc[2 * n][2], acc[2 * n][3]};
                fvec4 z1{acc[2 * n + 1][0], acc[2 * n + 1][1], acc[2 * n + 1][2], acc[2 * n + 1][3]};
                fvec4 h0, h1, dq0, dq1;
                quad_silu4(z0, h0, dq0);
                quad_silu4(z1, h1, dq1);
                const float nb0 = nxt_b[c0], nb1 = nxt_b[c0 + 1];
                if (L == 0) {
                    tile[p][ap0] = fvec4{h0[0], h1[0], h1[1], h0[1]};
                    tile[p][ap1] = fvec4{h0[2], h1[2], h1[3], h0[3]};
                    cb[(2 * n) * 32 + lane]     = fvec4{dq0[0], dq1[0], dq1[1], dq0[1]};
                    cb[(2 * n + 1) * 32 + lane] = fvec4{dq0[2], dq1[2], dq1[3], dq0[3]};
                } else if (L == 1) {
                    fvec4 pr0 = tile[p][ap0], pr1 = tile[p][ap1];
                    tile[p][ap0] = fvec4{pr0.x + h0[0], pr0.y + h1[0], pr0.z + h1[1], pr0.w + h0[1]};
                    tile[p][ap1] = fvec4{pr1.x + h0[2], pr1.y + h1[2], pr1.z + h1[3], pr1.w + h0[3]};
                    cb[192 + (2 * n) * 32 + lane]     = fvec4{dq0[0], dq1[0], dq1[1], dq0[1]};
                    cb[192 + (2 * n + 1) * 32 + lane] = fvec4{dq0[2], dq1[2], dq1[3], dq0[3]};
                } else {
                    tile[p][ap0] = fvec4{dq0[0] * nb0, dq1[0] * nb1, dq1[1] * nb1, dq0[1] * nb0};
                    tile[p][ap1] = fvec4{dq0[2] * nb0, dq1[2] * nb1, dq1[3] * nb1, dq0[3] * nb0};
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) { acc[2 * n][b] = nb0; acc[2 * n + 1][b] = nb1; }
                if (n < 2) __syncwarp(0xffffffffu);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                const int p = 16 * n + col16;
                fvec4 d0p, d1p;
                if (L == 3) {
                    d0p = cb[192 + (2 * n) * 32 + lane];
                    d1p = cb[192 + (2 * n + 1) * 32 + lane];
                } else {
                    d0p = cb[(2 * n) * 32 + lane];
                    d1p = cb[(2 * n + 1) * 32 + lane];
                }
                tile[p][ap0] = fvec4{acc[2 * n][0] * d0p.x, acc[2 * n + 1][0] * d0p.y, acc[2 * n + 1][1] * d0p.z, acc[2 * n][1] * d0p.w};
                tile[p][ap1] = fvec4{acc[2 * n][2] * d1p.x, acc[2 * n + 1][2] * d1p.y, acc[2 * n + 1][3] * d1p.z, acc[2 * n][3] * d1p.w};
            }
        }
        __syncwarp(0xffffffffu);
    }

    {
        const int col16 = lane & 15, ap0 = 2 * (lane >> 4), ap1 = ap0 + 1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) { acc[0][b] = 0.f; acc[1][b] = 0.f; acc[2][b] = 0.f; acc[3][b] = 0.f; }
        last_k_kout<2>(cell, w_tab[wid0][5], 48, col16, 192 * wid0 + ap0, acc);
        const int lw = WarpsPerCta * int(blockIdx.x) + (int(threadIdx.x) >> 5);
        gvec4* dst = g_feat + int64_t(lw) * 128;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int p = 16 * n + col16;
            const float s0 = feature_scale_b0(2 * p);
            const float s1 = feature_scale_b0(2 * p + 1);
            dst[32 * ap0 + p] = fvec4{acc[2 * n][0] * s0, acc[2 * n + 1][0] * s1, acc[2 * n + 1][1] * s1, acc[2 * n][1] * s0};
            dst[32 * ap1 + p] = fvec4{acc[2 * n][2] * s0, acc[2 * n + 1][2] * s1, acc[2 * n + 1][3] * s1, acc[2 * n][3] * s0};
        }
    }
}

struct alignas(16) AzBackQ {
    float g[64], u[3][8], v[12], pq[16], qs[5][8];
    DEVICE float* qdu(int j) { return g + (j == 0 ? 0 : 40 + 8 * j); }
    DEVICE void put(int ch, XYZ a, XYZ b) {
        u[0][ch] = a.x; u[1][ch] = a.y; u[2][ch] = a.z;
        qdu(0)[ch] = b.x; qdu(1)[ch] = b.y; qdu(2)[ch] = b.z;
    }
};
static_assert(sizeof(AzBackQ) == 624);

DEVICE void s1_3k_ro_bwd_load(S1_3K_ROBWD_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) AzBackQ slab[4][4]; // 9,984 B <= 12 KiB
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, group = lane >> 3;
    const int lw4 = 4 * int(blockIdx.x) + wid;
    const int base = atom_off + 4 * lw4, i = base + group;
    if (base >= atom_end) return;
    const int ch = lane & 7, r = ch >> 2, c = ch & 3;
    const int stride = 1 + (N >> 20);
    auto* t = slab[wid];
    auto& tmp = t[group];
    const auto row_w = DirectRO{a1, a2, wp2, stride};
    float* g = tmp.g;
    const float *v = tmp.v, *pq = tmp.pq;

    const gvec4* gsrc = g_feat + int64_t(lw4) * 64;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        fvec4 z = gsrc[32 * p + lane];
        reinterpret_cast<fvec2*>(t[2 * p].g)[lane]     = fvec2{z.x, z.y};
        reinterpret_cast<fvec2*>(t[2 * p + 1].g)[lane] = fvec2{z.w, z.z};
    }
    const gvec4* src = ro_state + int64_t(lw4) * 48;
    const fvec4 vc4 = src[lane];
    if (ch < 3) *reinterpret_cast<fvec4*>(tmp.v + 4 * ch) = vc4;
    if (lane < 16) reinterpret_cast<fvec4*>(t[lane >> 2].pq)[lane & 3] = src[32 + lane];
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
        tmp.qs[0][ch] = (du.x * vc.y + du.y * vc.x) * inv_s2;
        tmp.qs[1][ch] = (du.y * vc.z + du.z * vc.y) * inv_s2;
        tmp.qs[2][ch] = (-du.x * vc.x - du.y * vc.y + 2.0f * du.z * vc.z) * inv_s6;
        tmp.qs[3][ch] = (du.x * vc.z + du.z * vc.x) * inv_s2;
        tmp.qs[4][ch] = (du.x * vc.x - du.y * vc.y) * inv_s2;
    }
    __syncwarp(0xffffffffu);
    if (ch >= 3) {
        const float* q = tmp.qs[ch - 3];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            gp += q[k * stride];
            gq += q[(4 + k) * stride];
        }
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
            gp += g48 * pp + (2.0f * g49) * mix + g50 * qq;
            gq += g49 * pp + (2.0f * g50) * mix + g51 * qq;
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
                #pragma unroll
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
    const int safe = (i < N) ? i : base;
    const gvec4* red4 = reinterpret_cast<const gvec4*>(red);
    const fvec4 rm = red4[int64_t(safe) * 12 + ch];
    const float rs = reinterpret_cast<const gfloat*>(red4 + int64_t(safe) * 12 + 8)[ch] * inv0;
    const float gs = g0 * inv0;
    float proj = 0.0f;
    fvec4 ga;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const fvec4 w = row_w.matrix_row(ch, k);
        float dm = fmaf(vt_grad[3], w[3], fmaf(vt_grad[2], w[2], fmaf(vt_grad[1], w[1], vt_grad[0] * w[0])));
        proj = fmaf(dm, rm[k] * invp, proj);
        ga[k] = dm * invp;
    }
    const float gd0 = fmaf(-sum_8(g0 * rs, 0xffffffffu), inv0, g60) * (0.5f * inv0);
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

} // namespace k2ro

#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 1
extern "C" __global__ __launch_bounds__(64) void v12_k2_s1_robwdv2_64t_e0(K2_P1_ARGS) {
    k2ro::s1_robwdv2<2>(K2_P1_PASS);
}
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 2
FUSED(v12_g06l_k12_p2_edge16_robwdv2_e0, 128, k2ro::o8_wsk_2p_g06l)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 3
FUSED(v12_k12_o4_wsk4_edge16_c128_a08m_ro2_e0, 128, k2ro::o4_wsk_pad96_anro<2, 128, false, 7, true, false>)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 4
FUSED(v12_k12_o4_wsk4_edge16_c128_typed_t2_ro2_e0, 128, k2ro::o4_wsk_pad96_anro<2, 128, true, 7, true, false>)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 5
FUSED(v12_k12_o4_wsk4_edge16_c160_a01m_ro2_e0, 128, k2ro::o4_wsk_pad96_anro<3, 160, false>)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 6
FUSED(v12_k12_o4_wsk4_edge16_c160_typed_a01m_ro2_e0, 128, k2ro::o4_wsk_pad96_anro<3, 160, true>)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 7
FUSED(v12_k12_o4_wsk4_edge16_c192_a01m_ro2_e0, 128, k2ro::o4_wsk_pad96_anro<3, 192, false>)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 8
FUSED(v12_k12_o4_wsk4_edge16_c192_typed_a01m_ro2_e0, 128, k2ro::o4_wsk_pad96_anro<3, 192, true>)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 9
FUSED(v12_k12_owner_ns6_s32_robwdv2_edge16_e0, 128, k2ro::g06m_o2_wsk_9b)
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 10
extern "C" __global__ __launch_bounds__(128) void v12_k2_s1_3k_ro_fwd_save(S1_3K_ROFWD_ARGS) {
    k2ro::s1_3k_ro_fwd_save(S1_3K_ROFWD_PASS);
}
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 11
extern "C" __global__ __launch_bounds__(64, 24) void v12_k2_s1_3k_fit_q6_64t(S1_3K_FIT_ARGS) {
    k2ro::s1_3k_fit_dual_r80<2>(S1_3K_FIT_PASS);
}
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 12
extern "C" __global__ __launch_bounds__(128) void v12_k2_s1_3k_ro_bwd_load(S1_3K_ROBWD_ARGS) {
    k2ro::s1_3k_ro_bwd_load(S1_3K_ROBWD_PASS);
}
#endif
#if !defined(DPA4C_G13_UNIT) || DPA4C_G13_UNIT == 13
extern "C" __global__ __launch_bounds__(128) void v12_k2_s1_3k_fit_q6_128t(S1_3K_FIT_ARGS) {
    k2ro::s1_3k_fit_kout_128t<4>(S1_3K_FIT_PASS);
}
#endif
