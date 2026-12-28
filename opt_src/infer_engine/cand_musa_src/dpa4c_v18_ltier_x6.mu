// :v18 Production L-tier Unified Engine (fp16x6 48w nored SQMMA+TME + T<=2 Cubic / T==3 9KiB Packet + pure95 LSO + mail4v4).
// Certified on MTT S5000 (mp_31): A08-L ~260us (+24% vs :v17), A01-L ~285-291us (+19-21% vs :v17),
// priv=0B, zero banned MIR, 0-bit e0==e1 g_red and force parity across regular MD, audit_steps & short_nve.
//
// Units (compiled individually via -DV18_X6_UNIT=1..12):
//   1: v18_assign160_b1           (T=3 owner slot assign, orient_bit=1, MAIL_CAP=160, gated+clear)
//   2: v18_assign160_b2           (T<=2 owner slot assign, orient_bit=2, MAIL_CAP=160, gated+clear)
//   3: v18_k1_cub_rsq_t2          (T<=2 C<=160 <=12KiB Dense+NbrPipe K1, SPLINE_TAB cubic + am2_bin + rsqrt, 84r/48w)
//   4: v18_k1_pkt_rsq_t3          (T==3 C<=160 <=12KiB Dense+NbrPipe K1, hoisted 9KiB pkt9k + ilp2 + rsqrt, LSO=true, 82r/48w)
//   5: v18_s1_48w_nored_e0        (fp16x6 SQMMA+TME 48w nored vecro S1, SharedROWeights + LDG.B128/B64 + 0-shfl stash, e0, 76r/48w)
//   6: v18_s1_48w_nored_e1        (fp16x6 SQMMA+TME 48w nored vecro S1, EFV e1, 0-bit g_red parity vs e0, 85r/48w)
//   7: v18_k3_pure95_pkt_rsq_e0   (T==3 pure95 wscan K3, MAIL_CAP=160, mail4v4, 9KiB pkt + rsqrt, LSO=true, e0, 100r/40w)
//   8: v18_k3_pure95_pkt_rsq_e1   (T==3 pure95 wscan K3, FP64 partial_ev, 0-bit F parity vs e0, LSO=true)
//   9: v18_k4_baoab_mail4v4 + v18_k4_efv_mail4v4 (mail4v4 FP64 gather + BAOAB / 10-CTA FP64 E/V tree)
//  10: v18_k1_pkt_rsq_t3_c192     (T==3 C<=192 short_nve twin of Unit 4, identical hoisted pkt9k math, LSO=true, 48w)
//  11: v18_k3_pure95_cub_rsq_e0   (T<=2 pure95 wscan K3, SPLINE_TAB cubic + am2_bin + rsqrt + cross_dot, LSO=true, e0, 96r/40w)
//  12: v18_k3_pure95_cub_rsq_e1   (T<=2 pure95 wscan K3, FP64 partial_ev, 0-bit F parity vs e0, LSO=true, 117r/32w)

#ifndef V18_X6_UNIT
#error "dpa4c_v18_ltier_x6.mu requires -DV18_X6_UNIT=1..12"
#endif

// ============================================================================
// UNITS 5 & 6: S1 48-Warp NoRed SQMMA+TME (strict 3-slice x 6-term fp16x6 + FP32 accum)
// ============================================================================
#if V18_X6_UNIT == 5 || V18_X6_UNIT == 6

#define V7_GROUP 13
#define DPA4C_G13_UNIT 99
#include "dpa4c_v12_k2_v14.mu"
#include <musa.h>
using namespace k2ro;

namespace v18sq {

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

struct alignas(8) HalfPair { int hi, mid, lo; };
struct alignas(32) X6Acc { float f[8]; };
struct X6Diag { X6Acc hi, mid, lo; };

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
    #pragma clang fp contract(off)
    return fmaf(fmaf(lo, 0x1p-11f, mid), 0x1p-11f, hi);
}

SQD X6Acc x6finish(const X6Diag& d) {
    #pragma clang fp contract(off)
    X6Acc c;
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        c.f[r] = x6sum(d.hi.f[r], d.mid.f[r], d.lo.f[r]);
    return c;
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

SQD float sum_8(float x, unsigned mask) {
    x += __shfl_xor_sync(mask, x, 4);
    x += __shfl_xor_sync(mask, x, 2);
    x += __shfl_xor_sync(mask, x, 1);
    return x;
}

constexpr int COHORT = 2;
constexpr int SM     = 32;
constexpr int EDGE   = 64;
constexpr int AW     = 3456;
constexpr int PLANE  = 24 * SM * COHORT; // 1536

struct alignas(16) State {
    I4 w[AW];
    I2 a[3 * PLANE];
    double e[3 * COHORT][SM];
};
static_assert(__builtin_offsetof(State, a) == AW * 16);
static_assert(sizeof(State) == 93696);

struct Group {
    int t, q, r;
    __musa::async_barrier bar;
    SQD Group(int tid) : t(tid), q(tid / 256), r((tid % 128) / 8), bar(1) {}
};

SQD int readout_warp(int tid) {
    return ((tid / 128) & 1) * 8 + (tid / 256) * 4 + ((tid / 32) & 3);
}

SQD int slot(int i) {
    return i ^ ((((AW * 2 + i) >> 5) & 15) * 2);
}

SQD void stash(State& s, int row, int pair, F4 a) {
    HalfPair u = split2(a.x, a.y), v = split2(a.z, a.w);
    row += ((threadIdx.x >> 7) & 1) * SM;
    int pos = pair < 16 ? row * 16 + pair : SM * COHORT * 16 + row * 8 + pair - 16;
    static_assert((PLANE * 8) % 4096 == 0);
    I2* dest = s.a + slot(pos);
    dest[0]         = I2{u.hi, v.hi};
    dest[PLANE]     = I2{u.mid, v.mid};
    dest[2 * PLANE] = I2{u.lo, v.lo};
}

template<int W>
SQD int desc(const void* p) {
    int d;
    __musa_make_sqmma_desc_half(&d, (const short*)p, 2 * W, 1, 3);
    return d;
}

template<int W>
SQD X6Acc sq(int x, int y, X6Acc c) {
    X6Acc d;
    __musa_sqmma_m32n32_mma((int*)&d, &x, &y, (const int*)&c, 0, 1, 0, 0, 1, 0, W, 2);
    return d;
}

template<int J, int W>
SQD void madd(State& s, int q, X6Diag& d) {
    constexpr int stride = W * 4;
    const I2* x = s.a + (W == 64 ? 0 : SM * COHORT * 16) + ((threadIdx.x >> 7) & 1) * 8 * W;
    const I4* y = s.w + (W == 64 ? 0 : 768 * J) + q * stride * 3;
    int a = desc<W>(x), b = a + PLANE * 8, c = a + PLANE * 16;
    int u = desc<W>(y), v = u + stride * 16, w = u + stride * 32;
    d.mid = sq<W>(b, u, d.mid);
    d.lo  = sq<W>(c, u, d.lo);
    d.hi  = sq<W>(a, u, d.hi);
    d.lo  = sq<W>(b, v, d.lo);
    d.mid = sq<W>(a, v, d.mid);
    d.lo  = sq<W>(a, w, d.lo);
}

SQD void fetch(State& s, const GI4* weight, int start, Group& g) {
    constexpr int final_off = 36864 + 96 * EDGE;
    if (g.t < 32 && start <= final_off) {
        int words = (start == 0 || start == final_off ? 96 * EDGE : 9216) * 3 / 2;
        __musa::memcpy_async(g.bar, s.w, (const void*)weight, words, (start * 3) / 2, 4 * words);
    }
}

using V = F4[2];

template<int J>
SQD void dot(State& s, const GI4* weight, int start, int inner, Group& g, V& out) {
    X6Diag d = {};
    unsigned phase = g.bar.arrive();
    g.bar.wait(phase);
    if (J == 3 || g.q < J) {
        madd<J, 64>(s, g.q, d);
        if (inner == 3) madd<J, 32>(s, g.q, d);
        __musa_sqmma_wait();
    }
    __syncthreads_lm();
    fetch(s, weight, start + 1024 * inner * J, g);
    if (J == 3 || g.q < J) {
        X6Acc v = x6finish(d);
        out[0] = *(F4*)v.f;
        out[1] = *(F4*)(v.f + 4);
    }
}

DEVICE void ro_forward_vec(
    AzFront* t, fvec4 (&z)[2], fvec4 (&saved)[2], float& saved_f0,
    const SharedROWeights& row_w, const gfloat* red, float mean0, float meanp,
    int base, int atom_end, int N
) {
    #pragma clang fp contract(fast)
    const int l = threadIdx.x & 31, g = l >> 3, ch = l & 7;
    if (base >= atom_end) return;
    const int i = base + g;
    const gfloat* row = red + 48 * int64_t((i < atom_end && i < N) ? i : (base < N ? base : 0));

    float* v = t[g].s.transformed;
    float* pq = t[g].s.pq;
    float* f = t[g].f;
    {
        const fvec2 r401 = *reinterpret_cast<const gvec2*>(row + 40);
        float r40 = r401.x + 0.25f, r41 = r401.y + 0.25f;
        float inv0 = __musa_rsqrt_rn_f(r40), invp = __musa_rsqrt_rn_f(r41);
        float d0 = r40 * inv0, dp = r41 * invp;
        float f0v = row[32 + ch] * inv0;
        f[ch] = f0v;
        saved_f0 = f0v;
        if (ch == 0) {
            pq[6] = inv0; pq[7] = invp;
            pq[3] = pq[11] = pq[14] = pq[15] = 0.0f;
            f[60] = d0 - mean0; f[61] = dp - meanp; f[62] = f[63] = 0.0f;
        }
        const fvec4 row4 = reinterpret_cast<const gvec4*>(row)[ch];
        float m0 = row4.x * invp, m1 = row4.y * invp, m2 = row4.z * invp, m3 = row4.w * invp;
        float tv[4];
        const fvec4 a0 = row_w.matrix_row(ch, 0), a1r = row_w.matrix_row(ch, 1);
        const fvec4 a2r = row_w.matrix_row(ch, 2), a3 = row_w.matrix_row(ch, 3);
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            v[4 * ch + c] = tv[c] = fmaf(m3, a3[c], fmaf(m2, a2r[c], fmaf(m1, a1r[c], m0 * a0[c])));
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

DEVICE void ro_backward_vec(
    AzBackQ* t, const fvec4 (&saved)[2], float saved_f0,
    const SharedROWeights& row_w, gfloat* g_red, int base, int atom_end, int N
) {
    #pragma clang fp contract(fast)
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

template<bool FullE>
DEVICE void s1_48w_nored_core(
    const GI* __restrict__ types, const GF* __restrict__ b0, const GF* __restrict__ bias,
    const GI4* __restrict__ weight, const GF* __restrict__ scales,
    const GD* __restrict__ out_bias, GD* __restrict__ atom_e,
    const gfloat* __restrict__ a1, const gfloat* __restrict__ a2, const gfloat* __restrict__ wp2,
    const gfloat* __restrict__ red, gfloat* __restrict__ g_red,
    float fb3, float mean0, float meanp, int atom_off, int atom_end, int N, int T
) {
    #pragma clang fp contract(off)
    if constexpr (!FullE) { (void)out_bias; (void)atom_e; (void)fb3; }
    struct Forward {
        I4 initial[2304];
        AzFront fw[8 * COHORT][4];
    };
    struct Reverse {
        AzBackQ bw[8 * COHORT][4];
    };
    struct alignas(4096) Arena {
        union {
            Forward front;
            State fit;
            Reverse rb;
        };
        SharedROWeights ro_w;
    };
    static_assert(sizeof(Arena) == 94208);
    static_assert(__builtin_offsetof(Forward, fw) == 36864);
    __shared__ __align__(4096) Arena scratch;
    State& s = scratch.fit;

    const int team = (int(threadIdx.x) >> 7) & 1;
    Group g(threadIdx.x);
    if (g.t < 32) g.bar.init_arrival(24);
    fetch(s, weight, 0, g);
    if (g.t < 16) { scratch.ro_w.a1[g.t] = a1[g.t]; scratch.ro_w.a2[g.t] = a2[g.t]; }
    if (g.t < 8)  scratch.ro_w.wp2[g.t] = wp2[g.t];
    __syncthreads_lm();

    const int base = (int(blockIdx.x) * COHORT + team) * SM;
    const int q = g.q * 8 + (g.t & 7);
    const int w = readout_warp(g.t), lane = g.t & 31;
    const bool reader = g.q < 2;
    const int ro_base = atom_off + 4 * (8 * COHORT * int(blockIdx.x) + w);
    fvec4 features[2] = {}, saved[2] = {};
    float saved_f0 = 0.0f;
    if (reader) {
        ro_forward_vec(scratch.front.fw[w], features, saved, saved_f0,
                       scratch.ro_w, red, mean0, meanp, ro_base, atom_end, N);
    }
    if constexpr (sizeof(Forward) > __builtin_offsetof(State, a)) {
        __syncthreads_lm();
    }
    if (reader) {
        const bool odd = (lane & 1) != 0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            fvec4 fx = features[j];
            stash(s, 2 * (w & 7) + j + (odd ? 16 : 0), lane >> 1, F4{fx.x, fx.y, fx.z, fx.w});
            if (!j) __syncwarp(0xffffffffu);
        }
    }

    V seed = {}, prev = {}, d0 = {}, d1 = {};
    {
        int i0 = atom_off + base + 2 * g.r;
        int u = clamp_ty(types, i0, atom_end, T);
        int v = clamp_ty(types, i0 + 1, atom_end, T);
        seed[0] = bias4(b0 + u * 96, q * 4);
        seed[1] = bias4(b0 + v * 96, q * 4);
    }
    __syncthreads_lm();

    #pragma unroll 5
    for (int l = 0; l < 5; ++l) {
        V output;
        dot<3>(s, weight, l ? 9216 * l - 96 * (96 - EDGE) : 0, l ? 3 : 2, g, output);
        if (l == 2) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                output[1][i] = __shfl_sync(0xffffffffu, output[1][i], g.t & 31);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            F4 z = add4(output[j], seed[j]), next;
            if (l < 3) {
                F4 h, d, b = bias4(bias + 96 * l, 4 * q);
                silu_crosstanh(z, h, d);
                if (l < 2) {
                    #pragma unroll
                    for (int reg = 0; reg < 4; ++reg)
                        d[reg] = __shfl_sync(0xffffffffu, d[reg], g.t & 31);
                }
                seed[j] = b;
                if (l == 0) {
                    next = h; prev[j] = h; d0[j] = d;
                } else if (l == 1) {
                    next = add4(prev[j], h); prev[j] = next; d1[j] = d;
                } else {
                    if constexpr (FullE) {
                        #pragma clang fp contract(off)
                        F4 h2 = add4(prev[j], h);
                        double e = double(h2.x) * double(b.x) + double(h2.y) * double(b.y)
                                 + double(h2.z) * double(b.z) + double(h2.w) * double(b.w);
                        double total = sum8(e);
                        if (!(g.t & 7)) s.e[team * 3 + g.q][2 * g.r + (j & 1)] = total;
                    }
                    next = mul4(d, b);
                }
            } else {
                F4 gate = (l == 3) ? d1[j] : d0[j];
                next = mul4(z, gate);
                seed[j] = z;
            }
            stash(s, g.r + 16 * j, q, next);
            if (j == 0) __syncwarp(0xffffffffu);
        }
        __syncthreads_lm();
    }

    if constexpr (FullE) {
        #pragma clang fp contract(off)
        int local_tid = (g.t & 127) + g.q * 128;
        int a_idx = atom_off + base + local_tid;
        if (local_tid < SM && a_idx < atom_end && a_idx < N) {
            double total = 0.0;
            #pragma unroll 1
            for (int j = 0; j < 3; ++j) total += s.e[team * 3 + j][local_tid];
            atom_e[a_idx] = (total + double(fb3)) + out_bias[clamp_ty(types, a_idx, atom_end, T)];
        }
    }

    V out;
    dot<2>(s, weight, 36864 + 96 * EDGE, 3, g, out);
    if (q < 16) {
        F4 sc = bias4(scales, q * 4);
        F4 x = mul4(out[0], sc), y = mul4(out[1], sc);
        int ap = 16 * team + g.r;
        reinterpret_cast<fvec4*>(scratch.rb.bw[ap >> 1][(ap & 1) << 1].g)[q]       = fvec4{x.x, x.y, x.z, x.w};
        reinterpret_cast<fvec4*>(scratch.rb.bw[ap >> 1][((ap & 1) << 1) + 1].g)[q] = fvec4{y.x, y.y, y.z, y.w};
    }
    __syncthreads_lm();
    if (reader) {
        ro_backward_vec(scratch.rb.bw[w], saved, saved_f0,
                        scratch.ro_w, g_red, ro_base, atom_end, N);
    }
}

} // namespace v18sq

#define V18_S1_ARGS \
    const v18sq::GI* __restrict__ types, const v18sq::GF* __restrict__ b0, const v18sq::GF* __restrict__ bias, \
    const v18sq::GI4* __restrict__ weight, const v18sq::GF* __restrict__ scales, \
    const v18sq::GD* __restrict__ out_bias, v18sq::GD* __restrict__ atom_e, \
    const gfloat* __restrict__ a1, const gfloat* __restrict__ a2, const gfloat* __restrict__ wp2, \
    const gfloat* __restrict__ red, gfloat* __restrict__ g_red, \
    float fb3, float mean0, float meanp, int atom_off, int atom_end, int N, int T

#if V18_X6_UNIT == 5
extern "C" __global__ __launch_bounds__(768) void v18_s1_48w_nored_e0(V18_S1_ARGS) {
    v18sq::s1_48w_nored_core<false>(types, b0, bias, weight, scales, out_bias, atom_e,
                                    a1, a2, wp2, red, g_red, fb3, mean0, meanp, atom_off, atom_end, N, T);
}
#else
extern "C" __global__ __launch_bounds__(768) void v18_s1_48w_nored_e1(V18_S1_ARGS) {
    v18sq::s1_48w_nored_core<true>(types, b0, bias, weight, scales, out_bias, atom_e,
                                   a1, a2, wp2, red, g_red, fb3, mean0, meanp, atom_off, atom_end, N, T);
}
#endif

// ============================================================================
// UNITS 1..4, 7..12: assign160 + K1 (cub_t2 / pkt_t3) + K3 pure95 (pkt / cub) + K4 mail4v4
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

namespace v18l {

constexpr int V18_MAIL_CAP = 160;
constexpr int V18_NO_SLOT  = 255;
constexpr Word Marker  = 0x3c000000u;
constexpr Word Payload = 0x03ffffffu;
constexpr Word Empty   = 3u << 24;

// 4x4 tiled mailbox index (pitch = (n + 31) & ~31, buffer size = 160 * pitch fvec4s)
DEVICE unsigned mail4v4_idx(int atom, int slot, int pitch) {
    return ((unsigned(slot) & ~3u) * unsigned(pitch))
         + ((unsigned(atom) & ~3u) * 4u)
         + ((unsigned(slot) & 3u) * 4u)
         + (unsigned(atom) & 3u);
}

// 9 KiB radial packet (P = env * p, l1 pc_word mantissa decoder)
namespace pkt9k {
DEVICE int lookup(float r, float& s) {
    #pragma clang fp contract(off)
    float z = fminf(6.0f, fmaxf(r, 0.0f));
    bool fine = z < 1.5f;
    int row = int(z * (fine ? 1024.0f : 16.0f));
    if (!fine && row == 96) row = 95;
    s = fmaf(-float(row), fine ? 0x1p-10f : 0x1p-4f, z);
    return row + (fine ? 72 : -24);
}
DEVICE float word_d(float w) {
    unsigned a = unsigned(__float_as_int(w));
    return __int_as_float(int(0x4b000000u | (a >> 16))) - 8404992.0f;
}
DEVICE float word_e(float w) {
    unsigned b = unsigned(__float_as_int(w));
    return __int_as_float(int(0x4b000000u | (b & 65535u))) - 8421376.0f;
}
DEVICE float value(fvec4 q, int row, float s) {
    #pragma clang fp contract(off)
    float s2 = s * s;
    float es = row < 72 ? (s2 * s2) * 0x1p-8f : 0x1p-28f;
    float ds = s * (row < 72 ? 0x1p-7f : 8.0f);
    float d = word_d(q.w), e = word_e(q.w);
    return fmaf(e, es, fmaf(fmaf(fmaf(d, ds, q.z), s, q.y), s, q.x));
}
DEVICE float derivative(fvec4 q, int row, float s) {
    #pragma clang fp contract(off)
    float es = row < 72 ? ((4.0f * s) * (s * s)) * 0x1p-8f : 0.0f;
    float ds = (1.5f * s) * (row < 72 ? 0x1p-7f : 8.0f);
    float d = word_d(q.w), e = word_e(q.w);
    return fmaf(e, es, fmaf(fmaf(d, ds, q.z), 2.0f * s, q.y));
}

struct HoistBasis {
    int row;
    float s, es_v, ds_v;
};
DEVICE HoistBasis prep_val(float r) {
    float z = fminf(6.0f, fmaxf(r, 0.0f));
    bool fine = z < 1.5f;
    int row = int(z * (fine ? 1024.0f : 16.0f));
    if (!fine && row == 96) row = 95;
    float s = fmaf(-float(row), fine ? 0x1p-10f : 0x1p-4f, z);
    int bin = row + (fine ? 72 : -24);
    float s2 = s * s;
    bool hot = bin < 72;
    return {bin, s, hot ? (s2 * s2) * 0x1p-8f : 0x1p-28f, s * (hot ? 0x1p-7f : 8.0f)};
}
DEVICE float val_hoist(fvec4 q, const HoistBasis& pb) {
    float d = word_d(q.w), e = word_e(q.w);
    return fmaf(e, pb.es_v, fmaf(fmaf(fmaf(d, pb.ds_v, q.z), pb.s, q.y), pb.s, q.x));
}
} // namespace pkt9k

DEVICE int am2_bin(float r, float& s) {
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

// Paired SIMD v2f32 dot product
extern "C" __device__ fvec2 v18_fma2(fvec2, fvec2, fvec2) asm("llvm.fma.v2f32");
DEVICE fvec2 cross_dot(fvec4 g, const float* x, const float* dx) {
    #pragma clang fp contract(fast)
    fvec2 z = fvec2{x[3], dx[3]} * fvec2{g.w, g.w};
    z = v18_fma2(fvec2{g.z, g.z}, fvec2{x[2], dx[2]}, z);
    z = v18_fma2(fvec2{g.y, g.y}, fvec2{x[1], dx[1]}, z);
    return v18_fma2(fvec2{g.x, g.x}, fvec2{x[0], dx[0]}, z);
}

// =========================================================================
// UNITS 1 & 2: assign160_b1 / assign160_b2 (exact gated RebuildStatus ABI)
// =========================================================================
#if V18_X6_UNIT == 1 || V18_X6_UNIT == 2
template<int OrientBit>
DEVICE void assign160_core(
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
        int slot = V18_NO_SLOT;
        Word raw = Word(nbr[row + k]);
        int j = int(raw >> 10), sid = int(raw & 1023u);
        bool bad = j >= 16384 || j >= n || i == j || sid >= 32 || sid >= ns || Word(ntypes) > 4u;
        int tj = bad ? 0 : type[j];
        if (bad || Word(tj) >= Word(ntypes)) {
            slot_error(status, gated, 1);
            raw = 0; tj = 0;
        } else if ((i < j) ^ ((((i ^ j) >> OrientBit) & 1) != 0)) {
            slot = atomicAdd(in_cnt + j, 1);
            if (Word(slot) >= Word(V18_MAIL_CAP)) {
                slot_error(status, gated, 2);
                slot = V18_NO_SLOT;
            }
        }
        nbr_slot[row + k] = int((Word(slot) << 24) | (Word(tj) << 5) | raw);
    }
}
#endif

// =========================================================================
// UNITS 3, 4 & 10: K1 ILP2 Dense+NbrPipe (T<=2 cubic C<=160, T==3 pkt C<=160/192)
// =========================================================================
#if V18_X6_UNIT == 3 || V18_X6_UNIT == 4 || V18_X6_UNIT == 10
DEVICE void add10_k1(lowreg::Angular& acc, float h, float a, float f, float cp, float gp) {
    float hp = __shfl_xor_sync(0xffffffffu, h, 1);
    acc.a = fmaf(h, a, fmaf(hp, cp, acc.a));
    acc.b = fmaf(h, f, fmaf(hp, gp, acc.b));
}

DEVICE fvec4 accum_pkt_ilp2(const gvec4* tab, const pkt9k::HoistBasis& pb, float e,
                            const fvec4* sc_eo, const fvec4* sh_eo, int stride, fvec4& lo, fvec4& hi) {
    const gvec4* sp = tab + 8 * pb.row;
    float b0, b1, b2, b3;
    {
        fvec4 sc = sc_eo[0], sh = sh_eo[0];
        fvec4 q0 = sp[0], q2 = sp[2];
        float a0 = fmaf(pkt9k::val_hoist(q0, pb), sc.x, e * sh.x);
        float a2 = fmaf(pkt9k::val_hoist(q2, pb), sc.y, e * sh.y);
        lo.x += a0; lo.z += a2; b0 = a0 * e; b2 = a2 * e;
        fvec4 q4 = sp[4], q6 = sp[6];
        float a4 = fmaf(pkt9k::val_hoist(q4, pb), sc.z, e * sh.z);
        float a6 = fmaf(pkt9k::val_hoist(q6, pb), sc.w, e * sh.w);
        hi.x += a4; hi.z += a6;
    }
    {
        fvec4 sc = sc_eo[stride], sh = sh_eo[stride];
        fvec4 q1 = sp[1], q3 = sp[3];
        float a1 = fmaf(pkt9k::val_hoist(q1, pb), sc.x, e * sh.x);
        float a3 = fmaf(pkt9k::val_hoist(q3, pb), sc.y, e * sh.y);
        lo.y += a1; lo.w += a3; b1 = a1 * e; b3 = a3 * e;
        fvec4 q5 = sp[5], q7 = sp[7];
        float a5 = fmaf(pkt9k::val_hoist(q5, pb), sc.z, e * sh.z);
        float a7 = fmaf(pkt9k::val_hoist(q7, pb), sc.w, e * sh.w);
        hi.y += a5; hi.w += a7;
    }
    return fvec4{b0, b1, b2, b3};
}

DEVICE fvec4 accum_cub_ilp2(const gvec4* spline, int bin, float s, float e,
                            const fvec4* sc_eo, const fvec4* sh_eo, int stride, fvec4& lo, fvec4& hi) {
    const gvec4* sp = spline + 8 * bin;
    float b0, b1, b2, b3;
    {
        fvec4 sc = sc_eo[0], sh = sh_eo[0];
        fvec4 q0 = sp[0], q2 = sp[2];
        float a0 = e * fmaf(lowreg::cubic(q0, s), sc.x, sh.x);
        float a2 = e * fmaf(lowreg::cubic(q2, s), sc.y, sh.y);
        lo.x += a0; lo.z += a2; b0 = a0 * e; b2 = a2 * e;
        fvec4 q4 = sp[4], q6 = sp[6];
        float a4 = e * fmaf(lowreg::cubic(q4, s), sc.z, sh.z);
        float a6 = e * fmaf(lowreg::cubic(q6, s), sc.w, sh.w);
        hi.x += a4; hi.z += a6;
    }
    {
        fvec4 sc = sc_eo[stride], sh = sh_eo[stride];
        fvec4 q1 = sp[1], q3 = sp[3];
        float a1 = e * fmaf(lowreg::cubic(q1, s), sc.x, sh.x);
        float a3 = e * fmaf(lowreg::cubic(q3, s), sc.y, sh.y);
        lo.y += a1; lo.w += a3; b1 = a1 * e; b3 = a3 * e;
        fvec4 q5 = sp[5], q7 = sp[7];
        float a5 = e * fmaf(lowreg::cubic(q5, s), sc.z, sh.z);
        float a7 = e * fmaf(lowreg::cubic(q7, s), sc.w, sh.w);
        hi.y += a5; hi.w += a7;
    }
    return fvec4{b0, b1, b2, b3};
}

template<int MaxT, int C>
struct alignas(16) K1TileEO {
    fvec4 edge[4][C];
    fvec4 sc4[4][MaxT][2];
    fvec4 sh4[4][MaxT][2];
};
static_assert(sizeof(K1TileEO<2, 160>) + 16 <= 12288);
static_assert(sizeof(K1TileEO<3, 160>) + 16 <= 12288);
static_assert(sizeof(K1TileEO<3, 192>) + 16 <= 16384);

template<int MaxT, int C, bool UsePkt>
DEVICE void k1_ilp2_rsq_core(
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
    __shared__ __align__(16) K1TileEO<MaxT, C> tile;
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
    int emitted = 0, staged = 0;
    Word raw_cur = (lane < count) ? Word(nbr[row + lane]) : 0u;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        #pragma clang fp contract(off)
        const int p = base + lane;
        Word raw = raw_cur;
        int p_nxt = p + 32;
        raw_cur = (p_nxt < count) ? Word(nbr[row + p_nxt]) : 0u;
        int j = (raw >> 10) & 16383, sid = raw & 31, tj = (raw >> 5) & 3;
        bool valid = p < count && j < n && sid < ns && tj < types;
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
        const int slot = raw >> 24;
        const Word tag = keep ? Word((tj << 24) | (j << 10) | slot) : Empty;
        fvec4 rec{vx, vy, vz, __int_as_float(Marker | tag)};
        Word mask = __ballot_sync(full, keep);
        if (keep) tile.edge[w][staged + __popc(mask & below)] = rec;
        staged += __popc(mask);
        bool send = keep && slot < V18_MAIL_CAP;
        Word owners = __ballot_sync(full, send);
        if (send) geom16[row + emitted + __popc(owners & below)] = rec;
        emitted += __popc(owners);
    }
    if (!lane && i < n) act_cnt[i] = emitted;
    __syncwarp(full);

    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0.0f, den2 = 0.0f;
    #pragma unroll 1
    for (int base = 0; base < staged; base += 32) {
        int p = base + lane;
        fvec4 rec = p < staged ? tile.edge[w][p] : fvec4{};
        Word tag = p < staged ? (Word(__float_as_int(rec.w)) & Payload) : Empty;
        int tj = tag >> 24;
        bool keep = tj < types;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        fvec4 b{};
        if (keep) {
            float dx = rec.x, dy = rec.y, dz = rec.z;
            float norm2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(norm2);
            float r = norm2 * inv;
            ux = dx * inv; uy = dy * inv; uz = dz * inv;
            float unused, e = radial(r, unused), e2 = e * e;
            den += e2;
            den2 = fmaf(e2, e2, den2);
            if constexpr (UsePkt) {
                pkt9k::HoistBasis pb = pkt9k::prep_val(r);
                b = accum_pkt_ilp2(tab, pb, e, tile.sc4[w][tj], tile.sh4[w][tj], stride, lo, hi);
            } else {
                float s;
                int bin = am2_bin(r, s);
                b = accum_cub_ilp2(tab, bin, s, e, tile.sc4[w][tj], tile.sh4[w][tj], stride, lo, hi);
            }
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
    float u = fold_pair_xor<8>(r0, r1, lane);
    float v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) out[48 * int64_t(i) + lane] = angular;
    sd += __shfl_xor_sync(full, sd, 16);
    if (i < n && lane < 16) out[48 * int64_t(i) + lane + 32] = lane < 10 ? sd : 0.0f;
}
#endif

// =========================================================================
// UNITS 7, 8, 11, 12: K3 pure95 (pkt9k for T==3, cubic for T<=2; e0/e1 0-bit identical F!)
// =========================================================================
#if V18_X6_UNIT == 7 || V18_X6_UNIT == 8 || V18_X6_UNIT == 11 || V18_X6_UNIT == 12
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

DEVICE void emit_cta(Moments& v, const gdouble* atom_e, gdouble* out, int n) {
    #pragma clang fp contract(off)
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int group = blockIdx.x * 4 + warp;
    int i = group * 4 + (lane & 3);
    double e = (lane >= 8 && lane < 12 && i < n) ? atom_e[i] : 0.0;
    e = edge::sum_lanes<4>(e);
    fold<16, 9>(v, 0, lane);
    double value = (lane == 9) ? e : (0.0 - v[0]);
    int idx = (lane == 9) ? 0 : (lane + 1);
    __shared__ __align__(16) double tree[46];
    int slot = warp * (9 + warp);
    if (lane < 10) tree[slot + idx] = value;
    __syncthreads_lm();
    int t = threadIdx.x;
    if (t < 10) {
        double sum = (tree[t] + tree[22 + t]) + (tree[10 + t] + tree[36 + t]);
        out[t * ((n + 15) / 16) + blockIdx.x] = sum;
    }
}
} // namespace ev_acc

template<bool UsePkt>
DEVICE Force<float> eval_k3_rsq(
    const float (*s_scale)[8], const float (*s_shift)[8],
    const fvec4* s_gi_v4, const gvec4* gj, const gvec4* TAB,
    fvec4 raw_pkt, int titj, int T_ACT, int stride
) {
    #pragma clang fp contract(fast)
    fvec4 js0 = gj[8];
    fvec4 js1 = gj[8 + stride];
    fvec2 jd  = *reinterpret_cast<const gvec2*>(gj + 8 + 2 * stride);
    fvec4 is1 = s_gi_v4[8 + stride];
    fvec2 id0 = *reinterpret_cast<const fvec2*>(s_gi_v4 + 8 + 2 * stride);

    float dx = raw_pkt.x, dy = raw_pkt.y, dz = raw_pkt.z;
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
    int bin = UsePkt ? pkt9k::lookup(r, s) : am2_bin(r, s);
    const gvec4* sp = TAB + 8 * bin;

    float ci = 0.0f, cj = 0.0f;
    {
        int ti = titj >> 2, tj = titj & 3;
        int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
        fvec4 sci = reinterpret_cast<const fvec4*>(s_scale[ij])[stride];
        fvec4 shi = reinterpret_cast<const fvec4*>(s_shift[ij])[stride];
        fvec4 scj = reinterpret_cast<const fvec4*>(s_scale[ji])[stride];
        fvec4 shj = reinterpret_cast<const fvec4*>(s_shift[ji])[stride];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[(4 + k) * stride];
            if constexpr (UsePkt) {
                float dp = pkt9k::derivative(qc, bin, s);
                ci = fmaf(is1[k], fmaf(dp, sci[k], de * shi[k]), ci);
                cj = fmaf(js1[k], fmaf(dp, scj[k], de * shj[k]), cj);
            } else {
                float dp = fmaf(fmaf(qc.w, 1.5f * s, qc.z), 2.0f * s, qc.y);
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float Ri = fmaf(p, sci[k], shi[k]), Rj = fmaf(p, scj[k], shj[k]);
                ci = fmaf(is1[k], fmaf(de, Ri, env * sci[k] * dp), ci);
                cj = fmaf(js1[k], fmaf(de, Rj, env * scj[k] * dp), cj);
            }
        }
    }
    float env2 = env * env;
    float density = fmaf(2.0f * env, id0.x + jd.x, (4.0f * (env2 * env)) * (id0.y + jd.y));

    asm volatile("" ::: "memory");
    float Bi[4], Bj[4], dBi[4], dBj[4];
    {
        int ti = titj >> 2, tj = titj & 3;
        int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
        fvec4 is0 = s_gi_v4[8];
        fvec4 sci = reinterpret_cast<const fvec4*>(s_scale[ij])[0];
        fvec4 shi = reinterpret_cast<const fvec4*>(s_shift[ij])[0];
        fvec4 scj = reinterpret_cast<const fvec4*>(s_scale[ji])[0];
        fvec4 shj = reinterpret_cast<const fvec4*>(s_shift[ji])[0];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            fvec4 qc = sp[c * stride];
            float si = sci[c], sj = scj[c];
            float Ai, Aj, dAi, dAj;
            if constexpr (UsePkt) {
                float dp = pkt9k::derivative(qc, bin, s);
                float p  = pkt9k::value(qc, bin, s);
                Ai  = fmaf(p, si, env * shi[c]);
                Aj  = fmaf(p, sj, env * shj[c]);
                dAi = fmaf(dp, si, de * shi[c]);
                dAj = fmaf(dp, sj, de * shj[c]);
            } else {
                float dp = fmaf(fmaf(qc.w, 1.5f * s, qc.z), 2.0f * s, qc.y);
                float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float Ri = fmaf(p, si, shi[c]), Rj = fmaf(p, sj, shj[c]);
                Ai  = env * Ri;
                Aj  = env * Rj;
                dAi = fmaf(de, Ri, env * si * dp);
                dAj = fmaf(de, Rj, env * sj * dp);
            }
            ci = fmaf(is0[c], dAi, ci);
            cj = fmaf(js0[c], dAj, cj);
            Bi[c]  = env * Ai;
            Bj[c]  = env * Aj;
            dBi[c] = fmaf(de, Ai, env * dAi);
            dBj[c] = fmaf(de, Aj, env * dAj);
        }
    }
    float gc = fmaf(density, de, ci + cj);

    asm volatile("" ::: "memory");
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    const float sq3 = 1.7320508075688772f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        if (l == 2 || l == 4 || (!UsePkt && l == 6)) asm volatile("" ::: "memory");
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l * stride];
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}

constexpr int PURE_QCAP = 1024;
struct alignas(16) PureTile160 {
    fvec4 gi[16][11];
    float scale[9][8];
    float shift[9][8];
    uint32_t key_x[PURE_QCAP];
    float fy[PURE_QCAP + 4], fz[PURE_QCAP];
    int start_s[16];
    int cnt_s[16];
};

template<bool EfV, bool UsePkt>
DEVICE void k3_pure95_core(
    const gint32* ATYPE, const gvec4* TAB,
    const gint32* ACT_CNT, const gfloat* SCALE8, const gfloat* SHIFT8,
    const gfloat* G_RED, const gvec4* geom16,
    double* local, gvec4* mail, int* err, int* packet,
    const gdouble* atom_e, gdouble* ev, int n, int t_act, int cap
) {
    constexpr unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * 16;
    const int epoch = packet[1] + 1;
    if (!(blockIdx.x | tid)) packet[0] = epoch;
    if (t_act < 1 || Word(t_act) > 3u || cap < 1 || Word(cap) > 256u || n < 1 || n > 16384) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    __shared__ __align__(16) PureTile160 tile;
    int total = 0;
    {
        if (tid < 8 * t_act * t_act) {
            tile.scale[tid >> 3][tid & 7] = SCALE8[tid];
            tile.shift[tid >> 3][tid & 7] = SHIFT8[tid];
        }
        const int l = tid & 31, w = tid >> 3, e0 = tid & 7;
        const int i = base + w;
        int cn = 0, ty = 0;
        if (l < 16 && base + l < n) {
            cn = ACT_CNT[base + l];
            ty = ATYPE[base + l];
            if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) {
                if (tid < 32) atomicOr(err, 1);
                cn = ty = 0;
            }
        }
        int sum = cn;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int u = __shfl_sync(FULL, sum, (l - d) & 31);
            if (l >= d) sum += u;
        }
        const int count = __shfl_sync(FULL, cn, w);
        const int ti    = __shfl_sync(FULL, ty, w);
        const int start = __shfl_sync(FULL, sum, w) - count;
        total = __shfl_sync(FULL, sum, 15);
        if (total > PURE_QCAP) {
            if (!tid) atomicOr(err, 8);
            return;
        }
        if (i < n) {
            const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
            #pragma unroll 1
            for (int k = e0; k < 11; k += 8) tile.gi[w][k] = g_in[k];
        }
        if (!e0) {
            tile.start_s[w] = start;
            tile.cnt_s[w] = count;
        }
        #pragma unroll 1
        for (int e = e0; e < count; e += 8) {
            tile.key_x[start + e] = Word(int64_t(i) * cap + e) | (Word(w) << 22) | (Word(ti) << 26);
        }
    }
    __syncthreads_lm();

    const int stride = 1 + (cap >> 16);
    const int pitch = (n + 31) & ~31;
    ev_acc::Moments vir = {};
    #pragma unroll 1
    for (int q = tid; q < total; q += 128) {
        unsigned k = tile.key_x[q];
        int c   = int((k >> 22) & 15u);
        int ti0 = int(k >> 26);
        int64_t off = int64_t(k & 0x3fffffu);
        fvec4 pkt = geom16[off];
        Word bits = Word(__float_as_int(pkt.w)), tag = bits & Payload;
        int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
        if ((bits & ~Payload) != Marker || j >= n || slot >= V18_MAIL_CAP || tj >= t_act) {
            atomicOr(err, 1);
            tile.key_x[q] = 0u; tile.fy[q] = 0.0f; tile.fz[q] = 0.0f;
            continue;
        }
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(j));
        auto f = eval_k3_rsq<UsePkt>(tile.scale, tile.shift, tile.gi[c], gj, TAB, pkt, (ti0 << 2) | tj, t_act, stride);
        tile.key_x[q] = unsigned(__float_as_int(f.x));
        tile.fy[q] = f.y;
        tile.fz[q] = f.z;
        mail[mail4v4_idx(j, slot, pitch)] = fvec4{-f.x, -f.y, -f.z, __int_as_float(epoch)};
        if constexpr (EfV) {
            ev_acc::update(vir, pkt, f);
        }
    }
    __syncthreads_lm();

    if constexpr (EfV) {
        ev_acc::emit_cta(vir, atom_e, ev, n);
    }

    {
        #pragma clang fp contract(off)
        const int w = tid >> 3, e0 = tid & 7;
        const int start = tile.start_s[w], count = tile.cnt_s[w];
        double ax = 0.0, ay = 0.0, az = 0.0;
        double bx = 0.0, by = 0.0, bz = 0.0;
        #pragma unroll 1
        for (int e = e0; e < count; e += 16) {
            int q = start + e;
            ax += double(__int_as_float(int(tile.key_x[q])));
            ay += double(tile.fy[q]); az += double(tile.fz[q]);
        }
        #pragma unroll 1
        for (int e = e0 + 8; e < count; e += 16) {
            int q = start + e;
            bx += double(__int_as_float(int(tile.key_x[q])));
            by += double(tile.fy[q]); bz += double(tile.fz[q]);
        }
        ax += bx; ay += by; az += bz;
        ax = edge::sum_lanes<8>(ax);
        ay = edge::sum_lanes<8>(ay);
        az = edge::sum_lanes<8>(az);
        const int i = base + w;
        if (!e0 && i < n) {
            const int64_t i64 = int64_t(i);
            local[3 * i64] = ax; local[3 * i64 + 1] = ay; local[3 * i64 + 2] = az;
        }
    }
}
#endif

// =========================================================================
// UNIT 9: K4 mail4v4 gather + BAOAB (regular MD) & 10-CTA FP64 E/V (EFV)
// =========================================================================
#if V18_X6_UNIT == 9
DEVICE double shfl64_xor(double v, int delta) {
    unsigned lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), delta);
    unsigned hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), delta);
    return __hiloint2double(hi, lo);
}

DEVICE Force<double> gather_mail4v4_fp64(
    int i, int lane, int atoms, int epoch,
    const double* __restrict__ local, const gvec4* __restrict__ mail,
    const int* __restrict__ in_cnt, int* __restrict__ flag
) {
    #pragma clang fp contract(off)
    const int p_n = (atoms + 31) & ~31;
    int cnt = (i < atoms) ? in_cnt[i] : 0;
    if (Word(cnt) > Word(V18_MAIL_CAP)) {
        if (!lane && flag) atomicMax(flag, 4);
        cnt = 0;
    }
    double gx = 0.0, gy = 0.0, gz = 0.0;
    int s = lane;
    #pragma unroll 1
    for (; s + 4 < cnt; s += 8) {
        fvec4 m0 = mail[mail4v4_idx(i, s, p_n)];
        fvec4 m1 = mail[mail4v4_idx(i, s + 4, p_n)];
        if (__float_as_int(m0.w) == epoch) { gx += double(m0.x); gy += double(m0.y); gz += double(m0.z); }
        if (__float_as_int(m1.w) == epoch) { gx += double(m1.x); gy += double(m1.y); gz += double(m1.z); }
    }
    if (s < cnt) {
        fvec4 m0 = mail[mail4v4_idx(i, s, p_n)];
        if (__float_as_int(m0.w) == epoch) { gx += double(m0.x); gy += double(m0.y); gz += double(m0.z); }
    }
    gx += shfl64_xor(gx, 2); gy += shfl64_xor(gy, 2); gz += shfl64_xor(gz, 2);
    gx += shfl64_xor(gx, 1); gy += shfl64_xor(gy, 1); gz += shfl64_xor(gz, 1);
    Force<double> f{};
    if (lane == 0 && i < atoms) {
        const int64_t i64 = int64_t(i);
        f.x = local[3 * i64]     + gx;
        f.y = local[3 * i64 + 1] + gy;
        f.z = local[3 * i64 + 2] + gz;
    }
    return f;
}
#endif

} // namespace v18l

// ============================================================================
// Entrypoints (Units 1..4, 7..12)
// ============================================================================
#if V18_X6_UNIT == 1
extern "C" __global__ __launch_bounds__(128) void v18_assign160_b1(
    const int* __restrict__ nbr, const int* __restrict__ cnt,
    int* __restrict__ nbr_slot, int* __restrict__ in_cnt,
    RebuildStatus* __restrict__ status, const int* __restrict__ type,
    int n, int cap, int ns, int ntypes
) {
    v18l::assign160_core<1>(nbr, cnt, nbr_slot, in_cnt, status, type, n, cap, ns, ntypes);
}
#elif V18_X6_UNIT == 2
extern "C" __global__ __launch_bounds__(128) void v18_assign160_b2(
    const int* __restrict__ nbr, const int* __restrict__ cnt,
    int* __restrict__ nbr_slot, int* __restrict__ in_cnt,
    RebuildStatus* __restrict__ status, const int* __restrict__ type,
    int n, int cap, int ns, int ntypes
) {
    v18l::assign160_core<2>(nbr, cnt, nbr_slot, in_cnt, status, type, n, cap, ns, ntypes);
}
#elif V18_X6_UNIT == 3
extern "C" __global__ __launch_bounds__(128) void v18_k1_cub_rsq_t2(
    const double* __restrict__ x, const int* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ tab,
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err,
    gvec4* __restrict__ geom16, int n, int types, int cap, int ns
) {
    v18l::k1_ilp2_rsq_core<2, 160, false>(
        x, type, nbr, cnt, shifts, sc, sh, tab, act_cnt, out, err, geom16, n, types, cap, ns);
}
#elif V18_X6_UNIT == 4
extern "C" __global__ __launch_bounds__(128) void v18_k1_pkt_rsq_t3(
    const double* __restrict__ x, const int* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ tab,
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err,
    gvec4* __restrict__ geom16, int n, int types, int cap, int ns
) {
    v18l::k1_ilp2_rsq_core<3, 160, true>(
        x, type, nbr, cnt, shifts, sc, sh, tab, act_cnt, out, err, geom16, n, types, cap, ns);
}
#elif V18_X6_UNIT == 10
extern "C" __global__ __launch_bounds__(128) void v18_k1_pkt_rsq_t3_c192(
    const double* __restrict__ x, const int* __restrict__ type,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ tab,
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err,
    gvec4* __restrict__ geom16, int n, int types, int cap, int ns
) {
    v18l::k1_ilp2_rsq_core<3, 192, true>(
        x, type, nbr, cnt, shifts, sc, sh, tab, act_cnt, out, err, geom16, n, types, cap, ns);
}
#elif V18_X6_UNIT == 7
extern "C" __global__ __launch_bounds__(128) void v18_k3_pure95_pkt_rsq_e0(
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ PKT_TAB,
    const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8,
    const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16,
    double* __restrict__ local, gvec4* __restrict__ mail, int* __restrict__ err, int* __restrict__ packet,
    const gdouble* __restrict__ atom_e, gdouble* __restrict__ ev, int n, int t_act, int cap
) {
    v18l::k3_pure95_core<false, true>(ATYPE, PKT_TAB, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16,
                                      local, mail, err, packet, atom_e, ev, n, t_act, cap);
}
#elif V18_X6_UNIT == 8
extern "C" __global__ __launch_bounds__(128) void v18_k3_pure95_pkt_rsq_e1(
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ PKT_TAB,
    const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8,
    const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16,
    double* __restrict__ local, gvec4* __restrict__ mail, int* __restrict__ err, int* __restrict__ packet,
    const gdouble* __restrict__ atom_e, gdouble* __restrict__ ev, int n, int t_act, int cap
) {
    v18l::k3_pure95_core<true, true>(ATYPE, PKT_TAB, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16,
                                     local, mail, err, packet, atom_e, ev, n, t_act, cap);
}
#elif V18_X6_UNIT == 11
extern "C" __global__ __launch_bounds__(128) void v18_k3_pure95_cub_rsq_e0(
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ TAB,
    const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8,
    const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16,
    double* __restrict__ local, gvec4* __restrict__ mail, int* __restrict__ err, int* __restrict__ packet,
    const gdouble* __restrict__ atom_e, gdouble* __restrict__ ev, int n, int t_act, int cap
) {
    v18l::k3_pure95_core<false, false>(ATYPE, TAB, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16,
                                       local, mail, err, packet, atom_e, ev, n, t_act, cap);
}
#elif V18_X6_UNIT == 12
extern "C" __global__ __launch_bounds__(128) void v18_k3_pure95_cub_rsq_e1(
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ TAB,
    const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8,
    const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16,
    double* __restrict__ local, gvec4* __restrict__ mail, int* __restrict__ err, int* __restrict__ packet,
    const gdouble* __restrict__ atom_e, gdouble* __restrict__ ev, int n, int t_act, int cap
) {
    v18l::k3_pure95_core<true, false>(ATYPE, TAB, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16,
                                      local, mail, err, packet, atom_e, ev, n, t_act, cap);
}
#elif V18_X6_UNIT == 9
extern "C" __global__ __launch_bounds__(256) void v18_k4_baoab_mail4v4(
    MD_STATE, double* __restrict__ force, MD_TAPE,
    const double* __restrict__ local, const gvec4* __restrict__ mail,
    const int* __restrict__ in_cnt, int* __restrict__ packet,
    MD_DIMS
) {
    #pragma clang fp contract(off)
    const int tid = threadIdx.x, lane = tid & 3;
    const int i = 64 * int(blockIdx.x) + (tid >> 2);
    const int epoch = packet[0];
    if (!(blockIdx.x | tid)) packet[1] = epoch;
    Force<double> f = v18l::gather_mail4v4_fp64(i, lane, n, epoch, local, mail, in_cnt, flag);
    int fl = 0;
    if (lane == 0 && i < n) {
        const int64_t i64 = int64_t(i);
        if (flags & (4 | 8)) {
            force[3 * i64]     = f.x;
            force[3 * i64 + 1] = f.y;
            force[3 * i64 + 2] = f.z;
            if (flags & 8) {
                fl = step2_final_inline(i, f, X, X_REF, V, MASS, INV_MASS, KE_ACCUM, PARAMS, flags);
                if (i == 0) atomicAdd(&rng_state[0], sub_step);
            }
        } else {
            fl = step21(i, f, MD_PASS);
        }
    }
    check_warp(fl, flag, flags);
}

extern "C" __global__ __launch_bounds__(256) void v18_k4_efv_mail4v4(
    const double* __restrict__ local, const gvec4* __restrict__ mail,
    const int* __restrict__ in_cnt, const gdouble* __restrict__ partial,
    gdouble* __restrict__ eout, gdouble* __restrict__ vout,
    double* __restrict__ force, int* __restrict__ packet, int* __restrict__ err,
    int atoms, int efv_flags
) {
    #pragma clang fp contract(off)
    const int rows = (efv_flags & 4) ? ((atoms + 7) / 8) : ((atoms + 15) / 16);
    const int tid = threadIdx.x;
    int bid = blockIdx.x;
    const int epoch = packet[0];
    if (!(bid | tid)) packet[1] = epoch;
    if ((efv_flags & 3) && bid < 10) {
        const int p = bid;
        const bool want = (p == 0) ? ((efv_flags & 1) != 0) : ((efv_flags & 2) != 0);
        if (!want) return;
        const gdouble* s = partial + int64_t(rows) * p;
        __shared__ __align__(16) double tree[256];
        double acc = 0.0;
        for (int i = tid; i < rows; i += 256) acc += s[i];
        tree[tid] = acc;
        __syncthreads_lm();
        if (tid < 32) {
            double a = tree[tid] + tree[tid + 128];
            double b = tree[tid + 32] + tree[tid + 160];
            double c = tree[tid + 64] + tree[tid + 192];
            double d = tree[tid + 96] + tree[tid + 224];
            double sum = (a + c) + (b + d);
            #pragma unroll
            for (int delta = 16; delta; delta >>= 1) sum += v18l::shfl64_xor(sum, delta);
            if (tid == 0) {
                if (!p) *eout = sum;
                else vout[p - 1] = sum;
            }
        }
        return;
    }
    if (efv_flags & 3) bid -= 10;
    const int lane = tid & 3;
    const int i = 64 * bid + (tid >> 2);
    Force<double> f = v18l::gather_mail4v4_fp64(i, lane, atoms, epoch, local, mail, in_cnt, err);
    if (lane == 0 && i < atoms) {
        const int64_t i64 = int64_t(i);
        force[3 * i64]     = f.x;
        force[3 * i64 + 1] = f.y;
        force[3 * i64 + 2] = f.z;
    }
}
#endif

#endif // V18_X6_UNIT
