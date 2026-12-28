// ABI 2710 Group 18: Certified :v19 S-Tier Breakthrough Kernels (mp_31, 5 units, 100% #158/#220/#832-compliant).
//
// Units (-DV19_STIER_UNIT=1..5):
//   A01-S (N=576, CAP<=160, T<=4, NS<=1024) — 3-slice x 6-term fp16x6 SQMMA 144KiB Dual-Init FULL 2-Buf (sq=66, ZERO mir_recolor #220):
//     1: v19_stier_a1s_sq48_cub_e0   (768T, 12a/CTA, LSO=true, fpc=fast, 142r, 147456B, sq=66, CompileNoE eflag=0)
//     2: v19_stier_a1s_sq48_cub_e1   (768T, 12a/CTA, LSO=true, fpc=fast, 142r, 147456B, sq=66, FP64 atom_e, dw_e0e1==0)
//   Directed K3 + 3-Lane BAOAB Backs (AY 96r, regular MD + directed_final):
//     3: v19_stier_k3_1te_2a128t_cub (128T, 2a/CTA, ce42 + v2f32, LSV=true, LSO=true, AY96, 1536B, A01-S Back)
//     4: v19_stier_k3_c4_w8_256t_cub (256T, 1a/CTA, built-in SPLINE_TAB, LSO=true, AY96, 1312B, A08-S & Test-B Back)
//   G06-S (N=144, CAP<=64, T<=4, NS<=1024) — Pure-FP32 768T Same-MUfunction Uber (5088B, 0 switch bubble, built-in SPLINE_TAB, AY 112r):
//     5: v19_stier_g6s_ub_fast8te    (768T, 3a/CTA, FrontB3Slim 0-extra-bar + 1-bar 8TE surg + Columns preload, LSO=true, AY112)

#ifndef V19_STIER_UNIT
#error "dpa4c_v19_stier.mu requires -DV19_STIER_UNIT=1..5"
#endif

// ============================================================================
// UNITS 1 & 2: A01-S Strict 3-Slice x 6-Term fp16x6 SQMMA 144 KiB Dual-Init 2-Buf
// ============================================================================
#if V19_STIER_UNIT == 1 || V19_STIER_UNIT == 2

#define V7_GROUP 13
#define DPA4C_G13_UNIT 99
#include "dpa4c_v12_k2_v14.mu"
#include <musa.h>
using namespace k2ro;

namespace v19st_sq {

#define V19SQD __device__ __forceinline__
using I2  = int __attribute__((ext_vector_type(2), aligned(8), may_alias));
using I4  = int __attribute__((ext_vector_type(4), aligned(16), may_alias));
using H2  = _Float16 __attribute__((ext_vector_type(2)));
using F2v = float __attribute__((ext_vector_type(2)));
using F4  = float __attribute__((ext_vector_type(4), aligned(16), may_alias));
using GI4 = I4 __attribute__((address_space(1)));
using GF  = float __attribute__((address_space(1)));
using GI  = int __attribute__((address_space(1)));
using GD  = double __attribute__((address_space(1)));

template<int V> struct IntTag { static constexpr int value = V; };
struct alignas(8) HalfPair { int hi, mid, lo; };
struct alignas(32) X6Acc { float f[8]; };
struct X6Diag { X6Acc hi, mid, lo; };

constexpr int AW_1B = 3584; // 57,344 B = 14 * 4096 B exact
static_assert((AW_1B * 16) % 4096 == 0);

V19SQD int cub_lookup(float r, float& s) {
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

V19SQD float env_only_b(float r) {
    #pragma clang fp contract(fast)
    float u = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float t = 1.0f - u, u2 = u * u;
    return (u2 * u2) * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
}

V19SQD void add10_b(lowreg::Angular& acc, float h, float a, float f, float cp, float gp) {
    #pragma clang fp contract(fast)
    float hp = __shfl_xor_sync(0xffffffffu, h, 1);
    acc.a = fmaf(h, a, fmaf(hp, cp, acc.a));
    acc.b = fmaf(h, f, fmaf(hp, gp, acc.b));
}

V19SQD fvec4 accum_rad_cub(const gvec4* tab, float r, float env,
                         const float* sc, const float* sh, fvec4& lo, fvec4& hi) {
    #pragma clang fp contract(fast)
    fvec4 b{};
    const fvec2* scale = reinterpret_cast<const fvec2*>(sc);
    const fvec2* shift = reinterpret_cast<const fvec2*>(sh);
    float sp;
    int bin = cub_lookup(r, sp);
    const gvec4* qbase = tab + 8 * bin;
    #pragma unroll 4
    for (int pair = 0; pair < 4; ++pair) {
        fvec4 q0 = qbase[2 * pair], q1 = qbase[2 * pair + 1];
        float p0 = fmaf(fmaf(fmaf(q0.w, sp, q0.z), sp, q0.y), sp, q0.x);
        float p1 = fmaf(fmaf(fmaf(q1.w, sp, q1.z), sp, q1.y), sp, q1.x);
        fvec2 m = scale[pair], v = shift[pair];
        float a = env * fmaf(p0, m.x, v.x);
        float d = env * fmaf(p1, m.y, v.y);
        if (pair == 0)      { lo.x += a; lo.y += d; b.x = a * env; b.y = d * env; }
        else if (pair == 1) { lo.z += a; lo.w += d; b.z = a * env; b.w = d * env; }
        else if (pair == 2) { hi.x += a; hi.y += d; }
        else                { hi.z += a; hi.w += d; }
    }
    return b;
}

V19SQD HalfPair split2(float x, float y) {
    #pragma clang fp contract(off)
    F2v v = F2v{x, y};
    H2 h = __builtin_convertvector(v, H2);
    F2v r = (v - __builtin_convertvector(h, F2v)) * 2048.f;
    H2 m = __builtin_convertvector(r, H2);
    F2v q = (r - __builtin_convertvector(m, F2v)) * 2048.f;
    H2 l = __builtin_convertvector(q, H2);
    return {__builtin_bit_cast(int, h), __builtin_bit_cast(int, m), __builtin_bit_cast(int, l)};
}

V19SQD float x6sum(float hi, float mid, float lo) {
    #pragma clang fp contract(off)
    return fmaf(fmaf(lo, 0x1p-11f, mid), 0x1p-11f, hi);
}
V19SQD F4 add4(F4 x, F4 y) { return {x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w}; }
V19SQD F4 mul4(F4 x, F4 y) { return {x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w}; }
V19SQD F4 bias4(const GF* b, int k) { return {b[k], b[k + 1], b[k + 2], b[k + 3]}; }
V19SQD int clamp_ty(const GI* t, int i, int n, int T) {
    if (i >= n) return 0;
    int v = t[i];
    return unsigned(v) < unsigned(T) ? v : 0;
}
V19SQD void silu4_tanh(F4 z, F4& h, F4& d) {
    #pragma clang fp contract(fast)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float s = fmaf(0.5f, __musa_tanh_f(0.5f * z[i]), 0.5f);
        h[i] = z[i] * s;
        d[i] = s * fmaf(z[i], 1.f - s, 1.f);
    }
}
V19SQD double sum8_f64(double x) {
    #pragma clang fp contract(off)
    #pragma unroll
    for (int step = 4; step > 0; step /= 2) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), step);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), step);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

template<int W> V19SQD int sq_desc(const void* p) { int d; __musa_make_sqmma_desc_half(&d, (const short*)p, W * 2, 1, 3); return d; }
template<int W> V19SQD X6Acc sq_mma32(int x, int y, X6Acc c) { X6Acc d; __musa_sqmma_m32n32_mma((int*)&d, &x, &y, (const int*)&c, 0, 1, 0, 0, 1, 0, W, 2); return d; }
V19SQD int sq_slot_aligned(int i) { return i ^ (((i >> 5) & 15) * 2); }

template<int LayerIdx>
V19SQD void fetch_layer(I4* dst_page, const GI4* weight, __musa::async_barrier& bar, int tid) {
    constexpr int start_w = (LayerIdx == 0) ? 0 : (9216 + (LayerIdx - 1) * 13824);
    constexpr int words   = (LayerIdx == 0 || LayerIdx == 5) ? 9216 : 13824;
    if (tid < 32) __musa::memcpy_async(bar, dst_page, (const void*)weight, words, start_w, 4 * words);
}

V19SQD void stash_sq_a(I2* s_a, int row, int pair, F4 a) {
    constexpr int PLANE = 1024;
    HalfPair u = split2(a.x, a.y), v = split2(a.z, a.w);
    int pos = pair < 16 ? row * 16 + pair : 32 * 16 + row * 8 + pair - 16;
    I2* dest = s_a + sq_slot_aligned(pos);
    dest[0] = I2{u.hi, v.hi}; dest[PLANE] = I2{u.mid, v.mid}; dest[2 * PLANE] = I2{u.lo, v.lo};
}

template<int W>
V19SQD void madd_sq_slot(const I2* s_a, const I4* w_slot, int q, X6Diag& d) {
    constexpr int PLANE = 1024, stride = W * 4;
    const I2* x = s_a + (W == 64 ? 0 : 32 * 16);
    const I4* y = w_slot + q * stride * 3;
    int a = sq_desc<W>(x), b = a + PLANE * 8, c = a + PLANE * 16;
    int u = sq_desc<W>(y), v = u + stride * 16, w = u + stride * 32;
    d.mid = sq_mma32<W>(b, u, d.mid);
    d.lo  = sq_mma32<W>(c, u, d.lo);
    d.hi  = sq_mma32<W>(a, u, d.hi);
    d.lo  = sq_mma32<W>(b, v, d.lo);
    d.mid = sq_mma32<W>(a, v, d.mid);
    d.lo  = sq_mma32<W>(a, w, d.lo);
}

struct alignas(16) LdsRO { float a1[16]; float a2[16]; float wp2[8]; };
struct alignas(16) RoSave1A { float transformed[32]; float pq[16]; float f0[8]; };
struct alignas(16) Back2W {
    float g[64];
    float u[3][8];
    float qdu[3][8];
    float qs[5][8];
    float c_gp[8];
    float c_gq[8];
    V19SQD void put(int ch, XYZ uv, XYZ qv) {
        u[0][ch] = uv.x; u[1][ch] = uv.y; u[2][ch] = uv.z;
        qdu[0][ch] = qv.x; qdu[1][ch] = qv.y; qdu[2][ch] = qv.z;
    }
};

struct alignas(16) SqState2B {
    static constexpr int PLANE = 1024;
    I4 w[2][AW_1B];   // 114,688 B = 28 * 4096 B (w[0] at 0, w[1] at 57,344)
    I2 a[3 * PLANE];  //  24,576 B =  6 * 4096 B (at 114,688 = 0 mod 4096!)
    double e[3][24];  //     576 B
};
static_assert(__builtin_offsetof(SqState2B, w) == 0);
static_assert(__builtin_offsetof(SqState2B, a) == 2 * AW_1B * 16);

// Shared 140 KiB Dual-Init FULL 2-BUF SQMMA 6-Layer FIT Core (1 sync/layer, 0 TME waits, sq == 66, dw_e0e1 == 0)
template<bool CompileNoE>
V19SQD void run_sqmma_2b_fit(
    SqState2B& fit, Back2W* bw, __musa::async_barrier& bar0, __musa::async_barrier& bar1,
    const GI* __restrict__ types, const uint64_t* __restrict__ D,
    const GI4* __restrict__ weight, const GF* __restrict__ bias, const GF* __restrict__ scales,
    float fb3, int cta_atom0, int na, int N, int T, int eflag, int tid
) {
    I2* s_a = fit.a;
    const bool sq_active = (tid < 384);
    const int gq = sq_active ? (tid / 128) : 0;
    const int gr = sq_active ? ((tid % 128) / 8) : 0;
    const int q  = sq_active ? (gq * 8 + (tid & 7)) : 0;
    const auto b0 = desc_ptr<const GF*>(D, DESC_B0_TYPE);
    F4 seed = sq_active ? bias4(b0 + clamp_ty(types, (gr < na) ? (cta_atom0 + gr) : 0, N, T) * 96, q * 4) : F4{};
    F4 prev = {}, d0 = {}, d1 = {};
    __syncthreads_lm();

    auto run_2b = [&](auto L_tag) {
        constexpr int L = decltype(L_tag)::value;
        X6Diag d = {};
        auto& b_cur = (L & 1) ? bar1 : bar0;
        I4* w_cur = fit.w[L & 1];
        if (sq_active) {
            unsigned phase = b_cur.arrive();
            b_cur.wait(phase);
            madd_sq_slot<64>(s_a, w_cur, gq, d);
            if constexpr (L > 0) madd_sq_slot<32>(s_a, w_cur + 768 * 3, gq, d);
            __musa_sqmma_wait();

            F4 out0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) out0[r] = x6sum(d.hi.f[r], d.mid.f[r], d.lo.f[r]);
            F4 z = add4(out0, seed), next;
            if constexpr (L < 3) {
                F4 h, dv, b = bias4(bias + 96 * L, 4 * q);
                silu4_tanh(z, h, dv);
                seed = b;
                if constexpr (L == 0) { next = h; prev = h; d0 = dv; }
                else if constexpr (L == 1) { next = add4(prev, h); prev = next; d1 = dv; }
                else {
                    if constexpr (!CompileNoE) {
                        if (eflag) {
                            #pragma clang fp contract(off)
                            F4 h2 = add4(prev, h);
                            double e = double(h2.x) * double(b.x) + double(h2.y) * double(b.y)
                                     + double(h2.z) * double(b.z) + double(h2.w) * double(b.w);
                            double total = sum8_f64(e);
                            if (!(tid & 7)) fit.e[gq][gr] = total;
                        }
                    }
                    next = mul4(dv, b);
                }
            } else {
                next = mul4(z, (L == 3) ? d1 : d0);
                seed = z;
            }
            if (gr < na) stash_sq_a(s_a, gr, q, next);
        }
        __syncthreads_lm();
        if constexpr (L <= 3) fetch_layer<L + 2>(w_cur, weight, b_cur, tid);
    };

    run_2b(IntTag<0>{});
    run_2b(IntTag<1>{});
    run_2b(IntTag<2>{});
    run_2b(IntTag<3>{});
    run_2b(IntTag<4>{});

    if constexpr (!CompileNoE) {
        if (eflag && tid < na) {
            #pragma clang fp contract(off)
            int a_idx = cta_atom0 + tid;
            const auto out_bias = desc_ptr<const GD*>(D, DESC_OUT_BIAS);
            const auto atom_e   = desc_ptr<GD*>(D, DESC_ATOM_E);
            atom_e[a_idx] = (fit.e[0][tid] + fit.e[1][tid] + fit.e[2][tid] + double(fb3))
                          + out_bias[clamp_ty(types, a_idx, N, T)];
        }
    }

    X6Diag d5 = {};
    if (sq_active) {
        unsigned phase5 = bar1.arrive();
        bar1.wait(phase5);
        if (gq < 2) {
            madd_sq_slot<64>(s_a, fit.w[1], gq, d5);
            madd_sq_slot<32>(s_a, fit.w[1] + 1536, gq, d5);
            __musa_sqmma_wait();
        }
    }
    __syncthreads_lm();
    if (sq_active && q < 16 && gr < na) {
        F4 out5;
        #pragma unroll
        for (int r = 0; r < 4; ++r) out5[r] = x6sum(d5.hi.f[r], d5.mid.f[r], d5.lo.f[r]);
        F4 vx = mul4(out5, bias4(scales, q * 4));
        reinterpret_cast<fvec4*>(bw[gr].g)[q] = fvec4{vx.x, vx.y, vx.z, vx.w};
    }
    __syncthreads_lm();
}

// Verbatim 2-warp/atom parallel RO_fwd + RO_bwd (from certified dpa4c_v19_stier.mu!)
V19SQD void ro_fwd_2w(
    AzFront& fw, RoSave1A& sv, const LdsRO& w,
    float r_lane, float r_sc, float mean0, float meanp,
    int half_id, int lane, bool active_atom
) {
    #pragma clang fp contract(fast)
    constexpr Word full = 0xffffffffu;
    float* f = fw.f;
    if (active_atom && half_id == 0) {
        float r40 = __shfl_sync(full, r_sc, 8) + 0.25f;
        float r41 = __shfl_sync(full, r_sc, 9) + 0.25f;
        float inv0 = __musa_rsqrt_rn_f(r40), invp = __musa_rsqrt_rn_f(r41);
        const int ch = lane >> 2, c = lane & 3, b4 = lane & ~3;
        float m_val = r_lane * invp;
        float m0 = __shfl_sync(full, m_val, b4 + 0), m1 = __shfl_sync(full, m_val, b4 + 1);
        float m2 = __shfl_sync(full, m_val, b4 + 2), m3 = __shfl_sync(full, m_val, b4 + 3);
        const float* am = (ch < 3) ? w.a1 : w.a2;
        sv.transformed[lane] = fmaf(m3, am[12 + c], fmaf(m2, am[8 + c], fmaf(m1, am[4 + c], m0 * am[c])));
        if (lane < 8) { float f0v = r_sc * inv0; f[lane] = f0v; sv.f0[lane] = f0v; }
        if (lane == 0) {
            sv.pq[6] = inv0; sv.pq[7] = invp;
            sv.pq[3] = sv.pq[11] = sv.pq[14] = sv.pq[15] = 0.0f;
            f[60] = r40 * inv0 - mean0; f[61] = r41 * invp - meanp; f[62] = f[63] = 0.0f;
        }
        __syncwarp(full);
        const float* v = sv.transformed;
        if (lane < 10) {
            int r = (lane >= 5) ? 1 : 0, comp = lane - 5 * r;
            const float* tv = v + 4 * (3 + comp);
            sv.pq[az_slot(r, comp)] = fmaf(tv[3], w.wp2[6 + r], fmaf(tv[2], w.wp2[4 + r], fmaf(tv[1], w.wp2[2 + r], tv[0] * w.wp2[r])));
        }
        __syncwarp(full);
        if (lane < 8) {
            int r = lane >> 2, b = lane & 3;
            XYZ u = q_times_v_ex(sv.pq + 8 * r, column(v, b));
            f[52 + lane] = dot3_ex(u, u);
            fw.s.transformed[lane]      = u.x;
            fw.s.transformed[8 + lane]  = u.y;
            fw.s.transformed[16 + lane] = u.z;
        } else if (lane < 12) {
            int c4 = lane - 8;
            f[48 + c4] = cubic_ex(sv.pq + (c4 >= 2 ? 8 : 0), sv.pq + (c4 >= 2 ? 0 : 8), c4 == 1 || c4 == 2);
        }
    }
    __syncthreads_lm();
    if (active_atom) {
        const float* v = sv.transformed;
        if (half_id == 0) {
            if (lane < 20) {
                int idx = lane >> 1, r = lane & 1, ca, cb;
                tri4_unpack(idx, ca, cb);
                int ub = 4 * r + cb;
                XYZ u{fw.s.transformed[ub], fw.s.transformed[8 + ub], fw.s.transformed[16 + ub]};
                f[28 + lane] = dot3_ex(column(v, ca), u) * ((ca == cb) ? c112 : c112_s2);
            }
        } else if (half_id == 1) {
            if (lane < 10) {
                int ca, cb; tri4_unpack(lane, ca, cb);
                f[8 + lane] = dot3_ex(column(v, ca), column(v, cb)) * ((ca == cb) ? 1.0f : rt2);
            } else if (lane < 20) {
                int ca, cb; tri4_unpack(lane - 10, ca, cb);
                float gram = 0.0f;
                #pragma unroll
                for (int lv = 3; lv < 8; ++lv) gram = fmaf(v[4 * lv + ca], v[4 * lv + cb], gram);
                f[18 + (lane - 10)] = gram * ((ca == cb) ? 1.0f : rt2);
            }
        }
    }
}

V19SQD void ro_bwd_2w(
    Back2W& tmp, const RoSave1A& sv, const LdsRO& w,
    const uint64_t* D, int atom, int half_id, int lane, bool my_atom
) {
    #pragma clang fp contract(fast)
    constexpr Word full = 0xffffffffu;
    const float* v = sv.transformed;
    const float* pq = sv.pq;
    float* g = tmp.g;
    if (my_atom) {
        if (half_id == 0) {
            if (lane < 8) {
                const int r = lane >> 2, c = lane & 3;
                XYZ vc = column(v, c);
                XYZ u = q_times_v_ex(pq + 8 * r, vc);
                float g52 = g[52 + lane];
                XYZ du{g52 * u.x, g52 * u.y, g52 * u.z};
                #pragma unroll
                for (int ka = 0; ka < 4; ++ka) {
                    if (ka <= c) {
                        float k = g[28 + 2 * tri4_pack_ordered(ka, c) + r];
                        du.x = fmaf(k, v[ka], du.x);
                        du.y = fmaf(k, v[4 + ka], du.y);
                        du.z = fmaf(k, v[8 + ka], du.z);
                    }
                }
                tmp.put(lane, u, q_times_v_ex(pq + 8 * r, du));
                tmp.qs[0][lane] = (du.x * vc.y + du.y * vc.x) * inv_s2;
                tmp.qs[1][lane] = (du.y * vc.z + du.z * vc.y) * inv_s2;
                tmp.qs[2][lane] = (-du.x * vc.x - du.y * vc.y + 2.0f * du.z * vc.z) * inv_s6;
                tmp.qs[3][lane] = (du.x * vc.z + du.z * vc.x) * inv_s2;
                tmp.qs[4][lane] = (du.x * vc.x - du.y * vc.y) * inv_s2;
            }
        } else if (half_id == 1) {
            if (lane < 5) {
                const int comp = lane;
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
                float g48 = g[48], g49 = g[49], g50 = g[50], g51 = g[51];
                tmp.c_gp[comp] = g48 * pp + (2.0f * g49) * mix + g50 * qq;
                tmp.c_gq[comp] = g49 * pp + (2.0f * g50) * mix + g51 * qq;
            }
        }
    }
    __syncthreads_lm();
    if (half_id == 0 && my_atom) {
        const float g60 = g[60], g61 = g[61];
        const int ch = lane >> 2, c = lane & 3, b4 = lane & ~3;
        const int base_g = (ch < 3) ? 8 : 18;
        float vt = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int lo_i = (c < k) ? c : k, hi_i = (c < k) ? k : c;
            vt = fmaf(g[base_g + tri4_pack_ordered(lo_i, hi_i)], v[4 * ch + k], vt);
        }
        if (ch >= 3) {
            const int comp = ch - 3;
            const float* q = tmp.qs[comp];
            float gp = tmp.c_gp[comp] + (q[0] + q[1] + q[2] + q[3]);
            float gq = tmp.c_gq[comp] + (q[4] + q[5] + q[6] + q[7]);
            vt = fmaf(gp, w.wp2[2 * c], fmaf(gq, w.wp2[2 * c + 1], vt));
        } else {
            const float* xv = tmp.u[ch];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b >= c) {
                    int k = 28 + 2 * tri4_pack_ordered(c, b);
                    vt = fmaf(g[k], xv[b], vt);
                    vt = fmaf(g[k + 1], xv[b + 4], vt);
                }
            }
            vt += tmp.qdu[ch][c] + tmp.qdu[ch][c + 4];
        }
        const float inv0 = pq[6], invp = pq[7];
        const float g0 = (lane < 8) ? g[lane] : 0.0f;
        const float gs = g0 * inv0;
        float s_pr = vt * v[lane];
        s_pr += __shfl_xor_sync(full, s_pr, 16);
        s_pr += __shfl_xor_sync(full, s_pr, 8);
        s_pr += __shfl_xor_sync(full, s_pr, 4);
        s_pr += __shfl_xor_sync(full, s_pr, 2);
        s_pr += __shfl_xor_sync(full, s_pr, 1);
        const float s_g0 = sum_8((lane < 8) ? (g0 * sv.f0[lane]) : 0.0f, full);
        float vt0 = __shfl_sync(full, vt, b4 + 0), vt1 = __shfl_sync(full, vt, b4 + 1);
        float vt2 = __shfl_sync(full, vt, b4 + 2), vt3 = __shfl_sync(full, vt, b4 + 3);
        const float* am = (ch < 3) ? w.a1 : w.a2;
        float ga_elem = fmaf(vt3, am[4 * c + 3], fmaf(vt2, am[4 * c + 2], fmaf(vt1, am[4 * c + 1], vt0 * am[4 * c]))) * invp;
        const float gd0 = fmaf(-s_g0, inv0, g60) * (0.5f * inv0);
        const float gdp = fmaf(-s_pr, invp, g61) * (0.5f * invp);
        __syncwarp(full);
        g[lane] = ga_elem;
        if (lane < 8) { g[32 + lane] = gs; g[40 + lane] = (lane == 0) ? gd0 : ((lane == 1) ? gdp : 0.0f); }
        __syncwarp(full);
        if (lane < 12) {
            reinterpret_cast<gvec4*>(desc_ptr<gfloat*>(D, DESC_G_RED))[int64_t(atom) * 12 + lane] = reinterpret_cast<const fvec4*>(g)[lane];
        }
    }
}

struct K1TwoW {
    float part[12][2][48];
    int counts[2][12][2];
    int c_init[12];
};
struct Forward12_2B {
    I4 reserved_w[2][AW_1B];
    union { AzFront fw[12]; K1TwoW k1w2; };
    double s_shf[32][3];
    float s_sc[16][8];
    float s_sh[16][8];
};
struct Reverse12 { Back2W bw[12]; };
struct alignas(4096) Arena12_2B {
    union { Forward12_2B front; SqState2B fit; Reverse12 rb; };
    RoSave1A ro_save[12];
    LdsRO ro_w;
};
static_assert(sizeof(Arena12_2B) <= 147456);

template<bool CompileNoE, bool NoInnerBar>
V19SQD void a1s_sq48_2b_core(
    Arena12_2B& scratch,
    const double* __restrict__ x_pos, const GI* __restrict__ types,
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts,
    const uint64_t* __restrict__ D, int* __restrict__ err, const gvec4* __restrict__ rad_tab,
    const GI4* __restrict__ weight, const GF* __restrict__ bias, const GF* __restrict__ scales,
    float fb3, float mean0, float meanp, int N, int T, int cap, int ns, int eflag
) {
    #pragma clang fp contract(off)
    constexpr int A_CTA = 12;
    const int tid = int(threadIdx.x);
    if (T < 1 || Word(T) > 4u || N < 1 || N > 16384 || ns < 1 || ns > 1024 || cap < 1 || (NoInnerBar && cap > 192)) {
        if (!tid && err) atomicMax(err, 1);
        return;
    }
    __musa::async_barrier bar0(1);
    __musa::async_barrier bar1(2);
    if (tid < 32) { bar0.init_arrival(12); bar1.init_arrival(12); }
    fetch_layer<0>(scratch.fit.w[0], weight, bar0, tid);
    fetch_layer<1>(scratch.fit.w[1], weight, bar1, tid);

    const auto sc  = desc_ptr<const gfloat*>(D, DESC_SCALE8);
    const auto sh  = desc_ptr<const gfloat*>(D, DESC_SHIFT8);
    const auto a1  = desc_ptr<const gfloat*>(D, DESC_A1);
    const auto a2  = desc_ptr<const gfloat*>(D, DESC_A2);
    const auto wp2 = desc_ptr<const gfloat*>(D, DESC_WP2);
    if (tid < 8 * T * T) {
        scratch.front.s_sc[tid >> 3][tid & 7] = sc[tid];
        scratch.front.s_sh[tid >> 3][tid & 7] = sh[tid];
    }
    if (tid < 16) { scratch.ro_w.a1[tid] = a1[tid]; scratch.ro_w.a2[tid] = a2[tid]; }
    if (tid < 8)  { scratch.ro_w.wp2[tid] = wp2[tid]; }
    const bool use_s_shf = (ns <= 32);
    if (use_s_shf && tid < 3 * ns) scratch.front.s_shf[tid / 3][tid % 3] = shifts[tid];

    const int warp = tid >> 5, lane = tid & 31;
    const int a = warp >> 1, half_id = warp & 1;
    const int cta_atom0 = int(blockIdx.x) * A_CTA;
    const int rem = N - cta_atom0;
    const int na = (rem > A_CTA) ? A_CTA : (rem > 0 ? rem : 0);
    const bool my_atom = (a < na);
    const int atom = cta_atom0 + a;
    const int safe = my_atom ? atom : 0;
    const int64_t row = int64_t(safe) * cap;
    int ti = my_atom ? int(types[safe]) : 0;
    int count = my_atom ? cnt[safe] : 0;
    if (my_atom && (Word(ti) >= Word(T) || Word(count) > Word(cap))) {
        if (!half_id && !lane && err) atomicMax(err, 1);
        ti = count = 0;
    }
    if constexpr (!NoInnerBar) {
        if (!half_id && !lane) scratch.front.k1w2.c_init[a] = my_atom ? count : 0;
    }
    __syncthreads_lm();

    const double xi = x_pos[3 * int64_t(safe) + 0];
    const double yi = x_pos[3 * int64_t(safe) + 1];
    const double zi = x_pos[3 * int64_t(safe) + 2];
    const auto geom16  = desc_ptr<gvec4*>(D, DESC_EDGE_DR);
    const auto act_cnt = desc_ptr<gint32*>(D, DESC_ACT_CNT);
    constexpr Word full = 0xffffffffu;
    const Word below = (1u << lane) - 1;
    lowreg::Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0.0f, den2 = 0.0f;

    if constexpr (!NoInnerBar) {
        int max_cnt = 0;
        #pragma unroll
        for (int k = 0; k < A_CTA; ++k) {
            int ck = scratch.front.k1w2.c_init[k];
            if (ck > max_cnt) max_cnt = ck;
        }
        int active_tot = 0, iter = 0;
        #pragma unroll 1
        for (int b0 = 0; b0 < max_cnt; b0 += 64, ++iter) {
            int p = b0 + 32 * half_id + lane;
            Word tag = (my_atom && p < count) ? Word(nbr[row + p]) : 0u;
            int j = int(tag >> 10), sid = int(tag & 1023u);
            bool valid = my_atom && (p < count) && (j < N) && (sid < ns);
            if (my_atom && p < count && !valid && err) atomicMax(err, 1);
            double vx64 = 0.0, vy64 = 0.0, vz64 = 0.0;
            {
                #pragma clang fp contract(off)
                if (valid) {
                    const int64_t j64 = int64_t(j);
                    double sx = use_s_shf ? scratch.front.s_shf[sid][0] : shifts[3 * sid + 0];
                    double sy = use_s_shf ? scratch.front.s_shf[sid][1] : shifts[3 * sid + 1];
                    double sz = use_s_shf ? scratch.front.s_shf[sid][2] : shifts[3 * sid + 2];
                    vx64 = (x_pos[3 * j64 + 0] - xi) + sx;
                    vy64 = (x_pos[3 * j64 + 1] - yi) + sy;
                    vz64 = (x_pos[3 * j64 + 2] - zi) + sz;
                }
            }
            float dx = float(vx64), dy = float(vy64), dz = float(vz64);
            float r2f = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            bool keep = valid && (r2f > 0.0f) && (r2f <= 36.0f);
            Word mask = __ballot_sync(full, keep);
            int loc = __popc(mask & below);
            const int cslot = iter & 1;
            if (!lane) scratch.front.k1w2.counts[cslot][a][half_id] = __popc(mask);
            float ux = 0.0f, uy = 0.0f, uz = 0.0f;
            fvec4 pkt{}, b{};
            if (keep) {
                int tj = int(types[j]);
                if (Word(tj) >= Word(T)) { if (err) atomicMax(err, 1); tj = 0; }
                int word = int(tag & 0xffffffu) | (tj << 24);
                pkt = fvec4{dx, dy, dz, __int_as_float(word)};
                if (!half_id) geom16[row + active_tot + loc] = pkt;
                {
                    #pragma clang fp contract(fast)
                    float norm2 = r2f + 1.0e-14f;
                    float inv = __musa_rsqrt_rn_f(norm2);
                    float r = norm2 * inv;
                    ux = dx * inv; uy = dy * inv; uz = dz * inv;
                    float e = env_only_b(r), e2 = e * e;
                    den += e2; den2 = fmaf(e2, e2, den2);
                    int pair_idx = ti * T + tj;
                    b = accum_rad_cub(rad_tab, r, e,
                                      scratch.front.s_sc[pair_idx], scratch.front.s_sh[pair_idx], lo, hi);
                }
            }
            if (mask) {
                #pragma clang fp contract(fast)
                bool odd = lane & 1;
                float aa = odd ? b.y : b.x, cc = odd ? b.x : b.y;
                float ff = odd ? b.w : b.z, gg = odd ? b.z : b.w;
                float cp = __shfl_xor_sync(full, cc, 1);
                float gp = __shfl_xor_sync(full, gg, 1);
                add10_b(h0, ux, aa, ff, cp, gp);
                add10_b(h1, uy, aa, ff, cp, gp);
                add10_b(h2, uz, aa, ff, cp, gp);
                add10_b(h3, harmonic_lane(3, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h4, harmonic_lane(4, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h5, harmonic_lane(5, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h6, harmonic_lane(6, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h7, harmonic_lane(7, ux, uy, uz), aa, ff, cp, gp);
            }
            __syncthreads_lm();
            int c_lo = scratch.front.k1w2.counts[cslot][a][0], c_hi = scratch.front.k1w2.counts[cslot][a][1];
            if (half_id && keep) geom16[row + active_tot + c_lo + loc] = pkt;
            active_tot += c_lo + c_hi;
        }
        if (!half_id && !lane && my_atom) act_cnt[atom] = active_tot;
    } else {
        int tot_mine = 0;
        fvec4 hp0{}, hp1{}, hp2{};
        int ho0 = 0, ho1 = 0, ho2 = 0;
        unsigned hi_keep = 0u;
        int p0 = 32 * half_id + lane;
        Word raw_cur = (my_atom && p0 < count) ? Word(nbr[row + p0]) : 0u;
        #pragma unroll 1
        for (int it = 0; it < 3; ++it) {
            int p = 64 * it + 32 * half_id + lane;
            if (64 * it + 32 * half_id >= count) break;
            Word tag = raw_cur;
            int p_nxt = p + 64;
            raw_cur = (my_atom && p_nxt < count) ? Word(nbr[row + p_nxt]) : 0u;
            int j = int(tag >> 10), sid = int(tag & 1023u);
            bool valid = my_atom && (p < count) && (j < N) && (sid < ns);
            if (my_atom && p < count && !valid && err) atomicMax(err, 1);
            double vx64 = 0.0, vy64 = 0.0, vz64 = 0.0;
            {
                #pragma clang fp contract(off)
                if (valid) {
                    const int64_t j64 = int64_t(j);
                    double sx = use_s_shf ? scratch.front.s_shf[sid][0] : shifts[3 * sid + 0];
                    double sy = use_s_shf ? scratch.front.s_shf[sid][1] : shifts[3 * sid + 1];
                    double sz = use_s_shf ? scratch.front.s_shf[sid][2] : shifts[3 * sid + 2];
                    vx64 = (x_pos[3 * j64 + 0] - xi) + sx;
                    vy64 = (x_pos[3 * j64 + 1] - yi) + sy;
                    vz64 = (x_pos[3 * j64 + 2] - zi) + sz;
                }
            }
            float dx = float(vx64), dy = float(vy64), dz = float(vz64);
            float r2f = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            bool keep = valid && (r2f > 0.0f) && (r2f <= 36.0f);
            Word mask = __ballot_sync(full, keep);
            int loc = __popc(mask & below);
            float ux = 0.0f, uy = 0.0f, uz = 0.0f;
            fvec4 b{};
            if (keep) {
                int tj = int(types[j]);
                if (Word(tj) >= Word(T)) { if (err) atomicMax(err, 1); tj = 0; }
                int word = int(tag & 0xffffffu) | (tj << 24);
                fvec4 pkt{dx, dy, dz, __int_as_float(word)};
                if (!half_id) {
                    geom16[row + tot_mine + loc] = pkt;
                } else {
                    int off = tot_mine + loc;
                    if (it == 0) { hp0 = pkt; ho0 = off; }
                    else if (it == 1) { hp1 = pkt; ho1 = off; }
                    else { hp2 = pkt; ho2 = off; }
                    hi_keep |= (1u << it);
                }
                {
                    #pragma clang fp contract(fast)
                    float norm2 = r2f + 1.0e-14f;
                    float inv = __musa_rsqrt_rn_f(norm2);
                    float r = norm2 * inv;
                    ux = dx * inv; uy = dy * inv; uz = dz * inv;
                    float e = env_only_b(r), e2 = e * e;
                    den += e2; den2 = fmaf(e2, e2, den2);
                    int pair_idx = ti * T + tj;
                    b = accum_rad_cub(rad_tab, r, e,
                                      scratch.front.s_sc[pair_idx], scratch.front.s_sh[pair_idx], lo, hi);
                }
            }
            tot_mine += __popc(mask);
            if (mask) {
                #pragma clang fp contract(fast)
                bool odd = lane & 1;
                float aa = odd ? b.y : b.x, cc = odd ? b.x : b.y;
                float ff = odd ? b.w : b.z, gg = odd ? b.z : b.w;
                float cp = __shfl_xor_sync(full, cc, 1);
                float gp = __shfl_xor_sync(full, gg, 1);
                add10_b(h0, ux, aa, ff, cp, gp);
                add10_b(h1, uy, aa, ff, cp, gp);
                add10_b(h2, uz, aa, ff, cp, gp);
                add10_b(h3, harmonic_lane(3, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h4, harmonic_lane(4, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h5, harmonic_lane(5, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h6, harmonic_lane(6, ux, uy, uz), aa, ff, cp, gp);
                add10_b(h7, harmonic_lane(7, ux, uy, uz), aa, ff, cp, gp);
            }
        }
        if (!half_id && !lane) scratch.front.k1w2.c_init[a] = tot_mine;
        // Flush part before sync
        {
            #pragma clang fp contract(fast)
            float sv_f = fold_pair_xor<4>(lowreg::scalar_fold(lo, lane), lowreg::scalar_fold(hi, lane), lane);
            float density = fold_pair_xor<1>(den, den2, lane);
            density += __shfl_xor_sync(full, density, 2);
            density += __shfl_xor_sync(full, density, 4);
            float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
            float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
            float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
            float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
            float u_f = fold_pair_xor<8>(r0, r1, lane), v_f = fold_pair_xor<8>(r2, r3, lane);
            float sd = fold_pair_xor<8>(sv_f, density, lane);
            scratch.front.k1w2.part[a][half_id][lane] = fold_pair_xor<16>(u_f, v_f, lane);
            sd += __shfl_xor_sync(full, sd, 16);
            if (lane < 10) scratch.front.k1w2.part[a][half_id][32 + lane] = sd;
        }
        __syncthreads_lm();
        if (half_id) {
            int base1 = scratch.front.k1w2.c_init[a];
            if (!lane && my_atom) act_cnt[atom] = base1 + tot_mine;
            if (hi_keep & 1u) geom16[row + base1 + ho0] = hp0;
            if (hi_keep & 2u) geom16[row + base1 + ho1] = hp1;
            if (hi_keep & 4u) geom16[row + base1 + ho2] = hp2;
        }
    }

    if constexpr (!NoInnerBar) {
        {
            #pragma clang fp contract(fast)
            float sv_f = fold_pair_xor<4>(lowreg::scalar_fold(lo, lane), lowreg::scalar_fold(hi, lane), lane);
            float density = fold_pair_xor<1>(den, den2, lane);
            density += __shfl_xor_sync(full, density, 2);
            density += __shfl_xor_sync(full, density, 4);
            float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
            float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
            float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
            float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
            float u_f = fold_pair_xor<8>(r0, r1, lane), v_f = fold_pair_xor<8>(r2, r3, lane);
            float sd = fold_pair_xor<8>(sv_f, density, lane);
            scratch.front.k1w2.part[a][half_id][lane] = fold_pair_xor<16>(u_f, v_f, lane);
            sd += __shfl_xor_sync(full, sd, 16);
            if (lane < 10) scratch.front.k1w2.part[a][half_id][32 + lane] = sd;
        }
        __syncthreads_lm();
    }

    float r_lane = 0.0f, r_sc = 0.0f;
    if (half_id == 0) {
        r_lane = scratch.front.k1w2.part[a][0][lane] + scratch.front.k1w2.part[a][1][lane];
        r_sc = (lane < 10) ? (scratch.front.k1w2.part[a][0][32 + lane] + scratch.front.k1w2.part[a][1][32 + lane]) : 0.0f;
    }
    __syncthreads_lm();
    ro_fwd_2w(scratch.front.fw[a], scratch.ro_save[a], scratch.ro_w, r_lane, r_sc, mean0, meanp, half_id, lane, true);
    __syncthreads_lm();
    fvec4 fx = (my_atom && lane < 8) ? reinterpret_cast<const fvec4*>(scratch.front.fw[a].f)[8 * half_id + lane] : fvec4{};
    __syncthreads_lm();

    I2* s_a = scratch.fit.a;
    if (lane < 8) stash_sq_a(s_a, a, 8 * half_id + lane, F4{fx.x, fx.y, fx.z, fx.w});
    if (tid < 20 * 16) {
        int row_z = 12 + (tid >> 4), col_z = tid & 15;
        I2* dst = s_a + sq_slot_aligned(row_z * 16 + col_z);
        dst[0] = I2{0, 0}; dst[1024] = I2{0, 0}; dst[2048] = I2{0, 0};
    } else if (tid < 20 * 16 + 32 * 8) {
        int p = tid - 20 * 16, row_z = p >> 3, col_z = p & 7;
        I2* dst = s_a + sq_slot_aligned(32 * 16 + row_z * 8 + col_z);
        dst[0] = I2{0, 0}; dst[1024] = I2{0, 0}; dst[2048] = I2{0, 0};
    }

    run_sqmma_2b_fit<CompileNoE>(scratch.fit, scratch.rb.bw, bar0, bar1, types, D, weight, bias, scales,
                                 fb3, cta_atom0, na, N, T, eflag, tid);
    ro_bwd_2w(scratch.rb.bw[a], scratch.ro_save[a], scratch.ro_w, D, atom, half_id, lane, my_atom);
}

} // namespace v19st_sq

#define V19_SQ_ARGS const double* __restrict__ x_pos, const v19st_sq::GI* __restrict__ types, \
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts, \
    const uint64_t* __restrict__ D, int* __restrict__ err, const gvec4* __restrict__ rad_tab, \
    const v19st_sq::GI4* __restrict__ weight, const v19st_sq::GF* __restrict__ bias, \
    const v19st_sq::GF* __restrict__ scales, \
    float fb3, float mean0, float meanp, int N, int T, int cap, int ns

#if V19_STIER_UNIT == 1
extern "C" __global__ __launch_bounds__(768) void v19_stier_a1s_sq48_cub_e0(V19_SQ_ARGS) {
    __shared__ v19st_sq::Arena12_2B scratch;
    v19st_sq::a1s_sq48_2b_core<true, false>(scratch, x_pos, types, nbr, cnt, shifts, D, err, rad_tab,
                                            weight, bias, scales, fb3, mean0, meanp, N, T, cap, ns, 0);
}
#else
extern "C" __global__ __launch_bounds__(768) void v19_stier_a1s_sq48_cub_e1(V19_SQ_ARGS) {
    __shared__ v19st_sq::Arena12_2B scratch;
    v19st_sq::a1s_sq48_2b_core<false, false>(scratch, x_pos, types, nbr, cnt, shifts, D, err, rad_tab,
                                             weight, bias, scales, fb3, mean0, meanp, N, T, cap, ns, 1);
}
#endif

// ============================================================================
// UNITS 3 & 4: Directed K3 + 3-Lane BAOAB Backs (AY 96r, regular MD + directed_final)
// ============================================================================
#elif V19_STIER_UNIT == 3 || V19_STIER_UNIT == 4

#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")
#include "v11_sm.inc"

extern "C" __device__ fvec2 v19k3_fma2(fvec2, fvec2, fvec2) asm("llvm.fma.v2f32");

#define V19_K3_CE42_ARGS const double* __restrict__ x, const int32_t* __restrict__ atype, \
    const gvec4* __restrict__ rad_tab, const uint64_t* __restrict__ desc, \
    double* __restrict__ force, double* __restrict__ x_out, const double* __restrict__ x_ref, \
    double* __restrict__ vel, const double* __restrict__ mass, const double* __restrict__ inv_mass, \
    const double* __restrict__ sqrt_invm, const int64_t* __restrict__ perm, \
    double* __restrict__ ke_accum, const double* __restrict__ params, \
    const int64_t* __restrict__ tape, int32_t* __restrict__ rng_state, int32_t* __restrict__ status, \
    int n, int t, int cap, int ns, int32_t sub_step, int32_t pitch, int32_t flags

#define V19_K3_ARGS const double* __restrict__ x, const int32_t* __restrict__ atype, \
    const double* __restrict__ shifts, const uint64_t* __restrict__ desc, \
    double* __restrict__ force, double* __restrict__ x_out, const double* __restrict__ x_ref, \
    double* __restrict__ vel, const double* __restrict__ mass, const double* __restrict__ inv_mass, \
    const double* __restrict__ sqrt_invm, const int64_t* __restrict__ perm, \
    double* __restrict__ ke_accum, const double* __restrict__ params, \
    const int64_t* __restrict__ tape, int32_t* __restrict__ rng_state, int32_t* __restrict__ status, \
    int n, int t, int cap, int ns, int32_t sub_step, int32_t pitch, int32_t flags

namespace v19st_k3 {

DEVICE fvec2 cross_dot_v2(fvec4 g, const float* x, const float* dx) {
    #pragma clang fp contract(fast)
    fvec2 z = fvec2{x[3], dx[3]} * fvec2{g.w, g.w};
    z = v19k3_fma2(fvec2{g.z, g.z}, fvec2{x[2], dx[2]}, z);
    z = v19k3_fma2(fvec2{g.y, g.y}, fvec2{x[1], dx[1]}, z);
    return v19k3_fma2(fvec2{g.x, g.x}, fvec2{x[0], dx[0]}, z);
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
DEVICE double sum32_f64(double x) {
    #pragma clang fp contract(off)
    x += shfl64_xor(x, 16); x += shfl64_xor(x, 8); x += shfl64_xor(x, 4); x += shfl64_xor(x, 2); x += shfl64_xor(x, 1);
    return x;
}
DEVICE int ce42_bin(float r, float& s) {
    #pragma clang fp contract(fast)
    float z = fminf(6.0f, fmaxf(r, 0.0f));
    bool fine = z < 0.75f;
    int row = int(z * (fine ? 512.0f : 64.0f));
    if (!fine && row == 384) row = 383;
    s = fmaf(-float(row), fine ? 0x1p-9f : 0x1p-6f, z);
    return row + (fine ? 336 : -48);
}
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
DEVICE const gvec4* s16_base(const gvec4* tab, int bin) {
    return tab + (8 * (bin & -16) + (bin & 15));
}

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
    const int64_t i64 = int64_t(i);
    const int pstride = 1 + (flags >> 16);
    if (!x_out) {
        const double fx = shfl64_idx(f_axis, 0), fy = shfl64_idx(f_axis, 1), fz = shfl64_idx(f_axis, 2);
        if (!lane) {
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
        const int64_t pitch64 = int64_t(pitch);
        const auto* z_ptr = reinterpret_cast<const gfloat*>(reinterpret_cast<uintptr_t>(tape))
                          + 3 * int64_t(sub_step) * pitch64 + i64;
        v2 = c1 * v1 + c2 * double(z_ptr[lane * pitch64]);
        const double pos = xi + params[1 * pstride] * (v1 + v2);
        vel[p] = v2; x_out[p] = pos;
        if (flags & 2) del = pos - x_ref[p];
    }
    if (flags & 1) {
        double ke_s = end * end;
        ke_s += shfl64_xor(ke_s, 1); ke_s += shfl64_xor(ke_s, 2);
        if (!lane) ke_accum[i64] = ke_accum[i64] + 0.5 * mass[i64] * ke_s;
    }
    if (flags & 2) {
        double d2 = del * del;
        d2 += shfl64_xor(d2, 1); d2 += shfl64_xor(d2, 2);
        unsigned bad_m = __ballot_sync(0xffffffffu, (lane < 3) && ((v2 - v2) != 0.0));
        if (!lane) {
            bool bad = (bad_m != 0u) || ((d2 - d2) != 0.0);
            int32_t fv = bad ? 3 : ((d2 >= params[6]) ? 2 : 0);
            if (fv > 0) atomicMax(status, fv);
        }
    }
}

DEVICE int am2_bin_k3(float r, float& s) { return am2_bin(r, s); }

#if V19_STIER_UNIT == 3
template<int APB, int NW_A>
DEVICE void k3_1te_ce42_nvf_core(V19_K3_CE42_ARGS) {
    (void)perm;
    constexpr int NT = APB * NW_A * 32;
    constexpr int E_STEP = NW_A * 32;
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31;
    const int la = w / NW_A, lw = w % NW_A, ltid = (lw << 5) + lane;
    const int i = int(blockIdx.x) * APB + la;
    __shared__ __align__(32) struct alignas(32) {
        fvec4 gi[APB][11];
        float sc[16][8], sh[16][8];
        double sums[APB][NW_A][4];
    } s;
    const auto G_RED = desc_ptr<const gfloat*>(desc, DESC_G_RED);
    const auto geom  = desc_ptr<const gvec4*>(desc, DESC_EDGE_DR);
    const auto scale = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    if (i < n && ltid < 11) s.gi[la][ltid] = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i))[ltid];
    for (int k = tid; k < 8 * t * t; k += NT) { s.sc[k >> 3][k & 7] = scale[k]; s.sh[k >> 3][k & 7] = shift[k]; }
    __syncthreads_lm();

    const int ti = (i < n) ? clamp_type(atype[i], t) : 0;
    int raw = (i < n) ? desc_ptr<const gint32*>(desc, DESC_ACT_CNT)[i] : 0;
    const int count = raw < 0 ? 0 : (raw > cap ? cap : raw);
    const fvec4* s_gi = s.gi[la];
    const float* scalar = reinterpret_cast<const float*>(s_gi + 8);
    const float gi40 = s_gi[10].x, gi41 = s_gi[10].y;
    const int stride = 1 + (t >> 16);
    double ax = 0.0, ay = 0.0, az = 0.0;

    #pragma unroll 1
    for (int e = ltid; e < count; e += E_STEP) {
        fvec4 pkt = geom[int64_t(i) * cap + e];
        Word tag = Word(__float_as_int(pkt.w));
        int j = (tag >> 10) & 16383, sid = tag & 1023, tj = tag >> 24;
        if (j >= n || sid >= ns) continue;
        if (tj >= t) tj = 0;
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(j));
        float fx, fy, fz;
        {
            #pragma clang fp contract(fast)
            float dx = pkt.x, dy = pkt.y, dz = pkt.z;
            float q_r = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(q_r);
            float r = q_r * inv;
            float ux = dx * inv, uy = dy * inv, uz = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
            float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;
            float s_sp = 0.0f; int bin = ce42_bin(r, s_sp);
            const gvec4* sp = s16_base(rad_tab, bin);
            const int ij = ti * t + tj, ji = tj * t + ti;

            fvec4 js1 = gj[9];
            float ci = 0.0f, cj = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = 4 + k;
                fvec4 qc = sp[16 * stride * c];
                float dp = fmaf(fmaf(3.0f * qc.w, s_sp, 2.0f * qc.z), s_sp, qc.y);
                ci = fmaf(scalar[c], fmaf(dp, s.sc[ij][c], de * s.sh[ij][c]), ci);
                cj = fmaf(js1[k],    fmaf(dp, s.sc[ji][c], de * s.sh[ji][c]), cj);
            }
            fvec2 jd = gj[10].xy;
            float env2 = env * env;
            float dens = fmaf(2.0f * env, gi40 + jd.x, (4.0f * (env2 * env)) * (gi41 + jd.y));

            asm volatile("" ::: "memory");
            fvec4 js0 = gj[8];
            float Bi[4], Bj[4], dBi[4], dBj[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                fvec4 qc = sp[16 * stride * c];
                float dp = fmaf(fmaf(3.0f * qc.w, s_sp, 2.0f * qc.z), s_sp, qc.y);
                float pv = fmaf(fmaf(fmaf(qc.w, s_sp, qc.z), s_sp, qc.y), s_sp, qc.x);
                float si = s.sc[ij][c], shi = s.sh[ij][c];
                float sj = s.sc[ji][c], shj = s.sh[ji][c];
                float Ai = fmaf(pv, si, env * shi), dAi = fmaf(dp, si, de * shi);
                float Aj = fmaf(pv, sj, env * shj), dAj = fmaf(dp, sj, de * shj);
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(js0[c],    dAj, cj);
                Bi[c] = env * Ai; dBi[c] = fmaf(de, Ai, env * dAi);
                Bj[c] = env * Aj; dBj[c] = fmaf(de, Aj, env * dAj);
            }
            float gc = fmaf(dens, de, ci + cj);
            asm volatile("" ::: "memory");
            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
                float h = harmonic_lane(l, ux, uy, uz);
                fvec2 ib = cross_dot_v2(s_gi[l], Bi, dBi);
                fvec2 jb = cross_dot_v2(gj[l],   Bj, dBj);
                float sgn = (l < 3) ? -1.0f : 1.0f;
                float cb = fmaf(sgn, jb.x, ib.x);
                float dl = fmaf(sgn, jb.y, ib.y);
                gc = fmaf(h, dl, gc);
                if (l == 0) gx = cb;
                else if (l == 1) gy = cb;
                else if (l == 2) gz = cb;
                else if (l == 3) { gx = fmaf(cb, sq3 * uy, gx); gy = fmaf(cb, sq3 * ux, gy); }
                else if (l == 4) { gy = fmaf(cb, sq3 * uz, gy); gz = fmaf(cb, sq3 * uy, gz); }
                else if (l == 5) { gx = fmaf(cb, -ux, gx);      gy = fmaf(cb, -uy, gy);      gz = fmaf(cb, 2.0f * uz, gz); }
                else if (l == 6) { gx = fmaf(cb, sq3 * uz, gx); gz = fmaf(cb, sq3 * ux, gz); }
                else             { gx = fmaf(cb, sq3 * ux, gx); gy = fmaf(cb, -sq3 * uy, gy); }
            }
            float dot = fmaf(gx, ux, fmaf(gy, uy, gz * uz));
            fx = fmaf(gc, ux, fmaf(-dot, ux, gx) * inv);
            fy = fmaf(gc, uy, fmaf(-dot, uy, gy) * inv);
            fz = fmaf(gc, uz, fmaf(-dot, uz, gz) * inv);
        }
        {
            #pragma clang fp contract(off)
            ax += double(fx); ay += double(fy); az += double(fz);
        }
    }
    ax = sum32_f64(ax); ay = sum32_f64(ay); az = sum32_f64(az);
    if constexpr (NW_A == 1) {
        if (i < n) {
            double f_axis = (lane == 0) ? ax : ((lane == 1) ? ay : ((lane == 2) ? az : 0.0));
            baoab_3lane(i, lane, f_axis, x, force, x_out, x_ref, vel, mass, inv_mass, sqrt_invm,
                        ke_accum, params, tape, rng_state, status, sub_step, pitch, flags);
        }
        return;
    }
    if (!lane) { s.sums[la][lw][0] = ax; s.sums[la][lw][1] = ay; s.sums[la][lw][2] = az; }
    __syncthreads_lm();
    if (lw == 0 && i < n) {
        asm volatile("" ::: "memory");
        double f_axis = 0.0;
        if (lane < 3) {
            #pragma clang fp contract(off)
            #pragma unroll
            for (int k = 0; k < NW_A; ++k) f_axis += s.sums[la][k][lane];
        }
        baoab_3lane(i, lane, f_axis, x, force, x_out, x_ref, vel, mass, inv_mass, sqrt_invm,
                    ke_accum, params, tape, rng_state, status, sub_step, pitch, flags);
    }
}
#else
DEVICE void k3_c4_w8_cub_core(V19_K3_ARGS) {
    (void)shifts; (void)perm;
    constexpr int W = 8;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane & 3;
    const int i = int(blockIdx.x);
    if (i >= n) return;
    __shared__ __align__(32) struct alignas(32) {
        double sums[W][4];
        float sc[16][8], sh[16][8];
    } s;
    const auto G_RED = desc_ptr<const gfloat*>(desc, DESC_G_RED);
    const auto TAB   = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto geom  = desc_ptr<const gvec4*>(desc, DESC_EDGE_DR);
    const auto scale = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const auto active = desc_ptr<const gint32*>(desc, DESC_ACT_CNT);
    if (tid < 8 * t * t) { s.sc[tid >> 3][tid & 7] = scale[tid]; s.sh[tid >> 3][tid & 7] = shift[tid]; }
    __syncthreads_lm();

    const gfloat* gi = G_RED + 48 * int64_t(i);
    const int ti = clamp_type(atype[i], t);
    int raw = active[i];
    const int count = raw < 0 ? 0 : (raw > cap ? cap : raw);
    const float gi40 = gi[40], gi41 = gi[41];
    double ax = 0.0;
    const int e0 = 8 * w + (lane >> 2);
    #pragma unroll 1
    for (int e = e0; e < count; e += 8 * W) {
        fvec4 pkt = geom[int64_t(i) * cap + e];
        Word tag = Word(__float_as_int(pkt.w));
        int j = (tag >> 10) & 16383, sid = tag & 1023, tj = tag >> 24;
        if (j >= n || sid >= ns) continue;
        if (tj >= t) tj = 0;
        const gfloat* gj = G_RED + 48 * int64_t(j);
        const int ij = ti * t + tj, ji = tj * t + ti;

        float d = (g == 0) ? pkt.x : ((g == 1) ? pkt.y : ((g == 2) ? pkt.z : 0.0f));
        float q_r = d * d;
        q_r += __shfl_xor_sync(0xffffffffu, q_r, 1);
        q_r += __shfl_xor_sync(0xffffffffu, q_r, 2);
        q_r += 1.0e-14f;
        float inv = __musa_rsqrt_rn_f(q_r);
        float r = q_r * inv;
        float u = d * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
        float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float s_sp;
        int bin = am2_bin_k3(r, s_sp);
        fvec4 q_lo = TAB[8 * bin + g], q_hi = TAB[8 * bin + 4 + g];
        float si_lo = s.sc[ij][g], sj_lo = s.sc[ji][g];
        float si_hi = s.sc[ij][4 + g], sj_hi = s.sc[ji][4 + g];
        float p_lo  = fmaf(fmaf(fmaf(q_lo.w, s_sp, q_lo.z), s_sp, q_lo.y), s_sp, q_lo.x);
        float dp_lo = fmaf(fmaf(3.0f * q_lo.w, s_sp, 2.0f * q_lo.z), s_sp, q_lo.y);
        float p_hi  = fmaf(fmaf(fmaf(q_hi.w, s_sp, q_hi.z), s_sp, q_hi.y), s_sp, q_hi.x);
        float dp_hi = fmaf(fmaf(3.0f * q_hi.w, s_sp, 2.0f * q_hi.z), s_sp, q_hi.y);
        float Ri = fmaf(p_lo, si_lo, s.sh[ij][g]), Rj = fmaf(p_lo, sj_lo, s.sh[ji][g]);
        float Ai = env * Ri, Aj = env * Rj;
        float dAi = fmaf(de, Ri, env * si_lo * dp_lo);
        float dAj = fmaf(de, Rj, env * sj_lo * dp_lo);
        float dAi_hi = fmaf(de, fmaf(p_hi, si_hi, s.sh[ij][4 + g]), env * si_hi * dp_hi);
        float dAj_hi = fmaf(de, fmaf(p_hi, sj_hi, s.sh[ji][4 + g]), env * sj_hi * dp_hi);

        float gc_part = fmaf(gi[32 + g], dAi, fmaf(gj[32 + g], dAj, fmaf(gi[36 + g], dAi_hi, gj[36 + g] * dAj_hi)));
        float Bi = env * Ai, Bj = env * Aj;
        float dBi = fmaf(de, Ai, env * dAi), dBj = fmaf(de, Aj, env * dAj);

        const int b4 = lane & ~3;
        float ux = __shfl_sync(0xffffffffu, u, b4 + 0);
        float uy = __shfl_sync(0xffffffffu, u, b4 + 1);
        float uz = __shfl_sync(0xffffffffu, u, b4 + 2);
        const float sq3 = 1.7320508075688772f;
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            if (l == 4) asm volatile("" ::: "memory");
            float gi_l = gi[4 * l + g], gj_l = gj[4 * l + g];
            float cb_p = (l < 3) ? (gi_l * Bi - gj_l * Bj) : (gi_l * Bi + gj_l * Bj);
            float dl_p = (l < 3) ? (gi_l * dBi - gj_l * dBj) : (gi_l * dBi + gj_l * dBj);
            float h = harmonic_lane(l, ux, uy, uz);
            gc_part = fmaf(h, dl_p, gc_part);
            if (l == 0) gx = cb_p;
            else if (l == 1) gy = cb_p;
            else if (l == 2) gz = cb_p;
            else if (l == 3) { gx = fmaf(cb_p, sq3 * uy, gx); gy = fmaf(cb_p, sq3 * ux, gy); }
            else if (l == 4) { gy = fmaf(cb_p, sq3 * uz, gy); gz = fmaf(cb_p, sq3 * uy, gz); }
            else if (l == 5) { gx = fmaf(cb_p, -ux, gx);      gy = fmaf(cb_p, -uy, gy);      gz = fmaf(cb_p, 2.0f * uz, gz); }
            else if (l == 6) { gx = fmaf(cb_p, sq3 * uz, gx); gz = fmaf(cb_p, sq3 * ux, gz); }
            else             { gx = fmaf(cb_p, sq3 * ux, gx); gy = fmaf(cb_p, -sq3 * uy, gy); }
        }
        float gx_t = gx + __shfl_xor_sync(0xffffffffu, gx, 1); gx_t += __shfl_xor_sync(0xffffffffu, gx_t, 2);
        float gy_t = gy + __shfl_xor_sync(0xffffffffu, gy, 1); gy_t += __shfl_xor_sync(0xffffffffu, gy_t, 2);
        float gz_t = gz + __shfl_xor_sync(0xffffffffu, gz, 1); gz_t += __shfl_xor_sync(0xffffffffu, gz_t, 2);
        float gc_t = gc_part + __shfl_xor_sync(0xffffffffu, gc_part, 1); gc_t += __shfl_xor_sync(0xffffffffu, gc_t, 2);

        float env2 = env * env;
        float dens = fmaf(2.0f * env, gi40 + gj[40], (4.0f * (env2 * env)) * (gi41 + gj[41]));
        float gc = fmaf(dens, de, gc_t);
        float dot = fmaf(gx_t, ux, fmaf(gy_t, uy, gz_t * uz));
        float g_axis = (g == 0) ? gx_t : ((g == 1) ? gy_t : ((g == 2) ? gz_t : 0.0f));
        float v = fmaf(-dot, u, g_axis);
        if (g < 3) {
            #pragma clang fp contract(off)
            ax += double(fmaf(gc, u, v * inv));
        }
    }
    if (8 * w < count) {
        #pragma clang fp contract(off)
        ax += shfl64_xor(ax, 4); ax += shfl64_xor(ax, 8); ax += shfl64_xor(ax, 16);
    }
    if (lane < 3) s.sums[w][lane] = ax;
    __syncthreads_lm();
    if (w != 0) return;
    asm volatile("" ::: "memory");
    double f_axis = 0.0;
    if (lane < 3) {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int k = 0; k < W; ++k) f_axis += s.sums[k][lane];
    }
    baoab_3lane(i, lane, f_axis, x, force, x_out, x_ref, vel, mass, inv_mass, sqrt_invm,
                ke_accum, params, tape, rng_state, status, sub_step, pitch, flags);
}
#endif

} // namespace v19st_k3

#if V19_STIER_UNIT == 3
extern "C" __global__ __launch_bounds__(128) void v19_stier_k3_1te_2a128t_cub(V19_K3_CE42_ARGS) {
    v19st_k3::k3_1te_ce42_nvf_core<2, 2>(x, atype, rad_tab, desc, force, x_out, x_ref, vel, mass, inv_mass,
                                         sqrt_invm, perm, ke_accum, params, tape, rng_state, status,
                                         n, t, cap, ns, sub_step, pitch, flags);
}
#else
extern "C" __global__ __launch_bounds__(256) void v19_stier_k3_c4_w8_256t_cub(V19_K3_ARGS) {
    v19st_k3::k3_c4_w8_cub_core(x, atype, shifts, desc, force, x_out, x_ref, vel, mass, inv_mass,
                                sqrt_invm, perm, ke_accum, params, tape, rng_state, status,
                                n, t, cap, ns, sub_step, pitch, flags);
}
#endif

// ============================================================================
// UNIT 5: G06-S Pure-FP32 768T Same-MUfunction Uber (FrontB3Slim + 1-bar 8TE surg, AY 112r)
// ============================================================================
#elif V19_STIER_UNIT == 5

#define V7_W19_READOUT 1
#define V7_NS12_STRIDED 1
#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")
#include "v11_sm.inc"

namespace v19st_ub {

typedef int32_t ivec4 __attribute__((ext_vector_type(4), aligned(16), may_alias));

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
DEVICE float env_only_fast(float r) {
    #pragma clang fp contract(fast)
    float u = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float t = 1.0f - u, u2 = u * u;
    return (u2 * u2) * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
}
DEVICE float feature_b0_scale(int col) {
    if (col < 8 || col >= 60) return 1.0f;
    if (col < 28) {
        int idx = (col < 18) ? (col - 8) : (col - 18);
        return (idx == 0 || idx == 4 || idx == 7 || idx == 9) ? 2.0f : rt2;
    }
    if (col < 48) {
        int idx = (col - 28) >> 1;
        return (idx == 0 || idx == 4 || idx == 7 || idx == 9) ? c112 : c112_s2;
    }
    if (col < 52) return (col == 48 || col == 51) ? 3.0f : rt3;
    return 2.0f;
}
DEVICE int f0_slot(int col) { return col ^ (((col >> 5) & 1) << 2); }

template<int D>
DEVICE float scatter_ord(float a, float b, int lane) {
    #pragma clang fp contract(fast)
    bool high = (lane & D) != 0;
    float peer = __shfl_xor_sync(0xffffffffu, high ? a : b, D);
    return high ? (peer + b) : (a + peer);
}

DEVICE XYZ q_row_aligned(const float* p, int axis) {
    #pragma clang fp contract(fast)
    fvec4 p03 = *reinterpret_cast<const fvec4*>(p);
    fvec2 p45 = *reinterpret_cast<const fvec2*>(p + 4);
    float xy = p03.x * inv_s2, yz = p03.y * inv_s2, xz = p45.x * inv_s2;
    float z2 = p03.z * inv_s6, x2y2 = p45.y * inv_s2;
    if (axis == 0) return { x2y2 - z2, xy, xz };
    if (axis == 1) return { xy, -x2y2 - z2, yz };
    return { xz, yz, 2.0f * z2 };
}

DEVICE void cubic_grad_lockstep(int lane, const float* pq, float& pp, float& mix, float& qq) {
    #pragma clang fp contract(fast)
    const int ch = lane & 7, base3 = (lane & ~7) + 3, comp = (ch >= 3) ? (ch - 3) : 0;
    const float p_own = pq[pq_slot(0, comp)], q_own = pq[pq_slot(1, comp)];
    int a0 = (comp == 0 || comp == 2) ? 0 : (comp == 1 ? 1 : (comp == 3 ? 3 : 4));
    int b0 = (comp == 2) ? 0 : 2;
    float w0 = (comp == 0 || comp == 4) ? (2.0f * c1) : (comp == 2 ? c1 : -c1);
    int a1 = (comp == 2) ? 4 : (comp == 3 ? 3 : 1);
    int b1 = (comp == 0) ? 3 : (comp == 4 ? 1 : 4);
    float w1 = (comp == 0 || comp == 3) ? (-2.0f * c2) : (comp == 1 ? (2.0f * c2) : (comp == 2 ? c1 : c2));
    int a2 = (comp == 2) ? 2 : (comp == 4 ? 3 : 0);
    int b2 = (comp == 1 || comp == 4) ? 3 : (comp == 2 ? 2 : (comp == 3 ? 1 : 0));
    float w2 = (comp == 0) ? 0.0f : ((comp == 1 || comp == 3) ? (-2.0f * c2) : (comp == 2 ? -c1 : -c2));
    auto sh_p = [&](int idx) { return __shfl_sync(0xffffffffu, p_own, base3 + idx); };
    auto sh_q = [&](int idx) { return __shfl_sync(0xffffffffu, q_own, base3 + idx); };
    pp = 0.0f; mix = 0.0f; qq = 0.0f;
    auto add_term = [&](int ia, int ib, float w) {
        float pa = sh_p(ia), pb = sh_p(ib), qa = sh_q(ia), qb = sh_q(ib);
        pp  = fmaf(w, pa * pb, pp);
        mix = fmaf(0.5f * w, fmaf(pa, qb, qa * pb), mix);
        qq  = fmaf(w, qa * qb, qq);
    };
    add_term(a0, b0, w0); add_term(a1, b1, w1); add_term(a2, b2, w2);
    float w2_extra = (comp == 2) ? (-0.5f * c1) : 0.0f;
    float p1s = sh_p(1), q1s = sh_q(1), p3s = sh_p(3), q3s = sh_q(3);
    pp  = fmaf(w2_extra, fmaf(p1s, p1s, p3s * p3s), pp);
    mix = fmaf(w2_extra, fmaf(p1s, q1s, p3s * q3s), mix);
    qq  = fmaf(w2_extra, fmaf(q1s, q1s, q3s * q3s), qq);
}

struct alignas(16) FastRoScratch {
    float du[3][8];
    float vt[32];
    float gpq[2][8];
    float q[2][8];
    float m0g[8];
};

DEVICE void fwd3_contract_fast(
    const float* a1, const float* a2, const float* wp2,
    float mean0, float meanp, int lane, int aw,
    Features<1> feat, float* m0, float* vt, float* pq, float* u, float angular, float scalar
) {
    #pragma clang fp contract(fast)
    if (aw == 0) {
        float d0 = __shfl_sync(0xffffffffu, scalar, 8) + 0.25f;
        float dp = __shfl_sync(0xffffffffu, scalar, 9) + 0.25f;
        float inv_d0 = __musa_rsqrt_rn_f(d0), inv_dp = __musa_rsqrt_rn_f(dp);
        float div0 = d0 * inv_d0, divp = dp * inv_dp;
        float unit = angular * inv_dp;
        if (lane < 8) {
            float m0_c = scalar * inv_d0;
            feat[f0_slot(lane)] = m0_c;
            m0[lane] = m0_c;
        } else if (lane == 8) {
            m0[8] = inv_d0; m0[9] = inv_dp;
            feat[f0_slot(60)] = div0 - mean0;
            feat[f0_slot(61)] = divp - meanp;
            feat[f0_slot(62)] = 0.0f;
            feat[f0_slot(63)] = 0.0f;
        }
        fvec4 av = *reinterpret_cast<const fvec4*>((lane < 12 ? a1 : a2) + 4 * (lane & 3));
        float x0 = __shfl_sync(0xffffffffu, unit, 0, 4);
        float x1 = __shfl_sync(0xffffffffu, unit, 1, 4);
        float x2 = __shfl_sync(0xffffffffu, unit, 2, 4);
        float x3 = __shfl_sync(0xffffffffu, unit, 3, 4);
        float projected = fmaf(x3, av.w, fmaf(x2, av.z, fmaf(x1, av.y, x0 * av.x)));
        vt[lane] = projected;
        if (lane >= 20 && lane < 24) m0[12 + (lane & 3)] = projected;
        if (lane >= 12 && !(lane & 2)) {
            const int component = (lane - 12) >> 2, axis = lane & 1;
            const fvec4 w = *reinterpret_cast<const fvec4*>(wp2 + 4 * axis);
            pq[pq_slot(axis, component)] = fmaf(x3, w.w, fmaf(x2, w.z, fmaf(x1, w.y, x0 * w.x)));
        }
    }
    __syncthreads_lm();
    if (aw == 0) {
        if (lane < 24) {
            int r = (lane >= 12) ? 1 : 0, rem = lane - r * 12;
            int axis = rem >> 2, c = rem & 3;
            XYZ qr = q_row_aligned(pq + r * PQ_STRIDE, axis);
            u[lane] = fmaf(qr.z, vt[8 + c], fmaf(qr.y, vt[4 + c], qr.x * vt[c]));
        }
        __syncwarp(0xffffffffu);
        if (lane < 20) {
            int pair_idx = lane >> 1, r = lane & 1, ca, cb;
            tri4_unpack(pair_idx, ca, cb);
            const float* ur = &u[r * 12];
            float dot = fmaf(vt[8 + ca], ur[8 + cb], fmaf(vt[4 + ca], ur[4 + cb], vt[ca] * ur[cb]));
            feat[f0_slot(28 + lane)] = dot * ((ca == cb) ? c112 : c112_s2);
        } else if (lane < 28) {
            int k = lane - 20, r = k >> 2, c = k & 3;
            const float* ur = &u[r * 12];
            float ux = ur[c], uy = ur[4 + c], uz = ur[8 + c];
            feat[f0_slot(52 + k)] = fmaf(ux, ux, fmaf(uy, uy, uz * uz));
        }
    } else if (aw == 1) {
        if (lane < 10) {
            int ca, cb; tri4_unpack(lane, ca, cb);
            float dot = fmaf(vt[8 + ca], vt[8 + cb], fmaf(vt[4 + ca], vt[4 + cb], vt[ca] * vt[cb]));
            feat[f0_slot(8 + lane)] = (ca == cb) ? dot : (dot * rt2);
        } else if (lane < 20) {
            int idx = lane - 10, ca, cb; tri4_unpack(idx, ca, cb);
            const float* tv = &vt[12];
            float dot = fmaf(tv[16 + ca], tv[16 + cb], fmaf(tv[12 + ca], tv[12 + cb],
                        fmaf(tv[8 + ca], tv[8 + cb], fmaf(tv[4 + ca], tv[4 + cb], tv[ca] * tv[cb]))));
            feat[f0_slot(18 + idx)] = (ca == cb) ? dot : (dot * rt2);
        }
    } else if (aw == 2 && lane >= 24 && lane < 28) {
        fvec4 p03 = *reinterpret_cast<const fvec4*>(pq);
        fvec2 p45 = *reinterpret_cast<const fvec2*>(pq + 4);
        fvec4 q03 = *reinterpret_cast<const fvec4*>(pq + 12);
        fvec2 q45 = *reinterpret_cast<const fvec2*>(pq + 16);
        float p0 = p03.x, p1 = p03.y, p2 = p03.z, p3 = p45.x, p4 = p45.y;
        float q0 = q03.x, q1 = q03.y, q2 = q03.z, q3 = q45.x, q4 = q45.y;
        float val = 0.0f;
        if (lane == 24) {
            val = c1 * (3.0f * (p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3)) * p2 - p2 * p2 * p2)
                + c2 * (3.0f * (p1 * p1 - p3 * p3) * p4 - 6.0f * p0 * p1 * p3);
        } else if (lane == 25) {
            val = (c1 * ((p0 * p0 + p4 * p4 - 0.5f * (p1 * p1 + p3 * p3)) * q2
                         + 2.0f * (p0 * q0 + p4 * q4 - 0.5f * (p1 * q1 + p3 * q3)) * p2 - p2 * p2 * q2)
                 + c2 * ((p1 * p1 - p3 * p3) * q4 + 2.0f * (p1 * q1 - p3 * q3) * p4
                         - 2.0f * (p0 * (p1 * q3 + p3 * q1) + q0 * p1 * p3))) * rt3;
        } else if (lane == 26) {
            val = (c1 * ((q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3)) * p2
                         + 2.0f * (q0 * p0 + q4 * p4 - 0.5f * (q1 * p1 + q3 * p3)) * q2 - q2 * q2 * p2)
                 + c2 * ((q1 * q1 - q3 * q3) * p4 + 2.0f * (q1 * p1 - q3 * p3) * q4
                         - 2.0f * (q0 * (q1 * p3 + q3 * p1) + p0 * q1 * q3))) * rt3;
        } else {
            val = c1 * (3.0f * (q0 * q0 + q4 * q4 - 0.5f * (q1 * q1 + q3 * q3)) * q2 - q2 * q2 * q2)
                + c2 * (3.0f * (q1 * q1 - q3 * q3) * q4 - 6.0f * q0 * q1 * q3);
        }
        feat[f0_slot(48 + (lane - 24))] = val;
    }
}

DEVICE void du_and_qgrad_prescaled_fast(int lane, Features<1> g, const float* v, const float* u_fwd,
                                        XYZ& du, float& gp, float& gq) {
    #pragma clang fp contract(fast)
    const int ch = lane & 7, r = ch >> 2, c = ch & 3;
    XYZ vc = { v[c], v[4 + c], v[8 + c] };
    XYZ u_vec = { u_fwd[12 * r + c], u_fwd[12 * r + 4 + c], u_fwd[12 * r + 8 + c] };
    float w_u = g[52 + ch];
    du = { w_u * u_vec.x, w_u * u_vec.y, w_u * u_vec.z };
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        if (a <= c) {
            float k = g[28 + 2 * tri4_pack_ordered(a, c) + r];
            du.x = fmaf(k, v[a], du.x);
            du.y = fmaf(k, v[4 + a], du.y);
            du.z = fmaf(k, v[8 + a], du.z);
        }
    }
    float qg0 = fmaf(du.x, vc.y, du.y * vc.x) * inv_s2;
    float qg1 = fmaf(du.y, vc.z, du.z * vc.y) * inv_s2;
    float qg2 = fmaf(2.0f * du.z, vc.z, -fmaf(du.x, vc.x, du.y * vc.y)) * inv_s6;
    float qg3 = fmaf(du.x, vc.z, du.z * vc.x) * inv_s2;
    float qg4 = fmaf(du.x, vc.x, -(du.y * vc.y)) * inv_s2;
    auto sum4 = [](float val) {
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        return val;
    };
    qg0 = sum4(qg0); qg1 = sum4(qg1); qg2 = sum4(qg2); qg3 = sum4(qg3); qg4 = sum4(qg4);
    float send_p = (ch == 0) ? qg1 : ((ch == 1) ? qg2 : ((ch == 2) ? qg3 : qg4));
    float recv_p = __shfl_xor_sync(0xffffffffu, send_p, 4);
    gp = (ch == 3) ? qg0 : recv_p;
    float gq_loc = (ch == 4) ? qg1 : ((ch == 5) ? qg2 : ((ch == 6) ? qg3 : qg4));
    float recv_q0 = __shfl_xor_sync(0xffffffffu, qg0, 4);
    gq = (ch == 3) ? recv_q0 : gq_loc;
}

DEVICE void reverse_1bar_7w_prescaled_fast(
    gfloat* out, Features<1> g, const float* v, const float* pq,
    float inv0, float invp, FastRoScratch& sc, float* out_buf,
    int aw, int lane, bool valid,
    const float* a1, const float* a2, const float* wp2,
    const float* m0, const float* u
) {
    #pragma clang fp contract(fast)
    const int c = lane & 3, b = lane & 7, ch = lane >> 2;
    float gv_pq = 0.0f;
    if (aw == 0) {
        float du_val = 0.0f;
        if (lane < 24) {
            int k = b >> 2, axis = lane >> 3;
            float z = u[12 * k + 4 * axis + c];
            du_val = g[52 + b] * z;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j <= c) du_val = fmaf(g[28 + 2 * tri4_pack_ordered(j, c) + k], v[4 * axis + j], du_val);
        }
        float x0 = __shfl_sync(0xffffffffu, du_val, c);
        float x1 = __shfl_sync(0xffffffffu, du_val, 8 + c);
        float x2 = __shfl_sync(0xffffffffu, du_val, 16 + c);
        float y0 = __shfl_sync(0xffffffffu, du_val, 4 + c);
        float y1 = __shfl_sync(0xffffffffu, du_val, 12 + c);
        float y2 = __shfl_sync(0xffffffffu, du_val, 20 + c);
        if (lane < 12) {
            XYZ p = q_row_aligned(pq, ch), q = q_row_aligned(pq + PQ_STRIDE, ch);
            gv_pq = fmaf(p.x, x0, fmaf(p.y, x1, fmaf(p.z, x2, fmaf(q.x, y0, fmaf(q.y, y1, q.z * y2)))));
        }
    } else if (aw == 1) {
        XYZ du_tmp; float gp, gq;
        du_and_qgrad_prescaled_fast(lane, g, v, u, du_tmp, gp, gq);
        if (lane >= 3 && lane < 8) { out_buf[48 + (lane - 3)] = gp; out_buf[56 + (lane - 3)] = gq; }
    } else if (aw == 2 && lane >= 12) {
        float gt = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) gt = fmaf(g[18 + tri4_pack_sym(c, j)], v[4 * ch + j], gt);
        sc.vt[lane] = gt;
    } else if (aw == 3) {
        float pp, mix, qq;
        cubic_grad_lockstep(lane, pq, pp, mix, qq);
        if (lane >= 3 && lane < 8) {
            fvec4 gb = *reinterpret_cast<const fvec4*>(g.data + 48);
            int comp = lane - 3;
            sc.gpq[0][comp] = fmaf(gb.x, pp, fmaf(2.0f * gb.y, mix, gb.z * qq));
            sc.gpq[1][comp] = fmaf(gb.y, pp, fmaf(2.0f * gb.z, mix, gb.w * qq));
        }
    } else if (aw == 4) {
        float prod = 0.0f;
        if (lane < 8) {
            float gv0 = g[lane];
            out_buf[32 + lane] = gv0 * inv0;
            prod = gv0 * m0[lane];
        }
        float scalar = sum_8(prod, 0xffffffffu);
        if (!lane) out_buf[40] = fmaf(-scalar, inv0, g[60]) * (0.5f * inv0);
    } else if (aw == 5 && lane < 12) {
        float gv = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) gv = fmaf(g[8 + tri4_pack_sym(c, j)], v[4 * ch + j], gv);
        sc.vt[lane] = gv;
    } else if (aw == 6 && lane < 12) {
        float gu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c <= j) {
                int k = 28 + 2 * tri4_pack_ordered(c, j);
                gu = fmaf(g[k], u[4 * ch + j], gu);
                gu = fmaf(g[k + 1], u[12 + 4 * ch + j], gu);
            }
        }
        out_buf[64 + lane] = gu;
    }
    __syncthreads_lm();
    if (aw != 0) return;

    float vtl = sc.vt[lane];
    if (lane < 12) {
        vtl += gv_pq + out_buf[64 + lane];
    } else {
        fvec2 wpv = *reinterpret_cast<const fvec2*>(wp2 + 2 * c);
        float g0 = out_buf[48 + (ch - 3)] + sc.gpq[0][ch - 3];
        float g1 = out_buf[56 + (ch - 3)] + sc.gpq[1][ch - 3];
        vtl = fmaf(g0, wpv.x, fmaf(g1, wpv.y, vtl));
    }
    float proj = sum_32(vtl * v[lane]);
    const int ch_base = lane & ~3;
    float t0 = __shfl_sync(0xffffffffu, vtl, ch_base + 0);
    float t1 = __shfl_sync(0xffffffffu, vtl, ch_base + 1);
    float t2 = __shfl_sync(0xffffffffu, vtl, ch_base + 2);
    float t3 = __shfl_sync(0xffffffffu, vtl, ch_base + 3);
    fvec4 av = *reinterpret_cast<const fvec4*>((ch < 3 ? a1 : a2) + 4 * c);
    float dm = fmaf(t3, av.w, fmaf(t2, av.z, fmaf(t1, av.y, t0 * av.x)));
    out_buf[lane] = dm * invp;
    if (lane >= 1 && lane <= 6) out_buf[41 + lane] = 0.0f;
    if (!lane) out_buf[41] = fmaf(-proj, invp, g[61]) * (0.5f * invp);
    __syncwarp(0xffffffffu);
    if (valid && lane < 12) {
        reinterpret_cast<gvec4*>(out)[lane] = reinterpret_cast<const fvec4*>(out_buf)[lane];
    }
}

struct alignas(32) Edge8 { float partial[8][48]; };
struct alignas(32) NodeB3 {
    float feat[64], a[96], b[96], m0[16], vt[32], pq[20], u[24], pad_[36];
};
union alignas(32) AtomB3 { Edge8 edge; NodeB3 node; };
struct alignas(32) FrontB3Slim {
    AtomB3 atoms[3];                  // 4,608 B
    float a1[16], a2[16], wp2[8];     //   160 B
    float ta1[16], ta2[16], twp2[8];  //   160 B
    int counts[3][8];                 //    96 B
    int ti[4];                        //    16 B
};
static_assert(sizeof(FrontB3Slim) <= 5664);

template<int K, int Out, int LayerOff>
DEVICE float layer_p8_b3_fast(
    const AtomB3 (&atoms)[3], const gvec4* __restrict__ W_P8, fvec4 q0, fvec4 q1,
    int part, int lane, int tid, int stride, bool use_b, bool use_feat
) {
    #pragma clang fp contract(fast)
    constexpr int Span4 = K / 32;
    constexpr int KStep = Out * 8;
    const fvec4* x0 = reinterpret_cast<const fvec4*>(use_feat ? atoms[0].node.feat : (use_b ? atoms[0].node.b : atoms[0].node.a));
    const fvec4* x1 = reinterpret_cast<const fvec4*>(use_feat ? atoms[1].node.feat : (use_b ? atoms[1].node.b : atoms[1].node.a));
    const fvec4* x2 = reinterpret_cast<const fvec4*>(use_feat ? atoms[2].node.feat : (use_b ? atoms[2].node.b : atoms[2].node.a));
    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
    if constexpr (K == 64) {
        const int p4 = (part * 2) ^ (part >> 2);
        fvec4 v0 = x0[p4 * stride], v1 = x1[p4 * stride], v2 = x2[p4 * stride];
        z0 = fmaf(v0.x, q0.x, z0); z1 = fmaf(v1.x, q0.x, z1); z2 = fmaf(v2.x, q0.x, z2);
        z0 = fmaf(v0.y, q0.y, z0); z1 = fmaf(v1.y, q0.y, z1); z2 = fmaf(v2.y, q0.y, z2);
        z0 = fmaf(v0.z, q0.z, z0); z1 = fmaf(v1.z, q0.z, z1); z2 = fmaf(v2.z, q0.z, z2);
        z0 = fmaf(v0.w, q0.w, z0); z1 = fmaf(v1.w, q0.w, z1); z2 = fmaf(v2.w, q0.w, z2);
        v0 = x0[(p4 ^ 1) * stride]; v1 = x1[(p4 ^ 1) * stride]; v2 = x2[(p4 ^ 1) * stride];
        z0 = fmaf(v0.x, q1.x, z0); z1 = fmaf(v1.x, q1.x, z1); z2 = fmaf(v2.x, q1.x, z2);
        z0 = fmaf(v0.y, q1.y, z0); z1 = fmaf(v1.y, q1.y, z1); z2 = fmaf(v2.y, q1.y, z2);
        if (part != 7) {
            z0 = fmaf(v0.z, q1.z, z0); z1 = fmaf(v1.z, q1.z, z1); z2 = fmaf(v2.z, q1.z, z2);
            z0 = fmaf(v0.w, q1.w, z0); z1 = fmaf(v1.w, q1.w, z1); z2 = fmaf(v2.w, q1.w, z2);
        }
    } else {
        x0 += part * Span4; x1 += part * Span4; x2 += part * Span4;
        fvec4 q2 = W_P8[LayerOff + tid + (2 * stride) * KStep];
        fvec4 v0 = x0[0], v1 = x1[0], v2 = x2[0];
        z0 = fmaf(v0.y, q0.x, z0); z1 = fmaf(v1.y, q0.x, z1); z2 = fmaf(v2.y, q0.x, z2);
        z0 = fmaf(v0.x, q0.y, z0); z1 = fmaf(v1.x, q0.y, z1); z2 = fmaf(v2.x, q0.y, z2);
        z0 = fmaf(v0.w, q0.z, z0); z1 = fmaf(v1.w, q0.z, z1); z2 = fmaf(v2.w, q0.z, z2);
        z0 = fmaf(v0.z, q0.w, z0); z1 = fmaf(v1.z, q0.w, z1); z2 = fmaf(v2.z, q0.w, z2);
        v0 = x0[stride]; v1 = x1[stride]; v2 = x2[stride];
        z0 = fmaf(v0.y, q1.x, z0); z1 = fmaf(v1.y, q1.x, z1); z2 = fmaf(v2.y, q1.x, z2);
        z0 = fmaf(v0.x, q1.y, z0); z1 = fmaf(v1.x, q1.y, z1); z2 = fmaf(v2.x, q1.y, z2);
        z0 = fmaf(v0.w, q1.z, z0); z1 = fmaf(v1.w, q1.z, z1); z2 = fmaf(v2.w, q1.z, z2);
        z0 = fmaf(v0.z, q1.w, z0); z1 = fmaf(v1.z, q1.w, z1); z2 = fmaf(v2.z, q1.w, z2);
        v0 = x0[2 * stride]; v1 = x1[2 * stride]; v2 = x2[2 * stride];
        z0 = fmaf(v0.y, q2.x, z0); z1 = fmaf(v1.y, q2.x, z1); z2 = fmaf(v2.y, q2.x, z2);
        z0 = fmaf(v0.x, q2.y, z0); z1 = fmaf(v1.x, q2.y, z1); z2 = fmaf(v2.x, q2.y, z2);
        z0 = fmaf(v0.w, q2.z, z0); z1 = fmaf(v1.w, q2.z, z1); z2 = fmaf(v2.w, q2.z, z2);
        z0 = fmaf(v0.z, q2.w, z0); z1 = fmaf(v1.z, q2.w, z1); z2 = fmaf(v2.z, q2.w, z2);
    }
    float ab = scatter_ord<4>(z0, z1, lane);
    float c = z2 + __shfl_xor_sync(0xffffffffu, z2, 4);
    float abc = scatter_ord<8>(ab, c, lane);
    abc += __shfl_xor_sync(0xffffffffu, abc, 16);
    return abc;
}

// K1Mode: 1 = 4TE SPLINE_TAB (G06-S cap<=64, proven 19.62us u9_p0!), 2 = 2TE SPLINE_TAB (A08-S cap<=128)
template<int K1Mode>
DEVICE void front_768t_b3_slim(
    FrontB3Slim& F, const double* x, const int32_t* atype, const int32_t* nbr, const int32_t* cnt,
    const double* shifts, const uint64_t* desc, int32_t* err,
    float mean0, float meanp, int n, int t, int cap, int ns
) {
    #pragma clang fp contract(fast)
    int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    int a = warp >> 3, aw = warp & 7;
    int base = 3 * int(blockIdx.x), i = base + a;
    const int dstride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    if (tid < 16) {
        float coef = desc_ptr<const gfloat*>(desc, DESC_A1)[tid];
        F.a1[tid] = coef; F.ta1[4 * (tid & 3) + (tid >> 2)] = coef;
    } else if (tid < 32) {
        int li = tid - 16;
        float coef = desc_ptr<const gfloat*>(desc, DESC_A2)[li];
        F.a2[li] = coef; F.ta2[4 * (li & 3) + (li >> 2)] = coef;
    } else if (tid < 40) {
        int li = tid - 32;
        float coef = desc_ptr<const gfloat*>(desc, DESC_WP2)[li];
        F.wp2[li] = coef;
        int c = li >> 1, q = li & 1;
        fvec4 av = *reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, DESC_A2) + 4 * c);
        const gfloat* w = desc_ptr<const gfloat*>(desc, DESC_WP2) + q;
        F.twp2[4 * q + c] = fmaf(av.x, w[0], fmaf(av.y, w[2], fmaf(av.z, w[4], av.w * w[6])));
    } else if (tid < 43) {
        int ia = base + (tid - 40);
        int tia = (ia < n) ? atype[ia] : 0;
        if (ia < n && Word(tia) >= Word(t)) { atomicMax(err, 3); tia = 0; }
        F.ti[tid - 40] = tia;
    }
    const auto sc_g = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto sh_g = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    int ti = (i < n) ? atype[i] : 0;
    int count = (i < n) ? cnt[i] : 0;
    if (i < n && (Word(ti) >= Word(t) || Word(count) > Word(cap))) {
        if (aw == 0 && !lane) atomicMax(err, 3);
        ti = count = 0;
    }
    constexpr int FastCap = (K1Mode == 1) ? 64 : 128;
    if (Word(cap) > Word(FastCap)) {
        if (!tid) atomicMax(err, 3);
        return;
    }
    const int64_t row = int64_t(i) * cap;
    constexpr int GShift = (K1Mode == 1) ? 2 : 1;
    constexpr int GWidth = 1 << GShift;
    constexpr int GMask  = GWidth - 1;
    constexpr int EdgesPerWarp = 32 >> GShift;
    const int g = lane & GMask, edge_idx = lane >> GShift, src = lane & ~GMask;
    bool keep_own = false;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    int tj = 0; Word tag = 0;
    if (g == 0) {
        int e = aw * EdgesPerWarp + edge_idx;
        if (i < n && e < count) {
            Word raw = Word(nbr[row + e]);
            int j = int(raw >> 10), sid = int(raw & 1023u);
            if (j < n && sid < ns) {
                double da, db, dc, r2;
                {
                    #pragma clang fp contract(off)
                    da = (x[3LL * j]     - x[3LL * i])     + shifts[3LL * sid];
                    db = (x[3LL * j + 1] - x[3LL * i + 1]) + shifts[3LL * sid + 1];
                    dc = (x[3LL * j + 2] - x[3LL * i + 2]) + shifts[3LL * sid + 2];
                    r2 = da * da + db * db + dc * dc;
                }
                if (r2 > 0.0 && r2 <= 36.0) {
                    keep_own = true; dx = float(da); dy = float(db); dz = float(dc);
                    tj = atype[j];
                    if (Word(tj) >= Word(t)) { atomicMax(err, 3); tj = 0; }
                    tag = raw | (Word(tj) << 24);
                }
            } else atomicMax(err, 3);
        }
    }
    Word mask = __ballot_sync(0xffffffffu, keep_own);
    const int rank = __popc(mask & ((1u << lane) - 1));
    if (!lane) F.counts[a][aw] = __popc(mask);
    if (!aw && keep_own) desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + rank] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
    const bool keep_i = ((mask >> src) & 1u) != 0;
    float bdx = __shfl_sync(0xffffffffu, dx, 0, GWidth);
    float bdy = __shfl_sync(0xffffffffu, dy, 0, GWidth);
    float bdz = __shfl_sync(0xffffffffu, dz, 0, GWidth);
    int   btj = __shfl_sync(0xffffffffu, tj, 0, GWidth);
    float* partial_out = F.atoms[a].edge.partial[aw];
    if (!mask) {
        partial_out[lane] = 0.0f;
        if (lane < 10) partial_out[32 + lane] = 0.0f;
    } else if constexpr (K1Mode == 1) {
        const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
        float ux = 0.0f, uy = 0.0f, uz = 0.0f, den = 0.0f, env = 0.0f, val0 = 0.0f, val1 = 0.0f;
        if (keep_i) {
            float q = fmaf(bdx, bdx, fmaf(bdy, bdy, fmaf(bdz, bdz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(q);
            float r = q * inv;
            ux = bdx * inv; uy = bdy * inv; uz = bdz * inv;
            env = env_only_fast(r);
            float e2 = env * env;
            if (g == 0) den = e2; else if (g == 1) den = e2 * e2;
            float s; int bin = am2_bin(r, s);
            const gvec4* sp = SPLINE_TAB + bin * 8;
            const int sc_off = 8 * (ti * t + btj) + 2 * g;
            fvec4 w0 = sp[(2 * g + 0) * dstride], w1 = sp[(2 * g + 1) * dstride];
            float t0 = fmaf(fmaf(fmaf(w0.w, s, w0.z), s, w0.y), s, w0.x);
            float t1 = fmaf(fmaf(fmaf(w1.w, s, w1.z), s, w1.y), s, w1.x);
            val0 = env * fmaf(t0, sc_g[sc_off],     sh_g[sc_off]);
            val1 = env * fmaf(t1, sc_g[sc_off + 1], sh_g[sc_off + 1]);
        }
        const bool high = (g & 2) != 0;
        float other0 = __shfl_xor_sync(0xffffffffu, high ? val0 : val1, 2);
        val0 = high ? other0 : val0; val1 = high ? val1 : other0;
        const int first = ((g & 1) * 2 + (g >> 1));
        float scv = fold_pair_xor<4>(val0, val1, lane);
        scv += __shfl_xor_sync(0xffffffffu, scv, 8);
        scv += __shfl_xor_sync(0xffffffffu, scv, 16);
        den += __shfl_xor_sync(0xffffffffu, den, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        den += __shfl_xor_sync(0xffffffffu, den, 16);
        if (edge_idx < 2) partial_out[32 + first + 4 * edge_idx] = scv;
        if (!edge_idx && g < 2) partial_out[40 + g] = den;
        float amp0 = keep_i ? val0 * env : 0.0f;
        float moment = fold_pair_xor<16>(
            fold_pair_xor<8>(
                fold_pair_xor<4>(harmonic_lane(0, ux, uy, uz) * amp0, harmonic_lane(1, ux, uy, uz) * amp0, lane),
                fold_pair_xor<4>(harmonic_lane(2, ux, uy, uz) * amp0, harmonic_lane(3, ux, uy, uz) * amp0, lane), lane),
            fold_pair_xor<8>(
                fold_pair_xor<4>(harmonic_lane(4, ux, uy, uz) * amp0, harmonic_lane(5, ux, uy, uz) * amp0, lane),
                fold_pair_xor<4>(harmonic_lane(6, ux, uy, uz) * amp0, harmonic_lane(7, ux, uy, uz) * amp0, lane), lane),
            lane);
        partial_out[4 * edge_idx + first] = moment;
    } else {
        const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
        float ux = 0.0f, uy = 0.0f, uz = 0.0f, den = 0.0f, env = 0.0f;
        float val0 = 0.0f, val1 = 0.0f, val2 = 0.0f, val3 = 0.0f;
        if (keep_i) {
            float q = fmaf(bdx, bdx, fmaf(bdy, bdy, fmaf(bdz, bdz, 1.0e-14f)));
            float inv = __musa_rsqrt_rn_f(q);
            float r = q * inv;
            ux = bdx * inv; uy = bdy * inv; uz = bdz * inv;
            env = env_only_fast(r);
            float e2 = env * env;
            den = (g == 0) ? e2 : (e2 * e2);
            float s; int bin = am2_bin(r, s);
            const gvec4* sp = SPLINE_TAB + bin * 8;
            const int sc_off = 8 * (ti * t + btj) + 4 * g;
            fvec4 w0 = sp[(4 * g + 0) * dstride], w1 = sp[(4 * g + 1) * dstride];
            fvec4 w2 = sp[(4 * g + 2) * dstride], w3 = sp[(4 * g + 3) * dstride];
            val0 = env * fmaf(fmaf(fmaf(fmaf(w0.w, s, w0.z), s, w0.y), s, w0.x), sc_g[sc_off],     sh_g[sc_off]);
            val1 = env * fmaf(fmaf(fmaf(fmaf(w1.w, s, w1.z), s, w1.y), s, w1.x), sc_g[sc_off + 1], sh_g[sc_off + 1]);
            val2 = env * fmaf(fmaf(fmaf(fmaf(w2.w, s, w2.z), s, w2.y), s, w2.x), sc_g[sc_off + 2], sh_g[sc_off + 2]);
            val3 = env * fmaf(fmaf(fmaf(fmaf(w3.w, s, w3.z), s, w3.y), s, w3.x), sc_g[sc_off + 3], sh_g[sc_off + 3]);
        }
        const bool high = (g & 1) != 0;
        float o0 = __shfl_xor_sync(0xffffffffu, high ? val0 : val2, 1);
        val0 = high ? o0 : val0; val2 = high ? val2 : o0;
        float o1 = __shfl_xor_sync(0xffffffffu, high ? val1 : val3, 1);
        val1 = high ? o1 : val1; val3 = high ? val3 : o1;
        const int first = 2 * g;
        float scv = fold_pair_xor<4>(fold_pair_xor<2>(val0, val1, lane), fold_pair_xor<2>(val2, val3, lane), lane);
        scv += __shfl_xor_sync(0xffffffffu, scv, 8);
        scv += __shfl_xor_sync(0xffffffffu, scv, 16);
        den += __shfl_xor_sync(0xffffffffu, den, 2);
        den += __shfl_xor_sync(0xffffffffu, den, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        den += __shfl_xor_sync(0xffffffffu, den, 16);
        if (edge_idx < 4) partial_out[32 + first + (edge_idx & 1) + 4 * (edge_idx >> 1)] = scv;
        if (!edge_idx && g < 2) partial_out[40 + g] = den;
        float amp0 = keep_i ? val0 * env : 0.0f, amp1 = keep_i ? val1 * env : 0.0f;
        float h0 = keep_i ? harmonic_lane(0, ux, uy, uz) : 0.f, h1 = keep_i ? harmonic_lane(1, ux, uy, uz) : 0.f;
        float h2 = keep_i ? harmonic_lane(2, ux, uy, uz) : 0.f, h3 = keep_i ? harmonic_lane(3, ux, uy, uz) : 0.f;
        float h4 = keep_i ? harmonic_lane(4, ux, uy, uz) : 0.f, h5 = keep_i ? harmonic_lane(5, ux, uy, uz) : 0.f;
        float h6 = keep_i ? harmonic_lane(6, ux, uy, uz) : 0.f, h7 = keep_i ? harmonic_lane(7, ux, uy, uz) : 0.f;
        float moment = fold_pair_xor<16>(
            fold_pair_xor<8>(
                fold_pair_xor<4>(fold_pair_xor<2>(h0 * amp0, h0 * amp1, lane), fold_pair_xor<2>(h1 * amp0, h1 * amp1, lane), lane),
                fold_pair_xor<4>(fold_pair_xor<2>(h2 * amp0, h2 * amp1, lane), fold_pair_xor<2>(h3 * amp0, h3 * amp1, lane), lane), lane),
            fold_pair_xor<8>(
                fold_pair_xor<4>(fold_pair_xor<2>(h4 * amp0, h4 * amp1, lane), fold_pair_xor<2>(h5 * amp0, h5 * amp1, lane), lane),
                fold_pair_xor<4>(fold_pair_xor<2>(h6 * amp0, h6 * amp1, lane), fold_pair_xor<2>(h7 * amp0, h7 * amp1, lane), lane), lane),
            lane);
        partial_out[4 * (edge_idx >> 1) + first + (edge_idx & 1)] = moment;
    }
    __syncthreads_lm();

    if (aw >= 1 && keep_own) {
        ivec4 c03 = *reinterpret_cast<const ivec4*>(F.counts[a]);
        ivec4 c47 = *reinterpret_cast<const ivec4*>(F.counts[a] + 4);
        int prefix = c03.x
            + ((aw >= 2) ? c03.y : 0) + ((aw >= 3) ? c03.z : 0) + ((aw >= 4) ? c03.w : 0)
            + ((aw >= 5) ? c47.x : 0) + ((aw >= 6) ? c47.y : 0) + ((aw == 7) ? c47.z : 0);
        desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + prefix + rank] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
    }
    if (aw == 0 && !lane && i < n) {
        ivec4 c03 = *reinterpret_cast<const ivec4*>(F.counts[a]);
        ivec4 c47 = *reinterpret_cast<const ivec4*>(F.counts[a] + 4);
        desc_ptr<gint32*>(desc, DESC_ACT_CNT)[i] = (c03.x + c03.y + c03.z + c03.w) + (c47.x + c47.y + c47.z + c47.w);
    }
    float angular = 0.0f, scalar = 0.0f;
    if (aw == 0) {
        float v0 = (F.atoms[a].edge.partial[0][lane] + F.atoms[a].edge.partial[1][lane])
                 + (F.atoms[a].edge.partial[2][lane] + F.atoms[a].edge.partial[3][lane]);
        float v1 = (F.atoms[a].edge.partial[4][lane] + F.atoms[a].edge.partial[5][lane])
                 + (F.atoms[a].edge.partial[6][lane] + F.atoms[a].edge.partial[7][lane]);
        angular = v0 + v1;
        if (lane < 10) {
            float s0 = (F.atoms[a].edge.partial[0][32 + lane] + F.atoms[a].edge.partial[1][32 + lane])
                     + (F.atoms[a].edge.partial[2][32 + lane] + F.atoms[a].edge.partial[3][32 + lane]);
            float s1 = (F.atoms[a].edge.partial[4][32 + lane] + F.atoms[a].edge.partial[5][32 + lane])
                     + (F.atoms[a].edge.partial[6][32 + lane] + F.atoms[a].edge.partial[7][32 + lane]);
            scalar = s0 + s1;
        }
        __syncwarp(0xffffffffu);
    }
    // ZERO extra CTA barrier here! fwd3_contract_fast only touches aw==0 before its own __syncthreads_lm()!

    auto& sa = F.atoms[a].node;
    fwd3_contract_fast(F.ta1, F.ta2, F.twp2, mean0, meanp, lane, aw,
                       Features<1>{sa.feat}, sa.m0, sa.vt, sa.pq, sa.u, angular, scalar);
    const gvec4* W_P8 = desc_ptr<const gvec4*>(desc, DESC_F_EDGE);
    fvec4 q0 = W_P8[tid], q1 = W_P8[tid + dstride * 768];
    __syncthreads_lm();

    const int part = lane >> 2, col = warp * 4 + (lane & 3), col_w = col ^ 1;
    const bool act_owner = (part < 3);
    float d0 = 0.0f, d1 = 0.0f, skip = 0.0f;

    float z = layer_p8_b3_fast<64, 96, 0>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, true);
    q0 = W_P8[1536 + tid]; q1 = W_P8[1536 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_B0_TYPE)[int64_t(F.ti[part]) * 96 + col];
        float sig = fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f);
        F.atoms[part].node.a[col_w] = z * sig;
        d0 = sig * fmaf(z, 1.0f - sig, 1.0f);
    }
    __syncthreads_lm();

    z = layer_p8_b3_fast<96, 96, 1536>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
    q0 = W_P8[3840 + tid]; q1 = W_P8[3840 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FB1)[col];
        float sig = fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f);
        F.atoms[part].node.b[col_w] = fmaf(z, sig, F.atoms[part].node.a[col_w]);
        d1 = sig * fmaf(z, 1.0f - sig, 1.0f);
    }
    __syncthreads_lm();

    z = layer_p8_b3_fast<96, 96, 3840>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, true, false);
    q0 = W_P8[6144 + tid]; q1 = W_P8[6144 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FB2)[col];
        float sig = fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f);
        float w3 = desc_ptr<const gfloat*>(desc, DESC_FW3)[col];
        F.atoms[part].node.a[col_w] = w3 * (sig * fmaf(z, 1.0f - sig, 1.0f));
    }
    __syncthreads_lm();

    z = layer_p8_b3_fast<96, 96, 6144>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
    q0 = W_P8[8448 + tid]; q1 = W_P8[8448 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FW3)[col];
        skip = z;
        F.atoms[part].node.b[col_w] = z * d1;
    }
    __syncthreads_lm();

    z = layer_p8_b3_fast<96, 96, 8448>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, true, false);
    if (warp < 16) { q0 = W_P8[10752 + tid]; q1 = W_P8[10752 + tid + dstride * 512]; }
    if (act_owner) { F.atoms[part].node.a[col_w] = (z + skip) * d0; }
    __syncthreads_lm();

    if (warp < 16) {
        z = layer_p8_b3_fast<96, 64, 10752>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
        if (act_owner) {
            if (col >= 8 && col < 60) z *= feature_b0_scale(col);
            F.atoms[part].node.feat[col] = z;
        }
    }
    __syncthreads_lm();

    int out_i = (i < n) ? i : base;
    gfloat* out_ptr = desc_ptr<gfloat*>(desc, DESC_G_RED) + int64_t(out_i) * 48;
    reverse_1bar_7w_prescaled_fast(
        out_ptr, Features<1>{sa.feat}, sa.vt, sa.pq, sa.m0[8], sa.m0[9],
        *reinterpret_cast<FastRoScratch*>(sa.a), sa.b, aw, lane, i < n,
        F.a1, F.a2, F.wp2, sa.m0, sa.u);
}

struct alignas(32) UberKickOneBar {
    double sums[3][8][4]; // 768 B << 5664 B
};
struct Columns {
    double pos, vel, temper, anchor, dt, k, c1, c2, mass, ke, half2;
};
DEVICE double shfl64_xor(double v, int delta) {
    unsigned lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), delta);
    unsigned hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), delta);
    return __hiloint2double(hi, lo);
}
DEVICE double xyz_at(double d, int at) {
    return __hiloint2double(__shfl_sync(0xffffffffu, __double2hiint(d), at),
                            __shfl_sync(0xffffffffu, __double2loint(d), at));
}
DEVICE float dot8_shfl(fvec4 q, float b) {
    #pragma clang fp contract(fast)
    float d = q.w * __shfl_sync(0xffffffffu, b, 3, 8);
    d = fmaf(q.z, __shfl_sync(0xffffffffu, b, 2, 8), d);
    d = fmaf(q.y, __shfl_sync(0xffffffffu, b, 1, 8), d);
    return fmaf(q.x, __shfl_sync(0xffffffffu, b, 0, 8), d);
}
DEVICE void baoab_finish_final_uber(
    int i, double fx, double fy, double fz,
    const double* __restrict__ x, double* __restrict__ force, const double* __restrict__ x_ref,
    double* __restrict__ vel, const double* __restrict__ mass, const double* __restrict__ inv_mass,
    double* __restrict__ ke_accum, const double* __restrict__ params,
    int32_t* __restrict__ rng_state, int32_t* __restrict__ status, int32_t advance_steps, int32_t flags
) {
    #pragma clang fp contract(off)
    const int64_t i64 = int64_t(i);
    if (flags & 4) { force[3 * i64] = fx; force[3 * i64 + 1] = fy; force[3 * i64 + 2] = fz; }
    const int pstride = 1 + (flags >> 16);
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
    if (i == 0) atomicAdd(rng_state, advance_steps);
}

// 1-Barrier Upgraded 8TE surg kick: rsqrt + fpc=fast + Columns preload (ZERO extra barrier!)
DEVICE void uber_kick_8te_fast1bar(
    UberKickOneBar& s, const double* __restrict__ X, const int32_t* __restrict__ atype,
    const uint64_t* __restrict__ D, double* __restrict__ force, double* __restrict__ x_out,
    const double* __restrict__ x_ref, double* __restrict__ vel, const double* __restrict__ mass,
    const double* __restrict__ inv_mass, const double* __restrict__ sqrt_invm,
    double* __restrict__ ke_accum, const double* __restrict__ params, const int64_t* __restrict__ tape,
    int* __restrict__ status, int n, int t, int cap, int ns, int sub_step, int flags
) {
    #pragma clang fp contract(off)
    int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    int a = warp >> 3, aw = warp & 7;
    int i = 3 * int(blockIdx.x) + a;
    const auto G_RED = desc_ptr<const gfloat*>(D, DESC_G_RED);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(D, DESC_SPLINE_TAB);
    const auto geom  = desc_ptr<const gvec4*>(D, DESC_EDGE_DR);
    const auto scale = desc_ptr<const gfloat*>(D, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(D, DESC_SHIFT8);
    const int pitch = (n + 31) & ~31;
    const gfloat* gi = G_RED + int64_t(48) * ((i < n) ? i : 0);
    const gvec4* gi_v4 = reinterpret_cast<const gvec4*>(gi);
    int ti = (i < n) ? clamp_type(atype[i], t) : 0;
    int count = 0;
    if (i < n) {
        int raw = desc_ptr<const gint32*>(D, DESC_ACT_CNT)[i];
        count = raw < 0 ? 0 : (raw > cap ? cap : raw);
    }
    const int g = lane & 7;
    const fvec4 vi_reg = (i < n) ? gi_v4[g] : fvec4{};
    const float gi_sc = (i < n) ? gi[32 + g] : 0.0f;
    const fvec2 id_reg = (i < n && g == 4) ? *reinterpret_cast<const gvec2*>(gi + 40) : fvec2{};
    double ax = 0.0;
    #pragma unroll 1
    for (int e_base = (aw << 2); e_base < count; e_base += 32) {
        int e = e_base + (lane >> 3);
        bool valid = (e < count);
        int j = 0, tj = 0; float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        if (valid) {
            fvec4 pkt = geom[int64_t(i) * cap + e];
            Word tag = Word(__float_as_int(pkt.w));
            j = (tag >> 10) & 16383; int sid = tag & 1023; tj = tag >> 24;
            if (j >= n || sid >= ns) valid = false;
            else { if (tj >= t) tj = 0; dx = pkt.x; dy = pkt.y; dz = pkt.z; }
        }
        float f_out = 0.0f;
        {
            #pragma clang fp contract(fast)
            float ux = 0.0f, uy = 0.0f, uz = 0.0f, inv = 0.0f;
            float env = 0.0f, de = 0.0f, B_i = 0.0f, B_j = 0.0f, dB_i = 0.0f, dB_j = 0.0f, c_contrib = 0.0f;
            fvec4 vj{};
            if (valid) {
                float q_r = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
                inv = __musa_rsqrt_rn_f(q_r);
                float r = q_r * inv;
                ux = dx * inv; uy = dy * inv; uz = dz * inv;
                float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
                float xx = 1.0f - uc;
                float u2 = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
                env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
                de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;
                float s_sp; int bin = am2_bin(r, s_sp);
                fvec4 qc = SPLINE_TAB[bin * 8 + g];
                float p  = fmaf(fmaf(fmaf(qc.w, s_sp, qc.z), s_sp, qc.y), s_sp, qc.x);
                float dp = fmaf(fmaf(qc.w, 1.5f * s_sp, qc.z), 2.0f * s_sp, qc.y);
                int ij = 8 * (ti * t + tj) + g, ji = 8 * (tj * t + ti) + g;
                float si = scale[ij], sj = scale[ji];
                float Ri = fmaf(p, si, shift[ij]), Rj = fmaf(p, sj, shift[ji]);
                float dAi = fmaf(de, Ri, env * si * dp), dAj = fmaf(de, Rj, env * sj * dp);
                const gfloat* gj_f = G_RED + int64_t(48) * j;
                c_contrib = fmaf(gi_sc, dAi, gj_f[32 + g] * dAj);
                if (g < 4) {
                    float Ai = env * Ri, Aj = env * Rj;
                    B_i = env * Ai; B_j = env * Aj;
                    dB_i = fmaf(de, Ai, env * dAi); dB_j = fmaf(de, Aj, env * dAj);
                } else if (g == 4) {
                    fvec2 jd = *reinterpret_cast<const gvec2*>(gj_f + 40);
                    float dens = fmaf(2.0f * env, id_reg.x + jd.x, (4.0f * (env * env * env)) * (id_reg.y + jd.y));
                    c_contrib = fmaf(dens, de, c_contrib);
                }
                vj = reinterpret_cast<const gvec4*>(gj_f)[g];
            }
            float cb_i = dot8_shfl(valid ? vi_reg : fvec4{}, B_i), cb_j = dot8_shfl(vj, B_j);
            float dl_i = dot8_shfl(valid ? vi_reg : fvec4{}, dB_i), dl_j = dot8_shfl(vj, dB_j);
            const float cb = g < 3 ? cb_i - cb_j : cb_i + cb_j;
            const float dl = g < 3 ? dl_i - dl_j : dl_i + dl_j;
            const float h = harmonic_lane(g, ux, uy, uz);
            const float diag = __shfl_sync(0xffffffffu, cb, 5, 8);
            const float diff = __shfl_sync(0xffffffffu, cb, 7, 8);
            const float u = g == 0 ? ux : (g == 1 ? uy : uz);
            const float k1 = __shfl_sync(0xffffffffu, cb, g == 2 ? 6 : 3, 8);
            const float k2 = __shfl_sync(0xffffffffu, cb, g == 0 ? 6 : 4, 8);
            const float sq = 1.7320508075688772f;
            const float main0 = g < 2 ? fmaf(g == 0 ? sq : -sq, diff, -diag) : (diag + diag);
            const float off = fmaf(k1, g == 0 ? uy : ux, k2 * (g == 2 ? uy : uz));
            const float v = fmaf(main0, u, fmaf(off, sq, cb));
            float radial = fmaf(h, fmaf(g < 3 ? -inv : -(inv + inv), cb, dl), c_contrib);
            radial += __shfl_xor_sync(0xffffffffu, radial, 1);
            radial += __shfl_xor_sync(0xffffffffu, radial, 2);
            radial += __shfl_xor_sync(0xffffffffu, radial, 4);
            f_out = fmaf(radial, u, v * inv);
        }
        if (g < 3 && valid) ax += double(f_out);
    }
    if ((aw << 2) < count) { ax += shfl64_xor(ax, 8); ax += shfl64_xor(ax, 16); }
    if (lane < 3) s.sums[a][aw][lane] = ax;
    Columns state{};
    if (x_out && i < n && aw == 7 && lane < 3) {
        const int64_t p = 3 * int64_t(i) + lane;
        const int pitch_par = 1 + (flags >> 16);
        const auto* random = reinterpret_cast<const float*>(tape);
        state.pos = X[p]; state.vel = vel[p];
        state.temper = double(random[(3LL * sub_step + lane) * pitch + i]);
        state.dt = params[pitch_par];
        state.k = params[2 * pitch_par] * inv_mass[i];
        state.c1 = params[3 * pitch_par];
        state.c2 = params[4 * pitch_par] * sqrt_invm[i];
        if (flags & 1) { state.mass = mass[i]; state.ke = ke_accum[i]; }
        if (flags & 2) { state.anchor = x_ref[p]; state.half2 = params[6]; }
    }
    __syncthreads_lm();
    if (aw != 7 || i >= n) return;
    double f = (lane < 32 && (lane & 3) < 3) ? s.sums[a][lane >> 2][lane & 3] : 0.0;
    f += shfl64_xor(f, 4); f += shfl64_xor(f, 8); f += shfl64_xor(f, 16);
    if (!x_out) {
        const double fx = xyz_at(f, 0), fy = xyz_at(f, 1), fz = xyz_at(f, 2);
        if (!lane) baoab_finish_final_uber(i, fx, fy, fz, X, force, x_ref, vel, mass, inv_mass,
                                           ke_accum, params, const_cast<int32_t*>(reinterpret_cast<const int32_t*>(tape)),
                                           status, sub_step, flags);
        return;
    }
    const double k_other = xyz_at(state.k, 0);
    const double inc = xyz_at(k_other * f, lane ^ 4);
    double end = 0.0, del = 0.0, v2 = 0.0;
    if (lane < 3) {
        const int64_t p = 3 * int64_t(i) + lane;
        if (flags & 4) force[p] = f;
        end = state.vel + state.k * f;
        const double v1 = end + inc;
        v2 = state.c2 * state.temper + state.c1 * v1;
        const double pos = state.pos + state.dt * (v1 + v2);
        vel[p] = v2; x_out[p] = pos;
        if (flags & 2) del = pos - state.anchor;
    }
    if (flags & 1) {
        double y = xyz_at(end, 1), z = xyz_at(end, 2);
        if (!lane) ke_accum[i] = state.ke + (0.5 * state.mass) * (end * end + y * y + z * z);
    }
    if (flags & 2) {
        double y = xyz_at(del, 1), z = xyz_at(del, 2);
        Word invalid = __ballot_sync(0xffffffffu, (v2 - v2) != 0.0);
        if (!lane) {
            double d2 = del * del + y * y + z * z;
            int alert = (invalid || (d2 - d2) != 0.0) ? 3 : (d2 >= state.half2 ? 2 : 0);
            if (alert) atomicMax(status, alert);
        }
    }
}

} // namespace v19st_ub

#define V19_UBER_ARGS const double* x, const int* atype, void* nbr_or_force, const int* cnt, \
    const double* shifts_or_ref, const uint64_t* desc, int* err_or_status, double* x_out, \
    double* vel, const double* mass, const double* inv_mass, const double* sqrt_invm, \
    double* ke_accum, const void* pairs_or_params, const int64_t* tape, \
    int n, int t, int cap, int ns, float mean0, float meanp, int phase, int sub_step, int flags

extern "C" __global__ __launch_bounds__(768) void v19_stier_g6s_ub_fast8te(V19_UBER_ARGS) {
    __shared__ __align__(32) union alignas(32) { v19st_ub::FrontB3Slim F; v19st_ub::UberKickOneBar S; } U;
    if (phase == 0) {
        v19st_ub::front_768t_b3_slim<1>(U.F, x, atype, static_cast<const int*>(nbr_or_force), cnt,
                                        shifts_or_ref, desc, err_or_status, mean0, meanp, n, t, cap, ns);
    } else {
        v19st_ub::uber_kick_8te_fast1bar(U.S, x, atype, desc, static_cast<double*>(nbr_or_force), x_out,
                                         shifts_or_ref, vel, mass, inv_mass, sqrt_invm, ke_accum,
                                         static_cast<const double*>(pairs_or_params), tape, err_or_status,
                                         n, t, cap, ns, sub_step, flags);
    }
}

#else
#error "V19_STIER_UNIT must be 1..5"
#endif
