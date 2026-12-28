// Group 15: Certified :v15 Pure Scalar IEEE FP32 S-Tier Suite (5 units, V7_COUNT == 154, pinned from wt_gpu2_s_tier@b553ebd).
//   Unit 1: v12_uber768_p8_b3_k1p4_fwd3_pack_e0   (768T G06-S CAP<=64 Same-ELF Uber: 4TE basis_swap + fwd3_contract + SFU + Cartesian 8TE, <=128r/5664B/11bar)
//   Unit 2: v12_k3_sym_1te_64t_1bar_f0            (256T A08-S & Test-B K3: 8-warp Cartesian 4-lane/edge SFU + directed_final f1, <=96r/544B/1bar)
//   Unit 3: v12_k12_sn6_768t_p8_b3_k1p2_fwd3_e0   (768T A08-S CAP<=128 Front: 2T/edge basis_swap + fwd3_contract + SFU + ro7w, <=80r/5664B/10bar)
//   Unit 4: v12_k12_sn6_768t_p8_b3_wpre_fwd3_e0   (768T Test-B CAP<=160 Fallback Front: 1T/edge wpre + fwd3 + ro7w, maxregcnt=80 -> 78r/5504B/10bar)
//   Unit 5: v12_k12_a01s_ns12_pair10_e0           (384T A01-S Crown: 10-shfl K1 + 9bar FIT + saved, 98r/7136B/9bar)
static_assert(V7_GROUP == 15);
#define V7_W19_READOUT 1
#define V7_NS12_STRIDED 1
#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")
#include "v11_sm.inc"

// Exact 24-arg tape_args[] ABI (17 pointers + 7 scalars = 164 B).
#define STIER_K3_ARGS const double* __restrict__ x, const int32_t* __restrict__ atype, \
    const double* __restrict__ shifts, const uint64_t* __restrict__ desc, \
    double* __restrict__ force, double* __restrict__ x_out, const double* __restrict__ x_ref, \
    double* __restrict__ vel, const double* __restrict__ mass, const double* __restrict__ inv_mass, \
    const double* __restrict__ sqrt_invm, const int64_t* __restrict__ perm, \
    double* __restrict__ ke_accum, const double* __restrict__ params, \
    const int64_t* __restrict__ tape, int32_t* __restrict__ rng_state, int32_t* __restrict__ status, \
    int n, int t, int cap, int ns, int32_t sub_step, int32_t pitch, int32_t flags

// Exact 14-arg sn6_args[] ABI (7 pointers + 7 scalars = 84 B).
#define STIER_SN6_ARGS const double* x, const int32_t* atype, const int32_t* nbr, const int32_t* cnt, \
    const double* shifts, const uint64_t* desc, int32_t* err, \
    float fb3, float mean0, float meanp, int n, int t, int cap, int ns

// Exact 23-arg fused_args[] ABI (16 pointers + 7 scalars = 156 B).
#define STIER_FUSED_ARGS const double* x, const int32_t* atype, const int32_t* nbr, const int32_t* cnt, \
    const double* shifts, const uint64_t* desc, int32_t* err, const gfloat* scale, const gfloat* shift, \
    const gvec4* pairs, const gvec4* fw0_pk4, const gvec4* fw1_pk4, const gvec4* fw2_pk4, \
    const gvec4* fw2_t_pk4, const gvec4* fw1_t_pk4, const gvec4* fw0_t64_pk4, \
    float fb3, float mean0, float meanp, int n, int t, int cap, int ns

// Exact 24-arg uber_args[] ABI (15 pointers + 9 scalars = 156 B).
#define STIER_UBER_ARGS const double* x, const int* atype, void* nbr_or_force, const int* cnt, \
    const double* shifts_or_ref, const uint64_t* desc, int* err_or_status, double* x_out, \
    double* vel, const double* mass, const double* inv_mass, const double* sqrt_invm, \
    double* ke_accum, const void* pairs_or_params, const int64_t* tape, \
    int n, int t, int cap, int ns, float mean0, float meanp, int phase, int sub_step, int flags

// ============================================================================
// Aligned Vector Types (100% Pure Scalar IEEE FP32 — ZERO FMA_BST*!)
// ============================================================================
namespace stier_vec {
typedef int32_t ivec4 __attribute__((ext_vector_type(4), aligned(16), may_alias));
} // namespace stier_vec

// ============================================================================
// Readout Forward & Backward Helpers (100% 16B/8B-aligned LMS accesses!)
// ============================================================================
namespace stier_ro {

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

// Completed-B0 Gradient Pre-Scaling (Astra-D §4.2, 0-ULP exact)
DEVICE float feature_b0_scale(int col) {
    #pragma clang fp contract(off)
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

DEVICE int f0_slot(int col, bool f0_xor) {
    return f0_xor ? (col ^ (((col >> 5) & 1) << 2)) : col;
}

// Aligned q_row loader: reads 16B-aligned pq[0..3] + 8B-aligned pq[4..5] (ZERO offset+4 U64!)
DEVICE XYZ q_row_aligned(const float* p, int axis) {
    #pragma clang fp contract(off)
    fvec4 p03 = *reinterpret_cast<const fvec4*>(p);
    fvec2 p45 = *reinterpret_cast<const fvec2*>(p + 4);
    float xy = p03.x * inv_s2, yz = p03.y * inv_s2, xz = p45.x * inv_s2;
    float z2 = p03.z * inv_s6, x2y2 = p45.y * inv_s2;
    if (axis == 0) return { x2y2 - z2, xy, xz };
    if (axis == 1) return { xy, -x2y2 - z2, yz };
    return { xz, yz, 2.0f * z2 };
}

// Aligned cubic_grad loader (used by Unit 5 A01-S 384T crown)
DEVICE void cubic_grad_aligned(int comp, const float* spq, float& pp, float& pq, float& qq) {
    #pragma clang fp contract(off)
    fvec4 p03 = *reinterpret_cast<const fvec4*>(spq);
    fvec2 p45 = *reinterpret_cast<const fvec2*>(spq + 4);
    fvec4 q03 = *reinterpret_cast<const fvec4*>(spq + 12);
    fvec2 q45 = *reinterpret_cast<const fvec2*>(spq + 16);
    float p0 = p03.x, p1 = p03.y, p2 = p03.z, p3 = p45.x, p4 = p45.y;
    float q0 = q03.x, q1 = q03.y, q2 = q03.z, q3 = q45.x, q4 = q45.y;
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
        pq = -0.5f * c1 * (p3 * q2 + q3 * p2) - c2 * (p3 * q4 + q3 * p4 + p0 * q1 + q0 * p1);
        qq = -c1 * q3 * q2 - 2.0f * c2 * (q3 * q4 + q0 * q1);
    } else {
        pp = 2.0f * c1 * p4 * p2 + c2 * (p1 * p1 - p3 * p3);
        pq = c1 * (p4 * q2 + q4 * p2) + c2 * (p1 * q1 - p3 * q3);
        qq = 2.0f * c1 * q4 * q2 + c2 * (q1 * q1 - q3 * q3);
    }
}

// Lockstep 5-term branchless cubic_grad (all 32 lanes shuffle uniformly -> ZERO 5-way divergence!)
DEVICE void cubic_grad_lockstep(int lane, const float* pq, float& pp, float& mix, float& qq) {
    #pragma clang fp contract(off)
    const int ch = lane & 7;
    const int base3 = (lane & ~7) + 3;
    const int comp = (ch >= 3) ? (ch - 3) : 0;
    const float p_own = pq[pq_slot(0, comp)];
    const float q_own = pq[pq_slot(1, comp)];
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
        #pragma clang fp contract(off)
        float pa = sh_p(ia), pb = sh_p(ib), qa = sh_q(ia), qb = sh_q(ib);
        pp  = fmaf(w, pa * pb, pp);
        mix = fmaf(0.5f * w, fmaf(pa, qb, qa * pb), mix);
        qq  = fmaf(w, qa * qb, qq);
    };
    add_term(a0, b0, w0);
    add_term(a1, b1, w1);
    add_term(a2, b2, w2);
    float w2_extra = (comp == 2) ? (-0.5f * c1) : 0.0f;
    float p1s = sh_p(1), q1s = sh_q(1), p3s = sh_p(3), q3s = sh_q(3);
    pp  = fmaf(w2_extra, fmaf(p1s, p1s, p3s * p3s), pp);
    mix = fmaf(w2_extra, fmaf(p1s, q1s, p3s * q3s), mix);
    qq  = fmaf(w2_extra, fmaf(q1s, q1s, q3s * q3s), qq);
}

template<int Stride> struct F0XorView {
    float* data;
    DEVICE float& operator[](int j) const {
        int slot = (Stride == 1) ? (j ^ (((j >> 5) & 1) << 2)) : (j ^ (j >> 4));
        return data[Stride * slot];
    }
};

// Astra-G forward readout for NS12 Stride=4 (runs all 3 sections in aw=0 -> eliminates 1 CTA barrier!)
template<int Stride>
DEVICE void fwd3_strided_g(
    const float* red, const float* a1, const float* a2, const float* wp2,
    float mean0, float meanp, int lane, int aw,
    F0XorView<Stride> feat, float* m, float* m0, float* vt, float* pq, float* u
) {
    #pragma clang fp contract(off)
    if (aw == 0) {
        float d0 = red[40], dp = red[41];
        float div0 = sqrtf(d0 + 0.25f), divp = sqrtf(dp + 0.25f);
        float inv_d0 = 1.0f / div0, inv_dp = 1.0f / divp;
        m[lane] = red[lane] * inv_dp;
        if (lane < 8) {
            float m0_c = red[32 + lane] * inv_d0;
            feat[lane] = m0_c;
            m0[lane] = m0_c;
        } else if (lane == 8) {
            m0[12] = inv_d0; m0[13] = inv_dp;
            feat[60] = div0 - mean0; feat[61] = divp - meanp;
            feat[62] = 0.0f; feat[63] = 0.0f;
        }
        __syncwarp(0xffffffffu);
        {
            int r_vt = lane >> 2, c_vt = lane & 3;
            const float* Amat = (lane < 12) ? a1 : a2;
            fvec4 mv = *reinterpret_cast<const fvec4*>(&m[r_vt * 4]);
            vt[lane] = mv.x * Amat[0 * 4 + c_vt] + mv.y * Amat[1 * 4 + c_vt]
                     + mv.z * Amat[2 * 4 + c_vt] + mv.w * Amat[3 * 4 + c_vt];
        }
        __syncwarp(0xffffffffu);
        if (lane == 30) pq[3] = 0.0f;
        if (lane == 31) pq[15] = 0.0f;
        if (lane >= 20 && lane < 30) {
            int pq_idx = lane - 20;
            int r = (pq_idx >= 5) ? 1 : 0, comp = pq_idx - r * 5;
            fvec4 tv = *reinterpret_cast<const fvec4*>(&vt[12 + comp * 4]);
            pq[pq_slot(r, comp)] = tv.x * wp2[0 * 2 + r] + tv.y * wp2[1 * 2 + r]
                                 + tv.z * wp2[2 * 2 + r] + tv.w * wp2[3 * 2 + r];
        }
    }
    if constexpr (Stride == 4) {
        if (aw == 0) __syncwarp(0xffffffffu);
    } else {
        __syncthreads_lm();
    }
    if (aw == 0) {
        if (lane < 24) {
            int r = (lane >= 12) ? 1 : 0, rem = lane - r * 12;
            int axis = rem >> 2, c = rem & 3;
            XYZ qr = q_row_aligned(pq + r * PQ_STRIDE, axis);
            u[lane] = qr.x * vt[0 * 4 + c] + qr.y * vt[1 * 4 + c] + qr.z * vt[2 * 4 + c];
        }
        __syncwarp(0xffffffffu);
        if (lane < 20) {
            int pair_idx = lane >> 1, r = lane & 1;
            int ca, cb; tri4_unpack(pair_idx, ca, cb);
            const float* ur = &u[r * 12];
            float dot = vt[0 * 4 + ca] * ur[0 * 4 + cb]
                      + vt[1 * 4 + ca] * ur[1 * 4 + cb]
                      + vt[2 * 4 + ca] * ur[2 * 4 + cb];
            feat[28 + lane] = dot * ((ca == cb) ? c112 : c112_s2);
        } else if (lane < 28) {
            int k = lane - 20, r = k >> 2, c = k & 3;
            const float* ur = &u[r * 12];
            float ux = ur[0 * 4 + c], uy = ur[1 * 4 + c], uz = ur[2 * 4 + c];
            feat[52 + k] = ux * ux + uy * uy + uz * uz;
        }
    }
    if (aw == (Stride == 4 ? 0 : 1)) {
        if (lane < 10) {
            int ca, cb; tri4_unpack(lane, ca, cb);
            float dot = vt[0 * 4 + ca] * vt[0 * 4 + cb]
                      + vt[1 * 4 + ca] * vt[1 * 4 + cb]
                      + vt[2 * 4 + ca] * vt[2 * 4 + cb];
            feat[8 + lane] = (ca == cb) ? dot : (dot * rt2);
        } else if (lane < 20) {
            int idx = lane - 10; int ca, cb; tri4_unpack(idx, ca, cb);
            const float* tv = &vt[12];
            float dot = tv[0 * 4 + ca] * tv[0 * 4 + cb] + tv[1 * 4 + ca] * tv[1 * 4 + cb]
                      + tv[2 * 4 + ca] * tv[2 * 4 + cb] + tv[3 * 4 + ca] * tv[3 * 4 + cb]
                      + tv[4 * 4 + ca] * tv[4 * 4 + cb];
            feat[18 + idx] = (ca == cb) ? dot : (dot * rt2);
        }
    }
    if (aw == (Stride == 4 ? 0 : 2) && lane >= 24 && lane < 28) {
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
        feat[48 + (lane - 24)] = val;
    }
}

// Astra-G 9-bar NS12 reverse readout (aligned fvec2+float terms load -> ZERO misaligned U64!)
DEVICE void reverse_typed_ns12(
    gfloat* out, Features<4> g, const float* v, const float* pq,
    float inv0, float invp, WaveScratch& tmp, float* terms,
    int role, int lane, bool valid,
    const float* a1, const float* a2, const float* wp2,
    const float* m, const float* m0, const float* u
) {
    #pragma clang fp contract(off)
    const int c = lane & 3, b = lane & 7, ch = lane >> 2;
    const int r = lane >= 5, comp = lane - 5 * r;
    float gv = 0.0f, pp = 0.0f, mix = 0.0f, qq = 0.0f;
    if (role == 0) {
        float scalar = 0.0f;
        if (lane < 24) {
            int k = b >> 2, axis = lane >> 3;
            float z = u[12 * k + 4 * axis + c];
            float du = g[52 + b] * z;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j <= c) du += g[28 + 2 * tri4_pack_ordered(j, c) + k] * v[4 * axis + j];
            tmp.du[axis][b] = du;
        } else {
            tmp.gpq[0][b] = g[b] * m0[b];
            if (valid) out[32 + b] = g[b] * inv0;
        }
        __syncwarp(0xffffffffu);
        if (lane == 24) {
            fvec4 p03 = *reinterpret_cast<const fvec4*>(tmp.gpq[0]);
            fvec4 p47 = *reinterpret_cast<const fvec4*>(tmp.gpq[0] + 4);
            scalar = (((p03.x + p03.y) + p03.z) + p03.w) + (((p47.x + p47.y) + p47.z) + p47.w);
            if (valid) out[40] = (g[60] - scalar * inv0) * (0.5f * inv0);
        }
        if (lane < 12) {
            int k = lane >= 6, s = lane - 6 * k;
            int ii = s < 3 ? s : int(s == 4), jj = s < 3 ? s : (s == 3 ? 1 : 2);
            float gq = 0.0f;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (s < 3) gq += tmp.du[ii][4 * k + t] * v[4 * ii + t];
                else gq += tmp.du[ii][4 * k + t] * v[4 * jj + t] + tmp.du[jj][4 * k + t] * v[4 * ii + t];
            }
            tmp.u[k][s] = gq;
        }
    } else if (role == 1 && lane < 12) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            gv += g[8 + tri4_pack_sym(c, j)] * v[4 * ch + j];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c <= j) {
                int k = 28 + 2 * tri4_pack_ordered(c, j);
                gv += g[k] * u[4 * ch + j];
                gv += g[k + 1] * u[12 + 4 * ch + j];
            }
        }
        tmp.vt[lane] = gv;
    } else if (role == 2 && lane < 5) {
        cubic_grad_aligned(lane, pq, pp, mix, qq);
        fvec4* w = reinterpret_cast<fvec4*>(terms);
        w[lane] = fvec4{g[48] * pp, (2.0f * g[49]) * mix, g[50] * qq, 0.0f};
        w[5 + lane] = fvec4{g[49] * pp, (2.0f * g[50]) * mix, g[51] * qq, 0.0f};
    }
    __syncthreads_lm();
    if (role != 0) return;
    if (lane < 10) {
        fvec4 q03 = *reinterpret_cast<const fvec4*>(tmp.u[r]);
        fvec2 q45 = *reinterpret_cast<const fvec2*>(tmp.u[r] + 4);
        float gp = comp == 0 ? q03.w * inv_s2 : comp == 1 ? q45.x * inv_s2 :
                   comp == 2 ? (-q03.x - q03.y + 2.0f * q03.z) * inv_s6 :
                   comp == 3 ? q45.y * inv_s2 : (q03.x - q03.y) * inv_s2;
        const float* kt = terms + 4 * lane;
        fvec2 k01 = *reinterpret_cast<const fvec2*>(kt);
        float k2 = kt[2];
        tmp.gpq[r][comp] = ((gp + k01.x) + k01.y) + k2;
    }
    __syncwarp(0xffffffffu);
    if (lane < 12) {
        gv = tmp.vt[lane];
        XYZ p = q_row_aligned(pq, ch), q = q_row_aligned(pq + PQ_STRIDE, ch);
        XYZ xv = tmp.grad(c), yv = tmp.grad(c + 4);
        gv += p.x * xv.x + p.y * xv.y + p.z * xv.z + q.x * yv.x + q.y * yv.y + q.z * yv.z;
        tmp.vt[lane] = gv;
    } else {
        fvec2 wpv = *reinterpret_cast<const fvec2*>(wp2 + 2 * c);
        float gt = tmp.gpq[0][ch - 3] * wpv.x + tmp.gpq[1][ch - 3] * wpv.y;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            gt += g[18 + tri4_pack_sym(c, j)] * v[4 * ch + j];
        tmp.vt[lane] = gt;
    }
    __syncwarp(0xffffffffu);
    fvec4 av = *reinterpret_cast<const fvec4*>((ch < 3 ? a1 : a2) + 4 * c);
    fvec4 tv = *reinterpret_cast<const fvec4*>(tmp.vt + 4 * ch);
    float dm = tv.x * av.x + tv.y * av.y + tv.z * av.z + tv.w * av.w;
    float proj = sum_32(dm * m[lane]);
    if (valid) {
        out[lane] = dm * invp;
        if (!lane) out[41] = (g[61] - proj * invp) * (0.5f * invp);
        if (lane >= 1 && lane <= 6) out[41 + lane] = 0.0f;
    }
}

// Forward readout writing to Features<Stride> with optional F0 XOR bank-free slot permutation.
template<int Stride, bool CacheBwd = false, bool F0Xor = false>
DEVICE void fwd3_strided(
    float* red, const float* a1, const float* a2, const float* wp2,
    float mean0, float meanp, int lane, int aw,
    Features<Stride> feat, float* m, float* m0, float* vt, float* pq, float* u
) {
    #pragma clang fp contract(off)
    if (aw == 0) {
        float d0 = red[40], dp = red[41];
        float div0 = sqrtf(d0 + 0.25f), divp = sqrtf(dp + 0.25f);
        float inv_d0 = 1.0f / div0, inv_dp = 1.0f / divp;
        m[lane] = red[lane] * inv_dp;
        if (lane < 8) {
            float m0_c = red[32 + lane] * inv_d0;
            feat[f0_slot(lane, F0Xor)] = m0_c;
            m0[lane] = m0_c;
        } else if (lane == 8) {
            m0[8] = inv_d0; m0[9] = inv_dp;
            feat[f0_slot(60, F0Xor)] = div0 - mean0;
            feat[f0_slot(61, F0Xor)] = divp - meanp;
            feat[f0_slot(62, F0Xor)] = 0.0f;
            feat[f0_slot(63, F0Xor)] = 0.0f;
        }
        __syncwarp(0xffffffffu);
        {
            int r_vt = lane >> 2, c_vt = lane & 3;
            const float* Amat = (lane < 12) ? a1 : a2;
            fvec4 mv = *reinterpret_cast<const fvec4*>(&m[r_vt * 4]);
            vt[lane] = mv.x * Amat[0 * 4 + c_vt] + mv.y * Amat[1 * 4 + c_vt]
                     + mv.z * Amat[2 * 4 + c_vt] + mv.w * Amat[3 * 4 + c_vt];
        }
        __syncwarp(0xffffffffu);
        if (lane >= 20 && lane < 30) {
            int pq_idx = lane - 20;
            int r = (pq_idx >= 5) ? 1 : 0, comp = pq_idx - r * 5;
            fvec4 tv = *reinterpret_cast<const fvec4*>(&vt[12 + comp * 4]);
            pq[pq_slot(r, comp)] = tv.x * wp2[0 * 2 + r] + tv.y * wp2[1 * 2 + r]
                                 + tv.z * wp2[2 * 2 + r] + tv.w * wp2[3 * 2 + r];
        }
    }
    __syncthreads_lm();
    if (aw == 0) {
        if (lane < 24) {
            int r = (lane >= 12) ? 1 : 0, rem = lane - r * 12;
            int axis = rem >> 2, c = rem & 3;
            XYZ qr = q_row_aligned(pq + r * PQ_STRIDE, axis);
            u[lane] = qr.x * vt[0 * 4 + c] + qr.y * vt[1 * 4 + c] + qr.z * vt[2 * 4 + c];
        }
        __syncwarp(0xffffffffu);
        if (lane < 20) {
            int pair_idx = lane >> 1, r = lane & 1;
            int ca, cb; tri4_unpack(pair_idx, ca, cb);
            const float* ur = &u[r * 12];
            float dot = vt[0 * 4 + ca] * ur[0 * 4 + cb]
                      + vt[1 * 4 + ca] * ur[1 * 4 + cb]
                      + vt[2 * 4 + ca] * ur[2 * 4 + cb];
            feat[f0_slot(28 + lane, F0Xor)] = dot * ((ca == cb) ? c112 : c112_s2);
        } else if (lane < 28) {
            int k = lane - 20, r = k >> 2, c = k & 3;
            const float* ur = &u[r * 12];
            float ux = ur[0 * 4 + c], uy = ur[1 * 4 + c], uz = ur[2 * 4 + c];
            feat[f0_slot(52 + k, F0Xor)] = ux * ux + uy * uy + uz * uz;
        }
    } else if (aw == 1) {
        if (lane < 10) {
            int ca, cb; tri4_unpack(lane, ca, cb);
            float dot = vt[0 * 4 + ca] * vt[0 * 4 + cb]
                      + vt[1 * 4 + ca] * vt[1 * 4 + cb]
                      + vt[2 * 4 + ca] * vt[2 * 4 + cb];
            feat[f0_slot(8 + lane, F0Xor)] = (ca == cb) ? dot : (dot * rt2);
        } else if (lane < 20) {
            int idx = lane - 10; int ca, cb; tri4_unpack(idx, ca, cb);
            const float* tv = &vt[12];
            float dot = tv[0 * 4 + ca] * tv[0 * 4 + cb] + tv[1 * 4 + ca] * tv[1 * 4 + cb]
                      + tv[2 * 4 + ca] * tv[2 * 4 + cb] + tv[3 * 4 + ca] * tv[3 * 4 + cb]
                      + tv[4 * 4 + ca] * tv[4 * 4 + cb];
            feat[f0_slot(18 + idx, F0Xor)] = (ca == cb) ? dot : (dot * rt2);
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
        feat[f0_slot(48 + (lane - 24), F0Xor)] = val;
    } else if (CacheBwd && aw == 3) {
        float pp, mix, qq;
        cubic_grad_lockstep(lane, pq, pp, mix, qq);
        if (lane >= 3 && lane < 8) {
            int comp = lane - 3;
            red[24 + comp] = pp;
            red[32 + comp] = mix;
            red[40 + comp] = qq;
        }
        if (lane < 6) {
            int r = lane >= 3, axis = lane - 3 * r;
            XYZ qr = q_row_aligned(pq + r * PQ_STRIDE, axis);
            *reinterpret_cast<fvec4*>(red + 4 * lane) = fvec4{qr.x, qr.y, qr.z, 0.0f};
        }
    }
}

// Register-resident forward readout contracting A1/A2 and pre-composed (A2 @ WP2) in one pass.
template<int Stride, bool CacheBwd = false, bool F0Xor = false>
DEVICE void fwd3_contract(
    float* red, const float* a1, const float* a2, const float* wp2,
    float mean0, float meanp, int lane, int aw,
    Features<Stride> feat, float* m, float* m0, float* vt, float* pq, float* u, float angular, float scalar
) {
    #pragma clang fp contract(off)
    if (aw == 0) {
        float d0 = __shfl_sync(0xffffffffu, scalar, 8), dp = __shfl_sync(0xffffffffu, scalar, 9);
        float div0 = __musa_sqrt_f(d0 + 0.25f), divp = __musa_sqrt_f(dp + 0.25f);
        float inv_d0 = __musa_rcp_rn_f(div0), inv_dp = __musa_rcp_rn_f(divp);
        float unit = angular * inv_dp;
        (void)m;
        if (lane < 8) {
            float m0_c = scalar * inv_d0;
            feat[f0_slot(lane, F0Xor)] = m0_c;
            m0[lane] = m0_c;
        } else if (lane == 8) {
            m0[8] = inv_d0; m0[9] = inv_dp;
            feat[f0_slot(60, F0Xor)] = div0 - mean0;
            feat[f0_slot(61, F0Xor)] = divp - meanp;
            feat[f0_slot(62, F0Xor)] = 0.0f;
            feat[f0_slot(63, F0Xor)] = 0.0f;
        }
        fvec4 av = *reinterpret_cast<const fvec4*>((lane < 12 ? a1 : a2) + 4 * (lane & 3));
        float x0 = __shfl_sync(0xffffffffu, unit, 0, 4);
        float x1 = __shfl_sync(0xffffffffu, unit, 1, 4);
        float x2 = __shfl_sync(0xffffffffu, unit, 2, 4);
        float x3 = __shfl_sync(0xffffffffu, unit, 3, 4);
        float projected = (x0 * av.x + x1 * av.y + x2 * av.z + x3 * av.w);
        vt[lane] = projected;
        if (lane >= 20 && lane < 24) m0[12 + (lane & 3)] = projected;
        if (lane >= 12 && !(lane & 2)) {
            const int component = (lane - 12) >> 2, axis = lane & 1;
            const fvec4 w = *reinterpret_cast<const fvec4*>(wp2 + 4 * axis);
            pq[pq_slot(axis, component)] = (x0 * w.x + x1 * w.y + x2 * w.z + x3 * w.w);
        }
    }
    __syncthreads_lm();
    if (aw == 0) {
        if (lane < 24) {
            int r = (lane >= 12) ? 1 : 0, rem = lane - r * 12;
            int axis = rem >> 2, c = rem & 3;
            XYZ qr = q_row_aligned(pq + r * PQ_STRIDE, axis);
            u[lane] = qr.x * vt[0 * 4 + c] + qr.y * vt[1 * 4 + c] + qr.z * vt[2 * 4 + c];
        }
        __syncwarp(0xffffffffu);
        if (lane < 20) {
            int pair_idx = lane >> 1, r = lane & 1;
            int ca, cb; tri4_unpack(pair_idx, ca, cb);
            const float* ur = &u[r * 12];
            float dot = vt[0 * 4 + ca] * ur[0 * 4 + cb]
                      + vt[1 * 4 + ca] * ur[1 * 4 + cb]
                      + vt[2 * 4 + ca] * ur[2 * 4 + cb];
            feat[f0_slot(28 + lane, F0Xor)] = dot * ((ca == cb) ? c112 : c112_s2);
        } else if (lane < 28) {
            int k = lane - 20, r = k >> 2, c = k & 3;
            const float* ur = &u[r * 12];
            float ux = ur[0 * 4 + c], uy = ur[1 * 4 + c], uz = ur[2 * 4 + c];
            feat[f0_slot(52 + k, F0Xor)] = ux * ux + uy * uy + uz * uz;
        }
    } else if (aw == 1) {
        if (lane < 10) {
            int ca, cb; tri4_unpack(lane, ca, cb);
            float dot = vt[0 * 4 + ca] * vt[0 * 4 + cb]
                      + vt[1 * 4 + ca] * vt[1 * 4 + cb]
                      + vt[2 * 4 + ca] * vt[2 * 4 + cb];
            feat[f0_slot(8 + lane, F0Xor)] = (ca == cb) ? dot : (dot * rt2);
        } else if (lane < 20) {
            int idx = lane - 10; int ca, cb; tri4_unpack(idx, ca, cb);
            const float* tv = &vt[12];
            float dot = tv[0 * 4 + ca] * tv[0 * 4 + cb] + tv[1 * 4 + ca] * tv[1 * 4 + cb]
                      + tv[2 * 4 + ca] * tv[2 * 4 + cb] + tv[3 * 4 + ca] * tv[3 * 4 + cb]
                      + tv[4 * 4 + ca] * tv[4 * 4 + cb];
            feat[f0_slot(18 + idx, F0Xor)] = (ca == cb) ? dot : (dot * rt2);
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
        feat[f0_slot(48 + (lane - 24), F0Xor)] = val;
    } else if (CacheBwd && aw == 3) {
        float pp, mix, qq;
        cubic_grad_lockstep(lane, pq, pp, mix, qq);
        if (lane >= 3 && lane < 8) {
            int comp = lane - 3;
            red[24 + comp] = pp;
            red[32 + comp] = mix;
            red[40 + comp] = qq;
        }
        if (lane < 6) {
            int r = lane >= 3, axis = lane - 3 * r;
            XYZ qr = q_row_aligned(pq + r * PQ_STRIDE, axis);
            *reinterpret_cast<fvec4*>(red + 4 * lane) = fvec4{qr.x, qr.y, qr.z, 0.0f};
        }
    }
}

// 96-float (384 B) 16B-aligned scratch overlaying dead a[96]; out_buf overlays dead b[96].
struct alignas(16) FastRoScratch {
    float du[3][8];   // 24: offset 0..95
    float vt[32];     // 32: offset 96..223
    float gpq[2][8];  // 16: offset 224..287
    float q[2][8];    // 16: offset 288..351
    float m0g[8];     //  8: offset 352..383
};
static_assert(sizeof(FastRoScratch) == 96 * sizeof(float));

// Branchless register-shuffle du + q_grad
template<int Stride>
DEVICE void du_and_qgrad_branchless(int lane, Features<Stride> g, const float* v, const float* u_fwd,
                                    XYZ& du, float& gp, float& gq) {
    #pragma clang fp contract(off)
    const int ch = lane & 7, r = ch >> 2, c = ch & 3;
    XYZ vc = { v[c], v[4 + c], v[8 + c] };
    XYZ u_vec = { u_fwd[12 * r + c], u_fwd[12 * r + 4 + c], u_fwd[12 * r + 8 + c] };
    float w_u = 2.0f * g[52 + ch];
    du = { w_u * u_vec.x, w_u * u_vec.y, w_u * u_vec.z };
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        if (a <= c) {
            float k = g[28 + 2 * tri4_pack_ordered(a, c) + r] * (a == c ? c112 : c112_s2);
            du.x = fmaf(k, v[a], du.x);
            du.y = fmaf(k, v[4 + a], du.y);
            du.z = fmaf(k, v[8 + a], du.z);
        }
    }
    float qg0 = (du.x * vc.y + du.y * vc.x) * inv_s2;
    float qg1 = (du.y * vc.z + du.z * vc.y) * inv_s2;
    float qg2 = (-du.x * vc.x - du.y * vc.y + 2.0f * du.z * vc.z) * inv_s6;
    float qg3 = (du.x * vc.z + du.z * vc.x) * inv_s2;
    float qg4 = (du.x * vc.x - du.y * vc.y) * inv_s2;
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

// 1-Barrier 7-Warp Branchless RO_BWD_v2
DEVICE void reverse_1bar_7w_v2(gfloat* out, Features<1> g, const float* v, const float* pq,
                               float inv0, float invp, FastRoScratch& sc, float* out_buf,
                               int aw, int lane, bool valid,
                               const float* a1, const float* a2, const float* wp2,
                               const float* m, const float* m0, const float* u) {
    #pragma clang fp contract(off)
    const int c = lane & 3, b = lane & 7, ch = lane >> 2;
    float gv_pq = 0.0f;

    if (aw == 0) {
        float du_val = 0.0f;
        if (lane < 24) {
            int k = b >> 2, axis = lane >> 3;
            float z = u[12 * k + 4 * axis + c];
            du_val = 2.0f * g[52 + b] * z;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j <= c) du_val = fmaf(g[28 + 2 * tri4_pack_ordered(j, c) + k] * (j == c ? c112 : c112_s2), v[4 * axis + j], du_val);
        }
        float x0 = __shfl_sync(0xffffffffu, du_val, c);
        float x1 = __shfl_sync(0xffffffffu, du_val, 8 + c);
        float x2 = __shfl_sync(0xffffffffu, du_val, 16 + c);
        float y0 = __shfl_sync(0xffffffffu, du_val, 4 + c);
        float y1 = __shfl_sync(0xffffffffu, du_val, 12 + c);
        float y2 = __shfl_sync(0xffffffffu, du_val, 20 + c);
        if (lane < 12) {
            XYZ p = q_row_aligned(pq, ch), q = q_row_aligned(pq + PQ_STRIDE, ch);
            gv_pq = p.x * x0 + p.y * x1 + p.z * x2 + q.x * y0 + q.y * y1 + q.z * y2;
        }
    } else if (aw == 1) {
        XYZ du_tmp;
        float gp, gq;
        du_and_qgrad_branchless<1>(lane, g, v, u, du_tmp, gp, gq);
        if (lane >= 3 && lane < 8) {
            out_buf[48 + (lane - 3)] = gp;
            out_buf[56 + (lane - 3)] = gq;
        }
    } else if (aw == 2 && lane >= 12) {
        float gt = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            gt = fmaf((c == j ? 2.0f : rt2) * g[18 + tri4_pack_sym(c, j)], v[4 * ch + j], gt);
        sc.vt[lane] = gt;
    } else if (aw == 3) {
        float pp, mix, qq;
        cubic_grad_lockstep(lane, pq, pp, mix, qq);
        if (lane >= 3 && lane < 8) {
            fvec4 gb = *reinterpret_cast<const fvec4*>(g.data + 48);
            int comp = lane - 3;
            sc.gpq[0][comp] = 3.0f * gb.x * pp + 2.0f * (gb.y * rt3) * mix + (gb.z * rt3) * qq;
            sc.gpq[1][comp] = (gb.y * rt3) * pp + 2.0f * (gb.z * rt3) * mix + 3.0f * gb.w * qq;
        }
    } else if (aw == 4) {
        float prod = 0.0f;
        if (lane < 8) {
            float gv0 = g[lane];
            out_buf[32 + lane] = gv0 * inv0;
            prod = gv0 * m0[lane];
        }
        float scalar = sum_8(prod, 0xffffffffu);
        if (!lane) out_buf[40] = (g[60] - scalar * inv0) * (0.5f * inv0);
    } else if (aw == 5 && lane < 12) {
        float gv = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            gv = fmaf((c == j ? 2.0f : rt2) * g[8 + tri4_pack_sym(c, j)], v[4 * ch + j], gv);
        sc.vt[lane] = gv;
    } else if (aw == 6 && lane < 12) {
        float gu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c <= j) {
                int k = 28 + 2 * tri4_pack_ordered(c, j);
                float scale = (c == j) ? c112 : c112_s2;
                gu = fmaf(g[k] * scale, u[4 * ch + j], gu);
                gu = fmaf(g[k + 1] * scale, u[12 + 4 * ch + j], gu);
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
    (void)m;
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
    if (!lane) out_buf[41] = (g[61] - proj * invp) * (0.5f * invp);
    __syncwarp(0xffffffffu);
    if (valid && lane < 12) {
        reinterpret_cast<gvec4*>(out)[lane] = reinterpret_cast<const fvec4*>(out_buf)[lane];
    }
}

template<int D>
DEVICE float scatter_ord(float a, float b, int lane) {
    #pragma clang fp contract(off)
    bool high = (lane & D) != 0;
    float peer = __shfl_xor_sync(0xffffffffu, high ? a : b, D);
    return high ? (peer + b) : (a + peer);
}

// Surgical Pre-Scaled 7-warp 1-bar RO_BWD for G06-S Uber768 (STier-W29-02, strict 0-ULP).
DEVICE void du_and_qgrad_prescaled(int lane, Features<1> g, const float* v, const float* u_fwd,
                                   XYZ& du, float& gp, float& gq) {
    #pragma clang fp contract(off)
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
    float qg0 = (du.x * vc.y + du.y * vc.x) * inv_s2;
    float qg1 = (du.y * vc.z + du.z * vc.y) * inv_s2;
    float qg2 = (-du.x * vc.x - du.y * vc.y + 2.0f * du.z * vc.z) * inv_s6;
    float qg3 = (du.x * vc.z + du.z * vc.x) * inv_s2;
    float qg4 = (du.x * vc.x - du.y * vc.y) * inv_s2;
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

DEVICE void reverse_1bar_7w_prescaled(
    gfloat* out, Features<1> g, const float* v, const float* pq,
    float inv0, float invp, FastRoScratch& sc, float* out_buf,
    int aw, int lane, bool valid,
    const float* a1, const float* a2, const float* wp2,
    const float* m, const float* m0, const float* u
) {
    #pragma clang fp contract(off)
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
            gv_pq = p.x * x0 + p.y * x1 + p.z * x2 + q.x * y0 + q.y * y1 + q.z * y2;
        }
    } else if (aw == 1) {
        XYZ du_tmp;
        float gp, gq;
        du_and_qgrad_prescaled(lane, g, v, u, du_tmp, gp, gq);
        if (lane >= 3 && lane < 8) {
            out_buf[48 + (lane - 3)] = gp;
            out_buf[56 + (lane - 3)] = gq;
        }
    } else if (aw == 2 && lane >= 12) {
        float gt = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            gt = fmaf(g[18 + tri4_pack_sym(c, j)], v[4 * ch + j], gt);
        sc.vt[lane] = gt;
    } else if (aw == 3) {
        float pp, mix, qq;
        cubic_grad_lockstep(lane, pq, pp, mix, qq);
        if (lane >= 3 && lane < 8) {
            fvec4 gb = *reinterpret_cast<const fvec4*>(g.data + 48);
            int comp = lane - 3;
            sc.gpq[0][comp] = gb.x * pp + (2.0f * gb.y) * mix + gb.z * qq;
            sc.gpq[1][comp] = gb.y * pp + (2.0f * gb.z) * mix + gb.w * qq;
        }
    } else if (aw == 4) {
        float prod = 0.0f;
        if (lane < 8) {
            float gv0 = g[lane];
            out_buf[32 + lane] = gv0 * inv0;
            prod = gv0 * m0[lane];
        }
        float scalar = sum_8(prod, 0xffffffffu);
        if (!lane) out_buf[40] = (g[60] - scalar * inv0) * (0.5f * inv0);
    } else if (aw == 5 && lane < 12) {
        float gv = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            gv = fmaf(g[8 + tri4_pack_sym(c, j)], v[4 * ch + j], gv);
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
    (void)m;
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
    if (!lane) out_buf[41] = (g[61] - proj * invp) * (0.5f * invp);
    __syncwarp(0xffffffffu);
    if (valid && lane < 12) {
        reinterpret_cast<gvec4*>(out)[lane] = reinterpret_cast<const fvec4*>(out_buf)[lane];
    }
}

} // namespace stier_ro

// ============================================================================
// Shared K1 Helpers (1T/edge + 4T/edge w4 + 2T/edge w2)
// ============================================================================
namespace stier_k1 {

struct alignas(32) Edge8 {
    float partial[8][48];
};
struct alignas(16) Edge3 {
    float partial[3][48];
};

DEVICE void accum_edge_1te(
    bool keep, Word mask, int lane, int ti, int tj, int t,
    float dx, float dy, float dz, const uint64_t* desc, int cap,
    float (&acc_ang)[16], float (&acc_sc)[8], float& acc_d0, float& acc_dp
) {
    #pragma clang fp contract(off)
    (void)cap;
    if (!mask) return;
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto SCALE8 = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto SHIFT8 = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const int stride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    bool odd = lane & 1;
    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
    if (keep) {
        float q = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
        float r = sqrtf(q);
        float inv = 1.0f / r;
        ux = dx * inv; uy = dy * inv; uz = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u4 = u2 * u2;
        float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        float e2 = env * env;
        acc_d0 += e2; acc_dp += e2 * e2;
        float s;
        int bin = spline_bin_and_s(r, s);
        const gvec4* sp = SPLINE_TAB + bin * 8;
        int ij = 8 * (ti * t + tj);
        const gvec4* sc4 = reinterpret_cast<const gvec4*>(SCALE8 + ij);
        const gvec4* sh4 = reinterpret_cast<const gvec4*>(SHIFT8 + ij);
        fvec4 sc0 = sc4[0], sh0 = sh4[0];
        {
            fvec4 q0 = sp[0], q1 = sp[stride];
            float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
            float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
            float a0 = env * fmaf(r0, sc0.x, sh0.x);
            float a1 = env * fmaf(r1, sc0.y, sh0.y);
            acc_sc[0] += a0; acc_sc[1] += a1;
            ae0 = a0 * env; ae1 = a1 * env;
        }
        {
            fvec4 q2 = sp[2 * stride], q3 = sp[3 * stride];
            float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
            float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
            float a2 = env * fmaf(r2, sc0.z, sh0.z);
            float a3 = env * fmaf(r3, sc0.w, sh0.w);
            acc_sc[2] += a2; acc_sc[3] += a3;
            ae2 = a2 * env; ae3 = a3 * env;
        }
        fvec4 sc1 = sc4[stride], sh1 = sh4[stride];
        {
            fvec4 q4 = sp[4 * stride], q5 = sp[5 * stride];
            float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
            float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
            acc_sc[4] += env * fmaf(r4, sc1.x, sh1.x);
            acc_sc[5] += env * fmaf(r5, sc1.y, sh1.y);
        }
        {
            fvec4 q6 = sp[6 * stride], q7 = sp[7 * stride];
            float r6 = fmaf(fmaf(fmaf(q6.w, s, q6.z), s, q6.y), s, q6.x);
            float r7 = fmaf(fmaf(fmaf(q7.w, s, q7.z), s, q7.y), s, q7.x);
            acc_sc[6] += env * fmaf(r6, sc1.z, sh1.z);
            acc_sc[7] += env * fmaf(r7, sc1.w, sh1.w);
        }
    }
    float own0 = odd ? ae1 : ae0;
    float tx0  = odd ? ae0 : ae1;
    float own1 = odd ? ae3 : ae2;
    float tx1  = odd ? ae2 : ae3;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float h = harmonic_lane(l, ux, uy, uz);
        acc_ang[2 * l + 0] += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
        acc_ang[2 * l + 1] += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
    }
}

DEVICE void fold_1te(const float (&acc_ang)[16], const float (&acc_sc)[8],
                     float acc_d0, float acc_dp, int lane, float* partial_out) {
    #pragma clang fp contract(off)
    float a8[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) a8[l] = fold_pair_xor<2>(acc_ang[2 * l + 0], acc_ang[2 * l + 1], lane);
    float a4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) a4[k] = fold_pair_xor<4>(a8[2 * k + 0], a8[2 * k + 1], lane);
    float a2[2] = { fold_pair_xor<8>(a4[0], a4[1], lane), fold_pair_xor<8>(a4[2], a4[3], lane) };
    partial_out[lane] = fold_pair_xor<16>(a2[0], a2[1], lane);
    float s4[4] = {
        fold_pair_xor<1>(acc_sc[0], acc_sc[1], lane),
        fold_pair_xor<1>(acc_sc[2], acc_sc[3], lane),
        fold_pair_xor<1>(acc_sc[4], acc_sc[5], lane),
        fold_pair_xor<1>(acc_sc[6], acc_sc[7], lane)
    };
    float s2[2] = { fold_pair_xor<2>(s4[0], s4[1], lane), fold_pair_xor<2>(s4[2], s4[3], lane) };
    float s1 = fold_pair_xor<4>(s2[0], s2[1], lane);
    float d1_f = fold_pair_xor<1>(acc_d0, acc_dp, lane);
    d1_f += __shfl_xor_sync(0xffffffffu, d1_f, 2);
    d1_f += __shfl_xor_sync(0xffffffffu, d1_f, 4);
    float sd = fold_pair_xor<8>(s1, d1_f, lane);
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 10) partial_out[32 + lane] = sd;
}

DEVICE void moments_and_fold(
    bool keep, Word mask, int lane, int ti, int tj, int t,
    float dx, float dy, float dz, const uint64_t* desc, int cap,
    float* partial_out
) {
    #pragma clang fp contract(off)
    if (!mask) {
        partial_out[lane] = 0.0f;
        if (lane < 10) partial_out[32 + lane] = 0.0f;
        return;
    }
    float acc_ang[16] = {}, acc_sc[8] = {}, acc_d0 = 0.0f, acc_dp = 0.0f;
    accum_edge_1te(keep, mask, lane, ti, tj, t, dx, dy, dz, desc, cap, acc_ang, acc_sc, acc_d0, acc_dp);
    fold_1te(acc_ang, acc_sc, acc_d0, acc_dp, lane, partial_out);
}

// Warp-segmented width=4 4T/edge K1 (G06-S CAP<=64: 8 edges/warp x 8 warps/atom = ALL 24 warps active!)
DEVICE void moments_and_fold_4te_w4(
    bool keep_i, Word mask, int lane, int ti, int tj, int t,
    float dx, float dy, float dz, const uint64_t* desc, int cap,
    float* partial_out
) {
    #pragma clang fp contract(off)
    (void)cap;
    if (!mask) {
        partial_out[lane] = 0.0f;
        if (lane < 10) partial_out[32 + lane] = 0.0f;
        return;
    }
    const int g = lane & 3, edge_idx = lane >> 2;
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto SCALE8 = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto SHIFT8 = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const int stride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float sc_lo = 0.0f, sc_hi = 0.0f, den = 0.0f, ae_lo = 0.0f, ae_hi = 0.0f;
    if (keep_i) {
        float q = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
        float r = sqrtf(q);
        float inv = 1.0f / r;
        ux = dx * inv; uy = dy * inv; uz = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u4 = u2 * u2;
        float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        float e2 = env * env;
        if (g == 0) den = e2;
        else if (g == 1) den = e2 * e2;
        float s;
        int bin = spline_bin_and_s(r, s);
        const gvec4* sp = SPLINE_TAB + bin * 8;
        int c0 = 2 * g, c1 = c0 + 1;
        int ij = 8 * (ti * t + tj);
        fvec4 q0 = sp[c0 * stride], q1 = sp[c1 * stride];
        float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
        float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
        sc_lo = env * fmaf(r0, SCALE8[ij + c0], SHIFT8[ij + c0]);
        sc_hi = env * fmaf(r1, SCALE8[ij + c1], SHIFT8[ij + c1]);
        ae_lo = sc_lo * env;
        ae_hi = sc_hi * env;
    }
    float ae0 = __shfl_sync(0xffffffffu, ae_lo, 0, 4);
    float ae1 = __shfl_sync(0xffffffffu, ae_hi, 0, 4);
    float ae2 = __shfl_sync(0xffffffffu, ae_lo, 1, 4);
    float ae3 = __shfl_sync(0xffffffffu, ae_hi, 1, 4);

    sc_lo += __shfl_xor_sync(0xffffffffu, sc_lo, 4);
    sc_lo += __shfl_xor_sync(0xffffffffu, sc_lo, 8);
    sc_lo += __shfl_xor_sync(0xffffffffu, sc_lo, 16);
    sc_hi += __shfl_xor_sync(0xffffffffu, sc_hi, 4);
    sc_hi += __shfl_xor_sync(0xffffffffu, sc_hi, 8);
    sc_hi += __shfl_xor_sync(0xffffffffu, sc_hi, 16);
    den   += __shfl_xor_sync(0xffffffffu, den, 4);
    den   += __shfl_xor_sync(0xffffffffu, den, 8);
    den   += __shfl_xor_sync(0xffffffffu, den, 16);
    if (edge_idx == 0) {
        partial_out[32 + 2 * g] = sc_lo;
        partial_out[32 + 2 * g + 1] = sc_hi;
        if (g < 2) partial_out[40 + g] = den;
    }

    float h0 = keep_i ? harmonic_lane(2 * g, ux, uy, uz) : 0.0f;
    float h1 = keep_i ? harmonic_lane(2 * g + 1, ux, uy, uz) : 0.0f;
    float a4[4] = {
        fold_pair_xor<4>(h0 * ae0, h0 * ae1, lane),
        fold_pair_xor<4>(h0 * ae2, h0 * ae3, lane),
        fold_pair_xor<4>(h1 * ae0, h1 * ae1, lane),
        fold_pair_xor<4>(h1 * ae2, h1 * ae3, lane)
    };
    float a2[2] = { fold_pair_xor<8>(a4[0], a4[1], lane), fold_pair_xor<8>(a4[2], a4[3], lane) };
    float aval = fold_pair_xor<16>(a2[0], a2[1], lane);
    int c_out = edge_idx & 3;
    int l_out = 2 * g + (edge_idx >> 2);
    partial_out[4 * l_out + c_out] = aval;
}

// Warp-segmented width=2 2T/edge K1 (A08-S CAP<=128: P8 basis swap + FP32 SFU root/rcp, +9.98% MD!)
DEVICE void moments_and_fold_2te_w2(
    bool keep_i, Word mask, int lane, int ti, int tj, int t,
    float dx, float dy, float dz, const uint64_t* desc, int cap,
    float* partial_out
) {
    #pragma clang fp contract(off)
    (void)cap;
    if (!mask) {
        partial_out[lane] = 0.0f;
        if (lane < 10) partial_out[32 + lane] = 0.0f;
        return;
    }
    const int g = lane & 1, edge_idx = lane >> 1;
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto SCALE8 = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto SHIFT8 = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const int stride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float den = 0.f, env = 0.f, val0 = 0.f, val1 = 0.f, val2 = 0.f, val3 = 0.f;
    if (keep_i) {
        float q = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
        float r = __musa_sqrt_f(q);
        float inv = __musa_rcp_rn_f(r);
        ux = dx * inv; uy = dy * inv; uz = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u4 = u2 * u2;
        env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        float e2 = env * env;
        den = (g == 0) ? e2 : (e2 * e2);
        float s;
        int bin = stier_ro::am2_bin(r, s);
        const gvec4* sp = SPLINE_TAB + bin * 8;
        const int ij = 8 * (ti * t + tj);
        fvec4 cv0 = reinterpret_cast<const gvec4*>(SCALE8 + ij + 0)[g * stride];
        fvec4 sv0 = reinterpret_cast<const gvec4*>(SHIFT8 + ij + 0)[g * stride];
        fvec4 w0 = sp[(4 * g + 0) * stride];
        fvec4 w1 = sp[(4 * g + 1) * stride];
        fvec4 w2 = sp[(4 * g + 2) * stride];
        fvec4 w3 = sp[(4 * g + 3) * stride];
        float t0 = fmaf(fmaf(fmaf(w0.w, s, w0.z), s, w0.y), s, w0.x);
        val0 = env * fmaf(t0, cv0[0], sv0[0]);
        float t1 = fmaf(fmaf(fmaf(w1.w, s, w1.z), s, w1.y), s, w1.x);
        val1 = env * fmaf(t1, cv0[1], sv0[1]);
        float t2 = fmaf(fmaf(fmaf(w2.w, s, w2.z), s, w2.y), s, w2.x);
        val2 = env * fmaf(t2, cv0[2], sv0[2]);
        float t3 = fmaf(fmaf(fmaf(w3.w, s, w3.z), s, w3.y), s, w3.x);
        val3 = env * fmaf(t3, cv0[3], sv0[3]);
    }
    const bool high = (g & 1) != 0;
    float other0 = __shfl_xor_sync(0xffffffffu, high ? val0 : val2, 1);
    val0 = high ? other0 : val0;
    val2 = high ? val2 : other0;
    float other1 = __shfl_xor_sync(0xffffffffu, high ? val1 : val3, 1);
    val1 = high ? other1 : val1;
    val3 = high ? val3 : other1;
    const int first = 2 * g;
    float scalar = fold_pair_xor<4>(fold_pair_xor<2>(val0, val1, lane), fold_pair_xor<2>(val2, val3, lane), lane);
    scalar += __shfl_xor_sync(0xffffffffu, scalar, 8);
    scalar += __shfl_xor_sync(0xffffffffu, scalar, 16);
    den += __shfl_xor_sync(0xffffffffu, den, 2);
    den += __shfl_xor_sync(0xffffffffu, den, 4);
    den += __shfl_xor_sync(0xffffffffu, den, 8);
    den += __shfl_xor_sync(0xffffffffu, den, 16);
    if (edge_idx < 4) partial_out[32 + first + (edge_idx % 2) + 4 * (edge_idx / 2)] = scalar;
    if (!edge_idx && g < 2) partial_out[40 + g] = den;
    float amp0 = keep_i ? val0 * env : 0.f;
    float amp1 = keep_i ? val1 * env : 0.f;
    float h0 = keep_i ? harmonic_lane(0, ux, uy, uz) : 0.f;
    float h1 = keep_i ? harmonic_lane(1, ux, uy, uz) : 0.f;
    float h2 = keep_i ? harmonic_lane(2, ux, uy, uz) : 0.f;
    float h3 = keep_i ? harmonic_lane(3, ux, uy, uz) : 0.f;
    float h4 = keep_i ? harmonic_lane(4, ux, uy, uz) : 0.f;
    float h5 = keep_i ? harmonic_lane(5, ux, uy, uz) : 0.f;
    float h6 = keep_i ? harmonic_lane(6, ux, uy, uz) : 0.f;
    float h7 = keep_i ? harmonic_lane(7, ux, uy, uz) : 0.f;
    float moment = fold_pair_xor<16>(
        fold_pair_xor<8>(
            fold_pair_xor<4>(fold_pair_xor<2>(h0 * amp0, h0 * amp1, lane), fold_pair_xor<2>(h1 * amp0, h1 * amp1, lane), lane),
            fold_pair_xor<4>(fold_pair_xor<2>(h2 * amp0, h2 * amp1, lane), fold_pair_xor<2>(h3 * amp0, h3 * amp1, lane), lane),
            lane),
        fold_pair_xor<8>(
            fold_pair_xor<4>(fold_pair_xor<2>(h4 * amp0, h4 * amp1, lane), fold_pair_xor<2>(h5 * amp0, h5 * amp1, lane), lane),
            fold_pair_xor<4>(fold_pair_xor<2>(h6 * amp0, h6 * amp1, lane), fold_pair_xor<2>(h7 * amp0, h7 * amp1, lane), lane),
            lane),
        lane);
    partial_out[4 * (edge_idx / 2) + first + (edge_idx % 2)] = moment;
}

} // namespace stier_k1

// ============================================================================
// Shared 768T P8 B=3 Front Helpers (Units 1, 3, 4)
// ============================================================================
namespace stier_front768 {

struct alignas(32) NodeB3 {
    float feat[64], a[96], b[96], m[32], m0[16], vt[32], pq[20], u[24];
    float pad_[4]; // 384 floats = 1,536 B (0 mod 32, matches Edge8!)
};
union alignas(32) AtomB3 {
    stier_k1::Edge8 edge;
    NodeB3 node;
};
struct alignas(32) FrontB3Lms {
    AtomB3 atoms[3];       // 4,608 B
    float a1[16], a2[16], wp2[8]; // 160 B
    float ta1[16], ta2[16], twp2[8]; // 160 B (transposed A1/A2 and pre-composed A2 @ WP2)
    float red[3][48];      // 576 B
    int counts[3][8];      // 96 B (2 x ivec4 per atom -> 100% 16B aligned!)
    int ti[4];             // 16 B
};
static_assert(sizeof(FrontB3Lms) + 16 <= 8192);

template<int K, int Out, int LayerOff, bool Xor1 = false>
DEVICE float layer_p8_b3_xor(
    const AtomB3 (&atoms)[3], const gvec4* __restrict__ W_P8, fvec4 q0, fvec4 q1,
    int part, int lane, int tid, int stride, bool use_b, bool use_feat
) {
    #pragma clang fp contract(off)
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
    } else if constexpr (Xor1) {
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
    } else {
        x0 += part * Span4; x1 += part * Span4; x2 += part * Span4;
        fvec4 q2 = W_P8[LayerOff + tid + (2 * stride) * KStep];
        fvec4 v0 = x0[0], v1 = x1[0], v2 = x2[0];
        z0 = fmaf(v0.x, q0.x, z0); z1 = fmaf(v1.x, q0.x, z1); z2 = fmaf(v2.x, q0.x, z2);
        z0 = fmaf(v0.y, q0.y, z0); z1 = fmaf(v1.y, q0.y, z1); z2 = fmaf(v2.y, q0.y, z2);
        z0 = fmaf(v0.z, q0.z, z0); z1 = fmaf(v1.z, q0.z, z1); z2 = fmaf(v2.z, q0.z, z2);
        z0 = fmaf(v0.w, q0.w, z0); z1 = fmaf(v1.w, q0.w, z1); z2 = fmaf(v2.w, q0.w, z2);
        v0 = x0[stride]; v1 = x1[stride]; v2 = x2[stride];
        z0 = fmaf(v0.x, q1.x, z0); z1 = fmaf(v1.x, q1.x, z1); z2 = fmaf(v2.x, q1.x, z2);
        z0 = fmaf(v0.y, q1.y, z0); z1 = fmaf(v1.y, q1.y, z1); z2 = fmaf(v2.y, q1.y, z2);
        z0 = fmaf(v0.z, q1.z, z0); z1 = fmaf(v1.z, q1.z, z1); z2 = fmaf(v2.z, q1.z, z2);
        z0 = fmaf(v0.w, q1.w, z0); z1 = fmaf(v1.w, q1.w, z1); z2 = fmaf(v2.w, q1.w, z2);
        v0 = x0[2 * stride]; v1 = x1[2 * stride]; v2 = x2[2 * stride];
        z0 = fmaf(v0.x, q2.x, z0); z1 = fmaf(v1.x, q2.x, z1); z2 = fmaf(v2.x, q2.x, z2);
        z0 = fmaf(v0.y, q2.y, z0); z1 = fmaf(v1.y, q2.y, z1); z2 = fmaf(v2.y, q2.y, z2);
        z0 = fmaf(v0.z, q2.z, z0); z1 = fmaf(v1.z, q2.z, z1); z2 = fmaf(v2.z, q2.z, z2);
        z0 = fmaf(v0.w, q2.w, z0); z1 = fmaf(v1.w, q2.w, z1); z2 = fmaf(v2.w, q2.w, z2);
    }
    float ab = stier_ro::scatter_ord<4>(z0, z1, lane);
    float c = z2 + __shfl_xor_sync(0xffffffffu, z2, 4);
    float abc = stier_ro::scatter_ord<8>(ab, c, lane);
    abc += __shfl_xor_sync(0xffffffffu, abc, 16);
    return abc;
}

// Wave-15/16B B=3 Front: K1Mode=0 (wpre CAP<=256), K1Mode=1 (k1p4_w4 CAP<=64), K1Mode=2 (k1p2_w2 CAP<=128).
// Uses 3-warp fwd3_strided + F0Xor + layer_p8_b3_xor + ro7w!
template<int K1Mode, bool Xor1 = false>
DEVICE void front_768t_b3_w15(
    FrontB3Lms& F, const double* x, const int32_t* atype, const int32_t* nbr, const int32_t* cnt,
    const double* shifts, const uint64_t* desc, int32_t* err,
    float fb3, float mean0, float meanp, int n, int t, int cap, int ns
) {
    #pragma clang fp contract(off)
    (void)fb3;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int a = warp >> 3, aw = warp & 7;
    float angular = 0.0f, scalar = 0.0f;
    int base = 3 * blockIdx.x, i = base + a;
    if (tid < 16) {
        const int local_i = tid;
        float coef = desc_ptr<const gfloat*>(desc, DESC_A1)[local_i];
        F.a1[local_i] = coef;
        F.ta1[4 * (local_i & 3) + (local_i >> 2)] = coef;
    } else if (tid < 32) {
        const int local_i = tid - 16;
        float coef = desc_ptr<const gfloat*>(desc, DESC_A2)[local_i];
        F.a2[local_i] = coef;
        F.ta2[4 * (local_i & 3) + (local_i >> 2)] = coef;
    } else if (tid < 40) {
        const int local_i = tid - 32;
        float coef = desc_ptr<const gfloat*>(desc, DESC_WP2)[local_i];
        F.wp2[local_i] = coef;
        const int c = local_i >> 1, q = local_i & 1;
        const fvec4 av = *reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, DESC_A2) + 4 * c);
        const gfloat* w = desc_ptr<const gfloat*>(desc, DESC_WP2) + q;
        F.twp2[4 * q + c] = fmaf(av.x, w[0], fmaf(av.y, w[2], fmaf(av.z, w[4], av.w * w[6])));
    } else if (tid < 43) {
        int ia = base + (tid - 40);
        int tia = (ia < n) ? atype[ia] : 0;
        if (ia < n && Word(tia) >= Word(t)) { atomicMax(err, 3); tia = 0; }
        F.ti[tid - 40] = tia;
    }
    int ti = (i < n) ? atype[i] : 0;
    int count = (i < n) ? cnt[i] : 0;
    if (i < n && (Word(ti) >= Word(t) || Word(count) > Word(cap))) {
        if (aw == 0 && !lane) atomicMax(err, 3);
        ti = count = 0;
    }
    const int64_t row = int64_t(i) * cap;

    constexpr int FastCap = (K1Mode == 1) ? 64 : (K1Mode == 2) ? 128 : 256;
    if (Word(cap) > Word(FastCap)) {
        if (!tid) atomicMax(err, 3);
        return;
    }
    if constexpr (K1Mode != 0) {
        constexpr int GShift = (K1Mode == 1) ? 2 : 1;
        constexpr int GWidth = 1 << GShift;
        constexpr int GMask  = GWidth - 1;
        constexpr int EdgesPerWarp = 32 >> GShift;
        const int g = lane & GMask, edge_idx = lane >> GShift, src = lane & ~GMask;
        bool keep_own = false;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        Word tag = 0;
        if (g == 0) {
            int e = aw * EdgesPerWarp + edge_idx;
            if (i < n && e < count) {
                Word raw = Word(nbr[row + e]);
                int j = raw >> 10, sid = raw & 1023;
                if (j < n && sid < ns) {
                    double da = (x[3LL*j] - x[3LL*i]) + shifts[3LL*sid];
                    double db = (x[3LL*j+1] - x[3LL*i+1]) + shifts[3LL*sid+1];
                    double dc = (x[3LL*j+2] - x[3LL*i+2]) + shifts[3LL*sid+2];
                    double r2 = da*da + db*db + dc*dc;
                    if (r2 > 0.0 && r2 <= 36.0) {
                        keep_own = true;
                        dx = float(da); dy = float(db); dz = float(dc);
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
        if (!aw && keep_own) {
            desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + rank] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
        }
        const bool keep_i = ((mask >> src) & 1u) != 0;
        float bdx = __shfl_sync(0xffffffffu, dx, 0, GWidth);
        float bdy = __shfl_sync(0xffffffffu, dy, 0, GWidth);
        float bdz = __shfl_sync(0xffffffffu, dz, 0, GWidth);
        int   btj = __shfl_sync(0xffffffffu, tj, 0, GWidth);
        if constexpr (K1Mode == 1) {
            stier_k1::moments_and_fold_4te_w4(keep_i, mask, lane, ti, btj, t, bdx, bdy, bdz, desc, cap, F.atoms[a].edge.partial[aw]);
        } else if constexpr (K1Mode == 2) {
            stier_k1::moments_and_fold_2te_w2(keep_i, mask, lane, ti, btj, t, bdx, bdy, bdz, desc, cap, F.atoms[a].edge.partial[aw]);
        }
        __syncthreads_lm();
        if (aw >= 1 && keep_own) {
            stier_vec::ivec4 c03 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a]);
            stier_vec::ivec4 c47 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a] + 4);
            int prefix = c03.x
                + ((aw >= 2) ? c03.y : 0) + ((aw >= 3) ? c03.z : 0) + ((aw >= 4) ? c03.w : 0)
                + ((aw >= 5) ? c47.x : 0) + ((aw >= 6) ? c47.y : 0) + ((aw == 7) ? c47.z : 0);
            desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + prefix + rank] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
        }
        if (aw == 0 && !lane && i < n) {
            stier_vec::ivec4 c03 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a]);
            stier_vec::ivec4 c47 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a] + 4);
            desc_ptr<gint32*>(desc, DESC_ACT_CNT)[i] = (c03.x + c03.y + c03.z + c03.w) + (c47.x + c47.y + c47.z + c47.w);
        }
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
    } else {
        const int n_k1w = (cap <= 64) ? 2 : (cap <= 128) ? 4 : (cap <= 160) ? 5 : (cap <= 192) ? 6 : 8;
        bool keep = false;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        Word tag = 0, mask = 0;
        if (aw < n_k1w) {
            int e = aw * 32 + lane;
            if (i < n && e < count) {
                Word raw = Word(nbr[row + e]);
                int j = raw >> 10, sid = raw & 1023;
                if (j < n && sid < ns) {
                    double da = (x[3LL*j] - x[3LL*i]) + shifts[3LL*sid];
                    double db = (x[3LL*j+1] - x[3LL*i+1]) + shifts[3LL*sid+1];
                    double dc = (x[3LL*j+2] - x[3LL*i+2]) + shifts[3LL*sid+2];
                    double r2 = da*da + db*db + dc*dc;
                    if (r2 > 0.0 && r2 <= 36.0) {
                        keep = true;
                        dx = float(da); dy = float(db); dz = float(dc);
                        tj = atype[j];
                        if (Word(tj) >= Word(t)) { atomicMax(err, 3); tj = 0; }
                        tag = raw | (Word(tj) << 24);
                    }
                } else atomicMax(err, 3);
            }
            mask = __ballot_sync(0xffffffffu, keep);
            if (!lane) F.counts[a][aw] = __popc(mask);
            if (aw == 0 && keep) {
                int dst = __popc(mask & ((1u << lane) - 1));
                desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + dst] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
            }
            stier_k1::moments_and_fold(keep, mask, lane, ti, tj, t, dx, dy, dz, desc, cap, F.atoms[a].edge.partial[aw]);
        } else if (!lane) {
            F.counts[a][aw] = 0;
        }
        __syncthreads_lm();
        if (aw >= 1 && aw < n_k1w && keep) {
            stier_vec::ivec4 c03 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a]);
            int prefix = c03.x + ((aw >= 2) ? c03.y : 0) + ((aw >= 3) ? c03.z : 0) + ((aw >= 4) ? c03.w : 0);
            if (n_k1w > 4 && aw >= 5) {
                stier_vec::ivec4 c47 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a] + 4);
                prefix += c47.x + ((aw >= 6) ? c47.y : 0) + ((aw == 7) ? c47.z : 0);
            }
            int dst = prefix + __popc(mask & ((1u << lane) - 1));
            desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + dst] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
        }
        if (aw == 0 && !lane && i < n) {
            stier_vec::ivec4 c03 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a]);
            int tot = c03.x + c03.y + ((n_k1w > 2) ? (c03.z + c03.w) : 0);
            if (n_k1w > 4) {
                stier_vec::ivec4 c47 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a] + 4);
                tot += c47.x + c47.y + c47.z + c47.w;
            }
            desc_ptr<gint32*>(desc, DESC_ACT_CNT)[i] = tot;
        }
        if (aw == 0) {
            float v = F.atoms[a].edge.partial[0][lane] + F.atoms[a].edge.partial[1][lane];
            if (n_k1w > 2) v += F.atoms[a].edge.partial[2][lane] + F.atoms[a].edge.partial[3][lane];
            if (n_k1w > 4) {
                for (int pw = 4; pw < n_k1w; ++pw) v += F.atoms[a].edge.partial[pw][lane];
            }
            F.red[a][lane] = v;
            if (lane < 10) {
                float sv = F.atoms[a].edge.partial[0][32 + lane] + F.atoms[a].edge.partial[1][32 + lane];
                if (n_k1w > 2) sv += F.atoms[a].edge.partial[2][32 + lane] + F.atoms[a].edge.partial[3][32 + lane];
                if (n_k1w > 4) {
                    for (int pw = 4; pw < n_k1w; ++pw) sv += F.atoms[a].edge.partial[pw][32 + lane];
                }
                F.red[a][32 + lane] = sv;
            } else if (lane < 16) {
                F.red[a][32 + lane] = 0.0f;
            }
            __syncwarp(0xffffffffu);
        }
    }

    auto& sa = F.atoms[a].node;
    if constexpr (K1Mode != 0) {
        stier_ro::fwd3_contract<1, false, true>(
            F.red[a], F.ta1, F.ta2, F.twp2, mean0, meanp, lane, aw,
            Features<1>{sa.feat}, sa.m, sa.m0, sa.vt, sa.pq, sa.u, angular, scalar);
    } else {
        stier_ro::fwd3_strided<1, false, true>(
            F.red[a], F.a1, F.a2, F.wp2, mean0, meanp, lane, aw,
            Features<1>{sa.feat}, sa.m, sa.m0, sa.vt, sa.pq, sa.u);
    }
    const int dstride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    const gvec4* W_P8 = desc_ptr<const gvec4*>(desc, DESC_F_EDGE);
    fvec4 q0 = W_P8[tid];
    fvec4 q1 = W_P8[tid + dstride * 768];
    __syncthreads_lm();

    const int part = lane >> 2;
    const int col = warp * 4 + (lane & 3);
    const int col_w = Xor1 ? (col ^ 1) : col;
    const bool act_owner = (part < 3);
    float d0 = 0.0f, d1 = 0.0f, skip = 0.0f;

    float z = layer_p8_b3_xor<64, 96, 0>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, true);
    q0 = W_P8[1536 + tid];
    q1 = W_P8[1536 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_B0_TYPE)[int64_t(F.ti[part]) * 96 + col];
        float sig = (K1Mode == 2) ? fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f) : sigmoid_fast(z);
        F.atoms[part].node.a[col_w] = z * sig;
        d0 = sig * (1.0f + z * (1.0f - sig));
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 1536, Xor1>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
    q0 = W_P8[3840 + tid];
    q1 = W_P8[3840 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FB1)[col];
        float sig = (K1Mode == 2) ? fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f) : sigmoid_fast(z);
        F.atoms[part].node.b[col_w] = z * sig + F.atoms[part].node.a[col_w];
        d1 = sig * (1.0f + z * (1.0f - sig));
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 3840, Xor1>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, true, false);
    q0 = W_P8[6144 + tid];
    q1 = W_P8[6144 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FB2)[col];
        float sig = (K1Mode == 2) ? fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f) : sigmoid_fast(z);
        float w3 = desc_ptr<const gfloat*>(desc, DESC_FW3)[col];
        F.atoms[part].node.a[col_w] = w3 * (sig * (1.0f + z * (1.0f - sig)));
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 6144, Xor1>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
    q0 = W_P8[8448 + tid];
    q1 = W_P8[8448 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FW3)[col];
        skip = z;
        F.atoms[part].node.b[col_w] = z * d1;
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 8448, Xor1>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, true, false);
    if (warp < 16) {
        q0 = W_P8[10752 + tid];
        q1 = W_P8[10752 + tid + dstride * 512];
    }
    if (act_owner) {
        F.atoms[part].node.a[col_w] = (z + skip) * d0;
    }
    __syncthreads_lm();

    if (warp < 16) {
        z = layer_p8_b3_xor<96, 64, 10752, Xor1>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
        if (act_owner) {
            F.atoms[part].node.feat[col] = z;
        }
    }
    __syncthreads_lm();

    int out_i = (i < n) ? i : base;
    gfloat* out_ptr = desc_ptr<gfloat*>(desc, DESC_G_RED) + int64_t(out_i) * 48;
    stier_ro::reverse_1bar_7w_v2(
        out_ptr, Features<1>{sa.feat}, sa.vt, sa.pq, sa.m0[8], sa.m0[9],
        *reinterpret_cast<stier_ro::FastRoScratch*>(sa.a), sa.b, aw, lane, i < n,
        F.a1, F.a2, F.wp2, sa.m, sa.m0, sa.u);
}

// v18 G06-S 4TE paired basis-exchange + SFU front moment fold (p8_solid / 2776c92).
DEVICE void moments_and_fold_4te_w4_am2(
    bool keep_i, Word mask, int lane, int ti, int tj, int t,
    float dx, float dy, float dz, const uint64_t* desc, int cap,
    float* partial_out
) {
    #pragma clang fp contract(off)
    (void)cap;
    if (!mask) {
        partial_out[lane] = 0.0f;
        if (lane < 10) partial_out[32 + lane] = 0.0f;
        return;
    }
    const int g = lane & 3, edge_idx = lane >> 2;
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto SCALE8 = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto SHIFT8 = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const int stride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float den = 0.0f, env = 0.0f, val0 = 0.0f, val1 = 0.0f;
    if (keep_i) {
        float q = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
        float r = __musa_sqrt_f(q);
        float inv = __musa_rcp_rn_f(r);
        ux = dx * inv; uy = dy * inv; uz = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u4 = u2 * u2;
        env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        float e2 = env * env;
        if (g == 0) den = e2;
        else if (g == 1) den = e2 * e2;
        float s;
        int bin = stier_ro::am2_bin(r, s);
        const gvec4* sp = SPLINE_TAB + bin * 8;
        const int ij = 8 * (ti * t + tj);
        fvec2 cv0 = reinterpret_cast<const gvec2*>(SCALE8 + ij + 0)[g * stride];
        fvec2 sv0 = reinterpret_cast<const gvec2*>(SHIFT8 + ij + 0)[g * stride];
        fvec4 w0 = sp[(2 * g + 0) * stride];
        fvec4 w1 = sp[(2 * g + 1) * stride];
        float t0 = fmaf(fmaf(fmaf(w0.w, s, w0.z), s, w0.y), s, w0.x);
        val0 = env * fmaf(t0, cv0[0], sv0[0]);
        float t1 = fmaf(fmaf(fmaf(w1.w, s, w1.z), s, w1.y), s, w1.x);
        val1 = env * fmaf(t1, cv0[1], sv0[1]);
    }
    const bool high = (g & 2) != 0;
    float other0 = __shfl_xor_sync(0xffffffffu, high ? val0 : val1, 2);
    val0 = high ? other0 : val0;
    val1 = high ? val1 : other0;
    const int first = ((g & 1) * 2 + (g >> 1));
    float scalar = fold_pair_xor<4>(val0, val1, lane);
    scalar += __shfl_xor_sync(0xffffffffu, scalar, 8);
    scalar += __shfl_xor_sync(0xffffffffu, scalar, 16);
    den += __shfl_xor_sync(0xffffffffu, den, 4);
    den += __shfl_xor_sync(0xffffffffu, den, 8);
    den += __shfl_xor_sync(0xffffffffu, den, 16);
    if (edge_idx < 2) partial_out[32 + first + 4 * edge_idx] = scalar;
    if (!edge_idx && g < 2) partial_out[40 + g] = den;
    float amp0 = keep_i ? val0 * env : 0.0f;
    float h0 = keep_i ? harmonic_lane(0, ux, uy, uz) : 0.0f;
    float h1 = keep_i ? harmonic_lane(1, ux, uy, uz) : 0.0f;
    float h2 = keep_i ? harmonic_lane(2, ux, uy, uz) : 0.0f;
    float h3 = keep_i ? harmonic_lane(3, ux, uy, uz) : 0.0f;
    float h4 = keep_i ? harmonic_lane(4, ux, uy, uz) : 0.0f;
    float h5 = keep_i ? harmonic_lane(5, ux, uy, uz) : 0.0f;
    float h6 = keep_i ? harmonic_lane(6, ux, uy, uz) : 0.0f;
    float h7 = keep_i ? harmonic_lane(7, ux, uy, uz) : 0.0f;
    float moment = fold_pair_xor<16>(
        fold_pair_xor<8>(
            fold_pair_xor<4>(h0 * amp0, h1 * amp0, lane),
            fold_pair_xor<4>(h2 * amp0, h3 * amp0, lane), lane),
        fold_pair_xor<8>(
            fold_pair_xor<4>(h4 * amp0, h5 * amp0, lane),
            fold_pair_xor<4>(h6 * amp0, h7 * amp0, lane), lane),
        lane);
    partial_out[4 * edge_idx + first] = moment;
}

DEVICE void front_768t_b3_g06s_surg(
    FrontB3Lms& F, const double* x, const int32_t* atype, const int32_t* nbr, const int32_t* cnt,
    const double* shifts, const uint64_t* desc, int32_t* err,
    float fb3, float mean0, float meanp, int n, int t, int cap, int ns
) {
    #pragma clang fp contract(off)
    (void)fb3;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int a = warp >> 3, aw = warp & 7;
    float angular = 0.0f, scalar = 0.0f;
    int base = 3 * blockIdx.x, i = base + a;
    if (tid < 16) {
        const int local_i = tid;
        float coef = desc_ptr<const gfloat*>(desc, DESC_A1)[local_i];
        F.a1[local_i] = coef;
        F.ta1[4 * (local_i & 3) + (local_i >> 2)] = coef;
    } else if (tid < 32) {
        const int local_i = tid - 16;
        float coef = desc_ptr<const gfloat*>(desc, DESC_A2)[local_i];
        F.a2[local_i] = coef;
        F.ta2[4 * (local_i & 3) + (local_i >> 2)] = coef;
    } else if (tid < 40) {
        const int local_i = tid - 32;
        float coef = desc_ptr<const gfloat*>(desc, DESC_WP2)[local_i];
        F.wp2[local_i] = coef;
        const int c = local_i >> 1, q = local_i & 1;
        const fvec4 av = *reinterpret_cast<const gvec4*>(desc_ptr<const gfloat*>(desc, DESC_A2) + 4 * c);
        const gfloat* w = desc_ptr<const gfloat*>(desc, DESC_WP2) + q;
        F.twp2[4 * q + c] = fmaf(av.x, w[0], fmaf(av.y, w[2], fmaf(av.z, w[4], av.w * w[6])));
    } else if (tid < 43) {
        int ia = base + (tid - 40);
        int tia = (ia < n) ? atype[ia] : 0;
        if (ia < n && Word(tia) >= Word(t)) { atomicMax(err, 3); tia = 0; }
        F.ti[tid - 40] = tia;
    }
    int ti = (i < n) ? atype[i] : 0;
    int count = (i < n) ? cnt[i] : 0;
    if (i < n && (Word(ti) >= Word(t) || Word(count) > Word(cap))) {
        if (aw == 0 && !lane) atomicMax(err, 3);
        ti = count = 0;
    }
    const int64_t row = int64_t(i) * cap;
    if (Word(cap) > 64u) {
        if (!tid) atomicMax(err, 3);
        return;
    }
    const int g = lane & 3, edge_idx = lane >> 2, src = lane & ~3;
    bool keep_own = false;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    int tj = 0;
    Word tag = 0;
    if (g == 0) {
        int e = aw * 8 + edge_idx;
        if (i < n && e < count) {
            double xi = x[3LL * i], yi = x[3LL * i + 1], zi = x[3LL * i + 2];
            Word raw = Word(nbr[row + e]);
            int j = raw >> 10, sid = raw & 1023;
            if (j < n && sid < ns) {
                double da = (x[3LL * j] - xi) + shifts[3LL * sid];
                double db = (x[3LL * j + 1] - yi) + shifts[3LL * sid + 1];
                double dc = (x[3LL * j + 2] - zi) + shifts[3LL * sid + 2];
                double r2 = da * da + db * db + dc * dc;
                if (r2 > 0.0 && r2 <= 36.0) {
                    keep_own = true;
                    dx = float(da); dy = float(db); dz = float(dc);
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
    if (!aw && keep_own) {
        desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + rank] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
    }
    const bool keep_i = ((mask >> src) & 1u) != 0;
    float bdx = __shfl_sync(0xffffffffu, dx, 0, 4);
    float bdy = __shfl_sync(0xffffffffu, dy, 0, 4);
    float bdz = __shfl_sync(0xffffffffu, dz, 0, 4);
    int   btj = __shfl_sync(0xffffffffu, tj, 0, 4);
    moments_and_fold_4te_w4_am2(keep_i, mask, lane, ti, btj, t, bdx, bdy, bdz, desc, cap, F.atoms[a].edge.partial[aw]);
    __syncthreads_lm();
    if (aw >= 1 && keep_own) {
        stier_vec::ivec4 c03 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a]);
        stier_vec::ivec4 c47 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a] + 4);
        int prefix = c03.x
            + ((aw >= 2) ? c03.y : 0) + ((aw >= 3) ? c03.z : 0) + ((aw >= 4) ? c03.w : 0)
            + ((aw >= 5) ? c47.x : 0) + ((aw >= 6) ? c47.y : 0) + ((aw == 7) ? c47.z : 0);
        desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + prefix + rank] = fvec4{dx, dy, dz, __int_as_float(int(tag))};
    }
    if (aw == 0 && !lane && i < n) {
        stier_vec::ivec4 c03 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a]);
        stier_vec::ivec4 c47 = *reinterpret_cast<const stier_vec::ivec4*>(F.counts[a] + 4);
        desc_ptr<gint32*>(desc, DESC_ACT_CNT)[i] = (c03.x + c03.y + c03.z + c03.w) + (c47.x + c47.y + c47.z + c47.w);
    }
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

    auto& sa = F.atoms[a].node;
    stier_ro::fwd3_contract<1, false, true>(
        F.red[a], F.ta1, F.ta2, F.twp2, mean0, meanp, lane, aw,
        Features<1>{sa.feat}, sa.m, sa.m0, sa.vt, sa.pq, sa.u, angular, scalar);
    const int dstride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    const gvec4* W_P8 = desc_ptr<const gvec4*>(desc, DESC_F_EDGE);
    fvec4 q0 = W_P8[tid];
    fvec4 q1 = W_P8[tid + dstride * 768];
    __syncthreads_lm();

    const int part = lane >> 2;
    const int col = warp * 4 + (lane & 3);
    const int col_w = col ^ 1;
    const bool act_owner = (part < 3);
    float d0 = 0.0f, d1 = 0.0f, skip = 0.0f;

    float z = layer_p8_b3_xor<64, 96, 0>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, true);
    q0 = W_P8[1536 + tid];
    q1 = W_P8[1536 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_B0_TYPE)[int64_t(F.ti[part]) * 96 + col];
        float sig = fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f);
        F.atoms[part].node.a[col_w] = z * sig;
        d0 = sig * (1.0f + z * (1.0f - sig));
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 1536, true>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
    q0 = W_P8[3840 + tid];
    q1 = W_P8[3840 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FB1)[col];
        float sig = fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f);
        F.atoms[part].node.b[col_w] = z * sig + F.atoms[part].node.a[col_w];
        d1 = sig * (1.0f + z * (1.0f - sig));
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 3840, true>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, true, false);
    q0 = W_P8[6144 + tid];
    q1 = W_P8[6144 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FB2)[col];
        float sig = fmaf(0.5f, __musa_tanh_f(0.5f * z), 0.5f);
        float w3 = desc_ptr<const gfloat*>(desc, DESC_FW3)[col];
        F.atoms[part].node.a[col_w] = w3 * (sig * (1.0f + z * (1.0f - sig)));
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 6144, true>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
    q0 = W_P8[8448 + tid];
    q1 = W_P8[8448 + tid + dstride * 768];
    if (act_owner) {
        z += desc_ptr<const gfloat*>(desc, DESC_FW3)[col];
        skip = z;
        F.atoms[part].node.b[col_w] = z * d1;
    }
    __syncthreads_lm();

    z = layer_p8_b3_xor<96, 96, 8448, true>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, true, false);
    if (warp < 16) {
        q0 = W_P8[10752 + tid];
        q1 = W_P8[10752 + tid + dstride * 512];
    }
    if (act_owner) {
        F.atoms[part].node.a[col_w] = (z + skip) * d0;
    }
    __syncthreads_lm();

    if (warp < 16) {
        z = layer_p8_b3_xor<96, 64, 10752, true>(F.atoms, W_P8, q0, q1, part, lane, tid, dstride, false, false);
        if (act_owner) {
            if (col >= 8 && col < 60) z *= stier_ro::feature_b0_scale(col);
            F.atoms[part].node.feat[col] = z;
        }
    }
    __syncthreads_lm();

    int out_i = (i < n) ? i : base;
    gfloat* out_ptr = desc_ptr<gfloat*>(desc, DESC_G_RED) + int64_t(out_i) * 48;
    stier_ro::reverse_1bar_7w_prescaled(
        out_ptr, Features<1>{sa.feat}, sa.vt, sa.pq, sa.m0[8], sa.m0[9],
        *reinterpret_cast<stier_ro::FastRoScratch*>(sa.a), sa.b, aw, lane, i < n,
        F.a1, F.a2, F.wp2, sa.m, sa.m0, sa.u);
}

} // namespace stier_front768

// ============================================================================
// Shared K3 Helpers: BAOAB Preload + Final Writer + Direct-L1 1TE + Uber 8TE dot8
// ============================================================================
namespace stier_k3 {

DEVICE int vec_slot(int k) {
    return k < 3 ? k : k < 6 ? k + 4 : k < 8 ? k + 5 : k + 6;
}

template<bool Padded = false>
DEVICE void baoab_preload_lane(
    int b_idx, int i,
    const double* __restrict__ x, const double* __restrict__ vel, const double* __restrict__ x_ref,
    const double* __restrict__ mass, const double* __restrict__ inv_mass, const double* __restrict__ sqrt_invm,
    const double* __restrict__ ke_accum, const double* __restrict__ params, const int64_t* __restrict__ tape,
    int32_t sub_step, int32_t pitch, int32_t flags, double* s_baoab
) {
    #pragma clang fp contract(off)
    const int64_t i64 = static_cast<int64_t>(i);
    const int pstride = 1 + (flags >> 16);
    double val = 0.0;
    if (b_idx < 3) val = x[i64 * 3 + b_idx];
    else if (b_idx == 3) val = (flags & 1) ? mass[i64] : 0.0;
    else if (b_idx < 7) val = vel[i64 * 3 + (b_idx - 4)];
    else if (b_idx == 7) val = inv_mass[i64];
    else if (b_idx < 11) val = (flags & 2) ? x_ref[i64 * 3 + (b_idx - 8)] : 0.0;
    else if (b_idx == 11) val = sqrt_invm[i64];
    else if (b_idx < 15) {
        const int64_t pitch64 = static_cast<int64_t>(pitch);
        const auto* z = reinterpret_cast<const gfloat*>(reinterpret_cast<uintptr_t>(tape))
                        + 3 * static_cast<int64_t>(sub_step) * pitch64 + i64;
        val = double(z[(b_idx - 12) * pitch64]);
    } else if (b_idx == 15) val = (flags & 1) ? ke_accum[i64] : 0.0;
    else if (b_idx == 16) val = params[1 * pstride];
    else if (b_idx == 17) val = params[2 * pstride];
    else if (b_idx == 18) val = params[3 * pstride];
    else if (b_idx == 19) val = params[4 * pstride];
    else val = (flags & 2) ? params[6] : 0.0;
    if constexpr (Padded) {
        s_baoab[2 * vec_slot(b_idx / 2) + (b_idx & 1)] = val;
    } else {
        s_baoab[b_idx] = val;
    }
}

template<bool Padded = false>
DEVICE void baoab_finish_from_lms(
    int i, double fx_tot, double fy_tot, double fz_tot, const double* bd,
    double* __restrict__ force, double* __restrict__ x_out, double* __restrict__ vel,
    double* __restrict__ ke_accum, int32_t* __restrict__ status, int32_t flags
) {
    #pragma clang fp contract(off)
    typedef double dvec2 __attribute__((ext_vector_type(2)));
    const int64_t i64 = static_cast<int64_t>(i);
    if (flags & 4) {
        force[i64 * 3 + 0] = fx_tot;
        force[i64 * 3 + 1] = fy_tot;
        force[i64 * 3 + 2] = fz_tot;
    }
    const dvec2* bv = reinterpret_cast<const dvec2*>(bd);
    auto bslot = [](int k) { return Padded ? vec_slot(k) : k; };
    dvec2 x01 = bv[bslot(0)], x2m  = bv[bslot(1)];
    dvec2 v01 = bv[bslot(2)], v2im = bv[bslot(3)];
    dvec2 r01 = bv[bslot(4)], r2si = bv[bslot(5)];
    dvec2 t01 = bv[bslot(6)], t2ke = bv[bslot(7)];
    dvec2 p12 = bv[bslot(8)], p34  = bv[bslot(9)];
    double xi = x01.x, yi = x01.y, zi = x2m.x, mass_i = x2m.y;
    double half_dt = p12.x, half_dt_ftm2v = p12.y, c1_ba = p34.x, c2_pref = p34.y;
    double invm = v2im.y, sqrt_invm = r2si.y;
    double k = half_dt_ftm2v * invm;
    double dvx = k * fx_tot, dvy = k * fy_tot, dvz = k * fz_tot;

    double v_end_x = v01.x + dvx;
    double v_end_y = v01.y + dvy;
    double v_end_z = v2im.x + dvz;

    if (flags & 1) {
        double ke_i = 0.5 * mass_i * (v_end_x * v_end_x + v_end_y * v_end_y + v_end_z * v_end_z);
        ke_accum[i64] = t2ke.y + ke_i;
    }

    double v1x = v_end_x + dvx;
    double v1y = v_end_y + dvy;
    double v1z = v_end_z + dvz;

    double c2_ba = c2_pref * sqrt_invm;
    double v2x = c1_ba * v1x + c2_ba * t01.x;
    double v2y = c1_ba * v1y + c2_ba * t01.y;
    double v2z = c1_ba * v1z + c2_ba * t2ke.x;

    double x_new = xi + half_dt * (v1x + v2x);
    double y_new = yi + half_dt * (v1y + v2y);
    double z_new = zi + half_dt * (v1z + v2z);

    x_out[i64 * 3 + 0] = x_new;
    x_out[i64 * 3 + 1] = y_new;
    x_out[i64 * 3 + 2] = z_new;
    vel[i64 * 3 + 0] = v2x;
    vel[i64 * 3 + 1] = v2y;
    vel[i64 * 3 + 2] = v2z;

    if (flags & 2) {
        dvec2 p6z = bv[bslot(10)];
        double half_skin_sq = p6z.x;
        double dx = x_new - r01.x;
        double dy = y_new - r01.y;
        double dz = z_new - r2si.x;
        double d2 = dx * dx + dy * dy + dz * dz;
        bool bad_num = ((d2 - d2) != 0.0)
                    || ((v2x - v2x) != 0.0)
                    || ((v2y - v2y) != 0.0)
                    || ((v2z - v2z) != 0.0);
        int32_t flag_val = bad_num ? 3 : ((d2 >= half_skin_sq) ? 2 : 0);
        if (flag_val > 0) atomicMax(status, flag_val);
    }
}

// Exact canonical directed_final (f1, x_out == nullptr, flags == 7) epilogue
DEVICE void baoab_finish_final(
    int i, double fx_tot, double fy_tot, double fz_tot,
    const double* __restrict__ x, double* __restrict__ force, const double* __restrict__ x_ref,
    double* __restrict__ vel, const double* __restrict__ mass, const double* __restrict__ inv_mass,
    double* __restrict__ ke_accum, const double* __restrict__ params,
    int32_t* __restrict__ rng_state, int32_t* __restrict__ status, int32_t advance_steps, int32_t flags
) {
    #pragma clang fp contract(off)
    const int64_t i64 = static_cast<int64_t>(i);
    if (flags & 4) {
        force[i64 * 3 + 0] = fx_tot;
        force[i64 * 3 + 1] = fy_tot;
        force[i64 * 3 + 2] = fz_tot;
    }
    const int pstride = 1 + (flags >> 16);
    double k = params[2 * pstride] * inv_mass[i64];
    double v_end_x = vel[i64 * 3 + 0] + k * fx_tot;
    double v_end_y = vel[i64 * 3 + 1] + k * fy_tot;
    double v_end_z = vel[i64 * 3 + 2] + k * fz_tot;
    if (flags & 1) {
        double ke_i = 0.5 * mass[i64] * (v_end_x * v_end_x + v_end_y * v_end_y + v_end_z * v_end_z);
        ke_accum[i64] = ke_accum[i64] + ke_i;
    }
    vel[i64 * 3 + 0] = v_end_x;
    vel[i64 * 3 + 1] = v_end_y;
    vel[i64 * 3 + 2] = v_end_z;
    if (flags & 2) {
        double thresh_sq = params[5];
        double half_skin_sq = params[6];
        double dx = x[i64 * 3 + 0] - x_ref[i64 * 3 + 0];
        double dy = x[i64 * 3 + 1] - x_ref[i64 * 3 + 1];
        double dz = x[i64 * 3 + 2] - x_ref[i64 * 3 + 2];
        double d2 = dx * dx + dy * dy + dz * dz;
        bool bad_num = ((d2 - d2) != 0.0)
                    || ((v_end_x - v_end_x) != 0.0)
                    || ((v_end_y - v_end_y) != 0.0)
                    || ((v_end_z - v_end_z) != 0.0);
        int32_t flag_val = bad_num ? 3 : ((d2 >= half_skin_sq) ? 2 : ((d2 >= thresh_sq) ? 1 : 0));
        if (flag_val > 0) atomicMax(status, flag_val);
    }
    if (i == 0) atomicAdd(rng_state, advance_steps);
}

DEVICE void eval_edge_1te_direct(
    int j, int ti, int tj, int t, float dx, float dy, float dz, int stride,
    const gfloat* gi, const gvec4* gi_v4,
    const gfloat* scale, const gfloat* shift,
    const gfloat* G_RED, const gvec4* SPLINE_TAB,
    double& ax, double& ay, double& az
) {
    #pragma clang fp contract(off)
    float q_r = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
    float r = __musa_sqrt_f(q_r);
    float inv = __musa_rcp_rn_f(r);
    float ux = dx * inv, uy = dy * inv, uz = dz * inv;
    float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float xx = 1.0f - uc;
    float u2 = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
    float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
    float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;
    float s_sp;
    int bin = stier_ro::am2_bin(r, s_sp);
    float s15 = 1.5f * s_sp, s2 = 2.0f * s_sp;
    const gvec4* sp = SPLINE_TAB + bin * 8;
    const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + int64_t(48) * j);
    int ij = 8 * (ti * t + tj), ji = 8 * (tj * t + ti);
    const gvec4* sc_ij = reinterpret_cast<const gvec4*>(scale + ij);
    const gvec4* sh_ij = reinterpret_cast<const gvec4*>(shift + ij);
    const gvec4* sc_ji = reinterpret_cast<const gvec4*>(scale + ji);
    const gvec4* sh_ji = reinterpret_cast<const gvec4*>(shift + ji);

    float ci = 0.0f, cj = 0.0f;
    {
        fvec4 sci1 = sc_ij[stride], shi1 = sh_ij[stride];
        fvec4 scj1 = sc_ji[stride], shj1 = sh_ji[stride];
        fvec4 is1 = gi_v4[8 + stride], js1 = gj[8 + stride];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[(4 + k) * stride];
            float p  = fmaf(fmaf(fmaf(qc.w, s_sp, qc.z), s_sp, qc.y), s_sp, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = sci1[k], sj = scj1[k];
            float Ri = fmaf(p, si, shi1[k]), Rj = fmaf(p, sj, shj1[k]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            ci = fmaf(is1[k], dAi, ci);
            cj = fmaf(js1[k], dAj, cj);
        }
    }
    fvec2 id = *reinterpret_cast<const gvec2*>(gi + 40);
    fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + int64_t(48) * j + 40);
    float env2 = env * env;
    float dens = fmaf(2.0f * env, id.x + jd.x, (4.0f * (env2 * env)) * (id.y + jd.y));

    float Bi[4], Bj[4], dBi[4], dBj[4];
    {
        fvec4 sci0 = sc_ij[0], shi0 = sh_ij[0];
        fvec4 scj0 = sc_ji[0], shj0 = sh_ji[0];
        fvec4 is0 = gi_v4[8], js0 = gj[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            fvec4 qc = sp[c * stride];
            float p  = fmaf(fmaf(fmaf(qc.w, s_sp, qc.z), s_sp, qc.y), s_sp, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = sci0[c], sj = scj0[c];
            float Ri = fmaf(p, si, shi0[c]), Rj = fmaf(p, sj, shj0[c]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            float Ai = env * Ri, Aj = env * Rj;
            ci = fmaf(is0[c], dAi, ci);
            cj = fmaf(js0[c], dAj, cj);
            Bi[c] = env * Ai; Bj[c] = env * Aj;
            dBi[c] = fmaf(de, Ai, env * dAi);
            dBj[c] = fmaf(de, Aj, env * dAj);
        }
    }
    float gc = fmaf(dens, de, ci + cj);
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    const float sq3 = 1.7320508075688772f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        fvec4 vi = gi_v4[l * stride];
        fvec4 vj = gj[l * stride];
        float h = harmonic_lane(l, ux, uy, uz);
        float di_b = fmaf(vi.x, Bi[0], fmaf(vi.y, Bi[1], fmaf(vi.z, Bi[2], vi.w * Bi[3])));
        float dj_b = fmaf(vj.x, Bj[0], fmaf(vj.y, Bj[1], fmaf(vj.z, Bj[2], vj.w * Bj[3])));
        float di_d = fmaf(vi.x, dBi[0], fmaf(vi.y, dBi[1], fmaf(vi.z, dBi[2], vi.w * dBi[3])));
        float dj_d = fmaf(vj.x, dBj[0], fmaf(vj.y, dBj[1], fmaf(vj.z, dBj[2], vj.w * dBj[3])));
        float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
        float dl = (l < 3) ? (di_d - dj_d) : (di_d + dj_d);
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
    ax += static_cast<double>(fmaf(gc, ux, fmaf(-dot, ux, gx) * inv));
    ay += static_cast<double>(fmaf(gc, uy, fmaf(-dot, uy, gy) * inv));
    az += static_cast<double>(fmaf(gc, uz, fmaf(-dot, uz, gz) * inv));
}

template<int B>
struct alignas(32) SymOneBar {
    double sums[B][13][4];
    double baoab[B][34];
};

// Astra-L 2-shuffle sparse FP64 warp sum (only lanes 0,8,16,24 are nonzero in 8TE!)
DEVICE double sparse_sum64(double v) {
    #pragma clang fp contract(off)
    v += 0.0;
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

// Astra-P descending-broadcast dot8: eliminates 16-reg broadcast table in 8TE K3!
DEVICE float dot8_shfl(fvec4 q, float b) {
    #pragma clang fp contract(off)
    float d = q.w * __shfl_sync(0xffffffffu, b, 3, 8);
    d = fmaf(q.z, __shfl_sync(0xffffffffu, b, 2, 8), d);
    d = fmaf(q.y, __shfl_sync(0xffffffffu, b, 1, 8), d);
    return fmaf(q.x, __shfl_sync(0xffffffffu, b, 0, 8), d);
}

DEVICE fvec4 impulse_8te_dot8(
    bool valid, int j, int ti, int tj, int t, float dx, float dy, float dz,
    int g, const gfloat* gi, const gvec4* gi_v4,
    const gfloat* scale, const gfloat* shift,
    const gfloat* G_RED, const gvec4* SPLINE_TAB
) {
    #pragma clang fp contract(off)
    float ux = 0.0f, uy = 0.0f, uz = 0.0f, inv = 0.0f;
    float env = 0.0f, de = 0.0f, B_i = 0.0f, B_j = 0.0f, dB_i = 0.0f, dB_j = 0.0f;
    float c_contrib = 0.0f;
    if (valid) {
        float q_r = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
        float r = sqrtf(q_r);
        inv = 1.0f / r;
        ux = dx * inv; uy = dy * inv; uz = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
        env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;
        float s_sp;
        int bin = spline_bin_and_s(r, s_sp);
        fvec4 qc = SPLINE_TAB[bin * 8 + g];
        float p  = fmaf(fmaf(fmaf(qc.w, s_sp, qc.z), s_sp, qc.y), s_sp, qc.x);
        float dp = fmaf(fmaf(qc.w, 1.5f * s_sp, qc.z), 2.0f * s_sp, qc.y);
        int ij = 8 * (ti * t + tj) + g, ji = 8 * (tj * t + ti) + g;
        float si = scale[ij], sj = scale[ji];
        float Ri = fmaf(p, si, shift[ij]), Rj = fmaf(p, sj, shift[ji]);
        float dAi = fmaf(de, Ri, env * si * dp);
        float dAj = fmaf(de, Rj, env * sj * dp);
        c_contrib = fmaf(gi[32 + g], dAi, G_RED[int64_t(48) * j + 32 + g] * dAj);
        if (g < 4) {
            float Ai = env * Ri, Aj = env * Rj;
            B_i = env * Ai; B_j = env * Aj;
            dB_i = fmaf(de, Ai, env * dAi);
            dB_j = fmaf(de, Aj, env * dAj);
        } else if (g == 4) {
            fvec2 id = *reinterpret_cast<const gvec2*>(gi + 40);
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + int64_t(48) * j + 40);
            float dens = fmaf(2.0f * env, id.x + jd.x, (4.0f * (env * env * env)) * (id.y + jd.y));
            c_contrib = fmaf(dens, de, c_contrib);
        }
    }
    fvec4 vi{}, vj{};
    if (valid) {
        vi = gi_v4[g];
        vj = reinterpret_cast<const gvec4*>(G_RED + int64_t(48) * j)[g];
    }
    float cb_i = dot8_shfl(vi, B_i),  cb_j = dot8_shfl(vj, B_j);
    float dl_i = dot8_shfl(vi, dB_i), dl_j = dot8_shfl(vj, dB_j);
    float gc_g = c_contrib, gx_g = 0.0f, gy_g = 0.0f, gz_g = 0.0f;
    if (valid) {
        float cb = (g < 3) ? (cb_i - cb_j) : (cb_i + cb_j);
        float dl = (g < 3) ? (dl_i - dl_j) : (dl_i + dl_j);
        gc_g = fmaf(harmonic_lane(g, ux, uy, uz), dl, gc_g);
        const float sq3 = 1.7320508075688772f;
        if (g == 0) gx_g = cb;
        else if (g == 1) gy_g = cb;
        else if (g == 2) gz_g = cb;
        else if (g == 3) { gx_g = cb * (sq3 * uy); gy_g = cb * (sq3 * ux); }
        else if (g == 4) { gy_g = cb * (sq3 * uz); gz_g = cb * (sq3 * uy); }
        else if (g == 5) { gx_g = cb * (-ux); gy_g = cb * (-uy); gz_g = cb * (2.0f * uz); }
        else if (g == 6) { gx_g = cb * (sq3 * uz); gz_g = cb * (sq3 * ux); }
        else             { gx_g = cb * (sq3 * ux); gy_g = cb * (-sq3 * uy); }
    }
    float cx = stier_ro::scatter_ord<1>(gc_g, gx_g, g);
    float yz = stier_ro::scatter_ord<1>(gy_g, gz_g, g);
    float val = stier_ro::scatter_ord<2>(cx, yz, g);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    float vx = __shfl_sync(0xffffffffu, val, 1, 8);
    float vy = __shfl_sync(0xffffffffu, val, 2, 8);
    float vz = __shfl_sync(0xffffffffu, val, 3, 8);
    if (g != 0 || !valid) return fvec4{};
    float dot = fmaf(vx, ux, fmaf(vy, uy, vz * uz));
    return fvec4{fmaf(val, ux, fmaf(-dot, ux, vx) * inv),
                 fmaf(val, uy, fmaf(-dot, uy, vy) * inv),
                 fmaf(val, uz, fmaf(-dot, uz, vz) * inv), 0.0f};
}

// Same-ELF B=3 8TE Kick: Astra-P dot8 + post-loop BAOAB preload + sparse_sum64 (handles ANY cap<=256!)
DEVICE void uber_kick_8te_pack_b3(
    SymOneBar<3>& s, const double* __restrict__ X, const int32_t* __restrict__ atype,
    const uint64_t* __restrict__ D, double* __restrict__ force, double* __restrict__ x_out,
    const double* __restrict__ x_ref, double* __restrict__ vel, const double* __restrict__ mass,
    const double* __restrict__ inv_mass, const double* __restrict__ sqrt_invm,
    double* __restrict__ ke_accum, const double* __restrict__ params, const int64_t* __restrict__ tape,
    int* __restrict__ status, int n, int t, int cap, int ns, int sub_step, int flags
) {
    #pragma clang fp contract(off)
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int a = warp >> 3, aw = warp & 7, alane = (aw << 5) + lane;
    int i = 3 * blockIdx.x + a;
    const auto G_RED = desc_ptr<const gfloat*>(D, DESC_G_RED);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(D, DESC_SPLINE_TAB);
    const auto geom = desc_ptr<const gvec4*>(D, DESC_EDGE_DR);
    const auto scale = desc_ptr<const gfloat*>(D, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(D, DESC_SHIFT8);
    const int pitch = (n + 31) & ~31;
    const gfloat* gi = G_RED + int64_t(48) * ((i < n) ? i : 0);
    const gvec4* gi_v4 = reinterpret_cast<const gvec4*>(gi);
    int ti = (i < n) ? clamp_type(atype[i], t) : 0;
    int count = 0;
    if (i < n) {
        int raw = desc_ptr<const gint32*>(D, DESC_ACT_CNT)[i];
        count = raw < 0 ? 0 : raw > cap ? cap : raw;
    }
    const int g = lane & 7;
    double ax = 0.0, ay = 0.0, az = 0.0;
    #pragma unroll 1
    for (int e_base = (aw << 2); e_base < count; e_base += 32) {
        int e = e_base + (lane >> 3);
        bool valid = (e < count);
        int j = 0, tj = 0;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        if (valid) {
            fvec4 pkt = geom[int64_t(i) * cap + e];
            Word tag = Word(__float_as_int(pkt.w));
            j = (tag >> 10) & 16383;
            int sid = tag & 1023;
            tj = tag >> 24;
            if (j >= n || sid >= ns) valid = false;
            else {
                if (tj >= t) tj = 0;
                dx = pkt.x; dy = pkt.y; dz = pkt.z;
            }
        }
        fvec4 imp = impulse_8te_dot8(valid, j, ti, tj, t, dx, dy, dz, g, gi, gi_v4,
                                     scale, shift, G_RED, SPLINE_TAB);
        if (!g && valid) {
            ax += double(imp.x); ay += double(imp.y); az += double(imp.z);
        }
    }
    if ((aw << 2) < count) {
        ax = sparse_sum64(ax); ay = sparse_sum64(ay); az = sparse_sum64(az);
    }
    if (!lane) {
        s.sums[a][aw][0] = ax; s.sums[a][aw][1] = ay; s.sums[a][aw][2] = az;
    }
    if (x_out && i < n && aw == 7 && lane < 21) {
        baoab_preload_lane(lane, i, X, vel, x_ref, mass, inv_mass, sqrt_invm,
                           ke_accum, params, tape, sub_step, pitch, flags, s.baoab[a]);
    }
    __syncthreads_lm();
    if (alane || i >= n) return;
    ax = 0.0; ay = 0.0; az = 0.0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ax += s.sums[a][k][0]; ay += s.sums[a][k][1]; az += s.sums[a][k][2];
    }
    if (x_out) {
        baoab_finish_from_lms(i, ax, ay, az, s.baoab[a], force, x_out, vel, ke_accum, status, flags);
    } else {
        baoab_finish_final(i, ax, ay, az, X, force, x_ref, vel, mass, inv_mass,
                           ke_accum, params,
                           const_cast<int32_t*>(reinterpret_cast<const int32_t*>(tape)),
                           status, sub_step, flags);
    }
}

DEVICE double xyz_at(double d, int at) {
    return __hiloint2double(__shfl_sync(0xffffffffu, __double2hiint(d), at),
                            __shfl_sync(0xffffffffu, __double2loint(d), at));
}

struct Columns {
    double pos, vel, temper, anchor, dt, k, c1, c2, mass, ke, half2;
};

// :v18 G06-S Same-ELF B=3 8TE Kick: degree-law + tree_reg_8_cross + __musa_sqrt_f/__musa_rcp_rn_f (106r, 5664B, priv=0B).
DEVICE void uber_kick_8te_surg(
    SymOneBar<3>& s, const double* __restrict__ X, const int32_t* __restrict__ atype,
    const uint64_t* __restrict__ D, double* __restrict__ force, double* __restrict__ x_out,
    const double* __restrict__ x_ref, double* __restrict__ vel, const double* __restrict__ mass,
    const double* __restrict__ inv_mass, const double* __restrict__ sqrt_invm,
    double* __restrict__ ke_accum, const double* __restrict__ params, const int64_t* __restrict__ tape,
    int* __restrict__ status, int n, int t, int cap, int ns, int sub_step, int flags
) {
    #pragma clang fp contract(off)
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int a = warp >> 3, aw = warp & 7;
    int i = 3 * blockIdx.x + a;
    const auto G_RED = desc_ptr<const gfloat*>(D, DESC_G_RED);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(D, DESC_SPLINE_TAB);
    const auto geom = desc_ptr<const gvec4*>(D, DESC_EDGE_DR);
    const auto scale = desc_ptr<const gfloat*>(D, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(D, DESC_SHIFT8);
    const int pitch = (n + 31) & ~31;
    const gfloat* gi = G_RED + int64_t(48) * ((i < n) ? i : 0);
    const gvec4* gi_v4 = reinterpret_cast<const gvec4*>(gi);
    int ti = (i < n) ? clamp_type(atype[i], t) : 0;
    int count = 0;
    if (i < n) {
        int raw = desc_ptr<const gint32*>(D, DESC_ACT_CNT)[i];
        count = raw < 0 ? 0 : raw > cap ? cap : raw;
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
        int j = 0, tj = 0;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        if (valid) {
            fvec4 pkt = geom[int64_t(i) * cap + e];
            Word tag = Word(__float_as_int(pkt.w));
            j = (tag >> 10) & 16383;
            int sid = tag & 1023;
            tj = tag >> 24;
            if (j >= n || sid >= ns) valid = false;
            else {
                if (tj >= t) tj = 0;
                dx = pkt.x; dy = pkt.y; dz = pkt.z;
            }
        }
        float ux = 0.0f, uy = 0.0f, uz = 0.0f, inv = 0.0f;
        float env = 0.0f, de = 0.0f, B_i = 0.0f, B_j = 0.0f, dB_i = 0.0f, dB_j = 0.0f;
        float c_contrib = 0.0f;
        fvec4 vj{};
        if (valid) {
            float q_r = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
            float r = __musa_sqrt_f(q_r);
            inv = __musa_rcp_rn_f(r);
            ux = dx * inv; uy = dy * inv; uz = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
            env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;
            float s_sp;
            int bin = stier_ro::am2_bin(r, s_sp);
            fvec4 qc = SPLINE_TAB[bin * 8 + g];
            float p  = fmaf(fmaf(fmaf(qc.w, s_sp, qc.z), s_sp, qc.y), s_sp, qc.x);
            float dp = fmaf(fmaf(qc.w, 1.5f * s_sp, qc.z), 2.0f * s_sp, qc.y);
            int ij = 8 * (ti * t + tj) + g, ji = 8 * (tj * t + ti) + g;
            float si = scale[ij], sj = scale[ji];
            float Ri = fmaf(p, si, shift[ij]), Rj = fmaf(p, sj, shift[ji]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            const gfloat* gj_f = G_RED + int64_t(48) * j;
            c_contrib = fmaf(gi_sc, dAi, gj_f[32 + g] * dAj);
            if (g < 4) {
                float Ai = env * Ri, Aj = env * Rj;
                B_i = env * Ai; B_j = env * Aj;
                dB_i = fmaf(de, Ai, env * dAi);
                dB_j = fmaf(de, Aj, env * dAj);
            } else if (g == 4) {
                fvec2 jd = *reinterpret_cast<const gvec2*>(gj_f + 40);
                float dens = fmaf(2.0f * env, id_reg.x + jd.x, (4.0f * (env * env * env)) * (id_reg.y + jd.y));
                c_contrib = fmaf(dens, de, c_contrib);
            }
            vj = reinterpret_cast<const gvec4*>(gj_f)[g];
        }
        float cb_i = dot8_shfl(valid ? vi_reg : fvec4{}, B_i);
        float cb_j = dot8_shfl(vj, B_j);
        float dl_i = dot8_shfl(valid ? vi_reg : fvec4{}, dB_i);
        float dl_j = dot8_shfl(vj, dB_j);
        const float cb = g < 3 ? cb_i - cb_j : cb_i + cb_j;
        const float dl = g < 3 ? dl_i - dl_j : dl_i + dl_j;
        const float h = harmonic_lane(g, ux, uy, uz);
        const float diag = __shfl_sync(0xffffffffu, cb, 5, 8);
        const float diff = __shfl_sync(0xffffffffu, cb, 7, 8);
        const float u = g == 0 ? ux : g == 1 ? uy : uz;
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
        if (g < 3 && valid) ax += double(fmaf(radial, u, v * inv));
    }
    if ((aw << 2) < count) ax = sparse_sum64(ax);
    if (lane < 3) s.sums[a][vec_slot(aw)][lane] = ax;
    Columns state{};
    if (x_out && i < n && aw == 7 && lane < 3) {
        const int p = 3 * i + lane, pitch_par = 1 + (flags >> 16);
        const auto* random = reinterpret_cast<const float*>(tape);
        state.pos = X[p];
        state.vel = vel[p];
        state.temper = double(random[(3LL * sub_step + lane) * pitch + i]);
        state.dt = params[pitch_par];
        state.k = params[2 * pitch_par] * inv_mass[i];
        state.c1 = params[3 * pitch_par];
        state.c2 = params[4 * pitch_par] * sqrt_invm[i];
        if (flags & 1) {
            state.mass = mass[i];
            state.ke = ke_accum[i];
        }
        if (flags & 2) {
            state.anchor = x_ref[p];
            state.half2 = params[6];
        }
    }
    __syncthreads_lm();
    if (aw != 7 || i >= n) return;
    constexpr int W = 8;
    constexpr int SPAN = 8 / W;
    double f = 0.0;
    if (lane < 4 * W && (lane & 3) < 3) {
        const int begin = SPAN * (lane >> 2), channel = lane & 3;
        f = s.sums[a][vec_slot(begin)][channel];
        #pragma unroll
        for (int d = 1; d < SPAN; ++d)
            f += s.sums[a][vec_slot(begin + d)][channel];
    }
    #pragma unroll
    for (int gap = 4; gap < 4 * W; gap *= 2)
        f += __shfl_xor_sync(0xffffffffu, f, gap);
    if (!x_out) {
        const double fx = xyz_at(f, 0), fy = xyz_at(f, 1), fz = xyz_at(f, 2);
        if (!lane) {
            baoab_finish_final(i, fx, fy, fz, X, force, x_ref, vel, mass, inv_mass,
                               ke_accum, params,
                               const_cast<int32_t*>(reinterpret_cast<const int32_t*>(tape)),
                               status, sub_step, flags);
        }
        return;
    }
    // Lane h+4 holds the identical reduced Cartesian component. Transfer
    // the already-rounded increment to keep the second kick separate.
    const double k_other = xyz_at(state.k, 0);
    const double inc = xyz_at(k_other * f, lane ^ 4);
    double end = 0.0, del = 0.0, v2 = 0.0;
    if (lane < 3) {
        const int p = 3 * i + lane;
        if (flags & 4) force[p] = f;
        end = state.vel + state.k * f;
        const double v1 = end + inc;
        v2 = state.c2 * state.temper + state.c1 * v1;
        const double pos = state.pos + state.dt * (v1 + v2);
        vel[p] = v2;
        x_out[p] = pos;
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

} // namespace stier_k3

#if STIER_UNIT == 1
// ============================================================================
// Unit 1: v12_uber768_p8_b3_k1p4_fwd3_pack_e0 (STier-W29-02 G06-S Crown: Xor1 + am2_bin + PreScale B0 + preload gi, 100r/5504B/11bar, 0-ULP)
// ============================================================================
extern "C" __global__ __launch_bounds__(768) void v12_uber768_p8_b3_k1p4_fwd3_pack_e0(STIER_UBER_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(32) union alignas(32) {
        stier_front768::FrontB3Lms F;
        stier_k3::SymOneBar<3> S;
    } U;
    if (phase == 0) {
        stier_front768::front_768t_b3_g06s_surg(
            U.F, x, atype, static_cast<const int*>(nbr_or_force), cnt,
            shifts_or_ref, desc, err_or_status, 0.0f, mean0, meanp, n, t, cap, ns);
    } else {
        stier_k3::uber_kick_8te_surg(
            U.S, x, atype, desc, static_cast<double*>(nbr_or_force), x_out,
            shifts_or_ref, vel, mass, inv_mass, sqrt_invm, ke_accum,
            static_cast<const double*>(pairs_or_params), tape, err_or_status,
            n, t, cap, ns, sub_step, flags);
    }
}

#elif STIER_UNIT == 2
// ============================================================================
// Unit 2: v12_k3_sym_1te_64t_1bar_f0 (v18 A08-S & Test-B 256T 8-warp Cartesian 4-lane/edge SFU + directed_final f1, <=96r/544B/1bar)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void v12_k3_sym_1te_64t_1bar_f0(STIER_K3_ARGS) {
    #pragma clang fp contract(off)
    (void)shifts; (void)perm;
    constexpr int W = 8;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane & 3;
    const int i = blockIdx.x;
    if (i >= n) return;
    __shared__ __align__(32) struct alignas(32) {
        double sums[16][4];
    } s;
    const auto G_RED = desc_ptr<const gfloat*>(desc, DESC_G_RED);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto geom = desc_ptr<const gvec4*>(desc, DESC_EDGE_DR);
    const auto scale = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const auto active = desc_ptr<const gint32*>(desc, DESC_ACT_CNT);

    const gfloat* gi = G_RED + int64_t(48) * i;
    const gvec4* giv = reinterpret_cast<const gvec4*>(gi);
    const int ti = clamp_type(atype[i], t);
    const int raw = active[i];
    const int count = raw < 0 ? 0 : raw > cap ? cap : raw;
    const fvec4 vi0 = giv[g], vi1 = giv[g + 4];
    const float qi0 = gi[32 + g], qi1 = gi[36 + g];
    double ax = 0., ay = 0., az = 0.;
    #pragma unroll 1
    for (int base = 8 * w; base < count; base += 8 * W) {
        const int e = base + (lane >> 2);
        bool valid = e < count;
        int j = 0, tj = 0;
        float dx = 0.f, dy = 0.f, dz = 0.f;
        if (valid) {
            fvec4 p = geom[int64_t(i) * cap + e];
            Word u = Word(__float_as_int(p.w));
            j = int((u >> 10) & 16383);
            tj = int(u >> 24);
            valid = (j < n && int(u & 1023) < ns && tj < t);
            if (valid) { dx = p.x; dy = p.y; dz = p.z; }
        }
        float ux = 0.f, uy = 0.f, uz = 0.f, inv = 0.f;
        float r0 = 0.f, r1 = 0.f, h0 = 0.f, h1 = 0.f, gc = 0.f;
        fvec4 vj0{}, vj1{};
        if (valid) {
            float q_r = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
            inv = __musa_rsqrt_rn_f(q_r);
            float r = q_r * inv;
            ux = dx * inv; uy = dy * inv; uz = dz * inv;
            float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx = 1.0f - uc;
            float u2 = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
            float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.f;
            float b;
            int bin = stier_ro::am2_bin(r, b);
            const gfloat* gj = G_RED + int64_t(48) * j;
            const gvec4* gjv = reinterpret_cast<const gvec4*>(gj);
            vj0 = gjv[g]; vj1 = gjv[g + 4];
            const int ijs = 8 * (ti * t + tj), jis = 8 * (tj * t + ti);
            const float dh = 1.5f * b, dt = 2.f * b;
            float c0 = 0.f, c1 = 0.f;
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int l = g + 4 * side;
                const fvec4 q = SPLINE_TAB[8 * bin + l];
                float p = fmaf(fmaf(fmaf(q.w, b, q.z), b, q.y), b, q.x);
                float dp = fmaf(fmaf(q.w, dh, q.z), dt, q.y);
                float si = scale[ijs + l], sj = scale[jis + l];
                float ri = fmaf(p, si, shift[ijs + l]), rj = fmaf(p, sj, shift[jis + l]);
                float dai = fmaf(de, ri, env * si * dp), daj = fmaf(de, rj, env * sj * dp);
                float term = fmaf(side ? qi1 : qi0, dai, gj[32 + l] * daj);
                if (!side) {
                    float ai = env * ri, aj = env * rj;
                    r0 = env * ai; r1 = env * aj;
                    h0 = fmaf(de, ai, env * dai); h1 = fmaf(de, aj, env * daj);
                    c0 = term;
                } else c1 = term;
            }
            gc = c0 + c1;
            if (!g) {
                float dens = fmaf(2.f * env, gi[40] + gj[40], (4.f * (env * env * env)) * (gi[41] + gj[41]));
                gc = fmaf(dens, de, gc);
            }
        }
        float r0_3 = __shfl_sync(0xffffffffu, r0, 3, 4);
        float r0_2 = __shfl_sync(0xffffffffu, r0, 2, 4);
        float r0_1 = __shfl_sync(0xffffffffu, r0, 1, 4);
        float r0_0 = __shfl_sync(0xffffffffu, r0, 0, 4);
        float r1_3 = __shfl_sync(0xffffffffu, r1, 3, 4);
        float r1_2 = __shfl_sync(0xffffffffu, r1, 2, 4);
        float r1_1 = __shfl_sync(0xffffffffu, r1, 1, 4);
        float r1_0 = __shfl_sync(0xffffffffu, r1, 0, 4);
        float h0_3 = __shfl_sync(0xffffffffu, h0, 3, 4);
        float h0_2 = __shfl_sync(0xffffffffu, h0, 2, 4);
        float h0_1 = __shfl_sync(0xffffffffu, h0, 1, 4);
        float h0_0 = __shfl_sync(0xffffffffu, h0, 0, 4);
        float h1_3 = __shfl_sync(0xffffffffu, h1, 3, 4);
        float h1_2 = __shfl_sync(0xffffffffu, h1, 2, 4);
        float h1_1 = __shfl_sync(0xffffffffu, h1, 1, 4);
        float h1_0 = __shfl_sync(0xffffffffu, h1, 0, 4);
        float di0, di1, dj0, dj1, bi0, bi1, bj0, bj1;
        di0 = vi0[3] * r0_3; di1 = vi1[3] * r0_3;
        di0 = fmaf(vi0[2], r0_2, di0); di1 = fmaf(vi1[2], r0_2, di1);
        di0 = fmaf(vi0[1], r0_1, di0); di1 = fmaf(vi1[1], r0_1, di1);
        di0 = fmaf(vi0[0], r0_0, di0); di1 = fmaf(vi1[0], r0_0, di1);
        dj0 = vj0[3] * r1_3; dj1 = vj1[3] * r1_3;
        dj0 = fmaf(vj0[2], r1_2, dj0); dj1 = fmaf(vj1[2], r1_2, dj1);
        dj0 = fmaf(vj0[1], r1_1, dj0); dj1 = fmaf(vj1[1], r1_1, dj1);
        dj0 = fmaf(vj0[0], r1_0, dj0); dj1 = fmaf(vj1[0], r1_0, dj1);
        bi0 = vi0[3] * h0_3; bi1 = vi1[3] * h0_3;
        bi0 = fmaf(vi0[2], h0_2, bi0); bi1 = fmaf(vi1[2], h0_2, bi1);
        bi0 = fmaf(vi0[1], h0_1, bi0); bi1 = fmaf(vi1[1], h0_1, bi1);
        bi0 = fmaf(vi0[0], h0_0, bi0); bi1 = fmaf(vi1[0], h0_0, bi1);
        bj0 = vj0[3] * h1_3; bj1 = vj1[3] * h1_3;
        bj0 = fmaf(vj0[2], h1_2, bj0); bj1 = fmaf(vj1[2], h1_2, bj1);
        bj0 = fmaf(vj0[1], h1_1, bj0); bj1 = fmaf(vj1[1], h1_1, bj1);
        bj0 = fmaf(vj0[0], h1_0, bj0); bj1 = fmaf(vj1[0], h1_0, bj1);

        const float low = g == 3 ? di0 + dj0 : di0 - dj0, high = di1 + dj1;
        const float dlow = g == 3 ? bi0 + bj0 : bi0 - bj0, dhigh = bi1 + bj1;
        gc = fmaf(harmonic_lane(g, ux, uy, uz), fmaf(g == 3 ? -(inv + inv) : -inv, low, dlow), gc);
        gc = fmaf(harmonic_lane(g + 4, ux, uy, uz), fmaf(-(inv + inv), high, dhigh), gc);
        const float a = 1.7320508075688772f;
        const float xy = __shfl_sync(0xffffffffu, low, 3, 4);
        const float yz = __shfl_sync(0xffffffffu, high, 0, 4);
        const float zz = __shfl_sync(0xffffffffu, high, 1, 4);
        const float xz = __shfl_sync(0xffffffffu, high, 2, 4);
        const float qq = __shfl_sync(0xffffffffu, high, 3, 4);
        const float u = g == 0 ? ux : g == 1 ? uy : uz;
        const float d = g < 2 ? fmaf(g == 0 ? a : -a, qq, -zz) : (zz + zz);
        const float b = fmaf(g == 2 ? xz : xy, g == 0 ? uy : ux, (g == 0 ? xz : yz) * (g == 2 ? uy : uz));
        const float v = fmaf(d, u, fmaf(a, b, low));
        gc += __shfl_xor_sync(0xffffffffu, gc, 1);
        gc += __shfl_xor_sync(0xffffffffu, gc, 2);
        if (g < 3 && valid) ax += double(fmaf(gc, u, v * inv));
    }
    if (8 * w < count) {
        ax += __shfl_xor_sync(0xffffffffu, ax, 4);
        ax += __shfl_xor_sync(0xffffffffu, ax, 8);
        ax += __shfl_xor_sync(0xffffffffu, ax, 16);
    }
    if (lane < 3) s.sums[stier_k3::vec_slot(w)][lane] = ax;
    __syncthreads_lm();
    if (tid) return;
    ax = ay = az = 0.;
    #pragma unroll
    for (int k = 0; k < W; ++k) {
        const int pos = stier_k3::vec_slot(k);
        ax += s.sums[pos][0]; ay += s.sums[pos][1]; az += s.sums[pos][2];
    }
    if (x_out) {
        k3_write_forces_or_baoab<true,false,true>(i,i,x[3*i],x[3*i+1],x[3*i+2],ax,ay,az,
            force,x_out,x_ref,vel,mass,inv_mass,sqrt_invm,nullptr,
            ke_accum,params,tape,nullptr,status,sub_step,pitch,
            flags & 1,flags & 2,flags & 4,flags);
    } else {
        stier_k3::baoab_finish_final(i, ax, ay, az, x, force, x_ref, vel, mass, inv_mass,
                                     ke_accum, params, rng_state, status, pitch, flags);
    }
}

#elif STIER_UNIT == 3
// ============================================================================
// Unit 3: v12_k12_sn6_768t_p8_b3_k1p2_fwd3_e0 (Certified :v16 A08-S CAP<=128 Xor1 Front, 75r/5504B/10bar, 0-ULP)
// ============================================================================
extern "C" __global__ __launch_bounds__(768) void v12_k12_sn6_768t_p8_b3_k1p2_fwd3_e0(STIER_SN6_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(32) stier_front768::FrontB3Lms F;
    stier_front768::front_768t_b3_w15<2, true>(
        F, x, atype, nbr, cnt, shifts, desc, err, fb3, mean0, meanp, n, t, cap, ns);
}

#elif STIER_UNIT == 4
// ============================================================================
// Unit 4: v12_k12_sn6_768t_p8_b3_wpre_fwd3_e0 (Certified #781 Test-B CAP<=160 Fallback Front, maxregcnt=80 -> 78r/5504B/10bar)
// ============================================================================
extern "C" __global__ __launch_bounds__(768) void v12_k12_sn6_768t_p8_b3_wpre_fwd3_e0(STIER_SN6_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(32) stier_front768::FrontB3Lms F;
    stier_front768::front_768t_b3_w15<0>(
        F, x, atype, nbr, cnt, shifts, desc, err, fb3, mean0, meanp, n, t, cap, ns);
}

#elif STIER_UNIT == 5
// ============================================================================
// Unit 5: v12_k12_a01s_ns12_pair10_e0 (Certified #699/#781 A01-S Crown: 10-shfl K1 + 9bar FIT + saved, 98r/7136B/9bar)
// ============================================================================
namespace al_ns {
struct EdgePkt { fvec4 packet; bool live; };
DEVICE EdgePkt load_packet(const double* x, const int* atype, const int* nbr, const double* shifts,
                           int* err, int n, int t_act, int cap, int ns, int i, int e, int count) {
    #pragma clang fp contract(off)
    EdgePkt a{{}, false};
    if (i < n && e < count) {
        Word raw = Word(nbr[int64_t(i) * cap + e]);
        int j = int(raw >> 10), sid = int(raw & 1023u);
        if (j >= n || sid >= ns) { atomicMax(err, 3); return a; }
        double dx = (x[3LL * j] - x[3LL * i]) + shifts[3LL * sid];
        double dy = (x[3LL * j + 1] - x[3LL * i + 1]) + shifts[3LL * sid + 1];
        double dz = (x[3LL * j + 2] - x[3LL * i + 2]) + shifts[3LL * sid + 2];
        double q = dx * dx + dy * dy + dz * dz;
        if (q > 0.0 && q <= 36.0) {
            int tj = atype[j];
            if (Word(tj) >= Word(t_act)) { atomicMax(err, 3); tj = 0; }
            a.packet = fvec4{float(dx), float(dy), float(dz), __int_as_float(int(raw | (Word(tj) << 24)))};
            a.live = true;
        }
    }
    return a;
}

template<bool Ilp4>
DEVICE void moments10(
    bool keep, Word mask, int lane, int ti, int tj, int t,
    float dx, float dy, float dz, const uint64_t* desc, int cap,
    float (&acc_ang)[16], float (&acc_sc)[8], float& acc_d0, float& acc_dp
) {
    #pragma clang fp contract(off)
    (void)cap;
    if (!mask) return;
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto SCALE8 = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto SHIFT8 = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const int stride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    bool odd = lane & 1;
    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
    if (keep) {
        float q = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
        float r = sqrtf(q);
        float inv = 1.0f / r;
        ux = dx * inv; uy = dy * inv; uz = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u4 = u2 * u2;
        float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        float e2 = env * env;
        acc_d0 += e2; acc_dp += e2 * e2;
        float s;
        int bin = stier_ro::am2_bin(r, s);
        const gvec4* sp = SPLINE_TAB + bin * 8;
        int ij = 8 * (ti * t + tj);
        const gvec4* sc4 = reinterpret_cast<const gvec4*>(SCALE8 + ij);
        const gvec4* sh4 = reinterpret_cast<const gvec4*>(SHIFT8 + ij);
        if constexpr (Ilp4) {
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                fvec4 sc = sc4[grp * stride], sh = sh4[grp * stride];
                int k = 4 * grp;
                fvec4 q0 = sp[k * stride], q1 = sp[(k + 1) * stride];
                fvec4 q2 = sp[(k + 2) * stride], q3 = sp[(k + 3) * stride];
                fvec4 v = {fmaf(q0.w, s, q0.z), fmaf(q1.w, s, q1.z), fmaf(q2.w, s, q2.z), fmaf(q3.w, s, q3.z)};
                v.x = fmaf(v.x, s, q0.y); v.y = fmaf(v.y, s, q1.y); v.z = fmaf(v.z, s, q2.y); v.w = fmaf(v.w, s, q3.y);
                v.x = fmaf(v.x, s, q0.x); v.y = fmaf(v.y, s, q1.x); v.z = fmaf(v.z, s, q2.x); v.w = fmaf(v.w, s, q3.x);
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    v[jj] = env * fmaf(v[jj], sc[jj], sh[jj]);
                    acc_sc[k + jj] += v[jj];
                }
                if (!grp) { ae0 = v.x * env; ae1 = v.y * env; ae2 = v.z * env; ae3 = v.w * env; }
            }
        } else {
            fvec4 sc0 = sc4[0], sh0 = sh4[0];
            {
                fvec4 q0 = sp[0], q1 = sp[stride];
                float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
                float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
                float a0 = env * fmaf(r0, sc0.x, sh0.x);
                float a1 = env * fmaf(r1, sc0.y, sh0.y);
                acc_sc[0] += a0; acc_sc[1] += a1;
                ae0 = a0 * env; ae1 = a1 * env;
            }
            {
                fvec4 q2 = sp[2 * stride], q3 = sp[3 * stride];
                float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
                float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
                float a2 = env * fmaf(r2, sc0.z, sh0.z);
                float a3 = env * fmaf(r3, sc0.w, sh0.w);
                acc_sc[2] += a2; acc_sc[3] += a3;
                ae2 = a2 * env; ae3 = a3 * env;
            }
            fvec4 sc1 = sc4[stride], sh1 = sh4[stride];
            {
                fvec4 q4 = sp[4 * stride], q5 = sp[5 * stride];
                float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
                float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
                acc_sc[4] += env * fmaf(r4, sc1.x, sh1.x);
                acc_sc[5] += env * fmaf(r5, sc1.y, sh1.y);
            }
            {
                fvec4 q6 = sp[6 * stride], q7 = sp[7 * stride];
                float r6 = fmaf(fmaf(fmaf(q6.w, s, q6.z), s, q6.y), s, q6.x);
                float r7 = fmaf(fmaf(fmaf(q7.w, s, q7.z), s, q7.y), s, q7.x);
                acc_sc[6] += env * fmaf(r6, sc1.z, sh1.z);
                acc_sc[7] += env * fmaf(r7, sc1.w, sh1.w);
            }
        }
    }
    float own0 = odd ? ae1 : ae0;
    float tx0  = odd ? ae0 : ae1;
    float own1 = odd ? ae3 : ae2;
    float tx1  = odd ? ae2 : ae3;
    const float peer0 = __shfl_xor_sync(0xffffffffu, tx0, 1);
    const float peer1 = __shfl_xor_sync(0xffffffffu, tx1, 1);
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float h = harmonic_lane(l, ux, uy, uz);
        float hp = __shfl_xor_sync(0xffffffffu, h, 1);
        acc_ang[2 * l]     += h * own0 + hp * peer0;
        acc_ang[2 * l + 1] += h * own1 + hp * peer1;
    }
}

struct alignas(16) RoStateA01Nine {
    float vt[32], pq[20], u[24], pad[4];
};
struct alignas(16) NsFitNine {
    float act0[96 * 4 + 12];
    union {
        stier_k1::Edge3 edge[4];
        struct {
            float act1[96 * 4 + 12];
            union {
                float skip[96 * 4];
                WaveScratch wave[4];
            } s;
        } rest;
    } share;
};
struct alignas(32) Ns12NineTile {
    NsFitNine fit;
    RoStateA01Nine ro[4];
    float a1[20], a2[20], wp2[12];
    float red[4][48];
    int counts[4][8];
    int ti[4];
};
static_assert(sizeof(Ns12NineTile) == 7104 && sizeof(RoStateA01Nine) == 320);

template<int LayerId, bool CrossPre>
DEVICE void ns12_wsk_layer_9bar(
    NsFitNine& fit, const gvec4* __restrict__ weights, const gvec4* __restrict__ next_weights,
    const gfloat* bias, const gfloat* w3, const int* ti_arr, int stride,
    float& d0, float& d1, float& saved, fvec4& nqa, fvec4& nqb
) {
    #pragma clang fp contract(off)
    constexpr int C = (LayerId == 5) ? 64 : 96;
    constexpr int Span = (LayerId == 0) ? 16 : 24;
    constexpr int src = LayerId & 1;
    const int tid = threadIdx.x, warp = tid >> 5, part = (tid & 31) >> 3;
    const int j = warp * 8 + (tid & 7);
    if (j < C) {
        const float* src_plane = (src == 0) ? fit.act0 : fit.share.rest.act1;
        float* dst_plane = (src == 0) ? fit.share.rest.act1 : fit.act0;
        const fvec4* in4 = reinterpret_cast<const fvec4*>(
            src_plane + part * (4 * Span + ((LayerId == 0) ? 0 : 4)));
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if constexpr (LayerId == 4) {
            float s0 = __shfl_sync(0xffffffffu, saved, 0 + (tid & 7));
            float s1 = __shfl_sync(0xffffffffu, saved, 8 + (tid & 7));
            float s2 = __shfl_sync(0xffffffffu, saved, 16 + (tid & 7));
            float s3 = __shfl_sync(0xffffffffu, saved, 24 + (tid & 7));
            if (!part) { a0 = s0; a1 = s1; a2 = s2; a3 = s3; }
        }
        if (!part) {
            if constexpr (LayerId == 0) {
                a0 = bias[96 * ti_arr[0] + j]; a1 = bias[96 * ti_arr[1] + j];
                a2 = bias[96 * ti_arr[2] + j]; a3 = bias[96 * ti_arr[3] + j];
            } else if constexpr (LayerId == 1 || LayerId == 2) {
                float bv = bias[j]; a0 = bv; a1 = bv; a2 = bv; a3 = bv;
            } else if constexpr (LayerId == 3) {
                float wv = w3[j]; a0 = wv; a1 = wv; a2 = wv; a3 = wv;
            }
        }
        #pragma unroll 1
        for (int u = 0; u < Span / 4; u += 2) {
            fvec4 qa = (CrossPre && u == 0) ? nqa : weights[u * stride * C * 4 + tid];
            fvec4 qb = (CrossPre && u == 0) ? nqb : weights[(u + 1) * stride * C * 4 + tid];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int t_idx = u + h;
                fvec4 q = h ? qb : qa;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    fvec4 xv = in4[((4 * t_idx + k) ^ (LayerId == 0 ? part : 0)) * stride];
                    float qk = q[k];
                    a0 = fmaf(xv.x, qk, a0);
                    a1 = fmaf(xv.y, qk, a1);
                    a2 = fmaf(xv.z, qk, a2);
                    a3 = fmaf(xv.w, qk, a3);
                }
            }
        }
        if constexpr (CrossPre && LayerId < 5) {
            constexpr int NC = (LayerId == 4) ? 64 : 96;
            if (j < NC) {
                nqa = next_weights[tid];
                nqb = next_weights[stride * NC * 4 + tid];
            }
        }
        const int slot = 4 * j + part, padded = slot + 4 * (warp / 3);
        float a_s = stier_ro::scatter_ord<8>(a0, a1, tid & 31);
        float b_s = stier_ro::scatter_ord<8>(a2, a3, tid & 31);
        float z = stier_ro::scatter_ord<16>(a_s, b_s, tid & 31);
        float y = z;
        if constexpr (LayerId == 0 || LayerId == 1 || LayerId == 2) {
            float sig = sigmoid_fast(z);
            float d = sig * (1.0f + z * (1.0f - sig));
            float h = z * sig;
            if constexpr (LayerId == 0) {
                d0 = d; y = h;
            } else if constexpr (LayerId == 1) {
                d1 = d; y = src_plane[padded] + h;
            } else {
                y = w3[j] * d;
            }
        } else if constexpr (LayerId == 3) {
            saved = z;
            y = z * d1;
        } else if constexpr (LayerId == 4) {
            y = z * d0;
        }
        if constexpr (LayerId == 5) {
            if (j >= 8 && j < 60) y *= stier_ro::feature_b0_scale(j);
        }
        dst_plane[(LayerId == 5) ? slot : padded] = y;
    }
    __syncthreads_lm();
}

template<bool Ilp4>
DEVICE void run_pair10(STIER_FUSED_ARGS) {
    #pragma clang fp contract(off)
    (void)fb3; (void)scale; (void)shift; (void)pairs;
    if (n < 1 || n > 16384 || t < 1 || Word(t) > 8u || cap < 1 || Word(cap) > 192u || ns < 1 || ns > 1024) {
        if (!threadIdx.x) atomicMax(err, 3);
        return;
    }
    __shared__ __align__(32) Ns12NineTile T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int a = warp / 3, aw = warp - 3 * a;
    int base = 4 * blockIdx.x, i = base + a;
    if (tid < 16) T.a1[tid] = desc_ptr<const gfloat*>(desc, DESC_A1)[tid];
    else if (tid < 32) T.a2[tid - 16] = desc_ptr<const gfloat*>(desc, DESC_A2)[tid - 16];
    else if (tid < 40) T.wp2[tid - 32] = desc_ptr<const gfloat*>(desc, DESC_WP2)[tid - 32];
    else if (tid < 44) {
        int ia = base + (tid - 40);
        int tia = (ia < n) ? atype[ia] : 0;
        if (ia < n && Word(tia) >= Word(t)) { atomicMax(err, 3); tia = 0; }
        T.ti[tid - 40] = tia;
    }
    if (aw == 0 && lane < 2) T.counts[a][6 + lane] = 0;
    int ti = (i < n) ? atype[i] : 0;
    int count = (i < n) ? cnt[i] : 0;
    if (i < n && (Word(ti) >= Word(t) || Word(count) > Word(cap))) {
        if (aw == 0 && !lane) atomicMax(err, 3);
        ti = count = 0;
    }
    const int64_t row = int64_t(i) * cap;
    const int dstride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);

    int e0 = aw * 32 + lane;
    auto one = load_packet(x, atype, nbr, shifts, err, n, t, cap, ns, i, e0, count);
    auto two = load_packet(x, atype, nbr, shifts, err, n, t, cap, ns, i, e0 + 96, count);
    bool keep0 = one.live, keep1 = two.live;
    fvec4 pkt0 = one.packet, pkt1 = two.packet;
    Word mask0 = __ballot_sync(0xffffffffu, keep0);
    Word mask1 = __ballot_sync(0xffffffffu, keep1);
    if (!lane) {
        T.counts[a][aw] = __popc(mask0);
        T.counts[a][aw + 3] = __popc(mask1);
    }
    if (!aw && keep0) {
        desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + __popc(mask0 & ((1u << lane) - 1))] = pkt0;
    }
    float acc_ang[16] = {}, acc_sc[8] = {}, acc_d0 = 0.0f, acc_dp = 0.0f;
    moments10<Ilp4>(keep0, mask0, lane, ti, int(Word(__float_as_int(pkt0.w)) >> 24), t,
                    pkt0.x, pkt0.y, pkt0.z, desc, cap, acc_ang, acc_sc, acc_d0, acc_dp);
    if (mask1) {
        moments10<Ilp4>(keep1, mask1, lane, ti, int(Word(__float_as_int(pkt1.w)) >> 24), t,
                        pkt1.x, pkt1.y, pkt1.z, desc, cap, acc_ang, acc_sc, acc_d0, acc_dp);
    }
    if (mask0 | mask1) {
        stier_k1::fold_1te(acc_ang, acc_sc, acc_d0, acc_dp, lane, T.fit.share.edge[a].partial[aw]);
    } else {
        T.fit.share.edge[a].partial[aw][lane] = 0.0f;
        if (lane < 10) T.fit.share.edge[a].partial[aw][32 + lane] = 0.0f;
    }
    __syncthreads_lm();

    {
        stier_vec::ivec4 c03 = *reinterpret_cast<const stier_vec::ivec4*>(T.counts[a]);
        stier_vec::ivec4 c47 = *reinterpret_cast<const stier_vec::ivec4*>(T.counts[a] + 4);
        if (aw >= 1 && keep0) {
            int p0 = c03.x + ((aw == 2) ? c03.y : 0);
            int dst = p0 + __popc(mask0 & ((1u << lane) - 1));
            desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + dst] = pkt0;
        }
        if (keep1) {
            int p1 = c03.x + c03.y + c03.z + ((aw >= 1) ? c03.w : 0) + ((aw == 2) ? c47.x : 0);
            int dst = p1 + __popc(mask1 & ((1u << lane) - 1));
            desc_ptr<gvec4*>(desc, DESC_EDGE_DR)[row + dst] = pkt1;
        }
        if (aw == 0 && !lane && i < n) {
            desc_ptr<gint32*>(desc, DESC_ACT_CNT)[i] = c03.x + c03.y + c03.z + c03.w + c47.x + c47.y;
        }
    }
    if (aw == 0) {
        T.red[a][lane] = (T.fit.share.edge[a].partial[0][lane] + T.fit.share.edge[a].partial[1][lane]) + T.fit.share.edge[a].partial[2][lane];
        if (lane < 10) {
            T.red[a][32 + lane] = (T.fit.share.edge[a].partial[0][32 + lane] + T.fit.share.edge[a].partial[1][32 + lane]) + T.fit.share.edge[a].partial[2][32 + lane];
        } else if (lane < 16) {
            T.red[a][32 + lane] = 0.0f;
        }
        __syncwarp(0xffffffffu);
    }

    auto& ra = T.ro[a];
    stier_ro::fwd3_strided_g<4>(
        T.red[a], T.a1, T.a2, T.wp2, mean0, meanp, lane, aw,
        stier_ro::F0XorView<4>{T.fit.act0 + a}, T.red[a], T.red[a] + 32, ra.vt, ra.pq, ra.u);
    __syncthreads_lm();

    const auto w3 = desc_ptr<const gfloat*>(desc, DESC_FW3);
    float d0 = 0.0f, d1 = 0.0f, saved = 0.0f;
    fvec4 nqa{}, nqb{};
    ns12_wsk_layer_9bar<0, false>(T.fit, fw0_pk4, fw1_pk4, desc_ptr<const gfloat*>(desc, DESC_B0_TYPE), w3, T.ti, dstride, d0, d1, saved, nqa, nqb);
    ns12_wsk_layer_9bar<1, false>(T.fit, fw1_pk4, fw2_pk4, desc_ptr<const gfloat*>(desc, DESC_FB1), w3, T.ti, dstride, d0, d1, saved, nqa, nqb);
    ns12_wsk_layer_9bar<2, false>(T.fit, fw2_pk4, fw2_t_pk4, desc_ptr<const gfloat*>(desc, DESC_FB2), w3, T.ti, dstride, d0, d1, saved, nqa, nqb);
    ns12_wsk_layer_9bar<3, false>(T.fit, fw2_t_pk4, fw1_t_pk4, nullptr, w3, T.ti, dstride, d0, d1, saved, nqa, nqb);
    ns12_wsk_layer_9bar<4, false>(T.fit, fw1_t_pk4, fw0_t64_pk4, nullptr, w3, T.ti, dstride, d0, d1, saved, nqa, nqb);
    ns12_wsk_layer_9bar<5, false>(T.fit, fw0_t64_pk4, nullptr, nullptr, w3, T.ti, dstride, d0, d1, saved, nqa, nqb);

    int out_i = (i < n) ? i : base;
    gfloat* out_ptr = desc_ptr<gfloat*>(desc, DESC_G_RED) + int64_t(out_i) * 48;
    stier_ro::reverse_typed_ns12(
        out_ptr, Features<4>{T.fit.act0 + a}, ra.vt, ra.pq,
        T.red[a][44], T.red[a][45], T.fit.share.rest.s.wave[a],
        T.fit.share.rest.act1 + 48 * a, aw, lane, i < n,
        T.a1, T.a2, T.wp2, T.red[a], T.red[a] + 32, ra.u);
}
} // namespace al_ns

extern "C" __global__ __launch_bounds__(384) void v12_k12_a01s_ns12_pair10_e0(STIER_FUSED_ARGS) {
    #pragma clang fp contract(off)
    al_ns::run_pair10<true>(x, atype, nbr, cnt, shifts, desc, err, scale, shift, pairs,
                            fw0_pk4, fw1_pk4, fw2_pk4, fw2_t_pk4, fw1_t_pk4, fw0_t64_pk4,
                            fb3, mean0, meanp, n, t, cap, ns);
}

#elif STIER_UNIT == 6
// ============================================================================
// Unit 6: v12_k3_sym_1te_lms_64t_post_f0 (Certified :v16 A01-S NS12 LMS-staged 1TE K3, 102r/1504B/2bar/7fen, 0-ULP)
// ============================================================================
namespace stier_k3_lms {
struct alignas(32) SymOneTeLms {
    float sc_ij[64], sh_ij[64], sc_ji[64], sh_ji[64]; // 1024 B (T <= 8)
    float gi[48];                                     //  192 B (offset 1024, 32B aligned)
    double sums[2][4];                                //   64 B (offset 1216, 32B aligned)
    double baoab[24];                                 //  192 B (offset 1280, 32B aligned -> total 1472 B!)
};

DEVICE void uber_kick_1te_lms_64t_post(
    SymOneTeLms& sm, const double* __restrict__ X, const int32_t* __restrict__ atype,
    const uint64_t* __restrict__ desc, double* __restrict__ force, double* __restrict__ x_out,
    const double* __restrict__ x_ref, double* __restrict__ vel, const double* __restrict__ mass,
    const double* __restrict__ inv_mass, const double* __restrict__ sqrt_invm,
    double* __restrict__ ke_accum, const double* __restrict__ params, const int64_t* __restrict__ tape,
    int* __restrict__ status, int n, int t, int cap, int ns, int sub_step, int flags
) {
    #pragma clang fp contract(off)
    constexpr int Lanes = 64;
    constexpr int NW = 2;
    constexpr bool SymFencePairs = false;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int i = blockIdx.x;
    if (i >= n) return;
    const auto G_RED = desc_ptr<const gfloat*>(desc, DESC_G_RED);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(desc, DESC_SPLINE_TAB);
    const auto geom = desc_ptr<const gvec4*>(desc, DESC_EDGE_DR);
    const auto scale = desc_ptr<const gfloat*>(desc, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(desc, DESC_SHIFT8);
    const int pitch = (n + 31) & ~31;
    const int stride = 1 + int(reinterpret_cast<uint64_t>(desc) >> 62);
    int ti = clamp_type(atype[i], t);
    int t_use = (t <= 8) ? t : 8;
    if (tid < 48) sm.gi[tid] = G_RED[int64_t(48) * i + tid];
    for (int k = tid; k < 8 * t_use; k += Lanes) {
        int tj_k = k >> 3, c_k = k & 7;
        int ij = 8 * (ti * t + tj_k) + c_k, ji = 8 * (tj_k * t + ti) + c_k;
        sm.sc_ij[k] = scale[ij];
        sm.sh_ij[k] = shift[ij];
        sm.sc_ji[k] = scale[ji];
        sm.sh_ji[k] = shift[ji];
    }
    int raw = desc_ptr<const gint32*>(desc, DESC_ACT_CNT)[i];
    int count = raw < 0 ? 0 : raw > cap ? cap : raw;
    __syncthreads_lm();

    const float* s_gi = sm.gi;
    const float* s_sc_ij = sm.sc_ij;
    const float* s_sh_ij = sm.sh_ij;
    const float* s_sc_ji = sm.sc_ji;
    const float* s_sh_ji = sm.sh_ji;
    double ax = 0.0, ay = 0.0, az = 0.0;
    #pragma unroll 1
    for (int e = tid; e < count; e += Lanes) {
        fvec4 pkt = geom[int64_t(i) * cap + e];
        Word tag = Word(__float_as_int(pkt.w));
        int j = (tag >> 10) & 16383;
        int sid = tag & 1023;
        int tj = tag >> 24;
        if (j >= n || sid >= ns) continue;
        if (tj >= t_use) tj = 0;
        float dx = pkt.x, dy = pkt.y, dz = pkt.z;
        #include "v11_sym_eval.inc"
    }
    if ((w << 5) < count) {
        ax = wsum64_3arg(ax); ay = wsum64_3arg(ay); az = wsum64_3arg(az);
    }
    if (!lane) {
        sm.sums[w][0] = ax; sm.sums[w][1] = ay; sm.sums[w][2] = az;
    }
    if (x_out && w == 1 && lane < 21) {
        stier_k3::baoab_preload_lane(lane, i, X, vel, x_ref, mass, inv_mass, sqrt_invm,
                                     ke_accum, params, tape, sub_step, pitch, flags, sm.baoab);
    }
    __syncthreads_lm();
    if (tid) return;
    ax = 0.0; ay = 0.0; az = 0.0;
    #pragma unroll
    for (int k = 0; k < NW; ++k) {
        ax += sm.sums[k][0]; ay += sm.sums[k][1]; az += sm.sums[k][2];
    }
    if (x_out) {
        stier_k3::baoab_finish_from_lms(i, ax, ay, az, sm.baoab, force, x_out, vel, ke_accum, status, flags);
    } else {
        stier_k3::baoab_finish_final(i, ax, ay, az, X, force, x_ref, vel, mass, inv_mass,
                                     ke_accum, params,
                                     const_cast<int32_t*>(reinterpret_cast<const int32_t*>(tape)),
                                     status, sub_step, flags);
    }
}
} // namespace stier_k3_lms

extern "C" __global__ __launch_bounds__(64) void v12_k3_sym_1te_lms_64t_post_f0(STIER_K3_ARGS) {
    #pragma clang fp contract(off)
    (void)shifts; (void)perm;
    __shared__ __align__(32) stier_k3_lms::SymOneTeLms sm;
    stier_k3_lms::uber_kick_1te_lms_64t_post(
        sm, x, atype, desc, force, x_out, x_ref, vel, mass, inv_mass, sqrt_invm,
        ke_accum, params,
        x_out ? tape : reinterpret_cast<const int64_t*>(rng_state),
        status, n, t, cap, ns, x_out ? sub_step : pitch, flags);
}
#endif
