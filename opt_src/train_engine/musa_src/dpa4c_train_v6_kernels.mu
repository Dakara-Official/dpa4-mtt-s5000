// DPA4C native training. One immutable snapshot per step, one destination owner per parameter.
#include <musa_runtime.h>
#include <math.h>
#include "dpa4c_train_v6_abi.h"

#define DEV __device__ __forceinline__
#define ARGS const uint64_t* __restrict__ desc, int p0, int p1, int p2, int p3, int p4, int p5

namespace {
static_assert(sizeof(uintptr_t) == sizeof(uint64_t), "Expected 64-bit device pointers");

/* Explicit global address_space(1) types (eliminates generic AS0 branch checks in mcc 5.2.0) */
typedef float             gfloat             __attribute__((address_space(1)));
typedef double            gdouble            __attribute__((address_space(1)));
typedef int32_t           gint32             __attribute__((address_space(1)));
typedef uint64_t          guint64            __attribute__((address_space(1)));
typedef float             fvec4              __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef fvec4             gvec4              __attribute__((address_space(1)));
typedef int32_t           ivec4              __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef ivec4             gint4              __attribute__((address_space(1)));
static_assert(sizeof(ivec4) == 16 && alignof(ivec4) == 16, "group edge layout");
template <typename PtrT>
__device__ __forceinline__ PtrT desc_ptr(const uint64_t* __restrict__ desc, int slot) {
    const guint64* gdesc = reinterpret_cast<const guint64*>(reinterpret_cast<uintptr_t>(desc));
    return reinterpret_cast<PtrT>(static_cast<uintptr_t>(gdesc[slot * 2]));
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

DEV float sigmoid_f32(float x) {
    const float neg = -x;
    return neg > 80.0f ? 0.0f : 1.0f / (1.0f + expf(neg));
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

/* Exact Bessel basis + radial derivative + cached sine and cosine, Taylor branch for |z| < 0.25 */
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
        __sincosf(y, &sz, &cz);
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

__device__ __forceinline__ void bessel_from_sc(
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

// Preserve the R13 feature order. G_RED stores angular channels first.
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

struct alignas(16) Vec3 {
    alignas(16) float e[3][4];
    DEV float& operator[](int i) { return e[i][0]; }
    DEV float operator[](int i) const { return e[i][0]; }
};

struct alignas(16) Vec5 {
    alignas(16) float e[5][4];
    DEV float& operator[](int i) { return e[i][0]; }
    DEV float operator[](int i) const { return e[i][0]; }
};

/* Bilinear B222 gradient kernel H_mc(a, b) for mc in 0..4 (shared by K05, K08, K10) */
__device__ __forceinline__ float ro_b222_H(int mc, const Vec5& a, const Vec5& b) {
    const float c1 = 0.23904572186687872f;
    const float c2 = 0.20701966780270625f;
    if (mc == 0) return c1 * (a[0]*b[2] + b[0]*a[2]) - c2 * (a[1]*b[3] + a[3]*b[1]);
    if (mc == 1) return -0.5f * c1 * (a[1]*b[2] + b[1]*a[2]) + c2 * (a[1]*b[4] + b[1]*a[4] - a[0]*b[3] - b[0]*a[3]);
    if (mc == 2) return c1 * (a[0]*b[0] + a[4]*b[4] - 0.5f * (a[1]*b[1] + a[3]*b[3]) - a[2]*b[2]);
    if (mc == 3) return -0.5f * c1 * (a[3]*b[2] + b[3]*a[2]) + c2 * (-a[3]*b[4] - b[3]*a[4] - a[0]*b[1] - b[0]*a[1]);
    return c1 * (a[4]*b[2] + b[4]*a[2]) + c2 * (a[1]*b[1] - a[3]*b[3]);
}

// Retain the quadratic forms and cubic gradients across the fitting network.
struct alignas(16) RoF1Persist {
    alignas(16) float a1[4][4], a2[4][4], wp[4][4];
    alignas(16) float v[3][4], t2[5][4];
    alignas(16) Vec5 p, q;
    alignas(16) Vec3 u_probe[2][4], Q[2][3];
    alignas(16) Vec5 H_pp, H_pq, H_qq;
};

struct alignas(16) RoF3Persist : RoF1Persist {
    alignas(16) float dv[3][4], dt2[5][4];
    alignas(16) Vec5 dp, dq;
    alignas(16) Vec3 du_probe[2][4], dQ[2][3];
};

struct alignas(16) RoWork {
    alignas(16) float g[64], dg[64];
    alignas(16) float gv[3][4], dgv[3][4];
    alignas(16) float gp[2][8], dgp[2][8], dh[4][8];
};

DEV void save_Q(Vec3 (&q)[3], int j, float xx, float yy, float zz,
                float xy, float yz, float xz) {
    if (j < 3) {
        q[j][0] = j == 0 ? xx : (j == 1 ? xy : xz);
        q[j][1] = j == 0 ? xy : (j == 1 ? yy : yz);
        q[j][2] = j == 0 ? xz : (j == 1 ? yz : zz);
    }
}

DEV void save_cubic(RoF1Persist& rp, int lane) {
    int mc = lane%5;
    float h = ro_b222_H(mc, lane < 10 ? rp.p : rp.q, lane < 5 ? rp.p : rp.q);
    if (lane < 5) rp.H_pp[mc] = h;
    else if (lane < 10) rp.H_pq[mc] = h;
    else rp.H_qq[mc] = h;
}

// Warp 0 builds the common projections. After the CTA fence, warp 0
// owns the quartics and B112 while warp 1 owns the cubic cache and B222.
__device__ __forceinline__ void readout_fwd(
    const float* __restrict__ mb,
    const gfloat* __restrict__ mean,
    const gfloat* __restrict__ invs,
    const gfloat* __restrict__ t_emb,
    float div0, float divp, int32_t ti,
    RoF1Persist& rp,
    float* __restrict__ out,
    int tid
) {
    if (tid < 32) {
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
    }
    __syncthreads();

    // Each warp consumes its own intermediates before the fitting barrier.
    if (tid < 32) {
        const float inv_s2 = 0.7071067811865475f;
        const float inv_s6 = 0.4082482904638631f;
        if (tid < 8) {
            int k = tid >> 2, j = tid & 3;
            const Vec5& pk = (k == 0) ? rp.p : rp.q;
            float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
            float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
            save_Q(rp.Q[k],j,Q_xx,Q_yy,Q_zz,Q_xy,Q_yz,Q_xz);
            float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
            float ux = Q_xx*vx + Q_xy*vy + Q_xz*vz;
            float uy = Q_xy*vx + Q_yy*vy + Q_yz*vz;
            float uz = Q_xz*vx + Q_yz*vy + Q_zz*vz;
            rp.u_probe[k][j][0] = ux;
            rp.u_probe[k][j][1] = uy;
            rp.u_probe[k][j][2] = uz;
            int qb = 52 + k * 4 + j;
            out[qb] = (ux*ux + uy*uy + uz*uz - mean[qb]) * invs[qb];
        }
        __syncwarp(0xffffffffu);
        if (tid < 20) {
            const float c112 = -0.4472135954999579f, c112_s2 = -0.6324555320336759f;
            int pair_idx = tid >> 1, k = tid & 1;
            int i = ro_tri_i(pair_idx), j = ro_tri_j(pair_idx);
            float sc = (i == j) ? c112 : c112_s2;
            float d = rp.v[0][i]*rp.u_probe[k][j][0] + rp.v[1][i]*rp.u_probe[k][j][1] + rp.v[2][i]*rp.u_probe[k][j][2];
            int slot = 28 + pair_idx * 2 + k;
            out[slot] = (d * sc - mean[slot]) * invs[slot];
        }
    } else if (tid < 64) {
        const int lane = tid - 32;
        if (lane < 15) save_cubic(rp, lane);
        __syncwarp(0xffffffffu);
        if (lane < 4) {
            const int bi = lane;
            const Vec5& H = bi < 2 ? rp.H_pp : rp.H_qq;
            const Vec5& x = (bi & 1) ? rp.q : rp.p;
            float bv = 0;
            #pragma unroll
            for (int mc = 0; mc < 5; ++mc) bv = fmaf(H[mc], x[mc], bv);
            if (bi == 1 || bi == 2) bv *= 1.7320508075688772f;
            out[48 + bi] = (bv - mean[48 + bi]) * invs[48 + bi];
        }
    }
}

__device__ __forceinline__ void readout_jvp(
    const float* __restrict__ mb,
    const float* __restrict__ dmb,
    const float* __restrict__ dd,
    const gfloat* __restrict__ invs,
    RoF3Persist& rp,
    float* __restrict__ ob,
    int tid
) {
    if (tid < 32) {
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
    }
    __syncthreads();

    // Each warp consumes its own intermediates before the fitting barrier.
    if (tid < 32) {
        const float inv_s2 = 0.7071067811865475f;
        const float inv_s6 = 0.4082482904638631f;
        if (tid < 8) {
            int k = tid >> 2, j = tid & 3;
            const Vec5& pk  = (k == 0) ? rp.p  : rp.q;
            const Vec5& dpk = (k == 0) ? rp.dp : rp.dq;
            float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
            float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
            float dQ_xy = dpk[0]*inv_s2, dQ_yz = dpk[1]*inv_s2, dQ_xz = dpk[3]*inv_s2;
            float dQ_xx = -dpk[2]*inv_s6 + dpk[4]*inv_s2, dQ_yy = -dpk[2]*inv_s6 - dpk[4]*inv_s2, dQ_zz = 2.0f*dpk[2]*inv_s6;
            save_Q(rp.Q[k],j,Q_xx,Q_yy,Q_zz,Q_xy,Q_yz,Q_xz);
            float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
            save_Q(rp.dQ[k],j,dQ_xx,dQ_yy,dQ_zz,dQ_xy,dQ_yz,dQ_xz);
            float dvx = rp.dv[0][j], dvy = rp.dv[1][j], dvz = rp.dv[2][j];
            float ux = Q_xx*vx + Q_xy*vy + Q_xz*vz;
            float uy = Q_xy*vx + Q_yy*vy + Q_yz*vz;
            float uz = Q_xz*vx + Q_yz*vy + Q_zz*vz;
            float dux = dQ_xx*vx + dQ_xy*vy + dQ_xz*vz + Q_xx*dvx + Q_xy*dvy + Q_xz*dvz;
            float duy = dQ_xy*vx + dQ_yy*vy + dQ_yz*vz + Q_xy*dvx + Q_yy*dvy + Q_yz*dvz;
            float duz = dQ_xz*vx + dQ_yz*vy + dQ_zz*vz + Q_xz*dvx + Q_yz*dvy + Q_zz*dvz;
            rp.u_probe[k][j][0] = ux; rp.u_probe[k][j][1] = uy; rp.u_probe[k][j][2] = uz;
            rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy; rp.du_probe[k][j][2] = duz;
            int qb = 52 + k * 4 + j;
            ob[qb] = (2.0f * (dux*ux + duy*uy + duz*uz)) * invs[qb];
        }
        __syncwarp(0xffffffffu);
        if (tid < 20) {
            const float c112 = -0.4472135954999579f, c112_s2 = -0.6324555320336759f;
            int pair_idx = tid >> 1, k = tid & 1;
            int i = ro_tri_i(pair_idx), j = ro_tri_j(pair_idx);
            float sc = (i == j) ? c112 : c112_s2;
            float d = (rp.dv[0][i]*rp.u_probe[k][j][0] + rp.v[0][i]*rp.du_probe[k][j][0])
                    + (rp.dv[1][i]*rp.u_probe[k][j][1] + rp.v[1][i]*rp.du_probe[k][j][1])
                    + (rp.dv[2][i]*rp.u_probe[k][j][2] + rp.v[2][i]*rp.du_probe[k][j][2]);
            int slot = 28 + pair_idx * 2 + k;
            ob[slot] = sc * d * invs[slot];
        }
    } else if (tid < 64) {
        const int lane = tid - 32;
        if (lane < 15) save_cubic(rp, lane);
        __syncwarp(0xffffffffu);
        if (lane < 4) {
            const float sqrt3  = 1.7320508075688772f;
            int bi = lane;
            float s = 0.0f;
            #pragma unroll
            for (int mc = 0; mc < 5; ++mc) {
                if (bi == 0) {
                    s += 3.0f * rp.H_pp[mc] * rp.dp[mc];
                } else if (bi == 1) {
                    s += sqrt3 * (2.0f * rp.H_pq[mc] * rp.dp[mc] + rp.H_pp[mc] * rp.dq[mc]);
                } else if (bi == 2) {
                    s += sqrt3 * (rp.H_qq[mc] * rp.dp[mc] + 2.0f * rp.H_pq[mc] * rp.dq[mc]);
                } else {
                    s += 3.0f * rp.H_qq[mc] * rp.dq[mc];
                }
            }
            ob[48 + bi] = s * invs[48 + bi];
        }
    }
}

DEV float sum4(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    return x;
}

DEV float sum_32(float x) {
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, mask);
    return x;
}

// Eight lanes per Cartesian coordinate, four per probe. The triangular
// B112 dot uses the same left/right order as forward. Sum the Q adjoint
// across channels and the v adjoint across probes.
template<bool MIX, class R>
DEV void reverse_probes(const R& rp, RoWork& w, int tid) {
    const int j = tid&3, k = (tid>>2)&1, co = (tid>>3)%3;
    const int probe = tid&7;
    float gu = 0, gv = 0, dgu = 0, dgv = 0;
    if (tid < 24) {
        float a = 2.0f*w.g[52+probe];
        gu = a*rp.u_probe[k][j][co];
        if constexpr (MIX)
            dgu = 2.0f*w.dg[52+probe]*rp.u_probe[k][j][co] + a*rp.du_probe[k][j][co];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int sl = 28+2*ro_sym_pair(j,m)+k;
            float scale = m == j ? -0.4472135954999579f : -0.6324555320336759f;
            float s = scale*w.g[sl];
            if (m <= j) {
                gu += s*rp.v[co][m];
                if constexpr (MIX) dgu += scale*w.dg[sl]*rp.v[co][m] + s*rp.dv[co][m];
            }
            if (m >= j) {
                gv += s*rp.u_probe[k][m][co];
                if constexpr (MIX)
                    dgv += scale*w.dg[sl]*rp.u_probe[k][m][co] + s*rp.du_probe[k][m][co];
            }
        }
    }
    float qv = 0, dqv = 0;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float u = __shfl_sync(0xffffffffu, gu, probe+8*r);
        qv += rp.Q[k][co][r]*u;
        if constexpr (MIX) {
            float du = __shfl_sync(0xffffffffu, dgu, probe+8*r);
            dqv += rp.Q[k][co][r]*du;
        }
    }
    gv += qv;
    gv += __shfl_xor_sync(0xffffffffu, gv, 4);
    if (tid < 24 && !k) w.gv[co][j] = gv;
    if constexpr (MIX) {
        #pragma unroll
        for (int r = 0; r < 3; ++r)
            dqv += rp.dQ[k][co][r]*__shfl_sync(0xffffffffu, gu, probe+8*r);
        dgv += dqv;
        dgv += __shfl_xor_sync(0xffffffffu, dgv, 4);
        if (tid < 24 && !k) w.dgv[co][j] = dgv;
    }
    // The cyclic off-diagonals are xy, yz, xz. Only two traceless
    // combinations of the three diagonal terms enter the l=2 basis.
    constexpr float s2 = 0.7071067811865475f, s6 = 0.4082482904638631f;
    int next = (co+1)%3, pos = co == 2 ? 3 : co;
    float un = __shfl_sync(0xffffffffu, gu, probe+8*next);
    float v = rp.v[co][j], vn = rp.v[next][j];
    float diag = sum4(gu*v), off = sum4(gu*vn+un*v);
    float yy = __shfl_sync(0xffffffffu, diag, probe+8);
    float zz = __shfl_sync(0xffffffffu, diag, probe+16);
    if (tid < 24 && !j) {
        w.gp[k][pos] = off*s2;
        if (!co) {
            w.gp[k][2] = (-diag-yy+2.0f*zz)*s6;
            w.gp[k][4] = (diag-yy)*s2;
        }
    }
    if constexpr (MIX) {
        float dun = __shfl_sync(0xffffffffu, dgu, probe+8*next);
        float dv = rp.dv[co][j], dvn = rp.dv[next][j];
        float d = sum4(dgu*v+gu*dv), e = sum4(dgu*vn+gu*dvn+dun*v+un*dv);
        float dy = __shfl_sync(0xffffffffu, d, probe+8);
        float dz = __shfl_sync(0xffffffffu, d, probe+16);
        if (tid < 24 && !j) {
            w.dgp[k][pos] = e*s2;
            if (!co) {
                w.dgp[k][2] = (-d-dy+2.0f*dz)*s6;
                w.dgp[k][4] = (d-dy)*s2;
            }
        }
    }
    __syncwarp(0xffffffffu);
    if (tid < 5) {
        constexpr float s3 = 1.7320508075688772f;
        float pp = rp.H_pp[tid], pq = rp.H_pq[tid], qq = rp.H_qq[tid];
        float a0 = w.g[48], a1 = w.g[49]*s3, a2 = w.g[50]*s3, a3 = w.g[51];
        w.gp[0][tid] += 3.0f*a0*pp + 2.0f*a1*pq + a2*qq;
        w.gp[1][tid] += a1*pp + 2.0f*a2*pq + 3.0f*a3*qq;
        if constexpr (MIX) {
            float b0 = w.dg[48], b1 = w.dg[49]*s3, b2 = w.dg[50]*s3, b3 = w.dg[51];
            float pdp = w.dh[0][tid], mix = w.dh[1][tid]+w.dh[2][tid], qdq = w.dh[3][tid];
            w.dgp[0][tid] += 3.0f*b0*pp + 2.0f*b1*pq + b2*qq
                           + 6.0f*a0*pdp + 2.0f*a1*mix + 2.0f*a2*qdq;
            w.dgp[1][tid] += b1*pp + 2.0f*b2*pq + 3.0f*b3*qq
                           + 2.0f*a1*pdp + 2.0f*a2*mix + 6.0f*a3*qdq;
        }
    }
    __syncwarp(0xffffffffu);
}

// Lanes 0..11 own v, 12..31 own t2. Keep both gradients in the lane
// through the alignment transpose and the parameter contractions.
template<bool MIX, class R>
DEV void angular_grad(const R& rp, const RoWork& w, int tid, float& g, float& dg) {
    const int j = tid&3, row = tid/4;
    const bool vec = row < 3;
    const int h = vec ? row : row-3;
    g = vec ? 0.0f : w.gp[0][h]*rp.wp[j][0] + w.gp[1][h]*rp.wp[j][1];
    if constexpr (MIX)
        dg = vec ? 0.0f : w.dgp[0][h]*rp.wp[j][0] + w.dgp[1][h]*rp.wp[j][1];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int sl = (vec ? 8 : 18)+ro_sym_pair(j,m);
        float f = m == j ? 2.0f : 1.4142135623730951f;
        float a = w.g[sl]*f, v = vec ? rp.v[h][m] : rp.t2[h][m];
        g += a*v;
        if constexpr (MIX) {
            float dv = vec ? rp.dv[h][m] : rp.dt2[h][m];
            dg += (w.dg[sl]*f)*v + a*dv;
        }
    }
    if (vec) {
        g += w.gv[h][j];
        if constexpr (MIX) dg += w.dgv[h][j];
    }
}

DEV float alignment_transpose(const RoF1Persist& rp, float g, int tid) {
    const float* a = tid < 12 ? rp.a1[tid&3] : rp.a2[tid&3];
    float v = 0;
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        v += __shfl_sync(0xffffffffu, g, (tid&28)+m)*a[m];
    return v;
}

DEV void readout_bwd1_w32(const float* mb, const float* gx, const gfloat* invs,
                          float inv0, float inv1, const RoF1Persist& rp,
                          RoWork& w, gfloat* gr, float* gred, int tid) {
    float g0 = gx[tid]*invs[tid];
    w.g[tid] = g0;
    w.g[32+tid] = gx[32+tid]*invs[32+tid];
    float dot0 = sum_8(tid < 8 ? g0*mb[tid] : 0.0f);
    if (tid < 8) gr[32+tid] = gred[32+tid] = g0*inv0;
    if (tid >= 10 && tid < 16) gr[32+tid] = gred[32+tid] = 0.0f;
    __syncwarp(0xffffffffu);
    reverse_probes<false>(rp,w,tid);
    float g, unused = 0;
    angular_grad<false>(rp,w,tid,g,unused);
    float gm = alignment_transpose(rp,g,tid);
    gr[tid] = gred[tid] = gm*inv1;
    float dot1 = sum_32(gm*mb[8+tid]);
    if (tid == 0) gr[40] = gred[40] = (w.g[60]-dot0*inv0)*(0.5f*inv0);
    if (tid == 1) gr[41] = gred[41] = (w.g[61]-dot1*inv1)*(0.5f*inv1);
}

DEV void readout_bwd2_w32(const float* mb, const float* dmb, const gfloat* gx,
                          const float* dgx, const gfloat* gr, const float* dd,
                          const gfloat* invs, float inv0, float inv1, const RoF3Persist& rp,
                          RoWork& w, float* tgo, gfloat* po, int tid) {
    w.g[tid] = gx[tid]*invs[tid];
    w.g[32+tid] = gx[32+tid]*invs[32+tid];
    w.dg[tid] = dgx[tid]*invs[tid];
    w.dg[32+tid] = dgx[32+tid]*invs[32+tid];
    if (tid < 8) {
        tgo[tid] = (w.dg[tid]-gr[32+tid]*dd[0])*inv0;
        po[40+tid] = dgx[62+tid]*invs[62+tid];
    }
    if (tid < 20) {
        int group = tid/5;
        w.dh[group][tid%5] = ro_b222_H(tid%5, (group&1) ? rp.q : rp.p,
                                      group >= 2 ? rp.dq : rp.dp);
    }
    __syncwarp(0xffffffffu);
    reverse_probes<true>(rp,w,tid);
    float g, dg;
    angular_grad<true>(rp,w,tid,g,dg);
    // dgm = J^T dgx + dJ^T gx, then differentiate the normalization.
    float dgm = alignment_transpose(rp,dg,tid);
    tgo[8+tid] = (dgm-gr[tid]*dd[1])*inv1;

    // WA1 preserves the three primal products followed by the three tangent
    // products. WA2 and WP2 fold one paired term per harmonic in row order.
    const int j = tid&3, r = (tid>>2)&3, src = (tid < 16 ? 0 : 12)+j;
    float da = 0;
    #pragma unroll
    for (int h = 0; h < 5; ++h) {
        float a = __shfl_sync(0xffffffffu, dg, src+4*h);
        float b = __shfl_sync(0xffffffffu, g, src+4*h);
        if (tid < 16) {
            if (h < 3) da += mb[8+4*h+r]*a;
        } else {
            da += mb[20+4*h+r]*a + dmb[20+4*h+r]*b;
        }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float b = __shfl_sync(0xffffffffu, g, j+4*h);
        if (tid < 16) da += dmb[8+4*h+r]*b;
    }
    po[tid] = da;
    float p = 0, q = 0;
    if (tid >= 12) {
        int h = (tid-12)/4;
        float t = rp.t2[h][j], dt = rp.dt2[h][j];
        p = t*w.dgp[0][h] + dt*w.gp[0][h];
        q = t*w.dgp[1][h] + dt*w.gp[1][h];
    }
    float wp = 0;
    #pragma unroll
    for (int h = 0; h < 5; ++h) {
        int from = 12+4*h+((tid>>1)&3);
        float a = __shfl_sync(0xffffffffu, p, from);
        float b = __shfl_sync(0xffffffffu, q, from);
        wp += (tid&1) ? b : a;
    }
    if (tid < 8) po[32+tid] = wp;
}

#define I(slot) desc_ptr<gint32*>(desc, slot)
#define F(slot) desc_ptr<gfloat*>(desc, slot)
#define D(slot) desc_ptr<gdouble*>(desc, slot)

DEV int warp_or(int bad) {
    #pragma unroll
    for (int m = 16; m; m >>= 1)
        bad |= __shfl_xor_sync(0xffffffffu, bad, m);
    return bad;
}

DEV int channel(int k) { return k < 8 ? k : (k & 3); }
DEV int harmonic(int k) { return k < 8 ? 0 : (k-4)/4; }

static_assert(DPA4C_V6_R_TILE == 8, "one radius per warp");
static_assert(DPA4C_V6_FINAL_STATUS == DPA4C_V6_PF_FIRST && DPA4C_V6_NSTATUS == DPA4C_V6_FINAL_STATUS+1, "status ownership");
static_assert(DPA4C_V6_PRAD_STRIDE >= DPA4C_V6_NRAD && DPA4C_V6_PRAD_STRIDE % 32 == 0, "radial alignment");
static_assert(DPA4C_V6_NRAD == 16+16*48+24*8, "radial parameter span");
static_assert(DPA4C_V6_PACK_STRIDE == 2*(72+96+96)*96, "K4 pack span");
static_assert(DPA4C_V6_JET_STRIDE == 4*4 && DPA4C_V6_TAPE_STRIDE == DPRE+48 && DPA4C_V6_PF_STRIDE == JV+48, "cache spans");

// One warp per radius. Lanes 0..15 supply the basis and lanes 0..23
// compute one gate/value pair each. All lanes participate in the shuffles.
DEV void radial_forward(const uint64_t* desc, const gfloat* w, const gint32* meta,
                        int tile, int plane) {
    const int lane = threadIdx.x&31, g = tile*8 + (threadIdx.x >> 5);
    if (g >= meta[GROUPS]) return;
    const float radius = F(D_GRP_R)[meta[GRP_BASE]+g];
    const gint32* off = I(D_OFF);
    gfloat* tape = F(D_RAD_TAPE)+g*DPA4C_V6_TAPE_STRIDE;
    float b = 0, db = 0;
    if (lane < 16) {
        float cs, sn;
        bessel_eval<true>(radius,w[off[FREQ]+lane],true,b,db,cs,sn);
        tape[SC+2*lane] = sn;
        tape[SC+2*lane+1] = cs;
    }
    float z = 0, v = 0, dz = 0, dv = 0;
    const gfloat* a = w+off[RW0]+(lane < 24 ? lane : 0);
    #pragma unroll 4
    for (int k = 0; k < 16; ++k) {
        float x = __shfl_sync(0xffffffffu, b, k);
        float dx = __shfl_sync(0xffffffffu, db, k);
        float u = a[k*48], y = a[k*48+24];
        z = fmaf(x,u,z); v = fmaf(x,y,v);
        dz = fmaf(dx,u,dz); dv = fmaf(dx,y,dv);
    }
    float hidden = 0, tangent = 0;
    if (lane < 24) {
        tape[PRE+lane] = z; tape[PRE+24+lane] = v;
        tape[DPRE+lane] = dz; tape[DPRE+24+lane] = dv;
        float f, df;
        silu_d01(z,f,df);
        hidden = f*v;
        tangent = fmaf(df*dz,v,f*dv);
    }
    float val = 0, der = 0;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        int h = j*4+(lane >> 3);
        float weight = w[off[RW1]+j*32+lane];
        val = fmaf(__shfl_sync(0xffffffffu, hidden, h), weight, val);
        der = fmaf(__shfl_sync(0xffffffffu, tangent, h), weight, der);
    }
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    der += __shfl_xor_sync(0xffffffffu, der, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    der += __shfl_xor_sync(0xffffffffu, der, 16);
    if (lane < 8) {
        int j = ((lane >> 2)*plane+g)*4+(lane&3);
        F(D_JET16)[j] = val;
        F(D_JET16)[j+8*plane] = der;
    }
}

// Mask the address as well as the result. A predicated-off lane may issue
// its load on mp_31. The selected row must belong to the current object.
DEV int bounded(int x, int count) {
    return static_cast<unsigned>(x) < static_cast<unsigned>(count) ? x : 0;
}

struct alignas(16) PairForward {
    alignas(16) float center[8], neighbor[8], hidden[48];
};

DEV void pair_forward(const uint64_t* desc, const gfloat* w, int pair, int T, PairForward& s) {
    const int tid = threadIdx.x, c = tid&7, slice = (tid>>3)&3;
    const gint32* off = I(D_OFF);
    gfloat* pf = F(D_PF) + pair*DPA4C_V6_PF_STRIDE;
    if (tid < 8) {
        const gfloat* emb = w+off[TE];
        int a = pair/T, b = pair-a*T;
        s.center[c] = emb[I(D_TYPE_IDS)[a]*8+c];
        s.neighbor[c] = emb[I(D_TYPE_IDS)[b]*8+c];
    }
    __syncthreads();
    // Six waves, eight hidden channels each, four input slices per lane group.
    if (tid < 192) {
        int h = bounded(tid>>5,6)*8+c;
        const gfloat* row = w+off[PW0]+h;
        float g = 0, v = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = 4*slice+j;
            float x = slice < 2 ? s.center[k&7] : s.neighbor[k&7];
            g = fmaf(x, row[k*96], g);
            v = fmaf(x, row[k*96+48], v);
        }
        g += __shfl_xor_sync(0xffffffffu, g, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        g += __shfl_xor_sync(0xffffffffu, g, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (!slice) {
            float f, df;
            silu_d01(g, f, df);
            s.hidden[h] = f*v;
            pf[HIDDEN+h] = f*v;
            pf[JG+h] = df*v;
            pf[JV+h] = f;
        }
    }
    __syncthreads();
    // Keep both outputs with the same channel owner. Neither embedding
    // address depends on a predicated negative index.
    if (tid < 32) {
        float scale = 0, shift = 0;
        const gfloat* row = w+off[PW1]+c;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int k = 12*slice+j;
            scale = fmaf(s.hidden[k], row[16*k], scale);
            shift = fmaf(s.hidden[k], row[16*k+8], shift);
        }
        scale += __shfl_xor_sync(0xffffffffu, scale, 8);
        shift += __shfl_xor_sync(0xffffffffu, shift, 8);
        scale += __shfl_xor_sync(0xffffffffu, scale, 16);
        shift += __shfl_xor_sync(0xffffffffu, shift, 16);
        if (!slice) {
            float a = tanhf(0.1f*scale), b = tanhf(0.1f*shift);
            pf[GAMMA+c] = 1.0f+a;
            pf[SHIFT+c] = (s.center[c]+s.neighbor[c])+b;
            pf[DERIV+c] = 0.1f*(1.0f-a*a);
            pf[DERIV+8+c] = 0.1f*(1.0f-b*b);
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(256)
void dpa4c_v6_b0(ARGS) {
    (void)p0; (void)p5;
    alignas(16) __shared__ PairForward pair;
    const int tid = threadIdx.x, bid = blockIdx.x;
    const int raw = I(D_STEP)[0], limit = I(D_OFF)[PARAM_COUNT];
    const int step = raw < 0 ? 0 : raw;
    const int idx = step < limit - p3 ? step + p3 : limit;
    const int fid = (p4 & CACHE_ONLY) ? 0 : I(D_FRAMES)[idx];
    const gint32* meta = I(D_META) + fid*META_WORDS;
    int tile = (p4 & RAD_ONLY) ? bid : bid - p1*p1;
    if (tile >= 0 && tile*8 >= meta[GROUPS]) return;

    // The previous completion summary is immutable for the entire launch.
    int pending = I(D_BANK)[1];
    int bad = I(D_NF)[0] | (pending ? I(D_STATUS)[DPA4C_V6_FINAL_STATUS] : 0);
    int bank = I(D_BANK)[0] ^ (pending && !bad);
    if (!bid && !tid) {
        gint32* snap = I(D_SNAP);
        snap[SRC_BANK] = bank;
        snap[STICKY] = bad;
        snap[RAW_STEP] = raw;
        snap[SCHED_IDX] = idx;
        snap[FID] = fid;
    }
    const gfloat* w = F(D_P0+bank);
    if (tile < 0) pair_forward(desc, w, bid, p1, pair);
    else radial_forward(desc, w, meta, tile, p2*DPA4C_V6_R_TILE);
}

namespace {

// Each warp owns 32/S adjacent output columns and S K4 slices.
template<int S, int K, int Width>
DEV float gemv(const float* x, const gvec4* weight, int slice, int col, float bias) {
    static_assert(S == 4 || S == 8, "fit width");
    float a = slice == 0 ? bias : 0.0f, b = 0;
    const int safe = col < Width ? col : 0;
    #pragma unroll
    for (int n = 0; n < (K+S-1)/S; ++n) {
        int k = n*S+slice;
        if (k < K) {
            fvec4 v = weight[k*Width+safe];
            const float* u = x+4*k;
            float t = (n & 1) ? b : a;
            t = fmaf(u[3], v.w, fmaf(u[2], v.z, fmaf(u[1], v.y, fmaf(u[0], v.x, t))));
            if (n & 1) b = t;
            else a = t;
        }
    }
    float r = a+b;
    if constexpr (S == 8) r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 16);
    return r;
}

DEV int pack_base(int l) { return l == 0 ? 0 : (72+(l-1)*96)*96; }

struct alignas(16) Fit {
    // After the second forward barrier layer 0 is dead. Backward uses
    // layers 0, 2, 1 for gz2, gz1, gz0, respectively, with a fence per GEMV.
    alignas(16) float io[96];
    // The last GEMV barrier retires all layer readers before reverse readout.
    union {
        alignas(16) float layer[3][96];
        alignas(16) RoWork work;
    };
    alignas(16) double head[24];
};

template<bool MIX, int S>
DEV void fitting(const uint64_t* desc, int N, int i, int ti, int bank, Fit& s) {
    constexpr int WIDTH = 32/S;
    int tid = threadIdx.x, lane = tid&31;
    int col = (tid >> 5)*WIDTH + (lane & (WIDTH-1)), slice = lane/WIDTH;
    int stride = N*96;
    const gint32* off = I(D_OFF);
    const gfloat* w = F(D_P0+bank);
    const gvec4* packed = desc_ptr<const gvec4*>(desc, D_PACK0+bank);
    gfloat* planes = F(D_FIT)+i*96;
    float z[3], first[3], second[3];
    float head = w[off[HEAD]+col];
    float gh = MIX ? head*F(D_GE)[0] : head;
    if (tid < 70) planes[(MIX ? DX0 : X0)*stride+tid] = s.io[tid];
    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        const auto* m = packed + pack_base(l)/4;
        float bias = MIX ? 0.0f : w[off[BIAS0+2*l]+col];
        float v = l ? gemv<S,24,96>(s.layer[l-1], m, slice, col, bias)
                    : gemv<S,18,96>(s.io, m, slice, col, bias);
        if (slice == 0) {
            float y;
            if constexpr (MIX) {
                z[l] = v;
                first[l] = planes[(Z0+l)*stride+col];
                y = first[l]*v;
            } else {
                silu_d012(v, y, first[l], second[l]);
                planes[(Z0+l)*stride+col] = first[l];
            }
            if (l) y += s.layer[l-1][col];
            s.layer[l][col] = y;
            planes[((MIX ? DH0 : H0)+l)*stride+col] = y;
        }
        if (l != 2) __syncthreads();
    }
    if constexpr (!MIX) {
        double e = slice == 0 ? static_cast<double>(s.layer[2][col])*head : 0.0;
        e = sum_32_f64(e);
        if (!lane) s.head[tid >> 5] = e;
    }
    #pragma unroll
    for (int l = 2; l >= 0; --l) {
        if (slice == 0) {
            float a = gh*first[l];
            if constexpr (MIX)
                a = fmaf(planes[(GH0+l)*stride+col], z[l], a);
            else
                planes[(GH0+l)*stride+col] = gh*second[l];
            s.layer[(l+1)%3][col] = a;
            planes[((MIX ? TGZ0 : GZ0)+l)*stride+col] = a;
        }
        __syncthreads();
        const auto* m = packed + (DPA4C_V6_PACK_STRIDE/2 + pack_base(l))/4;
        if (l) {
            gh = gemv<S,24,96>(s.layer[(l+1)%3], m, slice, col, gh);
        } else {
            float gx = gemv<S,24,72>(s.layer[1], m, slice, col, 0.0f);
            if (slice == 0 && col < 70) {
                s.io[col] = gx;
                if constexpr (!MIX) F(D_G_DESC)[i*70+col] = gx;
            }
        }
    }
    if (!MIX && tid < 32) {
        double e = sum_32_f64(tid < S*3 ? s.head[tid] : 0.0);
        if (!tid) D(D_ATOM_E)[i] = (e + w[off[BIAS3]]) + D(D_BIAS)[ti];
    }
    __syncthreads();
}

template<class R>
DEV void load_alignment(const uint64_t* desc, const gfloat* w, R& rp) {
    const int tid = threadIdx.x;
    if (tid < 16) {
        float eye = (tid%5 == 0) ? 1.0f : 0.0f;
        rp.a1[tid/4][tid%4] = w[I(D_OFF)[WA1]+tid]+eye;
        rp.a2[tid/4][tid%4] = w[I(D_OFF)[WA2]+tid]+eye;
    }
    if (tid < 8) rp.wp[tid/2][tid%2] = w[I(D_OFF)[WP2]+tid];
}

struct alignas(16) Primal {
    alignas(16) float sums[3][40], m[40], gred[48];
};

// The first two tiles are common. Load each jet plane once per tile and
// keep all H*C independent accumulators at constant register indices.
template<int H, int C>
DEV void edge_tile(const uint64_t* desc, int tile, int plane, int l0, int c0,
                   float (&a)[H][C]) {
    const int lane = threadIdx.x & 31;
    int grp = I(D_TILE_GRP)[tile*32+lane];
    const gvec4* jet = reinterpret_cast<const gvec4*>(F(D_JET16));
    fvec4 low = jet[(c0 >> 2)*plane+grp];
    fvec4 high = {};
    if constexpr (C == 8) high = jet[plane+grp];
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        float u = F(D_C_TILE)[(tile*9+l0+h)*32+lane];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            a[h][c] = fmaf(u,low[c],a[h][c]);
            if constexpr (C == 8) a[h][c+4] = fmaf(u,high[c],a[h][c+4]);
        }
    }
}

template<int H, int C>
DEV void warp_moments(const uint64_t* desc, int lo, int count, int plane,
                      int l0, int c0, float* sums) {
    float a[H][C] = {};
    if (count > 0) edge_tile(desc,lo,plane,l0,c0,a);
    if (count > 1) edge_tile(desc,lo+1,plane,l0,c0,a);
    #pragma nounroll
    for (int j = 2; j < count; ++j) edge_tile(desc,lo+j,plane,l0,c0,a);
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        #pragma unroll
        for (int h = 0; h < H; ++h) {
            #pragma unroll
            for (int c = 0; c < C; ++c)
                a[h][c] += __shfl_xor_sync(0xffffffffu, a[h][c], mask);
        }
    }
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        if (static_cast<int>(threadIdx.x & 31) == h) {
            int l = l0+h, k = l ? 4+4*l : c0;
            #pragma unroll
            for (int c = 0; c < C; ++c) sums[k+c] = a[h][c];
        }
    }
}

template<int S>
DEV void b1_moments(const uint64_t* desc, int i, int N, int T, int plane, int fid,
                    int ti, Primal& m) {
    const int tid = threadIdx.x, warp = tid/32, t = warp/S, g = warp%S;
    const int a = fid*N+i;
    if (t < T) {
        const gint32* ptr = I(D_TILE_PTR)+a*(T+1)+t;
        const int lo = ptr[0], count = ptr[1]-lo;
        float* sums = m.sums[t];
        if constexpr (S == 4) {
            if (!g) warp_moments<1,8>(desc,lo,count,plane,0,0,sums);
            else if (g == 1) warp_moments<2,4>(desc,lo,count,plane,1,0,sums);
            else warp_moments<3,4>(desc,lo,count,plane,3*g-3,0,sums);
        } else {
            if (g < 6) warp_moments<1,4>(desc,lo,count,plane,g < 2 ? 0 : g-1,g == 1 ? 4 : 0,sums);
            else warp_moments<2,4>(desc,lo,count,plane,2*g-7,0,sums);
        }
    }
    __syncthreads();
    if (tid < T*40) F(D_Z)[i*T*40+tid] = m.sums[tid/40][tid%40];
    if (tid < 40) {
        const gfloat* div = F(D_DIV)+a*2;
        const gfloat* cs = F(D_CS)+a*T*9;
        const int l = harmonic(tid), c = channel(tid);
        float v = 0;
        #pragma unroll 3
        for (int j = 0; j < T; ++j) {
            const gfloat* pair = F(D_PF)+(ti*T+j)*DPA4C_V6_PF_STRIDE;
            v += pair[c]*m.sums[j][tid] + pair[8+c]*cs[j*9+l];
        }
        m.m[tid] = v/div[tid >= 8];
        F(D_MOM)[i*40+tid] = m.m[tid];
    }
    __syncthreads();
}

DEV float dot3(const gfloat* a, float x, float y, float z) {
    return a[0]*x + a[1]*y + a[2]*z;
}

struct alignas(16) Moments {
    // Stage 128 records at a time, including the final partial tile.
    alignas(16) float edge[128][36];
    alignas(16) float sums[3][52];
    alignas(16) float m[40], dm[40], tg[40], dd[4];
};

template<int S>
DEV void b3_moments(const uint64_t* desc, int i, int N, int T, int plane, int fid,
                    int ti, int base, Moments& m) {
    const int tid = threadIdx.x;
    const int a = fid*N+i;
    const gint32* rows = I(D_ROWS)+a*T+fid;
    const int lo = rows[0], hi = rows[T];
    const gint32* rec = I(D_REC) + base*REC_WORDS;
    const gfloat* div = F(D_DIV)+a*2;
    constexpr int L = S/2;
    const int t = tid/(64*L), k = (tid/L)&63, part = tid&(L-1);
    const int u = t < T ? t : 0;
    float sum = 0;
    // For tangent rows the 36 floats are dC[9], L[9], K^D q[2], R[8], R'[8].
    #pragma nounroll
    for (int start = lo; start < hi; start += 128) {
        int count = (hi-start < 128) ? hi-start : 128;
        #pragma nounroll
        for (int x = tid; x < count*8; x += S*96) {
            int b = x/8, c = x&7, e = start+b;
            const gint32* r = rec + e*REC_WORDS;
            const gfloat* q = F(D_Q)+3*i;
            const gfloat* v = F(D_Q)+3*r[NEIGHBOR];
            float dx = q[0]-v[0], dy = q[1]-v[1], dz = q[2]-v[2];
            int idx = ((c >> 2)*plane+r[REC_GRP])*4+(c&3);
            const gfloat* kp = F(D_KP)+(base+e)*60;
            float* row = m.edge[b];
            row[c] = dot3(kp+3*c, dx, dy, dz);
            row[9+c] = dot3(kp+27+3*c, dx, dy, dz);
            if (!c) {
                row[8] = dot3(kp+24, dx, dy, dz);
                row[17] = dot3(kp+51, dx, dy, dz);
            }
            if (c < 2) row[18+c] = dot3(kp+54+3*c, dx, dy, dz);
            row[20+c] = F(D_JET16)[idx];
            row[28+c] = F(D_JET16)[idx+8*plane];
        }
        __syncthreads();
        if (t < T && k < 51) {
            int l = k < 40 ? harmonic(k) : (k < 49 ? k-40 : k-31);
            int c = channel(k);
            int beg = rows[u] < start ? 0 : rows[u]-start;
            int end = rows[u+1]-start;
            if (end > count) end = count;
            float even = 0, odd = 0;
            #pragma unroll 2
            for (int b = beg+part; b < end; b += L) {
                const float* row = m.edge[b];
                if (k < 40) {
                    even = fmaf(row[l], row[20+c], even);
                    odd = fmaf(row[9+l], row[28+c], odd);
                } else even += row[l];
            }
            sum += even+odd;
        }
        if (start+128 < hi) __syncthreads();
    }
    if constexpr (L > 1) sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if constexpr (L == 4) sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    if (t < T && k < 51 && part == 0) m.sums[t][k] = sum;
    __syncthreads();
    if (tid < 40) {
        int l = harmonic(tid), c = channel(tid), h = tid >= 8;
        float v = 0, d = 0;
        #pragma unroll 3
        for (int j = 0; j < T; ++j) {
            const gfloat* pair = F(D_PF)+(ti*T+j)*DPA4C_V6_PF_STRIDE;
            v += pair[c]*m.sums[j][tid] + pair[8+c]*m.sums[j][40+l];
            d += m.sums[j][49+h];
        }
        d *= 0.5f/div[h];
        if (tid == 0 || tid == 8) m.dd[h] = d;
        m.m[tid] = F(D_MOM)[i*40+tid];
        m.dm[tid] = (v - m.m[tid]*d)/div[h];
    }
    __syncthreads();
}

// Lane = 4*(l-1)+c. The eight angular harmonics share four channels.
DEV float sum_angular(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 16);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    return x;
}

DEV void emit_slots(const uint64_t* desc, int i, int N, int T, int fid, const Moments& m) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 40) F(D_TG)[i*40+tid] = m.tg[tid];
    if (warp < T) {
        const int l = 1+(lane >> 2), k = 8+lane, atom = fid*N+i;
        const gfloat* gr = F(D_G_RED)+i*48;
        const float g = gr[lane], tg = m.tg[k];
        const int t = bounded(warp,T);
        const gfloat* saved = F(D_Z)+(i*T+t)*40;
        const gfloat* cs = F(D_CS)+(atom*T+t)*9;
        float dg = sum_angular(fmaf(tg, saved[k], g*m.sums[t][k]));
        float db = sum_angular(fmaf(tg, cs[l], g*m.sums[t][40+l]));
        if (lane < 8) {
            float tg0 = m.tg[lane], g0 = gr[32+lane];
            float dg0 = fmaf(tg0, saved[lane], g0*m.sums[t][lane]);
            float db0 = fmaf(tg0, cs[0], g0*m.sums[t][40]);
            gfloat* out = F(D_PPF)+(i*T+t)*16;
            out[lane] = lane < 4 ? dg+dg0 : dg0;
            out[lane+8] = lane < 4 ? db+db0 : db0;
        }
    }
}

// Lanes 3*l+axis stream K and P. The last triplet owns the two divisor terms.
DEV float directed_force(const uint64_t* desc, const float* gr, int pair_id,
                         int record, int group, int plane) {
    const int lane = threadIdx.x & 31, c = lane & 3;
    float u = 0, v = 0, g0 = 0;
    if (lane < 8) {
        const gfloat* pair = F(D_PF)+pair_id*DPA4C_V6_PF_STRIDE;
        int idx = ((lane >> 2)*plane+group)*4+c;
        u = fmaf(pair[lane], F(D_JET16)[idx], pair[8+lane]);
        v = pair[lane]*F(D_JET16)[idx+8*plane];
        g0 = gr[32+lane];
    }
    const float g = gr[lane];
    float p = g*__shfl_sync(0xffffffffu, u, c);
    float q = g*__shfl_sync(0xffffffffu, v, c);
    p += __shfl_xor_sync(0xffffffffu, p, 2);
    q += __shfl_xor_sync(0xffffffffu, q, 2);
    p += __shfl_xor_sync(0xffffffffu, p, 1);
    q += __shfl_xor_sync(0xffffffffu, q, 1);
    float p0 = sum_8(g0*u), q0 = sum_8(g0*v);
    const gfloat* kp = F(D_KP)+record*60;
    const int src = lane >= 3 && lane < 27 ? 4*(lane/3-1) : 0;
    p = __shfl_sync(0xffffffffu, p, src);
    q = __shfl_sync(0xffffffffu, q, src);
    float force = 0;
    if (lane < 27) {
        force = fmaf(kp[lane], lane < 3 ? p0 : p, kp[27+lane]*(lane < 3 ? q0 : q));
    } else if (lane < 30) {
        const int axis = bounded(lane-27,3);
        force = fmaf(kp[54+axis], gr[40], kp[57+axis]*gr[41]);
    }
    // Fold ten triplets into five, then three, two and one.
    force += __shfl_sync(0xffffffffu, force, (lane+15)&31);
    float tail = __shfl_sync(0xffffffffu, force, (lane+9)&31);
    if (lane < 6) force += tail;
    tail = __shfl_sync(0xffffffffu, force, (lane+6)&31);
    if (lane < 3) force += tail;
    force += __shfl_sync(0xffffffffu, force, (lane+3)&31);
    return force;
}

template<int S>
DEV void first(const uint64_t* desc, int N, int T, int plane, int stop) {
    alignas(16) __shared__ Fit fit;
    alignas(16) __shared__ Primal m;
    alignas(16) __shared__ RoF1Persist rp;
    const int i = blockIdx.x, fid = I(D_SNAP)[FID];
    const gint32* meta = I(D_META)+fid*META_WORDS;
    if (i >= meta[N_REAL]) return;
    const gint32* types = I(D_TYPE)+fid*N;
    const int ti = types[i];
    int tid = threadIdx.x, bank = I(D_SNAP)[SRC_BANK];
    const gfloat* w = F(D_P0+bank);
    const gfloat* div = F(D_DIV)+(fid*N+i)*2;
    load_alignment(desc, w, rp);
    b1_moments<S>(desc, i, N, T, plane, fid, ti, m);
    if (stop == STOP_MOM) return;
    readout_fwd(m.m, F(D_MEAN), F(D_INVS), w+I(D_OFF)[TE],
                div[0], div[1], I(D_TYPE_IDS)[ti], rp, fit.io, tid);
    __syncthreads();
    if (stop == STOP_RO) return;
    fitting<false,S>(desc, N, i, ti, bank, fit);
    if (stop == STOP_FIT) return;
    if (tid < 32) {
        readout_bwd1_w32(m.m, fit.io, F(D_INVS), 1.0f/div[0], 1.0f/div[1],
                         rp, fit.work, F(D_G_RED)+48*i, m.gred, tid);
    }
    if (stop == STOP_REV) return;
    __syncthreads();

    // Every outgoing record uses this center's gradient. B2 gathers twins.
    const gint32* rows = I(D_ROWS)+(fid*N+i)*T+fid;
    const int lo = rows[0], hi = rows[T], base = meta[REC_BASE];
    const int warp = tid >> 5, lane = tid & 31;
    #pragma nounroll
    for (int e = lo+warp; e < hi; e += 3*S) {
        const gint32* r = I(D_REC)+(base+e)*REC_WORDS;
        const int j = r[NEIGHBOR];
        if (i == j) continue;
        float cval = directed_force(desc, m.gred, ti*T+types[j], base+e, r[REC_GRP], plane);
        if (lane < 3) F(D_REC_F)[3*e + lane] = cval;
    }
}

template<int S>
DEV void mixed(const uint64_t* desc, int N, int T, int plane, int stop) {
    alignas(16) __shared__ Fit fit;
    alignas(16) __shared__ Moments m;
    alignas(16) __shared__ RoF3Persist rp;
    const int i = blockIdx.x, fid = I(D_SNAP)[FID];
    const gint32* meta = I(D_META)+fid*META_WORDS;
    if (i >= meta[N_REAL]) return;
    const int ti = I(D_TYPE)[fid*N+i];
    int tid = threadIdx.x, bank = I(D_SNAP)[SRC_BANK];
    const gfloat* div = F(D_DIV)+(fid*N+i)*2;
    load_alignment(desc, F(D_P0+bank), rp);
    const int base = meta[REC_BASE];
    b3_moments<S>(desc, i, N, T, plane, fid, ti, base, m);
    if (stop == STOP_MOM) return;
    readout_jvp(m.m, m.dm, m.dd, F(D_INVS), rp, fit.io, tid);
    __syncthreads();
    if (stop == STOP_RO) return;
    fitting<true,S>(desc, N, i, ti, bank, fit);
    if (stop == STOP_FIT) return;
    if (tid < 32) {
        readout_bwd2_w32(m.m, m.dm, F(D_G_DESC)+i*70, fit.io, F(D_G_RED)+i*48,
                         m.dd, F(D_INVS), 1.0f/div[0], 1.0f/div[1], rp, fit.work,
                         m.tg, F(D_PRO)+48*i, tid);
    }
    __syncthreads();
    if (stop == STOP_REV) return;
    emit_slots(desc, i, N, T, fid, m);
}

DEV void gather(const uint64_t* desc, int N, int T, double (&red)[3][4]) {
    const int i = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const gint32* snap = I(D_SNAP);
    const int fid = snap[FID];
    const gint32* meta = I(D_META)+fid*META_WORDS;
    const int n = meta[N_REAL];
    const gfloat* sched = F(D_SCHED)+snap[SCHED_IDX]*SCHED_WORDS;
    if (i == N) {
        double e = 0;
        for (int k = tid; k < n; k += 128) e += D(D_ATOM_E)[k];
        e = sum_32_f64(e);
        if (!lane) red[0][warp] = e;
        __syncthreads();
        if (!warp) {
            e = lane < 4 ? red[0][lane&3] : 0.0;
            e += shfl_xor_f64(e, 1);
            e += shfl_xor_f64(e, 2);
            if (!lane) {
                D(D_ENERGY)[0] = e;
                F(D_GE)[0] = static_cast<float>((2.0*sched[PREF_E]/n)*(e-D(D_LABEL_E)[fid]));
            }
        }
        return;
    }
    if (i >= n) return;
    const gint32* rows = I(D_ROWS)+(fid*N+i)*T+fid;
    const int base = meta[REC_BASE], lo = rows[0], degree = rows[T]-lo;
    double fx = 0, fy = 0, fz = 0;
    const gfloat* f = F(D_REC_F);
    for (int idx = tid; idx < degree; idx += 128) {
        int e = lo+idx;
        const gint32* r = I(D_REC)+(base+e)*REC_WORDS;
        if (i == r[NEIGHBOR]) continue;
        int rev = r[TWIN];
        fx += double(f[3*e])-double(f[3*rev]);
        fy += double(f[3*e+1])-double(f[3*rev+1]);
        fz += double(f[3*e+2])-double(f[3*rev+2]);
    }
    fx = sum_32_f64(fx); fy = sum_32_f64(fy); fz = sum_32_f64(fz);
    // One scalar store per lane, then three independent four-lane sums.
    if (lane < 3) red[lane][warp] = lane == 0 ? fx : (lane == 1 ? fy : fz);
    __syncthreads();
    if (!warp) {
        const int axis = lane >> 2;
        double val = lane < 12 ? red[bounded(axis,3)][lane&3] : 0.0;
        val += shfl_xor_f64(val, 1);
        val += shfl_xor_f64(val, 2);
        if (lane < 12 && !(lane&3)) {
            D(D_FORCE)[i*3+axis] = val;
            double label = D(D_LABEL_F)[(fid*N+i)*3+axis];
            F(D_Q)[i*3+axis] = static_cast<float>((2.0*sched[PREF_F]/(3*n))*(val-label));
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(384)
void dpa4c_v6_b1_s4(ARGS) {
    (void)p3; (void)p5;
    first<4>(desc, p0, p1, p2*DPA4C_V6_R_TILE, p4);
}

extern "C" __global__ __launch_bounds__(768)
void dpa4c_v6_b1_s8(ARGS) {
    (void)p3; (void)p5;
    first<8>(desc, p0, p1, p2*DPA4C_V6_R_TILE, p4);
}

extern "C" __global__ __launch_bounds__(128)
void dpa4c_v6_b2(ARGS) {
    (void)p2; (void)p3; (void)p4; (void)p5;
    alignas(16) __shared__ double red[3][4];
    gather(desc, p0, p1, red);
}

extern "C" __global__ __launch_bounds__(384)
void dpa4c_v6_b3_s4(ARGS) {
    (void)p3; (void)p5;
    mixed<4>(desc, p0, p1, p2*DPA4C_V6_R_TILE, p4);
}

extern "C" __global__ __launch_bounds__(768)
void dpa4c_v6_b3_s8(ARGS) {
    (void)p3; (void)p5;
    mixed<8>(desc, p0, p1, p2*DPA4C_V6_R_TILE, p4);
}

namespace {

// A whole warp walks a stable radius segment. Slot indices are local to
// this frame, the edge's z component is already a global C/KP row.
DEV float radius_adjoint(const uint64_t* desc, const gint32* meta, int fid, int g, int lane) {
    const gint32* ptr = I(D_GRP_PTR)+meta[GRP_BASE]+fid;
    const gint4* edges = desc_ptr<const gint4*>(desc, D_GRP_EDGE)+meta[REC_BASE];
    const int beg = ptr[g], end = ptr[g+1];
    const int l = 1+(lane >> 2), c = lane&3, k = 8+lane;
    float ab_a = 0.0f, ab_b = 0.0f;
    #pragma nounroll
    for (int s = beg; s < end; ++s) {
        const ivec4 edge = edges[s];
        const int i = edge.x, j = edge.y, global_e = edge.z, pair_id = edge.w;
        const gfloat* gr = F(D_G_RED)+i*48;
        const gfloat* ce = F(D_C)+global_e*9;
        const float tg = F(D_TG)[i*40+k], gr_v = gr[lane];
        float dc = 0, L = 0, dc0 = 0, L0 = 0, ce0 = 0;
        if (c == 0) {
            const gfloat* qi = F(D_Q)+3*i;
            const gfloat* qj = F(D_Q)+3*j;
            const gfloat* kp = F(D_KP)+global_e*60;
            float dx = qi[0]-qj[0], dy = qi[1]-qj[1], dz = qi[2]-qj[2];
            dc = dot3(kp+3*l, dx, dy, dz);
            L = dot3(kp+27+3*l, dx, dy, dz);
            if (!lane) {
                dc0 = dot3(kp, dx, dy, dz);
                L0 = dot3(kp+27, dx, dy, dz);
                ce0 = ce[0];
            }
        }
        dc = __shfl_sync(0xffffffffu, dc, lane & ~3);
        L = __shfl_sync(0xffffffffu, L, lane & ~3);
        float a = sum_angular(fmaf(ce[l], tg, dc*gr_v));
        float b = sum_angular(L*gr_v);
        dc0 = __shfl_sync(0xffffffffu, dc0, 0);
        L0 = __shfl_sync(0xffffffffu, L0, 0);
        ce0 = __shfl_sync(0xffffffffu, ce0, 0);
        if (lane < 8) {
            float g0 = gr[32+lane];
            float a0 = fmaf(ce0, F(D_TG)[i*40+lane], dc0*g0), b0 = L0*g0;
            a = lane < 4 ? a+a0 : a0;
            b = lane < 4 ? b+b0 : b0;
            float gamma = F(D_PF)[pair_id*DPA4C_V6_PF_STRIDE+lane];
            ab_a += gamma*a;
            ab_b += gamma*b;
        }
    }
    // Execute the full-mask shuffle before selecting the two sets of lanes.
    float b = __shfl_sync(0xffffffffu, ab_b, lane & 7);
    return lane < 8 ? ab_a : b;
}

struct alignas(16) Reverse {
    alignas(16) float b[8][20], db[8][20], df[8][20];
    alignas(16) float h[8][28], dh[8][28], rw1[8][20];
    alignas(16) float lz[8][52], mz[8][52];
};

DEV void radial_reverse(const uint64_t* desc, const gfloat* w, const gint32* meta,
                        int fid, int tile, Reverse& s) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = tile*8 + warp, k = lane&15;
    const bool valid = g < meta[GROUPS];
    const float ab_reg = valid ? radius_adjoint(desc, meta, fid, g, lane) : 0.0f;
    const gint32* off = I(D_OFF);
    const gfloat* tape = F(D_RAD_TAPE)+(valid ? g : 0)*DPA4C_V6_TAPE_STRIDE;
    float sn = 0, cs = 0, freq = 0;
    if (lane < 16) {
        sn = valid ? tape[SC+2*k] : 0;
        cs = valid ? tape[SC+2*k+1] : 0;
        freq = w[off[FREQ]+k];
        float radius = F(D_GRP_R)[meta[GRP_BASE]+(valid ? g : 0)];
        float b, db;
        bessel_from_sc(radius, freq, sn, cs, valid, b, db);
        s.b[warp][k] = b;
        s.db[warp][k] = db;
    }

    // A single pass over 24 hidden units. Keep all lanes in the broadcasts.
    const int h = lane < 24 ? lane : 0;
    const gvec4* weights = reinterpret_cast<const gvec4*>(w+off[RW1]+8*h);
    float l = 0, m = 0;
    #pragma nounroll
    for (int half_id = 0; half_id < 2; ++half_id) {
        const fvec4 v = weights[half_id];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4*half_id+j;
            l = fmaf(v[j], __shfl_sync(0xffffffffu, ab_reg, c), l);
            m = fmaf(v[j], __shfl_sync(0xffffffffu, ab_reg, 8+c), m);
        }
    }
    if (lane < 24) {
        float a = valid ? tape[PRE+h] : 0, v = valid ? tape[PRE+24+h] : 0;
        float da = valid ? tape[DPRE+h] : 0, dv = valid ? tape[DPRE+24+h] : 0;
        float f, d1, d2;
        silu_d012(a, f, d1, d2);
        s.h[warp][h] = f*v;
        s.dh[warp][h] = fmaf(d1*da, v, f*dv);
        s.lz[warp][h] = l*(d1*v) + m*(d2*da*v+d1*dv);
        s.lz[warp][24+h] = l*f + m*d1*da;
        s.mz[warp][h] = m*(d1*v);
        s.mz[warp][24+h] = m*f;
    }
    __syncwarp(0xffffffffu);

    // The two half-warps contract the gate and value halves of RW0.
    const int col = 24*(lane >> 4);
    const gfloat* row = w+off[RW0]+k*48+col;
    float x = 0, dx = 0;
    #pragma unroll 4
    for (int j = 0; j < 24; ++j) {
        x = fmaf(row[j], s.lz[warp][col+j], x);
        dx = fmaf(row[j], s.mz[warp][col+j], dx);
    }
    x += __shfl_xor_sync(0xffffffffu, x, 16);
    dx += __shfl_xor_sync(0xffffffffu, dx, 16);
    if (lane < 16) {
        s.df[warp][k] = fmaf(x, cs, -dx*freq*sn);
        // Only the final RW1 outer product needs the other seven warps' results.
        s.rw1[warp][k] = ab_reg;
    }
    __syncthreads();
    gfloat* partial = F(D_PRAD)+tile*DPA4C_V6_PRAD_STRIDE;
    if (tid < 16) {
        float df = 0;
        #pragma unroll 2
        for (int t = 0; t < 8; ++t) df += s.df[t][tid];
        partial[tid] = df;
    }
    // Each half-warp writes 16 consecutive columns of one RW0 row.
    const int a = tid >> 4;
    #pragma nounroll
    for (int j = k; j < 48; j += 16) {
        float val = 0, der = 0;
        #pragma unroll 4
        for (int t = 0; t < 8; ++t) {
            val = fmaf(s.b[t][a], s.lz[t][j], val);
            der = fmaf(s.db[t][a], s.mz[t][j], der);
        }
        partial[16+a*48+j] = val+der;
    }
    if (tid < 192) {
        const int j = tid >> 3, c = tid&7;
        float val = 0, der = 0;
        #pragma unroll 4
        for (int t = 0; t < 8; ++t) {
            val = fmaf(s.h[t][j], s.rw1[t][c], val);
            der = fmaf(s.dh[t][j], s.rw1[t][8+c], der);
        }
        partial[784+tid] = val+der;
    }
}

struct alignas(16) Adam {
    const gfloat *p, *m, *v;
    gfloat *dp, *dm, *dv, *grad;
    float step_size, inv_bc2;
    int flags;
};

DEV Adam optimizer(const uint64_t* desc, int bank, int flags) {
    const gfloat* sch = F(D_SCHED)+I(D_SNAP)[SCHED_IDX]*SCHED_WORDS;
    return {F(D_P0+bank), F(D_M0+bank), F(D_V0+bank),
            F(D_P0+(bank^1)), F(D_M0+(bank^1)), F(D_V0+(bank^1)), F(D_GRAD),
            sch[STEP_SIZE], sch[INV_BC2], flags};
}

DEV float update(const Adam& a, int x, float g, int& bad) {
    if (a.flags & (SAVE_GRAD | GRAD_ONLY)) a.grad[x] = g;
    bad |= !(fabsf(g) < 1.0e18f);
    if (a.flags & GRAD_ONLY) return a.p[x];
    float m = fmaf(0.9f, a.m[x], 0.1f*g);
    float v = fmaf(0.999f, a.v[x], 0.001f * (g * g));
    float p = a.p[x] - a.step_size*(m/(sqrtf(v)*a.inv_bc2+1.0e-8f));
    bad |= !__builtin_isfinite(p) || !__builtin_isfinite(m) || !__builtin_isfinite(v);
    a.dp[x] = p; a.dm[x] = m; a.dv[x] = v;
    return p;
}

DEV void publish(const uint64_t* desc, int slot, int bad, int* work) {
    int tid = threadIdx.x;
    bad = warp_or(bad);
    if (!(tid&31)) work[tid/32] = bad;
    __syncthreads();
    if (!tid) {
        int any = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) any |= work[j];
        I(D_STATUS)[slot] = any;
    }
}

// Each 16x16 matrix tile is split along atoms across four 64-lane groups.
// A group streams four adjacent output columns with independent primal
// and tangent accumulators. The final 256 owners also refresh both packs.
struct alignas(16) FitAdj {
    alignas(16) float part[4][4][64];
    alignas(16) double dpart[2][4][32];
};

DEV int fit_owner(const uint64_t* desc, const Adam& a, int bid, int N, int n, int dst, FitAdj& s) {
    int tid = threadIdx.x, bad = 0;
    const int stride = N * 96;
    const gint32* off = I(D_OFF);
    const gfloat* fit = F(D_FIT);
    if (bid < DPA4C_V6_FIT_TILES) {
        int l = bid < 30 ? 0 : (bid < 66 ? 1 : 2);
        int r0 = (bid/6-(l == 0 ? 0 : (l == 1 ? 5 : 11)))*16;
        int c0 = (bid%6)*16, rows = l ? 96 : 70;
        int lane = tid&63, slice = tid/64, r = r0+lane/4;
        float g[4] = {}, dg[4] = {};
        if (r < rows) {
            const gfloat* x = fit+(X0+l)*stride+bounded(r,rows);
            const gfloat* dz = fit+(GZ0+l)*stride+c0+(lane&3)*4;
            #pragma unroll 2
            for (int i = slice; i < n; i += 4) {
                const fvec4 z = *reinterpret_cast<const gvec4*>(dz+96*i);
                const fvec4 t = *reinterpret_cast<const gvec4*>(dz+(TGZ0-GZ0)*stride+96*i);
                float y = x[96*i], dy = x[(DX0-X0)*stride+96*i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    g[j] = fmaf(y, t[j], g[j]);
                    dg[j] = fmaf(dy, z[j], dg[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) s.part[slice][j][lane] = g[j]+dg[j];
        __syncthreads();
        int dest = r0+tid/16, col = c0+(tid&15);
        if (dest < rows) {
            int row = bounded(dest,rows);
            int j = tid&3, k = tid/4;
            float v = (s.part[0][j][k]+s.part[1][j][k])+(s.part[2][j][k]+s.part[3][j][k]);
            float val = update(a,off[W0+l*2]+row*96+col,v,bad);
            if (!(a.flags & GRAD_ONLY)) {
                const int k = pack_base(l)+((row/4)*96+col)*4+(row&3);
                const int kt = pack_base(l)+DPA4C_V6_PACK_STRIDE/2+((col/4)*(l ? 96 : 72)+row)*4+(col&3);
                gfloat* pack = F(D_PACK0+dst);
                pack[k] = pack[kt] = val;
            }
        }
    } else {
        int lane = tid&31, warp = tid/32;
        int k = (bid-DPA4C_V6_FIT_TILES)*32+lane, out = 0;
        double v = 0;
        if (k < 288) {
            int l = bounded(k/96,3), c = k%96;
            out = off[BIAS0+2*l]+c;
            for (int i = warp; i < n; i += 8) v += fit[(TGZ0+l)*stride+i*96+c];
        } else if (k < 384) {
            int c = k%96;
            out = off[HEAD]+c;
            double ge = F(D_GE)[0];
            for (int i = warp; i < n; i += 8)
                v += ge*fit[H2*stride+96*i+c]+fit[DH2*stride+96*i+c];
        } else if (k == 384) {
            out = off[BIAS3];
            if (!warp) v = static_cast<double>(F(D_GE)[0])*n;
        } else if (k < 425) {
            int r = bounded(k-385,40);
            out = off[WA1]+r;
            for (int i = warp; i < n; i += 8) v += F(D_PRO)[i*48+r];
        }
        s.dpart[warp/4][warp&3][lane] = v;
        __syncthreads();
        if (!warp && k < 425) {
            double x = 0, y = 0;
            #pragma nounroll
            for (int j = 0; j < 4; ++j) {
                x += s.dpart[0][j][lane];
                y += s.dpart[1][j][lane];
            }
            update(a,out,static_cast<float>(x+y),bad);
        }
    }
    return bad;
}

struct alignas(16) PairFactor {
    alignas(16) double partial[8][16], center[3][8][8];
    alignas(16) float delta[16];
};

union alignas(16) B4Work {
    alignas(16) Reverse rad;
    alignas(16) PairFactor factor;
    alignas(16) FitAdj fit;
};

static_assert(sizeof(PairForward) <= 49152, "B0 LDS");
static_assert(sizeof(Fit)+sizeof(Primal)+sizeof(RoF1Persist) <= 8192, "B1 LDS");
static_assert(sizeof(Fit)+sizeof(Moments)+sizeof(RoF3Persist) <= 23648, "B3 LDS");
static_assert(sizeof(Reverse) <= 8192 && sizeof(PairFactor) == 2624, "radial and pair LDS");
static_assert(sizeof(B4Work)+32 <= 8192 && sizeof(FitAdj) == 6144, "B4 LDS");
static_assert(DPA4C_V6_PF_FIRST == DPA4C_V6_FIT_TILES+14, "B4 owners");
static_assert(DPA4C_V6_STAGE_STRIDE == 16+96 && DPA4C_V6_RAD_CTAS == (DPA4C_V6_NRAD+31)/32, "B5 coverage");

DEV void center_partials(const uint64_t* desc, int n, const gint32* types,
                         double (&center)[3][8][8]) {
    const int tid = threadIdx.x, lane = tid&31, warp = tid >> 5;
    double u = 0, v = 0, z = 0;
    for (int i = tid/8; i < n; i += 32) {
        int t = types[i];
        const double g = F(D_PRO)[48*i+40+(tid&7)];
        u += t == 0 ? g : 0.0;
        v += t == 1 ? g : 0.0;
        z += t == 2 ? g : 0.0;
    }
    #pragma unroll
    for (int j = 8; j <= 16; j *= 2) {
        u += shfl_xor_f64(u, j);
        v += shfl_xor_f64(v, j);
        z += shfl_xor_f64(z, j);
    }
    if (lane < 8) {
        // Keep the three strided double stores separate on mp_31.
        #pragma nounroll
        for (int j = 0; j < 3; ++j)
            center[j][warp][lane] = j == 0 ? u : (j == 1 ? v : z);
    }
}

DEV float pair_hidden_adjoint(const gvec4* row, const float* delta) {
    float lo = 0, hi = 0;
    #pragma nounroll
    for (int j = 0; j < 4; ++j) {
        const fvec4 v = row[j];
        lo = fmaf(delta[4*j], v.x, lo);
        hi = fmaf(delta[4*j+1], v.y, hi);
        lo = fmaf(delta[4*j+2], v.z, lo);
        hi = fmaf(delta[4*j+3], v.w, hi);
    }
    return lo+hi;
}

template<int W>
DEV float sum_stripes(const float (&part)[8][W], int c) {
    float lo = (part[0][c]+part[1][c])+(part[2][c]+part[3][c]);
    float hi = (part[4][c]+part[5][c])+(part[6][c]+part[7][c]);
    return lo+hi;
}

template<int W>
DEV double sum_stripes(const double (&part)[8][W], int c) {
    double lo = 0, hi = 0;
    #pragma nounroll
    for (int j = 0; j < 4; ++j) {
        lo += part[j][c];
        hi += part[j+4][c];
    }
    return lo+hi;
}

// One pair per CTA. Only matching centers consume an atom's PPF row.
// Pair zero also reduces the direct embedding contribution from readout.
DEV void pair_factor(const uint64_t* desc, const gfloat* w, int pair, int n, int T,
                     const gint32* types, PairFactor& s) {
    const int tid = threadIdx.x, lane = tid&31, warp = tid >> 5, c = tid&15;
    const int a = pair/T, b = pair-a*T;
    const gfloat* pf = F(D_PF)+pair*DPA4C_V6_PF_STRIDE;
    gfloat* stage = F(D_PF_STAGE)+pair*DPA4C_V6_STAGE_STRIDE;
    double sum = 0;
    #pragma unroll 2
    for (int i = tid/16; i < n; i += 16) {
        if (types[i] == a) sum += F(D_PPF)[(i*T+b)*16+c];
    }
    sum += shfl_xor_f64(sum, 16);
    if (lane < 16) s.partial[warp][c] = sum;
    if (!pair) center_partials(desc,n,types,s.center);
    __syncthreads();
    if (!pair && tid < 24)
        D(D_TE_CENTER)[tid] = sum_stripes(s.center[bounded(tid/8,3)], tid&7);
    if (tid < 16) {
        const double g = sum_stripes(s.partial, c);
        const float d = static_cast<float>(g*pf[DERIV+c]);
        s.delta[c] = d;
        stage[c] = d;
        // The residual embedding path needs d(beta) before the tanh derivative.
        if (c >= 8) D(D_PF_BETA)[pair*8+(c&7)] = g;
    }
    __syncthreads();
    if (tid < 48) {
        int h = bounded(tid,48);
        const gvec4* row = reinterpret_cast<const gvec4*>(w+I(D_OFF)[PW1]+h*16);
        float grad = pair_hidden_adjoint(row,s.delta);
        stage[16+h] = grad*pf[JG+h];
        stage[16+48+h] = grad*pf[JV+h];
    }
}

// B4 has completed at the B5 boundary. Only fitting owners publish flags.
DEV int owner_status(const uint64_t* desc) {
    int flag = I(D_SNAP)[STICKY];
    for (int slot = threadIdx.x&31; slot < DPA4C_V6_PF_FIRST; slot += 32)
        flag |= I(D_STATUS)[slot];
    return warp_or(flag);
}

DEV void advance(const uint64_t* desc, int bank) {
    // NF is set only by atomicOr. A store here could lose another CTA's failure.
    I(D_BANK)[0] = bank;
    I(D_BANK)[1] = 1;
    I(D_STEP)[0] = I(D_SNAP)[RAW_STEP]+1;
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void dpa4c_v6_b4(ARGS) {
    (void)p2; (void)p3; (void)p5;
    alignas(16) __shared__ B4Work s;
    alignas(16) __shared__ int flags[8];
    const int radial = DPA4C_V6_PF_FIRST+p1*p1;
    const int bid = static_cast<int>(blockIdx.x) + ((p4 & RAD_ONLY) ? radial :
                    ((p4 & PAIR_ONLY) ? DPA4C_V6_PF_FIRST : 0));
    const gint32* snap = I(D_SNAP);
    int fid = snap[FID], bank = snap[SRC_BANK];
    const gint32* meta = I(D_META)+fid*META_WORDS;
    int n = meta[N_REAL];
    if (bid < DPA4C_V6_PF_FIRST) {
        Adam a = optimizer(desc,bank,p4);
        int bad = fit_owner(desc,a,bid,p0,n,bank^1,s.fit);
        if (!(p4 & GRAD_ONLY)) publish(desc,bid,bad,flags);
    } else if (bid < radial) {
        pair_factor(desc,F(D_P0+bank),bid-DPA4C_V6_PF_FIRST,n,p1,I(D_TYPE)+fid*p0,s.factor);
    } else {
        int tile = bid-radial;
        if (tile*8 < meta[GROUPS])
            radial_reverse(desc,F(D_P0+bank),meta,fid,tile,s.rad);
    }
}

namespace {

// One CTA per active type, one warp per channel. The four inactive CTAs
// skip those rows while decaying the moments of all other embeddings.
DEV float embedding_grad(const uint64_t* desc, const gfloat* p0, int t, int T) {
    const int lane = threadIdx.x&31, c = threadIdx.x >> 5;
    const gint32* off = I(D_OFF);
    const gfloat* stage = F(D_PF_STAGE);
    const gdouble* beta = D(D_PF_BETA);
    const gfloat* w = p0+off[PW0]+c*96;
    double part = !lane ? D(D_TE_CENTER)[t*8+c] : 0.0;
    for (int other = 0; other < T; ++other) {
        int p = t*T+other, q = other*T+t;
        if (!lane) part += beta[p*8+c]+beta[q*8+c];
        #pragma nounroll
        for (int h = lane; h < 96; h += 32) {
            part += double(stage[p*DPA4C_V6_STAGE_STRIDE+16+h])*w[h];
            part += double(stage[q*DPA4C_V6_STAGE_STRIDE+16+h])*w[8*96+h];
        }
    }
    return static_cast<float>(sum_32_f64(part));
}
} // namespace

extern "C" __global__ __launch_bounds__(256)
void dpa4c_v6_b5(ARGS) {
    (void)p0; (void)p2; (void)p3;
    alignas(16) __shared__ float sums[8][36];
    alignas(16) __shared__ float emb[3][8];
    constexpr int pw0 = DPA4C_V6_RAD_CTAS, pw1 = pw0+6, te = pw1+3;
    const int tid = threadIdx.x, bid = blockIdx.x, lane = tid&31, warp = tid >> 5;
    const gint32* snap = I(D_SNAP);
    const gint32* off = I(D_OFF);
    const int bank = snap[SRC_BANK], T = p1;
    int bad = 0, out = 0;
    float grad = 0;
    bool active = true;
    if (bid < pw0) {
        const int tiles = (I(D_META)[snap[FID]*META_WORDS+GROUPS]+7)/8;
        int x = bid*32+lane;
        float v0 = 0, v1 = 0;
        if (x < DPA4C_V6_NRAD) {
            const gfloat* rows = F(D_PRAD)+x;
            int r = warp;
            #pragma unroll 4
            for (; r+8 < tiles; r += 16) {
                v0 += rows[r*DPA4C_V6_PRAD_STRIDE];
                v1 += rows[(r+8)*DPA4C_V6_PRAD_STRIDE];
            }
            if (r < tiles) v0 += rows[r*DPA4C_V6_PRAD_STRIDE];
        }
        sums[warp][lane] = v0 + v1;
        __syncthreads();
        active = !warp && x < DPA4C_V6_NRAD;
        if (active) grad = sum_stripes(sums,lane);
        out = off[FREQ]+x;
    } else if (bid < pw1) {
        if (tid < T*8) {
            int t = bounded(tid/8,T);
            emb[t][tid&7] = F(D_P0+bank)[off[TE]+8*I(D_TYPE_IDS)[t]+(tid&7)];
        }
        __syncthreads();
        const int x = (bid-pw0)*256+tid;
        const int k = (x * 683) >> 16, h = x - k * 96;
        for (int p = 0; p < T*T; ++p) {
            int t = k < 8 ? p/T : p%T;
            grad = fmaf(emb[t][k&7],F(D_PF_STAGE)[p*DPA4C_V6_STAGE_STRIDE+16+h],grad);
        }
        out = off[PW0]+x;
    } else if (bid < te) {
        int x = (bid-pw1)*256+tid;
        for (int p = 0; p < T*T; ++p)
            grad = fmaf(F(D_PF)[p*DPA4C_V6_PF_STRIDE+HIDDEN+(x>>4)],
                        F(D_PF_STAGE)[p*DPA4C_V6_STAGE_STRIDE+(x&15)],grad);
        out = off[PW1]+x;
    } else if (bid < te+T) {
        int t = bounded(bid-te,T);
        grad = embedding_grad(desc,F(D_P0+bank),t,T);
        out = off[TE]+8*I(D_TYPE_IDS)[t]+warp;
        active = !lane;
    } else {
        const int row = (bid-te-T)*32+tid/8;
        active = row < p5;
        #pragma nounroll
        for (int t = 0; t < T; ++t) active &= row != I(D_TYPE_IDS)[t];
        out = off[TE]+8*bounded(row,p5)+(tid&7);
    }
    Adam a = optimizer(desc,bank,p4);
    if (active) update(a,out,grad,bad);
    if (p4 & GRAD_ONLY) return;

    // B4 flags are visible here. B5 failures only set sticky bits, so the
    // common finite path needs no inter-CTA synchronization or counter.
    if (!bid && !warp) bad |= owner_status(desc);
    const int any = warp_or(bad);
    if (!lane && any != 0) {
        atomicOr(desc_ptr<unsigned int*>(desc, D_STATUS) + DPA4C_V6_FINAL_STATUS, 1u);
        atomicOr(desc_ptr<unsigned int*>(desc, D_NF), 1u);
    }
    if (!bid && !tid) advance(desc,bank);
}
