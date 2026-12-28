#define V7_TU 10
// Six stream-ordered stages. B0 resolves one cache line for B1..B5.
#include <musa_runtime.h>
#include <math.h>
#include "dpa4c_train_v7_abi.h"

#if !defined(V7_TU) || (V7_TU < 0 || V7_TU > 10)
#error Select V7_TU=0..10
#endif
#define DEV __device__ __forceinline__ __attribute__((unused))

namespace {
static_assert(DPA4C_V7_ABI_VERSION == 2897 && sizeof(StepRecord) == 128 &&
              alignof(StepRecord) == 128 && sizeof(uintptr_t) == 8, "kernel ABI");
typedef StepRecord gRecord __attribute__((address_space(1)));
/* Explicit global address_space(1) types (eliminates generic AS0 branch checks in mcc 5.2.0) */
typedef float             gfloat             __attribute__((address_space(1)));
typedef double            gdouble            __attribute__((address_space(1)));
typedef int32_t           gint32             __attribute__((address_space(1)));
typedef float             fvec4              __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef fvec4             gvec4              __attribute__((address_space(1)));
#if V7_TU >= 4
typedef uint32_t          uvec2              __attribute__((ext_vector_type(2), aligned(8), may_alias));
typedef uvec2             guint2             __attribute__((address_space(1)));
static_assert(sizeof(uvec2) == 8 && alignof(uvec2) == 8, "publication header");
#endif
#if V7_TU == 4 || V7_TU >= 6
typedef int32_t           ivec2              __attribute__((ext_vector_type(2), aligned(8), may_alias));
typedef ivec2             gint2              __attribute__((address_space(1)));
#endif
typedef int32_t           ivec4              __attribute__((ext_vector_type(4), aligned(16), may_alias));
typedef ivec4             gint4              __attribute__((address_space(1)));
static_assert(sizeof(ivec4) == 16 && alignof(ivec4) == 16, "group edge layout");

struct Offsets {
    int te;
    DEV int operator[](int k) const {
        if (k == TE) return 0;
        if (k >= W0 && k <= BIAS2) {
            int layer = (k-W0)/2;
            int start = layer == 0 ? 3320 : (layer == 1 ? 10136 : 19448);
            return te+start+((k-W0)%2 ? (layer == 0 ? 6720 : 9216) : 0);
        }
        return te+(k == FREQ ? 0 : k == RW0 ? 16 : k == RW1 ? 784 :
                   k == PW0 ? 976 : k == PW1 ? 2512 : k == WA1 ? 3280 :
                   k == WA2 ? 3296 : k == WP2 ? 3312 : k == HEAD ? 28760 : 28856);
    }
};

// Inlined stage views name the direct AS1 kernel arguments. Only bound
// fields are used. The fitting activations occupy one fixed-stride arena.
struct DirectView {
    const gRecord *records, *row;
#if V7_TU >= 4
    const guint2 *publication;
#endif
#if V7_TU == 4 || V7_TU >= 6
    const gint2 *jet_dst;
    const gint32 *jet_ovf;
#endif
    const gint32 *type_ids, *type, *tile_ptr, *tile_grp, *rec, *rows, *range, *grp_edge;
    gint32 *step, *bad, *committed, *status, *bank, *snap;
    const gdouble *bias, *label_f;
    gdouble *atom_e, *energy, *force, *ge, *te_center;
    const gfloat *p_src, *grp_r, *div, *cs, *kp, *c, *c_tile, *mean, *invs;
    gfloat *bank0, *bank1, *p_dst, *grad, *rad_tape, *jet, *pf, *z, *rec_f, *prad, *pf_stage;
    const gfloat *ev_f, *env_f, *env_edge, *direction, *environment;
    const gint32 *metadata, *rev, *u_rows;
    const gfloat *base_grad;
    const gint32 *rad_plan, *half_jobs, *pair_rows, *pairs, *members, *eff_static, *eff_plan;
    const gfloat *cs_jac, *div_jac;
    gfloat *jz, *eff;
    Offsets off;
};
using View = const DirectView&;
#define DECLARE(t, key, slot) t* key,
#define SET(t, key, slot) view.key = key;
#define ARGS(sig) V7_##sig(DECLARE) int p0, int p1, int p2, int p3, int p4, int p5
#define BIND(sig) \
    DirectView view; V7_##sig(SET) \
    view.off.te = p5*8; (void)p0; (void)p3
#define ATOM(key) (view.z+A_##key)

DEV void bind_bank(DirectView& view, int src) {
    view.p_src = src ? view.bank1 : view.bank0;
    view.p_dst = src ? view.bank0 : view.bank1;
}

// No CTA consumes another CTA's stores in B0. Only the confirmed word is
// written, and only when every CTA is reading the tentative word.
template<int Owners = 0>
DEV void start_step(DirectView& view, int limit, int offset, int flags) {
    const int raw = view.step[0], index = raw+offset;
    const int idx = index < limit ? index : limit;
    const int sticky = view.bad[0] != 0;
    const int src = view.bank[sticky];
    bind_bank(view,src);
    view.row = view.records+idx;
    const int tid = threadIdx.x;
    if constexpr (Owners) {
        // The immutable record has no dynamic bad bit. SNAP gets sticky below.
        static_assert(Owners <= DPA4C_V7_FINAL_STATUS && Owners < 256, "one B0 clear");
        if (!blockIdx.x && tid < Owners && !sticky && !(flags & (GRAD_ONLY | CACHE_ONLY)))
            view.status[tid] = 0;
    }
    if (!blockIdx.x && tid < 28) {
        if (tid >= 4) view.snap[tid] = reinterpret_cast<const gint32*>(view.row)[tid];
        if (!tid) {
            view.snap[0] = src;
            view.snap[1] = sticky;
            view.snap[2] = raw;
            view.snap[3] = idx;
            if (!sticky && !(flags & (GRAD_ONLY | CACHE_ONLY))) {
                view.bank[1] = src;
                view.committed[0] = raw;
            }
        }
    }
}

struct alignas(8) EdgePlan {
    uint32_t j_type_group, edge_twin;
};
template<int CAP>
struct alignas(16) CenterPlan {
    uint32_t row[4], tile[4];
    EdgePlan edge[CAP];
};
static_assert(sizeof(CenterPlan<64>) == 544 && sizeof(CenterPlan<32>) == 288 &&
              sizeof(CenterPlan<96>) == 800, "packed plan strides");

template<int CAP>
DEV auto center(View view, int i) {
    typedef CenterPlan<CAP> GlobalPlan __attribute__((address_space(1)));
    return reinterpret_cast<const GlobalPlan*>(view.rec) + view.row->type_off+i;
}

DEV float sum_8(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    return val;
}

DEV double shfl_xor_f64(double val, int mask) {
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_xor_sync(0xffffffffu, lo, mask);
    hi = __shfl_xor_sync(0xffffffffu, hi, mask);
    return __hiloint2double(hi, lo);
}

DEV double sum_32_f64(double val) {
    val += shfl_xor_f64(val, 16);
    val += shfl_xor_f64(val, 8);
    val += shfl_xor_f64(val, 4);
    val += shfl_xor_f64(val, 2);
    val += shfl_xor_f64(val, 1);
    return val;
}

DEV float sigmoid_f32(float x) {
    return fmaf(0.5f, __musa_tanh_f(0.5f * x), 0.5f);
}

DEV void silu_d01(float x, float& s0, float& s1) {
    float sig = sigmoid_f32(x);
    s0 = x * sig;
    s1 = sig * (1.0f + x * (1.0f - sig));
}

DEV void silu_d012(float x, float& s0, float& s1, float& s2) {
    float sig = sigmoid_f32(x);
    float oms = 1.0f - sig;
    s0 = x * sig;
    s1 = sig * (1.0f + x * oms);
    s2 = sig * oms * (2.0f + x * (1.0f - 2.0f * sig));
}

/* Exact Bessel basis + radial derivative + cached sine and cosine, Taylor branch for |z| < 0.25 */
template <bool NEED_SC>
DEV void bessel_eval(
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
        float inv_y = __musa_rcp_rn_f(y);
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

DEV void bessel_from_sc(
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
        float inv_y = __musa_rcp_rn_f(y);
        val  = sz * inv_y;
        drbf = (y * cz - sz) * (inv_y * inv_y);
    }
    rbf     = valid ? (fk * val) : 0.0f;
    drbf_dr = valid ? ((fk * fk) * drbf) : 0.0f;
}

// Preserve the R13 feature order. G_RED stores angular channels first.
DEV int ro_tri_i(int idx) {
    return (idx < 4) ? 0 : ((idx < 7) ? 1 : ((idx < 9) ? 2 : 3));
}
DEV int ro_tri_j(int idx) {
    return (idx < 4) ? idx : ((idx < 7) ? (idx - 3) : ((idx < 9) ? (idx - 5) : 3));
}
DEV int ro_sym_pair(int a, int b) {
    int lo = (a < b) ? a : b;
    int hi = (a < b) ? b : a;
    return (lo == 0) ? hi : ((lo == 1) ? (3 + hi) : ((lo == 2) ? (5 + hi) : 9));
}

struct alignas(16) Vec3 {
    float e[4];
    DEV float& operator[](int i) { return e[i]; }
    DEV float operator[](int i) const {
        return e[i];
    }
};
struct alignas(16) Vec5 {
    float e[8];
    DEV float& operator[](int i) { return e[i]; }
    DEV float operator[](int i) const {
        return e[i];
    }
};
// Register-only symmetric tensors. The LMS representation spaces scalar
// components by two words, just like Vec5, with no live padding loads.
struct XYZ { float x, y, z; };
struct Sym { float xx, yy, zz, xy, yz, xz; };
struct alignas(16) Product {
    float e[8][1];
    DEV void put(Sym s) {
        reinterpret_cast<fvec4*>(e)[0]=fvec4{s.xx,s.yy,s.zz,s.xy};
        e[4][0]=s.yz;
        e[5][0]=s.xz;
    }
    DEV Sym get() const {
        const fvec4 x=*reinterpret_cast<const fvec4*>(e);
        return {x.x,x.y,x.z,x.w,e[4][0],e[5][0]};
    }
};
constexpr float TraceScale = -0.5855400437691199f; // -sqrt(12/35)
constexpr float Inv2 = 0.7071067811865475f, Inv6 = 0.4082482904638631f;

DEV Sym stf(const Vec5& p) {
    const float z = p[2]*Inv6;
    return {fmaf(p[4],Inv2,-z), fmaf(-p[4],Inv2,-z), 2.0f*z,
            p[0]*Inv2, p[1]*Inv2, p[3]*Inv2};
}
DEV float dot(XYZ a, XYZ b) {
    return fmaf(a.z,b.z,fmaf(a.y,b.y,a.x*b.x));
}
DEV Sym square(Sym a) {
    const XYZ x{a.xx,a.xy,a.xz}, y{a.xy,a.yy,a.yz}, z{a.xz,a.yz,a.zz};
    return {dot(x,x), dot(y,y), dot(z,z), dot(x,y), dot(y,z), dot(x,z)};
}
DEV Sym plus_sym(Sym a, Sym b) {
    return {a.xx+b.xx, a.yy+b.yy, a.zz+b.zz, a.xy+b.xy, a.yz+b.yz, a.xz+b.xz};
}
// AB + BA, including the trace. In particular d(R^2) = dR R + R dR.
DEV Sym anti(Sym a, Sym b) {
    const XYZ x{a.xx,a.xy,a.xz}, y{a.xy,a.yy,a.yz}, z{a.xz,a.yz,a.zz};
    const XYZ u{b.xx,b.xy,b.xz}, v{b.xy,b.yy,b.yz}, w{b.xz,b.yz,b.zz};
    return {2.0f*dot(x,u), 2.0f*dot(y,v), 2.0f*dot(z,w),
            dot(x,v)+dot(y,u), dot(y,w)+dot(z,v), dot(x,w)+dot(z,u)};
}
DEV float trace_product(Sym a, Sym b) {
    return fmaf(2.0f, dot({a.xy,a.yz,a.xz},{b.xy,b.yz,b.xz}),
                dot({a.xx,a.yy,a.zz},{b.xx,b.yy,b.zz}));
}

// Retain the quadratic forms and cubic gradients across the fitting network.
DEV float ag5_dot4(const float *x,const float *y){
    const fvec4 a=*reinterpret_cast<const fvec4*>(x);
    const fvec4 b=*reinterpret_cast<const fvec4*>(y);
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}
struct alignas(16) Alignment {
    alignas(16) float a1[4][4], a2[4][4], wp[4][4];
    alignas(16) float at1[4][4], at2[4][4], wt[2][4];
};

struct alignas(16) RoF1Persist {
    alignas(16) float v[3][4], t2[5][4];
    alignas(16) Vec5 p, q;
    alignas(16) Vec3 u_probe[2][4], Q[2][3];
    Product product[3]; // P^2, Q^2, PQ+QP
};

static_assert(sizeof(RoF1Persist)==512, "32 cached vectors");
struct alignas(16) RoF3Persist : RoF1Persist {
    alignas(16) float dv[3][4], dt2[5][4];
    alignas(16) Vec5 dp, dq;
    alignas(16) Vec3 du_probe[2][4], dQ[2][3];
};

struct alignas(16) RoWork {
    alignas(16) float g[64], dg[64];
    alignas(16) float gp[2][8], gap[4], dgp[2][8];
    Product dproduct[3];
    float reserved[16];
    alignas(16) float gram[12], dgram[12];
};

// FIT consumes io only in its first GEMV. Reuse those 384 bytes after
// the forward fences, keeping the last transpose's layer[1] independent.
struct alignas(16) ReverseScratch {
    alignas(16) float cubic[5][4]; // p, q, dp, dq per harmonic
    alignas(16) float tensor[2][20], dtensor[20], te[8];
};
static_assert(sizeof(ReverseScratch) == 352 && sizeof(ReverseScratch) <= 96*sizeof(float),
              "reverse scratch fits the retired FIT input");

DEV void save_Q(Vec3 (&q)[3], int j, float xx, float yy, float zz,
                float xy, float yz, float xz) {
    if (j < 3) {
        q[j][0] = j == 0 ? xx : (j == 1 ? xy : xz);
        q[j][1] = j == 0 ? xy : (j == 1 ? yy : yz);
        q[j][2] = j == 0 ? xz : (j == 1 ? yz : zz);
        q[j][3] = 0.0f;
    }
}

// SoA [4][24] keeps the four components 96 bytes apart for scalar LMS loads.
DEV int fit_idx(int idx) {
    return idx ^ ((idx >> 6) << 2);
}

// Warps 4 and 5 each form two cubic traces. Warp 6 publishes PQ+QP for the reverse.
template<bool Mix, class R>
DEV void trace_features(R& rp, RoWork& w, const gfloat* mean, const gfloat* invs,
                        float* out, int k, int lane) {
    if (k == 2) {
        if (!lane) {
            const Sym p = stf(rp.p), q = stf(rp.q);
            rp.product[2].put(anti(p,q));
            if constexpr (Mix)
                w.dproduct[2].put(plus_sym(anti(stf(rp.dp),q), anti(p,stf(rp.dq))));
        }
        return;
    }
    if (lane >= 2) return;
    const Sym r = stf(k ? rp.q : rp.p);
    const Sym rr = square(r);
    if (!lane) rp.product[k].put(rr);
    Sym drr{};
    if constexpr (Mix) {
        drr = anti(r,stf(k ? rp.dq : rp.dp));
        if (!lane) w.dproduct[k].put(drr);
    }
    const int slot = 48+2*k+lane;
    const float scale = (lane == k ? 1.0f : 1.7320508075688772f)*TraceScale;
    const Sym x = stf(lane ? rp.q : rp.p);
    if constexpr (Mix) {
        const Sym dx = stf(lane ? rp.dq : rp.dp);
        out[fit_idx(slot)] = scale*(trace_product(drr,x)+trace_product(rr,dx))*invs[slot];
    } else out[fit_idx(slot)] = (scale*trace_product(rr,x)-mean[slot])*invs[slot];
}

// The moment producers do their own projections. After the CTA fence each
// probe consumes its own Qv, while warps 2..6 form Gram and cubic terms.
template<bool Mix, class R, class Div>
DEV void readout(const float* mb, const float* dmb, const float* dd,
                 const gfloat* mean, const gfloat* invs, const gfloat* emb,
                 const Div* div, const Alignment& a, R& rp, RoWork& w, float* out) {
    const int tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    if (warp == 2) {
        if (lane < 8) {
            out[fit_idx(lane)] = Mix ? dmb[lane]*invs[lane] : (mb[lane]-mean[lane])*invs[lane];
            out[fit_idx(62+lane)] = Mix ? 0.0f : (emb[lane]-mean[62+lane])*invs[62+lane];
        }
        if (!lane) out[fit_idx(60)] = Mix ? dd[0]*invs[60] : (div[0]-mean[60])*invs[60];
    }
    if (!tid) out[fit_idx(61)] = Mix ? dd[1]*invs[61] : (div[1]-mean[61])*invs[61];
    if (warp == 3 && lane < 26) out[fit_idx(70+lane)] = 0.0f;

    if (warp == 0 && lane < 12) {
        int co = lane>>2, j = lane&3;
        const float* mr = mb+8+co*4;
        rp.v[co][j] = mr[0]*a.a1[0][j] + mr[1]*a.a1[1][j] + mr[2]*a.a1[2][j] + mr[3]*a.a1[3][j];
        if constexpr (Mix) {
            const float* d = dmb+8+co*4;
            rp.dv[co][j] = d[0]*a.a1[0][j] + d[1]*a.a1[1][j] + d[2]*a.a1[2][j] + d[3]*a.a1[3][j];
        }
    }
    if (warp == 1) {
        if (lane < 20) {
            int mc = lane>>2, j = lane&3;
            const float* mr = mb+20+mc*4;
            rp.t2[mc][j] = mr[0]*a.a2[0][j] + mr[1]*a.a2[1][j] + mr[2]*a.a2[2][j] + mr[3]*a.a2[3][j];
            if constexpr (Mix) {
                const float* d = dmb+20+mc*4;
                rp.dt2[mc][j] = d[0]*a.a2[0][j] + d[1]*a.a2[1][j] + d[2]*a.a2[2][j] + d[3]*a.a2[3][j];
            }
        }
        __syncwarp(0xffffffffu);
        if (lane < 10) {
            int k = lane/5, mc = lane%5;
            float pv = rp.t2[mc][0]*a.wp[0][k] + rp.t2[mc][1]*a.wp[1][k]
                     + rp.t2[mc][2]*a.wp[2][k] + rp.t2[mc][3]*a.wp[3][k];
            (k ? rp.q : rp.p)[mc] = pv;
            if constexpr (Mix) {
                float dpv = rp.dt2[mc][0]*a.wp[0][k] + rp.dt2[mc][1]*a.wp[1][k]
                          + rp.dt2[mc][2]*a.wp[2][k] + rp.dt2[mc][3]*a.wp[3][k];
                (k ? rp.dq : rp.dp)[mc] = dpv;
            }
        }
    }
    __syncthreads_lm();
    constexpr float sqrt2 = 1.4142135623730951f;
    if (warp == 2 && lane < 10) {
        int i = ro_tri_i(lane), j = ro_tri_j(lane);
        float d;
        if constexpr (Mix) {
            d = (rp.dv[0][i]*rp.v[0][j] + rp.v[0][i]*rp.dv[0][j])
              + (rp.dv[1][i]*rp.v[1][j] + rp.v[1][i]*rp.dv[1][j])
              + (rp.dv[2][i]*rp.v[2][j] + rp.v[2][i]*rp.dv[2][j]);
        } else d = rp.v[0][i]*rp.v[0][j] + rp.v[1][i]*rp.v[1][j] + rp.v[2][i]*rp.v[2][j];
        if (i != j) d *= sqrt2;
        out[fit_idx(8+lane)] = (Mix ? d : d-mean[8+lane])*invs[8+lane];
    }
    if (warp == 3 && lane < 10) {
        int i = ro_tri_i(lane), j = ro_tri_j(lane);
        float d = 0;
        #pragma unroll
        for (int h = 0; h < 5; ++h) {
            if constexpr (Mix) d += rp.dt2[h][i]*rp.t2[h][j] + rp.t2[h][i]*rp.dt2[h][j];
            else d += rp.t2[h][i]*rp.t2[h][j];
        }
        if (i != j) d *= sqrt2;
        out[fit_idx(18+lane)] = (Mix ? d : d-mean[18+lane])*invs[18+lane];
    }

    if (warp < 2) {
        constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
        if (lane < 4) {
            int k = warp, j = lane&3;
            const Vec5& pk = k ? rp.q : rp.p;
            float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
            float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
            save_Q(rp.Q[k],j,Q_xx,Q_yy,Q_zz,Q_xy,Q_yz,Q_xz);
            float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
            float ux = Q_xx*vx + Q_xy*vy + Q_xz*vz;
            float uy = Q_xy*vx + Q_yy*vy + Q_yz*vz;
            float uz = Q_xz*vx + Q_yz*vy + Q_zz*vz;
            rp.u_probe[k][j][0] = ux; rp.u_probe[k][j][1] = uy; rp.u_probe[k][j][2] = uz; rp.u_probe[k][j][3]=0.0f;
            int qb = 52+4*k+j;
            if constexpr (Mix) {
                const Vec5& dpk = k ? rp.dq : rp.dp;
                float dQ_xy = dpk[0]*inv_s2, dQ_yz = dpk[1]*inv_s2, dQ_xz = dpk[3]*inv_s2;
                float dQ_xx = -dpk[2]*inv_s6 + dpk[4]*inv_s2, dQ_yy = -dpk[2]*inv_s6 - dpk[4]*inv_s2, dQ_zz = 2.0f*dpk[2]*inv_s6;
                save_Q(rp.dQ[k],j,dQ_xx,dQ_yy,dQ_zz,dQ_xy,dQ_yz,dQ_xz);
                float dvx = rp.dv[0][j], dvy = rp.dv[1][j], dvz = rp.dv[2][j];
                float dux = dQ_xx*vx + dQ_xy*vy + dQ_xz*vz + Q_xx*dvx + Q_xy*dvy + Q_xz*dvz;
                float duy = dQ_xy*vx + dQ_yy*vy + dQ_yz*vz + Q_xy*dvx + Q_yy*dvy + Q_yz*dvz;
                float duz = dQ_xz*vx + dQ_yz*vy + dQ_zz*vz + Q_xz*dvx + Q_yz*dvy + Q_zz*dvz;
                rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy; rp.du_probe[k][j][2] = duz; rp.du_probe[k][j][3]=0.0f;
                out[fit_idx(qb)] = (2.0f * (dux*ux + duy*uy + duz*uz)) * invs[qb];
            } else out[fit_idx(qb)] = (ux*ux + uy*uy + uz*uz - mean[qb])*invs[qb];
        }
        __syncwarp(0xffffffffu);
        if (lane < 10) {
            int pair = lane, k = warp;
            int i = ro_tri_i(pair), j = ro_tri_j(pair), slot = 28+2*pair+k;
            float sc = i == j ? -0.4472135954999579f : -0.6324555320336759f;
            if constexpr (Mix) {
                float d = (rp.dv[0][i]*rp.u_probe[k][j][0] + rp.v[0][i]*rp.du_probe[k][j][0])
                        + (rp.dv[1][i]*rp.u_probe[k][j][1] + rp.v[1][i]*rp.du_probe[k][j][1])
                        + (rp.dv[2][i]*rp.u_probe[k][j][2] + rp.v[2][i]*rp.du_probe[k][j][2]);
                out[fit_idx(slot)] = sc * d * invs[slot];
            } else {
                float d = rp.v[0][i]*rp.u_probe[k][j][0] + rp.v[1][i]*rp.u_probe[k][j][1] + rp.v[2][i]*rp.u_probe[k][j][2];
                out[fit_idx(slot)] = (d * sc - mean[slot]) * invs[slot];
            }
        }
    } else if (warp >= 4 && warp <= 6) {
        trace_features<Mix>(rp,w,mean,invs,out,warp-4,lane);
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

// After the final FIT fence all three layer planes are retired. W0 and W1
// own separate probe rows until the existing reverse phase-A fence.
struct alignas(16) Cartesian {
    alignas(16) float gv[2][4][4], gap[4], dgv[2][4][4];
    // The remaining retired FIT storage is disjoint from the live gv/dgv.
    // W0 owns [0,12) and W1 owns [12,32) in the mixed transpose.
    alignas(16) float g_lms[32], dg_lms[32];
};
static_assert(sizeof(Cartesian) == 528 && sizeof(Cartesian) <= 3*96*sizeof(float), "retired FIT layer");

// Four scalar seed loads per active coordinate. The unrolled m index
// selects an immediate, so no lane-indexed local table is needed.
template<bool Mix, bool Tensor, class R>
DEV void cartesian_probe(const R& rp, RoWork& w, Cartesian& cart, int k, int lane) {
    constexpr unsigned tri[4] = {0x3210u, 0x6541u, 0x8752u, 0x9863u};
    constexpr unsigned mask = 0xffffffffu;
    const int j = lane&3, group = (lane>>2)&3;
    const int co = group < 3 ? group : 0;
    float entry=0.f, dentry=0.f;
    if constexpr (!Tensor) {
        entry=rp.u_probe[k][j][co];
        if constexpr(Mix)dentry=rp.du_probe[k][j][co];
    }
    float a = 0, da = 0;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int pair = (tri[m] >> (4*j)) & 15;
        const int slot = 28+2*pair+k;
        const float sc = m == j ? -0.8944271909999159f : -0.6324555320336759f;
        const float s = sc*w.g[slot];
        const float x = Tensor ? rp.v[co][m] : __shfl_sync(mask,entry,4*co+m);
        a = fmaf(x,s,a);
        if constexpr (Mix) {
            const float ds = sc*w.dg[slot];
            const float dx = Tensor ? rp.dv[co][m] : __shfl_sync(mask,dentry,4*co+m);
            da = fmaf(dx,s,fmaf(x,ds,da));
        }
    }
    if constexpr (!Tensor)if(lane>=12)return;
    const int base = 52+4*k+j;
    const float d = 2.0f*w.g[base];
    if constexpr (!Tensor) {
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            const float u = rp.u_probe[k][j][m], y = u*d;
            const float q = rp.Q[k][co][m];
            a = fmaf(q,y,a);
            if constexpr (Mix) {
                const float dy = fmaf(rp.du_probe[k][j][m],d,u*(2.0f*w.dg[base]));
                da = fmaf(q,dy,fmaf(rp.dQ[k][co][m],y,da));
            }
        }
        cart.gv[k][co][j] = a;
        if constexpr (Mix) cart.dgv[k][co][j] = da;
    } else {
        // The two halves share one XOR-1, XOR-2 reduction. Groups 3 and 7
        // participate in every shuffle with bounded inputs and never store.
        constexpr float s2 = 0.7071067811865475f, s6 = 0.4082482904638631f;
        const bool off = lane >= 16;
        const int next = (co+1)%3, pos = co == 2 ? 3 : co;
        const float u = rp.u_probe[k][j][co];
        const float v = rp.v[co][j], vn = rp.v[next][j];
        a = fmaf(0.5f,a,u*d);
        const float an = __shfl_sync(mask,a,4*next+j);
        const float t = sum4(off ? fmaf(a,vn,an*v) : a*v);
        const float yy = __shfl_sync(mask,t,4), zz = __shfl_sync(mask,t,8);
        if (off && group < 3 && !j) w.gp[k][pos] = t*s2;
        if (!lane) {
            w.gp[k][2] = (-t-yy+2.0f*zz)*s6;
            w.gp[k][4] = (t-yy)*s2;
        }
        if constexpr (Mix) {
            const float dr = fmaf(rp.du_probe[k][j][co],d,u*(2.0f*w.dg[base]));
            da = fmaf(0.5f,da,dr);
            const float dan = __shfl_sync(mask,da,4*next+j);
            const float dv = rp.dv[co][j], dvn = rp.dv[next][j];
            const float dt = sum4(off ? fmaf(da,vn,a*dvn)+fmaf(dan,v,an*dv) : fmaf(da,v,a*dv));
            const float dy = __shfl_sync(mask,dt,4), dz = __shfl_sync(mask,dt,8);
            if (off && group < 3 && !j) w.dgp[k][pos] = dt*s2;
            if (!lane) {
                w.dgp[k][2] = (-dt-dy+2.0f*dz)*s6;
                w.dgp[k][4] = (dt-dy)*s2;
            }
        }
    }
}

// mcc SLP merges scalar slots 49/50 into a misaligned U64. Load the
// naturally aligned quartet at 48, then index its four FP32 scalars.
DEV void cubic_seeds(const float* row, float& a0, float& a1, float& a2, float& a3) {
    constexpr float s3 = 1.7320508075688772f;
    const fvec4 x = *reinterpret_cast<const fvec4*>(row+48);
    a0 = x[0]; a1 = x[1]*s3; a2 = x[2]*s3; a3 = x[3];
}
static_assert(offsetof(RoWork,g) % 16 == 0 && offsetof(RoWork,dg) % 16 == 0, "cubic alignment");

// Seeds 1 and 2 have already absorbed sqrt(3). The cross product is the
// sum PQ+QP. Differentiate both seeds and all three products.
DEV XYZ cubic_weights(const float* row, int owner) {
    float a, b, c, d;
    cubic_seeds(row,a,b,c,d);
    return owner ? XYZ{b,c,3.0f*d} : XYZ{3.0f*a,b,c};
}
DEV Sym combine(XYZ h, const Product (&products)[3]) {
    const Sym p = products[0].get(), q = products[1].get(), pq = products[2].get();
    return {dot(h,{p.xx,pq.xx,q.xx}), dot(h,{p.yy,pq.yy,q.yy}), dot(h,{p.zz,pq.zz,q.zz}),
            dot(h,{p.xy,pq.xy,q.xy}), dot(h,{p.yz,pq.yz,q.yz}), dot(h,{p.xz,pq.xz,q.xz})};
}
DEV void cubic_project(Sym a, ReverseScratch& tmp, int k) {
    tmp.cubic[0][k] = (TraceScale*2.0f*Inv2)*a.xy;
    tmp.cubic[1][k] = (TraceScale*2.0f*Inv2)*a.yz;
    tmp.cubic[2][k] = (TraceScale*Inv6)*fmaf(2.0f,a.zz,-(a.xx+a.yy));
    tmp.cubic[3][k] = (TraceScale*2.0f*Inv2)*a.xz;
    tmp.cubic[4][k] = (TraceScale*Inv2)*(a.xx-a.yy);
}
template<bool Mix, class R>
DEV void cubic_grad(const R& rp, RoWork& w, ReverseScratch& tmp, int lane, int k) {
    if (lane) return;
    const XYZ h = cubic_weights(w.g,k);
    cubic_project(combine(h,rp.product),tmp,k);
    if constexpr (Mix) {
        const XYZ dh = cubic_weights(w.dg,k);
        cubic_project(plus_sym(combine(dh,rp.product),combine(h,w.dproduct)),tmp,k+2);
    }
}

template<bool Dot>
DEV float probe_grad(const RoWork& w, const ReverseScratch& tmp, int k, int h) {
    float p = Dot ? w.dgp[k][h] : w.gp[k][h];
    p += tmp.cubic[h][(Dot ? 2 : 0)+k];
    return p;
}

template<bool MIX, class R>
DEV void gram_grad(const R& rp, const RoWork& w, int h, int j, float& g, float& dg) {
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int sl = 8+ro_sym_pair(j,m);
        float f = m == j ? 2.0f : 1.4142135623730951f;
        float a = w.g[sl]*f, v = rp.v[h][m];
        g += a*v;
        if constexpr (MIX) {
            float dv = rp.dv[h][m];
            dg += (w.dg[sl]*f)*v + a*dv;
        }
    }
}

template<bool Dot>
DEV float probe_transpose(const Alignment& a, const RoWork& w,
                          const ReverseScratch& tmp, int lane) {
    const int j = lane&3, h = (lane-12)/4;
    const fvec4 row = *reinterpret_cast<const fvec4*>(a.wp[j]);
    return probe_grad<Dot>(w,tmp,0,h)*row.x + probe_grad<Dot>(w,tmp,1,h)*row.y;
}

template<bool Mix>
DEV void angular_grad(const Alignment& a, const RoWork& w, const ReverseScratch& tmp,
                      const Cartesian& cart, int lane, float& g, float& dg) {
    const int j = lane&3;
    if (lane < 12) {
        const int h = lane/4;
        g = w.gram[lane]+(cart.gv[0][h][j]+cart.gv[1][h][j]);
        if constexpr (Mix)
            dg = w.dgram[lane]+(cart.dgv[0][h][j]+cart.dgv[1][h][j]);
        return;
    }
    g = probe_transpose<false>(a,w,tmp,lane);
    g += tmp.tensor[0][lane-12];
    g += tmp.tensor[1][lane-12];
    if constexpr (Mix)
        dg = probe_transpose<true>(a,w,tmp,lane)+tmp.dtensor[lane-12];
}

DEV float alignment_transpose(const Alignment& rp, const float* g_lms, int tid) {
    const float* a = tid < 12 ? rp.a1[tid&3] : rp.a2[tid&3];
    float v = 0;
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        v += g_lms[(tid&28)+m]*a[m];
    return v;
}

template<bool Mix, class R, class G>
DEV void reverse_phase_a(const R& rp, RoWork& w, ReverseScratch& tmp, Cartesian& cart,
                         const float* mb, const float* dd, float inv0,
                         G* gr, float* out) {
    const int warp = threadIdx.x>>5, lane = threadIdx.x&31;
    if (warp == 9) {
        if constexpr (Mix) {
            if (lane < 8) out[lane] = (w.dg[lane]-gr[32+lane]*dd[0])*inv0;
        } else {
            float dot0 = sum_8(lane < 8 ? w.g[lane]*mb[lane] : 0.0f);
            if (lane < 8) gr[32+lane] = out[32+lane] = w.g[lane]*inv0;
            if (lane >= 10 && lane < 16) gr[32+lane] = out[32+lane] = 0.0f;
            if (!lane) gr[40] = out[40] = (w.g[60]-dot0*inv0)*(0.5f*inv0);
        }
    } else if (warp <= 3) {
        if (warp < 2) cartesian_probe<Mix,false>(rp,w,cart,warp,lane);
        else cartesian_probe<Mix,true>(rp,w,cart,warp-2,lane);
    } else if (warp == 4 && lane < 12) {
        float g = 0, dg = 0;
        gram_grad<Mix>(rp,w,lane/4,lane&3,g,dg);
        w.gram[lane] = g;
        if constexpr (Mix) w.dgram[lane] = dg;
    } else if (warp == 5 && lane < 20) {
        // Keep two adjacent pairs. Folding them into the projected probe
        // in channel order shortens the new rounding chain in B1.
        const int j = lane&3, h = lane/4;
        float lo = 0, hi = 0, dg = 0;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int sl = 18+ro_sym_pair(j,m);
            float f = m == j ? 2.0f : 1.4142135623730951f;
            float c = w.g[sl]*f, v = rp.t2[h][m];
            if (m < 2) lo += c*v;
            else hi += c*v;
            if constexpr (Mix) dg += (w.dg[sl]*f)*v + c*rp.dt2[h][m];
        }
        tmp.tensor[0][lane] = lo;
        tmp.tensor[1][lane] = hi;
        if constexpr (Mix) tmp.dtensor[lane] = dg;
    } else if (warp == 6 || warp == 7) {
        cubic_grad<Mix>(rp,w,tmp,lane,warp-6);
    }
    __syncthreads_lm();
}

DEV void reverse_primal(const Alignment& a, const RoWork& w, const ReverseScratch& tmp,
                        Cartesian& cart,
                        const float* mb, float inv1, gfloat* gr, float* gred) {
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    float g, unused = 0;
    angular_grad<false>(a,w,tmp,cart,lane,g,unused);
#if V7_TU >= 6
    const float* weights = lane < 12 ? a.a1[lane&3] : a.a2[lane&3];
    float gm = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        gm += __shfl_sync(0xffffffffu,g,(lane&28)+j)*weights[j];
#else
    cart.g_lms[lane] = g;
    __syncwarp(0xffffffffu);
    float gm = alignment_transpose(a,cart.g_lms,lane);
#endif
    gr[lane] = gred[lane] = gm*inv1;
    float dot1 = sum_32(gm*mb[8+lane]);
    if (lane == 1) gr[41] = gred[41] = (w.g[61]-dot1*inv1)*(0.5f*inv1);
}

// Round the tangent product before the paired FMA and then sum in h order.
DEV float pro_pair(float x, float dx, float dg, float g) {
    #pragma clang fp contract(off)
    return fmaf(x, dg, dx*g);
}

// W0/W1 before the fence or W4/W5 after it. Both paths use the same FP order.
DEV void pullback_wa(const Cartesian& cart, const float* mb, const float* dmb,
                     gfloat* po, int warp, int lane) {
    if (lane >= 16) return;
    const int j = lane&3, r = (lane>>2)&3;
    float da = 0;
    if (warp == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float v = cart.dg_lms[j+4*h];
            da = fmaf(mb[8+4*h+r], v, da);
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float v = cart.g_lms[j+4*h];
            da = fmaf(dmb[8+4*h+r], v, da);
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 5; ++h) {
            float x = cart.dg_lms[12+j+4*h];
            float y = cart.g_lms[12+j+4*h];
            da += pro_pair(mb[20+4*h+r], dmb[20+4*h+r], x, y);
        }
    }
    po[16*warp+lane] = da;
}

template<bool PostFence, class G>
DEV void reverse_mixed(const Alignment& a, const RoF3Persist& rp, const RoWork& w,
                       const ReverseScratch& tmp, Cartesian& cart,
                       const float* mb, const float* dmb, const G* gr,
                       float dd1, float inv1, float* tg, gfloat* po) {
    const int warp = threadIdx.x>>5, lane = threadIdx.x&31;
    if (warp < 2) {
        // Each live quartet is entirely owned and consumed by one warp.
        const bool live = (lane < 12) == (warp == 0);
        float g = 0, dg = 0;
        if (live) {
            angular_grad<true>(a,w,tmp,cart,lane,g,dg);
            cart.g_lms[lane] = g;
            cart.dg_lms[lane] = dg;
        }
        __syncwarp(0xffffffffu);
#if V7_TU == 4 || V7_TU >= 6
        if (tg && live) {
#else
        if (live) {
#endif
            float dgm = alignment_transpose(a,cart.dg_lms,lane);
            tg[8+lane] = (dgm-gr[lane]*dd1)*inv1;
        }
        if constexpr (!PostFence) pullback_wa(cart,mb,dmb,po,warp,lane);
    } else if (warp == 2) {
        if (lane < 8) {
            const int j = (lane>>1)&3, k = lane&1;
            float wp = 0;
            #pragma unroll
            for (int h = 0; h < 5; ++h)
                wp += pro_pair(rp.t2[h][j],rp.dt2[h][j],
                               probe_grad<true>(w,tmp,k,h),probe_grad<false>(w,tmp,k,h));
            po[32+lane] = wp;
        }
    }
}

DEV int warp_or(int bad) {
    #pragma unroll
    for (int m = 16; m; m >>= 1)
        bad |= __shfl_xor_sync(0xffffffffu, bad, m);
    return bad;
}

DEV int channel(int k) { return k < 8 ? k : (k & 3); }
DEV int harmonic(int k) { return k < 8 ? 0 : (k-4)/4; }

static_assert(DPA4C_V7_R_TILE == 8, "one radius per warp");
static_assert(DPA4C_V7_FINAL_STATUS == DPA4C_V7_PF_FIRST && DPA4C_V7_NSTATUS == DPA4C_V7_FINAL_STATUS+1, "status ownership");
static_assert(DPA4C_V7_PRAD_STRIDE >= DPA4C_V7_NRAD && DPA4C_V7_PRAD_STRIDE % 32 == 0, "radial alignment");
static_assert(DPA4C_V7_NRAD == 16+16*48+24*8, "radial parameter span");
static_assert(DPA4C_V7_PACK_STRIDE == 3*2*96*96, "K4 pack span");
static_assert(sizeof(fvec4) == 16 && alignof(fvec4) == 16 && RW0_PACK % 4 == 0, "aligned radial loads");
static_assert(DPA4C_V7_JET_STRIDE == 4*4 && DPA4C_V7_TAPE_STRIDE == DPRE+48 && DPA4C_V7_PF_STRIDE == JV+48, "cache spans");


#if V7_TU >= 5
enum { Basis = 64, Cosine = 80, Gate = 96, Hidden = 144 };
// A field occupies four consecutive radii in v4. The tile pitch stays 8*168.
DEV gfloat* factor_row(gfloat* factors, int g) {
    return factors+(g>>2)*(4*A08_FACTORS)+(g&3);
}
#endif

// One producer warp per publication. Its basis cache aliases the
// disjoint pair CTAs' scratch and is never accessed by a second warp.
#if V7_TU >= 6
enum class B0Mode { A01, G06, A08 };
template<bool Pack, B0Mode Mode>
#elif V7_TU == 5
template<bool Pack, bool Native = false>
#else
template<bool Pack>
#endif
DEV void radial_forward(View view, int tile, int plane, float (*basis)[2][16]) {
#if V7_TU >= 4
    const int lane = threadIdx.x&31, warp = threadIdx.x>>5, idx = tile*8+warp;
#if V7_TU >= 6
    gfloat* out = nullptr;
    float radius = 0;
    int g = idx, d0 = 0, d1 = 0;
    bool owner = false;
    uint32_t packed = 0;
    (void)out; (void)d0; (void)d1; (void)packed;
    if constexpr (Mode == B0Mode::A08) {
        if (idx >= 8*view.row->work_tiles) return;
        out = factor_row(view.rec_f,idx);
        if (idx >= view.row->work_count) {
            #pragma unroll 1
            for (int j = lane; j < A08_FACTORS; j += 32) out[4*j] = 0;
            return;
        }
        const uvec2 hdr = view.publication[view.row->work_base+idx];
        radius = __builtin_bit_cast(float,hdr.x);
        g = int(hdr.y & 511u);
        owner = !(hdr.y & 512u);
        d0 = int((hdr.y>>10)&2047u);
        d1 = int(hdr.y>>21);
        if (d0 == d1) out[4*(32+lane)] = 0;
    } else if constexpr (Mode == B0Mode::G06) {
        owner = g < view.row->groups;
        if (idx >= view.row->reserved[PUB_COUNT]) return;
        const uvec2 hdr = view.publication[view.row->reserved[PUB_BASE]+idx];
        radius = __builtin_bit_cast(float,hdr.x);
        packed = hdr.y;
    } else {
        owner = g < view.row->groups;
        if (!owner) return;
        radius = view.grp_r[view.row->grp_base+g];
    }
#elif V7_TU == 5
    if (idx >= 8*view.row->work_tiles) return;
    gfloat* out = factor_row(view.rec_f,idx);
    if (idx >= view.row->work_count) {
        #pragma nounroll
        for (int j = lane; j < A08_FACTORS; j += 32) out[4*j] = 0;
        return;
    }
    const uvec2 hdr = view.publication[view.row->work_base+idx];
    const float radius = __builtin_bit_cast(float,hdr.x);
    const int g = hdr.y & (Native ? 511 : 65535);
    const bool owner = !(hdr.y & (Native ? 512 : 65536));
    const int d0 = (hdr.y>>10)&2047, d1 = hdr.y>>21;
    if (Native ? d0 == d1 : (hdr.y & 131072) != 0) out[4*(32+lane)] = 0;
#else
    const int g = idx;
    const bool owner = g < view.row->groups;
    // TU4 uses packed RW0 for A01 and flat publication pairs for G06.
    uint32_t packed = 0;
    float radius;
    if constexpr (!Pack) {
        if (idx >= view.row->reserved[PUB_COUNT]) return;
        const uvec2 hdr = view.publication[view.row->reserved[PUB_BASE]+idx];
        radius = __builtin_bit_cast(float,hdr.x);
        packed = hdr.y;
    } else {
        if (!owner) return;
        radius = view.grp_r[view.row->grp_base+g];
    }
#endif
#else
    const int lane = threadIdx.x&31, warp = threadIdx.x>>5, g = tile*8+warp;
    if (g >= view.row->groups) return;
    const int grp_base = view.row->grp_base;
    const float radius = view.grp_r[grp_base+g];
#endif
    const gfloat* w = view.p_src;
    const Offsets off = view.off;
#if V7_TU >= 4
    gfloat* tape = view.rad_tape+(owner ? g : 0)*DPA4C_V7_TAPE_STRIDE;
#else
    gfloat* tape = view.rad_tape+g*DPA4C_V7_TAPE_STRIDE;
#endif
    if (lane < 16) {
        float b, db, cs, sn;
        bessel_eval<true>(radius,w[off[FREQ]+lane],true,b,db,cs,sn);
#if V7_TU >= 4
        if (owner) {
            tape[SC+2*lane] = sn;
            tape[SC+2*lane+1] = cs;
        }
#if V7_TU >= 6
        if constexpr (Mode == B0Mode::A08) {
            out[4*(Basis+lane)] = b;
            out[4*(Cosine+lane)] = cs;
        }
#elif V7_TU == 5
        out[4*(Basis+lane)] = b;
        out[4*(Cosine+lane)] = cs;
#endif
#else
        tape[SC+2*lane] = sn;
        tape[SC+2*lane+1] = cs;
#endif
        basis[warp][0][lane] = b;
        basis[warp][1][lane] = db;
    }
    __syncwarp(0xffffffffu);
    float z = 0, v = 0, dz = 0, dv = 0;
    if constexpr (Pack) {
        const auto* a = reinterpret_cast<const gvec4*>(w+RW0_PACK) + (lane < 24 ? lane : 0);
        // Two gate vectors per panel. Keep each accumulator in ascending K order.
        #pragma unroll 2
        for (int panel = 0; panel < 4; ++panel) {
            const fvec4 u = a[48*panel], y = a[48*panel+24];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = 4*panel+j;
                float x = basis[warp][0][k], dx = basis[warp][1][k];
                z = fmaf(x,u[j],z); v = fmaf(x,y[j],v);
                dz = fmaf(dx,u[j],dz); dv = fmaf(dx,y[j],dv);
            }
        }
    } else {
        const gfloat* a = w+off[RW0]+(lane < 24 ? lane : 0);
        #pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            float x = basis[warp][0][k], dx = basis[warp][1][k];
            float u = a[k*48], y = a[k*48+24];
            z = fmaf(x,u,z); v = fmaf(x,y,v);
            dz = fmaf(dx,u,dz); dv = fmaf(dx,y,dv);
        }
    }
    float hidden = 0, tangent = 0;
    if (lane < 24) {
#if V7_TU >= 4
        if (owner) {
            tape[PRE+lane] = z; tape[PRE+24+lane] = v;
            tape[DPRE+lane] = dz; tape[DPRE+24+lane] = dv;
        }
#else
        tape[PRE+lane] = z; tape[PRE+24+lane] = v;
        tape[DPRE+lane] = dz; tape[DPRE+24+lane] = dv;
#endif
        float f, df;
        silu_d01(z,f,df);
        hidden = f*v;
#if V7_TU >= 6
        if constexpr (Mode == B0Mode::A08) {
            out[4*(Gate+lane)] = df*v;
            out[4*(Gate+24+lane)] = f;
            out[4*(Hidden+lane)] = hidden;
        }
#elif V7_TU == 5
        out[4*(Gate+lane)] = df*v;
        out[4*(Gate+24+lane)] = f;
        out[4*(Hidden+lane)] = hidden;
#endif
        tangent = fmaf(df*dz,v,f*dv);
    }
#if V7_TU == 5
    // Every native work row has its own endpoints. Only the first owns the tape.
    if constexpr (!Native) if (!owner) return;
#endif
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
#if V7_TU == 4
    // XOR-8 and XOR-16 replicate all eight channels in each octet.
    // Each half-warp publishes two value planes and two derivative planes.
    const int j = ((lane&15)>>2)*plane*4+(lane&3);
    const float x = lane&8 ? der : val;
    if constexpr (!Pack) {
        // The same lane issues both stores, even when an odd tail repeats d0.
        if (lane < 16) {
            view.jet[j+4*(packed&65535)] = x;
            view.jet[j+4*(packed>>16)] = x;
            if (!g) view.jet[j+4*(plane-1)] = x;
        }
        return;
    }
    const ivec2 dst = view.jet_dst[view.row->grp_base+g];
    const int e = (unsigned(dst.x) >> (lane&16)) & 65535;
    if (e != 65535) view.jet[j+4*e] = x;
    if (!g && lane < 16) view.jet[j+4*(plane-1)] = x;
    if (dst.y) {
        const int count = view.jet_ovf[dst.y];
        #pragma nounroll
        for (int k = lane>>4; k < count; k += 2) {
            const int edge = view.jet_ovf[dst.y+1+k];
            view.jet[j+4*edge] = x;
        }
    }
#elif V7_TU >= 6
    if constexpr (Mode == B0Mode::A08) {
        if (lane < 16) {
            const int j = (lane>>2)*plane*4+(lane&3);
            const float x = lane&8 ? der : val;
            view.jet[j+4*d0] = x;
            view.jet[j+4*d1] = x;
            if (owner && !g) view.jet[j+4*(plane-1)] = x;
        }
        return;
    } else if constexpr (Mode == B0Mode::G06) {
        const int j = ((lane&15)>>2)*plane*4+(lane&3);
        const float x = lane&8 ? der : val;
        if (lane < 16) {
            view.jet[j+4*(packed&65535)] = x;
            view.jet[j+4*(packed>>16)] = x;
            if (!g) view.jet[j+4*(plane-1)] = x;
        }
        return;
    } else {
        const int j = ((lane&15)>>2)*plane*4+(lane&3);
        const float x = lane&8 ? der : val;
        const ivec2 dst = view.jet_dst[view.row->grp_base+g];
        const int e = (unsigned(dst.x) >> (lane&16)) & 65535;
        if (e != 65535) view.jet[j+4*e] = x;
        if (!g && lane < 16) view.jet[j+4*(plane-1)] = x;
        if (dst.y) {
            const int count = view.jet_ovf[dst.y];
            #pragma nounroll
            for (int k = lane>>4; k < count; k += 2) {
                const int edge = view.jet_ovf[dst.y+1+k];
                view.jet[j+4*edge] = x;
            }
        }
        return;
    }
#else
#if V7_TU == 5
    if constexpr (Native) {
        if (lane < 16) {
            const int j = (lane>>2)*plane*4+(lane&3);
            const float x = lane&8 ? der : val;
            view.jet[j+4*d0] = x;
            view.jet[j+4*d1] = x;
            if (!idx) view.jet[j+4*(plane-1)] = x;
        }
        return;
    }
#endif
    if (lane < 8) {
        int j = ((lane >> 2)*plane+g)*4+(lane&3);
        view.jet[j] = val;
        view.jet[j+8*plane] = der;
    }
#endif
}

// Mask the address as well as the result. A predicated-off lane may issue
// its load on mp_31. The selected row must belong to the current object.
DEV int bounded(int x, int count) {
    return static_cast<unsigned>(x) < static_cast<unsigned>(count) ? x : 0;
}

struct alignas(16) PairForward {
    alignas(16) float center[8], neighbor[8], hidden[48];
};

DEV void pair_forward(View view, const gfloat* w, int pair, int T, PairForward& s) {
    const int tid = threadIdx.x, c = tid&7, slice = (tid>>3)&3;
    const Offsets off = view.off;
    gfloat* pf = view.pf + pair*DPA4C_V7_PF_STRIDE;
#if V7_TU >= 6
    float emb = 0, shift_base = 0;
    if (tid < 192) {
        const int lane = tid&31;
        if (lane < 16) {
            const int type = lane < 8 ? pair/T : pair%T;
            emb = w[8*view.type_ids[type]+c];
        }
        shift_base = emb+__shfl_xor_sync(0xffffffffu,emb,8);
    }
#else
    if (tid < 8) {
        const gfloat* emb = w+off[TE];
        int a = pair/T, b = pair-a*T;
        s.center[c] = emb[view.type_ids[a]*8+c];
        s.neighbor[c] = emb[view.type_ids[b]*8+c];
    }
    __syncthreads_lm();
#endif
    // Six waves, eight hidden channels each, four input slices per lane group.
    if (tid < 192) {
        int h = bounded(tid>>5,6)*8+c;
        const gfloat* row = w+off[PW0]+h;
        float g = 0, v = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = 4*slice+j;
#if V7_TU >= 6
            float x = __shfl_sync(0xffffffffu,emb,k);
#else
            float x = slice < 2 ? s.center[k&7] : s.neighbor[k&7];
#endif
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
    __syncthreads_lm();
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
            float a = __musa_tanh_f(0.1f*scale), b = __musa_tanh_f(0.1f*shift);
            pf[GAMMA+c] = 1.0f+a;
#if V7_TU >= 6
            pf[SHIFT+c] = shift_base+b;
#else
            pf[SHIFT+c] = (s.center[c]+s.neighbor[c])+b;
#endif
            pf[DERIV+c] = 0.1f*(1.0f-a*a);
            pf[DERIV+8+c] = 0.1f*(1.0f-b*b);
        }
    }
}

union alignas(16) B0Work {
    PairForward pair;
    float basis[8][2][16];
};
static_assert(sizeof(B0Work) == 1024, "B0 LMS");

#if V7_TU >= 6
template<int T, bool ProdOnly, B0Mode Mode>
#elif V7_TU == 5
template<int T, bool ProdOnly = false, bool Native = false>
#else
template<int T, bool ProdOnly = false>
#endif
DEV void forward0(View view, int plane, int flags) {
    alignas(16) __shared__ B0Work scratch;
    const int bid = blockIdx.x;
    int tile = bid-T*T;
    if constexpr (!ProdOnly) if (flags & RAD_ONLY) tile = bid;
    if (tile < 0) pair_forward(view,view.p_src,bid,T,scratch.pair);
#if V7_TU >= 6
    else radial_forward<true,Mode>(view,tile,plane,scratch.basis);
#elif V7_TU == 5
    else radial_forward<T == 3,Native>(view,tile,plane,scratch.basis);
#else
    else radial_forward<T == 3>(view,tile,plane,scratch.basis);
#endif
}

// Vector offset within one 96x96 orientation. For a fixed n this is
// warp*32 + lane, including the padded columns of the W0 transpose.
template<int S>
DEV int warp_vector(int k, int col) {
    constexpr int W = 32/S;
    return ((k/S)*(3*S) + col/W)*32 + (k%S)*W + col%W;
}

// Three aligned vectors cover an entire S8 orientation.
struct Panel {
    fvec4 next_v[3];
#if V7_TU == 4
    bool grid64 = false;
#endif
    template<int S, int K = 24>
    DEV void load(const gvec4* weight, int slice, int col) {
        #pragma unroll
        for (int n = 0; n < K/S; ++n) {
#if V7_TU == 4
            // The persistent S8 path shares one vector index across all three loads.
            if (grid64) {
                next_v[n] = weight[warp_vector<S>(slice,col)+n*(3*S*32)];
                continue;
            }
#endif
            next_v[n] = weight[warp_vector<S>(n*S+slice,col)];
        }
    }
};

DEV float k4(const float* x, int k, fvec4 v, float t) {
    const fvec4 a = reinterpret_cast<const fvec4*>(x)[k^(k>>4)];
    return fmaf(a.w,v.w,fmaf(a.z,v.z,fmaf(a.y,v.y,fmaf(a.x,v.x,t))));
}

template<int S, int K, bool Ahead, bool Last = false, bool TrimW0T = false>
DEV float gemv(const float* x, const gvec4* weight, int slice, int col, float bias,
               Panel& panel, const gvec4* next) {
    static_assert((S == 4 && !Ahead && (K == 20 || K == 24)) ||
                  (S == 8 && (K == 16 || K == 24)), "fit width");
    float a = slice == 0 ? bias : 0.0f, b = 0;
    #pragma unroll
    for (int n = 0; n < K/S; ++n) {
        int k = n*S+slice;
        fvec4 v = Ahead ? panel.next_v[n] : weight[warp_vector<S>(k,col)];
        if (n & 1) b = k4(x,k,v,b);
        else a = k4(x,k,v,a);
    }
    if constexpr (Ahead && !Last) {
        if (!TrimW0T || (threadIdx.x >> 5) < 18) panel.load<S>(next,slice,col);
    }
    float r = a+b;
    if constexpr (S == 8) r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 16);
    return r;
}

struct alignas(16) Fit {
    // B1 and unplanned B3 use layers 0, 2, 1 for gz2, gz1, gz0.
    // Early B3 alternates 0, 1, 0 so layer 2 can hold the first tangent.
    union {
        alignas(16) float io[96];
        ReverseScratch rev;
    };
    union {
        alignas(16) float layer[3][96];
        Cartesian cart;
    };
    union {
        alignas(16) double head[24];     // B1 only
        alignas(16) float gred_cache[48]; // B3 only
    };
};
static_assert(sizeof(Fit) == 1728, "unchanged FIT scratch");

DEV void stage_gred(Fit& fit, const gfloat* gr) {
    const unsigned k = threadIdx.x-256;
    if (k < 40) fit.gred_cache[k] = gr[k];
}

template<bool Cache>
DEV auto mixed_gred(Fit& fit, gfloat* gr) {
    if constexpr (Cache) return fit.gred_cache;
    else return gr;
}

template<int S>
DEV void energy_head(View view, const Fit& s, int i, int ti) {
    const int lane = threadIdx.x&31;
    double e = sum_32_f64(lane < S*3 ? s.head[lane] : 0.0);
    if (!lane) view.atom_e[i] = (e + view.p_src[view.off[BIAS3]]) + view.bias[ti];
}

// Only the slice-zero lane for a column writes or consumes its saved operands.
struct alignas(16) B3Operands {
    alignas(16) float first[3][96], gap[4], gh0[3][96],tail[4],head_ge[96];
};

// Keep unused local planes out of the per-lane tape.
template<bool Enabled> struct LocalTape { using type = float[3]; };
template<> struct LocalTape<false> { struct type {}; };
template<bool Enabled> using Local3 = typename LocalTape<Enabled>::type;

// DH2 has no LMS consumer. The first and second forward fences retire
// io and layer 0. The same column owner consumes z2 before writing gz2.
DEV float& tangent_plane(Fit& s, int l, int col) {
    float* plane = !l ? s.layer[2] : l == 1 ? s.io : s.layer[0];
    return plane[fit_idx(col)];
}

template<bool MIX, int S, bool Early = false, bool FitLive = false>
DEV void fitting(View view, int i, int ti, Fit& s, RoWork& work, Panel& panel,
                 const B3Operands* saved = nullptr) {
    static_assert(!FitLive || (S == 8 && (!MIX || Early)), "live S8 operands");
    constexpr bool Ahead = S == 8 && (!MIX || Early);
    constexpr int WIDTH = 32/S;
    int tid = threadIdx.x, lane = tid&31;
    int col = (tid >> 5)*WIDTH + (lane & (WIDTH-1)), slice = lane/WIDTH;
    // DX0[62:70] and the padding are zero. Skip the third S8 panel only in B3.
    constexpr int stride = 96, K0 = MIX && S == 8 ? 16 : ((18+S-1)/S)*S;
    const Offsets off = view.off;
    const gfloat* w = view.p_src;
    const auto* packed = reinterpret_cast<const gvec4*>(w+3*DPA4C_V7_BANK_STRIDE);
    gfloat* planes = ATOM(FIT)+i*FIT_PLANES*96;
    constexpr int matrix = 96*96/4;
    if constexpr (Ahead && !MIX) panel.load<S>(packed,slice,col);
    Local3<MIX && !Early> z;
    Local3<!Early> first;
    Local3<!MIX> second;
    float head = 0, gh = 0;
    float v0 = 0, v1 = 0, gz2 = 0;
    if constexpr (!Early) {
        head = w[off[HEAD]+col];
        gh = MIX ? head*ATOM(GE_FIT)[0] : head;
    }
    if (tid < 70) planes[(MIX ? DX0 : X0)*stride+tid] = s.io[fit_idx(tid)];
    if constexpr (MIX && !Early) {
        if (tid < 64) work.g[tid] = ATOM(G_DESC)[i*70+tid]*view.invs[tid];
    }
    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        const auto* m = packed + 2*l*matrix;
        const auto* next = packed + (l == 2 ? 5 : 2*l+2)*matrix;
        float bias = MIX ? 0.0f : w[off[BIAS0+2*l]+col];
        float v = l ? gemv<S,24,Ahead>(s.layer[l-1], m, slice, col, bias, panel, next)
                    : gemv<S,K0,Ahead>(s.io, m, slice, col, bias, panel, next);
        if (slice == 0) {
            float y;
            if constexpr (Early) {
                if constexpr (FitLive) {
                    if (l == 0) v0 = v;
                    else if (l == 1) v1 = v;
                    else {
                        gh = saved->head_ge[col];
                        gz2 = fmaf(saved->gh0[2][col],v,gh*saved->first[2][col]);
                    }
                } else tangent_plane(s,l,col) = v;
                y = saved->first[l][col]*v;
            } else if constexpr (MIX) {
                z[l] = v;
                first[l] = planes[(Z0+l)*stride+col];
                y = first[l]*v;
            } else {
                silu_d012(v, y, first[l], second[l]);
                planes[(Z0+l)*stride+col] = first[l];
            }
            if (l) y += s.layer[l-1][fit_idx(col)];
            if (!Early || l != 2) s.layer[l][fit_idx(col)] = y;
            planes[((MIX ? DH0 : H0)+l)*stride+col] = y;
        }
        if (l != 2) __syncthreads_lm();
    }
    if constexpr (!MIX) {
        double e = slice == 0 ? static_cast<double>(s.layer[2][fit_idx(col)])*head : 0.0;
        if constexpr (FitLive) {
            // The first three partners of each live lane were positive zeros.
            e += 0.0;
            e += shfl_xor_f64(e, 2);
            e += shfl_xor_f64(e, 1);
        } else e = sum_32_f64(e);
        if (!lane) s.head[tid >> 5] = e;
    }
    #pragma unroll
    for (int l = 2; l >= 0; --l) {
        float* dz = s.layer[Early ? (l&1) : (l+1)%3];
        if (slice == 0) {
            float a;
            if constexpr (Early && FitLive) {
                a = l == 2 ? gz2 : fmaf(saved->gh0[l][col],l ? v1 : v0,gh*saved->first[l][col]);
            } else if constexpr (Early) {
                if (l == 2) gh = saved->head_ge[col];
                a = fmaf(saved->gh0[l][col], tangent_plane(s,l,col), gh*saved->first[l][col]);
            } else {
                a = gh*first[l];
                if constexpr (MIX)
                    a = fmaf(planes[(GH0+l)*stride+col], z[l], a);
                else
                    planes[(GH0+l)*stride+col] = gh*second[l];
            }
            dz[fit_idx(col)] = a;
            planes[((MIX ? TGZ0 : GZ0)+l)*stride+col] = a;
        }
        __syncthreads_lm();
        const auto* m = packed + (2*l+1)*96*96/4;
        if (l) {
            if (FitLive && l == 1)
                gh = gemv<S,24,Ahead,false,true>(dz, m, slice, col, gh, panel, m-2*matrix);
            else
                gh = gemv<S,24,Ahead>(dz, m, slice, col, gh, panel, m-2*matrix);
        } else if ((tid >> 5)*WIDTH < 70) {
            float gx = gemv<S,24,Ahead,true>(dz, m, slice, col, 0.0f, panel, nullptr);
            if (slice == 0 && col < 70) {
                if constexpr (!MIX) ATOM(G_DESC)[i*70+col] = gx;
                float scaled = gx*view.invs[col];
                if (col < 64) {
                    if constexpr (MIX) work.dg[col] = scaled;
                    else work.g[col] = scaled;
                }
                if constexpr (MIX) if (col >= 62) ATOM(PRO)[i*48+col-22] = scaled;
            }
        }
    }
    if (!MIX && S == 4 && tid < 32) energy_head<S>(view,s,i,ti);
    __syncthreads_lm();
}

#if V7_TU == 6 || V7_TU == 8
// Certified 0-ULP Wave-5B Dual-Panel GEMV Pipeline (preloads W0 & W2, prefetches W4,W5,W3,W1 into retired slots).
template<bool MIX, int S, bool Early = false, bool FitLive = false>
DEV void fitting_deep(View view, int i, int ti, Fit& s, RoWork& work, Panel& panel,
                      const B3Operands* saved = nullptr) {
    static_assert(S == 8 && MIX == Early, "A08 dual-panel S8");
    static_assert(!FitLive || (S == 8 && (!MIX || Early)), "live S8 operands");
    (void)ti;
    constexpr bool Ahead = true;
    constexpr int WIDTH = 32/S;
    const int tid = threadIdx.x, lane = tid&31;
    const int col = (tid >> 5)*WIDTH + (lane & (WIDTH-1)), slice = lane/WIDTH;
    constexpr int stride = 96, K0 = MIX ? 16 : 24;
    const Offsets off = view.off;
    const gfloat* w = view.p_src;
    const auto* packed = reinterpret_cast<const gvec4*>(w+3*DPA4C_V7_BANK_STRIDE);
    gfloat* planes = ATOM(FIT)+i*FIT_PLANES*96;
    constexpr int matrix = 96*96/4;
    Panel odd;
    odd.load<8>(packed+2*matrix, slice, col);
    if constexpr (!MIX) panel.load<8>(packed, slice, col);
    Local3<MIX && !Early> z;
    Local3<!Early> first;
    Local3<!MIX> second;
    float head = 0, gh = 0;
    float v0 = 0, v1 = 0, gz2 = 0;
    (void)v0; (void)v1; (void)gz2; (void)saved;
    if constexpr (!Early) {
        head = w[off[HEAD]+col];
        gh = MIX ? head*ATOM(GE_FIT)[0] : head;
    }
    if (tid < 70) planes[(MIX ? DX0 : X0)*stride+tid] = s.io[fit_idx(tid)];
    if constexpr (MIX && !Early) {
        if (tid < 64) work.g[tid] = ATOM(G_DESC)[i*70+tid]*view.invs[tid];
    }
    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        const auto* m = packed + 2*l*matrix;
        const float bias = MIX ? 0.0f : w[off[BIAS0+2*l]+col];
        const float v = l == 0 ? gemv<8,K0,Ahead>(s.io, m, slice, col, bias, panel, packed+4*matrix) :
                        l == 1 ? gemv<8,24,Ahead>(s.layer[0], m, slice, col, bias, odd, packed+5*matrix) :
                                 gemv<8,24,Ahead>(s.layer[1], m, slice, col, bias, panel, packed+3*matrix);
        if (slice == 0) {
            float y;
            if constexpr (Early) {
                if constexpr (FitLive) {
                    if (l == 0) v0 = v;
                    else if (l == 1) v1 = v;
                    else {
                        gh = saved->head_ge[col];
                        gz2 = fmaf(saved->gh0[2][col], v, gh*saved->first[2][col]);
                    }
                } else tangent_plane(s, l, col) = v;
                y = saved->first[l][col]*v;
            } else if constexpr (MIX) {
                z[l] = v;
                first[l] = planes[(Z0+l)*stride+col];
                y = first[l]*v;
            } else {
                silu_d012(v, y, first[l], second[l]);
                planes[(Z0+l)*stride+col] = first[l];
            }
            if (l) y += s.layer[l-1][fit_idx(col)];
            if (!Early || l != 2) s.layer[l][fit_idx(col)] = y;
            planes[((MIX ? DH0 : H0)+l)*stride+col] = y;
        }
        if (l != 2) __syncthreads_lm();
    }
    if constexpr (!MIX) {
        double e = slice == 0 ? static_cast<double>(s.layer[2][fit_idx(col)])*head : 0.0;
        if constexpr (FitLive) {
            e += 0.0;
            e += shfl_xor_f64(e, 2);
            e += shfl_xor_f64(e, 1);
        } else e = sum_32_f64(e);
        if (!lane) s.head[tid >> 5] = e;
    }
    #pragma unroll
    for (int l = 2; l >= 0; --l) {
        float* dz = s.layer[Early ? (l&1) : (l+1)%3];
        if (slice == 0) {
            float a;
            if constexpr (Early && FitLive) {
                a = l == 2 ? gz2 : fmaf(saved->gh0[l][col], l ? v1 : v0, gh*saved->first[l][col]);
            } else if constexpr (Early) {
                if (l == 2) gh = saved->head_ge[col];
                a = fmaf(saved->gh0[l][col], tangent_plane(s, l, col), gh*saved->first[l][col]);
            } else {
                a = gh*first[l];
                if constexpr (MIX) a = fmaf(planes[(GH0+l)*stride+col], z[l], a);
                else planes[(GH0+l)*stride+col] = gh*second[l];
            }
            dz[fit_idx(col)] = a;
            planes[((MIX ? TGZ0 : GZ0)+l)*stride+col] = a;
        }
        __syncthreads_lm();
        const auto* m = packed + (2*l+1)*matrix;
        if (l) {
            if (l == 2) gh = gemv<8,24,true,false,true>(dz, m, slice, col, gh, odd, packed+matrix);
            else gh = gemv<8,24,true,true>(dz, m, slice, col, gh, panel, nullptr);
        } else if ((tid >> 5) < 18) {
            const float gx = gemv<8,24,true,true>(dz, m, slice, col, 0.0f, odd, nullptr);
            if (slice == 0 && col < 70) {
                if constexpr (!MIX) ATOM(G_DESC)[i*70+col] = gx;
                const float scaled = gx*view.invs[col];
                if (col < 64) {
                    if constexpr (MIX) work.dg[col] = scaled;
                    else work.g[col] = scaled;
                }
                if constexpr (MIX) if (col >= 62) ATOM(PRO)[i*48+col-22] = scaled;
            }
        }
    }
    __syncthreads_lm();
}
#endif

DEV void load_alignment(View view, const gfloat* w, Alignment& rp, unsigned tid = threadIdx.x) {
    if (tid < 16) {
        float eye = (tid%5 == 0) ? 1.0f : 0.0f;
        rp.at1[tid%4][tid/4] = rp.a1[tid/4][tid%4] = w[view.off[WA1]+tid]+eye;
        rp.at2[tid%4][tid/4] = rp.a2[tid/4][tid%4] = w[view.off[WA2]+tid]+eye;
    }
    if (tid < 8) rp.wt[tid%2][tid/2] = rp.wp[tid/2][tid%2] = w[view.off[WP2]+tid];
    if (tid < 4) {
        const unsigned row = tid;
        rp.wp[row][2] = 0.0f;
        rp.wp[row][3] = 0.0f;
    }
}

struct alignas(16) Primal {
    alignas(16) float sums[3][40], m[40], gred[48];
};

// Each half-warp reads one 16-edge tile. A lane still visits 32*j+lane
// and both halves reconverge for the original full-warp reduction.
template<int H, int C>
#if V7_TU == 4 || V7_TU >= 6
DEV void edge_tile(View view, int tile, int plane, int grp, int l0, int c0,
                   float (&a)[H][C]) {
    const int sub = threadIdx.x & 15;
#else
DEV void edge_tile(View view, int tile, int plane, int l0, int c0,
                   float (&a)[H][C]) {
    const int sub = threadIdx.x & 15;
    const int grp = view.tile_grp[tile*16+sub];
#endif
    const gvec4* jet = reinterpret_cast<const gvec4*>(view.jet);
    fvec4 low = jet[(c0 >> 2)*plane+grp];
    fvec4 high = {};
    if constexpr (C == 8) high = jet[plane+grp];
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        float u = view.c_tile[(tile*9+l0+h)*16+sub];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            a[h][c] = fmaf(u,low[c],a[h][c]);
            if constexpr (C == 8) a[h][c+4] = fmaf(u,high[c],a[h][c+4]);
        }
    }
}

template<int H, int C>
DEV void warp_moments(View view, int lo, int count, int plane,
#if V7_TU == 4 || V7_TU >= 6
                      int l0, int c0, float* sums, int begin, int end) {
#else
                      int l0, int c0, float* sums) {
#endif
    const int lane = threadIdx.x & 31;
    const int half_id = lane >> 4;
    float a[H][C] = {};
    #pragma nounroll
#if V7_TU == 4 || V7_TU >= 6
    for (int j = half_id; j < count; j += 2) {
        // C_TILE has per-species padding. JET_EDGE reserves its last slot for radius zero.
        const int e = begin+16*j+(lane&15);
        edge_tile(view,lo+j,plane,e < end ? e : plane-1,l0,c0,a);
    }
#else
    for (int j = half_id; j < count; j += 2) edge_tile(view,lo+j,plane,l0,c0,a);
#endif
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
        if (lane == h) {
            int l = l0+h, k = l ? 4+4*l : c0;
            #pragma unroll
            for (int c = 0; c < C; ++c) sums[k+c] = a[h][c];
        }
    }
}

// Warps 0, 1, 2 own vector, tensor and scalar rows respectively, including
// dd[1] in warp 0 and dd[0] in warp 2. Readout uses the same mapping up to
// its first CTA fence, so only a warp fence is needed after normalization.
DEV int moment_index(int tid) {
    if (tid < 12) return tid+8;
    if (tid >= 32 && tid < 52) return tid-12;
    if (tid >= 64 && tid < 72) return tid-64;
    return 40;
}

// Two warps fetch all four ordered pairs, independent of the center type.
// Warp 22 publishes CS[18] and div[2]. Warp 23 owns alignment in first().
constexpr int PacketCS = 64, PacketDiv = PacketCS+18;
static_assert(PacketDiv+2 == 84 && 84*sizeof(float) <= sizeof(Fit::layer[2]), "B1 packet");

DEV float pair_word(View view, int q) {
    return view.pf[(q>>4)*DPA4C_V7_PF_STRIDE+(q&15)];
}

DEV void preload_b1(View view, int i, float* packet) {
    const unsigned q = threadIdx.x-640u;
    if (q < 64) packet[q] = pair_word(view,q);
    else if (q < PacketDiv) packet[q] = view.cs[i*18+(q-PacketCS)];
    else if (q < PacketDiv+2) packet[q] = view.div[i*2+(q-PacketDiv)];
}

// AS1 and LMS specializations share the same FP32 expression and order.
template<int Stride, class P, class Coeff, class Div>
DEV void normalize_b1(int k, int T, int ti, Primal& m, const P* pf,
                      const Coeff* cs, const Div* div) {
    const int l = harmonic(k), c = channel(k);
    float v = 0;
    #pragma unroll 3
    for (int j = 0; j < T; ++j) {
        const P* pair = pf+(ti*T+j)*Stride;
        v += pair[c]*m.sums[j][k] + pair[8+c]*cs[j*9+l];
    }
    m.m[k] = v/div[k >= 8];
}

#if V7_TU == 5
// One packed count and C_TILE offset per species. JET addressing needs neither
// a CSR start nor a radius lookup. The second half-warp still participates in XOR 16.
DEV void native_moment(View view, int i, int t, int g, int plane, float* sums) {
    const int lane = threadIdx.x&31, sub = lane&15;
    const int word = view.tile_grp[2*(view.row->type_off+i)+t];
    const int degree = word&127, tile = word>>7;
    const int base = (2*i+t)*64;
    const int h = g < 2 ? 0 : g-1;
    const gvec4* jet = reinterpret_cast<const gvec4*>(view.jet)+(g == 1 ? plane : 0);
    fvec4 a = {};
    #pragma nounroll
    for (int j = lane>>4; j*16 < degree; j += 2) {
        const int ordinal = 16*j+sub;
        const fvec4 r = jet[ordinal < degree ? base+ordinal : plane-1];
        const float u = view.c_tile[(9*(tile+j)+h)*16+sub];
        #pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = fmaf(u,r[k],a[k]);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = sum_32(a[k]);
    if (!lane) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) sums[4*g+k] = a[k];
    }
}

template<int S, bool T2B1Split, int Plan, bool Oct8, bool Preload, bool Native = false>
#else
template<int S, bool T2B1Split, int Plan, bool Oct8, bool Preload>
#endif
DEV void b1_moments(View view, int i, int T, int plane, int ti, Primal& m, float* packet) {
    static_assert(!Preload || (T2B1Split && S == 8), "binary S8 only");
    if constexpr (Preload) preload_b1(view,i,packet);
    // Split entries are selected by the host only for T=2. Each channel
    // keeps its original 32-lane neighbor stripe and 16,8,4,2,1 XOR tree.
    constexpr int Warps = T2B1Split ? (S == 8 ? 10 : 6) : S;
    const int tid = threadIdx.x, warp = tid/32, t = warp/Warps, g = warp%Warps;
#if V7_TU == 5
    if constexpr (Native) {
        static_assert(S == 8 && T2B1Split && Plan == 64, "binary MOM");
        if (t < 2) native_moment(view,i,t,g,plane,m.sums[t]);
    } else
#endif
    if (t < T) {
        int lo, count;
        if constexpr (Plan) {
            const auto* ptr = center<Plan>(view,i)->tile;
            lo = ptr[t]; count = int(ptr[t+1])-lo;
        } else {
            // The octet entry has already selected this folded CenterPlan.
            const gint32* ptr = (Oct8 ? view.rec+4 : view.tile_ptr+i*(T+1))+t;
            lo = ptr[0]; count = ptr[1]-lo;
        }
#if V7_TU == 4 || V7_TU >= 6
        static_assert(S == 8 && (Oct8 || Plan == 32), "direct JET requires a center plan");
        int begin, end;
        if constexpr (Plan) {
            const auto* row = center<Plan>(view,i)->row;
            begin = row[t]; end = row[t+1];
        } else {
            begin = view.rec[t]; end = view.rec[t+1];
        }
#endif
        float* sums = m.sums[t];
#if V7_TU == 4 || V7_TU >= 6
        if (T2B1Split || g < 6)
            warp_moments<1,4>(view,lo,count,plane,g < 2 ? 0 : g-1,g == 1 ? 4 : 0,sums,begin,end);
        else
            warp_moments<2,4>(view,lo,count,plane,2*g-7,0,sums,begin,end);
#else
        if constexpr (T2B1Split) {
            if constexpr (S == 8) {
                warp_moments<1,4>(view,lo,count,plane,g < 2 ? 0 : g-1,g == 1 ? 4 : 0,sums);
            } else {
                if (g < 2) warp_moments<1,4>(view,lo,count,plane,0,4*g,sums);
                else warp_moments<2,4>(view,lo,count,plane,2*g-3,0,sums);
            }
        } else if constexpr (S == 4) {
            if (!g) warp_moments<1,8>(view,lo,count,plane,0,0,sums);
            else if (g == 1) warp_moments<2,4>(view,lo,count,plane,1,0,sums);
            else warp_moments<3,4>(view,lo,count,plane,3*g-3,0,sums);
        } else {
            if (g < 6) warp_moments<1,4>(view,lo,count,plane,g < 2 ? 0 : g-1,g == 1 ? 4 : 0,sums);
            else warp_moments<2,4>(view,lo,count,plane,2*g-7,0,sums);
        }
#endif
    }
    __syncthreads_lm();
    int z = tid-96;
    if (unsigned(z) < unsigned(T*40)) ATOM(Z)[i*T*40+z] = m.sums[z/40][z%40];
    int k = moment_index(tid);
    if (k < 40) {
        if constexpr (Preload)
            normalize_b1<16>(k,2,ti,m,packet,packet+PacketCS,packet+PacketDiv);
        else
            normalize_b1<DPA4C_V7_PF_STRIDE>(k,T,ti,m,view.pf,view.cs+i*T*9,view.div+i*2);
    }
    __syncwarp(0xffffffffu);
}

DEV float dot3(const gfloat* a, float x, float y, float z) {
    return fmaf(a[2], z, fmaf(a[0], x, a[1]*y));
}

struct alignas(16) Moments {
    alignas(16) float sums[3][52];
    alignas(16) float m[40], dm[40], tg[40], dd[2];
    float ge, pad;
};

struct alignas(16) PostEdge {
    Fit fit;
    RoF3Persist rp;
    RoWork work;
};

// normalize_moments retires the staged edges before any writes to post.
template<bool Early> struct Post : PostEdge {};
template<> struct Post<true> : PostEdge { B3Operands saved; };
template<int Cap, bool Early = false> union alignas(16) Workspace {
    float edge[Cap][36];
    Post<Early> post;
};
constexpr int Persistent = sizeof(Alignment)+sizeof(Moments);
static_assert(Persistent == 1472 && sizeof(PostEdge) == 3568, "B3 scratch");
static_assert(Persistent + sizeof(Workspace<32>) == 6080, "B3 cap32");
static_assert(Persistent + sizeof(Workspace<64>) == 10688, "B3 cap64");
static_assert(Persistent + sizeof(Workspace<96>) == 15296, "B3 cap96");
static_assert(Persistent + sizeof(Workspace<32,true>) == 7760, "early cap32");
static_assert(Persistent + sizeof(Workspace<64,true>) == 10688, "early cap64");
static_assert(Persistent + sizeof(Workspace<96,true>) == 15296, "early cap96");

// Unit-vector geometry. The fourth word is metadata, never a float operand.
constexpr float SQ3 = 1.7320508075688772f;
DEV unsigned metadata(fvec4 e) {
    // Materialize the scalar before bit-casting an ext_vector_type component.
    const float word = e.w;
    return __builtin_bit_cast(unsigned,word);
}

DEV float project(fvec4 e, float dx, float dy, float dz) {
    return fmaf(e.z,dz,fmaf(e.y,dy,e.x*dx));
}

// B and its directional derivative with respect to u. The quadratic trace
// uses the actual FP32 norm, including on short bonds.
DEV float angular(int l, fvec4 e, float dx, float dy, float dz, float& db) {
    const float x = e.x, y = e.y, z = e.z;
    if (l <= 3) {
        db = l == 1 ? dx : l == 2 ? dy : dz;
        return l == 1 ? x : l == 2 ? y : z;
    }
    if (l == 6) {
        db = fmaf(2*z,dz,fmaf(-y,dy,-x*dx));
        return 0.5f*(3*z*z-(x*x+y*y+z*z));
    }
    if (l == 8) {
        db = SQ3*fmaf(x,dx,-y*dy);
        return (0.5f*SQ3)*(x*x-y*y);
    }
    const float a = l == 5 ? y : x, b = l == 4 ? y : z;
    db = SQ3*fmaf(a,l == 4 ? dy : dz,b*(l == 5 ? dy : dx));
    return SQ3*a*b;
}

DEV float tangent(int l, fvec4 e, fvec4 env, float dx, float dy, float dz,
                  float su, float& dk, float& dp) {
    float db;
    const float b = angular(l,e,dx,dy,dz,db), a2 = env.x*env.x;
    const float radial = env.w - (l <= 3 ? env.z : 2*env.z);
    dk = fmaf(env.z,db,(radial*su)*b);
    dp = (a2*su)*b;
    return a2*b;
}

// One octet per raw image. Rows and edge indices are absolute, group
// numbers and jet indices are frame-local. The 36-float tile is unchanged.
template<int Cap>
DEV void stage_edge_raw(View view, int i, int plane, int lo, int tid, float (&edge)[Cap][36]) {
    const int b = tid >> 3, c = tid & 7;
    const fvec4 u = reinterpret_cast<const gvec4*>(view.ev_f)[lo+b];
    const unsigned meta = metadata(u);
    const int j = meta & 255, group = meta >> 10;
    const fvec4 env = reinterpret_cast<const gvec4*>(view.env_f)[view.row->grp_base+group];
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    if (j != i) {
        const gfloat* qi = ATOM(Q)+3*i;
        const gfloat* qj = ATOM(Q)+3*j;
        dx = qi[0]-qj[0]; dy = qi[1]-qj[1]; dz = qi[2]-qj[2];
    }
    const float su = project(u,dx,dy,dz);
    float dk, dp;
    tangent(c+1,u,env,dx,dy,dz,su,dk,dp);
    float* row = edge[b];
    row[1+c] = dk;
    row[10+c] = dp;
    if (!c) {
        const float k0 = env.y*su;
        row[0] = k0;
        row[9] = env.x*su;
        row[18] = (2.0f*env.x)*k0;
        row[19] = (4.0f*(env.x*env.x)*env.x)*k0;
    }
#if V7_TU == 4
    const int slot = lo+b-view.u_rows[0];
    const int idx = ((c >> 2)*plane+slot)*4+(c&3);
#else
    const int idx = ((c >> 2)*plane+group)*4+(c&3);
#endif
    row[20+c] = view.jet[idx];
    row[28+c] = view.jet[idx+8*plane];
}

template<int Cap, bool Planned>
DEV void stage_edge(View view, int i, int base, int plane, int start, int tid, float (*edge)[36]) {
    int b = tid/8, c = tid&7, e = start+b, j, group;
    if constexpr (Planned) {
        const auto& packed_edge = center<Cap>(view,i)->edge[b];
        uint32_t packed = packed_edge.j_type_group;
#if V7_TU == 4
        j = packed&255; group = e;
#else
        j = packed&255; group = packed>>10;
        e = packed_edge.edge_twin&65535;
#endif
    } else {
        const gint32* r = view.rec+(base+e)*REC_WORDS;
        j = r[NEIGHBOR]; group = r[REC_GRP];
    }
    float* row = edge[b];
    const gfloat* q = ATOM(Q)+3*i;
    const gfloat* v = ATOM(Q)+3*j;
    float dx = q[0]-v[0], dy = q[1]-v[1], dz = q[2]-v[2];
    const gfloat* kp = view.kp+(base+e)*60;
    row[c] = dot3(kp+3*c, dx, dy, dz);
    row[9+c] = dot3(kp+27+3*c, dx, dy, dz);
    if (!c) {
        row[8] = dot3(kp+24, dx, dy, dz);
        row[17] = dot3(kp+51, dx, dy, dz);
    }
    if (c < 2) row[18+c] = dot3(kp+54+3*c, dx, dy, dz);
    const int idx = ((c >> 2)*plane+group)*4+(c&3);
    row[20+c] = view.jet[idx];
    row[28+c] = view.jet[idx+8*plane];
}

// Each octet contracts a channel across eight independent edge stripes.
// For T=1 or 3, warps 6 and 7 take the last two harmonics as a second accumulator pair.
template<int Cap, bool Split, bool RawEdge>
DEV void stripe_moments(View view, int i, int T, int plane, Moments& m, float (&edge)[Cap][36]) {
    constexpr int Warps = Split ? 10 : 8;
    const int tid = threadIdx.x, warp = tid >> 5;
    const gint32* rows;
    if constexpr (RawEdge) rows = view.u_rows+i*T;
    else rows = reinterpret_cast<const gint32*>(center<Cap>(view,i)->row);
    const int lo = rows[0];
    if (tid < (rows[T]-lo)*8) {
        if constexpr (RawEdge) stage_edge_raw<Cap>(view,i,plane,lo,tid,edge);
        else stage_edge<Cap,true>(view,i,view.row->rec_base,plane,lo,tid,edge);
    }
    __syncthreads_lm();
    if (warp >= T*Warps) return;
    const int t = warp/Warps, w = warp%Warps, q = (tid >> 3)&3, part = tid&7;
    const int c = w == 1 ? 4+q : q, h = w < 2 ? 0 : w-1;
    const int extra = 4*w+q;
    const int first = rows[t]-lo+part, end = rows[t+1]-lo;
    float a = 0, b = 0, a2 = 0, b2 = 0, aux = 0;
    #pragma unroll 2
    for (int e = first; e < end; e += 8) {
        const float* x = edge[e];
        const float r = x[20+c], dr = x[28+c];
        a = fmaf(x[h],r,a);
        b = fmaf(x[9+h],dr,b);
        if (!Split && w >= 6) {
            a2 = fmaf(x[h+2],r,a2);
            b2 = fmaf(x[11+h],dr,b2);
        }
        if (extra < 11) aux += x[extra < 9 ? extra : extra+9];
    }
    const float z = sum_8(a+b);
    if (!part) m.sums[t][4*w+q] = z;
    if (!Split && w >= 6) {
        const float second = sum_8(a2+b2);
        if (!part) m.sums[t][4*w+q+8] = second;
    }
    if (w < 3) {
        const float coeff = sum_8(aux);
        if (!part && extra < 11) m.sums[t][40+extra] = coeff;
    }
}

// A planned center fits in one staging round. The CSR fallback keeps
// logical 128-edge stripes intact across smaller physical tiles.
template<int S, int Cap, bool T2Split, bool Planned>
DEV void b3_moments(View view, int i, int T, int plane, Moments& m, float (&edge)[Cap][36]) {
    static_assert(!Planned || Cap*8 <= S*96, "one staging round");
    const int tid = threadIdx.x, base = view.row->rec_base;
    const gint32* rows;
    if constexpr (Planned) rows = reinterpret_cast<const gint32*>(center<Cap>(view,i)->row);
    else rows = view.rows+i*T;
    const int lo = rows[0], hi = rows[T];
    constexpr int L = S/2;
    constexpr int Primary = 80*2*L;
    static_assert(32%(2*L) == 0 && Primary%32 == 0 && 182*L <= 96*S, "warp-local partners");
    const int part = tid&(L-1);
    // Pack all 80 pairs first. A 91*L type stride would break XOR pairing.
    const bool paired = T2Split && tid < Primary;
    const int slot = paired ? tid/(2*L) : (tid-Primary)/L;
    const int width = paired ? 40 : 11;
    const int t = T2Split ? int(slot >= width) : tid/(64*L);
    const int k = T2Split ? (paired ? 0 : 40)+slot-t*width : (tid/L)&63;
    const bool second = paired && (tid & L);
    const bool live = T2Split ? tid < 182*L : t < T && k < 51;
    const int u = T2Split || t < T ? t : 0;
    float sum = 0, even = 0, odd = 0;
    // Keep both FMA chains live across physical passes. Only a logical
    // 128-edge boundary can restart a stripe or round the pair sum.
    #pragma nounroll
    for (int start = lo; start < hi;) {
        const int tile = Planned ? lo : lo+((start-lo)/128)*128;
        const int stop = Planned || hi < tile+128 ? hi : tile+128;
        const int count = Planned || stop-start < Cap ? stop-start : Cap;
        if constexpr (Planned) {
            if (tid < count*8) stage_edge<Cap,true>(view,i,base,plane,start,tid,edge);
        } else {
            #pragma nounroll
            for (int x = tid; x < count*8; x += S*96)
                stage_edge<Cap,false>(view,i,base,plane,start,x,edge);
        }
        __syncthreads_lm();
        if (live) {
            int l = k < 40 ? harmonic(k) : (k < 49 ? k-40 : k-31);
            int c = channel(k);
            int beg = rows[u]-start+part, end = rows[u+1]-start;
            if constexpr (!Planned) {
                if (rows[u] < tile) beg = tile-start+part;
                if (beg < 0) beg &= L-1;
                if (end > count) end = count;
            }
            if constexpr (T2Split) {
                if (paired) {
                    const int x = l+(second ? 9 : 0), y = c+(second ? 28 : 20);
                    #pragma unroll 2
                    for (int b = beg; b < end; b += L)
                        even = fmaf(edge[b][x], edge[b][y], even);
                } else {
                    #pragma unroll 2
                    for (int b = beg; b < end; b += L) even += edge[b][l];
                }
            } else {
                #pragma unroll 2
                for (int b = beg; b < end; b += L) {
                    if (k < 40) {
                        even = fmaf(edge[b][l], edge[b][20+c], even);
                        odd = fmaf(edge[b][9+l], edge[b][28+c], odd);
                    } else even += edge[b][l];
                }
            }
        }
        start += count;
        if (Planned || start == stop) {
            // paired is warp-uniform. Role zero adds dC*R first, then L*R'.
            if constexpr (T2Split)
                if (paired) odd = __shfl_xor_sync(0xffffffffu, even, L);
            sum += even+odd;
            even = odd = 0;
        }
        if constexpr (Planned) break;
        if (start < hi) __syncthreads_lm();
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if constexpr (L == 4) sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    // Separate lanes own k=49 and k=50. Never combine them into an unaligned U64 store.
    if (live && !second && !part) m.sums[t][k] = sum;
}

// The inactive third row and the pre-reverse TG plane are disjoint
// from both live contraction rows. Readout fences retire all PF readers.
#if V7_TU >= 5
// Retain the four gamma octets before reverse overwrites the temporary TG plane.
DEV void preload_b3(View view, int i, Moments& m, float* gamma) {
    const unsigned q = threadIdx.x-640u;
    if (q < 64) {
        const float value = pair_word(view,q);
        if (q < 32) m.sums[2][q] = value;
        else m.tg[q-32] = value;
        if (!(q&8)) gamma[8*(q>>4)+(q&7)] = value;
    } else if (q < 66) m.sums[2][q-32] = view.div[i*2+(q-64)];
}
#else
DEV void preload_b3(View view, int i, Moments& m) {
    const unsigned q = threadIdx.x-640u;
    if (q < 32) m.sums[2][q] = pair_word(view,q);
    else if (q < 64) m.tg[q-32] = pair_word(view,q);
    else if (q < 66) m.sums[2][q-32] = view.div[i*2+(q-64)];
}
#endif

template<int Stride, class P, class Div>
DEV void normalize_b3(int idx, int T, Moments& m, const P* pf, const Div* div) {
    int l = harmonic(idx), c = channel(idx), h = idx >= 8;
    float v = 0, d = 0;
    #pragma unroll 3
    for (int j = 0; j < T; ++j) {
        const P* pair = pf+j*Stride;
        v += pair[c]*m.sums[j][idx] + pair[8+c]*m.sums[j][40+l];
        d += m.sums[j][49+h];
    }
    d *= 0.5f/div[h];
    if (idx == 0 || idx == 8) m.dd[h] = d;
    m.dm[idx] = (v - m.m[idx]*d)/div[h];
}

template<bool Early, bool Preload>
#if V7_TU >= 5
DEV void normalize_moments(View view, int i, int T, int ti, Moments& m, float* gamma) {
    preload_b3(view,i,m,gamma);
#else
DEV void normalize_moments(View view, int i, int T, int ti, Moments& m) {
    if constexpr (Preload) preload_b3(view,i,m);
#endif
    __syncthreads_lm(); // Publish m.sums and retire every edge reader.
    const int idx = moment_index(threadIdx.x);
    if (idx < 40) {
        if constexpr (!Early) m.m[idx] = ATOM(MOM)[i*40+idx];
        if constexpr (Preload)
            normalize_b3<16>(idx,2,m,ti ? m.tg : m.sums[2],m.sums[2]+32);
        else
            normalize_b3<DPA4C_V7_PF_STRIDE>(idx,T,m,view.pf+ti*T*DPA4C_V7_PF_STRIDE,view.div+i*2);
    }
    __syncwarp(0xffffffffu);
}

// Lane = 4*(l-1)+c. The eight angular harmonics share four channels.
DEV float sum_angular(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 16);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    return x;
}

#if V7_TU >= 4
// W9 published scalar TG at the phase-A fence. Keep only these six FP32
// values across the angular fence, disjoint from the endpoint warps.
struct EarlySlots {
    float z, cs, dg, db, dg0, db0;

    template<class G>
    DEV void issue(View view, int row, int t, const Moments& m, const G* gr) {
        #pragma clang fp contract(off)
        const int lane = threadIdx.x&31, l = 1+(lane>>2), k = 8+lane;
        const gfloat* saved = ATOM(Z)+40*row;
        const gfloat* coeff = view.cs+9*row;
        z = saved[k];
        cs = coeff[l];
        const float g = gr[lane];
        dg = g*m.sums[t][k];
        db = g*m.sums[t][40+l];
        if (lane < 8) {
            const int c = lane&7;
            const float tg0 = m.tg[c], g0 = gr[32+c];
            dg0 = fmaf(tg0, saved[c], g0*m.sums[t][c]);
            db0 = fmaf(tg0, coeff[0], g0*m.sums[t][40]);
        }
    }

#if V7_TU == 4 || V7_TU == 7 || V7_TU == 9 || V7_TU == 10
    DEV void emit(gfloat* out, const float* tg) const {
        emit_angular(out,tg[8+(threadIdx.x&31)]);
    }

    DEV void emit_angular(gfloat* out, float a) const {
        const int lane = threadIdx.x&31;
#else
    DEV void emit(gfloat* out, const float* tg) const {
        const int lane = threadIdx.x&31;
        const float a = tg[8+lane];
#endif
        const float x = sum_angular(fmaf(a,z,dg));
        const float y = sum_angular(fmaf(a,cs,db));
        if (lane < 8) {
            out[lane] = lane < 4 ? x+dg0 : dg0;
            out[lane+8] = lane < 4 ? y+db0 : db0;
        }
    }

};
#endif

#if V7_TU == 4
// Phase A published dgv, dgram, dgp, cubic and dtensor. None of those
// overlaps the g_lms/dg_lms rows W0/W1 now use privately for WA.
template<int Types, class G>
DEV void reverse_nofence(View view, int i, const Alignment& a, PostEdge& s,
                          Moments& m, const G* gr, float inv1) {
    const int warp = threadIdx.x>>5, lane = threadIdx.x&31;
    if (warp < 3)
        return reverse_mixed<false>(a,s.rp,s.work,s.fit.rev,s.fit.cart,m.m,m.dm,gr,
                                    0.0f,0.0f,nullptr,ATOM(PRO)+48*i);

    const unsigned t = warp-19u;
    if (t >= Types) return;
    const int row = i*Types+t;
    EarlySlots partial;
    partial.issue(view,row,t,m,gr);
    float unused, dg;
    angular_grad<true>(a,s.work,s.fit.rev,s.fit.cart,lane,unused,dg);
    // Same four multiply-adds as alignment_transpose, in column order.
    const float* weights = lane < 12 ? a.a1[lane&3] : a.a2[lane&3];
    float dgm = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        dgm += __shfl_sync(0xffffffffu,dg,(lane&28)+j)*weights[j];
    const float tg = (dgm-gr[lane]*m.dd[1])*inv1;
    if (!t) {
        if (lane < 8) ATOM(TG)[40*i+lane] = m.tg[lane];
        ATOM(TG)[40*i+8+lane] = tg;
    }
    partial.emit_angular(ATOM(PPF)+16*row,tg);
}
#endif

template<class G>
DEV void emit_slots(View view, int i, int T, const Moments& m, const G* gr) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 40) ATOM(TG)[i*40+tid] = m.tg[tid];
    if (warp < T) {
        const int l = 1+(lane >> 2), k = 8+lane, atom = i;
        const float g = gr[lane], tg = m.tg[k];
        const int t = bounded(warp,T);
        const gfloat* saved = ATOM(Z)+(i*T+t)*40;
        const gfloat* cs = view.cs+(atom*T+t)*9;
        float dg = sum_angular(fmaf(tg, saved[k], g*m.sums[t][k]));
        float db = sum_angular(fmaf(tg, cs[l], g*m.sums[t][40+l]));
        if (lane < 8) {
            float tg0 = m.tg[lane], g0 = gr[32+lane];
            float dg0 = fmaf(tg0, saved[lane], g0*m.sums[t][lane]);
            float db0 = fmaf(tg0, cs[0], g0*m.sums[t][40]);
            gfloat* out = ATOM(PPF)+(i*T+t)*16;
            out[lane] = lane < 4 ? dg+dg0 : dg0;
            out[lane+8] = lane < 4 ? db+db0 : db0;
        }
    }
}

template<bool PostFence, class G>
DEV void emit_mixed(View view, int i, int T, const Moments& m, const Cartesian& cart, const G* gr) {
    // STOP_REV intentionally omits the deferred WA work in PostFence variants.
    if constexpr (PostFence) {
        const int tid = threadIdx.x, warp = tid>>5;
        if (warp == 4 || warp == 5)
            return pullback_wa(cart,m.m,m.dm,ATOM(PRO)+48*i,warp-4,tid&31);
    }
    emit_slots(view,i,T,m,gr);
}

// Lanes 3*l+axis stream K and P. The last triplet owns the two divisor terms.
template<bool Issued = false>
DEV float directed_force(View view, const float* gr, int pair_id,
                         int record, int group, int plane, float k0 = 0, float k1 = 0) {
    const int lane = threadIdx.x & 31, c = lane & 3;
    float u = 0, v = 0, g0 = 0;
    if (lane < 8) {
        const gfloat* pair = view.pf+pair_id*DPA4C_V7_PF_STRIDE;
        int idx = ((lane >> 2)*plane+group)*4+c;
        u = fmaf(pair[lane], view.jet[idx], pair[8+lane]);
        v = pair[lane]*view.jet[idx+8*plane];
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
    const gfloat* kp = view.kp+record*60;
    const int src = lane >= 3 && lane < 27 ? 4*(lane/3-1) : 0;
    p = __shfl_sync(0xffffffffu, p, src);
    q = __shfl_sync(0xffffffffu, q, src);
    float force = 0;
    if constexpr (Issued) {
        if (lane < 27) force = fmaf(k0, lane < 3 ? p0 : p, k1*(lane < 3 ? q0 : q));
        else if (lane < 30) force = fmaf(k0, gr[40], k1*gr[41]);
    } else if (lane < 27) {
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

DEV void octet_force(View view, int i, int ti, int T, int plane, const float* gr, int pitch);
#if V7_TU == 6
DEV void octet_force_s6h(View view, int i, int plane, const float* gr, int pitch, const float* pf);
#endif

struct DirectedLead {
    uint32_t packed;
    float k, p;
};

DEV DirectedLead issue_directed(View view, int i, int warp, int lane) {
    const auto* plan = center<32>(view,i);
    const int degree = plan->row[2]-plan->row[0];
    const uint32_t packed = plan->edge[bounded(warp,degree)].j_type_group;
    // CenterPlan is in CSR order. Reconstruct e after the fence, carrying
    // only the packed metadata and the two KP scalars across it.
    const int record = warp < degree ? view.row->rec_base+int(plan->row[0])+warp : 0;
    const gfloat* kp = view.kp+60*record;
    const int axis = bounded(lane-27,3);
    return {packed,kp[lane < 27 ? lane : 54+axis],kp[lane < 27 ? 27+lane : 57+axis]};
}

// PAIR_ROWS holds a frame header followed by twelve (base, lo, split, hi) tuples.
// Pair ids and J_Z are frame-local. Static Jacobians and record spans are global.
DEV ivec4 incidence(View view, int row) {
    return reinterpret_cast<const gint4*>(view.pair_rows)[view.row->fid*(A08_PAD+1)+row];
}

// Six 128-lane groups per companion. Each live lane owns one (axis, channel)
// and visits all radii of that ordered pair. B2 is the first consumer.
struct alignas(16) EffStatic {
    float cs[27], dv[6];
    int pf_offset, lo, hi;
};
static_assert(sizeof(EffStatic) == 36*4, "immutable companion plan");
typedef EffStatic gEffStatic __attribute__((address_space(1)));

DEV void store_eff(View view, int p, int id, int v, float z) {
    const int axis = v/40, a = v%40, c = channel(a);
    const auto& plan = reinterpret_cast<const gEffStatic*>(view.eff_static)[id];
    const gfloat* pf = view.pf+plan.pf_offset;
    const int gr = a < 8 ? a+32 : a-8;
    view.jz[120*p+v] = z;
    view.eff[126*p+42*axis+gr] = fmaf(pf[c],z,pf[SHIFT+c]*plan.cs[9*axis+harmonic(a)]);
}

#if V7_TU == 5
template<bool Half, bool Native = false>
#else
template<bool Half>
#endif
DEV void build_jz(View view, int n, int plane) {
    static_assert(128*A08_PAIRS_CTA == 768, "companion width");
    const int tid = threadIdx.x, v = tid&127;
    const int job = (int(blockIdx.x)-n)*A08_PAIRS_CTA+(tid>>7);
    int p = job, id, rev = -1, rid = 0;
    if constexpr (Half) {
        const gint4* list = reinterpret_cast<const gint4*>(view.half_jobs)
                          + (A08_MAX_PAIRS+1)*view.row->fid;
        if (job >= list[0].x || v >= 126) return;
        const ivec4 desc = list[1+job];
        p = desc.x; rev = desc.y; id = desc.z; rid = desc.w;
    } else {
        const ivec4 frame = incidence(view,0);
        if (p >= frame.y || v >= 126) return;
        id = frame.x+p;
    }
    const gEffStatic* plans = reinterpret_cast<const gEffStatic*>(view.eff_static);
    if (v >= 120) {
        const int t = v-120, offset = 42*(t>>1)+40+(t&1);
        view.eff[126*p+offset] = plans[id].dv[t];
        if constexpr (Half)
            if (rev >= 0) view.eff[126*rev+offset] = plans[rid].dv[t];
        return;
    }
    const int lo = plans[id].lo, hi = plans[id].hi;
    const int axis = v/40, a = v%40, c = channel(a), k = 3*harmonic(a)+axis;
#if V7_TU == 5
    // In the native plan members[id] is the first physical slot of this pair.
    const int first = Native ? view.members[id] : 0;
#endif
    const int jet0 = (c>>2)*plane*4+(c&3);
    // The two terms can nearly cancel. Accumulate before rounding the 120-float tile.
    double sum = 0;
    #pragma unroll 2
    for (int e = lo; e < hi; ++e) {
#if V7_TU == 5
        const int g = Native ? first+(e-lo) : view.members[REC_WORDS*e+REC_GRP];
#else
        const int g = view.members[REC_WORDS*e+REC_GRP];
#endif
        const gfloat* kp = view.kp+60*e+k;
        const gfloat* r = view.jet+jet0+4*g;
        sum += double(kp[0])*double(r[0])+double(kp[27])*double(r[8*plane]);
    }
    const float z = static_cast<float>(sum);
    store_eff(view,p,id,v,z);
    if constexpr (Half) {
        if (rev >= 0) {
            // Exact cancellations have positive zero in both ordered sums.
            // A nonzero double that rounds to zero must keep its parity sign.
            const float parity_sign = a >= 8 && a < 20 ? 1.0f : -1.0f;
            const float z_rev = (sum == 0.0) ? 0.0f : parity_sign * z;
            store_eff(view,rev,rid,v,z_rev);
        }
    }
}

// Retain the two type rows before applying FiLM. The last eleven entries
// are derivatives of C[0..8] and of the two squared divisors.
DEV void incidence_moments(View view, int i, Moments& m) {
    // Each eight-lane group reads consecutive channels of one pair.
    const int tid = threadIdx.x, part = (tid>>3)&3, t = tid>>8, k = 8*((tid>>5)&7)+(tid&7);
    if (t >= 2) return;
    float sum = 0;
    if (k < 51) {
        const ivec4 row = incidence(view,i+1);
        const int lo = t ? row.z : row.y, hi = t ? row.w : row.z;
        const gfloat* qi = ATOM(Q)+3*i;
        #pragma nounroll
        for (int p = lo+part; p < hi; p += 4) {
            const int id = row.x+p;
            const int j = view.pairs[4*id];
            const gfloat* qj = ATOM(Q)+3*j;
            const float dx = qi[0]-qj[0], dy = qi[1]-qj[1], dz = qi[2]-qj[2];
            float x, y, z;
            if (k < 40) {
                const gfloat* jac = view.jz+120*p+k;
                x = jac[0]; y = jac[40]; z = jac[80];
            } else if (k < 49) {
                const gfloat* jac = view.cs_jac+27*id+(k-40);
                x = jac[0]; y = jac[9]; z = jac[18];
            } else {
                const gfloat* jac = view.div_jac+6*id+(k-49);
                x = jac[0]; y = jac[2]; z = jac[4];
            }
            sum += fmaf(z,dz,fmaf(y,dy,x*dx));
        }
    }
    sum += __shfl_xor_sync(0xffffffffu,sum,8);
    sum += __shfl_xor_sync(0xffffffffu,sum,16);
    if (!part && k < 51) m.sums[t][k] = sum;
}

#if V7_TU <= 6
template<int S, bool Split, int Plan, bool Oct8 = false, bool Force = true,
#if V7_TU == 5
         bool FitLive = false, bool Issue = false, bool Preload = false, bool ProdOnly = false,
         bool Native = false>
#else
         bool FitLive = false, bool Issue = false, bool Preload = false, bool ProdOnly = false>
#endif
#if V7_TU == 4
DEV void first(View view, int T, int plane, int stop, int pitch = 0,
               int i = blockIdx.x, bool grid64 = false) {
#else
DEV void first(View view, int T, int plane, int stop, int pitch = 0) {
    const int i = blockIdx.x;
#endif
    static_assert(!Preload || Issue, "B1 preload requires the G06 force plan");
    alignas(16) __shared__ Fit fit;
    alignas(16) __shared__ Primal m;
    alignas(16) __shared__ Alignment a;
    alignas(16) __shared__ RoF1Persist rp;
    // The last transpose still reads fit.layer[1] as its peers publish g.
    alignas(16) __shared__ RoWork work;
    if (i >= view.row->n_real) return;
    const int ti = view.type[i], tid = threadIdx.x;
    const gfloat* w = view.p_src;
    const gfloat* div = view.div+i*2;
    load_alignment(view,w,a,Preload ? threadIdx.x-736u : threadIdx.x);
#if V7_TU == 5
    b1_moments<S,Split,Plan,Oct8,Preload,Native>(view,i,T,plane,ti,m,fit.layer[2]);
#else
    b1_moments<S,Split,Plan,Oct8,Preload>(view,i,T,plane,ti,m,fit.layer[2]);
#endif
    if constexpr (!ProdOnly) {
        if (stop == STOP_MOM) {
            int k = moment_index(tid);
            if (k < 40) ATOM(MOM)[i*40+k] = m.m[k];
            return;
        }
    }
    const gfloat* emb = w+view.off[TE]+8*view.type_ids[ti];
    if constexpr (Preload)
        readout<false>(m.m,nullptr,nullptr,view.mean,view.invs,emb,fit.layer[2]+PacketDiv,a,rp,work,fit.io);
    else
        readout<false>(m.m,nullptr,nullptr,view.mean,view.invs,emb,div,a,rp,work,fit.io);
    if (tid >= 96 && tid < 136) ATOM(MOM)[i*40+tid-96] = m.m[tid-96];
    __syncthreads_lm();
    if constexpr (!ProdOnly) if (stop == STOP_RO) return;
    Panel panel;
#if V7_TU == 4
    panel.grid64 = grid64;
#endif
    fitting<false,S,false,FitLive>(view, i, ti, fit, work, panel);
    if constexpr (!ProdOnly) if (stop == STOP_FIT) return;
    gfloat* gr = ATOM(G_RED)+48*i;
#if V7_TU == 6
    if constexpr (Oct8) {
        static_assert(S == 8 && Oct8 && ProdOnly && !Preload, "A01 primal route");
        const float inv0 = (tid>>5) == 9 ? 1.0f/div[0] : 0.0f;
        reverse_phase_a<false>(rp,work,fit.rev,fit.cart,m.m,nullptr,inv0,gr,m.gred);
        if ((tid>>5) == 0)
            reverse_primal(a,work,fit.rev,fit.cart,m.m,1.0f/div[1],gr,m.gred);
        else if ((tid>>5) == 1)
            energy_head<8>(view,fit,i,ti);
        static_assert(sizeof(Cartesian::gv) == 32*sizeof(float) &&
                      sizeof(Fit::layer[0]) >= (32+48)*sizeof(float), "PF overlay");
        float* pf = fit.layer[0]+32;
        const unsigned word = tid-64u;
        if (word < 48) pf[word] = pair_word(view,48*ti+word);
        return octet_force_s6h(view,i,plane,m.gred,pitch,pf);
    } else {
        if ((tid>>5) == 8) energy_head<8>(view,fit,i,ti);
        reverse_phase_a<false>(rp,work,fit.rev,fit.cart,m.m,nullptr,1.0f/div[0],gr,m.gred);
        reverse_primal(a,work,fit.rev,fit.cart,m.m,1.0f/div[1],gr,m.gred);
    }
#else
    // Warp 8 is idle during phase A. Use the existing phase-A fence.
    if constexpr (S == 8)
        if ((tid>>5) == 8) energy_head<S>(view,fit,i,ti);
    reverse_phase_a<false>(rp, work, fit.rev, fit.cart, m.m, nullptr, 1.0f/div[0], gr, m.gred);
    reverse_primal(a, work, fit.rev, fit.cart, m.m, 1.0f/div[1], gr, m.gred);
#endif
    if constexpr (!Force) return;
    if constexpr (!ProdOnly) if (stop == STOP_REV) return;
    // Only warp zero runs reverse_primal. Overlap the first G06 KP loads
    // in the other warps, then fence before any warp consumes gred.
    DirectedLead dir{};
    if constexpr (Issue) {
        static_assert(Force && !Oct8 && Plan == 32 && Split && S == 8, "directed force plan");
        dir = issue_directed(view,i,tid>>5,tid&31);
    }
    __syncthreads_lm();
    if constexpr (Oct8) {
        static_assert(S == 8 && !Plan, "96 octets with a host-supplied plan stride");
        return octet_force(view,i,ti,T,plane,m.gred,pitch);
    }

    const int base = view.row->rec_base, warp = tid >> 5, lane = tid & 31;
    int lo, hi;
    if constexpr (Plan) {
        const auto* p = center<Plan>(view,i);
        lo = p->row[0]; hi = p->row[T];
    } else {
        const gint32* rows = view.rows+i*T;
        lo = rows[0]; hi = rows[T];
    }
    if constexpr (Issue) {
        if (warp < hi-lo && int(dir.packed&255) != i) {
#if V7_TU == 4
            const int group = lo+warp, tj = (dir.packed>>8)&3;
#else
            const int group = dir.packed>>10, tj = (dir.packed>>8)&3;
#endif
            const float f = directed_force<true>(view,m.gred,ti*T+tj,0,group,plane,dir.k,dir.p);
            if (lane < 3) view.rec_f[3*(lo+warp)+lane] = f;
        }
    }
    #pragma nounroll
    for (int b = warp+(Issue ? 24 : 0); b < hi-lo; b += 3*S) {
        int e = lo+b, j, group, neighbor_type;
        if constexpr (Plan) {
            const auto& edge = center<Plan>(view,i)->edge[b];
            const uint32_t packed = edge.j_type_group;
#if V7_TU == 4
            j = packed&255; group = e; neighbor_type = (packed>>8)&3;
#else
            j = packed&255; group = packed>>10; neighbor_type = (packed>>8)&3;
            e = edge.edge_twin&65535;
#endif
        } else {
            const gint32* r = view.rec+(base+e)*REC_WORDS;
            j = r[NEIGHBOR]; group = r[REC_GRP]; neighbor_type = view.type[j];
        }
        if (i == j) continue;
        float f = directed_force(view,m.gred,ti*T+neighbor_type,base+e,group,plane);
        if (lane < 3) view.rec_f[3*e+lane] = f;
    }
}
#endif

template<int Cap, bool Early>
struct alignas(16) CenterWork {
    Workspace<Cap,Early> storage;
    Moments m;
    Alignment a;
};

enum class B3Route { Base, A08, G06, A01 };

#if V7_TU <= 6
#if V7_TU == 5
template<bool ProdOnly, class Projection>
DEV void mixed(View view, int T, int plane, int stop, CenterWork<32,true>& scratch,
               Projection& ep, float* gamma, int k4) {
    constexpr int S = 8, Cap = 32;
    constexpr bool Split = true, Planned = true, Early = true, Jac = true, RawEdge = false;
    constexpr B3Route Route = B3Route::A08;
#elif V7_TU == 4
template<int S, int Cap, bool Split, bool Planned, bool Early, bool Jac = false,
         bool RawEdge = false, B3Route Route = B3Route::Base, bool ProdOnly = false,
         bool NoFence = false>
DEV void mixed(View view, int T, int plane, int stop, CenterWork<Cap,Early>& scratch,
               int i = blockIdx.x, bool grid64 = false) {
#else
template<int S, int Cap, bool Split, bool Planned, bool Early, bool Jac = false,
         bool RawEdge = false, B3Route Route = B3Route::Base, bool ProdOnly = false>
DEV void mixed(View view, int T, int plane, int stop, CenterWork<Cap,Early>& scratch) {
#endif
    static_assert(!Early || (S == 8 && Planned), "early B3 requires planned S8");
    constexpr bool FitLive = Route != B3Route::Base;
    constexpr bool Preload = Route == B3Route::A08;
    constexpr bool PostFence = Route == B3Route::G06 || Route == B3Route::A01;
    constexpr bool Cache = Route == B3Route::A01;
    static_assert(!Preload || (Early && Jac && Split && Cap == 32), "A08 B3 preload");
    static_assert(!Cache || (Early && RawEdge && !Split && Cap == 96), "A01 B3 G_RED");
    auto& storage = scratch.storage;
    auto& m = scratch.m;
    auto& a = scratch.a;
#if V7_TU != 4
    const int i = blockIdx.x;
#endif
    if (i >= view.row->n_real) return;
#if V7_TU == 5
    const int descriptor = view.type[i], tid = threadIdx.x;
    const int ti = ProdOnly ? descriptor&1 : descriptor;
#else
    const int ti = view.type[i], tid = threadIdx.x;
#endif
    const int slice = (tid&31)/4, col = (tid>>5)*4+(tid&3);
    if constexpr (Early) {
        // Publish the primal moment and alignment before the edge-retirement fence.
        load_alignment(view,view.p_src,a,threadIdx.x-736);
        if (tid >= 728) m.m[tid-728] = ATOM(MOM)[i*40+tid-728];
        if (tid == 767) m.ge = ATOM(GE_FIT)[0];
    } else load_alignment(view,view.p_src,a);
    if constexpr (Jac) incidence_moments(view,i,m);
    else if constexpr (RawEdge || (Planned && (Split ? Cap <= 64 : Cap == 96)))
        stripe_moments<Cap,Split,RawEdge>(view,i,T,plane,m,storage.edge);
    else b3_moments<S,Cap,Split,Planned>(view,i,T,plane,m,storage.edge);

    // Carry just the last pair over the edge-retirement fence. The other
    // four planes then form two pairs of loads alongside the readout.
    const gfloat* planes = ATOM(FIT)+i*FIT_PLANES*96;
    float z2 = 0, gh2 = 0;
    if constexpr (Early) {
        if (slice == 0) {
            z2 = planes[(Z0+2)*96+col];
            gh2 = planes[(GH0+2)*96+col];
        }
    }
#if V7_TU == 5
    normalize_moments<Early,Preload>(view,i,T,ti,m,gamma);
#else
    normalize_moments<Early,Preload>(view,i,T,ti,m);
#endif
    if constexpr (!ProdOnly) if (stop == STOP_MOM) return;

    auto& s = storage.post;
    const B3Operands* saved = nullptr;
    if constexpr (Early) {
        saved = &s.saved;
        // RO uses warps 0..5. Warps 6 and 7 publish the primal adjoints.
        unsigned j = threadIdx.x-192;
        if (j < 64) s.work.g[j] = ATOM(G_DESC)[i*70+j]*view.invs[j];
        if (slice == 0) {
            s.saved.head_ge[col] = view.p_src[view.off[HEAD]+col]*m.ge;
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                s.saved.first[l][col] = planes[(Z0+l)*96+col];
                s.saved.gh0[l][col] = planes[(GH0+l)*96+col];
            }
            s.saved.first[2][col] = z2;
            s.saved.gh0[2][col] = gh2;
        }
    }
    const gfloat* div = view.div+i*2;
    // W8 and W9 publish through the readout fence. Mixed FIT never uses head.
    if constexpr (Cache) stage_gred(s.fit,ATOM(G_RED)+48*i);
    readout<true>(m.m,m.dm,m.dd,nullptr,view.invs,nullptr,div,a,s.rp,s.work,s.fit.io);
    Panel panel;
#if V7_TU == 4
    panel.grid64 = grid64;
#endif
    if constexpr (Early) {
        // Only two K4 vectors for DX64. Each GEMV replaces this panel
        // before its reduction with W1, W2, W2^T, W1^T or W0^T.
        const auto* packed = reinterpret_cast<const gvec4*>(view.p_src+3*DPA4C_V7_BANK_STRIDE);
        panel.load<S,16>(packed,slice,col);
    }
    __syncthreads_lm();
    if constexpr (!ProdOnly) if (stop == STOP_RO) return;
    fitting<true,S,Early,FitLive>(view,i,ti,s.fit,s.work,panel,saved);
    if constexpr (!ProdOnly) if (stop == STOP_FIT) return;
    auto* gr = mixed_gred<Cache>(s.fit,ATOM(G_RED)+48*i);
    reverse_phase_a<true>(s.rp,s.work,s.fit.rev,s.fit.cart,m.m,m.dd,
                          1.0f/(Preload ? m.sums[2][32] : div[0]),gr,m.tg);
#if V7_TU == 4
    if constexpr (NoFence) {
        static_assert(ProdOnly && PostFence, "direct A01/G06 B3 only");
        return reverse_nofence<Cache ? 3 : 2>(view,i,a,s,m,gr,1.0f/div[1]);
    }
#endif
#if V7_TU == 5
    // W3..18 each own four endpoints. The last live warp includes padded octets.
    const unsigned ep_warp = (tid>>5)-3u;
    const bool project = ep_warp < (ProdOnly ? unsigned(descriptor)>>1 : 16u);
#endif
#if V7_TU >= 4
    constexpr bool EarlyPPF = ProdOnly && (Route == B3Route::A01 || Route == B3Route::A08);
    constexpr int Types = Route == B3Route::A01 ? 3 : 2;
    const int warp = tid>>5, t = bounded(warp-19,Types), row = i*Types+t;
    const bool ppf = EarlyPPF && unsigned(warp-19) < Types;
    EarlySlots partial;
    if (ppf) partial.issue(view,row,t,m,gr);
    else
#endif
#if V7_TU == 5
    if (project) ep.issue(view,i,gamma,k4);
    else
#endif
    reverse_mixed<PostFence>(a,s.rp,s.work,s.fit.rev,s.fit.cart,m.m,m.dm,gr,m.dd[1],
                             1.0f/(Preload ? m.sums[2][33] : div[1]),m.tg,ATOM(PRO)+48*i);
    __syncthreads_lm();
    if constexpr (!ProdOnly) if (stop == STOP_REV) return;
#if V7_TU == 5
    if (project) return ep.emit(view.rec_f,m.tg);
#endif
#if V7_TU >= 4
    if constexpr (EarlyPPF) {
        if (ppf) return partial.emit(ATOM(PPF)+16*row,m.tg);
        if constexpr (PostFence) {
            if (tid < 40) ATOM(TG)[i*40+tid] = m.tg[tid];
            if (warp == 4 || warp == 5)
                pullback_wa(s.fit.cart,m.m,m.dm,ATOM(PRO)+48*i,warp-4,tid&31);
        }
        return;
    }
#endif
    emit_mixed<PostFence>(view,i,T,m,s.fit.cart,gr);
}
#endif

union alignas(16) Gather {
    double energy[4];
    double force[3][4];
};

union alignas(16) GatherJac {
    double energy[4];
    double pair[2][12];
};
static_assert(sizeof(GatherJac) == 192 && 2*12*32 == 768, "B2 Jacobian warp partials");

DEV double combine4(double x) {
    x += shfl_xor_f64(x, 1);
    x += shfl_xor_f64(x, 2);
    return x;
}

// All B2 entries use the same four-warp energy tree.
template<class Scratch>
DEV void gather_energy(View view, int n, Scratch& red) {
    const int tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    if (warp < 4) {
        double sum = 0;
        for (int k = tid; k < n; k += 128) sum += view.atom_e[k];
        sum = sum_32_f64(sum);
        if (!lane) red.energy[warp] = sum;
    }
    __syncthreads_lm();
    if (!warp) {
        double e = combine4(lane < 4 ? red.energy[lane&3] : 0.0);
        if (!lane) {
            const double ge = view.row->loss_e_scale*(e-view.row->label_e);
            view.energy[0] = e;
            view.ge[0] = ge;
            ATOM(GE_FIT)[0] = static_cast<float>(ge);
        }
    }
}

DEV void commit_force(View view, int i, int axis, double val) {
    const int idx = 3*i+axis;
    view.force[idx] = val;
    ATOM(Q)[idx] = static_cast<float>(view.row->loss_f_scale*(val-view.label_f[idx]));
}

template<bool Axis3>
DEV void gather(View view, int N, int T) {
    alignas(16) __shared__ Gather red;
    const int i = blockIdx.x, tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const int n = view.row->n_real;
    if (i == N) return gather_energy(view,n,red);
    if (i >= n) return;
    const gint32* rows = view.rows+i*T;
    const int base = view.row->rec_base, lo = rows[0], degree = rows[T]-lo;
    if constexpr (Axis3) {
        // Axis w follows the w32 lane sequence, including all tail trips.
        if (warp >= 3) return;
        const gfloat* f = view.rec_f;
        double val = 0;
        for (int idx = lane; idx < degree; idx += 32) {
            int e = lo+idx;
            const gint32* r = view.rec+(base+e)*REC_WORDS;
            if (i != r[NEIGHBOR])
                val += double(f[3*e+warp])-double(f[3*r[TWIN]+warp]);
        }
        val = sum_32_f64(val);
        if (lane == warp) commit_force(view,i,warp,val);
        return;
    }
    double fx = 0, fy = 0, fz = 0;
    const gfloat* f = view.rec_f;
    for (int idx = tid; idx < degree; idx += 128) {
        int e = lo+idx;
        const gint32* r = view.rec+(base+e)*REC_WORDS;
        if (i == r[NEIGHBOR]) continue;
        int rev = r[TWIN];
        fx += double(f[3*e])-double(f[3*rev]);
        fy += double(f[3*e+1])-double(f[3*rev+1]);
        fz += double(f[3*e+2])-double(f[3*rev+2]);
    }
    fx = sum_32_f64(fx); fy = sum_32_f64(fy); fz = sum_32_f64(fz);
    // One scalar store per lane, then three independent four-lane sums.
    if (lane < 3) red.force[lane][warp] = lane == 0 ? fx : (lane == 1 ? fy : fz);
    __syncthreads_lm();
    if (!warp) {
        const int axis = lane >> 2;
        double val = lane < 12 ? red.force[bounded(axis,3)][lane&3] : 0.0;
        val = combine4(val);
        if (lane < 12 && !(lane&3)) commit_force(view,i,axis,val);
    }
}

// A physical warp owns one 32-edge axis chunk. The logical W128 tree
// still has four leaves per axis, including explicit +0 for absent chunks.
template<int CAP, bool Single = false, bool Direct = false>
#if V7_TU == 4
DEV void gather_plan(View view, int i, int T, Gather& red, int pitch = 0) {
    constexpr int Chunks = CAP/32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x&31;
#else
DEV void gather_plan(View view, int N, int T, Gather& red, int pitch = 0) {
    constexpr int Chunks = CAP/32;
    const int i = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x&31;
    const int n = view.row->n_real;
    if (i == N) return gather_energy(view,n,red);
    if (i >= n) return;
#endif
    const int axis = warp/Chunks, chunk = warp%Chunks;
    if (axis < 3) {
        const int idx = 32*chunk+lane;
        double x = 0;
        if constexpr (Direct) {
            static_assert(CAP == 32 && !Single, "G06 folded gather");
            const uint32_t pair = center<32>(view,i)->edge[lane].edge_twin;
            const bool live = (pair>>16) != 65535;
            const int e = live ? pair&65535 : 0, rev = live ? pair>>16 : 0;
            const gfloat* f = view.rec_f+axis;
            if (live) x += double(f[3*e])-double(f[3*rev]);
        } else if constexpr (!Single) {
            const auto* p = center<CAP>(view,i);
            const int degree = p->row[T]-p->row[0];
            if (idx < degree && int(p->edge[idx].j_type_group&255) != i) {
                const uint32_t pair = p->edge[idx].edge_twin;
                const gfloat* f = view.rec_f+axis;
                x += double(f[3*(pair&65535)])-double(f[3*(pair>>16)]);
            }
        } else {
            const gint32* rows = view.rows+i*T;
            const int lo = rows[0];
            if (idx < rows[T]-lo) {
                const int offset = axis*pitch;
                const int e = offset+(lo-view.rows[0])+idx;
                x = double(view.rec_f[e])-double(view.rec_f[offset+view.rev[lo+idx]]);
            }
        }
        x = sum_32_f64(x);
        if constexpr (CAP == 32) {
            if (lane == axis) commit_force(view,i,axis,x);
        } else if (!lane) red.force[axis][chunk] = x;
    }
    if constexpr (CAP == 32) return;
    __syncthreads_lm();
    if (warp < 3) {
        double val = combine4(lane < Chunks ? red.force[warp][lane&3] : 0.0);
        if (!lane) commit_force(view,i,warp,val);
    }
}

DEV double sum_16_f64(double x) {
    x += shfl_xor_f64(x, 8);
    x += shfl_xor_f64(x, 4);
    x += shfl_xor_f64(x, 2);
    x += shfl_xor_f64(x, 1);
    return x;
}

// Both halves follow the original 8,4,2,1 tree before the direction difference.
DEV double paired_sum16(double x) {
    x = sum_16_f64(x);
    const double other = shfl_xor_f64(x,16);
    return x-other;
}

// Each plan word already contains both row offsets. The first eight warps
// cover four partners. A short center reuses them on all axes in one CTA.
// A longer row retains all twelve direction pairs per axis, including #301.
DEV void gather_eff_jac(View view, int N, GatherJac& red) {
    const int bid = blockIdx.x, warp = threadIdx.x>>5, lane = threadIdx.x&31;
    const int n = view.row->n_real;
    if (bid == 3*N) return gather_energy(view,n,red);
    const int i = bid/3, a = bid-3*i;
    if (i >= n) return;
    const gint32* plan = view.eff_plan+24*(view.row->type_off+i);
    const bool compact = plan[8] < 0;
    if (compact && a) return;
    const int axis = compact ? warp>>3 : a;
    const int link = plan[compact ? warp&7 : warp];
    double val = 0.0;
    if (link >= 0) {
        const gfloat* d = view.eff+(link&65535)+42*axis;
        const gfloat* gr = ATOM(G_RED)+(link>>16);
        // Keep exactly the same two FP32 products per lane as the control.
        // Both arrays now have identical indexing, including the divisor tail.
        const int k = lane < 8 ? lane+32 : lane-8;
        float acc = fmaf(gr[k],d[k],0.0f);
        if (lane < 10) {
            const int h = lane < 8 ? lane+24 : lane+32;
            acc = fmaf(gr[h],d[h],acc);
        }
        val = sum_32_f64(static_cast<double>(acc));
    }
    if (!lane) red.pair[warp&1][warp>>1] = val;
    __syncthreads_lm();
    if (warp < (compact ? 3 : 1)) {
        const int side = lane>>4, j = lane&15;
        const int start = 4*warp;
        const double x = j < (compact ? 4 : 12) ? red.pair[side][start+j] : 0.0;
        const double force = paired_sum16(x);
        if (!lane) commit_force(view,i,compact ? warp : a,force);
    }
}

// Distribute the radial sum over u so the two divisor terms keep v6's
// FP32 rounding of K0 = ap*u. Combining them into one scalar first loses
// significant digits when the force residual is small.
DEV float force_component(float u, float t, fvec4 env, float p0, float q0, float angular_rad,
                          float d0, float d1) {
    #pragma clang fp contract(off)
    const float k0 = env.y*u;
    const float kd0 = (2*env.x)*k0, kd1 = (4*(env.x*env.x)*env.x)*k0;
    const float div = fmaf(kd0,d0,kd1*d1);
    const float scalar = fmaf(k0,p0,(env.x*u)*q0);
    return fmaf(env.z,t,fmaf(u,angular_rad,div+scalar));
}

// One lane per scalar channel and per angular harmonic. Round products
// before adding even and odd channels, as in the original 32-lane kernel.
DEV float octet_dot(const float* g, float r, int base) {
    #pragma clang fp contract(off)
    const float x = g[0]*__shfl_sync(0xffffffffu,r,base);
    const float y = g[1]*__shfl_sync(0xffffffffu,r,base+1);
    const float z = g[2]*__shfl_sync(0xffffffffu,r,base+2);
    const float w = g[3]*__shfl_sync(0xffffffffu,r,base+3);
    return (x+z)+(y+w);
}

// Contract one harmonic of the center's own readout adjoint with dH/du.
DEV void angular_terms(int h, fvec4 u, fvec4 env, float p, float q,
                       float& radial, float& tx, float& ty, float& tz) {
    const float x = u.x, y = u.y, z = u.z, sp = SQ3*p;
    // Reuse the twin operator's H(u), with the unused derivative folded
    // away. Component selections keep all eight lanes on the same path.
    float unused;
    const float b = angular(h+1,u,0,0,0,unused);
    tx = h == 0 ? p : h == 3 ? sp*y : h == 5 ? -p*x : h == 6 ? sp*z : h == 7 ? sp*x : 0;
    ty = h == 1 ? p : h == 3 ? sp*x : h == 4 ? sp*z : h == 5 ? -p*y : h == 7 ? -sp*y : 0;
    tz = h == 2 ? p : h == 4 ? sp*y : h == 5 ? (2*p)*z : h == 6 ? sp*x : 0;
    const float k = env.w-(h < 3 ? env.z : 2*env.z);
    radial = sum_8(b*fmaf(k,p,(env.x*env.x)*q));
    tx = sum_8(tx);
    ty = sum_8(ty);
    tz = sum_8(tz);
}

DEV void octet_force(View view, int i, int ti, int T, int plane, const float* gr, int pitch) {
    const int tid = threadIdx.x, edge = tid >> 3, h = tid & 7, base = tid & 24;
    const gint32* rows = view.rows+i*T;
    const int lo = rows[0], degree = rows[T]-lo;
    // All four octets of an active warp execute every shuffle. An unused
    // octet in the final warp reads the first real edge and never writes.
    if ((edge & ~3) >= degree) return;
    const int slot = edge < degree ? edge : 0;
    const fvec4 u = reinterpret_cast<const gvec4*>(view.ev_f)[lo+slot];
    const unsigned meta = metadata(u);
    const int e = lo+slot-view.rows[0];
    const int group = meta>>10, tj = (meta>>8)&3;
    const gfloat* pair = view.pf+(ti*T+tj)*DPA4C_V7_PF_STRIDE;
#if V7_TU == 4
    const int idx = ((h>>2)*plane+e)*4+(h&3);
#else
    const int idx = ((h>>2)*plane+group)*4+(h&3);
#endif
    const float r = fmaf(pair[h],view.jet[idx],pair[8+h]);
    const float dr = pair[h]*view.jet[idx+8*plane];
    const float p0 = sum_8(gr[32+h]*r), q0 = sum_8(gr[32+h]*dr);
    const float p = octet_dot(gr+4*h,r,base);
    const float q = octet_dot(gr+4*h,dr,base);
    const fvec4 env = reinterpret_cast<const gvec4*>(view.env_f)[view.row->grp_base+group];
    float radial, tx, ty, tz;
    angular_terms(h,u,env,p,q,radial,tx,ty,tz);
    float fx = force_component(u.x,tx,env,p0,q0,radial,gr[40],gr[41]);
    float fy = force_component(u.y,ty,env,p0,q0,radial,gr[40],gr[41]);
    float fz = force_component(u.z,tz,env,p0,q0,radial,gr[40],gr[41]);
    if (!h && edge < degree) {
        // A self-image is a fixed point in the incidence map. Its moment
        // and radial adjoint survive, while its force is exact +0.
        if (int(meta&255) == i) fx = fy = fz = 0.0f;
        view.rec_f[e] = fx;
        view.rec_f[pitch+e] = fy;
        view.rec_f[2*pitch+e] = fz;
    }
}

// Stable directed fallback for self images, non-twins and balanced chunks.
// RANGE.y/z are global offsets into GRP_EDGE. A chunk never owns the tape.
DEV float directed_adjoint(View view, int beg, int end, int lane) {
    const gint4* edges = reinterpret_cast<const gint4*>(view.grp_edge);
    const int l = 1+(lane >> 2), c = lane&3, k = 8+lane;
    float ab_a = 0.0f, ab_b = 0.0f;
    #pragma nounroll
    for (int s = beg; s < end; ++s) {
        const ivec4 edge = edges[s];
        const int i = edge.x, j = edge.y, global_e = edge.z, pair_id = edge.w;
        const gfloat* gr = ATOM(G_RED)+i*48;
        const gfloat* ce = view.c+global_e*9;
        const float tg = ATOM(TG)[i*40+k], gr_v = gr[lane];
        float dc = 0, L = 0, dc0 = 0, L0 = 0, ce0 = 0;
        if (c == 0) {
            const gfloat* qi = ATOM(Q)+3*i;
            const gfloat* qj = ATOM(Q)+3*j;
            const gfloat* kp = view.kp+global_e*60;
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
            float a0 = fmaf(ce0, ATOM(TG)[i*40+lane], dc0*g0), b0 = L0*g0;
            a = lane < 4 ? a+a0 : a0;
            b = lane < 4 ? b+b0 : b0;
            float gamma = view.pf[pair_id*DPA4C_V7_PF_STRIDE+lane];
            ab_a += gamma*a;
            ab_b += gamma*b;
        }
    }
    // Execute the full-mask shuffle before selecting the two sets of lanes.
    float b = __shfl_sync(0xffffffffu, ab_b, lane & 7);
    return lane < 8 ? ab_a : b;
}

DEV void add_direction(View view, int i, int pair, int lane,
                       float c, float dc, float dr, float c0, float dc0, float dr0,
                       float& a, float& d) {
    const gfloat* gr = ATOM(G_RED)+i*48;
    const gfloat* tg = ATOM(TG)+i*40;
    const float g = gr[lane];
    float x = sum_angular(fmaf(c,tg[8+lane],dc*g));
    float y = sum_angular(dr*g);
    if (lane < 8) {
        float g0 = gr[32+lane];
        float x0 = fmaf(c0,tg[lane],dc0*g0), y0 = dr0*g0;
        float gamma = view.pf[pair*DPA4C_V7_PF_STRIDE+lane];
        a += gamma*(lane < 4 ? x+x0 : x0);
        d += gamma*(lane < 4 ? y+y0 : y0);
    }
}

// Nonnegative range.w certifies reciprocal indices, stable order and all
// 69 folded FP32 coefficients. Reuse the first directed row in place.
DEV float group_adjoint(View view, ivec4 range, int lane) {
    if (range.w < 0) return directed_adjoint(view,range.y,range.z,lane);
    const ivec4 edge = reinterpret_cast<const gint4*>(view.grp_edge)[range.y];
    const gfloat* qi = ATOM(Q)+3*edge.x;
    const gfloat* qj = ATOM(Q)+3*edge.y;
    float x = qi[0]-qj[0], y = qi[1]-qj[1], z = qi[2]-qj[2];
    float ce = 0, dk = 0, dp = 0;
    if (lane < 9) {
        int h = bounded(lane,9);
        const gfloat* kp = view.kp+edge.z*60+3*h;
        ce = view.c[edge.z*9+h];
        dk = dot3(kp,x,y,z);
        dp = dot3(kp+27,x,y,z);
    }
    int l = 1+(lane>>2);
    float c = __shfl_sync(0xffffffffu, ce, l);
    float dc = __shfl_sync(0xffffffffu, dk, l);
    float dr = __shfl_sync(0xffffffffu, dp, l);
    float c0 = __shfl_sync(0xffffffffu, ce, 0);
    float dc0 = __shfl_sync(0xffffffffu, dk, 0);
    float dr0 = __shfl_sync(0xffffffffu, dp, 0);
    float a = 0, d = 0;
    add_direction(view,edge.x,edge.w,lane,c,dc,dr,c0,dc0,dr0,a,d);
    // Both the displacement and the geometry derivative reverse sign.
    float chi = l <= 3 ? -1.0f : 1.0f;
    add_direction(view,edge.y,range.w,lane,chi*c,chi*dc,chi*dr,c0,dc0,dr0,a,d);
    float deriv = __shfl_sync(0xffffffffu, d, lane&7);
    return lane < 8 ? a : deriv;
}

// One warp owns one work row. All three loads are independent. The fourth
// direction word is the physical radius, so this path needs no radius lookup.
DEV float twin_adjoint(View view, ivec4 meta, fvec4 e, fvec4 env, int lane) {
    const int i = meta.y, j = meta.z, l = 1+(lane>>2);
    float dx = 0, dy = 0, dz = 0;
    if (!(meta.w & SELF_IMAGE)) {
        const gfloat* qi = ATOM(Q)+3*i;
        const gfloat* qj = ATOM(Q)+3*j;
        dx = qi[0]-qj[0]; dy = qi[1]-qj[1]; dz = qi[2]-qj[2];
    }
    const float su = project(e,dx,dy,dz);
    float dk, dp;
    const float c = tangent(l,e,env,dx,dy,dz,su,dk,dp);
    const float dk0 = env.y*su, dp0 = env.x*su;
    float a = 0, d = 0;
    add_direction(view,i,meta.w&15,lane,c,dk,dp,env.x,dk0,dp0,a,d);
    if (meta.w & CERTIFIED) {
        const float chi = l <= 3 ? -1.0f : 1.0f;
        add_direction(view,j,(meta.w>>4)&15,lane,chi*c,chi*dk,chi*dp,env.x,dk0,dp0,a,d);
    }
    float deriv = __shfl_sync(0xffffffffu,d,lane&7);
    return lane < 8 ? a : deriv;
}

// A single gate pass serves the outer products and the frequency pullback.
// Row strides in floats are multiples of four, including the 24-wide hidden rows.
struct alignas(32) Reverse {
    alignas(16) float b[8][16], db[8][16], cs[8][16], ds[8][16];
    alignas(16) float lz[8][48], mz[8][48];
    alignas(16) float h[8][24], dh[8][24], ab[8][16];
};

// The two half-warps own the two folded records in their original order.
// lanes 0..8 broadcast coefficients, 0..15 pair harmonics l and l+4,
// then XOR 8 and 4 finish the same angular tree as sum_angular().
template<bool Residual>
DEV float folded_adjoint(View view, ivec4 op, int lane) {
    #pragma clang fp contract(off)
    const int local = lane&15, half_base = lane&16, i = op.y&15, j = (op.y>>4)&15;
    const int l = 1+(local>>2);
    const bool live = op.y & 1024;
    float coeff = 0, radial = 0;
    if (local < 9 && live) {
        const int h = bounded(local,9);
        if constexpr (Residual) {
            coeff = view.c[op.w+h];
        } else if (i != j) {
            const gfloat* qi = ATOM(Q)+3*i;
            const gfloat* qj = ATOM(Q)+3*j;
            const float dx = qi[0]-qj[0], dy = qi[1]-qj[1], dz = qi[2]-qj[2];
            const gfloat* kp = view.kp+op.z+3*h;
            coeff = dot3(kp,dx,dy,dz);
            radial = dot3(kp+27,dx,dy,dz);
        }
    }
    const gfloat* angular = Residual ? ATOM(TG)+40*i+8 : ATOM(G_RED)+48*i;
    const gfloat* scalar = Residual ? ATOM(TG)+40*i : ATOM(G_RED)+48*i+32;
    const float g = angular[local], g4 = angular[local+16];
    const float c0 = __shfl_sync(0xffffffffu,coeff,half_base);
    const float c = __shfl_sync(0xffffffffu,coeff,half_base+l);
    const float c4 = __shfl_sync(0xffffffffu,coeff,half_base+l+4);
    float x = c*g+c4*g4;
    x += __shfl_xor_sync(0xffffffffu,x,8);
    x += __shfl_xor_sync(0xffffffffu,x,4);
    float d0 = 0, y = 0;
    if constexpr (!Residual) {
        d0 = __shfl_sync(0xffffffffu,radial,half_base);
        const float d = __shfl_sync(0xffffffffu,radial,half_base+l);
        const float d4 = __shfl_sync(0xffffffffu,radial,half_base+l+4);
        y = d*g+d4*g4;
        y += __shfl_xor_sync(0xffffffffu,y,8);
        y += __shfl_xor_sync(0xffffffffu,y,4);
    }
    const int ch = local&7;
    const float g0 = scalar[ch];
    const float a = ch < 4 ? x+c0*g0 : c0*g0;
    const float b = ch < 4 ? y+d0*g0 : d0*g0;
    const float gamma = live ? view.pf[((op.y>>8)&3)*DPA4C_V7_PF_STRIDE+ch] : 0.0f;
    const float val = local < 8 ? a : b;
    const float second = __shfl_sync(0xffffffffu,val,16+local);
    const float factor = __shfl_sync(0xffffffffu,gamma,16+local);
    return fmaf(factor,second,gamma*val);
}

enum RadialPart { Whole, Twin, Base, Residual };

// No B3 companion reads TG. The same B0 RAD_TAPE remains valid through B4.
// Invalid work rows contribute zero, including the tail of a partial tile.
template<RadialPart Part>
DEV void radial_stage(View view, const gfloat* w, int base, int count, int tile, Reverse& s) {
    const int tid = threadIdx.x&255, warp = tid >> 5, lane = tid & 31;
    const int g = tile*8+warp, k = lane&15;
    bool valid = g < count;
    const int work = base+(valid ? g : 0);
    float adj = 0;
    float radius;
    int group;
    if constexpr (Part == Twin) {
        const ivec4 meta = reinterpret_cast<const gint4*>(view.metadata)[work];
        const fvec4 e = reinterpret_cast<const gvec4*>(view.direction)[work];
        const fvec4 env = reinterpret_cast<const gvec4*>(view.environment)[work];
        group = meta.x;
        radius = e.w;
        if (valid) adj = twin_adjoint(view,meta,e,env,lane);
    } else if constexpr (Part == Whole) {
        const ivec4 range = reinterpret_cast<const gint4*>(view.range)[work];
        group = range.x;
        if (valid) adj = group_adjoint(view,range,lane);
    } else {
        const ivec4 op = reinterpret_cast<const gint4*>(view.rad_plan)[2*work+(lane>>4)];
        group = op.x;
        // Both halves carry this same flag. Self images still contribute C*TG.
        if constexpr (Part == Base) valid &= !(op.y & 2048);
        if (valid) adj = folded_adjoint<Part == Residual>(view,op,lane);
    }
    if constexpr (Part != Twin) radius = view.grp_r[view.row->grp_base+group];
    const Offsets off = view.off;
    const gfloat* tape = view.rad_tape+group*DPA4C_V7_TAPE_STRIDE;
    float sn = 0, cs = 0, freq = 0;
    if (lane < 16) {
        sn = valid ? tape[SC+2*k] : 0;
        cs = valid ? tape[SC+2*k+1] : 0;
        freq = w[off[FREQ]+k];
        float b, db;
        bessel_from_sc(radius,freq,sn,cs,valid,b,db);
        s.ab[warp][k] = adj;
        s.cs[warp][k] = cs;
        s.b[warp][k] = b;
        if constexpr (Part != Residual) {
            s.ds[warp][k] = -freq*sn;
            s.db[warp][k] = db;
        }
    }
    __syncwarp(0xffffffffu);
    if (lane < 24) {
        const int h = bounded(lane,24);
        const gvec4* row = reinterpret_cast<const gvec4*>(w+off[RW1]+8*h);
        float l = 0, m = 0;
        #pragma nounroll
        for (int part = 0; part < 2; ++part) {
            fvec4 weights = row[part];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = 4*part+j;
                l = fmaf(weights[j],s.ab[warp][c],l);
                if constexpr (Part != Residual) m = fmaf(weights[j],s.ab[warp][8+c],m);
            }
        }
        float a = valid ? tape[PRE+h] : 0, v = valid ? tape[PRE+24+h] : 0;
        float f, d1, d2;
        if constexpr (Part == Residual) {
            silu_d01(a,f,d1);
            s.lz[warp][h] = l*(d1*v);
            s.lz[warp][24+h] = l*f;
        } else {
            float da = valid ? tape[DPRE+h] : 0, dv = valid ? tape[DPRE+24+h] : 0;
            silu_d012(a,f,d1,d2);
            float la = l*(d1*v) + m*(d2*da*v+d1*dv), lv = l*f + m*d1*da;
            s.lz[warp][h] = la;
            s.lz[warp][24+h] = lv;
            s.mz[warp][h] = m*(d1*v);
            s.mz[warp][24+h] = m*f;
            s.dh[warp][h] = fmaf(d1*da,v,f*dv);
        }
        s.h[warp][h] = f*v;
    }
}

template<RadialPart Part>
DEV void write_radial(View view, int tile, int index, float value) {
    const int pos = tile*DPA4C_V7_PRAD_STRIDE+index;
    if constexpr (Part == Residual) value = view.base_grad[pos]+value;
    view.prad[pos] = value;
}

template<RadialPart Part>
DEV void radial_reverse(View view, int tile, Reverse& s) {
    const int tid = threadIdx.x&255, row = tid>>4, k = tid&15;
    const gfloat* w = view.p_src;
    const Offsets off = view.off;
    const bool active = Part != Base || tile < view.row->work_tiles;
    if (active)
        radial_stage<Part>(view,w,view.row->work_base,view.row->work_count,tile,s);
    // All 24 warps meet this fence, even in the last group of three tiles.
    __syncthreads_lm();
    if (!active) return;

    // Each half-warp owns one frequency and all 48 of its hidden columns.
    // Use the taped Taylor C,S for small |z|, including exactly zero.
    float gw[3] = {}, df[3] = {};
    #pragma unroll 2
    for (int t = 0; t < 8; ++t) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int j = k+16*u;
            float l = s.lz[t][j];
            gw[u] = fmaf(s.b[t][row],l,gw[u]);
            df[u] = fmaf(s.cs[t][row],l,df[u]);
            if constexpr (Part != Residual) {
                float m = s.mz[t][j];
                gw[u] = fmaf(s.db[t][row],m,gw[u]);
                df[u] = fmaf(s.ds[t][row],m,df[u]);
            }
        }
    }
    float omega = 0;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        int x = row*48+k+16*u;
        write_radial<Part>(view,tile,16+x,gw[u]);
        omega = fmaf(w[off[RW0]+x],df[u],omega);
    }
    #pragma unroll
    for (int mask = 8; mask; mask >>= 1)
        omega += __shfl_xor_sync(0xffffffffu,omega,mask);
    if (!k) write_radial<Part>(view,tile,row,omega);
    if (tid < 192) {
        int h = bounded(tid>>3,24), c = tid&7;
        float val = 0, der = 0;
        #pragma unroll 4
        for (int t = 0; t < 8; ++t) {
            val = fmaf(s.h[t][h],s.ab[t][c],val);
            if constexpr (Part != Residual) der = fmaf(s.dh[t][h],s.ab[t][8+c],der);
        }
        write_radial<Part>(view,tile,784+tid,Part == Residual ? val : val+der);
    }
}

union alignas(32) CompanionWork {
    CenterWork<32,true> center;
    Reverse rad[3];
};
static_assert(sizeof(CompanionWork) == 21504 && 3*A08_RAD_COMPANIONS >= A08_RAD_TILES,
              "three independent eight-warp radial tiles");

struct alignas(16) Adam {
    const gfloat *p, *m, *v;
    gfloat *dp, *dm, *dv, *grad;
    float step_size, inv_bc2;
    int flags;
};

DEV Adam optimizer(View view, int flags) {
    constexpr int stride = DPA4C_V7_BANK_STRIDE;
    const gfloat* src = view.p_src;
    gfloat* dst = view.p_dst;
    return {src, src+stride, src+2*stride, dst, dst+stride, dst+2*stride, view.grad,
            view.row->step_size, view.row->inv_bc2, flags};
}

struct State { float p, m, v; };

DEV State prefetch(const Adam& a, int x) { return {a.p[x], a.m[x], a.v[x]}; }

template<bool ProdOnly = false>
DEV float update_cached(const Adam& a, State old, int x, float g, int& bad) {
    if constexpr (!ProdOnly) if (a.flags & (SAVE_GRAD | GRAD_ONLY)) a.grad[x] = g;
    bad |= !__builtin_isfinite(g);
    if constexpr (!ProdOnly) if (a.flags & GRAD_ONLY) return old.p;
    float m = fmaf(0.9f, old.m, 0.1f*g);
    float v = fmaf(0.999f, old.v, 0.001f * (g * g));
    const float root = __musa_sqrt_f(v);
    float p = fmaf(-a.step_size, m * __musa_rcp_rn_f(fmaf(root, a.inv_bc2, 1.0e-8f)), old.p);
    bad |= !__builtin_isfinite(p) || !__builtin_isfinite(m) || !__builtin_isfinite(v);
    a.dp[x] = p; a.dm[x] = m; a.dv[x] = v;
    return p;
}

template<bool ProdOnly = false>
DEV float update(const Adam& a, int x, float g, int& bad) {
    return update_cached<ProdOnly>(a,prefetch(a,x),x,g,bad);
}

DEV void publish(View view, int slot, int bad, int* work) {
    int tid = threadIdx.x;
    bad = warp_or(bad);
    if (!(tid&31)) work[tid/32] = bad;
    __syncthreads_lm();
    if (!tid) {
        int any = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) any |= work[j];
        view.status[slot] = any;
    }
}

// Both SIMT shapes stream four adjacent columns per lane. Wide FIT uses
// two 128-thread stripes, then each thread commits two distinct weights.
struct alignas(16) FitAdj {
    alignas(16) float part[4][256];
    alignas(16) double dpart[2][4][32];
};

template<int S>
DEV void refresh(gfloat* pack, int l, int row, int col, float val) {
    pack += 2*l*96*96;
    pack[4*warp_vector<S>(row/4,col)+(row&3)] = val;
    pack[96*96+4*warp_vector<S>(col/4,row)+(col&3)] = val;
}

template<int S, bool Wide, bool ProdOnly = false>
DEV int fit_owner(View view, const Adam& a, int bid, int n, FitAdj& s) {
    int tid = threadIdx.x, bad = 0;
    constexpr int stride = 96, atom = FIT_PLANES*96;
    const Offsets off = view.off;
    const gfloat* fit = ATOM(FIT);
    constexpr int tiles = Wide ? DPA4C_V7_FIT_TILES_1W : DPA4C_V7_FIT_TILES;
    constexpr int width = Wide ? 32 : 16, cols = 96/width, lanes = width*4;
    constexpr int stripes = 256/lanes;
    if (bid < tiles) {
        int l = bid < 5*cols ? 0 : (bid < 11*cols ? 1 : 2);
        int r0 = (bid/cols-(l == 0 ? 0 : (l == 1 ? 5 : 11)))*16;
        int c0 = (bid%cols)*width, rows = l ? 96 : 70;
        int lane = tid%lanes, slice = tid/lanes, r = r0+lane/(width/4);
        float g[4] = {}, dg[4] = {};
        if (r < rows) {
            const gfloat* x = fit+(X0+l)*stride+bounded(r,rows);
            const gfloat* dz = fit+(GZ0+l)*stride+c0+(lane%(width/4))*4;
            #pragma unroll 2
            for (int i = slice; i < n; i += stripes) {
                const fvec4 z = *reinterpret_cast<const gvec4*>(dz+atom*i);
                const fvec4 t = *reinterpret_cast<const gvec4*>(dz+(TGZ0-GZ0)*stride+atom*i);
                float y = x[atom*i], dy = x[(DX0-X0)*stride+atom*i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    g[j] = fmaf(y, t[j], g[j]);
                    dg[j] = fmaf(dy, z[j], dg[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) s.part[j][tid] = g[j]+dg[j];
        __syncthreads_lm();
        #pragma nounroll
        for (int slot = tid; slot < 16*width; slot += 256) {
            int row = r0+slot/width, col = c0+slot%width;
            if (row >= rows) continue;
            int j = slot&3, k = slot/4;
            float v = s.part[j][k]+s.part[j][k+lanes];
            if constexpr (!Wide) v += s.part[j][k+128]+s.part[j][k+192];
            float val = update<ProdOnly>(a,off[W0+l*2]+row*96+col,v,bad);
            if (ProdOnly || !(a.flags & GRAD_ONLY)) refresh<S>(view.p_dst+3*DPA4C_V7_BANK_STRIDE,l,row,col,val);
        }
    } else {
        int lane = tid&31, warp = tid/32;
        int k = (bid-tiles)*32+lane, out = 0;
        double v = 0;
        if (k < 288) {
            int l = bounded(k/96,3), c = k%96;
            out = off[BIAS0+2*l]+c;
            for (int i = warp; i < n; i += 8) v += fit[(TGZ0+l)*stride+i*atom+c];
        } else if (k < 384) {
            int c = k%96;
            out = off[HEAD]+c;
            double ge = ATOM(GE_FIT)[0];
            for (int i = warp; i < n; i += 8)
                v += ge*fit[H2*stride+atom*i+c]+fit[DH2*stride+atom*i+c];
        } else if (k == 384) {
            out = off[BIAS3];
            if (!warp) v = static_cast<double>(ATOM(GE_FIT)[0])*n;
        } else if (k < 425) {
            int r = bounded(k-385,40);
            out = off[WA1]+r;
            for (int i = warp; i < n; i += 8) v += ATOM(PRO)[i*48+r];
        }
        s.dpart[warp/4][warp&3][lane] = v;
        __syncthreads_lm();
        if (!warp && k < 425) {
            double x = 0, y = 0;
            #pragma nounroll
            for (int j = 0; j < 4; ++j) {
                x += s.dpart[0][j][lane];
                y += s.dpart[1][j][lane];
            }
            update<ProdOnly>(a,out,static_cast<float>(x+y),bad);
        }
    }
    return bad;
}

struct alignas(16) PairFactor {
    alignas(16) double partial[8][16], center[3][8][8];
    alignas(16) float delta[16];
};

union alignas(32) B4Work {
    alignas(32) Reverse rad;
    alignas(16) PairFactor factor;
    alignas(16) FitAdj fit;
};

// Static payload before mcc adds its per-entry LDS overhead.
static_assert(sizeof(PairForward) == 256, "B0 LDS");
static_assert(sizeof(RoWork) == 912 && alignof(RoWork) == 16, "readout scratch");
static_assert(sizeof(Fit)+sizeof(Primal)+sizeof(Alignment)+sizeof(RoF1Persist)+sizeof(RoWork) == 4336, "B1 LDS");
static_assert(sizeof(Gather) == 96, "B2 LDS");
static_assert(sizeof(PairFactor) == 2624 && sizeof(FitAdj) == 6144, "B4 pair and fit LDS");
static_assert(sizeof(B4Work)+8*sizeof(int) == 7200, "B4 LDS");
static_assert(DPA4C_V7_PF_FIRST == DPA4C_V7_FIT_TILES+14, "B4 owners");
static_assert(DPA4C_V7_STAGE_STRIDE == 16+96 && DPA4C_V7_RAD_CTAS == (DPA4C_V7_NRAD+31)/32, "B5 coverage");

DEV void center_partials(View view, int n, const gint32* types,
                         double (&center)[3][8][8]) {
    const int tid = threadIdx.x, lane = tid&31, warp = tid >> 5;
    double u = 0, v = 0, z = 0;
    for (int i = tid/8; i < n; i += 32) {
        int t = types[i];
        const double g = ATOM(PRO)[48*i+40+(tid&7)];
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

// Match the former eight-warp order by pairing stripes w and w+8 first.
template<int W>
DEV float stripe(const float (&sums)[16][36], int c) {
    return sums[W][c]+sums[W+8][c];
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
DEV void pair_factor(View view, const gfloat* w, int pair, int n, int T,
                     const gint32* types, PairFactor& s) {
    const int tid = threadIdx.x, lane = tid&31, warp = tid >> 5, c = tid&15;
    const int a = pair/T, b = pair-a*T;
    const gfloat* pf = view.pf+pair*DPA4C_V7_PF_STRIDE;
    gfloat* stage = view.pf_stage+pair*DPA4C_V7_STAGE_STRIDE;
    double sum = 0;
    #pragma unroll 2
    for (int i = tid/16; i < n; i += 16) {
        if (types[i] == a) sum += ATOM(PPF)[(i*T+b)*16+c];
    }
    sum += shfl_xor_f64(sum, 16);
    if (lane < 16) s.partial[warp][c] = sum;
    if (!pair) center_partials(view,n,types,s.center);
    __syncthreads_lm();
    if (!pair && tid < 24)
        view.te_center[tid] = sum_stripes(s.center[bounded(tid/8,3)], tid&7);
    if (tid < 16) {
        const double g = sum_stripes(s.partial, c);
        const float d = static_cast<float>(g*pf[DERIV+c]);
        s.delta[c] = d;
        stage[c] = d;
        // The residual embedding path needs d(beta) before the tanh derivative.
        if (c >= 8) (view.te_center+A_PF_BETA)[pair*8+(c&7)] = g;
    }
    __syncthreads_lm();
    if (tid < 48) {
        int h = bounded(tid,48);
        const gvec4* row = reinterpret_cast<const gvec4*>(w+view.off[PW1]+h*16);
        float grad = pair_hidden_adjoint(row,s.delta);
        stage[16+h] = grad*pf[JG+h];
        stage[16+48+h] = grad*pf[JV+h];
    }
}

template<int S, bool Wide, RadialPart Part = Whole, bool ProdOnly = false>
DEV void owners4(View view, int T, int flags) {
    if (view.row->bad) return;
    alignas(32) __shared__ B4Work scratch;
    constexpr int first = Wide ? DPA4C_V7_PF_FIRST_1W : DPA4C_V7_PF_FIRST;
    // Keep every inactive radial tile behind the fit and pair owners.
    const int cta = blockIdx.x;
    int bid = cta;
    if constexpr (!ProdOnly)
        bid = (flags & PAIR_ONLY) ? cta+first : (flags & RAD_ONLY) ? cta+first+T*T : cta;
    if (bid < first) {
        Adam a = optimizer(view,flags);
        int bad = fit_owner<S,Wide,ProdOnly>(view,a,bid,view.row->n_real,scratch.fit);
        if (ProdOnly || !(flags & GRAD_ONLY)) {
            if constexpr (Part == Residual) {
                const int lane = threadIdx.x & 31;
                // B0 initialized this owner. All reporting warps write the same bit.
                if (warp_or(bad) && !lane) view.status[bid] = 1;
            } else {
                alignas(16) __shared__ int votes[8];
                publish(view,bid,bad,votes);
            }
        }
    } else if (bid < first+T*T) {
        pair_factor(view,view.p_src,bid-first,view.row->n_real,T,view.type+view.row->type_off,scratch.factor);
    } else {
        const int tile = bid-first-T*T;
        if (tile < view.row->work_tiles)
            radial_reverse<Part>(view,tile,scratch.rad);
    }
}

// Each pair of warps reads two contiguous 48-element halves. All 32
// lanes reduce, including the 16 lanes without a second element. Only
// the even warp owns the direct and residual embedding contributions.
template<int T>
DEV double embedding_grad(View view, int t, int c, int side, int lane) {
    constexpr int stride = DPA4C_V7_STAGE_STRIDE;
    const gfloat* w = view.p_src+view.off[PW0]+c*96;
    const gfloat* stage = view.pf_stage+16;
    const gdouble* beta = view.te_center+A_PF_BETA;
    const bool leader = !side && !lane;
    double part = leader ? view.te_center[t*8+c] : 0.0;
    #pragma unroll
    for (int other = 0; other < T; ++other) {
        const int p = t*T+other, q = other*T+t;
        if (leader) part += beta[p*8+c]+beta[q*8+c];
        const int h = side*48+lane;
        part += double(stage[p*stride+h])*double(w[h]);
        part += double(stage[q*stride+h])*double(w[8*96+h]);
        if (lane < 16) {
            const int j = side*48+32+(lane&15);
            part += double(stage[p*stride+j])*double(w[j]);
            part += double(stage[q*stride+j])*double(w[8*96+j]);
        }
    }
    return sum_32_f64(part);
}

// RAD and TE have disjoint CTA ranges. PW0 and PW1 need no LMS.
template<bool WarpRad>
union alignas(16) Fast5 {
    float sums[16][36];
    double emb_sum[8][2];
    double side1[4];
};
template<>
union alignas(16) Fast5<true> {
    double side1[4];  // TE only. Warp-owned RAD needs no cross-warp communication.
};
static_assert(sizeof(Fast5<false>) == 2304 && sizeof(Fast5<true>) == 32, "fast B5 LMS");

// Each octet owns one adjacent pair of partials. Only octet zero
// updates Adam, but all 32 lanes participate in both shuffles.
template<bool Wide61>
DEV float fanout_sum(const float (&sums)[16][36], int c, int h) {
    const int j = 2*h;
    float a = sums[j][c], b = sums[j+1][c];
    if constexpr (!Wide61) {
        a += sums[j+8][c];
        b += sums[j+9][c];
    }
    float u = a+b;
    u += __shfl_xor_sync(0xffffffffu,u,8);
    u += __shfl_xor_sync(0xffffffffu,u,16);
    return u;
}

// All three-type routes feed b0_t3. Publish the owner's exact Adam result
// to the same tentative bank, skipping the 16 frequencies and RW1.
template<bool Pack, bool ProdOnly = false>
DEV void update_radial(const Adam& a, State old, int dst, unsigned column, float g, int& bad) {
    const float p = update_cached<ProdOnly>(a,old,dst,g,bad);
    if constexpr (Pack) {
        if constexpr (!ProdOnly) if (a.flags & GRAD_ONLY) return;
        const unsigned i = column-16;
        if (i < 768) {
            const unsigned k = i/48;
            a.dp[RW0_PACK+4*((k>>2)*48+i%48)+(k&3)] = p;
        }
    }
}

// A warp folds eight consecutive radial stripes in ascending binary order.
template<int Threads, int Stripes, bool Fanout, bool Pack, bool ProdOnly>
DEV void radial5(View view, int flags, float (&sums)[16][36], int& bad) {
    constexpr int Vectors = Threads/Stripes, Columns = Vectors*4;
    static_assert(Vectors == 4 && Stripes == 64 && DPA4C_V7_NRAD == 61*Columns, "radial geometry");
    const int tid = threadIdx.x, h = tid/Vectors, v = tid&(Vectors-1);
    const int x0 = blockIdx.x*Columns, col = x0+4*v;
    const int warp = tid>>5, lane = tid&31;
    const int dest_col = Fanout ? 8*warp+(lane&7) : tid;
    const int dst = view.off[FREQ]+bounded(x0+dest_col,DPA4C_V7_NRAD);
    const bool owner = (Fanout ? warp < 2 && lane < 8 : tid < Columns)
                       && x0+dest_col < DPA4C_V7_NRAD;
    State old = {};
    if (owner) old = prefetch(optimizer(view,flags),dst);
    const int tiles = view.row->work_tiles;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (col < DPA4C_V7_NRAD) {
        const auto* rows = reinterpret_cast<const gvec4*>(view.prad+bounded(col,DPA4C_V7_NRAD));
        #pragma unroll 2
        for (int r = h; r < tiles; r += Stripes) {
            const fvec4 q = rows[r*(DPA4C_V7_PRAD_STRIDE/4)];
            a0 += q.x; a1 += q.y; a2 += q.z; a3 += q.w;
        }
    }
    #pragma unroll
    for (int mask = 4; mask <= 16; mask *= 2) {
        a0 += __shfl_xor_sync(0xffffffffu,a0,mask);
        a1 += __shfl_xor_sync(0xffffffffu,a1,mask);
        a2 += __shfl_xor_sync(0xffffffffu,a2,mask);
        a3 += __shfl_xor_sync(0xffffffffu,a3,mask);
    }
    if (!(h&7)) {
        const int row = h>>3;
        sums[row][4*v] = a0;
        sums[row][4*v+1] = a1;
        sums[row][4*v+2] = a2;
        sums[row][4*v+3] = a3;
    }
    __syncthreads_lm();
    if constexpr (Fanout) {
        if (warp < 2) {
            const float grad = fanout_sum<true>(sums,dest_col&15,lane>>3);
            if (owner) update_radial<Pack,ProdOnly>(optimizer(view,flags),old,dst,x0+dest_col,grad,bad);
        }
    } else if (owner) {
        const int c = tid&(Columns-1);
        float lo = (sums[0][c]+sums[1][c])+(sums[2][c]+sums[3][c]);
        float hi = (sums[4][c]+sums[5][c])+(sums[6][c]+sums[7][c]);
        update_radial<Pack,ProdOnly>(optimizer(view,flags),old,dst,x0+dest_col,lo+hi,bad);
    }
}

// radial5 first folds stripes within groups of eight, then folds eight groups.
// Pairing (2*l,2*l+1) removes the first level. XOR 1,2 finish each group,
// and XOR 4,8,16 reproduce the three levels previously read from LMS.
template<int T, bool PackRW0 = (T == 3)>
DEV void warp_radial5(View view, int& bad) {
    typedef float pair2 __attribute__((ext_vector_type(2), aligned(8), may_alias));
    typedef pair2 gpair2 __attribute__((address_space(1)));
    const int tid = threadIdx.x, lane = tid&31;
    const int c0 = 16*int(blockIdx.x)+2*(tid>>5);
    const int column = c0+(lane&1), dst = view.off[FREQ]+column;
    State old = {};
    if (lane < 2) old = prefetch(optimizer(view,0),dst);
    const auto* rows = reinterpret_cast<const gpair2*>(view.prad+c0);
    constexpr int stride = DPA4C_V7_PRAD_STRIDE/2;
    const int tiles = view.row->work_tiles;
    pair2 even = {}, odd = {};
    #pragma nounroll
    for (int r = 2*lane; r < tiles; r += 64) {
        even += rows[r*stride];
        if (r+1 < tiles) odd += rows[(r+1)*stride];
    }
    float a = even.x+odd.x, b = even.y+odd.y;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask *= 2) {
        a += __shfl_xor_sync(0xffffffffu,a,mask);
        b += __shfl_xor_sync(0xffffffffu,b,mask);
    }
    // Both owners take lane zero's exact operand order, including NaN payloads.
    b = __shfl_sync(0xffffffffu,b,0);
    if (lane < 2) update_radial<PackRW0,true>(optimizer(view,0),old,dst,column,lane ? b : a,bad);
}

DEV void report_bad5(View view, int bad, int lane) {
    if (warp_or(bad) && !lane) {
        atomicOr(reinterpret_cast<unsigned*>(reinterpret_cast<uintptr_t>(view.bad)), 1u);
        atomicOr(reinterpret_cast<unsigned*>(reinterpret_cast<uintptr_t>(view.status+DPA4C_V7_FINAL_STATUS)), 1u);
    }
}

DEV void advance5(View view) {
    view.bank[0] = view.row->bank ^ 1;
    view.step[0] = view.row->raw_step+1;
}

enum class B5Path { Base, Warp, Coal };

// Keep both FP64 side sums until the single conversion at the Adam input.
template<int Owners, int T, bool Fanout, int Threads = 512, int Stripes = 16,
         B5Path Path = B5Path::Base, bool PackRW0 = (T == 3)>
DEV void owners5(View view, int flags, int p5) {
    static_assert(T >= 1 && T <= 3, "active types");
    constexpr bool WarpRad = Path == B5Path::Warp;
    constexpr bool Compact = WarpRad || Path == B5Path::Coal;
    constexpr bool ProdOnly = Compact;
    alignas(16) __shared__ Fast5<WarpRad> scratch;
    constexpr bool Control = Threads == 512;
    constexpr int Width = Control ? 256 : Threads;
    constexpr int Columns = Control ? 32 : 4*Threads/Stripes;
    constexpr int pw0 = (DPA4C_V7_NRAD+Columns-1)/Columns;
    constexpr int pw1 = pw0+1536/Width, te = pw1+768/Width;
    constexpr int inactive = te+(Control ? T : Compact ? 2*T : 8*T);
    constexpr int commit = Compact ? inactive+DPA4C_V7_B5_INACTIVE(T) : 0;
    static_assert(!Compact || commit == DPA4C_V7_B5_COMMIT(T), "compact B5 grid");
    const int tid = threadIdx.x, bid = blockIdx.x, lane = tid&31, warp = tid >> 5;
    if (view.row->bad) {
        if (bid == commit && !tid && (ProdOnly || !(flags & GRAD_ONLY))) view.step[0] = view.row->raw_step+1;
        return;
    }
    if constexpr (Compact) {
        // The next B0 observes the tentative bank after all B5 sticky writes.
        if (bid == commit) {
            if (!warp) {
                int fault = 0;
                for (int k = lane; k < Owners; k += 32) fault |= view.status[k];
                report_bad5(view,fault,lane);
                if (!lane) advance5(view);
            }
            return;
        }
    }
    const Offsets off = view.off;
    int bad = 0, out = 0;
    float grad = 0;
    bool active = false;
    if (bid < pw0) {
        if constexpr (Control) {
            const int tiles = view.row->work_tiles;
            const int x = bid*32+lane;
            const int c = 8*warp+(lane&7);
            const int dest = Fanout ? bid*32+c : x;
            const bool owner = (Fanout ? warp < 4 && lane < 8 : !warp) && dest < DPA4C_V7_NRAD;
            const int dst = off[FREQ]+bounded(dest,DPA4C_V7_NRAD);
            State old = {};
            // Keep only the three owner values live across the unrolled PRAD loop.
            // Materialize the Adam scales at the update.
            if (owner) old = prefetch(optimizer(view,flags),dst);
            float v = 0;
            if (x < DPA4C_V7_NRAD) {
                const gfloat* rows = view.prad+x;
                #pragma unroll 8
                for (int r = warp; r < tiles; r += 16) v += rows[r*DPA4C_V7_PRAD_STRIDE];
            }
            auto& sums = scratch.sums;
            sums[warp][lane] = v;
            __syncthreads_lm();
            if constexpr (Fanout) {
                if (warp < 4) {
                    const float g = fanout_sum<false>(sums,c&31,lane>>3);
                    if (owner) update_cached(optimizer(view,flags),old,dst,g,bad);
                }
            } else if (owner) {
                float lo = (stripe<0>(sums,lane)+stripe<1>(sums,lane))
                         + (stripe<2>(sums,lane)+stripe<3>(sums,lane));
                float hi = (stripe<4>(sums,lane)+stripe<5>(sums,lane))
                         + (stripe<6>(sums,lane)+stripe<7>(sums,lane));
                update_radial<PackRW0>(optimizer(view,flags),old,dst,dest,lo+hi,bad);
            }
        } else if constexpr (WarpRad) {
            warp_radial5<T,PackRW0>(view,bad);
        } else {
            radial5<Threads,Stripes,Fanout,PackRW0,ProdOnly>(view,flags,scratch.sums,bad);
        }
    } else if (bid >= te && bid < inactive) {
        if constexpr (Control) {
            const int t = bounded(bid-te,T), c = warp >> 1, side = warp & 1;
            const double part = embedding_grad<T>(view,t,c,side,lane);
            if (!lane) scratch.emb_sum[c][side] = part;
            __syncthreads_lm();
            active = !lane && !side;
            if (active) {
                grad = static_cast<float>(scratch.emb_sum[c][0]+scratch.emb_sum[c][1]);
                out = off[TE]+8*view.type_ids[t]+c;
            }
        } else if constexpr (Compact) {
            const int t = bounded((bid-te)>>1,T), j = warp>>1, side = warp&1;
            const int c = 4*((bid-te)&1)+j;
            const double part = embedding_grad<T>(view,t,c,side,lane);
            if (!lane && side) scratch.side1[j] = part;
            __syncthreads_lm();
            active = !lane && !side;
            if (active) {
                grad = static_cast<float>(part+scratch.side1[j]);
                out = off[TE]+8*view.type_ids[t]+c;
            }
        } else {
            const int t = bounded((bid-te)>>3,T), c = (bid-te)&7;
            double p0 = 0;
            if (warp < 2) {
                const double part = embedding_grad<T>(view,t,c,warp&1,lane);
                if (!warp) p0 = part;
                else if (!lane) scratch.emb_sum[0][1] = part;
            }
            __syncthreads_lm();
            active = !tid;
            if (active) {
                const double p1 = scratch.emb_sum[0][1];
                grad = static_cast<float>(p0+p1);
                out = off[TE]+8*view.type_ids[t]+c;
            }
        }
    } else if (tid < Width) {
        active = true;
        if (bid < pw1) {
            const int x = (bid-pw0)*Width+tid;
            const int k = (x*683) >> 16, h = x-k*96;
            const gfloat* emb = view.p_src+off[TE]+(k&7);
            const gfloat* stage = view.pf_stage+16+h;
            #pragma unroll
            for (int a = 0; a < T; ++a) {
                #pragma unroll
                for (int b = 0; b < T; ++b) {
                    const int p = a*T+b;
                    const float e = emb[8*view.type_ids[k < 8 ? a : b]];
                    grad = fmaf(e,stage[p*DPA4C_V7_STAGE_STRIDE],grad);
                }
            }
            out = off[PW0]+x;
        } else if (bid < te) {
            const int x = (bid-pw1)*Width+tid;
            #pragma unroll
            for (int p = 0; p < T*T; ++p)
                grad = fmaf(view.pf[p*DPA4C_V7_PF_STRIDE+HIDDEN+(x>>4)],
                            view.pf_stage[p*DPA4C_V7_STAGE_STRIDE+(x&15)],grad);
            out = off[PW1]+x;
        } else if constexpr (WarpRad) {
            // Two CTAs cover up to 128 embedding rows. Inactive rows still
            // advance their Adam moments, including rows 64..127.
            constexpr int stride = DPA4C_V7_B5_INACTIVE(T)*(Width/8);
            #pragma nounroll
            for (int row = (bid-inactive)*(Width/8)+tid/8; row < p5; row += stride) {
                if (row != view.type_ids[0] && row != view.type_ids[1])
                    update<true>(optimizer(view,0),off[TE]+8*row+(tid&7),0.0f,bad);
            }
            active = false;
        } else {
            const int row = (bid-inactive)*(Width/8)+tid/8;
            active = row < p5;
            #pragma unroll
            for (int t = 0; t < T; ++t) active &= row != view.type_ids[t];
            out = off[TE]+8*bounded(row,p5)+(tid&7);
        }
    }
    if (active) update<ProdOnly>(optimizer(view,flags),out,grad,bad);
    if constexpr (!ProdOnly) if (flags & GRAD_ONLY) return;
    if constexpr (!Compact) {
        if (!bid && !warp) {
            for (int k = lane; k < Owners; k += 32) bad |= view.status[k];
        }
    }
    report_bad5(view,bad,lane);
    if constexpr (!Compact) if (!bid && !tid) advance5(view);
}

#if V7_TU == 4 || V7_TU >= 6
template<int Rows>
struct alignas(32) Spatial {
    float b[Rows][16], db[Rows][16], cs[Rows][16], ds[Rows][16];
    float lz[Rows][48], mz[Rows][48];
    float h[Rows][24], dh[Rows][24], ab[Rows][16];
};

// The two halves of the old XOR-16 reduction now live in one lane.
// Round the two dr*g products independently, just as in sum_angular.
DEV float angular_pair(float x, float y) {
    float s = x+y;
    s += __shfl_xor_sync(0xffffffffu,s,8);
    s += __shfl_xor_sync(0xffffffffu,s,4);
    return s;
}

DEV void direction16(View view, int i, int pair, int k,
                     float c, float dc, float dr, float c4, float dc4, float dr4,
                     float c0, float dc0, float dr0, float& a, float& d) {
    const gfloat* gr = ATOM(G_RED)+i*48;
    const gfloat* tg = ATOM(TG)+i*40;
    const float g = gr[k], g4 = gr[k+16];
    const float x = angular_pair(fmaf(c,tg[8+k],dc*g),fmaf(c4,tg[24+k],dc4*g4));
    const float y = angular_pair(dr*g,dr4*g4);
    if (k < 8) {
        const float g0 = gr[32+k];
        const float x0 = fmaf(c0,tg[k],dc0*g0), y0 = dr0*g0;
        const float gamma = view.pf[pair*DPA4C_V7_PF_STRIDE+k];
        a += gamma*(k < 4 ? x+x0 : x0);
        d += gamma*(k < 4 ? y+y0 : y0);
    }
}

DEV float twin_adjoint16(View view, ivec4 meta, fvec4 e, fvec4 env, int k) {
    const int i = meta.y, j = meta.z, l = 1+(k>>2);
    float dx = 0, dy = 0, dz = 0;
    if (!(meta.w & SELF_IMAGE)) {
        const gfloat* qi = ATOM(Q)+3*i;
        const gfloat* qj = ATOM(Q)+3*j;
        dx = qi[0]-qj[0]; dy = qi[1]-qj[1]; dz = qi[2]-qj[2];
    }
    const float su = project(e,dx,dy,dz);
    float dk, dp, dk4, dp4;
    const float c = tangent(l,e,env,dx,dy,dz,su,dk,dp);
    const float c4 = tangent(l+4,e,env,dx,dy,dz,su,dk4,dp4);
    const float dk0 = env.y*su, dp0 = env.x*su;
    float a = 0, d = 0;
    direction16(view,i,meta.w&15,k,c,dk,dp,c4,dk4,dp4,env.x,dk0,dp0,a,d);
    // Keep every lane in the full-mask shuffles even for mixed self/twin warps.
    const float chi = l <= 3 ? -1.0f : 1.0f;
    float ar = a, dr = d;
    direction16(view,j,(meta.w>>4)&15,k,chi*c,chi*dk,chi*dp,c4,dk4,dp4,
                env.x,dk0,dp0,ar,dr);
    const bool twin = meta.w & CERTIFIED;
    const float deriv = __shfl_sync(0xffffffffu,twin ? dr : d,(threadIdx.x&16)+(k&7));
    return k < 8 ? (twin ? ar : a) : deriv;
}

template<int Rows>
DEV void basis16(View view, Spatial<Rows>& s, int t, int k, bool live,
                 const gfloat* tape, float radius) {
    const float sn = live ? tape[SC+2*k] : 0, cs = live ? tape[SC+2*k+1] : 0;
    const float freq = view.p_src[view.off[FREQ]+k];
    float b, db;
    bessel_from_sc(radius,freq,sn,cs,live,b,db);
    s.b[t][k] = b;
    s.db[t][k] = db;
    s.cs[t][k] = cs;
    s.ds[t][k] = -freq*sn;
}

template<int Rows>
DEV void spatial_stage(View view, int tile, Spatial<Rows>& s) {
    const int tid = threadIdx.x, row = tid>>4, k = tid&15;
    const int base = view.row->work_base, left = view.row->work_count-tile*Rows;
    const auto* meta = reinterpret_cast<const gint4*>(view.metadata);
    const auto* dir = reinterpret_cast<const gvec4*>(view.direction);
    const bool live = row < left;
    const int work = base+(live ? tile*Rows+row : 0);
    const ivec4 m = meta[work];
    const fvec4 e = dir[work], env = reinterpret_cast<const gvec4*>(view.environment)[work];
    const gfloat* tape = view.rad_tape+m.x*DPA4C_V7_TAPE_STRIDE;
    const float adj = twin_adjoint16(view,m,e,env,k);
    s.ab[row][k] = live ? adj : 0;
    basis16(view,s,row,k,live,tape,e.w);
    __syncwarp(0xffffffffu);
    // Keep the 24 hidden channels with their producer. A flattened 256-lane
    // schedule would need a second CTA fence between AB and the gate products.
    #pragma nounroll
    for (int h = k; h < 24; h += 16) {
        const gvec4* weights = reinterpret_cast<const gvec4*>(view.p_src+view.off[RW1]+8*h);
        float l = 0, d = 0;
        #pragma nounroll
        for (int p = 0; p < 2; ++p) {
            const fvec4 w = weights[p];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                l = fmaf(w[j],s.ab[row][4*p+j],l);
                d = fmaf(w[j],s.ab[row][8+4*p+j],d);
            }
        }
        const float a = live ? tape[PRE+h] : 0, v = live ? tape[PRE+24+h] : 0;
        const float da = live ? tape[DPRE+h] : 0, dv = live ? tape[DPRE+24+h] : 0;
        float f, d1, d2;
        silu_d012(a,f,d1,d2);
        s.lz[row][h] = l*(d1*v) + d*(d2*da*v+d1*dv);
        s.lz[row][24+h] = l*f + d*d1*da;
        s.mz[row][h] = d*(d1*v);
        s.mz[row][24+h] = d*f;
        s.h[row][h] = f*v;
        s.dh[row][h] = fmaf(d1*da,v,f*dv);
    }
}

template<int Rows, class Scratch>
DEV void accumulate_w0(const Scratch& s, float (&gw)[3], float (&df)[3]) {
    const int tid = threadIdx.x, row = tid>>4, k = tid&15;
    #pragma unroll 2
    for (int t = 0; t < Rows; ++t) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int j = k+16*u;
            const float l = s.lz[t][j], m = s.mz[t][j];
            gw[u] = fmaf(s.db[t][row],m,fmaf(s.b[t][row],l,gw[u]));
            df[u] = fmaf(s.ds[t][row],m,fmaf(s.cs[t][row],l,df[u]));
        }
    }
}

DEV void write_w0(View view, int tile, const float (&gw)[3], const float (&df)[3]) {
    const int tid = threadIdx.x, row = tid>>4, k = tid&15;
    float omega = 0;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int x = row*48+k+16*u;
        write_radial<Twin>(view,tile,16+x,gw[u]);
        omega = fmaf(view.p_src[view.off[RW0]+x],df[u],omega);
    }
    #pragma unroll
    for (int mask = 8; mask; mask >>= 1)
        omega += __shfl_xor_sync(0xffffffffu,omega,mask);
    if (!k) write_radial<Twin>(view,tile,row,omega);
}

template<int Rows, class Scratch>
DEV void accumulate_w1(const Scratch& s, float& val, float& der) {
    const int tid = threadIdx.x, h = bounded(tid>>3,24), c = tid&7;
    #pragma unroll 4
    for (int t = 0; t < Rows; ++t) {
        val = fmaf(s.h[t][h],s.ab[t][c],val);
        der = fmaf(s.dh[t][h],s.ab[t][8+c],der);
    }
}
#endif

} // namespace

// Pre-bias the geometry once per entry from the immutable step record.
template<bool HasRows = true>
DEV void bind_geometry(DirectView& view) {
    bind_bank(view,view.row->bank);
    view.type += view.row->type_off;
    if constexpr (HasRows) view.rows += view.row->rows_off;
    view.div += view.row->div_off;
    view.cs += view.row->cs_off;
}

// --- TU 7: Certified Wave-7H All-64r Inline A01/G06 + G06 B0-P (7 kernels, strict 0-ULP) ---
namespace {

// ---------------------------------------------------------------------------
// B0: Certified G06 B0-P (+0.196 us) & Ported A01 B0-P (PW1 LMS Staging)
// ---------------------------------------------------------------------------
struct alignas(16) PairForwardW6 {
    alignas(16) float hidden[48];
    alignas(16) float pw1[48*16];
};
union alignas(16) B0WorkW6 {
    PairForwardW6 pair;
    float basis[8][2][16];
};
static_assert(sizeof(PairForwardW6) == 3264 && sizeof(B0WorkW6) <= 4096, "B0 W6 <= 4KiB LMS");

DEV void pair_forward_w6(View view, const gfloat* w, int pair, int T, PairForwardW6& s) {
    const int tid = threadIdx.x, c = tid&7, slice = (tid>>3)&3;
    const Offsets off = view.off;
    gfloat* pf = view.pf + pair*DPA4C_V7_PF_STRIDE;
    float emb = 0, shift_base = 0;
    if (tid < 192) {
        const int lane = tid&31;
        if (lane < 16) {
            const int type = lane < 8 ? pair/T : pair%T;
            emb = w[8*view.type_ids[type]+c];
        }
        shift_base = emb+__shfl_xor_sync(0xffffffffu,emb,8);
        const int h = bounded(tid>>5,6)*8+c;
        const gfloat* row = w+off[PW0]+h;
        float g = 0, v = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 4*slice+j;
            const float x = __shfl_sync(0xffffffffu,emb,k);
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
    } else {
        const int j = tid-192;
        const gvec4* src = reinterpret_cast<const gvec4*>(w+off[PW1]);
        fvec4* dst = reinterpret_cast<fvec4*>(s.pw1);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int v = j+64*k;
            dst[v] = src[v];
        }
    }
    __syncthreads_lm();
    if (tid < 32) {
        float scale = 0, shift = 0;
        const float* row = s.pw1+c;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int k = 12*slice+j;
            const float hk = s.hidden[k];
            scale = fmaf(hk, row[16*k], scale);
            shift = fmaf(hk, row[16*k+8], shift);
        }
        scale += __shfl_xor_sync(0xffffffffu, scale, 8);
        shift += __shfl_xor_sync(0xffffffffu, shift, 8);
        scale += __shfl_xor_sync(0xffffffffu, scale, 16);
        shift += __shfl_xor_sync(0xffffffffu, shift, 16);
        if (!slice) {
            const float a = __musa_tanh_f(0.1f*scale), b = __musa_tanh_f(0.1f*shift);
            pf[GAMMA+c] = 1.0f+a;
            pf[SHIFT+c] = shift_base+b;
            pf[DERIV+c] = 0.1f*(1.0f-a*a);
            pf[DERIV+8+c] = 0.1f*(1.0f-b*b);
        }
    }
}

DEV void radial_forward_g06_w6(View view, int tile, int plane, float (*basis)[2][16]) {
    const int lane = threadIdx.x&31, warp = threadIdx.x>>5, idx = tile*8+warp;
    if (idx >= view.row->reserved[PUB_COUNT]) return;
    const bool owner = idx < view.row->groups;
    const uvec2 hdr = view.publication[view.row->reserved[PUB_BASE]+idx];
    const float radius = __builtin_bit_cast(float,hdr.x);
    const int d0 = int(hdr.y&65535u), d1 = int(hdr.y>>16);
    const gfloat* w = view.p_src;
    const Offsets off = view.off;
    gfloat* tape = view.rad_tape+(owner ? idx : 0)*DPA4C_V7_TAPE_STRIDE;
    if (lane < 16) {
        float b, db, cs, sn;
        bessel_eval<true>(radius,w[off[FREQ]+lane],true,b,db,cs,sn);
        if (owner) {
            tape[SC+2*lane] = sn;
            tape[SC+2*lane+1] = cs;
        }
        basis[warp][0][lane] = b;
        basis[warp][1][lane] = db;
    }
    __syncwarp(0xffffffffu);
    float z = 0, v = 0, dz = 0, dv = 0;
    const auto* a = reinterpret_cast<const gvec4*>(w+RW0_PACK)+(lane < 24 ? lane : 0);
    #pragma unroll 2
    for (int panel = 0; panel < 4; ++panel) {
        const fvec4 u = a[48*panel], y = a[48*panel+24];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 4*panel+j;
            const float x = basis[warp][0][k], dx = basis[warp][1][k];
            z = fmaf(x,u[j],z); v = fmaf(x,y[j],v);
            dz = fmaf(dx,u[j],dz); dv = fmaf(dx,y[j],dv);
        }
    }
    float hidden = 0, tangent = 0;
    if (lane < 24) {
        if (owner) {
            tape[PRE+lane] = z; tape[PRE+24+lane] = v;
            tape[DPRE+lane] = dz; tape[DPRE+24+lane] = dv;
        }
        float f, df;
        silu_d01(z,f,df);
        hidden = f*v;
        tangent = fmaf(df*dz,v,f*dv);
    }
    float val = 0, der = 0;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int h = j*4+(lane>>3);
        const float weight = w[off[RW1]+j*32+lane];
        val = fmaf(__shfl_sync(0xffffffffu,hidden,h),weight,val);
        der = fmaf(__shfl_sync(0xffffffffu,tangent,h),weight,der);
    }
    val += __shfl_xor_sync(0xffffffffu,val,8);
    der += __shfl_xor_sync(0xffffffffu,der,8);
    val += __shfl_xor_sync(0xffffffffu,val,16);
    der += __shfl_xor_sync(0xffffffffu,der,16);
    if (lane < 16) {
        const int j = (lane>>2)*plane*4+(lane&3);
        const float x = lane&8 ? der : val;
        view.jet[j+4*d0] = x;
        if (d1 != d0) view.jet[j+4*d1] = x;
        if (!idx) view.jet[j+4*(plane-1)] = x;
    }
}

// ---------------------------------------------------------------------------
// Shared 6-Lane Parallel RO_fwd / RO_bwd Helpers (Certified 0-ULP in W7C/D/E/F/G)
// ---------------------------------------------------------------------------
DEV float anti_comp_w7(Sym a, Sym b, int c) {
    if (c == 0) return 2.0f*dot({a.xx,a.xy,a.xz}, {b.xx,b.xy,b.xz});
    if (c == 1) return 2.0f*dot({a.xy,a.yy,a.yz}, {b.xy,b.yy,b.yz});
    if (c == 2) return 2.0f*dot({a.xz,a.yz,a.zz}, {b.xz,b.yz,b.zz});
    if (c == 3) return dot({a.xx,a.xy,a.xz}, {b.xy,b.yy,b.yz}) + dot({a.xy,a.yy,a.yz}, {b.xx,b.xy,b.xz});
    if (c == 4) return dot({a.xy,a.yy,a.yz}, {b.xz,b.yz,b.zz}) + dot({a.xz,a.yz,a.zz}, {b.xy,b.yy,b.yz});
    return dot({a.xx,a.xy,a.xz}, {b.xz,b.yz,b.zz}) + dot({a.xz,a.yz,a.zz}, {b.xx,b.xy,b.xz});
}

template<bool Mix, class R>
DEV void cubic_grad_6l_w7(const R& rp, const RoWork& w, ReverseScratch& tmp, int lane, int k) {
    const int c = lane < 6 ? lane : 0;
    const XYZ h = cubic_weights(w.g, k);
    const float p0 = rp.product[0].e[c][0], p1 = rp.product[1].e[c][0], p2 = rp.product[2].e[c][0];
    const float a = dot(h, {p0, p2, p1});
    const float xx = __shfl_sync(0xffffffffu, a, 0);
    const float yy = __shfl_sync(0xffffffffu, a, 1);
    const float zz = __shfl_sync(0xffffffffu, a, 2);
    if (lane == 3) tmp.cubic[0][k] = (TraceScale*2.0f*Inv2)*a;
    else if (lane == 4) tmp.cubic[1][k] = (TraceScale*2.0f*Inv2)*a;
    else if (lane == 2) tmp.cubic[2][k] = (TraceScale*Inv6)*fmaf(2.0f, zz, -(xx+yy));
    else if (lane == 5) tmp.cubic[3][k] = (TraceScale*2.0f*Inv2)*a;
    else if (lane == 0) tmp.cubic[4][k] = (TraceScale*Inv2)*(xx-yy);
    if constexpr (Mix) {
        const XYZ dh = cubic_weights(w.dg, k);
        const float d0 = w.dproduct[0].e[c][0], d1 = w.dproduct[1].e[c][0], d2 = w.dproduct[2].e[c][0];
        const float da = dot(dh, {p0, p2, p1}) + dot(h, {d0, d2, d1});
        const float dxx = __shfl_sync(0xffffffffu, da, 0);
        const float dyy = __shfl_sync(0xffffffffu, da, 1);
        const float dzz = __shfl_sync(0xffffffffu, da, 2);
        if (lane == 3) tmp.cubic[0][k+2] = (TraceScale*2.0f*Inv2)*da;
        else if (lane == 4) tmp.cubic[1][k+2] = (TraceScale*2.0f*Inv2)*da;
        else if (lane == 2) tmp.cubic[2][k+2] = (TraceScale*Inv6)*fmaf(2.0f, dzz, -(dxx+dyy));
        else if (lane == 5) tmp.cubic[3][k+2] = (TraceScale*2.0f*Inv2)*da;
        else if (lane == 0) tmp.cubic[4][k+2] = (TraceScale*Inv2)*(dxx-dyy);
    }
}

template<bool Mix, class R, class Div>
DEV void readout_pre_lw(int lw, int lane, const float* mb, const float* dmb, const float* dd,
                        const gfloat* mean, const gfloat* invs, const gfloat* emb,
                        const Div* div_p, const Alignment& a, R& rp, float* out) {
    if (lw == 2) {
        if (lane < 8) {
            out[fit_idx(lane)] = (Mix ? dmb[lane] : mb[lane]-mean[lane])*invs[lane];
            out[fit_idx(62+lane)] = Mix ? 0.0f : (emb[lane]-mean[62+lane])*invs[62+lane];
        }
        if (!lane) out[fit_idx(60)] = Mix ? dd[0]*invs[60] : (div_p[0]-mean[60])*invs[60];
    }
    if (lw == 0 && !lane) out[fit_idx(61)] = Mix ? dd[1]*invs[61] : (div_p[1]-mean[61])*invs[61];
    if (lw == 3 && lane < 26) out[fit_idx(70+lane)] = 0.0f;

    if (lw == 0 && lane < 12) {
        const int co = lane>>2, j = lane&3;
        const float* mr = mb+8+co*4;
        rp.v[co][j] = ag5_dot4(mr,a.at1[j]);
        if constexpr (Mix) {
            const float* d = dmb+8+co*4;
            rp.dv[co][j] = ag5_dot4(d,a.at1[j]);
        }
    }
    if (lw == 1) {
        if (lane < 20) {
            const int mc = lane>>2, j = lane&3;
            const float* mr = mb+20+mc*4;
            rp.t2[mc][j] = ag5_dot4(mr,a.at2[j]);
            if constexpr (Mix) {
                const float* d = dmb+20+mc*4;
                rp.dt2[mc][j] = ag5_dot4(d,a.at2[j]);
            }
        }
        __syncwarp(0xffffffffu);
        if (lane < 10) {
            const int k = lane/5, mc = lane%5;
            (k ? rp.q : rp.p)[mc] = ag5_dot4(rp.t2[mc],a.wt[k]);
            if constexpr (Mix) {
                (k ? rp.dq : rp.dp)[mc] = ag5_dot4(rp.dt2[mc],a.wt[k]);
            }
        }
    }
}

template<bool Mix, class R>
DEV void readout_post_lw(int lw, int lane, const gfloat* mean, const gfloat* invs,
                         R& rp, RoWork& w, float* out) {
    constexpr float sqrt2 = 1.4142135623730951f;
    if (lw == 2 && lane < 10) {
        const int i = ro_tri_i(lane), j = ro_tri_j(lane);
        float d;
        if constexpr (Mix) {
            d = (rp.dv[0][i]*rp.v[0][j] + rp.v[0][i]*rp.dv[0][j])
              + (rp.dv[1][i]*rp.v[1][j] + rp.v[1][i]*rp.dv[1][j])
              + (rp.dv[2][i]*rp.v[2][j] + rp.v[2][i]*rp.dv[2][j]);
        } else d = rp.v[0][i]*rp.v[0][j] + rp.v[1][i]*rp.v[1][j] + rp.v[2][i]*rp.v[2][j];
        if (i != j) d *= sqrt2;
        out[fit_idx(8+lane)] = (Mix ? d : d-mean[8+lane])*invs[8+lane];
    } else if (lw == 3 && lane < 10) {
        const int i = ro_tri_i(lane), j = ro_tri_j(lane);
        float d = 0;
        #pragma unroll
        for (int h = 0; h < 5; ++h) {
            if constexpr (Mix) d += rp.dt2[h][i]*rp.t2[h][j] + rp.t2[h][i]*rp.dt2[h][j];
            else d += rp.t2[h][i]*rp.t2[h][j];
        }
        if (i != j) d *= sqrt2;
        out[fit_idx(18+lane)] = (Mix ? d : d-mean[18+lane])*invs[18+lane];
    } else if (lw < 2) {
        constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
        if (lane < 4) {
            const int k = lw, j = lane&3;
            const Vec5& pk = k ? rp.q : rp.p;
            const float Q_xy = pk[0]*inv_s2, Q_yz = pk[1]*inv_s2, Q_xz = pk[3]*inv_s2;
            const float Q_xx = -pk[2]*inv_s6 + pk[4]*inv_s2, Q_yy = -pk[2]*inv_s6 - pk[4]*inv_s2, Q_zz = 2.0f*pk[2]*inv_s6;
            save_Q(rp.Q[k],j,Q_xx,Q_yy,Q_zz,Q_xy,Q_yz,Q_xz);
            const float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
            const float ux = Q_xx*vx + Q_xy*vy + Q_xz*vz;
            const float uy = Q_xy*vx + Q_yy*vy + Q_yz*vz;
            const float uz = Q_xz*vx + Q_yz*vy + Q_zz*vz;
            rp.u_probe[k][j][0] = ux; rp.u_probe[k][j][1] = uy; rp.u_probe[k][j][2] = uz; rp.u_probe[k][j][3]=0.0f;
            const int qb = 52+4*k+j;
            if constexpr (Mix) {
                const Vec5& dpk = k ? rp.dq : rp.dp;
                const float dQ_xy = dpk[0]*inv_s2, dQ_yz = dpk[1]*inv_s2, dQ_xz = dpk[3]*inv_s2;
                const float dQ_xx = -dpk[2]*inv_s6 + dpk[4]*inv_s2, dQ_yy = -dpk[2]*inv_s6 - dpk[4]*inv_s2, dQ_zz = 2.0f*dpk[2]*inv_s6;
                save_Q(rp.dQ[k],j,dQ_xx,dQ_yy,dQ_zz,dQ_xy,dQ_yz,dQ_xz);
                const float dvx = rp.dv[0][j], dvy = rp.dv[1][j], dvz = rp.dv[2][j];
                const float dux = dQ_xx*vx + dQ_xy*vy + dQ_xz*vz + Q_xx*dvx + Q_xy*dvy + Q_xz*dvz;
                const float duy = dQ_xy*vx + dQ_yy*vy + dQ_yz*vz + Q_xy*dvx + Q_yy*dvy + Q_yz*dvz;
                const float duz = dQ_xz*vx + dQ_yz*vy + dQ_zz*vz + Q_xz*dvx + Q_yz*dvy + Q_zz*dvz;
                rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy; rp.du_probe[k][j][2] = duz; rp.du_probe[k][j][3]=0.0f;
                out[fit_idx(qb)] = (2.0f*(dux*ux + duy*uy + duz*uz))*invs[qb];
            } else out[fit_idx(qb)] = (ux*ux + uy*uy + uz*uz - mean[qb])*invs[qb];
        }
        __syncwarp(0xffffffffu);
        if (lane < 10) {
            const int pair = lane, k = lw;
            const int i = ro_tri_i(pair), j = ro_tri_j(pair), slot = 28+2*pair+k;
            const float sc = i == j ? -0.4472135954999579f : -0.6324555320336759f;
            if constexpr (Mix) {
                const float d = (rp.dv[0][i]*rp.u_probe[k][j][0] + rp.v[0][i]*rp.du_probe[k][j][0])
                              + (rp.dv[1][i]*rp.u_probe[k][j][1] + rp.v[1][i]*rp.du_probe[k][j][1])
                              + (rp.dv[2][i]*rp.u_probe[k][j][2] + rp.v[2][i]*rp.du_probe[k][j][2]);
                out[fit_idx(slot)] = sc*d*invs[slot];
            } else {
                const float d = rp.v[0][i]*rp.u_probe[k][j][0] + rp.v[1][i]*rp.u_probe[k][j][1] + rp.v[2][i]*rp.u_probe[k][j][2];
                out[fit_idx(slot)] = (d*sc - mean[slot])*invs[slot];
            }
        }
    } else if (lw == 4 || lw == 5) {
        if (lane < 2) {
            const int k = lw-4;
            const Sym r = stf(k ? rp.q : rp.p);
            const Sym rr = square(r);
            if (!lane) rp.product[k].put(rr);
            Sym drr{};
            if constexpr (Mix) {
                drr = anti(r, stf(k ? rp.dq : rp.dp));
                if (!lane) w.dproduct[k].put(drr);
            }
            const int slot = 48+2*k+lane;
            const float scale = (lane == k ? 1.0f : 1.7320508075688772f)*TraceScale;
            const Sym x = stf(lane ? rp.q : rp.p);
            if constexpr (Mix) {
                const Sym dx = stf(lane ? rp.dq : rp.dp);
                out[fit_idx(slot)] = scale*(trace_product(drr,x)+trace_product(rr,dx))*invs[slot];
            } else out[fit_idx(slot)] = (scale*trace_product(rr,x)-mean[slot])*invs[slot];
        }
    } else if (lw == 6 && lane < 6) {
        const Sym p = stf(rp.p), q = stf(rp.q);
        rp.product[2].e[lane][0] = anti_comp_w7(p, q, lane);
        if constexpr (Mix)
            w.dproduct[2].e[lane][0] = anti_comp_w7(stf(rp.dp), q, lane) + anti_comp_w7(p, stf(rp.dq), lane);
    }
}

template<bool Mix, class R, class G>
DEV void reverse_phase_a_lw(int lw, int lane, const R& rp, RoWork& w, ReverseScratch& tmp, Cartesian& cart,
                            const float* mb, const float* dd, float inv0, G* gr, float* out) {
    if (lw == 9) {
        if constexpr (Mix) {
            if (lane < 8) out[lane] = (w.dg[lane]-gr[32+lane]*dd[0])*inv0;
        } else {
            const float dot0 = sum_8(lane < 8 ? w.g[lane]*mb[lane] : 0.0f);
            if (lane < 8) gr[32+lane] = out[32+lane] = w.g[lane]*inv0;
            if (lane >= 10 && lane < 16) gr[32+lane] = out[32+lane] = 0.0f;
            if (!lane) gr[40] = out[40] = (w.g[60]-dot0*inv0)*(0.5f*inv0);
        }
    } else if (lw <= 3) {
        if (lw < 2) cartesian_probe<Mix,false>(rp,w,cart,lw,lane);
        else cartesian_probe<Mix,true>(rp,w,cart,lw-2,lane);
    } else if (lw == 4 && lane < 12) {
        float g = 0, dg = 0;
        gram_grad<Mix>(rp,w,lane/4,lane&3,g,dg);
        w.gram[lane] = g;
        if constexpr (Mix) w.dgram[lane] = dg;
    } else if (lw == 5 && lane < 20) {
        const int j = lane&3, h = lane/4;
        float lo = 0, hi = 0, dg = 0;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int sl = 18+ro_sym_pair(j,m);
            const float f = m == j ? 2.0f : 1.4142135623730951f;
            const float c = w.g[sl]*f, v = rp.t2[h][m];
            if (m < 2) lo += c*v;
            else hi += c*v;
            if constexpr (Mix) dg += (w.dg[sl]*f)*v + c*rp.dt2[h][m];
        }
        tmp.tensor[0][lane] = lo;
        tmp.tensor[1][lane] = hi;
        if constexpr (Mix) tmp.dtensor[lane] = dg;
    } else if (lw == 6 || lw == 7) {
        cubic_grad_6l_w7<Mix>(rp,w,tmp,lane,lw-6);
    }
}

DEV void reverse_primal_lw(int lane, const Alignment& a, const RoWork& w, const ReverseScratch& tmp,
                           Cartesian& cart, const float* mb, float inv1, gfloat* gr, float* gred) {
    float g, unused = 0;
    angular_grad<false>(a,w,tmp,cart,lane,g,unused);
    const float* weights = lane < 12 ? a.a1[lane&3] : a.a2[lane&3];
    float gm = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        gm += __shfl_sync(0xffffffffu,g,(lane&28)+j)*weights[j];
    gr[lane] = gred[lane] = gm*inv1;
    const float dot1 = sum_32(gm*mb[8+lane]);
    if (lane == 1) gr[41] = gred[41] = (w.g[61]-dot1*inv1)*(0.5f*inv1);
}

DEV void reverse_mixed_lw(int lw, int lane, const Alignment& a, const RoF3Persist& rp, const RoWork& w,
                          const ReverseScratch& tmp, Cartesian& cart,
                          const float* mb, const float* dmb, gfloat* po) {
    if (lw < 2) {
        const bool live = (lane < 12) == (lw == 0);
        float g = 0, dg = 0;
        if (live) {
            angular_grad<true>(a,w,tmp,cart,lane,g,dg);
        }
        const int col=lane&3,r=(lane>>2)&3;
        float val=0.f;
        const float x=mb[8+lane], dx=dmb[8+lane];
        if(!lw) {
            #pragma unroll
            for(int h=0;h<3;h++){
                const float gy=__shfl_sync(0xffffffffu,dg,4*h+col);
                val=fmaf(__shfl_sync(0xffffffffu,x,4*h+r),gy,val);
            }
            #pragma unroll
            for(int h=0;h<3;h++){
                const float gy=__shfl_sync(0xffffffffu,g,4*h+col);
                val=fmaf(__shfl_sync(0xffffffffu,dx,4*h+r),gy,val);
            }
        }else{
            #pragma unroll
            for(int h=0;h<5;h++){
                const int u=12+4*h+col,v=12+4*h+r;
                const float a=__shfl_sync(0xffffffffu,dg,u),b=__shfl_sync(0xffffffffu,g,u);
                val+=pro_pair(__shfl_sync(0xffffffffu,x,v),__shfl_sync(0xffffffffu,dx,v),a,b);
            }
        }
        if(lane<16)po[16*lw+lane]=val;
    } else {
        const int j=lane&3,k=lw-2;
        float term=0.f;
        if(lane<20){
            const int h=lane>>2;
            term=pro_pair(rp.t2[h][j],rp.dt2[h][j],
                          probe_grad<true>(w,tmp,k,h),probe_grad<false>(w,tmp,k,h));
        }
        float wp=0.f;
        #pragma unroll
        for(int h=0;h<5;++h)wp+=__shfl_sync(0xffffffffu,term,4*h+j);
        if(lane<4)po[32+2*j+k]=wp;
    }
}

template<int Types, class G>
DEV void reverse_nofence_w7b(View view, int i, const Alignment& a, PostEdge& s,
                             Moments& m, const G* gr, float inv1) {
    const int warp = threadIdx.x>>5, lane = threadIdx.x&31;
    if (warp < 3)
        return reverse_mixed_lw(warp,lane,a,s.rp,s.work,s.fit.rev,s.fit.cart,m.m,m.dm,ATOM(PRO)+48*i);
    const unsigned t = warp-19u;
    if (t >= Types) return;
    const int row = i*Types+t;
    EarlySlots partial;
    partial.issue(view,row,t,m,gr);
    float unused, dg;
    angular_grad<true>(a,s.work,s.fit.rev,s.fit.cart,lane,unused,dg);
    const float* weights = lane < 12 ? a.a1[lane&3] : a.a2[lane&3];
    float dgm = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        dgm += __shfl_sync(0xffffffffu,dg,(lane&28)+j)*weights[j];
    const float tg = (dgm-gr[lane]*m.dd[1])*inv1;
    if (!t) {
        if (lane < 8) ATOM(TG)[40*i+lane] = m.tg[lane];
        ATOM(TG)[40*i+8+lane] = tg;
    }
    partial.emit_angular(ATOM(PPF)+16*row,tg);
}

// ---------------------------------------------------------------------------
// B1: Exact Inline A01 pkt_round4 (65r) + Pure ti/div Trim (<=64r) + Exact Inline G06 b1_o (64r)
// ---------------------------------------------------------------------------
DEV void octet_force_round4_w7e(View view, int i, int plane, const float* gr, int pitch, const float* pf) {
    const int tid = threadIdx.x, edge = tid>>3, h = tid&7, base = tid&24;
    const gint32* rows = view.rows+3*i;
    const int lo = rows[0], degree = rows[3]-lo;
    const bool live = (edge&~3) < degree;
    const int slot = edge < degree ? edge : 0;
    const int e = lo+slot-view.rows[0];
    fvec4 u = {}, env = {};
    float jv = 0, jd = 0;
    if (live) {
        u = reinterpret_cast<const gvec4*>(view.ev_f)[lo+slot];
        const int idx = ((h>>2)*plane+e)*4+(h&3);
        jv = view.jet[idx];
        jd = view.jet[idx+8*plane];
        env = reinterpret_cast<const gvec4*>(view.env_edge)[lo+slot];
    }
    __syncthreads_lm();
    if (!live) return;
    const unsigned meta = metadata(u);
    const float* pair = pf+16*((meta>>8)&3);
    const float r = fmaf(pair[h],jv,pair[8+h]), dr = pair[h]*jd;
    const float p0 = sum_8(gr[32+h]*r), q0 = sum_8(gr[32+h]*dr);
    const float p = octet_dot(gr+4*h,r,base), q = octet_dot(gr+4*h,dr,base);
    float unused;
    const float b = angular(h+1,u,0,0,0,unused);
    const float k = env.w-(h < 3 ? env.z : 2*env.z);
    const float radial = sum_8(b*fmaf(k,p,(env.x*env.x)*q));
    const float sp = SQ3*p;
    const float ax = __shfl_sync(0xffffffffu,(h==7?-sp:sp)*u.y,base+(h==0?3:h==1?7:4));
    const float bx = __shfl_sync(0xffffffffu,(h==5?-p:sp)*u.x,base+(h==0?5:h==1?3:6));
    const float cx = __shfl_sync(0xffffffffu,h==5?(-p)*u.y:sp*u.z,base+(h==0?6:h==1?5:0));
    const float ex = __shfl_sync(0xffffffffu,h==7?sp*u.x:h==5?(2.0f*p)*u.z:sp*u.z,base+(h==0?7:h==1?4:5));
    const float scalar = __shfl_sync(0xffffffffu,p0,base);
    const float slope = __shfl_sync(0xffffffffu,q0,base);
    const float rad = __shfl_sync(0xffffffffu,radial,base);
    if (h < 3 && edge < degree) {
        float t;
        {
            #pragma clang fp contract(off)
            t = !h ? ((p+0.f)+(0.f+ax))+((0.f+bx)+(cx+ex))
              : h == 1 ? ((0.f+p)+(0.f+bx))+((ex+cx)+(0.f+ax))
                       : ((0.f+0.f)+(p+0.f))+((ax+ex)+(bx+0.f));
        }
        const float axis = !h ? u.x : h == 1 ? u.y : u.z;
        const float fa = force_component(axis,t,env,scalar,slope,rad,gr[40],gr[41]);
        view.rec_f[h*pitch+e] = int(meta&255) == i ? 0.0f : fa;
    }
}

template<bool Trim64>
DEV void b1_a01_pkt_round4_body(View view, int plane, int pitch) {
    alignas(16) __shared__ Fit fit;
    alignas(16) __shared__ Primal m;
    alignas(16) __shared__ Alignment a;
    alignas(16) __shared__ RoF1Persist rp;
    alignas(16) __shared__ RoWork work;
    alignas(16) __shared__ float pkt[80];
    const int i = blockIdx.x;
    if (i >= view.row->n_real) return;
    const int tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const int ti = Trim64 ? 0 : view.type[i];
    load_alignment(view,view.p_src,a,tid);
    const unsigned word = tid-32u;
    if (word < 48) pkt[word] = pair_word(view,48*(Trim64 ? view.type[i] : ti)+word);
    else if (word < 75) pkt[word] = view.cs[i*27+(word-48)];
    else if (word < 77) pkt[word] = view.div[i*2+(word-75)];
    {
        const int t = warp>>3, g = warp&7;
        const gint32* ptr = view.rec+4+t;
        const int lo = ptr[0], count = ptr[1]-lo;
        const int begin = view.rec[t], end = view.rec[t+1];
        if (g < 6) warp_moments<1,4>(view,lo,count,plane,g < 2 ? 0 : g-1,g == 1 ? 4 : 0,m.sums[t],begin,end);
        else warp_moments<2,4>(view,lo,count,plane,2*g-7,0,m.sums[t],begin,end);
    }
    __syncthreads_lm();
    const unsigned storez = tid-96u;
    if (storez < 120u) ATOM(Z)[i*120+storez] = m.sums[storez/40][storez%40];
    const int idx = moment_index(tid);
    if (idx < 40) normalize_b1<16>(idx,3,0,m,pkt,pkt+48,pkt+75);
    __syncwarp(0xffffffffu);
    const gfloat* emb = (!Trim64 || warp == 2) ? (view.p_src+view.off[TE]+8*view.type_ids[Trim64 ? view.type[i] : ti]) : nullptr;
    readout_pre_lw<false>(warp,lane,m.m,nullptr,nullptr,view.mean,view.invs,emb,pkt+75,a,rp,fit.io);
    __syncthreads_lm();
    readout_post_lw<false>(warp,lane,view.mean,view.invs,rp,work,fit.io);
    if (tid >= 256 && tid < 296) ATOM(MOM)[i*40+tid-256] = m.m[tid-256];
    __syncthreads_lm();
    Panel panel;
    fitting<false,8,false,true>(view,i,ti,fit,work,panel);
    gfloat* gr = ATOM(G_RED)+48*i;
    const float inv0 = warp == 9 ? 1.0f/pkt[75] : 0.0f;
    reverse_phase_a_lw<false>(warp,lane,rp,work,fit.rev,fit.cart,m.m,nullptr,inv0,gr,m.gred);
    __syncthreads_lm();
    if (warp == 0)
        reverse_primal_lw(lane,a,work,fit.rev,fit.cart,m.m,1.0f/pkt[76],gr,m.gred);
    else if (warp == 1)
        energy_head<8>(view,fit,i,Trim64 ? view.type[i] : ti);
    octet_force_round4_w7e(view,i,plane,m.gred,pitch,pkt);
}

template<bool Issued = false>
DEV float o_directed(View view, const float* pkt, const float* gr, int pair_id,
                     int record, int group, int plane, float k0 = 0, float k1 = 0) {
    const int lane = threadIdx.x&31, c = lane&3;
    float u = 0, v = 0, g0 = 0;
    if (lane < 8) {
        const float* pair = pkt+16*(pair_id&1);
        const int idx = ((lane>>2)*plane+group)*4+c;
        u = fmaf(pair[lane], view.jet[idx], pair[8+lane]);
        v = pair[lane]*view.jet[idx+8*plane];
        g0 = gr[32+lane];
    }
    const float g = gr[lane];
    float p = g*__shfl_sync(0xffffffffu, u, c);
    float q = g*__shfl_sync(0xffffffffu, v, c);
    p += __shfl_xor_sync(0xffffffffu, p, 2);
    q += __shfl_xor_sync(0xffffffffu, q, 2);
    p += __shfl_xor_sync(0xffffffffu, p, 1);
    q += __shfl_xor_sync(0xffffffffu, q, 1);
    const float p0 = sum_8(g0*u), q0 = sum_8(g0*v);
    const int src = lane >= 3 && lane < 27 ? 4*(lane/3-1) : 0;
    p = __shfl_sync(0xffffffffu, p, src);
    q = __shfl_sync(0xffffffffu, q, src);
    float force = 0;
    if constexpr (Issued) {
        (void)record;
        if (lane < 27) force = fmaf(k0, lane < 3 ? p0 : p, k1*(lane < 3 ? q0 : q));
        else if (lane < 30) force = fmaf(k0, gr[40], k1*gr[41]);
    } else {
        (void)k0; (void)k1;
        const gfloat* kp = view.kp+record*60;
        if (lane < 27) {
            force = fmaf(kp[lane], lane < 3 ? p0 : p, kp[27+lane]*(lane < 3 ? q0 : q));
        } else if (lane < 30) {
            const int axis = bounded(lane-27,3);
            force = fmaf(kp[54+axis], gr[40], kp[57+axis]*gr[41]);
        }
    }
    force += __shfl_sync(0xffffffffu, force, (lane+15)&31);
    float tail = __shfl_sync(0xffffffffu, force, (lane+9)&31);
    if (lane < 6) force += tail;
    tail = __shfl_sync(0xffffffffu, force, (lane+6)&31);
    if (lane < 3) force += tail;
    force += __shfl_sync(0xffffffffu, force, (lane+3)&31);
    return force;
}

// Exact inline 64r G06 B1 crown (W7E/W7F verified 64r!)
DEV void b1_g06_o_body(View view, int plane) {
    const int i = blockIdx.x, tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    if (i >= view.row->n_real) return;
    const int ti = view.type[i];
    alignas(16) __shared__ Fit fit;
    alignas(16) __shared__ Primal m;
    alignas(16) __shared__ Alignment a;
    alignas(16) __shared__ RoF1Persist rp;
    alignas(16) __shared__ RoWork work;
    alignas(16) __shared__ float pkt[52];
    const unsigned word = tid-640u;
    if (word < 32) pkt[word] = pair_word(view,32*ti+word);
    else if (word < 50) pkt[word] = view.cs[i*18+(word-32)];
    else if (word < 52) pkt[word] = view.div[2*i+(word-50)];
    load_alignment(view,view.p_src,a,tid-736u);
    {
        const int t = warp/10, g = warp%10;
        if (t < 2) {
            const auto* p = center<32>(view,i);
            const int tile = p->tile[t];
            warp_moments<1,4>(view,tile,int(p->tile[t+1])-tile,plane,g < 2 ? 0 : g-1,g == 1 ? 4 : 0,
                              m.sums[t],p->row[t],p->row[t+1]);
        }
    }
    __syncthreads_lm();
    const unsigned storez = tid-96u;
    if (storez < 80) ATOM(Z)[i*80+storez] = m.sums[storez/40][storez%40];
    const int idx = moment_index(tid);
    if (idx < 40) normalize_b1<16>(idx,2,0,m,pkt,pkt+32,pkt+50);
    __syncwarp(0xffffffffu);
    const float* div_p = pkt+50;
    const gfloat* emb = view.p_src+view.off[TE]+8*view.type_ids[ti];
    readout_pre_lw<false>(warp,lane,m.m,nullptr,nullptr,view.mean,view.invs,emb,div_p,a,rp,fit.io);
    __syncthreads_lm();
    readout_post_lw<false>(warp,lane,view.mean,view.invs,rp,work,fit.io);
    if (tid >= 256 && tid < 296) ATOM(MOM)[i*40+tid-256] = m.m[tid-256];
    __syncthreads_lm();
    Panel panel;
    fitting<false,8,false,true>(view,i,ti,fit,work,panel);
    gfloat* gr = ATOM(G_RED)+48*i;
    if (warp == 8) energy_head<8>(view,fit,i,ti);
    reverse_phase_a_lw<false>(warp,lane,rp,work,fit.rev,fit.cart,m.m,nullptr,__musa_rcp_rn_f(div_p[0]),gr,m.gred);
    __syncthreads_lm();
    if (warp == 0)
        reverse_primal_lw(lane,a,work,fit.rev,fit.cart,m.m,__musa_rcp_rn_f(div_p[1]),gr,m.gred);
    const DirectedLead dir = issue_directed(view,i,warp,lane);
    __syncthreads_lm();
    const auto* cp = center<32>(view,i);
    const int lo = cp->row[0], degree = cp->row[2]-lo;
    if (warp < degree && int(dir.packed&255) != i) {
        const int tj = (dir.packed>>8)&3;
        const float v = o_directed<true>(view,pkt,m.gred,tj,0,lo+warp,plane,dir.k,dir.p);
        if (lane < 3) view.rec_f[3*(lo+warp)+lane] = v;
    }
    #pragma nounroll
    for (int j = warp+24; j < degree; j += 24) {
        const unsigned h = cp->edge[j].j_type_group;
        if (int(h&255) == i) continue;
        const float v = o_directed(view,pkt,m.gred,(h>>8)&3,view.row->rec_base+lo+j,lo+j,plane);
        if (lane < 3) view.rec_f[3*(lo+j)+lane] = v;
    }
}

// ---------------------------------------------------------------------------
// B3: Exact Inline 64r A01 r64_pkt & G06 r64_pre (W7F verified 64r!)
// ---------------------------------------------------------------------------
DEV void stage_edge_a01_w7b(View view, int i, int plane, int lo, int degree, int tid, float (&edge)[96][36]) {
    const int b = tid>>3, c = tid&7, base = tid&24;
    const bool live = b < degree;
    const int slot_b = live ? b : 0;
    const fvec4 u = reinterpret_cast<const gvec4*>(view.ev_f)[lo+slot_b];
    const fvec4 env = reinterpret_cast<const gvec4*>(view.env_edge)[lo+slot_b];
    const int j = metadata(u)&255;
    float dq = 0.0f;
    if (j != i && c < 3) dq = ATOM(Q)[3*i+c] - ATOM(Q)[3*j+c];
    const float dx = __shfl_sync(0xffffffffu, dq, base);
    const float dy = __shfl_sync(0xffffffffu, dq, base+1);
    const float dz = __shfl_sync(0xffffffffu, dq, base+2);
    if (!live) return;
    const float su = project(u,dx,dy,dz);
    float dk, dp;
    tangent(c+1,u,env,dx,dy,dz,su,dk,dp);
    float* row = edge[b];
    row[c+1] = dk;
    row[c+10] = dp;
    if (!c) {
        const float k0 = env.y*su;
        row[0] = k0;
        row[9] = env.x*su;
        row[18] = (2.0f*env.x)*k0;
        row[19] = (4.0f*(env.x*env.x)*env.x)*k0;
    }
    const int slot = lo+b-view.u_rows[0];
    const int idx = ((c>>2)*plane+slot)*4+(c&3);
    row[20+c] = view.jet[idx];
    row[28+c] = view.jet[idx+8*plane];
}

DEV void stage_edge_g06_w7e(View view, int i, int plane, int lo, int degree, int tid, float (&edge)[32][36]) {
    const int b = tid>>3, c = tid&7, base = tid&24;
    const int slot = b < degree ? b : 0;
    const int j = center<32>(view,i)->edge[slot].j_type_group&255;
    float q = 0.0f;
    if (c < 3) q = ATOM(Q)[3*i+c] - ATOM(Q)[3*j+c];
    const float dx = __shfl_sync(0xffffffffu, q, base);
    const float dy = __shfl_sync(0xffffffffu, q, base+1);
    const float dz = __shfl_sync(0xffffffffu, q, base+2);
    if (b >= degree) return;
    const int e = lo+b;
    const gfloat* kp = view.kp+(view.row->rec_base+e)*60;
    float* r = edge[b];
    r[c] = dot3(kp+3*c, dx, dy, dz);
    r[9+c] = dot3(kp+27+3*c, dx, dy, dz);
    if (!c) { r[8] = dot3(kp+24, dx, dy, dz); r[17] = dot3(kp+51, dx, dy, dz); }
    if (c < 2) r[18+c] = dot3(kp+54+3*c, dx, dy, dz);
    const int k = ((c>>2)*plane+e)*4+(c&3);
    r[20+c] = view.jet[k];
    r[28+c] = view.jet[k+8*plane];
}

DEV void b3_a01_r64_pkt_body(View view, int T, int plane) {
    const int i = blockIdx.x, tid = threadIdx.x;
    if (i >= view.row->n_real) return;
    const int ti = view.type[i], slice = (tid&31)/4, col = (tid>>5)*4+(tid&3);
    const gint32* row_p = view.u_rows+i*T;
    const int lo = row_p[0], degree = row_p[T]-lo;
    alignas(16) __shared__ CenterWork<96,true> sc;
    alignas(16) __shared__ float pkt[52];
    load_alignment(view,view.p_src,sc.a,tid-736u);
    if (tid >= 728) sc.m.m[tid-728] = ATOM(MOM)[i*40+tid-728];
    if (tid == 767) sc.m.ge = ATOM(GE_FIT)[0];
    const unsigned q0 = tid-640u;
    if (q0 < 48) pkt[q0] = pair_word(view,48*ti+q0);
    else if (q0 < 50) pkt[q0] = view.div[i*2+(q0-48)];
    if ((tid&~31) < degree*8) stage_edge_a01_w7b(view,i,plane,lo,degree,tid,sc.storage.edge);
    __syncthreads_lm();
    {
        const int warp = tid>>5;
        if (warp < T*8) {
            const int t = warp/8, w = warp%8, q = (tid>>3)&3, part = tid&7;
            const int c = w == 1 ? 4+q : q, h = w < 2 ? 0 : w-1, extra = 4*w+q;
            const int first = row_p[t]-lo+part, end = row_p[t+1]-lo;
            float a = 0, b = 0, a2 = 0, b2 = 0, aux = 0;
            #pragma unroll 2
            for (int e = first; e < end; e += 8) {
                const float* x = sc.storage.edge[e];
                const float r = x[20+c], dr = x[28+c];
                a = fmaf(x[h],r,a); b = fmaf(x[9+h],dr,b);
                if (w >= 6) { a2 = fmaf(x[h+2],r,a2); b2 = fmaf(x[11+h],dr,b2); }
                if (extra < 11) aux += x[extra < 9 ? extra : extra+9];
            }
            const float zv = sum_8(a+b);
            if (!part) sc.m.sums[t][4*w+q] = zv;
            if (w >= 6) { const float s2 = sum_8(a2+b2); if (!part) sc.m.sums[t][4*w+q+8] = s2; }
            if (w < 3) { const float cf = sum_8(aux); if (!part && extra < 11) sc.m.sums[t][40+extra] = cf; }
        }
    }
    __syncthreads_lm();
    const int idx = moment_index(tid);
    if (idx < 40) normalize_b3<16>(idx,3,sc.m,pkt,pkt+48);
    __syncwarp(0xffffffffu);
    auto& s = sc.storage.post;
    const gfloat* planes = ATOM(FIT)+i*FIT_PLANES*96;
    const unsigned gj = tid-192u;
    if (gj < 64) s.work.g[gj] = ATOM(G_DESC)[i*70+gj]*view.invs[gj];
    const unsigned hk = tid-352u;
    if (hk < 96) {
        s.saved.head_ge[hk] = view.p_src[view.off[HEAD]+hk]*sc.m.ge;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            s.saved.first[l][hk] = planes[(Z0+l)*96+hk];
            s.saved.gh0[l][hk] = planes[(GH0+l)*96+hk];
        }
    }
    stage_gred(s.fit,ATOM(G_RED)+48*i);
    readout_pre_lw<true>(tid>>5,tid&31,sc.m.m,sc.m.dm,sc.m.dd,nullptr,view.invs,nullptr,pkt+48,sc.a,s.rp,s.fit.io);
    __syncthreads_lm();
    readout_post_lw<true>(tid>>5,tid&31,nullptr,view.invs,s.rp,s.work,s.fit.io);
    Panel panel;
    const auto* packed = reinterpret_cast<const gvec4*>(view.p_src+3*DPA4C_V7_BANK_STRIDE);
    panel.load<8,16>(packed,slice,col);
    __syncthreads_lm();
    fitting<true,8,true,true>(view,i,ti,s.fit,s.work,panel,&s.saved);
    auto* gr = mixed_gred<true>(s.fit,ATOM(G_RED)+48*i);
    reverse_phase_a_lw<true>(tid>>5,tid&31,s.rp,s.work,s.fit.rev,s.fit.cart,sc.m.m,sc.m.dd,1.0f/pkt[48],gr,sc.m.tg);
    __syncthreads_lm();
    reverse_nofence_w7b<3>(view,i,sc.a,s,sc.m,gr,1.0f/pkt[49]);
}

DEV void b3_g06_r64_pre_body(View view, int plane) {
    const int i = blockIdx.x, tid = threadIdx.x;
    if (i >= view.row->n_real) return;
    const int ti = view.type[i], warp = tid>>5, lane = tid&31;
    const auto* cp = center<32>(view,i);
    const int lo = cp->row[0], degree = cp->row[2]-lo;
    alignas(16) __shared__ CenterWork<32,true> sc;
    load_alignment(view,view.p_src,sc.a,tid-736u);
    if (tid >= 728) sc.m.m[tid-728] = ATOM(MOM)[i*40+tid-728];
    if (tid == 767) sc.m.ge = ATOM(GE_FIT)[0];
    if ((tid&~31) < degree*8) stage_edge_g06_w7e(view,i,plane,lo,degree,tid,sc.storage.edge);
    __syncthreads_lm();
    if (warp < 20) {
        const int t = warp/10, w = warp%10, q = (tid>>3)&3, part = tid&7;
        const int c = w == 1 ? 4+q : q, h = w < 2 ? 0 : w-1, extra = 4*w+q;
        float a = 0, b = 0, aux = 0;
        const int first = cp->row[t]-lo+part, end = cp->row[t+1]-lo;
        #pragma unroll 2
        for (int e = first; e < end; e += 8) {
            const float* x = sc.storage.edge[e];
            a = fmaf(x[h],x[20+c],a); b = fmaf(x[9+h],x[28+c],b);
            if (extra < 11) aux += x[extra < 9 ? extra : extra+9];
        }
        const float val = sum_8(a+b);
        if (!part) sc.m.sums[t][extra] = val;
        if (w < 3) {
            const float u = sum_8(aux);
            if (!part && extra < 11) sc.m.sums[t][40+extra] = u;
        }
    } else {
        const unsigned q = tid-640u;
        if (q < 32) sc.m.sums[2][q] = pair_word(view,32*ti+q);
        else if (q < 34) sc.m.sums[2][q] = view.div[i*2+(q-32)];
    }
    __syncthreads_lm();
    const int idx = moment_index(tid);
    if (idx < 40) normalize_b3<16>(idx,2,sc.m,sc.m.sums[2],sc.m.sums[2]+32);
    __syncwarp(0xffffffffu);
    auto& s = sc.storage.post;
    const unsigned gj = tid-192u, hk = tid-352u;
    if (gj < 64) s.work.g[gj] = ATOM(G_DESC)[i*70+gj]*view.invs[gj];
    if (hk < 96) {
        const gfloat* planes = ATOM(FIT)+i*FIT_PLANES*96;
        s.saved.head_ge[hk] = view.p_src[view.off[HEAD]+hk]*sc.m.ge;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            s.saved.first[l][hk] = planes[(Z0+l)*96+hk];
            s.saved.gh0[l][hk] = planes[(GH0+l)*96+hk];
        }
    }
    const float* div_p = sc.m.sums[2]+32;
    stage_gred(s.fit,ATOM(G_RED)+48*i);
    readout_pre_lw<true>(warp,lane,sc.m.m,sc.m.dm,sc.m.dd,nullptr,view.invs,nullptr,div_p,sc.a,s.rp,s.fit.io);
    __syncthreads_lm();
    readout_post_lw<true>(warp,lane,nullptr,view.invs,s.rp,s.work,s.fit.io);
    Panel panel;
    panel.load<8,16>(reinterpret_cast<const gvec4*>(view.p_src+3*DPA4C_V7_BANK_STRIDE),lane>>2,warp*4+(lane&3));
    __syncthreads_lm();
    fitting<true,8,true,true>(view,i,ti,s.fit,s.work,panel,&s.saved);
    auto* gr = mixed_gred<true>(s.fit,ATOM(G_RED)+48*i);
    reverse_phase_a_lw<true>(warp,lane,s.rp,s.work,s.fit.rev,s.fit.cart,sc.m.m,sc.m.dd,__musa_rcp_rn_f(div_p[0]),gr,sc.m.tg);
    __syncthreads_lm();
    reverse_nofence_w7b<2>(view,i,sc.a,s,sc.m,gr,__musa_rcp_rn_f(div_p[1]));
}

// ---------------------------------------------------------------------------
// B4: Certified fitpre/b4_o + 0-Barrier XOR8/16 h_fit_owner (0 LMS, 0 CTA Bar!)
// ---------------------------------------------------------------------------
struct alignas(32) IIPairW7D {
    double partial[8][16], direct[8][8];
    float delta[16], pw[16][50];
};
static_assert(sizeof(IIPairW7D) == 4800, "IIPairW7D size");

union alignas(32) IIWorkA01 {
    Reverse rad8;
    Spatial<16> rad16;
    FitAdj fit;
    IIPairW7D factor;
};
union alignas(32) IIWorkG06 {
    Reverse rad8;
    FitAdj fit;
    IIPairW7D factor;
};
static_assert(sizeof(IIWorkA01) == 14336 && sizeof(IIWorkG06) == 7168, "IIWork sizes");

template<int T> struct W7HScratchT { using type = IIWorkG06; };
template<> struct W7HScratchT<3> { using type = IIWorkA01; };

template<int T>
DEV void ii_pair_w7d(View view, int pair, IIPairW7D& s) {
    const int tid = threadIdx.x, c = tid&15, warp = tid>>5, lane = tid&31;
    const int a = pair/T, b = pair-a*T, n = view.row->n_real;
    const auto* type = view.type+view.row->type_off;
    const auto* pf = view.pf+pair*DPA4C_V7_PF_STRIDE;
    auto* stage = view.pf_stage+pair*DPA4C_V7_STAGE_STRIDE;
    const float jg = tid < 48 ? pf[JG+tid] : 0.0f;
    const float jv = tid < 48 ? pf[JV+tid] : 0.0f;
    const float deriv = tid < 16 ? pf[DERIV+tid] : 0.0f;
    if (tid < 192) {
        const fvec4 v = reinterpret_cast<const gvec4*>(view.p_src+view.off[PW1])[tid];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s.pw[4*(tid&3)+j][tid>>2] = v[j];
    }
    double acc = 0;
    #pragma unroll 2
    for (int i = tid>>4; i < n; i += 16)
        if (type[i] == a) acc += ATOM(PPF)[(i*T+b)*16+c];
    acc += shfl_xor_f64(acc, 16);
    if (lane < 16) s.partial[warp][c] = acc;
    if (pair < 3) {
        double v = 0;
        for (int i = tid>>3; i < n; i += 32)
            v += type[i] == pair ? static_cast<double>(ATOM(PRO)[i*48+40+(tid&7)]) : 0.0;
        v += shfl_xor_f64(v, 8);
        v += shfl_xor_f64(v, 16);
        if (lane < 8) s.direct[warp][lane] = v;
    }
    __syncthreads_lm();
    if (pair < 3 && tid < 8) view.te_center[pair*8+tid] = sum_stripes(s.direct, tid);
    if (tid < 16) {
        const double g = sum_stripes(s.partial, c);
        const float d = static_cast<float>(g*deriv);
        s.delta[c] = d;
        stage[c] = d;
        if (c >= 8) (view.te_center+A_PF_BETA)[pair*8+(c&7)] = g;
    }
    __syncthreads_lm();
    if (tid < 48) {
        float lo = 0, hi = 0;
        #pragma nounroll
        for (int p = 0; p < 4; ++p) {
            const int k = 4*p;
            lo = fmaf(s.delta[k], s.pw[k][tid], lo);
            hi = fmaf(s.delta[k+1], s.pw[k+1][tid], hi);
            lo = fmaf(s.delta[k+2], s.pw[k+2][tid], lo);
            hi = fmaf(s.delta[k+3], s.pw[k+3][tid], hi);
        }
        const float g = lo+hi;
        stage[16+tid] = g*jg;
        stage[64+tid] = g*jv;
    }
}

DEV int o_fit_owner(View view, const Adam& a, int bid, int n, FitAdj& s) {
    const int tid = threadIdx.x;
    int bad = 0;
    constexpr int stride = 96, atom = FIT_PLANES*96;
    const Offsets off = view.off;
    const gfloat* fit = ATOM(FIT);
    constexpr int tiles = DPA4C_V7_FIT_TILES, width = 16, cols = 6, lanes = 64, stripes = 4;
    if (bid < tiles) {
        const int l = bid < 5*cols ? 0 : (bid < 11*cols ? 1 : 2);
        const int r0 = (bid/cols-(l == 0 ? 0 : (l == 1 ? 5 : 11)))*16;
        const int c0 = (bid%cols)*width, rows = l ? 96 : 70;
        const int lane = tid%lanes, slice = tid/lanes, r = r0+lane/4;
        float g[4] = {}, dg[4] = {};
        if (r < rows) {
            const gfloat* x = fit+(X0+l)*stride+bounded(r,rows);
            const gfloat* dz = fit+(GZ0+l)*stride+c0+(lane&3)*4;
            #pragma unroll 2
            for (int i = slice; i < n; i += stripes) {
                const fvec4 z = *reinterpret_cast<const gvec4*>(dz+atom*i);
                const fvec4 t = *reinterpret_cast<const gvec4*>(dz+(TGZ0-GZ0)*stride+atom*i);
                const float y = x[atom*i], dy = x[(DX0-X0)*stride+atom*i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    g[j] = fmaf(y, t[j], g[j]);
                    dg[j] = fmaf(dy, z[j], dg[j]);
                }
            }
        }
        State old = {};
        const int row = r0+tid/width, col = c0+tid%width;
        if (row < rows) old = prefetch(a, off[W0+l*2]+96*row+col);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s.part[j][tid] = g[j]+dg[j];
        __syncthreads_lm();
        if (row < rows) {
            const int j = tid&3, k = tid/4;
            const float v = (s.part[j][k]+s.part[j][k+64]) + (s.part[j][k+128]+s.part[j][k+192]);
            const int dst = off[W0+l*2]+row*96+col;
            const float val = update_cached<true>(a,old,dst,v,bad);
            refresh<8>(view.p_dst+3*DPA4C_V7_BANK_STRIDE,l,row,col,val);
        }
    } else {
        const int lane = tid&31, warp = tid>>5;
        const int k = (bid-tiles)*32+lane;
        int out = 0;
        double v = 0;
        if (k < 288) {
            const int l = bounded(k/96,3), c = k%96;
            out = off[BIAS0+2*l]+c;
            for (int i = warp; i < n; i += 8) v += fit[(TGZ0+l)*stride+i*atom+c];
        } else if (k < 384) {
            const int c = k%96;
            out = off[HEAD]+c;
            const double ge = ATOM(GE_FIT)[0];
            for (int i = warp; i < n; i += 8)
                v += ge*fit[H2*stride+atom*i+c]+fit[DH2*stride+atom*i+c];
        } else if (k == 384) {
            out = off[BIAS3];
            if (!warp) v = static_cast<double>(ATOM(GE_FIT)[0])*n;
        } else if (k < 425) {
            const int r = bounded(k-385,40);
            out = off[WA1]+r;
            for (int i = warp; i < n; i += 8) v += ATOM(PRO)[i*48+r];
        }
        State old = {};
        if (!warp && k < 425) old = prefetch(a,out);
        s.dpart[warp/4][warp&3][lane] = v;
        __syncthreads_lm();
        if (!warp && k < 425) {
            double x = 0, y = 0;
            #pragma nounroll
            for (int j = 0; j < 4; ++j) {
                x += s.dpart[0][j][lane];
                y += s.dpart[1][j][lane];
            }
            update_cached<true>(a,old,out,static_cast<float>(x+y),bad);
        }
    }
    return bad;
}

DEV float o_twin8(View view, ivec4 meta, fvec4 e, fvec4 env, int lane) {
    const int i = meta.y, j = meta.z, l = 1+(lane>>2);
    float dq = 0.0f;
    if (!(meta.w & SELF_IMAGE) && lane < 3) dq = ATOM(Q)[3*i+lane] - ATOM(Q)[3*j+lane];
    const float dx = __shfl_sync(0xffffffffu,dq,0);
    const float dy = __shfl_sync(0xffffffffu,dq,1);
    const float dz = __shfl_sync(0xffffffffu,dq,2);
    const float su = project(e,dx,dy,dz);
    float dk, dp;
    const float c = tangent(l,e,env,dx,dy,dz,su,dk,dp);
    const float dk0 = env.y*su, dp0 = env.x*su;
    float a = 0, d = 0;
    add_direction(view,i,meta.w&15,lane,c,dk,dp,env.x,dk0,dp0,a,d);
    if (meta.w & CERTIFIED) {
        const float chi = l <= 3 ? -1.0f : 1.0f;
        add_direction(view,j,(meta.w>>4)&15,lane,chi*c,chi*dk,chi*dp,env.x,dk0,dp0,a,d);
    }
    const float deriv = __shfl_sync(0xffffffffu,d,lane&7);
    return lane < 8 ? a : deriv;
}

template<int Rows, class S>
DEV void ii_rad_w7d(View view, int tile, S& s) {
    const int tid = threadIdx.x, k = tid&15, lane = tid&31;
    const int row = Rows == 8 ? (tid>>5) : (tid>>4);
    const int r = tile*Rows+row;
    const bool live = r < view.row->work_count;
    const int work = view.row->work_base+(live ? r : 0);
    const auto meta = reinterpret_cast<const gint4*>(view.metadata)[work];
    const auto e = reinterpret_cast<const gvec4*>(view.direction)[work];
    const auto env = reinterpret_cast<const gvec4*>(view.environment)[work];
    const auto* tape = view.rad_tape+meta.x*DPA4C_V7_TAPE_STRIDE;
    const auto* w = view.p_src;
    const int h0 = Rows == 8 ? lane : k;
    const bool take = live && h0 < 24;
    const float a0 = take ? tape[PRE+h0] : 0.0f, v0 = take ? tape[PRE+24+h0] : 0.0f;
    const float da0 = take ? tape[DPRE+h0] : 0.0f, dv0 = take ? tape[DPRE+24+h0] : 0.0f;
    const float sn = live && (Rows == 16 || lane < 16) ? tape[SC+2*k] : 0.0f;
    const float cs = live && (Rows == 16 || lane < 16) ? tape[SC+2*k+1] : 0.0f;
    float adj = 0;
    if constexpr (Rows == 8) {
        if (live) adj = twin_adjoint(view,meta,e,env,lane);
    } else {
        const float x = twin_adjoint16(view,meta,e,env,k);
        adj = live ? x : 0.0f;
    }
    if (Rows == 16 || lane < 16) {
        const float freq = w[view.off[FREQ]+k];
        float b, db;
        bessel_from_sc(e.w,freq,sn,cs,live,b,db);
        s.ab[row][k] = adj;
        s.cs[row][k] = cs;
        s.ds[row][k] = -freq*sn;
        s.b[row][k] = b;
        s.db[row][k] = db;
    }
    __syncwarp(0xffffffffu);
    #pragma nounroll
    for (int g = 0; g < (Rows == 8 ? 1 : 2); ++g) {
        const int hg = h0+16*g;
        if (hg < 24) {
            const auto* rw = reinterpret_cast<const gvec4*>(w+view.off[RW1]+8*hg);
            const float a = !g ? a0 : (live ? tape[PRE+hg] : 0.0f);
            const float v = !g ? v0 : (live ? tape[PRE+24+hg] : 0.0f);
            const float da = !g ? da0 : (live ? tape[DPRE+hg] : 0.0f);
            const float dv = !g ? dv0 : (live ? tape[DPRE+24+hg] : 0.0f);
            float f, d1, d2;
            silu_d012(a,f,d1,d2);
            float l = 0, d = 0;
            #pragma nounroll
            for (int p = 0; p < 2; ++p) {
                const fvec4 wt = rw[p];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    l = fmaf(wt[j],s.ab[row][4*p+j],l);
                    d = fmaf(wt[j],s.ab[row][8+4*p+j],d);
                }
            }
            s.lz[row][hg] = l*(d1*v)+d*(d2*da*v+d1*dv);
            s.lz[row][24+hg] = l*f+d*d1*da;
            s.mz[row][hg] = d*(d1*v);
            s.mz[row][24+hg] = d*f;
            s.h[row][hg] = f*v;
            s.dh[row][hg] = fmaf(d1*da,v,f*dv);
        }
    }
    float om[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) om[j] = w[view.off[RW0]+(tid>>4)*48+k+16*j];
    __syncthreads_lm();
    float gw[3] = {}, df[3] = {}, val = 0, der = 0;
    accumulate_w0<Rows>(s,gw,df);
    if (tid < 192) accumulate_w1<Rows>(s,val,der);
    float omega = 0;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int x = (tid>>4)*48+k+16*j;
        view.prad[tile*DPA4C_V7_PRAD_STRIDE+16+x] = gw[j];
        omega = fmaf(om[j],df[j],omega);
    }
    #pragma unroll
    for (int m = 8; m; m >>= 1) omega += __shfl_xor_sync(0xffffffffu,omega,m);
    if (!k) view.prad[tile*DPA4C_V7_PRAD_STRIDE+(tid>>4)] = omega;
    if (tid < 192) view.prad[tile*DPA4C_V7_PRAD_STRIDE+784+tid] = val+der;
}

template<int R, class Scratch>
DEV void o_rad8_g06(View view, int tile, Scratch& s) {
    const int tid = threadIdx.x, lane = tid&31, k = tid&15, row = tid>>5;
    const int r = tile*R+row;
    const bool live = r < view.row->work_count;
    const int work = view.row->work_base+(live ? r : 0);
    const ivec4 meta = reinterpret_cast<const gint4*>(view.metadata)[work];
    const fvec4 e = reinterpret_cast<const gvec4*>(view.direction)[work];
    const fvec4 env = reinterpret_cast<const gvec4*>(view.environment)[work];
    const auto* tape = view.rad_tape+meta.x*DPA4C_V7_TAPE_STRIDE;
    const auto* w = view.p_src;
    const float ab = live ? o_twin8(view,meta,e,env,lane) : 0.0f;
    if (lane < 16) {
        s.ab[row][k] = ab;
        const float sn = live ? tape[SC+2*k] : 0.0f, cs = live ? tape[SC+2*k+1] : 0.0f;
        const float freq = w[view.off[FREQ]+k];
        float b, db;
        bessel_from_sc(e.w,freq,sn,cs,live,b,db);
        s.b[row][k] = b; s.db[row][k] = db; s.cs[row][k] = cs; s.ds[row][k] = -freq*sn;
    }
    const int h = lane < 24 ? lane : 0;
    const auto* rw = reinterpret_cast<const gvec4*>(w+view.off[RW1]+8*h);
    const bool take = live && lane < 24;
    const float a = take ? tape[PRE+h] : 0.0f, v = take ? tape[PRE+24+h] : 0.0f;
    const float da = take ? tape[DPRE+h] : 0.0f, dv = take ? tape[DPRE+24+h] : 0.0f;
    float l = 0, d = 0;
    #pragma nounroll
    for (int u = 0; u < 2; ++u) {
        const fvec4 weight = rw[u];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            l = fmaf(weight[j], __shfl_sync(0xffffffffu,ab,4*u+j), l);
            d = fmaf(weight[j], __shfl_sync(0xffffffffu,ab,8+4*u+j), d);
        }
    }
    if (lane < 24) {
        float f, d1, d2;
        silu_d012(a,f,d1,d2);
        s.lz[row][h] = l*(d1*v)+d*(d2*da*v+d1*dv);
        s.lz[row][24+h] = l*f+d*d1*da;
        s.mz[row][h] = d*(d1*v); s.mz[row][24+h] = d*f;
        s.h[row][h] = f*v; s.dh[row][h] = fmaf(d1*da,v,f*dv);
    }
    float om[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) om[j] = w[view.off[RW0]+(tid>>4)*48+k+16*j];
    __syncthreads_lm();
    float gw[3] = {}, df[3] = {}, val = 0, der = 0;
    accumulate_w0<R>(s,gw,df);
    if (tid < 192) accumulate_w1<R>(s,val,der);
    float omega = 0;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int x = (tid>>4)*48+k+16*j;
        view.prad[tile*DPA4C_V7_PRAD_STRIDE+16+x] = gw[j];
        omega = fmaf(om[j],df[j],omega);
    }
    #pragma unroll
    for (int m = 8; m; m >>= 1) omega += __shfl_xor_sync(0xffffffffu,omega,m);
    if (!k) view.prad[tile*DPA4C_V7_PRAD_STRIDE+(tid>>4)] = omega;
    if (tid < 192) view.prad[tile*DPA4C_V7_PRAD_STRIDE+784+tid] = val+der;
}

template<int T>
DEV void b4_w7h_body(View view) {
    if (view.row->bad) return;
    constexpr int first = DPA4C_V7_PF_FIRST, np = T*T;
    alignas(32) __shared__ typename W7HScratchT<T>::type s;
    alignas(16) __shared__ int status_work[8];
    const int b = blockIdx.x, n = view.row->n_real;
    if (b < first) {
        const int bad = o_fit_owner(view, optimizer(view, 0), b, n, s.fit);
        publish(view,b,bad,status_work);
    } else if (b < first+np) {
        ii_pair_w7d<T>(view,b-first,s.factor);
    } else {
        const int tile = b-first-np;
        if constexpr (T == 3) {
            if (view.row->work_count <= DPA4C_V7_W24_RAD_CAP*8) {
                if (tile < view.row->work_tiles) ii_rad_w7d<8>(view,tile,s.rad8);
            } else if (tile*16 < view.row->work_count) {
                ii_rad_w7d<16>(view,tile,s.rad16);
            }
        } else {
            if (tile < view.row->work_tiles) o_rad8_g06<8>(view,tile,s.rad8);
        }
    }
}
} // namespace

namespace { namespace w14 {
DEV void radial_forward_g06_w14(View view, int tile, int plane, float (*basis)[2][16]) {
    const int lane = threadIdx.x&31, warp = threadIdx.x>>5, idx = tile*8+warp;
    if (idx >= view.row->reserved[PUB_COUNT]) return;
    const bool owner = idx < view.row->groups;
    const uvec2 hdr = view.publication[view.row->reserved[PUB_BASE]+idx];
    const float radius = __builtin_bit_cast(float,hdr.x);
    const int d0 = int(hdr.y&65535u), d1 = int(hdr.y>>16);
    const gfloat* w = view.p_src;
    const Offsets off = view.off;
    gfloat* tape = view.rad_tape+(owner ? idx : 0)*DPA4C_V7_TAPE_STRIDE;
    if (lane < 16) {
        float b, db, cs, sn;
        bessel_eval<true>(radius,w[off[FREQ]+lane],true,b,db,cs,sn);
        if (owner) {
            tape[SC+2*lane] = sn;
            tape[SC+2*lane+1] = cs;
        }
        basis[warp][0][lane] = b;
        basis[warp][1][lane] = db;
    }
    __syncwarp(0xffffffffu);
    float z = 0, v = 0, dz = 0, dv = 0;
    const auto* a = reinterpret_cast<const gvec4*>(w+RW0_PACK)+(lane < 24 ? lane : 0);
    #pragma unroll 2
    for (int panel = 0; panel < 4; ++panel) {
        const fvec4 u = a[48*panel], y = a[48*panel+24];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 4*panel+j;
            const float x = basis[warp][0][k], dx = basis[warp][1][k];
            z = fmaf(x,u[j],z); v = fmaf(x,y[j],v);
            dz = fmaf(dx,u[j],dz); dv = fmaf(dx,y[j],dv);
        }
    }
    float hidden = 0, tangent = 0;
    if (lane < 24) {
        if (owner) {
            tape[PRE+lane] = z; tape[PRE+24+lane] = v;
            tape[DPRE+lane] = dz; tape[DPRE+24+lane] = dv;
        }
        float f, df;
        silu_d01(z,f,df);
        hidden = f*v;
        tangent = fmaf(df*dz,v,f*dv);
    }
    float val = 0, der = 0;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int h = j*4+(lane>>3);
        const float weight = w[off[RW1]+j*32+lane];
        val = fmaf(__shfl_sync(0xffffffffu,hidden,h),weight,val);
        der = fmaf(__shfl_sync(0xffffffffu,tangent,h),weight,der);
    }
    val += __shfl_xor_sync(0xffffffffu,val,8);
    der += __shfl_xor_sync(0xffffffffu,der,8);
    val += __shfl_xor_sync(0xffffffffu,val,16);
    der += __shfl_xor_sync(0xffffffffu,der,16);
    if (lane < 16) {
        const int j = (lane>>2)*plane*4+(lane&3);
        const float x = lane&8 ? der : val;
        view.jet[j+4*d0] = x;
        if (d1 != d0) view.jet[j+4*d1] = x;
        if (!idx) view.jet[j+4*(plane-1)] = x;
    }
}

template<bool PackRW0>
DEV void radial5_u4(View view, float (&sums)[16][36], int& bad) {
    constexpr int Stripes = 64, Columns = 16;
    const int tid = threadIdx.x, h = tid >> 2, v = tid & 3;
    const int x0 = int(blockIdx.x) * Columns, col = x0 + 4 * v;
    const int warp = tid >> 5, lane = tid & 31;
    const int dest_col = 8 * warp + (lane & 7);
    const int dst = view.off[FREQ] + bounded(x0 + dest_col, DPA4C_V7_NRAD);
    const bool owner = warp < 2 && lane < 8 && x0 + dest_col < DPA4C_V7_NRAD;
    State old = {};
    if (owner) old = prefetch(optimizer(view, 0), dst);
    const int tiles = view.row->work_tiles;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (col < DPA4C_V7_NRAD) {
        const auto* rows = reinterpret_cast<const gvec4*>(view.prad + bounded(col, DPA4C_V7_NRAD));
        constexpr int qstride = DPA4C_V7_PRAD_STRIDE / 4;
        int r = h;
        #pragma nounroll
        for (; r + 192 < tiles; r += 256) {
            const fvec4 q0 = rows[r * qstride];
            const fvec4 q1 = rows[(r + 64) * qstride];
            const fvec4 q2 = rows[(r + 128) * qstride];
            const fvec4 q3 = rows[(r + 192) * qstride];
            a0 += q0.x; a1 += q0.y; a2 += q0.z; a3 += q0.w;
            a0 += q1.x; a1 += q1.y; a2 += q1.z; a3 += q1.w;
            a0 += q2.x; a1 += q2.y; a2 += q2.z; a3 += q2.w;
            a0 += q3.x; a1 += q3.y; a2 += q3.z; a3 += q3.w;
        }
        #pragma unroll 3
        for (; r < tiles; r += Stripes) {
            const fvec4 q = rows[r * qstride];
            a0 += q.x; a1 += q.y; a2 += q.z; a3 += q.w;
        }
    }
    #pragma unroll
    for (int mask = 4; mask <= 16; mask *= 2) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, mask);
        a1 += __shfl_xor_sync(0xffffffffu, a1, mask);
        a2 += __shfl_xor_sync(0xffffffffu, a2, mask);
        a3 += __shfl_xor_sync(0xffffffffu, a3, mask);
    }
    if (!(h & 7)) {
        const int row = h >> 3;
        sums[row][4 * v] = a0;
        sums[row][4 * v + 1] = a1;
        sums[row][4 * v + 2] = a2;
        sums[row][4 * v + 3] = a3;
    }
    __syncthreads_lm();
    if (warp < 2) {
        const float grad = fanout_sum<true>(sums, dest_col & 15, lane >> 3);
        if (owner) update_radial<PackRW0, true>(optimizer(view, 0), old, dst, unsigned(x0 + dest_col), grad, bad);
    }
}

template<int T, bool PackRW0>
DEV void owners5_u4(View view, int p5) {
    alignas(16) __shared__ Fast5<false> scratch;
    constexpr int pw0 = 61, pw1 = pw0 + 6, te = pw1 + 3;
    constexpr int inactive = te + 2 * T, commit = inactive + DPA4C_V7_B5_INACTIVE(T);
    static_assert(commit == DPA4C_V7_B5_COMMIT(T), "u4 B5 grid");
    const int tid = threadIdx.x, bid = int(blockIdx.x), lane = tid & 31, warp = tid >> 5;
    if (view.row->bad) {
        if (bid == commit && !tid) view.step[0] = view.row->raw_step + 1;
        return;
    }
    if (bid == commit) {
        if (!warp) {
            int fault = 0;
            for (int k = lane; k < DPA4C_V7_PF_FIRST; k += 32) fault |= view.status[k];
            report_bad5(view, fault, lane);
            if (!lane) advance5(view);
        }
        return;
    }
    const Offsets off = view.off;
    int bad = 0, out = 0;
    float grad = 0;
    bool active = false;
    if (bid < pw0) {
        radial5_u4<PackRW0>(view, scratch.sums, bad);
    } else if (bid >= te && bid < inactive) {
        const int t = bounded((bid - te) >> 1, T), j = warp >> 1, side = warp & 1;
        const int c = 4 * ((bid - te) & 1) + j;
        const double part = embedding_grad<T>(view, t, c, side, lane);
        if (!lane && side) scratch.side1[j] = part;
        __syncthreads_lm();
        active = !lane && !side;
        if (active) {
            grad = static_cast<float>(part + scratch.side1[j]);
            out = off[TE] + 8 * view.type_ids[t] + c;
        }
    } else if (bid < pw1) {
        active = true;
        const int x = (bid - pw0) * 256 + tid;
        const int k = (x * 683) >> 16, h = x - k * 96;
        const gfloat* emb = view.p_src + off[TE] + (k & 7);
        const gfloat* stage = view.pf_stage + 16 + h;
        #pragma unroll
        for (int a = 0; a < T; ++a) {
            #pragma unroll
            for (int b = 0; b < T; ++b) {
                const int p = a * T + b;
                const float e = emb[8 * view.type_ids[k < 8 ? a : b]];
                grad = fmaf(e, stage[p * DPA4C_V7_STAGE_STRIDE], grad);
            }
        }
        out = off[PW0] + x;
    } else if (bid < te) {
        active = true;
        const int x = (bid - pw1) * 256 + tid;
        #pragma unroll
        for (int p = 0; p < T * T; ++p)
            grad = fmaf(view.pf[p * DPA4C_V7_PF_STRIDE + HIDDEN + (x >> 4)],
                        view.pf_stage[p * DPA4C_V7_STAGE_STRIDE + (x & 15)], grad);
        out = off[PW1] + x;
    } else {
        constexpr int stride = DPA4C_V7_B5_INACTIVE(T) * 32;
        #pragma nounroll
        for (int row = (bid - inactive) * 32 + (tid >> 3); row < p5; row += stride) {
            bool live = true;
            #pragma unroll
            for (int t = 0; t < T; ++t) live &= (row != view.type_ids[t]);
            if (live) update<true>(optimizer(view, 0), off[TE] + 8 * row + (tid & 7), 0.0f, bad);
        }
    }
    if (active) update<true>(optimizer(view, 0), out, grad, bad);
    report_bad5(view, bad, lane);
}
}} // namespace w14

// The primal readout lives until the mixed FIT pass replaces the three tangent rows.
namespace {
constexpr int W26_G06_RP_VEC4S = static_cast<int>(sizeof(RoF1Persist) / sizeof(fvec4));
static_assert(sizeof(RoF1Persist) % sizeof(fvec4) == 0 && W26_G06_RP_VEC4S <= 64, "RoF1Persist 16B aligned");
static_assert(W26_G06_RP_VEC4S * 4 <= 3 * 96, "G06 RoF1Persist fits TGZ0..TGZ2");
static_assert((A_FIT + TGZ0 * 96) % 4 == 0 && (FIT_PLANES * 96) % 4 == 0, "G06 16B alignment");

DEV gvec4* w26_g06_rp_slot(View view, int i) {
    return reinterpret_cast<gvec4*>(ATOM(FIT) + i * FIT_PLANES * 96 + TGZ0 * 96);
}

}  // namespace

namespace {
DEV float w26_g06_anti_comp(Sym a, Sym b, int c) {
    if (c == 0) return 2.0f * dot({a.xx, a.xy, a.xz}, {b.xx, b.xy, b.xz});
    if (c == 1) return 2.0f * dot({a.xy, a.yy, a.yz}, {b.xy, b.yy, b.yz});
    if (c == 2) return 2.0f * dot({a.xz, a.yz, a.zz}, {b.xz, b.yz, b.zz});
    if (c == 3) return dot({a.xx, a.xy, a.xz}, {b.xy, b.yy, b.yz}) + dot({a.xy, a.yy, a.yz}, {b.xx, b.xy, b.xz});
    if (c == 4) return dot({a.xy, a.yy, a.yz}, {b.xz, b.yz, b.zz}) + dot({a.xz, a.yz, a.zz}, {b.xy, b.yy, b.yz});
    return dot({a.xx, a.xy, a.xz}, {b.xz, b.yz, b.zz}) + dot({a.xz, a.yz, a.zz}, {b.xx, b.xy, b.xz});
}

DEV void w26_readout_pre_cached_mix(int lw, int lane, const float* dmb, const float* dd,
                                    const gfloat* invs, const Alignment& a, RoF3Persist& rp, float* out) {
    if (lw == 2) {
        if (lane < 8) {
            out[fit_idx(lane)] = dmb[lane] * invs[lane];
            out[fit_idx(62 + lane)] = 0.0f;
        }
        if (!lane) out[fit_idx(60)] = dd[0] * invs[60];
    }
    if (lw == 0 && !lane) out[fit_idx(61)] = dd[1] * invs[61];
    if (lw == 3 && lane < 26) out[fit_idx(70 + lane)] = 0.0f;

    if (lw == 0 && lane < 12) {
        const int co = lane >> 2, j = lane & 3;
        const float* d = dmb + 8 + co * 4;
        rp.dv[co][j] = ag5_dot4(d,a.at1[j]);
    }
    if (lw == 1) {
        if (lane < 20) {
            const int mc = lane >> 2, j = lane & 3;
            const float* d = dmb + 20 + mc * 4;
            rp.dt2[mc][j] = ag5_dot4(d,a.at2[j]);
        }
        __syncwarp(0xffffffffu);
        if (lane < 10) {
            const int k = lane / 5, mc = lane % 5;
            (k ? rp.dq : rp.dp)[mc] = ag5_dot4(rp.dt2[mc],a.wt[k]);
        }
    }
}

DEV void w26_readout_post_cached_mix(int lw, int lane, const gfloat* invs,
                                     RoF3Persist& rp, RoWork& w, float* out) {
    constexpr float sqrt2 = 1.4142135623730951f;
    if (lw == 2 && lane < 10) {
        const int i = ro_tri_i(lane), j = ro_tri_j(lane);
        float d = (rp.dv[0][i] * rp.v[0][j] + rp.v[0][i] * rp.dv[0][j])
                + (rp.dv[1][i] * rp.v[1][j] + rp.v[1][i] * rp.dv[1][j])
                + (rp.dv[2][i] * rp.v[2][j] + rp.v[2][i] * rp.dv[2][j]);
        if (i != j) d *= sqrt2;
        out[fit_idx(8 + lane)] = d * invs[8 + lane];
    } else if (lw == 3 && lane < 10) {
        const int i = ro_tri_i(lane), j = ro_tri_j(lane);
        float d = 0;
        #pragma unroll 2
        for (int h = 0; h < 5; ++h)
            d += rp.dt2[h][i] * rp.t2[h][j] + rp.t2[h][i] * rp.dt2[h][j];
        if (i != j) d *= sqrt2;
        out[fit_idx(18 + lane)] = d * invs[18 + lane];
    } else if (lw < 2) {
        constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
        if (lane < 4) {
            const int k = lw, j = lane & 3;
            const float Q_xx = rp.Q[k][0][0], Q_xy = rp.Q[k][1][0], Q_xz = rp.Q[k][2][0];
            const float Q_yy = rp.Q[k][1][1], Q_yz = rp.Q[k][1][2], Q_zz = rp.Q[k][2][2];
            const float ux = rp.u_probe[k][j][0], uy = rp.u_probe[k][j][1], uz = rp.u_probe[k][j][2];
            const float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
            const Vec5& dpk = k ? rp.dq : rp.dp;
            const float dQ_xy = dpk[0] * inv_s2, dQ_yz = dpk[1] * inv_s2, dQ_xz = dpk[3] * inv_s2;
            const float dQ_xx = -dpk[2] * inv_s6 + dpk[4] * inv_s2;
            const float dQ_yy = -dpk[2] * inv_s6 - dpk[4] * inv_s2;
            const float dQ_zz = 2.0f * dpk[2] * inv_s6;
            save_Q(rp.dQ[k], j, dQ_xx, dQ_yy, dQ_zz, dQ_xy, dQ_yz, dQ_xz);
            const float dvx = rp.dv[0][j], dvy = rp.dv[1][j], dvz = rp.dv[2][j];
            const float dux = dQ_xx * vx + dQ_xy * vy + dQ_xz * vz + Q_xx * dvx + Q_xy * dvy + Q_xz * dvz;
            const float duy = dQ_xy * vx + dQ_yy * vy + dQ_yz * vz + Q_xy * dvx + Q_yy * dvy + Q_yz * dvz;
            const float duz = dQ_xz * vx + dQ_yz * vy + dQ_zz * vz + Q_xz * dvx + Q_yz * dvy + Q_zz * dvz;
            rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy; rp.du_probe[k][j][2] = duz; rp.du_probe[k][j][3]=0.0f;
            const int qb = 52 + 4 * k + j;
            out[fit_idx(qb)] = (2.0f * (dux * ux + duy * uy + duz * uz)) * invs[qb];
        }
        __syncwarp(0xffffffffu);
        if (lane < 10) {
            const int pair = lane, k = lw;
            const int i = ro_tri_i(pair), j = ro_tri_j(pair), slot = 28 + 2 * pair + k;
            const float sc = i == j ? -0.4472135954999579f : -0.6324555320336759f;
            const float d = (rp.dv[0][i] * rp.u_probe[k][j][0] + rp.v[0][i] * rp.du_probe[k][j][0])
                          + (rp.dv[1][i] * rp.u_probe[k][j][1] + rp.v[1][i] * rp.du_probe[k][j][1])
                          + (rp.dv[2][i] * rp.u_probe[k][j][2] + rp.v[2][i] * rp.du_probe[k][j][2]);
            out[fit_idx(slot)] = sc * d * invs[slot];
        }
    } else if (lw == 4 || lw == 5) {
        if (lane < 2) {
            const int k = lw - 4;
            const Sym r = stf(k ? rp.q : rp.p);
            const Sym rr = rp.product[k].get();
            const Sym drr = anti(r, stf(k ? rp.dq : rp.dp));
            if (!lane) w.dproduct[k].put(drr);
            const int slot = 48 + 2 * k + lane;
            const float scale = (lane == k ? 1.0f : 1.7320508075688772f) * TraceScale;
            const Sym x = stf(lane ? rp.q : rp.p);
            const Sym dx = stf(lane ? rp.dq : rp.dp);
            out[fit_idx(slot)] = scale * (trace_product(drr, x) + trace_product(rr, dx)) * invs[slot];
        }
    } else if (lw == 6 && lane < 6) {
        const Sym p = stf(rp.p), q = stf(rp.q);
        w.dproduct[2].e[lane][0] = w26_g06_anti_comp(stf(rp.dp), q, lane) + w26_g06_anti_comp(p, stf(rp.dq), lane);
    }
}

struct alignas(16) W26PreG06 {
    float jet[4][32][4];
    float q_edge[33][3];
    float pad0;
    double e_part[4];
};
struct alignas(16) TileHead {
    float head_ge[96];
};
struct alignas(16) W26PostG06 {
    TileHead saved;
    Fit fit;
    RoWork work;
    RoF3Persist rp;
};
union alignas(16) W26WorkG06 {
    W26PreG06 pre;
    W26PostG06 post;
};
struct alignas(16) W26CenterG06 {
    W26WorkG06 storage;
    Moments m;
    Alignment a;
};
static_assert(offsetof(W26PostG06, rp) >= sizeof(W26PreG06), "rp strictly disjoint from PreG06");
static_assert(sizeof(W26CenterG06) == 5424, "G06 B2+B3+RP uses 0 extra LMS");

typedef float FitPair __attribute__((ext_vector_type(2),aligned(8),may_alias));
typedef FitPair __attribute__((address_space(1))) GFitPair;
template<bool MIX, int S, bool Early = false, bool FitLive = false>
DEV void column_fit(View view, int i, int ti, Fit& s, RoWork& work, Panel& panel, FitPair link,
                 const TileHead* saved = nullptr) {
    static_assert(!FitLive || (S == 8 && (!MIX || Early)), "live S8 operands");
    constexpr bool Ahead = S == 8 && (!MIX || Early);
    constexpr int WIDTH = 32/S;
    int tid = threadIdx.x, lane = tid&31;
    int col = (tid >> 5)*WIDTH + (lane & (WIDTH-1)), slice = lane/WIDTH;
    // DX0[62:70] and the padding are zero. Skip the third S8 panel only in B3.
    constexpr int stride = 96, K0 = MIX && S == 8 ? 16 : ((18+S-1)/S)*S;
    const Offsets off = view.off;
    const gfloat* w = view.p_src;
    const auto* packed = reinterpret_cast<const gvec4*>(w+3*DPA4C_V7_BANK_STRIDE);
    gfloat* planes = ATOM(FIT)+i*FIT_PLANES*96;
    constexpr int matrix = 96*96/4;
    if constexpr (Ahead && !MIX) panel.load<S>(packed,slice,col);
    static_assert(S==8 && FitLive && Early==MIX,"G06 column owner");
    float slope=0,aux=0,skip=0;
    (void)slope;
    float h_live=0.f,adj_live=0.f;
    float head = 0, gh = 0;
    if constexpr(MIX)gh=saved->head_ge[col];
    else gh=head=w[off[HEAD]+col];
    if (tid < 70) planes[(MIX ? DX0 : X0)*stride+tid] = s.io[fit_idx(tid)];
    if constexpr (MIX && !Early) {
        if (tid < 64) work.g[tid] = ATOM(G_DESC)[i*70+tid]*view.invs[tid];
    }
    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        const auto* m = packed + 2*l*matrix;
        const auto* next = packed + (l == 2 ? 5 : 2*l+2)*matrix;
        float bias = MIX ? 0.0f : w[off[BIAS0+2*l]+col];
        float v = l ? gemv<S,24,Ahead>(s.layer[l-1], m, slice, col, bias, panel, next)
                    : gemv<S,K0,Ahead>(s.io, m, slice, col, bias, panel, next);
        if(slice==l){
            aux=v;
            float y=link.x*v;
            if(l)y+=s.layer[l-1][fit_idx(col)];
            if(l!=2)s.layer[l][fit_idx(col)]=y;
            h_live=y;
        }
        if (l != 2) __syncthreads_lm();
    }
    if constexpr (!MIX) {
        double e=slice==0 ? static_cast<double>(skip)*head : 0.0;
        e+=0.0;
        e+=shfl_xor_f64(e,2);
        e+=shfl_xor_f64(e,1);
        if(lane==0)s.head[tid>>5]=e;
    }
    #pragma unroll
    for (int l = 2; l >= 0; --l) {
        float* dz = s.layer[Early ? (l&1) : (l+1)%3];
        if(slice==l){
            float a;
            if constexpr(MIX){
                a=fmaf(link.y,aux,gh*link.x);
            }else{
                a=gh*slope;
                planes[(GH0+l)*stride+col]=gh*aux;
            }
            dz[fit_idx(col)] = a;
            adj_live=a;
        }
        __syncthreads_lm();
        const auto* m = packed + (2*l+1)*96*96/4;
        if (l) {
            if (FitLive && l == 1)
                gh = gemv<S,24,Ahead,false,true>(dz, m, slice, col, gh, panel, m-2*matrix);
            else
                gh = gemv<S,24,Ahead>(dz, m, slice, col, gh, panel, m-2*matrix);
        } else if ((tid >> 5)*WIDTH < 70) {
            float gx = gemv<S,24,Ahead,true>(dz, m, slice, col, 0.0f, panel, nullptr);
            if (slice == 0 && col < 70) {
                if constexpr (!MIX) ATOM(G_DESC)[i*70+col] = gx;
                float scaled = gx*view.invs[col];
                if (col < 64) {
                    if constexpr (MIX) work.dg[col] = scaled;
                    else work.g[col] = scaled;
                }
                if constexpr (MIX) if (col >= 62) ATOM(PRO)[i*48+col-22] = scaled;
            }
        }
    }
    if (!MIX && S == 4 && tid < 32) energy_head<S>(view,s,i,ti);
    if(slice<3){
        planes[((MIX ? DH0:H0)+slice)*stride+col]=h_live;
        planes[((MIX ? TGZ0 : GZ0)+slice)*stride+col]=adj_live;
    }
    __syncthreads_lm();
}

template<int J, int K, bool TrimW0T = false>
DEV float g06_b3_proj(const float* x, const gvec4* w, int slice, int col, float bias,
                      Panel& panel, const gvec4* next) {
    const float v = gemv<8, K, true, true>(x, w, slice, col, bias, panel, nullptr);
    if constexpr (J < 5) {
        if (!TrimW0T || (threadIdx.x >> 5) < 18) {
            panel.load<8, 24>(next, slice, col);
        }
    }
    return v;
}

DEV float w26_norm_dm_g06_sfu(int idx, const Moments& m, const float* div_p, float& out_d) {
    const int c = channel(idx), l = harmonic(idx), b = idx >= 8;
    const fvec4 p = reinterpret_cast<const fvec4*>(m.sums[2])[c];
    float v = 0.f, d = 0.f;
    v += p.x * m.sums[0][idx] + p.y * m.sums[0][40 + l];
    v += p.z * m.sums[1][idx] + p.w * m.sums[1][40 + l];
    d += m.sums[0][49 + b]; d += m.sums[1][49 + b];
    const float inv_d = __musa_rcp_rn_f(div_p[b]);
    d *= 0.5f * inv_d;
    out_d = d;
    return fmaf(-m.m[idx], d, v) * inv_d;
}

DEV Sym w26_stf5_g06_sfu(float p0, float p1, float p2, float p3, float p4) {
    const float z = p2 * Inv6;
    return {fmaf(p4, Inv2, -z), fmaf(-p4, Inv2, -z), 2.0f * z,
            p0 * Inv2, p1 * Inv2, p3 * Inv2};
}

DEV void w26_readout_0bar_g06_sfu(int warp, int lane, const float* div_p,
                                  const gfloat* invs, Moments& m, const Alignment& a,
                                  RoF3Persist& rp, RoWork& w, float* out) {
    constexpr float sqrt2 = 1.4142135623730951f;

    if (warp < 2) {
        const int idx = 8 + lane;
        float d1_tmp = 0.0f;
        const float dm_ang = w26_norm_dm_g06_sfu(idx, m, div_p, d1_tmp);
        if (warp == 0) {
            m.dm[idx] = dm_ang;
            if (!lane) {
                m.dd[1] = d1_tmp;
                out[fit_idx(61)] = d1_tmp * invs[61];
            }
        }
        const int j = lane & 3, rbase = lane & 28;
        const float d0 = __shfl_sync(0xffffffffu, dm_ang, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_ang, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_ang, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_ang, rbase + 3);
        const float proj = (lane < 12)
            ? (d0 * a.a1[0][j] + d1 * a.a1[1][j] + d2 * a.a1[2][j] + d3 * a.a1[3][j])
            : (d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j]);
        if (warp == 0) {
            if (lane < 12) rp.dv[lane >> 2][j] = proj;
            else rp.dt2[(lane - 12) >> 2][j] = proj;
        }
        const int k = warp;
        const int mc = lane < 5 ? lane : 0;
        const float t0 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 0);
        const float t1 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 1);
        const float t2 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 2);
        const float t3 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 3);
        const float dpk_v = t0 * a.wp[0][k] + t1 * a.wp[1][k] + t2 * a.wp[2][k] + t3 * a.wp[3][k];
        if (lane < 5) (k ? rp.dq : rp.dp)[lane] = dpk_v;

        const float dp0 = __shfl_sync(0xffffffffu, dpk_v, 0);
        const float dp1 = __shfl_sync(0xffffffffu, dpk_v, 1);
        const float dp2 = __shfl_sync(0xffffffffu, dpk_v, 2);
        const float dp3 = __shfl_sync(0xffffffffu, dpk_v, 3);
        const float dp4 = __shfl_sync(0xffffffffu, dpk_v, 4);
        const float dvx_j = __shfl_sync(0xffffffffu, proj, 0 + j);
        const float dvy_j = __shfl_sync(0xffffffffu, proj, 4 + j);
        const float dvz_j = __shfl_sync(0xffffffffu, proj, 8 + j);
        if (lane < 4) {
            constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
            const float Q_xx = rp.Q[k][0][0], Q_xy = rp.Q[k][1][0], Q_xz = rp.Q[k][2][0];
            const float Q_yy = rp.Q[k][1][1], Q_yz = rp.Q[k][1][2], Q_zz = rp.Q[k][2][2];
            const float ux = rp.u_probe[k][j][0], uy = rp.u_probe[k][j][1], uz = rp.u_probe[k][j][2];
            const float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
            const float dQ_xy = dp0 * inv_s2, dQ_yz = dp1 * inv_s2, dQ_xz = dp3 * inv_s2;
            const float dQ_xx = -dp2 * inv_s6 + dp4 * inv_s2;
            const float dQ_yy = -dp2 * inv_s6 - dp4 * inv_s2;
            const float dQ_zz = 2.0f * dp2 * inv_s6;
            save_Q(rp.dQ[k], j, dQ_xx, dQ_yy, dQ_zz, dQ_xy, dQ_yz, dQ_xz);
            const float dux = dQ_xx * vx + dQ_xy * vy + dQ_xz * vz + Q_xx * dvx_j + Q_xy * dvy_j + Q_xz * dvz_j;
            const float duy = dQ_xy * vx + dQ_yy * vy + dQ_yz * vz + Q_xy * dvx_j + Q_yy * dvy_j + Q_yz * dvz_j;
            const float duz = dQ_xz * vx + dQ_yz * vy + dQ_zz * vz + Q_xz * dvx_j + Q_yz * dvy_j + Q_zz * dvz_j;
            rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy;
            rp.du_probe[k][j][2] = duz; rp.du_probe[k][j][3] = 0.0f;
            const int qb = 52 + 4 * k + j;
            out[fit_idx(qb)] = (2.0f * (dux * ux + duy * uy + duz * uz)) * invs[qb];
        }
        __syncwarp(0xffffffffu);
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const float dvi0 = __shfl_sync(0xffffffffu, proj, 0 + ri);
        const float dvi1 = __shfl_sync(0xffffffffu, proj, 4 + ri);
        const float dvi2 = __shfl_sync(0xffffffffu, proj, 8 + ri);
        if (lane < 10) {
            const int rj = ro_tri_j(lane), slot = 28 + 2 * lane + k;
            const float sc = ri == rj ? -0.4472135954999579f : -0.6324555320336759f;
            const float d = (dvi0 * rp.u_probe[k][rj][0] + rp.v[0][ri] * rp.du_probe[k][rj][0])
                          + (dvi1 * rp.u_probe[k][rj][1] + rp.v[1][ri] * rp.du_probe[k][rj][1])
                          + (dvi2 * rp.u_probe[k][rj][2] + rp.v[2][ri] * rp.du_probe[k][rj][2]);
            out[fit_idx(slot)] = sc * d * invs[slot];
        }
    } else if (warp == 2) {
        float d_tmp = 0.0f;
        const int idx = lane < 12 ? (8 + lane) : ((lane >= 16 && lane < 24) ? (lane - 16) : 0);
        const float dm_val = (lane < 12 || (lane >= 16 && lane < 24))
            ? w26_norm_dm_g06_sfu(idx, m, div_p, d_tmp) : 0.0f;
        if (lane >= 16 && lane < 24) {
            const int sc_k = lane - 16;
            m.dm[sc_k] = dm_val;
            out[fit_idx(sc_k)] = dm_val * invs[sc_k];
            out[fit_idx(62 + sc_k)] = 0.0f;
            if (sc_k == 0) {
                m.dd[0] = d_tmp;
                out[fit_idx(60)] = d_tmp * invs[60];
            }
        }
        const int j = lane & 3, rbase = (lane < 12 ? (lane & 12) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_val, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_val, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_val, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_val, rbase + 3);
        const float dv = d0 * a.a1[0][j] + d1 * a.a1[1][j] + d2 * a.a1[2][j] + d3 * a.a1[3][j];
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const int rj = lane < 10 ? ro_tri_j(lane) : 0;
        const float dvi0 = __shfl_sync(0xffffffffu, dv, 0 + ri);
        const float dvi1 = __shfl_sync(0xffffffffu, dv, 4 + ri);
        const float dvi2 = __shfl_sync(0xffffffffu, dv, 8 + ri);
        const float dvj0 = __shfl_sync(0xffffffffu, dv, 0 + rj);
        const float dvj1 = __shfl_sync(0xffffffffu, dv, 4 + rj);
        const float dvj2 = __shfl_sync(0xffffffffu, dv, 8 + rj);
        if (lane < 10) {
            float d = (dvi0 * rp.v[0][rj] + rp.v[0][ri] * dvj0)
                    + (dvi1 * rp.v[1][rj] + rp.v[1][ri] * dvj1)
                    + (dvi2 * rp.v[2][rj] + rp.v[2][ri] * dvj2);
            if (ri != rj) d *= sqrt2;
            out[fit_idx(8 + lane)] = d * invs[8 + lane];
        }
    } else if (warp == 3) {
        if (lane < 26) out[fit_idx(70 + lane)] = 0.0f;
        float d_tmp = 0.0f;
        const float dm_t2 = lane < 20 ? w26_norm_dm_g06_sfu(20 + lane, m, div_p, d_tmp) : 0.0f;
        const int j = lane & 3, rbase = (lane < 20 ? (lane & 28) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_t2, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_t2, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_t2, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_t2, rbase + 3);
        const float dt2 = d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j];
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const int rj = lane < 10 ? ro_tri_j(lane) : 0;
        float d = 0;
        #pragma unroll
        for (int h = 0; h < 5; ++h) {
            const float dti = __shfl_sync(0xffffffffu, dt2, 4 * h + ri);
            const float dtj = __shfl_sync(0xffffffffu, dt2, 4 * h + rj);
            d += dti * rp.t2[h][rj] + rp.t2[h][ri] * dtj;
        }
        if (lane < 10) {
            if (ri != rj) d *= sqrt2;
            out[fit_idx(18 + lane)] = d * invs[18 + lane];
        }
    } else if (warp >= 4 && warp <= 6) {
        float d_tmp = 0.0f;
        const float dm_t2 = lane < 20 ? w26_norm_dm_g06_sfu(20 + lane, m, div_p, d_tmp) : 0.0f;
        const int j = lane & 3, rbase = (lane < 20 ? (lane & 28) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_t2, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_t2, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_t2, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_t2, rbase + 3);
        const float dt2 = d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j];
        const int kq = lane < 10 ? (lane / 5) : 0;
        const int mc = lane < 10 ? (lane % 5) : 0;
        const float t0 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 0);
        const float t1 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 1);
        const float t2 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 2);
        const float t3 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 3);
        const float dpq = t0 * a.wp[0][kq] + t1 * a.wp[1][kq] + t2 * a.wp[2][kq] + t3 * a.wp[3][kq];
        const Sym dP = w26_stf5_g06_sfu(
            __shfl_sync(0xffffffffu, dpq, 0), __shfl_sync(0xffffffffu, dpq, 1),
            __shfl_sync(0xffffffffu, dpq, 2), __shfl_sync(0xffffffffu, dpq, 3),
            __shfl_sync(0xffffffffu, dpq, 4));
        const Sym dQ = w26_stf5_g06_sfu(
            __shfl_sync(0xffffffffu, dpq, 5), __shfl_sync(0xffffffffu, dpq, 6),
            __shfl_sync(0xffffffffu, dpq, 7), __shfl_sync(0xffffffffu, dpq, 8),
            __shfl_sync(0xffffffffu, dpq, 9));
        if (warp <= 5) {
            if (lane < 2) {
                const int k = warp - 4;
                const Sym r = stf(k ? rp.q : rp.p);
                const Sym rr = rp.product[k].get();
                const Sym drr = anti(r, k ? dQ : dP);
                if (!lane) w.dproduct[k].put(drr);
                const int slot = 48 + 2 * k + lane;
                const float scale = (lane == k ? 1.0f : 1.7320508075688772f) * TraceScale;
                const Sym x = stf(lane ? rp.q : rp.p);
                const Sym dx = lane ? dQ : dP;
                out[fit_idx(slot)] = scale * (trace_product(drr, x) + trace_product(rr, dx)) * invs[slot];
            }
        } else if (lane < 6) {
            const Sym P = stf(rp.p), Q = stf(rp.q);
            w.dproduct[2].e[lane][0] = w26_g06_anti_comp(dP, Q, lane) + w26_g06_anti_comp(P, dQ, lane);
        }
    }
}

DEV void column_fit_b3_g06(View view, int i, int ti, Fit& s, RoWork& work, Panel& panel,
                           FitPair link, const TileHead* saved) {
    (void)ti;
    constexpr int WIDTH = 4, stride = 96, matrix = 96 * 96 / 4;
    const int tid = threadIdx.x, lane = tid & 31;
    const int col = (tid >> 5) * WIDTH + (lane & 3), slice = lane >> 2;
    const gfloat* w = view.p_src;
    const auto* packed = reinterpret_cast<const gvec4*>(w + 3 * DPA4C_V7_BANK_STRIDE);
    gfloat* planes = ATOM(FIT) + i * FIT_PLANES * 96;

    float aux = 0.f, h_live = 0.f, adj_live = 0.f;
    float gh = saved->head_ge[col];
    if (tid < 70) planes[DX0 * stride + tid] = s.io[fit_idx(tid)];

    {
        const float v = g06_b3_proj<0, 16>(s.io, packed, slice, col, 0.0f, panel, packed + 2 * matrix);
        if (slice == 0) {
            aux = v;
            const float y = link.x * v;
            s.layer[0][fit_idx(col)] = y;
            h_live = y;
        }
        __syncthreads_lm();
    }
    {
        const float v = g06_b3_proj<1, 24>(s.layer[0], packed + 2 * matrix, slice, col, 0.0f, panel, packed + 4 * matrix);
        if (slice == 1) {
            aux = v;
            const float y = link.x * v + s.layer[0][fit_idx(col)];
            s.layer[1][fit_idx(col)] = y;
            h_live = y;
        }
        __syncthreads_lm();
    }
    {
        const float v = g06_b3_proj<2, 24>(s.layer[1], packed + 4 * matrix, slice, col, 0.0f, panel, packed + 5 * matrix);
        if (slice == 2) {
            aux = v;
            h_live = link.x * v + s.layer[1][fit_idx(col)];
        }
    }
    {
        float* dz = s.layer[0];
        if (slice == 2) {
            const float a = fmaf(link.y, aux, gh * link.x);
            dz[fit_idx(col)] = a;
            adj_live = a;
        }
        __syncthreads_lm();
        gh = g06_b3_proj<3, 24>(dz, packed + 5 * matrix, slice, col, gh, panel, packed + 3 * matrix);
    }
    {
        float* dz = s.layer[1];
        if (slice == 1) {
            const float a = fmaf(link.y, aux, gh * link.x);
            dz[fit_idx(col)] = a;
            adj_live = a;
        }
        __syncthreads_lm();
        gh = g06_b3_proj<4, 24, true>(dz, packed + 3 * matrix, slice, col, gh, panel, packed + 1 * matrix);
    }
    {
        float* dz = s.layer[0];
        if (slice == 0) {
            const float a = fmaf(link.y, aux, gh * link.x);
            dz[fit_idx(col)] = a;
            adj_live = a;
        }
        __syncthreads_lm();
        if ((tid >> 5) * WIDTH < 70) {
            const float gx = g06_b3_proj<5, 24>(dz, packed + 1 * matrix, slice, col, 0.0f, panel, nullptr);
            if (slice == 0 && col < 70) {
                const float scaled = gx * view.invs[col];
                if (col < 64) work.dg[col] = scaled;
                if (col >= 62) ATOM(PRO)[i * 48 + col - 22] = scaled;
            }
        }
    }
    if (slice < 3) {
        planes[(DH0 + slice) * stride + col] = h_live;
        planes[(TGZ0 + slice) * stride + col] = adj_live;
    }
    __syncthreads_lm();
}

DEV void b23_g06_body(View view, int plane) {
    const int i = int(blockIdx.x), tid = int(threadIdx.x);
    const int n = view.row->n_real;
    if (i >= n) return;
    const int ti = view.type[i], warp = tid >> 5, lane = tid & 31;
    const gint32* cp = view.rev+72*(view.row->type_off+i);
    const int lo = cp[0], degree = cp[2] - lo;
    alignas(16) __shared__ W26CenterG06 sc;

    FitPair tape_lane={};
    if((tid&31)<12){
        const auto* pairs=reinterpret_cast<const GFitPair*>(ATOM(FIT)+(i*FIT_PLANES+Z0)*96);
        tape_lane=pairs[12*warp+lane];
    }
    const int t = warp < 11 ? 0 : 1, w = warp-11*t;
    const int lo_t=cp[t]-lo, len_t=cp[t+1]-cp[t];
    const int h=w<2?0:(w<10 ? w-1:18), z=w<10 ? h+9:19;
    const int at=lo_t+lane;
    const bool keep=warp<22 && lane<len_t;
    float ax=0,ay=0,az=0,bx=0,by=0,bz=0;
    if(keep) {
        const int idx=view.row->rec_base+lo+at;
        const gfloat* r=view.kp+60*idx;
        ax=r[3*h];ay=r[3*h+1];az=r[3*h+2];bx=r[3*z];by=r[3*z+1];bz=r[3*z+2];
    }
    if(tid>=640 && tid-640<4*degree) {
        const int slot=(tid-640)/4,k=tid&3;
        *reinterpret_cast<fvec4*>(sc.storage.pre.jet[k][slot])=
            reinterpret_cast<const gvec4*>(view.jet)[k*plane+lo+slot];
    }
    const double lf_scale = view.row->loss_f_scale;
    const auto* rows=reinterpret_cast<const gint2*>(cp+4);
    const int b=tid>>4;
    const int u=tid&15;
    if ((b&~1)<=degree) {
        const ivec2 row=rows[b<=degree ? b : 0];
        const int atom=row.x>>16;
        const int component=u>=8?2:u>>2;
        const double target=view.label_f[3*atom+component];
        double fx=0, fy=0, fz=0;
        #pragma unroll
        for (int part=0;part<2;++part) {
            const int x=16*part+u;
            if (unsigned(row.y)&(1u<<x)) {
                const auto* mail=reinterpret_cast<const gvec4*>(view.rec_f)+(row.x&65535)+x;
                const fvec4 a=mail[0],r=mail[plane];
                fx+=double(a.x)-double(r.x);
                fy+=double(a.y)-double(r.y);
                fz+=double(a.z)-double(r.z);
            }
        }
        const double z=shfl_xor_f64(u<8 ? fz : fx,8);
        const double w=shfl_xor_f64(fy,8);
        const double x=u<8 ? fx+z : z+fz;
        const double y=fy+w;
        const double other=shfl_xor_f64((u<4)?y:x,4);
        const double self=u<4 || u>=8 ? x : y;
        double sum=(u&4) ? other+self : self+other;
        sum+=shfl_xor_f64(sum,2);
        sum+=shfl_xor_f64(sum,1);
        if (!(u&3) && u<12 && b<=degree){
            const float value=float(lf_scale*(sum-target));
            sc.storage.pre.q_edge[b][component]=value;
            if(b==degree){
                view.force[3*i+component]=sum;
                ATOM(Q)[3*i+component]=value;
            }
        }
    }

    if (warp >= 20) {
        const int ew = warp - 20;
        double esum = 0.0;
        for (int k = ew * 32 + lane; k < n; k += 128) esum += view.atom_e[k];
        esum = sum_32_f64(esum);
        if (!lane) sc.storage.pre.e_part[ew] = esum;
    }
    load_alignment(view, view.p_src, sc.a, unsigned(tid - 736));
    if (tid >= 728) sc.m.m[tid - 728] = ATOM(MOM)[i * 40 + tid - 728];
    __syncthreads_lm();

    if (warp == 23) {
        const double e = combine4(lane < 4 ? sc.storage.pre.e_part[lane & 3] : 0.0);
        if (!lane) {
            const double ge = view.row->loss_e_scale * (e - view.row->label_e);
            const float gef = static_cast<float>(ge);
            sc.m.ge = gef;
            if (i == 0) {
                view.energy[0] = e;
                view.ge[0] = ge;
                ATOM(GE_FIT)[0] = gef;
            }
        }
    } else if (warp >= 20 && warp < 22) {
        const unsigned q = unsigned(tid - 640);
        if(q<32u) sc.m.sums[2][4*(q&7)+(q>>3)]=pair_word(view,32*ti+int(q));
        else if (q < 34u) sc.m.sums[2][q] = view.div[i * 2 + int(q - 32u)];
    } else if (warp >= 16 && warp < 18) {
        const unsigned rk = unsigned(tid - 512);
        if (rk < static_cast<unsigned>(W26_G06_RP_VEC4S)) {
            reinterpret_cast<fvec4*>(static_cast<RoF1Persist*>(&sc.storage.post.rp))[rk] = w26_g06_rp_slot(view, i)[rk];
        }
    }
    if(warp<22){
        float tx=0.f,ty=0.f;
        if(keep) {
            const float* c=sc.storage.pre.q_edge[degree];
            const float* q=sc.storage.pre.q_edge[at];
            const float x=c[0]-q[0],y=c[1]-q[1],d=c[2]-q[2];
            tx=fmaf(az,d,fmaf(ax,x,ay*y));
            ty=fmaf(bz,d,fmaf(bx,x,by*y));
        }
        const int part=lane&7, quad=lane>>3;
        const int cc=w==1 ? 1:0;
        const auto& jets=sc.storage.pre.jet;
        float vx=0,vy=0,ds=0,dd=0;
        #pragma unroll 1
        for(int k=0;k<len_t;k+=8){
            const int id=k+part, ed=lo_t+id;
            const float x=__shfl_sync(0xffffffffu,tx,id);
            const float y=__shfl_sync(0xffffffffu,ty,id);
            if(id<len_t) {
                if(w<10) {
                    vx=fmaf(x,jets[cc][ed][quad],vx);
                    vy=fmaf(y,jets[2+cc][ed][quad],vy);
                }
                ds+=x;
                dd+=y;
            }
        }
        const float value=sum_8(vx+vy),aux=sum_8(ds),div=sum_8(dd);
        if(!part && w<10)sc.m.sums[t][4*w+quad]=value;
        if(w<10) {
            if(w!=1 && !lane)sc.m.sums[t][40+h]=aux;
        } else if(lane<2)sc.m.sums[t][49+lane]=lane ? div:aux;
    }
    __syncthreads_lm();

    auto& s = sc.storage.post;
    const float* div_p = sc.m.sums[2] + 32;
    const unsigned gj = unsigned(tid - 224), hk = unsigned(tid - 352);
    if (gj < 64u) s.work.g[gj] = ATOM(G_DESC)[i * 70 + gj] * view.invs[gj];
    if (hk < 96u) {
        s.saved.head_ge[hk] = view.p_src[view.off[HEAD] + hk] * sc.m.ge;
    }
    const unsigned grk = unsigned(tid - 288);
    if (grk < 40u) s.fit.gred_cache[grk] = ATOM(G_RED)[48 * i + grk];

    w26_readout_0bar_g06_sfu(warp, lane, div_p, view.invs, sc.m, sc.a, s.rp, s.work, s.fit.io);
    Panel panel;
    panel.load<8, 16>(reinterpret_cast<const gvec4*>(view.p_src + 3 * DPA4C_V7_BANK_STRIDE),
                      lane >> 2, warp * 4 + (lane & 3));
    __syncthreads_lm();

    column_fit_b3_g06(view, i, ti, s.fit, s.work, panel, tape_lane, &s.saved);
    auto* gr = mixed_gred<true>(s.fit, ATOM(G_RED) + 48 * i);
    reverse_phase_a_lw<true>(warp, lane, s.rp, s.work, s.fit.rev, s.fit.cart, sc.m.m, sc.m.dd, __musa_rcp_rn_f(div_p[0]), gr, sc.m.tg);
    __syncthreads_lm();
    if (warp < 4)
        return reverse_mixed_lw(warp, lane, sc.a, s.rp, s.work, s.fit.rev, s.fit.cart, sc.m.m, sc.m.dm, ATOM(PRO) + 48 * i);
    const unsigned t_ep = unsigned(warp - 19);
    if (t_ep >= 2u) return;
    const int row = i * 2 + int(t_ep);
    EarlySlots partial;
    partial.issue(view, row, int(t_ep), sc.m, gr);
    float unused, dg;
    angular_grad<true>(sc.a, s.work, s.fit.rev, s.fit.cart, lane, unused, dg);
    const fvec4 weights=*reinterpret_cast<const fvec4*>(lane<12 ? sc.a.a1[lane & 3] : sc.a.a2[lane & 3]);
    float dgm = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        dgm += __shfl_sync(0xffffffffu, dg, (lane & 28) + j) * weights[j];
    const float tg = (dgm - gr[lane] * sc.m.dd[1]) * (__musa_rcp_rn_f(div_p[1]));
    if (!t_ep) {
        if (lane < 8) ATOM(TG)[40 * i + lane] = sc.m.tg[lane];
        ATOM(TG)[40 * i + 8 + lane] = tg;
    }
    partial.emit_angular(ATOM(PPF) + 16 * row, tg);
}
}

namespace {

typedef float w20_fvec2 __attribute__((ext_vector_type(2), aligned(8), may_alias));
typedef w20_fvec2 w20_gvec2 __attribute__((address_space(1)));

enum { W20_Basis = 64, W20_Cosine = 80, W20_Gate = 96, W20_Hidden = 144 };
constexpr int W20_EP_CAP = 32;

DEV gfloat* w20_factor_row(gfloat* factors, int g) {
    return factors + (g >> 2) * (4 * A08_FACTORS) + (g & 3);
}

DEV void w20_store_endpoint6(gfloat* rad_fact, int slot, int c, float a, float u, float v, float w) {
    constexpr int pitch = 4;
    gfloat* out = w20_factor_row(rad_fact, slot >> 4) + pitch * ((slot & 8) * 4 + c);
    out[0]  = a;
    out[32] = u;
    out[64] = v;
    out[96] = w;
}

struct alignas(16) EndpointPlanG06 {
    int32_t slot[W20_EP_CAP];
    float c0[W20_EP_CAP];
    float angular[W20_EP_CAP][8];
};
typedef EndpointPlanG06 GlobalEndpointsG06 __attribute__((address_space(1)));
static_assert(sizeof(EndpointPlanG06) == 320 * 4 && offsetof(EndpointPlanG06, angular) == 64 * 4,
              "G06 EndpointPlanG06<32> 16B aligned layout");

struct alignas(32) SpatialV2G06 {
    fvec4 bs[8][16];      // 2048 B
    w20_fvec2 lm[8][48];  // 3072 B
    w20_fvec2 hdh[8][24]; // 1536 B
    w20_fvec2 grad[8][8]; //  512 B
};
static_assert(sizeof(SpatialV2G06) == 7168, "exact 7168B SpatialV2G06");

struct alignas(32) G06RadBasePart {
    SpatialV2G06 rad;                  // 7168 B
    alignas(16) float q_pair[8][2][4]; //  256 B
};
static_assert(sizeof(G06RadBasePart) == 7424, "exact 7424B G06RadBasePart");

struct alignas(16) G06Atom3L {
    W26CenterG06 sc;                  // 5424 B
    alignas(16) float rw1_t[3][8][8]; //  768 B (0-bank-conflict transposed RW1)
    alignas(16) float gamma[32];      //  128 B (4 pairs x 8 channels)
};

union alignas(32) G06B3Node3L {
    G06Atom3L atom;
    G06RadBasePart comp[3];
};
static_assert(sizeof(G06B3Node3L) == 22272, "exact 22272B G06B3Node3L (2 CTAs/MP)");

struct ProjectionG06 {
    int slot;
    float c0, scale;
    fvec4 lo, hi;

    // Runtime k4 (=4) prevents LLVM LoadStoreVectorizer from merging lo+hi into LSU_LD_B256!
    DEV void issue(View view, int i, int ep_w, int lane, const float* gamma, int k4) {
        const int e = ep_w * 4 + (lane >> 3);
        const int c = lane & 7;
        const auto& plan = reinterpret_cast<const GlobalEndpointsG06*>(view.rec)[view.row->type_off + i];
        slot = plan.slot[e];
        c0 = plan.c0[e];
        const gfloat* angle = plan.angular[e];
        lo = *reinterpret_cast<const gvec4*>(angle);
        hi = *reinterpret_cast<const gvec4*>(angle + k4);
        scale = (slot >= 0) ? gamma[8 * (slot & 3) + c] : 0.0f;
    }

    DEV void emit_lds_t(gfloat* rad_fact, const float* m_tg, const float (&rw1_t)[3][8][8], float tg_ang) const {
        const int lane = int(threadIdx.x) & 31;
        const int c = lane & 7, c3 = lane & 3, base = lane & 24;
        float tlo[4], thi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tlo[j] = __shfl_sync(0xffffffffu, tg_ang, 4 * j + c3);
            thi[j] = __shfl_sync(0xffffffffu, tg_ang, 16 + 4 * j + c3);
        }
        float val_a = c0 * m_tg[c];
        if (c < 4) {
            float x[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                x[j] = lo[j] * tlo[j] + hi[j] * thi[j];
            val_a += (x[0] + x[2]) + (x[1] + x[3]);
        }
        val_a *= scale;
        float u = 0.f, v = 0.f, w = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float z = __shfl_sync(0xffffffffu, val_a, base + j);
            u = fmaf(z, rw1_t[0][j][c], u);
            v = fmaf(z, rw1_t[1][j][c], v);
            w = fmaf(z, rw1_t[2][j][c], w);
        }
        if (slot >= 0) w20_store_endpoint6(rad_fact, slot, c, val_a, u, v, w);
    }
};

DEV float w20_norm_dm_hoist(int idx, const Moments& m, float inv_d, float& out_d) {
    const int c = channel(idx), l = harmonic(idx), b = idx >= 8;
    const fvec4 p = reinterpret_cast<const fvec4*>(m.sums[2])[c];
    float v = 0.f, d = 0.f;
    v += p.x * m.sums[0][idx] + p.y * m.sums[0][40 + l];
    v += p.z * m.sums[1][idx] + p.w * m.sums[1][40 + l];
    d += m.sums[0][49 + b]; d += m.sums[1][49 + b];
    d *= 0.5f * inv_d;
    out_d = d;
    return fmaf(-m.m[idx], d, v) * inv_d;
}

constexpr int W21_FMMA_MAT = 96 * 96 / 8; // 1,152 gvec4s = 9,216 uint16_t

using W21HalfWord = unsigned short __attribute__((may_alias));
using W21Feeder = int __attribute__((ext_vector_type(4)));
using W21I8 = int __attribute__((ext_vector_type(8)));
using W21F8 = float __attribute__((ext_vector_type(8)));

// Exact native scalar FP32->FP16 conversion preserving all IEEE subnormals down to 5.96e-8 (#645/#683)!
DEV void w21_feed_f16(float* dst, int col, float value) {
    const int slot = 8 * (col >> 3) + 2 * (col & 3) + ((col >> 2) & 1);
    const _Float16 hv = static_cast<_Float16>(value);
    reinterpret_cast<W21HalfWord*>(dst)[slot] = __builtin_bit_cast(unsigned short, hv);
}

DEV void g06_emit_dx(float* io, gfloat* dx_plane, int slot, float val) {
    w21_feed_f16(io, slot, val);
    if (slot < 70) dx_plane[slot] = val;
}

struct FMMA16Panel {
    fvec4 v0, v1;
    template<bool Fold16>
    DEV void load(const gvec4* weight) {
        const int t = int(threadIdx.x);
        const int c = (t >> 5) * 16 + (t & 15);
        if constexpr (Fold16) {
            v0 = (t & 16) ? fvec4{} : weight[t];
        } else {
            v0 = weight[t];
        }
        v1 = (t & 16) ? fvec4{} : weight[768 + c];
    }
    // #683 G06 fix: broadcast valid lane&3 (slice==0) dot product across all 8 slices (0..7).
    DEV float apply(const float* x, int lane) const {
        const auto* vec = reinterpret_cast<const W21Feeder*>(x);
        const W21Feeder lo = vec[(lane & 3) + 4 * (lane >> 4)], hi = vec[(lane & 3) + 8];
        const W21Feeder left = __builtin_bit_cast(W21Feeder, v0);
        const W21Feeder right = __builtin_bit_cast(W21Feeder, v1);
        W21F8 d = {}, z = {};
        const W21I8 a = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const W21I8 b = {left.x, left.y, left.z, left.w, right.x, right.y, right.z, right.w};
        __musa_fmma_m16n16k32_mma(reinterpret_cast<int*>(&d), reinterpret_cast<const int*>(&a),
                                   reinterpret_cast<const int*>(&b), reinterpret_cast<const int*>(&z),
                                   0, 0, 0, 0, 1, 1);
        const float res = (d[0] + d[3]) + __shfl_xor_sync(0xffffffffu, d[4], 4);
        return __shfl_sync(0xffffffffu, res, lane & 3);
    }
};

DEV void w20_readout_0bar_g06(int warp, int lane, float inv0, float inv1,
                              const gfloat* invs, Moments& m, const Alignment& a,
                              RoF3Persist& rp, RoWork& w, float* out, gfloat* dx_plane) {
    constexpr float sqrt2 = 1.4142135623730951f;

    if (warp < 2) {
        const int idx = 8 + lane;
        float d1_tmp = 0.0f;
        const float dm_ang = w20_norm_dm_hoist(idx, m, inv1, d1_tmp);
        if (warp == 0) {
            m.dm[idx] = dm_ang;
            if (!lane) {
                m.dd[1] = d1_tmp;
                g06_emit_dx(out, dx_plane, 61, d1_tmp * invs[61]);
            }
        }
        const int j = lane & 3, rbase = lane & 28;
        const float d0 = __shfl_sync(0xffffffffu, dm_ang, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_ang, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_ang, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_ang, rbase + 3);
        const float proj = (lane < 12)
            ? (d0 * a.a1[0][j] + d1 * a.a1[1][j] + d2 * a.a1[2][j] + d3 * a.a1[3][j])
            : (d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j]);
        if (warp == 0) {
            if (lane < 12) rp.dv[lane >> 2][j] = proj;
            else rp.dt2[(lane - 12) >> 2][j] = proj;
        }
        const int k = warp;
        const int mc = lane < 5 ? lane : 0;
        const float t0 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 0);
        const float t1 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 1);
        const float t2 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 2);
        const float t3 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 3);
        const float dpk_v = t0 * a.wp[0][k] + t1 * a.wp[1][k] + t2 * a.wp[2][k] + t3 * a.wp[3][k];
        if (lane < 5) (k ? rp.dq : rp.dp)[lane] = dpk_v;

        const float dp0 = __shfl_sync(0xffffffffu, dpk_v, 0);
        const float dp1 = __shfl_sync(0xffffffffu, dpk_v, 1);
        const float dp2 = __shfl_sync(0xffffffffu, dpk_v, 2);
        const float dp3 = __shfl_sync(0xffffffffu, dpk_v, 3);
        const float dp4 = __shfl_sync(0xffffffffu, dpk_v, 4);
        const float dvx_j = __shfl_sync(0xffffffffu, proj, 0 + j);
        const float dvy_j = __shfl_sync(0xffffffffu, proj, 4 + j);
        const float dvz_j = __shfl_sync(0xffffffffu, proj, 8 + j);
        if (lane < 4) {
            constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
            const float Q_xx = rp.Q[k][0][0], Q_xy = rp.Q[k][1][0], Q_xz = rp.Q[k][2][0];
            const float Q_yy = rp.Q[k][1][1], Q_yz = rp.Q[k][1][2], Q_zz = rp.Q[k][2][2];
            const float ux = rp.u_probe[k][j][0], uy = rp.u_probe[k][j][1], uz = rp.u_probe[k][j][2];
            const float vx = rp.v[0][j], vy = rp.v[1][j], vz = rp.v[2][j];
            const float dQ_xy = dp0 * inv_s2, dQ_yz = dp1 * inv_s2, dQ_xz = dp3 * inv_s2;
            const float dQ_xx = -dp2 * inv_s6 + dp4 * inv_s2;
            const float dQ_yy = -dp2 * inv_s6 - dp4 * inv_s2;
            const float dQ_zz = 2.0f * dp2 * inv_s6;
            save_Q(rp.dQ[k], j, dQ_xx, dQ_yy, dQ_zz, dQ_xy, dQ_yz, dQ_xz);
            const float dux = dQ_xx * vx + dQ_xy * vy + dQ_xz * vz + Q_xx * dvx_j + Q_xy * dvy_j + Q_xz * dvz_j;
            const float duy = dQ_xy * vx + dQ_yy * vy + dQ_yz * vz + Q_xy * dvx_j + Q_yy * dvy_j + Q_yz * dvz_j;
            const float duz = dQ_xz * vx + dQ_yz * vy + dQ_zz * vz + Q_xz * dvx_j + Q_yz * dvy_j + Q_zz * dvz_j;
            rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy;
            rp.du_probe[k][j][2] = duz; rp.du_probe[k][j][3] = 0.0f;
            const int qb = 52 + 4 * k + j;
            g06_emit_dx(out, dx_plane, qb, (2.0f * (dux * ux + duy * uy + duz * uz)) * invs[qb]);
        }
        __syncwarp(0xffffffffu);
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const float dvi0 = __shfl_sync(0xffffffffu, proj, 0 + ri);
        const float dvi1 = __shfl_sync(0xffffffffu, proj, 4 + ri);
        const float dvi2 = __shfl_sync(0xffffffffu, proj, 8 + ri);
        if (lane < 10) {
            const int rj = ro_tri_j(lane), slot = 28 + 2 * lane + k;
            const float sc = ri == rj ? -0.4472135954999579f : -0.6324555320336759f;
            const float d = (dvi0 * rp.u_probe[k][rj][0] + rp.v[0][ri] * rp.du_probe[k][rj][0])
                          + (dvi1 * rp.u_probe[k][rj][1] + rp.v[1][ri] * rp.du_probe[k][rj][1])
                          + (dvi2 * rp.u_probe[k][rj][2] + rp.v[2][ri] * rp.du_probe[k][rj][2]);
            g06_emit_dx(out, dx_plane, slot, sc * d * invs[slot]);
        }
    } else if (warp == 2) {
        float d_tmp = 0.0f;
        const int idx = lane < 12 ? (8 + lane) : ((lane >= 16 && lane < 24) ? (lane - 16) : 0);
        const float inv_use = lane < 12 ? inv1 : inv0;
        const float dm_val = (lane < 12 || (lane >= 16 && lane < 24))
            ? w20_norm_dm_hoist(idx, m, inv_use, d_tmp) : 0.0f;
        if (lane >= 16 && lane < 24) {
            const int sc_k = lane - 16;
            m.dm[sc_k] = dm_val;
            g06_emit_dx(out, dx_plane, sc_k, dm_val * invs[sc_k]);
            g06_emit_dx(out, dx_plane, 62 + sc_k, 0.0f);
            if (sc_k == 0) {
                m.dd[0] = d_tmp;
                g06_emit_dx(out, dx_plane, 60, d_tmp * invs[60]);
            }
        }
        const int j = lane & 3, rbase = (lane < 12 ? (lane & 12) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_val, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_val, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_val, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_val, rbase + 3);
        const float dv = d0 * a.a1[0][j] + d1 * a.a1[1][j] + d2 * a.a1[2][j] + d3 * a.a1[3][j];
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const int rj = lane < 10 ? ro_tri_j(lane) : 0;
        const float dvi0 = __shfl_sync(0xffffffffu, dv, 0 + ri);
        const float dvi1 = __shfl_sync(0xffffffffu, dv, 4 + ri);
        const float dvi2 = __shfl_sync(0xffffffffu, dv, 8 + ri);
        const float dvj0 = __shfl_sync(0xffffffffu, dv, 0 + rj);
        const float dvj1 = __shfl_sync(0xffffffffu, dv, 4 + rj);
        const float dvj2 = __shfl_sync(0xffffffffu, dv, 8 + rj);
        if (lane < 10) {
            float d = (dvi0 * rp.v[0][rj] + rp.v[0][ri] * dvj0)
                    + (dvi1 * rp.v[1][rj] + rp.v[1][ri] * dvj1)
                    + (dvi2 * rp.v[2][rj] + rp.v[2][ri] * dvj2);
            if (ri != rj) d *= sqrt2;
            g06_emit_dx(out, dx_plane, 8 + lane, d * invs[8 + lane]);
        }
    } else if (warp == 3) {
        if (lane < 26) w21_feed_f16(out, 70 + lane, 0.0f);
        float d_tmp = 0.0f;
        const float dm_t2 = lane < 20 ? w20_norm_dm_hoist(20 + lane, m, inv1, d_tmp) : 0.0f;
        const int j = lane & 3, rbase = (lane < 20 ? (lane & 28) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_t2, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_t2, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_t2, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_t2, rbase + 3);
        const float dt2 = d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j];
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const int rj = lane < 10 ? ro_tri_j(lane) : 0;
        float d = 0.f;
        #pragma unroll
        for (int h = 0; h < 5; ++h) {
            const float dti = __shfl_sync(0xffffffffu, dt2, 4 * h + ri);
            const float dtj = __shfl_sync(0xffffffffu, dt2, 4 * h + rj);
            d += dti * rp.t2[h][rj] + rp.t2[h][ri] * dtj;
        }
        if (lane < 10) {
            if (ri != rj) d *= sqrt2;
            g06_emit_dx(out, dx_plane, 18 + lane, d * invs[18 + lane]);
        }
    } else if (warp >= 4 && warp <= 6) {
        float d_tmp = 0.0f;
        const float dm_t2 = lane < 20 ? w20_norm_dm_hoist(20 + lane, m, inv1, d_tmp) : 0.0f;
        const int j = lane & 3, rbase = (lane < 20 ? (lane & 28) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_t2, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_t2, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_t2, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_t2, rbase + 3);
        const float dt2 = d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j];
        const int kq = lane < 10 ? (lane / 5) : 0;
        const int mc = lane < 10 ? (lane % 5) : 0;
        const float t0 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 0);
        const float t1 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 1);
        const float t2 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 2);
        const float t3 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 3);
        const float dpq = t0 * a.wp[0][kq] + t1 * a.wp[1][kq] + t2 * a.wp[2][kq] + t3 * a.wp[3][kq];
        const Sym dP = w26_stf5_g06_sfu(
            __shfl_sync(0xffffffffu, dpq, 0), __shfl_sync(0xffffffffu, dpq, 1),
            __shfl_sync(0xffffffffu, dpq, 2), __shfl_sync(0xffffffffu, dpq, 3),
            __shfl_sync(0xffffffffu, dpq, 4));
        const Sym dQ = w26_stf5_g06_sfu(
            __shfl_sync(0xffffffffu, dpq, 5), __shfl_sync(0xffffffffu, dpq, 6),
            __shfl_sync(0xffffffffu, dpq, 7), __shfl_sync(0xffffffffu, dpq, 8),
            __shfl_sync(0xffffffffu, dpq, 9));
        if (warp <= 5) {
            if (lane < 2) {
                const int k = warp - 4;
                const Sym r = stf(k ? rp.q : rp.p);
                const Sym rr = rp.product[k].get();
                const Sym drr = anti(r, k ? dQ : dP);
                if (!lane) w.dproduct[k].put(drr);
                const int slot = 48 + 2 * k + lane;
                const float scale = (lane == k ? 1.0f : 1.7320508075688772f) * TraceScale;
                const Sym x = stf(lane ? rp.q : rp.p);
                const Sym dx = lane ? dQ : dP;
                g06_emit_dx(out, dx_plane, slot, scale * (trace_product(drr, x) + trace_product(rr, dx)) * invs[slot]);
            }
        } else if (lane < 6) {
            const Sym P = stf(rp.p), Q = stf(rp.q);
            w.dproduct[2].e[lane][0] = w26_g06_anti_comp(dP, Q, lane) + w26_g06_anti_comp(P, dQ, lane);
        }
    }
}

struct EarlyPreW20 {
    float z, cs, dg, db, s0, c0, m0, m40;
    template<class G>
    DEV void preload(View view, int row, int t, const Moments& m, const G* gr) {
        #pragma clang fp contract(off)
        const int lane = int(threadIdx.x) & 31, l = 1 + (lane >> 2), k = 8 + lane;
        const gfloat* saved = ATOM(Z) + 40 * row;
        const gfloat* coeff = view.cs + 9 * row;
        z = saved[k];
        cs = coeff[l];
        const float g = gr[lane];
        dg = g * m.sums[t][k];
        db = g * m.sums[t][40 + l];
        s0 = 0.f; c0 = 0.f; m0 = 0.f; m40 = 0.f;
        if (lane < 8) {
            const float g0 = gr[32 + lane];
            s0 = saved[lane];
            c0 = coeff[0];
            m0 = g0 * m.sums[t][lane];
            m40 = g0 * m.sums[t][40];
        }
    }
    DEV void emit_angular(gfloat* out, const float* tg_sc, float a) const {
        #pragma clang fp contract(off)
        const int lane = int(threadIdx.x) & 31;
        const float x = sum_angular(fmaf(a, z, dg));
        const float y = sum_angular(fmaf(a, cs, db));
        if (lane < 8) {
            const float tg0 = tg_sc[lane];
            const float dg0 = fmaf(tg0, s0, m0);
            const float db0 = fmaf(tg0, c0, m40);
            out[lane]     = lane < 4 ? x + dg0 : dg0;
            out[lane + 8] = lane < 4 ? y + db0 : db0;
        }
    }
};

DEV void g06_add_dir_base(View view, int atom_id, int pair, int lane,
                          float dk, float dp, float dk0, float dp0,
                          float& a, float& d) {
    const gfloat* gr = ATOM(G_RED) + atom_id * 48;
    const float g = gr[lane];
    const float x = sum_angular(dk * g);
    const float y = sum_angular(dp * g);
    if (lane < 8) {
        const float g0 = gr[32 + lane];
        const float x0 = dk0 * g0, y0 = dp0 * g0;
        const float gamma = view.pf[pair * DPA4C_V7_PF_STRIDE + lane];
        a += gamma * (lane < 4 ? x + x0 : x0);
        d += gamma * (lane < 4 ? y + y0 : y0);
    }
}

// #577 Step B: Companion base twin_adjoint (G_RED only, 0 TG!) with parallel i+j G_RED preload!
DEV float g06_twin8_base_pf(View view, ivec4 meta, fvec4 e, fvec4 env,
                            float dx, float dy, float dz, int lane) {
    const int i = meta.y, j = meta.z, l = 1 + (lane >> 2);
    const float su = project(e, dx, dy, dz);
    float dk, dp;
    (void)tangent(l, e, env, dx, dy, dz, su, dk, dp);
    const float dk0 = env.y * su, dp0 = env.x * su;
    const bool twin = (meta.w & CERTIFIED) != 0;
    const gfloat* gri = ATOM(G_RED) + i * 48;
    const gfloat* grj = ATOM(G_RED) + (twin ? j : i) * 48;
    const float gi = gri[lane];
    const float gj = twin ? grj[lane] : 0.0f;
    float gi0 = 0.f, gami = 0.f, gj0 = 0.f, gamj = 0.f;
    if (lane < 8) {
        gi0 = gri[32 + lane];
        gami = view.pf[(meta.w & 15) * DPA4C_V7_PF_STRIDE + lane];
        if (twin) {
            gj0 = grj[32 + lane];
            gamj = view.pf[((meta.w >> 4) & 15) * DPA4C_V7_PF_STRIDE + lane];
        }
    }
    const float xi = sum_angular(dk * gi);
    const float yi = sum_angular(dp * gi);
    float a = 0.f, d = 0.f;
    if (lane < 8) {
        const float x0 = dk0 * gi0, y0 = dp0 * gi0;
        a = gami * (lane < 4 ? xi + x0 : x0);
        d = gami * (lane < 4 ? yi + y0 : y0);
    }
    if (twin) {
        const float chi = l <= 3 ? -1.0f : 1.0f;
        const float xj = sum_angular((chi * dk) * gj);
        const float yj = sum_angular((chi * dp) * gj);
        if (lane < 8) {
            const float x0 = dk0 * gj0, y0 = dp0 * gj0;
            a += gamj * (lane < 4 ? xj + x0 : x0);
            d += gamj * (lane < 4 ? yj + y0 : y0);
        }
    }
    const float deriv = __shfl_sync(0xffffffffu, d, lane & 7);
    return lane < 8 ? a : deriv;
}

template<bool TwinPF, bool Xray>
DEV void g06_b3_3l_body(View view, int plane, int k4, uint64_t __attribute__((address_space(1)))* clk) {
    const int bid = int(blockIdx.x), tid = int(threadIdx.x);
    const int n = view.row->n_real;
    const int task = bid - n;

    // Unified fixed-grid + dynamic-grid early exit (CTA-uniform!)
    if (task >= 0 && 3 * task >= view.row->work_tiles) return;

    alignas(32) __shared__ G06B3Node3L ns;

    if (task >= 0) {
        // =====================================================================
        // COMPANION PATH: 3 tiles/CTA (3 x 256T) -> Q gather + RAD_FACT + PRAD!
        // =====================================================================
        uint64_t ct0 = 0, ct1 = 0, ct2 = 0;
        if constexpr (Xray) { if (!tid) ct0 = clock64(); }

        const int part = tid >> 8, lt = tid & 255;
        const int warp = lt >> 5, lane = lt & 31, half = lane >> 4, u = lane & 15;
        const int tile = 3 * task + part;
        const bool tile_live = tile < view.row->work_tiles;
        const int r = tile * 8 + warp;
        const bool live = tile_live && (r < view.row->work_count);
        const int work = view.row->work_base + (live ? r : 0);
        const ivec4 meta = tile_live ? reinterpret_cast<const gint4*>(view.metadata)[work] : ivec4{};
        const fvec4 e    = tile_live ? reinterpret_cast<const gvec4*>(view.direction)[work] : fvec4{};
        const fvec4 env  = tile_live ? reinterpret_cast<const gvec4*>(view.environment)[work] : fvec4{};

        auto& ps = ns.comp[part];
        // 1. Half-warp bit-exact FP64 Q[i] (half=0) & Q[j] (half=1) gather from AS5_MAIL!
        if (live && !(meta.w & SELF_IMAGE)) {
            const int atom = half ? meta.z : meta.y;
            const gint32* cp_a = view.rev + 72 * (view.row->type_off + atom);
            const int deg_a = cp_a[2] - cp_a[0];
            const ivec2 row_a = reinterpret_cast<const gint2*>(cp_a + 4)[deg_a];
            const int comp_ax = u >= 8 ? 2 : (u >> 2);
            const double target = view.label_f[3 * atom + comp_ax];
            double fx = 0.0, fy = 0.0, fz = 0.0;
            #pragma unroll
            for (int p2 = 0; p2 < 2; ++p2) {
                const int x = 16 * p2 + u;
                if (unsigned(row_a.y) & (1u << x)) {
                    const auto* mail = reinterpret_cast<const gvec4*>(view.rec_f) + (row_a.x & 65535) + x;
                    const fvec4 a_m = mail[0], r_m = mail[plane];
                    fx += double(a_m.x) - double(r_m.x);
                    fy += double(a_m.y) - double(r_m.y);
                    fz += double(a_m.z) - double(r_m.z);
                }
            }
            const double z64 = shfl_xor_f64(u < 8 ? fz : fx, 8);
            const double w64 = shfl_xor_f64(fy, 8);
            const double x64 = u < 8 ? fx + z64 : z64 + fz;
            const double y64 = fy + w64;
            const double other = shfl_xor_f64((u < 4) ? y64 : x64, 4);
            const double self_v = (u < 4 || u >= 8) ? x64 : y64;
            double sum = (u & 4) ? other + self_v : self_v + other;
            sum += shfl_xor_f64(sum, 2);
            sum += shfl_xor_f64(sum, 1);
            if (!(u & 3) && u < 12)
                ps.q_pair[warp][half][comp_ax] = float(view.row->loss_f_scale * (sum - target));
        }
        __syncwarp(0xffffffffu);
        if constexpr (Xray) { if (!tid) ct1 = clock64(); }

        // 2. Write RAD_FACT[r][64..167] (plus zero unused p1 / padding rows) + stage SpatialV2G06!
        const gfloat* w_src = view.p_src;
        if (tile_live) {
            gfloat* rf_out = w20_factor_row(view.jz, r);
            if (!live) {
                #pragma unroll 1
                for (int j = lane; j < A08_FACTORS; j += 32) rf_out[4 * j] = 0.0f;
                if (lane < 16) ps.rad.bs[warp][lane] = fvec4{0.f, 0.f, 0.f, 0.f};
                if (lane < 8)  ps.rad.grad[warp][lane] = w20_fvec2{0.f, 0.f};
                if (lane < 24) {
                    ps.rad.lm[warp][lane]      = w20_fvec2{0.f, 0.f};
                    ps.rad.lm[warp][24 + lane] = w20_fvec2{0.f, 0.f};
                    ps.rad.hdh[warp][lane]     = w20_fvec2{0.f, 0.f};
                }
            } else {
                if (!(meta.w & CERTIFIED)) rf_out[4 * (32 + lane)] = 0.0f;
                const gfloat* tape = view.rad_tape + meta.x * DPA4C_V7_TAPE_STRIDE;
                // Step A1: bessel_from_sc -> bs + RAD_FACT[Basis/Cosine] BEFORE ab_base!
                if (lane < 16) {
                    const w20_fvec2 sc2 = reinterpret_cast<const w20_gvec2*>(tape + SC)[lane];
                    const float freq = w_src[view.off[FREQ] + lane];
                    float b_v, db_v;
                    bessel_from_sc(e.w, freq, sc2.x, sc2.y, true, b_v, db_v);
                    ps.rad.bs[warp][lane] = fvec4{b_v, db_v, sc2.y, -freq * sc2.x};
                    rf_out[4 * (W20_Basis + lane)]  = b_v;
                    rf_out[4 * (W20_Cosine + lane)] = sc2.y;
                }
                float ab = 0.0f;
                if (!(meta.w & SELF_IMAGE)) {
                    const float dx = ps.q_pair[warp][0][0] - ps.q_pair[warp][1][0];
                    const float dy = ps.q_pair[warp][0][1] - ps.q_pair[warp][1][1];
                    const float dz = ps.q_pair[warp][0][2] - ps.q_pair[warp][1][2];
                    if constexpr (TwinPF) {
                        ab = g06_twin8_base_pf(view, meta, e, env, dx, dy, dz, lane);
                    } else {
                        const int l = 1 + (lane >> 2);
                        const float su = project(e, dx, dy, dz);
                        float dk, dp;
                        (void)tangent(l, e, env, dx, dy, dz, su, dk, dp);
                        const float dk0 = env.y * su, dp0 = env.x * su;
                        float a_acc = 0.0f, d_acc = 0.0f;
                        g06_add_dir_base(view, meta.y, meta.w & 15, lane, dk, dp, dk0, dp0, a_acc, d_acc);
                        if (meta.w & CERTIFIED) {
                            const float chi = l <= 3 ? -1.0f : 1.0f;
                            g06_add_dir_base(view, meta.z, (meta.w >> 4) & 15, lane, chi * dk, chi * dp, dk0, dp0, a_acc, d_acc);
                        }
                        const float deriv = __shfl_sync(0xffffffffu, d_acc, lane & 7);
                        ab = lane < 8 ? a_acc : deriv;
                    }
                }
                const float second = __shfl_sync(0xffffffffu, ab, 8 + (lane & 7));
                if (lane < 8) ps.rad.grad[warp][lane] = w20_fvec2{ab, second};

                // Step A2: PRE/DPRE + RW1 (runtime k4 prevents LSU_LD_B256!) -> RAD_FACT[Gate/Hidden] + lm/hdh!
                const int h = lane < 24 ? lane : 0;
                const gfloat* rwp = w_src + view.off[RW1] + 8 * h;
                const fvec4 rw0 = *reinterpret_cast<const gvec4*>(rwp);
                const fvec4 rw1 = *reinterpret_cast<const gvec4*>(rwp + k4);
                float lv = 0.f, dv_ab = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lv    = fmaf(rw0[j], __shfl_sync(0xffffffffu, ab, j), lv);
                    dv_ab = fmaf(rw0[j], __shfl_sync(0xffffffffu, ab, 8 + j), dv_ab);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lv    = fmaf(rw1[j], __shfl_sync(0xffffffffu, ab, 4 + j), lv);
                    dv_ab = fmaf(rw1[j], __shfl_sync(0xffffffffu, ab, 12 + j), dv_ab);
                }
                if (lane < 24) {
                    const float a_in = tape[PRE + h],  v_in = tape[PRE + 24 + h];
                    const float da   = tape[DPRE + h], dv   = tape[DPRE + 24 + h];
                    float f, d1, d2;
                    silu_d012(a_in, f, d1, d2);
                    const float d1v = d1 * v_in, fv = f * v_in;
                    rf_out[4 * (W20_Gate + h)]      = d1v;
                    rf_out[4 * (W20_Gate + 24 + h)] = f;
                    rf_out[4 * (W20_Hidden + h)]    = fv;
                    ps.rad.lm[warp][h]      = w20_fvec2{lv * d1v + dv_ab * fmaf(d2 * da, v_in, d1 * dv), dv_ab * d1v};
                    ps.rad.lm[warp][24 + h] = w20_fvec2{lv * f + dv_ab * (d1 * da), dv_ab * f};
                    ps.rad.hdh[warp][h]     = w20_fvec2{fv, fmaf(d1 * da, v_in, f * dv)};
                }
            }
        }
        const int r0 = lt >> 4, k = lt & 15;
        float om[3] = {};
        if (tile_live) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) om[j] = w_src[view.off[RW0] + r0 * 48 + k + 16 * j];
        }
        __syncthreads_lm();
        if constexpr (Xray) { if (!tid) ct2 = clock64(); }

        if (tile_live) {
            float gw[3] = {}, df[3] = {}, val = 0.f, der = 0.f;
            if (lt < 192) {
                const int hu = bounded(lt >> 3, 24), c = lt & 7;
                #pragma unroll 4
                for (int t = 0; t < 8; ++t) {
                    const w20_fvec2 hh = ps.rad.hdh[t][hu];
                    const w20_fvec2 gg = ps.rad.grad[t][c];
                    val = fmaf(hh.x, gg.x, val);
                    der = fmaf(hh.y, gg.y, der);
                }
            }
            #pragma unroll 2
            for (int t = 0; t < 8; ++t) {
                const fvec4 base = ps.rad.bs[t][r0];
                #pragma unroll
                for (int ku = 0; ku < 3; ++ku) {
                    const w20_fvec2 p = ps.rad.lm[t][k + 16 * ku];
                    gw[ku] = fmaf(base.y, p.y, fmaf(base.x, p.x, gw[ku]));
                    df[ku] = fmaf(base.w, p.y, fmaf(base.z, p.x, df[ku]));
                }
            }
            float omega = 0.f;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int x = r0 * 48 + k + 16 * j;
                view.prad[tile * DPA4C_V7_PRAD_STRIDE + 16 + x] = gw[j];
                omega = fmaf(om[j], df[j], omega);
            }
            #pragma unroll
            for (int m = 8; m; m >>= 1) omega += __shfl_xor_sync(0xffffffffu, omega, m);
            if (!k) view.prad[tile * DPA4C_V7_PRAD_STRIDE + r0] = omega;
            if (lt < 192) view.prad[tile * DPA4C_V7_PRAD_STRIDE + 784 + lt] = val + der;
        }
        if constexpr (Xray) {
            __syncthreads_lm();
            if (!tid && task < 16) {
                const uint64_t ct3 = clock64();
                const int base = (16 + task) * 16;
                clk[base + 0] = ct1 - ct0;
                clk[base + 2] = ct2 - ct1;
                clk[base + 4] = ct3 - ct2;
                clk[base + 6] = ct3 - ct0;
            }
        }
        return;
    }

    // =========================================================================
    // ATOM PATH (i = bid < n): Proven 66r b3_w19b + W10..21 EndpointPlanG06!
    // =========================================================================
    const int i = bid;
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
    if constexpr (Xray) { if (!tid) t0 = clock64(); }

    const int desc_t = view.type[i];
    const int ti = desc_t & 1;
    const unsigned active_ep_warps = unsigned(desc_t) >> 1;
    const int warp = tid >> 5, lane = tid & 31;
    const gint32* cp = view.rev + 72 * (view.row->type_off + i);
    const int lo = cp[0], degree = cp[2] - lo;
    auto& sc = ns.atom.sc;

    // Bar 0..1: gather (NO e_red here -> -0.61 us proven!)
    FitPair tape_lane = {};
    if (lane < 12) {
        const auto* pairs = reinterpret_cast<const GFitPair*>(ATOM(FIT) + (i * FIT_PLANES + Z0) * 96);
        tape_lane = pairs[12 * warp + lane];
    }
    const int t = warp < 11 ? 0 : 1, w = warp - 11 * t;
    const int lo_t = cp[t] - lo, len_t = cp[t + 1] - cp[t];
    const int h = w < 2 ? 0 : (w < 10 ? w - 1 : 18), z_idx = w < 10 ? h + 9 : 19;
    const int at = lo_t + lane;
    const bool keep = warp < 22 && lane < len_t;
    float ax = 0.f, ay = 0.f, az = 0.f, bx = 0.f, by = 0.f, bz = 0.f;
    if (keep) {
        const int idx = view.row->rec_base + lo + at;
        const gfloat* r = view.kp + 60 * idx;
        ax = r[3 * h]; ay = r[3 * h + 1]; az = r[3 * h + 2];
        bx = r[3 * z_idx]; by = r[3 * z_idx + 1]; bz = r[3 * z_idx + 2];
    }
    if (tid >= 640 && tid - 640 < 4 * degree) {
        const int slot = (tid - 640) / 4, k = tid & 3;
        *reinterpret_cast<fvec4*>(sc.storage.pre.jet[k][slot]) =
            reinterpret_cast<const gvec4*>(view.jet)[k * plane + lo + slot];
    }
    const double lf_scale = view.row->loss_f_scale;
    const auto* rows = reinterpret_cast<const gint2*>(cp + 4);
    const int b = tid >> 4, u = tid & 15;
    if ((b & ~1) <= degree) {
        const ivec2 row = rows[b <= degree ? b : 0];
        const int atom = row.x >> 16;
        const int component = u >= 8 ? 2 : (u >> 2);
        const double target = view.label_f[3 * atom + component];
        double fx = 0.0, fy = 0.0, fz = 0.0;
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int x = 16 * part + u;
            if (unsigned(row.y) & (1u << x)) {
                const auto* mail = reinterpret_cast<const gvec4*>(view.rec_f) + (row.x & 65535) + x;
                const fvec4 a_v = mail[0], r_v = mail[plane];
                fx += double(a_v.x) - double(r_v.x);
                fy += double(a_v.y) - double(r_v.y);
                fz += double(a_v.z) - double(r_v.z);
            }
        }
        const double zv = shfl_xor_f64(u < 8 ? fz : fx, 8);
        const double wv = shfl_xor_f64(fy, 8);
        const double xv = u < 8 ? fx + zv : zv + fz;
        const double yv = fy + wv;
        const double other = shfl_xor_f64((u < 4) ? yv : xv, 4);
        const double self = (u < 4 || u >= 8) ? xv : yv;
        double sum = (u & 4) ? other + self : self + other;
        sum += shfl_xor_f64(sum, 2);
        sum += shfl_xor_f64(sum, 1);
        if (!(u & 3) && u < 12 && b <= degree) {
            const float value = float(lf_scale * (sum - target));
            sc.storage.pre.q_edge[b][component] = value;
            if (b == degree) {
                view.force[3 * i + component] = sum;
                ATOM(Q)[3 * i + component] = value;
            }
        }
    }
    load_alignment(view, view.p_src, sc.a, unsigned(tid - 736));
    if (tid >= 728) sc.m.m[tid - 728] = ATOM(MOM)[i * 40 + tid - 728];
    __syncthreads_lm();
    if constexpr (Xray) { if (!tid) t1 = clock64(); }

    // Bar 1..2: W0..21 PURE edge_mom || W22 1w e_red+div || W23 rp(loop)+pair_word!
    if (warp < 22) {
        float tx = 0.f, ty = 0.f;
        if (keep) {
            const float* c_q = sc.storage.pre.q_edge[degree];
            const float* q = sc.storage.pre.q_edge[at];
            const float x = c_q[0] - q[0], y = c_q[1] - q[1], d = c_q[2] - q[2];
            tx = fmaf(az, d, fmaf(ax, x, ay * y));
            ty = fmaf(bz, d, fmaf(bx, x, by * y));
        }
        const int part = lane & 7, quad = lane >> 3;
        const int cc = w == 1 ? 1 : 0;
        const auto& jets = sc.storage.pre.jet;
        float vx = 0.f, vy = 0.f, ds = 0.f, dd = 0.f;
        #pragma unroll 2
        for (int k = 0; k < len_t; k += 8) {
            const int id = k + part, ed = lo_t + id;
            const float x = __shfl_sync(0xffffffffu, tx, id);
            const float y = __shfl_sync(0xffffffffu, ty, id);
            if (id < len_t) {
                if (w < 10) {
                    vx = fmaf(x, jets[cc][ed][quad], vx);
                    vy = fmaf(y, jets[2 + cc][ed][quad], vy);
                }
                ds += x;
                dd += y;
            }
        }
        const float value = sum_8(vx + vy), aux = sum_8(ds), div = sum_8(dd);
        if (!part && w < 10) sc.m.sums[t][4 * w + quad] = value;
        if (w < 10) {
            if (w != 1 && !lane) sc.m.sums[t][40 + h] = aux;
        } else if (lane < 2) sc.m.sums[t][49 + lane] = lane ? div : aux;
    } else if (warp == 22) {
        double esum = 0.0;
        for (int k = lane; k < n; k += 32) esum += view.atom_e[k];
        esum = sum_32_f64(esum);
        if (!lane) {
            const double ge = view.row->loss_e_scale * (esum - view.row->label_e);
            const float gef = static_cast<float>(ge);
            sc.m.ge = gef;
            if (i == 0) {
                view.energy[0] = esum;
                view.ge[0] = ge;
                ATOM(GE_FIT)[0] = gef;
            }
        }
        if (lane < 2) sc.m.sums[2][32 + lane] = view.div[i * 2 + lane];
    } else {
        #pragma unroll
        for (int rk = lane; rk < W26_G06_RP_VEC4S; rk += 32) {
            reinterpret_cast<fvec4*>(static_cast<RoF1Persist*>(&sc.storage.post.rp))[rk] =
                w26_g06_rp_slot(view, i)[rk];
        }
        sc.m.sums[2][4 * (lane & 7) + (lane >> 3)] = pair_word(view, 32 * ti + lane);
    }
    __syncthreads_lm();
    if constexpr (Xray) { if (!tid) t2 = clock64(); }

    // Bar 2..3: RO_mix + hoisted inv0/inv1 + W0 FMMA16 Fold16=true IN-PLACE preload
    auto& s = sc.storage.post;
    const float* div_p = sc.m.sums[2] + 32;
    const float inv0 = __musa_rcp_rn_f(div_p[0]);
    const float inv1 = __musa_rcp_rn_f(div_p[1]);
    const unsigned gj = unsigned(tid - 224), hk = unsigned(tid - 352);
    if (gj < 64u) s.work.g[gj] = ATOM(G_DESC)[i * 70 + gj] * view.invs[gj];
    if (hk < 96u) s.saved.head_ge[hk] = view.p_src[view.off[HEAD] + hk] * sc.m.ge;
    const unsigned grk = unsigned(tid - 288);
    if (grk < 40u) s.fit.gred_cache[grk] = ATOM(G_RED)[48 * i + grk];
    constexpr int fmma_lstep = 2 * 96 * 96 / 4; // 4,608 gvec4s (IN-PLACE dead W^T_l slot)
    const auto* packed16 = reinterpret_cast<const gvec4*>(view.p_src + 3 * DPA4C_V7_BANK_STRIDE + 96 * 96);
    const int col = warp * 4 + (lane & 3), slice = lane >> 2;
    FMMA16Panel p_cur;
    p_cur.load<true>(packed16); // W0 FMMA16 Fold16=true (DX0[62..69]==0!)
    w20_readout_0bar_g06(warp, lane, inv0, inv1, view.invs, sc.m, sc.a, s.rp, s.work, s.fit.io,
                         ATOM(FIT) + (i * FIT_PLANES + DX0) * 96);
    __syncthreads_lm();
    if constexpr (Xray) { if (!tid) t3 = clock64(); }

    // Bar 3..8: ALL 6 mats 11-bit IEEE FP16 FMMA_161632 (1p, IN-PLACE) + W18..23 rw1_t/gamma preload!
    constexpr int stride = 96;
    gfloat* planes = ATOM(FIT) + i * FIT_PLANES * 96;
    float aux = 0.f, h_live = 0.f, adj_live = 0.f;
    float gh = s.saved.head_ge[col];

    {
        const float v = p_cur.apply(s.fit.io, lane);
        p_cur.load<false>(packed16 + 1 * fmma_lstep); // W1
        if (slice == 0) {
            aux = v;
            const float y = tape_lane.x * v;
            w21_feed_f16(s.fit.layer[0], col, y);
            h_live = y;
        }
        __syncthreads_lm();
    }
    {
        const float v = p_cur.apply(s.fit.layer[0], lane);
        p_cur.load<false>(packed16 + 2 * fmma_lstep); // W2
        const float dh0_res = __shfl_sync(0xffffffffu, h_live, lane & 3);
        if (slice == 1) {
            aux = v;
            const float y = fmaf(tape_lane.x, v, dh0_res);
            w21_feed_f16(s.fit.layer[1], col, y);
            h_live = y;
        }
        __syncthreads_lm();
    }
    {
        const float v = p_cur.apply(s.fit.layer[1], lane);
        p_cur.load<false>(packed16 + 2 * fmma_lstep + W21_FMMA_MAT); // W2^T
        const float dh1_res = __shfl_sync(0xffffffffu, h_live, (lane & 3) + 4);
        if (slice == 2) {
            aux = v;
            h_live = fmaf(tape_lane.x, v, dh1_res);
        }
    }
    {
        float* dz = s.fit.layer[0];
        if (slice == 2) {
            const float a_v = fmaf(tape_lane.y, aux, gh * tape_lane.x);
            w21_feed_f16(dz, col, a_v);
            adj_live = a_v;
        }
        __syncthreads_lm();
        gh += p_cur.apply(dz, lane);
        p_cur.load<false>(packed16 + 1 * fmma_lstep + W21_FMMA_MAT); // W1^T
    }
    {
        float* dz = s.fit.layer[1];
        if (slice == 1) {
            const float a_v = fmaf(tape_lane.y, aux, gh * tape_lane.x);
            w21_feed_f16(dz, col, a_v);
            adj_live = a_v;
        }
        __syncthreads_lm();
        gh += p_cur.apply(dz, lane);
        if (warp < 18) p_cur.load<false>(packed16 + 0 * fmma_lstep + W21_FMMA_MAT); // W0^T
    }
    auto* gr = mixed_gred<true>(s.fit, ATOM(G_RED) + 48 * i);
    EarlyPreW20 ep_ppf;
    const unsigned t_ep = unsigned(warp - 22);
    {
        float* dz = s.fit.layer[0];
        if (slice == 0) {
            const float a_v = fmaf(tape_lane.y, aux, gh * tape_lane.x);
            w21_feed_f16(dz, col, a_v);
            adj_live = a_v;
        }
        __syncthreads_lm();
        if (warp < 18) {
            const float gx = p_cur.apply(dz, lane);
            if (slice == 0 && col < 70) {
                const float scaled = gx * view.invs[col];
                if (col < 64) s.work.dg[col] = scaled;
                if (col >= 62) ATOM(PRO)[i * 48 + col - 22] = scaled;
            }
        } else {
            // Idle W18..23 (192 threads): preload transposed rw1_t[3][8][8] + gamma[32] + W22..23 ep_ppf.preload!
            const int idx = tid - 576;
            ns.atom.rw1_t[idx >> 6][idx & 7][(idx >> 3) & 7] = view.p_src[view.off[RW1] + idx];
            if (warp == 22) ns.atom.gamma[lane] = view.pf[(lane >> 3) * DPA4C_V7_PF_STRIDE + (lane & 7)];
            if (t_ep < 2u) ep_ppf.preload(view, i * 2 + int(t_ep), int(t_ep), sc.m, gr);
        }
    }
    if (slice < 3) {
        planes[(DH0 + slice) * stride + col] = h_live;
        planes[(TGZ0 + slice) * stride + col] = adj_live;
    }
    __syncthreads_lm();
    if constexpr (Xray) { if (!tid) t4 = clock64(); }

    // Bar 8..9: W0..9 revA || W10..21 EndpointPlanG06::issue!
    reverse_phase_a_lw<true>(warp, lane, s.rp, s.work, s.fit.rev, s.fit.cart, sc.m.m, sc.m.dd, inv0, gr, sc.m.tg);
    ProjectionG06 ep;
    const unsigned ep_w = unsigned(warp - 10);
    if (ep_w < active_ep_warps) ep.issue(view, i, int(ep_w), lane, ns.atom.gamma, k4);
    __syncthreads_lm();
    if constexpr (Xray) { if (!tid) t5 = clock64(); }

    // Post-Bar 9: W0..3 revM (PRO) || W10..21 Endpoint emit (RAD_FACT) || W22..23 PPF emit!
    if (warp < 4) {
        reverse_mixed_lw(warp, lane, sc.a, s.rp, s.work, s.fit.rev, s.fit.cart, sc.m.m, sc.m.dm, ATOM(PRO) + 48 * i);
    } else if (ep_w < active_ep_warps || t_ep < 2u) {
        float unused, dg;
        angular_grad<true>(sc.a, s.work, s.fit.rev, s.fit.cart, lane, unused, dg);
        const fvec4 weights = *reinterpret_cast<const fvec4*>(lane < 12 ? sc.a.a1[lane & 3] : sc.a.a2[lane & 3]);
        float dgm = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            dgm += __shfl_sync(0xffffffffu, dg, (lane & 28) + j) * weights[j];
        const float tg_ang = (dgm - gr[lane] * sc.m.dd[1]) * inv1;
        if (t_ep < 2u) {
            ep_ppf.emit_angular(ATOM(PPF) + 16 * (i * 2 + int(t_ep)), sc.m.tg, tg_ang);
        } else {
            ep.emit_lds_t(view.jz, sc.m.tg, ns.atom.rw1_t, tg_ang);
        }
    }
    if constexpr (Xray) {
        __syncthreads_lm();
        if (!tid && i < 16) {
            const uint64_t t6 = clock64();
            const int base = i * 16;
            clk[base + 0]  = t1 - t0;
            clk[base + 2]  = t2 - t1;
            clk[base + 4]  = t3 - t2;
            clk[base + 6]  = t4 - t3;
            clk[base + 8]  = t5 - t4;
            clk[base + 10] = t6 - t5;
            clk[base + 12] = t6 - t0;
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(768) void dpa4c_v7_b3_g06_ag5_prod(ARGS(B3G06_3L)) {
    BIND(B3G06_3L);
    (void)p1; (void)p4; (void)p5;
    if (view.row->bad) return;
    bind_geometry<false>(view);
    view.energy = view.atom_e + 160;
    view.ge     = view.atom_e + 162;
    view.force  = view.atom_e + 164;
    view.label_f += view.row->label_f_off;
    g06_b3_3l_body<false, false>(view, p2, p3, static_cast<uint64_t __attribute__((address_space(1)))*>(nullptr));
}
