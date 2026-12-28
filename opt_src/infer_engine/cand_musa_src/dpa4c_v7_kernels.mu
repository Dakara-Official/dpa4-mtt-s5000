// Native mp_31 companion for ABI 2690. The device descriptor retains all 43 v6 slots.
#include <musa_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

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
using Word = uint32_t;
static_assert(sizeof(uintptr_t) == sizeof(uint64_t), "Expected 64-bit device pointers");

static_assert(sizeof(fvec4) == 16 && alignof(fvec4) == 16, "aligned records");
__device__ __forceinline__ double wsum64_3arg(double x) {
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), m);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), m);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

namespace {
#define DEVICE __device__ __forceinline__

static_assert(sizeof(gfloat*) == 8 && sizeof(int) == 4 && sizeof(float) == 4, "kernel ABI");

DEVICE float sigmoid_fast(float g) {
    return 1.0f / (1.0f + exp2f(-g * 1.4426950408889634f));
}

// Branchless packed-integer upper-triangular 4x4 pair index helpers (0 <= ca <= cb <= 3 <-> idx in [0..9])
DEVICE void tri4_unpack(int idx, int& ca, int& cb) {
    constexpr uint32_t CA = (1u << 8)  | (1u << 10) | (1u << 12)
                          | (2u << 14) | (2u << 16) | (3u << 18);
    constexpr uint32_t CB = (1u << 2)  | (2u << 4)  | (3u << 6)
                          | (1u << 8)  | (2u << 10) | (3u << 12)
                          | (2u << 14) | (3u << 16) | (3u << 18);
    int sh = idx << 1;
    ca = static_cast<int>((CA >> sh) & 3u);
    cb = static_cast<int>((CB >> sh) & 3u);
}

DEVICE int tri4_pack_ordered(int ca, int cb) {
    return cb + ((ca * (7 - ca)) >> 1);
}

DEVICE int tri4_pack_sym(int c1, int c2) {
    int lo = (c1 < c2) ? c1 : c2;
    int hi = (c1 < c2) ? c2 : c1;
    return tri4_pack_ordered(lo, hi);
}

// Both readouts use pair starts 0, 4, 12, 16 (in floats).
constexpr int PQ_STRIDE = 12;
DEVICE int pq_slot(int r, int comp) {
    return r*PQ_STRIDE + comp + (comp >= 3);
}

constexpr float rt2 = 1.4142135623730951f, rt3 = 1.7320508075688772f;
constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
constexpr float c112 = -0.4472135954999579f, c112_s2 = -0.6324555320336759f;
constexpr float c1 = 0.23904572186687872f, c2 = 0.20701966780270625f;

DEVICE void cubic_grad(
    int comp, const float* spq, float& pp, float& pq, float& qq
) {
    float p0 = spq[0], p1 = spq[1], p2 = spq[2], p3 = spq[4], p4 = spq[5];
    float q0 = spq[12], q1 = spq[13], q2 = spq[14], q3 = spq[16], q4 = spq[17];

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

} // namespace

#if V7_GROUP == 1 || V7_GROUP == 3 || V7_GROUP == 4 || V7_GROUP == 5 || V7_GROUP == 6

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


__device__ __forceinline__ float harmonic_lane(int l, float ux, float uy, float uz) {
    #pragma clang fp contract(off)
    float h0 = ux;
    float h1 = uy;
    float h2 = uz;
    float h3 = 1.7320508075688772f * ux * uy;
    float h4 = 1.7320508075688772f * uy * uz;
    float h5 = 0.5f * fmaf(3.0f * uz, uz, -fmaf(ux, ux, fmaf(uy, uy, uz * uz)));
    float h6 = 1.7320508075688772f * ux * uz;
    float h7 = 0.8660254037844386f * fmaf(ux, ux, -(uy * uy));
    float lo = (l < 2) ? ((l == 0) ? h0 : h1) : ((l == 2) ? h2 : h3);
    float hi = (l < 6) ? ((l == 4) ? h4 : h5) : ((l == 6) ? h6 : h7);
    return (l < 4) ? lo : hi;
}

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

using Desc = const uint64_t*;

template <typename PtrT>
__device__ __forceinline__ PtrT desc_ptr(const uint64_t* __restrict__ desc, int slot) {
    return reinterpret_cast<PtrT>(static_cast<uintptr_t>(desc[slot]));
}

// W6.5-I2. Latch bad counts, indices and type IDs before discarding them.
namespace lowreg {
struct D3 { double x, y, z; };
__device__ __forceinline__ D3 delta(const double* x, const double* shifts, int i, int j, int s) {
    return {(x[3*j] - x[3*i]) + shifts[3*s],
            (x[3*j+1] - x[3*i+1]) + shifts[3*s+1],
            (x[3*j+2] - x[3*i+2]) + shifts[3*s+2]};
}

__device__ __forceinline__ float cubic(fvec4 q, float s) {
    return fmaf(fmaf(fmaf(q.w, s, q.z), s, q.y), s, q.x);
}

__device__ __forceinline__ float envelope(float u, float t) {
    float u2 = u*u;
    return (u2*u2) * (1.0f + t * (4.0f + t * (10.0f + t * (20.0f + t * 35.0f))));
}

__device__ __forceinline__ float radial(float r, float& de) {
    float u = fminf(fmaxf((6.0f-r) * (1.0f/6.0f), 0.0f), 1.0f);
    float t = 1.0f-u, t2 = t*t;
    de = r < 6.0f ? (-280.0f/6.0f) * (u*u*u) * t2 * t2 : 0.0f;
    return envelope(u, t);
}

struct Angular {
    float a, b;
    __device__ __forceinline__ void add(float h, float own0, float tx0, float own1, float tx1) {
        a += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
        b += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
    }
    __device__ __forceinline__ float fold(int lane) const {
        return fold_pair_xor<2>(a, b, lane);
    }
};

__device__ __forceinline__ float scalar_fold(fvec4 a, int lane) {
    return fold_pair_xor<2>(fold_pair_xor<1>(a.x, a.y, lane),
                            fold_pair_xor<1>(a.z, a.w, lane), lane);
}

static_assert(sizeof(Angular) == 8, "angular stride");

// K1 reads a one-time permutation of the same spline table as K3,
// [4 pairs][1536 bins][2 channels][4 coefficients].
__device__ __forceinline__ fvec4 accumulate(
    const gvec4* spline, int bin, float s, float e, const float* sc, const float* sh, fvec4& lo, fvec4& hi, int stride
) {
    fvec4 b{};
    #pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        const gvec4* sp = spline + 2*(1536*pair + bin);
        int c = 2*pair;
        float a0 = e * fmaf(cubic(sp[0], s), sc[c], sh[c]);
        float a1 = e * fmaf(cubic(sp[stride], s), sc[c+1], sh[c+1]);
        float u = lo.x+a0, v = lo.y+a1;
        lo = fvec4{lo.z, lo.w, hi.x, hi.y};
        hi = fvec4{hi.z, hi.w, u, v};
        if (pair < 2) b = fvec4{b.z, b.w, a0*e, a1*e};
    }
    return b;
}

#if V7_GROUP == 3 || V7_GROUP == 4 || V7_GROUP == 5 || V7_GROUP == 6
struct alignas(16) Workspace {
    float scale[4][64], bias[4][64];
    Angular upper[4][128];
};
static_assert(sizeof(Workspace) == 6144, "four K1 producers");

__device__ __forceinline__ void produce(const double* x, const gint32* type, const int* nbr, const int* cnt,
                    const double* shifts, const gfloat* sc, const gfloat* sh, const gvec4* spline,
                    gint32* act_nbr, gint32* act_cnt, int* ERR_FLAG,
                    int n, int types, int cap, int ns, Workspace& edge, float* red) {
    auto& scale = edge.scale;
    auto& bias = edge.bias;
    auto& upper = edge.upper;
    constexpr int L = 32;
    constexpr int owners = 128/L;
    int t = threadIdx.x, w = t/L, lane = t & (L-1), i = blockIdx.x*owners + w;
    int ti = i < n ? type[i] : 0;
    int count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 1);
        ti = count = 0;
    }
    int row = i*cap, active = 0;
    const Word below = (1u << lane)-1;
    for (int k = lane; k < 8*types; k += L) {
        scale[w][k] = sc[ti*types*8+k];
        bias[w][k] = sh[ti*types*8+k];
    }
    __syncthreads_lm();

    // Park only the upper angular rows in LMS across spline loads.
    Angular h0{}, h1{}, h2{}, h3{};
    #pragma unroll
    for (int k = 0; k < 4; ++k) upper[k][t] = {};
    fvec4 lo{}, hi{};
    float den = 0, den2 = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        Word raw = p < count ? Word(nbr[row+p]) : 0;
        int j = raw >> 10, sid = raw & 1023;
        bool valid = p < count && j < n && sid < ns;
        if (p < count && !valid && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 1);
        D3 v{};
        if (valid) v = delta(x, shifts, i, j, sid);
        double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
        bool keep = r2 > 0.0 && r2 <= 36.0;
        int tj = keep ? type[j] : 0;
        if (Word(tj) >= Word(types)) {
            if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 1);
            tj = 0;
        }
        Word mask = __ballot_sync(0xffffffffu, keep);
        if (keep) act_nbr[row+active+__popc(mask & below)] = int(raw) | (tj << 24);
        active += __popc(mask);
        float dx = float(v.x), dy = float(v.y), dz = float(v.z);
        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (keep) {
            float r = __musa_sqrt_f(dx*dx + dy*dy + dz*dz + 1.0e-14f);
            float inv = __musa_rcp_rn_f(r);
            ux = dx*inv; uy = dy*inv; uz = dz*inv;
            float unused, e = radial(r, unused), e2 = e*e;
            den += e2; den2 += e2*e2;
            float s;
            int bin = spline_bin_and_s(r, s);
            const int stride = 1 + (ns >> 16);
            b = accumulate(spline, bin, s, e, scale[w]+8*tj, bias[w]+8*tj, lo, hi, stride);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        h0.add(ux, a, c, f, g);
        h1.add(uy, a, c, f, g);
        h2.add(uz, a, c, f, g);
        h3.add(harmonic_lane(3, ux, uy, uz), a, c, f, g);
        #pragma unroll 1
        for (int l = 0; l < 4; ++l)
            upper[l][t].add(harmonic_lane(4+l, ux, uy, uz), a, c, f, g);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(0xffffffffu, density, 2);
    density += __shfl_xor_sync(0xffffffffu, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(upper[0][t].fold(lane), upper[1][t].fold(lane), lane);
    float r3 = fold_pair_xor<4>(upper[2][t].fold(lane), upper[3][t].fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane);
    float v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    red[lane] = i < n ? angular : 0.0f;
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 16) red[lane+32] = i < n && lane < 10 ? sd : 0.0f;
    if (!lane && i < n) act_cnt[i] = active;
}

#else
#define K1_ARGS \
    const double* __restrict__ x, const int* __restrict__ type, \
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts, \
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ spline, \
    gint32* __restrict__ act_nbr, gint32* __restrict__ act_cnt, gfloat* __restrict__ out, \
    int32_t* __restrict__ ERR_FLAG, int n, int types, int cap, int ns

template<bool COMPACT>
__device__ __forceinline__ void prepare(K1_ARGS) {
    constexpr int L = 32;
    constexpr int owners = 128/L;
    int t = threadIdx.x, w = t/L, lane = t & (L-1), i = blockIdx.x*owners + w;
    int ti = i < n ? type[i] : 0;
    int count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) atomicMax(ERR_FLAG, 1);
        ti = count = 0;
    }
    int row = i*cap, active = 0;
    const Word below = (1u << lane)-1;
    __shared__ __align__(16) fvec4 s_edge[4][128];
    // The host bounds CAP at 128 for the single-pass compact variant.
    if constexpr (COMPACT) {
        #pragma unroll 1
        for (int base = 0; base < count; base += 32) {
            int p = base + lane;
            Word raw = p < count ? Word(nbr[row+p]) : 0;
            int j = raw >> 10, sid = raw & 1023;
            bool valid = p < count && j < n && sid < ns;
            if (p < count && !valid) atomicMax(ERR_FLAG, 1);
            D3 v{};
            if (valid) v = delta(x, shifts, i, j, sid);
            double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
            bool keep = r2 > 0.0 && r2 <= 36.0;
            Word mask = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                int tj = type[j];
                if (Word(tj) >= Word(types)) { atomicMax(ERR_FLAG, 1); tj = 0; }
                int dst = active + __popc(mask & below);
                act_nbr[row+dst] = int(raw) | (tj << 24);
                s_edge[w][dst] = fvec4{float(v.x), float(v.y), float(v.z), __int_as_float(tj)};
            }
            active += __popc(mask);
        }
        if (!lane && i < n) act_cnt[i] = active;
        __syncthreads_lm();
        count = active;
    }
    __shared__ __align__(16) float scale[owners][64];
    __shared__ __align__(16) float bias[owners][64];
    for (int k = lane; k < 8*types; k += L) {
        scale[w][k] = sc[ti*types*8+k];
        bias[w][k] = sh[ti*types*8+k];
    }
    __syncthreads_lm();

    // Park only the upper angular rows in LMS across spline loads.
    __shared__ __align__(16) Angular upper[4][128];
    gfloat* red = out + (i < n ? 48*i : 0);
    Angular h0{}, h1{}, h2{}, h3{};
    #pragma unroll
    for (int k = 0; k < 4; ++k) upper[k][t] = {};
    fvec4 lo{}, hi{};
    float den = 0, den2 = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        bool keep;
        float dx = 0, dy = 0, dz = 0;
        int tj = 0;
        if constexpr (COMPACT) {
            // The last partial round still needs 32 lanes for the XOR folds.
            keep = p < count;
            if (keep) {
                fvec4 rec = s_edge[w][p];
                dx = rec.x; dy = rec.y; dz = rec.z;
                tj = __float_as_int(rec.w);
            }
        } else {
            Word raw = p < count ? Word(nbr[row+p]) : 0;
            int j = raw >> 10, sid = raw & 1023;
            bool valid = p < count && j < n && sid < ns;
            if (p < count && !valid) atomicMax(ERR_FLAG, 1);
            D3 v{};
            if (valid) v = delta(x, shifts, i, j, sid);
            double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
            keep = r2 > 0.0 && r2 <= 36.0;
            tj = keep ? type[j] : 0;
            if (Word(tj) >= Word(types)) { atomicMax(ERR_FLAG, 1); tj = 0; }
            Word mask = __ballot_sync(0xffffffffu, keep);
            if (keep) act_nbr[row+active+__popc(mask & below)] = int(raw) | (tj << 24);
            active += __popc(mask);
            dx = float(v.x); dy = float(v.y); dz = float(v.z);
        }

        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (keep) {
            float r = __musa_sqrt_f(dx*dx + dy*dy + dz*dz + 1.0e-14f);
            float inv = __musa_rcp_rn_f(r);
            ux = dx*inv; uy = dy*inv; uz = dz*inv;
            float unused, e = radial(r, unused), e2 = e*e;
            den += e2; den2 += e2*e2;
            float s;
            int bin = spline_bin_and_s(r, s);
            const int stride = 1 + (ns >> 16);
            b = accumulate(spline, bin, s, e, scale[w]+8*tj, bias[w]+8*tj, lo, hi, stride);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        h0.add(ux, a, c, f, g);
        h1.add(uy, a, c, f, g);
        h2.add(uz, a, c, f, g);
        h3.add(harmonic_lane(3, ux, uy, uz), a, c, f, g);
        #pragma unroll 1
        for (int l = 0; l < 4; ++l)
            upper[l][t].add(harmonic_lane(4+l, ux, uy, uz), a, c, f, g);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(0xffffffffu, density, 2);
    density += __shfl_xor_sync(0xffffffffu, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(upper[0][t].fold(lane), upper[1][t].fold(lane), lane);
    float r3 = fold_pair_xor<4>(upper[2][t].fold(lane), upper[3][t].fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane);
    float v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) red[lane] = angular;
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (i < n && lane < 16) red[lane+32] = lane < 10 ? sd : 0.0f;
    if constexpr (!COMPACT) {
        if (!lane && i < n) act_cnt[i] = active;
    }
}
#endif
} // namespace lowreg

#if V7_GROUP == 1
#define K1(NAME, COMPACT) \
extern "C" __global__ __launch_bounds__(128) void NAME(K1_ARGS) { \
    lowreg::prepare<COMPACT>(x, type, nbr, cnt, shifts, sc, sh, spline, act_nbr, act_cnt, out, \
                             ERR_FLAG, n, types, cap, ns); \
}

K1(v7_k1_compact_a08_p1, true)
K1(v7_k1_lowreg_x4_p1, false)
#undef K1
#undef K1_ARGS

// W6-I2. The low 16 bits of layout carry NS. Both pair pitches are contiguous.
__device__ __forceinline__ int shift_count(int layout) { return layout & 65535; }
__device__ __forceinline__ int vec_stride(int layout) { return 1 + (layout >> 16); }

namespace compact {
__device__ __forceinline__ void fault(gint32* err) {
    atomicMax((int*)err, 1);
}

struct D3 { double x, y, z; };
__device__ __forceinline__ D3 delta(const double* x, const double* shifts, int i, int j, int s) {
    return {(x[3*j] - x[3*i]) + shifts[3*s],
            (x[3*j+1] - x[3*i+1]) + shifts[3*s+1],
            (x[3*j+2] - x[3*i+2]) + shifts[3*s+2]};
}

__device__ __forceinline__ float cubic(fvec4 q, float s) {
    return fmaf(fmaf(fmaf(q.w, s, q.z), s, q.y), s, q.x);
}

__device__ __forceinline__ float envelope(float u, float t) {
    float u2 = u*u;
    return (u2*u2) * (1.0f + t * (4.0f + t * (10.0f + t * (20.0f + t * 35.0f))));
}

__device__ __forceinline__ float radial(float r) {
    float u = fminf(fmaxf((6.0f-r) * (1.0f/6.0f), 0.0f), 1.0f);
    return envelope(u, 1.0f-u);
}

struct Angular {
    float a, b;
    __device__ __forceinline__ void add(float h, float own0, float tx0, float own1, float tx1) {
        a += h * own0 + __shfl_xor_sync(0xffffffffu, h * tx0, 1);
        b += h * own1 + __shfl_xor_sync(0xffffffffu, h * tx1, 1);
    }
    __device__ __forceinline__ float fold(int lane) const {
        return fold_pair_xor<2>(a, b, lane);
    }
};

__device__ __forceinline__ float scalar_fold(fvec4 a, int lane) {
    return fold_pair_xor<2>(fold_pair_xor<1>(a.x, a.y, lane),
                            fold_pair_xor<1>(a.z, a.w, lane), lane);
}

static_assert(sizeof(Angular) == 8, "upper row stride");

// The SP_PAIR layout is [4][1536][2][4]. Rotate scalar accumulators by two.
__device__ __forceinline__ fvec4 accumulate(
    const gvec4* pairs, int stride, int bin, float s, float e,
    const float* sc, const float* sh, fvec4& lo, fvec4& hi
) {
    fvec4 b{};
    #pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        const gvec4* sp = pairs + 2*(1536*pair + bin);
        int c = 2*pair;
        float a0 = e * fmaf(cubic(sp[0], s), sc[c], sh[c]);
        float a1 = e * fmaf(cubic(sp[stride], s), sc[c+1], sh[c+1]);
        float u = lo.x+a0, v = lo.y+a1;
        lo = fvec4{lo.z, lo.w, hi.x, hi.y};
        hi = fvec4{hi.z, hi.w, u, v};
        if (pair < 2) b = fvec4{b.z, b.w, a0*e, a1*e};
    }
    return b;
}

template<int BUF_CAP, bool REG8>
__device__ __forceinline__ void prepare(
    const double* x, const int* type, const int* nbr, const int* cnt, const double* shifts,
    gint32* __restrict__ act_nbr, gint32* __restrict__ act_cnt, gfloat* __restrict__ red,
    const gvec4* pairs, const gfloat* sc, const gfloat* sh, gint32* err,
    int n, int types, int cap, int layout, Angular (*upper)[128]
) {
    static_assert(BUF_CAP % 32 == 0, "whole warps");
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, i = blockIdx.x*4 + w;
    const int64_t row = int64_t(i)*cap;
    const Word below = (1u << lane)-1;
    int ti = i < n ? type[i] : 0;
    int count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) fault(err);
        ti = count = 0;
    }
    __shared__ __align__(16) fvec4 s_edge[4][BUF_CAP];
    __shared__ __align__(16) float scale[4][64], bias[4][64];
    for (int k = lane; k < 8*types; k += 32) {
        scale[w][k] = sc[ti*types*8+k];
        bias[w][k] = sh[ti*types*8+k];
    }

    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    if constexpr (!REG8) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) upper[l][t] = {};
    }
    fvec4 lo{}, hi{};
    float den = 0, den2 = 0;
    int active = 0;
    // Only cap controls the outer loop. Even inactive warps join both barriers.
    // Scanning at most BUF_CAP raw slots bounds every local destination.
    #pragma unroll 1
    for (int chunk = 0; ; chunk += BUF_CAP) {
        int length = count-chunk < BUF_CAP ? count-chunk : BUF_CAP;
        int buf_cnt = 0;
        #pragma unroll 1
        for (int base = 0; base < length; base += 32) {
            int p = base + lane;
            Word raw = p < length ? Word(nbr[row+chunk+p]) : 0;
            int j = raw >> 10, sid = raw & 1023;
            bool valid = p < length && j < n && sid < shift_count(layout);
            if (p < length && !valid) fault(err);
            D3 v{};
            if (valid) v = delta(x, shifts, i, j, sid);
            double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
            bool keep = r2 > 0.0 && r2 <= 36.0;
            Word mask = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                int tj = type[j];
                if (Word(tj) >= Word(types)) { fault(err); tj = 0; }
                int dst = buf_cnt + __popc(mask & below);
                act_nbr[row+active+dst] = int(raw) | (tj << 24);
                s_edge[w][dst] = fvec4{float(v.x), float(v.y), float(v.z), __int_as_float(tj)};
            }
            buf_cnt += __popc(mask);
        }
        __syncthreads_lm();
        active += buf_cnt;

        // Partial rounds contribute zero in masked lanes but still run every XOR.
        #pragma unroll 1
        for (int base = 0; base < buf_cnt; base += 32) {
            int p = base + lane;
            float ux = 0, uy = 0, uz = 0;
            fvec4 b{};
            if (p < buf_cnt) {
                fvec4 v = s_edge[w][p];
                int col = 8*__float_as_int(v.w);
                float r = __musa_sqrt_f(v.x*v.x + v.y*v.y + v.z*v.z + 1.0e-14f);
                float inv = __musa_rcp_rn_f(r);
                ux = v.x*inv; uy = v.y*inv; uz = v.z*inv;
                float e = radial(r), e2 = e*e;
                den += e2; den2 += e2*e2;
                float s;
                int bin = spline_bin_and_s(r, s);
                b = accumulate(pairs, vec_stride(layout), bin, s, e,
                               scale[w]+col, bias[w]+col, lo, hi);
            }
            bool odd = lane & 1;
            float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
            float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
            h0.add(ux, a, c, f, g);
            h1.add(uy, a, c, f, g);
            h2.add(uz, a, c, f, g);
            h3.add(harmonic_lane(3, ux, uy, uz), a, c, f, g);
            if constexpr (REG8) {
                h4.add(harmonic_lane(4, ux, uy, uz), a, c, f, g);
                h5.add(harmonic_lane(5, ux, uy, uz), a, c, f, g);
                h6.add(harmonic_lane(6, ux, uy, uz), a, c, f, g);
                h7.add(harmonic_lane(7, ux, uy, uz), a, c, f, g);
            } else {
                #pragma unroll 1
                for (int l = 0; l < 4; ++l)
                    upper[l][t].add(harmonic_lane(4+l, ux, uy, uz), a, c, f, g);
            }
        }
        if (cap-chunk <= BUF_CAP) break;
        __syncthreads_lm();
    }
    if constexpr (!REG8) {
        h4 = upper[0][t]; h5 = upper[1][t]; h6 = upper[2][t]; h7 = upper[3][t];
    }
    if (i < n && !lane) act_cnt[i] = active;
    red += i < n ? 48*i : 0;
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(0xffffffffu, density, 2);
    density += __shfl_xor_sync(0xffffffffu, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane);
    float v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) red[lane] = angular;
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (i < n && lane < 16) red[lane+32] = lane < 10 ? sd : 0.0f;
}
} // namespace compact

extern "C" __global__ __launch_bounds__(128) void v7_k1_compact_reg8_p1(
    const double* x, const int* type, const int* nbr, const int* cnt, const double* shifts,
    gint32* act_nbr, gint32* act_cnt, gfloat* red, const gvec4* pairs,
    const gfloat* scale, const gfloat* shift, gint32* err, int n, int types, int cap, int layout
) {
    compact::prepare<160, true>(x, type, nbr, cnt, shifts, act_nbr, act_cnt, red, pairs,
                                scale, shift, err, n, types, cap, layout, nullptr);
}

#endif

// Wave32 readout shared by SN6 and fused K12.
namespace {
DEVICE float sum_32(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    return val;
}

template <bool WARP_SYNC_ONLY>
DEVICE void k2_barrier() {
    if constexpr (WARP_SYNC_ONLY) {
        __syncwarp(0xffffffffu);
    } else {
        __syncthreads_lm();
    }
}


// WSOA and SN6 use the compact readout's p/q layout.
DEVICE void q_row_from_pq(
    const float* pq, int axis, float& qx, float& qy, float& qz
) {
    const float inv_s2 = 0.7071067811865475f;
    const float inv_s6 = 0.4082482904638631f;
    float p0 = pq[0], p1 = pq[1], p2 = pq[2], p3 = pq[4], p4 = pq[5];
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

template <bool WARP_SYNC_ONLY, typename RedPtrT>
DEVICE void k2_readout_fwd_wave32(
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
        sm0[8] = inv_d0;
        sm0[9] = inv_dp;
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
        spq[pq_slot(r,comp)] = trow[0] * s_wp2[0 * 2 + r]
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
        q_row_from_pq(spq + r * PQ_STRIDE, axis, qx, qy, qz);
        su[lane] = qx * svt[0 * 4 + c] + qy * svt[1 * 4 + c] + qz * svt[2 * 4 + c];
    } else if (lane < 28) {
        float p0 = spq[0], p1 = spq[1], p2 = spq[2], p3 = spq[4], p4 = spq[5];
        float q0 = spq[12], q1 = spq[13], q2 = spq[14], q3 = spq[16], q4 = spq[17];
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
DEVICE void k2_readout_bwd_wave32(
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
    float c_inv_d0 = sm0[8];
    float c_inv_dp = sm0[9];

    // 96 floats. Each Q and p/q row has an eight-float pitch.
    float* gU = act_w;
    float* gQ = act_w + 24;
    float* gPQ = act_w + 40;
    float* gVT = act_w + 56;  // 12 V entries followed by 20 T entries
    float* gm0 = act_w + 88;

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
        gU[lane] = gu;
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
        q_row_from_pq(&spq[0], axis, q0x, q0y, q0z);
        q_row_from_pq(spq + PQ_STRIDE, axis, q1x, q1y, q1z);
        gv += q0x * gU[0 * 12 + 0 * 4 + c]
            + q0y * gU[0 * 12 + 1 * 4 + c]
            + q0z * gU[0 * 12 + 2 * 4 + c]
            + q1x * gU[1 * 12 + 0 * 4 + c]
            + q1y * gU[1 * 12 + 1 * 4 + c]
            + q1z * gU[1 * 12 + 2 * 4 + c];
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
                gq += gU[r * 12 + a * 4 + c] * svt[a * 4 + c];
            } else {
                gq += gU[r * 12 + a * 4 + c] * svt[b * 4 + c]
                    + gU[r * 12 + b * 4 + c] * svt[a * 4 + c];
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
        float pp, pq, qq;
        cubic_grad(comp, spq, pp, pq, qq);

        const float* gQr = gQ + r * 8;
        float gQ_term = (comp == 0) ? (gQr[3] * inv_s2)
                      : ((comp == 1) ? (gQr[4] * inv_s2)
                      : ((comp == 2) ? ((-gQr[0] - gQr[1] + 2.0f * gQr[2]) * inv_s6)
                      : ((comp == 3) ? (gQr[5] * inv_s2)
                      : ((gQr[0] - gQr[1]) * inv_s2))));

        // Keep the middle two components in an aligned load starting at gd[48].
        const fvec4 gb = *reinterpret_cast<const fvec4*>(gd + 48);
        float gb1 = gb.y * sqrt3, gb2 = gb.z * sqrt3;
        float gpq = (r == 0)
            ? (gQ_term + 3.0f * gb.x * pp + 2.0f * gb1 * pq + gb2 * qq)
            : (gQ_term + gb1 * pp + 2.0f * gb2 * pq + 3.0f * gb.w * qq);
        gPQ[r * 8 + comp] = gpq;
    }
    k2_barrier<WARP_SYNC_ONLY>();

    // Phase C4 (20 lanes): gT[5,4] -> act_w[68..87]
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

} // namespace
#endif

#if V7_GROUP == 1 || V7_GROUP == 6
namespace {
// Exact :v6 SN6 K4 loop (no lookahead TREG bloat) with 16x __syncthreads_lm().
template<int K_DIM, int STRIDE>
DEVICE float fit_sn3_pk4(const float* s_in, const gvec4* __restrict__ W_pk4, int n, float acc) {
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

struct __align__(16) K2Sn6SplineLms {
    float s_a1[16];
    float s_a2[16];
    float s_wp2[8];
    float s_feat[64];
    float s_act_a[96];
    float s_act_b[96];
    float s_m[32];
    float s_m0[16];
    float s_vt[32];
    float s_pq[20];
    float s_u[24];
    float s_other[96];
    double s_ew[4];
};
static_assert(sizeof(K2Sn6SplineLms) == 2096, "SN6 readout and fit");
static_assert(offsetof(K2Sn6SplineLms, s_a1) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_a2) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_wp2) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_feat) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_act_a) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_act_b) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_m) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_m0) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_vt) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_pq) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_u) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_other) % 16 == 0 &&
              offsetof(K2Sn6SplineLms, s_ew) % 16 == 0, "unaligned SN6 array");

#ifdef V7_W19_READOUT
DEVICE void reverse_sn6(gfloat* out, float* feat, const float* vt, const float* pq,
                         const float* m0, float* act, int warp, int lane, const float* a1,
                         const float* a2, const float* wp2, const float* m, const float* u);
#endif

// SN6 keeps its saved moments and U for either production backward path.
// Every resident warp joins the publication barrier, including warps 3..5.
template<class Red>
DEVICE void sn6_fwd3(Red red_i, const float* s_a1, const float* s_a2, const float* s_wp2,
                     float MEAN_DIV0, float MEAN_DIVP, int lane, int role, float* df,
                     float* sm, float* sm0, float* svt, float* spq, float* su) {
    #pragma clang fp contract(off)
    constexpr float sqrt2 = rt2, sqrt3 = rt3;
    if (role == 0) {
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
            sm0[8] = inv_d0;
            sm0[9] = inv_dp;
            df[60] = div0 - MEAN_DIV0;
            df[61] = divp - MEAN_DIVP;
            df[62] = 0.0f;
            df[63] = 0.0f;
        }
        __syncwarp(0xffffffffu);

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
        __syncwarp(0xffffffffu);
        if (lane >= 20 && lane < 30) {
            int pq_idx = lane - 20;
            int r = (pq_idx >= 5) ? 1 : 0;
            int comp = pq_idx - r * 5;
            const float* trow = &svt[12 + comp * 4];
            spq[pq_slot(r,comp)] = trow[0] * s_wp2[0 * 2 + r]
                                 + trow[1] * s_wp2[1 * 2 + r]
                                 + trow[2] * s_wp2[2 * 2 + r]
                                 + trow[3] * s_wp2[3 * 2 + r];
        }
    }
    __syncthreads_lm();

    if (role == 0) {
        if (lane < 24) {
            int r = (lane >= 12) ? 1 : 0;
            int rem = lane - r * 12;
            int axis = rem >> 2;
            int c = rem & 3;
            float qx, qy, qz;
            q_row_from_pq(spq + r * PQ_STRIDE, axis, qx, qy, qz);
            su[lane] = qx * svt[0 * 4 + c] + qy * svt[1 * 4 + c] + qz * svt[2 * 4 + c];
        }
        __syncwarp(0xffffffffu);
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
    } else if (role == 1) {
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
        }
    } else if (role == 2 && lane >= 24 && lane < 28) {
        float p0 = spq[0], p1 = spq[1], p2 = spq[2], p3 = spq[4], p4 = spq[5];
        float q0 = spq[12], q1 = spq[13], q2 = spq[14], q3 = spq[16], q4 = spq[17];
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
}

template <bool COMPUTE_ENERGY, bool Coop, typename RedPtrT>
DEVICE void k2_sn6_core(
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
        if constexpr (!Coop)
            k2_readout_fwd_wave32<true>(
                red_i, s_a1, s_a2, s_wp2, MEAN_DIV0, MEAN_DIVP, lane,
                s_feat, s_m, s_m0, s_vt, s_pq, s_u
            );
    }
    if constexpr (Coop)
        sn6_fwd3(red_i,s_a1,s_a2,s_wp2,MEAN_DIV0,MEAN_DIVP,lane,warp,
                 s_feat,s_m,s_m0,s_vt,s_pq,s_u);
    __syncthreads_lm();

    bool high = (tid >= 96);
    int n = high ? (tid - 96) : tid;
    float h0 = 0.0f, h1 = 0.0f, d0 = 0.0f, d1 = 0.0f, w3 = 0.0f, skip = 0.0f, z = 0.0f;

    // Layer 0: 62 -> 96 split across low (0..31) & high (32..61)
    if (high) {
        s_other[n] = fit_sn3_pk4<30, 96>(s_feat + 32, FW0_PK4 + 8 * 96, n, 0.0f);
    } else {
        z = fit_sn3_pk4<32, 96>(s_feat, FW0_PK4, n, B0_TYPE[static_cast<int64_t>(ti) * 96 + n]);
    }
    __syncthreads_lm();
    if (!high) {
        z += s_other[n];
        float s = sigmoid_fast(z);
        h0 = z * s;
        s_act_a[n] = h0;
        d0 = s * (1.0f + z * (1.0f - s));
    }
    __syncthreads_lm();

    // Layer 1: 96 -> 96 split across 0..47 & 48..95
    z = fit_sn3_pk4<48, 96>(s_act_a + (high ? 48 : 0), FW1_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : FB1[n]);
    if (high) s_other[n] = z;
    __syncthreads_lm();
    if (!high) {
        z += s_other[n];
        float s = sigmoid_fast(z);
        h1 = z * s + h0;
        s_act_b[n] = h1;
        d1 = s * (1.0f + z * (1.0f - s));
    }
    __syncthreads_lm();

    // Layer 2: 96 -> 96 split across 0..47 & 48..95
    z = fit_sn3_pk4<48, 96>(s_act_b + (high ? 48 : 0), FW2_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : FB2[n]);
    if (high) s_other[n] = z;
    __syncthreads_lm();
    if (!high) {
        z += s_other[n];
        float s = sigmoid_fast(z);
        w3 = FW3[n];
        if constexpr (COMPUTE_ENERGY) {
            double wave = wsum64_3arg(double(z*s+h1)*double(w3));
            if (lane == 0) s_ew[warp + (warp >> 1)] = wave;  // 0, 1, 3
        }
        s_act_a[n] = w3 * (s * (1.0f + z * (1.0f - s)));
    }
    __syncthreads_lm();

    if constexpr (COMPUTE_ENERGY) {
        if (tid == 0)
            ATOM_E[ii] = (s_ew[0]+s_ew[1]+s_ew[3])+double(FB3_val)+OUT_BIAS[ti];
    }

    // Bwd Layer 2: 96 -> 96
    z = fit_sn3_pk4<48, 96>(s_act_a + (high ? 48 : 0), FW2_T_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : w3);
    if (high) s_other[n] = z;
    __syncthreads_lm();
    if (!high) {
        z += s_other[n];
        skip = z;
        s_act_b[n] = z * d1;
    }
    __syncthreads_lm();

    // Bwd Layer 1: 96 -> 96
    z = fit_sn3_pk4<48, 96>(s_act_b + (high ? 48 : 0), FW1_T_PK4 + (high ? 12 * 96 : 0), n, high ? 0.0f : skip);
    if (high) s_other[n] = z;
    __syncthreads_lm();
    if (!high) {
        z += s_other[n];
        s_act_a[n] = z * d0;
    }
    __syncthreads_lm();

    // Bwd Layer 0: 96 -> 64
    if (n < 64) {
        z = fit_sn3_pk4<48, 64>(s_act_a + (high ? 48 : 0), FW0_T64_PK4 + (high ? 12 * 64 : 0), n, 0.0f);
        if (high) s_other[n] = z;
    }
    __syncthreads_lm();
    if (tid < 64) {
        z += s_other[n];
        s_feat[n] = z;
    }
    __syncthreads_lm();

#ifdef V7_W19_READOUT
    reverse_sn6(G_RED+ii*48,s_feat,s_vt,s_pq,s_m0,s_act_a,warp,lane,s_a1,s_a2,s_wp2,s_m,s_u);
#else
    if (warp == 0) {
        k2_readout_bwd_wave32<true>(
            s_feat, s_a1, s_a2, s_wp2,
            s_m, s_m0, s_vt, s_pq, s_u,
            s_act_a, G_RED + ii * 48, lane, true
        );
    }
#endif
}

template <int W>
struct __align__(16) K1SplineLms {
    float sc[64];
    float sh[64];
    int counts[8];
    float partial[W][48];
};

template <int BLK_T>
DEVICE void k1_spline_1te_core(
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
    __syncthreads_lm();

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
            float r = __musa_sqrt_f(q);
            float inv = __musa_rcp_rn_f(r);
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
#ifdef V7_SN6_STRIDED
            const int stride = 1 + (CAP >> 16);
#else
            constexpr int stride = 1;
#endif
            int col = tj * 8;
            {
                fvec4 q0 = sp[0]; fvec4 q1 = sp[stride];
                float r0 = fmaf(fmaf(fmaf(q0.w, s, q0.z), s, q0.y), s, q0.x);
                float r1 = fmaf(fmaf(fmaf(q1.w, s, q1.z), s, q1.y), s, q1.x);
                float a0 = env * fmaf(r0, lms.sc[col + 0], lms.sh[col + 0]);
                float a1 = env * fmaf(r1, lms.sc[col + 1], lms.sh[col + 1]);
                acc_sc[0] += a0; acc_sc[1] += a1;
                ae0 = a0 * env; ae1 = a1 * env;
            }
            {
                fvec4 q2 = sp[2]; fvec4 q3 = sp[2 + stride];
                float r2 = fmaf(fmaf(fmaf(q2.w, s, q2.z), s, q2.y), s, q2.x);
                float r3 = fmaf(fmaf(fmaf(q3.w, s, q3.z), s, q3.y), s, q3.x);
                float a2 = env * fmaf(r2, lms.sc[col + 2], lms.sh[col + 2]);
                float a3 = env * fmaf(r3, lms.sc[col + 3], lms.sh[col + 3]);
                acc_sc[2] += a2; acc_sc[3] += a3;
                ae2 = a2 * env; ae3 = a3 * env;
            }
            {
                fvec4 q4 = sp[4]; fvec4 q5 = sp[4 + stride];
                float r4 = fmaf(fmaf(fmaf(q4.w, s, q4.z), s, q4.y), s, q4.x);
                float r5 = fmaf(fmaf(fmaf(q5.w, s, q5.z), s, q5.y), s, q5.x);
                acc_sc[4] += env * fmaf(r4, lms.sc[col + 4], lms.sh[col + 4]);
                acc_sc[5] += env * fmaf(r5, lms.sc[col + 5], lms.sh[col + 5]);
            }
            {
                fvec4 q6 = sp[6]; fvec4 q7 = sp[6 + stride];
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

    __syncthreads_lm();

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
        red_smem[tid] = val;
    } else if (tid < 48) {
        red_smem[tid] = 0.0f;
    }
}

#define K12_ARGS const double* __restrict__ X, const int32_t* __restrict__ types, \
                 const int32_t* __restrict__ nbr, const int32_t* __restrict__ cnt, \
                 const double* __restrict__ shifts, const uint64_t* __restrict__ D, \
                 int32_t* __restrict__ error, float fb3, float mean0, float meanp, \
                 int N, int T, int cap, int ns

template<bool E, bool Coop = false>
DEVICE void sn6(K12_ARGS) {
    int i = blockIdx.x;
    if (i >= N) return;
    __shared__ __align__(16) float red[48];
    __shared__ __align__(16) union { K1SplineLms<6> edge; K2Sn6SplineLms node; } u;
    int ti;
    k1_spline_1te_core<192>(i,ti,int64_t(i)*cap,X,types,nbr,cnt,shifts,D,error,
                                 N,T,cap,ns,u.edge,red);
    __syncthreads_lm();
    auto& s = u.node;
    k2_sn6_core<E,Coop>(red,ti,int64_t(i),D,fb3,mean0,meanp,
                   s.s_a1,s.s_a2,s.s_wp2,s.s_feat,s.s_act_a,s.s_act_b,s.s_m,s.s_m0,
                   s.s_vt,s.s_pq,s.s_u,s.s_ew,s.s_other);
}
} // namespace

#define K12(NAME, NT, ...) \
extern "C" __global__ __launch_bounds__(NT) void NAME(K12_ARGS) { \
    __VA_ARGS__(X,types,nbr,cnt,shifts,D,error,fb3,mean0,meanp,N,T,cap,ns); \
}
#if V7_GROUP == 1
K12(v7_k12_sn6_p2_fp64_e0, 192, sn6<false>)
K12(v7_k12_sn6_p2_fp64_e1, 192, sn6<true>)
K12(v10_k12_sn6_p2_fwd3_e0, 192, sn6<false,true>)
#undef K12
#undef K12_ARGS
#endif

#endif

#if V7_GROUP == 1 || V7_GROUP == 3 || V7_GROUP == 5 || V7_GROUP == 6
// Both K3 groups use the frozen :v6 Philox and BAOAB epilogue.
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

#if V7_GROUP == 6
template <bool DO_BAOAB, bool IS_FINAL, bool Tape = false, bool FenceParams = false>
#else
template <bool DO_BAOAB, bool IS_FINAL, bool Tape = false>
#endif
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
    int WRITE_FORCES, int FLAGS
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
#if V7_GROUP == 6
        const int pstride = FenceParams ? 1 : 1 + (FLAGS >> 16);
#else
        const int pstride = 1 + (FLAGS >> 16);
#endif
        double half_dt_ftm2v = PARAMS[2 * pstride];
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
            double half_dt = PARAMS[1 * pstride];
#if V7_GROUP == 6
            if constexpr (FenceParams) asm volatile("" ::: "memory");
#endif
            double c1_ba = PARAMS[3 * pstride];
            double c2_pref = PARAMS[4 * pstride];
            double sqrt_invm = SQRT_INVM[i64];

            double v1x = v_end_x + dvx;
            double v1y = v_end_y + dvy;
            double v1z = v_end_z + dvz;

            double c2_ba = c2_pref * sqrt_invm;
            double gx, gy, gz;
            if constexpr (Tape) {
                // The f0 ABI reuses the seed address and unused advance word for tape and pitch.
                const auto* z = reinterpret_cast<const gfloat*>(reinterpret_cast<uintptr_t>(SEED_I64))
                                + 3 * SUB_STEP * ADVANCE_STEPS + i;
                gx = double(z[0]);
                gy = double(z[ADVANCE_STEPS]);
                gz = double(z[2 * ADVANCE_STEPS]);
            } else {
                int64_t atom_id = PERM[i64];
                uint32_t step_val = static_cast<uint32_t>(RNG_STEP[0]) + static_cast<uint32_t>(SUB_STEP);
                philox4x32_10_gauss3(atom_id, step_val, SEED_I64[0], SEED_I64[1], gx, gy, gz);
            }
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
#if V7_GROUP == 6
                double half_skin_sq = PARAMS[6 * pstride];
#else
                double half_skin_sq = PARAMS[6];
#endif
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

// W11b uses descending XOR distances within each 16-lane group. All lanes,
// including the last CTA's inactive atoms, participate in each shuffle.
template <int ALANES>
DEVICE double wsum64_width(double x) {
    static_assert(ALANES == 16 || ALANES == 32);
    if constexpr (ALANES == 32) return wsum64_3arg(x);
    #pragma unroll
    for (int m = ALANES / 2; m; m >>= 1) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), m);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), m);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

template <>
DEVICE double wsum64_width<8>(double x) {
    #pragma unroll
    for (int m = 4; m; m >>= 1) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), m);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), m);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

// Existing live-range fences separate pairs. For taped K3, also split
// the two loads within each pair without making their indices dynamic.
#ifdef V7_K3_FENCE_B256
constexpr bool K3FencePairs = true;
#else
constexpr bool K3FencePairs = false;
#endif

template <int ALANES> struct K3Film;
template <> struct K3Film<32> {
    float sc_ij[4][64], sh_ij[4][64], sc_ji[4][64], sh_ji[4][64];
};
template <> struct K3Film<16> {
    fvec4 pad;  // Preserve the W11b FiLM offsets after the four unused floats.
    float s_scale[64][8], s_shift[64][8];
};

template <int ALANES, bool DO_VIRIAL, bool DELAY, bool DO_BAOAB = false, bool IS_FINAL = false, bool Tape = false>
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
    constexpr int ATOMS_PER_CTA = 128 / ALANES;
    constexpr bool S16 = ALANES == 16;
    static_assert(!S16 || DELAY);
    static_assert(!DO_BAOAB || (DELAY && !DO_VIRIAL));

    const int tid   = threadIdx.x;
    const int aslot = tid / ALANES;
    const int alane = tid % ALANES;
    const int base_atom = static_cast<int>(blockIdx.x) * ATOMS_PER_CTA;
    const int i = base_atom + aslot;
    const bool active_atom = (i < N);
    const int64_t i64 = active_atom ? static_cast<int64_t>(i) : 0;
    const int64_t row = active_atom ? (i64 * CAP) : 0;
#ifdef V7_K3_STRIDED
    // Only used when the first scheduled MIR merged adjacent vec4s into base-overlapping B256.
    // CAP is an unconstrained kernel argument. The host bounds it at 256.
    const int stride = 1 + (CAP >> 16);
    constexpr bool OptFencePairs = false;
#else
#ifdef V7_E2C_STRIDED
    const int stride = S16 ? 1 : (1 + (CAP >> 16));
    constexpr bool OptFencePairs = S16 && K3FencePairs;
#else
    constexpr int stride = 1;
    constexpr bool OptFencePairs = K3FencePairs;
#endif
#endif

    const gvec4*   __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32*  __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32*  __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    gdouble*       __restrict__ VIR_SOA    = DO_VIRIAL ? desc_ptr<gdouble*>(DESC, DESC_VIR_SOA) : nullptr;

    // W11b's padded shift buffer occupies 672 B for 27 FP64 triples.
    __shared__ __align__(16) double s_shifts[S16 ? 84 : 81];
    const gfloat*  __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat*  __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gfloat*  __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    __shared__ __align__(16) float  s_gi[ATOMS_PER_CTA][48];
    __shared__ __align__(16) K3Film<ALANES> film;
    if constexpr (S16) {
        // Share the 4 KiB table across eight atoms, including partial CTAs.
        for (int k = tid; k < 8 * T_ACT * T_ACT; k += 128) {
            film.s_scale[k / 8][k % 8] = SCALE8[k];
            film.s_shift[k / 8][k % 8] = SHIFT8[k];
        }
    }

    const bool cache_shifts = (NS <= 27);
    if (cache_shifts && tid < NS * 3) {
        s_shifts[tid] = SHIFTS[tid];
    }

    double xi = 0.0, yi = 0.0, zi = 0.0;
    int act_cnt = 0;
    int ti = 0;
    if (active_atom) {
        ti = ATYPE[i];
        if (static_cast<uint32_t>(ti) >= static_cast<uint32_t>(T_ACT)) ti = 0;
        xi = X_IN[3 * i64 + 0];
        yi = X_IN[3 * i64 + 1];
        zi = X_IN[3 * i64 + 2];
        for (int k = alane; k < 48; k += ALANES) {
            s_gi[aslot][k] = G_RED[48 * i64 + k];
        }
        if constexpr (!S16) {
            for (int k = alane; k < 8 * T_ACT; k += ALANES) {
                int tj = k >> 3;
                int c  = k & 7;
                int ij_idx = (ti * T_ACT + tj) * 8 + c;
                int ji_idx = (tj * T_ACT + ti) * 8 + c;
                film.sc_ij[aslot][k] = SCALE8[ij_idx];
                film.sh_ij[aslot][k] = SHIFT8[ij_idx];
                film.sc_ji[aslot][k] = SCALE8[ji_idx];
                film.sh_ji[aslot][k] = SHIFT8[ji_idx];
            }
        }
        int act_raw = ACT_CNT[i];
        act_cnt = (act_raw < 0) ? 0 : ((act_raw > CAP) ? CAP : act_raw);
    }
    __syncthreads_lm();

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw0 = 0.0, vw1 = 0.0, vw2 = 0.0;
    double vw3 = 0.0, vw4 = 0.0, vw5 = 0.0;
    double vw6 = 0.0, vw7 = 0.0, vw8 = 0.0;

    if (active_atom) {
        const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi[aslot]);
        const float* scalar = s_gi[aslot] + 32;
        const float gi40 = scalar[8], gi41 = scalar[9];
        #pragma unroll 1
        for (int e = alane; e < act_cnt; e += ALANES) {
            #pragma clang fp contract(off)
            uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
            int j   = static_cast<int>((ap >> 10) & 16383u);
            int sid = static_cast<int>(ap & 1023u);
            int tj  = static_cast<int>(ap >> 24);
            if (j >= N || sid >= NS) continue;
            if (tj >= T_ACT) tj = 0;

            const int64_t j64 = static_cast<int64_t>(j);
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            double xj = X_IN[3 * j64 + 0];
            double yj = X_IN[3 * j64 + 1];
            double zj = X_IN[3 * j64 + 2];
            fvec4 js0 = gj[8];
            if constexpr (OptFencePairs) asm volatile("" ::: "memory");
            fvec4 js1 = gj[8 + stride];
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
            float r   = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
            float inv = __musa_rcp_rn_f(r);
            float x   = dx * inv;
            float y   = dy * inv;
            float z   = dz * inv;

            float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx  = 1.0f - uc;
            float u2  = uc * uc;
            float u3  = u2 * uc;
            float u4  = u2 * u2;
            float xx2 = xx * xx;
            float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = spline_bin_and_s(r, s);
            int col = tj << 3;
            int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
            auto channel = [&](int c, float& Ri, float& Rj, float& dAi, float& dAj) {
                #pragma clang fp contract(off)
                if (OptFencePairs && (c & 1)) asm volatile("" ::: "memory");
                fvec4 qc = SPLINE_TAB[8 * bin + c * stride];
                float dp = fmaf(fmaf(qc.w, 1.5f * s, qc.z), 2.0f * s, qc.y);
                float p = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float si, sj;
                if constexpr (S16) {
                    si = film.s_scale[ij][c];
                    sj = film.s_scale[ji][c];
                    Ri = fmaf(p, si, film.s_shift[ij][c]);
                    Rj = fmaf(p, sj, film.s_shift[ji][c]);
                } else {
                    si = film.sc_ij[aslot][col + c];
                    sj = film.sc_ji[aslot][col + c];
                    Ri = fmaf(p, si, film.sh_ij[aslot][col + c]);
                    Rj = fmaf(p, sj, film.sh_ji[aslot][col + c]);
                }
                dAi = fmaf(de, Ri, env * si * dp);
                dAj = fmaf(de, Rj, env * sj * dp);
            };
            float ci = 0.0f, cj = 0.0f;
            // E2c retires js1 and jd first. The original seven live-range fences remain in both modes.
            auto scalar_tail = [&]() {
                #pragma clang fp contract(off)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int c = 4 + k;
                    if ((!DELAY && k == 0) || k == 2) asm volatile("" ::: "memory");
                    float Ri, Rj, dAi, dAj;
                    channel(c, Ri, Rj, dAi, dAj);
                    ci = fmaf(scalar[c], dAi, ci);
                    cj = fmaf(js1[k], dAj, cj);
                }
                float env2 = env * env;
                return fmaf(2.0f * env, gi40 + jd.x, (4.0f * (env2 * env)) * (gi41 + jd.y));
            };
            float density;
            if constexpr (DELAY) density = scalar_tail();

            float Bi[4], Bj[4], dBi[4], dBj[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if ((DELAY && c == 0) || c == 2) asm volatile("" ::: "memory");
                float Ri, Rj, dAi, dAj;
                channel(c, Ri, Rj, dAi, dAj);
                float Ai = env * Ri;
                float Aj = env * Rj;
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(js0[c], dAj, cj);
                Bi[c]  = env * Ai;
                Bj[c] = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi);
                dBj[c] = fmaf(de, Aj, env * dAj);
            }
            if constexpr (!DELAY) density = scalar_tail();
            float gc = ci + cj;
            gc = fmaf(density, de, gc);

            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (OptFencePairs || !(l & 1)) asm volatile("" ::: "memory");
                float h = harmonic_lane(l, x, y, z);
                fvec4 vi;
                if constexpr (S16) vi = s_gi_v4[l];
                else vi = reinterpret_cast<const volatile fvec4*>(s_gi_v4)[l];
                fvec4 vj = gj[l * stride];
                float di_b = fmaf(vi.x, Bi[0], fmaf(vi.y, Bi[1], fmaf(vi.z, Bi[2], vi.w * Bi[3])));
                float dj_b = fmaf(vj.x, Bj[0], fmaf(vj.y, Bj[1], fmaf(vj.z, Bj[2], vj.w * Bj[3])));
                float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
                float di_d = fmaf(vi.x, dBi[0], fmaf(vi.y, dBi[1], fmaf(vi.z, dBi[2], vi.w * dBi[3])));
                float dj_d = fmaf(vj.x, dBj[0], fmaf(vj.y, dBj[1], fmaf(vj.z, dBj[2], vj.w * dBj[3])));
                float dl = (l < 3) ? (di_d - dj_d) : (di_d + dj_d);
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
            double f0 = static_cast<double>(fmaf(gc, x, fmaf(-dot, x, gx) * inv));
            double f1 = static_cast<double>(fmaf(gc, y, fmaf(-dot, y, gy) * inv));
            double f2 = static_cast<double>(fmaf(gc, z, fmaf(-dot, z, gz) * inv));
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

    ax = wsum64_width<ALANES>(ax);
    ay = wsum64_width<ALANES>(ay);
    az = wsum64_width<ALANES>(az);
    if constexpr (DO_VIRIAL) {
        vw0 = wsum64_width<ALANES>(vw0); vw1 = wsum64_width<ALANES>(vw1); vw2 = wsum64_width<ALANES>(vw2);
        vw3 = wsum64_width<ALANES>(vw3); vw4 = wsum64_width<ALANES>(vw4); vw5 = wsum64_width<ALANES>(vw5);
        vw6 = wsum64_width<ALANES>(vw6); vw7 = wsum64_width<ALANES>(vw7); vw8 = wsum64_width<ALANES>(vw8);
    }
    if constexpr (S16 || (DELAY && !DO_VIRIAL)) {
        if (active_atom && alane == 0) {
            if constexpr (DO_VIRIAL) {
                double vw[9] = {vw0, vw1, vw2, vw3, vw4, vw5, vw6, vw7, vw8};
                #pragma unroll
                for (int c = 0; c < 9; ++c) VIR_SOA[c*N+i] = -0.5 * vw[c];
            }
            if constexpr (DO_BAOAB) {
                // Reload the center in the owner lane after the edge loop, as in W11b.
                k3_write_forces_or_baoab<true, IS_FINAL, Tape>(
                    i, i64, X_IN[3*i], X_IN[3*i+1], X_IN[3*i+2], ax, ay, az,
                    FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
                    KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, SUB_STEP, ADVANCE_STEPS,
                    BAOAB_FLAGS & 1, BAOAB_FLAGS & 2, BAOAB_FLAGS & 4, BAOAB_FLAGS
                );
            } else {
                FORCE_OUT[3*i64 + 0] = ax;
                FORCE_OUT[3*i64 + 1] = ay;
                FORCE_OUT[3*i64 + 2] = az;
            }
        }
    } else {
        // Only the 32-lane E2a and virial controls use the CTA writeback.
        __shared__ __align__(16) double s_f64[4][4];
        __shared__ __align__(16) double s_vw[4][12];
        if (alane == 0) {
            s_f64[aslot][0] = ax;
            s_f64[aslot][1] = ay;
            s_f64[aslot][2] = az;
            if constexpr (DO_VIRIAL) {
                s_vw[aslot][0] = vw0; s_vw[aslot][1] = vw1; s_vw[aslot][2] = vw2;
                s_vw[aslot][3] = vw3; s_vw[aslot][4] = vw4; s_vw[aslot][5] = vw5;
                s_vw[aslot][6] = vw6; s_vw[aslot][7] = vw7; s_vw[aslot][8] = vw8;
            }
        }
        __syncthreads_lm();
        if constexpr (DO_VIRIAL) {
            if (tid < ATOMS_PER_CTA * 9) {
                int a = tid / 9, c = tid % 9;
                if (base_atom + a < N) VIR_SOA[c*N + base_atom + a] = -0.5 * s_vw[a][c];
            }
        }
        int atom = base_atom + tid;
        if (tid < ATOMS_PER_CTA && atom < N) {
            FORCE_OUT[3*atom + 0] = s_f64[tid][0];
            FORCE_OUT[3*atom + 1] = s_f64[tid][1];
            FORCE_OUT[3*atom + 2] = s_f64[tid][2];
        }
    }
}

// The force and BAOAB parameter lists retain the frozen 56 B and 164 B ABI.
#define EFV(NAME, NT, ...) \
extern "C" __global__ __launch_bounds__(NT) void NAME( \
    const double* __restrict__ x, const int32_t* __restrict__ type, \
    const double* __restrict__ shifts, const uint64_t* __restrict__ d, \
    double* __restrict__ force, int n, int t, int cap, int ns) { \
    __VA_ARGS__(x, type, shifts, d, force, \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, \
        nullptr, nullptr, nullptr, nullptr, nullptr, n, t, cap, ns, 0, 0, 0); \
}

#define BAOAB(NAME, NT, ...) \
extern "C" __global__ __launch_bounds__(NT) void NAME( \
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE, \
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC, \
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT, \
    const double* __restrict__ X_REF, double* __restrict__ VEL, \
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS, \
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM, \
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS, \
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP, \
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS, \
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) { \
    __VA_ARGS__( \
        X_IN, ATYPE, SHIFTS, DESC, FORCE_OUT, X_OUT, X_REF, VEL, \
        MASS, INV_MASS, SQRT_INVM, PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, \
        FLAG, N, T_ACT, CAP, NS, SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS); \
}

#endif

#if V7_GROUP == 1
EFV(v7_k3_e2a_dual_acc_efv_v0, 128, k3_opt_core<32, false, false>)
EFV(v7_k3_e2a_dual_acc_efv_v1, 128, k3_opt_core<32, true, false>)
EFV(v7_k3_e2c_warp_direct_efv_v0, 128, k3_opt_core<32, false, true>)
EFV(v7_k3_e2c_warp_direct_efv_v1, 128, k3_opt_core<32, true, true>)
EFV(v7_k3_s16_e2c_efv_v0, 128, k3_opt_core<16, false, true>)
EFV(v7_k3_s16_e2c_efv_v1, 128, k3_opt_core<16, true, true>)

#define S16_BAOAB(NAME, IS_FINAL) BAOAB(NAME, 128, k3_opt_core<16, false, true, true, IS_FINAL>)
S16_BAOAB(v7_k3_s16_e2c_baoab_f0, false)
S16_BAOAB(v7_k3_s16_e2c_baoab_f1, true)
#undef S16_BAOAB

namespace edge {
// The P1 instantiations retain address_space(1) on all eleven pointers.
template<int ALANES, int NT, bool DO_VIRIAL, bool PREFETCH, class Real, class Index>
DEVICE void compute(
    const Real* __restrict__ X_IN, const Index* __restrict__ ATYPE, const Real* __restrict__ SHIFTS,
    const gvec4* __restrict__ SPLINE_TAB, const gint32* __restrict__ ACT_NBR,
    const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8,
    const gfloat* __restrict__ SHIFT8, const gfloat* __restrict__ G_RED,
    Real* __restrict__ FORCE_OUT, gdouble* __restrict__ VIR_SOA, int N, int T_ACT, int CAP, int NS
) {
    constexpr int ATOMS_PER_CTA = NT / ALANES;
#ifdef V7_K3_STRIDED
    const int stride = 1 + (CAP >> 16);
#else
    constexpr int stride = 1;
#endif
    static_assert((NT == 64 || NT == 128) && (ALANES == 8 || ALANES == 16));
    const int tid = threadIdx.x, aslot = tid / ALANES, alane = tid % ALANES;
    const int i = static_cast<int>(blockIdx.x) * ATOMS_PER_CTA + aslot;
    const bool active_atom = i < N;
    const int64_t i64 = active_atom ? i : 0;
    const int64_t row = i64 * CAP;

    __shared__ __align__(16) double s_shifts[84];
    __shared__ __align__(16) float s_gi[ATOMS_PER_CTA][48];
    __shared__ __align__(16) K3Film<16> film;
    __shared__ __align__(16) double s_xi[ATOMS_PER_CTA][4];
    for (int k = tid; k < 8 * T_ACT * T_ACT; k += NT) {
        film.s_scale[k / 8][k % 8] = SCALE8[k];
        film.s_shift[k / 8][k % 8] = SHIFT8[k];
    }
    const bool cache_shifts = NS <= 27;
    for (int k = tid; cache_shifts && k < NS * 3; k += NT)
        s_shifts[k] = SHIFTS[k];

    int act_cnt = 0, ti = 0;
    if (active_atom) {
        ti = ATYPE[i];
        if (Word(ti) >= Word(T_ACT)) ti = 0;
        if (alane < 3) s_xi[aslot][alane] = X_IN[3 * i64 + alane];
        for (int k = alane; k < 48; k += ALANES)
            s_gi[aslot][k] = G_RED[48 * i64 + k];
        int raw = ACT_CNT[i];
        act_cnt = raw < 0 ? 0 : (raw > CAP ? CAP : raw);
    }
    __syncthreads_lm();

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw0 = 0.0, vw1 = 0.0, vw2 = 0.0;
    double vw3 = 0.0, vw4 = 0.0, vw5 = 0.0;
    double vw6 = 0.0, vw7 = 0.0, vw8 = 0.0;

    if (active_atom) {
        const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi[aslot]);
        const float* scalar = s_gi[aslot] + 32;
        const float gi40 = scalar[8], gi41 = scalar[9];

        struct Edge { int j, tj; double d0, d1, d2; };
        auto load_edge = [&](int e) -> Edge {
            if (e >= act_cnt) return {-1, 0, 0., 0., 0.};
            Word ap = Word(ACT_NBR[row + e]);
            int j = (ap >> 10) & 16383u, sid = ap & 1023u, tj = ap >> 24;
            if (j >= N || sid >= NS) return {-1, 0, 0., 0., 0.};
            if (tj >= T_ACT) tj = 0;
            double xj = X_IN[3*j], yj = X_IN[3*j+1], zj = X_IN[3*j+2];
            double sx = cache_shifts ? s_shifts[3*sid]   : SHIFTS[3*sid];
            double sy = cache_shifts ? s_shifts[3*sid+1] : SHIFTS[3*sid+1];
            double sz = cache_shifts ? s_shifts[3*sid+2] : SHIFTS[3*sid+2];
            return {j, tj, (xj - s_xi[aslot][0]) + sx, (yj - s_xi[aslot][1]) + sy,
                           (zj - s_xi[aslot][2]) + sz};
        };

        Edge ahead{};
        if constexpr (PREFETCH) ahead = load_edge(alane);
        #pragma unroll 1
        for (int e = alane; e < act_cnt; e += ALANES) {
            #pragma clang fp contract(off)
            Edge cur = PREFETCH ? ahead : load_edge(e);
            if (cur.j < 0) {
                // An invalid record bypasses the l=4 prefetch point.
                if constexpr (PREFETCH) ahead = load_edge(e + ALANES);
                continue;
            }
            const int64_t j64 = cur.j;
            const int tj = cur.tj;
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            fvec4 js0 = gj[8];
            fvec4 js1 = gj[8 + stride];
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
            double d0 = cur.d0, d1 = cur.d1, d2 = cur.d2;
            float dx = static_cast<float>(d0);
            float dy = static_cast<float>(d1);
            float dz = static_cast<float>(d2);
            float r   = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
            float inv = __musa_rcp_rn_f(r);
            float x   = dx * inv;
            float y   = dy * inv;
            float z   = dz * inv;

            float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx  = 1.0f - uc;
            float u2  = uc * uc;
            float u3  = u2 * uc;
            float u4  = u2 * u2;
            float xx2 = xx * xx;
            float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = spline_bin_and_s(r, s);
            int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
            auto channel = [&](int c, float& Ri, float& Rj, float& dAi, float& dAj) {
                #pragma clang fp contract(off)
                fvec4 qc = SPLINE_TAB[8 * bin + c * stride];
                float dp = fmaf(fmaf(qc.w, 1.5f * s, qc.z), 2.0f * s, qc.y);
                float p = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float si = film.s_scale[ij][c];
                float sj = film.s_scale[ji][c];
                Ri = fmaf(p, si, film.s_shift[ij][c]);
                Rj = fmaf(p, sj, film.s_shift[ji][c]);
                dAi = fmaf(de, Ri, env * si * dp);
                dAj = fmaf(de, Rj, env * sj * dp);
            };
            float ci = 0.0f, cj = 0.0f;
            // Retire js1 and jd first and retain all seven empty j20 fences.
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = 4 + k;
                if (k == 2) asm volatile("" ::: "memory");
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
                if (c == 0 || c == 2) asm volatile("" ::: "memory");
                float Ri, Rj, dAi, dAj;
                channel(c, Ri, Rj, dAi, dAj);
                float Ai = env * Ri;
                float Aj = env * Rj;
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(js0[c], dAj, cj);
                Bi[c]  = env * Ai;
                Bj[c] = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi);
                dBj[c] = fmaf(de, Aj, env * dAj);
            }
            float gc = ci + cj;
            gc = fmaf(density, de, gc);

            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (l == 0 || l == 2 || l == 4 || l == 6) asm volatile("" ::: "memory");
                if constexpr (PREFETCH) {
                    if (l == 4) ahead = load_edge(e + ALANES);
                }
                float h = harmonic_lane(l, x, y, z);
                fvec4 vi = s_gi_v4[l];
                fvec4 vj = gj[l * stride];
                float di_b = fmaf(vi.x, Bi[0], fmaf(vi.y, Bi[1], fmaf(vi.z, Bi[2], vi.w * Bi[3])));
                float dj_b = fmaf(vj.x, Bj[0], fmaf(vj.y, Bj[1], fmaf(vj.z, Bj[2], vj.w * Bj[3])));
                float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
                float di_d = fmaf(vi.x, dBi[0], fmaf(vi.y, dBi[1], fmaf(vi.z, dBi[2], vi.w * dBi[3])));
                float dj_d = fmaf(vj.x, dBj[0], fmaf(vj.y, dBj[1], fmaf(vj.z, dBj[2], vj.w * dBj[3])));
                float dl = (l < 3) ? (di_d - dj_d) : (di_d + dj_d);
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
            double f0 = static_cast<double>(fmaf(gc, x, fmaf(-dot, x, gx) * inv));
            double f1 = static_cast<double>(fmaf(gc, y, fmaf(-dot, y, gy) * inv));
            double f2 = static_cast<double>(fmaf(gc, z, fmaf(-dot, z, gz) * inv));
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

    ax = wsum64_width<ALANES>(ax);
    ay = wsum64_width<ALANES>(ay);
    az = wsum64_width<ALANES>(az);
    if constexpr (DO_VIRIAL) {
        vw0 = wsum64_width<ALANES>(vw0); vw1 = wsum64_width<ALANES>(vw1); vw2 = wsum64_width<ALANES>(vw2);
        vw3 = wsum64_width<ALANES>(vw3); vw4 = wsum64_width<ALANES>(vw4); vw5 = wsum64_width<ALANES>(vw5);
        vw6 = wsum64_width<ALANES>(vw6); vw7 = wsum64_width<ALANES>(vw7); vw8 = wsum64_width<ALANES>(vw8);
    }
    if (active_atom && alane == 0) {
        if constexpr (DO_VIRIAL) {
            double vw[9] = {vw0, vw1, vw2, vw3, vw4, vw5, vw6, vw7, vw8};
            #pragma unroll
            for (int c = 0; c < 9; ++c) VIR_SOA[c*N+i] = -0.5 * vw[c];
        }
        FORCE_OUT[3*i64] = ax;
        FORCE_OUT[3*i64+1] = ay;
        FORCE_OUT[3*i64+2] = az;
    }
}
} // namespace edge

#define P1(NAME, LANES, NT, VIR, PREFETCH) \
extern "C" __global__ __launch_bounds__(NT) void NAME( \
    const gdouble* __restrict__ X_IN, const gint32* __restrict__ ATYPE, \
    const gdouble* __restrict__ SHIFTS, const gvec4* __restrict__ SPLINE_TAB, \
    const gint32* __restrict__ ACT_NBR, const gint32* __restrict__ ACT_CNT, \
    const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8, \
    const gfloat* __restrict__ G_RED, gdouble* __restrict__ FORCE_OUT, \
    gdouble* __restrict__ VIR_SOA, int N, int T_ACT, int CAP, int NS) { \
    edge::compute<LANES, NT, VIR, PREFETCH>(X_IN, ATYPE, SHIFTS, SPLINE_TAB, ACT_NBR, ACT_CNT, \
        SCALE8, SHIFT8, G_RED, FORCE_OUT, VIR_SOA, N, T_ACT, CAP, NS); \
}

P1(v7_k3_s16_p1_v0, 16, 128, false, false)
P1(v7_k3_s8_128t_p1_v1, 8, 128, true, false)
#undef P1

#else
// Shared by the fused K12 and standalone K2 paths.
namespace {
DEVICE float sum_8(float val, unsigned mask) {
    val += __shfl_xor_sync(mask, val, 1);
    val += __shfl_xor_sync(mask, val, 2);
    val += __shfl_xor_sync(mask, val, 4);
    return val;
}

// Compact readout from v6_prod. Backward reloads RED from its original address space.
DEVICE int clamp_type(int raw_t, int T_ACT) {
    return (static_cast<uint32_t>(raw_t) < static_cast<uint32_t>(T_ACT)) ? raw_t : 0;
}

// Skip row 2 for a[2][5][4] (16B rows -> 0,16,48,64 B) and skip rows 2,3 for wp2[6][2]
// (8B rows -> 0,8,32,40 B so the two 16B pairs have 32B stride, 16B-aligned and 3-AP-free).
DEVICE constexpr int row4(int r) {
    constexpr int ROW4[4] = {0, 1, 3, 4};
    return ROW4[r];
}
DEVICE constexpr int wp4(int r) {
    constexpr int WP4[4] = {0, 1, 4, 5};
    return WP4[r];
}

struct alignas(16) ROWeights {
    float a[2][5][4], wp2[6][2];

    // Stage by scalar lane, then read each row at its natural width.
    DEVICE fvec4 matrix_row(int ch, int r) const {
        return *reinterpret_cast<const fvec4*>(a[ch < 3 ? 0 : 1][row4(r)]);
    }
    DEVICE fvec2 projection_row(int r) const {
        return *reinterpret_cast<const fvec2*>(wp2[wp4(r)]);
    }

    // One copy per warp at 64 threads, one per block at 128.
    DEVICE void load(const gfloat* a1, const gfloat* a2, const gfloat* wp, int lane) {
        // Compute ROW4[r] as r + (r >> 1) and WP4[r] as r + ((r & 2) ? 2 : 0).
        if (lane < 16) {
            int row = (lane >> 2) + (lane >> 3);
            a[0][row][lane & 3] = a1[lane];
            a[1][row][lane & 3] = a2[lane];
        }
        if (lane < 8) {
            int row = (lane >> 1) + ((lane >> 2) << 1);
            wp2[row][lane & 1] = wp[lane];
        }
    }
};

struct alignas(16) ROStateCompact {
    float transformed[32], pq[20], inv_div[2], pad[2];
};

static_assert(sizeof(ROWeights) == 208 && offsetof(ROWeights, wp2) == 160, "staged readout weights");
static_assert(sizeof(ROStateCompact) == 224 && offsetof(ROStateCompact, pq) == 128, "readout states");

struct XYZ { float x, y, z; };
static_assert(sizeof(XYZ) == 12 && alignof(XYZ) == 4, "scalar readout scratch");

// Component 3 starts on the next 16-byte boundary.
DEVICE XYZ q_times_v(const float* p, XYZ v) {
    float xy = p[0] * inv_s2, yz = p[1] * inv_s2, xz = p[4] * inv_s2;
    float xx = -p[2] * inv_s6 + p[5] * inv_s2;
    float yy = -p[2] * inv_s6 - p[5] * inv_s2;
    float zz = 2.0f * p[2] * inv_s6;
    return {xx*v.x + xy*v.y + xz*v.z, xy*v.x + yy*v.y + yz*v.z,
            xz*v.x + yz*v.y + zz*v.z};
}

DEVICE XYZ column(const float* v, int c) {
    return {v[c], v[4+c], v[8+c]};
}

DEVICE float dot3(XYZ a, XYZ b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

// Four lanes evaluate ppp, ppq, qqp and qqq. Swap p and q for lanes 2 and 3.
DEVICE float cubic(const float* p, const float* q, bool mixed) {
    float s = p[0]*p[0] + p[5]*p[5] - 0.5f*(p[1]*p[1] + p[4]*p[4]);
    float t = p[1]*p[1] - p[4]*p[4];
    if (!mixed)
        return c1*(3.0f*s*p[2] - p[2]*p[2]*p[2]) + c2*(3.0f*t*p[5] - 6.0f*p[0]*p[1]*p[4]);
    float u = p[0]*q[0] + p[5]*q[5] - 0.5f*(p[1]*q[1] + p[4]*q[4]);
    float v = p[1]*q[1] - p[4]*q[4];
    return rt3 * (c1*(s*q[2] + 2.0f*u*p[2] - p[2]*p[2]*q[2])
                + c2*(t*q[5] + 2.0f*v*p[5] - 2.0f*(p[0]*(p[1]*q[4] + p[4]*q[1]) + q[0]*p[1]*p[4])));
}

// Split-K stores one contiguous row per atom. Warp RO8 interleaves four atoms.
template<int Stride> struct Features {
    float* data;
    DEVICE float& operator[](int k) const { return data[Stride*k]; }
};

// The unrolled dU reduction reads planes 1, 3, 8. Interleave U at 0, 2, 4
// so no two dU planes are adjacent and no three have equal spacing.
struct alignas(16) Scratch {
    float v[5][8], qdu[3][8], du_z[8];
    DEVICE void put(int ch, XYZ u, XYZ d, XYZ q) {
        v[0][ch] = u.x; v[2][ch] = u.y; v[4][ch] = u.z;
        v[1][ch] = d.x; v[3][ch] = d.y; du_z[ch] = d.z;
        qdu[0][ch] = q.x; qdu[1][ch] = q.y; qdu[2][ch] = q.z;
    }
    DEVICE XYZ du(int ch) const {
        return {v[1][ch], v[3][ch], du_z[ch]};
    }
};
static_assert(sizeof(Scratch) == 288, "readout planes");

template<int A, int Stride, typename Red>
DEVICE void ro_fwd(
    const ROWeights& row_w, Red red, ROStateCompact& state, Features<Stride> f,
    float mean0, float meanp, int lane
) {
    constexpr unsigned mask = 0xffffffffu >> (32-8*A);
    const int ch = lane & 7, row = 4*ch;
    float* v = state.transformed;
    float* pq = state.pq;
    {
        float d0 = sqrtf(red[40] + 0.25f), dp = sqrtf(red[41] + 0.25f);
        float inv0 = 1.0f/d0, invp = 1.0f/dp;
        const float scalar = red[32+ch]*inv0;
        f[ch] = scalar;
        if (ch == 0) {
            state.inv_div[0] = inv0;
            state.inv_div[1] = invp;
            f[60] = d0 - mean0;
            f[61] = dp - meanp;
            f[62] = f[63] = 0.0f;
        }
        float m[4], t[4];
        #pragma unroll
        for (int k=0; k<4; ++k) {
            m[k] = red[row+k]*invp;
        }
        const fvec4 a0 = row_w.matrix_row(ch,0), a1 = row_w.matrix_row(ch,1);
        const fvec4 a2 = row_w.matrix_row(ch,2), a3 = row_w.matrix_row(ch,3);
        #pragma unroll
        for (int c=0; c<4; ++c)
            v[row+c] = t[c] = m[0]*a0[c] + m[1]*a1[c] + m[2]*a2[c] + m[3]*a3[c];
        if (ch >= 3) {
            const fvec2 w0 = row_w.projection_row(0), w1 = row_w.projection_row(1);
            const fvec2 w2 = row_w.projection_row(2), w3 = row_w.projection_row(3);
            #pragma unroll
            for (int r=0; r<2; ++r)
                pq[pq_slot(r,ch-3)] = t[0]*w0[r] + t[1]*w1[r] + t[2]*w2[r] + t[3]*w3[r];
        }
    }
    __syncwarp(mask);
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
        XYZ u = q_times_v(pq + PQ_STRIDE*r, column(v,b));
        f[52+ch] = dot3(u,u);
        #pragma unroll
        for (int a=0; a<4; ++a)
            if (a <= b) f[28+2*tri4_pack_ordered(a,b)+r] = dot3(column(v,a),u)*(a==b ? c112 : c112_s2);
        if (ch < 4)
            f[48+ch] = cubic(pq + (ch>=2 ? PQ_STRIDE : 0), pq + (ch>=2 ? 0 : PQ_STRIDE), ch==1 || ch==2);
    }
    __syncwarp(mask);
}

DEVICE float q_grad(int m, XYZ g, XYZ v) {
    if (m == 0) return (g.x*v.y + g.y*v.x)*inv_s2;
    if (m == 1) return (g.y*v.z + g.z*v.y)*inv_s2;
    if (m == 2) return (-g.x*v.x - g.y*v.y + 2.0f*g.z*v.z)*inv_s6;
    if (m == 3) return (g.x*v.z + g.z*v.x)*inv_s2;
    return (g.x*v.x - g.y*v.y)*inv_s2;
}

// Packed upper triangles are monotone in b for every output a. Consume
// one aligned packet at a time, keeping the original per-output FMA order.
// The packet at 16 straddles the end of G1 and the start of G2.
template<int Offset, int Start>
DEVICE void gram_packet_val(fvec4 p, fvec4 rv, float (&grad)[4]) {
    static_assert(Offset % 4 == 0, "aligned Gram packet");
    #pragma unroll
    for (int a=0; a<4; ++a) {
        #pragma unroll
        for (int b=0; b<4; ++b) {
            int j = Start + tri4_pack_sym(a,b) - Offset;
            if (unsigned(j) < 4u)
                grad[a] += ((a==b ? 2.0f : rt2)*p[j])*rv[b];
        }
    }
}

template<int Offset>
DEVICE void mixed_packet(const float* g, fvec4 x0, fvec4 x1, float (&grad)[4]) {
    static_assert(Offset % 4 == 0, "aligned mixed packet");
    const fvec4 p = *reinterpret_cast<const fvec4*>(g + Offset);
    #pragma unroll
    for (int j=0; j<2; ++j) {
        int a,b;
        tri4_unpack((Offset-28)/2+j,a,b);
        float scale = a==b ? c112 : c112_s2;
        grad[a] += p[2*j]*scale*x0[b];
        grad[a] += p[2*j+1]*scale*x1[b];
    }
}

template<int A, int Stride, typename Red>
DEVICE void ro_bwd(
    gfloat* g_red, const ROWeights& row_w, int i, int lane, int N,
    const ROStateCompact& state, Features<Stride> g, Scratch& tmp, Red red
) {
    constexpr unsigned mask = 0xffffffffu >> (32-8*A);
    int ch = lane & 7, c = ch & 3, r = ch >> 2;
    const float* v = state.transformed;
    const float* pq = state.pq;
    // Each atom owns 24 triples for U, dU and Q*dU.
    {
        XYZ u = q_times_v(pq+PQ_STRIDE*r, column(v,c));
        float w = 2.0f*g[52+ch];
        XYZ du{w*u.x, w*u.y, w*u.z};
        #pragma unroll
        for (int a=0; a<4; ++a) {
            if (a <= c) {
                float k = g[28+2*tri4_pack_ordered(a,c)+r]*(a==c ? c112 : c112_s2);
                du.x += k*v[a]; du.y += k*v[4+a]; du.z += k*v[8+a];
            }
        }
        tmp.put(ch,u,du,q_times_v(pq+PQ_STRIDE*r,du));
    }
    __syncwarp(mask);
    float vt_grad[4] = {};
    {
        if (ch >= 3) {
            float pp, mix, qq;
            cubic_grad(ch-3,pq,pp,mix,qq);
            float gp = 0.0f, gq = 0.0f;
            #pragma unroll
            for (int b=0; b<4; ++b) {
                XYZ vb = column(v,b);
                gp += q_grad(ch-3,tmp.du(b),vb);
                gq += q_grad(ch-3,tmp.du(b+4),vb);
            }
            float g48, g49, g50, g51;
            if constexpr (Stride == 1) {
                const fvec4 gv = *reinterpret_cast<const fvec4*>(g.data + 48);
                g48 = gv[0]; g49 = gv[1]; g50 = gv[2]; g51 = gv[3];
            } else {
                g48 = g[48]; g49 = g[49]; g50 = g[50]; g51 = g[51];
            }
            gp += 3.0f*g48*pp + 2.0f*(g49*rt3)*mix + (g50*rt3)*qq;
            gq += (g49*rt3)*pp + 2.0f*(g50*rt3)*mix + 3.0f*g51*qq;
            #pragma unroll
            for (int a=0; a<4; ++a) {
                const fvec2 wp = row_w.projection_row(a);
                vt_grad[a] = gp*wp[0] + gq*wp[1];
            }
        }
        if constexpr (Stride == 1) {
            const int base_off = (ch < 3) ? 8 : 16;
            const fvec4 rv = *reinterpret_cast<const fvec4*>(v + 4*ch);
            const fvec4 p0 = *reinterpret_cast<const fvec4*>(g.data + base_off);
            const fvec4 p1 = *reinterpret_cast<const fvec4*>(g.data + base_off + 4);
            const fvec4 p2 = *reinterpret_cast<const fvec4*>(g.data + base_off + 8);
            if (ch < 3) {
                gram_packet_val<8,8>(p0,rv,vt_grad);
                gram_packet_val<12,8>(p1,rv,vt_grad);
                gram_packet_val<16,8>(p2,rv,vt_grad);
            } else {
                gram_packet_val<16,18>(p0,rv,vt_grad);
                gram_packet_val<20,18>(p1,rv,vt_grad);
                gram_packet_val<24,18>(p2,rv,vt_grad);
            }
        } else {
            #pragma unroll
            for (int a=0; a<4; ++a) {
                #pragma unroll
                for (int b=0; b<4; ++b) {
                    float w = (a==b ? 2.0f : rt2)*g[(ch<3 ? 8 : 18)+tri4_pack_sym(a,b)];
                    vt_grad[a] += w*v[4*ch+b];
                }
            }
        }
        if (ch < 3) {
            const float* x = tmp.v[2*ch];
            if constexpr (Stride == 1) {
                const fvec4 x0 = *reinterpret_cast<const fvec4*>(x);
                const fvec4 x1 = *reinterpret_cast<const fvec4*>(x + 4);
                mixed_packet<28>(g.data,x0,x1,vt_grad);
                mixed_packet<32>(g.data,x0,x1,vt_grad);
                mixed_packet<36>(g.data,x0,x1,vt_grad);
                mixed_packet<40>(g.data,x0,x1,vt_grad);
                mixed_packet<44>(g.data,x0,x1,vt_grad);
                const fvec4 q0 = *reinterpret_cast<const fvec4*>(tmp.qdu[ch]);
                const fvec4 q1 = *reinterpret_cast<const fvec4*>(tmp.qdu[ch] + 4);
                #pragma unroll
                for (int a=0; a<4; ++a)
                    vt_grad[a] += q0[a] + q1[a];
            } else {
                #pragma unroll
                for (int a=0; a<4; ++a) {
                    #pragma unroll
                    for (int b=a; b<4; ++b) {
                        int k = 28+2*tri4_pack_ordered(a,b);
                        float scale = a==b ? c112 : c112_s2;
                        vt_grad[a] += g[k]*scale*x[b];
                        vt_grad[a] += g[k+1]*scale*x[b+4];
                    }
                    vt_grad[a] += tmp.qdu[ch][a] + tmp.qdu[ch][a+4];
                }
            }
        }
    }
    float inv0 = state.inv_div[0], invp = state.inv_div[1];
    // Groups 2 and 6 instantiate ro_bwd only for standalone K2 with global P1 RED.
#if V7_GROUP == 3 || V7_GROUP == 4 || V7_GROUP == 5
    fvec4 rm = *reinterpret_cast<const fvec4*>(red+4*ch);
#else
    fvec4 rm = *reinterpret_cast<const gvec4*>(red+4*ch);
#endif
    float rs = red[32+ch]*inv0;
    float gs = g[ch]*inv0, proj = 0.0f;
    fvec4 ga;
    #pragma unroll
    for (int k=0; k<4; ++k) {
        const fvec4 w = row_w.matrix_row(ch,k);
        float dm = vt_grad[0]*w[0] + vt_grad[1]*w[1]
                 + vt_grad[2]*w[2] + vt_grad[3]*w[3];
        proj += dm*(rm[k]*invp);
        ga[k] = dm*invp;
    }
    float gd0 = (g[60]-sum_8(g[ch]*rs,mask)*inv0)*(0.5f*inv0);
    float gdp = (g[61]-sum_8(proj,mask)*invp)*(0.5f*invp);
    if (i < N) {
        gfloat* out = g_red + 48*i;
        *reinterpret_cast<gvec4*>(out+4*ch) = ga;
        out[32+ch] = gs;
        out[40 + ch] = (ch == 0) ? gd0 : ((ch == 1) ? gdp : 0.0f);
    }
}

DEVICE float silu(float x, float& deriv) {
    float s = sigmoid_fast(x);
    deriv = s*(1.0f + x*(1.0f-s));
    return x*s;
}

template<int NC>
DEVICE void fetch_panel(const gvec4* wp, fvec4 (&q)[NC]) {
    #pragma unroll
    for (int n=0; n<NC; ++n) q[n] = wp[32*n];
}

// s_red occupies the readout workspace for the duration of the dense maps.
struct alignas(16) WaveState {
    float m[32], m0[16], vt[32], pq[20], u[24];
};
struct alignas(16) WaveWeights {
    float a1[16], a2[16], wp2[8];
};
enum Layer { F0, F1, F2, B2, B1, B0 };

// The last remote partial lives in the destination plane. The other two
// replace the parked readout states until the B0 exchange has finished.
template<int B, int Saved> struct DerivativePlanes;
template<int B> struct DerivativePlanes<B,0> {};
template<int B> struct DerivativePlanes<B,2> { float s_d0[B][96], s_d1[B][96]; };

template<int B, int P, int Saved=0>
struct alignas(16) SplitTile : DerivativePlanes<B,Saved> {
    static_assert(P == 4 && (B == 4 || B == 8), "four XOR partitions");
    union {
        float s_red[2][B][96];
        ROStateCompact states[B];
        WaveState waves[B];
    };
    float act[2][B][96];
    union { ROWeights row; WaveWeights wave; };
};
static_assert(sizeof(SplitTile<4,4>) == 6352 && sizeof(SplitTile<8,4,2>) == 18640, "split LMS");

// Unused members have no references in the corresponding specialization.
template<int H> struct Derivatives {
    float d0[H][3], d1[H][3], skip[H][3];
};

template<int B, int NC>
DEVICE void split_panel(const float (&act)[B][96], int warp, int col,
                        const fvec4 (&q)[NC], float (&acc)[B][NC]) {
    #pragma unroll
    for (int b=0; b<B; ++b) {
        const fvec4 xv = *reinterpret_cast<const fvec4*>(&act[(warp*(B/4))^b][col]);
        #pragma unroll
        for (int k=0; k<4; ++k) {
            #pragma unroll
            for (int n=0; n<NC; ++n) acc[b][n] = fmaf(xv[k],q[n][k],acc[b][n]);
        }
    }
}

template<Layer L, bool U2, bool ENERGY, int B, int Saved>
DEVICE void split_layer(SplitTile<B,4,Saved>& s, Derivatives<B/4>& reg,
                        const gvec4* weights, const gfloat* bias, const gfloat* fw3,
                        const gdouble* out_bias, gdouble* atom_e, const gint32* types,
                        int base, int N, int T, float fb3, int warp, int lane) {
    constexpr int K = L == F0 ? 64 : 96, NC = L == B0 ? 2 : 3;
    constexpr int H = B/4, panels = K/16, pitch = NC*32;
    constexpr int src = int(L)&1, dst = 1-src;
    const int first = panels*warp;
    const gvec4* wp = weights+first*pitch+lane;
    float acc[B][NC] = {};
    fvec4 q[NC], next[NC];
    fetch_panel(wp,q);
    if constexpr (U2) {
        static_assert(panels % 2 == 0, "complete split-K pairs");
        #pragma unroll 1
        for (int t=0; t<panels; t+=2) {
            fetch_panel(wp+(t+1)*pitch,next);
            split_panel(s.act[src],warp,4*(first+t),q,acc);
            fetch_panel(wp+(t+2)*pitch,q);
            split_panel(s.act[src],warp,4*(first+t+1),next,acc);
        }
    } else {
        #pragma unroll 1
        for (int t=0; t<panels; ++t) {
            fetch_panel(wp+(t+1)*pitch,next);
            split_panel(s.act[src],warp,4*(first+t),q,acc);
            #pragma unroll
            for (int n=0; n<NC; ++n) q[n] = next[n];
        }
    }
    #pragma unroll
    for (int b=H; b<3*H; ++b) {
        #pragma unroll
        for (int n=0; n<NC; ++n)
            s.s_red[b/H-1][(warp*H)^b][lane+32*n] = acc[b][n];
    }
    #pragma unroll
    for (int b=3*H; b<B; ++b) {
        #pragma unroll
        for (int n=0; n<NC; ++n)
            s.act[dst][(warp*H)^b][lane+32*n] = acc[b][n];
    }
    __syncthreads_lm();
    #pragma unroll
    for (int h=0; h<H; ++h) {
        const int a = warp*H+h, i = base+a;
        double energy = 0.0;
        #pragma unroll
        for (int n=0; n<NC; ++n) {
            const int j = lane+32*n;
            // Sources are warp XOR {0,1,2,3}. Each pair and the final sum
            // can swap operands, preserving the W4 (s0+s1)+(s2+s3) tree.
            float z = (acc[h][n]+s.s_red[0][a][j]) + (s.s_red[1][a][j]+s.act[dst][a][j]);
            float y;
            if constexpr (L == F0) {
                int ti = i < N ? clamp_type(types[i],T) : 0;
                z += bias[96*ti+j];
                float d;
                y = silu(z,d);
                if constexpr (Saved >= 1) s.s_d0[a][j] = d;
                else reg.d0[h][n] = d;
            } else if constexpr (L == F1) {
                z += bias[j];
                float d;
                y = s.act[src][a][j]+silu(z,d);
                if constexpr (Saved == 2) s.s_d1[a][j] = d;
                else reg.d1[h][n] = d;
            } else if constexpr (L == F2) {
                z += bias[j];
                float w = fw3[j], d;
                float v = silu(z,d);
                if constexpr (ENERGY) energy += double(v+s.act[src][a][j])*double(w);
                y = w*d;
                reg.skip[h][n] = w;
            } else if constexpr (L == B2) {
                reg.skip[h][n] += z;
                if constexpr (Saved == 2) y = reg.skip[h][n]*s.s_d1[a][j];
                else y = reg.skip[h][n]*reg.d1[h][n];
            } else if constexpr (L == B1) {
                if constexpr (Saved >= 1) y = (reg.skip[h][n]+z)*s.s_d0[a][j];
                else y = (reg.skip[h][n]+z)*reg.d0[h][n];
            } else {
                y = z;
            }
            s.act[dst][a][j] = y;
        }
        if constexpr (L == F2 && ENERGY) {
            double e = wsum64_3arg(energy);
            if (lane == 0 && i < N) {
                int ti = clamp_type(types[i],T);
                atom_e[i] =
                    e+double(fb3)+out_bias[ti];
            }
        }
    }
    __syncthreads_lm();
}

#if V7_GROUP == 2 || V7_GROUP == 4 || V7_GROUP == 6
#define K2_P1_ARGS \
    const gint32* __restrict__ types, \
    const gfloat* __restrict__ a1, \
    const gfloat* __restrict__ a2, \
    const gfloat* __restrict__ wp2, \
    const gfloat* __restrict__ b0_type, \
    const gfloat* __restrict__ fb1, \
    const gfloat* __restrict__ fb2, \
    const gfloat* __restrict__ fw3, \
    const gdouble* __restrict__ out_bias, \
    const gfloat* __restrict__ red, \
    gfloat* __restrict__ g_red, \
    gdouble* __restrict__ atom_e, \
    const gvec4* __restrict__ fw0_pk4, \
    const gvec4* __restrict__ fw1_pk4, \
    const gvec4* __restrict__ fw2_pk4, \
    const gvec4* __restrict__ fw2_t_pk4, \
    const gvec4* __restrict__ fw1_t_pk4, \
    const gvec4* __restrict__ fw0_t64_pk4, \
    float fb3, float mean0, float meanp, int N, int T
#define K2_P1_PASS types,a1,a2,wp2,b0_type,fb1,fb2,fw3,out_bias,red,g_red,atom_e, \
                   fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,fb3,mean0,meanp,N,T
#endif

#if V7_GROUP == 2 || V7_GROUP == 4
template<int B, int NC>
DEVICE void accumulate_panel(const fvec4* act, int t, const fvec4 (&q)[NC], fvec4 (&acc)[3]) {
    #pragma unroll
    for (int k=0; k<4; ++k) {
        fvec4 x = act[4*t+k];
        #pragma unroll
        for (int n=0; n<NC; ++n) {
            #pragma unroll
            for (int b=0; b<B; ++b) acc[n][b] = fmaf(x[b],q[n][k],acc[n][b]);
        }
    }
}

template<int B, int K, int NC, int Step>
DEVICE void wsoa_gemm(const fvec4* __restrict__ act, const gvec4* __restrict__ weights,
                      int lane, fvec4 (&acc)[3]) {
    constexpr int panels = K/4, pitch = NC*32;
    static_assert((Step == 1 || Step == 2 || Step == 4) && panels % Step == 0, "whole panel pairs");
    const gvec4* wp = weights+lane;
    if constexpr (Step == 1) {
        // Single panel, no live lookahead across the four FMAs per output.
        #pragma unroll 1
        for (int t=0; t<panels; ++t) {
            fvec4 q[NC];
            fetch_panel(wp+t*pitch,q);
            accumulate_panel<B>(act,t,q,acc);
        }
    } else {
        fvec4 q[NC], next[NC];
        fetch_panel(wp,q);
        // The last lookahead uses exactly the single zero guard in the :v6 PK4 layout.
        #pragma unroll 1
        for (int t=0; t<panels; t+=Step) {
            fetch_panel(wp+(t+1)*pitch,next);
            accumulate_panel<B>(act,t,q,acc);
            fetch_panel(wp+(t+2)*pitch,q);
            accumulate_panel<B>(act,t+1,next,acc);
            if constexpr (Step == 4) {
                fetch_panel(wp+(t+3)*pitch,next);
                accumulate_panel<B>(act,t+2,q,acc);
                fetch_panel(wp+(t+4)*pitch,q);
                accumulate_panel<B>(act,t+3,next,acc);
            }
        }
    }
}

#if V7_GROUP == 2
template<int B, bool PARTIAL, bool ENERGY, int Step>
DEVICE void fit(
    const gint32* types, const gfloat* bias, const gfloat* fb1, const gfloat* fb2,
    const gfloat* fw3, const gdouble* out_bias, gdouble* atom_e,
    const gvec4* fw0_pk4, const gvec4* fw1_pk4, const gvec4* fw2_pk4,
    const gvec4* fw2_t_pk4, const gvec4* fw1_t_pk4, const gvec4* fw0_t64_pk4,
    int base, int N, int T, int lane, float fb3, fvec4 (&act)[2][96], fvec4* saved
) {
    fvec4 acc[3], d0[3], d1[3];
    #pragma unroll
    for (int b=0; b<B; ++b) {
        int raw_t = base + b < N ? types[base + b] : 0;
        int ti = clamp_type(raw_t, T);
        #pragma unroll
        for (int n=0; n<3; ++n) acc[n][b] = bias[96*ti+32*n+lane];
    }
    wsoa_gemm<B,64,3,Step>(act[0],fw0_pk4,lane,acc);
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
        if (PARTIAL && n == 2) saved[lane] = ds;
        else d0[n] = ds;
        acc[n] = (fvec4)fb1[j];
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,3,Step>(act[1],fw1_pk4,lane,acc);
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
        acc[n] = (fvec4)fb2[j];
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,3,Step>(act[0],fw2_pk4,lane,acc);
    double energy[B] = {};
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        float w = fw3[j];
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
                atom_e[base + b] =
                    e + double(fb3) + out_bias[ti];
            }
            __syncwarp(0xffffffffu);
        }
    } else {
        __syncwarp(0xffffffffu);
    }
    // B2. Retain gh1 as the residual seed for B1.
    wsoa_gemm<B,96,3,Step>(act[1],fw2_t_pk4,lane,acc);
    #pragma unroll
    for (int n=0; n<3; ++n) act[0][lane+32*n] = acc[n]*d1[n];
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,3,Step>(act[0],fw1_t_pk4,lane,acc);
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        if (PARTIAL && n == 2) act[1][j] = acc[n]*saved[lane];
        else act[1][j] = acc[n]*d0[n];
        acc[n] = fvec4{};
    }
    __syncwarp(0xffffffffu);
    wsoa_gemm<B,96,2,Step>(act[1],fw0_t64_pk4,lane,acc);
    act[0][lane] = acc[0];
    act[0][lane+32] = acc[1];
    __syncwarp(0xffffffffu);
}

template<int Warps, bool PARTIAL, int Step, bool ENERGY>
DEVICE void ro8(K2_P1_ARGS) {
    constexpr int B = 4;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = Warps*B*blockIdx.x + B*wid;
    __shared__ __align__(16) ROStateCompact states[Warps][B];
    __shared__ __align__(16) fvec4 act[Warps][2][96];
    const ROWeights* weights;
    if constexpr (Warps == 4) {
        __shared__ __align__(16) ROWeights row_w;
        static_assert(sizeof(row_w)+sizeof(states)+sizeof(act) == 16080, "four warp tiles");
        row_w.load(a1,a2,wp2,threadIdx.x);
        __syncthreads_lm();
        // Even an empty tail warp must participate in the weight handoff.
        if (base >= N) return;
        weights = &row_w;
    } else {
        static_assert(Warps == 2, "two independent warps");
        if (base >= N) return;
        __shared__ __align__(16) ROWeights row_w[2];
        static_assert(sizeof(row_w)+sizeof(states)+sizeof(act) == 8352, "two warp tiles");
        row_w[wid].load(a1,a2,wp2,lane);
        __syncwarp(0xffffffffu);
        weights = &row_w[wid];
    }
    fvec4* saved = nullptr;
    if constexpr (PARTIAL) {
        __shared__ __align__(16) fvec4 stripe[Warps][32];
        static_assert(sizeof(stripe) == Warps*512, "one d0 stripe per warp");
        saved = stripe[wid];
    }
    const int group = lane >> 3, i = base+group;
    const gfloat* row = red+48*(i<N ? i : base);
    Features<4> f{reinterpret_cast<float*>(act[wid][0])+group};
    ro_fwd<4>(*weights,row,states[wid][group],f,mean0,meanp,lane);
    fit<4,PARTIAL,ENERGY,Step>(types,b0_type,fb1,fb2,fw3,out_bias,atom_e,
        fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,
        base,N,T,lane,fb3,act[wid],saved);
    Scratch* tmp = reinterpret_cast<Scratch*>(act[wid][1]);
    ro_bwd<4>(g_red,*weights,i,lane,N,states[wid][group],f,tmp[group],row);
}


template<int B, int Saved, bool U2, bool ENERGY>
DEVICE void kpart(K2_P1_ARGS) {
    constexpr int H = B/4;
    __shared__ __align__(16) SplitTile<B,4,Saved> s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = B*blockIdx.x, group = lane >> 3, a = warp*H+group, i = base+a;
    s.row.load(a1,a2,wp2,threadIdx.x);
    __syncthreads_lm();
    const gfloat* row = red+48*(i<N ? i : 0);
    if (group < H)
        ro_fwd<H>(s.row,row,s.states[a],Features<1>{s.act[0][a]},mean0,meanp,lane);
    __syncwarp(0xffffffffu);

    // Every lane parks one transformed scalar and at most one more scalar
    // per owned atom. No reads of uninitialized p/q holes or padding.
    constexpr unsigned pq_mask = 0x37u | (0x37u << PQ_STRIDE);
    const bool live_q = (pq_mask >> lane) & 1u;
    const bool live_inv = lane == 18 || lane == 19;
    float vt[H], pq[H] = {};
    #pragma unroll
    for (int h=0; h<H; ++h) {
        const ROStateCompact& state = s.states[warp*H+h];
        vt[h] = state.transformed[lane];
        if (live_q) pq[h] = state.pq[lane];
        if (live_inv) pq[h] = state.inv_div[lane-18];
    }
    __syncthreads_lm();
    Derivatives<H> reg;
    split_layer<F0,U2,ENERGY>(s,reg,fw0_pk4,b0_type,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<F1,U2,ENERGY>(s,reg,fw1_pk4,fb1,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<F2,U2,ENERGY>(s,reg,fw2_pk4,fb2,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<B2,U2,ENERGY>(s,reg,fw2_t_pk4,nullptr,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<B1,U2,ENERGY>(s,reg,fw1_t_pk4,nullptr,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<B0,U2,ENERGY>(s,reg,fw0_t64_pk4,nullptr,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    #pragma unroll
    for (int h=0; h<H; ++h) {
        ROStateCompact& state = s.states[warp*H+h];
        state.transformed[lane] = vt[h];
        if (live_q) state.pq[lane] = pq[h];
        if (live_inv) state.inv_div[lane-18] = pq[h];
    }
    __syncwarp(0xffffffffu);
    if (group < H) {
        Scratch* tmp = reinterpret_cast<Scratch*>(s.act[1][a]);
        ro_bwd<H>(g_red,s.row,i,lane,N,s.states[a],Features<1>{s.act[0][a]},*tmp,row);
    }
}

#else
// Direct readout uses the original dense rows. Its unit stride is opaque
// to the load/store optimizer. Only F2 and B2 use single-panel loads.
namespace direct {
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

DEVICE void cubic_grad(
    int comp, const float* spq, float& pp, float& pq, float& qq) {
    #pragma clang fp contract(off)
    float p0 = spq[0], p1 = spq[1], p2 = spq[2], p3 = spq[4], p4 = spq[5];
    float q0 = spq[12], q1 = spq[13], q2 = spq[14], q3 = spq[16], q4 = spq[17];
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

DEVICE XYZ q_times_v(const float* p, XYZ v) {
    #pragma clang fp contract(off)
    float xy = p[0] * inv_s2, yz = p[1] * inv_s2, xz = p[4] * inv_s2;
    float xx = -p[2] * inv_s6 + p[5] * inv_s2;
    float yy = -p[2] * inv_s6 - p[5] * inv_s2;
    float zz = 2.0f * p[2] * inv_s6;
    return {xx*v.x + xy*v.y + xz*v.z, xy*v.x + yy*v.y + yz*v.z,
            xz*v.x + yz*v.y + zz*v.z};
}

DEVICE float dot3(XYZ a, XYZ b) {
    #pragma clang fp contract(off)
    return fmaf(a.z, b.z, fmaf(a.y, b.y, a.x*b.x));
}
// Four lanes evaluate ppp, ppq, qqp and qqq. Swap p and q for lanes 2 and 3.
DEVICE float cubic(const float* p, const float* q, bool mixed) {
    #pragma clang fp contract(off)
    float s = p[0]*p[0] + p[5]*p[5] - 0.5f*(p[1]*p[1] + p[4]*p[4]);
    float t = p[1]*p[1] - p[4]*p[4];
    if (!mixed)
        return c1*(3.0f*s*p[2] - p[2]*p[2]*p[2]) + c2*(3.0f*t*p[5] - 6.0f*p[0]*p[1]*p[4]);
    float u = p[0]*q[0] + p[5]*q[5] - 0.5f*(p[1]*q[1] + p[4]*q[4]);
    float v = p[1]*q[1] - p[4]*q[4];
    return rt3 * (c1*(s*q[2] + 2.0f*u*p[2] - p[2]*p[2]*q[2])
                + c2*(t*q[5] + 2.0f*v*p[5] - 2.0f*(p[0]*(p[1]*q[4] + p[4]*q[1]) + q[0]*p[1]*p[4])));
}

template<int A, int Stride, typename Red, class Weights>
DEVICE void ro_fwd(
    const Weights& row_w, Red red, ROStateCompact& state, Features<Stride> f,
    float mean0, float meanp, int lane) {
    constexpr unsigned mask = 0xffffffffu >> (32-8*A);
    const int ch = lane & 7, row = 4*ch;
    float* v = state.transformed;
    float* pq = state.pq;
    {
        #pragma clang fp contract(off)
        float d0 = sqrtf(red[40] + 0.25f), dp = sqrtf(red[41] + 0.25f);
        float inv0 = 1.0f/d0, invp = 1.0f/dp;
        const float scalar = red[32+ch]*inv0;
        f[ch] = scalar;
        if (ch == 0) {
            state.inv_div[0] = inv0;
            state.inv_div[1] = invp;
            f[60] = d0 - mean0;
            f[61] = dp - meanp;
            f[62] = f[63] = 0.0f;
        }
        float m[4], t[4];
        #pragma unroll
        for (int k=0; k<4; ++k) {
            m[k] = red[row+k]*invp;
        }
        const fvec4 a0 = row_w.matrix_row(ch,0), a1 = row_w.matrix_row(ch,1);
        const fvec4 a2 = row_w.matrix_row(ch,2), a3 = row_w.matrix_row(ch,3);
        {
            #pragma clang fp contract(off)
            #pragma unroll
            for (int c=0; c<4; ++c)
                v[row+c] = t[c] = fmaf(m[3], a3[c], fmaf(m[2], a2[c], fmaf(m[1], a1[c], m[0]*a0[c])));
        }
        if (ch >= 3) {
            const fvec2 w0 = row_w.projection_row(0), w1 = row_w.projection_row(1);
            const fvec2 w2 = row_w.projection_row(2), w3 = row_w.projection_row(3);
            #pragma unroll
            for (int r=0; r<2; ++r)
                pq[pq_slot(r,ch-3)] = fmaf(t[3], w3[r], fmaf(t[2], w2[r], fmaf(t[1], w1[r], t[0]*w0[r])));
        }
    }
    __syncwarp(mask);
    {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int idx=ch; idx<10; idx+=8) {
            int a,b;
            tri4_unpack(idx,a,b);
            float scale = a == b ? 1.0f : rt2;
            f[8+idx] = direct::dot3(column(v,a),column(v,b))*scale;
            float gram = 0.0f;
            #pragma unroll
            for (int l=3; l<8; ++l) gram = fmaf(v[4*l+a], v[4*l+b], gram);
            f[18+idx] = gram*scale;
        }
        int r = ch >> 2, b = ch & 3;
        XYZ u = direct::q_times_v(pq + PQ_STRIDE*r, column(v,b));
        f[52+ch] = direct::dot3(u,u);
        #pragma unroll
        for (int a=0; a<4; ++a)
            if (a <= b) f[28+2*tri4_pack_ordered(a,b)+r] = direct::dot3(column(v,a),u)*(a==b ? c112 : c112_s2);
        if (ch < 4)
            f[48+ch] = cubic(pq + (ch>=2 ? PQ_STRIDE : 0), pq + (ch>=2 ? 0 : PQ_STRIDE), ch==1 || ch==2);
    }
    __syncwarp(mask);
}

DEVICE float q_grad(int m, XYZ g, XYZ v) {
    #pragma clang fp contract(off)
    if (m == 0) return (g.x*v.y + g.y*v.x)*inv_s2;
    if (m == 1) return (g.y*v.z + g.z*v.y)*inv_s2;
    if (m == 2) return (-g.x*v.x - g.y*v.y + 2.0f*g.z*v.z)*inv_s6;
    if (m == 3) return (g.x*v.z + g.z*v.x)*inv_s2;
    return (g.x*v.x - g.y*v.y)*inv_s2;
}

template<int A, int Stride, typename Red, class Weights>
DEVICE void ro_bwd(
    gfloat* g_red, const Weights& row_w, int i, int lane, int N,
    const ROStateCompact& state, Features<Stride> g, Scratch& tmp, Red red) {
    constexpr unsigned mask = 0xffffffffu >> (32-8*A);
    int ch = lane & 7, c = ch & 3, r = ch >> 2;
    const float* v = state.transformed;
    const float* pq = state.pq;
    // Each atom owns 24 triples for U, dU and Q*dU.
    {
        #pragma clang fp contract(off)
        XYZ u = direct::q_times_v(pq+PQ_STRIDE*r, column(v,c));
        float w = 2.0f*g[52+ch];
        XYZ du{w*u.x, w*u.y, w*u.z};
        #pragma unroll
        for (int a=0; a<4; ++a) {
            if (a <= c) {
                float k = g[28+2*tri4_pack_ordered(a,c)+r]*(a==c ? c112 : c112_s2);
                du.x = fmaf(k, v[a], du.x); du.y = fmaf(k, v[4+a], du.y); du.z = fmaf(k, v[8+a], du.z);
            }
        }
        tmp.put(ch,u,du,direct::q_times_v(pq+PQ_STRIDE*r,du));
    }
    __syncwarp(mask);
    float vt_grad[4] = {};
    {
        #pragma clang fp contract(off)
        if (ch >= 3) {
            float pp, mix, qq;
            cubic_grad(ch-3,pq,pp,mix,qq);
            float gp = 0.0f, gq = 0.0f;
            #pragma unroll
            for (int b=0; b<4; ++b) {
                XYZ vb = column(v,b);
                gp += direct::q_grad(ch-3,tmp.du(b),vb);
                gq += direct::q_grad(ch-3,tmp.du(b+4),vb);
            }
            float g48, g49, g50, g51;
            g48 = g[48]; g49 = g[49]; g50 = g[50]; g51 = g[51];
            gp += 3.0f*g48*pp + 2.0f*(g49*rt3)*mix + (g50*rt3)*qq;
            gq += (g49*rt3)*pp + 2.0f*(g50*rt3)*mix + 3.0f*g51*qq;
            #pragma unroll
            for (int a=0; a<4; ++a) {
                const fvec2 wp = row_w.projection_row(a);
                vt_grad[a] = fmaf(gp, wp[0], gq*wp[1]);
            }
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
            const float* x = tmp.v[2*ch];
            #pragma unroll
            for (int a=0; a<4; ++a) {
                #pragma unroll
                for (int b=a; b<4; ++b) {
                    int k = 28+2*tri4_pack_ordered(a,b);
                    float scale = a==b ? c112 : c112_s2;
                    vt_grad[a] += g[k]*scale*x[b];
                    vt_grad[a] += g[k+1]*scale*x[b+4];
                }
                vt_grad[a] += tmp.qdu[ch][a] + tmp.qdu[ch][a+4];
            }
        }
    }
    float inv0 = state.inv_div[0], invp = state.inv_div[1];
    fvec4 rm = *reinterpret_cast<const gvec4*>(red+4*ch);
    float rs = red[32+ch]*inv0;
    float gs = g[ch]*inv0, proj = 0.0f;
    fvec4 ga;
    {
        #pragma clang fp contract(off)
        #pragma unroll
        for (int k=0; k<4; ++k) {
            const fvec4 w = row_w.matrix_row(ch,k);
            float dm = fmaf(vt_grad[3], w[3], fmaf(vt_grad[2], w[2], fmaf(vt_grad[1], w[1], vt_grad[0]*w[0])));
            proj = fmaf(dm, rm[k]*invp, proj);
            ga[k] = dm*invp;
        }
    }
    float gd0, gdp;
    {
        #pragma clang fp contract(off)
        gd0 = fmaf(-sum_8(g[ch]*rs,mask), inv0, g[60])*(0.5f*inv0);
        gdp = fmaf(-sum_8(proj,mask), invp, g[61])*(0.5f*invp);
    }
    if (i < N) {
        gfloat* out = g_red + 48*i;
        *reinterpret_cast<gvec4*>(out+4*ch) = ga;
        out[32+ch] = gs;
        out[40 + ch] = (ch == 0) ? gd0 : ((ch == 1) ? gdp : 0.0f);
    }
}

DEVICE float silu(float x, float& deriv) {
    #pragma clang fp contract(off)
    float s = sigmoid_fast(x);
    deriv = s * fmaf(x, 1.0f - s, 1.0f);
    return x*s;
}
#endif

// W8-I1 single activation plane, four atoms per warp.
// One 3968-byte tile per warp. B1 is the last reader of s_d0.
// The union gives all four backward readouts room without a third plane.
struct alignas(16) Tile {
    ROStateCompact states[4];
    fvec4 s_act[96];
    union {
        fvec4 s_d0[96];
        Scratch scratch[4];
    };
};
static_assert(sizeof(Tile) == 3968 && 4*sizeof(Scratch) <= 96*sizeof(fvec4), "warp LMS");

template<bool ENERGY, int Step, int MiddleStep = Step>
DEVICE void fit_s1(
    const gint32* types, const gfloat* bias, const gfloat* fb1, const gfloat* fb2,
    const gfloat* fw3, const gdouble* out_bias, gdouble* atom_e,
    const gvec4* fw0_pk4, const gvec4* fw1_pk4, const gvec4* fw2_pk4,
    const gvec4* fw2_t_pk4, const gvec4* fw1_t_pk4, const gvec4* fw0_t64_pk4,
    int base, int N, int T, int lane, float fb3, fvec4 (&s_act)[96], fvec4 (&s_d0)[96]
) {
    constexpr int B = 4;
    fvec4 acc[3], d1[3];
    #pragma unroll
    for (int b=0; b<B; ++b) {
        int raw_t = base + b < N ? types[base + b] : 0;
        int ti = clamp_type(raw_t, T);
        #pragma unroll
        for (int n=0; n<3; ++n) acc[n][b] = bias[96*ti+32*n+lane];
    }

    // Every product reads the whole input. Fence before overwriting any
    // channel, then publish all 96 (64 for B0) before the next reader.
    wsoa_gemm<B,64,3,Step>(s_act,fw0_pk4,lane,acc);
    __syncwarp(0xffffffffu);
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
        s_act[j] = h;
        s_d0[j] = ds;
        acc[n] = (fvec4)fb1[j];
    }
    __syncwarp(0xffffffffu);

    wsoa_gemm<B,96,3,Step>(s_act,fw1_pk4,lane,acc);
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        fvec4 h = s_act[j];
        #pragma unroll
        for (int b=0; b<B; ++b) {
            float d;
            h[b] += silu(acc[n][b],d);
            d1[n][b] = d;
        }
        s_act[j] = h;
        acc[n] = (fvec4)fb2[j];
    }
    __syncwarp(0xffffffffu);

    wsoa_gemm<B,96,3,MiddleStep>(s_act,fw2_pk4,lane,acc);
    __syncwarp(0xffffffffu);
    // Finish one atom's FP64 tree at a time. Reuse the corresponding
    // accumulator slots for gz2, keeping just one double sum live.
    float w[3];
    #pragma unroll
    for (int n=0; n<3; ++n) w[n] = fw3[lane+32*n];
    #pragma unroll
    for (int b=0; b<B; ++b) {
        double energy = 0.0;
        #pragma unroll
        for (int n=0; n<3; ++n) {
            float d;
            float h = silu(acc[n][b],d);
            acc[n][b] = w[n]*d;
            if constexpr (ENERGY)
                energy += double(h+s_act[lane+32*n][b])*double(w[n]);
        }
        if constexpr (ENERGY) {
            double e = wsum64_3arg(energy);
            if (lane == 0 && base+b < N) {
                int ti = clamp_type(types[base+b], T);
                atom_e[base+b] = e + double(fb3) + out_bias[ti];
            }
            __syncwarp(0xffffffffu);
        }
    }
    #pragma unroll
    for (int n=0; n<3; ++n) {
        s_act[lane+32*n] = acc[n];
        acc[n] = (fvec4)w[n];
    }
    __syncwarp(0xffffffffu);

    // B2 and B1 accumulate onto the residual adjoints w3 and gh1.
    wsoa_gemm<B,96,3,MiddleStep>(s_act,fw2_t_pk4,lane,acc);
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int n=0; n<3; ++n) s_act[lane+32*n] = acc[n]*d1[n];
    __syncwarp(0xffffffffu);

    wsoa_gemm<B,96,3,Step>(s_act,fw1_t_pk4,lane,acc);
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = lane+32*n;
        s_act[j] = acc[n]*s_d0[j];
        acc[n] = fvec4{};
    }
    __syncwarp(0xffffffffu);

    wsoa_gemm<B,96,2,Step>(s_act,fw0_t64_pk4,lane,acc);
    __syncwarp(0xffffffffu);
    s_act[lane] = acc[0];
    s_act[lane+32] = acc[1];
    __syncwarp(0xffffffffu);
}

#if V7_GROUP == 4
static_assert(4*sizeof(Tile) + 16 == 15888, "direct S1 LMS");

template<bool ENERGY>
DEVICE void s1(K2_P1_ARGS) {
    DirectRO row_w{a1, a2, wp2, 1 + (N >> 20)};
    __shared__ __align__(16) Tile tiles[4];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = 4*(4*blockIdx.x + wid);
    if (base >= N) return;
    const int group = lane >> 3, i = base+group;
    const gfloat* row = red+48*(i<N ? i : base);
    Tile& tile = tiles[wid];
    Features<4> f{reinterpret_cast<float*>(tile.s_act)+group};
    ro_fwd<4>(row_w,row,tile.states[group],f,mean0,meanp,lane);
    fit_s1<ENERGY,2,1>(types,b0_type,fb1,fb2,fw3,out_bias,atom_e,
        fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,
        base,N,T,lane,fb3,tile.s_act,tile.s_d0);
    ro_bwd<4>(g_red,row_w,i,lane,N,tile.states[group],f,tile.scratch[group],row);
}
} // namespace direct
} // namespace
#else
template<int Warps, bool ENERGY, bool Replicated = false, int Step = 2>
DEVICE void ro8_s1(K2_P1_ARGS) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ __align__(16) ROWeights weights[Replicated ? Warps : 1];
    ROWeights& row_w = weights[Replicated ? wid : 0];
    if constexpr (Replicated) {
        row_w.load(a1,a2,wp2,lane);
        __syncwarp(0xffffffffu);
    } else {
        row_w.load(a1,a2,wp2,threadIdx.x);
        __syncthreads_lm();
    }
    __shared__ __align__(16) Tile tiles[Warps];
    static_assert(sizeof(weights)+sizeof(tiles) <= 17408, "S1 LMS budget");
    const int base = 4*(Warps*blockIdx.x + wid);
    if (base >= N) return;
    const int group = lane >> 3, i = base+group;
    const gfloat* row = red+48*(i<N ? i : base);
    Tile& tile = tiles[wid];
    Features<4> f{reinterpret_cast<float*>(tile.s_act)+group};
    ro_fwd<4>(row_w,row,tile.states[group],f,mean0,meanp,lane);
    fit_s1<ENERGY,Step>(types,b0_type,fb1,fb2,fw3,out_bias,atom_e,
        fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,
        base,N,T,lane,fb3,tile.s_act,tile.s_d0);
    ro_bwd<4>(g_red,row_w,i,lane,N,tile.states[group],f,tile.scratch[group],row);
}

} // namespace
#endif
#endif

#if V7_GROUP == 2 || V7_GROUP == 6
#define K2(NAME, NT, ...) \
extern "C" __global__ __launch_bounds__(NT) void NAME(K2_P1_ARGS) { \
    __VA_ARGS__(K2_P1_PASS); \
}

#if V7_GROUP == 2
K2(v7_k2_ro8_b4_kpart4_regd_p1_e0, 128, kpart<4,0,false,false>)
K2(v7_k2_ro8_b4_kpart4_regd_p1_e1, 128, kpart<4,0,false,true>)
K2(v7_k2_ro8_b4_kpart4_u2_p1_e0, 128, kpart<4,0,true,false>)
K2(v7_k2_ro8_b4_kpart4_u2_p1_e1, 128, kpart<4,0,true,true>)
K2(v7_k2_ro8_u2_p1_id_e0, 64, ro8<2,false,2,false>)
K2(v7_k2_ro8_u2_p1_id_e1, 64, ro8<2,false,2,true>)
K2(v7_k2_ro8_u2_pd0_p1_id_e0, 64, ro8<2,true,2,false>)
K2(v7_k2_ro8_u2_pd0_p1_id_e1, 64, ro8<2,true,2,true>)
K2(v7_k2_s1_128_e0, 128, ro8_s1<4,false>)
K2(v7_k2_s1_128_e1, 128, ro8_s1<4,true>)
K2(v7_k2_s1_repl_e0, 128, ro8_s1<4,false,true,2>)
K2(v7_k2_s1_live_e1, 128, ro8_s1<4,true,false,1>)

#endif
#endif

#if V7_GROUP == 3 || V7_GROUP == 4 || V7_GROUP == 5 || V7_GROUP == 6
#if V7_GROUP == 4
namespace {
#endif
template<class EdgeWs> struct alignas(16) FusedTile {
    union {
        EdgeWs edge;
        SplitTile<4,4,0> fit;
    };
    float red[4][48];
};
using ProdTile = FusedTile<lowreg::Workspace>;
static_assert(offsetof(ProdTile,red) == 6352 && sizeof(ProdTile) == 7120, "K12 alias");

} // namespace

namespace lowreg {
// One warp per row. The host selects this workspace only for T <= 4.
struct alignas(16) A08Workspace {
    fvec4 packed[4][128];
    float scale[4][32], bias[4][32];
};
static_assert(sizeof(FusedTile<A08Workspace>) == 9984, "compact K12 LMS");

__device__ __forceinline__ void produce(const double* x, const gint32* type, const int* nbr, const int* cnt,
                    const double* shifts, const gfloat* sc, const gfloat* sh, const gvec4* spline,
                    gint32* act_nbr, gint32* act_cnt, int* ERR_FLAG,
                    int n, int types, int cap, int ns, A08Workspace& edge, float* red) {
    auto& s_edge = edge.packed;
    auto& scale = edge.scale;
    auto& bias = edge.bias;
    constexpr int L = 32;
    constexpr int owners = 128/L;
    int t = threadIdx.x, w = t/L, lane = t & (L-1), i = blockIdx.x*owners + w;
    int ti = i < n ? type[i] : 0;
    int count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 1);
        ti = count = 0;
    }
    const int64_t row = int64_t(i) * cap;
    int active = 0;
    const Word below = (1u << lane)-1;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        Word raw = p < count ? Word(nbr[row+p]) : 0;
        int j = raw >> 10, sid = raw & 1023;
        bool valid = p < count && j < n && sid < ns;
        if (p < count && !valid && ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 1);
        D3 v{};
        if (valid) v = delta(x, shifts, i, j, sid);
        double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
        bool keep = r2 > 0.0 && r2 <= 36.0;
        Word mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            int tj = type[j];
            if (Word(tj) >= Word(types)) {
                if (ERR_FLAG != nullptr) atomicMax(ERR_FLAG, 1);
                tj = 0;
            }
            int dst = active + __popc(mask & below);
            act_nbr[row+dst] = int(raw) | (tj << 24);
            if (dst < 128) s_edge[w][dst] = fvec4{float(v.x), float(v.y), float(v.z), __int_as_float(tj)};
        }
        active += __popc(mask);
    }
    // Only overflow rows reload global records compacted by other lanes of this warp.
    if (__builtin_expect(active > 128, 0)) __syncwarp(0xffffffffu);
    if (!lane && i < n) act_cnt[i] = active;
    __syncthreads_lm();
    count = active;
    for (int k = lane; k < 8*types; k += L) {
        scale[w][k] = sc[ti*types*8+k];
        bias[w][k] = sh[ti*types*8+k];
    }
    __syncthreads_lm();

    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0, den2 = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (p < count) {
            fvec4 rec;
            if (__builtin_expect(p < 128, 1)) {
                rec = s_edge[w][p];
            } else {
                Word ap = Word(act_nbr[row + p]);
                int j = (ap >> 10) & 16383u, sid = ap & 1023u, tj_o = ap >> 24;
                D3 vo = delta(x, shifts, i, j, sid);
                rec = fvec4{float(vo.x), float(vo.y), float(vo.z), __int_as_float(tj_o)};
            }
            float dx = rec.x, dy = rec.y, dz = rec.z;
            int tj = __float_as_int(rec.w);
            float r = __musa_sqrt_f(dx*dx + dy*dy + dz*dz + 1.0e-14f);
            float inv = __musa_rcp_rn_f(r);
            ux = dx*inv; uy = dy*inv; uz = dz*inv;
            float unused, e = radial(r, unused), e2 = e*e;
            den += e2; den2 += e2*e2;
            float s;
            int bin = spline_bin_and_s(r, s);
            const int stride = 1 + (ns >> 16);
            b = accumulate(spline, bin, s, e, scale[w]+8*tj, bias[w]+8*tj, lo, hi, stride);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        h0.add(ux, a, c, f, g);
        h1.add(uy, a, c, f, g);
        h2.add(uz, a, c, f, g);
        h3.add(harmonic_lane(3, ux, uy, uz), a, c, f, g);
        h4.add(harmonic_lane(4, ux, uy, uz), a, c, f, g);
        h5.add(harmonic_lane(5, ux, uy, uz), a, c, f, g);
        h6.add(harmonic_lane(6, ux, uy, uz), a, c, f, g);
        h7.add(harmonic_lane(7, ux, uy, uz), a, c, f, g);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(0xffffffffu, density, 2);
    density += __shfl_xor_sync(0xffffffffu, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane);
    float v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    red[lane] = i < n ? angular : 0.0f;
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 16) red[lane+32] = i < n && lane < 10 ? sd : 0.0f;
}
} // namespace lowreg

namespace {
// Keep the six dense matrices, spline pairs and FiLM tables as direct P1
// arguments. The existing 43-slot descriptor supplies the remaining pointers.
#define FUSED_ARGS \
    const double* __restrict__ x, const gint32* __restrict__ types, \
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts, \
    const uint64_t* __restrict__ D, int* __restrict__ err, \
    const gfloat* __restrict__ scale, const gfloat* __restrict__ shift, const gvec4* __restrict__ pairs, \
    const gvec4* __restrict__ fw0_pk4, const gvec4* __restrict__ fw1_pk4, \
    const gvec4* __restrict__ fw2_pk4, const gvec4* __restrict__ fw2_t_pk4, \
    const gvec4* __restrict__ fw1_t_pk4, const gvec4* __restrict__ fw0_t64_pk4, \
    float fb3, float mean0, float meanp, int N, int T, int cap, int ns

#define FUSED_PASS x,types,nbr,cnt,shifts,D,err,scale,shift,pairs,fw0_pk4,fw1_pk4,fw2_pk4, \
                   fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,fb3,mean0,meanp,N,T,cap,ns

template<bool U2, bool Wave32, bool ENERGY, class EdgeWs=lowreg::Workspace>
DEVICE void fused(FUSED_ARGS) {
    __shared__ __align__(16) FusedTile<EdgeWs> tile;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = 4*blockIdx.x, i = base+warp;
    float* row = tile.red[warp];
    lowreg::produce(x,types,nbr,cnt,shifts,scale,shift,pairs,
                    desc_ptr<gint32*>(D,DESC_ACT_NBR),desc_ptr<gint32*>(D,DESC_ACT_CNT),
                    err,N,T,cap,ns,tile.edge,row);
    // Every warp has finished the angular folds. Only RED survives the alias.
    __syncthreads_lm();
    auto& s = tile.fit;
    const gfloat* a1 = desc_ptr<const gfloat*>(D,DESC_A1);
    const gfloat* a2 = desc_ptr<const gfloat*>(D,DESC_A2);
    const gfloat* wp2 = desc_ptr<const gfloat*>(D,DESC_WP2);
    if constexpr (Wave32) {
        int t = threadIdx.x;
        if (t < 16) {
            s.wave.a1[t] = a1[t];
            s.wave.a2[t] = a2[t];
        }
        if (t < 8) s.wave.wp2[t] = wp2[t];
    } else {
        s.row.load(a1,a2,wp2,threadIdx.x);
    }
    __syncthreads_lm();

    // Park only initialized readout entries across the six split exchanges.
    constexpr unsigned pq_mask = 0x37u | (0x37u << PQ_STRIDE);
    const bool live_q = (pq_mask >> lane) & 1u;
    const bool live_inv = lane == 18 || lane == 19;
    float vt, pq = 0.0f, m, m0 = 0.0f, u = 0.0f;
    if constexpr (Wave32) {
        auto& a = s.waves[warp];
        k2_readout_fwd_wave32<true>(row,s.wave.a1,s.wave.a2,s.wave.wp2,mean0,meanp,
                                     lane,s.act[0][warp],a.m,a.m0,a.vt,a.pq,a.u);
        __syncwarp(0xffffffffu);
        vt = a.vt[lane];
        if (live_q) pq = a.pq[lane];
        m = a.m[lane];
        if (lane < 10) m0 = a.m0[lane];
        if (lane < 24) u = a.u[lane];
    } else {
        auto& a = s.states[warp];
        if (lane < 8) ro_fwd<1>(s.row,row,a,Features<1>{s.act[0][warp]},mean0,meanp,lane);
        __syncwarp(0xffffffffu);
        vt = a.transformed[lane];
        if (live_q) pq = a.pq[lane];
        if (live_inv) pq = a.inv_div[lane-18];
    }
    // Invalid atoms contribute zero. All four warps still compute every panel.
    if (i >= N) {
        s.act[0][warp][lane] = 0.0f;
        s.act[0][warp][lane+32] = 0.0f;
    }
    __syncthreads_lm();
    const gfloat* b0_type = desc_ptr<const gfloat*>(D,DESC_B0_TYPE);
    const gfloat* fb1 = desc_ptr<const gfloat*>(D,DESC_FB1);
    const gfloat* fb2 = desc_ptr<const gfloat*>(D,DESC_FB2);
    const gfloat* fw3 = desc_ptr<const gfloat*>(D,DESC_FW3);
    const gdouble* out_bias = desc_ptr<const gdouble*>(D,DESC_OUT_BIAS);
    gdouble* atom_e = desc_ptr<gdouble*>(D,DESC_ATOM_E);
    Derivatives<1> reg;
    split_layer<F0,U2,ENERGY>(s,reg,fw0_pk4,b0_type,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<F1,U2,ENERGY>(s,reg,fw1_pk4,fb1,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<F2,U2,ENERGY>(s,reg,fw2_pk4,fb2,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<B2,U2,ENERGY>(s,reg,fw2_t_pk4,nullptr,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<B1,U2,ENERGY>(s,reg,fw1_t_pk4,nullptr,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);
    split_layer<B0,U2,ENERGY>(s,reg,fw0_t64_pk4,nullptr,fw3,out_bias,atom_e,types,
                              base,N,T,fb3,warp,lane);

    gfloat* g_red = desc_ptr<gfloat*>(D,DESC_G_RED);
    if constexpr (Wave32) {
        auto& a = s.waves[warp];
        a.vt[lane] = vt;
        if (live_q) a.pq[lane] = pq;
        a.m[lane] = m;
        if (lane < 10) a.m0[lane] = m0;
        if (lane < 24) a.u[lane] = u;
        __syncwarp(0xffffffffu);
        k2_readout_bwd_wave32<true>(s.act[0][warp],s.wave.a1,s.wave.a2,s.wave.wp2,
                                     a.m,a.m0,a.vt,a.pq,a.u,s.act[1][warp],
                                     g_red+48*(i<N ? i : 0),lane,i<N);
    } else {
        auto& a = s.states[warp];
        a.transformed[lane] = vt;
        if (live_q) a.pq[lane] = pq;
        if (live_inv) a.inv_div[lane-18] = pq;
        __syncwarp(0xffffffffu);
        if (lane < 8) {
            Scratch* tmp = reinterpret_cast<Scratch*>(s.act[1][warp]);
            ro_bwd<1>(g_red,s.row,i,lane,N,a,Features<1>{s.act[0][warp]},*tmp,row);
        }
    }
}

// Wave 12 compact readout. Stride 1 for atom rows, 4 for the NS atom vectors.
struct alignas(16) WaveScratch {
    float u[3][8], du[3][8], gpq[2][8], vt[32];
    DEVICE XYZ grad(int b) const { return {du[0][b],du[1][b],du[2][b]}; }
};
static_assert(sizeof(WaveScratch) == 384, "one d0 column per wave");

DEVICE XYZ q_row(const float* p, int axis) {
    float xy = p[0]*inv_s2, yz = p[1]*inv_s2, xz = p[4]*inv_s2;
    if (axis == 0) return {-p[2]*inv_s6+p[5]*inv_s2,xy,xz};
    if (axis == 1) return {xy,-p[2]*inv_s6-p[5]*inv_s2,yz};
    return {xz,yz,2.0f*p[2]*inv_s6};
}

template<int Stride>
DEVICE void wave32_fwd(const ROWeights& rw, const float* red, ROStateCompact& state,
                       Features<Stride> f, float mean0, float meanp, int lane) {
    const int ch = lane>>2, c = lane&3;
    float* v = state.transformed;
    float* pq = state.pq;
    float dp = sqrtf(red[41]+0.25f), invp = 1.0f/dp;
    if (lane < 8) {
        float d0 = sqrtf(red[40]+0.25f), inv0 = 1.0f/d0;
        f[lane] = red[32+lane]*inv0;
        if (!lane) {
            state.inv_div[0] = inv0;
            state.inv_div[1] = invp;
            f[60] = d0-mean0;
            f[61] = dp-meanp;
            f[62] = f[63] = 0.0f;
        }
    }
    fvec4 m = reinterpret_cast<const fvec4*>(red)[ch]*invp;
    const auto& a = rw.a[ch<3 ? 0 : 1];
    v[lane] = m.x*a[0][c] + m.y*a[1][c] + m.z*a[3][c] + m.w*a[4][c];
    __syncwarp(0xffffffffu);
    if (lane < 20) {
        int i,j;
        tri4_unpack(lane<10 ? lane : lane-10,i,j);
        float gram = 0.0f;
        if (lane < 10) {
            gram = dot3(column(v,i),column(v,j));
        } else {
            #pragma unroll
            for (int k=3; k<8; ++k) gram += v[4*k+i]*v[4*k+j];
        }
        f[8+lane] = gram*(i==j ? 1.0f : rt2);
    } else if (lane < 30) {
        int r = lane>=25, j = lane-20-5*r;
        const float* t = v+12+4*j;
        const auto& w = rw.wp2;
        pq[pq_slot(r,j)] = t[0]*w[0][r] + t[1]*w[1][r] + t[2]*w[4][r] + t[3]*w[5][r];
    }
    __syncwarp(0xffffffffu);
    if (lane < 28) {
        int i,j,r;
        if (lane < 20) {
            tri4_unpack(lane>>1,i,j);
            r = lane&1;
        } else {
            i = j = c;
            r = (lane-20)>>2;
        }
        XYZ u = q_times_v(pq+PQ_STRIDE*r,column(v,j));
        if (lane < 20) f[28+lane] = dot3(column(v,i),u)*(i==j ? c112 : c112_s2);
        else f[32+lane] = dot3(u,u);
    } else {
        f[48+c] = cubic(pq+(c>=2 ? PQ_STRIDE : 0),pq+(c>=2 ? 0 : PQ_STRIDE),c==1 || c==2);
    }
}

template<int Stride>
DEVICE void wave32_bwd(gfloat* out, const ROWeights& rw, const float* red,
                       const ROStateCompact& state, Features<Stride> g, WaveScratch& tmp,
                       int lane, bool valid) {
    const float* v = state.transformed;
    const float* pq = state.pq;
    const int c = lane&3, ch = lane>>2, b = lane&7;
    float inv0 = state.inv_div[0], invp = state.inv_div[1];
    float scalar = 0.0f;
    if (lane < 24) {
        int r = b>>2, axis = lane>>3;
        float u = dot3(q_row(pq+PQ_STRIDE*r,axis),column(v,c));
        float du = 2.0f*g[52+b]*u;
        #pragma unroll
        for (int i=0; i<4; ++i)
            if (i<=c) du += g[28+2*tri4_pack_ordered(i,c)+r]*(i==c ? c112 : c112_s2)*v[4*axis+i];
        tmp.u[axis][b] = u;
        tmp.du[axis][b] = du;
    } else {
        scalar = g[b]*(red[32+b]*inv0);
        if (valid) out[32+b] = g[b]*inv0;
    }
    scalar = sum_8(scalar,0xffffffffu);
    if (valid && lane==24) out[40] = (g[60]-scalar*inv0)*(0.5f*inv0);
    __syncwarp(0xffffffffu);

    if (lane < 12) {
        float gv = 0.0f;
        #pragma unroll
        for (int j=0; j<4; ++j)
            gv += (c==j ? 2.0f : rt2)*g[8+tri4_pack_sym(c,j)]*v[4*ch+j];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            if (c<=j) {
                int k = 28+2*tri4_pack_ordered(c,j);
                float scale = c==j ? c112 : c112_s2;
                gv += g[k]*scale*tmp.u[ch][j];
                gv += g[k+1]*scale*tmp.u[ch][j+4];
            }
        }
        gv += dot3(q_row(pq,ch),tmp.grad(c)) + dot3(q_row(pq+PQ_STRIDE,ch),tmp.grad(c+4));
        tmp.vt[lane] = gv;
    } else if (lane < 22) {
        int r = lane>=17, comp = lane-12-5*r;
        float pp,mix,qq;
        cubic_grad(comp,pq,pp,mix,qq);
        float gp = 0.0f;
        #pragma unroll
        for (int j=0; j<4; ++j) gp += q_grad(comp,tmp.grad(4*r+j),column(v,j));
        fvec4 gb;
        if constexpr (Stride == 1) gb = *reinterpret_cast<const fvec4*>(g.data+48);
        else gb = fvec4{g[48],g[49],g[50],g[51]};
        if (!r) gp += 3.0f*gb.x*pp + 2.0f*(gb.y*rt3)*mix + (gb.z*rt3)*qq;
        else gp += (gb.y*rt3)*pp + 2.0f*(gb.z*rt3)*mix + 3.0f*gb.w*qq;
        tmp.gpq[r][comp] = gp;
    }
    __syncwarp(0xffffffffu);
    if (lane >= 12) {
        const float* wp = rw.wp2[c+((c&2) ? 2 : 0)];
        float gt = tmp.gpq[0][ch-3]*wp[0] + tmp.gpq[1][ch-3]*wp[1];
        #pragma unroll
        for (int j=0; j<4; ++j)
            gt += (c==j ? 2.0f : rt2)*g[18+tri4_pack_sym(c,j)]*v[4*ch+j];
        tmp.vt[lane] = gt;
    }
    __syncwarp(0xffffffffu);
    const float* a = rw.a[ch<3 ? 0 : 1][c+(c>>1)];
    const float* t = tmp.vt+4*ch;
    float dm = t[0]*a[0] + t[1]*a[1] + t[2]*a[2] + t[3]*a[3];
    if (valid) out[lane] = dm*invp;
    __syncwarp(0xffffffffu);
    tmp.vt[lane] = dm;
    __syncwarp(0xffffffffu);
    float proj = 0.0f;
    if (lane < 8) {
        #pragma unroll
        for (int j=0; j<4; ++j) proj += tmp.vt[4*b+j]*(red[4*b+j]*invp);
        if (valid && lane>=2) out[40+lane] = 0.0f;
    }
    proj = sum_8(proj,0xffffffffu);
    if (valid && !lane) out[41] = (g[61]-proj*invp)*(0.5f*invp);
}

#ifdef V7_W19_READOUT
template<int B>
DEVICE void reverse_ns(gfloat* out, int base, int n, const ROWeights& rw,
                       const float (&red)[B][48], const ROStateCompact (&states)[B],
                       float* plane, WaveScratch (&scratch)[B], int warp, int lane);
#endif

template<int B> struct alignas(16) NsTile {
    static_assert(B == 4, "one vector per column");
    ROWeights rw;
    ROStateCompact states[B];
    fvec4 s_act[96];
    union {
        fvec4 s_d0[96];
        WaveScratch wave[B];
    };
};
static_assert(sizeof(NsTile<4>) == 4176, "NS base LMS");

template<int K, int Pitch>
DEVICE void ns_gemm(const fvec4* __restrict__ act, const gvec4* __restrict__ wp, fvec4& acc) {
    fvec4 q = *wp;
    // Wave 13 NS12 lookahead uses the verified PK4 guard.
    #pragma unroll 2
    for (int t=0; t<K/4; ++t) {
        fvec4 next = wp[(t+1)*Pitch];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            fvec4 a = act[4*t+j];
            #pragma unroll
            for (int b=0; b<4; ++b) acc[b] = fmaf(a[b],q[j],acc[b]);
        }
        q = next;
    }
}

template<int K, int Pitch, int Parts>
DEVICE void product(const fvec4* act, const gvec4* weights, int col, int kw,
                    fvec4 (&s_kpart)[Parts-1][96], fvec4& acc) {
    if (col<Pitch) {
        constexpr int size = K/Parts;
        const gvec4* wp = weights+kw*(size/4)*Pitch+col;
        if (kw) acc = fvec4{};
        // F0's two pad channels are zero in both the features and PK4.
        ns_gemm<size,Pitch>(act+kw*size,wp,acc);
        if (kw) s_kpart[kw-1][col] = acc;
    }
    __syncthreads_lm();
    if (!kw && col<Pitch) {
        acc += s_kpart[0][col];
        acc += s_kpart[1][col]+s_kpart[2][col];
    }
}

template<int Parts, bool Energy>
DEVICE void ns_body(NsTile<4>& tile, fvec4 (&s_kpart)[Parts-1][96], double (&s_ew)[4][4],
                    const gint32* types, const gfloat* a1, const gfloat* a2, const gfloat* wp2,
                    const gfloat* b0_type, const gfloat* fb1, const gfloat* fb2, const gfloat* fw3,
                    const gdouble* out_bias, const float (&red)[4][48], gfloat* g_red, gdouble* atom_e,
                    const gvec4* fw0_pk4, const gvec4* fw1_pk4, const gvec4* fw2_pk4,
                    const gvec4* fw2_t_pk4, const gvec4* fw1_t_pk4, const gvec4* fw0_t64_pk4,
                    float fb3, float mean0, float meanp, int N, int T) {
    static_assert(Parts == 4, "NS12");
    const int tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const int nw = warp%3, kw = warp/3, col = 32*nw+lane;
#ifdef V7_W19_READOUT
    const int base = 4*blockIdx.x;
#else
    const int base = 4*blockIdx.x, i = base+warp, safe = i<N ? i : base;
#endif

    if (!warp) tile.rw.load(a1,a2,wp2,lane);
    __syncthreads_lm();
    float* plane = reinterpret_cast<float*>(tile.s_act);
    if (warp<4)
        wave32_fwd<4>(tile.rw,red[warp],tile.states[warp],Features<4>{plane+warp},mean0,meanp,lane);
    fvec4 acc{}, d1{};
    if (!kw) {
        #pragma unroll
        for (int b=0; b<4; ++b) {
            int ti = base+b<N ? clamp_type(types[base+b],T) : 0;
            acc[b] = b0_type[96*ti+col];
        }
    }
    __syncthreads_lm();

    product<64,96,Parts>(tile.s_act,fw0_pk4,col,kw,s_kpart,acc);
    if (!kw) {
        fvec4 h, ds;
        #pragma unroll
        for (int b=0; b<4; ++b) {
            float d;
            h[b] = silu(acc[b],d);
            ds[b] = d;
            acc[b] = fb1[col];
        }
        tile.s_act[col] = h;
        tile.s_d0[col] = ds;
    }
    __syncthreads_lm();

    product<96,96,Parts>(tile.s_act,fw1_pk4,col,kw,s_kpart,acc);
    if (!kw) {
        fvec4 h = tile.s_act[col];
        #pragma unroll
        for (int b=0; b<4; ++b) {
            float d;
            h[b] += silu(acc[b],d);
            d1[b] = d;
            acc[b] = fb2[col];
        }
        tile.s_act[col] = h;
    }
    __syncthreads_lm();

    product<96,96,Parts>(tile.s_act,fw2_pk4,col,kw,s_kpart,acc);
    // The FP64 head reuses the split-K scratch between F2 and B2.
    if constexpr (Energy) __syncthreads_lm();
    if (!kw) {
        float w3 = fw3[col];
        fvec4 gz;
        #pragma unroll
        for (int b=0; b<4; ++b) {
            float d;
            float h = silu(acc[b],d);
            gz[b] = w3*d;
            acc[b] = w3;
            if constexpr (Energy) {
                float h2 = h+tile.s_act[col][b];
                double e = wsum64_3arg(double(h2)*double(w3));
                if (!lane) s_ew[b][nw] = e;
            }
        }
        tile.s_act[col] = gz;
    }
    __syncthreads_lm();
    if constexpr (Energy) {
        if (tid<4 && base+tid<N) {
            int ti = clamp_type(types[base+tid],T);
            atom_e[base+tid] = (s_ew[tid][0]+s_ew[tid][1]+s_ew[tid][2])+double(fb3)+out_bias[ti];
        }
        __syncthreads_lm();
    }

    // Keep the unscaled B2 result as the B1 residual seed.
    product<96,96,Parts>(tile.s_act,fw2_t_pk4,col,kw,s_kpart,acc);
    if (!kw) tile.s_act[col] = acc*d1;
    __syncthreads_lm();
    product<96,96,Parts>(tile.s_act,fw1_t_pk4,col,kw,s_kpart,acc);
    if (!kw) {
        tile.s_act[col] = acc*tile.s_d0[col];
        acc = fvec4{};
    }
    __syncthreads_lm();
    product<96,64,Parts>(tile.s_act,fw0_t64_pk4,col,kw,s_kpart,acc);
    if (!kw && col<64) tile.s_act[col] = acc;
    __syncthreads_lm();
#ifdef V7_W19_READOUT
    reverse_ns<4>(g_red,base,N,tile.rw,red,tile.states,plane,tile.wave,warp,lane);
#else
    if (warp<4)
        wave32_bwd<4>(g_red+48*safe,tile.rw,red[warp],tile.states[warp],Features<4>{plane+warp},
                      tile.wave[warp],lane,i<N);
#endif
}
} // namespace

namespace lowreg {
// One lane's K1 state. All 32 lanes execute every shuffle, even on a partial tile.
struct Moments {
    Angular h0, h1, h2, h3, h4, h5, h6, h7;
    fvec4 lo, hi;
    float den, den2;

    DEVICE void add(bool keep, fvec4 rec, const gvec4* spline, const float* scale,
                    const float* bias, int lane, [[maybe_unused]] int ns) {
        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (keep) {
            float dx = rec.x, dy = rec.y, dz = rec.z;
            int tj = __float_as_int(rec.w);
            float r = __musa_sqrt_f(dx*dx + dy*dy + dz*dz + 1.0e-14f);
            float inv = __musa_rcp_rn_f(r);
            ux = dx*inv; uy = dy*inv; uz = dz*inv;
            float unused, e = radial(r, unused), e2 = e*e;
            den += e2; den2 += e2*e2;
            float s;
            int bin = spline_bin_and_s(r, s);
#ifdef V7_NS12_STRIDED
            const int stride = 1 + (ns >> 16);
#else
            constexpr int stride = 1;
#endif
            b = accumulate(spline, bin, s, e, scale+8*tj, bias+8*tj, lo, hi, stride);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        h0.add(ux, a, c, f, g);
        h1.add(uy, a, c, f, g);
        h2.add(uz, a, c, f, g);
        h3.add(harmonic_lane(3, ux, uy, uz), a, c, f, g);
        h4.add(harmonic_lane(4, ux, uy, uz), a, c, f, g);
        h5.add(harmonic_lane(5, ux, uy, uz), a, c, f, g);
        h6.add(harmonic_lane(6, ux, uy, uz), a, c, f, g);
        h7.add(harmonic_lane(7, ux, uy, uz), a, c, f, g);
    }

    DEVICE void fold(float* red, int lane) const {
        float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
        float density = fold_pair_xor<1>(den, den2, lane);
        density += __shfl_xor_sync(0xffffffffu, density, 2);
        density += __shfl_xor_sync(0xffffffffu, density, 4);
        float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
        float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
        float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
        float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
        float u = fold_pair_xor<8>(r0, r1, lane);
        float v = fold_pair_xor<8>(r2, r3, lane);
        float sd = fold_pair_xor<8>(s, density, lane);
        float angular = fold_pair_xor<16>(u, v, lane);
        red[lane] = angular;
        sd += __shfl_xor_sync(0xffffffffu, sd, 16);
        if (lane < 16) red[lane+32] = lane < 10 ? sd : 0.0f;
    }
};

template<int Cols, int Rows=4>
struct alignas(16) Tables {
    double s_shifts[84];
    float scale[Rows][Cols], bias[Rows][Cols];

    DEVICE int stage(int a, int sub_lane, int i, int n, int types, int cap, int ns,
                     const gint32* type, const int* cnt, const double* shifts,
                     const gfloat* sc, const gfloat* sh, int* err) {
        int t = threadIdx.x;
        if (ns <= 27 && t < 3*ns) s_shifts[t] = shifts[t];
        int ti = i < n ? type[i] : 0;
        int count = i < n ? cnt[i] : 0;
        if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
            if (!sub_lane && err != nullptr) atomicMax(err, 1);
            ti = count = 0;
        }
        if (sub_lane < 32) {
            for (int k=sub_lane; k<8*types; k+=32) {
                scale[a][k] = sc[ti*types*8+k];
                bias[a][k] = sh[ti*types*8+k];
            }
        }
        __syncthreads_lm();
        return count;
    }

    // Validate both indices before any indirect load. Round to FP32 only
    // after testing the original FP64 displacement against the cutoff.
    DEVICE bool edge(Word raw, bool live, const double* x, const gint32* type,
                     const double* shifts, int n, int types, int ns, int* err,
                     double xi, double yi, double zi, fvec4& rec) const {
        if (!live) return false;
        int j = raw >> 10, sid = raw & 1023;
        if (j >= n || sid >= ns) {
            if (err != nullptr) atomicMax(err, 1);
            return false;
        }
        int s = 3*sid;
        double dx = (x[3*j]-xi) + (ns <= 27 ? s_shifts[s] : shifts[s]);
        double dy = (x[3*j+1]-yi) + (ns <= 27 ? s_shifts[s+1] : shifts[s+1]);
        double dz = (x[3*j+2]-zi) + (ns <= 27 ? s_shifts[s+2] : shifts[s+2]);
        double r2 = dx*dx + dy*dy + dz*dz;
        if (!(r2 > 0.0 && r2 <= 36.0)) return false;
        int tj = type[j];
        if (Word(tj) >= Word(types)) {
            if (err != nullptr) atomicMax(err, 1);
            tj = 0;
        }
        rec = fvec4{float(dx),float(dy),float(dz),__int_as_float(tj)};
        return true;
    }
};

template<int W>
struct alignas(16) MultiEdge {
    Tables<64> tab;
    // Alternating banks protect slow readers from next-round writers.
    int s_wcnt[2][4][4];
    int total[4];
    float s_red_part[4][W][48];
};

template<int Parts>
struct alignas(16) FusedNsTile {
    static constexpr int W = 3*Parts/4;
    struct Fit {
        NsTile<4> tile;
        union {
            fvec4 s_kpart[Parts-1][96];
            double s_ew[4][4];
        };
    };
    static_assert(sizeof(MultiEdge<W>)<=sizeof(Fit),
                  "register K1 fits in K2 scratch");
    union { MultiEdge<W> edge; Fit fit; };
    float red[4][48];
};
static_assert(sizeof(FusedNsTile<4>)==9552, "NS12 LMS");

template<int W>
DEVICE void multi_warp(MultiEdge<W>& edge, float (&red)[4][48],
                       const double* x, const gint32* types, const int* nbr, const int* cnt,
                       const double* shifts, const gfloat* scale, const gfloat* shift,
                       const gvec4* pairs, gint32* act_nbr, gint32* act_cnt, int* err,
                       int N, int T, unsigned cap, int ns) {
    static_assert(W == 3, "96 lanes per atom");
    const int warp = threadIdx.x>>5, lane = threadIdx.x&31;
    const int a = warp/W, subw = warp%W, sub_lane = 32*subw+lane;
    const int start = 4*blockIdx.x, i = start+a, pos = i<N ? 3*i : 0;
    const double xi = x[pos], yi = x[pos+1], zi = x[pos+2];
    const int64_t row = int64_t(i)*cap;
    const Word below = (1u<<lane)-1;
    auto& tab = edge.tab;
    const unsigned count = tab.stage(a,sub_lane,i,N,T,cap,ns,types,cnt,shifts,scale,shift,err);
    Moments acc{};
    int active = 0, bank = 0;
    // All warps, including tail atoms and empty rows, visit every CTA barrier.
    #pragma unroll 1
    for (unsigned base = 0; base < cap; base += 32*W) {
        unsigned p = base+sub_lane;
        Word raw = p<count ? Word(nbr[row+p]) : 0;
        fvec4 rec{};
        bool keep = tab.edge(raw,p<count,x,types,shifts,N,T,ns,err,xi,yi,zi,rec);
        Word mask = __ballot_sync(0xffffffffu,keep);
        auto& counts = edge.s_wcnt[bank][a];
        if (!lane) counts[subw] = __popc(mask);
        __syncthreads_lm();
        int w_off = 0, total = 0;
        #pragma unroll
        for (int s=0; s<W; ++s) {
            int c = counts[s];
            if (s<subw) w_off += c;
            total += c;
        }
        if (keep)
            act_nbr[row+active+w_off+__popc(mask & below)] = int(raw) | (__float_as_int(rec.w)<<24);
        active += total;
        bank ^= 1;
        if (mask) acc.add(keep,rec,pairs,tab.scale[a],tab.bias[a],lane,ns);
    }
    if (!sub_lane) edge.total[a] = active;
    acc.fold(edge.s_red_part[a][subw],lane);
    __syncthreads_lm();
    if (warp<4) {
        if (!lane && start+warp<N) act_cnt[start+warp] = edge.total[warp];
        #pragma unroll
        for (int j=lane; j<48; j+=32) {
            float sum = 0.0f;
            #pragma unroll
            for (int s=0; s<W; ++s) sum += edge.s_red_part[warp][s][j];
            red[warp][j] = sum;
        }
    }
    __syncthreads_lm();  // RED survives the switch from edge to fit.
}
} // namespace lowreg

namespace {
template<int Parts, bool Energy>
DEVICE void fused_ns(FUSED_ARGS) {
    __shared__ __align__(16) lowreg::FusedNsTile<Parts> tile;
    lowreg::multi_warp(tile.edge,tile.red,x,types,nbr,cnt,shifts,scale,shift,pairs,
                       desc_ptr<gint32*>(D,DESC_ACT_NBR),desc_ptr<gint32*>(D,DESC_ACT_CNT),
                       err,N,T,cap,ns);
    ns_body<Parts,Energy>(tile.fit.tile,tile.fit.s_kpart,tile.fit.s_ew,types,
                          desc_ptr<const gfloat*>(D,DESC_A1),desc_ptr<const gfloat*>(D,DESC_A2),
                          desc_ptr<const gfloat*>(D,DESC_WP2),desc_ptr<const gfloat*>(D,DESC_B0_TYPE),
                          desc_ptr<const gfloat*>(D,DESC_FB1),desc_ptr<const gfloat*>(D,DESC_FB2),
                          desc_ptr<const gfloat*>(D,DESC_FW3),desc_ptr<const gdouble*>(D,DESC_OUT_BIAS),
                          tile.red,desc_ptr<gfloat*>(D,DESC_G_RED),desc_ptr<gdouble*>(D,DESC_ATOM_E),
                          fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,fb3,mean0,meanp,N,T);
}
} // namespace

#define FUSED(NAME, NT, ...) \
extern "C" __global__ __launch_bounds__(NT) void NAME(FUSED_ARGS) { \
    __VA_ARGS__(FUSED_PASS); \
}
#if V7_GROUP == 3
FUSED(v7_k12_wave32_b4_e0, 128, fused<true,true,false>)
FUSED(v7_k12_wave32_b4_e1, 128, fused<true,true,true>)
FUSED(v7_k12_regd_b4_e0, 128, fused<false,false,false>)
FUSED(v7_k12_regd_b4_e1, 128, fused<false,false,true>)
FUSED(v7_k12_ns12_b4_e0, 384, fused_ns<4,false>)
FUSED(v7_k12_ns12_b4_e1, 384, fused_ns<4,true>)
FUSED(v7_k12_a08_regd_b4_e0, 128, fused<false,false,false,lowreg::A08Workspace>)
FUSED(v7_k12_a08_regd_b4_e1, 128, fused<false,false,true,lowreg::A08Workspace>)
#undef FUSED
#undef FUSED_PASS
#undef FUSED_ARGS
#endif

#if V7_GROUP == 3 || V7_GROUP == 5
template <int BLK_T, bool DO_VIRIAL, bool DO_BAOAB, bool IS_FINAL, bool Tape = false>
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
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS
) {
    static_assert(BLK_T == 64 && !(DO_BAOAB && DO_VIRIAL));
    constexpr int GROUPS = BLK_T / 32;
    int i = static_cast<int>(blockIdx.x);
    if (i >= N) return;
    int tid = static_cast<int>(threadIdx.x);
    int64_t i64 = static_cast<int64_t>(i);
    const int64_t row = i64 * CAP;
#ifdef V7_K3_STRIDED
    const int stride = 1 + (CAP >> 16);
    constexpr bool SymFencePairs = false;
#else
#ifdef V7_SYM_1TE_STRIDED
    const int stride = 1 + (CAP >> 16);
    constexpr bool SymFencePairs = false;
#else
    constexpr int stride = 1;
    constexpr bool SymFencePairs = K3FencePairs;
#endif
#endif

    const gfloat* __restrict__ SCALE8     = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const gfloat* __restrict__ SHIFT8     = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    const gvec4*  __restrict__ SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const gint32* __restrict__ ACT_NBR    = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const gint32* __restrict__ ACT_CNT    = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const gfloat* __restrict__ G_RED      = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    gdouble*      __restrict__ VIR_SOA    = DO_VIRIAL ? desc_ptr<gdouble*>(DESC, DESC_VIR_SOA) : nullptr;

    __shared__ __align__(16) float s_sc_ij[64];
    __shared__ __align__(16) float s_sh_ij[64];
    __shared__ __align__(16) float s_sc_ji[64];
    __shared__ __align__(16) float s_sh_ji[64];
    __shared__ __align__(16) float s_gi[48];
    __shared__ __align__(16) double s_f64[GROUPS][4];
    __shared__ __align__(16) double s_vw[DO_VIRIAL ? 2 : 1][12];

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
    __syncthreads_lm();

    double ax = 0.0, ay = 0.0, az = 0.0;
    double vw[9] = {};

    #pragma unroll 1
    for (int e = tid; e < act_cnt; e += BLK_T) {
        #pragma clang fp contract(off)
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
        float q = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f)));
        float r = __musa_sqrt_f(q);
        float inv = __musa_rcp_rn_f(r);
        float x = dx * inv; float y = dy * inv; float z = dz * inv;
        float uc = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
        float xx = 1.0f - uc;
        float u2 = uc * uc; float u3 = u2 * uc; float u4 = u2 * u2;
        float xx2 = xx * xx;
        float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
        float de = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

        float s;
        int bin = spline_bin_and_s(r, s);
        float s15 = 1.5f * s;
        float s2  = 2.0f * s;
        const gvec4* sp = SPLINE_TAB + bin * 8;
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j);
        int col = 8 * tj;

        auto channel = [&](int c, float& Ri, float& Rj, float& dAi, float& dAj) {
            #pragma clang fp contract(off)
            if (SymFencePairs && (c & 1)) asm volatile("" ::: "memory");
            fvec4 qc = sp[c * stride];
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float si = s_sc_ij[col + c], sj = s_sc_ji[col + c];
            Ri = fmaf(p, si, s_sh_ij[col + c]);
            Rj = fmaf(p, sj, s_sh_ji[col + c]);
            dAi = fmaf(de, Ri, env * si * dp);
            dAj = fmaf(de, Rj, env * sj * dp);
        };

        // Match E2c: reversing an edge swaps the two FP32 accumulators.
        float ci = 0.0f, cj = 0.0f;
        fvec4 js1 = gj[8 + stride];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k == 2) asm volatile("" ::: "memory");
            int c = 4 + k;
            float Ri, Rj, dAi, dAj;
            channel(c, Ri, Rj, dAi, dAj);
            ci = fmaf(s_gi[32 + c], dAi, ci);
            cj = fmaf(js1[k], dAj, cj);
        }
        fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j + 40);
        float dens = fmaf(2.0f * env, s_gi[40] + jd.x, (4.0f * (env * env * env)) * (s_gi[41] + jd.y));

        float Bi[4], Bj[4], dBi[4], dBj[4];
        if constexpr (SymFencePairs) asm volatile("" ::: "memory");
        fvec4 js0 = gj[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c == 0 || c == 2) asm volatile("" ::: "memory");
            float Ri, Rj, dAi, dAj;
            channel(c, Ri, Rj, dAi, dAj);
            float Ai = env * Ri;
            float Aj = env * Rj;
            ci = fmaf(s_gi[32 + c], dAi, ci);
            cj = fmaf(js0[c], dAj, cj);
            Bi[c]  = env * Ai;
            Bj[c]  = env * Aj;
            dBi[c] = fmaf(de, Ai, env * dAi);
            dBj[c] = fmaf(de, Aj, env * dAj);
        }
        float gc = ci + cj;
        gc = fmaf(dens, de, gc);

        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        const float sq3 = 1.7320508075688772f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            if (SymFencePairs || !(l & 1)) asm volatile("" ::: "memory");
            float h = harmonic_lane(l, x, y, z);
            fvec4 vi = *reinterpret_cast<const fvec4*>(s_gi + 4 * l);
            fvec4 vj = gj[l * stride];
            float di_b = fmaf(vi.x, Bi[0], fmaf(vi.y, Bi[1], fmaf(vi.z, Bi[2], vi.w * Bi[3])));
            float dj_b = fmaf(vj.x, Bj[0], fmaf(vj.y, Bj[1], fmaf(vj.z, Bj[2], vj.w * Bj[3])));
            float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
            float di_d = fmaf(vi.x, dBi[0], fmaf(vi.y, dBi[1], fmaf(vi.z, dBi[2], vi.w * dBi[3])));
            float dj_d = fmaf(vj.x, dBj[0], fmaf(vj.y, dBj[1], fmaf(vj.z, dBj[2], vj.w * dBj[3])));
            float dl = (l < 3) ? (di_d - dj_d) : (di_d + dj_d);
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
        double f0 = static_cast<double>(fmaf(gc, x, fmaf(-dot, x, gx) * inv));
        double f1 = static_cast<double>(fmaf(gc, y, fmaf(-dot, y, gy) * inv));
        double f2 = static_cast<double>(fmaf(gc, z, fmaf(-dot, z, gz) * inv));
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
    __syncthreads_lm();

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
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            fx_tot += s_f64[g][0]; fy_tot += s_f64[g][1]; fz_tot += s_f64[g][2];
        }
        k3_write_forces_or_baoab<DO_BAOAB, IS_FINAL, Tape>(
            i, i64, xi, yi, zi, fx_tot, fy_tot, fz_tot,
            FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
            KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
            SUB_STEP, ADVANCE_STEPS, BAOAB_FLAGS & 1, BAOAB_FLAGS & 2, BAOAB_FLAGS & 4, BAOAB_FLAGS
        );
    }
}

#endif

#if V7_GROUP == 3
// Four atoms per CTA for j20, two warps on one atom for j12.
#define E2C_BAOAB(NAME, IS_FINAL) BAOAB(NAME, 128, k3_opt_core<32, false, true, true, IS_FINAL>)
E2C_BAOAB(v7_k3_e2c_baoab_f0, false)
E2C_BAOAB(v7_k3_e2c_baoab_f1, true)
#undef E2C_BAOAB

EFV(v7_k3_sym_1te_efv_v0, 64, k3_spline_1te_core<64, false, false, false>)
EFV(v7_k3_sym_1te_efv_v1, 64, k3_spline_1te_core<64, true, false, false>)
#define SYM_1TE_BAOAB(NAME, IS_FINAL) BAOAB(NAME, 64, k3_spline_1te_core<64, false, true, IS_FINAL>)
SYM_1TE_BAOAB(v7_k3_sym_1te_baoab_f0, false)
SYM_1TE_BAOAB(v7_k3_sym_1te_baoab_f1, true)
#undef SYM_1TE_BAOAB

#elif V7_GROUP == 4 || V7_GROUP == 5 || V7_GROUP == 6
// W15-EDGE stores the rounded unit direction and radius together. K3
// reads the same radius for both the spline bin and the reciprocal.
constexpr int MAIL_CAP = 64;
constexpr int NO_SLOT = 127;
static_assert(MAIL_CAP <= NO_SLOT && NO_SLOT < 128, "7-bit slot field");

namespace lowreg {
#define K1_POINTERS \
    const double* __restrict__ x, const int* __restrict__ type, \
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts, \
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ spline, \
    gint32* __restrict__ act_nbr, gint32* __restrict__ act_cnt, gfloat* __restrict__ out, \
    int32_t* __restrict__ ERR_FLAG
#define K1_INPUTS x, type, nbr, cnt, shifts, sc, sh, spline, act_nbr, act_cnt, out, ERR_FLAG
#define K1_DIMS int n, int types, int cap, int ns

#define GEOM_K1_ARGS K1_POINTERS, gvec4* __restrict__ geom16, K1_DIMS

template<bool COMPACT, int MaxT, bool Owned = false, bool WriteGeom = true, bool Pack = false>
DEVICE void prepare_geom(GEOM_K1_ARGS) {
    static_assert(!Pack || Owned);
    constexpr bool WarpLocal = COMPACT && MaxT == 2;
    static_assert(MaxT == (COMPACT ? 2 : 3));
    constexpr int L = 32;
    constexpr int owners = 128/L;
    int t = threadIdx.x, w = t/L, lane = t & (L-1), i = blockIdx.x*owners + w;
    int ti = i < n ? type[i] : 0;
    int count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) atomicMax(ERR_FLAG, 1);
        ti = count = 0;
    }
    int row = i*cap, active = 0;
    const Word below = (1u << lane)-1;
    __shared__ __align__(16) fvec4 s_edge[4][128];
    __shared__ __align__(16) float scale[owners][8*MaxT];
    __shared__ __align__(16) float bias[owners][8*MaxT];
    if constexpr (WarpLocal) {
        // Publish initial scales before the scan. Shifts are direct FP64 reads.
        if (lane < 8*types) scale[w][lane] = sc[ti*types*8+lane];
        __syncthreads_lm();
    }
    // The host bounds CAP at 128 for the single-pass compact variant.
    if constexpr (COMPACT) {
        #pragma unroll 1
        for (int base = 0; base < count; base += 32) {
            int p = base + lane;
            Word raw = p < count ? Word(nbr[row+p]) : 0;
            Word base_raw = Owned ? raw & 0x00ffffffu : raw;
            int j = Pack ? int((raw >> 10) & 0x3fffu) : int(base_raw >> 10);
            int sid = Pack ? int(raw & 31u) : int(base_raw & 1023u);
            bool valid = p < count && j < n && sid < ns;
            if (p < count && !valid) atomicMax(ERR_FLAG, 1);
            D3 v{};
            if (valid) v = delta(x, shifts, i, j, sid);
            double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
            bool keep = r2 > 0.0 && r2 <= 36.0;
            Word mask = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                int tj = Pack ? int((raw >> 5) & 3u) : type[j];
                if (Word(tj) >= Word(types)) { atomicMax(ERR_FLAG, 1); tj = 0; }
                int dst = active + __popc(mask & below);
                int tag = tj;
                if constexpr (Owned) {
                    // Preserve every RED lane. Carry j, type and owner slot in the old type word.
                    int slot = int(raw >> 24);
                    tag = (tj << 24) | (j << 10) | slot;
                } else {
                    act_nbr[row+dst] = int(raw) | (tj << 24);
                }
                s_edge[w][dst] = fvec4{float(v.x), float(v.y), float(v.z), __int_as_float(tag)};
            }
            active += __popc(mask);
        }
        if (!Owned && !lane && i < n) act_cnt[i] = active;
        // The same 32 lanes consume s_edge[w], including empty tail warps.
        if constexpr (WarpLocal) __syncwarp(0xffffffffu);
        else __syncthreads_lm();
        count = active;
        active = 0;  // Owned counts only the emitted subset in the second pass.
    }
    if constexpr (WarpLocal) {
        if (lane < 8*types) bias[w][lane] = sh[ti*types*8+lane];
        __syncwarp(0xffffffffu);
    } else {
        for (int k = lane; k < 8*types; k += L) {
            scale[w][k] = sc[ti*types*8+k];
            bias[w][k] = sh[ti*types*8+k];
        }
        __syncthreads_lm();
    }

    // Park only the upper angular rows in LMS across spline loads.
    __shared__ __align__(16) Angular upper[4][128];
    gfloat* red = out + (i < n ? 48*i : 0);
    Angular h0{}, h1{}, h2{}, h3{};
    #pragma unroll
    for (int k = 0; k < 4; ++k) upper[k][t] = {};
    fvec4 lo{}, hi{};
    float den = 0, den2 = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        int dst = row + p;
        bool keep;
        float dx = 0, dy = 0, dz = 0;
        int tj = 0, tag = NO_SLOT;
        if constexpr (COMPACT) {
            // The last partial round still needs 32 lanes for the XOR folds.
            keep = p < count;
            if (keep) {
                fvec4 rec = s_edge[w][p];
                dx = rec.x; dy = rec.y; dz = rec.z;
                tag = __float_as_int(rec.w);
                tj = Owned ? tag >> 24 : tag;
            }
        } else {
            Word raw = p < count ? Word(nbr[row+p]) : 0;
            Word base_raw = Owned ? raw & 0x00ffffffu : raw;
            int j = Pack ? int((raw >> 10) & 0x3fffu) : int(base_raw >> 10);
            int sid = Pack ? int(raw & 31u) : int(base_raw & 1023u);
            bool valid = p < count && j < n && sid < ns;
            if (p < count && !valid) atomicMax(ERR_FLAG, 1);
            D3 v{};
            if (valid) v = delta(x, shifts, i, j, sid);
            double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
            keep = r2 > 0.0 && r2 <= 36.0;
            tj = keep ? (Pack ? int((raw >> 5) & 3u) : type[j]) : 0;
            if (Word(tj) >= Word(types)) { atomicMax(ERR_FLAG, 1); tj = 0; }
            if constexpr (Owned) {
                int slot = int(raw >> 24);
                tag = (tj << 24) | (j << 10) | slot;
            } else {
                tag = int(raw) | (tj << 24);
            }
            dx = float(v.x); dy = float(v.y); dz = float(v.z);
        }

        const bool emit = keep && (!Owned || (tag & 1023) < MAIL_CAP);
        if constexpr (Owned || !COMPACT) {
            Word omask = __ballot_sync(0xffffffffu, emit);
            if (emit) {
                dst = row + active + __popc(omask & below);
                act_nbr[dst] = tag;
            }
            active += __popc(omask);
        }

        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (keep) {
            #pragma clang fp contract(off)
            float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
            float inv = __musa_rcp_rn_f(r);
            ux = dx*inv; uy = dy*inv; uz = dz*inv;
            if (WriteGeom && emit) geom16[dst] = fvec4{ux, uy, uz, r};
            float unused, e = radial(r, unused), e2 = e*e;
            den += e2; den2 += e2*e2;
            float s;
            int bin = spline_bin_and_s(r, s);
            const int stride = 1 + (ns >> 16);
            b = accumulate(spline, bin, s, e, scale[w]+8*tj, bias[w]+8*tj, lo, hi, stride);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        h0.add(ux, a, c, f, g);
        h1.add(uy, a, c, f, g);
        h2.add(uz, a, c, f, g);
        h3.add(harmonic_lane(3, ux, uy, uz), a, c, f, g);
        #pragma unroll 1
        for (int l = 0; l < 4; ++l)
            upper[l][t].add(harmonic_lane(4+l, ux, uy, uz), a, c, f, g);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(0xffffffffu, density, 2);
    density += __shfl_xor_sync(0xffffffffu, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(upper[0][t].fold(lane), upper[1][t].fold(lane), lane);
    float r3 = fold_pair_xor<4>(upper[2][t].fold(lane), upper[3][t].fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane);
    float v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) red[lane] = angular;
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (i < n && lane < 16) red[lane+32] = lane < 10 ? sd : 0.0f;
    if constexpr (Owned || !COMPACT) {
        if (!lane && i < n) act_cnt[i] = active;
    }
}
} // namespace lowreg

#if V7_GROUP == 4
#define GEOM_K1(NAME, COMPACT, MAX_T) \
extern "C" __global__ __launch_bounds__(128) void NAME(GEOM_K1_ARGS) { \
    lowreg::prepare_geom<COMPACT, MAX_T>(K1_INPUTS, geom16, n, types, cap, ns); \
}
GEOM_K1(v7_k1_a08_geom16, true, 2)
GEOM_K1(v7_k1_lowreg_geom16, false, 3)
#undef GEOM_K1

#define P1_POINTERS \
    const gdouble* __restrict__ X_IN, const gint32* __restrict__ ATYPE, \
    const gdouble* __restrict__ SHIFTS, const gvec4* __restrict__ SPLINE_TAB, \
    const gint32* __restrict__ ACT_NBR, const gint32* __restrict__ ACT_CNT, \
    const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8, \
    const gfloat* __restrict__ G_RED, gdouble* __restrict__ FORCE_OUT, \
    gdouble* __restrict__ VIR_SOA
#define P1_DIMS int N, int T_ACT, int CAP, int NS

namespace edge {
constexpr int ALANES = 16, NT = 128, ATOMS_PER_CTA = NT / ALANES;

// The final partial CTA also executes the full-mask 8,4,2,1 sequence.
DEVICE double sum16(double x) {
    #pragma unroll
    for (int m = ALANES / 2; m; m >>= 1) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), m);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), m);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

template<int MaxT> struct alignas(16) Shared {
    double shifts[84];
    float gi[ATOMS_PER_CTA][48];
    fvec4 pad;  // W11b FiLM offset
    float s_scale[MaxT*MaxT][8], s_shift[MaxT*MaxT][8];
};
static_assert(sizeof(Shared<3>) + 16 == 2816);
} // namespace edge

#define GEOM_K3_ARGS P1_POINTERS, const gvec4* __restrict__ geom16, P1_DIMS
extern "C" __global__ __launch_bounds__(128) void v7_k3_s16_p1_geom16_v0(GEOM_K3_ARGS) {
    using namespace edge;
#ifdef V7_K3_STRIDED
    const int stride = 1 + (CAP >> 16);
#else
    constexpr int stride = 1;
#endif
    const int tid = threadIdx.x, aslot = tid / ALANES, alane = tid % ALANES;
    const int i = static_cast<int>(blockIdx.x) * ATOMS_PER_CTA + aslot;
    const bool active_atom = i < N;
    const int64_t i64 = active_atom ? i : 0;
    const int row = int(i64) * CAP;
    __shared__ __align__(16) Shared<3> film;
    auto& s_gi = film.gi;
    if (tid < 8 * T_ACT * T_ACT) {
        film.s_scale[tid / 8][tid % 8] = SCALE8[tid];
        film.s_shift[tid / 8][tid % 8] = SHIFT8[tid];
    }
    int act_cnt = 0, ti = 0;
    if (active_atom) {
        ti = ATYPE[i];
        if (Word(ti) >= Word(T_ACT)) ti = 0;
        for (int k = alane; k < 48; k += ALANES)
            s_gi[aslot][k] = G_RED[48 * i64 + k];
        int raw = ACT_CNT[i];
        act_cnt = raw < 0 ? 0 : (raw > CAP ? CAP : raw);
    }
    __syncthreads_lm();

    double ax = 0.0, ay = 0.0, az = 0.0;
    if (active_atom) {
        const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi[aslot]);
        const float* scalar = s_gi[aslot] + 32;
        const float gi40 = scalar[8], gi41 = scalar[9];
        #pragma unroll 1
        for (int e = alane; e < act_cnt; e += ALANES) {
            #pragma clang fp contract(off)
            Word ap = Word(ACT_NBR[row + e]);
            int j = (ap >> 10) & 16383u, sid = ap & 1023u, tj = ap >> 24;
            if (j >= N || sid >= NS) continue;
            if (tj >= T_ACT) tj = 0;
            const int64_t j64 = j;
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            fvec4 js0 = gj[8], js1 = gj[8 + stride];
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
            fvec4 packet = geom16[row + e];
            float x = packet.x, y = packet.y, z = packet.z, r = packet.w;
            float inv = __musa_rcp_rn_f(r);

            float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
            float xx  = 1.0f - uc;
            float u2  = uc * uc;
            float u3  = u2 * uc;
            float u4  = u2 * u2;
            float xx2 = xx * xx;
            float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
            float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

            float s;
            int bin = spline_bin_and_s(r, s);
            int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
            auto channel = [&](int c, float& Ri, float& Rj, float& dAi, float& dAj) {
                #pragma clang fp contract(off)
                fvec4 qc = SPLINE_TAB[8 * bin + c * stride];
                float dp = fmaf(fmaf(qc.w, 1.5f * s, qc.z), 2.0f * s, qc.y);
                float p = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float si = film.s_scale[ij][c];
                float sj = film.s_scale[ji][c];
                Ri = fmaf(p, si, film.s_shift[ij][c]);
                Rj = fmaf(p, sj, film.s_shift[ji][c]);
                dAi = fmaf(de, Ri, env * si * dp);
                dAj = fmaf(de, Rj, env * sj * dp);
            };
            float ci = 0.0f, cj = 0.0f;
            // The production schedule retires js1 and jd first (1+2+4 fences).
            auto tail = [&](int c, float adj) {
                float Ri, Rj, dAi, dAj;
                channel(c, Ri, Rj, dAi, dAj);
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(adj, dAj, cj);
            };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k == 2) asm volatile("" ::: "memory");
                tail(4 + k, js1[k]);
            }
            float env2 = env * env;
            float density = fmaf(2.0f * env, gi40 + jd.x, (4.0f * (env2 * env)) * (gi41 + jd.y));

            float Bi[4], Bj[4], dBi[4], dBj[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if ((c == 0 || c == 2)) asm volatile("" ::: "memory");
                float Ri, Rj, dAi, dAj;
                channel(c, Ri, Rj, dAi, dAj);
                float Ai = env * Ri;
                float Aj = env * Rj;
                ci = fmaf(scalar[c], dAi, ci);
                cj = fmaf(js0[c], dAj, cj);
                Bi[c]  = env * Ai;
                Bj[c] = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi);
                dBj[c] = fmaf(de, Aj, env * dAj);
            }
            float gc = ci + cj;
            gc = fmaf(density, de, gc);

            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            const float sq3 = 1.7320508075688772f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if ((l & 1) == 0) asm volatile("" ::: "memory");
                float h = harmonic_lane(l, x, y, z);
                fvec4 vi = s_gi_v4[l];
                fvec4 vj = gj[l * stride];
                float di_b = fmaf(vi.x, Bi[0], fmaf(vi.y, Bi[1], fmaf(vi.z, Bi[2], vi.w * Bi[3])));
                float dj_b = fmaf(vj.x, Bj[0], fmaf(vj.y, Bj[1], fmaf(vj.z, Bj[2], vj.w * Bj[3])));
                float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
                float di_d = fmaf(vi.x, dBi[0], fmaf(vi.y, dBi[1], fmaf(vi.z, dBi[2], vi.w * dBi[3])));
                float dj_d = fmaf(vj.x, dBj[0], fmaf(vj.y, dBj[1], fmaf(vj.z, dBj[2], vj.w * dBj[3])));
                float dl = (l < 3) ? (di_d - dj_d) : (di_d + dj_d);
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
            double f0 = static_cast<double>(fmaf(gc, x, fmaf(-dot, x, gx) * inv));
            double f1 = static_cast<double>(fmaf(gc, y, fmaf(-dot, y, gy) * inv));
            double f2 = static_cast<double>(fmaf(gc, z, fmaf(-dot, z, gz) * inv));
            ax += f0;
            ay += f1;
            az += f2;
        }
    }
    ax = sum16(ax);
    ay = sum16(ay);
    az = sum16(az);
    if (active_atom && alane == 0) {
        FORCE_OUT[3*i64] = ax;
        FORCE_OUT[3*i64+1] = ay;
        FORCE_OUT[3*i64+2] = az;
    }
}

extern "C" __global__ __launch_bounds__(128) void v7_k2_s1_step1_direct_e0(K2_P1_ARGS) {
    direct::s1<false>(K2_P1_PASS);
}
extern "C" __global__ __launch_bounds__(128) void v7_k2_s1_step1_direct_e1(K2_P1_ARGS) {
    direct::s1<true>(K2_P1_PASS);
}

#endif

// W15-OWNER. Reduce W3 * (h1 + SiLU(z2)) in double, with the same
// FP32 residual rounding and FP64 bias order as the split FIT head.
namespace {
template<int Warps, int B>
DEVICE void owner_energy(double (&sums)[B][4], const gint32* types, int base, int N,
                         int T, Desc D, float fb3) {
    __syncthreads_lm();
    const int b = threadIdx.x, i = base+b;
    if (b < B && i < N) {
        const int ti = clamp_type(types[i], T);
        double e = sums[b][0] + sums[b][1] + sums[b][2];
        if constexpr (Warps == 4) e += sums[b][3];
        auto atom_e = desc_ptr<gdouble*>(D, DESC_ATOM_E);
        auto out_bias = desc_ptr<const gdouble*>(D, DESC_OUT_BIAS);
        atom_e[i] = e + double(fb3) + out_bias[ti];
    }
}

// One raw tile per producer warp. Spare warps help with the shift cache
// and visit every CTA fence, but never index a nonexistent atom row.
struct alignas(16) Edge2 {
    lowreg::Tables<32,2> tab;
    int counts[2][4], total[4];
    float part[2][2][48];
};
static_assert(sizeof(Edge2)==2000, "672 + 512 + 32 + 16 + 768");

DEVICE void edge2(Edge2& e, float (&red)[2][48], const double* x, const gint32* types,
                  const int* nbr, const int* cnt, const double* shifts, const gfloat* scale,
                  const gfloat* shift, const gvec4* pairs, gint32* act_nbr, gint32* act_cnt,
                  int* err, int N, int T, int cap, int ns) {
    int t = threadIdx.x, w = t>>5, lane = t&31, a = w>>1, half_id = w&1;
    int i = 2*blockIdx.x+a, p = 32*half_id+lane;
    // stage() is a collective. Spare warps pass a valid row and no FiLM lanes.
    int count = e.tab.stage(w<4 ? a : 0,w<4 ? p : 64,w<4 ? i : N,
                            N,T,cap,ns,types,cnt,shifts,scale,shift,err);
    int row = i*cap;
    Word raw = p<count ? Word(nbr[row+p]) : 0;
    fvec4 rec{};
    bool keep = false;
    Word mask = 0;
    if (w<4) {
        int pos = i<N ? 3*i : 0;
        keep = e.tab.edge(raw,p<count,x,types,shifts,N,T,ns,err,
                          x[pos],x[pos+1],x[pos+2],rec);
        mask = __ballot_sync(0xffffffffu,keep);
        if (!lane) e.counts[a][half_id] = __popc(mask);
        // Zero both folds for an empty warp. Masked lanes still join all shuffles.
        lowreg::Moments m{};
        if (mask) m.add(keep,rec,pairs,e.tab.scale[a],e.tab.bias[a],lane,ns);
        m.fold(e.part[a][half_id],lane);
    }
    __syncthreads_lm();
    if (w<4) {
        int first = e.counts[a][0];
        if (keep) {
            int dst = (half_id ? first : 0) + __popc(mask & ((1u<<lane)-1));
            act_nbr[row+dst] = int(raw) | (__float_as_int(rec.w)<<24);
        }
        if (!p) e.total[a] = first+e.counts[a][1];
        if (p<48) red[a][p] = i<N ? e.part[a][0][p]+e.part[a][1][p] : 0.0f;
        if (!p && i<N) act_cnt[i] = e.total[a];
    }
    __syncthreads_lm();
}

struct alignas(16) OwnerFit {
    ROWeights rw;
    ROStateCompact states[2];
    fvec2 act[96];
    union { fvec2 other[96]; WaveScratch wave[2]; };
    union { fvec2 partial[96]; double sums[2][4]; };
};
struct alignas(16) OwnerTile {
    union { Edge2 edge; OwnerFit fit; };
    float red[2][48];
};
static_assert(sizeof(OwnerTile) == 3344, "NS6 LMS");

template<Layer L, bool ENERGY = false>
DEVICE void owner_layer(OwnerFit& s, const gvec4* weights, const gfloat* bias, const gfloat* w3,
                        const gint32* types, int base, int N, int T, int warp, int lane,
                        fvec2& d1, fvec2& gh1, Desc D = nullptr, float fb3 = 0.0f) {
    constexpr int B = 2, K = L==F0 ? 64 : 96, C = L==B0 ? 64 : 96, span = K/2;
    int part = warp/3, j = 32*(warp%3)+lane;
    fvec2 acc{};
    if (j<C) {
        if (!part) {
            if constexpr (L==F0) {
                #pragma unroll
                for (int b=0; b<B; ++b) {
                    int ti = base+b<N ? clamp_type(types[base+b],T) : 0;
                    acc[b] = bias[96*ti+j];
                }
            } else if constexpr (L==F1 || L==F2) {
                acc = (fvec2)bias[j];
            } else if constexpr (L==B2) {
                acc = (fvec2)w3[j];
            } else if constexpr (L==B1) {
                acc = gh1;
            }
        }
        const int start = (span/4)*part*C+j;
        #pragma unroll 2
        for (int t=0; t<span/4; ++t) {
            fvec4 q = weights[start+t*C];
            #pragma unroll
            for (int k=0; k<4; ++k) {
                fvec2 x = s.act[span*part+4*t+k];
                #pragma unroll
                for (int b=0; b<B; ++b) acc[b] = fmaf(x[b],q[k],acc[b]);
            }
        }
        if (part) s.partial[j] = acc;
    }
    __syncthreads_lm();
    if (!part && j<C) acc += s.partial[j];
    // Finish all reads of partial before reusing its storage for FP64 sums.
    if constexpr (ENERGY) __syncthreads_lm();
    if (!part && j<C) {
        if constexpr (L==F0 || L==F1 || L==F2) {
            fvec2 h, ds;
            #pragma unroll
            for (int b=0; b<B; ++b) {
                float d;
                h[b] = silu(acc[b],d);
                ds[b] = d;
                if constexpr (ENERGY) {
                    double sum = wsum64_3arg(double(h[b]+s.act[j][b])*double(w3[j]));
                    if (!lane) s.sums[b][warp] = sum;
                }
            }
            if constexpr (L==F0) {
                s.other[j] = ds;
                s.act[j] = h;
            } else if constexpr (L==F1) {
                d1 = ds;
                s.act[j] += h;
            } else {
                s.act[j] = ds*w3[j];
            }
        } else if constexpr (L==B2) {
            gh1 = acc;
            s.act[j] = gh1*d1;
        } else if constexpr (L==B1) {
            s.act[j] = acc*s.other[j];
        } else {
            s.act[j] = acc;
        }
    }
    if constexpr (ENERGY) owner_energy<3>(s.sums, types, base, N, T, D, fb3);
    __syncthreads_lm();
}

template<bool ENERGY, auto BuildEdges = edge2>
DEVICE void owner_ns6(FUSED_ARGS) {
    constexpr int B = 2;
    __shared__ __align__(16) OwnerTile tile;
    const int w = threadIdx.x>>5, lane = threadIdx.x&31;
    const int base = B*blockIdx.x, i = base+w;
    auto act_nbr = desc_ptr<gint32*>(D,DESC_ACT_NBR);
    auto act_cnt = desc_ptr<gint32*>(D,DESC_ACT_CNT);
    BuildEdges(tile.edge,tile.red,x,types,nbr,cnt,shifts,scale,shift,pairs,
          act_nbr,act_cnt,err,N,T,cap,ns);
    auto& s = tile.fit;
    s.rw.load(desc_ptr<const gfloat*>(D,DESC_A1),desc_ptr<const gfloat*>(D,DESC_A2),
              desc_ptr<const gfloat*>(D,DESC_WP2),threadIdx.x);
    __syncthreads_lm();
    float* plane = reinterpret_cast<float*>(s.act);
    if (w<B) {
        wave32_fwd<B>(s.rw,tile.red[w],s.states[w],Features<B>{plane+w},mean0,meanp,lane);
        if (i>=N) {
            __syncwarp(0xffffffffu);
            plane[B*lane+w] = plane[B*(32+lane)+w] = 0.0f;
        }
    }
    __syncthreads_lm();
    auto b0 = desc_ptr<const gfloat*>(D,DESC_B0_TYPE);
    auto b1 = desc_ptr<const gfloat*>(D,DESC_FB1);
    auto b2 = desc_ptr<const gfloat*>(D,DESC_FB2);
    auto w3 = desc_ptr<const gfloat*>(D,DESC_FW3);
    fvec2 d1{}, gh1{};
    owner_layer<F0>(s,fw0_pk4,b0,w3,types,base,N,T,w,lane,d1,gh1);
    owner_layer<F1>(s,fw1_pk4,b1,w3,types,base,N,T,w,lane,d1,gh1);
    owner_layer<F2,ENERGY>(s,fw2_pk4,b2,w3,types,base,N,T,w,lane,d1,gh1,D,fb3);
    owner_layer<B2>(s,fw2_t_pk4,nullptr,w3,types,base,N,T,w,lane,d1,gh1);
    owner_layer<B1>(s,fw1_t_pk4,nullptr,w3,types,base,N,T,w,lane,d1,gh1);
    owner_layer<B0>(s,fw0_t64_pk4,nullptr,w3,types,base,N,T,w,lane,d1,gh1);
#ifdef V7_W19_READOUT
    reverse_ns<B>(desc_ptr<gfloat*>(D,DESC_G_RED),base,N,s.rw,tile.red,s.states,
                  plane,s.wave,w,lane);
#else
    if (w<B) {
        auto out = desc_ptr<gfloat*>(D,DESC_G_RED);
        wave32_bwd<B>(out+48*(i<N ? i : base),s.rw,tile.red[w],s.states[w],
                      Features<B>{plane+w},s.wave[w],lane,i<N);
    }
#endif
}

struct alignas(16) Channel {
    fvec4 exchange[2][3][96];
    ROWeights rw;
    ROStateCompact states[4];
    fvec4 act[96];
#ifdef V7_W19_READOUT
    union { fvec4 d0[96]; WaveScratch wave[4]; };
#else
    union { fvec4 d0[96]; Scratch scratch[4]; };
#endif
    fvec4 d1[96];
    union { fvec4 gh1_seed[96]; double sums[4][4]; };
};
struct alignas(16) FusedChannel {
    union { lowreg::A08Workspace edge; Channel fit; };
    float red[4][48];
};
static_assert(sizeof(Channel)==16464 && sizeof(FusedChannel)==17232, "K1 overlay");

// Packed strip = source XOR destination. Strip zero stays in registers.
template<int Width>
DEVICE void publish(Channel& s, int epoch, int w, int col, fvec4 value) {
    constexpr int own = Width/4;
    int strip = col/own, offset = col%own;
    s.exchange[epoch][strip-1][(w^strip)*own+offset] = value;
}

template<int Width>
DEVICE fvec4 reduce(const Channel& s, int epoch, int w, int offset, fvec4 local) {
    int j = w*(Width/4)+offset;
    fvec4 a = s.exchange[epoch][0][j];
    fvec4 b = s.exchange[epoch][1][j];
    fvec4 c = s.exchange[epoch][2][j];
    // Undo the XOR permutation in warp-uniform order without materializing all 4 temporaries.
    if (w==0) return (local+a)+(b+c);
    if (w==1) return (a+local)+(c+b);
    if (w==2) return (b+c)+(local+a);
    return (c+b)+(a+local);
}

template<Layer L, bool ENERGY = false>
DEVICE void channel_layer(Channel& s, const gvec4* weights, const gfloat* bias, const gfloat* w3,
                          const gint32* types, int base, int N, int T, int w, int lane,
                          Desc D = nullptr, float fb3 = 0.0f) {
    constexpr int K = L==F0 ? 64 : 96, C = L==B0 ? 64 : 96;
    constexpr int span = K/4, own = C/4, groups = C/32, epoch = int(L)&1;
    fvec4 acc[groups] = {};
    const gvec4* wp = weights + (span/4)*w*C + lane;
    // Only this warp reads these channels. No other warp may replace them.
    #pragma unroll 2
    for (int t=0; t<span/4; ++t) {
        fvec4 q[groups];
        fetch_panel(wp+t*C,q);
        #pragma unroll
        for (int k=0; k<4; ++k) {
            fvec4 x = s.act[w*span+4*t+k];
            #pragma unroll
            for (int g=0; g<groups; ++g) {
                #pragma unroll
                for (int b=0; b<4; ++b) acc[g][b] = fmaf(x[b],q[g][k],acc[g][b]);
            }
        }
    }
    #pragma unroll
    for (int g=0; g<groups; ++g) {
        int col = g*32+lane;
        if (col>=own) publish<C>(s,epoch,w,col,acc[g]);
    }
    __syncthreads_lm();
    fvec4 h2{};
    #pragma unroll
    for (int g=0; g<(own+31)/32; ++g) {
        int offset = g*32+lane;
        if (offset<own) {
            int j = w*own+offset;
            fvec4 z = reduce<C>(s,epoch,w,offset,acc[g]);
            // REGD puts the bias and residual after the complete dot product.
            if constexpr (L==F0 || L==F1 || L==F2) {
                fvec4 h, ds;
                #pragma unroll
                for (int b=0; b<4; ++b) {
                    int ti = L==F0 && base+b<N ? clamp_type(types[base+b],T) : 0;
                    float d;
                    h[b] = silu(z[b]+bias[96*ti+j],d);
                    ds[b] = d;
                }
                if constexpr (L==F0) {
                    s.d0[j] = ds;
                    s.act[j] = h;
                } else if constexpr (L==F1) {
                    s.d1[j] = ds;
                    s.act[j] += h;
                } else {
                    if constexpr (ENERGY) h2 = h+s.act[j];
                    s.act[j] = ds*w3[j];
                }
            } else if constexpr (L==B2) {
                fvec4 gh1 = (fvec4)w3[j]+z;
                s.gh1_seed[j] = gh1;
                s.act[j] = gh1*s.d1[j];
            } else if constexpr (L==B1) {
                s.act[j] = (s.gh1_seed[j]+z)*s.d0[j];
            } else {
                s.act[j] = z;
            }
        }
    }
    if constexpr (ENERGY) {
        // All 32 lanes participate, including the eight outside this strip.
        float weight = lane < own ? w3[w*own+lane] : 0.0f;
        #pragma unroll
        for (int b=0; b<4; ++b) {
            double sum = wsum64_3arg(double(h2[b])*double(weight));
            if (!lane) s.sums[b][w] = sum;
        }
        // The B2 exchange fence precedes any writes to gh1_seed.
        owner_energy<4>(s.sums, types, base, N, T, D, fb3);
    }
    // The next exchange uses the other epoch. The next cross-warp
    // read of this epoch is separated from reuse by a full CTA fence.
    __syncwarp(0xffffffffu);
}

template<bool ENERGY>
DEVICE void channels(Channel& s, const gint32* types, const gfloat* b0,
                     const gfloat* b1, const gfloat* b2, const gfloat* w3,
                     const gvec4* f0, const gvec4* f1, const gvec4* f2,
                     const gvec4* r2, const gvec4* r1, const gvec4* r0,
                     int base, int N, int T, int w, int l, Desc D, float fb3) {
    __syncthreads_lm(); // RO -> F0
    channel_layer<F0>(s,f0,b0,w3,types,base,N,T,w,l);
    channel_layer<F1>(s,f1,b1,w3,types,base,N,T,w,l);
    channel_layer<F2,ENERGY>(s,f2,b2,w3,types,base,N,T,w,l,D,fb3);
    channel_layer<B2>(s,r2,nullptr,w3,types,base,N,T,w,l);
    channel_layer<B1>(s,r1,nullptr,w3,types,base,N,T,w,l);
    channel_layer<B0>(s,r0,nullptr,w3,types,base,N,T,w,l);
    __syncthreads_lm(); // B0 -> reverse RO, D0 is now scratch
}

template<bool ENERGY>
DEVICE void owner4(FUSED_ARGS) {
    __shared__ __align__(16) FusedChannel tile;
    int w = threadIdx.x>>5, l = threadIdx.x&31;
    int base = blockIdx.x*4, i = base+w;
    float* row = tile.red[w];
    lowreg::produce(x,types,nbr,cnt,shifts,scale,shift,pairs,
                    desc_ptr<gint32*>(D,DESC_ACT_NBR),desc_ptr<gint32*>(D,DESC_ACT_CNT),
                    err,N,T,cap,ns,tile.edge,row);
    __syncthreads_lm();
    auto& s = tile.fit;
    s.rw.load(desc_ptr<const gfloat*>(D,DESC_A1),desc_ptr<const gfloat*>(D,DESC_A2),
              desc_ptr<const gfloat*>(D,DESC_WP2),threadIdx.x);
    __syncthreads_lm();
    Features<4> f{reinterpret_cast<float*>(s.act)+w};
#ifdef V7_W19_READOUT
    wave32_fwd<4>(s.rw,row,s.states[w],f,mean0,meanp,l);
#else
    if (l<8) ro_fwd<1>(s.rw,row,s.states[w],f,mean0,meanp,l);
#endif
    if (i>=N) {
        __syncwarp(0xffffffffu);
        f[l] = f[32+l] = 0.0f;
    }
    channels<ENERGY>(s,types,desc_ptr<const gfloat*>(D,DESC_B0_TYPE),desc_ptr<const gfloat*>(D,DESC_FB1),
             desc_ptr<const gfloat*>(D,DESC_FB2),desc_ptr<const gfloat*>(D,DESC_FW3),
             fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,base,N,T,w,l,D,fb3);
#ifdef V7_W19_READOUT
    wave32_bwd<4>(desc_ptr<gfloat*>(D,DESC_G_RED)+48*(i<N ? i : base),
                  s.rw,row,s.states[w],f,s.wave[w],l,i<N);
#else
    if (l<8) ro_bwd<1>(desc_ptr<gfloat*>(D,DESC_G_RED),s.rw,i,l,N,s.states[w],f,s.scratch[w],row);
#endif
}

} // namespace

#if V7_GROUP == 4
FUSED(v7_k12_owner_ns6_b2_e0, 192, owner_ns6<false>)
FUSED(v7_k12_owner_ns6_b2_e1, 192, owner_ns6<true>)
FUSED(v7_k12_owner4_b4_e0, 128, owner4<false>)
FUSED(v7_k12_owner4_b4_e1, 128, owner4<true>)
#undef FUSED
#undef FUSED_PASS
#undef FUSED_ARGS
#endif
#endif
#elif V7_GROUP != 2
#error "compile with V7_GROUP=1..4 or include from group 5 or 6"
#endif
#endif
#if V7_GROUP == 5 || V7_GROUP == 6
namespace {
// Decide per row, including mixed CTAs. All six warps visit stage() and
// both CTA fences. Only the two-warp fallback touches counts and part.
DEVICE void edge2_s32(Edge2& e, float (&red)[2][48], const double* x, const gint32* types,
                  const int* nbr, const int* cnt, const double* shifts, const gfloat* scale,
                  const gfloat* shift, const gvec4* pairs, gint32* act_nbr, gint32* act_cnt,
                  int* err, int N, int T, int cap, int ns) {
    int t = threadIdx.x, w = t>>5, lane = t&31, a = w>>1, half_id = w&1;
    int i = 2*blockIdx.x+a, p = 32*half_id+lane;
    // stage() is a collective. Spare warps pass a valid row and no FiLM lanes.
    int count = e.tab.stage(w<4 ? a : 0,w<4 ? p : 64,w<4 ? i : N,
                            N,T,cap,ns,types,cnt,shifts,scale,shift,err);
    int row = i*cap;
    const bool single = count <= 32;
    Word raw = p<count ? Word(nbr[row+p]) : 0;
    fvec4 rec{};
    bool keep = false;
    Word mask = 0;
    if (w<4 && (!single || !half_id)) {
        int pos = i<N ? 3*i : 0;
        keep = e.tab.edge(raw,p<count,x,types,shifts,N,T,ns,err,
                          x[pos],x[pos+1],x[pos+2],rec);
        mask = __ballot_sync(0xffffffffu,keep);
        if (single) {
            if (keep) act_nbr[row+__popc(mask & ((1u<<lane)-1))] =
                int(raw) | (__float_as_int(rec.w)<<24);
            if (!lane && i<N) act_cnt[i] = __popc(mask);
        } else if (!lane) {
            e.counts[a][half_id] = __popc(mask);
        }
        lowreg::Moments m{};
        if (mask) m.add(keep,rec,pairs,e.tab.scale[a],e.tab.bias[a],lane,ns);
        m.fold(single ? red[a] : e.part[a][half_id],lane);
    }
    __syncthreads_lm();
    if (w<4 && !single) {
        int first = e.counts[a][0];
        if (keep) {
            int dst = (half_id ? first : 0) + __popc(mask & ((1u<<lane)-1));
            act_nbr[row+dst] = int(raw) | (__float_as_int(rec.w)<<24);
        }
        if (!p) e.total[a] = first+e.counts[a][1];
        if (p<48) red[a][p] = i<N ? e.part[a][0][p]+e.part[a][1][p] : 0.0f;
        if (!p && i<N) act_cnt[i] = e.total[a];
    }
    __syncthreads_lm();
}

} // namespace
#else
#undef EFV
#undef BAOAB
#undef DEVICE
#endif
