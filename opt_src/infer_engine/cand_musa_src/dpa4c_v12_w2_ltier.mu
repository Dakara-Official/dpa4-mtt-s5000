// Group 14. Helper-only includes, with the same FP policy as group 5.
static_assert(V7_GROUP == 14);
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

namespace ltier {
#define COMPACT_ARGS \
    const double* __restrict__ x, const int* __restrict__ type, \
    const int* __restrict__ nbr, const int* __restrict__ cnt, const double* __restrict__ shifts, \
    const gfloat* __restrict__ sc, const gfloat* __restrict__ sh, const gvec4* __restrict__ spline, \
    gint32* __restrict__ act_cnt, gfloat* __restrict__ out, int* __restrict__ err, \
    gvec4* __restrict__ geom16, K1_DIMS
#define COMPACT_PASS x, type, nbr, cnt, shifts, sc, sh, spline, act_cnt, out, err, geom16, n, types, cap, ns

// A raw type-0 tag for j < 8192 has a zero FP32 exponent. Carry the
// 26 payload bits in a finite normal word, including through LMS.
constexpr Word Marker = 0x3c000000u;
constexpr Word Payload = 0x03ffffffu;
constexpr Word Empty = 3u << 24;
static_assert((Marker & Payload) == 0 && NO_SLOT >= MAIL_CAP);

DEVICE void add10(lowreg::Angular& acc, float h, float a, float f, float cp, float gp) {
    float hp = __shfl_xor_sync(0xffffffffu, h, 1);
    float o0 = hp * cp;
    float o1 = hp * gp;
    acc.a += h * a + o0;
    acc.b += h * f + o1;
}

// W9 0-ULP 2-pass K1 with h7 in registers (0 CTA barriers, 3 empty fences):
//   A08-L (t2): 60r / 8,736 B / 0 bar / 3 fen (w9_k1_a08l_ref_h7reg)
//   A01-L (t3): 76r / 11,040 B / 0 bar / 3 fen (w9_k1_a01l_ilp4eo_h7reg)
DEVICE fvec4 accum_sline_ref(const gvec4* spline, int bin, float s, float e,
                             const float* sc, const float* sh, fvec4& lo, fvec4& hi) {
    fvec4 b{};
    #pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        const gvec4* sp = spline + 8 * bin + 2 * pair;
        float a0 = e * fmaf(lowreg::cubic(sp[0], s), sc[2 * pair],     sh[2 * pair]);
        asm volatile("" ::: "memory");
        float a1 = e * fmaf(lowreg::cubic(sp[1], s), sc[2 * pair + 1], sh[2 * pair + 1]);
        float u = lo.x + a0, v = lo.y + a1;
        lo = fvec4{lo.z, lo.w, hi.x, hi.y};
        hi = fvec4{hi.z, hi.w, u, v};
        if (pair < 2) b = fvec4{b.z, b.w, a0 * e, a1 * e};
    }
    return b;
}

DEVICE fvec4 accum_sline_ilp4_eo(const gvec4* spline, int bin, float s, float e,
                                 const fvec4* sc_eo, const fvec4* sh_eo, int stride, fvec4& lo, fvec4& hi) {
    const gvec4* sp = spline + 8 * bin;
    float b0, b2;
    {
        fvec4 sc = sc_eo[0], sh = sh_eo[0];
        fvec4 q0 = sp[0], q2 = sp[2], q4 = sp[4], q6 = sp[6];
        float a0 = e * fmaf(lowreg::cubic(q0, s), sc.x, sh.x);
        float a2 = e * fmaf(lowreg::cubic(q2, s), sc.y, sh.y);
        float a4 = e * fmaf(lowreg::cubic(q4, s), sc.z, sh.z);
        float a6 = e * fmaf(lowreg::cubic(q6, s), sc.w, sh.w);
        lo.x += a0; lo.z += a2; hi.x += a4; hi.z += a6;
        b0 = a0 * e; b2 = a2 * e;
    }
    asm volatile("" ::: "memory");
    {
        fvec4 sc = sc_eo[stride], sh = sh_eo[stride];
        fvec4 q1 = sp[1], q3 = sp[3], q5 = sp[5], q7 = sp[7];
        float a1 = e * fmaf(lowreg::cubic(q1, s), sc.x, sh.x);
        float a3 = e * fmaf(lowreg::cubic(q3, s), sc.y, sh.y);
        float a5 = e * fmaf(lowreg::cubic(q5, s), sc.z, sh.z);
        float a7 = e * fmaf(lowreg::cubic(q7, s), sc.w, sh.w);
        lo.y += a1; lo.w += a3; hi.y += a5; hi.w += a7;
        return fvec4{b0, a1 * e, b2, a3 * e};
    }
}

// W31 2x2 ILP split for A01-L t3: keeps ONLY 2 fvec4 spline loads live at once -> 63r (64 w/MP, +0.924us 5/5 0-ULP)!
DEVICE fvec4 accum_sline_ilp2_64r(const gvec4* spline, int bin, float s, float e,
                                  const fvec4* sc_eo, const fvec4* sh_eo, int stride, fvec4& lo, fvec4& hi) {
    const gvec4* sp = spline + 8 * bin;
    float b0, b1, b2, b3;
    {
        fvec4 sc = sc_eo[0], sh = sh_eo[0];
        fvec4 q0 = sp[0], q2 = sp[2];
        float a0 = e * fmaf(lowreg::cubic(q0, s), sc.x, sh.x);
        float a2 = e * fmaf(lowreg::cubic(q2, s), sc.y, sh.y);
        lo.x += a0; lo.z += a2; b0 = a0 * e; b2 = a2 * e;
        asm volatile("" ::: "memory");
        fvec4 q4 = sp[4], q6 = sp[6];
        float a4 = e * fmaf(lowreg::cubic(q4, s), sc.z, sh.z);
        float a6 = e * fmaf(lowreg::cubic(q6, s), sc.w, sh.w);
        hi.x += a4; hi.z += a6;
    }
    asm volatile("" ::: "memory");
    {
        fvec4 sc = sc_eo[stride], sh = sh_eo[stride];
        fvec4 q1 = sp[1], q3 = sp[3];
        float a1 = e * fmaf(lowreg::cubic(q1, s), sc.x, sh.x);
        float a3 = e * fmaf(lowreg::cubic(q3, s), sc.y, sh.y);
        lo.y += a1; lo.w += a3; b1 = a1 * e; b3 = a3 * e;
        asm volatile("" ::: "memory");
        fvec4 q5 = sp[5], q7 = sp[7];
        float a5 = e * fmaf(lowreg::cubic(q5, s), sc.z, sh.z);
        float a7 = e * fmaf(lowreg::cubic(q7, s), sc.w, sh.w);
        hi.y += a5; hi.w += a7;
    }
    return fvec4{b0, b1, b2, b3};
}

template<int MaxT, int C>
struct alignas(16) K1TileH7Reg {
    fvec4 edge[4][C];
    union {
        struct { float sc[4][8 * MaxT]; float sh[4][8 * MaxT]; } s1;
        struct { fvec4 sc4[4][MaxT][2]; fvec4 sh4[4][MaxT][2]; } s4;
    } f;
    lowreg::Angular upper[1];
};
static_assert(sizeof(K1TileH7Reg<2, 128>) + 16 == 8736);
static_assert(sizeof(K1TileH7Reg<3, 160>) + 16 == 11040);

// SMode: 0 = serial ref, 2 = ilp4_eo with mid-fence, 3 = W31/W32 ilp2_64r (t2 & t3)
template<int MaxT, int C, bool Dense, int SMode, bool NbrPipe = false>
DEVICE void k1_h7reg(COMPACT_ARGS) {
    using namespace lowreg;
    constexpr Word full = 0xffffffffu;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, i = blockIdx.x * 4 + w;
    if (types < 1 || Word(types) > Word(MaxT) || n < 1 || n > 16384 || ns < 1 || ns > 32 || cap < 1 || Word(cap) > Word(C)) {
        if (!t) atomicOr(err, 1);
        return;
    }
    const int stride = 1 + (cap >> 16);
    __shared__ __align__(16) K1TileH7Reg<MaxT, C> tile;
    const int64_t row = int64_t(i) * cap, center = i < n ? 3 * int64_t(i) : 0;
    int ti = i < n ? type[i] : 0, count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) atomicOr(err, 1);
        ti = count = 0;
    }
    if constexpr (SMode >= 2) {
        if (lane < 2 * types && lane < 2 * MaxT) {
            int tj0 = lane >> 1, eo = lane & 1;
            int off = 8 * (ti * types + tj0) + eo;
            tile.f.s4.sc4[w][tj0][eo] = fvec4{sc[off], sc[off + 2], sc[off + 4], sc[off + 6]};
            tile.f.s4.sh4[w][tj0][eo] = fvec4{sh[off], sh[off + 2], sh[off + 4], sh[off + 6]};
        }
    } else {
        if (lane < 8 * types && lane < 8 * MaxT) {
            int off = ti * types * 8 + lane;
            tile.f.s1.sc[w][lane] = sc[off];
            tile.f.s1.sh[w][lane] = sh[off];
        }
    }
    const double xi = x[center], yi = x[center + 1], zi = x[center + 2];
    const Word below = (1u << lane) - 1;
    int emitted = 0, staged = 0;
    Word raw_cur = (NbrPipe && lane < count) ? Word(nbr[row + lane]) : 0u;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        const int p = base + lane;
        Word raw = NbrPipe ? raw_cur : (p < count ? Word(nbr[row + p]) : 0u);
        if constexpr (NbrPipe) {
            int p_nxt = p + 32;
            raw_cur = (p_nxt < count) ? Word(nbr[row + p_nxt]) : 0u;
        }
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
        double r2 = v.x * v.x + v.y * v.y + v.z * v.z;
        bool keep = r2 > 0.0 && r2 <= 36.0;
        const int slot = raw >> 24;
        const Word tag = keep ? Word((tj << 24) | (j << 10) | slot) : Empty;
        fvec4 rec{float(v.x), float(v.y), float(v.z), __int_as_float(Marker | tag)};
        if constexpr (Dense) {
            Word mask = __ballot_sync(full, keep);
            if (keep) tile.edge[w][staged + __popc(mask & below)] = rec;
            staged += __popc(mask);
        } else {
            if (p < count) tile.edge[w][p] = rec;
        }
        bool send = keep && slot < MAIL_CAP;
        Word owners = __ballot_sync(full, send);
        if (send) geom16[row + emitted + __popc(owners & below)] = rec;
        emitted += __popc(owners);
    }
    if (!lane && i < n) act_cnt[i] = emitted;
    __syncwarp(full);

    const int stop = Dense ? staged : count;
    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    asm volatile("" ::: "memory");
    fvec4 lo{}, hi{};
    float den = 0.0f, den2 = 0.0f;
    #pragma unroll 1
    for (int base = 0; base < stop; base += 32) {
        int p = base + lane;
        fvec4 rec = p < stop ? tile.edge[w][p] : fvec4{};
        Word tag = p < stop ? (Word(__float_as_int(rec.w)) & Payload) : Empty;
        int tj = tag >> 24;
        bool keep = tj < types;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        fvec4 b{};
        if (keep) {
            #pragma clang fp contract(off)
            float dx = rec.x, dy = rec.y, dz = rec.z;
            float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
            float inv = __musa_rcp_rn_f(r);
            ux = dx * inv; uy = dy * inv; uz = dz * inv;
            float unused, e = radial(r, unused), e2 = e * e;
            den += e2; den2 += e2 * e2;
            float s;
            int bin = spline_bin_and_s(r, s);
            if constexpr (SMode == 0)
                b = accum_sline_ref(spline, bin, s, e, tile.f.s1.sc[w] + 8 * tj, tile.f.s1.sh[w] + 8 * tj, lo, hi);
            else if constexpr (SMode == 2)
                b = accum_sline_ilp4_eo(spline, bin, s, e, tile.f.s4.sc4[w][tj], tile.f.s4.sh4[w][tj], stride, lo, hi);
            else
                b = accum_sline_ilp2_64r(spline, bin, s, e, tile.f.s4.sc4[w][tj], tile.f.s4.sh4[w][tj], stride, lo, hi);
        }
        bool odd = lane & 1;
        float a = odd ? b.y : b.x, c = odd ? b.x : b.y;
        float f = odd ? b.w : b.z, g = odd ? b.z : b.w;
        float cp = __shfl_xor_sync(full, c, 1);
        float gp = __shfl_xor_sync(full, g, 1);
        add10(h0, ux, a, f, cp, gp);
        add10(h1, uy, a, f, cp, gp);
        add10(h2, uz, a, f, cp, gp);
        add10(h3, harmonic_lane(3, ux, uy, uz), a, f, cp, gp);
        add10(h4, harmonic_lane(4, ux, uy, uz), a, f, cp, gp);
        add10(h5, harmonic_lane(5, ux, uy, uz), a, f, cp, gp);
        add10(h6, harmonic_lane(6, ux, uy, uz), a, f, cp, gp);
        add10(h7, harmonic_lane(7, ux, uy, uz), a, f, cp, gp);
    }
    float s = fold_pair_xor<4>(scalar_fold(lo, lane), scalar_fold(hi, lane), lane);
    float density = fold_pair_xor<1>(den, den2, lane);
    density += __shfl_xor_sync(full, density, 2);
    density += __shfl_xor_sync(full, density, 4);
    float r0 = fold_pair_xor<4>(h0.fold(lane), h1.fold(lane), lane);
    float r1 = fold_pair_xor<4>(h2.fold(lane), h3.fold(lane), lane);
    float r2 = fold_pair_xor<4>(h4.fold(lane), h5.fold(lane), lane);
    asm volatile("" ::: "memory");
    float r3 = fold_pair_xor<4>(h6.fold(lane), h7.fold(lane), lane);
    float u = fold_pair_xor<8>(r0, r1, lane);
    float v = fold_pair_xor<8>(r2, r3, lane);
    float sd = fold_pair_xor<8>(s, density, lane);
    float angular = fold_pair_xor<16>(u, v, lane);
    if (i < n) out[48 * int64_t(i) + lane] = angular;
    sd += __shfl_xor_sync(full, sd, 16);
    if (i < n && lane < 16) out[48 * int64_t(i) + lane + 32] = lane < 10 ? sd : 0.0f;
}
} // namespace ltier

#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 1
extern "C" __global__ __launch_bounds__(128) void v12_k1_half_compact_e16_sline_t2(COMPACT_ARGS) {
    ltier::k1_h7reg<2, 128, true, 3, true>(COMPACT_PASS);
}
#endif
#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 2
extern "C" __global__ __launch_bounds__(128) void v12_k1_half_compact_e16_sline_t3(COMPACT_ARGS) {
    ltier::k1_h7reg<3, 160, false, 3, false>(COMPACT_PASS);
}
#endif

namespace ltier {
#define EDGE_INPUTS const gint32* __restrict__ ACT_CNT, const gfloat* __restrict__ SCALE8, \
    const gfloat* __restrict__ SHIFT8, const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16
#define EDGE_OUTPUTS double* __restrict__ local, gvec4* __restrict__ mail, int* __restrict__ err, \
    const int* __restrict__ rng_state, int n, int t_act, int cap, int epoch_offset
#define EDGE_PASS ACT_CNT, SCALE8, SHIFT8, G_RED, geom16, local, mail, err, rng_state, n, t_act, cap, epoch_offset

// Banked 7-fence padded row-major shared layout and force evaluator (A01-L s8).
template<int Lanes>
DEVICE void consume_v10(const gint32* ATYPE, const gvec4* SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    const int tid = threadIdx.x, lane = tid % Lanes, w = tid / Lanes;
    const int i = edge::atom<Lanes>();
    const int stride = 1 + (cap >> 16);
    const int epoch = rng_state[1] + epoch_offset;
    __shared__ __align__(16) edge::Shared<3,Lanes> film;
    if (tid < 8*t_act*t_act) {
        film.s_scale[tid/8][tid%8] = SCALE8[tid];
        film.s_shift[tid/8][tid%8] = SHIFT8[tid];
    }
    int count = 0, ti = 0;
    if (i < n) {
        ti = ATYPE[i];
        count = ACT_CNT[i];
        if (Word(ti) >= Word(t_act) || Word(count) > Word(cap)) {
            if (!lane) atomicOr(err, 1);
            ti = count = 0;
        }
        for (int k = lane; k < 48; k += Lanes)
            film.gi[w][k] = G_RED[48*int64_t(i)+k];
    }
    __syncthreads_lm();

    double ax = 0, ay = 0, az = 0;
    #pragma unroll 1
    for (int e = lane; e < count; e += Lanes) {
        #pragma clang fp contract(off)
        int at = i*cap + e;
        fvec4 q = geom16[at];
        Word bits = Word(__float_as_int(q.w)), tag = bits & Payload;
        int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
        if ((bits & ~Payload) != Marker || j >= n || slot >= MAIL_CAP || tj >= t_act) {
            atomicOr(err, 1);
            continue;
        }
        float r = __musa_sqrt_f(fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, 1.0e-14f))));
        float inv = __musa_rcp_rn_f(r);
        fvec4 packet{q.x*inv, q.y*inv, q.z*inv, r};
        const auto* gi = reinterpret_cast<const fvec4*>(film.gi[w]);
        auto f = edge::evaluate(film, gi, film.gi[w]+32, G_RED, SPLINE_TAB,
                                packet, j, ti, tj, t_act, stride);
        ax += double(f.x); ay += double(f.y); az += double(f.z);
        edge::send(mail, n, j, slot, f, epoch);
    }
    ax = edge::sum_lanes<Lanes>(ax);
    ay = edge::sum_lanes<Lanes>(ay);
    az = edge::sum_lanes<Lanes>(az);
    if (!lane && i < n) {
        local[3*i] = ax; local[3*i+1] = ay; local[3*i+2] = az;
    }
}

// Slim shared tile (drops 672 B unused shifts[]) + low-fence MLP force evaluator.
template<int Lanes> struct alignas(16) K3Shared {
    fvec4 gi[128 / Lanes][12];
    float s_scale[9][8], s_shift[9][8];
};
static_assert(sizeof(K3Shared<8>) == 3648 && sizeof(K3Shared<16>) == 2112 && sizeof(K3Shared<32>) == 1344);

template<int Lanes, int Fences>
DEVICE Force<float> evaluate_mlp(const K3Shared<Lanes>& film, const fvec4* s_gi_v4,
                                 const gfloat* G_RED, const gvec4* SPLINE_TAB, fvec4 packet,
                                 int64_t j64, int ti, int tj, int T_ACT, int stride) {
    #pragma clang fp contract(off)
    const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
    fvec4 js0 = gj[8], js1 = gj[8 + stride];
    fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
    fvec4 is1 = s_gi_v4[8 + stride];
    fvec4 id0 = s_gi_v4[8 + 2 * stride];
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
    float s15 = 1.5f * s, s2 = 2.0f * s;
    const gvec4* sp = SPLINE_TAB + 8 * bin;
    int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
    const fvec4* sc_ij = reinterpret_cast<const fvec4*>(film.s_scale[ij]);
    const fvec4* sh_ij = reinterpret_cast<const fvec4*>(film.s_shift[ij]);
    const fvec4* sc_ji = reinterpret_cast<const fvec4*>(film.s_scale[ji]);
    const fvec4* sh_ji = reinterpret_cast<const fvec4*>(film.s_shift[ji]);

    float ci = 0.0f, cj = 0.0f;
    {
        fvec4 sci = sc_ij[stride], shi = sh_ij[stride];
        fvec4 scj = sc_ji[stride], shj = sh_ji[stride];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[(4 + k) * stride];
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[k], sj = scj[k];
            float Ri = fmaf(p, si, shi[k]);
            float Rj = fmaf(p, sj, shj[k]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            ci = fmaf(is1[k], dAi, ci);
            cj = fmaf(js1[k], dAj, cj);
        }
    }
    float env2 = env * env;
    float density = fmaf(2.0f * env, id0.x + jd.x, (4.0f * (env2 * env)) * (id0.y + jd.y));

    if constexpr (Fences == 3) asm volatile("" ::: "memory");
    float Bi[4], Bj[4], dBi[4], dBj[4];
    {
        fvec4 is0 = s_gi_v4[8];
        fvec4 sci = sc_ij[0], shi = sh_ij[0];
        fvec4 scj = sc_ji[0], shj = sh_ji[0];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            fvec4 qc = sp[c * stride];
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[c], sj = scj[c];
            float Ri = fmaf(p, si, shi[c]);
            float Rj = fmaf(p, sj, shj[c]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            float Ai = env * Ri;
            float Aj = env * Rj;
            ci = fmaf(is0[c], dAi, ci);
            cj = fmaf(js0[c], dAj, cj);
            Bi[c]  = env * Ai;
            Bj[c]  = env * Aj;
            dBi[c] = fmaf(de, Ai, env * dAi);
            dBj[c] = fmaf(de, Aj, env * dAj);
        }
    }
    float gc = ci + cj;
    gc = fmaf(density, de, gc);

    if constexpr (Fences == 3) asm volatile("" ::: "memory");
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    const float sq3 = 1.7320508075688772f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        if constexpr (Fences == 3) {
            if (l == 4) asm volatile("" ::: "memory");
        }
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l * stride];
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}

template<int Lanes, int Fences>
DEVICE void consume_mlp(const gint32* ATYPE, const gvec4* SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    const int tid = threadIdx.x, lane = tid % Lanes, w = tid / Lanes;
    const int i = edge::atom<Lanes>();
    const int stride = 1 + (cap >> 16);
    const int epoch = rng_state[1] + epoch_offset;
    __shared__ __align__(16) K3Shared<Lanes> film;
    if (tid < 8*t_act*t_act) {
        film.s_scale[tid/8][tid%8] = SCALE8[tid];
        film.s_shift[tid/8][tid%8] = SHIFT8[tid];
    }
    int count = 0, ti = 0;
    if (i < n) {
        ti = ATYPE[i];
        count = ACT_CNT[i];
        if (Word(ti) >= Word(t_act) || Word(count) > Word(cap)) {
            if (!lane) atomicOr(err, 1);
            ti = count = 0;
        }
        const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48*int64_t(i));
        for (int k = lane; k < 12; k += Lanes)
            film.gi[w][k] = g_in[k];
    }
    __syncthreads_lm();

    double ax = 0, ay = 0, az = 0;
    const fvec4* gi = film.gi[w];
    #pragma unroll 1
    for (int e = lane; e < count; e += Lanes) {
        #pragma clang fp contract(off)
        int at = i*cap + e;
        fvec4 q = geom16[at];
        Word bits = Word(__float_as_int(q.w)), tag = bits & Payload;
        int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
        if ((bits & ~Payload) != Marker || j >= n || slot >= MAIL_CAP || tj >= t_act) {
            atomicOr(err, 1);
            continue;
        }
        float r = __musa_sqrt_f(fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, 1.0e-14f))));
        float inv = __musa_rcp_rn_f(r);
        fvec4 packet{q.x*inv, q.y*inv, q.z*inv, r};
        auto f = evaluate_mlp<Lanes, Fences>(film, gi, G_RED, SPLINE_TAB,
                                             packet, j, ti, tj, t_act, stride);
        ax += double(f.x); ay += double(f.y); az += double(f.z);
        edge::send(mail, n, j, slot, f, epoch);
    }
    ax = edge::sum_lanes<Lanes>(ax);
    ay = edge::sum_lanes<Lanes>(ay);
    az = edge::sum_lanes<Lanes>(az);
    if (!lane && i < n) {
        local[3*i] = ax; local[3*i+1] = ay; local[3*i+2] = az;
    }
}

DEVICE float dot4(fvec4 v, const float* b) {
    return fmaf(v.x, b[0], fmaf(v.y, b[1], fmaf(v.z, b[2], v.w * b[3])));
}

template<int Fences>
DEVICE Force<float> eval_k3_fast(
    const float (*s_scale)[8], const float (*s_shift)[8],
    const fvec4* s_gi_v4, const gfloat* G_RED, const gvec4* SPLINE_TAB,
    fvec4 raw_pkt, int j, int ti, int tj, int T_ACT, int stride
) {
    #pragma clang fp contract(off)
    const int64_t j64 = int64_t(j);
    const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
    fvec4 js0 = gj[8];
    fvec4 js1 = gj[8 + stride];
    fvec2 jd  = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
    fvec4 is1 = s_gi_v4[8 + stride];
    fvec4 id0 = s_gi_v4[8 + 2 * stride];

    float dx = raw_pkt.x, dy = raw_pkt.y, dz = raw_pkt.z;
    float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
    float inv = __musa_rcp_rn_f(r);
    float x = dx * inv, y = dy * inv, z = dz * inv;

    float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float xx  = 1.0f - uc;
    float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
    float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
    float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

    float s;
    int bin = spline_bin_and_s(r, s);
    float s15 = 1.5f * s, s2 = 2.0f * s;
    const gvec4* sp = SPLINE_TAB + 8 * bin;
    int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
    const fvec4* sc_ij = reinterpret_cast<const fvec4*>(s_scale[ij]);
    const fvec4* sh_ij = reinterpret_cast<const fvec4*>(s_shift[ij]);
    const fvec4* sc_ji = reinterpret_cast<const fvec4*>(s_scale[ji]);
    const fvec4* sh_ji = reinterpret_cast<const fvec4*>(s_shift[ji]);

    float ci = 0.0f, cj = 0.0f;
    {
        fvec4 sci = sc_ij[stride], shi = sh_ij[stride];
        fvec4 scj = sc_ji[stride], shj = sh_ji[stride];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[(4 + k) * stride];
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[k], sj = scj[k];
            float Ri = fmaf(p, si, shi[k]);
            float Rj = fmaf(p, sj, shj[k]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            ci = fmaf(is1[k], dAi, ci);
            cj = fmaf(js1[k], dAj, cj);
        }
    }
    float env2 = env * env;
    float density = fmaf(2.0f * env, id0.x + jd.x, (4.0f * (env2 * env)) * (id0.y + jd.y));

    if constexpr (Fences >= 2) asm volatile("" ::: "memory");
    float Bi[4], Bj[4], dBi[4], dBj[4];
    {
        fvec4 is0 = s_gi_v4[8];
        fvec4 sci = sc_ij[0], shi = sh_ij[0];
        fvec4 scj = sc_ji[0], shj = sh_ji[0];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            fvec4 qc = sp[c * stride];
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[c], sj = scj[c];
            float Ri = fmaf(p, si, shi[c]);
            float Rj = fmaf(p, sj, shj[c]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            float Ai = env * Ri;
            float Aj = env * Rj;
            ci = fmaf(is0[c], dAi, ci);
            cj = fmaf(js0[c], dAj, cj);
            Bi[c]  = env * Ai;
            Bj[c]  = env * Aj;
            dBi[c] = fmaf(de, Ai, env * dAi);
            dBj[c] = fmaf(de, Aj, env * dAj);
        }
    }
    float gc = ci + cj;
    gc = fmaf(density, de, gc);

    if constexpr (Fences >= 1) asm volatile("" ::: "memory");
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    const float sq3 = 1.7320508075688772f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        if constexpr (Fences >= 3) { if (l == 4) asm volatile("" ::: "memory"); }
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l * stride];
        fvec4 vj = gj[l * stride];
        float di_b = dot4(vi, Bi);
        float dj_b = dot4(vj, Bj);
        float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
        float di_d = dot4(vi, dBi);
        float dj_d = dot4(vj, dBj);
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}

// Certified bit-exact parallel warp-scan CTA-packed owner K3 (2 barriers, key_x reuse).
template<int Centers, int QCap> struct alignas(16) FastWScanTile {
    fvec4 gi[Centers][12];
    float s_scale[9][8], s_shift[9][8];
    uint32_t key_x[QCap];
    float fy[QCap], fz[QCap];
};
static_assert(sizeof(FastWScanTile<8, 256>) == 5184 && sizeof(FastWScanTile<16, 640>) == 11328);

template<int Lanes, int QCap, int Fences>
DEVICE void consume_ctapack(const gint32* ATYPE, const gvec4* SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    constexpr int Centers = 128 / Lanes;
    constexpr unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x, l = tid & 31, w = tid / Lanes, e0 = tid % Lanes;
    const int base_atom = blockIdx.x * Centers, i = base_atom + w;
    const int stride = 1 + (cap >> 16);
    const int epoch = rng_state[1] + epoch_offset;

    __shared__ __align__(16) FastWScanTile<Centers, QCap> tile;
    if (Word(t_act) > 3u) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    if (tid < 8 * t_act * t_act) {
        tile.s_scale[tid / 8][tid % 8] = SCALE8[tid];
        tile.s_shift[tid / 8][tid % 8] = SHIFT8[tid];
    }
    int cn = 0, ty = 0;
    if (l < Centers && base_atom + l < n) {
        cn = ACT_CNT[base_atom + l];
        ty = ATYPE[base_atom + l];
        if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) {
            if (tid < 32) atomicOr(err, 1);
            cn = ty = 0;
        }
    }
    int sum = cn;
    #pragma unroll
    for (int d = 1; d < Centers; d <<= 1) {
        int u = __shfl_sync(FULL, sum, (l - d) & 31);
        if (l >= d) sum += u;
    }
    const int count = __shfl_sync(FULL, cn, w);
    const int ti    = __shfl_sync(FULL, ty, w);
    const int start = __shfl_sync(FULL, sum, w) - count;
    const int total = __shfl_sync(FULL, sum, Centers - 1);
    const bool packed = (total <= QCap && cap <= 256);

    if (i < n) {
        const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
        #pragma unroll 1
        for (int k = e0; k < 12; k += Lanes) tile.gi[w][k] = g_in[k];
    }
    if (packed) {
        #pragma unroll 1
        for (int e = e0; e < count; e += Lanes) {
            tile.key_x[start + e] = unsigned(w) | (unsigned(e) << 4) | (unsigned(ti) << 12);
        }
    }
    __syncthreads_lm();

    double ax = 0.0, ay = 0.0, az = 0.0;
    const int loop_start = packed ? tid : e0;
    const int loop_end   = packed ? total : count;
    const int loop_step  = packed ? 128 : Lanes;
    #pragma unroll 1
    for (int q = loop_start; q < loop_end; q += loop_step) {
        int c = w, e = q, ti0 = ti;
        if (packed) {
            unsigned k = tile.key_x[q];
            c = int(k & 15u);
            e = int((k >> 4) & 255u);
            ti0 = int(k >> 12);
        }
        int atom_i = base_atom + c;
        fvec4 pkt = geom16[int64_t(atom_i) * cap + e];
        Word bits = Word(__float_as_int(pkt.w)), tag = bits & Payload;
        int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
        if ((bits & ~Payload) != Marker || j >= n || slot >= MAIL_CAP || tj >= t_act) {
            atomicOr(err, 1);
            if (packed) { tile.key_x[q] = 0u; tile.fy[q] = 0.0f; tile.fz[q] = 0.0f; }
            continue;
        }
        auto f = eval_k3_fast<Fences>(tile.s_scale, tile.s_shift, tile.gi[c], G_RED, SPLINE_TAB,
                                      pkt, j, ti0, tj, t_act, stride);
        if (packed) {
            tile.key_x[q] = unsigned(__float_as_int(f.x));
            tile.fy[q] = f.y;
            tile.fz[q] = f.z;
        } else {
            ax += double(f.x); ay += double(f.y); az += double(f.z);
        }
        edge::send(mail, n, j, slot, f, epoch);
    }
    if (packed) {
        __syncthreads_lm();
        #pragma unroll 1
        for (int e = e0; e < count; e += Lanes) {
            int q = start + e;
            ax += double(__int_as_float(int(tile.key_x[q])));
            ay += double(tile.fy[q]);
            az += double(tile.fz[q]);
        }
    }
    ax = edge::sum_lanes<Lanes>(ax);
    ay = edge::sum_lanes<Lanes>(ay);
    az = edge::sum_lanes<Lanes>(az);
    if (!e0 && i < n) {
        const int64_t i64 = int64_t(i);
        local[3 * i64] = ax; local[3 * i64 + 1] = ay; local[3 * i64 + 2] = az;
    }
}

// Certified bit-exact single-loop chunked warp-scan CTA-packed owner K3 (A01-L s8, 111r / 12304B / 4bar / 3fen).
template<int Centers, int QCap> struct alignas(16) ChunkWScanTile {
    fvec4 gi[Centers][12];
    float s_scale[9][8], s_shift[9][8];
    uint32_t key_x[QCap];
    float fy[QCap], fz[QCap];
    int start_s[Centers];
    int cnt_s[Centers];
    int ty_s[Centers];
};
static_assert(sizeof(ChunkWScanTile<16, 704>) <= 12304);

template<int Lanes, int QCap, int Fences>
DEVICE void consume_ctapack_chunk(const gint32* ATYPE, const gvec4* SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    constexpr int Centers = 128 / Lanes;
    constexpr unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int base_atom = blockIdx.x * Centers;
    const int stride = 1 + (cap >> 16);
    const int epoch = rng_state[1] + epoch_offset;

    if (t_act < 1 || Word(t_act) > 3u || cap < 1 || cap > QCap || n < 1 || n > 16384) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    __shared__ __align__(16) ChunkWScanTile<Centers, QCap> tile;
    if (tid < 8 * t_act * t_act) {
        tile.s_scale[tid / 8][tid % 8] = SCALE8[tid];
        tile.s_shift[tid / 8][tid % 8] = SHIFT8[tid];
    }

    int total = 0;
    {
        const int l = tid & 31, w = tid / Lanes, e0 = tid % Lanes;
        const int i = base_atom + w;
        int cn = 0, ty = 0;
        if (l < Centers && base_atom + l < n) {
            cn = ACT_CNT[base_atom + l];
            ty = ATYPE[base_atom + l];
            if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) {
                if (tid < 32) atomicOr(err, 1);
                cn = ty = 0;
            }
        }
        int sum = cn;
        #pragma unroll
        for (int d = 1; d < Centers; d <<= 1) {
            int u = __shfl_sync(FULL, sum, (l - d) & 31);
            if (l >= d) sum += u;
        }
        const int count = __shfl_sync(FULL, cn, w);
        const int ti    = __shfl_sync(FULL, ty, w);
        const int start = __shfl_sync(FULL, sum, w) - count;
        total = __shfl_sync(FULL, sum, Centers - 1);

        if (i < n) {
            const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
            #pragma unroll 1
            for (int k = e0; k < 12; k += Lanes) tile.gi[w][k] = g_in[k];
        }
        if (!e0) {
            tile.start_s[w] = start;
            tile.cnt_s[w] = count;
            tile.ty_s[w] = ti;
        }
        if (total <= QCap) {
            #pragma unroll 1
            for (int e = e0; e < count; e += Lanes) {
                tile.key_x[start + e] = unsigned(w) | (unsigned(ti) << 4) | (unsigned(e) << 8);
            }
        }
    }
    if (total > QCap) __syncthreads_lm();

    int c_lo = 0;
    #pragma unroll 1
    do {
        int c_hi = Centers;
        int chunk_total = total;
        if (total > QCap) {
            c_hi = c_lo;
            chunk_total = 0;
            #pragma unroll 1
            while (c_hi < Centers) {
                int c_next = tile.cnt_s[c_hi];
                if (chunk_total > 0 && chunk_total + c_next > QCap) break;
                chunk_total += c_next;
                ++c_hi;
            }
            const int w = tid / Lanes, e0 = tid % Lanes;
            if (w >= c_lo && w < c_hi) {
                const int rel_start = tile.start_s[w] - tile.start_s[c_lo];
                const int cnt_w = tile.cnt_s[w];
                const int ti_w = tile.ty_s[w];
                #pragma unroll 1
                for (int e = e0; e < cnt_w; e += Lanes) {
                    tile.key_x[rel_start + e] = unsigned(w) | (unsigned(ti_w) << 4) | (unsigned(e) << 8);
                }
            }
        }
        __syncthreads_lm();

        #pragma unroll 1
        for (int q = tid; q < chunk_total; q += 128) {
            unsigned k = tile.key_x[q];
            int c = int(k & 15u);
            int ti0 = int((k >> 4) & 15u);
            int e = int(k >> 8);
            int atom_i = base_atom + c;
            fvec4 pkt = geom16[int64_t(atom_i) * cap + e];
            Word bits = Word(__float_as_int(pkt.w)), tag = bits & Payload;
            int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
            if ((bits & ~Payload) != Marker || j >= n || slot >= MAIL_CAP || tj >= t_act) {
                atomicOr(err, 1);
                tile.key_x[q] = 0u; tile.fy[q] = 0.0f; tile.fz[q] = 0.0f;
                continue;
            }
            auto f = eval_k3_fast<Fences>(tile.s_scale, tile.s_shift, tile.gi[c], G_RED, SPLINE_TAB,
                                          pkt, j, ti0, tj, t_act, stride);
            tile.key_x[q] = unsigned(__float_as_int(f.x));
            tile.fy[q] = f.y;
            tile.fz[q] = f.z;
            edge::send(mail, n, j, slot, f, epoch);
        }
        __syncthreads_lm();

        {
            const int w = tid / Lanes, e0 = tid % Lanes;
            double ax = 0.0, ay = 0.0, az = 0.0;
            if (w >= c_lo && w < c_hi) {
                const int rel_start = tile.start_s[w] - (total > QCap ? tile.start_s[c_lo] : 0);
                const int cnt_w = tile.cnt_s[w];
                #pragma unroll 1
                for (int e = e0; e < cnt_w; e += Lanes) {
                    int q = rel_start + e;
                    ax += double(__int_as_float(int(tile.key_x[q])));
                    ay += double(tile.fy[q]);
                    az += double(tile.fz[q]);
                }
            }
            ax = edge::sum_lanes<Lanes>(ax);
            ay = edge::sum_lanes<Lanes>(ay);
            az = edge::sum_lanes<Lanes>(az);
            const int i = base_atom + w;
            if (w >= c_lo && w < c_hi && !e0 && i < n) {
                const int64_t i64 = int64_t(i);
                local[3 * i64] = ax; local[3 * i64 + 1] = ay; local[3 * i64 + 2] = az;
            }
        }
        c_lo = c_hi;
        if (c_lo < Centers) __syncthreads_lm();
    } while (c_lo < Centers);
}
// Zero-barrier 8-atom/warp shuffle64 SoA gather (bit-exact 0-ULP on f3 production step).
DEVICE double shuffle64(double x, int src) {
    int lo = __shfl_sync(0xffffffffu, __double2loint(x), src);
    int hi = __shfl_sync(0xffffffffu, __double2hiint(x), src);
    return __hiloint2double(hi, lo);
}

// W32 zero-barrier 64T software-pipelined 1-ahead prefetch gather (45r / 12B / 0bar / 0fen, 0-ULP).
template<int Threads>
DEVICE void k4_soa_w8_pipe_core(
    MD_STATE, double* __restrict__ force, MD_TAPE, const double* __restrict__ local,
    const gvec4* __restrict__ mail, const int* __restrict__ in_cnt, MD_DIMS, int epoch_offset
) {
    constexpr int AtomsPerCTA = Threads / 4;
    const int t = threadIdx.x;
    const int a = t & 7;
    const int stripe = (t & 31) >> 3;
    const int i = AtomsPerCTA * blockIdx.x + 8 * (t >> 5) + a;
    const int64_t i64 = int64_t(i);
    const int epoch = rng_state[1] + epoch_offset;
    const int64_t p_n = pitch(n);

    int count = (i < n) ? in_cnt[i] : 0;
    if (Word(count) > MAIL_CAP) {
        if (!stripe) atomicMax(flag, 4);
        count = 0;
    }
    Force<double> f{};
    if (stripe < count) {
        fvec4 cur = mail[int64_t(stripe) * p_n + i64];
        #pragma unroll 1
        for (int s = stripe + 4; s < count; s += 4) {
            fvec4 nxt = mail[int64_t(s) * p_n + i64];
            edge::add_packet(f, cur, epoch);
            cur = nxt;
        }
        edge::add_packet(f, cur, epoch);
    }
    #pragma unroll
    for (int m = 1; m < 4; ++m) {
        int src = a + 8 * m;
        double rx = shuffle64(f.x, src);
        double ry = shuffle64(f.y, src);
        double rz = shuffle64(f.z, src);
        if (stripe == 0) { f.x += rx; f.y += ry; f.z += rz; }
    }
    int fl = 0;
    if (stripe == 0 && i < n) {
        f.x += local[3 * i64]; f.y += local[3 * i64 + 1]; f.z += local[3 * i64 + 2];
        if (flags & (4 | 8)) {
            force[3 * i64] = f.x; force[3 * i64 + 1] = f.y; force[3 * i64 + 2] = f.z;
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

// Certified bit-exact 0-CTA-barrier pair-packed fvec4 FiLM G06-L K3_BAOAB (102r / 3856B / 0bar / 17fen).
DEVICE Force<float> eval_k3_pfilm_clean(
    const fvec4 (*s_film)[4], const fvec4* s_gi_v4, const gfloat* G_RED, const gvec4* SPLINE_TAB,
    fvec4 raw_pkt, int j, int ti, int tj, int T_ACT, int stride
) {
    #pragma clang fp contract(off)
    const int64_t j64 = int64_t(j);
    const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
    fvec4 js0 = gj[8];
    asm volatile("" ::: "memory");
    fvec4 js1 = gj[8 + stride];
    asm volatile("" ::: "memory");
    fvec2 jd  = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);

    float dx = raw_pkt.x, dy = raw_pkt.y, dz = raw_pkt.z;
    float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
    float inv = __musa_rcp_rn_f(r);
    float x = dx * inv, y = dy * inv, z = dz * inv;

    float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float xx  = 1.0f - uc;
    float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
    float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
    float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

    float s;
    int bin = spline_bin_and_s(r, s);
    float s15 = 1.5f * s, s2 = 2.0f * s;
    const gvec4* sp = SPLINE_TAB + 8 * bin;
    int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;

    float ci = 0.0f, cj = 0.0f;
    {
        fvec4 is1 = s_gi_v4[8 + stride];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (p > 0) asm volatile("" ::: "memory");
            fvec4 fi = s_film[ij][(2 + p) * stride];
            fvec4 fj = s_film[ji][(2 + p) * stride];
            {
                fvec4 qc = sp[(4 + 2 * p) * stride];
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float pv = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float Ri = fmaf(pv, fi.x, fi.z), Rj = fmaf(pv, fj.x, fj.z);
                ci = fmaf(is1[2 * p], fmaf(de, Ri, env * fi.x * dp), ci);
                cj = fmaf(js1[2 * p], fmaf(de, Rj, env * fj.x * dp), cj);
            }
            asm volatile("" ::: "memory");
            {
                fvec4 qc = sp[(5 + 2 * p) * stride];
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float pv = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float Ri = fmaf(pv, fi.y, fi.w), Rj = fmaf(pv, fj.y, fj.w);
                ci = fmaf(is1[2 * p + 1], fmaf(de, Ri, env * fi.y * dp), ci);
                cj = fmaf(js1[2 * p + 1], fmaf(de, Rj, env * fj.y * dp), cj);
            }
        }
    }
    float env2 = env * env;
    fvec4 id0 = s_gi_v4[8 + 2 * stride];
    float density = fmaf(2.0f * env, id0.x + jd.x, (4.0f * (env2 * env)) * (id0.y + jd.y));

    float Bi[4], Bj[4], dBi[4], dBj[4];
    {
        fvec4 is0 = s_gi_v4[8];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            asm volatile("" ::: "memory");
            fvec4 fi = s_film[ij][p * stride];
            fvec4 fj = s_film[ji][p * stride];
            {
                int c = 2 * p;
                fvec4 qc = sp[c * stride];
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float pv = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float Ri = fmaf(pv, fi.x, fi.z), Rj = fmaf(pv, fj.x, fj.z);
                float dAi = fmaf(de, Ri, env * fi.x * dp), dAj = fmaf(de, Rj, env * fj.x * dp);
                float Ai = env * Ri, Aj = env * Rj;
                ci = fmaf(is0[c], dAi, ci); cj = fmaf(js0[c], dAj, cj);
                Bi[c] = env * Ai; Bj[c] = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi); dBj[c] = fmaf(de, Aj, env * dAj);
            }
            asm volatile("" ::: "memory");
            {
                int c = 2 * p + 1;
                fvec4 qc = sp[c * stride];
                float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
                float pv = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
                float Ri = fmaf(pv, fi.y, fi.w), Rj = fmaf(pv, fj.y, fj.w);
                float dAi = fmaf(de, Ri, env * fi.y * dp), dAj = fmaf(de, Rj, env * fj.y * dp);
                float Ai = env * Ri, Aj = env * Rj;
                ci = fmaf(is0[c], dAi, ci); cj = fmaf(js0[c], dAj, cj);
                Bi[c] = env * Ai; Bj[c] = env * Aj;
                dBi[c] = fmaf(de, Ai, env * dAi); dBj[c] = fmaf(de, Aj, env * dAj);
            }
        }
    }
    float gc = fmaf(density, de, ci + cj);

    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    const float sq3 = 1.7320508075688772f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        asm volatile("" ::: "memory");
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l * stride];
        fvec4 vj = gj[l * stride];
        float di_b = dot4(vi, Bi);
        float dj_b = dot4(vj, Bj);
        float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
        float di_d = dot4(vi, dBi);
        float dj_d = dot4(vj, dBj);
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}

DEVICE void g06l_k3_s16_0bar_core(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ /*SHIFTS*/, const uint64_t* __restrict__ DESC,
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
    constexpr int Warps = 4, Centers = 8;
    const int tid = threadIdx.x, w = tid >> 5, wlane = tid & 31;
    const int lane = tid & 15, aslot = tid >> 4;
    const int i = blockIdx.x * Centers + aslot;
    if (T_ACT < 1 || Word(T_ACT) > 3u) { if (!tid && FLAG) atomicMax(FLAG, 4); return; }
    if (blockIdx.x * Centers + 2 * w >= N) return;
    const int stride = 1 + (CAP >> 16);
    const auto geom16 = desc_ptr<const gvec4*>(DESC, DESC_EDGE_DR);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const auto ACT_CNT = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const auto G_RED = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const auto sc = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const auto sh = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);

    __shared__ __align__(16) fvec4 s_gi[Centers][12];
    __shared__ __align__(16) fvec4 s_film[Warps][9][4];

    const int n_pairs = 4 * T_ACT * T_ACT;
    #pragma unroll 1
    for (int k = wlane; k < n_pairs; k += 32) {
        int pair = k >> 2, p0 = k & 3;
        int off = 8 * pair + 2 * p0;
        s_film[w][pair][p0] = fvec4{sc[off], sc[off + 1], sh[off], sh[off + 1]};
    }
    const int safe = i < N ? i : 0;
    if (i < N && lane < 12) {
        s_gi[aslot][lane] = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(safe))[lane];
    }
    __syncwarp(0xffffffffu);

    double ax = 0.0, ay = 0.0, az = 0.0;
    int ti = (i < N) ? clamp_type(ATYPE[safe], T_ACT) : 0;
    int count = (i < N) ? ACT_CNT[safe] : 0;
    if (count < 0) count = 0;
    if (count > CAP) count = CAP;
    const int64_t row = int64_t(safe) * CAP;

    if (i < N) {
        #pragma unroll 1
        for (int e = lane; e < count; e += 16) {
            fvec4 pkt = geom16[row + e];
            Word tag = Word(__float_as_int(pkt.w));
            int j = (tag >> 10) & 16383, sid = tag & 1023, tj = tag >> 24;
            if (j >= N || sid >= NS) continue;
            if (Word(tj) >= Word(T_ACT)) tj = 0;
            auto f = eval_k3_pfilm_clean(s_film[w], s_gi[aslot], G_RED, SPLINE_TAB, pkt, j, ti, tj, T_ACT, stride);
            ax += double(f.x); ay += double(f.y); az += double(f.z);
        }
    }
    ax = edge::sum_lanes<16>(ax);
    ay = edge::sum_lanes<16>(ay);
    az = edge::sum_lanes<16>(az);
    if (i < N && !lane) {
        const int64_t s64 = int64_t(safe);
        k3_write_forces_or_baoab<true, false, true>(
            i, i, X_IN[3 * s64], X_IN[3 * s64 + 1], X_IN[3 * s64 + 2], ax, ay, az,
            FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
            KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, SUB_STEP, ADVANCE_STEPS,
            BAOAB_FLAGS & 1, BAOAB_FLAGS & 2, BAOAB_FLAGS & 4, BAOAB_FLAGS);
    }
}
} // namespace ltier

#define PACKED_STEP(NAME, LANES) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) { \
    ltier::consume_v10<LANES>(ATYPE, SPLINE_TAB, EDGE_PASS); \
}
#define PACKED_MLP(NAME, LANES, FENCES) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) { \
    ltier::consume_mlp<LANES, FENCES>(ATYPE, SPLINE_TAB, EDGE_PASS); \
}
#define PACKED_CTAPACK(NAME, LANES, CAP, FENCES) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) { \
    ltier::consume_ctapack<LANES, CAP, FENCES>(ATYPE, SPLINE_TAB, EDGE_PASS); \
}
#define PACKED_CTAPACK_CHUNK(NAME, LANES, CAP, FENCES) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) { \
    ltier::consume_ctapack_chunk<LANES, CAP, FENCES>(ATYPE, SPLINE_TAB, EDGE_PASS); \
}
#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 0
PACKED_STEP(v12_k3_half_e16_s8, 8)
PACKED_MLP(v12_k3_half_e16_s16_f3, 16, 3)
PACKED_CTAPACK(v12_k3_half_e16_ctapack_s16_f3, 16, 256, 3)
PACKED_CTAPACK_CHUNK(v12_k3_half_e16_ctapack_s8_f3, 8, 704, 3)
#endif
#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 3
extern "C" __global__ __launch_bounds__(64) void v12_baoab_gather_sa_w8_shfl64_tape(
    MD_STATE, double* __restrict__ force, MD_TAPE, const double* __restrict__ local,
    const gvec4* __restrict__ mail, const int* __restrict__ in_cnt, MD_DIMS, int epoch_offset) {
    ltier::k4_soa_w8_pipe_core<64>(X, X_REF, V, force, MASS, INV_MASS, SQRT_INVM, tape, KE_ACCUM, PARAMS,
                                   rng_state, flag, local, mail, in_cnt, n, sub_step, flags, epoch_offset);
}
#endif
#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 0
BAOAB(v12_g06l_k3_s16_0bar_tape_baoab_f0, 128, ltier::g06l_k3_s16_0bar_core)
#endif

// WScan force path. ABI and packet layout match the E16 compact reader.

namespace astra_s3 {
constexpr Word Marker  = 0x3c000000u;
constexpr Word Payload = 0x03ffffffu;
constexpr Word Empty   = 3u << 24;
static_assert((Marker & Payload) == 0 && NO_SLOT >= MAIL_CAP);
DEVICE float dot4(fvec4 v, const float* b) {
    return fmaf(v.x, b[0], fmaf(v.y, b[1], fmaf(v.z, b[2], v.w * b[3])));
}
template<unsigned HMask, bool TrimRegs, bool LateLMS = false>
DEVICE Force<float> eval_k3_w14(
    const float (*s_scale)[8], const float (*s_shift)[8],
    const fvec4* s_gi_v4, const gfloat* G_RED, const gvec4* SPLINE_TAB,
    fvec4 raw_pkt, int j, int titj, int T_ACT, int stride
) {
    #pragma clang fp contract(off)
    const int64_t j64 = int64_t(j);
    const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
    fvec4 js0 = gj[8];
    fvec4 js1 = gj[8 + stride];
    fvec2 jd  = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
    fvec4 is1{};
    fvec4 id0{};
    fvec2 id0_late{};
    if constexpr (!LateLMS) {
        is1 = s_gi_v4[8 + stride];
        id0 = s_gi_v4[8 + 2 * stride];
    }

    float dx = raw_pkt.x, dy = raw_pkt.y, dz = raw_pkt.z;
    float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
    float inv = __musa_rcp_rn_f(r);
    float x = dx * inv, y = dy * inv, z = dz * inv;

    float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float xx  = 1.0f - uc;
    float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
    float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
    float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

    float s;
    int bin = spline_bin_and_s(r, s);
    const gvec4* sp = SPLINE_TAB + 8 * bin;
    float s15_pre = 0.0f, s2_pre = 0.0f;
    int ij_pre = 0, ji_pre = 0;
    if constexpr (!TrimRegs) {
        s15_pre = 1.5f * s; s2_pre = 2.0f * s;
        int ti = titj >> 2, tj = titj & 3;
        ij_pre = ti * T_ACT + tj; ji_pre = tj * T_ACT + ti;
    }

    float ci = 0.0f, cj = 0.0f;
    {
        if constexpr (LateLMS) is1 = s_gi_v4[8 + stride];
        float s15 = TrimRegs ? (1.5f * s) : s15_pre;
        float s2  = TrimRegs ? (2.0f * s) : s2_pre;
        int ij = ij_pre, ji = ji_pre;
        if constexpr (TrimRegs) {
            int ti = titj >> 2, tj = titj & 3;
            ij = ti * T_ACT + tj; ji = tj * T_ACT + ti;
        }
        fvec4 sci = reinterpret_cast<const fvec4*>(s_scale[ij])[stride];
        fvec4 shi = reinterpret_cast<const fvec4*>(s_shift[ij])[stride];
        fvec4 scj = reinterpret_cast<const fvec4*>(s_scale[ji])[stride];
        fvec4 shj = reinterpret_cast<const fvec4*>(s_shift[ji])[stride];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[(4 + k) * stride];
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[k], sj = scj[k];
            float Ri = fmaf(p, si, shi[k]);
            float Rj = fmaf(p, sj, shj[k]);
            ci = fmaf(is1[k], fmaf(de, Ri, env * si * dp), ci);
            cj = fmaf(js1[k], fmaf(de, Rj, env * sj * dp), cj);
        }
    }
    float env2 = env * env;
    float density;
    if constexpr (LateLMS) {
        id0_late = s_gi_v4[8 + 2 * stride].xy;
        density = fmaf(2.0f * env, id0_late.x + jd.x, (4.0f * (env2 * env)) * (id0_late.y + jd.y));
    } else {
        density = fmaf(2.0f * env, id0.x + jd.x, (4.0f * (env2 * env)) * (id0.y + jd.y));
    }

    asm volatile("" ::: "memory");
    float Bi[4], Bj[4], dBi[4], dBj[4];
    {
        float s15 = TrimRegs ? (1.5f * s) : s15_pre;
        float s2  = TrimRegs ? (2.0f * s) : s2_pre;
        int ij = ij_pre, ji = ji_pre;
        if constexpr (TrimRegs) {
            int ti = titj >> 2, tj = titj & 3;
            ij = ti * T_ACT + tj; ji = tj * T_ACT + ti;
        }
        fvec4 is0 = s_gi_v4[8];
        fvec4 sci = reinterpret_cast<const fvec4*>(s_scale[ij])[0];
        fvec4 shi = reinterpret_cast<const fvec4*>(s_shift[ij])[0];
        fvec4 scj = reinterpret_cast<const fvec4*>(s_scale[ji])[0];
        fvec4 shj = reinterpret_cast<const fvec4*>(s_shift[ji])[0];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            fvec4 qc = sp[c * stride];
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[c], sj = scj[c];
            float Ri = fmaf(p, si, shi[c]);
            float Rj = fmaf(p, sj, shj[c]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            float Ai = env * Ri, Aj = env * Rj;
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
        if constexpr (HMask != 0u) {
            if ((HMask >> l) & 1u) asm volatile("" ::: "memory");
        }
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l * stride];
        fvec4 vj = gj[l * stride];
        float di_b = dot4(vi, Bi);
        float dj_b = dot4(vj, Bj);
        float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
        float di_d = dot4(vi, dBi);
        float dj_d = dot4(vj, dBj);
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}
template<int Centers, int QCap, int GiRows = 12, int FyPad = 0>
struct alignas(16) PureTile {
    fvec4 gi[Centers][GiRows];
    float scale[9][8];
    float shift[9][8];
    uint32_t key_x[QCap];
    float fy[QCap + FyPad], fz[QCap];
    int start_s[Centers];
    int cnt_s[Centers];
};
static_assert(16384u * 256u == (1u << 22), "Off22 exact fit for n<=16384, cap<=256");

// Test-B sound w9ovf fast path: isolated err==8 aborts without commit; host restores
// super_shadow and replays the exact frame on wscan_chunk (which checks every tag).
template<int Lanes, int QCap, unsigned HMask, bool TrimRegs, bool Off22, bool Virtual16,
         bool LateLMS = false, int GiRows = 12, int FyPad = 0>
DEVICE void k3_wscan_pure(const gint32* ATYPE, const gvec4* SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    constexpr int Centers = 128 / Lanes;
    constexpr unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * Centers;
    if (t_act < 1 || Word(t_act) > 3u || cap < 1 || Word(cap) > 256u || n < 1 || n > 16384) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    __shared__ __align__(16) PureTile<Centers, QCap, GiRows, FyPad> tile;
    int total = 0;
    {
        if (tid < 8 * t_act * t_act) {
            tile.scale[tid / 8][tid % 8] = SCALE8[tid];
            tile.shift[tid / 8][tid % 8] = SHIFT8[tid];
        }
        const int l = tid & 31, w = tid / Lanes, e0 = tid % Lanes;
        const int i = base + w;
        int cn = 0, ty = 0;
        if (l < Centers && base + l < n) {
            cn = ACT_CNT[base + l];
            ty = ATYPE[base + l];
            if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) {
                if (tid < 32) atomicOr(err, 1);
                cn = ty = 0;
            }
        }
        int sum = cn;
        #pragma unroll
        for (int d = 1; d < Centers; d <<= 1) {
            int u = __shfl_sync(FULL, sum, (l - d) & 31);
            if (l >= d) sum += u;
        }
        const int count = __shfl_sync(FULL, cn, w);
        const int ti    = __shfl_sync(FULL, ty, w);
        const int start = __shfl_sync(FULL, sum, w) - count;
        total = __shfl_sync(FULL, sum, Centers - 1);
        if (total > QCap) {
            if (!tid) atomicOr(err, 8);
            return;
        }
        if (i < n) {
            const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
            #pragma unroll 1
            for (int k = e0; k < GiRows; k += Lanes) tile.gi[w][k] = g_in[k];
        }
        if (!e0) {
            tile.start_s[w] = start;
            tile.cnt_s[w] = count;
        }
        #pragma unroll 1
        for (int e = e0; e < count; e += Lanes) {
            if constexpr (Off22) {
                tile.key_x[start + e] = Word(int64_t(i) * cap + e) | (Word(w) << 22) | (Word(ti) << 26);
            } else {
                tile.key_x[start + e] = Word(w) | (Word(ti) << 4) | (Word(e) << 8);
            }
        }
    }
    __syncthreads_lm();

    const int stride = 1 + (cap >> 16);
    const int epoch = rng_state[1] + epoch_offset;
    #pragma unroll 1
    for (int q = tid; q < total; q += 128) {
        unsigned k = tile.key_x[q];
        int c   = Off22 ? int((k >> 22) & 15u) : int(k & 15u);
        int ti0 = Off22 ? int(k >> 26)         : int((k >> 4) & 15u);
        int64_t off = Off22 ? int64_t(k & 0x3fffffu) : (int64_t(base + c) * cap + int(k >> 8));
        fvec4 pkt = geom16[off];
        Word bits = Word(__float_as_int(pkt.w)), tag = bits & Payload;
        int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
        if ((bits & ~Payload) != Marker || j >= n || slot >= MAIL_CAP || tj >= t_act) {
            atomicOr(err, 1);
            tile.key_x[q] = 0u; tile.fy[q] = 0.0f; tile.fz[q] = 0.0f;
            continue;
        }
        if constexpr (TrimRegs) {
            tile.key_x[q] = unsigned((j << 10) | slot);
        }
        auto f = eval_k3_w14<HMask, TrimRegs, LateLMS>(
            tile.scale, tile.shift, tile.gi[c], G_RED, SPLINE_TAB, pkt, j, (ti0 << 2) | tj, t_act, stride);
        int j_send = j, slot_send = slot;
        if constexpr (TrimRegs) {
            unsigned js = tile.key_x[q];
            j_send = int(js >> 10);
            slot_send = int(js & 1023u);
        }
        tile.key_x[q] = unsigned(__float_as_int(f.x));
        tile.fy[q] = f.y;
        tile.fz[q] = f.z;
        edge::send(mail, n, j_send, slot_send, f, epoch);
    }
    __syncthreads_lm();

    const int w = tid / Lanes, e0 = tid % Lanes;
    const int start = tile.start_s[w], count = tile.cnt_s[w];
    double ax = 0.0, ay = 0.0, az = 0.0;
    if constexpr (Virtual16) {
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
    } else {
        #pragma unroll 1
        for (int e = e0; e < count; e += Lanes) {
            int q = start + e;
            ax += double(__int_as_float(int(tile.key_x[q])));
            ay += double(tile.fy[q]); az += double(tile.fz[q]);
        }
    }
    ax = edge::sum_lanes<Lanes>(ax);
    ay = edge::sum_lanes<Lanes>(ay);
    az = edge::sum_lanes<Lanes>(az);
    const int i = base + w;
    if (!e0 && i < n) {
        const int64_t i64 = int64_t(i);
        local[3 * i64] = ax; local[3 * i64 + 1] = ay; local[3 * i64 + 2] = az;
    }
}
template<int Centers, int QCap>
struct alignas(16) ChunkWScanTile {
    fvec4 gi[Centers][12];
    float s_scale[9][8], s_shift[9][8];
    uint32_t key_x[QCap];
    float fy[QCap], fz[QCap];
    int start_s[Centers];
    int cnt_s[Centers];
    int ty_s[Centers];
};

template<int Lanes, int QCap>
DEVICE void k3_wscan_chunk(const gint32* ATYPE, const gvec4* SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    constexpr int Centers = 128 / Lanes;
    constexpr unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * Centers;
    const int stride = 1 + (cap >> 16);
    const int epoch = rng_state[1] + epoch_offset;

    if (t_act < 1 || Word(t_act) > 3u || cap < 1 || Word(cap) > Word(QCap) || n < 1 || n > 16384) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    __shared__ __align__(16) ChunkWScanTile<Centers, QCap> tile;
    if (tid < 8 * t_act * t_act) {
        tile.s_scale[tid / 8][tid % 8] = SCALE8[tid];
        tile.s_shift[tid / 8][tid % 8] = SHIFT8[tid];
    }
    int total = 0;
    {
        const int l = tid & 31, w = tid / Lanes, e0 = tid % Lanes;
        const int i = base + w;
        int cn = 0, ty = 0;
        if (l < Centers && base + l < n) {
            cn = ACT_CNT[base + l];
            ty = ATYPE[base + l];
            if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) {
                if (tid < 32) atomicOr(err, 1);
                cn = ty = 0;
            }
        }
        int sum = cn;
        #pragma unroll
        for (int d = 1; d < Centers; d <<= 1) {
            int u = __shfl_sync(FULL, sum, (l - d) & 31);
            if (l >= d) sum += u;
        }
        const int count = __shfl_sync(FULL, cn, w);
        const int ti    = __shfl_sync(FULL, ty, w);
        const int start = __shfl_sync(FULL, sum, w) - count;
        total = __shfl_sync(FULL, sum, Centers - 1);
        if (i < n) {
            const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
            #pragma unroll 1
            for (int k = e0; k < 12; k += Lanes) tile.gi[w][k] = g_in[k];
        }
        if (!e0) { tile.start_s[w] = start; tile.cnt_s[w] = count; tile.ty_s[w] = ti; }
        if (total <= QCap) {
            #pragma unroll 1
            for (int e = e0; e < count; e += Lanes) {
                tile.key_x[start + e] = unsigned(w) | (unsigned(ti) << 4) | (unsigned(e) << 8);
            }
        }
    }
    if (total > QCap) __syncthreads_lm();

    int c_lo = 0;
    #pragma unroll 1
    do {
        int c_hi = Centers, chunk_total = total;
        if (total > QCap) {
            c_hi = c_lo; chunk_total = 0;
            #pragma unroll 1
            while (c_hi < Centers) {
                int c_next = tile.cnt_s[c_hi];
                if (chunk_total > 0 && chunk_total + c_next > QCap) break;
                chunk_total += c_next; ++c_hi;
            }
            const int w = tid / Lanes, e0 = tid % Lanes;
            if (w >= c_lo && w < c_hi) {
                const int rel_start = tile.start_s[w] - tile.start_s[c_lo];
                const int cnt_w = tile.cnt_s[w], ti_w = tile.ty_s[w];
                #pragma unroll 1
                for (int e = e0; e < cnt_w; e += Lanes) {
                    tile.key_x[rel_start + e] = unsigned(w) | (unsigned(ti_w) << 4) | (unsigned(e) << 8);
                }
            }
        }
        __syncthreads_lm();
        #pragma unroll 1
        for (int q = tid; q < chunk_total; q += 128) {
            unsigned k = tile.key_x[q];
            int c = int(k & 15u), ti0 = int((k >> 4) & 15u), e = int(k >> 8);
            fvec4 pkt = geom16[int64_t(base + c) * cap + e];
            Word bits = Word(__float_as_int(pkt.w)), tag = bits & Payload;
            int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
            if ((bits & ~Payload) != Marker || j >= n || slot >= MAIL_CAP || tj >= t_act) {
                atomicOr(err, 1);
                tile.key_x[q] = 0u; tile.fy[q] = 0.0f; tile.fz[q] = 0.0f;
                continue;
            }
            auto f = eval_k3_w14<(Lanes==16?0x54u:0x10u), false>(tile.s_scale, tile.s_shift, tile.gi[c], G_RED, SPLINE_TAB,
                                     pkt, j, (ti0 << 2) | tj, t_act, stride);
            tile.key_x[q] = unsigned(__float_as_int(f.x));
            tile.fy[q] = f.y; tile.fz[q] = f.z;
            mail[int64_t(slot)*pitch(n)+j]=fvec4{-f.x,-f.y,-f.z,__int_as_float(epoch)};
        }
        __syncthreads_lm();
        {
            const int w = tid / Lanes, e0 = tid % Lanes;
            double ax = 0.0, ay = 0.0, az = 0.0;
            if (w >= c_lo && w < c_hi) {
                const int rel_start = tile.start_s[w] - (total > QCap ? tile.start_s[c_lo] : 0);
                const int cnt_w = tile.cnt_s[w];
                #pragma unroll 1
                for (int e = e0; e < cnt_w; e += Lanes) {
                    int q = rel_start + e;
                    ax += double(__int_as_float(int(tile.key_x[q])));
                    ay += double(tile.fy[q]); az += double(tile.fz[q]);
                }
            }
            ax = edge::sum_lanes<Lanes>(ax); ay = edge::sum_lanes<Lanes>(ay); az = edge::sum_lanes<Lanes>(az);
            const int i = base + w;
            if (w >= c_lo && w < c_hi && !e0 && i < n) {
                const int64_t i64 = int64_t(i);
                local[3 * i64] = ax; local[3 * i64 + 1] = ay; local[3 * i64 + 2] = az;
            }
        }
        c_lo = c_hi;
        if (c_lo < Centers) __syncthreads_lm();
    } while (c_lo < Centers);
}
// W31/W32 Direct Atom-Owned 1-bar L=8 K3 for A01-L (104r / 4096B / 1bar / 4fen, +2.640us 5/5, 0 QCap overflow!).
template<unsigned HMask>
DEVICE Force<float> eval_k3_dir_w31(
    const float (*s_scale)[8], const float (*s_shift)[8],
    const fvec4* s_gi_v4, const gvec4* gj, const gvec4* SPLINE_TAB,
    fvec4 raw_pkt, int titj, int T_ACT, int stride
) {
    #pragma clang fp contract(off)
    fvec4 js0 = gj[8];
    fvec4 js1 = gj[8 + stride];
    fvec2 jd  = gj[8 + 2 * stride].xy;
    fvec4 id0 = s_gi_v4[8 + 2 * stride];
    fvec4 is1 = s_gi_v4[8 + stride];

    float dx = raw_pkt.x, dy = raw_pkt.y, dz = raw_pkt.z;
    float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
    float inv = __musa_rcp_rn_f(r);
    float x = dx * inv, y = dy * inv, z = dz * inv;

    float uc  = fminf(fmaxf((6.0f - r) * (1.0f / 6.0f), 0.0f), 1.0f);
    float xx  = 1.0f - uc;
    float u2  = uc * uc, u3 = u2 * uc, u4 = u2 * u2, xx2 = xx * xx;
    float env = u4 * fmaf(xx, fmaf(xx, fmaf(xx, fmaf(xx, 35.0f, 20.0f), 10.0f), 4.0f), 1.0f);
    float de  = (r < 6.0f) ? ((-280.0f / 6.0f) * u3 * xx2 * xx2) : 0.0f;

    float s;
    int bin = spline_bin_and_s(r, s);
    const gvec4* sp = SPLINE_TAB + 8 * bin;

    float ci = 0.0f, cj = 0.0f;
    {
        float s15 = 1.5f * s, s2 = 2.0f * s;
        int ti = titj >> 2, tj = titj & 3;
        int ij = ti * T_ACT + tj, ji = tj * T_ACT + ti;
        fvec4 sci = reinterpret_cast<const fvec4*>(s_scale[ij])[stride];
        fvec4 shi = reinterpret_cast<const fvec4*>(s_shift[ij])[stride];
        fvec4 scj = reinterpret_cast<const fvec4*>(s_scale[ji])[stride];
        fvec4 shj = reinterpret_cast<const fvec4*>(s_shift[ji])[stride];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fvec4 qc = sp[(4 + k) * stride];
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[k], sj = scj[k];
            float Ri = fmaf(p, si, shi[k]);
            float Rj = fmaf(p, sj, shj[k]);
            ci = fmaf(is1[k], fmaf(de, Ri, env * si * dp), ci);
            cj = fmaf(js1[k], fmaf(de, Rj, env * sj * dp), cj);
        }
    }
    float env2 = env * env;
    float density = fmaf(2.0f * env, id0.x + jd.x, (4.0f * (env2 * env)) * (id0.y + jd.y));

    asm volatile("" ::: "memory");
    float Bi[4], Bj[4], dBi[4], dBj[4];
    {
        float s15 = 1.5f * s, s2 = 2.0f * s;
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
            float dp = fmaf(fmaf(qc.w, s15, qc.z), s2, qc.y);
            float p  = fmaf(fmaf(fmaf(qc.w, s, qc.z), s, qc.y), s, qc.x);
            float si = sci[c], sj = scj[c];
            float Ri = fmaf(p, si, shi[c]);
            float Rj = fmaf(p, sj, shj[c]);
            float dAi = fmaf(de, Ri, env * si * dp);
            float dAj = fmaf(de, Rj, env * sj * dp);
            float Ai = env * Ri, Aj = env * Rj;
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
        if constexpr (HMask != 0u) {
            if ((HMask >> l) & 1u) asm volatile("" ::: "memory");
        }
        float h = harmonic_lane(l, x, y, z);
        fvec4 vi = s_gi_v4[l * stride];
        fvec4 vj = gj[l * stride];
        float di_b = dot4(vi, Bi);
        float dj_b = dot4(vj, Bj);
        float cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
        float di_d = dot4(vi, dBi);
        float dj_d = dot4(vj, dBj);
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
    return {fmaf(gc, x, fmaf(-dot, x, gx) * inv),
            fmaf(gc, y, fmaf(-dot, y, gy) * inv),
            fmaf(gc, z, fmaf(-dot, z, gz) * inv)};
}

template<int Centers>
struct alignas(32) DirectTileW32 {
    alignas(32) double acc_x[1];
    alignas(32) double acc_y[1];
    alignas(32) double acc_z[1];
    fvec4 gi[Centers][11];
    float scale[1][9][8];
    float shift[1][9][8];
    uint32_t js_spill[128];
    uint32_t meta[Centers];
};

template<int Lanes, unsigned HMask>
DEVICE void k3_dir_l8_1bar_w31(const gint32* ATYPE, const gvec4* SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    constexpr int Centers = 128 / Lanes;
    const int tid = threadIdx.x;
    const int w = tid / Lanes, e0 = tid % Lanes;
    const int base = blockIdx.x * Centers;
    const int i = base + w;
    if (t_act < 1 || Word(t_act) > 3u || cap < 1 || Word(cap) > 256u || n < 1 || n > 16384) {
        if (!tid) atomicOr(err, 1);
        return;
    }
    __shared__ __align__(32) DirectTileW32<Centers> tile;
    const int n_film = 8 * t_act * t_act;
    if (tid < n_film) {
        tile.scale[0][tid >> 3][tid & 7] = SCALE8[tid];
        tile.shift[0][tid >> 3][tid & 7] = SHIFT8[tid];
    }
    if (i < n) {
        const gvec4* g_in = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(i));
        #pragma unroll 1
        for (int k = e0; k < 11; k += Lanes) tile.gi[w][k] = g_in[k];
    }
    if (!e0) {
        int cn = (i < n) ? ACT_CNT[i] : 0;
        int ty = (i < n) ? ATYPE[i] : 0;
        if (Word(cn) > Word(cap) || Word(ty) >= Word(t_act)) { atomicOr(err, 1); cn = ty = 0; }
        tile.meta[w] = (Word(ty) << 16) | Word(cn);
    }
    __syncthreads_lm();

    const int stride = 1 + (cap >> 16);
    const int epoch = rng_state[1] + epoch_offset;
    double ax = 0.0, ay = 0.0, az = 0.0;
    const int count = int(tile.meta[w] & 0xffffu);
    #pragma unroll 1
    for (int e = e0; e < count; e += Lanes) {
        int ti = int(tile.meta[w] >> 16);
        fvec4 pkt = geom16[int64_t(i) * cap + e];
        Word bits = Word(__float_as_int(pkt.w)), tag = bits & Payload;
        int j = (tag >> 10) & 16383, slot = tag & 1023, tj = tag >> 24;
        if ((bits & ~Payload) != Marker || j >= n || slot >= MAIL_CAP || tj >= t_act) {
            atomicOr(err, 1);
            continue;
        }
        tile.js_spill[tid] = unsigned((j << 10) | slot);
        const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * int64_t(j));
        auto f = eval_k3_dir_w31<HMask>(tile.scale[0], tile.shift[0], tile.gi[w], gj, SPLINE_TAB, pkt, (ti << 2) | tj, t_act, stride);
        unsigned js = tile.js_spill[tid];
        edge::send(mail, n, int(js >> 10), int(js & 1023u), f, epoch);
        ax += double(f.x); ay += double(f.y); az += double(f.z);
    }
    ax = edge::sum_lanes<Lanes>(ax);
    ay = edge::sum_lanes<Lanes>(ay);
    az = edge::sum_lanes<Lanes>(az);
    if (!e0 && i < n) {
        const int64_t i64 = int64_t(i);
        local[3 * i64] = ax; local[3 * i64 + 1] = ay; local[3 * i64 + 2] = az;
    }
}
} // namespace astra_s3
#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 4
extern "C" __global__ __launch_bounds__(128) void v12_k3_half_e16_pure95_hf2_s16(const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    astra_s3::k3_wscan_pure<8,576,0x14u,false,true,true,true,11,4>(ATYPE,SPLINE_TAB,EDGE_PASS);
}
#endif
#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 5
extern "C" __global__ __launch_bounds__(128) void v12_k3_half_e16_pure95_s8(const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    astra_s3::k3_dir_l8_1bar_w31<8,0x14u>(ATYPE,SPLINE_TAB,EDGE_PASS);
}
#endif
#if !defined(DPA4C_G14_UNIT) || DPA4C_G14_UNIT == 0
extern "C" __global__ __launch_bounds__(128) void v12_k3_half_e16_wscan_chunk_s16(const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    astra_s3::k3_wscan_chunk<16,448>(ATYPE,SPLINE_TAB,EDGE_PASS);
}
extern "C" __global__ __launch_bounds__(128) void v12_k3_half_e16_wscan_chunk_s8(const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, EDGE_INPUTS, EDGE_OUTPUTS) {
    astra_s3::k3_wscan_chunk<8,672>(ATYPE,SPLINE_TAB,EDGE_PASS);
}
#endif
