// ABI 2690, group 5. Taped MD and half-edge producers.
#ifndef V7_GROUP
#define V7_GROUP 5
#endif
static_assert(V7_GROUP == 5);
#ifndef V7_K3_STRIDED
#define V7_K3_FENCE_B256 1
#endif
#define V7_SYM_1TE_STRIDED 1
#define V7_E2C_STRIDED 1
#define V7_NS12_STRIDED 1
#include "dpa4c_v7_kernels.mu"

DEVICE int pitch(int n) { return (n + 31) & ~31; }

// rng_state[0] is checkpointed Philox time. The independent next mailbox
// epoch in word 1 is never restored. Consumers run after this kernel.
extern "C" __global__ __launch_bounds__(128) void v10_philox_tile32_gen(
    const int64_t* __restrict__ perm, const int64_t* __restrict__ seed,
    int32_t* __restrict__ rng_state, gfloat* __restrict__ tape,
    int n, int pitch, int steps) {
    int atom = blockIdx.x*128 + threadIdx.x;
    int slot = blockIdx.y;
    if (atom >= n) return;
    if (!atom && !slot) rng_state[1] += steps;
    uint32_t step = uint32_t(rng_state[0]) + uint32_t(slot);
    double x, y, z;
    philox4x32_10_gauss3(perm[atom], step, seed[0], seed[1], x, y, z);
    int p = 3*slot*pitch + atom;
    tape[p] = float(x);
    tape[p+pitch] = float(y);
    tape[p+2*pitch] = float(z);
}

BAOAB(v10_k3_s16_e2c_tape_baoab_f0, 128, k3_opt_core<16,false,true,true,false,true>)
BAOAB(v10_k3_sym_1te_tape_baoab_f0, 64, k3_spline_1te_core<64,false,true,false,true>)
BAOAB(v10_k3_e2c_tape_baoab_f0, 128, k3_opt_core<32,false,true,true,false,true>)

namespace {
// Warp-level max reduction over 32 lanes (safe 3-arg __shfl_xor_sync)
__device__ __forceinline__ int warp_max_i32(int v) {
    int o;
    o = __shfl_xor_sync(0xffffffffu, v, 16); v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 8);  v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 4);  v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 2);  v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 1);  v = (o > v) ? o : v;
    return v;
}

// IEEE-754 non-finite check (NaN or +/-Inf): (d2 - d2) != 0.0
__device__ __forceinline__ bool is_nonfinite_f64(double v) {
    return (v - v) != 0.0;
}

template<class T> struct Force { T x, y, z; };

#define MD_STATE double* __restrict__ X, const double* __restrict__ X_REF, double* __restrict__ V
#define MD_MASS const double* __restrict__ MASS, const double* __restrict__ INV_MASS, \
    const double* __restrict__ SQRT_INVM
#define MD_KE double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS
#define MD_TAPE MD_MASS, const gfloat* __restrict__ tape, MD_KE, \
    int32_t* __restrict__ rng_state, int* __restrict__ flag
#define MD_DIMS int n, int sub_step, int flags
#define MD_PASS X, X_REF, V, MASS, INV_MASS, SQRT_INVM, tape, KE_ACCUM, PARAMS, n, sub_step, flags

DEVICE int step21(int idx, Force<double> f, MD_STATE, MD_MASS, const gfloat* __restrict__ noise,
                  MD_KE, int n, int SUB_STEP, int FLAGS) {
    const int accum_ke = FLAGS & 1, check_half = FLAGS & 2;
    int fl = 0;
    const int64_t i64 = static_cast<int64_t>(idx);
    const int pstride = 1 + (FLAGS >> 16);
    const double half_dt = PARAMS[1 * pstride];
    const double half_dt_ftm2v = PARAMS[2 * pstride];
    const double c1 = PARAMS[3 * pstride];
    const double c2_pref = PARAMS[4 * pstride];

    const double k = half_dt_ftm2v * INV_MASS[i64];
    const double dvx = k * f.x;
    const double dvy = k * f.y;
    const double dvz = k * f.z;

    // Exact two-half-kick order: end of step k-1
    const double v_end_x = V[i64 * 3 + 0] + dvx;
    const double v_end_y = V[i64 * 3 + 1] + dvy;
    const double v_end_z = V[i64 * 3 + 2] + dvz;

    if (accum_ke != 0) {
        const double ke_i = 0.5 * MASS[i64] * (v_end_x * v_end_x + v_end_y * v_end_y + v_end_z * v_end_z);
        KE_ACCUM[i64] = KE_ACCUM[i64] + ke_i;
    }

    // Start of step k: B(dt/2)
    const double v1x = v_end_x + dvx;
    const double v1y = v_end_y + dvy;
    const double v1z = v_end_z + dvz;

    // O(dt)
    const double c2 = c2_pref * SQRT_INVM[i64];
    double gx, gy, gz;
    int at = 3 * SUB_STEP * pitch(n) + idx;
    gx = double(noise[at]);
    gy = double(noise[at + pitch(n)]);
    gz = double(noise[at + 2*pitch(n)]);

    const double v2x = c1 * v1x + c2 * gx;
    const double v2y = c1 * v1y + c2 * gy;
    const double v2z = c1 * v1z + c2 * gz;

    // A(dt/2) + A(dt/2)
    const double x = X[i64 * 3 + 0] + half_dt * (v1x + v2x);
    const double y = X[i64 * 3 + 1] + half_dt * (v1y + v2y);
    const double z = X[i64 * 3 + 2] + half_dt * (v1z + v2z);

    X[i64 * 3 + 0] = x;
    X[i64 * 3 + 1] = y;
    X[i64 * 3 + 2] = z;
    V[i64 * 3 + 0] = v2x;
    V[i64 * 3 + 1] = v2y;
    V[i64 * 3 + 2] = v2z;

    if (check_half != 0) {
        const double half_skin_sq = PARAMS[6];
        const double dx = x - X_REF[i64 * 3 + 0];
        const double dy = y - X_REF[i64 * 3 + 1];
        const double dz = z - X_REF[i64 * 3 + 2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        const double v2 = v2x * v2x + v2y * v2y + v2z * v2z;
        if (is_nonfinite_f64(d2) || is_nonfinite_f64(v2)) {
            fl = 3;
        } else if (d2 >= half_skin_sq) {
            fl = 2;
        }
    }
    return fl;
}

// Match the native final kick, including FP64 evaluation order and both thresholds.
DEVICE int step2_final_inline(int i, Force<double> f, MD_STATE, const double* __restrict__ MASS,
                              const double* __restrict__ INV_MASS, MD_KE, int FLAGS) {
    const int pstride = 1 + (FLAGS >> 16);
    const double k = PARAMS[2 * pstride] * INV_MASS[i];
    const double vx = V[3*i]   + k * f.x;
    const double vy = V[3*i+1] + k * f.y;
    const double vz = V[3*i+2] + k * f.z;
    V[3*i]   = vx;
    V[3*i+1] = vy;
    V[3*i+2] = vz;
    const double v2 = vx*vx + vy*vy + vz*vz;
    if (FLAGS & 1) KE_ACCUM[i] += 0.5 * MASS[i] * v2;
    if (!(FLAGS & 2)) return 0;
    const double dx = X[3*i]   - X_REF[3*i];
    const double dy = X[3*i+1] - X_REF[3*i+1];
    const double dz = X[3*i+2] - X_REF[3*i+2];
    const double d2 = dx*dx + dy*dy + dz*dz;
    if (is_nonfinite_f64(d2) || is_nonfinite_f64(v2)) return 3;
    if (d2 >= PARAMS[6 * pstride]) return 2;
    return d2 >= PARAMS[5 * pstride] ? 1 : 0;
}

DEVICE void check_warp(int fl, int* flag, int flags) {
    if (flags & 2) {
        fl = warp_max_i32(fl);
        if ((threadIdx.x & 31) == 0 && fl > 0) atomicMax(flag, fl);
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256) void v10_baoab_s21_tape(
    MD_STATE, const double* __restrict__ force, MD_TAPE, MD_DIMS) {
    (void)rng_state;
    int i = blockIdx.x * 256 + threadIdx.x, fl = 0;
    if (i < n) fl = step21(i, {force[3*i], force[3*i+1], force[3*i+2]}, MD_PASS);
    check_warp(fl, flag, flags);
}

FUSED(v10_k12_owner_ns6_b2_s32_e0, 192, owner_ns6<false,edge2_s32>)
FUSED(v10_k12_owner_ns6_b2_s32_e1, 192, owner_ns6<true,edge2_s32>)

extern "C" __global__ __launch_bounds__(128) void v10_k1_a08_nogeom(K1_POINTERS, K1_DIMS) {
    lowreg::prepare_geom<true,2,false,false>(K1_INPUTS, nullptr, n, types, cap, ns);
}

// One status transfer covers neighbor overflow and owner overflow. A gated
// failure invalidates the speculative chunk and inhibits subsequent rebuilds.
struct RebuildStatus { int flag, nb_err, slot_err, gate; };

DEVICE void slot_error(RebuildStatus* status, bool gated, int code) {
    atomicMax(&status->slot_err, code);
    if (gated) atomicMax(&status->flag, 4);
}

extern "C" __global__ __launch_bounds__(128) void v10_nb_assign_owner_slots(
    const int* __restrict__ nbr, const int* __restrict__ cnt,
    int* __restrict__ nbr_slot, int* __restrict__ in_cnt, RebuildStatus* __restrict__ status,
    int n, int cap, int ns) {
    // Negative ns selects the device gate. cap=0 is the preceding clear
    // launch, with a kernel boundary before cross-CTA slot reservations.
    bool gated = ns < 0;
    if (gated && !status->gate) return;
    if (!cap) {
        int t = blockIdx.x * 128 + threadIdx.x;
        if (t < n) in_cnt[t] = 0;
        if (!t) status->slot_err = 0;
        return;
    }
    if (gated) ns = -ns;
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= n) return;
    int count = cnt[i];
    if (Word(count) > Word(cap)) {
        if (!(threadIdx.x & 31)) slot_error(status, gated, 1);
        count = 0;
    }
    // Both half-geometry readers stop at count. Leave row padding untouched.
    for (int k = threadIdx.x & 31; k < count; k += 32) {
        int at = i * cap + k, slot = NO_SLOT;
        Word raw = Word(nbr[at]);
        int j = int(raw >> 10), sid = int(raw & 1023u);
        if ((raw >> 24) != 0 || j >= 16384 || sid >= 1024 || j >= n || sid >= ns || i == j) {
            slot_error(status, gated, 1);
            raw = 0;
        } else if ((i < j) ^ ((i ^ j) & 1)) {
            slot = atomicAdd(in_cnt + j, 1);
            if (Word(slot) >= MAIL_CAP) {
                slot_error(status, gated, 2);
                slot = NO_SLOT;
            }
        }
        nbr_slot[at] = int((Word(slot) << 24) | (raw & 0x00ffffffu));
    }
}

// Only nbr_slot borrows shift bits 5..6 for the active species. EFV keeps nbr.
extern "C" __global__ __launch_bounds__(128) void v10_nb_assign_owner_slots_pack(
    const int* __restrict__ nbr, const int* __restrict__ cnt,
    int* __restrict__ nbr_slot, int* __restrict__ in_cnt, RebuildStatus* __restrict__ status,
    const int32_t* __restrict__ TYPE, int n, int cap, int ns, int32_t NTYPES) {
    // Negative ns selects the device gate. cap=0 is the preceding clear
    // launch, with a kernel boundary before cross-CTA slot reservations.
    bool gated = ns < 0;
    if (gated && !status->gate) return;
    if (!cap) {
        int t = blockIdx.x * 128 + threadIdx.x;
        if (t < n) in_cnt[t] = 0;
        if (!t) status->slot_err = 0;
        return;
    }
    if (gated) ns = -ns;
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= n) return;
    int count = cnt[i];
    if (Word(count) > Word(cap)) {
        if (!(threadIdx.x & 31)) slot_error(status, gated, 1);
        count = 0;
    }
    // Both half-geometry readers stop at count. Leave row padding untouched.
    for (int k = threadIdx.x & 31; k < count; k += 32) {
        int at = i * cap + k, slot = NO_SLOT;
        Word raw = Word(nbr[at]);
        int j = int(raw >> 10), sid = int(raw & 1023u);
        bool bad = j >= 16384 || j >= n || i == j || sid >= 32 || sid >= ns || Word(NTYPES) > 4u;
        int tj = bad ? 0 : TYPE[j];
        if (bad || Word(tj) >= Word(NTYPES)) {
            slot_error(status, gated, 1);
            raw = 0;
            tj = 0;
        } else if ((i < j) ^ ((i ^ j) & 1)) {
            slot = atomicAdd(in_cnt + j, 1);
            if (Word(slot) >= MAIL_CAP) {
                slot_error(status, gated, 2);
                slot = NO_SLOT;
            }
        }
        nbr_slot[at] = int((Word(slot) << 24) | (Word(tj) << 5) | raw);
    }
}

extern "C" __global__ __launch_bounds__(128) void v10_k1_a08_halfgeom(GEOM_K1_ARGS) {
    lowreg::prepare_geom<true,2,true>(K1_INPUTS, geom16, n, types, cap, ns);
}
extern "C" __global__ __launch_bounds__(128) void v10_k1_gen_halfgeom(GEOM_K1_ARGS) {
    lowreg::prepare_geom<false,3,true>(K1_INPUTS, geom16, n, types, cap, ns);
}
extern "C" __global__ __launch_bounds__(128) void v10_k1_a08_halfgeom_pack(GEOM_K1_ARGS) {
    lowreg::prepare_geom<true,2,true,true,true>(K1_INPUTS, geom16, n, types, cap, ns);
}
extern "C" __global__ __launch_bounds__(128) void v10_k1_gen_halfgeom_pack(GEOM_K1_ARGS) {
    lowreg::prepare_geom<false,3,true,true,true>(K1_INPUTS, geom16, n, types, cap, ns);
}

namespace edge {
// Keep both halves of each FP64 shuffle, including in tail warps.
template<int Lanes>
DEVICE double sum_lanes(double x) {
    #pragma unroll
    for (int m = Lanes / 2; m; m >>= 1) {
        int lo = __shfl_xor_sync(0xffffffffu, __double2loint(x), m);
        int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(x), m);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

template<int MaxT, int Lanes = 16> struct alignas(16) Shared {
    double shifts[84];
    float gi[128/Lanes][48];
    fvec4 pad;  // W11b FiLM offset
    float s_scale[MaxT*MaxT][8], s_shift[MaxT*MaxT][8];
};
static_assert(sizeof(Shared<3>) + 16 == 2816);
static_assert(sizeof(Shared<3,8>) + 16 == 4352);

template<int Lanes>
DEVICE Force<float> evaluate(const Shared<3,Lanes>& film, const fvec4* s_gi_v4, const float* scalar,
                             const gfloat* G_RED, const gvec4* SPLINE_TAB, fvec4 packet,
                             int64_t j64, int ti, int tj, int T_ACT, int stride) {
    #pragma clang fp contract(off)
    float gi40 = scalar[8], gi41 = scalar[9];
    const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
    fvec4 js0 = gj[8], js1 = gj[8 + stride];
    fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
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
        Ri = fmaf(p, si, film.s_shift[ij][c]);
        dAi = fmaf(de, Ri, env * si * dp);
        float sj = film.s_scale[ji][c];
        Rj = fmaf(p, sj, film.s_shift[ji][c]);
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
        float cb, dl;
        float di_b = fmaf(vi.x, Bi[0], fmaf(vi.y, Bi[1], fmaf(vi.z, Bi[2], vi.w * Bi[3])));
        float dj_b = fmaf(vj.x, Bj[0], fmaf(vj.y, Bj[1], fmaf(vj.z, Bj[2], vj.w * Bj[3])));
        cb = (l < 3) ? (di_b - dj_b) : (di_b + dj_b);
        float di_d = fmaf(vi.x, dBi[0], fmaf(vi.y, dBi[1], fmaf(vi.z, dBi[2], vi.w * dBi[3])));
        float dj_d = fmaf(vj.x, dBj[0], fmaf(vj.y, dBj[1], fmaf(vj.z, dBj[2], vj.w * dBj[3])));
        dl = (l < 3) ? (di_d - dj_d) : (di_d + dj_d);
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

#define CORE_IN const gint32* __restrict__ ATYPE, const gvec4* __restrict__ SPLINE_TAB, \
    const gint32* __restrict__ ACT_NBR, const gint32* __restrict__ ACT_CNT, \
    const gfloat* __restrict__ SCALE8, const gfloat* __restrict__ SHIFT8, \
    const gfloat* __restrict__ G_RED, const gvec4* __restrict__ geom16
#define CORE_PASS ATYPE, SPLINE_TAB, ACT_NBR, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16, N, T_ACT, CAP

DEVICE void send(gvec4* mail, int n, int j, int slot, Force<float> f, int32_t epoch) {
    mail[slot * pitch(n) + j] = fvec4{-f.x, -f.y, -f.z, __int_as_float(epoch)};
}

template<int ALANES>
DEVICE Force<double> core(CORE_IN, int N, int T_ACT, int CAP, gvec4* mail, int* err, int32_t epoch) {
    constexpr int ATOMS_PER_CTA = 128 / ALANES;
    // Opaque unit stride prevents LSO coalescing adjacent 16-byte readers.
    const int stride = 1 + (CAP >> 16);
    const int tid = threadIdx.x, aslot = tid / ALANES, alane = tid % ALANES;
    const int i = static_cast<int>(blockIdx.x) * ATOMS_PER_CTA + aslot;
    const bool active_atom = i < N;
    const int64_t i64 = active_atom ? i : 0;
    const int row = int(i64) * CAP;
    __shared__ __align__(16) Shared<3,ALANES> film;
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

    double ax = 0, ay = 0, az = 0;
    if (active_atom) {
        const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi[aslot]);
        const float* scalar = s_gi[aslot] + 32;
        #pragma unroll 1
        for (int e = alane; e < act_cnt; e += ALANES) {
            #pragma clang fp contract(off)
            Word ap = Word(ACT_NBR[row + e]);
            int j = (ap >> 10) & 16383u, sid = ap & 1023u, tj = ap >> 24;
            if (j >= N || sid >= MAIL_CAP) {
                atomicMax(err, 1);
                continue;
            }
            if (tj >= T_ACT) tj = 0;
            fvec4 packet = geom16[row + e];
            // Keep one evaluation and its 1+2+4 live-range fences.
            Force<float> f = evaluate(film, s_gi_v4, scalar, G_RED, SPLINE_TAB,
                                      packet, j, ti, tj, T_ACT, stride);
            ax += double(f.x); ay += double(f.y); az += double(f.z);
            send(mail, N, j, sid, f, epoch);
        }
    }
    return {sum_lanes<ALANES>(ax), sum_lanes<ALANES>(ay), sum_lanes<ALANES>(az)};
}

template<int Lanes>
DEVICE int atom() { return blockIdx.x * (128 / Lanes) + threadIdx.x / Lanes; }
} // namespace edge

#define OWNED(NAME, LANES) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    CORE_IN, double* __restrict__ local, gvec4* __restrict__ mail, int* __restrict__ err, \
    const int32_t* __restrict__ rng_state, int N, int T_ACT, int CAP, int NS, int epoch_offset) { \
    (void)NS; \
    int epoch = rng_state[1] + epoch_offset; \
    auto f = edge::core<LANES>(CORE_PASS, mail, err, epoch); \
    int i = edge::atom<LANES>(); \
    if (i < N && (threadIdx.x % LANES) == 0) { \
        local[3*i] = f.x; local[3*i+1] = f.y; local[3*i+2] = f.z; \
    } \
}
OWNED(v10_k3_half_s16_sa, 16)
OWNED(v10_k3_half_s8_sa, 8)

namespace edge {
DEVICE void add_packet(Force<double>& f, fvec4 p, int32_t epoch) {
    if (__float_as_int(p.w) == epoch) {
        f.x += double(p.x);
        f.y += double(p.y);
        f.z += double(p.z);
    }
}

// Every lane participates, even for i >= n. Only the leader consumes the result.
DEVICE Force<double> gather(int n, int i, int lane, const double* local, const gvec4* mail,
                            const int* in_cnt, int32_t epoch, int* flag) {
    int count = i < n ? in_cnt[i] : 0;
    if (Word(count) > MAIL_CAP) {
        if (!lane) atomicMax(flag, 4);
        count = 0;
    }
    constexpr int Width = 4;
    Force<double> f{};
    #pragma unroll 1
    for (int s = lane; s < count; s += Width)
        add_packet(f, mail[s * pitch(n) + i], epoch);

    __shared__ __align__(16) double s_f[Width][3][32];
    int l = threadIdx.x & 31;
    s_f[lane][0][l] = f.x;
    s_f[lane][1][l] = f.y;
    s_f[lane][2][l] = f.z;
    __syncthreads_lm();
    if (!lane) {
        #pragma unroll
        for (int w = 1; w < Width; ++w) {
            f.x += s_f[w][0][l];
            f.y += s_f[w][1][l];
            f.z += s_f[w][2][l];
        }
    }
    if (!lane && i < n) {
        f.x += local[3*i];
        f.y += local[3*i+1];
        f.z += local[3*i+2];
    }
    return f;
}
} // namespace edge

extern "C" __global__ __launch_bounds__(128) void v10_baoab_gather_sa_w4_tape(
    MD_STATE, double* __restrict__ force, MD_TAPE, const double* __restrict__ local,
    const gvec4* __restrict__ mail, const int* __restrict__ in_cnt, MD_DIMS, int epoch_offset) {
    int lane = threadIdx.x >> 5;
    int i = blockIdx.x * 32 + (threadIdx.x & 31);
    int epoch = rng_state[1] + epoch_offset;
    auto f = edge::gather(n, i, lane, local, mail, in_cnt, epoch, flag);
    if (lane) return;
    int fl = 0;
    if (i < n) {
        // Diagnostics only export force. The final kick also seeds the next S1.
        if (flags & (4 | 8)) {
            force[3*i] = f.x;
            force[3*i+1] = f.y;
            force[3*i+2] = f.z;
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
