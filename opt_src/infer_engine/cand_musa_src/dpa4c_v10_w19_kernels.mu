// ABI 2690, group 6. Wave-19 fused readouts and taped K3, Wave-20 split-K and Wave-21 SN6/K3.
#ifndef V7_GROUP
#define V7_GROUP 6
#endif
static_assert(V7_GROUP == 6);
#define V7_W19_READOUT 1
#define V7_SN6_STRIDED 1
#define V7_NS12_STRIDED 1
#include "dpa4c_v7_kernels.mu"

namespace {
static_assert(sizeof(WaveScratch)*4 == sizeof(Channel::d0));
static_assert(sizeof(FusedChannel)+16 == 17248);
static_assert(sizeof(lowreg::FusedNsTile<4>)+16 == 9568 && sizeof(OwnerTile)+16 == 3360);
static_assert(sizeof(WaveScratch) == sizeof(K2Sn6SplineLms::s_act_a));
static_assert(sizeof(K2Sn6SplineLms)+48*sizeof(float)+16 == 2304);

// B=1 keeps SN6's saved U, dense weights, gQ projection and two reduction trees.
// B=2/4 keep the compact wave32 arithmetic and rematerialize U from p/q.
template<int B>
DEVICE void reverse3(gfloat* out, Features<B> g, const float* v, const float* pq,
                     float inv0, float invp, WaveScratch& tmp, int role, int lane, bool valid,
                     const ROWeights* rw, const float* red, const float* a1 = nullptr,
                     const float* a2 = nullptr, const float* wp2 = nullptr,
                     const float* m = nullptr, const float* m0 = nullptr, const float* u = nullptr) {
    constexpr bool sn = B == 1;
    const int c = lane&3, b = lane&7, ch = lane>>2;
    const int r = lane>=5, comp = lane-5*r;
    float gv = 0.0f, pp = 0.0f, mix = 0.0f, qq = 0.0f;
    if (role == 0) {
        float scalar = 0.0f;
        if (lane < 24) {
            int k = b>>2, axis = lane>>3;
            float z;
            if constexpr (sn) z = u[12*k+4*axis+c];
            else {
                z = dot3(q_row(pq+PQ_STRIDE*k,axis),column(v,c));
                tmp.u[axis][b] = z;
            }
            float du = 2.0f*g[52+b]*z;
            #pragma unroll
            for (int j=0; j<4; ++j)
                if (j<=c) du += g[28+2*tri4_pack_ordered(j,c)+k]*(j==c ? c112 : c112_s2)*v[4*axis+j];
            tmp.du[axis][b] = du;
        } else {
            if constexpr (sn) tmp.gpq[0][b] = g[b]*m0[b];
            else scalar = g[b]*(red[32+b]*inv0);
            if (valid) out[32+b] = g[b]*inv0;
        }
        if constexpr (sn) {
            __syncwarp(0xffffffffu);
            if (lane == 24) {
                const float* p = tmp.gpq[0];
                scalar = p[0]+p[1]+p[2]+p[3]+p[4]+p[5]+p[6]+p[7];
            }
        } else scalar = sum_8(scalar,0xffffffffu);
        if (valid && lane==24) out[40] = (g[60]-scalar*inv0)*(0.5f*inv0);
    } else if (role == 1 && lane < 12) {
        #pragma unroll
        for (int j=0; j<4; ++j)
            gv += (c==j ? 2.0f : rt2)*g[8+tri4_pack_sym(c,j)]*v[4*ch+j];
    } else if (role == 2 && lane < 10) {
        cubic_grad(comp,pq,pp,mix,qq);
    }
    __syncthreads_lm(); // U and dU ready. SN6's scalar scratch is dead.

    if (role == 1 && lane < 12) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            if (c<=j) {
                int k = 28+2*tri4_pack_ordered(c,j);
                float scale = c==j ? c112 : c112_s2;
                gv += g[k]*scale*(sn ? u[4*ch+j] : tmp.u[ch][j]);
                gv += g[k+1]*scale*(sn ? u[12+4*ch+j] : tmp.u[ch][j+4]);
            }
        }
        XYZ p = q_row(pq,ch), q = q_row(pq+PQ_STRIDE,ch);
        XYZ x = tmp.grad(c), y = tmp.grad(c+4);
        if constexpr (sn) gv += p.x*x.x + p.y*x.y + p.z*x.z + q.x*y.x + q.y*y.y + q.z*y.z;
        else gv += dot3(p,x) + dot3(q,y);
        tmp.vt[lane] = gv;
    } else if (role == 2) {
        if constexpr (sn) {
            // SN6 forward U lives outside tmp. Reuse two planes for symmetric gQ.
            if (lane < 12) {
                int k = lane>=6, s = lane-6*k;
                int i = s<3 ? s : int(s==4), j = s<3 ? s : (s==3 ? 1 : 2);
                float gq = 0.0f;
                #pragma unroll
                for (int t=0; t<4; ++t) {
                    if (s<3) gq += tmp.du[i][4*k+t]*v[4*i+t];
                    else gq += tmp.du[i][4*k+t]*v[4*j+t] + tmp.du[j][4*k+t]*v[4*i+t];
                }
                tmp.u[k][s] = gq;
            }
            __syncwarp(0xffffffffu);
        }
        if (lane < 10) {
            float gp = 0.0f;
            if constexpr (sn) {
                const float* q = tmp.u[r];
                gp = comp==0 ? q[3]*inv_s2 : comp==1 ? q[4]*inv_s2 :
                     comp==2 ? (-q[0]-q[1]+2.0f*q[2])*inv_s6 :
                     comp==3 ? q[5]*inv_s2 : (q[0]-q[1])*inv_s2;
                const fvec4 gb = *reinterpret_cast<const fvec4*>(g.data+48);
                if (!r) gp = gp + 3.0f*gb.x*pp + 2.0f*(gb.y*rt3)*mix + (gb.z*rt3)*qq;
                else gp = gp + (gb.y*rt3)*pp + 2.0f*(gb.z*rt3)*mix + 3.0f*gb.w*qq;
            } else {
                #pragma unroll
                for (int j=0; j<4; ++j) gp += q_grad(comp,tmp.grad(4*r+j),column(v,j));
                if (!r) gp += 3.0f*g[48]*pp + 2.0f*(g[49]*rt3)*mix + (g[50]*rt3)*qq;
                else gp += (g[49]*rt3)*pp + 2.0f*(g[50]*rt3)*mix + 3.0f*g[51]*qq;
            }
            tmp.gpq[r][comp] = gp;
        }
        __syncwarp(0xffffffffu);
        if (lane >= 12) {
            const float* wp = sn ? wp2+2*c : rw->wp2[c+((c&2) ? 2 : 0)];
            float gt = tmp.gpq[0][ch-3]*wp[0] + tmp.gpq[1][ch-3]*wp[1];
            #pragma unroll
            for (int j=0; j<4; ++j)
                gt += (c==j ? 2.0f : rt2)*g[18+tri4_pack_sym(c,j)]*v[4*ch+j];
            tmp.vt[lane] = gt;
        }
    }
    __syncthreads_lm(); // Both halves of dVT ready for the atom's owner.
    if (role != 0) return;
    const float* a = sn ? (ch<3 ? a1 : a2)+4*c : rw->a[ch<3 ? 0 : 1][c+(c>>1)];
    const float* t = tmp.vt+4*ch;
    float dm = t[0]*a[0] + t[1]*a[1] + t[2]*a[2] + t[3]*a[3];
    if (valid) out[lane] = dm*invp;
    float proj = 0.0f;
    if constexpr (sn) {
        proj = sum_32(dm*m[lane]);
        if (lane>=1 && lane<=6) out[41+lane] = 0.0f;
    } else {
        __syncwarp(0xffffffffu);
        tmp.vt[lane] = dm;
        __syncwarp(0xffffffffu);
        if (lane < 8) {
            #pragma unroll
            for (int j=0; j<4; ++j) proj += tmp.vt[4*b+j]*(red[4*b+j]*invp);
            if (valid && lane>=2) out[40+lane] = 0.0f;
        }
        proj = sum_8(proj,0xffffffffu);
    }
    if (valid && !lane) out[41] = (g[61]-proj*invp)*(0.5f*invp);
}

template<int B>
DEVICE void reverse_ns(gfloat* out, int base, int n, const ROWeights& rw,
                       const float (&red)[B][48], const ROStateCompact (&states)[B],
                       float* plane, WaveScratch (&scratch)[B], int warp, int lane) {
    const int atom = warp/3, i = base+atom;
    const auto& s = states[atom];
    reverse3<B>(out+48*(i<n ? i : base),Features<B>{plane+atom},s.transformed,s.pq,
                s.inv_div[0],s.inv_div[1],scratch[atom],warp%3,lane,i<n,&rw,red[atom]);
}

DEVICE void reverse_sn6(gfloat* out, float* feat, const float* vt, const float* pq,
                         const float* m0, float* act, int warp, int lane, const float* a1,
                         const float* a2, const float* wp2, const float* m, const float* u) {
    reverse3<1>(out,Features<1>{feat},vt,pq,m0[8],m0[9],
                *reinterpret_cast<WaveScratch*>(act),warp,lane,true,
                nullptr,nullptr,a1,a2,wp2,m,m0,u);
}
} // namespace

K12(v10_k12_sn6_ro3w_e0, 192, sn6<false>)
K12(v10_k12_sn6_ro3w_e1, 192, sn6<true>)
K12(v10_k12_sn6_ro3w_fwd3_e0, 192, sn6<false,true>)
FUSED(v10_k12_ns12_ro3w_e0, 384, fused_ns<4,false>)
FUSED(v10_k12_ns12_ro3w_e1, 384, fused_ns<4,true>)
FUSED(v10_k12_owner_ns6_s32_ro3w_e0, 192, owner_ns6<false,edge2_s32>)
FUSED(v10_k12_owner_ns6_s32_ro3w_e1, 192, owner_ns6<true,edge2_s32>)
FUSED(v10_k12_owner4_wave32_ro_e0, 128, owner4<false>)
FUSED(v10_k12_owner4_wave32_ro_e1, 128, owner4<true>)

namespace {
struct alignas(16) Film128 {
    fvec4 pad;
    float s_scale[4][8], s_shift[4][8];
};
template<int Capacity> struct alignas(16) Rounds {
    float x[4][Capacity], y[4][Capacity], z[4][Capacity];
};
static_assert(sizeof(Rounds<160>)+sizeof(K3Film<16>)+84*8+4*48*4+16 == 13248);
static_assert(sizeof(Rounds<128>)+sizeof(Film128)+84*8+4*48*4+16 == 7872);

template<int Capacity, class Film>
DEVICE void par2(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) {
    constexpr bool K3FencePairs = Capacity == 128;
    const int tid = threadIdx.x, group = tid>>6;
    const int aslot = (tid>>4)&3, alane = tid&15, first = 16*group+alane;
    const int i = 4*blockIdx.x+aslot;
    const bool cache_shifts = NS<=27;
    // CAP is bounded by the launcher. Only the 160-slot variant needs an opaque unit stride.
    const int stride = K3FencePairs ? 1 : 1 + (CAP >> 16);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(DESC,DESC_SPLINE_TAB);
    const auto ACT_NBR = desc_ptr<const gint32*>(DESC,DESC_ACT_NBR);
    const auto ACT_CNT = desc_ptr<const gint32*>(DESC,DESC_ACT_CNT);
    const auto G_RED = desc_ptr<const gfloat*>(DESC,DESC_G_RED);
    const auto scale = desc_ptr<const gfloat*>(DESC,DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(DESC,DESC_SHIFT8);
    __shared__ __align__(16) double s_shifts[84];
    __shared__ __align__(16) float s_gi[4][48];
    __shared__ __align__(16) Film film;
    __shared__ __align__(16) Rounds<Capacity> rounds;
    if (tid < 8*T_ACT*T_ACT) {
        film.s_scale[tid/8][tid%8] = scale[tid];
        film.s_shift[tid/8][tid%8] = shift[tid];
    }
    if (cache_shifts && tid < 3*NS) s_shifts[tid] = SHIFTS[tid];
    int act_cnt = 0;
    if (i < N) {
        for (int k=first; k<48; k+=32) s_gi[aslot][k] = G_RED[48*i+k];
        int n = ACT_CNT[i];
        act_cnt = n<0 ? 0 : (n>CAP ? CAP : n);
    }
    __syncthreads_lm();

    // Warps w and w+2 write disjoint rounds for the same two centers.
    if (first < act_cnt) {
        int ti = ATYPE[i];
        if (uint32_t(ti) >= uint32_t(T_ACT)) ti = 0;
        const int row = i*CAP;
        const double xi = X_IN[3*i], yi = X_IN[3*i+1], zi = X_IN[3*i+2];
        const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi[aslot]);
        const float* scalar = s_gi[aslot]+32;
        const float gi40 = scalar[8], gi41 = scalar[9];
        #pragma unroll 1
        for (int e=first; e<act_cnt; e+=32) {
            #pragma clang fp contract(off)
            uint32_t ap = static_cast<uint32_t>(ACT_NBR[row + e]);
            int j   = static_cast<int>((ap >> 10) & 16383u);
            int sid = static_cast<int>(ap & 1023u);
            int tj  = static_cast<int>(ap >> 24);
            if (j >= N || sid >= NS) {
                rounds.x[aslot][e] = rounds.y[aslot][e] = rounds.z[aslot][e] = 0.0f;
                continue;
            }
            if (tj >= T_ACT) tj = 0;

            const int64_t j64 = static_cast<int64_t>(j);
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            double xj = X_IN[3 * j64 + 0];
            double yj = X_IN[3 * j64 + 1];
            double zj = X_IN[3 * j64 + 2];
            fvec4 js0 = gj[8];
            if constexpr (K3FencePairs) asm volatile("" ::: "memory");
            fvec4 js1 = gj[8 + stride];
            if constexpr (K3FencePairs) asm volatile("" ::: "memory");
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
            // E2c retires js1 and jd first. C128 also splits each adjacent load pair.
            auto scalar_tail = [&]() {
                #pragma clang fp contract(off)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int c = 4 + k;
                    if (k == 2 || (K3FencePairs && (k & 1))) asm volatile("" ::: "memory");
                    float Ri, Rj, dAi, dAj;
                    channel(c, Ri, Rj, dAi, dAj);
                    ci = fmaf(scalar[c], dAi, ci);
                    cj = fmaf(js1[k], dAj, cj);
                }
                float env2 = env * env;
                return fmaf(2.0f * env, gi40 + jd.x, (4.0f * (env2 * env)) * (gi41 + jd.y));
            };
            float density = scalar_tail();

            float Bi[4], Bj[4], dBi[4], dBj[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (K3FencePairs || !(c & 1)) asm volatile("" ::: "memory");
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
                if (K3FencePairs || !(l & 1)) asm volatile("" ::: "memory");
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
            rounds.x[aslot][e] = fmaf(gc, x, fmaf(-dot, x, gx) * inv);
            rounds.y[aslot][e] = fmaf(gc, y, fmaf(-dot, y, gy) * inv);
            rounds.z[aslot][e] = fmaf(gc, z, fmaf(-dot, z, gz) * inv);
        }
    }
    __syncthreads_lm();
    // Restore the original 16-lane FP64 order after both FP32 rounds have landed.
    if (group) return;
    double ax = 0.0, ay = 0.0, az = 0.0;
    #pragma unroll 1
    for (int e=alane; e<act_cnt; e+=16) {
        ax += double(rounds.x[aslot][e]);
        ay += double(rounds.y[aslot][e]);
        az += double(rounds.z[aslot][e]);
    }
    ax = wsum64_width<16>(ax);
    ay = wsum64_width<16>(ay);
    az = wsum64_width<16>(az);
    if (i<N && !alane) {
        k3_write_forces_or_baoab<true,false,true,K3FencePairs>(
            i,i,X_IN[3*i],X_IN[3*i+1],X_IN[3*i+2],ax,ay,az,
            FORCE_OUT,X_OUT,X_REF,VEL,MASS,INV_MASS,SQRT_INVM,PERM,
            KE_ACCUM,PARAMS,SEED_I64,RNG_STEP,FLAG,SUB_STEP,ADVANCE_STEPS,
            BAOAB_FLAGS & 1,BAOAB_FLAGS & 2,BAOAB_FLAGS & 4,BAOAB_FLAGS);
    }
}
} // namespace

BAOAB(v10_k3_s16_par2_tape_baoab_f0, 128, par2<160,K3Film<16>>)
BAOAB(v10_k3_s16_par2_c128_tape_baoab_f0, 128, par2<128,Film128>)

// Wave 21. One warp per center, with the same FP64 order as par2.
namespace {
template<int Capacity, class Film>
DEVICE void order16(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ SHIFTS, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) {
    constexpr bool K3FencePairs = Capacity == 128;
    static_assert(sizeof(Film) + 84*8 + 4*48*4 + 16 == (K3FencePairs ? 1728 : 5568));
    const int tid = threadIdx.x, lane = tid & 31, aslot = tid >> 5;
    const int i = 4*blockIdx.x + aslot;
    const bool cache_shifts = NS <= 27;
    const int stride = K3FencePairs ? 1 : 1 + (CAP >> 16);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const auto ACT_NBR = desc_ptr<const gint32*>(DESC, DESC_ACT_NBR);
    const auto ACT_CNT = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const auto G_RED = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const auto scale = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);

    __shared__ __align__(16) double s_shifts[84];
    __shared__ __align__(16) fvec4 gi[4][12];
    __shared__ __align__(16) Film film;
    if (tid < 8*T_ACT*T_ACT) {
        film.s_scale[tid/8][tid%8] = scale[tid];
        film.s_shift[tid/8][tid%8] = shift[tid];
    }
    if (cache_shifts && tid < 3*NS) s_shifts[tid] = SHIFTS[tid];
    if (i < N && lane < 12)
        gi[aslot][lane] = reinterpret_cast<const gvec4*>(G_RED)[12*i+lane];
    __syncthreads_lm();
    if (i >= N) return;  // Warp uniform, after the only CTA barrier.

    const int raw = ACT_CNT[i], act_cnt = raw < 0 ? 0 : (raw > CAP ? CAP : raw);
    int ti = ATYPE[i];
    if (uint32_t(ti) >= uint32_t(T_ACT)) ti = 0;
    const int row = i*CAP;
    const double xi = X_IN[3*i], yi = X_IN[3*i+1], zi = X_IN[3*i+2];
    const fvec4* s_gi_v4 = gi[aslot];
    const float* scalar = reinterpret_cast<const float*>(s_gi_v4 + 8);
    const float gi40 = scalar[8], gi41 = scalar[9];
    double ax = 0., ay = 0., az = 0.;
    #pragma unroll 1
    for (int base = 0; base < act_cnt; base += 32) {
        #pragma clang fp contract(off)
        const int e = base + lane;
        const uint32_t tag = e < act_cnt ? uint32_t(ACT_NBR[row+e]) : 0xffffffffu;
        int j = (tag >> 10) & 16383, sid = tag & 1023, tj = tag >> 24;
        float fx = 0.f, fy = 0.f, fz = 0.f;
        if (j < N && sid < NS) {
            // Exact W19 arithmetic and per-capacity fence placement.
            if (tj >= T_ACT) tj = 0;

            const int64_t j64 = static_cast<int64_t>(j);
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            double xj = X_IN[3 * j64 + 0];
            double yj = X_IN[3 * j64 + 1];
            double zj = X_IN[3 * j64 + 2];
            fvec4 js0 = gj[8];
            if constexpr (K3FencePairs) asm volatile("" ::: "memory");
            fvec4 js1 = gj[8 + stride];
            if constexpr (K3FencePairs) asm volatile("" ::: "memory");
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
            // E2c retires js1 and jd first. C128 also splits each adjacent load pair.
            auto scalar_tail = [&]() {
                #pragma clang fp contract(off)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int c = 4 + k;
                    if (k == 2 || (K3FencePairs && (k & 1))) asm volatile("" ::: "memory");
                    float Ri, Rj, dAi, dAj;
                    channel(c, Ri, Rj, dAi, dAj);
                    ci = fmaf(scalar[c], dAi, ci);
                    cj = fmaf(js1[k], dAj, cj);
                }
                float env2 = env * env;
                return fmaf(2.0f * env, gi40 + jd.x, (4.0f * (env2 * env)) * (gi41 + jd.y));
            };
            float density = scalar_tail();

            float Bi[4], Bj[4], dBi[4], dBj[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (K3FencePairs || !(c & 1)) asm volatile("" ::: "memory");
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
                if (K3FencePairs || !(l & 1)) asm volatile("" ::: "memory");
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
            fx = fmaf(gc, x, fmaf(-dot, x, gx) * inv);
            fy = fmaf(gc, y, fmaf(-dot, y, gy) * inv);
            fz = fmaf(gc, z, fmaf(-dot, z, gz) * inv);
        }
        // All lanes participate even if this row ends before lane 16.
        const float ux = __shfl_down_sync(0xffffffffu, fx, 16);
        const float uy = __shfl_down_sync(0xffffffffu, fy, 16);
        const float uz = __shfl_down_sync(0xffffffffu, fz, 16);
        if (lane < 16 && e < act_cnt) {
            ax += double(fx); ay += double(fy); az += double(fz);
            if (e+16 < act_cnt) {
                ax += double(ux); ay += double(uy); az += double(uz);
            }
        }
    }
    ax = wsum64_width<16>(ax);
    ay = wsum64_width<16>(ay);
    az = wsum64_width<16>(az);
    if (!lane) {
        k3_write_forces_or_baoab<true,false,true,K3FencePairs>(
            i,i,xi,yi,zi,ax,ay,az,FORCE_OUT,X_OUT,X_REF,VEL,MASS,INV_MASS,SQRT_INVM,
            PERM,KE_ACCUM,PARAMS,SEED_I64,RNG_STEP,FLAG,SUB_STEP,ADVANCE_STEPS,
            BAOAB_FLAGS & 1,BAOAB_FLAGS & 2,BAOAB_FLAGS & 4,BAOAB_FLAGS);
    }
}
} // namespace
BAOAB(v10_k3_order16_w32_c160_tape_baoab_f0, 128, order16<160,K3Film<16>>)
BAOAB(v10_k3_order16_w32_c128_tape_baoab_f0, 128, order16<128,Film128>)

namespace {
// Keep each pair's four states live in LMS. No staging of PK4 weights.
// While writing layer L, the opposite warp owns rows 2..3 in XOR order.
struct alignas(16) PairTile {
    ROStateCompact states[4];
    float act[2][4][96];
};
static_assert(sizeof(PairTile) == 3968 && sizeof(Scratch) <= 96*sizeof(float));
static_assert(16 + sizeof(ROWeights) + sizeof(PairTile) == 4192);
static_assert(16 + sizeof(ROWeights) + 2*sizeof(PairTile) == 8160);

template<Layer L, bool Energy>
DEVICE void kpart2_layer(PairTile& s, Derivatives<2>& reg, const gvec4* weights,
                         const gfloat* bias, const gfloat* fw3, const gdouble* out_bias,
                         gdouble* atom_e, const gint32* types, int base, int N, int T,
                         float fb3, int p, int lane) {
    constexpr int K = L == F0 ? 64 : 96, C = L == B0 ? 2 : 3;
    constexpr int panels = K/8, pitch = 32*C, src = int(L)&1, dst = 1-src;
    const int first = panels*p, owner = 2*p;
    const gvec4* wp = weights + first*pitch + lane;
    float acc[4][C] = {};
    fvec4 q[C], next[C];
    fetch_panel(wp,q);
    // Drain the last pair explicitly. Neither warp reads past its K slice.
    #pragma unroll 1
    for (int t=0; t<panels-2; t+=2) {
        fetch_panel(wp+(t+1)*pitch,next);
        split_panel(s.act[src],owner,4*(first+t),q,acc);
        fetch_panel(wp+(t+2)*pitch,q);
        split_panel(s.act[src],owner,4*(first+t+1),next,acc);
    }
    fetch_panel(wp+(panels-1)*pitch,next);
    split_panel(s.act[src],owner,4*(first+panels-2),q,acc);
    split_panel(s.act[src],owner,4*(first+panels-1),next,acc);

    // The remote partial sum lands in the destination row. Each owner reads and
    // replaces its own column, then publishes the completed activation.
    #pragma unroll
    for (int b=2; b<4; ++b) {
        #pragma unroll
        for (int n=0; n<C; ++n) s.act[dst][owner^b][lane+32*n] = acc[b][n];
    }
    __syncthreads_lm();
    #pragma unroll
    for (int h=0; h<2; ++h) {
        int a = owner+h, i = base+a;
        double energy = 0.0;
        #pragma unroll
        for (int n=0; n<C; ++n) {
            int j = lane+32*n;
            float z = acc[h][n] + s.act[dst][a][j];
            float y;
            if constexpr (L == F0) {
                int ti = i < N ? clamp_type(types[i],T) : 0;
                y = silu(z + bias[96*ti+j],reg.d0[h][n]);
            } else if constexpr (L == F1) {
                y = s.act[src][a][j] + silu(z + bias[j],reg.d1[h][n]);
            } else if constexpr (L == F2) {
                float w = fw3[j], d;
                float v = silu(z + bias[j],d);
                if constexpr (Energy) energy += double(v+s.act[src][a][j])*double(w);
                y = w*d;
                reg.skip[h][n] = w;
            } else if constexpr (L == B2) {
                reg.skip[h][n] += z;
                y = reg.skip[h][n]*reg.d1[h][n];
            } else if constexpr (L == B1) {
                y = (reg.skip[h][n]+z)*reg.d0[h][n];
            } else {
                y = z;
            }
            s.act[dst][a][j] = y;
        }
        if constexpr (L == F2 && Energy) {
            double e = wsum64_3arg(energy);
            if (!lane && i < N) atom_e[i] = e + double(fb3) + out_bias[clamp_type(types[i],T)];
        }
    }
    __syncthreads_lm();
}

template<int Pairs, bool Energy>
DEVICE void kpart2(K2_P1_ARGS) {
    static_assert(Pairs == 1 || Pairs == 2);
    __shared__ __align__(16) ROWeights rw;
    __shared__ __align__(16) PairTile tiles[Pairs];
    int warp = threadIdx.x>>5, lane = threadIdx.x&31, p = warp&1;
    int base = 4*(Pairs*blockIdx.x + (warp>>1));
    int group = lane>>3, a = 2*p+group, i = base+a;
    auto& s = tiles[warp>>1];
    rw.load(a1,a2,wp2,threadIdx.x);
    __syncthreads_lm();
    // Both pairs stay in every CTA barrier, including the empty tail pair.
    auto row = red + 48*(i < N ? i : 0);
    if (group < 2)
        ro_fwd<2>(rw,row,s.states[a],Features<1>{s.act[0][a]},mean0,meanp,lane);
    __syncthreads_lm();
    Derivatives<2> reg;
    kpart2_layer<F0,Energy>(s,reg,fw0_pk4,b0_type,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<F1,Energy>(s,reg,fw1_pk4,fb1,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<F2,Energy>(s,reg,fw2_pk4,fb2,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<B2,Energy>(s,reg,fw2_t_pk4,nullptr,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<B1,Energy>(s,reg,fw1_t_pk4,nullptr,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<B0,Energy>(s,reg,fw0_t64_pk4,nullptr,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    if (group < 2) {
        auto tmp = reinterpret_cast<Scratch*>(s.act[1][a]);
        ro_bwd<2>(g_red,rw,i,lane,N,s.states[a],Features<1>{s.act[0][a]},*tmp,row);
    }
}
} // namespace

K2(v10_k2_ro8_b4_kpart2_128t_e0, 128, kpart2<2,false>)
K2(v10_k2_ro8_b4_kpart2_128t_e1, 128, kpart2<2,true>)
