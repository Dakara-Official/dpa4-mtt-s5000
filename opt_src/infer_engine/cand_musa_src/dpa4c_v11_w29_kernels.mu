// ABI 2704. Group 5 supplies device helpers without exporting kernels.
static_assert(V7_GROUP == 11 || V7_GROUP == 12);
#define V7_NS12_STRIDED 1
#if V7_GROUP == 11
#define V7_W19_READOUT 1
#else
#define V7_K3_FENCE_B256 1
#define V7_SYM_1TE_STRIDED 1
#define V7_E2C_STRIDED 1
#endif
#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")

#if V7_GROUP == 11
// Include the frozen helpers under the same FP policy as the edge16 controls.
// Each split-K layer below keeps explicit fmaf and an ordered reduction.
#include "w29_edge.inc"

namespace wsk {
// All shuffles follow the K loop. Keep the lower addend first at both
// stages of (p0+p1)+(p2+p3). Each octet retains one of the four atoms.
template<int Delta>
DEVICE float scatter(float a, float b, bool high) {
    float peer = __shfl_xor_sync(0xffffffffu, high ? a : b, Delta);
    return high ? peer+b : a+peer;
}

DEVICE float reduce4(fvec4 acc, int part) {
    float a = scatter<8>(acc.x,acc.y,part&1);
    float b = scatter<8>(acc.z,acc.w,part&1);
    return scatter<16>(a,b,part>=2);
}

// NS12 seeds partition zero before its first FMA. Separate the contiguous
// K slices by one float4 on all intermediate planes.
struct alignas(16) NsFit {
    ROWeights rw;
    ROStateCompact states[4];
    float act[2][96*4+12];
    union { float skip[96*4]; WaveScratch wave[4]; };
};
struct alignas(16) Ns12Tile {
    union { lowreg::MultiEdge<3> edge; NsFit fit; };
    float red[4][48];
};
static_assert(sizeof(Ns12Tile)+16 <= 9568);

struct NsLayers {
    float d0, d1;

    template<Layer L>
    DEVICE void layer(NsFit& s, const gvec4* __restrict__ weights, const gfloat* bias,
                      const gfloat* w3, const gint32* types, int N, int T) {
        #pragma clang fp contract(off)
        constexpr int C = L==B0 ? 64 : 96, Span = L==F0 ? 16 : 24, src = int(L)&1;
        const int tid = threadIdx.x, warp = tid>>5, part = (tid&31)>>3;
        const int j = warp*8+(tid&7);
        if (j<C) {
            fvec4 acc{};
            if (!part) {
                #pragma unroll
                for (int b=0; b<4; ++b) {
                    if constexpr (L==F0) {
                        int i = 4*blockIdx.x+b;
                        acc[b] = bias[96*clamp_type(types[i<N ? i : 0],T)+j];
                    } else if constexpr (L==F1 || L==F2) acc[b] = bias[j];
                    else if constexpr (L==B2) acc[b] = w3[j];
                    else if constexpr (L==B1) acc[b] = s.skip[4*j+b];
                }
            }
            const float* in = s.act[src]+part*(4*Span+(L==F0 ? 0 : 4));
            #pragma unroll 2
            for (int t=0; t<Span/4; ++t) {
                fvec4 q = weights[t*C*4+tid];
                #pragma unroll
                for (int k=0; k<4; ++k) {
                    fvec4 x = reinterpret_cast<const fvec4*>(in)[4*t+k];
                    #pragma unroll
                    for (int b=0; b<4; ++b) acc[b] = fmaf(x[b],q[k],acc[b]);
                }
            }
            const int slot = 4*j+part, padded = slot+4*(warp/3);
            float z = reduce4(acc,part), y = z;
            if constexpr (L==F0 || L==F1 || L==F2) {
                float d;
                float h = silu(z,d);
                if constexpr (L==F0) {
                    d0 = d;
                    y = h;
                } else if constexpr (L==F1) {
                    d1 = d;
                    y = s.act[src][padded]+h;
                } else y = w3[j]*d;
            } else if constexpr (L==B2) {
                s.skip[slot] = z;
                y = z*d1;
            } else if constexpr (L==B1) y = z*d0;
            s.act[1-src][L==B0 ? slot : padded] = y;
        }
        __syncthreads_lm();
    }
};

DEVICE void ns12(FUSED_ARGS) {
    #include "w29_ns12.inc"
    auto& s = tile.fit;
    s.rw.load(desc_ptr<const gfloat*>(D,DESC_A1),desc_ptr<const gfloat*>(D,DESC_A2),
              desc_ptr<const gfloat*>(D,DESC_WP2),threadIdx.x);
    __syncthreads_lm();
    auto plane = s.act[0];
    if (warp<4)
        wave32_fwd<4>(s.rw,tile.red[warp],s.states[warp],Features<4>{plane+warp},mean0,meanp,lane);
    __syncthreads_lm();
    NsLayers fit;
    const auto w3 = desc_ptr<const gfloat*>(D,DESC_FW3);
    fit.layer<F0>(s,fw0_pk4,desc_ptr<const gfloat*>(D,DESC_B0_TYPE),w3,types,N,T);
    fit.layer<F1>(s,fw1_pk4,desc_ptr<const gfloat*>(D,DESC_FB1),w3,types,N,T);
    fit.layer<F2>(s,fw2_pk4,desc_ptr<const gfloat*>(D,DESC_FB2),w3,types,N,T);
    fit.layer<B2>(s,fw2_t_pk4,nullptr,w3,types,N,T);
    fit.layer<B1>(s,fw1_t_pk4,nullptr,w3,types,N,T);
    fit.layer<B0>(s,fw0_t64_pk4,nullptr,w3,types,N,T);
    reverse_ns<4>(desc_ptr<gfloat*>(D,DESC_G_RED),start,N,s.rw,tile.red,s.states,plane,s.wave,warp,lane);
}

// O4 accumulates from +0 and adds bias after reduction. Ping-pong the
// planes so that a writer cannot overtake another warp's last read.
struct alignas(16) Plane { float x[96][4]; };
struct alignas(16) O4Fit {
    ROStateCompact states[4];
    Plane act;
    union { Plane next; Scratch scratch[4]; };
    float d0[384], d1[384], seed[384];
};
template<int C> struct alignas(16) O4Tile {
    ROWeights rw;
    union { CompactEdge<2,C> edge; O4Fit fit; };
    float red[4][48];
};
static_assert(sizeof(O4Tile<128>)+16 == 9696 && sizeof(O4Tile<192>)+16 <= 14000);

template<Layer L>
DEVICE void layer(O4Fit& s, const gvec4* __restrict__ weights, const gfloat* bias,
                  const gfloat* w3, const gint32* types, int base, int N, int T, int w, int lane) {
    #pragma clang fp contract(off)
    constexpr int span = L==F0 ? 16 : 24, groups = L==B0 ? 2 : 3;
    const int kp = lane>>3, oc = lane&7;
    const Plane& src = (int(L)&1) ? s.next : s.act;
    Plane& dst = (int(L)&1) ? s.act : s.next;
    fvec4 acc[groups]{};
    // [panel][warp][group][partition][channel][4]. All four atoms reuse q.
    #pragma unroll 2
    for (int t=0; t<span/4; ++t) {
        fvec4 q[groups];
        fetch_panel(weights+((t*4+w)*groups)*32+lane,q);
        #pragma unroll
        for (int k=0; k<4; ++k) {
            fvec4 x = *reinterpret_cast<const fvec4*>(src.x[kp*span+4*t+k]);
            #pragma unroll
            for (int g=0; g<groups; ++g) {
                #pragma unroll
                for (int b=0; b<4; ++b) acc[g][b] = fmaf(x[b],q[g][k],acc[g][b]);
            }
        }
    }
    #pragma unroll
    for (int g=0; g<groups; ++g) {
        const int j = (w*groups+g)*8+oc, slot = 4*j+kp;
        float z = reduce4(acc[g],kp), y = z;
        if constexpr (L==F0 || L==F1 || L==F2) {
            int ti = 0;
            if constexpr (L==F0) {
                int i = base+kp;
                ti = i<N ? clamp_type(types[i<N ? i : base],T) : 0;
            }
            float deriv;
            float h = silu(z+bias[96*ti+j],deriv);
            if constexpr (L==F0) {
                s.d0[slot] = deriv;
                y = h;
            } else if constexpr (L==F1) {
                s.d1[slot] = deriv;
                y = src.x[j][kp]+h;
            } else {
                y = deriv*w3[j];
            }
        } else if constexpr (L==B2) {
            float seed = w3[j]+z;
            s.seed[slot] = seed;
            y = seed*s.d1[slot];
        } else if constexpr (L==B1) {
            y = (s.seed[slot]+z)*s.d0[slot];
        }
        dst.x[j][kp] = y;
    }
    __syncthreads_lm();
}

template<int C>
DEVICE void o4(FUSED_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) O4Tile<C> tile;
    int w = threadIdx.x>>5, l = threadIdx.x&31;
    int base = 4*blockIdx.x, i = base+w;
    float* row = tile.red[w];
    tile.rw.load(desc_ptr<const gfloat*>(D,DESC_A1),desc_ptr<const gfloat*>(D,DESC_A2),
                 desc_ptr<const gfloat*>(D,DESC_WP2),threadIdx.x);
    lowreg::produce16<false>(x,types,nbr,cnt,shifts,scale,shift,pairs,
        desc_ptr<gvec4*>(D,DESC_EDGE_DR),desc_ptr<gint32*>(D,DESC_ACT_CNT),
        err,N,T,cap,ns,tile.edge,row);
    __syncthreads_lm();
    auto& s = tile.fit;
    auto& state = s.states[w];
    Features<4> f{reinterpret_cast<float*>(&s.act)+w};
    if (l<8) ro_fwd<1>(tile.rw,row,state,f,mean0,meanp,l);
    if (i>=N) {
        __syncwarp(0xffffffffu);
        f[l] = f[32+l] = 0.0f;
    }
    const auto w3 = desc_ptr<const gfloat*>(D,DESC_FW3);
    __syncthreads_lm();
    layer<F0>(s,fw0_pk4,desc_ptr<const gfloat*>(D,DESC_B0_TYPE),w3,types,base,N,T,w,l);
    layer<F1>(s,fw1_pk4,desc_ptr<const gfloat*>(D,DESC_FB1),w3,types,base,N,T,w,l);
    layer<F2>(s,fw2_pk4,desc_ptr<const gfloat*>(D,DESC_FB2),w3,types,base,N,T,w,l);
    layer<B2>(s,fw2_t_pk4,nullptr,w3,types,base,N,T,w,l);
    layer<B1>(s,fw1_t_pk4,nullptr,w3,types,base,N,T,w,l);
    layer<B0>(s,fw0_t64_pk4,nullptr,w3,types,base,N,T,w,l);
    if (l<8) ro_bwd<1>(desc_ptr<gfloat*>(D,DESC_G_RED),tile.rw,i,l,N,state,f,s.scratch[w],row);
}
} // namespace wsk

FUSED(v11_k12_a01s_ns12_wsk_e0, 384, wsk::ns12)
FUSED(v11_k12_o4_wsk4_edge16_c128_a08m_e0, 128, wsk::o4<128>)
static_assert(16 + sizeof(FusedO4<2,192>) == 17248);
FUSED(v11_k12_o4_warp9_edge16_c192_a08m_e0, 128, warp9_edge16<2,192,false>)
// Same arithmetic and row bounds as the two-species controls. Only the
// species source changes. Do not substitute the 3-species readout here.
FUSED(v11_k12_o4_warp9_edge16_c128_typed_t2_e0, 128, warp9_edge16<2,128,true>)
FUSED(v11_k12_o4_warp9_edge16_c192_typed_t2_e0, 128, warp9_edge16<2,192,true>)

static_assert(sizeof(CompactEdge<3,192>) == 13056);
static_assert(sizeof(ChannelWithoutRO) == 16256);
static_assert(16 + sizeof(FusedO4<3,192>) == 17248);

FUSED(v11_k12_o4_warp9_edge16_c192_a01m_e0, 128, warp9_edge16<3,192,false>)
FUSED(v11_k12_o4_warp9_edge16_c192_typed_a01m_e0, 128, warp9_edge16<3,192,true>)

// The first order16 template argument controls only the load fences. Keep
// each certified schedule and FiLM table. CAP and ACT_CNT drive all indexing.
BAOAB(v11_k3_order16_edge16_c192_t2_tape_baoab_f0, 128, order16_edge16<128,Film128,false>)
BAOAB(v11_k3_order16_edge16_c192_t2_tape_baoab_f1, 128, order16_edge16<128,Film128,true>)
BAOAB(v11_k3_order16_edge16_c192_t3_tape_baoab_f0, 128, order16_edge16<160,K3Film<16>,false>)
BAOAB(v11_k3_order16_edge16_c192_t3_tape_baoab_f1, 128, order16_edge16<160,K3Film<16>,true>)

namespace {
// For wrapped neighbors, f_j lies in [0,1]. An accepted pair requires
// [a,a+1] to intersect [-q,q], a = (shift - x_i) . inv[:,d] and
// q = r_list / h_d + outward roundoff allowance. Keep doubtful shifts.
__device__ __forceinline__ bool possible(const double* p, int stride,
                                         double x, double y, double z) {
    #pragma clang fp contract(off)
    const double a = x*p[0] + y*p[stride] + z*p[2*stride];
    const double q = p[3*stride];
    return !(a > q || a < -1.0 - q);
}
}

extern "C" __global__ __launch_bounds__(128) void v11_md_nblist_triclinic_mask(
    const double* __restrict__ X, const double* __restrict__ SHIFTS,
    const double* __restrict__ R_LIST_SQ, int* __restrict__ NBR, int* __restrict__ CNT,
    int* __restrict__ ERR, const int* __restrict__ GATE, const double* __restrict__ PLANES,
    int N, int NS, int ZERO_SHIFT_ID, int CAP) {
#ifdef DPA4C_DEVICE_ONLY
    // Match the default FP64 cutoff expression in the frozen MD unit.
    #pragma clang fp contract(on)
#endif
    const int i = blockIdx.x;
    if (!GATE[0] || i >= N) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned below = (1u << lane) - 1u;
    const double xi = X[3*i], yi = X[3*i+1], zi = X[3*i+2], cut = R_LIST_SQ[0];
    const int stride = 1 + (NS >> 16);  // NS <= 1024, avoid a 256-bit plane load
    __shared__ __align__(16) int hits[4];
    int count = 0;
    for (int base = 0; base < NS; base += 32) {
        // All four warps construct the same uniform mask. Project the
        // supplied shifts, so permuting the table preserves its order.
        const int id = base + lane, safe = id < NS ? id : 0;
        const double x = SHIFTS[3*safe] - xi;
        const double y = SHIFTS[3*safe+1] - yi;
        const double z = SHIFTS[3*safe+2] - zi;
        bool live = id < NS && possible(PLANES, stride, x, y, z)
                            && possible(PLANES+4, stride, x, y, z)
                            && possible(PLANES+8, stride, x, y, z);
        unsigned mask = __ballot_sync(0xffffffffu, live);
        for (; mask; mask &= mask-1) {
            const int s = base + __ffs(mask) - 1;
            const double sx = SHIFTS[3*s], sy = SHIFTS[3*s+1], sz = SHIFTS[3*s+2];
            // Five consecutive ballots per warp cover 640 atoms per CTA.
            // One prefix exchange per tile preserves shift-major, then j order.
            constexpr int Rounds = 5;
            for (int tile = 0; tile < N; tile += 128*Rounds) {
                const int start = tile + warp*32*Rounds + lane;
                unsigned ballots[Rounds];
                int total = 0;
                #pragma unroll
                for (int k = 0; k < Rounds; ++k) {
                    const int j = start + 32*k;
                    const int64_t at = 3*int64_t(j < N ? j : 0);
                    const double dx = (X[at] - xi) + sx;
                    const double dy = (X[at+1] - yi) + sy;
                    const double dz = (X[at+2] - zi) + sz;
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    const bool keep = j < N && r2 <= cut && (j != i || s != ZERO_SHIFT_ID);
                    ballots[k] = __ballot_sync(0xffffffffu, keep);
                    total += __popc(ballots[k]);
                }
                if (!lane) hits[warp] = total;
                __syncthreads_lm();
                int pos = count;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (w < warp) pos += hits[w];
                    count += hits[w];
                }
                __syncthreads_lm();
                #pragma unroll
                for (int k = 0; k < Rounds; ++k) {
                    const unsigned bits = ballots[k];
                    const int dst = pos + __popc(bits & below);
                    if ((bits & (1u << lane)) && dst < CAP)
                        NBR[int64_t(i)*CAP + dst] = ((start + 32*k) << 10) | s;
                    pos += __popc(bits);
                }
            }
        }
    }
    if (!threadIdx.x) {
        if (count > CAP) atomicMax(ERR, count);
        CNT[i] = count < CAP ? count : CAP;
    }
}

#elif V7_GROUP == 12
#include "w29_half.inc"

namespace armor {
constexpr unsigned Slots = 192, Empty = 255;
static_assert(MAIL_CAP == 64 && Slots == MAIL_CAP + 128 && Slots <= Empty);

template<bool Pack>
DEVICE void assign(const int* nbr, const int* cnt, int* nbr_slot, int* in_cnt,
                   RebuildStatus* status, const int* types, int n, int cap, int ns, int t_act) {
    const bool gated = ns < 0;
    if (gated && !status->gate) return;
    const int t = blockIdx.x * 128 + threadIdx.x;
    // Clear and reserve are separate graph nodes, just as in group 5.
    if (!cap) {
        if (t < n) in_cnt[t] = 0;
        if (!t) status->slot_err = 0;
        return;
    }
    const int i = t >> 5, lane = t & 31;
    if (i >= n) return;
    if (gated) ns = -ns;
    const int count = cnt[i];
    if (Word(count) > Word(cap)) {
        if (!lane) slot_error(status, gated, 1);
        return;
    }
    for (int k = lane; k < count; k += 32) {
        const int at = i * cap + k;
        Word raw = Word(nbr[at]), slot = Empty;
        const int j = raw >> 10, sid = raw & 1023;
        bool bad = j >= n || j >= 16384 || i == j || sid >= ns;
        if constexpr (Pack) {
            bad |= sid >= 32 || Word(t_act - 1) >= 4;
            Word tj = Word(types[bad ? 0 : j]);
            bad |= tj >= Word(t_act);
            raw |= tj << 5;
        }
        if (bad) {
            slot_error(status, gated, 1);
            raw = 0;
        } else if ((i < j) ^ ((i ^ j) & 1)) {
            slot = Word(atomicAdd(in_cnt + j, 1));
            if (slot >= Slots) {
                slot_error(status, gated, 2);
                slot = Empty;
            }
        }
        nbr_slot[at] = int((slot << 24) | raw);
    }
}
} // namespace armor

extern "C" __global__ __launch_bounds__(128) void v11_nb_assign_owner_slots_m192(
    const int* nbr, const int* cnt, int* nbr_slot, int* in_cnt, RebuildStatus* status,
    int n, int cap, int ns) {
    armor::assign<false>(nbr, cnt, nbr_slot, in_cnt, status, nullptr, n, cap, ns, 0);
}
extern "C" __global__ __launch_bounds__(128) void v11_nb_assign_owner_slots_m192_pack(
    const int* nbr, const int* cnt, int* nbr_slot, int* in_cnt, RebuildStatus* status,
    const int* types, int n, int cap, int ns, int t_act) {
    armor::assign<true>(nbr, cnt, nbr_slot, in_cnt, status, types, n, cap, ns, t_act);
}

// Narrow compact storage is used only for rows bounded by 128. The wide
// specialization reserves a further 64 aligned fvec4 records per warp.
#define HALF_FRONT(NAME, COMPACT, T, C, PACK) \
extern "C" __global__ __launch_bounds__(128) void NAME(GEOM_K1_ARGS) { \
    lowreg::prepare_m192<COMPACT,T,true,true,PACK,C>(K1_INPUTS, geom16, n, types, cap, ns); \
}
HALF_FRONT(v11_k1_compact_m192_pack, true, 2, 128, true)
HALF_FRONT(v11_k1_wide_m192_pack, true, 2, 192, true)
HALF_FRONT(v11_k1_general_m192_pack, false, 3, 192, true)
HALF_FRONT(v11_k1_general_m192, false, 3, 192, false)

namespace armor {
// Retain the original FiLM, gradient staging and XOR tree. Keep the overflow
// pointer out of the evaluator's argument list and split only the final store.
template<int Lanes>
DEVICE void half_step(CORE_IN, double* local, gvec4* mail, gvec4* mail_ovf, int* err,
                      const int* rng, int n, int t_act, int cap, int offset) {
    const int tid = threadIdx.x, lane = tid % Lanes, w = tid / Lanes;
    const int i = edge::atom<Lanes>(), safe = i < n ? i : 0;
    const int stride = 1 + (cap >> 16);
    const int epoch = rng[1] + offset;
    __shared__ __align__(16) edge::Shared<3,Lanes> film;
    if (tid < 8 * t_act * t_act) {
        film.s_scale[tid/8][tid%8] = SCALE8[tid];
        film.s_shift[tid/8][tid%8] = SHIFT8[tid];
    }
    int count = 0, ti = 0;
    if (i < n) {
        ti = ATYPE[safe];
        if (Word(ti) >= Word(t_act)) ti = 0;
        for (int k = lane; k < 48; k += Lanes)
            film.gi[w][k] = G_RED[48 * int64_t(safe) + k];
        int raw = ACT_CNT[safe];
        count = raw < 0 ? 0 : (raw > cap ? cap : raw);
    }
    __syncthreads_lm();

    double x = 0, y = 0, z = 0;
    const auto* gi = reinterpret_cast<const fvec4*>(film.gi[w]);
    #pragma unroll 1
    for (int e = lane; e < count; e += Lanes) {
        #pragma clang fp contract(off)
        const int at = safe * cap + e;
        const Word tag = Word(ACT_NBR[at]);
        const int j = (tag >> 10) & 16383, slot = tag & 1023;
        int tj = tag >> 24;
        if (j >= n || Word(slot) >= Slots) {
            atomicMax(err, 1);
            continue;
        }
        if (tj >= t_act) tj = 0;
        auto f = edge::evaluate(film, gi, film.gi[w]+32, G_RED, SPLINE_TAB,
                                geom16[at], j, ti, tj, t_act, stride);
        x += double(f.x); y += double(f.y); z += double(f.z);
        if (slot < MAIL_CAP) edge::send(mail, n, j, slot, f, epoch);
        else edge::send(mail_ovf, n, j, slot - MAIL_CAP, f, epoch);
    }
    x = edge::sum_lanes<Lanes>(x);
    y = edge::sum_lanes<Lanes>(y);
    z = edge::sum_lanes<Lanes>(z);
    if (!lane && i < n) {
        local[3*i] = x; local[3*i+1] = y; local[3*i+2] = z;
    }
}
} // namespace armor

#define HALF_STEP(NAME, LANES) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    CORE_IN, double* __restrict__ local, gvec4* __restrict__ mail, gvec4* __restrict__ mail_ovf, \
    int* __restrict__ err, const int* __restrict__ rng_state, int n, int t_act, int cap, int ns, int epoch_offset) { \
    (void)ns; \
    armor::half_step<LANES>(ATYPE, SPLINE_TAB, ACT_NBR, ACT_CNT, SCALE8, SHIFT8, G_RED, geom16, \
                           local, mail, mail_ovf, err, rng_state, n, t_act, cap, epoch_offset); \
}
HALF_STEP(v11_k3_half_s8_m192, 8)
HALF_STEP(v11_k3_half_s16_m192, 16)

extern "C" __global__ __launch_bounds__(128) void v11_baoab_gather_sa_w4_m192_tape(
    MD_STATE, double* __restrict__ force, MD_TAPE, const double* __restrict__ local,
    const gvec4* __restrict__ mail, const gvec4* __restrict__ mail_ovf,
    const int* __restrict__ in_cnt, MD_DIMS, int epoch_offset) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int i = blockIdx.x * 32 + l;
    const int epoch = rng_state[1] + epoch_offset;
    int count = i < n ? in_cnt[i] : 0;
    if (Word(count) > armor::Slots) {
        if (!w) atomicMax(flag, 4);
        count = 0;
    }
    const int primary = count < MAIL_CAP ? count : MAIL_CAP;
    Force<double> f{};
    #pragma unroll 1
    for (int s = w; s < primary; s += 4)
        edge::add_packet(f, mail[s * pitch(n) + i], epoch);

    __shared__ __align__(16) double partial[4][3][32];
    partial[w][0][l] = f.x;
    partial[w][1][l] = f.y;
    partial[w][2][l] = f.z;
    __syncthreads_lm();
    if (w) return;
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        f.x += partial[k][0][l];
        f.y += partial[k][1][l];
        f.z += partial[k][2][l];
    }
    int fl = 0;
    if (i < n) {
        // Only the leader reads overflow, strictly in increasing slot order.
        #pragma unroll 1
        for (int s = MAIL_CAP; s < count; ++s)
            edge::add_packet(f, mail_ovf[(s - MAIL_CAP) * pitch(n) + i], epoch);
        f.x += local[3*i]; f.y += local[3*i+1]; f.z += local[3*i+2];
        if (flags & (4 | 8)) {
            force[3*i] = f.x; force[3*i+1] = f.y; force[3*i+2] = f.z;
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
#endif
