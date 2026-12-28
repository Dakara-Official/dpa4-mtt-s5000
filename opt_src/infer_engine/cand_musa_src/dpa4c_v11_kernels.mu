// ABI 2702. W25-I1c (106c086), W26-I2b (fb9ec74), W27-I2 (4d5773a), W28-I1 (0d4d5e9).
static_assert(V7_GROUP == 8 || V7_GROUP == 9 || V7_GROUP == 10);
#if V7_GROUP == 10
#define V7_W19_READOUT 1
#define V7_NS12_STRIDED 1
#endif
// Group 5 supplies the frozen helpers and FP64 kick without exporting kernels.
#pragma push_macro("V7_GROUP")
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#pragma pop_macro("V7_GROUP")

#if V7_GROUP == 8
// Four independent warps, each processing two adjacent quartets in R-first order.
namespace {
struct alignas(16) Plane { fvec4 v[96][2]; };
using Acc = fvec4[3][2];
struct alignas(16) TileB8 {
    Plane s_act;
    ROStateCompact states[8];
};
static_assert(sizeof(TileB8) == 4864 && sizeof(TileB8)*4+16 == 19472);

namespace direct {
// The pinned Scratch is 288 B, so four would overrun channels 64..95.
// Keep its eight v/qdu rows there and put du_z in the eight unused pq
// positions [6..11,18,19]. The other quartet's state stays intact.
static_assert(sizeof(Scratch) == 288 && sizeof(Plane) == 96*8*sizeof(float));
static_assert(4*8*8*sizeof(float) == 32*8*sizeof(float));
__host__ __device__ constexpr int zslot(int ch) { return 6+ch+(ch >= 6 ? 6 : 0); }
constexpr bool disjoint() {
    for (int ch=0; ch<8; ++ch) {
        if (zslot(ch) >= 20 || (ch && zslot(ch) <= zslot(ch-1))) return false;
        for (int p=0; p<2; ++p)
            for (int c=0; c<5; ++c)
                if (zslot(ch) == p*PQ_STRIDE+c+(c >= 3)) return false;
    }
    return true;
}
static_assert(disjoint());

struct CompactView {
    float (*v)[8], (*qdu)[8], *pq;
    DEVICE void put(int ch, XYZ u, XYZ d, XYZ q) {
        v[0][ch] = u.x; v[2][ch] = u.y; v[4][ch] = u.z;
        v[1][ch] = d.x; v[3][ch] = d.y; pq[zslot(ch)] = d.z;
        qdu[0][ch] = q.x; qdu[1][ch] = q.y; qdu[2][ch] = q.z;
    }
    DEVICE XYZ du(int ch) const {
        return {v[1][ch], v[3][ch], pq[zslot(ch)]};
    }
};
} // namespace direct
} // namespace

#include "v11_helpers.inc"

namespace {
template<int NC>
DEVICE void mac(fvec4 a, const fvec4 (&q)[NC], int k, int r, Acc& acc) {
    #pragma clang fp contract(off)
    #pragma unroll
    for (int n=0; n<NC; ++n) {
        #pragma unroll
        for (int b=0; b<4; ++b)
            acc[n][r][b] = fmaf(a[b],q[n][k],acc[n][r][b]);
    }
}

template<int K, int NC>
DEVICE void product(const Plane& act, const gvec4* __restrict__ weights, int lane, Acc& acc) {
    const gvec4* wp = weights+lane;
    #pragma unroll 1
    for (int t=0; t<K/4; ++t) {
        fvec4 q[NC];
        fetch_panel(wp+t*32*NC,q);
        #pragma unroll
        for (int r=0; r<2; ++r) {
            if (r) asm volatile("" ::: "memory");
            #pragma unroll
            for (int k=0; k<4; ++k) mac(act.v[4*t+k][r],q,k,r,acc);
        }
    }
}

template<bool Residual>
DEVICE void activate(Plane& act, Acc& acc, gvec4* tape, const gfloat* bias,
                     int base, int lane, int N) {
    #pragma clang fp contract(off)
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = 32*n+lane;
        float seed = bias[j];
        #pragma unroll
        for (int r=0; r<2; ++r) {
            fvec4 h, ds;
            #pragma unroll
            for (int b=0; b<4; ++b) {
                float d;
                h[b] = direct::silu(acc[n][r][b],d);
                ds[b] = d;
            }
            if constexpr (Residual) h = act.v[j][r]+h;
            act.v[j][r] = h;
            if (r == 0 || base+4 < N) tape[96*r+j] = ds;
            acc[n][r] = (fvec4)seed;
        }
    }
    __syncwarp(0xffffffffu);
}

template<bool Reset>
DEVICE void adjoint(Plane& act, Acc& acc, const gvec4* tape, int base, int lane, int N) {
    #pragma clang fp contract(off)
    // N <= 16384. Keep the zero displacement opaque to store forwarding.
    // Clamp the index itself so -mtgpu-if-convert cannot speculate an OOB read
    // on an absent second quartet (e.g. N=1).
    const gvec4* reload = tape+(N >> 20);
    #pragma unroll
    for (int n=0; n<3; ++n) {
        int j = 32*n+lane;
        #pragma unroll
        for (int r=0; r<2; ++r) {
            const bool valid = (r == 0) || (base+4 < N);
            const int r_safe = valid ? r : 0;
            fvec4 d = reload[96*r_safe+j];
            if (!valid) d = fvec4{};
            act.v[j][r] = acc[n][r]*d;
            if constexpr (Reset) acc[n][r] = fvec4{};
        }
    }
    __syncwarp(0xffffffffu);
}

template<bool Energy>
DEVICE void fit(Plane& act, const gint32* types, const gfloat* b0, const gfloat* b1,
                const gfloat* b2, const gfloat* w3, const gvec4* w0, const gvec4* w1,
                const gvec4* w2, const gvec4* w2t, const gvec4* w1t, const gvec4* w0t,
                gvec4* d_work, int base, int lane, int N, int T, const uint64_t* D, float fb3) {
    #pragma clang fp contract(off)
    // Two derivative planes of ceil(N/4) x 96 float4, including the last partial quartet.
    gvec4* d0 = d_work + 96*(base/4);
    gvec4* d1 = d0 + 96*((N+3)/4);
    Acc acc;
    #pragma unroll
    for (int r=0; r<2; ++r) {
        #pragma unroll
        for (int b=0; b<4; ++b) {
            int i = base+4*r+b;
            int ti = clamp_type(types[i < N ? i : base],T);
            if (i >= N) ti = 0;
            #pragma unroll
            for (int n=0; n<3; ++n) acc[n][r][b] = b0[96*ti+32*n+lane];
        }
    }

    product<64,3>(act,w0,lane,acc);
    __syncwarp(0xffffffffu);
    activate<false>(act,acc,d0,b1,base,lane,N);
    product<96,3>(act,w1,lane,acc);
    __syncwarp(0xffffffffu);
    activate<true>(act,acc,d1,b2,base,lane,N);
    product<96,3>(act,w2,lane,acc);
    __syncwarp(0xffffffffu);
    if constexpr (Energy) {
        // Keep one atom's FP64 partial live and preserve the S1 channel and XOR order.
        auto atom_e = desc_ptr<gdouble*>(D,DESC_ATOM_E);
        auto out_bias = desc_ptr<const gdouble*>(D,DESC_OUT_BIAS);
        #pragma unroll
        for (int r=0; r<2; ++r) {
            #pragma unroll
            for (int b=0; b<4; ++b) {
                double energy = 0.0;
                #pragma unroll
                for (int n=0; n<3; ++n) {
                    int j = lane+32*n;
                    float d, h = direct::silu(acc[n][r][b],d);
                    acc[n][r][b] = w3[j]*d;
                    energy += double(h+act.v[j][r][b])*double(w3[j]);
                }
                double e = wsum64_3arg(energy);
                int i = base+4*r+b;
                if (!lane && i < N) {
                    int ti = clamp_type(types[i < N ? i : base],T);
                    atom_e[i] = e + double(fb3) + out_bias[ti];
                }
                __syncwarp(0xffffffffu);
            }
            #pragma unroll
            for (int n=0; n<3; ++n) {
                int j = lane+32*n;
                act.v[j][r] = acc[n][r];
                acc[n][r] = (fvec4)w3[j];
            }
        }
    } else {
        #pragma unroll
        for (int n=0; n<3; ++n) {
            int j = 32*n+lane;
            float w = w3[j];
            #pragma unroll
            for (int r=0; r<2; ++r) {
                fvec4 gz;
                #pragma unroll
                for (int b=0; b<4; ++b) {
                    float d;
                    direct::silu(acc[n][r][b],d);
                    gz[b] = w*d;
                }
                act.v[j][r] = gz;
                acc[n][r] = (fvec4)w;
            }
        }
    }
    __syncwarp(0xffffffffu);

    // Residual adjoints start at w3 and gh1, respectively.
    product<96,3>(act,w2t,lane,acc);
    __syncwarp(0xffffffffu);
    adjoint<false>(act,acc,d1,base,lane,N);
    product<96,3>(act,w1t,lane,acc);
    __syncwarp(0xffffffffu);
    adjoint<true>(act,acc,d0,base,lane,N);
    product<96,2>(act,w0t,lane,acc);
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int n=0; n<2; ++n) {
        #pragma unroll
        for (int r=0; r<2; ++r) act.v[32*n+lane][r] = acc[n][r];
    }
    __syncwarp(0xffffffffu);
}

// The descriptor supplies both energy pointers. Keep the original 18+5 P1 layout.
#define B8_ARGS \
    const gint32* __restrict__ types, \
    const gfloat* __restrict__ a1, \
    const gfloat* __restrict__ a2, \
    const gfloat* __restrict__ wp2, \
    const gfloat* __restrict__ b0_type, \
    const gfloat* __restrict__ fb1, \
    const gfloat* __restrict__ fb2, \
    const gfloat* __restrict__ fw3, \
    const uint64_t* __restrict__ D, \
    const gfloat* __restrict__ red, \
    gfloat* __restrict__ g_red, \
    gvec4* __restrict__ work_buf, \
    const gvec4* __restrict__ fw0_pk4, \
    const gvec4* __restrict__ fw1_pk4, \
    const gvec4* __restrict__ fw2_pk4, \
    const gvec4* __restrict__ fw2_t_pk4, \
    const gvec4* __restrict__ fw1_t_pk4, \
    const gvec4* __restrict__ fw0_t64_pk4, \
    float fb3, float mean0, float meanp, int N, int T
#define B8_PASS types,a1,a2,wp2,b0_type,fb1,fb2,fw3,D,red,g_red,work_buf, \
                   fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,fb3,mean0,meanp,N,T

namespace direct {
template<bool Energy>
DEVICE void k2(B8_ARGS) {
    __shared__ TileB8 tiles[4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = 32*blockIdx.x+8*warp;
    if (base >= N) return;
    TileB8& tile = tiles[warp];
    const int group = lane >> 3;
    // Scope DirectRO so a1/a2/wp2/stride do not stay live across the 6-layer MLP.
    {
        DirectRO row_w{a1,a2,wp2,1+(N >> 20)};
        #pragma unroll 1
        for (int r=0; r<2; ++r) {
            int b = 4*r+group, i = base+b;
            const gfloat* row = red+48*(i < N ? i : base);
            Features<8> f{reinterpret_cast<float*>(tile.s_act.v)+b};
            ro_fwd<4>(row_w,row,tile.states[b],f,mean0,meanp,lane);
        }
    }

    fit<Energy>(tile.s_act,types,b0_type,fb1,fb2,fw3,fw0_pk4,fw1_pk4,fw2_pk4,
                fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,work_buf,base,lane,N,T,D,fb3);

    {
        DirectRO row_w{a1,a2,wp2,1+(N >> 20)};
        auto rows = reinterpret_cast<float (*)[8]>(tile.s_act.v+64+8*group);
        #pragma unroll 1
        for (int r=0; r<2; ++r) {
            int b = 4*r+group, i = base+b;
            const gfloat* row = red+48*(i < N ? i : base);
            Features<8> g{reinterpret_cast<float*>(tile.s_act.v)+b};
            CompactView tmp{rows,rows+5,tile.states[b].pq};
            ro_bwd<4>(g_red,row_w,i,lane,N,tile.states[b],g,tmp,row);
            if (!r) __syncwarp(0xffffffffu);  // Last reader before scratch reuse.
        }
    }
}
} // namespace direct
} // namespace

extern "C" __global__ __launch_bounds__(128) void v11_k2_b8_rfirst_scope_e0(B8_ARGS) {
    direct::k2<false>(B8_PASS);
}
extern "C" __global__ __launch_bounds__(128) void v11_k2_b8_rfirst_scope_e1(B8_ARGS) {
    direct::k2<true>(B8_PASS);
}
#elif V7_GROUP == 9
#include "v11_w22.inc"

// Slot 35 holds compacted displacements for the taped edge16 path.
// Keep the opaque neighbor tag in the fourth word, including shift and species.
namespace lowreg {
template<bool Typed, int MaxT, int C>
DEVICE void produce16(const double* x, const gint32* type, const int* nbr, const int* cnt,
                      const double* shifts, const gfloat* sc, const gfloat* sh, const gvec4* spline,
                      gvec4* geom16, gint32* act_cnt, int* err,
                      int n, int types, int cap, int ns, CompactEdge<MaxT,C>& edge, float* red) {
    #pragma clang fp contract(off)
    int w = threadIdx.x>>5, lane = threadIdx.x&31, i = blockIdx.x*4+w;
    int safe = i < n ? i : 0;
    int ti = type[safe];
    int count = i < n ? cnt[safe] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane && err) atomicMax(err, 1);
        ti = count = 0;
    }
    const int row = safe*cap;
    const Word below = (1u << lane)-1;
    int active = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        Word tag = p < count ? Word(nbr[row+p]) : 0;
        int j = Typed ? ((tag >> 10) & 16383u) : (tag >> 10);
        int sid = tag & 1023;
        bool valid = p < count && j < n && sid < ns;
        if (p < count && !valid && err) atomicMax(err, 1);
        D3 v{};
        if (valid) v = delta(x, shifts, i, j, sid);
        double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
        bool keep = r2 > 0.0 && r2 <= 36.0;
        Word mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            int tj = Typed ? int(tag >> 24) : type[j];
            if (Word(tj) >= Word(types)) {
                if (err) atomicMax(err, 1);
                tj = 0;
            }
            // count <= cap <= C, including the last partial warp.
            int dst = active + __popc(mask & below);
            int word = int(tag & 0xffffffu) | (tj << 24);
            float vx = float(v.x), vy = float(v.y), vz = float(v.z);
            fvec4 pkt{vx, vy, vz, __int_as_float(word)};
            geom16[row+dst] = pkt;
            edge.packed[w][dst] = fvec4{vx, vy, vz, __int_as_float(tj)};
        }
        active += __popc(mask);
    }
    if (!lane && i < n) act_cnt[i] = active;
    __syncwarp(0xffffffffu);
    auto& scale = edge.scale;
    auto& bias = edge.bias;
    if (lane < 8*types) {
        scale[w][lane] = sc[ti*types*8+lane];
        bias[w][lane] = sh[ti*types*8+lane];
    }
    __syncwarp(0xffffffffu);
    count = active;
    Angular h0{}, h1{}, h2{}, h3{}, h4{}, h5{}, h6{}, h7{};
    fvec4 lo{}, hi{};
    float den = 0, den2 = 0;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (p < count) {
            fvec4 rec = edge.packed[w][p];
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
template<int MaxT, int C, bool Typed>
DEVICE void warp9_edge16(FUSED_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) FusedO4<MaxT,C> tile;
    int w = threadIdx.x>>5, l = threadIdx.x&31;
    int base = blockIdx.x*4, i = base+w;
    float* row = tile.red[w];
    // Warp 0 publishes to storage that never aliases the producer rows.
    tile.rw.load(desc_ptr<const gfloat*>(D,DESC_A1),desc_ptr<const gfloat*>(D,DESC_A2),
                 desc_ptr<const gfloat*>(D,DESC_WP2),threadIdx.x);
    lowreg::produce16<Typed>(x,types,nbr,cnt,shifts,scale,shift,pairs,
        desc_ptr<gvec4*>(D,DESC_EDGE_DR),desc_ptr<gint32*>(D,DESC_ACT_CNT),
        err,N,T,cap,ns,tile.edge,row);
    __syncthreads_lm(); // Publish RED and ROWeights before reusing edge storage.
    auto& s = tile.fit;
    constexpr bool ENERGY = false;
    Features<4> f{reinterpret_cast<float*>(s.act)+w};
    if constexpr (MaxT == 3) {
        wave32_fwd<4>(tile.rw,row,s.states[w],f,mean0,meanp,l);
    } else {
        if (l<8) ro_fwd<1>(tile.rw,row,s.states[w],f,mean0,meanp,l);
    }
    if (i>=N) {
        __syncwarp(0xffffffffu);
        f[l] = f[32+l] = 0.0f;
    }
    channels<ENERGY>(s,types,desc_ptr<const gfloat*>(D,DESC_B0_TYPE),desc_ptr<const gfloat*>(D,DESC_FB1),
             desc_ptr<const gfloat*>(D,DESC_FB2),desc_ptr<const gfloat*>(D,DESC_FW3),
             fw0_pk4,fw1_pk4,fw2_pk4,fw2_t_pk4,fw1_t_pk4,fw0_t64_pk4,base,N,T,w,l,D,fb3);
    if constexpr (MaxT == 3) {
        wave32_bwd<4>(desc_ptr<gfloat*>(D,DESC_G_RED)+48*(i<N ? i : base),
                      tile.rw,row,s.states[w],f,s.wave[w],l,i<N);
    } else {
        if (l<8) ro_bwd<1>(desc_ptr<gfloat*>(D,DESC_G_RED),tile.rw,i,l,N,s.states[w],f,s.scratch[w],row);
    }
}
} // namespace

FUSED(v11_k12_o4_warp9_edge16_a01m_e0, 128, warp9_edge16<3,160,false>)
FUSED(v11_k12_o4_warp9_edge16_typed_a01m_e0, 128, warp9_edge16<3,160,true>)
FUSED(v11_k12_o4_warp9_edge16_a08m_e0, 128, warp9_edge16<2,128,false>)

namespace lowreg {
DEVICE void compact16(Edge64& edge, float* red, int i,
                      const double* x, const gint32* type, const int* nbr, const int* cnt,
                      const double* shifts, const gfloat* sc, const gfloat* sh,
                      const gvec4* spline, gvec4* geom16, gint32* act_cnt,
                      int* err, int n, int types, int cap, int ns) {
    #pragma clang fp contract(off)
    // The original compact64 ballots produce raw, tj and dst.
    int t = threadIdx.x, w = t >> 5, lane = t & 31;
    int ti = i < n ? type[i] : 0;
    int count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane) atomicMax(err, 1);
        ti = count = 0;
    }
    auto& scale = edge.scale;
    auto& bias = edge.bias;
    auto& upper = edge.upper;
    if (lane < 8*types) scale[w][lane] = sc[ti*types*8+lane];
    int row = i*cap, active = 0;
    const Word below = (1u << lane)-1;
    #pragma unroll 1
    for (int base = 0; base < count; base += 32) {
        int p = base + lane;
        Word raw = p < count ? Word(nbr[row+p]) : 0;
        int j = int(raw >> 10), sid = int(raw & 1023u);
        bool valid = p < count && j < n && sid < ns;
        if (p < count && !valid) atomicMax(err, 1);
        D3 v{};
        if (valid) v = delta(x, shifts, i, j, sid);
        double r2 = v.x*v.x + v.y*v.y + v.z*v.z;
        bool keep = r2 > 0.0 && r2 <= 36.0;
        Word mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            int tj = type[j];
            if (Word(tj) >= Word(types)) { atomicMax(err, 1); tj = 0; }
            int dst = active + __popc(mask & below);
            fvec4 pkt{float(v.x), float(v.y), float(v.z), __int_as_float(int(raw) | (tj << 24))};
            geom16[row+dst] = pkt;
            pkt.w = __int_as_float(tj);
            edge.records[w][dst] = pkt;
        }
        active += __popc(mask);
    }
    if (!lane && i < n) act_cnt[i] = active;
    if (lane < 8*types) bias[w][lane] = sh[ti*types*8+lane];
    __syncwarp(0xffffffffu);

    Angular h0{}, h1{}, h2{}, h3{};
    #pragma unroll
    for (int k = 0; k < 4; ++k) upper[k][t] = {};
    fvec4 lo{}, hi{};
    float den = 0, den2 = 0;
    #pragma unroll 1
    for (int base = 0; base < active; base += 32) {
        int p = base + lane;
        bool keep = p < active;
        float dx = 0, dy = 0, dz = 0;
        int tj = 0;
        if (keep) {
            fvec4 rec = edge.records[w][p];
            dx = rec.x; dy = rec.y; dz = rec.z;
            tj = __float_as_int(rec.w);
        }
        // Unmodified radial, angular and density expressions from prepare_geom.
        float ux = 0, uy = 0, uz = 0;
        fvec4 b{};
        if (keep) {
            #pragma clang fp contract(off)
            float r = __musa_sqrt_f(fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, 1.0e-14f))));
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
    red[lane] = angular;
    sd += __shfl_xor_sync(0xffffffffu, sd, 16);
    if (lane < 16) red[lane+32] = lane < 10 ? sd : 0.0f;
}
} // namespace lowreg

namespace {
DEVICE void p2_edge16(FUSED_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) FusedP2 tile;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, p = warp & 1;
    auto& rw = tile.rw;
    rw.load(desc_ptr<const gfloat*>(D,DESC_A1), desc_ptr<const gfloat*>(D,DESC_A2),
            desc_ptr<const gfloat*>(D,DESC_WP2), threadIdx.x);
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        int r = 2*warp+h;
        if (h) __syncwarp(0xffffffffu);
        lowreg::compact16(tile.edge, tile.red[r], 8*blockIdx.x+r, x,types,nbr,cnt,shifts,
                          scale,shift,pairs,desc_ptr<gvec4*>(D,DESC_EDGE_DR),
                          desc_ptr<gint32*>(D,DESC_ACT_CNT),err,N,T,cap,ns);
    }
    // Kpart2's first fence publishes all eight rows and retires the overlay.
    __syncthreads_lm();
    int base = 8*blockIdx.x + 4*(warp>>1);
    int group = lane>>3, a = 2*p+group, i = base+a;
    auto& s = tile.tiles[warp>>1];
    const lfloat* row = (const lfloat*)tile.red[2*warp+(group&1)];
    if (group < 2) {
        ro_fwd<2>(rw,row,s.states[a],Features<1>{s.act[0][a]},mean0,meanp,lane);
    }
    __syncthreads_lm();
    auto b0_type = desc_ptr<const gfloat*>(D,DESC_B0_TYPE);
    auto fb1 = desc_ptr<const gfloat*>(D,DESC_FB1);
    auto fb2 = desc_ptr<const gfloat*>(D,DESC_FB2);
    auto fw3 = desc_ptr<const gfloat*>(D,DESC_FW3);
    constexpr bool Energy = false;
    constexpr auto out_bias = nullptr, atom_e = nullptr;
    Derivatives<2> reg;
    kpart2_layer<F0,Energy>(s,reg,fw0_pk4,b0_type,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<F1,Energy>(s,reg,fw1_pk4,fb1,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<F2,Energy>(s,reg,fw2_pk4,fb2,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<B2,Energy>(s,reg,fw2_t_pk4,nullptr,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<B1,Energy>(s,reg,fw1_t_pk4,nullptr,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    kpart2_layer<B0,Energy>(s,reg,fw0_t64_pk4,nullptr,fw3,out_bias,atom_e,types,base,N,T,fb3,p,lane);
    if (group < 2) {
        auto tmp = reinterpret_cast<Scratch*>(s.act[1][a]);
        ro_bwd_lms<2>(desc_ptr<gfloat*>(D,DESC_G_RED),rw,i,lane,N,s.states[a],
                      Features<1>{s.act[0][a]},*tmp,row);
    }
}

} // namespace
FUSED(v11_g06l_k12_p2_edge16_e0, 128, p2_edge16)

namespace {
struct alignas(16) Film128 {
    fvec4 pad;
    float s_scale[4][8], s_shift[4][8];
};

template<int Capacity, class Film, bool Final>
DEVICE void order16_edge16(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ /*SHIFTS*/, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) {
    #pragma clang fp contract(off)
    constexpr bool K3FencePairs = Capacity == 128;
    static_assert(sizeof(Film) + 4*48*4 + 16 == (K3FencePairs ? 1056 : 4896));
    const int tid = threadIdx.x, lane = tid & 31, aslot = tid >> 5;
    const int i = 4*blockIdx.x + aslot;
    const int stride = K3FencePairs ? 1 : 1 + (CAP >> 16);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const auto geom16 = desc_ptr<const gvec4*>(DESC, DESC_EDGE_DR);
    const auto ACT_CNT = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const auto G_RED = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const auto scale = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);

    __shared__ __align__(16) fvec4 gi[4][12];
    __shared__ __align__(16) Film film;
    if (tid < 8*T_ACT*T_ACT) {
        film.s_scale[tid/8][tid%8] = scale[tid];
        film.s_shift[tid/8][tid%8] = shift[tid];
    }
    if (i < N && lane < 12)
        gi[aslot][lane] = reinterpret_cast<const gvec4*>(G_RED)[12*(i < N ? i : 0)+(lane < 12 ? lane : 0)];
    __syncthreads_lm();
    if (i >= N) return;  // Warp uniform, after the only CTA barrier.

    const int raw = ACT_CNT[i], act_cnt = raw < 0 ? 0 : (raw > CAP ? CAP : raw);
    int ti = ATYPE[i];
    if (uint32_t(ti) >= uint32_t(T_ACT)) ti = 0;
    const int row = i*CAP;
    const fvec4* s_gi_v4 = gi[aslot];
    const float* scalar = reinterpret_cast<const float*>(s_gi_v4 + 8);
    const float gi40 = scalar[8], gi41 = scalar[9];
    double ax = 0., ay = 0., az = 0.;
    #pragma unroll 1
    for (int base = 0; base < act_cnt; base += 32) {
        #pragma clang fp contract(off)
        int p = base + lane;
        // Mask inactive lanes explicitly, including a partial final warp,
        // even when (N, NS) = (16384, 1024) makes every low tag bit valid.
        fvec4 pkt = p < act_cnt ? geom16[row+p] : fvec4{};
        uint32_t tag = uint32_t(__float_as_int(pkt.w));
        int j = (tag >> 10) & 16383, sid = tag & 1023, tj = tag >> 24;
        float fx = 0.f, fy = 0.f, fz = 0.f;
        if (p < act_cnt && j < N && sid < NS) {
            // Exact W19 arithmetic and per-capacity fence placement.
            if (tj >= T_ACT) tj = 0;

            const int64_t j64 = static_cast<int64_t>(j);
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48 * j64);
            fvec4 js0 = gj[8];
            if constexpr (K3FencePairs) asm volatile("" ::: "memory");
            fvec4 js1 = gj[8 + stride];
            if constexpr (K3FencePairs) asm volatile("" ::: "memory");
            fvec2 jd  = *reinterpret_cast<const gvec2*>(G_RED + 48 * j64 + 40);
            float dx = pkt.x, dy = pkt.y, dz = pkt.z;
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
        if (lane < 16 && p < act_cnt) {
            ax += double(fx); ay += double(fy); az += double(fz);
            if (p+16 < act_cnt) {
                ax += double(ux); ay += double(uy); az += double(uz);
            }
        }
    }
    ax = wsum64_width<16>(ax);
    ay = wsum64_width<16>(ay);
    az = wsum64_width<16>(az);
    if (!lane) {
        // Only the central position is needed by BAOAB.
        const double xi = X_IN[3*i], yi = X_IN[3*i+1], zi = X_IN[3*i+2];
        order16::k3_write_forces_or_baoab<true,Final,true,K3FencePairs>(
            i,i,xi,yi,zi,ax,ay,az,FORCE_OUT,X_OUT,X_REF,VEL,MASS,INV_MASS,SQRT_INVM,
            PERM,KE_ACCUM,PARAMS,SEED_I64,RNG_STEP,FLAG,SUB_STEP,ADVANCE_STEPS,
            BAOAB_FLAGS & 1,BAOAB_FLAGS & 2,BAOAB_FLAGS & 4,BAOAB_FLAGS);
    }
}
} // namespace

namespace {
template<int ALANES, bool Final>
DEVICE void s16_edge16(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ /*SHIFTS*/, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) {
    #pragma clang fp contract(off)
    static_assert(ALANES==16);
    constexpr bool DELAY = true, S16 = true, OptFencePairs = true;
    constexpr int stride = 1;
    int tid = threadIdx.x, aslot = tid/16, alane = tid%16, i = blockIdx.x*8 + aslot;
    const auto geom16 = desc_ptr<const gvec4*>(DESC, DESC_EDGE_DR);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(DESC, DESC_SPLINE_TAB);
    const auto ACT_CNT = desc_ptr<const gint32*>(DESC, DESC_ACT_CNT);
    const auto G_RED = desc_ptr<const gfloat*>(DESC, DESC_G_RED);
    const auto sc = desc_ptr<const gfloat*>(DESC, DESC_SCALE8);
    const auto sh = desc_ptr<const gfloat*>(DESC, DESC_SHIFT8);
    __shared__ __align__(16) float s_gi[8][48];
    __shared__ __align__(16) K3Film<ALANES> film;
    if (tid < 8*T_ACT*T_ACT) {
        film.s_scale[tid/8][tid%8] = sc[tid];
        film.s_shift[tid/8][tid%8] = sh[tid];
    }
    int safe = i < N ? i : 0;
    if (i < N) {
        for (int k = alane; k < 48; k += 16)
            s_gi[aslot][k] = G_RED[48*safe+k];
    }
    __syncthreads_lm();

    double ax = 0., ay = 0., az = 0.;
    if (i < N) {
        int ti = clamp_type(ATYPE[safe], T_ACT);
        int count = ACT_CNT[safe];
        if (count > CAP) count = CAP;
        const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi[aslot]);
        const float* scalar = s_gi[aslot]+32;
        const float gi40 = scalar[8], gi41 = scalar[9];
        #pragma unroll 1
        for (int e = alane; e < count; e += 16) {
            #pragma clang fp contract(off)
            fvec4 pkt = geom16[safe*CAP+e];
            Word tag = Word(__float_as_int(pkt.w));
            int j = (tag >> 10) & 16383, sid = tag & 1023, tj = tag >> 24;
            if (j >= N || sid >= NS) continue;
            if (tj >= T_ACT) tj = 0;
            const gvec4* gj = reinterpret_cast<const gvec4*>(G_RED + 48*j);
            fvec4 js0 = gj[8];
            asm volatile("" ::: "memory");
            fvec4 js1 = gj[9];
            fvec2 jd = *reinterpret_cast<const gvec2*>(G_RED + 48*j + 40);
            float dx = pkt.x, dy = pkt.y, dz = pkt.z;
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
        }
    }
    ax = wsum64_width<16>(ax);
    ay = wsum64_width<16>(ay);
    az = wsum64_width<16>(az);
    if (i < N && !alane) {
        k3_write_forces_or_baoab<true,Final,true>(
            i, i, X_IN[3*safe], X_IN[3*safe+1], X_IN[3*safe+2], ax, ay, az,
            FORCE_OUT, X_OUT, X_REF, VEL, MASS, INV_MASS, SQRT_INVM, PERM,
            KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG, SUB_STEP, ADVANCE_STEPS,
            BAOAB_FLAGS & 1, BAOAB_FLAGS & 2, BAOAB_FLAGS & 4, BAOAB_FLAGS);
    }
}
} // namespace

BAOAB(v11_k3_order16_edge16_c128_tape_baoab_f0, 128, order16_edge16<128,Film128,false>)
BAOAB(v11_k3_order16_edge16_c128_tape_baoab_f1, 128, order16_edge16<128,Film128,true>)
BAOAB(v11_k3_order16_edge16_c160_tape_baoab_f0, 128, order16_edge16<160,K3Film<16>,false>)
BAOAB(v11_k3_order16_edge16_c160_tape_baoab_f1, 128, order16_edge16<160,K3Film<16>,true>)
BAOAB(v11_g06l_k3_s16_edge16_tape_baoab_f0, 128, s16_edge16<16,false>)
BAOAB(v11_g06l_k3_s16_edge16_tape_baoab_f1, 128, s16_edge16<16,true>)

#elif V7_GROUP == 10
#include "v11_sm.inc"

// Both SN6 routes have at most one candidate per thread. Compact into
// warp-local runs before the long moment reduction. The existing partials
// fence publishes the runs and their lengths together.
namespace {
template<int Capacity>
DEVICE void sn6_edge16(K12_ARGS) {
    #pragma clang fp contract(off)
    static_assert(Capacity == 64 || Capacity == 128);
    constexpr int W = 6;
    struct alignas(16) Stage {
        K1SplineLms<W> edge;
        fvec4 packets[Capacity];
    };
    static_assert(offsetof(Stage, packets)%16 == 0 && sizeof(Stage::packets) == 16*Capacity);
    static_assert(sizeof(Stage) + 48*sizeof(float) + 16 == (Capacity == 64 ? 2928 : 3952));
    __shared__ __align__(16) union { Stage scan; K2Sn6SplineLms node; } u;
    __shared__ __align__(16) float red[48];

    int i = blockIdx.x;
    if (i >= N) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int row = i*cap;
    auto& lms = u.scan.edge;
    auto scale = desc_ptr<const gfloat*>(D,DESC_SCALE8);
    auto shift = desc_ptr<const gfloat*>(D,DESC_SHIFT8);
    auto SPLINE_TAB = desc_ptr<const gvec4*>(D,DESC_SPLINE_TAB);
    int ti = types[i];
    if (Word(ti) >= Word(T)) {
        if (!tid && error) atomicMax(error,3);
        ti = 0;
    }
    if (tid < 8*T) {
        lms.sc[tid] = scale[ti*T*8+tid];
        lms.sh[tid] = shift[ti*T*8+tid];
    }
    if (tid < 8) lms.counts[tid] = 0;
    __syncthreads_lm();

    int count = cnt[i];
    if (Word(count) > Word(cap)) {
        if (!tid && error) atomicMax(error,3);
        count = count < 0 ? 0 : cap;
    }
    float acc_ang[16] = {}, acc_sc[8] = {};
    float acc_d0 = 0.0f, acc_dp = 0.0f;
    if (warp*32 < count) {
        bool keep = false;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        int tj = 0;
        Word tag = 0;
        if (tid < count) {
            Word raw = Word(nbr[row+tid]);
            int j = raw >> 10, sid = raw & 1023;
            if (j < N && sid < ns) {
                double d0 = (X[3*j]   - X[3*i])   + shifts[3*sid];
                double d1 = (X[3*j+1] - X[3*i+1]) + shifts[3*sid+1];
                double d2 = (X[3*j+2] - X[3*i+2]) + shifts[3*sid+2];
                double r2 = d0*d0 + d1*d1 + d2*d2;
                if (r2 > 0.0 && r2 <= 36.0) {
                    keep = true;
                    dx = float(d0);
                    dy = float(d1);
                    dz = float(d2);
                    tj = types[j];
                    if (Word(tj) >= Word(T)) {
                        if (error) atomicMax(error,3);
                        tj = 0;
                    }
                    tag = raw | (Word(tj)<<24);
                }
            } else if (error) atomicMax(error,3);
        }
        Word mask = __ballot_sync(0xffffffffu,keep);
        if (!lane) lms.counts[warp] = __popc(mask);
        if (keep) {
            int rank = __popc(mask & ((1u<<lane)-1));
            u.scan.packets[32*warp+rank] = fvec4{dx,dy,dz,__int_as_float(int(tag))};
        }
        if (mask) {
            // RO3W uses the W19 opaque unit stride. P2 uses group 1's literal stride.
            const int stride = Capacity == 64 ? 1 + (cap >> 16) : 1;
            bool odd = lane & 1;
            #include "v11_sn6_moments.inc"
        }
    }
    #include "v11_sn6_fold.inc"

    auto geom16 = desc_ptr<gvec4*>(D,DESC_EDGE_DR);
    if (tid < Capacity && lane < lms.counts[warp]) {
        int prefix = 0;
        #pragma unroll
        for (int w = 0; w < Capacity/32; ++w)
            if (w < warp) prefix += lms.counts[w];
        geom16[row+prefix+lane] = u.scan.packets[tid];
    }
    if (!tid) {
        int total = 0;
        #pragma unroll
        for (int w = 0; w < Capacity/32; ++w) total += lms.counts[w];
        desc_ptr<gint32*>(D,DESC_ACT_CNT)[i] = total;
    }
    if (tid < 48) {
        float val = 0.0f;
        if (tid < 42) {
            #pragma unroll
            for (int w = 0; w < W; ++w) val += lms.partial[w][tid];
        }
        red[tid] = val;
    }
    __syncthreads_lm();
    auto& s = u.node;
    k2_sn6_core<false,true,Capacity == 64>(red,ti,int64_t(i),D,fb3,mean0,meanp,
        s.s_a1,s.s_a2,s.s_wp2,s.s_feat,s.s_act_a,s.s_act_b,s.s_m,s.s_m0,
        s.s_vt,s.s_pq,s.s_u,s.s_ew,s.s_other);
}
} // namespace

K12(v11_k12_sn6_ro3w_fwd3_edge16_e0, 192, sn6_edge16<64>)
K12(v11_k12_sn6_p2_fwd3_edge16_e0, 192, sn6_edge16<128>)

namespace {
// Tables::edge already rounded each component once after the FP64 cutoff.
// Preserve rec.w (species only) for Moments and tag only the outgoing copy.
DEVICE fvec4 packet(fvec4 rec, Word raw) {
    int tag = int(raw) | (__float_as_int(rec.w)<<24);
    return fvec4{rec.x,rec.y,rec.z,__int_as_float(tag)};
}

DEVICE void ns12_edge16(FUSED_ARGS) {
    #pragma clang fp contract(off)
    constexpr int Parts = 4, W = 3;
    constexpr bool Energy = false;
    __shared__ __align__(16) lowreg::FusedNsTile<Parts> tile;
    auto& edge = tile.edge;
    auto& tab = edge.tab;
    auto geom16 = desc_ptr<gvec4*>(D,DESC_EDGE_DR);
    auto act_cnt = desc_ptr<gint32*>(D,DESC_ACT_CNT);
    const int warp = threadIdx.x>>5, lane = threadIdx.x&31;
    const int a = warp/W, subw = warp%W, sub_lane = 32*subw+lane;
    const int start = 4*blockIdx.x, i = start+a, pos = i<N ? 3*i : 0;
    const double xi = x[pos], yi = x[pos+1], zi = x[pos+2];
    const int row = i*cap;
    const Word below = (1u<<lane)-1;
    const int count = tab.stage(a,sub_lane,i,N,T,cap,ns,types,cnt,shifts,scale,shift,err);
    lowreg::Moments acc{};
    int active = 0, bank = 0;
    #pragma unroll 1
    for (int base = 0; base < cap; base += 32*W) {
        int p = base+sub_lane;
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
        if (keep) geom16[row+active+w_off+__popc(mask & below)] = packet(rec,raw);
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
            tile.red[warp][j] = sum;
        }
    }
    __syncthreads_lm();
    #include "v11_ns12_fit.inc"
}

struct alignas(16) OwnerEdge16Tile {
    union {
        struct {
            Edge2 edge;
            fvec4 staged[2][64];
            int8_t pos[2][64];
        };
        OwnerFit fit;
    };
    float red[2][48];
};
static_assert(sizeof(OwnerEdge16Tile) == 4560);

DEVICE void owner_edge16(FUSED_ARGS) {
    #pragma clang fp contract(off)
    constexpr int B = 2;
    constexpr bool ENERGY = false;
    __shared__ __align__(16) OwnerEdge16Tile tile;
    auto& e = tile.edge;
    auto geom16 = desc_ptr<gvec4*>(D,DESC_EDGE_DR);
    auto act_cnt = desc_ptr<gint32*>(D,DESC_ACT_CNT);
    int w = threadIdx.x>>5, lane = threadIdx.x&31;
    int base = B*blockIdx.x, i = base+w;
    int a = w>>1, half_id = w&1, p = 32*half_id+lane;
    int atom = base+a, row = atom*cap;
    // S32 dispatch is per row. The two spare warps still visit every fence.
    int count = e.tab.stage(w<4 ? a : 0,w<4 ? p : 64,w<4 ? atom : N,
                            N,T,cap,ns,types,cnt,shifts,scale,shift,err);
    bool single = count <= 32;
    if (w<4 && (!single || !half_id)) {
        Word raw = p<count ? Word(nbr[row+p]) : 0;
        fvec4 rec{};
        int pos = atom<N ? 3*atom : 0;
        bool keep = e.tab.edge(raw,p<count,x,types,shifts,N,T,ns,err,
                               x[pos],x[pos+1],x[pos+2],rec);
        Word mask = __ballot_sync(0xffffffffu,keep);
        int loc = __popc(mask & ((1u<<lane)-1));
        if (single) {
            if (keep) geom16[row+loc] = packet(rec,raw);
            if (!lane && atom<N) act_cnt[atom] = __popc(mask);
        } else {
            if (!lane) e.counts[a][half_id] = __popc(mask);
            if (keep) tile.staged[a][p] = packet(rec,raw);
            tile.pos[a][p] = keep ? static_cast<int8_t>(loc) : static_cast<int8_t>(-1);
        }
        lowreg::Moments m{};
        if (mask) m.add(keep,rec,pairs,e.tab.scale[a],e.tab.bias[a],lane,ns);
        m.fold(single ? tile.red[a] : e.part[a][half_id],lane);
    }
    __syncthreads_lm();
    if (w<4 && !single) {
        int first = e.counts[a][0];
        int loc = static_cast<int>(tile.pos[a][p]);
        if (loc >= 0) geom16[row + (half_id ? first : 0) + loc] = tile.staged[a][p];
        if (p<48) tile.red[a][p] = e.part[a][0][p]+e.part[a][1][p];
        if (!p && atom<N) act_cnt[atom] = first+e.counts[a][1];
    }
    __syncthreads_lm();
    #include "v11_owner_fit.inc"
}
} // namespace

FUSED(v11_k12_ns12_ro3w_edge16_e0, 384, ns12_edge16)
FUSED(v11_k12_owner_ns6_s32_ro3w_edge16_e0, 192, owner_edge16)

namespace {
template<bool Sym, bool Final>
DEVICE void consume16(
    const double* __restrict__ X_IN, const int32_t* __restrict__ ATYPE,
    const double* __restrict__ /*SHIFTS*/, const uint64_t* __restrict__ DESC,
    double* __restrict__ FORCE_OUT, double* __restrict__ X_OUT,
    const double* __restrict__ X_REF, double* __restrict__ VEL,
    const double* __restrict__ MASS, const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM, const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM, const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64, int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG, int N, int T_ACT, int CAP, int NS,
    int32_t SUB_STEP, int32_t ADVANCE_STEPS, int32_t BAOAB_FLAGS) {
    #pragma clang fp contract(off)
    constexpr int Centers = Sym ? 1 : 4, Lanes = Sym ? 64 : 32;
    constexpr bool SymFencePairs = false, OptFencePairs = false, S16 = false, DELAY = true;
    const int tid = threadIdx.x, aslot = tid/Lanes, lane = tid%Lanes;
    const int i = blockIdx.x*Centers+aslot;
    const int stride = 1 + (CAP >> 16);
    const auto geom16 = desc_ptr<const gvec4*>(DESC,DESC_EDGE_DR);
    const auto SPLINE_TAB = desc_ptr<const gvec4*>(DESC,DESC_SPLINE_TAB);
    const auto G_RED = desc_ptr<const gfloat*>(DESC,DESC_G_RED);
    const auto scale = desc_ptr<const gfloat*>(DESC,DESC_SCALE8);
    const auto shift = desc_ptr<const gfloat*>(DESC,DESC_SHIFT8);
    struct alignas(16) Film {
        float sc_ij[Centers][64], sh_ij[Centers][64], sc_ji[Centers][64], sh_ji[Centers][64];
    };
    static_assert(sizeof(Film) + Centers*48*sizeof(float) == (Sym ? 1216 : 4864));
    __shared__ __align__(16) Film film;
    __shared__ __align__(16) float gradients[Centers][48];
    float* s_gi = gradients[aslot];
    int ti = 0, count = 0;
    if (i < N) {
        ti = ATYPE[i];
        if (Word(ti) >= Word(T_ACT)) ti = 0;
        for (int k=lane; k<48; k+=Lanes) s_gi[k] = G_RED[48*i+k];
        for (int k=lane; k<8*T_ACT; k+=Lanes) {
            int tj = k>>3, c = k&7;
            int ij = 8*(ti*T_ACT+tj)+c, ji = 8*(tj*T_ACT+ti)+c;
            film.sc_ij[aslot][k] = scale[ij];
            film.sh_ij[aslot][k] = shift[ij];
            film.sc_ji[aslot][k] = scale[ji];
            film.sh_ji[aslot][k] = shift[ji];
        }
        int raw = desc_ptr<const gint32*>(DESC,DESC_ACT_CNT)[i];
        count = raw < 0 ? 0 : (raw > CAP ? CAP : raw);
    }
    __syncthreads_lm();
    if (i >= N) return; // Whole warp for E2C, whole CTA for SYM.

    const int row = i*CAP;
    double ax = 0.0, ay = 0.0, az = 0.0;
    #pragma unroll 1
    for (int e=lane; e<count; e+=Lanes) {
        fvec4 pkt = geom16[row+e];
        Word tag = Word(__float_as_int(pkt.w));
        int j = (tag>>10)&16383, sid = tag&1023, tj = tag>>24;
        if (j >= N || sid >= NS) continue;
        if (tj >= T_ACT) tj = 0;
        float dx = pkt.x, dy = pkt.y, dz = pkt.z;
        // The two original expressions have different load and FMA order.
        // audit_v7.py extracts each complete evaluator from the pinned v7 source.
        if constexpr (Sym) {
            const float* s_sc_ij = film.sc_ij[0];
            const float* s_sh_ij = film.sh_ij[0];
            const float* s_sc_ji = film.sc_ji[0];
            const float* s_sh_ji = film.sh_ji[0];
            #include "v11_sym_eval.inc"
        } else {
            const fvec4* s_gi_v4 = reinterpret_cast<const fvec4*>(s_gi);
            const float* scalar = s_gi+32;
            const float gi40 = scalar[8], gi41 = scalar[9];
            #include "v11_e2c_eval.inc"
        }
    }

    if constexpr (Sym) {
        __shared__ __align__(16) double sums[2][4];
        int w = tid>>5;
        if ((tid & ~31) < count) {
            ax = wsum64_3arg(ax);
            ay = wsum64_3arg(ay);
            az = wsum64_3arg(az);
        }
        if (!(tid&31)) {
            sums[w][0] = ax;
            sums[w][1] = ay;
            sums[w][2] = az;
        }
        __syncthreads_lm();
        if (tid) return;
        ax = (0.0+sums[0][0])+sums[1][0];
        ay = (0.0+sums[0][1])+sums[1][1];
        az = (0.0+sums[0][2])+sums[1][2];
    } else {
        ax = wsum64_width<32>(ax);
        ay = wsum64_width<32>(ay);
        az = wsum64_width<32>(az);
        if (lane) return;
    }
    // Only the owner reloads the center. Only f0 reads the tape.
    k3_write_forces_or_baoab<true,Final,true>(
        i,i,X_IN[3*i],X_IN[3*i+1],X_IN[3*i+2],ax,ay,az,
        FORCE_OUT,X_OUT,X_REF,VEL,MASS,INV_MASS,SQRT_INVM,PERM,
        KE_ACCUM,PARAMS,SEED_I64,RNG_STEP,FLAG,SUB_STEP,ADVANCE_STEPS,
        BAOAB_FLAGS & 1,BAOAB_FLAGS & 2,BAOAB_FLAGS & 4,BAOAB_FLAGS);
}
} // namespace

BAOAB(v11_k3_sym_1te_edge16_tape_baoab_f0, 64, consume16<true,false>)
BAOAB(v11_k3_sym_1te_edge16_tape_baoab_f1, 64, consume16<true,true>)
BAOAB(v11_k3_e2c_edge16_tape_baoab_f0, 128, consume16<false,false>)
BAOAB(v11_k3_e2c_edge16_tape_baoab_f1, 128, consume16<false,true>)
#endif
