// ABI 2691, Group 7. Use the helper-only branch with LMS octet readout.
// No exports from the frozen translation units are compiled here.
static_assert(V7_GROUP == 7);
#undef V7_GROUP
#define V7_GROUP 5
#include "dpa4c_v7_kernels.mu"
#undef V7_GROUP
#define V7_GROUP 7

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
} // namespace

namespace lowreg {
struct alignas(16) Edge64 {
    fvec4 records[4][64];
    float scale[4][16], bias[4][16];
    Angular upper[4][128];
};
static_assert(sizeof(Edge64) == 4096 + 512 + 4096);

// The warp owns this row from the first ballot through the last XOR.
// Rows with i >= n participate with zero neighbors and produce a zero RED.
DEVICE void compact64(Edge64& edge, float* red, int i,
                      const double* x, const gint32* type, const int* nbr, const int* cnt,
                      const double* shifts, const gfloat* sc, const gfloat* sh,
                      const gvec4* spline, gint32* act_nbr, gint32* act_cnt,
                      int* err, int n, int types, int cap, int ns) {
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
            act_nbr[row+dst] = int(raw) | (tj << 24);
            edge.records[w][dst] = fvec4{float(v.x), float(v.y), float(v.z), __int_as_float(tj)};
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
struct alignas(16) FusedP2 {
    union {
        lowreg::Edge64 edge;
        PairTile tiles[2];
    };
    float red[8][48];
    ROWeights rw;
};
static_assert(sizeof(FusedP2::tiles) == 7936 && offsetof(FusedP2, red) == 8704);
static_assert(sizeof(FusedP2::red) == 1536 && sizeof(ROWeights) == 208);
static_assert(16 + sizeof(FusedP2) == 10464);

// Keep both scalar and vector RED reads in the LMS address space. Group 6's
// standalone ro_bwd casts its matrix packet to global gvec4 (address space 1).
#if defined(__MUSA_ARCH__) || defined(DPA4C_DEVICE_ONLY)
typedef float lfloat __attribute__((address_space(3)));
typedef fvec4 lvec4 __attribute__((address_space(3)));
#else
using lfloat = float;
using lvec4 = fvec4;
#endif
template<int A, int Stride>
DEVICE void ro_bwd_lms(
    gfloat* g_red, const ROWeights& row_w, int i, int lane, int N,
    const ROStateCompact& state, Features<Stride> g, Scratch& tmp, const lfloat* red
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
    fvec4 rm = *reinterpret_cast<const lvec4*>(red+4*ch);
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

DEVICE void fused_p2(FUSED_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) FusedP2 tile;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, p = warp & 1;
    auto& rw = tile.rw;
    rw.load(desc_ptr<const gfloat*>(D,DESC_A1), desc_ptr<const gfloat*>(D,DESC_A2),
            desc_ptr<const gfloat*>(D,DESC_WP2), threadIdx.x);
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        int r = 2*warp+h;
        if (h) __syncwarp(0xffffffffu);  // retire this warp's previous records
        lowreg::compact64(tile.edge, tile.red[r], 8*blockIdx.x+r, x,types,nbr,cnt,shifts,
                          scale,shift,pairs,desc_ptr<gint32*>(D,DESC_ACT_NBR),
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

FUSED(v10_g06l_k12_p2_e0, 128, fused_p2)

namespace {
struct alignas(16) ChannelWithoutRO {
    fvec4 exchange[2][3][96];
    ROStateCompact states[4];
    fvec4 act[96];
    union { fvec4 d0[96]; WaveScratch wave[4]; Scratch scratch[4]; };
    fvec4 d1[96];
    union { fvec4 gh1_seed[96]; double sums[4][4]; };
};

template<int T, int C> struct alignas(16) CompactEdge {
    fvec4 packed[4][C];
    float scale[4][8*T], bias[4][8*T];
};

template<int T, int C> struct alignas(16) FusedO4 {
    ROWeights rw;
    union { CompactEdge<T,C> edge; ChannelWithoutRO fit; };
    float red[4][48];
};
static_assert(sizeof(CompactEdge<2,128>) == 8704 && sizeof(CompactEdge<3,160>) == 11008);
static_assert(sizeof(ROWeights) == 208 && sizeof(ChannelWithoutRO) == 16256);
static_assert(16+sizeof(FusedO4<2,128>) == 17248 && 16+sizeof(FusedO4<3,160>) == 17248);

// Packed strip = source XOR destination. Strip zero stays in registers.
template<int Width>
DEVICE void publish(ChannelWithoutRO& s, int epoch, int w, int col, fvec4 value) {
    constexpr int own = Width/4;
    int strip = col/own, offset = col%own;
    s.exchange[epoch][strip-1][(w^strip)*own+offset] = value;
}

template<int Width>
DEVICE fvec4 reduce(const ChannelWithoutRO& s, int epoch, int w, int offset, fvec4 local) {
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
DEVICE void channel_layer(ChannelWithoutRO& s, const gvec4* weights, const gfloat* bias, const gfloat* w3,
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
DEVICE void channels(ChannelWithoutRO& s, const gint32* types, const gfloat* b0,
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
} // namespace

namespace lowreg {
template<bool Typed, int MaxT, int C>
DEVICE void warp_produce(const double* x, const gint32* type, const int* nbr, const int* cnt,
                         const double* shifts, const gfloat* sc, const gfloat* sh, const gvec4* spline,
                         gint32* act_nbr, gint32* act_cnt, int* err,
                         int n, int types, int cap, int ns, CompactEdge<MaxT,C>& edge, float* red) {
    int w = threadIdx.x>>5, lane = threadIdx.x&31, i = blockIdx.x*4+w;
    int ti = i < n ? type[i] : 0;
    int count = i < n ? cnt[i] : 0;
    if (Word(ti) >= Word(types) || Word(count) > Word(cap)) {
        if (!lane && err) atomicMax(err, 1);
        ti = count = 0;
    }
    const int64_t row = int64_t(i)*cap;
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
            act_nbr[row+dst] = int(tag & 0xffffffu) | (tj << 24);
            edge.packed[w][dst] = fvec4{float(v.x), float(v.y), float(v.z), __int_as_float(tj)};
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
DEVICE void warp9(FUSED_ARGS) {
    #pragma clang fp contract(off)
    __shared__ __align__(16) FusedO4<MaxT,C> tile;
    int w = threadIdx.x>>5, l = threadIdx.x&31;
    int base = blockIdx.x*4, i = base+w;
    float* row = tile.red[w];
    // Warp 0 publishes to storage that never aliases the producer rows.
    tile.rw.load(desc_ptr<const gfloat*>(D,DESC_A1),desc_ptr<const gfloat*>(D,DESC_A2),
                 desc_ptr<const gfloat*>(D,DESC_WP2),threadIdx.x);
    lowreg::warp_produce<Typed>(x,types,nbr,cnt,shifts,scale,shift,pairs,
        desc_ptr<gint32*>(D,DESC_ACT_NBR),desc_ptr<gint32*>(D,DESC_ACT_CNT),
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

FUSED(v10_k12_o4_warp9_a08m_e0, 128, warp9<2,128,false>)
FUSED(v10_k12_o4_warp9_a01m_e0, 128, warp9<3,160,false>)
FUSED(v10_k12_o4_warp9_typed_a01m_e0, 128, warp9<3,160,true>)
