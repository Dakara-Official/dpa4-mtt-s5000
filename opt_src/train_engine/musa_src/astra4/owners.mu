namespace {
template<bool First, bool ProdOnly>
DEV int ag4_radial_owner(View view, int bid, const Adam& opt, RadSum6& s) {
    const int tid = threadIdx.x, lane = tid&15, stripe = tid>>4;
    const int col = First ? 16+48*bid+lane : 784+16*bid+lane;
    const int h = 2*bid+(lane>>3), c = lane&7;
    const gfloat* base = view.base_grad;
    const gfloat* w = view.p_src+view.off[RW0]+bid*48+lane;
    float acc0 = 0, acc1 = 0, acc2 = 0, freq = 0;
    (void)h; (void)c; (void)w; (void)freq;
    const int part = tid>>6, x = ((tid>>2)&8)+(tid&7), r = (tid>>3)&3;
    const unsigned column = unsigned(col-lane+x+16*part);
    const bool writer=(part < (First ? 3 : 1) && !r);
    const int dst=view.off[FREQ]+(writer ? int(column) : bid);
    State old={};
    if (writer || (First && tid==192)) old=prefetch(opt,dst);
    #pragma nounroll
    for (int t = stripe; (t&~1) < view.row->work_tiles; t += 16) {
        const bool live = t < view.row->work_tiles;
        const int tile = live ? t : 0;
        const gfloat* row = view.rec_f+tile*8*A08_FACTORS;
        const gfloat* partial = base+tile*DPA4C_V7_PRAD_STRIDE;
        if constexpr (First) {
            float dw[3] = {}, df[3] = {};
            #pragma unroll
            for (int group = 0; group < 2; ++group) {
                const gvec4* f = reinterpret_cast<const gvec4*>(row)+group*A08_FACTORS;
                const fvec4 b = f[Basis+bid], cs = f[Cosine+bid];
                #pragma unroll
                for (int u = 0; u < 3; ++u) {
                    const int ix = endpoint_column6(lane, u);
                    const fvec4 left = f[ix], right = f[32+ix], gate = f[Gate+lane+16*u];
                    #pragma unroll 2
                    for (int j = 0; j < 4; ++j) {
                        const float l = (left[j]+right[j])*gate[j];
                        dw[u] = fmaf(b[j], l, dw[u]);
                        df[u] = fmaf(cs[j], l, df[u]);
                    }
                }
            }
            float omega = 0;
            if (live) {
                acc0 += partial[col]+dw[0];
                acc1 += partial[col+16]+dw[1];
                acc2 += partial[col+32]+dw[2];
            }
            omega = fmaf(w[0], df[0], omega);
            omega = fmaf(w[16], df[1], omega);
            omega = fmaf(w[32], df[2], omega);
            #pragma unroll
            for (int mask = 8; mask; mask >>= 1)
                omega += __shfl_xor_sync(0xffffffffu, omega, mask);
            if (live && !lane) freq += partial[bid]+omega;
        } else {
            float dw = 0;
            #pragma unroll
            for (int group = 0; group < 2; ++group) {
                const gvec4* f = reinterpret_cast<const gvec4*>(row)+group*A08_FACTORS;
                const fvec4 hidden = f[Hidden+h], left = f[c], right = f[32+c];
                #pragma unroll 2
                for (int j = 0; j < 4; ++j) dw = fmaf(hidden[j],left[j]+right[j],dw);
            }
            if (live) acc0 += partial[col]+dw;
        }
    }
    s.stripe[0][stripe][lane] = acc0;
    if constexpr (First) {
        s.stripe[1][stripe][lane] = acc1;
        s.stripe[2][stripe][lane] = acc2;
        if (!lane) s.freq[stripe] = freq;
    }
    __syncthreads_lm();

    int bad = 0;

    if (part < (First ? 3 : 1)) {
        const auto& v = s.stripe[part];
        float val = (v[2*r][x]+v[2*r+8][x])+(v[2*r+1][x]+v[2*r+9][x]);
        val += __shfl_xor_sync(0xffffffffu, val, 8);
        val += __shfl_xor_sync(0xffffffffu, val, 16);
        if (!r) {

            if constexpr (First)
                update_radial<true,ProdOnly>(opt, old, dst, column, val, bad);
            else
                update_cached<ProdOnly>(opt, old, dst, val, bad);
        }
    } else if (First && (tid>>5) == 6) {
        float val = s.freq[lane];
        val += __shfl_xor_sync(0xffffffffu, val, 8);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 4);
        if (!(tid&31)) update_cached<ProdOnly>(opt, old, dst, val, bad);
    }
    return bad;
}

// Eight 4x8 warp tiles own four ordered pairs and sixteen channels.
// Preserve the exact double tree of pair_seeds6. Stripe j contributes
// (2j,2j+1) to the ordered first four leaves and 8+j to the final two.
DEV void ag4_pair_seeds(View view, PairSum6& s) {
    const int tid=threadIdx.x, lane=tid&31, q=lane>>3;
    const int c=(tid&7)+((tid>>2)&8), pair=tid>>6;
    const int a=pair>>1, b=pair&1, n=view.row->n_real;
    const auto* types=view.type+view.row->type_off;
    const auto* pp=ATOM(PPF)+16*b+c;
    const float deriv=view.pf[pair*DPA4C_V7_PF_STRIDE+DERIV+c];
    const int i=2*q, k=8+q;
    const double x=(i<n && types[i]==a) ? pp[i*32] : 0.0;
    const double y=(i+1<n && types[i+1]==a) ? pp[(i+1)*32] : 0.0;
    double hi=(k<n && types[k]==a) ? pp[k*32] : 0.0;
    const double v=x+y;
    hi+=shfl_xor_f64(hi,8);
    hi+=shfl_xor_f64(hi,16);
    const double v1=shfl_xor_f64(v,8), v2=shfl_xor_f64(v,16), v3=shfl_xor_f64(v,24);
    if (!q) {
        const double g=(((0.0+v)+v1)+v2)+v3+hi;
        if (c>=8) s.beta[pair][c&7]=g;
        s.delta[pair][c]=static_cast<float>(g*deriv);
    }
    __syncthreads_lm();
}

template<bool ProdOnly>
DEV int ag4_pair_owner(View view, int bid, const Adam& opt, PairSum6& s, int types) {
    const int tid = threadIdx.x;
    int bad = 0;
    if (bid >= 13) {
        const int row = (bid-13)*32+(tid>>3);
        if (row < types && row != view.type_ids[0] && row != view.type_ids[1])
            update<ProdOnly>(opt, 8*row+(tid&7), 0.0f, bad);
        return bad;
    }
    ag4_pair_seeds(view,s);
    if (bid >= 6 && bid < 9) {
        const int x = (bid-6)*256+tid;
        float grad = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            grad = fmaf(view.pf[p*DPA4C_V7_PF_STRIDE+HIDDEN+(x>>4)], s.delta[p][x&15], grad);
        update<ProdOnly>(opt, view.off[PW1]+x, grad, bad);
        return bad;
    }
    if (tid < 192) {
        const int p = tid/48, h = tid%48;
        const gvec4* row = reinterpret_cast<const gvec4*>(view.p_src+view.off[PW1]+h*16);
        const float l = pair_hidden_adjoint(row, s.delta[p]);
        const gfloat* pf = view.pf+p*DPA4C_V7_PF_STRIDE;
        s.dz[p][h] = l*pf[JG+h];
        s.dz[p][48+h] = l*pf[JV+h];
    } else if (bid >= 9) {
        const int i = tid&15, j = (tid-192)>>4, t = (bid-9)>>1;
        const int c = 4*((bid-9)&1)+j;
        double x = 0;
        if (i < view.row->n_real && view.type[view.row->type_off+i] == t)
            x = ATOM(PRO)[48*i+40+c];
        x += shfl_xor_f64(x, 1);
        x += shfl_xor_f64(x, 2);
        x += shfl_xor_f64(x, 4);
        x += shfl_xor_f64(x, 8);
        if (!i) s.center[j] = x;
    }
    __syncthreads_lm();
    if (bid < 6) {
        const int x = bid*256+tid, k = x/96, h = x%96;
        float grad = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int t = k < 8 ? p>>1 : p&1;
            grad = fmaf(view.p_src[8*view.type_ids[t]+(k&7)], s.dz[p][h], grad);
        }
        update<ProdOnly>(opt, view.off[PW0]+x, grad, bad);
    } else {
        const int t = (bid-9)>>1, c = 4*((bid-9)&1)+(tid>>6);
        const float grad = active_te6(view, t, c, s);
        if (!(tid&63)) update<ProdOnly>(opt, 8*view.type_ids[t]+c, grad, bad);
    }
    return bad;
}

template<int S, bool Wide, bool ProdOnly>
DEV int ag4_bias(View view, const Adam& a, int bid, int n, FitAdj& s) {
    int tid = threadIdx.x, bad = 0;
    constexpr int stride = 96, atom = FIT_PLANES*96;
    const Offsets off = view.off;
    const gfloat* fit = ATOM(FIT);
    constexpr int tiles = Wide ? DPA4C_V7_FIT_TILES_1W : DPA4C_V7_FIT_TILES;
    {
        int lane = tid&31, warp = tid/32;
        int k = (bid-tiles)*32+lane, out = 0;
        double v = 0;
        if (k < 288) {
            int l = bounded(k/96, 3), c = k%96;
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
            int r = bounded(k-385, 40);
            out = off[WA1]+r;
            for (int i = warp; i < n; i += 8) v += ATOM(PRO)[i*48+r];
        }
        State st={};
        if (!warp && k<425) st=prefetch(a,out);
        s.dpart[warp/4][warp&3][lane] = v;
        __syncthreads_lm();
        if (!warp && k < 425) {
            double x = 0, y = 0;
            #pragma nounroll
            for (int j = 0; j < 4; ++j) {
                x += s.dpart[0][j][lane];
                y += s.dpart[1][j][lane];
            }
            update_cached<ProdOnly>(a, st, out, static_cast<float>(x+y), bad);
        }
    }
    return bad;
}

template<int R>
DEV void ag4_update(DirectView& view, int types) {
    constexpr int NT = 102/R;
    constexpr int first = 13+A08_RAD;
    const int cta = blockIdx.x, tid = threadIdx.x;
    if (!cta && !tid) {
        if (!view.row->bad) view.bank[0] = view.row->bank^1;
        view.step[0] = view.row->raw_step+1;
    }
    if (view.row->bad) return;
    bind_bank(view, view.row->bank);
    const Adam opt = optimizer(view, 0);
    alignas(32) __shared__ Node4_6 s;
    int bad;
    if (cta < 13) bad = ag4_pair_owner<true>(view, (cta+9)%13, opt, s.pair, types);
    else if (cta < 13+A08_RW0) bad = ag4_radial_owner<true,true>(view, cta-13, opt, s.rad);
    else if (cta < first) bad = ag4_radial_owner<false,true>(view, cta-13-A08_RW0, opt, s.rad);
    else if (cta < first+NT) bad = ai_weights<R>(view, opt, cta-first);
    else if (cta < first+NT+14)
        bad = ag4_bias<8,true,true>(view, opt, DPA4C_V7_FIT_TILES_1W+cta-first-NT,
                                       view.row->n_real, s.fit);
    else bad = ag4_pair_owner<true>(view, 13+cta-first-NT-14, opt, s.pair, types);
    if (warp_or(bad) && !(tid&31)) {
        atomicOr(reinterpret_cast<unsigned*>(reinterpret_cast<uintptr_t>(view.bad)), 1u);
        atomicOr(reinterpret_cast<unsigned*>(reinterpret_cast<uintptr_t>(view.status+DPA4C_V7_FINAL_STATUS)), 1u);
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(256) void dpa4c_train_v7_b4_a08_ag4_prod(ARGS(B4N)) {
    BIND(B4N); (void)p1; (void)p2; (void)p4;
    ag4_update<1>(view, p5);
}
