namespace {
DEV void ag4_edge(View view, int p, int id, int v, float z) {
    const int axis = v/40, a = v%40, c = channel(a);
    const auto& plan = reinterpret_cast<const gEffStatic*>(view.eff_static)[id];
    const gfloat* pf = view.pf+plan.pf_offset;
    const int gr = a < 8 ? a+32 : a-8;
    gfloat* jrow = ATOM(FIT)+AG3_J+208*p+axis;
    jrow[4*a] = z;
    if (a<9) jrow[4*(40+a)] = plan.cs[9*axis+a];
    ATOM(FIT)[AG3_E+144*p+48*axis+ag3_col(gr)] = fmaf(pf[c],z,pf[SHIFT+c]*plan.cs[9*axis+harmonic(a)]);
}

template<bool Mix, class R, class G>
DEV void ag4_reverse(const R& rp, RoWork& w, ReverseScratch& tmp, Cartesian& cart,
                         const float* mb, const float* dd, float inv0,
                         G* gr, float* out) {
    const int warp = threadIdx.x>>5, lane = threadIdx.x&31;
    if (warp == 9) {
        if constexpr (Mix) {
            if (lane < 8) out[lane] = (w.dg[lane]-gr[32+lane]*dd[0])*inv0;
        } else {
            float dot0 = sum_8(lane < 8 ? w.g[lane]*mb[lane] : 0.0f);
            if (lane < 8) gr[48*A08_PAD+ag3_col(32+lane)] = gr[32+lane] = out[32+lane] = w.g[lane]*inv0;
            if (lane >= 10 && lane < 16) gr[48*A08_PAD+ag3_col(32+lane)] = gr[32+lane] = out[32+lane] = 0.0f;
            if (!lane) gr[48*A08_PAD+ag3_col(40)] = gr[40] = out[40] = (w.g[60]-dot0*inv0)*(0.5f*inv0);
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

template<bool MIX, int S, bool Early = false, bool FitLive = false>
DEV void ag3_forward(View view, int i, int ti, Fit& s, RoWork& work, Ag3Weights& weights,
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

        float bias = MIX ? 0.0f : w[off[BIAS0+2*l]+col];
        float v = l ? gemv<S,24,Ahead,true>(s.layer[l-1], m, slice, col, bias, weights.reg[2*l], nullptr)
                    : gemv<S,K0,Ahead,true>(s.io, m, slice, col, bias, weights.reg[2*l], nullptr);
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
            gh = gemv<S,24,Ahead,true>(dz,m,slice,col,gh,weights.reg[2*l+1],nullptr);
        } else if ((tid >> 5)*WIDTH < 70) {
            float gx = gemv<S,24,Ahead,true>(dz, m, slice, col, 0.0f, weights.reg[1], nullptr);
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

constexpr int W26_TU5_RP_VEC4S = static_cast<int>(sizeof(RoF1Persist) / sizeof(fvec4));
constexpr int W26_TU5_A08_RP_OFF = 16 * 40;
constexpr int W26_TU5_A08_RP_STRIDE = 208;
static_assert(sizeof(RoF1Persist) % sizeof(fvec4) == 0, "RoF1Persist 16B aligned");
static_assert(W26_TU5_RP_VEC4S <= 64 && W26_TU5_RP_VEC4S * 4 <= W26_TU5_A08_RP_STRIDE, "A08 RoF1Persist fits");
static_assert(W26_TU5_A08_RP_OFF + A08_PAD * W26_TU5_A08_RP_STRIDE <= 160 * 40, "A08 RoF1Persist inside unused A_MOM");
static_assert((A_MOM + W26_TU5_A08_RP_OFF) % 4 == 0 && W26_TU5_A08_RP_STRIDE % 4 == 0, "A08 16B alignment");

DEV gvec4* w26_tu5_a08_rp_slot(View view, int i) {
    return reinterpret_cast<gvec4*>(ATOM(MOM) + W26_TU5_A08_RP_OFF + i * W26_TU5_A08_RP_STRIDE);
}

DEV void w26_native_moment(View view, int i, int t, int g, int plane, float* sums) {
    const int lane = int(threadIdx.x) & 31, sub = lane & 15;
    const int word = view.tile_grp[2 * (view.row->type_off + i) + t];
    const int degree = word & 127, tile = word >> 7;
    const int base = (2 * i + t) * 64;
    const int h = g < 2 ? 0 : g - 1;
    const gvec4* jet = reinterpret_cast<const gvec4*>(view.jet) + (g == 1 ? plane : 0);
    fvec4 a = {};
    #pragma nounroll
    for (int j = lane >> 4; j * 16 < degree; j += 2) {
        const int ordinal = 16 * j + sub;
        const fvec4 r = jet[ordinal < degree ? base + ordinal : plane - 1];
        const float u = view.c_tile[(9 * (tile + j) + h) * 16 + sub];
        #pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = fmaf(u, r[k], a[k]);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = sum_32(a[k]);
    if (!lane) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) sums[4 * g + k] = a[k];
    }
}

DEV void w26_build_jz_nat(View view, int n, int plane) {
    static_assert(128 * A08_PAIRS_CTA == 768, "companion width");
    const int tid = int(threadIdx.x), v = tid & 127;
    const int p = (int(blockIdx.x) - n) * A08_PAIRS_CTA + (tid >> 7);
    const ivec4 frame = incidence(view, 0);
    if (p >= frame.y || v >= 126) return;
    const int id = frame.x + p;
    const gEffStatic* plans = reinterpret_cast<const gEffStatic*>(view.eff_static);
    if (v >= 120) {
        const int t=v-120, axis=t>>1, k=t&1;
        const float dv=plans[id].dv[t];
        gfloat* eff=ATOM(FIT)+AG3_E+144*p+48*axis;
        eff[ag3_col(40+k)]=dv;
        eff[ag3_col(42+k)]=0.f;
        eff[ag3_col(44+k)]=0.f;
        eff[ag3_col(46+k)]=0.f;
        ATOM(FIT)[AG3_J+208*p+4*(49+k)+axis]=dv;
        return;
    }
    const int lo = plans[id].lo, hi = plans[id].hi;
    const int axis = v / 40, a = v % 40, c = channel(a), k = 3 * harmonic(a) + axis;
    const int first = view.members[id];
    const int jet0 = (c >> 2) * plane * 4 + (c & 3);
    double sum = 0;
    #pragma unroll 2
    for (int e = lo; e < hi; ++e) {
        const int g = first + (e - lo);
        const gfloat* kp = view.kp + 60 * e + k;
        const gfloat* r = view.jet + jet0 + 4 * g;
        sum += double(kp[0]) * double(r[0]) + double(kp[27]) * double(r[8 * plane]);
    }
    ag4_edge(view, p, id, v, static_cast<float>(sum));
}

DEV void w26_reverse_primal_tu5(const Alignment& a, const RoWork& w, const ReverseScratch& tmp,
                                Cartesian& cart, const float* mb, float inv1, gfloat* gr, float* gred) {
    if (threadIdx.x >= 32) return;
    const int lane = int(threadIdx.x);
    float g, unused = 0;
    angular_grad<false>(a, w, tmp, cart, lane, g, unused);
    cart.g_lms[lane] = g;
    __syncwarp(0xffffffffu);
    const float gm = alignment_transpose(a, cart.g_lms, lane);
    gr[48*A08_PAD+ag3_col(lane)] = gr[lane] = gred[lane] = gm * inv1;
    const float dot1 = sum_32(gm * mb[8 + lane]);
    if (lane == 1) gr[48*A08_PAD+ag3_col(41)] = gr[41] = gred[41] = (w.g[61] - dot1 * inv1) * (0.5f * inv1);
}

DEV void w26_first_a08_v16_export(View view, int plane) {
    const int i = int(blockIdx.x);
    alignas(16) __shared__ Fit fit;
    alignas(16) __shared__ Primal m;
    alignas(16) __shared__ Alignment a;
    alignas(16) __shared__ RoF1Persist rp;
    alignas(16) __shared__ RoWork work;
    if (i >= view.row->n_real) return;
    const int ti = view.type[i], tid = int(threadIdx.x), warp = tid >> 5;
    const gfloat* w = view.p_src;
    const float* div = fit.layer[2]+PacketDiv;
    Ag3Weights weights;
    weights.fetch<false>(view);
    float* packet = fit.layer[2];
    preload_b1(view, i, packet);
    load_alignment(view, w, a, tid-736u);
    {
        const int t = warp / 10, g = warp % 10;
        if (t < 2) w26_native_moment(view, i, t, g, plane, m.sums[t]);
    }
    __syncthreads_lm();
    const int z = tid - 96;
    if (unsigned(z) < 80u) ATOM(Z)[i * 80 + z] = m.sums[z / 40][z % 40];
    const int k = moment_index(tid);
    if (k < 40) normalize_b1<16>(k,2,ti,m,packet,packet+PacketCS,packet+PacketDiv);
    __syncwarp(0xffffffffu);
    const float inv0=warp==9 ? 1.0f/div[0]:0.f;
    const float inv1=warp==0 ? 1.0f/div[1]:0.f;
    const gfloat* emb = w + view.off[TE] + 8 * view.type_ids[ti];
    readout<false>(m.m, nullptr, nullptr, view.mean, view.invs, emb, div, a, rp, work, fit.io);
    if (tid >= 96 && tid < 136) ATOM(MOM)[i * 40 + tid - 96] = m.m[tid - 96];
    __syncthreads_lm();
    ag3_forward<false,8,false,true>(view,i,ti,fit,work,weights);
    gfloat* gr = ATOM(G_RED) + 48 * i;
    if (warp == 8) energy_head<8>(view, fit, i, ti);
    const unsigned rk = unsigned(tid - 320);
    if (rk < static_cast<unsigned>(W26_TU5_RP_VEC4S))
        w26_tu5_a08_rp_slot(view, i)[rk] = reinterpret_cast<const fvec4*>(&rp)[rk];
    ag4_reverse<false>(rp, work, fit.rev, fit.cart, m.m, nullptr, inv0, gr, m.gred);
    w26_reverse_primal_tu5(a, work, fit.rev, fit.cart, m.m, inv1, gr, m.gred);
}
}  // namespace

extern "C" __global__ __launch_bounds__(768) void dpa4c_train_v7_b1_a08_ag4_prod(ARGS(B1N)) {
    BIND(B1N); (void)p1; (void)p4;
    if (int(blockIdx.x) < p0) {
        bind_geometry<false>(view);
        return w26_first_a08_v16_export(view, p2);
    }
    view.eff = view.jz + A08_EFF;
    w26_build_jz_nat(view, p0, p2);
}
