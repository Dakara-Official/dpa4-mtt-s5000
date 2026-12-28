namespace {
struct AG3Jac {
    int ptr;
    fvec4 d[3];
    DEV void load(View view, int i) {
        const int tid=threadIdx.x, part=(tid>>3)&3, t=tid>>8;
        const int k=8*((tid>>5)&7)+(tid&7);
        ptr=view.eff_plan[32*(view.row->type_off+i)+24+4*t+part];
        const int count=(ptr>>8)&3;
        const auto* src=reinterpret_cast<const gvec4*>(ATOM(FIT)+AG3_J);
        #pragma unroll
        for (int stripe=0;stripe<3;++stripe) {
            if (k<51 && stripe<count) d[stripe]=src[52*((ptr&255)+4*stripe)+k];
        }
    }
    DEV void reduce(int i, Moments& m, const float (*q)[4]) const {
        const int tid=threadIdx.x, part=(tid>>3)&3, t=tid>>8;
        const int k=8*((tid>>5)&7)+(tid&7);
        const int count=(ptr>>8)&3;
        float val=0.f;
        #pragma unroll
        for (int r=0;r<3;++r) {
            if (k<51 && r<count) {
                const int j=(ptr>>(12+4*r))&15;
                const float dx=q[i][0]-q[j][0],dy=q[i][1]-q[j][1],dz=q[i][2]-q[j][2];
                val+=fmaf(d[r].z,dz,fmaf(d[r].y,dy,d[r].x*dx));
            }
        }
        val+=__shfl_xor_sync(0xffffffffu,val,8);
        val+=__shfl_xor_sync(0xffffffffu,val,16);
        if (!part && k<51) m.sums[t][k]=val;
    }
};

DEV double ag4_slot(View view, const gint32* plan, int fa, int side, int slot, int q) {
    const int link = plan[2*slot + side];
    double d = 0.0;
    if (link >= 0) {
        const gvec4* gr=reinterpret_cast<const gvec4*>(ATOM(G_RED)+48*A08_PAD+(unsigned(link)>>16));
        const gvec4* eff=reinterpret_cast<const gvec4*>(ATOM(FIT)+AG3_E+(link&65535)+48*fa);
        const fvec4 a=gr[q], b=gr[q+4], c=gr[q+8];
        const fvec4 x=eff[q], y=eff[q+4], z=eff[q+8];
        const float a0=fmaf(b.z,y.z,fmaf(c.x,z.x,0.f));
        float a8=fmaf(a.x,x.x,0.f);
        if (q<2) a8=fmaf(c.z,z.z,a8);
        const float a4=fmaf(b.w,y.w,fmaf(c.y,z.y,0.f));
        const float a12=fmaf(a.y,x.y,0.f);
        const double t0=double(a0)+double(fmaf(a.z,x.z,0.f));
        const double t8=double(a8)+double(fmaf(b.x,y.x,0.f));
        const double t4=double(a4)+double(fmaf(a.w,x.w,0.f));
        const double t12=double(a12)+double(fmaf(b.y,y.y,0.f));
        d=(t0+t8)+(t4+t12);
    }
    d += shfl_xor_f64(d, 2);
    d += shfl_xor_f64(d, 1);
    return d;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
constexpr int W26_A08_RP_OFF = 16 * 40;
constexpr int W26_A08_RP_STRIDE = 208;
constexpr int W26_RP_VEC4S = static_cast<int>(sizeof(RoF1Persist) / sizeof(fvec4));
static_assert(sizeof(RoF1Persist) % sizeof(fvec4) == 0, "RoF1Persist 16B aligned");
static_assert(W26_RP_VEC4S * 4 <= W26_A08_RP_STRIDE && W26_RP_VEC4S <= 64, "RoF1Persist fits");
static_assert(W26_A08_RP_OFF + A08_PAD * W26_A08_RP_STRIDE <= 160 * 40, "A08 RoF1Persist inside unused A_MOM");
static_assert((A_MOM + W26_A08_RP_OFF) % 4 == 0 && W26_A08_RP_STRIDE % 4 == 0, "16B alignment");

DEV gvec4* w26_a08_rp_slot(View view, int i) {
    return reinterpret_cast<gvec4*>(ATOM(MOM) + W26_A08_RP_OFF + i * W26_A08_RP_STRIDE);
}

template<bool Mix, class R>
DEV void w26_cubic_grad_6l(const R& rp, const RoWork& w, ReverseScratch& tmp, int lane, int k) {
    const int c = lane < 6 ? lane : 0;
    const XYZ h = cubic_weights(w.g, k);
    const float p0 = rp.product[0].e[c][0], p1 = rp.product[1].e[c][0], p2 = rp.product[2].e[c][0];
    const float a = dot(h, {p0, p2, p1});
    const float xx = __shfl_sync(0xffffffffu, a, 0);
    const float yy = __shfl_sync(0xffffffffu, a, 1);
    const float zz = __shfl_sync(0xffffffffu, a, 2);
    if (lane == 3) tmp.cubic[0][k] = (TraceScale * 2.0f * Inv2) * a;
    else if (lane == 4) tmp.cubic[1][k] = (TraceScale * 2.0f * Inv2) * a;
    else if (lane == 2) tmp.cubic[2][k] = (TraceScale * Inv6) * fmaf(2.0f, zz, -(xx + yy));
    else if (lane == 5) tmp.cubic[3][k] = (TraceScale * 2.0f * Inv2) * a;
    else if (lane == 0) tmp.cubic[4][k] = (TraceScale * Inv2) * (xx - yy);
    if constexpr (Mix) {
        const XYZ dh = cubic_weights(w.dg, k);
        const float d0 = w.dproduct[0].e[c][0], d1 = w.dproduct[1].e[c][0], d2 = w.dproduct[2].e[c][0];
        const float da = dot(dh, {p0, p2, p1}) + dot(h, {d0, d2, d1});
        const float dxx = __shfl_sync(0xffffffffu, da, 0);
        const float dyy = __shfl_sync(0xffffffffu, da, 1);
        const float dzz = __shfl_sync(0xffffffffu, da, 2);
        if (lane == 3) tmp.cubic[0][k + 2] = (TraceScale * 2.0f * Inv2) * da;
        else if (lane == 4) tmp.cubic[1][k + 2] = (TraceScale * 2.0f * Inv2) * da;
        else if (lane == 2) tmp.cubic[2][k + 2] = (TraceScale * Inv6) * fmaf(2.0f, dzz, -(dxx + dyy));
        else if (lane == 5) tmp.cubic[3][k + 2] = (TraceScale * 2.0f * Inv2) * da;
        else if (lane == 0) tmp.cubic[4][k + 2] = (TraceScale * Inv2) * (dxx - dyy);
    }
}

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
        rp.dv[co][j] = d[0] * a.a1[0][j] + d[1] * a.a1[1][j] + d[2] * a.a1[2][j] + d[3] * a.a1[3][j];
    }
    if (lw == 1) {
        if (lane < 20) {
            const int mc = lane >> 2, j = lane & 3;
            const float* d = dmb + 20 + mc * 4;
            rp.dt2[mc][j] = d[0] * a.a2[0][j] + d[1] * a.a2[1][j] + d[2] * a.a2[2][j] + d[3] * a.a2[3][j];
        }
        __syncwarp(0xffffffffu);
        if (lane < 10) {
            const int k = lane / 5, mc = lane % 5;
            (k ? rp.dq : rp.dp)[mc] = rp.dt2[mc][0] * a.wp[0][k] + rp.dt2[mc][1] * a.wp[1][k]
                                    + rp.dt2[mc][2] * a.wp[2][k] + rp.dt2[mc][3] * a.wp[3][k];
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
        #pragma unroll
        for (int h = 0; h < 5; ++h)
            d += rp.dt2[h][i] * rp.t2[h][j] + rp.t2[h][i] * rp.dt2[h][j];
        if (i != j) d *= sqrt2;
        out[fit_idx(18 + lane)] = d * invs[18 + lane];
    } else if (lw < 2) {
        constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
        if (lane < 4) {
            const int k = lw, j = lane & 3;
            const float Q_xx = rp.Q[k][0][0], Q_xy = rp.Q[k][0][1], Q_xz = rp.Q[k][0][2];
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
            rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy; rp.du_probe[k][j][2] = duz;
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

struct W26DirectCenter {
    CenterWork<32, true> center;
    float gamma[32];
};
struct alignas(32) W26Node3F {
    alignas(16) float q_lms[A08_PAD][4];
    float ge_lms;
    float _pad[7];
    union alignas(32) {
        W26DirectCenter atom;
        Reverse rad[3];
    };
};

DEV void w26_proj6_emit_shfl(const Projection6& ep, gfloat* rec_f, const float* m_tg, float tg_ang) {
    #pragma clang fp contract(off)
    const int lane = int(threadIdx.x) & 31;
    const int c = lane & 7, c3 = lane & 3, base = lane & 24;
    float tlo[4], thi[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        tlo[j] = __shfl_sync(0xffffffffu, tg_ang, 4 * j + c3);
        thi[j] = __shfl_sync(0xffffffffu, tg_ang, 16 + 4 * j + c3);
    }
    float val_a = ep.c0 * m_tg[c];
    if (c < 4) {
        float x[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            x[j] = ep.lo[j] * tlo[j] + ep.hi[j] * thi[j];
        val_a += (x[0] + x[2]) + (x[1] + x[3]);
    }
    val_a *= ep.scale;
    float u = 0, v = 0, w = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float z = __shfl_sync(0xffffffffu, val_a, base + j);
        u = fmaf(z, (j < 4 ? ep.u0 : ep.u1)[j & 3], u);
        v = fmaf(z, (j < 4 ? ep.v0 : ep.v1)[j & 3], v);
        w = fmaf(z, (j < 4 ? ep.w0 : ep.w1)[j & 3], w);
    }
    if (ep.slot >= 0) store_endpoint6(rec_f, ep.slot, c, val_a, u, v, w);
}

template<class G>
DEV void w26_reverse_phase_a_lw_mix(int lw, int lane, const RoF3Persist& rp, RoWork& w,
                                    ReverseScratch& tmp, Cartesian& cart, const float* dd,
                                    float inv0, G* gr, float* out) {
    if (lw == 9) {
        if (lane < 8) out[lane] = (w.dg[lane] - gr[32 + lane] * dd[0]) * inv0;
    } else if (lw <= 3) {
        if (lw < 2) cartesian_probe<true, false>(rp, w, cart, lw, lane);
        else cartesian_probe<true, true>(rp, w, cart, lw - 2, lane);
    } else if (lw == 4 && lane < 12) {
        float g = 0, dg = 0;
        gram_grad<true>(rp, w, lane / 4, lane & 3, g, dg);
        w.gram[lane] = g;
        w.dgram[lane] = dg;
    } else if (lw == 5 && lane < 20) {
        const int j = lane & 3, h = lane / 4;
        float lo = 0, hi = 0, dg = 0;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int sl = 18 + ro_sym_pair(j, m);
            const float f = m == j ? 2.0f : 1.4142135623730951f;
            const float c = w.g[sl] * f, v = rp.t2[h][m];
            if (m < 2) lo += c * v;
            else hi += c * v;
            dg += (w.dg[sl] * f) * v + c * rp.dt2[h][m];
        }
        tmp.tensor[0][lane] = lo;
        tmp.tensor[1][lane] = hi;
        tmp.dtensor[lane] = dg;
    } else if (lw == 6 || lw == 7) {
        w26_cubic_grad_6l<true>(rp, w, tmp, lane, lw - 6);
    }
}

DEV void w26_reverse_mixed_lw(int lw, int lane, const Alignment& a, const RoF3Persist& rp,
                              const RoWork& w, const ReverseScratch& tmp, Cartesian& cart,
                              const float* mb, const float* dmb, gfloat* po) {
    if (lw < 2) {
        const bool live = (lane < 12) == (lw == 0);
        float g = 0, dg = 0;
        if (live) {
            angular_grad<true>(a, w, tmp, cart, lane, g, dg);
            cart.g_lms[lane] = g;
            cart.dg_lms[lane] = dg;
        }
        __syncwarp(0xffffffffu);
        pullback_wa(cart, mb, dmb, po, lw, lane);
    } else if (lw == 2 && lane < 8) {
        const int j = (lane >> 1) & 3, k = lane & 1;
        float wp = 0;
        #pragma unroll
        for (int h = 0; h < 5; ++h)
            wp += pro_pair(rp.t2[h][j], rp.dt2[h][j],
                           probe_grad<true>(w, tmp, k, h), probe_grad<false>(w, tmp, k, h));
        po[32 + lane] = wp;
    }
}

DEV void w26_fitting_deep_pre_mix(View view, int i, Fit& s, RoWork& work,
                                  Ag3Weights& weights, const B3Operands* saved) {
    const int tid = int(threadIdx.x), lane = tid & 31;
    const int col = (tid >> 5) * 4 + (lane & 3), slice = lane >> 2;
    constexpr int stride = 96;
    const auto* packed = reinterpret_cast<const gvec4*>(view.p_src + 3 * DPA4C_V7_BANK_STRIDE);
    gfloat* planes = ATOM(FIT) + i * FIT_PLANES * 96;
    constexpr int matrix = 96 * 96 / 4;
    float gh = 0, v0 = 0, v1 = 0, gz2 = 0;
    if (tid < 70) planes[DX0 * stride + tid] = s.io[fit_idx(tid)];
    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        const auto* m = packed + 2 * l * matrix;
        const float v = l ? gemv<8,24,true,true>(s.layer[l-1],m,slice,col,0.f,weights.reg[2*l],nullptr)
                          : gemv<8,16,true,true>(s.io,m,slice,col,0.f,weights.reg[0],nullptr);
        if (slice == 0) {
            if (l == 0) v0 = v;
            else if (l == 1) v1 = v;
            else {
                gh = saved->head_ge[col];
                gz2 = fmaf(saved->gh0[2][col], v, gh * saved->first[2][col]);
            }
            float y = saved->first[l][col] * v;
            if (l) y += s.layer[l - 1][fit_idx(col)];
            if (l != 2) s.layer[l][fit_idx(col)] = y;
            planes[(DH0 + l) * stride + col] = y;
        }
        if (l != 2) __syncthreads_lm();
    }
    #pragma unroll
    for (int l = 2; l >= 0; --l) {
        float* dz = s.layer[l & 1];
        if (slice == 0) {
            const float a = l == 2 ? gz2 : fmaf(saved->gh0[l][col], l ? v1 : v0, gh * saved->first[l][col]);
            dz[fit_idx(col)] = a;
            planes[(TGZ0 + l) * stride + col] = a;
        }
        __syncthreads_lm();
        const auto* m = packed + (2 * l + 1) * matrix;
        if (l) {
            gh=gemv<8,24,true,true>(dz,m,slice,col,gh,weights.reg[2*l+1],nullptr);
        } else if ((tid >> 5) < 18) {
            const float gx = gemv<8, 24, true, true>(dz, m, slice, col, 0.0f, weights.reg[1], nullptr);
            if (slice == 0 && col < 70) {
                const float scaled = gx * view.invs[col];
                if (col < 64) work.dg[col] = scaled;
                if (col >= 62) ATOM(PRO)[i * 48 + col - 22] = scaled;
            }
        }
    }
    __syncthreads_lm();
}

DEV void w26_preload_center_state(View view, int i, CenterWork<32, true>& scratch, float* gamma) {
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    auto& s = scratch.storage.post;
    auto& m = scratch.m;
    if (warp >= 16 && warp < 19) {
        const int col96 = (warp - 16) * 32 + lane;
        const gfloat* planes = ATOM(FIT) + i * FIT_PLANES * 96;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            s.saved.first[l][col96] = planes[(Z0 + l) * 96 + col96];
            s.saved.gh0[l][col96] = planes[(GH0 + l) * 96 + col96];
        }
        s.saved.head_ge[col96] = view.p_src[view.off[HEAD] + col96];
    } else if (warp == 19) {
        load_alignment(view, view.p_src, scratch.a, lane);
    } else if (warp >= 20 && warp < 22) {
        const int j = (warp - 20) * 32 + lane;
        s.work.g[j] = ATOM(G_DESC)[i * 70 + j] * view.invs[j];
    } else if (warp >= 22) {
        const unsigned rk = unsigned(tid - 704);
        if (rk < 40u) s.fit.gred_cache[rk] = ATOM(G_RED)[48 * i + rk];
        if (rk < static_cast<unsigned>(W26_RP_VEC4S)) {
            reinterpret_cast<fvec4*>(static_cast<RoF1Persist*>(&s.rp))[rk] = w26_a08_rp_slot(view, i)[rk];
        }
        if (tid >= 728) m.m[tid - 728] = ATOM(MOM)[i * 40 + tid - 728];
    }
    preload_b3(view, i, m, gamma);
}

DEV void w26_inline_b2_q2_hoist(View view, int i, W26Node3F& s, bool is_center, bool is_writer) {
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int side = lane >> 4, j = (lane >> 2) & 3, q = lane & 3;
    const int n = view.row->n_real, n3 = 3 * n;
    #pragma unroll
    for (int r=0;r<2;++r) {
        const int fidx = r * 24 + warp;
        if (fidx < n3) {
            const int fi = (fidx * 21846) >> 16;
            const int fa = fidx - 3 * fi;
            const gint32* plan = view.eff_plan + 32 * (view.row->type_off + fi);
            const bool compact = plan[8] < 0;
            const double d0 = ag4_slot(view, plan, fa, side, j, q);
            double z;
            if (compact) {
                z = (d0 + 0.0) + 0.0;
            } else {
                const double d4 = ag4_slot(view, plan, fa, side, j + 4, q);
                const double d8 = (plan[16] < 0) ? 0.0 : ag4_slot(view, plan, fa, side, j + 8, q);
                z = (d0 + d8) + (d4 + 0.0);
            }
            z += shfl_xor_f64(z, 8);
            z += shfl_xor_f64(z, 4);
            const double force = z - shfl_xor_f64(z, 16);
            if (!lane) {
                const float qval = static_cast<float>(view.row->loss_f_scale * (force - view.label_f[fidx]));
                s.q_lms[fi][fa] = qval;
                if (is_writer) {
                    view.force[fidx] = force;
                    ATOM(Q)[fidx] = qval;
                }
            }
        }
    }
    if (is_center && warp == 23) {
        double sum = lane < n ? view.atom_e[lane] : 0.0;
        sum = sum_32_f64(sum);
        const double e = combine4(!lane ? sum : 0.0);
        if (!lane) {
            const double ge = view.row->loss_e_scale * (e - view.row->label_e);
            const float gef = static_cast<float>(ge);
            s.ge_lms = gef;
            if (is_writer) {
                view.energy[0] = e;
                view.ge[0] = ge;
                ATOM(GE_FIT)[0] = gef;
            }
        }
    }
    if (is_center && warp >= 16) {
        w26_preload_center_state(view, i, s.atom.center, s.atom.gamma);
    }
    __syncthreads_lm();
}

DEV void ag4_mixed(DirectView& view, int n, int plane, int k4, W26Node3F& ns) {
    const int i = int(blockIdx.x), task = i - n;
    if (task < 0) {
        if (i >= view.row->n_real) return;
    } else {
        if (task >= view.row->work_tiles) return;
    }
    bind_b3f_arena(view, plane);
    const int descriptor = task<0 ? view.type[i] : 0;
    Ag3Weights banked;
    if (task<0) banked.fetch<true>(view);
    AG3Jac packet;
    if (task < 0 && int(threadIdx.x)<512) packet.load(view,i);
    w26_inline_b2_q2_hoist(view, i, ns, task < 0, i == 0);
    if (task >= 0) {
        const int part = int(threadIdx.x) >> 8;
        const int tile = task + A08_RAD_COMPANIONS * part;
        return radial_reverse_lms(view, tile, ns.rad[part], ns.q_lms);
    }

    auto& scratch = ns.atom.center;
    auto& m = scratch.m;
    auto& a = scratch.a;
    auto& s = scratch.storage.post;
    float* gamma = ns.atom.gamma;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;

    const int ti = descriptor & 1;

    if (warp < 16) {
        packet.reduce(i,m,ns.q_lms);
    } else if (warp < 19) {
        const int col96 = (warp - 16) * 32 + lane;
        s.saved.head_ge[col96] *= ns.ge_lms;
    } else if (tid == 767) {
        m.ge = ns.ge_lms;
    }

    __syncthreads_lm();
    const int idx = moment_index(tid);
    if (idx < 40) normalize_b3<16>(idx, 2, m, ti ? m.tg : m.sums[2], m.sums[2]+32);
    __syncwarp(0xffffffffu);
    w26_readout_pre_cached_mix(warp,lane,m.dm,m.dd,view.invs,a,s.rp,s.fit.io);
    __syncthreads_lm();
    w26_readout_post_cached_mix(warp,lane,view.invs,s.rp,s.work,s.fit.io);
    __syncthreads_lm();

    w26_fitting_deep_pre_mix(view, i, s.fit, s.work, banked, &s.saved);
    auto* gr = mixed_gred<true>(s.fit, ATOM(G_RED) + 48 * i);
    w26_reverse_phase_a_lw_mix(warp, lane, s.rp, s.work, s.fit.rev, s.fit.cart, m.dd,
                               1.0f / m.sums[2][32], gr, m.tg);
    __syncthreads_lm();

    if (warp < 3)
        return w26_reverse_mixed_lw(warp, lane, a, s.rp, s.work, s.fit.rev, s.fit.cart,
                                    m.m, m.dm, ATOM(PRO) + 48 * i);
    const bool ppf = warp == 19 || warp == 20;
    const bool proj = unsigned(warp - 3) < (unsigned(descriptor) >> 1);
    if (!ppf && !proj) return;
    const int t = ppf ? warp - 19 : 0, row = i * 2 + t;
    EarlySlots partial;
    Projection6 ep;
    if (ppf) partial.issue(view, row, t, m, gr);
    else ep.issue(view, i, gamma, k4);

    float unused, dg;
    angular_grad<true>(a, s.work, s.fit.rev, s.fit.cart, lane, unused, dg);
    const float* weights = lane < 12 ? a.a1[lane & 3] : a.a2[lane & 3];
    float dgm = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        dgm += __shfl_sync(0xffffffffu, dg, (lane & 28) + j) * weights[j];
    const float tg_ang = (dgm - gr[lane] * m.dd[1]) * (1.0f / m.sums[2][33]);

    if (ppf) {
        const float x = sum_angular(fmaf(tg_ang, partial.z, partial.dg));
        const float y = sum_angular(fmaf(tg_ang, partial.cs, partial.db));
        if (lane < 8) {
            gfloat* out = ATOM(PPF) + 16 * row;
            out[lane] = lane < 4 ? x + partial.dg0 : partial.dg0;
            out[lane + 8] = lane < 4 ? y + partial.db0 : partial.db0;
        }
        return;
    }
    w26_proj6_emit_shfl(ep, view.rec_f, m.tg, tg_ang);
}
}  // namespace
extern "C" __global__ __launch_bounds__(768) void dpa4c_train_v7_b3_a08_ag4_prod(ARGS(B3A)) {
    BIND(B3A); (void)p1; (void)p4; bind_geometry<false>(view);
    alignas(32) __shared__ W26Node3F s;
    ag4_mixed(view, p0, p2, p3, s);
}
