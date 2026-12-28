// A01 :v19 5-launch production update (ZERO B2 launch, ZERO ABI/BANK_FLOATS expansion!):
//   - B0: verbatim :v18 51r clear of 4 deterministic int32 neighbor force bins + radial/pair forward.
//   - B1: w23_b1_opt (73r PLAIN_BST1, STRICT ZERO mir_recolor!): verbatim :v18 2-bar primal RO
//         (exact FP32 1.0f/pkt -> dE=0.0) + W0 K=18 preload during readout_post_lw +
//         FP32 W0..W2 fwd + 11-bit IEEE FP16 FMMA_161632 backmix W2^T..W0^T (reading in-place PACK) +
//         W18 energy_head<8> + W19..20 rp export overlapped in W0^T + W23 reverse_primal_lw +
//         4-bin bit-exact int32 fixed-point (2^18) atomicAdd neighbor scatter.
//   - B3: w26_b3_1p_hoist (68r PLAIN_BST1, STRICT ZERO mir_recolor!): 1-warp pre-Bar-0 e_red +
//         hoisted stage_edge global loads (ev_f/env_edge/jet pre-Bar-0) + hoisted-dd1 reg-shfl
//         0-bar cached mixed RO + 6-layer FP16 FMMA_161632 (W0 Fold16=true) + post-Bar-8 DH/TGZ +
//         overlapped A01EarlyPre::preload behind revA (0-ULP exact).
//   - B4: b4_sreg8_pf2_om (<=60r REC60_BST1, SREG<=185<=192 1-wave, 14368B LMS, 6 bars): always tile=16
//         SpatialV2<16> + dual-wave unrolled P2 + hoisted RW0 om0..2 pre-P3 (#pragma unroll 4) +
//         verbatim ii_pair_w7d<3> + o_fit_owner with EXACT update_cached<true> & zero-32b-SREG
//         IEEE-754 RNE [W_f16 | W^T_f16] pack inside dead W^T_fp32 slot (0 _Float16, 0 CVT16, 0 ABI bump!).
//   - B5: 1-burst zero-loop <=5-tile LDG.B128 radial5_t16 + 0-bar parallel lane 0..3 FP64 beta & 3x-fewer-w TE +
//         low-reg 3-group factored PW0 + 0-ULP m==0&&v==0 Inact fast-path + EXACT update_radial/update_cached<true>.
// Prefixes, diagnostic GRAD_ONLY, and Test-B fallback (pitch < 800) retain the general v7 path.

#if V7_LEAD_ONLY == 14
typedef float A01Fvec2 __attribute__((ext_vector_type(2), aligned(8), may_alias));
typedef unsigned short A01Word16 __attribute__((may_alias));
typedef A01Word16 A01GlobalWord16 __attribute__((address_space(1)));
typedef unsigned int A01U32 __attribute__((may_alias));
typedef A01U32 A01GlobalU32 __attribute__((address_space(1)));

extern "C" __global__ __launch_bounds__(256) void dpa4c_v7_b0_a01_lead_prod(ARGS(B0FC)) {
    BIND(B0FC); (void)p1;
    start_step(view, p0, p3, p4);
    if (!blockIdx.x) {
        auto* dst = reinterpret_cast<gvec4*>(view.rec_f + 480);
        #pragma unroll
        for (int idx = int(threadIdx.x); idx < 480; idx += 256)
            dst[idx] = fvec4{};
    }
    forward0<3, true, B0Mode::G06>(view, p2, 0);
}

extern "C" __global__ __launch_bounds__(288) void dpa4c_v7_b2_a01_lead_prod(ARGS(B2LEAD)) {
    BIND(B2LEAD); (void)p1; (void)p2; (void)p4;
    alignas(16) __shared__ Gather s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = int(blockIdx.x) - 1, n = view.row->n_real;
    if (i < 0) {
        gather_energy(view, n, s);
        return;
    }
    if (i >= n) return;
    const int chunk = warp % 3, axis = warp / 3, out = 3 * i + chunk;
    const auto* pairs = view.rev + 96 * (view.row->type_off + i);
    const unsigned v = pairs[32 * chunk + lane];
    const gfloat* f = view.rec_f + axis * p0;
    const double ref = warp < 3 && !lane ? view.label_f[view.row->label_f_off + out] : 0.0;
    double part = 0;
    if (v != 0xffffffffu) part = double(f[v & 65535]) - double(f[v >> 16]);
    part = sum_32_f64(part);
    if (!lane) s.force[axis][chunk] = part;
    __syncthreads_lm();
    if (warp < 3) {
        const double val = combine4(lane < 3 ? s.force[warp][lane & 3] : 0.0);
        if (!lane) {
            view.force[out] = val;
            ATOM(Q)[out] = float(view.row->loss_f_scale * (val - ref));
        }
    }
}

template<int Rows>
struct alignas(32) SpatialV2A01 {
    fvec4 basis[Rows][16];    // Rows * 256 B
    A01Fvec2 lm[Rows][48];    // Rows * 384 B
    A01Fvec2 hdh[Rows][24];   // Rows * 192 B
    float ab[Rows][16];       // Rows *  64 B
};
static_assert(sizeof(SpatialV2A01<16>) == 14336, "SpatialV2A01<16> 14336B");

union alignas(32) NodeB4A01 {
    SpatialV2A01<16> rad16;
    FitAdj           fit;
    IIPairW7D        factor;
};
static_assert(sizeof(NodeB4A01) == 14336, "NodeB4A01 exact 14336B");

// Zero-32b-SREG bit-exact IEEE-754 f32->f16 RNE (0 _Float16, 0 CVT16, cuts B4 SREG pressure)
DEV unsigned short a01_f32_to_f16_rne(float x) {
    const unsigned u = __builtin_bit_cast(unsigned, x);
    const unsigned sign = (u >> 31) << 15;
    const unsigned exp  = (u << 1) >> 24;
    const unsigned frac = (u << 9) >> 9;
    if (exp >= 143u) {
        return static_cast<unsigned short>(sign | ((exp == 255u && frac) ? (63u << 9) : (31u << 10)));
    }
    if (exp < 113u) {
        const unsigned sub = __builtin_bit_cast(unsigned, __fadd_rn(fabsf(x), 0.5f)) & 2047u;
        return static_cast<unsigned short>(sign | sub);
    }
    return static_cast<unsigned short>(sign | ((((exp - 112u) << 23) + frac + 4095u + ((frac >> 13) & 1u)) >> 13));
}

DEV void a01_put_pack16(A01GlobalWord16* base, int row, int col, unsigned short hi) {
    const int g = row >> 5;
    const int slot = 8 * (32 * (col >> 2) + 4 * (col & 3) + ((row >> 3) & 3)) + 2 * (row & 3) + ((row >> 2) & 1);
    const int compact = 8 * (768 + 16 * (col >> 2)) + (slot & 127);
    const int both = slot + (g == 2 ? 8 * 16 : 0);
    base[g == 1 ? compact : both] = hi;
}

DEV void a01_put_pack32(A01GlobalWord16* base, int row_even4, int col, unsigned short lo, unsigned short hi) {
    const int g = row_even4 >> 5;
    const int slot = 8 * (32 * (col >> 2) + 4 * (col & 3) + ((row_even4 >> 3) & 3)) + 2 * (row_even4 & 3);
    const int compact = 8 * (768 + 16 * (col >> 2)) + (slot & 127);
    const int both = slot + (g == 2 ? 8 * 16 : 0);
    const int idx = (g == 1 ? compact : both);
    *reinterpret_cast<A01GlobalU32*>(base + idx) = static_cast<unsigned int>(lo) | (static_cast<unsigned int>(hi) << 16);
}

DEV int a01_o_fit_owner_inplace(View view, const Adam& a, int bid, int n, FitAdj& s) {
    const int tid = int(threadIdx.x);
    int bad = 0;
    constexpr int stride = 96, atom = FIT_PLANES * 96;
    const Offsets off = view.off;
    const gfloat* fit = ATOM(FIT);
    constexpr int tiles = DPA4C_V7_FIT_TILES, width = 16, cols = 6, lanes = 64, stripes = 4;
    if (bid < tiles) {
        const int l = bid < 5 * cols ? 0 : (bid < 11 * cols ? 1 : 2);
        const int r0 = (bid / cols - (l == 0 ? 0 : (l == 1 ? 5 : 11))) * 16;
        const int c0 = (bid % cols) * width, rows = l ? 96 : 70;
        const int lane = tid % lanes, slice = tid / lanes, r = r0 + lane / 4;
        State old = {};
        const int row = r0 + tid / width, col = c0 + tid % width;
        if (row < rows) old = prefetch(a, off[W0 + l * 2] + 96 * row + col);
        float g[4] = {}, dg[4] = {};
        if (r < rows) {
            const gfloat* x = fit + (X0 + l) * stride + bounded(r, rows);
            const gfloat* dz = fit + (GZ0 + l) * stride + c0 + (lane & 3) * 4;
            #pragma unroll 2
            for (int i = slice; i < n; i += stripes) {
                const fvec4 z = *reinterpret_cast<const gvec4*>(dz + atom * i);
                const fvec4 t = *reinterpret_cast<const gvec4*>(dz + (TGZ0 - GZ0) * stride + atom * i);
                const float y = x[atom * i], dy = x[(DX0 - X0) * stride + atom * i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    g[j] = fmaf(y, t[j], g[j]);
                    dg[j] = fmaf(dy, z[j], dg[j]);
                }
            }
        }
        #pragma unroll 2
        for (int j = 0; j < 4; ++j) s.part[j][tid] = g[j] + dg[j];
        __syncthreads_lm();
        if (row < rows) {
            const int j = tid & 3, k = tid / 4;
            const float v = (s.part[j][k] + s.part[j][k + 64]) + (s.part[j][k + 128] + s.part[j][k + 192]);
            const int dst = off[W0 + l * 2] + row * 96 + col;
            const float val = update_cached<true>(a, old, dst, v, bad);
            // In-place ZERO-ABI pack: FP32 W_l in slot 2*l; [W_l_f16 | W^T_l_f16] in slot 2*l+1!
            gfloat* pack = view.p_dst + 3 * DPA4C_V7_BANK_STRIDE + 2 * l * 96 * 96;
            pack[4 * warp_vector<8>(row / 4, col) + (row & 3)] = val;
            auto* pk16 = reinterpret_cast<A01GlobalWord16*>(pack + 96 * 96);
            const unsigned short h0 = a01_f32_to_f16_rne(val);
            const unsigned short h0_p4 = static_cast<unsigned short>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned int>(h0), 4));
            a01_put_pack16(pk16, row, col, h0);
            if (!(col & 4)) a01_put_pack32(pk16 + 96 * 96, col, row, h0, h0_p4);
        }
    } else {
        const int lane = tid & 31, warp = tid >> 5;
        const int k = (bid - tiles) * 32 + lane;
        int out = 0;
        double v = 0.0;
        if (k < 288) {
            const int l = bounded(k / 96, 3), c = k % 96;
            out = off[BIAS0 + 2 * l] + c;
            for (int i = warp; i < n; i += 8) v += fit[(TGZ0 + l) * stride + i * atom + c];
        } else if (k < 384) {
            const int c = k % 96;
            out = off[HEAD] + c;
            const double ge = ATOM(GE_FIT)[0];
            for (int i = warp; i < n; i += 8)
                v += ge * fit[H2 * stride + atom * i + c] + fit[DH2 * stride + atom * i + c];
        } else if (k == 384) {
            out = off[BIAS3];
            if (!warp) v = static_cast<double>(ATOM(GE_FIT)[0]) * n;
        } else if (k < 425) {
            const int r = bounded(k - 385, 40);
            out = off[WA1] + r;
            for (int i = warp; i < n; i += 8) v += ATOM(PRO)[i * 48 + r];
        }
        State old = {};
        if (!warp && k < 425) old = prefetch(a, out);
        s.dpart[warp / 4][warp & 3][lane] = v;
        __syncthreads_lm();
        if (!warp && k < 425) {
            double x = 0.0, y = 0.0;
            #pragma nounroll
            for (int j = 0; j < 4; ++j) {
                x += s.dpart[0][j][lane];
                y += s.dpart[1][j][lane];
            }
            update_cached<true>(a, old, out, static_cast<float>(x + y), bad);
        }
    }
    return bad;
}

DEV float a01_twin_adjoint16_pf(View view, ivec4 meta, fvec4 e, fvec4 env, int k) {
    const int i = meta.y, j = meta.z, l = 1 + (k >> 2);
    const int base = int(threadIdx.x) & 16;
    float dq = 0.0f;
    if (!(meta.w & SELF_IMAGE) && k < 3) dq = ATOM(Q)[3 * i + k] - ATOM(Q)[3 * j + k];
    const float dx = __shfl_sync(0xffffffffu, dq, base + 0);
    const float dy = __shfl_sync(0xffffffffu, dq, base + 1);
    const float dz = __shfl_sync(0xffffffffu, dq, base + 2);
    const float su = project(e, dx, dy, dz);
    float dk, dp, dk4, dp4;
    const float c  = tangent(l,     e, env, dx, dy, dz, su, dk,  dp);
    const float c4 = tangent(l + 4, e, env, dx, dy, dz, su, dk4, dp4);
    const float c0 = env.x, dk0 = env.y * su, dp0 = env.x * su;

    const gfloat* gri = ATOM(G_RED) + i * 48;
    const gfloat* tgi = ATOM(TG)    + i * 40;
    const gfloat* grj = ATOM(G_RED) + j * 48;
    const gfloat* tgj = ATOM(TG)    + j * 40;
    const float gi   = gri[k],     gi4  = gri[k + 16];
    const float tgi1 = tgi[8 + k], tgi4 = tgi[24 + k];
    const float gj   = grj[k],     gj4  = grj[k + 16];
    const float tgj1 = tgj[8 + k], tgj4 = tgj[24 + k];
    float gi0 = 0.0f, tgi0 = 0.0f, pfi = 0.0f;
    float gj0 = 0.0f, tgj0 = 0.0f, pfj = 0.0f;
    if (k < 8) {
        gi0 = gri[32 + k]; tgi0 = tgi[k]; pfi = view.pf[(meta.w & 15) * DPA4C_V7_PF_STRIDE + k];
        gj0 = grj[32 + k]; tgj0 = tgj[k]; pfj = view.pf[((meta.w >> 4) & 15) * DPA4C_V7_PF_STRIDE + k];
    }
    const float xi = angular_pair(fmaf(c, tgi1, dk * gi), fmaf(c4, tgi4, dk4 * gi4));
    const float yi = angular_pair(dp * gi, dp4 * gi4);
    const float chi = l <= 3 ? -1.0f : 1.0f;
    const float xj = angular_pair(fmaf(chi * c, tgj1, (chi * dk) * gj), fmaf(c4, tgj4, dk4 * gj4));
    const float yj = angular_pair((chi * dp) * gj, dp4 * gj4);
    float a = 0.0f, d = 0.0f;
    if (k < 8) {
        const float x0i = fmaf(c0, tgi0, dk0 * gi0), y0i = dp0 * gi0;
        const float ai = pfi * (k < 4 ? xi + x0i : x0i);
        const float di = pfi * (k < 4 ? yi + y0i : y0i);
        const float x0j = fmaf(c0, tgj0, dk0 * gj0), y0j = dp0 * gj0;
        const float aj = pfj * (k < 4 ? xj + x0j : x0j);
        const float dj = pfj * (k < 4 ? yj + y0j : y0j);
        const bool twin = (meta.w & CERTIFIED) != 0;
        a = twin ? (ai + aj) : ai;
        d = twin ? (di + dj) : di;
    }
    const float deriv = __shfl_sync(0xffffffffu, d, base + (k & 7));
    return k < 8 ? a : deriv;
}

DEV void a01_rad16_direct(View view, int tile, SpatialV2A01<16>& s) {
    const int tid = int(threadIdx.x), k = tid & 15, row = tid >> 4, r0 = tid >> 4;
    const int r = tile * 16 + row;
    const bool live = r < view.row->work_count;
    const int work = view.row->work_base + (live ? r : 0);
    const ivec4 meta = reinterpret_cast<const gint4*>(view.metadata)[work];
    const fvec4 e    = reinterpret_cast<const gvec4*>(view.direction)[work];
    const fvec4 env  = reinterpret_cast<const gvec4*>(view.environment)[work];
    const gfloat* tape = view.rad_tape + meta.x * LeadTape;
    const gfloat* w = view.p_src;

    s.basis[row][k] = live ? *reinterpret_cast<const gvec4*>(tape + 4 * k) : fvec4{};
    const float adj = a01_twin_adjoint16_pf(view, meta, e, env, k);
    s.ab[row][k] = live ? adj : 0.0f;
    __syncwarp(0xffffffffu);

    const auto* ab4 = reinterpret_cast<const fvec4*>(s.ab[row]);
    const fvec4 al0 = ab4[0], al1 = ab4[1], ad0 = ab4[2], ad1 = ab4[3];
    const auto* rw0 = reinterpret_cast<const gvec4*>(w + view.off[RW1] + 8 * k);
    const fvec4 w00 = rw0[0], w01 = rw0[1];
    const fvec4 pre0 = live ? reinterpret_cast<const gvec4*>(tape + LeadPre)[k] : fvec4{};
    const float sig0 = live ? tape[LeadSig + k] : 0.0f;
    fvec4 w10 = {}, w11 = {}, pre1 = {};
    float sig1 = 0.0f;
    if (k < 8) {
        const int hg1 = k + 16;
        const auto* rw1 = reinterpret_cast<const gvec4*>(w + view.off[RW1] + 8 * hg1);
        w10 = rw1[0]; w11 = rw1[1];
        if (live) {
            pre1 = reinterpret_cast<const gvec4*>(tape + LeadPre)[hg1];
            sig1 = tape[LeadSig + hg1];
        }
    }
    {
        float l = fmaf(w00.w, al0.w, fmaf(w00.z, al0.z, fmaf(w00.y, al0.y, w00.x * al0.x)));
        float d = fmaf(w00.w, ad0.w, fmaf(w00.z, ad0.z, fmaf(w00.y, ad0.y, w00.x * ad0.x)));
        l = fmaf(w01.w, al1.w, fmaf(w01.z, al1.z, fmaf(w01.y, al1.y, fmaf(w01.x, al1.x, l))));
        d = fmaf(w01.w, ad1.w, fmaf(w01.z, ad1.z, fmaf(w01.y, ad1.y, fmaf(w01.x, ad1.x, d))));
        const float x = pre0.x, v = pre0.y, da = pre0.z, dv = pre0.w;
        const float f = x * sig0, oms = 1.0f - sig0, d1 = sig0 * fmaf(x, oms, 1.0f);
        const float d2 = sig0 * oms * fmaf(x, fmaf(-2.0f, sig0, 1.0f), 2.0f);
        const float d1v = d1 * v;
        s.lm[row][k]      = A01Fvec2{l * d1v + d * fmaf(d2 * da, v, d1 * dv), d * d1v};
        s.lm[row][24 + k] = A01Fvec2{l * f   + d * (d1 * da),                 d * f};
        s.hdh[row][k]     = A01Fvec2{f * v,                                   fmaf(d1 * da, v, f * dv)};
    }
    if (k < 8) {
        const int hg1 = k + 16;
        float l = fmaf(w10.w, al0.w, fmaf(w10.z, al0.z, fmaf(w10.y, al0.y, w10.x * al0.x)));
        float d = fmaf(w10.w, ad0.w, fmaf(w10.z, ad0.z, fmaf(w10.y, ad0.y, w10.x * ad0.x)));
        l = fmaf(w11.w, al1.w, fmaf(w11.z, al1.z, fmaf(w11.y, al1.y, fmaf(w11.x, al1.x, l))));
        d = fmaf(w11.w, ad1.w, fmaf(w11.z, ad1.z, fmaf(w11.y, ad1.y, fmaf(w11.x, ad1.x, d))));
        const float x = pre1.x, v = pre1.y, da = pre1.z, dv = pre1.w;
        const float f = x * sig1, oms = 1.0f - sig1, d1 = sig1 * fmaf(x, oms, 1.0f);
        const float d2 = sig1 * oms * fmaf(x, fmaf(-2.0f, sig1, 1.0f), 2.0f);
        const float d1v = d1 * v;
        s.lm[row][hg1]      = A01Fvec2{l * d1v + d * fmaf(d2 * da, v, d1 * dv), d * d1v};
        s.lm[row][24 + hg1] = A01Fvec2{l * f   + d * (d1 * da),                 d * f};
        s.hdh[row][hg1]     = A01Fvec2{f * v,                                   fmaf(d1 * da, v, f * dv)};
    }
    __syncthreads_lm();

    // Preload RW0 weights BEFORE P3 16-step LDS FMA loop to hide 100% of RW0 L2 latency!
    const float om0 = w[view.off[RW0] + r0 * 48 + k +  0];
    const float om1 = w[view.off[RW0] + r0 * 48 + k + 16];
    const float om2 = w[view.off[RW0] + r0 * 48 + k + 32];

    float gw[3] = {}, df[3] = {};
    #pragma unroll 4
    for (int t = 0; t < 16; ++t) {
        const fvec4 bs = s.basis[t][r0];
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const A01Fvec2 lm = s.lm[t][k + 16 * u];
            gw[u] = fmaf(bs.y, lm.y, fmaf(bs.x, lm.x, gw[u]));
            df[u] = fmaf(bs.w, lm.y, fmaf(bs.z, lm.x, df[u]));
        }
    }
    gfloat* prad_row = view.prad + tile * DPA4C_V7_PRAD_STRIDE;
    prad_row[16 + r0 * 48 + k +  0] = gw[0];
    prad_row[16 + r0 * 48 + k + 16] = gw[1];
    prad_row[16 + r0 * 48 + k + 32] = gw[2];
    float omega = fmaf(om2, df[2], fmaf(om1, df[1], om0 * df[0]));
    #pragma unroll
    for (int m = 8; m; m >>= 1) omega += __shfl_xor_sync(0xffffffffu, omega, m);
    if (!k) prad_row[r0] = omega;

    if (tid < 192) {
        const int h = bounded(tid >> 3, 24), c = tid & 7;
        float val = 0.0f, der = 0.0f;
        #pragma unroll 4
        for (int t = 0; t < 16; ++t) {
            const A01Fvec2 hh = s.hdh[t][h];
            val = fmaf(hh.x, s.ab[t][c],     val);
            der = fmaf(hh.y, s.ab[t][8 + c], der);
        }
        prad_row[784 + tid] = val + der;
    }
}

DEV void a01_lead_radial5_t16(View view, float (&sums)[16][36], int& bad, int owner_id) {
    constexpr int Stripes = 64, Columns = 16;
    const int tid = int(threadIdx.x), h = tid >> 2, v = tid & 3;
    const int x0 = owner_id * Columns, col = x0 + 4 * v;
    const int warp = tid >> 5, lane = tid & 31;
    const int dest_col = 8 * warp + (lane & 7);
    const int dst = view.off[FREQ] + bounded(x0 + dest_col, DPA4C_V7_NRAD);
    const bool owner = warp < 2 && lane < 8 && x0 + dest_col < DPA4C_V7_NRAD;
    State old = {};
    if (owner) old = prefetch(optimizer(view, 0), dst);
    const int tiles = (view.row->work_count + 15) >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (col < DPA4C_V7_NRAD) {
        const auto* rows = reinterpret_cast<const gvec4*>(view.prad + bounded(col, DPA4C_V7_NRAD));
        constexpr int qstride = DPA4C_V7_PRAD_STRIDE / 4;
        // 1-burst zero-loop <=5-tile issue covering N72 (156) & N108 (258) in 1 L2 wave (+ general tail for >256)!
        const fvec4 q0 = (h < tiles) ? rows[h * qstride] : fvec4{};
        const fvec4 q1 = (h + Stripes < tiles) ? rows[(h + Stripes) * qstride] : fvec4{};
        const fvec4 q2 = (h + 2 * Stripes < tiles) ? rows[(h + 2 * Stripes) * qstride] : fvec4{};
        const fvec4 q3 = (h + 3 * Stripes < tiles) ? rows[(h + 3 * Stripes) * qstride] : fvec4{};
        a0 = (q0.x + q1.x) + (q2.x + q3.x);
        a1 = (q0.y + q1.y) + (q2.y + q3.y);
        a2 = (q0.z + q1.z) + (q2.z + q3.z);
        a3 = (q0.w + q1.w) + (q2.w + q3.w);
        if (__builtin_expect(tiles > 4 * Stripes, 0)) {
            #pragma nounroll
            for (int r = h + 4 * Stripes; r < tiles; r += Stripes) {
                const fvec4 q = rows[r * qstride];
                a0 += q.x; a1 += q.y; a2 += q.z; a3 += q.w;
            }
        }
    }
    #pragma unroll
    for (int mask = 4; mask <= 16; mask *= 2) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, mask);
        a1 += __shfl_xor_sync(0xffffffffu, a1, mask);
        a2 += __shfl_xor_sync(0xffffffffu, a2, mask);
        a3 += __shfl_xor_sync(0xffffffffu, a3, mask);
    }
    if (!(h & 7)) {
        const int row = h >> 3;
        sums[row][4 * v] = a0;
        sums[row][4 * v + 1] = a1;
        sums[row][4 * v + 2] = a2;
        sums[row][4 * v + 3] = a3;
    }
    __syncthreads_lm();
    if (warp < 2) {
        const float grad = fanout_sum<true>(sums, dest_col & 15, lane >> 3);
        if (owner) update_radial<true, true>(optimizer(view, 0), old, dst, unsigned(x0 + dest_col), grad, bad);
    }
}

extern "C" __global__ __launch_bounds__(256) void dpa4c_v7_b4_a01_lead_prod(ARGS(B4T)) {
    BIND(B4T); (void)p0; (void)p1; (void)p2; (void)p3; (void)p4; (void)p5;
    if (view.row->bad) return;
    bind_bank(view, view.row->bank);
    constexpr int first = DPA4C_V7_PF_FIRST, np = 9;
    alignas(32) __shared__ NodeB4A01 s;
    alignas(16) __shared__ int status_work[8];
    const int b = int(blockIdx.x), n = view.row->n_real;
    if (b < first) {
        const int bad = a01_o_fit_owner_inplace(view, optimizer(view, 0), b, n, s.fit);
        publish(view, b, bad, status_work);
    } else if (b < first + np) {
        ii_pair_w7d<3>(view, b - first, s.factor);
    } else {
        const int tile = b - first - np;
        if (tile * 16 < view.row->work_count)
            a01_rad16_direct(view, tile, s.rad16);
    }
}

extern "C" __global__ __launch_bounds__(256) void dpa4c_v7_b5_a01_lead_prod(ARGS(B5)) {
    BIND(B5); (void)p0; (void)p1; (void)p2; (void)p3; (void)p4;
    bind_bank(view, view.row->bank);
    alignas(16) __shared__ Fast5<false> scratch;
    constexpr int T = 3, pw0 = 61, pw1 = pw0 + 6, te = pw1 + 3;
    constexpr int inactive = te + 2 * T, commit = inactive + DPA4C_V7_B5_INACTIVE(T);
    const int bid = (int(blockIdx.x) + pw0) % (commit + 1);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    if (view.row->bad) {
        if (bid == commit && !tid) view.step[0] = view.row->raw_step + 1;
        return;
    }
    if (bid == commit) {
        if (!warp) {
            int fault = 0;
            for (int k = lane; k < DPA4C_V7_PF_FIRST; k += 32) fault |= view.status[k];
            report_bad5(view, fault, lane);
            if (!lane) advance5(view);
        }
        return;
    }
    const Offsets off = view.off;
    int bad_f = 0, out = 0;
    float gval = 0.0f;
    bool active = false;
    State old = {};
    if (bid < pw0) {
        a01_lead_radial5_t16(view, scratch.sums, bad_f, bid);
    } else if (bid >= te && bid < inactive) {
        if (warp < 4) {
            const int t = bounded((bid - te) >> 1, T);
            const int c = 4 * ((bid - te) & 1) + warp;
            out = off[TE] + 8 * view.type_ids[t] + c;
            if (!lane) old = prefetch(optimizer(view, 0), out);
            const gfloat* w = view.p_src + off[PW0] + c * 96;
            const gfloat* stage = view.pf_stage + 16;
            const gdouble* beta = view.te_center + A_PF_BETA;
            const int p0 = 3 * t, p1 = p0 + 1, p2 = p0 + 2;
            const int q0 = t,     q1 = 3 + t,  q2 = 6 + t;
            // Parallel lane 0..3 FP64 beta load + exact shfl_xor_f64 reduction (1 L2 round vs 7 serial!)
            double b_acc = 0.0;
            if (lane == 0) {
                b_acc = view.te_center[t * 8 + c];
            } else if (lane < 4) {
                const int other = lane - 1;
                b_acc = beta[(3 * t + other) * 8 + c] + beta[(other * 3 + t) * 8 + c];
            }
            b_acc += shfl_xor_f64(b_acc, 2);
            b_acc += shfl_xor_f64(b_acc, 1);
            float part = !lane ? static_cast<float>(b_acc) : 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 3; ++blk) {
                const int h = blk * 32 + lane;
                const float w0 = w[h], w1 = w[8 * 96 + h];
                const float sp = (stage[p0 * DPA4C_V7_STAGE_STRIDE + h] + stage[p1 * DPA4C_V7_STAGE_STRIDE + h])
                               + stage[p2 * DPA4C_V7_STAGE_STRIDE + h];
                const float sq = (stage[q0 * DPA4C_V7_STAGE_STRIDE + h] + stage[q1 * DPA4C_V7_STAGE_STRIDE + h])
                               + stage[q2 * DPA4C_V7_STAGE_STRIDE + h];
                part = fmaf(sp, w0, fmaf(sq, w1, part));
            }
            part = sum_32(part);
            active = !lane;
            gval = part;
        }
    } else if (bid < pw1) {
        active = true;
        const int x = (bid - pw0) * 256 + tid;
        out = off[PW0] + x;
        old = prefetch(optimizer(view, 0), out);
        const int k = (x * 683) >> 16, h = x - k * 96;
        const gfloat* emb = view.p_src + off[TE] + (k & 7);
        const gfloat* stage = view.pf_stage + 16 + h;
        const int row_s = (k < 8) ? (3 * DPA4C_V7_STAGE_STRIDE) : DPA4C_V7_STAGE_STRIDE;
        const int col_s = (k < 8) ? DPA4C_V7_STAGE_STRIDE : (3 * DPA4C_V7_STAGE_STRIDE);
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            const float e = emb[8 * view.type_ids[a]];
            const gfloat* sr = stage + a * row_s;
            const float ssum = (sr[0] + sr[col_s]) + sr[2 * col_s];
            gval = fmaf(e, ssum, gval);
        }
    } else if (bid < te) {
        active = true;
        const int x = (bid - pw1) * 256 + tid;
        out = off[PW1] + x;
        old = prefetch(optimizer(view, 0), out);
        #pragma unroll
        for (int p = 0; p < T * T; ++p)
            gval = fmaf(view.pf[p * DPA4C_V7_PF_STRIDE + HIDDEN + (x >> 4)],
                        view.pf_stage[p * DPA4C_V7_STAGE_STRIDE + (x & 15)], gval);
    } else {
        const Adam opt = optimizer(view, 0);
        constexpr int stride = DPA4C_V7_B5_INACTIVE(T) * 32;
        #pragma nounroll
        for (int row = (bid - inactive) * 32 + (tid >> 3); row < p5; row += stride) {
            bool live = true;
            #pragma unroll
            for (int t = 0; t < T; ++t) live &= (row != view.type_ids[t]);
            if (live) {
                const int dst = off[TE] + 8 * row + (tid & 7);
                const State st_o = prefetch(opt, dst);
                if (st_o.m == 0.0f && st_o.v == 0.0f) {
                    bad_f |= !__builtin_isfinite(st_o.p);
                    opt.dp[dst] = st_o.p;
                    opt.dm[dst] = 0.0f;
                    opt.dv[dst] = 0.0f;
                } else {
                    update_cached<true>(opt, st_o, dst, 0.0f, bad_f);
                }
            }
        }
    }
    if (active) update_cached<true>(optimizer(view, 0), old, out, gval, bad_f);
    report_bad5(view, bad_f, lane);
}
#endif

#if V7_LEAD_ONLY == 15
constexpr int A01_FP32_MAT = 96 * 96 / 4; // 2,304 gvec4s = 9,216 floats
constexpr int A01_FMMA_MAT = 96 * 96 / 8; // 1,152 gvec4s = 4,608 floats = 9,216 uint16_t
static_assert(A01_FP32_MAT == 2 * A01_FMMA_MAT, "W_f16 + W^T_f16 fits in W^T_fp32 slot");

using A01HalfWord = unsigned short __attribute__((may_alias));
using A01Feeder = int __attribute__((ext_vector_type(4)));
using A01I8 = int __attribute__((ext_vector_type(8)));
using A01F8 = float __attribute__((ext_vector_type(8)));

DEV void a01_feed_f16(float* dst, int col, float value) {
    const int slot = 8 * (col >> 3) + 2 * (col & 3) + ((col >> 2) & 1);
    const _Float16 hv = static_cast<_Float16>(value);
    reinterpret_cast<A01HalfWord*>(dst)[slot] = __builtin_bit_cast(unsigned short, hv);
}

struct A01FMMA16Panel {
    fvec4 v0, v1;
    template<bool Fold16>
    DEV void load(const gvec4* weight) {
        const int t = int(threadIdx.x);
        const int c = (t >> 5) * 16 + (t & 15);
        if constexpr (Fold16) {
            v0 = (t & 16) ? fvec4{} : weight[t];
        } else {
            v0 = weight[t];
        }
        v1 = (t & 16) ? fvec4{} : weight[768 + c];
    }
    DEV float apply(const float* x, int lane) const {
        const auto* vec = reinterpret_cast<const A01Feeder*>(x);
        const A01Feeder lo = vec[(lane & 3) + 4 * (lane >> 4)], hi = vec[(lane & 3) + 8];
        const A01Feeder left = __builtin_bit_cast(A01Feeder, v0);
        const A01Feeder right = __builtin_bit_cast(A01Feeder, v1);
        A01F8 d = {}, z = {};
        const A01I8 a = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const A01I8 b = {left.x, left.y, left.z, left.w, right.x, right.y, right.z, right.w};
        __musa_fmma_m16n16k32_mma(reinterpret_cast<int*>(&d), reinterpret_cast<const int*>(&a),
                                   reinterpret_cast<const int*>(&b), reinterpret_cast<const int*>(&z),
                                   0, 0, 0, 0, 1, 1);
        return (d[0] + d[3]) + __shfl_xor_sync(0xffffffffu, d[4], 4);
    }
};

DEV const gvec4* a01_w_fp32(const gvec4* packed, int l) { return packed + (2 * l) * A01_FP32_MAT; }
DEV const gvec4* a01_wt_f16(const gvec4* packed, int l) { return packed + (2 * l + 1) * A01_FP32_MAT + A01_FMMA_MAT; }

DEV void a01_panel_load_w0_fp32(Panel& panel, const gvec4* weight, int slice, int col) {
    panel.next_v[0] = weight[warp_vector<8>(slice, col)];
    panel.next_v[1] = weight[warp_vector<8>(8 + slice, col)];
    if (slice < 2) panel.next_v[2] = weight[warp_vector<8>(16 + slice, col)];
}

DEV float a01_shfl_reduce_col(float r) {
    r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 16);
    return r;
}

DEV float a01_gemv_w0_fp32(const float* x, int slice, int col, float bias,
                           Panel& panel, const gvec4* next) {
    float a = (slice == 0) ? bias : 0.0f, b = 0.0f;
    a = k4(x, slice, panel.next_v[0], a);
    b = k4(x, 8 + slice, panel.next_v[1], b);
    if (slice < 2) a = k4(x, 16 + slice, panel.next_v[2], a);
    panel.load<8>(next, slice, col);
    return a01_shfl_reduce_col(a + b);
}

DEV void a01_lead_octet_force_fself_det(View view, int i, const gint32* rec, int plane,
                                        const float* gred, const float* pkt, float* self_buf) {
    constexpr float F_SCALE = 262144.0f; // 2^18: +-8192 eV/A range, 1.9e-6 eV/A LSB, bit-exact associative!
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int edge = tid >> 3, h = tid & 7, base = tid & 24;
    const int lo = rec[7];
    const int degree = (rec[3] >> 16) & 255;
    const bool live = (edge & ~3) < degree;
    const int slot = edge < degree ? edge : 0;
    const int e = rec[8] + slot;
    fvec4 u = {}, env = {};
    float jv = 0.0f, jd = 0.0f;
    if (live) {
        u = reinterpret_cast<const gvec4*>(view.ev_f)[lo + slot];
        const int jidx = ((h >> 2) * plane + e) * 4 + (h & 3);
        jv = view.jet[jidx];
        jd = view.jet[jidx + 8 * plane];
        env = reinterpret_cast<const gvec4*>(view.env_edge)[lo + slot];
    }
    __syncthreads_lm();
    float self_fa = 0.0f;
    if (live) {
        const unsigned meta = metadata(u);
        const float* pair = pkt + 16 * ((meta >> 8) & 3);
        const float r = fmaf(pair[h], jv, pair[8 + h]), dr = pair[h] * jd;
        const float p0 = sum_8(gred[32 + h] * r), q0 = sum_8(gred[32 + h] * dr);
        const float p = octet_dot(gred + 4 * h, r, base), q = octet_dot(gred + 4 * h, dr, base);
        float unused = 0.0f;
        const float b = angular(h + 1, u, 0, 0, 0, unused);
        const float k = env.w - (h < 3 ? env.z : 2.0f * env.z);
        const float radial = sum_8(b * fmaf(k, p, (env.x * env.x) * q));
        const float sp = SQ3 * p;
        const float ax = __shfl_sync(0xffffffffu, (h == 7 ? -sp : sp) * u.y, base + (h == 0 ? 3 : h == 1 ? 7 : 4));
        const float bx = __shfl_sync(0xffffffffu, (h == 5 ? -p : sp) * u.x, base + (h == 0 ? 5 : h == 1 ? 3 : 6));
        const float cx = __shfl_sync(0xffffffffu, h == 5 ? (-p) * u.y : sp * u.z, base + (h == 0 ? 6 : h == 1 ? 5 : 0));
        const float ex = __shfl_sync(0xffffffffu, h == 7 ? sp * u.x : h == 5 ? (2.0f * p) * u.z : sp * u.z, base + (h == 0 ? 7 : h == 1 ? 4 : 5));
        const float scalar = __shfl_sync(0xffffffffu, p0, base);
        const float slope = __shfl_sync(0xffffffffu, q0, base);
        const float rad = __shfl_sync(0xffffffffu, radial, base);
        if (h < 3 && edge < degree) {
            const int j = int(meta & 255);
            if (j != i) {
                const float t = !h ? ((p + ax) + (bx + (cx + ex)))
                              : h == 1 ? ((p + bx) + ((ex + cx) + ax))
                                       : (p + ((ax + ex) + bx));
                const float axis = !h ? u.x : h == 1 ? u.y : u.z;
                const float fa = force_component(axis, t, env, scalar, slope, rad, gred[40], gred[41]);
                self_fa = fa;
                const int bin = (i + warp) & 3;
                const unsigned qneg = static_cast<unsigned>(static_cast<int>(rintf(-fa * F_SCALE)));
                atomicAdd(reinterpret_cast<unsigned*>(reinterpret_cast<uintptr_t>(view.rec_f + 480 + bin * 480 + 3 * j + h)), qneg);
            }
        }
    }
    self_fa += __shfl_xor_sync(0xffffffffu, self_fa, 8);
    self_fa += __shfl_xor_sync(0xffffffffu, self_fa, 16);
    if (lane < 3) self_buf[3 * warp + lane] = self_fa;
    __syncthreads_lm();
    if (warp < 3) {
        float val = lane < 24 ? self_buf[3 * lane + warp] : 0.0f;
        val = sum_32(val);
        if (!lane) view.rec_f[3 * i + warp] = val;
    }
}

DEV void a01_fitting_pair_b1(View view, int i, int ti, Fit& s, RoF1Persist& rp, RoWork& work,
                             const float* scale, Panel& panel, float root) {
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int c = 4 * warp + (lane & 3), slice = lane >> 2;
    const gfloat* w = view.p_src;
    const auto* packed = reinterpret_cast<const gvec4*>(w + 3 * DPA4C_V7_BANK_STRIDE);
    auto* planes = ATOM(FIT) + i * FIT_PLANES * 96;
    if (tid < 70) planes[X0 * 96 + tid] = s.io[fit_idx(tid)];

    float z = 0.0f, p = 0.0f, g = root, h = 0.0f, aux = 0.0f, a = 0.0f, carry = 0.0f;
    A01FMMA16Panel p_cur, p_nxt;

    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        const auto* m = a01_w_fp32(packed, l);
        const float bias = w[view.off[BIAS0 + 2 * l] + c];
        float sum;
        if (l == 0) {
            sum = a01_gemv_w0_fp32(s.io, slice, c, bias, panel, a01_w_fp32(packed, 1));
        } else if (l == 1) {
            sum = gemv<8, 24, true>(s.layer[0], m, slice, c, bias, panel, a01_w_fp32(packed, 2));
        } else {
            sum = gemv<8, 24, true, true>(s.layer[1], m, slice, c, bias, panel, nullptr);
            p_cur.load<false>(a01_wt_f16(packed, 2)); // W2^T
            p_nxt.load<false>(a01_wt_f16(packed, 1)); // W1^T (2-ahead!)
        }
        const float v = __shfl_sync(0xffffffffu, sum, lane & 3);
        float y = 0.0f;
        if (slice == l) {
            float slope, second;
            silu_d012(v, y, slope, second);
            if (l) y += carry;
            z = slope; aux = second;
            if (l != 2) s.layer[l][fit_idx(c)] = y;
            h = y;
        }
        carry = __shfl_sync(0xffffffffu, y, 4 * l + (lane & 3));
        if (l != 2) __syncthreads_lm();
    }
    {
        #pragma clang fp contract(off)
        double energy = slice == 0 ? double(carry) * root : 0.0;
        energy += 0.0;
        energy += shfl_xor_f64(energy, 2);
        energy += shfl_xor_f64(energy, 1);
        if (lane == 0) s.head[warp] = energy;
    }

    #pragma unroll
    for (int l = 2; l >= 0; --l) {
        float* dz = s.layer[(l + 1) % 3];
        const float adj = __shfl_sync(0xffffffffu, g, lane & 3);
        float a_l = 0.0f;
        if (slice == l) {
            a = adj * z;
            p = adj * aux;
            a_l = a;
        }
        const float a_s0 = __shfl_sync(0xffffffffu, a_l, 4 * l + (lane & 3));
        if (slice == 0) a01_feed_f16(dz, c, a_s0);
        __syncthreads_lm();
        if (l == 2) {
            g += p_cur.apply(dz, lane);
            if (warp < 18) p_cur.load<false>(a01_wt_f16(packed, 0)); // W0^T (2-ahead!)
        } else if (l == 1) {
            g += p_nxt.apply(dz, lane);
        } else if (4 * warp < 70) {
            const float gx = p_cur.apply(dz, lane);
            if (!slice && c < 70) {
                ATOM(G_DESC)[i * 70 + c] = gx;
                const float x = gx * scale[c];
                if (c < 64) work.g[c] = x;
            }
        } else if (warp == 18) {
            energy_head<8>(view, s, i, ti);
        } else {
            const unsigned rk = unsigned(tid - 608);
            if (rk < static_cast<unsigned>(W26_G06_RP_VEC4S))
                w26_g06_rp_slot(view, i)[rk] = reinterpret_cast<const fvec4*>(&rp)[rk];
        }
    }
    if (slice < 3) {
        planes[(H0 + slice) * 96 + c] = h;
        planes[(GZ0 + slice) * 96 + c] = a;
        reinterpret_cast<GlobalFitPair*>(planes + 96 * Z0)[12 * warp + lane] = FitPair{z, p};
    }
    __syncthreads_lm();
}

extern "C" __global__ __launch_bounds__(768) void dpa4c_v7_b1_a01_lead_prod(ARGS(B1LEAD)) {
    BIND(B1LEAD); (void)p0; (void)p1; (void)p3; (void)p4;
    bind_bank(view, view.row->bank);
    const int i = int(blockIdx.x);
    if (i >= view.row->n_real) return;
    view.rec += 40 * (view.row->type_off + i);

    alignas(16) __shared__ Fit fit;
    alignas(16) __shared__ Primal m;
    alignas(16) __shared__ Alignment a;
    alignas(16) __shared__ RoF1Persist rp;
    alignas(16) __shared__ RoWork work;
    alignas(16) __shared__ float pkt[80];
    alignas(16) __shared__ float scales[160];
    alignas(16) __shared__ float tmp[320 * 3];

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int ti = view.rec[3] >> 24;
    const unsigned k1 = unsigned(tid) - 448u, k2 = unsigned(tid) - 544u, k3 = unsigned(tid) - 640u;
    if (k1 < 70u) scales[k1] = view.invs[k1];
    if (k2 < 70u) scales[80 + k2] = view.mean[k2];
    if (k3 < 8u) scales[152 + k3] = view.p_src[view.off[TE] + 8 * view.type_ids[ti] + k3];
    load_alignment(view, view.p_src, a, tid);
    const unsigned word = unsigned(tid) - 32u;
    if (word < 48u) pkt[word] = pair_word(view, 48 * ti + int(word));
    else if (word < 75u) pkt[word] = __builtin_bit_cast(float, view.rec[11 + int(word - 48u)]);
    else if (word < 77u) pkt[word] = __builtin_bit_cast(float, view.rec[9 + int(word - 75u)]);
    {
        const int t = warp >> 3;
        const int edge = view.rec[t];
        edge_moments(view, p2, view.rec[4 + t], edge & 65535, edge >> 16, tmp);
    }
    __syncthreads_lm();
    const int idx = moment_index(tid);
    if (idx < 40) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) m.sums[j][idx] = gather_eight(tmp, j, idx);
        normalize_b1<16>(idx, 3, 0, m, pkt, pkt + 48, pkt + 75);
    }
    __syncwarp(0xffffffffu);
    readout_pre_lw<false>(warp, lane, m.m, nullptr, nullptr, scales + 80, scales, scales + 152, pkt + 75, a, rp, fit.io);
    __syncthreads_lm();
    const unsigned storez = unsigned(tid) - 96u;
    if (storez < 120u) ATOM(Z)[i * 120 + int(storez)] = m.sums[storez / 40u][storez % 40u];
    readout_post_lw<false>(warp, lane, scales + 80, scales, rp, work, fit.io);
    if (tid >= 256 && tid < 296) ATOM(MOM)[i * 40 + tid - 256] = m.m[tid - 256];
    Panel panel;
    const int c = 4 * warp + (lane & 3), slice = lane >> 2;
    const auto* packed = reinterpret_cast<const gvec4*>(view.p_src + 3 * DPA4C_V7_BANK_STRIDE);
    a01_panel_load_w0_fp32(panel, a01_w_fp32(packed, 0), slice, c);
    const float head = view.p_src[view.off[HEAD] + c];
    __syncthreads_lm();
    a01_fitting_pair_b1(view, i, ti, fit, rp, work, scales, panel, head);
    gfloat* gr = ATOM(G_RED) + 48 * i;
    const float inv0 = warp == 9 ? 1.0f / pkt[75] : 0.0f;
    reverse_phase_a_lw<false>(warp, lane, rp, work, fit.rev, fit.cart, m.m, nullptr, inv0, gr, m.gred);
    __syncthreads_lm();
    if (warp == 23)
        reverse_primal_lw(lane, a, work, fit.rev, fit.cart, m.m, 1.0f / pkt[76], gr, m.gred);
    a01_lead_octet_force_fself_det(view, i, view.rec, p2, m.gred, pkt, &m.sums[0][0]);
}
#endif

#if V7_LEAD_ONLY == 16
constexpr int A01_FP32_MAT = 96 * 96 / 4; // 2,304 gvec4s = 9,216 floats
constexpr int A01_FMMA_MAT = 96 * 96 / 8; // 1,152 gvec4s = 4,608 floats = 9,216 uint16_t
static_assert(A01_FP32_MAT == 2 * A01_FMMA_MAT, "W_f16 + W^T_f16 fits in W^T_fp32 slot");

using A01HalfWord = unsigned short __attribute__((may_alias));
using A01Feeder = int __attribute__((ext_vector_type(4)));
using A01I8 = int __attribute__((ext_vector_type(8)));
using A01F8 = float __attribute__((ext_vector_type(8)));

DEV void a01_feed_f16(float* dst, int col, float value) {
    const int slot = 8 * (col >> 3) + 2 * (col & 3) + ((col >> 2) & 1);
    const _Float16 hv = static_cast<_Float16>(value);
    reinterpret_cast<A01HalfWord*>(dst)[slot] = __builtin_bit_cast(unsigned short, hv);
}

struct A01FMMA16Panel {
    fvec4 v0, v1;
    template<bool Fold16>
    DEV void load(const gvec4* weight) {
        const int t = int(threadIdx.x);
        const int c = (t >> 5) * 16 + (t & 15);
        if constexpr (Fold16) {
            v0 = (t & 16) ? fvec4{} : weight[t];
        } else {
            v0 = weight[t];
        }
        v1 = (t & 16) ? fvec4{} : weight[768 + c];
    }
    DEV float apply(const float* x, int lane) const {
        const auto* vec = reinterpret_cast<const A01Feeder*>(x);
        const A01Feeder lo = vec[(lane & 3) + 4 * (lane >> 4)], hi = vec[(lane & 3) + 8];
        const A01Feeder left = __builtin_bit_cast(A01Feeder, v0);
        const A01Feeder right = __builtin_bit_cast(A01Feeder, v1);
        A01F8 d = {}, z = {};
        const A01I8 a = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const A01I8 b = {left.x, left.y, left.z, left.w, right.x, right.y, right.z, right.w};
        __musa_fmma_m16n16k32_mma(reinterpret_cast<int*>(&d), reinterpret_cast<const int*>(&a),
                                   reinterpret_cast<const int*>(&b), reinterpret_cast<const int*>(&z),
                                   0, 0, 0, 0, 1, 1);
        return (d[0] + d[3]) + __shfl_xor_sync(0xffffffffu, d[4], 4);
    }
};

DEV const gvec4* a01_w_f16(const gvec4* packed, int l)  { return packed + (2 * l + 1) * A01_FP32_MAT; }
DEV const gvec4* a01_wt_f16(const gvec4* packed, int l) { return packed + (2 * l + 1) * A01_FP32_MAT + A01_FMMA_MAT; }

DEV Sym a01_lead_stf5(float p0, float p1, float p2, float p3, float p4) {
    const float z = p2 * Inv6;
    return {fmaf(p4, Inv2, -z), fmaf(-p4, Inv2, -z), 2.0f * z,
            p0 * Inv2, p1 * Inv2, p3 * Inv2};
}

DEV float a01_b3_norm_dm_dd(int idx, const Moments& m, const float* pf, float inv_d, float dd) {
    const int l = harmonic(idx), c = channel(idx);
    float v = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float* pair = pf + j * 16;
        v = fmaf(pair[c], m.sums[j][idx], fmaf(pair[8 + c], m.sums[j][40 + l], v));
    }
    return fmaf(-m.m[idx], dd, v) * inv_d;
}

DEV void a01_emit_dx(float* io, gfloat* dx_plane, int slot, float val) {
    a01_feed_f16(io, slot, val);
    if (slot < 70) dx_plane[slot] = val;
}

// 7-Warp 0-Bar Mixed RO (hoisted dd1, reg-broadcast rp.v/rp.t2, 0 __syncwarp, Vec3::e[3][2] safe!)
DEV void a01_b3_readout_0bar_f16(int warp, int lane, const float* pf, float inv0, float inv1,
                                 const gfloat* invs, Moments& m, const Alignment& a,
                                 RoF3Persist& rp, RoWork& w, float* out, gfloat* dx_plane) {
    constexpr float sqrt2 = 1.4142135623730951f;
    const float dd1 = ((m.sums[0][50] + m.sums[1][50]) + m.sums[2][50]) * (0.5f * inv1);

    if (warp < 2) {
        const int k = warp;
        const int idx = 8 + lane;
        const float dm_ang = a01_b3_norm_dm_dd(idx, m, pf, inv1, dd1);
        if (warp == 0) {
            m.dm[idx] = dm_ang;
            if (!lane) {
                m.dd[1] = dd1;
                a01_emit_dx(out, dx_plane, 61, dd1 * invs[61]);
            }
        }
        const int j = lane & 3, rbase = lane & 28;
        const float d0 = __shfl_sync(0xffffffffu, dm_ang, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_ang, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_ang, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_ang, rbase + 3);
        const float proj = (lane < 12)
            ? (d0 * a.a1[0][j] + d1 * a.a1[1][j] + d2 * a.a1[2][j] + d3 * a.a1[3][j])
            : (d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j]);
        if (warp == 0) {
            if (lane < 12) rp.dv[lane >> 2][j] = proj;
            else rp.dt2[(lane - 12) >> 2][j] = proj;
        }
        const int mc = lane < 5 ? lane : 0;
        const float t0 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 0);
        const float t1 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 1);
        const float t2 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 2);
        const float t3 = __shfl_sync(0xffffffffu, proj, 12 + 4 * mc + 3);
        const float dpk_v = t0 * a.wp[0][k] + t1 * a.wp[1][k] + t2 * a.wp[2][k] + t3 * a.wp[3][k];
        if (lane < 5) (k ? rp.dq : rp.dp)[lane] = dpk_v;

        const float dp0 = __shfl_sync(0xffffffffu, dpk_v, 0);
        const float dp1 = __shfl_sync(0xffffffffu, dpk_v, 1);
        const float dp2 = __shfl_sync(0xffffffffu, dpk_v, 2);
        const float dp3 = __shfl_sync(0xffffffffu, dpk_v, 3);
        const float dp4 = __shfl_sync(0xffffffffu, dpk_v, 4);
        const float dvx_j = __shfl_sync(0xffffffffu, proj, 0 + j);
        const float dvy_j = __shfl_sync(0xffffffffu, proj, 4 + j);
        const float dvz_j = __shfl_sync(0xffffffffu, proj, 8 + j);
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        float dux = 0.0f, duy = 0.0f, duz = 0.0f;
        if (lane < 4) {
            constexpr float inv_s2 = 0.7071067811865475f, inv_s6 = 0.4082482904638631f;
            const float Q_xx = rp.Q[k][0][0], Q_xy = rp.Q[k][0][1], Q_xz = rp.Q[k][0][2];
            const float Q_yy = rp.Q[k][1][1], Q_yz = rp.Q[k][1][2], Q_zz = rp.Q[k][2][2];
            ux = rp.u_probe[k][j][0]; uy = rp.u_probe[k][j][1]; uz = rp.u_probe[k][j][2];
            vx = rp.v[0][j]; vy = rp.v[1][j]; vz = rp.v[2][j];
            const float dQ_xy = dp0 * inv_s2, dQ_yz = dp1 * inv_s2, dQ_xz = dp3 * inv_s2;
            const float dQ_xx = -dp2 * inv_s6 + dp4 * inv_s2;
            const float dQ_yy = -dp2 * inv_s6 - dp4 * inv_s2;
            const float dQ_zz = 2.0f * dp2 * inv_s6;
            save_Q(rp.dQ[k], j, dQ_xx, dQ_yy, dQ_zz, dQ_xy, dQ_yz, dQ_xz);
            dux = dQ_xx * vx + dQ_xy * vy + dQ_xz * vz + Q_xx * dvx_j + Q_xy * dvy_j + Q_xz * dvz_j;
            duy = dQ_xy * vx + dQ_yy * vy + dQ_yz * vz + Q_xy * dvx_j + Q_yy * dvy_j + Q_yz * dvz_j;
            duz = dQ_xz * vx + dQ_yz * vy + dQ_zz * vz + Q_xz * dvx_j + Q_yz * dvy_j + Q_zz * dvz_j;
            rp.du_probe[k][j][0] = dux; rp.du_probe[k][j][1] = duy; rp.du_probe[k][j][2] = duz;
            const int qb = 52 + 4 * k + j;
            a01_emit_dx(out, dx_plane, qb, (2.0f * (dux * ux + duy * uy + duz * uz)) * invs[qb]);
        }
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const int rj = lane < 10 ? ro_tri_j(lane) : 0;
        const float dvi0 = __shfl_sync(0xffffffffu, proj, 0 + ri);
        const float dvi1 = __shfl_sync(0xffffffffu, proj, 4 + ri);
        const float dvi2 = __shfl_sync(0xffffffffu, proj, 8 + ri);
        const float urx = __shfl_sync(0xffffffffu, ux, rj);
        const float ury = __shfl_sync(0xffffffffu, uy, rj);
        const float urz = __shfl_sync(0xffffffffu, uz, rj);
        const float vrx = __shfl_sync(0xffffffffu, vx, ri);
        const float vry = __shfl_sync(0xffffffffu, vy, ri);
        const float vrz = __shfl_sync(0xffffffffu, vz, ri);
        const float durx = __shfl_sync(0xffffffffu, dux, rj);
        const float dury = __shfl_sync(0xffffffffu, duy, rj);
        const float durz = __shfl_sync(0xffffffffu, duz, rj);
        if (lane < 10) {
            const int slot = 28 + 2 * lane + k;
            const float sc = ri == rj ? -0.4472135954999579f : -0.6324555320336759f;
            const float d = (dvi0 * urx + vrx * durx)
                          + (dvi1 * ury + vry * dury)
                          + (dvi2 * urz + vrz * durz);
            a01_emit_dx(out, dx_plane, slot, sc * d * invs[slot]);
        }
    } else if (warp == 2) {
        const float dd0 = ((m.sums[0][49] + m.sums[1][49]) + m.sums[2][49]) * (0.5f * inv0);
        const bool is_ang = lane < 12;
        const bool is_sc = lane >= 16 && lane < 24;
        const int idx = is_ang ? (8 + lane) : (is_sc ? (lane - 16) : 0);
        const float dm_val = (is_ang || is_sc)
            ? a01_b3_norm_dm_dd(idx, m, pf, is_ang ? inv1 : inv0, is_ang ? dd1 : dd0) : 0.0f;
        if (is_sc) {
            const int sc_k = lane - 16;
            m.dm[sc_k] = dm_val;
            a01_emit_dx(out, dx_plane, sc_k, dm_val * invs[sc_k]);
            a01_emit_dx(out, dx_plane, 62 + sc_k, 0.0f);
            if (sc_k == 0) {
                m.dd[0] = dd0;
                a01_emit_dx(out, dx_plane, 60, dd0 * invs[60]);
            }
        }
        const int j = lane & 3, rbase = is_ang ? (lane & 12) : 0;
        const float d0 = __shfl_sync(0xffffffffu, dm_val, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_val, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_val, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_val, rbase + 3);
        const float dv = d0 * a.a1[0][j] + d1 * a.a1[1][j] + d2 * a.a1[2][j] + d3 * a.a1[3][j];
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const int rj = lane < 10 ? ro_tri_j(lane) : 0;
        const float dvi0 = __shfl_sync(0xffffffffu, dv, 0 + ri);
        const float dvi1 = __shfl_sync(0xffffffffu, dv, 4 + ri);
        const float dvi2 = __shfl_sync(0xffffffffu, dv, 8 + ri);
        const float dvj0 = __shfl_sync(0xffffffffu, dv, 0 + rj);
        const float dvj1 = __shfl_sync(0xffffffffu, dv, 4 + rj);
        const float dvj2 = __shfl_sync(0xffffffffu, dv, 8 + rj);
        const float v_reg = is_ang ? rp.v[lane >> 2][j] : 0.0f;
        const float vi0 = __shfl_sync(0xffffffffu, v_reg, 0 + ri);
        const float vi1 = __shfl_sync(0xffffffffu, v_reg, 4 + ri);
        const float vi2 = __shfl_sync(0xffffffffu, v_reg, 8 + ri);
        const float vj0 = __shfl_sync(0xffffffffu, v_reg, 0 + rj);
        const float vj1 = __shfl_sync(0xffffffffu, v_reg, 4 + rj);
        const float vj2 = __shfl_sync(0xffffffffu, v_reg, 8 + rj);
        if (lane < 10) {
            float d = (dvi0 * vj0 + vi0 * dvj0)
                    + (dvi1 * vj1 + vi1 * dvj1)
                    + (dvi2 * vj2 + vi2 * dvj2);
            if (ri != rj) d *= sqrt2;
            a01_emit_dx(out, dx_plane, 8 + lane, d * invs[8 + lane]);
        }
    } else if (warp == 3) {
        if (lane < 26) a01_feed_f16(out, 70 + lane, 0.0f);
        const float dm_t2 = lane < 20 ? a01_b3_norm_dm_dd(20 + lane, m, pf, inv1, dd1) : 0.0f;
        const int j = lane & 3, rbase = (lane < 20 ? (lane & 28) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_t2, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_t2, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_t2, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_t2, rbase + 3);
        const float dt2 = d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j];
        const int ri = lane < 10 ? ro_tri_i(lane) : 0;
        const int rj = lane < 10 ? ro_tri_j(lane) : 0;
        const float t2_reg = lane < 20 ? rp.t2[lane >> 2][j] : 0.0f;
        float d = 0.0f;
        #pragma unroll
        for (int h = 0; h < 5; ++h) {
            const float dti = __shfl_sync(0xffffffffu, dt2, 4 * h + ri);
            const float dtj = __shfl_sync(0xffffffffu, dt2, 4 * h + rj);
            const float ti = __shfl_sync(0xffffffffu, t2_reg, 4 * h + ri);
            const float tj = __shfl_sync(0xffffffffu, t2_reg, 4 * h + rj);
            d += dti * tj + ti * dtj;
        }
        if (lane < 10) {
            if (ri != rj) d *= sqrt2;
            a01_emit_dx(out, dx_plane, 18 + lane, d * invs[18 + lane]);
        }
    } else if (warp >= 4 && warp <= 6) {
        const float dm_t2 = lane < 20 ? a01_b3_norm_dm_dd(20 + lane, m, pf, inv1, dd1) : 0.0f;
        const int j = lane & 3, rbase = (lane < 20 ? (lane & 28) : 0);
        const float d0 = __shfl_sync(0xffffffffu, dm_t2, rbase + 0);
        const float d1 = __shfl_sync(0xffffffffu, dm_t2, rbase + 1);
        const float d2 = __shfl_sync(0xffffffffu, dm_t2, rbase + 2);
        const float d3 = __shfl_sync(0xffffffffu, dm_t2, rbase + 3);
        const float dt2 = d0 * a.a2[0][j] + d1 * a.a2[1][j] + d2 * a.a2[2][j] + d3 * a.a2[3][j];
        const int kq = lane < 10 ? (lane / 5) : 0;
        const int mc = lane < 10 ? (lane % 5) : 0;
        const float t0 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 0);
        const float t1 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 1);
        const float t2 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 2);
        const float t3 = __shfl_sync(0xffffffffu, dt2, 4 * mc + 3);
        const float dpq = t0 * a.wp[0][kq] + t1 * a.wp[1][kq] + t2 * a.wp[2][kq] + t3 * a.wp[3][kq];
        const Sym dP = a01_lead_stf5(
            __shfl_sync(0xffffffffu, dpq, 0), __shfl_sync(0xffffffffu, dpq, 1),
            __shfl_sync(0xffffffffu, dpq, 2), __shfl_sync(0xffffffffu, dpq, 3),
            __shfl_sync(0xffffffffu, dpq, 4));
        const Sym dQ = a01_lead_stf5(
            __shfl_sync(0xffffffffu, dpq, 5), __shfl_sync(0xffffffffu, dpq, 6),
            __shfl_sync(0xffffffffu, dpq, 7), __shfl_sync(0xffffffffu, dpq, 8),
            __shfl_sync(0xffffffffu, dpq, 9));
        if (warp <= 5) {
            if (lane < 2) {
                const int k = warp - 4;
                const Sym r = stf(k ? rp.q : rp.p);
                const Sym rr = rp.product[k].get();
                const Sym drr = anti(r, k ? dQ : dP);
                if (!lane) w.dproduct[k].put(drr);
                const int slot = 48 + 2 * k + lane;
                const float scale = (lane == k ? 1.0f : 1.7320508075688772f) * TraceScale;
                const Sym x = stf(lane ? rp.q : rp.p);
                const Sym dx = lane ? dQ : dP;
                a01_emit_dx(out, dx_plane, slot, scale * (trace_product(drr, x) + trace_product(rr, dx)) * invs[slot]);
            }
        } else if (lane < 6) {
            const Sym P = stf(rp.p), Q = stf(rp.q);
            w.dproduct[2].e[lane][0] = w26_g06_anti_comp(dP, Q, lane) + w26_g06_anti_comp(P, dQ, lane);
        }
    }
}

DEV void a01_lead_stage_edge_preloaded(int i, int b, int c, int base, bool live,
                                       fvec4 u, fvec4 env, float jv, float jd,
                                       float (&edge)[96][36], const float* q_lds) {
    const int j = int(metadata(u) & 255u);
    float dq = 0.0f;
    if (j != i && c < 3) dq = q_lds[3 * i + c] - q_lds[3 * j + c];
    const float dx = __shfl_sync(0xffffffffu, dq, base);
    const float dy = __shfl_sync(0xffffffffu, dq, base + 1);
    const float dz = __shfl_sync(0xffffffffu, dq, base + 2);
    if (!live) return;
    const float su = project(u, dx, dy, dz);
    float dk, dp;
    tangent(c + 1, u, env, dx, dy, dz, su, dk, dp);
    float* row = edge[b];
    row[c + 1] = dk;
    row[c + 10] = dp;
    if (!c) {
        const float k0 = env.y * su;
        row[0] = k0;
        row[9] = env.x * su;
        row[18] = (2.0f * env.x) * k0;
        row[19] = (4.0f * (env.x * env.x) * env.x) * k0;
    }
    row[20 + c] = jv;
    row[28 + c] = jd;
}

// Split EarlySlots: preload ATOM(Z) + view.rec BEFORE Bar 9 (during revA!) -> finish m.tg FMA AFTER Bar 9!
struct A01EarlyPre {
    float z, cs, dg, db, sc_z, sc_c0, g0s, g0b;
    template<class G>
    DEV void preload(View view, const gint32* rec, int row, int t, const Moments& m, const G* gr) {
        #pragma clang fp contract(off)
        const int lane = int(threadIdx.x) & 31, l = 1 + (lane >> 2), k = 8 + lane;
        const gfloat* saved = ATOM(Z) + 40 * row;
        const gfloat* coeff = reinterpret_cast<const gfloat*>(rec) + 11 + 9 * t;
        z = saved[k];
        cs = coeff[l];
        const float g = gr[lane];
        dg = g * m.sums[t][k];
        db = g * m.sums[t][40 + l];
        sc_z = 0.0f; sc_c0 = 0.0f; g0s = 0.0f; g0b = 0.0f;
        if (lane < 8) {
            const float g0 = gr[32 + lane];
            sc_z = saved[lane];
            sc_c0 = coeff[0];
            g0s = g0 * m.sums[t][lane];
            g0b = g0 * m.sums[t][40];
        }
    }
    DEV void emit(gfloat* out, const float* m_tg, float a) const {
        const int lane = int(threadIdx.x) & 31;
        float dg0 = 0.0f, db0 = 0.0f;
        if (lane < 8) {
            #pragma clang fp contract(off)
            const float tg0 = m_tg[lane];
            dg0 = fmaf(tg0, sc_z, g0s);
            db0 = fmaf(tg0, sc_c0, g0b);
        }
        const float x = sum_angular(fmaf(a, z, dg));
        const float y = sum_angular(fmaf(a, cs, db));
        if (lane < 8) {
            out[lane]     = lane < 4 ? x + dg0 : dg0;
            out[lane + 8] = lane < 4 ? y + db0 : db0;
        }
    }
};

DEV void a01_b3_lead_body(DirectView& view, int p2) {
    bind_bank(view, view.row->bank);
    const int i = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int n = view.row->n_real;
    if (i >= n) return;
    view.rec += 40 * (view.row->type_off + i);
    const gint32* row_rec = view.rec;
    const int ti = row_rec[3] >> 24;
    const int col = 4 * warp + (lane & 3), slice = lane >> 2;
    const unsigned spans = unsigned(row_rec[3]) << 8;
    const int lo = row_rec[7], degree = int(spans >> 24);
    struct alignas(16) Work {
        struct alignas(16) { float edge[96][36]; PostEdge post; } storage;
        Moments m; Alignment a;
        alignas(16) float q_lds[480];
        alignas(16) double e_red[4];
    };
    alignas(16) __shared__ Work sc;
    alignas(16) __shared__ float pkt[52];

    if (tid < 3 * n) {
        const auto* urec = reinterpret_cast<const unsigned __attribute__((address_space(1)))*>(view.rec_f);
        const unsigned usum = (urec[480 + tid] + urec[960 + tid]) + (urec[1440 + tid] + urec[1920 + tid]);
        const double f = double(view.rec_f[tid]) + double(static_cast<int>(usum)) * (1.0 / 262144.0);
        const double ref = view.label_f[view.row->label_f_off + tid];
        const float qv = static_cast<float>(view.row->loss_f_scale * (f - ref));
        sc.q_lds[tid] = qv;
        if (i == 0) { view.force[tid] = f; ATOM(Q)[tid] = qv; }
    } else if (tid >= 480 && tid < 512) {
        load_alignment(view, view.p_src, sc.a, unsigned(tid - 480));
    } else if (tid >= 512 && tid < 544) {
        const int el = tid & 31;
        double esum = 0.0;
        for (int k = el; k < n; k += 32) esum += view.atom_e[k];
        esum = sum_32_f64(esum);
        if (!el) {
            const double ge_val = view.row->loss_e_scale * (esum - view.row->label_e);
            sc.m.ge = static_cast<float>(ge_val);
            if (i == 0) { view.energy[0] = esum; view.ge[0] = ge_val; ATOM(GE_FIT)[0] = static_cast<float>(ge_val); }
        }
    } else if (tid >= 640 && tid < 704) {
        const unsigned rk = unsigned(tid - 640);
        if (rk < static_cast<unsigned>(W26_G06_RP_VEC4S))
            reinterpret_cast<fvec4*>(&sc.storage.post.rp)[rk] = w26_g06_rp_slot(view, i)[rk];
    } else if (tid >= 704) {
        const unsigned q0 = unsigned(tid - 704);
        if (q0 < 48u) pkt[q0] = pair_word(view, 48 * ti + int(q0));
        else if (q0 < 50u) pkt[q0] = __builtin_bit_cast(float, row_rec[9 + int(q0 - 48u)]);
        if (q0 < 40u) sc.m.m[q0] = ATOM(MOM)[i * 40 + int(q0)];
    }

    // Hoist ALL stage_edge global loads (ev_f, env_edge, jet_v, jet_d) BEFORE Bar 0!
    fvec4 st_u = {}, st_env = {};
    float st_jv = 0.0f, st_jd = 0.0f;
    const int st_b = tid >> 3, st_c = tid & 7, st_base = tid & 24;
    const bool st_live = st_b < degree;
    if ((tid & ~31) < degree * 8) {
        const int sb = st_live ? st_b : 0;
        st_u = reinterpret_cast<const gvec4*>(view.ev_f)[lo + sb];
        st_env = reinterpret_cast<const gvec4*>(view.env_edge)[lo + sb];
        if (st_live) {
            const int slot = row_rec[8] + st_b;
            const int jidx = ((st_c >> 2) * p2 + slot) * 4 + (st_c & 3);
            st_jv = view.jet[jidx];
            st_jd = view.jet[jidx + 8 * p2];
        }
    }
    __syncthreads_lm();

    if ((tid & ~31) < degree * 8)
        a01_lead_stage_edge_preloaded(i, st_b, st_c, st_base, st_live, st_u, st_env, st_jv, st_jd, sc.storage.edge, sc.q_lds);
    __syncthreads_lm();

    {
        const int t = warp >> 3, w = warp & 7, q = (tid >> 3) & 3, part = tid & 7;
        const int c = w == 1 ? 4 + q : q, h = w < 2 ? 0 : w - 1, extra = 4 * w + q;
        const int first = int((spans >> (8 * t)) & 255u) + part;
        const int end = int((spans >> (8 * t + 8)) & 255u);
        float a = 0.0f, b = 0.0f, a2 = 0.0f, b2 = 0.0f, aux = 0.0f;
        #pragma unroll 2
        for (int e = first; e < end; e += 8) {
            const float* x = sc.storage.edge[e];
            const float r = x[20 + c], dr = x[28 + c];
            a = fmaf(x[h], r, a); b = fmaf(x[9 + h], dr, b);
            if (w >= 6) { a2 = fmaf(x[h + 2], r, a2); b2 = fmaf(x[11 + h], dr, b2); }
            if (extra < 11) aux += x[extra < 9 ? extra : extra + 9];
        }
        const float zv = sum_8(a + b);
        if (!part) sc.m.sums[t][4 * w + q] = zv;
        if (w >= 6) { const float s2 = sum_8(a2 + b2); if (!part) sc.m.sums[t][4 * w + q + 8] = s2; }
        if (w < 3) { const float cf = sum_8(aux); if (!part && extra < 11) sc.m.sums[t][40 + extra] = cf; }
    }
    __syncthreads_lm();

    auto& s = sc.storage.post;
    const float head = view.p_src[view.off[HEAD] + col] * sc.m.ge;
    const unsigned gj = unsigned(tid - 224);
    if (gj < 64u) s.work.g[gj] = ATOM(G_DESC)[i * 70 + int(gj)] * view.invs[gj];
    const unsigned gk = unsigned(tid - 288);
    if (gk < 40u) s.fit.gred_cache[gk] = ATOM(G_RED)[48 * i + int(gk)];
    const auto* packed = reinterpret_cast<const gvec4*>(view.p_src + 3 * DPA4C_V7_BANK_STRIDE);
    gfloat* dx_plane = ATOM(FIT) + i * FIT_PLANES * 96 + DX0 * 96;
    if (warp < 7) {
        const float inv0 = __musa_rcp_rn_f(pkt[48]);
        const float inv1 = __musa_rcp_rn_f(pkt[49]);
        a01_b3_readout_0bar_f16(warp, lane, pkt, inv0, inv1, view.invs, sc.m, sc.a, s.rp, s.work, s.fit.io, dx_plane);
    }
    const FitPair own = fit_pair(ATOM(FIT) + i * FIT_PLANES * 96, warp, lane);
    A01FMMA16Panel p0;
    p0.load<true>(a01_w_f16(packed, 0));
    __syncthreads_lm();

    auto* planes = ATOM(FIT) + i * FIT_PLANES * 96;
    float z = own.x, p = own.y, g = head, h = 0.0f, aux = 0.0f, a_v = 0.0f, carry = 0.0f;
    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        const float v_raw = p0.apply(l ? s.fit.layer[l - 1] : s.fit.io, lane);
        p0.load<false>(l == 2 ? a01_wt_f16(packed, 2) : a01_w_f16(packed, l + 1));
        const float v = __shfl_sync(0xffffffffu, v_raw, lane & 3);
        const float slope = __shfl_sync(0xffffffffu, z, 4 * l + (lane & 3));
        float y = slope * v;
        if (l) y += carry;
        carry = y;
        if (slice == l) { aux = v; h = y; }
        if (l != 2) {
            if (slice == 0) a01_feed_f16(s.fit.layer[l], col, y);
            __syncthreads_lm();
        }
    }
    #pragma unroll
    for (int l = 2; l >= 0; --l) {
        float* dz = s.fit.layer[l & 1];
        const float adj = __shfl_sync(0xffffffffu, g, lane & 3);
        float a_l = 0.0f;
        if (slice == l) { a_v = fmaf(p, aux, adj * z); a_l = a_v; }
        const float a_s0 = __shfl_sync(0xffffffffu, a_l, 4 * l + (lane & 3));
        if (slice == 0) a01_feed_f16(dz, col, a_s0);
        __syncthreads_lm();
        if (l == 2) {
            g += p0.apply(dz, lane);
            p0.load<false>(a01_wt_f16(packed, 1));
        } else if (l == 1) {
            g += p0.apply(dz, lane);
            if (warp < 18) p0.load<false>(a01_wt_f16(packed, 0));
        } else if (4 * warp < 70) {
            const float gx = p0.apply(dz, lane);
            if (!slice && col < 70) {
                const float x = gx * view.invs[col];
                if (col < 64) s.work.dg[col] = x;
                if (col >= 62) ATOM(PRO)[i * 48 + col - 22] = x;
            }
        }
    }
    __syncthreads_lm();

    auto* gr = mixed_gred<true>(s.fit, ATOM(G_RED) + 48 * i);
    if (slice < 3) {
        planes[(DH0 + slice) * 96 + col] = h;
        planes[(TGZ0 + slice) * 96 + col] = a_v;
    }
    const float inv0 = warp == 9 ? __musa_rcp_rn_f(pkt[48]) : 0.0f;
    reverse_phase_a_lw<true>(warp, lane, s.rp, s.work, s.fit.rev, s.fit.cart, sc.m.m, sc.m.dd, inv0, gr, sc.m.tg);
    A01EarlyPre ep;
    const unsigned t_ep = unsigned(warp - 19);
    if (t_ep < 3u) ep.preload(view, row_rec, i * 3 + int(t_ep), int(t_ep), sc.m, gr);
    __syncthreads_lm();

    if (warp < 3) {
        reverse_mixed_lw(warp, lane, sc.a, s.rp, s.work, s.fit.rev, s.fit.cart, sc.m.m, sc.m.dm, ATOM(PRO) + 48 * i);
    } else if (t_ep < 3u) {
        float unused, dg;
        angular_grad<true>(sc.a, s.work, s.fit.rev, s.fit.cart, lane, unused, dg);
        const float* weights = lane < 12 ? sc.a.a1[lane & 3] : sc.a.a2[lane & 3];
        float dgm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            dgm += __shfl_sync(0xffffffffu, dg, (lane & 28) + j) * weights[j];
        const float tg = (dgm - gr[lane] * sc.m.dd[1]) * __musa_rcp_rn_f(pkt[49]);
        if (!t_ep) {
            if (lane < 8) ATOM(TG)[40 * i + lane] = sc.m.tg[lane];
            ATOM(TG)[40 * i + 8 + lane] = tg;
        }
        ep.emit(ATOM(PPF) + 16 * (i * 3 + int(t_ep)), sc.m.tg, tg);
    }
}

extern "C" __global__ __launch_bounds__(768) void dpa4c_v7_b3_a01_lead_prod(ARGS(B3FSELF)) {
    BIND(B3FSELF); (void)p0; (void)p1; (void)p3; (void)p4;
    a01_b3_lead_body(view, p2);
}
#endif
