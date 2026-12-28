// One warp per native publication. The owner alone writes the radial tape.
// Both Jet destinations consume the same rounded vector.
namespace {
DEV void ag4_native_radius(View view, int tile, int plane) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, idx = tile*8 + warp;
    fvec4 w0[8];
    float w1[6];
    #pragma unroll
    for (int k=0;k<8;++k) w0[k]=reinterpret_cast<const gvec4*>(view.p_src+RW0_PACK)[24*k+(lane<24 ? lane : 0)];
    #pragma unroll
    for (int k=0;k<6;++k) w1[k]=view.p_src[view.off[RW1]+32*k+lane];
    if (idx >= 8*view.row->work_tiles) return;
    auto* out = factor_row(view.rec_f,idx);
    if (idx >= view.row->work_count) {
        #pragma unroll 1
        for (int j = lane; j < A08_FACTORS; j += 32) out[4*j] = 0;
        return;
    }
    const uvec2 hdr = view.publication[view.row->work_base+idx];
    const float radius = __builtin_bit_cast(float,hdr.x);
    const int g = int(hdr.y & 511u);
    const bool owner = !(hdr.y & 512u);
    const int d0 = int((hdr.y>>10)&2047u);
    const int d1 = int(hdr.y>>21);
    if (d0 == d1) out[4*(32+lane)] = 0;
    const auto* w = view.p_src;
    auto* tape = view.rad_tape + (owner ? g : 0)*DPA4C_V7_TAPE_STRIDE;
    float basis_db = 0, basis_b = 0;
    if (lane < 16) {
        float b, db, cs, sn;
        bessel_eval<true>(radius, w[view.off[FREQ]+lane], true, b, db, cs, sn);
        if (owner) {
            tape[SC+2*lane] = sn;
            tape[SC+2*lane+1] = cs;
        }
        out[4*(Basis+lane)] = b;
        out[4*(Cosine+lane)] = cs;
        basis_db = db;
        basis_b = b;
    }
    __syncwarp(0xffffffffu);
    float z = 0, v = 0, dz = 0, dv = 0;
    // Two gate vectors per panel. Keep each accumulator in ascending K order.
    #pragma unroll
    for (int panel = 0; panel < 4; ++panel) {
        const fvec4 u = w0[2*panel];
        const fvec4 y = w0[2*panel+1];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 4*panel+j;
            float x=__shfl_sync(0xffffffffu,basis_b,k),dx=__shfl_sync(0xffffffffu,basis_db,k);
            z = fmaf(x,u[j],z); v = fmaf(x,y[j],v);
            dz = fmaf(dx,u[j],dz); dv = fmaf(dx,y[j],dv);
        }
    }
    float hidden = 0, tangent = 0;
    if (lane < 24) {
        if (owner) {
            tape[PRE+lane] = z;
            tape[PRE+24+lane] = v;
            tape[DPRE+lane] = dz;
            tape[DPRE+24+lane] = dv;
        }
        float f, df;
        silu_d01(z, f, df);
        hidden = f*v;
        out[4*(Gate+lane)] = df*v;
        out[4*(Gate+24+lane)] = f;
        out[4*(Hidden+lane)] = hidden;
        tangent = fmaf(df*dz, v, f*dv);
    }
    float val = 0, der = 0;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        int h = j*4+(lane >> 3);
        float weight = w1[j];
        val = fmaf(__shfl_sync(0xffffffffu, hidden, h), weight, val);
        der = fmaf(__shfl_sync(0xffffffffu, tangent, h), weight, der);
    }
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    der += __shfl_xor_sync(0xffffffffu, der, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    der += __shfl_xor_sync(0xffffffffu, der, 16);
    if (lane < 16) {
        const int j = (lane>>2)*plane*4 + (lane&3);
        const float x = lane&8 ? der : val;
        view.jet[j+4*d0] = x;
        if (d0 != d1) view.jet[j+4*d1] = x;
        if (owner && !g) view.jet[j+4*(plane-1)] = x;
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(256) void dpa4c_train_v7_b0_a08_ag4_prod(ARGS(B0A)) {
    BIND(B0A); (void)p1; (void)p4;
    start_step(view,p0,p3,0);
    alignas(16) __shared__ B0WorkW6 work;
    const int bid=blockIdx.x;
    if (bid<4) pair_forward_w6(view,view.p_src,bid,2,work.pair);
    else ag4_native_radius(view, bid-4, p2);
}
