// Each real center owns a FIT row. Beyond the twelve rows, two disjoint
// ranges hold the force and Cartesian derivatives of each directed edge.
namespace {
constexpr int AG3_E = 12 * FIT_PLANES * 96;
constexpr int AG3_J = AG3_E + 132 * 144;
static_assert(A_FIT + AG3_J + 132 * 208 <= A_Q, "A08 spare tape");
static_assert(A_G_RED + 48 * 24 <= A_G_DESC, "packed adjoints");
DEV int ag3_col(int k) { return (k&~15)+4*(k&3)+((k>>2)&3); }

struct Ag3Weights {
    Panel reg[6];
    template<bool Tangent>
    DEV void fetch(View view) {
        const int tid=int(threadIdx.x);
        const auto* base=reinterpret_cast<const gvec4*>(view.p_src+3*DPA4C_V7_BANK_STRIDE);
        // The FP32 packing follows the hardware warp. Each CTA needs 17 or 18
        // coalesced float4 instructions. No load is issued by the GEMV chain.
        #pragma unroll
        for(int m=0;m<6;++m) {
            #pragma unroll
            for(int r=0;r<3;++r) {
                if (Tangent && m==0 && r==2) continue;
                reg[m].next_v[r]=base[(3*m+r)*768+tid];
            }
        }
    }
};
}  // namespace
