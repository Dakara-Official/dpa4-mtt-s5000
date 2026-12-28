// Native MTT S5000 (PH1 / mp_31) Wave32 MUSA C++ MD Engine Kernels for DPA4C Nano.
//
// Zero-JIT companion `.mubin` implementing all 36 Wave32 MD kernels for
// `opt_src/gpu_md/{neighbor,integrator,production}.py` in precompiled `mp_31` machine code:
//   - Base Neighbor list & PBC (8 kernels):
//       1. `dpa4c_md_wrap_positions`       (28 B params, 256T)
//       2. `dpa4c_md_nblist_allpairs`      (72 B params, 128T / 4 Wave32 warps, GATE-capable)
//       3. `dpa4c_md_cell_count`           (48 B params, 256T, raw-fx clamp matching #63 P0-2)
//       4. `dpa4c_md_cell_scatter`         (44 B params, 256T, coalesced CELL_X scatter)
//       5. `dpa4c_md_cell_nblist_fast`     (100 B params, 32T / 1 Wave32/atom, 0 barriers, __ballot_sync)
//       6. `dpa4c_md_cell_nblist_general`  (100 B params, 32T / 1 Wave32/atom, 0 barriers, __ballot_sync)
//       7. `dpa4c_md_check_disp_flag`      (36 B params, 256T, warp max-reduce + sticky atomicMax)
//       8. `dpa4c_md_morton_keys`          (28 B params, 256T, 30-bit unsigned Morton in int32)
//   - Base FP64 Integrators & Checkpoint (6 kernels):
//       9. `dpa4c_md_vv_step1`             (44 B params, 256T)
//      10. `dpa4c_md_vv_step2`             (36 B params, 256T)
//      11. `dpa4c_md_baoab_step1`          (108 B params, 256T, bit-exact Philox4x32-10 + half-skin)
//      12. `dpa4c_md_baoab_step2_and_step1` (116 B params, 256T, fused B+KE+B+A+O+A + half-skin)
//      13. `dpa4c_md_baoab_step2_final`    (92 B params, 256T, final B+KE+disp+single-thread RNG add)
//      14. `dpa4c_md_save_ckpt`            (84 B params, 256T, fused 1-kernel MUSAGraph checkpoint)
//   - Wave 2/3 (:v3) Captured Gated Rebuild, Fused Ckpt+Step1, Morton & Super-Graph (11 kernels):
//      15. `dpa4c_md_ckpt_and_baoab_step1` (156 B params, 256T, fused save_ckpt + baoab_step1)
//      16. `dpa4c_md_wrap_and_clear`       (64 B params, 256T, GATE-capable wrap + X_REF + clear)
//      17. `dpa4c_md_nblist_unique_image`  (72 B params, 128T, GATE-capable 27x unique-image S builder)
//      18. `dpa4c_md_wrap_and_cell_hist`   (84 B params, 256T, GATE-capable R1: wrap + X_REF + hist)
//      19. `dpa4c_md_cell_scan_offsets`    (56 B params, 256T, GATE-capable R2: 1-CTA scan + clear)
//      20. `dpa4c_md_cell_scatter_det_soa` (68 B params, 256T, GATE-capable R3: det SoA cell scatter)
//      21. `dpa4c_md_cell_nblist_v2_fast`  (116 B params, 128T, GATE-capable R4: 4 Wave32/CTA SoA list)
//      22. `dpa4c_md_gather_state_9`       (156 B params, 256T, native 9-array Morton gather to scratch)
//      23. `dpa4c_md_commit_state_9`       (148 B params, 256T, native 9-array Morton commit in-place)
//      24. `dpa4c_md_gate_rebuild`         (32 B params, 32T, in-graph device rebuild gate + counter)
//      25. `dpa4c_md_latch_err_to_flag`    (16 B params, 32T, escalate in-graph CAP overflow -> flag=4)
//   - Wave 4 (:v4) Fused Super-Graph Boundary Launch Elimination (2 kernels):
//      26. `dpa4c_md_gated_rebuild_and_baoab_s1_small` (144 B params, 1 CTA x 256T, 4-in-1 LDS small-N boundary)
//      27. `dpa4c_md_gate_and_wrap_clear`  (60 B params, 1 CTA x 256T, 2-in-1 gate + wrap/clear boundary)
//   - Wave 5 (:v5-rc3, ABI 2607) Atomic-Free Transpose Reverse-Slot Builder (1 kernel):
//      28. `dpa4c_md_build_rev_slot`       (60 B params, 128T / 4 Wave32 warps, 0 B LDS, GATE-capable)
//   - Wave 9 (ABI 2608) contiguous cell runs:
//      29. dpa4c_md_cell_nblist_v2_runs    (116 B params, 128T, contiguous same-shift cells)
//   - Wave 19 (ABI 2610) gated neighbor rebuilds:
//      30. dpa4c_md_cell_scatter_det_soa_xj (92 B, 256T)
//      31. dpa4c_md_cell_nblist_v2_runs_f32 (124 B, 128T)
//      32. dpa4c_md_nblist_unique_image_f32 (72 B, 128T)
//      33. dpa4c_md_cell_nblist_v2_runs_f32_owner (136 B, 128T)
//   - Waves 21-22 (ABI 2612) cooperative run resolution:
//      34. dpa4c_md_cell_nblist_v2_runs_coop (124 B, 128T)
//      35. dpa4c_md_cell_nblist_v2_runs_coop_owner (148 B, 128T)
//      36. dpa4c_md_cell_nblist_v2_runs_coop_typed (144 B, 128T)
//
// Hardware & Compliance Guarantees:
//   - All 36 parameter buffers <= 156 B (0 alignment padding, >= 100 B headroom below S5000 256 B).
//   - Exact FP64 coordinates, velocities, forces, masses, kinetic energy, and displacement checks.
//   - Bit-exact Random123 Philox-4x32-10 + FP32 Box-Muller RNG matching `dpa4c_kernels.mu` &
//     `opt_src/gpu_md/integrator.py` identically.
//   - Strict IEEE FP32/FP64 rounding (no fast-math relaxation), 3-arg Wave32 shuffles/ballot only,
//     100% MUSAGraph-capturable via `libmusa.so` Driver API (`dpa4c_md_launcher.c`).

#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static_assert(sizeof(int) == 4, "Expected 32-bit int");
static_assert(sizeof(uintptr_t) == 8, "Expected 64-bit device pointers");

// Warp-level max reduction over 32 lanes (safe 3-arg __shfl_xor_sync)
__device__ __forceinline__ int warp_max_i32(int v) {
    int o;
    o = __shfl_xor_sync(0xffffffffu, v, 16); v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 8);  v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 4);  v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 2);  v = (o > v) ? o : v;
    o = __shfl_xor_sync(0xffffffffu, v, 1);  v = (o > v) ? o : v;
    return v;
}

// Bit-exact Random123 Philox-4x32-10 + FP32 Box-Muller -> 3 FP64 Gaussians
// Matches `opt_src/infer_engine/cand_musa_src/dpa4c_kernels.mu` & `opt_src/gpu_md/integrator.py`.
__device__ __forceinline__ void philox4x32_10_gauss3(
    int64_t idx_i64, uint32_t step_u32, int64_t seed_lo_i64, int64_t seed_hi_i64,
    double& z0, double& z1, double& z2
) {
    uint32_t c0 = static_cast<uint32_t>(idx_i64);
    uint32_t c1 = step_u32;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed_lo_i64);
    uint32_t k1 = static_cast<uint32_t>(seed_hi_i64);

    const uint64_t m0 = 0xD2511F53ULL;
    const uint64_t m1 = 0xCD9E8D57ULL;
    const uint32_t w0 = 0x9E3779B9u;
    const uint32_t w1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(c0) * m0;
        uint64_t p1 = static_cast<uint64_t>(c2) * m1;
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += w0;
        k1 += w1;
    }

    const double inv2p32 = 2.3283064365386963e-10;
    float u1 = fminf(fmaxf(static_cast<float>((static_cast<double>(c0) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);
    float u2 = fminf(fmaxf(static_cast<float>((static_cast<double>(c1) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);
    float u3 = fminf(fmaxf(static_cast<float>((static_cast<double>(c2) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);
    float u4 = fminf(fmaxf(static_cast<float>((static_cast<double>(c3) + 0.5) * inv2p32), 1.0e-7f), 1.0f - 1.0e-7f);

    const float two_pi = 6.283185307179586f;
    float r1 = sqrtf(-2.0f * logf(u1));
    float th1 = two_pi * u2;
    float r2 = sqrtf(-2.0f * logf(u3));
    float th2 = two_pi * u4;

    z0 = static_cast<double>(r1 * cosf(th1));
    z1 = static_cast<double>(r1 * sinf(th1));
    z2 = static_cast<double>(r2 * cosf(th2));
}

__device__ __forceinline__ int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

__device__ __forceinline__ uint32_t part1by2_u32(uint32_t v) {
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8))  & 0x0300F00Fu;
    v = (v | (v << 4))  & 0x030C30C3u;
    v = (v | (v << 2))  & 0x09249249u;
    return v;
}

// IEEE-754 non-finite check (NaN or +/-Inf): (d2 - d2) != 0.0
__device__ __forceinline__ bool is_nonfinite_f64(double v) {
    return (v - v) != 0.0;
}

// A production graph can supply the aligned FP32 noise row through the
// seed slot. Bit 1 selects the row. The ordinary seed ABI keeps bit 1 clear.
__device__ __forceinline__ void step1_noise(
    int idx, int n, int sub, int flags, const int64_t* perm, const int64_t* seed,
    const int32_t* rng, double& gx, double& gy, double& gz
) {
    if (flags & 2) {
        const int pitch = (n + 31) & ~31;
        const float* z = reinterpret_cast<const float*>(seed) + idx;
        gx = double(z[0]);
        gy = double(z[pitch]);
        gz = double(z[2*pitch]);
    } else {
        philox4x32_10_gauss3(perm[idx], uint32_t(rng[0]) + uint32_t(sub), seed[0], seed[1], gx, gy, gz);
    }
}

// Runtime unit-stride 3x3 FP64 loader: prevents mp_31 LSO from merging 8 doubles into LSU_LD_B512/B256.
__device__ __forceinline__ void load_mat3x3_safe(
    const double* __restrict__ M, int32_t n_guard,
    double& m0, double& m1, double& m2,
    double& m3, double& m4, double& m5,
    double& m6, double& m7, double& m8
) {
    const int s = 1 + (n_guard >> 30);
    m0 = M[0 * s]; m1 = M[1 * s]; m2 = M[2 * s];
    m3 = M[3 * s]; m4 = M[4 * s]; m5 = M[5 * s];
    m6 = M[6 * s]; m7 = M[7 * s]; m8 = M[8 * s];
}

// R2 leaves BLOCK_OFF relative to each cell. Rank equal cell IDs in
// ascending thread order, including partial and completely empty warps.
static __device__ __forceinline__ int32_t scatter_slot(
    int idx, int N, int NCELLS, const int32_t* ATOM_CELL,
    const int32_t* BLOCK_OFF, const int32_t* CELL_OFF
) {
    __shared__ __align__(16) uint32_t s_valid[8];
    __shared__ __align__(16) uint32_t s_bits[14][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int my_cid = idx < N ? ATOM_CELL[idx] : 0;
    const uint32_t valid_w = __ballot_sync(0xffffffffu, idx < N);
    if (!lane) s_valid[warp] = valid_w;
    #pragma unroll
    for (int b = 0; b < 14; ++b) {
        const uint32_t bit_w = __ballot_sync(0xffffffffu, idx < N && ((my_cid >> b) & 1));
        if (!lane) s_bits[b][warp] = bit_w;
    }
    __syncthreads_lm();
    if (idx >= N) return -1;

    int local_rank = 0;
    #pragma unroll 1
    for (int pw = 0; pw <= warp; ++pw) {
        uint32_t m = s_valid[pw];
        #pragma unroll
        for (int b = 0; b < 14; ++b) {
            const uint32_t bits = s_bits[b][pw];
            m &= ((my_cid >> b) & 1) ? bits : ~bits;
        }
        if (pw == warp) m &= (1u << lane) - 1u;
        local_rank += __popc(m);
    }
    return CELL_OFF[my_cid] + BLOCK_OFF[static_cast<int64_t>(blockIdx.x) * NCELLS + my_cid] + local_rank;
}

}  // namespace

// ===========================================================================
// 1. Wrap positions into primary fractional cell [0, 1)^3 in-place (28 B)
// ===========================================================================
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 1
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_wrap_positions(
    double* __restrict__ X,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    int32_t N
) {
    int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    int64_t i64 = static_cast<int64_t>(idx);
    double x = X[i64 * 3 + 0];
    double y = X[i64 * 3 + 1];
    double z = X[i64 * 3 + 2];

    double a0, a1, a2, b0, b1, b2, c0, c1, c2;
    load_mat3x3_safe(CELL, N, a0, a1, a2, b0, b1, b2, c0, c1, c2);

    double i00, i01, i02, i10, i11, i12, i20, i21, i22;
    load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);

    double fx = x * i00 + y * i10 + z * i20;
    double fy = x * i01 + y * i11 + z * i21;
    double fz = x * i02 + y * i12 + z * i22;

    double sx = floor(fx);
    double sy = floor(fy);
    double sz = floor(fz);
    // Guard FP64 edge case where fx = -1e-17 -> fx - floor(fx) == 1.0
    if ((fx - sx) >= 1.0) sx += 1.0;
    if ((fy - sy) >= 1.0) sy += 1.0;
    if ((fz - sz) >= 1.0) sz += 1.0;

    X[i64 * 3 + 0] = x - (sx * a0 + sy * b0 + sz * c0);
    X[i64 * 3 + 1] = y - (sx * a1 + sy * b1 + sz * c1);
    X[i64 * 3 + 2] = z - (sx * a2 + sy * b2 + sz * c2);
}

// ===========================================================================
// 2. Multi-image all-pairs neighbor list (128T / 4 Wave32 warps/atom, 72 B)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_nblist_allpairs(
    const double* __restrict__ X,
    const double* __restrict__ SHIFTS,
    const double* __restrict__ R_LIST_SQ,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t NS,
    int32_t ZERO_SHIFT_ID,
    int32_t CAP
) {
    if (GATE[0] == 0) return;
    int32_t i = static_cast<int32_t>(blockIdx.x);
    if (i >= N) return;

    __shared__ __align__(16) int32_t s_wcnt[4];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t nbr_row = i64 * static_cast<int64_t>(CAP);
    const double r_list_sq = R_LIST_SQ[0];
    const double xi = X[i64 * 3 + 0];
    const double yi = X[i64 * 3 + 1];
    const double zi = X[i64 * 3 + 2];

    int32_t cnt = 0;
    for (int32_t s = 0; s < NS; ++s) {
        const double sx = SHIFTS[static_cast<int64_t>(s) * 3 + 0];
        const double sy = SHIFTS[static_cast<int64_t>(s) * 3 + 1];
        const double sz = SHIFTS[static_cast<int64_t>(s) * 3 + 2];
        const bool not_zero = (s != ZERO_SHIFT_ID);

        for (int32_t j0 = 0; j0 < N; j0 += 128) {
            const int32_t j = j0 + tid;
            bool keep = false;
            int32_t packed = 0;
            if (j < N) {
                const int64_t j64 = static_cast<int64_t>(j);
                const double dx = (X[j64 * 3 + 0] - xi) + sx;
                const double dy = (X[j64 * 3 + 1] - yi) + sy;
                const double dz = (X[j64 * 3 + 2] - zi) + sz;
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= r_list_sq && ((j != i) || not_zero)) {
                    keep = true;
                    packed = (j << 10) | s;
                }
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, keep ? 1 : 0);
            if (lane == 0) {
                s_wcnt[warp] = __popc(mask);
            }
            __syncthreads();

            const int32_t c0 = s_wcnt[0];
            const int32_t c1 = s_wcnt[1];
            const int32_t c2 = s_wcnt[2];
            const int32_t c3 = s_wcnt[3];
            const int32_t total_hit = c0 + c1 + c2 + c3;
            if (total_hit > 0) {
                int32_t w_base = 0;
                if (warp > 0) w_base += c0;
                if (warp > 1) w_base += c1;
                if (warp > 2) w_base += c2;
                if (keep) {
                    const int32_t pos = cnt + w_base + static_cast<int32_t>(__popc(mask & lane_mask));
                    if (pos < CAP) {
                        NBR[nbr_row + static_cast<int64_t>(pos)] = packed;
                    }
                }
                cnt += total_hit;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        if (cnt > CAP) {
            atomicMax(reinterpret_cast<int*>(ERR), static_cast<int>(cnt));
            cnt = CAP;
        }
        CNT[i] = cnt;
    }
}

// ===========================================================================
// 3. 3D Fractional Cell-List Count (raw-fx direct clamp, #63 P0-2 fix, 48 B)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_cell_count(
    const double* __restrict__ X,
    const double* __restrict__ INV_CELL,
    int32_t* __restrict__ ATOM_CELL,
    int32_t* __restrict__ CELL_CNT,
    int32_t N,
    int32_t NX,
    int32_t NY,
    int32_t NZ
) {
    int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    int64_t i64 = static_cast<int64_t>(idx);
    double x = X[i64 * 3 + 0];
    double y = X[i64 * 3 + 1];
    double z = X[i64 * 3 + 2];

    double i00, i01, i02, i10, i11, i12, i20, i21, i22;
    load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);

    double fx = x * i00 + y * i10 + z * i20;
    double fy = x * i01 + y * i11 + z * i21;
    double fz = x * i02 + y * i12 + z * i22;

    // Direct raw-fx clamping (NO fx - floor(fx) re-wrap) matching Cartesian coords (#63 P0-2)
    int32_t cx = clamp_i32(static_cast<int32_t>(floor(fx * static_cast<double>(NX))), 0, NX - 1);
    int32_t cy = clamp_i32(static_cast<int32_t>(floor(fy * static_cast<double>(NY))), 0, NY - 1);
    int32_t cz = clamp_i32(static_cast<int32_t>(floor(fz * static_cast<double>(NZ))), 0, NZ - 1);
    int32_t cid = (cx * NY + cy) * NZ + cz;

    ATOM_CELL[idx] = cid;
    atomicAdd(reinterpret_cast<int*>(CELL_CNT + cid), 1);
}

// ===========================================================================
// 4. 3D Cell-List Coalesced Scatter (ATOMS + CELL_X, 44 B)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_cell_scatter(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATOM_CELL,
    int32_t* __restrict__ CELL_CUR,
    int32_t* __restrict__ CELL_ATOMS,
    double* __restrict__ CELL_X,
    int32_t N
) {
    int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    int64_t i64 = static_cast<int64_t>(idx);
    int32_t cid = ATOM_CELL[idx];
    int32_t slot = static_cast<int32_t>(atomicAdd(reinterpret_cast<int*>(CELL_CUR + cid), 1));
    int64_t slot64 = static_cast<int64_t>(slot);

    CELL_ATOMS[slot64] = idx;
    CELL_X[slot64 * 3 + 0] = X[i64 * 3 + 0];
    CELL_X[slot64 * 3 + 1] = X[i64 * 3 + 1];
    CELL_X[slot64 * 3 + 2] = X[i64 * 3 + 2];
}

// ===========================================================================
// 5 & 6. O(N) 3D Fractional Cell-List Neighbor Builder (1 Wave32/atom, 0 barriers, 100 B)
// ===========================================================================
template <bool CELL_SHIFT_FAST>
__device__ __forceinline__ void cell_nblist_impl(
    const double* __restrict__ X,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    const double* __restrict__ R_LIST_SQ,
    const int32_t* __restrict__ CELL_OFF,
    const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    int32_t N,
    int32_t NX,
    int32_t NY,
    int32_t NZ,
    int32_t CAP
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x);
    if (i >= N) return;

    const int lane = static_cast<int>(threadIdx.x);  // 0..31
    const uint32_t lane_mask = (1u << lane) - 1u;

    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t nbr_row = i64 * static_cast<int64_t>(CAP);
    const double r_list_sq = R_LIST_SQ[0];
    const double xi = X[i64 * 3 + 0];
    const double yi = X[i64 * 3 + 1];
    const double zi = X[i64 * 3 + 2];

    double a0, a1, a2, b0, b1, b2, c0, c1, c2;
    load_mat3x3_safe(CELL, N, a0, a1, a2, b0, b1, b2, c0, c1, c2);

    double i00, i01, i02, i10, i11, i12, i20, i21, i22;
    load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);

    const double fx = xi * i00 + yi * i10 + zi * i20;
    const double fy = xi * i01 + yi * i11 + zi * i21;
    const double fz = xi * i02 + yi * i12 + zi * i22;

    const int32_t cx0 = clamp_i32(static_cast<int32_t>(floor(fx * static_cast<double>(NX))), 0, NX - 1);
    const int32_t cy0 = clamp_i32(static_cast<int32_t>(floor(fy * static_cast<double>(NY))), 0, NY - 1);
    const int32_t cz0 = clamp_i32(static_cast<int32_t>(floor(fz * static_cast<double>(NZ))), 0, NZ - 1);

    int32_t cnt = 0;
    for (int32_t dx_c = -1; dx_c <= 1; ++dx_c) {
        const int32_t raw_x = cx0 + dx_c;
        const int32_t sx_c = (raw_x < 0) ? -1 : ((raw_x >= NX) ? 1 : 0);
        const int32_t ncx = raw_x - sx_c * NX;
        for (int32_t dy_c = -1; dy_c <= 1; ++dy_c) {
            const int32_t raw_y = cy0 + dy_c;
            const int32_t sy_c = (raw_y < 0) ? -1 : ((raw_y >= NY) ? 1 : 0);
            const int32_t ncy = raw_y - sy_c * NY;
            for (int32_t dz_c = -1; dz_c <= 1; ++dz_c) {
                const int32_t raw_z = cz0 + dz_c;
                const int32_t sz_c = (raw_z < 0) ? -1 : ((raw_z >= NZ) ? 1 : 0);
                const int32_t ncz = raw_z - sz_c * NZ;
                const int32_t cid = (ncx * NY + ncy) * NZ + ncz;
                const int32_t lo = CELL_OFF[cid];
                const int32_t hi = CELL_OFF[cid + 1];
                if (lo >= hi) continue;

                if constexpr (CELL_SHIFT_FAST) {
                    const double sxf = static_cast<double>(sx_c);
                    const double syf = static_cast<double>(sy_c);
                    const double szf = static_cast<double>(sz_c);
                    const double shx = sxf * a0 + syf * b0 + szf * c0;
                    const double shy = sxf * a1 + syf * b1 + szf * c1;
                    const double shz = sxf * a2 + syf * b2 + szf * c2;
                    const int32_t sid_c = ((sx_c + 1) * 3 + (sy_c + 1)) * 3 + (sz_c + 1);

                    for (int32_t p0 = lo; p0 < hi; p0 += 32) {
                        const int32_t p = p0 + lane;
                        bool keep = false;
                        int32_t packed = 0;
                        if (p < hi) {
                            const int64_t p64 = static_cast<int64_t>(p);
                            const int32_t j = CELL_ATOMS[p64];
                            const double rx = (CELL_X[p64 * 3 + 0] - xi) + shx;
                            const double ry = (CELL_X[p64 * 3 + 1] - yi) + shy;
                            const double rz = (CELL_X[p64 * 3 + 2] - zi) + shz;
                            const double r2 = rx * rx + ry * ry + rz * rz;
                            if (j != i && r2 <= r_list_sq) {
                                keep = true;
                                packed = (j << 10) | sid_c;
                            }
                        }
                        const uint32_t mask = __ballot_sync(0xffffffffu, keep ? 1 : 0);
                        if (mask != 0u) {
                            if (keep) {
                                const int32_t pos = cnt + static_cast<int32_t>(__popc(mask & lane_mask));
                                if (pos < CAP) {
                                    NBR[nbr_row + static_cast<int64_t>(pos)] = packed;
                                }
                            }
                            cnt += static_cast<int32_t>(__popc(mask));
                        }
                    }
                } else {
                    for (int32_t p0 = lo; p0 < hi; p0 += 32) {
                        const int32_t p = p0 + lane;
                        bool keep = false;
                        int32_t packed = 0;
                        if (p < hi) {
                            const int64_t p64 = static_cast<int64_t>(p);
                            const int32_t j = CELL_ATOMS[p64];
                            const double ddx = CELL_X[p64 * 3 + 0] - xi;
                            const double ddy = CELL_X[p64 * 3 + 1] - yi;
                            const double ddz = CELL_X[p64 * 3 + 2] - zi;
                            const double dfx = ddx * i00 + ddy * i10 + ddz * i20;
                            const double dfy = ddx * i01 + ddy * i11 + ddz * i21;
                            const double dfz = ddx * i02 + ddy * i12 + ddz * i22;
                            const double sx = -floor(dfx + 0.5);
                            const double sy = -floor(dfy + 0.5);
                            const double sz = -floor(dfz + 0.5);
                            const double rx = ddx + (sx * a0 + sy * b0 + sz * c0);
                            const double ry = ddy + (sx * a1 + sy * b1 + sz * c1);
                            const double rz = ddz + (sx * a2 + sy * b2 + sz * c2);
                            const double r2 = rx * rx + ry * ry + rz * rz;
                            if (j != i && r2 <= r_list_sq) {
                                const int32_t sxi = clamp_i32(static_cast<int32_t>(sx) + 1, 0, 2);
                                const int32_t syi = clamp_i32(static_cast<int32_t>(sy) + 1, 0, 2);
                                const int32_t szi = clamp_i32(static_cast<int32_t>(sz) + 1, 0, 2);
                                const int32_t sid = (sxi * 3 + syi) * 3 + szi;
                                keep = true;
                                packed = (j << 10) | sid;
                            }
                        }
                        const uint32_t mask = __ballot_sync(0xffffffffu, keep ? 1 : 0);
                        if (mask != 0u) {
                            if (keep) {
                                const int32_t pos = cnt + static_cast<int32_t>(__popc(mask & lane_mask));
                                if (pos < CAP) {
                                    NBR[nbr_row + static_cast<int64_t>(pos)] = packed;
                                }
                            }
                            cnt += static_cast<int32_t>(__popc(mask));
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
        if (cnt > CAP) {
            atomicMax(reinterpret_cast<int*>(ERR), static_cast<int>(cnt));
            cnt = CAP;
        }
        CNT[i] = cnt;
    }
}

extern "C" __global__ __launch_bounds__(32) void dpa4c_md_cell_nblist_fast(
    const double* __restrict__ X,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    const double* __restrict__ R_LIST_SQ,
    const int32_t* __restrict__ CELL_OFF,
    const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    int32_t N,
    int32_t NX,
    int32_t NY,
    int32_t NZ,
    int32_t CAP
) {
    cell_nblist_impl<true>(
        X, CELL, INV_CELL, R_LIST_SQ, CELL_OFF, CELL_ATOMS, CELL_X,
        NBR, CNT, ERR, N, NX, NY, NZ, CAP
    );
}

extern "C" __global__ __launch_bounds__(32) void dpa4c_md_cell_nblist_general(
    const double* __restrict__ X,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    const double* __restrict__ R_LIST_SQ,
    const int32_t* __restrict__ CELL_OFF,
    const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    int32_t N,
    int32_t NX,
    int32_t NY,
    int32_t NZ,
    int32_t CAP
) {
    cell_nblist_impl<false>(
        X, CELL, INV_CELL, R_LIST_SQ, CELL_OFF, CELL_ATOMS, CELL_X,
        NBR, CNT, ERR, N, NX, NY, NZ, CAP
    );
}

// ===========================================================================
// 7. Sticky Displacement Flag Check (0=ok, 1=predict, 2=half-skin, 3=NaN/Inf, 36 B)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_check_disp_flag(
    const double* __restrict__ X,
    const double* __restrict__ X_REF,
    const double* __restrict__ THRESH_F64,
    int32_t* __restrict__ FLAG,
    int32_t N
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    int fl = 0;
    if (idx < N) {
        const double thresh_sq = THRESH_F64[0];
        const double half_skin_sq = THRESH_F64[1];
        const int64_t i64 = static_cast<int64_t>(idx);
        const double dx = X[i64 * 3 + 0] - X_REF[i64 * 3 + 0];
        const double dy = X[i64 * 3 + 1] - X_REF[i64 * 3 + 1];
        const double dz = X[i64 * 3 + 2] - X_REF[i64 * 3 + 2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (is_nonfinite_f64(d2)) {
            fl = 3;
        } else if (d2 >= half_skin_sq) {
            fl = 2;
        } else if (d2 >= thresh_sq) {
            fl = 1;
        }
    }
    fl = warp_max_i32(fl);
    if ((threadIdx.x & 31) == 0 && fl > 0) {
        atomicMax(reinterpret_cast<int*>(FLAG), fl);
    }
}

// ===========================================================================
// 8. 30-Bit 3D Morton Z-Order Keys in int32 [0, 0x3FFFFFFF] (28 B)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_morton_keys(
    const double* __restrict__ X,
    const double* __restrict__ INV_CELL,
    int32_t* __restrict__ KEYS,
    int32_t N
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    const int64_t i64 = static_cast<int64_t>(idx);
    const double x = X[i64 * 3 + 0];
    const double y = X[i64 * 3 + 1];
    const double z = X[i64 * 3 + 2];

    double i00, i01, i02, i10, i11, i12, i20, i21, i22;
    load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);

    double fx = x * i00 + y * i10 + z * i20;
    double fy = x * i01 + y * i11 + z * i21;
    double fz = x * i02 + y * i12 + z * i22;
    fx -= floor(fx);
    fy -= floor(fy);
    fz -= floor(fz);
    if (fx >= 1.0) fx = 0.0;
    if (fy >= 1.0) fy = 0.0;
    if (fz >= 1.0) fz = 0.0;

    uint32_t ix = static_cast<uint32_t>(clamp_i32(static_cast<int32_t>(floor(fx * 1024.0)), 0, 1023));
    uint32_t iy = static_cast<uint32_t>(clamp_i32(static_cast<int32_t>(floor(fy * 1024.0)), 0, 1023));
    uint32_t iz = static_cast<uint32_t>(clamp_i32(static_cast<int32_t>(floor(fz * 1024.0)), 0, 1023));

    uint32_t code = (part1by2_u32(ix) << 2) | (part1by2_u32(iy) << 1) | part1by2_u32(iz);
    KEYS[idx] = static_cast<int32_t>(code);
}

// ===========================================================================
// 9 & 10. Velocity Verlet Integrators for Layer 3 short_nve (44 B / 36 B)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_vv_step1(
    double* __restrict__ X,
    double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ PARAMS,
    int32_t N
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    const int64_t i64 = static_cast<int64_t>(idx);
    const double dt = PARAMS[0];
    const double half_dt_ftm2v = PARAMS[2];
    const double k = half_dt_ftm2v * INV_MASS[i64];

    const double vx = V[i64 * 3 + 0] + k * F[i64 * 3 + 0];
    const double vy = V[i64 * 3 + 1] + k * F[i64 * 3 + 1];
    const double vz = V[i64 * 3 + 2] + k * F[i64 * 3 + 2];

    V[i64 * 3 + 0] = vx;
    V[i64 * 3 + 1] = vy;
    V[i64 * 3 + 2] = vz;
    X[i64 * 3 + 0] = X[i64 * 3 + 0] + dt * vx;
    X[i64 * 3 + 1] = X[i64 * 3 + 1] + dt * vy;
    X[i64 * 3 + 2] = X[i64 * 3 + 2] + dt * vz;
}

extern "C" __global__ __launch_bounds__(256) void dpa4c_md_vv_step2(
    double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ PARAMS,
    int32_t N
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    const int64_t i64 = static_cast<int64_t>(idx);
    const double half_dt_ftm2v = PARAMS[2];
    const double k = half_dt_ftm2v * INV_MASS[i64];

    V[i64 * 3 + 0] = V[i64 * 3 + 0] + k * F[i64 * 3 + 0];
    V[i64 * 3 + 1] = V[i64 * 3 + 1] + k * F[i64 * 3 + 1];
    V[i64 * 3 + 2] = V[i64 * 3 + 2] + k * F[i64 * 3 + 2];
}

// ===========================================================================
// 11. BAOAB Step 1: B(dt/2) -> A(dt/2) -> O(dt) -> A(dt/2) + half-skin (108 B)
//     Note: X_OUT may alias X_IN for in-place mode, so do NOT __restrict__ them!
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_baoab_step1(
    const double* X_IN,
    double* X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    const int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int32_t N,
    int32_t SUB_STEP,
    int32_t CHECK_HALF_SKIN
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    int fl = 0;
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        const int pstride = 1 + (CHECK_HALF_SKIN >> 16);
        const double half_dt = PARAMS[1 * pstride];
        const double half_dt_ftm2v = PARAMS[2 * pstride];
        const double c1 = PARAMS[3 * pstride];
        const double c2_pref = PARAMS[4 * pstride];

        const double k = half_dt_ftm2v * INV_MASS[i64];
        const double c2 = c2_pref * SQRT_INVM[i64];

        const double v1x = V[i64 * 3 + 0] + k * F[i64 * 3 + 0];
        const double v1y = V[i64 * 3 + 1] + k * F[i64 * 3 + 1];
        const double v1z = V[i64 * 3 + 2] + k * F[i64 * 3 + 2];

        double gx, gy, gz;
        step1_noise(idx, N, SUB_STEP, CHECK_HALF_SKIN, PERM, SEED_I64, RNG_STEP, gx, gy, gz);

        const double v2x = c1 * v1x + c2 * gx;
        const double v2y = c1 * v1y + c2 * gy;
        const double v2z = c1 * v1z + c2 * gz;

        const double x = X_IN[i64 * 3 + 0] + half_dt * (v1x + v2x);
        const double y = X_IN[i64 * 3 + 1] + half_dt * (v1y + v2y);
        const double z = X_IN[i64 * 3 + 2] + half_dt * (v1z + v2z);

        X_OUT[i64 * 3 + 0] = x;
        X_OUT[i64 * 3 + 1] = y;
        X_OUT[i64 * 3 + 2] = z;
        V[i64 * 3 + 0] = v2x;
        V[i64 * 3 + 1] = v2y;
        V[i64 * 3 + 2] = v2z;

        if (CHECK_HALF_SKIN & 1) {
            const double half_skin_sq = PARAMS[6];
            const double dx = x - X_REF[i64 * 3 + 0];
            const double dy = y - X_REF[i64 * 3 + 1];
            const double dz = z - X_REF[i64 * 3 + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double v2 = v2x * v2x + v2y * v2y + v2z * v2z;
            if (is_nonfinite_f64(d2) || is_nonfinite_f64(v2)) {
                fl = 3;
            } else if (d2 >= half_skin_sq) {
                fl = 2;
            }
        }
    }
    if (CHECK_HALF_SKIN & 1) {
        fl = warp_max_i32(fl);
        if ((threadIdx.x & 31) == 0 && fl > 0) {
            atomicMax(reinterpret_cast<int*>(FLAG), fl);
        }
    }
}

// ===========================================================================
// 12. Fused BAOAB Step2 + Step1 (for unfused MD path / compare-epilogue, 116 B)
//     FLAGS: bit 0 = ACCUM_KE, bit 1 = CHECK_HALF_SKIN
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_baoab_step2_and_step1(
    double* __restrict__ X,
    const double* __restrict__ X_REF,
    double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    const int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int32_t N,
    int32_t SUB_STEP,
    int32_t FLAGS
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    const int accum_ke = (FLAGS & 1);
    const int check_half = (FLAGS & 2);
    int fl = 0;
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        const int pstride = 1 + (FLAGS >> 16);
        const double half_dt = PARAMS[1 * pstride];
        const double half_dt_ftm2v = PARAMS[2 * pstride];
        const double c1 = PARAMS[3 * pstride];
        const double c2_pref = PARAMS[4 * pstride];

        const double k = half_dt_ftm2v * INV_MASS[i64];
        const double dvx = k * F[i64 * 3 + 0];
        const double dvy = k * F[i64 * 3 + 1];
        const double dvz = k * F[i64 * 3 + 2];

        // Exact two-half-kick order: end of step k-1
        const double v_end_x = V[i64 * 3 + 0] + dvx;
        const double v_end_y = V[i64 * 3 + 1] + dvy;
        const double v_end_z = V[i64 * 3 + 2] + dvz;

        if (accum_ke != 0) {
            const double ke_i = 0.5 * MASS[i64] * (v_end_x * v_end_x + v_end_y * v_end_y + v_end_z * v_end_z);
            KE_ACCUM[i64] = KE_ACCUM[i64] + ke_i;
        }

        // Start of step k: B(dt/2)
        const double v1x = v_end_x + dvx;
        const double v1y = v_end_y + dvy;
        const double v1z = v_end_z + dvz;

        // O(dt)
        const double c2 = c2_pref * SQRT_INVM[i64];
        const uint32_t step_u32 = static_cast<uint32_t>(RNG_STEP[0]) + static_cast<uint32_t>(SUB_STEP);
        double gx, gy, gz;
        philox4x32_10_gauss3(PERM[i64], step_u32, SEED_I64[0], SEED_I64[1], gx, gy, gz);

        const double v2x = c1 * v1x + c2 * gx;
        const double v2y = c1 * v1y + c2 * gy;
        const double v2z = c1 * v1z + c2 * gz;

        // A(dt/2) + A(dt/2)
        const double x = X[i64 * 3 + 0] + half_dt * (v1x + v2x);
        const double y = X[i64 * 3 + 1] + half_dt * (v1y + v2y);
        const double z = X[i64 * 3 + 2] + half_dt * (v1z + v2z);

        X[i64 * 3 + 0] = x;
        X[i64 * 3 + 1] = y;
        X[i64 * 3 + 2] = z;
        V[i64 * 3 + 0] = v2x;
        V[i64 * 3 + 1] = v2y;
        V[i64 * 3 + 2] = v2z;

        if (check_half != 0) {
            const double half_skin_sq = PARAMS[6];
            const double dx = x - X_REF[i64 * 3 + 0];
            const double dy = y - X_REF[i64 * 3 + 1];
            const double dz = z - X_REF[i64 * 3 + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double v2 = v2x * v2x + v2y * v2y + v2z * v2z;
            if (is_nonfinite_f64(d2) || is_nonfinite_f64(v2)) {
                fl = 3;
            } else if (d2 >= half_skin_sq) {
                fl = 2;
            }
        }
    }
    if (check_half != 0) {
        fl = warp_max_i32(fl);
        if ((threadIdx.x & 31) == 0 && fl > 0) {
            atomicMax(reinterpret_cast<int*>(FLAG), fl);
        }
    }
}

// ===========================================================================
// 13. BAOAB Final Step 2: B(dt/2) + KE + disp check + RNG advance (92 B)
//     FLAGS: bit 0 = ACCUM_KE, bit 1 = CHECK_DISP
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_baoab_step2_final(
    const double* __restrict__ X,
    const double* __restrict__ X_REF,
    double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    double* __restrict__ KE_ACCUM,
    const double* __restrict__ PARAMS,
    int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    int32_t N,
    int32_t ADVANCE_STEPS,
    int32_t FLAGS
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    const int accum_ke = (FLAGS & 1);
    const int check_disp = (FLAGS & 2);
    int fl = 0;
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        const double half_dt_ftm2v = PARAMS[2];
        const double k = half_dt_ftm2v * INV_MASS[i64];

        const double vx = V[i64 * 3 + 0] + k * F[i64 * 3 + 0];
        const double vy = V[i64 * 3 + 1] + k * F[i64 * 3 + 1];
        const double vz = V[i64 * 3 + 2] + k * F[i64 * 3 + 2];

        V[i64 * 3 + 0] = vx;
        V[i64 * 3 + 1] = vy;
        V[i64 * 3 + 2] = vz;

        if (accum_ke != 0) {
            const double ke_i = 0.5 * MASS[i64] * (vx * vx + vy * vy + vz * vz);
            KE_ACCUM[i64] = KE_ACCUM[i64] + ke_i;
        }

        if (check_disp != 0) {
            const double thresh_sq = PARAMS[5];
            const double half_skin_sq = PARAMS[6];
            const double dx = X[i64 * 3 + 0] - X_REF[i64 * 3 + 0];
            const double dy = X[i64 * 3 + 1] - X_REF[i64 * 3 + 1];
            const double dz = X[i64 * 3 + 2] - X_REF[i64 * 3 + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double v2 = vx * vx + vy * vy + vz * vz;
            if (is_nonfinite_f64(d2) || is_nonfinite_f64(v2)) {
                fl = 3;
            } else if (d2 >= half_skin_sq) {
                fl = 2;
            } else if (d2 >= thresh_sq) {
                fl = 1;
            }
        }
    }
    if (check_disp != 0) {
        fl = warp_max_i32(fl);
        if ((threadIdx.x & 31) == 0 && fl > 0) {
            atomicMax(reinterpret_cast<int*>(FLAG), fl);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && ADVANCE_STEPS != 0) {
        atomicAdd(reinterpret_cast<int*>(RNG_STEP), static_cast<int>(ADVANCE_STEPS));
    }
}

// ===========================================================================
// 14. Single-Kernel GPU Checkpoint Save inside MUSAGraph (84 B)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_save_ckpt(
    const double* __restrict__ X,
    const double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ KE,
    const int32_t* __restrict__ RNG,
    double* __restrict__ X_CKPT,
    double* __restrict__ V_CKPT,
    double* __restrict__ F_CKPT,
    double* __restrict__ KE_CKPT,
    int32_t* __restrict__ RNG_CKPT,
    int32_t N
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        X_CKPT[i64 * 3 + 0] = X[i64 * 3 + 0];
        X_CKPT[i64 * 3 + 1] = X[i64 * 3 + 1];
        X_CKPT[i64 * 3 + 2] = X[i64 * 3 + 2];
        V_CKPT[i64 * 3 + 0] = V[i64 * 3 + 0];
        V_CKPT[i64 * 3 + 1] = V[i64 * 3 + 1];
        V_CKPT[i64 * 3 + 2] = V[i64 * 3 + 2];
        F_CKPT[i64 * 3 + 0] = F[i64 * 3 + 0];
        F_CKPT[i64 * 3 + 1] = F[i64 * 3 + 1];
        F_CKPT[i64 * 3 + 2] = F[i64 * 3 + 2];
        KE_CKPT[i64] = KE[i64];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        RNG_CKPT[0] = RNG[0];
    }
}

// ===========================================================================
// 15. Fused Save Checkpoint + BAOAB Step 1 (156 B, 256T)
//     Note: X_OUT may alias X_IN for in-place odd-K mode, so do NOT __restrict__ them!
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_ckpt_and_baoab_step1(
    const double* X_IN,
    double* X_OUT,
    const double* __restrict__ X_REF,
    double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    const double* __restrict__ KE,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    const int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    double* __restrict__ X_CKPT,
    double* __restrict__ V_CKPT,
    double* __restrict__ F_CKPT,
    double* __restrict__ KE_CKPT,
    int32_t* __restrict__ RNG_CKPT,
    int32_t N,
    int32_t SUB_STEP,
    int32_t CHECK_HALF_SKIN
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    int fl = 0;
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        const double x0 = X_IN[i64 * 3 + 0];
        const double y0 = X_IN[i64 * 3 + 1];
        const double z0 = X_IN[i64 * 3 + 2];
        const double vx0 = V[i64 * 3 + 0];
        const double vy0 = V[i64 * 3 + 1];
        const double vz0 = V[i64 * 3 + 2];
        const double fx = F[i64 * 3 + 0];
        const double fy = F[i64 * 3 + 1];
        const double fz = F[i64 * 3 + 2];

        // Save pre-chunk checkpoint strictly before overwriting X_OUT/V
        X_CKPT[i64 * 3 + 0] = x0;
        X_CKPT[i64 * 3 + 1] = y0;
        X_CKPT[i64 * 3 + 2] = z0;
        V_CKPT[i64 * 3 + 0] = vx0;
        V_CKPT[i64 * 3 + 1] = vy0;
        V_CKPT[i64 * 3 + 2] = vz0;
        F_CKPT[i64 * 3 + 0] = fx;
        F_CKPT[i64 * 3 + 1] = fy;
        F_CKPT[i64 * 3 + 2] = fz;
        KE_CKPT[i64] = KE[i64];

        const int pstride = 1 + (CHECK_HALF_SKIN >> 16);
        const double half_dt = PARAMS[1 * pstride];
        const double half_dt_ftm2v = PARAMS[2 * pstride];
        const double c1 = PARAMS[3 * pstride];
        const double c2_pref = PARAMS[4 * pstride];

        const double k = half_dt_ftm2v * INV_MASS[i64];
        const double c2 = c2_pref * SQRT_INVM[i64];

        const double v1x = vx0 + k * fx;
        const double v1y = vy0 + k * fy;
        const double v1z = vz0 + k * fz;

        double gx, gy, gz;
        step1_noise(idx, N, SUB_STEP, CHECK_HALF_SKIN, PERM, SEED_I64, RNG_STEP, gx, gy, gz);

        const double v2x = c1 * v1x + c2 * gx;
        const double v2y = c1 * v1y + c2 * gy;
        const double v2z = c1 * v1z + c2 * gz;

        const double x = x0 + half_dt * (v1x + v2x);
        const double y = y0 + half_dt * (v1y + v2y);
        const double z = z0 + half_dt * (v1z + v2z);

        X_OUT[i64 * 3 + 0] = x;
        X_OUT[i64 * 3 + 1] = y;
        X_OUT[i64 * 3 + 2] = z;
        V[i64 * 3 + 0] = v2x;
        V[i64 * 3 + 1] = v2y;
        V[i64 * 3 + 2] = v2z;

        if (CHECK_HALF_SKIN & 1) {
            const double half_skin_sq = PARAMS[6];
            const double dx = x - X_REF[i64 * 3 + 0];
            const double dy = y - X_REF[i64 * 3 + 1];
            const double dz = z - X_REF[i64 * 3 + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double v2 = v2x * v2x + v2y * v2y + v2z * v2z;
            if (is_nonfinite_f64(d2) || is_nonfinite_f64(v2)) {
                fl = 3;
            } else if (d2 >= half_skin_sq) {
                fl = 2;
            }
        }
    }
    if (CHECK_HALF_SKIN & 1) {
        fl = warp_max_i32(fl);
        if ((threadIdx.x & 31) == 0 && fl > 0) {
            atomicMax(reinterpret_cast<int*>(FLAG), fl);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        RNG_CKPT[0] = RNG_STEP[0];
    }
}

// ===========================================================================
// 16. Wrap Positions + Save X_REF + Clear ERR/FLAG (64 B, 256T, GATE-capable)
// ===========================================================================
#endif
#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 2
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_wrap_and_clear(
    double* __restrict__ X,
    double* __restrict__ X_REF,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    int32_t* __restrict__ ERR,
    int32_t* __restrict__ FLAG,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t DO_WRAP
) {
    if (GATE[0] == 0) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ERR[0] = 0;
        FLAG[0] = 0;
    }
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    const int64_t i64 = static_cast<int64_t>(idx);
    double nx = X[i64 * 3 + 0];
    double ny = X[i64 * 3 + 1];
    double nz = X[i64 * 3 + 2];

    if (DO_WRAP != 0) {
        double a0, a1, a2, b0, b1, b2, c0, c1, c2;
        load_mat3x3_safe(CELL, N, a0, a1, a2, b0, b1, b2, c0, c1, c2);
        double i00, i01, i02, i10, i11, i12, i20, i21, i22;
        load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);

        const double fx = nx * i00 + ny * i10 + nz * i20;
        const double fy = nx * i01 + ny * i11 + nz * i21;
        const double fz = nx * i02 + ny * i12 + nz * i22;

        double sx = floor(fx);
        double sy = floor(fy);
        double sz = floor(fz);
        if ((fx - sx) >= 1.0) sx += 1.0;
        if ((fy - sy) >= 1.0) sy += 1.0;
        if ((fz - sz) >= 1.0) sz += 1.0;

        nx -= (sx * a0 + sy * b0 + sz * c0);
        ny -= (sx * a1 + sy * b1 + sz * c1);
        nz -= (sx * a2 + sy * b2 + sz * c2);

        X[i64 * 3 + 0] = nx;
        X[i64 * 3 + 1] = ny;
        X[i64 * 3 + 2] = nz;
    }
    X_REF[i64 * 3 + 0] = nx;
    X_REF[i64 * 3 + 1] = ny;
    X_REF[i64 * 3 + 2] = nz;
}

// ===========================================================================
// 17. Unique-Image S-System All-Pairs Builder (72 B, 128T / 4 Wave32 warps, GATE-capable)
//     Valid when all 3 perpendicular box heights h_d > 2 * (r_list + 1e-4) and
//     X is wrapped in [0, 1)^3. Reduces candidate pair tests by 27x vs 27-shift loop.
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_nblist_unique_image(
    const double* __restrict__ X,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    const double* __restrict__ R_LIST_SQ,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t CAP
) {
    if (GATE[0] == 0) return;
    const int32_t i = static_cast<int32_t>(blockIdx.x);
    if (i >= N) return;

    __shared__ __align__(16) int32_t counts_pingpong[2][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t nbr_row = i64 * static_cast<int64_t>(CAP);
    const double r_list_sq = R_LIST_SQ[0];
    const double xi = X[i64 * 3 + 0];
    const double yi = X[i64 * 3 + 1];
    const double zi = X[i64 * 3 + 2];

    double a0, a1, a2, b0, b1, b2, c0, c1, c2;
    load_mat3x3_safe(CELL, N, a0, a1, a2, b0, b1, b2, c0, c1, c2);
    double i00, i01, i02, i10, i11, i12, i20, i21, i22;
    load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);

    int32_t cnt = 0;
    for (int32_t j0 = 0; j0 < N; j0 += 128) {
        // Barrier in round q+1 retires readers from q before q+2 reuses this row.
        int32_t* s_wcnt = counts_pingpong[(j0 >> 7) & 1];
        const int32_t j = j0 + tid;
        bool keep = false;
        int32_t packed = 0;
        if (j < N && j != i) {
            const int64_t j64 = static_cast<int64_t>(j);
            const double ddx = X[j64 * 3 + 0] - xi;
            const double ddy = X[j64 * 3 + 1] - yi;
            const double ddz = X[j64 * 3 + 2] - zi;
            const double dfx = ddx * i00 + ddy * i10 + ddz * i20;
            const double dfy = ddx * i01 + ddy * i11 + ddz * i21;
            const double dfz = ddx * i02 + ddy * i12 + ddz * i22;
            const double sx = -floor(dfx + 0.5);
            const double sy = -floor(dfy + 0.5);
            const double sz = -floor(dfz + 0.5);
            const double rx = ddx + (sx * a0 + sy * b0 + sz * c0);
            const double ry = ddy + (sx * a1 + sy * b1 + sz * c1);
            const double rz = ddz + (sx * a2 + sy * b2 + sz * c2);
            const double r2 = rx * rx + ry * ry + rz * rz;
            if (r2 <= r_list_sq) {
                const int32_t sxi = clamp_i32(static_cast<int32_t>(sx) + 1, 0, 2);
                const int32_t syi = clamp_i32(static_cast<int32_t>(sy) + 1, 0, 2);
                const int32_t szi = clamp_i32(static_cast<int32_t>(sz) + 1, 0, 2);
                const int32_t sid = (sxi * 3 + syi) * 3 + szi;
                keep = true;
                packed = (j << 10) | sid;
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, keep ? 1 : 0);
        if (lane == 0) {
            s_wcnt[warp] = __popc(mask);
        }
        __syncthreads();

        const int32_t c0w = s_wcnt[0];
        const int32_t c1w = s_wcnt[1];
        const int32_t c2w = s_wcnt[2];
        const int32_t c3w = s_wcnt[3];
        const int32_t total_hit = c0w + c1w + c2w + c3w;
        if (total_hit > 0) {
            int32_t w_base = 0;
            if (warp > 0) w_base += c0w;
            if (warp > 1) w_base += c1w;
            if (warp > 2) w_base += c2w;
            if (keep) {
                const int32_t pos = cnt + w_base + static_cast<int32_t>(__popc(mask & lane_mask));
                if (pos < CAP) {
                    NBR[nbr_row + static_cast<int64_t>(pos)] = packed;
                }
            }
            cnt += total_hit;
        }
    }

    if (tid == 0) {
        if (cnt > CAP) {
            atomicMax(reinterpret_cast<int*>(ERR), static_cast<int>(cnt));
            cnt = CAP;
        }
        CNT[i] = cnt;
    }
}

// ===========================================================================
// 18. R1: Wrap + Save X_REF + Per-Block Cell Histogram (84 B, 256T, NCELLS <= 2048, GATE-capable)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_wrap_and_cell_hist(
    double* __restrict__ X,
    double* __restrict__ X_REF,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    int32_t* __restrict__ ATOM_CELL,
    int32_t* __restrict__ BLOCK_HIST,
    int32_t* __restrict__ GATE,
    int32_t* __restrict__ REB_CNT,
    int32_t N,
    int32_t NX,
    int32_t NY,
    int32_t NZ,
    int32_t DO_WRAP
) {
    // REB_CNT selects the boundary mode. GATE then points to all five status words.
    // R2 clears FLAG only after all R1 blocks have sampled the original decision.
    if (REB_CNT) {
        const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
        if (GATE[1] > 0) {
            if (leader) {
                GATE[3] = 0;
                if (GATE[0] < 4) GATE[0] = 4;
            }
            return;
        }
        const bool take = GATE[0] == 1;
        if (leader) {
            GATE[3] = int32_t(take);
            if (take) REB_CNT[0] += 1;
        }
        if (!take) return;
    } else if (GATE[0] == 0) return;
    const int32_t ncells = NX * NY * NZ;
    if (ncells <= 0 || ncells > 2048) return;

    __shared__ __align__(16) int32_t s_hist[2048];
    const int tid = static_cast<int>(threadIdx.x);
    for (int32_t c = tid; c < ncells; c += 256) {
        s_hist[c] = 0;
    }
    __syncthreads();

    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + static_cast<unsigned int>(tid));
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        double nx = X[i64 * 3 + 0];
        double ny = X[i64 * 3 + 1];
        double nz = X[i64 * 3 + 2];

        double i00, i01, i02, i10, i11, i12, i20, i21, i22;
        load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);

        if (DO_WRAP != 0) {
            double a0, a1, a2, b0, b1, b2, c0, c1, c2;
            load_mat3x3_safe(CELL, N, a0, a1, a2, b0, b1, b2, c0, c1, c2);
            const double fx0 = nx * i00 + ny * i10 + nz * i20;
            const double fy0 = nx * i01 + ny * i11 + nz * i21;
            const double fz0 = nx * i02 + ny * i12 + nz * i22;
            double sx = floor(fx0);
            double sy = floor(fy0);
            double sz = floor(fz0);
            if ((fx0 - sx) >= 1.0) sx += 1.0;
            if ((fy0 - sy) >= 1.0) sy += 1.0;
            if ((fz0 - sz) >= 1.0) sz += 1.0;
            nx -= (sx * a0 + sy * b0 + sz * c0);
            ny -= (sx * a1 + sy * b1 + sz * c1);
            nz -= (sx * a2 + sy * b2 + sz * c2);
            X[i64 * 3 + 0] = nx;
            X[i64 * 3 + 1] = ny;
            X[i64 * 3 + 2] = nz;
        }
        X_REF[i64 * 3 + 0] = nx;
        X_REF[i64 * 3 + 1] = ny;
        X_REF[i64 * 3 + 2] = nz;

        // Recompute fractional coords from exact stored Cartesian X (raw-fx clamp, #63 P0-2)
        const double fx = nx * i00 + ny * i10 + nz * i20;
        const double fy = nx * i01 + ny * i11 + nz * i21;
        const double fz = nx * i02 + ny * i12 + nz * i22;
        const int32_t cx = clamp_i32(static_cast<int32_t>(floor(fx * static_cast<double>(NX))), 0, NX - 1);
        const int32_t cy = clamp_i32(static_cast<int32_t>(floor(fy * static_cast<double>(NY))), 0, NY - 1);
        const int32_t cz = clamp_i32(static_cast<int32_t>(floor(fz * static_cast<double>(NZ))), 0, NZ - 1);
        const int32_t cid = (cx * NY + cy) * NZ + cz;
        ATOM_CELL[idx] = cid;
        atomicAdd(reinterpret_cast<int*>(s_hist + cid), 1);
    }
    __syncthreads();

    const int64_t row_off = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(ncells);
    for (int32_t c = tid; c < ncells; c += 256) {
        BLOCK_HIST[row_off + c] = s_hist[c];
    }
}

// ===========================================================================
// 19. R2: 1-CTA Exclusive Cell Prefix Scan + Per-Block Offsets + Clear Status (56 B, 256T, GATE-capable)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_cell_scan_offsets(
    const int32_t* __restrict__ BLOCK_HIST,
    int32_t* __restrict__ BLOCK_OFF,
    int32_t* __restrict__ CELL_OFF,
    int32_t* __restrict__ ERR,
    int32_t* __restrict__ FLAG,
    const int32_t* __restrict__ GATE,
    int32_t NBLOCKS,
    int32_t NCELLS
) {
    if (GATE[0] == 0) return;
    if (NCELLS <= 0 || NCELLS > 2048 || NBLOCKS <= 0) return;

    __shared__ __align__(16) int32_t s_tot[2048];
    __shared__ __align__(16) int32_t s_wsum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid == 0) {
        ERR[0] = 0;
        FLAG[0] = 0;
    }

    for (int32_t c = tid; c < NCELLS; c += 256) {
        int32_t run = 0;
        for (int32_t b = 0; b < NBLOCKS; ++b) {
            const int64_t idx = static_cast<int64_t>(b) * static_cast<int64_t>(NCELLS) + c;
            const int32_t h = BLOCK_HIST[idx];
            BLOCK_OFF[idx] = run;
            run += h;
        }
        s_tot[c] = run;
    }
    __syncthreads();

    const int32_t stride = (NCELLS + 255) >> 8;
    const int32_t c_lo = tid * stride;
    const int32_t c_hi = (c_lo + stride < NCELLS) ? (c_lo + stride) : NCELLS;
    int32_t my_sum = 0;
    for (int32_t c = c_lo; c < c_hi; ++c) {
        my_sum += s_tot[c];
    }

    // Exact Wave32 inclusive scan using 3-arg __shfl_sync (already silicon-verified on mp_31)
    int32_t w_inc = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int src = (lane >= off) ? (lane - off) : 0;
        const int32_t up = __shfl_sync(0xffffffffu, w_inc, src);
        if (lane >= off) w_inc += up;
    }
    if (lane == 31) {
        s_wsum[warp] = w_inc;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t wt = (lane < 8) ? s_wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int src = (lane >= off) ? (lane - off) : 0;
            const int32_t up = __shfl_sync(0xffffffffu, wt, src);
            if (lane >= off) wt += up;
        }
        if (lane < 8) {
            s_wsum[lane] = wt;
        }
    }
    __syncthreads();

    const int32_t warp_base = (warp > 0) ? s_wsum[warp - 1] : 0;
    int32_t my_base = warp_base + (w_inc - my_sum);
    for (int32_t c = c_lo; c < c_hi; ++c) {
        const int32_t v = s_tot[c];
        CELL_OFF[c] = my_base;
        my_base += v;
    }
    if (tid == 0) {
        CELL_OFF[NCELLS] = s_wsum[7];
    }
}

// ===========================================================================
// 20. R3: Bit-Deterministic Cell Scatter into Coalesced SoA CELL_X (68 B, 256T, GATE-capable)
//     Zero atomics, 480 B LMS; exact increasing atom-index order within every cell.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_cell_scatter_det_soa(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ BLOCK_OFF,
    const int32_t* __restrict__ CELL_OFF,
    int32_t* __restrict__ CELL_ATOMS,
    double* __restrict__ CELL_X_SOA,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t NCELLS,
    int32_t N_PAD
) {
    if (GATE[0] == 0) return;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int slot = scatter_slot(idx, N, NCELLS, ATOM_CELL, BLOCK_OFF, CELL_OFF);
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        const int64_t slot64 = static_cast<int64_t>(slot);
        const int64_t npad64 = static_cast<int64_t>(N_PAD);
        CELL_ATOMS[slot64] = idx;
        CELL_X_SOA[0 * npad64 + slot64] = X[i64 * 3 + 0];
        CELL_X_SOA[1 * npad64 + slot64] = X[i64 * 3 + 1];
        CELL_X_SOA[2 * npad64 + slot64] = X[i64 * 3 + 2];
    }
}

// ===========================================================================
// 21. R4: Fast Table-Driven SoA Cell-List Builder (116 B, 128T / 4 Wave32/CTA, 0 barriers, GATE-capable)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_cell_nblist_v2_fast(
    const double* __restrict__ X,
    const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ,
    const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ NBR_CELL_TBL,
    const int32_t* __restrict__ NBR_SHIFT_TBL,
    const int32_t* __restrict__ CELL_OFF,
    const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t N_PAD,
    int32_t CAP
) {
    if (GATE[0] == 0) return;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t i = static_cast<int32_t>(blockIdx.x * 4u + static_cast<unsigned int>(warp));
    if (i >= N) return;

    const uint32_t lane_mask = (1u << lane) - 1u;
    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t nbr_row = i64 * static_cast<int64_t>(CAP);
    const int64_t npad64 = static_cast<int64_t>(N_PAD);
    const double r_list_sq = R_LIST_SQ[0];
    const double xi = X[i64 * 3 + 0];
    const double yi = X[i64 * 3 + 1];
    const double zi = X[i64 * 3 + 2];

    const int64_t tbl_base = static_cast<int64_t>(ATOM_CELL[i]) * 27;
    const double* __restrict__ cx_plane = CELL_X_SOA;
    const double* __restrict__ cy_plane = CELL_X_SOA + npad64;
    const double* __restrict__ cz_plane = CELL_X_SOA + 2 * npad64;

    int32_t cnt = 0;
    for (int32_t k = 0; k < 27; ++k) {
        const int32_t cid = NBR_CELL_TBL[tbl_base + k];
        const int32_t lo = CELL_OFF[cid];
        const int32_t hi = CELL_OFF[cid + 1];
        if (lo >= hi) continue;

        const int32_t sid_c = NBR_SHIFT_TBL[tbl_base + k];
        const double shx = SHIFTS_27[sid_c * 3 + 0];
        const double shy = SHIFTS_27[sid_c * 3 + 1];
        const double shz = SHIFTS_27[sid_c * 3 + 2];

        for (int32_t p0 = lo; p0 < hi; p0 += 32) {
            const int32_t p = p0 + lane;
            bool keep = false;
            int32_t packed = 0;
            if (p < hi) {
                const int64_t p64 = static_cast<int64_t>(p);
                const int32_t j = CELL_ATOMS[p64];
                const double rx = (cx_plane[p64] - xi) + shx;
                const double ry = (cy_plane[p64] - yi) + shy;
                const double rz = (cz_plane[p64] - zi) + shz;
                const double r2 = rx * rx + ry * ry + rz * rz;
                if (j != i && r2 <= r_list_sq) {
                    keep = true;
                    packed = (j << 10) | sid_c;
                }
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, keep ? 1 : 0);
            if (mask != 0u) {
                if (keep) {
                    const int32_t pos = cnt + static_cast<int32_t>(__popc(mask & lane_mask));
                    if (pos < CAP) {
                        NBR[nbr_row + static_cast<int64_t>(pos)] = packed;
                    }
                }
                cnt += static_cast<int32_t>(__popc(mask));
            }
        }
    }

    if (lane == 0) {
        if (cnt > CAP) {
            atomicMax(reinterpret_cast<int*>(ERR), static_cast<int>(cnt));
            cnt = CAP;
        }
        CNT[i] = cnt;
    }
}

// ===========================================================================
// 22 & 23. Native 2-Kernel Morton State Permutation (156 B / 148 B, 256T)
//          Replaces 18 PyTorch index_select/copy_ launches + 9 temp allocs.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_gather_state_9(
    const int64_t* __restrict__ ORDER,
    const double* __restrict__ X,
    const double* __restrict__ V,
    const double* __restrict__ F,
    const int32_t* __restrict__ ATYPE,
    const double* __restrict__ MASS,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    const double* __restrict__ KE,
    double* __restrict__ X_TMP,
    double* __restrict__ V_TMP,
    double* __restrict__ F_TMP,
    int32_t* __restrict__ ATYPE_TMP,
    double* __restrict__ MASS_TMP,
    double* __restrict__ INV_MASS_TMP,
    double* __restrict__ SQRT_INVM_TMP,
    int64_t* __restrict__ PERM_TMP,
    double* __restrict__ KE_TMP,
    int32_t N
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    const int64_t i64 = static_cast<int64_t>(idx);
    const int64_t j64 = ORDER[i64];
    if (j64 < 0 || j64 >= static_cast<int64_t>(N)) return;
    X_TMP[i64 * 3 + 0] = X[j64 * 3 + 0];
    X_TMP[i64 * 3 + 1] = X[j64 * 3 + 1];
    X_TMP[i64 * 3 + 2] = X[j64 * 3 + 2];
    V_TMP[i64 * 3 + 0] = V[j64 * 3 + 0];
    V_TMP[i64 * 3 + 1] = V[j64 * 3 + 1];
    V_TMP[i64 * 3 + 2] = V[j64 * 3 + 2];
    F_TMP[i64 * 3 + 0] = F[j64 * 3 + 0];
    F_TMP[i64 * 3 + 1] = F[j64 * 3 + 1];
    F_TMP[i64 * 3 + 2] = F[j64 * 3 + 2];
    ATYPE_TMP[i64] = ATYPE[j64];
    MASS_TMP[i64] = MASS[j64];
    INV_MASS_TMP[i64] = INV_MASS[j64];
    SQRT_INVM_TMP[i64] = SQRT_INVM[j64];
    PERM_TMP[i64] = PERM[j64];
    KE_TMP[i64] = KE[j64];
}

extern "C" __global__ __launch_bounds__(256) void dpa4c_md_commit_state_9(
    const double* __restrict__ X_TMP,
    const double* __restrict__ V_TMP,
    const double* __restrict__ F_TMP,
    const int32_t* __restrict__ ATYPE_TMP,
    const double* __restrict__ MASS_TMP,
    const double* __restrict__ INV_MASS_TMP,
    const double* __restrict__ SQRT_INVM_TMP,
    const int64_t* __restrict__ PERM_TMP,
    const double* __restrict__ KE_TMP,
    double* __restrict__ X,
    double* __restrict__ V,
    double* __restrict__ F,
    int32_t* __restrict__ ATYPE,
    double* __restrict__ MASS,
    double* __restrict__ INV_MASS,
    double* __restrict__ SQRT_INVM,
    int64_t* __restrict__ PERM,
    double* __restrict__ KE,
    int32_t N
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    if (idx >= N) return;
    const int64_t i64 = static_cast<int64_t>(idx);
    X[i64 * 3 + 0] = X_TMP[i64 * 3 + 0];
    X[i64 * 3 + 1] = X_TMP[i64 * 3 + 1];
    X[i64 * 3 + 2] = X_TMP[i64 * 3 + 2];
    V[i64 * 3 + 0] = V_TMP[i64 * 3 + 0];
    V[i64 * 3 + 1] = V_TMP[i64 * 3 + 1];
    V[i64 * 3 + 2] = V_TMP[i64 * 3 + 2];
    F[i64 * 3 + 0] = F_TMP[i64 * 3 + 0];
    F[i64 * 3 + 1] = F_TMP[i64 * 3 + 1];
    F[i64 * 3 + 2] = F_TMP[i64 * 3 + 2];
    ATYPE[i64] = ATYPE_TMP[i64];
    MASS[i64] = MASS_TMP[i64];
    INV_MASS[i64] = INV_MASS_TMP[i64];
    SQRT_INVM[i64] = SQRT_INVM_TMP[i64];
    PERM[i64] = PERM_TMP[i64];
    KE[i64] = KE_TMP[i64];
}

// ===========================================================================
// 24. In-Graph Device Rebuild Gate (32 B, 32T, grid=1)
//     Latches predictive flag==1 into GATE=1 (clearing FLAG=0 & counting rebuild);
//     preserves sticky flag>=2 or escalates CAP overflow ERR>0 -> FLAG=4 with GATE=0.
// ===========================================================================
extern "C" __global__ __launch_bounds__(32) void dpa4c_md_gate_rebuild(
    int32_t* __restrict__ FLAG,
    int32_t* __restrict__ GATE,
    const int32_t* __restrict__ ERR,
    int32_t* __restrict__ REB_CNT
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t err = ERR[0];
        const int32_t fl = FLAG[0];
        if (err > 0) {
            if (fl < 4) FLAG[0] = 4;
            GATE[0] = 0;
        } else if (fl == 1) {
            GATE[0] = 1;
            FLAG[0] = 0;
            REB_CNT[0] += 1;
        } else {
            GATE[0] = 0;
        }
    }
}

// ===========================================================================
// 25. End-of-Super-Graph CAP Overflow Latch (16 B, 32T, grid=1)
//     Ensures any in-graph CAP overflow (ERR>0) escalates sticky FLAG to >=4.
// ===========================================================================
extern "C" __global__ __launch_bounds__(32) void dpa4c_md_latch_err_to_flag(
    int32_t* __restrict__ FLAG,
    const int32_t* __restrict__ ERR
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (ERR[0] > 0 && FLAG[0] < 4) {
            FLAG[0] = 4;
        }
    }
}

// ===========================================================================
// 26. 4-in-1 Fused In-Graph Segment Boundary for Small Unique-Image Systems
//     (N <= 256, e.g. G06-S N=144 & A08-S N=256; 144 B args, 1 CTA x 256T, 6,148 B LDS)
//     Collapses: gate_rebuild + wrap_and_clear + nblist_unique_image + baoab_step1
//     into ONE single launch (4 -> 1). X_OUT may alias X_IN (no __restrict__ on them!).
//     GEOM_F64[0..8] = CELL, GEOM_F64[9..17] = INV_CELL, GEOM_F64[18] = R_LIST_SQ.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_gated_rebuild_and_baoab_s1_small(
    double* X_IN,
    double* X_OUT,
    double* __restrict__ X_REF,
    double* __restrict__ V,
    const double* __restrict__ F,
    const double* __restrict__ INV_MASS,
    const double* __restrict__ SQRT_INVM,
    const int64_t* __restrict__ PERM,
    const double* __restrict__ PARAMS,
    const int64_t* __restrict__ SEED_I64,
    const int32_t* __restrict__ RNG_STEP,
    int32_t* __restrict__ FLAG,
    const double* __restrict__ GEOM_F64,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    int32_t* __restrict__ REB_CNT,
    int32_t N,
    int32_t CAP
) {
    __shared__ __align__(16) int32_t s_gate;
    __shared__ __align__(16) double s_x[256];
    __shared__ __align__(16) double s_y[256];
    __shared__ __align__(16) double s_z[256];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const int32_t err = ERR[0];
        const int32_t fl = FLAG[0];
        if (err > 0) {
            if (fl < 4) FLAG[0] = 4;
            s_gate = 0;
        } else if (fl == 1) {
            s_gate = 1;
            FLAG[0] = 0;
            ERR[0] = 0;
            REB_CNT[0] += 1;
        } else {
            s_gate = 0;
        }
    }
    __syncthreads();

    const int32_t do_rebuild = s_gate;
    double xi = 0.0, yi = 0.0, zi = 0.0;
    double rx0 = 0.0, ry0 = 0.0, rz0 = 0.0;

    if (do_rebuild != 0) {
        const double a0 = GEOM_F64[0], a1 = GEOM_F64[1], a2 = GEOM_F64[2];
        const double b0 = GEOM_F64[3], b1 = GEOM_F64[4], b2 = GEOM_F64[5];
        const double c0 = GEOM_F64[6], c1 = GEOM_F64[7], c2 = GEOM_F64[8];
        const double i00 = GEOM_F64[9],  i01 = GEOM_F64[10], i02 = GEOM_F64[11];
        const double i10 = GEOM_F64[12], i11 = GEOM_F64[13], i12 = GEOM_F64[14];
        const double i20 = GEOM_F64[15], i21 = GEOM_F64[16], i22 = GEOM_F64[17];
        const double r_list_sq = GEOM_F64[18];

        if (tid < N) {
            const int64_t i64 = static_cast<int64_t>(tid);
            double nx = X_IN[i64 * 3 + 0];
            double ny = X_IN[i64 * 3 + 1];
            double nz = X_IN[i64 * 3 + 2];

            const double fx = nx * i00 + ny * i10 + nz * i20;
            const double fy = nx * i01 + ny * i11 + nz * i21;
            const double fz = nx * i02 + ny * i12 + nz * i22;

            double sx = floor(fx);
            double sy = floor(fy);
            double sz = floor(fz);
            if ((fx - sx) >= 1.0) sx += 1.0;
            if ((fy - sy) >= 1.0) sy += 1.0;
            if ((fz - sz) >= 1.0) sz += 1.0;

            nx -= (sx * a0 + sy * b0 + sz * c0);
            ny -= (sx * a1 + sy * b1 + sz * c1);
            nz -= (sx * a2 + sy * b2 + sz * c2);

            X_IN[i64 * 3 + 0] = nx;
            X_IN[i64 * 3 + 1] = ny;
            X_IN[i64 * 3 + 2] = nz;
            X_REF[i64 * 3 + 0] = nx;
            X_REF[i64 * 3 + 1] = ny;
            X_REF[i64 * 3 + 2] = nz;

            s_x[tid] = nx;
            s_y[tid] = ny;
            s_z[tid] = nz;
            xi = nx; yi = ny; zi = nz;
            rx0 = nx; ry0 = ny; rz0 = nz;
        }
        __syncthreads();

        if (tid < N) {
            const int64_t i64 = static_cast<int64_t>(tid);
            const int64_t nbr_row = i64 * static_cast<int64_t>(CAP);
            int32_t cnt = 0;
            for (int32_t j = 0; j < N; ++j) {
                if (j == tid) continue;
                const double ddx = s_x[j] - xi;
                const double ddy = s_y[j] - yi;
                const double ddz = s_z[j] - zi;
                const double dfx = ddx * i00 + ddy * i10 + ddz * i20;
                const double dfy = ddx * i01 + ddy * i11 + ddz * i21;
                const double dfz = ddx * i02 + ddy * i12 + ddz * i22;
                const double sx = -floor(dfx + 0.5);
                const double sy = -floor(dfy + 0.5);
                const double sz = -floor(dfz + 0.5);
                const double rx = ddx + (sx * a0 + sy * b0 + sz * c0);
                const double ry = ddy + (sx * a1 + sy * b1 + sz * c1);
                const double rz = ddz + (sx * a2 + sy * b2 + sz * c2);
                if (rx * rx + ry * ry + rz * rz <= r_list_sq) {
                    const int32_t sxi = clamp_i32(static_cast<int32_t>(sx) + 1, 0, 2);
                    const int32_t syi = clamp_i32(static_cast<int32_t>(sy) + 1, 0, 2);
                    const int32_t szi = clamp_i32(static_cast<int32_t>(sz) + 1, 0, 2);
                    const int32_t sid = (sxi * 3 + syi) * 3 + szi;
                    if (cnt < CAP) {
                        NBR[nbr_row + static_cast<int64_t>(cnt)] = (j << 10) | sid;
                    }
                    cnt += 1;
                }
            }
            if (cnt > CAP) {
                atomicMax(reinterpret_cast<int*>(ERR), static_cast<int>(cnt));
                cnt = CAP;
            }
            CNT[i64] = cnt;
        }
        __syncthreads();
    } else if (tid < N) {
        const int64_t i64 = static_cast<int64_t>(tid);
        xi = X_IN[i64 * 3 + 0];
        yi = X_IN[i64 * 3 + 1];
        zi = X_IN[i64 * 3 + 2];
        rx0 = X_REF[i64 * 3 + 0];
        ry0 = X_REF[i64 * 3 + 1];
        rz0 = X_REF[i64 * 3 + 2];
    }

    // Phase 3: Unconditional BAOAB Step 1 (B -> A -> O -> A + half-skin check, SUB_STEP = 0)
    int fl = 0;
    if (tid < N) {
        const int64_t i64 = static_cast<int64_t>(tid);
        const int pstride = 1 + (N >> 16);
        const double half_dt = PARAMS[1 * pstride];
        const double half_dt_ftm2v = PARAMS[2 * pstride];
        const double c1 = PARAMS[3 * pstride];
        const double c2_pref = PARAMS[4 * pstride];
        const double half_skin_sq = PARAMS[6];

        const double k = half_dt_ftm2v * INV_MASS[i64];
        const double c2 = c2_pref * SQRT_INVM[i64];

        const double v1x = V[i64 * 3 + 0] + k * F[i64 * 3 + 0];
        const double v1y = V[i64 * 3 + 1] + k * F[i64 * 3 + 1];
        const double v1z = V[i64 * 3 + 2] + k * F[i64 * 3 + 2];

        const uint32_t step_u32 = static_cast<uint32_t>(RNG_STEP[0]);
        double gx, gy, gz;
        philox4x32_10_gauss3(PERM[i64], step_u32, SEED_I64[0], SEED_I64[1], gx, gy, gz);

        const double v2x = c1 * v1x + c2 * gx;
        const double v2y = c1 * v1y + c2 * gy;
        const double v2z = c1 * v1z + c2 * gz;

        const double x = xi + half_dt * (v1x + v2x);
        const double y = yi + half_dt * (v1y + v2y);
        const double z = zi + half_dt * (v1z + v2z);

        X_OUT[i64 * 3 + 0] = x;
        X_OUT[i64 * 3 + 1] = y;
        X_OUT[i64 * 3 + 2] = z;
        V[i64 * 3 + 0] = v2x;
        V[i64 * 3 + 1] = v2y;
        V[i64 * 3 + 2] = v2z;

        const double dx = x - rx0;
        const double dy = y - ry0;
        const double dz = z - rz0;
        const double d2 = dx * dx + dy * dy + dz * dz;
        const double v2 = v2x * v2x + v2y * v2y + v2z * v2z;
        if (is_nonfinite_f64(d2) || is_nonfinite_f64(v2)) {
            fl = 3;
        } else if (d2 >= half_skin_sq) {
            fl = 2;
        }
    }
    fl = warp_max_i32(fl);
    if ((tid & 31) == 0 && fl > 0) {
        atomicMax(reinterpret_cast<int*>(FLAG), fl);
    }
}

// ===========================================================================
// 27. 2-in-1 Fused Gate + Strided Wrap & Clear (60 B args, 1 CTA x 256T, 4 B LDS)
//     Collapses gate_rebuild + wrap_and_clear for non-cell systems (e.g. A01-S N=576).
//     GEOM_F64[0..8] = CELL, GEOM_F64[9..17] = INV_CELL.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_gate_and_wrap_clear(
    double* __restrict__ X,
    double* __restrict__ X_REF,
    const double* __restrict__ GEOM_F64,
    int32_t* __restrict__ ERR,
    int32_t* __restrict__ FLAG,
    int32_t* __restrict__ GATE,
    int32_t* __restrict__ REB_CNT,
    int32_t N
) {
    __shared__ __align__(16) int32_t s_gate;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const int32_t err = ERR[0];
        const int32_t fl = FLAG[0];
        if (err > 0) {
            if (fl < 4) FLAG[0] = 4;
            GATE[0] = 0;
            s_gate = 0;
        } else if (fl == 1) {
            GATE[0] = 1;
            FLAG[0] = 0;
            ERR[0] = 0;
            REB_CNT[0] += 1;
            s_gate = 1;
        } else {
            GATE[0] = 0;
            s_gate = 0;
        }
    }
    __syncthreads();
    if (s_gate == 0) return;

    const double a0 = GEOM_F64[0], a1 = GEOM_F64[1], a2 = GEOM_F64[2];
    const double b0 = GEOM_F64[3], b1 = GEOM_F64[4], b2 = GEOM_F64[5];
    const double c0 = GEOM_F64[6], c1 = GEOM_F64[7], c2 = GEOM_F64[8];
    const double i00 = GEOM_F64[9],  i01 = GEOM_F64[10], i02 = GEOM_F64[11];
    const double i10 = GEOM_F64[12], i11 = GEOM_F64[13], i12 = GEOM_F64[14];
    const double i20 = GEOM_F64[15], i21 = GEOM_F64[16], i22 = GEOM_F64[17];

    for (int64_t i64 = static_cast<int64_t>(tid); i64 < static_cast<int64_t>(N); i64 += 256) {
        double nx = X[i64 * 3 + 0];
        double ny = X[i64 * 3 + 1];
        double nz = X[i64 * 3 + 2];

        const double fx = nx * i00 + ny * i10 + nz * i20;
        const double fy = nx * i01 + ny * i11 + nz * i21;
        const double fz = nx * i02 + ny * i12 + nz * i22;

        double sx = floor(fx);
        double sy = floor(fy);
        double sz = floor(fz);
        if ((fx - sx) >= 1.0) sx += 1.0;
        if ((fy - sy) >= 1.0) sy += 1.0;
        if ((fz - sz) >= 1.0) sz += 1.0;

        nx -= (sx * a0 + sy * b0 + sz * c0);
        ny -= (sx * a1 + sy * b1 + sz * c1);
        nz -= (sx * a2 + sy * b2 + sz * c2);

        X[i64 * 3 + 0] = nx;
        X[i64 * 3 + 1] = ny;
        X[i64 * 3 + 2] = nz;
        X_REF[i64 * 3 + 0] = nx;
        X_REF[i64 * 3 + 1] = ny;
        X_REF[i64 * 3 + 2] = nz;
    }
}

// ===========================================================================
// 28. Reverse-Edge Slot Map Builder (60 B args, 128T / 4 Wave32 warps, 0 B LDS, GATE-capable)
//     Builds exact involution `REV_SLOT[i, p] = j * CAP + p_rev` where
//     `NBR[j, p_rev] == (i << 10) | OPP_SHIFT[sid]` for every edge `p < CNT[i]`.
//     Handles self-images (`i == j`) and arbitrary triclinic shift tables identically.
//     Fail-closed: if `0 < ERR[0] < 0x40000000` (CAP overflow), zeros `CNT[i] = 0` without
//     clobbering `ERR[0]` so outer rollback triggers and speculative steps never consume stale `rev_slot`;
//     if any valid edge lacks a unique reverse edge, writes `-1` and sets `ERR[0] = 0x40000000`.
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_build_rev_slot(
    const int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    const int32_t* __restrict__ OPP_SHIFT,
    int32_t* __restrict__ REV_SLOT,
    int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t NS,
    int32_t CAP
) {
    if (GATE[0] == 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int32_t i = static_cast<int32_t>(blockIdx.x) * 4 + wid;
    if (i >= N) return;

    const int32_t pre_err = ERR[0];
    if (pre_err > 0 && pre_err < 0x40000000) {
        if (lane == 0) CNT[i] = 0;
        return;
    }

    int32_t n_i = CNT[i];
    if (n_i <= 0) return;
    if (n_i > CAP) n_i = CAP;

    const int64_t row_i = static_cast<int64_t>(i) * static_cast<int64_t>(CAP);

    for (int32_t p0 = 0; p0 < n_i; p0 += 32) {
        const int32_t p_mine = p0 + lane;
        const int32_t pk_mine = (p_mine < n_i) ? NBR[row_i + static_cast<int64_t>(p_mine)] : 0;
        int32_t batch = n_i - p0;
        if (batch > 32) batch = 32;
        int32_t rev_mine = -1;

        for (int32_t k = 0; k < batch; ++k) {
            const int32_t pk = __shfl_sync(0xffffffffu, pk_mine, k);
            const int32_t j = pk >> 10;
            const int32_t sid = pk & 1023;
            const int32_t opp_sid = (pk >= 0 && static_cast<uint32_t>(sid) < static_cast<uint32_t>(NS))
                                  ? OPP_SHIFT[sid] : -1;
            const int32_t target = (i << 10) | opp_sid;
            int32_t found_slot = -1;

            if (pk >= 0 && static_cast<uint32_t>(j) < static_cast<uint32_t>(N) && opp_sid >= 0) {
                int32_t cnt_j = CNT[j];
                if (cnt_j > CAP) cnt_j = CAP;
                const int64_t row_j = static_cast<int64_t>(j) * static_cast<int64_t>(CAP);
                int32_t match_count = 0;
                for (int32_t q0 = 0; q0 < cnt_j; q0 += 32) {
                    const int32_t q = q0 + lane;
                    const int match = (q < cnt_j && NBR[row_j + static_cast<int64_t>(q)] == target) ? 1 : 0;
                    const uint32_t mask = __ballot_sync(0xffffffffu, match);
                    if (mask != 0u) {
                        const int32_t pop = static_cast<int32_t>(__popc(mask));
                        match_count += pop;
                        if (match_count == 1) {
                            const uint32_t lsb = mask & (0u - mask);
                            const int32_t bit = static_cast<int32_t>(__popc(lsb - 1u));
                            found_slot = j * CAP + (q0 + bit);
                        } else {
                            found_slot = -1;
                            break;
                        }
                    }
                }
                if (match_count != 1) {
                    found_slot = -1;
                }
            }
            if (lane == k) {
                rev_mine = found_slot;
            }
        }

        if (p_mine < n_i) {
            REV_SLOT[row_i + static_cast<int64_t>(p_mine)] = rev_mine;
            if (rev_mine < 0) {
                atomicMax(reinterpret_cast<int*>(ERR), 0x40000000);
            }
        }
    }
}

// R1..R3 are the native deterministic histogram, scan and scatter.
// Only the traversal bounds in R4 change. Each run has exactly one shift.
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_cell_nblist_v2_runs(
    const double* __restrict__ X,
    const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ,
    const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF,
    const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF,
    const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA,
    int32_t* __restrict__ NBR,
    int32_t* __restrict__ CNT,
    int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t N_PAD,
    int32_t CAP
) {
    if (GATE[0] == 0) return;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t i = static_cast<int32_t>(blockIdx.x * 4u + static_cast<unsigned int>(warp));
    if (i >= N) return;

    const uint32_t lane_mask = (1u << lane) - 1u;
    const int64_t i64 = static_cast<int64_t>(i);
    const int64_t nbr_row = i64 * static_cast<int64_t>(CAP);
    const int64_t npad64 = static_cast<int64_t>(N_PAD);
    const double r_list_sq = R_LIST_SQ[0];
    const double xi = X[i64 * 3 + 0];
    const double yi = X[i64 * 3 + 1];
    const double zi = X[i64 * 3 + 2];

    const int32_t cell = ATOM_CELL[i];
    const double* __restrict__ cx_plane = CELL_X_SOA;
    const double* __restrict__ cy_plane = CELL_X_SOA + npad64;
    const double* __restrict__ cz_plane = CELL_X_SOA + 2 * npad64;

    int32_t cnt = 0;
    const int32_t stop = RUN_OFF[cell+1];
    for (int32_t k = RUN_OFF[cell]; k < stop; ++k) {
        const int32_t lo = CELL_OFF[RUNS[3*k]];
        const int32_t hi = CELL_OFF[RUNS[3*k+1]];
        if (lo >= hi) continue;
        const int32_t sid_c = RUNS[3*k+2];
        const double shx = SHIFTS_27[sid_c * 3 + 0];
        const double shy = SHIFTS_27[sid_c * 3 + 1];
        const double shz = SHIFTS_27[sid_c * 3 + 2];

        for (int32_t p0 = lo; p0 < hi; p0 += 32) {
            const int32_t p = p0 + lane;
            bool keep = false;
            int32_t packed = 0;
            if (p < hi) {
                const int64_t p64 = static_cast<int64_t>(p);
                const int32_t j = CELL_ATOMS[p64];
                const double rx = (cx_plane[p64] - xi) + shx;
                const double ry = (cy_plane[p64] - yi) + shy;
                const double rz = (cz_plane[p64] - zi) + shz;
                const double r2 = rx * rx + ry * ry + rz * rz;
                if (j != i && r2 <= r_list_sq) {
                    keep = true;
                    packed = (j << 10) | sid_c;
                }
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, keep ? 1 : 0);
            if (mask != 0u) {
                if (keep) {
                    const int32_t pos = cnt + static_cast<int32_t>(__popc(mask & lane_mask));
                    if (pos < CAP) {
                        NBR[nbr_row + static_cast<int64_t>(pos)] = packed;
                    }
                }
                cnt += static_cast<int32_t>(__popc(mask));
            }
        }
    }

    if (lane == 0) {
        if (cnt > CAP) {
            atomicMax(reinterpret_cast<int*>(ERR), static_cast<int>(cnt));
            cnt = CAP;
        }
        CNT[i] = cnt;
    }
}
#endif

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 3 || DPA4C_GROUP == 4
// W16. FP32 screening leaves the cutoff shell and ambiguous periodic
// images to the original FP64 distance and nearest-image expressions.
namespace {
#define DEVICE static __device__ __forceinline__

static_assert(sizeof(float4) == 16 && alignof(float4) >= 16, "packed coordinate ABI");

template<class T> struct XYZ { T x, y, z; };
using F3 = XYZ<float>;
using D3 = XYZ<double>;

DEVICE D3 xyz(const double* p, int i) {
    return {p[3*i], p[3*i+1], p[3*i+2]};
}

DEVICE F3 narrow(D3 a) {
    return {float(a.x), float(a.y), float(a.z)};
}

struct Shell { float lo, hi; };

DEVICE Shell shell(double cutoff2) {
    #pragma clang fp contract(off)
    const float r = sqrtf(float(cutoff2));
    const float lo = r - 0.002f, hi = r + 0.002f;
    return {lo*lo, hi*hi};
}

DEVICE float distance2(F3 a, F3 b, F3 shift) {
    #pragma clang fp contract(off)
    const float x = (b.x-a.x) + shift.x;
    const float y = (b.y-a.y) + shift.y;
    const float z = (b.z-a.z) + shift.z;
    return x*x + y*y + z*z;
}

// Preserve the exact expression and contraction policy of the production controls.
DEVICE double distance2(D3 a, D3 b, D3 shift) {
    const double x = (b.x-a.x) + shift.x;
    const double y = (b.y-a.y) + shift.y;
    const double z = (b.z-a.z) + shift.z;
    return x*x + y*y + z*z;
}

// Every lane participates. Keep counting after CAP and leave row tails untouched.
template<bool Owner = false, bool Pack = false>
DEVICE void append(int i, int j, int sid, int& count, int* nbr, int cap, int lane,
                   int* nbr_slot = nullptr, int* in_cnt = nullptr, int* status = nullptr,
                   int gated = 0, const int32_t* TYPE = nullptr, int NTYPES = 0, int n = 0) {
    const unsigned mask = __ballot_sync(0xffffffffu, j >= 0);
    if (!mask) return;
    const int pos = count + __popc(mask & ((1u << lane) - 1u));
    count += __popc(mask);
    if (j < 0 || pos >= cap) return;
    const int64_t at = int64_t(i) * cap + pos;
    const uint32_t raw = (uint32_t(j) << 10) | uint32_t(sid);
    nbr[at] = int(raw);
    if constexpr (Owner) {
        constexpr int MAIL_CAP = 64, NO_SLOT = 127;
        const bool own = (i < j) ^ ((i ^ j) & 1);
        int slot = NO_SLOT;
        // Only in-cap hits get a species lookup. Never dereference a bad atom ID.
        bool bad = j >= 16384 || uint32_t(sid) >= (Pack ? 32u : 1024u);
        uint32_t meta = raw & 0x00ffffffu;
        if constexpr (Pack) {
            bad |= j >= n || uint32_t(NTYPES) > 4u;
            const int tj = bad ? 0 : TYPE[j];
            bad |= uint32_t(tj) >= uint32_t(NTYPES);
            meta = (raw & 0x00fffc1fu) | ((uint32_t(tj) & 3u) << 5);
        }
        if (bad) {
            atomicMax(&status[2], 1);
            if (gated) atomicMax(&status[0], 4);
        } else if (own) {
            slot = atomicAdd(in_cnt + j, 1);
            if (uint32_t(slot) >= MAIL_CAP) {
                atomicMax(&status[2], 2);
                if (gated) atomicMax(&status[0], 4);
                slot = NO_SLOT;
            }
        }
        nbr_slot[at] = int((uint32_t(slot) << 24) | meta);
    }
}

DEVICE void finish(int i, int count, int* cnt, int* err, int cap, int lane) {
    if (lane == 0) {
        if (count > cap) atomicMax(err, count);
        cnt[i] = count > cap ? cap : count;
    }
}
typedef float Packed4 __attribute__((ext_vector_type(4), aligned(16), may_alias));
DEVICE bool cell_hit(F3 a, Packed4 b, F3 shift, Shell cut, const double* x, int i,
                     const double* soa, int p, int pad, D3 shift64, double cutoff2) {
    const float r2 = distance2(a, {b.x, b.y, b.z}, shift);
    if (r2 > cut.hi) return false;
    if (r2 <= cut.lo) return true;
    const D3 b64 = {soa[p], soa[pad+p], soa[2*pad+p]};
    return distance2(xyz(x, i), b64, shift64) <= cutoff2;
}

// A shift id in [0,26] is an accepted image. -1 rejects and -2 requires
// recomputing both the image and the cutoff decision from the original doubles.
template<class T> struct Matrix { XYZ<T> a, b, c; };
using M64 = Matrix<double>;
using M32 = Matrix<float>;

DEVICE M32 matrix32(M64 m) {
    return {narrow(m.a), narrow(m.b), narrow(m.c)};
}

DEVICE M64 matrix64(const double* p, int n) {
    M64 m;
    load_mat3x3_safe(p, n, m.a.x, m.a.y, m.a.z, m.b.x, m.b.y, m.b.z, m.c.x, m.c.y, m.c.z);
    return m;
}

DEVICE F3 transform(F3 d, M32 m) {
    #pragma clang fp contract(off)
    return {d.x*m.a.x + d.y*m.b.x + d.z*m.c.x,
            d.x*m.a.y + d.y*m.b.y + d.z*m.c.y,
            d.x*m.a.z + d.y*m.b.z + d.z*m.c.z};
}

DEVICE D3 transform(D3 d, M64 m) {
    return {d.x*m.a.x + d.y*m.b.x + d.z*m.c.x,
            d.x*m.a.y + d.y*m.b.y + d.z*m.c.y,
            d.x*m.a.z + d.y*m.b.z + d.z*m.c.z};
}

DEVICE int image_id(int x, int y, int z) {
    return (clamp_i32(x+1,0,2)*3 + clamp_i32(y+1,0,2))*3 + clamp_i32(z+1,0,2);
}

DEVICE int image_probe(F3 a, F3 b, M32 cell, M32 inv, Shell cut) {
    #pragma clang fp contract(off)
    const F3 f = transform({b.x-a.x, b.y-a.y, b.z-a.z}, inv);
    const F3 s = {-roundf(f.x), -roundf(f.y), -roundf(f.z)};
    if (fabsf(f.x+s.x) > 0.499f || fabsf(f.y+s.y) > 0.499f || fabsf(f.z+s.z) > 0.499f)
        return -2;
    const float r2 = distance2(a, b, transform(s, cell));
    if (r2 > cut.hi) return -1;
    if (r2 <= cut.lo) return image_id(int(s.x), int(s.y), int(s.z));
    return -2;
}

DEVICE int image_exact(D3 a, D3 b, M64 cell, M64 inv, double cutoff2) {
    const D3 f = transform({b.x-a.x, b.y-a.y, b.z-a.z}, inv);
    const D3 s = {-floor(f.x+0.5), -floor(f.y+0.5), -floor(f.z+0.5)};
    if (distance2(a, b, transform(s, cell)) <= cutoff2)
        return image_id(int(s.x), int(s.y), int(s.z));
    return -1;
}

#undef DEVICE
} // namespace

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 3
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_cell_scatter_det_soa_xj(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ BLOCK_OFF,
    const int32_t* __restrict__ CELL_OFF,
    int32_t* __restrict__ CELL_ATOMS,
    double* __restrict__ CELL_X_SOA,
    float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ IN_CNT,
    int32_t* __restrict__ SLOT_ERR,
    const int32_t* __restrict__ GATE,
    int32_t N,
    int32_t NCELLS,
    int32_t N_PAD
) {
    if (GATE[0] == 0) return;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int slot = scatter_slot(idx, N, NCELLS, ATOM_CELL, BLOCK_OFF, CELL_OFF);
    // R4 reserves slots only after this launch has completed.
    if (SLOT_ERR && idx == 0) SLOT_ERR[0] = 0;
    if (IN_CNT && idx < N) IN_CNT[idx] = 0;
    if (idx < N) {
        const int64_t i64 = static_cast<int64_t>(idx);
        const int64_t slot64 = static_cast<int64_t>(slot);
        const int64_t npad64 = static_cast<int64_t>(N_PAD);
        CELL_ATOMS[slot64] = idx;
        const double x = X[i64 * 3], y = X[i64 * 3 + 1], z = X[i64 * 3 + 2];
        CELL_X_SOA[slot64] = x;
        CELL_X_SOA[npad64 + slot64] = y;
        CELL_X_SOA[2 * npad64 + slot64] = z;
        reinterpret_cast<Packed4*>(CELL_XJ_F32)[slot64] =
            Packed4{float(x), float(y), float(z), __int_as_float(idx)};
    }
}

template<bool Owner>
static __device__ __forceinline__ void cell_runs_f32(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA, const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ NBR_SLOT,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t N_PAD, int32_t CAP, int32_t GATED
) {
    constexpr int Rows = 1;
    int* err = Owner ? &STATUS[1] : STATUS;
    const int lane = threadIdx.x & 31;
    const int base = Rows * (blockIdx.x * 4 + (threadIdx.x >> 5));
    if (base >= N) return;
    const int stop = base + Rows < N ? base + Rows : N;
    const double cutoff2 = R_LIST_SQ[0];
    const Shell cut = shell(cutoff2);
    const auto* packed = reinterpret_cast<const Packed4*>(CELL_XJ_F32);

    // Split only at cell boundaries. CELL_OFF skips empty cells, and every
    // sub-group has one common shift and one packed load per candidate lane.
    for (int first = base; first < stop; ) {
        const int cell = ATOM_CELL[CELL_ATOMS[first]];
        const int end = Rows > 1 && CELL_OFF[cell+1] < stop ? CELL_OFF[cell+1] : stop;
        int id[Rows], count[Rows] = {};
        F3 center[Rows];
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            if (first+t < end) {
                id[t] = CELL_ATOMS[first+t];
                center[t] = narrow(xyz(X, id[t]));
            }
        }
        const int last = RUN_OFF[cell+1];
        for (int k = RUN_OFF[cell]; k < last; ++k) {
            const int lo = CELL_OFF[RUNS[3*k]], hi = CELL_OFF[RUNS[3*k+1]];
            if (lo >= hi) continue;
            const int sid = RUNS[3*k+2];
            const D3 shift64 = xyz(SHIFTS_27, sid);
            const F3 shift = narrow(shift64);
            #pragma unroll 1
            for (int p0 = lo; p0 < hi; p0 += 32) {
                const int p = p0 + lane;
                const Packed4 b = p < hi ? packed[p] : Packed4{};
                const int j = __float_as_int(b.w);
                #pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    if (first+t < end) {
                        const int i = id[t];
                        const bool keep = p < hi && j != i &&
                            cell_hit(center[t], b, shift, cut, X, i, CELL_X_SOA, p,
                                     N_PAD, shift64, cutoff2);
                        append<Owner>(i, keep ? j : -1, sid, count[t], NBR, CAP, lane,
                                      NBR_SLOT, IN_CNT, STATUS, GATED);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < Rows; ++t)
            if (first+t < end) finish(id[t], count[t], CNT, err, CAP, lane);
        first = end;
    }
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_md_cell_nblist_v2_runs_f32(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA, const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE, int32_t N, int32_t N_PAD, int32_t CAP
) {
    if (!GATE[0]) return;
    cell_runs_f32<false>(X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF,
                         CELL_ATOMS, CELL_X_SOA, CELL_XJ_F32, NBR, CNT, nullptr, nullptr, ERR,
                         N, N_PAD, CAP, 0);
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_md_nblist_unique_image_f32(
    const double* __restrict__ X, const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL, const double* __restrict__ R_LIST_SQ,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE, int32_t N, int32_t CAP
) {
    constexpr int Rows = 1;
    if (!GATE[0]) return;
    constexpr int Warps = 4;
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.x * (Warps*Rows) + (threadIdx.x >> 5);
    if (first >= N) return;
    const M64 cell = matrix64(CELL,N), inv = matrix64(INV_CELL,N);
    const M32 cf = matrix32(cell), vf = matrix32(inv);
    const double cutoff2 = R_LIST_SQ[0];
    const Shell cut = shell(cutoff2);
    // Runtime unit guard like load_mat3x3_safe, to prevent LSO burst loads.
    const int pitch = Warps + (N >> 30);
    for (int base = first; base < N; base += N) {
        F3 center[Rows];
        int count[Rows] = {};
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const int i = base + pitch*t;
            if (i < N) center[t] = narrow(xyz(X,i));
        }
        #pragma unroll 1
        for (int j0 = 0; j0 < N; j0 += 32) {
            const int j = j0 + lane;
            const D3 b = j < N ? xyz(X,j) : D3{};
            const F3 bf = narrow(b);
            #pragma unroll
            for (int t = 0; t < Rows; ++t) {
                const int i = base + pitch*t;
                if (i < N) {
                    int sid = -1;
                    if (j < N && j != i) {
                        sid = image_probe(center[t], bf, cf, vf, cut);
                        if (sid == -2) sid = image_exact(xyz(X,i), b, cell, inv, cutoff2);
                    }
                    append(i, sid < 0 ? -1 : j, sid, count[t], NBR, CAP, lane);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const int i = base + pitch*t;
            if (i < N) finish(i, count[t], CNT, ERR, CAP, lane);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_md_cell_nblist_v2_runs_f32_owner(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA, const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ NBR_SLOT,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t N_PAD, int32_t CAP, int32_t GATED
) {
    // STATUS[0..3] = rebuild flag, neighbor error, owner error, dynamic gate.
    if (GATED && !STATUS[3]) return;
    cell_runs_f32<true>(X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF,
                        CELL_ATOMS, CELL_X_SOA, CELL_XJ_F32, NBR, CNT, NBR_SLOT, IN_CNT, STATUS,
                        N, N_PAD, CAP, GATED);
}

// Same rank and raw record as the directed R4 scan. The sidecar uses the slot pointer.
static __device__ __forceinline__ void append_typed(
    int i, int j, int sid, int& count, int* nbr, int cap, int lane,
    int* nbr_fast, int* err, const int32_t* type, int types, int n
) {
    const unsigned mask = __ballot_sync(0xffffffffu, j >= 0);
    if (!mask) return;
    const int pos = count + __popc(mask & ((1u << lane)-1u));
    count += __popc(mask);
    if (j < 0 || pos >= cap) return;
    const int64_t at = int64_t(i)*cap + pos;
    const int raw = int((uint32_t(j) << 10) | uint32_t(sid));
    nbr[at] = raw;
    // A malformed tag is a hard error, never a request to grow CAP.
    int tj = j < n ? type[j] : -1;
    if (uint32_t(tj) >= uint32_t(types)) {
        atomicMax(err, 0x40000001);
        return;
    }
    nbr_fast[at] = raw | (tj << 24);
}

// Resolve one run per lane and consume nonempty runs in original order.
template<bool Owner, bool Typed = false>
static __device__ __forceinline__ void scan_run(
    int lo, int hi, int sid, int i, F3 center, int lane, int& count,
    const double* X, const double* SHIFTS_27, Shell cut, double cutoff2,
    const double* CELL_X_SOA, const Packed4* packed, int N, int N_PAD,
    int* NBR, int CAP, int* NBR_SLOT, int* IN_CNT, int* STATUS, int GATED,
    const int32_t* TYPE, int NTYPES
) {
    // Malformed descriptors must not index outside the shift table.
    if constexpr (Owner) {
        if (uint32_t(sid) >= 32u) {
            if (!lane) {
                atomicMax(&STATUS[2], 1);
                if (GATED) atomicMax(&STATUS[0], 4);
            }
            return;
        }
    }
    if constexpr (Typed) {
        if (uint32_t(sid) >= 27u) {
            if (!lane) atomicMax(STATUS, 0x40000001);
            return;
        }
    }
    const D3 shift64 = xyz(SHIFTS_27, sid);
    const F3 shift = narrow(shift64);
    #pragma unroll 1
    for (int p0 = lo; p0 < hi; p0 += 32) {
        const int p = p0 + lane;
        const Packed4 b = p < hi ? packed[p] : Packed4{};
        const int j = __float_as_int(b.w);
        const bool keep = p < hi && j != i &&
            cell_hit(center, b, shift, cut, X, i, CELL_X_SOA, p, N_PAD, shift64, cutoff2);
        if constexpr (Typed)
            append_typed(i, keep ? j : -1, sid, count, NBR, CAP, lane, NBR_SLOT, STATUS, TYPE, NTYPES, N);
        else
            append<Owner,Owner>(i, keep ? j : -1, sid, count, NBR, CAP, lane,
                               NBR_SLOT, IN_CNT, STATUS, GATED, TYPE, NTYPES, N);
    }
}

template<bool Owner, bool Typed = false>
static __device__ __forceinline__ void cell_runs_coop(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA, const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ NBR_SLOT,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t N_PAD, int32_t CAP, int32_t GATED,
    const int32_t* __restrict__ TYPE = nullptr, int32_t NTYPES = 0
) {
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (first >= N) return;
    const double cutoff2 = R_LIST_SQ[0];
    const Shell cut = shell(cutoff2);
    const auto* packed = reinterpret_cast<const Packed4*>(CELL_XJ_F32);
    const int i = CELL_ATOMS[first];
    const int cell = ATOM_CELL[i];
    const F3 center = narrow(xyz(X, i));
    int count = 0;
    const int last = RUN_OFF[cell+1];
    const int first_run = RUN_OFF[cell];
    for (int rbase = first_run; rbase < last; rbase += 32) {
        const int k = rbase + lane;
        int r_lo = 0, r_hi = 0, r_sid = 0;
        if (k < last) {
            r_lo = CELL_OFF[RUNS[3*k]];
            r_hi = CELL_OFF[RUNS[3*k+1]];
            r_sid = RUNS[3*k+2];
        }
        unsigned active = __ballot_sync(0xffffffffu, k < last && r_lo < r_hi);
        while (active) {
            const int rk = __ffs(active) - 1;
            active &= active - 1u;
            const int lo = __shfl_sync(0xffffffffu, r_lo, rk);
            const int hi = __shfl_sync(0xffffffffu, r_hi, rk);
            const int sid = __shfl_sync(0xffffffffu, r_sid, rk);
            scan_run<Owner,Typed>(lo, hi, sid, i, center, lane, count, X, SHIFTS_27,
                cut, cutoff2, CELL_X_SOA, packed, N, N_PAD, NBR, CAP, NBR_SLOT,
                IN_CNT, STATUS, GATED, TYPE, NTYPES);
        }
    }
    finish(i, count, CNT, Owner ? &STATUS[1] : STATUS, CAP, lane);
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_md_cell_nblist_v2_runs_coop(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA, const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE, int32_t N, int32_t N_PAD, int32_t CAP
) {
    if (!GATE[0]) return;
    cell_runs_coop<false>(X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF,
                         CELL_ATOMS, CELL_X_SOA, CELL_XJ_F32, NBR, CNT, nullptr, nullptr, ERR,
                         N, N_PAD, CAP, 0);
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_md_cell_nblist_v2_runs_coop_owner(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA, const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ NBR_SLOT,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t N_PAD, int32_t CAP, int32_t GATED,
    const int32_t* __restrict__ TYPE, int32_t NTYPES
) {
    // STATUS[0..3] = rebuild flag, neighbor error, owner error, dynamic gate.
    if (GATED && !STATUS[3]) return;
    cell_runs_coop<true>(X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF,
                        CELL_ATOMS, CELL_X_SOA, CELL_XJ_F32, NBR, CNT, NBR_SLOT, IN_CNT, STATUS,
                        N, N_PAD, CAP, GATED, TYPE, NTYPES);
}

extern "C" __global__ __launch_bounds__(128) void dpa4c_md_cell_nblist_v2_runs_coop_typed(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const double* __restrict__ CELL_X_SOA, const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ ERR,
    const int32_t* __restrict__ GATE, int32_t* __restrict__ NBR_FAST,
    const int32_t* __restrict__ TYPE, int32_t N, int32_t N_PAD, int32_t CAP, int32_t NTYPES
) {
    if (!GATE[0]) return;
    cell_runs_coop<false,true>(X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF,
                         CELL_ATOMS, CELL_X_SOA, CELL_XJ_F32, NBR, CNT, NBR_FAST, nullptr, ERR,
                         N, N_PAD, CAP, 0, TYPE, NTYPES);
}
#endif

#if !defined(DPA4C_GROUP) || DPA4C_GROUP == 4
// ===========================================================================
// Wave-18 (:v16, ABI 2614) WCOAL R1-R3 + 1-Word Epilogue-Flush R4 Rebuild (6 kernels)
// ===========================================================================
namespace v16r {

#define V16_DEV static __device__ __forceinline__
constexpr int EPI_CAP = 192;

V16_DEV D3 xyz64(const double* __restrict__ p, int64_t i) {
    return {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
}

// Pre-subtracted ref_pt = center - shift cuts inner-loop ALU -33%.
// Lazy-loads shift64 ONLY inside the rare FP64 shell branch (frees 6 TREGs -> 64w/MP!).
V16_DEV bool cell_hit_ref(
    F3 ref_pt, Packed4 b, int j, Shell cut,
    const double* __restrict__ X, int i,
    const double* __restrict__ SHIFTS_27, int sid, double cutoff2
) {
    #pragma clang fp contract(off)
    const float x = b.x - ref_pt.x;
    const float y = b.y - ref_pt.y;
    const float z = b.z - ref_pt.z;
    const float r2 = x * x + y * y + z * z;
    if (r2 > cut.hi) return false;
    if (r2 <= cut.lo) return true;
    return distance2(xyz64(X, int64_t(i)), xyz64(X, int64_t(j)), xyz64(SHIFTS_27, int64_t(sid))) <= cutoff2;
}

template<bool Owner, bool Typed>
V16_DEV uint32_t pack_hit(int j, int sid, uint32_t tag) {
    if constexpr (Owner || Typed) {
        const uint32_t tj = (tag >> 24) & 3u;
        const uint32_t bad_t = (tag >> 26) & 1u;
        return (uint32_t(j) << 10) | (bad_t << 7) | (tj << 5) | (uint32_t(sid) & 31u);
    } else {
        return (uint32_t(j) << 10) | (uint32_t(sid) & 1023u);
    }
}

template<bool Owner, bool Typed>
V16_DEV void write_packed_edge(
    int i, int pos, uint32_t h,
    int* __restrict__ NBR, int cap, int* __restrict__ AUX,
    int* __restrict__ IN_CNT, int* __restrict__ STATUS, int gated
) {
    const int64_t at = int64_t(i) * cap + pos;
    if constexpr (Owner) {
        constexpr int MAIL_CAP = 64, NO_SLOT = 127;
        const uint32_t raw = h & 0x00fffc1fu;
        NBR[at] = int(raw);
        const int j = int(h >> 10);
        const bool bad = ((h & 128u) != 0u) || (j >= 16384);
        const bool own = (i < j) ^ ((i ^ j) & 1);
        int slot = NO_SLOT;
        if (bad) {
            atomicMax(&STATUS[2], 1);
            if (gated) atomicMax(&STATUS[0], 4);
        } else if (own) {
            slot = atomicAdd(IN_CNT + j, 1);
            if (uint32_t(slot) >= MAIL_CAP) {
                atomicMax(&STATUS[2], 2);
                if (gated) atomicMax(&STATUS[0], 4);
                slot = NO_SLOT;
            }
        }
        AUX[at] = int((uint32_t(slot) << 24) | (h & 0x00fffc7fu));
    } else if constexpr (Typed) {
        const uint32_t raw = h & 0x00fffc1fu;
        NBR[at] = int(raw);
        if (h & 128u) {
            atomicMax(&STATUS[1], 0x40000001);
            return;
        }
        const uint32_t tj = (h >> 5) & 3u;
        AUX[at] = int(raw | (tj << 24));
    } else {
        NBR[at] = int(h);
    }
}

template<bool Owner, bool Typed>
V16_DEV void record_hit(
    int i, bool hit, int j, int sid, uint32_t tag, int& count,
    uint32_t* s_buf, int* __restrict__ NBR, int cap, int lane,
    int* __restrict__ AUX, int* __restrict__ IN_CNT, int* __restrict__ STATUS, int gated
) {
    const unsigned mask = __ballot_sync(0xffffffffu, hit ? 1 : 0);
    if (!mask) return;
    const int pos = count + __popc(mask & ((1u << lane) - 1u));
    count += __popc(mask);
    if (!hit || pos >= cap) return;
    const uint32_t h = pack_hit<Owner, Typed>(j, sid, tag);
    if (pos < EPI_CAP) {
        s_buf[pos] = h;
    } else {
        write_packed_edge<Owner, Typed>(i, pos, h, NBR, cap, AUX, IN_CNT, STATUS, gated);
    }
}

template<bool Owner, bool Typed>
V16_DEV void epilogue_flush(
    int i, int count, int lane, const uint32_t* s_buf,
    int* __restrict__ NBR, int* __restrict__ CNT, int cap,
    int* __restrict__ AUX, int* __restrict__ IN_CNT, int* __restrict__ STATUS, int gated
) {
    __syncwarp(0xffffffffu);
    const int out_n = (count < cap) ? count : cap;
    const int buf_n = (out_n < EPI_CAP) ? out_n : EPI_CAP;
    #pragma unroll 1
    for (int p0 = 0; p0 < buf_n; p0 += 32) {
        const int pos = p0 + lane;
        if (pos < buf_n) {
            write_packed_edge<Owner, Typed>(i, pos, s_buf[pos], NBR, cap, AUX, IN_CNT, STATUS, gated);
        }
    }
    if (lane == 0) {
        if (count > cap) atomicMax(&STATUS[1], count);
        CNT[i] = out_n;
    }
}

template<bool Owner, bool Typed, bool Ilp2>
V16_DEV void r4_epi_run(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ AUX,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t CAP, int32_t GATED
) {
    if (GATED && !STATUS[3]) return;
    alignas(16) __shared__ uint32_t s_hit[4][EPI_CAP];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int first = static_cast<int>(blockIdx.x) * 4 + warp;
    if (first >= N) return;

    const double cutoff2 = R_LIST_SQ[0];
    const Shell cut = shell(cutoff2);
    const auto* packed = reinterpret_cast<const Packed4*>(CELL_XJ_F32);

    const int i = CELL_ATOMS[first];
    const int cell = ATOM_CELL[i];
    const F3 center = narrow(xyz64(X, int64_t(i)));
    int count = 0;

    const int first_run = RUN_OFF[cell];
    const int last_run = RUN_OFF[cell + 1];
    for (int rbase = first_run; rbase < last_run; rbase += 32) {
        const int k = rbase + lane;
        int r_lo = 0, r_hi = 0, r_sid = 0;
        if (k < last_run) {
            r_lo  = CELL_OFF[RUNS[3 * k]];
            r_hi  = CELL_OFF[RUNS[3 * k + 1]];
            r_sid = RUNS[3 * k + 2];
        }
        unsigned active = __ballot_sync(0xffffffffu, k < last_run && r_lo < r_hi);
        while (active) {
            const int rk = __ffs(active) - 1;
            active &= active - 1u;
            const int lo  = __shfl_sync(0xffffffffu, r_lo, rk);
            const int hi  = __shfl_sync(0xffffffffu, r_hi, rk);
            const int sid = __shfl_sync(0xffffffffu, r_sid, rk);
            if constexpr (Owner) {
                if (uint32_t(sid) >= 32u) {
                    if (!lane) { atomicMax(&STATUS[2], 1); if (GATED) atomicMax(&STATUS[0], 4); }
                    continue;
                }
            } else if constexpr (Typed) {
                if (uint32_t(sid) >= 27u) {
                    if (!lane) atomicMax(&STATUS[1], 0x40000001);
                    continue;
                }
            }
            const F3 shift = narrow(xyz64(SHIFTS_27, int64_t(sid)));
            const F3 ref_pt = {center.x - shift.x, center.y - shift.y, center.z - shift.z};

            if constexpr (Ilp2) {
                int p0 = lo;
                #pragma unroll 1
                for (; p0 + 32 < hi; p0 += 64) {
                    const int pa = p0 + lane;
                    const int pb = p0 + 32 + lane;
                    const Packed4 ba = packed[pa];
                    const Packed4 bb = (pb < hi) ? packed[pb] : Packed4{};
                    const uint32_t ta = static_cast<uint32_t>(__float_as_int(ba.w));
                    const uint32_t tb = static_cast<uint32_t>(__float_as_int(bb.w));
                    const int ja = int(ta & 0x00ffffffu);
                    const int jb = int(tb & 0x00ffffffu);
                    const bool ha = (ja != i) && cell_hit_ref(ref_pt, ba, ja, cut, X, i, SHIFTS_27, sid, cutoff2);
                    record_hit<Owner, Typed>(i, ha, ja, sid, ta, count, s_hit[warp], NBR, CAP, lane, AUX, IN_CNT, STATUS, GATED);
                    const bool hb = (pb < hi) && (jb != i) && cell_hit_ref(ref_pt, bb, jb, cut, X, i, SHIFTS_27, sid, cutoff2);
                    record_hit<Owner, Typed>(i, hb, jb, sid, tb, count, s_hit[warp], NBR, CAP, lane, AUX, IN_CNT, STATUS, GATED);
                }
                if (p0 < hi) {
                    const int p = p0 + lane;
                    const Packed4 b = (p < hi) ? packed[p] : Packed4{};
                    const uint32_t tag = static_cast<uint32_t>(__float_as_int(b.w));
                    const int j = int(tag & 0x00ffffffu);
                    const bool h = (p < hi) && (j != i) && cell_hit_ref(ref_pt, b, j, cut, X, i, SHIFTS_27, sid, cutoff2);
                    record_hit<Owner, Typed>(i, h, j, sid, tag, count, s_hit[warp], NBR, CAP, lane, AUX, IN_CNT, STATUS, GATED);
                }
            } else {
                #pragma unroll 1
                for (int p0 = lo; p0 < hi; p0 += 32) {
                    const int p = p0 + lane;
                    const Packed4 b = (p < hi) ? packed[p] : Packed4{};
                    const uint32_t tag = static_cast<uint32_t>(__float_as_int(b.w));
                    const int j = int(tag & 0x00ffffffu);
                    const bool h = (p < hi) && (j != i) && cell_hit_ref(ref_pt, b, j, cut, X, i, SHIFTS_27, sid, cutoff2);
                    record_hit<Owner, Typed>(i, h, j, sid, tag, count, s_hit[warp], NBR, CAP, lane, AUX, IN_CNT, STATUS, GATED);
                }
            }
        }
    }
    epilogue_flush<Owner, Typed>(i, count, lane, s_hit[warp], NBR, CNT, CAP, AUX, IN_CNT, STATUS, GATED);
}

#undef V16_DEV
}  // namespace v16r

// 37. R1 WCOAL: Wrap + X_REF + Warp-Run Coalesced Atomic Cell Count (84 B, 256T, 0 B LMS, GATE-capable)
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_r1_wcoal(
    double* __restrict__ X,
    double* __restrict__ X_REF,
    const double* __restrict__ CELL,
    const double* __restrict__ INV_CELL,
    int32_t* __restrict__ ATOM_CELL,
    int32_t* __restrict__ CELL_CNT,
    int32_t* __restrict__ GATE,
    int32_t* __restrict__ REB_CNT,
    int32_t N, int32_t NX, int32_t NY, int32_t NZ, int32_t DO_WRAP
) {
    if (REB_CNT) {
        const bool leader = (blockIdx.x == 0 && threadIdx.x == 0);
        if (GATE[1] > 0) {
            if (leader) {
                GATE[3] = 0;
                if (GATE[0] < 4) GATE[0] = 4;
            }
            return;
        }
        const bool take = (GATE[0] == 1);
        if (leader) {
            GATE[3] = int32_t(take);
            if (take) REB_CNT[0] += 1;
        }
        if (!take) return;
    } else if (GATE[0] == 0) {
        return;
    }
    const int32_t ncells = NX * NY * NZ;
    if (ncells <= 0 || ncells > 8192) return;

    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    const bool valid = (idx < N);
    int32_t cid = -1;
    if (valid) {
        const int64_t i64 = static_cast<int64_t>(idx);
        double nx = X[i64 * 3 + 0];
        double ny = X[i64 * 3 + 1];
        double nz = X[i64 * 3 + 2];

        double i00, i01, i02, i10, i11, i12, i20, i21, i22;
        load_mat3x3_safe(INV_CELL, N, i00, i01, i02, i10, i11, i12, i20, i21, i22);
        if (DO_WRAP != 0) {
            double a0, a1, a2, b0, b1, b2, c0, c1, c2;
            load_mat3x3_safe(CELL, N, a0, a1, a2, b0, b1, b2, c0, c1, c2);
            const double fx0 = nx * i00 + ny * i10 + nz * i20;
            const double fy0 = nx * i01 + ny * i11 + nz * i21;
            const double fz0 = nx * i02 + ny * i12 + nz * i22;
            double sx = floor(fx0), sy = floor(fy0), sz = floor(fz0);
            if ((fx0 - sx) >= 1.0) sx += 1.0;
            if ((fy0 - sy) >= 1.0) sy += 1.0;
            if ((fz0 - sz) >= 1.0) sz += 1.0;
            nx -= (sx * a0 + sy * b0 + sz * c0);
            ny -= (sx * a1 + sy * b1 + sz * c1);
            nz -= (sx * a2 + sy * b2 + sz * c2);
            X[i64 * 3 + 0] = nx;
            X[i64 * 3 + 1] = ny;
            X[i64 * 3 + 2] = nz;
        }
        X_REF[i64 * 3 + 0] = nx;
        X_REF[i64 * 3 + 1] = ny;
        X_REF[i64 * 3 + 2] = nz;

        const double fx = nx * i00 + ny * i10 + nz * i20;
        const double fy = nx * i01 + ny * i11 + nz * i21;
        const double fz = nx * i02 + ny * i12 + nz * i22;
        const int32_t cx = clamp_i32(static_cast<int32_t>(floor(fx * static_cast<double>(NX))), 0, NX - 1);
        const int32_t cy = clamp_i32(static_cast<int32_t>(floor(fy * static_cast<double>(NY))), 0, NY - 1);
        const int32_t cz = clamp_i32(static_cast<int32_t>(floor(fz * static_cast<double>(NZ))), 0, NZ - 1);
        cid = (cx * NY + cy) * NZ + cz;
        ATOM_CELL[idx] = cid;
    }
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t prev_cid = __shfl_sync(0xffffffffu, cid, (lane > 0) ? (lane - 1) : 0);
    const bool diff = (lane == 0) || (cid != prev_cid);
    const uint32_t starts = __ballot_sync(0xffffffffu, diff ? 1 : 0);
    if (diff && valid) {
        const uint32_t above = (lane < 31) ? (starts & (~0u << (lane + 1))) : 0u;
        const int next_start = above ? (__ffs(above) - 1) : 32;
        atomicAdd(reinterpret_cast<int*>(CELL_CNT + cid), next_start - lane);
    }
}

// 38. R2 SCAN8K: 1-CTA Exclusive Scan of CELL_CNT + Zero CELL_CNT + Status Reset (60 B, 256T, NCELLS <= 8192)
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_r2_scan8k(
    int32_t* __restrict__ CELL_CNT,
    int32_t* __restrict__ CELL_OFF,
    int32_t* __restrict__ CELL_CUR,
    int32_t* __restrict__ ERR,
    int32_t* __restrict__ FLAG,
    int32_t* __restrict__ SLOT_ERR,
    const int32_t* __restrict__ GATE,
    int32_t NCELLS
) {
    if (GATE[0] == 0) return;
    if (NCELLS <= 0 || NCELLS > 8192) return;
    alignas(16) __shared__ int32_t s_tot[8192];
    alignas(16) __shared__ int32_t s_wsum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid == 0) {
        ERR[0] = 0;
        FLAG[0] = 0;
        if (SLOT_ERR) SLOT_ERR[0] = 0;
    }
    for (int32_t c = tid; c < NCELLS; c += 256) {
        s_tot[c] = CELL_CNT[c];
        CELL_CNT[c] = 0;
    }
    __syncthreads_lm();

    const int32_t stride = (NCELLS + 255) >> 8;
    const int32_t c_lo = tid * stride;
    const int32_t c_hi = (c_lo + stride < NCELLS) ? (c_lo + stride) : NCELLS;
    int32_t my_sum = 0;
    for (int32_t c = c_lo; c < c_hi; ++c) my_sum += s_tot[c];

    int32_t w_inc = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int src = (lane >= off) ? (lane - off) : 0;
        const int32_t up = __shfl_sync(0xffffffffu, w_inc, src);
        if (lane >= off) w_inc += up;
    }
    if (lane == 31) s_wsum[warp] = w_inc;
    __syncthreads_lm();

    if (warp == 0) {
        int32_t wt = (lane < 8) ? s_wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int src = (lane >= off) ? (lane - off) : 0;
            const int32_t up = __shfl_sync(0xffffffffu, wt, src);
            if (lane >= off) wt += up;
        }
        if (lane < 8) s_wsum[lane] = wt;
    }
    __syncthreads_lm();

    const int32_t warp_base = (warp > 0) ? s_wsum[warp - 1] : 0;
    int32_t my_base = warp_base + (w_inc - my_sum);
    for (int32_t c = c_lo; c < c_hi; ++c) {
        const int32_t v = s_tot[c];
        CELL_OFF[c] = my_base;
        CELL_CUR[c] = my_base;
        my_base += v;
    }
    if (tid == 0) CELL_OFF[NCELLS] = s_wsum[7];
}

// 39. R3 WCOAL: Warp-Run Coalesced Atomic Scatter + Packed TYPE (72 B, 256T, 0 B LMS)
extern "C" __global__ __launch_bounds__(256) void dpa4c_md_r3_wcoal(
    const double* __restrict__ X,
    const int32_t* __restrict__ ATOM_CELL,
    int32_t* __restrict__ CELL_CUR,
    int32_t* __restrict__ CELL_ATOMS,
    float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ IN_CNT,
    const int32_t* __restrict__ TYPE,
    const int32_t* __restrict__ GATE,
    int32_t N, int32_t NTYPES
) {
    if (GATE[0] == 0) return;
    const int32_t idx = static_cast<int32_t>(blockIdx.x * 256u + threadIdx.x);
    const bool valid = (idx < N);
    if (valid && IN_CNT) IN_CNT[idx] = 0;
    const int32_t cid = valid ? ATOM_CELL[idx] : -1;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t prev_cid = __shfl_sync(0xffffffffu, cid, (lane > 0) ? (lane - 1) : 0);
    const bool diff = (lane == 0) || (cid != prev_cid);
    const uint32_t starts = __ballot_sync(0xffffffffu, diff ? 1 : 0);
    const uint32_t below_eq = starts & ((lane == 31) ? 0xffffffffu : ((1u << (lane + 1)) - 1u));
    const int leader = 31 - __clz(below_eq);
    int32_t base = 0;
    if (diff && valid) {
        const uint32_t above = (lane < 31) ? (starts & (~0u << (lane + 1))) : 0u;
        const int next_start = above ? (__ffs(above) - 1) : 32;
        base = atomicAdd(reinterpret_cast<int*>(CELL_CUR + cid), next_start - lane);
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    if (!valid) return;
    const int32_t slot = base + (lane - leader);
    const int64_t i64 = static_cast<int64_t>(idx);
    const int64_t slot64 = static_cast<int64_t>(slot);
    CELL_ATOMS[slot64] = idx;
    const double x = X[i64 * 3 + 0];
    const double y = X[i64 * 3 + 1];
    const double z = X[i64 * 3 + 2];
    uint32_t tag = static_cast<uint32_t>(idx);
    if (TYPE) {
        const int32_t tj = TYPE[idx];
        const bool bad = (NTYPES <= 0) || (NTYPES > 4) || (static_cast<uint32_t>(tj) >= static_cast<uint32_t>(NTYPES));
        tag |= (static_cast<uint32_t>(tj & 3) << 24) | (bad ? (1u << 26) : 0u);
    }
    reinterpret_cast<Packed4*>(CELL_XJ_F32)[slot64] =
        Packed4{float(x), float(y), float(z), __int_as_float(static_cast<int32_t>(tag))};
}

// 40. R4 EPI OWNER (124 B, 128T, 3072 B LMS, 0 barriers)
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_r4_epi_owner(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ AUX,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t CAP, int32_t GATED
) {
    v16r::r4_epi_run<true, false, false>(
        X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF, CELL_ATOMS,
        CELL_XJ_F32, NBR, CNT, AUX, IN_CNT, STATUS, N, CAP, GATED
    );
}

// 41. R4 EPI TYPED (124 B, 128T, 3072 B LMS, Ilp2=true, 0 barriers)
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_r4_epi_typed(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ AUX,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t CAP, int32_t GATED
) {
    v16r::r4_epi_run<false, true, true>(
        X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF, CELL_ATOMS,
        CELL_XJ_F32, NBR, CNT, AUX, IN_CNT, STATUS, N, CAP, GATED
    );
}

// 42. R4 EPI PLAIN (124 B, 128T, 3072 B LMS, 0 barriers)
extern "C" __global__ __launch_bounds__(128) void dpa4c_md_r4_epi_plain(
    const double* __restrict__ X, const double* __restrict__ SHIFTS_27,
    const double* __restrict__ R_LIST_SQ, const int32_t* __restrict__ ATOM_CELL,
    const int32_t* __restrict__ RUN_OFF, const int32_t* __restrict__ RUNS,
    const int32_t* __restrict__ CELL_OFF, const int32_t* __restrict__ CELL_ATOMS,
    const float4* __restrict__ CELL_XJ_F32,
    int32_t* __restrict__ NBR, int32_t* __restrict__ CNT, int32_t* __restrict__ AUX,
    int32_t* __restrict__ IN_CNT, int32_t* __restrict__ STATUS,
    int32_t N, int32_t CAP, int32_t GATED
) {
    v16r::r4_epi_run<false, false, false>(
        X, SHIFTS_27, R_LIST_SQ, ATOM_CELL, RUN_OFF, RUNS, CELL_OFF, CELL_ATOMS,
        CELL_XJ_F32, NBR, CNT, AUX, IN_CNT, STATUS, N, CAP, GATED
    );
}
#endif
#endif
