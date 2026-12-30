// Fused Q4_K prefill matmul (W4A32, core WGSL — no shader-f16 or subgroups required).
//
// Workgroup topology:
// - a small tile of rows (TILE_M <= 4)
// - multiple output columns per workgroup (COLS_PER_WG <= 8)
// - WORKGROUP_X * TILE_M threads remapped into COLS_PER_WG columns x
//   (TILE_M * THREADS_PER_COL) lanes per column
// - CHUNK_BLOCKS = 2 shared-A vec4<f32> cache (8,192 B) + shared Q4_K headers (256 B)
//   + deterministic partial_sums reduction (2,048 B) = 10,496 B workgroup storage

const QK_K: u32 = 256u;
const QK_K_VEC4: u32 = 64u;
const SUBBLOCK_VEC4: u32 = 8u;

const MAX_TILE_M: u32 = 4u;
const MAX_COLS_PER_WG: u32 = 8u;
const MAX_THREADS_PER_COL: u32 = 4u;
const MAX_WORKGROUP_X: u32 = MAX_COLS_PER_WG * MAX_THREADS_PER_COL;
const CHUNK_BLOCKS: u32 = 2u;
const CHUNK_K_VEC4: u32 = CHUNK_BLOCKS * QK_K_VEC4;
const MAX_SHARED_A_VEC4: u32 = MAX_TILE_M * CHUNK_K_VEC4;
const MAX_EFF_TPC: u32 = MAX_TILE_M * MAX_THREADS_PER_COL;
const MAX_PARTIALS: u32 = MAX_TILE_M * MAX_COLS_PER_WG * MAX_EFF_TPC;

const BYTE_SHIFTS: vec4<u32> = vec4<u32>(0u, 8u, 16u, 24u);
const HI_NIBBLE_SHIFTS: vec4<u32> = vec4<u32>(4u, 12u, 20u, 28u);
const MASK_U8: vec4<u32> = vec4<u32>(0xFFu);
const MASK_U4: vec4<u32> = vec4<u32>(0xFu);

override WORKGROUP_X: u32 = 32u;
override TILE_M: u32 = 4u;
override COLS_PER_WG: u32 = 8u;
override THREADS_PER_COL: u32 = 4u;

struct Uniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    num_blocks_per_row: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B_q4k: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> shared_A: array<vec4<f32>, MAX_SHARED_A_VEC4>;
var<workgroup> shared_hdr: array<vec4<u32>, MAX_COLS_PER_WG * CHUNK_BLOCKS>;
var<workgroup> partial_sums: array<f32, MAX_PARTIALS>;

@compute @workgroup_size(WORKGROUP_X, TILE_M, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    if (
        TILE_M > MAX_TILE_M
        || COLS_PER_WG > MAX_COLS_PER_WG
        || THREADS_PER_COL > MAX_THREADS_PER_COL
        || WORKGROUP_X > MAX_WORKGROUP_X
        || COLS_PER_WG * THREADS_PER_COL != WORKGROUP_X
    ) {
        return;
    }

    let wg_threads = WORKGROUP_X * TILE_M;
    let linear_tid = lid.y * WORKGROUP_X + lid.x;
    let eff_tpc = TILE_M * THREADS_PER_COL;
    let col_in_wg = linear_tid / eff_tpc;
    let lane_in_col = linear_tid % eff_tpc;
    let col = wg_id.x * COLS_PER_WG + col_in_wg;
    let col_valid = col < u.N;
    let row_base = wg_id.y * TILE_M;
    let active_rows = select(0u, min(TILE_M, u.M - row_base), row_base < u.M);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    let num_blocks = select(0u, min(u.num_blocks_per_row, (u.K + QK_K - 1u) / QK_K), u.K > 0u);
    let row_block_base = col * u.num_blocks_per_row;

    for (var chunk_start: u32 = 0u; chunk_start < num_blocks; chunk_start = chunk_start + CHUNK_BLOCKS) {
        let chunk_blocks = min(CHUNK_BLOCKS, num_blocks - chunk_start);
        let chunk_vec4s = chunk_blocks * QK_K_VEC4;
        let chunk_k_base = chunk_start * QK_K;

        // Coalesced vec4 load of A into shared_A with explicit row & K bounds guards
        // (no eager select reads past u.K or u.M).
        for (var m: u32 = 0u; m < active_rows; m = m + 1u) {
            let g_row = row_base + m;
            if (g_row < u.M) {
                let a_row_off = g_row * u.K;
                let s_row_off = m * CHUNK_K_VEC4;
                for (var v: u32 = linear_tid; v < chunk_vec4s; v = v + wg_threads) {
                    let k = chunk_k_base + v * 4u;
                    if (k + 3u < u.K) {
                        let base = a_row_off + k;
                        shared_A[s_row_off + v] = vec4<f32>(A[base], A[base + 1u], A[base + 2u], A[base + 3u]);
                    } else {
                        var a0: f32 = 0.0;
                        var a1: f32 = 0.0;
                        var a2: f32 = 0.0;
                        var a3: f32 = 0.0;
                        if (k < u.K) { a0 = A[a_row_off + k]; }
                        if (k + 1u < u.K) { a1 = A[a_row_off + k + 1u]; }
                        if (k + 2u < u.K) { a2 = A[a_row_off + k + 2u]; }
                        if (k + 3u < u.K) { a3 = A[a_row_off + k + 3u]; }
                        shared_A[s_row_off + v] = vec4<f32>(a0, a1, a2, a3);
                    }
                }
            }
        }

        // Cooperatively load block headers once per (col_in_wg, lb); handles eff_tpc == 1.
        if (col_valid) {
            for (var lb: u32 = lane_in_col; lb < chunk_blocks; lb = lb + eff_tpc) {
                shared_hdr[col_in_wg * CHUNK_BLOCKS + lb] = B_q4k[(row_block_base + chunk_start + lb) * 9u];
            }
        }
        workgroupBarrier();

        if (col_valid && active_rows > 0u) {
            let total_words = chunk_blocks * 8u;
            for (var wi: u32 = lane_in_col; wi < total_words; wi = wi + eff_tpc) {
                let lb = wi >> 3u;
                let w_in_blk = wi & 7u;
                let p = w_in_blk >> 1u;
                let half = w_in_blk & 1u;

                let block_base = (row_block_base + chunk_start + lb) * 9u;
                let head = shared_hdr[col_in_wg * CHUNK_BLOCKS + lb];
                let dm = unpack2x16float(head.x);
                let d = dm.x;
                let dmin = dm.y;

                let sc03 = (vec4<u32>(head.y) >> BYTE_SHIFTS) & MASK_U8;
                let sc47 = (vec4<u32>(head.z) >> BYTE_SHIFTS) & MASK_U8;
                let sc811 = (vec4<u32>(head.w) >> BYTE_SHIFTS) & MASK_U8;

                let sc_lo = sc03 & vec4<u32>(63u);
                let mn_lo = sc47 & vec4<u32>(63u);
                let sc_hi = (sc811 & vec4<u32>(0xFu)) | ((sc03 >> vec4<u32>(6u)) << vec4<u32>(4u));
                let mn_hi = (sc811 >> vec4<u32>(4u)) | ((sc47 >> vec4<u32>(6u)) << vec4<u32>(4u));

                var sc_e_u: u32 = 0u;
                var mn_e_u: u32 = 0u;
                var sc_o_u: u32 = 0u;
                var mn_o_u: u32 = 0u;
                if (p == 0u) {
                    sc_e_u = sc_lo.x;
                    mn_e_u = mn_lo.x;
                    sc_o_u = sc_lo.y;
                    mn_o_u = mn_lo.y;
                } else if (p == 1u) {
                    sc_e_u = sc_lo.z;
                    mn_e_u = mn_lo.z;
                    sc_o_u = sc_lo.w;
                    mn_o_u = mn_lo.w;
                } else if (p == 2u) {
                    sc_e_u = sc_hi.x;
                    mn_e_u = mn_hi.x;
                    sc_o_u = sc_hi.y;
                    mn_o_u = mn_hi.y;
                } else {
                    sc_e_u = sc_hi.z;
                    mn_e_u = mn_hi.z;
                    sc_o_u = sc_hi.w;
                    mn_o_u = mn_hi.w;
                }
                let s_e = vec4<f32>(f32(sc_e_u) * d);
                let m_e = vec4<f32>(f32(mn_e_u) * dmin);
                let s_o = vec4<f32>(f32(sc_o_u) * d);
                let m_o = vec4<f32>(f32(mn_o_u) * dmin);

                let wvec = B_q4k[block_base + 1u + w_in_blk];
                let w0e = fma(s_e, vec4<f32>((vec4<u32>(wvec.x) >> BYTE_SHIFTS) & MASK_U4), -m_e);
                let w0o = fma(s_o, vec4<f32>((vec4<u32>(wvec.x) >> HI_NIBBLE_SHIFTS) & MASK_U4), -m_o);
                let w1e = fma(s_e, vec4<f32>((vec4<u32>(wvec.y) >> BYTE_SHIFTS) & MASK_U4), -m_e);
                let w1o = fma(s_o, vec4<f32>((vec4<u32>(wvec.y) >> HI_NIBBLE_SHIFTS) & MASK_U4), -m_o);
                let w2e = fma(s_e, vec4<f32>((vec4<u32>(wvec.z) >> BYTE_SHIFTS) & MASK_U4), -m_e);
                let w2o = fma(s_o, vec4<f32>((vec4<u32>(wvec.z) >> HI_NIBBLE_SHIFTS) & MASK_U4), -m_o);
                let w3e = fma(s_e, vec4<f32>((vec4<u32>(wvec.w) >> BYTE_SHIFTS) & MASK_U4), -m_e);
                let w3o = fma(s_o, vec4<f32>((vec4<u32>(wvec.w) >> HI_NIBBLE_SHIFTS) & MASK_U4), -m_o);

                let a_e = lb * QK_K_VEC4 + p * 16u + half * 4u;
                let a_o = a_e + SUBBLOCK_VEC4;

                acc0 = acc0
                    + dot(shared_A[a_e + 0u], w0e) + dot(shared_A[a_o + 0u], w0o)
                    + dot(shared_A[a_e + 1u], w1e) + dot(shared_A[a_o + 1u], w1o)
                    + dot(shared_A[a_e + 2u], w2e) + dot(shared_A[a_o + 2u], w2o)
                    + dot(shared_A[a_e + 3u], w3e) + dot(shared_A[a_o + 3u], w3o);
                if (active_rows > 1u) {
                    let s1 = CHUNK_K_VEC4;
                    acc1 = acc1
                        + dot(shared_A[s1 + a_e + 0u], w0e) + dot(shared_A[s1 + a_o + 0u], w0o)
                        + dot(shared_A[s1 + a_e + 1u], w1e) + dot(shared_A[s1 + a_o + 1u], w1o)
                        + dot(shared_A[s1 + a_e + 2u], w2e) + dot(shared_A[s1 + a_o + 2u], w2o)
                        + dot(shared_A[s1 + a_e + 3u], w3e) + dot(shared_A[s1 + a_o + 3u], w3o);
                }
                if (active_rows > 2u) {
                    let s2 = 2u * CHUNK_K_VEC4;
                    acc2 = acc2
                        + dot(shared_A[s2 + a_e + 0u], w0e) + dot(shared_A[s2 + a_o + 0u], w0o)
                        + dot(shared_A[s2 + a_e + 1u], w1e) + dot(shared_A[s2 + a_o + 1u], w1o)
                        + dot(shared_A[s2 + a_e + 2u], w2e) + dot(shared_A[s2 + a_o + 2u], w2o)
                        + dot(shared_A[s2 + a_e + 3u], w3e) + dot(shared_A[s2 + a_o + 3u], w3o);
                }
                if (active_rows > 3u) {
                    let s3 = 3u * CHUNK_K_VEC4;
                    acc3 = acc3
                        + dot(shared_A[s3 + a_e + 0u], w0e) + dot(shared_A[s3 + a_o + 0u], w0o)
                        + dot(shared_A[s3 + a_e + 1u], w1e) + dot(shared_A[s3 + a_o + 1u], w1o)
                        + dot(shared_A[s3 + a_e + 2u], w2e) + dot(shared_A[s3 + a_o + 2u], w2o)
                        + dot(shared_A[s3 + a_e + 3u], w3e) + dot(shared_A[s3 + a_o + 3u], w3o);
                }
            }
        }

        if (chunk_start + CHUNK_BLOCKS < num_blocks) {
            workgroupBarrier();
        }
    }

    let c_off = col_in_wg * MAX_EFF_TPC + lane_in_col;
    partial_sums[0u * (MAX_COLS_PER_WG * MAX_EFF_TPC) + c_off] = acc0;
    if (TILE_M > 1u) { partial_sums[1u * (MAX_COLS_PER_WG * MAX_EFF_TPC) + c_off] = acc1; }
    if (TILE_M > 2u) { partial_sums[2u * (MAX_COLS_PER_WG * MAX_EFF_TPC) + c_off] = acc2; }
    if (TILE_M > 3u) { partial_sums[3u * (MAX_COLS_PER_WG * MAX_EFF_TPC) + c_off] = acc3; }
    workgroupBarrier();

    if (col_valid && lane_in_col < active_rows) {
        let m = lane_in_col;
        let p_base = (m * MAX_COLS_PER_WG + col_in_wg) * MAX_EFF_TPC;
        var final_sum: f32 = 0.0;
        for (var i: u32 = 0u; i < eff_tpc; i = i + 1u) {
            final_sum = final_sum + partial_sums[p_base + i];
        }
        C[(row_base + m) * u.N + col] = final_sum * u.alpha;
    }
}
