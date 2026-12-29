// Register-Tiled Q4_K Matmul for Prefill — F32 activations, F16 output, Q4_K weights
//
// Target shape: M >= 16 (prefill), Q4_K weights, F32 activations, F16 output.
// Matches q4_fused_batched_f16 binding contract (A=f32, C=f16) so it slots
// into the existing Q4_K matmul selection path.
//
// C[M,N] = A[M,K] * dequant(B_q4k)^T  (transpose_b implicit: weights row-major [N, K])
//
// Design:
// - @workgroup_size(16, 16, 1) = 256 threads per workgroup
// - Coalesced axis mapping: col_g = lid.x (contiguous along N), row_g = lid.y
// - Each thread computes a 4 x 4 register tile of outputs (16 outputs)
// - Per workgroup: TILE_M=64 rows x TILE_N=64 cols = 4096 outputs
// - K-tile: TILE_K=32 (matching Q4_K SUBBLOCK_SIZE=32, halving barriers per 256-K block)
// - Raw u32 weight binding (BLOCK_U32S=36) with 8-thread 32B sector-coalesced qs loads
//   and vectorized unpack4xU8 scale/min/nibble decoding
// - Padded k-major workgroup storage (STRIDE=65):
//   tileA: 32*65 f32 (8,320 B) + tileB: 32*65 f16 (4,160 B) + tileMeta: 64*4 u32 (1,024 B)
//   = 13,504 B total (< 16 KiB WebGPU baseline)
//
// Dispatch convention (Q4_K): workgroupsX = ceil(N / colsPerWg=64),
// workgroupsY = ceil(M / tileM=64). wg_id.x indexes N-column tile;
// wg_id.y indexes M-row tile.

enable f16;

const QK_K: u32 = 256u;
const SUBBLOCK_SIZE: u32 = 32u;
const BLOCK_U32S: u32 = 36u;       // 144 bytes = 1 d_dmin + 3 scales + 32 qs

const TILE_M: u32 = 64u;
const TILE_N: u32 = 64u;
const TILE_K: u32 = 32u;
const STRIDE: u32 = 65u;           // +1 column stride eliminates 16-way LDS bank conflicts

const THREAD_M: u32 = 4u;
const THREAD_N: u32 = 4u;

const WG_M: u32 = 16u;
const WG_N: u32 = 16u;

const SIX_BITS: u32 = 0x3F3F3F3Fu;
const NIBBLES: u32 = 0x0F0F0F0Fu;
const HIGH_BITS: u32 = 0x30303030u;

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
@group(0) @binding(2) var<storage, read> B_q4k: array<u32>;
@group(0) @binding(4) var<storage, read_write> C: array<f16>;

// Workgroup storage: 8,320 B + 4,160 B + 1,024 B = 13,504 B (< 16 KiB).
var<workgroup> tileA: array<f32, TILE_K * STRIDE>;
var<workgroup> tileB: array<f16, TILE_K * STRIDE>;
var<workgroup> tileMeta: array<u32, TILE_N * 4u>;

@compute @workgroup_size(WG_M, WG_N, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    // Coalesced thread mapping: lid.x varies along N (contiguous across warp).
    let col_g = lid.x;                 // 0..15, col-local group
    let row_g = lid.y;                 // 0..15, row-local group
    let tid = row_g * WG_N + col_g;    // 0..255, linear thread id

    // Q4_K dispatch convention: wg_id.x = N-column tile, wg_id.y = M-row tile.
    let wg_row = wg_id.y * TILE_M;
    let wg_col = wg_id.x * TILE_N;
    let row_base = wg_row + row_g * THREAD_M;
    let col_base = wg_col + col_g * THREAD_N;

    // Staging coordinates:
    // - tileMeta: 1 u32/thread (4 consecutive threads load 16B header of one column)
    let m_col = tid >> 2u;             // 0..63
    let m_word = tid & 3u;             // 0..3
    let g_mcol = wg_col + m_col;

    // - B qs & A loads: 8 consecutive threads read 32 contiguous bytes (qs) or 128B (A)
    let lane8 = tid & 7u;              // 0..7
    let pair32 = tid >> 3u;            // 0..31
    let b_c0 = pair32;                 // 0..31
    let b_c1 = pair32 + 32u;           // 32..63
    let g_bc0 = wg_col + b_c0;
    let g_bc1 = wg_col + b_c1;
    let bk0 = lane8 * 4u;              // 0, 4, 8, ..., 28

    let a_r0_local = pair32;           // 0..31
    let a_r1_local = pair32 + 32u;     // 32..63
    let g_ar0 = wg_row + a_r0_local;
    let g_ar1 = wg_row + a_r1_local;
    let a_k0 = bk0;                    // 0, 4, 8, ..., 28

    // 4x4 f32 accumulators (4 rows x vec4<f32> columns = 16 outputs per thread)
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let k_dim = u.K;
    let num_blocks = select(
        0u,
        min(u.num_blocks_per_row, (k_dim + QK_K - 1u) / QK_K),
        k_dim > 0u
    );
    let a_row0 = row_g * THREAD_M;
    let b_col0 = col_g * THREAD_N;

    for (var blk: u32 = 0u; blk < num_blocks; blk = blk + 1u) {
        let k_blk = blk * QK_K;

        // Stage Q4_K block metadata (d_dmin + scales[0..2]) once per 256-K superblock.
        if (g_mcol < u.N) {
            let meta_base = (g_mcol * u.num_blocks_per_row + blk) * BLOCK_U32S;
            tileMeta[tid] = B_q4k[meta_base + m_word];
        } else {
            tileMeta[tid] = 0u;
        }

        workgroupBarrier();

        // Decode all 8 subblock scales and mins for b_c0 and b_c1 once per superblock.
        let dm0 = unpack2x16float(tileMeta[b_c0 * 4u]);
        let s0_0 = tileMeta[b_c0 * 4u + 1u];
        let s0_1 = tileMeta[b_c0 * 4u + 2u];
        let s0_2 = tileMeta[b_c0 * 4u + 3u];
        let sc0_03 = vec4<f32>(unpack4xU8(s0_0 & SIX_BITS)) * dm0.x;
        let mn0_03 = vec4<f32>(unpack4xU8(s0_1 & SIX_BITS)) * dm0.y;
        let sc0_47 = vec4<f32>(unpack4xU8((s0_2 & NIBBLES) | ((s0_0 >> 2u) & HIGH_BITS))) * dm0.x;
        let mn0_47 = vec4<f32>(unpack4xU8(((s0_2 >> 4u) & NIBBLES) | ((s0_1 >> 2u) & HIGH_BITS))) * dm0.y;

        let dm1 = unpack2x16float(tileMeta[b_c1 * 4u]);
        let s1_0 = tileMeta[b_c1 * 4u + 1u];
        let s1_1 = tileMeta[b_c1 * 4u + 2u];
        let s1_2 = tileMeta[b_c1 * 4u + 3u];
        let sc1_03 = vec4<f32>(unpack4xU8(s1_0 & SIX_BITS)) * dm1.x;
        let mn1_03 = vec4<f32>(unpack4xU8(s1_1 & SIX_BITS)) * dm1.y;
        let sc1_47 = vec4<f32>(unpack4xU8((s1_2 & NIBBLES) | ((s1_0 >> 2u) & HIGH_BITS))) * dm1.x;
        let mn1_47 = vec4<f32>(unpack4xU8(((s1_2 >> 4u) & NIBBLES) | ((s1_1 >> 2u) & HIGH_BITS))) * dm1.y;

        // 4 chunks of 64 K elements; each chunk holds 2 subblocks of 32 (low/high nibbles).
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let k_chunk = k_blk + p * 64u;
            if (k_chunk >= k_dim) {
                break;
            }

            // 8-thread 32B sector-coalesced qs loads held in registers across both 32-K halves.
            let qs_word = 4u + p * 8u + lane8;
            var qword0: u32 = 0u;
            if (g_bc0 < u.N) {
                qword0 = B_q4k[(g_bc0 * u.num_blocks_per_row + blk) * BLOCK_U32S + qs_word];
            }
            var qword1: u32 = 0u;
            if (g_bc1 < u.N) {
                qword1 = B_q4k[(g_bc1 * u.num_blocks_per_row + blk) * BLOCK_U32S + qs_word];
            }

            for (var half: u32 = 0u; half < 2u; half = half + 1u) {
                let k_off = k_chunk + half * SUBBLOCK_SIZE;
                if (k_off >= k_dim) {
                    break;
                }

                // Stage A tile (k-major padded, coalesced 8 threads x 4 f32 = 128B per row).
                let gk = k_off + a_k0;
                let full_k4 = k_dim >= 4u && gk <= k_dim - 4u;

                if (g_ar0 < u.M && full_k4) {
                    let base0 = g_ar0 * k_dim + gk;
                    tileA[(a_k0 + 0u) * STRIDE + a_r0_local] = A[base0 + 0u];
                    tileA[(a_k0 + 1u) * STRIDE + a_r0_local] = A[base0 + 1u];
                    tileA[(a_k0 + 2u) * STRIDE + a_r0_local] = A[base0 + 2u];
                    tileA[(a_k0 + 3u) * STRIDE + a_r0_local] = A[base0 + 3u];
                } else {
                    var av0: f32 = 0.0;
                    var av1: f32 = 0.0;
                    var av2: f32 = 0.0;
                    var av3: f32 = 0.0;
                    if (g_ar0 < u.M) {
                        let base0 = g_ar0 * k_dim + gk;
                        if (gk + 0u < k_dim) { av0 = A[base0 + 0u]; }
                        if (gk + 1u < k_dim) { av1 = A[base0 + 1u]; }
                        if (gk + 2u < k_dim) { av2 = A[base0 + 2u]; }
                        if (gk + 3u < k_dim) { av3 = A[base0 + 3u]; }
                    }
                    tileA[(a_k0 + 0u) * STRIDE + a_r0_local] = av0;
                    tileA[(a_k0 + 1u) * STRIDE + a_r0_local] = av1;
                    tileA[(a_k0 + 2u) * STRIDE + a_r0_local] = av2;
                    tileA[(a_k0 + 3u) * STRIDE + a_r0_local] = av3;
                }

                if (g_ar1 < u.M && full_k4) {
                    let base1 = g_ar1 * k_dim + gk;
                    tileA[(a_k0 + 0u) * STRIDE + a_r1_local] = A[base1 + 0u];
                    tileA[(a_k0 + 1u) * STRIDE + a_r1_local] = A[base1 + 1u];
                    tileA[(a_k0 + 2u) * STRIDE + a_r1_local] = A[base1 + 2u];
                    tileA[(a_k0 + 3u) * STRIDE + a_r1_local] = A[base1 + 3u];
                } else {
                    var av0: f32 = 0.0;
                    var av1: f32 = 0.0;
                    var av2: f32 = 0.0;
                    var av3: f32 = 0.0;
                    if (g_ar1 < u.M) {
                        let base1 = g_ar1 * k_dim + gk;
                        if (gk + 0u < k_dim) { av0 = A[base1 + 0u]; }
                        if (gk + 1u < k_dim) { av1 = A[base1 + 1u]; }
                        if (gk + 2u < k_dim) { av2 = A[base1 + 2u]; }
                        if (gk + 3u < k_dim) { av3 = A[base1 + 3u]; }
                    }
                    tileA[(a_k0 + 0u) * STRIDE + a_r1_local] = av0;
                    tileA[(a_k0 + 1u) * STRIDE + a_r1_local] = av1;
                    tileA[(a_k0 + 2u) * STRIDE + a_r1_local] = av2;
                    tileA[(a_k0 + 3u) * STRIDE + a_r1_local] = av3;
                }

                // Unpack 4 nibbles per column from cached qwords and stage f16 weights into tileB.
                let sb = p * 2u + half;
                let sb_lo = sb & 3u;
                let sc0 = select(sc0_03[sb_lo], sc0_47[sb_lo], sb >= 4u);
                let mn0 = select(mn0_03[sb_lo], mn0_47[sb_lo], sb >= 4u);
                let sc1 = select(sc1_03[sb_lo], sc1_47[sb_lo], sb >= 4u);
                let mn1 = select(mn1_03[sb_lo], mn1_47[sb_lo], sb >= 4u);

                let shift = half * 4u;
                let q0 = vec4<f32>(unpack4xU8((qword0 >> shift) & NIBBLES));
                let q1 = vec4<f32>(unpack4xU8((qword1 >> shift) & NIBBLES));
                let w0 = select(
                    vec4<f16>(f16(0.0)),
                    vec4<f16>(vec4<f32>(sc0) * q0 - vec4<f32>(mn0)),
                    g_bc0 < u.N
                );
                let w1 = select(
                    vec4<f16>(f16(0.0)),
                    vec4<f16>(vec4<f32>(sc1) * q1 - vec4<f32>(mn1)),
                    g_bc1 < u.N
                );

                if (full_k4) {
                    tileB[(bk0 + 0u) * STRIDE + b_c0] = w0.x;
                    tileB[(bk0 + 1u) * STRIDE + b_c0] = w0.y;
                    tileB[(bk0 + 2u) * STRIDE + b_c0] = w0.z;
                    tileB[(bk0 + 3u) * STRIDE + b_c0] = w0.w;
                    tileB[(bk0 + 0u) * STRIDE + b_c1] = w1.x;
                    tileB[(bk0 + 1u) * STRIDE + b_c1] = w1.y;
                    tileB[(bk0 + 2u) * STRIDE + b_c1] = w1.z;
                    tileB[(bk0 + 3u) * STRIDE + b_c1] = w1.w;
                } else {
                    tileB[(bk0 + 0u) * STRIDE + b_c0] = select(f16(0.0), w0.x, gk + 0u < k_dim);
                    tileB[(bk0 + 1u) * STRIDE + b_c0] = select(f16(0.0), w0.y, gk + 1u < k_dim);
                    tileB[(bk0 + 2u) * STRIDE + b_c0] = select(f16(0.0), w0.z, gk + 2u < k_dim);
                    tileB[(bk0 + 3u) * STRIDE + b_c0] = select(f16(0.0), w0.w, gk + 3u < k_dim);
                    tileB[(bk0 + 0u) * STRIDE + b_c1] = select(f16(0.0), w1.x, gk + 0u < k_dim);
                    tileB[(bk0 + 1u) * STRIDE + b_c1] = select(f16(0.0), w1.y, gk + 1u < k_dim);
                    tileB[(bk0 + 2u) * STRIDE + b_c1] = select(f16(0.0), w1.z, gk + 2u < k_dim);
                    tileB[(bk0 + 3u) * STRIDE + b_c1] = select(f16(0.0), w1.w, gk + 3u < k_dim);
                }

                workgroupBarrier();

                // 4x4 vec4<f32> outer product preserving exact K-order 0..K-1.
                for (var k: u32 = 0u; k < TILE_K; k = k + 1u) {
                    let a_off = k * STRIDE + a_row0;
                    let b_off = k * STRIDE + b_col0;
                    let a0 = tileA[a_off + 0u];
                    let a1 = tileA[a_off + 1u];
                    let a2 = tileA[a_off + 2u];
                    let a3 = tileA[a_off + 3u];
                    let b = vec4<f32>(
                        f32(tileB[b_off + 0u]),
                        f32(tileB[b_off + 1u]),
                        f32(tileB[b_off + 2u]),
                        f32(tileB[b_off + 3u])
                    );
                    acc0 = fma(vec4<f32>(a0), b, acc0);
                    acc1 = fma(vec4<f32>(a1), b, acc1);
                    acc2 = fma(vec4<f32>(a2), b, acc2);
                    acc3 = fma(vec4<f32>(a3), b, acc3);
                }

                workgroupBarrier();
            }
        }
    }

    // Coalesced f16 output writes with overflow-free interior fast path + guarded tails.
    let alpha = u.alpha;
    let r0 = vec4<f16>(acc0 * alpha);
    let r1 = vec4<f16>(acc1 * alpha);
    let r2 = vec4<f16>(acc2 * alpha);
    let r3 = vec4<f16>(acc3 * alpha);

    let full_m = u.M >= 4u && row_base <= u.M - 4u;
    let full_n = u.N >= 4u && col_base <= u.N - 4u;
    if (full_m && full_n) {
        let c0 = row_base * u.N + col_base;
        let c1 = c0 + u.N;
        let c2 = c1 + u.N;
        let c3 = c2 + u.N;
        C[c0 + 0u] = r0.x; C[c0 + 1u] = r0.y; C[c0 + 2u] = r0.z; C[c0 + 3u] = r0.w;
        C[c1 + 0u] = r1.x; C[c1 + 1u] = r1.y; C[c1 + 2u] = r1.z; C[c1 + 3u] = r1.w;
        C[c2 + 0u] = r2.x; C[c2 + 1u] = r2.y; C[c2 + 2u] = r2.z; C[c2 + 3u] = r2.w;
        C[c3 + 0u] = r3.x; C[c3 + 1u] = r3.y; C[c3 + 2u] = r3.z; C[c3 + 3u] = r3.w;
    } else {
        if (row_base + 0u < u.M) {
            let c0 = (row_base + 0u) * u.N + col_base;
            if (col_base + 0u < u.N) { C[c0 + 0u] = r0.x; }
            if (col_base + 1u < u.N) { C[c0 + 1u] = r0.y; }
            if (col_base + 2u < u.N) { C[c0 + 2u] = r0.z; }
            if (col_base + 3u < u.N) { C[c0 + 3u] = r0.w; }
        }
        if (row_base + 1u < u.M) {
            let c1 = (row_base + 1u) * u.N + col_base;
            if (col_base + 0u < u.N) { C[c1 + 0u] = r1.x; }
            if (col_base + 1u < u.N) { C[c1 + 1u] = r1.y; }
            if (col_base + 2u < u.N) { C[c1 + 2u] = r1.z; }
            if (col_base + 3u < u.N) { C[c1 + 3u] = r1.w; }
        }
        if (row_base + 2u < u.M) {
            let c2 = (row_base + 2u) * u.N + col_base;
            if (col_base + 0u < u.N) { C[c2 + 0u] = r2.x; }
            if (col_base + 1u < u.N) { C[c2 + 1u] = r2.y; }
            if (col_base + 2u < u.N) { C[c2 + 2u] = r2.z; }
            if (col_base + 3u < u.N) { C[c2 + 3u] = r2.w; }
        }
        if (row_base + 3u < u.M) {
            let c3 = (row_base + 3u) * u.N + col_base;
            if (col_base + 0u < u.N) { C[c3 + 0u] = r3.x; }
            if (col_base + 1u < u.N) { C[c3 + 1u] = r3.y; }
            if (col_base + 2u < u.N) { C[c3 + 2u] = r3.z; }
            if (col_base + 3u < u.N) { C[c3 + 3u] = r3.w; }
        }
    }
}
