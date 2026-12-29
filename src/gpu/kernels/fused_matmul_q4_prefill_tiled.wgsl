// Register-Tiled Q4_K Matmul for Prefill — F32 activations, F32 output, Q4_K weights
//
// F32-output twin of fused_matmul_q4_prefill_tiled_f16.wgsl.
// Target shape: M >= 64 (prefill), Q4_K weights, F32 activations, F32 output.
// Matches q4_fused_widetile binding contract (A=f32, B_q4k=u32, C=f32 at binding 3).
//
// C[M,N] = A[M,K] * dequant(B_q4k)^T  (transpose_b implicit: weights row-major [N, K])
//
// Design:
// - @workgroup_size(16, 16, 1) = 256 threads per workgroup
// - Coalesced axis mapping: col_g = lid.x (contiguous along N), row_g = lid.y
// - Each thread computes a 4 x 4 register tile of outputs (16 outputs)
// - Per workgroup: TILE_M=64 rows x TILE_N=64 cols = 4096 outputs
// - K-tile: TILE_K=16 with full f32 tileA and tileB (zero f16 weight rounding,
//   matching fused_matmul_q4_widetile.wgsl dequantization precision and removing
//   any shader-f16 dependency)
// - Raw u32 weight binding (BLOCK_U32S=36) with 4-thread contiguous qs loads
//   held in registers across both 32-K halves and vectorized unpack4xU8 decoding
// - Padded k-major workgroup storage (STRIDE=65):
//   tileA: 16*65 f32 (4,160 B) + tileB: 16*65 f32 (4,160 B) + tileMeta: 64*4 u32 (1,024 B)
//   = 9,344 B total (< 10 KiB; fits 3 concurrent workgroups per 32 KiB CU)
//
// Dispatch convention (Q4_K): workgroupsX = ceil(N / colsPerWg=64),
// workgroupsY = ceil(M / tileM=64). wg_id.x indexes N-column tile;
// wg_id.y indexes M-row tile.

const QK_K: u32 = 256u;
const SUBBLOCK_SIZE: u32 = 32u;
const BLOCK_U32S: u32 = 36u;       // 144 bytes = 1 d_dmin + 3 scales + 32 qs

const TILE_M: u32 = 64u;
const TILE_N: u32 = 64u;
const TILE_K: u32 = 16u;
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
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Workgroup storage: 4,160 B + 4,160 B + 1,024 B = 9,344 B (< 10 KiB).
var<workgroup> tileA: array<f32, TILE_K * STRIDE>;
var<workgroup> tileB: array<f32, TILE_K * STRIDE>;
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
    // - 4 consecutive threads (lane4 = 0..3) cover one row/col (rc = 0..63).
    // - tileMeta: 1 u32/thread (4 threads load the 16B header of column rc).
    // - A & B: 4 threads x 4 f32 = 16 contiguous K elements (64B) per row/col.
    let lane4 = tid & 3u;              // 0..3
    let rc = tid >> 2u;                // 0..63
    let g_col = wg_col + rc;
    let g_row = wg_row + rc;
    let bk0 = lane4 * 4u;              // 0, 4, 8, 12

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
        let blk_base = (g_col * u.num_blocks_per_row + blk) * BLOCK_U32S;

        // Stage Q4_K block metadata (d_dmin + scales[0..2]) once per 256-K superblock.
        if (g_col < u.N) {
            tileMeta[tid] = B_q4k[blk_base + lane4];
        } else {
            tileMeta[tid] = 0u;
        }

        workgroupBarrier();

        // Decode all 8 subblock scales and mins for column rc once per superblock.
        let dm = unpack2x16float(tileMeta[rc * 4u]);
        let s0 = tileMeta[rc * 4u + 1u];
        let s1 = tileMeta[rc * 4u + 2u];
        let s2 = tileMeta[rc * 4u + 3u];
        let sc_03 = vec4<f32>(unpack4xU8(s0 & SIX_BITS)) * dm.x;
        let mn_03 = vec4<f32>(unpack4xU8(s1 & SIX_BITS)) * dm.y;
        let sc_47 = vec4<f32>(unpack4xU8((s2 & NIBBLES) | ((s0 >> 2u) & HIGH_BITS))) * dm.x;
        let mn_47 = vec4<f32>(unpack4xU8(((s2 >> 4u) & NIBBLES) | ((s1 >> 2u) & HIGH_BITS))) * dm.y;

        // 4 chunks of 64 K elements; each chunk holds 2 subblocks of 32 (low/high nibbles).
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let k_chunk = k_blk + p * 64u;
            if (k_chunk >= k_dim) {
                break;
            }

            // Cache both 16-K halves' qs words in registers across low & high nibbles.
            let qs_base = 4u + p * 8u + lane4;
            var qw_lo: u32 = 0u;
            var qw_hi: u32 = 0u;
            if (g_col < u.N) {
                qw_lo = B_q4k[blk_base + qs_base];
                qw_hi = B_q4k[blk_base + qs_base + 4u];
            }

            for (var half: u32 = 0u; half < 2u; half = half + 1u) {
                let sb = p * 2u + half;
                let sb_lo = sb & 3u;
                let sc = select(sc_03[sb_lo], sc_47[sb_lo], sb >= 4u);
                let mn = select(mn_03[sb_lo], mn_47[sb_lo], sb >= 4u);
                let shift = half * 4u;

                for (var sub: u32 = 0u; sub < 2u; sub = sub + 1u) {
                    let k_off = k_chunk + half * SUBBLOCK_SIZE + sub * TILE_K;
                    if (k_off >= k_dim) {
                        break;
                    }

                    // Stage A tile (k-major padded, coalesced 4 threads x 4 f32 = 64B per row).
                    let gk = k_off + bk0;
                    let full_k4 = k_dim >= 4u && gk <= k_dim - 4u;

                    if (g_row < u.M && full_k4) {
                        let base = g_row * k_dim + gk;
                        tileA[(bk0 + 0u) * STRIDE + rc] = A[base + 0u];
                        tileA[(bk0 + 1u) * STRIDE + rc] = A[base + 1u];
                        tileA[(bk0 + 2u) * STRIDE + rc] = A[base + 2u];
                        tileA[(bk0 + 3u) * STRIDE + rc] = A[base + 3u];
                    } else {
                        var av0: f32 = 0.0;
                        var av1: f32 = 0.0;
                        var av2: f32 = 0.0;
                        var av3: f32 = 0.0;
                        if (g_row < u.M) {
                            let base = g_row * k_dim + gk;
                            if (gk + 0u < k_dim) { av0 = A[base + 0u]; }
                            if (gk + 1u < k_dim) { av1 = A[base + 1u]; }
                            if (gk + 2u < k_dim) { av2 = A[base + 2u]; }
                            if (gk + 3u < k_dim) { av3 = A[base + 3u]; }
                        }
                        tileA[(bk0 + 0u) * STRIDE + rc] = av0;
                        tileA[(bk0 + 1u) * STRIDE + rc] = av1;
                        tileA[(bk0 + 2u) * STRIDE + rc] = av2;
                        tileA[(bk0 + 3u) * STRIDE + rc] = av3;
                    }

                    // Unpack 4 nibbles for column rc and stage exact f32 weights into tileB.
                    let qword = select(qw_lo, qw_hi, sub == 1u);
                    let q = vec4<f32>(unpack4xU8((qword >> shift) & NIBBLES));
                    let w = select(
                        vec4<f32>(0.0),
                        vec4<f32>(sc) * q - vec4<f32>(mn),
                        g_col < u.N
                    );

                    if (full_k4) {
                        tileB[(bk0 + 0u) * STRIDE + rc] = w.x;
                        tileB[(bk0 + 1u) * STRIDE + rc] = w.y;
                        tileB[(bk0 + 2u) * STRIDE + rc] = w.z;
                        tileB[(bk0 + 3u) * STRIDE + rc] = w.w;
                    } else {
                        tileB[(bk0 + 0u) * STRIDE + rc] = select(0.0, w.x, gk + 0u < k_dim);
                        tileB[(bk0 + 1u) * STRIDE + rc] = select(0.0, w.y, gk + 1u < k_dim);
                        tileB[(bk0 + 2u) * STRIDE + rc] = select(0.0, w.z, gk + 2u < k_dim);
                        tileB[(bk0 + 3u) * STRIDE + rc] = select(0.0, w.w, gk + 3u < k_dim);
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
                            tileB[b_off + 0u],
                            tileB[b_off + 1u],
                            tileB[b_off + 2u],
                            tileB[b_off + 3u]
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
    }

    // Coalesced f32 output writes with overflow-free interior fast path + guarded tails.
    let alpha = u.alpha;
    let r0 = acc0 * alpha;
    let r1 = acc1 * alpha;
    let r2 = acc2 * alpha;
    let r3 = acc3 * alpha;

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
