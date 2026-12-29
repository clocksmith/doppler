// Register-Tiled Matrix Multiplication Kernel — FP32 Prefill
//
// C[M,N] = A[M,K] * B[K,N]  (transpose_b = 0)
// C[M,N] = A[M,K] * B[N,K]^T (transpose_b = 1)
//
// Design:
// - @workgroup_size(16, 16, 1) = 256 threads per workgroup
// - Coalesced axis mapping: col_g = lid.x (contiguous along N), row_g = lid.y
// - Each thread computes a 4 x 4 register tile of outputs (16 outputs)
// - Per workgroup: TILE_M=64 rows x TILE_N=64 cols = 4096 outputs (16x vs 16x16 matmul_f32)
// - K-tile: TILE_K=16 with +1 column-padded k-major storage (STRIDE=65):
//   tileA: 16*65 f32 (4,160 B) + tileB: 16*65 f32 (4,160 B) = 8,320 B total (< 8.2 KiB)
// - Coalesced global loads for A (along K) and for B in both transpose_b=0 (along N)
//   and transpose_b=1 (along K), with overflow-free fast paths and if-guarded tails
// - Sequential K-order 0..K-1 4x4 vec4<f32> fma outer product; zero shader-f16 requirement
//
// Dispatch convention (matrix-tile): workgroupsX = ceil(M / 64), workgroupsY = ceil(N / 64).
// wg_id.x indexes M-row tile; wg_id.y indexes N-column tile.

const TILE_M: u32 = 64u;
const TILE_N: u32 = 64u;
const TILE_K: u32 = 16u;
const STRIDE: u32 = 65u;           // +1 column stride eliminates 16-way LDS bank conflicts

const THREAD_M: u32 = 4u;
const THREAD_N: u32 = 4u;

const WG_X: u32 = 16u;
const WG_Y: u32 = 16u;

struct Uniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    transpose_b: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Workgroup storage: 4,160 B + 4,160 B = 8,320 B (< 8.2 KiB).
var<workgroup> tileA: array<f32, TILE_K * STRIDE>;
var<workgroup> tileB: array<f32, TILE_K * STRIDE>;

@compute @workgroup_size(WG_X, WG_Y, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    // Coalesced thread mapping: lid.x varies along N (contiguous across warp).
    let col_g = lid.x;                 // 0..15, col-local group
    let row_g = lid.y;                 // 0..15, row-local group
    let tid = row_g * WG_X + col_g;    // 0..255, linear thread id

    // Matrix-tile dispatch convention: wg_id.x = M-row tile, wg_id.y = N-column tile.
    let wg_row = wg_id.x * TILE_M;
    let wg_col = wg_id.y * TILE_N;
    let row_base = wg_row + row_g * THREAD_M;
    let col_base = wg_col + col_g * THREAD_N;

    // Staging coordinates:
    // - A [M, K] and transposed B [N, K]: 4 consecutive threads load 16 contiguous K f32 (64B)
    let rc_local = tid >> 2u;          // 0..63
    let k0_local = (tid & 3u) * 4u;    // 0, 4, 8, 12
    let g_a_row = wg_row + rc_local;
    let g_b1_col = wg_col + rc_local;

    // - Non-transposed B [K, N]: 16 consecutive threads load 64 contiguous N f32 (256B)
    let b0_k_local = tid >> 4u;        // 0..15
    let b0_c_local = (tid & 15u) * 4u; // 0, 4, ..., 60
    let g_b0_col = wg_col + b0_c_local;

    // 4x4 f32 accumulators (4 rows x vec4<f32> columns = 16 outputs per thread)
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let m_dim = u.M;
    let n_dim = u.N;
    let k_dim = u.K;
    let transpose_b = u.transpose_b != 0u;
    let num_tiles = select(0u, (k_dim + TILE_K - 1u) / TILE_K, k_dim > 0u);
    let full_b0_n4 = n_dim >= 4u && g_b0_col <= n_dim - 4u;
    let a_row0 = row_g * THREAD_M;
    let b_col0 = col_g * THREAD_N;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * TILE_K;
        let gk = k_base + k0_local;
        let full_k4 = k_dim >= 4u && gk <= k_dim - 4u;

        // Stage A tile (k-major padded, coalesced 4 threads x 4 f32 = 64B per row).
        if (g_a_row < m_dim && full_k4) {
            let a_base = g_a_row * k_dim + gk;
            tileA[(k0_local + 0u) * STRIDE + rc_local] = A[a_base + 0u];
            tileA[(k0_local + 1u) * STRIDE + rc_local] = A[a_base + 1u];
            tileA[(k0_local + 2u) * STRIDE + rc_local] = A[a_base + 2u];
            tileA[(k0_local + 3u) * STRIDE + rc_local] = A[a_base + 3u];
        } else {
            var av0: f32 = 0.0;
            var av1: f32 = 0.0;
            var av2: f32 = 0.0;
            var av3: f32 = 0.0;
            if (g_a_row < m_dim) {
                let a_base = g_a_row * k_dim + gk;
                if (gk + 0u < k_dim) { av0 = A[a_base + 0u]; }
                if (gk + 1u < k_dim) { av1 = A[a_base + 1u]; }
                if (gk + 2u < k_dim) { av2 = A[a_base + 2u]; }
                if (gk + 3u < k_dim) { av3 = A[a_base + 3u]; }
            }
            tileA[(k0_local + 0u) * STRIDE + rc_local] = av0;
            tileA[(k0_local + 1u) * STRIDE + rc_local] = av1;
            tileA[(k0_local + 2u) * STRIDE + rc_local] = av2;
            tileA[(k0_local + 3u) * STRIDE + rc_local] = av3;
        }

        // Stage B tile (k-major padded, coalesced in both transpose_b=0 and transpose_b=1).
        if (!transpose_b) {
            let g_b0_k = k_base + b0_k_local;
            let dst = b0_k_local * STRIDE + b0_c_local;
            if (g_b0_k < k_dim && full_b0_n4) {
                let b_base = g_b0_k * n_dim + g_b0_col;
                tileB[dst + 0u] = B[b_base + 0u];
                tileB[dst + 1u] = B[b_base + 1u];
                tileB[dst + 2u] = B[b_base + 2u];
                tileB[dst + 3u] = B[b_base + 3u];
            } else {
                var bv0: f32 = 0.0;
                var bv1: f32 = 0.0;
                var bv2: f32 = 0.0;
                var bv3: f32 = 0.0;
                if (g_b0_k < k_dim) {
                    let b_base = g_b0_k * n_dim + g_b0_col;
                    if (g_b0_col + 0u < n_dim) { bv0 = B[b_base + 0u]; }
                    if (g_b0_col + 1u < n_dim) { bv1 = B[b_base + 1u]; }
                    if (g_b0_col + 2u < n_dim) { bv2 = B[b_base + 2u]; }
                    if (g_b0_col + 3u < n_dim) { bv3 = B[b_base + 3u]; }
                }
                tileB[dst + 0u] = bv0;
                tileB[dst + 1u] = bv1;
                tileB[dst + 2u] = bv2;
                tileB[dst + 3u] = bv3;
            }
        } else {
            if (g_b1_col < n_dim && full_k4) {
                let b_base = g_b1_col * k_dim + gk;
                tileB[(k0_local + 0u) * STRIDE + rc_local] = B[b_base + 0u];
                tileB[(k0_local + 1u) * STRIDE + rc_local] = B[b_base + 1u];
                tileB[(k0_local + 2u) * STRIDE + rc_local] = B[b_base + 2u];
                tileB[(k0_local + 3u) * STRIDE + rc_local] = B[b_base + 3u];
            } else {
                var bv0: f32 = 0.0;
                var bv1: f32 = 0.0;
                var bv2: f32 = 0.0;
                var bv3: f32 = 0.0;
                if (g_b1_col < n_dim) {
                    let b_base = g_b1_col * k_dim + gk;
                    if (gk + 0u < k_dim) { bv0 = B[b_base + 0u]; }
                    if (gk + 1u < k_dim) { bv1 = B[b_base + 1u]; }
                    if (gk + 2u < k_dim) { bv2 = B[b_base + 2u]; }
                    if (gk + 3u < k_dim) { bv3 = B[b_base + 3u]; }
                }
                tileB[(k0_local + 0u) * STRIDE + rc_local] = bv0;
                tileB[(k0_local + 1u) * STRIDE + rc_local] = bv1;
                tileB[(k0_local + 2u) * STRIDE + rc_local] = bv2;
                tileB[(k0_local + 3u) * STRIDE + rc_local] = bv3;
            }
        }

        workgroupBarrier();

        // 4x4 vec4<f32> outer product preserving exact sequential K-order 0..K-1.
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

    // Coalesced f32 output writes with overflow-free interior fast path + guarded tails.
    let alpha = u.alpha;
    let r0 = acc0 * alpha;
    let r1 = acc1 * alpha;
    let r2 = acc2 * alpha;
    let r3 = acc3 * alpha;

    let full_m = m_dim >= 4u && row_base <= m_dim - 4u;
    let full_n = n_dim >= 4u && col_base <= n_dim - 4u;
    if (full_m && full_n) {
        let c0 = row_base * n_dim + col_base;
        let c1 = c0 + n_dim;
        let c2 = c1 + n_dim;
        let c3 = c2 + n_dim;
        C[c0 + 0u] = r0.x; C[c0 + 1u] = r0.y; C[c0 + 2u] = r0.z; C[c0 + 3u] = r0.w;
        C[c1 + 0u] = r1.x; C[c1 + 1u] = r1.y; C[c1 + 2u] = r1.z; C[c1 + 3u] = r1.w;
        C[c2 + 0u] = r2.x; C[c2 + 1u] = r2.y; C[c2 + 2u] = r2.z; C[c2 + 3u] = r2.w;
        C[c3 + 0u] = r3.x; C[c3 + 1u] = r3.y; C[c3 + 2u] = r3.z; C[c3 + 3u] = r3.w;
    } else {
        if (row_base + 0u < m_dim) {
            let c0 = (row_base + 0u) * n_dim + col_base;
            if (col_base + 0u < n_dim) { C[c0 + 0u] = r0.x; }
            if (col_base + 1u < n_dim) { C[c0 + 1u] = r0.y; }
            if (col_base + 2u < n_dim) { C[c0 + 2u] = r0.z; }
            if (col_base + 3u < n_dim) { C[c0 + 3u] = r0.w; }
        }
        if (row_base + 1u < m_dim) {
            let c1 = (row_base + 1u) * n_dim + col_base;
            if (col_base + 0u < n_dim) { C[c1 + 0u] = r1.x; }
            if (col_base + 1u < n_dim) { C[c1 + 1u] = r1.y; }
            if (col_base + 2u < n_dim) { C[c1 + 2u] = r1.z; }
            if (col_base + 3u < n_dim) { C[c1 + 3u] = r1.w; }
        }
        if (row_base + 2u < m_dim) {
            let c2 = (row_base + 2u) * n_dim + col_base;
            if (col_base + 0u < n_dim) { C[c2 + 0u] = r2.x; }
            if (col_base + 1u < n_dim) { C[c2 + 1u] = r2.y; }
            if (col_base + 2u < n_dim) { C[c2 + 2u] = r2.z; }
            if (col_base + 3u < n_dim) { C[c2 + 3u] = r2.w; }
        }
        if (row_base + 3u < m_dim) {
            let c3 = (row_base + 3u) * n_dim + col_base;
            if (col_base + 0u < n_dim) { C[c3 + 0u] = r3.x; }
            if (col_base + 1u < n_dim) { C[c3 + 1u] = r3.y; }
            if (col_base + 2u < n_dim) { C[c3 + 2u] = r3.z; }
            if (col_base + 3u < n_dim) { C[c3 + 3u] = r3.w; }
        }
    }
}
