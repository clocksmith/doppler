// Register-Tiled Matrix Multiplication Kernel - f16 weights, f32 activations
//
// High-throughput prefill matmul: f32 activations (A), f16 weights (B), f32 output (C).
// Each thread computes a 4x4 tile of C (16 outputs), vs 1 output in matmul_f16w_f32a.
// Workgroup tile: 64x64 with 16x16 = 256 threads.
// This yields 16x more outputs per workgroup than the base f16w_f32a kernel.
//
// C[M,N] = A[M,K] * B^T[N,K]  (transpose_b=1, RDRR row-major layout)
//
// Design:
// - f32 A storage (activations), f16 B storage (weights)
// - K=32 shared tiles with +1 stride padding (17) to eliminate LDS bank conflicts
// - f16 tileB storage halves weight LDS traffic while preserving lossless f16->f32 widening
// - Exact 16-K chunked f32 FMA accumulation matching the K=16 reduction tree bit-for-bit

enable f16;

// Tile dimensions
const TILE_M: u32 = 64u;       // Rows of C per workgroup
const TILE_N: u32 = 64u;       // Cols of C per workgroup
const TILE_K: u32 = 32u;       // K-dimension tile step (two 16-K accumulation halves)
const TILE_K_HALF: u32 = 16u;  // Per-chunk accumulation width

// Thread tile: each thread computes a 4x4 block of C
const THREAD_M: u32 = 4u;
const THREAD_N: u32 = 4u;

// Workgroup dimensions: 16x16 = 256 threads
const WG_M: u32 = 16u;
const WG_N: u32 = 16u;
const TILE_STRIDE: u32 = WG_M + 1u;          // +1 padding avoids 16-way shared-memory bank conflicts
const TILE_AREA: u32 = TILE_K * TILE_STRIDE; // 32 * 17 = 544 vec4 slots

// Shared memory, k-major: tileA[k * TILE_STRIDE + tx] holds rows tx*4..tx*4+3 of column k,
// tileB[k * TILE_STRIDE + ty] holds weight rows ty*4..ty*4+3 of column k as f16.
// Total workgroup storage: 544 * 16 B + 544 * 8 B = 13,056 bytes (< 16 KiB).
// Each thread stages whole vec4s only (never dynamically indexed component stores, which
// lower to racing read-modify-writes on Metal).
var<workgroup> tileA: array<vec4<f32>, TILE_AREA>;
var<workgroup> tileB: array<vec4<f16>, TILE_AREA>;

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
@group(0) @binding(2) var<storage, read> B: array<f16>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Guarded global reads; out-of-range elements stage as zero.
fn load_a(row: u32, col: u32) -> f32 {
    if (row < u.M && col < u.K) { return A[row * u.K + col]; }
    return 0.0;
}

fn load_b_f16(n: u32, col: u32) -> f16 {
    if (n < u.N && col < u.K) { return B[n * u.K + col]; }
    return f16(0.0);
}

@compute @workgroup_size(WG_M, WG_N, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    // Coalesced mapping: local_id.x varies along N for C stores and along K during staging.
    let ty = local_id.x;          // 0..15, maps to N dimension (and k0 within a 16-K half)
    let tx = local_id.y;          // 0..15, maps to M dimension (and 4-row staging group)
    let tid = tx * WG_N + ty;     // 0..255

    let group = tid >> 4u;        // 0..15 (== tx)
    let k0 = tid & 15u;           // 0..15 (== ty)
    let k1 = k0 + TILE_K_HALF;    // 16..31

    // Global row/col base for this thread's 4x4 output tile
    let row_base = wg_id.x * TILE_M + tx * THREAD_M;
    let col_base = wg_id.y * TILE_N + ty * THREAD_N;

    // Staging row/n bases (shared across 16 consecutive local_id.x lanes)
    let load_row = wg_id.x * TILE_M + group * THREAD_M;
    let load_n = wg_id.y * TILE_N + group * THREAD_N;
    let full_a_rows = u.M >= 4u && load_row <= u.M - 4u;
    let full_b_rows = u.N >= 4u && load_n <= u.N - 4u;

    // f32 accumulators: 4 rows x vec4<f32> columns = 16 outputs per thread
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let k_stride = u.K;
    let num_tiles = (k_stride + TILE_K - 1u) / TILE_K;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k_offset = t * TILE_K;
        let col0 = k_offset + k0;
        let col1 = k_offset + k1;
        let full_k = k_stride >= TILE_K && k_offset <= k_stride - TILE_K;
        let has_hi_k = k_stride > TILE_K_HALF && k_offset < k_stride - TILE_K_HALF;

        // Stage A tile (f32): 64 rows x up to 32 cols, coalesced across k0/k1.
        if (full_a_rows && full_k) {
            let a_base0 = load_row * k_stride + col0;
            let a_base1 = a_base0 + TILE_K_HALF;
            tileA[k0 * TILE_STRIDE + group] = vec4<f32>(
                A[a_base0],
                A[a_base0 + k_stride],
                A[a_base0 + 2u * k_stride],
                A[a_base0 + 3u * k_stride]
            );
            tileA[k1 * TILE_STRIDE + group] = vec4<f32>(
                A[a_base1],
                A[a_base1 + k_stride],
                A[a_base1 + 2u * k_stride],
                A[a_base1 + 3u * k_stride]
            );
        } else {
            tileA[k0 * TILE_STRIDE + group] = vec4<f32>(
                load_a(load_row, col0),
                load_a(load_row + 1u, col0),
                load_a(load_row + 2u, col0),
                load_a(load_row + 3u, col0)
            );
            if (has_hi_k) {
                tileA[k1 * TILE_STRIDE + group] = vec4<f32>(
                    load_a(load_row, col1),
                    load_a(load_row + 1u, col1),
                    load_a(load_row + 2u, col1),
                    load_a(load_row + 3u, col1)
                );
            }
        }

        // Stage B tile (f16): B is [N, K] (transposed), coalesced across k0/k1.
        if (full_b_rows && full_k) {
            let b_base0 = load_n * k_stride + col0;
            let b_base1 = b_base0 + TILE_K_HALF;
            tileB[k0 * TILE_STRIDE + group] = vec4<f16>(
                B[b_base0],
                B[b_base0 + k_stride],
                B[b_base0 + 2u * k_stride],
                B[b_base0 + 3u * k_stride]
            );
            tileB[k1 * TILE_STRIDE + group] = vec4<f16>(
                B[b_base1],
                B[b_base1 + k_stride],
                B[b_base1 + 2u * k_stride],
                B[b_base1 + 3u * k_stride]
            );
        } else {
            tileB[k0 * TILE_STRIDE + group] = vec4<f16>(
                load_b_f16(load_n, col0),
                load_b_f16(load_n + 1u, col0),
                load_b_f16(load_n + 2u, col0),
                load_b_f16(load_n + 3u, col0)
            );
            if (has_hi_k) {
                tileB[k1 * TILE_STRIDE + group] = vec4<f16>(
                    load_b_f16(load_n, col1),
                    load_b_f16(load_n + 1u, col1),
                    load_b_f16(load_n + 2u, col1),
                    load_b_f16(load_n + 3u, col1)
                );
            }
        }

        workgroupBarrier();

        // First 16-K chunked subtotal in F32 (matches K=16 reduction tree bit-for-bit).
        var t0 = vec4<f32>(0.0);
        var t1 = vec4<f32>(0.0);
        var t2 = vec4<f32>(0.0);
        var t3 = vec4<f32>(0.0);
        for (var k: u32 = 0u; k < TILE_K_HALF; k = k + 1u) {
            let a = tileA[k * TILE_STRIDE + tx];
            let b = vec4<f32>(tileB[k * TILE_STRIDE + ty]);
            t0 = fma(vec4<f32>(a.x), b, t0);
            t1 = fma(vec4<f32>(a.y), b, t1);
            t2 = fma(vec4<f32>(a.z), b, t2);
            t3 = fma(vec4<f32>(a.w), b, t3);
        }
        acc0 += t0;
        acc1 += t1;
        acc2 += t2;
        acc3 += t3;

        // Second 16-K chunked subtotal when this tile spans past k_offset + 16.
        if (has_hi_k) {
            var h0 = vec4<f32>(0.0);
            var h1 = vec4<f32>(0.0);
            var h2 = vec4<f32>(0.0);
            var h3 = vec4<f32>(0.0);
            for (var k: u32 = TILE_K_HALF; k < TILE_K; k = k + 1u) {
                let a = tileA[k * TILE_STRIDE + tx];
                let b = vec4<f32>(tileB[k * TILE_STRIDE + ty]);
                h0 = fma(vec4<f32>(a.x), b, h0);
                h1 = fma(vec4<f32>(a.y), b, h1);
                h2 = fma(vec4<f32>(a.z), b, h2);
                h3 = fma(vec4<f32>(a.w), b, h3);
            }
            acc0 += h0;
            acc1 += h1;
            acc2 += h2;
            acc3 += h3;
        }

        workgroupBarrier();
    }

    // Write 4x4 output tile (f32, coalesced along N)
    let alpha = u.alpha;
    let r0 = acc0 * alpha;
    let r1 = acc1 * alpha;
    let r2 = acc2 * alpha;
    let r3 = acc3 * alpha;

    if (u.M >= 4u && row_base <= u.M - 4u && u.N >= 4u && col_base <= u.N - 4u) {
        let c0 = row_base * u.N + col_base;
        let c1 = c0 + u.N;
        let c2 = c1 + u.N;
        let c3 = c2 + u.N;
        C[c0] = r0.x; C[c0 + 1u] = r0.y; C[c0 + 2u] = r0.z; C[c0 + 3u] = r0.w;
        C[c1] = r1.x; C[c1 + 1u] = r1.y; C[c1 + 2u] = r1.z; C[c1 + 3u] = r1.w;
        C[c2] = r2.x; C[c2 + 1u] = r2.y; C[c2 + 2u] = r2.z; C[c2 + 3u] = r2.w;
        C[c3] = r3.x; C[c3 + 1u] = r3.y; C[c3 + 2u] = r3.z; C[c3 + 3u] = r3.w;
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
