// Fused Q4_K matmul for prefill: F32 A, Q4_K B, F32 C, with F16 products and F32 totals.
//
// Each thread owns one output column and TILE_M rows. A block of 256 inputs per row
// is shared through workgroup memory, and a weight is decoded once for all rows.
// For a 32-value group, sum(a * (s*q - m)) = s * sum(a * (q - 8)) - (m - 8*s) * sum(a),
// and sum(a) is the same for every column, so it is computed once per tile.
//
// Precision: a / 16 is rounded to F16, and only a four-term dot product is formed in
// F16; group sums, scales and totals are F32. Since |q - 8| <= 8, the dot product
// stays finite for |a| <= 32752. Larger inputs overflow to infinity: do not select
// this kernel for a model whose matmul inputs exceed that.

enable f16;

const BLOCK_VECS: u32 = 64u;
const BLOCK_U32S: u32 = 36u;
const GROUPS: u32 = 8u;
const NIBBLES: u32 = 0x0F0F0F0Fu;
const SIX_BITS: u32 = 0x3F3F3F3Fu;
const HIGH_BITS: u32 = 0x30303030u;
const MAX_TILE_M: u32 = 8u;

override TILE_M: u32 = 8u;
override TILE_N: u32 = 128u;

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

// Rows are adjacent, so the TILE_M values a thread needs next to each other are.
var<workgroup> tile: array<vec4<f16>, MAX_TILE_M * BLOCK_VECS>;
var<workgroup> group_sums: array<f32, MAX_TILE_M * GROUPS>;

fn load_input(row: u32, k: u32) -> f32 {
    if (row >= u.M || k >= u.K) { return 0.0; }
    return A[row * u.K + k];
}

fn row_sums(row: u32, first: u32) -> vec4<f32> {
    let at = row * GROUPS + first;
    return vec4<f32>(group_sums[at], group_sums[at + 1u], group_sums[at + 2u], group_sums[at + 3u]);
}

@compute @workgroup_size(TILE_N, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    if (TILE_M > MAX_TILE_M) { return; }
    let row_base = wg_id.y * TILE_M;
    let col = wg_id.x * TILE_N + lid.x;
    var totals: array<f32, MAX_TILE_M>;

    for (var b = 0u; b < u.num_blocks_per_row; b++) {
        for (var i = lid.x; i < TILE_M * BLOCK_VECS; i += TILE_N) {
            let row = row_base + i / BLOCK_VECS;
            let e = i % BLOCK_VECS;
            let k = b * 256u + e * 4u;
            let a = vec4<f32>(load_input(row, k), load_input(row, k + 1u), load_input(row, k + 2u), load_input(row, k + 3u));
            tile[e * TILE_M + i / BLOCK_VECS] = vec4<f16>(a * 0.0625);
        }
        workgroupBarrier();
        for (var i = lid.x; i < TILE_M * GROUPS; i += TILE_N) {
            let first = (i % GROUPS) * 8u;
            var sum = vec4<f32>(0.0);
            for (var j = 0u; j < 8u; j++) { sum += vec4<f32>(tile[(first + j) * TILE_M + i / GROUPS]); }
            group_sums[i] = sum.x + sum.y + sum.z + sum.w;
        }
        workgroupBarrier();

        if (col < u.N) {
            let block = (col * u.num_blocks_per_row + b) * BLOCK_U32S;
            let d = unpack2x16float(B_q4k[block]);
            let w0 = B_q4k[block + 1u];
            let w1 = B_q4k[block + 2u];
            let w2 = B_q4k[block + 3u];
            // Groups 0-3 and 4-7: scales, then minimums re-centred for q - 8.
            let scale_a = vec4<f32>(unpack4xU8(w0 & SIX_BITS)) * d.x;
            let scale_b = vec4<f32>(unpack4xU8((w2 & NIBBLES) | ((w0 >> 2u) & HIGH_BITS))) * d.x;
            let min_a = vec4<f32>(unpack4xU8(w1 & SIX_BITS)) * d.y - 8.0 * scale_a;
            let min_b = vec4<f32>(unpack4xU8(((w2 >> 4u) & NIBBLES) | ((w1 >> 2u) & HIGH_BITS))) * d.y - 8.0 * scale_b;
            for (var m = 0u; m < TILE_M; m++) {
                totals[m] -= dot(min_a, row_sums(m, 0u)) + dot(min_b, row_sums(m, 4u));
            }
            // Low nibbles hold an even group, high nibbles the odd group after it.
            for (var pair = 0u; pair < 4u; pair++) {
                var even = array<f32, MAX_TILE_M>();
                var odd = array<f32, MAX_TILE_M>();
                for (var j = 0u; j < 8u; j++) {
                    let packed = B_q4k[block + 4u + pair * 8u + j];
                    let q_even = vec4<f16>(unpack4xU8(packed & NIBBLES)) - 8.0;
                    let q_odd = vec4<f16>(unpack4xU8((packed >> 4u) & NIBBLES)) - 8.0;
                    let at = (pair * 16u + j) * TILE_M;
                    for (var m = 0u; m < TILE_M; m++) {
                        even[m] += f32(dot(tile[at + m], q_even));
                        odd[m] += f32(dot(tile[at + 8u * TILE_M + m], q_odd));
                    }
                }
                let scales = select(scale_b, scale_a, pair < 2u);
                let lane = (pair & 1u) * 2u;
                for (var m = 0u; m < TILE_M; m++) {
                    totals[m] += scales[lane] * even[m] + scales[lane + 1u] * odd[m];
                }
            }
        }
        workgroupBarrier();
    }

    if (col < u.N) {
        for (var m = 0u; m < TILE_M; m++) {
            if (row_base + m < u.M) { C[(row_base + m) * u.N + col] = totals[m] * u.alpha * 16.0; }
        }
    }
}
