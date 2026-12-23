// Fused Q4_K matrix-vector product: F32 A, Q4_K B, F32 C, with F16 products and F32 totals.
//
// The input vector and its 32-value group sums go through workgroup memory once. A column
// is then split by weight blocks over THREADS_PER_COL lanes of one subgroup, which are
// added with shuffles. Arithmetic and its input range (|a| <= 32752) are those of
// fused_matmul_q4_widetile_f16_products.wgsl. K must be a multiple of 256 and at most MAX_K.

enable f16;
enable subgroups;
requires subgroup_id;

const NIBBLES: u32 = 0x0F0F0F0Fu;
const SIX_BITS: u32 = 0x3F3F3F3Fu;
const HIGH_BITS: u32 = 0x30303030u;

override WORKGROUP_SIZE: u32 = 256u;
override THREADS_PER_COL: u32 = 2u;
override MAX_K: u32 = 4096u;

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
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B_q4k: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> input: array<vec4<f16>, MAX_K / 4u>;
var<workgroup> sums: array<vec4<f32>, MAX_K / 128u>;

// Four four-term F16 products: input vectors [at, at + 4) times one nibble of each byte.
fn products(at: u32, words: vec4<u32>, shift: u32) -> vec4<f32> {
    let q = (words >> vec4<u32>(shift)) & vec4<u32>(NIBBLES);
    return vec4<f32>(vec4<f16>(
        dot(input[at], vec4<f16>(unpack4xU8(q.x)) - 8.0),
        dot(input[at + 1u], vec4<f16>(unpack4xU8(q.y)) - 8.0),
        dot(input[at + 2u], vec4<f16>(unpack4xU8(q.z)) - 8.0),
        dot(input[at + 3u], vec4<f16>(unpack4xU8(q.w)) - 8.0)));
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) local: u32,
        @builtin(subgroup_id) subgroup: u32, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_size) lanes: u32) {
    let vecs = u.K / 4u;
    for (var i = local; i < vecs; i += WORKGROUP_SIZE) { input[i] = vec4<f16>(A[i] * 0.0625); }
    workgroupBarrier();
    for (var i = local; i < u.K / 128u; i += WORKGROUP_SIZE) {
        var sum: vec4<f32>;
        for (var g = 0u; g < 4u; g++) {
            var part = vec4<f32>(0.0);
            for (var j = 0u; j < 8u; j++) { part += vec4<f32>(input[i * 32u + g * 8u + j]); }
            sum[g] = part.x + part.y + part.z + part.w;
        }
        sums[i] = sum;
    }
    workgroupBarrier();

    let thread = subgroup * lanes + lane;
    let col = wg.x * (WORKGROUP_SIZE / THREADS_PER_COL) + thread / THREADS_PER_COL;
    var total = 0.0f;
    if (col < u.N) {
        for (var b = thread % THREADS_PER_COL; b < u.num_blocks_per_row; b += THREADS_PER_COL) {
            let block = (col * u.num_blocks_per_row + b) * 9u;
            let head = B_q4k[block];
            let d = unpack2x16float(head.x);
            let scale_a = vec4<f32>(unpack4xU8(head.y & SIX_BITS)) * d.x;
            let scale_b = vec4<f32>(unpack4xU8((head.w & NIBBLES) | ((head.y >> 2u) & HIGH_BITS))) * d.x;
            let min_a = vec4<f32>(unpack4xU8(head.z & SIX_BITS)) * d.y - 8.0 * scale_a;
            let min_b = vec4<f32>(unpack4xU8(((head.w >> 4u) & NIBBLES) | ((head.z >> 2u) & HIGH_BITS))) * d.y - 8.0 * scale_b;
            total -= dot(min_a, sums[b * 2u]) + dot(min_b, sums[b * 2u + 1u]);
            for (var pair = 0u; pair < 4u; pair++) {
                let at = b * 64u + pair * 16u;
                let w0 = B_q4k[block + 1u + pair * 2u];
                let w1 = B_q4k[block + 2u + pair * 2u];
                // Low nibbles hold an even group, high nibbles the odd group after it.
                let even = products(at, w0, 0u) + products(at + 4u, w1, 0u);
                let odd = products(at + 8u, w0, 4u) + products(at + 12u, w1, 4u);
                let scales = select(scale_b, scale_a, pair < 2u);
                let s = select(scales.zw, scales.xy, (pair & 1u) == 0u);
                total += s.x * dot(even, vec4<f32>(1.0)) + s.y * dot(odd, vec4<f32>(1.0));
            }
        }
    }
    for (var step = 1u; step < THREADS_PER_COL; step <<= 1u) { total += subgroupShuffleXor(total, step); }
    if (col < u.N && thread % THREADS_PER_COL == 0u) { C[col] = total * u.alpha * 16.0; }
}
