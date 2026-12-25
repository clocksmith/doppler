// Indexed packed NVFP4 expert matrix multiply for Inkling 2 Loop MoE (layers 0-19).
// Reads packed U8 E2M1 nibbles (even in low nibble, odd in high nibble) + F8_E4M3 16-element
// block scales directly without dequantizing expert banks. Applies the per-expert outer scale
// (expert_amax[e] / outer_scale_denom[0]) once outside the K-loop.
//
// A workgroup copies one route's input vector to workgroup memory, then every lane computes
// one whole output row. in_dim must be a multiple of 32; MAX_IN is at least in_dim.

requires packed_4x8_integer_dot_product;

override WORKGROUP_SIZE: u32 = 256u;
override MAX_IN: u32 = 4096u;

struct Uniforms {
    num_tokens: u32,
    top_k: u32,
    in_dim: u32,
    out_dim: u32,
    input_per_route: u32,
    row_interleaved: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> expert_weights: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> expert_scales: array<u32>;
@group(0) @binding(4) var<storage, read> expert_amax: array<f32>;
@group(0) @binding(5) var<storage, read> outer_scale_denom: array<f32>;
@group(0) @binding(6) var<storage, read> top_k_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;

var<workgroup> x: array<vec4<f32>, MAX_IN / 4u>;

const ONES: u32 = 0x01010101u;

// Four E2M1 codes, one in the low half of each byte, as twice their value: 0 1 2 3 4 6 8 12.
// Each byte holds 16 plus the signed value, so no byte borrows from its neighbor.
fn decode_e2m1x4(codes: u32) -> vec4<f32> {
    let mag = codes & 0x07070707u;
    let large = (mag >> 2u) & ONES;
    let twice = mag + (mag & (large * 3u)) + ((large & (mag >> 1u) & mag) << 1u);
    let negative = ((codes >> 3u) & ONES) * 255u;
    return vec4<f32>(unpack4xU8(0x10101010u + (twice & ~negative) - (twice & negative))) - 16.0f;
}

// One 16-weight block. The low nibbles are the even columns and the high nibbles the odd ones.
fn block_dot(at: u32, words: vec2<u32>) -> f32 {
    let a = x[at];
    let b = x[at + 1u];
    let c = x[at + 2u];
    let d = x[at + 3u];
    return dot(vec4<f32>(a.xz, b.xz), decode_e2m1x4(words.x))
        + dot(vec4<f32>(a.yw, b.yw), decode_e2m1x4(words.x >> 4u))
        + dot(vec4<f32>(c.xz, d.xz), decode_e2m1x4(words.y))
        + dot(vec4<f32>(c.yw, d.yw), decode_e2m1x4(words.y >> 4u));
}

fn read_scale(block: u32) -> f32 {
    let code = (expert_scales[block >> 2u] >> ((block & 3u) * 8u)) & 0xFFu;
    let sign = (code & 128u) << 24u;
    let magnitude = code & 127u;
    if (magnitude == 127u) {
        return bitcast<f32>(sign | 0x7fc00000u);
    }
    let mantissa = magnitude & 7u;
    if (magnitude < 8u) {
        return bitcast<f32>(sign | bitcast<u32>(f32(mantissa) * 0.001953125f));
    }
    return bitcast<f32>(sign | ((magnitude << 20u) + 0x3C000000u));
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32
) {
    let route = group.y;
    let vecs = u.in_dim >> 2u;
    let in_base = select(route / u.top_k, route, u.input_per_route != 0u) * vecs;
    for (var i = lane; i < vecs; i += WORKGROUP_SIZE) {
        x[i] = input[in_base + i];
    }
    workgroupBarrier();

    let out_row = group.x * WORKGROUP_SIZE + lane;
    if (out_row >= u.out_dim) {
        return;
    }
    let expert_idx = top_k_indices[route];
    var src_row = out_row;
    if (u.row_interleaved != 0u) {
        let half = u.out_dim >> 1u;
        src_row = select(2u * (out_row - half) + 1u, 2u * out_row, out_row < half);
    }

    let pairs = u.in_dim >> 5u;
    let first = (expert_idx * u.out_dim + src_row) * pairs;
    var acc = 0.0f;
    for (var p = 0u; p < pairs; p += 1u) {
        let words = expert_weights[first + p];
        let scale_at = (first + p) << 1u;
        acc = fma(block_dot(p * 8u, words.xy), read_scale(scale_at), acc);
        acc = fma(block_dot(p * 8u + 4u, words.zw), read_scale(scale_at + 1u), acc);
    }
    // The codes were decoded as twice their value.
    output[route * u.out_dim + out_row] = acc * 0.5f * (expert_amax[expert_idx] / outer_scale_denom[0]);
}
