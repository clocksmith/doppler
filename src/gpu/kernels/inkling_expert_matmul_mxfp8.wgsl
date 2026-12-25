// Indexed packed MXFP8 expert matrix multiply for Inkling 2 Loop MoE (layers 20-23).
// Reads packed F8_E4M3 weights + U8 UE8M0 32-element block scales 2^(scale - 127)
// directly without dequantizing expert banks.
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
@group(0) @binding(4) var<storage, read> top_k_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

var<workgroup> x: array<vec4<f32>, MAX_IN / 4u>;

// Four E4M3 weights. Codes 127 and 255 (NaN) stay NaN.
fn decode_e4m3fnx4(word: u32) -> vec4<f32> {
    let magnitude = unpack4xU8(word & 0x7F7F7F7Fu);
    let sign = unpack4xU8((word >> 7u) & 0x01010101u) << vec4<u32>(31u);
    let normal = (magnitude << vec4<u32>(20u)) + 0x3C000000u;
    let small = bitcast<vec4<u32>>(vec4<f32>(magnitude) * 0.001953125f);
    let finite = select(normal, small, magnitude < vec4<u32>(8u));
    return bitcast<vec4<f32>>(sign | select(finite, vec4<u32>(0x7fc00000u), magnitude == vec4<u32>(127u)));
}

fn words_dot(at: u32, words: vec4<u32>) -> f32 {
    return dot(x[at], decode_e4m3fnx4(words.x))
        + dot(x[at + 1u], decode_e4m3fnx4(words.y))
        + dot(x[at + 2u], decode_e4m3fnx4(words.z))
        + dot(x[at + 3u], decode_e4m3fnx4(words.w));
}

fn read_scale(block: u32) -> f32 {
    let scale_byte = (expert_scales[block >> 2u] >> ((block & 3u) * 8u)) & 0xFFu;
    if (scale_byte == 0u) {
        return bitcast<f32>(0x00400000u);
    }
    if (scale_byte == 255u) {
        return 0.0f;
    }
    return bitcast<f32>(scale_byte << 23u);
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

    let blocks = u.in_dim >> 5u;
    let first = (expert_idx * u.out_dim + src_row) * blocks;
    var acc = 0.0f;
    for (var b = 0u; b < blocks; b += 1u) {
        let at = (first + b) << 1u;
        let sum = words_dot(b * 8u, expert_weights[at]) + words_dot(b * 8u + 4u, expert_weights[at + 1u]);
        acc = fma(sum, read_scale(first + b), acc);
    }
    output[route * u.out_dim + out_row] = acc;
}
