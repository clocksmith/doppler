// Indexed packed NVFP4 expert matrix multiply for Inkling 2 Loop MoE (layers 0-19).
// Reads packed U8 E2M1 nibbles (even in low nibble, odd in high nibble) + F8_E4M3 16-element
// block scales directly without dequantizing expert banks. Applies the per-expert outer scale
// (expert_amax[e] / outer_scale_denom[0]) once outside the inner K-loop.

override WORKGROUP_SIZE: u32 = 64u;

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
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> expert_weights: array<u32>;
@group(0) @binding(3) var<storage, read> expert_scales: array<u32>;
@group(0) @binding(4) var<storage, read> expert_amax: array<f32>;
@group(0) @binding(5) var<storage, read> outer_scale_denom: array<f32>;
@group(0) @binding(6) var<storage, read> top_k_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;

var<workgroup> partial: array<f32, WORKGROUP_SIZE>;

fn read_weight_byte(byte_offset: u32) -> u32 {
    let word = expert_weights[byte_offset >> 2u];
    return (word >> ((byte_offset & 3u) * 8u)) & 0xFFu;
}

fn read_scale_byte(byte_offset: u32) -> u32 {
    let word = expert_scales[byte_offset >> 2u];
    return (word >> ((byte_offset & 3u) * 8u)) & 0xFFu;
}

fn decode_e2m1(nibble: u32) -> f32 {
    let sign_bit = (nibble >> 3u) & 1u;
    let mag = nibble & 7u;
    var val: f32 = 0.0f;
    switch mag {
        case 0u: { val = 0.0f; }
        case 1u: { val = 0.5f; }
        case 2u: { val = 1.0f; }
        case 3u: { val = 1.5f; }
        case 4u: { val = 2.0f; }
        case 5u: { val = 3.0f; }
        case 6u: { val = 4.0f; }
        default: { val = 6.0f; }
    }
    return select(val, -val, sign_bit == 1u);
}

fn decode_e4m3fn(code: u32) -> f32 {
    let sign = (code & 128u) << 24u;
    let magnitude = code & 127u;
    if (magnitude == 127u) {
        return bitcast<f32>(sign | 0x7fc00000u);
    }
    let exponent = magnitude >> 3u;
    let mantissa = magnitude & 7u;
    if (exponent == 0u) {
        return bitcast<f32>(sign | bitcast<u32>(f32(mantissa) * 0.001953125f));
    }
    return bitcast<f32>(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32
) {
    let out_row = group.x;
    let route = group.y;
    let total_routes = u.num_tokens * u.top_k;
    if (out_row >= u.out_dim || route >= total_routes) {
        return;
    }

    let expert_idx = top_k_indices[route];
    let in_row = select(route / u.top_k, route, u.input_per_route != 0u);
    let in_base = in_row * u.in_dim;

    var src_row = out_row;
    if (u.row_interleaved != 0u) {
        let half = u.out_dim >> 1u;
        src_row = select(2u * (out_row - half) + 1u, 2u * out_row, out_row < half);
    }

    let num_blocks = u.in_dim >> 4u;
    let row_index = expert_idx * u.out_dim + src_row;
    let row_weight_byte_base = row_index * (u.in_dim >> 1u);
    let row_scale_byte_base = row_index * num_blocks;

    var acc = 0.0f;
    for (var b = lane; b < num_blocks; b += WORKGROUP_SIZE) {
        let block_scale = decode_e4m3fn(read_scale_byte(row_scale_byte_base + b));
        let k_base = b << 4u;
        let byte_base = row_weight_byte_base + (b << 3u);
        var block_dot = 0.0f;
        for (var j = 0u; j < 8u; j += 1u) {
            let packed = read_weight_byte(byte_base + j);
            let w0 = decode_e2m1(packed & 0xFu);
            let w1 = decode_e2m1((packed >> 4u) & 0xFu);
            let k0 = in_base + k_base + (j << 1u);
            block_dot = fma(input[k0], w0, block_dot);
            block_dot = fma(input[k0 + 1u], w1, block_dot);
        }
        acc = fma(block_dot, block_scale, acc);
    }

    partial[lane] = acc;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE >> 1u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        // Outer scale is applied once per output element outside the inner K-loop.
        let outer_scale = expert_amax[expert_idx] / outer_scale_denom[0];
        output[route * u.out_dim + out_row] = partial[0] * outer_scale;
    }
}
