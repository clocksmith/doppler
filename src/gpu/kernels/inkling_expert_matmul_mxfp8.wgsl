// Indexed packed MXFP8 expert matrix multiply for Inkling 2 Loop MoE (layers 20-23).
// Reads packed F8_E4M3 weights + U8 UE8M0 32-element block scales 2^(scale - 127)
// directly without dequantizing expert banks.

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
@group(0) @binding(4) var<storage, read> top_k_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

var<workgroup> partial: array<f32, WORKGROUP_SIZE>;

fn read_weight_byte(byte_offset: u32) -> u32 {
    let word = expert_weights[byte_offset >> 2u];
    return (word >> ((byte_offset & 3u) * 8u)) & 0xFFu;
}

fn read_scale_byte(byte_offset: u32) -> u32 {
    let word = expert_scales[byte_offset >> 2u];
    return (word >> ((byte_offset & 3u) * 8u)) & 0xFFu;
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

fn decode_ue8m0(scale_byte: u32) -> f32 {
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

    let num_blocks = u.in_dim >> 5u;
    let row_index = expert_idx * u.out_dim + src_row;
    let row_weight_byte_base = row_index * u.in_dim;
    let row_scale_byte_base = row_index * num_blocks;

    var acc = 0.0f;
    for (var b = lane; b < num_blocks; b += WORKGROUP_SIZE) {
        let block_scale = decode_ue8m0(read_scale_byte(row_scale_byte_base + b));
        let k_base = b << 5u;
        let byte_base = row_weight_byte_base + k_base;
        var block_dot = 0.0f;
        for (var j = 0u; j < 32u; j += 1u) {
            let w = decode_e4m3fn(read_weight_byte(byte_base + j));
            block_dot = fma(input[in_base + k_base + j], w, block_dot);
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
        output[route * u.out_dim + out_row] = partial[0];
    }
}
