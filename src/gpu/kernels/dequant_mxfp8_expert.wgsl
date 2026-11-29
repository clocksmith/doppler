// Single-expert MXFP8 dequantization slice kernel for Inkling 2 Mini.
// Unpacks [E, out_dim, in_dim] F8_E4M3 weights and [E, out_dim, in_dim / 32] U8 UE8M0
// 32-element power-of-two block scales 2^(scale - 127) into an F32 [out_dim, in_dim] slice.

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    expert_idx: u32,
    out_dim: u32,
    in_dim: u32,
    row_interleaved: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> expert_weights: array<u32>;
@group(0) @binding(2) var<storage, read> expert_scales: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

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
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.out_dim * u.in_dim;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let out_row = idx / u.in_dim;
    let col = idx % u.in_dim;

    var src_row = out_row;
    if (u.row_interleaved != 0u) {
        let half = u.out_dim >> 1u;
        src_row = select(2u * (out_row - half) + 1u, 2u * out_row, out_row < half);
    }

    let scale_cols = u.in_dim >> 5u;
    let weight_byte_off = ((u.expert_idx * u.out_dim + src_row) * u.in_dim) + col;
    let weight_val = decode_e4m3fn(read_weight_byte(weight_byte_off));

    let scale_byte_off = ((u.expert_idx * u.out_dim + src_row) * scale_cols) + (col >> 5u);
    let block_scale = decode_ue8m0(read_scale_byte(scale_byte_off));

    output[idx] = weight_val * block_scale;
}
