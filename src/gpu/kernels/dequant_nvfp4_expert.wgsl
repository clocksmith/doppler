// Single-expert NVFP4 dequantization slice kernel for Inkling 2 Mini.
// Unpacks [E, out_dim, in_dim / 2] U8 E2M1 nibbles (even in low nibble, odd in high nibble),
// F8_E4M3 [E, out_dim, in_dim / 16] 16-element block scales, and per-expert outer scale
// amax[expert] / outer_scale_denom[0] into an F32 [out_dim, in_dim] slice.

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
@group(0) @binding(3) var<storage, read> expert_amax: array<f32>;
@group(0) @binding(4) var<storage, read> outer_scale_denom: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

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

    let packed_cols = u.in_dim >> 1u;
    let scale_cols = u.in_dim >> 4u;
    let weight_byte_off = ((u.expert_idx * u.out_dim + src_row) * packed_cols) + (col >> 1u);
    let packed_byte = read_weight_byte(weight_byte_off);
    let nibble = select((packed_byte >> 4u) & 0xFu, packed_byte & 0xFu, (col & 1u) == 0u);

    let scale_byte_off = ((u.expert_idx * u.out_dim + src_row) * scale_cols) + (col >> 4u);
    let block_scale = decode_e4m3fn(read_scale_byte(scale_byte_off));
    let outer_scale = expert_amax[u.expert_idx] / outer_scale_denom[0];

    output[idx] = decode_e2m1(nibble) * block_scale * outer_scale;
}
