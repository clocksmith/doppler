// inkling_dynamic_short_conv.wgsl

// Causal dynamic-tap short convolution for Inkling 2 Loop full-attention K/V.
// Tap index lag=0 weights the current token, lag=1 weights t-1, etc.
// Residual scale: (dyn_conv(x) + x) / sqrt(2 * kernel_size + 1).
// static_weight layout: [kernel_size, width] (tap-major, matching HF static_weight).
// dynamic_weights layout: [num_tokens, num_heads, kernel_size].

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_tokens: u32,
    width: u32,
    kernel_size: u32,
    slot_offset: u32,
    num_heads: u32,
    head_dim: u32,
    inv_scale: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> history: array<f32>;
@group(0) @binding(3) var<storage, read> static_weight: array<f32>;
@group(0) @binding(4) var<storage, read> dynamic_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.num_tokens * u.width;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let token_idx = idx / u.width;
    let channel = idx % u.width;
    let head_idx = channel / u.head_dim;
    let k_size = u.kernel_size;
    let hist_len = k_size - 1u;
    let dyn_base = (token_idx * u.num_heads + head_idx) * k_size;

    var acc: f32 = 0.0;
    for (var lag: u32 = 0u; lag < k_size; lag = lag + 1u) {
        let ctx_pos = token_idx + hist_len - lag;
        var sample: f32 = 0.0;
        if (ctx_pos < hist_len) {
            sample = history[u.slot_offset + ctx_pos * u.width + channel];
        } else {
            let in_tok = ctx_pos - hist_len;
            sample = input[in_tok * u.width + channel];
        }
        let tap_w = static_weight[lag * u.width + channel] + dynamic_weights[dyn_base + lag];
        acc = acc + sample * tap_w;
    }

    let residual = input[idx];
    output[idx] = (acc + residual) * u.inv_scale;
}
