// inkling_short_conv.wgsl

// Causal static short convolution for Inkling 2 Loop layers:
// Sliding K/V, post-attention, and post-MLP convolutions.
// Residual scale: (conv(x) + x) / sqrt(kernel_size + 1).
// Weight layout: [width, kernel_size] matching PyTorch Conv1d weight [C, 1, K].

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_tokens: u32,
    width: u32,
    kernel_size: u32,
    slot_offset: u32,
    inv_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> history: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.num_tokens * u.width;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let token_idx = idx / u.width;
    let channel = idx % u.width;
    let k_size = u.kernel_size;
    let hist_len = k_size - 1u;
    let w_base = channel * k_size;

    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < k_size; j = j + 1u) {
        let ctx_pos = token_idx + j;
        var sample: f32 = 0.0;
        if (ctx_pos < hist_len) {
            sample = history[u.slot_offset + ctx_pos * u.width + channel];
        } else {
            let in_tok = ctx_pos - hist_len;
            sample = input[in_tok * u.width + channel];
        }
        acc = acc + sample * weight[w_base + j];
    }

    let residual = input[idx];
    output[idx] = (acc + residual) * u.inv_scale;
}
