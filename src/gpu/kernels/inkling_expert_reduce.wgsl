// inkling_expert_reduce.wgsl

// Deterministic FP32 weighted reduction of top-k expert outputs:
// output[token, d] = sum_{k=0}^{top_k - 1} expert_outputs[(token * top_k + k) * hidden_size + d] * weights[token * top_k + k]

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_tokens: u32,
    top_k: u32,
    hidden_size: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> expert_outputs: array<f32>;
@group(0) @binding(2) var<storage, read> top_k_weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.num_tokens * u.hidden_size;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let token_idx = idx / u.hidden_size;
    let col = idx % u.hidden_size;
    let w_base = token_idx * u.top_k;

    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < u.top_k; k = k + 1u) {
        let w = top_k_weights[w_base + k];
        let e_val = expert_outputs[(w_base + k) * u.hidden_size + col];
        acc = acc + e_val * w;
    }
    output[idx] = acc;
}
