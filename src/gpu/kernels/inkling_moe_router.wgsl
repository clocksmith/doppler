// inkling_moe_router.wgsl

// FP32 sigmoid top-k router for Inkling 2 Loop MoE:
// - scores = sigmoid(router_logits)
// - top-k selection uses (scores + e_score_correction_bias)
// - routing weights gather unbiased scores, normalize by (sum + 1e-20), then multiply by route_scale

override WORKGROUP_SIZE: u32 = 1u;

const MAX_EXPERTS: u32 = 256u;
const MAX_TOP_K: u32 = 16u;

struct Uniforms {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
    route_scale: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> router_logits: array<f32>;
@group(0) @binding(2) var<storage, read> correction_bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> top_k_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> top_k_weights: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let token_idx = gid.x;
    if (token_idx >= u.num_tokens) {
        return;
    }

    let num_experts = min(u.num_experts, MAX_EXPERTS);
    let top_k = min(u.top_k, MAX_TOP_K);
    let base = token_idx * u.num_experts;

    var scores: array<f32, 256>;
    var biased: array<f32, 256>;
    var chosen: array<u32, 256>;

    for (var e: u32 = 0u; e < num_experts; e = e + 1u) {
        let s = 1.0 / (1.0 + exp(-router_logits[base + e]));
        scores[e] = s;
        biased[e] = s + correction_bias[e];
        chosen[e] = 0u;
    }

    var selected_idx: array<u32, 16>;
    var weight_sum: f32 = 0.0;

    for (var k: u32 = 0u; k < top_k; k = k + 1u) {
        var best_e: u32 = 0u;
        var best_val: f32 = -3.402823e+38;
        for (var e: u32 = 0u; e < num_experts; e = e + 1u) {
            if (chosen[e] == 0u && biased[e] > best_val) {
                best_val = biased[e];
                best_e = e;
            }
        }
        chosen[best_e] = 1u;
        selected_idx[k] = best_e;
        weight_sum = weight_sum + scores[best_e];
    }

    let norm_scale = u.route_scale / (weight_sum + 1e-20);
    let out_base = token_idx * u.top_k;
    for (var k: u32 = 0u; k < top_k; k = k + 1u) {
        let e_idx = selected_idx[k];
        top_k_indices[out_base + k] = e_idx;
        top_k_weights[out_base + k] = scores[e_idx] * norm_scale;
    }
}
