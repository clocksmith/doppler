// LayerNorm Kernel
//
// LayerNorm(x) = (x - mean) / sqrt(var + eps) * weight + bias
//
// Uses workgroup reduction for mean and variance per token.

// =============================================================================
// Override Constants
// =============================================================================

override WORKGROUP_SIZE: u32 = 256u;
const MAX_WORKGROUP_SIZE: u32 = 256u;
override PARAMS_IS_F16: bool = false; // Weight/bias packed as f16 pairs

// =============================================================================
// Uniforms
// =============================================================================

struct Uniforms {
    size: u32,
    num_tokens: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

// =============================================================================
// Shared Memory
// =============================================================================

var<workgroup> shared_mean: array<f32, MAX_WORKGROUP_SIZE>;
var<workgroup> shared_m2: array<f32, MAX_WORKGROUP_SIZE>;
var<workgroup> shared_count: array<u32, MAX_WORKGROUP_SIZE>;

// =============================================================================
// Helpers
// =============================================================================

fn load_weight(idx: u32) -> f32 {
    if (PARAMS_IS_F16) {
        let packed = weight[idx >> 1u];
        let pair = unpack2x16float(packed);
        return select(pair.x, pair.y, (idx & 1u) == 1u);
    }
    return bitcast<f32>(weight[idx]);
}

fn load_bias(idx: u32) -> f32 {
    if (PARAMS_IS_F16) {
        let packed = bias[idx >> 1u];
        let pair = unpack2x16float(packed);
        return select(pair.x, pair.y, (idx & 1u) == 1u);
    }
    return bitcast<f32>(bias[idx]);
}

// =============================================================================
// Entry Point
// =============================================================================

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    let token_idx = wg_id.x;
    let thread_idx = local_id.x;
    let size = u.size;

    if (token_idx >= u.num_tokens) {
        return;
    }

    let base_offset = token_idx * size;

    var local_mean: f32 = 0.0;
    var local_m2: f32 = 0.0;
    var local_count: u32 = 0u;

    for (var idx: u32 = thread_idx; idx < size; idx = idx + WORKGROUP_SIZE) {
        let x = input[base_offset + idx];
        local_count = local_count + 1u;
        let delta = x - local_mean;
        local_mean = local_mean + delta / f32(local_count);
        let delta2 = x - local_mean;
        local_m2 = local_m2 + delta * delta2;
    }

    shared_mean[thread_idx] = local_mean;
    shared_m2[thread_idx] = local_m2;
    shared_count[thread_idx] = local_count;
    workgroupBarrier();

    for (var stride: u32 = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
        if (thread_idx < stride) {
            let count_a = shared_count[thread_idx];
            let count_b = shared_count[thread_idx + stride];
            if (count_b > 0u) {
                if (count_a == 0u) {
                    shared_mean[thread_idx] = shared_mean[thread_idx + stride];
                    shared_m2[thread_idx] = shared_m2[thread_idx + stride];
                    shared_count[thread_idx] = count_b;
                } else {
                    let total = count_a + count_b;
                    let mean_a = shared_mean[thread_idx];
                    let mean_b = shared_mean[thread_idx + stride];
                    let delta = mean_b - mean_a;
                    let weight_b = f32(count_b) / f32(total);
                    shared_mean[thread_idx] = mean_a + delta * weight_b;
                    shared_m2[thread_idx] = shared_m2[thread_idx] + shared_m2[thread_idx + stride]
                        + delta * delta * (f32(count_a) * weight_b);
                    shared_count[thread_idx] = total;
                }
            }
        }
        workgroupBarrier();
    }

    let mean = shared_mean[0];
    let variance = max(0.0, shared_m2[0] / f32(size));
    let inv_std = 1.0 / sqrt(variance + u.eps);

    workgroupBarrier();

    for (var idx: u32 = thread_idx; idx < size; idx = idx + WORKGROUP_SIZE) {
        let x = input[base_offset + idx];
        let norm = (x - mean) * inv_std;
        let y = norm * load_weight(idx) + load_bias(idx);
        output[base_offset + idx] = y;
    }
}
