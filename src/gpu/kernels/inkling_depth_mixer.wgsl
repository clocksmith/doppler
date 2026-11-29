// inkling_depth_mixer.wgsl

// Depth-axis attention residual mixer for Inkling 2 Loop models.
// Implements both Inkling2LoopBlockAttentionResidual (num_queries = 1 or 3)
// and Inkling2LoopMessageAttentionResidual (num_queries = 4) in FP32.

override WORKGROUP_SIZE: u32 = 256u;

const MAX_DEPTH_STATES: u32 = 32u;

struct Uniforms {
    num_tokens: u32,
    num_states: u32,
    num_queries: u32,
    hidden_size: u32,
    query_offset: u32,
    eps: f32,
    inv_sqrt_d: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> stacked: array<f32>;
@group(0) @binding(2) var<storage, read> queries: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> shared_reduce: array<f32, 256>;
var<workgroup> shared_inv_rms: array<f32, 32>;
var<workgroup> shared_probs: array<f32, 32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let total_jobs = u.num_tokens * u.num_queries;
    let job_idx = wg_id.x;
    if (job_idx >= total_jobs) {
        return;
    }

    let token_idx = job_idx / u.num_queries;
    let query_idx = job_idx % u.num_queries;
    let tid = lid.x;
    let hidden_size = u.hidden_size;
    let num_states = min(u.num_states, MAX_DEPTH_STATES);
    let token_base = token_idx * num_states * hidden_size;
    let query_base = (u.query_offset + query_idx) * hidden_size;

    for (var s: u32 = 0u; s < num_states; s = s + 1u) {
        let state_base = token_base + s * hidden_size;
        var sum_sq: f32 = 0.0;
        var d: u32 = tid;
        while (d < hidden_size) {
            let v = stacked[state_base + d];
            sum_sq = sum_sq + v * v;
            d = d + WORKGROUP_SIZE;
        }
        shared_reduce[tid] = sum_sq;
        workgroupBarrier();

        var stride: u32 = WORKGROUP_SIZE >> 1u;
        while (stride > 0u) {
            if (tid < stride) {
                shared_reduce[tid] = shared_reduce[tid] + shared_reduce[tid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (tid == 0u) {
            let mean_sq = shared_reduce[0] / f32(hidden_size);
            shared_inv_rms[s] = inverseSqrt(mean_sq + u.eps);
        }
        workgroupBarrier();

        let inv_rms = shared_inv_rms[s];
        var dot_val: f32 = 0.0;
        d = tid;
        while (d < hidden_size) {
            let normed_v = stacked[state_base + d] * inv_rms;
            dot_val = dot_val + queries[query_base + d] * normed_v;
            d = d + WORKGROUP_SIZE;
        }
        shared_reduce[tid] = dot_val;
        workgroupBarrier();

        stride = WORKGROUP_SIZE >> 1u;
        while (stride > 0u) {
            if (tid < stride) {
                shared_reduce[tid] = shared_reduce[tid] + shared_reduce[tid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (tid == 0u) {
            shared_probs[s] = shared_reduce[0] * u.inv_sqrt_d;
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        var max_score: f32 = shared_probs[0];
        for (var s: u32 = 1u; s < num_states; s = s + 1u) {
            max_score = max(max_score, shared_probs[s]);
        }
        var sum_exp: f32 = 0.0;
        for (var s: u32 = 0u; s < num_states; s = s + 1u) {
            let e = exp(shared_probs[s] - max_score);
            shared_probs[s] = e;
            sum_exp = sum_exp + e;
        }
        let inv_sum = 1.0 / sum_exp;
        for (var s: u32 = 0u; s < num_states; s = s + 1u) {
            shared_probs[s] = shared_probs[s] * inv_sum;
        }
    }
    workgroupBarrier();

    let out_base = job_idx * hidden_size;
    var d: u32 = tid;
    while (d < hidden_size) {
        var acc: f32 = 0.0;
        for (var s: u32 = 0u; s < num_states; s = s + 1u) {
            let normed_v = stacked[token_base + s * hidden_size + d] * shared_inv_rms[s];
            acc = acc + shared_probs[s] * normed_v;
        }
        output[out_base + d] = acc;
        d = d + WORKGROUP_SIZE;
    }
}
