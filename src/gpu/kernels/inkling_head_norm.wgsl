// inkling_head_norm.wgsl

// Per-head unweighted norms for Inkling 2 Loop attention:
// - l2_clip: scales each head vector down to threshold when ||x||_2 > threshold (K)
// - unweighted_rmsnorm: x * rsqrt(mean(x^2) + eps) (V)

override WORKGROUP_SIZE: u32 = 64u;

struct Uniforms {
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    mode: u32,
    param: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

var<workgroup> shared_reduce: array<f32, 64>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let total_heads = u.num_tokens * u.num_heads;
    let job_idx = wg_id.x;
    if (job_idx >= total_heads) {
        return;
    }

    let tid = lid.x;
    let head_dim = u.head_dim;
    let base = job_idx * head_dim;

    var sum_sq: f32 = 0.0;
    var d: u32 = tid;
    while (d < head_dim) {
        let v = input[base + d];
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

    var scale: f32 = 1.0;
    if (u.mode == 0u) {
        let norm = sqrt(shared_reduce[0]);
        scale = min(1.0, u.param / (norm + 1e-6));
    } else {
        let mean_sq = shared_reduce[0] / f32(head_dim);
        scale = inverseSqrt(mean_sq + u.param);
    }

    d = tid;
    while (d < head_dim) {
        output[base + d] = input[base + d] * scale;
        d = d + WORKGROUP_SIZE;
    }
}
