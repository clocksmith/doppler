// inkling_scaled_l2_clip.wgsl

// Per-head learned scale + L2 clip + optional full-attention position log scaling.
// Used for Q states (threshold=22.6274...) and relative bias states (threshold=8.0).

override WORKGROUP_SIZE: u32 = 64u;

struct Uniforms {
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    start_pos: u32,
    use_log_scale: u32,
    threshold: f32,
    log_alpha: f32,
    log_n_floor: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> learned_scale: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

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

    let token_idx = job_idx / u.num_heads;
    let head_idx = job_idx % u.num_heads;
    let tid = lid.x;
    let head_dim = u.head_dim;
    let base = job_idx * head_dim;
    let scale_base = head_idx * head_dim;

    var sum_sq: f32 = 0.0;
    var d: u32 = tid;
    while (d < head_dim) {
        let v = input[base + d] * learned_scale[scale_base + d];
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

    let norm = sqrt(shared_reduce[0]);
    var factor: f32 = min(1.0, u.threshold / (norm + 1e-6));
    if (u.use_log_scale == 1u) {
        let pos = f32(u.start_pos + token_idx + 1u);
        let ratio = max(pos / u.log_n_floor, 1.0);
        factor = factor * (1.0 + u.log_alpha * log(ratio));
    }

    d = tid;
    while (d < head_dim) {
        output[base + d] = input[base + d] * learned_scale[scale_base + d] * factor;
        d = d + WORKGROUP_SIZE;
    }
}
