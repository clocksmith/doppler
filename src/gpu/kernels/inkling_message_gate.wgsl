// inkling_message_gate.wgsl

// Rank-64 tanh message gate helpers for Inkling 2 Loop layers:
// 1. norm_concat: cat([unweighted_rmsnorm(hidden), unweighted_rmsnorm(message)], dim=-1)
// 2. mix: (1 - tanh(forget_logits)) * hidden + tanh(message_logits) * message

override WORKGROUP_SIZE: u32 = 256u;

struct NormConcatUniforms {
    num_tokens: u32,
    hidden_size: u32,
    eps: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> u_nc: NormConcatUniforms;
@group(0) @binding(1) var<storage, read> nc_hidden: array<f32>;
@group(0) @binding(2) var<storage, read> nc_message: array<f32>;
@group(0) @binding(3) var<storage, read_write> nc_output: array<f32>;

var<workgroup> shared_sq_h: array<f32, 256>;
var<workgroup> shared_sq_m: array<f32, 256>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn norm_concat(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let token_idx = wg_id.x;
    if (token_idx >= u_nc.num_tokens) {
        return;
    }
    let tid = lid.x;
    let hidden_size = u_nc.hidden_size;
    let base = token_idx * hidden_size;

    var sum_h: f32 = 0.0;
    var sum_m: f32 = 0.0;
    var d: u32 = tid;
    while (d < hidden_size) {
        let vh = nc_hidden[base + d];
        let vm = nc_message[base + d];
        sum_h = sum_h + vh * vh;
        sum_m = sum_m + vm * vm;
        d = d + WORKGROUP_SIZE;
    }
    shared_sq_h[tid] = sum_h;
    shared_sq_m[tid] = sum_m;
    workgroupBarrier();

    var stride: u32 = WORKGROUP_SIZE >> 1u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_sq_h[tid] = shared_sq_h[tid] + shared_sq_h[tid + stride];
            shared_sq_m[tid] = shared_sq_m[tid] + shared_sq_m[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_h = inverseSqrt(shared_sq_h[0] / f32(hidden_size) + u_nc.eps);
    let inv_m = inverseSqrt(shared_sq_m[0] / f32(hidden_size) + u_nc.eps);
    let out_base = token_idx * (2u * hidden_size);

    d = tid;
    while (d < hidden_size) {
        nc_output[out_base + d] = nc_hidden[base + d] * inv_h;
        nc_output[out_base + hidden_size + d] = nc_message[base + d] * inv_m;
        d = d + WORKGROUP_SIZE;
    }
}
