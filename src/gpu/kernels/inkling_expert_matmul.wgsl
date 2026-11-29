// inkling_expert_matmul.wgsl

// Indexed 3D expert matrix multiply for Inkling 2 Loop MoE:
// weights layout: [num_experts, out_dim, in_dim] row-major FP32
// input_per_route == 0: input is [num_tokens, in_dim] (gate_up_proj)
// input_per_route == 1: input is [num_tokens * top_k, in_dim] (down_proj)
// output layout: [num_tokens * top_k, out_dim]

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_tokens: u32,
    top_k: u32,
    in_dim: u32,
    out_dim: u32,
    input_per_route: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> top_k_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_routes = u.num_tokens * u.top_k;
    let total_elems = total_routes * u.out_dim;
    let idx = gid.x;
    if (idx >= total_elems) {
        return;
    }

    let route_idx = idx / u.out_dim;
    let out_col = idx % u.out_dim;
    let token_idx = route_idx / u.top_k;
    let expert_idx = top_k_indices[route_idx];

    let in_row = select(token_idx, route_idx, u.input_per_route == 1u);
    let in_base = in_row * u.in_dim;
    let w_base = (expert_idx * u.out_dim + out_col) * u.in_dim;

    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < u.in_dim; k = k + 1u) {
        acc = acc + input[in_base + k] * weights[w_base + k];
    }
    output[idx] = acc;
}
