// inkling_pack_depth_state.wgsl

// Copies a [num_tokens, hidden_size] state tensor into slot state_idx of a
// [num_tokens, num_states, hidden_size] stacked depth-residual buffer.

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_tokens: u32,
    num_states: u32,
    state_idx: u32,
    hidden_size: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.num_tokens * u.hidden_size;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let token_idx = idx / u.hidden_size;
    let col = idx % u.hidden_size;
    let dst_idx = (token_idx * u.num_states + u.state_idx) * u.hidden_size + col;
    dst[dst_idx] = src[idx];
}
