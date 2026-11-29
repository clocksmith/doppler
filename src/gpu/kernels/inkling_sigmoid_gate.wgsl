// inkling_sigmoid_gate.wgsl

// Elementwise sigmoid gating before attention output projection:
// output[i] = attn_out[i] * sigmoid(gate_logits[i])

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> attn_out: array<f32>;
@group(0) @binding(2) var<storage, read> gate_logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.count) {
        return;
    }
    let g = 1.0 / (1.0 + exp(-gate_logits[idx]));
    output[idx] = attn_out[idx] * g;
}
