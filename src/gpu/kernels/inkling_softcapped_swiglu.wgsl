// inkling_softcapped_swiglu.wgsl

// Row-split softcapped SwiGLU activation for Inkling 2 Loop MoE experts:
// out = softcap(gate, gate_softcap) * sigmoid(gate) * softcap(up, up_softcap)
// where softcap(x, c) = tanh(x / c) * c, computed in FP32.

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_rows: u32,
    intermediate_size: u32,
    gate_softcap: f32,
    up_softcap: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> gate_up: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.num_rows * u.intermediate_size;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let row = idx / u.intermediate_size;
    let col = idx % u.intermediate_size;
    let in_base = row * (2u * u.intermediate_size);

    let gate = gate_up[in_base + col];
    let up = gate_up[in_base + u.intermediate_size + col];

    let sg = tanh(gate / u.gate_softcap) * u.gate_softcap;
    let sig_g = 1.0 / (1.0 + exp(-gate));
    let su = tanh(up / u.up_softcap) * u.up_softcap;
    output[idx] = sg * sig_g * su;
}
