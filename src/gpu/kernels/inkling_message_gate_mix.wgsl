// inkling_message_gate_mix.wgsl

// Final tanh blend for Inkling2LoopMessageGate:
// output[i] = (1 - tanh(forget_logits[i])) * hidden[i] + tanh(message_logits[i]) * message[i]

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> hidden: array<f32>;
@group(0) @binding(2) var<storage, read> message: array<f32>;
@group(0) @binding(3) var<storage, read> forget_logits: array<f32>;
@group(0) @binding(4) var<storage, read> message_logits: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

fn safe_tanh(x: f32) -> f32 {
    // f32 tanh(x) rounds to +-1.0 for |x| >= 9.01; guard before exp/sinh overflow
    // on D3D12/DXC (|x| > 88.72) while letting NaN fall through both comparisons.
    if (x >= 10.0) {
        return 1.0;
    }
    if (x <= -10.0) {
        return -1.0;
    }
    return tanh(x);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.count) {
        return;
    }
    let fg = safe_tanh(forget_logits[idx]);
    let mg = safe_tanh(message_logits[idx]);
    output[idx] = (1.0 - fg) * hidden[idx] + mg * message[idx];
}
