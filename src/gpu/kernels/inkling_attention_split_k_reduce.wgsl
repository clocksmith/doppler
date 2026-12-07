// inkling_attention_split_k_reduce.wgsl

// Pass 2 of Split-K streaming causal GQA attention for Inkling 2 Loop decode:
// Merges per-split online softmax partials (m, l, acc) and initializes the
// query-dependent attention sink exactly once per query head.

override WORKGROUP_SIZE: u32 = 64u;

const MAX_DIMS_PER_THREAD: u32 = 8u;

struct Uniforms {
    num_heads: u32,
    head_dim: u32,
    num_splits: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> partial_m: array<f32>;
@group(0) @binding(2) var<storage, read> partial_l: array<f32>;
@group(0) @binding(3) var<storage, read> partial_acc: array<f32>;
@group(0) @binding(4) var<storage, read> sinks: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head_idx = wg_id.x;
    if (head_idx >= u.num_heads) {
        return;
    }

    let tid = lid.x;
    let head_dim = u.head_dim;

    var m_total: f32 = sinks[head_idx];
    var l_total: f32 = 1.0;
    var acc_reg: array<f32, 8>;
    for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
        acc_reg[i] = 0.0;
    }

    for (var s: u32 = 0u; s < u.num_splits; s = s + 1u) {
        let slot = head_idx * u.num_splits + s;
        let l_s = partial_l[slot];
        if (l_s > 0.0) {
            let m_s = partial_m[slot];
            let new_m = max(m_total, m_s);
            let a_prev = exp(m_total - new_m);
            let a_split = exp(m_s - new_m);
            l_total = l_total * a_prev + l_s * a_split;
            m_total = new_m;
            let acc_base = slot * head_dim;
            for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
                let d = tid + i * WORKGROUP_SIZE;
                if (d < head_dim) {
                    acc_reg[i] = acc_reg[i] * a_prev + a_split * partial_acc[acc_base + d];
                }
            }
        }
    }

    let inv_l = 1.0 / l_total;
    let out_base = head_idx * head_dim;
    for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
        let d = tid + i * WORKGROUP_SIZE;
        if (d < head_dim) {
            output[out_base + d] = acc_reg[i] * inv_l;
        }
    }
}
