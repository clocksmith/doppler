// AUTO-GENERATED from src/gpu/kernels/attention_streaming.wgsl.
// Edit the source kernel and src/gpu/kernels/codegen/wgsl-variants.js, then run `npm run kernels:codegen:sync`.
// Streaming Multi-Head Attention Kernel (workgroup-parallel 1-pass online softmax)
//
// Parallelizes head_dim across WORKGROUP_SIZE lanes (default 64) with 4-key
// batched dot-product reductions in 1 KiB of workgroup storage and bounded
// online-softmax reference rebasing. Compatible with all WebGPU devices and
// supports head_dim up to MAX_HEAD_DIM (512).

enable f16;

override WORKGROUP_SIZE: u32 = 64u;
const MAX_WORKGROUP_SIZE: u32 = 64u;
const MAX_HEAD_DIM: u32 = 512u;
const MAX_ELEMS_PER_LANE: u32 = 16u;
const REBASE_THRESHOLD: f32 = 4.0;

struct Uniforms {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    query_len: u32,
    scale: f32,
    is_causal: u32,
    start_pos: u32,  // Absolute position offset for causal masking
    attn_softcap: f32,    // Gemma 2: 50.0, 0 = disabled
    sliding_window: u32,  // Sliding window size (0 = disabled, >0 = window size)
    kv_len_source: u32,   // 0 = use uniform seq_len, 1 = use buffer
    kv_start: u32,
    page_size: u32,
    kv_layout: u32,
    bidirectional_span_start: u32,
    bidirectional_span_length: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> Q: array<f16>;
@group(0) @binding(2) var<storage, read> K: array<f16>;
@group(0) @binding(3) var<storage, read> V: array<f16>;
@group(0) @binding(4) var<storage, read_write> output: array<f16>;
@group(0) @binding(5) var<storage, read> kv_len_buffer: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

var<workgroup> shared_dots: array<vec4<f32>, MAX_WORKGROUP_SIZE>;
var<workgroup> shared_seq_len: u32;

fn load_q(idx: u32) -> f32 {
    return f32(Q[idx]);
}

fn load_k(idx: u32) -> f32 {
    return f32(K[idx]);
}

fn load_v(idx: u32) -> f32 {
    return f32(V[idx]);
}

fn store_output(idx: u32, val: f32) {
    output[idx] = f16(val);
}

fn get_kv_head_idx(query_head_idx: u32) -> u32 {
    let heads_per_kv = u.num_heads / u.num_kv_heads;
    return query_head_idx / heads_per_kv;
}

fn is_bidirectional_span_visible(abs_query: u32, abs_key: u32) -> bool {
    if (u.bidirectional_span_length == 0u) {
        return false;
    }
    let span_start = u.bidirectional_span_start;
    let span_end = span_start + u.bidirectional_span_length;
    return abs_query >= span_start
        && abs_query < span_end
        && abs_key >= span_start
        && abs_key < span_end;
}

fn is_masked(query_pos: u32, key_pos: u32) -> bool {
    let abs_query = query_pos + u.start_pos;
    let abs_key = u.kv_start + key_pos;
    // Causal mask
    if (u.is_causal != 0u && abs_key > abs_query) {
        if (is_bidirectional_span_visible(abs_query, abs_key)) { return false; }
        return true;
    }
    // Sliding window mask
    if (u.sliding_window > 0u && abs_query >= u.sliding_window) {
        if (abs_key < abs_query - u.sliding_window + 1u) { return true; }
    }
    return false;
}

fn get_kv_pos(key_pos: u32) -> u32 {
    let abs_key = u.kv_start + key_pos;
    if (u.kv_layout == 1u && u.sliding_window > 0u) {
        return abs_key % u.sliding_window;
    }
    if (u.kv_layout == 2u) {
        let page_idx = abs_key / u.page_size;
        let in_page = abs_key - (page_idx * u.page_size);
        let phys_page = page_table[page_idx];
        return phys_page * u.page_size + in_page;
    }
    return abs_key;
}

fn get_kv_len() -> u32 {
    if (u.kv_len_source == 0u) {
        return u.seq_len;
    }
    return kv_len_buffer[0];
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    let linear = wg_id.x;
    let tid = local_id.x;
    let num_heads = u.num_heads;
    let head_idx = linear % num_heads;
    let query_pos = linear / num_heads;

    if (query_pos >= u.query_len) { return; }

    let head_dim = u.head_dim;
    let elems = (head_dim + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    if (head_dim == 0u || head_dim > MAX_HEAD_DIM || WORKGROUP_SIZE == 0u
        || WORKGROUP_SIZE > MAX_WORKGROUP_SIZE || elems > MAX_ELEMS_PER_LANE) {
        return;
    }

    if (tid == 0u) {
        shared_seq_len = get_kv_len();
    }
    let seq_len = workgroupUniformLoad(&shared_seq_len);

    let kv_head_idx = get_kv_head_idx(head_idx);
    let scale = u.scale;
    let kv_stride = u.num_kv_heads * head_dim;
    let kv_head_offset = kv_head_idx * head_dim;

    var q_local: array<f32, MAX_ELEMS_PER_LANE>;
    var acc: array<f32, MAX_ELEMS_PER_LANE>;
    var acc_blk: array<f32, MAX_ELEMS_PER_LANE>;
    let q_offset = query_pos * num_heads * head_dim + head_idx * head_dim;
    for (var e: u32 = 0u; e < elems; e = e + 1u) {
        let d = tid + e * WORKGROUP_SIZE;
        if (d < head_dim) {
            q_local[e] = load_q(q_offset + d);
        } else {
            q_local[e] = 0.0;
        }
        acc[e] = 0.0;
        acc_blk[e] = 0.0;
    }

    var m_i: f32 = 0.0;
    var l_i: f32 = 0.0;
    var l_blk: f32 = 0.0;
    var blk_batches: u32 = 0u;
    var has_valid: bool = false;

    for (var k_base: u32 = 0u; k_base < seq_len; k_base = k_base + 4u) {
        let v0 = !is_masked(query_pos, k_base);
        let v1 = (k_base + 1u < seq_len) && !is_masked(query_pos, k_base + 1u);
        let v2 = (k_base + 2u < seq_len) && !is_masked(query_pos, k_base + 2u);
        let v3 = (k_base + 3u < seq_len) && !is_masked(query_pos, k_base + 3u);
        if (!v0 && !v1 && !v2 && !v3) { continue; }

        var off0: u32 = 0u;
        var off1: u32 = 0u;
        var off2: u32 = 0u;
        var off3: u32 = 0u;
        if (v0) { off0 = get_kv_pos(k_base) * kv_stride + kv_head_offset; }
        if (v1) { off1 = get_kv_pos(k_base + 1u) * kv_stride + kv_head_offset; }
        if (v2) { off2 = get_kv_pos(k_base + 2u) * kv_stride + kv_head_offset; }
        if (v3) { off3 = get_kv_pos(k_base + 3u) * kv_stride + kv_head_offset; }

        var partial = vec4<f32>(0.0);
        for (var e: u32 = 0u; e < elems; e = e + 1u) {
            let d = tid + e * WORKGROUP_SIZE;
            if (d < head_dim) {
                let qv = q_local[e];
                if (v0) { partial.x = partial.x + qv * load_k(off0 + d); }
                if (v1) { partial.y = partial.y + qv * load_k(off1 + d); }
                if (v2) { partial.z = partial.z + qv * load_k(off2 + d); }
                if (v3) { partial.w = partial.w + qv * load_k(off3 + d); }
            }
        }

        shared_dots[tid] = partial;
        workgroupBarrier();

        for (var stride: u32 = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                shared_dots[tid] = shared_dots[tid] + shared_dots[tid + stride];
            }
            workgroupBarrier();
        }

        var scores = shared_dots[0] * scale;
        workgroupBarrier();

        // Gemma 2 attention softcapping
        if (u.attn_softcap > 0.0) {
            if (v0) { scores.x = tanh(scores.x / u.attn_softcap) * u.attn_softcap; }
            if (v1) { scores.y = tanh(scores.y / u.attn_softcap) * u.attn_softcap; }
            if (v2) { scores.z = tanh(scores.z / u.attn_softcap) * u.attn_softcap; }
            if (v3) { scores.w = tanh(scores.w / u.attn_softcap) * u.attn_softcap; }
        }

        var m_batch: f32 = 0.0;
        var batch_has_score: bool = false;
        if (v0) {
            m_batch = scores.x;
            batch_has_score = true;
        }
        if (v1) {
            m_batch = select(scores.y, max(m_batch, scores.y), batch_has_score);
            batch_has_score = true;
        }
        if (v2) {
            m_batch = select(scores.z, max(m_batch, scores.z), batch_has_score);
            batch_has_score = true;
        }
        if (v3) {
            m_batch = select(scores.w, max(m_batch, scores.w), batch_has_score);
        }

        var correction: f32 = 1.0;
        var need_rescale: bool = false;
        if (!has_valid) {
            m_i = m_batch;
            has_valid = true;
        } else if (m_batch - m_i > REBASE_THRESHOLD) {
            correction = exp(m_i - m_batch);
            m_i = m_batch;
            need_rescale = true;
        }

        var w0: f32 = 0.0;
        var w1: f32 = 0.0;
        var w2: f32 = 0.0;
        var w3: f32 = 0.0;
        if (v0) { w0 = exp(scores.x - m_i); }
        if (v1) { w1 = exp(scores.y - m_i); }
        if (v2) { w2 = exp(scores.z - m_i); }
        if (v3) { w3 = exp(scores.w - m_i); }

        if (need_rescale) {
            l_i = (l_i + l_blk) * correction;
            l_blk = 0.0;
            blk_batches = 0u;
        }
        l_blk = l_blk + ((w0 + w1) + (w2 + w3));
        blk_batches = blk_batches + 1u;
        let fold_blk = (blk_batches == 16u);
        if (fold_blk) {
            l_i = l_i + l_blk;
            l_blk = 0.0;
            blk_batches = 0u;
        }

        for (var e: u32 = 0u; e < elems; e = e + 1u) {
            let d = tid + e * WORKGROUP_SIZE;
            if (d < head_dim) {
                if (need_rescale) {
                    acc[e] = (acc[e] + acc_blk[e]) * correction;
                    acc_blk[e] = 0.0;
                }
                var dv0: f32 = 0.0;
                var dv1: f32 = 0.0;
                var dv2: f32 = 0.0;
                var dv3: f32 = 0.0;
                if (v0) { dv0 = w0 * load_v(off0 + d); }
                if (v1) { dv1 = w1 * load_v(off1 + d); }
                if (v2) { dv2 = w2 * load_v(off2 + d); }
                if (v3) { dv3 = w3 * load_v(off3 + d); }
                acc_blk[e] = acc_blk[e] + ((dv0 + dv1) + (dv2 + dv3));
                if (fold_blk) {
                    acc[e] = acc[e] + acc_blk[e];
                    acc_blk[e] = 0.0;
                }
            }
        }
    }

    l_i = l_i + l_blk;
    for (var e: u32 = 0u; e < elems; e = e + 1u) {
        acc[e] = acc[e] + acc_blk[e];
    }

    let out_offset = query_pos * num_heads * head_dim + head_idx * head_dim;
    if (!has_valid || l_i <= 0.0) {
        for (var e: u32 = 0u; e < elems; e = e + 1u) {
            let d = tid + e * WORKGROUP_SIZE;
            if (d < head_dim) {
                store_output(out_offset + d, 0.0);
            }
        }
        return;
    }

    for (var e: u32 = 0u; e < elems; e = e + 1u) {
        let d = tid + e * WORKGROUP_SIZE;
        if (d < head_dim) {
            store_output(out_offset + d, acc[e] / l_i);
        }
    }
}
