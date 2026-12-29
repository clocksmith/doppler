// AUTO-GENERATED from src/gpu/kernels/attention.wgsl.
// Edit the source kernel and src/gpu/kernels/codegen/wgsl-variants.js, then run `npm run kernels:codegen:sync`.
// Fused Multi-Head Attention Kernel
//
// Implements fused Q @ K^T -> scale -> mask -> softmax -> @ V for head_dim <= 64
// using a 2D [4, 32, 1] d-split vec4 workgroup (128 threads, 5,136 B WebGPU
// shared memory budget). Keeps the [ceil(query_len/32)*num_heads, 1, 1]
// dispatch grid unchanged while coalescing 128-thread K/V loads into shared
// memory, keeping per-thread Q/acc state in 4 vec4s, and uniformly pruning
// out-of-range causal and sliding-window KV blocks.

enable f16;

const BLOCK_SIZE: u32 = 32u;
const KV_BLOCK_SIZE: u32 = 8u;
const D_LANES: u32 = 4u;
const MAX_HEAD_DIM: u32 = 64u;
const MAX_HEAD_VECS: u32 = 16u;
const VECS_PER_LANE: u32 = 4u;
const NEG_INF: f32 = -3.402823e+38;

struct Uniforms {
    num_heads: u32,       // Number of query heads
    num_kv_heads: u32,    // Number of KV heads (for GQA)
    head_dim: u32,        // Dimension per head
    seq_len: u32,         // Current sequence length (for KV)
    query_len: u32,       // Query length (1 for decode, seq_len for prefill)
    scale: f32,           // 1/sqrt(head_dim)
    is_causal: u32,       // Apply causal mask (1 = yes)
    start_pos: u32,       // Absolute position offset for causal masking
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
@group(0) @binding(1) var<storage, read> Q: array<f16>;       // [query_len, num_heads, head_dim]
@group(0) @binding(2) var<storage, read> K: array<f16>;       // [seq_len, num_kv_heads, head_dim]
@group(0) @binding(3) var<storage, read> V: array<f16>;       // [seq_len, num_kv_heads, head_dim]
@group(0) @binding(4) var<storage, read_write> output: array<f16>; // [query_len, num_heads, head_dim]
@group(0) @binding(5) var<storage, read> kv_len_buffer: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

// Shared memory: 128 * 8 B (shared_block) + 1024 * 4 B (shared_dots) + 16 B (shared_seq_len) = 5,136 B.
var<workgroup> shared_block: array<vec4<f16>, KV_BLOCK_SIZE * MAX_HEAD_VECS>;
var<workgroup> shared_dots: array<f32, BLOCK_SIZE * KV_BLOCK_SIZE * D_LANES>;
var<workgroup> shared_seq_len: u32;

// Get KV head index for grouped query attention
fn get_kv_head_idx(query_head_idx: u32) -> u32 {
    let heads_per_kv = u.num_heads / u.num_kv_heads;
    return query_head_idx / heads_per_kv;
}

fn is_bidirectional_span_visible(abs_query: u32, abs_key: u32) -> bool {
    if (u.bidirectional_span_length == 0u) {
        return false;
    }
    let s = u.bidirectional_span_start;
    let len = u.bidirectional_span_length;
    return abs_query >= s && (abs_query - s) < len
        && abs_key >= s && (abs_key - s) < len;
}

// Check if position should be masked (causal + bidirectional span + sliding window)
fn is_masked(query_pos: u32, key_pos: u32) -> bool {
    let abs_query = query_pos + u.start_pos;
    let abs_key = u.kv_start + key_pos;

    if (u.is_causal != 0u && abs_key > abs_query) {
        if (is_bidirectional_span_visible(abs_query, abs_key)) {
            return false;
        }
        return true;
    }

    if (u.sliding_window > 0u && abs_query >= u.sliding_window) {
        if (abs_key < abs_query - u.sliding_window + 1u) {
            return true;
        }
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

// Main attention kernel - one workgroup per (query_block, head)
// Workgroups are dispatched linearly as: numQueryBlocks * numHeads.
@compute @workgroup_size(D_LANES, BLOCK_SIZE, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    let head_dim = u.head_dim;
    if (head_dim == 0u || head_dim > MAX_HEAD_DIM) {
        return;
    }

    let d_lane = local_id.x;
    let q_lane = local_id.y;
    let linear_tid = q_lane * D_LANES + d_lane;

    if (linear_tid == 0u) {
        shared_seq_len = select(kv_len_buffer[0], u.seq_len, u.kv_len_source == 0u);
    }
    let seq_len = workgroupUniformLoad(&shared_seq_len);

    let linear = wg_id.x;
    let num_heads = u.num_heads;
    let head_idx = linear % num_heads;
    let query_block_idx = linear / num_heads;

    let kv_head_idx = get_kv_head_idx(head_idx);
    let query_len = u.query_len;
    let scale = u.scale;
    let head_vecs = (head_dim + 3u) / 4u;

    let query_pos = query_block_idx * BLOCK_SIZE + q_lane;
    let valid_query = query_pos < query_len;

    var q_local: array<vec4<f32>, VECS_PER_LANE>;
    var acc: array<vec4<f32>, VECS_PER_LANE>;

    if (valid_query) {
        let q_offset = query_pos * num_heads * head_dim + head_idx * head_dim;
        for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
            let d0 = (i * D_LANES + d_lane) * 4u;
            var qv = vec4<f32>(0.0);
            if (d0 + 3u < head_dim) {
                let base = q_offset + d0;
                qv = vec4<f32>(
                    f32(Q[base]),
                    f32(Q[base + 1u]),
                    f32(Q[base + 2u]),
                    f32(Q[base + 3u])
                );
            } else if (d0 < head_dim) {
                let base = q_offset + d0;
                qv.x = f32(Q[base]);
                if (d0 + 1u < head_dim) { qv.y = f32(Q[base + 1u]); }
                if (d0 + 2u < head_dim) { qv.z = f32(Q[base + 2u]); }
            }
            q_local[i] = qv;
            acc[i] = vec4<f32>(0.0);
        }
    }

    var m_i: f32 = NEG_INF;
    var l_i: f32 = 0.0;

    // Uniform overflow-safe KV block pruning
    let block_first_q = query_block_idx * BLOCK_SIZE;
    let block_q_end = min(query_len, block_first_q + BLOCK_SIZE);
    let num_kv_blocks = (seq_len + KV_BLOCK_SIZE - 1u) / KV_BLOCK_SIZE;
    var kv_block_begin: u32 = 0u;
    var kv_block_end: u32 = num_kv_blocks;

    if (block_first_q >= query_len || seq_len == 0u) {
        kv_block_end = 0u;
    } else {
        let block_last_q = block_q_end - 1u;
        let no_q_wrap = block_last_q <= 0xffffffffu - u.start_pos;
        let no_kv_wrap = (seq_len - 1u) <= 0xffffffffu - u.kv_start;
        if (no_q_wrap && no_kv_wrap) {
            if (u.is_causal != 0u && u.bidirectional_span_length == 0u) {
                let block_max_abs_q = block_last_q + u.start_pos;
                if (block_max_abs_q < u.kv_start) {
                    kv_block_end = 0u;
                } else {
                    let diff = block_max_abs_q - u.kv_start;
                    if (diff < seq_len) {
                        let block_max_key_pos = diff + 1u;
                        kv_block_end = (block_max_key_pos + KV_BLOCK_SIZE - 1u) / KV_BLOCK_SIZE;
                    }
                }
            }
            if (u.sliding_window > 0u) {
                let block_min_abs_q = block_first_q + u.start_pos;
                if (block_min_abs_q >= u.sliding_window) {
                    let block_min_abs_key = block_min_abs_q - u.sliding_window + 1u;
                    if (block_min_abs_key > u.kv_start) {
                        let block_min_key_pos = min(seq_len, block_min_abs_key - u.kv_start);
                        kv_block_begin = block_min_key_pos / KV_BLOCK_SIZE;
                    }
                }
            }
        }
    }

    let kv_stride = u.num_kv_heads * head_dim;
    let load_k = linear_tid / MAX_HEAD_VECS;
    let load_v = linear_tid % MAX_HEAD_VECS;
    let load_d0 = load_v * 4u;

    for (var kv_block: u32 = kv_block_begin; kv_block < kv_block_end; kv_block = kv_block + 1u) {
        let kv_block_start = kv_block * KV_BLOCK_SIZE;
        let kp_load = kv_block_start + load_k;

        // Collaborative coalesced load of K block (128 threads = 8 keys * 16 vec4s)
        if (kp_load < seq_len && load_v < head_vecs) {
            let k_idx = get_kv_pos(kp_load);
            let base = k_idx * kv_stride + kv_head_idx * head_dim + load_d0;
            if (load_d0 + 3u < head_dim) {
                shared_block[linear_tid] = vec4<f16>(
                    K[base],
                    K[base + 1u],
                    K[base + 2u],
                    K[base + 3u]
                );
            } else {
                var kv = vec4<f16>(f16(0.0));
                kv.x = K[base];
                if (load_d0 + 1u < head_dim) { kv.y = K[base + 1u]; }
                if (load_d0 + 2u < head_dim) { kv.z = K[base + 2u]; }
                shared_block[linear_tid] = kv;
            }
        } else {
            shared_block[linear_tid] = vec4<f16>(f16(0.0));
        }

        workgroupBarrier();

        // Compute partial Q @ K^T dot products across the 4 d_lanes
        if (valid_query) {
            for (var k: u32 = 0u; k < KV_BLOCK_SIZE; k = k + 1u) {
                let kp = kv_block_start + k;
                var partial: f32 = 0.0;
                if (kp < seq_len && !is_masked(query_pos, kp)) {
                    let key_row = k * MAX_HEAD_VECS + d_lane;
                    for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
                        partial = partial + dot(q_local[i], vec4<f32>(shared_block[key_row + i * D_LANES]));
                    }
                }
                shared_dots[(q_lane * KV_BLOCK_SIZE + k) * D_LANES + d_lane] = partial;
            }
        }

        workgroupBarrier();

        // Collaborative coalesced load of V block into shared_block
        if (kp_load < seq_len && load_v < head_vecs) {
            let v_idx = get_kv_pos(kp_load);
            let base = v_idx * kv_stride + kv_head_idx * head_dim + load_d0;
            if (load_d0 + 3u < head_dim) {
                shared_block[linear_tid] = vec4<f16>(
                    V[base],
                    V[base + 1u],
                    V[base + 2u],
                    V[base + 3u]
                );
            } else {
                var vv = vec4<f16>(f16(0.0));
                vv.x = V[base];
                if (load_d0 + 1u < head_dim) { vv.y = V[base + 1u]; }
                if (load_d0 + 2u < head_dim) { vv.z = V[base + 2u]; }
                shared_block[linear_tid] = vv;
            }
        } else {
            shared_block[linear_tid] = vec4<f16>(f16(0.0));
        }

        workgroupBarrier();

        // Online softmax and V accumulation
        if (valid_query) {
            var scores: array<f32, KV_BLOCK_SIZE> = array<f32, KV_BLOCK_SIZE>();
            var key_active: array<u32, KV_BLOCK_SIZE> = array<u32, KV_BLOCK_SIZE>();
            var any_active: u32 = 0u;
            var block_max: f32 = NEG_INF;

            for (var k: u32 = 0u; k < KV_BLOCK_SIZE; k = k + 1u) {
                let kp = kv_block_start + k;
                if (kp < seq_len && !is_masked(query_pos, kp)) {
                    key_active[k] = 1u;
                    any_active = 1u;
                    let db = (q_lane * KV_BLOCK_SIZE + k) * D_LANES;
                    let dot_total = (shared_dots[db] + shared_dots[db + 1u])
                        + (shared_dots[db + 2u] + shared_dots[db + 3u]);
                    var s = dot_total * scale;
                    if (u.attn_softcap > 0.0) {
                        s = tanh(s / u.attn_softcap) * u.attn_softcap;
                    }
                    scores[k] = s;
                    block_max = max(block_max, s);
                }
            }

            if (any_active != 0u) {
                let m_new = max(m_i, block_max);
                let correction = exp(m_i - m_new);
                l_i = l_i * correction;
                for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
                    acc[i] = acc[i] * correction;
                }

                for (var k: u32 = 0u; k < KV_BLOCK_SIZE; k = k + 1u) {
                    if (key_active[k] == 0u) { continue; }
                    let p = exp(scores[k] - m_new);
                    l_i = l_i + p;
                    let value_row = k * MAX_HEAD_VECS + d_lane;
                    for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
                        acc[i] = fma(vec4<f32>(p), vec4<f32>(shared_block[value_row + i * D_LANES]), acc[i]);
                    }
                }
                m_i = m_new;
            }
        }

        workgroupBarrier();
    }

    // Normalize by sum and write output (always writes zeros when l_i == 0)
    if (valid_query) {
        let out_offset = query_pos * num_heads * head_dim + head_idx * head_dim;
        let inv_l_i = select(0.0, 1.0 / l_i, l_i > 0.0);
        for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
            let d0 = (i * D_LANES + d_lane) * 4u;
            if (d0 + 3u < head_dim) {
                let out_vec = acc[i] * inv_l_i;
                let base = out_offset + d0;
                output[base] = f16(out_vec.x);
                output[base + 1u] = f16(out_vec.y);
                output[base + 2u] = f16(out_vec.z);
                output[base + 3u] = f16(out_vec.w);
            } else if (d0 < head_dim) {
                let out_vec = acc[i] * inv_l_i;
                let base = out_offset + d0;
                output[base] = f16(out_vec.x);
                if (d0 + 1u < head_dim) { output[base + 1u] = f16(out_vec.y); }
                if (d0 + 2u < head_dim) { output[base + 2u] = f16(out_vec.z); }
            }
        }
    }
}
