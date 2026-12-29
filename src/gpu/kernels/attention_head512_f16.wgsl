// Fused Multi-Head Attention Kernel (head_dim 512, f16 QKV + f16 output)
//
// Pure-f16 activation twin of attention_head512_f16kv.wgsl for Gemma-4 global
// prefill layers. Q/K/V and output buffers are f16; scores, sums, and accumulators
// stay in f32. Uses a 2D [8, 16, 1] d-split workgroup (128 threads, 12,304 B WebGPU
// shared memory budget) with reduced per-thread private arrays (128 -> 16 vec4s),
// coalesced K/V loads, and uniform causal/sliding-window block pruning.

enable f16;

const BLOCK_SIZE: u32 = 16u;
const KV_BLOCK_SIZE: u32 = 8u;
const D_LANES: u32 = 8u;
const HEAD_DIM: u32 = 512u;
const HEAD_DIM_VECS: u32 = 128u;
const VECS_PER_LANE: u32 = 16u;
const NEG_INF: f32 = -3.402823e+38;

struct Uniforms {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    query_len: u32,
    scale: f32,
    is_causal: u32,
    start_pos: u32,
    attn_softcap: f32,
    sliding_window: u32,
    kv_len_source: u32,
    kv_start: u32,
    page_size: u32,
    kv_layout: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> Q: array<f16>;
@group(0) @binding(2) var<storage, read> K: array<f16>;
@group(0) @binding(3) var<storage, read> V: array<f16>;
@group(0) @binding(4) var<storage, read_write> output: array<f16>;
@group(0) @binding(5) var<storage, read> kv_len_buffer: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

var<workgroup> shared_block: array<vec4<f16>, KV_BLOCK_SIZE * HEAD_DIM_VECS>;
var<workgroup> shared_dots: array<f32, BLOCK_SIZE * KV_BLOCK_SIZE * D_LANES>;
var<workgroup> shared_seq_len: u32;

fn zero_vec4_f16() -> vec4<f16> {
    return vec4<f16>(f16(0.0), f16(0.0), f16(0.0), f16(0.0));
}

fn get_kv_head_idx(query_head_idx: u32) -> u32 {
    let heads_per_kv = u.num_heads / u.num_kv_heads;
    return query_head_idx / heads_per_kv;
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

@compute @workgroup_size(D_LANES, BLOCK_SIZE, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>
) {
    if (u.head_dim != HEAD_DIM) {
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

    let query_pos = query_block_idx * BLOCK_SIZE + q_lane;
    let valid_query = query_pos < query_len;
    let abs_query = query_pos + u.start_pos;

    var q_local: array<vec4<f16>, VECS_PER_LANE>;
    var acc: array<vec4<f32>, VECS_PER_LANE>;

    if (valid_query) {
        let q_offset = query_pos * num_heads * HEAD_DIM + head_idx * HEAD_DIM;
        for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
            let d4 = i * D_LANES + d_lane;
            let base = q_offset + d4 * 4u;
            q_local[i] = vec4<f16>(
                Q[base],
                Q[base + 1u],
                Q[base + 2u],
                Q[base + 3u]
            );
            acc[i] = vec4<f32>(0.0);
        }
    }

    var m_i: f32 = NEG_INF;
    var l_i: f32 = 0.0;

    var min_key_pos: u32 = 0u;
    var max_key_pos: u32 = seq_len;

    if (valid_query) {
        if (u.is_causal != 0u) {
            if (abs_query < u.kv_start) {
                max_key_pos = 0u;
            } else {
                let causal_limit = abs_query - u.kv_start + 1u;
                max_key_pos = min(seq_len, causal_limit);
            }
        }
        if (u.sliding_window > 0u && abs_query >= u.sliding_window) {
            let min_abs_key = abs_query - u.sliding_window + 1u;
            if (min_abs_key > u.kv_start) {
                min_key_pos = min(seq_len, min_abs_key - u.kv_start);
            }
        }
    }

    let block_q_start = query_block_idx * BLOCK_SIZE;
    let block_q_end = min(query_len, block_q_start + BLOCK_SIZE);
    let num_kv_blocks = (seq_len + KV_BLOCK_SIZE - 1u) / KV_BLOCK_SIZE;
    var kv_block_begin: u32 = 0u;
    var kv_block_end: u32 = num_kv_blocks;

    if (block_q_start >= query_len || seq_len == 0u) {
        kv_block_end = 0u;
    } else {
        let block_min_abs_q = block_q_start + u.start_pos;
        let block_max_abs_q = (block_q_end - 1u) + u.start_pos;
        if (u.is_causal != 0u) {
            if (block_max_abs_q < u.kv_start) {
                kv_block_end = 0u;
            } else {
                let block_max_key_pos = min(seq_len, block_max_abs_q - u.kv_start + 1u);
                kv_block_end = (block_max_key_pos + KV_BLOCK_SIZE - 1u) / KV_BLOCK_SIZE;
            }
        }
        if (u.sliding_window > 0u && block_min_abs_q >= u.sliding_window) {
            let block_min_abs_key = block_min_abs_q - u.sliding_window + 1u;
            if (block_min_abs_key > u.kv_start) {
                let block_min_key_pos = min(seq_len, block_min_abs_key - u.kv_start);
                kv_block_begin = block_min_key_pos / KV_BLOCK_SIZE;
            }
        }
    }

    let kv_stride = u.num_kv_heads * HEAD_DIM;

    for (var kv_block: u32 = kv_block_begin; kv_block < kv_block_end; kv_block = kv_block + 1u) {
        let kv_block_start = kv_block * KV_BLOCK_SIZE;

        for (var k: u32 = 0u; k < KV_BLOCK_SIZE; k = k + 1u) {
            let kp = kv_block_start + k;
            let shared_row = k * HEAD_DIM_VECS;
            if (kp < seq_len) {
                let k_idx = get_kv_pos(kp);
                let base = k_idx * kv_stride + kv_head_idx * HEAD_DIM + linear_tid * 4u;
                shared_block[shared_row + linear_tid] = vec4<f16>(
                    K[base],
                    K[base + 1u],
                    K[base + 2u],
                    K[base + 3u]
                );
            } else {
                shared_block[shared_row + linear_tid] = zero_vec4_f16();
            }
        }

        workgroupBarrier();

        if (valid_query) {
            for (var k: u32 = 0u; k < KV_BLOCK_SIZE; k = k + 1u) {
                let kp = kv_block_start + k;
                var partial: f32 = 0.0;
                if (kp < seq_len && kp >= min_key_pos && kp < max_key_pos) {
                    let key_row = k * HEAD_DIM_VECS;
                    for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
                        let d4 = i * D_LANES + d_lane;
                        partial = partial + dot(
                            vec4<f32>(q_local[i]),
                            vec4<f32>(shared_block[key_row + d4])
                        );
                    }
                }
                shared_dots[(q_lane * KV_BLOCK_SIZE + k) * D_LANES + d_lane] = partial;
            }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < KV_BLOCK_SIZE; k = k + 1u) {
            let kp = kv_block_start + k;
            let shared_row = k * HEAD_DIM_VECS;
            if (kp < seq_len) {
                let v_idx = get_kv_pos(kp);
                let base = v_idx * kv_stride + kv_head_idx * HEAD_DIM + linear_tid * 4u;
                shared_block[shared_row + linear_tid] = vec4<f16>(
                    V[base],
                    V[base + 1u],
                    V[base + 2u],
                    V[base + 3u]
                );
            } else {
                shared_block[shared_row + linear_tid] = zero_vec4_f16();
            }
        }

        workgroupBarrier();

        if (valid_query) {
            var scores: array<f32, KV_BLOCK_SIZE> = array<f32, KV_BLOCK_SIZE>();
            var key_active: array<u32, KV_BLOCK_SIZE> = array<u32, KV_BLOCK_SIZE>();
            var any_active: u32 = 0u;
            var block_max: f32 = NEG_INF;

            for (var k: u32 = 0u; k < KV_BLOCK_SIZE; k = k + 1u) {
                let kp = kv_block_start + k;
                if (kp < seq_len && kp >= min_key_pos && kp < max_key_pos) {
                    key_active[k] = 1u;
                    any_active = 1u;
                    let db = (q_lane * KV_BLOCK_SIZE + k) * D_LANES;
                    let s0 = (shared_dots[db] + shared_dots[db + 1u])
                        + (shared_dots[db + 2u] + shared_dots[db + 3u]);
                    let s1 = (shared_dots[db + 4u] + shared_dots[db + 5u])
                        + (shared_dots[db + 6u] + shared_dots[db + 7u]);
                    var s = (s0 + s1) * scale;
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
                    let value_row = k * HEAD_DIM_VECS;
                    for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
                        let d4 = i * D_LANES + d_lane;
                        acc[i] = fma(vec4<f32>(p), vec4<f32>(shared_block[value_row + d4]), acc[i]);
                    }
                }
                m_i = m_new;
            }
        }

        workgroupBarrier();
    }

    if (valid_query) {
        let out_offset = query_pos * num_heads * HEAD_DIM + head_idx * HEAD_DIM;
        let inv_l_i = select(0.0, 1.0 / l_i, l_i > 0.0);
        for (var i: u32 = 0u; i < VECS_PER_LANE; i = i + 1u) {
            let d4 = i * D_LANES + d_lane;
            let out_vec = vec4<f16>(acc[i] * inv_l_i);
            let base = out_offset + d4 * 4u;
            output[base] = out_vec.x;
            output[base + 1u] = out_vec.y;
            output[base + 2u] = out_vec.z;
            output[base + 3u] = out_vec.w;
        }
    }
}
