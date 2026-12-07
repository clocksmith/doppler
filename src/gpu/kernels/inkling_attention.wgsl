// inkling_attention.wgsl

// In-tile streaming causal GQA attention for Inkling 2 Loop models (F32 KV):
// - Reads past keys (k_pos < start_pos) from untouched KV cache (ring or contiguous)
//   and current-chunk keys (k_pos >= start_pos) directly from (k_new, v_new), so
//   multi-token prefill never clobbers live ring entries before reading them.
// - In-tile query-conditioned relative position bias (zero dense bias allocation)
// - Exact boundary at rel_extent: bias=0 for dist >= rel_extent, full-attention key still participates
// - Query-dependent attention sink initialized once in online softmax (no split-K double counting)
// - 4-key tiled dot reduction (BK=4, 16 dim lanes x 4 key lanes) to cut workgroup barriers 16x

override WORKGROUP_SIZE: u32 = 64u;

const MAX_DIMS_PER_THREAD: u32 = 8u;
const BK: u32 = 4u;

struct Uniforms {
    num_tokens: u32,
    start_pos: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_capacity: u32,
    window_size: u32,
    is_sliding: u32,
    is_ring: u32,
    d_rel: u32,
    rel_extent: u32,
    attn_scale: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read> k_new: array<f32>;
@group(0) @binding(5) var<storage, read> v_new: array<f32>;
@group(0) @binding(6) var<storage, read> rel_states: array<f32>;
@group(0) @binding(7) var<storage, read> rel_proj: array<f32>;
@group(0) @binding(8) var<storage, read> sinks: array<f32>;
@group(0) @binding(9) var<storage, read_write> output: array<f32>;

var<workgroup> shared_q: array<f32, 512>;
var<workgroup> shared_rel: array<f32, 64>;
var<workgroup> shared_dot: array<f32, 64>;
var<workgroup> shared_scores: array<f32, 4>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let total_jobs = u.num_tokens * u.num_heads;
    let job_idx = wg_id.x;
    if (job_idx >= total_jobs) {
        return;
    }

    let q_idx = job_idx / u.num_heads;
    let head_idx = job_idx % u.num_heads;
    let tid = lid.x;
    let head_dim = u.head_dim;
    let gqa_groups = u.num_heads / u.num_kv_heads;
    let kv_head = head_idx / gqa_groups;
    let kv_stride = u.num_kv_heads * head_dim;

    let q_base = job_idx * head_dim;
    let rel_base = job_idx * u.d_rel;
    let q_pos = u.start_pos + q_idx;

    var k_start: u32 = 0u;
    if (u.is_sliding == 1u && q_pos + 1u > u.window_size) {
        k_start = q_pos + 1u - u.window_size;
    }
    let k_end = q_pos + 1u;

    var acc_reg: array<f32, 8>;
    for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
        let d = tid + i * WORKGROUP_SIZE;
        shared_q[d] = select(0.0, q_buf[q_base + d], d < head_dim);
        acc_reg[i] = 0.0;
    }
    if (tid < 64u && tid < u.d_rel) {
        shared_rel[tid] = rel_states[rel_base + tid];
    }
    workgroupBarrier();

    let key_lane = tid >> 4u;
    let dim_lane = tid & 15u;

    var m_val: f32 = sinks[job_idx];
    var l_val: f32 = 1.0;

    for (var k_block: u32 = k_start; k_block < k_end; k_block = k_block + BK) {
        let k_pos = k_block + key_lane;
        var dot_part: f32 = 0.0;
        if (k_pos < k_end) {
            let from_new = k_pos >= u.start_pos;
            let phys_k = select(
                select(k_pos, k_pos % u.kv_capacity, u.is_ring == 1u),
                k_pos - u.start_pos,
                from_new
            );
            let kv_base = phys_k * kv_stride + kv_head * head_dim;
            if (from_new) {
                var d: u32 = dim_lane;
                while (d < head_dim) {
                    dot_part = dot_part + shared_q[d] * k_new[kv_base + d];
                    d = d + 16u;
                }
            } else {
                var d: u32 = dim_lane;
                while (d < head_dim) {
                    dot_part = dot_part + shared_q[d] * k_cache[kv_base + d];
                    d = d + 16u;
                }
            }
        }
        shared_dot[tid] = dot_part;
        workgroupBarrier();

        if (tid < BK) {
            let k_pos_lane = k_block + tid;
            if (k_pos_lane < k_end) {
                let slot = tid << 4u;
                var dot: f32 = 0.0;
                for (var lane: u32 = 0u; lane < 16u; lane = lane + 1u) {
                    dot = dot + shared_dot[slot + lane];
                }
                var score = dot * u.attn_scale;
                let dist = q_pos - k_pos_lane;
                if (dist < u.rel_extent) {
                    var rel_bias: f32 = 0.0;
                    if (u.d_rel <= 64u) {
                        for (var r: u32 = 0u; r < u.d_rel; r = r + 1u) {
                            rel_bias = rel_bias + shared_rel[r] * rel_proj[r * u.rel_extent + dist];
                        }
                    } else {
                        for (var r: u32 = 0u; r < u.d_rel; r = r + 1u) {
                            rel_bias = rel_bias + rel_states[rel_base + r] * rel_proj[r * u.rel_extent + dist];
                        }
                    }
                    score = score + rel_bias;
                }
                shared_scores[tid] = score;
            }
        }
        workgroupBarrier();

        let tile_valid = min(BK, k_end - k_block);
        var tile_max: f32 = m_val;
        for (var kk: u32 = 0u; kk < tile_valid; kk = kk + 1u) {
            tile_max = max(tile_max, shared_scores[kk]);
        }
        let alpha = exp(m_val - tile_max);
        l_val = l_val * alpha;
        m_val = tile_max;
        for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
            acc_reg[i] = acc_reg[i] * alpha;
        }
        for (var kk: u32 = 0u; kk < tile_valid; kk = kk + 1u) {
            let p = exp(shared_scores[kk] - m_val);
            l_val = l_val + p;
            let k_pos_k = k_block + kk;
            let from_new = k_pos_k >= u.start_pos;
            let phys_k = select(
                select(k_pos_k, k_pos_k % u.kv_capacity, u.is_ring == 1u),
                k_pos_k - u.start_pos,
                from_new
            );
            let kv_base = phys_k * kv_stride + kv_head * head_dim;
            if (from_new) {
                for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
                    let d = tid + i * WORKGROUP_SIZE;
                    if (d < head_dim) {
                        acc_reg[i] = acc_reg[i] + p * v_new[kv_base + d];
                    }
                }
            } else {
                for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
                    let d = tid + i * WORKGROUP_SIZE;
                    if (d < head_dim) {
                        acc_reg[i] = acc_reg[i] + p * v_cache[kv_base + d];
                    }
                }
            }
        }
    }

    let inv_l = 1.0 / l_val;
    for (var i: u32 = 0u; i < MAX_DIMS_PER_THREAD; i = i + 1u) {
        let d = tid + i * WORKGROUP_SIZE;
        if (d < head_dim) {
            output[q_base + d] = acc_reg[i] * inv_l;
        }
    }
}
