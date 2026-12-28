// Chunked Decode Attention Kernel (f16 KV)
//
// Optimized for models with few heads and large headDim (e.g., Gemma 3: 4 heads × 256 dim)
// Keys are read in tiles. In a tile every thread first scores keys of its own, then adds up its own
// dimension of the values, with a softmax that is carried from tile to tile.
//
// Dispatch: numHeads workgroups, each with 256 threads

enable f16;

// Keys taken at a time. The number of keys has no limit.
const KEY_TILE: u32 = 1024u;
const MAX_WORKGROUP_SIZE: u32 = 256u;

// Workgroup size for decode
override WORKGROUP_SIZE: u32 = 256u;  // Must match MAX_WORKGROUP_SIZE

struct Uniforms {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_len: u32,       // Current KV cache length
    seq_len: u32,      // Query length (1 for decode)
    scale: f32,
    is_causal: u32,
    start_pos: u32,
    attn_softcap: f32,    // Gemma 2: 50.0, 0 = disabled
    sliding_window: u32,  // Sliding window size (0 = disabled, >0 = window size)
    kv_len_source: u32,   // 0 = use uniform kv_len, 1 = use buffer
    kv_start: u32,
    page_size: u32,
    kv_layout: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f16>;
@group(0) @binding(3) var<storage, read> V: array<f16>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<storage, read> kv_len_buffer: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

var<workgroup> shared_scores: array<f32, KEY_TILE>;

fn get_kv_head_idx(query_head_idx: u32) -> u32 {
    let heads_per_kv = u.num_heads / u.num_kv_heads;
    return query_head_idx / heads_per_kv;
}

// Check if position should be masked (sliding window attention)
// For decode, query_pos = start_pos (we're at the latest position)
fn is_masked(key_pos: u32) -> bool {
    let abs_query = u.start_pos;
    let abs_key = u.kv_start + key_pos;
    // Causal mask (key must be <= query position)
    if (u.is_causal != 0u && abs_key > abs_query) { return true; }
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
        return u.kv_len;
    }
    return kv_len_buffer[0];
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let head_idx = workgroup_id.x;
    let tid = local_id.x;
    let head_dim = u.head_dim;
    let kv_len = get_kv_len();
    let scale = u.scale;
    let kv_head_idx = get_kv_head_idx(head_idx);

    if (WORKGROUP_SIZE > MAX_WORKGROUP_SIZE || head_dim > WORKGROUP_SIZE) {
        return;
    }

    let q_offset = head_idx * head_dim;
    var start_k: u32 = 0u;
    if (u.sliding_window > 0u && kv_len > u.sliding_window) {
        start_k = kv_len - u.sliding_window;
    }

    // A running softmax over tiles of keys: the largest score so far, the sum of the weights
    // relative to it, and this thread's dimension of the weighted values.
    var max_score: f32 = -3.402823e+38;
    var sum_exp: f32 = 0.0;
    var acc: f32 = 0.0;

    for (var tile: u32 = start_k; tile < kv_len; tile += KEY_TILE) {
        let tile_len = min(KEY_TILE, kv_len - tile);

        // Each thread scores its own keys of the tile.
        for (var k: u32 = tid; k < tile_len; k += WORKGROUP_SIZE) {
            var score: f32 = -3.402823e+38;
            if (!is_masked(tile + k)) {
                let k_offset = (get_kv_pos(tile + k) * u.num_kv_heads + kv_head_idx) * head_dim;
                var dot: f32 = 0.0;
                for (var d: u32 = 0u; d < head_dim; d++) {
                    dot += Q[q_offset + d] * f32(K[k_offset + d]);
                }
                score = dot * scale;
                // Gemma 2 attention softcapping
                if (u.attn_softcap > 0.0) {
                    score = tanh(score / u.attn_softcap) * u.attn_softcap;
                }
            }
            shared_scores[k] = score;
        }
        // Every thread reads the scores that the others wrote.
        workgroupBarrier();

        // Each thread adds its own dimension of all values of the tile.
        var tile_max: f32 = max_score;
        for (var k: u32 = 0u; k < tile_len; k++) {
            tile_max = max(tile_max, shared_scores[k]);
        }
        let rescale = exp(max_score - tile_max);
        max_score = tile_max;
        // Summed from zero in each tile: thousands of small weights added to one large sum round
        // the same way, and that loss would grow with the number of keys.
        var tile_sum: f32 = 0.0;
        var tile_acc: f32 = 0.0;
        for (var k: u32 = 0u; k < tile_len; k++) {
            let weight = exp(shared_scores[k] - max_score);
            tile_sum += weight;
            if (tid < head_dim) {
                let v_offset = (get_kv_pos(tile + k) * u.num_kv_heads + kv_head_idx) * head_dim;
                tile_acc += weight * f32(V[v_offset + tid]);
            }
        }
        sum_exp = sum_exp * rescale + tile_sum;
        acc = acc * rescale + tile_acc;
        // The next tile overwrites the scores: every thread must have read them.
        workgroupBarrier();
    }

    if (tid < head_dim) {
        // Without any weight acc is 0. A broken sum, which no comparison finds, leaves a broken acc, and that
        // has to reach the output: a plain 0 goes unnoticed.
        let value = select(acc, acc / sum_exp, sum_exp > 0.0);
        output[q_offset + tid] = value;
    }
}
