// Decode attention for one query: F32 query and output, F16 keys and values.
//
// One workgroup serves one head. Its eight virtual 32-lane partitions share the visible
// keys, four keys at a time in turn, so the key loop is an eighth as long as one pass over
// the cache. Each lane holds HEAD_DIM / 32 components of the query and of the output: a
// score is one 32-lane subgroup reduction. Every partition keeps an online softmax
// (maximum, denominator, accumulator); the eight are merged once, in partition order,
// through workgroup memory. Supports any subgroup size that is a positive multiple of 32
// (Wave32 fast path via subgroupAdd, Wave64+ butterfly via subgroupShuffleXor). The
// visible keys are one range (causal, window).

enable f16;
enable subgroups;
requires subgroup_id;

const LANES: u32 = 32u;
const SPLITS: u32 = 8u;
const KEYS_PER_TURN: u32 = 4u;
const LOWEST: f32 = -3.402823e+38f;

override HEAD_DIM: u32;
const MAX_VECS: u32 = 4u;

struct Uniforms {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_len: u32,
    seq_len: u32,
    scale: f32,
    is_causal: u32,
    start_pos: u32,
    attn_softcap: f32,
    sliding_window: u32,
    kv_len_source: u32,
    kv_start: u32,
    page_size: u32,
    kv_layout: u32, // 0 contiguous, 1 ring, 2 paged
    _pad: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> Q: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec2<f16>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<f16>>;
@group(0) @binding(4) var<storage, read_write> output: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> kv_len_buffer: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

var<workgroup> split_maximum: array<f32, SPLITS>;
var<workgroup> split_denominator: array<f32, SPLITS>;
var<workgroup> split_acc: array<vec2<f32>, SPLITS * LANES * MAX_VECS>;

// Key positions [x, y) that the query sees, relative to kv_start.
fn visible_keys() -> vec2<u32> {
    var end = u.kv_len;
    if (u.kv_len_source != 0u) { end = kv_len_buffer[0]; }
    var first = 0u;
    if (u.is_causal != 0u) { end = min(end, max(u.start_pos + 1u, u.kv_start) - u.kv_start); }
    if (u.sliding_window > 0u && u.start_pos >= u.sliding_window) {
        first = max(u.start_pos - u.sliding_window + 1u, u.kv_start) - u.kv_start;
    }
    return vec2<u32>(first, end);
}

fn stored_position(key: u32) -> u32 {
    let position = u.kv_start + key;
    if (u.kv_layout == 1u && u.sliding_window > 0u) { return position % u.sliding_window; }
    if (u.kv_layout == 2u) { return page_table[position / u.page_size] * u.page_size + position % u.page_size; }
    return position;
}

fn sub32_add_v4(v: vec4<f32>, sgs: u32) -> vec4<f32> {
    if (sgs == 32u) { return subgroupAdd(v); }
    var x = v;
    x += subgroupShuffleXor(x, 16u);
    x += subgroupShuffleXor(x, 8u);
    x += subgroupShuffleXor(x, 4u);
    x += subgroupShuffleXor(x, 2u);
    x += subgroupShuffleXor(x, 1u);
    return x;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_size) sgs: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32
) {
    let head = wg.x;
    let lane = sg_lane & 31u;
    let split = subgroup * (sgs / LANES) + (sg_lane >> 5u);
    let vecs = HEAD_DIM / 64u;
    let head_vecs = HEAD_DIM / 2u;
    let kv_base = head / (u.num_heads / u.num_kv_heads) * head_vecs + lane;
    let kv_stride = u.num_kv_heads * head_vecs;
    let at = head * head_vecs + lane;

    var q: array<vec2<f32>, MAX_VECS>;
    var acc: array<vec2<f32>, MAX_VECS>;
    for (var d = 0u; d < vecs; d++) { q[d] = Q[at + d * LANES]; }
    var maximum = LOWEST;
    var denominator = 0.0f;

    let keys = visible_keys();
    let total_keys = select(0u, keys.y - keys.x, keys.y > keys.x);
    let turns = select(0u, (total_keys - 1u) / (SPLITS * KEYS_PER_TURN) + 1u, total_keys > 0u);
    for (var turn = 0u; turn < turns; turn++) {
        let key = keys.x + (turn * SPLITS + split) * KEYS_PER_TURN;
        let ahead = vec4<u32>(key, key + 1u, key + 2u, key + 3u);
        let live = vec4<bool>(total_keys > 0u) & (ahead < vec4<u32>(keys.y));
        var rows = vec4<u32>(0u);
        for (var i = 0u; i < 4u; i++) {
            if (live[i]) { rows[i] = stored_position(ahead[i]) * kv_stride + kv_base; }
        }
        var partial = vec4<f32>(0.0);
        for (var d = 0u; d < vecs; d++) {
            let row = rows + d * LANES;
            if (live.x) { partial.x += dot(q[d], vec2<f32>(K[row.x])); }
            if (live.y) { partial.y += dot(q[d], vec2<f32>(K[row.y])); }
            if (live.z) { partial.z += dot(q[d], vec2<f32>(K[row.z])); }
            if (live.w) { partial.w += dot(q[d], vec2<f32>(K[row.w])); }
        }
        var score = sub32_add_v4(partial, sgs) * u.scale;
        if (u.attn_softcap > 0.0) { score = tanh(score / u.attn_softcap) * u.attn_softcap; }
        score = select(vec4<f32>(LOWEST), score, live);
        let previous = maximum;
        maximum = max(previous, max(max(score.x, score.y), max(score.z, score.w)));
        let rescale = exp(previous - maximum);
        let weight = select(vec4<f32>(0.0), exp(score - maximum), live);
        denominator = denominator * rescale + weight.x + weight.y + weight.z + weight.w;
        for (var d = 0u; d < vecs; d++) {
            let row = rows + d * LANES;
            var contrib = acc[d] * rescale;
            if (live.x) { contrib += weight.x * vec2<f32>(V[row.x]); }
            if (live.y) { contrib += weight.y * vec2<f32>(V[row.y]); }
            if (live.z) { contrib += weight.z * vec2<f32>(V[row.z]); }
            if (live.w) { contrib += weight.w * vec2<f32>(V[row.w]); }
            acc[d] = contrib;
        }
    }

    if (lane == 0u) {
        split_maximum[split] = maximum;
        split_denominator[split] = denominator;
    }
    for (var d = 0u; d < vecs; d++) { split_acc[(split * MAX_VECS + d) * LANES + lane] = acc[d]; }
    workgroupBarrier();
    if (split != 0u) { return; }

    maximum = split_maximum[0];
    for (var s = 1u; s < SPLITS; s++) { maximum = max(maximum, split_maximum[s]); }
    denominator = 0.0;
    for (var d = 0u; d < vecs; d++) { acc[d] = vec2<f32>(0.0); }
    for (var s = 0u; s < SPLITS; s++) {
        let weight = exp(split_maximum[s] - maximum);
        denominator += split_denominator[s] * weight;
        for (var d = 0u; d < vecs; d++) { acc[d] += split_acc[(s * MAX_VECS + d) * LANES + lane] * weight; }
    }
    for (var d = 0u; d < vecs; d++) {
        output[at + d * LANES] = select(vec2<f32>(0.0), acc[d] / denominator, denominator > 0.0);
    }
}
