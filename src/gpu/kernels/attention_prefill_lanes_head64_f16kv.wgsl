// AUTO-GENERATED from src/gpu/kernels/attention_prefill_lanes_f16kv.wgsl.
// Edit the source kernel and src/gpu/kernels/codegen/wgsl-variants.js, then run `npm run kernels:codegen:sync`.
// Prefill attention for 64-wide heads: F32 query and output, F16 keys and values, one
// subgroup per query. attention_prefill_lanes_f16kv.wgsl with two components per lane.
//
// Each of the 32 lanes holds HEAD_DIM / 32 components of one query and of its output, so
// a score is one subgroupAdd and nothing goes through workgroup memory. The softmax is
// online: (maximum, denominator, accumulator) are rescaled when the maximum grows.
// Requires a subgroup size of exactly 32. The visible keys of a query are always one
// range: causal, sliding-window, bidirectional-span and packed-sequence masks all are.

enable f16;
enable subgroups;
requires subgroup_id;

const LANES: u32 = 32u;
const QUERIES: u32 = 8u;
const LOWEST: f32 = -3.402823e+38f;

override HEAD_DIM: u32;
const MAX_VECS: u32 = 1u;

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
    kv_layout: u32, // 0 contiguous, 1 ring, 2 paged, 3 packed sequences
    bidirectional_span_start: u32,
    bidirectional_span_length: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> Q: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec2<f16>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<f16>>;
@group(0) @binding(4) var<storage, read_write> output: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> kv_len_buffer: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

// Key positions [x, y) that this query sees, relative to kv_start.
fn visible_keys(query: u32) -> vec2<u32> {
    var end = u.seq_len;
    if (u.kv_len_source != 0u) { end = kv_len_buffer[0]; }
    let position = query + u.start_pos;
    var first = 0u;
    if (u.is_causal != 0u) {
        var through = position + 1u;
        let span_end = u.bidirectional_span_start + u.bidirectional_span_length;
        if (position >= u.bidirectional_span_start && position < span_end) { through = max(through, span_end); }
        end = min(end, max(through, u.kv_start) - u.kv_start);
    }
    if (u.sliding_window > 0u && position >= u.sliding_window) {
        first = max(position - u.sliding_window + 1u, u.kv_start) - u.kv_start;
    }
    // Packed sequences: the table holds the first position of each query's own sequence.
    if (u.kv_layout == 3u) { first = max(first, page_table[query]); }
    return vec2<u32>(first, end);
}

fn stored_position(key: u32) -> u32 {
    let position = u.kv_start + key;
    if (u.kv_layout == 1u && u.sliding_window > 0u) { return position % u.sliding_window; }
    if (u.kv_layout == 2u) { return page_table[position / u.page_size] * u.page_size + position % u.page_size; }
    return position;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_invocation_id) lane: u32
) {
    let head = wg.x % u.num_heads;
    let query = (wg.x / u.num_heads) * QUERIES + subgroup;
    if (query >= u.query_len) { return; }
    let vecs = HEAD_DIM / 64u;
    let head_vecs = HEAD_DIM / 2u;
    let kv_base = head / (u.num_heads / u.num_kv_heads) * head_vecs + lane;
    let kv_stride = u.num_kv_heads * head_vecs;
    let at = (query * u.num_heads + head) * head_vecs + lane;

    var q: array<vec2<f32>, MAX_VECS>;
    var acc: array<vec2<f32>, MAX_VECS>;
    for (var d = 0u; d < vecs; d++) { q[d] = Q[at + d * LANES]; }
    var maximum = LOWEST;
    var denominator = 0.0f;

    let keys = visible_keys(query);
    for (var key = keys.x; key < keys.y; key += 4u) {
        let ahead = vec4<u32>(key, key + 1u, key + 2u, key + 3u);
        let live = ahead < vec4<u32>(keys.y);
        var rows: vec4<u32>;
        for (var i = 0u; i < 4u; i++) { rows[i] = stored_position(min(ahead[i], keys.y - 1u)) * kv_stride + kv_base; }
        var partial = vec4<f32>(0.0);
        for (var d = 0u; d < vecs; d++) {
            let row = rows + d * LANES;
            partial += vec4<f32>(dot(q[d], vec2<f32>(K[row.x])), dot(q[d], vec2<f32>(K[row.y])),
                dot(q[d], vec2<f32>(K[row.z])), dot(q[d], vec2<f32>(K[row.w])));
        }
        var score = subgroupAdd(partial) * u.scale;
        if (u.attn_softcap > 0.0) { score = tanh(score / u.attn_softcap) * u.attn_softcap; }
        score = select(vec4<f32>(LOWEST), score, live);
        let previous = maximum;
        maximum = max(previous, max(max(score.x, score.y), max(score.z, score.w)));
        let rescale = exp(previous - maximum);
        let weight = select(vec4<f32>(0.0), exp(score - maximum), live);
        denominator = denominator * rescale + weight.x + weight.y + weight.z + weight.w;
        for (var d = 0u; d < vecs; d++) {
            let row = rows + d * LANES;
            acc[d] = acc[d] * rescale + weight.x * vec2<f32>(V[row.x]) + weight.y * vec2<f32>(V[row.y])
                + weight.z * vec2<f32>(V[row.z]) + weight.w * vec2<f32>(V[row.w]);
        }
    }
    for (var d = 0u; d < vecs; d++) {
        output[at + d * LANES] = select(vec2<f32>(0.0), acc[d] / denominator, denominator > 0.0);
    }
}
