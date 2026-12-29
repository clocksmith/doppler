// AUTO-GENERATED from src/gpu/kernels/attention_prefill_lanes_f16kv.wgsl.
// Edit the source kernel and src/gpu/kernels/codegen/wgsl-variants.js, then run `npm run kernels:codegen:sync`.
// Prefill attention for 64-wide heads: F32 query and output, F16 keys and values, one
// virtual 32-lane partition per query. attention_prefill_lanes_f16kv.wgsl with two
// components per lane.
//
// Each of the 32 virtual lanes holds HEAD_DIM / 32 components of one query and of its
// output, so a score is one 32-lane subgroup reduction and nothing goes through workgroup
// memory. The softmax is online: (maximum, denominator, accumulator) are rescaled when the
// maximum grows. Supports any subgroup size that is a positive multiple of 32 (Wave32 fast
// path via subgroupAdd, Wave64+ butterfly via subgroupShuffleXor within each 32-lane
// partition). The visible keys of a query are always one range: causal, sliding-window,
// bidirectional-span and packed-sequence masks all are.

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
    let head = wg.x % u.num_heads;
    let query_base = (wg.x / u.num_heads) * QUERIES;
    if (query_base >= u.query_len) { return; }
    let vgroups_per_sg = sgs / LANES;
    if (query_base + subgroup * vgroups_per_sg >= u.query_len) { return; }

    let lane = sg_lane & 31u;
    let vgroup = subgroup * vgroups_per_sg + (sg_lane >> 5u);
    let query = query_base + vgroup;
    let valid_query = query < u.query_len;
    let safe_query = min(query, u.query_len - 1u);
    let vecs = HEAD_DIM / 64u;
    let head_vecs = HEAD_DIM / 2u;
    let kv_base = head / (u.num_heads / u.num_kv_heads) * head_vecs + lane;
    let kv_stride = u.num_kv_heads * head_vecs;
    let at = (safe_query * u.num_heads + head) * head_vecs + lane;

    var q: array<vec2<f32>, MAX_VECS>;
    var acc: array<vec2<f32>, MAX_VECS>;
    for (var d = 0u; d < vecs; d++) { q[d] = Q[at + d * LANES]; }
    var maximum = LOWEST;
    var denominator = 0.0f;

    let keys = select(vec2<u32>(0u, 0u), visible_keys(safe_query), valid_query);
    let has_keys = keys.x < keys.y;
    let sg_q0 = query_base + subgroup * vgroups_per_sg;
    let sg_q1 = min(query_base + (subgroup + 1u) * vgroups_per_sg - 1u, u.query_len - 1u);
    var loop_start = 0xffffffffu;
    var loop_end = 0u;
    for (var sq = sg_q0; sq <= sg_q1; sq++) {
        let sk = visible_keys(sq);
        if (sk.x < sk.y) {
            loop_start = min(loop_start, sk.x);
            loop_end = max(loop_end, sk.y);
        }
    }
    for (var key = loop_start; key < loop_end; key += 4u) {
        let ahead = vec4<u32>(key, key + 1u, key + 2u, key + 3u);
        let live = vec4<bool>(has_keys) & (ahead >= vec4<u32>(keys.x)) & (ahead < vec4<u32>(keys.y));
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
    if (valid_query) {
        for (var d = 0u; d < vecs; d++) {
            output[at + d * LANES] = select(vec2<f32>(0.0), acc[d] / denominator, denominator > 0.0);
        }
    }
}
