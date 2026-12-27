// AUTO-GENERATED from src/gpu/kernels/sample.wgsl.
// Edit the source kernel and src/gpu/kernels/codegen/wgsl-variants.js, then run `npm run kernels:codegen:sync`.
// sample_f16.wgsl: F16 storage, F32 sampling accumulation.

enable f16;

/**
 * GPU-Side Sampling Kernel
 *
 * Performs temperature scaling, top-k selection, softmax, and sampling
 * entirely on GPU. Only reads back the single selected token ID.
 *
 * Reduces readback from 1MB (256K vocab × 4 bytes) to 4 bytes.
 *
 * Every lane takes part in top-k, top-p and the draw: see "Selection without a sort".
 */

// Configuration
override WORKGROUP_SIZE: u32 = 256u;
const MAX_WORKGROUP_SIZE: u32 = 256u;
const NEG_INF: f32 = -3.402823e+38;

struct Uniforms {
    vocab_size: u32,
    top_k: u32,
    temperature: f32,
    random_value: f32,  // Pre-generated random [0,1) for sampling
    pad_token_id: u32,
    logit_softcap: f32,  // Gemma 2: 30.0, 0.0 = disabled
    output_index: u32,   // Index into output token buffer
    top_p: f32,
}

// Apply softcapping: softcap * tanh(x / softcap)
// Returns x unchanged if softcap <= 0
fn apply_softcap(x: f32, softcap: f32) -> f32 {
    if (softcap <= 0.0) {
        return x;
    }
    return softcap * tanh(x / softcap);
}

fn candidate_beats(candidate_value: f32, candidate_index: u32, best_value: f32, best_index: u32) -> bool {
    if (candidate_index == 0xffffffffu) { return false; }
    if (best_index == 0xffffffffu) { return true; }
    if (candidate_value > best_value) {
        return true;
    }
    if (candidate_value < best_value) {
        return false;
    }
    return candidate_index < best_index;
}

fn finite_candidate(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f16>;              // [vocabSize]
@group(0) @binding(2) var<storage, read_write> output: array<u32>;         // [N] - selected tokens
@group(0) @binding(3) var<storage, read_write> topk_indices: array<atomic<u32>>;    // search state
@group(0) @binding(4) var<storage, read_write> topk_logits: array<atomic<u32>>;     // bins


// Scores retain their F32 bits.
fn load_score(i: u32) -> f32 { return bitcast<f32>(atomicLoad(&topk_logits[i])); }
fn store_score(i: u32, value: f32) { atomicStore(&topk_logits[i], bitcast<u32>(value)); }

fn load_index(i: u32) -> u32 { return atomicLoad(&topk_indices[i]); }
fn store_index(i: u32, value: u32) { atomicStore(&topk_indices[i], value); }

// Shared memory for workgroup-level reduction
var<workgroup> shared_values: array<f32, MAX_WORKGROUP_SIZE>;
var<workgroup> shared_indices: array<u32, MAX_WORKGROUP_SIZE>;

// Selection without a sort. The candidates are ranked by score, then by token index. Every
// pass adds the weights of all candidates into 256 bins by one byte of their score, and
// one lane picks the bin that holds the target; four passes give the exact score.
// Up to three searches run: the top-k limit, the top-p limit, then the drawn token.
// Weights are integers of 3 x 13 bits, so a sum does not depend on the order of adding.
// The top-k search only counts; the later searches skip every token below its limit.
const BINS: u32 = 256u;
const BIN_WORDS: u32 = 4u; // three weight parts and the number of candidates
const LAST_DIGIT: u32 = 3u;
const MARK_WORDS: u32 = 64u;
const NO_TOKEN: u32 = 0xffffffffu;

// Search state in topk_indices; the bins are in topk_logits.
const MAXIMUM: u32 = 0u;    // highest key, 0 when there is no candidate
const PREFIX: u32 = 1u;     // leading bytes of the key found so far
const DIGIT: u32 = 2u;
const STAGE: u32 = 3u;
const TARGET: u32 = 4u;     // two words: what is still to be passed over
const BEFORE: u32 = 6u;     // two words: weight ranked before the current bin
const TOTAL: u32 = 8u;      // two words: weight within the limits, 0 before the first one
const TIE_RANK: u32 = 10u;
const LIMIT: u32 = 11u;     // lowest key within the limits
const EXCESS: u32 = 12u;    // candidates with that key that top-k leaves out
const TIE_COUNTS: u32 = 16u; // one word for each workgroup

const STAGE_TOP_K: u32 = 0u;
const STAGE_TOP_P: u32 = 1u;
const STAGE_DRAW: u32 = 2u;

var<workgroup> group_bins: array<atomic<u32>, 1024>;
var<workgroup> read_bins: array<vec4<u32>, 256>;
var<workgroup> group_result: atomic<u32>;
var<workgroup> group_marks: array<atomic<u32>, MARK_WORDS>;
var<workgroup> chosen_group: u32;
var<workgroup> chosen_rank: u32;

fn sample_group_count() -> u32 {
    return min(256u, (u.vocab_size + 255u) / 256u);
}

fn group_tokens() -> u32 {
    let groups = sample_group_count();
    return (u.vocab_size + groups - 1u) / groups;
}

// Keys order like the scores; 0 marks a token that is not a candidate.
fn score_key(token: u32) -> u32 {
    let raw = f32(logits[token]);
    if (token == u.pad_token_id || !finite_candidate(raw)) { return 0u; }
    let value = apply_softcap(raw, u.logit_softcap);
    if (value == 0.0) { return 0x80000000u; }
    let bits = bitcast<u32>(value);
    return select(bits | 0x80000000u, ~bits, bits >= 0x80000000u);
}

fn key_score(key: u32) -> f32 {
    return bitcast<f32>(select(~key, key & 0x7fffffffu, key >= 0x80000000u));
}

// exp((score - maximum) / temperature) in units of 2^-39, as three 13-bit parts.
fn weight_parts(key: u32) -> vec3<u32> {
    let maximum = key_score(load_index(MAXIMUM));
    let score = key_score(key);
    if (score < maximum - 100.0 * u.temperature) { return vec3<u32>(0u); }
    let high = min(exp((score - maximum) / u.temperature), 1.0) * 8192.0;
    let middle = fract(high) * 8192.0;
    return vec3<u32>(u32(high), u32(middle), u32(fract(middle) * 8192.0));
}

// 64-bit integers as (low, high).
fn wide_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    return vec2<u32>(low, a.y + b.y + select(0u, 1u, low < a.x));
}

fn wide_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn wide_less(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn wide_parts(parts: vec3<u32>) -> vec2<u32> {
    let high = vec2<u32>(parts.x << 26u, parts.x >> 6u);
    let middle = vec2<u32>(parts.y << 13u, parts.y >> 19u);
    return wide_add(wide_add(high, middle), vec2<u32>(parts.z, 0u));
}

fn wide_to_f32(a: vec2<u32>) -> f32 { return f32(a.y) * 4294967296.0 + f32(a.x); }

fn wide_from_f32(value: f32) -> vec2<u32> {
    let high = floor(value / 4294967296.0);
    return vec2<u32>(u32(value - high * 4294967296.0), u32(high));
}

fn load_wide(i: u32) -> vec2<u32> { return vec2<u32>(load_index(i), load_index(i + 1u)); }

fn store_wide(i: u32, value: vec2<u32>) {
    store_index(i, value.x);
    store_index(i + 1u, value.y);
}

fn begin_stage(previous: u32) {
    var stage = previous;
    if (stage == STAGE_TOP_K && u.top_k >= u.vocab_size) { stage = STAGE_TOP_P; }
    if (stage == STAGE_TOP_P && u.top_p >= 1.0) { stage = STAGE_DRAW; }
    store_index(STAGE, stage);
    store_index(DIGIT, 0u);
    store_index(PREFIX, 0u);
    store_wide(BEFORE, vec2<u32>(0u));
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn select_start(@builtin(local_invocation_id) lid: vec3<u32>) {
    for (var i = lid.x; i < BINS * BIN_WORDS; i += WORKGROUP_SIZE) { atomicStore(&topk_logits[i], 0u); }
    if (lid.x != 0u) { return; }
    store_index(LIMIT, 1u);
    store_index(EXCESS, 0u);
    store_index(MAXIMUM, 0u);
    store_wide(TOTAL, vec2<u32>(0u));
    begin_stage(STAGE_TOP_K);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn select_maximum(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let end = min(u.vocab_size, (wgid.x + 1u) * group_tokens());
    var best = 0u;
    for (var token = wgid.x * group_tokens() + lid.x; token < end; token += WORKGROUP_SIZE) {
        best = max(best, score_key(token));
    }
    atomicMax(&group_result, best);
    workgroupBarrier();
    if (lid.x == 0u) { atomicMax(&topk_indices[MAXIMUM], atomicLoad(&group_result)); }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn select_count(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let shift = 24u - 8u * load_index(DIGIT);
    let prefix = load_index(PREFIX);
    let lowest = load_index(LIMIT);
    let weighted = load_index(STAGE) != STAGE_TOP_K;
    let end = min(u.vocab_size, (wgid.x + 1u) * group_tokens());
    for (var token = wgid.x * group_tokens() + lid.x; token < end; token += WORKGROUP_SIZE) {
        let key = score_key(token);
        // The two shifts keep each below 32 bits.
        if (key < lowest || ((key >> shift) >> 8u) != prefix) { continue; }
        let base = ((key >> shift) & 255u) * BIN_WORDS;
        atomicAdd(&group_bins[base + 3u], 1u);
        if (weighted) {
            let parts = weight_parts(key);
            atomicAdd(&group_bins[base], parts.x);
            atomicAdd(&group_bins[base + 1u], parts.y);
            atomicAdd(&group_bins[base + 2u], parts.z);
        }
    }
    workgroupBarrier();
    for (var i = lid.x; i < BINS * BIN_WORDS; i += WORKGROUP_SIZE) {
        let value = atomicLoad(&group_bins[i]);
        if (value != 0u) { atomicAdd(&topk_logits[i], value); }
    }
}

// What a search passes over: the first position whose cumulative count or weight exceeds it.
fn stage_target(stage: u32) -> vec2<u32> {
    var counted = vec4<u32>(0u);
    for (var bin = 0u; bin < BINS; bin++) { counted += read_bins[bin]; }
    if (stage == STAGE_TOP_K) { return vec2<u32>(min(u.top_k, counted.w) - 1u, 0u); }
    var total = load_wide(TOTAL);
    if (all(total == vec2<u32>(0u))) {
        total = wide_sub(wide_parts(counted.xyz),
            wide_parts(weight_parts(load_index(LIMIT)) * load_index(EXCESS)));
        store_wide(TOTAL, total);
    }
    let last = wide_sub(total, vec2<u32>(1u, 0u));
    var goal = wide_from_f32(u.random_value * wide_to_f32(total));
    if (stage == STAGE_TOP_P) {
        // The shortest prefix that reaches top_p exceeds one unit less than it.
        goal = wide_from_f32(ceil(u.top_p * wide_to_f32(total)));
        if (any(goal != vec2<u32>(0u))) { goal = wide_sub(goal, vec2<u32>(1u, 0u)); }
    }
    return select(last, goal, wide_less(goal, last));
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn select_bin(@builtin(local_invocation_id) lid: vec3<u32>) {
    for (var bin = lid.x; bin < BINS; bin += WORKGROUP_SIZE) {
        let base = bin * BIN_WORDS;
        for (var part = 0u; part < BIN_WORDS; part++) {
            read_bins[bin][part] = atomicExchange(&topk_logits[base + part], 0u);
        }
    }
    workgroupBarrier();
    if (lid.x != 0u || load_index(MAXIMUM) == 0u) { return; }
    let stage = load_index(STAGE);
    let digit = load_index(DIGIT);
    var goal = load_wide(TARGET);
    if (digit == 0u) { goal = stage_target(stage); }
    var before = load_wide(BEFORE);
    var chosen = 0u;
    var counted = vec4<u32>(0u);
    for (var bin = BINS; bin > 0u; bin--) {
        counted = read_bins[bin - 1u];
        if (counted.w == 0u) { continue; }
        let weight = wide_parts(counted.xyz);
        let size = select(weight, vec2<u32>(counted.w, 0u), stage == STAGE_TOP_K);
        chosen = bin - 1u;
        if (wide_less(goal, size)) { break; }
        goal = wide_sub(goal, size);
        before = wide_add(before, weight);
    }
    let key = (load_index(PREFIX) << 8u) | chosen;
    store_index(PREFIX, key);
    if (digit < LAST_DIGIT) {
        store_index(DIGIT, digit + 1u);
        store_wide(TARGET, goal);
        store_wide(BEFORE, before);
        return;
    }
    // The candidates in this bin have one score, so each part is a multiple of their number.
    let parts = counted.xyz / counted.w;
    var rank = goal.x;
    if (stage != STAGE_TOP_K) {
        rank = 0u;
        var end = counted.w;
        while (end - rank > 1u) {
            let middle = (rank + end) / 2u;
            if (wide_less(goal, wide_parts(parts * middle))) { end = middle; } else { rank = middle; }
        }
    }
    if (stage == STAGE_DRAW) {
        store_index(TIE_RANK, rank);
        return;
    }
    store_index(LIMIT, key);
    if (stage == STAGE_TOP_K) {
        store_index(EXCESS, counted.w - rank - 1u);
    } else {
        store_wide(TOTAL, wide_add(before, wide_parts(parts * (rank + 1u))));
    }
    begin_stage(stage + 1u);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn select_ties(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
    let key = load_index(PREFIX);
    let end = min(u.vocab_size, (wgid.x + 1u) * group_tokens());
    var ties = 0u;
    for (var token = wgid.x * group_tokens() + lid.x; token < end; token += WORKGROUP_SIZE) {
        ties += select(0u, 1u, score_key(token) == key);
    }
    atomicAdd(&group_result, ties);
    workgroupBarrier();
    if (lid.x == 0u) { store_index(TIE_COUNTS + wgid.x, atomicLoad(&group_result)); }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn select_token(@builtin(local_invocation_id) lid: vec3<u32>) {
    for (var i = lid.x; i < sample_group_count(); i += WORKGROUP_SIZE) {
        atomicStore(&group_bins[i], load_index(TIE_COUNTS + i));
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        var rank = load_index(TIE_RANK);
        var group = 0u;
        while (group + 1u < sample_group_count() && rank >= atomicLoad(&group_bins[group])) {
            rank -= atomicLoad(&group_bins[group]);
            group++;
        }
        chosen_group = group;
        chosen_rank = rank;
    }
    let first = workgroupUniformLoad(&chosen_group) * group_tokens();
    // One bit for each token of the group; the sampling code bounds a group to 2048 tokens.
    let key = load_index(PREFIX);
    let size = min(u.vocab_size - first, group_tokens());
    for (var i = lid.x; i < size; i += WORKGROUP_SIZE) {
        if (score_key(first + i) == key) { atomicOr(&group_marks[i / 32u], 1u << (i % 32u)); }
    }
    workgroupBarrier();
    if (lid.x != 0u) { return; }
    var selected = NO_TOKEN;
    if (load_index(MAXIMUM) != 0u) {
        var rank = chosen_rank;
        for (var word = 0u; word < MARK_WORDS; word++) {
            var marks = atomicLoad(&group_marks[word]);
            let ties = countOneBits(marks);
            if (rank >= ties) {
                rank -= ties;
                continue;
            }
            for (; rank > 0u; rank--) { marks &= marks - 1u; }
            selected = first + word * 32u + firstTrailingBit(marks);
            break;
        }
    }
    output[u.output_index] = selected;
}

// Combined single-pass version for smaller vocabularies (<= 65536)
// Uses hierarchical reduction within single kernel
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn sample_single_pass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>
) {
    let thread_idx = lid.x;
    let vocab_size = u.vocab_size;
    let temperature = u.temperature;
    let random_val = u.random_value;
    let pad_id = u.pad_token_id;
    let softcap = u.logit_softcap;

    // Phase 1: Find global max
    var local_max: f32 = NEG_INF;
    var local_max_idx: u32 = 0xffffffffu;

    var idx = gid.x;
    while (idx < vocab_size) {
        if (idx != pad_id && finite_candidate(f32(logits[idx]))) {
            // Apply softcapping before temperature scaling
            let val = apply_softcap(f32(logits[idx]), softcap) / temperature;
            if (candidate_beats(val, idx, local_max, local_max_idx)) {
                local_max = val;
                local_max_idx = idx;
            }
        }
        idx = idx + num_wg.x * WORKGROUP_SIZE;
    }

    shared_values[thread_idx] = local_max;
    shared_indices[thread_idx] = local_max_idx;
    workgroupBarrier();

    // Reduce to find workgroup max
    var stride = WORKGROUP_SIZE / 2u;
    while (stride > 0u) {
        if (thread_idx < stride) {
            if (candidate_beats(
                shared_values[thread_idx + stride],
                shared_indices[thread_idx + stride],
                shared_values[thread_idx],
                shared_indices[thread_idx]
            )) {
                shared_values[thread_idx] = shared_values[thread_idx + stride];
                shared_indices[thread_idx] = shared_indices[thread_idx + stride];
            }
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    // For single workgroup, thread 0 can do everything
    if (thread_idx == 0u && num_wg.x == 1u) {
        // We have top-1, but need top-k
        // For small vocab, just do the full selection
        // This simplified version selects top-1 only (greedy)
        // Full top-k sampling requires multi-pass for large vocab

        output[u.output_index] = shared_indices[0];
    }
}

// Greedy argmax for deterministic decoding (temperature=0 equivalent)
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn argmax(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>
) {
    let thread_idx = lid.x;
    let global_idx = gid.x;
    let vocab_size = u.vocab_size;
    let pad_id = u.pad_token_id;
    let softcap = u.logit_softcap;

    // Each thread finds max in its chunk
    var local_max: f32 = NEG_INF;
    var local_max_idx: u32 = 0xffffffffu;

    var idx = global_idx;
    while (idx < vocab_size) {
        if (idx != pad_id && finite_candidate(f32(logits[idx]))) {
            // Apply softcapping (argmax is greedy, no temperature)
            let val = apply_softcap(f32(logits[idx]), softcap);
            if (candidate_beats(val, idx, local_max, local_max_idx)) {
                local_max = val;
                local_max_idx = idx;
            }
        }
        idx = idx + num_wg.x * WORKGROUP_SIZE;
    }

    shared_values[thread_idx] = local_max;
    shared_indices[thread_idx] = local_max_idx;
    workgroupBarrier();

    // Reduce within workgroup
    var stride = WORKGROUP_SIZE / 2u;
    while (stride > 0u) {
        if (thread_idx < stride) {
            if (candidate_beats(
                shared_values[thread_idx + stride],
                shared_indices[thread_idx + stride],
                shared_values[thread_idx],
                shared_indices[thread_idx]
            )) {
                shared_values[thread_idx] = shared_values[thread_idx + stride];
                shared_indices[thread_idx] = shared_indices[thread_idx + stride];
            }
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    // Write workgroup result to global memory
    if (thread_idx == 0u) {
        store_score(wgid.x, shared_values[0]);
        store_index(wgid.x, shared_indices[0]);
    }
}

// Final reduction for argmax across workgroups
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn argmax_reduce(
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let thread_idx = lid.x;
    let num_groups = min(WORKGROUP_SIZE, (u.vocab_size + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE);

    // Load workgroup maxes (up to WORKGROUP_SIZE)
    if (thread_idx < num_groups) {
        shared_values[thread_idx] = load_score(thread_idx);
        shared_indices[thread_idx] = load_index(thread_idx);
    } else {
        shared_values[thread_idx] = NEG_INF;
        shared_indices[thread_idx] = 0xffffffffu;
    }
    workgroupBarrier();

    // Reduce
    var stride = WORKGROUP_SIZE / 2u;
    while (stride > 0u) {
        if (thread_idx < stride) {
            if (candidate_beats(
                shared_values[thread_idx + stride],
                shared_indices[thread_idx + stride],
                shared_values[thread_idx],
                shared_indices[thread_idx]
            )) {
                shared_values[thread_idx] = shared_values[thread_idx + stride];
                shared_indices[thread_idx] = shared_indices[thread_idx + stride];
            }
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    if (thread_idx == 0u) {
        output[u.output_index] = shared_indices[0];
    }
}
