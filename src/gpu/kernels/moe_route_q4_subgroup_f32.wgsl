// Coalesced dual-nibble Q4_K GEMV kernel for GPU-selected MoE routes.
// Each 16-lane subgroup partition computes one output column per route, reading
// each packed qs word once for both low (sb = 2*chunk) and high (sb = 2*chunk+1)
// nibbles and reducing across lanes with subgroupShuffleDown (zero barrier).

enable subgroups;

const QK_K: u32 = 256u;

override WORKGROUP_SIZE: u32 = 256u;
override COLS_PER_WG: u32 = 16u;
override THREADS_PER_COL_GEMV: u32 = 16u;
override USE_FULL_BLOCK_FAST_PATH: bool = false;

struct Uniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    num_blocks_per_row: u32,
    num_experts: u32,
    top_k: u32,
    input_mode: u32,
}

struct Q4KBlock {
    d_dmin: u32,
    scales: array<u32, 3>,
    qs: array<u32, 32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B_q4k: array<Q4KBlock>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@group(0) @binding(4) var<storage, read> route_indices: array<u32>;

fn unpack_f16_lo(packed: u32) -> f32 {
    return unpack2x16float(packed).x;
}

fn unpack_f16_hi(packed: u32) -> f32 {
    return unpack2x16float(packed).y;
}

fn get_scale_byte(scales: array<u32, 3>, byte_idx: u32) -> u32 {
    let word_idx = byte_idx / 4u;
    let byte_in_word = byte_idx % 4u;
    return (scales[word_idx] >> (byte_in_word * 8u)) & 0xFFu;
}

fn get_scale_min_k4(scales: array<u32, 3>, j: u32) -> vec2<u32> {
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = get_scale_byte(scales, j) & 63u;
        mn = get_scale_byte(scales, j + 4u) & 63u;
    } else {
        let q_j = get_scale_byte(scales, j + 4u);
        let q_lo = get_scale_byte(scales, j - 4u);
        let q_hi = get_scale_byte(scales, j);
        sc = (q_j & 0xFu) | ((q_lo >> 6u) << 4u);
        mn = (q_j >> 4u) | ((q_hi >> 6u) << 4u);
    }
    return vec2<u32>(sc, mn);
}

fn unpack_q4_word(word: u32, nibble_shift: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((word >> nibble_shift) & 0xFu),
        f32((word >> (nibble_shift + 8u)) & 0xFu),
        f32((word >> (nibble_shift + 16u)) & 0xFu),
        f32((word >> (nibble_shift + 24u)) & 0xFu)
    );
}

fn load_activations(base: u32, input_base: u32) -> vec4<f32> {
    if (USE_FULL_BLOCK_FAST_PATH || base + 3u < u.K) {
        return vec4<f32>(
            A[input_base + base],
            A[input_base + base + 1u],
            A[input_base + base + 2u],
            A[input_base + base + 3u]
        );
    }
    var result = vec4<f32>(0.0);
    if (base < u.K) { result.x = A[input_base + base]; }
    if (base + 1u < u.K) { result.y = A[input_base + base + 1u]; }
    if (base + 2u < u.K) { result.z = A[input_base + base + 2u]; }
    if (base + 3u < u.K) { result.w = A[input_base + base + 3u]; }
    return result;
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) subgroup_size: u32
) {
    if (
        COLS_PER_WG * THREADS_PER_COL_GEMV != WORKGROUP_SIZE ||
        THREADS_PER_COL_GEMV != 16u ||
        subgroup_size < 16u ||
        subgroup_size % 16u != 0u
    ) {
        return;
    }

    let route = wg_id.y;
    if (route >= u.M) {
        return;
    }
    let expert = route_indices[route];
    let input_row = select(route, route / u.top_k, u.input_mode == 0u);
    let input_base = input_row * u.K;

    let rows_per_subgroup = subgroup_size / 16u;
    let subgroup_id = local_id.x / subgroup_size;
    let row_in_subgroup = lane_id / 16u;
    let lane_in_row = lane_id % 16u;
    let col = wg_id.x * COLS_PER_WG + subgroup_id * rows_per_subgroup + row_in_subgroup;
    let is_valid = col < u.N && expert < u.num_experts;

    let chunk = lane_in_row >> 2u;
    let word_pair = lane_in_row & 3u;
    let sb_lo = chunk * 2u;
    let sb_hi = sb_lo + 1u;
    let word_base = chunk * 8u + word_pair * 2u;
    let row_block_base = (expert * u.N + col) * u.num_blocks_per_row;

    var partial_sum: f32 = 0.0;

    if (is_valid) {
        for (var block_idx: u32 = 0u; block_idx < u.num_blocks_per_row; block_idx = block_idx + 1u) {
            let storage_index = row_block_base + block_idx;
            let d_dmin = B_q4k[storage_index].d_dmin;
            let scales = B_q4k[storage_index].scales;
            let d = unpack_f16_lo(d_dmin);
            let dmin = unpack_f16_hi(d_dmin);

            let sm_lo = get_scale_min_k4(scales, sb_lo);
            let scale_lo = d * f32(sm_lo.x);
            let min_lo = vec4<f32>(dmin * f32(sm_lo.y));

            let sm_hi = get_scale_min_k4(scales, sb_hi);
            let scale_hi = d * f32(sm_hi.x);
            let min_hi = vec4<f32>(dmin * f32(sm_hi.y));

            let k_lo_base = block_idx * QK_K + chunk * 64u + word_pair * 8u;
            let k_hi_base = k_lo_base + 32u;

            for (var w: u32 = 0u; w < 2u; w = w + 1u) {
                let word = B_q4k[storage_index].qs[word_base + w];
                let k_lo = k_lo_base + w * 4u;
                if (USE_FULL_BLOCK_FAST_PATH || k_lo < u.K) {
                    let q_lo = unpack_q4_word(word, 0u);
                    let a_lo = load_activations(k_lo, input_base);
                    partial_sum = partial_sum + dot(a_lo, scale_lo * q_lo - min_lo);
                }
                let k_hi = k_hi_base + w * 4u;
                if (USE_FULL_BLOCK_FAST_PATH || k_hi < u.K) {
                    let q_hi = unpack_q4_word(word, 4u);
                    let a_hi = load_activations(k_hi, input_base);
                    partial_sum = partial_sum + dot(a_hi, scale_hi * q_hi - min_hi);
                }
            }
        }
    }

    partial_sum = partial_sum + subgroupShuffleDown(partial_sum, 8u);
    partial_sum = partial_sum + subgroupShuffleDown(partial_sum, 4u);
    partial_sum = partial_sum + subgroupShuffleDown(partial_sum, 2u);
    partial_sum = partial_sum + subgroupShuffleDown(partial_sum, 1u);

    if (lane_in_row == 0u && is_valid) {
        C[route * u.N + col] = partial_sum * u.alpha;
    }
}
