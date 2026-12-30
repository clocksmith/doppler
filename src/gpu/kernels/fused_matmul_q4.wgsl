// Fused Q4_K Matmul Kernel - W4A32 (F32 IO, F32 accumulator, multicol/gemv)
// Directly computes C = A * dequant(B_q4k) without separate dequant pass
//
// For M=1 decode (GEMV): C[N] = A[K] * B_q4k^T[N,K]
// B_q4k is stored in Q4_K format: [N * ceil(K/256) * 144 bytes]
//
// Key optimizations:
// 1. Chunked coalesced shared-A loading (CHUNK_BLOCKS=8 -> 8 KiB WG storage)
// 2. Direct vec4<u32> Q4_K loads with portable shift-mask nibble extraction
// 3. Cancellation-free direct fma(scale, q, -min) accumulation in f32
// 4. Deterministic shared-memory reduction per column (2 barriers for K <= 2048)

enable subgroups;

const QK_K: u32 = 256u;
const SUBBLOCK_SIZE: u32 = 32u;
const MAX_WORKGROUP_SIZE: u32 = 256u;
const CHUNK_BLOCKS: u32 = 8u;
const CHUNK_K: u32 = CHUNK_BLOCKS * QK_K;

const BYTE_SHIFTS: vec4<u32> = vec4<u32>(0u, 8u, 16u, 24u);
const HI_NIBBLE_SHIFTS: vec4<u32> = vec4<u32>(4u, 12u, 20u, 28u);
const MASK_U8: vec4<u32> = vec4<u32>(0xFFu);
const MASK_U4: vec4<u32> = vec4<u32>(0xFu);

override WORKGROUP_SIZE: u32 = 256u;
override COLS_PER_WG: u32 = 32u;
override THREADS_PER_COL_GEMV: u32 = 8u;
override USE_FULL_BLOCK_FAST_PATH: bool = false;
override SHARED_A_MAX: u32 = 3584u;

struct Uniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    num_blocks_per_row: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B_q4k: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> shared_a: array<f32, CHUNK_K>;
var<workgroup> multicol_sums: array<f32, MAX_WORKGROUP_SIZE>;

fn load_shared_a_vec4(base: u32) -> vec4<f32> {
    return vec4<f32>(
        shared_a[base],
        shared_a[base + 1u],
        shared_a[base + 2u],
        shared_a[base + 3u]
    );
}

fn run_q4k_gemv(lid: vec3<u32>, wg_id: vec3<u32>) {
    if (WORKGROUP_SIZE > MAX_WORKGROUP_SIZE
        || COLS_PER_WG * THREADS_PER_COL_GEMV != WORKGROUP_SIZE
        || SHARED_A_MAX == 0xffffffffu) {
        return;
    }

    let local_id = lid.x;
    let col_in_wg = local_id / THREADS_PER_COL_GEMV;
    let tid_in_col = local_id % THREADS_PER_COL_GEMV;
    let col = wg_id.x * COLS_PER_WG + col_in_wg;
    let is_valid = col < u.N;

    let num_blocks = u.num_blocks_per_row;
    let tail_size = select(u.K & 255u, 0u, USE_FULL_BLOCK_FAST_PATH);
    let full_blocks = select(min(num_blocks, u.K >> 8u), num_blocks, USE_FULL_BLOCK_FAST_PATH);

    var acc: f32 = 0.0;

    // Chunked full-block loop: uniform across all threads (including invalid columns).
    for (var chunk_start: u32 = 0u; chunk_start < full_blocks; chunk_start = chunk_start + CHUNK_BLOCKS) {
        let chunk_blocks = min(CHUNK_BLOCKS, full_blocks - chunk_start);
        let chunk_elems = chunk_blocks * QK_K;
        let chunk_k_base = chunk_start * QK_K;

        for (var idx: u32 = local_id; idx < chunk_elems; idx = idx + WORKGROUP_SIZE) {
            shared_a[idx] = A[chunk_k_base + idx];
        }
        workgroupBarrier();

        if (is_valid) {
            let row_block_base = col * num_blocks;
            for (var lb: u32 = tid_in_col; lb < chunk_blocks; lb = lb + THREADS_PER_COL_GEMV) {
                let b = chunk_start + lb;
                let block_base = (row_block_base + b) * 9u;
                let head = B_q4k[block_base];
                let dm = unpack2x16float(head.x);
                let d = dm.x;
                let dmin = dm.y;

                let sc03 = (vec4<u32>(head.y) >> BYTE_SHIFTS) & MASK_U8;
                let sc47 = (vec4<u32>(head.z) >> BYTE_SHIFTS) & MASK_U8;
                let sc811 = (vec4<u32>(head.w) >> BYTE_SHIFTS) & MASK_U8;

                let sc_lo = sc03 & vec4<u32>(63u);
                let mn_lo = sc47 & vec4<u32>(63u);
                let sc_hi = (sc811 & vec4<u32>(0xFu)) | ((sc03 >> vec4<u32>(6u)) << vec4<u32>(4u));
                let mn_hi = (sc811 >> vec4<u32>(4u)) | ((sc47 >> vec4<u32>(6u)) << vec4<u32>(4u));

                let scale_a = vec4<f32>(sc_lo) * d;
                let scale_b = vec4<f32>(sc_hi) * d;
                let min_a = vec4<f32>(mn_lo) * dmin;
                let min_b = vec4<f32>(mn_hi) * dmin;

                let scales_f = array<f32, 8>(
                    scale_a.x, scale_a.y, scale_a.z, scale_a.w,
                    scale_b.x, scale_b.y, scale_b.z, scale_b.w
                );
                let mins_f = array<f32, 8>(
                    min_a.x, min_a.y, min_a.z, min_a.w,
                    min_b.x, min_b.y, min_b.z, min_b.w
                );

                let a_block_base = lb * QK_K;
                for (var p: u32 = 0u; p < 4u; p = p + 1u) {
                    let s_e = vec4<f32>(scales_f[2u * p]);
                    let m_e = vec4<f32>(mins_f[2u * p]);
                    let s_o = vec4<f32>(scales_f[2u * p + 1u]);
                    let m_o = vec4<f32>(mins_f[2u * p + 1u]);

                    let w0 = B_q4k[block_base + 1u + p * 2u];
                    let w1 = B_q4k[block_base + 2u + p * 2u];
                    let a_e = a_block_base + p * 64u;
                    let a_o = a_e + SUBBLOCK_SIZE;

                    let q0e = vec4<f32>((vec4<u32>(w0.x) >> BYTE_SHIFTS) & MASK_U4);
                    let q0o = vec4<f32>((vec4<u32>(w0.x) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 0u), fma(s_e, q0e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 0u), fma(s_o, q0o, -m_o));

                    let q1e = vec4<f32>((vec4<u32>(w0.y) >> BYTE_SHIFTS) & MASK_U4);
                    let q1o = vec4<f32>((vec4<u32>(w0.y) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 4u), fma(s_e, q1e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 4u), fma(s_o, q1o, -m_o));

                    let q2e = vec4<f32>((vec4<u32>(w0.z) >> BYTE_SHIFTS) & MASK_U4);
                    let q2o = vec4<f32>((vec4<u32>(w0.z) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 8u), fma(s_e, q2e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 8u), fma(s_o, q2o, -m_o));

                    let q3e = vec4<f32>((vec4<u32>(w0.w) >> BYTE_SHIFTS) & MASK_U4);
                    let q3o = vec4<f32>((vec4<u32>(w0.w) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 12u), fma(s_e, q3e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 12u), fma(s_o, q3o, -m_o));

                    let q4e = vec4<f32>((vec4<u32>(w1.x) >> BYTE_SHIFTS) & MASK_U4);
                    let q4o = vec4<f32>((vec4<u32>(w1.x) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 16u), fma(s_e, q4e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 16u), fma(s_o, q4o, -m_o));

                    let q5e = vec4<f32>((vec4<u32>(w1.y) >> BYTE_SHIFTS) & MASK_U4);
                    let q5o = vec4<f32>((vec4<u32>(w1.y) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 20u), fma(s_e, q5e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 20u), fma(s_o, q5o, -m_o));

                    let q6e = vec4<f32>((vec4<u32>(w1.z) >> BYTE_SHIFTS) & MASK_U4);
                    let q6o = vec4<f32>((vec4<u32>(w1.z) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 24u), fma(s_e, q6e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 24u), fma(s_o, q6o, -m_o));

                    let q7e = vec4<f32>((vec4<u32>(w1.w) >> BYTE_SHIFTS) & MASK_U4);
                    let q7o = vec4<f32>((vec4<u32>(w1.w) >> HI_NIBBLE_SHIFTS) & MASK_U4);
                    acc = acc + dot(load_shared_a_vec4(a_e + 28u), fma(s_e, q7e, -m_e))
                              + dot(load_shared_a_vec4(a_o + 28u), fma(s_o, q7o, -m_o));
                }
            }
        }

        if (chunk_start + CHUNK_BLOCKS < full_blocks) {
            workgroupBarrier();
        }
    }

    // Tail block for non-256-aligned K.
    if (!USE_FULL_BLOCK_FAST_PATH && is_valid && tail_size > 0u && full_blocks < num_blocks) {
        let tail_block = full_blocks;
        if ((tail_block % THREADS_PER_COL_GEMV) == tid_in_col) {
            let block_base = (col * num_blocks + tail_block) * 9u;
            let head = B_q4k[block_base];
            let dm = unpack2x16float(head.x);
            let d = dm.x;
            let dmin = dm.y;

            let sc03 = (vec4<u32>(head.y) >> BYTE_SHIFTS) & MASK_U8;
            let sc47 = (vec4<u32>(head.z) >> BYTE_SHIFTS) & MASK_U8;
            let sc811 = (vec4<u32>(head.w) >> BYTE_SHIFTS) & MASK_U8;

            let sc_lo = sc03 & vec4<u32>(63u);
            let mn_lo = sc47 & vec4<u32>(63u);
            let sc_hi = (sc811 & vec4<u32>(0xFu)) | ((sc03 >> vec4<u32>(6u)) << vec4<u32>(4u));
            let mn_hi = (sc811 >> vec4<u32>(4u)) | ((sc47 >> vec4<u32>(6u)) << vec4<u32>(4u));

            let scale_a = vec4<f32>(sc_lo) * d;
            let scale_b = vec4<f32>(sc_hi) * d;
            let min_a = vec4<f32>(mn_lo) * dmin;
            let min_b = vec4<f32>(mn_hi) * dmin;

            let scales_f = array<f32, 8>(
                scale_a.x, scale_a.y, scale_a.z, scale_a.w,
                scale_b.x, scale_b.y, scale_b.z, scale_b.w
            );
            let mins_f = array<f32, 8>(
                min_a.x, min_a.y, min_a.z, min_a.w,
                min_b.x, min_b.y, min_b.z, min_b.w
            );

            let k_base = tail_block * QK_K;
            for (var p: u32 = 0u; p < 4u; p = p + 1u) {
                let pair_k_base = k_base + p * 64u;
                if (pair_k_base >= u.K) {
                    break;
                }
                let s_even = scales_f[2u * p];
                let m_even = mins_f[2u * p];
                let s_odd = scales_f[2u * p + 1u];
                let m_odd = mins_f[2u * p + 1u];

                let w0 = B_q4k[block_base + 1u + p * 2u];
                let w1 = B_q4k[block_base + 2u + p * 2u];

                for (var wi: u32 = 0u; wi < 4u; wi = wi + 1u) {
                    let packed = w0[wi];
                    let q_lo = (vec4<u32>(packed) >> BYTE_SHIFTS) & MASK_U4;
                    let q_hi = (vec4<u32>(packed) >> HI_NIBBLE_SHIFTS) & MASK_U4;
                    let elem_off = wi * 4u;
                    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                        let k_even = pair_k_base + elem_off + lane;
                        if (k_even < u.K) {
                            acc = acc + A[k_even] * fma(s_even, f32(q_lo[lane]), -m_even);
                        }
                        let k_odd = pair_k_base + SUBBLOCK_SIZE + elem_off + lane;
                        if (k_odd < u.K) {
                            acc = acc + A[k_odd] * fma(s_odd, f32(q_hi[lane]), -m_odd);
                        }
                    }
                }

                for (var wi: u32 = 0u; wi < 4u; wi = wi + 1u) {
                    let packed = w1[wi];
                    let q_lo = (vec4<u32>(packed) >> BYTE_SHIFTS) & MASK_U4;
                    let q_hi = (vec4<u32>(packed) >> HI_NIBBLE_SHIFTS) & MASK_U4;
                    let elem_off = 16u + wi * 4u;
                    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                        let k_even = pair_k_base + elem_off + lane;
                        if (k_even < u.K) {
                            acc = acc + A[k_even] * fma(s_even, f32(q_lo[lane]), -m_even);
                        }
                        let k_odd = pair_k_base + SUBBLOCK_SIZE + elem_off + lane;
                        if (k_odd < u.K) {
                            acc = acc + A[k_odd] * fma(s_odd, f32(q_hi[lane]), -m_odd);
                        }
                    }
                }
            }
        }
    }

    multicol_sums[local_id] = acc;
    workgroupBarrier();

    if (tid_in_col == 0u && is_valid) {
        var final_sum: f32 = 0.0;
        let base = col_in_wg * THREADS_PER_COL_GEMV;
        for (var i: u32 = 0u; i < THREADS_PER_COL_GEMV; i = i + 1u) {
            final_sum = final_sum + multicol_sums[base + i];
        }
        C[col] = final_sum * u.alpha;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main_multicol(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    run_q4k_gemv(lid, wg_id);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main_gemv(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    run_q4k_gemv(lid, wg_id);
}
