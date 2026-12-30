// AUTO-GENERATED from src/gpu/kernels/fused_matmul_q4_multicol_f16a.wgsl.
// Edit the source kernel and src/gpu/kernels/codegen/wgsl-variants.js, then run `npm run kernels:codegen:sync`.
// Fused Q4_K Matmul Kernel - W4A16 (F16 IO, F32 accumulator, multicol alias)
//
// Computes C_f16 = A * dequant(B_q4k) for M=1 GEMV with f16 activations and f32 internal accumulation.
// Compatibility alias entrypoint for fused_matmul_q4_multicol_f16a.wgsl (both accumulate in f32).
// Uses chunked shared-A + precomputed sub-block sums, direct vec4<u32> Q4_K loads with unpack4xU8,
// and workgroupUniformLoad-guarded subgroupShuffleXor reduction.

enable f16;
enable subgroups;

const QK_K: u32 = 256u;
const SUBBLOCK_SIZE: u32 = 32u;
const MAX_WORKGROUP_SIZE: u32 = 256u;
const CHUNK_BLOCKS: u32 = 16u;
const CHUNK_VEC4S: u32 = CHUNK_BLOCKS * 64u;
const CHUNK_SUBBLOCKS: u32 = CHUNK_BLOCKS * 8u;

override WORKGROUP_SIZE: u32 = 256u;
override COLS_PER_WG: u32 = 32u;
override THREADS_PER_COL_GEMV: u32 = 8u;
override FORCE_SHARED_REDUCE: bool = false;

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
@group(0) @binding(1) var<storage, read> A: array<f16>;
@group(0) @binding(2) var<storage, read> B_q4k: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> C_f16: array<f16>;

var<workgroup> shared_a: array<vec4<f16>, CHUNK_VEC4S>;
var<workgroup> shared_sums: array<f32, CHUNK_SUBBLOCKS>;
var<workgroup> multicol_sums: array<f32, MAX_WORKGROUP_SIZE>;
var<workgroup> wg_sg_bad_atomic: atomic<u32>;
var<workgroup> wg_sg_size_0: u32;
var<workgroup> wg_reduce_mode: u32;

fn accum_q4k_pair(w0: vec4<u32>, w1: vec4<u32>, a_even: u32, a_odd: u32) -> vec2<f32> {
    var se: f32 = 0.0;
    var so: f32 = 0.0;

    se = se + dot(vec4<f32>(shared_a[a_even + 0u]), vec4<f32>(unpack4xU8(w0.x & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 0u]), vec4<f32>(unpack4xU8((w0.x >> 4u) & 0x0F0F0F0Fu)));

    se = se + dot(vec4<f32>(shared_a[a_even + 1u]), vec4<f32>(unpack4xU8(w0.y & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 1u]), vec4<f32>(unpack4xU8((w0.y >> 4u) & 0x0F0F0F0Fu)));

    se = se + dot(vec4<f32>(shared_a[a_even + 2u]), vec4<f32>(unpack4xU8(w0.z & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 2u]), vec4<f32>(unpack4xU8((w0.z >> 4u) & 0x0F0F0F0Fu)));

    se = se + dot(vec4<f32>(shared_a[a_even + 3u]), vec4<f32>(unpack4xU8(w0.w & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 3u]), vec4<f32>(unpack4xU8((w0.w >> 4u) & 0x0F0F0F0Fu)));

    se = se + dot(vec4<f32>(shared_a[a_even + 4u]), vec4<f32>(unpack4xU8(w1.x & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 4u]), vec4<f32>(unpack4xU8((w1.x >> 4u) & 0x0F0F0F0Fu)));

    se = se + dot(vec4<f32>(shared_a[a_even + 5u]), vec4<f32>(unpack4xU8(w1.y & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 5u]), vec4<f32>(unpack4xU8((w1.y >> 4u) & 0x0F0F0F0Fu)));

    se = se + dot(vec4<f32>(shared_a[a_even + 6u]), vec4<f32>(unpack4xU8(w1.z & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 6u]), vec4<f32>(unpack4xU8((w1.z >> 4u) & 0x0F0F0F0Fu)));

    se = se + dot(vec4<f32>(shared_a[a_even + 7u]), vec4<f32>(unpack4xU8(w1.w & 0x0F0F0F0Fu)));
    so = so + dot(vec4<f32>(shared_a[a_odd + 7u]), vec4<f32>(unpack4xU8((w1.w >> 4u) & 0x0F0F0F0Fu)));

    return vec2<f32>(se, so);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main_multicol_f16a_f32acc(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    if (WORKGROUP_SIZE > MAX_WORKGROUP_SIZE || COLS_PER_WG * THREADS_PER_COL_GEMV != WORKGROUP_SIZE) {
        return;
    }

    let local_id = lid.x;
    let col_in_wg = local_id / THREADS_PER_COL_GEMV;
    let tid_in_col = local_id % THREADS_PER_COL_GEMV;
    let col = wg_id.x * COLS_PER_WG + col_in_wg;
    let is_valid = col < u.N;

    // Runtime linear-subgroup guard folded into a single workgroupUniformLoad:
    // 1u = subgroupShuffleXor reduction, 0u = shared-memory fallback.
    if (local_id == 0u) {
        atomicStore(&wg_sg_bad_atomic, 0u);
        wg_sg_size_0 = sg_size;
    }
    workgroupBarrier();
    let expected_sg_size = wg_sg_size_0;
    let my_sg_bucket = local_id / expected_sg_size;
    let sg_bucket_first = subgroupBroadcastFirst(my_sg_bucket);
    let lane_ok = !FORCE_SHARED_REDUCE
        && (sg_size == expected_sg_size)
        && (sg_id == (local_id % expected_sg_size))
        && (sg_bucket_first == my_sg_bucket);
    if (!lane_ok) {
        atomicStore(&wg_sg_bad_atomic, 1u);
    }
    workgroupBarrier();
    if (local_id == 0u) {
        var mode: u32 = 0u;
        if (!FORCE_SHARED_REDUCE
            && atomicLoad(&wg_sg_bad_atomic) == 0u
            && (THREADS_PER_COL_GEMV & (THREADS_PER_COL_GEMV - 1u)) == 0u
            && expected_sg_size >= THREADS_PER_COL_GEMV
            && (expected_sg_size % THREADS_PER_COL_GEMV) == 0u) {
            mode = 1u;
        }
        wg_reduce_mode = mode;
    }
    let reduce_mode = workgroupUniformLoad(&wg_reduce_mode);

    let num_blocks = u.num_blocks_per_row;
    let full_blocks = min(num_blocks, u.K >> 8u);
    let tail_size = u.K & 255u;

    var acc: f32 = 0.0;

    // Chunked full-block loop: uniform across all threads (including invalid columns)
    // with 3 barriers per chunk (load A, precompute sub-block sums, finish reads).
    for (var chunk_start: u32 = 0u; chunk_start < full_blocks; chunk_start = chunk_start + CHUNK_BLOCKS) {
        let chunk_blocks = min(CHUNK_BLOCKS, full_blocks - chunk_start);
        let chunk_vec4s = chunk_blocks * 64u;
        let chunk_k_base = chunk_start * QK_K;

        for (var v: u32 = local_id; v < chunk_vec4s; v = v + WORKGROUP_SIZE) {
            let k = chunk_k_base + (v << 2u);
            shared_a[v] = vec4<f16>(A[k], A[k + 1u], A[k + 2u], A[k + 3u]);
        }
        workgroupBarrier();

        let chunk_subblocks = chunk_blocks * 8u;
        for (var sb: u32 = local_id; sb < chunk_subblocks; sb = sb + WORKGROUP_SIZE) {
            let v_base = sb * 8u;
            var s_vec = vec4<f32>(0.0);
            for (var i: u32 = 0u; i < 8u; i = i + 1u) {
                s_vec = s_vec + vec4<f32>(shared_a[v_base + i]);
            }
            shared_sums[sb] = s_vec.x + s_vec.y + s_vec.z + s_vec.w;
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

                let sc03 = unpack4xU8(head.y);
                let sc47 = unpack4xU8(head.z);
                let sc811 = unpack4xU8(head.w);

                let sc_lo = sc03 & vec4<u32>(63u);
                let mn_lo = sc47 & vec4<u32>(63u);
                let sc_hi = (sc811 & vec4<u32>(0xFu)) | ((sc03 >> vec4<u32>(6u)) << vec4<u32>(4u));
                let mn_hi = (sc811 >> vec4<u32>(4u)) | ((sc47 >> vec4<u32>(6u)) << vec4<u32>(4u));

                let scale_a = vec4<f32>(sc_lo) * d;
                let scale_b = vec4<f32>(sc_hi) * d;
                let min_a = vec4<f32>(mn_lo) * dmin;
                let min_b = vec4<f32>(mn_hi) * dmin;

                let a_block = lb * 64u;
                let p0 = accum_q4k_pair(B_q4k[block_base + 1u], B_q4k[block_base + 2u], a_block, a_block + 8u);
                let p1 = accum_q4k_pair(B_q4k[block_base + 3u], B_q4k[block_base + 4u], a_block + 16u, a_block + 24u);
                let p2 = accum_q4k_pair(B_q4k[block_base + 5u], B_q4k[block_base + 6u], a_block + 32u, a_block + 40u);
                let p3 = accum_q4k_pair(B_q4k[block_base + 7u], B_q4k[block_base + 8u], a_block + 48u, a_block + 56u);

                let sb_base = lb * 8u;
                let sums_a = vec4<f32>(
                    shared_sums[sb_base + 0u],
                    shared_sums[sb_base + 1u],
                    shared_sums[sb_base + 2u],
                    shared_sums[sb_base + 3u]
                );
                let sums_b = vec4<f32>(
                    shared_sums[sb_base + 4u],
                    shared_sums[sb_base + 5u],
                    shared_sums[sb_base + 6u],
                    shared_sums[sb_base + 7u]
                );

                let block_pos = dot(scale_a, vec4<f32>(p0.x, p0.y, p1.x, p1.y))
                    + dot(scale_b, vec4<f32>(p2.x, p2.y, p3.x, p3.y));
                let block_min = dot(min_a, sums_a) + dot(min_b, sums_b);
                acc = acc + (block_pos - block_min);
            }
        }
        workgroupBarrier();
    }

    // Tail block for non-256-aligned K.
    if (is_valid && tail_size > 0u && full_blocks < num_blocks) {
        let tail_block = full_blocks;
        if ((tail_block % THREADS_PER_COL_GEMV) == tid_in_col) {
            let block_base = (col * num_blocks + tail_block) * 9u;
            let head = B_q4k[block_base];
            let dm = unpack2x16float(head.x);
            let d = dm.x;
            let dmin = dm.y;

            let sc03 = unpack4xU8(head.y);
            let sc47 = unpack4xU8(head.z);
            let sc811 = unpack4xU8(head.w);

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
                    let q_lo = unpack4xU8(packed & 0x0F0F0F0Fu);
                    let q_hi = unpack4xU8((packed >> 4u) & 0x0F0F0F0Fu);
                    let elem_off = wi * 4u;
                    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                        let k_even = pair_k_base + elem_off + lane;
                        if (k_even < u.K) {
                            acc = acc + f32(A[k_even]) * (s_even * f32(q_lo[lane]) - m_even);
                        }
                        let k_odd = pair_k_base + SUBBLOCK_SIZE + elem_off + lane;
                        if (k_odd < u.K) {
                            acc = acc + f32(A[k_odd]) * (s_odd * f32(q_hi[lane]) - m_odd);
                        }
                    }
                }

                for (var wi: u32 = 0u; wi < 4u; wi = wi + 1u) {
                    let packed = w1[wi];
                    let q_lo = unpack4xU8(packed & 0x0F0F0F0Fu);
                    let q_hi = unpack4xU8((packed >> 4u) & 0x0F0F0F0Fu);
                    let elem_off = 16u + wi * 4u;
                    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                        let k_even = pair_k_base + elem_off + lane;
                        if (k_even < u.K) {
                            acc = acc + f32(A[k_even]) * (s_even * f32(q_lo[lane]) - m_even);
                        }
                        let k_odd = pair_k_base + SUBBLOCK_SIZE + elem_off + lane;
                        if (k_odd < u.K) {
                            acc = acc + f32(A[k_odd]) * (s_odd * f32(q_hi[lane]) - m_odd);
                        }
                    }
                }
            }
        }
    }

    if (reduce_mode == 1u) {
        for (var offset: u32 = THREADS_PER_COL_GEMV >> 1u; offset > 0u; offset = offset >> 1u) {
            acc = acc + subgroupShuffleXor(acc, offset);
        }
        if (tid_in_col == 0u && is_valid) {
            C_f16[col] = f16(acc * u.alpha);
        }
    } else {
        multicol_sums[local_id] = acc;
        workgroupBarrier();
        if (tid_in_col == 0u && is_valid) {
            var final_sum: f32 = 0.0;
            let base = col_in_wg * THREADS_PER_COL_GEMV;
            for (var i: u32 = 0u; i < THREADS_PER_COL_GEMV; i = i + 1u) {
                final_sum = final_sum + multicol_sums[base + i];
            }
            C_f16[col] = f16(final_sum * u.alpha);
        }
    }
}
