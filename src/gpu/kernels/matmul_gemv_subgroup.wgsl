// Subgroup-Optimized GEMV Kernel
// For M=1 decode: C[N] = A[K] * B[K,N] or A[K] * B^T[N,K]
//
// Key optimizations over base GEMV:
// 1. Use subgroupAdd() for reduction - much faster than shared memory
// 2. Vectorized vec4 loads for weights
// 3. Each workgroup processes multiple output columns
// 4. Warp-stride loop for row-major (transpose_b=1): all threads in a column
//    step through K together, so adjacent threads load adjacent addresses.
//    At each step, 64 threads × 8 bytes = 512 bytes from 4 consecutive cache
//    lines → 100% cache-line utilization vs ~10% for the old contiguous-range
//    pattern (where threads were 80 bytes apart in the same iteration).
//
// A is f32 (activations), B is f16 (weights), C is f32.
// transpose_b=0: B is [K, N] (GGUF/column-major), access B[k * N + col]
// transpose_b=1: B is [N, K] (SafeTensors/row-major), access B[col * K + k]
//
// IMPORTANT: This kernel maintains uniform control flow for subgroup operations.
// All threads execute subgroupAdd - invalid threads contribute 0.

enable f16;
enable subgroups;

override WORKGROUP_SIZE: u32 = 256u;
const MAX_WORKGROUP_SIZE: u32 = 256u;
const COLS_PER_WG: u32 = 4u;  // Each workgroup computes 4 output columns
const THREADS_PER_COL: u32 = 64u;  // 256 / 4 = 64 threads per column
const MAX_SUBGROUPS_PER_COL: u32 = 16u;  // Support sg_size >= 4 (64/4 = 16)

struct Uniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    transpose_b: u32,
    workgroups_x: u32,  // For 2D dispatch when N > 65535*4
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f16>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Shared memory for final reduction across subgroups
// Size: 16 subgroups * 4 columns = 64 (supports sg_size >= 4)
var<workgroup> wg_sums: array<f32, 64>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    let local_id = lid.x;

    // Which column within this workgroup's set of COLS_PER_WG
    let col_in_wg = local_id / THREADS_PER_COL;
    let thread_in_col = local_id % THREADS_PER_COL;

    // Global output column (supports 2D dispatch for large N)
    // Linear workgroup ID = wg_id.y * workgroups_x + wg_id.x
    let wg_linear = wg_id.y * u.workgroups_x + wg_id.x;
    let base_col = wg_linear * COLS_PER_WG;
    let col = base_col + col_in_wg;

    // Track validity - NO early return to maintain uniform control flow
    let is_valid = col < u.N;

    // Each thread computes partial sum for its assigned k values
    var partial_sum: f32 = 0.0;

    if (is_valid) {
        if (u.transpose_b == 1u) {
            // B is [N, K] (row-major): B[col, k] = B[col * K + k]
            // Warp-stride: step THREADS_PER_COL elements per outer iteration so that
            // all wavefront threads load consecutive addresses simultaneously.
            // At each step, 64 threads × 2 bytes = 128 bytes = exactly 1 cache line → 100% utilization.
            let b_row_offset = col * u.K;
            for (var k_base: u32 = 0u; k_base < u.K; k_base = k_base + THREADS_PER_COL) {
                let k = k_base + thread_in_col;
                if (k < u.K) {
                    partial_sum = partial_sum + A[k] * f32(B[b_row_offset + k]);
                }
            }
        } else {
            // B is [K, N] (column-major): B[k, col] = B[k * N + col]
            // Contiguous-range per thread: sequential access within each thread.
            let k_per_thread = (u.K + THREADS_PER_COL - 1u) / THREADS_PER_COL;
            let k_start = thread_in_col * k_per_thread;
            let k_end = min(k_start + k_per_thread, u.K);

            var k = k_start;
            let k_aligned_end = k_start + ((k_end - k_start) / 4u) * 4u;

            for (; k < k_aligned_end; k = k + 4u) {
                let a0 = A[k];
                let a1 = A[k + 1u];
                let a2 = A[k + 2u];
                let a3 = A[k + 3u];

                let b0 = f32(B[k * u.N + col]);
                let b1 = f32(B[(k + 1u) * u.N + col]);
                let b2 = f32(B[(k + 2u) * u.N + col]);
                let b3 = f32(B[(k + 3u) * u.N + col]);

                partial_sum = partial_sum + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
            }

            for (; k < k_end; k = k + 1u) {
                partial_sum = partial_sum + A[k] * f32(B[k * u.N + col]);
            }
        }
    }

    // Subgroup reduction - ALL threads must execute this (uniform control flow)
    // Invalid threads contribute 0 to the sum
    let sg_sum = subgroupAdd(partial_sum);

    // Only one thread per subgroup writes to shared memory
    let num_subgroups_per_col = (THREADS_PER_COL + sg_size - 1u) / sg_size;

    if (sg_id == 0u && thread_in_col < THREADS_PER_COL) {
        let sg_idx_in_col = thread_in_col / sg_size;
        wg_sums[col_in_wg * MAX_SUBGROUPS_PER_COL + sg_idx_in_col] = sg_sum;
    }

    workgroupBarrier();

    // Final reduction - first thread of each column sums subgroup results
    if (thread_in_col == 0u && is_valid) {
        var final_sum: f32 = 0.0;
        for (var i: u32 = 0u; i < num_subgroups_per_col; i = i + 1u) {
            final_sum = final_sum + wg_sums[col_in_wg * MAX_SUBGROUPS_PER_COL + i];
        }
        C[col] = final_sum * u.alpha;
    }
}

// ============================================================================
// Multi-column GEMV for large vocab (LM head)
// ============================================================================
// For very large N (vocab=262144), 4 cols/workgroup still means 65K workgroups.
// This variant processes 32 columns per workgroup:
// - 262144/32 = 8192 workgroups (8x fewer than base kernel)
// - Each thread handles more K elements, better amortizing A loads
//
// Layout defaults: 256 threads = 8 threads per column × 32 columns.
// Tune-time overrides can retile this without changing entry points.
override MULTICOL_COLS_PER_WG: u32 = 32u;
override MULTICOL_THREADS_PER_COL: u32 = 8u;
override FORCE_SHARED_REDUCE: bool = false;

// Shared memory for reduction (one slot per thread)
var<workgroup> multicol_wg_sums: array<f32, MAX_WORKGROUP_SIZE>;
var<workgroup> wg_sg_bad_atomic: atomic<u32>;
var<workgroup> wg_sg_size_0: u32;
var<workgroup> wg_reduce_mode: u32;
var<workgroup> wg_sums_vec4: array<vec4<f32>, 64>; // 1024 B, fits WG<=256 at sg_size>=4

fn dot4_f16(a: vec4<f32>, base: u32) -> f32 {
    return a.x * f32(B[base])
        + a.y * f32(B[base + 1u])
        + a.z * f32(B[base + 2u])
        + a.w * f32(B[base + 3u]);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main_multicol(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    let local_id = lid.x;
    let _threads_per_col_compat = MULTICOL_THREADS_PER_COL;

    // Global output column base (supports 2D dispatch)
    let wg_linear = wg_id.y * u.workgroups_x + wg_id.x;
    let base_col = wg_linear * MULTICOL_COLS_PER_WG;

    // Adaptive power-of-2 group count targeting 4 columns per group.
    let max_groups = max(WORKGROUP_SIZE / 64u, 1u);
    let want_groups = clamp(MULTICOL_COLS_PER_WG / 4u, 1u, max_groups);
    var num_groups: u32 = 1u;
    if (want_groups >= 4u && (WORKGROUP_SIZE % 4u) == 0u) {
        num_groups = 4u;
    } else if (want_groups >= 2u && (WORKGROUP_SIZE % 2u) == 0u) {
        num_groups = 2u;
    }
    let group_lanes = WORKGROUP_SIZE / num_groups;
    let g_id = local_id / group_lanes;
    let g_lane = local_id % group_lanes;
    let cols_per_group = (MULTICOL_COLS_PER_WG + num_groups - 1u) / num_groups;
    let c_start = base_col + g_id * cols_per_group;
    let c_end = min(c_start + cols_per_group, base_col + MULTICOL_COLS_PER_WG);
    let num_passes = (cols_per_group + 3u) / 4u;

    // Fold runtime linear-subgroup guard + reduction mode selection into a single
    // workgroupUniformLoad so every barrier/subgroup branch depends solely on it:
    // 0u = shared-memory local_id fallback, 1u = direct subgroupAdd (0-barrier),
    // 2u = two-level subgroupAdd + wg_sums_vec4.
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
        if (!FORCE_SHARED_REDUCE && atomicLoad(&wg_sg_bad_atomic) == 0u) {
            if (sg_size == group_lanes) {
                mode = 1u;
            } else if (sg_size < group_lanes
                && (group_lanes % sg_size) == 0u
                && (WORKGROUP_SIZE / sg_size) <= 64u) {
                mode = 2u;
            }
        }
        wg_reduce_mode = mode;
    }
    let reduce_mode = workgroupUniformLoad(&wg_reduce_mode);

    let K8 = u.K >> 3u;

    for (var pass_i: u32 = 0u; pass_i < num_passes; pass_i = pass_i + 1u) {
        let c0 = c_start + pass_i * 4u;
        let v0 = (c0 < c_end) && (c0 < u.N);
        let v1 = ((c0 + 1u) < c_end) && ((c0 + 1u) < u.N);
        let v2 = ((c0 + 2u) < c_end) && ((c0 + 2u) < u.N);
        let v3 = ((c0 + 3u) < c_end) && ((c0 + 3u) < u.N);

        var s0: f32 = 0.0;
        var s1: f32 = 0.0;
        var s2: f32 = 0.0;
        var s3: f32 = 0.0;

        if (u.transpose_b == 1u) {
            if (v3) {
                let o0 = c0 * u.K;
                let o1 = (c0 + 1u) * u.K;
                let o2 = (c0 + 2u) * u.K;
                let o3 = (c0 + 3u) * u.K;
                for (var k8: u32 = g_lane; k8 < K8; k8 = k8 + group_lanes) {
                    let k = k8 << 3u;
                    let a0 = vec4<f32>(A[k], A[k + 1u], A[k + 2u], A[k + 3u]);
                    let a1 = vec4<f32>(A[k + 4u], A[k + 5u], A[k + 6u], A[k + 7u]);
                    s0 = s0 + dot4_f16(a0, o0 + k) + dot4_f16(a1, o0 + k + 4u);
                    s1 = s1 + dot4_f16(a0, o1 + k) + dot4_f16(a1, o1 + k + 4u);
                    s2 = s2 + dot4_f16(a0, o2 + k) + dot4_f16(a1, o2 + k + 4u);
                    s3 = s3 + dot4_f16(a0, o3 + k) + dot4_f16(a1, o3 + k + 4u);
                }
                for (var k: u32 = (K8 << 3u) + g_lane; k < u.K; k = k + group_lanes) {
                    let av = A[k];
                    s0 = s0 + av * f32(B[o0 + k]);
                    s1 = s1 + av * f32(B[o1 + k]);
                    s2 = s2 + av * f32(B[o2 + k]);
                    s3 = s3 + av * f32(B[o3 + k]);
                }
            } else if (v0) {
                let o0 = c0 * u.K;
                let o1 = select(0u, (c0 + 1u) * u.K, v1);
                let o2 = select(0u, (c0 + 2u) * u.K, v2);
                for (var k: u32 = g_lane; k < u.K; k = k + group_lanes) {
                    let av = A[k];
                    s0 = s0 + av * f32(B[o0 + k]);
                    if (v1) {
                        s1 = s1 + av * f32(B[o1 + k]);
                    }
                    if (v2) {
                        s2 = s2 + av * f32(B[o2 + k]);
                    }
                }
            }
        } else {
            if (v3) {
                for (var k: u32 = g_lane; k < u.K; k = k + group_lanes) {
                    let av = A[k];
                    let row_off = k * u.N + c0;
                    s0 = s0 + av * f32(B[row_off]);
                    s1 = s1 + av * f32(B[row_off + 1u]);
                    s2 = s2 + av * f32(B[row_off + 2u]);
                    s3 = s3 + av * f32(B[row_off + 3u]);
                }
            } else if (v0) {
                for (var k: u32 = g_lane; k < u.K; k = k + group_lanes) {
                    let av = A[k];
                    let row_off = k * u.N + c0;
                    s0 = s0 + av * f32(B[row_off]);
                    if (v1) {
                        s1 = s1 + av * f32(B[row_off + 1u]);
                    }
                    if (v2) {
                        s2 = s2 + av * f32(B[row_off + 2u]);
                    }
                }
            }
        }

        if (reduce_mode == 1u) {
            let r0 = subgroupAdd(s0);
            let r1 = subgroupAdd(s1);
            let r2 = subgroupAdd(s2);
            let r3 = subgroupAdd(s3);
            if (g_lane == 0u) {
                if (v0) { C[c0] = r0 * u.alpha; }
                if (v1) { C[c0 + 1u] = r1 * u.alpha; }
                if (v2) { C[c0 + 2u] = r2 * u.alpha; }
                if (v3) { C[c0 + 3u] = r3 * u.alpha; }
            }
        } else if (reduce_mode == 2u) {
            let r0 = subgroupAdd(s0);
            let r1 = subgroupAdd(s1);
            let r2 = subgroupAdd(s2);
            let r3 = subgroupAdd(s3);
            if (sg_id == 0u) {
                wg_sums_vec4[local_id / expected_sg_size] = vec4<f32>(r0, r1, r2, r3);
            }
            workgroupBarrier();
            let num_sg_per_g = group_lanes / expected_sg_size;
            let g_sg_base = g_id * num_sg_per_g;
            if (g_lane < 4u) {
                let col = c0 + g_lane;
                if (col < c_end && col < u.N) {
                    var acc: f32 = 0.0;
                    for (var i: u32 = 0u; i < num_sg_per_g; i = i + 1u) {
                        acc = acc + wg_sums_vec4[g_sg_base + i][g_lane];
                    }
                    C[col] = acc * u.alpha;
                }
            }
            workgroupBarrier();
        } else {
            let vals = vec4<f32>(s0, s1, s2, s3);
            for (var r: u32 = 0u; r < 4u; r = r + 1u) {
                multicol_wg_sums[local_id] = vals[r];
                workgroupBarrier();
                if (g_lane == 0u) {
                    let col = c0 + r;
                    if (col < c_end && col < u.N) {
                        var acc: f32 = 0.0;
                        let g_base = g_id * group_lanes;
                        for (var i: u32 = 0u; i < group_lanes; i = i + 1u) {
                            acc = acc + multicol_wg_sums[g_base + i];
                        }
                        C[col] = acc * u.alpha;
                    }
                }
                workgroupBarrier();
            }
        }
    }
}

// Cooperative 4-column GEMV entry point (handles arbitrary K and N)
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main_vec4(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    let local_id = lid.x;

    // Fold runtime linear-subgroup guard + reduction mode selection into a single
    // workgroupUniformLoad so every barrier/subgroup branch depends solely on it:
    // 0u = shared-memory local_id fallback, 1u = direct subgroupAdd (0-barrier),
    // 2u = two-level subgroupAdd + wg_sums_vec4.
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
        let num_sgs = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
        if (!FORCE_SHARED_REDUCE && atomicLoad(&wg_sg_bad_atomic) == 0u && num_sgs <= 64u) {
            if (sg_size >= WORKGROUP_SIZE) {
                mode = 1u;
            } else {
                mode = 2u;
            }
        }
        wg_reduce_mode = mode;
    }
    let reduce_mode = workgroupUniformLoad(&wg_reduce_mode);

    // Global output column base (supports 2D dispatch for large N)
    let wg_linear = wg_id.y * u.workgroups_x + wg_id.x;
    let base_col = wg_linear * COLS_PER_WG;

    let v0 = base_col < u.N;
    let v1 = (base_col + 1u) < u.N;
    let v2 = (base_col + 2u) < u.N;
    let v3 = (base_col + 3u) < u.N;

    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;

    if (u.transpose_b == 1u) {
        if (v3) {
            let K8 = u.K >> 3u;
            let o0 = base_col * u.K;
            let o1 = (base_col + 1u) * u.K;
            let o2 = (base_col + 2u) * u.K;
            let o3 = (base_col + 3u) * u.K;
            for (var k8: u32 = local_id; k8 < K8; k8 = k8 + WORKGROUP_SIZE) {
                let k = k8 << 3u;
                let a0 = vec4<f32>(A[k], A[k + 1u], A[k + 2u], A[k + 3u]);
                let a1 = vec4<f32>(A[k + 4u], A[k + 5u], A[k + 6u], A[k + 7u]);
                s0 = s0 + dot4_f16(a0, o0 + k) + dot4_f16(a1, o0 + k + 4u);
                s1 = s1 + dot4_f16(a0, o1 + k) + dot4_f16(a1, o1 + k + 4u);
                s2 = s2 + dot4_f16(a0, o2 + k) + dot4_f16(a1, o2 + k + 4u);
                s3 = s3 + dot4_f16(a0, o3 + k) + dot4_f16(a1, o3 + k + 4u);
            }
            for (var k: u32 = (K8 << 3u) + local_id; k < u.K; k = k + WORKGROUP_SIZE) {
                let av = A[k];
                s0 = s0 + av * f32(B[o0 + k]);
                s1 = s1 + av * f32(B[o1 + k]);
                s2 = s2 + av * f32(B[o2 + k]);
                s3 = s3 + av * f32(B[o3 + k]);
            }
        } else if (v0) {
            let o0 = base_col * u.K;
            let o1 = select(0u, (base_col + 1u) * u.K, v1);
            let o2 = select(0u, (base_col + 2u) * u.K, v2);
            for (var k: u32 = local_id; k < u.K; k = k + WORKGROUP_SIZE) {
                let av = A[k];
                s0 = s0 + av * f32(B[o0 + k]);
                if (v1) {
                    s1 = s1 + av * f32(B[o1 + k]);
                }
                if (v2) {
                    s2 = s2 + av * f32(B[o2 + k]);
                }
            }
        }
    } else {
        if (v3) {
            for (var k: u32 = local_id; k < u.K; k = k + WORKGROUP_SIZE) {
                let av = A[k];
                let row_off = k * u.N + base_col;
                s0 = s0 + av * f32(B[row_off]);
                s1 = s1 + av * f32(B[row_off + 1u]);
                s2 = s2 + av * f32(B[row_off + 2u]);
                s3 = s3 + av * f32(B[row_off + 3u]);
            }
        } else if (v0) {
            for (var k: u32 = local_id; k < u.K; k = k + WORKGROUP_SIZE) {
                let av = A[k];
                let row_off = k * u.N + base_col;
                s0 = s0 + av * f32(B[row_off]);
                if (v1) {
                    s1 = s1 + av * f32(B[row_off + 1u]);
                }
                if (v2) {
                    s2 = s2 + av * f32(B[row_off + 2u]);
                }
            }
        }
    }

    if (reduce_mode == 1u) {
        let r0 = subgroupAdd(s0);
        let r1 = subgroupAdd(s1);
        let r2 = subgroupAdd(s2);
        let r3 = subgroupAdd(s3);
        if (local_id == 0u) {
            if (v0) { C[base_col] = r0 * u.alpha; }
            if (v1) { C[base_col + 1u] = r1 * u.alpha; }
            if (v2) { C[base_col + 2u] = r2 * u.alpha; }
            if (v3) { C[base_col + 3u] = r3 * u.alpha; }
        }
    } else if (reduce_mode == 2u) {
        let r0 = subgroupAdd(s0);
        let r1 = subgroupAdd(s1);
        let r2 = subgroupAdd(s2);
        let r3 = subgroupAdd(s3);
        if (sg_id == 0u) {
            wg_sums_vec4[local_id / expected_sg_size] = vec4<f32>(r0, r1, r2, r3);
        }
        workgroupBarrier();
        let num_sgs = (WORKGROUP_SIZE + expected_sg_size - 1u) / expected_sg_size;
        if (local_id < 4u) {
            let col = base_col + local_id;
            if (col < u.N) {
                var acc: f32 = 0.0;
                for (var i: u32 = 0u; i < num_sgs; i = i + 1u) {
                    acc = acc + wg_sums_vec4[i][local_id];
                }
                C[col] = acc * u.alpha;
            }
        }
    } else {
        let vals = vec4<f32>(s0, s1, s2, s3);
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            multicol_wg_sums[local_id] = vals[r];
            workgroupBarrier();
            if (local_id == 0u) {
                let col = base_col + r;
                if (col < u.N) {
                    var acc: f32 = 0.0;
                    for (var i: u32 = 0u; i < WORKGROUP_SIZE; i = i + 1u) {
                        acc = acc + multicol_wg_sums[i];
                    }
                    C[col] = acc * u.alpha;
                }
            }
            workgroupBarrier();
        }
    }
}

// ============================================================================
// Cooperative 4-thread GEMV (64 columns per workgroup)
// ============================================================================
// 4 threads collaborate per output column with shared memory reduction.
// 256 threads = 64 columns × 4 threads. Each thread handles K/4 elements,
// giving large contiguous reads per thread and trivial 4-way reduction.

const COLS_PER_WG_4T: u32 = 64u;
const THREADS_PER_COL_4T: u32 = 4u;
var<workgroup> wg_sums_4t: array<f32, MAX_WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main_cols64(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    let local_id = lid.x;
    let col_in_wg = local_id / THREADS_PER_COL_4T;
    let thread_in_col = local_id % THREADS_PER_COL_4T;

    let wg_linear = wg_id.y * u.workgroups_x + wg_id.x;
    let base_col = wg_linear * COLS_PER_WG_4T;
    let col = base_col + col_in_wg;

    let is_valid = col < u.N;

    var partial_sum: f32 = 0.0;

    if (is_valid) {
        let k_per_thread = (u.K + THREADS_PER_COL_4T - 1u) / THREADS_PER_COL_4T;
        let k_start = thread_in_col * k_per_thread;
        let k_end = min(k_start + k_per_thread, u.K);

        var k = k_start;
        let k_aligned_end = k_start + ((k_end - k_start) / 4u) * 4u;

        if (u.transpose_b == 1u) {
            let b_row_offset = col * u.K;

            for (; k < k_aligned_end; k = k + 4u) {
                let a = vec4<f32>(A[k], A[k + 1u], A[k + 2u], A[k + 3u]);
                let b = vec4<f32>(
                    f32(B[b_row_offset + k]),
                    f32(B[b_row_offset + k + 1u]),
                    f32(B[b_row_offset + k + 2u]),
                    f32(B[b_row_offset + k + 3u])
                );
                partial_sum += dot(a, b);
            }

            for (; k < k_end; k = k + 1u) {
                partial_sum += A[k] * f32(B[b_row_offset + k]);
            }
        } else {
            for (; k < k_aligned_end; k = k + 4u) {
                let a = vec4<f32>(A[k], A[k + 1u], A[k + 2u], A[k + 3u]);
                let b = vec4<f32>(
                    f32(B[k * u.N + col]),
                    f32(B[(k + 1u) * u.N + col]),
                    f32(B[(k + 2u) * u.N + col]),
                    f32(B[(k + 3u) * u.N + col])
                );
                partial_sum = partial_sum + dot(a, b);
            }

            for (; k < k_end; k = k + 1u) {
                partial_sum = partial_sum + A[k] * f32(B[k * u.N + col]);
            }
        }
    }

    wg_sums_4t[local_id] = partial_sum;
    workgroupBarrier();

    if (thread_in_col == 0u && is_valid) {
        let base = col_in_wg * THREADS_PER_COL_4T;
        var final_sum: f32 = wg_sums_4t[base]
            + wg_sums_4t[base + 1u]
            + wg_sums_4t[base + 2u]
            + wg_sums_4t[base + 3u];
        C[col] = final_sum * u.alpha;
    }
}
