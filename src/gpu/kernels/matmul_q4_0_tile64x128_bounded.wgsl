// Tiled 64x128 native GGUF block GEMM for prefill (M > 1), supporting all five
// native GGUF block formats (Q4_0, Q4_1, Q8_0, Q6_K, Q5_0) in strict F32 with
// ascending K accumulation order. Bindings, uniforms and block semantics match
// matmul_q4_0_tile64.wgsl; native GGUF blocks remain interleaved with no repacking.
//
// 64 weight rows x 128 token columns per 256-invocation workgroup using two-half
// STAGE=16 (12,544 B LDS <= 16 KiB for 2+ WGs/CU occupancy):
// - 64 rows x 4 words = 256 threads load each 32-value GGUF block ONCE per outer
//   iteration, writing the low 16 values into w_tile and holding the high 16 in
//   4 registers across half 0 (zero redundant weight loads, zero idle lanes).
// - Padded x_tile stride (33 vec4s) eliminates write bank conflicts on coalesced
//   loads while keeping FMA reads broadcast-free.
// - Workgroup-uniform has_hi (m0 + 64 < M) skips upper-64 input loads, stores
//   and FMAs on short prompts (M <= 64) while preserving tile64's exact row grid.
// MIT License
//
// Copyright (c) 2026 Nehanth Narendrula
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
override WORKGROUP_SIZE: u32 = 256u;
override COLS_PER_WG: u32 = 4u;
override THREADS_PER_COL_GEMV: u32 = 32u;
override TILE_SIZE: u32 = 16u;
override BLOCK_VALUES: u32 = 32u;
override BLOCK_BYTES: u32 = 18u;
override QUANT_FORMAT: u32 = 0u;

struct Uniforms {
    M: u32, N: u32, K: u32, alpha: f32,
    blocks: u32, a_offset: u32, b_row: u32, c_offset: u32,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

const TILE_ROWS: u32 = 64u;
const TILE_TOKENS: u32 = 128u;
const STAGE: u32 = 16u;
const X_STRIDE: u32 = 33u;

// w_tile: 16 x 64 f32 = 4,096 B (scalar stores per thread, contiguous vec4 reads).
// x_tile: 16 x 33 vec4<f32> = 8,448 B (stride 33 eliminates write bank conflicts).
// Total shared memory = 12,544 B.
var<workgroup> w_tile: array<f32, STAGE * TILE_ROWS>;
var<workgroup> x_tile: array<vec4<f32>, STAGE * X_STRIDE>;

struct WeightPair {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

fn q40_byte(offset: u32) -> u32 {
    return (weights[offset / 4u] >> ((offset % 4u) * 8u)) & 255u;
}
fn packed_half(offset: u32) -> f32 {
    if ((offset & 1u) == 0u) {
        let bits = (weights[offset / 4u] >> ((offset & 2u) * 8u)) & 0xffffu;
        return unpack2x16float(bits).x;
    }
    return unpack2x16float(q40_byte(offset) | (q40_byte(offset + 1u) << 8u)).x;
}
fn packed_signed_byte(offset: u32) -> i32 {
    return bitcast<i32>(q40_byte(offset) << 24u) >> 24;
}
fn tile_word(offset: u32) -> u32 {
    let shift = (offset & 3u) * 8u;
    let low = weights[offset / 4u];
    if (shift == 0u) { return low; }
    return (low >> shift) | (weights[offset / 4u + 1u] << (32u - shift));
}
fn unpack_q4_0_lo(word: u32, scale: f32) -> vec4<f32> {
    return vec4<f32>(
        scale * f32(i32((word >> 0u) & 15u) - 8),
        scale * f32(i32((word >> 8u) & 15u) - 8),
        scale * f32(i32((word >> 16u) & 15u) - 8),
        scale * f32(i32((word >> 24u) & 15u) - 8),
    );
}
fn unpack_q4_0_hi(word: u32, scale: f32) -> vec4<f32> {
    return vec4<f32>(
        scale * f32(i32((word >> 4u) & 15u) - 8),
        scale * f32(i32((word >> 12u) & 15u) - 8),
        scale * f32(i32((word >> 20u) & 15u) - 8),
        scale * f32(i32((word >> 28u) & 15u) - 8),
    );
}
fn unpack_q4_1_lo(word: u32, scale: f32, min_val: f32) -> vec4<f32> {
    return vec4<f32>(
        scale * f32((word >> 0u) & 15u) + min_val,
        scale * f32((word >> 8u) & 15u) + min_val,
        scale * f32((word >> 16u) & 15u) + min_val,
        scale * f32((word >> 24u) & 15u) + min_val,
    );
}
fn unpack_q4_1_hi(word: u32, scale: f32, min_val: f32) -> vec4<f32> {
    return vec4<f32>(
        scale * f32((word >> 4u) & 15u) + min_val,
        scale * f32((word >> 12u) & 15u) + min_val,
        scale * f32((word >> 20u) & 15u) + min_val,
        scale * f32((word >> 28u) & 15u) + min_val,
    );
}
fn unpack_q5_0_quad(word: u32, hi_bits: u32, shift_nib: u32, bit_base: u32, scale: f32) -> vec4<f32> {
    let q0 = ((word >> (0u + shift_nib)) & 15u) | (((hi_bits >> (bit_base + 0u)) & 1u) << 4u);
    let q1 = ((word >> (8u + shift_nib)) & 15u) | (((hi_bits >> (bit_base + 1u)) & 1u) << 4u);
    let q2 = ((word >> (16u + shift_nib)) & 15u) | (((hi_bits >> (bit_base + 2u)) & 1u) << 4u);
    let q3 = ((word >> (24u + shift_nib)) & 15u) | (((hi_bits >> (bit_base + 3u)) & 1u) << 4u);
    return vec4<f32>(
        scale * f32(i32(q0) - 16),
        scale * f32(i32(q1) - 16),
        scale * f32(i32(q2) - 16),
        scale * f32(i32(q3) - 16),
    );
}
fn unpack_q8_0_word(word: u32, scale: f32) -> vec4<f32> {
    return vec4<f32>(
        scale * f32(bitcast<i32>(((word >> 0u) & 255u) << 24u) >> 24),
        scale * f32(bitcast<i32>(((word >> 8u) & 255u) << 24u) >> 24),
        scale * f32(bitcast<i32>(((word >> 16u) & 255u) << 24u) >> 24),
        scale * f32(bitcast<i32>(((word >> 24u) & 255u) << 24u) >> 24),
    );
}
fn unpack_q6k_quad(base: u32, d: f32, local0: u32) -> vec4<f32> {
    let half_idx = local0 / 128u;
    let section = (local0 % 128u) / 32u;
    let lane0 = local0 % 32u;
    let low_w = tile_word(base + half_idx * 64u + (section % 2u) * 32u + lane0);
    let high_w = tile_word(base + 128u + half_idx * 32u + lane0);
    let lo_shift = (section / 2u) * 4u;
    let hi_shift = section * 2u;
    let sc = d * f32(packed_signed_byte(base + 192u + local0 / 16u));
    let v0 = ((low_w >> (0u + lo_shift)) & 15u) | (((high_w >> (0u + hi_shift)) & 3u) << 4u);
    let v1 = ((low_w >> (8u + lo_shift)) & 15u) | (((high_w >> (8u + hi_shift)) & 3u) << 4u);
    let v2 = ((low_w >> (16u + lo_shift)) & 15u) | (((high_w >> (16u + hi_shift)) & 3u) << 4u);
    let v3 = ((low_w >> (24u + lo_shift)) & 15u) | (((high_w >> (24u + hi_shift)) & 3u) << 4u);
    return vec4<f32>(
        sc * f32(i32(v0) - 32),
        sc * f32(i32(v1) - 32),
        sc * f32(i32(v2) - 32),
        sc * f32(i32(v3) - 32),
    );
}

// Loads and decodes 4 lo + 4 hi weights for one row (word ww in 0..3 of a 32-value
// block at k0), reading the block header and packed words once across both halves.
fn decode_weight_pair(row: u32, k0: u32, ww: u32) -> WeightPair {
    if (row >= u.N) { return WeightPair(vec4<f32>(0.0), vec4<f32>(0.0)); }
    let b_row = u.b_row + row;
    if (QUANT_FORMAT == 3u) {
        let base = (b_row * u.blocks + k0 / 256u) * 210u;
        let d = packed_half(base + 208u);
        let local_lo = (k0 % 256u) + ww * 4u;
        return WeightPair(
            unpack_q6k_quad(base, d, local_lo),
            unpack_q6k_quad(base, d, local_lo + 16u),
        );
    }
    let base = (b_row * u.blocks + k0 / 32u) * BLOCK_BYTES;
    if (QUANT_FORMAT == 2u) {
        let scale = packed_half(base);
        return WeightPair(
            unpack_q8_0_word(tile_word(base + 2u + ww * 4u), scale),
            unpack_q8_0_word(tile_word(base + 18u + ww * 4u), scale),
        );
    }
    if (QUANT_FORMAT == 4u) {
        let scale = packed_half(base);
        let hi_bits = tile_word(base + 2u);
        let word = tile_word(base + 6u + ww * 4u);
        return WeightPair(
            unpack_q5_0_quad(word, hi_bits, 0u, ww * 4u, scale),
            unpack_q5_0_quad(word, hi_bits, 4u, 16u + ww * 4u, scale),
        );
    }
    if (QUANT_FORMAT == 1u) {
        let sm = unpack2x16float(weights[base / 4u]);
        let word = weights[base / 4u + 1u + ww];
        return WeightPair(
            unpack_q4_1_lo(word, sm.x, sm.y),
            unpack_q4_1_hi(word, sm.x, sm.y),
        );
    }
    let scale = packed_half(base);
    let word = tile_word(base + 2u + ww * 4u);
    return WeightPair(
        unpack_q4_0_lo(word, scale),
        unpack_q4_0_hi(word, scale),
    );
}

fn load_token_quad(m_base: u32, gk: u32) -> vec4<f32> {
    var xv = vec4<f32>(0.0);
    if (m_base < u.M) { xv.x = input[u.a_offset + m_base * u.K + gk]; }
    if (m_base + 1u < u.M) { xv.y = input[u.a_offset + (m_base + 1u) * u.K + gk]; }
    if (m_base + 2u < u.M) { xv.z = input[u.a_offset + (m_base + 2u) * u.K + gk]; }
    if (m_base + 3u < u.M) { xv.w = input[u.a_offset + (m_base + 3u) * u.K + gk]; }
    return xv;
}

fn stage_x_half(k_base: u32, m0: u32, live_tile: bool, has_hi: bool, lane: u32) {
    if (!live_tile) { return; }
    if (has_hi) {
        // 32 token-quads x 8 k-pairs = 256 threads; consecutive lanes read
        // consecutive K elements (64-byte coalesced loads) with 0 bank conflicts.
        let cq = lane / 8u;
        let kp = lane % 8u;
        let m_base = m0 + cq * 4u;
        let k_a = kp * 2u;
        x_tile[k_a * X_STRIDE + cq] = load_token_quad(m_base, k_base + k_a);
        x_tile[(k_a + 1u) * X_STRIDE + cq] = load_token_quad(m_base, k_base + k_a + 1u);
    } else {
        // Short-prompt fast path (m0 + 64 >= M): all 256 lanes load 16 token-quads
        // x 16 K elements (1 vec4/lane, 0 idle lanes, 0 upper-64 traffic).
        let cq = lane / 16u;
        let xk = lane % 16u;
        x_tile[xk * X_STRIDE + cq] = load_token_quad(m0 + cq * 4u, k_base + xk);
    }
}

fn store_w_half(wr: u32, ww: u32, vals: vec4<f32>) {
    let kb = ww * 4u;
    w_tile[(kb + 0u) * TILE_ROWS + wr] = vals.x;
    w_tile[(kb + 1u) * TILE_ROWS + wr] = vals.y;
    w_tile[(kb + 2u) * TILE_ROWS + wr] = vals.z;
    w_tile[(kb + 3u) * TILE_ROWS + wr] = vals.w;
}

fn store_out_col(m_col: u32, r0: u32, vals: vec4<f32>) {
    let base = u.c_offset + m_col * u.N + r0;
    output[base] = vals.x * u.alpha;
    if (r0 + 1u < u.N) { output[base + 1u] = vals.y * u.alpha; }
    if (r0 + 2u < u.N) { output[base + 2u] = vals.z * u.alpha; }
    if (r0 + 3u < u.N) { output[base + 3u] = vals.w * u.alpha; }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let tiles_n = (u.N + TILE_ROWS - 1u) / TILE_ROWS;
    let tiles_m = (u.M + TILE_TOKENS - 1u) / TILE_TOKENS;
    let tile = group.x + group.y * grid.x;
    let live_tile = tile < tiles_n * tiles_m;
    let n0 = (tile % tiles_n) * TILE_ROWS;
    let m0 = (tile / tiles_n) * TILE_TOKENS;
    let has_hi = live_tile && (m0 + 64u < u.M);

    let wr = lane / 4u;
    let ww = lane % 4u;
    let row_group = lane % 16u;
    let token_group = lane / 16u;
    let r0 = n0 + row_group * 4u;
    let m_lo = m0 + token_group * 4u;
    let m_hi = m0 + (16u + token_group) * 4u;
    let run_x0 = live_tile && (r0 < u.N) && (m_lo < u.M);
    let run_x1 = run_x0 && (m_hi < u.M);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var acc4 = vec4<f32>(0.0);
    var acc5 = vec4<f32>(0.0);
    var acc6 = vec4<f32>(0.0);
    var acc7 = vec4<f32>(0.0);

    for (var k0 = 0u; k0 < u.K; k0 += 32u) {
        var w_hi = vec4<f32>(0.0);
        if (live_tile) {
            let wp = decode_weight_pair(n0 + wr, k0, ww);
            store_w_half(wr, ww, wp.lo);
            w_hi = wp.hi;
        }
        stage_x_half(k0, m0, live_tile, has_hi, lane);
        workgroupBarrier();

        if (run_x0) {
            for (var k = 0u; k < STAGE; k++) {
                let rb = k * TILE_ROWS + row_group * 4u;
                let w = vec4<f32>(w_tile[rb], w_tile[rb + 1u], w_tile[rb + 2u], w_tile[rb + 3u]);
                let tx0 = x_tile[k * X_STRIDE + token_group];
                acc0 = fma(w, vec4<f32>(tx0.x), acc0);
                acc1 = fma(w, vec4<f32>(tx0.y), acc1);
                acc2 = fma(w, vec4<f32>(tx0.z), acc2);
                acc3 = fma(w, vec4<f32>(tx0.w), acc3);
                if (run_x1) {
                    let tx1 = x_tile[k * X_STRIDE + 16u + token_group];
                    acc4 = fma(w, vec4<f32>(tx1.x), acc4);
                    acc5 = fma(w, vec4<f32>(tx1.y), acc5);
                    acc6 = fma(w, vec4<f32>(tx1.z), acc6);
                    acc7 = fma(w, vec4<f32>(tx1.w), acc7);
                }
            }
        }
        workgroupBarrier();

        if (live_tile) {
            store_w_half(wr, ww, w_hi);
        }
        stage_x_half(k0 + STAGE, m0, live_tile, has_hi, lane);
        workgroupBarrier();

        if (run_x0) {
            for (var k = 0u; k < STAGE; k++) {
                let rb = k * TILE_ROWS + row_group * 4u;
                let w = vec4<f32>(w_tile[rb], w_tile[rb + 1u], w_tile[rb + 2u], w_tile[rb + 3u]);
                let tx0 = x_tile[k * X_STRIDE + token_group];
                acc0 = fma(w, vec4<f32>(tx0.x), acc0);
                acc1 = fma(w, vec4<f32>(tx0.y), acc1);
                acc2 = fma(w, vec4<f32>(tx0.z), acc2);
                acc3 = fma(w, vec4<f32>(tx0.w), acc3);
                if (run_x1) {
                    let tx1 = x_tile[k * X_STRIDE + 16u + token_group];
                    acc4 = fma(w, vec4<f32>(tx1.x), acc4);
                    acc5 = fma(w, vec4<f32>(tx1.y), acc5);
                    acc6 = fma(w, vec4<f32>(tx1.z), acc6);
                    acc7 = fma(w, vec4<f32>(tx1.w), acc7);
                }
            }
        }
        workgroupBarrier();
    }

    if (!live_tile || r0 >= u.N) { return; }
    if (m_lo + 0u < u.M) { store_out_col(m_lo + 0u, r0, acc0); }
    if (m_lo + 1u < u.M) { store_out_col(m_lo + 1u, r0, acc1); }
    if (m_lo + 2u < u.M) { store_out_col(m_lo + 2u, r0, acc2); }
    if (m_lo + 3u < u.M) { store_out_col(m_lo + 3u, r0, acc3); }
    if (run_x1) {
        store_out_col(m_hi + 0u, r0, acc4);
        if (m_hi + 1u < u.M) { store_out_col(m_hi + 1u, r0, acc5); }
        if (m_hi + 2u < u.M) { store_out_col(m_hi + 2u, r0, acc6); }
        if (m_hi + 3u < u.M) { store_out_col(m_hi + 3u, r0, acc7); }
    }
}
