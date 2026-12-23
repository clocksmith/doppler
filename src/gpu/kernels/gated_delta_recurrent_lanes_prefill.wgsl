// Gated-delta recurrent prefill, F32: one 32-lane subgroup per eight value columns.
//
// The value columns of a head are independent recurrences over the prompt. A lane keeps
// four key rows by eight columns as two mat4x4 (one column vector per key row), so each
// token needs three subgroupAdd steps, no barrier and no workgroup memory. Requires a
// subgroup size of exactly 32, head_k_dim == head_v_dim == 128, and one state component.
// Output rows are written before norm gating; the registered norm-gate pass follows.

enable subgroups;
requires subgroup_id;

override WORKGROUP_SIZE: u32 = 256u;
override RECURRENT_STATE_COMPONENTS: u32 = 1u;
const LANES: u32 = 32u;
const ROW_VECS: u32 = 32u;          // head_v_dim / 4
const SLICE_VECS: u32 = 16u;        // value columns of one workgroup / 4

struct LinearAttentionParams {
  num_tokens: u32,
  conv_dim: u32,
  conv_kernel_size: u32,
  num_v_heads: u32,
  num_k_heads: u32,
  head_k_dim: u32,
  head_v_dim: u32,
  q_size: u32,
  k_size: u32,
  value_dim: u32,
  q_rep: u32,
  norm_mode: u32,
  rms_norm_eps: f32,
  qk_l2norm_eps: f32,
  packed_flags: u32,
  b_proj_offset_elements: u32,
}

@group(0) @binding(0) var<uniform> params: LinearAttentionParams;
@group(0) @binding(1) var<storage, read> conv_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> a_proj: array<f32>;
@group(0) @binding(4) var<storage, read> b_proj: array<f32>;
@group(0) @binding(5) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(6) var<storage, read> a_log: array<f32>;
@group(0) @binding(8) var<storage, read_write> recurrent_state: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> output: array<vec4<f32>>;

fn softplus(x: f32) -> f32 { return max(x, 0.0) + log(1.0 + exp(-abs(x))); }
fn sigmoid(x: f32) -> f32 { let z = exp(-abs(x)); return select(z, 1.0, x >= 0.0) / (1.0 + z); }

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(subgroup_id) subgroup: u32,
        @builtin(subgroup_invocation_id) lane: u32) {
  let head = wid.x;
  let column = wid.y * SLICE_VECS + subgroup * 2u;   // first of two column vectors
  if (head >= params.num_v_heads || column >= ROW_VECS) { return; }

  let source_head = head / max(params.q_rep, 1u);
  let q_base = source_head * ROW_VECS + lane;
  let k_base = params.q_size / 4u + q_base;
  let v_base = (params.q_size + params.k_size) / 4u + head * ROW_VECS + column;
  let conv_stride = params.conv_dim / 4u;
  let out_base = head * ROW_VECS + column + lane;
  let out_stride = params.value_dim / 4u;
  let b_offset = select(0u, params.b_proj_offset_elements, (params.packed_flags & 1u) != 0u);
  let head_scale = inverseSqrt(f32(params.head_k_dim));
  let rate = exp(a_log[head]);

  let state_base = (head * params.head_k_dim + lane * 4u) * ROW_VECS + column;
  var left: mat4x4<f32>;
  var right: mat4x4<f32>;
  for (var row = 0u; row < 4u; row++) {
    left[row] = recurrent_state[state_base + row * ROW_VECS];
    right[row] = recurrent_state[state_base + row * ROW_VECS + 1u];
  }

  var gates: vec2<f32>;   // (decay, beta) of token block_start + lane
  for (var token = 0u; token < params.num_tokens; token++) {
    if (token % LANES == 0u) {
      let mine = min(token + lane, params.num_tokens - 1u) * params.num_v_heads + head;
      gates = vec2<f32>(exp(-rate * softplus(a_proj[mine] + dt_bias[head])), sigmoid(b_proj[b_offset + mine]));
    }
    let gate = subgroupShuffle(gates, token % LANES);
    let row = token * conv_stride;
    var q = conv_out[row + q_base];
    var k = conv_out[row + k_base];
    let norms = inverseSqrt(subgroupAdd(vec2<f32>(dot(q, q), dot(k, k))) + params.qk_l2norm_eps);
    q *= norms.x * head_scale;
    k *= norms.y;

    left *= gate.x;
    right *= gate.x;
    let left_delta = (conv_out[row + v_base] - subgroupAdd(left * k)) * gate.y;
    let right_delta = (conv_out[row + v_base + 1u] - subgroupAdd(right * k)) * gate.y;
    left += mat4x4<f32>(left_delta * k.x, left_delta * k.y, left_delta * k.z, left_delta * k.w);
    right += mat4x4<f32>(right_delta * k.x, right_delta * k.y, right_delta * k.z, right_delta * k.w);
    let left_out = subgroupAdd(left * q);
    let right_out = subgroupAdd(right * q);
    if (lane < 2u) { output[token * out_stride + out_base] = select(right_out, left_out, lane == 0u); }
  }

  for (var row = 0u; row < 4u; row++) {
    recurrent_state[state_base + row * ROW_VECS] = left[row];
    recurrent_state[state_base + row * ROW_VECS + 1u] = right[row];
  }
}
