import { ATTENTION_PREFILL_QUERY_TILE_F16KV_VARIANT } from './attention-prefill-query-tile-f16kv-variant.js';
import { ATTENTION_DECODE_ONLINE_F32_VARIANT } from './attention-decode-online-f32-variant.js';
import { ATTENTION_DECODE_ONLINE_F16KV_VARIANT } from './attention-decode-online-variant.js';
import { WGSL_PATCH_VARIANTS } from './wgsl-patch-variants.js';
import { PAIRED_POINTWISE_VARIANTS } from './paired-pointwise-variants.js';
import { MOE_SHARED_SLOT_DOWN_PAIR_COMBINE_RESIDUAL_VARIANT } from './moe-shared-slot-variants.js';

// Linear-attention gated RMSNorm: norm(x) * w * act(z). Derived kernels change
// only act() to sigmoid; source edits require regeneration and refreshed digests.
const SCALAR_SIGMOID_NORM_GATE_RULES = Object.freeze([
  {
    type: 'literal',
    count: 1,
    from: 'override RECURRENT_STATE_COMPONENTS: u32 = 1u;\n',
    to: '// Gated RMSNorm with a sigmoid gate: norm(x) * w * sigmoid(z). Silu lanes use the source.\n'
      + 'override RECURRENT_STATE_COMPONENTS: u32 = 1u;\n',
  },
  {
    type: 'literal',
    count: 1,
    from: 'let gate = silu(f32(z_proj[z_index]));',
    to: 'let gate = sigmoid_refined(f32(z_proj[z_index]));',
  },
]);

/** @param {string} kernel */
function scalarSigmoidNormGateVariant(kernel) {
  return {
    id: `${kernel.replaceAll('_', '-')}-sigmoid-gate`,
    source: `src/gpu/kernels/${kernel}.wgsl`,
    target: `src/gpu/kernels/${kernel.replace(/_f16$/u, '')}_sigmoid_gate${kernel.endsWith('_f16') ? '_f16' : ''}.wgsl`,
    rules: SCALAR_SIGMOID_NORM_GATE_RULES,
  };
}

/**
 * @param {string} from
 * @param {string} to
 */
function literalRule(from, to, count = 1) {
  return { type: 'literal', count, from, to };
}

/**
 * @param {number} binding
 * @param {'read' | 'read_write'} access
 * @param {string} name
 */
function f16StorageBinding(binding, access, name) {
  const variable = `@group(0) @binding(${binding}) var<storage, ${access}> ${name}`;
  return literalRule(`${variable}: array<f32>;`, `${variable}: array<f16>;`);
}

/**
 * @param {string} kernel
 * @param {string} sourceDescription
 * @param {string} f16Description
 * @param {ReturnType<typeof literalRule>[]} rules
 */
function energyF16Variant(kernel, sourceDescription, f16Description, rules) {
  return {
    id: `${kernel.replaceAll('_', '-')}-f16`,
    source: `src/gpu/kernels/${kernel}.wgsl`,
    target: `src/gpu/kernels/${kernel}_f16.wgsl`,
    rules: [
      literalRule(
        `// ${kernel}.wgsl\n// ${sourceDescription}\n`,
        `// ${kernel}_f16.wgsl\n// ${f16Description}\n\nenable f16;\n`,
      ),
      ...rules,
    ],
  };
}

const QUINTEL_F16_READ_RULES = [
  literalRule('let value = state[idx];', 'let value = f32(state[idx]);'),
  literalRule('let diff = value - state[mirrorIdx];', 'let diff = value - f32(state[mirrorIdx]);', 3),
];

// Keep quantized weight unpacking, accumulation and dispatch geometry in each
// canonical f16-activation kernel. These entry points specialize only storage I/O.
/**
 * @param {string} kernel
 * @param {string} entryPoint
 */
function f32OutputMatmulVariant(kernel, entryPoint, f32Activations = false) {
  const targetKernel = f32Activations ? kernel.replace(/_f16a$/u, '_f32a') : kernel;
  const targetEntry = f32Activations ? entryPoint.replace(/_f16a$/u, '_f32a') : entryPoint;
  const rules = [
    literalRule('var<storage, read_write> C_f16: array<f16>;', 'var<storage, read_write> C_f32: array<f32>;'),
    literalRule(`fn ${entryPoint}(`, `fn ${targetEntry}_f32out(`),
    literalRule('C_f16[row * u.N + col] = f16(final_sum * u.alpha);', 'C_f32[row * u.N + col] = final_sum * u.alpha;'),
  ];
  if (f32Activations) {
    rules.push(
      literalRule('enable f16;\n\n', ''),
      literalRule('var<storage, read> A: array<f16>;', 'var<storage, read> A: array<f32>;'),
      literalRule('f32(A[row * u.K + k])', 'A[row * u.K + k]'),
    );
  }
  return {
    id: `${targetKernel.replaceAll('_', '-')}-f32out`,
    source: `src/gpu/kernels/${kernel}.wgsl`,
    target: `src/gpu/kernels/${targetKernel}_f32out.wgsl`,
    byteIdenticalTarget: true,
    rules,
  };
}

export const WGSL_GENERATED_VARIANTS = Object.freeze([
  f32OutputMatmulVariant('fused_matmul_w4a16_f16a', 'main_multicol_f16a'),
  f32OutputMatmulVariant('fused_matmul_w4a16_batched_f16a', 'main_batched_f16a'),
  f32OutputMatmulVariant('fused_matmul_litert_int4_f16a', 'main_multicol_f16a'),
  f32OutputMatmulVariant('fused_matmul_litert_int4_f16a', 'main_multicol_f16a', true),
  {
    id: 'fused-matmul-q4-multicol-f16a-f32acc',
    source: 'src/gpu/kernels/fused_matmul_q4_multicol_f16a.wgsl',
    target: 'src/gpu/kernels/fused_matmul_q4_multicol_f16a_f32acc.wgsl',
    rules: [
      literalRule(
        '// Fused Q4_K Matmul Kernel - W4A16 (F16 IO, F32 accumulator, multicol)\n'
        + '//\n'
        + '// Computes C_f16 = A * dequant(B_q4k) for M=1 GEMV with f16 activations and f32 internal accumulation.\n',
        '// Fused Q4_K Matmul Kernel - W4A16 (F16 IO, F32 accumulator, multicol alias)\n'
        + '//\n'
        + '// Computes C_f16 = A * dequant(B_q4k) for M=1 GEMV with f16 activations and f32 internal accumulation.\n'
        + '// Compatibility alias entrypoint for fused_matmul_q4_multicol_f16a.wgsl (both accumulate in f32).\n',
      ),
      literalRule('fn main_multicol_f16a(', 'fn main_multicol_f16a_f32acc('),
    ],
  },
  {
    id: 'conv2d-f16',
    source: 'src/gpu/kernels/conv2d.wgsl',
    target: 'src/gpu/kernels/conv2d_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: `// Conv2D Kernel (NCHW)
//
// Naive direct convolution with padding and stride.
`,
        to: `// Conv2D Kernel (NCHW, f16)

enable f16;
`,
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(2) var<storage, read> weight: array<f32>;',
        to: '@group(0) @binding(2) var<storage, read> weight: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(3) var<storage, read> bias: array<f32>;',
        to: '@group(0) @binding(3) var<storage, read> bias: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(4) var<storage, read_write> output: array<f32>;',
        to: '@group(0) @binding(4) var<storage, read_write> output: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '    var sum: f32 = bias[out_c];',
        to: '    var sum: f32 = f32(bias[out_c]);',
      },
      {
        type: 'literal',
        count: 1,
        from: '                sum = sum + input[input_idx] * weight[weight_idx];',
        to: '                sum = sum + f32(input[input_idx]) * f32(weight[weight_idx]);',
      },
      {
        type: 'literal',
        count: 1,
        from: '    output[idx] = sum;',
        to: '    output[idx] = f16(sum);',
      },
    ],
  },
  energyF16Variant('energy_eval',
    'Computes per-element energy contributions for (state - target)^2.',
    'Computes per-element energy contributions for f16 inputs.',
    [
      f16StorageBinding(1, 'read', 'state'),
      f16StorageBinding(2, 'read', 'targetBuf'),
      literalRule('let diff = state[idx] - targetBuf[idx];', 'let diff = f32(state[idx] - targetBuf[idx]);'),
    ]),
  energyF16Variant('energy_update',
    'Gradient step on state towards target: state -= stepSize * gradientScale * (state - target).',
    'Gradient step on f16 state towards f16 target.',
    [
      f16StorageBinding(1, 'read_write', 'state'),
      f16StorageBinding(2, 'read', 'targetBuf'),
      literalRule(
        `    let diff = state[idx] - targetBuf[idx];
    state[idx] = state[idx] - (u.stepSize * u.gradientScale * diff);`,
        `    let diff = f32(state[idx] - targetBuf[idx]);
    let next = f32(state[idx]) - (u.stepSize * u.gradientScale * diff);
    state[idx] = f16(next);`,
      ),
    ]),
  energyF16Variant('energy_quintel_grad',
    'Quintel gradient kernel: compute dE/d(state) for symmetry/count/center/binarize terms.',
    'Quintel gradient kernel for f16 state: compute dE/d(state) into f32 output.',
    [f16StorageBinding(1, 'read', 'state'), ...QUINTEL_F16_READ_RULES]),
  energyF16Variant('energy_quintel_reduce',
    'Reduces quintel energy components and state sum per workgroup.',
    'Reduces quintel energy components and state sum per workgroup for f16 state.',
    [f16StorageBinding(1, 'read', 'state'), ...QUINTEL_F16_READ_RULES]),
  energyF16Variant('energy_quintel_update',
    'Quintel update kernel: apply symmetry/count/center/binarize gradients.',
    'Quintel update kernel for f16 state.',
    [
      f16StorageBinding(1, 'read_write', 'state'),
      ...QUINTEL_F16_READ_RULES,
      literalRule('state[idx] = next;', 'state[idx] = f16(next);'),
    ]),
  {
    id: 'groupnorm-apply-f16',
    source: 'src/gpu/kernels/groupnorm_apply.wgsl',
    target: 'src/gpu/kernels/groupnorm_apply_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: '// GroupNorm Apply Kernel (NCHW)\n',
        to: '// GroupNorm Apply Kernel (NCHW, f16)\n\nenable f16;\n',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(3) var<storage, read> weight: array<f32>;',
        to: '@group(0) @binding(3) var<storage, read> weight: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(4) var<storage, read> bias: array<f32>;',
        to: '@group(0) @binding(4) var<storage, read> bias: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(5) var<storage, read_write> output: array<f32>;',
        to: '@group(0) @binding(5) var<storage, read_write> output: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: `    let value = (input[idx] - mean) * inv_std;
    output[idx] = value * weight[channel] + bias[channel];`,
        to: `    let value = (f32(input[idx]) - mean) * inv_std;
    let scaled = value * f32(weight[channel]) + f32(bias[channel]);
    output[idx] = f16(scaled);`,
      },
    ],
  },
  {
    id: 'groupnorm-stats-f16',
    source: 'src/gpu/kernels/groupnorm_stats.wgsl',
    target: 'src/gpu/kernels/groupnorm_stats_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: `// GroupNorm Stats Kernel (NCHW)
// Computes mean and inv-std for each group.
`,
        to: `// GroupNorm Stats Kernel (NCHW, f16 input)

enable f16;
`,
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '        let value = input[base + idx];',
        to: '        let value = f32(input[base + idx]);',
      },
    ],
  },
  {
    id: 'modulate-f16',
    source: 'src/gpu/kernels/modulate.wgsl',
    target: 'src/gpu/kernels/modulate_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: `// Modulate kernel
// Applies per-channel affine and optional gating.

override WORKGROUP_SIZE: u32 = 256u;
`,
        to: `// Modulate kernel (f16)
// Applies per-channel affine and optional gating.

enable f16;
override WORKGROUP_SIZE: u32 = 256u;
`,
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(2) var<storage, read> mod_params: array<f32>;',
        to: '@group(0) @binding(2) var<storage, read> mod_params: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(3) var<storage, read_write> output: array<f32>;',
        to: '@group(0) @binding(3) var<storage, read_write> output: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '    let raw_scale = mod_params[u.scale_offset + dim];',
        to: '    let raw_scale = f32(mod_params[u.scale_offset + dim]);',
      },
      {
        type: 'literal',
        count: 1,
        from: '    let shift = mod_params[u.shift_offset + dim];',
        to: '    let shift = f32(mod_params[u.shift_offset + dim]);',
      },
      {
        type: 'literal',
        count: 1,
        from: '    var value = input[idx] * scale + shift;',
        to: '    var value = f32(input[idx]) * scale + shift;',
      },
      {
        type: 'literal',
        count: 1,
        from: '        let gate = mod_params[u.gate_offset + dim];',
        to: '        let gate = f32(mod_params[u.gate_offset + dim]);',
      },
      {
        type: 'literal',
        count: 1,
        from: '    output[idx] = value;',
        to: '    output[idx] = f16(value);',
      },
    ],
  },
  {
    id: 'pixel-shuffle-f16',
    source: 'src/gpu/kernels/pixel_shuffle.wgsl',
    target: 'src/gpu/kernels/pixel_shuffle_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: `// Pixel shuffle (tokens -> CHW)

override WORKGROUP_SIZE: u32 = 256u;
`,
        to: `// Pixel shuffle (tokens -> CHW) f16

enable f16;
override WORKGROUP_SIZE: u32 = 256u;
`,
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(2) var<storage, read_write> output: array<f32>;',
        to: '@group(0) @binding(2) var<storage, read_write> output: array<f16>;',
      },
    ],
  },
  {
    id: 'split-qkv-f16',
    source: 'src/gpu/kernels/split_qkv.wgsl',
    target: 'src/gpu/kernels/split_qkv_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: '// split_qkv.wgsl',
        to: '// split_qkv_f16.wgsl',
      },
      {
        type: 'literal',
        count: 1,
        from: ' * Split fused QKV output into separate Q, K, V buffers.',
        to: ' * Split fused QKV output into separate Q, K, V buffers (f16).',
      },
      {
        type: 'literal',
        count: 1,
        from: '\nstruct Params {',
        to: '\nenable f16;\n\nstruct Params {',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(2) var<storage, read_write> Q: array<f32>;',
        to: '@group(0) @binding(2) var<storage, read_write> Q: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(3) var<storage, read_write> K: array<f32>;',
        to: '@group(0) @binding(3) var<storage, read_write> K: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(4) var<storage, read_write> V: array<f32>;',
        to: '@group(0) @binding(4) var<storage, read_write> V: array<f16>;',
      },
    ],
  },
  {
    id: 'split-qg-f16',
    source: 'src/gpu/kernels/split_qg.wgsl',
    target: 'src/gpu/kernels/split_qg_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: '// split_qg.wgsl',
        to: '// split_qg_f16.wgsl',
      },
      {
        type: 'literal',
        count: 1,
        from: 'struct Params {',
        to: 'enable f16;\n\nstruct Params {',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(2) var<storage, read_write> Q: array<f32>;',
        to: '@group(0) @binding(2) var<storage, read_write> Q: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(3) var<storage, read_write> G: array<f32>;',
        to: '@group(0) @binding(3) var<storage, read_write> G: array<f16>;',
      },
    ],
  },
  {
    id: 'upsample2d-f16',
    source: 'src/gpu/kernels/upsample2d.wgsl',
    target: 'src/gpu/kernels/upsample2d_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: '// Upsample2D Kernel (nearest, NCHW)\n',
        to: '// Upsample2D Kernel (nearest, NCHW, f16)\n\nenable f16;\n',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> input: array<f32>;',
        to: '@group(0) @binding(1) var<storage, read> input: array<f16>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(2) var<storage, read_write> output: array<f32>;',
        to: '@group(0) @binding(2) var<storage, read_write> output: array<f16>;',
      },
    ],
  },
  {
    id: 'gather-f16',
    source: 'src/gpu/kernels/gather.wgsl',
    target: 'src/gpu/kernels/gather_f16.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: '// gather.wgsl',
        to: '// gather_f16.wgsl',
      },
      {
        type: 'literal',
        count: 1,
        from: ' * Gather Kernel - Token Embedding Lookup',
        to: ' * Gather Kernel (F16) - Token Embedding Lookup with F16 Embeddings',
      },
      {
        type: 'literal',
        count: 1,
        from: ' * Gathers rows from an embedding matrix based on token indices.',
        to: ' * Gathers rows from an F16 embedding matrix based on token indices.',
      },
      {
        type: 'literal',
        count: 1,
        from: ' * Used for efficient embedding lookup on GPU without CPU readback.',
        to: ' * Outputs F32 for downstream computation (activations are F32).',
      },
      {
        type: 'literal',
        count: 1,
        from: '\n// Tunable workgroup size',
        to: '\nenable f16;\n\n// Tunable workgroup size',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(2) var<storage, read> embeddings: array<f32>;   // Embedding matrix [vocab_size, hidden_size]',
        to: '@group(0) @binding(2) var<storage, read> embeddings: array<f16>;   // F16 Embedding matrix [vocab_size, hidden_size]',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(3) var<storage, read_write> output: array<f32>; // Output [num_tokens, hidden_size]',
        to: '@group(0) @binding(3) var<storage, read_write> output: array<f32>; // F32 Output [num_tokens, hidden_size]',
      },
      {
        type: 'literal',
        count: 1,
        from: '    // Gather from embedding matrix',
        to: '    // Gather from F16 embedding matrix, convert to F32 output',
      },
      {
        type: 'literal',
        count: 1,
        from: '    output[tid] = embeddings[embed_offset];',
        to: '    output[tid] = f32(embeddings[embed_offset]);',
      },
    ],
  },
  ATTENTION_DECODE_ONLINE_F16KV_VARIANT,
  ATTENTION_DECODE_ONLINE_F32_VARIANT,
  ATTENTION_PREFILL_QUERY_TILE_F16KV_VARIANT,
  {
    id: 'attention-decode-paged-f16kv',
    source: 'src/gpu/kernels/attention_decode_paged_f16.wgsl',
    target: 'src/gpu/kernels/attention_decode_paged_f16kv.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: `// Paged Decode Attention Kernel (f16 Q/K/V + f16 output)
//
// Uses a page table to map logical KV positions to physical pages.
`,
        to: `// Paged Decode Attention Kernel (f16 KV)
//
// Q is f32, K/V are f16, output is f32. Uses page table indirection.
`,
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> Q: array<f16>;',
        to: '@group(0) @binding(1) var<storage, read> Q: array<f32>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(4) var<storage, read_write> output: array<f16>;',
        to: '@group(0) @binding(4) var<storage, read_write> output: array<f32>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '        q_val = f32(Q[q_offset]);',
        to: '        q_val = Q[q_offset];',
      },
      {
        type: 'literal',
        count: 1,
        from: '        output[out_offset] = f16(shared_acc[tid]);',
        to: '        output[out_offset] = shared_acc[tid];',
      },
    ],
  },
  {
    id: 'attention-decode-tiered-f16kv',
    source: 'src/gpu/kernels/attention_decode_tiered_f16.wgsl',
    target: 'src/gpu/kernels/attention_decode_tiered_f16kv.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: '// Tiered Decode Attention Kernel (f16 QKV + f16 output)',
        to: '// Tiered Decode Attention Kernel (f32 Q + f16 KV)',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(1) var<storage, read> Q: array<f16>;',
        to: '@group(0) @binding(1) var<storage, read> Q: array<f32>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '@group(0) @binding(6) var<storage, read_write> output: array<f16>;',
        to: '@group(0) @binding(6) var<storage, read_write> output: array<f32>;',
      },
      {
        type: 'literal',
        count: 1,
        from: '        q_val = f32(Q[q_offset]);',
        to: '        q_val = Q[q_offset];',
      },
      {
        type: 'literal',
        count: 1,
        from: '        output[out_offset] = f16(shared_acc[tid]);',
        to: '        output[out_offset] = shared_acc[tid];',
      },
    ],
  },
  ...['gated_delta_recurrent', 'gated_delta_recurrent_f16', 'gated_delta_fused_decode', 'gated_delta_fused_decode_f16',
    'gated_delta_fused_decode_paired', 'gated_delta_fused_decode_paired_f16']
    .map(scalarSigmoidNormGateVariant),
  {
    id: 'gated-delta-gate-paired-sigmoid',
    source: 'src/gpu/kernels/gated_delta_gate_paired.wgsl',
    target: 'src/gpu/kernels/gated_delta_gate_sigmoid_paired.wgsl',
    rules: [
      {
        type: 'literal',
        count: 1,
        from: '// Apply the paired SiLU gate to normalized, weighted recurrent output.',
        to: '// Apply the paired sigmoid gate to normalized, weighted recurrent output. Silu lanes use the source.',
      },
      {
        type: 'literal',
        count: 1,
        from: 'pair_silu(z[z_index])',
        to: 'pair_sigmoid(z[z_index])',
      },
    ],
  },
  MOE_SHARED_SLOT_DOWN_PAIR_COMBINE_RESIDUAL_VARIANT,
  ...PAIRED_POINTWISE_VARIANTS, ...WGSL_PATCH_VARIANTS,
  scalarSigmoidNormGateVariant('gated_delta_recurrent_gguf'),
  scalarSigmoidNormGateVariant('gated_delta_recurrent_gguf_register_prefill'),
]);
