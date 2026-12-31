import assert from 'node:assert/strict';

import {
  getActiveKernelPath,
  getActiveKernelPathPolicy,
  getActiveKernelPathSource,
  getKernelPathActivationDtype,
  getKernelPathAttentionPrecision,
  getKernelPathAttentionVariant,
  getKernelPathKVDtype,
  getKernelPathMatmulConstants,
  getKernelPathMatmulPrecision,
  getKernelPathRMSNormSpec,
  getKernelPathStepPrecision,
  getKernelPathMatmulVariant,
  getKernelPathOutputDtype,
  getKernelPathStats,
  getKernelPathStrict,
  getLayerSteps,
  isKernelPathDequant,
  isKernelPathFusedQ4K,
  kernelPathRequiresBF16Weights,
  kernelPathRequiresF32MatmulWeights,
  resolveKernelPath,
  setActiveKernelPath,
  validateKernelPath,
} from '../../src/config/kernel-path-loader.js';
import {
  createKernelRegistry,
  enterKernelRegistry,
} from '../../src/config/kernel-registry-contract.js';

const originalPath = getActiveKernelPath();
const originalSource = getActiveKernelPathSource();
const originalPolicy = getActiveKernelPathPolicy();

try {
  // String kernel path IDs are no longer supported (registry removed)
  assert.throws(
    () => resolveKernelPath('missing-kernel-path-id'),
    /no longer supported/
  );
  assert.equal(resolveKernelPath(null), null);

  // Inline kernel path objects for testing
  const fusedPath = {
    id: 'gemma2-q4k-fused-f32a',
    name: 'Gemma2 Q4K Fused F32A',
    activationDtype: 'f32',
    decode: {
      steps: [
        { op: 'q_proj', kernel: 'fused_matmul_q4k.wgsl' },
        { op: 'attention', kernel: 'attention_decode_f16.wgsl', entry: 'attention_decode' },
        { op: 'ffn_gate_up', kernel: 'fused_matmul_q4k.wgsl' },
        { op: 'ffn_down', kernel: 'matmul_dequant_f32a.wgsl' },
      ],
    },
    prefill: {
      steps: [
        { op: 'q_proj', kernel: 'fused_matmul_q4k.wgsl' },
        { op: 'attention', kernel: 'attention_prefill_f16.wgsl' },
        { op: 'ffn_gate_up', kernel: 'fused_matmul_q4k.wgsl' },
        { op: 'ffn_down', kernel: 'matmul_dequant_f32a.wgsl' },
      ],
    },
    postLayer: [
      { op: 'lm_head', kernel: 'matmul_f16.wgsl' },
    ],
  };

  const dequantPath = {
    id: 'gemma2-q4k-dequant-f32a-nosubgroups',
    name: 'Gemma2 Q4K Dequant F32A',
    activationDtype: 'f32',
    decode: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_dequant_f32a.wgsl' },
        { op: 'attention', kernel: 'attention_decode_f16.wgsl', entry: 'attention_decode' },
        { op: 'ffn_gate_up', kernel: 'matmul_dequant_f32a.wgsl' },
        { op: 'ffn_down', kernel: 'matmul_dequant_f32a.wgsl' },
      ],
    },
    prefill: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_dequant_f32a.wgsl' },
        { op: 'attention', kernel: 'attention_prefill_f16.wgsl' },
        { op: 'ffn_gate_up', kernel: 'matmul_dequant_f32a.wgsl' },
        { op: 'ffn_down', kernel: 'matmul_dequant_f32a.wgsl' },
      ],
    },
    postLayer: [
      { op: 'lm_head', kernel: 'matmul_f16.wgsl' },
    ],
  };

  const gemma3Path = {
    id: 'gemma3-f16-fused-f16a-online',
    name: 'Gemma3 F16 Fused F16A Online',
    activationDtype: 'f16',
    decode: {
      steps: [
        { op: 'q_proj', kernel: 'gemv_subgroup_vec4_f16a.wgsl' },
        { op: 'attention', kernel: 'attention_decode_online_f16.wgsl' },
        { op: 'ffn_gate_up', kernel: 'gemv_subgroup_vec4_f16a.wgsl' },
        { op: 'ffn_down', kernel: 'gemv_subgroup_vec4_f16a.wgsl' },
      ],
    },
    prefill: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_f16_tiled.wgsl' },
        { op: 'attention', kernel: 'attention_prefill_f16.wgsl' },
        { op: 'ffn_gate_up', kernel: 'matmul_f16_tiled.wgsl' },
        { op: 'ffn_down', kernel: 'matmul_f16_tiled.wgsl' },
      ],
    },
    postLayer: [
      { op: 'lm_head', kernel: 'matmul_f16.wgsl' },
    ],
  };

  const gemma3F32WeightPath = {
    id: 'gemma3-q4k-dequant-f32w-f32a-online',
    name: 'Gemma3 Q4K Dequant F32W F32A Online',
    activationDtype: 'f32',
    decode: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_f32.wgsl' },
        { op: 'attention', kernel: 'attention_decode_online_f16.wgsl' },
        { op: 'ffn_gate_up', kernel: 'matmul_f32.wgsl' },
        { op: 'ffn_down', kernel: 'matmul_f32.wgsl' },
      ],
    },
    prefill: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_f32.wgsl' },
        { op: 'attention', kernel: 'attention_prefill_f16.wgsl' },
        { op: 'ffn_gate_up', kernel: 'matmul_f32.wgsl' },
        { op: 'ffn_down', kernel: 'matmul_f32.wgsl' },
      ],
    },
    postLayer: [
      { op: 'lm_head', kernel: 'matmul_f32.wgsl' },
    ],
  };

  const streamingDecodePath = {
    id: 'streaming-decode-path',
    name: 'Streaming Decode Path',
    activationDtype: 'f32',
    decode: {
      steps: [
        { op: 'attention', kernel: 'attention_streaming.wgsl', entry: 'main' },
      ],
    },
    prefill: {
      steps: [
        { op: 'attention', kernel: 'attention_streaming.wgsl', entry: 'main' },
      ],
    },
    postLayer: [],
  };

  const smallDecodePath = {
    id: 'small-decode-path',
    name: 'Small Decode Path',
    activationDtype: 'f32',
    decode: {
      steps: [
        { op: 'attention', kernel: 'attention_small.wgsl', entry: 'main' },
      ],
    },
    prefill: {
      steps: [
        { op: 'attention', kernel: 'attention_small.wgsl', entry: 'main' },
      ],
    },
    postLayer: [],
  };

  const qwenLinearPath = {
    id: 'qwen-linear-prefill-q4',
    name: 'Qwen Linear Prefill Q4',
    activationDtype: 'f32',
    decode: {
      steps: [
        {
          op: 'q_proj',
          kernel: 'fused_matmul_q4_multicol_f16a.wgsl',
          entry: 'main_multicol_f16a',
          precision: { inputDtype: 'f16', outputDtype: 'f16' },
        },
        { op: 'o_proj', kernel: 'fused_matmul_q4.wgsl', entry: 'main_multicol' },
      ],
    },
    prefill: {
      steps: [
        { op: 'q_proj', kernel: 'fused_matmul_q4_batched.wgsl', entry: 'main' },
        { op: 'o_proj', kernel: 'fused_matmul_q4_batched.wgsl', entry: 'main' },
      ],
    },
    postLayer: [],
  };

  const qwenExplicitLinearPath = {
    id: 'qwen-explicit-linear-q4',
    name: 'Qwen Explicit Linear Q4',
    activationDtype: 'f32',
    decode: {
      steps: [
        {
          op: 'q_proj',
          kernel: 'matmul_gemv_subgroup.wgsl',
          entry: 'main_multicol',
        },
        {
          op: 'linear_qkv_proj',
          kernel: 'fused_matmul_q4.wgsl',
          entry: 'main_multicol',
          constants: { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4 },
          precision: { inputDtype: 'f32', outputDtype: 'f32' },
        },
        {
          op: 'linear_z_proj',
          kernel: 'fused_matmul_q4.wgsl',
          entry: 'main_multicol',
          precision: { inputDtype: 'f32', outputDtype: 'f32' },
        },
        {
          op: 'linear_a_proj',
          kernel: 'fused_matmul_q4_multicol_f16a.wgsl',
          entry: 'main_multicol_f16a',
          precision: { inputDtype: 'f16', outputDtype: 'f16' },
        },
        {
          op: 'linear_b_proj',
          kernel: 'fused_matmul_q4_multicol_f16a.wgsl',
          entry: 'main_multicol_f16a',
          precision: { inputDtype: 'f16', outputDtype: 'f16' },
        },
        {
          op: 'o_proj',
          kernel: 'matmul_gemv_subgroup.wgsl',
          entry: 'main_multicol',
        },
        {
          op: 'linear_out_proj',
          kernel: 'fused_matmul_q4.wgsl',
          entry: 'main_multicol',
        },
      ],
    },
    prefill: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' },
        { op: 'linear_qkv_proj', kernel: 'fused_matmul_q4_batched.wgsl', entry: 'main' },
        { op: 'linear_out_proj', kernel: 'fused_matmul_q4_batched.wgsl', entry: 'main' },
      ],
    },
    postLayer: [],
  };

  const gemma4FusedFfnPath = {
    id: 'gemma4-fused-ffn-inline',
    name: 'Gemma 4 Fused FFN Inline',
    activationDtype: 'f16',
    decode: {
      steps: [
        {
          op: 'ffn',
          kernel: 'gelu.wgsl',
          entry: 'main',
          precision: { inputDtype: 'f16', outputDtype: 'f16' },
        },
      ],
    },
    prefill: {
      steps: [
        {
          op: 'ffn',
          kernel: 'gelu.wgsl',
          entry: 'main',
          precision: { inputDtype: 'f16', outputDtype: 'f16' },
        },
      ],
    },
    postLayer: [],
  };

  assert.equal(getKernelPathActivationDtype({ activationDtype: 'f16' }), 'f16');
  assert.equal(getKernelPathActivationDtype({}), null);
  assert.equal(getKernelPathOutputDtype({ outputDtype: 'f32' }), 'f32');
  assert.equal(getKernelPathOutputDtype({}), null);
  assert.equal(getKernelPathKVDtype({ kvDtype: 'f16', activationDtype: 'f32' }), 'f16');
  assert.equal(getKernelPathKVDtype({ activationDtype: 'f32' }), 'f32');
  assert.equal(getKernelPathKVDtype(null), null);

  const overridePath = {
    id: 'override-test',
    name: 'Override test',
    activationDtype: 'f16',
    decode: {
      steps: [{ op: 'decode_only', kernel: 'decode_kernel.wgsl' }],
    },
    prefill: {
      steps: [{ op: 'prefill_only', kernel: 'prefill_kernel.wgsl' }],
    },
    layerOverrides: [
      {
        layers: [1],
        steps: [{ op: 'override_step', kernel: 'override_kernel.wgsl' }],
      },
      {
        layers: [2],
        decode: {
          steps: [{ op: 'decode_override', kernel: 'decode_override_kernel.wgsl' }],
        },
        prefill: {
          steps: [{ op: 'prefill_override', kernel: 'prefill_override_kernel.wgsl' }],
        },
      },
    ],
    postLayer: [
      { op: 'lm_head_prefill', kernel: 'matmul.wgsl', constants: { mode: 'prefill' } },
      { op: 'lm_head', kernel: 'matmul.wgsl', constants: { mode: 'decode' } },
    ],
  };
  assert.equal(getLayerSteps(overridePath, 1, 'decode')[0].op, 'override_step');
  assert.equal(getLayerSteps(overridePath, 1, 'prefill')[0].op, 'override_step');
  assert.equal(getLayerSteps(overridePath, 2, 'decode')[0].op, 'decode_override');
  assert.equal(getLayerSteps(overridePath, 2, 'prefill')[0].op, 'prefill_override');
  assert.equal(getLayerSteps(overridePath, 0, 'prefill')[0].op, 'prefill_only');
  assert.equal(getLayerSteps(overridePath, 0, 'decode')[0].op, 'decode_only');

  const validationErrors = validateKernelPath({
    id: '',
    name: '',
    activationDtype: null,
    decode: {
      steps: [{ op: '', kernel: '' }],
    },
    prefill: {
      steps: [{ op: null, kernel: null }],
    },
    preLayer: [{ op: null, kernel: null }],
    postLayer: [{ op: null, kernel: null }],
    sampling: [{ op: null, kernel: null }],
  });
  assert.ok(validationErrors.length >= 8);
  assert.ok(validationErrors.some((entry) => entry.includes('Missing path id')));
  assert.ok(validationErrors.some((entry) => entry.includes('missing kernel')));

  assert.deepEqual(
    getKernelPathMatmulConstants('lm_head', 'prefill', 0, overridePath),
    { mode: 'prefill' }
  );
  assert.deepEqual(
    getKernelPathMatmulConstants('lm_head', 'decode', 0, overridePath),
    { mode: 'decode' }
  );
  assert.equal(getKernelPathMatmulConstants('missing_role', 'decode', 0, overridePath), null);

  assert.equal(getKernelPathAttentionVariant('decode', 0, { decode: { steps: [] } }), null);
  assert.equal(getKernelPathAttentionVariant('decode', 0, streamingDecodePath), 'decode_streaming');
  assert.equal(getKernelPathAttentionVariant('prefill', 0, streamingDecodePath), 'prefill_streaming');
  assert.equal(getKernelPathAttentionVariant('decode', 0, smallDecodePath), 'decode_small');
  assert.equal(getKernelPathAttentionVariant('prefill', 0, smallDecodePath), 'prefill_small');
  assert.equal(getKernelPathMatmulVariant('missing_role', 'decode', 0, { decode: { steps: [] } }), null);
  assert.equal(
    getKernelPathMatmulVariant('linear_qkv_proj', 'prefill', 0, qwenLinearPath),
    getKernelPathMatmulVariant('q_proj', 'prefill', 0, qwenLinearPath)
  );
  assert.equal(
    getKernelPathMatmulVariant('linear_z_proj', 'prefill', 0, qwenLinearPath),
    getKernelPathMatmulVariant('q_proj', 'prefill', 0, qwenLinearPath)
  );
  assert.equal(
    getKernelPathMatmulVariant('linear_out_proj', 'decode', 0, qwenLinearPath),
    getKernelPathMatmulVariant('o_proj', 'decode', 0, qwenLinearPath)
  );
  assert.equal(
    getKernelPathMatmulPrecision('linear_a_proj', 'decode', 0, qwenLinearPath)?.outputDtype,
    'f16'
  );
  assert.equal(
    getKernelPathMatmulPrecision('linear_b_proj', 'decode', 0, qwenLinearPath)?.outputDtype,
    'f16'
  );
  assert.equal(
    getKernelPathMatmulPrecision('linear_qkv_proj', 'decode', 0, qwenLinearPath)?.outputDtype,
    'f16'
  );
  assert.equal(
    getKernelPathMatmulVariant('linear_qkv_proj', 'decode', 0, qwenExplicitLinearPath),
    'q4_fused_multicol'
  );
  assert.equal(
    getKernelPathMatmulVariant('linear_qkvz_proj', 'decode', 0, qwenExplicitLinearPath),
    'q4_fused_multicol'
  );
  assert.deepEqual(
    getKernelPathMatmulConstants('linear_qkvz_proj', 'decode', 0, qwenExplicitLinearPath),
    { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4 }
  );
  assert.equal(
    getKernelPathMatmulVariant('linear_z_proj', 'decode', 0, qwenExplicitLinearPath),
    'q4_fused_multicol'
  );
  assert.equal(
    getKernelPathMatmulVariant('linear_out_proj', 'decode', 0, qwenExplicitLinearPath),
    'q4_fused_multicol'
  );
  assert.equal(
    getKernelPathMatmulPrecision('linear_a_proj', 'decode', 0, qwenExplicitLinearPath)?.outputDtype,
    'f16'
  );
  assert.equal(
    getKernelPathMatmulPrecision('linear_b_proj', 'decode', 0, qwenExplicitLinearPath)?.outputDtype,
    'f16'
  );
  assert.equal(
    getKernelPathMatmulPrecision('ffn_down', 'decode', 0, gemma4FusedFfnPath)?.outputDtype,
    'f16'
  );
  assert.deepEqual(
    getKernelPathStepPrecision(
      'final_norm',
      'postLayer',
      'decode',
      0,
      {
        id: 'stable-logits-tail',
        name: 'Stable Logits Tail',
        activationDtype: 'f16',
        decode: { steps: [] },
        postLayer: [
          {
            op: 'final_norm',
            kernel: 'rmsnorm.wgsl',
            precision: { inputDtype: 'f32', outputDtype: 'f32' },
          },
        ],
      }
    ),
    { inputDtype: 'f32', outputDtype: 'f32' }
  );
  assert.equal(
    getKernelPathMatmulVariant('linear_qkv_proj', 'decode', 0, qwenLinearPath),
    'q4_fused_multicol_f16a'
  );

  const mutableActivePath = {
    id: 'mutable-active-path',
    name: 'Mutable active path',
    activationDtype: 'f16',
    decode: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_f16.wgsl', entry: 'main' },
      ],
    },
    postLayer: [],
  };
  setActiveKernelPath(mutableActivePath, 'runtime');
  assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 0), 'f16');
  mutableActivePath.decode.steps[0] = { op: 'q_proj', kernel: 'matmul_f32.wgsl', entry: 'main' };
  setActiveKernelPath(mutableActivePath, 'runtime');
  assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 0), 'f32');

  assert.equal(isKernelPathFusedQ4K(fusedPath), true);
  assert.equal(isKernelPathFusedQ4K(dequantPath), false);
  assert.equal(isKernelPathDequant(fusedPath), true);
  assert.equal(kernelPathRequiresF32MatmulWeights(gemma3Path), false);
  assert.equal(kernelPathRequiresF32MatmulWeights(gemma3F32WeightPath), true);
  assert.equal(kernelPathRequiresBF16Weights(gemma3Path), false);
  assert.equal(kernelPathRequiresBF16Weights({
    decode: {
      steps: [
        { op: 'q_proj', kernel: 'matmul_gemv_subgroup_bf16w.wgsl', entry: 'main_vec4' },
      ],
    },
  }), true);
  assert.equal(isKernelPathDequant({ decode: { steps: [{ kernel: 'attention.wgsl' }] } }), false);

  const stats = getKernelPathStats(gemma3Path);
  assert.ok(stats.decodeSteps > 0);
  assert.ok(stats.prefillSteps > 0);
  assert.ok(stats.uniqueKernels > 0);
  assert.equal(typeof stats.hasLayerOverrides, 'boolean');

  setActiveKernelPath(fusedPath, 'runtime', {
    mode: 'capability-aware',
    sourceScope: ['config', 'model'],
    onIncompatible: 'remap',
  });
  assert.equal(getActiveKernelPath(), fusedPath);
  assert.equal(getActiveKernelPathSource(), 'runtime');
  assert.equal(isKernelPathFusedQ4K(), true);
  assert.equal(isKernelPathDequant(), true);
  assert.deepEqual(
    getActiveKernelPathPolicy(),
    {
      mode: 'capability-aware',
      sourceScope: ['config', 'model'],
      allowSources: ['config', 'model'],
      onIncompatible: 'remap',
    }
  );

  assert.throws(
    () => setActiveKernelPath(fusedPath, 'runtime', {
      mode: 'capability-aware',
      sourceScope: ['runtime'],
      onIncompatible: 'remap',
    }),
    /does not accept legacy "runtime". Use "config"/
  );
  assert.throws(
    () => setActiveKernelPath(fusedPath, 'runtime', {
      mode: 'capability-aware',
      sourceScope: ['execution_v0'],
      onIncompatible: 'remap',
    }),
    /does not accept "execution-v0"/
  );
  assert.throws(
    () => setActiveKernelPath(null, 'runtime', ['not-a-policy']),
    /kernelPathPolicy must be an object/
  );

  assert.equal(getKernelPathStrict(), true);

  // Frozen shared RMSNorm spec caching + setActiveKernelPath invalidation + unfrozen constants safety.
  {
    const rmsPath = {
      id: 'rms-cache-test',
      name: 'RMSNorm cache test',
      activationDtype: 'f32',
      decode: {
        steps: [
          { op: 'input_norm', kernel: 'rmsnorm.wgsl', entry: 'main' },
          { op: 'q_proj', kernel: 'matmul_f16.wgsl', entry: 'main' },
          { op: 'attention', kernel: 'attention_decode_online_f16kv.wgsl', entry: 'main', precision: { kvDtype: 'f16' } },
        ],
      },
      prefill: {
        steps: [
          { op: 'input_norm', kernel: 'rmsnorm.wgsl', entry: 'main' },
          { op: 'q_proj', kernel: 'matmul_f16.wgsl', entry: 'main' },
          { op: 'attention', kernel: 'attention_head256_f16kv.wgsl', entry: 'main', precision: { kvDtype: 'f16' } },
        ],
      },
      postLayer: [
        { op: 'final_norm', kernel: 'rmsnorm.wgsl', entry: 'main', precision: { inputDtype: 'f32', outputDtype: 'f32' } },
      ],
    };
    setActiveKernelPath(rmsPath, 'config');
    const spec1 = getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 0, rmsPath);
    const spec2 = getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 5, rmsPath);
    assert.equal(Object.isFrozen(spec1), true, 'RMSNorm spec must be frozen');
    assert.equal(spec1, spec2, 'Frozen RMSNorm spec without overrides is shared across layers');
    assert.equal(spec1.variant, 'default');
    assert.equal(spec1.inputDtype, 'f32');
    assert.equal(spec1.constants, null);

    // Mutating step in place + setActiveKernelPath clears the RMSNorm spec cache.
    rmsPath.decode.steps[0] = {
      op: 'input_norm',
      kernel: 'rmsnorm.wgsl',
      entry: 'main_subgroup',
      precision: { inputDtype: 'f16' },
    };
    setActiveKernelPath(rmsPath, 'config');
    const specAfter = getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 0, rmsPath);
    assert.equal(specAfter.variant, 'subgroup');
    assert.equal(specAfter.inputDtype, 'f16');

    // Unfrozen step.constants is not cached stale even without setActiveKernelPath.
    const mutableConst = { WORKGROUP_SIZE: 64 };
    const unfrozenConstPath = {
      id: 'rms-unfrozen-const',
      name: 'RMSNorm unfrozen constants',
      activationDtype: 'f32',
      decode: {
        steps: [
          { op: 'input_norm', kernel: 'rmsnorm.wgsl', entry: 'main', constants: mutableConst },
        ],
      },
    };
    const u1 = getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 0, unfrozenConstPath);
    assert.equal(Object.isFrozen(u1), true);
    assert.equal(u1.constants.WORKGROUP_SIZE, 64);
    mutableConst.WORKGROUP_SIZE = 256;
    const u2 = getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 0, unfrozenConstPath);
    assert.notEqual(u1, u2);
    assert.equal(u2.constants.WORKGROUP_SIZE, 256);

    // Adding layerOverrides later is noticed immediately on all layers (and after setActiveKernelPath).
    assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 1, rmsPath), 'f16');
    assert.equal(getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 1, rmsPath).variant, 'subgroup');
    assert.equal(getKernelPathAttentionVariant('decode', 1, rmsPath), 'decode_online_f16kv');
    assert.deepEqual(getKernelPathAttentionPrecision('decode', 1, rmsPath), { kvDtype: 'f16' });

    rmsPath.layerOverrides = [
      {
        layers: [1],
        decode: {
          steps: [
            { op: 'input_norm', kernel: 'rmsnorm.wgsl', entry: 'main', precision: { inputDtype: 'f32' } },
            { op: 'q_proj', kernel: 'matmul_f32.wgsl', entry: 'main', precision: { outputDtype: 'f32' } },
            { op: 'attention', kernel: 'attention_small_f16kv.wgsl', entry: 'main', precision: { kvDtype: 'f32' } },
          ],
        },
      },
    ];
    assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 0, rmsPath), 'f16');
    assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 1, rmsPath), 'f32');
    assert.deepEqual(getKernelPathMatmulPrecision('q_proj', 'decode', 1, rmsPath), { outputDtype: 'f32' });
    assert.equal(getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 1, rmsPath).variant, 'default');
    assert.equal(getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 1, rmsPath).inputDtype, 'f32');

    setActiveKernelPath(rmsPath, 'config');
    assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 1, rmsPath), 'f32');
    assert.equal(getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 1, rmsPath).variant, 'default');
    assert.equal(getKernelPathAttentionVariant('decode', 1, rmsPath), 'decode_small_f16kv');
    assert.deepEqual(getKernelPathAttentionPrecision('decode', 1, rmsPath), { kvDtype: 'f32' });
  }

  // Non-negative integer guard and never caching RMSNorm errors.
  {
    const errPath = {
      id: 'rms-error-test',
      name: 'RMSNorm error test',
      activationDtype: 'f32',
      decode: {
        steps: [
          { op: 'dup_norm', kernel: 'rmsnorm.wgsl', entry: 'main' },
          { op: 'dup_norm', kernel: 'rmsnorm.wgsl', entry: 'main' },
          { op: 'q_proj', kernel: 'matmul_f16.wgsl', entry: 'main' },
        ],
      },
    };
    const missingDtypePath = {
      id: 'rms-missing-dtype',
      name: 'RMSNorm missing dtype',
      decode: {
        steps: [
          { op: 'input_norm', kernel: 'rmsnorm.wgsl', entry: 'main' },
        ],
      },
    };
    for (let attempt = 0; attempt < 3; attempt += 1) {
      assert.throws(
        () => getKernelPathRMSNormSpec('dup_norm', 'layer', 'decode', 0, errPath),
        /requires exactly one declared step/
      );
      assert.throws(
        () => getKernelPathRMSNormSpec('absent_norm', 'layer', 'decode', 0, errPath),
        /requires exactly one declared step/
      );
      assert.throws(
        () => getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 0, missingDtypePath),
        /requires an explicit activation dtype/
      );
      assert.throws(
        () => getKernelPathRMSNormSpec('dup_norm', 'layer', 'decode', -1, errPath),
        /requires an explicit role, section, phase and layer index/
      );
      assert.throws(
        () => getKernelPathRMSNormSpec('dup_norm', 'layer', 'decode', 1.5, errPath),
        /requires an explicit role, section, phase and layer index/
      );
    }
    // Non-integer / negative layerIndex takes the fallback path safely without polluting fast arrays.
    for (const badIdx of [-1, 1.5, Number.NaN, '0']) {
      assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', badIdx, errPath), 'f16');
      assert.equal(getKernelPathMatmulPrecision('q_proj', 'decode', badIdx, errPath), null);
      assert.equal(getKernelPathMatmulConstants('q_proj', 'decode', badIdx, errPath), null);
      assert.equal(getKernelPathAttentionVariant('decode', badIdx, errPath), null);
      assert.equal(getKernelPathAttentionPrecision('decode', badIdx, errPath), null);
      assert.ok(Array.isArray(getLayerSteps(errPath, badIdx, 'decode')));
    }
  }

  // One-entry MRU fast path must notice alternating kernel registries.
  {
    const baseStep = {
      wgsl: 'test_alt_matmul.wgsl',
      entryPoint: 'main',
      workgroup: [64, 1, 1],
      requires: [],
      bindings: [],
      uniforms: null,
    };
    const baseRms = {
      wgsl: 'test_alt_rmsnorm.wgsl',
      entryPoint: 'main',
      workgroup: [64, 1, 1],
      requires: [],
      bindings: [],
      uniforms: null,
    };
    const regA = createKernelRegistry({
      extensions: {
        matmul: { variants: { alt_matmul_a: baseStep } },
        rmsnorm: { variants: { alt_rms_a: baseRms } },
      },
    });
    const regB = createKernelRegistry({
      extensions: {
        matmul: { variants: { alt_matmul_b: baseStep } },
        rmsnorm: { variants: { alt_rms_b: baseRms } },
      },
    });
    const sharedPath = Object.freeze({
      id: 'alt-registry-path',
      name: 'Alternating registry path',
      activationDtype: 'f32',
      decode: Object.freeze({
        steps: Object.freeze([
          Object.freeze({ op: 'q_proj', kernel: 'test_alt_matmul.wgsl', entry: 'main' }),
          Object.freeze({ op: 'input_norm', kernel: 'test_alt_rmsnorm.wgsl', entry: 'main' }),
        ]),
      }),
    });

    for (let round = 0; round < 3; round += 1) {
      const leaveA = enterKernelRegistry(regA);
      try {
        assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 0, sharedPath), 'alt_matmul_a');
        assert.equal(getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 0, sharedPath).variant, 'alt_rms_a');
      } finally {
        leaveA();
      }
      const leaveB = enterKernelRegistry(regB);
      try {
        assert.equal(getKernelPathMatmulVariant('q_proj', 'decode', 0, sharedPath), 'alt_matmul_b');
        assert.equal(getKernelPathRMSNormSpec('input_norm', 'layer', 'decode', 0, sharedPath).variant, 'alt_rms_b');
      } finally {
        leaveB();
      }
    }
  }
} finally {
  setActiveKernelPath(originalPath, originalSource, originalPolicy);
}

console.log('kernel-path-loader-contract.test: ok');
