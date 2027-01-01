import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

globalThis.GPUBufferUsage ??= {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
};

globalThis.GPUShaderStage ??= {
  COMPUTE: 0x2,
};

const { compileExecutionV1 } = await import('../../src/inference/pipelines/text/execution/execution-v1.js');
const {
  getKernelPathMatmulPrecision,
  getKernelPathMatmulVariant,
} = await import('../../src/config/kernel-path-loader.js');
const { setDevice } = await import('../../src/gpu/device.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');
const { getKernelConfig } = await import('../../src/gpu/kernels/kernel-configs.js');
const { clearPipelineCaches } = await import('../../src/gpu/kernels/pipeline-cache.js');
const { clearShaderCaches } = await import('../../src/gpu/kernels/shader-cache.js');
const { selectRuleValue: selectKernelRuleValue } = await import('../../src/gpu/kernels/rule-registry.js');
const { destroyBufferPool, getBufferPool, releaseBuffer } = await import('../../src/memory/buffer-pool.js');
const { selectRuleValue } = await import('../../src/rules/rule-registry.js');
const { setTrace } = await import('../../src/debug/index.js');
const {
  canFuseSplitPrefillF16GateUpPath,
  resolveDenseGateUpExecutionDecision,
  resolveGateUpPathDecision,
  resolveGateUpPathMode,
  runDenseFFNGPU,
  runDenseFFNWithFusedPostNormGPU,
} = await import('../../src/inference/pipelines/text/ffn/dense.js');

const QWEN38_AF32_CONFIG_PATH = 'src/config/conversion/qwen3/qwen-3-8-27b-text-q4k-ef16-af32.json';
const QWEN36_EAF16_CONFIG_PATH = 'src/config/conversion/qwen3/qwen-3-6-27b-q4k-eaf16.json';
const QWEN38_MANIFEST_PATH = 'models/local/qwen3-8-27b-text-q4k-ehaf16/manifest.json';
const QWEN36_MANIFEST_PATH = 'models/local/qwen-3-6-27b-q4k-eaf16/manifest.json';

const qwen38Config = JSON.parse(
  fs.readFileSync(
    new URL('../../src/config/conversion/qwen3/qwen-3-8-27b-text-q4k-ef16-af32.json', import.meta.url),
    'utf8'
  )
);
const qwen36Config = JSON.parse(
  fs.readFileSync(
    new URL('../../src/config/conversion/qwen3/qwen-3-6-27b-q4k-eaf16.json', import.meta.url),
    'utf8'
  )
);
// Qwen 3.8 27B / Qwen 3.6 27B architecture hiddenSize (5120) lives in the model manifests.
const qwen38Manifest = JSON.parse(
  fs.readFileSync(
    new URL('../../models/local/qwen3-8-27b-text-q4k-ehaf16/manifest.json', import.meta.url),
    'utf8'
  )
);
const qwen36Manifest = JSON.parse(
  fs.readFileSync(
    new URL('../../models/local/qwen-3-6-27b-q4k-eaf16/manifest.json', import.meta.url),
    'utf8'
  )
);

const capabilities = {
  hasSubgroups: true,
  hasF16: true,
  maxWorkgroupStorageSize: 32768,
};

const kernelPathPolicy = {
  mode: 'capability-aware',
  sourceScope: ['model', 'manifest', 'config'],
  allowSources: ['model', 'manifest', 'config'],
  onIncompatible: 'remap',
};

const platforms = [
  { label: 'Apple Metal', platform: { id: 'metal', vendor: 'apple', architecture: 'metal-3' } },
  { label: 'AMD Vulkan', platform: { id: 'vulkan', vendor: 'amd', architecture: 'rdna3' } },
];

function compileConfigGraph(conversionConfig, platform) {
  return compileExecutionV1({
    manifestInference: {
      schema: 'doppler.execution/v1',
      session: conversionConfig.session,
      layerPattern: conversionConfig.inference.layerPattern,
      execution: conversionConfig.execution,
    },
    modelId: conversionConfig.output.modelBaseId,
    numLayers: conversionConfig.inference.layerPattern.layerTypes.length,
    runtimeSession: conversionConfig.session,
    kernelPathPolicy,
    capabilities,
    platform,
  });
}

function evaluateUseFusedGateUpRule({
  weightDtype,
  activationDtype,
  batchSize,
  hiddenSizeAligned32 = true,
  useDoubleWideMlp = false,
}) {
  return selectRuleValue('inference', 'ffn', 'useFusedGateUp', {
    hasGate: true,
    hasUp: true,
    hasDown: true,
    hasFusedWeights: false,
    inputIsSupported: true,
    hasLoRA: false,
    dtypeMatches: true,
    dtypeSupported: true,
    weightDtype,
    hasQ4KMaterialization: false,
    activationDtype,
    f16BatchSupported: true,
    useLargeBatchF16F32FusedGateUp: false,
    batchSize,
    hiddenSizeAligned32,
    useDoubleWideMlp,
  });
}

function evaluateProductionGateUpDecision({
  kernelPath,
  phase,
  layerIdx,
  numTokens,
  weightDtype,
  activationDtype,
  hiddenSizeAligned32 = true,
  useDoubleWideMlp = false,
  requiresRotationActivation = false,
}) {
  return resolveDenseGateUpExecutionDecision({
    kernelPath,
    phase,
    layerIdx,
    numTokens,
    hasGate: true,
    hasUp: true,
    hasDown: true,
    hasFusedWeights: false,
    inputIsSupported: true,
    hasLoRA: false,
    gateDtype: weightDtype,
    upDtype: weightDtype,
    dtypeMatches: true,
    dtypeSupported: true,
    hasQ4KMaterialization: false,
    activationDtype,
    f16BatchSupported: true,
    useLargeBatchF16F32FusedGateUp: false,
    hiddenSizeAligned32,
    useDoubleWideMlp,
    requiresRotationActivation,
  });
}

// =============================================================================
// 1. Primary Q4K/f32 graph contract:
//    src/config/conversion/qwen3/qwen-3-8-27b-text-q4k-ef16-af32.json
//
//    Single-row decode (M=1) and single-row prefill (M=1) stay on the implicit
//    fused Q4K gate/up kernel (fused_ffn/q4k). Multi-row prefill (M=2, 4, 5, 8)
//    with a row-column-tile variant having tileM > 1 (q4_fused_widetile,
//    tileM=4) splits to the declared tiled gate/up projections plus silu
//    instead of taking the one-row-per-workgroup fused kernel.
// =============================================================================
let compiledQwen38MetalKernelPath = null;
{
  const weightDtype = qwen38Config.quantization.weights;
  const activationDtype = qwen38Config.session.compute.defaults.activationDtype;
  const useDoubleWideMlp = qwen38Config.inference.ffn.useDoubleWideMlp;
  const qwen38HiddenSize = qwen38Manifest.architecture.hiddenSize;
  const hiddenSizeAligned32 = qwen38HiddenSize % 32 === 0;
  const unalignedHiddenSize32 = (qwen38HiddenSize + 16) % 32 === 0;

  assert.equal(
    qwen38HiddenSize,
    5120,
    `${QWEN38_MANIFEST_PATH}: expected architecture.hiddenSize === 5120`
  );
  assert.equal(
    weightDtype,
    'q4k',
    `${QWEN38_AF32_CONFIG_PATH}: expected quantization.weights === 'q4k'`
  );
  assert.equal(
    activationDtype,
    'f32',
    `${QWEN38_AF32_CONFIG_PATH}: expected session.compute.defaults.activationDtype === 'f32'`
  );
  assert.equal(
    useDoubleWideMlp,
    false,
    `${QWEN38_AF32_CONFIG_PATH}: expected inference.ffn.useDoubleWideMlp === false`
  );
  assert.equal(hiddenSizeAligned32, true);
  assert.equal(unalignedHiddenSize32, false);

  // Explicit M=4 vs M=5 rule boundary and hiddenSizeAligned32 / useDoubleWideMlp rule gates for Q4K/f32.
  assert.equal(
    evaluateUseFusedGateUpRule({
      weightDtype,
      activationDtype,
      batchSize: 4,
      hiddenSizeAligned32,
      useDoubleWideMlp,
    }),
    true,
    `${QWEN38_AF32_CONFIG_PATH}: raw useFusedGateUp rule remains true at batchSize=4`
  );
  assert.equal(
    evaluateUseFusedGateUpRule({
      weightDtype,
      activationDtype,
      batchSize: 5,
      hiddenSizeAligned32,
      useDoubleWideMlp,
    }),
    false,
    `${QWEN38_AF32_CONFIG_PATH}: raw useFusedGateUp rule returns false at batchSize=5`
  );
  assert.equal(
    evaluateUseFusedGateUpRule({
      weightDtype,
      activationDtype,
      batchSize: 4,
      hiddenSizeAligned32: unalignedHiddenSize32,
      useDoubleWideMlp,
    }),
    false,
    `${QWEN38_AF32_CONFIG_PATH}: hiddenSizeAligned32=false must disable fused Q4K gate/up`
  );
  assert.equal(
    evaluateUseFusedGateUpRule({
      weightDtype,
      activationDtype,
      batchSize: 4,
      hiddenSizeAligned32,
      useDoubleWideMlp: true,
    }),
    false,
    `${QWEN38_AF32_CONFIG_PATH}: useDoubleWideMlp=true must disable fused Q4K gate/up`
  );

  // Registry metadata on q4_fused_widetile (row-column-tile, tileM: 4, no separateGateUp).
  const wideTileMeta = getKernelConfig('matmul', 'q4_fused_widetile').variantMetadata;
  assert.equal(wideTileMeta?.dispatchGeometry, 'row-column-tile');
  assert.equal(wideTileMeta?.tileM, 4);
  assert.equal(wideTileMeta?.colsPerWg, 256);
  assert.notEqual(wideTileMeta?.separateGateUp, true);

  const fusedBatchedConfig = getKernelConfig('fused_ffn', 'q4k_batched');
  assert.equal(fusedBatchedConfig.shaderFile, 'fused_ffn_q4k.wgsl');
  assert.equal(fusedBatchedConfig.entryPoint, 'main_batched');

  const matrixCases = [
    {
      phase: 'decode',
      batchSize: 1,
      expectMode: 'implicit',
      expectReason: 'implicit-rule-selection',
      expectRule: true,
      expectFused: true,
      expectFusedVariant: 'q4k',
    },
    {
      phase: 'prefill',
      batchSize: 1,
      expectMode: 'implicit',
      expectReason: 'implicit-rule-selection',
      expectRule: true,
      expectFused: true,
      expectFusedVariant: 'q4k',
    },
    {
      phase: 'prefill',
      batchSize: 2,
      expectMode: 'split',
      expectReason: 'multirow-tiled-prefill-variant',
      expectRule: true,
      expectFused: false,
      expectFusedVariant: null,
    },
    {
      phase: 'prefill',
      batchSize: 4,
      expectMode: 'split',
      expectReason: 'multirow-tiled-prefill-variant',
      expectRule: true,
      expectFused: false,
      expectFusedVariant: null,
    },
    {
      phase: 'prefill',
      batchSize: 5,
      expectMode: 'split',
      expectReason: 'multirow-tiled-prefill-variant',
      expectRule: false,
      expectFused: false,
      expectFusedVariant: null,
    },
    {
      phase: 'prefill',
      batchSize: 8,
      expectMode: 'split',
      expectReason: 'multirow-tiled-prefill-variant',
      expectRule: false,
      expectFused: false,
      expectFusedVariant: null,
    },
  ];

  for (const { label, platform } of platforms) {
    const compiled = compileConfigGraph(qwen38Config, platform);
    assert.deepEqual(
      compiled.appliedTransforms,
      [],
      `${QWEN38_AF32_CONFIG_PATH} (${label}): zero capability transforms should be applied`
    );

    const kernelPath = compiled.runtimeInferencePatch.kernelPath;
    assert.ok(kernelPath, `${QWEN38_AF32_CONFIG_PATH} (${label}): compiled graph must emit a kernelPath`);
    if (platform.id === 'metal') {
      compiledQwen38MetalKernelPath = kernelPath;
    }

    assert.equal(
      getKernelPathMatmulVariant('ffn_gate', 'decode', 0, kernelPath),
      'q4_fused_gemv',
      `${label}: decode ffn_gate should resolve to q4_fused_gemv`
    );
    assert.equal(
      getKernelPathMatmulVariant('ffn_up', 'decode', 0, kernelPath),
      'q4_fused_gemv',
      `${label}: decode ffn_up should resolve to q4_fused_gemv`
    );
    assert.equal(
      getKernelPathMatmulVariant('ffn_gate', 'prefill', 0, kernelPath),
      'q4_fused_widetile',
      `${label}: prefill ffn_gate should resolve to q4_fused_widetile`
    );
    assert.equal(
      getKernelPathMatmulVariant('ffn_up', 'prefill', 0, kernelPath),
      'q4_fused_widetile',
      `${label}: prefill ffn_up should resolve to q4_fused_widetile`
    );

    // Omitted numTokens preserves legacy implicit mode on prefill.
    assert.deepEqual(
      resolveGateUpPathDecision({ kernelPath, phase: 'prefill', layerIdx: 0 }),
      { mode: 'implicit', reason: 'implicit-rule-selection' },
      `${label}: omitted numTokens on prefill must preserve legacy implicit mode`
    );
    assert.equal(
      resolveGateUpPathMode({ kernelPath, phase: 'prefill', layerIdx: 0 }),
      'implicit'
    );
    assert.equal(
      canFuseSplitPrefillF16GateUpPath({
        kernelPath,
        phase: 'prefill',
        layerIdx: 0,
        gateDtype: weightDtype,
        upDtype: weightDtype,
      }),
      false,
      `${label}: split prefill f16 fusion guard must reject Q4K gate/up weights`
    );

    // requiresRotationActivation forces split even on decode M=1.
    const rotationDecision = evaluateProductionGateUpDecision({
      kernelPath,
      phase: 'decode',
      layerIdx: 0,
      numTokens: 1,
      weightDtype,
      activationDtype,
      hiddenSizeAligned32,
      useDoubleWideMlp,
      requiresRotationActivation: true,
    });
    assert.equal(rotationDecision.gateUpPathMode, 'implicit');
    assert.equal(rotationDecision.useFusedGateUpByRule, true);
    assert.equal(rotationDecision.useFusedGateUp, false);

    for (const testCase of matrixCases) {
      const pathDecision = resolveGateUpPathDecision({
        kernelPath,
        phase: testCase.phase,
        layerIdx: 0,
        numTokens: testCase.batchSize,
      });
      assert.deepEqual(
        pathDecision,
        { mode: testCase.expectMode, reason: testCase.expectReason },
        `${label} ${testCase.phase} M=${testCase.batchSize}: resolveGateUpPathDecision mismatch`
      );
      assert.equal(
        resolveGateUpPathMode({
          kernelPath,
          phase: testCase.phase,
          layerIdx: 0,
          numTokens: testCase.batchSize,
        }),
        testCase.expectMode
      );

      const decision = evaluateProductionGateUpDecision({
        kernelPath,
        phase: testCase.phase,
        layerIdx: 0,
        numTokens: testCase.batchSize,
        weightDtype,
        activationDtype,
        hiddenSizeAligned32,
        useDoubleWideMlp,
      });

      assert.equal(decision.gateUpPathMode, testCase.expectMode);
      assert.equal(decision.gateUpPathReason, testCase.expectReason);
      assert.equal(decision.splitPrefillF16FusionAllowed, false);
      assert.equal(
        decision.useFusedGateUpByRule,
        testCase.expectRule,
        `${label} ${testCase.phase} M=${testCase.batchSize}: useFusedGateUp rule mismatch`
      );
      assert.equal(
        decision.useFusedGateUp,
        testCase.expectFused,
        `${label} ${testCase.phase} M=${testCase.batchSize}: production gate/up execution decision mismatch`
      );

      if (decision.useFusedGateUp) {
        const selectedFusedVariant = selectKernelRuleValue('fusedFfn', 'variant', {
          isQ4K: true,
          fusedAllowed: true,
          hiddenSubblockAligned: true,
          batchSize: testCase.batchSize,
          weightDtype,
          useMultiOutput: false,
          hasF16: true,
          useF16Input: false,
        });
        assert.equal(
          selectedFusedVariant,
          testCase.expectFusedVariant,
          `${label} ${testCase.phase} M=${testCase.batchSize}: fused_ffn variant mismatch`
        );
      } else {
        assert.equal(
          getKernelPathMatmulVariant('ffn_gate', testCase.phase, 0, kernelPath),
          'q4_fused_widetile'
        );
        assert.equal(
          getKernelPathMatmulVariant('ffn_up', testCase.phase, 0, kernelPath),
          'q4_fused_widetile'
        );
      }
    }
  }
}

// =============================================================================
// 2. f16-activation Q4K comparison:
//    src/config/conversion/qwen3/qwen-3-6-27b-q4k-eaf16.json
// =============================================================================
{
  const weightDtype = qwen36Config.quantization.weights;
  const activationDtype = qwen36Config.session.compute.defaults.activationDtype;
  const useDoubleWideMlp = qwen36Config.inference.ffn.useDoubleWideMlp;
  const qwen36HiddenSize = qwen36Manifest.architecture.hiddenSize;
  const hiddenSizeAligned32 = qwen36HiddenSize % 32 === 0;

  assert.equal(
    qwen36HiddenSize,
    5120,
    `${QWEN36_MANIFEST_PATH}: expected architecture.hiddenSize === 5120`
  );
  assert.equal(
    weightDtype,
    'q4k',
    `${QWEN36_EAF16_CONFIG_PATH}: expected quantization.weights === 'q4k'`
  );
  assert.equal(
    activationDtype,
    'f16',
    `${QWEN36_EAF16_CONFIG_PATH}: expected session.compute.defaults.activationDtype === 'f16'`
  );
  assert.equal(
    useDoubleWideMlp,
    false,
    `${QWEN36_EAF16_CONFIG_PATH}: expected inference.ffn.useDoubleWideMlp === false`
  );
  assert.equal(hiddenSizeAligned32, true);
  assert.equal(
    evaluateUseFusedGateUpRule({
      weightDtype,
      activationDtype,
      batchSize: 4,
      hiddenSizeAligned32: false,
      useDoubleWideMlp,
    }),
    false,
    `${QWEN36_EAF16_CONFIG_PATH}: hiddenSizeAligned32=false must disable raw fused Q4K/f16 rule`
  );
  assert.equal(
    evaluateUseFusedGateUpRule({
      weightDtype,
      activationDtype,
      batchSize: 4,
      hiddenSizeAligned32: true,
      useDoubleWideMlp: true,
    }),
    false,
    `${QWEN36_EAF16_CONFIG_PATH}: useDoubleWideMlp=true must disable raw fused Q4K/f16 rule`
  );

  for (const { label, platform } of platforms) {
    const compiled = compileConfigGraph(qwen36Config, platform);
    assert.deepEqual(
      compiled.appliedTransforms,
      ['useQwen36F16Activations'],
      `${QWEN36_EAF16_CONFIG_PATH} (${label}): expected useQwen36F16Activations transform`
    );

    const kernelPath = compiled.runtimeInferencePatch.kernelPath;
    assert.equal(
      getKernelPathMatmulVariant('ffn_gate', 'prefill', 0, kernelPath),
      'q4_fused_widetile_f16a'
    );
    assert.equal(
      getKernelPathMatmulVariant('ffn_up', 'prefill', 0, kernelPath),
      'q4_fused_widetile_f16a'
    );
    assert.deepEqual(
      getKernelPathMatmulPrecision('ffn_gate', 'prefill', 0, kernelPath),
      { inputDtype: 'f16', outputDtype: 'f16' }
    );
    assert.deepEqual(
      getKernelPathMatmulPrecision('ffn_up', 'prefill', 0, kernelPath),
      { inputDtype: 'f16', outputDtype: 'f16' }
    );

    for (const batchSize of [1, 2, 4, 5, 8]) {
      const decision = evaluateProductionGateUpDecision({
        kernelPath,
        phase: 'prefill',
        layerIdx: 0,
        numTokens: batchSize,
        weightDtype,
        activationDtype,
        hiddenSizeAligned32,
        useDoubleWideMlp,
      });

      assert.equal(
        decision.gateUpPathMode,
        'split',
        `${QWEN36_EAF16_CONFIG_PATH} (${label}) M=${batchSize}: explicit f16 precision must select split mode`
      );
      assert.equal(
        decision.gateUpPathReason,
        'explicit-step-precision',
        `${QWEN36_EAF16_CONFIG_PATH} (${label}) M=${batchSize}: expected explicit-step-precision reason`
      );
      assert.equal(decision.splitPrefillF16FusionAllowed, false);
      assert.equal(decision.useFusedGateUpByRule, batchSize <= 4);
      assert.equal(
        decision.useFusedGateUp,
        false,
        `${QWEN36_EAF16_CONFIG_PATH} (${label}) M=${batchSize}: effective decision must stay non-fused`
      );
    }
  }
}

// =============================================================================
// 3. All resolveGateUpPathDecision branches:
//    missing-context, explicit-fused-variant, non-q4k-prefill-steps,
//    variant-separate-gate-up, multirow-tiled-prefill-variant, implicit-rule-selection
// =============================================================================
{
  assert.deepEqual(
    resolveGateUpPathDecision({ kernelPath: null, phase: 'prefill', layerIdx: 0, numTokens: 4 }),
    { mode: 'implicit', reason: 'missing-context' }
  );
  assert.deepEqual(
    resolveGateUpPathDecision({ kernelPath: compiledQwen38MetalKernelPath, phase: null, layerIdx: 0, numTokens: 4 }),
    { mode: 'implicit', reason: 'missing-context' }
  );

  // Explicit ffn_gate_up step stays fused even at M > 1.
  const explicitFusedKernelPath = {
    id: 'q4k-explicit-fused-gate-up',
    decode: { steps: [] },
    prefill: {
      steps: [
        { op: 'ffn_gate_up', kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main' },
      ],
    },
  };
  assert.deepEqual(
    resolveGateUpPathDecision({
      kernelPath: explicitFusedKernelPath,
      phase: 'prefill',
      layerIdx: 0,
      numTokens: 4,
    }),
    { mode: 'fused', reason: 'explicit-fused-variant' },
    'explicit ffn_gate_up step must resolve to explicit-fused-variant even at M > 1'
  );

  // Non-Q4K prefill steps resolve to non-q4k-prefill-steps.
  const nonQ4KPrefillPath = {
    id: 'f16-prefill-split-steps',
    decode: { steps: [] },
    prefill: {
      steps: [
        { op: 'gate_proj', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' },
        { op: 'up_proj', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' },
      ],
    },
  };
  assert.deepEqual(
    resolveGateUpPathDecision({
      kernelPath: nonQ4KPrefillPath,
      phase: 'prefill',
      layerIdx: 0,
      numTokens: 4,
    }),
    { mode: 'split', reason: 'non-q4k-prefill-steps' }
  );

  // separateGateUp: true variant resolves to variant-separate-gate-up.
  const f16ProductsConfig = getKernelConfig('matmul', 'q4_fused_gemv_f16_products');
  assert.equal(f16ProductsConfig.shaderFile, 'fused_matmul_q4_gemv_f16_products.wgsl');
  assert.equal(f16ProductsConfig.entryPoint, 'main');
  assert.equal(f16ProductsConfig.variantMetadata?.separateGateUp, true);

  const separateGateUpKernelPath = {
    id: 'q4k-separate-gate-up-metadata-contract',
    decode: {
      steps: [
        { op: 'gate_proj', kernel: 'fused_matmul_q4_gemv_f16_products.wgsl', entry: 'main' },
        { op: 'up_proj', kernel: 'fused_matmul_q4_gemv_f16_products.wgsl', entry: 'main' },
      ],
    },
    prefill: {
      steps: [
        { op: 'gate_proj', kernel: 'fused_matmul_q4_gemv_f16_products.wgsl', entry: 'main' },
        { op: 'up_proj', kernel: 'fused_matmul_q4_gemv_f16_products.wgsl', entry: 'main' },
      ],
    },
  };
  assert.deepEqual(
    resolveGateUpPathDecision({
      kernelPath: separateGateUpKernelPath,
      phase: 'decode',
      layerIdx: 0,
      numTokens: 1,
    }),
    { mode: 'split', reason: 'variant-separate-gate-up' }
  );
  assert.deepEqual(
    resolveGateUpPathDecision({
      kernelPath: separateGateUpKernelPath,
      phase: 'prefill',
      layerIdx: 0,
      numTokens: 4,
    }),
    { mode: 'split', reason: 'variant-separate-gate-up' }
  );

  // Multi-row tiled prefill variant vs M=1 and omitted numTokens.
  const wideTileOnlyKernelPath = {
    id: 'q4k-widetile-prefill-contract',
    decode: { steps: [] },
    prefill: {
      steps: [
        { op: 'gate_proj', kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main' },
        { op: 'up_proj', kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main' },
      ],
    },
  };
  assert.deepEqual(
    resolveGateUpPathDecision({
      kernelPath: wideTileOnlyKernelPath,
      phase: 'prefill',
      layerIdx: 0,
      numTokens: 4,
    }),
    { mode: 'split', reason: 'multirow-tiled-prefill-variant' }
  );
  assert.deepEqual(
    resolveGateUpPathDecision({
      kernelPath: wideTileOnlyKernelPath,
      phase: 'prefill',
      layerIdx: 0,
      numTokens: 1,
    }),
    { mode: 'implicit', reason: 'implicit-rule-selection' }
  );
  assert.deepEqual(
    resolveGateUpPathDecision({
      kernelPath: wideTileOnlyKernelPath,
      phase: 'prefill',
      layerIdx: 0,
    }),
    { mode: 'implicit', reason: 'implicit-rule-selection' }
  );
}

// =============================================================================
// 4. Caller-drop regression test (zero-GPU mock device):
//    Executes BOTH runDenseFFNGPU (dense.js) and runDenseFFNWithFusedPostNormGPU
//    (dense-executor.js) at prefill M=4 and decode M=1 on the compiled Qwen 3.8
//    27B Q4K graph. Fails loudly if either caller stops forwarding numTokens.
// =============================================================================
class FakeBuffer {
  constructor({ label = '', size, usage }) {
    this.label = label;
    this.size = size;
    this.usage = usage;
    this.destroyed = false;
  }

  destroy() {
    this.destroyed = true;
  }
}

function createMockDevice() {
  const dispatchedPipelines = [];
  return {
    dispatchedPipelines,
    lost: new Promise(() => {}),
    features: new Set(['shader-f16', 'subgroups']),
    limits: {
      maxStorageBufferBindingSize: 1 << 24,
      maxBufferSize: 1 << 24,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 1,
      maxComputeWorkgroupSizeZ: 1,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 32768,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: {
      submit() {},
      writeBuffer() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    createBuffer({ label = '', size, usage }) {
      return new FakeBuffer({ label, size, usage });
    },
    createBindGroupLayout(descriptor) {
      return { ...descriptor };
    },
    createPipelineLayout(descriptor) {
      return { ...descriptor };
    },
    createShaderModule(descriptor) {
      return {
        ...descriptor,
        async getCompilationInfo() {
          return { messages: [] };
        },
      };
    },
    async createComputePipelineAsync(descriptor) {
      return {
        label: descriptor.label ?? '',
        getBindGroupLayout() {
          return {};
        },
      };
    },
    createBindGroup(descriptor) {
      return descriptor;
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer() {},
        beginComputePass() {
          return {
            setPipeline(pipeline) {
              dispatchedPipelines.push(pipeline?.label ?? '');
            },
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
    destroy() {},
  };
}

const ORIGINAL_GPU_BUFFER = globalThis.GPUBuffer;
const ORIGINAL_CONSOLE_LOG = console.log;
const ORIGINAL_CONSOLE_DEBUG = console.debug;
globalThis.GPUBuffer = FakeBuffer;

function resetMockRuntime(device = null) {
  destroyBufferPool();
  clearPipelineCaches();
  clearShaderCaches();
  setDevice(device, device ? {
    platformConfig: null,
    capabilities: { hasSubgroups: true, hasF16: true, maxWorkgroupStorageSize: 32768 },
  } : { platformConfig: null });
  if (device) {
    getBufferPool().configure({ enablePooling: false });
  }
}

async function runWithCapturedTrace(fn) {
  const lines = [];
  const capture = (...args) => {
    lines.push(args.map((arg) => String(arg)).join(' '));
  };
  console.log = capture;
  console.debug = capture;
  setTrace(['ffn'], { layers: [0] });
  try {
    const result = await fn();
    return { result, lines };
  } finally {
    setTrace(false);
    console.log = ORIGINAL_CONSOLE_LOG;
    console.debug = ORIGINAL_CONSOLE_DEBUG;
  }
}

function makeMockFfnFixtures(numTokens, { downDtype = 'q4k' } = {}) {
  const hiddenSize = 256;
  const intermediateSize = 256;
  // Q4_K block size is 256 elements = 144 bytes per block.
  const q4kBytes = intermediateSize * 144;
  const downBytes = downDtype === 'q4k' ? q4kBytes : hiddenSize * intermediateSize * 4;
  const inputTensor = createTensor(
    new FakeBuffer({ label: 'ffn_input', size: numTokens * hiddenSize * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [numTokens, hiddenSize],
    'ffn_input'
  );
  const residualTensor = createTensor(
    new FakeBuffer({ label: 'ffn_residual', size: numTokens * hiddenSize * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [numTokens, hiddenSize],
    'ffn_residual'
  );
  const layerWeights = {
    gate: createWeightBuffer(
      new FakeBuffer({ label: 'gate_q4k', size: q4kBytes, usage: GPUBufferUsage.STORAGE }),
      'q4k',
      'row',
      [intermediateSize, hiddenSize],
      'gate_q4k'
    ),
    up: createWeightBuffer(
      new FakeBuffer({ label: 'up_q4k', size: q4kBytes, usage: GPUBufferUsage.STORAGE }),
      'q4k',
      'row',
      [intermediateSize, hiddenSize],
      'up_q4k'
    ),
    down: createWeightBuffer(
      new FakeBuffer({ label: `down_${downDtype}`, size: downBytes, usage: GPUBufferUsage.STORAGE }),
      downDtype,
      'row',
      [hiddenSize, intermediateSize],
      `down_${downDtype}`
    ),
    postFeedforwardNorm: new FakeBuffer({
      label: 'post_ffn_norm',
      size: hiddenSize * 4,
      usage: GPUBufferUsage.STORAGE,
    }),
  };
  const config = {
    hiddenSize,
    intermediateSize,
    hiddenActivation: 'silu',
    gatedActivation: true,
    swigluLimit: null,
    useDoubleWideMlp: false,
    rmsNormEps: 1e-6,
    rmsNormWeightOffset: true,
  };
  return { inputTensor, residualTensor, layerWeights, config };
}

try {
  // 4a. dense.js (runDenseFFNGPU) at prefill M=4 must split via multirow-tiled-prefill-variant.
  {
    const device = createMockDevice();
    resetMockRuntime(device);
    const { inputTensor, layerWeights, config } = makeMockFfnFixtures(4);
    const { result, lines } = await runWithCapturedTrace(() => runDenseFFNGPU(
      0,
      inputTensor,
      4,
      {
        config,
        kernelPath: compiledQwen38MetalKernelPath,
        phase: 'prefill',
        recorder: null,
      },
      layerWeights
    ));
    releaseBuffer(result.buffer);

    const traceLine = lines.find((line) => line.includes('useFusedGateUp='));
    assert.ok(traceLine, 'runDenseFFNGPU must emit trace.ffn decision line');
    assert.match(traceLine, /useFusedGateUp=false/);
    assert.match(traceLine, /gateUpPathMode=split/);
    assert.match(traceLine, /reason=multirow-tiled-prefill-variant/);
    assert.equal(
      device.dispatchedPipelines.some((label) => label.includes('fused_ffn')),
      false,
      'runDenseFFNGPU prefill M=4 must not dispatch fused_ffn'
    );
    assert.equal(
      device.dispatchedPipelines.filter((label) => label.includes('q4_fused_widetile')).length >= 2,
      true,
      `runDenseFFNGPU prefill M=4 must dispatch split q4_fused_widetile gate/up; got ${JSON.stringify(device.dispatchedPipelines)}`
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetMockRuntime();
  }

  // 4b. dense.js (runDenseFFNGPU) at decode M=1 must stay on fused_ffn/q4k.
  {
    const device = createMockDevice();
    resetMockRuntime(device);
    const { inputTensor, layerWeights, config } = makeMockFfnFixtures(1);
    const { result, lines } = await runWithCapturedTrace(() => runDenseFFNGPU(
      0,
      inputTensor,
      1,
      {
        config,
        kernelPath: compiledQwen38MetalKernelPath,
        phase: 'decode',
        recorder: null,
      },
      layerWeights
    ));
    releaseBuffer(result.buffer);

    const traceLine = lines.find((line) => line.includes('useFusedGateUp='));
    assert.ok(traceLine, 'runDenseFFNGPU decode M=1 must emit trace.ffn decision line');
    assert.match(traceLine, /useFusedGateUp=true/);
    assert.match(traceLine, /gateUpPathMode=implicit/);
    assert.match(traceLine, /reason=implicit-rule-selection/);
    assert.equal(
      device.dispatchedPipelines.some((label) => label.includes('fused_ffn')),
      true,
      `runDenseFFNGPU decode M=1 must dispatch fused_ffn; got ${JSON.stringify(device.dispatchedPipelines)}`
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetMockRuntime();
  }

  // 4c. dense-executor.js (runDenseFFNWithFusedPostNormGPU) at prefill M=4 must split via multirow-tiled-prefill-variant.
  {
    const device = createMockDevice();
    resetMockRuntime(device);
    const { inputTensor, residualTensor, layerWeights, config } = makeMockFfnFixtures(4, { downDtype: 'f32' });
    const { result, lines } = await runWithCapturedTrace(() => runDenseFFNWithFusedPostNormGPU(
      0,
      inputTensor,
      4,
      {
        config,
        kernelPath: compiledQwen38MetalKernelPath,
        phase: 'prefill',
        recorder: null,
        weightConfig: {},
        debugFlags: {},
      },
      layerWeights,
      residualTensor,
      1e-6,
      true,
      null
    ));
    releaseBuffer(result.buffer);

    const traceLine = lines.find((line) => line.includes('useFusedGateUpWithPostNorm='));
    assert.ok(traceLine, 'runDenseFFNWithFusedPostNormGPU must emit trace.ffn decision line');
    assert.match(traceLine, /useFusedGateUpWithPostNorm=false/);
    assert.match(traceLine, /gateUpPathMode=split/);
    assert.match(traceLine, /reason=multirow-tiled-prefill-variant/);
    assert.equal(
      device.dispatchedPipelines.some((label) => label.includes('fused_ffn')),
      false,
      'runDenseFFNWithFusedPostNormGPU prefill M=4 must not dispatch fused_ffn'
    );
    assert.equal(
      device.dispatchedPipelines.filter((label) => label.includes('q4_fused_widetile')).length >= 2,
      true,
      `runDenseFFNWithFusedPostNormGPU prefill M=4 must dispatch split q4_fused_widetile gate/up; got ${JSON.stringify(device.dispatchedPipelines)}`
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetMockRuntime();
  }

  // 4d. dense-executor.js (runDenseFFNWithFusedPostNormGPU) at decode M=1 must stay on fused_ffn/q4k.
  {
    const device = createMockDevice();
    resetMockRuntime(device);
    const { inputTensor, residualTensor, layerWeights, config } = makeMockFfnFixtures(1, { downDtype: 'f32' });
    const { result, lines } = await runWithCapturedTrace(() => runDenseFFNWithFusedPostNormGPU(
      0,
      inputTensor,
      1,
      {
        config,
        kernelPath: compiledQwen38MetalKernelPath,
        phase: 'decode',
        recorder: null,
        weightConfig: {},
        debugFlags: {},
      },
      layerWeights,
      residualTensor,
      1e-6,
      true,
      null
    ));
    releaseBuffer(result.buffer);

    const traceLine = lines.find((line) => line.includes('useFusedGateUpWithPostNorm='));
    assert.ok(traceLine, 'runDenseFFNWithFusedPostNormGPU decode M=1 must emit trace.ffn decision line');
    assert.match(traceLine, /useFusedGateUpWithPostNorm=true/);
    assert.match(traceLine, /gateUpPathMode=implicit/);
    assert.match(traceLine, /reason=implicit-rule-selection/);
    assert.equal(
      device.dispatchedPipelines.some((label) => label.includes('fused_ffn')),
      true,
      `runDenseFFNWithFusedPostNormGPU decode M=1 must dispatch fused_ffn; got ${JSON.stringify(device.dispatchedPipelines)}`
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetMockRuntime();
  }
} finally {
  setTrace(false);
  console.log = ORIGINAL_CONSOLE_LOG;
  console.debug = ORIGINAL_CONSOLE_DEBUG;
  resetMockRuntime();
  if (ORIGINAL_GPU_BUFFER === undefined) {
    delete globalThis.GPUBuffer;
  } else {
    globalThis.GPUBuffer = ORIGINAL_GPU_BUFFER;
  }
}

// ---------------------------------------------------------------------------
// 5. Negative controls: multirow-tiled-prefill-variant MUST NOT fire on decode
//    or on non-row-column-tile / tileM=1 Q4K prefill variants.
// ---------------------------------------------------------------------------
{
  const widetileConfig = getKernelConfig('matmul', 'q4_fused_widetile');
  assert.equal(widetileConfig.variantMetadata?.dispatchGeometry, 'row-column-tile');
  assert.equal(widetileConfig.variantMetadata?.tileM, 4);

  // 5a. q4_fused_widetile on decode with numTokens = 2, 3, 4 stays implicit (not split).
  const widetileDecodeKernelPath = {
    id: 'synthetic-q4-widetile-decode',
    decode: {
      steps: [
        { op: 'ffn_gate', kernel: widetileConfig.shaderFile, entry: widetileConfig.entryPoint },
        { op: 'ffn_up', kernel: widetileConfig.shaderFile, entry: widetileConfig.entryPoint },
        { op: 'ffn_down', kernel: widetileConfig.shaderFile, entry: widetileConfig.entryPoint },
      ],
    },
  };
  assert.equal(getKernelPathMatmulVariant('ffn_gate', 'decode', 0, widetileDecodeKernelPath), 'q4_fused_widetile');
  assert.equal(getKernelPathMatmulVariant('ffn_up', 'decode', 0, widetileDecodeKernelPath), 'q4_fused_widetile');

  for (const numTokens of [2, 3, 4]) {
    assert.deepEqual(
      resolveGateUpPathDecision({
        kernelPath: widetileDecodeKernelPath,
        phase: 'decode',
        layerIdx: 0,
        numTokens,
      }),
      { mode: 'implicit', reason: 'implicit-rule-selection' },
      `q4_fused_widetile decode M=${numTokens} must stay implicit`
    );
    assert.equal(
      resolveGateUpPathMode({
        kernelPath: widetileDecodeKernelPath,
        phase: 'decode',
        layerIdx: 0,
        numTokens,
      }),
      'implicit'
    );
    assert.deepEqual(
      evaluateProductionGateUpDecision({
        kernelPath: widetileDecodeKernelPath,
        phase: 'decode',
        layerIdx: 0,
        numTokens,
        weightDtype: 'q4k',
        activationDtype: 'f32',
      }),
      {
        gateUpPathMode: 'implicit',
        gateUpPathReason: 'implicit-rule-selection',
        splitPrefillF16FusionAllowed: false,
        useFusedGateUpByRule: true,
        useFusedGateUp: true,
      },
      `q4_fused_widetile decode M=${numTokens} production decision must remain fused`
    );
  }

  // 5b. Non-row-column-tile (column-block / column / column-row-tile) Q4K variants
  //     at prefill M=4 stay implicit (not multirow-tiled-prefill-variant).
  const negativePrefillVariants = [
    { variant: 'q4_fused_gemv', expectedGeometry: 'column-block', expectedTileM: undefined },
    { variant: 'q4_fused_multicol', expectedGeometry: 'column-block', expectedTileM: undefined },
    { variant: 'q4_fused_f16a', expectedGeometry: 'column', expectedTileM: undefined },
    { variant: 'q4_fused_batched', expectedGeometry: 'column-row-tile', expectedTileM: 4 },
  ];
  for (const { variant, expectedGeometry, expectedTileM } of negativePrefillVariants) {
    const variantConfig = getKernelConfig('matmul', variant);
    assert.equal(variantConfig.variantMetadata?.dispatchGeometry, expectedGeometry, `${variant} geometry`);
    assert.equal(variantConfig.variantMetadata?.tileM, expectedTileM, `${variant} tileM`);
    assert.notEqual(variantConfig.variantMetadata?.separateGateUp, true, `${variant} separateGateUp`);

    const syntheticPrefillKernelPath = {
      id: `synthetic-${variant}-prefill`,
      prefill: {
        steps: [
          { op: 'ffn_gate', kernel: variantConfig.shaderFile, entry: variantConfig.entryPoint },
          { op: 'ffn_up', kernel: variantConfig.shaderFile, entry: variantConfig.entryPoint },
          { op: 'ffn_down', kernel: variantConfig.shaderFile, entry: variantConfig.entryPoint },
        ],
      },
    };
    assert.equal(getKernelPathMatmulVariant('ffn_gate', 'prefill', 0, syntheticPrefillKernelPath), variant);
    assert.equal(getKernelPathMatmulVariant('ffn_up', 'prefill', 0, syntheticPrefillKernelPath), variant);

    assert.deepEqual(
      resolveGateUpPathDecision({
        kernelPath: syntheticPrefillKernelPath,
        phase: 'prefill',
        layerIdx: 0,
        numTokens: 4,
      }),
      { mode: 'implicit', reason: 'implicit-rule-selection' },
      `${variant} prefill M=4 must stay implicit`
    );
    assert.deepEqual(
      evaluateProductionGateUpDecision({
        kernelPath: syntheticPrefillKernelPath,
        phase: 'prefill',
        layerIdx: 0,
        numTokens: 4,
        weightDtype: 'q4k',
        activationDtype: 'f32',
      }),
      {
        gateUpPathMode: 'implicit',
        gateUpPathReason: 'implicit-rule-selection',
        splitPrefillF16FusionAllowed: false,
        useFusedGateUpByRule: true,
        useFusedGateUp: true,
      },
      `${variant} prefill M=4 production decision must remain fused`
    );
  }
}

// ---------------------------------------------------------------------------
// 6. Tracked blast-radius sweep across ALL tracked conversion configs and
//    tracked local manifests, across 4 GPU platforms and ALL layers 0..N-1.
// ---------------------------------------------------------------------------
{
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const sweepPlatforms = [
    { label: 'Apple Metal', platform: { id: 'metal', vendor: 'apple', architecture: 'metal-3' } },
    { label: 'AMD Vulkan', platform: { id: 'vulkan', vendor: 'amd', architecture: 'rdna3' } },
    { label: 'NVIDIA Vulkan', platform: { id: 'vulkan', vendor: 'nvidia', architecture: 'ampere' } },
    { label: 'Intel Vulkan', platform: { id: 'vulkan', vendor: 'intel', architecture: 'xe' } },
  ];
  const ALL_PLATFORM_LABELS = sweepPlatforms.map(({ label }) => label);
  const NON_APPLE_PLATFORM_LABELS = ALL_PLATFORM_LABELS.filter((label) => label !== 'Apple Metal');

  const trackedConversionFiles = Array.from(new Set(
    execFileSync('git', ['ls-files', 'src/config/conversion/*.json', 'src/config/conversion/**/*.json'], {
      cwd: repoRoot,
      encoding: 'utf8',
    })
      .split('\n')
      .filter(Boolean)
  )).sort();
  assert.ok(trackedConversionFiles.length >= 57, `expected >= 57 tracked conversion configs, got ${trackedConversionFiles.length}`);

  const trackedManifestFiles = execFileSync('git', ['ls-files', 'models/local/*/manifest.json'], {
    cwd: repoRoot,
    encoding: 'utf8',
  })
    .split('\n')
    .filter(Boolean)
    .sort();
  assert.ok(trackedManifestFiles.length >= 32, `expected >= 32 tracked local manifests, got ${trackedManifestFiles.length}`);

  const resolveConversionSweepLayers = (layerPattern) => {
    if (Array.isArray(layerPattern?.layerTypes) && layerPattern.layerTypes.length > 0) {
      return layerPattern.layerTypes.length;
    }
    if (layerPattern?.type === 'every-n' && Number.isInteger(layerPattern.period) && layerPattern.period > 0) {
      return layerPattern.period;
    }
    if (layerPattern?.type === 'alternating') {
      return 2;
    }
    return 1;
  };

  const EXPECTED_LANE_MISMATCH_PAIRS = new Set([
    'src/config/conversion/gemma4/gemma-4-e2b-it-q4k-ehf16-af16-int4ple.json|Apple Metal',
    'models/local/gemma-4-e2b-it-q4k-ehf16-af16-int4ple/manifest.json|Apple Metal',
  ]);
  const observedLaneMismatches = new Set();

  const inspectCompiledPrefillAllLayers = (sourcePath, platformLabel, kernelPath, numLayers) => {
    const hitLayers = [];
    const variants = new Set();
    const reasons = new Set();
    for (let layerIdx = 0; layerIdx < numLayers; layerIdx++) {
      const d2 = resolveGateUpPathDecision({ kernelPath, phase: 'prefill', layerIdx, numTokens: 2 });
      const d3 = resolveGateUpPathDecision({ kernelPath, phase: 'prefill', layerIdx, numTokens: 3 });
      const d4 = resolveGateUpPathDecision({ kernelPath, phase: 'prefill', layerIdx, numTokens: 4 });
      assert.deepEqual(d3, d2, `${sourcePath} (${platformLabel}) L${layerIdx}: M=3 must match M=2`);
      assert.deepEqual(d4, d2, `${sourcePath} (${platformLabel}) L${layerIdx}: M=4 must match M=2`);
      reasons.add(d4.reason);
      if (d4.reason === 'multirow-tiled-prefill-variant') {
        assert.equal(d4.mode, 'split');
        hitLayers.push(layerIdx);
        variants.add(getKernelPathMatmulVariant('ffn_gate', 'prefill', layerIdx, kernelPath));
      }
    }
    return {
      hitLayers,
      variants: [...variants].sort(),
      reasons: [...reasons].sort(),
    };
  };

  const conversionHits = [];
  const conversionNonHits = new Map();
  for (const relPath of trackedConversionFiles) {
    const cfg = JSON.parse(fs.readFileSync(path.join(repoRoot, relPath), 'utf8'));
    if (!cfg.execution || !cfg.inference?.layerPattern) {
      continue;
    }
    const numLayers = resolveConversionSweepLayers(cfg.inference.layerPattern);
    for (const { label, platform } of sweepPlatforms) {
      const pairKey = `${relPath}|${label}`;
      const compileArgs = {
        manifestInference: {
          schema: 'doppler.execution/v1',
          session: cfg.session,
          layerPattern: cfg.inference.layerPattern,
          execution: cfg.execution,
        },
        modelId: cfg.output?.modelBaseId ?? path.basename(relPath, '.json'),
        numLayers,
        runtimeSession: cfg.session,
        weightDtype: cfg.quantization?.weights ?? null,
        kernelPathPolicy,
        capabilities,
        platform,
      };
      if (EXPECTED_LANE_MISMATCH_PAIRS.has(pairKey)) {
        assert.throws(
          () => compileExecutionV1(compileArgs),
          /Capability resolver: lane mismatch/,
          `${pairKey} must keep fail-closed lane mismatch guard`
        );
        observedLaneMismatches.add(pairKey);
        continue;
      }
      const compiled = compileExecutionV1(compileArgs);
      const kernelPath = compiled.runtimeInferencePatch?.kernelPath ?? null;
      const result = inspectCompiledPrefillAllLayers(relPath, label, kernelPath, numLayers);
      if (result.hitLayers.length > 0) {
        conversionHits.push({
          source: relPath,
          platform: label,
          hitCount: result.hitLayers.length,
          numLayers,
          variants: result.variants,
        });
      } else {
        conversionNonHits.set(pairKey, result.reasons);
      }
    }
  }

  const manifestHits = [];
  const manifestNonHits = new Map();
  for (const relPath of trackedManifestFiles) {
    const manifest = JSON.parse(fs.readFileSync(path.join(repoRoot, relPath), 'utf8'));
    if (!manifest.inference?.execution) {
      continue;
    }
    const numLayers = manifest.architecture?.numLayers
      ?? resolveConversionSweepLayers(manifest.inference.layerPattern);
    const weightDtype = manifest.quantizationInfo?.weights ?? manifest.quantization ?? null;
    for (const { label, platform } of sweepPlatforms) {
      const pairKey = `${relPath}|${label}`;
      const compileArgs = {
        manifestInference: manifest.inference,
        modelId: manifest.modelId ?? path.basename(path.dirname(relPath)),
        numLayers,
        headDim: manifest.architecture?.headDim ?? null,
        runtimeSession: manifest.inference.session,
        weightDtype,
        kernelPathPolicy,
        capabilities,
        platform,
      };
      if (EXPECTED_LANE_MISMATCH_PAIRS.has(pairKey)) {
        assert.throws(
          () => compileExecutionV1(compileArgs),
          /Capability resolver: lane mismatch/,
          `${pairKey} must keep fail-closed lane mismatch guard`
        );
        observedLaneMismatches.add(pairKey);
        continue;
      }
      const compiled = compileExecutionV1(compileArgs);
      const kernelPath = compiled.runtimeInferencePatch?.kernelPath ?? null;
      const result = inspectCompiledPrefillAllLayers(relPath, label, kernelPath, numLayers);
      if (result.hitLayers.length > 0) {
        manifestHits.push({
          source: relPath,
          platform: label,
          hitCount: result.hitLayers.length,
          numLayers,
          variants: result.variants,
        });
      } else {
        manifestNonHits.set(pairKey, result.reasons);
      }
    }
  }

  assert.deepEqual(
    [...observedLaneMismatches].sort(),
    [...EXPECTED_LANE_MISMATCH_PAIRS].sort(),
    'expected Apple Metal lane-mismatch guards for gemma-4-e2b af16-int4ple config and manifest'
  );

  // Exact sorted hit list for conversion configs (14 Qwen3/Qwen4 q4_fused_widetile configs x 4 platforms = 56 pairs).
  const EXPECTED_CONVERSION_HIT_SPECS = [
    ['src/config/conversion/qwen3/qwen-3-4b-instruct-2507-q4k-ehf16-af32.json', 1],
    ['src/config/conversion/qwen3/qwen-3-5-0-8b-q4k-ef16-af32-vf16.json', 24],
    ['src/config/conversion/qwen3/qwen-3-5-0-8b-q4k-ehaf16.json', 24],
    ['src/config/conversion/qwen3/qwen-3-5-0-8b-text-q4k-af32.json', 24],
    ['src/config/conversion/qwen3/qwen-3-5-2b-q4k-ef16-af32.json', 24],
    ['src/config/conversion/qwen3/qwen-3-5-2b-q4k-ehaf16.json', 24],
    ['src/config/conversion/qwen3/qwen-3-5-9b-q4k-ehaf16.json', 32],
    ['src/config/conversion/qwen3/qwen-3-6-27b-q4k-ehaf16.json', 64],
    ['src/config/conversion/qwen3/qwen-3-6-35b-a3b-text-q4k-ehf16-af32.json', 40],
    ['src/config/conversion/qwen3/qwen-3-8-27b-text-q4k-ef16-af32.json', 64],
    ['src/config/conversion/qwen3/qwen-3-8-flash-next-text-q4k-ehf16-af32.json', 48],
    ['src/config/conversion/qwen3/qwen-3-embedding-0-6b-q4k-ehf16-af32.json', 1],
    ['src/config/conversion/qwen3/qwen-4-35b-a3b-text-q4k-ehf16-af32.json', 40],
    ['src/config/conversion/qwen3/qwen3.8-27b-text-q4k-ehaf16.json', 64],
  ];
  const expectedConversionHits = EXPECTED_CONVERSION_HIT_SPECS.flatMap(([source, numLayers]) =>
    ALL_PLATFORM_LABELS.map((platform) => ({
      source,
      platform,
      hitCount: numLayers,
      numLayers,
      variants: ['q4_fused_widetile'],
    }))
  ).sort((a, b) => `${a.source}|${a.platform}`.localeCompare(`${b.source}|${b.platform}`));
  const sortedConversionHits = [...conversionHits].sort((a, b) =>
    `${a.source}|${a.platform}`.localeCompare(`${b.source}|${b.platform}`)
  );
  assert.deepEqual(sortedConversionHits, expectedConversionHits);

  // Exact sorted hit list for tracked local manifests (6 Qwen3 q4_fused_widetile manifests x 4 platforms = 24 pairs).
  const EXPECTED_MANIFEST_HIT_SPECS = [
    ['models/local/qwen-3-5-0-8b-q4k-ehaf16/manifest.json', 24],
    ['models/local/qwen-3-5-0-8b-text-q4k-af32/manifest.json', 24],
    ['models/local/qwen-3-5-2b-q4k-ehaf16/manifest.json', 24],
    ['models/local/qwen-3-6-27b-q4k-ehaf16/manifest.json', 64],
    ['models/local/qwen-3-embedding-0-6b-q4k-ehf16-af32/manifest.json', 28],
    ['models/local/qwen3-8-27b-text-q4k-ehaf16/manifest.json', 64],
  ];
  const expectedManifestHits = EXPECTED_MANIFEST_HIT_SPECS.flatMap(([source, numLayers]) =>
    ALL_PLATFORM_LABELS.map((platform) => ({
      source,
      platform,
      hitCount: numLayers,
      numLayers,
      variants: ['q4_fused_widetile'],
    }))
  ).sort((a, b) => `${a.source}|${a.platform}`.localeCompare(`${b.source}|${b.platform}`));
  const sortedManifestHits = [...manifestHits].sort((a, b) =>
    `${a.source}|${a.platform}`.localeCompare(`${b.source}|${b.platform}`)
  );
  assert.deepEqual(sortedManifestHits, expectedManifestHits);

  // Explicitly assert every non-hit group with its expected reason across conversion configs and manifests.
  const assertGroupReasons = (nonHitMap, source, platformLabels, expectedReasons) => {
    for (const platformLabel of platformLabels) {
      assert.deepEqual(
        nonHitMap.get(`${source}|${platformLabel}`),
        expectedReasons,
        `${source} (${platformLabel}) non-hit reason`
      );
    }
  };

  // Gemma 4 E2B (aggregate gelu ffn, ffn_gate null -> implicit-rule-selection).
  assertGroupReasons(conversionNonHits, 'src/config/conversion/gemma4/gemma-4-e2b-it-q4k-ehf16-af16-int4ple.json', NON_APPLE_PLATFORM_LABELS, ['implicit-rule-selection']);
  assertGroupReasons(conversionNonHits, 'src/config/conversion/gemma4/gemma-4-e2b-it-q4k-ehf16-af32-int4ple.json', ALL_PLATFORM_LABELS, ['implicit-rule-selection']);
  assertGroupReasons(conversionNonHits, 'src/config/conversion/gemma4/gemma-4-e2b-it-q4k-ehf16-af32.json', ALL_PLATFORM_LABELS, ['implicit-rule-selection']);
  assertGroupReasons(manifestNonHits, 'models/local/gemma-4-e2b-it-q4k-ehf16-af16-int4ple/manifest.json', NON_APPLE_PLATFORM_LABELS, ['implicit-rule-selection']);
  assertGroupReasons(manifestNonHits, 'models/local/gemma-4-e2b-it-q4k-ehf16-af32-int4ple/manifest.json', ALL_PLATFORM_LABELS, ['implicit-rule-selection']);
  assertGroupReasons(manifestNonHits, 'models/local/gemma-4-e2b-it-q4k-ehf16-af32/manifest.json', ALL_PLATFORM_LABELS, ['implicit-rule-selection']);

  // Gemma 4 12B / 31B, DiffusionGemma, and Qwen 3.6 eaf16 -> explicit-step-precision.
  for (const source of [
    'src/config/conversion/diffusiongemma/diffusiongemma-26b-a4b-it-q4k-ehf16-af16.json',
    'src/config/conversion/gemma4/gemma-4-12b-it-text-q4k-ehf16-af16.json',
    'src/config/conversion/gemma4/gemma-4-12b-it-text-q4k-ehf16-af32.json',
    'src/config/conversion/gemma4/gemma-4-12b-it-text-q4k-ehf16-hq4k-af16.json',
    'src/config/conversion/gemma4/gemma-4-12b-it-text-w4a16-ct-ehf16-af16.json',
    'src/config/conversion/gemma4/gemma-4-31b-it-text-q4k-ehf16-af16.json',
    'src/config/conversion/gemma4/gemma-4-31b-it-text-q4k-ehf16-af32.json',
    'src/config/conversion/qwen3/qwen-3-6-27b-q4k-eaf16.json',
  ]) {
    assertGroupReasons(conversionNonHits, source, ALL_PLATFORM_LABELS, ['explicit-step-precision']);
  }
  for (const source of [
    'models/local/diffusiongemma-26b-a4b-it-q4k-ehf16-af16/manifest.json',
    'models/local/gemma-4-12b-it-text-q4k-ehf16-af16/manifest.json',
    'models/local/gemma-4-12b-it-text-q4k-ehf16-af32/manifest.json',
    'models/local/gemma-4-12b-it-text-w4a16-ct-ehf16-af16/manifest.json',
    'models/local/gemma-4-31b-it-text-q4k-ehf16-af16/manifest.json',
    'models/local/gemma-4-31b-it-text-q4k-ehf16-af32/manifest.json',
    'models/local/qwen-3-6-27b-q4k-eaf16/manifest.json',
  ]) {
    assertGroupReasons(manifestNonHits, source, ALL_PLATFORM_LABELS, ['explicit-step-precision']);
  }

  // Gemma 3, LFM2, Janus, and Qwen 3 Reranker.
  for (const source of [
    'src/config/conversion/gemma3/gemma-3-1b-it-f16-af32.json',
    'src/config/conversion/gemma3/gemma-3-1b-it-q4k-ehf16-af32.json',
    'src/config/conversion/gemma3/gemma-3-270m-it-f16-af32.json',
    'src/config/conversion/gemma3/gemma-3-270m-it-q4k-ehf16-af32.json',
    'src/config/conversion/gemma3/translategemma-4b-1b-enes-q4k-ehf16-af32.json',
    'src/config/conversion/gemma3/translategemma-4b-it-q4k-ehf16-af32.json',
    'src/config/conversion/lfm2/lfm2.5-1.2b-instruct-q4k-ehf16-af32.json',
    'src/config/conversion/qwen3/qwen-3-reranker-0-6b-f16-af32.json',
    'src/config/conversion/qwen3/qwen-3-reranker-0-6b-f16-true-logit-af32.json',
    'src/config/conversion/qwen3/qwen-3-reranker-0-6b-q4k-ehf16-af32.json',
  ]) {
    assertGroupReasons(conversionNonHits, source, ALL_PLATFORM_LABELS, ['non-q4k-prefill-steps']);
  }
  for (const source of [
    'src/config/conversion/gemma3/gemma-3-270m-it-q4k-ehf16-af16.json',
    'src/config/conversion/gemma3/gemma-3-270m-it-w8a8-ehf16-af32.json',
    'src/config/conversion/janus/janus-pro-1b-text-q4k-ehaf16.json',
  ]) {
    assertGroupReasons(conversionNonHits, source, ALL_PLATFORM_LABELS, ['explicit-step-precision']);
  }
  for (const source of [
    'models/local/gemma-3-1b-it-q4k-ehf16-af32/manifest.json',
    'models/local/gemma-3-270m-it-f16-af32/manifest.json',
    'models/local/gemma-3-270m-it-q4k-ehf16-af32/manifest.json',
    'models/local/lfm2-5-1-2b-instruct-q4k-ehf16-af32/manifest.json',
    'models/local/qwen-3-reranker-0-6b-f16-af32/manifest.json',
    'models/local/qwen-3-reranker-0-6b-q4k-ehf16-af32/manifest.json',
    'models/local/translategemma-4b-1b-enes-q4k-ehf16-af32/manifest.json',
    'models/local/translategemma-4b-it-q4k-ehf16-af32/manifest.json',
  ]) {
    assertGroupReasons(manifestNonHits, source, ALL_PLATFORM_LABELS, ['non-q4k-prefill-steps']);
  }

  // Q4_0 passthrough configs.
  assertGroupReasons(conversionNonHits, 'src/config/conversion/qwen3/qwen3.8-27b-q4_0-passthrough.json', ALL_PLATFORM_LABELS, ['implicit-rule-selection']);
  assertGroupReasons(conversionNonHits, 'src/config/conversion/qwen3/qwen-3-6-35b-a3b-q4_0-passthrough.json', ALL_PLATFORM_LABELS, ['non-q4k-prefill-steps']);
  assertGroupReasons(conversionNonHits, 'src/config/conversion/qwen3/qwen-3-6-35b-a3b-text-source-q40-hq6k-af32.json', ALL_PLATFORM_LABELS, ['non-q4k-prefill-steps']);
}

console.log('ffn-q4k-multirow-gateup-contract.test: ok');
