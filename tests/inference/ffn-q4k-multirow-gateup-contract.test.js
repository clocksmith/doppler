import assert from 'node:assert/strict';
import fs from 'node:fs';

import { compileExecutionV1 } from '../../src/inference/pipelines/text/execution/execution-v1.js';
import {
  getKernelPathMatmulPrecision,
  getKernelPathMatmulVariant,
} from '../../src/config/kernel-path-loader.js';
import { getKernelConfig } from '../../src/gpu/kernels/kernel-configs.js';
import { selectRuleValue as selectKernelRuleValue } from '../../src/gpu/kernels/rule-registry.js';
import { selectRuleValue } from '../../src/rules/rule-registry.js';
import {
  canFuseSplitPrefillF16GateUpPath,
  resolveGateUpPathMode,
} from '../../src/inference/pipelines/text/ffn/dense.js';

const QWEN38_AF32_CONFIG_PATH = 'src/config/conversion/qwen3/qwen-3-8-27b-text-q4k-ef16-af32.json';
const QWEN36_EAF16_CONFIG_PATH = 'src/config/conversion/qwen3/qwen-3-6-27b-q4k-eaf16.json';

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

function evaluateCombinedGateUpSelection({
  kernelPath,
  phase,
  layerIdx,
  weightDtype,
  activationDtype,
  batchSize,
  hiddenSizeAligned32 = true,
  useDoubleWideMlp = false,
}) {
  const gateUpPathMode = resolveGateUpPathMode({ kernelPath, phase, layerIdx });
  const splitPrefillF16FusionAllowed = gateUpPathMode === 'split'
    && canFuseSplitPrefillF16GateUpPath({
      kernelPath,
      phase,
      layerIdx,
      gateDtype: weightDtype,
      upDtype: weightDtype,
    });
  const useFusedGateUpByRule = evaluateUseFusedGateUpRule({
    weightDtype,
    activationDtype,
    batchSize,
    hiddenSizeAligned32,
    useDoubleWideMlp,
  });
  const useFusedGateUp = gateUpPathMode === 'split' && !splitPrefillF16FusionAllowed
    ? false
    : useFusedGateUpByRule;
  return {
    gateUpPathMode,
    splitPrefillF16FusionAllowed,
    useFusedGateUpByRule,
    useFusedGateUp,
  };
}

// =============================================================================
// 1. Primary Q4K/f32 graph characterization (current main behavior):
//    src/config/conversion/qwen3/qwen-3-8-27b-text-q4k-ef16-af32.json
//
//    At 2 to 4 rows, a Q4K prefill chunk takes the fused gate/up kernel
//    (fused_ffn/q4k_batched, one row per workgroup) instead of the 4-row tile
//    (q4_fused_widetile), while 5+ rows take the split q4_fused_widetile + silu
//    path. This characterizes current main behavior (not the Stage 2 target).
// =============================================================================
{
  const weightDtype = qwen38Config.quantization.weights;
  const activationDtype = qwen38Config.session.compute.defaults.activationDtype;
  const useDoubleWideMlp = qwen38Config.inference.ffn.useDoubleWideMlp;
  const hiddenSizeAligned32 = 5120 % 32 === 0;
  const unalignedHiddenSize32 = (5120 + 16) % 32 === 0;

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
    `${QWEN38_AF32_CONFIG_PATH}: useFusedGateUp rule must return true at batchSize=4`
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
    `${QWEN38_AF32_CONFIG_PATH}: useFusedGateUp rule must return false at batchSize=5`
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

  // Registry metadata on q4_fused_widetile (row-column-tile, no separateGateUp) and fused_ffn/q4k_batched.
  const wideTileMeta = getKernelConfig('matmul', 'q4_fused_widetile').variantMetadata;
  assert.equal(wideTileMeta?.dispatchGeometry, 'row-column-tile');
  assert.equal(wideTileMeta?.tileM, 4);
  assert.equal(wideTileMeta?.colsPerWg, 256);
  assert.notEqual(wideTileMeta?.separateGateUp, true);

  const fusedBatchedConfig = getKernelConfig('fused_ffn', 'q4k_batched');
  assert.equal(fusedBatchedConfig.shaderFile, 'fused_ffn_q4k.wgsl');
  assert.equal(fusedBatchedConfig.entryPoint, 'main_batched');

  const matrixCases = [
    { phase: 'decode', batchSize: 1, expectFused: true, expectFusedVariant: 'q4k' },
    { phase: 'prefill', batchSize: 1, expectFused: true, expectFusedVariant: 'q4k' },
    { phase: 'prefill', batchSize: 2, expectFused: true, expectFusedVariant: 'q4k_batched' },
    { phase: 'prefill', batchSize: 4, expectFused: true, expectFusedVariant: 'q4k_batched' },
    { phase: 'prefill', batchSize: 5, expectFused: false, expectFusedVariant: null },
    { phase: 'prefill', batchSize: 8, expectFused: false, expectFusedVariant: null },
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

    // Current main behavior: q4_fused_widetile (row-column-tile, no separateGateUp)
    // leaves resolveGateUpPathMode === 'implicit' on prefill across M = 1, 2, 4, 5, 8.
    assert.equal(
      resolveGateUpPathMode({ kernelPath, phase: 'decode', layerIdx: 0 }),
      'implicit',
      `${label}: current main decode gateUpPathMode is implicit`
    );
    assert.equal(
      resolveGateUpPathMode({ kernelPath, phase: 'prefill', layerIdx: 0 }),
      'implicit',
      `${label}: current main prefill gateUpPathMode for q4_fused_widetile is implicit`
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

    for (const testCase of matrixCases) {
      const decision = evaluateCombinedGateUpSelection({
        kernelPath,
        phase: testCase.phase,
        layerIdx: 0,
        weightDtype,
        activationDtype,
        batchSize: testCase.batchSize,
      });

      assert.equal(
        decision.gateUpPathMode,
        'implicit',
        `${label} ${testCase.phase} M=${testCase.batchSize}: current main path mode is implicit`
      );
      assert.equal(decision.splitPrefillF16FusionAllowed, false);
      assert.equal(
        decision.useFusedGateUpByRule,
        testCase.expectFused,
        `${label} ${testCase.phase} M=${testCase.batchSize}: useFusedGateUp rule mismatch`
      );
      assert.equal(
        decision.useFusedGateUp,
        testCase.expectFused,
        `${label} ${testCase.phase} M=${testCase.batchSize}: current main combined gate/up selection mismatch`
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
//
//    compileExecutionV1 applies useQwen36F16Activations, producing
//    q4_fused_widetile_f16a with explicit { inputDtype: 'f16', outputDtype: 'f16' },
//    so resolveGateUpPathMode returns 'split' and canFuseSplitPrefillF16GateUpPath
//    returns false. Even though raw ffn.rules.json returns true for Q4K/f16 at
//    batchSize <= 4, the effective combined decision is non-fused (split) across
//    M = 1, 2, 4, 5, 8.
// =============================================================================
{
  const weightDtype = qwen36Config.quantization.weights;
  const activationDtype = qwen36Config.session.compute.defaults.activationDtype;
  const useDoubleWideMlp = qwen36Config.inference.ffn.useDoubleWideMlp;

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
      'q4_fused_widetile_f16a',
      `${QWEN36_EAF16_CONFIG_PATH} (${label}): prefill ffn_gate should resolve to q4_fused_widetile_f16a`
    );
    assert.equal(
      getKernelPathMatmulVariant('ffn_up', 'prefill', 0, kernelPath),
      'q4_fused_widetile_f16a',
      `${QWEN36_EAF16_CONFIG_PATH} (${label}): prefill ffn_up should resolve to q4_fused_widetile_f16a`
    );
    assert.deepEqual(
      getKernelPathMatmulPrecision('ffn_gate', 'prefill', 0, kernelPath),
      { inputDtype: 'f16', outputDtype: 'f16' },
      `${QWEN36_EAF16_CONFIG_PATH} (${label}): prefill ffn_gate must carry explicit f16 precision`
    );
    assert.deepEqual(
      getKernelPathMatmulPrecision('ffn_up', 'prefill', 0, kernelPath),
      { inputDtype: 'f16', outputDtype: 'f16' },
      `${QWEN36_EAF16_CONFIG_PATH} (${label}): prefill ffn_up must carry explicit f16 precision`
    );

    for (const batchSize of [1, 2, 4, 5, 8]) {
      const decision = evaluateCombinedGateUpSelection({
        kernelPath,
        phase: 'prefill',
        layerIdx: 0,
        weightDtype,
        activationDtype,
        batchSize,
      });

      assert.equal(
        decision.gateUpPathMode,
        'split',
        `${QWEN36_EAF16_CONFIG_PATH} (${label}) M=${batchSize}: explicit f16 prefill step precision must select split mode`
      );
      assert.equal(
        decision.splitPrefillF16FusionAllowed,
        false,
        `${QWEN36_EAF16_CONFIG_PATH} (${label}) M=${batchSize}: Q4K weights must not pass f16 split-fusion guard`
      );
      assert.equal(
        decision.useFusedGateUpByRule,
        batchSize <= 4,
        `${QWEN36_EAF16_CONFIG_PATH} (${label}) M=${batchSize}: raw ffn.rules.json returns batchSize <= 4 for Q4K/f16`
      );
      assert.equal(
        decision.useFusedGateUp,
        false,
        `${QWEN36_EAF16_CONFIG_PATH} (${label}) M=${batchSize}: combined effective decision must remain non-fused (split)`
      );
    }
  }
}

// =============================================================================
// 3. separateGateUp: true vs row-column-tile without separateGateUp:
//    A Q4K variant carrying variantMetadata.separateGateUp === true resolves
//    resolveGateUpPathMode === 'split', contrasting with q4_fused_widetile
//    (row-column-tile, tileM: 4, no separateGateUp) which resolves 'implicit'
//    on current main.
// =============================================================================
{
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

  assert.equal(
    getKernelPathMatmulVariant('ffn_gate', 'decode', 0, separateGateUpKernelPath),
    'q4_fused_gemv_f16_products'
  );
  assert.equal(
    getKernelPathMatmulVariant('ffn_up', 'decode', 0, separateGateUpKernelPath),
    'q4_fused_gemv_f16_products'
  );
  assert.equal(
    resolveGateUpPathMode({ kernelPath: separateGateUpKernelPath, phase: 'decode', layerIdx: 0 }),
    'split',
    'Q4K variant with variantMetadata.separateGateUp === true must force split path on decode'
  );
  assert.equal(
    resolveGateUpPathMode({ kernelPath: separateGateUpKernelPath, phase: 'prefill', layerIdx: 0 }),
    'split',
    'Q4K variant with variantMetadata.separateGateUp === true must force split path on prefill'
  );

  // Confirm no-separateGateUp row-column-tile variant resolves implicit on current main.
  const wideTileOnlyKernelPath = {
    id: 'q4k-widetile-current-main-contract',
    decode: { steps: [] },
    prefill: {
      steps: [
        { op: 'gate_proj', kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main' },
        { op: 'up_proj', kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main' },
      ],
    },
  };
  assert.equal(
    getKernelPathMatmulVariant('ffn_gate', 'prefill', 0, wideTileOnlyKernelPath),
    'q4_fused_widetile'
  );
  assert.equal(
    resolveGateUpPathMode({ kernelPath: wideTileOnlyKernelPath, phase: 'prefill', layerIdx: 0 }),
    'implicit',
    'current main: q4_fused_widetile without separateGateUp resolves implicit on prefill'
  );
}

console.log('ffn-q4k-multirow-gateup-contract.test: ok');
