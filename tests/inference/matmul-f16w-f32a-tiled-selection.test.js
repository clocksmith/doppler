import assert from 'node:assert/strict';
import { setDevice } from '../../src/gpu/device.js';
import {
  getMatmulConfig,
  resolveMatmulConstants,
  selectMatmulKernel,
  selectMatmulVariantAndFlags,
} from '../../src/gpu/kernels/matmul-selection.js';
import { calculateMatmulDispatch } from '../../src/gpu/kernels/matmul-dispatch.js';

function makeDevice(hasF16 = true, hasSubgroups = true) {
  const features = new Set();
  if (hasF16) features.add('shader-f16');
  if (hasSubgroups) features.add('subgroups');
  return {
    features,
    limits: {
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeInvocationsPerWorkgroup: 1024,
      maxComputeWorkgroupSizeX: 1024,
      maxComputeWorkgroupSizeY: 1024,
      maxComputeWorkgroupSizeZ: 64,
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 1 << 30,
      maxBufferSize: 1 << 30,
    },
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    createBindGroup() { return {}; },
    createBuffer() { return {}; },
    createShaderModule() { return {}; },
    createComputePipeline() { return {}; },
    destroy() {},
  };
}

const f16wF32aPath = {
  id: 'f16w-f32a-prefill-path',
  name: 'F16W F32A Prefill Path',
  activationDtype: 'f32',
  decode: {
    steps: [{ op: 'ffn_gate', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' }],
  },
  prefill: {
    steps: [{ op: 'ffn_gate', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' }],
  },
};

const f16wF32aPathWithStepConstants = {
  ...f16wF32aPath,
  id: 'f16w-f32a-prefill-step-constants',
  prefill: {
    steps: [{
      op: 'ffn_gate',
      kernel: 'matmul_f16w_f32a.wgsl',
      entry: 'main',
      constants: { TILE_SIZE: 8 },
    }],
  },
};

const lmHeadStablePath = {
  id: 'lm-head-prefill-stable-path',
  name: 'LM Head Prefill Stable Path',
  activationDtype: 'f32',
  decode: {
    steps: [{ op: 'ffn_gate', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' }],
  },
  prefill: {
    steps: [{ op: 'ffn_gate', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' }],
  },
  postLayer: [
    { op: 'lm_head_prefill', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' },
    { op: 'lm_head', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' },
  ],
};

try {
  // 1. Dispatch geometry contract for f16w_f32a_tiled (matrix-tile 64x64, shader-f16).
  {
    const cfg = getMatmulConfig('f16w_f32a_tiled', null);
    assert.deepEqual(cfg.workgroupSize, [16, 16, 1]);
    assert.equal(cfg.outputDtype, 'f32');
    assert.equal(cfg.weightDtype, 'f16');
    assert.deepEqual(cfg.requires, ['shader-f16']);
    assert.equal(cfg.variantMetadata.tileM, 64);
    assert.equal(cfg.variantMetadata.tileN, 64);
    assert.equal(cfg.variantMetadata.dispatchGeometry, 'matrix-tile');
    assert.deepEqual(
      calculateMatmulDispatch('f16w_f32a_tiled', false, false, false, 65, 1985, cfg).workgroups,
      [2, 32, 1]
    );
  }

  // 2. Path-override boundary checks across Apple, AMD, and unknown/no-platform adapters.
  for (const [label, deviceOpts] of [
    ['Apple Metal-3', { adapterInfo: { vendor: 'apple', architecture: 'metal-3' }, platformConfig: { platform: { id: 'apple-m3', detection: { vendor: 'apple' } } } }],
    ['AMD RDNA-3', { adapterInfo: { vendor: 'amd', architecture: 'rdna3' }, platformConfig: { platform: { id: 'amd-rdna3', detection: { vendor: 'amd' } } } }],
    ['no platform', { platformConfig: null }],
  ]) {
    setDevice(makeDevice(true, true), deviceOpts);

    // Below threshold: M=31 (at N=2048 and N=4096 where M*N>=65536), N=63 (at M=1024 and M=1100 where M*N>=65536),
    // and M*N < 65536 (64x1023, 32x2047, 255x257=65535).
    for (const [M, N, caseLabel] of [
      [31, 2048, 'M=31 < 32'],
      [31, 4096, 'M=31 < 32 with M*N=126976 >= 65536'],
      [1024, 63, 'N=63 < 64'],
      [1100, 63, 'N=63 < 64 with M*N=69300 >= 65536'],
      [64, 1023, 'M*N=65472 < 65536'],
      [32, 2047, 'M*N=65504 < 65536'],
      [255, 257, 'M*N=65535 < 65536'],
    ]) {
      const sel = selectMatmulVariantAndFlags(
        'run', M, N, 256, 'f32', 'f16', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      );
      assert.equal(sel.variant, 'f16w_f32a', `${label}: ${caseLabel} (${M}x${N}) must keep f16w_f32a`);
    }

    // At/above threshold: M=32/N=2048, M=1024/N=64, M=64/N=1024, M=256/N=256, and larger shapes.
    for (const [M, N, caseLabel] of [
      [32, 2048, 'M=32, N=2048 (M*N=65536)'],
      [1024, 64, 'M=1024, N=64 (M*N=65536)'],
      [64, 1024, 'M=64, N=1024 (M*N=65536)'],
      [256, 256, 'M=256, N=256 (M*N=65536)'],
      [128, 2048, 'M=128, N=2048'],
    ]) {
      const sel = selectMatmulVariantAndFlags(
        'run', M, N, 256, 'f32', 'f16', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      );
      assert.equal(sel.variant, 'f16w_f32a_tiled', `${label}: ${caseLabel} (${M}x${N}) must upgrade to f16w_f32a_tiled`);
    }

    // Decode phase stays on f16w_f32a (M=1 implicit decode and M=64 explicit phaseOverride='decode').
    for (const [M, extra] of [
      [1, {}],
      [1, { phaseOverride: 'decode' }],
      [64, { phaseOverride: 'decode' }],
    ]) {
      const sel = selectMatmulVariantAndFlags(
        'run', M, 2048, 256, 'f32', 'f16', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, kernelPath: f16wF32aPath, ...extra }
      );
      assert.equal(sel.variant, 'f16w_f32a', `${label}: decode M=${M} must stay f16w_f32a`);
    }

    // transposeB=false keeps f16w_f32a.
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 128, 2048, 256, 'f32', 'f16', false, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      ).variant,
      'f16w_f32a',
      `${label}: transposeB=false must keep f16w_f32a`
    );

    // options.constants keeps f16w_f32a.
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 128, 2048, 256, 'f32', 'f16', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath, constants: { TILE_SIZE: 8 } }
      ).variant,
      'f16w_f32a',
      `${label}: options.constants must keep f16w_f32a`
    );

    // kernel-path step.constants keeps f16w_f32a.
    const stepOpts = { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPathWithStepConstants };
    assert.equal(
      selectMatmulVariantAndFlags('run', 128, 2048, 256, 'f32', 'f16', true, 'f32', stepOpts).variant,
      'f16w_f32a',
      `${label}: kernel-path step.constants must keep f16w_f32a`
    );
    assert.deepEqual(resolveMatmulConstants(stepOpts, 'prefill'), { TILE_SIZE: 8 });

    // Non-f32 aDtype keeps f16w_f32a (never upgrades when aDtype !== 'f32').
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 128, 2048, 256, 'f16', 'f16', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      ).variant,
      'f16w_f32a',
      `${label}: aDtype=f16 must not upgrade path-override f16w_f32a`
    );

    // Non-f32 requestedOutputDtype is rejected by strict f16w_f32a path override.
    assert.throws(
      () => selectMatmulVariantAndFlags(
        'run', 128, 2048, 256, 'f32', 'f16', true, 'f16',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      ),
      /Matmul kernel "f16w_f32a" outputs f32 but f16 was requested/
    );

    // Non-f16 bDtype: f32 is rejected; q4k falls through to q4k fused (never f16w_f32a_tiled).
    assert.throws(
      () => selectMatmulVariantAndFlags(
        'run', 128, 2048, 256, 'f32', 'f32', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      ),
      /Matmul kernel "f16w_f32a" requires f16 weights but B dtype is f32/
    );
    assert.notEqual(
      selectMatmulVariantAndFlags(
        'run', 128, 2048, 256, 'f32', 'q4k', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      ).variant,
      'f16w_f32a_tiled',
      `${label}: bDtype=q4k must not select f16w_f32a_tiled`
    );

    // 3. Qwen 3.5 automatic N=16 (in_proj_a / in_proj_b) selection is completely unchanged (M >= 32 -> f16w_f32a_tiled).
    assert.equal(
      selectMatmulKernel({
        outputDtype: 'f32', aDtype: 'f32', bDtype: 'f16',
        isPrefill: true, prefillRows: 31, prefillCols: 16, transposeB: true,
      }),
      'f16w_f32a',
      `${label}: auto N=16 M=31 stays f16w_f32a`
    );
    for (const M of [32, 64, 128]) {
      assert.equal(
        selectMatmulKernel({
          outputDtype: 'f32', aDtype: 'f32', bDtype: 'f16',
          isPrefill: true, prefillRows: M, prefillCols: 16, transposeB: true,
        }),
        'f16w_f32a_tiled',
        `${label}: direct auto N=16 M=${M} stays f16w_f32a_tiled`
      );
      assert.equal(
        selectMatmulVariantAndFlags('run', M, 16, 1024, 'f32', 'f16', true, 'f32', {}).variant,
        'f16w_f32a_tiled',
        `${label}: auto selectMatmulVariantAndFlags N=16 M=${M} stays f16w_f32a_tiled`
      );
    }

    // 4. lm_head_prefill_stable-style path upgrades at qualifying M >= 32 and stays f16w_f32a at M=1 (and M=31).
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 1, 262144, 1536, 'f32', 'f16', true, 'f32',
        { role: 'lm_head', kernelPath: lmHeadStablePath }
      ).variant,
      'f16w_f32a',
      `${label}: lm_head M=1 decode stays f16w_f32a`
    );
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 1, 262144, 1536, 'f32', 'f16', true, 'f32',
        { role: 'lm_head_prefill', kernelPath: lmHeadStablePath }
      ).variant,
      'f16w_f32a',
      `${label}: lm_head_prefill M=1 stays f16w_f32a`
    );
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 31, 262144, 1536, 'f32', 'f16', true, 'f32',
        { role: 'lm_head_prefill', phaseOverride: 'prefill', kernelPath: lmHeadStablePath }
      ).variant,
      'f16w_f32a',
      `${label}: lm_head_prefill M=31 stays f16w_f32a`
    );
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 32, 262144, 1536, 'f32', 'f16', true, 'f32',
        { role: 'lm_head_prefill', phaseOverride: 'prefill', kernelPath: lmHeadStablePath }
      ).variant,
      'f16w_f32a_tiled',
      `${label}: lm_head_prefill M=32 upgrades to f16w_f32a_tiled`
    );
    assert.equal(
      selectMatmulVariantAndFlags(
        'run', 64, 32000, 1536, 'f32', 'f16', true, 'f32',
        { role: 'lm_head_prefill', phaseOverride: 'prefill', kernelPath: lmHeadStablePath }
      ).variant,
      'f16w_f32a_tiled',
      `${label}: lm_head_prefill M=64 upgrades to f16w_f32a_tiled`
    );
  }

  // 5. hasF16=false refuses f16w_f32a path override and auto selection (never upgrades to f16w_f32a_tiled).
  setDevice(makeDevice(false, true), { platformConfig: null });
  {
    assert.throws(
      () => selectMatmulVariantAndFlags(
        'run', 128, 2048, 256, 'f32', 'f16', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
      ),
      /Matmul kernel "f16w_f32a" requires unsupported GPU features/
    );
    assert.throws(
      () => selectMatmulKernel({
        outputDtype: 'f32', aDtype: 'f32', bDtype: 'f16',
        isPrefill: true, prefillRows: 128, prefillCols: 2048, transposeB: true,
      }),
      /F16 weight storage requires shader-f16/
    );
  }

  console.log('matmul-f16w-f32a-tiled-selection.test: ok');
} finally {
  setDevice(null, { platformConfig: null });
}
