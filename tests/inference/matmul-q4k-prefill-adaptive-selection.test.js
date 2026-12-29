import assert from 'node:assert/strict';
import { setDevice, getKernelCapabilities } from '../../src/gpu/device.js';
import {
  getMatmulConfig,
  requiresF32Input,
  resolveMatmulConstants,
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

const APPLE_PLATFORM = {
  platform: { id: 'apple-m3', name: 'Apple M3 Series', detection: { vendor: 'apple', architecture: 'metal-3' } },
};
const AMD_PLATFORM = {
  platform: { id: 'amd-rdna3', name: 'AMD RDNA 3', detection: { vendor: 'amd', architecture: 'rdna3' } },
};

const wideTilePath = {
  id: 'q4k-widetile-path',
  name: 'Q4K WideTile Path',
  activationDtype: 'f32',
  decode: {
    steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_multicol.wgsl', entry: 'main' }],
  },
  prefill: {
    steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main' }],
  },
};

const wideTilePathWithStepConstants = {
  ...wideTilePath,
  id: 'q4k-widetile-step-constants',
  prefill: {
    steps: [{
      op: 'ffn_gate',
      kernel: 'fused_matmul_q4_widetile.wgsl',
      entry: 'main',
      constants: { TILE_M: 8, TILE_N: 128 },
    }],
  },
};

const wideTileF16APath = {
  id: 'q4k-widetile-f16a-path',
  name: 'Q4K WideTile F16A Path',
  activationDtype: 'f16',
  decode: {
    steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_multicol_f16a.wgsl', entry: 'main' }],
  },
  prefill: {
    steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_widetile_f16a.wgsl', entry: 'main' }],
  },
};

const wideTileF16APathWithStepConstants = {
  ...wideTileF16APath,
  id: 'q4k-widetile-f16a-step-constants',
  prefill: {
    steps: [{
      op: 'ffn_gate',
      kernel: 'fused_matmul_q4_widetile_f16a.wgsl',
      entry: 'main',
      constants: { TILE_M: 8, TILE_N: 128 },
    }],
  },
};

try {
  // 1. Dispatch geometry contract for q4_fused_prefill_tiled (tileM=64, colsPerWg=64).
  {
    const cfg = getMatmulConfig('q4_fused_prefill_tiled', null);
    assert.deepEqual(cfg.workgroupSize, [16, 16, 1]);
    assert.equal(cfg.outputDtype, 'f32');
    assert.equal(cfg.weightDtype, 'q4k');
    assert.equal(cfg.variantMetadata.tileM, 64);
    assert.equal(cfg.variantMetadata.colsPerWg, 64);
    assert.equal(cfg.variantMetadata.dispatchGeometry, 'row-column-tile');
    const dispatch = calculateMatmulDispatch('q4_fused_prefill_tiled', true, false, false, 65, 513, cfg);
    assert.deepEqual(dispatch.workgroups, [9, 2, 1]);
  }

  // 2. Apple Metal-3: path-override adaptive prefill routing on q4_fused_widetile (M<64 stays WideTile, M>=64 upgrades).
  setDevice(makeDevice(true, true), {
    adapterInfo: { vendor: 'apple', architecture: 'metal-3' },
    platformConfig: APPLE_PLATFORM,
  });
  assert.equal(getKernelCapabilities().hasF16, true);

  for (const M of [1, 8, 16, 32, 63]) {
    const sel = selectMatmulVariantAndFlags(
      'run', M, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath }
    );
    assert.equal(sel.variant, 'q4_fused_widetile', `Apple M=${M} should remain on q4_fused_widetile`);
  }

  for (const M of [64, 65, 128, 523]) {
    const sel = selectMatmulVariantAndFlags(
      'run', M, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath }
    );
    assert.equal(sel.variant, 'q4_fused_prefill_tiled', `Apple M=${M} should upgrade to q4_fused_prefill_tiled`);
  }

  // Guard rails on Apple: residualTensor, normWeight, options.constants, path step.constants, and transposeB=false keep WideTile.
  {
    const withResidual = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath, residualTensor: {} }
    );
    assert.equal(withResidual.variant, 'q4_fused_widetile');

    const withNorm = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath, normWeight: {} }
    );
    assert.equal(withNorm.variant, 'q4_fused_widetile');

    const withConstants = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath, constants: { TILE_M: 8, TILE_N: 128 } }
    );
    assert.equal(withConstants.variant, 'q4_fused_widetile');

    const stepOpts = { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePathWithStepConstants };
    const withStepConstants = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      stepOpts
    );
    assert.equal(withStepConstants.variant, 'q4_fused_widetile');
    const resolvedStepConstants = resolveMatmulConstants(stepOpts, 'prefill');
    assert.deepEqual(resolvedStepConstants, { TILE_M: 8, TILE_N: 128 });
    const wtStepCfg = getMatmulConfig(withStepConstants.variant, resolvedStepConstants);
    assert.deepEqual(wtStepCfg.workgroupSize, [128, 1, 1]);
    assert.deepEqual(
      calculateMatmulDispatch(withStepConstants.variant, true, false, false, 128, 6144, wtStepCfg).workgroups,
      [48, 16, 1]
    );

    const nonTransposed = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', false, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath }
    );
    assert.equal(nonTransposed.variant, 'q4_fused_widetile');
  }

  // 3. Auto-selection flags on Apple: M=64 threshold, constants, transposeB, fusion, and F16 scope.
  {
    const tiledShort = selectMatmulVariantAndFlags(
      'run', 63, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    );
    assert.equal(tiledShort.variant, 'q4_fused_batched');

    const tiledLong = selectMatmulVariantAndFlags(
      'run', 64, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    );
    assert.equal(tiledLong.variant, 'q4_fused_prefill_tiled');

    const tiledWithConstants = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true, constants: { TILE_M: 8, TILE_N: 128 } }
    );
    assert.equal(tiledWithConstants.variant, 'q4_fused_batched');

    const tiledF16WithConstants = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f16',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true, constants: { TILE_M: 8, TILE_N: 128 } }
    );
    assert.equal(tiledF16WithConstants.variant, 'q4_fused_batched_f16');

    const tiledNonTransposed = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', false, 'f32',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    );
    assert.equal(tiledNonTransposed.variant, 'q4_fused_batched');

    const wideShortF32 = selectMatmulVariantAndFlags(
      'run', 63, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    );
    assert.equal(wideShortF32.variant, 'q4_fused_widetile');

    const wideLongF32 = selectMatmulVariantAndFlags(
      'run', 64, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    );
    assert.equal(wideLongF32.variant, 'q4_fused_prefill_tiled');

    const wideLongF32WithConstants = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true, constants: { TILE_M: 8, TILE_N: 128 } }
    );
    assert.equal(wideLongF32WithConstants.variant, 'q4_fused_widetile');

    const wideLongF32NonTransposed = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', false, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    );
    assert.equal(wideLongF32NonTransposed.variant, 'q4_fused_widetile');

    const wideLongF32Residual = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true, useWideTileResidualFusion: true, residualTensor: {} }
    );
    assert.equal(wideLongF32Residual.variant, 'q4_fused_widetile_residual');

    // F16 WideTile stays on q4_fused_widetile_f16 (exact f32-weight precision); F16 tiled remains explicit via useTiledQ4KPrefill.
    const wideShortF16 = selectMatmulVariantAndFlags(
      'run', 63, 6144, 1536, 'f32', 'q4k', true, 'f16',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    );
    assert.equal(wideShortF16.variant, 'q4_fused_widetile_f16');

    const wideLongF16 = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f16',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    );
    assert.equal(wideLongF16.variant, 'q4_fused_widetile_f16');

    const wideLongF16WithConstants = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f16',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true, constants: { TILE_M: 8, TILE_N: 128 } }
    );
    assert.equal(wideLongF16WithConstants.variant, 'q4_fused_widetile_f16');
  }

  // 4. Case-normalized Apple adapter vendor (without platformConfig) also qualifies.
  setDevice(makeDevice(true, true), { adapterInfo: { vendor: 'Apple' }, platformConfig: null });
  {
    const appleVendorOnly = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath }
    );
    assert.equal(appleVendorOnly.variant, 'q4_fused_prefill_tiled');
  }

  // 5. AMD RDNA-3 and unknown/missing adapters preserve WideTile (zero regression), while explicit useTiledQ4KPrefill remains available.
  for (const [label, opts] of [
    ['AMD RDNA-3', { adapterInfo: { vendor: 'amd', architecture: 'rdna3' }, platformConfig: AMD_PLATFORM }],
    ['no platform / unknown adapter', { adapterInfo: { vendor: 'unknown' }, platformConfig: null }],
    ['missing adapterInfo & platform', { platformConfig: null }],
  ]) {
    setDevice(makeDevice(true, true), opts);

    const pathStay = selectMatmulVariantAndFlags(
      'run', 268, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath }
    );
    assert.equal(pathStay.variant, 'q4_fused_widetile', `${label}: path WideTile must not auto-upgrade`);

    const wideAutoStay = selectMatmulVariantAndFlags(
      'run', 268, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    );
    assert.equal(wideAutoStay.variant, 'q4_fused_widetile', `${label}: useWideTileQ4KPrefill must not auto-upgrade`);

    const explicitTiled = selectMatmulVariantAndFlags(
      'run', 268, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    );
    assert.equal(explicitTiled.variant, 'q4_fused_prefill_tiled', `${label}: explicit useTiledQ4KPrefill stays available`);
  }

  // 6. Without shader-f16: q4_fused_prefill_tiled (requires: []) remains available under
  //    useTiledQ4KPrefill for f32 output, while useWideTileQ4KPrefill stays on q4_fused_batched.
  setDevice(makeDevice(false, true), { adapterInfo: { vendor: 'apple' }, platformConfig: APPLE_PLATFORM });
  {
    const noF16WideTile = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    );
    assert.equal(noF16WideTile.variant, 'q4_fused_batched');

    const noF16TiledF32 = selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    );
    assert.equal(noF16TiledF32.variant, 'q4_fused_prefill_tiled');
  }

  // 7. Native F16A tiled Q4_K prefill (q4_fused_prefill_tiled_f16a): geometry, portable adaptive
  //    upgrade across Apple/AMD/unknown vendors, boundary rejections, guard rails, and opt-in.
  {
    const cfg = getMatmulConfig('q4_fused_prefill_tiled_f16a', null);
    assert.deepEqual(cfg.workgroupSize, [16, 16, 1]);
    assert.equal(cfg.outputDtype, 'f16');
    assert.equal(cfg.weightDtype, 'q4k');
    assert.equal(cfg.variantMetadata.tileM, 64);
    assert.equal(cfg.variantMetadata.colsPerWg, 64);
    assert.equal(cfg.variantMetadata.dispatchGeometry, 'row-column-tile');
    assert.equal(requiresF32Input('q4_fused_prefill_tiled_f16a'), false);
    const dispatch = calculateMatmulDispatch('q4_fused_prefill_tiled_f16a', true, false, false, 129, 513, cfg);
    assert.deepEqual(dispatch.workgroups, [9, 3, 1]);
  }

  for (const [label, opts] of [
    ['Apple Metal-3', { adapterInfo: { vendor: 'apple', architecture: 'metal-3' }, platformConfig: APPLE_PLATFORM }],
    ['AMD RDNA-3', { adapterInfo: { vendor: 'amd', architecture: 'rdna3' }, platformConfig: AMD_PLATFORM }],
    ['unknown vendor', { adapterInfo: { vendor: 'unknown' }, platformConfig: null }],
  ]) {
    setDevice(makeDevice(true, true), opts);

    for (const [M, N] of [
      [128, 2048], [256, 1024], [257, 2048], [256, 17408], [512, 512], [512, 15360],
    ]) {
      const sel = selectMatmulVariantAndFlags(
        'run', M, N, 2048, 'f16', 'q4k', true, 'f16',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTileF16APath }
      );
      assert.equal(sel.variant, 'q4_fused_prefill_tiled_f16a', `${label}: ${M}x${N} should upgrade`);
    }

    // Non-qualifying boundaries: M<128, N<512, M*N<262144, or tile fill < 80%.
    for (const [M, N] of [
      [64, 4096], [127, 4096], [512, 448], [128, 1536], [256, 512],
      [129, 2048], [144, 2048], [193, 2048], [128, 513],
    ]) {
      const sel = selectMatmulVariantAndFlags(
        'run', M, N, 2048, 'f16', 'q4k', true, 'f16',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTileF16APath }
      );
      assert.equal(sel.variant, 'q4_fused_widetile_f16a', `${label}: ${M}x${N} must remain WideTile F16A`);
    }

    // Guard rails: residualTensor, normWeight, options.constants, step constants, transposeB=false, decode phase.
    for (const [guardName, extra] of [
      ['residualTensor', { residualTensor: {} }],
      ['normWeight', { normWeight: {} }],
      ['options.constants', { constants: { TILE_M: 8, TILE_N: 128 } }],
      ['step.constants', { kernelPath: wideTileF16APathWithStepConstants }],
      ['decode phase', { phaseOverride: 'decode' }],
    ]) {
      const sel = selectMatmulVariantAndFlags(
        'run', 256, 2048, 2048, 'f16', 'q4k', true, 'f16',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTileF16APath, ...extra }
      );
      if (guardName === 'decode phase') {
        assert.equal(sel.variant, 'q4_fused_multicol_f16a', `${label}: decode uses decode step`);
      } else {
        assert.equal(sel.variant, 'q4_fused_widetile_f16a', `${label}: ${guardName} must keep WideTile F16A`);
      }
    }

    const nonTransposed = selectMatmulVariantAndFlags(
      'run', 256, 2048, 2048, 'f16', 'q4k', false, 'f16',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTileF16APath }
    );
    assert.equal(nonTransposed.variant, 'q4_fused_widetile_f16a', `${label}: transposeB=false must keep WideTile F16A`);

    // Explicit useTiledQ4KPrefill opt-in for f16A/f16C (M>=16).
    assert.equal(
      selectMatmulVariantAndFlags('run', 15, 2048, 2048, 'f16', 'q4k', true, 'f16',
        { phaseOverride: 'prefill', useTiledQ4KPrefill: true }).variant,
      'q4_fused_batched_f16a'
    );
    assert.equal(
      selectMatmulVariantAndFlags('run', 16, 2048, 2048, 'f16', 'q4k', true, 'f16',
        { phaseOverride: 'prefill', useTiledQ4KPrefill: true }).variant,
      'q4_fused_prefill_tiled_f16a'
    );
    assert.equal(
      selectMatmulVariantAndFlags('run', 128, 2048, 2048, 'f16', 'q4k', true, 'f16',
        { phaseOverride: 'prefill', useTiledQ4KPrefill: true, constants: { TILE_M: 8 } }).variant,
      'q4_fused_batched_f16a'
    );
    assert.equal(
      selectMatmulVariantAndFlags('run', 128, 2048, 2048, 'f16', 'q4k', false, 'f16',
        { phaseOverride: 'prefill', useTiledQ4KPrefill: true }).variant,
      'q4_fused_batched_f16a'
    );
  }

  // Without shader-f16: q4_fused_prefill_tiled_f16a is never selected.
  setDevice(makeDevice(false, true), { adapterInfo: { vendor: 'amd', architecture: 'rdna3' }, platformConfig: AMD_PLATFORM });
  {
    const noF16OptIn = selectMatmulVariantAndFlags(
      'run', 256, 2048, 2048, 'f16', 'q4k', true, 'f16',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    );
    assert.equal(noF16OptIn.variant, 'q4_fused_batched');
  }

  console.log('matmul-q4k-prefill-adaptive-selection.test: ok');
} finally {
  setDevice(null, { platformConfig: null });
}
