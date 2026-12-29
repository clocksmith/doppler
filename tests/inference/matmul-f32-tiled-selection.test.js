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

const f32Path = {
  id: 'f32-prefill-path',
  name: 'F32 Prefill Path',
  activationDtype: 'f32',
  decode: {
    steps: [{ op: 'ffn_gate', kernel: 'matmul_f32.wgsl', entry: 'main' }],
  },
  prefill: {
    steps: [{ op: 'ffn_gate', kernel: 'matmul_f32.wgsl', entry: 'main' }],
  },
};

const f32PathWithStepConstants = {
  ...f32Path,
  id: 'f32-prefill-step-constants',
  prefill: {
    steps: [{
      op: 'ffn_gate',
      kernel: 'matmul_f32.wgsl',
      entry: 'main',
      constants: { TILE_SIZE: 8 },
    }],
  },
};

try {
  // 1. Dispatch geometry contract for f32_tiled (matrix-tile X=ceil(M/64), Y=ceil(N/64)).
  {
    const cfg = getMatmulConfig('f32_tiled', null);
    assert.deepEqual(cfg.workgroupSize, [16, 16, 1]);
    assert.equal(cfg.outputDtype, 'f32');
    assert.equal(cfg.weightDtype, 'f32');
    assert.deepEqual(cfg.requires, []);
    assert.equal(cfg.variantMetadata.tileM, 64);
    assert.equal(cfg.variantMetadata.tileN, 64);
    assert.equal(cfg.variantMetadata.dispatchGeometry, 'matrix-tile');
    assert.deepEqual(
      calculateMatmulDispatch('f32_tiled', false, false, false, 65, 1985, cfg).workgroups,
      [2, 32, 1]
    );
    assert.deepEqual(
      calculateMatmulDispatch('f32_tiled', false, false, false, 523, 256, cfg).workgroups,
      [9, 4, 1]
    );
  }

  // 2. Direct selectMatmulKernel portable eligibility across M, N, WGs, transposeB, F16 weights, and constants.
  for (const [label, deviceOpts] of [
    ['with f16 + subgroups', [true, true]],
    ['without f16 (portable f32)', [false, false]],
  ]) {
    setDevice(makeDevice(deviceOpts[0], deviceOpts[1]), { platformConfig: null });

    // Omitting prefillCols preserves legacy 'f32'.
    assert.equal(
      selectMatmulKernel({ outputDtype: 'f32', aDtype: 'f32', bDtype: 'f32', isPrefill: true, prefillRows: 523 }),
      'f32',
      `${label}: missing prefillCols must stay f32`
    );

    // M < 64 stays f32 even with large N.
    for (const [M, N] of [[1, 6144], [32, 6144], [63, 6144]]) {
      assert.equal(
        selectMatmulKernel({ outputDtype: 'f32', aDtype: 'f32', bDtype: 'f32', isPrefill: true, prefillRows: M, prefillCols: N }),
        'f32',
        `${label}: M=${M}, N=${N} must stay f32`
      );
    }

    // N < 64 stays f32 even when ceil(M/64)*ceil(N/64) >= 32 (narrow-N padding guard).
    assert.equal(
      selectMatmulKernel({ outputDtype: 'f32', aDtype: 'f32', bDtype: 'f32', isPrefill: true, prefillRows: 2048, prefillCols: 16 }),
      'f32',
      `${label}: M=2048, N=16 narrow-N must stay f32`
    );
    assert.equal(
      selectMatmulKernel({ outputDtype: 'f32', aDtype: 'f32', bDtype: 'f32', isPrefill: true, prefillRows: 2048, prefillCols: 63 }),
      'f32',
      `${label}: M=2048, N=63 narrow-N must stay f32`
    );

    // WGs < 32 or real output elements M*N < 98304 (e.g. 65x1024, 1024x65, 95x1024, 1024x95) stay f32.
    for (const [M, N] of [[64, 256], [268, 256], [64, 1984], [65, 1024], [1024, 65], [95, 1024], [1024, 95]]) {
      assert.equal(
        selectMatmulKernel({ outputDtype: 'f32', aDtype: 'f32', bDtype: 'f32', isPrefill: true, prefillRows: M, prefillCols: N }),
        'f32',
        `${label}: WGs<32 or MN<98304 M=${M}, N=${N} must stay f32`
      );
    }

    // M >= 64, N >= 64, M*N >= 98304, WGs >= 32 upgrades to f32_tiled in BOTH transposeB=false and transposeB=true.
    for (const transposeB of [false, true]) {
      for (const [M, N] of [[96, 1024], [1024, 96], [65, 1536], [1536, 65], [64, 1985], [1985, 64], [64, 2048], [523, 256], [268, 1536], [523, 8960]]) {
        assert.equal(
          selectMatmulKernel({
            outputDtype: 'f32', aDtype: 'f32', bDtype: 'f32',
            isPrefill: true, prefillRows: M, prefillCols: N, transposeB,
          }),
          'f32_tiled',
          `${label}: M=${M}, N=${N}, tb=${transposeB} must select f32_tiled`
        );
      }
    }

    // Custom constants block f32_tiled on direct selectMatmulKernel calls.
    assert.equal(
      selectMatmulKernel({
        outputDtype: 'f32', aDtype: 'f32', bDtype: 'f32',
        isPrefill: true, prefillRows: 523, prefillCols: 6144, constants: { TILE_SIZE: 8 },
      }),
      'f32',
      `${label}: direct constants must stay f32`
    );
  }

  // 3. F16 weights remain completely unaffected.
  setDevice(makeDevice(true, true), { platformConfig: null });
  {
    assert.equal(
      selectMatmulKernel({
        outputDtype: 'f16', aDtype: 'f16', bDtype: 'f16',
        isPrefill: true, prefillRows: 523, prefillCols: 6144, transposeB: true,
      }),
      'f16_tiled'
    );
    assert.equal(
      selectMatmulKernel({
        outputDtype: 'f32', aDtype: 'f32', bDtype: 'f16',
        isPrefill: true, prefillRows: 523, prefillCols: 6144, transposeB: true,
      }),
      'f16w_f32a_tiled'
    );
    assert.equal(
      selectMatmulKernel({
        outputDtype: 'f32', aDtype: 'f32', bDtype: 'f16',
        isPrefill: true, prefillRows: 523, prefillCols: 6144, transposeB: false,
      }),
      'f16w_f32a'
    );
  }

  // 4. selectMatmulVariantAndFlags: auto and path-override routes across boundaries, both vendors/no-platform, and constants.
  for (const [label, deviceOpts] of [
    ['Apple Metal-3', { adapterInfo: { vendor: 'apple', architecture: 'metal-3' }, platformConfig: { platform: { id: 'apple-m3', detection: { vendor: 'apple' } } } }],
    ['AMD RDNA-3', { adapterInfo: { vendor: 'amd', architecture: 'rdna3' }, platformConfig: { platform: { id: 'amd-rdna3', detection: { vendor: 'amd' } } } }],
    ['no platform', { platformConfig: null }],
  ]) {
    setDevice(makeDevice(true, true), deviceOpts);

    // Path override upgrades at M>=64, N>=64, M*N>=98304, WGs>=32 (both transposeB=false and true).
    for (const transposeB of [false, true]) {
      for (const [M, N] of [[96, 1024], [1024, 96], [65, 1536], [1536, 65], [64, 1985], [523, 256], [268, 1536]]) {
        const sel = selectMatmulVariantAndFlags(
          'run', M, N, 256, 'f32', 'f32', transposeB, 'f32',
          { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f32Path }
        );
        assert.equal(sel.variant, 'f32_tiled', `${label}: path M=${M}, N=${N}, tb=${transposeB} -> f32_tiled`);
      }
    }

    // Path override stays f32 on decode M=1/M=64, M<64, N<64, WGs<32, and MN<98304 (65x1024, 1024x65, 95x1024, 1024x95).
    for (const [M, N, phaseOverride] of [
      [1, 6144, 'decode'],
      [64, 1985, 'decode'],
      [63, 6144, 'prefill'],
      [2048, 16, 'prefill'],
      [64, 1984, 'prefill'],
      [268, 256, 'prefill'],
      [65, 1024, 'prefill'],
      [1024, 65, 'prefill'],
      [95, 1024, 'prefill'],
      [1024, 95, 'prefill'],
    ]) {
      const sel = selectMatmulVariantAndFlags(
        'run', M, N, 256, 'f32', 'f32', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, phaseOverride, kernelPath: f32Path }
      );
      assert.equal(sel.variant, 'f32', `${label}: path M=${M}, N=${N} (${phaseOverride}) -> f32`);
    }

    // Path override stays f32 when step.constants or options.constants are set.
    const stepOpts = { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f32PathWithStepConstants };
    const withStepConst = selectMatmulVariantAndFlags(
      'run', 523, 6144, 256, 'f32', 'f32', true, 'f32', stepOpts
    );
    assert.equal(withStepConst.variant, 'f32', `${label}: path step.constants must keep f32`);
    assert.deepEqual(resolveMatmulConstants(stepOpts, 'prefill'), { TILE_SIZE: 8 });

    const withOptConst = selectMatmulVariantAndFlags(
      'run', 523, 6144, 256, 'f32', 'f32', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f32Path, constants: { TILE_SIZE: 8 } }
    );
    assert.equal(withOptConst.variant, 'f32', `${label}: path options.constants must keep f32`);

    // Auto route upgrades at M>=64, N>=64, WGs>=32 and respects boundaries + options.constants.
    const autoWin = selectMatmulVariantAndFlags(
      'run', 523, 256, 256, 'f32', 'f32', true, 'f32', {}
    );
    assert.equal(autoWin.variant, 'f32_tiled', `${label}: auto 523x256 -> f32_tiled`);

    const autoBoundary31 = selectMatmulVariantAndFlags(
      'run', 64, 1984, 256, 'f32', 'f32', true, 'f32', {}
    );
    assert.equal(autoBoundary31.variant, 'f32', `${label}: auto 64x1984 (31 WGs) -> f32`);

    const autoBoundary32 = selectMatmulVariantAndFlags(
      'run', 64, 1985, 256, 'f32', 'f32', false, 'f32', {}
    );
    assert.equal(autoBoundary32.variant, 'f32_tiled', `${label}: auto 64x1985 tb=0 (32 WGs) -> f32_tiled`);

    const autoNarrowN = selectMatmulVariantAndFlags(
      'run', 2048, 16, 256, 'f32', 'f32', true, 'f32', {}
    );
    assert.equal(autoNarrowN.variant, 'f32', `${label}: auto 2048x16 narrow-N -> f32`);

    const autoConst = selectMatmulVariantAndFlags(
      'run', 523, 6144, 256, 'f32', 'f32', true, 'f32', { constants: { TILE_SIZE: 8 } }
    );
    assert.equal(autoConst.variant, 'f32', `${label}: auto options.constants -> f32`);

    // Explicit phaseOverride='decode' with large M must NOT upgrade to f32_tiled.
    const autoLargeMDecode = selectMatmulVariantAndFlags(
      'run', 64, 1985, 1536, 'f32', 'f32', true, 'f32', { phaseOverride: 'decode' }
    );
    assert.equal(autoLargeMDecode.variant, 'f32', `${label}: auto M=64 phaseOverride=decode -> f32`);
  }

  console.log('matmul-f32-tiled-selection.test: ok');
} finally {
  setDevice(null, { platformConfig: null });
}
