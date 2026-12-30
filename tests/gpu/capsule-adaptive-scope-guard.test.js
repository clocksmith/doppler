import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { setDevice } from '../../src/gpu/device.js';
import { getKernelConfig } from '../../src/gpu/kernels/kernel-configs.js';
import {
  createShaderSourceScope,
  isShaderAllowedInActiveScope,
  runWithShaderSourceScope,
} from '../../src/gpu/kernels/shader-source-scope.js';
import { clearShaderCaches, loadShaderSource } from '../../src/gpu/kernels/shader-cache.js';
import {
  selectMatmulKernel,
  selectMatmulVariantAndFlags,
} from '../../src/gpu/kernels/matmul-selection.js';
import { resolveAttentionPlan } from '../../src/gpu/kernels/attention/plan.js';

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

const APPLE_DEVICE_OPTS = {
  adapterInfo: { vendor: 'apple', architecture: 'metal-3' },
  platformConfig: {
    platform: {
      id: 'apple-m3',
      name: 'Apple M3 Series',
      detection: { vendor: 'apple', architecture: 'metal-3' },
    },
  },
};

function makeScopeForShaders(filenames) {
  const map = new Map();
  for (const filename of filenames) {
    map.set(filename, `// verified-capsule-source: ${filename}\n`);
  }
  return createShaderSourceScope(map);
}

async function assertAdaptiveScopeTriad({
  label,
  operation,
  pinnedVariant,
  upgradedVariant,
  select,
}) {
  const pinnedShader = getKernelConfig(operation, pinnedVariant).shaderFile;
  const upgradedShader = getKernelConfig(operation, upgradedVariant).shaderFile;
  assert.notEqual(
    pinnedShader,
    upgradedShader,
    `${label}: pinned and upgraded variants must map to distinct shader files`
  );

  // (a) No active scope: upgraded / adapted variant is selected.
  const unrestricted = select();
  assert.equal(unrestricted, upgradedVariant, `${label} (no scope): expected ${upgradedVariant}`);

  // (b) Restricted scope containing only the pinned shader: pinned variant kept and loadable.
  const pinnedOnlyScope = makeScopeForShaders([pinnedShader]);
  await runWithShaderSourceScope(pinnedOnlyScope, async () => {
    const selected = select();
    assert.equal(selected, pinnedVariant, `${label} (pinned-only scope): expected ${pinnedVariant}`);
    const selectedShader = getKernelConfig(operation, selected).shaderFile;
    assert.equal(
      await loadShaderSource(selectedShader),
      `// verified-capsule-source: ${pinnedShader}\n`,
      `${label} (pinned-only scope): loadShaderSource must succeed for kept shader`
    );
    await assert.rejects(
      loadShaderSource(upgradedShader),
      /outside the verified Capsule source closure/,
      `${label} (pinned-only scope): upgraded shader must remain outside closure`
    );
  });

  // (c) Scope containing both pinned and upgraded shaders: upgraded variant selected and loadable.
  const bothScope = makeScopeForShaders([pinnedShader, upgradedShader]);
  await runWithShaderSourceScope(bothScope, async () => {
    const selected = select();
    assert.equal(selected, upgradedVariant, `${label} (both-shaders scope): expected ${upgradedVariant}`);
    const selectedShader = getKernelConfig(operation, selected).shaderFile;
    assert.equal(
      await loadShaderSource(selectedShader),
      `// verified-capsule-source: ${upgradedShader}\n`,
      `${label} (both-shaders scope): loadShaderSource must succeed for upgraded shader`
    );
  });
}

const f32Path = {
  id: 'capsule-f32-path',
  name: 'Capsule F32 Path',
  activationDtype: 'f32',
  decode: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f32.wgsl', entry: 'main' }] },
  prefill: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f32.wgsl', entry: 'main' }] },
};

const f16wF32aPath = {
  id: 'capsule-f16w-f32a-path',
  name: 'Capsule F16W F32A Path',
  activationDtype: 'f32',
  decode: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' }] },
  prefill: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f16w_f32a.wgsl', entry: 'main' }] },
};

const wideTilePath = {
  id: 'capsule-q4k-widetile-path',
  name: 'Capsule Q4K WideTile Path',
  activationDtype: 'f32',
  decode: { steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_multicol.wgsl', entry: 'main' }] },
  prefill: { steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main' }] },
};

const wideTileF16APath = {
  id: 'capsule-q4k-widetile-f16a-path',
  name: 'Capsule Q4K WideTile F16A Path',
  activationDtype: 'f16',
  decode: { steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_multicol_f16a.wgsl', entry: 'main' }] },
  prefill: { steps: [{ op: 'ffn_gate', kernel: 'fused_matmul_q4_widetile_f16a.wgsl', entry: 'main' }] },
};

const f16TiledPath = {
  id: 'capsule-f16-tiled-path',
  name: 'Capsule F16 Tiled Path',
  activationDtype: 'f16',
  decode: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f16.wgsl', entry: 'main' }] },
  prefill: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f16_tiled.wgsl', entry: 'main' }] },
};

const gemvPath = {
  id: 'capsule-gemv-path',
  name: 'Capsule GEMV Path',
  activationDtype: 'f32',
  decode: { steps: [{ op: 'ffn_gate', kernel: 'matmul_gemv.wgsl', entry: 'main' }] },
  prefill: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f32.wgsl', entry: 'main' }] },
};

const gemvF16APath = {
  id: 'capsule-gemv-f16a-path',
  name: 'Capsule GEMV F16A Path',
  activationDtype: 'f16',
  decode: { steps: [{ op: 'ffn_gate', kernel: 'matmul_gemv_f16a.wgsl', entry: 'main' }] },
  prefill: { steps: [{ op: 'ffn_gate', kernel: 'matmul_f16.wgsl', entry: 'main' }] },
};

function makeStreamingAttentionPath(shaderFile) {
  return {
    id: `capsule-streaming-${shaderFile}`,
    prefill: { steps: [{ op: 'attention', kernel: shaderFile, entry: 'main' }] },
    decode: { steps: [] },
  };
}

let nonStrictHooks = null;

try {
  // 0. Direct contract checks for isShaderAllowedInActiveScope.
  assert.equal(isShaderAllowedInActiveScope('matmul_f32_tiled.wgsl'), true);
  assert.equal(isShaderAllowedInActiveScope('nonexistent_shader.wgsl'), true);
  const directScope = makeScopeForShaders(['matmul_f32.wgsl']);
  await runWithShaderSourceScope(directScope, () => {
    assert.equal(isShaderAllowedInActiveScope('matmul_f32.wgsl'), true);
    assert.equal(isShaderAllowedInActiveScope('matmul_f32_tiled.wgsl'), false);
  });
  assert.equal(isShaderAllowedInActiveScope('matmul_f32_tiled.wgsl'), true);

  setDevice(makeDevice(true, true), APPLE_DEVICE_OPTS);

  // Site 1: path-override f32 -> f32_tiled
  await assertAdaptiveScopeTriad({
    label: 'Site 1: path-override f32 -> f32_tiled',
    operation: 'matmul',
    pinnedVariant: 'f32',
    upgradedVariant: 'f32_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 128, 2048, 256, 'f32', 'f32', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f32Path }
    ).variant,
  });

  // Site 2: path-override q4_fused_widetile -> q4_fused_prefill_tiled
  await assertAdaptiveScopeTriad({
    label: 'Site 2: path-override q4_fused_widetile -> q4_fused_prefill_tiled',
    operation: 'matmul',
    pinnedVariant: 'q4_fused_widetile',
    upgradedVariant: 'q4_fused_prefill_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath }
    ).variant,
  });

  // Site 3: path-override q4_fused_widetile_f16a -> q4_fused_prefill_tiled_f16a
  await assertAdaptiveScopeTriad({
    label: 'Site 3: path-override q4_fused_widetile_f16a -> q4_fused_prefill_tiled_f16a',
    operation: 'matmul',
    pinnedVariant: 'q4_fused_widetile_f16a',
    upgradedVariant: 'q4_fused_prefill_tiled_f16a',
    select: () => selectMatmulVariantAndFlags(
      'run', 256, 2048, 2048, 'f16', 'q4k', true, 'f16',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTileF16APath }
    ).variant,
  });

  // Site 4: path-override f16_tiled -> f16 adaptive fallback at M <= tiledPrefillMinRows
  await assertAdaptiveScopeTriad({
    label: 'Site 4: path-override f16_tiled -> f16 adaptive fallback',
    operation: 'matmul',
    pinnedVariant: 'f16_tiled',
    upgradedVariant: 'f16',
    select: () => selectMatmulVariantAndFlags(
      'run', 16, 1024, 1024, 'f16', 'f16', true, 'f16',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16TiledPath }
    ).variant,
  });

  // Site 5: path-override non-strict resolveGemvPathVariant (gemv and gemv_f16a)
  {
    const matmulSelectionUrl = new URL('../../src/gpu/kernels/matmul-selection.js?non-strict-scope-test=1', import.meta.url).href;
    const kernelPathLoaderUrl = new URL('../../src/config/kernel-path-loader.js', import.meta.url).href;
    const nonStrictLoaderSource = [
      `export { getKernelPathMatmulConstants, getKernelPathMatmulVariant } from ${JSON.stringify(kernelPathLoaderUrl)};`,
      'export function getKernelPathStrict() { return false; }',
    ].join('\n');
    nonStrictHooks = registerHooks({
      resolve(specifier, context, next) {
        if (context.parentURL === matmulSelectionUrl && specifier === '../../config/kernel-path-loader.js') {
          return {
            url: `data:text/javascript,${encodeURIComponent(nonStrictLoaderSource)}`,
            shortCircuit: true,
          };
        }
        return next(specifier, context);
      },
    });
    const { selectMatmulVariantAndFlags: selectNonStrict } = await import(matmulSelectionUrl);

    await assertAdaptiveScopeTriad({
      label: 'Site 5a: non-strict gemv -> gemv_subgroup_multicol',
      operation: 'matmul',
      pinnedVariant: 'gemv',
      upgradedVariant: 'gemv_subgroup_multicol',
      select: () => selectNonStrict(
        'run', 1, 1024, 1024, 'f32', 'f16', true, 'f32',
        { role: 'ffn_gate', layerIdx: 0, kernelPath: gemvPath }
      ).variant,
    });

    await assertAdaptiveScopeTriad({
      label: 'Site 5b: non-strict gemv_f16a -> gemv_subgroup_multicol_f16a',
      operation: 'matmul',
      pinnedVariant: 'gemv_f16a',
      upgradedVariant: 'gemv_subgroup_multicol_f16a',
      select: () => selectNonStrict(
        'run', 1, 1024, 1024, 'f16', 'f16', true, 'f16',
        { role: 'ffn_gate', layerIdx: 0, kernelPath: gemvF16APath }
      ).variant,
    });
  }

  // Site 6: attention path-override prefill_streaming* -> prefill* at seqLen <= 64
  for (const [label, pinnedVariant, upgradedVariant, kvDtype, qDtype, shaderFile] of [
    ['Site 6a: prefill_streaming -> prefill', 'prefill_streaming', 'prefill', 'f32', 'f32', 'attention_streaming.wgsl'],
    ['Site 6b: prefill_streaming_f16 -> prefill_f16', 'prefill_streaming_f16', 'prefill_f16', 'f16', 'f16', 'attention_streaming_f16.wgsl'],
    ['Site 6c: prefill_streaming_f16kv -> prefill_f16kv', 'prefill_streaming_f16kv', 'prefill_f16kv', 'f16', 'f32', 'attention_streaming_f16kv.wgsl'],
  ]) {
    const attentionPath = makeStreamingAttentionPath(shaderFile);
    await assertAdaptiveScopeTriad({
      label,
      operation: 'attention',
      pinnedVariant,
      upgradedVariant,
      select: () => resolveAttentionPlan(
        16, 16, 64, 4, kvDtype, qDtype, 32768,
        { hasSubgroups: true, hasF16: true }, 0, false, attentionPath
      ).variant,
    });
  }

  // Site 7: auto-select selectMatmulKernel f32 -> f32_tiled (direct, auto, and pinned-Q4 f32 fallthrough)
  await assertAdaptiveScopeTriad({
    label: 'Site 7a: direct selectMatmulKernel f32 -> f32_tiled',
    operation: 'matmul',
    pinnedVariant: 'f32',
    upgradedVariant: 'f32_tiled',
    select: () => selectMatmulKernel({
      outputDtype: 'f32',
      aDtype: 'f32',
      bDtype: 'f32',
      isPrefill: true,
      prefillRows: 128,
      prefillCols: 2048,
      transposeB: true,
    }),
  });

  await assertAdaptiveScopeTriad({
    label: 'Site 7b: auto selectMatmulVariantAndFlags f32 -> f32_tiled',
    operation: 'matmul',
    pinnedVariant: 'f32',
    upgradedVariant: 'f32_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 128, 2048, 256, 'f32', 'f32', true, 'f32', {}
    ).variant,
  });

  await assertAdaptiveScopeTriad({
    label: 'Site 7c: pinned-Q4 f32 fallthrough -> f32_tiled',
    operation: 'matmul',
    pinnedVariant: 'f32',
    upgradedVariant: 'f32_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 128, 2048, 256, 'f32', 'f32', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: wideTilePath }
    ).variant,
  });

  // Site 8: auto-select useWideTileQ4KPrefill q4_fused_widetile vs q4_fused_prefill_tiled
  await assertAdaptiveScopeTriad({
    label: 'Site 8: auto useWideTileQ4KPrefill q4_fused_widetile -> q4_fused_prefill_tiled',
    operation: 'matmul',
    pinnedVariant: 'q4_fused_widetile',
    upgradedVariant: 'q4_fused_prefill_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 128, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useWideTileQ4KPrefill: true }
    ).variant,
  });

  // Site 9: auto-select useTiledQ4KPrefill q4_fused_batched* -> q4_fused_prefill_tiled*
  await assertAdaptiveScopeTriad({
    label: 'Site 9a: auto useTiledQ4KPrefill f32 q4_fused_batched -> q4_fused_prefill_tiled',
    operation: 'matmul',
    pinnedVariant: 'q4_fused_batched',
    upgradedVariant: 'q4_fused_prefill_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 64, 6144, 1536, 'f32', 'q4k', true, 'f32',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    ).variant,
  });

  await assertAdaptiveScopeTriad({
    label: 'Site 9b: auto useTiledQ4KPrefill f32a/f16out q4_fused_batched_f16 -> q4_fused_prefill_tiled_f16',
    operation: 'matmul',
    pinnedVariant: 'q4_fused_batched_f16',
    upgradedVariant: 'q4_fused_prefill_tiled_f16',
    select: () => selectMatmulVariantAndFlags(
      'run', 16, 6144, 1536, 'f32', 'q4k', true, 'f16',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    ).variant,
  });

  await assertAdaptiveScopeTriad({
    label: 'Site 9c: auto useTiledQ4KPrefill f16a/f16out q4_fused_batched_f16a -> q4_fused_prefill_tiled_f16a',
    operation: 'matmul',
    pinnedVariant: 'q4_fused_batched_f16a',
    upgradedVariant: 'q4_fused_prefill_tiled_f16a',
    select: () => selectMatmulVariantAndFlags(
      'run', 16, 2048, 2048, 'f16', 'q4k', true, 'f16',
      { phaseOverride: 'prefill', useTiledQ4KPrefill: true }
    ).variant,
  });

  // Site 10: path-override f16w_f32a -> f16w_f32a_tiled
  await assertAdaptiveScopeTriad({
    label: 'Site 10: path-override f16w_f32a -> f16w_f32a_tiled',
    operation: 'matmul',
    pinnedVariant: 'f16w_f32a',
    upgradedVariant: 'f16w_f32a_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 64, 2048, 256, 'f32', 'f16', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f16wF32aPath }
    ).variant,
  });

  // Site 11: auto-select selectMatmulKernel f16w_f32a -> f16w_f32a_tiled (direct and via selectMatmulVariantAndFlags)
  await assertAdaptiveScopeTriad({
    label: 'Site 11a: direct selectMatmulKernel f16w_f32a -> f16w_f32a_tiled',
    operation: 'matmul',
    pinnedVariant: 'f16w_f32a',
    upgradedVariant: 'f16w_f32a_tiled',
    select: () => selectMatmulKernel({
      outputDtype: 'f32',
      aDtype: 'f32',
      bDtype: 'f16',
      isPrefill: true,
      prefillRows: 64,
      prefillCols: 2048,
      transposeB: true,
    }),
  });

  await assertAdaptiveScopeTriad({
    label: 'Site 11b: auto selectMatmulVariantAndFlags f16w_f32a -> f16w_f32a_tiled',
    operation: 'matmul',
    pinnedVariant: 'f16w_f32a',
    upgradedVariant: 'f16w_f32a_tiled',
    select: () => selectMatmulVariantAndFlags(
      'run', 64, 2048, 256, 'f32', 'f16', true, 'f32', {}
    ).variant,
  });

  // Dynamic scope re-read check in one process (proves scope is read per call, never stale-cached).
  {
    const selectF32 = () => selectMatmulVariantAndFlags(
      'run', 128, 2048, 256, 'f32', 'f32', true, 'f32',
      { role: 'ffn_gate', layerIdx: 0, phaseOverride: 'prefill', kernelPath: f32Path }
    ).variant;
    const attnPath = makeStreamingAttentionPath('attention_streaming.wgsl');
    const selectAttn = () => resolveAttentionPlan(
      16, 16, 64, 4, 'f32', 'f32', 32768,
      { hasSubgroups: true, hasF16: true }, 0, false, attnPath
    ).variant;

    assert.equal(selectF32(), 'f32_tiled');
    assert.equal(selectAttn(), 'prefill');

    const restricted = makeScopeForShaders(['matmul_f32.wgsl', 'attention_streaming.wgsl']);
    await runWithShaderSourceScope(restricted, async () => {
      assert.equal(selectF32(), 'f32');
      assert.equal(selectAttn(), 'prefill_streaming');
      assert.equal(await loadShaderSource('matmul_f32.wgsl'), '// verified-capsule-source: matmul_f32.wgsl\n');
      assert.equal(await loadShaderSource('attention_streaming.wgsl'), '// verified-capsule-source: attention_streaming.wgsl\n');
    });

    assert.equal(selectF32(), 'f32_tiled');
    assert.equal(selectAttn(), 'prefill');
  }

  console.log('capsule-adaptive-scope-guard.test: ok (contract doubles, not GPU execution)');
} finally {
  nonStrictHooks?.deregister();
  clearShaderCaches();
  setDevice(null, { platformConfig: null });
}
