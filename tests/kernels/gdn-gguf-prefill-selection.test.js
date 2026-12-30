import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { resolveGatedDeltaNormGateKernel } from '../../src/gpu/kernels/gated-delta-norm-gate.js';
import { supportsNumberedSubgroups, supportsSubgroupPartitions } from '../../src/gpu/kernels/kernel-geometry.js';

// Real rule consumer and wrapper validation; mock device stops before allocation.
const select = context => resolveGatedDeltaNormGateKernel('gated_delta_recurrent', 'gatedDeltaRecurrent',
  'scalarVariant', { inputDtype: 'f32', normGateActivation: 'silu', ...context });
assert.equal(select({ sourceLayout: 'gguf-v1', useRegisterPrefill: false }).variant, 'gguf_f32');
assert.equal(select({ sourceLayout: 'gguf-v1', useRegisterPrefill: true }).variant, 'gguf_register_prefill');
assert.equal(select({ sourceLayout: 'gguf-v1', useRegisterPrefill: true, useSubgroupLanes: true }).variant, 'gguf_lanes_prefill');
assert.equal(select({ sourceLayout: 'gguf-v1', useRegisterPrefill: true, useSubgroupLanes: true }).entryPoint, 'main_gguf');
assert.equal(select({ sourceLayout: 'hf', useRegisterPrefill: true }).variant, 'register_prefill');
assert.equal(select({ sourceLayout: 'hf', useRegisterPrefill: false }).variant, 'default');
assert.equal(select({ sourceLayout: 'hf', useRegisterPrefill: true, useSubgroupLanes: true }).variant, 'lanes_prefill');
assert.equal(select({ sourceLayout: 'hf', useRegisterPrefill: true, useSubgroupLanes: true }).entryPoint, 'main');

const WAVE32_DEVICE = { hasSubgroups: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 } };
const RDNA3_DEVICE = { hasSubgroups: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 64 } };
const WAVE64_DEVICE = { hasSubgroups: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo: { subgroupMinSize: 64, subgroupMaxSize: 64 } };
const INTEL_DEVICE = { hasSubgroups: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo: { subgroupMinSize: 8, subgroupMaxSize: 32 } };
assert.equal(supportsNumberedSubgroups(WAVE32_DEVICE, 32), true);
assert.equal(supportsNumberedSubgroups(RDNA3_DEVICE, 32), false);
assert.equal(supportsNumberedSubgroups(WAVE64_DEVICE, 32), false);
assert.equal(supportsSubgroupPartitions(WAVE32_DEVICE, 32), true);
assert.equal(supportsSubgroupPartitions(RDNA3_DEVICE, 32), true);
assert.equal(supportsSubgroupPartitions(WAVE64_DEVICE, 32), true);
assert.equal(supportsSubgroupPartitions(INTEL_DEVICE, 32), false);
assert.equal(supportsSubgroupPartitions({ hasSubgroups: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo: { subgroupMinSize: 16, subgroupMaxSize: 32 } }, 32), false);
assert.equal(supportsSubgroupPartitions({ hasSubgroups: true, wgslLanguageFeatures: [], adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 64 } }, 32), false);
assert.equal(supportsSubgroupPartitions({ hasSubgroups: false, wgslLanguageFeatures: ['subgroup_id'], adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 } }, 32), false);

const target = new URL('../../src/gpu/kernels/linear-attention-core.js', import.meta.url).href;
globalThis.GPUBuffer = class { size = 4 * 4 * 128 * 128; };
globalThis.GPUShaderStage = { COMPUTE: 4 };
const modulesSeen = [];
const recurrentPipelines = [];
globalThis.gdnSelectionProbe = {
  capabilities: null,
  module(name) { modulesSeen.push(name); return { name }; },
  device: { createComputePipeline(descriptor) {
    if (descriptor.label.startsWith('linear_attention_recurrent_pipeline')) {
      recurrentPipelines.push({
        label: descriptor.label,
        entryPoint: descriptor.compute.entryPoint,
        module: descriptor.compute.module.name,
        workgroupSize: descriptor.compute.constants?.WORKGROUP_SIZE ?? null,
      });
      throw Error('selected recurrent pipeline');
    }
    return {};
  } },
};
const modules = {
  '../device.js': 'export const getDevice = () => gdnSelectionProbe.device; export const getKernelCapabilities = () => gdnSelectionProbe.capabilities;',
  './shader-source-scope.js': 'export const getShaderScopeCacheKey = () => 0; export const isShaderAllowedInActiveScope = () => true;',
  './shader-cache.js': 'export const getShaderModule = async (_device, name) => gdnSelectionProbe.module(name);',
  './pipeline-cache.js': 'export const getOrCreateBindGroupLayout = () => ({}); export const getOrCreatePipelineLayout = () => ({});',
  '../../memory/buffer-pool.js': 'export const acquireBuffer = () => { throw Error("unexpected allocation"); }; export const releaseBuffer = () => {};',
};
const hooks = registerHooks({ resolve(specifier, context, next) {
  if (context.parentURL === target && modules[specifier]) return { url: `data:text/javascript,${encodeURIComponent(modules[specifier])}`, shortCircuit: true };
  return next(specifier, context);
} });
try {
  const { runLinearAttentionCoreGPU } = await import(target);
  const tensor = { buffer: new GPUBuffer(), dtype: 'f32' };
  const state = { sourceLayout: 'gguf-v1', numKHeads: 2, numVHeads: 4, headKDim: 128, headVDim: 128,
    qSize: 256, kSize: 256, valueDim: 512, convDim: 1024, convKernelSize: 4, qRep: 2,
    normMode: 'shared', rmsNormEps: 1e-6, recurrentStatePrecision: 'f32', recurrentStateComponents: 1 };
  for (const key of ['convWeightGPU', 'convStateGPU', 'recurrentStateGPU', 'dtBiasGPU', 'aLogGPU', 'normWeightGPU']) state[key] = new GPUBuffer();
  const session = { useLinearAttentionRegisterPrefill: true, useLinearAttentionRegisterDecode: false, useLinearAttentionFusedDecodeCore: false };
  const options = { numTokens: 3, outputDtype: 'f32', normGateActivation: 'silu', qkL2NormEps: 1e-6, runtimeSession: session };
  const run = (layer = state, opts = options, input = tensor) => runLinearAttentionCoreGPU(input, tensor, tensor, tensor, layer, opts);
  for (const patch of [{ headKDim: 64 }, { headVDim: 129 }, { recurrentStatePrecision: 'two-f32', recurrentStateComponents: 2 },
    { numKHeads: 0 }, { numKHeads: 3 }, { qSize: 128 }, { kSize: 128 }, { convDim: 1023 }, { valueDim: 511 }]) {
    await assert.rejects(() => run({ ...state, ...patch }), /registered head width|storage layout|scalar F32|declared Q\/K\/V geometry/);
  }
  await assert.rejects(() => run(state, { ...options, numTokens: 2.5 }), /numTokens to be a positive safe integer/);
  await assert.rejects(() => run(state, options, { ...tensor, dtype: 'f16' }), /scalar F32/);
  await assert.rejects(() => run(state, options, { ...tensor, precision: 'two-f32' }), /scalar F32/);
  await assert.rejects(() => run(state, { ...options, normGateActivation: 'relu' }), /requires the resolved linear-attention norm-gate activation/);
  await assert.rejects(() => run(state, { ...options, numTokens: 1, runtimeSession: { ...session, useLinearAttentionFusedDecodeCore: true } }),
    /no fused decode core/);
  assert.equal(modulesSeen.length, 0, 'all invalid requests rejected before shader preparation');
  await assert.rejects(() => run(state, { ...options, normGateActivation: 'sigmoid' }), /selected recurrent pipeline/);
  assert(modulesSeen.includes('gated_delta_recurrent_gguf_register_prefill_sigmoid_gate.wgsl'));
  // Sigmoid norm-gate stays on gguf_register_prefill_sigmoid even on subgroup-lane devices.
  modulesSeen.length = 0;
  recurrentPipelines.length = 0;
  gdnSelectionProbe.capabilities = RDNA3_DEVICE;
  await assert.rejects(() => run(state, { ...options, normGateActivation: 'sigmoid' }), /selected recurrent pipeline/);
  assert.equal(recurrentPipelines.at(-1)?.module, 'gated_delta_recurrent_gguf_register_prefill_sigmoid_gate.wgsl');
  assert.equal(recurrentPipelines.at(-1)?.entryPoint, 'main');
  // Recovery acceptance stays off gguf_lanes_prefill even on subgroup-lane devices.
  modulesSeen.length = 0;
  recurrentPipelines.length = 0;
  gdnSelectionProbe.capabilities = RDNA3_DEVICE;
  const mockRecorder = { getEncoder() { return {}; }, trackTemporaryBuffer() {} };
  await assert.rejects(
    () => run(state, { ...options, recorder: mockRecorder, recoveryAcceptance: { buffer: new GPUBuffer() } }),
    /selected recurrent pipeline/
  );
  assert.equal(recurrentPipelines.at(-1)?.module, 'gated_delta_recurrent_gguf_register_prefill.wgsl');
  assert.equal(recurrentPipelines.at(-1)?.entryPoint, 'main');
  // Register decode runs the GGUF register program at one token; register prefill alone does not.
  // Wave32 (32..32) and RDNA-3 (32..64) devices select gguf_lanes_prefill / lanes_prefill for
  // multi-token SiLU prefill, while null and Intel (8..32) stay on register_prefill.
  for (const [capabilities, supportsLanes] of [
    [null, false],
    [INTEL_DEVICE, false],
    [WAVE32_DEVICE, true],
    [RDNA3_DEVICE, true],
  ]) {
    for (const [sourceLayout, enabled, numTokens, decode, expectedVariant] of [
      ['gguf-v1', true, 3, false, supportsLanes ? 'gguf_lanes_prefill' : 'gguf_register_prefill'],
      ['gguf-v1', false, 3, false, 'gguf_f32'],
      ['gguf-v1', true, 1, false, 'gguf_f32'],
      ['gguf-v1', false, 1, true, 'gguf_register_prefill'],
      ['hf', true, 3, false, supportsLanes ? 'lanes_prefill' : 'register_prefill'],
    ]) {
      modulesSeen.length = 0;
      recurrentPipelines.length = 0;
      gdnSelectionProbe.capabilities = capabilities;
      await assert.rejects(() => run({ ...state, sourceLayout }, { ...options, numTokens, runtimeSession: { ...session,
        useLinearAttentionRegisterPrefill: enabled, useLinearAttentionRegisterDecode: decode } }), /selected recurrent pipeline/);
      const expected = select({
        sourceLayout,
        useRegisterPrefill: expectedVariant !== 'gguf_f32' && expectedVariant !== 'default',
        useSubgroupLanes: expectedVariant === 'gguf_lanes_prefill' || expectedVariant === 'lanes_prefill',
      });
      assert.equal(expected.variant, expectedVariant);
      assert.equal(recurrentPipelines.at(-1)?.module, expected.shaderFile);
      assert.equal(recurrentPipelines.at(-1)?.entryPoint, expected.entryPoint);
      assert.equal(recurrentPipelines.at(-1)?.workgroupSize, expected.workgroupSize[0]);
      if (expectedVariant === 'gguf_lanes_prefill' || expectedVariant === 'lanes_prefill') {
        assert.equal(expected.workgroupSize[0], 128);
        assert.equal(expected.variantMetadata?.valueSliceWidth, 32);
        assert.equal(Math.ceil(state.headVDim / expected.variantMetadata.valueSliceWidth), 4);
      }
    }
  }
} finally {
  hooks.deregister(); delete globalThis.gdnSelectionProbe;
}
console.log('gdn-gguf-prefill-selection: opt-in, source-layout, state/geometry rejection, subgroup-lane selection and decode isolation passed (mock GPU)');
