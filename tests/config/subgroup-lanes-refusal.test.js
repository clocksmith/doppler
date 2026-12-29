import assert from 'node:assert/strict';
import { setDevice } from '../../src/gpu/device.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { validateAttentionVariant } from '../../src/gpu/kernels/attention/plan.js';
import { selectMatmulVariantAndFlags } from '../../src/gpu/kernels/matmul-selection.js';
import { recordFusedFFN } from '../../src/gpu/kernels/fused_ffn.js';
import { recordAttention } from '../../src/gpu/kernels/attention.js';
import { resolveKernelPathState } from '../../src/inference/pipelines/text/loading/model-load.js';
import { resolveRecordedAttentionDispatch } from '../../src/inference/pipelines/text/attention/interpreter/immediate.js';
import { runQsaIndexedAttention } from '../../src/inference/pipelines/text/indexed-attention/attention-runner.js';

// Three kernels add up over a fixed number of subgroup lanes. On a GPU with smaller subgroups one gives wrong
// sums and two return without writing, so the library has to refuse them before it allocates or dispatches.
const REACHED = new Error('the lanes were accepted');
const fakeDevice = { features: new Set(['subgroups']), limits: { maxComputeWorkgroupStorageSize: 32768 },
  createBindGroup() {}, createBuffer() { throw REACHED; }, createShaderModule() { throw REACHED; } };
const buffer = { size: 65536, __dopplerFakeGPUBuffer: true };

const step = { op: 'q_proj', phase: 'decode', kernel: 'fused_matmul_q4_metal_simd16.wgsl', entry: 'main', precision: { inputDtype: 'f32', outputDtype: 'f32' } };
const kernelPath = { id: 'lanes', activationDtype: 'f32', kvDtype: 'f32', prefill: { steps: [step] }, decode: { steps: [step] } };

const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
Object.defineProperty(globalThis, 'navigator', {
  configurable: true,
  value: { gpu: { wgslLanguageFeatures: new Set(['subgroup_id']) } },
});

try {
const kernels = [
  { name: 'attention decode_gqa_splitk', lanes: 8, call(adapterInfo) {
    validateAttentionVariant('decode_gqa_splitk', true, false, false, { hasSubgroups: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo }, 256, 100, 10464);
  } },
  { name: 'matmul q4_fused_metal_simd16', lanes: 16, call() {
    const { variant } = selectMatmulVariantAndFlags('record', 1, 32, 256, 'f32', 'q4k', true, 'f32', { role: 'q_proj', layerIdx: 0, kernelPath });
    assert.equal(variant, 'q4_fused_metal_simd16');
  } },
  // With and without constants of the caller: the kernel's own are 16 lanes.
  ...[undefined, { WORKGROUP_SIZE: 256, COLS_PER_WG: 16, THREADS_PER_COL: 16 }].map((pipelineConstants) => ({
    name: `fused_ffn q4k_metal_simd16, ${pipelineConstants ? 'the caller\'s' : 'no'} constants`, lanes: 16, async call() {
      const input = createTensor(buffer, 'f32', [1, 256], 'lanes-input');
      const weight = createWeightBuffer(buffer, 'q4k', 'row', [32, 256], 'lanes-weight');
      await recordFusedFFN({ device: fakeDevice }, input, weight, weight, 256, 32, {
        batchSize: 1, activation: 'silu', swigluLimit: null, variant: 'q4k_metal_simd16', pipelineConstants }).catch((error) => {
        if (/partitions/.test(error.message)) throw error;
        assert.match(error.message, /the lanes were accepted/);
      });
    } })),
];

for (const { name, lanes, call } of kernels) {
  for (const [min, max] of [[4, 64], [lanes / 2, lanes / 2], [lanes / 2, lanes], [lanes, lanes], [lanes, lanes * 2], [64, 64]]) {
    const adapterInfo = { vendor: 'test', subgroupMinSize: min, subgroupMaxSize: max };
    setDevice(fakeDevice, { platformConfig: null, adapterInfo });
    const run = async () => call(adapterInfo);
    if (min >= lanes) await assert.doesNotReject(run(), `${name} on subgroups of ${min} to ${max}`);
    else await assert.rejects(run(), new RegExp(`requires subgroup partitions of ${lanes} lanes; adapter range ${min}\\.\\.${max}`), `${name} on subgroups of ${min} to ${max}`);
  }
}

// decode_gqa_splitk requires exact 10,464 B shared memory (q_sh 8192 + p_sh 2048 + m/l/c 96 + sg_red 128)
// and both entry points share the module-level `requires subgroup_id;` declaration.
{
  const okCaps = { hasSubgroups: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo: { vendor: 'test', subgroupMinSize: 8, subgroupMaxSize: 32 } };
  assert.equal(validateAttentionVariant('decode_gqa_splitk', true, false, false, okCaps, 256, 100, 10464), 'decode_gqa_splitk');
  assert.throws(() => validateAttentionVariant('decode_gqa_splitk', true, false, false, okCaps, 256, 100, 10463), /shared >= 10464/);
  assert.throws(() => validateAttentionVariant('decode_gqa_splitk_combine', true, false, false, { ...okCaps, wgslLanguageFeatures: [] }, 256, 100, 10464), /unsupported GPU features/);
}

// A path may name a kernel that its model never runs. Every attention layer of Qwen 3.8 Flash-Next takes the
// indexed route, and its path names decode_gqa_splitk for all of them. On 4 lanes (below decode_gqa_splitk's
// 8-lane partition minimum) the path has to load, and such a layer has to reach the indexed kernel.
const adapterInfo = { vendor: 'test', subgroupMinSize: 4, subgroupMaxSize: 4 };
setDevice(fakeDevice, { platformConfig: null, adapterInfo });
const named = { op: 'attention', phase: 'decode', section: 'layer', kernel: 'attention_decode_gqa_splitk.wgsl', entry: 'main',
  precision: { inputDtype: 'f32', outputDtype: 'f32', kvDtype: 'f32' } };
const namesIt = { id: 'names-the-split-kernel', name: 'names-the-split-kernel', activationDtype: 'f32', outputDtype: 'f32', kvDtype: 'f32',
  decode: { steps: [named] }, prefill: { steps: [named] }, layerOverrides: [{ layers: [3], steps: [named] }] };
const session = { compute: { defaults: { activationDtype: 'f32', mathDtype: 'f32', accumDtype: 'f32', outputDtype: 'f32' } }, kvcache: { kvDtype: 'f32' } };
const { resolvedKernelPath } = resolveKernelPathState({ manifest: { modelId: 'names-it', inference: { session } }, modelConfig: { kernelPath: null },
  runtimeConfig: { inference: { kernelPath: namesIt, session, compute: { activationDtype: 'f32' } } },
  kernelCapabilities: { hasSubgroups: true, hasF16: true, wgslLanguageFeatures: ['subgroup_id'], adapterInfo } });
assert.equal(resolvedKernelPath.decode.steps[0].kernel, named.kernel);

const cached = { __dopplerFakeGPUBuffer: true, size: 32 * 2 * 256 * 4 };
const held = (width) => ({ buffer: cached, dtype: 'f32', shape: [1, width] });
const kvState = { kvLayout: 'contiguous', kvStart: 0, kvLenForAttention: 32, startPosForMask: 31, coldQuantMode: 'none', cachedK: cached, cachedV: cached, hasCache: true };
const heads = { numHeads: 24, numKVHeads: 2, headDim: 256, numTokens: 1, layerIdx: 3 };
const layer = (qsa) => ({ ...heads, attentionActivationDtype: 'f32', attentionPrecisionContract: { resolvedKvCacheDtype: 'f32' }, attentionKernelPath: resolvedKernelPath,
  config: { ...heads, hiddenSize: 2560, currentSeqLen: 31, queryScale: 1, causalAttention: true, attentionOutputGate: false },
  input: held(2560), normed: held(2560), isPrefill: false, hiddenSize: 2560, kvCacheDtype: 'f32', kvState, kTensor: held(512), vTensor: held(512), qTensor: held(6144),
  matmulOutputDtype: 'f32', oProjInputDtype: 'f32', oProjOutputDtype: 'f32', layerWeights: {}, runtimeSession: {},
  state: { kvCache: { kvDtype: 'f32' }, qsa, observationContext: { receiptPolicy: 'off' }, stats: {} } });
// Memory is there, so that the indexed layer stops at its shader and not before.
fakeDevice.createBuffer = ({ size, label }) => ({ size, label, destroy() {}, __dopplerFakeGPUBuffer: true });
const selection = { layerIdx: 3, numTokens: 1, visibleRows: 32, selection: cached, meta: cached, maxSelected: 32 };
const indexed = layer(selection);
assert.equal(resolveRecordedAttentionDispatch(indexed).attentionKernelVariant, 'qsaIndexed');
await assert.rejects(runQsaIndexedAttention({ device: fakeDevice }, { ...indexed, cachedKTensor: held(512), cachedVTensor: held(512), cachedKDtype: 'f32', cachedVDtype: 'f32',
  attnScale: 1 / 16, attnSoftcap: 0, effectiveSlidingWindow: null, causalForAttention: true }), /attention_indexed.*the lanes were accepted/);
// The same layer without a selection takes the ordinary route, where the kernel is refused.
assert.equal(resolveRecordedAttentionDispatch(layer(null)).attentionKernelVariant, 'contiguous');
await assert.rejects(recordAttention({ device: fakeDevice }, ...[6144, 512, 512].map(held), null, 24, 256, { seqLen: 1, kvLen: 32, numKVHeads: 2, causal: true,
  startPos: 31, scale: 1 / 16, kvLayout: 'contiguous', kernelPath: resolvedKernelPath, layerIdx: 3 }), /requires subgroup partitions of 8 lanes/);
} finally {
  setDevice(null);
  if (originalNavigator) Object.defineProperty(globalThis, 'navigator', originalNavigator);
  else delete globalThis.navigator;
}
console.log('subgroup-lanes-refusal: ok');
