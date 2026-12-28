import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

globalThis.GPUBufferUsage ??= { COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 };
globalThis.GPUShaderStage ??= { COMPUTE: 0x2 };

const { setDevice } = await import('../../src/gpu/device.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');
const { destroyBufferPool } = await import('../../src/memory/buffer-pool.js');
const { recordFusedFFN, recordFusedFFNFromRMSNormStats } = await import('../../src/gpu/kernels/fused_ffn.js');
const { getKernelConfig, KERNEL_CONFIGS } = await import('../../src/gpu/kernels/kernel-configs.js');

// The recorder captures the bytes the kernel would upload. No device is opened.
const SWIGLU_LIMIT = 7.5;
const pipelineLabels = [];
const STOP = new Error('uniform captured');

function fakeDevice() {
  const pipeline = { getBindGroupLayout: () => ({}) };
  return {
    features: new Set(['shader-f16', 'subgroups']),
    limits: {
      maxStorageBufferBindingSize: 1 << 24, maxBufferSize: 1 << 24, maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupStorageSize: 16384, maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536, maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer: ({ size, usage, label }) => ({ size, usage, label, destroy() {}, __dopplerFakeGPUBuffer: true }),
    // Stop at the bind group: the uniform has been encoded by then.
    createBindGroup() { throw STOP; },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createComputePipeline: () => pipeline,
    createComputePipelineAsync: async (descriptor) => { pipelineLabels.push(descriptor.label); return pipeline; },
  };
}

const CASES = [
  { variant: 'multi', dtype: 'f32', input: 'f32', batch: 1, intermediate: 256 },
  { variant: 'default', dtype: 'f32', input: 'f32', batch: 1, intermediate: 2048 },
  { variant: 'batched', dtype: 'f32', input: 'f32', batch: 3, intermediate: 256 },
  { variant: 'f16', dtype: 'f16', input: 'f32', batch: 1, intermediate: 256 },
  { variant: 'f16_batched', dtype: 'f16', input: 'f32', batch: 3, intermediate: 256 },
  { variant: 'f16_native', dtype: 'f16', input: 'f16', batch: 1, intermediate: 256 },
  { variant: 'f16_native_batched', dtype: 'f16', input: 'f16', batch: 3, intermediate: 256 },
  { variant: 'q4k', dtype: 'q4k', input: 'f32', batch: 1, intermediate: 256 },
  { variant: 'q4k_batched', dtype: 'q4k', input: 'f32', batch: 3, intermediate: 256 },
  { variant: 'q4k_f16a', dtype: 'q4k', input: 'f16', batch: 1, intermediate: 256 },
  { variant: 'q4k_batched_f16a', dtype: 'q4k', input: 'f16', batch: 3, intermediate: 256 },
  { variant: 'q4k_metal_simd16', dtype: 'q4k', input: 'f32', batch: 1, intermediate: 256, override: true,
    constants: { COLS_PER_WG: 16, THREADS_PER_COL: 16 } },
  { variant: 'q4k_subgroup8', dtype: 'q4k', input: 'f32', batch: 1, intermediate: 256, override: true,
    constants: { COLS_PER_WG: 32, THREADS_PER_COL: 8 } },
];
const HIDDEN = 1152;

async function captureUniform(run, options) {
  let captured = null;
  const device = fakeDevice();
  destroyBufferPool();
  setDevice(device, {
    platformConfig: null,
    adapterInfo: { vendor: 'test', subgroupMinSize: 16, subgroupMaxSize: 32 },
  });
  const recorder = {
    device,
    createUniformBuffer(data, label) {
      captured = { label, bytes: new Uint8Array(data instanceof ArrayBuffer ? data.slice(0) : data.buffer.slice(0)) };
      return { size: captured.bytes.length, destroy() {}, __dopplerFakeGPUBuffer: true };
    },
  };
  await assert.rejects(run(recorder, options), (error) => error === STOP);
  setDevice(null);
  return captured;
}

function runFFN(entry) {
  return (recorder, options) => {
    const buffer = { size: 1 << 22, __dopplerFakeGPUBuffer: true };
    const weight = createWeightBuffer(buffer, entry.dtype, 'row', [entry.intermediate, HIDDEN], 'weight');
    const input = createTensor(buffer, entry.input, [entry.batch, HIDDEN], 'input');
    return recordFusedFFN(recorder, input, weight, weight, HIDDEN, entry.intermediate, {
      batchSize: entry.batch, activation: 'silu', alpha: 0.5, ...options,
      ...(entry.override ? { variant: entry.variant, pipelineConstants: entry.constants } : {}),
    });
  };
}

function runNormed(recorder, options) {
  const buffer = { size: 1 << 22, __dopplerFakeGPUBuffer: true };
  const weight = createWeightBuffer(buffer, 'q4k', 'row', [256, HIDDEN], 'weight');
  const norm = createWeightBuffer(buffer, 'f16', 'row', [HIDDEN], 'norm');
  const input = createTensor(buffer, 'f32', [3, HIDDEN], 'input');
  return recordFusedFFNFromRMSNormStats(recorder, input, buffer, norm, weight, weight, HIDDEN, 256, {
    batchSize: 3, activation: 'silu', alpha: 0.5, rmsNormWeightOffset: true, ...options,
  });
}

// Bytes uploaded before the layout moved to the registry; a disabled limit must not change them.
function previousBytes({ size, batch, intermediate, activation, blocks, normed }) {
  const view = new DataView(new ArrayBuffer(size));
  view.setUint32(0, batch, true);
  view.setUint32(4, HIDDEN, true);
  view.setUint32(8, intermediate, true);
  view.setFloat32(12, 0.5, true);
  view.setUint32(16, activation === 'silu' ? 0 : 1, true);
  if (blocks) view.setUint32(20, Math.ceil(HIDDEN / 256), true);
  if (normed) {
    view.setUint32(28, 1, true);
    view.setUint32(32, 1, true);
  }
  return new Uint8Array(view.buffer);
}

async function wgslUniformFields(config) {
  const source = await readFile(new URL(`../../src/gpu/kernels/${config.shaderFile}`, import.meta.url), 'utf8');
  const body = source.match(/struct Uniforms \{([\s\S]*?)\n\}/)[1].replace(/\/\/.*$/gm, '');
  // Every member is a 4-byte scalar, so WGSL offsets are the running index times four.
  return [...body.matchAll(/(\w+)\s*:\s*(u32|f32)\s*,/g)].map(([, name, type], index) => ({ name, type, offset: index * 4 }));
}

for (const entry of CASES) {
  const config = getKernelConfig('fused_ffn', entry.variant);
  const label = `fused_ffn/${entry.variant}`;
  for (const options of [
    { swigluLimit: null }, { swigluLimit: 0 }, { swigluLimit: SWIGLU_LIMIT, activation: 'gelu' },
  ]) {
    const { bytes } = await captureUniform(runFFN(entry), options);
    assert.deepEqual(bytes, previousBytes({
      size: 32, batch: entry.batch, intermediate: entry.intermediate,
      activation: options.activation ?? 'silu', blocks: entry.dtype === 'q4k', normed: false,
    }), `${label} bytes with no active limit`);
  }
  const { bytes } = await captureUniform(runFFN(entry), { swigluLimit: SWIGLU_LIMIT });
  assert.ok(pipelineLabels.at(-1)?.includes(entry.variant), `${label} selected ${pipelineLabels.at(-1)}`);
  const offset = config.uniforms.fields.find((field) => field.name === 'clamp_max').offset;
  assert.equal(new DataView(bytes.buffer).getFloat32(offset, true), SWIGLU_LIMIT, `${label} limit at byte ${offset}`);
  const expected = previousBytes({
    size: 32, batch: entry.batch, intermediate: entry.intermediate, activation: 'silu',
    blocks: entry.dtype === 'q4k', normed: false,
  });
  new DataView(expected.buffer).setFloat32(offset, SWIGLU_LIMIT, true);
  assert.deepEqual(bytes, expected, `${label} changes only the limit`);
}

{
  const args = { size: 48, batch: 3, intermediate: 256, activation: 'silu', blocks: true, normed: true };
  const disabled = await captureUniform(runNormed, { swigluLimit: null });
  assert.deepEqual(disabled.bytes, previousBytes(args));
  const limited = await captureUniform(runNormed, { swigluLimit: SWIGLU_LIMIT });
  const expected = previousBytes(args);
  new DataView(expected.buffer).setFloat32(24, SWIGLU_LIMIT, true);
  assert.deepEqual(limited.bytes, expected);
}

const covered = new Set([...CASES.map(({ variant }) => variant), 'q4k_normed', 'gate_up_gelu_gated_tiled_f16']);
for (const [variant, config] of Object.entries(KERNEL_CONFIGS.fused_ffn)) {
  assert.ok(covered.has(variant), `add fused_ffn/${variant} to this test`);
  assert.deepEqual(
    config.uniforms.fields.map(({ name, type, offset }) => ({ name, type, offset })),
    await wgslUniformFields(config),
    `fused_ffn/${variant} registry layout must match ${config.shaderFile}`
  );
}

destroyBufferPool();
console.log('fused-ffn-uniform-layout.test: ok');
