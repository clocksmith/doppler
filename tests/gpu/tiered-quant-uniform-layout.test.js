import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

globalThis.GPUBufferUsage ??= { COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 };
globalThis.GPUShaderStage ??= { COMPUTE: 0x2 };

const { setDevice } = await import('../../src/gpu/device.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { destroyBufferPool } = await import('../../src/memory/buffer-pool.js');
const { recordAttentionTieredQuant } = await import('../../src/gpu/kernels/attention/tiered-quantized.js');
const { KERNEL_CONFIGS } = await import('../../src/gpu/kernels/kernel-configs.js');
const { buildTieredQuantAttentionOptions } = await import('../../src/inference/pipelines/text/attention/quant-options.js');

// The recorder captures the bytes the kernel would upload. No device is opened.
const STOP = new Error('uniform captured');
const pipeline = { getBindGroupLayout: () => ({}) };
const device = {
  features: new Set(['shader-f16', 'subgroups']),
  limits: {
    maxStorageBufferBindingSize: 1 << 24, maxBufferSize: 1 << 24, maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupStorageSize: 16384, maxStorageBuffersPerShaderStage: 16,
    maxUniformBufferBindingSize: 65536, maxComputeWorkgroupsPerDimension: 65535,
  },
  queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: () => Promise.resolve() },
  createBuffer: ({ size, usage, label }) => ({ size, usage, label, destroy() {}, __dopplerFakeGPUBuffer: true }),
  createBindGroup() { throw STOP; },
  createBindGroupLayout: () => ({}),
  createPipelineLayout: () => ({}),
  createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
  createComputePipeline: () => pipeline,
  createComputePipelineAsync: async () => pipeline,
};
const fakeBuffer = () => ({ size: 1 << 20, destroy() {}, __dopplerFakeGPUBuffer: true });

async function captureUniform(options) {
  let bytes = null;
  destroyBufferPool();
  setDevice(device, { platformConfig: null });
  const recorder = {
    device,
    createUniformBuffer(data) {
      bytes = new Uint8Array(data.slice(0));
      return fakeBuffer();
    },
  };
  const tensor = (dtype) => createTensor(fakeBuffer(), dtype, [1, 8, 64], 'tensor');
  await assert.rejects(recordAttentionTieredQuant(
    recorder, tensor('f32'), tensor('f16'), tensor('f16'),
    fakeBuffer(), fakeBuffer(), fakeBuffer(), fakeBuffer(), 8, 64, options
  ), (error) => error === STOP);
  return bytes;
}

const base = {
  seqLen: 1, coldLen: 384, hotLen: 256, numKVHeads: 4, scale: 0.125, causal: true, startPos: 512,
  attnSoftcap: 50, slidingWindow: 1024, hotWindow: 256, hotStart: 128, packedStride: 16,
};

// Bytes uploaded before the layout moved to the registry.
function previousBytes(size, options) {
  const view = new DataView(new ArrayBuffer(size));
  [8, options.numKVHeads, 64, options.coldLen, options.hotLen, options.seqLen].forEach((value, i) => view.setUint32(i * 4, value, true));
  view.setFloat32(24, options.scale, true);
  view.setUint32(28, options.causal ? 1 : 0, true);
  view.setUint32(32, options.startPos, true);
  view.setFloat32(36, options.attnSoftcap, true);
  view.setUint32(40, options.slidingWindow, true);
  view.setUint32(44, options.hotWindow, true);
  view.setUint32(48, options.hotStart, true);
  view.setUint32(52, options.packedStride, true);
  return new Uint8Array(view.buffer);
}

const shared = {
  rotationMatrixBuffer: fakeBuffer(), codebookCentroidsBuffer: fakeBuffer(),
};
const prodBuffers = {
  ...shared, residualKBuffer: fakeBuffer(), residualVBuffer: fakeBuffer(),
  residualNormsKBuffer: fakeBuffer(), residualNormsVBuffer: fakeBuffer(), qjlMatrixBuffer: fakeBuffer(),
};

for (const [mode, variant, buffers] of [
  ['int8', 'decode_tiered_int8_f16kv', {}],
  ['int4', 'decode_tiered_int4_f16kv', {}],
  ['turboquant', 'decode_tiered_turboquant_f16kv', shared],
]) {
  const size = KERNEL_CONFIGS.attention_tiered_quant[variant].uniforms.size;
  for (const options of [base, { ...base, attnSoftcap: null, slidingWindow: null, causal: false }]) {
    const bytes = await captureUniform({ ...options, ...buffers, mode });
    // The 60-byte structs used to be uploaded with four trailing zero bytes the shader cannot read.
    assert.deepEqual(bytes.subarray(0, size), previousBytes(size, options), `${mode} uniform bytes`);
    assert.ok(bytes.subarray(size).every((byte) => byte === 0));
  }
}

{
  const options = buildTieredQuantAttentionOptions({
    coldLen: 384, hotLen: 256, hotWindow: 256, hotStart: 128, coldPackedStride: 16,
    coldQuantMode: 'turboquant-prod', residualPackedStride: 2,
    rotationMatrixBuffer: shared.rotationMatrixBuffer, codebookCentroidsBuffer: shared.codebookCentroidsBuffer,
    residualKGPU: prodBuffers.residualKBuffer, residualVGPU: prodBuffers.residualVBuffer,
    residualNormsKGPU: prodBuffers.residualNormsKBuffer, residualNormsVGPU: prodBuffers.residualNormsVBuffer,
    qjlMatrixBuffer: prodBuffers.qjlMatrixBuffer,
  }, { seqLen: 1, numKVHeads: 4, causal: true, startPos: 512, slidingWindow: 1024, attnSoftcap: 50, scale: 0.125 });
  const bytes = await captureUniform(options);
  const field = KERNEL_CONFIGS.attention_tiered_quant.decode_tiered_turboquant_prod_f16kv.uniforms.fields
    .find(({ name }) => name === 'packed_stride_residual');
  const expected = previousBytes(64, base);
  new DataView(expected.buffer).setUint32(field.offset, 2, true);
  assert.deepEqual(bytes, expected, 'turboquant-prod carries the residual stride and nothing else changes');
}

setDevice(device, { platformConfig: null });
await assert.rejects(
  recordAttentionTieredQuant({ device }, { dtype: 'f32' }, {}, {}, null, null, null, null, 8, 64,
    { ...base, ...prodBuffers, mode: 'turboquant-prod' }),
  /requires residualPackedStride > 0/
);
setDevice(null);

for (const [variant, config] of Object.entries(KERNEL_CONFIGS.attention_tiered_quant)) {
  const source = await readFile(new URL(`../../src/gpu/kernels/${config.shaderFile}`, import.meta.url), 'utf8');
  const body = source.match(/struct Uniforms \{([\s\S]*?)\n\}/)[1].replace(/\/\/.*$/gm, '');
  // Every member is a 4-byte scalar, so WGSL offsets are the running index times four.
  const fields = [...body.matchAll(/(\w+)\s*:\s*(u32|f32)\s*,/g)].map(([, name, type], i) => ({ name, type, offset: i * 4 }));
  assert.deepEqual(config.uniforms.fields.map(({ name, type, offset }) => ({ name, type, offset })), fields,
    `attention_tiered_quant/${variant} registry layout must match ${config.shaderFile}`);
}

destroyBufferPool();
console.log('tiered-quant-uniform-layout.test: ok');
