import assert from 'node:assert/strict';
import { InferencePipeline } from '../../src/inference/pipelines/text/pipeline.js';

const device = {
  features: new Set(),
  limits: { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 20 },
  lost: new Promise(() => {}),
  queue: { submit() {}, async onSubmittedWorkDone() {} },
  createBuffer: ({ size, usage }) => ({ size, usage, destroy() {} }),
  createBindGroup: (descriptor) => descriptor,
};

// The device above has no features, so every model is widened to 32-bit formats on it. On this
// one a load keeps the formats that its manifest or its caller names.
export const capableDevice = {
  ...device,
  features: new Set(['shader-f16', 'subgroups']),
  limits: { maxStorageBufferBindingSize: 2 ** 32 - 4, maxBufferSize: 2 ** 32 },
  adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 },
};

// Loads a model as far as its tokenizer, which is missing, and returns the inference
// settings that the load resolved. No GPU and no weights.
export async function resolveLoadedInference(manifest, runtimeConfig = {}, gpuDevice = device) {
  const pipeline = new InferencePipeline();
  await pipeline.initialize({ gpu: { device: gpuDevice }, storage: { loadTokenizerJson: async () => null }, runtimeConfig });
  await assert.rejects(pipeline.loadModel(manifest), /load phase "tokenizer" failed/);
  return pipeline.runtimeConfig.inference;
}
