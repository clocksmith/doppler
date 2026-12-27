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

// Loads a model as far as its tokenizer, which is missing, and returns the inference
// settings that the load resolved. No GPU and no weights.
export async function resolveLoadedInference(manifest, runtimeConfig = {}) {
  const pipeline = new InferencePipeline();
  await pipeline.initialize({ gpu: { device }, storage: { loadTokenizerJson: async () => null }, runtimeConfig });
  await assert.rejects(pipeline.loadModel(manifest), /load phase "tokenizer" failed/);
  return pipeline.runtimeConfig.inference;
}
