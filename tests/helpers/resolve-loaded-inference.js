import assert from 'node:assert/strict';
import { parseManifest } from '../../src/formats/rdrr/parsing.js';
import { restorePipelineContexts } from '../../src/inference/pipelines/context.js';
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
// settings that the load resolved. No GPU and no weights. gpuVendor is what the adapter reports,
// and after a slash its architecture: "intel/xe-2lpg".
export async function resolveLoadedInference(manifest, runtimeConfig = {}, gpuDevice = device, gpuVendor = null) {
  const pipeline = new InferencePipeline();
  const [vendor, architecture = ''] = gpuVendor?.split('/') ?? [];
  const gpu = { device: gpuDevice, ...(vendor ? { adapterInfo: { ...gpuDevice.adapterInfo, vendor, architecture } } : {}) };
  await pipeline.initialize({ gpu, storage: { loadTokenizerJson: async () => null }, runtimeConfig });
  try {
    await assert.rejects(pipeline.loadModel(manifest), /load phase "tokenizer" failed/);
    return pipeline.runtimeConfig.inference;
  } finally {
    // Otherwise the next load without settings of its own would get the ones of this load.
    restorePipelineContexts(pipeline);
  }
}

// Why the library refuses this manifest, as far as the tokenizer: loaded as load(name) does it,
// without any settings (null), and with empty ones. An empty list means that it is accepted.
export async function findLoadRefusals(manifestText) {
  const refusals = [];
  for (const [label, settings] of [['plain', null], ['with empty settings', {}]]) {
    try {
      await resolveLoadedInference(parseManifest(manifestText), settings, capableDevice);
    } catch (error) {
      refusals.push(`${label}: ${error.message.slice(0, 400)}`);
    }
  }
  return refusals;
}
