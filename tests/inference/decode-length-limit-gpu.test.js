import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { writeTinyWindowedModel } from '../helpers/tiny-windowed-model.js';
import { bootstrapNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { getDevice, destroyDevice, getKernelCapabilities } from '../../src/gpu/device.js';
import { getBufferPool } from '../../src/memory/buffer-pool.js';
import { createKernelRegistry, KERNEL_CONFIGS } from '../../src/config/kernel-registry-contract.js';

// Without subgroups an answer is computed by a kernel that once had room for 2,048 keys. A
// full-attention layer reaches that; the answer then ended with an error.
// DOPPLER_LENGTH_LIMIT_MODEL_DIR runs the same on a real model file.
const CHUNKED = 'decode_chunked_f16kv';
const LIMIT = 2048;
assert.equal(KERNEL_CONFIGS.attention[CHUNKED].variantMetadata.maxKVLen, undefined);

await bootstrapNodeWebGPU();
const requestAdapter = globalThis.navigator?.gpu?.requestAdapter.bind(navigator.gpu);
if (requestAdapter) {
  navigator.gpu.requestAdapter = async (options) => {
    const adapter = await requestAdapter(options);
    const features = new Set([...(adapter?.features ?? [])].filter((name) => name !== 'subgroups'));
    return adapter && new Proxy(adapter, {
      get(target, key) {
        const value = key === 'features' ? features : Reflect.get(target, key, target);
        return typeof value === 'function' ? value.bind(target) : value;
      },
    });
  };
}
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready || !getKernelCapabilities().hasF16) {
  console.log(`decode-length-limit: skipped (${probe.ready ? 'no shader-f16' : probe.reason})`);
  process.exit(0);
}
assert.equal(getKernelCapabilities().hasSubgroups, false);
const { createPipeline } = await import('../../src/inference/pipelines/text.js');
const { createNodeFileArtifactStorageContext } = await import('../../src/storage/artifact-storage-context.js');

const given = process.env.DOPPLER_LENGTH_LIMIT_MODEL_DIR;
const files = given ? { directory: path.resolve(given), remove() {} }
  : await writeTinyWindowedModel({ slidingWindow: 512, maxSeqLen: LIMIT + 128 });
const manifest = JSON.parse(await fs.readFile(path.join(files.directory, 'manifest.json'), 'utf8'));

// Every decode layer reports its kernel and the number of keys it was given.
let seen = [];
const watch = (variant) => ({ id: `watch-${variant}`, validate: ({ uniforms }) => { seen.push(`${variant} ${uniforms.kvLen}`); } });
const open = (opened = manifest) => createPipeline(opened, {
  runtimeConfig: {},
  storage: createNodeFileArtifactStorageContext(pathToFileURL(files.directory).href, opened),
  kernelRegistry: createKernelRegistry({ validators: { attention: { [CHUNKED]: watch(CHUNKED) } } }),
});
const START = LIMIT - 8;
const STEPS = 24;
async function stepThrough(ids, start = START) {
  const pipeline = await open();
  try {
    const options = { useChatTemplate: false };
    await pipeline.prefillWithLogits('', { ...options, inputIds: ids.slice(0, start) });
    const steps = [];
    for (let end = start + 1; end <= START + STEPS; end += 1) {
      seen = [];
      const { logits } = await pipeline.decodeStepLogits(ids.slice(0, end), options);
      steps.push({ keys: end, logits: Float32Array.from(logits), layers: seen });
    }
    return steps;
  } finally {
    await pipeline.unload();
  }
}
const argmax = (values) => values.reduce((best, value, index) => (value > values[best] ? index : best), 0);
const furthest = (a, b) => a.reduce((max, value, i) => Math.max(max, Math.abs(value - b[i])), 0);

try {
  let ids;
  const pipeline = await open();
  try {
    ids = given
      ? Array.from(pipeline.tokenizer.encode(await fs.readFile(new URL('../../src/inference/pipelines/text/lifecycle.js', import.meta.url), 'utf8')))
      : Array.from({ length: LIMIT + 128 }, (_, i) => 3 + ((i * 17 + (i >> 2)) % 60));
    // Past the limit from the first token on, and over it in the middle of an answer.
    for (const length of [LIMIT + 50, LIMIT - 8]) {
      pipeline.resetGenerationState();
      const options = { inputIds: ids.slice(0, length), useChatTemplate: false, maxTokens: 20, temperature: 0, stopTokens: [], ignoreEos: true };
      let count = 0;
      for await (const _ of pipeline.generateTokens('', options)) count += 1;
      assert.ok(count === 20 || (given && count > 0), `${length} tokens: ${count} of 20 tokens answered`);
    }
  } finally {
    await pipeline.unload();
  }

  if (!given) {
    // A graph that decodes with a kernel that still has the limit is refused by the load itself.
    const limited = structuredClone(manifest);
    const { kernels, decode } = limited.inference.execution;
    const { shaderFile, entryPoint } = KERNEL_CONFIGS.attention.decode_paged_f16kv;
    Object.assign(kernels[decode.find(([op]) => op === 'attention')[1]], { kernel: shaderFile, entry: entryPoint });
    const before = getBufferPool().getStats().activeBuffers;
    // The cache makes its buffers outside the pool.
    const cache = new Set();
    const device = getDevice();
    const { createBuffer } = device;
    let made = 0;
    device.createBuffer = (descriptor) => {
      const buffer = createBuffer.call(device, descriptor);
      if (!descriptor.label?.startsWith('kv_cache_')) return buffer;
      const { destroy } = buffer;
      cache.add(buffer);
      made += 1;
      buffer.destroy = () => { cache.delete(buffer); destroy.call(buffer); };
      return buffer;
    };
    try {
      await assert.rejects(open(limited), /"decode_paged_f16kv" requires maxSeqLen <= 2048; got 2176/);
    } finally {
      device.createBuffer = createBuffer;
    }
    assert.ok(made > 0, 'the count saw no cache');
    assert.equal(cache.size, 0, 'the refused load kept its cache');
    assert.equal(getBufferPool().getStats().activeBuffers, before, 'the refused load kept buffers');
    limited.inference.session.kvcache.maxSeqLen = LIMIT;
    await (await open(limited)).unload();
  }

  const crossing = await stepThrough(ids);
  const { layerPattern, attention } = manifest.inference;
  const isGlobal = (layer) => !attention.slidingWindow || (layerPattern.type === 'every_n' && layer % layerPattern.period === layerPattern.offset);
  const largest = (values) => values.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
  const scale = Math.max(...crossing.map(({ logits }) => largest(logits)));
  for (const { keys, logits, layers } of crossing) {
    const expected = Array.from({ length: manifest.architecture.numLayers }, (_, layer) => isGlobal(layer) ? keys : Math.min(keys, attention.slidingWindow))
      .map((length) => `${CHUNKED} ${length}`);
    if (!given || attention.slidingWindow) assert.deepEqual(layers, expected, `${keys} keys`);
    assert.ok(logits.every(Number.isFinite));
  }

  // An answer that crossed 2,048 keys, against a prompt that was past them from the start.
  const started = await stepThrough(ids, START + STEPS - 4);
  let fresh = 0;
  for (const { keys, logits } of started) {
    const crossed = crossing.find((step) => step.keys === keys);
    fresh = Math.max(fresh, furthest(logits, crossed.logits));
    assert.equal(argmax(logits), argmax(crossed.logits), `${keys} keys: another token`);
  }
  assert.ok(fresh < scale * 1e-2, `an answer over the limit differs by ${fresh} of ${scale}`);
  console.log(`decode-length-limit: ok (${manifest.modelId}; scores up to ${scale.toFixed(3)}; an answer over ${LIMIT} keys differs from one past them from the start by at most ${fresh.toExponential(2)})`);
} finally {
  await files.remove();
  destroyDevice();
}
