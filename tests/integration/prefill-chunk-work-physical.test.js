// A long prompt is read in token chunks (session.prefillChunkWork). For the two Qwen 3.5 0.8B
// files on an Apple M6, the logits, K/V cache and recurrent state keep every bit across splits
// whose chunks meet the 32-row floor. Other models can select different adaptive tiled shaders for
// a chunk than for a whole prompt, so scores can differ slightly and nearly tied tokens can swap.
// On a real model file and a real GPU:
//   DOPPLER_CHUNK_WORK_MODEL_DIR=<model directory> node tests/integration/prefill-chunk-work-physical.test.js
// DOPPLER_CHUNK_WORK_WITHHOLD=shader-f16,subgroups hides those features, so that the kernels for a GPU
// without them run. DOPPLER_CHUNK_WORK_TOKENS (700,2000) and DOPPLER_CHUNK_WORK_SPLITS (6 for each length and path) ask for more.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { createPipeline } from '../../src/inference/pipelines/text.js';
import { createNodeFileArtifactStorageContext } from '../../src/storage/artifact-storage-context.js';
import { runPipelineOperation } from '../../src/inference/pipelines/shader-scoped-pipeline.js';
import { getKernelThresholdSnapshot } from '../../src/config/schema/index.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { bootstrapNodeWebGPU, releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const directory = process.env.DOPPLER_CHUNK_WORK_MODEL_DIR;
if (!directory) throw new Error('Set DOPPLER_CHUNK_WORK_MODEL_DIR to a local model directory.');
const lengths = (process.env.DOPPLER_CHUNK_WORK_TOKENS ?? '700,2000').split(',').map(Number);
const splits = Number(process.env.DOPPLER_CHUNK_WORK_SPLITS ?? 6);
const manifest = JSON.parse(await fs.readFile(path.join(directory, 'manifest.json'), 'utf8'));
const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');
const minRows = getKernelThresholdSnapshot().matmul.tiledPrefillMinRows;

// The same splits on every run, so that a failure can be repeated.
let seed = 20261227;
const random = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 2 ** 32;
};
// The next chunk of a random split, at least minRows long; small, middle and large ones come equally
// often. Null reads the rest in one piece.
const drawChunk = (rest) => (rest < 2 * minRows ? null : Math.round(minRows * ((rest - minRows) / minRows) ** random()));
const WHOLE = () => null;

// The device is made without the withheld features, so a shader that uses one does not compile on it.
const withheld = (process.env.DOPPLER_CHUNK_WORK_WITHHOLD ?? '').split(',').filter(Boolean);
if (withheld.length > 0) {
  await bootstrapNodeWebGPU();
  const requestAdapter = navigator.gpu.requestAdapter.bind(navigator.gpu);
  navigator.gpu.requestAdapter = async (options) => {
    const adapter = await requestAdapter(options);
    const features = new Set([...adapter.features].filter((name) => !withheld.includes(name)));
    return new Proxy(adapter, { get(target, key) {
      const value = key === 'features' ? features : Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    } });
  };
}
const gpu = await probeNodeGPU({ installFileFetchShim: true });
assert.ok(gpu.ready, gpu.reason);
const device = getDevice();
for (const name of withheld) assert.ok(!device.features.has(name), `the device has ${name}`);
// The state is read back, which the library's own buffers do not all allow.
const createBuffer = device.createBuffer.bind(device);
device.createBuffer = (descriptor) => createBuffer(descriptor.usage & GPUBufferUsage.STORAGE
  ? { ...descriptor, usage: descriptor.usage | GPUBufferUsage.COPY_SRC } : descriptor);

function findBuffers(value, name, found = new Map(), seen = new Set()) {
  if (!value || typeof value !== 'object' || ArrayBuffer.isView(value) || seen.has(value)) return found;
  seen.add(value);
  if (typeof value.mapAsync === 'function') return found.set(name, value);
  for (const [key, inner] of value instanceof Map ? value : Object.entries(value)) findBuffers(inner, `${name}.${key}`, found, seen);
  return found;
}
// The K/V cache whole, and of a linear-attention layer the bytes that its state fills: its buffers come
// from the pool and can hold old bytes behind them.
async function digestState(pipeline) {
  const used = [...findBuffers(pipeline.kvCache, 'kv')].map(([name, buffer]) => [name, buffer, buffer.size]);
  for (const [index, layer] of pipeline.linearAttentionRuntime?.layers ?? []) {
    used.push([`conv.${index}`, layer.convStateGPU, layer.convKernelSize * layer.convDim * layer.convStateComponents * 4]);
    used.push([`recurrent.${index}`, layer.recurrentStateGPU,
      layer.numVHeads * layer.headKDim * layer.headVDim * layer.recurrentStateComponents * 4]);
  }
  const digests = {};
  for (const [name, buffer, size] of used) {
    assert.ok(size > 0 && size <= buffer.size, `${name}: ${size} of ${buffer.size} bytes`);
    const copy = createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, copy, 0, size);
    device.queue.submit([encoder.finish()]);
    await copy.mapAsync(GPUMapMode.READ);
    digests[name] = digest(new Uint8Array(copy.getMappedRange()));
    copy.destroy();
  }
  assert.ok(Object.keys(digests).length > 0, 'no state was found');
  return digests;
}

let pipeline;
try {
  pipeline = await createPipeline(manifest, { runtimeConfig: {},
    storage: createNodeFileArtifactStorageContext(pathToFileURL(path.resolve(directory)).href, manifest) });
  const text = await fs.readFile(new URL('../../src/inference/pipelines/text/lifecycle.js', import.meta.url), 'utf8');
  const all = Array.from(pipeline.tokenizer.encode(text));
  const options = { useChatTemplate: false, maxTokens: 1, temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1 };
  // The ways a prompt is read. Two of them stop at a cut and go on from there.
  const PATHS = {
    prompt: (active, ids, onLogits) => active.generateTokenIds('', { ...options, inputIds: ids, onLogits }),
    async prefix(active, ids, onLogits, cut) {
      const prefix = await active.prefillKVOnly('', { ...options, inputIds: ids.slice(0, cut) });
      const tail = active.tokenizer.decode(ids.slice(cut));
      for await (const _ of active.generateWithPrefixKV(prefix, tail, { ...options, onLogits })) break;
    },
    async context(active, ids, onLogits, cut) {
      const generationContext = active.createGenerationContext({ maxBytes: 2 ** 30 });
      try {
        await active.generateTokenIds('', { ...options, inputIds: ids.slice(0, cut), generationContext });
        await active.generateTokenIds('', { ...options, inputIds: ids, generationContext, onLogits });
        assert.equal(active.getStats().reusedPrefixTokens, cut - 1);
      } finally {
        generationContext.close();
      }
    },
  };
  // next: the chunk to read at a position; null leaves that to prefillChunkWork.
  const read = (path, ids, next, cut) => runPipelineOperation(pipeline, async (active) => {
    active.resetGenerationState();
    const generator = active.generator;
    const decide = generator._resolvePrefillTokenChunkSize;
    const chunks = new Map();
    // Asked twice for one position, it must answer alike.
    generator._resolvePrefillTokenChunkSize = function (rest, opts) {
      const at = active.currentSeqLen;
      if (!chunks.has(at)) chunks.set(at, (next ? next(rest.length) : decide.call(this, rest, opts)) ?? rest.length);
      return chunks.get(at) < rest.length ? chunks.get(at) : null;
    };
    let logits = null;
    try {
      await PATHS[path](active, ids, (row) => { logits ??= digest(new Uint8Array(Float32Array.from(row).buffer)); }, cut);
      return { chunks: [...chunks.values()], logits, state: await digestState(active) };
    } finally {
      generator._resolvePrefillTokenChunkSize = decide;
    }
  });
  let compared = 0;
  for (const count of lengths) {
    assert.ok(all.length >= count, `the text has only ${all.length} tokens`);
    const ids = all.slice(0, count);
    for (const path of Object.keys(PATHS)) {
      const cut = path === 'prompt' ? 0 : Math.round(count * 0.6);
      const whole = await read(path, ids, WHOLE, cut);
      assert.ok(whole.logits, `${path}: no logits were seen`);
      for (let i = 0; i <= splits; i++) {
        const parts = await read(path, ids, i === 0 ? null : drawChunk, cut);
        if (i > 0) assert.ok(parts.chunks.length > whole.chunks.length, `${path}: the prompt was not split`);
        const label = `${path}, ${count} tokens as ${i === 0 ? 'prefillChunkWork splits them: ' : ''}${parts.chunks.join('+')}`;
        assert.equal(parts.logits, whole.logits, `${label}: logits`);
        const different = Object.keys(whole.state).filter((name) => parts.state[name] !== whole.state[name]);
        assert.deepEqual(different, [], `${label}: state`);
        console.log(`${label}: equal`);
        compared += 1;
      }
    }
  }
  console.log(`prefill-chunk-work-physical.test: ok (${manifest.modelId}, ${compared} splits)`);
} finally {
  await pipeline?.unload();
  destroyDevice();
  await releaseNodeWebGPU();
}
