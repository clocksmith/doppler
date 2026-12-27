import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
const target = new URL("../../src/inference/pipelines/text/generator/decode/decode.js", import.meta.url).href;
const decoderModules = new Set([target, new URL('./decode-step.js', target).href, new URL('./decode-mechanics.js', target).href]);
const hidden = { __dopplerFakeGPUBuffer: true, size: 16, usage: 0 };
const logits = { __dopplerFakeGPUBuffer: true, size: 16, usage: 0 };
globalThis.decodeOwnershipProbe = { hidden, logits, released: [], fail: 'readback' };
const modules = {
  "../../../../../gpu/kernels/sample.js": `export const isGPUSamplingAvailable = () => true;
    export const recordArgmax = () => {}; export const recordGPUSample = () => {};`,
  "../../../../../gpu/device.js": 'export const getDevice = () => null; export const setTrackSubmits = () => {};',
  "../../../../../memory/buffer-pool.js": `export const releaseBuffer = buffer => globalThis.decodeOwnershipProbe.released.push(buffer); export const discardBuffer = releaseBuffer;
    export const readBuffer = async () => { if (globalThis.decodeOwnershipProbe.fail === 'readback') throw Error('readback failed'); return new Float32Array([1, 2, 3, 4]).buffer; };`,
  "../../embedding/embed.js": 'export const embed = async () => ({ buffer: globalThis.decodeOwnershipProbe.hidden, dtype: "f32", shape: [1, 4] });',
  "../../execution/layer.js": 'export const hasConvLayers = () => false; export const processLayer = async () => { if (globalThis.decodeOwnershipProbe.fail === "layer") throw Error("layer failed"); return globalThis.decodeOwnershipProbe.hidden; };',
  "../../logits/index.js": `export const computeLogitsGPU = async () => ({ logitsBuffer: globalThis.decodeOwnershipProbe.logits, logitsDtype: 'f32', vocabSize: 4 });
    export const computeLogits = computeLogitsGPU; export const recordLogitsGPU = computeLogitsGPU;
    export const extractLastPositionLogits = value => value;`,
  "../../per-layer/per-layer-inputs.js": 'export const preparePerLayerInputs = async () => null; export const prefetchPerLayerRow = () => {};',
};
const hooks = registerHooks({ resolve(specifier, context, next) {
  if (decoderModules.has(context.parentURL) && modules[specifier]) return { url: `data:text/javascript,${encodeURIComponent(modules[specifier])}`, shortCircuit: true };
  return next(specifier, context);
} });
try {
  const { decodeStepLogits, decodeStep } = await import(target);
  const state = { modelConfig: { hiddenSize: 4, vocabSize: 4, numLayers: 1 },
    weights: new Map([['embed', new Float32Array(16)]]), stats: {}, currentSeqLen: 0,
    decodeBuffers: { resetPingPong() {}, swapPingPong() {}, getHiddenBuffer: () => null, getOutputHiddenBuffer: () => null },
    useGPU: true, runtimeConfig: { inference: { session: { usePreparedDecodeWorkspace: false }, compute: { activationDtype: 'f32' } }, shared: { debug: { probes: null } } } };
  const helpers = { buildLayerContext: () => ({ stats: {} }), getLogitsWeights: () => ({}), getLogitsConfig: () => ({}) };
  for (const failure of ['layer', 'readback']) {
    globalThis.decodeOwnershipProbe.fail = failure;
    globalThis.decodeOwnershipProbe.released.length = 0;
    await assert.rejects(decodeStepLogits(state, [1], {}, helpers), new RegExp(`${failure} failed`));
    assert.deepEqual(globalThis.decodeOwnershipProbe.released, failure === 'layer' ? [hidden] : [hidden, logits]);
  }
  globalThis.decodeOwnershipProbe.fail = null;
  globalThis.decodeOwnershipProbe.released.length = 0;
  const result = await decodeStepLogits(state, [1], { _returnGpuLogits: true }, helpers);
  assert.equal(result.logitsBuffer, logits);
  assert.deepEqual(globalThis.decodeOwnershipProbe.released, [hidden]);
  globalThis.decodeOwnershipProbe.released.length = 0;
  const cpuResult = await decodeStepLogits(state, [1], {}, helpers);
  assert.deepEqual(Array.from(cpuResult.logits), [1, 2, 3, 4]);
  assert.equal(cpuResult.logitsBuffer, null, 'CPU logits must not transfer an unrequested GPU allocation');
  assert.deepEqual(globalThis.decodeOwnershipProbe.released, [logits, hidden]);
  state.decodeBuffers.getHiddenBuffer = () => hidden;
  globalThis.decodeOwnershipProbe.released.length = 0;
  await decodeStepLogits(state, [1], { _returnGpuLogits: true }, helpers);
  assert.deepEqual(globalThis.decodeOwnershipProbe.released, [], 'session-owned ping-pong and returned logits stay live');
  state.tokenizer = { getSpecialTokens: () => ({ pad: 3 }) };
  state.runtimeConfig.inference.sampling = {};
  const observations = [];
  const selected = await decodeStep(state, [1], {
    temperature: 0, topP: 1, topK: 1, repetitionPenalty: 1,
    repetitionPenaltyWindow: 0, suppressTokenIds: [],
    onLogits: (values, context) => observations.push({ values: Array.from(values), context }),
  }, helpers);
  assert.equal(selected, 2, 'sampling still excludes the highest-logit padding token');
  assert.deepEqual(observations, [{ values: [1, 2, 3, 4], context: { tokenId: 2, inputTokenCount: 1 } }],
    'immediate decode observers receive finalized logits before sampler suppression, like prefill and fused decode');
} finally { hooks.deregister(); delete globalThis.decodeOwnershipProbe; }
console.log('decode-output-ownership: passed');
