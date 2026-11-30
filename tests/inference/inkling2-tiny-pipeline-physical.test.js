import assert from 'node:assert/strict';
import fs from 'node:fs';
import { bootstrapNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { initDevice, getDevice } from '../../src/gpu/device.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { getRuntimeConfig } from '../../src/config/runtime.js';
import { compileExecutionSchedule } from '../../src/config/schema/execution/execution-schedule.schema.js';
import { PipelineState } from '../../src/inference/pipelines/text/state.js';
import { PipelineGenerator } from '../../src/inference/pipelines/text/generator/generator.js';
import { createKVCache } from '../../src/inference/pipelines/text/initialization/init-kv-cache.js';
import { createLoopSlotSession } from '../../src/inference/pipelines/text/loop/loop-session.js';
import { DecodeBufferManager } from '../../src/inference/decode-buffers.js';
import { MixedGeometryKVCache } from '../../src/inference/kv-cache/mixed-geometry.js';
import { loadLoRAFromManifest } from '../../src/experimental/adapters/lora-loader.js';

const fixturePath = process.env.INKLING2_TINY_FIXTURE
  ?? new URL('../fixtures/inkling2-mini/tiny-24l-48slot-reference.json', import.meta.url);
const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));

const boot = await bootstrapNodeWebGPU();
assert.equal(boot.ok, true, `Physical WebGPU required: ${boot.detail ?? 'unavailable'}`);
await initDevice();
const device = getDevice();
assert.ok(device);

const allocatedBuffers = [];
function decodeF32(values) {
  if (typeof values === 'string') {
    const raw = Buffer.from(values, 'base64');
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  }
  return values instanceof Float32Array ? values : new Float32Array(values);
}

function uploadF32Buffer(values, label) {
  const data = decodeF32(values);
  const buf = device.createBuffer({
    label,
    size: Math.max(4, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, data);
  allocatedBuffers.push(buf);
  return buf;
}

function uploadWeight2D(values, rows, cols, label) {
  const buf = uploadF32Buffer(values, label);
  return createWeightBuffer(buf, 'f32', 'row', [rows, cols], label);
}

function argmax(arr) {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < arr.length; i += 1) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

function maxAbsDiff(a, b) {
  assert.equal(a.length, b.length, `Length mismatch: ${a.length} vs ${b.length}`);
  let maxDiff = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxDiff) maxDiff = d;
  }
  return maxDiff;
}

const cfg = fixture.config;
const rawLayerTypes = Array.from({ length: cfg.numLayers }, (_, idx) => (
  cfg.localLayerIds.includes(idx) ? 'hybrid_sliding' : 'full_attention'
));

const executionSchedule = compileExecutionSchedule(cfg.schedule, {
  numLayers: cfg.numLayers,
  layerTypes: rawLayerTypes,
  slidingWindow: cfg.slidingWindow,
});

const modelConfig = {
  modelType: 'inkling2_loop_text',
  numLayers: cfg.numLayers,
  hiddenSize: cfg.hiddenSize,
  intermediateSize: cfg.intermediateSize,
  intermediateSizes: Array(cfg.numLayers).fill(cfg.intermediateSize),
  maxIntermediateSize: cfg.intermediateSize,
  numHeads: cfg.numHeads,
  numKVHeads: cfg.numKVHeads,
  numGlobalKVHeads: cfg.numKVHeads,
  headDim: cfg.headDim,
  globalHeadDim: null,
  vocabSize: cfg.vocabSize,
  embeddingVocabSize: cfg.embeddingVocabSize,
  maxSeqLen: 64,
  useMoE: true,
  numExperts: cfg.numExperts,
  moeTopK: cfg.moeTopK,
  moeExpertIntermediateSize: cfg.intermediateSize,
  slidingWindow: cfg.slidingWindow,
  rmsNormEps: cfg.rmsNormEps,
  rmsNormWeightOffset: false,
  normalizationType: 'rmsnorm',
  scaleEmbeddings: false,
  embeddingScale: null,
  embeddingNormalization: null,
  logitInputScale: 1,
  logitOutputScale: 1,
  residualBranchScale: 1,
  useTiedEmbeddings: false,
  embeddingTranspose: false,
  finalLogitSoftcapping: cfg.finalLogitSoftcapping,
  attnLogitSoftcapping: null,
  stopTokenIds: [0],
  layerTypes: executionSchedule.slots.slice(0, cfg.numLayers).map((s) => s.layerType),
  executionSchedule,
  loopArchitecture: cfg.loopArchitecture,
  decodeStrategy: 'incremental',
  sessionSettings: { prefillTokenChunkSize: null },
  hyperConnections: null,
};

const baseRuntime = structuredClone(getRuntimeConfig());
baseRuntime.inference.compute.activationDtype = 'f32';
baseRuntime.inference.session.prefillTokenChunkSize = null;
baseRuntime.inference.session.prefillMaxInFlightChunks = 1;
baseRuntime.inference.session.kvcache = {
  ...baseRuntime.inference.session.kvcache,
  layout: 'contiguous',
  kvDtype: 'f32',
  maxSeqLen: 64,
  pageSize: 4,
  tiering: { mode: 'off', compression: { mode: 'none' }, gating: { mode: 'force-off' } },
  quantization: { mode: 'none' },
};
baseRuntime.inference.session.decodeLoop = {
  ...baseRuntime.inference.session.decodeLoop,
  batchSize: 1,
  wholeTokenProgram: false,
  disableCommandBatching: false,
};

const executionPlan = {
  id: 'primary',
  activationDtype: 'f32',
  kernelPath: null,
  kernelPathId: null,
  finitenessGuardEnabled: false,
  finitenessAbsThreshold: null,
  disableCommandBatching: false,
  batchSize: 1,
  readbackInterval: 1,
  readbackMode: 'sequential',
  stopCheckMode: 'batch',
};

const state = new PipelineState();
state.useGPU = true;
state.isLoaded = true;
state.gpuContext = { device };
state.modelConfig = modelConfig;
state.runtimeConfig = baseRuntime;
state.useTiedEmbeddings = false;
state.embeddingVocabSize = cfg.embeddingVocabSize;
state.embeddingTranspose = false;
state.executionPlanState = {
  primaryPlan: executionPlan,
  fallbackPlan: null,
  activePlanId: executionPlan.id,
};

// Upload all weights from the Transformers 5.24.0 golden fixture
const H = cfg.hiddenSize;
const Q = cfg.numHeads * cfg.headDim;
const KV = cfg.numKVHeads * cfg.headDim;
const D_REL = cfg.loopArchitecture.dRel;
const REL_EXTENT = cfg.loopArchitecture.relExtent;
const K_CONV = cfg.loopArchitecture.sconvKernelSize;
const GATE_RANK = cfg.loopArchitecture.gateRank;

state.weights.set('embed', uploadWeight2D(fixture.weights.embed, cfg.embeddingVocabSize, H, 'embed'));
state.weights.set('embed_norm', uploadF32Buffer(fixture.weights.embedNorm, 'embed_norm'));
state.weights.set('message_input_query', uploadF32Buffer(fixture.weights.messageInputQuery, 'message_input_query'));
state.weights.set('final_input_query', uploadF32Buffer(fixture.weights.finalInputQuery, 'final_input_query'));
state.weights.set('final_norm', uploadF32Buffer(fixture.weights.finalNorm, 'final_norm'));
state.weights.set('lm_head', uploadWeight2D(fixture.weights.lmHead, cfg.vocabSize, H, 'lm_head'));

for (const ld of fixture.weights.layers) {
  const i = ld.layerIdx;
  const isSliding = ld.layerType === 'sliding_attention';
  const lw = {
    attentionInputQuery: ld.attentionInputQuery ? uploadF32Buffer(ld.attentionInputQuery, `L${i}.attn_in_q`) : null,
    mlpInputQuery: uploadF32Buffer(ld.mlpInputQuery, `L${i}.mlp_in_q`),
    postAttentionLayernorm: uploadF32Buffer(ld.postAttentionLayernorm, `L${i}.post_attn_ln`),
    postAttnConvWeight: uploadF32Buffer(ld.postAttnConvWeight, `L${i}.post_attn_conv`),
    postMlpConvWeight: uploadF32Buffer(ld.postMlpConvWeight, `L${i}.post_mlp_conv`),
    qProj: uploadWeight2D(ld.qProj, Q, H, `L${i}.q_proj`),
    qNormScale: uploadF32Buffer(ld.qNormScale, `L${i}.q_norm_scale`),
    kProj: uploadWeight2D(ld.kProj, KV, H, `L${i}.k_proj`),
    vProj: uploadWeight2D(ld.vProj, KV, H, `L${i}.v_proj`),
    oGateProj: uploadWeight2D(ld.oGateProj, Q, H, `L${i}.o_gate_proj`),
    oProj: uploadWeight2D(ld.oProj, H, Q, `L${i}.o_proj`),
    sinkProj: uploadWeight2D(ld.sinkProj, cfg.numHeads, H, `L${i}.sink_proj`),
    relLinear: uploadWeight2D(ld.relLinear, cfg.numHeads * D_REL, H, `L${i}.rel_linear`),
    relNormScale: uploadF32Buffer(ld.relNormScale, `L${i}.rel_norm_scale`),
    relProj: uploadF32Buffer(ld.relProj, `L${i}.rel_proj`),
    moe: {
      routerWeight: uploadWeight2D(ld.moe.routerWeight, cfg.numExperts, H, `L${i}.moe_router`),
      correctionBias: uploadF32Buffer(ld.moe.correctionBias, `L${i}.moe_bias`),
      gateUpProj: uploadF32Buffer(ld.moe.gateUpProj, `L${i}.moe_gate_up`),
      downProj: uploadF32Buffer(ld.moe.downProj, `L${i}.moe_down`),
    },
  };
  if (isSliding) {
    lw.inputLayernorm = uploadF32Buffer(ld.inputLayernorm, `L${i}.in_ln`);
    lw.kSconvWeight = uploadF32Buffer(ld.kSconvWeight, `L${i}.k_sconv`);
    lw.vSconvWeight = uploadF32Buffer(ld.vSconvWeight, `L${i}.v_sconv`);
  } else {
    lw.qInputLayernorm = uploadF32Buffer(ld.qInputLayernorm, `L${i}.q_in_ln`);
    lw.kInputLayernorm = uploadF32Buffer(ld.kInputLayernorm, `L${i}.k_in_ln`);
    lw.vInputLayernorm = uploadF32Buffer(ld.vInputLayernorm, `L${i}.v_in_ln`);
    lw.kSconvStaticWeight = uploadF32Buffer(ld.kSconvStaticWeight, `L${i}.k_sconv_static`);
    lw.kSconvWeightProj = uploadWeight2D(ld.kSconvWeightProj, cfg.numKVHeads * K_CONV, H, `L${i}.k_sconv_wproj`);
    lw.vSconvStaticWeight = uploadF32Buffer(ld.vSconvStaticWeight, `L${i}.v_sconv_static`);
    lw.vSconvWeightProj = uploadWeight2D(ld.vSconvWeightProj, cfg.numKVHeads * K_CONV, H, `L${i}.v_sconv_wproj`);
  }
  if (ld.isLoop) {
    for (const mgName of ['qMessageGate', 'kMessageGate', 'vMessageGate', 'mlpMessageGate']) {
      lw[mgName] = {
        downProj: uploadWeight2D(ld[mgName].downProj, GATE_RANK, 2 * H, `L${i}.${mgName}.down`),
        forgetGateProj: uploadWeight2D(ld[mgName].forgetGateProj, H, GATE_RANK, `L${i}.${mgName}.forget`),
        messageGateProj: uploadWeight2D(ld[mgName].messageGateProj, H, GATE_RANK, `L${i}.${mgName}.msg`),
      };
    }
  }
  state.weights.set(`layer_${i}`, lw);
}

// Allocate 48-slot MixedGeometryKVCache (40 rings + 8 full) + packed 4-buffer conv history session!
state.kvCache = createKVCache(modelConfig, true, false, baseRuntime.inference);
assert.ok(state.kvCache instanceof MixedGeometryKVCache);
const kvSummary = state.kvCache.getSlotGeometrySummary();
assert.equal(kvSummary.totalSlots, 48);
assert.equal(kvSummary.ringSlots, 40);
assert.equal(kvSummary.contiguousSlots, 8);

state.loopSession = createLoopSlotSession(modelConfig);
state.decodeBuffers = new DecodeBufferManager();
state.decodeBuffers.ensureBuffers({
  hiddenSize: H,
  intermediateSize: cfg.intermediateSize,
  activationDtype: 'f32',
  enablePingPong: true,
});

const generator = new PipelineGenerator(state);
const baseOpts = {
  executionPlan,
  debug: false,
  profile: false,
  executionObserver: false,
  temperature: 0,
  topK: 1,
  topP: 1,
  repetitionPenalty: 1,
  presencePenalty: 0,
  suppressTokenIds: [],
  disableCommandBatching: false,
};

function resetSequence() {
  state.kvCache.clear();
  state.loopSession.reset();
  state.loopSequenceCorrupted = false;
  state.isLoaded = true;
  state.currentSeqLen = 0;
  state.decodeStepCount = 0;
}

const tokens = fixture.tokens;
const PARITY_TOL = 2e-4;

// === TEST 1: Uneven chunked prefill [3, 2, 2] + cached decode steps 7, 8, 9 ===
resetSequence();
const h0 = await generator._prefillToHidden(tokens.slice(0, 3), baseOpts);
await generator._commitPrefillHiddenChunk(h0);
assert.equal(state.currentSeqLen, 3);
const h1 = await generator._prefillToHidden(tokens.slice(3, 5), baseOpts);
await generator._commitPrefillHiddenChunk(h1);
assert.equal(state.currentSeqLen, 5);
const prefill7 = await generator._prefill(tokens.slice(5, 7), baseOpts);
assert.equal(state.currentSeqLen, 7);
assert.equal(prefill7.length, cfg.vocabSize, 'Untied head must emit exactly unpadded_vocab_size (50) logits');

const diffPrefill7 = maxAbsDiff(prefill7, fixture.cachedLogits['7']);
const diffPrefill7Uncached = maxAbsDiff(prefill7, fixture.uncachedLogits['7']);
assert.ok(diffPrefill7 < PARITY_TOL, `Uneven chunked prefill [3,2,2] vs HF cached diff=${diffPrefill7}`);
assert.ok(diffPrefill7Uncached < PARITY_TOL, `Uneven chunked prefill [3,2,2] vs HF uncached diff=${diffPrefill7Uncached}`);
assert.equal(argmax(prefill7), argmax(fixture.uncachedLogits['7']));
assert.ok(argmax(prefill7) < cfg.vocabSize);

// Inject a failed dispatch AFTER a ring write on decode step 7 (pos=7 wraps ring slot 7%4=3!)
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 8), {
    ...baseOpts,
    _onAfterLoopSlotKVWrite: (step) => {
      if (step.stateSlotId === 0) {
        throw new Error('Injected dispatch failure right after ring slot 0 write');
      }
    },
  }),
  /Injected dispatch failure right after ring slot 0 write/
);
// Prove rollback restored exact pre-failure seqLen and ring/conv state!
assert.equal(state.currentSeqLen, 7);
assert.equal(state.loopSequenceCorrupted, false);

// Now run cached decode steps 7, 8, 9 (crossing sliding window wrap 2.5x!)
let maxDecodeDiff = 0;
for (const pos of [7, 8, 9]) {
  const { logits: stepLogits } = await generator.decodeStepLogits(tokens.slice(0, pos + 1), baseOpts);
  assert.equal(stepLogits.length, cfg.vocabSize);
  assert.equal(state.currentSeqLen, pos + 1);
  const key = String(pos + 1);
  const dCached = maxAbsDiff(stepLogits, fixture.cachedLogits[key]);
  const dUncached = maxAbsDiff(stepLogits, fixture.uncachedLogits[key]);
  maxDecodeDiff = Math.max(maxDecodeDiff, dCached, dUncached);
  assert.ok(dCached < PARITY_TOL, `Decode step pos=${pos} vs HF cached diff=${dCached}`);
  assert.ok(dUncached < PARITY_TOL, `Decode step pos=${pos} vs HF uncached diff=${dUncached}`);
  assert.equal(argmax(stepLogits), argmax(fixture.uncachedLogits[key]), `Greedy token mismatch at pos=${pos}`);
  assert.ok(argmax(stepLogits) < cfg.vocabSize);
}

// === TEST 2: Auto-chunked one-shot prefill (full 10-token prefix) vs Transformers & cached decode ===
resetSequence();
const full10Logits = await generator._prefillInputIdsToLogits(tokens.slice(0, 10), baseOpts);
assert.equal(state.currentSeqLen, 10);
const diffFull10 = maxAbsDiff(full10Logits, fixture.uncachedLogits['10']);
assert.ok(diffFull10 < PARITY_TOL, `Full 10-token auto-chunked prefill vs HF uncached diff=${diffFull10}`);
assert.equal(argmax(full10Logits), argmax(fixture.uncachedLogits['10']));

// === TEST 2b: Recorded single-token _decodeStep (GPU argmax + softcap(30)) ===
resetSequence();
await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const sampledTok7 = await generator._decodeStep(tokens.slice(0, 8), baseOpts);
assert.equal(sampledTok7, argmax(fixture.uncachedLogits['8']), 'Recorded _decodeStep greedy token must match HF');
assert.ok(sampledTok7 >= 0 && sampledTok7 < cfg.vocabSize, 'Sampled token must stay inside unpadded vocab (< 50)');

// === TEST 2c: F16 KV cache lane (40 sliding f16 rings + 8 full f16 caches) ===
const f16Runtime = structuredClone(baseRuntime);
f16Runtime.inference.session.kvcache.kvDtype = 'f16';
const f16KV = createKVCache(modelConfig, true, false, f16Runtime.inference);
assert.equal(f16KV.kvDtype, 'f16');
const savedF32KV = state.kvCache;
state.kvCache = f16KV;
state.runtimeConfig = f16Runtime;
resetSequence();
const f16Prefill7 = await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const { logits: f16Decode8 } = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const f16Diff = Math.max(
  maxAbsDiff(f16Prefill7, fixture.uncachedLogits['7']),
  maxAbsDiff(f16Decode8, fixture.uncachedLogits['8'])
);
assert.ok(f16Diff < 5e-3, `F16 KV parity diff too large: ${f16Diff}`);
assert.equal(argmax(f16Prefill7), argmax(fixture.uncachedLogits['7']));
assert.equal(argmax(f16Decode8), argmax(fixture.uncachedLogits['8']));
state.kvCache = savedF32KV;
state.runtimeConfig = baseRuntime;
f16KV.destroy();

// Match the adapter against its explicitly merged weights on a repeated layer.
const adapterLayer = executionSchedule.steps.find(step => step.passId === 1).weightLayerId;
const adapterLayerWeights = state.weights.get(`layer_${adapterLayer}`);
const projections = [
  ['q_proj', 'q_proj.linear', 'qProj', Q, H],
  ['k_proj', 'k_proj.linear', 'kProj', KV, H],
  ['v_proj', 'v_proj.linear', 'vProj', KV, H],
  ['o_gate_proj', 'o_proj.gate_proj', 'oGateProj', Q, H],
  ['o_proj', 'o_proj.linear', 'oProj', H, Q],
];
const tensors = [];
const originalWeights = {};
for (const [, sourceName, weightKey, rows, cols] of projections) {
  const a = Float32Array.from({ length: cols }, (_, k) => (k % 5 - 2) / 5);
  const b = Float32Array.from({ length: rows }, (_, n) => (n % 7 - 3) / 7);
  const prefix = `base_model.model.model.language_model.layers.${adapterLayer}.self_attn.${sourceName}`;
  tensors.push(
    { name: `${prefix}.lora_A.weight`, shape: [1, cols], dtype: 'f32', data: [...a] },
    { name: `${prefix}.lora_B.weight`, shape: [rows, 1], dtype: 'f32', data: [...b] }
  );
  originalWeights[weightKey] = adapterLayerWeights[weightKey];
  const weights = decodeF32(fixture.weights.layers[adapterLayer][weightKey]);
  const merged = weights.map((value, i) => value + 0.5 * a[i % cols] * b[Math.floor(i / cols)]);
  adapterLayerWeights[weightKey] = uploadWeight2D(merged, rows, cols, `merged_${weightKey}`);
}
resetSequence();
const mergedPrefill = await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const mergedDecode = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const mergedToken = await generator._decodeStep(tokens.slice(0, 9), baseOpts);

Object.assign(adapterLayerWeights, originalWeights);
state.lora = await loadLoRAFromManifest({
  id: 'inkling-fixture-adapter',
  name: 'Inkling fixture adapter',
  baseModel: 'inkling2-tiny',
  version: '1.0.0',
  rank: 1,
  alpha: 0.5,
  weightsLayout: 'peft',
  targetModules: projections.map(([moduleName]) => moduleName),
  tensors,
});
resetSequence();
const adaptedPrefill = await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const adaptedDecode = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const adaptedToken = await generator._decodeStep(tokens.slice(0, 9), baseOpts);
const adapterDiff = Math.max(
  maxAbsDiff(adaptedPrefill, mergedPrefill),
  maxAbsDiff(adaptedDecode.logits, mergedDecode.logits)
);
assert.ok(adapterDiff < 1e-4, `Looped LoRA vs merged weights diff=${adapterDiff}`);
assert.ok(maxAbsDiff(adaptedPrefill, fixture.uncachedLogits['7']) > 1e-3);
assert.equal(adaptedToken, mergedToken);
state.lora = null;

// === TEST 2d: Negative pass-state aliasing test (aliasing pass 1 onto pass 0 slots MUST diverge!) ===
const aliasedSchedule = {
  ...modelConfig.executionSchedule,
  steps: modelConfig.executionSchedule.steps.map((step) => (
    step.passId === 1 ? { ...step, stateSlotId: step.weightLayerId } : step
  )),
};
state.modelConfig = { ...modelConfig, executionSchedule: aliasedSchedule };
resetSequence();
await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const { logits: aliasedDecode8 } = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const aliasedDiff = maxAbsDiff(aliasedDecode8, fixture.uncachedLogits['8']);
assert.ok(aliasedDiff > 1e-2, `Negative slot-alias test MUST diverge from reference; got diff=${aliasedDiff}`);
state.modelConfig = modelConfig;
resetSequence();
await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);

// === TEST 3: Unrecoverable rollback after ring write MUST poison and refuse reuse ===
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 9), {
    ...baseOpts,
    _simulateLoopRollbackFailure: true,
    _onAfterLoopSlotKVWrite: (step) => {
      if (step.stateSlotId === 0) {
        throw new Error('Injected unrecoverable failure after ring write');
      }
    },
  }),
  /session poisoned and refuses reuse/i
);
assert.equal(state.loopSequenceCorrupted, true);
assert.equal(state.isLoaded, false);
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 9), baseOpts),
  /Model not loaded|Refusing reuse of corrupted loop session/i
);
// Even if a caller resets isLoaded without resetting/reloading, the corruption guard still refuses reuse.
state.isLoaded = true;
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 9), baseOpts),
  /Refusing reuse of corrupted loop session/i
);

// Cleanup GPU resources
state.decodeBuffers.release();
state.loopSession.destroy();
state.kvCache.destroy();
for (const b of allocatedBuffers) b.destroy();

console.log(
  `inkling2-tiny-pipeline-physical.test: ALL PASSED! ` +
  `prefill[3,2,2] maxDiff=${diffPrefill7.toExponential(2)}, ` +
  `decode[7..9] maxDiff=${maxDecodeDiff.toExponential(2)}, ` +
  `full10 maxDiff=${diffFull10.toExponential(2)}, ` +
  `f16kv maxDiff=${f16Diff.toExponential(2)}`
);
process.exit(0);
