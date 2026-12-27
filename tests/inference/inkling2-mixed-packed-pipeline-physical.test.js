import assert from 'node:assert/strict';
import fs from 'node:fs';
import { bootstrapNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { maxAbsDiff as compareMaxAbsDiff } from '../helpers/max-abs-diff.js';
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

const fixture = JSON.parse(
  fs.readFileSync(new URL('../fixtures/inkling2-mini/tiny-24l-48slot-packed-reference.json', import.meta.url), 'utf8')
);

const boot = await bootstrapNodeWebGPU();
assert.equal(boot.ok, true, `Physical WebGPU required: ${boot.detail ?? 'unavailable'}`);
await initDevice();
const device = getDevice();
assert.ok(device);

const allocatedBuffers = [];

function decodeBytes(b64) {
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

function decodeF32(b64) {
  const raw = Buffer.from(b64, 'base64');
  return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
}

function uploadBytesBuffer(b64, label) {
  const bytes = decodeBytes(b64);
  const paddedLen = Math.max(4, Math.ceil(bytes.byteLength / 4) * 4);
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  const buf = device.createBuffer({
    label,
    size: paddedLen,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, padded);
  allocatedBuffers.push(buf);
  return buf;
}

function uploadF32Buffer(b64, label) {
  const data = decodeF32(b64);
  const buf = device.createBuffer({
    label,
    size: Math.max(4, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, data);
  allocatedBuffers.push(buf);
  return buf;
}

function uploadWeight2D(b64, rows, cols, label) {
  return createWeightBuffer(uploadF32Buffer(b64, label), 'f32', 'row', [rows, cols], label);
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
  return compareMaxAbsDiff(b, a, 'logits').value;
}

const cfg = fixture.config;
const executionSchedule = compileExecutionSchedule({
  kind: 'fixed-loop',
  weightLayers: cfg.numLayers,
  executionLayers: 48,
  coreStart: cfg.coreStart,
  coreEnd: cfg.coreEnd,
  passes: cfg.passes,
  blockSize: cfg.blockSize,
  gateRank: cfg.gateRank,
  expectedSlotCounts: { sliding: 40, full: 8 },
}, {
  numLayers: cfg.numLayers,
  layerTypes: cfg.layerTypes,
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
  moeTopK: cfg.topK,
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
  layerTypes: cfg.layerTypes,
  executionSchedule,
  loopArchitecture: {
    sconvKernelSize: cfg.sconvKernelSize,
    dRel: cfg.dRel,
    relExtent: cfg.relExtent,
    qkL2ClipThreshold: cfg.qkL2ClipThreshold,
    relL2ClipThreshold: cfg.relL2ClipThreshold,
    logScalingAlpha: cfg.logScalingAlpha,
    logScalingNFloor: cfg.logScalingNFloor,
    mlpGateSoftcap: cfg.mlpGateSoftcap,
    mlpUpSoftcap: cfg.mlpUpSoftcap,
    routeScale: cfg.routeScale,
    useValueNormNoGamma: true,
  },
  decodeStrategy: 'incremental',
  sessionSettings: { prefillTokenChunkSize: null },
  hyperConnections: null,
};

const baseRuntime = structuredClone(getRuntimeConfig());
baseRuntime.inference.compute.activationDtype = 'f32';
// A load settles this; the pipeline here is assembled without one.
baseRuntime.inference.session.usePreparedDecodeWorkspace = false;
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
  activePlanId: 'primary',
  resolvedSteps: [],
  kernelPath: null,
  kernelPathId: null,
  kernelPathSource: 'none',
  prefillChunkSize: null,
  prefillMaxInFlightChunks: 1,
};

const t = fixture.tensors;
const qWidth = cfg.numHeads * cfg.headDim;
const kvWidth = cfg.numKVHeads * cfg.headDim;

const layerWeights = new Map();
let nvfp4LayerCount = 0;
let mxfp8LayerCount = 0;

for (let i = 0; i < cfg.numLayers; i += 1) {
  const p = `model.layers.${i}`;
  const isSliding = cfg.layerTypes[i] === 'sliding_attention';
  const isCore = i >= cfg.coreStart && i < cfg.coreEnd;
  const packed = fixture.packedExperts[String(i)];

  let gateUpProj;
  let downProj;
  if (packed.format === 'nvfp4') {
    nvfp4LayerCount += 1;
    gateUpProj = {
      format: 'nvfp4',
      weights: uploadBytesBuffer(packed.w13WeightsU8, `L${i}.w13_nvfp4_u8`),
      scales: uploadBytesBuffer(packed.w13ScalesE4M3, `L${i}.w13_nvfp4_sc`),
      amax: uploadF32Buffer(packed.w13AmaxF32, `L${i}.w13_nvfp4_amax`),
      outerScaleDenom: uploadF32Buffer(packed.w13DenomF32, `L${i}.w13_nvfp4_denom`),
      rowInterleaved: true,
    };
    downProj = {
      format: 'nvfp4',
      weights: uploadBytesBuffer(packed.w2WeightsU8, `L${i}.w2_nvfp4_u8`),
      scales: uploadBytesBuffer(packed.w2ScalesE4M3, `L${i}.w2_nvfp4_sc`),
      amax: uploadF32Buffer(packed.w2AmaxF32, `L${i}.w2_nvfp4_amax`),
      outerScaleDenom: uploadF32Buffer(packed.w2DenomF32, `L${i}.w2_nvfp4_denom`),
      rowInterleaved: false,
    };
  } else {
    mxfp8LayerCount += 1;
    gateUpProj = {
      format: 'mxfp8',
      weights: uploadBytesBuffer(packed.w13WeightsE4M3, `L${i}.w13_mxfp8_e4m3`),
      scales: uploadBytesBuffer(packed.w13ScalesUE8M0, `L${i}.w13_mxfp8_ue8m0`),
      rowInterleaved: true,
    };
    downProj = {
      format: 'mxfp8',
      weights: uploadBytesBuffer(packed.w2WeightsE4M3, `L${i}.w2_mxfp8_e4m3`),
      scales: uploadBytesBuffer(packed.w2ScalesUE8M0, `L${i}.w2_mxfp8_ue8m0`),
      rowInterleaved: false,
    };
  }

  const lw = {
    attentionInputQuery: i > 0 ? uploadF32Buffer(t[`${p}.attention_input.query`].b64, `L${i}.attn_q`) : null,
    mlpInputQuery: uploadF32Buffer(t[`${p}.mlp_input.query`].b64, `L${i}.mlp_q`),
    inputLayernorm: isSliding ? uploadF32Buffer(t[`${p}.input_layernorm.weight`].b64, `L${i}.in_norm`) : null,
    qInputLayernorm: !isSliding ? uploadF32Buffer(t[`${p}.q_input_layernorm.weight`].b64, `L${i}.q_norm`) : null,
    kInputLayernorm: !isSliding ? uploadF32Buffer(t[`${p}.k_input_layernorm.weight`].b64, `L${i}.k_norm`) : null,
    vInputLayernorm: !isSliding ? uploadF32Buffer(t[`${p}.v_input_layernorm.weight`].b64, `L${i}.v_norm`) : null,
    postAttentionLayernorm: uploadF32Buffer(t[`${p}.post_attention_layernorm.weight`].b64, `L${i}.post_attn_norm`),
    qProj: uploadWeight2D(t[`${p}.self_attn.q_proj.linear.weight`].b64, qWidth, cfg.hiddenSize, `L${i}.q_proj`),
    qNormScale: uploadF32Buffer(t[`${p}.self_attn.q_proj.norm.scale`].b64, `L${i}.q_scale`),
    kProj: uploadWeight2D(t[`${p}.self_attn.k_proj.linear.weight`].b64, kvWidth, cfg.hiddenSize, `L${i}.k_proj`),
    vProj: uploadWeight2D(t[`${p}.self_attn.v_proj.linear.weight`].b64, kvWidth, cfg.hiddenSize, `L${i}.v_proj`),
    kSconvWeight: isSliding ? uploadF32Buffer(t[`${p}.self_attn.k_proj.sconv.conv1d.weight`].b64, `L${i}.k_sconv`) : null,
    vSconvWeight: isSliding ? uploadF32Buffer(t[`${p}.self_attn.v_proj.sconv.conv1d.weight`].b64, `L${i}.v_sconv`) : null,
    kSconvStaticWeight: !isSliding ? uploadF32Buffer(t[`${p}.self_attn.k_proj.sconv.static_weight`].b64, `L${i}.k_sconv_st`) : null,
    kSconvWeightProj: !isSliding ? uploadWeight2D(t[`${p}.self_attn.k_proj.sconv.weight_proj.weight`].b64, cfg.numKVHeads * cfg.sconvKernelSize, cfg.hiddenSize, `L${i}.k_sconv_wp`) : null,
    vSconvStaticWeight: !isSliding ? uploadF32Buffer(t[`${p}.self_attn.v_proj.sconv.static_weight`].b64, `L${i}.v_sconv_st`) : null,
    vSconvWeightProj: !isSliding ? uploadWeight2D(t[`${p}.self_attn.v_proj.sconv.weight_proj.weight`].b64, cfg.numKVHeads * cfg.sconvKernelSize, cfg.hiddenSize, `L${i}.v_sconv_wp`) : null,
    relLinear: uploadWeight2D(t[`${p}.self_attn.relative_position_bias.linear.weight`].b64, cfg.numHeads * cfg.dRel, cfg.hiddenSize, `L${i}.rel_lin`),
    relNormScale: uploadF32Buffer(t[`${p}.self_attn.relative_position_bias.norm.scale`].b64, `L${i}.rel_scale`),
    relProj: uploadF32Buffer(t[`${p}.self_attn.relative_position_bias.proj`].b64, `L${i}.rel_proj`),
    sinkProj: uploadWeight2D(t[`${p}.self_attn.sink_proj.weight`].b64, cfg.numHeads, cfg.hiddenSize, `L${i}.sink_proj`),
    oGateProj: uploadWeight2D(t[`${p}.self_attn.o_proj.gate_proj.weight`].b64, qWidth, cfg.hiddenSize, `L${i}.o_gate`),
    oProj: uploadWeight2D(t[`${p}.self_attn.o_proj.linear.weight`].b64, cfg.hiddenSize, qWidth, `L${i}.o_proj`),
    postAttnConvWeight: uploadF32Buffer(t[`${p}.post_attention_convolution.conv1d.weight`].b64, `L${i}.post_attn_conv`),
    postMlpConvWeight: uploadF32Buffer(t[`${p}.post_mlp_convolution.conv1d.weight`].b64, `L${i}.post_mlp_conv`),
    moe: {
      routerWeight: uploadWeight2D(t[`${p}.mlp.gate.weight`].b64, cfg.numExperts, cfg.hiddenSize, `L${i}.moe_router`),
      correctionBias: uploadF32Buffer(t[`${p}.mlp.gate.e_score_correction_bias`].b64, `L${i}.moe_bias`),
      gateUpProj,
      downProj,
    },
  };

  if (isCore) {
    const loadGate = (key) => ({
      downProj: uploadWeight2D(t[`${p}.${key}.down_proj.weight`].b64, cfg.gateRank, 2 * cfg.hiddenSize, `L${i}.${key}.down`),
      forgetGateProj: uploadWeight2D(t[`${p}.${key}.forget_gate_proj.weight`].b64, cfg.hiddenSize, cfg.gateRank, `L${i}.${key}.forget`),
      messageGateProj: uploadWeight2D(t[`${p}.${key}.message_gate_proj.weight`].b64, cfg.hiddenSize, cfg.gateRank, `L${i}.${key}.msg`),
    });
    lw.qMessageGate = loadGate('q_message_gate');
    lw.kMessageGate = loadGate('k_message_gate');
    lw.vMessageGate = loadGate('v_message_gate');
    lw.mlpMessageGate = loadGate('mlp_message_gate');
  }
  layerWeights.set(`layer_${i}`, lw);
}

assert.equal(nvfp4LayerCount, 20, 'Layers 0..19 must be native packed NVFP4');
assert.equal(mxfp8LayerCount, 4, 'Layers 20..23 must be native packed MXFP8');

state.weights.set('embed', uploadWeight2D(t['model.embed_tokens.weight'].b64, cfg.embeddingVocabSize, cfg.hiddenSize, 'embed'));
state.weights.set('embed_norm', uploadF32Buffer(t['model.embed_tokens.embed_norm.weight'].b64, 'embed_norm'));
state.weights.set('final_input_query', uploadF32Buffer(t['model.final_input.query'].b64, 'final_input_query'));
state.weights.set('message_input_query', uploadF32Buffer(t['model.message_input.query'].b64, 'message_input_query'));
state.weights.set('final_norm', uploadF32Buffer(t['model.norm.weight'].b64, 'final_norm'));
state.weights.set('lm_head', uploadWeight2D(t['lm_head.weight'].b64, cfg.vocabSize, cfg.hiddenSize, 'lm_head'));
for (const [k, v] of layerWeights.entries()) {
  state.weights.set(k, v);
}

const kvCache = createKVCache(modelConfig, true, false, baseRuntime.inference);
assert.ok(kvCache instanceof MixedGeometryKVCache);
const summary = kvCache.getSlotGeometrySummary();
assert.equal(summary.ringSlots, 40);
assert.equal(summary.contiguousSlots, 8);
state.kvCache = kvCache;
state.loopSession = createLoopSlotSession(modelConfig);
state.decodeBuffers = new DecodeBufferManager({
  hiddenSize: cfg.hiddenSize,
  activationDtype: 'f32',
});

const generator = new PipelineGenerator(state);
const tokens = fixture.tokens;
const PARITY_TOL = 2e-4;
const baseOpts = { useChatTemplate: false, disableSpeculative: true };

// 1. Uneven chunked prefill [3, 2, 2] + cached decode [7, 8, 9] crossing sliding wrap!
state.kvCache.clear();
state.loopSession.reset();
state.currentSeqLen = 0;

let prefillLogits = null;
for (const [start, end] of [[0, 3], [3, 5], [5, 7]]) {
  prefillLogits = await generator._prefillInputIdsToLogits(tokens.slice(start, end), baseOpts);
}
const diffPrefill7 = maxAbsDiff(prefillLogits, fixture.uncachedLogits['7']);
assert.ok(diffPrefill7 < PARITY_TOL, `Mixed packed prefill [3,2,2] diff=${diffPrefill7}`);
assert.equal(argmax(prefillLogits), argmax(fixture.uncachedLogits['7']));

let maxDecodeDiff = 0;
for (const pos of [7, 8, 9]) {
  const { logits: stepLogits } = await generator.decodeStepLogits(tokens.slice(0, pos + 1), baseOpts);
  assert.equal(stepLogits.length, cfg.vocabSize);
  const key = String(pos + 1);
  const dCached = maxAbsDiff(stepLogits, fixture.cachedLogits[key]);
  const dUncached = maxAbsDiff(stepLogits, fixture.uncachedLogits[key]);
  maxDecodeDiff = Math.max(maxDecodeDiff, dCached, dUncached);
  assert.ok(dCached < PARITY_TOL, `Mixed packed decode pos=${pos} vs cached diff=${dCached}`);
  assert.ok(dUncached < PARITY_TOL, `Mixed packed decode pos=${pos} vs uncached diff=${dUncached}`);
  assert.equal(argmax(stepLogits), argmax(fixture.uncachedLogits[key]), `Greedy token mismatch at pos=${pos}`);
}

// 2. Full 10-token one-shot prefill vs Transformers uncached
state.kvCache.clear();
state.loopSession.reset();
state.currentSeqLen = 0;
const full10Logits = await generator._prefillInputIdsToLogits(tokens.slice(0, 10), baseOpts);
const diffFull10 = maxAbsDiff(full10Logits, fixture.uncachedLogits['10']);
assert.ok(diffFull10 < PARITY_TOL, `Mixed packed full10 diff=${diffFull10}`);
assert.equal(argmax(full10Logits), argmax(fixture.uncachedLogits['10']));

state.decodeBuffers.release();
state.loopSession.destroy();
state.kvCache.destroy();
for (const b of allocatedBuffers) b.destroy();

console.log(
  `inkling2-mixed-packed-pipeline-physical.test: ALL PASSED! ` +
  `20 NVFP4 + 4 MXFP8 layers (48 slots, zero bank dequant): ` +
  `prefill[3,2,2] maxDiff=${diffPrefill7.toExponential(2)}, ` +
  `decode[7..9] maxDiff=${maxDecodeDiff.toExponential(2)}, ` +
  `full10 maxDiff=${diffFull10.toExponential(2)}`
);
process.exit(0);
