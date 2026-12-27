// Shared setup for physical tests of the tiny Inkling 2 fixture: 24 layers, 48 loop slots
// (40 sliding rings of 4 rows, 8 full), weights and reference logits from Transformers 5.24.0.
// Opens a physical WebGPU device; fails when none is available.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { bootstrapNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { maxAbsDiff as compareMaxAbsDiff } from './max-abs-diff.js';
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

export async function createInkling2TinyPipeline() {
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
    return compareMaxAbsDiff(b, a, 'logits').value;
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
    activePlanId: executionPlan.id,
  };

  // Upload all weights from the Transformers 5.24.0 golden fixture
  const H = cfg.hiddenSize;
  const Q = cfg.numHeads * cfg.headDim;
  const KV = cfg.numKVHeads * cfg.headDim;
  const D_REL = cfg.loopArchitecture.dRel;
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


  return {
    fixture, cfg, device, state, generator, baseOpts, baseRuntime, modelConfig, executionSchedule,
    executionPlan, allocatedBuffers, resetSequence, decodeF32, uploadWeight2D, argmax, maxAbsDiff,
    H, Q, KV,
  };
}
