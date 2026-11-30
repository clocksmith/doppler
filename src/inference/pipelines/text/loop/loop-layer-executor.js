import { acquireBuffer, releaseBuffer } from '../../../../memory/buffer-pool.js';
import { createTensor } from '../../../../gpu/tensor.js';
import { runMatmul, recordMatmul } from '../../../../gpu/kernels/matmul.js';
import { runRMSNorm, recordRMSNorm } from '../../../../gpu/kernels/rmsnorm.js';
import { runResidualAdd, recordResidualAdd } from '../../../../gpu/kernels/residual.js';
import { castF32ToF16 } from '../../../../gpu/kernels/cast.js';
import { getWeightBuffer } from '../loading/weights.js';
import { getLoRAModule } from '../lora.js';
import { applyLoRA } from '../lora-apply.js';
import {
  runInklingDepthMixer,
  runInklingExtractQuery,
  runInklingMessageGate,
  runInklingStaticShortConv,
  runInklingDynamicShortConv,
  runInklingHeadNorm,
  runInklingScaledL2Clip,
  runInklingSigmoidGate,
  runInklingAttention,
  runInklingMoE,
} from '../../../../gpu/kernels/inkling-ops.js';

/** @typedef {import('../../../../gpu/command-recorder.js').CommandRecorder} CommandRecorder */
/** @typedef {import('../../../../gpu/weight-buffer.js').WeightBuffer} WeightBuffer */
/** @typedef {import('../../../kv-cache/mixed-geometry.js').MixedGeometryKVCache} MixedGeometryKVCache */
/** @typedef {import('./loop-session.js').LoopSlotSession} LoopSlotSession */
/** @typedef {import('../config.js').ParsedModelConfig} ParsedModelConfig */
/** @typedef {import('../../../../gpu/kernels/inkling-ops.js').InklingMessageGateWeights} InklingMessageGateWeights */
/** @typedef {import('../../../../gpu/kernels/inkling-ops.js').InklingMoEWeights} InklingMoEWeights */

/**
 * @typedef {{
 *   attentionInputQuery?: GPUBuffer | null;
 *   mlpInputQuery: GPUBuffer;
 *   inputLayernorm?: GPUBuffer;
 *   qInputLayernorm?: GPUBuffer;
 *   kInputLayernorm?: GPUBuffer;
 *   vInputLayernorm?: GPUBuffer;
 *   postAttentionLayernorm: GPUBuffer;
 *   postAttnConvWeight: GPUBuffer;
 *   postMlpConvWeight: GPUBuffer;
 *   qProj: WeightBuffer | GPUBuffer;
 *   qNormScale: GPUBuffer;
 *   kProj: WeightBuffer | GPUBuffer;
 *   kSconvWeight?: GPUBuffer;
 *   kSconvStaticWeight?: GPUBuffer;
 *   kSconvWeightProj?: WeightBuffer | GPUBuffer;
 *   vProj: WeightBuffer | GPUBuffer;
 *   vSconvWeight?: GPUBuffer;
 *   vSconvStaticWeight?: GPUBuffer;
 *   vSconvWeightProj?: WeightBuffer | GPUBuffer;
 *   oGateProj: WeightBuffer | GPUBuffer;
 *   oProj: WeightBuffer | GPUBuffer;
 *   sinkProj: WeightBuffer | GPUBuffer;
 *   relLinear: WeightBuffer | GPUBuffer;
 *   relNormScale: GPUBuffer;
 *   relProj: GPUBuffer;
 *   qMessageGate?: InklingMessageGateWeights;
 *   kMessageGate?: InklingMessageGateWeights;
 *   vMessageGate?: InklingMessageGateWeights;
 *   mlpMessageGate?: InklingMessageGateWeights;
 *   moe: InklingMoEWeights;
 * }} InklingLayerWeights
 */

/** @param {CommandRecorder | null | undefined} recorder @param {GPUBuffer | null | undefined} buffer */
function releaseTemp(recorder, buffer) {
  if (!buffer) return;
  if (recorder) {
    recorder.trackTemporaryBuffer(buffer);
  } else {
    releaseBuffer(buffer);
  }
}

/** @param {CommandRecorder | null | undefined} recorder @param {GPUBuffer} inputBuf @param {WeightBuffer | GPUBuffer} weight @param {number} M @param {number} N @param {number} K @param {string} role @param {import('../lora-types.js').LoRAModuleWeights | null} [adapter] */
async function doMatmul(recorder, inputBuf, weight, M, N, K, role, adapter = null) {
  const inputTensor = createTensor(inputBuf, 'f32', [M, K], role);
  const options = /** @type {const} */ ({
    transposeB: true,
    outputDtype: 'f32',
    role,
  });
  const projected = recorder
    ? await recordMatmul(recorder, inputTensor, weight, M, N, K, options)
    : await runMatmul(inputTensor, weight, M, N, K, options);
  if (!adapter) return projected;

  let combined;
  try {
    combined = await applyLoRA(inputTensor, projected, adapter, { M, N, K },
      getWeightBuffer, recorder ?? undefined);
    return combined;
  } finally {
    if (combined?.buffer !== projected.buffer) {
      releaseTemp(recorder, projected.buffer);
    }
  }
}

/** @param {CommandRecorder | null | undefined} recorder @param {GPUBuffer} inputBuf @param {GPUBuffer} weightBuf @param {number} numTokens @param {number} hiddenSize @param {number} eps */
async function doRMSNormF32(recorder, inputBuf, weightBuf, numTokens, hiddenSize, eps) {
  const inputTensor = createTensor(inputBuf, 'f32', [numTokens, hiddenSize], 'inkling_rmsnorm_in');
  const opts = {
    batchSize: numTokens,
    hiddenSize,
    rmsNormWeightOffset: false,
  };
  if (recorder) {
    return recordRMSNorm(recorder, inputTensor, weightBuf, eps, opts);
  }
  return runRMSNorm(inputTensor, weightBuf, eps, opts);
}

/** @param {CommandRecorder | null | undefined} recorder @param {GPUBuffer} aBuf @param {GPUBuffer} bBuf @param {number} count */
async function doAddF32(recorder, aBuf, bBuf, count) {
  const aTensor = createTensor(aBuf, 'f32', [count], 'inkling_add_a');
  const bTensor = createTensor(bBuf, 'f32', [count], 'inkling_add_b');
  if (recorder) {
    return recordResidualAdd(recorder, aTensor, bTensor, count);
  }
  return runResidualAdd(aTensor, bTensor, count);
}

/** @param {CommandRecorder | null | undefined} recorder @param {MixedGeometryKVCache} kvCache @param {number} stateSlotId @param {GPUBuffer} kBuf @param {GPUBuffer} vBuf @param {number} startPos @param {number} numTokens @param {number} kvWidth */
async function writeKVSlot(recorder, kvCache, stateSlotId, kBuf, vBuf, startPos, numTokens, kvWidth) {
  if (kvCache.kvDtype === 'f16') {
    if (recorder) {
      await kvCache.recordUpdateF32ToF16FromGPU(recorder, stateSlotId, kBuf, vBuf, startPos, numTokens);
      return;
    }
    const kTensor = createTensor(kBuf, 'f32', [numTokens, kvWidth], 'inkling_k_f32');
    const vTensor = createTensor(vBuf, 'f32', [numTokens, kvWidth], 'inkling_v_f32');
    const kF16 = await castF32ToF16(kTensor);
    const vF16 = await castF32ToF16(vTensor);
    try {
      kvCache.updateFromGPU(stateSlotId, kF16.buffer, vF16.buffer, startPos, numTokens);
    } finally {
      releaseBuffer(kF16.buffer);
      releaseBuffer(vF16.buffer);
    }
    return;
  }
  if (recorder) {
    kvCache.recordUpdateFromGPU(recorder, stateSlotId, kBuf, vBuf, startPos, numTokens);
  } else {
    kvCache.updateFromGPU(stateSlotId, kBuf, vBuf, startPos, numTokens);
  }
}

/** @type {typeof import('./loop-layer-executor.js').processInklingLoopLayer} */
export async function processInklingLoopLayer(step, hiddenBuffer, blockStates, messagesBuffer, numTokens, startPos, context) {
  const config = /** @type {ParsedModelConfig} */ (context.config);
  const weights = /** @type {Map<string, InklingLayerWeights>} */ (context.weights);
  const kvCache = /** @type {MixedGeometryKVCache | null | undefined} */ (context.kvCache);
  const loopSession = /** @type {LoopSlotSession | null | undefined} */ (context.loopSession);
  const recorder = /** @type {CommandRecorder | null | undefined} */ (context.recorder);
  const target = recorder ?? null;
  const {
    weightLayerId,
    stateSlotId,
    layerType,
    isBlockBoundary,
  } = step;

  const layerWeights = weights.get(`layer_${weightLayerId}`);
  const lora = /** @type {import('../lora-types.js').LoRAAdapter | null | undefined} */ (context.lora);
  // Repeated steps share the physical layer's projections and adapter weights.
  const layerAdapter = (/** @type {import('../lora-types.js').LoRAModuleName} */ moduleName) =>
    getLoRAModule(lora, weightLayerId, moduleName);
  if (!layerWeights) {
    throw new Error(`[InklingLoop] Missing weights for layer_${weightLayerId}.`);
  }
  if (!loopSession) {
    throw new Error('[InklingLoop] LoopSlotSession is required for fixed-loop layer execution.');
  }
  if (!kvCache) {
    throw new Error('[InklingLoop] MixedGeometryKVCache is required for fixed-loop layer execution.');
  }

  const loopArch = /** @type {Record<string, unknown>} */ (config.loopArchitecture ?? {});
  const hiddenSize = config.hiddenSize;
  const numHeads = config.numHeads;
  const numKVHeads = config.numKVHeads;
  const headDim = config.headDim;
  const kvWidth = numKVHeads * headDim;
  const qWidth = numHeads * headDim;
  const eps = config.rmsNormEps ?? 1e-6;
  const isSliding = layerType === 'sliding_attention';
  const slidingWindow = config.slidingWindow ?? 0;
  const dRel = Number(loopArch.dRel ?? 16);
  const relExtent = isSliding ? slidingWindow : Number(loopArch.relExtent ?? 1024);
  const qkL2ClipThreshold = Number(loopArch.qkL2ClipThreshold ?? 22.627416997969522);
  const relL2ClipThreshold = Number(loopArch.relL2ClipThreshold ?? 8.0);
  const logAlpha = Number(loopArch.logScalingAlpha ?? 0.1);
  const logNFloor = Number(loopArch.logScalingNFloor ?? 8192);
  const convKernelSize = Number(loopArch.sconvKernelSize ?? loopSession.convKernelSize);
  const gateRank = Number(config.executionSchedule?.gateRank ?? loopArch.gateRank ?? 64);
  const intermediateSize = config.moeExpertIntermediateSize ?? config.intermediateSize;
  const numExperts = config.numExperts;
  const topK = config.moeTopK;
  const routeScale = Number(loopArch.routeScale ?? 8.0);
  const gateSoftcap = Number(loopArch.mlpGateSoftcap ?? 4.0);
  const upSoftcap = Number(loopArch.mlpUpSoftcap ?? 25.0);

  /** @type {GPUBuffer[]} */
  const temps = [];
  /** @param {GPUBuffer} buf @returns {GPUBuffer} */
  const track = (buf) => {
    if (buf) temps.push(buf);
    return buf;
  };

  try {
    // 1. Attention depth-residual input
    let queryIn = hiddenBuffer;
    let keyIn = hiddenBuffer;
    let valueIn = hiddenBuffer;

    if (layerWeights.attentionInputQuery) {
      const depthInputs = [...blockStates, hiddenBuffer];
      if (isSliding) {
        const mixed = await runInklingDepthMixer(target, depthInputs, layerWeights.attentionInputQuery, {
          numTokens,
          numQueries: 1,
          hiddenSize,
          eps,
        });
        queryIn = keyIn = valueIn = track(mixed.buffer);
      } else {
        const mixed3 = await runInklingDepthMixer(target, depthInputs, layerWeights.attentionInputQuery, {
          numTokens,
          numQueries: 3,
          hiddenSize,
          eps,
        });
        track(mixed3.buffer);
        queryIn = track((await runInklingExtractQuery(target, mixed3.buffer, { numTokens, numQueries: 3, queryIdx: 0, hiddenSize })).buffer);
        keyIn = track((await runInklingExtractQuery(target, mixed3.buffer, { numTokens, numQueries: 3, queryIdx: 1, hiddenSize })).buffer);
        valueIn = track((await runInklingExtractQuery(target, mixed3.buffer, { numTokens, numQueries: 3, queryIdx: 2, hiddenSize })).buffer);
      }
    }

    // 2. Prior-pass message gates (passes 2 & 3) + Input RMSNorm(s)
    /** @type {GPUBuffer | null} */
    let mlpMsg = null;
    /** @type {GPUBuffer} */
    let qNormed;
    /** @type {GPUBuffer} */
    let kNormed;
    /** @type {GPUBuffer} */
    let vNormed;

    if (messagesBuffer) {
      const qMsg = track((await runInklingExtractQuery(target, messagesBuffer, { numTokens, numQueries: 4, queryIdx: 0, hiddenSize })).buffer);
      const kMsg = track((await runInklingExtractQuery(target, messagesBuffer, { numTokens, numQueries: 4, queryIdx: 1, hiddenSize })).buffer);
      const vMsg = track((await runInklingExtractQuery(target, messagesBuffer, { numTokens, numQueries: 4, queryIdx: 2, hiddenSize })).buffer);
      mlpMsg = track((await runInklingExtractQuery(target, messagesBuffer, { numTokens, numQueries: 4, queryIdx: 3, hiddenSize })).buffer);

      const qGated = track((await runInklingMessageGate(target, queryIn, qMsg, /** @type {InklingMessageGateWeights} */ (layerWeights.qMessageGate), { numTokens, hiddenSize, gateRank, eps })).buffer);
      const kGated = track((await runInklingMessageGate(target, keyIn, kMsg, /** @type {InklingMessageGateWeights} */ (layerWeights.kMessageGate), { numTokens, hiddenSize, gateRank, eps })).buffer);
      const vGated = track((await runInklingMessageGate(target, valueIn, vMsg, /** @type {InklingMessageGateWeights} */ (layerWeights.vMessageGate), { numTokens, hiddenSize, gateRank, eps })).buffer);

      if (isSliding) {
        const sharedLn = /** @type {GPUBuffer} */ (layerWeights.inputLayernorm);
        qNormed = track((await doRMSNormF32(recorder, qGated, sharedLn, numTokens, hiddenSize, eps)).buffer);
        kNormed = track((await doRMSNormF32(recorder, kGated, sharedLn, numTokens, hiddenSize, eps)).buffer);
        vNormed = track((await doRMSNormF32(recorder, vGated, sharedLn, numTokens, hiddenSize, eps)).buffer);
      } else {
        qNormed = track((await doRMSNormF32(recorder, qGated, /** @type {GPUBuffer} */ (layerWeights.qInputLayernorm), numTokens, hiddenSize, eps)).buffer);
        kNormed = track((await doRMSNormF32(recorder, kGated, /** @type {GPUBuffer} */ (layerWeights.kInputLayernorm), numTokens, hiddenSize, eps)).buffer);
        vNormed = track((await doRMSNormF32(recorder, vGated, /** @type {GPUBuffer} */ (layerWeights.vInputLayernorm), numTokens, hiddenSize, eps)).buffer);
      }
    } else if (isSliding) {
      const sharedNormed = track((await doRMSNormF32(recorder, queryIn, /** @type {GPUBuffer} */ (layerWeights.inputLayernorm), numTokens, hiddenSize, eps)).buffer);
      qNormed = kNormed = vNormed = sharedNormed;
    } else {
      qNormed = track((await doRMSNormF32(recorder, queryIn, /** @type {GPUBuffer} */ (layerWeights.qInputLayernorm), numTokens, hiddenSize, eps)).buffer);
      kNormed = track((await doRMSNormF32(recorder, keyIn, /** @type {GPUBuffer} */ (layerWeights.kInputLayernorm), numTokens, hiddenSize, eps)).buffer);
      vNormed = track((await doRMSNormF32(recorder, valueIn, /** @type {GPUBuffer} */ (layerWeights.vInputLayernorm), numTokens, hiddenSize, eps)).buffer);
    }

    // 3. Q, K, V projections + short convs + head norms/clips/log-scaling
    const qRaw = track((await doMatmul(recorder, qNormed, layerWeights.qProj, numTokens, qWidth, hiddenSize, 'inkling_q_proj', layerAdapter('q_proj'))).buffer);
    const qStates = track((await runInklingScaledL2Clip(target, qRaw, layerWeights.qNormScale, {
      numTokens,
      numHeads,
      headDim,
      startPos,
      useLogScale: !isSliding,
      threshold: qkL2ClipThreshold,
      logAlpha,
      logNFloor,
    })).buffer);

    const kRaw = track((await doMatmul(recorder, kNormed, layerWeights.kProj, numTokens, kvWidth, hiddenSize, 'inkling_k_proj', layerAdapter('k_proj'))).buffer);
    let kConv;
    if (isSliding) {
      kConv = track((await runInklingStaticShortConv(
        target,
        kRaw,
        loopSession.getBuffer('kConv'),
        /** @type {GPUBuffer} */ (layerWeights.kSconvWeight),
        {
          numTokens,
          width: kvWidth,
          kernelSize: convKernelSize,
          slotOffset: loopSession.getSlotOffsetFloats('kConv', stateSlotId),
        }
      )).buffer);
    } else {
      const kDynW = track((await doMatmul(
        recorder,
        kNormed,
        /** @type {WeightBuffer | GPUBuffer} */ (layerWeights.kSconvWeightProj),
        numTokens,
        numKVHeads * convKernelSize,
        hiddenSize,
        'inkling_k_sconv_wproj'
      )).buffer);
      kConv = track((await runInklingDynamicShortConv(
        target,
        kRaw,
        loopSession.getBuffer('kConv'),
        /** @type {GPUBuffer} */ (layerWeights.kSconvStaticWeight),
        kDynW,
        {
          numTokens,
          width: kvWidth,
          kernelSize: convKernelSize,
          slotOffset: loopSession.getSlotOffsetFloats('kConv', stateSlotId),
          numHeads: numKVHeads,
          headDim,
        }
      )).buffer);
    }
    const kStates = track((await runInklingHeadNorm(target, kConv, {
      numTokens,
      numHeads: numKVHeads,
      headDim,
      mode: 'l2_clip',
      param: qkL2ClipThreshold,
    })).buffer);

    const vRaw = track((await doMatmul(recorder, vNormed, layerWeights.vProj, numTokens, kvWidth, hiddenSize, 'inkling_v_proj', layerAdapter('v_proj'))).buffer);
    let vConv;
    if (isSliding) {
      vConv = track((await runInklingStaticShortConv(
        target,
        vRaw,
        loopSession.getBuffer('vConv'),
        /** @type {GPUBuffer} */ (layerWeights.vSconvWeight),
        {
          numTokens,
          width: kvWidth,
          kernelSize: convKernelSize,
          slotOffset: loopSession.getSlotOffsetFloats('vConv', stateSlotId),
        }
      )).buffer);
    } else {
      const vDynW = track((await doMatmul(
        recorder,
        vNormed,
        /** @type {WeightBuffer | GPUBuffer} */ (layerWeights.vSconvWeightProj),
        numTokens,
        numKVHeads * convKernelSize,
        hiddenSize,
        'inkling_v_sconv_wproj'
      )).buffer);
      vConv = track((await runInklingDynamicShortConv(
        target,
        vRaw,
        loopSession.getBuffer('vConv'),
        /** @type {GPUBuffer} */ (layerWeights.vSconvStaticWeight),
        vDynW,
        {
          numTokens,
          width: kvWidth,
          kernelSize: convKernelSize,
          slotOffset: loopSession.getSlotOffsetFloats('vConv', stateSlotId),
          numHeads: numKVHeads,
          headDim,
        }
      )).buffer);
    }
    const vStates = track((await runInklingHeadNorm(target, vConv, {
      numTokens,
      numHeads: numKVHeads,
      headDim,
      mode: 'rmsnorm',
      param: eps,
    })).buffer);

    // 4. Relative bias states, sinks, and in-tile attention (reads past keys from
    // untouched KV cache and current-chunk keys from kStates/vStates so ring slots
    // are never clobbered before earlier tokens in the chunk read them!)
    const relRaw = track((await doMatmul(recorder, qNormed, layerWeights.relLinear, numTokens, numHeads * dRel, hiddenSize, 'inkling_rel_linear')).buffer);
    const relStates = track((await runInklingScaledL2Clip(target, relRaw, layerWeights.relNormScale, {
      numTokens,
      numHeads,
      headDim: dRel,
      startPos,
      useLogScale: !isSliding,
      threshold: relL2ClipThreshold,
      logAlpha,
      logNFloor,
    })).buffer);
    const sinks = track((await doMatmul(recorder, qNormed, layerWeights.sinkProj, numTokens, numHeads, hiddenSize, 'inkling_sink_proj')).buffer);

    const kvBufs = kvCache.getGPUBuffers(stateSlotId);
    if (!kvBufs || !('keysGPU' in kvBufs) || !('valuesGPU' in kvBufs)) {
      throw new Error(`[InklingLoop] Missing GPU KV buffers at slot ${stateSlotId}.`);
    }
    const kvCapacity = kvCache.layerSpecs[stateSlotId]?.capacityTokens ?? kvCache.maxSeqLen;
    const attnRaw = track((await runInklingAttention(target, {
      qBuf: qStates,
      kCache: kvBufs.keysGPU,
      vCache: kvBufs.valuesGPU,
      kNew: kStates,
      vNew: vStates,
      relStates,
      relProj: layerWeights.relProj,
      sinks,
    }, {
      numTokens,
      startPos,
      numHeads,
      numKVHeads,
      headDim,
      kvCapacity,
      windowSize: slidingWindow,
      isSliding,
      isRing: kvBufs.layout === 'ring',
      dRel,
      relExtent,
      kvDtype: kvCache.kvDtype === 'f16' ? 'f16' : 'f32',
    })).buffer);

    // 5. Commit current chunk K/V into stateSlotId AFTER attention has read untouched past ring entries.
    await writeKVSlot(recorder, kvCache, stateSlotId, kStates, vStates, startPos, numTokens, kvWidth);
    loopSession.slotSeqLens[stateSlotId] = Math.max(loopSession.slotSeqLens[stateSlotId], startPos + numTokens);

    // 6. Optional fault injection hook right after ring write (for recovery/poison verification tests)
    const hook = context.onAfterLoopSlotKVWrite;
    if (typeof hook === 'function') {
      await hook(step, { startPos, numTokens });
    }

    // 7. Sigmoid-gated output projection + post-attention short conv
    const oGateLogits = track((await doMatmul(recorder, qNormed, layerWeights.oGateProj, numTokens, qWidth, hiddenSize, 'inkling_o_gate_proj', layerAdapter('o_gate_proj'))).buffer);
    const attnGated = track((await runInklingSigmoidGate(target, attnRaw, oGateLogits, { count: numTokens * qWidth })).buffer);
    const attnOut = track((await doMatmul(recorder, attnGated, layerWeights.oProj, numTokens, hiddenSize, qWidth, 'inkling_o_proj', layerAdapter('o_proj'))).buffer);
    const postAttn = track((await runInklingStaticShortConv(
      target,
      attnOut,
      loopSession.getBuffer('postAttnConv'),
      layerWeights.postAttnConvWeight,
      {
        numTokens,
        width: hiddenSize,
        kernelSize: convKernelSize,
        slotOffset: loopSession.getSlotOffsetFloats('postAttnConv', stateSlotId),
      }
    )).buffer);

    // 8. Block-boundary residual transition (matches modeling_inkling2_loop.py lines 901-906)
    let mlpBlockStates;
    let residualBuf;
    if (isBlockBoundary) {
      mlpBlockStates = [...blockStates, hiddenBuffer];
      residualBuf = postAttn;
    } else {
      mlpBlockStates = blockStates;
      residualBuf = track((await doAddF32(recorder, hiddenBuffer, postAttn, numTokens * hiddenSize)).buffer);
    }

    // 9. MLP depth-residual input + optional mlp_message_gate + norm + MoE + post-MLP conv + residual
    let mlpInput = track((await runInklingDepthMixer(
      target,
      [...mlpBlockStates, residualBuf],
      layerWeights.mlpInputQuery,
      { numTokens, numQueries: 1, hiddenSize, eps }
    )).buffer);

    if (mlpMsg) {
      mlpInput = track((await runInklingMessageGate(
        target,
        mlpInput,
        mlpMsg,
        /** @type {InklingMessageGateWeights} */ (layerWeights.mlpMessageGate),
        { numTokens, hiddenSize, gateRank, eps }
      )).buffer);
    }

    const mlpNormed = track((await doRMSNormF32(recorder, mlpInput, layerWeights.postAttentionLayernorm, numTokens, hiddenSize, eps)).buffer);
    const moeOut = track((await runInklingMoE(target, mlpNormed, layerWeights.moe, {
      numTokens,
      hiddenSize,
      intermediateSize,
      numExperts,
      topK,
      routeScale,
      gateSoftcap,
      upSoftcap,
    })).buffer);

    const postMlp = track((await runInklingStaticShortConv(
      target,
      moeOut,
      loopSession.getBuffer('postMlpConv'),
      layerWeights.postMlpConvWeight,
      {
        numTokens,
        width: hiddenSize,
        kernelSize: convKernelSize,
        slotOffset: loopSession.getSlotOffsetFloats('postMlpConv', stateSlotId),
      }
    )).buffer);

    const layerOut = (await doAddF32(recorder, residualBuf, postMlp, numTokens * hiddenSize)).buffer;

    for (const buf of temps) {
      releaseTemp(recorder, buf);
    }
    return layerOut;
  } catch (error) {
    for (const buf of temps) {
      releaseTemp(recorder, buf);
    }
    throw error;
  }
}

/** @type {typeof import('./loop-layer-executor.js').runInklingEmbedNorm} */
export async function runInklingEmbedNorm(target, embedBuf, embedNormWeight, numTokens, hiddenSize, eps) {
  const recorder = target && 'beginComputePass' in target && typeof target.beginComputePass === 'function' ? target : null;
  const out = await doRMSNormF32(recorder, embedBuf, embedNormWeight, numTokens, hiddenSize, eps);
  return out.buffer;
}

/** @type {typeof import('./loop-layer-executor.js').runInklingFinalReadout} */
export async function runInklingFinalReadout(target, blockStates, hiddenBuf, finalInputQuery, numTokens, hiddenSize, eps) {
  const out = await runInklingDepthMixer(target, [...blockStates, hiddenBuf], finalInputQuery, {
    numTokens,
    numQueries: 1,
    hiddenSize,
    eps,
  });
  return out.buffer;
}

/** @type {typeof import('./loop-layer-executor.js').runInklingMessageReadout} */
export async function runInklingMessageReadout(target, prevBlockStates, prevHiddenBuf, messageInputQuery, loopLayerIndex, numTokens, hiddenSize, eps) {
  const out = await runInklingDepthMixer(target, [...prevBlockStates, prevHiddenBuf], messageInputQuery, {
    numTokens,
    numQueries: 4,
    hiddenSize,
    queryOffset: loopLayerIndex * 4,
    eps,
  });
  return out.buffer;
}

/** @type {typeof import('./loop-layer-executor.js').cloneBufferGPU} */
export function cloneBufferGPU(target, srcBuffer, label) {
  const recorder = target && 'getEncoder' in target && typeof target.getEncoder === 'function' ? target : null;
  const dst = acquireBuffer(srcBuffer.size, srcBuffer.usage, label);
  if (recorder) {
    recorder.getEncoder().copyBufferToBuffer(srcBuffer, 0, dst, 0, srcBuffer.size);
    return dst;
  }
  const device = target && 'createCommandEncoder' in target && typeof target.createCommandEncoder === 'function' ? target : null;
  if (!device) {
    releaseBuffer(dst);
    throw new Error('cloneBufferGPU requires a recorder or GPUDevice.');
  }
  const encoder = device.createCommandEncoder({ label });
  encoder.copyBufferToBuffer(srcBuffer, 0, dst, 0, srcBuffer.size);
  device.queue.submit([encoder.finish()]);
  return dst;
}
