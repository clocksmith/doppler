import { acquireBuffer, readBuffer, releaseBuffer } from '../../memory/buffer-pool.js';
import { getDevice } from '../device.js';
import { selectRuleValue } from '../../rules/rule-registry.js';
import { createTensor } from '../tensor.js';
import { unifiedKernelWrapper, retireOrReleaseBuffer } from './kernel-execution.js';
import { runMatmul, recordMatmul } from './matmul.js';
import { WORKGROUP_SIZES } from './constants.js';

// The packed expert shaders hold one input vector in workgroup memory (MAX_IN).
const MAX_PACKED_EXPERT_INPUT = 4096;

/** @typedef {import('../command-recorder.js').CommandRecorder} CommandRecorder */
/** @typedef {import('./inkling-ops.js').BufferLike} BufferLike */
/** @typedef {import('./inkling-ops.js').KernelDispatchTarget} KernelDispatchTarget */
/** @typedef {import('./inkling-ops.js').InklingExpertWeight} InklingExpertWeight */
/** @typedef {import('./inkling-ops.js').InklingNVFP4ExpertWeight} InklingNVFP4ExpertWeight */
/** @typedef {import('./inkling-ops.js').InklingMXFP8ExpertWeight} InklingMXFP8ExpertWeight */

/** @param {BufferLike} tensorOrBuf @returns {GPUBuffer} */
function asBuffer(tensorOrBuf) {
  return 'buffer' in tensorOrBuf ? tensorOrBuf.buffer : tensorOrBuf;
}

/** @param {KernelDispatchTarget} target @returns {CommandRecorder | null} */
function asRecorder(target) {
  return target && 'beginComputePass' in target && typeof target.beginComputePass === 'function'
    ? target
    : null;
}

/** @type {typeof import('./inkling-ops.js').runInklingPackDepthState} */
export async function runInklingPackDepthState(target, src, dst, { numTokens, numStates, stateIdx, hiddenSize }) {
  const total = numTokens * hiddenSize;
  await unifiedKernelWrapper(
    'inkling_pack_depth_state',
    target,
    'f32',
    [asBuffer(src), asBuffer(dst)],
    {
      num_tokens: numTokens,
      num_states: numStates,
      state_idx: stateIdx,
      hidden_size: hiddenSize,
    },
    Math.ceil(total / WORKGROUP_SIZES.DEFAULT)
  );
}

/** @type {typeof import('./inkling-ops.js').runInklingExtractQuery} */
export async function runInklingExtractQuery(target, src, { numTokens, numQueries, queryIdx, hiddenSize, outputBuffer = null }) {
  const byteSize = numTokens * hiddenSize * 4;
  const outBuf = outputBuffer ?? acquireBuffer(byteSize, undefined, `inkling_extract_q${queryIdx}`);
  const ownsOut = outputBuffer == null;
  try {
    await unifiedKernelWrapper(
      'inkling_extract_query',
      target,
      'f32',
      [asBuffer(src), outBuf],
      {
        num_tokens: numTokens,
        num_queries: numQueries,
        query_idx: queryIdx,
        hidden_size: hiddenSize,
      },
      Math.ceil((numTokens * hiddenSize) / WORKGROUP_SIZES.DEFAULT)
    );
    return createTensor(outBuf, 'f32', [numTokens, hiddenSize], `inkling_extract_q${queryIdx}`);
  } catch (error) {
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingDepthMixer} */
export async function runInklingDepthMixer(target, stateBuffers, queryBuffer, options) {
  const {
    numTokens,
    numQueries = 1,
    hiddenSize,
    queryOffset = 0,
    eps = 1e-6,
    outputBuffer = null,
  } = options;
  const numStates = stateBuffers.length;
  if (numStates < 1 || numStates > 32) {
    throw new Error(`inkling_depth_mixer requires 1..32 depth states; got ${numStates}.`);
  }
  const recorder = asRecorder(target);
  const ownsOut = outputBuffer == null;
  // Acquired inside the try so a failed later allocation releases the earlier ones.
  let stackedBuf = null;
  let outBuf = outputBuffer;
  try {
    stackedBuf = acquireBuffer(numTokens * numStates * hiddenSize * 4, undefined, 'inkling_depth_stacked');
    outBuf ??= acquireBuffer(numTokens * numQueries * hiddenSize * 4, undefined, 'inkling_depth_out');
    for (let s = 0; s < numStates; s += 1) {
      await runInklingPackDepthState(target, stateBuffers[s], stackedBuf, {
        numTokens,
        numStates,
        stateIdx: s,
        hiddenSize,
      });
    }
    await unifiedKernelWrapper(
      'inkling_depth_mixer',
      target,
      'f32',
      [stackedBuf, asBuffer(queryBuffer), outBuf],
      {
        num_tokens: numTokens,
        num_states: numStates,
        num_queries: numQueries,
        hidden_size: hiddenSize,
        query_offset: queryOffset,
        eps,
        inv_sqrt_d: 1 / Math.sqrt(hiddenSize),
      },
      numTokens * numQueries
    );
    retireOrReleaseBuffer(recorder, stackedBuf);
    return createTensor(outBuf, 'f32', [numTokens, numQueries, hiddenSize], 'inkling_depth_out');
  } catch (error) {
    retireOrReleaseBuffer(recorder, stackedBuf);
    if (ownsOut && outBuf) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingMessageGate} */
export async function runInklingMessageGate(target, hiddenBuf, messageBuf, weights, options) {
  const { numTokens, hiddenSize, gateRank, eps = 1e-6 } = options;
  const recorder = asRecorder(target);
  // Acquired inside the try so a failed later allocation releases the earlier ones.
  let concatBuf = null;
  let downTensor = null;
  let forgetTensor = null;
  let msgTensor = null;
  let outBuf = null;
  try {
    concatBuf = acquireBuffer(numTokens * 2 * hiddenSize * 4, undefined, 'inkling_mg_concat');
    outBuf = acquireBuffer(numTokens * hiddenSize * 4, undefined, 'inkling_mg_out');
    await unifiedKernelWrapper(
      'inkling_message_gate_norm_concat',
      target,
      'f32',
      [asBuffer(hiddenBuf), asBuffer(messageBuf), concatBuf],
      {
        num_tokens: numTokens,
        hidden_size: hiddenSize,
        eps,
      },
      numTokens
    );
    const concatTensor = createTensor(concatBuf, 'f32', [numTokens, 2 * hiddenSize], 'inkling_mg_concat');
    downTensor = recorder
      ? await recordMatmul(recorder, concatTensor, weights.downProj, numTokens, gateRank, 2 * hiddenSize, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_mg_down',
      })
      : await runMatmul(concatTensor, weights.downProj, numTokens, gateRank, 2 * hiddenSize, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_mg_down',
      });
    forgetTensor = recorder
      ? await recordMatmul(recorder, downTensor, weights.forgetGateProj, numTokens, hiddenSize, gateRank, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_mg_forget',
      })
      : await runMatmul(downTensor, weights.forgetGateProj, numTokens, hiddenSize, gateRank, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_mg_forget',
      });
    msgTensor = recorder
      ? await recordMatmul(recorder, downTensor, weights.messageGateProj, numTokens, hiddenSize, gateRank, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_mg_msg',
      })
      : await runMatmul(downTensor, weights.messageGateProj, numTokens, hiddenSize, gateRank, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_mg_msg',
      });

    await unifiedKernelWrapper(
      'inkling_message_gate_mix',
      target,
      'f32',
      [asBuffer(hiddenBuf), asBuffer(messageBuf), forgetTensor.buffer, msgTensor.buffer, outBuf],
      { count: numTokens * hiddenSize },
      Math.ceil((numTokens * hiddenSize) / WORKGROUP_SIZES.DEFAULT)
    );
    retireOrReleaseBuffer(recorder, concatBuf);
    retireOrReleaseBuffer(recorder, downTensor.buffer);
    retireOrReleaseBuffer(recorder, forgetTensor.buffer);
    retireOrReleaseBuffer(recorder, msgTensor.buffer);
    return createTensor(outBuf, 'f32', [numTokens, hiddenSize], 'inkling_mg_out');
  } catch (error) {
    retireOrReleaseBuffer(recorder, concatBuf);
    retireOrReleaseBuffer(recorder, downTensor?.buffer);
    retireOrReleaseBuffer(recorder, forgetTensor?.buffer);
    retireOrReleaseBuffer(recorder, msgTensor?.buffer);
    if (outBuf) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingStaticShortConv} */
export async function runInklingStaticShortConv(target, inputBuf, historyBuf, weightBuf, options) {
  const { numTokens, width, kernelSize, slotOffset, updateHistory = true, outputBuffer = null } = options;
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * width * 4, undefined, 'inkling_static_conv_out');
  const ownsOut = outputBuffer == null;
  try {
    await unifiedKernelWrapper(
      'inkling_short_conv',
      target,
      'f32',
      [asBuffer(inputBuf), asBuffer(historyBuf), asBuffer(weightBuf), outBuf],
      {
        num_tokens: numTokens,
        width,
        kernel_size: kernelSize,
        slot_offset: slotOffset,
        inv_scale: 1 / Math.sqrt(kernelSize + 1),
      },
      Math.ceil((numTokens * width) / WORKGROUP_SIZES.DEFAULT)
    );
    if (updateHistory) {
      await unifiedKernelWrapper(
        'inkling_conv_history_update',
        target,
        'f32',
        [asBuffer(inputBuf), asBuffer(historyBuf)],
        {
          num_tokens: numTokens,
          width,
          history_len: kernelSize - 1,
          slot_offset: slotOffset,
        },
        Math.ceil(width / WORKGROUP_SIZES.DEFAULT)
      );
    }
    return createTensor(outBuf, 'f32', [numTokens, width], 'inkling_static_conv_out');
  } catch (error) {
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingDynamicShortConv} */
export async function runInklingDynamicShortConv(target, inputBuf, historyBuf, staticWeightBuf, dynamicWeightsBuf, options) {
  const { numTokens, width, kernelSize, slotOffset, numHeads, headDim, updateHistory = true, outputBuffer = null } = options;
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * width * 4, undefined, 'inkling_dyn_conv_out');
  const ownsOut = outputBuffer == null;
  try {
    await unifiedKernelWrapper(
      'inkling_dynamic_short_conv',
      target,
      'f32',
      [
        asBuffer(inputBuf),
        asBuffer(historyBuf),
        asBuffer(staticWeightBuf),
        asBuffer(dynamicWeightsBuf),
        outBuf,
      ],
      {
        num_tokens: numTokens,
        width,
        kernel_size: kernelSize,
        slot_offset: slotOffset,
        num_heads: numHeads,
        head_dim: headDim,
        inv_scale: 1 / Math.sqrt(2 * kernelSize + 1),
      },
      Math.ceil((numTokens * width) / WORKGROUP_SIZES.DEFAULT)
    );
    if (updateHistory) {
      await unifiedKernelWrapper(
        'inkling_conv_history_update',
        target,
        'f32',
        [asBuffer(inputBuf), asBuffer(historyBuf)],
        {
          num_tokens: numTokens,
          width,
          history_len: kernelSize - 1,
          slot_offset: slotOffset,
        },
        Math.ceil(width / WORKGROUP_SIZES.DEFAULT)
      );
    }
    return createTensor(outBuf, 'f32', [numTokens, width], 'inkling_dyn_conv_out');
  } catch (error) {
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingHeadNorm} */
export async function runInklingHeadNorm(target, inputBuf, options) {
  const { numTokens, numHeads, headDim, mode, param, outputBuffer = null } = options;
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * numHeads * headDim * 4, undefined, 'inkling_head_norm_out');
  const ownsOut = outputBuffer == null;
  try {
    await unifiedKernelWrapper(
      'inkling_head_norm',
      target,
      'f32',
      [asBuffer(inputBuf), outBuf],
      {
        num_tokens: numTokens,
        num_heads: numHeads,
        head_dim: headDim,
        mode: mode === 'rmsnorm' ? 1 : 0,
        param,
      },
      numTokens * numHeads
    );
    return createTensor(outBuf, 'f32', [numTokens, numHeads * headDim], 'inkling_head_norm_out');
  } catch (error) {
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingScaledL2Clip} */
export async function runInklingScaledL2Clip(target, inputBuf, scaleBuf, options) {
  const {
    numTokens,
    numHeads,
    headDim,
    startPos,
    useLogScale,
    threshold,
    logAlpha = 0.1,
    logNFloor = 8192,
    outputBuffer = null,
  } = options;
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * numHeads * headDim * 4, undefined, 'inkling_scaled_l2_clip_out');
  const ownsOut = outputBuffer == null;
  try {
    await unifiedKernelWrapper(
      'inkling_scaled_l2_clip',
      target,
      'f32',
      [asBuffer(inputBuf), asBuffer(scaleBuf), outBuf],
      {
        num_tokens: numTokens,
        num_heads: numHeads,
        head_dim: headDim,
        start_pos: startPos,
        use_log_scale: useLogScale ? 1 : 0,
        threshold,
        log_alpha: logAlpha,
        log_n_floor: logNFloor,
      },
      numTokens * numHeads
    );
    return createTensor(outBuf, 'f32', [numTokens, numHeads * headDim], 'inkling_scaled_l2_clip_out');
  } catch (error) {
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingSigmoidGate} */
export async function runInklingSigmoidGate(target, attnOutBuf, gateLogitsBuf, { count, outputBuffer = null }) {
  const outBuf = outputBuffer ?? acquireBuffer(count * 4, undefined, 'inkling_sigmoid_gate_out');
  const ownsOut = outputBuffer == null;
  try {
    await unifiedKernelWrapper(
      'inkling_sigmoid_gate',
      target,
      'f32',
      [asBuffer(attnOutBuf), asBuffer(gateLogitsBuf), outBuf],
      { count },
      Math.ceil(count / WORKGROUP_SIZES.DEFAULT)
    );
    return createTensor(outBuf, 'f32', [count], 'inkling_sigmoid_gate_out');
  } catch (error) {
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingAttention} */
export async function runInklingAttention(target, buffers, options) {
  const { qBuf, kCache, vCache, kNew, vNew, relStates, relProj, sinks } = buffers;
  const { numTokens, startPos, numHeads, numKVHeads, headDim, kvCapacity, windowSize, isSliding, isRing, dRel, relExtent, kvDtype = 'f32', outputBuffer = null } = options;
  const recorder = asRecorder(target);
  const variant = kvDtype === 'f16' ? 'f16kv' : 'f32';
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * numHeads * headDim * 4, undefined, 'inkling_attn_out');
  const ownsOut = outputBuffer == null;
  const lastPos = startPos + numTokens - 1;
  const kLen = lastPos + 1 - (isSliding && lastPos + 1 > windowSize ? lastPos + 1 - windowSize : 0);
  const uniforms = {
    num_tokens: numTokens, start_pos: startPos, num_heads: numHeads, num_kv_heads: numKVHeads,
    head_dim: headDim, kv_capacity: kvCapacity, window_size: windowSize, is_sliding: isSliding ? 1 : 0,
    is_ring: isRing ? 1 : 0, d_rel: dRel, rel_extent: relExtent, attn_scale: 1 / Math.sqrt(headDim),
  };
  const sharedInputs = [asBuffer(qBuf), asBuffer(kCache), asBuffer(vCache), asBuffer(kNew ?? kCache), asBuffer(vNew ?? vCache), asBuffer(relStates), asBuffer(relProj)];
  let partialMBuf = null;
  let partialLBuf = null;
  let partialAccBuf = null;
  try {
    if (numTokens === 1 && kLen >= 64) {
      const numSplits = kLen >= 256 ? 32 : 8;
      partialMBuf = acquireBuffer(numHeads * numSplits * 4, undefined, 'inkling_attn_partial_m');
      partialLBuf = acquireBuffer(numHeads * numSplits * 4, undefined, 'inkling_attn_partial_l');
      partialAccBuf = acquireBuffer(numHeads * numSplits * headDim * 4, undefined, 'inkling_attn_partial_acc');
      await unifiedKernelWrapper('inkling_attention_split_k', target, variant, [...sharedInputs, partialMBuf, partialLBuf, partialAccBuf], { ...uniforms, num_splits: numSplits }, numHeads * numSplits);
      await unifiedKernelWrapper('inkling_attention_split_k_reduce', target, 'f32', [partialMBuf, partialLBuf, partialAccBuf, asBuffer(sinks), outBuf], { num_heads: numHeads, head_dim: headDim, num_splits: numSplits }, numHeads);
      retireOrReleaseBuffer(recorder, partialMBuf);
      retireOrReleaseBuffer(recorder, partialLBuf);
      retireOrReleaseBuffer(recorder, partialAccBuf);
    } else {
      await unifiedKernelWrapper('inkling_attention', target, variant, [...sharedInputs, asBuffer(sinks), outBuf], uniforms, numTokens * numHeads);
    }
    return createTensor(outBuf, 'f32', [numTokens, numHeads * headDim], 'inkling_attn_out');
  } catch (error) {
    retireOrReleaseBuffer(recorder, partialMBuf);
    retireOrReleaseBuffer(recorder, partialLBuf);
    retireOrReleaseBuffer(recorder, partialAccBuf);
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @param {InklingExpertWeight} proj @returns {'f32' | 'nvfp4' | 'mxfp8'} */
function resolveExpertFormat(proj) {
  if (proj && typeof proj === 'object' && 'format' in proj) {
    const fmt = /** @type {unknown} */ (proj.format);
    if (fmt === 'nvfp4' || fmt === 'mxfp8' || fmt === 'f32') {
      return fmt;
    }
    throw new Error(`Unsupported Inkling expert weight format "${String(fmt)}".`);
  }
  return 'f32';
}

/**
 * @param {KernelDispatchTarget} target
 * @param {BufferLike} inputBuf
 * @param {InklingExpertWeight} proj
 * @param {GPUBuffer} indicesBuf
 * @param {GPUBuffer} outputBuf
 * @param {{ numTokens: number, topK: number, inDim: number, outDim: number, inputPerRoute: number }} params
 */
async function dispatchInklingExpertMatmul(target, inputBuf, proj, indicesBuf, outputBuf, {
  numTokens,
  topK,
  inDim,
  outDim,
  inputPerRoute,
}) {
  const expertFormat = resolveExpertFormat(proj);
  const variant = selectRuleValue('kernels', 'moe', 'inklingExpertMatmulVariant', { expertFormat });
  const totalRoutes = numTokens * topK;
  if (variant !== 'f32' && (inDim % 32 !== 0 || inDim > MAX_PACKED_EXPERT_INPUT)) {
    throw new Error(`Inkling packed expert matmul requires inDim divisible by 32 and at most ${MAX_PACKED_EXPERT_INPUT}; got ${inDim}.`);
  }

  if (variant === 'nvfp4') {
    const nvfp4 = /** @type {InklingNVFP4ExpertWeight} */ (proj);
    await unifiedKernelWrapper(
      'inkling_expert_matmul', target, variant,
      [asBuffer(inputBuf), asBuffer(nvfp4.weights), asBuffer(nvfp4.scales), asBuffer(nvfp4.amax), asBuffer(nvfp4.outerScaleDenom), indicesBuf, outputBuf],
      { num_tokens: numTokens, top_k: topK, in_dim: inDim, out_dim: outDim, input_per_route: inputPerRoute, row_interleaved: nvfp4.rowInterleaved ? 1 : 0 },
      [Math.ceil(outDim / WORKGROUP_SIZES.DEFAULT), totalRoutes, 1],
      { MAX_IN: inDim }
    );
    return;
  }
  if (variant === 'mxfp8') {
    const mxfp8 = /** @type {InklingMXFP8ExpertWeight} */ (proj);
    await unifiedKernelWrapper(
      'inkling_expert_matmul', target, variant,
      [asBuffer(inputBuf), asBuffer(mxfp8.weights), asBuffer(mxfp8.scales), indicesBuf, outputBuf],
      { num_tokens: numTokens, top_k: topK, in_dim: inDim, out_dim: outDim, input_per_route: inputPerRoute, row_interleaved: mxfp8.rowInterleaved ? 1 : 0 },
      [Math.ceil(outDim / WORKGROUP_SIZES.DEFAULT), totalRoutes, 1],
      { MAX_IN: inDim }
    );
    return;
  }
  const rawBuf = proj && typeof proj === 'object' && 'format' in proj ? asBuffer(proj.weights) : asBuffer(proj);
  await unifiedKernelWrapper(
    'inkling_expert_matmul', target, variant,
    [asBuffer(inputBuf), rawBuf, indicesBuf, outputBuf],
    { num_tokens: numTokens, top_k: topK, in_dim: inDim, out_dim: outDim, input_per_route: inputPerRoute },
    Math.ceil((totalRoutes * outDim) / WORKGROUP_SIZES.DEFAULT)
  );
}

/** @type {typeof import('./inkling-ops.js').runInklingExpertDequant} */
export async function runInklingExpertDequant(target, packedWeight, {
  expertIdx,
  outDim,
  inDim,
  rowInterleaved,
  outputBuffer = null,
}) {
  const expertFormat = packedWeight.format;
  const variant = selectRuleValue('kernels', 'moe', 'inklingExpertDequantVariant', { expertFormat });
  if (expertFormat === 'nvfp4' && inDim % 16 !== 0) {
    throw new Error(`Inkling NVFP4 dequant requires inDim divisible by 16; got ${inDim}.`);
  }
  if (expertFormat === 'mxfp8' && inDim % 32 !== 0) {
    throw new Error(`Inkling MXFP8 dequant requires inDim divisible by 32; got ${inDim}.`);
  }
  const interleaved = rowInterleaved ?? packedWeight.rowInterleaved ?? false;
  const total = outDim * inDim;
  const outBuf = outputBuffer ?? acquireBuffer(total * 4, undefined, `inkling_dequant_${expertFormat}`);
  const ownsOut = !outputBuffer;
  try {
    const bindings = expertFormat === 'nvfp4'
      ? [
        asBuffer(packedWeight.weights),
        asBuffer(packedWeight.scales),
        asBuffer(packedWeight.amax),
        asBuffer(packedWeight.outerScaleDenom),
        outBuf,
      ]
      : [
        asBuffer(packedWeight.weights),
        asBuffer(packedWeight.scales),
        outBuf,
      ];
    await unifiedKernelWrapper(
      'inkling_expert_dequant',
      target,
      variant,
      bindings,
      {
        expert_idx: expertIdx,
        out_dim: outDim,
        in_dim: inDim,
        row_interleaved: interleaved ? 1 : 0,
      },
      Math.ceil(total / WORKGROUP_SIZES.DEFAULT)
    );
    return createTensor(outBuf, 'f32', [outDim, inDim], `inkling_dequant_${expertFormat}`);
  } catch (error) {
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingMoE} */
export async function runInklingMoE(target, inputBuf, moeWeights, options) {
  const {
    numTokens,
    hiddenSize,
    intermediateSize,
    numExperts,
    topK,
    routeScale = 8.0,
    gateSoftcap = 4.0,
    upSoftcap = 25.0,
    outputBuffer = null,
  } = options;
  const recorder = asRecorder(target);
  const totalRoutes = numTokens * topK;

  const inTensor = createTensor(asBuffer(inputBuf), 'f32', [numTokens, hiddenSize], 'inkling_moe_in');
  let routerLogits = null;
  const ownsOut = outputBuffer == null;
  // Acquired inside the try so a failed later allocation releases the earlier ones.
  let indicesBuf = null;
  let weightsBuf = null;
  let slotsBuf = null;
  let gateUpBuf = null;
  let actBuf = null;
  let downBuf = null;
  let outBuf = outputBuffer;

  try {
    indicesBuf = acquireBuffer(totalRoutes * 4, undefined, 'inkling_moe_indices');
    weightsBuf = acquireBuffer(totalRoutes * 4, undefined, 'inkling_moe_weights');
    gateUpBuf = acquireBuffer(totalRoutes * 2 * intermediateSize * 4, undefined, 'inkling_moe_gate_up');
    actBuf = acquireBuffer(totalRoutes * intermediateSize * 4, undefined, 'inkling_moe_act');
    downBuf = acquireBuffer(totalRoutes * hiddenSize * 4, undefined, 'inkling_moe_down');
    outBuf ??= acquireBuffer(numTokens * hiddenSize * 4, undefined, 'inkling_moe_out');
    routerLogits = recorder
      ? await recordMatmul(recorder, inTensor, moeWeights.routerWeight, numTokens, numExperts, hiddenSize, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_moe_router',
      })
      : await runMatmul(inTensor, moeWeights.routerWeight, numTokens, numExperts, hiddenSize, {
        transposeB: true, outputDtype: 'f32', role: 'inkling_moe_router',
      });

    await unifiedKernelWrapper(
      'inkling_moe_router',
      target,
      'f32',
      [routerLogits.buffer, asBuffer(moeWeights.correctionBias), indicesBuf, weightsBuf],
      {
        num_tokens: numTokens,
        num_experts: numExperts,
        top_k: topK,
        route_scale: routeScale,
      },
      numTokens
    );

    if (moeWeights.placeExperts) {
      // The routes must reach the CPU before their experts can be loaded, so the recorded work is submitted here.
      const device = getDevice();
      if (!device) throw new Error('Inkling expert placement requires an active GPU device.');
      recorder?.submitPartial();
      const routes = new Uint32Array(await readBuffer(indicesBuf, totalRoutes * 4));
      // The read waited for all submitted work, so earlier layers' scratch can serve this one.
      recorder?.reclaimRetiredBuffers();
      const slots = await moeWeights.placeExperts(routes);
      slotsBuf = acquireBuffer(totalRoutes * 4, undefined, 'inkling_moe_slots');
      device.queue.writeBuffer(slotsBuf, 0, slots.buffer, slots.byteOffset, slots.byteLength);
    }
    const expertIndices = slotsBuf ?? indicesBuf;

    await dispatchInklingExpertMatmul(
      target,
      inputBuf,
      moeWeights.gateUpProj,
      expertIndices,
      gateUpBuf,
      {
        numTokens,
        topK,
        inDim: hiddenSize,
        outDim: 2 * intermediateSize,
        inputPerRoute: 0,
      }
    );

    await unifiedKernelWrapper(
      'inkling_softcapped_swiglu',
      target,
      'f32',
      [gateUpBuf, actBuf],
      {
        num_rows: totalRoutes,
        intermediate_size: intermediateSize,
        gate_softcap: gateSoftcap,
        up_softcap: upSoftcap,
      },
      Math.ceil((totalRoutes * intermediateSize) / WORKGROUP_SIZES.DEFAULT)
    );

    await dispatchInklingExpertMatmul(
      target,
      actBuf,
      moeWeights.downProj,
      expertIndices,
      downBuf,
      {
        numTokens,
        topK,
        inDim: intermediateSize,
        outDim: hiddenSize,
        inputPerRoute: 1,
      }
    );

    await unifiedKernelWrapper(
      'inkling_expert_reduce',
      target,
      'f32',
      [downBuf, weightsBuf, outBuf],
      {
        num_tokens: numTokens,
        top_k: topK,
        hidden_size: hiddenSize,
      },
      Math.ceil((numTokens * hiddenSize) / WORKGROUP_SIZES.DEFAULT)
    );

    retireOrReleaseBuffer(recorder, routerLogits.buffer);
    retireOrReleaseBuffer(recorder, indicesBuf);
    retireOrReleaseBuffer(recorder, weightsBuf);
    retireOrReleaseBuffer(recorder, slotsBuf);
    retireOrReleaseBuffer(recorder, gateUpBuf);
    retireOrReleaseBuffer(recorder, actBuf);
    retireOrReleaseBuffer(recorder, downBuf);
    return createTensor(outBuf, 'f32', [numTokens, hiddenSize], 'inkling_moe_out');
  } catch (error) {
    retireOrReleaseBuffer(recorder, routerLogits?.buffer);
    retireOrReleaseBuffer(recorder, indicesBuf);
    retireOrReleaseBuffer(recorder, weightsBuf);
    retireOrReleaseBuffer(recorder, slotsBuf);
    retireOrReleaseBuffer(recorder, gateUpBuf);
    retireOrReleaseBuffer(recorder, actBuf);
    retireOrReleaseBuffer(recorder, downBuf);
    if (ownsOut && outBuf) releaseBuffer(outBuf);
    throw error;
  }
}
