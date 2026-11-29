import { acquireBuffer, releaseBuffer } from '../../memory/buffer-pool.js';
import { createTensor } from '../tensor.js';
import { unifiedKernelWrapper } from './kernel-execution.js';
import { runMatmul, recordMatmul } from './matmul.js';
import { WORKGROUP_SIZES } from './constants.js';

/** @typedef {import('../command-recorder.js').CommandRecorder} CommandRecorder */
/** @typedef {import('./inkling-ops.js').BufferLike} BufferLike */
/** @typedef {import('./inkling-ops.js').KernelDispatchTarget} KernelDispatchTarget */

/** @param {CommandRecorder | null} recorder @param {GPUBuffer | null | undefined} buffer */
function releaseTemp(recorder, buffer) {
  if (!buffer) return;
  if (recorder) {
    recorder.trackTemporaryBuffer(buffer);
  } else {
    releaseBuffer(buffer);
  }
}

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
  const stackedBuf = acquireBuffer(numTokens * numStates * hiddenSize * 4, undefined, 'inkling_depth_stacked');
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * numQueries * hiddenSize * 4, undefined, 'inkling_depth_out');
  const ownsOut = outputBuffer == null;
  try {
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
    releaseTemp(recorder, stackedBuf);
    return createTensor(outBuf, 'f32', [numTokens, numQueries, hiddenSize], 'inkling_depth_out');
  } catch (error) {
    releaseTemp(recorder, stackedBuf);
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}

/** @type {typeof import('./inkling-ops.js').runInklingMessageGate} */
export async function runInklingMessageGate(target, hiddenBuf, messageBuf, weights, options) {
  const { numTokens, hiddenSize, gateRank, eps = 1e-6 } = options;
  const recorder = asRecorder(target);
  const concatBuf = acquireBuffer(numTokens * 2 * hiddenSize * 4, undefined, 'inkling_mg_concat');
  let downTensor = null;
  let forgetTensor = null;
  let msgTensor = null;
  const outBuf = acquireBuffer(numTokens * hiddenSize * 4, undefined, 'inkling_mg_out');
  try {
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
    releaseTemp(recorder, concatBuf);
    releaseTemp(recorder, downTensor.buffer);
    releaseTemp(recorder, forgetTensor.buffer);
    releaseTemp(recorder, msgTensor.buffer);
    return createTensor(outBuf, 'f32', [numTokens, hiddenSize], 'inkling_mg_out');
  } catch (error) {
    releaseTemp(recorder, concatBuf);
    releaseTemp(recorder, downTensor?.buffer);
    releaseTemp(recorder, forgetTensor?.buffer);
    releaseTemp(recorder, msgTensor?.buffer);
    releaseBuffer(outBuf);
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
  const {
    numTokens,
    startPos,
    numHeads,
    numKVHeads,
    headDim,
    kvCapacity,
    windowSize,
    isSliding,
    isRing,
    dRel,
    relExtent,
    kvDtype = 'f32',
    outputBuffer = null,
  } = options;
  const variant = kvDtype === 'f16' ? 'f16kv' : 'f32';
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * numHeads * headDim * 4, undefined, 'inkling_attn_out');
  const ownsOut = outputBuffer == null;
  try {
    await unifiedKernelWrapper(
      'inkling_attention',
      target,
      variant,
      [
        asBuffer(qBuf),
        asBuffer(kCache),
        asBuffer(vCache),
        asBuffer(kNew ?? kCache),
        asBuffer(vNew ?? vCache),
        asBuffer(relStates),
        asBuffer(relProj),
        asBuffer(sinks),
        outBuf,
      ],
      {
        num_tokens: numTokens,
        start_pos: startPos,
        num_heads: numHeads,
        num_kv_heads: numKVHeads,
        head_dim: headDim,
        kv_capacity: kvCapacity,
        window_size: windowSize,
        is_sliding: isSliding ? 1 : 0,
        is_ring: isRing ? 1 : 0,
        d_rel: dRel,
        rel_extent: relExtent,
        attn_scale: 1 / Math.sqrt(headDim),
      },
      numTokens * numHeads
    );
    return createTensor(outBuf, 'f32', [numTokens, numHeads * headDim], 'inkling_attn_out');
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
  const indicesBuf = acquireBuffer(totalRoutes * 4, undefined, 'inkling_moe_indices');
  const weightsBuf = acquireBuffer(totalRoutes * 4, undefined, 'inkling_moe_weights');
  const gateUpBuf = acquireBuffer(totalRoutes * 2 * intermediateSize * 4, undefined, 'inkling_moe_gate_up');
  const actBuf = acquireBuffer(totalRoutes * intermediateSize * 4, undefined, 'inkling_moe_act');
  const downBuf = acquireBuffer(totalRoutes * hiddenSize * 4, undefined, 'inkling_moe_down');
  const outBuf = outputBuffer ?? acquireBuffer(numTokens * hiddenSize * 4, undefined, 'inkling_moe_out');
  const ownsOut = outputBuffer == null;

  try {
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

    await unifiedKernelWrapper(
      'inkling_expert_matmul',
      target,
      'f32',
      [asBuffer(inputBuf), asBuffer(moeWeights.gateUpProj), indicesBuf, gateUpBuf],
      {
        num_tokens: numTokens,
        top_k: topK,
        in_dim: hiddenSize,
        out_dim: 2 * intermediateSize,
        input_per_route: 0,
      },
      Math.ceil((totalRoutes * 2 * intermediateSize) / WORKGROUP_SIZES.DEFAULT)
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

    await unifiedKernelWrapper(
      'inkling_expert_matmul',
      target,
      'f32',
      [actBuf, asBuffer(moeWeights.downProj), indicesBuf, downBuf],
      {
        num_tokens: numTokens,
        top_k: topK,
        in_dim: intermediateSize,
        out_dim: hiddenSize,
        input_per_route: 1,
      },
      Math.ceil((totalRoutes * hiddenSize) / WORKGROUP_SIZES.DEFAULT)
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

    releaseTemp(recorder, routerLogits.buffer);
    releaseTemp(recorder, indicesBuf);
    releaseTemp(recorder, weightsBuf);
    releaseTemp(recorder, gateUpBuf);
    releaseTemp(recorder, actBuf);
    releaseTemp(recorder, downBuf);
    return createTensor(outBuf, 'f32', [numTokens, hiddenSize], 'inkling_moe_out');
  } catch (error) {
    releaseTemp(recorder, routerLogits?.buffer);
    releaseTemp(recorder, indicesBuf);
    releaseTemp(recorder, weightsBuf);
    releaseTemp(recorder, gateUpBuf);
    releaseTemp(recorder, actBuf);
    releaseTemp(recorder, downBuf);
    if (ownsOut) releaseBuffer(outBuf);
    throw error;
  }
}
