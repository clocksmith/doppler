import { getDevice } from '../gpu/device.js';
import { createWeightBuffer, isWeightBuffer } from '../gpu/weight-buffer.js';
import { acquireBuffer } from '../memory/buffer-pool.js';
import { alignTo4, writeBufferAligned } from './tensors/buffer-write.js';

const MAX_WRITE_CHUNK_BYTES = 64 * 1024 * 1024;

/** @param {unknown} value @param {string} name @returns {GPUBuffer} */
function requireGpuBuffer(value, name) {
  const buf = isWeightBuffer(value) ? value.buffer : value;
  if (!buf || typeof buf !== 'object' || !('size' in buf)) {
    throw new Error(`[Inkling2Loader] Expected GPUBuffer for "${name}".`);
  }
  return /** @type {GPUBuffer} */ (buf);
}

/** @param {unknown} value @param {readonly number[]} shape @param {string} name */
function requireWeight2D(value, shape, name) {
  if (isWeightBuffer(value)) {
    return value;
  }
  const buf = requireGpuBuffer(value, name);
  return createWeightBuffer(buf, 'f32', 'row', [...shape], name);
}

/**
 * Load raw packed expert bytes (U8 or F8_E4M3) directly to a 4-byte-aligned GPUBuffer
 * without bank dequantization.
 * @param {import('./inkling2-loop-loader.js').Inkling2LoaderContext} ctx
 * @param {string} name
 * @returns {Promise<GPUBuffer>}
 */
async function loadPackedBytesBuffer(ctx, name) {
  const location = ctx.tensorLocations.get(name);
  if (!location) {
    throw new Error(`[Inkling2Loader] Missing packed tensor "${name}".`);
  }
  if (ctx.canStreamRanges && typeof ctx.streamShardToGpuBuffer === 'function') {
    const raw = await ctx.streamShardToGpuBuffer(location, name);
    ctx.gpuBuffers.add(raw);
    return raw;
  }
  const device = getDevice();
  if (!device) {
    throw new Error(`[Inkling2Loader] GPU device unavailable while loading "${name}".`);
  }
  const bytes = await ctx.assembleShardData(location, name);
  const alignedSize = Math.max(4, alignTo4(bytes.byteLength));
  const buffer = acquireBuffer(alignedSize, undefined, name);
  if (bytes.byteLength <= MAX_WRITE_CHUNK_BYTES) {
    writeBufferAligned(device, buffer, bytes);
  } else {
    for (let offset = 0; offset < bytes.byteLength; offset += MAX_WRITE_CHUNK_BYTES) {
      const end = Math.min(offset + MAX_WRITE_CHUNK_BYTES, bytes.byteLength);
      const chunk = bytes.subarray(offset, end);
      if (chunk.byteLength % 4 === 0) {
        device.queue.writeBuffer(buffer, offset, chunk.buffer, chunk.byteOffset, chunk.byteLength);
      } else {
        const padded = new Uint8Array(alignTo4(chunk.byteLength));
        padded.set(chunk);
        device.queue.writeBuffer(buffer, offset, padded);
      }
    }
  }
  ctx.gpuBuffers.add(buffer);
  return buffer;
}

/**
 * Merge `middle_cycle_cross_pass_queries` ([2*L_core, H]: [q, mlp]) and
 * `middle_cycle_cross_pass_kv_queries` ([2*L_core, H]: [k, v]) into
 * `message_input_query` ([L_core, 4, H]: [q, k, v, mlp]), matching
 * Transformers `Inkling2LoopMergeMessageQueries`.
 * @param {Float32Array} qmQueries
 * @param {Float32Array} kvQueries
 * @param {number} numCoreLayers
 * @param {number} hiddenSize
 * @returns {Float32Array}
 */
export function mergeInkling2MessageQueries(qmQueries, kvQueries, numCoreLayers, hiddenSize) {
  const expectedHalf = numCoreLayers * 2 * hiddenSize;
  if (qmQueries.length !== expectedHalf || kvQueries.length !== expectedHalf) {
    throw new Error(
      `[Inkling2Loader] Message query length mismatch: expected ${expectedHalf} each, ` +
      `got qm=${qmQueries.length}, kv=${kvQueries.length}.`
    );
  }
  const merged = new Float32Array(numCoreLayers * 4 * hiddenSize);
  for (let l = 0; l < numCoreLayers; l += 1) {
    const qmBase = l * 2 * hiddenSize;
    const kvBase = l * 2 * hiddenSize;
    const outBase = l * 4 * hiddenSize;
    // [q, k, v, mlp]
    merged.set(qmQueries.subarray(qmBase, qmBase + hiddenSize), outBase);
    merged.set(kvQueries.subarray(kvBase, kvBase + hiddenSize), outBase + hiddenSize);
    merged.set(kvQueries.subarray(kvBase + hiddenSize, kvBase + 2 * hiddenSize), outBase + 2 * hiddenSize);
    merged.set(qmQueries.subarray(qmBase + hiddenSize, qmBase + 2 * hiddenSize), outBase + 3 * hiddenSize);
  }
  return merged;
}

/** @type {typeof import('./inkling2-loop-loader.js').loadInkling2GlobalWeights} */
export async function loadInkling2GlobalWeights(ctx) {
  const schedule = ctx.executionSchedule;
  if (!schedule || schedule.kind !== 'fixed-loop') {
    throw new Error('[Inkling2Loader] loadInkling2GlobalWeights requires a fixed-loop execution schedule.');
  }
  const numCoreLayers = Number(schedule.coreEnd) - Number(schedule.coreStart);
  const hiddenSize = Number(ctx.hiddenSize);
  if (!Number.isInteger(numCoreLayers) || numCoreLayers <= 0 || !Number.isInteger(hiddenSize) || hiddenSize <= 0) {
    throw new Error(`[Inkling2Loader] Invalid Inkling 2 geometry: numCoreLayers=${numCoreLayers}, hiddenSize=${hiddenSize}.`);
  }

  const embedNorm = requireGpuBuffer(
    await ctx.loadTensor('model.embed_tokens.embed_norm.weight', true, false),
    'model.embed_tokens.embed_norm.weight'
  );
  const finalInputQuery = requireGpuBuffer(
    await ctx.loadTensor('model.final_input.query', true, false),
    'model.final_input.query'
  );

  let messageInputQuery;
  if (ctx.tensorLocations.has('model.message_input.query')) {
    messageInputQuery = requireGpuBuffer(
      await ctx.loadTensor('model.message_input.query', true, false),
      'model.message_input.query'
    );
  } else {
    const qmQueries = /** @type {Float32Array} */ (await ctx.loadTensor('model.message_input.qm_query', false, false));
    const kvQueries = /** @type {Float32Array} */ (await ctx.loadTensor('model.message_input.kv_query', false, false));
    if (!(qmQueries instanceof Float32Array) || !(kvQueries instanceof Float32Array)) {
      throw new Error('[Inkling2Loader] Expected Float32Array for model.message_input.{qm_query,kv_query}.');
    }
    const merged = mergeInkling2MessageQueries(qmQueries, kvQueries, numCoreLayers, hiddenSize);
    const device = getDevice();
    if (!device) {
      throw new Error('[Inkling2Loader] GPU device unavailable while uploading message_input_query.');
    }
    const buf = acquireBuffer(Math.max(4, merged.byteLength), undefined, 'message_input_query');
    device.queue.writeBuffer(buf, 0, merged.buffer, merged.byteOffset, merged.byteLength);
    ctx.gpuBuffers.add(buf);
    messageInputQuery = buf;
  }

  return {
    embedNorm,
    finalInputQuery,
    messageInputQuery,
  };
}

/** @type {typeof import('./inkling2-loop-loader.js').loadInkling2LayerWeights} */
export async function loadInkling2LayerWeights(ctx, layerIdx) {
  const schedule = ctx.executionSchedule;
  if (!schedule || schedule.kind !== 'fixed-loop') {
    throw new Error('[Inkling2Loader] loadInkling2LayerWeights requires a fixed-loop execution schedule.');
  }
  const layerTypes = ctx.layerTypes ?? [];
  const isSliding = layerTypes[layerIdx] === 'sliding_attention';
  const isCore = layerIdx >= Number(schedule.coreStart) && layerIdx < Number(schedule.coreEnd);
  const p = `model.layers.${layerIdx}`;

  /** @param {string} suffix */
  const loadBuf = async (suffix) => {
    const name = `${p}.${suffix}`;
    return requireGpuBuffer(await ctx.loadTensor(name, true, false), name);
  };
  /** @param {string} suffix */
  const loadMatmul = async (suffix) => {
    const name = `${p}.${suffix}`;
    const loc = ctx.tensorLocations.get(name);
    if (!loc) {
      throw new Error(`[Inkling2Loader] Missing required layer matmul tensor "${name}".`);
    }
    const val = await ctx.loadTensor(name, true, false);
    return requireWeight2D(val, loc.shape, name);
  };

  const attentionInputQuery = layerIdx > 0 ? await loadBuf('attention_input.query') : null;
  const mlpInputQuery = await loadBuf('mlp_input.query');

  const inputLayernorm = isSliding ? await loadBuf('input_layernorm.weight') : null;
  const qInputLayernorm = !isSliding ? await loadBuf('q_input_layernorm.weight') : null;
  const kInputLayernorm = !isSliding ? await loadBuf('k_input_layernorm.weight') : null;
  const vInputLayernorm = !isSliding ? await loadBuf('v_input_layernorm.weight') : null;
  const postAttentionLayernorm = await loadBuf('post_attention_layernorm.weight');

  const qProj = await loadMatmul('self_attn.q_proj.linear.weight');
  const qNormScale = await loadBuf('self_attn.q_proj.norm.scale');
  const kProj = await loadMatmul('self_attn.k_proj.linear.weight');
  const vProj = await loadMatmul('self_attn.v_proj.linear.weight');

  const kSconvWeight = isSliding ? await loadBuf('self_attn.k_proj.sconv.conv1d.weight') : null;
  const vSconvWeight = isSliding ? await loadBuf('self_attn.v_proj.sconv.conv1d.weight') : null;
  const kSconvStaticWeight = !isSliding ? await loadBuf('self_attn.k_proj.sconv.static_weight') : null;
  const kSconvWeightProj = !isSliding ? await loadMatmul('self_attn.k_proj.sconv.weight_proj.weight') : null;
  const vSconvStaticWeight = !isSliding ? await loadBuf('self_attn.v_proj.sconv.static_weight') : null;
  const vSconvWeightProj = !isSliding ? await loadMatmul('self_attn.v_proj.sconv.weight_proj.weight') : null;

  const relLinear = await loadMatmul('self_attn.relative_position_bias.linear.weight');
  const relNormScale = await loadBuf('self_attn.relative_position_bias.norm.scale');
  const relProj = await loadBuf('self_attn.relative_position_bias.proj');
  const sinkProj = await loadMatmul('self_attn.sink_proj.weight');
  const oGateProj = await loadMatmul('self_attn.o_proj.gate_proj.weight');
  const oProj = await loadMatmul('self_attn.o_proj.linear.weight');

  const postAttnConvWeight = await loadBuf('post_attention_convolution.conv1d.weight');
  const postMlpConvWeight = await loadBuf('post_mlp_convolution.conv1d.weight');

  const routerWeight = await loadMatmul('mlp.gate.weight');
  const correctionBias = await loadBuf('mlp.gate.e_score_correction_bias');

  const w13Loc = ctx.tensorLocations.get(`${p}.mlp.experts.gate_up_proj`);
  if (!w13Loc) {
    throw new Error(`[Inkling2Loader] Missing packed expert tensor "${p}.mlp.experts.gate_up_proj".`);
  }
  const w13Dtype = String(w13Loc.dtype ?? '').toUpperCase();
  /** @param {string} name */
  const loadAmax = async name => /** @type {Float32Array} */ (await ctx.loadTensor(`${p}.mlp.experts.${name}`, false, true));
  // With a pool, every layer of a format shares its plane buffers and a step loads the experts it routes to.
  const pooled = ctx.expertPool?.openLayer(layerIdx, w13Dtype,
    w13Dtype === 'U8' ? [await loadAmax('gate_up_proj_amax'), await loadAmax('down_proj_amax')] : []);
  const loadPlanes = async () => pooled?.planes ?? [
    await loadPackedBytesBuffer(ctx, `${p}.mlp.experts.gate_up_proj`),
    await loadPackedBytesBuffer(ctx, `${p}.mlp.experts.gate_up_proj_scale`),
    await loadPackedBytesBuffer(ctx, `${p}.mlp.experts.down_proj`),
    await loadPackedBytesBuffer(ctx, `${p}.mlp.experts.down_proj_scale`),
  ];
  let gateUpProj;
  let downProj;
  if (w13Dtype === 'U8') {
    const [gateWeights, gateScales, downWeights, downScales] = await loadPlanes();
    gateUpProj = {
      format: /** @type {'nvfp4'} */ ('nvfp4'),
      weights: gateWeights,
      scales: gateScales,
      amax: pooled?.amax[0] ?? await loadBuf('mlp.experts.gate_up_proj_amax'),
      outerScaleDenom: await loadBuf('mlp.experts.gate_up_proj_outer_scale_denominator'),
      rowInterleaved: true,
    };
    downProj = {
      format: /** @type {'nvfp4'} */ ('nvfp4'),
      weights: downWeights,
      scales: downScales,
      amax: pooled?.amax[1] ?? await loadBuf('mlp.experts.down_proj_amax'),
      outerScaleDenom: await loadBuf('mlp.experts.down_proj_outer_scale_denominator'),
      rowInterleaved: false,
    };
  } else if (w13Dtype === 'F8_E4M3') {
    const [gateWeights, gateScales, downWeights, downScales] = await loadPlanes();
    gateUpProj = {
      format: /** @type {'mxfp8'} */ ('mxfp8'),
      weights: gateWeights,
      scales: gateScales,
      rowInterleaved: true,
    };
    downProj = {
      format: /** @type {'mxfp8'} */ ('mxfp8'),
      weights: downWeights,
      scales: downScales,
      rowInterleaved: false,
    };
  } else {
    throw new Error(`[Inkling2Loader] Unsupported Inkling 2 expert dtype "${w13Dtype}" at layer ${layerIdx}.`);
  }

  /** @type {Record<string, unknown>} */
  const lw = {
    attentionInputQuery,
    mlpInputQuery,
    inputLayernorm,
    qInputLayernorm,
    kInputLayernorm,
    vInputLayernorm,
    postAttentionLayernorm,
    qProj,
    qNormScale,
    kProj,
    vProj,
    kSconvWeight,
    vSconvWeight,
    kSconvStaticWeight,
    kSconvWeightProj,
    vSconvStaticWeight,
    vSconvWeightProj,
    relLinear,
    relNormScale,
    relProj,
    sinkProj,
    oGateProj,
    oProj,
    postAttnConvWeight,
    postMlpConvWeight,
    routerWeight,
    routerBias: correctionBias,
    moe: {
      routerWeight,
      correctionBias,
      gateUpProj,
      downProj,
      ...(pooled ? { placeExperts: pooled.place } : {}),
    },
  };

  if (isCore) {
    /** @param {string} key */
    const loadGate = async (key) => ({
      downProj: await loadMatmul(`${key}.down_proj.weight`),
      forgetGateProj: await loadMatmul(`${key}.forget_gate_proj.weight`),
      messageGateProj: await loadMatmul(`${key}.message_gate_proj.weight`),
    });
    lw.qMessageGate = await loadGate('q_message_gate');
    lw.kMessageGate = await loadGate('k_message_gate');
    lw.vMessageGate = await loadGate('v_message_gate');
    lw.mlpMessageGate = await loadGate('mlp_message_gate');
  }

  return lw;
}
