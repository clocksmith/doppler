import { compileExecutionSchedule } from '../config/schema/execution/execution-schedule.schema.js';

/** @typedef {import('./inkling2-loop-source.js').Inkling2LoopSourceConfig} Inkling2LoopSourceConfig */
/** @typedef {import('./inkling2-loop-source.js').Inkling2LoopSchedule} Inkling2LoopSchedule */
/** @typedef {import('./inkling2-loop-source.js').Inkling2MappedTensor} Inkling2MappedTensor */
/** @typedef {import('./inkling2-loop-source.js').Inkling2HeaderTensorInfo} Inkling2HeaderTensorInfo */

/** @param {Inkling2LoopSourceConfig | null | undefined} rawConfig */
function resolveTextConfig(rawConfig) {
  const outerType = rawConfig?.model_type;
  const nested = rawConfig?.text_config;
  if (outerType !== 'inkling2_loop' && outerType !== 'inkling2_loop_text'
    && nested?.model_type !== 'inkling2_loop_text') {
    return null;
  }
  const text = outerType === 'inkling2_loop_text' ? rawConfig : nested;
  if (text?.model_type !== 'inkling2_loop_text') {
    throw new Error('Inkling 2 loop source requires an explicit inkling2_loop_text config.');
  }
  return text;
}

/** @type {typeof import("./inkling2-loop-source.js").resolveInkling2LoopSchedule} */
export function resolveInkling2LoopSchedule(rawConfig) {
  const text = resolveTextConfig(rawConfig);
  if (!text) return null;
  const layers = text.num_hidden_layers;
  const block = text.n_layers_per_attn_res_block;
  const loop = text.loop_config;
  const start = loop?.core_start;
  const end = loop?.core_end;
  const passes = loop?.num_passes;
  const gateRank = loop?.gate_rank;
  if (loop?.is_varloop !== false) {
    throw new Error('Inkling 2 source assessment requires a fixed loop (loop_config.is_varloop=false).');
  }
  if (typeof layers !== 'number' || typeof block !== 'number' || typeof start !== 'number'
    || typeof end !== 'number' || typeof passes !== 'number' || typeof gateRank !== 'number'
    || ![layers, block, start, end, passes, gateRank].every(Number.isSafeInteger)
    || block < 1 || start < 1 || end <= start || end >= layers || passes < 2 || gateRank < 1
    || start % block !== 0 || end % block !== 0 || layers % block !== 0) {
    throw new Error('Inkling 2 source has invalid fixed-loop geometry or unaligned attention residual blocks.');
  }
  const width = end - start;
  const executionLayers = layers + (passes - 1) * width;
  if (!Number.isSafeInteger(executionLayers)) {
    throw new Error('Inkling 2 source loop execution layer count exceeds safe integer precision.');
  }
  return { weightLayers: layers, executionLayers, blockSize: block, coreStart: start, coreEnd: end, passes, gateRank };
}

/*
 * Maps a layer application to shared weights and pass-private temporal state.
 * Later passes restore the prelude state and consume previous-pass messages;
 * the schedule alone does not implement those transitions.
 */
/** @type {typeof import("./inkling2-loop-source.js").resolveInkling2LoopLayer} */
export function resolveInkling2LoopLayer(schedule, executionIndex) {
  if (!Number.isSafeInteger(executionIndex) || executionIndex < 0 || executionIndex >= schedule.executionLayers) {
    throw new Error('Inkling 2 execution layer index is outside the fixed-loop schedule.');
  }
  const { weightLayers, executionLayers, coreStart, coreEnd } = schedule;
  const width = coreEnd - coreStart;
  if (executionIndex < coreStart || executionIndex >= executionLayers - (weightLayers - coreEnd)) {
    const weightIndex = executionIndex < coreStart ? executionIndex : executionIndex - (executionLayers - weightLayers);
    return { weightIndex, cacheIndex: weightIndex, loopPass: null };
  }
  const relative = executionIndex - coreStart;
  const loopPass = Math.floor(relative / width);
  const weightIndex = coreStart + relative % width;
  const cacheIndex = loopPass === 0 ? weightIndex : weightLayers + relative - width;
  return { weightIndex, cacheIndex, loopPass };
}

/**
 * Lowers Inkling 2 `local_layer_ids` / `hybrid_sliding` metadata into explicit
 * Doppler `sliding_attention` (with explicit ring window) vs `full_attention`.
 * @type {typeof import("./inkling2-loop-source.js").resolveInkling2LayerAttentionTypes}
 */
export function resolveInkling2LayerAttentionTypes(rawConfig) {
  const text = resolveTextConfig(rawConfig);
  const schedule = resolveInkling2LoopSchedule(rawConfig);
  if (!text || !schedule) return null;
  const slidingWindow = typeof text.sliding_window_size === 'number' && Number.isSafeInteger(text.sliding_window_size)
    ? text.sliding_window_size
    : 1024;
  if (slidingWindow < 1) {
    throw new Error(`Inkling 2 sliding_window_size must be positive; got ${slidingWindow}.`);
  }
  const localIds = new Set(Array.isArray(text.local_layer_ids) ? text.local_layer_ids : []);
  const rawTypes = Array.isArray(text.layer_types) ? text.layer_types : null;
  /** @type {Array<'sliding_attention' | 'full_attention'>} */
  const weightLayerTypes = [];
  for (let i = 0; i < schedule.weightLayers; i += 1) {
    if (rawTypes && i < rawTypes.length) {
      const normalized = String(rawTypes[i]).trim().toLowerCase();
      if (normalized === 'hybrid_sliding' || normalized === 'sliding_attention' || normalized === 'local') {
        weightLayerTypes.push('sliding_attention');
      } else if (normalized === 'full_attention' || normalized === 'global') {
        weightLayerTypes.push('full_attention');
      } else {
        throw new Error(`Inkling 2 unsupported layer_types[${i}]="${String(rawTypes[i])}".`);
      }
    } else {
      weightLayerTypes.push(localIds.has(i) ? 'sliding_attention' : 'full_attention');
    }
  }
  /** @type {Array<'sliding_attention' | 'full_attention'>} */
  const slotLayerTypes = new Array(schedule.executionLayers);
  let slidingSlots = 0;
  let fullSlots = 0;
  for (let stepIdx = 0; stepIdx < schedule.executionLayers; stepIdx += 1) {
    const { weightIndex, cacheIndex } = resolveInkling2LoopLayer(schedule, stepIdx);
    const kind = weightLayerTypes[weightIndex];
    slotLayerTypes[cacheIndex] = kind;
    if (kind === 'sliding_attention') slidingSlots += 1;
    else fullSlots += 1;
  }
  return {
    slidingWindow,
    weightLayerTypes,
    slotLayerTypes,
    slotCounts: { sliding: slidingSlots, full: fullSlots },
  };
}

/** @type {typeof import("./inkling2-loop-source.js").buildInkling2ExecutionSchedule} */
export function buildInkling2ExecutionSchedule(rawConfig) {
  const schedule = resolveInkling2LoopSchedule(rawConfig);
  const attention = resolveInkling2LayerAttentionTypes(rawConfig);
  if (!schedule || !attention) return null;
  return compileExecutionSchedule({
    kind: 'fixed-loop',
    weightLayers: schedule.weightLayers,
    executionLayers: schedule.executionLayers,
    coreStart: schedule.coreStart,
    coreEnd: schedule.coreEnd,
    passes: schedule.passes,
    blockSize: schedule.blockSize,
    gateRank: schedule.gateRank,
    expectedSlotCounts: attention.slotCounts,
  }, {
    numLayers: schedule.weightLayers,
    layerTypes: attention.weightLayerTypes,
    slidingWindow: attention.slidingWindow,
  });
}

/** @type {typeof import("./inkling2-loop-source.js").mapInkling2SourceTensor} */
export function mapInkling2SourceTensor(tensorName, rawConfig) {
  const text = resolveTextConfig(rawConfig);
  if (!text) {
    throw new Error('mapInkling2SourceTensor requires an Inkling 2 loop config.');
  }
  const numLayers = Number(text.num_hidden_layers);

  if (tensorName.startsWith('model.visual.')) {
    return {
      sourceName: tensorName,
      component: 'vision',
      lowered: false,
      role: 'vision_unlowered',
      targetName: tensorName,
    };
  }
  if (tensorName.startsWith('model.mtp.') || tensorName.startsWith('mtp.')) {
    return {
      sourceName: tensorName,
      component: 'drafter',
      lowered: false,
      role: 'drafter_unlowered',
      targetName: tensorName,
    };
  }

  if (tensorName === 'model.llm.embed.weight') {
    return { sourceName: tensorName, component: 'text', lowered: true, role: 'embedding', targetName: 'model.embed_tokens.weight' };
  }
  if (tensorName === 'model.llm.embed_norm.weight') {
    return { sourceName: tensorName, component: 'text', lowered: true, role: 'embedding_norm', targetName: 'model.embed_tokens.embed_norm.weight' };
  }
  if (tensorName === 'model.llm.norm.weight') {
    return { sourceName: tensorName, component: 'text', lowered: true, role: 'final_norm', targetName: 'model.norm.weight' };
  }
  if (tensorName === 'model.llm.unembed.weight') {
    return {
      sourceName: tensorName,
      component: 'text',
      lowered: true,
      role: 'lm_head',
      targetName: 'lm_head.weight',
      unpadVocabRows: Number(text.unpadded_vocab_size ?? text.vocab_size),
    };
  }
  if (tensorName === 'model.llm.attn_res.output_query') {
    return { sourceName: tensorName, component: 'text', lowered: true, role: 'depth_readout_query', targetName: 'model.final_input.query' };
  }
  if (tensorName === 'model.llm.middle_cycle_cross_pass_queries') {
    return { sourceName: tensorName, component: 'text', lowered: true, role: 'loop_message_queries_qm', targetName: 'model.message_input.qm_query' };
  }
  if (tensorName === 'model.llm.middle_cycle_cross_pass_kv_queries') {
    return { sourceName: tensorName, component: 'text', lowered: true, role: 'loop_message_queries_kv', targetName: 'model.message_input.kv_query' };
  }

  let match = /^model\.llm\.attn_res\.attn_queries\.(\d+)$/.exec(tensorName);
  if (match) {
    const idx = Number(match[1]);
    const targetLayer = idx + 1; // Layer 0 has no attention_input query.
    if (targetLayer >= numLayers) {
      throw new Error(`Inkling 2 attn_queries index ${idx} maps past num_hidden_layers=${numLayers}.`);
    }
    return {
      sourceName: tensorName,
      component: 'text',
      lowered: true,
      role: 'depth_attn_query',
      layerIndex: targetLayer,
      targetName: `model.layers.${targetLayer}.attention_input.query`,
    };
  }

  match = /^model\.llm\.attn_res\.mlp_queries\.(\d+)$/.exec(tensorName);
  if (match) {
    const layerIndex = Number(match[1]);
    if (layerIndex >= numLayers) {
      throw new Error(`Inkling 2 mlp_queries index ${layerIndex} maps past num_hidden_layers=${numLayers}.`);
    }
    return {
      sourceName: tensorName,
      component: 'text',
      lowered: true,
      role: 'depth_mlp_query',
      layerIndex,
      targetName: `model.layers.${layerIndex}.mlp_input.query`,
    };
  }

  match = /^model\.llm\.layers\.(\d+)\.(.+)$/.exec(tensorName);
  if (!match) {
    throw new Error(`Unrecognized Inkling 2 source tensor "${tensorName}".`);
  }
  const layerIndex = Number(match[1]);
  const suffix = match[2];
  if (layerIndex >= numLayers) {
    throw new Error(`Inkling 2 layer tensor "${tensorName}" exceeds num_hidden_layers=${numLayers}.`);
  }

  /** @type {Record<string, [string, string]>} */
  const simpleLayerMap = {
    'attn_norm.weight': ['input_layernorm', 'input_layernorm.weight'],
    'q_input_norm.weight': ['q_input_layernorm', 'q_input_layernorm.weight'],
    'k_input_norm.weight': ['k_input_layernorm', 'k_input_layernorm.weight'],
    'v_input_norm.weight': ['v_input_layernorm', 'v_input_layernorm.weight'],
    'mlp_norm.weight': ['post_attention_layernorm', 'post_attention_layernorm.weight'],
    'attn.wq_du.weight': ['q_proj', 'self_attn.q_proj.linear.weight'],
    'attn.wk_dv.weight': ['k_proj', 'self_attn.k_proj.linear.weight'],
    'attn.wv_dv.weight': ['v_proj', 'self_attn.v_proj.linear.weight'],
    'attn.wo_ud.weight': ['o_proj', 'self_attn.o_proj.linear.weight'],
    'attn.gate_attn.weight': ['o_gate_proj', 'self_attn.o_proj.gate_proj.weight'],
    'attn.attn_sink_proj.weight': ['sink_proj', 'self_attn.sink_proj.weight'],
    'attn.wr_du.weight': ['rel_linear', 'self_attn.relative_position_bias.linear.weight'],
    'attn.rel_logits_proj.proj': ['rel_proj', 'self_attn.relative_position_bias.proj'],
    'attn.q_l2_clip.scale': ['q_norm_scale', 'self_attn.q_proj.norm.scale'],
    'attn.rel_l2_clip.scale': ['rel_norm_scale', 'self_attn.relative_position_bias.norm.scale'],
    'attn.k_sconv.weight': ['k_sconv_static', 'self_attn.k_proj.sconv.conv1d.weight'],
    'attn.v_sconv.weight': ['v_sconv_static', 'self_attn.v_proj.sconv.conv1d.weight'],
    'attn.k_sconv.static_w': ['k_sconv_dynamic_static', 'self_attn.k_proj.sconv.static_weight'],
    'attn.k_sconv.weight_proj': ['k_sconv_dynamic_proj', 'self_attn.k_proj.sconv.weight_proj.weight'],
    'attn.v_sconv.static_w': ['v_sconv_dynamic_static', 'self_attn.v_proj.sconv.static_weight'],
    'attn.v_sconv.weight_proj': ['v_sconv_dynamic_proj', 'self_attn.v_proj.sconv.weight_proj.weight'],
    'attn_sconv.weight': ['post_attn_sconv', 'post_attention_convolution.conv1d.weight'],
    'mlp_sconv.weight': ['post_mlp_sconv', 'post_mlp_convolution.conv1d.weight'],
    'mlp.gate.weight': ['moe_router_weight', 'mlp.gate.weight'],
    'mlp.gate.bias': ['moe_router_bias', 'mlp.gate.e_score_correction_bias'],
    'mlp.experts.w13_weight': ['moe_w13_weight', 'mlp.experts.gate_up_proj'],
    'mlp.experts.w13_weight_scale': ['moe_w13_scale', 'mlp.experts.gate_up_proj_scale'],
    'mlp.experts.w13_weight_amax': ['moe_w13_amax', 'mlp.experts.gate_up_proj_amax'],
    'mlp.experts.w13_weight_outer_scale_denominator': ['moe_w13_outer_denom', 'mlp.experts.gate_up_proj_outer_scale_denominator'],
    'mlp.experts.w2_weight': ['moe_w2_weight', 'mlp.experts.down_proj'],
    'mlp.experts.w2_weight_scale': ['moe_w2_scale', 'mlp.experts.down_proj_scale'],
    'mlp.experts.w2_weight_amax': ['moe_w2_amax', 'mlp.experts.down_proj_amax'],
    'mlp.experts.w2_weight_outer_scale_denominator': ['moe_w2_outer_denom', 'mlp.experts.down_proj_outer_scale_denominator'],
  };
  if (Object.hasOwn(simpleLayerMap, suffix)) {
    const [role, targetSuffix] = simpleLayerMap[suffix];
    /** @type {Inkling2MappedTensor} */
    const mapped = {
      sourceName: tensorName,
      component: 'text',
      lowered: true,
      role,
      layerIndex,
      targetName: `model.layers.${layerIndex}.${targetSuffix}`,
    };
    if (role === 'moe_w13_weight') mapped.rowInterleaved = true;
    return mapped;
  }

  const ctrlMatch = /^controllers\.(attn|k|v|mlp)\.(down_weight|gain_weight|forget_weight)$/.exec(suffix);
  if (ctrlMatch) {
    /** @type {Record<string, string>} */
    const gateNames = { attn: 'q_message_gate', k: 'k_message_gate', v: 'v_message_gate', mlp: 'mlp_message_gate' };
    /** @type {Record<string, string>} */
    const projNames = { down_weight: 'down_proj.weight', gain_weight: 'message_gate_proj.weight', forget_weight: 'forget_gate_proj.weight' };
    const gateName = gateNames[ctrlMatch[1]];
    const projName = projNames[ctrlMatch[2]];
    return {
      sourceName: tensorName,
      component: 'text',
      lowered: true,
      role: `loop_controller_${ctrlMatch[1]}_${ctrlMatch[2]}`,
      layerIndex,
      targetName: `model.layers.${layerIndex}.${gateName}.${projName}`,
    };
  }

  throw new Error(`Unrecognized Inkling 2 layer tensor "${tensorName}".`);
}

/** @param {readonly number[]} actual @param {readonly number[]} expected @param {string} label */
function assertShapeEqual(actual, expected, label) {
  if (!Array.isArray(actual) || actual.length !== expected.length
    || actual.some((v, idx) => v !== expected[idx])) {
    throw new Error(`Inkling 2 tensor "${label}" shape mismatch: expected [${expected.join(', ')}], got [${actual?.join(', ')}].`);
  }
}

/** @type {typeof import("./inkling2-loop-source.js").validateInkling2SourceHeader} */
export function validateInkling2SourceHeader(rawConfig, headerTensors) {
  const text = resolveTextConfig(rawConfig);
  const schedule = resolveInkling2LoopSchedule(rawConfig);
  const attention = resolveInkling2LayerAttentionTypes(rawConfig);
  if (!text || !schedule || !attention) {
    throw new Error('validateInkling2SourceHeader requires a valid Inkling 2 loop config.');
  }

  const hiddenSize = Number(text.hidden_size);
  const vocabSize = Number(text.vocab_size);
  const intermediateSize = Number(text.intermediate_size);
  const numExperts = Number(text.n_routed_experts);
  const numHeads = Number(text.num_attention_heads);
  const numKVHeads = Number(text.num_key_value_heads);
  const headDim = Number(text.head_dim);
  const dRel = Number(text.d_rel);
  const relExtent = Number(text.rel_extent);
  const convKernel = Number(text.sconv_kernel_size);

  /** @type {Map<string, Inkling2MappedTensor>} */
  const mappedBySource = new Map();
  let textCount = 0;
  let visionCount = 0;
  let drafterCount = 0;

  for (const name of Object.keys(headerTensors)) {
    if (name === '__metadata__') continue;
    const mapped = mapInkling2SourceTensor(name, rawConfig);
    mappedBySource.set(name, mapped);
    if (mapped.component === 'text') textCount += 1;
    else if (mapped.component === 'vision') visionCount += 1;
    else if (mapped.component === 'drafter') drafterCount += 1;
  }

  /** @type {Set<string>} */
  const validatedTextTensors = new Set();

  /** @param {string} name @returns {Inkling2HeaderTensorInfo} */
  const requireTensor = (name) => {
    const info = headerTensors[name];
    if (!info) throw new Error(`Inkling 2 source header is missing required tensor "${name}".`);
    validatedTextTensors.add(name);
    return info;
  };

  assertShapeEqual(requireTensor('model.llm.embed.weight').shape, [vocabSize, hiddenSize], 'model.llm.embed.weight');
  assertShapeEqual(requireTensor('model.llm.embed_norm.weight').shape, [hiddenSize], 'model.llm.embed_norm.weight');
  assertShapeEqual(requireTensor('model.llm.unembed.weight').shape, [vocabSize, hiddenSize], 'model.llm.unembed.weight');
  assertShapeEqual(requireTensor('model.llm.norm.weight').shape, [hiddenSize], 'model.llm.norm.weight');
  assertShapeEqual(requireTensor('model.llm.attn_res.output_query').shape, [hiddenSize], 'model.llm.attn_res.output_query');

  const loopWidth = schedule.coreEnd - schedule.coreStart;
  assertShapeEqual(
    requireTensor('model.llm.middle_cycle_cross_pass_queries').shape,
    [2 * loopWidth, hiddenSize],
    'model.llm.middle_cycle_cross_pass_queries'
  );
  assertShapeEqual(
    requireTensor('model.llm.middle_cycle_cross_pass_kv_queries').shape,
    [2 * loopWidth, hiddenSize],
    'model.llm.middle_cycle_cross_pass_kv_queries'
  );

  for (let layer = 0; layer < schedule.weightLayers; layer += 1) {
    assertShapeEqual(
      requireTensor(`model.llm.attn_res.mlp_queries.${layer}`).shape,
      [hiddenSize],
      `model.llm.attn_res.mlp_queries.${layer}`
    );
    if (layer > 0) {
      const qIdx = layer - 1;
      const isLayerFull = attention.weightLayerTypes[layer] === 'full_attention';
      assertShapeEqual(
        requireTensor(`model.llm.attn_res.attn_queries.${qIdx}`).shape,
        isLayerFull ? [3, hiddenSize] : [hiddenSize],
        `model.llm.attn_res.attn_queries.${qIdx}`
      );
    }
  }

  /** @type {Array<'nvfp4' | 'mxfp8'>} */
  const expertFormatByLayer = [];
  for (let layer = 0; layer < schedule.weightLayers; layer += 1) {
    const prefix = `model.llm.layers.${layer}`;
    const isSliding = attention.weightLayerTypes[layer] === 'sliding_attention';
    const isCore = layer >= schedule.coreStart && layer < schedule.coreEnd;

    assertShapeEqual(requireTensor(`${prefix}.attn.wq_du.weight`).shape, [numHeads * headDim, hiddenSize], `${prefix}.attn.wq_du.weight`);
    assertShapeEqual(requireTensor(`${prefix}.attn.wk_dv.weight`).shape, [numKVHeads * headDim, hiddenSize], `${prefix}.attn.wk_dv.weight`);
    assertShapeEqual(requireTensor(`${prefix}.attn.wv_dv.weight`).shape, [numKVHeads * headDim, hiddenSize], `${prefix}.attn.wv_dv.weight`);
    assertShapeEqual(requireTensor(`${prefix}.attn.wo_ud.weight`).shape, [hiddenSize, numHeads * headDim], `${prefix}.attn.wo_ud.weight`);
    assertShapeEqual(requireTensor(`${prefix}.attn.gate_attn.weight`).shape, [numHeads * headDim, hiddenSize], `${prefix}.attn.gate_attn.weight`);
    assertShapeEqual(requireTensor(`${prefix}.attn.attn_sink_proj.weight`).shape, [numHeads, hiddenSize], `${prefix}.attn.attn_sink_proj.weight`);
    assertShapeEqual(requireTensor(`${prefix}.attn.wr_du.weight`).shape, [numHeads * dRel, hiddenSize], `${prefix}.attn.wr_du.weight`);
    assertShapeEqual(requireTensor(`${prefix}.attn.rel_logits_proj.proj`).shape, [dRel, relExtent], `${prefix}.attn.rel_logits_proj.proj`);
    assertShapeEqual(requireTensor(`${prefix}.attn.q_l2_clip.scale`).shape, [numHeads, headDim], `${prefix}.attn.q_l2_clip.scale`);
    assertShapeEqual(requireTensor(`${prefix}.attn.rel_l2_clip.scale`).shape, [numHeads, dRel], `${prefix}.attn.rel_l2_clip.scale`);
    assertShapeEqual(requireTensor(`${prefix}.attn_sconv.weight`).shape, [hiddenSize, 1, convKernel], `${prefix}.attn_sconv.weight`);
    assertShapeEqual(requireTensor(`${prefix}.mlp_sconv.weight`).shape, [hiddenSize, 1, convKernel], `${prefix}.mlp_sconv.weight`);
    assertShapeEqual(requireTensor(`${prefix}.mlp_norm.weight`).shape, [hiddenSize], `${prefix}.mlp_norm.weight`);
    assertShapeEqual(requireTensor(`${prefix}.mlp.gate.weight`).shape, [numExperts, hiddenSize], `${prefix}.mlp.gate.weight`);
    const gateBias = requireTensor(`${prefix}.mlp.gate.bias`);
    if (gateBias.dtype !== 'F32') {
      throw new Error(`Inkling 2 layer ${layer} router bias "${prefix}.mlp.gate.bias" must be F32; got ${gateBias.dtype}.`);
    }
    assertShapeEqual(gateBias.shape, [numExperts], `${prefix}.mlp.gate.bias`);

    if (isSliding) {
      assertShapeEqual(requireTensor(`${prefix}.attn_norm.weight`).shape, [hiddenSize], `${prefix}.attn_norm.weight`);
      assertShapeEqual(requireTensor(`${prefix}.attn.k_sconv.weight`).shape, [numKVHeads * headDim, 1, convKernel], `${prefix}.attn.k_sconv.weight`);
      assertShapeEqual(requireTensor(`${prefix}.attn.v_sconv.weight`).shape, [numKVHeads * headDim, 1, convKernel], `${prefix}.attn.v_sconv.weight`);
    } else {
      assertShapeEqual(requireTensor(`${prefix}.q_input_norm.weight`).shape, [hiddenSize], `${prefix}.q_input_norm.weight`);
      assertShapeEqual(requireTensor(`${prefix}.k_input_norm.weight`).shape, [hiddenSize], `${prefix}.k_input_norm.weight`);
      assertShapeEqual(requireTensor(`${prefix}.v_input_norm.weight`).shape, [hiddenSize], `${prefix}.v_input_norm.weight`);
      assertShapeEqual(requireTensor(`${prefix}.attn.k_sconv.static_w`).shape, [convKernel, numKVHeads * headDim], `${prefix}.attn.k_sconv.static_w`);
      assertShapeEqual(requireTensor(`${prefix}.attn.k_sconv.weight_proj`).shape, [numKVHeads * convKernel, hiddenSize], `${prefix}.attn.k_sconv.weight_proj`);
      assertShapeEqual(requireTensor(`${prefix}.attn.v_sconv.static_w`).shape, [convKernel, numKVHeads * headDim], `${prefix}.attn.v_sconv.static_w`);
      assertShapeEqual(requireTensor(`${prefix}.attn.v_sconv.weight_proj`).shape, [numKVHeads * convKernel, hiddenSize], `${prefix}.attn.v_sconv.weight_proj`);
    }

    if (isCore) {
      for (const ctrl of ['attn', 'k', 'v', 'mlp']) {
        assertShapeEqual(
          requireTensor(`${prefix}.controllers.${ctrl}.down_weight`).shape,
          [schedule.gateRank, 2 * hiddenSize],
          `${prefix}.controllers.${ctrl}.down_weight`
        );
        assertShapeEqual(
          requireTensor(`${prefix}.controllers.${ctrl}.gain_weight`).shape,
          [hiddenSize, schedule.gateRank],
          `${prefix}.controllers.${ctrl}.gain_weight`
        );
        assertShapeEqual(
          requireTensor(`${prefix}.controllers.${ctrl}.forget_weight`).shape,
          [hiddenSize, schedule.gateRank],
          `${prefix}.controllers.${ctrl}.forget_weight`
        );
      }
    }

    const w13 = requireTensor(`${prefix}.mlp.experts.w13_weight`);
    const w13Scale = requireTensor(`${prefix}.mlp.experts.w13_weight_scale`);
    const w2 = requireTensor(`${prefix}.mlp.experts.w2_weight`);
    const w2Scale = requireTensor(`${prefix}.mlp.experts.w2_weight_scale`);

    if (w13.dtype === 'U8') {
      if (w13Scale.dtype !== 'F8_E4M3' || w2.dtype !== 'U8' || w2Scale.dtype !== 'F8_E4M3') {
        throw new Error(`Inkling 2 layer ${layer} NVFP4 expert dtype contract mismatch.`);
      }
      assertShapeEqual(w13.shape, [numExperts, 2 * intermediateSize, hiddenSize / 2], `${prefix}.mlp.experts.w13_weight`);
      assertShapeEqual(w13Scale.shape, [numExperts, 2 * intermediateSize, hiddenSize / 16], `${prefix}.mlp.experts.w13_weight_scale`);
      assertShapeEqual(w2.shape, [numExperts, hiddenSize, intermediateSize / 2], `${prefix}.mlp.experts.w2_weight`);
      assertShapeEqual(w2Scale.shape, [numExperts, hiddenSize, intermediateSize / 16], `${prefix}.mlp.experts.w2_weight_scale`);
      const w13Amax = requireTensor(`${prefix}.mlp.experts.w13_weight_amax`);
      const w13Denom = requireTensor(`${prefix}.mlp.experts.w13_weight_outer_scale_denominator`);
      const w2Amax = requireTensor(`${prefix}.mlp.experts.w2_weight_amax`);
      const w2Denom = requireTensor(`${prefix}.mlp.experts.w2_weight_outer_scale_denominator`);
      if (w13Amax.dtype !== 'F32' || w13Denom.dtype !== 'F32' || w2Amax.dtype !== 'F32' || w2Denom.dtype !== 'F32') {
        throw new Error(`Inkling 2 layer ${layer} NVFP4 companion scale metadata must be F32.`);
      }
      assertShapeEqual(w13Amax.shape, [numExperts], `${prefix}.mlp.experts.w13_weight_amax`);
      assertShapeEqual(w13Denom.shape, [1], `${prefix}.mlp.experts.w13_weight_outer_scale_denominator`);
      assertShapeEqual(w2Amax.shape, [numExperts], `${prefix}.mlp.experts.w2_weight_amax`);
      assertShapeEqual(w2Denom.shape, [1], `${prefix}.mlp.experts.w2_weight_outer_scale_denominator`);
      expertFormatByLayer.push('nvfp4');
    } else if (w13.dtype === 'F8_E4M3') {
      if (w13Scale.dtype !== 'U8' || w2.dtype !== 'F8_E4M3' || w2Scale.dtype !== 'U8') {
        throw new Error(`Inkling 2 layer ${layer} MXFP8 expert dtype contract mismatch.`);
      }
      assertShapeEqual(w13.shape, [numExperts, 2 * intermediateSize, hiddenSize], `${prefix}.mlp.experts.w13_weight`);
      assertShapeEqual(w13Scale.shape, [numExperts, 2 * intermediateSize, hiddenSize / 32], `${prefix}.mlp.experts.w13_weight_scale`);
      assertShapeEqual(w2.shape, [numExperts, hiddenSize, intermediateSize], `${prefix}.mlp.experts.w2_weight`);
      assertShapeEqual(w2Scale.shape, [numExperts, hiddenSize, intermediateSize / 32], `${prefix}.mlp.experts.w2_weight_scale`);
      expertFormatByLayer.push('mxfp8');
    } else {
      throw new Error(`Inkling 2 layer ${layer} has unsupported expert weight dtype "${w13.dtype}".`);
    }
  }

  for (const [name, mapped] of mappedBySource.entries()) {
    if (mapped.component === 'text' && !validatedTextTensors.has(name)) {
      throw new Error(`Inkling 2 source header contains unexpected text tensor "${name}".`);
    }
  }

  return {
    totalTensors: mappedBySource.size,
    textTensors: textCount,
    visionTensors: visionCount,
    drafterTensors: drafterCount,
    expertFormatByLayer,
    slotCounts: attention.slotCounts,
    slidingWindow: attention.slidingWindow,
  };
}

/** @type {typeof import("./inkling2-loop-source.js").assertSupportedInkling2LoopConversion} */
export function assertSupportedInkling2LoopConversion(rawConfig, conversionRecipe = null) {
  const schedule = resolveInkling2LoopSchedule(rawConfig);
  if (!schedule) return;
  if (conversionRecipe?.inference?.executionSchedule?.kind === 'fixed-loop'
    && conversionRecipe?.inference?.executionSchedule?.weightLayers === schedule.weightLayers
    && conversionRecipe?.inference?.executionSchedule?.executionLayers === schedule.executionLayers) {
    return;
  }
  throw new Error(
    `Inkling 2 fixed-loop conversion is not yet supported (${schedule.weightLayers} stored layers, ` +
    `${schedule.executionLayers} applications). A standard transformer recipe cannot preserve ` +
    'pass-private caches, attention residuals or learned loop feedback.'
  );
}
