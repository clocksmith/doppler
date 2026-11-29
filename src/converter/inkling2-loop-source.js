// Translates the vendor's fixed-loop source metadata, not a runnable recipe.
/** @type {typeof import("./inkling2-loop-source.js").resolveInkling2LoopSchedule} */
export function resolveInkling2LoopSchedule(rawConfig) {
  const outerType = rawConfig?.model_type;
  const nested = rawConfig?.text_config;
  if (outerType !== 'inkling2_loop' && outerType !== 'inkling2_loop_text'
    && nested?.model_type !== 'inkling2_loop_text') return null;
  const text = outerType === 'inkling2_loop_text' ? rawConfig : nested;
  if (text?.model_type !== 'inkling2_loop_text') {
    throw new Error('Inkling 2 loop source requires an explicit inkling2_loop_text config.');
  }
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

/** @type {typeof import("./inkling2-loop-source.js").assertSupportedInkling2LoopConversion} */
export function assertSupportedInkling2LoopConversion(rawConfig) {
  const schedule = resolveInkling2LoopSchedule(rawConfig);
  if (!schedule) return;
  throw new Error(
    `Inkling 2 fixed-loop conversion is not yet supported (${schedule.weightLayers} stored layers, ` +
    `${schedule.executionLayers} applications). A standard transformer recipe cannot preserve ` +
    'pass-private caches, attention residuals or learned loop feedback.'
  );
}
