import { isTraceEnabled, log, trace } from "../../../../../debug/index.js";
import { runProbes } from "../../observation/probes.js";

/** @type {typeof import('./prefill-observation.js').logPrefillCacheState} */
export function logPrefillCacheState(state) {
  const hasGPUCache = state.kvCache?.hasGPUCache?.();
  if (hasGPUCache) {
    log.debug('Pipeline', `KV cache active after prefill: seqLen=${state.currentSeqLen}`);
  } else {
    log.warn('Pipeline', `KV cache NOT active after prefill! hasGPUCache=${hasGPUCache}`);
  }
}

/** @type {typeof import('./prefill-observation.js').tracePrefillEmbeddingIds} */
export function tracePrefillEmbeddingIds(embeddingInputIds, numTokens, embeddingOverride) {
  if (!isTraceEnabled('embed')) return;
  const overrideOffset = embeddingOverride?.offset ?? null;
  const overrideEnd = embeddingOverride
    ? embeddingOverride.offset + embeddingOverride.prefixLength - 1
    : null;
  trace.embed(
    `Prefill embedding IDs: tokens=${numTokens}, first=${embeddingInputIds[0] ?? 'missing'}, `
    + `last=${embeddingInputIds[numTokens - 1] ?? 'missing'}, overrideOffset=${overrideOffset ?? 'none'}, `
    + `overrideEnd=${overrideEnd ?? 'none'}, `
    + `offsetId=${overrideOffset == null ? 'none' : embeddingInputIds[overrideOffset]}, `
    + `afterOverrideId=${overrideEnd == null ? 'none' : embeddingInputIds[overrideEnd + 1] ?? 'missing'}`
  );
}

/** @type {typeof import('./prefill-observation.js').probePrefillEmbedding} */
export async function probePrefillEmbedding(stage, tensor, options) {
  const { numTokens, hiddenSize, state, recorder } = options;
  await runProbes(stage, tensor.buffer, {
    numTokens,
    hiddenSize,
    probes: /** @type {{ shared: { debug: { probes: import('../../../../../config/schema/index.js').ProbeConfigSchema[] } } }} */ (state.runtimeConfig).shared.debug.probes,
    recorder,
    operatorDiagnostics: /** @type {Record<string, unknown> | null | undefined} */ (state.operatorDiagnostics),
    dtype: tensor.dtype,
    precision: tensor.precision,
    components: tensor.components,
    elementStrideBytes: tensor.elementStrideBytes,
  });
}

/** @type {typeof import('./prefill-observation.js').snapshotPrefillPhase} */
export function snapshotPrefillPhase(stats, phase) {
  return {
    ...phase,
    prefillRecordMs: stats.prefillRecordMs ?? null,
    prefillRecordOps: stats.prefillRecordOps ?? null,
    prefillRecordPasses: stats.prefillRecordPasses ?? null,
    prefillRecordOpLabels: stats.prefillRecordOpLabels ?? null,
    prefillSubmitWaitMs: stats.prefillSubmitWaitMs ?? null,
    gpuPrefillMs: stats.gpuTimePrefillMs ?? null,
  };
}
