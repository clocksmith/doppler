import { deepFreeze } from '../formats/deep-freeze.js';

export const OBSERVATION_CONTEXT_SCHEMA = 'doppler.observation-context/v1';

// Through JSON on purpose: the context is recorded, so it may hold only what JSON holds.
/**
 * @param {unknown} value
 * @returns {any}
 */
function cloneJsonValue(value) {
  if (value == null) {
    return value;
  }
  return JSON.parse(JSON.stringify(value));
}

/** @type {typeof import('./observation-context.js').createObservationContext} */
export function createObservationContext(options = /** @type {Parameters<typeof import('./observation-context.js').createObservationContext>[0]} */ ({})) {
  const runtimeConfig = options.runtimeConfig;
  if (!runtimeConfig?.shared?.tooling || !runtimeConfig?.shared?.debug) {
    throw new Error(
      '[ObservationContext] runtime.shared.tooling and runtime.shared.debug are required.'
    );
  }
  const debug = runtimeConfig.shared.debug;
  return deepFreeze({
    schema: OBSERVATION_CONTEXT_SCHEMA,
    commandContext: options.commandContext ?? null,
    diagnostics: runtimeConfig.shared.tooling.diagnostics,
    probes: cloneJsonValue(debug.probes ?? []),
    tracing: {
      pipelineEnabled: debug.pipeline?.enabled === true,
      layers: cloneJsonValue(debug.pipeline?.layers ?? null),
      kernelTrace: cloneJsonValue(debug.kernelTrace ?? null),
    },
    receiptPolicy: runtimeConfig.shared.tooling.refactorReceipts,
  });
}
