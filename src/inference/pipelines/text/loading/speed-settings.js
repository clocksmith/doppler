import { DEFAULT_SELF_SPECULATION_CONFIG } from '../../../../config/schema/execution/speculation-self.schema.js';
import { selectRuleValue } from '../../../../rules/rule-registry.js';
import { log } from '../../../../debug/index.js';
import { supportsNumberedSubgroups } from '../../../../gpu/kernels/kernel-geometry.js';
import { resolveExecutionDtypes } from '../execution/execution-v1.js';

// inference.session fields that say how fast to run, not what the model is. Each has a rule of
// the same name in rules/inference/execution.rules.json. The caller's value stands; null or
// undefined means that nobody chose, and then the rule decides. A model's manifest is not asked.
const SPEED_SETTINGS = Object.freeze([
  'prefillChunkSubmitMode',
  'prefillTokenChunkSize',
  'prefillChunkWork',
  'speculation',
  'useWideTileQ4KPrefill',
  'retainQ4KMaterialization',
  'skipEmbeddingKVCacheWrites',
  'usePreparedDecodeWorkspace',
  'useLinearAttentionRegisterPrefill',
]);

/** @type {(field: string, value: any) => unknown} */
const valueOf = (field, value) => (field === 'speculation' ? value?.mode : value) ?? null;

/** @type {(field: string, chosen: any, context: Record<string, unknown>) => unknown} */
function settle(field, chosen, context) {
  if (field !== 'speculation') return chosen ?? selectRuleValue('inference', 'execution', field, context);
  // A null speculation is the caller's way to switch it off; a null mode is no choice.
  if (chosen === null || chosen?.mode != null) return chosen;
  return { ...DEFAULT_SELF_SPECULATION_CONFIG, ...chosen, mode: selectRuleValue('inference', 'execution', field, context) };
}

/** @type {typeof import('./speed-settings.js').settleSpeedSettings} */
export function settleSpeedSettings(runtimeConfig, runtimeOverrides, manifest, capabilities) {
  const session = /** @type {Record<string, unknown>} */ (runtimeConfig.inference.session);
  const wishes = /** @type {Record<string, unknown>} */ (manifest.inference?.session ?? {});
  const context = {
    modelId: manifest.modelId ?? 'model',
    modelType: manifest.modelType ?? null,
    causalAttention: manifest.inference?.attention?.causal ?? null,
    gpuArchitecture: capabilities?.adapterInfo?.architecture?.toLowerCase() ?? null,
    // Node and browsers both say "Win32" on Windows. Anything else, or nothing, matches no rule.
    operatingSystem: /^win/i.test(globalThis.navigator?.platform ?? '') ? 'windows' : null,
    hasF16: capabilities?.hasF16 === true,
    hasNumberedSubgroupsOf32: supportsNumberedSubgroups(capabilities, 32),
    ...resolveExecutionDtypes(runtimeConfig, runtimeOverrides, manifest, capabilities),
  };
  const settled = Object.fromEntries(SPEED_SETTINGS.map((field) => [field, settle(field, session[field], context)]));

  const ignored = SPEED_SETTINGS.filter((field) => {
    const wish = valueOf(field, wishes[field]);
    return wish !== null && wish !== valueOf(field, settled[field]);
  });
  if (ignored.length > 0) {
    log.info('Pipeline', `Speed settings are not taken from the model's manifest: ${ignored.map((field) => (
      `${field} runs as ${valueOf(field, settled[field])}, not ${valueOf(field, wishes[field])}`
    )).join('; ')}.`);
  }

  // The later steps merge these three with one another, so all of them carry the settled values.
  /** @type {(config: any) => any} */
  const apply = (config) => (config?.inference?.session
    ? { ...config, inference: { ...config.inference, session: { ...config.inference.session, ...settled } } }
    : config);
  return { runtimeConfig: apply(runtimeConfig), runtimeOverrides: apply(runtimeOverrides), manifest: apply(manifest) };
}
