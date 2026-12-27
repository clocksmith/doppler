import { buildRuleFileStructureArtifact } from './rule-matcher.js';

// Structural contract for inference/execution.rules.json. Context keys mirror
// the selection contexts built in inference/pipelines/text/execution-plan.js;
// rule values are owned only by the JSON file.

const isBoolean = (/** @type {unknown} */ value) => typeof value === 'boolean';
const isPositiveInteger = (/** @type {unknown} */ value) => typeof value === 'number' && Number.isInteger(value) && value >= 1;

const DECODE_RECORDER_CONTEXT = Object.freeze(['hasDevice', 'debug', 'disableCommandBatching', 'kvLayout']);

// inference.session fields that Doppler decides when the caller does not (loading/speed-settings.js).
const speedSetting = (/** @type {(value: unknown) => boolean} */ isValue, /** @type {string} */ valueType) => ({
  contextKeys: Object.freeze([
    'modelId',
    'modelType',
    'causalAttention',
    'gpuArchitecture',
    'operatingSystem',
    'hasF16',
    'hasNumberedSubgroupsOf32',
    'activationDtype',
    'requestedActivationDtype',
    'kvDtype',
    'statePrecision',
  ]),
  isValue,
  valueType,
  catchAll: true,
});

const EXECUTION_RULE_SPECS = Object.freeze({
  prefillChunkSubmitMode: speedSetting((value) => value === 'sync' || value === 'async', '"sync" or "async"'),
  prefillTokenChunkSize: speedSetting((value) => value === null || isPositiveInteger(value), 'null or a positive integer'),
  prefillChunkWork: speedSetting((value) => value === null || isPositiveInteger(value), 'null or a positive integer'),
  speculation: speedSetting((value) => value === 'none' || value === 'self', '"none" or "self"'),
  useWideTileQ4KPrefill: speedSetting(isBoolean, 'a boolean'),
  retainQ4KMaterialization: speedSetting(isBoolean, 'a boolean'),
  skipEmbeddingKVCacheWrites: speedSetting(isBoolean, 'a boolean'),
  usePreparedDecodeWorkspace: speedSetting(isBoolean, 'a boolean'),
  useLinearAttentionRegisterPrefill: speedSetting(isBoolean, 'a boolean'),
  decodeRecorderEnabled: {
    contextKeys: DECODE_RECORDER_CONTEXT,
    isValue: isBoolean,
    valueType: 'a boolean',
    catchAll: true,
  },
  profileDecodeRecorderEnabled: {
    contextKeys: DECODE_RECORDER_CONTEXT,
    isValue: isBoolean,
    valueType: 'a boolean',
    catchAll: true,
  },
  batchDecodeEnabled: {
    contextKeys: Object.freeze([
      'batchSize',
      'useGPU',
      'gpuSamplingAvailable',
      'disableMultiTokenDecode',
      'disableCommandBatching',
      'isBdpaPagedLayout',
      'finitenessFallbackWindowOpen',
      'hasLinearAttentionLayers',
      'selfSpeculationEnabled',
      'hasRangeBackedPerLayerInputs',
    ]),
    isValue: isBoolean,
    valueType: 'a boolean',
    catchAll: true,
  },
  maxBatchDecodeTokens: {
    contextKeys: Object.freeze([
      'hasHotVocabularyBatchDecode',
      'hasGpuSplitPerLayerInputs',
      'hasLinearAttentionLayers',
      'modelId',
      'activationDtype',
      'currentSeqLen',
      'maxDecodeTokens',
      'numLayers',
      'hiddenSize',
    ]),
    isValue: (/** @type {unknown} */ value) => value === null || isPositiveInteger(value),
    valueType: 'null or a positive integer',
    catchAll: true,
  },
  prefillRecorderChunkLayers: {
    contextKeys: Object.freeze(['hasGpuSplitPerLayerInputs', 'numTokens']),
    isValue: isPositiveInteger,
    valueType: 'a positive integer',
    catchAll: true,
  },
  finitenessFallbackActivationDtype: {
    contextKeys: Object.freeze(['activationDtype']),
    isValue: (/** @type {unknown} */ value) => value === 'f16' || value === 'f32',
    valueType: '"f16" or "f32"',
    catchAll: true,
  },
});

/** @type {typeof import('./execution-rules-contract-check.js').buildInferenceExecutionRulesContractArtifact} */
export function buildInferenceExecutionRulesContractArtifact(ruleGroup) {
  return buildRuleFileStructureArtifact(ruleGroup, EXECUTION_RULE_SPECS, {
    idPrefix: 'inference.execution',
    label: 'ExecutionRulesContract',
  });
}
