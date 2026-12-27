import { createQwen4ExpSourceExecution } from '../converter/qwen4-exp-source-execution.js';
import flashSourceProfile from '../config/conversion/qwen3/qwen-3-8-flash-next-text-q4k-ehf16-af32.json' with { type: 'json' };
import { isQwen4ExpSource, resolveQwen4ExpSourceContracts } from '../formats/qwen4-exp-source-contracts.js';
import {
  createConverterConfig,
  EXECUTION_V1_SCHEMA_ID,
  DEFAULT_EXECUTION_V1_SESSION,
  DEFAULT_MANIFEST_INFERENCE,
} from '../config/schema/index.js';
import { buildRoPEConfig } from '../converter/rope-config.js';
import {
  normalizeSourceModelFamily,
  resolveSourceLinearNormGateActivation,
  sourceDeclaresLinearAttention,
} from '../converter/linear-norm-gate.js';
import { cloneJsonValue } from '../formats/clone-json.js';

const ZERO_DIGEST = 'sha256:' + '0'.repeat(64);

function readRawConfigField(rawConfig, key) {
  if (!rawConfig || typeof rawConfig !== 'object') {
    return undefined;
  }
  const topLevelValue = rawConfig[key];
  const textConfig = rawConfig.text_config;
  if (topLevelValue !== undefined && topLevelValue !== null) {
    return topLevelValue;
  }
  if (textConfig && typeof textConfig === 'object' && textConfig[key] !== undefined) {
    return textConfig[key];
  }
  return topLevelValue;
}

function asFinitePositiveNumber(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return null;
  }
  return parsed;
}

function asOptionalBoolean(value) {
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value === 'boolean') {
    return value;
  }
  return null;
}

function normalizeActivation(value) {
  const normalized = String(value || '').trim().toLowerCase();
  if (!normalized) {
    return null;
  }
  if (normalized === 'gelu_pytorch_tanh' || normalized === 'gelu_new') {
    return 'gelu';
  }
  if (normalized === 'silu' || normalized === 'gelu' || normalized === 'relu' || normalized === 'swiglu') {
    return normalized;
  }
  return null;
}

function normalizeModelFamily(rawConfig) {
  const rawModelType = String(readRawConfigField(rawConfig, 'model_type') ?? rawConfig?.model_type ?? '').trim().toLowerCase();
  if (rawModelType === 'gemma3' || rawModelType === 'gemma3_text') {
    return 'gemma3';
  }
  if (
    rawModelType === 'gemma4'
    || rawModelType === 'gemma4_text'
    || rawModelType === 'gemma4_unified'
    || rawModelType === 'gemma4_unified_text'
  ) {
    return 'gemma4';
  }
  return rawModelType;
}

function applyFamilyDefaults(inference, rawConfig) {
  const family = normalizeModelFamily(rawConfig);
  if (isQwen4ExpSource(rawConfig)) {
    // Reuse the declared family semantics, not its artifact's Q4K execution
    // or quantization policy. Explicit source facts below still take precedence.
    for (const section of ['attention', 'normalization', 'ffn', 'output', 'chatTemplate']) {
      inference[section] = cloneJsonValue(flashSourceProfile.inference[section]);
    }
    return family;
  }
  if (family === 'gemma3') {
    inference.attention.queryPreAttnScalar = 256;
    inference.attention.queryKeyNorm = true;
    inference.attention.valueNorm = false;
    inference.normalization.rmsNormWeightOffset = true;
    inference.normalization.postAttentionNorm = true;
    inference.normalization.preFeedforwardNorm = true;
    inference.normalization.postFeedforwardNorm = true;
    inference.output.scaleEmbeddings = true;
    inference.chatTemplate.type = 'gemma';
    inference.chatTemplate.enabled = true;
    return family;
  }
  if (family === 'gemma4') {
    inference.attention.queryPreAttnScalar = 1;
    inference.attention.queryKeyNorm = true;
    inference.attention.valueNorm = true;
    inference.normalization.rmsNormWeightOffset = false;
    inference.normalization.postAttentionNorm = true;
    inference.normalization.preFeedforwardNorm = true;
    inference.normalization.postFeedforwardNorm = true;
    inference.output.scaleEmbeddings = true;
    inference.chatTemplate.type = 'gemma4';
    inference.chatTemplate.enabled = true;
    return family;
  }
  return family;
}

// Authors normalization.linearNormGateActivation from source semantics and
// returns it, or null for a family without linear attention. A family that
// declares linear-attention layers but has no known mapping fails instead of
// inheriting the schema default.
function applyLinearNormGateConfig(inference, rawConfig) {
  const activation = resolveSourceLinearNormGateActivation(rawConfig);
  if (activation !== null) {
    inference.normalization.linearNormGateActivation = activation;
    return activation;
  }
  if (sourceDeclaresLinearAttention(rawConfig)) {
    throw new Error(
      `Source model_type "${normalizeSourceModelFamily(rawConfig)}" declares linear-attention layers, ` +
      'but Doppler has no linear norm-gate activation mapping for it. Use an explicit conversion config.'
    );
  }
  return null;
}

function applyExplicitAttentionConfig(inference, rawConfig, outputGateTypeIsNormGate) {
  const attentionBias = asOptionalBoolean(readRawConfigField(rawConfig, 'attention_bias'));
  if (attentionBias != null) {
    inference.attention.attentionBias = attentionBias;
  }

  const queryPreAttnScalar = asFinitePositiveNumber(readRawConfigField(rawConfig, 'query_pre_attn_scalar'));
  if (queryPreAttnScalar != null) {
    inference.attention.queryPreAttnScalar = queryPreAttnScalar;
  }

  const outputGate = asOptionalBoolean(readRawConfigField(rawConfig, 'attention_output_gate'));
  if (outputGate != null) inference.attention.attentionOutputGate = outputGate;

  const queryKeyNorm = asOptionalBoolean(readRawConfigField(rawConfig, 'query_key_norm'));
  if (queryKeyNorm != null) {
    inference.attention.queryKeyNorm = queryKeyNorm;
  }

  const valueNorm = asOptionalBoolean(readRawConfigField(rawConfig, 'value_norm'));
  if (valueNorm != null) {
    inference.attention.valueNorm = valueNorm;
  }

  // HF `output_gate_type` is not the full-attention output gate in the Qwen
  // hybrid families: qwen4_exp applies it to the linear-attention gated
  // RMSNorm, and qwen3_5 (Qwen 3.5/3.6/3.8, which write "swish") hardcodes a
  // silu norm gate and never reads it. For those families it is resolved into
  // normalization.linearNormGateActivation and not recorded here. The
  // full-attention output gate is always sigmoid (attention/plan.js); the
  // runtime does not read attention.outputGateType for any family.
  const outputGateTypeRaw = readRawConfigField(rawConfig, 'output_gate_type');
  if (!outputGateTypeIsNormGate && typeof outputGateTypeRaw === 'string' && outputGateTypeRaw.trim()) {
    inference.attention.outputGateType = outputGateTypeRaw.trim().toLowerCase();
  }

  const finalLogitSoftcapping = asFinitePositiveNumber(readRawConfigField(rawConfig, 'final_logit_softcapping'));
  if (finalLogitSoftcapping != null) {
    inference.output.finalLogitSoftcapping = finalLogitSoftcapping;
  }
}

function applyExplicitFfnConfig(inference, rawConfig) {
  const branchModeRaw = readRawConfigField(rawConfig, 'ffn_branch_mode');
  if (typeof branchModeRaw === 'string' && branchModeRaw.trim()) {
    inference.ffn.branchMode = branchModeRaw.trim().toLowerCase();
  }
  const useDoubleWideMlp = asOptionalBoolean(readRawConfigField(rawConfig, 'use_double_wide_mlp'));
  if (useDoubleWideMlp != null) {
    inference.ffn.useDoubleWideMlp = useDoubleWideMlp;
  }
}

function applyLayerPatternConfig(inference, rawConfig) {
  const rawLayerTypes = readRawConfigField(rawConfig, 'layer_types');
  if (Array.isArray(rawLayerTypes) && rawLayerTypes.length > 0) {
    inference.layerPattern.type = 'custom';
    inference.layerPattern.globalPattern = null;
    inference.layerPattern.period = null;
    inference.layerPattern.offset = null;
    inference.layerPattern.layerTypes = [...rawLayerTypes];
    return;
  }

  const slidingWindowPattern = asFinitePositiveNumber(readRawConfigField(rawConfig, 'sliding_window_pattern'));
  if (slidingWindowPattern != null) {
    inference.layerPattern.type = 'every-n';
    inference.layerPattern.globalPattern = null;
    // The source counts from 1: layers period, 2 x period, ... are global.
    inference.layerPattern.period = Math.trunc(slidingWindowPattern);
    inference.layerPattern.offset = inference.layerPattern.period - 1;
    inference.layerPattern.layerTypes = null;
  }
}

function resolveSourceRuntimeVisionConfig(rawConfig) {
  const visionConfig = rawConfig?.vision_config;
  if (!visionConfig || typeof visionConfig !== 'object' || Array.isArray(visionConfig)) {
    return null;
  }
  const modelType = String(visionConfig.model_type ?? '').trim().toLowerCase();
  const visionArchitecture = String(visionConfig.vision_architecture ?? '').trim()
    || (modelType === 'gemma4_vision' || modelType === 'gemma4_unified_vision' ? 'gemma4' : '')
    || (modelType === 'qwen3_vl' || modelType === 'qwen3vl' ? 'qwen3vl' : '');
  return {
    ...cloneJsonValue(visionConfig),
    ...(visionArchitecture ? { vision_architecture: visionArchitecture } : {}),
  };
}

function resolveSourceRuntimeAudioConfig(rawConfig) {
  const audioConfig = rawConfig?.audio_config;
  if (!audioConfig || typeof audioConfig !== 'object' || Array.isArray(audioConfig)) {
    return null;
  }
  const modelType = String(audioConfig.model_type ?? '').trim().toLowerCase();
  const audioArchitecture = String(audioConfig.audio_architecture ?? '').trim()
    || (modelType === 'gemma4_audio' || modelType === 'gemma4_unified_audio' ? 'gemma4' : '');
  return {
    ...cloneJsonValue(audioConfig),
    ...(audioArchitecture ? { audio_architecture: audioArchitecture } : {}),
  };
}

export function createSourceRuntimeInference(rawConfig = null) {
  const inference = cloneJsonValue(DEFAULT_MANIFEST_INFERENCE);
  applyFamilyDefaults(inference, rawConfig);

  const rmsNormEps = asFinitePositiveNumber(readRawConfigField(rawConfig, 'rms_norm_eps'));
  if (rmsNormEps != null) {
    inference.normalization.rmsNormEps = rmsNormEps;
  }

  Object.assign(inference.rope, buildRoPEConfig(inference, rawConfig));

  const slidingWindow = readRawConfigField(rawConfig, 'sliding_window');
  if (slidingWindow === null) {
    inference.attention.slidingWindow = null;
  } else {
    const parsedSlidingWindow = asFinitePositiveNumber(slidingWindow);
    if (parsedSlidingWindow != null) {
      inference.attention.slidingWindow = Math.trunc(parsedSlidingWindow);
    }
  }

  const activation = normalizeActivation(
    readRawConfigField(rawConfig, 'hidden_act') ?? readRawConfigField(rawConfig, 'hidden_activation')
  );
  if (activation) {
    inference.ffn.activation = activation;
  }

  const weightOffset = asOptionalBoolean(readRawConfigField(rawConfig, 'rms_norm_weight_offset'));
  if (weightOffset != null) inference.normalization.rmsNormWeightOffset = weightOffset;

  const tieWordEmbeddings = asOptionalBoolean(readRawConfigField(rawConfig, 'tie_word_embeddings'));
  if (tieWordEmbeddings != null) {
    inference.output.tieWordEmbeddings = tieWordEmbeddings;
  }

  const scaleEmbeddings = asOptionalBoolean(readRawConfigField(rawConfig, 'scale_embeddings'));
  if (scaleEmbeddings != null) {
    inference.output.scaleEmbeddings = scaleEmbeddings;
  }

  const linearNormGateActivation = applyLinearNormGateConfig(inference, rawConfig);
  applyExplicitAttentionConfig(inference, rawConfig, linearNormGateActivation !== null);
  applyExplicitFfnConfig(inference, rawConfig);
  applyLayerPatternConfig(inference, rawConfig);
  const mechanisms = resolveQwen4ExpSourceContracts(rawConfig);
  if (mechanisms) Object.assign(inference, mechanisms);

  return inference;
}

function createSourceRuntimeExecution() {
  return {
    kernels: {
      embed: {
        kernel: 'gather_f16.wgsl',
        entry: 'main',
        digest: ZERO_DIGEST,
      },
    },
    preLayer: [['embed', 'embed', 'embed_tokens']],
    decode: [],
    prefill: [],
    postLayer: [],
    policies: {
      unsupportedPrecision: 'error',
      dtypeTransition: 'require-cast-step',
      unresolvedKernel: 'error',
    },
  };
}

function createSourceRuntimeSession(rawConfig = null) {
  // Bounded PLE row reads and f32 activations/f16 KV are already declared by
  // the source-family profile. Do not inherit the generic f16/null defaults.
  return isQwen4ExpSource(rawConfig)
    ? { ...cloneJsonValue(DEFAULT_EXECUTION_V1_SESSION), ...cloneJsonValue(flashSourceProfile.session) }
    : cloneJsonValue(DEFAULT_EXECUTION_V1_SESSION);
}

export function createSourceRuntimeManifestConfig(rawConfig = null) {
  return {
    hashAlgorithm: 'sha256',
    visionConfig: resolveSourceRuntimeVisionConfig(rawConfig),
    audioConfig: resolveSourceRuntimeAudioConfig(rawConfig),
  };
}

export function createSourceRuntimeManifestInference(rawConfig = null, sourceTensors = null) {
  const inference = createSourceRuntimeInference(rawConfig);
  return {
    schema: EXECUTION_V1_SCHEMA_ID,
    attention: inference.attention,
    normalization: inference.normalization,
    ffn: inference.ffn,
    rope: inference.rope,
    output: inference.output,
    layerPattern: inference.layerPattern,
    chatTemplate: inference.chatTemplate,
    pipeline: inference.pipeline ?? null,
    hyperConnections: inference.hyperConnections ?? null,
    indexedAttention: inference.indexedAttention ?? null,
    ngramEmbedding: inference.ngramEmbedding ?? null,
    session: createSourceRuntimeSession(rawConfig),
    execution: isQwen4ExpSource(rawConfig) && sourceTensors
      ? createQwen4ExpSourceExecution(sourceTensors, readRawConfigField(rawConfig, 'num_hidden_layers'))
      : createSourceRuntimeExecution(),
  };
}

export function createSourceRuntimeConverterConfig(options = {}) {
  return createConverterConfig({
    quantization: options.quantization ?? undefined,
    manifest: createSourceRuntimeManifestConfig(options.rawConfig ?? null),
    output: {
      modelBaseId: options.modelId ?? null,
    },
    inference: createSourceRuntimeInference(options.rawConfig ?? null),
    session: createSourceRuntimeSession(options.rawConfig ?? null),
    execution: createSourceRuntimeExecution(),
  });
}
