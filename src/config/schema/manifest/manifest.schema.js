export const DEFAULT_LINEAR_ATTENTION_SOURCE_LAYOUT = 'hf';
import { MB } from "../runtime/units.schema.js";
import { readManifestFormat } from "../../manifest-format.js";
import {
  assertSupportedManifestInference,
  LINEAR_NORM_GATE_ACTIVATIONS,
  validateRequiredInferenceFields,
} from "../../manifest-inference-validation.js";

// =============================================================================
// Hash & Versioning
// =============================================================================

export { RDRR_VERSION } from "../../manifest-format.js";

export const SHARD_SIZE = 64 * MB;

export const TENSORS_FILENAME = 'tensors.json';

// =============================================================================
// Parser Constants
// =============================================================================

// Maximum header size for model format parsing.
// GGUF/SafeTensors headers typically fit in first 100MB even for huge models.
export const MAX_HEADER_SIZE = 100 * MB;

// Smaller header read for streaming/browser imports. Originally 10 MB covered
// typical headers, but Gemma 4 E2B GGUF metadata (262144-token vocab stored as
// inline strings) overflows 10 MB. Bumped to 50 MB to cover large-vocab models
// while keeping Node-side reads bounded.
export const HEADER_READ_SIZE = 50 * MB;

// =============================================================================
// Epsilon Constants
// =============================================================================

// Default RMS normalization epsilon - used across all model types
export const DEFAULT_RMS_NORM_EPS = 1e-5;

// Higher precision epsilon for numerical stability in some operations
export const DEFAULT_HIGH_PRECISION_EPS = 1e-6;

// =============================================================================
// Inference Schema (Model-Specific Inference Parameters)
// =============================================================================

export const DEFAULT_MANIFEST_INFERENCE = {
  schema: null,
  // When true, allows workload="embedding" to dispatch via pipeline.embed()
  // (prefillWithEmbedding extraction) on text-generation models. Independent
  // of modelType: dedicated embedding models (modelType="embedding") always
  // support embedding workloads; text-generation models opt in explicitly.
  supportsEmbedding: false,
  // When true, exposes residue/base-level encoder outputs through
  // pipeline.encodeSequence(). The exact alphabet and output surfaces are
  // declared by inference.sequence; the runtime never infers them from a
  // model family name.
  supportsSequence: false,
  // When true, allows workload="rerank" to dispatch through prefillWithLogits()
  // using manifest-owned scoring metadata in inference.rerank.
  supportsRerank: false,
  // When true, the pipeline exposes pipeline.transcribeAudio({audio,...}) and
  // pipeline.embedAudio({audio}). Requires audio_token_id and audio encoder
  // weights to be present in the manifest. Defaults to false; set to true on
  // multimodal manifests that have completed audio-encoder conversion.
  supportsTranscription: false,
  // When true, the pipeline exposes pipeline.transcribeImage({...}),
  // pipeline.transcribeVideo({...}), and pipeline.embedImage({...}). Requires
  // image_token_id and vision encoder weights. Defaults to false; set to true
  // on multimodal manifests that have completed vision-encoder conversion.
  supportsVision: false,
  attention: {
    queryPreAttnScalar: 64, // headDim for standard 64-dim heads; attnScale = 1/sqrt(scalar)
    // Explicit multiplier applied to Q after optional Q/K normalization and before RoPE.
    queryScale: 1,
    attnLogitSoftcapping: null,  // No softcapping (null = disabled)
    slidingWindow: null,  // Full attention (null = no sliding window)
    // Which way the window reaches: null or 'past' (slidingWindow tokens ending with the token
    // itself) or 'both' (|query - key| < slidingWindow). Causal models look back only; a model that
    // is not causal and has a window must say 'both'.
    slidingWindowSides: null,
    queryKeyNorm: false,
    // Q/K normalization is normally per attention head RMSNorm (Qwen/Gemma).
    // Encoder families such as ESMC normalize the complete Q/K projection with
    // LayerNorm before reshaping into heads, so both semantics are explicit.
    queryKeyNormType: 'rmsnorm',
    queryKeyNormAxis: 'head',
    queryKeyNormLayers: null,
    queryKeyNormWeightLayers: null,
    valueNorm: false,
    causal: true,  // Causal mask enabled by default (decoder-style attention)
    attentionBias: false,
    attentionOutputGate: false,
    // Recorded full-attention output-gate type. The runtime does not read it:
    // the full-attention output gate is sigmoid (attention/plan.js). Qwen
    // configs' HF `output_gate_type` describes the linear-attention gated
    // RMSNorm instead; that meaning lives in
    // normalization.linearNormGateActivation, never here.
    outputGateType: null,
  },
  normalization: {
    // Transformer normalization family. Existing decoder manifests resolve to
    // rmsnorm; encoder checkpoints such as ESM-2 must declare layernorm.
    type: 'rmsnorm',
    rmsNormEps: DEFAULT_RMS_NORM_EPS,
    rmsNormWeightOffset: false,
    postNormEps: null,
    postNormWeightOffset: null,
    postAttentionNorm: false,
    preFeedforwardNorm: false,
    postFeedforwardNorm: false,
    // Exact optional tensor for the final LayerNorm bias. Per-layer norm bias
    // tensors use canonical *.bias names and are loaded with their layer.
    finalNormBiasTensor: null,
    // Activation applied to z by the linear-attention gated RMSNorm:
    // 'silu' | 'sigmoid'. This default is the single home of the legacy
    // meaning: manifests and Capsules converted before the field existed came
    // from Qwen3.5-family sources, whose Qwen3_5RMSNormGated hardcodes silu.
    // Converters author it explicitly (qwen4_exp maps output_gate_type).
    linearNormGateActivation: 'silu',
  },
  ffn: {
    activation: 'silu',
    gatedActivation: true,
    branchMode: 'auto',
    useDoubleWideMlp: false,
    swigluLimit: null,
  },
  rope: {
    ropeTheta: 10000,
    ropeLocalTheta: null,  // Same as ropeTheta (null = use ropeTheta)
    // Exact layer indices that bypass rotary position embeddings.
    disabledLayers: [],
    ropeInterleaved: false,
    mropeInterleaved: false,
    mropeSection: null,
    partialRotaryFactor: null,
    ropeLocalPartialRotaryFactor: null,
    ropeInverseFrequencies: null,
    ropeFrequencyBaseDim: null,
    ropeLocalFrequencyBaseDim: null,
    ropeScalingType: null,  // No scaling (null = disabled)
    ropeScalingFactor: 1.0,
    ropeLocalScalingType: null,  // Local scaling policy (null = no scaling)
    ropeLocalScalingFactor: 1.0,
    // YARN parameters - only relevant when ropeScalingType='yarn'
    yarnBetaFast: null,
    yarnBetaSlow: null,
    yarnOriginalMaxPos: null,
    // LongRoPE parameters - only relevant when ropeScalingType='longrope'
    longropeShortFactor: null,
    longropeLongFactor: null,
    longropeOriginalMaxPos: null,
    // Local YARN parameters - only relevant when ropeLocalScalingType='yarn'
    ropeLocalYarnBetaFast: null,
    ropeLocalYarnBetaSlow: null,
    ropeLocalYarnOriginalMaxPos: null,
  },
  output: {
    reasoningOutput: null,
    finalLogitSoftcapping: null,  // No softcapping (null = disabled)
    tieWordEmbeddings: false,
    scaleEmbeddings: false,
    embeddingScale: null,
    embeddingNormalization: null,
    logitInputScale: 1,
    logitOutputScale: 1,
    embeddingTranspose: false,
    embeddingVocabSize: null,
    embeddingPostprocessor: null,
    // Optional exact tensor name for an additive decoder/LM-head bias.
    lmHeadBiasTensor: null,
  },
  layerPattern: {
    type: 'uniform',  // All layers same type
    globalPattern: null,  // No alternating pattern (null = not applicable)
    period: null,  // No periodic pattern (null = not applicable)
    offset: null,  // For every-n: first global layer index modulo period
    layerTypes: null,  // For custom: explicit per-layer tags
    residualBranchScale: 1,
  },
  chatTemplate: {
    type: null,  // No chat template (null = disabled)
    enabled: false,
    thinking: null,  // Leave template thinking control unspecified
  },
  diffusionGemma: null,
  // Hyper-connection decoder contracts (qwen4_exp). Source-owned, manifest-only;
  // null means the mechanism is absent. See hyper-connection-decoder.schema.js.
  hyperConnections: null,
  indexedAttention: null,
  ngramEmbedding: null,
  rerank: null,
  sequence: null,
  pipeline: null,
  session: null,
  execution: null,
};

// =============================================================================
// Validation Helpers
// =============================================================================

/** @type {typeof import('./manifest.schema.js').isV1Manifest} */
export function isV1Manifest(manifest) {
  return manifest.version === 1 && !!manifest.groups;
}

/** @type {typeof import('./manifest.schema.js').hasMoEConfig} */
export function hasMoEConfig(manifest) {
  return manifest.moeConfig != null && manifest.moeConfig.numExperts > 1;
}

/** @type {typeof import('./manifest.schema.js').validateManifestInference} */
export function validateManifestInference(
  manifest
) {
  if (!manifest.inference) {
    throw new Error(
      `Manifest for "${manifest.modelId}" is missing required 'inference' field. ` +
      `This model was converted with an older version of DOPPLER. ` +
      `Please re-convert the model using the latest converter.`
    );
  }

  assertSupportedManifestInference(manifest);

  const { modelType } = /** @type {{ modelType?: string }} */ (manifest);
  if (modelType === 'diffusion' || modelType === 'energy') {
    return;
  }

  const read = readManifestFormat(manifest).inference;
  const inference = typeof structuredClone === 'function'
    ? structuredClone(read)
    : JSON.parse(JSON.stringify(read));
  validateRequiredInferenceFields(
    inference,
    manifest.modelId ?? 'unknown'
  );
}

/** @type {typeof import('./manifest.schema.js').hasInferenceConfig} */
export function hasInferenceConfig(
  manifest
) {
  return manifest.inference != null;
}

export { LINEAR_NORM_GATE_ACTIVATIONS };

// Only an absent field takes the schema default; null or an unknown spelling
// is a malformed manifest, never a request for the legacy meaning.
/** @type {typeof import('./manifest.schema.js').resolveLinearNormGateActivation} */
export function resolveLinearNormGateActivation(normalization, label = 'inference.normalization') {
  if (!normalization || typeof normalization !== 'object' || Array.isArray(normalization)) {
    throw new Error(`${label} must be an object to resolve linearNormGateActivation.`);
  }
  const declared = normalization.linearNormGateActivation;
  if (declared === undefined) {
    return /** @type {import('../execution/inference.schema.js').LinearNormGateActivation} */ (DEFAULT_MANIFEST_INFERENCE.normalization.linearNormGateActivation);
  }
  if (!LINEAR_NORM_GATE_ACTIVATIONS.includes(declared)) {
    throw new Error(
      `${label}.linearNormGateActivation must be one of ${LINEAR_NORM_GATE_ACTIVATIONS.join(', ')}; ` +
      `got ${JSON.stringify(declared)}.`
    );
  }
  return declared;
}

// Returns true when the model supports embedding workloads. Dedicated
// embedding models (modelType="embedding") always do; text-generation
// models opt in via inference.supportsEmbedding=true so the harness will
// dispatch workload="embedding" through pipeline.embed() instead of
// rejecting it as a model-type mismatch.
/** @type {typeof import('./manifest.schema.js').modelSupportsEmbedding} */
export function modelSupportsEmbedding(manifest) {
  if (manifest?.modelType === 'embedding') return true;
  return manifest?.inference?.supportsEmbedding === true;
}

/** @type {typeof import('./manifest.schema.js').modelSupportsSequence} */
export function modelSupportsSequence(manifest) {
  return manifest?.inference?.supportsSequence === true
    && manifest?.inference?.sequence != null
    && typeof manifest.inference.sequence === 'object'
    && !Array.isArray(manifest.inference.sequence);
}

/** @type {typeof import('./manifest.schema.js').modelSupportsRerank} */
export function modelSupportsRerank(manifest) {
  return manifest?.inference?.supportsRerank === true
    && manifest?.inference?.rerank != null
    && typeof manifest.inference.rerank === 'object'
    && !Array.isArray(manifest.inference.rerank);
}
