const ParamCategory = Object.freeze({
  GENERATION: 'generation',
  MODEL: 'model',
  SESSION: 'session',
  HYBRID: 'hybrid',
});

export const PARAM_CATEGORIES = Object.freeze({
  // Generation params
  temperature: ParamCategory.GENERATION,
  topK: ParamCategory.GENERATION,
  topP: ParamCategory.GENERATION,
  repetitionPenalty: ParamCategory.GENERATION,
  maxTokens: ParamCategory.GENERATION,
  stopSequences: ParamCategory.GENERATION,
  embeddingMode: ParamCategory.GENERATION,

  // Model params (manifest-primary, runtime-overridable)
  slidingWindow: ParamCategory.MODEL,
  slidingWindowSides: ParamCategory.MODEL,
  attnLogitSoftcapping: ParamCategory.MODEL,
  queryPreAttnScalar: ParamCategory.MODEL,
  queryKeyNorm: ParamCategory.MODEL,
  valueNorm: ParamCategory.MODEL,
  attentionOutputGate: ParamCategory.MODEL,
  causal: ParamCategory.MODEL,
  ropeTheta: ParamCategory.MODEL,
  ropeLocalTheta: ParamCategory.MODEL,
  ropeInterleaved: ParamCategory.MODEL,
  ropeInverseFrequencies: ParamCategory.MODEL,
  ropeFrequencyBaseDim: ParamCategory.MODEL,
  ropeLocalFrequencyBaseDim: ParamCategory.MODEL,
  ropeScalingType: ParamCategory.MODEL,
  ropeScalingFactor: ParamCategory.MODEL,
  ropeLocalScalingType: ParamCategory.MODEL,
  ropeLocalScalingFactor: ParamCategory.MODEL,
  yarnBetaFast: ParamCategory.MODEL,
  yarnBetaSlow: ParamCategory.MODEL,
  yarnOriginalMaxPos: ParamCategory.MODEL,
  ropeLocalYarnBetaFast: ParamCategory.MODEL,
  ropeLocalYarnBetaSlow: ParamCategory.MODEL,
  ropeLocalYarnOriginalMaxPos: ParamCategory.MODEL,
  rmsNormEps: ParamCategory.MODEL,
  rmsNormWeightOffset: ParamCategory.MODEL,
  linearNormGateActivation: ParamCategory.MODEL,
  postAttentionNorm: ParamCategory.MODEL,
  preFeedforwardNorm: ParamCategory.MODEL,
  postFeedforwardNorm: ParamCategory.MODEL,
  activation: ParamCategory.MODEL,
  gatedActivation: ParamCategory.MODEL,
  useDoubleWideMlp: ParamCategory.MODEL,
  finalLogitSoftcapping: ParamCategory.MODEL,
  tieWordEmbeddings: ParamCategory.MODEL,
  scaleEmbeddings: ParamCategory.MODEL,

  // Session params
  activationDtype: ParamCategory.SESSION,
  kvDtype: ParamCategory.SESSION,
  batchSize: ParamCategory.SESSION,
  readbackInterval: ParamCategory.SESSION,
  tokensPerSubmit: ParamCategory.SESSION,
  ringTokens: ParamCategory.SESSION,
  ringStop: ParamCategory.SESSION,
  ringStaging: ParamCategory.SESSION,
  layerSubmitInterval: ParamCategory.SESSION,
  wholeTokenProgram: ParamCategory.SESSION,
  logLevel: ParamCategory.SESSION,

  // Hybrid params
  useChatTemplate: ParamCategory.HYBRID,
  kernelPath: ParamCategory.HYBRID,
});

export const CategoryRules = Object.freeze({
  [ParamCategory.GENERATION]: { callTime: true, runtime: true, manifest: false },
  [ParamCategory.MODEL]: { callTime: false, runtime: true, manifest: true },
  [ParamCategory.SESSION]: { callTime: false, runtime: true, manifest: false },
  [ParamCategory.HYBRID]: { callTime: true, runtime: true, manifest: true },
});
