import assert from 'node:assert/strict';
import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';
import { createExecutionV1Session } from '../helpers/execution-v1-fixtures.js';

installNodeFileFetchShim();

const { parseModelConfig } = await import('../../src/inference/pipelines/text/config.js');

const manifest = {
  modelId: 'gemma3-layer-pattern-test',
  eos_token_id: 1,
  quantization: 'F16',
  architecture: {
    numLayers: 18,
    hiddenSize: 640,
    intermediateSize: 2048,
    numAttentionHeads: 4,
    numKeyValueHeads: 1,
    headDim: 256,
    vocabSize: 262144,
    maxSeqLen: 32768,
    ropeTheta: 1000000,
    rmsNormEps: 1e-6,
  },
  inference: {
    attention: {
      queryPreAttnScalar: 256,
      attnLogitSoftcapping: null,
      slidingWindow: 512,
      queryKeyNorm: true,
      valueNorm: false,
      attentionBias: false,
      causal: true,
    },
    normalization: {
      rmsNormEps: 1e-6,
      rmsNormWeightOffset: true,
      postAttentionNorm: true,
      preFeedforwardNorm: true,
      postFeedforwardNorm: true,
    },
    ffn: {
      activation: 'gelu',
      gatedActivation: true,
      branchMode: 'auto',
      useDoubleWideMlp: false,
      swigluLimit: null,
    },
    rope: {
      ropeTheta: 1000000,
      ropeLocalTheta: 10000,
      ropeScalingType: null,
      ropeScalingFactor: 1.0,
      mropeInterleaved: false,
      mropeSection: null,
      partialRotaryFactor: null,
      ropeLocalPartialRotaryFactor: null,
      ropeFrequencyBaseDim: null,
      ropeLocalFrequencyBaseDim: null,
      ropeLocalScalingType: null,
      ropeLocalScalingFactor: 1.0,
      yarnBetaFast: null,
      yarnBetaSlow: null,
      yarnOriginalMaxPos: null,
      longropeShortFactor: null,
      longropeLongFactor: null,
      longropeOriginalMaxPos: null,
      ropeLocalYarnBetaFast: null,
      ropeLocalYarnBetaSlow: null,
      ropeLocalYarnOriginalMaxPos: null,
    },
    output: {
      finalLogitSoftcapping: null,
      tieWordEmbeddings: true,
      scaleEmbeddings: true,
      embeddingScale: null,
      logitInputScale: 1,
      embeddingTranspose: false,
      embeddingVocabSize: 262144,
      embeddingPostprocessor: null,
    },
    layerPattern: {
      type: 'every-n',
      globalPattern: null,
      period: 6,
      offset: 5,
      residualBranchScale: 1,
    },
    chatTemplate: {
      type: 'gemma',
      enabled: true,
    },
    session: createExecutionV1Session(),
  },
  config: {
    model_type: 'gemma3_text',
  },
};

const parsed = parseModelConfig(manifest, null);
const firstTwelve = parsed.layerTypes.slice(0, 12);

assert.deepEqual(firstTwelve, [
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'full_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'full_attention',
]);

const offsetManifest = {
  ...manifest,
  modelId: 'gemma3-layer-pattern-offset-test',
  inference: {
    ...manifest.inference,
    layerPattern: {
      ...manifest.inference.layerPattern,
      offset: 0,
    },
  },
};

const parsedOffset = parseModelConfig(offsetManifest, null);
const firstTwelveOffset = parsedOffset.layerTypes.slice(0, 12);

assert.deepEqual(firstTwelveOffset, [
  'full_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'full_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
  'sliding_attention',
]);

// A period or offset that is not a whole number is refused. An empty offset used to count as 0,
// and a period given as text joined with the numbers: both named the wrong layers.
const withPattern = (layerPattern) => ({
  ...manifest,
  inference: { ...manifest.inference, layerPattern: { ...manifest.inference.layerPattern, ...layerPattern } },
});
for (const offset of [undefined, null, '5', 5.5]) {
  assert.throws(() => parseModelConfig(withPattern({ offset }), null), /layerPattern\.offset must be a whole number for every-n/);
}
for (const period of [undefined, null, '6', 0, 6.5, -6]) {
  assert.throws(() => parseModelConfig(withPattern({ period }), null), /layerPattern\.period must be a whole number above 0 for every-n/);
}
assert.doesNotThrow(() => parseModelConfig(withPattern({ type: 'uniform', period: null, offset: null }), null));

console.log('layer-pattern-every-n.test: ok');
