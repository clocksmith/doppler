import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { readManifestFormat } from '../../src/config/manifest-format.js';
import { validateRequiredInferenceFields } from '../../src/inference/pipelines/text/config.js';

function readJson(relativePath) {
  return JSON.parse(readFileSync(path.join(process.cwd(), relativePath), 'utf8'));
}

const conversionConfig = readJson(
  'src/config/conversion/embeddinggemma/google-embeddinggemma-300m-q4k-ehf16-af32.json'
);
const localManifest = readManifestFormat(readJson(
  'models/local/google-embeddinggemma-300m-q4k-ehf16-af32/manifest.json'
));

assert.ok(
  !Object.hasOwn(conversionConfig.execution.kernels, 'lm_head_tiled'),
  'EmbeddingGemma conversion config must not stamp lm_head_tiled kernel metadata'
);
assert.ok(
  !Object.hasOwn(conversionConfig.execution.kernels, 'sample'),
  'EmbeddingGemma conversion config must not stamp sample kernel metadata'
);
assert.ok(
  !Object.hasOwn(conversionConfig.execution.kernels, 'lm_head_gemv'),
  'EmbeddingGemma conversion config must not stamp lm_head_gemv kernel metadata'
);

assert.doesNotThrow(
  () => validateRequiredInferenceFields(conversionConfig.inference, conversionConfig.output.modelBaseId),
  'EmbeddingGemma conversion config must satisfy required inference-field validation'
);
assert.doesNotThrow(
  () => validateRequiredInferenceFields(localManifest.inference, localManifest.modelId),
  'Checked-in local EmbeddingGemma manifest must satisfy required inference-field validation'
);

// The source checkpoint's layers 5, 11, 17 and 23 are global.
for (const { layerPattern } of [conversionConfig.inference, localManifest.inference]) {
  assert.deepEqual([layerPattern.period, layerPattern.offset], [6, 5]);
}

// The source says sliding_window 512 with use_bidirectional_attention: 257 in both directions
// (src/converter/attention-window.js), which only a two-sided shader can cut.
for (const { attention, execution } of [
  { ...conversionConfig.inference, execution: conversionConfig.execution }, localManifest.inference,
]) {
  assert.deepEqual([attention.causal, attention.slidingWindow, attention.slidingWindowSides], [false, 257, 'both']);
  assert.equal(execution.kernels.attn_small.kernel, 'attention_small_two_sided.wgsl');
}

console.log('embeddinggemma-execution-contract.test: ok');
