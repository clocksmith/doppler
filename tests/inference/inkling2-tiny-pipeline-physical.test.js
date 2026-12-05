import assert from 'node:assert/strict';
import { createKVCache } from '../../src/inference/pipelines/text/initialization/init-kv-cache.js';
import { loadLoRAFromManifest } from '../../src/experimental/adapters/lora-loader.js';
import { createInkling2TinyPipeline } from '../helpers/inkling2-tiny-pipeline.js';

const {
  fixture, cfg, state, generator, baseOpts, baseRuntime, modelConfig, executionSchedule,
  allocatedBuffers, resetSequence, decodeF32, uploadWeight2D, argmax, maxAbsDiff, H, Q, KV,
} = await createInkling2TinyPipeline();
const tokens = fixture.tokens;
const PARITY_TOL = 2e-4;

// === TEST 1: Uneven chunked prefill [3, 2, 2] + cached decode steps 7, 8, 9 ===
resetSequence();
const h0 = await generator._prefillToHidden(tokens.slice(0, 3), baseOpts);
await generator._commitPrefillHiddenChunk(h0);
assert.equal(state.currentSeqLen, 3);
const h1 = await generator._prefillToHidden(tokens.slice(3, 5), baseOpts);
await generator._commitPrefillHiddenChunk(h1);
assert.equal(state.currentSeqLen, 5);
const prefill7 = await generator._prefill(tokens.slice(5, 7), baseOpts);
assert.equal(state.currentSeqLen, 7);
assert.equal(prefill7.length, cfg.vocabSize, 'Untied head must emit exactly unpadded_vocab_size (50) logits');

const diffPrefill7 = maxAbsDiff(prefill7, fixture.cachedLogits['7']);
const diffPrefill7Uncached = maxAbsDiff(prefill7, fixture.uncachedLogits['7']);
assert.ok(diffPrefill7 < PARITY_TOL, `Uneven chunked prefill [3,2,2] vs HF cached diff=${diffPrefill7}`);
assert.ok(diffPrefill7Uncached < PARITY_TOL, `Uneven chunked prefill [3,2,2] vs HF uncached diff=${diffPrefill7Uncached}`);
assert.equal(argmax(prefill7), argmax(fixture.uncachedLogits['7']));
assert.ok(argmax(prefill7) < cfg.vocabSize);

// Inject a failed dispatch AFTER a ring write on decode step 7 (pos=7 wraps ring slot 7%4=3!)
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 8), {
    ...baseOpts,
    _onAfterLoopSlotKVWrite: (step) => {
      if (step.stateSlotId === 0) {
        throw new Error('Injected dispatch failure right after ring slot 0 write');
      }
    },
  }),
  /Injected dispatch failure right after ring slot 0 write/
);
// Prove rollback restored exact pre-failure seqLen and ring/conv state!
assert.equal(state.currentSeqLen, 7);
assert.equal(state.loopSequenceCorrupted, false);

// Now run cached decode steps 7, 8, 9 (crossing sliding window wrap 2.5x!)
let maxDecodeDiff = 0;
for (const pos of [7, 8, 9]) {
  const { logits: stepLogits } = await generator.decodeStepLogits(tokens.slice(0, pos + 1), baseOpts);
  assert.equal(stepLogits.length, cfg.vocabSize);
  assert.equal(state.currentSeqLen, pos + 1);
  const key = String(pos + 1);
  const dCached = maxAbsDiff(stepLogits, fixture.cachedLogits[key]);
  const dUncached = maxAbsDiff(stepLogits, fixture.uncachedLogits[key]);
  maxDecodeDiff = Math.max(maxDecodeDiff, dCached, dUncached);
  assert.ok(dCached < PARITY_TOL, `Decode step pos=${pos} vs HF cached diff=${dCached}`);
  assert.ok(dUncached < PARITY_TOL, `Decode step pos=${pos} vs HF uncached diff=${dUncached}`);
  assert.equal(argmax(stepLogits), argmax(fixture.uncachedLogits[key]), `Greedy token mismatch at pos=${pos}`);
  assert.ok(argmax(stepLogits) < cfg.vocabSize);
}

// === TEST 2: Auto-chunked one-shot prefill (full 10-token prefix) vs Transformers & cached decode ===
resetSequence();
const full10Logits = await generator._prefillInputIdsToLogits(tokens.slice(0, 10), baseOpts);
assert.equal(state.currentSeqLen, 10);
const diffFull10 = maxAbsDiff(full10Logits, fixture.uncachedLogits['10']);
assert.ok(diffFull10 < PARITY_TOL, `Full 10-token auto-chunked prefill vs HF uncached diff=${diffFull10}`);
assert.equal(argmax(full10Logits), argmax(fixture.uncachedLogits['10']));

// === TEST 2b: Recorded single-token _decodeStep (GPU argmax + softcap(30)) ===
resetSequence();
await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const sampledTok7 = await generator._decodeStep(tokens.slice(0, 8), baseOpts);
assert.equal(sampledTok7, argmax(fixture.uncachedLogits['8']), 'Recorded _decodeStep greedy token must match HF');
assert.ok(sampledTok7 >= 0 && sampledTok7 < cfg.vocabSize, 'Sampled token must stay inside unpadded vocab (< 50)');

// === TEST 2c: F16 KV cache lane (40 sliding f16 rings + 8 full f16 caches) ===
const f16Runtime = structuredClone(baseRuntime);
f16Runtime.inference.session.kvcache.kvDtype = 'f16';
const f16KV = createKVCache(modelConfig, true, false, f16Runtime.inference);
assert.equal(f16KV.kvDtype, 'f16');
const savedF32KV = state.kvCache;
state.kvCache = f16KV;
state.runtimeConfig = f16Runtime;
resetSequence();
const f16Prefill7 = await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const { logits: f16Decode8 } = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const f16Diff = Math.max(
  maxAbsDiff(f16Prefill7, fixture.uncachedLogits['7']),
  maxAbsDiff(f16Decode8, fixture.uncachedLogits['8'])
);
assert.ok(f16Diff < 5e-3, `F16 KV parity diff too large: ${f16Diff}`);
assert.equal(argmax(f16Prefill7), argmax(fixture.uncachedLogits['7']));
assert.equal(argmax(f16Decode8), argmax(fixture.uncachedLogits['8']));
state.kvCache = savedF32KV;
state.runtimeConfig = baseRuntime;
f16KV.destroy();

// Match the adapter against its explicitly merged weights on a repeated layer.
const adapterLayer = executionSchedule.steps.find(step => step.passId === 1).weightLayerId;
const adapterLayerWeights = state.weights.get(`layer_${adapterLayer}`);
const projections = [
  ['q_proj', 'q_proj.linear', 'qProj', Q, H],
  ['k_proj', 'k_proj.linear', 'kProj', KV, H],
  ['v_proj', 'v_proj.linear', 'vProj', KV, H],
  ['o_gate_proj', 'o_proj.gate_proj', 'oGateProj', Q, H],
  ['o_proj', 'o_proj.linear', 'oProj', H, Q],
];
const tensors = [];
const originalWeights = {};
for (const [, sourceName, weightKey, rows, cols] of projections) {
  const a = Float32Array.from({ length: cols }, (_, k) => (k % 5 - 2) / 5);
  const b = Float32Array.from({ length: rows }, (_, n) => (n % 7 - 3) / 7);
  const prefix = `base_model.model.model.language_model.layers.${adapterLayer}.self_attn.${sourceName}`;
  tensors.push(
    { name: `${prefix}.lora_A.weight`, shape: [1, cols], dtype: 'f32', data: [...a] },
    { name: `${prefix}.lora_B.weight`, shape: [rows, 1], dtype: 'f32', data: [...b] }
  );
  originalWeights[weightKey] = adapterLayerWeights[weightKey];
  const weights = decodeF32(fixture.weights.layers[adapterLayer][weightKey]);
  const merged = weights.map((value, i) => value + 0.5 * a[i % cols] * b[Math.floor(i / cols)]);
  adapterLayerWeights[weightKey] = uploadWeight2D(merged, rows, cols, `merged_${weightKey}`);
}
resetSequence();
const mergedPrefill = await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const mergedDecode = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const mergedToken = await generator._decodeStep(tokens.slice(0, 9), baseOpts);

Object.assign(adapterLayerWeights, originalWeights);
state.lora = await loadLoRAFromManifest({
  id: 'inkling-fixture-adapter',
  name: 'Inkling fixture adapter',
  baseModel: 'inkling2-tiny',
  version: '1.0.0',
  rank: 1,
  alpha: 0.5,
  weightsLayout: 'peft',
  targetModules: projections.map(([moduleName]) => moduleName),
  tensors,
});
resetSequence();
const adaptedPrefill = await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const adaptedDecode = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const adaptedToken = await generator._decodeStep(tokens.slice(0, 9), baseOpts);
const adapterDiff = Math.max(
  maxAbsDiff(adaptedPrefill, mergedPrefill),
  maxAbsDiff(adaptedDecode.logits, mergedDecode.logits)
);
assert.ok(adapterDiff < 1e-4, `Looped LoRA vs merged weights diff=${adapterDiff}`);
assert.ok(maxAbsDiff(adaptedPrefill, fixture.uncachedLogits['7']) > 1e-3);
assert.equal(adaptedToken, mergedToken);
state.lora = null;

// === TEST 2d: Negative pass-state aliasing test (aliasing pass 1 onto pass 0 slots MUST diverge!) ===
const aliasedSchedule = {
  ...modelConfig.executionSchedule,
  steps: modelConfig.executionSchedule.steps.map((step) => (
    step.passId === 1 ? { ...step, stateSlotId: step.weightLayerId } : step
  )),
};
state.modelConfig = { ...modelConfig, executionSchedule: aliasedSchedule };
resetSequence();
await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);
const { logits: aliasedDecode8 } = await generator.decodeStepLogits(tokens.slice(0, 8), baseOpts);
const aliasedDiff = maxAbsDiff(aliasedDecode8, fixture.uncachedLogits['8']);
assert.ok(aliasedDiff > 1e-2, `Negative slot-alias test MUST diverge from reference; got diff=${aliasedDiff}`);
state.modelConfig = modelConfig;
resetSequence();
await generator._prefillInputIdsToLogits(tokens.slice(0, 7), baseOpts);

// === TEST 3: Unrecoverable rollback after ring write MUST poison and refuse reuse ===
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 9), {
    ...baseOpts,
    _simulateLoopRollbackFailure: true,
    _onAfterLoopSlotKVWrite: (step) => {
      if (step.stateSlotId === 0) {
        throw new Error('Injected unrecoverable failure after ring write');
      }
    },
  }),
  /session poisoned and refuses reuse/i
);
assert.equal(state.loopSequenceCorrupted, true);
assert.equal(state.isLoaded, false);
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 9), baseOpts),
  /Model not loaded|Refusing reuse of corrupted loop session/i
);
// Even if a caller resets isLoaded without resetting/reloading, the corruption guard still refuses reuse.
state.isLoaded = true;
await assert.rejects(
  generator.decodeStepLogits(tokens.slice(0, 9), baseOpts),
  /Refusing reuse of corrupted loop session/i
);

// Cleanup GPU resources
state.decodeBuffers.release();
state.loopSession.destroy();
state.kvCache.destroy();
for (const b of allocatedBuffers) b.destroy();

console.log(
  `inkling2-tiny-pipeline-physical.test: ALL PASSED! ` +
  `prefill[3,2,2] maxDiff=${diffPrefill7.toExponential(2)}, ` +
  `decode[7..9] maxDiff=${maxDecodeDiff.toExponential(2)}, ` +
  `full10 maxDiff=${diffFull10.toExponential(2)}, ` +
  `f16kv maxDiff=${f16Diff.toExponential(2)}`
);
process.exit(0);
