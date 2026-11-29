import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  resolveInkling2LoopSchedule,
  resolveInkling2LayerAttentionTypes,
  buildInkling2ExecutionSchedule,
  mapInkling2SourceTensor,
  validateInkling2SourceHeader,
  assertSupportedInkling2LoopConversion,
} from '../../src/converter/inkling2-loop-source.js';
import { forgeInkling2SourceTruth } from '../../src/converter/inkling2-source-truth.js';
import { validateModelIRV2 } from '../../src/config/model-ir-v2.js';
import { compileExecutionSchedule } from '../../src/config/schema/execution/execution-schedule.schema.js';

const pinned = JSON.parse(
  readFileSync(new URL('../fixtures/inkling2-mini/official-source-metadata.json', import.meta.url), 'utf8')
);
const conversionAsset = JSON.parse(
  readFileSync(new URL('../../src/config/conversion/inkling2/inkling-2-mini-text-nvfp4-mxfp8.json', import.meta.url), 'utf8')
);

// 1. Attention type lowering: local_layer_ids / hybrid_sliding -> sliding_attention(1024) + full_attention
const attnTypes = resolveInkling2LayerAttentionTypes(pinned.config);
assert.ok(attnTypes);
assert.equal(attnTypes.slidingWindow, 1024);
assert.deepEqual(attnTypes.slotCounts, { sliding: 40, full: 8 });
assert.equal(attnTypes.weightLayerTypes.length, 24);
assert.equal(attnTypes.slotLayerTypes.length, 48);

// Explicit hybrid_sliding lowering check
const hybridLowered = resolveInkling2LayerAttentionTypes({
  ...pinned.config,
  text_config: {
    ...pinned.config.text_config,
    layer_types: pinned.config.text_config.local_layer_ids.length
      ? Array.from({ length: 24 }, (_, i) => (i % 6 === 5 ? 'full_attention' : 'hybrid_sliding'))
      : [],
  },
});
assert.deepEqual(hybridLowered.weightLayerTypes, attnTypes.weightLayerTypes);
assert.deepEqual(hybridLowered.slotCounts, { sliding: 40, full: 8 });

// 2. Compiled 48-step execution schedule matches conversion asset
const builtSchedule = buildInkling2ExecutionSchedule(pinned.config);
assert.ok(builtSchedule);
assert.equal(builtSchedule.steps.length, 48);
assert.equal(builtSchedule.slidingSlotCount, 40);
assert.equal(builtSchedule.fullSlotCount, 8);

const assetSchedule = compileExecutionSchedule(conversionAsset.inference.executionSchedule, {
  numLayers: 24,
  layerTypes: conversionAsset.inference.layerPattern.layerTypes,
  slidingWindow: conversionAsset.inference.attention.slidingWindow,
});
assert.deepEqual(assetSchedule.steps, builtSchedule.steps);
assert.equal(assetSchedule.slidingSlotCount, 40);
assert.equal(assetSchedule.fullSlotCount, 8);

// 3. Guard still rejects standard recipes, while accepting the explicit Inkling fixed-loop recipe
assert.throws(() => assertSupportedInkling2LoopConversion(pinned.config), /not yet supported/);
assert.doesNotThrow(() => assertSupportedInkling2LoopConversion(pinned.config, conversionAsset));

// 4. All 1,244 pinned official checkpoint tensors map cleanly & validate geometry + companion scales
const headerValidation = validateInkling2SourceHeader(pinned.config, pinned.tensors);
assert.equal(headerValidation.totalTensors, 1244);
assert.equal(headerValidation.textTensors, 822);
assert.equal(headerValidation.visionTensors, 422);
assert.equal(headerValidation.drafterTensors, 0);
assert.deepEqual(
  headerValidation.expertFormatByLayer,
  [...Array(20).fill('nvfp4'), ...Array(4).fill('mxfp8')]
);

// Verify critical individual mappings (offset attn_queries, unpad unembed, interleaved w13, preserved vision/drafter)
assert.equal(mapInkling2SourceTensor('model.llm.attn_res.attn_queries.0', pinned.config).targetName, 'model.layers.1.attention_input.query');
assert.equal(mapInkling2SourceTensor('model.llm.attn_res.attn_queries.22', pinned.config).targetName, 'model.layers.23.attention_input.query');
assert.equal(mapInkling2SourceTensor('model.llm.unembed.weight', pinned.config).unpadVocabRows, 200058);
assert.equal(mapInkling2SourceTensor('model.llm.layers.0.mlp.experts.w13_weight', pinned.config).rowInterleaved, true);
assert.equal(mapInkling2SourceTensor('model.visual.backbone.embeddings.class_embedding', pinned.config).lowered, false);
assert.equal(mapInkling2SourceTensor('model.mtp.layers.0.weight', pinned.config).lowered, false);

// 5. Companion scale integrity checks MUST reject missing amax / outer_scale_denominator / wrong dtype
const missingAmax = { ...pinned.tensors };
delete missingAmax['model.llm.layers.0.mlp.experts.w13_weight_amax'];
assert.throws(() => validateInkling2SourceHeader(pinned.config, missingAmax), /missing required tensor.*w13_weight_amax/);

const badScaleDtype = {
  ...pinned.tensors,
  'model.llm.layers.20.mlp.experts.w13_weight_scale': { dtype: 'F8_E4M3', shape: [128, 2304, 72] },
};
assert.throws(() => validateInkling2SourceHeader(pinned.config, badScaleDtype), /MXFP8 expert dtype contract mismatch/);

// 6. Forge signed ModelIR v2 receipt through source-truth-forge.js & model-ir-v2.js
const { receipt } = forgeInkling2SourceTruth(pinned.config, pinned.tensors, {
  checkpointId: pinned.checkpointId,
  repository: pinned.checkpointId,
  revision: pinned.revision,
});
assert.equal(receipt.schema, 'doppler.source-truth-forge-receipt/v2');
assert.equal(validateModelIRV2(receipt.modelIR).ok, true);
assert.deepEqual(receipt.modelIR.supportScope.loweredEntryPoints, ['text.generate']);
assert.deepEqual(receipt.modelIR.supportScope.unloweredEntryPoints, ['vision.encode', 'drafter.speculate']);
assert.equal(receipt.modelIR.blockSchedules[0].blocks.length, 48);
assert.equal(receipt.unresolvedFacts.length, 2);

const sched = resolveInkling2LoopSchedule(pinned.config);
assert.equal(sched.weightLayers, 24);
assert.equal(sched.executionLayers, 48);

console.log('inkling2-source-truth.test: 1,244 pinned tensors + ModelIR v2 + conversion asset passed');
