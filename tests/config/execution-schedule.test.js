import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  compileExecutionSchedule,
  assertScheduleSlotGeometry,
  validateExecutionV1Schedule,
} from '../../src/config/schema/execution/execution-schedule.schema.js';
import { mergeConfig } from '../../src/config/merge.js';

const cpuTrace = JSON.parse(
  fs.readFileSync(
    new URL('../fixtures/inkling2-mini/transformers-cpu-schedule.json', import.meta.url),
    'utf8'
  )
);

// Build 24 Inkling 2 Mini weight layer types: local at 0-4,6-10,12-16,18-22 (20), full at 5,11,17,23 (4).
const miniRawLayerTypes = Array.from({ length: 24 }, (_, idx) => (
  idx % 6 === 5 ? 'full_attention' : 'hybrid_sliding'
));

const miniScheduleSpec = {
  kind: 'fixed-loop',
  weightLayers: 24,
  executionLayers: 48,
  coreStart: 6,
  coreEnd: 18,
  passes: 3,
  blockSize: 6,
  gateRank: 64,
  expectedSlotCounts: {
    sliding: 40,
    full: 8,
  },
};

// 1. Fixed-loop schedule matches pinned Transformers CPU trace and lowers hybrid_sliding -> sliding_attention.
const compiledMini = compileExecutionSchedule(miniScheduleSpec, {
  numLayers: 24,
  layerTypes: miniRawLayerTypes,
  slidingWindow: 1024,
});

assert.equal(compiledMini.kind, 'fixed-loop');
assert.equal(compiledMini.weightLayers, 24);
assert.equal(compiledMini.executionLayers, 48);
assert.equal(compiledMini.stateSlotCount, 48);
assert.equal(compiledMini.slidingSlotCount, 40);
assert.equal(compiledMini.fullSlotCount, 8);
assert.deepEqual(
  compiledMini.steps.map((s) => s.weightLayerId),
  cpuTrace.weightIndices
);
assert.deepEqual(
  compiledMini.steps.map((s) => s.stateSlotId),
  cpuTrace.cacheIndices
);
assert.equal(compiledMini.steps[5].anchorAction, 'save-prelude');
assert.equal(compiledMini.steps[18].anchorAction, 'restore-prelude');
assert.equal(compiledMini.steps[30].anchorAction, 'restore-prelude');
assert.equal(compiledMini.steps[6].readsPriorPass, false);
assert.equal(compiledMini.steps[18].readsPriorPass, true);
assert.equal(compiledMini.steps[30].readsPriorPass, true);
assert.equal(compiledMini.steps[42].readsPriorPass, false);

// Assert exact 40 sliding rings and 8 full contiguous slots.
assertScheduleSlotGeometry(compiledMini, {
  stateSlotCount: 48,
  slidingSlots: 40,
  fullSlots: 8,
  requireSlidingRing: true,
});
assert.equal(
  compiledMini.slots.filter((s) => s.kvLayout === 'ring').length,
  40
);
assert.equal(
  compiledMini.slots.filter((s) => s.kvLayout === 'contiguous').length,
  8
);

// 2. Linear schedule default for ordinary models.
const linear = compileExecutionSchedule(null, {
  numLayers: 4,
  layerTypes: ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'],
  slidingWindow: 128,
});
assert.equal(linear.kind, 'linear');
assert.equal(linear.executionLayers, 4);
assert.deepEqual(linear.steps.map((s) => s.stateSlotId), [0, 1, 2, 3]);
assert.equal(linear.slidingSlotCount, 2);
assert.equal(linear.fullSlotCount, 2);

// 3. Negative test: aliased stateSlotId across passes MUST fail fast.
const aliasedSteps = compiledMini.steps.map((step) => ({
  stepId: step.stepId,
  passId: step.passId,
  weightLayerId: step.weightLayerId,
  stateSlotId: step.stepId === 18 ? 6 : step.stateSlotId, // alias pass 1 layer 6 to pass 0 layer 6
  anchorAction: step.anchorAction,
  readsPriorPass: step.readsPriorPass,
}));
assert.throws(
  () => compileExecutionSchedule({ ...miniScheduleSpec, steps: aliasedSteps }, {
    numLayers: 24,
    layerTypes: miniRawLayerTypes,
    slidingWindow: 1024,
  }),
  /aliases stateSlotId=6/i
);
assert.throws(
  () => validateExecutionV1Schedule({ ...miniScheduleSpec, steps: aliasedSteps }),
  /aliases stateSlotId=6/i
);

// 4. Negative test: cross-layer fusions across pass boundaries MUST fail fast.
assert.throws(
  () => compileExecutionSchedule(miniScheduleSpec, {
    numLayers: 24,
    layerTypes: miniRawLayerTypes,
    slidingWindow: 1024,
    session: { usePostFfnNextInputRMSNormPairFusion: true },
  }),
  /usePostFfnNextInputRMSNormPairFusion/
);
assert.throws(
  () => compileExecutionSchedule(miniScheduleSpec, {
    numLayers: 24,
    layerTypes: miniRawLayerTypes,
    slidingWindow: 1024,
    session: { useSandwichRMSNormPairFusion: true },
  }),
  /useSandwichRMSNormPairFusion/
);

// 5. Negative test: runtime overrides cannot mutate source-owned schedule or loopArchitecture.
const minimalManifest = {
  modelId: 'inkling2-mini-test',
  architecture: { numLayers: 24, hiddenSize: 32 },
  inference: {
    attention: {},
    normalization: {},
    ffn: {},
    rope: {},
    output: {},
    session: {},
    chatTemplate: {},
    layerPattern: { type: 'custom', layerTypes: miniRawLayerTypes },
    schedule: miniScheduleSpec,
    loopArchitecture: { dRel: 4 },
  },
};
assert.throws(
  () => mergeConfig(minimalManifest, { schedule: { kind: 'linear' } }),
  /source-owned/i
);
assert.throws(
  () => mergeConfig(minimalManifest, { execution: { schedule: { kind: 'linear' } } }),
  /source-owned/i
);
assert.throws(
  () => mergeConfig(minimalManifest, { loopArchitecture: { dRel: 8 } }),
  /source-owned/i
);
const mergedOk = mergeConfig(minimalManifest, {});
assert.equal(mergedOk.inference.schedule.kind, 'fixed-loop');
assert.equal(mergedOk.inference.loopArchitecture.dRel, 4);

console.log('execution-schedule.test: passed');
