import assert from 'node:assert/strict';
import { readFileSync } from "node:fs";
import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';

installNodeFileFetchShim();

const { convertModel } = await import('../../src/converter/core.js');
const { resolveConversionPlan } = await import('../../src/converter/conversion-plan.js');
const { resolveInkling2LoopLayer, resolveInkling2LoopSchedule } =
  await import('../../src/converter/inkling2-loop-source.js');

// Relevant fields from thinkingmachines/Inkling-2-Mini at c9d028302cd0f035fdf8e7e91f089a4ce94d2195.
const textConfig = {
  model_type: 'inkling2_loop_text',
  num_hidden_layers: 24,
  n_layers_per_attn_res_block: 6,
  loop_config: { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false },
};
const rawConfig = { model_type: 'inkling2_loop', text_config: textConfig };
const schedule = resolveInkling2LoopSchedule(rawConfig);
assert.deepEqual(schedule, {
  weightLayers: 24, executionLayers: 48, blockSize: 6, coreStart: 6, coreEnd: 18, passes: 3, gateRank: 64,
});
assert.deepEqual(resolveInkling2LoopSchedule(textConfig), schedule);

const range = (from, to) => Array.from({ length: to - from }, (_, index) => from + index);
const states = range(0, 48).map((index) => resolveInkling2LoopLayer(schedule, index));
const reference = JSON.parse(readFileSync(new URL("../fixtures/inkling2-mini/transformers-cpu-schedule.json", import.meta.url), "utf8"));
assert.deepEqual(states.map((step) => step.weightIndex), reference.weightIndices);
assert.deepEqual(states.map((step) => step.cacheIndex), reference.cacheIndices);
assert.deepEqual(states.map((step) => step.weightIndex),
  [...range(0, 18), ...range(6, 18), ...range(6, 18), ...range(18, 24)]);
assert.deepEqual(states.map((step) => step.cacheIndex), [...range(0, 18), ...range(24, 48), ...range(18, 24)]);
assert.deepEqual(states.map((step) => step.loopPass),
  [...Array(6).fill(null), ...Array(12).fill(0), ...Array(12).fill(1), ...Array(12).fill(2), ...Array(6).fill(null)]);
assert.equal(new Set(states.map((step) => step.cacheIndex)).size, 48);
for (const index of [-1, 48, 1.5, NaN]) {
  assert.throws(() => resolveInkling2LoopLayer(schedule, index), /outside the fixed-loop schedule/);
}

for (const [change, reason] of [
  [{ is_varloop: true }, /requires a fixed loop/],
  [{ core_start: 7 }, /unaligned attention residual blocks/],
  [{ core_end: 24 }, /invalid fixed-loop geometry/],
  [{ num_passes: 1 }, /invalid fixed-loop geometry/],
  [{ num_passes: Number.MAX_SAFE_INTEGER }, /exceeds safe integer precision/],
  [{ gate_rank: undefined }, /invalid fixed-loop geometry/],
]) {
  assert.throws(() => resolveInkling2LoopSchedule({
    ...textConfig, loop_config: { ...textConfig.loop_config, ...change },
  }), reason);
}
assert.equal(resolveInkling2LoopSchedule({ model_type: 'qwen3' }), null);
assert.throws(() => resolveInkling2LoopSchedule({ model_type: 'inkling2_loop' }), /explicit inkling2_loop_text/);

const unsupported = /not yet supported \(24 stored layers, 48 applications\).*pass-private caches/;
assert.throws(() => resolveConversionPlan({ rawConfig }), unsupported);
await assert.rejects(() => convertModel({ config: rawConfig }, {
  readTensorData() { assert.fail('unexpected weight read'); },
  writeShard() { assert.fail('unexpected shard write'); },
  writeManifest() { assert.fail('unexpected manifest write'); },
}), unsupported);
