import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { writeTinyWindowedModel } from '../helpers/tiny-windowed-model.js';
import { destroyDevice } from '../../src/gpu/device.js';

// A prompt longer than the sliding window must give the same logits whether it is prefilled at once
// or fed one token at a time. Needs no model from outside.
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  console.log(`sliding-window-prefill: skipped (${probe.reason})`);
  process.exit(0);
}
const { load } = await import('../../src/index.js');
const furthest = (a, b) => a.reduce((max, value, i) => Math.max(max, Math.abs(value - b[i])), 0);

async function logitsOf(options, prompts) {
  const files = await writeTinyWindowedModel(options);
  const model = await load({ url: pathToFileURL(files.directory).href }, { cache: false });
  try {
    const prefill = async (inputIds) => {
      model.resetGenerationState();
      const result = await model.advanced.prefillWithLogits('', { inputIds, useChatTemplate: false });
      result.cache?.destroy?.();
      return Float32Array.from(result.logits);
    };
    const rows = [];
    for (const ids of prompts) {
      const whole = await prefill(ids);
      let single = await prefill(ids.slice(0, 1));
      for (let end = 2; end <= ids.length; end += 1) {
        const step = await model.advanced.decodeStepLogits(ids.slice(0, end), { useChatTemplate: false });
        single = Float32Array.from(step.logits);
      }
      rows.push({ whole, single });
    }
    return rows;
  } finally {
    await model.unload();
    await files.remove();
  }
}

const prompts = [6, 8, 9, 20, 41].map((length) => Array.from({ length }, (_, i) => 3 + ((i * 17 + (i >> 2)) % 60)));
// Five local layers of 8 tokens carry a change at most 35 positions, so the first token reaches the
// last logits of this pair only through the global layer.
const long = prompts.at(-1);
prompts.push([long[0] + 1, ...long.slice(1)]);
try {
  for (const sharedLayers of [0, 2]) {
    const windowed = await logitsOf({ slidingWindow: 8, sharedLayers }, prompts);
    const open = await logitsOf({ slidingWindow: 128, sharedLayers }, prompts);
    const reach = furthest(windowed.at(-1).whole, windowed.at(-2).whole);
    assert.ok(reach > 1e-3, `${sharedLayers} shared layers: the global layer must see the first token, ${reach}`);
    windowed.forEach(({ whole, single }, i) => {
      const label = `${prompts[i].length} tokens, ${sharedLayers} shared layers`;
      assert.ok(whole.every(Number.isFinite), `${label}: logits must be finite`);
      const distance = furthest(whole, single);
      assert.ok(distance < 1e-2, `${label}: whole prefill and single tokens differ by ${distance}`);
      const effect = furthest(whole, open[i].whole);
      if (prompts[i].length <= 8) assert.ok(effect < 1e-3, `${label}: the window must change nothing, ${effect}`);
      else assert.ok(effect > 5e-2, `${label}: the window must be seen, ${effect}`);
    });
  }
  console.log('sliding-window-prefill: ok');
} finally {
  destroyDevice();
}
