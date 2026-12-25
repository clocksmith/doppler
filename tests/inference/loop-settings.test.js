import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const { resolveLoopSettings } = await import('../../src/inference/pipelines/text/loop/loop-settings.js');

const { config } = JSON.parse(readFileSync(new URL('../fixtures/inkling2-mini/tiny-24l-48slot-reference.json', import.meta.url), 'utf8'));
const complete = () => ({
  rmsNormEps: 1e-6,
  slidingWindow: 1024,
  executionSchedule: { gateRank: 64 },
  loopArchitecture: structuredClone(config.loopArchitecture),
});

test('a complete fixed-loop model keeps the numbers it states', () => {
  const settings = resolveLoopSettings(complete());
  assert.equal(settings.dRel, 4);
  assert.equal(settings.logScalingNFloor, 4);
  assert.equal(settings.qkL2ClipThreshold, 1.8);
  assert.equal(settings.gateRank, 64);
  assert.equal(settings.slidingWindow, 1024);
});

test('each setting a fixed-loop model leaves out is an error that names it', () => {
  const fields = Object.keys(resolveLoopSettings(complete()));
  assert.equal(fields.length, 13);
  for (const field of fields) {
    const model = complete();
    if (field === 'gateRank') delete model.executionSchedule.gateRank;
    delete model[field];
    delete model.loopArchitecture[field];
    assert.throws(() => resolveLoopSettings(model), new RegExp(`positive (\\w+\\.)?${field}; got undefined`), field);
  }
  assert.throws(() => resolveLoopSettings({ ...complete(), loopArchitecture: null }), /loopArchitecture\.sconvKernelSize/);
  assert.throws(() => resolveLoopSettings({ ...complete(), slidingWindow: 0 }), /slidingWindow; got 0/);
});
