import assert from 'node:assert/strict';

import { createTrainingConfig } from '../../src/config/training-defaults.js';

const baseline = JSON.parse(JSON.stringify(createTrainingConfig()));

{
  const config = createTrainingConfig();
  config.training.lora.targetModules.push('unit_test_target');
  config.training.telemetry.alerts.thresholds.maxStepTimeMs = 99;
  config.training.ul.noiseSchedule.steps = 999;

  const freshConfig = createTrainingConfig();
  assert.equal(
    freshConfig.training.telemetry.alerts.thresholds.maxStepTimeMs,
    baseline.training.telemetry.alerts.thresholds.maxStepTimeMs
  );
  assert.equal(freshConfig.training.ul.noiseSchedule.steps, baseline.training.ul.noiseSchedule.steps);
  assert.equal(freshConfig.training.lora.targetModules.includes('unit_test_target'), false);
}

console.log('training-defaults-isolation.test: ok');
