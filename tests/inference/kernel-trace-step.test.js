import assert from 'node:assert/strict';
import { setGPUDevice } from '../../src/debug/config.js';
import { kernelTrace, traceStep } from '../../src/inference/pipelines/text/observation/kernel-trace.js';

// Without a device the snapshot fails, and the trace must say so.
setGPUDevice(null);
await traceStep('matmul', 'off', 0, { size: 16 }, [4]);
kernelTrace.enable({ layers: [], breakOnAnomaly: false, explosionThreshold: 10, collapseThreshold: 1e-6, maxSteps: 4 });
try {
  await assert.rejects(traceStep('matmul', 'lm_head', -1, { size: 16 }, [4]),
    /\[TRACE\] Failed to snapshot output for lm_head: .*GPU device not initialized/);
} finally {
  kernelTrace.disable();
}
console.log('kernel-trace-step.test: ok');
