import assert from 'node:assert/strict';
import { attachPreparedDecodeWorkspace } from "../../src/inference/pipelines/text/execution/execution-plan.js";

const workspace = {};
const base = { decodeBuffers: { getWorkspace: device => (device === 'device' ? workspace : null) }, activationDtype: 'f32',
  config: { modelType: 'transformer', useMoE: true, expertFormat: 'qwen3_5' },
  runtimeMoERoutingConfig: { activeExpertSelection: 'topk-route' } };
const warnings = [], warn = console.warn;
console.warn = (...parts) => warnings.push(parts.join(' '));
const attach = (change, { enabled = true, recorder = {}, stats = {} } = {}) => {
  const result = attachPreparedDecodeWorkspace(enabled, recorder, { ...base, stats, ...change }, 'device');
  return { result, recorder, report: stats.preparedDecodeWorkspace };
};
try {
  // Single-token, logits and batch decode attach the same session workspace when eligible.
  for (const change of [{}, { config: { useMoE: false } }]) {
    const { result, recorder, report } = attach(change);
    assert.equal(result, workspace);
    assert.equal(recorder.decodeWorkspace, workspace);
    assert.deepEqual(report, { status: 'used', usedSteps: 1, ordinarySteps: 0, reason: null });
  }

  // Every other step takes ordinary decode, allocates no scratch and says why.
  const untouched = { getWorkspace() { assert.fail('ineligible step allocated scratch'); } };
  const formats = ['gemma4', 'gpt-oss'].map(expertFormat => [{ config: { ...base.config, expertFormat } }, 'moe-route-unsupported']);
  const routes = ['all', 'topk-readback'].map(activeExpertSelection => [{ runtimeMoERoutingConfig: { activeExpertSelection } }, 'moe-route-unsupported']);
  for (const [change, reason] of [...formats, ...routes, [{ decodeBuffers: null }, 'no-decode-buffers'],
    [{ activationDtype: 'f16' }, 'activations-not-f32'], [{ activationPrecision: 'two-f32' }, 'activations-not-f32'],
    [{ lora: {} }, 'lora'], [{ operatorDiagnostics: {} }, 'operator-diagnostics'], [{ trainingCapture: {} }, 'training-capture'],
    [{ channelGainRequest: {} }, 'channel-gain-request'], [{ debugProbes: [{}] }, 'debug-probes']]) {
    const { result, recorder, report } = attach({ decodeBuffers: untouched, ...change }, { recorder: { decodeWorkspace: workspace } });
    assert.equal(result, null, reason);
    assert.equal(recorder.decodeWorkspace, null, 'ordinary decode must not use a previous attachment');
    assert.deepEqual(report, { status: 'not-used', usedSteps: 0, ordinarySteps: 1, reason });
  }
  assert.equal(attach({ decodeBuffers: untouched }, { recorder: null }).report.reason, 'command-batching-disabled');

  // One session: each reason is logged once, and the result counts both kinds of step.
  const stats = {};
  warnings.length = 0;
  for (const change of [{}, { lora: {} }, { lora: {} }, { debugProbes: [{}] }]) attach(change, { stats });
  assert.deepEqual(stats.preparedDecodeWorkspace, { status: 'partly-used', usedSteps: 1, ordinarySteps: 3, reason: 'debug-probes' });
  stats.preparedDecodeWorkspace = null; // the next generation
  attach({ lora: {} }, { stats });
  assert.equal(stats.preparedDecodeWorkspace.status, 'not-used');
  assert.deepEqual(warnings.map(line => line.match(/ordinary decode: ([\w-]+)/)?.[1]), ['lora', 'debug-probes']);

  // Not asked for: ordinary decode without a warning.
  warnings.length = 0;
  const off = attach({ decodeBuffers: untouched }, { enabled: false });
  assert.equal(off.result, null);
  assert.equal(off.report.status, 'off');
  assert.equal(warnings.length, 0);

  assert.throws(() => attach({}, { enabled: null }), /boolean usePreparedDecodeWorkspace/);
  const broken = { getWorkspace() { throw new Error('device lost'); } };
  assert.throws(() => attach({ decodeBuffers: broken }), /device lost/, 'an eligible step still fails on device errors');
} finally { console.warn = warn; }
console.log('prepared-moe-admission.test: ok');
