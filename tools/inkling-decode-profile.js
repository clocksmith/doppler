import assert from 'node:assert/strict';
import { CommandRecorder } from '../src/gpu/command-recorder.js';
import { getRuntimeConfig } from '../src/config/runtime.js';

const phaseCounters = ['singleTokenRecordMs', 'singleTokenSubmitWaitMs', 'singleTokenLogitsMs',
  'singleTokenReadbackWaitMs', 'singleTokenOrchestrationMs'];
const sampledSteps = [2, 16, 31];

// A timestamped pass needs two queries. A recorder fills as many query sets as it needs, up to this total.
export function decodeQueryCapacity() {
  return getRuntimeConfig().shared.debug.profiler.maxQueries;
}

// For a caller that creates one query set itself.
export function querySetCapacity(device) {
  const { maxQueries, defaultQueryLimit } = getRuntimeConfig().shared.debug.profiler;
  const limit = device.limits?.maxQuerySetSize;
  return Math.min(maxQueries, Number.isFinite(limit) && limit > 0 ? limit : defaultQueryLimit);
}

function snapshotCounters(stats) {
  return Object.fromEntries(phaseCounters.map(key => {
    const value = stats[key];
    assert(Number.isFinite(value) && value >= 0, `Unavailable ordinary decode counter: ${key}`);
    return [key, value];
  }));
}

function substitute(object, key, method) {
  const descriptor = Object.getOwnPropertyDescriptor(object, key);
  object[key] = method;
  return () => descriptor ? Object.defineProperty(object, key, descriptor) : delete object[key];
}

export async function profileDecodeRequest({ generator, timestampQueries, queryCapacity, reset, recordRetry,
  recorderPrototype = CommandRecorder.prototype }, run) {
  const decodeStep = generator._decodeStepToLogits;
  const submit = recorderPrototype.submitAndWait;
  const steps = [];
  let active = null, failure = null;
  // In a profiling recorder each recorded operation gets its own timestamped pass.
  // Count actual recorded ops, not coalesced ordinary compute passes.
  const restoreSubmit = substitute(recorderPrototype, 'submitAndWait', function (...args) {
    if (active && this.label === 'decode') active.opsByRecorder.push(this.getStats().opCount);
    return submit.apply(this, args);
  });
  const restoreDecode = substitute(generator, '_decodeStepToLogits', async function (ids, opts) {
    assert.equal(opts.profile, false, 'Request prefill must execute without GPU timestamps');
    const step = steps.length + 1;
    const previous = steps.at(-1);
    const requestTimestamps = Boolean(timestampQueries && !failure && sampledSteps.includes(step)
      && previous?.maxRequiredQueries > 0 && previous.maxRequiredQueries <= queryCapacity);
    active = { step, startPos: this._state.currentSeqLen, requestTimestamps, opsByRecorder: [] };
    const before = snapshotCounters(this._state.stats);
    const start = performance.now();
    try {
      const result = await decodeStep.call(this, ids, requestTimestamps ? { ...opts, profile: true } : opts);
      const wallMs = performance.now() - start;
      const after = snapshotCounters(this._state.stats);
      const hostPhasesMs = Object.fromEntries(phaseCounters.map(key => {
        assert(after[key] >= before[key], `Decode counter reset during step: ${key}`);
        return [key, after[key] - before[key]];
      }));
      assert(Number.isFinite(wallMs) && wallMs > 0);
      steps.push({ ...active, maxRequiredQueries: 2 * Math.max(0, ...active.opsByRecorder), wallMs, hostPhasesMs });
      return result;
    } catch (error) {
      // Complete profiling can still fail if a later step grows or the device cannot
      // allocate its queries. Retry the entire request from an empty sequence.
      if (requestTimestamps && /Timestamp query capacity did not cover every compute pass|Complete timestamp profiling is unavailable/.test(error.message)) {
        failure = { step, message: error.message, opsByRecorder: [...active.opsByRecorder], queryCapacity };
      }
      throw error;
    } finally { active = null; }
  });
  try {
    let output;
    try { output = await run(); }
    catch (error) {
      if (!failure) throw error;
      recordRetry(failure);
      await reset();
      steps.length = 0;
      output = await run();
    }
    return { ...output, diagnostic: { queryCapacity, sampledSteps, failedTimestampAttempt: failure, hostSteps: steps } };
  } finally { restoreDecode(); restoreSubmit(); }
}
