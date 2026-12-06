// Invoked by the guarded bench-inkling-rollback.js kernel-profile entry point.
import assert from 'node:assert/strict';
import { decodeQueryCapacity } from './inkling-decode-profile.js';
import { dispatchSummary, selectDispatches, traceKernelRequest } from './inkling-kernel-timestamps.js';

// Paired ordinary width-zero requests in reports/inkling-verification-20261206/verify-timing-0-64.jsonl.
const frozen = {
  short: ['38bb5edf9183062f4f4484b456447d643c1ef841f3fd6fe15579d1ed7ef7ee3c', 'a64280df83281cff3593f95f24fa6850d2d7f4b2430e999c5a1c78cda151cbfd'],
  '1000': ['dbc0e2825d3db47ab53628335a7e005693f24236530aa91bf3be3666af8eb4ad', '96116e0937cf23ef2d47b76f62c88458ea61c2954f11692b8ae567c809244277'],
};
const outputTokens = 32;

export function checkKernelCalls(calls, promptTokens, vocabSize) {
  const positions = [];
  for (let start = 0; start < promptTokens; start += 64) positions.push(['prefill', start, Math.min(64, promptTokens - start), null]);
  for (let step = 1; step < outputTokens; step++) positions.push(['decode', promptTokens + step - 1, 1, step]);
  assert.deepEqual(calls.map(c => [c.phase, c.startPos, c.rows, c.step]), positions, 'Changed prefill chunks or ordinary decode positions');
  for (const call of calls.filter(c => c.phase === 'prefill' ? c.startPos + c.rows === promptTokens : [2, 16, 31].includes(c.step))) {
    assert.equal(call.logitValues, vocabSize, 'Missing full-vocabulary logits for a sampled position');
    assert.match(call.logitsSha256, /^[a-f0-9]{64}$/);
  }
}

export async function runInklingKernelProfile(ctx) {
  const { device, pipeline, prefillChunk, runIndex } = ctx;
  assert.equal(prefillChunk, 64);
  assert([0, 1, 2].includes(runIndex));
  if (!device.features.has('timestamp-query')) {
    ctx.record({ type: 'kernel-profile-unavailable', runIndex, reason: 'device lacks timestamp-query' });
    throw new Error('Device lacks timestamp-query');
  }
  const queryCapacity = decodeQueryCapacity(device);
  const workloads = [['short', ctx.shortIds], ['1000', ctx.longIds]];
  if (runIndex % 2) workloads.reverse();
  for (const [workload, ids] of workloads) {
    const inputSha256 = ctx.hashJson(ids);
    assert.equal(inputSha256, frozen[workload][0], 'Changed frozen ordinary input');
    const observeScope = c => c.phase === 'prefill'
      ? c.startPos === 0 || c.startPos + c.rows === ids.length
      : [2, 16, 31].includes(c.step);
    const metadata = { runIndex, workload, promptTokens: ids.length, outputTokens, inputSha256, prefillChunk, width: 0, rollback: 'delta', queryCapacity };
    const request = async selected => {
      ctx.setMode('delta');
      pipeline.reset();
      ctx.checkHost();
      const before = ctx.watch();
      const result = await traceKernelRequest({ device, generator: pipeline.generator, observeScope, selected }, () =>
        pipeline.generateTokenIds('', { ...ctx.greedy, inputIds: ids, maxTokens: outputTokens, profile: false, repetitionPenalty: 1, speculation: null }));
      const watchGpuNs = Number(ctx.watch() - before);
      assert(Number.isSafeInteger(watchGpuNs) && watchGpuNs >= 0);
      ctx.checkHost();
      const { inputTokenIds, tokenIds, stats } = result.output;
      assert.deepEqual(inputTokenIds, ids);
      assert.equal(tokenIds.length, outputTokens);
      assert.equal(stats.loopRollbackMode, 'delta');
      assert.equal(stats.speculationAttempts ?? 0, 0);
      const tokensSha256 = ctx.hashJson(tokenIds);
      assert.equal(tokensSha256, frozen[workload][1], 'Changed frozen ordinary output');
      checkKernelCalls(result.calls, ids.length, pipeline.modelConfig.vocabSize);
      const scopes = Object.fromEntries(Object.entries(result.scopeRows).map(([name, rows]) => {
        const summary = dispatchSummary(rows);
        assert(summary.submitted > 0, 'No observed submitted dispatches in ' + name);
        return [name, { ...summary, unobservedCommandBuffersSubmittedInScope: result.unknownSubmissions[name] }];
      }));
      return { ...result, scopes, tokensSha256, watchGpuNs, overlap: watchGpuNs > 0 };
    };

    const control = await request([]);
    ctx.record({ type: 'kernel-profile-control', ...metadata, calls: control.calls, scopes: control.scopes,
      tokensSha256: control.tokensSha256, watchGpuNs: control.watchGpuNs, overlap: control.overlap });
    const selected = selectDispatches(control.scopeRows, queryCapacity, runIndex);
    assert(selected.length > 0, 'No submitted dispatch was eligible for bounded timestamp sampling');
    const sampled = await request(selected);
    assert.deepEqual(sampled.calls, control.calls, 'Position or logits mismatch');
    assert.deepEqual(sampled.scopes, control.scopes, 'Submitted dispatch identities, order or geometry changed');
    const samples = selected.map(({ scope, row }, i) => ({ scope, ...row, gpuMs: sampled.timings[i] }));
    const coverage = Object.fromEntries(Object.entries(sampled.scopes).map(([name, summary]) => {
      const measured = samples.filter(s => s.scope === name);
      return [name, { status: measured.length ? 'sampled' : 'unavailable', observedSubmitted: summary.submitted, eligibleRecorded: summary.recorded,
        observedRaw: summary.submitted - summary.recorded, eligibleRaw: summary.eligibleRaw,
        sampledRaw: measured.filter(s => s.recordedId === null).length, sampledRecorded: measured.filter(s => s.recordedId !== null).length,
        sampled: measured.length, observedUnsampled: summary.submitted - measured.length,
        unobservedCommandBuffersSubmittedInScope: summary.unobservedCommandBuffersSubmittedInScope,
        sumSampledGpuMs: measured.reduce((sum, row) => sum + row.gpuMs, 0) }];
    }));
    ctx.record({ type: 'kernel-profile-samples', ...metadata, calls: sampled.calls, coverage, samples,
      provenance: sampled.provenance, tokensSha256: sampled.tokensSha256, querySlots: 2 * samples.length,
      watchGpuNs: sampled.watchGpuNs, overlap: sampled.overlap, pass: true });
  }
}
