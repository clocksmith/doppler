import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import {
  GOAL5_COLD_SPAN_STEPS,
  GOAL5_NATIVE_LLAMACPP_SCHEMA,
  GOAL5_PARITY_TOLERANCE_RATIO,
  GOAL5_PHASE_BOUNDARIES,
  GOAL5_WARM_TIMING_BOUNDARY,
  assertPrecisionTrackEligible,
  computeExactMedianOrderStatCi95,
  computePairedLogRatioStudentTCi95,
  evaluateGoal5NativeLlamaCpp,
  evaluatePrecisionTrackEligibility,
  studentTCritical95,
  validateColdSpanRecord,
  validateDeclaredCellMetadata,
} from '../../benchmarks/runners/goal5-native-llamacpp-contract.js';
import {
  SYMMETRIC_COLD_SPAN_LABEL,
  buildDopplerCliArgs,
  buildDopplerCliConfig,
  buildLlamaServerArgs,
  createLlamaServerClient,
  createSubprocessDopplerRunner,
  detectDopplerFallbackAdapter,
  detectDopplerGpuEvidence,
  extractDopplerPromptTokenIdsFromCliResult,
  extractDopplerSampleFromCliResult,
  hashFileSha256,
  parseLlamaServerGpuEvidence,
  runGoal5NativeComparison,
  runPreflightChecks,
} from '../../tools/compare-native-llamacpp.js';
import {
  WORKER_PROTOCOL_PREFIX,
  auditLogitsFloat32Array,
  formatWorkerProtocolLine,
  formatWorkerRunResult,
  parseWorkerProtocolLine,
} from '../../tools/doppler-resident-worker.js';
import { buildRequest } from '../../src/cli/doppler-cli.js';
import { applyRuntimeInputs } from '../../src/tooling/command-runtime-execution.js';
import {
  getRuntimeConfig,
  resetRuntimeConfig,
  setRuntimeConfig,
} from '../../src/config/runtime.js';

const execFileAsync = promisify(execFile);

let fixtureDopplerManifestSha = 'a'.repeat(64);

function makeCell(ggufSha, overrides = {}) {
  const base = {
    host: 'unit-test-host',
    modelId: 'synthetic-small-model',
    surface: 'node-webgpu',
    precisionTrack: 'practical-quantized',
    doppler: {
      artifactId: 'synthetic-small-model-rdrr-q4k',
      artifactSha256: fixtureDopplerManifestSha,
      storedFormat: 'rdrr-q4k',
      storedBytes: 1024,
      bitsPerWeight: 4.5,
      materializedAcceleratorPrecision: 'q4k',
      expandsOnAccelerator: false,
    },
    llamacpp: {
      artifactId: 'synthetic-small-model-gguf-q4_k_m',
      artifactSha256: ggufSha,
      storedFormat: 'gguf-q4_k_m',
      storedBytes: 1024,
      bitsPerWeight: 4.8,
      materializedAcceleratorPrecision: 'q4_k_m',
      expandsOnAccelerator: false,
    },
  };
  return {
    ...base,
    ...overrides,
    doppler: { ...base.doppler, ...(overrides.doppler ?? {}) },
    llamacpp: { ...base.llamacpp, ...(overrides.llamacpp ?? {}) },
  };
}

// Synthetic inputs for exercising the evaluator, never a physical measurement.
function attachSyntheticCall(arm, engine, callId, clockId = 'synthetic-monotonic') {
  const start = arm.coldSpan?.timestampsMs.ready ?? arm.warmSpan?.requestStartMs;
  const event = (startMs, endMs) => ({
    callId, engine, clockId, source: 'harness', startMs, endMs,
  });
  arm.callId = callId;
  arm.clockId = clockId;
  arm.phaseEvents = {
    firstToken: event(start, start + arm.firstTokenMs),
    prefill: event(start, start + arm.prefillMs),
    decode: event(start + arm.prefillMs, start + arm.endToEndMs),
  };
  arm.requestTelemetry = {
    callId, engine, source: 'timed-request', backend: 'metal',
    gpuVerified: true, cpuFallback: false,
    logitFinitenessVerified: true, nanLogitCount: 0, infLogitCount: 0,
    stepsAudited: arm.generatedTokenCount,
  };
}

function makeSyntheticPair(pairIndex, dopplerE2eMs, llamacppE2eMs, overrides = {}) {
  const order = pairIndex % 2 === 0 ? 'AB' : 'BA';
  const phase = overrides.phase ?? 'warm';
  const promptTokenIds = overrides.promptTokenIds ?? [101, 202, 303, 404];
  const requestedMaxTokens = overrides.requestedMaxTokens ?? 8;
  const generatedTokenIds = overrides.generatedTokenIds ?? [11, 12, 13, 14, 15, 16, 17, 18];
  const phaseBoundaries = {
    firstTokenBoundary: GOAL5_PHASE_BOUNDARIES.firstToken,
    prefillBoundary: GOAL5_PHASE_BOUNDARIES.prefill,
    decodeBoundary: GOAL5_PHASE_BOUNDARIES.decode,
  };
  const dopplerBase = {
    ...phaseBoundaries,
    promptTokenIds,
    generatedTokenIds,
    generatedTokenCount: generatedTokenIds.length,
    modelLoadMs: phase === 'cold' ? 120 : null,
    ...(phase === 'cold' ? {
      workerPid: 5000 + pairIndex,
      harnessPid: 5000 + pairIndex,
      loadCount: 1,
      coldSpan: {
        steps: [...GOAL5_COLD_SPAN_STEPS],
        timestampsMs: {
          'process-start': 0,
          'model-load': 5,
          ready: 120,
          'first-request': 120 + dopplerE2eMs,
        },
      },
    } : {
      timingBoundary: GOAL5_WARM_TIMING_BOUNDARY,
      warmSpan: { requestStartMs: 0, responseCompleteMs: dopplerE2eMs },
      workerPid: 4242,
      harnessPid: 4242,
      loadCount: 1,
    }),
    firstTokenMs: dopplerE2eMs * 0.25,
    prefillMs: dopplerE2eMs * 0.2,
    prefillTokensPerSec: (promptTokenIds.length / (dopplerE2eMs * 0.2)) * 1000,
    decodeMs: dopplerE2eMs * 0.8,
    decodeTokensPerSec: (generatedTokenIds.length / (dopplerE2eMs * 0.8)) * 1000,
    endToEndMs: dopplerE2eMs,
    earlyEos: false,
    nanLogitCount: 0,
    infLogitCount: 0,
    logitFinitenessVerified: true,
    gpuVerified: true,
    cpuFallback: false,
    qualityPass: true,
    qualityMissReason: null,
  };
  const llamaBase = {
    ...phaseBoundaries,
    promptTokenIds,
    generatedTokenIds,
    generatedTokenCount: generatedTokenIds.length,
    modelLoadMs: phase === 'cold' ? 100 : null,
    ...(phase === 'cold' ? {
      coldSpan: {
        steps: [...GOAL5_COLD_SPAN_STEPS],
        timestampsMs: {
          'process-start': 0,
          'model-load': 5,
          ready: 100,
          'first-request': 100 + llamacppE2eMs,
        },
      },
    } : {
      timingBoundary: GOAL5_WARM_TIMING_BOUNDARY,
      warmSpan: { requestStartMs: 0, responseCompleteMs: llamacppE2eMs },
    }),
    firstTokenMs: llamacppE2eMs * 0.25,
    prefillMs: llamacppE2eMs * 0.2,
    prefillTokensPerSec: (promptTokenIds.length / (llamacppE2eMs * 0.2)) * 1000,
    decodeMs: llamacppE2eMs * 0.8,
    decodeTokensPerSec: (generatedTokenIds.length / (llamacppE2eMs * 0.8)) * 1000,
    endToEndMs: llamacppE2eMs,
    earlyEos: false,
    nanLogitCount: 0,
    infLogitCount: 0,
    logitFinitenessVerified: true,
    gpuVerified: true,
    cpuFallback: false,
    qualityPass: true,
    qualityMissReason: null,
  };
  attachSyntheticCall(dopplerBase, 'doppler', `doppler-${phase}-${pairIndex}`);
  attachSyntheticCall(llamaBase, 'llamacpp', `llamacpp-${phase}-${pairIndex}`);
  return {
    phase,
    pairIndex,
    order,
    promptTokenIds,
    requestedMaxTokens,
    doppler: { ...dopplerBase, ...(overrides.doppler ?? {}) },
    llamacpp: { ...llamaBase, ...(overrides.llamacpp ?? {}) },
  };
}

async function syntheticClientReply(engine, request) {
  const { phase, pairIndex, callId, clockId, requestStartMs } = request;
  await new Promise((resolve) => setImmediate(resolve));
  const end = performance.now();
  const elapsed = end - requestStartMs;
  const arm = makeSyntheticPair(pairIndex, elapsed, elapsed, { phase })[engine];
  if (phase === 'cold') {
    arm.coldSpan.timestampsMs = { 'process-start': 0, 'model-load': 0, ready: requestStartMs, 'first-request': end };
  } else {
    arm.warmSpan = { requestStartMs, responseCompleteMs: end };
  }
  attachSyntheticCall(arm, engine, callId, clockId);
  return arm;
}

function makeSyntheticColdPairs() {
  return Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, { phase: 'cold' }));
}

function makeQualifiedSyntheticUnitFixture(ggufSha, overrides = {}) {
  const warmPairs = overrides.warmPairs ?? [];
  return {
    evidenceMode: 'physical',
    cell: makeCell(ggufSha),
    provenance: {
      serverManagedByHarness: true,
      dopplerWorkerManagedByHarness: true,
      ggufSha256Verified: true,
      dopplerSha256Verified: true,
    },
    executionResidency: {
      dopplerWarmResident: true,
      llamacppColdFreshProcessPerPair: true,
      dopplerColdFreshProcessPerPair: true,
      coldBoundariesMatched: true,
      coldBoundaries: {
        dopplerSpan: SYMMETRIC_COLD_SPAN_LABEL,
        llamacppSpan: SYMMETRIC_COLD_SPAN_LABEL,
      },
      harnessWarmResidency: {
        observedPids: [4242],
        harnessSpawnCount: 1,
        harnessInitCount: 1,
        allProcessAliveDuringWarm: true,
        workerPidMatchesHarnessPid: true,
      },
    },
    ...overrides,
    sharedContract: {
      maxTokens: 8,
      coldPairs: overrides.coldPairs?.length ?? 0,
      warmupPairs: 0,
      warmPairs: warmPairs.length,
      ...(overrides.sharedContract ?? { expectedTokenIds: [11, 12, 13, 14, 15, 16, 17, 18] }),
    },
  };
}

function makeSameTokenFixture(ggufSha) {
  let now = 0;
  function client(engine) {
    let sequence = 0;
    return (arm) => {
      if (arm.coldSpan) {
        for (const step of GOAL5_COLD_SPAN_STEPS) arm.coldSpan.timestampsMs[step] += now;
        now = arm.coldSpan.timestampsMs['first-request'];
      } else {
        arm.warmSpan = { requestStartMs: now, responseCompleteMs: now + arm.endToEndMs };
        now = arm.warmSpan.responseCompleteMs;
      }
      attachSyntheticCall(arm, engine, `${engine}-${sequence++}`);
    };
  }
  const clients = { doppler: client('doppler'), llamacpp: client('llamacpp') };
  const input = makeQualifiedSyntheticUnitFixture(ggufSha, {
    coldPairs: makeSyntheticColdPairs(),
    warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    gpuEvidence: { doppler: { verified: true }, llamacpp: { verified: true } },
    claimGatesPassed: true,
  });
  for (const pair of [...input.coldPairs, ...input.warmPairs]) {
    const order = pair.order === 'AB' ? ['doppler', 'llamacpp'] : ['llamacpp', 'doppler'];
    for (const engine of order) clients[engine](pair[engine]);
  }
  return input;
}

async function allocateEphemeralPort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close((closeErr) => (closeErr ? reject(closeErr) : resolve(port)));
    });
  });
}

async function startMockLlamaServer(behavior) {
  const events = [];
  const server = http.createServer(async (req, res) => {
    if (req.method === 'GET' && req.url === '/health') {
      events.push({ type: 'health' });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }

    let rawBody = '';
    for await (const chunk of req) rawBody += chunk;
    const body = rawBody ? JSON.parse(rawBody) : {};

    if (req.method === 'POST' && req.url === '/tokenize') {
      events.push({ type: 'tokenize', content: body.content });
      const tokens = typeof behavior.tokenize === 'function'
        ? behavior.tokenize(body)
        : [101, 202, 303, 404];
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ tokens }));
      return;
    }

    if (req.method === 'POST' && req.url === '/completion') {
      const callIndex = events.filter((e) => e.type === 'completion').length;
      events.push({ type: 'completion', callIndex, body });
      const spec = typeof behavior.complete === 'function'
        ? behavior.complete(callIndex, body)
        : {
            tokens: Array.from({ length: body.n_predict }, (_, i) => 10 + i),
            endToEndMs: 100,
            firstTokenMs: 20,
            promptMs: 18,
            predictedMs: 82,
          };

      res.writeHead(200, { 'content-type': 'text/event-stream' });
      const firstChunkTokens = spec.tokens.slice(0, 1);
      const remainingTokens = spec.tokens.slice(1);
      if (firstChunkTokens.length > 0) {
        res.write(`data: ${JSON.stringify({ content: 'tok0', tokens: firstChunkTokens, stop: false })}\n\n`);
      }
      behavior.beforeTerminal?.(callIndex);
      const terminalPayload = {
        content: remainingTokens.map((_, i) => ` tok${i + 1}`).join(''),
        tokens: remainingTokens,
        stop: true,
        stop_type: spec.stopType ?? (spec.tokens.length < body.n_predict ? 'eos' : 'limit'),
        truncated: spec.truncated === true,
        tokens_cached: 0,
        tokens_evaluated: Array.isArray(body.prompt) ? body.prompt.length : 0,
        model_load_ms: spec.modelLoadMs ?? null,
        nan_logit_count: spec.nanLogitCount ?? 0,
        inf_logit_count: spec.infLogitCount ?? 0,
        cpu_fallback: spec.cpuFallback === true,
        backend: spec.backend ?? 'metal',
        quality_pass: spec.qualityPass !== false,
        quality_miss_reason: spec.qualityMissReason ?? null,
        timings: {
          prompt_ms: spec.promptMs ?? 20,
          prompt_per_second: ((body.prompt?.length ?? 4) / (spec.promptMs ?? 20)) * 1000,
          predicted_ms: spec.predictedMs ?? 80,
          predicted_per_second: (spec.tokens.length / (spec.predictedMs ?? 80)) * 1000,
          first_token_ms: spec.firstTokenMs ?? 22,
          end_to_end_ms: spec.endToEndMs ?? 100,
        },
      };
      res.write(`data: ${JSON.stringify(terminalPayload)}\n\n`);
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }

    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  const baseUrl = `http://127.0.0.1:${address.port}`;
  return {
    baseUrl,
    events,
    async close() {
      await new Promise((resolve) => server.close(resolve));
    },
  };
}

const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-goal5-test-'));

try {
  // Prepare realistic local fixture files (tiny GGUF, manifest + shard, fake executable).
  const ggufPath = path.join(tempRoot, 'synthetic.gguf');
  await fs.writeFile(ggufPath, Buffer.from('GGUF_SYNTHETIC_UNIT_FIXTURE_0001'));
  const ggufSha = await hashFileSha256(ggufPath);

  const dopplerModelDir = path.join(tempRoot, 'doppler-model');
  await fs.mkdir(dopplerModelDir, { recursive: true });
  await fs.writeFile(path.join(dopplerModelDir, 'shard_00000.bin'), Buffer.from('SHARD0'));
  await fs.writeFile(
    path.join(dopplerModelDir, 'manifest.json'),
    JSON.stringify({ modelId: 'synthetic-small-model', shards: [{ filename: 'shard_00000.bin' }] })
  );
  fixtureDopplerManifestSha = await hashFileSha256(path.join(dopplerModelDir, 'manifest.json'));

  const fakeLlamaServerBin = path.join(tempRoot, 'llama-server');
  await fs.writeFile(fakeLlamaServerBin, '#!/bin/sh\nexit 0\n', { mode: 0o755 });

  // -------------------------------------------------------------------------
  // 1. Metadata validation fail-closed & server argument protocol
  // -------------------------------------------------------------------------
  {
    assert.throws(() => validateDeclaredCellMetadata({}), /cell\.host/);
    assert.throws(
      () => validateDeclaredCellMetadata({ ...makeCell(ggufSha), surface: 'browser-webgpu' }),
      /cell\.surface/
    );
    assert.throws(
      () => validateDeclaredCellMetadata({ ...makeCell(ggufSha), precisionTrack: 'unknown' }),
      /cell\.precisionTrack/
    );
    const missingExpands = makeCell(ggufSha);
    delete missingExpands.doppler.expandsOnAccelerator;
    assert.throws(() => validateDeclaredCellMetadata(missingExpands), /expandsOnAccelerator/);

    const serverArgs = buildLlamaServerArgs({
      ggufPath,
      port: 18080,
      ctxSize: 512,
    });
    assert.ok(serverArgs.includes('--n-gpu-layers') && serverArgs.includes('99'));
    assert.ok(serverArgs.includes('--parallel') && serverArgs.includes('1'));
    assert.ok(serverArgs.includes('--cache-type-k') && serverArgs.includes('f16'));
    assert.ok(serverArgs.includes('--cache-type-v') && serverArgs.includes('f16'));
  }

  // -------------------------------------------------------------------------
  // 2. Exact statistical functions (order-statistic CI n<6 vs n>=6 + log-ratio t CI)
  // -------------------------------------------------------------------------
  {
    const ci5 = computeExactMedianOrderStatCi95([0.81, 0.82, 0.83, 0.84, 0.85]);
    assert.equal(ci5.sufficientSamples, false);
    assert.equal(ci5.ciLower, null);
    assert.equal(ci5.ciUpper, null);

    const ci6 = computeExactMedianOrderStatCi95([0.80, 0.82, 0.84, 0.86, 0.88, 0.90]);
    assert.equal(ci6.sufficientSamples, true);
    assert.equal(ci6.lowerIndex, 0);
    assert.equal(ci6.upperIndex, 5);
    assert.equal(ci6.ciLower, 0.80);
    assert.equal(ci6.ciUpper, 0.90);
    assert.ok(Math.abs(ci6.exactCoverage - 0.96875) < 1e-12);

    const tCi = computePairedLogRatioStudentTCi95([0.80, 0.82, 0.84, 0.86, 0.88, 0.90]);
    assert.equal(tCi.method, 'paired-log-ratio-student-t-ci95');
    assert.equal(tCi.df, 5);
    assert.ok(tCi.ciLower < tCi.geometricMeanRatio && tCi.geometricMeanRatio < tCi.ciUpper);

    // df > 30 Cornish-Fisher approximation must stay strictly above z=1.96 (df=40 exact ~2.021075)
    const t40 = studentTCritical95(40);
    assert.ok(Math.abs(t40 - 2.021075) < 1e-4, `expected studentTCritical95(40) ~= 2.021075, got ${t40}`);
    assert.ok(t40 > 2.02);
  }

  // -------------------------------------------------------------------------
  // 3. Synthetic pure-unit fixture exercising physical claim-gate pass branch
  //    (strict-threshold-met: R < 1.00, ciUpper < 1.00, n >= 6, quality + provenance pass)
  // -------------------------------------------------------------------------
  {
    const syntheticUnitTestFixture = makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: makeSyntheticColdPairs(),
      warmPairs: [
        makeSyntheticPair(0, 82, 100),
        makeSyntheticPair(1, 84, 100),
        makeSyntheticPair(2, 86, 100),
        makeSyntheticPair(3, 88, 100),
        makeSyntheticPair(4, 90, 100),
        makeSyntheticPair(5, 92, 100),
      ],
    });
    const result = evaluateGoal5NativeLlamaCpp(syntheticUnitTestFixture);
    assert.equal(result.schema, GOAL5_NATIVE_LLAMACPP_SCHEMA);
    assert.equal(result.evidenceMode, 'physical');
    assert.equal(result.claimGatePassed, true);
    assert.equal(result.claimable, true);
    assert.equal(result.claimGates.elapsedEvidenceEligible, true);
    assert.equal(result.claimGates.fullReportEligible, true);
    for (const phase of [result.phases.cold, result.phases.warm]) {
      for (const key of ['firstTokenMs', 'prefillMs', 'decodeMs', 'prefillTokensPerSec', 'decodeTokensPerSec']) {
        const metric = phase.metrics[key];
        assert.equal(metric.diagnosticOnly, false);
        assert.equal(metric.pairedDiff.n, 6);
        assert.equal(metric.pairedRatio.n, 6);
        assert.equal(metric.pairedRatio.medianOrderStatCi95.sufficientSamples, true);
      }
    }
    assert.equal(result.verdict.status, 'strict-threshold-met');
    assert.equal(result.verdict.thresholdBucket, 'strict-threshold-met');
    assert.equal(result.verdict.belowUnityCiUpper, true);
    assert.equal(result.verdict.withinTolerance, true);
    assert.ok(Math.abs(result.verdict.R - 0.87) < 1e-12);
    assert.equal(result.verdict.ciUpper, 0.92);
    assert.ok(Math.abs(result.verdict.displayRateRatio - (1 / 0.87)) < 1e-12);
    assert.match(result.phases.warm.decisionStatistic.displayRateRatioNote, /Display-only/);
    const ds = result.phases.warm.decisionStatistic;
    assert.equal(ds.ci95.ciLower, 0.82);
    assert.equal(ds.ci95.ciUpper, 0.92);
    assert.ok(ds.logRatioStudentT95.ciLower < ds.logRatioStudentT95.geometricMeanRatio);
    assert.ok(ds.logRatioStudentT95.geometricMeanRatio < ds.logRatioStudentT95.ciUpper);
    assert.ok(Math.abs(ds.displayRateRatio - (1 / ds.R)) < 1e-12);

    // Cold spans include process start through completion of the first request.
    assert.equal(result.phases.cold.decisionStatistic.metric, 'coldTotalMs');
    assert.ok(Math.abs(result.phases.cold.decisionStatistic.R - (205 / 200)) < 1e-12);
  }

  // Exercise the gate with synthetic records only. Both clients serve the same
  // tokens repeatedly, so neither the worker PID nor the token IDs identify a call.
  {
    const input = makeSameTokenFixture(ggufSha);
    const ids = new Set();
    for (const pair of [...input.coldPairs, ...input.warmPairs]) {
      for (const arm of [pair.doppler, pair.llamacpp]) {
        ids.add(arm.callId);
        for (const [name, event] of Object.entries(arm.phaseEvents)) {
          assert.equal(event.endMs - event.startMs, arm[`${name}Ms`]);
        }
      }
    }
    assert.equal(ids.size, 24);
    const [first, second] = input.warmPairs;
    assert.equal(first.doppler.workerPid, second.doppler.workerPid);
    assert.deepEqual(first.doppler.generatedTokenIds, second.doppler.generatedTokenIds);
    assert.deepEqual(first.doppler.promptTokenIds, second.doppler.promptTokenIds);
    assert.equal(first.doppler.firstTokenMs, second.doppler.firstTokenMs);
    assert.ok(first.doppler.warmSpan.responseCompleteMs < second.doppler.warmSpan.requestStartMs);
    const clean = evaluateGoal5NativeLlamaCpp(input);
    assert.equal(clean.claimGates.fullReportEligible, true);
    assert.equal(clean.claimGates.requestTelemetryVerified, true);
    assert.equal(clean.phases.warm.metrics.firstTokenMs.pairedRatio.n, 6);
    const mock = evaluateGoal5NativeLlamaCpp({ ...input, evidenceMode: 'mock' });
    assert.equal(mock.claimGates.phaseTimingsMatched, true);
    assert.equal(mock.claimable, false);

    function substitute(engine, mutate) {
      const copy = structuredClone(input);
      mutate(copy.warmPairs[0][engine], copy.warmPairs[1][engine]);
      const original = structuredClone(copy.warmPairs);
      const result = evaluateGoal5NativeLlamaCpp(copy);
      assert.deepEqual(result.rawSamples.warm, original);
      assert.deepEqual(result.phases.warm.decisionStatistic, clean.phases.warm.decisionStatistic);
      assert.equal(result.phases.cold.metrics.firstTokenMs.pairedRatio.n, 6);
      assert.equal(result.claimGates.fullReportEligible, false);
      assert.equal(result.claimable, false);
      return result;
    }

    for (const engine of ['doppler', 'llamacpp']) {
      for (const reciprocal of [false, true]) {
        const affected = reciprocal ? [0, 1] : [1];
        const eventSwap = substitute(engine, (a, b) => {
          const saved = b.phaseEvents.firstToken;
          b.phaseEvents.firstToken = a.phaseEvents.firstToken;
          if (reciprocal) a.phaseEvents.firstToken = saved;
        });
        const { metrics } = eventSwap.phases.warm;
        assert.equal(eventSwap.claimGates.elapsedEvidenceEligible, true);
        assert.ok(eventSwap.claimGates.failures.includes('phase-timing-unmatched'));
        assert.deepEqual(metrics.firstTokenMs.unmatchedPairIndices, affected);
        assert.equal(metrics.firstTokenMs.diagnosticOnly, true);
        assert.equal(metrics.firstTokenMs.pairedRatio.n, 6 - affected.length);
        assert.equal(metrics.firstTokenMs.pairedDiff.n, 6 - affected.length);
        assert.equal(metrics.firstTokenMs.pairedRatio.medianOrderStatCi95.ciUpper, null);
        assert.equal(metrics.prefillMs.pairedRatio.n, 6);
        assert.equal(metrics.decodeMs.pairedRatio.n, 6);

        const telemetrySwap = substitute(engine, (a, b) => {
          const saved = b.requestTelemetry;
          b.requestTelemetry = a.requestTelemetry;
          if (reciprocal) a.requestTelemetry = saved;
        });
        assert.equal(telemetrySwap.claimGates.elapsedEvidenceEligible, false);
        assert.equal(telemetrySwap.claimGates.phaseTimingsMatched, true);
        assert.ok(telemetrySwap.claimGates.failures.includes('request-telemetry-unverified'));
        const failures = telemetrySwap.phases.warm.telemetry.unverifiedCalls;
        assert.deepEqual(failures.map((f) => f.pairIndex), affected);
        assert.ok(failures.every((f) => f.engine === engine && f.reason.includes('call identity')));
      }
    }

    // Isolate identity from timestamp range, duration, clock and source checks.
    for (const mutate of [
      (a, b) => { b.phaseEvents.firstToken.callId = a.callId; },
      (a, b) => { b.phaseEvents.decode.clockId = 'other'; },
      (a, b) => { b.phaseEvents.prefill.endMs += 1; },
      (a, b) => { b.phaseEvents.firstToken.source = 'engine-internal'; },
      (a, b) => { delete b.phaseEvents; },
    ]) {
      assert.equal(substitute('doppler', mutate).claimGates.elapsedEvidenceEligible, true);
    }
    for (const mutate of [
      (a, b) => { b.requestTelemetry.source = 'post-timed-separate-pass'; },
      (a, b) => { b.logitAuditMode = 'post-timed-separate-pass'; },
      (a, b) => { b.requestTelemetry.stepsAudited -= 1; },
      (a, b) => { delete b.requestTelemetry.cpuFallback; },
      (a, b) => { delete b.requestTelemetry; },
      (a, b) => {
        b.callId = a.callId;
        b.requestTelemetry.callId = a.callId;
        for (const event of Object.values(b.phaseEvents)) event.callId = a.callId;
      },
    ]) {
      assert.equal(substitute('doppler', mutate).claimGates.elapsedEvidenceEligible, false);
    }
  }

  // Change one condition at a time while keeping all other gates satisfied.
  {
    const fixture = () => makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 65, 100, { phase: 'cold' })),
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    });
    const reject = (edit, failure) => {
      const input = fixture();
      edit(input);
      const result = evaluateGoal5NativeLlamaCpp(input);
      assert.equal(result.claimGatePassed, false);
      assert.equal(result.claimable, false);
      assert.equal(result.verdict.qualifiesForDeclaredTrack, false);
      assert.ok(result.claimGates.failures.includes(failure), result.claimGates.failures.join(', '));
      return result;
    };

    // Vary only the completed cold span. Both clocks have nonzero origins.
    for (const elapsed of [185, 300]) {
      const input = fixture();
      for (const { doppler, llamacpp } of input.coldPairs) {
        doppler.coldSpan.timestampsMs = {
          'process-start': 40, 'model-load': 45, ready: 160, 'first-request': 40 + elapsed,
        };
        llamacpp.coldSpan.timestampsMs = {
          'process-start': 10, 'model-load': 15, ready: 110, 'first-request': 210,
        };
        attachSyntheticCall(doppler, 'doppler', doppler.callId);
        attachSyntheticCall(llamacpp, 'llamacpp', llamacpp.callId);
      }
      const result = evaluateGoal5NativeLlamaCpp(input);
      assert.equal(result.claimable, true);
      const { decisionStatistic, metrics } = result.phases.cold;
      assert.equal(decisionStatistic.R, elapsed / 200);
      assert.equal(metrics.coldTotalMs.pairedRatio.median, elapsed / 200);
      assert.equal(metrics.coldTotalMs.doppler.median, elapsed);
      assert.equal(metrics.modelLoadMs.doppler.median, 120);
      assert.equal(metrics.endToEndMs.doppler.median, 65);
      assert.equal(metrics.endToEndMs.pairedRatio.n, 0);
    }
    const invalidCold = reject(({ coldPairs }) => {
      const times = coldPairs[0].llamacpp.coldSpan.timestampsMs;
      times['first-request'] = times.ready;
    }, 'cold-boundary-unmatched');
    assert.equal(invalidCold.phases.cold.decisionStatistic.n, 5);

    const noCold = reject((input) => {
      input.coldPairs = [];
      input.sharedContract.coldPairs = 0;
    }, 'cold-phase-missing');
    assert.equal(noCold.claimGates.elapsedEvidenceEligible, false);
    assert.equal(noCold.claimGates.coldBoundariesMatched, false);
    assert.equal(noCold.claimGates.sufficientPairedSamples, false);
    assert.equal(noCold.phases.warm.decisionStatistic.n, 6);
    const oneCold = reject((input) => {
      input.coldPairs.length = 1;
      input.sharedContract.coldPairs = 1;
    }, 'paired-phase-ci-missing');
    assert.equal(oneCold.claimGates.elapsedEvidenceEligible, true);
    assert.equal(oneCold.claimGates.fullReportEligible, false);
    for (const phase of ['cold', 'warm']) {
      for (const engine of ['doppler', 'llamacpp']) {
        reject((input) => {
          delete input[`${phase}Pairs`][1][engine].promptTokenIds;
        }, 'prompt-token-mismatch');
        for (const key of ['gpuVerified', 'cpuFallback', 'logitFinitenessVerified', 'nanLogitCount', 'infLogitCount']) {
          const gpu = key === 'gpuVerified' || key === 'cpuFallback';
          const incomplete = reject((input) => {
            input.gpuEvidence = { doppler: { verified: true }, llamacpp: { verified: true } };
            input.claimGatesPassed = true;
            delete input[`${phase}Pairs`][1][engine][key];
          }, gpu ? 'gpu-evidence-missing' : 'numeric-telemetry-unverified');
          assert.equal(incomplete.claimGates.elapsedEvidenceEligible, false);
          if (gpu) assert.equal(incomplete.gpuProvenance[`${engine}Verified`], false);
        }
      }
      for (const timing of ['firstToken', 'prefill', 'decode']) {
        const key = `${timing}Ms`;
        const boundary = `${timing}Boundary`;
        const result = reject((input) => {
          const pairs = input[`${phase}Pairs`];
          delete pairs[0].doppler[boundary];
          pairs[1].llamacpp[boundary] = 'engine-internal';
          pairs[2].llamacpp[boundary] = pairs[2].doppler[boundary] = 'unrecognized';
          delete pairs[3].doppler[key];
          pairs[4].llamacpp[key] = 0;
        }, 'phase-timing-unmatched');
        assert.equal(result.claimGates.elapsedEvidenceEligible, true);
        assert.equal(result.claimGates.fullReportEligible, false);
        assert.equal(result.phases[phase].decisionStatistic.n, 6);
        const metrics = result.phases[phase].metrics;
        for (const metric of [metrics[key], metrics[`${timing}TokensPerSec`]].filter(Boolean)) {
          assert.equal(metric.diagnosticOnly, true);
          assert.deepEqual(metric.unmatchedPairIndices, [0, 1, 2, 3, 4]);
          assert.equal(metric.pairedDiff.n, 1);
          assert.equal(metric.pairedRatio.n, 1);
          assert.equal(metric.pairedRatio.medianOrderStatCi95.ciLower, null);
          assert.ok(metric.doppler.median > 0);
        }
      }
    }

    reject((input) => { input.coldPairs.pop(); }, 'pair-count-mismatch');
    reject((input) => { delete input.coldPairs; }, 'pair-count-mismatch');
    reject((input) => { delete input.warmPairs; }, 'pair-count-mismatch');
    reject((input) => { delete input.sharedContract.coldPairs; }, 'pair-count-mismatch');
    reject((input) => { input.sharedContract.warmPairs = 0; }, 'pair-count-mismatch');
    reject((input) => { input.sharedContract.warmupPairs = 1; }, 'pair-count-mismatch');
    reject((input) => {
      input.sharedContract.warmupPairs = 1;
      input.warmupPairs = [makeSyntheticPair(0, 85, 100, { phase: 'warmup', doppler: { earlyEos: true } })];
    }, 'incomplete-warmup');
    reject(({ warmPairs }) => { warmPairs[1] = null; }, 'incomplete-pair-schedule');
    reject(({ coldPairs }) => { delete coldPairs[3].llamacpp; }, 'incomplete-pair-schedule');
    reject(({ warmPairs }) => { warmPairs[3] = warmPairs[1]; }, 'incomplete-pair-schedule');
    reject(({ warmPairs }) => {
      warmPairs.push(makeSyntheticPair(6, 0, 100));
    }, 'pair-count-mismatch');

    for (const [d, l] of [
      [undefined, undefined],
      ['unknown', 'unknown'],
      ['engine-internal-prefill-plus-decode', 'engine-internal-prefill-plus-decode'],
      [GOAL5_WARM_TIMING_BOUNDARY, 'client-http-sse-wall-time'],
      ['engine-internal-prefill-plus-decode', 'llamacpp-reported-end-to-end'],
    ]) {
      const result = reject(({ warmPairs }) => {
        for (const pair of warmPairs) {
          pair.doppler.timingBoundary = d;
          pair.llamacpp.timingBoundary = l;
        }
      }, 'warm-boundary-unmatched');
      assert.equal(result.verdict.decisionPhase, 'warm');
      assert.equal(result.verdict.R, null);
      assert.equal(result.phases.warm.metrics.endToEndMs.pairedRatio.n, 0);
      assert.equal(result.phases.warm.metrics.endToEndMs.pairedDiff.n, 0);
      assert.equal(result.phases.warm.metrics.endToEndMs.doppler.median, 85);
    }
    reject(({ warmPairs }) => { delete warmPairs[1].doppler.warmSpan; }, 'warm-boundary-unmatched');
    reject(({ warmPairs }) => { warmPairs[1].llamacpp.endToEndMs = 20; }, 'warm-boundary-unmatched');

    reject(({ sharedContract }) => { sharedContract.maxTokens = 16; }, 'token-count-mismatch');
    reject(({ sharedContract, coldPairs, warmPairs }) => {
      sharedContract.maxTokens = 16;
      sharedContract.expectedTokenIds = [11, 12];
      for (const pair of [...coldPairs, ...warmPairs]) {
        pair.requestedMaxTokens = 2;
        for (const sample of [pair.doppler, pair.llamacpp]) {
          sample.generatedTokenCount = 2;
          sample.generatedTokenIds = [11, 12];
        }
      }
    }, 'token-count-mismatch');
    reject(({ warmPairs }) => { delete warmPairs[0].requestedMaxTokens; }, 'token-count-mismatch');
    reject(({ warmPairs }) => { warmPairs[0].doppler.generatedTokenCount = 7; }, 'token-count-mismatch');
    reject(({ coldPairs }) => { coldPairs[0].llamacpp.truncated = true; }, 'token-count-mismatch');
    reject(({ warmPairs }) => { warmPairs[1].doppler.earlyEos = true; }, 'early-eos');
    reject(({ coldPairs }) => { coldPairs[2].llamacpp.stopType = 'eos'; }, 'early-eos');
    reject(({ warmPairs }) => { warmPairs[0].doppler.generatedTokenIds = [11]; }, 'early-eos');
    for (const engine of ['doppler', 'llamacpp']) {
      const missing = reject(({ warmPairs }) => {
        delete warmPairs[1][engine].generatedTokenIds;
      }, 'quality-evidence-missing');
      assert.deepEqual(missing.quality.missingEvidenceEngines, [engine]);
      reject(({ coldPairs }) => {
        coldPairs[1][engine].generatedTokenIds = [11, 12, 13, 14, 15, 16, 17, 99];
      }, 'quality-gate-failed');
    }
  }

  // -------------------------------------------------------------------------
  // 4. within-tolerance-parity, exact boundaries (R=1.10 vs 1.1001, ciUpper===1.00),
  //    and insufficient-sample non-claimability (n=1, n=3, n=5, n < pre-registered)
  // -------------------------------------------------------------------------
  {
    // 4a. 1.00 <= R <= 1.10 with exact R === 1.10 boundary
    const resParityExact110 = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: makeSyntheticColdPairs(),
      warmPairs: [
        makeSyntheticPair(0, 108, 100),
        makeSyntheticPair(1, 109, 100),
        makeSyntheticPair(2, 110, 100),
        makeSyntheticPair(3, 110, 100),
        makeSyntheticPair(4, 111, 100),
        makeSyntheticPair(5, 112, 100),
      ],
    }));
    assert.equal(resParityExact110.verdict.status, 'within-tolerance-parity');
    assert.equal(resParityExact110.verdict.label, 'within-tolerance-parity (strict threshold not met)');
    assert.equal(resParityExact110.verdict.belowUnityCiUpper, false);
    assert.equal(resParityExact110.verdict.withinTolerance, true);
    assert.equal(resParityExact110.verdict.claimable, true);
    assert.equal(resParityExact110.verdict.qualifiesForDeclaredTrack, true);
    assert.ok(Math.abs(resParityExact110.verdict.R - GOAL5_PARITY_TOLERANCE_RATIO) < 1e-12);

    // 4a-ii. R === 1.1001 just above 1.10 tolerance -> MUST be above-tolerance
    const resJustAbove110 = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: makeSyntheticColdPairs(),
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 110.01, 100)),
    }));
    assert.equal(resJustAbove110.verdict.status, 'above-tolerance');
    assert.equal(resJustAbove110.verdict.withinTolerance, false);
    assert.equal(resJustAbove110.verdict.qualifiesForDeclaredTrack, false);

    // 4b. R < 1.00 with exact ciUpper === 1.00 boundary -> MUST stay within-tolerance-parity
    const resCiExactUnity = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: makeSyntheticColdPairs(),
      warmPairs: [
        makeSyntheticPair(0, 90, 100),
        makeSyntheticPair(1, 92, 100),
        makeSyntheticPair(2, 95, 100),
        makeSyntheticPair(3, 97, 100),
        makeSyntheticPair(4, 99, 100),
        makeSyntheticPair(5, 100, 100),
      ],
    }));
    assert.ok(resCiExactUnity.verdict.R < 1.00);
    assert.equal(resCiExactUnity.verdict.ciUpper, 1.00);
    assert.equal(resCiExactUnity.verdict.status, 'within-tolerance-parity');
    assert.equal(resCiExactUnity.verdict.label, 'within-tolerance-parity (strict threshold not met)');
    assert.equal(resCiExactUnity.verdict.belowUnityCiUpper, false);
    assert.equal(resCiExactUnity.verdict.withinTolerance, true);

    // 4c. Physical n=1, n=3, n=5 (< 6) -> MUST NOT be claimable (insufficient-paired-samples)
    for (const sampleCount of [1, 3, 5]) {
      const resSmallN = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
        warmPairs: Array.from({ length: sampleCount }, (_, i) => makeSyntheticPair(i, 105, 100)),
      }));
      assert.equal(resSmallN.phases.warm.decisionStatistic.ci95.sufficientSamples, false);
      assert.equal(resSmallN.verdict.ciUpper, null);
      assert.equal(resSmallN.verdict.status, 'within-tolerance-parity');
      assert.equal(resSmallN.claimGatePassed, false);
      assert.equal(resSmallN.claimable, false);
      assert.equal(resSmallN.verdict.qualifiesForDeclaredTrack, false);
      assert.ok(resSmallN.claimGates.failures.includes('insufficient-paired-samples'));
    }

    // 4d. Pre-registered warmPairs mismatch (n=6 observed vs warmPairs=8 pre-registered) -> non-claimable
    const resShortOfPrereg = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      sharedContract: { warmPairs: 8 },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 105, 100)),
    }));
    assert.equal(resShortOfPrereg.claimGatePassed, false);
    assert.equal(resShortOfPrereg.claimable, false);
    assert.ok(resShortOfPrereg.claimGates.failures.includes('insufficient-paired-samples'));
  }

  // -------------------------------------------------------------------------
  // 5. above-tolerance (R > 1.10)
  // -------------------------------------------------------------------------
  {
    const resAbove = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: makeSyntheticColdPairs(),
      warmPairs: [
        makeSyntheticPair(0, 112, 100),
        makeSyntheticPair(1, 114, 100),
        makeSyntheticPair(2, 116, 100),
        makeSyntheticPair(3, 118, 100),
        makeSyntheticPair(4, 120, 100),
        makeSyntheticPair(5, 122, 100),
      ],
    }));
    assert.equal(resAbove.verdict.status, 'above-tolerance');
    assert.equal(resAbove.verdict.thresholdBucket, 'above-tolerance');
    assert.equal(resAbove.verdict.withinTolerance, false);
    assert.equal(resAbove.verdict.belowUnityCiUpper, false);
    assert.equal(resAbove.verdict.qualifiesForDeclaredTrack, false);
    assert.equal(resAbove.verdict.claimable, true);
    assert.ok(resAbove.verdict.R > GOAL5_PARITY_TOLERANCE_RATIO);
  }

  // -------------------------------------------------------------------------
  // 6. Quality gates fail-closed (explicit miss AND missing quality evidence)
  // -------------------------------------------------------------------------
  {
    const resQualityFail = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      qualityGates: {
        doppler: { passed: false, misses: ['perplexity exceeded declared budget'] },
        llamacpp: { passed: true, method: 'perplexity', misses: [] },
      },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 70, 100)),
    }));
    assert.equal(resQualityFail.verdict.status, 'quality-gate-failed');
    assert.equal(resQualityFail.verdict.claimable, false);
    assert.equal(resQualityFail.verdict.claimGatePassed, false);
    assert.equal(resQualityFail.verdict.belowUnityCiUpper, false);
    assert.ok(Math.abs(resQualityFail.verdict.R - 0.70) < 1e-12);
    assert.deepEqual(resQualityFail.verdict.failingEngines, ['doppler']);
    assert.ok(resQualityFail.verdict.reasons.some((r) => r.includes('doppler') && r.includes('perplexity')));

    // B1: Physical run with omitted expectedTokenIds (and even declared qualityGates passed:true) MUST NOT fail open
    const resDeclaredOnlyQuality = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      sharedContract: { warmPairs: 6 },
      qualityGates: {
        doppler: { passed: true, misses: [] },
        llamacpp: { passed: true, misses: [] },
      },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(resDeclaredOnlyQuality.quality.evidenceComplete, false);
    assert.equal(resDeclaredOnlyQuality.quality.doppler.declaredPassedIgnoredAsEvidence, true);
    assert.equal(resDeclaredOnlyQuality.quality.llamacpp.declaredPassedIgnoredAsEvidence, true);
    assert.deepEqual(resDeclaredOnlyQuality.quality.missingEvidenceEngines, ['doppler', 'llamacpp']);
    assert.equal(resDeclaredOnlyQuality.claimGatePassed, false);
    assert.equal(resDeclaredOnlyQuality.claimable, false);
    assert.ok(resDeclaredOnlyQuality.claimGates.failures.includes('quality-evidence-missing'));

    // B1-ii: requireTokenIdAgreement=true turns tokenIdMismatchCount into quality-gate-failed
    const resTokenAgreementFail = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      qualityPolicy: { requireTokenIdAgreement: true },
      sharedContract: { warmPairs: 6 },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        doppler: { generatedTokenIds: [11, 12, 13, 14, 15, 16, 17, 18] },
        llamacpp: { generatedTokenIds: [11, 12, 13, 14, 15, 16, 17, 99] },
      })),
    }));
    assert.equal(resTokenAgreementFail.anomalies.tokenIdMismatchCount, 6);
    assert.equal(resTokenAgreementFail.verdict.status, 'quality-gate-failed');
    assert.equal(resTokenAgreementFail.claimable, false);

    // B1-iii: Declared expectedTokenIds acts as inline measured quality check
    const resExpectedTokensPass = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: makeSyntheticColdPairs(),
      qualityGates: null,
      sharedContract: { warmPairs: 6, expectedTokenIds: [11, 12, 13, 14, 15, 16, 17, 18] },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(resExpectedTokensPass.quality.evidenceComplete, true);
    assert.equal(resExpectedTokensPass.quality.doppler.method, 'expected-token-ids');
    assert.equal(resExpectedTokensPass.claimable, true);

    // B1-iv + 2B probe: cold-only (warmPairs=0, 6 cold pairs R=0.85) with declared qualityGates + unmatched cold boundary
    // MUST NOT be claimable (fails quality-evidence-missing, warm-phase-missing, cold-boundary-unmatched)
    const coldOnlyProbe = evaluateGoal5NativeLlamaCpp({
      evidenceMode: 'physical',
      cell: makeCell(ggufSha),
      provenance: { serverManagedByHarness: true, ggufSha256Verified: true, dopplerSha256Verified: true },
      executionResidency: { dopplerWarmResident: false, llamacppColdFreshProcessPerPair: true, coldBoundariesMatched: false },
      qualityGates: { doppler: { passed: true }, llamacpp: { passed: true } },
      sharedContract: { warmPairs: 0, coldPairs: 6 },
      coldPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 70, 100, {
        phase: 'cold',
        doppler: { modelLoadMs: 100 },
        llamacpp: { modelLoadMs: 100 },
      })),
      warmPairs: [],
    });
    assert.equal(coldOnlyProbe.claimGatePassed, false);
    assert.equal(coldOnlyProbe.claimable, false);
    assert.ok(coldOnlyProbe.claimGates.failures.includes('quality-evidence-missing'));
    assert.ok(coldOnlyProbe.claimGates.failures.includes('warm-phase-missing'));
    assert.ok(coldOnlyProbe.claimGates.failures.includes('cold-boundary-unmatched'));
    assert.match(coldOnlyProbe.executionResidency.coldBoundaries.dopplerSpan, /initializeInference/);
    assert.match(coldOnlyProbe.executionResidency.coldBoundaries.llamacppSpan, /process-spawn-to-health/);
  }

  // -------------------------------------------------------------------------
  // 7. Early EOS, NaN, and Inf logits counted & reported (never discarded)
  // -------------------------------------------------------------------------
  {
    // 7a. Matched early EOS on both engines: counted in earlyEosCount, never discarded
    const matchedEos = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      sharedContract: { maxTokens: 16, warmPairs: 6, expectedTokenIds: [11, 12, 13, 2] },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 105, 100, {
        requestedMaxTokens: 16,
        generatedTokenIds: [11, 12, 13, 2],
        doppler: { earlyEos: true },
        llamacpp: { earlyEos: true },
      })),
    }));
    assert.equal(matchedEos.anomalies.earlyEosCount, 12);
    assert.deepEqual(matchedEos.anomalies.earlyEosByEngine, { doppler: 6, llamacpp: 6 });
    assert.equal(matchedEos.anomalies.tokenCountMismatchCount, 6);
    assert.equal(matchedEos.phases.warm.pairCount, 6);
    assert.equal(matchedEos.phases.warm.decisionStatistic.n, 6);
    assert.equal(matchedEos.rawSamples.warm.length, 6);
    for (const pair of matchedEos.rawSamples.warm) {
      assert.equal(pair.requestedMaxTokens, 16);
      assert.deepEqual(pair.doppler.generatedTokenIds, [11, 12, 13, 2]);
      assert.deepEqual(pair.llamacpp.generatedTokenIds, [11, 12, 13, 2]);
    }
    assert.equal(matchedEos.verdict.status, 'quality-gate-failed');
    assert.equal(matchedEos.claimable, false);
    assert.equal(matchedEos.claimGatePassed, false);
    assert.ok(matchedEos.claimGates.failures.includes('early-eos'));
    assert.ok(matchedEos.claimGates.failures.includes('token-count-mismatch'));

    // 7b. Mismatched early EOS (one engine stops early, other continues) -> tokenCountMismatchCount -> quality-gate-failed
    const mismatchedEos = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: [
        makeSyntheticPair(0, 75, 100, {
          requestedMaxTokens: 8,
          doppler: { generatedTokenIds: [11, 12, 2], generatedTokenCount: 3, earlyEos: true },
          llamacpp: { generatedTokenIds: [11, 12, 13, 14, 15, 16, 17, 18], generatedTokenCount: 8, earlyEos: false },
        }),
      ],
    }));
    assert.equal(mismatchedEos.anomalies.earlyEosCount, 1);
    assert.equal(mismatchedEos.anomalies.tokenCountMismatchCount, 1);
    assert.equal(mismatchedEos.anomalies.tokenIdMismatchCount, 1);
    assert.equal(mismatchedEos.verdict.status, 'quality-gate-failed');
    assert.ok(mismatchedEos.claimGates.failures.includes('token-count-mismatch'));

    // 7c. NaN logits -> counted & reported, triggers quality-gate-failed
    const nanRun = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: [makeSyntheticPair(0, 75, 100, { doppler: { nanLogitCount: 2 } })],
    }));
    assert.equal(nanRun.anomalies.nanLogitCount, 2);
    assert.equal(nanRun.anomalies.nanLogitByEngine.doppler, 2);
    assert.equal(nanRun.verdict.status, 'quality-gate-failed');
    assert.deepEqual(nanRun.verdict.failingEngines, ['doppler']);

    // 7d. Inf logits -> counted & reported, triggers quality-gate-failed
    const infRun = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: [makeSyntheticPair(0, 75, 100, { llamacpp: { infLogitCount: 3 } })],
    }));
    assert.equal(infRun.anomalies.infLogitCount, 3);
    assert.equal(infRun.anomalies.infLogitByEngine.llamacpp, 3);
    assert.equal(infRun.verdict.status, 'quality-gate-failed');
    assert.deepEqual(infRun.verdict.failingEngines, ['llamacpp']);
  }

  // -------------------------------------------------------------------------
  // 8. Materialized accelerator precision expansion check
  //    (disk Q4 expanding to F16 in accelerator memory rejected for narrower track)
  // -------------------------------------------------------------------------
  {
    const expandingCell = makeCell(ggufSha, {
      precisionTrack: 'practical-quantized',
      doppler: {
        storedFormat: 'rdrr-q4k',
        bitsPerWeight: 4.5,
        materializedAcceleratorPrecision: 'f16',
        expandsOnAccelerator: true,
      },
    });
    const eligibility = evaluatePrecisionTrackEligibility(expandingCell);
    assert.equal(eligibility.eligible, false);
    assert.equal(eligibility.savesDownloadOnly, true);
    assert.ok(
      eligibility.acceleratorMemoryNotes.some((n) => n.includes('saves download size rather than accelerator memory'))
    );
    assert.throws(() => assertPrecisionTrackEligible(expandingCell), /saves download size rather than accelerator memory/);

    const evaluated = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      cell: expandingCell,
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 70, 100)),
    }));
    assert.equal(evaluated.claimGates.precisionTrackEligible, false);
    assert.equal(evaluated.claimGatePassed, false);
    assert.equal(evaluated.claimable, false);
    assert.equal(evaluated.verdict.status, 'quality-gate-failed');
    assert.ok(evaluated.verdict.reasons.some((r) => r.includes('saves download size rather than accelerator memory')));

    // Undeclared expansion (stored q4k -> materialized f16 while expandsOnAccelerator=false) must still fail closed
    const undeclaredExpansionCell = makeCell(ggufSha, {
      precisionTrack: 'practical-quantized',
      doppler: {
        storedFormat: 'rdrr-q4k',
        materializedAcceleratorPrecision: 'f16',
        expandsOnAccelerator: false,
      },
    });
    const undeclaredEligibility = evaluatePrecisionTrackEligibility(undeclaredExpansionCell);
    assert.equal(undeclaredEligibility.eligible, false);
    assert.equal(undeclaredEligibility.savesDownloadOnly, true);

    // Sub-16-bit expansion (stored q4k -> materialized q8_0) must also be rejected on practical-quantized
    const q4ToQ8Cell = makeCell(ggufSha, {
      precisionTrack: 'practical-quantized',
      doppler: {
        storedFormat: 'rdrr-q4k',
        bitsPerWeight: 4.5,
        materializedAcceleratorPrecision: 'q8_0',
        expandsOnAccelerator: true,
      },
    });
    const q4ToQ8Eligibility = evaluatePrecisionTrackEligibility(q4ToQ8Cell);
    assert.equal(q4ToQ8Eligibility.eligible, false);
    assert.equal(q4ToQ8Eligibility.savesDownloadOnly, true);
    assert.ok(
      q4ToQ8Eligibility.reasons.some((r) => r.includes('saves download size rather than accelerator memory'))
    );
    const q4ToQ8Eval = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      cell: q4ToQ8Cell,
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 70, 100)),
    }));
    assert.equal(q4ToQ8Eval.claimGates.precisionTrackEligible, false);
    assert.equal(q4ToQ8Eval.verdict.status, 'quality-gate-failed');

    // equal-precision track requires equal materialized precision widths
    const mismatchedEqualPrecision = makeCell(ggufSha, {
      precisionTrack: 'equal-precision',
      doppler: { storedFormat: 'rdrr-f16', bitsPerWeight: 16, materializedAcceleratorPrecision: 'f16', expandsOnAccelerator: false },
      llamacpp: { storedFormat: 'gguf-q4_k_m', bitsPerWeight: 4.8, materializedAcceleratorPrecision: 'q4_k_m', expandsOnAccelerator: false },
    });
    assert.equal(evaluatePrecisionTrackEligibility(mismatchedEqualPrecision).eligible, false);

    const matchedEqualPrecision = makeCell(ggufSha, {
      precisionTrack: 'equal-precision',
      doppler: { storedFormat: 'rdrr-f16', bitsPerWeight: 16, materializedAcceleratorPrecision: 'f16', expandsOnAccelerator: false },
      llamacpp: { storedFormat: 'gguf-f16', bitsPerWeight: 16, materializedAcceleratorPrecision: 'f16', expandsOnAccelerator: false },
    });
    assert.equal(evaluatePrecisionTrackEligibility(matchedEqualPrecision).eligible, true);
  }

  // -------------------------------------------------------------------------
  // 9. Preflight platform-gap checks (missing server, missing GGUF, missing shard, CPU fallback)
  //    plus CLI exit-code & --record-gap contract
  // -------------------------------------------------------------------------
  {
    const gapMissingServer = await runPreflightChecks({
      llamaServerPath: path.join(tempRoot, 'does-not-exist-llama-server'),
      ggufPath,
      dopplerModelDir,
    });
    assert.equal(gapMissingServer.ok, false);
    assert.ok(gapMissingServer.gaps.some((g) => g.includes('llama-server')));

    const gapMissingGguf = await runPreflightChecks({
      llamaServerPath: fakeLlamaServerBin,
      ggufPath: path.join(tempRoot, 'missing.gguf'),
      dopplerModelDir,
    });
    assert.equal(gapMissingGguf.ok, false);
    assert.ok(gapMissingGguf.gaps.some((g) => g.includes('GGUF')));

    const gapGgufShaMismatch = await runPreflightChecks({
      llamaServerPath: fakeLlamaServerBin,
      ggufPath,
      expectedGgufSha256: 'b'.repeat(64),
      dopplerModelDir,
      expectedDopplerSha256: fixtureDopplerManifestSha,
    });
    assert.equal(gapGgufShaMismatch.ok, false);
    assert.ok(gapGgufShaMismatch.gaps.some((g) => g.includes('GGUF SHA-256 mismatch')));

    const gapDopplerShaMismatch = await runPreflightChecks({
      llamaServerPath: fakeLlamaServerBin,
      ggufPath,
      expectedGgufSha256: ggufSha,
      dopplerModelDir,
      expectedDopplerSha256: 'c'.repeat(64),
    });
    assert.equal(gapDopplerShaMismatch.ok, false);
    assert.equal(gapDopplerShaMismatch.verified.dopplerManifestSha256, fixtureDopplerManifestSha);
    assert.ok(gapDopplerShaMismatch.gaps.some((g) => g.includes('Doppler manifest SHA-256 mismatch')));

    const dopplerShaGapReport = await runGoal5NativeComparison({
      cell: makeCell(ggufSha, { doppler: { artifactSha256: 'c'.repeat(64) } }),
      evidenceMode: 'mock',
      llamaServerPath: fakeLlamaServerBin,
      ggufPath,
      dopplerModelDir,
    });
    assert.equal(dopplerShaGapReport.verdict.status, 'platform-gap');
    assert.ok(dopplerShaGapReport.platformGaps.some((g) => g.includes('Doppler manifest SHA-256 mismatch')));

    const brokenDopplerDir = path.join(tempRoot, 'broken-doppler-model');
    await fs.mkdir(brokenDopplerDir, { recursive: true });
    await fs.writeFile(
      path.join(brokenDopplerDir, 'manifest.json'),
      JSON.stringify({ modelId: 'broken', shards: [{ filename: 'missing_shard.bin' }] })
    );
    const gapMissingShard = await runPreflightChecks({
      llamaServerPath: fakeLlamaServerBin,
      ggufPath,
      dopplerModelDir: brokenDopplerDir,
    });
    assert.equal(gapMissingShard.ok, false);
    assert.ok(gapMissingShard.gaps.some((g) => g.includes('missing_shard.bin')));

    const gapCpuFallback = await runPreflightChecks({
      llamaServerPath: fakeLlamaServerBin,
      ggufPath,
      dopplerModelDir,
      gpuProbe: async () => ({ available: false, cpuFallback: true, reason: 'No physical GPU; CPU fallback detected.' }),
    });
    assert.equal(gapCpuFallback.ok, false);
    assert.equal(gapCpuFallback.cpuFallbackDetected, true);

    const cpuGapReport = await runGoal5NativeComparison({
      cell: makeCell(ggufSha),
      evidenceMode: 'mock',
      llamaServerPath: fakeLlamaServerBin,
      ggufPath,
      dopplerModelDir,
      gpuProbe: async () => ({ available: false, cpuFallback: true, reason: 'CPU fallback detected.' }),
    });
    assert.equal(cpuGapReport.verdict.status, 'platform-gap');
    assert.equal(cpuGapReport.anomalies.cpuFallbackDetected, true);
    assert.equal(cpuGapReport.evidenceMode, 'mock');
    assert.equal(cpuGapReport.claimable, false);

    // CLI fail-closed exit code 1 by default, exit code 0 with --record-gap
    const cellFile = path.join(tempRoot, 'cell.json');
    await fs.writeFile(cellFile, JSON.stringify({ cell: makeCell(ggufSha) }));
    const gapOutPath = path.join(tempRoot, 'gap-receipt.json');
    const cliPath = path.resolve('tools/compare-native-llamacpp.js');

    let failedExitCode = 0;
    try {
      await execFileAsync(process.execPath, [
        cliPath,
        '--cell', cellFile,
        '--llama-server', path.join(tempRoot, 'missing-server'),
        '--gguf', ggufPath,
        '--doppler-model-dir', dopplerModelDir,
        '--evidence-mode', 'mock',
        '--out', gapOutPath,
      ]);
    } catch (error) {
      failedExitCode = error.code;
    }
    assert.equal(failedExitCode, 1, 'CLI must exit non-zero on platform-gap without --record-gap');
    const writtenGap = JSON.parse(await fs.readFile(gapOutPath, 'utf8'));
    assert.equal(writtenGap.verdict.status, 'platform-gap');
    assert.equal(writtenGap.evidenceMode, 'mock');
    assert.equal(writtenGap.claimable, false);

    const { stdout: recordGapStdout } = await execFileAsync(process.execPath, [
      cliPath,
      '--cell', cellFile,
      '--llama-server', path.join(tempRoot, 'missing-server'),
      '--gguf', ggufPath,
      '--doppler-model-dir', dopplerModelDir,
      '--evidence-mode', 'mock',
      '--record-gap',
      '--out', gapOutPath,
    ]);
    const recordedGap = JSON.parse(recordGapStdout);
    assert.equal(recordedGap.verdict.status, 'platform-gap');

    // CLI --preflight-only / --dry-run passes preflight without timed execution and remains non-claimable
    const { stdout: dryRunStdout } = await execFileAsync(process.execPath, [
      cliPath,
      '--cell', cellFile,
      '--llama-server', fakeLlamaServerBin,
      '--gguf', ggufPath,
      '--doppler-model-dir', dopplerModelDir,
      '--evidence-mode', 'mock',
      '--dry-run',
    ]);
    const dryRunReceipt = JSON.parse(dryRunStdout);
    assert.equal(dryRunReceipt.preflightOnly, true);
    assert.equal(dryRunReceipt.verdict.status, 'preflight-passed');
    assert.equal(dryRunReceipt.claimable, false);
    assert.equal(dryRunReceipt.claimGatePassed, false);
  }

  // -------------------------------------------------------------------------
  // 10. Real loopback mock HTTP llama-server + mock Doppler runner:
  //     (a) Prompt token-ID mismatch fails closed BEFORE any timed execution
  //     (b) Alternating AB/BA ordering, separate cold/warm phases, mock labelling,
  //         claim gate enforced (claimGatePassed=false, claimable=false on mock)
  // -------------------------------------------------------------------------
  {
    const mismatchServer = await startMockLlamaServer({
      tokenize: () => [101, 202, 999],
    });
    let dopplerRunCalls = 0;
    try {
      const report = await runGoal5NativeComparison({
        cell: makeCell(ggufSha),
        llamacppUrl: mismatchServer.baseUrl,
        ggufPath,
        dopplerModelDir,
        coldPairs: 1,
        warmupPairs: 1,
        warmPairs: 6,
        dopplerRunner: {
          async tokenize() {
            return [101, 202, 303];
          },
          async run() {
            dopplerRunCalls += 1;
            throw new Error('must not run timed execution after prompt token mismatch');
          },
        },
      });
      assert.equal(dopplerRunCalls, 0);
      assert.equal(mismatchServer.events.filter((e) => e.type === 'completion').length, 0);
      assert.equal(report.anomalies.promptTokenMismatchCount, 1);
      assert.equal(report.verdict.status, 'quality-gate-failed');
      assert.equal(report.evidenceMode, 'mock');
      assert.equal(report.claimable, false);
    } finally {
      await mismatchServer.close();
    }
  }

  {
    const executionSequence = [];
    const llamaTerminalTimes = [];
    const dopplerReplyTimes = [];
    const mockServer = await startMockLlamaServer({
      tokenize: () => [10, 20, 30, 40],
      beforeTerminal: (i) => { llamaTerminalTimes[i] = performance.now(); },
      complete: (callIndex, body) => {
        executionSequence.push(`llamacpp:${callIndex}`);
        return {
          tokens: Array.from({ length: body.n_predict }, (_, i) => 100 + i),
          modelLoadMs: callIndex === 0 ? 210 : null,
          firstTokenMs: 24,
          promptMs: 20,
          predictedMs: 80,
          endToEndMs: 100,
        };
      },
    });
    let dopplerCallIndex = 0;
    try {
      const dopplerWarmLatencies = [82, 84, 86, 88, 90, 92];
      const report = await runGoal5NativeComparison({
        cell: makeCell(ggufSha),
        llamacppUrl: mockServer.baseUrl,
        ggufPath,
        dopplerModelDir,
        maxTokens: 8,
        coldPairs: 1,
        warmupPairs: 1,
        warmPairs: 6,
        dopplerRunner: {
          async tokenize() {
            return [10, 20, 30, 40];
          },
          async run({ phase, pairIndex, promptTokenIds, maxTokens }) {
            const idx = dopplerCallIndex;
            dopplerCallIndex += 1;
            executionSequence.push(`doppler:${phase}:${pairIndex}:${idx}`);
            const e2e = phase === 'warm' ? dopplerWarmLatencies[pairIndex] : 95;
            const tokens = Array.from({ length: maxTokens }, (_, i) => 100 + i);
            if (phase === 'warm') {
              await new Promise((resolve) => setImmediate(resolve));
              dopplerReplyTimes[pairIndex] = performance.now();
            }
            return {
              promptTokenIds,
              generatedTokenIds: tokens,
              generatedTokenCount: tokens.length,
              modelLoadMs: phase === 'cold' ? 180 : null,
              firstTokenMs: e2e * 0.25,
              prefillMs: e2e * 0.2,
              prefillTokensPerSec: (promptTokenIds.length / (e2e * 0.2)) * 1000,
              decodeMs: e2e * 0.8,
              decodeTokensPerSec: (tokens.length / (e2e * 0.8)) * 1000,
              endToEndMs: e2e,
              earlyEos: false,
              nanLogitCount: 0,
              infLogitCount: 0,
              cpuFallback: false,
              qualityPass: true,
              qualityMissReason: null,
            };
          },
        },
      });

      // Mock labelling and claim gate enforcement
      assert.equal(report.evidenceMode, 'mock');
      assert.equal(report.claimGatePassed, false);
      assert.equal(report.claimable, false);
      assert.equal(report.claimGates.evidenceIsPhysical, false);
      assert.ok(report.claimGates.failures.includes('non-physical-evidence-mode:mock'));
      assert.match(report.verdict.label, /mock, non-claimable/);

      // Cold vs warm separation
      assert.equal(report.phases.cold.pairCount, 1);
      assert.equal(report.phases.warm.pairCount, 6);
      assert.equal(report.rawSamples.warmup.length, 1);
      assert.equal(report.phases.cold.metrics.modelLoadMs.doppler.median, 180);
      assert.equal(report.phases.cold.metrics.modelLoadMs.llamacpp.median, 210);
      assert.equal(report.phases.warm.metrics.modelLoadMs.doppler, null);
      assert.equal(report.phases.warm.metrics.firstTokenMs.llamacpp.median, 24);
      assert.equal(report.phases.warm.metrics.firstTokenMs.pairedRatio.n, 0);
      for (const key of ['firstTokenMs', 'prefillMs', 'decodeMs', 'prefillTokensPerSec', 'decodeTokensPerSec']) {
        const metric = report.phases.warm.metrics[key];
        assert.equal(metric.diagnosticOnly, true);
        assert.equal(metric.pairedDiff.n, 0);
        assert.equal(metric.pairedRatio.n, 0);
        assert.ok(metric.doppler.median > 0 && metric.llamacpp.median > 0);
      }

      // Exact alternating AB/BA order verification on warm pairs:
      // sequence indices: cold(0,1)=AB, warmup(2,3)=AB, warm0(4,5)=AB, warm1(6,7)=BA, warm2(8,9)=AB, warm3(10,11)=BA, ...
      assert.deepEqual(
        report.rawSamples.warm.map((p) => p.order),
        ['AB', 'BA', 'AB', 'BA', 'AB', 'BA']
      );
      assert.deepEqual(report.phases.warm.pairOrders, { AB: 3, BA: 3, alternatingBalanced: true });
      assert.ok(executionSequence[4].startsWith('doppler:warm:0:') && executionSequence[5].startsWith('llamacpp:'));
      assert.ok(executionSequence[6].startsWith('llamacpp:') && executionSequence[7].startsWith('doppler:warm:1:'));

      // Each measured interval encloses the response, including tokens after the first SSE chunk.
      const ds = report.phases.warm.decisionStatistic;
      assert.equal(ds.n, 6);
      for (const { doppler, llamacpp, pairIndex } of report.rawSamples.warm) {
        assert.equal(doppler.reportedEndToEndMs, dopplerWarmLatencies[pairIndex]);
        assert.equal(llamacpp.reportedEndToEndMs, 100);
        assert.equal(llamacpp.reportedTimingBoundary, 'llamacpp-reported-end-to-end');
        assert.ok(llamacpp.endToEndMs >= llamacpp.clientWallEndToEndMs);
        for (const [sample, marker] of [
          [doppler, dopplerReplyTimes[pairIndex]],
          [llamacpp, llamaTerminalTimes[pairIndex + 2]],
        ]) {
          assert.equal(sample.timingBoundary, GOAL5_WARM_TIMING_BOUNDARY);
          const { requestStartMs, responseCompleteMs } = sample.warmSpan;
          assert.ok(requestStartMs <= marker && marker <= responseCompleteMs);
          assert.equal(sample.endToEndMs, responseCompleteMs - requestStartMs);
        }
        assert.equal(ds.perPairRatios[pairIndex], doppler.endToEndMs / llamacpp.endToEndMs);
      }

      // 10c. End-to-end CLI invocation with --doppler-runner module + --llamacpp-url forces mock & non-claimable
      const cellFile = path.join(tempRoot, 'cli-mock-cell.json');
      await fs.writeFile(cellFile, JSON.stringify({ cell: makeCell(ggufSha) }));
      const runnerModulePath = path.join(tempRoot, 'mock-doppler-runner.js');
      await fs.writeFile(runnerModulePath, [
        'export function createDopplerRunner() {',
        '  return {',
        '    async tokenize() { return [10, 20, 30, 40]; },',
        '    async run({ phase, promptTokenIds, maxTokens }) {',
        '      const tokens = Array.from({ length: maxTokens }, (_, i) => 100 + i);',
        '      return {',
        '        promptTokenIds, generatedTokenIds: tokens, generatedTokenCount: tokens.length,',
        '        modelLoadMs: phase === "cold" ? 150 : null, firstTokenMs: 25, prefillMs: 20,',
        '        prefillTokensPerSec: 200, decodeMs: 80, decodeTokensPerSec: 100, endToEndMs: 100,',
        '        earlyEos: false, nanLogitCount: 0, infLogitCount: 0, cpuFallback: false, qualityPass: true,',
        '      };',
        '    },',
        '  };',
        '}',
      ].join('\n'));
      const cliOutPath = path.join(tempRoot, 'cli-mock-receipt.json');
      const { stdout: cliMockStdout } = await execFileAsync(process.execPath, [
        path.resolve('tools/compare-native-llamacpp.js'),
        '--cell', cellFile,
        '--llamacpp-url', mockServer.baseUrl,
        '--doppler-runner', runnerModulePath,
        '--gguf', ggufPath,
        '--doppler-model-dir', dopplerModelDir,
        '--max-tokens', '8',
        '--cold-pairs', '1',
        '--warmup-pairs', '0',
        '--warm-pairs', '2',
        '--out', cliOutPath,
      ]);
      const cliMockReceipt = JSON.parse(cliMockStdout);
      assert.equal(cliMockReceipt.evidenceMode, 'mock');
      assert.equal(cliMockReceipt.claimable, false);
      assert.equal(cliMockReceipt.claimGatePassed, false);
      assert.equal(cliMockReceipt.phases.warm.decisionStatistic.n, 2);
      assert.equal(cliMockReceipt.claimGates.warmBoundariesMatched, true);
      assert.equal(JSON.parse(await fs.readFile(cliOutPath, 'utf8')).schema, GOAL5_NATIVE_LLAMACPP_SCHEMA);
    } finally {
      await mockServer.close();
    }
  }

  // Exercise both client boundaries with identical tokens throughout. Even a fully
  // matched synthetic run must stay in mock mode.
  {
    const tokenize = () => [101, 202, 303, 404];
    async function compare(alter = () => {}) {
      const calls = [];
      const respond = async (engine, request) => {
        const { phase, pairIndex, order, callId, clockId, requestStartMs } = request;
        calls.push({ phase, pairIndex, order, engine, callId, clockId, requestStartMs });
        assert.equal(request.engine, engine);
        const sample = await syntheticClientReply(engine, request);
        return alter(sample, request) ?? sample;
      };
      const report = await runGoal5NativeComparison({
        cell: makeCell(ggufSha), ggufPath, dopplerModelDir, llamaServerPath: fakeLlamaServerBin,
        coldPairs: 6, warmupPairs: 1, warmPairs: 6, maxTokens: 8,
        expectedTokenIds: [11, 12, 13, 14, 15, 16, 17, 18],
        dopplerRunner: { tokenize, run: (request) => respond('doppler', request) },
        llamacppClient: { tokenize, complete: (ids, request) => respond('llamacpp', request) },
      });
      assert.equal(report.evidenceMode, 'mock');
      assert.equal(report.claimable, false);
      assert.equal(report.claimGates.elapsedEvidenceEligible, false);
      assert.equal(report.claimGates.fullReportEligible, false);
      return { report, calls };
    }
    const { report: clean, calls } = await compare();
    assert.equal(clean.failure, undefined);
    assert.equal(calls.length, 26);
    assert.equal(new Set(calls.map((call) => call.callId)).size, 26);
    assert.equal(clean.claimGates.phaseTimingsMatched, true);
    assert.equal(clean.claimGates.requestTelemetryVerified, true);
    assert.equal(clean.claimGates.pairedIntervalsAvailable, true);
    for (const { phase, pairIndex, order, engine, callId, clockId, requestStartMs } of calls) {
      const pair = clean.rawSamples[phase][pairIndex];
      assert.equal(order, pair.order);
      const arm = pair[engine];
      assert.ok(callId && clockId && Number.isFinite(requestStartMs));
      assert.equal(arm.callId, callId);
      assert.equal(arm.clockId, clockId);
      assert.equal(arm.phaseEvents.firstToken.startMs, requestStartMs);
      assert.equal(arm.requestTelemetry.callId, callId);
      if (phase !== 'cold') assert.equal(arm.warmSpan.requestStartMs, requestStartMs);
    }

    for (const engine of ['doppler', 'llamacpp']) {
      const target = (request) => request.engine === engine && request.phase === 'warm' && request.pairIndex === 1;
      const prior = clean.rawSamples.warm[1][engine];
      const { report: stale, calls: attempted } = await compare((sample, request) => {
        if (!target(request)) return;
        // Replaying the entire reply also replays internally consistent observations.
        request.callId = prior.callId;
        request.clockId = prior.clockId;
        return prior;
      });
      assert.equal(stale.verdict.status, 'platform-gap');
      assert.equal(stale.failure.stage, 'response-identity');
      assert.equal(stale.failure.callId, attempted.at(-1).callId);
      assert.notEqual(stale.failure.callId, prior.callId);
      assert.equal(stale.failure.clockId, attempted.at(-1).clockId);
      assert.deepEqual(stale.failure.rejectedResponse, prior);
      assert.deepEqual(Object.keys(stale.failure.completedArms), engine === 'doppler' ? ['llamacpp'] : []);
      assert.equal(stale.rawSamples.warm.length, 1);
      assert.equal(stale.phases.warm.decisionStatistic.n, 1);

      const { report: eventSwap } = await compare((sample, request) => {
        if (target(request)) sample.phaseEvents.firstToken = prior.phaseEvents.firstToken;
      });
      const warm = eventSwap.phases.warm;
      assert.equal(eventSwap.claimGates.phaseTimingsMatched, false);
      assert.equal(eventSwap.claimGates.requestTelemetryVerified, true);
      assert.deepEqual(warm.metrics.firstTokenMs.unmatchedPairIndices, [1]);
      assert.equal(warm.metrics.firstTokenMs.pairedRatio.n, 5);
      assert.equal(warm.metrics.decodeMs.pairedRatio.n, 6);
      assert.equal(warm.decisionStatistic.n, 6);
      assert.deepEqual(eventSwap.rawSamples.warm[1][engine].phaseEvents.firstToken, prior.phaseEvents.firstToken);

      const { report: telemetrySwap } = await compare((sample, request) => {
        if (target(request)) sample.requestTelemetry = prior.requestTelemetry;
      });
      assert.equal(telemetrySwap.claimGates.requestTelemetryVerified, false);
      assert.equal(telemetrySwap.claimGates.phaseTimingsMatched, true);
      assert.equal(telemetrySwap.phases.warm.decisionStatistic.n, 6);
      const failures = telemetrySwap.phases.warm.telemetry.unverifiedCalls;
      assert.equal(failures.length, 1);
      assert.equal(failures[0].callId, telemetrySwap.rawSamples.warm[1][engine].callId);
      assert.deepEqual(telemetrySwap.rawSamples.warm[1][engine].requestTelemetry, prior.requestTelemetry);
    }

    // Warmups share the clock but never enter the evaluator's timed call counts.
    let warmup;
    const { report: replay } = await compare((sample, request) => {
      if (request.engine !== 'doppler') return;
      if (request.phase === 'warmup') warmup = sample;
      if (request.phase === 'warm') return warmup;
    });
    assert.equal(replay.failure.stage, 'response-identity');
    assert.equal(replay.failure.clockId, warmup.clockId);
    assert.notEqual(replay.failure.callId, warmup.callId);
    assert.deepEqual(replay.failure.rejectedResponse, warmup);
    assert.equal(replay.rawSamples.warm.length, 0);

    for (const key of ['callId', 'clockId']) {
      const { report } = await compare((sample) => { delete sample[key]; });
      assert.equal(report.failure.stage, 'response-identity');
      assert.equal(report.failure.rejectedResponse[key], undefined);
      assert.equal(report.rawSamples.cold.length, 0);
    }
    for (const key of ['phaseEvents', 'requestTelemetry']) {
      const { report } = await compare((sample) => { delete sample[key]; });
      assert.equal(report.claimGates.phaseTimingsMatched, key !== 'phaseEvents');
      assert.equal(report.claimGates.requestTelemetryVerified, key !== 'requestTelemetry');
      assert.equal(report.phases.warm.decisionStatistic.n, 6);
    }

    const { report: legacy } = await compare((sample) => {
      delete sample.callId;
      delete sample.clockId;
      delete sample.phaseEvents;
      delete sample.requestTelemetry;
    });
    assert.equal(legacy.claimGates.phaseTimingsMatched, false);
    assert.equal(legacy.claimGates.requestTelemetryVerified, false);
    assert.equal(legacy.phases.warm.decisionStatistic.n, 6);
    assert.equal(legacy.phases.warm.telemetry.unverifiedCalls.length, 12);
    assert.equal(legacy.phases.warm.metrics.firstTokenMs.pairedRatio.n, 0);
    assert.equal(legacy.rawSamples.warm[0].doppler.reportedCallId, null);
    assert.equal(legacy.rawSamples.warm[0].doppler.requestTelemetry, undefined);
    assert.equal(legacy.rawSamples.warm[0].llamacpp.phaseEvents, undefined);
  }

  // A failed request leaves the already completed phases and arms intact. The
  // interrupted pair is never counted or repeated, even when the first arm threw.
  for (const [phase, index, engine, completed] of [
    ['cold', 0, 'doppler', null],
    ['cold', 0, 'llamacpp', 'doppler'],
    ['cold', 1, 'doppler', 'llamacpp'],
    ['warmup', 0, 'llamacpp', 'doppler'],
    ['warm', 1, 'llamacpp', null],
    ['warm', 2, 'llamacpp', 'doppler'],
  ]) {
    const schedule = ['cold', 'cold', 'warmup', 'warm', 'warm', 'warm'];
    const tokens = [101, 202, 303, 404];
    const calls = [];
    const runArm = (name, request) => {
      const current = schedule[Math.floor(calls.length / 2)];
      const i = Math.floor(calls.length / 2) - schedule.indexOf(current);
      calls.push([current, i, name]);
      if (current === phase && i === index && name === engine) throw new Error('synthetic interruption');
      return syntheticClientReply(name, request);
    };
    const result = await runGoal5NativeComparison({
      cell: makeCell(ggufSha), ggufPath, dopplerModelDir, llamaServerPath: fakeLlamaServerBin,
      coldPairs: 2, warmupPairs: 1, warmPairs: 3, maxTokens: 8,
      dopplerRunner: { tokenize: () => tokens, run: (request) => runArm('doppler', request) },
      llamacppClient: { tokenize: () => tokens, complete: (ids, request) => runArm('llamacpp', request) },
    });
    assert.deepEqual(calls.at(-1), [phase, index, engine]);
    assert.equal(result.verdict.status, 'platform-gap');
    assert.equal(result.claimable, false);
    assert.equal(result.claimGatePassed, false);
    assert.equal(result.failure.phase, phase);
    assert.equal(result.failure.pairIndex, index);
    assert.equal(result.failure.engine, engine);
    assert.equal(result.failure.stage, 'request');
    assert.match(result.platformGaps[0], /synthetic interruption/);
    assert.deepEqual(Object.keys(result.failure.completedArms), completed ? [completed] : []);
    if (completed) assert.equal(result.failure.completedArms[completed].generatedTokenCount, 8);
    const retained = schedule.slice(0, schedule.indexOf(phase) + index);
    for (const name of ['cold', 'warmup', 'warm']) {
      const n = retained.filter((entry) => entry === name).length;
      assert.equal(result.rawSamples[name].length, n);
      if (name !== 'warmup') assert.equal(result.phases[name].decisionStatistic.n, n);
    }
  }

  // -------------------------------------------------------------------------
  // 11. Physical Doppler CLI contract validation (zero GPU):
  //     buildDopplerCliConfig() -> src/cli/doppler-cli.js buildRequest()
  //     -> src/tooling/command-runtime-execution.js applyRuntimeInputs()
  //     plus extractDopplerSampleFromCliResult() fail-closed & fallback-adapter checks
  // -------------------------------------------------------------------------
  {
    const benchConfig = buildDopplerCliConfig({
      modelId: 'synthetic-small-model',
      modelUrl: `file://${dopplerModelDir}`,
      prompt: 'Count to three.',
      maxTokens: 24,
      seed: 0,
      runtimeProfile: 'profiles/throughput',
    });
    const benchArgs = buildDopplerCliArgs('bench', benchConfig);
    assert.ok(benchArgs.includes('--surface') && benchArgs[benchArgs.indexOf('--surface') + 1] === 'node');

    const builtBench = await buildRequest({
      command: 'bench',
      flags: { config: JSON.stringify(benchConfig), surface: 'node' },
    });
    assert.equal(builtBench.surface, 'node');
    assert.equal(builtBench.request.workload, 'inference');
    assert.equal(builtBench.request.modelId, 'synthetic-small-model');
    assert.equal(builtBench.request.runtimeProfile, 'profiles/throughput');
    assert.equal(builtBench.request.inferenceInput.prompt, 'Count to three.');
    assert.equal(builtBench.request.inferenceInput.maxTokens, 24);

    const debugConfig = buildDopplerCliConfig({
      modelId: 'synthetic-small-model',
      modelUrl: `file://${dopplerModelDir}`,
      prompt: 'Count to three.',
      maxTokens: 1,
      seed: 0,
    });
    const builtDebug = await buildRequest({
      command: 'debug',
      flags: { config: JSON.stringify(debugConfig), surface: 'node' },
    });
    assert.equal(builtDebug.surface, 'node');
    assert.equal(builtDebug.request.inferenceInput.prompt, 'Count to three.');
    assert.equal(builtDebug.request.inferenceInput.maxTokens, 1);

    try {
      // Validate bench runtimeConfig directly through applyRuntimeInputs + real Doppler runtime schema.
      const benchNoProfile = buildDopplerCliConfig({
        modelId: 'synthetic-small-model',
        modelUrl: `file://${dopplerModelDir}`,
        prompt: 'Count to three.',
        maxTokens: 24,
        seed: 0,
      });
      const builtNoProfile = await buildRequest({
        command: 'bench',
        flags: { config: JSON.stringify(benchNoProfile), surface: 'node' },
      });
      const applied = await applyRuntimeInputs(builtNoProfile.request, {
        getRuntimeConfig,
        setRuntimeConfig,
        resetRuntimeConfig,
      });
      assert.equal(applied.runtimeConfig.shared.benchmark.run.warmupRuns, 0);
      assert.equal(applied.runtimeConfig.shared.benchmark.run.timedRuns, 1);
      assert.equal(applied.runtimeConfig.shared.benchmark.run.maxNewTokens, 24);
      assert.equal(applied.runtimeConfig.shared.benchmark.run.seed, 0);
      assert.equal(applied.runtimeConfig.shared.benchmark.run.useChatTemplate, false);
      assert.equal(applied.runtimeConfig.shared.harness.referenceTranscript.enabled, false);
      assert.equal(applied.runtimeConfig.inference.chatTemplate.enabled, false);
      assert.equal(applied.runtimeConfig.inference.sampling.temperature, 0);
      assert.equal(applied.runtimeConfig.inference.sampling.topK, 1);
      assert.equal(applied.runtimeConfig.inference.sampling.topP, 1);
      assert.equal(applied.runtimeConfig.inference.sampling.repetitionPenalty, 1);
    } finally {
      resetRuntimeConfig();
    }

    // extractDopplerPromptTokenIdsFromCliResult + extractDopplerSampleFromCliResult
    const cliEnvelope = {
      ok: true,
      surface: 'node',
      result: {
        output: 'one two three',
        deviceInfo: {
          adapterInfo: {
            vendor: 'apple',
            architecture: 'apple-m-series',
            device: 'apple-gpu',
            description: 'Apple GPU',
          },
          isFallbackAdapter: false,
        },
        timing: {
          modelLoadMs: 310,
          firstTokenMs: 28,
          prefillMs: 22,
          prefillTokensPerSec: 181.8,
          decodeMs: 78,
          decodeTokensPerSec: 102.5,
          totalRunMs: 100,
        },
        metrics: {
          medianPrefillTokensPerSec: 180.0,
          decodeTokensPerSec: 102.0,
          totalRunMs: 100,
          referenceTranscript: {
            prompt: { ids: [10, 20, 30, 40] },
            tokens: { ids: [101, 102, 103, 104, 105, 106, 107, 108] },
            output: { stopReason: 'max_tokens', tokensGenerated: 8 },
          },
        },
      },
    };
    assert.deepEqual(extractDopplerPromptTokenIdsFromCliResult(cliEnvelope), [10, 20, 30, 40]);

    const coldSample = extractDopplerSampleFromCliResult(cliEnvelope, { phase: 'cold', maxTokens: 8 });
    assert.equal(coldSample.modelLoadMs, 310);
    assert.equal(coldSample.firstTokenMs, 28);
    assert.equal(coldSample.prefillMs, 22);
    assert.equal(coldSample.prefillTokensPerSec, 181.8);
    assert.equal(coldSample.decodeMs, 78);
    assert.equal(coldSample.decodeTokensPerSec, 102.5);
    assert.equal(coldSample.endToEndMs, 100);
    assert.equal(coldSample.cpuFallback, false);
    assert.equal(coldSample.earlyEos, false);
    const shortReport = structuredClone(cliEnvelope);
    shortReport.result.metrics.referenceTranscript.output.tokensGenerated = 4;
    const shortSample = extractDopplerSampleFromCliResult(shortReport, { phase: 'warm', maxTokens: 8 });
    assert.equal(shortSample.generatedTokenCount, 4);
    assert.equal(shortSample.generatedTokenIds.length, 8);
    const unreportedPrompt = structuredClone(cliEnvelope);
    delete unreportedPrompt.result.metrics.referenceTranscript.prompt;
    const missingPromptSample = extractDopplerSampleFromCliResult(unreportedPrompt, {
      phase: 'warm', maxTokens: 8, promptTokenIds: [10, 20, 30, 40],
    });
    assert.equal(missingPromptSample.promptTokenIds, null);

    const warmSample = extractDopplerSampleFromCliResult(cliEnvelope, { phase: 'warm', maxTokens: 8 });
    assert.equal(warmSample.modelLoadMs, null);

    // Fallback to metrics.medianPrefillTokensPerSec when timing.prefillTokensPerSec is absent
    const medianFallbackEnvelope = structuredClone(cliEnvelope);
    delete medianFallbackEnvelope.result.timing.prefillTokensPerSec;
    assert.equal(
      extractDopplerSampleFromCliResult(medianFallbackEnvelope, { phase: 'warm', maxTokens: 8 }).prefillTokensPerSec,
      180.0
    );

    // Fallback adapter detection via isFallbackAdapter and SwiftShader description
    assert.equal(detectDopplerFallbackAdapter({ isFallbackAdapter: true }), true);
    assert.equal(
      detectDopplerFallbackAdapter({ adapterInfo: { vendor: 'google', description: 'Google SwiftShader' } }),
      true
    );
    const fallbackEnvelope = structuredClone(cliEnvelope);
    fallbackEnvelope.result.deviceInfo.isFallbackAdapter = true;
    assert.equal(
      extractDopplerSampleFromCliResult(fallbackEnvelope, { phase: 'warm', maxTokens: 8 }).cpuFallback,
      true
    );

    // Fail closed when timing.totalRunMs and metrics.totalRunMs are both missing (never wall-clock fallback)
    const missingTotalEnvelope = structuredClone(cliEnvelope);
    delete missingTotalEnvelope.result.timing.totalRunMs;
    delete missingTotalEnvelope.result.metrics.totalRunMs;
    assert.throws(
      () => extractDopplerSampleFromCliResult(missingTotalEnvelope, { phase: 'warm', maxTokens: 8 }),
      /totalRunMs/
    );

    // Fail closed when referenceTranscript.tokens.ids is missing
    const missingTokensEnvelope = structuredClone(cliEnvelope);
    delete missingTokensEnvelope.result.metrics.referenceTranscript;
    assert.throws(
      () => extractDopplerSampleFromCliResult(missingTokensEnvelope, { phase: 'warm', maxTokens: 8 }),
      /referenceTranscript\.tokens\.ids/
    );
  }

  // -------------------------------------------------------------------------
  // 12. Blockers 2, 3, 4 & real-shaped payload tests (zero synthetic pass fields):
  //     - Missing Doppler deviceInfo -> gpuVerified=false -> physical platform-gap
  //     - llama-server GPU offload log / props parser
  //     - Subprocess warm runner residency (isWarmResident=false -> doppler-warm-not-resident)
  //     - Attached server (--llamacpp-url) and skipped SHA-256 checks -> non-claimable
  //     - Real-shaped llama-server SSE + realistic Doppler bench JSON -> claimable=false
  // -------------------------------------------------------------------------
  {
    // B2: Positive GPU provenance checks for both engines
    assert.equal(detectDopplerGpuEvidence(null).gpuVerified, false);
    assert.equal(detectDopplerGpuEvidence({ adapterInfo: { vendor: 'unknown' } }).gpuVerified, false);
    assert.equal(
      detectDopplerGpuEvidence({ adapterInfo: { vendor: 'apple', architecture: 'apple-m3' } }).gpuVerified,
      true
    );

    assert.equal(parseLlamaServerGpuEvidence('').gpuVerified, false);
    const fullOffloadLlama = parseLlamaServerGpuEvidence('llm_load_tensors: offloaded 33/33 layers to GPU\nggml_metal_init');
    assert.equal(fullOffloadLlama.gpuVerified, true);
    assert.equal(fullOffloadLlama.cpuFallback, false);
    assert.equal(fullOffloadLlama.partialOffload, false);
    assert.equal(fullOffloadLlama.offloadedLayers, 33);
    assert.equal(fullOffloadLlama.totalLayers, 33);

    // Partial offload (1/33 layers to GPU, even with ggml_metal_init present) MUST NOT pass as GPU verified
    const partialOffloadLlama = parseLlamaServerGpuEvidence('ggml_metal_init\nllm_load_tensors: offloaded 1/33 layers to GPU');
    assert.equal(partialOffloadLlama.gpuVerified, false);
    assert.equal(partialOffloadLlama.cpuFallback, true);
    assert.equal(partialOffloadLlama.partialOffload, true);
    assert.equal(partialOffloadLlama.offloadedLayers, 1);
    assert.equal(partialOffloadLlama.totalLayers, 33);

    const cpuOnlyLlama = parseLlamaServerGpuEvidence('llm_load_tensors: offloaded 0/33 layers to GPU');
    assert.equal(cpuOnlyLlama.gpuVerified, false);
    assert.equal(cpuOnlyLlama.cpuFallback, true);
    assert.equal(cpuOnlyLlama.offloadedLayers, 0);
    assert.equal(cpuOnlyLlama.totalLayers, 33);

    // Physical evaluation missing positive GPU provenance -> platform-gap & non-claimable
    const missingGpuEval = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        doppler: { gpuVerified: false },
      })),
    }));
    assert.equal(missingGpuEval.verdict.status, 'platform-gap');
    assert.equal(missingGpuEval.claimGatePassed, false);
    assert.equal(missingGpuEval.claimable, false);
    assert.ok(missingGpuEval.claimGates.failures.includes('gpu-evidence-missing'));

    // B3: Subprocess Doppler runner is explicitly NOT resident-warm
    const subprocessRunner = createSubprocessDopplerRunner({
      modelDir: dopplerModelDir,
      modelId: 'synthetic-small-model',
    });
    assert.equal(subprocessRunner.isWarmResident, false);

    const nonResidentWarmEval = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      executionResidency: { dopplerWarmResident: false, llamacppColdFreshProcessPerPair: true },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 120, 100)),
    }));
    assert.equal(nonResidentWarmEval.verdict.status, 'above-tolerance');
    assert.equal(nonResidentWarmEval.claimGatePassed, false);
    assert.equal(nonResidentWarmEval.claimable, false);
    assert.ok(nonResidentWarmEval.claimGates.failures.includes('doppler-warm-not-resident'));

    // B3-ii: Cold pair missing modelLoadMs or without fresh llama-server -> non-claimable
    const coldNotFreshEval = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      executionResidency: { dopplerWarmResident: true, llamacppColdFreshProcessPerPair: false },
      coldPairs: [makeSyntheticPair(0, 90, 100, { phase: 'cold', doppler: { modelLoadMs: null } })],
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(coldNotFreshEval.claimGatePassed, false);
    assert.equal(coldNotFreshEval.claimable, false);
    assert.ok(coldNotFreshEval.claimGates.failures.includes('llamacpp-cold-not-fresh-process'));
    assert.ok(coldNotFreshEval.claimGates.failures.includes('cold-model-load-missing'));

    // B4: Unmanaged attached server, unmanaged worker & skipped SHA-256 verification -> non-claimable
    for (const [override, expectedFailure] of [
      [{ provenance: { serverManagedByHarness: false, dopplerWorkerManagedByHarness: true, ggufSha256Verified: true, dopplerSha256Verified: true } }, 'unmanaged-attached-llamacpp-server'],
      [{ provenance: { serverManagedByHarness: true, dopplerWorkerManagedByHarness: false, ggufSha256Verified: true, dopplerSha256Verified: true } }, 'unmanaged-doppler-worker'],
      [{ provenance: { serverManagedByHarness: true, dopplerWorkerManagedByHarness: true, ggufSha256Verified: false, dopplerSha256Verified: true } }, 'gguf-sha256-unverified'],
      [{ provenance: { serverManagedByHarness: true, dopplerWorkerManagedByHarness: true, ggufSha256Verified: true, dopplerSha256Verified: false } }, 'doppler-sha256-unverified'],
    ]) {
      const resProv = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
        ...override,
        warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
      }));
      assert.equal(resProv.claimGatePassed, false);
      assert.equal(resProv.claimable, false);
      assert.ok(resProv.claimGates.failures.includes(expectedFailure));
    }

    // Real-shaped llama-server SSE (no synthetic quality_pass/cpu_fallback/backend/nan/inf/end_to_end_ms)
    // + real-shaped Doppler bench JSON (no synthetic qualityPass/nan/inf, and missing deviceInfo)
    const realShapedServer = http.createServer(async (req, res) => {
      if (req.method === 'GET' && req.url === '/health') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok' }));
        return;
      }
      if (req.method === 'GET' && req.url === '/props') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ default_generation_settings: { n_ctx: 4096 } }));
        return;
      }
      let rawBody = '';
      for await (const chunk of req) rawBody += chunk;
      if (req.method === 'POST' && req.url === '/completion') {
        const parsedReq = rawBody ? JSON.parse(rawBody) : {};
        assert.equal(parsedReq.cache_prompt, false);
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.write(`data: ${JSON.stringify({ content: 'a', tokens: [101], stop: false })}\n\n`);
        res.write(`data: ${JSON.stringify({
          content: ' b c d',
          tokens: [102, 103, 104],
          stop: true,
          stop_type: 'limit',
          timings: {
            prompt_ms: 20,
            prompt_per_second: 200,
            predicted_ms: 80,
            predicted_per_second: 50,
          },
        })}\n\n`);
        res.end();
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise((resolve) => realShapedServer.listen(0, '127.0.0.1', resolve));
    try {
      const addr = realShapedServer.address();
      const client = createLlamaServerClient(`http://127.0.0.1:${addr.port}`);
      const llamaSample = await client.complete([10, 20, 30, 40], { maxTokens: 4, seed: 0 });
      assert.equal(llamaSample.timingBoundary, 'engine-internal-prefill-plus-decode');
      assert.equal(llamaSample.endToEndMs, 100);
      assert.equal(llamaSample.qualityPass, null);
      assert.equal(llamaSample.logitFinitenessVerified, false);
      assert.equal(llamaSample.gpuVerified, false);
      const aggregateOnly = await client.complete([10, 20, 30, 40], {
        maxTokens: 4, seed: 0, spawnedGpuEvidence: { gpuVerified: true },
      });
      assert.equal(aggregateOnly.gpuVerified, false);

      const realisticDopplerOutputNoDevice = {
        ok: true,
        surface: 'node',
        result: {
          output: 'a b c d',
          timing: { prefillMs: 18, decodeMs: 72, totalRunMs: 90, firstTokenMs: 22 },
          metrics: {
            medianPrefillTokensPerSec: 222.2,
            decodeTokensPerSec: 55.5,
            totalRunMs: 90,
            referenceTranscript: {
              prompt: { ids: [10, 20, 30, 40] },
              tokens: { ids: [101, 102, 103, 104] },
              output: { stopReason: 'max_tokens', tokensGenerated: 4 },
            },
          },
        },
      };
      const dopplerSample = extractDopplerSampleFromCliResult(realisticDopplerOutputNoDevice, {
        phase: 'warm',
        maxTokens: 4,
      });
      assert.equal(dopplerSample.gpuVerified, false);
      assert.equal(dopplerSample.qualityPass, null);
      assert.equal(dopplerSample.logitFinitenessVerified, false);

      const realShapedEval = evaluateGoal5NativeLlamaCpp({
        evidenceMode: 'physical',
        cell: makeCell(ggufSha),
        provenance: { serverManagedByHarness: false, ggufSha256Verified: true, dopplerSha256Verified: true },
        executionResidency: { dopplerWarmResident: false, llamacppColdFreshProcessPerPair: false },
        sharedContract: { warmPairs: 6 },
        warmPairs: Array.from({ length: 6 }, (_, i) => ({
          phase: 'warm',
          pairIndex: i,
          order: i % 2 === 0 ? 'AB' : 'BA',
          promptTokenIds: [10, 20, 30, 40],
          requestedMaxTokens: 4,
          doppler: dopplerSample,
          llamacpp: llamaSample,
        })),
      });
      assert.equal(realShapedEval.claimGatePassed, false);
      assert.equal(realShapedEval.claimable, false);
      assert.equal(realShapedEval.verdict.status, 'platform-gap');
      assert.ok(realShapedEval.claimGates.failures.includes('gpu-evidence-missing'));
      assert.ok(realShapedEval.claimGates.failures.includes('quality-evidence-missing'));
      assert.ok(realShapedEval.claimGates.failures.includes('numeric-telemetry-unverified'));
      assert.ok(realShapedEval.claimGates.failures.includes('doppler-warm-not-resident'));
      assert.ok(realShapedEval.claimGates.failures.includes('unmanaged-attached-llamacpp-server'));

      // B4 end-to-end through runGoal5NativeComparison: attached URL + verifyGgufSha256=false + verifyDopplerSha256=false
      const skippedShaReport = await runGoal5NativeComparison({
        cell: makeCell('d'.repeat(64), { doppler: { artifactSha256: 'e'.repeat(64) } }),
        llamacppUrl: `http://127.0.0.1:${addr.port}`,
        ggufPath,
        dopplerModelDir,
        verifyGgufSha256: false,
        verifyDopplerSha256: false,
        coldPairs: 0,
        warmupPairs: 0,
        warmPairs: 0,
        preflightOnly: true,
      });
      assert.equal(skippedShaReport.provenance.serverManagedByHarness, false);
      assert.equal(skippedShaReport.provenance.ggufSha256Verified, false);
      assert.equal(skippedShaReport.provenance.dopplerSha256Verified, false);
      assert.equal(skippedShaReport.claimable, false);

      // Item 4: Spawned llama-server that never turns healthy MUST be killed cleanly (no orphan PID)
      const orphanPidFile = path.join(tempRoot, 'never-healthy.pid');
      const neverHealthyBin = path.join(tempRoot, 'never-healthy-llama-server');
      await fs.writeFile(
        neverHealthyBin,
        `#!/bin/sh\necho $$ > "${orphanPidFile}"\nexec /bin/sleep 60\n`,
        { mode: 0o755 }
      );
      await assert.rejects(
        () => runGoal5NativeComparison({
          cell: makeCell(ggufSha),
          evidenceMode: 'mock',
          llamaServerPath: neverHealthyBin,
          ggufPath,
          dopplerModelDir,
          port: 1,
          healthTimeoutMs: 150,
          dopplerRunner: {
            async tokenize() { return [10, 20]; },
            async run() { throw new Error('must not run'); },
          },
        }),
        /readiness timeout/
      );
      const orphanPid = Number((await fs.readFile(orphanPidFile, 'utf8')).trim());
      assert.ok(Number.isInteger(orphanPid) && orphanPid > 0, 'spawned script must have recorded its PID');
      assert.throws(() => process.kill(orphanPid, 0), { code: 'ESRCH' });
    } finally {
      await new Promise((resolve) => realShapedServer.close(resolve));
    }
  }

  // -------------------------------------------------------------------------
  // 13. Resident Doppler worker pure helpers, tamper-proof cold/warm derivation,
  //     symmetric cold/warm process lifecycle, post-timed logit audit, & orphan guard
  // -------------------------------------------------------------------------
  {
    // 13a. Pure worker helpers (zero GPU)
    assert.equal(parseWorkerProtocolLine('noisy stdout log line'), null);
    assert.deepEqual(
      parseWorkerProtocolLine(formatWorkerProtocolLine({ id: 7, ok: true }).trim()),
      { id: 7, ok: true }
    );
    assert.throws(() => parseWorkerProtocolLine(`${WORKER_PROTOCOL_PREFIX}{broken`));

    const finiteAudit = auditLogitsFloat32Array(new Float32Array([0.1, -1.5, 42.0]));
    assert.deepEqual(finiteAudit, { elementCount: 3, nanCount: 0, infCount: 0, allFinite: true });
    const nanAudit = auditLogitsFloat32Array(new Float32Array([1.0, Number.NaN, -0.5, Number.NaN]));
    assert.deepEqual(nanAudit, { elementCount: 4, nanCount: 2, infCount: 0, allFinite: false });
    const infAudit = auditLogitsFloat32Array(new Float32Array([Number.POSITIVE_INFINITY, 0, Number.NEGATIVE_INFINITY]));
    assert.deepEqual(infAudit, { elementCount: 3, nanCount: 0, infCount: 2, allFinite: false });
    assert.throws(() => auditLogitsFloat32Array([1, 2, 3]), /Float32Array/);

    const formattedWorkerRun = formatWorkerRunResult({
      output: 'hello',
      promptTokenIds: [10, 20],
      tokenIds: [101, 102, 103, 104],
      phase: {
        totalMs: 92,
        ttftMs: 21,
        prefillMs: 18,
        decodeMs: 74,
        prefillTokensPerSec: 111.1,
        decodeTokensPerSec: 54.0,
        stopReason: 'max_tokens',
      },
    }, {
      modelLoadMs: 250,
      deviceInfo: { adapterInfo: { vendor: 'apple', architecture: 'apple-m3' } },
      phase: 'cold',
      maxTokens: 4,
      workerPid: 9999,
      loadCount: 1,
      runCount: 1,
    });
    assert.equal(formattedWorkerRun.pid, 9999);
    assert.equal(formattedWorkerRun.loadCount, 1);
    assert.equal(formattedWorkerRun.result.timing.totalRunMs, 92);
    assert.equal(formattedWorkerRun.result.timing.modelLoadMs, 250);
    assert.deepEqual(formattedWorkerRun.result.metrics.referenceTranscript.tokens.ids, [101, 102, 103, 104]);
    assert.throws(
      () => formatWorkerRunResult({ output: '', tokenIds: [1], phase: { totalMs: null } }, { phase: 'warm' }),
      /totalMs/
    );

    // 13b. Derived coldBoundariesMatched & harness-measured warm residency tamper tests
    assert.equal(
      validateColdSpanRecord({
        steps: [...GOAL5_COLD_SPAN_STEPS],
        timestampsMs: { 'process-start': 10, 'model-load': 5, ready: 20, 'first-request': 30 },
      }).valid,
      false
    );
    // Zero-duration degenerate coldSpan stub (0, 0, 0, 0) MUST be rejected
    assert.equal(
      validateColdSpanRecord({
        steps: [...GOAL5_COLD_SPAN_STEPS],
        timestampsMs: { 'process-start': 0, 'model-load': 0, ready: 0, 'first-request': 0 },
      }).valid,
      false
    );

    // Caller setting coldBoundariesMatched=true with mismatched spans MUST still be rejected
    const forgedColdSpanLabels = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: [makeSyntheticPair(0, 85, 100, { phase: 'cold' })],
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
      executionResidency: {
        dopplerWarmResident: true,
        llamacppColdFreshProcessPerPair: true,
        dopplerColdFreshProcessPerPair: true,
        coldBoundariesMatched: true,
        coldBoundaries: {
          dopplerSpan: 'initializeInference-only',
          llamacppSpan: 'process-spawn-to-health',
        },
        harnessWarmResidency: {
          observedPids: [4242],
          harnessSpawnCount: 1,
          harnessInitCount: 1,
          allProcessAliveDuringWarm: true,
          workerPidMatchesHarnessPid: true,
        },
      },
    }));
    assert.equal(forgedColdSpanLabels.executionResidency.coldBoundariesMatched, false);
    assert.equal(forgedColdSpanLabels.claimable, false);
    assert.ok(forgedColdSpanLabels.claimGates.failures.includes('cold-boundary-unmatched'));

    // Caller setting coldBoundariesMatched=true with missing/non-monotonic cold step timestamps MUST be rejected
    const badColdStepTimestamps = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: [makeSyntheticPair(0, 85, 100, {
        phase: 'cold',
        doppler: {
          coldSpan: {
            steps: [...GOAL5_COLD_SPAN_STEPS],
            timestampsMs: { 'process-start': 100, 'model-load': 50, ready: 120, 'first-request': 200 },
          },
        },
      })],
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(badColdStepTimestamps.executionResidency.coldBoundariesMatched, false);
    assert.equal(badColdStepTimestamps.claimable, false);
    assert.ok(badColdStepTimestamps.claimGates.failures.includes('cold-boundary-unmatched'));

    // Worker self-reporting loadCount=1 when harnessSpawnCount > 1 OR PID changes mid-warm OR loadCount !== 1 -> rejected
    const multiSpawnWarm = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
      executionResidency: {
        dopplerWarmResident: true,
        llamacppColdFreshProcessPerPair: true,
        dopplerColdFreshProcessPerPair: true,
        coldBoundaries: { dopplerSpan: SYMMETRIC_COLD_SPAN_LABEL, llamacppSpan: SYMMETRIC_COLD_SPAN_LABEL },
        harnessWarmResidency: {
          observedPids: [4242],
          harnessSpawnCount: 2,
          harnessInitCount: 2,
          allProcessAliveDuringWarm: true,
          workerPidMatchesHarnessPid: true,
        },
      },
    }));
    assert.equal(multiSpawnWarm.executionResidency.dopplerWarmResident, false);
    assert.equal(multiSpawnWarm.claimable, false);
    assert.ok(multiSpawnWarm.claimGates.failures.includes('doppler-warm-not-resident'));

    const pidFlipWarm = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        doppler: { workerPid: i === 3 ? 9999 : 4242, harnessPid: 4242, loadCount: 1 },
      })),
    }));
    assert.equal(pidFlipWarm.executionResidency.dopplerWarmResident, false);
    assert.ok(pidFlipWarm.claimGates.failures.includes('doppler-warm-not-resident'));

    const reloadMidWarm = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        doppler: { workerPid: 4242, harnessPid: 4242, loadCount: i === 4 ? 2 : 1 },
      })),
    }));
    assert.equal(reloadMidWarm.executionResidency.dopplerWarmResident, false);
    assert.ok(reloadMidWarm.claimGates.failures.includes('doppler-warm-not-resident'));

    // Omitted per-pair workerPid/harnessPid/loadCount on warm pairs MUST fail doppler-warm-not-resident (no length===0 bypass)
    const omittedWarmPerPairEvidence = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        doppler: { workerPid: null, harnessPid: null, loadCount: null },
      })),
    }));
    assert.equal(omittedWarmPerPairEvidence.executionResidency.dopplerWarmResident, false);
    assert.equal(omittedWarmPerPairEvidence.claimable, false);
    assert.ok(omittedWarmPerPairEvidence.claimGates.failures.includes('doppler-warm-not-resident'));

    // Duplicate cold Doppler PIDs across cold pairs -> fails doppler-cold-not-fresh-process
    const duplicateColdPids = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: [
        makeSyntheticPair(0, 85, 100, { phase: 'cold', doppler: { workerPid: 5000, harnessPid: 5000 } }),
        makeSyntheticPair(1, 85, 100, { phase: 'cold', doppler: { workerPid: 5000, harnessPid: 5000 } }),
      ],
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(duplicateColdPids.executionResidency.dopplerColdFreshProcessPerPair, false);
    assert.equal(duplicateColdPids.claimable, false);
    assert.ok(duplicateColdPids.claimGates.failures.includes('doppler-cold-not-fresh-process'));

    // Cold Doppler PID reusing warm worker PID (4242) -> fails doppler-cold-not-fresh-process
    const coldReusesWarmPid = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: [
        makeSyntheticPair(0, 85, 100, { phase: 'cold', doppler: { workerPid: 4242, harnessPid: 4242 } }),
      ],
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(coldReusesWarmPid.executionResidency.dopplerColdFreshProcessPerPair, false);
    assert.equal(coldReusesWarmPid.claimable, false);
    assert.ok(coldReusesWarmPid.claimGates.failures.includes('doppler-cold-not-fresh-process'));

    // Probe Q2: all-pairs logit-finiteness gate MUST reject unaudited cold pairs even when warm pairs are verified
    const unauditedColdDoppler = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        phase: 'cold',
        doppler: { nanLogitCount: null, infLogitCount: null, logitFinitenessVerified: false },
      })),
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(unauditedColdDoppler.claimable, false);
    assert.equal(unauditedColdDoppler.claimGatePassed, false);
    assert.ok(unauditedColdDoppler.claimGates.failures.includes('numeric-telemetry-unverified'));
    assert.equal(unauditedColdDoppler.numericTelemetry.dopplerLogitFinitenessVerified, false);
    assert.equal(unauditedColdDoppler.numericTelemetry.llamacppLogitFinitenessVerified, true);
    assert.equal(unauditedColdDoppler.numericTelemetry.byPhase.cold.dopplerLogitFinitenessVerified, false);
    assert.equal(unauditedColdDoppler.numericTelemetry.byPhase.warm.dopplerLogitFinitenessVerified, true);

    // Forged logitFinitenessVerified=true with null counts on cold Doppler MUST still fail closed
    const forgedColdDopplerFlag = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        phase: 'cold',
        doppler: { nanLogitCount: null, infLogitCount: null, logitFinitenessVerified: true },
      })),
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(forgedColdDopplerFlag.claimable, false);
    assert.ok(forgedColdDopplerFlag.claimGates.failures.includes('numeric-telemetry-unverified'));
    assert.equal(forgedColdDopplerFlag.numericTelemetry.byPhase.cold.dopplerLogitFinitenessVerified, false);

    // Unaudited cold llama.cpp pairs MUST also fail all-pairs logit-finiteness gate
    const unauditedColdLlama = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, {
        phase: 'cold',
        llamacpp: { nanLogitCount: null, infLogitCount: null, logitFinitenessVerified: false },
      })),
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(unauditedColdLlama.claimable, false);
    assert.ok(unauditedColdLlama.claimGates.failures.includes('numeric-telemetry-unverified'));
    assert.equal(unauditedColdLlama.numericTelemetry.llamacppLogitFinitenessVerified, false);
    assert.equal(unauditedColdLlama.numericTelemetry.byPhase.cold.llamacppLogitFinitenessVerified, false);
    assert.equal(unauditedColdLlama.numericTelemetry.byPhase.warm.llamacppLogitFinitenessVerified, true);

    // Positive control: all 6 cold + 6 warm pairs audited -> claimable=true and both phases verified
    const allPhasesAudited = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
      coldPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100, { phase: 'cold' })),
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 85, 100)),
    }));
    assert.equal(allPhasesAudited.claimable, true);
    assert.deepEqual(allPhasesAudited.claimGates.failures, []);
    assert.equal(allPhasesAudited.numericTelemetry.dopplerLogitFinitenessVerified, true);
    assert.equal(allPhasesAudited.numericTelemetry.llamacppLogitFinitenessVerified, true);
    assert.equal(allPhasesAudited.numericTelemetry.byPhase.cold.dopplerLogitFinitenessVerified, true);
    assert.equal(allPhasesAudited.numericTelemetry.byPhase.warm.dopplerLogitFinitenessVerified, true);

    // 13c. Real spawned Node JSON-lines resident worker + real spawned mock llama-server
    const workerEventsLog = path.join(tempRoot, 'worker-events.ndjson');
    const fakeWorkerPath = path.join(tempRoot, 'fake-doppler-worker.js');
    await fs.writeFile(fakeWorkerPath, [
      'import fs from "node:fs";',
      'import readline from "node:readline";',
      `const PREFIX = ${JSON.stringify(WORKER_PROTOCOL_PREFIX)};`,
      `const LOG_PATH = ${JSON.stringify(workerEventsLog)};`,
      'let loadCount = 0;',
      'let runCount = 0;',
      'function writeFrame(obj) { process.stdout.write(PREFIX + JSON.stringify(obj) + "\\n"); }',
      'function logEvent(evt) { fs.appendFileSync(LOG_PATH, JSON.stringify({ ts: Date.now(), pid: process.pid, ...evt }) + "\\n"); }',
      'process.stdout.write("[noise] worker booted on stdout\\n");',
      'const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });',
      'for await (const raw of rl) {',
      '  const line = raw.trim();',
      '  if (!line) continue;',
      '  const msg = JSON.parse(line);',
      '  logEvent({ cmd: msg.cmd, phase: msg.phase ?? null });',
      '  if (msg.cmd === "init") {',
      '    loadCount = 1;',
      '    writeFrame({ id: msg.id, ok: true, pid: process.pid, loadCount, modelLoadMs: 35, deviceInfo: { adapterInfo: { vendor: "apple", architecture: "apple-m3" } } });',
      '  } else if (msg.cmd === "tokenize") {',
      '    writeFrame({ id: msg.id, ok: true, pid: process.pid, promptTokenIds: [10, 20, 30, 40] });',
      '  } else if (msg.cmd === "run") {',
      '    runCount += 1;',
      '    if (process.env.GOAL5_FAKE_INTERRUPT && msg.phase === "warm" && runCount === 3) {',
      '      writeFrame({ id: msg.id, ok: false, error: "synthetic worker failure" }); continue;',
      '    }',
      '    const tokens = Array.from({ length: msg.maxTokens }, (_, i) => 100 + i);',
      '    writeFrame({',
      '      id: msg.id, ok: true, pid: process.pid, loadCount, runCount,',
      '      result: {',
      '        output: "ok",',
      '        deviceInfo: { adapterInfo: { vendor: "apple", architecture: "apple-m3" } },',
      '        timing: { modelLoadMs: msg.phase === "cold" ? 35 : null, firstTokenMs: 18, prefillMs: 15, prefillTokensPerSec: 266.7, decodeMs: 75, decodeTokensPerSec: 106.7, totalRunMs: 90 },',
      '        metrics: { totalRunMs: 90, medianPrefillTokensPerSec: 266.7, decodeTokensPerSec: 106.7, referenceTranscript: { prompt: { ids: [10, 20, 30, 40] }, tokens: { ids: tokens }, output: { tokensGenerated: tokens.length, stopReason: "max_tokens" } } },',
      '      },',
      '    });',
      '  } else if (msg.cmd === "auditLogits") {',
      '    const mode = process.env.GOAL5_FAKE_AUDIT_MODE || "match";',
      '    const isColdOnlyDiverge = mode === "cold-diverge" && runCount === 1;',
      '    const isColdOnlyNan = mode === "cold-nan" && runCount === 1;',
      '    const tokens = (mode === "diverge" || isColdOnlyDiverge)',
      '      ? Array.from({ length: msg.maxTokens }, (_, i) => 900 + i)',
      '      : Array.from({ length: msg.maxTokens }, (_, i) => 100 + i);',
      '    const nanLogitCount = (mode === "nan" || isColdOnlyNan) ? 2 : 0;',
      '    const infLogitCount = mode === "inf" ? 3 : 0;',
      '    writeFrame({ id: msg.id, ok: true, pid: process.pid, generatedTokenIds: tokens, nanLogitCount, infLogitCount, stepsAudited: tokens.length, logitFinitenessVerified: true, auditMode: "post-timed-separate-pass" });',
      '  } else if (msg.cmd === "shutdown") {',
      '    writeFrame({ id: msg.id, ok: true, pid: process.pid });',
      '    process.exit(0);',
      '  }',
      '}',
    ].join('\n'));

    const fakeManagedLlamaPath = path.join(tempRoot, 'fake-managed-llama-server.js');
    await fs.writeFile(fakeManagedLlamaPath, [
      `#!${process.execPath}`,
      'import http from "node:http";',
      'import fs from "node:fs";',
      'if (process.env.GOAL5_FAKE_INTERRUPT) fs.writeFileSync(process.env.GOAL5_FAKE_INTERRUPT, String(process.pid));',
      'const portIdx = process.argv.indexOf("--port");',
      'const port = Number(process.argv[portIdx + 1]);',
      'process.stderr.write("ggml_metal_init\\nllm_load_tensors: offloaded 33/33 layers to GPU\\n");',
      'const server = http.createServer(async (req, res) => {',
      '  if (req.method === "GET" && req.url === "/health") { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ status: "ok" })); return; }',
      '  if (req.method === "GET" && req.url === "/props") { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ backend: "metal", n_gpu_layers: 99 })); return; }',
      '  let raw = ""; for await (const c of req) raw += c; const body = raw ? JSON.parse(raw) : {};',
      '  if (req.method === "POST" && req.url === "/tokenize") { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ tokens: [10, 20, 30, 40] })); return; }',
      '  if (req.method === "POST" && req.url === "/completion") {',
      '    const toks = Array.from({ length: body.n_predict }, (_, i) => 100 + i);',
      '    res.writeHead(200, { "content-type": "text/event-stream" });',
      '    res.write("data: " + JSON.stringify({ content: "ok", tokens: toks, stop: true, stop_type: "limit", timings: { prompt_ms: 20, prompt_per_second: 200, predicted_ms: 80, predicted_per_second: 100 } }) + "\\n\\n");',
      '    res.end(); return;',
      '  }',
      '  res.writeHead(404); res.end();',
      '});',
      'process.on("SIGTERM", () => { server.close(() => process.exit(0)); });',
      'server.listen(port, "127.0.0.1");',
    ].join('\n'), { mode: 0o755 });

    const managedPort = await allocateEphemeralPort();
    const residentReport = await runGoal5NativeComparison({
      cell: makeCell(ggufSha),
      dopplerMode: 'resident',
      dopplerWorkerPath: fakeWorkerPath,
      llamaServerPath: fakeManagedLlamaPath,
      port: managedPort,
      ggufPath,
      dopplerModelDir,
      maxTokens: 4,
      coldPairs: 2,
      warmupPairs: 1,
      warmPairs: 6,
      auditDopplerLogits: true,
      expectedTokenIds: [100, 101, 102, 103],
    });

    // B4 guard: custom --doppler-worker forces mock + unmanaged-doppler-worker + claimable=false
    assert.equal(residentReport.evidenceMode, 'mock');
    assert.equal(residentReport.provenance.dopplerWorkerManagedByHarness, false);
    assert.equal(residentReport.claimGatePassed, false);
    assert.equal(residentReport.claimable, false);
    assert.ok(residentReport.claimGates.failures.includes('unmanaged-doppler-worker'));

    // Resident warm lifecycle: all 6 warm pairs served by SAME workerPid === harnessPid, loadCount === 1, runCount increments
    const warmPids = residentReport.rawSamples.warm.map((p) => p.doppler.workerPid);
    const warmHarnessPids = residentReport.rawSamples.warm.map((p) => p.doppler.harnessPid);
    const warmRunCounts = residentReport.rawSamples.warm.map((p) => p.doppler.runCount);
    assert.equal(new Set(warmPids).size, 1);
    assert.deepEqual(warmPids, warmHarnessPids);
    assert.deepEqual(residentReport.rawSamples.warm.map((p) => p.doppler.loadCount), [1, 1, 1, 1, 1, 1]);
    assert.deepEqual(warmRunCounts, [2, 3, 4, 5, 6, 7]);
    assert.equal(residentReport.executionResidency.dopplerWarmResident, true);
    assert.equal(residentReport.executionResidency.harnessWarmResidency.verified, true);
    assert.equal(residentReport.executionResidency.harnessWarmResidency.harnessSpawnCount, 1);
    assert.equal(residentReport.executionResidency.harnessWarmResidency.harnessInitCount, 1);
    assert.equal(residentReport.claimGates.warmBoundariesMatched, true);
    for (const { doppler, llamacpp } of residentReport.rawSamples.warm) {
      assert.equal(doppler.timingBoundary, GOAL5_WARM_TIMING_BOUNDARY);
      assert.equal(llamacpp.timingBoundary, GOAL5_WARM_TIMING_BOUNDARY);
      assert.equal(doppler.reportedTimingBoundary, 'engine-internal-prefill-plus-decode');
      assert.equal(doppler.reportedEndToEndMs, 90);
    }

    // Cold lifecycle: cold pairs 0 and 1 have distinct workerPids different from warm workerPid, symmetric cold spans validated
    const coldPid0 = residentReport.rawSamples.cold[0].doppler.workerPid;
    const coldPid1 = residentReport.rawSamples.cold[1].doppler.workerPid;
    assert.notEqual(coldPid0, coldPid1);
    assert.notEqual(coldPid0, warmPids[0]);
    assert.notEqual(coldPid1, warmPids[0]);
    assert.equal(residentReport.executionResidency.coldBoundariesMatched, true);
    assert.equal(residentReport.executionResidency.coldBoundaries.validationErrors.length, 0);
    assert.equal(validateColdSpanRecord(residentReport.rawSamples.cold[0].doppler.coldSpan).valid, true);
    assert.equal(validateColdSpanRecord(residentReport.rawSamples.cold[0].llamacpp.coldSpan).valid, true);

    // Post-timed auditLogits: ran strictly AFTER each cold request AND strictly AFTER all 6 warm runs
    const loggedEvents = (await fs.readFile(workerEventsLog, 'utf8'))
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
    for (const coldPid of [coldPid0, coldPid1]) {
      const coldPidEvents = loggedEvents.filter((evt) => evt.pid === coldPid);
      assert.deepEqual(
        coldPidEvents.map((evt) => evt.cmd),
        ['init', 'run', 'auditLogits', 'shutdown']
      );
      assert.equal(coldPidEvents[1].phase, 'cold');
    }
    const warmPidEvents = loggedEvents.filter((evt) => evt.pid === warmPids[0]);
    const lastWarmRunIdx = warmPidEvents.reduce((acc, evt, idx) => (evt.cmd === 'run' && evt.phase === 'warm' ? idx : acc), -1);
    const warmAuditIdx = warmPidEvents.findIndex((evt) => evt.cmd === 'auditLogits');
    assert.ok(lastWarmRunIdx >= 0 && warmAuditIdx > lastWarmRunIdx, 'warm auditLogits must execute strictly after all timed warm runs');
    assert.equal(residentReport.dopplerLogitAudit.executedAfterWarmPairs, true);
    assert.equal(residentReport.dopplerLogitAudit.tokenIdsMatchedAllWarmPairs, true);
    assert.equal(residentReport.dopplerLogitAudit.coldAudits.length, 2);
    assert.equal(residentReport.dopplerLogitAudit.coldAudits.every((entry) => entry.executedAfterColdRequest && entry.tokenIdsMatchedColdPair && entry.logitFinitenessVerified), true);
    assert.equal(residentReport.dopplerLogitAudit.coldLogitFinitenessVerified, true);
    assert.equal(residentReport.dopplerLogitAudit.warmLogitFinitenessVerified, true);
    assert.equal(residentReport.dopplerLogitAudit.logitFinitenessVerified, true);
    assert.equal(residentReport.numericTelemetry.byPhase.cold.dopplerLogitFinitenessVerified, true);
    assert.equal(residentReport.numericTelemetry.byPhase.warm.dopplerLogitFinitenessVerified, true);
    assert.equal(residentReport.numericTelemetry.dopplerLogitFinitenessVerified, true);
    assert.equal(residentReport.rawSamples.cold[0].doppler.logitAuditMode, 'post-timed-separate-pass');
    assert.equal(residentReport.rawSamples.cold[1].doppler.logitAuditMode, 'post-timed-separate-pass');
    assert.equal(residentReport.rawSamples.cold[0].doppler.requestTelemetry, undefined);
    assert.equal(residentReport.rawSamples.warm[0].llamacpp.requestTelemetry, undefined);
    assert.equal(residentReport.claimGates.requestTelemetryVerified, false);
    assert.equal(residentReport.claimGates.numericTelemetryVerified, false);
    assert.equal(residentReport.claimGates.phaseTimingsMatched, false);

    // A runtime failure must exit nonzero even with --record-gap, write the same
    // receipt to stdout and disk, and leave neither managed process running.
    const failureFile = path.join(tempRoot, 'interrupted.json');
    const serverPidFile = path.join(tempRoot, 'interrupted-server.pid');
    const failureCell = path.join(tempRoot, 'interrupted-cell.json');
    await fs.writeFile(failureCell, JSON.stringify({ cell: makeCell(ggufSha) }));
    const failurePort = await allocateEphemeralPort();
    let failureStdout;
    await assert.rejects(() => execFileAsync(process.execPath, [
      path.resolve('tools/compare-native-llamacpp.js'),
      '--cell', failureCell, '--llama-server', fakeManagedLlamaPath, '--port', String(failurePort),
      '--doppler-worker', fakeWorkerPath, '--gguf', ggufPath, '--doppler-model-dir', dopplerModelDir,
      '--max-tokens', '4', '--cold-pairs', '1', '--warmup-pairs', '1', '--warm-pairs', '6',
      '--out', failureFile, '--record-gap',
    ], { env: { ...process.env, GOAL5_FAKE_INTERRUPT: serverPidFile } }), (error) => {
      failureStdout = error.stdout;
      return error.code === 1;
    });
    const interrupted = JSON.parse(await fs.readFile(failureFile, 'utf8'));
    assert.deepEqual(JSON.parse(failureStdout), interrupted);
    assert.equal(interrupted.verdict.status, 'platform-gap');
    assert.equal(interrupted.claimable, false);
    assert.equal(interrupted.failure.message, 'synthetic worker failure');
    assert.equal(interrupted.failure.phase, 'warm');
    assert.equal(interrupted.failure.pairIndex, 1);
    assert.equal(interrupted.failure.order, 'BA');
    assert.equal(interrupted.failure.engine, 'doppler');
    assert.deepEqual(interrupted.failure.completedArms.llamacpp.generatedTokenIds, [100, 101, 102, 103]);
    assert.equal(interrupted.rawSamples.cold.length, 1);
    assert.equal(interrupted.dopplerLogitAudit.coldAudits.length, 1);
    assert.equal(interrupted.rawSamples.warmup.length, 1);
    assert.equal(interrupted.rawSamples.warm.length, 1);
    const serverPid = Number(await fs.readFile(serverPidFile, 'utf8'));
    const workerPid = interrupted.rawSamples.warm[0].doppler.workerPid;
    for (const pid of [serverPid, workerPid]) {
      assert.ok(Number.isInteger(pid) && pid > 0);
      assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
    }

    // Post-timed auditLogits divergence + NaN + Inf checks against loopback mock server
    const auditMockServer = await startMockLlamaServer({
      tokenize: () => [10, 20, 30, 40],
      complete: (_idx, body) => ({
        tokens: Array.from({ length: body.n_predict }, (_, i) => 100 + i),
        endToEndMs: 100,
        promptMs: 20,
        predictedMs: 80,
      }),
    });
    const prevAuditMode = process.env.GOAL5_FAKE_AUDIT_MODE;
    try {
      process.env.GOAL5_FAKE_AUDIT_MODE = 'diverge';
      const divergeReport = await runGoal5NativeComparison({
        cell: makeCell(ggufSha),
        dopplerMode: 'resident',
        dopplerWorkerPath: fakeWorkerPath,
        llamacppUrl: auditMockServer.baseUrl,
        ggufPath,
        dopplerModelDir,
        maxTokens: 4,
        coldPairs: 0,
        warmupPairs: 0,
        warmPairs: 2,
        auditDopplerLogits: true,
      });
      assert.equal(divergeReport.dopplerLogitAudit.tokenIdsMatchedAllWarmPairs, false);
      assert.equal(divergeReport.numericTelemetry.dopplerLogitFinitenessVerified, false);
      assert.ok(divergeReport.claimGates.failures.includes('numeric-telemetry-unverified'));

      process.env.GOAL5_FAKE_AUDIT_MODE = 'nan';
      const nanAuditReport = await runGoal5NativeComparison({
        cell: makeCell(ggufSha),
        dopplerMode: 'resident',
        dopplerWorkerPath: fakeWorkerPath,
        llamacppUrl: auditMockServer.baseUrl,
        ggufPath,
        dopplerModelDir,
        maxTokens: 4,
        coldPairs: 0,
        warmupPairs: 0,
        warmPairs: 2,
        auditDopplerLogits: true,
      });
      assert.equal(nanAuditReport.anomalies.nanLogitCount, 2);
      assert.equal(nanAuditReport.verdict.status, 'quality-gate-failed');
      assert.deepEqual(nanAuditReport.verdict.failingEngines, ['doppler']);

      process.env.GOAL5_FAKE_AUDIT_MODE = 'cold-diverge';
      const coldDivergeReport = await runGoal5NativeComparison({
        cell: makeCell(ggufSha),
        dopplerMode: 'resident',
        dopplerWorkerPath: fakeWorkerPath,
        llamacppUrl: auditMockServer.baseUrl,
        ggufPath,
        dopplerModelDir,
        maxTokens: 4,
        coldPairs: 1,
        warmupPairs: 0,
        warmPairs: 2,
        auditDopplerLogits: true,
      });
      assert.equal(coldDivergeReport.dopplerLogitAudit.warmLogitFinitenessVerified, true);
      assert.equal(coldDivergeReport.dopplerLogitAudit.coldLogitFinitenessVerified, false);
      assert.equal(coldDivergeReport.dopplerLogitAudit.logitFinitenessVerified, false);
      assert.equal(coldDivergeReport.numericTelemetry.byPhase.warm.dopplerLogitFinitenessVerified, true);
      assert.equal(coldDivergeReport.numericTelemetry.byPhase.cold.dopplerLogitFinitenessVerified, false);
      assert.equal(coldDivergeReport.numericTelemetry.dopplerLogitFinitenessVerified, false);
      assert.ok(coldDivergeReport.claimGates.failures.includes('numeric-telemetry-unverified'));

      process.env.GOAL5_FAKE_AUDIT_MODE = 'cold-nan';
      const coldNanReport = await runGoal5NativeComparison({
        cell: makeCell(ggufSha),
        dopplerMode: 'resident',
        dopplerWorkerPath: fakeWorkerPath,
        llamacppUrl: auditMockServer.baseUrl,
        ggufPath,
        dopplerModelDir,
        maxTokens: 4,
        coldPairs: 1,
        warmupPairs: 0,
        warmPairs: 2,
        auditDopplerLogits: true,
      });
      assert.equal(coldNanReport.anomalies.nanLogitCount, 2);
      assert.equal(coldNanReport.verdict.status, 'quality-gate-failed');
      assert.deepEqual(coldNanReport.verdict.failingEngines, ['doppler']);

      process.env.GOAL5_FAKE_AUDIT_MODE = 'inf';
      const infAuditReport = await runGoal5NativeComparison({
        cell: makeCell(ggufSha),
        dopplerMode: 'resident',
        dopplerWorkerPath: fakeWorkerPath,
        llamacppUrl: auditMockServer.baseUrl,
        ggufPath,
        dopplerModelDir,
        maxTokens: 4,
        coldPairs: 0,
        warmupPairs: 0,
        warmPairs: 2,
        auditDopplerLogits: true,
      });
      assert.equal(infAuditReport.anomalies.infLogitCount, 3);
      assert.equal(infAuditReport.verdict.status, 'quality-gate-failed');
      assert.deepEqual(infAuditReport.verdict.failingEngines, ['doppler']);

      // Never-ready spawned Doppler worker MUST be killed cleanly on init timeout (zero orphan PID)
      const neverReadyWorkerPidFile = path.join(tempRoot, 'never-ready-worker.pid');
      const neverReadyWorkerPath = path.join(tempRoot, 'never-ready-doppler-worker.js');
      await fs.writeFile(neverReadyWorkerPath, [
        'import fs from "node:fs";',
        `fs.writeFileSync(${JSON.stringify(neverReadyWorkerPidFile)}, String(process.pid));`,
        'setInterval(() => {}, 1000);',
      ].join('\n'));
      await assert.rejects(
        () => runGoal5NativeComparison({
          cell: makeCell(ggufSha),
          dopplerMode: 'resident',
          dopplerWorkerPath: neverReadyWorkerPath,
          llamacppUrl: auditMockServer.baseUrl,
          ggufPath,
          dopplerModelDir,
          coldPairs: 0,
          warmupPairs: 0,
          warmPairs: 1,
          workerInitTimeoutMs: 150,
        }),
        /timeout/
      );
      const deadWorkerPid = Number((await fs.readFile(neverReadyWorkerPidFile, 'utf8')).trim());
      assert.ok(Number.isInteger(deadWorkerPid) && deadWorkerPid > 0);
      assert.throws(() => process.kill(deadWorkerPid, 0), { code: 'ESRCH' });

      // CLI --doppler-worker + --doppler-mode resident + --audit-doppler-logits end-to-end
      process.env.GOAL5_FAKE_AUDIT_MODE = 'match';
      const residentCellFile = path.join(tempRoot, 'cli-resident-cell.json');
      await fs.writeFile(residentCellFile, JSON.stringify({ cell: makeCell(ggufSha) }));
      const { stdout: cliResStdout } = await execFileAsync(process.execPath, [
        path.resolve('tools/compare-native-llamacpp.js'),
        '--cell', residentCellFile,
        '--doppler-mode', 'resident',
        '--doppler-worker', fakeWorkerPath,
        '--audit-doppler-logits',
        '--llamacpp-url', auditMockServer.baseUrl,
        '--gguf', ggufPath,
        '--doppler-model-dir', dopplerModelDir,
        '--max-tokens', '4',
        '--cold-pairs', '0',
        '--warmup-pairs', '0',
        '--warm-pairs', '2',
      ]);
      const cliResReceipt = JSON.parse(cliResStdout);
      assert.equal(cliResReceipt.evidenceMode, 'mock');
      assert.equal(cliResReceipt.claimable, false);
      assert.ok(cliResReceipt.claimGates.failures.includes('unmanaged-doppler-worker'));
      assert.equal(cliResReceipt.dopplerLogitAudit.logitFinitenessVerified, true);
    } finally {
      if (prevAuditMode === undefined) delete process.env.GOAL5_FAKE_AUDIT_MODE;
      else process.env.GOAL5_FAKE_AUDIT_MODE = prevAuditMode;
      await auditMockServer.close();
    }
  }
} finally {
  await fs.rm(tempRoot, { recursive: true, force: true });
}

console.log('compare-native-llamacpp.test: ok');
