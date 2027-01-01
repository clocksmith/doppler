import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import {
  GOAL5_NATIVE_LLAMACPP_SCHEMA,
  GOAL5_PARITY_TOLERANCE_RATIO,
  assertPrecisionTrackEligible,
  computeExactMedianOrderStatCi95,
  computePairedLogRatioStudentTCi95,
  evaluateGoal5NativeLlamaCpp,
  evaluatePrecisionTrackEligibility,
  studentTCritical95,
  validateDeclaredCellMetadata,
} from '../../benchmarks/runners/goal5-native-llamacpp-contract.js';
import {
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

function makeSyntheticPair(pairIndex, dopplerE2eMs, llamacppE2eMs, overrides = {}) {
  const order = pairIndex % 2 === 0 ? 'AB' : 'BA';
  const promptTokenIds = overrides.promptTokenIds ?? [101, 202, 303, 404];
  const requestedMaxTokens = overrides.requestedMaxTokens ?? 8;
  const generatedTokenIds = overrides.generatedTokenIds ?? [11, 12, 13, 14, 15, 16, 17, 18];
  const dopplerBase = {
    promptTokenIds,
    generatedTokenIds,
    generatedTokenCount: generatedTokenIds.length,
    modelLoadMs: overrides.phase === 'cold' ? 120 : null,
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
    promptTokenIds,
    generatedTokenIds,
    generatedTokenCount: generatedTokenIds.length,
    modelLoadMs: overrides.phase === 'cold' ? 100 : null,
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
  return {
    phase: overrides.phase ?? 'warm',
    pairIndex,
    order,
    promptTokenIds,
    requestedMaxTokens,
    doppler: { ...dopplerBase, ...(overrides.doppler ?? {}) },
    llamacpp: { ...llamaBase, ...(overrides.llamacpp ?? {}) },
  };
}

function makeQualifiedSyntheticUnitFixture(ggufSha, overrides = {}) {
  const warmPairs = overrides.warmPairs ?? [];
  return {
    evidenceMode: 'physical',
    cell: makeCell(ggufSha),
    provenance: {
      serverManagedByHarness: true,
      ggufSha256Verified: true,
      dopplerSha256Verified: true,
    },
    executionResidency: {
      dopplerWarmResident: true,
      llamacppColdFreshProcessPerPair: true,
      coldBoundariesMatched: true,
      coldBoundaries: {
        dopplerSpan: 'synthetic-unit-fixture-matched-cold-span',
        llamacppSpan: 'synthetic-unit-fixture-matched-cold-span',
      },
    },
    sharedContract: {
      warmPairs: warmPairs.length > 0 ? warmPairs.length : 6,
      expectedTokenIds: [11, 12, 13, 14, 15, 16, 17, 18],
    },
    ...overrides,
  };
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
      coldPairs: [makeSyntheticPair(0, 85, 100, { phase: 'cold' })],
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
    assert.equal(result.verdict.status, 'strict-threshold-met');
    assert.equal(result.verdict.thresholdBucket, 'strict-threshold-met');
    assert.equal(result.verdict.belowUnityCiUpper, true);
    assert.equal(result.verdict.withinTolerance, true);
    assert.ok(Math.abs(result.verdict.R - 0.87) < 1e-12);
    assert.equal(result.verdict.ciUpper, 0.92);
    assert.ok(Math.abs(result.verdict.displayRateRatio - (1 / 0.87)) < 1e-12);
    assert.match(result.phases.warm.decisionStatistic.displayRateRatioNote, /Display-only/);

    // Cold phase decision metric MUST include modelLoadMs for both engines:
    // doppler = 120 + 85 = 205, llamacpp = 100 + 100 = 200 -> cold R = 205 / 200 = 1.025 (NOT 0.85)
    assert.equal(result.phases.cold.decisionStatistic.metric, 'coldTotalMs');
    assert.ok(Math.abs(result.phases.cold.decisionStatistic.R - (205 / 200)) < 1e-12);
  }

  // -------------------------------------------------------------------------
  // 4. within-tolerance-parity, exact boundaries (R=1.10 vs 1.1001, ciUpper===1.00),
  //    and insufficient-sample non-claimability (n=1, n=3, n=5, n < pre-registered)
  // -------------------------------------------------------------------------
  {
    // 4a. 1.00 <= R <= 1.10 with exact R === 1.10 boundary
    const resParityExact110 = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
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
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 110.01, 100)),
    }));
    assert.equal(resJustAbove110.verdict.status, 'above-tolerance');
    assert.equal(resJustAbove110.verdict.withinTolerance, false);
    assert.equal(resJustAbove110.verdict.qualifiesForDeclaredTrack, false);

    // 4b. R < 1.00 with exact ciUpper === 1.00 boundary -> MUST stay within-tolerance-parity
    const resCiExactUnity = evaluateGoal5NativeLlamaCpp(makeQualifiedSyntheticUnitFixture(ggufSha, {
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
      sharedContract: { warmPairs: 6, expectedTokenIds: [11, 12, 13, 2] },
      warmPairs: Array.from({ length: 6 }, (_, i) => makeSyntheticPair(i, 105, 100, {
        requestedMaxTokens: 16,
        generatedTokenIds: [11, 12, 13, 2],
        doppler: { earlyEos: true },
        llamacpp: { earlyEos: true },
      })),
    }));
    assert.equal(matchedEos.anomalies.earlyEosCount, 12);
    assert.deepEqual(matchedEos.anomalies.earlyEosByEngine, { doppler: 6, llamacpp: 6 });
    assert.equal(matchedEos.anomalies.tokenCountMismatchCount, 0);
    assert.equal(matchedEos.phases.warm.pairCount, 6);
    assert.equal(matchedEos.verdict.status, 'within-tolerance-parity');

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
    const mockServer = await startMockLlamaServer({
      tokenize: () => [10, 20, 30, 40],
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
      assert.equal(report.verdict.thresholdBucket, 'strict-threshold-met');
      assert.equal(report.verdict.status, 'within-tolerance-parity');
      assert.match(report.verdict.label, /mock, non-claimable/);

      // Cold vs warm separation
      assert.equal(report.phases.cold.pairCount, 1);
      assert.equal(report.phases.warm.pairCount, 6);
      assert.equal(report.rawSamples.warmup.length, 1);
      assert.equal(report.phases.cold.metrics.modelLoadMs.doppler.median, 180);
      assert.equal(report.phases.cold.metrics.modelLoadMs.llamacpp.median, 210);
      assert.equal(report.phases.warm.metrics.modelLoadMs.doppler, null);

      // Exact alternating AB/BA order verification on warm pairs:
      // sequence indices: cold(0,1)=AB, warmup(2,3)=AB, warm0(4,5)=AB, warm1(6,7)=BA, warm2(8,9)=AB, warm3(10,11)=BA, ...
      assert.deepEqual(
        report.rawSamples.warm.map((p) => p.order),
        ['AB', 'BA', 'AB', 'BA', 'AB', 'BA']
      );
      assert.deepEqual(report.phases.warm.pairOrders, { AB: 3, BA: 3, alternatingBalanced: true });
      assert.ok(executionSequence[4].startsWith('doppler:warm:0:') && executionSequence[5].startsWith('llamacpp:'));
      assert.ok(executionSequence[6].startsWith('llamacpp:') && executionSequence[7].startsWith('doppler:warm:1:'));

      // Exact R, exact order-statistic CI, paired log-ratio t CI, and displayRateRatio = 1 / R
      const ds = report.phases.warm.decisionStatistic;
      assert.ok(Math.abs(ds.R - 0.87) < 1e-12);
      assert.equal(ds.ci95.ciLower, 0.82);
      assert.equal(ds.ci95.ciUpper, 0.92);
      assert.ok(ds.logRatioStudentT95.ciLower < ds.logRatioStudentT95.geometricMeanRatio);
      assert.ok(ds.logRatioStudentT95.geometricMeanRatio < ds.logRatioStudentT95.ciUpper);
      assert.ok(Math.abs(ds.displayRateRatio - (1 / ds.R)) < 1e-12);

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
      assert.equal(cliMockReceipt.verdict.status, 'within-tolerance-parity');
      assert.equal(JSON.parse(await fs.readFile(cliOutPath, 'utf8')).schema, GOAL5_NATIVE_LLAMACPP_SCHEMA);
    } finally {
      await mockServer.close();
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

    // B4: Unmanaged attached server & skipped SHA-256 verification -> non-claimable
    for (const [override, expectedFailure] of [
      [{ provenance: { serverManagedByHarness: false, ggufSha256Verified: true, dopplerSha256Verified: true } }, 'unmanaged-attached-llamacpp-server'],
      [{ provenance: { serverManagedByHarness: true, ggufSha256Verified: false, dopplerSha256Verified: true } }, 'gguf-sha256-unverified'],
      [{ provenance: { serverManagedByHarness: true, ggufSha256Verified: true, dopplerSha256Verified: false } }, 'doppler-sha256-unverified'],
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
} finally {
  await fs.rm(tempRoot, { recursive: true, force: true });
}

console.log('compare-native-llamacpp.test: ok');
