import { computeSampleStats } from '../../src/debug/stats.js';

export const GOAL5_NATIVE_LLAMACPP_SCHEMA = 'doppler.goal5-native-llamacpp-compare/v1';
export const GOAL5_PARITY_TOLERANCE_RATIO = 1.10;
export const GOAL5_MIN_PAIRED_SAMPLES_FOR_STRICT_THRESHOLD = 6;

export const GOAL5_SURFACES = Object.freeze(['node-webgpu']);
export const GOAL5_WARM_TIMING_BOUNDARY = 'harness-request-start-to-complete-response';
// These describe matched measurements, never aliases for an engine's internal timers.
export const GOAL5_PHASE_BOUNDARIES = Object.freeze({
  firstToken: 'harness-request-start-to-first-token',
  prefill: 'harness-prefill-start-to-prefill-complete',
  decode: 'harness-decode-start-to-decode-complete',
});
export const GOAL5_COLD_SPAN_STEPS = Object.freeze([
  'process-start',
  'model-load',
  'ready',
  'first-request',
]);
export const GOAL5_PRECISION_TRACKS = Object.freeze([
  'equal-precision',
  'practical-quantized',
]);
export const GOAL5_EVIDENCE_MODES = Object.freeze(['physical', 'mock']);
export const GOAL5_VERDICT_STATUSES = Object.freeze([
  'platform-gap',
  'quality-gate-failed',
  'strict-threshold-met',
  'within-tolerance-parity',
  'above-tolerance',
]);

// Exact two-sided Student-t critical values for alpha = 0.05 (95% CI), df = 1..30.
const STUDENT_T_95_TABLE = Object.freeze([
  null,
  12.7062047364,
  4.3026527299,
  3.1824463053,
  2.7764451052,
  2.5705818366,
  2.4469118488,
  2.3646242510,
  2.3060041350,
  2.2621571627,
  2.2281388520,
  2.2009851601,
  2.1788128297,
  2.1603686565,
  2.1447866879,
  2.1314495456,
  2.1199052992,
  2.1098155778,
  2.1009220402,
  2.0930240544,
  2.0859634473,
  2.0796138447,
  2.0738730679,
  2.0686576104,
  2.0638985616,
  2.0595385528,
  2.0555294386,
  2.0518305165,
  2.0484071418,
  2.0452296421,
  2.0422724563,
]);

const SHA256_RE = /^(?:sha256:)?[0-9a-f]{64}$/i;

function requireNonEmptyString(value, fieldPath) {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new Error(`Goal 5 contract requires non-empty string for "${fieldPath}".`);
  }
  return value.trim();
}

function requirePositiveFinite(value, fieldPath) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new Error(`Goal 5 contract requires positive finite number for "${fieldPath}".`);
  }
  return value;
}

function requirePositiveInteger(value, fieldPath) {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
    throw new Error(`Goal 5 contract requires positive integer for "${fieldPath}".`);
  }
  return value;
}

function requireBoolean(value, fieldPath) {
  if (typeof value !== 'boolean') {
    throw new Error(`Goal 5 contract requires boolean for "${fieldPath}".`);
  }
  return value;
}

export function inferNominalPrecisionBits(formatLabel) {
  const normalized = String(formatLabel || '').trim().toLowerCase();
  if (!normalized) return null;
  if (/(?:^|[^a-z0-9])(?:q4|q4k|q4_k|q4_0|q4_1|int4|w4|nf4|fp4|nvfp4)(?:[^a-z0-9]|$)/.test(normalized)
    || normalized.includes('q4k') || normalized.includes('q4_k') || normalized.includes('q4_0')
    || normalized.includes('w4a16') || normalized.includes('int4')) {
    return 4;
  }
  if (normalized.includes('q5k') || normalized.includes('q5_k') || normalized.includes('q5_0') || normalized.includes('q5_1')) {
    return 5;
  }
  if (normalized.includes('q6k') || normalized.includes('q6_k')) {
    return 6;
  }
  if (normalized.includes('q8') || normalized.includes('int8') || normalized.includes('w8a8')
    || normalized.includes('fp8') || normalized.includes('mxfp8')) {
    return 8;
  }
  if (normalized.includes('bf16') || normalized.includes('f16') || normalized.includes('fp16')) {
    return 16;
  }
  if (normalized.includes('f32') || normalized.includes('fp32')) {
    return 32;
  }
  return null;
}

export function validateEngineArtifactMetadata(engineMeta, engineName) {
  if (!engineMeta || typeof engineMeta !== 'object') {
    throw new Error(`Goal 5 contract requires declared artifact metadata object for "${engineName}".`);
  }
  const artifactId = requireNonEmptyString(engineMeta.artifactId, `${engineName}.artifactId`);
  const artifactSha256 = requireNonEmptyString(engineMeta.artifactSha256, `${engineName}.artifactSha256`);
  if (!SHA256_RE.test(artifactSha256)) {
    throw new Error(
      `Goal 5 contract requires 64-hex SHA-256 for "${engineName}.artifactSha256"; got "${artifactSha256}".`
    );
  }
  const storedFormat = requireNonEmptyString(engineMeta.storedFormat, `${engineName}.storedFormat`);
  const storedBytes = requirePositiveInteger(engineMeta.storedBytes, `${engineName}.storedBytes`);
  const bitsPerWeight = requirePositiveFinite(engineMeta.bitsPerWeight, `${engineName}.bitsPerWeight`);
  const materializedAcceleratorPrecision = requireNonEmptyString(
    engineMeta.materializedAcceleratorPrecision,
    `${engineName}.materializedAcceleratorPrecision`
  );
  const expandsOnAccelerator = requireBoolean(
    engineMeta.expandsOnAccelerator,
    `${engineName}.expandsOnAccelerator`
  );

  return {
    artifactId,
    artifactSha256: artifactSha256.toLowerCase().replace(/^sha256:/, ''),
    storedFormat,
    storedBytes,
    bitsPerWeight,
    materializedAcceleratorPrecision,
    expandsOnAccelerator,
  };
}

export function validateDeclaredCellMetadata(cell) {
  if (!cell || typeof cell !== 'object') {
    throw new Error('Goal 5 contract requires declared cell metadata object.');
  }
  let host;
  if (typeof cell.host === 'string') {
    host = requireNonEmptyString(cell.host, 'cell.host');
  } else if (cell.host && typeof cell.host === 'object') {
    host = {
      ...cell.host,
      id: requireNonEmptyString(cell.host.id ?? cell.host.hostname, 'cell.host.id'),
    };
  } else {
    throw new Error('Goal 5 contract requires non-empty "cell.host".');
  }

  const modelId = requireNonEmptyString(cell.modelId, 'cell.modelId');
  const surface = requireNonEmptyString(cell.surface, 'cell.surface');
  if (!GOAL5_SURFACES.includes(surface)) {
    throw new Error(
      `Goal 5 contract requires cell.surface in ${JSON.stringify(GOAL5_SURFACES)}; got "${surface}".`
    );
  }
  const precisionTrack = requireNonEmptyString(cell.precisionTrack, 'cell.precisionTrack');
  if (!GOAL5_PRECISION_TRACKS.includes(precisionTrack)) {
    throw new Error(
      `Goal 5 contract requires cell.precisionTrack in ${JSON.stringify(GOAL5_PRECISION_TRACKS)}; got "${precisionTrack}".`
    );
  }

  const doppler = validateEngineArtifactMetadata(cell.doppler, 'cell.doppler');
  const llamacpp = validateEngineArtifactMetadata(cell.llamacpp, 'cell.llamacpp');

  return {
    host,
    modelId,
    surface,
    precisionTrack,
    doppler,
    llamacpp,
  };
}

export function evaluatePrecisionTrackEligibility(cell) {
  const validated = validateDeclaredCellMetadata(cell);
  const reasons = [];
  const acceleratorMemoryNotes = [];

  const analyzeEngine = (name, meta) => {
    const storedBits = inferNominalPrecisionBits(meta.storedFormat);
    const materializedBits = inferNominalPrecisionBits(meta.materializedAcceleratorPrecision);
    const inferredExpansion = storedBits != null && materializedBits != null && materializedBits > storedBits;
    const expands = meta.expandsOnAccelerator === true || inferredExpansion;
    let savesDownloadOnly = false;
    let note = null;

    if (expands) {
      savesDownloadOnly = true;
      note = `${name} stores "${meta.storedFormat}" (${meta.bitsPerWeight} bpw) but materializes `
        + `"${meta.materializedAcceleratorPrecision}" in accelerator memory; this saves download size `
        + 'rather than accelerator memory.';
      acceleratorMemoryNotes.push(note);
      if (meta.expandsOnAccelerator !== true && inferredExpansion) {
        reasons.push(
          `${name}: materializedAcceleratorPrecision "${meta.materializedAcceleratorPrecision}" `
          + `is wider than storedFormat "${meta.storedFormat}" while expandsOnAccelerator was false.`
        );
      }
      if (validated.precisionTrack === 'practical-quantized' || validated.precisionTrack === 'equal-precision') {
        reasons.push(
          `${name}: ineligible for "${validated.precisionTrack}" track because `
          + `"${meta.storedFormat}" expands to "${meta.materializedAcceleratorPrecision}" in accelerator memory `
          + '(saves download size rather than accelerator memory).'
        );
      }
    }

    return {
      storedFormat: meta.storedFormat,
      storedBits,
      materializedAcceleratorPrecision: meta.materializedAcceleratorPrecision,
      materializedBits,
      expandsOnAccelerator: expands,
      savesDownloadOnly,
      note,
    };
  };

  const doppler = analyzeEngine('doppler', validated.doppler);
  const llamacpp = analyzeEngine('llamacpp', validated.llamacpp);

  if (validated.precisionTrack === 'equal-precision') {
    if (
      doppler.materializedBits != null
      && llamacpp.materializedBits != null
      && doppler.materializedBits !== llamacpp.materializedBits
    ) {
      reasons.push(
        `equal-precision track requires equal materialized accelerator precision width; `
        + `got doppler="${doppler.materializedAcceleratorPrecision}" (${doppler.materializedBits}-bit) `
        + `vs llamacpp="${llamacpp.materializedAcceleratorPrecision}" (${llamacpp.materializedBits}-bit).`
      );
    }
  }

  return {
    precisionTrack: validated.precisionTrack,
    eligible: reasons.length === 0,
    savesDownloadOnly: doppler.savesDownloadOnly || llamacpp.savesDownloadOnly,
    reasons,
    acceleratorMemoryNotes,
    doppler,
    llamacpp,
  };
}

export function assertPrecisionTrackEligible(cell) {
  const result = evaluatePrecisionTrackEligibility(cell);
  if (!result.eligible) {
    throw new Error(`Goal 5 precision-track eligibility failed: ${result.reasons.join(' ')}`);
  }
  return result;
}

export function computeMedian(values) {
  if (!Array.isArray(values) || values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

export function studentTCritical95(df) {
  if (!Number.isInteger(df) || df < 1) return null;
  if (df <= 30) return STUDENT_T_95_TABLE[df];
  // Cornish-Fisher approximation for two-sided alpha = 0.05 (z = 1.959963984540054).
  const z = 1.959963984540054;
  const z2 = z * z;
  const z3 = z2 * z;
  const z5 = z3 * z2;
  const z7 = z5 * z2;
  const g1 = (z3 + z) / 4;
  const g2 = (5 * z5 + 16 * z3 + 3 * z) / 96;
  const g3 = (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / 384;
  return z + g1 / df + g2 / (df * df) + g3 / (df * df * df);
}

function logBinomialPmfHalf(n, k) {
  let logComb = 0;
  const m = Math.min(k, n - k);
  for (let i = 1; i <= m; i += 1) {
    logComb += Math.log(n - m + i) - Math.log(i);
  }
  return logComb - n * Math.LN2;
}

export function computeExactMedianOrderStatCi95(values, alpha = 0.05) {
  const finite = (Array.isArray(values) ? values : []).filter((v) => typeof v === 'number' && Number.isFinite(v));
  const n = finite.length;
  const sorted = [...finite].sort((a, b) => a - b);
  const med = computeMedian(sorted);

  if (n < GOAL5_MIN_PAIRED_SAMPLES_FOR_STRICT_THRESHOLD) {
    return {
      method: 'exact-binomial-order-statistic-median-ci95',
      alpha,
      n,
      sufficientSamples: false,
      median: med,
      lowerIndex: null,
      upperIndex: null,
      exactCoverage: null,
      ciLower: null,
      ciUpper: null,
    };
  }

  let tailProb = 0;
  let bestK = null;
  let bestTail = null;
  const maxK = Math.floor(n / 2);
  for (let k = 1; k <= maxK; k += 1) {
    tailProb += Math.exp(logBinomialPmfHalf(n, k - 1));
    const twoSidedTail = 2 * tailProb;
    if (twoSidedTail <= alpha + 1e-12) {
      bestK = k;
      bestTail = twoSidedTail;
    } else {
      break;
    }
  }

  if (bestK === null) {
    return {
      method: 'exact-binomial-order-statistic-median-ci95',
      alpha,
      n,
      sufficientSamples: false,
      median: med,
      lowerIndex: null,
      upperIndex: null,
      exactCoverage: null,
      ciLower: null,
      ciUpper: null,
    };
  }

  const lowerIndex = bestK - 1;
  const upperIndex = n - bestK;
  return {
    method: 'exact-binomial-order-statistic-median-ci95',
    alpha,
    n,
    sufficientSamples: true,
    median: med,
    lowerIndex,
    upperIndex,
    exactCoverage: 1 - bestTail,
    ciLower: sorted[lowerIndex],
    ciUpper: sorted[upperIndex],
  };
}

export function computePairedLogRatioStudentTCi95(ratios) {
  const positive = (Array.isArray(ratios) ? ratios : [])
    .filter((v) => typeof v === 'number' && Number.isFinite(v) && v > 0);
  const n = positive.length;
  if (n === 0) {
    return {
      method: 'paired-log-ratio-student-t-ci95',
      alpha: 0.05,
      n: 0,
      df: null,
      tCritical: null,
      geometricMeanRatio: null,
      logMean: null,
      logStdDev: null,
      ciLower: null,
      ciUpper: null,
    };
  }

  const logs = positive.map((r) => Math.log(r));
  const logMean = logs.reduce((acc, v) => acc + v, 0) / n;
  const geometricMeanRatio = Math.exp(logMean);

  if (n < 2) {
    return {
      method: 'paired-log-ratio-student-t-ci95',
      alpha: 0.05,
      n,
      df: 0,
      tCritical: null,
      geometricMeanRatio,
      logMean,
      logStdDev: null,
      ciLower: null,
      ciUpper: null,
    };
  }

  const df = n - 1;
  const variance = logs.reduce((acc, v) => acc + (v - logMean) ** 2, 0) / df;
  const logStdDev = Math.sqrt(variance);
  const tCritical = studentTCritical95(df);
  const margin = tCritical * (logStdDev / Math.sqrt(n));

  return {
    method: 'paired-log-ratio-student-t-ci95',
    alpha: 0.05,
    n,
    df,
    tCritical,
    geometricMeanRatio,
    logMean,
    logStdDev,
    ciLower: Math.exp(logMean - margin),
    ciUpper: Math.exp(logMean + margin),
  };
}

function computePairedDiffStudentTCi95(diffs) {
  const finite = (Array.isArray(diffs) ? diffs : []).filter((v) => typeof v === 'number' && Number.isFinite(v));
  const n = finite.length;
  if (n === 0) {
    return {
      method: 'paired-difference-student-t-ci95',
      alpha: 0.05,
      n: 0,
      df: null,
      tCritical: null,
      mean: null,
      stdDev: null,
      ciLower: null,
      ciUpper: null,
    };
  }
  const mean = finite.reduce((acc, v) => acc + v, 0) / n;
  if (n < 2) {
    return {
      method: 'paired-difference-student-t-ci95',
      alpha: 0.05,
      n,
      df: 0,
      tCritical: null,
      mean,
      stdDev: null,
      ciLower: null,
      ciUpper: null,
    };
  }
  const df = n - 1;
  const variance = finite.reduce((acc, v) => acc + (v - mean) ** 2, 0) / df;
  const stdDev = Math.sqrt(variance);
  const tCritical = studentTCritical95(df);
  const margin = tCritical * (stdDev / Math.sqrt(n));
  return {
    method: 'paired-difference-student-t-ci95',
    alpha: 0.05,
    n,
    df,
    tCritical,
    mean,
    stdDev,
    ciLower: mean - margin,
    ciUpper: mean + margin,
  };
}

function aggregateSingleMetric(pairs, metricKey, comparable = null) {
  const dopplerVals = [];
  const llamacppVals = [];
  const diffs = [];
  const ratios = [];

  for (const pair of pairs) {
    const dVal = pair?.doppler?.[metricKey];
    const lVal = pair?.llamacpp?.[metricKey];
    if (typeof dVal === 'number' && Number.isFinite(dVal)) {
      dopplerVals.push(dVal);
    }
    if (typeof lVal === 'number' && Number.isFinite(lVal)) {
      llamacppVals.push(lVal);
    }
    if (comparable && !comparable(pair)) continue;
    if (
      typeof dVal === 'number' && Number.isFinite(dVal)
      && typeof lVal === 'number' && Number.isFinite(lVal)
    ) {
      diffs.push(dVal - lVal);
      if (dVal > 0 && lVal > 0) {
        ratios.push(dVal / lVal);
      }
    }
  }

  return {
    doppler: dopplerVals.length > 0 ? computeSampleStats(dopplerVals, { outlierPolicy: 'none' }) : null,
    llamacpp: llamacppVals.length > 0 ? computeSampleStats(llamacppVals, { outlierPolicy: 'none' }) : null,
    pairedDiff: {
      n: diffs.length,
      median: computeMedian(diffs),
      medianOrderStatCi95: computeExactMedianOrderStatCi95(diffs),
      meanStudentTCi95: computePairedDiffStudentTCi95(diffs),
    },
    pairedRatio: {
      n: ratios.length,
      median: computeMedian(ratios),
      medianOrderStatCi95: computeExactMedianOrderStatCi95(ratios),
      logRatioStudentT95: computePairedLogRatioStudentTCi95(ratios),
    },
  };
}

function countTimedCalls(pairs) {
  const counts = new Map();
  for (const pair of pairs) {
    for (const arm of [pair?.doppler, pair?.llamacpp]) {
      const id = arm?.callId;
      if (typeof id === 'string' && id.trim()) counts.set(id, (counts.get(id) ?? 0) + 1);
    }
  }
  return counts;
}

function boundToCall(record, arm, engine, callCounts) {
  return callCounts.get(arm?.callId) === 1 && record?.callId === arm.callId && record.engine === engine;
}

function hasPhaseEvent(arm, engine, phase, isCold, callCounts) {
  const event = arm?.phaseEvents?.[phase];
  if (!boundToCall(event, arm, engine, callCounts) || event.source !== 'harness'
    || typeof arm.clockId !== 'string' || !arm.clockId.trim() || event.clockId !== arm.clockId) return false;
  const start = isCold ? arm.coldSpan?.timestampsMs?.ready : arm.warmSpan?.requestStartMs;
  const finish = isCold ? arm.coldSpan?.timestampsMs?.['first-request'] : arm.warmSpan?.responseCompleteMs;
  const { startMs, endMs } = event;
  if (![start, finish, startMs, endMs].every(Number.isFinite)
    || start < 0 || startMs < start || endMs <= startMs || endMs > finish
    || (phase === 'firstToken' && startMs !== start)) return false;
  // Subtracting absolute clock readings can round at the precision of the larger reading.
  return Math.abs((endMs - startMs) - arm[`${phase}Ms`]) <= 2 * Number.EPSILON * endMs;
}

function requestTelemetryFailure(arm, engine, callCounts) {
  const record = arm.requestTelemetry;
  if (!boundToCall(record, arm, engine, callCounts)) return 'missing, duplicate or mismatched call identity';
  if (record.source !== 'timed-request' || (arm.logitAuditMode != null && arm.logitAuditMode !== 'timed-request')) {
    return 'telemetry must come from the timed request';
  }
  if (typeof record.backend !== 'string' || !/^(?:metal|cuda|vulkan|rocm|hip|sycl|gpu)$/.test(record.backend)
    || (arm.backend != null && arm.backend !== record.backend)
    || record.gpuVerified !== true || record.cpuFallback !== false
    || record.gpuVerified !== arm.gpuVerified || record.cpuFallback !== arm.cpuFallback) {
    return 'missing or inconsistent request GPU or fallback evidence';
  }
  if (!hasVerifiedLogitFiniteness(record) || !hasVerifiedLogitFiniteness(arm)
    || record.nanLogitCount !== arm.nanLogitCount || record.infLogitCount !== arm.infLogitCount
    || !Number.isInteger(record.stepsAudited) || record.stepsAudited <= 0
    || record.stepsAudited !== arm.generatedTokenCount) {
    return 'missing or inconsistent request logit coverage';
  }
  return null;
}

function aggregatePhaseMetric(pairs, phase, metricKey, isCold, callCounts) {
  const boundaryKey = `${phase}Boundary`;
  const durationKey = `${phase}Ms`;
  const requiredBoundary = GOAL5_PHASE_BOUNDARIES[phase];
  const unmatchedPairIndices = [];
  const metric = aggregateSingleMetric(pairs, metricKey, (pair) => {
    const matched = arraysEqual(pair?.doppler?.promptTokenIds, pair?.llamacpp?.promptTokenIds)
      && arraysEqual(pair?.doppler?.generatedTokenIds, pair?.llamacpp?.generatedTokenIds)
      && ['doppler', 'llamacpp'].every((engine) => {
        const arm = pair[engine];
        return arm[boundaryKey] === requiredBoundary
          && isPositiveFinite(arm[durationKey]) && isPositiveFinite(arm[metricKey])
          && hasPhaseEvent(arm, engine, phase, isCold, callCounts);
      });
    if (!matched) unmatchedPairIndices.push(pair?.pairIndex ?? null);
    return matched;
  });
  return {
    ...metric,
    requiredBoundary,
    unmatchedPairIndices,
    diagnosticOnly: pairs.length === 0 || unmatchedPairIndices.length > 0,
  };
}

function arraysEqual(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function validateColdSpanRecord(record) {
  if (!record || typeof record !== 'object') {
    return { valid: false, reason: 'missing coldSpan record' };
  }
  if (!Array.isArray(record.steps) || !arraysEqual(record.steps, GOAL5_COLD_SPAN_STEPS)) {
    return {
      valid: false,
      reason: `coldSpan.steps must equal ${JSON.stringify(GOAL5_COLD_SPAN_STEPS)}`,
    };
  }
  if (!record.timestampsMs || typeof record.timestampsMs !== 'object') {
    return { valid: false, reason: 'missing coldSpan.timestampsMs' };
  }
  let prev = -Infinity;
  for (const step of GOAL5_COLD_SPAN_STEPS) {
    const ts = record.timestampsMs[step];
    if (typeof ts !== 'number' || !Number.isFinite(ts) || ts < 0) {
      return { valid: false, reason: `coldSpan.timestampsMs["${step}"] must be a non-negative finite number` };
    }
    if (ts < prev) {
      return { valid: false, reason: `coldSpan.timestampsMs["${step}"] (${ts}) is earlier than previous step (${prev})` };
    }
    prev = ts;
  }
  if (!(record.timestampsMs['first-request'] > record.timestampsMs.ready)) {
    return {
      valid: false,
      reason: 'coldSpan.timestampsMs["first-request"] must be strictly greater than coldSpan.timestampsMs.ready',
    };
  }
  return { valid: true, reason: null };
}

function countNonNegativeInt(value) {
  if (typeof value === 'number' && Number.isInteger(value) && value >= 0) return value;
  return 0;
}

function isPositiveFinite(value) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

function computeColdTotalMs(sample) {
  if (!validateColdSpanRecord(sample?.coldSpan).valid) return null;
  const timestamps = sample.coldSpan.timestampsMs;
  return timestamps['first-request'] - timestamps['process-start'];
}

function hasWarmRequestSpan(sample) {
  const span = sample?.warmSpan;
  return sample?.timingBoundary === GOAL5_WARM_TIMING_BOUNDARY
    && Number.isFinite(span?.requestStartMs) && span.requestStartMs >= 0
    && Number.isFinite(span.responseCompleteMs)
    && isPositiveFinite(sample.endToEndMs)
    && sample.endToEndMs === span.responseCompleteMs - span.requestStartMs;
}

function hasMatchedWarmSpans(pair) {
  return hasWarmRequestSpan(pair?.doppler) && hasWarmRequestSpan(pair?.llamacpp);
}

function stoppedEarly(sample, requested) {
  return sample.earlyEos === true || sample.stopReason === 'eos' || sample.stopType === 'eos'
    || (Number.isInteger(requested) && (
      (Number.isInteger(sample.generatedTokenCount) && sample.generatedTokenCount < requested)
      || (Array.isArray(sample.generatedTokenIds) && sample.generatedTokenIds.length < requested)
    ));
}

function hasFullOutput(sample, requested) {
  return sample.generatedTokenCount === requested
    && Array.isArray(sample.generatedTokenIds) && sample.generatedTokenIds.length === requested
    && sample.truncated !== true;
}

function hasScheduledPairs(pairs, phase) {
  for (let i = 0; i < pairs.length; i += 1) {
    const pair = pairs[i];
    if (pair?.phase !== phase || pair.pairIndex !== i || !pair.doppler || !pair.llamacpp
      || pair.order !== (i % 2 === 0 ? 'AB' : 'BA')) return false;
  }
  return true;
}

function hasVerifiedLogitFiniteness(sample) {
  if (!sample || typeof sample !== 'object') return false;
  if (sample.logitFinitenessVerified !== true) return false;
  return Number.isInteger(sample.nanLogitCount) && sample.nanLogitCount >= 0
    && Number.isInteger(sample.infLogitCount) && sample.infLogitCount >= 0;
}

export function aggregatePairedPhase(pairs, phaseName, maxTokens, timedCallCounts) {
  const safePairs = Array.isArray(pairs) ? pairs : [];
  const callCounts = timedCallCounts ?? countTimedCalls(safePairs);
  const isColdPhase = phaseName === 'cold';
  const perPairRatios = [];
  let abCount = 0;
  let baCount = 0;
  let missingColdModelLoadCount = 0;

  const telemetry = {
    unverifiedCalls: [],
    dopplerGpuVerifiedCount: 0,
    dopplerGpuUnverifiedCount: 0,
    llamacppGpuVerifiedCount: 0,
    llamacppGpuUnverifiedCount: 0,
    dopplerLogitFinitenessVerifiedCount: 0,
    dopplerLogitFinitenessUnverifiedCount: 0,
    llamacppLogitFinitenessVerifiedCount: 0,
    llamacppLogitFinitenessUnverifiedCount: 0,
  };

  const anomalies = {
    earlyEosCount: 0,
    earlyEosByEngine: { doppler: 0, llamacpp: 0 },
    nanLogitCount: 0,
    nanLogitByEngine: { doppler: 0, llamacpp: 0 },
    infLogitCount: 0,
    infLogitByEngine: { doppler: 0, llamacpp: 0 },
    tokenIdMismatchCount: 0,
    tokenCountMismatchCount: 0,
    promptTokenMismatchCount: 0,
    cpuFallbackDetected: false,
    cpuFallbackByEngine: { doppler: false, llamacpp: false },
  };

  const pairsWithColdTotal = [];

  for (let i = 0; i < safePairs.length; i += 1) {
    const pair = safePairs[i] ?? {};
    if (pair.order === 'AB') abCount += 1;
    if (pair.order === 'BA') baCount += 1;

    const d = pair.doppler ?? {};
    const l = pair.llamacpp ?? {};
    for (const engine of ['doppler', 'llamacpp']) {
      const arm = pair[engine] ?? {};
      const reason = requestTelemetryFailure(arm, engine, callCounts);
      if (reason) telemetry.unverifiedCalls.push({ pairIndex: i, engine, callId: arm.callId ?? null, reason });
    }

    const dColdTotal = isColdPhase ? computeColdTotalMs(d) : null;
    const lColdTotal = isColdPhase ? computeColdTotalMs(l) : null;
    if (isColdPhase) {
      if (!isPositiveFinite(d.modelLoadMs) || !isPositiveFinite(l.modelLoadMs)) {
        missingColdModelLoadCount += 1;
      }
      if (isPositiveFinite(dColdTotal) && isPositiveFinite(lColdTotal)) {
        perPairRatios.push(dColdTotal / lColdTotal);
      }
      pairsWithColdTotal.push({
        ...pair,
        doppler: { ...d, coldTotalMs: dColdTotal },
        llamacpp: { ...l, coldTotalMs: lColdTotal },
      });
    } else {
      if (hasMatchedWarmSpans(pair)) {
        perPairRatios.push(d.endToEndMs / l.endToEndMs);
      }
      pairsWithColdTotal.push(pair);
    }

    if (d.gpuVerified === true && d.cpuFallback === false) {
      telemetry.dopplerGpuVerifiedCount += 1;
    } else {
      telemetry.dopplerGpuUnverifiedCount += 1;
    }
    if (l.gpuVerified === true && l.cpuFallback === false) {
      telemetry.llamacppGpuVerifiedCount += 1;
    } else {
      telemetry.llamacppGpuUnverifiedCount += 1;
    }

    if (hasVerifiedLogitFiniteness(d)) {
      telemetry.dopplerLogitFinitenessVerifiedCount += 1;
    } else {
      telemetry.dopplerLogitFinitenessUnverifiedCount += 1;
    }
    if (hasVerifiedLogitFiniteness(l)) {
      telemetry.llamacppLogitFinitenessVerifiedCount += 1;
    } else {
      telemetry.llamacppLogitFinitenessUnverifiedCount += 1;
    }

    const reqMax = pair.requestedMaxTokens;
    const dEarlyEos = stoppedEarly(d, reqMax);
    const lEarlyEos = stoppedEarly(l, reqMax);
    if (dEarlyEos) {
      anomalies.earlyEosCount += 1;
      anomalies.earlyEosByEngine.doppler += 1;
    }
    if (lEarlyEos) {
      anomalies.earlyEosCount += 1;
      anomalies.earlyEosByEngine.llamacpp += 1;
    }

    const dNan = countNonNegativeInt(d.nanLogitCount);
    const lNan = countNonNegativeInt(l.nanLogitCount);
    anomalies.nanLogitByEngine.doppler += dNan;
    anomalies.nanLogitByEngine.llamacpp += lNan;
    anomalies.nanLogitCount += dNan + lNan;

    const dInf = countNonNegativeInt(d.infLogitCount);
    const lInf = countNonNegativeInt(l.infLogitCount);
    anomalies.infLogitByEngine.doppler += dInf;
    anomalies.infLogitByEngine.llamacpp += lInf;
    anomalies.infLogitCount += dInf + lInf;

    if (d.cpuFallback === true) {
      anomalies.cpuFallbackDetected = true;
      anomalies.cpuFallbackByEngine.doppler = true;
    }
    if (l.cpuFallback === true) {
      anomalies.cpuFallbackDetected = true;
      anomalies.cpuFallbackByEngine.llamacpp = true;
    }

    const sharedPromptIds = Array.isArray(pair.promptTokenIds) ? pair.promptTokenIds : null;
    const dPromptIds = d.promptTokenIds;
    const lPromptIds = l.promptTokenIds;
    if (
      !arraysEqual(dPromptIds, lPromptIds) || dPromptIds.length === 0
      || (sharedPromptIds && !arraysEqual(sharedPromptIds, dPromptIds))
    ) {
      anomalies.promptTokenMismatchCount += 1;
    }

    if (
      !Number.isInteger(reqMax) || reqMax <= 0 || reqMax !== maxTokens
      || !hasFullOutput(d, reqMax) || !hasFullOutput(l, reqMax)
    ) {
      anomalies.tokenCountMismatchCount += 1;
    }

    if (
      Array.isArray(d.generatedTokenIds)
      && Array.isArray(l.generatedTokenIds)
      && !arraysEqual(d.generatedTokenIds, l.generatedTokenIds)
    ) {
      anomalies.tokenIdMismatchCount += 1;
    }
  }

  const R = computeMedian(perPairRatios);
  const ci95 = computeExactMedianOrderStatCi95(perPairRatios);
  const logRatioStudentT95 = computePairedLogRatioStudentTCi95(perPairRatios);
  const displayRateRatio = R != null && R > 0 ? 1 / R : null;
  const phaseMetric = (phase, key) => aggregatePhaseMetric(pairsWithColdTotal, phase, key, isColdPhase, callCounts);

  return {
    phase: phaseName,
    pairCount: safePairs.length,
    missingColdModelLoadCount,
    pairOrders: {
      AB: abCount,
      BA: baCount,
      alternatingBalanced: safePairs.length > 0 && Math.abs(abCount - baCount) <= 1,
    },
    decisionStatistic: {
      metric: isColdPhase ? 'coldTotalMs' : 'endToEndMs',
      ratioDefinition: isColdPhase
        ? 'dopplerColdTotalMs / llamacppColdTotalMs (process-start through completed first-request)'
        : 'dopplerEndToEndMs / llamacppEndToEndMs (harness request through complete response)',
      toleranceThreshold: GOAL5_PARITY_TOLERANCE_RATIO,
      minPairedSamplesForStrictThreshold: GOAL5_MIN_PAIRED_SAMPLES_FOR_STRICT_THRESHOLD,
      n: perPairRatios.length,
      perPairRatios,
      R,
      ci95,
      logRatioStudentT95,
      displayRateRatio,
      displayRateRatioNote: 'Display-only equal-token rate ratio (1 / R); NOT a second decision rule.',
    },
    metrics: {
      modelLoadMs: aggregateSingleMetric(pairsWithColdTotal, 'modelLoadMs'),
      firstTokenMs: phaseMetric('firstToken', 'firstTokenMs'),
      prefillMs: phaseMetric('prefill', 'prefillMs'),
      prefillTokensPerSec: phaseMetric('prefill', 'prefillTokensPerSec'),
      decodeMs: phaseMetric('decode', 'decodeMs'),
      decodeTokensPerSec: phaseMetric('decode', 'decodeTokensPerSec'),
      // Engine timings remain available per arm. Only matched harness spans are comparable.
      endToEndMs: aggregateSingleMetric(pairsWithColdTotal, 'endToEndMs', hasMatchedWarmSpans),
      ...(isColdPhase ? { coldTotalMs: aggregateSingleMetric(pairsWithColdTotal, 'coldTotalMs') } : {}),
    },
    telemetry,
    anomalies,
  };
}

function mergeAnomalies(coldAnomalies, warmAnomalies, preflightAnomalies = {}) {
  const sum = (key) => (coldAnomalies?.[key] ?? 0) + (warmAnomalies?.[key] ?? 0) + (preflightAnomalies?.[key] ?? 0);
  const sumBy = (key, engine) => (
    (coldAnomalies?.[key]?.[engine] ?? 0)
    + (warmAnomalies?.[key]?.[engine] ?? 0)
    + (preflightAnomalies?.[key]?.[engine] ?? 0)
  );
  const dopplerCpuFallback = Boolean(
    coldAnomalies?.cpuFallbackByEngine?.doppler
    || warmAnomalies?.cpuFallbackByEngine?.doppler
    || preflightAnomalies?.cpuFallbackByEngine?.doppler
  );
  const llamacppCpuFallback = Boolean(
    coldAnomalies?.cpuFallbackByEngine?.llamacpp
    || warmAnomalies?.cpuFallbackByEngine?.llamacpp
    || preflightAnomalies?.cpuFallbackByEngine?.llamacpp
  );

  return {
    earlyEosCount: sum('earlyEosCount'),
    earlyEosByEngine: {
      doppler: sumBy('earlyEosByEngine', 'doppler'),
      llamacpp: sumBy('earlyEosByEngine', 'llamacpp'),
    },
    nanLogitCount: sum('nanLogitCount'),
    nanLogitByEngine: {
      doppler: sumBy('nanLogitByEngine', 'doppler'),
      llamacpp: sumBy('nanLogitByEngine', 'llamacpp'),
    },
    infLogitCount: sum('infLogitCount'),
    infLogitByEngine: {
      doppler: sumBy('infLogitByEngine', 'doppler'),
      llamacpp: sumBy('infLogitByEngine', 'llamacpp'),
    },
    tokenIdMismatchCount: sum('tokenIdMismatchCount'),
    tokenCountMismatchCount: sum('tokenCountMismatchCount'),
    promptTokenMismatchCount: sum('promptTokenMismatchCount'),
    cpuFallbackDetected: Boolean(
      coldAnomalies?.cpuFallbackDetected
      || warmAnomalies?.cpuFallbackDetected
      || preflightAnomalies?.cpuFallbackDetected
      || dopplerCpuFallback
      || llamacppCpuFallback
    ),
    cpuFallbackByEngine: {
      doppler: dopplerCpuFallback,
      llamacpp: llamacppCpuFallback,
    },
  };
}

function summarizeQualityGates(qualityGates, allPairs, qualityPolicy, sharedContract, tokenIdMismatchCount) {
  const dopplerGate = qualityGates?.doppler ?? null;
  const llamacppGate = qualityGates?.llamacpp ?? null;
  const failingEngines = new Set();
  const misses = [];

  const expectedTokenIds = Array.isArray(sharedContract?.expectedTokenIds)
    && sharedContract.expectedTokenIds.length > 0
    && sharedContract.expectedTokenIds.every((id) => Number.isInteger(id))
    ? sharedContract.expectedTokenIds
    : null;

  let dopplerMeasuredExpectedTokens = expectedTokenIds !== null && allPairs.length > 0;
  let llamacppMeasuredExpectedTokens = expectedTokenIds !== null && allPairs.length > 0;

  if (dopplerGate?.passed === false) {
    failingEngines.add('doppler');
    const items = Array.isArray(dopplerGate.misses) && dopplerGate.misses.length > 0
      ? dopplerGate.misses
      : [dopplerGate.reason || 'doppler quality gate failed'];
    for (const m of items) misses.push({ engine: 'doppler', reason: String(m) });
  }
  if (llamacppGate?.passed === false) {
    failingEngines.add('llamacpp');
    const items = Array.isArray(llamacppGate.misses) && llamacppGate.misses.length > 0
      ? llamacppGate.misses
      : [llamacppGate.reason || 'llamacpp quality gate failed'];
    for (const m of items) misses.push({ engine: 'llamacpp', reason: String(m) });
  }

  for (const pair of allPairs) {
    if (pair?.doppler?.qualityPass === false) {
      failingEngines.add('doppler');
      misses.push({
        engine: 'doppler',
        reason: pair.doppler.qualityMissReason || `pair ${pair.pairIndex ?? '?'} doppler quality check failed`,
      });
    }
    if (pair?.llamacpp?.qualityPass === false) {
      failingEngines.add('llamacpp');
      misses.push({
        engine: 'llamacpp',
        reason: pair.llamacpp.qualityMissReason || `pair ${pair.pairIndex ?? '?'} llamacpp quality check failed`,
      });
    }
    if (expectedTokenIds) {
      if (!Array.isArray(pair?.doppler?.generatedTokenIds)) {
        dopplerMeasuredExpectedTokens = false;
      } else if (!arraysEqual(pair.doppler.generatedTokenIds, expectedTokenIds)) {
        failingEngines.add('doppler');
        misses.push({
          engine: 'doppler',
          reason: `pair ${pair.pairIndex ?? '?'} doppler generatedTokenIds diverged from declared expectedTokenIds`,
        });
      }
      if (!Array.isArray(pair?.llamacpp?.generatedTokenIds)) {
        llamacppMeasuredExpectedTokens = false;
      } else if (!arraysEqual(pair.llamacpp.generatedTokenIds, expectedTokenIds)) {
        failingEngines.add('llamacpp');
        misses.push({
          engine: 'llamacpp',
          reason: `pair ${pair.pairIndex ?? '?'} llamacpp generatedTokenIds diverged from declared expectedTokenIds`,
        });
      }
    }
  }

  const requireTokenIdAgreement = qualityPolicy?.requireTokenIdAgreement === true;
  if (requireTokenIdAgreement && tokenIdMismatchCount > 0) {
    failingEngines.add('doppler');
    failingEngines.add('llamacpp');
    misses.push({
      engine: 'doppler',
      reason: `cross-engine greedy token-ID mismatch observed in ${tokenIdMismatchCount} pair(s) while requireTokenIdAgreement=true`,
    });
    misses.push({
      engine: 'llamacpp',
      reason: `cross-engine greedy token-ID mismatch observed in ${tokenIdMismatchCount} pair(s) while requireTokenIdAgreement=true`,
    });
  }

  const dopplerEvidencePresent = dopplerMeasuredExpectedTokens;
  const llamacppEvidencePresent = llamacppMeasuredExpectedTokens;
  const missingEvidenceEngines = [];
  if (!dopplerEvidencePresent) missingEvidenceEngines.push('doppler');
  if (!llamacppEvidencePresent) missingEvidenceEngines.push('llamacpp');

  const dopplerPassed = failingEngines.has('doppler')
    ? false
    : (dopplerEvidencePresent ? true : null);
  const llamacppPassed = failingEngines.has('llamacpp')
    ? false
    : (llamacppEvidencePresent ? true : null);

  return {
    passed: failingEngines.size === 0,
    evidenceComplete: dopplerEvidencePresent && llamacppEvidencePresent,
    missingEvidenceEngines,
    failingEngines: [...failingEngines],
    misses,
    tokenIdAgreementPolicy: {
      requireTokenIdAgreement,
      tokenIdMismatchCount,
      note: requireTokenIdAgreement
        ? 'Cross-engine token-ID mismatches fail the quality gate (requireTokenIdAgreement=true).'
        : 'Cross-engine token-ID mismatches are counted in anomalies.tokenIdMismatchCount; per-engine measured quality gates remain mandatory and cannot be waived.',
    },
    doppler: {
      passed: dopplerPassed,
      evidencePresent: dopplerEvidencePresent,
      declaredPassedIgnoredAsEvidence: dopplerGate?.passed === true && !dopplerMeasuredExpectedTokens,
      method: dopplerMeasuredExpectedTokens ? 'expected-token-ids' : null,
      misses: misses.filter((m) => m.engine === 'doppler').map((m) => m.reason),
    },
    llamacpp: {
      passed: llamacppPassed,
      evidencePresent: llamacppEvidencePresent,
      declaredPassedIgnoredAsEvidence: llamacppGate?.passed === true && !llamacppMeasuredExpectedTokens,
      method: llamacppMeasuredExpectedTokens ? 'expected-token-ids' : null,
      misses: misses.filter((m) => m.engine === 'llamacpp').map((m) => m.reason),
    },
  };
}

function classifyStatisticalThresholdBucket(ds) {
  if (ds.n === 0 || ds.R === null) return null;
  if (
    ds.n >= GOAL5_MIN_PAIRED_SAMPLES_FOR_STRICT_THRESHOLD
    && ds.ci95.sufficientSamples === true
    && ds.ci95.ciUpper !== null
    && ds.ci95.ciUpper < 1.00
  ) {
    return 'strict-threshold-met';
  }
  if (ds.R <= GOAL5_PARITY_TOLERANCE_RATIO) {
    return 'within-tolerance-parity';
  }
  return 'above-tolerance';
}

export function evaluateGoal5NativeLlamaCpp(input) {
  if (!input || typeof input !== 'object') {
    throw new Error('evaluateGoal5NativeLlamaCpp requires an input object.');
  }

  const evidenceMode = input.evidenceMode ?? 'physical';
  if (!GOAL5_EVIDENCE_MODES.includes(evidenceMode)) {
    throw new Error(
      `Goal 5 contract requires evidenceMode in ${JSON.stringify(GOAL5_EVIDENCE_MODES)}; got "${evidenceMode}".`
    );
  }

  const cell = validateDeclaredCellMetadata(input.cell);
  const precisionTrackEligibility = evaluatePrecisionTrackEligibility(cell);

  const platformGaps = Array.isArray(input.platformGaps)
    ? input.platformGaps.filter((entry) => entry != null && String(entry).trim().length > 0).map(String)
    : [];

  const contract = input.sharedContract ?? {};
  const coldPairs = Array.isArray(input.coldPairs) ? input.coldPairs : [];
  const warmupPairs = Array.isArray(input.warmupPairs) ? input.warmupPairs : [];
  const warmPairs = Array.isArray(input.warmPairs) ? input.warmPairs : [];
  const allPairs = [...coldPairs, ...warmPairs];
  const callCounts = countTimedCalls(allPairs);
  const cold = aggregatePairedPhase(coldPairs, 'cold', contract.maxTokens, callCounts);
  const warm = aggregatePairedPhase(warmPairs, 'warm', contract.maxTokens, callCounts);
  const anomalies = mergeAnomalies(cold.anomalies, warm.anomalies, input.preflightAnomalies);
  const quality = summarizeQualityGates(
    input.qualityGates,
    allPairs,
    input.qualityPolicy,
    input.sharedContract,
    anomalies.tokenIdMismatchCount
  );

  const primaryPhase = warmPairs.length > 0 || contract.warmPairs > 0 ? warm : cold;
  const ds = primaryPhase.decisionStatistic;
  const thresholdBucket = classifyStatisticalThresholdBucket(ds);

  const totalPairsCount = allPairs.length;
  const dopplerGpuVerifiedCount = cold.telemetry.dopplerGpuVerifiedCount + warm.telemetry.dopplerGpuVerifiedCount;
  const dopplerGpuUnverifiedCount = cold.telemetry.dopplerGpuUnverifiedCount + warm.telemetry.dopplerGpuUnverifiedCount;
  const llamacppGpuVerifiedCount = cold.telemetry.llamacppGpuVerifiedCount + warm.telemetry.llamacppGpuVerifiedCount;
  const llamacppGpuUnverifiedCount = cold.telemetry.llamacppGpuUnverifiedCount + warm.telemetry.llamacppGpuUnverifiedCount;
  const dopplerLogitUnverifiedCount = cold.telemetry.dopplerLogitFinitenessUnverifiedCount
    + warm.telemetry.dopplerLogitFinitenessUnverifiedCount;
  const llamacppLogitUnverifiedCount = cold.telemetry.llamacppLogitFinitenessUnverifiedCount
    + warm.telemetry.llamacppLogitFinitenessUnverifiedCount;

  const gpuProvenance = {
    dopplerVerified: totalPairsCount > 0 && dopplerGpuUnverifiedCount === 0 && dopplerGpuVerifiedCount === totalPairsCount
      && !anomalies.cpuFallbackByEngine.doppler,
    llamacppVerified: totalPairsCount > 0 && llamacppGpuUnverifiedCount === 0 && llamacppGpuVerifiedCount === totalPairsCount
      && !anomalies.cpuFallbackByEngine.llamacpp,
  };
  const missingGpuEvidenceEngines = [];
  if (totalPairsCount > 0 && !gpuProvenance.dopplerVerified) missingGpuEvidenceEngines.push('doppler');
  if (totalPairsCount > 0 && !gpuProvenance.llamacppVerified) missingGpuEvidenceEngines.push('llamacpp');

  const numericTelemetry = {
    dopplerLogitFinitenessVerified: totalPairsCount > 0 && dopplerLogitUnverifiedCount === 0,
    llamacppLogitFinitenessVerified: totalPairsCount > 0 && llamacppLogitUnverifiedCount === 0,
    byPhase: {
      cold: {
        pairCount: cold.pairCount,
        dopplerLogitFinitenessVerified: cold.pairCount > 0
          ? cold.telemetry.dopplerLogitFinitenessUnverifiedCount === 0
          : null,
        llamacppLogitFinitenessVerified: cold.pairCount > 0
          ? cold.telemetry.llamacppLogitFinitenessUnverifiedCount === 0
          : null,
      },
      warm: {
        pairCount: warm.pairCount,
        dopplerLogitFinitenessVerified: warm.pairCount > 0
          ? warm.telemetry.dopplerLogitFinitenessUnverifiedCount === 0
          : null,
        llamacppLogitFinitenessVerified: warm.pairCount > 0
          ? warm.telemetry.llamacppLogitFinitenessUnverifiedCount === 0
          : null,
      },
    },
  };
  anomalies.logitFinitenessVerified = {
    doppler: numericTelemetry.dopplerLogitFinitenessVerified,
    llamacpp: numericTelemetry.llamacppLogitFinitenessVerified,
  };

  const dopplerSpan = typeof input.executionResidency?.coldBoundaries?.dopplerSpan === 'string'
    && input.executionResidency.coldBoundaries.dopplerSpan.trim().length > 0
    ? input.executionResidency.coldBoundaries.dopplerSpan.trim()
    : 'initializeInference-model-load-plus-engine-internal-run (excludes Node start and module import)';
  const llamacppSpan = typeof input.executionResidency?.coldBoundaries?.llamacppSpan === 'string'
    && input.executionResidency.coldBoundaries.llamacppSpan.trim().length > 0
    ? input.executionResidency.coldBoundaries.llamacppSpan.trim()
    : 'process-spawn-to-health-plus-first-request (includes process start and backend init)';
  const coldSpanValidationErrors = [];
  if (dopplerSpan !== llamacppSpan) {
    coldSpanValidationErrors.push(`cold spans differ: doppler="${dopplerSpan}" vs llamacpp="${llamacppSpan}"`);
  } else if (dopplerSpan !== GOAL5_COLD_SPAN_STEPS.join('->')) {
    coldSpanValidationErrors.push(`unrecognized cold span: "${dopplerSpan}"`);
  }
  for (let i = 0; i < coldPairs.length; i += 1) {
    const pair = coldPairs[i];
    const dCheck = validateColdSpanRecord(pair?.doppler?.coldSpan);
    if (!dCheck.valid) {
      coldSpanValidationErrors.push(`cold pair ${i} doppler: ${dCheck.reason}`);
    }
    const lCheck = validateColdSpanRecord(pair?.llamacpp?.coldSpan);
    if (!lCheck.valid) {
      coldSpanValidationErrors.push(`cold pair ${i} llamacpp: ${lCheck.reason}`);
    }
    if (dCheck.valid && lCheck.valid && !arraysEqual(pair.doppler.coldSpan.steps, pair.llamacpp.coldSpan.steps)) {
      coldSpanValidationErrors.push(`cold pair ${i}: doppler and llamacpp coldSpan.steps differ`);
    }
  }
  // Derive coldBoundariesMatched strictly from identical span labels AND validated per-pair step records.
  // Never trust a bare caller-supplied coldBoundariesMatched=true when spans or step timestamps fail validation.
  const derivedColdBoundariesMatched = coldPairs.length > 0 && coldSpanValidationErrors.length === 0;

  const coldBoundaries = {
    matched: derivedColdBoundariesMatched,
    requiredSteps: [...GOAL5_COLD_SPAN_STEPS],
    dopplerSpan,
    llamacppSpan,
    validationErrors: coldSpanValidationErrors,
  };
  cold.decisionStatistic.coldBoundaries = coldBoundaries;

  const warmDopplerWorkerPids = warmPairs
    .map((pair) => pair?.doppler?.workerPid)
    .filter((pid) => Number.isInteger(pid) && pid > 0);
  const warmDopplerHarnessPids = warmPairs
    .map((pair) => pair?.doppler?.harnessPid)
    .filter((pid) => Number.isInteger(pid) && pid > 0);
  const warmDopplerLoadCounts = warmPairs
    .map((pair) => pair?.doppler?.loadCount)
    .filter((count) => Number.isInteger(count));

  const rawHarnessWarm = input.executionResidency?.harnessWarmResidency ?? null;
  const harnessObservedPids = Array.isArray(rawHarnessWarm?.observedPids)
    ? rawHarnessWarm.observedPids.filter((pid) => Number.isInteger(pid) && pid > 0)
    : [];
  const harnessSpawnCount = Number.isInteger(rawHarnessWarm?.harnessSpawnCount)
    ? rawHarnessWarm.harnessSpawnCount
    : null;
  const harnessInitCount = Number.isInteger(rawHarnessWarm?.harnessInitCount)
    ? rawHarnessWarm.harnessInitCount
    : null;
  const harnessSinglePid = harnessObservedPids.length === 1 ? harnessObservedPids[0] : null;
  const harnessWarmConsistentWithPairs = warmPairs.length > 0
    && harnessSinglePid !== null
    && warmDopplerWorkerPids.length === warmPairs.length
    && warmDopplerWorkerPids.every((pid) => pid === harnessSinglePid)
    && warmDopplerHarnessPids.length === warmPairs.length
    && warmDopplerHarnessPids.every((pid) => pid === harnessSinglePid)
    && warmDopplerLoadCounts.length === warmPairs.length
    && warmDopplerLoadCounts.every((count) => count === 1);

  const harnessWarmVerified = Boolean(
    warmPairs.length > 0
    && rawHarnessWarm
    && harnessSpawnCount === 1
    && harnessInitCount === 1
    && harnessSinglePid !== null
    && rawHarnessWarm.allProcessAliveDuringWarm === true
    && rawHarnessWarm.workerPidMatchesHarnessPid === true
    && harnessWarmConsistentWithPairs
  );

  // Derive warm residency from harness-measured process handle evidence, never worker self-report alone.
  const dopplerWarmResident = input.executionResidency?.dopplerWarmResident === true && harnessWarmVerified;

  // Derive cold fresh-process residency for Doppler from per-pair PID evidence:
  // every cold pair must report matching positive integer workerPid === harnessPid,
  // all cold PIDs must be distinct, and none may reuse the warm worker PID.
  const coldDopplerPids = [];
  let coldDopplerPidsValid = true;
  for (const pair of coldPairs) {
    const wPid = pair?.doppler?.workerPid;
    const hPid = pair?.doppler?.harnessPid;
    if (!Number.isInteger(wPid) || wPid <= 0 || !Number.isInteger(hPid) || hPid <= 0 || wPid !== hPid) {
      coldDopplerPidsValid = false;
    } else {
      coldDopplerPids.push(wPid);
    }
  }
  const distinctColdDopplerPids = [...new Set(coldDopplerPids)];
  const warmPidSet = new Set(warmDopplerWorkerPids);
  if (harnessSinglePid !== null) warmPidSet.add(harnessSinglePid);
  const coldReusesWarmPid = distinctColdDopplerPids.some((pid) => warmPidSet.has(pid));
  const dopplerColdPidEvidenceVerified = coldPairs.length === 0
    || (coldDopplerPidsValid
      && distinctColdDopplerPids.length === coldPairs.length
      && !coldReusesWarmPid);
  const dopplerColdFreshProcessPerPair = input.executionResidency?.dopplerColdFreshProcessPerPair === true
    && dopplerColdPidEvidenceVerified;

  const executionResidency = {
    dopplerWarmResident,
    warmDopplerWorkerPid: harnessWarmVerified ? harnessSinglePid : null,
    warmDopplerDistinctWorkerPids: [...new Set(warmDopplerWorkerPids)],
    warmDopplerLoadCountConsistent: warmPairs.length > 0
      && warmDopplerLoadCounts.length === warmPairs.length
      && warmDopplerLoadCounts.every((count) => count === 1),
    harnessWarmResidency: {
      observedPids: harnessObservedPids,
      harnessSpawnCount,
      harnessInitCount,
      allProcessAliveDuringWarm: rawHarnessWarm?.allProcessAliveDuringWarm === true,
      workerPidMatchesHarnessPid: rawHarnessWarm?.workerPidMatchesHarnessPid === true,
      verified: harnessWarmVerified,
    },
    llamacppColdFreshProcessPerPair: input.executionResidency?.llamacppColdFreshProcessPerPair === true,
    dopplerColdFreshProcessPerPair,
    coldDopplerDistinctWorkerPids: distinctColdDopplerPids,
    coldIncludesModelLoad: coldPairs.length > 0 && cold.missingColdModelLoadCount === 0,
    coldBoundariesMatched: derivedColdBoundariesMatched,
    coldBoundaries,
  };

  const provenance = {
    serverManagedByHarness: input.provenance?.serverManagedByHarness === true,
    dopplerWorkerManagedByHarness: input.provenance?.dopplerWorkerManagedByHarness === true,
    ggufSha256Verified: input.provenance?.ggufSha256Verified === true,
    dopplerSha256Verified: input.provenance?.dopplerSha256Verified === true,
  };

  const pairCountsMatched = coldPairs.length === contract.coldPairs
    && warmPairs.length === contract.warmPairs
    && warmupPairs.length === (contract.warmupPairs ?? 0);
  const completePairs = hasScheduledPairs(coldPairs, 'cold')
    && hasScheduledPairs(warmPairs, 'warm')
    && hasScheduledPairs(warmupPairs, 'warmup');
  // Warmups must finish the declared request but never enter the timed distributions.
  const warmupsComplete = completePairs && warmupPairs.every((pair) => (
    pair.requestedMaxTokens === contract.maxTokens
    && [pair.doppler, pair.llamacpp].every((sample) => (
      hasFullOutput(sample, contract.maxTokens) && !stoppedEarly(sample, contract.maxTokens)
      && (contract.expectedTokenIds == null || arraysEqual(sample.generatedTokenIds, contract.expectedTokenIds))
    ))
  ));
  const warmBoundariesMatched = warmPairs.length > 0 && warm.decisionStatistic.n === warmPairs.length;
  const hasSufficientPairedSamples = ds.n >= GOAL5_MIN_PAIRED_SAMPLES_FOR_STRICT_THRESHOLD
    && ds.ci95.sufficientSamples === true
    && ds.ci95.ciLower !== null
    && ds.ci95.ciUpper !== null
    && pairCountsMatched && completePairs
    && coldPairs.length > 0 && cold.decisionStatistic.n === coldPairs.length && warmBoundariesMatched;

  const claimGateFailures = [];
  const requestTelemetryVerified = totalPairsCount > 0
    && cold.telemetry.unverifiedCalls.length === 0 && warm.telemetry.unverifiedCalls.length === 0;
  if (totalPairsCount > 0 && !requestTelemetryVerified) claimGateFailures.push('request-telemetry-unverified');
  if (evidenceMode !== 'physical') claimGateFailures.push(`non-physical-evidence-mode:${evidenceMode}`);
  if (platformGaps.length > 0) claimGateFailures.push('platform-gap');
  if (anomalies.cpuFallbackDetected) claimGateFailures.push('cpu-fallback-detected');
  if (missingGpuEvidenceEngines.length > 0) claimGateFailures.push('gpu-evidence-missing');
  if (!precisionTrackEligibility.eligible) claimGateFailures.push('precision-track-ineligible');
  if (!quality.passed) claimGateFailures.push('quality-gate-failed');
  if (!quality.evidenceComplete) claimGateFailures.push('quality-evidence-missing');
  if (!pairCountsMatched) claimGateFailures.push('pair-count-mismatch');
  if (!completePairs) claimGateFailures.push('incomplete-pair-schedule');
  if (completePairs && !warmupsComplete) claimGateFailures.push('incomplete-warmup');
  if (warmPairs.length > 0 && !warmBoundariesMatched) claimGateFailures.push('warm-boundary-unmatched');
  if (anomalies.earlyEosCount > 0) claimGateFailures.push('early-eos');
  if (anomalies.promptTokenMismatchCount > 0) claimGateFailures.push('prompt-token-mismatch');
  if (anomalies.tokenCountMismatchCount > 0) claimGateFailures.push('token-count-mismatch');
  if (anomalies.nanLogitCount > 0) claimGateFailures.push('nan-logits-detected');
  if (anomalies.infLogitCount > 0) claimGateFailures.push('inf-logits-detected');
  if (totalPairsCount > 0 && (!numericTelemetry.dopplerLogitFinitenessVerified || !numericTelemetry.llamacppLogitFinitenessVerified)) {
    claimGateFailures.push('numeric-telemetry-unverified');
  }
  if (warmPairs.length === 0 && coldPairs.length > 0) {
    claimGateFailures.push('warm-phase-missing');
  }
  if (cold.decisionStatistic.n === 0) claimGateFailures.push('cold-phase-missing');
  if (warmPairs.length > 0 && !executionResidency.dopplerWarmResident) {
    claimGateFailures.push('doppler-warm-not-resident');
  }
  if (coldPairs.length > 0 && !executionResidency.llamacppColdFreshProcessPerPair) {
    claimGateFailures.push('llamacpp-cold-not-fresh-process');
  }
  if (coldPairs.length > 0 && !executionResidency.dopplerColdFreshProcessPerPair) {
    claimGateFailures.push('doppler-cold-not-fresh-process');
  }
  if (coldPairs.length > 0 && !executionResidency.coldIncludesModelLoad) {
    claimGateFailures.push('cold-model-load-missing');
  }
  if (coldPairs.length > 0 && !executionResidency.coldBoundariesMatched) {
    claimGateFailures.push('cold-boundary-unmatched');
  }
  if (!provenance.serverManagedByHarness) {
    claimGateFailures.push('unmanaged-attached-llamacpp-server');
  }
  if (!provenance.dopplerWorkerManagedByHarness) {
    claimGateFailures.push('unmanaged-doppler-worker');
  }
  if (!provenance.ggufSha256Verified) {
    claimGateFailures.push('gguf-sha256-unverified');
  }
  if (!provenance.dopplerSha256Verified) {
    claimGateFailures.push('doppler-sha256-unverified');
  }
  if (!hasSufficientPairedSamples) {
    claimGateFailures.push('insufficient-paired-samples');
  }
  if (input.claimGatesPassed === false) claimGateFailures.push('external-claim-gate-failed');

  // Matched elapsed results remain visible even when phase intervals cannot be reported.
  const elapsedEvidenceEligible = claimGateFailures.length === 0;
  const phaseMetrics = [cold, warm].flatMap(({ metrics }) => [
    metrics.firstTokenMs, metrics.prefillMs, metrics.decodeMs,
  ]);
  const phaseTimingsMatched = phaseMetrics.every((metric) => !metric.diagnosticOnly);
  const pairedIntervalsAvailable = cold.decisionStatistic.ci95.sufficientSamples
    && warm.decisionStatistic.ci95.sufficientSamples
    && phaseMetrics.every((metric) => metric.pairedRatio.medianOrderStatCi95.sufficientSamples);
  if (!phaseTimingsMatched) claimGateFailures.push('phase-timing-unmatched');
  if (!pairedIntervalsAvailable) claimGateFailures.push('paired-phase-ci-missing');
  const claimGatePassed = claimGateFailures.length === 0;
  const claimGates = {
    elapsedEvidenceEligible,
    requestTelemetryVerified,
    phaseTimingsMatched,
    pairedIntervalsAvailable,
    fullReportEligible: claimGatePassed,
    passed: claimGatePassed,
    claimGatePassed,
    evidenceIsPhysical: evidenceMode === 'physical',
    precisionTrackEligible: precisionTrackEligibility.eligible,
    qualityEvidenceComplete: quality.evidenceComplete,
    gpuProvenanceVerified: missingGpuEvidenceEngines.length === 0 && requestTelemetryVerified,
    numericTelemetryVerified: requestTelemetryVerified && numericTelemetry.dopplerLogitFinitenessVerified
      && numericTelemetry.llamacppLogitFinitenessVerified,
    warmResidentVerified: warmPairs.length > 0 && executionResidency.dopplerWarmResident,
    coldBoundariesMatched: executionResidency.coldBoundariesMatched,
    warmBoundariesMatched,
    pairCountsMatched,
    sufficientPairedSamples: hasSufficientPairedSamples,
    provenanceVerified: provenance.serverManagedByHarness
      && provenance.dopplerWorkerManagedByHarness
      && provenance.ggufSha256Verified
      && provenance.dopplerSha256Verified,
    failures: claimGateFailures,
  };

  const physicalMissingGpuGap = evidenceMode === 'physical' && missingGpuEvidenceEngines.length > 0;

  let verdict;
  if (platformGaps.length > 0 || anomalies.cpuFallbackDetected || physicalMissingGpuGap) {
    const reasons = [...platformGaps];
    if (anomalies.cpuFallbackDetected) {
      const engines = [
        anomalies.cpuFallbackByEngine.doppler ? 'doppler' : null,
        anomalies.cpuFallbackByEngine.llamacpp ? 'llamacpp' : null,
      ].filter(Boolean);
      reasons.push(
        `CPU fallback detected (${engines.length > 0 ? engines.join(', ') : 'unspecified engine'}); physical GPU required.`
      );
    }
    if (physicalMissingGpuGap) {
      reasons.push(
        `Positive physical GPU evidence missing for engine(s): ${missingGpuEvidenceEngines.join(', ')}.`
      );
    }
    verdict = {
      status: 'platform-gap',
      thresholdBucket,
      belowUnityCiUpper: false,
      withinTolerance: false,
      claimGatePassed: false,
      claimable: false,
      qualifiesForDeclaredTrack: false,
      label: evidenceMode === 'mock' ? 'platform-gap (mock, non-claimable)' : 'platform-gap',
      decisionPhase: primaryPhase.phase,
      R: ds.R,
      ciLower: ds.ci95.ciLower,
      ciUpper: ds.ci95.ciUpper,
      displayRateRatio: ds.displayRateRatio,
      failingEngines: [],
      reasons,
    };
  } else if (
    !quality.passed
    || anomalies.earlyEosCount > 0
    || anomalies.promptTokenMismatchCount > 0
    || anomalies.tokenCountMismatchCount > 0
    || anomalies.nanLogitCount > 0
    || anomalies.infLogitCount > 0
    || !precisionTrackEligibility.eligible
  ) {
    const reasons = [];
    const failingEngines = new Set(quality.failingEngines);
    for (const miss of quality.misses) {
      reasons.push(`${miss.engine}: ${miss.reason}`);
    }
    if (anomalies.promptTokenMismatchCount > 0) {
      reasons.push(`Prompt token ID mismatch observed in ${anomalies.promptTokenMismatchCount} pair(s).`);
    }
    if (anomalies.earlyEosCount > 0) {
      if (anomalies.earlyEosByEngine.doppler > 0) failingEngines.add('doppler');
      if (anomalies.earlyEosByEngine.llamacpp > 0) failingEngines.add('llamacpp');
      reasons.push(`Early stops observed in ${anomalies.earlyEosCount} engine run(s).`);
    }
    if (anomalies.tokenCountMismatchCount > 0) {
      reasons.push(`Generated token count mismatch observed in ${anomalies.tokenCountMismatchCount} pair(s).`);
    }
    if (anomalies.nanLogitCount > 0) {
      if (anomalies.nanLogitByEngine.doppler > 0) failingEngines.add('doppler');
      if (anomalies.nanLogitByEngine.llamacpp > 0) failingEngines.add('llamacpp');
      reasons.push(`NaN logits observed (count=${anomalies.nanLogitCount}).`);
    }
    if (anomalies.infLogitCount > 0) {
      if (anomalies.infLogitByEngine.doppler > 0) failingEngines.add('doppler');
      if (anomalies.infLogitByEngine.llamacpp > 0) failingEngines.add('llamacpp');
      reasons.push(`Inf logits observed (count=${anomalies.infLogitCount}).`);
    }
    if (!precisionTrackEligibility.eligible) {
      reasons.push(...precisionTrackEligibility.reasons);
    }
    verdict = {
      status: 'quality-gate-failed',
      thresholdBucket,
      belowUnityCiUpper: false,
      withinTolerance: false,
      claimGatePassed: false,
      claimable: false,
      qualifiesForDeclaredTrack: false,
      label: evidenceMode === 'mock' ? 'quality-gate-failed (mock, non-claimable)' : 'quality-gate-failed',
      decisionPhase: primaryPhase.phase,
      R: ds.R,
      ciLower: ds.ci95.ciLower,
      ciUpper: ds.ci95.ciUpper,
      displayRateRatio: ds.displayRateRatio,
      failingEngines: [...failingEngines],
      reasons,
    };
  } else if (ds.n === 0 || ds.R === null) {
    verdict = {
      status: 'platform-gap',
      thresholdBucket: null,
      belowUnityCiUpper: false,
      withinTolerance: false,
      claimGatePassed: false,
      claimable: false,
      qualifiesForDeclaredTrack: false,
      label: evidenceMode === 'mock' ? 'platform-gap (mock, non-claimable)' : 'platform-gap',
      decisionPhase: primaryPhase.phase,
      R: null,
      ciLower: null,
      ciUpper: null,
      displayRateRatio: null,
      failingEngines: [],
      reasons: ['No valid paired end-to-end timing samples available.'],
    };
  } else if (claimGatePassed && thresholdBucket === 'strict-threshold-met') {
    verdict = {
      status: 'strict-threshold-met',
      thresholdBucket,
      belowUnityCiUpper: true,
      withinTolerance: true,
      claimGatePassed: true,
      claimable: true,
      qualifiesForDeclaredTrack: true,
      label: 'strict-threshold-met',
      decisionPhase: primaryPhase.phase,
      R: ds.R,
      ciLower: ds.ci95.ciLower,
      ciUpper: ds.ci95.ciUpper,
      displayRateRatio: ds.displayRateRatio,
      failingEngines: [],
      reasons: [
        `Quality and claim gates passed; R=${ds.R.toFixed(4)} with exact 95% median CI upper bound `
        + `${ds.ci95.ciUpper.toFixed(4)} < 1.00 (n=${ds.n}).`,
      ],
    };
  } else if (ds.R <= GOAL5_PARITY_TOLERANCE_RATIO) {
    const reasons = [];
    if (evidenceMode === 'mock') {
      reasons.push(
        `Mock evidence mode (non-claimable); R=${ds.R.toFixed(4)} (thresholdBucket=${thresholdBucket}), `
        + 'claim gate requires physical hardware evidence.'
      );
    } else if (!claimGatePassed) {
      reasons.push(
        `R=${ds.R.toFixed(4)} <= ${GOAL5_PARITY_TOLERANCE_RATIO.toFixed(2)}, but claim gate did not pass `
        + `(${claimGateFailures.join(', ')}); classified as within-tolerance-parity (non-claimable).`
      );
    } else if (ds.R < 1.00 && (ds.ci95.ciUpper === null || ds.ci95.ciUpper >= 1.00)) {
      reasons.push(
        `R=${ds.R.toFixed(4)} < 1.00, but 95% median CI upper bound (${ds.ci95.ciUpper?.toFixed(4) ?? 'null'}) >= 1.00; `
        + 'classified as within-tolerance-parity (strict threshold not met).'
      );
    } else {
      reasons.push(
        `Quality and claim gates passed and R=${ds.R.toFixed(4)} <= ${GOAL5_PARITY_TOLERANCE_RATIO.toFixed(2)}; `
        + 'classified as within-tolerance-parity (strict threshold not met).'
      );
    }
    verdict = {
      status: 'within-tolerance-parity',
      thresholdBucket,
      belowUnityCiUpper: false,
      withinTolerance: true,
      claimGatePassed,
      claimable: claimGatePassed,
      qualifiesForDeclaredTrack: claimGatePassed,
      label: evidenceMode === 'mock'
        ? 'within-tolerance-parity (mock, non-claimable)'
        : (claimGatePassed
          ? 'within-tolerance-parity (strict threshold not met)'
          : 'within-tolerance-parity (non-claimable)'),
      decisionPhase: primaryPhase.phase,
      R: ds.R,
      ciLower: ds.ci95.ciLower,
      ciUpper: ds.ci95.ciUpper,
      displayRateRatio: ds.displayRateRatio,
      failingEngines: [],
      reasons,
    };
  } else {
    verdict = {
      status: 'above-tolerance',
      thresholdBucket,
      belowUnityCiUpper: false,
      withinTolerance: false,
      claimGatePassed,
      claimable: claimGatePassed,
      qualifiesForDeclaredTrack: false,
      label: evidenceMode === 'mock'
        ? 'above-tolerance (mock, non-claimable)'
        : (claimGatePassed ? 'above-tolerance' : 'above-tolerance (non-claimable)'),
      decisionPhase: primaryPhase.phase,
      R: ds.R,
      ciLower: ds.ci95.ciLower,
      ciUpper: ds.ci95.ciUpper,
      displayRateRatio: ds.displayRateRatio,
      failingEngines: [],
      reasons: [
        claimGatePassed
          ? `Quality and claim gates passed, but R=${ds.R.toFixed(4)} > ${GOAL5_PARITY_TOLERANCE_RATIO.toFixed(2)} tolerance threshold.`
          : `R=${ds.R.toFixed(4)} > ${GOAL5_PARITY_TOLERANCE_RATIO.toFixed(2)} tolerance threshold (non-claimable: ${claimGateFailures.join(', ')}).`,
      ],
    };
  }

  return {
    schema: GOAL5_NATIVE_LLAMACPP_SCHEMA,
    generatedAt: input.generatedAt ?? new Date().toISOString(),
    evidenceMode,
    claimable: verdict.claimable,
    claimGatePassed: claimGates.claimGatePassed,
    cell,
    precisionTrackEligibility,
    sharedContract: input.sharedContract ?? null,
    engineOverlays: input.engineOverlays ?? null,
    provenance,
    executionResidency,
    gpuProvenance,
    numericTelemetry,
    quality,
    claimGates,
    platformGaps,
    anomalies,
    phases: {
      cold,
      warm,
    },
    verdict,
    rawSamples: {
      cold: coldPairs,
      warm: warmPairs,
      warmup: warmupPairs,
    },
  };
}
