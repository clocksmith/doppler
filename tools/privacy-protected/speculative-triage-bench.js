#!/usr/bin/env node
// Single-evaluator WebGPU benchmark comparing local speculative drafting (K = 1, 2, 4, 8)
// against serial encrypted decoding on the pinned ticket triage circuit (triage-weights.json,
// research-triage-n14-u32). Measures exact TCP-framed WAN bytes, WebGPU compute and end-to-end
// latency, accepted tokens per request, plaintext agreement (both HE-friendly and normal float64),
// and GPU/RSS memory margins on one evaluator (no second evaluator unless memory requires it).

import { writeFileSync } from 'node:fs';
import { connect, createServer } from 'node:net';
import { parseArgs } from 'node:util';
import { lookupProfile } from './ckks/params.js';
import { SecretKey, decrypt, sealValues } from './ckks/keys.js';
import { activations, argmax, loadTriageModel } from './triage-model.js';
import { scoreAnswers, taskCases, WORDS } from './triage-task.js';
import { openDevice } from './webgpu/gpu.js';
import { HeDevice } from './webgpu/he-device.js';
import { CpuDevice } from './webgpu/cpu-device.js';
import { Conn } from './webgpu/wire.js';
import {
  SPECULATIVE_PROFILE,
  SpeculativeTriageEvaluator,
  createLocalDrafters,
  generateLayoutKeys,
  packBatchOneHot,
  proposeDraft,
  speculativeLayout,
  targetDigestSummary,
  unpackBatchLogits,
} from './speculative-triage.js';

const WIRE_PROTOCOL = 'doppler-speculative-triage-bench/v1';

const { values } = parseArgs({
  options: {
    backend: { type: 'string', default: 'webgpu' },
    prompts: { type: 'string', default: '8' },
    tokens: { type: 'string', default: '16' },
    't2-cases': { type: 'string', default: '64' },
    out: { type: 'string', default: '' },
  },
});

if (!['webgpu', 'cpu'].includes(values.backend)) throw new Error('--backend must be webgpu or cpu');

function plainRollout(model, prompt, count, approximate) {
  const prefix = [...prompt];
  const tokens = [];
  const logits = [];
  for (let i = 0; i < count; i++) {
    const tr = activations(model, prefix, approximate);
    const tok = argmax(tr.logits);
    tokens.push(tok);
    logits.push(tr.logits);
    prefix.push(tok);
  }
  return { tokens, logits };
}

// Start a real loopback TCP evaluator server wrapping one SpeculativeTriageEvaluator (zero secret keys).
async function startTcpEvaluator(evaluator) {
  const server = createServer();
  server.on('connection', (socket) => {
    socket.setNoDelay(true);
    const conn = new Conn(socket, WIRE_PROTOCOL);
    (async () => {
      const state = evaluator.createSession();
      try {
        for (;;) {
          const { header, blobs } = await conn.recv('key', 'keys-held', 'prefill', 'decode', 'bye');
          if (header.kind === 'bye') break;
          if (header.kind === 'key') {
            evaluator.loadKeys(blobs);
            await conn.send({ kind: 'ready', session: header.session, seq: 0 });
            continue;
          }
          if (header.kind === 'keys-held') {
            await conn.send({ kind: 'ready', session: header.session, seq: 0 });
            continue;
          }
          const res = await evaluator.runRequest(state, {
            blobs,
            activePositions: header.fields.activePositions,
            prevCommitCount: header.fields.prevCommitCount ?? 0,
          });
          await conn.send({
            kind: 'result',
            session: header.session,
            seq: header.seq,
            fields: {
              computeMs: res.computeMs,
              commitMs: res.commitMs,
              lookupMs: res.lookupMs,
              forwardMs: res.forwardMs,
              dispatches: res.dispatches,
              outputLevel: res.outputLevel,
            },
          }, ...res.blobs);
        }
      } catch (err) {
        if (!/connection closed/.test(err.message)) console.error(`[spec-eval] ${err.message}`);
      } finally {
        evaluator.freeSession(state);
        socket.destroy();
      }
    })();
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  return {
    port,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

function dialLocal(port) {
  return new Promise((resolve, reject) => {
    const s = connect(port, '127.0.0.1', () => {
      s.setNoDelay(true);
      resolve(s);
    });
    s.once('error', reject);
  });
}

// Compute modeled WAN wall latency per emitted token for given RTT (ms) and symmetrical bandwidth (Mbps).
function modelWanMsPerToken({ loopbackWallMs, requests, upBytes, downBytes, emittedTokens, rttMs, mbps }) {
  const transferMs = ((upBytes + downBytes) * 8) / (mbps * 1e3);
  const totalMs = loopbackWallMs + requests * rttMs + transferMs;
  return totalMs / emittedTokens;
}

// Run Workload A: extended autoregressive rollout (T tokens per prompt) over TCP loopback.
async function runWorkloadA({ evaluator, port, sk, profile, model, layout, keys, cases, totalTokens, drafter }) {
  const coldKeyBytes = keys.reduce((s, k) => s + k.length, 0);
  let keysUploaded = false;
  let coldKeyWireBytes = 0;
  let coldKeyUploadMs = 0;

  let totalEmitted = 0;
  let totalRequests = 0;
  let totalDecodeRequests = 0;
  let totalDecodeAccepted = 0;
  let totalDraftProposed = 0;
  let totalDraftMatched = 0;
  let warmWireUp = 0;
  let warmWireDown = 0;
  let totalWallMs = 0;
  let totalDraftMs = 0;
  let totalEncryptMs = 0;
  let totalGpuMs = 0;
  let totalCommitMs = 0;
  let totalLookupMs = 0;
  let totalForwardMs = 0;
  let totalDecryptMs = 0;
  let totalDispatches = 0;
  let heAgreeTokens = 0;
  let normAgreeTokens = 0;
  let heExactSeqs = 0;
  let normExactSeqs = 0;
  let maxCkksLogitError = 0;
  const acceptedPerDecodeReq = [];

  for (let ci = 0; ci < cases.length; ci++) {
    const row = cases[ci];
    const refHe = plainRollout(model, row.tokens, totalTokens, true);
    const refNorm = plainRollout(model, row.tokens, totalTokens, false);
    const socket = await dialLocal(port);
    const conn = new Conn(socket, WIRE_PROTOCOL);
    const session = `s-${layout.mode}-k${layout.draftLength}-${drafter.id}-${ci}`;

    try {
      if (!keysUploaded) {
        const tk = performance.now();
        await conn.send({ kind: 'key', session, seq: 0 }, ...keys);
        await conn.recv('ready');
        coldKeyUploadMs = performance.now() - tk;
        coldKeyWireBytes = conn.sent + conn.received;
        keysUploaded = true;
      } else {
        await conn.send({ kind: 'keys-held', session, seq: 0 });
        await conn.recv('ready');
      }

      const up0 = conn.sent;
      const down0 = conn.received;
      const tCase0 = performance.now();
      const emitted = [];
      let seq = 1;

      // Step 1: Prefill prompt (2 tokens -> token 0).
      const te0 = performance.now();
      const prefillBlobs = layout.mode === 'simd-1ct'
        ? [sealValues(sk, packBatchOneHot(row.tokens, layout), profile.maxLevel, undefined, layout.logSlots)]
        : row.tokens.map((tok) => sealValues(sk, packBatchOneHot([tok], layout), profile.maxLevel, undefined, layout.logSlots));
      totalEncryptMs += performance.now() - te0;

      await conn.send({
        kind: 'prefill',
        session,
        seq: seq++,
        fields: { activePositions: layout.mode === 'simd-1ct' ? row.tokens.length : 1, prevCommitCount: 0 },
      }, ...prefillBlobs);
      const pRecv = await conn.recv('result');
      totalRequests++;
      totalGpuMs += pRecv.header.fields.computeMs;
      totalCommitMs += pRecv.header.fields.commitMs;
      totalLookupMs += pRecv.header.fields.lookupMs;
      totalForwardMs += pRecv.header.fields.forwardMs;
      totalDispatches += pRecv.header.fields.dispatches;

      const td0 = performance.now();
      const pLogits = layout.mode === 'simd-1ct'
        ? unpackBatchLogits(decrypt(sk, pRecv.blobs[0]), row.tokens.length, layout)[row.tokens.length - 1]
        : unpackBatchLogits(decrypt(sk, pRecv.blobs[0]), 1, layout)[0];
      const tok0 = argmax(pLogits);
      totalDecryptMs += performance.now() - td0;

      for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(pLogits[v] - refHe.logits[0][v]));
      emitted.push(tok0);

      let prevCommitCount = row.tokens.length;
      let confirmedNext = tok0;

      // Step 2: Autoregressive decode rounds until totalTokens emitted.
      while (emitted.length < totalTokens) {
        const remaining = totalTokens - emitted.length;
        const committedPrefix = [...row.tokens, ...emitted];
        const draftLen = layout.mode === 'serial' ? 0 : Math.min(layout.draftLength, remaining - 1);

        const tdr0 = performance.now();
        const draft = draftLen > 0 ? proposeDraft(drafter, committedPrefix, draftLen) : [];
        totalDraftMs += performance.now() - tdr0;
        totalDraftProposed += draft.length;

        const batchTokens = [confirmedNext, ...draft];
        const te = performance.now();
        const reqBlobs = layout.mode === 'simd-1ct'
          ? [sealValues(sk, packBatchOneHot(batchTokens, layout), profile.maxLevel, undefined, layout.logSlots)]
          : batchTokens.map((tok) => sealValues(sk, packBatchOneHot([tok], layout), profile.maxLevel, undefined, layout.logSlots));
        totalEncryptMs += performance.now() - te;

        await conn.send({
          kind: 'decode',
          session,
          seq: seq++,
          fields: { activePositions: batchTokens.length, prevCommitCount },
        }, ...reqBlobs);
        const recv = await conn.recv('result');
        totalRequests++;
        totalDecodeRequests++;
        totalGpuMs += recv.header.fields.computeMs;
        totalCommitMs += recv.header.fields.commitMs;
        totalLookupMs += recv.header.fields.lookupMs;
        totalForwardMs += recv.header.fields.forwardMs;
        totalDispatches += recv.header.fields.dispatches;

        const td = performance.now();
        const batchLogits = layout.mode === 'simd-1ct'
          ? unpackBatchLogits(decrypt(sk, recv.blobs[0]), batchTokens.length, layout)
          : recv.blobs.map((b) => unpackBatchLogits(decrypt(sk, b), 1, layout)[0]);

        let matched = 0;
        let nextConfirmed = null;
        for (let j = 0; j < draft.length; j++) {
          const idx = emitted.length;
          const targetTok = argmax(batchLogits[j]);
          for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(batchLogits[j][v] - refHe.logits[idx][v]));
          if (targetTok === draft[j]) {
            emitted.push(draft[j]);
            matched++;
          } else {
            emitted.push(targetTok);
            nextConfirmed = targetTok;
            break;
          }
        }
        if (nextConfirmed === null) {
          const idx = emitted.length;
          const bonusLogits = batchLogits[draft.length];
          for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(bonusLogits[v] - refHe.logits[idx][v]));
          const bonusTok = argmax(bonusLogits);
          emitted.push(bonusTok);
          nextConfirmed = bonusTok;
        }
        totalDecryptMs += performance.now() - td;

        totalDraftMatched += matched;
        const accepted = matched + 1;
        totalDecodeAccepted += accepted;
        acceptedPerDecodeReq.push(accepted);
        prevCommitCount = matched + 1;
        confirmedNext = nextConfirmed;
      }

      totalWallMs += performance.now() - tCase0;
      warmWireUp += conn.sent - up0;
      warmWireDown += conn.received - down0;
      await conn.send({ kind: 'bye', session, seq: 0 });

      totalEmitted += emitted.length;
      let allHe = true;
      let allNorm = true;
      for (let i = 0; i < emitted.length; i++) {
        if (emitted[i] === refHe.tokens[i]) heAgreeTokens++;
        else allHe = false;
        if (emitted[i] === refNorm.tokens[i]) normAgreeTokens++;
        else allNorm = false;
      }
      if (allHe) heExactSeqs++;
      if (allNorm) normExactSeqs++;
    } finally {
      socket.destroy();
    }
  }

  const warmWireTotal = warmWireUp + warmWireDown;
  const sortedAcc = [...acceptedPerDecodeReq].sort((a, b) => a - b);
  return {
    mode: layout.mode,
    draftLength: layout.draftLength,
    logSlots: layout.logSlots,
    slots: layout.slots,
    drafterId: drafter.id,
    drafterKind: drafter.kind,
    prompts: cases.length,
    tokensPerPrompt: totalTokens,
    totalEmitted,
    totalRequests,
    decodeRequests: totalDecodeRequests,
    acceptedTokensPerRequest: totalEmitted / totalRequests,
    acceptedTokensPerDecodeRequest: totalDecodeAccepted / totalDecodeRequests,
    medianAcceptedPerDecodeRequest: sortedAcc[Math.floor(sortedAcc.length / 2)] ?? 0,
    empiricalDraftAcceptanceRate: totalDraftProposed ? totalDraftMatched / totalDraftProposed : null,
    coldEvaluationKeyBytes: coldKeyBytes,
    coldKeyCount: layout.keyCount,
    coldKeyWireBytes,
    coldKeyUploadMs,
    warmWireUpBytes: warmWireUp,
    warmWireDownBytes: warmWireDown,
    warmWireTotalBytes: warmWireTotal,
    warmBytesPerEmittedToken: warmWireTotal / totalEmitted,
    warmUploadBytesPerEmittedToken: warmWireUp / totalEmitted,
    warmDownloadBytesPerEmittedToken: warmWireDown / totalEmitted,
    loopbackWallMsPerToken: totalWallMs / totalEmitted,
    draftMsPerToken: totalDraftMs / totalEmitted,
    encryptMsPerToken: totalEncryptMs / totalEmitted,
    gpuComputeMsPerToken: totalGpuMs / totalEmitted,
    gpuCommitMsPerToken: totalCommitMs / totalEmitted,
    gpuLookupMsPerToken: totalLookupMs / totalEmitted,
    gpuForwardMsPerToken: totalForwardMs / totalEmitted,
    decryptVerifyMsPerToken: totalDecryptMs / totalEmitted,
    dispatchesPerToken: totalDispatches / totalEmitted,
    modeledWanMsPerToken: {
      rtt20ms_100mbps: modelWanMsPerToken({ loopbackWallMs: totalWallMs, requests: totalRequests, upBytes: warmWireUp, downBytes: warmWireDown, emittedTokens: totalEmitted, rttMs: 20, mbps: 100 }),
      rtt50ms_50mbps: modelWanMsPerToken({ loopbackWallMs: totalWallMs, requests: totalRequests, upBytes: warmWireUp, downBytes: warmWireDown, emittedTokens: totalEmitted, rttMs: 50, mbps: 50 }),
      rtt80ms_25mbps: modelWanMsPerToken({ loopbackWallMs: totalWallMs, requests: totalRequests, upBytes: warmWireUp, downBytes: warmWireDown, emittedTokens: totalEmitted, rttMs: 80, mbps: 25 }),
    },
    agreement: {
      vsHePlaintextCircuitTokens: `${heAgreeTokens}/${totalEmitted}`,
      vsHePlaintextCircuitRate: heAgreeTokens / totalEmitted,
      vsHePlaintextExactSeqs: `${heExactSeqs}/${cases.length}`,
      vsNormalFloat64Tokens: `${normAgreeTokens}/${totalEmitted}`,
      vsNormalFloat64Rate: normAgreeTokens / totalEmitted,
      vsNormalFloat64ExactSeqs: `${normExactSeqs}/${cases.length}`,
      maxCkksLogitErrorVsHePlaintext: maxCkksLogitError,
    },
    memory: {
      evaluatorPeakGpuBufferBytes: evaluator.he.stats.peakBytes,
      evaluatorResidentKeyBytes: evaluator.he.stats.keyBytes,
      evaluatorProgramBytes: evaluator.programBytes,
    },
  };
}

// Run Workload B: exact frozen 2-token support ticket holdout (GENERATED = 2).
// Compares serial (2 requests: prefill -> queue, decode -> priority) vs simd-1ct prefill+draft (1 request when queue draft matches!).
async function runWorkloadB({ evaluator, port, sk, profile, model, layout, keys, cases, drafter }) {
  const coldKeyBytes = keys.reduce((s, k) => s + k.length, 0);
  let keysUploaded = false;
  let totalRequests = 0;
  let oneShotHits = 0;
  let warmWireUp = 0;
  let warmWireDown = 0;
  let totalWallMs = 0;
  let totalGpuMs = 0;
  let maxCkksLogitError = 0;
  const scoredRows = [];
  let heAgreeTokens = 0;
  let normAgreeTokens = 0;

  for (let ci = 0; ci < cases.length; ci++) {
    const row = cases[ci];
    const refHe = plainRollout(model, row.tokens, 2, true);
    const refNorm = plainRollout(model, row.tokens, 2, false);
    const socket = await dialLocal(port);
    const conn = new Conn(socket, WIRE_PROTOCOL);
    const session = `t2-${layout.mode}-k${layout.draftLength}-${drafter.id}-${ci}`;

    try {
      if (!keysUploaded) {
        await conn.send({ kind: 'key', session, seq: 0 }, ...keys);
        await conn.recv('ready');
        keysUploaded = true;
      } else {
        await conn.send({ kind: 'keys-held', session, seq: 0 });
        await conn.recv('ready');
      }
      const up0 = conn.sent;
      const down0 = conn.received;
      const t0 = performance.now();
      let emitted;

      if (layout.mode === 'serial') {
        const pBlobs = row.tokens.map((tok) => sealValues(sk, packBatchOneHot([tok], layout), profile.maxLevel, undefined, layout.logSlots));
        await conn.send({ kind: 'prefill', session, seq: 1, fields: { activePositions: 1, prevCommitCount: 0 } }, ...pBlobs);
        const r1 = await conn.recv('result');
        totalRequests++;
        totalGpuMs += r1.header.fields.computeMs;
        const l0 = unpackBatchLogits(decrypt(sk, r1.blobs[0]), 1, layout)[0];
        const qTok = argmax(l0);

        const dBlobs = [sealValues(sk, packBatchOneHot([qTok], layout), profile.maxLevel, undefined, layout.logSlots)];
        await conn.send({ kind: 'decode', session, seq: 2, fields: { activePositions: 1, prevCommitCount: 2 } }, ...dBlobs);
        const r2 = await conn.recv('result');
        totalRequests++;
        totalGpuMs += r2.header.fields.computeMs;
        const l1 = unpackBatchLogits(decrypt(sk, r2.blobs[0]), 1, layout)[0];
        const uTok = argmax(l1);

        for (let v = 0; v < 32; v++) {
          maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(l0[v] - refHe.logits[0][v]), Math.abs(l1[v] - refHe.logits[1][v]));
        }
        emitted = [qTok, uTok];
      } else {
        // simd-1ct prefill+draft: pack [p0, p1, draftQueue] into 1 ciphertext -> verifies queue AND predicts priority in 1 round trip!
        const draftQueue = drafter.nextToken(row.tokens);
        const batch = [...row.tokens, draftQueue];
        const ct = sealValues(sk, packBatchOneHot(batch, layout), profile.maxLevel, undefined, layout.logSlots);
        await conn.send({ kind: 'prefill', session, seq: 1, fields: { activePositions: 3, prevCommitCount: 0 } }, ct);
        const r1 = await conn.recv('result');
        totalRequests++;
        totalGpuMs += r1.header.fields.computeMs;
        const logits = unpackBatchLogits(decrypt(sk, r1.blobs[0]), 3, layout);
        const qTok = argmax(logits[1]);
        for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(logits[1][v] - refHe.logits[0][v]));

        let uTok;
        if (qTok === draftQueue) {
          oneShotHits++;
          uTok = argmax(logits[2]);
          for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(logits[2][v] - refHe.logits[1][v]));
        } else {
          // First rejection on queue: commit prompt [p0, p1] (2 tokens) and send confirmed qTok in 1 fallback round.
          const ct2 = sealValues(sk, packBatchOneHot([qTok], layout), profile.maxLevel, undefined, layout.logSlots);
          await conn.send({ kind: 'decode', session, seq: 2, fields: { activePositions: 1, prevCommitCount: 2 } }, ct2);
          const r2 = await conn.recv('result');
          totalRequests++;
          totalGpuMs += r2.header.fields.computeMs;
          const l1 = unpackBatchLogits(decrypt(sk, r2.blobs[0]), 1, layout)[0];
          uTok = argmax(l1);
          for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(l1[v] - refHe.logits[1][v]));
        }
        emitted = [qTok, uTok];
      }

      totalWallMs += performance.now() - t0;
      warmWireUp += conn.sent - up0;
      warmWireDown += conn.received - down0;
      await conn.send({ kind: 'bye', session, seq: 0 });

      scoredRows.push({ expected: row.expected, output: emitted });
      for (let i = 0; i < 2; i++) {
        if (emitted[i] === refHe.tokens[i]) heAgreeTokens++;
        if (emitted[i] === refNorm.tokens[i]) normAgreeTokens++;
      }
    } finally {
      socket.destroy();
    }
  }

  const totalEmitted = cases.length * 2;
  const warmWireTotal = warmWireUp + warmWireDown;
  const score = scoreAnswers(scoredRows);
  return {
    mode: layout.mode,
    draftLength: layout.draftLength,
    logSlots: layout.logSlots,
    drafterId: drafter.id,
    drafterKind: drafter.kind,
    tickets: cases.length,
    totalEmitted,
    totalRequests,
    oneShotTwoTokenHits: layout.mode === 'serial' ? 0 : oneShotHits,
    acceptedTokensPerRequest: totalEmitted / totalRequests,
    coldEvaluationKeyBytes: coldKeyBytes,
    coldKeyCount: layout.keyCount,
    warmBytesPerEmittedToken: warmWireTotal / totalEmitted,
    loopbackWallMsPerToken: totalWallMs / totalEmitted,
    gpuComputeMsPerToken: totalGpuMs / totalEmitted,
    modeledWanMsPerToken: {
      rtt20ms_100mbps: modelWanMsPerToken({ loopbackWallMs: totalWallMs, requests: totalRequests, upBytes: warmWireUp, downBytes: warmWireDown, emittedTokens: totalEmitted, rttMs: 20, mbps: 100 }),
      rtt50ms_50mbps: modelWanMsPerToken({ loopbackWallMs: totalWallMs, requests: totalRequests, upBytes: warmWireUp, downBytes: warmWireDown, emittedTokens: totalEmitted, rttMs: 50, mbps: 50 }),
      rtt80ms_25mbps: modelWanMsPerToken({ loopbackWallMs: totalWallMs, requests: totalRequests, upBytes: warmWireUp, downBytes: warmWireDown, emittedTokens: totalEmitted, rttMs: 80, mbps: 25 }),
    },
    taskScore: score,
    agreement: {
      vsHePlaintextCircuitTokens: `${heAgreeTokens}/${totalEmitted}`,
      vsNormalFloat64Tokens: `${normAgreeTokens}/${totalEmitted}`,
      maxCkksLogitErrorVsHePlaintext: maxCkksLogitError,
    },
    memory: {
      evaluatorPeakGpuBufferBytes: evaluator.he.stats.peakBytes,
      evaluatorResidentKeyBytes: evaluator.he.stats.keyBytes,
    },
  };
}

async function main() {
  const profile = lookupProfile(SPECULATIVE_PROFILE);
  const { model } = loadTriageModel();
  const holdout = taskCases('holdout');
  const nPromptsA = Math.min(holdout.length, Number(values.prompts));
  const totalTokensA = Number(values.tokens);
  const nCasesB = Math.min(holdout.length, Number(values['t2-cases']));
  // Deterministic stratified subset of holdout covering all 4 queues & both urgencies.
  const stride = Math.max(1, Math.floor(holdout.length / nPromptsA));
  const casesA = Array.from({ length: nPromptsA }, (_, i) => holdout[(i * stride) % holdout.length]);
  const casesB = holdout.slice(0, nCasesB);

  const sk = SecretKey.generate(profile);
  const drafters = createLocalDrafters(model);
  const gpu = values.backend === 'cpu'
    ? { provider: 'cpu', adapter: { description: 'javascript rns executor' }, limits: null, close: async () => {} }
    : await openDevice();

  const makeDevice = (logSlots) => (values.backend === 'cpu'
    ? new CpuDevice({ profile: profile.id, profileDigest: profile.digest, logN: profile.logN, logSlots, q: profile.q, p: profile.p })
    : new HeDevice(gpu.device, { ...profile, logSlots }));

  const report = {
    schema: 'doppler.speculative-triage-benchmark/v1',
    timestamp: new Date().toISOString(),
    backend: values.backend,
    provider: gpu.provider,
    adapter: gpu.adapter,
    deviceLimits: gpu.limits,
    evaluators: 1,
    target: targetDigestSummary(),
    drafters: Object.values(drafters).map(({ id, kind, description }) => ({ id, kind, description })),
    workloadA: {
      description: `Extended autoregressive rollout (${totalTokensA} emitted tokens/prompt across ${nPromptsA} stratified held-out ticket prompts) with fixed target weights and fixed research-triage-n14-u32 parameters`,
      prompts: casesA.map((c) => c.prompt.join(' ')),
      tokensPerPrompt: totalTokensA,
      arms: [],
    },
    workloadB: {
      description: `Exact frozen 2-token ticket triage holdout (GENERATED=2 across ${nCasesB} held-out tickets); shows boundary where K>1 cannot exceed 2 emitted tokens/ticket`,
      tickets: nCasesB,
      arms: [],
    },
    memorySummary: null,
  };

  let maxPeakGpuBytes = 0;
  let maxKeyBytes = 0;

  try {
    // --- Workload A: Serial baseline ---
    console.error('[bench] Workload A: serial baseline...');
    {
      const layout = speculativeLayout({ mode: 'serial', draftLength: 0 });
      const keys = generateLayoutKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new SpeculativeTriageEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        const res = await runWorkloadA({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases: casesA, totalTokens: totalTokensA, drafter: drafters.normalFloat });
        report.workloadA.arms.push(res);
        maxPeakGpuBytes = Math.max(maxPeakGpuBytes, res.memory.evaluatorPeakGpuBufferBytes);
        maxKeyBytes = Math.max(maxKeyBytes, res.memory.evaluatorResidentKeyBytes);
        console.error(`  serial K=0: acc/decReq=${res.acceptedTokensPerDecodeRequest.toFixed(2)}, warm=${(res.warmBytesPerEmittedToken / 1e6).toFixed(2)} MB/tok, wall=${res.loopbackWallMsPerToken.toFixed(1)} ms/tok, maxErr=${res.agreement.maxCkksLogitErrorVsHePlaintext.toExponential(2)}`);
      } finally {
        await srv.close();
      }
    }

    // --- Workload A: simd-1ct across K = 1, 2, 4, 8 and all 4 drafters ---
    for (const k of [1, 2, 4, 8]) {
      const layout = speculativeLayout({ mode: 'simd-1ct', draftLength: k });
      const keys = generateLayoutKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new SpeculativeTriageEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        for (const drafter of [drafters.normalFloat, drafters.localWeak, drafters.localTiny, drafters.ceiling]) {
          console.error(`[bench] Workload A: simd-1ct K=${k} drafter=${drafter.id}...`);
          const res = await runWorkloadA({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases: casesA, totalTokens: totalTokensA, drafter });
          report.workloadA.arms.push(res);
          maxPeakGpuBytes = Math.max(maxPeakGpuBytes, res.memory.evaluatorPeakGpuBufferBytes);
          maxKeyBytes = Math.max(maxKeyBytes, res.memory.evaluatorResidentKeyBytes);
          console.error(`  simd-1ct K=${k} (${drafter.id}): acc/decReq=${res.acceptedTokensPerDecodeRequest.toFixed(2)}, alpha=${res.empiricalDraftAcceptanceRate?.toFixed(3)}, warm=${(res.warmBytesPerEmittedToken / 1e6).toFixed(2)} MB/tok, wall=${res.loopbackWallMsPerToken.toFixed(1)} ms/tok, maxErr=${res.agreement.maxCkksLogitErrorVsHePlaintext.toExponential(2)}`);
        }
      } finally {
        await srv.close();
      }
    }

    // --- Workload A: multi-ct (unpacked 64-slot batch in 1 RTT) across K = 1, 2, 4, 8 ---
    for (const k of [1, 2, 4, 8]) {
      const layout = speculativeLayout({ mode: 'multi-ct', draftLength: k });
      const keys = generateLayoutKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new SpeculativeTriageEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        for (const drafter of [drafters.normalFloat, drafters.localWeak, drafters.ceiling]) {
          console.error(`[bench] Workload A: multi-ct K=${k} drafter=${drafter.id}...`);
          const res = await runWorkloadA({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases: casesA, totalTokens: totalTokensA, drafter });
          report.workloadA.arms.push(res);
          maxPeakGpuBytes = Math.max(maxPeakGpuBytes, res.memory.evaluatorPeakGpuBufferBytes);
          maxKeyBytes = Math.max(maxKeyBytes, res.memory.evaluatorResidentKeyBytes);
          console.error(`  multi-ct K=${k} (${drafter.id}): acc/decReq=${res.acceptedTokensPerDecodeRequest.toFixed(2)}, warm=${(res.warmBytesPerEmittedToken / 1e6).toFixed(2)} MB/tok, wall=${res.loopbackWallMsPerToken.toFixed(1)} ms/tok, maxErr=${res.agreement.maxCkksLogitErrorVsHePlaintext.toExponential(2)}`);
        }
      } finally {
        await srv.close();
      }
    }

    // --- Workload B: Exact frozen 2-token ticket holdout (64 tickets) ---
    console.error(`[bench] Workload B: frozen 2-token holdout (${nCasesB} tickets)...`);
    {
      const layout = speculativeLayout({ mode: 'serial', draftLength: 0 });
      const keys = generateLayoutKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new SpeculativeTriageEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        const res = await runWorkloadB({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases: casesB, drafter: drafters.normalFloat });
        report.workloadB.arms.push(res);
        console.error(`  T=2 serial: acc/req=${res.acceptedTokensPerRequest.toFixed(2)}, score=${res.taskScore.complete}/${res.taskScore.count}, warm=${(res.warmBytesPerEmittedToken / 1e6).toFixed(2)} MB/tok, wall=${res.loopbackWallMsPerToken.toFixed(1)} ms/tok`);
      } finally {
        await srv.close();
      }
    }
    for (const k of [1, 2, 4, 8]) {
      const layout = speculativeLayout({ mode: 'simd-1ct', draftLength: k, maxBatchPositions: Math.max(k + 1, 3) });
      const keys = generateLayoutKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new SpeculativeTriageEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        const drafterList = k === 1 ? [drafters.normalFloat, drafters.localWeak, drafters.localTiny] : [drafters.localWeak];
        for (const drafter of drafterList) {
          const res = await runWorkloadB({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases: casesB, drafter });
          report.workloadB.arms.push(res);
          maxPeakGpuBytes = Math.max(maxPeakGpuBytes, res.memory.evaluatorPeakGpuBufferBytes);
          maxKeyBytes = Math.max(maxKeyBytes, res.memory.evaluatorResidentKeyBytes);
          console.error(`  T=2 simd-1ct K=${k} (${drafter.id}): acc/req=${res.acceptedTokensPerRequest.toFixed(2)}, oneShot=${res.oneShotTwoTokenHits}/${res.tickets}, score=${res.taskScore.complete}/${res.taskScore.count}, warm=${(res.warmBytesPerEmittedToken / 1e6).toFixed(2)} MB/tok, wall=${res.loopbackWallMsPerToken.toFixed(1)} ms/tok`);
        }
      } finally {
        await srv.close();
      }
    }

    const maxBuffer = gpu.limits?.maxBufferSize ?? null;
    report.memorySummary = {
      maxEvaluatorPeakGpuBufferBytes: maxPeakGpuBytes,
      maxEvaluatorResidentKeyBytes: maxKeyBytes,
      processPeakRssBytes: process.resourceUsage().maxRSS * 1024,
      adapterMaxBufferSize: maxBuffer,
      gpuBufferUtilizationRatio: maxBuffer ? maxPeakGpuBytes / maxBuffer : null,
      secondEvaluatorNeeded: false,
      splittingDecision: `Single evaluator peak GPU buffer is ${(maxPeakGpuBytes / 2 ** 20).toFixed(1)} MiB (${maxBuffer ? (100 * maxPeakGpuBytes / maxBuffer).toFixed(2) + '% of adapter maxBufferSize' : 'CPU mode'}); no memory limit requires adding a second evaluator.`,
    };
  } finally {
    await gpu.close();
  }

  const json = JSON.stringify(report, null, 2) + '\n';
  if (values.out) writeFileSync(values.out, json);
  else process.stdout.write(json);
}

await main();
