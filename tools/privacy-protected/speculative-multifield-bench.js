#!/usr/bin/env node
// Single-evaluator WebGPU benchmark for the 8-field (width = 16) support ticket routing model
// (multifield-weights.json, research-triage-n14-u32).
//
// Evaluates all five controls requested before any merge/promotion decision:
//   1. Longer, higher-width target (width = 16, 8 ground-truth routing fields, 74 unseen holdout tickets)
//   2. Optimized serial baseline (serial-opt: 4 cold keys, level-5 inputs, 1-ct multi-hot prefill,
//      1-level folded quadratic activation, level-1 outputs)
//   3. Equally packed fixed-schedule control (fixed-batch-simd: B in {2, 4, 8} independent holdout
//      tickets in 1 ct, 4 cold keys, 0 rejections, 0 rollback, 0 acceptance-length leakage)
//   4. Speculative single-ticket verification (simd-1ct-spec: K in {1, 2, 3, 4, 7} across independent
//      train-only drafters; charges cold keys amortized over N in {1, 10, 50, 100} and explicit rollback GPU time)
//   5. Oblivious acceptance-length hiding (simd-1ct-oblivious variable-round AND fixed-round padded:
//      evaluator never sees prevCommitCount, committedLen, field index, or activePositions)

import { writeFileSync } from 'node:fs';
import { connect, createServer } from 'node:net';
import { parseArgs } from 'node:util';
import { lookupProfile } from './ckks/params.js';
import { SecretKey, decrypt, sealValues } from './ckks/keys.js';
import { argmax } from './triage-model.js';
import {
  MULTIFIELD_GENERATED,
  MULTIFIELD_PROMPT_LEN,
  multifieldCases,
  scoreMultifield,
} from './multifield-triage-task.js';
import { loadMultifieldModel, multifieldActivations } from './multifield-triage-model.js';
import { openDevice } from './webgpu/gpu.js';
import { HeDevice } from './webgpu/he-device.js';
import { CpuDevice } from './webgpu/cpu-device.js';
import { Conn } from './webgpu/wire.js';
import {
  MULTIFIELD_PROFILE,
  MultifieldEvaluator,
  createMultifieldDrafters,
  generateMultifieldKeys,
  multifieldLayout,
  multifieldTargetSummary,
  packCausalPositions,
  packFixedBatchMultiHot,
  packObliviousCommit,
  packObliviousInvL,
  packObliviousPosBias,
  packSerialMultiHot,
  proposeMultifieldDraft,
  sealAtScale,
  unpackMultifieldLogits,
} from './speculative-multifield.js';

const WIRE_PROTOCOL = 'doppler-speculative-multifield-bench/v1';

const { values } = parseArgs({
  options: {
    backend: { type: 'string', default: 'webgpu' },
    tickets: { type: 'string', default: '16' },
    out: { type: 'string', default: '' },
  },
});

if (!['webgpu', 'cpu'].includes(values.backend)) throw new Error('--backend must be webgpu or cpu');

function plainRollout(model, prompt, approximate) {
  const prefix = [...prompt];
  const tokens = [];
  const logits = [];
  for (let i = 0; i < MULTIFIELD_GENERATED; i++) {
    const tr = multifieldActivations(model, prefix, approximate);
    const tok = argmax(tr.logits);
    tokens.push(tok);
    logits.push(tr.logits);
    prefix.push(tok);
  }
  return { tokens, logits };
}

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
          const res = await evaluator.runRequest(state, { blobs, fields: header.fields ?? {} });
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
        if (!/connection closed/.test(err.message)) console.error(`[mf-eval] ${err.message}`);
      } finally {
        evaluator.freeSession(state);
        socket.destroy();
      }
    })();
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  return { port, close: () => new Promise((resolve) => server.close(resolve)) };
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

function modelWanMs({ loopbackWallMs, requests, bytes, rttMs, mbps }) {
  const transferMs = (bytes * 8) / (mbps * 1e3);
  return loopbackWallMs + requests * rttMs + transferMs;
}

function coldAmortizedTable({ coldKeyWireBytes, coldKeyUploadMs, warmBytesPerTicket, loopbackWallMsPerTicket, requestsPerTicket, tokensPerTicket }) {
  const out = {};
  for (const sessions of [1, 10, 50, 100]) {
    const totalBytesPerTok = (warmBytesPerTicket + coldKeyWireBytes / sessions) / tokensPerTicket;
    const totalLoopMsPerTok = (loopbackWallMsPerTicket + coldKeyUploadMs / sessions) / tokensPerTicket;
    const wan50MsPerTok = (modelWanMs({
      loopbackWallMs: loopbackWallMsPerTicket + coldKeyUploadMs / sessions,
      requests: requestsPerTicket + 1 / sessions,
      bytes: warmBytesPerTicket + coldKeyWireBytes / sessions,
      rttMs: 50,
      mbps: 50,
    })) / tokensPerTicket;
    out[`N${sessions}`] = {
      sessions,
      totalBytesPerToken: totalBytesPerTok,
      loopbackMsPerToken: totalLoopMsPerTok,
      wan50ms50mbpsMsPerToken: wan50MsPerTok,
    };
  }
  return out;
}

function calibrateDraftersOnValidation(model, drafters) {
  const val = multifieldCases('validation');
  const out = [];
  for (const d of Object.values(drafters)) {
    let hits = 0;
    let total = 0;
    let exactSeqs = 0;
    for (const row of val) {
      const ref = plainRollout(model, row.tokens, true);
      const prefix = [...row.tokens];
      let ok = true;
      for (let i = 0; i < MULTIFIELD_GENERATED; i++) {
        const pred = d.nextToken(prefix);
        total++;
        if (pred === ref.tokens[i]) hits++;
        else ok = false;
        prefix.push(ref.tokens[i]); // teacher-forced next-token agreement on validation
      }
      if (ok) exactSeqs++;
    }
    out.push({
      id: d.id,
      kind: d.kind,
      description: d.description,
      validationNextTokenAgreeVsTargetHe: hits / total,
      validationExact8TokSeqs: `${exactSeqs}/${val.length}`,
    });
  }
  return out;
}

// Run fixed-batch-simd (packs B independent tickets per TCP session).
async function runFixedBatchArm({ evaluator, port, sk, model, layout, keys, cases }) {
  const coldKeyBytes = keys.reduce((s, k) => s + k.length, 0);
  const B = layout.batchTickets;
  if (cases.length % B !== 0) throw new Error(`tickets (${cases.length}) must be divisible by B (${B})`);
  let keysUploaded = false;
  let coldKeyWireBytes = 0;
  let coldKeyUploadMs = 0;

  let totalEmitted = 0;
  let totalRequests = 0;
  let warmWireUp = 0;
  let warmWireDown = 0;
  let totalWallMs = 0;
  let totalEncryptMs = 0;
  let totalGpuMs = 0;
  let totalLookupMs = 0;
  let totalForwardMs = 0;
  let totalDecryptMs = 0;
  let totalDispatches = 0;
  let heAgreeTokens = 0;
  let normAgreeTokens = 0;
  let maxCkksLogitError = 0;
  const scoredRows = [];
  const batchWallMsList = [];

  const numBatches = cases.length / B;
  for (let bi = 0; bi < numBatches; bi++) {
    const batch = cases.slice(bi * B, (bi + 1) * B);
    const refsHe = batch.map((r) => plainRollout(model, r.tokens, true));
    const refsNorm = batch.map((r) => plainRollout(model, r.tokens, false));
    const socket = await dialLocal(port);
    const conn = new Conn(socket, WIRE_PROTOCOL);
    const session = `mf-fixed-B${B}-${bi}`;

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
      const t0 = performance.now();
      const emitted = batch.map(() => []);

      for (let step = 0; step < MULTIFIELD_GENERATED; step++) {
        const tokenLists = step === 0
          ? batch.map((r) => r.tokens)
          : emitted.map((e) => [e[step - 1]]);
        const te = performance.now();
        const ct = sealValues(sk, packFixedBatchMultiHot(tokenLists, layout), layout.inputLevel, undefined, layout.logSlots);
        totalEncryptMs += performance.now() - te;

        await conn.send({
          kind: step === 0 ? 'prefill' : 'decode',
          session,
          seq: step + 1,
          fields: { stepTokens: step === 0 ? MULTIFIELD_PROMPT_LEN : 1 },
        }, ct);
        const recv = await conn.recv('result');
        totalRequests++;
        totalGpuMs += recv.header.fields.computeMs;
        totalLookupMs += recv.header.fields.lookupMs;
        totalForwardMs += recv.header.fields.forwardMs;
        totalDispatches += recv.header.fields.dispatches;

        const td = performance.now();
        const batchLogits = unpackMultifieldLogits(decrypt(sk, recv.blobs[0]), B, layout);
        for (let b = 0; b < B; b++) {
          for (let v = 0; v < 32; v++) {
            maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(batchLogits[b][v] - refsHe[b].logits[step][v]));
          }
          emitted[b].push(argmax(batchLogits[b]));
        }
        totalDecryptMs += performance.now() - td;
      }

      const batchWall = performance.now() - t0;
      batchWallMsList.push(batchWall);
      totalWallMs += batchWall;
      warmWireUp += conn.sent - up0;
      warmWireDown += conn.received - down0;
      await conn.send({ kind: 'bye', session, seq: 0 });

      for (let b = 0; b < B; b++) {
        totalEmitted += emitted[b].length;
        scoredRows.push({ expected: batch[b].expected, output: emitted[b] });
        for (let i = 0; i < MULTIFIELD_GENERATED; i++) {
          if (emitted[b][i] === refsHe[b].tokens[i]) heAgreeTokens++;
          if (emitted[b][i] === refsNorm[b].tokens[i]) normAgreeTokens++;
        }
      }
    } finally {
      socket.destroy();
    }
  }

  const warmWireTotal = warmWireUp + warmWireDown;
  const meanBatchWallMs = totalWallMs / numBatches;
  const meanBatchBytes = warmWireTotal / numBatches;
  const requestsPerTicketE2E = MULTIFIELD_GENERATED; // A single ticket waits for all 8 rounds even when batched!

  return {
    armId: `fixed-batch-simd-B${B}`,
    mode: layout.mode,
    batchTickets: B,
    draftLength: 0,
    logSlots: layout.logSlots,
    slots: layout.slots,
    drafterId: 'none (fixed schedule)',
    drafterKind: 'control',
    acceptanceLeakage: 'none',
    tickets: cases.length,
    totalEmitted,
    totalRequests,
    requestsPerTicketSingleUserE2E: requestsPerTicketE2E,
    acceptedTokensPerRequest: totalEmitted / totalRequests,
    empiricalDraftAcceptanceRate: null,
    coldEvaluationKeyBytes: coldKeyBytes,
    coldKeyCount: layout.keyCount,
    coldKeyWireBytes,
    coldKeyUploadMs,
    warmWireUpBytes: warmWireUp,
    warmWireDownBytes: warmWireDown,
    warmWireTotalBytes: warmWireTotal,
    warmBytesPerEmittedToken: warmWireTotal / totalEmitted,
    loopbackWallMsPerToken: totalWallMs / totalEmitted,
    singleTicketLoopbackE2EMs: meanBatchWallMs,
    draftMsPerToken: 0,
    encryptMsPerToken: totalEncryptMs / totalEmitted,
    gpuComputeMsPerToken: totalGpuMs / totalEmitted,
    gpuCommitRollbackMsPerToken: 0,
    gpuLookupMsPerToken: totalLookupMs / totalEmitted,
    gpuForwardMsPerToken: totalForwardMs / totalEmitted,
    decryptVerifyMsPerToken: totalDecryptMs / totalEmitted,
    dispatchesPerToken: totalDispatches / totalEmitted,
    modeledWanPerTokenThroughputMs: {
      rtt20ms_100mbps: modelWanMs({ loopbackWallMs: totalWallMs, requests: totalRequests, bytes: warmWireTotal, rttMs: 20, mbps: 100 }) / totalEmitted,
      rtt50ms_50mbps: modelWanMs({ loopbackWallMs: totalWallMs, requests: totalRequests, bytes: warmWireTotal, rttMs: 50, mbps: 50 }) / totalEmitted,
      rtt80ms_25mbps: modelWanMs({ loopbackWallMs: totalWallMs, requests: totalRequests, bytes: warmWireTotal, rttMs: 80, mbps: 25 }) / totalEmitted,
    },
    modeledWanSingleTicketE2EMs: {
      rtt20ms_100mbps: modelWanMs({ loopbackWallMs: meanBatchWallMs, requests: requestsPerTicketE2E, bytes: meanBatchBytes, rttMs: 20, mbps: 100 }),
      rtt50ms_50mbps: modelWanMs({ loopbackWallMs: meanBatchWallMs, requests: requestsPerTicketE2E, bytes: meanBatchBytes, rttMs: 50, mbps: 50 }),
      rtt80ms_25mbps: modelWanMs({ loopbackWallMs: meanBatchWallMs, requests: requestsPerTicketE2E, bytes: meanBatchBytes, rttMs: 80, mbps: 25 }),
    },
    coldAmortized: coldAmortizedTable({
      coldKeyWireBytes,
      coldKeyUploadMs,
      warmBytesPerTicket: warmWireTotal / cases.length,
      loopbackWallMsPerTicket: totalWallMs / cases.length,
      requestsPerTicket: totalRequests / cases.length,
      tokensPerTicket: MULTIFIELD_GENERATED,
    }),
    taskScore: scoreMultifield(scoredRows),
    agreement: {
      vsHePlaintextCircuitTokens: `${heAgreeTokens}/${totalEmitted}`,
      vsNormalFloat64Tokens: `${normAgreeTokens}/${totalEmitted}`,
      maxCkksLogitErrorVsHePlaintext: maxCkksLogitError,
    },
    memory: {
      evaluatorPeakGpuBufferBytes: evaluator.he.stats.peakBytes,
      evaluatorResidentKeyBytes: evaluator.he.stats.keyBytes,
      evaluatorProgramBytes: evaluator.programBytes,
    },
  };
}

// Run single-ticket arm: serial-opt, simd-1ct-spec, simd-1ct-oblivious, or simd-1ct-oblivious-fixed.
async function runSingleTicketArm({ evaluator, port, sk, profile, model, layout, keys, cases, drafter, fixedRounds = null }) {
  const coldKeyBytes = keys.reduce((s, k) => s + k.length, 0);
  const isOblivious = layout.mode === 'simd-1ct-oblivious';
  let keysUploaded = false;
  let coldKeyWireBytes = 0;
  let coldKeyUploadMs = 0;

  let totalEmitted = 0;
  let totalRequests = 0;
  let totalDraftProposed = 0;
  let totalDraftMatched = 0;
  let totalRollbacks = 0;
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
  let maxCkksLogitError = 0;
  const roundsPerTicket = [];
  const scoredRows = [];

  for (let ci = 0; ci < cases.length; ci++) {
    const row = cases[ci];
    const refHe = plainRollout(model, row.tokens, true);
    const refNorm = plainRollout(model, row.tokens, false);
    const socket = await dialLocal(port);
    const conn = new Conn(socket, WIRE_PROTOCOL);
    const session = `mf-${layout.mode}-k${layout.draftLength}-${drafter ? drafter.id : 'none'}-${ci}`;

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
      const t0 = performance.now();
      const emitted = [];
      let ticketReqs = 0;

      if (layout.mode === 'serial-opt') {
        for (let step = 0; step < MULTIFIELD_GENERATED; step++) {
          const toks = step === 0 ? row.tokens : [emitted[step - 1]];
          const te = performance.now();
          const ct = sealValues(sk, packSerialMultiHot(toks), layout.inputLevel, undefined, layout.logSlots);
          totalEncryptMs += performance.now() - te;
          await conn.send({
            kind: step === 0 ? 'prefill' : 'decode',
            session,
            seq: step + 1,
            fields: { stepTokens: step === 0 ? MULTIFIELD_PROMPT_LEN : 1 },
          }, ct);
          const recv = await conn.recv('result');
          totalRequests++;
          ticketReqs++;
          totalGpuMs += recv.header.fields.computeMs;
          totalCommitMs += recv.header.fields.commitMs;
          totalLookupMs += recv.header.fields.lookupMs;
          totalForwardMs += recv.header.fields.forwardMs;
          totalDispatches += recv.header.fields.dispatches;

          const td = performance.now();
          const logits = unpackMultifieldLogits(decrypt(sk, recv.blobs[0]), 1, layout)[0];
          for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(logits[v] - refHe.logits[step][v]));
          emitted.push(argmax(logits));
          totalDecryptMs += performance.now() - td;
        }
      } else {
        // Round 0: block 0 = prompt multi-hot, blocks 1..d0 = draft_0..draft_{d0-1}
        const d0 = Math.min(layout.draftLength, MULTIFIELD_GENERATED - 1);
        const tdr0 = performance.now();
        const draft0 = d0 > 0 ? proposeMultifieldDraft(drafter, row.tokens, d0) : [];
        totalDraftMs += performance.now() - tdr0;
        totalDraftProposed += draft0.length;

        const pos0 = [row.tokens, ...draft0.map((t) => [t])];
        const te0 = performance.now();
        const ct0 = sealValues(sk, packCausalPositions(pos0, layout), layout.inputLevel, undefined, layout.logSlots);
        totalEncryptMs += performance.now() - te0;

        await conn.send({
          kind: 'prefill',
          session,
          seq: 1,
          fields: isOblivious ? {} : { activePositions: pos0.length, prevCommitBlockIdx: -1, prevCommitTokens: 0, block0Tokens: MULTIFIELD_PROMPT_LEN },
        }, ct0);
        const r0 = await conn.recv('result');
        totalRequests++;
        ticketReqs++;
        totalGpuMs += r0.header.fields.computeMs;
        totalCommitMs += r0.header.fields.commitMs;
        totalLookupMs += r0.header.fields.lookupMs;
        totalForwardMs += r0.header.fields.forwardMs;
        totalDispatches += r0.header.fields.dispatches;

        const td0 = performance.now();
        const logits0 = unpackMultifieldLogits(decrypt(sk, r0.blobs[0]), pos0.length, layout);
        let matched = 0;
        let nextConfirmed = null;
        for (let j = 0; j < draft0.length; j++) {
          const idx = emitted.length;
          const targetTok = argmax(logits0[j]);
          for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(logits0[j][v] - refHe.logits[idx][v]));
          if (targetTok === draft0[j]) {
            emitted.push(draft0[j]);
            matched++;
          } else {
            emitted.push(targetTok);
            nextConfirmed = targetTok;
            totalRollbacks++;
            break;
          }
        }
        if (nextConfirmed === null) {
          const idx = emitted.length;
          const bLogits = logits0[draft0.length];
          for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(bLogits[v] - refHe.logits[idx][v]));
          const bonus = argmax(bLogits);
          emitted.push(bonus);
          nextConfirmed = bonus;
        }
        totalDecryptMs += performance.now() - td0;
        totalDraftMatched += matched;

        let pendingCommitTokens = [...row.tokens, ...draft0.slice(0, matched)];
        let prevCommitBlockIdx = matched;
        let committedLen = 0;
        let seq = 2;

        while (emitted.length < MULTIFIELD_GENERATED || (fixedRounds !== null && ticketReqs < fixedRounds)) {
          const done = emitted.length >= MULTIFIELD_GENERATED;
          const remaining = Math.max(0, MULTIFIELD_GENERATED - emitted.length);
          const d = done ? 0 : Math.min(layout.draftLength, remaining - 1);
          const committedPrefix = [...row.tokens, ...emitted];

          const tdr = performance.now();
          const draft = d > 0 ? proposeMultifieldDraft(drafter, committedPrefix, d) : [];
          totalDraftMs += performance.now() - tdr;
          totalDraftProposed += draft.length;

          const posTokens = done ? [[0]] : [[nextConfirmed], ...draft.map((t) => [t])];
          const te = performance.now();
          let blobs;
          let fields;
          if (isOblivious) {
            const newlyCommitted = done ? [] : pendingCommitTokens;
            committedLen += newlyCommitted.length;
            const ctCommit = sealValues(sk, packObliviousCommit(newlyCommitted, layout), 6, undefined, layout.logSlots);
            const ctBatch = sealValues(sk, packCausalPositions(posTokens, layout), 6, undefined, layout.logSlots);
            const ctInvL = sealAtScale(sk, packObliviousInvL(committedLen, layout.batchPositions, layout), 5, profile.q[5], layout.logSlots);
            const ctPosBias = sealValues(sk, packObliviousPosBias(model, committedLen, layout.batchPositions, layout), 3, undefined, layout.logSlots);
            blobs = [ctCommit, ctBatch, ctInvL, ctPosBias];
            fields = {};
            pendingCommitTokens = [];
          } else {
            blobs = [sealValues(sk, packCausalPositions(posTokens, layout), 6, undefined, layout.logSlots)];
            fields = {
              activePositions: posTokens.length,
              prevCommitBlockIdx,
              prevCommitTokens: pendingCommitTokens.length,
              block0Tokens: 1,
            };
          }
          totalEncryptMs += performance.now() - te;

          await conn.send({ kind: 'decode', session, seq: seq++, fields }, ...blobs);
          const recv = await conn.recv('result');
          totalRequests++;
          ticketReqs++;
          totalGpuMs += recv.header.fields.computeMs;
          totalCommitMs += recv.header.fields.commitMs;
          totalLookupMs += recv.header.fields.lookupMs;
          totalForwardMs += recv.header.fields.forwardMs;
          totalDispatches += recv.header.fields.dispatches;

          if (done) continue;

          const td = performance.now();
          const batchLogits = unpackMultifieldLogits(decrypt(sk, recv.blobs[0]), posTokens.length, layout);
          matched = 0;
          let newConfirmed = null;
          for (let j = 0; j < draft.length; j++) {
            const idx = emitted.length;
            const targetTok = argmax(batchLogits[j]);
            for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(batchLogits[j][v] - refHe.logits[idx][v]));
            if (targetTok === draft[j]) {
              emitted.push(draft[j]);
              matched++;
            } else {
              emitted.push(targetTok);
              newConfirmed = targetTok;
              totalRollbacks++;
              break;
            }
          }
          if (newConfirmed === null) {
            const idx = emitted.length;
            const bLogits = batchLogits[draft.length];
            for (let v = 0; v < 32; v++) maxCkksLogitError = Math.max(maxCkksLogitError, Math.abs(bLogits[v] - refHe.logits[idx][v]));
            const bonus = argmax(bLogits);
            emitted.push(bonus);
            newConfirmed = bonus;
          }
          totalDecryptMs += performance.now() - td;
          totalDraftMatched += matched;
          pendingCommitTokens = [nextConfirmed, ...draft.slice(0, matched)];
          prevCommitBlockIdx = matched;
          nextConfirmed = newConfirmed;
        }
      }

      totalWallMs += performance.now() - t0;
      warmWireUp += conn.sent - up0;
      warmWireDown += conn.received - down0;
      roundsPerTicket.push(ticketReqs);
      await conn.send({ kind: 'bye', session, seq: 0 });

      totalEmitted += emitted.length;
      scoredRows.push({ expected: row.expected, output: emitted });
      for (let i = 0; i < MULTIFIELD_GENERATED; i++) {
        if (emitted[i] === refHe.tokens[i]) heAgreeTokens++;
        if (emitted[i] === refNorm.tokens[i]) normAgreeTokens++;
      }
    } finally {
      socket.destroy();
    }
  }

  const warmWireTotal = warmWireUp + warmWireDown;
  const meanReqs = totalRequests / cases.length;
  const meanWall = totalWallMs / cases.length;
  const meanBytes = warmWireTotal / cases.length;

  let leakage = 'none';
  if (layout.mode === 'simd-1ct-spec') leakage = 'per-round accepted prefix length + committed length + round count';
  else if (isOblivious && fixedRounds === null) leakage = 'round count only (per-round accepted prefix length hidden)';
  else if (isOblivious && fixedRounds !== null) {
    leakage = fixedRounds >= MULTIFIELD_GENERATED
      ? 'none (full worst-case fixed-round padding R=8)'
      : `fixed-round padded R=${fixedRounds} (overflow rounds would disclose if alpha drops)`;
  }

  return {
    armId: fixedRounds !== null
      ? `${layout.mode}-fixedR${fixedRounds}-K${layout.draftLength}-${drafter.id}`
      : `${layout.mode}-K${layout.draftLength}${drafter ? `-${drafter.id}` : ''}`,
    mode: fixedRounds !== null ? `${layout.mode}-fixed` : layout.mode,
    fixedRounds,
    batchTickets: 1,
    draftLength: layout.draftLength,
    logSlots: layout.logSlots,
    slots: layout.slots,
    drafterId: drafter ? drafter.id : 'none',
    drafterKind: drafter ? drafter.kind : 'baseline',
    acceptanceLeakage: leakage,
    tickets: cases.length,
    totalEmitted,
    totalRequests,
    requestsPerTicketSingleUserE2E: meanReqs,
    minRoundsPerTicket: Math.min(...roundsPerTicket),
    maxRoundsPerTicket: Math.max(...roundsPerTicket),
    acceptedTokensPerRequest: totalEmitted / totalRequests,
    empiricalDraftAcceptanceRate: totalDraftProposed ? totalDraftMatched / totalDraftProposed : null,
    totalDraftProposed,
    totalDraftMatched,
    rollbackEvents: totalRollbacks,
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
    singleTicketLoopbackE2EMs: meanWall,
    draftMsPerToken: totalDraftMs / totalEmitted,
    encryptMsPerToken: totalEncryptMs / totalEmitted,
    gpuComputeMsPerToken: totalGpuMs / totalEmitted,
    gpuCommitRollbackMsPerToken: totalCommitMs / totalEmitted,
    gpuLookupMsPerToken: totalLookupMs / totalEmitted,
    gpuForwardMsPerToken: totalForwardMs / totalEmitted,
    decryptVerifyMsPerToken: totalDecryptMs / totalEmitted,
    dispatchesPerToken: totalDispatches / totalEmitted,
    modeledWanPerTokenThroughputMs: {
      rtt20ms_100mbps: modelWanMs({ loopbackWallMs: totalWallMs, requests: totalRequests, bytes: warmWireTotal, rttMs: 20, mbps: 100 }) / totalEmitted,
      rtt50ms_50mbps: modelWanMs({ loopbackWallMs: totalWallMs, requests: totalRequests, bytes: warmWireTotal, rttMs: 50, mbps: 50 }) / totalEmitted,
      rtt80ms_25mbps: modelWanMs({ loopbackWallMs: totalWallMs, requests: totalRequests, bytes: warmWireTotal, rttMs: 80, mbps: 25 }) / totalEmitted,
    },
    modeledWanSingleTicketE2EMs: {
      rtt20ms_100mbps: modelWanMs({ loopbackWallMs: meanWall, requests: meanReqs, bytes: meanBytes, rttMs: 20, mbps: 100 }),
      rtt50ms_50mbps: modelWanMs({ loopbackWallMs: meanWall, requests: meanReqs, bytes: meanBytes, rttMs: 50, mbps: 50 }),
      rtt80ms_25mbps: modelWanMs({ loopbackWallMs: meanWall, requests: meanReqs, bytes: meanBytes, rttMs: 80, mbps: 25 }),
    },
    coldAmortized: coldAmortizedTable({
      coldKeyWireBytes,
      coldKeyUploadMs,
      warmBytesPerTicket: meanBytes,
      loopbackWallMsPerTicket: meanWall,
      requestsPerTicket: meanReqs,
      tokensPerTicket: MULTIFIELD_GENERATED,
    }),
    taskScore: scoreMultifield(scoredRows),
    agreement: {
      vsHePlaintextCircuitTokens: `${heAgreeTokens}/${totalEmitted}`,
      vsNormalFloat64Tokens: `${normAgreeTokens}/${totalEmitted}`,
      maxCkksLogitErrorVsHePlaintext: maxCkksLogitError,
    },
    memory: {
      evaluatorPeakGpuBufferBytes: evaluator.he.stats.peakBytes,
      evaluatorResidentKeyBytes: evaluator.he.stats.keyBytes,
      evaluatorProgramBytes: evaluator.programBytes,
    },
  };
}

async function main() {
  const profile = lookupProfile(MULTIFIELD_PROFILE);
  const { model } = loadMultifieldModel();
  const holdout = multifieldCases('holdout');
  const nTickets = Math.min(holdout.length, Number(values.tickets));
  if (nTickets % 8 !== 0) throw new Error('--tickets must be a multiple of 8 (for B=2,4,8 fixed-batch control)');

  // Deterministic stratified subset of holdout tickets.
  const stride = Math.max(1, Math.floor(holdout.length / nTickets));
  const cases = Array.from({ length: nTickets }, (_, i) => holdout[(i * stride) % holdout.length]);

  const sk = SecretKey.generate(profile);
  const drafters = createMultifieldDrafters(model);
  const drafterCalibration = calibrateDraftersOnValidation(model, drafters);
  console.error('[bench] Validation-only drafter calibration:');
  for (const d of drafterCalibration) {
    console.error(`  ${d.id}: valAgree=${(100 * d.validationNextTokenAgreeVsTargetHe).toFixed(1)}% (${d.validationExact8TokSeqs})`);
  }

  const gpu = values.backend === 'cpu'
    ? { provider: 'cpu', adapter: { description: 'javascript rns executor' }, limits: null, close: async () => {} }
    : await openDevice();

  const makeDevice = (logSlots) => (values.backend === 'cpu'
    ? new CpuDevice({ profile: profile.id, profileDigest: profile.digest, logN: profile.logN, logSlots, q: profile.q, p: profile.p })
    : new HeDevice(gpu.device, { ...profile, logSlots }));

  const report = {
    schema: 'doppler.speculative-multifield-benchmark/v1',
    timestamp: new Date().toISOString(),
    backend: values.backend,
    provider: gpu.provider,
    adapter: gpu.adapter,
    deviceLimits: gpu.limits,
    evaluators: 1,
    target: multifieldTargetSummary(),
    drafterValidationCalibration: drafterCalibration,
    ticketsEvaluated: cases.length,
    tokensEvaluatedPerArm: cases.length * MULTIFIELD_GENERATED,
    prompts: cases.map((c) => c.prompt.join(' ')),
    arms: [],
    memorySummary: null,
  };

  let maxPeakGpuBytes = 0;
  let maxKeyBytes = 0;

  const record = (res) => {
    report.arms.push(res);
    maxPeakGpuBytes = Math.max(maxPeakGpuBytes, res.memory.evaluatorPeakGpuBufferBytes);
    maxKeyBytes = Math.max(maxKeyBytes, res.memory.evaluatorResidentKeyBytes);
    console.error(
      `  ${res.armId}: req/tkt=${res.requestsPerTicketSingleUserE2E.toFixed(2)}, acc/req=${res.acceptedTokensPerRequest.toFixed(2)}, `
      + `warm=${(res.warmBytesPerEmittedToken / 1e6).toFixed(2)} MB/tok, cold=${(res.coldEvaluationKeyBytes / 1e6).toFixed(1)} MB, `
      + `loop=${res.loopbackWallMsPerToken.toFixed(1)} ms/tok (commit=${res.gpuCommitRollbackMsPerToken.toFixed(1)}), `
      + `wan50_tok=${res.modeledWanPerTokenThroughputMs.rtt50ms_50mbps.toFixed(1)} ms/tok, `
      + `wan50_e2e=${res.modeledWanSingleTicketE2EMs.rtt50ms_50mbps.toFixed(0)} ms, `
      + `score=${res.taskScore.exactSeqs}/${res.taskScore.count}, maxErr=${res.agreement.maxCkksLogitErrorVsHePlaintext.toExponential(2)}`,
    );
  };

  try {
    // 1. Optimized serial baseline (serial-opt: 4 keys, level-5 upload, 1-ct multi-hot prefill)
    console.error('[bench] 1/4: serial-opt baseline...');
    {
      const layout = multifieldLayout({ mode: 'serial-opt' });
      const keys = generateMultifieldKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new MultifieldEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        record(await runSingleTicketArm({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases, drafter: null }));
      } finally {
        await srv.close();
      }
    }

    // 2. Equally packed fixed-schedule control (fixed-batch-simd: B = 2, 4, 8 independent tickets)
    console.error('[bench] 2/4: fixed-batch-simd controls (B = 2, 4, 8)...');
    for (const B of [2, 4, 8]) {
      const layout = multifieldLayout({ mode: 'fixed-batch-simd', batchTickets: B });
      const keys = generateMultifieldKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new MultifieldEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        record(await runFixedBatchArm({ evaluator: ev, port: srv.port, sk, model, layout, keys, cases }));
      } finally {
        await srv.close();
      }
    }

    // 3. Leaky single-ticket speculative drafting (simd-1ct-spec: K = 1, 2, 3, 4, 7)
    console.error('[bench] 3/4: simd-1ct-spec (leaky acceptance-length) across K = 1, 2, 3, 4, 7...');
    for (const k of [1, 2, 3, 4, 7]) {
      const layout = multifieldLayout({ mode: 'simd-1ct-spec', draftLength: k });
      const keys = generateMultifieldKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new MultifieldEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        const drafterList = [1, 3, 7].includes(k)
          ? [drafters.normalFloat, drafters.localStrong, drafters.localMid, drafters.localWeak]
          : [drafters.localStrong, drafters.localMid];
        for (const drafter of drafterList) {
          record(await runSingleTicketArm({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases, drafter }));
        }
      } finally {
        await srv.close();
      }
    }

    // 4. Oblivious acceptance-length hiding (simd-1ct-oblivious: variable rounds + fixed-round padded controls!)
    console.error('[bench] 4/4: simd-1ct-oblivious (acceptance-length hidden) across K = 1, 3, 7...');
    for (const k of [1, 3, 7]) {
      const layout = multifieldLayout({ mode: 'simd-1ct-oblivious', draftLength: k });
      const keys = generateMultifieldKeys(sk, layout);
      const he = makeDevice(layout.logSlots);
      const ev = new MultifieldEvaluator(he, model, layout);
      const srv = await startTcpEvaluator(ev);
      try {
        for (const drafter of [drafters.normalFloat, drafters.localStrong, drafters.localMid, drafters.localWeak]) {
          record(await runSingleTicketArm({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases, drafter }));
        }
        // Fixed-round padded oblivious controls (zero transcript variation):
        //   (a) R = 4 (empirical ceiling for K=3/K=7 strong drafters — note overflow caveat)
        //   (b) R = 8 (worst-case zero-leakage padding for arbitrary alpha >= 0)
        if (k === 3) {
          record(await runSingleTicketArm({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases, drafter: drafters.localStrong, fixedRounds: 4 }));
          record(await runSingleTicketArm({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases, drafter: drafters.localStrong, fixedRounds: 8 }));
        }
        if (k === 7) {
          record(await runSingleTicketArm({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases, drafter: drafters.localStrong, fixedRounds: 4 }));
          record(await runSingleTicketArm({ evaluator: ev, port: srv.port, sk, profile, model, layout, keys, cases, drafter: drafters.normalFloat, fixedRounds: 2 }));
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
    };
  } finally {
    await gpu.close();
  }

  const json = JSON.stringify(report, null, 2) + '\n';
  if (values.out) writeFileSync(values.out, json);
  else process.stdout.write(json);
}

await main();
