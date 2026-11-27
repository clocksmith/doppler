import assert from 'node:assert/strict';
import { test } from 'node:test';
import { lookupProfile } from '../ckks/params.js';
import { SecretKey, decrypt, sealValues } from '../ckks/keys.js';
import { argmax } from '../triage-model.js';
import { MULTIFIELD_GENERATED, MULTIFIELD_PROMPT_LEN, multifieldCases } from '../multifield-triage-task.js';
import { loadMultifieldModel, multifieldActivations } from '../multifield-triage-model.js';
import { CpuDevice } from '../webgpu/cpu-device.js';
import { HeDevice } from '../webgpu/he-device.js';
import { openDevice } from '../webgpu/gpu.js';
import {
  MULTIFIELD_PROFILE,
  MultifieldEvaluator,
  createMultifieldDrafters,
  generateMultifieldKeys,
  multifieldLayout,
  packCausalPositions,
  packFixedBatchMultiHot,
  packObliviousCommit,
  packObliviousInvL,
  packObliviousPosBias,
  packSerialMultiHot,
  proposeMultifieldDraft,
  sealAtScale,
  unpackMultifieldLogits,
} from '../speculative-multifield.js';

function plainGreedy(model, prompt) {
  const prefix = [...prompt];
  const tokens = [];
  const logits = [];
  for (let i = 0; i < MULTIFIELD_GENERATED; i++) {
    const tr = multifieldActivations(model, prefix, true);
    const tok = argmax(tr.logits);
    tokens.push(tok);
    logits.push(tr.logits);
    prefix.push(tok);
  }
  return { tokens, logits };
}

async function runSingleTicket({ evaluator, sk, model, layout, prompt, drafter, fixedRounds = null }) {
  const profile = lookupProfile(MULTIFIELD_PROFILE);
  const state = evaluator.createSession();
  const ref = plainGreedy(model, prompt);
  const emitted = [];
  let requests = 0;
  let maxLogitErr = 0;

  try {
    if (layout.mode === 'serial-opt') {
      // Round 0: multi-hot prompt prefill -> token 0.
      const ct0 = sealValues(sk, packSerialMultiHot(prompt), layout.inputLevel, undefined, layout.logSlots);
      const r0 = await evaluator.runRequest(state, { blobs: [ct0], fields: { stepTokens: prompt.length } });
      assert.equal(r0.outputLevel, 1);
      requests++;
      const l0 = unpackMultifieldLogits(decrypt(sk, r0.blobs[0]), 1, layout)[0];
      for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(l0[v] - ref.logits[0][v]));
      emitted.push(argmax(l0));

      for (let step = 1; step < MULTIFIELD_GENERATED; step++) {
        const ct = sealValues(sk, packSerialMultiHot([emitted[step - 1]]), layout.inputLevel, undefined, layout.logSlots);
        const r = await evaluator.runRequest(state, { blobs: [ct], fields: { stepTokens: 1 } });
        assert.equal(r.outputLevel, 1);
        requests++;
        const l = unpackMultifieldLogits(decrypt(sk, r.blobs[0]), 1, layout)[0];
        for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(l[v] - ref.logits[step][v]));
        emitted.push(argmax(l));
      }
      assert.deepEqual(emitted, ref.tokens);
      assert.ok(maxLogitErr < 0.05, `serial-opt maxLogitErr=${maxLogitErr}`);
      return { emitted, requests, maxLogitErr };
    }

    // simd-1ct-spec or simd-1ct-oblivious
    const isOblivious = layout.mode === 'simd-1ct-oblivious';

    // Round 0: block 0 = multi-hot prompt, blocks 1..d0 = draft_0..draft_{d0-1}.
    const d0 = Math.min(layout.draftLength, MULTIFIELD_GENERATED - 1);
    const draft0 = d0 > 0 ? proposeMultifieldDraft(drafter, prompt, d0) : [];
    const pos0 = [prompt, ...draft0.map((t) => [t])];
    const ct0 = sealValues(sk, packCausalPositions(pos0, layout), layout.inputLevel, undefined, layout.logSlots);
    const r0 = await evaluator.runRequest(state, {
      blobs: [ct0],
      fields: isOblivious ? {} : { activePositions: pos0.length, prevCommitBlockIdx: -1, prevCommitTokens: 0, block0Tokens: prompt.length },
    });
    assert.equal(r0.outputLevel, 1);
    requests++;

    const logits0 = unpackMultifieldLogits(decrypt(sk, r0.blobs[0]), pos0.length, layout);
    let matched = 0;
    let nextConfirmed = null;
    for (let j = 0; j < draft0.length; j++) {
      const idx = emitted.length;
      const targetTok = argmax(logits0[j]);
      for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(logits0[j][v] - ref.logits[idx][v]));
      if (targetTok === draft0[j]) {
        emitted.push(draft0[j]);
        matched++;
      } else {
        emitted.push(targetTok);
        nextConfirmed = targetTok;
        break;
      }
    }
    if (nextConfirmed === null) {
      const idx = emitted.length;
      const bLogits = logits0[draft0.length];
      for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(bLogits[v] - ref.logits[idx][v]));
      const bonus = argmax(bLogits);
      emitted.push(bonus);
      nextConfirmed = bonus;
    }

    let pendingCommitTokens = [...prompt, ...draft0.slice(0, matched)];
    let prevCommitBlockIdx = matched;
    let committedLen = 0;

    while (emitted.length < MULTIFIELD_GENERATED || (fixedRounds !== null && requests < fixedRounds)) {
      const done = emitted.length >= MULTIFIELD_GENERATED;
      const remaining = Math.max(0, MULTIFIELD_GENERATED - emitted.length);
      const d = done ? 0 : Math.min(layout.draftLength, remaining - 1);
      const committedPrefix = [...prompt, ...emitted];
      const draft = d > 0 ? proposeMultifieldDraft(drafter, committedPrefix, d) : [];
      const posTokens = done ? [[0]] : [[nextConfirmed], ...draft.map((t) => [t])];

      let res;
      if (isOblivious) {
        const newlyCommitted = done ? [] : pendingCommitTokens;
        committedLen += newlyCommitted.length;
        const ctCommit = sealValues(sk, packObliviousCommit(newlyCommitted, layout), 6, undefined, layout.logSlots);
        const ctBatch = sealValues(sk, packCausalPositions(posTokens, layout), 6, undefined, layout.logSlots);
        const ctInvL = sealAtScale(sk, packObliviousInvL(committedLen, layout.batchPositions, layout), 5, profile.q[5], layout.logSlots);
        const ctPosBias = sealValues(sk, packObliviousPosBias(model, committedLen, layout.batchPositions, layout), 3, undefined, layout.logSlots);
        res = await evaluator.runRequest(state, { blobs: [ctCommit, ctBatch, ctInvL, ctPosBias], fields: {} });
        pendingCommitTokens = [];
      } else {
        const ct = sealValues(sk, packCausalPositions(posTokens, layout), 6, undefined, layout.logSlots);
        res = await evaluator.runRequest(state, {
          blobs: [ct],
          fields: {
            activePositions: posTokens.length,
            prevCommitBlockIdx,
            prevCommitTokens: pendingCommitTokens.length,
            block0Tokens: 1,
          },
        });
      }
      assert.equal(res.outputLevel, 1);
      requests++;

      if (done) continue;

      const batchLogits = unpackMultifieldLogits(decrypt(sk, res.blobs[0]), posTokens.length, layout);
      matched = 0;
      let newConfirmed = null;
      for (let j = 0; j < draft.length; j++) {
        const idx = emitted.length;
        const targetTok = argmax(batchLogits[j]);
        for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(batchLogits[j][v] - ref.logits[idx][v]));
        if (targetTok === draft[j]) {
          emitted.push(draft[j]);
          matched++;
        } else {
          emitted.push(targetTok);
          newConfirmed = targetTok;
          break;
        }
      }
      if (newConfirmed === null) {
        const idx = emitted.length;
        const bLogits = batchLogits[draft.length];
        for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(bLogits[v] - ref.logits[idx][v]));
        const bonus = argmax(bLogits);
        emitted.push(bonus);
        newConfirmed = bonus;
      }

      pendingCommitTokens = [nextConfirmed, ...draft.slice(0, matched)];
      prevCommitBlockIdx = matched;
      nextConfirmed = newConfirmed;
    }

    assert.deepEqual(emitted, ref.tokens, `${layout.mode} K=${layout.draftLength} must match plaintext exactly`);
    assert.ok(maxLogitErr < 0.05, `${layout.mode} K=${layout.draftLength} maxLogitErr=${maxLogitErr} >= 0.05`);
    return { emitted, requests, maxLogitErr };
  } finally {
    evaluator.freeSession(state);
  }
}

test('multifield WebGPU equals CPU RNS bit-for-bit on simd-1ct-spec AND simd-1ct-oblivious', async () => {
  const profile = lookupProfile(MULTIFIELD_PROFILE);
  const { model } = loadMultifieldModel();
  const sk = SecretKey.generate(profile);
  const sample = multifieldCases('holdout')[0];
  const gpu = await openDevice();

  try {
    for (const mode of ['simd-1ct-spec', 'simd-1ct-oblivious']) {
      const layout = multifieldLayout({ mode, draftLength: 3 });
      const keys = generateMultifieldKeys(sk, layout);
      const heGpu = new HeDevice(gpu.device, { ...profile, logSlots: layout.logSlots });
      const heCpu = new CpuDevice({ profile: profile.id, profileDigest: profile.digest, logN: profile.logN, logSlots: layout.logSlots, q: profile.q, p: profile.p });
      const evGpu = new MultifieldEvaluator(heGpu, model, layout);
      const evCpu = new MultifieldEvaluator(heCpu, model, layout);
      evGpu.loadKeys(keys);
      evCpu.loadKeys(keys);

      const sGpu = evGpu.createSession();
      const sCpu = evCpu.createSession();

      // Round 0: prefill prompt + 3 drafts
      const pos0 = [sample.tokens, [sample.expected[0]], [sample.expected[1]], [sample.expected[2]]];
      const ct0 = sealValues(sk, packCausalPositions(pos0, layout), 6, undefined, layout.logSlots);
      const f0 = mode === 'simd-1ct-oblivious' ? {} : { activePositions: 4, prevCommitBlockIdx: -1, prevCommitTokens: 0, block0Tokens: MULTIFIELD_PROMPT_LEN };
      const rG0 = await evGpu.runRequest(sGpu, { blobs: [ct0], fields: f0 });
      const rC0 = await evCpu.runRequest(sCpu, { blobs: [ct0], fields: f0 });
      assert.deepEqual(rG0.blobs[0], rC0.blobs[0], `${mode} round 0 WebGPU vs CPU must be byte-identical`);

      // Round 1: commit prefix (prompt + first 2 accepted) and verify next 4 positions
      const pos1 = [[sample.expected[2]], [sample.expected[3]], [sample.expected[4]], [sample.expected[5]]];
      const ct1 = sealValues(sk, packCausalPositions(pos1, layout), 6, undefined, layout.logSlots);
      let req1;
      if (mode === 'simd-1ct-oblivious') {
        const committed = [...sample.tokens, sample.expected[0], sample.expected[1]];
        const ctCommit = sealValues(sk, packObliviousCommit(committed, layout), 6, undefined, layout.logSlots);
        const ctInvL = sealAtScale(sk, packObliviousInvL(committed.length, layout.batchPositions, layout), 5, profile.q[5], layout.logSlots);
        const ctPosBias = sealValues(sk, packObliviousPosBias(model, committed.length, layout.batchPositions, layout), 3, undefined, layout.logSlots);
        req1 = { blobs: [ctCommit, ct1, ctInvL, ctPosBias], fields: {} };
      } else {
        req1 = { blobs: [ct1], fields: { activePositions: 4, prevCommitBlockIdx: 2, prevCommitTokens: 6, block0Tokens: 1 } };
      }
      const rG1 = await evGpu.runRequest(sGpu, req1);
      const rC1 = await evCpu.runRequest(sCpu, req1);
      assert.deepEqual(rG1.blobs[0], rC1.blobs[0], `${mode} round 1 WebGPU vs CPU must be byte-identical`);

      evGpu.freeSession(sGpu);
      evCpu.freeSession(sCpu);
    }
  } finally {
    await gpu.close();
  }
});

test('all five multifield modes (serial-opt, fixed-batch-simd, simd-1ct-spec, simd-1ct-oblivious, oblivious-fixed) match 8-token plaintext on WebGPU', async () => {
  const profile = lookupProfile(MULTIFIELD_PROFILE);
  const { model } = loadMultifieldModel();
  const sk = SecretKey.generate(profile);
  const drafters = createMultifieldDrafters(model);
  const holdout = multifieldCases('holdout');
  const gpu = await openDevice();

  try {
    // 1. serial-opt (4 keys, level-5 inputs, 8 requests)
    {
      const layout = multifieldLayout({ mode: 'serial-opt' });
      assert.equal(layout.keyCount, 4);
      const he = new HeDevice(gpu.device, { ...profile, logSlots: layout.logSlots });
      const ev = new MultifieldEvaluator(he, model, layout);
      ev.loadKeys(generateMultifieldKeys(sk, layout));
      const res = await runSingleTicket({ evaluator: ev, sk, model, layout, prompt: holdout[0].tokens, drafter: drafters.localMid });
      assert.equal(res.requests, 8);
      assert.deepEqual(res.emitted, holdout[0].expected);
    }

    // 2. fixed-batch-simd (B = 4 independent unseen holdout tickets in parallel, ONLY 4 cold keys!)
    {
      const batch = holdout.slice(0, 4);
      const layout = multifieldLayout({ mode: 'fixed-batch-simd', batchTickets: 4 });
      assert.equal(layout.keyCount, 4);
      const he = new HeDevice(gpu.device, { ...profile, logSlots: layout.logSlots });
      const ev = new MultifieldEvaluator(he, model, layout);
      ev.loadKeys(generateMultifieldKeys(sk, layout));
      const state = ev.createSession();
      const emitted = batch.map(() => []);
      const refs = batch.map((r) => plainGreedy(model, r.tokens));
      let maxErr = 0;

      const ct0 = sealValues(sk, packFixedBatchMultiHot(batch.map((r) => r.tokens), layout), 5, undefined, layout.logSlots);
      const r0 = await ev.runRequest(state, { blobs: [ct0], fields: { stepTokens: MULTIFIELD_PROMPT_LEN } });
      assert.equal(r0.outputLevel, 1);
      const l0 = unpackMultifieldLogits(decrypt(sk, r0.blobs[0]), 4, layout);
      for (let b = 0; b < 4; b++) {
        for (let v = 0; v < 32; v++) maxErr = Math.max(maxErr, Math.abs(l0[b][v] - refs[b].logits[0][v]));
        emitted[b].push(argmax(l0[b]));
      }
      for (let step = 1; step < MULTIFIELD_GENERATED; step++) {
        const ct = sealValues(sk, packFixedBatchMultiHot(emitted.map((e) => [e[step - 1]]), layout), 5, undefined, layout.logSlots);
        const r = await ev.runRequest(state, { blobs: [ct], fields: { stepTokens: 1 } });
        assert.equal(r.outputLevel, 1);
        const ls = unpackMultifieldLogits(decrypt(sk, r.blobs[0]), 4, layout);
        for (let b = 0; b < 4; b++) {
          for (let v = 0; v < 32; v++) maxErr = Math.max(maxErr, Math.abs(ls[b][v] - refs[b].logits[step][v]));
          emitted[b].push(argmax(ls[b]));
        }
      }
      ev.freeSession(state);
      for (let b = 0; b < 4; b++) assert.deepEqual(emitted[b], batch[b].expected);
      assert.ok(maxErr < 0.05, `fixed-batch-simd maxErr=${maxErr}`);
    }

    // 3. simd-1ct-spec AND simd-1ct-oblivious across K = 1, 3, 7 with weak drafter (real mid-draft rejections + rollbacks) AND ceiling
    for (const mode of ['simd-1ct-spec', 'simd-1ct-oblivious']) {
      for (const k of [1, 3, 7]) {
        const layout = multifieldLayout({ mode, draftLength: k });
        const he = new HeDevice(gpu.device, { ...profile, logSlots: layout.logSlots });
        const ev = new MultifieldEvaluator(he, model, layout);
        ev.loadKeys(generateMultifieldKeys(sk, layout));

        const resWeak = await runSingleTicket({ evaluator: ev, sk, model, layout, prompt: holdout[3].tokens, drafter: drafters.localWeak });
        assert.deepEqual(resWeak.emitted, holdout[3].expected);

        const resCeil = await runSingleTicket({ evaluator: ev, sk, model, layout, prompt: holdout[3].tokens, drafter: drafters.ceiling });
        assert.deepEqual(resCeil.emitted, holdout[3].expected);
        assert.equal(resCeil.requests, Math.ceil(MULTIFIELD_GENERATED / (k + 1)));

        if (mode === 'simd-1ct-oblivious' && k === 3) {
          const resFixed = await runSingleTicket({ evaluator: ev, sk, model, layout, prompt: holdout[3].tokens, drafter: drafters.localStrong, fixedRounds: 4 });
          assert.equal(resFixed.requests, 4);
          assert.deepEqual(resFixed.emitted, holdout[3].expected);
        }
      }
    }
  } finally {
    await gpu.close();
  }
});
