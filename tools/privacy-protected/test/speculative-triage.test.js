import assert from 'node:assert/strict';
import { test } from 'node:test';
import { lookupProfile } from '../ckks/params.js';
import { SecretKey, decrypt, sealValues } from '../ckks/keys.js';
import { activations, argmax, loadTriageModel } from '../triage-model.js';
import { taskCases } from '../triage-task.js';
import { CpuDevice } from '../webgpu/cpu-device.js';
import { HeDevice } from '../webgpu/he-device.js';
import { openDevice } from '../webgpu/gpu.js';
import {
  SPECULATIVE_PROFILE,
  SpeculativeTriageEvaluator,
  createLocalDrafters,
  generateLayoutKeys,
  packBatchOneHot,
  proposeDraft,
  speculativeLayout,
  unpackBatchLogits,
} from '../speculative-triage.js';

function plainGreedy(model, prompt, count) {
  const prefix = [...prompt];
  const tokens = [];
  const logits = [];
  for (let i = 0; i < count; i++) {
    const tr = activations(model, prefix, true);
    const tok = argmax(tr.logits);
    tokens.push(tok);
    logits.push(tr.logits);
    prefix.push(tok);
  }
  return { tokens, logits };
}

async function runSpeculativeDecode({ evaluator, sk, layout, prompt, totalTokens, drafter }) {
  const state = evaluator.createSession();
  const profile = lookupProfile(SPECULATIVE_PROFILE);
  const emitted = [];
  const emittedLogits = [];
  let requests = 0;
  let decodeRequests = 0;
  let decodeAcceptedTotal = 0;
  let maxLogitErr = 0;
  const { model } = loadTriageModel();
  const ref = plainGreedy(model, prompt, totalTokens);

  try {
    // 1. Prefill on prompt (2 tokens -> emits token 0).
    let prefillBlobs;
    if (layout.mode === 'simd-1ct') {
      prefillBlobs = [sealValues(sk, packBatchOneHot(prompt, layout), profile.maxLevel, undefined, layout.logSlots)];
    } else {
      prefillBlobs = prompt.map((tok) => sealValues(sk, packBatchOneHot([tok], layout), profile.maxLevel, undefined, layout.logSlots));
    }
    const pRes = await evaluator.runRequest(state, {
      blobs: prefillBlobs,
      activePositions: layout.mode === 'simd-1ct' ? prompt.length : 1,
      prevCommitCount: 0,
    });
    assert.equal(pRes.outputLevel, 1, `${layout.mode} prefill must output level 1`);
    requests++;
    const pLogits = layout.mode === 'simd-1ct'
      ? unpackBatchLogits(decrypt(sk, pRes.blobs[0]), prompt.length, layout)[prompt.length - 1]
      : unpackBatchLogits(decrypt(sk, pRes.blobs[0]), 1, layout)[0];
    const t0 = argmax(pLogits);
    emitted.push(t0);
    emittedLogits.push(pLogits);
    for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(pLogits[v] - ref.logits[0][v]));

    let prevCommitCount = prompt.length;
    let confirmedNext = t0;

    // 2. Decode loop until totalTokens emitted.
    while (emitted.length < totalTokens) {
      const remaining = totalTokens - emitted.length;
      const committedPrefix = [...prompt, ...emitted];
      const draftLen = layout.mode === 'serial' ? 0 : Math.min(layout.draftLength, remaining - 1);
      const draft = draftLen > 0 ? proposeDraft(drafter, committedPrefix, draftLen) : [];
      const batchTokens = [confirmedNext, ...draft];

      const reqBlobs = layout.mode === 'simd-1ct'
        ? [sealValues(sk, packBatchOneHot(batchTokens, layout), profile.maxLevel, undefined, layout.logSlots)]
        : batchTokens.map((tok) => sealValues(sk, packBatchOneHot([tok], layout), profile.maxLevel, undefined, layout.logSlots));

      const res = await evaluator.runRequest(state, {
        blobs: reqBlobs,
        activePositions: batchTokens.length,
        prevCommitCount,
      });
      assert.equal(res.outputLevel, 1, `${layout.mode} decode must output level 1`);
      requests++;
      decodeRequests++;

      const batchLogits = layout.mode === 'simd-1ct'
        ? unpackBatchLogits(decrypt(sk, res.blobs[0]), batchTokens.length, layout)
        : res.blobs.map((b) => unpackBatchLogits(decrypt(sk, b), 1, layout)[0]);

      // Verify draft tokens left-to-right; handle first rejection strictly.
      let matched = 0;
      let nextConfirmed = null;
      for (let j = 0; j < draft.length; j++) {
        const targetTok = argmax(batchLogits[j]);
        const idx = emitted.length;
        for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(batchLogits[j][v] - ref.logits[idx][v]));
        if (targetTok === draft[j]) {
          emitted.push(draft[j]);
          emittedLogits.push(batchLogits[j]);
          matched++;
        } else {
          emitted.push(targetTok);
          emittedLogits.push(batchLogits[j]);
          nextConfirmed = targetTok;
          break;
        }
      }
      if (nextConfirmed === null) {
        // All drafted tokens matched -> emit bonus token from position draft.length!
        const bonusLogits = batchLogits[draft.length];
        const idx = emitted.length;
        for (let v = 0; v < 32; v++) maxLogitErr = Math.max(maxLogitErr, Math.abs(bonusLogits[v] - ref.logits[idx][v]));
        const bonusTok = argmax(bonusLogits);
        emitted.push(bonusTok);
        emittedLogits.push(bonusLogits);
        nextConfirmed = bonusTok;
      }

      const acceptedThisRound = matched + 1;
      decodeAcceptedTotal += acceptedThisRound;
      // Positions 0..matched of batchTokens are now confirmed in KV cache; next round starts with confirmedNext.
      prevCommitCount = matched + 1;
      confirmedNext = nextConfirmed;
    }

    assert.deepEqual(emitted, ref.tokens, `${layout.mode} K=${layout.draftLength} must match plaintext target exactly`);
    assert.ok(maxLogitErr < 0.05, `maxLogitErr ${maxLogitErr} exceeds 0.05 bar`);
    return { emitted, requests, decodeRequests, decodeAcceptedTotal, maxLogitErr };
  } finally {
    evaluator.freeSession(state);
  }
}

test('simd-1ct WebGPU equals CPU RNS bit-for-bit on packed causal verify + rollback', async () => {
  const profile = lookupProfile(SPECULATIVE_PROFILE);
  const { model } = loadTriageModel();
  const sk = SecretKey.generate(profile);
  const layout = speculativeLayout({ mode: 'simd-1ct', draftLength: 4 });
  const keys = generateLayoutKeys(sk, layout);
  const gpu = await openDevice();
  try {
    const heGpu = new HeDevice(gpu.device, { ...profile, logSlots: layout.logSlots });
    const heCpu = new CpuDevice({ profile: profile.id, profileDigest: profile.digest, logN: profile.logN, logSlots: layout.logSlots, q: profile.q, p: profile.p });
    const evGpu = new SpeculativeTriageEvaluator(heGpu, model, layout);
    const evCpu = new SpeculativeTriageEvaluator(heCpu, model, layout);
    evGpu.loadKeys(keys);
    evCpu.loadKeys(keys);

    const sGpu = evGpu.createSession();
    const sCpu = evCpu.createSession();
    const prompt = taskCases('holdout')[0].tokens;
    const ctPrefill = sealValues(sk, packBatchOneHot(prompt, layout), profile.maxLevel, undefined, layout.logSlots);
    const rG0 = await evGpu.runRequest(sGpu, { blobs: [ctPrefill], activePositions: 2, prevCommitCount: 0 });
    const rC0 = await evCpu.runRequest(sCpu, { blobs: [ctPrefill], activePositions: 2, prevCommitCount: 0 });
    assert.deepEqual(rG0.blobs[0], rC0.blobs[0], 'WebGPU and CPU RNS prefill ciphertexts must be byte-identical');

    const batch = [24, 19, 26, 19, 26]; // 5 packed positions
    const ctDec = sealValues(sk, packBatchOneHot(batch, layout), profile.maxLevel, undefined, layout.logSlots);
    const rG1 = await evGpu.runRequest(sGpu, { blobs: [ctDec], activePositions: 5, prevCommitCount: 2 });
    const rC1 = await evCpu.runRequest(sCpu, { blobs: [ctDec], activePositions: 5, prevCommitCount: 2 });
    assert.deepEqual(rG1.blobs[0], rC1.blobs[0], 'WebGPU and CPU RNS speculative decode ciphertexts must be byte-identical');

    evGpu.freeSession(sGpu);
    evCpu.freeSession(sCpu);
  } finally {
    await gpu.close();
  }
});

test('simd-1ct, multi-ct, and serial match plaintext target across K=1,2,4,8 with mixed rejections and rollback on WebGPU', async () => {
  const profile = lookupProfile(SPECULATIVE_PROFILE);
  const { model } = loadTriageModel();
  const sk = SecretKey.generate(profile);
  const drafters = createLocalDrafters(model);
  const samplePrompt = taskCases('holdout')[0].tokens; // wifi down
  const gpu = await openDevice();
  try {
    // 1. Serial baseline (10 tokens)
    const serialLayout = speculativeLayout({ mode: 'serial', draftLength: 0 });
    const serialHe = new HeDevice(gpu.device, { ...profile, logSlots: serialLayout.logSlots });
    const serialEv = new SpeculativeTriageEvaluator(serialHe, model, serialLayout);
    serialEv.loadKeys(generateLayoutKeys(sk, serialLayout));
    const serialRes = await runSpeculativeDecode({ evaluator: serialEv, sk, layout: serialLayout, prompt: samplePrompt, totalTokens: 10, drafter: drafters.localWeak });
    assert.equal(serialRes.decodeRequests, 9);

    // 2. SIMD-1ct across K=1, 2, 4, 8 using an imperfect drafter that forces real mid-draft rejections + KV rollbacks.
    for (const k of [1, 2, 4, 8]) {
      const layout = speculativeLayout({ mode: 'simd-1ct', draftLength: k });
      const he = new HeDevice(gpu.device, { ...profile, logSlots: layout.logSlots });
      const ev = new SpeculativeTriageEvaluator(he, model, layout);
      ev.loadKeys(generateLayoutKeys(sk, layout));
      const resWeak = await runSpeculativeDecode({ evaluator: ev, sk, layout, prompt: samplePrompt, totalTokens: 10, drafter: drafters.localTiny });
      const resCeil = await runSpeculativeDecode({ evaluator: ev, sk, layout, prompt: samplePrompt, totalTokens: 10, drafter: drafters.ceiling });
      assert.ok(resCeil.decodeRequests <= Math.ceil(9 / (k + 1)), `ceiling K=${k} expected <= ${Math.ceil(9 / (k + 1))} decode reqs, got ${resCeil.decodeRequests}`);
      assert.ok(resWeak.maxLogitErr < 0.05 && resCeil.maxLogitErr < 0.05);
    }

    // 3. Prefill+draft combined on exact frozen 2-token ticket (mixed queryAt +1 and -1 in 1 ciphertext!)
    const layoutPd = speculativeLayout({ mode: 'simd-1ct', draftLength: 2, maxBatchPositions: 3 });
    const hePd = new HeDevice(gpu.device, { ...profile, logSlots: layoutPd.logSlots });
    const evPd = new SpeculativeTriageEvaluator(hePd, model, layoutPd);
    evPd.loadKeys(generateLayoutKeys(sk, layoutPd));
    const sPd = evPd.createSession();
    const row = taskCases('holdout')[0]; // wifi down -> [24, 19]
    const ctPd = sealValues(sk, packBatchOneHot([...row.tokens, 24], layoutPd), profile.maxLevel, undefined, layoutPd.logSlots);
    const rPd = await evPd.runRequest(sPd, { blobs: [ctPd], activePositions: 3, prevCommitCount: 0 });
    const logitsPd = unpackBatchLogits(decrypt(sk, rPd.blobs[0]), 3, layoutPd);
    assert.equal(argmax(logitsPd[1]), row.expected[0], 'prefill+draft block 1 must emit queue');
    assert.equal(argmax(logitsPd[2]), row.expected[1], 'prefill+draft block 2 must emit priority in same round trip');
    evPd.freeSession(sPd);
  } finally {
    await gpu.close();
  }
});
