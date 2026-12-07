import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { forgeInkling2SourceTruth } from '../../src/converter/inkling2-source-truth.js';
import { createDopplerConfig } from '../../src/config/schema/index.js';
import { setDevice } from '../../src/gpu/device.js';
import { destroyBufferPool } from '../../src/memory/buffer-pool.js';
import { MixedGeometryKVCache } from '../../src/inference/kv-cache/mixed-geometry.js';
import { compileExecutionPlanState } from '../../src/inference/pipelines/text/execution/execution-plan.js';
import { PipelineGenerator } from '../../src/inference/pipelines/text/generator/generator.js';
import { LoopSlotSession, LOOP_CONV_BUFFER_KINDS } from '../../src/inference/pipelines/text/loop/loop-session.js';
import { withLoopSequenceTransaction } from '../../src/inference/pipelines/text/loop/loop-transaction.js';
import { PipelineState } from '../../src/inference/pipelines/text/state.js';
import { SpeculativeDecoder } from '../../src/inference/speculative.js';

const pinned = JSON.parse(
  readFileSync(new URL('../fixtures/inkling2-mini/official-source-metadata.json', import.meta.url), 'utf8')
);

// 1. ModelIR v2 preserves drafter.speculate as unlowered until the bundled MTP drafter is qualified
{
  const { receipt } = forgeInkling2SourceTruth(pinned.config, pinned.tensors, {
    checkpointId: pinned.checkpointId,
    repository: pinned.checkpointId,
    revision: pinned.revision,
  });
  assert.equal(receipt.modelIR.supportScope.unloweredEntryPoints.includes('drafter.speculate'), true);
  const drafterEntry = receipt.modelIR.entryPoints.find((entry) => entry.id === 'drafter.speculate');
  assert.ok(drafterEntry);
  assert.equal(drafterEntry.status, 'unlowered');
}

// 2. Fixed-loop lookup speculation preserves exact baseline tokens while reporting acceptance & latency metrics
const savedUsage = globalThis.GPUBufferUsage;
globalThis.GPUBufferUsage = { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8 };
const device = {
  features: new Set(),
  limits: { maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 24 },
  createBindGroup() {
    throw new Error('Synthetic fixed-loop preservation fixture has no WGSL kernels.');
  },
  createBuffer({ size, usage, label }) {
    return { size, usage, label, bytes: new Uint8Array(size), destroy() {} };
  },
  createCommandEncoder() {
    const commands = [];
    return {
      clearBuffer(buffer, offset, size) {
        commands.push(() => buffer.bytes.fill(0, offset, offset + size));
      },
      copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
        commands.push(() => dst.bytes.set(src.bytes.subarray(srcOffset, srcOffset + size), dstOffset));
      },
      finish() {
        return commands;
      },
    };
  },
  queue: {
    submit(commandBuffers) {
      for (const commands of commandBuffers) {
        for (const command of commands) command();
      }
    },
    async onSubmittedWorkDone() {},
  },
};

function createFixedLoopGeneratorHarness() {
  const vocab = 64;
  const windowSize = 32;
  const kvCache = new MixedGeometryKVCache({
    numLayers: 2,
    layerTypes: ['sliding_attention', 'full_attention'],
    headDim: 1,
    numHeads: 1,
    maxSeqLen: 128,
    kvDtype: 'f32',
    pageSize: 4,
    useGPU: true,
    slidingWindow: windowSize,
    slidingLayerLayout: 'ring',
  });
  const loopSession = new LoopSlotSession({
    stateSlotCount: 2,
    hiddenSize: 1,
    kvWidth: 1,
    convKernelSize: 3,
  });
  const runtimeConfig = createDopplerConfig({
    runtime: {
      inference: {
        compute: { activationDtype: 'f32' },
        generation: { disableMultiTokenDecode: true },
        session: {
          decodeLoop: {
            batchSize: 1,
            stopCheckMode: 'batch',
            readbackInterval: 1,
            readbackMode: 'sequential',
            ringTokens: 1,
            ringStop: 1,
            ringStaging: 1,
            disableCommandBatching: true,
            rollback: 'delta',
            bindGroupReuse: false,
          },
        },
      },
    },
  }).runtime;

  const state = new PipelineState();
  Object.assign(state, {
    kvCache,
    loopSession,
    isLoaded: true,
    modelConfig: {
      vocabSize: vocab,
      hiddenSize: 1,
      numLayers: 2,
      stopTokenIds: [2],
      slidingWindow: windowSize,
      useMoE: true,
      executionSchedule: { kind: 'fixed-loop' },
    },
    tokenizer: {
      getSpecialTokens: () => ({ eos: 2 }),
      getVocabSize: () => vocab,
    },
    runtimeConfig,
  });
  state.executionPlanState = compileExecutionPlanState({
    runtimeConfig: state.runtimeConfig,
    resolvedKernelPath: null,
    kernelPathSource: 'none',
  });

  // Deterministic transition: matches prompt suffix [10, 11, 12, 13] for the first 3 drafted
  // tokens (11, 12, 13), then diverges on the 4th position to exercise rollback + replay!
  function stepLogitRow(token) {
    const pos = state.currentSeqLen;
    const convByte = LOOP_CONV_BUFFER_KINDS.reduce((sum, kind) => sum + loopSession.getBuffer(kind).bytes[0], 0);
    const ring0 = kvCache.layers[0].keysGPU.bytes[0];
    let next;
    if (token === 10 && pos < 12) next = 11;
    else if (token === 11 && pos < 13) next = 12;
    else if (token === 12 && pos < 14) next = 13;
    else next = ((token * 5 + pos + convByte + ring0) % (vocab - 3)) + 3;

    const key = device.createBuffer({ size: 4 });
    const value = device.createBuffer({ size: 4 });
    key.bytes.fill((next + 1) % 251);
    value.bytes.fill((next + 2) % 251);
    for (let slot = 0; slot < kvCache.numLayers; slot++) {
      kvCache.updateFromGPU(slot, key, value, pos, 1);
    }
    for (const [j, kind] of LOOP_CONV_BUFFER_KINDS.entries()) {
      const bytes = loopSession.getBuffer(kind).bytes;
      for (let b = 0; b < bytes.length; b++) {
        bytes[b] = (bytes[b] * 3 + token + pos + j + b) % 251;
      }
    }
    state.currentSeqLen += 1;
    loopSession.slotSeqLens.fill(state.currentSeqLen);

    const row = new Float32Array(vocab);
    row[next] = 10;
    return { row, next };
  }

  const generator = new PipelineGenerator(state);
  generator._prefillInputIdsToLogits = async (ids) => {
    kvCache.clear();
    loopSession.reset();
    state.currentSeqLen = 0;
    let lastRow = null;
    for (const token of ids) {
      lastRow = stepLogitRow(token).row;
    }
    return lastRow;
  };
  generator._prefill = async (ids, options) => {
    return withLoopSequenceTransaction(state, options, () => {
      const rows = new Float32Array(ids.length * vocab);
      for (const [i, token] of ids.entries()) {
        const { row } = stepLogitRow(token);
        rows.set(row, i * vocab);
      }
      return options._returnAllLogits ? rows : rows.subarray((ids.length - 1) * vocab);
    }, { tokens: ids.length });
  };
  generator._decodeNextTokenViaLogits = async (generatedIds, options) => {
    const lastToken = generatedIds[generatedIds.length - 1];
    const row = await generator._prefill([lastToken], options);
    return generator._sampleNextTokenFromLogits(row, generatedIds, options);
  };

  return {
    generator,
    state,
    close() {
      kvCache.destroy();
      loopSession.destroy();
    },
  };
}

setDevice(device, { platformConfig: null });
try {
  // Prompt contains repeating anchor [10, 11, 12, 13] and ends with 10 so lookup proposes [11, 12, 13]
  const prompt = [4, 5, 10, 11, 12, 13, 6, 7, 10];
  const baseGenOpts = {
    inputIds: prompt,
    useChatTemplate: false,
    maxTokens: 8,
    temperature: 0,
    repetitionPenalty: 1,
  };

  const baselineHarness = createFixedLoopGeneratorHarness();
  let baselineResult;
  try {
    baselineResult = await baselineHarness.generator.generateTokenIds('', {
      ...baseGenOpts,
      speculation: null,
    });
  } finally {
    baselineHarness.close();
  }

  const speculativeHarness = createFixedLoopGeneratorHarness();
  let speculativeResult;
  let speculativeLatencyMs;
  try {
    const startMs = performance.now();
    speculativeResult = await speculativeHarness.generator.generateTokenIds('', {
      ...baseGenOpts,
      speculation: {
        mode: 'lookup',
        tokens: 3,
        minMatchTokens: 1,
        maxMatchTokens: 2,
        maxRejectedBlocks: 2,
      },
    });
    speculativeLatencyMs = performance.now() - startMs;
  } finally {
    speculativeHarness.close();
  }

  // Exact output token preservation
  assert.deepEqual(speculativeResult.tokenIds, baselineResult.tokenIds);
  assert.equal(speculativeResult.tokenIds.length, 8);
  assert.deepEqual(speculativeResult.tokenIds.slice(0, 3), [11, 12, 13]);

  // Measurable speculative acceptance and latency metrics
  assert.ok(speculativeResult.stats.speculationAttempts >= 3, 'expected at least 3 speculation attempts');
  assert.ok(speculativeResult.stats.speculationAccepted >= 2, 'expected at least 2 accepted draft tokens');
  assert.ok(
    speculativeResult.stats.speculationAccepted < speculativeResult.stats.speculationAttempts,
    'expected partial rejection to exercise rollback and replay while preserving tokens'
  );
  const acceptanceRate = speculativeResult.stats.speculationAccepted / speculativeResult.stats.speculationAttempts;
  assert.ok(acceptanceRate > 0 && acceptanceRate <= 1);
  assert.ok(speculativeResult.stats.loopSnapshotCount > 0, 'expected loop delta snapshots during verification');
  assert.ok(Number.isFinite(speculativeResult.stats.ttftMs) && speculativeResult.stats.ttftMs >= 0);
  assert.ok(Number.isFinite(speculativeResult.stats.decodeTimeMs) && speculativeResult.stats.decodeTimeMs >= 0);
  assert.ok(Number.isFinite(speculativeResult.stats.totalTimeMs) && speculativeResult.stats.totalTimeMs >= 0);
  assert.ok(Number.isFinite(speculativeLatencyMs) && speculativeLatencyMs > 0);

  // Also test SpeculativeDecoder exact token preservation on a greedy-aligned draft/target pair
  const vocabSize = 16;
  const targetTokens = [3, 7, 11, 5, 9, 2];
  const makeDeterministicModel = (tokens) => ({
    forward(inputIds, kvCache) {
      const pos = inputIds.length - 1;
      const logits = new Float32Array(vocabSize).fill(-20);
      const token = tokens[Math.min(pos, tokens.length - 1)];
      logits[token] = 20;
      return { logits, newKVCache: { pos: pos + 1, seen: (kvCache?.seen ?? 0) + 1 } };
    },
  });
  const specDecoder = new SpeculativeDecoder({
    numDraftTokens: 3,
    maxRejectionRetries: 2,
    enableTreeDraft: false,
    temperature: 0.01,
    randomSeed: 7,
  });
  specDecoder.setDraftModel(makeDeterministicModel([3, 7, 9, 5, 9, 2])); // deliberate mismatch at index 2
  specDecoder.setMainModel(makeDeterministicModel(targetTokens));

  const specStart = performance.now();
  const stepResult = await specDecoder.step([1], { pos: 0 }, { pos: 0 });
  const specElapsedMs = performance.now() - specStart;
  assert.deepEqual(
    stepResult.newTokens,
    [3, 7, 11],
    'SpeculativeDecoder must preserve exact target token sequence on draft rejection'
  );
  assert.ok(stepResult.acceptRate > 0 && stepResult.acceptRate < 1);
  const decoderStats = specDecoder.getStats();
  assert.equal(decoderStats.totalDrafted, 3);
  assert.equal(decoderStats.totalAccepted, 2);
  assert.equal(decoderStats.totalRejected, 1);
  assert.ok(decoderStats.averageAcceptRate > 0 && decoderStats.averageAcceptRate < 1);
  assert.ok(Number.isFinite(specElapsedMs) && specElapsedMs > 0);
} finally {
  destroyBufferPool(device);
  setDevice(null);
  globalThis.GPUBufferUsage = savedUsage;
}

console.log('inkling-speculative-preservation-gate.test: ok');
