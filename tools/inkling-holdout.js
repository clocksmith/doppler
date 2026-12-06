import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const lookup = Object.freeze({ mode: 'lookup', tokens: 4, minMatchTokens: 3, maxMatchTokens: 4, maxRejectedBlocks: 1 });
const maxOutputTokens = 128;
const timeLimitMs = 180000;

export function readHoldout(path, expectedHash) {
  const bytes = readFileSync(path);
  assert.equal(createHash('sha256').update(bytes).digest('hex'), expectedHash, 'Sealed case file differs');
  const cases = JSON.parse(bytes);
  assert(Array.isArray(cases) && cases.length === 10);
  const groups = new Map();
  const ids = new Set();
  for (const item of cases) {
    assert.deepEqual(Object.keys(item).sort(), ['category', 'id', 'prompt']);
    assert([item.id, item.category, item.prompt].every(value => typeof value === 'string' && value.trim().length));
    assert(!ids.has(item.id));
    ids.add(item.id);
    groups.set(item.category, (groups.get(item.category) ?? 0) + 1);
  }
  assert(groups.size === 5 && [...groups.values()].every(count => count === 2));
  assert.deepEqual([...groups.keys()].sort(), ['long-context retrieval', 'math', 'multi-hop lookup', 'recall', 'runnable code']);
  return cases;
}

export async function runHoldout(ctx) {
  const { cases, pipeline, record, runIndex } = ctx;
  assert.equal(pipeline.modelConfig.chatTemplateType, 'inkling2');
  const policy = { runIndex, maxOutputTokens, eos: 'normal', timeLimitMs, suiteSha256: ctx.suiteSha256,
    armOrder: 'alternating-by-case-and-round', template: 'inkling2', thinking: false, lookup, chunk: 64 };
  record({ type: 'holdout-policy', ...policy });
  ctx.setMode('delta');
  for (const [position, item] of cases.entries()) {
    const order = (position + runIndex) % 2 ? ['lookup4', 'ordinary'] : ['ordinary', 'lookup4'];
    for (const arm of order) {
      pipeline.reset();
      ctx.checkHost();
      const watchBefore = ctx.watch();
      const signal = AbortSignal.timeout(timeLimitMs);
      const start = performance.now();
      let first = null, output = null, status = 'ok', errorMessage = null, text = '', inputIds = [];
      const delivered = [];
      try {
        output = await pipeline.generateTokenIds(item.prompt, { ...ctx.greedy, useChatTemplate: true, thinking: false,
          suppressTokenIds: [], repetitionPenalty: 1, maxTokens: maxOutputTokens, speculation: arm === 'lookup4' ? lookup : null, signal,
          _onPromptTokenIds: ids => { inputIds = [...ids]; },
          onToken: id => { first ??= performance.now(); delivered.push(id); } });
        text = pipeline.tokenizer.decode(output.tokenIds, true, false);
      } catch (error) {
        errorMessage = error.message;
        status = /out of memory|allocation.*budget|budget.*exceed/i.test(error.message) ? 'oom' : 'error';
      }
      const wallMs = performance.now() - start;
      if (signal.aborted || wallMs >= timeLimitMs) status = 'timeout';
      const watchGpuNs = Number(ctx.watch() - watchBefore);
      assert(Number.isSafeInteger(watchGpuNs) && watchGpuNs >= 0);
      if (status === 'ok') {
        assert(output.inputTokenIds.length && output.tokenIds.length && output.tokenIds.length <= maxOutputTokens);
        assert.deepEqual(inputIds, output.inputTokenIds);
        assert.equal(output.stats.loopRollbackMode, 'delta');
      }
      record({ type: 'holdout-result', id: item.id, category: item.category, arm, runIndex, position, status,
        errorMessage, wallMs, text, tokenIds: output?.tokenIds ?? delivered, inputSha256: ctx.hashJson(inputIds),
        promptTokens: inputIds.length, ttftMs: first === null ? null : first - start,
        prefillMs: output?.stats.prefillTimeMs ?? null, decodeMs: output?.stats.decodeTimeMs ?? null,
        attempts: output?.stats.speculationAttempts ?? null, accepted: output?.stats.speculationAccepted ?? null,
        watchGpuNs, overlap: watchGpuNs > 0, memory: ctx.memory() });
      if (errorMessage && /device (was )?lost|GPUDevice.*lost/i.test(errorMessage)) throw new Error(errorMessage);
    }
  }
}
