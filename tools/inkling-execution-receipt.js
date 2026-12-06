import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { getRuntimeConfig } from '../src/config/runtime.js';
import { hook } from './inkling-kernel-timestamps.js';
import { executedJavaScript, receiptStore } from './inkling-receipt-sources.js';
import { installReceiptGpu } from './inkling-receipt-gpu.js';
import { verifyExecutionReceipt } from './verify-inkling-execution-receipt.js';

const root = resolve(import.meta.dirname, '..');
export function prepareExecutionReceipt(device, path) {
  const store = receiptStore(path + '.cas', true);
  return { store, gpu: installReceiptGpu(device, store) };
}

export async function runInklingExecutionReceipt(ctx) {
  const { gpu, store } = ctx.executionReceipt;
  const { pipeline, shortIds, greedy, manifestHash, commit, hashJson } = ctx;
  ctx.setMode('delta');
  pipeline.reset();
  await ctx.device.queue.onSubmittedWorkDone();
  ctx.checkHost();
  const before = ctx.watch(), state = pipeline.generator._state;
  const expectedInput = '38bb5edf9183062f4f4484b456447d643c1ef841f3fd6fe15579d1ed7ef7ee3c';
  assert.equal(hashJson(shortIds), expectedInput);
  const positions = [], restore = [];
  const putConfig = c => store.put(JSON.stringify(c, (_, value) => {
    assert(typeof value !== 'function' && typeof value !== 'symbol', 'Unsupported executable runtime configuration');
    if (value === undefined) return { $undefined: true };
    if (typeof value === 'number' && !Number.isFinite(value)) return { $number: String(value) };
    return value;
  }));
  const configs = { runtime: putConfig(pipeline.runtimeConfig), generator: putConfig(state.runtimeConfig),
    global: putConfig(getRuntimeConfig()), bindGroupReuseEnv: process.env.DOPPLER_LOOP_BIND_GROUP_REUSE ?? null };
  try {
    for (const [method, name] of [['_prefill', 'prefill'], ['_decodeStepToLogits', 'decode']]) {
      restore.push(hook(pipeline.generator, method, fn => async function (ids, opts, ...more) {
        positions.push({ name, position: state.currentSeqLen, rows: name === 'prefill' ? ids.length : 1 });
        gpu.phase(name);
        gpu.state('before-' + name, state);
        try { return await fn.call(this, ids, opts, ...more); }
        finally { gpu.state('after-' + name, state); gpu.phase('request'); }
      }));
    }
    gpu.start();
    const { output, scripts } = await executedJavaScript(store, root, async () => {
      ctx.device.pushErrorScope('validation');
      try {
        const out = await pipeline.generateTokenIds('', { ...greedy, inputIds: shortIds, maxTokens: 2,
          repetitionPenalty: 1, profile: false, speculation: null,
          _onAfterLoopSlotKVWrite: ctx.guarded((step, span) => gpu.slotWrite(step, span, state)) });
        await ctx.device.queue.onSubmittedWorkDone();
        return out;
      } finally {
        const error = await ctx.device.popErrorScope();
        assert(!error, 'WebGPU validation failed: ' + error?.message);
      }
    });
    const trace = gpu.finish();
    assert.deepEqual(positions, [{ name: 'prefill', position: 0, rows: 13 }, { name: 'decode', position: 13, rows: 1 }]);
    assert.deepEqual(output.inputTokenIds, shortIds);
    assert.deepEqual(output.tokenIds, [68014, 3711]);
    assert.equal(output.stats.loopRollbackMode, 'delta');
    const watchGpuNs = Number(ctx.watch() - before);
    assert(Number.isSafeInteger(watchGpuNs) && watchGpuNs >= 0);
    ctx.checkHost();
    const doc = { schema: 'inkling-execution-receipt/v1', manifestHash, commit, manifest: store.put(ctx.manifestRaw), configs,
      inputs: shortIds, output: output.tokenIds, positions, scripts: store.json(scripts), trace: store.json(trace),
      node: process.version, v8: process.versions.v8, features: [...ctx.device.features].sort(), prefillChunk: ctx.prefillChunk };
    const ref = store.json(doc);
    const counts = verifyExecutionReceipt(ref, store, root);
    ctx.record({ type: 'execution-receipt', root: ref, manifestHash, commit, runIndex: ctx.runIndex, ...counts,
      watchGpuNs, overlap: watchGpuNs > 0, pass: true });
  } finally {
    for (const undo of restore.reverse()) undo();
    gpu.close();
  }
}
