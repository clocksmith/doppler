#!/usr/bin/env node
// Run on a reserved GPU. The timing process holds one checkpoint resident.
// Run the two memory arms as separate invocations so their allocation peaks are independent.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { appendFileSync, closeSync, openSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { snapshotRuntimeConfig } from '../src/config/runtime.js';
import { mergeRuntimeValues } from '../src/config/runtime-merge.js';
import { createDopplerConfig } from '../src/config/schema/index.js';
import { parseManifest } from '../src/formats/rdrr/parsing.js';
import { getKernelCapabilities, initDevice } from '../src/gpu/device.js';
import { createPipeline } from '../src/inference/pipelines/text.js';
import { getBufferPool } from '../src/memory/buffer-pool.js';
import { getDeviceMemorySnapshot } from '../src/memory/device-budget.js';
import { createNodeFileArtifactStorageContext } from '../src/storage/artifact-storage-context.js';
import { installNodeFileFetchShim } from '../src/tooling/node-file-fetch.js';
import { bootstrapNodeWebGPU, releaseNodeWebGPU } from '../src/tooling/node-webgpu.js';

const TOKEN_COUNT = 256;
const PAIRS = 6;
const REQUESTS = 5;
const MEMORY_CAP = 256 * 1024 ** 2;
const GROWTH_TOLERANCE = 1024 ** 2;
const PROMPT = 'The capital of France is';
const usage = [
  'Usage: node tools/bench-inkling-decode-reuse.js <timing|memory-off|memory-on> <model-directory> <manifest-sha256> <new-receipt.jsonl>',
  '       node tools/bench-inkling-decode-reuse.js compare-memory <off-receipt.jsonl> <on-receipt.jsonl>',
].join('\n');

function compareMemory(offPath, onPath) {
  assert(offPath && onPath, usage);
  const arms = [offPath, onPath].map((file, index) => {
    const rows = readFileSync(file, 'utf8').trim().split('\n').map(line => JSON.parse(line));
    const setup = rows[0];
    const requests = rows.filter(row => row.type === 'memory');
    const verdict = rows.find(row => row.type === 'memory-verdict');
    const teardown = rows.at(-1);
    assert.equal(setup.mode, index ? 'memory-on' : 'memory-off');
    assert.equal(requests.length, REQUESTS);
    assert(verdict?.reservePass && teardown.type === 'teardown' && teardown.memory.reservedBytes === 0,
      'Memory arm is incomplete or failed');
    return { setup, requests, verdict };
  });
  const [off, on] = arms;
  assert.equal(on.setup.manifestHash, off.setup.manifestHash, 'Memory arms used different checkpoints');
  assert.equal(on.setup.commit, off.setup.commit, 'Memory arms used different source revisions');
  assert.deepEqual(on.setup.adapter, off.setup.adapter, 'Memory arms used different adapters');
  for (let i = 0; i < REQUESTS; i++) {
    assert.deepEqual(on.requests[i].tokenIds, off.requests[i].tokenIds, 'Memory-arm tokens differ');
  }
  const extraPeakBytes = on.verdict.devicePeakBytes - off.verdict.devicePeakBytes;
  const pass = extraPeakBytes <= MEMORY_CAP;
  console.log(JSON.stringify({ type: 'memory-comparison', extraPeakBytes, capBytes: MEMORY_CAP, pass }));
  assert(pass, 'Added peak GPU buffer allocations exceeded the 256 MiB cap');
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  const index = (sorted.length - 1) * fraction;
  const lower = Math.floor(index);
  return sorted[lower] + (sorted[Math.ceil(index)] - sorted[lower]) * (index - lower);
}

async function main() {
  const [mode, directory, expectedManifestHash, receiptPath] = process.argv.slice(2);
  if (mode === '--help') {
    console.log(usage);
    return;
  }
  if (mode === 'compare-memory') return compareMemory(directory, expectedManifestHash);
  assert(['timing', 'memory-off', 'memory-on'].includes(mode) && directory
    && /^[a-f0-9]{64}$/.test(expectedManifestHash ?? '') && receiptPath, usage);
  const modelDir = resolve(directory);
  const raw = readFileSync(resolve(modelDir, 'manifest.json'), 'utf8');
  const manifestHash = createHash('sha256').update(raw).digest('hex');
  assert.equal(manifestHash, expectedManifestHash, 'Manifest SHA-256 must match the pinned input');
  const manifest = parseManifest(raw);
  assert.equal(manifest.modelId, 'inkling-2-mini-text-bf16-af32', 'Expected full Inkling 2 Mini');
  closeSync(openSync(receiptPath, 'wx', 0o600));
  function record(row) {
    appendFileSync(receiptPath, JSON.stringify(row) + '\n');
  }

  installNodeFileFetchShim();
  const provider = await bootstrapNodeWebGPU();
  assert(provider.ok, 'Node WebGPU provider is unavailable');
  const device = await initDevice();
  const caps = getKernelCapabilities();
  assert(device && caps?.hasF16, 'Inkling requires an f16-capable WebGPU device');
  record({ type: 'setup', mode, manifestHash, modelId: manifest.modelId, caps,
    adapter: { vendor: device.adapterInfo?.vendor ?? null, device: device.adapterInfo?.device ?? null,
      provider: provider.provider },
    commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: import.meta.dirname, encoding: 'utf8' }).trim(),
    tokenCount: TOKEN_COUNT, pairs: PAIRS, requests: REQUESTS, prompt: PROMPT,
    minimumMedianGain: 0.10, minimumWins: 5, memoryCapBytes: MEMORY_CAP,
    growthToleranceBytes: GROWTH_TOLERANCE });
  const pool = getBufferPool(device);
  function memory() {
    const stats = pool.getStats();
    const deviceMemory = getDeviceMemorySnapshot(device);
    assert(deviceMemory, 'Doppler device allocation counters are unavailable');
    return { reservedBytes: stats.orderedReuse.bytes, peakReservedBytes: stats.orderedReuse.peakBytes,
      freePoolBytes: stats.resources.reusable.bytes, deviceLiveBytes: deviceMemory.liveBytes,
      devicePeakBytes: deviceMemory.peakBytes };
  }

  const loadStart = performance.now();
  const pipeline = await createPipeline(manifest, {
    gpu: { device },
    runtimeConfig: createDopplerConfig({ runtime: { inference: {
      generation: { disableMultiTokenDecode: true },
    } } }).runtime,
    storage: createNodeFileArtifactStorageContext(modelDir, manifest, { verifyHashes: true }),
  });
  const loadedRuntime = pipeline.runtimeConfig;
  record({ type: 'load', durationMs: performance.now() - loadStart, memory: memory() });
  try {
    assert(pipeline.loopSession, 'Loaded checkpoint did not activate its fixed-loop session');
    const suppressTokenIds = [...new Set([
      ...(pipeline.modelConfig.stopTokenIds ?? []), pipeline.tokenizer.getSpecialTokens?.()?.eos,
    ].filter(Number.isInteger))];
    record({ type: 'generation-policy', suppressTokenIds,
      reason: 'Hold the generated token count fixed across arms' });
    async function request(enabled, phase, index, isolatePool) {
      pipeline.reset();
      if (isolatePool) {
        pipeline.loopSession.releaseDecodeReuse();
        pool.clearPool();
        await pool.settleDeferredDestruction();
      }
      const before = memory();
      if (isolatePool) {
        assert.equal(before.reservedBytes, 0, 'Previous arm left an ordered reuse reserve');
        assert.equal(before.freePoolBytes, 0, 'Previous arm left free buffer-pool entries');
      }
      pipeline.runtimeConfig = snapshotRuntimeConfig(mergeRuntimeValues(loadedRuntime, {
        inference: { session: { decodeLoop: { bindGroupReuse: enabled } } },
      }));
      const arrivals = [];
      const start = performance.now();
      const { tokenIds, inputTokenIds, stats } = await pipeline.generateTokenIds(PROMPT, {
        maxTokens: TOKEN_COUNT, useChatTemplate: false, temperature: 0, topK: 1,
        topP: 1, repetitionPenalty: 1.1, seed: 0, suppressTokenIds, onToken: () => arrivals.push(performance.now()),
      });
      const totalMs = performance.now() - start;
      const after = memory();
      const decodeIntervals = arrivals.slice(1).map((time, i) => time - arrivals[i]);
      const row = { type: phase, index, enabled, inputTokenIds, tokenIds, totalMs,
        ttftMs: arrivals[0] - start, prefillMs: stats.prefillTimeMs, decodeMs: stats.decodeTimeMs,
        decodeIntervalP50Ms: decodeIntervals.length ? percentile(decodeIntervals, 0.5) : null,
        decodeIntervalP95Ms: decodeIntervals.length ? percentile(decodeIntervals, 0.95) : null,
        hits: stats.loopBindGroupHits, misses: stats.loopBindGroupMisses, before, after, decodeIntervals };
      record(row);
      assert.equal(tokenIds.length, TOKEN_COUNT, 'Prompt did not reach the frozen token count');
      assert.equal(arrivals.length, TOKEN_COUNT, 'Token callbacks did not cover the scored decode');
      if (enabled) assert(row.hits > 0, 'On arm recorded no bind-group hits');
      else assert(row.hits === 0 && row.misses === 0, 'Off arm touched the bind-group cache');
      return row;
    }

    if (mode === 'timing') {
      await request(false, 'warmup', 0, true);
      await request(true, 'warmup', 0, true);
      const pairs = [];
      for (let pair = 0; pair < PAIRS; pair++) {
        const firstEnabled = pair % 2 === 1;
        const first = await request(firstEnabled, 'timing', pair, true);
        const second = await request(!firstEnabled, 'timing', pair, true);
        const [off, on] = firstEnabled ? [second, first] : [first, second];
        assert.deepEqual(on.inputTokenIds, off.inputTokenIds, 'Pair prompt IDs differ');
        assert.deepEqual(on.tokenIds, off.tokenIds, 'Pair generated tokens differ');
        pairs.push({ off, on });
      }
      const medianOff = percentile(pairs.map(({ off }) => off.totalMs), 0.5);
      const medianOn = percentile(pairs.map(({ on }) => on.totalMs), 0.5);
      const medianGain = 1 - medianOn / medianOff;
      const wins = pairs.filter(({ off, on }) => on.totalMs < off.totalMs).length;
      const pass = wins >= 5 && medianGain >= 0.10;
      record({ type: 'timing-verdict', medianOff, medianOn, medianGain, wins, pass });
      assert(pass, 'Warm complete-request timing did not meet the frozen bar');
    } else {
      const enabled = mode === 'memory-on';
      const first = await request(enabled, 'memory', 0, false);
      for (let i = 1; i < REQUESTS; i++) {
        const row = await request(enabled, 'memory', i, false);
        assert(row.after.reservedBytes <= first.after.reservedBytes + GROWTH_TOLERANCE,
          'Post-request reuse reserve grew beyond tolerance');
      }
      const final = memory();
      record({ type: 'memory-verdict', ...final, reservePass: final.peakReservedBytes <= MEMORY_CAP });
      assert(final.peakReservedBytes <= MEMORY_CAP, 'Reuse reserve exceeded the 256 MiB cap');
    }
  } finally {
    await pipeline.unload();
    pool.clearPool();
    await pool.settleDeferredDestruction();
    const final = memory();
    record({ type: 'teardown', memory: final });
    assert.equal(final.reservedBytes, 0, 'Teardown left reuse-owned buffers');
  }
}

main().finally(releaseNodeWebGPU).catch((error) => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => {
  // Leave explicitly once the receipt is written. After the Node WebGPU provider is released the
  // process crashes during natural exit, and without the release it never exits; either would
  // hide the verdict or keep the checkpoint's GPU memory held.
  setImmediate(() => process.exit(process.exitCode ?? 0));
});
