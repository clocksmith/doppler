#!/usr/bin/env node
// Full-checkpoint qualification of fixed-loop rollback modes on Inkling 2 Mini.
//
//   parity: a ~1,000-token synthetic prompt whose decode crosses the 1024-row sliding ring.
//           A control generates the greedy continuation. Then, per mode, prefillKVOnly runs the
//           same token chunks; it fails in the second chunk, then (resumed from there) in the
//           last chunk, and each time must leave the sequence at that chunk's start, unpoisoned.
//           Resuming from the last chunk's start completes the prompt. Decode steps on both
//           sides of the ring wrap then fail after a slot write and are retried; every step's
//           greedy token must match the control. Finally both modes generate and must equal it.
//   audit:  one rollback mode per process (--rollback full|delta, --run-index i). After a fresh
//           load it runs three workloads: a short interactive prompt, a ~900-token prefill, and a
//           1,000-token prompt whose decode crosses the 1,024-row window. Each runs once cold and
//           AUDIT_WARM more times; the first workload (rotated by run index) is the first request
//           after load. Pair full and delta processes with tools/summarize-inkling-rollback-audit.js.
//   timing: alternating full/delta pairs of one warm 256-token request on the Dec 2 prompt.
//           The verdict uses completed-request time, TTFT and decode token intervals.
//           snapshotHostMs is host time to set up rollback state: full mode includes its GPU
//           waits, delta mode stops at submission, so it is not a GPU copy-time comparison.
//
// Options: --device-budget-gib N caps this process's Doppler GPU allocations: an allocation past
// N GiB throws instead of growing into memory a shared host's other GPU tenants need. Set it;
// the polling guards below cannot preempt a synchronous allocation burst.
// --prefill-chunk N (required) prefills in chunks of N tokens (runtime.inference.session.prefillTokenChunkSize),
// for prefillKVOnly as for generate; the receipt records the chunk spans that actually ran.
// --guard-gtt-gib N --guard-ram-gib N exit if free GTT (Linux amdgpu) or MemAvailable drops below N,
// checked every 100 ms and also synchronously after every loop-slot KV write of a prefill (and of
// every parity step), so a long allocation burst is checked between slots, not only between timer ticks.
// The device budget counts live WebGPU buffers only, not driver allocations or destroyed buffers
// the driver has yet to reclaim; run under an external watchdog as well.
// --watch-gpu-pid P records P's cumulative DRM engine time around each request; a request
// during which P used the GPU is marked `overlap` and its pair is excluded from the verdict.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { appendFileSync, closeSync, openSync, readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { snapshotRuntimeConfig } from '../src/config/runtime.js';
import { mergeRuntimeValues } from '../src/config/runtime-merge.js';
import { createDopplerConfig } from '../src/config/schema/index.js';
import { parseManifest } from '../src/formats/rdrr/parsing.js';
import { getKernelCapabilities, initDevice } from '../src/gpu/device.js';
import { createPipeline } from '../src/inference/pipelines/text.js';
import { getBufferPool } from '../src/memory/buffer-pool.js';
import { getDeviceMemorySnapshot, setDeviceMemoryBudget } from '../src/memory/device-budget.js';
import { createNodeFileArtifactStorageContext } from '../src/storage/artifact-storage-context.js';
import { installNodeFileFetchShim } from '../src/tooling/node-file-fetch.js';
import { bootstrapNodeWebGPU, releaseNodeWebGPU } from '../src/tooling/node-webgpu.js';

import { decodeQueryCapacity } from './inkling-decode-profile.js';
import { readHoldout } from './inkling-holdout.js';
import { experimentModes, runInklingExperiment, validateExperimentFlags } from './inkling-verification-benchmark.js';

const MODES = ['full', 'delta'];
const TIMING_TOKENS = 256;
const TIMING_PAIRS = 6;
const TIMING_PROMPT = 'The capital of France is';
const PARITY_DECODE_STEPS = 64;
const PARITY_PROMPT_TARGET = 1000;
const AUDIT_WARM = 2;
const AUDIT_SHORT_PROMPT = 'Write a short note to a friend about the weather this weekend.';
const AUDIT_LONG_PROMPT_TOKENS = 900;
const AUDIT_LONG_PARAGRAPH = 'The river town kept a ledger of every boat that passed the lock: the cargo, the crew, '
  + 'the hour, and the height of the water. Over the years the ledger grew into a record of floods and droughts, '
  + 'of trades that rose and faded, and of families who worked the same barges for generations. ';
const usage = 'Usage: node tools/bench-inkling-rollback.js <parity|timing|audit|verify-correctness|verify-acceptance|verify-timing|prefill-only|decode-profile|kernel-profile|execution-receipt|holdout|boat-lookup|chunk-oracle|chunk-parity> <model-directory> <manifest-sha256> <new-receipt.jsonl>'
  + ' [--device-budget-gib N] [--prefill-chunk N] [--guard-gtt-gib N] [--guard-ram-gib N] [--watch-gpu-pid P]'
  + ' [--rollback full|delta --run-index N (audit)] [--corpus boat900|boat1000|numbers1000] [--reference ORACLE.jsonl] [--suite CASES.json --suite-sha256 SHA256]';

function parseFlags(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i += 2) {
    const [key, value] = [argv[i], argv[i + 1]];
    assert(['--device-budget-gib', '--prefill-chunk', '--guard-gtt-gib', '--guard-ram-gib', '--watch-gpu-pid',
      '--rollback', '--run-index', '--corpus', '--reference', '--suite', '--suite-sha256'].includes(key) && value !== undefined, usage);
    if (['--corpus', '--reference', '--suite', '--suite-sha256'].includes(key)) {
      assert(!Object.hasOwn(flags, key.slice(2)), 'Duplicate experiment flag');
      flags[key.slice(2)] = value;
      continue;
    }
    if (key === '--rollback') {
      assert(MODES.includes(value), usage);
      flags.rollback = value;
      continue;
    }
    flags[key.slice(2)] = Number(value);
    assert(Number.isFinite(flags[key.slice(2)]), usage);
  }
  return flags;
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  const index = (sorted.length - 1) * fraction;
  const lower = Math.floor(index);
  return sorted[lower] + (sorted[Math.ceil(index)] - sorted[lower]) * (index - lower);
}

function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i += 1) if (values[i] > values[best]) best = i;
  return best;
}

// The first `target` tokens of "1, 2, 3, ...": a deterministic long prompt.
function numberPromptIds(tokenizer, target) {
  let text = '';
  let ids = [];
  for (let n = 1; ids.length < target; n += 1) {
    text += `${n}, `;
    if (n % 50 === 0) ids = tokenizer.encode(text);
  }
  return ids.slice(0, target);
}

function boatPromptIds(tokenizer, count) {
  let text = '';
  while (tokenizer.encode(text).length < count) text += AUDIT_LONG_PARAGRAPH;
  return tokenizer.encode(text).slice(0, count);
}

function hashJson(value) {
  return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}

function gttPath() {
  for (const card of readdirSync('/sys/class/drm').filter((name) => /^card\d+$/.test(name))) {
    const base = `/sys/class/drm/${card}/device/mem_info_gtt_`;
    try {
      if (Number(readFileSync(`${base}total`, 'utf8')) > 0) return base;
    } catch { /* not an amdgpu card */ }
  }
  return null;
}

function hostMemory(gttBase) {
  const meminfo = readFileSync('/proc/meminfo', 'utf8');
  const ramAvailable = Number(/MemAvailable:\s+(\d+)/.exec(meminfo)[1]) * 1024;
  const gttFree = gttBase
    ? Number(readFileSync(`${gttBase}total`, 'utf8')) - Number(readFileSync(`${gttBase}used`, 'utf8'))
    : null;
  return { ramAvailable, gttFree };
}

// Count each DRM client once, including processes that hold duplicate file descriptors.
function engineNs(pid) {
  const clients = new Map();
  for (const fd of readdirSync(`/proc/${pid}/fdinfo`)) {
    let text;
    try { text = readFileSync(`/proc/${pid}/fdinfo/${fd}`, 'utf8'); } catch { continue; }
    const client = /^drm-client-id:\s*(\d+)/m.exec(text)?.[1];
    const matches = [...text.matchAll(/^drm-engine-[\w-]+:\s+(\d+) ns/gm)];
    if (client && matches.length) {
      const total = matches.reduce((sum, match) => sum + BigInt(match[1]), 0n);
      clients.set(client, total);
    }
  }
  assert(clients.size, 'Watched process has no readable DRM engine counters');
  return [...clients.values()].reduce((sum, value) => sum + value, 0n);
}

async function main() {
  const [mode, directory, expectedManifestHash, receiptPath, ...rest] = process.argv.slice(2);
  assert(['parity', 'timing', 'audit', ...experimentModes].includes(mode) && directory && /^[a-f0-9]{64}$/.test(expectedManifestHash ?? '')
    && receiptPath, usage);
  const flags = parseFlags(rest);
  assert(mode !== 'audit' || (flags.rollback && Number.isInteger(flags['run-index']) && flags['run-index'] >= 0),
    `audit needs --rollback full|delta and --run-index N. ${usage}`);
  if (experimentModes.includes(mode)) validateExperimentFlags(mode, flags);
  if (flags.corpus || flags.reference) assert(['chunk-oracle', 'chunk-parity'].includes(mode), 'Corpus/reference flags are for chunk comparison');
  assert.equal(Boolean(flags.suite || flags['suite-sha256']), mode === 'holdout', 'Only holdout takes sealed case inputs');
  const cases = mode === 'holdout' ? readHoldout(flags.suite, flags['suite-sha256']) : null;
  const modelDir = resolve(directory);
  const raw = readFileSync(resolve(modelDir, 'manifest.json'), 'utf8');
  const manifestHash = createHash('sha256').update(raw).digest('hex');
  assert.equal(manifestHash, expectedManifestHash, 'Manifest SHA-256 must match the pinned input');
  const manifest = parseManifest(raw);
  assert.equal(manifest.modelId, 'inkling-2-mini-text-bf16-af32', 'Expected full Inkling 2 Mini');
  closeSync(openSync(receiptPath, 'wx', 0o600));
  const record = (row) => appendFileSync(receiptPath, JSON.stringify({ at: new Date().toISOString(), ...row }) + '\n');

  const gttBase = process.platform === 'linux' ? gttPath() : null;
  const guardGtt = (flags['guard-gtt-gib'] ?? 0) * 1024 ** 3;
  const guardRam = (flags['guard-ram-gib'] ?? 0) * 1024 ** 3;
  let checkHost = () => {};
  if (guardGtt || guardRam) {
    assert(process.platform === 'linux', 'Memory guards read Linux /proc and amdgpu sysfs');
    assert(!guardGtt || gttBase, 'No amdgpu GTT counters found for --guard-gtt-gib');
    const check = checkHost = () => {
      const { ramAvailable, gttFree } = hostMemory(gttBase);
      if ((guardGtt && gttFree < guardGtt) || (guardRam && ramAvailable < guardRam)) {
        appendFileSync(receiptPath, JSON.stringify({ type: 'guard-exit', at: new Date().toISOString(), gttFree, ramAvailable }) + '\n');
        console.error(`[guard] exiting: gttFree=${gttFree} ramAvailable=${ramAvailable}`);
        process.exit(3);
      }
    };
    check();
    setInterval(check, 100).unref();
  }
  const watchPid = flags['watch-gpu-pid'] ?? null;
  if (watchPid !== null) engineNs(watchPid);

  installNodeFileFetchShim();
  const provider = await bootstrapNodeWebGPU();
  assert(provider.ok, 'Node WebGPU provider is unavailable');
  const device = await initDevice();
  const caps = getKernelCapabilities();
  assert(device && caps?.hasF16, 'Inkling requires an f16-capable WebGPU device');
  const budgetBytes = flags['device-budget-gib'] ? Math.floor(flags['device-budget-gib'] * 1024 ** 3) : null;
  if (budgetBytes) setDeviceMemoryBudget(device, budgetBytes);
  const prefillChunk = flags['prefill-chunk'] ?? null;
  assert(Number.isInteger(prefillChunk) && prefillChunk > 0, `--prefill-chunk is required. ${usage}`);
  const commit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: import.meta.dirname, encoding: 'utf8' }).trim();
  const dirty = execFileSync('git', ['status', '--porcelain', '--untracked-files=no'], { cwd: import.meta.dirname, encoding: 'utf8' }).trim();
  record({ type: 'setup', mode, manifestHash, modelId: manifest.modelId, commit, dirty: dirty.length > 0,
    adapter: { vendor: device.adapterInfo?.vendor ?? null, architecture: device.adapterInfo?.architecture ?? null,
      device: device.adapterInfo?.device ?? null, description: device.adapterInfo?.description ?? null,
      provider: provider.provider },
    node: process.version, deviceBudgetBytes: budgetBytes, prefillChunk,
    guards: { gttGiB: flags['guard-gtt-gib'] ?? null, ramGiB: flags['guard-ram-gib'] ?? null },
    watchPid, processId: process.pid, rollback: flags.rollback ?? null, runIndex: flags['run-index'] ?? null,
    host: gttBase ? hostMemory(gttBase) : null });
  assert(!dirty, 'Tracked files differ from the recorded commit');
  const pool = getBufferPool(device);
  const memory = (includeLabels = false) => {
    const snapshot = getDeviceMemorySnapshot(device);
    return { deviceLiveBytes: snapshot?.liveBytes ?? null, devicePeakBytes: snapshot?.peakBytes ?? null,
      deviceLiveBuffers: snapshot ? snapshot.labels.reduce((sum, label) => sum + label.count, 0) : null,
      deviceLifetimeAllocations: snapshot?.allocations ?? null, deviceRejectedAllocations: snapshot?.rejected ?? null,
      ...(includeLabels ? { deviceLiveByLabel: snapshot?.labels ?? null } : {}), host: gttBase ? hostMemory(gttBase) : null };
  };

  const executionReceipt = mode === 'execution-receipt'
    ? (await import('./inkling-execution-receipt.js')).prepareExecutionReceipt(device, receiptPath) : null;
  const loadStart = performance.now();
  const pipeline = await createPipeline(manifest, {
    gpu: { device },
    runtimeConfig: createDopplerConfig({ runtime: { inference: {
      generation: { disableMultiTokenDecode: true },
      session: { prefillTokenChunkSize: prefillChunk },
    } } }).runtime,
    storage: createNodeFileArtifactStorageContext(modelDir, manifest, { verifyHashes: true }),
  }).catch(error => { executionReceipt?.gpu.close(); throw error; });
  const loadedRuntime = pipeline.runtimeConfig;
  record({ type: 'load', durationMs: performance.now() - loadStart, memory: memory() });
  const setMode = (rollback) => {
    pipeline.runtimeConfig = snapshotRuntimeConfig(mergeRuntimeValues(loadedRuntime, {
      inference: { session: { decodeLoop: { rollback } } },
    }));
  };
  const suppressTokenIds = [...new Set([
    ...(pipeline.modelConfig.stopTokenIds ?? []), pipeline.tokenizer.getSpecialTokens?.()?.eos,
  ].filter(Number.isInteger))];
  // Every request carries the slot-write hook: it runs the host memory guard during a prefill
  // (and, in parity, every step), then any injected failure.
  const guarded = (inject = null) => (step, span) => {
    if (span.numTokens > 1 || mode === 'parity' || mode === 'verify-correctness' || mode === 'verify-acceptance') checkHost();
    return inject?.(step, span);
  };
  const greedy = { useChatTemplate: false, temperature: 0, topK: 1, topP: 1, seed: 0, suppressTokenIds,
    _onAfterLoopSlotKVWrite: guarded() };
  // prefillKVOnly returns a GPU copy of the KV cache; release it so copies never accumulate.
  const prefillKV = async (ids, inject = null) => {
    const snapshot = await pipeline.prefillKVOnly('', { inputIds: ids, useChatTemplate: false,
      _onAfterLoopSlotKVWrite: guarded(inject) });
    snapshot.cache.destroy();
  };
  // One measured greedy request from an empty sequence; `input` is { prompt } or { inputIds }.
  const measure = async (rollback, input, maxTokens, repetitionPenalty) => {
    setMode(rollback);
    pipeline.reset();
    const watchBefore = watchPid === null ? null : engineNs(watchPid);
    const arrivals = [];
    const start = performance.now();
    const { tokenIds, inputTokenIds, stats } = await pipeline.generateTokenIds(input.prompt ?? '', {
      ...greedy, ...(input.inputIds ? { inputIds: input.inputIds } : {}), maxTokens, repetitionPenalty,
      onToken: () => arrivals.push(performance.now()),
    });
    const totalMs = performance.now() - start;
    const watchNs = watchPid === null ? null : Number(engineNs(watchPid) - watchBefore);
    const intervals = arrivals.slice(1).map((time, i) => time - arrivals[i]);
    const row = { rollback, totalMs, ttftMs: arrivals[0] - start,
      prefillMs: stats.prefillTimeMs, decodeMs: stats.decodeTimeMs,
      decodeIntervalP50Ms: percentile(intervals, 0.5), decodeIntervalP95Ms: percentile(intervals, 0.95),
      snapshotBytes: stats.loopSnapshotBytes, snapshotHostMs: stats.loopSnapshotMs, snapshotCount: stats.loopSnapshotCount,
      rollbackMode: stats.loopRollbackMode, watchGpuNs: watchNs, overlap: watchNs !== null && watchNs > 0,
      promptTokens: inputTokenIds.length, outputTokens: tokenIds.length, tokensSha256: hashJson(tokenIds), memory: memory() };
    assert.equal(tokenIds.length, maxTokens, 'Request did not reach the frozen token count');
    assert.equal(row.rollbackMode, rollback, 'Request ran a different rollback mode than requested');
    return { row, tokenIds, inputTokenIds };
  };

  try {
    assert(pipeline.loopSession, 'Loaded checkpoint did not activate its fixed-loop session');
    if (experimentModes.includes(mode)) {
      const ids = numberPromptIds(pipeline.tokenizer, 1023);
      const needsBoatPrompts = ['boat-lookup', 'chunk-oracle', 'chunk-parity'].includes(mode);
      const boats = needsBoatPrompts ? [900, 1000].map(tokens => boatPromptIds(pipeline.tokenizer, tokens)) : [];
      await runInklingExperiment({ mode, runIndex: flags['run-index'], prefillChunk, pipeline, pool, device,
        setMode, greedy, memory, checkHost, guarded, prefillKV, record, hashJson,
        executionReceipt, manifestRaw: raw, cases, suiteSha256: flags['suite-sha256'], boats, corpus: flags.corpus, reference: flags.reference, receiptPath, commit, manifestHash,
        timestampQueries: device.features.has('timestamp-query'),
        queryCapacity: mode === 'decode-profile' ? decodeQueryCapacity(device) : null,
        watch: () => engineNs(watchPid), shortIds: pipeline.tokenizer.encode(AUDIT_SHORT_PROMPT),
        longIds: ids.slice(0, 1000), wrapIds: ids });
    } else if (mode === 'parity') {
      const promptIds = numberPromptIds(pipeline.tokenizer, PARITY_PROMPT_TARGET);
      const window = pipeline.modelConfig.slidingWindow;
      assert(PARITY_PROMPT_TARGET < window && PARITY_PROMPT_TARGET + PARITY_DECODE_STEPS > window,
        'Parity decode must cross the sliding window');
      record({ type: 'parity-prompt', tokens: promptIds.length, sha256: hashJson(promptIds), window });

      setMode('full');
      pipeline.reset();
      const control = await pipeline.generateTokenIds('', { ...greedy, inputIds: promptIds, maxTokens: PARITY_DECODE_STEPS, repetitionPenalty: 1 });
      assert.equal(control.tokenIds.length, PARITY_DECODE_STEPS);
      record({ type: 'parity-control', tokenIds: control.tokenIds, sha256: hashJson(control.tokenIds), memory: memory() });

      const wrapStep = window - PARITY_PROMPT_TARGET - 1;
      const failSteps = [0, wrapStep - 1, wrapStep, wrapStep + 1, PARITY_DECODE_STEPS - 2];
      for (const rollback of MODES) {
        setMode(rollback);
        pipeline.reset();
        // Chunked prefill fails after the final slot write of the second chunk, then (resumed at
        // that chunk) of the last chunk. Each failure must leave the sequence at its chunk's start.
        const lastSlot = pipeline.modelConfig.executionSchedule.stateSlotCount - 1;
        const state = pipeline.generator._state;
        const spans = [];
        const prefillFailures = [];
        const failChunk = async (offset, isTarget) => {
          let failedAt = null;
          await assert.rejects(prefillKV(promptIds.slice(offset), (step, span) => {
            if (step.stateSlotId === 0) spans.push([span.startPos, span.numTokens]);
            if (step.stateSlotId === lastSlot && isTarget(span)) {
              failedAt = span.startPos;
              throw new Error('injected prefill failure');
            }
          }), /injected prefill failure/);
          assert(failedAt !== null, `${rollback}: injected prefill failure did not fire`);
          assert.equal(state.currentSeqLen, failedAt, `${rollback}: failed chunk did not restore its start`);
          assert.equal(state.kvCache.currentSeqLen, failedAt, `${rollback}: KV cache did not restore the chunk start`);
          assert(state.loopSession.slotSeqLens.every((n) => n === failedAt), `${rollback}: slot lengths differ from the chunk start`);
          assert.equal(state.loopSequenceCorrupted, false, `${rollback}: failed chunk poisoned the sequence`);
          prefillFailures.push({ chunkStart: failedAt, memory: memory() });
          return failedAt;
        };
        const secondStart = await failChunk(0, (span) => span.startPos > 0);
        assert.equal(secondStart, spans[1][0]);
        const lastStart = await failChunk(secondStart, (span) => span.startPos + span.numTokens === promptIds.length);
        assert(lastStart > secondStart, `${rollback}: prompt ran fewer than three chunks; lower --prefill-chunk`);
        await prefillKV(promptIds.slice(lastStart), (step, span) => {
          if (step.stateSlotId === 0) spans.push([span.startPos, span.numTokens]);
        });
        assert.equal(state.currentSeqLen, promptIds.length);
        // Committed chunks tile the prompt; each failed chunk was re-run from its own start.
        const committed = spans.filter(([start], i) => !spans.slice(i + 1).some(([later]) => later === start));
        assert.deepEqual(committed.map(([start]) => start), committed.map((_, i) => committed.slice(0, i).reduce((sum, [, n]) => sum + n, 0)));
        assert(committed.every(([, n]) => n <= prefillChunk), `${rollback}: a chunk exceeded --prefill-chunk`);
        record({ type: 'parity-prefill', rollback, spans, prefillFailures, pass: true });
        // Teacher-forced decode: step k feeds control token k and must predict control token k + 1.
        const ids = [...promptIds, control.tokenIds[0]];
        const failures = [];
        for (let k = 0; k < PARITY_DECODE_STEPS - 1; k += 1) {
          if (failSteps.includes(k)) {
            const position = pipeline.generator._state.currentSeqLen;
            await assert.rejects(pipeline.decodeStepLogits(ids, { _onAfterLoopSlotKVWrite: guarded((step) => {
              if (step.stateSlotId === 20) throw new Error('injected decode failure');
            }) }), /injected decode failure/);
            assert.equal(pipeline.generator._state.currentSeqLen, position, `${rollback}: decode failure moved the sequence`);
            failures.push({ step: k, position, ringRow: position % window });
          }
          const { logits } = await pipeline.decodeStepLogits(ids, { _onAfterLoopSlotKVWrite: guarded() });
          const token = argmax(logits);
          assert.equal(token, control.tokenIds[k + 1], `${rollback}: step ${k} predicted ${token}, control ${control.tokenIds[k + 1]}`);
          ids.push(token);
        }
        const stats = pipeline.generator._state.stats;
        record({ type: 'parity-rollback', rollback, failures, steps: PARITY_DECODE_STEPS - 1, pass: true,
          rollbackCount: stats.loopRollbackCount ?? null, restoreMs: stats.loopRollbackRestoreMs ?? null });

        pipeline.reset();
        const generated = await pipeline.generateTokenIds('', { ...greedy, inputIds: promptIds, maxTokens: PARITY_DECODE_STEPS, repetitionPenalty: 1 });
        assert.deepEqual(generated.tokenIds, control.tokenIds, `${rollback}: generated tokens differ from control`);
        record({ type: 'parity-generate', rollback, sha256: hashJson(generated.tokenIds), pass: true,
          snapshotBytes: generated.stats.loopSnapshotBytes, snapshotHostMs: generated.stats.loopSnapshotMs,
          snapshotCount: generated.stats.loopSnapshotCount, memory: memory() });
      }
      record({ type: 'parity-verdict', pass: true });
    } else if (mode === 'audit') {
      const window = pipeline.modelConfig.slidingWindow;
      const workloads = [
        { id: 'short-interactive', input: { prompt: AUDIT_SHORT_PROMPT }, maxTokens: 64 },
        { id: 'long-prefill', input: { inputIds: boatPromptIds(pipeline.tokenizer, AUDIT_LONG_PROMPT_TOKENS) }, maxTokens: 16 },
        { id: 'window-crossing', input: { inputIds: numberPromptIds(pipeline.tokenizer, PARITY_PROMPT_TARGET) }, maxTokens: 96 },
      ];
      assert(PARITY_PROMPT_TARGET < window && PARITY_PROMPT_TARGET + 96 > window, 'window-crossing must cross the window');
      const runIndex = flags['run-index'];
      const shift = runIndex % workloads.length;
      const order = [...workloads.slice(shift), ...workloads.slice(0, shift)];
      for (const [position, workload] of order.entries()) {
        for (let rep = 0; rep <= AUDIT_WARM; rep += 1) {
          const phase = rep > 0 ? 'warm' : position === 0 ? 'first-after-load' : 'first-of-workload';
          const { row, inputTokenIds } = await measure(flags.rollback, workload.input, workload.maxTokens, 1);
          record({ type: 'audit-request', runIndex, workload: workload.id, position, rep, phase,
            inputSha256: hashJson(inputTokenIds), ...row });
        }
      }
      record({ type: 'audit-process', runIndex, rollback: flags.rollback, order: order.map((w) => w.id), memory: memory() });
    } else {
      const request = async (rollback, phase, index) => {
        const { row, tokenIds, inputTokenIds } = await measure(rollback, { prompt: TIMING_PROMPT }, TIMING_TOKENS, 1.1);
        record({ type: phase, index, ...row, inputTokenIds });
        return { ...row, tokenIds };
      };
      await request('full', 'warmup', 0);
      await request('delta', 'warmup', 0);
      const pairs = [];
      for (let pair = 0; pair < TIMING_PAIRS; pair += 1) {
        const order = pair % 2 === 0 ? MODES : [...MODES].reverse();
        const rows = {};
        for (const rollback of order) rows[rollback] = await request(rollback, 'timing', pair);
        assert.deepEqual(rows.delta.tokenIds, rows.full.tokenIds, 'Pair generated tokens differ');
        pairs.push({ full: rows.full, delta: rows.delta, excluded: rows.full.overlap || rows.delta.overlap });
      }
      const quiet = pairs.filter((pair) => !pair.excluded);
      const summary = { type: 'timing-summary', pairs: pairs.length, quietPairs: quiet.length,
        excludedPairs: pairs.length - quiet.length };
      if (quiet.length >= 3) {
        const med = (rows, key) => percentile(rows.map((row) => row[key]), 0.5);
        const full = quiet.map((pair) => pair.full);
        const delta = quiet.map((pair) => pair.delta);
        Object.assign(summary, {
          medianTotalMs: { full: med(full, 'totalMs'), delta: med(delta, 'totalMs') },
          medianDecodeP50Ms: { full: med(full, 'decodeIntervalP50Ms'), delta: med(delta, 'decodeIntervalP50Ms') },
          medianTtftMs: { full: med(full, 'ttftMs'), delta: med(delta, 'ttftMs') },
          snapshotBytesPerStep: { full: full[0].snapshotBytes / full[0].snapshotCount, delta: delta[0].snapshotBytes / delta[0].snapshotCount },
          deltaWins: quiet.filter((pair) => pair.delta.totalMs < pair.full.totalMs).length,
        });
        summary.medianTotalGain = 1 - summary.medianTotalMs.delta / summary.medianTotalMs.full;
      } else {
        summary.conclusive = false;
      }
      record(summary);
    }
  } catch (error) {
    record({ type: 'experiment-error', mode, message: error.message });
    throw error;
  } finally {
    executionReceipt?.gpu.close();
    await pipeline.unload();
    pool.clearPool();
    await pool.settleDeferredDestruction();
    record({ type: 'teardown', memory: memory(true) });
  }
}

main().finally(releaseNodeWebGPU).catch((error) => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => {
  // See bench-inkling-decode-reuse.js: leave explicitly once the receipt is written.
  setImmediate(() => process.exit(process.exitCode ?? 0));
});
