import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

const prevGPUBufferUsage = globalThis.GPUBufferUsage;
const prevGPUMapMode = globalThis.GPUMapMode;
globalThis.GPUBufferUsage = prevGPUBufferUsage ?? { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 };
globalThis.GPUMapMode = prevGPUMapMode ?? { READ: 1 };

const { setDevice } = await import('../../src/gpu/device.js');
const { KVCache } = await import('../../src/inference/kv-cache/base.js');
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');

const execTarget = new URL('../../src/inference/pipelines/text/partitions/partition-execution.js', import.meta.url).href;
const attemptTarget = new URL('../../src/inference/pipelines/text/partitions/partition-attempt.js', import.meta.url).href;

let probe;
const directBuffers = [];
const device = {
  features: new Set(['shader-f16']),
  limits: { maxStorageBufferBindingSize: 1e7, maxBufferSize: 1e7 },
  queue: {
    submit(commands) { for (const command of commands) for (const copy of command) copy(); },
    writeBuffer(buffer, offset, data) {
      const src = ArrayBuffer.isView(data)
        ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
        : new Uint8Array(data);
      buffer.bytes.set(src, offset);
    },
    async onSubmittedWorkDone() {},
  },
  createBuffer({ size, usage, label }) {
    const buffer = {
      size,
      usage,
      label: label ?? 'direct',
      bytes: new Uint8Array(size),
      __dopplerFakeGPUBuffer: true,
      destroyed: false,
      destroy() { this.destroyed = true; },
    };
    directBuffers.push(buffer);
    return buffer;
  },
  createBindGroup(descriptor) {
    probe.bindGroupsCreated++;
    return { descriptor };
  },
  createCommandEncoder() {
    const commands = [];
    return {
      copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
        commands.push(() => dst.bytes.set(src.bytes.subarray(srcOffset, srcOffset + size), dstOffset));
      },
      finish: () => commands,
    };
  },
};
setDevice(device, { platformConfig: null });

const dummyLayout = { label: 'dummy-layout' };

globalThis.partitionDecodeWorkspaceProbe = {
  acquire(size, _usage, label) {
    const buffer = { size, label: label ?? 'pool', bytes: new Uint8Array(size), __dopplerFakeGPUBuffer: true };
    probe.poolLive.add(buffer);
    probe.poolAcquired.push(label ?? 'pool');
    return buffer;
  },
  createStagingBuffer(size) {
    const buffer = {
      size,
      label: 'staging_read',
      bytes: new Uint8Array(size),
      __dopplerFakeGPUBuffer: true,
      mapped: false,
      async mapAsync(_mode, _offset = 0, _len = size) {
        if (probe.fail === 'map') throw new Error('map failed');
        if (probe.fail === 'abort-after-submit') probe.controller.abort();
        this.mapped = true;
      },
      getMappedRange(offset = 0, len = size) {
        return this.bytes.buffer.slice(offset, offset + len);
      },
      unmap() {
        assert.equal(this.mapped, true, 'unmap called only when mapped');
        this.mapped = false;
      },
    };
    probe.poolLive.add(buffer);
    probe.poolAcquired.push('staging_read');
    return buffer;
  },
  release(buffer) {
    assert(probe.poolLive.delete(buffer), `pool buffer released once (got ${buffer?.label})`);
    probe.poolReleased.push(buffer);
  },
  discard(buffer) {
    assert(probe.poolLive.delete(buffer), `pool buffer discarded once (got ${buffer?.label})`);
    probe.poolDiscarded.push(buffer);
  },
  createCache(config) {
    return new KVCache({
      numLayers: 3, numHeads: 1, headDim: 4, maxSeqLen: config.session.kvcache.maxSeqLen,
      pageSize: 2, kvDtype: 'f32', layout: 'paged', useGPU: true,
    });
  },
  recorder() {
    const owned = new Set();
    let deferredOwned = null;
    let submitted = false;
    const rec = {
      device,
      decodeWorkspace: null,
      trackTemporaryBuffer(buffer) {
        assert(!submitted, 'cannot track temporary buffer after submit');
        assert(!probe.activeDecodeBuffers?.ownsBuffer(buffer), `decodeBuffers-owned buffer must never be tracked as temporary (${buffer?.label})`);
        assert(!rec.decodeWorkspace?.ownsBuffer(buffer), `workspace-owned buffer must never be tracked as temporary (${buffer?.label})`);
        owned.add(buffer);
      },
      getStats: () => ({ submitted, dispatches: [] }),
      getEncoder: () => ({
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          if (probe.fail === 'copy') throw new Error('copy failed');
          dst.bytes.set(src.bytes.subarray(srcOffset, srcOffset + size), dstOffset);
        },
      }),
      submit(options = {}) {
        submitted = true;
        probe.submits++;
        const cleanup = options.cleanup ?? 'queue';
        if (probe.fail === 'submit') {
          for (const buffer of owned) globalThis.partitionDecodeWorkspaceProbe.discard(buffer);
          owned.clear();
          throw new Error('submit failed');
        }
        if (cleanup === 'deferred') {
          deferredOwned = [...owned];
          owned.clear();
          return;
        }
        for (const buffer of owned) globalThis.partitionDecodeWorkspaceProbe.release(buffer);
        owned.clear();
      },
      async completeDeferredCleanup(options = {}) {
        const discardPooled = options.discardPooled === true;
        if (deferredOwned) {
          const list = deferredOwned;
          deferredOwned = null;
          for (const buffer of list) {
            if (discardPooled) globalThis.partitionDecodeWorkspaceProbe.discard(buffer);
            else globalThis.partitionDecodeWorkspaceProbe.release(buffer);
          }
        }
      },
      async submitAndWait() {
        submitted = true;
        probe.submits++;
        for (const buffer of owned) globalThis.partitionDecodeWorkspaceProbe.release(buffer);
        owned.clear();
        if (probe.fail === 'submit') throw new Error('submit failed');
        if (probe.fail === 'abort-after-submit') probe.controller.abort();
      },
      resolveProfileTimings: async () => null,
      async abort() {
        for (const buffer of owned) globalThis.partitionDecodeWorkspaceProbe.release(buffer);
        owned.clear();
      },
    };
    probe.recorders.push(rec);
    return rec;
  },
  layer(layer, previous, _tokens, _prefill, context) {
    probe.layerContexts.push({
      layer,
      hasDecodeBuffers: Boolean(context.decodeBuffers),
      hasWorkspace: Boolean(context.recorder?.decodeWorkspace),
      inputBuffer: previous,
    });
    if (probe.fail === 'layer' && layer === 1) throw new Error('layer failed');
    const inFloats = new Float32Array(previous.bytes.buffer, 0, 4);
    let out;
    if (probe.useWorkspaceOutput && context.recorder?.decodeWorkspace) {
      out = context.recorder.decodeWorkspace.getBuffer(`layer_out_${layer}`, 16);
    } else if (context.decodeBuffers) {
      out = context.decodeBuffers.getOutputHiddenBuffer();
      assert.notEqual(out, previous, 'ping-pong output must differ from input');
    } else {
      out = globalThis.partitionDecodeWorkspaceProbe.acquire(previous.size, undefined, `layer_${layer}_out`);
      context.recorder?.trackTemporaryBuffer(out);
    }
    if (context.recorder?.decodeWorkspace) {
      context.recorder.decodeWorkspace.getBindGroupForOutputs(`layer_${layer}`, [out], {
        layout: dummyLayout,
        entries: [
          { binding: 0, resource: { buffer: previous, offset: 0, size: 16 } },
          { binding: 1, resource: { buffer: out, offset: 0, size: 16 } },
        ],
      });
    }
    const outFloats = new Float32Array(out.bytes.buffer, 0, 4);
    for (let i = 0; i < 4; i++) outFloats[i] = inFloats[i] + (layer + 1);
    return out;
  },
  async recordLogitsGPU(_recorder, hidden) {
    probe.recordedLogitsInputs.push(hidden);
    const out = globalThis.partitionDecodeWorkspaceProbe.acquire(16, undefined, 'recorded_logits');
    out.bytes.set(hidden.bytes.subarray(0, 16));
    return { logitsBuffer: out, vocabSize: 4, logitsDtype: 'f32' };
  },
  async computeLogits(output) {
    const out = globalThis.partitionDecodeWorkspaceProbe.acquire(16, undefined, 'computed_logits');
    out.bytes.set(output.bytes.subarray(0, 16));
    return { logitsBuffer: out, vocabSize: 4, logitsDtype: 'f32' };
  },
  readBuffer: async (buffer, size) => buffer.bytes.slice(0, size).buffer,
  resolvePartition() {
    return probe.partition;
  },
};

const execMods = {
  '../../../../gpu/command-recorder.js': 'export const createCommandRecorder = () => partitionDecodeWorkspaceProbe.recorder();',
  '../../../../memory/buffer-pool.js': `export const acquireBuffer = (...a) => partitionDecodeWorkspaceProbe.acquire(...a);
    export const createStagingBuffer = s => partitionDecodeWorkspaceProbe.createStagingBuffer(s);
    export const releaseBuffer = b => partitionDecodeWorkspaceProbe.release(b);
    export const discardBuffer = b => partitionDecodeWorkspaceProbe.discard(b);
    export const uploadData = (b, src) => b.bytes.set(ArrayBuffer.isView(src) ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength) : new Uint8Array(src));
    export const readBuffer = (...a) => partitionDecodeWorkspaceProbe.readBuffer(...a);`,
  '../execution/layer.js': 'export const processLayer = (...a) => partitionDecodeWorkspaceProbe.layer(...a);',
  '../execution/layer-partition-contract.js': `export { validateActivationTensorShape, getPartitionActivationContract } from '${new URL('../../src/inference/pipelines/text/execution/layer-partition-contract.js', import.meta.url).href}';
    export const resolveLayerPartition = () => partitionDecodeWorkspaceProbe.resolvePartition();`,
  '../logits/gpu.js': 'export const recordLogitsGPU = (...a) => partitionDecodeWorkspaceProbe.recordLogitsGPU(...a);',
  '../logits/index.js': 'export const computeLogits = (...a) => partitionDecodeWorkspaceProbe.computeLogits(...a);',
};

const attemptMods = {
  '../init.js': 'export const createKVCache = (_m, _g, _d, config) => partitionDecodeWorkspaceProbe.createCache(config);',
  '../execution/layer-partition-contract.js': 'export const resolveLayerPartition = () => partitionDecodeWorkspaceProbe.resolvePartition();',
};

const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (context.parentURL === execTarget && execMods[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(execMods[specifier])}`, shortCircuit: true };
    }
    if (context.parentURL === attemptTarget && attemptMods[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(attemptMods[specifier])}`, shortCircuit: true };
    }
    return next(specifier, context);
  },
});

try {
  const { executePartitionLayers } = await import(execTarget);
  const { createPartitionAttempt, clonePartitionAttempt } = await import(attemptTarget);

  const lmHeadWeight = createWeightBuffer(device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE, label: 'lm_head' }), 'f32', 'row', [4, 4], 'lm_head');
  const finalNormBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE, label: 'final_norm' });

  const makeOwner = (usePreparedDecodeWorkspace, extra = {}) => {
    const weights = new Map([['final_norm', finalNormBuf], ['lm_head', lmHeadWeight]]);
    return {
      useGPU: true,
      manifest: {},
      modelPartition: { index: 1, plan: { activationDtype: 'f32', hiddenSize: 4, vocabSize: 4 } },
      modelConfig: {
        hiddenSize: 4, intermediateSize: 8, vocabSize: 4, maxSeqLen: 16,
        useMoE: false, numKvSharedLayers: 0, hiddenSizePerLayerInput: null,
        decodeStrategy: 'incremental', causalAttention: true, normalizationType: 'rmsnorm',
        rmsNormEps: 1e-5, finalNormBiasTensor: null, finalLogitSoftcapping: null,
        logitInputScale: 1, logitOutputScale: 1,
      },
      weights,
      gpuContext: { device },
      executionPlanState: {
        primaryPlan: { activationDtype: 'f32', finitenessGuardEnabled: false, defaultDisableCommandBatching: false },
      },
      resolvedRuntimeSession: {
        runtime: { session: { intermediatePrecision: 'f32', usePreparedDecodeWorkspace } },
      },
      runtimeConfig: {
        shared: { debug: { profiler: { enabled: false }, probes: null } },
        inference: {
          compute: { activationDtype: 'f32' },
          largeWeights: { enabled: false },
          session: {
            usePostFfnNextInputRMSNormPairFusion: false,
            prefillChunkLayers: 4,
            prefillTokenChunkSize: null,
            usePreparedDecodeWorkspace,
            kvcache: { maxSeqLen: 16 },
          },
        },
      },
      ...extra,
    };
  };

  const resetProbe = (partition, extra = {}) => {
    probe = {
      partition,
      poolLive: new Set(),
      poolAcquired: [],
      poolReleased: [],
      poolDiscarded: [],
      recorders: [],
      layerContexts: [],
      recordedLogitsInputs: [],
      submits: 0,
      bindGroupsCreated: 0,
      activeDecodeBuffers: null,
      controller: new AbortController(),
      ...extra,
    };
  };

  // 1. Odd (3-layer) and even (2-layer) partitions, both carry (!hasLmHead) and logits (hasLmHead) exits,
  //    changed second input, cross-token cache hit delta, zero pool input alloc, and direct destroy on close.
  for (const [layerRange, expectedDelta] of [[[0, 1], 3], [[0, 2], 6]]) {
    for (const hasLmHead of [false, true]) {
      resetProbe({ layerRange, hasEmbedding: false, hasLmHead });
      const attempt = createPartitionAttempt(makeOwner(true), 16);
      attempt.state.currentSeqLen = 2;
      const beforeDirect = directBuffers.length;

      const in1 = new Float32Array([1, 2, 3, 4]);
      const r1 = await executePartitionLayers(attempt.state, { numTokens: 1, activationBytes: in1 }, probe.controller.signal);
      probe.activeDecodeBuffers = attempt.state.decodeBuffers;
      assert.ok(attempt.state.decodeBuffers?.hasBuffers(), 'decodeBuffers lazily allocated on decode');
      const ws = probe.recorders[0].decodeWorkspace;
      assert.ok(ws, 'PreparedDecodeWorkspace attached on eligible decode');
      const hitsAfterToken1 = ws.getStats().hits;
      assert.ok(!probe.poolAcquired.includes('resident_partition_input'), 'direct upload into decodeBuffers.hidden skips pool input alloc');

      const out1 = hasLmHead
        ? new Float32Array(r1.logits.logitsBuffer.bytes.buffer.slice(0, 16))
        : new Float32Array(r1.activationBytes);
      assert.deepEqual([...out1], [1 + expectedDelta, 2 + expectedDelta, 3 + expectedDelta, 4 + expectedDelta]);
      if (hasLmHead) globalThis.partitionDecodeWorkspaceProbe.release(r1.logits.logitsBuffer);
      assert.equal(probe.poolLive.size, 0);

      // Token 2 with changed input: verifies ping-pong reset, exact new output, and cross-token bind-group cache hits!
      attempt.state.currentSeqLen = 3;
      const in2 = new Float32Array([10, 20, 30, 40]);
      const r2 = await executePartitionLayers(attempt.state, { numTokens: 1, activationBytes: in2 }, probe.controller.signal);
      assert.equal(probe.recorders[1].decodeWorkspace, ws, 'same attempt reuses same PreparedDecodeWorkspace');
      const hitsAfterToken2 = ws.getStats().hits;
      assert.ok(hitsAfterToken2 > hitsAfterToken1, `cross-token hits must grow (${hitsAfterToken1} -> ${hitsAfterToken2})`);
      const out2 = hasLmHead
        ? new Float32Array(r2.logits.logitsBuffer.bytes.buffer.slice(0, 16))
        : new Float32Array(r2.activationBytes);
      assert.deepEqual([...out2], [10 + expectedDelta, 20 + expectedDelta, 30 + expectedDelta, 40 + expectedDelta]);
      if (hasLmHead) globalThis.partitionDecodeWorkspaceProbe.release(r2.logits.logitsBuffer);
      assert.equal(probe.poolLive.size, 0);

      // Subsequent prefill or immediate (!recordLayers) step on the SAME warmed attempt must NOT expose decodeBuffers or workspace!
      attempt.state.currentSeqLen = 0;
      const rPrefill = await executePartitionLayers(attempt.state, { numTokens: 1, activationBytes: in1 }, probe.controller.signal);
      if (hasLmHead) globalThis.partitionDecodeWorkspaceProbe.release(rPrefill.logits.logitsBuffer);
      const prefillLayerEntries = probe.layerContexts.slice(-(layerRange[1] - layerRange[0] + 1));
      assert.ok(prefillLayerEntries.every(e => !e.hasDecodeBuffers && !e.hasWorkspace), 'prefill never receives decodeBuffers or workspace');

      attempt.state.currentSeqLen = 4;
      attempt.state.executionPlanState.primaryPlan.defaultDisableCommandBatching = true;
      const rImm = await executePartitionLayers(attempt.state, { numTokens: 1, activationBytes: in1 }, probe.controller.signal);
      if (hasLmHead) globalThis.partitionDecodeWorkspaceProbe.release(rImm.logits.logitsBuffer);
      const immLayerEntries = probe.layerContexts.slice(-(layerRange[1] - layerRange[0] + 1));
      assert.ok(immLayerEntries.every(e => !e.hasDecodeBuffers && !e.hasWorkspace), 'immediate (!recordLayers) never receives decodeBuffers or workspace');

      const ownedDirect = directBuffers.slice(beforeDirect).filter(b => b.label.startsWith('decode_') || b.label.startsWith('prepared_decode_'));
      assert.ok(ownedDirect.length >= 4, 'decodeBuffers created direct device buffers');
      await attempt.close();
      assert.equal(attempt.state.decodeBuffers, null);
      assert.ok(ownedDirect.every(b => b.destroyed), 'attempt.close() destroys every direct decode/workspace buffer');
      assert.equal(probe.poolLive.size, 0, 'zero leaked buffer-pool entries');
    }
  }

  // 2. Ownership safety on error, pre-submit copy failure, submit failure, post-submit abort, and workspace-owned layer outputs!
  for (const useWorkspaceOutput of [false, true]) {
    for (const fail of ['layer', 'copy', 'submit', 'abort-after-submit']) {
      resetProbe({ layerRange: [0, 1], hasEmbedding: false, hasLmHead: false }, { fail, useWorkspaceOutput });
      const attempt = createPartitionAttempt(makeOwner(true), 16);
      attempt.state.currentSeqLen = 2;
      await assert.rejects(
        executePartitionLayers(attempt.state, { numTokens: 1, activationBytes: new Float32Array([1, 2, 3, 4]) }, probe.controller.signal),
        fail === 'abort-after-submit' ? /abort/i : /failed/
      );
      for (const buf of [...probe.poolReleased, ...probe.poolDiscarded]) {
        assert.ok(!attempt.state.decodeBuffers?.ownsBuffer(buf), `fail=${fail}: decode buffer never passed to pool release/discard`);
      }
      if (fail === 'submit') {
        assert.ok(probe.poolDiscarded.some(b => b.label === 'staging_read'), 'unconfirmed coalesced submit discards staging_read');
        assert.ok(!probe.poolReleased.some(b => b.label === 'staging_read'), 'unconfirmed coalesced submit never re-pools staging_read');
      } else if (fail === 'abort-after-submit' || fail === 'copy') {
        assert.ok(probe.poolReleased.some(b => b.label === 'staging_read'), `${fail} releases staging_read`);
        assert.equal(probe.poolDiscarded.length, 0, `${fail} does not discard staging_read`);
      } else {
        assert.equal(probe.poolDiscarded.length, 0, 'pre-submit layer failure releases cleanly without discarding');
      }
      assert.equal(probe.poolLive.size, 0);
      await attempt.close();
    }
  }

  // 3. Disabled flag and obstacle fallback (lora): workspace stays null cleanly.
  {
    resetProbe({ layerRange: [0, 1], hasEmbedding: false, hasLmHead: false });
    const disabled = createPartitionAttempt(makeOwner(false), 16);
    disabled.state.currentSeqLen = 2;
    await executePartitionLayers(disabled.state, { numTokens: 1, activationBytes: new Float32Array([1, 2, 3, 4]) }, probe.controller.signal);
    assert.equal(disabled.state.decodeBuffers, null);
    assert.equal(probe.recorders[0].decodeWorkspace, null);
    await disabled.close();

    resetProbe({ layerRange: [0, 1], hasEmbedding: false, hasLmHead: false });
    const withDiag = createPartitionAttempt(makeOwner(true), 16);
    withDiag.state.operatorDiagnostics = {};
    withDiag.state.currentSeqLen = 2;
    await executePartitionLayers(withDiag.state, { numTokens: 1, activationBytes: new Float32Array([1, 2, 3, 4]) }, probe.controller.signal);
    assert.equal(probe.recorders[0].decodeWorkspace, null, 'operatorDiagnostics obstacle disables PreparedDecodeWorkspace');
    assert.equal(withDiag.state.stats.preparedDecodeWorkspace.reason, 'operator-diagnostics');
    await withDiag.close();

    resetProbe({ layerRange: [0, 1], hasEmbedding: false, hasLmHead: false });
    const probeOwner = makeOwner(true);
    probeOwner.runtimeConfig.shared.debug.probes = [{ id: 'p0', stage: 'logits' }];
    const withProbes = createPartitionAttempt(probeOwner, 16);
    withProbes.state.currentSeqLen = 2;
    await executePartitionLayers(withProbes.state, { numTokens: 1, activationBytes: new Float32Array([1, 2, 3, 4]) }, probe.controller.signal);
    assert.equal(probe.recorders[0].decodeWorkspace, null, 'debugProbes obstacle disables PreparedDecodeWorkspace');
    assert.equal(withProbes.state.stats.preparedDecodeWorkspace.reason, 'debug-probes');
    await withProbes.close();
  }

  // 4. Cloning a warmed parent with active decodeBuffers: child starts null, stays isolated, closing child leaves parent usable!
  {
    resetProbe({ layerRange: [0, 1], hasEmbedding: false, hasLmHead: false });
    const parent = createPartitionAttempt(makeOwner(true), 16);
    parent.state.currentSeqLen = 2;
    await executePartitionLayers(parent.state, { numTokens: 1, activationBytes: new Float32Array([2, 3, 4, 5]) }, probe.controller.signal);
    const parentDb = parent.state.decodeBuffers;
    const parentWs = probe.recorders[0].decodeWorkspace;
    assert.ok(parentDb?.hasBuffers() && parentWs);

    const child = await clonePartitionAttempt(parent, new AbortController().signal);
    assert.equal(child.state.decodeBuffers, null, 'cloned child starts with fresh decodeBuffers = null');
    const beforeChildDirect = directBuffers.length;
    await executePartitionLayers(child.state, { numTokens: 1, activationBytes: new Float32Array([7, 8, 9, 10]) }, probe.controller.signal);
    assert.ok(child.state.decodeBuffers?.hasBuffers());
    assert.notEqual(child.state.decodeBuffers, parentDb, 'child allocates its own DecodeBufferManager');
    const childDirect = directBuffers.slice(beforeChildDirect).filter(b => b.label.startsWith('decode_') || b.label.startsWith('prepared_decode_'));

    await child.close();
    assert.equal(child.state.decodeBuffers, null);
    assert.ok(childDirect.every(b => b.destroyed), 'closing child destroys child decode/workspace buffers');
    assert.equal(parentDb.hasBuffers(), true, 'closing child leaves parent decodeBuffers intact');

    // Parent must still decode cleanly and hit its own cached bind groups!
    const hitsBefore = parentWs.getStats().hits;
    const parentRes = await executePartitionLayers(parent.state, { numTokens: 1, activationBytes: new Float32Array([5, 6, 7, 8]) }, probe.controller.signal);
    assert.deepEqual([...new Float32Array(parentRes.activationBytes)], [8, 9, 10, 11]);
    assert.ok(parentWs.getStats().hits > hitsBefore, 'parent workspace remains live and caches hits after child close');
    await parent.close();
    assert.equal(probe.poolLive.size, 0);
  }

  console.log('partition-decode-workspace.test: ok');
} finally {
  hooks.deregister();
  setDevice(null, { platformConfig: null });
  if (prevGPUBufferUsage === undefined) delete globalThis.GPUBufferUsage;
  else globalThis.GPUBufferUsage = prevGPUBufferUsage;
  if (prevGPUMapMode === undefined) delete globalThis.GPUMapMode;
  else globalThis.GPUMapMode = prevGPUMapMode;
  delete globalThis.partitionDecodeWorkspaceProbe;
}
