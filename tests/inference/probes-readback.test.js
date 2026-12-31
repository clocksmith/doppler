import assert from 'node:assert/strict';

globalThis.GPUBufferUsage = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
};

globalThis.GPUMapMode = {
  READ: 1 << 0,
  WRITE: 1 << 1,
};

const { runProbes } = await import("../../src/inference/pipelines/text/observation/probes.js");
const { OperatorEventEmitter } = await import("../../src/inference/pipelines/text/observation/operator-events.js");
const { createDefaultCaptureConfig } = await import('../../src/debug/capture-policy.js');
const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { setDevice } = await import('../../src/gpu/device.js');
const { configurePerfGuards } = await import('../../src/debug/perf-guards.js');
const { destroyBufferPool } = await import('../../src/memory/buffer-pool.js');
const { setTrace, setGPUDevice } = await import('../../src/debug/config.js');
const { trace } = await import('../../src/debug/trace.js');

class FakeBuffer {
  constructor({ size, usage }) {
    this.size = size;
    this.usage = usage;
    this.destroyed = false;
    this.data = new Uint8Array(size);
  }

  async mapAsync() {}

  getMappedRange(offset = 0, size = this.size - offset) {
    return this.data.slice(offset, offset + size).buffer;
  }

  unmap() {}

  destroy() {
    this.destroyed = true;
  }
}

function createFakeDevice() {
  return {
    queue: {
      submit(commandBuffers) {
        for (const buffer of commandBuffers) {
          for (const op of buffer.ops) {
            if (op.type === 'copyBufferToBuffer') {
              const bytes = op.src.data.subarray(op.srcOffset, op.srcOffset + op.size);
              op.dst.data.set(bytes, op.dstOffset);
            }
          }
        }
      },
      writeBuffer(buffer, offset, data) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        buffer.data.set(bytes, offset);
      },
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    features: new Set(),
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 20,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 1,
      maxComputeWorkgroupSizeZ: 1,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createBindGroup() {
      return {};
    },
    createBuffer({ size, usage }) {
      return new FakeBuffer({ size, usage });
    },
    createCommandEncoder() {
      const ops = [];
      return {
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          ops.push({ type: 'copyBufferToBuffer', src, srcOffset, dst, dstOffset, size });
        },
        finish() {
          return { ops };
        },
      };
    },
  };
}

configurePerfGuards({
  allowGPUReadback: true,
  trackSubmitCount: false,
  trackAllocations: false,
  logExpensiveOps: false,
  strictMode: false,
});

const device = createFakeDevice();
setDevice(device, { platformConfig: null });
setGPUDevice(device);
setTrace(['embed']);

const messages = [];
const attnMessages = [];
const originalEmbed = trace.embed;
const originalAttn = trace.attn;
trace.embed = (message) => {
  messages.push(message);
};
trace.attn = (_layerIdx, message) => {
  attnMessages.push(message);
};

try {
  const buffer = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  new Float32Array(buffer.data.buffer).set([1.5, 2.5]);

  await runProbes('embed_out', buffer, {
    layerIdx: null,
    numTokens: 1,
    hiddenSize: 2,
    probes: [
      {
        stage: 'embed_out',
        dims: [0, 1],
        stats: true,
        tokens: [0],
      },
    ],
    recorder: null,
    dtype: 'f32',
  });

  assert.equal(messages.length, 1);
  assert.match(messages[0], /stats=\[min=1\.5000, max=2\.5000, mean=2\.0000/);
  assert.match(messages[0], /values=\[0=1\.5000, 1=2\.5000\]/);

  await runProbes('embed_out', buffer, {
    layerIdx: null,
    numTokens: 1,
    hiddenSize: 2,
    probes: [
      {
        id: 'stats_only',
        stage: 'embed_out',
        stats: true,
        tokens: [0],
      },
    ],
    recorder: null,
    dtype: 'f32',
  });

  assert.equal(messages.length, 2);
  assert.match(messages[1], /PROBE stats_only stage=embed_out token=0 stats=\[min=1\.5000, max=2\.5000/);
  assert.doesNotMatch(messages[1], /values=/);

  await runProbes('post_input_norm', buffer, {
    layerIdx: 0,
    numTokens: 1,
    hiddenSize: 2,
    probes: [
      {
        id: 'L0_norm',
        stage: 'post_input_norm',
        layers: [0],
        dims: [0, 1],
        tokens: [0],
      },
    ],
    recorder: null,
    dtype: 'f32',
  });

  assert.equal(attnMessages.length, 1);
  assert.match(attnMessages[0], /PROBE L0_norm stage=post_input_norm token=0 values=\[0=1\.5000, 1=2\.5000\]/);

  const diagnostics = {
    enabled: true,
    captureConfig: {
      ...createDefaultCaptureConfig(),
      enabled: true,
      defaultLevel: 'none',
    },
    emitter: new OperatorEventEmitter({
      modelHash: 'probe-readback-test',
      runtimeConfigHash: 'runtime',
      executionPlanHash: 'plan',
    }),
  };
  const cpuBuffer = new Float32Array([3.5, 4.5]);

  await runProbes('embed_out', cpuBuffer, {
    numTokens: 1,
    hiddenSize: 2,
    probes: [],
    operatorDiagnostics: diagnostics,
    dtype: 'f32',
    phase: 'prefill',
  });

  await runProbes('logits', cpuBuffer, {
    numTokens: 1,
    hiddenSize: 2,
    probes: [],
    recorder: {},
    operatorDiagnostics: diagnostics,
    dtype: 'f32',
    phase: 'decode',
  });

  await runProbes('per_layer_embed_out', cpuBuffer, {
    numTokens: 1,
    hiddenSize: 2,
    probes: [],
    operatorDiagnostics: diagnostics,
    dtype: 'f32',
    phase: 'prefill',
    layerIdx: 3,
  });

  assert.equal(diagnostics.emitter.length, 3);
  assert.deepEqual(
    diagnostics.emitter.getTimeline().map((record) => ({
      opId: record.opId,
      phase: record.phase,
      capturePolicy: record.capturePolicy,
    })),
    [
      {
        opId: 'embed.out',
        phase: 'prefill',
        capturePolicy: 'none',
      },
      {
        opId: 'logits.out',
        phase: 'decode',
        capturePolicy: 'none',
      },
      {
        opId: 'layer.3.per_layer_embed.out',
        phase: 'prefill',
        capturePolicy: 'none',
      },
    ]
  );

  const fullDiagnostics = {
    enabled: true,
    captureConfig: {
      ...createDefaultCaptureConfig(),
      enabled: true,
      defaultLevel: 'full',
    },
    emitter: new OperatorEventEmitter({
      modelHash: 'probe-readback-full-test',
      runtimeConfigHash: 'runtime',
      executionPlanHash: 'plan',
    }),
  };

  await runProbes('embed_out', cpuBuffer, {
    numTokens: 1,
    hiddenSize: 2,
    probes: [],
    operatorDiagnostics: fullDiagnostics,
    dtype: 'f32',
    phase: 'prefill',
  });

  assert.deepEqual(fullDiagnostics.emitter.getTimeline()[0].capture.sample, [3.5, 4.5]);
  assert.deepEqual(fullDiagnostics.emitter.getTimeline()[0].capture.data, [3.5, 4.5]);

  const recorderDiagnostics = {
    enabled: true,
    captureConfig: {
      ...createDefaultCaptureConfig(),
      enabled: true,
      defaultLevel: 'full',
    },
    emitter: new OperatorEventEmitter({
      modelHash: 'probe-readback-test',
      runtimeConfigHash: 'runtime',
      executionPlanHash: 'plan',
    }),
  };
  const recorder = new CommandRecorder(device, 'probe_capture');

  await runProbes('embed_out', buffer, {
    numTokens: 1,
    hiddenSize: 2,
    probes: [],
    recorder,
    operatorDiagnostics: recorderDiagnostics,
    dtype: 'f32',
    phase: 'decode',
  });

  assert.equal(recorderDiagnostics.emitter.length, 1);
  assert.equal(recorderDiagnostics.emitter.getTimeline()[0].capture.sample, null);

  await recorder.submitAndWait();

  assert.deepEqual(
    recorderDiagnostics.emitter.getTimeline()[0].capture.sample,
    [1.5, 2.5]
  );
  assert.deepEqual(
    recorderDiagnostics.emitter.getTimeline()[0].capture.data,
    [1.5, 2.5]
  );
  // Storage components must not become adjacent logical values in captures.
  const paired = new Float32Array([1, 2 ** -25, -2, -(2 ** -24)]);
  const pairBuffer = device.createBuffer({ size: paired.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  device.queue.writeBuffer(pairBuffer, 0, paired);
  const representation = { precision: 'two-f32', components: 2, elementStrideBytes: 8 };
  const expected = [1 + 2 ** -25, -2 - 2 ** -24];
  for (const recorded of [false, true]) {
    const pairRecorder = recorded ? new CommandRecorder(device, 'paired_capture') : null;
    const emitter = new OperatorEventEmitter({ modelHash: 'paired', runtimeConfigHash: 'runtime', executionPlanHash: 'plan' });
    await runProbes('ffn_out', pairBuffer, { ...representation, layerIdx: 0, numTokens: 1,
      hiddenSize: 2, dtype: 'f32', recorder: pairRecorder, operatorDiagnostics: {
        enabled: true, captureConfig: { ...createDefaultCaptureConfig(), enabled: true, defaultLevel: 'full' }, emitter,
      } });
    if (pairRecorder) await pairRecorder.submitAndWait();
    const capture = emitter.getTimeline()[0].capture;
    assert.deepEqual(capture.data, expected);
    assert.deepEqual(capture.storageComponents, Array.from(paired));
    assert.equal(capture.elementStrideBytes, 8);
    assert.match(capture.storageDigest, /^sha256:/);
  }
  const originalCreateBuffer = device.createBuffer;
  const capturedBuffers = [];
  device.createBuffer = (...args) => {
    const created = originalCreateBuffer.apply(device, args);
    capturedBuffers.push(created);
    return created;
  };
  const abortedRecorder = new CommandRecorder(device, 'paired_capture_abort');
  await runProbes('ffn_out', pairBuffer, { ...representation, layerIdx: 0, numTokens: 1,
    hiddenSize: 2, dtype: 'f32', recorder: abortedRecorder, operatorDiagnostics: recorderDiagnostics });
  assert(capturedBuffers.some((item) => !item.destroyed));
  await abortedRecorder.abort();
  assert(capturedBuffers.every((item) => item.destroyed), 'aborting before submission destroys retained diagnostic staging');
  device.createBuffer = originalCreateBuffer;
  await assert.rejects(runProbes('ffn_out', pairBuffer, { ...representation,
    components: 1, numTokens: 1, hiddenSize: 2, dtype: 'f32' }), /Paired observation/);
  await assert.rejects(runProbes('ffn_out', pairBuffer, { ...representation,
    numTokens: 2, hiddenSize: 2, dtype: 'f32' }), /logical shape/);

  // Level-1 fast path returns a shared resolved Promise when inactive, while preserving
  // activity.probe (including TypeError when activity lacks a probe method), paired buffer
  // validation (with and without recorder), and async-only rejections.
  {
    const fastRecorder = new CommandRecorder(device, 'fast_probe_check');
    try {
      const p1 = runProbes('layer_in', pairBuffer, {
        layerIdx: 0, numTokens: 1, hiddenSize: 2, dtype: 'f32',
        probes: [], recorder: fastRecorder, operatorDiagnostics: null,
      });
      const p2 = runProbes('layer_out', pairBuffer, {
        layerIdx: 0, numTokens: 1, hiddenSize: 2, dtype: 'f32',
        probes: [], recorder: null, operatorDiagnostics: undefined,
      });
      assert.ok(p1 instanceof Promise);
      assert.equal(p1, p2, 'Inactive runProbes calls share a resolved void Promise');
      assert.equal(await p1, undefined);

      // activity.probe must run both with and without an active recorder even when probes are empty.
      const activityCalls = [];
      const activity = {
        tag: 'activity-owner',
        async probe(stage, buf, opts) {
          activityCalls.push({ selfTag: this.tag, stage, buf, hasRecorder: Boolean(opts.recorder) });
        },
      };
      await runProbes('q_proj', pairBuffer, {
        layerIdx: 0, numTokens: 1, hiddenSize: 2, dtype: 'f32',
        probes: [], recorder: fastRecorder, operatorDiagnostics: { enabled: false, activity },
      });
      await runProbes('k_proj', pairBuffer, {
        layerIdx: 0, numTokens: 1, hiddenSize: 2, dtype: 'f32',
        probes: [], recorder: null, operatorDiagnostics: { enabled: false, activity },
      });
      assert.equal(activityCalls.length, 2);
      assert.equal(activityCalls[0].selfTag, 'activity-owner');
      assert.equal(activityCalls[0].stage, 'q_proj');
      assert.equal(activityCalls[0].hasRecorder, true);
      assert.equal(activityCalls[1].stage, 'k_proj');
      assert.equal(activityCalls[1].hasRecorder, false);

      // All errors must arrive as rejected Promises, never synchronous throws.
      const assertRejectsAsync = async (callFn, pattern) => {
        let promise;
        assert.doesNotThrow(() => {
          promise = callFn();
        }, 'runProbes must never throw synchronously');
        assert.ok(promise instanceof Promise, 'runProbes error must arrive as a Promise');
        await assert.rejects(promise, pattern);
      };
      await assertRejectsAsync(
        () => runProbes('ffn_out', pairBuffer, {
          ...representation, components: 1, numTokens: 1, hiddenSize: 2, dtype: 'f32',
          probes: [], recorder: fastRecorder, operatorDiagnostics: null,
        }),
        /Paired observation/
      );
      await assertRejectsAsync(
        () => runProbes('ffn_out', pairBuffer, {
          ...representation, numTokens: 2, hiddenSize: 2, dtype: 'f32',
          probes: [], recorder: fastRecorder, operatorDiagnostics: null,
        }),
        /logical shape/
      );
      await assertRejectsAsync(
        () => runProbes('ffn_out', pairBuffer, undefined),
        TypeError
      );
      await assertRejectsAsync(
        () => runProbes('ffn_out', null, undefined),
        TypeError
      );
      await assertRejectsAsync(
        () => runProbes('ffn_out', pairBuffer, {
          get precision() { throw new Error('options getter failed'); },
        }),
        /options getter failed/
      );
      await assertRejectsAsync(
        () => runProbes('ffn_out', pairBuffer, {
          layerIdx: 0, numTokens: 1, hiddenSize: 2, dtype: 'f32',
          recorder: fastRecorder, operatorDiagnostics: { activity: {} },
        }),
        TypeError
      );
      await assertRejectsAsync(
        () => runProbes('ffn_out', pairBuffer, {
          layerIdx: 0, numTokens: 1, hiddenSize: 2, dtype: 'f32',
          recorder: null, operatorDiagnostics: { activity: {} },
        }),
        TypeError
      );
      await assertRejectsAsync(
        () => runProbes('ffn_out', pairBuffer, {
          layerIdx: 0, numTokens: 1, hiddenSize: 2, dtype: 'f32',
          recorder: fastRecorder, operatorDiagnostics: { activity: { probe: 123 } },
        }),
        TypeError
      );
    } finally {
      await fastRecorder.abort();
    }
  }
} finally {
  trace.embed = originalEmbed;
  trace.attn = originalAttn;
  destroyBufferPool();
  setTrace(false);
  setDevice(null);
  setGPUDevice(null);
}

console.log('probes-readback.test: ok');
