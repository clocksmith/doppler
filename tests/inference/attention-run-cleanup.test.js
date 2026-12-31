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

globalThis.GPUShaderStage = {
  COMPUTE: 0x2,
};

const { setDevice } = await import('../../src/gpu/device.js');
const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');
const {
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const { resetUniformCache } = await import('../../src/gpu/uniform-cache.js');
const { runLayerAttentionGPU } = await import('../../src/inference/pipelines/text/attention/executor-immediate.js');
const { recordLayerAttentionGPU } = await import('../../src/inference/pipelines/text/attention/executor-recorded.js');
const {
  DECODE_GQA_SPLITK_VARIANT,
  executeAttention,
  executeAttentionBDPA,
} = await import('../../src/gpu/kernels/attention/executors.js');
const {
  recordAttentionContiguousQuant,
  runAttentionContiguousQuant,
} = await import('../../src/gpu/kernels/attention/contiguous-quantized.js');
const {
  recordAttentionTieredQuant,
  runAttentionTieredQuant,
} = await import('../../src/gpu/kernels/attention/tiered-quantized.js');
const {
  recordAttentionTiered,
  runAttentionTiered,
} = await import('../../src/gpu/kernels/attention/tiered.js');

class FakeBuffer {
  constructor({ label = '', size, usage }) {
    this.label = label;
    this.size = size;
    this.usage = usage;
    this.destroyed = false;
  }

  destroy() {
    this.destroyed = true;
  }
}

globalThis.GPUBuffer = FakeBuffer;

function createFakeDevice({ createBindGroupThrowAt = null, throwOnUniformBuffer = false } = {}) {
  let createBindGroupCount = 0;
  const createdAttentionUniforms = [];
  return {
    createdAttentionUniforms,
    lost: new Promise(() => {}),
    queue: {
      submit() {},
      writeBuffer() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    features: new Set(),
    limits: {
      maxStorageBufferBindingSize: 1 << 26,
      maxBufferSize: 1 << 26,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 1,
      maxComputeWorkgroupSizeZ: 1,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: 16,
      maxUniformBufferBindingSize: 65536,
      maxComputeWorkgroupsPerDimension: 65535,
      minStorageBufferOffsetAlignment: 16,
    },
    createBuffer({ label = '', size, usage }) {
      if (throwOnUniformBuffer && (usage & GPUBufferUsage.UNIFORM) !== 0) {
        throw new Error('uniform createBuffer failed');
      }
      const buffer = new FakeBuffer({ label, size, usage });
      if ((usage & GPUBufferUsage.UNIFORM) !== 0 && /attention.*uniform/.test(label) && !label.endsWith('_cached')) {
        createdAttentionUniforms.push(buffer);
      }
      return buffer;
    },
    createBindGroup() {
      createBindGroupCount += 1;
      if (createBindGroupCount === createBindGroupThrowAt) {
        throw new Error(`createBindGroup failed at ${createBindGroupCount}`);
      }
      return {};
    },
    createBindGroupLayout() {
      return {};
    },
    createPipelineLayout() {
      return {};
    },
    createShaderModule() {
      return {
        async getCompilationInfo() {
          return { messages: [] };
        },
      };
    },
    async createComputePipelineAsync() {
      return {
        getBindGroupLayout() {
          return {};
        },
      };
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        clearBuffer() {},
        copyBufferToBuffer() {},
        finish() {
          return {};
        },
      };
    },
    destroy() {},
  };
}

let activeDevice = null;
function resetRuntime(device = null, deviceOpts = {}) {
  if (activeDevice) {
    resetUniformCache(activeDevice);
  }
  destroyBufferPool();
  setDevice(device, { platformConfig: null, ...deviceOpts });
  activeDevice = device;
  if (device) {
    getBufferPool().configure({ enablePooling: false });
  }
}

function createInputTensor() {
  return createTensor(
    new FakeBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
    'f32',
    [1, 4],
    'attn_input'
  );
}

function createLayerWeights() {
  return {
    qProj: createWeightBuffer(new FakeBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }), 'f32', 'row', [4, 4], 'q_proj'),
    kProj: createWeightBuffer(new FakeBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }), 'f32', 'row', [4, 4], 'k_proj'),
    vProj: createWeightBuffer(new FakeBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }), 'f32', 'row', [4, 4], 'v_proj'),
    oProj: createWeightBuffer(new FakeBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }), 'f32', 'row', [4, 4], 'o_proj'),
  };
}

function createConfig() {
  return {
    layerIdx: 0,
    numTokens: 1,
    isPrefill: true,
    numHeads: 1,
    numKVHeads: 1,
    headDim: 4,
    hiddenSize: 4,
    rmsNormEps: 1e-5,
    currentSeqLen: 0,
    slidingWindow: null,
    layerType: 'full_attention',
    residualTensor: null,
    attnSoftcap: null,
    queryPreAttnScalar: 4,
    activationDtype: 'f32',
    causalAttention: true,
    ropeRotaryDim: 4,
    ropeInterleaved: false,
  };
}

function createAttentionState() {
  return {
    stats: {},
    resolvedRuntimeSession: {
      schema: 'doppler.resolved-runtime-session/v1',
      runtime: {
        session: {},
      },
    },
  };
}

function assertPoolIsClean() {
  assert.equal(getBufferPool().getStats().activeBuffers, 0);
}

function assertAttentionUniformsDestroyed(device, recorded = false) {
  if (recorded) {
    assert.equal(device.createdAttentionUniforms.length, 0, 'recorded path should use recorder uniform cache');
    return;
  }
  assert.ok(device.createdAttentionUniforms.length > 0, 'expected at least one immediate attention uniform buffer');
  for (const buf of device.createdAttentionUniforms) {
    assert.equal(buf.destroyed, true, `attention uniform buffer "${buf.label}" was leaked`);
  }
}

try {
  {
    const device = createFakeDevice();
    device.features.add('shader-f16');
    device.features.add('subgroups');
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'attention_direct_cache_ownership');
    const buffer = (size) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
    const keysGPU = buffer(64);
    const valuesGPU = buffer(64);
    const updates = [];
    const state = createAttentionState();
    state.stats = {};
    state.resolvedRuntimeSession.runtime.session.useFusedQKVSplitQKNormRoPE = true;
    state.ropeFreqsCos = buffer(32);
    state.ropeFreqsSin = buffer(32);
    state.kvCache = {
      kvDtype: 'f16',
      layout: 'contiguous',
      hasGPUCache: () => true,
      getGPUBuffers: () => ({ keysGPU, valuesGPU, seqLen: 1, layout: 'contiguous' }),
      recordF16UpdateAlreadyWrittenFromGPU: (...args) => updates.push(args),
    };
    const weights = createLayerWeights();
    weights.qkvProj = createWeightBuffer(buffer(192), 'f32', 'row', [12, 4], 'qkv_proj');
    weights.qkvSizes = [4, 4, 4];
    weights.qNorm = createWeightBuffer(buffer(16), 'f32', 'row', [4], 'q_norm');
    weights.kNorm = createWeightBuffer(buffer(16), 'f32', 'row', [4], 'k_norm');
    const { output } = await recordLayerAttentionGPU(
      recorder, createInputTensor(), weights,
      { ...createConfig(), isPrefill: false, kvDtype: 'f16', queryKeyNorm: true,
        queryKeyNormType: 'rmsnorm', queryKeyNormAxis: 'head',
        kernelPath: {
          id: 'direct-cache-ownership',
          decode: { steps: [{ op: 'attention', kernel: 'attention_decode_online_f16kv.wgsl', entry: 'main',
            precision: { activationDtype: 'f32', kvDtype: 'f16', outputDtype: 'f32' } }] },
        } },
      state, false, {}, (weight) => weight, (weight) => weight.buffer,
      null, null
    );
    await recorder.submitAndWait();
    assert.deepEqual(updates, [[0, 0, 1, null]], 'the fused write must advance the cache once');
    assert.equal(keysGPU.destroyed, false, 'the cache retains ownership of keys');
    assert.equal(valuesGPU.destroyed, false, 'the cache retains ownership of values');
    releaseBuffer(output.buffer);
    assertPoolIsClean();
    resetRuntime();
  }

  {
    const device = createFakeDevice({ createBindGroupThrowAt: 4 });
    resetRuntime(device);
    await assert.rejects(() => runLayerAttentionGPU(
      createInputTensor(),
      createLayerWeights(),
      createConfig(),
      createAttentionState(),
      false,
      createAttentionState(),
      (weight) => weight,
      null,
      null,
      null
    ), /createBindGroup failed at 4/);
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, true);
    resetRuntime();
  }

  // Direct immediate executeAttention (acquired output + direct uniform buffer) cleanup on error.
  {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    resetRuntime(device);
    const storageBuf = (size = 256) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
    const q = createTensor(storageBuf(16), 'f32', [1, 1, 4], 'q');
    const k = createTensor(storageBuf(16), 'f32', [1, 1, 4], 'k');
    const v = createTensor(storageBuf(16), 'f32', [1, 1, 4], 'v');
    await assert.rejects(
      () => executeAttention(null, q, k, v, null, 1, 4, {
        seqLen: 1,
        kvLen: 1,
        numKVHeads: 1,
      }),
      /createBindGroup failed at 1/
    );
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, false);
    resetRuntime();
  }

  {
    const device = createFakeDevice({ createBindGroupThrowAt: 4 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'attention_record_cleanup');
    await assert.rejects(() => recordLayerAttentionGPU(
      recorder,
      createInputTensor(),
      createLayerWeights(),
      createConfig(),
      createAttentionState(),
      false,
      createAttentionState(),
      (weight) => weight,
      null,
      null,
      null
    ), /createBindGroup failed at 4/);
    await recorder.submitAndWait();
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, true);
    resetRuntime();
  }

  // Supplied outputBuffer must stay intact (never released/destroyed) when executeAttention throws.
  {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    resetRuntime(device);
    const storageBuf = (size = 256) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
    const q = createTensor(storageBuf(16), 'f32', [1, 1, 4], 'q');
    const k = createTensor(storageBuf(16), 'f32', [1, 1, 4], 'k');
    const v = createTensor(storageBuf(16), 'f32', [1, 1, 4], 'v');
    const suppliedOutput = storageBuf(1024);
    await assert.rejects(
      () => executeAttention(null, q, k, v, null, 1, 4, {
        seqLen: 1,
        kvLen: 1,
        numKVHeads: 1,
        outputBuffer: suppliedOutput,
      }),
      /createBindGroup failed at 1/
    );
    assert.equal(suppliedOutput.destroyed, false, 'supplied outputBuffer must remain intact');
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, false);
    resetRuntime();
  }

  // executeAttentionBDPA: immediate & recorded cleanup on bind-group error.
  for (const recorded of [false, true]) {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    device.features.add('shader-f16');
    resetRuntime(device);
    const recorder = recorded ? new CommandRecorder(device, 'bdpa_cleanup') : null;
    const storageBuf = (size = 256) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
    const q = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'q');
    const basisK = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'basisK');
    const basisV = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'basisV');
    await assert.rejects(
      () => executeAttentionBDPA(
        recorder, q, basisK, basisV, storageBuf(), storageBuf(), storageBuf(), 1, 4,
        { seqLen: 1, kvLen: 1, numKVHeads: 1, ropeCos: storageBuf(), ropeSin: storageBuf() }
      ),
      /createBindGroup failed at 1/
    );
    if (recorder) await recorder.submitAndWait();
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, recorded);
    resetRuntime();
  }

  // executeDecodeGqaSplitK: cleanup of outputBuf, partials, and uniformBuffer on bind-group and uniform creation failures.
  {
    const savedNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    Object.defineProperty(globalThis, 'navigator', {
      value: { gpu: { wgslLanguageFeatures: new Set(['subgroup_id']) } },
      configurable: true,
    });
    try {
      for (const mode of ['bindgroup-immediate', 'bindgroup-recorded', 'uniform-throw']) {
        const device = createFakeDevice({
          createBindGroupThrowAt: mode === 'uniform-throw' ? null : 1,
          throwOnUniformBuffer: mode === 'uniform-throw',
        });
        device.features.add('subgroups');
        resetRuntime(device, {
          adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 },
          capabilities: {
            hasSubgroups: true,
            hasF16: false,
            wgslLanguageFeatures: ['subgroup_id'],
            adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 },
          },
        });
        const recorder = mode === 'bindgroup-recorded' ? new CommandRecorder(device, 'splitk_cleanup') : null;
        const storageBuf = (size) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
        const q = createTensor(storageBuf(8 * 256 * 4), 'f32', [1, 8, 256], 'q');
        const k = createTensor(storageBuf(4 * 1 * 256 * 4), 'f32', [4, 1, 256], 'k');
        const v = createTensor(storageBuf(4 * 1 * 256 * 4), 'f32', [4, 1, 256], 'v');
        await assert.rejects(
          () => executeAttention(recorder, q, k, v, null, 8, 256, {
            seqLen: 1,
            kvLen: 4,
            numKVHeads: 1,
            startPos: 3,
            causal: true,
            kernelPath: {
              id: 'splitk-cleanup-path',
              decode: {
                steps: [{
                  op: 'attention',
                  kernel: 'attention_decode_gqa_splitk.wgsl',
                  entry: 'main',
                  variant: DECODE_GQA_SPLITK_VARIANT,
                  precision: { activationDtype: 'f32', kvDtype: 'f32', outputDtype: 'f32' },
                }],
              },
            },
          }),
          mode === 'uniform-throw' ? /uniform createBuffer failed/ : /createBindGroup failed at 1/
        );
        if (recorder) await recorder.submitAndWait();
        assertPoolIsClean();
        if (mode !== 'uniform-throw') assertAttentionUniformsDestroyed(device, mode === 'bindgroup-recorded');
        resetRuntime();
      }
    } finally {
      if (savedNavDesc) Object.defineProperty(globalThis, 'navigator', savedNavDesc);
      else Reflect.deleteProperty(globalThis, 'navigator');
    }
  }

  // executeAttentionContiguousQuant: immediate & recorded cleanup on bind-group error.
  for (const recorded of [false, true]) {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    device.features.add('shader-f16');
    resetRuntime(device);
    const recorder = recorded ? new CommandRecorder(device, 'contiguous_quant_cleanup') : null;
    const storageBuf = (size = 256) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
    const q = createTensor(storageBuf(64), 'f32', [1, 1, 4], 'q');
    const runner = recorded ? recordAttentionContiguousQuant : runAttentionContiguousQuant;
    await assert.rejects(
      () => (recorded
        ? runner(recorder, q, storageBuf(), storageBuf(), storageBuf(), storageBuf(), 1, 4, {
          seqLen: 1, kvLen: 1, numKVHeads: 1, packedStride: 2,
          rotationMatrixBuffer: storageBuf(), codebookCentroidsBuffer: storageBuf(),
        })
        : runner(q, storageBuf(), storageBuf(), storageBuf(), storageBuf(), 1, 4, {
          seqLen: 1, kvLen: 1, numKVHeads: 1, packedStride: 2,
          rotationMatrixBuffer: storageBuf(), codebookCentroidsBuffer: storageBuf(),
        })),
      /createBindGroup failed at 1/
    );
    if (recorder) await recorder.submitAndWait();
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, recorded);
    resetRuntime();
  }

  // executeAttentionTieredQuant: immediate & recorded cleanup on bind-group error.
  for (const recorded of [false, true]) {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    device.features.add('shader-f16');
    resetRuntime(device);
    const recorder = recorded ? new CommandRecorder(device, 'tiered_quant_cleanup') : null;
    const storageBuf = (size = 256) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
    const q = createTensor(storageBuf(64), 'f32', [1, 1, 4], 'q');
    const hotK = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'hotK');
    const hotV = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'hotV');
    const runner = recorded ? recordAttentionTieredQuant : runAttentionTieredQuant;
    await assert.rejects(
      () => (recorded
        ? runner(recorder, q, hotK, hotV, storageBuf(), storageBuf(), storageBuf(), storageBuf(), 1, 4, {
          seqLen: 1, coldLen: 1, hotLen: 1, numKVHeads: 1, packedStride: 2, mode: 'int8',
        })
        : runner(q, hotK, hotV, storageBuf(), storageBuf(), storageBuf(), storageBuf(), 1, 4, {
          seqLen: 1, coldLen: 1, hotLen: 1, numKVHeads: 1, packedStride: 2, mode: 'int8',
        })),
      /createBindGroup failed at 1/
    );
    if (recorder) await recorder.submitAndWait();
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, recorded);
    resetRuntime();
  }

  // executeAttentionTiered: immediate & recorded cleanup on bind-group error.
  for (const recorded of [false, true]) {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    device.features.add('shader-f16');
    resetRuntime(device);
    const recorder = recorded ? new CommandRecorder(device, 'tiered_cleanup') : null;
    const storageBuf = (size = 256) => new FakeBuffer({ size, usage: GPUBufferUsage.STORAGE });
    const q = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'q');
    const hotK = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'hotK');
    const hotV = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'hotV');
    const coldK = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'coldK');
    const coldV = createTensor(storageBuf(64), 'f16', [1, 1, 4], 'coldV');
    const runner = recorded ? recordAttentionTiered : runAttentionTiered;
    await assert.rejects(
      () => (recorded
        ? runner(recorder, q, hotK, hotV, coldK, coldV, 1, 4, { seqLen: 1, coldLen: 1, hotLen: 1, numKVHeads: 1 })
        : runner(q, hotK, hotV, coldK, coldV, 1, 4, { seqLen: 1, coldLen: 1, hotLen: 1, numKVHeads: 1 })),
      /createBindGroup failed at 1/
    );
    if (recorder) await recorder.submitAndWait();
    assertPoolIsClean();
    assertAttentionUniformsDestroyed(device, recorded);
    resetRuntime();
  }
} finally {
  resetRuntime();
}

console.log('attention-run-cleanup.test: ok');
