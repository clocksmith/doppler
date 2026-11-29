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

const { configurePerfGuards } = await import('../../src/debug/perf-guards.js');
const { setDevice, getDevice } = await import('../../src/gpu/device.js');
const { registerBufferDevice } = await import('../../src/memory/device-residency.js');
const {
  acquireBuffer,
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
  uploadData,
} = await import('../../src/memory/buffer-pool.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { releaseLoraGradients } = await import('../../src/experimental/training/tensor-release.js');
const { AutogradTape } = await import('../../src/experimental/training/autograd.js');
const {
  attentionBackwardCpu,
  buildAttentionSoftmaxCache,
} = await import('../../src/experimental/training/attention-backward.js');
const { AdamOptimizer } = await import('../../src/experimental/training/optimizer.js');
const { runAdam } = await import('../../src/gpu/kernels/backward/adam.js');
const { runAttentionBackward } = await import('../../src/gpu/kernels/backward/attention_backward.js');
const { runRmsNormBackward } = await import('../../src/gpu/kernels/backward/rmsnorm_backward.js');
const { runMatmul } = await import('../../src/gpu/kernels/matmul.js');
const { LoraAdapter } = await import('../../src/experimental/training/lora.js');
const {
  parseQwenPeftAdapterSafetensors,
  uploadQwenPeftAdapterToLayers,
} = await import('../../src/experimental/training/qwen-peft-adapter-import.js');
const {
  exportQwenPeftAdapterFromLayers,
} = await import('../../src/experimental/training/qwen-peft-adapter-export.js');
const {
  QwenGradientAccumulator,
} = await import('../../src/experimental/training/qwen-gradient-accumulator.js');
const {
  captureQwenAdapterTrainingState,
  restoreQwenAdapterTrainingState,
  validateQwenAdapterTrainingState,
} = await import('../../src/experimental/training/qwen-adapter-training-state.js');
const { createTokenBatchTensors } = await import('../../src/experimental/training/datasets/token-batch.js');

class FakeBuffer {
  constructor({ size, usage, initialBytes = null, mapReject = false }) {
    this.size = size;
    this.usage = usage;
    this.mapReject = mapReject;
    this.destroyed = false;
    this.unmapped = false;
    this.bytes = initialBytes ? new Uint8Array(initialBytes) : null;
  }

  ensureBytes(minSize = this.size) {
    if (!this.bytes || this.bytes.length < minSize) {
      const next = new Uint8Array(minSize);
      if (this.bytes) {
        next.set(this.bytes.subarray(0, Math.min(this.bytes.length, next.length)));
      }
      this.bytes = next;
    }
    return this.bytes;
  }

  async mapAsync() {
    if (this.mapReject) {
      throw new Error('map failed');
    }
  }

  getMappedRange(offset = 0, size = this.size - offset) {
    const bytes = this.ensureBytes(offset + size);
    return bytes.slice(offset, offset + size).buffer;
  }

  unmap() {
    this.unmapped = true;
  }

  destroy() {
    this.destroyed = true;
  }
}

function copyBytes(source, sourceOffset, target, targetOffset, size) {
  const sourceBytes = source.ensureBytes ? source.ensureBytes(sourceOffset + size) : new Uint8Array(source.size);
  const targetBytes = target.ensureBytes ? target.ensureBytes(targetOffset + size) : new Uint8Array(target.size);
  targetBytes.set(sourceBytes.subarray(sourceOffset, sourceOffset + size), targetOffset);
}

function createFakeDevice(options = {}) {
  let createBufferCount = 0;
  let createBindGroupCount = 0;
  let submitCount = 0;
  let writeBufferCount = 0;
  const createdBuffers = [];
  const errorScopes = [];

  const queue = {
    submit(commandBuffers) {
      submitCount += 1;
      if (options.submitThrowAt === submitCount) {
        throw new Error(`submit failed at ${submitCount}`);
      }
      for (const commandBuffer of commandBuffers) {
        for (const op of commandBuffer.ops ?? []) {
          copyBytes(op.source, op.sourceOffset, op.target, op.targetOffset, op.size);
        }
      }
    },
    writeBuffer(buffer, offset, data) {
      writeBufferCount += 1;
      if (options.writeBufferThrowAt === writeBufferCount) {
        throw new Error(`writeBuffer failed at ${writeBufferCount}`);
      }
      const bytes = buffer.ensureBytes(offset + data.byteLength);
      bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), offset);
    },
    onSubmittedWorkDone() {
      return Promise.resolve();
    },
  };

  return {
    createdBuffers,
    queue,
    features: new Set(),
    limits: {
      minStorageBufferOffsetAlignment: 256,
      maxStorageBufferBindingSize: 1 << 30,
      maxBufferSize: 1 << 30,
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
      createBindGroupCount += 1;
      if (options.createBindGroupThrowAt === createBindGroupCount) {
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
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    async createComputePipelineAsync() {
      return this.createComputePipeline();
    },
    pushErrorScope(type) {
      errorScopes.push(type);
    },
    async popErrorScope() {
      const scope = errorScopes.pop();
      assert.ok(scope);
      return scope === 'validation' && options.validationFailure ? { message: 'bad binding' } : null;
    },
    createBuffer({ size, usage, label }) {
      createBufferCount += 1;
      if (options.createBufferThrowAt === createBufferCount) {
        throw new Error(`createBuffer failed at ${createBufferCount}`);
      }
      const buffer = new FakeBuffer({ size, usage });
      buffer.label = label;
      createdBuffers.push(buffer);
      return buffer;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        copyBufferToBuffer(source, sourceOffset, target, targetOffset, size) {
          ops.push({ source, sourceOffset, target, targetOffset, size });
        },
        finish() {
          return { ops };
        },
      };
    },
  };
}

function createExternalTensor(values, shape, label) {
  const data = values instanceof Float32Array ? values : new Float32Array(values);
  const bytes = new Uint8Array(data.buffer.slice(0));
  const buffer = new FakeBuffer({
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    initialBytes: bytes,
  });
  // Raw test buffers bypass device.createBuffer's ownership registration.
  registerBufferDevice(buffer, getDevice());
  return createTensor(buffer, 'f32', shape, label);
}

function assertPoolIsClean() {
  const stats = getBufferPool().getStats();
  assert.equal(stats.activeBuffers, 0);
}

function resetRuntimeState() {
  destroyBufferPool();
  setDevice(null);
}

configurePerfGuards({
  allowGPUReadback: true,
  trackSubmitCount: false,
  trackAllocations: false,
  logExpensiveOps: false,
  strictMode: false,
});

{
  setDevice(createFakeDevice(), { platformConfig: null });
  const gradients = {
    A: { buffer: acquireBuffer(4, GPUBufferUsage.STORAGE, 'gradient-a') },
    B: { buffer: acquireBuffer(4, GPUBufferUsage.STORAGE, 'gradient-b') },
    input: { buffer: acquireBuffer(4, GPUBufferUsage.STORAGE, 'borrowed-input') },
  };
  releaseLoraGradients({ query: gradients, key: null });
  const pool = getBufferPool();
  assert.equal(pool.isActiveBuffer(gradients.A.buffer), false);
  assert.equal(pool.isActiveBuffer(gradients.B.buffer), false);
  assert.equal(pool.isActiveBuffer(gradients.input.buffer), true);
  releaseBuffer(gradients.input.buffer);
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice();
  device.features.add('shader-f16');
  setDevice(device, { platformConfig: null });

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const inputBuffer = acquireBuffer(8, usage, 'rmsnorm_f16_input');
  const weightBuffer = acquireBuffer(8, usage, 'rmsnorm_f16_weight');
  const gradBuffer = acquireBuffer(8, usage, 'rmsnorm_f16_grad');
  uploadData(inputBuffer, new Uint16Array([0x3c00, 0x4000, 0x4200, 0x4400]));
  uploadData(weightBuffer, new Uint16Array([0, 0, 0, 0]));
  uploadData(gradBuffer, new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0x3c00]));
  const input = createTensor(inputBuffer, 'f16', [1, 4], 'rmsnorm_f16_input');
  const weight = createTensor(weightBuffer, 'f16', [4], 'rmsnorm_f16_weight');
  const grad = createTensor(gradBuffer, 'f16', [1, 4], 'rmsnorm_f16_grad');
  const output = await runRmsNormBackward(input, weight, grad, {
    numTokens: 1,
    hiddenSize: 4,
    eps: 1e-6,
    rmsNormWeightOffset: true,
  });

  releaseBuffer(output.buffer);
  releaseBuffer(inputBuffer);
  releaseBuffer(weightBuffer);
  releaseBuffer(gradBuffer);
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ submitThrowAt: 1 });
  setDevice(device, { platformConfig: null });

  const tape = new AutogradTape({ ops: {} });
  const maxChunkElements = 65535 * 256;
  const size = maxChunkElements + 1;
  const bytes = size * 4;
  const existing = createTensor(
    new FakeBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
    'f32',
    [size],
    'existing_grad'
  );
  const grad = createTensor(
    new FakeBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
    'f32',
    [size],
    'next_grad'
  );

  await assert.rejects(
    () => tape.accumulateLargeGradF32(existing, grad, size, [size]),
    /submit failed at 1/
  );
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ createBindGroupThrowAt: 1 });
  setDevice(device, { platformConfig: null });

  const input = createExternalTensor([1, 2, 3, 4], [1, 4], 'matmul_input');
  const weight = new FakeBuffer({
    size: 4 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    initialBytes: new Uint8Array(4 * 4),
  });

  await assert.rejects(
    () => runMatmul(input, weight, 1, 1, 4, {
      transposeB: false,
      bDtype: 'f32',
      outputDtype: 'f32',
    }),
    /createBindGroup failed at 1/
  );

  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ createBindGroupThrowAt: 1 });
  setDevice(device, { platformConfig: null });

  const q = createExternalTensor([1], [1, 1, 1], 'attn_q');
  const k = createExternalTensor([1], [1, 1, 1], 'attn_k');
  const v = createExternalTensor([1], [1, 1, 1], 'attn_v');
  const softmax = createExternalTensor([1], [1, 1, 1], 'attn_softmax');
  const gradOutput = createExternalTensor([1], [1, 1, 1], 'attn_grad_output');

  await assert.rejects(
    () => runAttentionBackward(q, k, v, softmax, gradOutput, {
      seqLen: 1,
      numHeads: 1,
      headDim: 1,
    }),
    /createBindGroup failed at 1/
  );
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ submitThrowAt: 1 });
  setDevice(device, { platformConfig: null });

  const maxChunkElements = 65535 * 256;
  const size = maxChunkElements + 1;
  const bytes = size * 4;
  const paramsBuffer = acquireBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'adam_params');
  const gradsBuffer = acquireBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'adam_grads');
  const mBuffer = acquireBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'adam_m');
  const vBuffer = acquireBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'adam_v');
  const params = createTensor(paramsBuffer, 'f32', [size], 'adam_params');
  const grads = createTensor(gradsBuffer, 'f32', [size], 'adam_grads');
  const moment1 = createTensor(mBuffer, 'f32', [size], 'adam_m');
  const moment2 = createTensor(vBuffer, 'f32', [size], 'adam_v');

  await assert.rejects(
    () => runAdam(params, grads, moment1, moment2, {
      count: size,
      step: 1,
      lr: 0.001,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-8,
    }),
    /submit failed at 1/
  );

  releaseBuffer(paramsBuffer);
  releaseBuffer(gradsBuffer);
  releaseBuffer(mBuffer);
  releaseBuffer(vBuffer);
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ writeBufferThrowAt: 2 });
  setDevice(device, { platformConfig: null });

  const batch = {
    inputFlat: new Uint32Array([1, 2, 3]),
    targetFlat: new Uint32Array([4, 5, 6]),
    offsets: [0],
  };

  assert.throws(
    () => createTokenBatchTensors(batch),
    /writeBuffer failed at 2/
  );
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ createBufferThrowAt: 2 });
  setDevice(device, { platformConfig: null });

  const optimizer = new AdamOptimizer({});
  const paramBuffer = acquireBuffer(16, GPUBufferUsage.STORAGE, 'param');
  const param = createTensor(paramBuffer, 'f32', [4], 'param');

  assert.throws(
    () => optimizer.getState(param),
    /createBuffer failed at 2/
  );

  releaseBuffer(paramBuffer);
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const parameterBuffer = acquireBuffer(16, usage, 'qwen_state_parameter');
  uploadData(parameterBuffer, new Float32Array([1, 2, 3, 4]));
  const parameter = createTensor(parameterBuffer, 'f32', [2, 2], 'qwen_state_parameter');
  const optimizer = new AdamOptimizer({});
  optimizer.stepCount = 1;
  const state = optimizer.getState(parameter);
  uploadData(state.m.buffer, new Float32Array([0.1, 0.2, 0.3, 0.4]));
  uploadData(state.v.buffer, new Float32Array([0.01, 0.02, 0.03, 0.04]));
  const entries = [{ name: 'layers.0.mlp.gate_proj.lora_A', parameter }];
  const snapshot = await captureQwenAdapterTrainingState(entries, optimizer, {
    microstepCount: 2,
    consumedRowIds: ['row-1', 'row-2'],
  });
  assert.match(snapshot.payloadSha256, /^[a-f0-9]{64}$/);
  assert.equal(snapshot.progress.optimizerStepCount, 1);
  assert.throws(
    () => validateQwenAdapterTrainingState({
      ...snapshot,
      payloadSha256: '0'.repeat(64),
    }),
    /payload checksum mismatch/
  );

  uploadData(parameterBuffer, new Uint8Array(16));
  uploadData(state.m.buffer, new Uint8Array(16));
  uploadData(state.v.buffer, new Uint8Array(16));
  optimizer.stepCount = 0;
  const restored = await restoreQwenAdapterTrainingState(entries, optimizer, snapshot);
  assert.equal(restored.optimizerStepCount, 1);
  assert.equal(optimizer.stepCount, 1);
  assert.deepEqual(
    Array.from(new Float32Array(parameterBuffer.ensureBytes(16).buffer, 0, 4)),
    [1, 2, 3, 4]
  );
  assert.deepEqual(
    Array.from(new Float32Array(state.m.buffer.ensureBytes(16).buffer, 0, 4)),
    Array.from(new Float32Array([0.1, 0.2, 0.3, 0.4]))
  );
  assert.deepEqual(
    Array.from(new Float32Array(state.v.buffer.ensureBytes(16).buffer, 0, 4)),
    Array.from(new Float32Array([0.01, 0.02, 0.03, 0.04]))
  );

  releaseBuffer(state.m.buffer);
  releaseBuffer(state.v.buffer);
  releaseBuffer(parameterBuffer);
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const paramBuffer = acquireBuffer(16, usage, 'param');
  const dirtyMoment1 = acquireBuffer(16, usage, 'dirty_moment_1');
  const dirtyMoment2 = acquireBuffer(16, usage, 'dirty_moment_2');
  uploadData(dirtyMoment1, new Uint8Array(16).fill(0xa5));
  uploadData(dirtyMoment2, new Uint8Array(16).fill(0x5a));
  releaseBuffer(dirtyMoment1);
  releaseBuffer(dirtyMoment2);

  const optimizer = new AdamOptimizer({});
  const param = createTensor(paramBuffer, 'f32', [4], 'param');
  const state = optimizer.getState(param);
  assert.deepEqual(Array.from(state.m.buffer.ensureBytes(16).subarray(0, 16)), Array(16).fill(0));
  assert.deepEqual(Array.from(state.v.buffer.ensureBytes(16).subarray(0, 16)), Array(16).fill(0));

  releaseBuffer(state.m.buffer);
  releaseBuffer(state.v.buffer);
  releaseBuffer(paramBuffer);
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ createBufferThrowAt: 2 });
  setDevice(device, { platformConfig: null });

  assert.throws(
    () => new LoraAdapter({ inDim: 4, outDim: 4, rank: 2, alpha: 8, dtype: 'f32' }),
    /createBuffer failed at 2/
  );
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const makePair = (prefix, aShape, bShape) => {
    const aBuffer = acquireBuffer(aShape[0] * aShape[1] * 4, usage, `${prefix}_a`);
    const bBuffer = acquireBuffer(bShape[0] * bShape[1] * 4, usage, `${prefix}_b`);
    return {
      A: createTensor(aBuffer, 'f32', aShape, `${prefix}_a`),
      B: createTensor(bBuffer, 'f32', bShape, `${prefix}_b`),
      rank: 2,
      alpha: 4,
    };
  };
  const gate = makePair('gate', [3, 2], [2, 4]);
  const up = makePair('up', [3, 2], [2, 4]);
  const down = makePair('down', [4, 2], [2, 3]);
  const layers = [{
    type: 'linear_attention',
    inputs: { attention: {}, mlp: { lora: { gate, up, down } } },
  }];
  const entries = [
    ['gate_proj', 'a', gate.A, [1, 2, 3, 4, 5, 6]],
    ['gate_proj', 'b', gate.B, [7, 8, 9, 10, 11, 12, 13, 14]],
    ['up_proj', 'a', up.A, [15, 16, 17, 18, 19, 20]],
    ['up_proj', 'b', up.B, [21, 22, 23, 24, 25, 26, 27, 28]],
    ['down_proj', 'a', down.A, [29, 30, 31, 32, 33, 34, 35, 36]],
    ['down_proj', 'b', down.B, [37, 38, 39, 40, 41, 42]],
  ].map(([projection, kind, tensor, values]) => ({
    sourceName: `source.${projection}.${kind}`,
    canonicalName: `layers.0.mlp.${projection}.lora_${kind}`,
    layerIndex: 0,
    branch: 'mlp',
    projection,
    kind,
    shape: tensor.shape,
    data: new Float32Array(values),
  }));
  const adapter = {
    layerTypes: ['linear_attention'],
    tensors: entries,
  };
  const uploaded = uploadQwenPeftAdapterToLayers(layers, adapter);
  assert.equal(uploaded.tensorCount, 6);
  assert.equal(uploaded.elementCount, 42);
  assert.deepEqual(
    Array.from(new Float32Array(gate.A.buffer.ensureBytes(24).buffer, 0, 6)),
    [1, 2, 3, 4, 5, 6]
  );
  const exported = await exportQwenPeftAdapterFromLayers(layers, {
    rank: 2,
    alpha: 4,
    dropout: 0.05,
    baseModel: 'Qwen/Qwen3.5-9B',
    targetModules: [
      'q_proj',
      'k_proj',
      'v_proj',
      'o_proj',
      'gate_proj',
      'up_proj',
      'down_proj',
    ],
    layerTypes: ['linear_attention'],
  });
  assert.equal(exported.tensorCount, 6);
  assert.equal(exported.pairCount, 3);
  assert.equal(exported.elementCount, 42);
  assert.equal(exported.adapterConfig.r, 2);
  assert.equal(exported.adapterConfig.lora_alpha, 4);
  assert.equal(exported.adapterConfig.lora_dropout, 0.05);
  assert.ok(exported.tensorNames.every(
    (name) => name.startsWith('base_model.model.model.language_model.layers.0.')
  ));
  const roundTrip = parseQwenPeftAdapterSafetensors(exported.weights, {
    r: exported.adapterConfig.r,
    lora_alpha: exported.adapterConfig.lora_alpha,
    target_modules: exported.adapterConfig.target_modules,
    layerTypes: ['linear_attention'],
  });
  assert.deepEqual(
    roundTrip.tensors.map((entry) => ({
      canonicalName: entry.canonicalName,
      shape: entry.shape,
      data: Array.from(entry.data),
    })),
    entries.map((entry) => ({
      canonicalName: entry.canonicalName,
      shape: entry.shape,
      data: Array.from(entry.data),
    }))
  );

  for (const pair of [gate, up, down]) {
    releaseBuffer(pair.A.buffer);
    releaseBuffer(pair.B.buffer);
  }
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const parameterBuffer = acquireBuffer(16, usage, 'qwen_accum_parameter');
  const gradient1Buffer = acquireBuffer(16, usage, 'qwen_accum_gradient_1');
  const gradient2Buffer = acquireBuffer(16, usage, 'qwen_accum_gradient_2');
  uploadData(parameterBuffer, new Float32Array([1, 2, 3, 4]));
  uploadData(gradient1Buffer, new Float32Array([0.1, 0.2, 0.3, 0.4]));
  uploadData(gradient2Buffer, new Float32Array([0.5, 0.6, 0.7, 0.8]));
  const parameter = createTensor(parameterBuffer, 'f32', [2, 2], 'qwen_accum_parameter');
  const f16Parameter = createTensor(parameterBuffer, 'f16', [2, 2], 'qwen_accum_parameter_f16');
  const gradient1 = createTensor(gradient1Buffer, 'f32', [2, 2], 'qwen_accum_gradient_1');
  const gradient2 = createTensor(gradient2Buffer, 'f32', [2, 2], 'qwen_accum_gradient_2');
  await assert.rejects(
    () => new QwenGradientAccumulator({ accumSteps: 2 }).accumulate([{
      name: 'layers.0.mlp.gate_proj.lora_A',
      parameter: f16Parameter,
      gradient: gradient1,
    }]),
    /matching F32 parameters and gradients/
  );
  const accumulator = new QwenGradientAccumulator({ accumSteps: 2 });
  const first = await accumulator.accumulate([{
    name: 'layers.0.mlp.gate_proj.lora_A',
    parameter,
    gradient: gradient1,
  }]);
  assert.deepEqual(first, {
    microstepCount: 1,
    accumSteps: 2,
    ready: false,
    parameterCount: 1,
  });
  const second = await accumulator.accumulate([{
    name: 'layers.0.mlp.gate_proj.lora_A',
    parameter,
    gradient: gradient2,
  }]);
  assert.equal(second.ready, true);
  await assert.rejects(
    () => accumulator.step({
      async step() {
        throw new Error('optimizer step failed');
      },
    }, { training: { optimizer: {} } }),
    /optimizer step failed/
  );
  assert.equal(accumulator.microstepCount, 0);
  assert.equal(accumulator.ready, false);
  assert.equal(accumulator.entries.length, 0);
  await accumulator.accumulate([{
    name: 'layers.0.mlp.gate_proj.lora_A',
    parameter,
    gradient: gradient1,
  }]);
  await accumulator.accumulate([{
    name: 'layers.0.mlp.gate_proj.lora_A',
    parameter,
    gradient: gradient2,
  }]);
  let optimizerCalls = 0;
  const optimizerMetrics = await accumulator.step({
    async step(parameters, gradients) {
      optimizerCalls += 1;
      assert.deepEqual(parameters, [parameter]);
      assert.ok(gradients.get(parameter));
      return { optimizer_ms: 1 };
    },
  }, { training: { optimizer: {} } });
  assert.equal(optimizerCalls, 1);
  assert.deepEqual(optimizerMetrics, { optimizer_ms: 1 });
  assert.equal(accumulator.microstepCount, 0);
  assert.equal(accumulator.ready, false);

  releaseBuffer(gradient1Buffer);
  releaseBuffer(gradient2Buffer);
  releaseBuffer(parameterBuffer);
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ writeBufferThrowAt: 1 });
  setDevice(device, { platformConfig: null });

  const q = createExternalTensor([1], [1, 1, 1], 'q');
  const k = createExternalTensor([1], [1, 1, 1], 'k');

  await assert.rejects(
    () => buildAttentionSoftmaxCache(q, k, { seqLen: 1, numHeads: 1, headDim: 1 }),
    /writeBuffer failed at 1/
  );
  assertPoolIsClean();
  resetRuntimeState();
}

{
  const device = createFakeDevice({ writeBufferThrowAt: 2 });
  setDevice(device, { platformConfig: null });

  const q = createExternalTensor([1], [1, 1, 1], 'q');
  const k = createExternalTensor([1], [1, 1, 1], 'k');
  const v = createExternalTensor([1], [1, 1, 1], 'v');
  const gradOutput = createExternalTensor([1], [1, 1, 1], 'grad');

  await assert.rejects(
    () => attentionBackwardCpu(q, k, v, null, gradOutput, { seqLen: 1, numHeads: 1, headDim: 1 }),
    /writeBuffer failed at 2/
  );
  assertPoolIsClean();
  resetRuntimeState();
}

// Exercise the dense trainer's public resource contract with an inert GPU.
// The numerical training check runs separately on hardware.
{
  const { createTabGPTTrainer } = await import('../../src/experimental/training/tabgpt-model.js');
  const config = { B: 1, T: 2, C: 4, NH: 1, V: 8, L: 1, lr: 0.01, warmup: 1, f16: false };
  const tokens = Uint32Array.of(1, 2);
  const device = createFakeDevice();
  for (const invalid of [
    { C: 3 }, { NH: 3 }, { B: 0 }, { f16: true }, { warmup: -1 },
    { lr: 1e100 }, { T: 1e9 }, { L: Number.MAX_SAFE_INTEGER },
  ]) {
    await assert.rejects(createTabGPTTrainer(device, { ...config, ...invalid }), RangeError);
  }
  assert.equal(device.createdBuffers.length, 0);
  const trainer = await createTabGPTTrainer(device, config);
  const held = trainer.memory.ownedBufferBytes;
  assert.ok(held > 0);
  await assert.rejects(trainer.readParameter('missing'), /Unknown TabGPT parameter/);
  await assert.rejects(trainer.trainStep(Uint32Array.of(9, 1), tokens), /vocabulary/);
  await assert.rejects(trainer.trainStep(tokens, Uint32Array.of(1)), /2 token IDs/);
  assert.equal(trainer.step, 0);
  const allWeights = new Map();
  for (const name of trainer.parameterNames) allWeights.set(name, await trainer.readParameter(name));
  assert.equal(trainer.memory.ownedBufferBytes, held);
  allWeights.get('wte')[0] = 0.75;
  const imported = await createTabGPTTrainer(device, config, allWeights);
  assert.deepEqual(await imported.readParameter('wte'), allWeights.get('wte'));
  imported.destroy();
  allWeights.get('wte')[0] = NaN;
  await assert.rejects(createTabGPTTrainer(device, config, allWeights), /finite FP32 weights for wte/);

  const readback = device.createdBuffers.find(buffer => buffer.label === 'tabgpt.loss-readback');
  const gate = Promise.withResolvers();
  readback.mapAsync = () => gate.promise;
  const ongoing = trainer.trainStep(tokens, tokens);
  await assert.rejects(trainer.evaluate(tokens, tokens), /busy/);
  await assert.rejects(trainer.trainStep(tokens, tokens), /busy/);
  await assert.rejects(trainer.readParameter('wte'), /busy/);
  assert.throws(() => trainer.destroy(), /outstanding/);
  gate.resolve();
  await ongoing;
  assert.equal(trainer.step, 1);
  await trainer.evaluate(tokens, tokens);
  assert.equal(trainer.step, 1);

  // Simulate a lost-device readback after the optimizer was submitted. Its
  // outcome cannot be recovered by repeating the step on the same instance.
  readback.mapAsync = async () => { throw new Error('lost device'); };
  await assert.rejects(trainer.trainStep(tokens, tokens), /lost device/);
  assert.equal(trainer.step, 1);
  assert.equal(trainer.memory.ownedBufferBytes, 0);
  await assert.rejects(trainer.trainStep(tokens, tokens), /destroyed/);
  trainer.destroy();
  assert.ok(device.createdBuffers.every(buffer => buffer.destroyed));

  const smallGrid = createFakeDevice();
  smallGrid.limits.maxComputeWorkgroupsPerDimension = 2;
  await assert.rejects(createTabGPTTrainer(smallGrid, { ...config, V: 8192 }), /workgroups/);
  assert.ok(smallGrid.createdBuffers.every(buffer => buffer.destroyed));

  const nonfiniteDevice = createFakeDevice();
  const nonfinite = await createTabGPTTrainer(nonfiniteDevice, config);
  const losses = nonfiniteDevice.createdBuffers.find(buffer => buffer.label === 'tabgpt.token-losses');
  new Float32Array(losses.ensureBytes().buffer).fill(NaN);
  await assert.rejects(nonfinite.trainStep(tokens, tokens), /nonfinite loss at step 1/);
  assert.equal(nonfinite.step, 0);
  assert.equal(nonfinite.memory.ownedBufferBytes, 0);

  for (const options of [{ createBindGroupThrowAt: 3 }, { validationFailure: true }]) {
    const failingDevice = createFakeDevice(options);
    await assert.rejects(createTabGPTTrainer(failingDevice, config), /createBindGroup failed|bad binding/);
    assert.ok(failingDevice.createdBuffers.every(buffer => buffer.destroyed));
  }
}

console.log('runtime-cleanup.test: ok');
