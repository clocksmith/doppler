import assert from 'node:assert/strict';

const { compileExecutionV1 } = await import("../../src/inference/pipelines/text/execution/execution-v1.js");
const { nameMissingFeatures } = await import("../../src/inference/pipelines/text/execution/missing-features.js");
const { compileWeightRepresentationPlan } = await import('../../src/loader/weight-representation-plan.js');
const { getKernelConfigs } = await import('../../src/config/kernel-registry-contract.js');
const { loadJson } = await import('../../src/formats/load-json.js');

const DIGEST = 'sha256:0000000000000000000000000000000000000000000000000000000000000000';

function createSession() {
  return {
    compute: {
      defaults: {
        activationDtype: 'f32',
        mathDtype: 'f32',
        accumDtype: 'f32',
        outputDtype: 'f32',
      },
    },
    kvcache: {
      kvDtype: 'f16',
    },
  };
}

function compileHybridExecution(execution, weightDtype = null) {
  return compileExecutionV1({
    manifestInference: {
      schema: 'doppler.execution/v1',
      session: createSession(),
      layerPattern: {
        type: 'custom',
        layerTypes: ['linear_attention', 'full_attention'],
      },
      execution,
    },
    modelId: 'unit-qwen-hybrid',
    numLayers: 2,
    weightDtype,
    runtimeSession: createSession(),
    kernelPathPolicy: {
      mode: 'capability-aware',
      sourceScope: ['manifest', 'model', 'config'],
      allowSources: ['manifest', 'model', 'config'],
      onIncompatible: 'remap',
    },
  });
}

const denseHybridExecution = {
  inlineKernelPath: true,
  kernels: {
    dense_decode: {
      kernel: 'matmul_gemv_subgroup.wgsl',
      entry: 'main_multicol',
      digest: DIGEST,
    },
    dense_prefill: {
      kernel: 'matmul_f16w_f32a.wgsl',
      entry: 'main',
      digest: DIGEST,
    },
  },
  preLayer: [],
  decode: [
    ['q_proj', 'dense_decode', 'layer.{L}.self_attn.q_proj'],
    ['o_proj', 'dense_decode', 'layer.{L}.self_attn.o_proj'],
  ],
  prefill: [
    ['q_proj', 'dense_prefill', 'layer.{L}.self_attn.q_proj'],
    ['o_proj', 'dense_prefill', 'layer.{L}.self_attn.o_proj'],
  ],
  postLayer: [],
};

assert.doesNotThrow(() => compileHybridExecution(denseHybridExecution, 'q4k'),
  'The loader decodes Q4_K weights to the F16 that these kernels read.');

assert.doesNotThrow(
  () => compileHybridExecution(denseHybridExecution, 'f16'),
  'A global F16 path is safe when every stored projection weight is F16.'
);

const isolatedHybridExecution = {
  inlineKernelPath: true,
  kernels: {
    dense_decode: {
      kernel: 'matmul_gemv_subgroup.wgsl',
      entry: 'main_multicol',
      digest: DIGEST,
    },
    dense_prefill: {
      kernel: 'matmul_f16w_f32a.wgsl',
      entry: 'main',
      digest: DIGEST,
    },
    fused_decode: {
      kernel: 'fused_matmul_q4.wgsl',
      entry: 'main_multicol',
      digest: DIGEST,
    },
    fused_prefill: {
      kernel: 'fused_matmul_q4_batched.wgsl',
      entry: 'main',
      digest: DIGEST,
    },
  },
  preLayer: [],
  decode: [
    ['q_proj', 'dense_decode', 'layer.{L}.self_attn.q_proj'],
    ['o_proj', 'dense_decode', 'layer.{L}.self_attn.o_proj'],
    {
      layers: [0],
      steps: [
        ['qkv_proj', 'fused_decode', 'layer.{L}.linear_attn.in_proj_qkv'],
        ['linear_out_proj', 'fused_decode', 'layer.{L}.linear_attn.out_proj'],
      ],
    },
  ],
  prefill: [
    ['q_proj', 'dense_prefill', 'layer.{L}.self_attn.q_proj'],
    ['o_proj', 'dense_prefill', 'layer.{L}.self_attn.o_proj'],
    {
      layers: [0],
      steps: [
        ['qkv_proj', 'fused_prefill', 'layer.{L}.linear_attn.in_proj_qkv'],
        ['linear_out_proj', 'fused_prefill', 'layer.{L}.linear_attn.out_proj'],
      ],
    },
  ],
  postLayer: [],
};

assert.doesNotThrow(() => compileHybridExecution(isolatedHybridExecution));

// Native GGUF: global projection programs are judged against the declared block format.
const ggufProgram = (entry, format, bytes) => ({ kernel: 'matmul_q4_0.wgsl', entry, digest: DIGEST,
  constants: { WORKGROUP_SIZE: 128, COLS_PER_WG: 4, THREADS_PER_COL_GEMV: 32, TILE_SIZE: 16,
    BLOCK_VALUES: 32, BLOCK_BYTES: bytes, QUANT_FORMAT: format } });
const nativeHybrid = (format, bytes) => ({
  inlineKernelPath: true,
  kernels: { native_decode: ggufProgram('gemv', format, bytes), native_prefill: ggufProgram('prefill', format, bytes) },
  preLayer: [],
  decode: [['q_proj', 'native_decode', 'layer.{L}.self_attn.q_proj'], ['o_proj', 'native_decode', 'layer.{L}.self_attn.o_proj']],
  prefill: [['q_proj', 'native_prefill', 'layer.{L}.self_attn.q_proj'], ['o_proj', 'native_prefill', 'layer.{L}.self_attn.o_proj']],
  postLayer: [],
});
assert.doesNotThrow(() => compileHybridExecution(nativeHybrid(0, 18), 'q4_0'),
  'A global Q4_0 program matches Q4_0 linear-attention storage.');
assert.throws(() => compileHybridExecution(nativeHybrid(2, 34), 'q4_0'),
  /stores its weights as q4_0.*matmul_q4_0\.wgsl cannot read.*layers \[0\]/, 'A global Q8_0 program would be bound to Q4_0 linear-attention weights.');
assert.throws(() => compileHybridExecution(denseHybridExecution, 'q4_0'), /stores its weights as q4_0/,
  'GGUF blocks are not decoded for a dense kernel.');
assert.throws(() => compileHybridExecution(nativeHybrid(0, 18), 'q4k'), /stores its weights as q4k/,
  'A Q4_0 program cannot read Q4_K weights.');

const pairedHybrid = structuredClone(denseHybridExecution);
for (const key of ['dense_decode', 'dense_prefill']) pairedHybrid.kernels[key] = {
  kernel: 'matmul_paired.wgsl', entry: 'main', digest: DIGEST,
  constants: { WEIGHT_F16: false, WEIGHT_Q4K: true, SCALAR_OUTPUT: false },
};
assert.doesNotThrow(() => compileHybridExecution(pairedHybrid, 'q4k'),
  'Declared paired Q4 reads the same retained Q4 weight encoding.');
const scalarWeightHybrid = structuredClone(pairedHybrid);
scalarWeightHybrid.kernels.dense_decode.constants.WEIGHT_Q4K = false;
assert.doesNotThrow(() => compileHybridExecution(scalarWeightHybrid, 'q4k'),
  'The same shader with F32 weight constants reads the decoded weights.');
assert.throws(() => compileHybridExecution(scalarWeightHybrid, 'q4_0'), /stores its weights as q4_0/);

// A shipped Qwen 3.5 build on every kind of device: each projection is stored in the form its kernel reads.
const shipped = await loadJson('../../src/config/conversion/qwen3/qwen-3-5-0-8b-q4k-ehaf16.json', import.meta.url);
const layerTypes = ['linear_attention', 'full_attention'];
const tensors = new Map(['model.layers.0.linear_attn.in_proj_qkv.weight', 'model.layers.0.linear_attn.in_proj_z.weight',
  'model.layers.0.linear_attn.out_proj.weight', 'model.layers.1.self_attn.q_proj.weight', 'model.layers.1.self_attn.o_proj.weight',
].map((name, i) => [name, { shardIndex: 0, offset: i * 144, size: 144, shape: [1, 256], dtype: 'Q4_K_M', role: 'matmul' }]));
for (const [hasF16, hasSubgroups, dtype] of [[true, true, 'q4k'], [false, true, 'q4k'], [true, false, 'f16'], [false, false, 'f32']]) {
  const gpuCapabilities = { hasF16, hasSubgroups, adapterInfo: { vendor: 'amd', architecture: 'rdna-3' } };
  const label = `shader-f16 ${hasF16}, subgroups ${hasSubgroups}`;
  const state = compileExecutionV1({
    manifestInference: { ...shipped.inference, schema: 'doppler.execution/v1', session: shipped.session,
      execution: shipped.execution, layerPattern: { type: 'custom', layerTypes } },
    modelId: 'unit-qwen-3-5', numLayers: 2, weightDtype: 'q4k', capabilities: gpuCapabilities,
    platform: { id: 'unit', vendor: 'amd', architecture: 'rdna-3' }, runtimeSession: shipped.session,
    kernelPathPolicy: { mode: 'capability-aware', sourceScope: ['manifest', 'model', 'config'],
      allowSources: ['manifest', 'model', 'config'], onIncompatible: 'remap' },
  });
  const plan = compileWeightRepresentationPlan(tensors, { architecture: { numLayers: 2 } },
    [state.runtimeInferencePatch.kernelPath], { useFusedQ4K: true, keepF32Weights: false, q4kLayout: 'row', gpuCapabilities });
  for (const name of tensors.keys()) {
    assert.deepEqual(plan[name].dtypes, [dtype], `${name}, ${label}`);
    assert.equal(plan[name].complete, true, `${name}, ${label}`);
    for (const { variant } of plan[name].consumers) assert.equal(getKernelConfigs().matmul[variant].weightDtype, dtype, `${name}, ${label}`);
  }
}

// A refusal names the absent features with which the compile succeeds, and no others.
const refuse = (needs) => (options) => {
  if (needs.some((key) => options.capabilities[key] !== true)) throw new Error('No kernel fits.');
};
const refusal = (needs, capabilities) => {
  try { refuse(needs)({ capabilities }); } catch (error) { return nameMissingFeatures(error, { capabilities }, refuse(needs)).message; }
  return null;
};
const bare = { hasF16: false, hasSubgroups: false };
assert.match(refusal(['hasSubgroups'], bare), /^No kernel fits\. The model compiles for a device with the WebGPU "subgroups" feature, /);
assert.match(refusal(['hasF16'], bare), /with the WebGPU "shader-f16" feature, /);
assert.match(refusal(['hasF16', 'hasSubgroups'], bare), /"subgroups" and "shader-f16" features, /);
assert.equal(refusal(['neverOffered'], bare), 'No kernel fits.', 'A fault of the model is not blamed on the device.');

// The same through a real compile: a Gemma 4 build that has no plan for shader-f16 without subgroups.
const gemma = await loadJson('../../src/config/conversion/gemma4/gemma-4-12b-it-text-q4k-ehf16-af16.json', import.meta.url);
const compileGemma = (hasSubgroups) => compileExecutionV1({
  manifestInference: { ...gemma.inference, schema: 'doppler.execution/v1', session: gemma.session, execution: gemma.execution },
  modelId: 'gemma-4-12b-it-text-q4k-ehf16-af16', numLayers: 6, weightDtype: 'q4k', runtimeSession: gemma.session,
  capabilities: { hasF16: true, hasSubgroups, adapterInfo: { vendor: 'amd', architecture: 'rdna-3' } },
  platform: { id: 'unit', vendor: 'amd', architecture: 'rdna-3' },
  kernelPathPolicy: { mode: 'capability-aware', sourceScope: ['manifest', 'model', 'config'],
    allowSources: ['manifest', 'model', 'config'], onIncompatible: 'remap' },
});
assert.doesNotThrow(() => compileGemma(true));
const lines = [];
const { log: printLine } = console;
console.log = (...parts) => { lines.push(parts.join(' ')); };
try {
  assert.throws(() => compileGemma(false),
    /attention_head512_f16kv\.wgsl.*The model compiles for a device with the WebGPU "subgroups" feature, which this device does not offer\.$/);
} finally {
  console.log = printLine;
}
assert.equal(lines.filter((line) => line.includes('Capability transforms applied')).length, 1,
  'The trial compile for another device is not logged as this one.');
console.log('hybrid-linear-execution-v1-contract.test: ok');
