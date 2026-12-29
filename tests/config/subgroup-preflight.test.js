import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describeSubgroupRequirements } from '../../src/tooling-exports/manifest.js';
import { assertKernelPathSubgroupRequirements } from '../../src/inference/pipelines/text/loading/model-load.js';
import { setDevice, destroyDevice } from '../../src/gpu/device.js';
import { createResidentPartitionSession } from '../../src/inference/pipelines/text/partitions/resident-partition.js';
import { createOrderedLayerPartitionPlanFromManifest, hashLayerPartitionPlan } from '../../src/partitions.js';
import { initialize, loadModel } from '../../src/inference/pipelines/text/lifecycle.js';
import { createExecutionContractSession } from '../helpers/execution-v1-fixtures.js';

const caps = (min, max, hasSubgroups = true) => ({
  hasSubgroups,
  hasF16: true,
  adapterInfo: min === undefined && max === undefined ? {} : { vendor: 'test', subgroupMinSize: min, subgroupMaxSize: max },
});

// 1. Real 35B candidate profile pins attention_prefill_query_tile_f32 + attention_decode_gqa_splitk (lanes=8).
{
  const profile = JSON.parse(readFileSync(
    new URL('../../src/config/runtime/profiles/qwen3-6-35b-a3b-q4_0-candidate.json', import.meta.url),
    'utf8'
  ));
  const kp = profile.runtime.inference.kernelPath;
  const modelConfig = {
    numLayers: 40,
    layerTypes: Array.from({ length: 40 }, (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention')),
  };
  const summary = describeSubgroupRequirements({ kernelPath: kp, modelConfig });
  assert.deepEqual(summary.subgroupPartitionLanes, [8]);
  assert.deepEqual(summary.exactSubgroupSizes, []);
  assert.deepEqual(summary.unresolvedAmbiguousSteps, []);

  // Adapter matrix for partition8:
  // 8..32, 16..32, 32..32, 32..64, and 64..64 pass; 4..32, missing range, and feature-only subgroups fail.
  for (const good of [caps(8, 32), caps(16, 32), caps(32, 32), caps(32, 64), caps(64, 64)]) {
    assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, kp, good));
  }
  for (const bad of [caps(4, 32), caps(null, null), caps(undefined, undefined), caps(32, 32, false)]) {
    assert.throws(
      () => assertKernelPathSubgroupRequirements(modelConfig, kp, bad),
      /subgroup/i
    );
  }
}

// 2. subgroupPartitionLanes=32 attention lanes kernels (prefill 64/128/256 + decode 64):
// passes 32..32, 32..64, and 64..64; fails 8..32, 16..32, missing, and no-subgroups.
{
  const modelConfig = { numLayers: 4, layerTypes: ['full_attention', 'full_attention', 'full_attention', 'full_attention'] };
  for (const lanesKp of [
    {
      id: 'prefill-lanes-128-path',
      activationDtype: 'f32',
      prefill: { steps: [{ op: 'attention', kernel: 'attention_prefill_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 128 } }] },
      decode: { steps: [] },
    },
    {
      id: 'prefill-lanes-64-path',
      activationDtype: 'f32',
      prefill: { steps: [{ op: 'attention', kernel: 'attention_prefill_lanes_head64_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 64 } }] },
      decode: { steps: [] },
    },
    {
      id: 'decode-lanes-64-path',
      activationDtype: 'f32',
      prefill: { steps: [] },
      decode: { steps: [{ op: 'attention', kernel: 'attention_decode_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 64 } }] },
    },
  ]) {
    const summary = describeSubgroupRequirements({ kernelPath: lanesKp, modelConfig });
    assert.deepEqual(summary.subgroupPartitionLanes, [32]);
    assert.deepEqual(summary.exactSubgroupSizes, []);
    assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, lanesKp, caps(32, 32)));
    assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, lanesKp, caps(32, 64)));
    assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, lanesKp, caps(64, 64)));
    for (const bad of [caps(8, 32), caps(16, 32), caps(null, null), caps(32, 32, false)]) {
      assert.throws(
        () => assertKernelPathSubgroupRequirements(modelConfig, lanesKp, bad),
        /subgroup/i
      );
    }
  }
}

// 3. Real qwen-3-5-0-8b-vulkan-subgroup8.json override tuples on fused_matmul_q4_subgroup.wgsl
// vs unresolved ambiguous constants vs valid portable lanes: null kernels.
{
  const sub8Step = {
    op: 'q_proj',
    kernel: 'fused_matmul_q4_subgroup.wgsl',
    entry: 'main',
    constants: { WORKGROUP_SIZE: 256, COLS_PER_WG: 32, THREADS_PER_COL_GEMV: 8, USE_FULL_BLOCK_FAST_PATH: true },
  };
  const sub16Step = {
    op: 'q_proj',
    kernel: 'fused_matmul_q4_subgroup.wgsl',
    entry: 'main',
    constants: { WORKGROUP_SIZE: 256, COLS_PER_WG: 16, THREADS_PER_COL_GEMV: 16, USE_FULL_BLOCK_FAST_PATH: true },
  };
  const modelConfig = { numLayers: 2, layerTypes: ['full_attention', 'full_attention'] };

  const kp8 = { id: 'sub8', activationDtype: 'f32', decode: { steps: [sub8Step] }, prefill: { steps: [] } };
  const sum8 = describeSubgroupRequirements({ kernelPath: kp8, modelConfig });
  assert.deepEqual(sum8.subgroupPartitionLanes, [8]);
  assert.deepEqual(sum8.unresolvedAmbiguousSteps, []);
  assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, kp8, caps(8, 32)));
  assert.throws(() => assertKernelPathSubgroupRequirements(modelConfig, kp8, caps(4, 32)), /8 lanes/);

  const kp16 = { id: 'sub16', activationDtype: 'f32', decode: { steps: [sub16Step] }, prefill: { steps: [] } };
  const sum16 = describeSubgroupRequirements({ kernelPath: kp16, modelConfig });
  assert.deepEqual(sum16.subgroupPartitionLanes, [16]);
  assert.deepEqual(sum16.unresolvedAmbiguousSteps, []);
  assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, kp16, caps(16, 32)));
  assert.throws(() => assertKernelPathSubgroupRequirements(modelConfig, kp16, caps(8, 32)), /16 lanes/);

  // Ambiguous constants (missing tuple, SUBGROUP_LANES alone, or THREADS_PER_COL_GEMV alone)
  // MUST surface in unresolvedAmbiguousSteps and fail closed, distinct from portable lanes: null!
  for (const ambiguousConstants of [undefined, {}, { SUBGROUP_LANES: 8 }, { THREADS_PER_COL_GEMV: 8 }]) {
    const ambKp = {
      id: 'ambiguous-matmul',
      activationDtype: 'f32',
      decode: { steps: [{ op: 'q_proj', kernel: 'fused_matmul_q4_subgroup.wgsl', entry: 'main', constants: ambiguousConstants }] },
      prefill: { steps: [] },
    };
    const sumAmb = describeSubgroupRequirements({ kernelPath: ambKp, modelConfig });
    assert.equal(sumAmb.unresolvedAmbiguousSteps.length, 1);
    assert.deepEqual(sumAmb.unresolvedAmbiguousSteps[0].candidatePartitionLanes, [1, 2, 4, 8, 16, 32]);
    assert.throws(
      () => assertKernelPathSubgroupRequirements(modelConfig, ambKp, caps(32, 32)),
      /multiple subgroup-constrained variants/
    );
  }

  // Valid portable path (lanes: null) passes even without subgroups, and ignores unselected manifest alternatives.
  const manifestWithLanes32 = {
    modelId: 'manifest-lanes32',
    inference: { execution: { kernels: { attn: { kernel: 'attention_prefill_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 128 } } } } },
  };
  assert.deepEqual(describeSubgroupRequirements({ manifest: manifestWithLanes32 }).subgroupPartitionLanes, [32]);

  const portableRemappedKp = {
    id: 'portable-remapped',
    activationDtype: 'f32',
    prefill: { steps: [{ op: 'attention', kernel: 'attention_streaming_f32.wgsl', entry: 'main' }] },
    decode: { steps: [{ op: 'q_proj', kernel: 'matmul_f32.wgsl', entry: 'main' }] },
  };
  const sumPortable = describeSubgroupRequirements({ manifest: manifestWithLanes32, kernelPath: portableRemappedKp, modelConfig });
  assert.deepEqual(sumPortable.subgroupPartitionLanes, []);
  assert.deepEqual(sumPortable.exactSubgroupSizes, []);
  assert.deepEqual(sumPortable.requirements, []);
  assert.deepEqual(sumPortable.unresolvedAmbiguousSteps, []);
  assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, portableRemappedKp, caps(undefined, undefined, false)));
}

// 4. Runtime override without manifest lanes + stage scoping (layers 0..2 linear vs layer 3 full_attention)
// including phase-specific overrides.
{
  const portableManifest = {
    modelId: 'gguf-passthrough-no-manifest-lanes',
    inference: { execution: { kernels: { norm: { kernel: 'rmsnorm.wgsl', entry: 'main' } } } },
  };
  assert.deepEqual(describeSubgroupRequirements({ manifest: portableManifest }).subgroupPartitionLanes, []);

  const modelConfig = {
    numLayers: 4,
    layerTypes: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
  };
  // Runtime override pins partition32 attention (Reploid loadOptions.runtimeConfig shape).
  const runtimeOverrideKp = {
    id: 'reploid-runtime-override',
    activationDtype: 'f32',
    prefill: { steps: [{ op: 'attention', kernel: 'attention_prefill_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 128 } }] },
    decode: { steps: [{ op: 'attention', kernel: 'attention_decode_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 64 } }] },
  };
  // Stage owning only linear_attention layers 0..2 does NOT dispatch full-attention -> passes on Intel 8..32.
  const linearStage = { layerRange: [0, 2], hasEmbedding: true, hasLmHead: false };
  assert.deepEqual(
    describeSubgroupRequirements({ manifest: portableManifest, kernelPath: runtimeOverrideKp, modelConfig, layerRange: [0, 2] }).subgroupPartitionLanes,
    []
  );
  assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, runtimeOverrideKp, caps(8, 32), linearStage));

  // Stage owning layer 3 (full_attention) FAILS on Intel 8..32!
  const attnStage = { layerRange: [3, 3], hasEmbedding: false, hasLmHead: true };
  assert.deepEqual(
    describeSubgroupRequirements({ manifest: portableManifest, kernelPath: runtimeOverrideKp, modelConfig, layerRange: [3, 3] }).subgroupPartitionLanes,
    [32]
  );
  assert.throws(() => assertKernelPathSubgroupRequirements(modelConfig, runtimeOverrideKp, caps(8, 32), attnStage), /32 lanes/);

  // Narrow-subgroup query_tile + decode_gqa_splitk path reports [8]: passes 8..32 / 16..32, fails 4..32.
  const narrowAttnKp = {
    id: 'narrow-attn-partition8',
    activationDtype: 'f32',
    prefill: { steps: [{ op: 'attention', kernel: 'attention_prefill_query_tile_f32.wgsl', entry: 'main' }] },
    decode: { steps: [{ op: 'attention', kernel: 'attention_decode_gqa_splitk.wgsl', entry: 'main' }] },
  };
  assert.deepEqual(
    describeSubgroupRequirements({ manifest: portableManifest, kernelPath: narrowAttnKp, modelConfig, layerRange: [3, 3] }).subgroupPartitionLanes,
    [8]
  );
  assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, narrowAttnKp, caps(8, 32), attnStage));
  assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, narrowAttnKp, caps(16, 32), attnStage));
  assert.throws(() => assertKernelPathSubgroupRequirements(modelConfig, narrowAttnKp, caps(4, 32), attnStage), /8 lanes/);

  // Phase-specific layerOverride on layer 3 (decode-only partition32 while prefill is portable).
  const phaseSpecificKp = {
    id: 'phase-override-l3',
    activationDtype: 'f32',
    prefill: { steps: [{ op: 'attention', kernel: 'attention_streaming_f32.wgsl', entry: 'main' }] },
    decode: { steps: [{ op: 'attention', kernel: 'attention_streaming_f32.wgsl', entry: 'main' }] },
    layerOverrides: [
      { layers: [3], decode: { steps: [{ op: 'attention', kernel: 'attention_decode_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 64 } }] } },
    ],
  };
  assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, phaseSpecificKp, caps(8, 32), linearStage));
  assert.throws(() => assertKernelPathSubgroupRequirements(modelConfig, phaseSpecificKp, caps(8, 32), attnStage), /32 lanes/);

  // Linear-attention subgroupPartitionLanes=32 kernel (HF main & GGUF main_gguf) affects linear stage 0..2, NOT full_attention stage 3..3.
  for (const entry of ['main', 'main_gguf']) {
    const linearPartitionKp = {
      id: `linear-partition-32-${entry}`,
      activationDtype: 'f32',
      prefill: { steps: [{ op: 'gated_delta_recurrent', kernel: 'gated_delta_recurrent_lanes_prefill.wgsl', entry }] },
      decode: { steps: [] },
    };
    assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, linearPartitionKp, caps(32, 32), linearStage));
    assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, linearPartitionKp, caps(32, 64), linearStage));
    assert.throws(() => assertKernelPathSubgroupRequirements(modelConfig, linearPartitionKp, caps(8, 32), linearStage), /32 lanes/);
    assert.doesNotThrow(() => assertKernelPathSubgroupRequirements(modelConfig, linearPartitionKp, caps(8, 32), attnStage));

    // Canonical layer type aliases ('gated_delta' = linear_attention, 'conv' = conv mixer, 'moe' = attention + MoE FFN).
    const aliasModelConfig = { numLayers: 3, layerTypes: ['gated_delta', 'conv', 'moe'] };
    assert.deepEqual(
      describeSubgroupRequirements({ kernelPath: runtimeOverrideKp, modelConfig: aliasModelConfig, layerRange: [0, 1] }).subgroupPartitionLanes,
      []
    );
    assert.deepEqual(
      describeSubgroupRequirements({ kernelPath: runtimeOverrideKp, modelConfig: aliasModelConfig, layerRange: [2, 2] }).subgroupPartitionLanes,
      [32]
    );
    assert.deepEqual(
      describeSubgroupRequirements({ kernelPath: linearPartitionKp, modelConfig: aliasModelConfig, layerRange: [0, 0] }).subgroupPartitionLanes,
      [32]
    );
    assert.deepEqual(
      describeSubgroupRequirements({ kernelPath: linearPartitionKp, modelConfig: aliasModelConfig, layerRange: [0, 0] }).exactSubgroupSizes,
      []
    );
    assert.deepEqual(
      describeSubgroupRequirements({ kernelPath: linearPartitionKp, modelConfig: aliasModelConfig, layerRange: [1, 2] }).subgroupPartitionLanes,
      []
    );
  }
  const aliasModelConfig = { numLayers: 3, layerTypes: ['gated_delta', 'conv', 'moe'] };
  // Regression: single 'moe' layer with a phase-specific attention override must refuse Intel 8..32.
  const moeOnlyOverrideKp = {
    id: 'moe-layer-override',
    activationDtype: 'f32',
    prefill: { steps: [{ op: 'attention', kernel: 'attention_streaming_f32.wgsl', entry: 'main' }] },
    decode: { steps: [{ op: 'attention', kernel: 'attention_streaming_f32.wgsl', entry: 'main' }] },
    layerOverrides: [
      { layers: [2], decode: { steps: [{ op: 'attention', kernel: 'attention_decode_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 64 } }] } },
    ],
  };
  assert.throws(
    () => assertKernelPathSubgroupRequirements(aliasModelConfig, moeOnlyOverrideKp, caps(8, 32)),
    /Kernel requires subgroup partitions of 32 lanes; adapter range 8\.\.32/
  );
}

// 5. Eager lifecycle + resident-partition readiness checks fail with ZERO loadWeights and ZERO prepare/warmup calls.
{
  const mockDevice = {
    features: new Set(['subgroups', 'shader-f16']),
    limits: {
      maxBufferSize: 1024 * 1024 * 1024,
      maxStorageBufferBindingSize: 512 * 1024 * 1024,
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeInvocationsPerWorkgroup: 512,
      maxComputeWorkgroupSizeX: 512,
      maxStorageBuffersPerShaderStage: 8,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    createBuffer() { return {}; },
    createBindGroup() { return {}; },
    lost: new Promise(() => {}),
    destroy() {},
  };
  setDevice(mockDevice, {
    platformConfig: null,
    adapterInfo: { vendor: 'intel', subgroupMinSize: 8, subgroupMaxSize: 32 },
  });
  try {
    // 5a. lifecycle.initialize fails at Phase 4 BEFORE loadWeights or tokenizer load!
    let loadWeightsCalls = 0;
    let storageReads = 0;
    const manifest = {
      modelId: 'intel-fail-early-fixture',
      modelType: 'transformer',
      quantization: 'Q4_0',
      eos_token_id: 2,
      architecture: {
        numLayers: 4,
        hiddenSize: 64,
        intermediateSize: 128,
        numAttentionHeads: 2,
        numKeyValueHeads: 2,
        headDim: 32,
        vocabSize: 64,
        maxSeqLen: 128,
        layerTypes: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
      },
      inference: {
        attention: { queryPreAttnScalar: 32, attentionBias: false, queryKeyNorm: false, valueNorm: false, causal: true, slidingWindow: null, attnLogitSoftcapping: null },
        normalization: { rmsNormEps: 1e-6, rmsNormWeightOffset: false, postAttentionNorm: false, preFeedforwardNorm: false, postFeedforwardNorm: false },
        ffn: { activation: 'silu', gatedActivation: true, useDoubleWideMlp: false, swigluLimit: null, branchMode: 'dense' },
        rope: { ropeTheta: 10000, ropeScalingFactor: 1, ropeScalingType: null, ropeLocalTheta: null, mropeInterleaved: false, mropeSection: null, partialRotaryFactor: null, ropeLocalPartialRotaryFactor: null, ropeFrequencyBaseDim: null, ropeLocalFrequencyBaseDim: null, yarnBetaFast: null, yarnBetaSlow: null, yarnOriginalMaxPos: null, ropeLocalYarnBetaFast: null, ropeLocalYarnBetaSlow: null, ropeLocalYarnOriginalMaxPos: null, longropeShortFactor: null, longropeLongFactor: null, longropeOriginalMaxPos: null },
        output: { finalLogitSoftcapping: null, tieWordEmbeddings: false, scaleEmbeddings: false, embeddingScale: null, logitInputScale: 1, embeddingTranspose: false, embeddingVocabSize: null, embeddingPostprocessor: null },
        layerPattern: { type: 'custom', globalPattern: null, period: null, offset: null, layerTypes: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'], residualBranchScale: 1 },
        chatTemplate: { type: null, enabled: false },
        pipeline: 'text',
        defaultKernelPath: null,
        session: createExecutionContractSession({
          compute: { defaults: { activationDtype: 'f32', mathDtype: 'f32', accumDtype: 'f32', outputDtype: 'f32' } },
          kvcache: { kvDtype: 'f32' },
        }),
      },
      shards: [{ filename: 's0.bin', size: 64 }],
      tensors: { 'token_embd.weight': { group: 'embed', shard: 0, offset: 0, size: 64, shape: [4, 4], dtype: 'F32' } },
    };
    const kp32 = {
      id: 'runtime-partition32',
      activationDtype: 'f32',
      kvDtype: 'f32',
      prefill: { steps: [{ op: 'attention', kernel: 'attention_prefill_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 128 } }] },
      decode: { steps: [{ op: 'attention', kernel: 'attention_decode_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 64 } }] },
    };
    const plan = createOrderedLayerPartitionPlanFromManifest(manifest, {
      splitLayers: [3],
      activationDtype: 'f32',
      activationPrecision: 'f32',
    });
    const fakePipeline = {
      stats: {},
      debugFlags: {},
      weights: new Map(),
      layerWeights: new Map(),
      _resetState() {},
      _resolveLayerPipeline() {},
      async _loadWeights() { loadWeightsCalls += 1; throw new Error('loadWeights must not run'); },
      async _initRoPE() {},
      async _initConvLayerStates() {},
    };
    await initialize.call(fakePipeline, {
      gpu: { device: mockDevice },
      partition: { plan, index: 1 },
      storage: {
        loadShard: async () => { storageReads += 1; throw new Error('storage must not be read'); },
        loadShardRange: async () => { storageReads += 1; throw new Error('storage must not be read'); },
      },
      runtimeConfig: {
        shared: { kernelWarmup: { warmGeneration: null } },
        inference: { kernelPath: kp32 },
      },
    });
    await assert.rejects(
      loadModel.call(fakePipeline, manifest),
      /Kernel requires subgroup partitions of 32 lanes; adapter range 8\.\.32/
    );
    assert.equal(loadWeightsCalls, 0, 'lifecycle must fail before loadWeights');
    assert.equal(storageReads, 0, 'lifecycle must fail before any shard read');

    // 5a-moe. Whole-model (partition: null) with all-'moe' layerTypes still runs attention and fails before tokenizer/loadWeights!
    const moeManifest = structuredClone(manifest);
    moeManifest.modelId = 'intel-moe-fail-early-fixture';
    moeManifest.architecture.layerTypes = ['moe', 'moe', 'moe', 'moe'];
    moeManifest.inference.layerPattern.layerTypes = ['moe', 'moe', 'moe', 'moe'];
    const fakeMoePipeline = {
      stats: {},
      debugFlags: {},
      weights: new Map(),
      layerWeights: new Map(),
      _resetState() {},
      _resolveLayerPipeline() {},
      async _loadWeights() { loadWeightsCalls += 1; throw new Error('loadWeights must not run'); },
      async _initRoPE() {},
      async _initConvLayerStates() {},
    };
    await initialize.call(fakeMoePipeline, {
      gpu: { device: mockDevice },
      partition: null,
      storage: {
        loadShard: async () => { storageReads += 1; throw new Error('storage must not be read'); },
        loadShardRange: async () => { storageReads += 1; throw new Error('storage must not be read'); },
      },
      runtimeConfig: {
        shared: { kernelWarmup: { warmGeneration: null } },
        inference: { kernelPath: kp32 },
      },
    });
    await assert.rejects(
      loadModel.call(fakeMoePipeline, moeManifest),
      /Kernel requires subgroup partitions of 32 lanes; adapter range 8\.\.32/
    );
    const singleMoeManifest = structuredClone(manifest);
    singleMoeManifest.modelId = 'intel-single-moe-override-fixture';
    singleMoeManifest.architecture.layerTypes = ['linear_attention', 'conv', 'linear_attention', 'moe'];
    singleMoeManifest.inference.layerPattern.layerTypes = ['linear_attention', 'conv', 'linear_attention', 'moe'];
    const singleMoeOverrideKp = {
      id: 'single-moe-phase-override',
      activationDtype: 'f32',
      kvDtype: 'f32',
      prefill: { steps: [{ op: 'attention', kernel: 'attention_streaming_f32.wgsl', entry: 'main' }] },
      decode: { steps: [{ op: 'attention', kernel: 'attention_streaming_f32.wgsl', entry: 'main' }] },
      layerOverrides: [
        { layers: [3], decode: { steps: [{ op: 'attention', kernel: 'attention_decode_lanes_f16kv.wgsl', entry: 'main', constants: { HEAD_DIM: 64 } }] } },
      ],
    };
    await initialize.call(fakeMoePipeline, {
      gpu: { device: mockDevice },
      partition: null,
      storage: {
        loadShard: async () => { storageReads += 1; throw new Error('storage must not be read'); },
        loadShardRange: async () => { storageReads += 1; throw new Error('storage must not be read'); },
      },
      runtimeConfig: {
        shared: { kernelWarmup: { warmGeneration: null } },
        inference: { kernelPath: singleMoeOverrideKp },
      },
    });
    await assert.rejects(
      loadModel.call(fakeMoePipeline, singleMoeManifest),
      /Kernel requires subgroup partitions of 32 lanes; adapter range 8\.\.32/
    );
    assert.equal(loadWeightsCalls, 0, 'whole-model moe lifecycle must fail before loadWeights');
    assert.equal(storageReads, 0, 'whole-model moe lifecycle must fail before any shard read');

    // 5b. createResidentPartitionSession rechecks active kernelPath ONCE before prepare/warmup.
    const planId = hashLayerPartitionPlan(plan);
    let prepareTouched = false;
    const allocation = {
      model: { id: manifest.modelId, identity: 'id-1' },
      plan,
      planId,
      index: 1,
      generation: { maxTokens: 4, maxSeqLen: 64, temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1 },
      limits: { maxAttempts: 1, maxConcurrentAttempts: 1, maxPromptTokens: 16, maxActivationBytes: 4096, maxPreparationMs: 5000 },
    };
    const fakeOwner = {
      useGPU: true,
      gpuContext: { device: mockDevice },
      modelPartition: { plan, index: 1 },
      modelConfig: {
        numLayers: 4,
        hiddenSize: 64,
        vocabSize: 64,
        useMoE: false,
        numKvSharedLayers: 0,
        hiddenSizePerLayerInput: null,
        decodeStrategy: 'incremental',
        causalAttention: true,
        layerTypes: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
      },
      runtimeConfig: {
        shared: { kernelWarmup: { warmGeneration: null } },
        inference: { session: { usePostFfnNextInputRMSNormPairFusion: false } },
      },
      resolvedRuntimeSession: { runtime: { session: { intermediatePrecision: 'f32' } } },
      executionPlanState: {
        primaryPlan: { id: 'primary', activationDtype: 'f32', finitenessGuardEnabled: false, kernelPath: kp32 },
      },
      resolvedKernelPath: kp32,
      kvCache: { destroy() { prepareTouched = true; } },
      dopplerLoader: { gpuBuffers: [] },
    };
    await assert.rejects(
      createResidentPartitionSession(fakeOwner, allocation, {}, async () => {}, new AbortController().signal),
      /Kernel requires subgroup partitions of 32 lanes; adapter range 8\.\.32/
    );
    assert.equal(prepareTouched, false, 'resident session must reject before readiness/cleanup');
  } finally {
    destroyDevice();
  }
}

console.log('subgroup-preflight.test: ok');
