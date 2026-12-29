import assert from 'node:assert/strict';
import {
  createLayerPartitionPlan,
  createOrderedLayerPartitionPlanFromManifest,
  resolvePartitionTensorOwnership,
} from '../../src/partitions.js';
import { executePartitionLayers } from '../../src/inference/pipelines/text/partitions/partition-execution.js';

function makeBaseManifest(overrides = {}) {
  return {
    modelId: 'partition-ownership-fixture',
    architecture: { numLayers: 24, hiddenSize: 16, vocabSize: 128 },
    inference: {
      output: { tieWordEmbeddings: false },
      hyperConnections: null,
      ngramEmbedding: null,
      ...(overrides.inference ?? {}),
    },
    tensors: overrides.tensors ?? {},
    ...(overrides.modelId ? { modelId: overrides.modelId } : {}),
    ...(overrides.architecture ? { architecture: overrides.architecture } : {}),
  };
}

// 1. qwen-4-35b-a3b shape: hyper_connection_mixer + per-layer ngram_table on Layer 1.
// With splitLayers [2, 16], only Stage 0 owns Layer 1 -> Stages 1 and 2 have requiresTokenIds: false.
{
  const manifest = makeBaseManifest({
    modelId: 'qwen-4-35b-a3b-fixture',
    inference: {
      output: { tieWordEmbeddings: false },
      hyperConnections: { streamCount: 4, streamWidth: 16 },
      ngramEmbedding: { layers: [{ decoderLayerIndex: 1 }] },
    },
    tensors: {
      'model.language_model.embed_tokens.weight': { group: 'embed' },
      'model.language_model.layers.0.self_attn.q_proj.weight': { group: 'layer.0' },
      'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight': { group: 'ngram_table' },
      'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight': { group: 'ngram_table' },
      'model.language_model.layers.2.mlp.gate_proj.weight': { group: 'layer.2' },
      'model.language_model.layers.23.mlp.down_proj.weight': { group: 'layer.23' },
      'model.language_model.hyper_connection_mixer.hc_norm.weight': { group: 'other' },
      'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight': { group: 'other' },
      'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight': { group: 'other' },
      'lm_head.weight': { group: 'head' },
    },
  });
  const planSplitAfterPle = createOrderedLayerPartitionPlanFromManifest(manifest, {
    splitLayers: [2, 16],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const ownership = resolvePartitionTensorOwnership(manifest, planSplitAfterPle);
  assert.equal(Object.getPrototypeOf(ownership.tensors), Object.prototype, 'tensors must be a plain object');
  assert.equal(ownership.tensors instanceof Map, false);
  assert.deepEqual(Object.keys(ownership.tensors), Object.keys(manifest.tensors), 'every manifest tensor must be covered');
  assert.deepEqual(ownership.tensors['model.language_model.embed_tokens.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['model.language_model.layers.0.self_attn.q_proj.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(
    ownership.tensors['model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight'],
    { owners: [0], residency: 'host-range' }
  );
  assert.deepEqual(
    ownership.tensors['model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight'],
    { owners: [0], residency: 'host-range' }
  );
  assert.deepEqual(ownership.tensors['model.language_model.layers.2.mlp.gate_proj.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['model.language_model.layers.23.mlp.down_proj.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['model.language_model.hyper_connection_mixer.hc_norm.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['model.language_model.hyper_connection_mixer.input_mix_weight_down.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['model.language_model.hyper_connection_mixer.input_mix_weight_up.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['lm_head.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.stages, [
    { stageIndex: 0, requiresTokenIds: true },
    { stageIndex: 1, requiresTokenIds: false },
    { stageIndex: 2, requiresTokenIds: false },
  ]);

  // When splitLayers[0] === 1, Layer 1 lives on Stage 1 -> Stage 1 requiresTokenIds: true, Stage 2 false.
  const planSplitBeforePle = createOrderedLayerPartitionPlanFromManifest(manifest, {
    splitLayers: [1, 16],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const ownershipBeforePle = resolvePartitionTensorOwnership(manifest, planSplitBeforePle);
  assert.deepEqual(
    ownershipBeforePle.tensors['model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight'],
    { owners: [1], residency: 'host-range' }
  );
  assert.deepEqual(ownershipBeforePle.stages, [
    { stageIndex: 0, requiresTokenIds: true },
    { stageIndex: 1, requiresTokenIds: true },
    { stageIndex: 2, requiresTokenIds: false },
  ]);
}

// 2. qwen-3-6-35b shape: GGUF blk.<n>.* tensors in group "other" + tied embeddings.
{
  const manifest = makeBaseManifest({
    modelId: 'qwen-3-6-35b-fixture',
    inference: {
      output: { tieWordEmbeddings: true },
    },
    tensors: {
      'token_embd.weight': { group: 'embed' },
      'blk.0.attn_q.weight': { group: 'other' },
      'blk.11.ffn_down_exps.weight': { group: 'other' },
      'blk.12.attn_k.weight': { group: 'other' },
      'blk.23.ffn_gate_exps.weight': { group: 'other' },
      'output_norm.weight': { group: 'head' },
    },
  });
  const plan = createOrderedLayerPartitionPlanFromManifest(manifest, {
    splitLayers: [8, 16],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const ownership = resolvePartitionTensorOwnership(manifest, plan);
  assert.deepEqual(ownership.tensors['token_embd.weight'], { owners: [0, 2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['blk.0.attn_q.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['blk.11.ffn_down_exps.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['blk.12.attn_k.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['blk.23.ffn_gate_exps.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['output_norm.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.stages, [
    { stageIndex: 0, requiresTokenIds: true },
    { stageIndex: 1, requiresTokenIds: false },
    { stageIndex: 2, requiresTokenIds: false },
  ]);

  // Also works for 2-stage v1/v2 LayerPartitionPlan.
  const legacyPlan = createLayerPartitionPlan({
    modelId: manifest.modelId,
    ...manifest.architecture,
    splitLayer: 12,
    activationDtype: 'f32',
  });
  const legacyOwnership = resolvePartitionTensorOwnership(manifest, legacyPlan);
  assert.deepEqual(legacyOwnership.tensors['token_embd.weight'], { owners: [0, 1], residency: 'gpu' });
  assert.deepEqual(legacyOwnership.tensors['blk.11.ffn_down_exps.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(legacyOwnership.tensors['blk.12.attn_k.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(legacyOwnership.stages, [
    { stageIndex: 0, requiresTokenIds: true },
    { stageIndex: 1, requiresTokenIds: false },
  ]);
}

// 2b. GGUF passthrough blk.<L>.attn_output.weight and named layers.<L>.* classified as group "head"
// must route to ownerForLayer(L), while true head tensors stay on lmHeadStage.
{
  const manifest35b = makeBaseManifest({
    modelId: 'qwen-3-6-35b-head-override-fixture',
    architecture: { numLayers: 40, hiddenSize: 16, vocabSize: 128 },
    inference: { output: { tieWordEmbeddings: false } },
    tensors: {
      'token_embd.weight': { group: 'embed' },
      'blk.3.attn_output.weight': { group: 'head' },
      'blk.13.attn_output.weight': { group: 'head' },
      'blk.14.attn_output.weight': { group: 'head' },
      'blk.28.attn_output.weight': { group: 'head' },
      'blk.29.attn_output.weight': { group: 'head' },
      'blk.39.attn_output.weight': { group: 'head' },
      'model.language_model.layers.5.self_attn.output.weight': { group: 'head' },
      'layers.19.self_attn.output.weight': { group: 'head' },
      'output.weight': { group: 'head' },
      'output_norm.weight': { group: 'head' },
      'lm_head.weight': { group: 'head' },
      'model.norm.weight': { group: 'head' },
    },
  });

  // 3-stage split [14, 29]: stage 0 = 0..13, stage 1 = 14..28, stage 2 = 29..39.
  const plan14_29 = createOrderedLayerPartitionPlanFromManifest(manifest35b, {
    splitLayers: [14, 29],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const own14_29 = resolvePartitionTensorOwnership(manifest35b, plan14_29);
  assert.deepEqual(own14_29.tensors['blk.3.attn_output.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(own14_29.tensors['blk.13.attn_output.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(own14_29.tensors['blk.14.attn_output.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(own14_29.tensors['blk.28.attn_output.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(own14_29.tensors['blk.29.attn_output.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(own14_29.tensors['blk.39.attn_output.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(own14_29.tensors['model.language_model.layers.5.self_attn.output.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(own14_29.tensors['layers.19.self_attn.output.weight'], { owners: [1], residency: 'gpu' });
  for (const headName of ['output.weight', 'output_norm.weight', 'lm_head.weight', 'model.norm.weight']) {
    assert.deepEqual(own14_29.tensors[headName], { owners: [2], residency: 'gpu' });
  }

  // 3-stage split [16, 32] on 48-layer shape: stage 0 = 0..15, stage 1 = 16..31, stage 2 = 32..47.
  const manifest48 = makeBaseManifest({
    modelId: 'qwen-3-8-head-override-fixture',
    architecture: { numLayers: 48, hiddenSize: 16, vocabSize: 128 },
    inference: { output: { tieWordEmbeddings: false } },
    tensors: {
      'token_embd.weight': { group: 'embed' },
      'blk.3.attn_output.weight': { group: 'head' },
      'blk.15.attn_output.weight': { group: 'head' },
      'blk.16.attn_output.weight': { group: 'head' },
      'blk.31.attn_output.weight': { group: 'head' },
      'blk.32.attn_output.weight': { group: 'head' },
      'blk.47.attn_output.weight': { group: 'head' },
      'output.weight': { group: 'head' },
    },
  });
  const plan16_32 = createOrderedLayerPartitionPlanFromManifest(manifest48, {
    splitLayers: [16, 32],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const own16_32 = resolvePartitionTensorOwnership(manifest48, plan16_32);
  assert.deepEqual(own16_32.tensors['blk.3.attn_output.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(own16_32.tensors['blk.15.attn_output.weight'], { owners: [0], residency: 'gpu' });
  assert.deepEqual(own16_32.tensors['blk.16.attn_output.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(own16_32.tensors['blk.31.attn_output.weight'], { owners: [1], residency: 'gpu' });
  assert.deepEqual(own16_32.tensors['blk.32.attn_output.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(own16_32.tensors['blk.47.attn_output.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(own16_32.tensors['output.weight'], { owners: [2], residency: 'gpu' });

  // Out-of-range explicit layer index in group "head" fails closed.
  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      modelId: manifest35b.modelId,
      architecture: manifest35b.architecture,
      tensors: { 'blk.99.attn_output.weight': { group: 'head' } },
    }), plan14_29),
    /outside partition plan totalLayers/
  );
  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      modelId: manifest35b.modelId,
      architecture: manifest35b.architecture,
      tensors: { 'model.layers.40.self_attn.output.weight': { group: 'head' } },
    }), plan14_29),
    /outside partition plan totalLayers/
  );
  // Malformed leading-zero, non-root blk, or repeated layer-scoped markers fail closed.
  for (const [badName, badGroup, pattern] of [
    ['blk.01.attn_output.weight', 'head', /Unrecognized layer-scoped tensor/],
    ['blk.01.layers.5.attn_output.weight', 'head', /Unrecognized layer-scoped tensor/],
    ['model.blk.3.attn_output.weight', 'head', /Unrecognized layer-scoped tensor/],
    ['blk.0.blk.5.attn_output.weight', 'head', /Unrecognized layer-scoped tensor/],
    ['blk.0.blk.5.attn_output.weight', 'other', /Unrecognized layer-scoped tensor/],
    ['model.layers.3', 'head', /Unrecognized layer-scoped tensor/],
    ['blk.3.layers.5.attn_output.weight', 'head', /repeated layer markers/],
    ['model.layers.0.layers.5.attn_output.weight', 'head', /repeated layer markers/],
    ['model.layers.0.layers.5.attn_output.weight', 'layer.0', /repeated layer markers/],
    ['model.layers.0.layers.0.attn_output.weight', 'layer.0', /repeated layer markers/],
    ['blk.3.layers.5.attn_q.weight', 'other', /repeated layer markers/],
  ]) {
    assert.throws(
      () => resolvePartitionTensorOwnership(makeBaseManifest({
        modelId: manifest35b.modelId,
        architecture: manifest35b.architecture,
        tensors: { [badName]: { group: badGroup } },
      }), plan14_29),
      pattern
    );
  }
  // Group "embed" rejects layer-scoped names instead of placing layer weights on embedOwners.
  for (const [badEmbed, pattern] of [
    ['blk.2.token_embd.weight', /cannot belong to group "embed"/],
    ['model.layers.2.embed_tokens.weight', /cannot belong to group "embed"/],
    ['blk.01.token_embd.weight', /Unrecognized layer-scoped tensor/],
  ]) {
    assert.throws(
      () => resolvePartitionTensorOwnership(makeBaseManifest({
        modelId: manifest35b.modelId,
        architecture: manifest35b.architecture,
        tensors: { [badEmbed]: { group: 'embed' } },
      }), plan14_29),
      pattern
    );
  }
  // Group "layer.M" rejects mismatched explicit layer L !== M or malformed layer-scoped names.
  for (const [badName, badGroup] of [
    ['blk.5.attn_q.weight', 'layer.4'],
    ['model.layers.5.self_attn.q_proj.weight', 'layer.4'],
  ]) {
    assert.throws(
      () => resolvePartitionTensorOwnership(makeBaseManifest({
        modelId: manifest35b.modelId,
        architecture: manifest35b.architecture,
        tensors: { [badName]: { group: badGroup } },
      }), plan14_29),
      /conflicts with group/
    );
  }
  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      modelId: manifest35b.modelId,
      architecture: manifest35b.architecture,
      tensors: { 'blk.01.attn_q.weight': { group: 'layer.1' } },
    }), plan14_29),
    /Unrecognized layer-scoped tensor/
  );
}

// 3. qwen-3-8-flash-next shape: output_hc_* in group "other" + shared unsharded ngram_table.
{
  const manifest = makeBaseManifest({
    modelId: 'qwen-3-8-flash-next-fixture',
    inference: {
      output: { tieWordEmbeddings: false },
      hyperConnections: { streamCount: 4, streamWidth: 16 },
      ngramEmbedding: { layers: [{ decoderLayerIndex: 20 }, { decoderLayerIndex: 1 }, { decoderLayerIndex: 21 }] },
    },
    tensors: {
      'token_embd.weight': { group: 'embed' },
      'per_layer_token_embd.weight': { group: 'ngram_table' },
      'output_hc_norm.weight': { group: 'other' },
      'output_hc_down.weight': { group: 'other' },
      'output_hc_up.weight': { group: 'other' },
      'output.weight': { group: 'head' },
    },
  });
  const plan = createOrderedLayerPartitionPlanFromManifest(manifest, {
    splitLayers: [8, 16],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const ownership = resolvePartitionTensorOwnership(manifest, plan);
  assert.deepEqual(ownership.tensors['per_layer_token_embd.weight'], { owners: [0, 2], residency: 'host-range' });
  assert.deepEqual(ownership.tensors['output_hc_norm.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['output_hc_down.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.tensors['output_hc_up.weight'], { owners: [2], residency: 'gpu' });
  assert.deepEqual(ownership.stages, [
    { stageIndex: 0, requiresTokenIds: true },
    { stageIndex: 1, requiresTokenIds: false },
    { stageIndex: 2, requiresTokenIds: true },
  ]);

  // Shared ngram_table fails closed when ngramEmbedding.layers is missing or empty.
  const missingNgram = makeBaseManifest({
    modelId: 'shared-ngram-missing-layers',
    inference: { output: { tieWordEmbeddings: false }, ngramEmbedding: null },
    tensors: { 'per_layer_token_embd.weight': { group: 'ngram_table' } },
  });
  const missingPlan = createOrderedLayerPartitionPlanFromManifest(missingNgram, {
    splitLayers: [12],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  assert.throws(
    () => resolvePartitionTensorOwnership(missingNgram, missingPlan),
    /requires non-empty manifest\.inference\.ngramEmbedding\.layers/
  );
}

// 4. Fail-closed checks: Inkling-2 unrecognized "other" tensors, unknown groups, out-of-range layers,
// malformed layer-scoped ngram_table, empty tensors, plan/manifest mismatch.
{
  const plan = createOrderedLayerPartitionPlanFromManifest(makeBaseManifest(), {
    splitLayers: [12],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });

  for (const name of ['model.final_input.query', 'model.message_input.query', 'mystery.weight']) {
    const inklingManifest = makeBaseManifest({
      tensors: {
        'model.embed_tokens.weight': { group: 'embed' },
        [name]: { group: 'other' },
      },
    });
    assert.throws(
      () => resolvePartitionTensorOwnership(inklingManifest, plan),
      /Unsupported partition tensor.*group "other"/
    );
  }

  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      tensors: { 'vision.patch_embed.weight': { group: 'vision' } },
    }), plan),
    /Unsupported partition tensor.*group "vision"/
  );

  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      tensors: { 'blk.24.attn_q.weight': { group: 'other' } },
    }), plan),
    /outside partition plan totalLayers/
  );

  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      tensors: { 'model.layers.24.mlp.weight': { group: 'layer.24' } },
    }), plan),
    /outside partition plan totalLayers/
  );

  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      tensors: { 'model.language_model.layers.1.ple.ple_embedding.bogus.weight': { group: 'ngram_table' } },
    }), plan),
    /Unrecognized layer-scoped ngram_table/
  );

  // Layer-scoped ngram_table must declare its decoderLayerIndex in manifest.inference.ngramEmbedding.layers
  // so tensor ownership and stages[i].requiresTokenIds can never disagree.
  {
    const sixLayerBase = {
      modelId: 'ngram-consistency-fixture',
      architecture: { numLayers: 6, hiddenSize: 16, vocabSize: 128 },
      tensors: {
        'model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_0.weight': { group: 'ngram_table' },
      },
    };
    const sixLayerPlan = createOrderedLayerPartitionPlanFromManifest(sixLayerBase, {
      splitLayers: [2, 4],
      activationDtype: 'f32',
      activationPrecision: 'f32',
    });
    for (const ngramEmbedding of [null, undefined, { layers: [] }, { layers: [{ decoderLayerIndex: 1 }] }]) {
      assert.throws(
        () => resolvePartitionTensorOwnership({
          ...sixLayerBase,
          inference: { output: { tieWordEmbeddings: false }, ngramEmbedding },
        }, sixLayerPlan),
        /undeclared ngramEmbedding layer 3/
      );
    }
    const consistent = resolvePartitionTensorOwnership({
      ...sixLayerBase,
      inference: { output: { tieWordEmbeddings: false }, ngramEmbedding: { layers: [{ decoderLayerIndex: 3 }] } },
    }, sixLayerPlan);
    assert.deepEqual(
      consistent.tensors['model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_0.weight'],
      { owners: [1], residency: 'host-range' }
    );
    assert.equal(consistent.stages[1].requiresTokenIds, true);
  }

  // Explicit non-boolean tieWordEmbeddings fails closed; omitted tieWordEmbeddings preserves tied owners.
  for (const invalidTie of ['false', 'true', null, 0, 1]) {
    assert.throws(
      () => resolvePartitionTensorOwnership(makeBaseManifest({
        inference: { output: { tieWordEmbeddings: invalidTie } },
        tensors: { 'token_embd.weight': { group: 'embed' } },
      }), plan),
      /boolean manifest\.inference\.output\.tieWordEmbeddings/
    );
  }
  const omittedTie = resolvePartitionTensorOwnership(makeBaseManifest({
    inference: { output: {} },
    tensors: { 'token_embd.weight': { group: 'embed' } },
  }), plan);
  assert.deepEqual(omittedTie.tensors['token_embd.weight'], { owners: [0, 1], residency: 'gpu' });

  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({ tensors: {} }), plan),
    /non-empty manifest\.tensors/
  );

  assert.throws(
    () => resolvePartitionTensorOwnership(makeBaseManifest({
      modelId: 'different-model',
      tensors: { 'model.embed_tokens.weight': { group: 'embed' } },
    }), plan),
    /does not match the model manifest/
  );
}

// 5. partition-execution.js narrowing: non-ngram hyper-connection stages accept omitted tokenIds
// (withheld token context), while ngram-owning stages still reject omitted tokenIds.
{
  const manifest = makeBaseManifest({
    modelId: 'hyper-token-narrowing',
    architecture: { numLayers: 4, hiddenSize: 8, vocabSize: 128 },
    inference: {
      output: { tieWordEmbeddings: false },
      hyperConnections: { streamCount: 4, streamWidth: 8 },
      ngramEmbedding: { layers: [{ decoderLayerIndex: 1 }] },
    },
    tensors: { 'model.embed_tokens.weight': { group: 'embed' } },
  });
  const signal = new AbortController().signal;

  const makeState = (plan, index) => ({
    manifest,
    useGPU: true,
    modelPartition: { plan, index },
    currentSeqLen: 0,
    kvCache: { maxSeqLen: 64 },
    modelConfig: {
      hiddenSize: 8,
      vocabSize: 128,
      useMoE: false,
      numKvSharedLayers: 0,
      hiddenSizePerLayerInput: null,
      decodeStrategy: 'incremental',
      causalAttention: true,
      layerTypes: ['full_attention', 'full_attention', 'full_attention', 'full_attention'],
      hyperConnections: { streamCount: 4, streamWidth: 8 },
      ngramEmbedding: { layers: [{ decoderLayerIndex: 1 }] },
    },
    resolvedRuntimeSession: { runtime: { session: { intermediatePrecision: 'f32' } } },
    runtimeConfig: {
      inference: { session: { usePostFfnNextInputRMSNormPairFusion: false } },
      shared: { debug: { profiler: { enabled: false } } },
    },
    executionPlanState: { primaryPlan: { activationDtype: 'f32', finitenessGuardEnabled: false } },
  });

  // Split at layer 2: Stage 1 owns layers [2, 3], NOT ngram layer 1 -> omitted tokenIds passes token validation!
  const planWithoutNgramOnStage1 = createOrderedLayerPartitionPlanFromManifest(manifest, {
    splitLayers: [2],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const stage1NoNgram = makeState(planWithoutNgramOnStage1, 1);
  // 1 token * (4 * 8) floats * 4 bytes = 128 bytes.
  const activationBytes = new Uint8Array(128);
  // Proceeds past resolvePartitionInput token validation and stops at missing dopplerLoader for hyperConnections.
  await assert.rejects(
    executePartitionLayers(stage1NoNgram, { numTokens: 1, activationBytes }, signal),
    /Resident hyper-connections require the owning loader and attempt cache/
  );
  // Explicitly supplying malformed tokenIds still fails closed.
  await assert.rejects(
    executePartitionLayers(stage1NoNgram, { numTokens: 1, tokenIds: [999], activationBytes }, signal),
    /Resident partition token IDs must match/
  );

  // Split at layer 1: Stage 1 owns layers [1, 3], INCLUDING ngram layer 1 -> omitted tokenIds MUST fail closed!
  const planWithNgramOnStage1 = createOrderedLayerPartitionPlanFromManifest(manifest, {
    splitLayers: [1],
    activationDtype: 'f32',
    activationPrecision: 'f32',
  });
  const stage1WithNgram = makeState(planWithNgramOnStage1, 1);
  await assert.rejects(
    executePartitionLayers(stage1WithNgram, { numTokens: 1, activationBytes }, signal),
    /Resident partition token IDs must match/
  );
}

console.log('partition-tensor-ownership.test: ok');
