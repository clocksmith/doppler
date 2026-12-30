import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { readFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { extractArchitecture } from '../../src/converter/artifact-identity.js';

import {
  buildRefreshRawConfig,
  extractSourceQuantization,
  rebuildArtifactIdentityForRefresh,
} from '../../tools/refresh-converted-manifest.js';

{
  assert.equal(
    extractSourceQuantization({
      quantizationInfo: {
        weights: 'q4k',
      },
    }),
    'q4k'
  );
  assert.equal(
    extractSourceQuantization({
      quantization: 'F16',
    }),
    'F16'
  );
  assert.equal(extractSourceQuantization({}), '');
}

{
  const rawConfig = buildRefreshRawConfig({
    config: {},
    modelType: 'transformer',
    inference: {
      layerPattern: {
        layerTypes: ['attention', 'ffn'],
      },
    },
  });
  assert.equal(rawConfig.model_type, 'transformer');
  assert.deepEqual(rawConfig.layer_types, ['attention', 'ffn']);
}

{
  // Text-only manifests intentionally omit the raw multimodal source config.
  // An explicit source preserves family semantics instead of inferring them
  // from the generic transformer pipeline kind.
  const source = JSON.parse(await readFile(new URL('../../artifacts/qwen38-flash-next-20261013/source/config.json', import.meta.url)));
  const manifest = { modelType: 'transformer', architecture: extractArchitecture(source) };
  const raw = buildRefreshRawConfig(manifest, source);
  assert.equal(raw.model_type, source.model_type);
  assert.deepEqual(raw.text_config, source.text_config);
  assert.equal(manifest.config, undefined);
  const wrongSource = structuredClone(source);
  wrongSource.text_config.hidden_size++;
  assert.throws(() => buildRefreshRawConfig(manifest, wrongSource), /architecture.hiddenSize disagrees/);
  assert.throws(() => buildRefreshRawConfig(manifest, {}), /non-empty model_type/);
}

{
  const manifest = { modelId: 'model', modelType: 'transformer', hashAlgorithm: 'sha256',
    artifactIdentity: { sourceCheckpointId: 'source', sourceRevision: 'pinned',
      weightCapsuleHash: 'sha256:' + '1'.repeat(64), weightCapsuleId: 'weights',
      shardSetHash: 'sha256:' + '2'.repeat(64), manifestVariantId: 'stale' } };
  const config = { manifest: { artifactIdentity: { sourceCheckpointId: 'source' } } };
  const plan = { modelType: 'transformer', manifestInference: { execution: { kernels: { gate: 'sigmoid' } } } };
  const first = await rebuildArtifactIdentityForRefresh(manifest, config, config, plan, 'recipe.json');
  assert.notEqual(first.manifestVariantId, 'stale');
  assert.equal(first.weightCapsuleHash, manifest.artifactIdentity.weightCapsuleHash);
  assert.equal(first.sourceRevision, 'pinned');
  const changed = structuredClone(plan);
  changed.manifestInference.execution.kernels.gate = 'silu';
  const second = await rebuildArtifactIdentityForRefresh(manifest, config, config, changed, 'recipe.json');
  assert.notEqual(first.manifestVariantId, second.manifestVariantId);
}

{
  const source = {
    model_type: 'lfm2', num_hidden_layers: 16, hidden_size: 2048, intermediate_size: 12288,
    num_attention_heads: 32, num_key_value_heads: 8, vocab_size: 65536, max_position_embeddings: 128000,
    block_auto_adjust_ff_dim: true, block_ffn_dim_multiplier: 1, block_multiple_of: 256,
  };
  const manifest = { modelType: 'transformer', architecture: { ...extractArchitecture(source), intermediateSize: 8192 } };
  assert.deepEqual(buildRefreshRawConfig(manifest, source), source);
  assert.equal(extractArchitecture(source).intermediateSize, 8192);
  assert.equal(extractArchitecture({ ...source, block_ffn_dim_multiplier: 1.05 }).intermediateSize, 8704);
  assert.equal(extractArchitecture({ ...source, intermediate_size: 12300, block_ffn_dim_multiplier: null }).intermediateSize, 8200);
  assert.equal(extractArchitecture({ ...source, block_auto_adjust_ff_dim: false }).intermediateSize, 12288);
  assert.throws(() => buildRefreshRawConfig({ ...manifest, architecture: { ...manifest.architecture, intermediateSize: 7936 } }, source), /architecture.intermediateSize disagrees/);
  assert.throws(() => extractArchitecture({ ...source, block_multiple_of: 0 }), /block_multiple_of/);
  assert.throws(() => extractArchitecture({ ...source, block_ffn_dim_multiplier: -1 }), /block_ffn_dim_multiplier/);
  assert.throws(() => extractArchitecture({ ...source, block_ffn_dim_multiplier: undefined }), /block_ffn_dim_multiplier/);
  assert.throws(() => extractArchitecture({ ...source, intermediate_size: 1, block_ffn_dim_multiplier: null }), /adjusted intermediate_size/);
}

{
  // End-to-end CLI refresh checks for linearNormGateActivation handling.
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
  const tool = path.join(root, 'tools', 'refresh-converted-manifest.js');
  const baseManifest = JSON.parse(await readFile(path.join(root, 'models', 'local', 'qwen-3-5-0-8b-q4k-ehaf16', 'manifest.json'), 'utf8'));
  const baseRecipe = JSON.parse(await readFile(path.join(root, 'src', 'config', 'conversion', 'qwen3', 'qwen-3-5-0-8b-q4k-ehaf16.json'), 'utf8'));
  const baseSource = JSON.parse(await readFile(path.join(root, 'artifacts', 'qwen35-08b-capsule-intake-20261012', 'source', 'config.json'), 'utf8'));
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'doppler-refresh-norm-gate-'));

  const shardBytes = Buffer.alloc(80, 1);
  const shardHash = createHash('sha256').update(shardBytes).digest('hex');

  function makeFixtureManifest(activation) {
    const manifest = structuredClone(baseManifest);
    delete manifest.config;
    delete manifest.integrityExtensions;
    if (activation === undefined) {
      delete manifest.inference.normalization.linearNormGateActivation;
    } else {
      manifest.inference.normalization.linearNormGateActivation = activation;
    }
    manifest.totalSize = shardBytes.byteLength;
    manifest.shards = [{
      index: 0,
      filename: 'shard_00000.bin',
      size: shardBytes.byteLength,
      hash: shardHash,
      offset: 0,
    }];
    manifest.tensors = {
      'model.language_model.embed_tokens.weight': {
        shard: 0, offset: 0, size: 16, shape: [2, 4], dtype: 'F16', role: 'embedding', group: 'embed',
      },
      'model.language_model.layers.0.linear_attn.in_proj_qkv.weight': {
        shard: 0, offset: 16, size: 16, shape: [2, 4], dtype: 'Q4_K_M', role: 'matmul', group: 'layer.0', layout: 'row',
      },
      'model.language_model.layers.0.post_attention_layernorm.weight': {
        shard: 0, offset: 32, size: 16, shape: [8], dtype: 'F16', role: 'norm', group: 'layer.0',
      },
      'model.visual.blocks.0.attn.proj.bias': {
        shard: 0, offset: 48, size: 16, shape: [8], dtype: 'F16', role: 'vision', group: 'vision',
      },
      'model.language_model.lm_head.weight': {
        shard: 0, offset: 64, size: 16, shape: [2, 4], dtype: 'Q4_K_M', role: 'lm_head', group: 'head', layout: 'row',
      },
    };
    return manifest;
  }

  function runRefresh({ manifest, recipe, sourceConfig = null }) {
    const dir = fs.mkdtempSync(path.join(work, 'case-'));
    fs.writeFileSync(path.join(dir, 'shard_00000.bin'), shardBytes);
    fs.writeFileSync(path.join(dir, 'tokenizer.json'), JSON.stringify({ model: { vocab: { a: 0 } } }));
    const manifestPath = path.join(dir, 'manifest.json');
    fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));
    const recipePath = path.join(dir, 'recipe.json');
    fs.writeFileSync(recipePath, JSON.stringify(recipe, null, 2));
    const args = [tool, dir, '--config', recipePath];
    if (sourceConfig !== null) {
      const sourcePath = path.join(dir, 'source-config.json');
      fs.writeFileSync(sourcePath, JSON.stringify(sourceConfig, null, 2));
      args.push('--source-config', sourcePath);
    }
    const result = spawnSync(process.execPath, args, { cwd: root, encoding: 'utf8' });
    return {
      status: result.status,
      output: `${result.stdout}${result.stderr}`,
      written: JSON.parse(fs.readFileSync(manifestPath, 'utf8')),
    };
  }

  try {
    // (a) Manifest without linearNormGateActivation, recipe without it: refresh succeeds and output still omits the field.
    const silentRecipe = structuredClone(baseRecipe);
    delete silentRecipe.inference.normalization.linearNormGateActivation;
    const caseA = runRefresh({ manifest: makeFixtureManifest(undefined), recipe: silentRecipe });
    assert.equal(caseA.status, 0, caseA.output);
    assert.equal(
      Object.hasOwn(caseA.written.inference.normalization, 'linearNormGateActivation'),
      false,
      'refreshing a pre-field manifest with a silent recipe must not synthesize linearNormGateActivation'
    );

    // (b) Manifest says sigmoid, recipe is silent: fails with "must author".
    const caseB = runRefresh({ manifest: makeFixtureManifest('sigmoid'), recipe: silentRecipe });
    assert.notEqual(caseB.status, 0);
    assert.match(caseB.output, /must author inference\.normalization\.linearNormGateActivation="sigmoid"/);

    // (c) Manifest says silu, recipe says sigmoid: fails.
    const sigmoidRecipe = structuredClone(baseRecipe);
    sigmoidRecipe.inference.normalization.linearNormGateActivation = 'sigmoid';
    const caseC = runRefresh({ manifest: makeFixtureManifest('silu'), recipe: sigmoidRecipe });
    assert.notEqual(caseC.status, 0);
    assert.match(caseC.output, /applies silu/);

    // (d) --source-config from a sigmoid family with a silent manifest and silent recipe: source decides and fails.
    const sigmoidSource = structuredClone(baseSource);
    sigmoidSource.model_type = 'qwen4_exp';
    sigmoidSource.text_config.model_type = 'qwen4_exp_text';
    sigmoidSource.text_config.output_gate_type = 'sigmoid';
    const caseD = runRefresh({
      manifest: makeFixtureManifest(undefined),
      recipe: silentRecipe,
      sourceConfig: sigmoidSource,
    });
    assert.notEqual(caseD.status, 0);
    assert.match(caseD.output, /must author inference\.normalization\.linearNormGateActivation="sigmoid"/);
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
}

console.log('refresh-converted-manifest.test: ok');
