import assert from 'node:assert/strict';
import { loadExpert } from '../../src/loader/experts/expert-loader.js';

// Mixtral experts are separate tensors, kept by the least-recently-used cache.
// That cache needs each expert's size, which the manifest gives.
const tensor = size => ({ __dopplerFakeGPUBuffer: true, size, usage: 0, destroy() {} });
const prefix = 'layers.1.block_sparse_moe.experts.2';
const tensors = new Map([[`${prefix}.w1.weight`, tensor(100)], [`${prefix}.w3.weight`, tensor(20)], [`${prefix}.w2.weight`, tensor(3)]]);
function context(shards) {
  const stored = [];
  return { stored, manifest: { modelId: 'mixtral-fixture', shards, moeConfig: { numExperts: 8, numExpertsPerToken: 2, expertFormat: 'mixtral' },
    groups: { 'layer.1.expert.2': { shards: [0], tensors: [...tensors.keys()] } } },
  experts: new Map(), gpuBuffers: new Set(), keepF32Weights: true, tensorLocations: new Map(),
  expertCache: { get: () => null, has: () => false, put: (...entry) => stored.push(entry) },
  shardCache: { has: () => true }, async loadShard() { return new ArrayBuffer(0); },
  async loadTensor(name) { return tensors.get(name) ?? null; } };
}
const ctx = context([{ size: 4096 }]);
const weights = await loadExpert(ctx, 1, 2);
assert.equal(weights.gate, tensors.get(`${prefix}.w1.weight`));
assert.deepEqual(ctx.stored, [[1, 2, weights, 4096]]);
assert.equal(ctx.experts.size, 0, 'the cache owns the expert, so it can let go of it');
console.log('expert-loader-mixtral.test: ok');
