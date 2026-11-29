import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  resolveInkling2LoopSchedule,
  resolveInkling2LayerAttentionTypes,
  buildInkling2ExecutionSchedule,
  mapInkling2SourceTensor,
  validateInkling2SourceHeader,
  assertSupportedInkling2LoopConversion,
} from '../../src/converter/inkling2-loop-source.js';
import { forgeInkling2SourceTruth } from '../../src/converter/inkling2-source-truth.js';
import { extractArchitecture } from '../../src/converter/artifact-identity.js';
import { resolveConversionPlan } from '../../src/converter/conversion-plan.js';
import { convertModel } from '../../src/converter/core.js';
import { transformTensorBytes } from '../../src/converter/tensor-transform.js';
import { mergeInkling2MessageQueries } from '../../src/loader/inkling2-loop-loader.js';
import { validateModelIRV2 } from '../../src/config/model-ir-v2.js';
import { compileExecutionSchedule } from '../../src/config/schema/execution/execution-schedule.schema.js';

const pinned = JSON.parse(
  readFileSync(new URL('../fixtures/inkling2-mini/official-source-metadata.json', import.meta.url), 'utf8')
);
const conversionAsset = JSON.parse(
  readFileSync(new URL('../../src/config/conversion/inkling2/inkling-2-mini-text-nvfp4-mxfp8.json', import.meta.url), 'utf8')
);

// 1. Attention type lowering: local_layer_ids / hybrid_sliding -> sliding_attention(1024) + full_attention
const attnTypes = resolveInkling2LayerAttentionTypes(pinned.config);
assert.ok(attnTypes);
assert.equal(attnTypes.slidingWindow, 1024);
assert.deepEqual(attnTypes.slotCounts, { sliding: 40, full: 8 });
assert.equal(attnTypes.weightLayerTypes.length, 24);
assert.equal(attnTypes.slotLayerTypes.length, 48);

// Explicit hybrid_sliding lowering check
const hybridLowered = resolveInkling2LayerAttentionTypes({
  ...pinned.config,
  text_config: {
    ...pinned.config.text_config,
    layer_types: pinned.config.text_config.local_layer_ids.length
      ? Array.from({ length: 24 }, (_, i) => (i % 6 === 5 ? 'full_attention' : 'hybrid_sliding'))
      : [],
  },
});
assert.deepEqual(hybridLowered.weightLayerTypes, attnTypes.weightLayerTypes);
assert.deepEqual(hybridLowered.slotCounts, { sliding: 40, full: 8 });

// 2. Compiled 48-step execution schedule matches conversion asset
const builtSchedule = buildInkling2ExecutionSchedule(pinned.config);
assert.ok(builtSchedule);
assert.equal(builtSchedule.steps.length, 48);
assert.equal(builtSchedule.slidingSlotCount, 40);
assert.equal(builtSchedule.fullSlotCount, 8);

const assetSchedule = compileExecutionSchedule(conversionAsset.inference.executionSchedule, {
  numLayers: 24,
  layerTypes: conversionAsset.inference.layerPattern.layerTypes,
  slidingWindow: conversionAsset.inference.attention.slidingWindow,
});
assert.deepEqual(assetSchedule.steps, builtSchedule.steps);
assert.equal(assetSchedule.slidingSlotCount, 40);
assert.equal(assetSchedule.fullSlotCount, 8);

// 3. Guard still rejects standard recipes, while accepting the explicit Inkling fixed-loop recipe
assert.throws(() => assertSupportedInkling2LoopConversion(pinned.config), /not yet supported/);
assert.doesNotThrow(() => assertSupportedInkling2LoopConversion(pinned.config, conversionAsset));

// 4. All 1,244 pinned official checkpoint tensors map cleanly & validate geometry + companion scales
const headerValidation = validateInkling2SourceHeader(pinned.config, pinned.tensors);
assert.equal(headerValidation.totalTensors, 1244);
assert.equal(headerValidation.textTensors, 822);
assert.equal(headerValidation.visionTensors, 422);
assert.equal(headerValidation.drafterTensors, 0);
assert.deepEqual(
  headerValidation.expertFormatByLayer,
  [...Array(20).fill('nvfp4'), ...Array(4).fill('mxfp8')]
);

// Verify critical individual mappings (offset attn_queries, unpad unembed, interleaved w13, preserved vision/drafter)
assert.equal(mapInkling2SourceTensor('model.llm.attn_res.attn_queries.0', pinned.config).targetName, 'model.layers.1.attention_input.query');
assert.equal(mapInkling2SourceTensor('model.llm.attn_res.attn_queries.22', pinned.config).targetName, 'model.layers.23.attention_input.query');
assert.equal(mapInkling2SourceTensor('model.llm.unembed.weight', pinned.config).unpadVocabRows, 200058);
assert.equal(mapInkling2SourceTensor('model.llm.layers.0.mlp.experts.w13_weight', pinned.config).rowInterleaved, true);
assert.equal(mapInkling2SourceTensor('model.visual.backbone.embeddings.class_embedding', pinned.config).lowered, false);
assert.equal(mapInkling2SourceTensor('model.mtp.layers.0.weight', pinned.config).lowered, false);

// 5. Complete missing-weight rejection: removing ANY of the 822 required LLM tensors MUST fail by name!
const missingGateWeight = { ...pinned.tensors };
delete missingGateWeight['model.llm.layers.0.mlp.gate.weight'];
assert.equal(Object.keys(missingGateWeight).length, 1243);
assert.throws(
  () => validateInkling2SourceHeader(pinned.config, missingGateWeight),
  /missing required tensor "model\.llm\.layers\.0\.mlp\.gate\.weight"/
);

const missingAmax = { ...pinned.tensors };
delete missingAmax['model.llm.layers.0.mlp.experts.w13_weight_amax'];
assert.throws(() => validateInkling2SourceHeader(pinned.config, missingAmax), /missing required tensor.*w13_weight_amax/);

const llmTensorNames = Object.keys(pinned.tensors).filter((name) => name.startsWith('model.llm.'));
assert.equal(llmTensorNames.length, 822);
for (const name of llmTensorNames) {
  const altered = { ...pinned.tensors };
  delete altered[name];
  assert.throws(
    () => validateInkling2SourceHeader(pinned.config, altered),
    new RegExp(`missing required tensor "${name.replaceAll('.', '\\.')}"`),
    `Removing ${name} must fail validation by exact tensor name`
  );
}

const badScaleDtype = {
  ...pinned.tensors,
  'model.llm.layers.20.mlp.experts.w13_weight_scale': { dtype: 'F8_E4M3', shape: [128, 2304, 72] },
};
assert.throws(() => validateInkling2SourceHeader(pinned.config, badScaleDtype), /MXFP8 expert dtype contract mismatch/);

// 6. Public converter architecture extraction, planning, and weight-byte boundary (zero download)
const arch = extractArchitecture(pinned.config, null);
assert.equal(arch.numLayers, 24);
assert.equal(arch.hiddenSize, 2304);
assert.equal(arch.vocabSize, 201024);
assert.equal(arch.maxSeqLen, 1048576);

const headerTensorList = Object.entries(pinned.tensors).map(([name, info]) => ({
  name,
  dtype: info.dtype,
  shape: info.shape,
  offset: 0,
  size: 16,
}));
const plan = resolveConversionPlan({
  rawConfig: pinned.config,
  tensors: headerTensorList,
  converterConfig: conversionAsset,
  architectureConfig: arch,
});
assert.equal(plan.modelType, 'transformer');
assert.equal(plan.manifestInference.executionSchedule.kind, 'fixed-loop');
assert.equal(plan.manifestInference.executionSchedule.weightLayers, 24);
assert.equal(plan.manifestInference.executionSchedule.executionLayers, 48);
assert.equal(plan.moeConfig.numExperts, 128);
assert.equal(plan.moeConfig.numExpertsPerToken, 8);
assert.equal(plan.moeConfig.expertFormat, 'inkling2-packed');

// Control: standard non-loop recipe still hits the explicit fixed-loop rejection guard
const nonLoopRecipe = { ...conversionAsset, inference: { ...conversionAsset.inference, executionSchedule: null } };
assert.throws(
  () => resolveConversionPlan({ rawConfig: pinned.config, tensors: headerTensorList, converterConfig: nonLoopRecipe }),
  /not yet supported \(24 stored layers, 48 applications\)/
);

// convertModel reaches the exact point where it requests weight bytes (and rejects truncated reads)
let requestedTensor = null;
await assert.rejects(
  () => convertModel(
    { config: pinned.config, tensors: headerTensorList, modelType: 'transformer' },
    {
      async readTensorData(tensor) {
        requestedTensor = tensor.name;
        return new ArrayBuffer(0);
      },
      async writeShard() {},
      async writeManifest() {},
    },
    { converterConfig: conversionAsset, quantizationInfo: plan.quantizationInfo, shardSize: 64 * 1024 * 1024 }
  ),
  /Missing or truncated source weight bytes/
);
assert.ok(requestedTensor && requestedTensor.startsWith('model.llm.'), `Expected weight read for text tensor, got ${requestedTensor}`);

// End-to-end public CLI convert against synthetic header-only safetensors (intact vs missing gate.weight)
function buildHeaderOnlySafetensors(tensorMap) {
  const headerObj = { __metadata__: { format: 'pt' } };
  let offset = 0;
  const dtypeBytes = { F32: 4, BF16: 2, F16: 2, U8: 1, F8_E4M3: 1 };
  for (const [name, info] of Object.entries(tensorMap)) {
    const elems = info.shape.reduce((a, b) => a * b, 1);
    const bytes = elems * (dtypeBytes[info.dtype] ?? 2);
    headerObj[name] = { dtype: info.dtype, shape: info.shape, data_offsets: [offset, offset + bytes] };
    offset += bytes;
  }
  const jsonBytes = Buffer.from(JSON.stringify(headerObj), 'utf8');
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(jsonBytes.byteLength), 0);
  return Buffer.concat([lenBuf, jsonBytes]);
}

const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'doppler-inkling2-cli-'));
try {
  const intactIn = path.join(tmpDir, 'intact-in');
  const intactOut = path.join(tmpDir, 'intact-out');
  const brokenIn = path.join(tmpDir, 'broken-in');
  const brokenOut = path.join(tmpDir, 'broken-out');
  for (const d of [intactIn, intactOut, brokenIn, brokenOut]) mkdirSync(d, { recursive: true });

  writeFileSync(path.join(intactIn, 'config.json'), JSON.stringify(pinned.config));
  writeFileSync(path.join(intactIn, 'model.safetensors'), buildHeaderOnlySafetensors(pinned.tensors));
  const intactPayload = path.join(tmpDir, 'intact-payload.json');
  writeFileSync(intactPayload, JSON.stringify({
    request: { inputDir: intactIn, convertPayload: { outputDir: intactOut, converterConfig: conversionAsset } },
  }));
  const intactRun = spawnSync(process.execPath, ['src/cli/doppler-cli.js', 'convert', '--config', intactPayload], {
    cwd: new URL('../../', import.meta.url),
    encoding: 'utf8',
  });
  const intactCliOut = JSON.parse(intactRun.stdout);
  assert.equal(intactCliOut.ok, false);
  assert.match(intactCliOut.error.message, /Missing or truncated source weight bytes for "model\.llm\./);

  writeFileSync(path.join(brokenIn, 'config.json'), JSON.stringify(pinned.config));
  writeFileSync(path.join(brokenIn, 'model.safetensors'), buildHeaderOnlySafetensors(missingGateWeight));
  const brokenPayload = path.join(tmpDir, 'broken-payload.json');
  writeFileSync(brokenPayload, JSON.stringify({
    request: { inputDir: brokenIn, convertPayload: { outputDir: brokenOut, converterConfig: conversionAsset } },
  }));
  const brokenRun = spawnSync(process.execPath, ['src/cli/doppler-cli.js', 'convert', '--config', brokenPayload], {
    cwd: new URL('../../', import.meta.url),
    encoding: 'utf8',
  });
  const brokenCliOut = JSON.parse(brokenRun.stdout);
  assert.equal(brokenCliOut.ok, false);
  assert.match(
    brokenCliOut.error.message,
    /Inkling 2 source header is missing required tensor "model\.llm\.layers\.0\.mlp\.gate\.weight"/
  );
} finally {
  rmSync(tmpDir, { recursive: true, force: true });
}

// 7. Forge signed ModelIR v2 receipt through source-truth-forge.js & model-ir-v2.js
const { receipt } = forgeInkling2SourceTruth(pinned.config, pinned.tensors, {
  checkpointId: pinned.checkpointId,
  repository: pinned.checkpointId,
  revision: pinned.revision,
});
assert.equal(receipt.schema, 'doppler.source-truth-forge-receipt/v2');
assert.equal(validateModelIRV2(receipt.modelIR).ok, true);
assert.deepEqual(receipt.modelIR.supportScope.loweredEntryPoints, ['text.generate']);
assert.deepEqual(receipt.modelIR.supportScope.unloweredEntryPoints, ['vision.encode', 'drafter.speculate']);
assert.equal(receipt.modelIR.blockSchedules[0].blocks.length, 48);
assert.equal(receipt.unresolvedFacts.length, 2);

const sched = resolveInkling2LoopSchedule(pinned.config);
assert.equal(sched.weightLayers, 24);
assert.equal(sched.executionLayers, 48);

// 8. F32 preservation under preserveInklingPackedExperts & cross-pass message query merge
const amaxRes = transformTensorBytes(
  { name: 'model.llm.layers.0.mlp.experts.w13_weight_amax', dtype: 'F32', shape: [128] },
  new Uint8Array(128 * 4),
  {
    targetQuant: 'bf16',
    quantizationInfo: { weights: 'bf16', embeddings: 'bf16', lmHead: 'bf16' },
    preserveInklingPackedExperts: true,
  }
);
assert.equal(amaxRes.outDtype, 'F32');
assert.equal(amaxRes.tensorData.byteLength, 128 * 4);

const qm = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]); // 2 layers x [q, mlp] x H=2
const kv = new Float32Array([10, 20, 30, 40, 50, 60, 70, 80]); // 2 layers x [k, v] x H=2
const mergedMsg = mergeInkling2MessageQueries(qm, kv, 2, 2);
assert.deepEqual(
  Array.from(mergedMsg),
  [1, 2, 10, 20, 30, 40, 3, 4, 5, 6, 50, 60, 70, 80, 7, 8]
);

console.log('inkling2-source-truth.test: 1,244 pinned tensors + ModelIR v2 + conversion asset passed');
