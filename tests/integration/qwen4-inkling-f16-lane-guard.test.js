import assert from 'node:assert/strict';
import fs from 'node:fs';

const { compileExecutionV1 } = await import('../../src/inference/pipelines/text/execution/execution-v1.js');

// Contract: Qwen 4 35B A3B and Inkling 2 Mini have no f16 activation lane. An f16
// request against their af32 manifests must fail closed at plan compile, even under
// capability-aware remap, instead of compiling the generic narrowed plan that the
// hyper-connection, MoE and fixed-loop executors cannot run. f32 requests still compile.

function readJson(relativePath) {
  return JSON.parse(fs.readFileSync(new URL(relativePath, import.meta.url), 'utf8'));
}

const qwen4 = readJson('../../src/config/conversion/qwen3/qwen-4-35b-a3b-text-q4k-ehf16-af32.json');
const cases = [
  { config: qwen4, headDim: 256 },
  // The same execution with its lookup table packed to 4 bits by tools/quantize-ngram-table.js.
  { config: { ...qwen4, output: { ...qwen4.output, modelBaseId: 'qwen-4-35b-a3b-text-q4k-ehf16-af32-q40ple' } }, headDim: 256 },
  { config: readJson('../../src/config/conversion/inkling2/inkling-2-mini-text-nvfp4-mxfp8.json'), headDim: 128 },
];
const f16 = { activationDtype: 'f16', mathDtype: 'f16', accumDtype: 'f16', outputDtype: 'f16' };
const remapPolicy = {
  mode: 'capability-aware', sourceScope: ['manifest'], allowSources: ['manifest'], onIncompatible: 'remap',
};

function compile(config, headDim, runtimeSession) {
  return compileExecutionV1({
    manifestInference: {
      schema: 'doppler.execution/v1',
      session: config.session,
      layerPattern: config.inference.layerPattern,
      execution: config.execution,
    },
    modelId: config.output.modelBaseId,
    numLayers: config.inference.layerPattern.layerTypes.length,
    headDim,
    runtimeSession,
    kernelPathPolicy: remapPolicy,
    capabilities: { hasSubgroups: true, hasF16: true, maxWorkgroupStorageSize: 32768 },
    platform: { id: 'generic', vendor: 'nvidia', architecture: 'ampere' },
  });
}

for (const { config, headDim } of cases) {
  const modelId = config.output.modelBaseId;
  assert.equal(config.session.compute.defaults.activationDtype, 'f32', `${modelId} reference stays af32`);
  assert.deepEqual(compile(config, headDim, undefined).appliedTransforms, [], `${modelId} af32 compiles unchanged`);
  assert.throws(
    () => compile(config, headDim, { ...config.session, compute: { defaults: f16 } }),
    /lane mismatch/,
    `${modelId} must not compile an f16 activation plan`
  );
}

console.log('qwen4-inkling-f16-lane-guard.test: ok');
