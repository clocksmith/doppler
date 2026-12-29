import assert from 'node:assert/strict';
import fs from 'node:fs';
import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';
import { compileExecutionV1 } from '../../src/inference/pipelines/text/execution/execution-v1.js';

const EXPECTED_KERNEL = 'matmul_f16w_f32a_tiled.wgsl';
const EXPECTED_F16_KERNEL = 'matmul_f16_tiled.wgsl';
const EXPECTED_ENTRY = 'main';
const EXPECTED_DIGEST = `sha256:${KERNEL_REF_CONTENT_DIGESTS[`${EXPECTED_KERNEL}#${EXPECTED_ENTRY}`]}`;

const ACTIVE_GEMMA4_TILED_CONFIGS = [
  {
    path: 'src/config/conversion/gemma4/gemma-4-e2b-it-q4k-ehf16-af32-int4ple.json',
    expectedPrefillOps: ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    expectedPostLayerOps: [],
    narrowToF16: false,
  },
  {
    path: 'src/config/conversion/gemma4/gemma-4-e2b-it-q4k-ehf16-af32.json',
    expectedPrefillOps: ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    expectedPostLayerOps: [],
    narrowToF16: false,
  },
  {
    path: 'src/config/conversion/gemma4/gemma-4-12b-it-text-w4a16-ct-ehf16-af16.json',
    expectedPrefillOps: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    expectedPostLayerOps: [],
    narrowToF16: true,
  },
  {
    path: 'src/config/conversion/gemma4/gemma-4-moe-q4k-ehf16-af32.json',
    expectedPrefillOps: ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    expectedPostLayerOps: ['lm_head_prefill'],
    narrowToF16: false,
  },
];

function collectSteps(section) {
  if (!section) return [];
  const out = [];
  const items = Array.isArray(section) ? section : Object.values(section);
  for (const item of items) {
    if (Array.isArray(item)) {
      if (typeof item[0] === 'string') {
        out.push(item);
      } else {
        out.push(...collectSteps(item));
      }
    } else if (item && typeof item === 'object' && Array.isArray(item.steps)) {
      out.push(...collectSteps(item.steps));
    }
  }
  return out;
}

function opsUsingKernelKey(section, kernelKey) {
  const ops = new Set();
  for (const step of collectSteps(section)) {
    if (Array.isArray(step) && step[1] === kernelKey) {
      ops.add(step[0]);
    }
  }
  return [...ops];
}

for (const spec of ACTIVE_GEMMA4_TILED_CONFIGS) {
  const config = JSON.parse(fs.readFileSync(spec.path, 'utf8'));
  const execution = config.execution;
  assert.ok(execution?.kernels?.tiled, `${spec.path}: missing execution.kernels.tiled`);
  assert.equal(execution.kernels.tiled.kernel, EXPECTED_KERNEL, `${spec.path}: tiled kernel mismatch`);
  assert.equal(execution.kernels.tiled.entry, EXPECTED_ENTRY, `${spec.path}: tiled entry mismatch`);
  assert.equal(execution.kernels.tiled.digest, EXPECTED_DIGEST, `${spec.path}: tiled digest mismatch`);

  // Decode must never reference the register-tiled prefill kernel.
  assert.deepEqual(
    opsUsingKernelKey(execution.decode, 'tiled'),
    [],
    `${spec.path}: decode unexpectedly references tiled`
  );

  // Prefill and postLayer must reference tiled on the expected projection ops.
  const prefillOps = opsUsingKernelKey(execution.prefill, 'tiled').sort();
  assert.deepEqual(
    prefillOps,
    [...spec.expectedPrefillOps].sort(),
    `${spec.path}: prefill tiled ops mismatch`
  );

  const postLayerOps = opsUsingKernelKey(execution.postLayer, 'tiled').sort();
  assert.deepEqual(
    postLayerOps,
    [...spec.expectedPostLayerOps].sort(),
    `${spec.path}: postLayer tiled ops mismatch`
  );

  // Verify the execution graph compiles cleanly under execution-v1 contract and resolves tiled steps.
  const compiled = compileExecutionV1({
    manifestInference: {
      schema: 'doppler.execution/v1',
      execution,
      session: config.session ?? null,
    },
    modelId: config.output?.modelBaseId ?? spec.path,
    numLayers: 35,
    capabilities: { hasSubgroups: true, hasF16: true, hasSubgroupsF16: true },
    ...(spec.narrowToF16
      ? {
          kernelPathPolicy: {
            mode: 'capability-aware',
            sourceScope: ['model', 'manifest'],
            allowSources: ['model', 'manifest'],
            onIncompatible: 'remap',
          },
        }
      : {}),
  });
  const prefillSteps = compiled?.resolvedSteps?.prefill ?? [];
  const decodeSteps = compiled?.resolvedSteps?.decode ?? [];
  assert.ok(prefillSteps.length > 0, `${spec.path}: compiled prefill steps empty`);

  const compiledKernel = spec.narrowToF16 ? EXPECTED_F16_KERNEL : EXPECTED_KERNEL;
  const tiledPrefillSteps = prefillSteps.filter((step) => step.kernel === compiledKernel);
  assert.ok(tiledPrefillSteps.length > 0, `${spec.path}: no compiled prefill step uses ${compiledKernel}`);
  for (const step of tiledPrefillSteps) {
    assert.equal(step.entry, EXPECTED_ENTRY, `${spec.path}: step ${step.id} entry mismatch`);
    if (!spec.narrowToF16) {
      assert.equal(step.kernelRef?.digest, EXPECTED_DIGEST, `${spec.path}: step ${step.id} digest mismatch`);
    }
  }
  const tiledDecodeSteps = decodeSteps.filter(
    (step) =>
      (step.kernel === EXPECTED_KERNEL || step.kernel === EXPECTED_F16_KERNEL) &&
      !(step.section === 'postLayer' && spec.expectedPostLayerOps.includes(step.op))
  );
  assert.deepEqual(tiledDecodeSteps, [], `${spec.path}: compiled decode unexpectedly uses tiled prefill kernel`);
}

console.log(`gemma4-tiled-prefill-routing.test: ok (${ACTIVE_GEMMA4_TILED_CONFIGS.length} configs)`);
