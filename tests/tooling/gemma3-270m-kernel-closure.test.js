import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expandExecutionV1 } from '../../src/config/schema/execution/execution-v1.schema.js';
import { buildWgslClosure } from '../../src/tooling/program-bundle/wgsl-closure.js';
import { resolveMaterializedManifestFromConversionConfig } from '../../src/tooling/conversion-config-materializer.js';
import {
  createShaderSourceScope,
  getScopedShaderSource,
  runWithShaderSourceScope,
} from '../../src/gpu/kernels/shader-source-scope.js';

const repoRoot = fileURLToPath(new URL('../../', import.meta.url));
const recipePath = path.join(repoRoot, 'src/config/conversion/gemma3/gemma-3-270m-it-q4k-ehf16-af32.json');
const recipe = JSON.parse(await fs.readFile(recipePath, 'utf8'));

const REQUIRED_MECHANISM_PAIRS = [
  ['bf16_to_f32.wgsl', 'main'],
  ['dequant_f16_rowwise.wgsl', 'main'],
  ['dequant_f16_out_vec4.wgsl', 'main_vec4'],
  ['rope_precompute.wgsl', 'main'],
  ['gather_f16_vec4.wgsl', 'gather_vec4'],
  ['scale.wgsl', 'main'],
  ['scale.wgsl', 'main_inplace'],
  ['split_qkv.wgsl', 'main'],
  ['rmsnorm_qk.wgsl', 'main'],
  ['rope_qk.wgsl', 'main'],
  ['kv_cache_write_f32_to_f16.wgsl', 'main'],
  ['logit_finalize_f32.wgsl', 'main'],
  ['fused_ffn.wgsl', 'main'],
  ['fused_ffn.wgsl', 'main_multi'],
  ['fused_ffn.wgsl', 'main_batched'],
  ['fused_ffn.wgsl', 'main_f16'],
  ['fused_ffn_f16w_f32a_batched.wgsl', 'main'],
  ['rep_penalty.wgsl', 'main'],
];

const REQUIRED_FILES = [...new Set(REQUIRED_MECHANISM_PAIRS.map(([file]) => file))];

// Checked-in digests must verify directly against current WGSL sources on disk.
const expanded = expandExecutionV1(recipe.execution);
const closure = await buildWgslClosure(recipe.execution, expanded, { repoRoot });
for (const [file, entry] of REQUIRED_MECHANISM_PAIRS) {
  assert.ok(
    closure.modules.some((module) => module.file === file && module.entry === entry),
    `Gemma 3 270M Q4K Capsule closure must seal ${file}#${entry}`
  );
}

const sources = new Map(closure.modules.map((module) => [
  module.file,
  closure.packageFiles.find((file) => file.path === module.sourcePath).contents,
]));
const scope = createShaderSourceScope(sources);
await runWithShaderSourceScope(scope, async () => {
  for (const file of REQUIRED_FILES) {
    assert.ok(getScopedShaderSource(file).source.length > 0, `${file} must be sealed in Capsule scope`);
  }
});

// Materializing a manifest from the conversion config must preserve mechanismKernels.
const materialized = resolveMaterializedManifestFromConversionConfig(recipe, {
  modelId: 'gemma-3-270m-it-q4k-ehf16-af32',
  modelType: 'transformer',
  quantizationInfo: { weights: 'q4k' },
  architecture: { numLayers: 18, headDim: 256 },
  config: { model_type: 'gemma3_text' },
  tensors: {},
});
assert.deepEqual(materialized.inference.execution.mechanismKernels, recipe.execution.mechanismKernels);

// Removing a mechanism kernel must fail closed at runtime shader scope lookup.
for (const [kernelId, shaderFile] of [
  ['dequant_q4_f16', 'dequant_f16_out_vec4.wgsl'],
  ['rep_penalty', 'rep_penalty.wgsl'],
]) {
  const incomplete = structuredClone(recipe.execution);
  incomplete.mechanismKernels = incomplete.mechanismKernels.filter((id) => id !== kernelId);
  const missing = await buildWgslClosure(incomplete, expandExecutionV1(incomplete), { repoRoot });
  assert.equal(missing.modules.some((module) => module.file === shaderFile), false);
  const missingScope = createShaderSourceScope(new Map(missing.modules.map((module) => [
    module.file,
    missing.packageFiles.find((file) => file.path === module.sourcePath).contents,
  ])));
  await assert.rejects(
    runWithShaderSourceScope(missingScope, async () => getScopedShaderSource(shaderFile)),
    /outside the verified Capsule source closure/
  );
}

// Corrupting a mechanism kernel digest must fail closed during closure export.
const stale = structuredClone(recipe.execution);
stale.kernels.dequant_q4_f16.digest = `sha256:${'0'.repeat(64)}`;
await assert.rejects(
  buildWgslClosure(stale, expandExecutionV1(stale), { repoRoot }),
  /kernel digest mismatch/
);

console.log('gemma3-270m-kernel-closure.test: passed (source closure, not hardware evidence)');
