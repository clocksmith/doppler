import assert from 'node:assert/strict';

import { KERNEL_CONFIGS } from '../../src/config/kernel-registry-contract.js';
import { allowsKernelRemap } from '../../src/config/merge/kernel-path-policy.js';
import { describeManifestGpuNeeds } from '../../src/tooling-exports/manifest.js';

const configs = Object.values(KERNEL_CONFIGS).flatMap((variants) => Object.values(variants));
// One entry point per requirement, whose file no other entry point of the same name shares.
const kernelRequiring = (...features) => {
  const { shaderFile, entryPoint } = configs.find((config) => config.requires.join() === features.join()
    && configs.filter((other) => other.shaderFile === config.shaderFile && other.entryPoint === config.entryPoint).length === 1);
  return { kernel: shaderFile, entry: entryPoint };
};
const manifestOf = (kernels) => ({ modelId: 'model', inference: { execution: { kernels } } });

{
  const manifest = manifestOf({ a: kernelRequiring('subgroups'), b: kernelRequiring('shader-f16'), c: kernelRequiring() });
  const features = ['shader-f16', 'subgroups'];
  assert.deepEqual(describeManifestGpuNeeds(manifest), { modelId: 'model', required: features, remappable: features });
  // Partial policies fill in from the runtime default, as they do when the model loads.
  assert.deepEqual(describeManifestGpuNeeds(manifest, { kernelPathPolicy: { onIncompatible: 'error' } }).remappable, []);
  assert.deepEqual(describeManifestGpuNeeds(manifest, { kernelPathPolicy: { allowSources: ['config'] } }).remappable, []);
  assert.deepEqual(describeManifestGpuNeeds(manifest, { kernelPathPolicy: { sourceScope: ['manifest'] } }).remappable, features);
  assert.throws(() => describeManifestGpuNeeds(manifest, { kernelPathPolicy: { mode: 'other' } }), /kernelPathPolicy\.mode/);
}

{
  assert.deepEqual(describeManifestGpuNeeds(manifestOf({ a: kernelRequiring() })), { modelId: 'model', required: [], remappable: [] });
  assert.equal(describeManifestGpuNeeds({ modelId: 'no-graph' }), null);
  assert.equal(describeManifestGpuNeeds(null), null);
}

{
  const policy = { mode: 'capability-aware', sourceScope: ['manifest'], onIncompatible: 'remap' };
  assert.equal(allowsKernelRemap(policy, 'manifest'), true);
  assert.equal(allowsKernelRemap(policy, 'config'), false);
  assert.equal(allowsKernelRemap({ ...policy, mode: 'locked' }, 'manifest'), false);
  assert.equal(allowsKernelRemap({ ...policy, onIncompatible: 'error' }, 'manifest'), false);
}

console.log('manifest-gpu-needs.test: ok');
