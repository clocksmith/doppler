import { KERNEL_CONFIGS } from '../config/kernel-registry-contract.js';
import { allowsKernelRemap, mergeKernelPathPolicy } from '../config/merge/kernel-path-policy.js';
import { DEFAULT_RUNTIME_CONFIG } from '../config/schema/runtime/doppler.schema.js';
import rules from '../rules/inference/capability-transforms.rules.json' with { type: 'json' };
export { describeSubgroupRequirements } from '../gpu/kernels/kernel-geometry.js';

/** @type {Record<string, string>} */
const FEATURE_OF_CAPABILITY = { hasF16: 'shader-f16', hasSubgroups: 'subgroups' };

/** @type {Map<string, string[]> | null} The features each WGSL entry point requires, by `file#entry`. */
let requiredFeatures = null;
function readRequiredFeatures() {
  if (requiredFeatures) return requiredFeatures;
  requiredFeatures = new Map();
  for (const variants of Object.values(KERNEL_CONFIGS)) {
    for (const { shaderFile, entryPoint, requires } of Object.values(variants)) {
      const key = `${shaderFile}#${entryPoint}`;
      requiredFeatures.set(key, [...(requiredFeatures.get(key) ?? []), ...requires]);
    }
  }
  return requiredFeatures;
}

/** @type {Set<string>} The features a hardware-compatibility transform can do without. */
const REPLACEABLE_FEATURES = new Set(rules.capabilityTransforms
  .filter((rule) => rule.kind === 'hardware-compatibility' && rule.transforms.length > 0)
  .flatMap((rule) => Object.entries(FEATURE_OF_CAPABILITY)
    .filter(([capability]) => /** @type {Record<string, unknown>} */ (rule.match)[capability] === false)
    .map(([, feature]) => feature)));

/** @type {typeof import('./manifest-gpu-needs.js').describeManifestGpuNeeds} */
export function describeManifestGpuNeeds(manifest, { kernelPathPolicy = null } = {}) {
  const graph = manifest?.inference?.execution?.kernels;
  if (!graph || typeof graph !== 'object') return null;
  const features = readRequiredFeatures();
  const required = [...new Set(Object.values(graph)
    .flatMap((node) => features.get(`${node?.kernel}#${node?.entry ?? 'main'}`) ?? []))].sort();
  const policy = mergeKernelPathPolicy(DEFAULT_RUNTIME_CONFIG.inference.kernelPathPolicy, kernelPathPolicy ?? undefined);
  return {
    modelId: manifest.modelId ?? null,
    required,
    remappable: allowsKernelRemap(policy, 'manifest') ? required.filter((feature) => REPLACEABLE_FEATURES.has(feature)) : [],
  };
}
