import { canonicalizeLegacyEnumValue } from '../legacy-enum-values.js';
import policy from "../capsule-adapters.json" with { type: 'json' };
import { assertCapsuleAdapter, validateCapsuleAdapterExecution } from './capsule-adapter-policy.js';
export { validateCapsuleAdapterExecution } from './capsule-adapter-policy.js';
import { freezeCapsuleV2 } from './capsule-v2.js';
import { normalizeCapsuleObservation } from './capsule-operation.js';
import { resolveLoRAFormatLayout } from "../lora-layouts.js";

export const CAPSULE_ADAPTER_POLICY = freezeCapsuleV2(policy);
const hash = value => /^sha256:[a-f0-9]{64}$/.test(value);


export function resolveCapsuleAdapterSet(input, { capsule, targetPlan, operation }) {
  const entries = freezeCapsuleV2(normalizeCapsuleObservation(input));
  assertCapsuleAdapter(Array.isArray(entries), 'explicit adapter set required');
  if (!entries.length) return entries;
  const declared = validateCapsuleAdapterExecution(targetPlan);
  assertCapsuleAdapter(entries.length <= declared.maxAdapters && declared.operations.includes(operation), 'adapter operation or count is not declared');
  for (const entry of entries) {
    assertCapsuleAdapter(entry.schema === 'doppler.capsule-adapter/v1' && hash(entry.identity), 'exact adapter identity required');
    // Signed declarations and adapter entries written before 0.2.0 spell the format peft_safetensors.
    assertCapsuleAdapter(declared.formats.map(canonicalizeLegacyEnumValue).includes(canonicalizeLegacyEnumValue(entry.format)), 'format outside declared execution policy');
    const layout = resolveLoRAFormatLayout(entry.format);
    assertCapsuleAdapter(entry.baseModel?.modelId === capsule.modelId && entry.baseModel.semanticRoot === capsule.semanticRoot
      && entry.baseModel.envelopeDigest === capsule.envelopeDigest && entry.baseModel.artifactClosureDigest === capsule.artifactClosureDigest,
    'exact base model mismatch');
    const manifest = entry.manifest, artifact = entry.artifact;
    assertCapsuleAdapter(manifest?.weightsLayout === undefined || manifest.weightsLayout === layout.name, 'manifest weight layout conflicts with adapter format');
    assertCapsuleAdapter(manifest?.baseModel === capsule.modelId && manifest.id === artifact?.artifactId, 'manifest model or adapter mismatch');
    assertCapsuleAdapter(artifact.role === 'lora-weights' && hash(artifact.hash) && Number.isSafeInteger(artifact.sizeBytes) && artifact.sizeBytes > 0,
      'exact adapter artifact required');
    assertCapsuleAdapter((manifest.checksum?.startsWith('sha256:') ? manifest.checksum : `sha256:${manifest.checksum}`) === artifact.hash && manifest.checksumAlgorithm === 'sha256'
      && manifest.weightsSize === artifact.sizeBytes && manifest.weightsPath === artifact.path && typeof artifact.path === 'string'
      && artifact.path.length > 0 && manifest.weightsFormat === 'safetensors'
      && !Object.hasOwn(manifest, 'tensors'), 'single verified safetensors weight artifact required');
    assertCapsuleAdapter(Number.isSafeInteger(manifest.rank) && manifest.rank > 0 && Number.isFinite(manifest.alpha) && manifest.alpha > 0
      && Array.isArray(manifest.targetModules) && manifest.targetModules.length > 0, 'explicit adapter geometry required');
  }
  assertCapsuleAdapter(new Set(entries.map(entry => entry.identity)).size === entries.length, 'duplicate adapters');
  return entries;
}
