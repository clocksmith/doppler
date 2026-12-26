import { getInferenceLayerPatternContractArtifact } from '../rules/rule-registry.js';
import { isPlainObject } from '../formats/plain-object.js';
import { validateBrowserSuiteMetrics } from "../config/schema/runtime/browser-suite-metrics.schema.js";
import { buildExecutionContractArtifact } from '../config/execution-contract-check.js';
import { buildManifestRequiredInferenceFieldsArtifact } from '../config/required-inference-fields-contract-check.js';

/** @type {typeof import('./browser-harness-contract-helpers.js').buildSuiteContractMetrics} */
export function buildSuiteContractMetrics(suite, baseMetrics, manifest) {
  const inference = /** @type {Record<string, unknown> | null} */ (manifest?.inference ?? null);
  const executionContractArtifact = buildExecutionContractArtifact(/** @type {Record<string, unknown>} */ (manifest));
  const layerPatternContractArtifact = getInferenceLayerPatternContractArtifact();
  const requiredInferenceFieldsArtifact = manifest?.modelType === 'transformer'
    && isPlainObject(inference?.attention)
    ? buildManifestRequiredInferenceFieldsArtifact(
      inference,
      `${manifest?.modelId ?? 'unknown'}.inference`
    )
    : null;
  return validateBrowserSuiteMetrics({
    ...baseMetrics,
    schemaVersion: 1,
    source: 'doppler',
    suite,
    ...(executionContractArtifact ? { executionContractArtifact } : {}),
    layerPatternContractArtifact,
    requiredInferenceFieldsArtifact,
  });
}
