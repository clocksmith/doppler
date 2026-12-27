import { canonicalizeLegacyEnumValues } from '../../config/legacy-enum-values.js';
import { readManifestFormat } from '../../config/manifest-format.js';
import { InferencePipeline, EmbeddingPipeline } from './text/pipeline.js';
export * from './text/pipeline.js';
import { createInitializedPipeline } from './factory.js';
import { registerPipeline, getPipelineFactory, normalizeModelType } from './registry.js';
import { resolvePipelineRegistries } from './shader-scoped-pipeline.js';

/** @param {import('../../config/schema/index.js').ManifestSchema} manifest
 * @param {Record<string, unknown>} contexts */
async function createTransformerPipeline(manifest, contexts = {}) {
  return createInitializedPipeline(InferencePipeline, manifest, contexts);
}

registerPipeline('transformer', createTransformerPipeline);
// Both manifest model types use this transformer lifecycle; model-specific
// geometry and execution remain explicit in the resolved manifest/config.
registerPipeline('gemma4', createTransformerPipeline);

/** @param {import('../../config/schema/index.js').ManifestSchema} manifest
 * @param {Record<string, unknown>} contexts */
async function createEmbeddingPipeline(manifest, contexts = {}) {
  return createInitializedPipeline(EmbeddingPipeline, manifest, contexts);
}

registerPipeline('embedding', createEmbeddingPipeline);

/** @param {string} modelType
 * @param {import('../../rules/rule-registry.js').RuleRegistry} ruleRegistry */
function resolveLazyPipelineModules(modelType, ruleRegistry) {
  const modules = ruleRegistry.selectRuleValue('inference', 'config', 'pipelineModules', {
    modelType,
    modelTypeLower: normalizeModelType(modelType),
  });
  if (!Array.isArray(modules)) return [];
  return modules.filter((entry) => typeof entry === 'string' && entry.length > 0);
}

/** @param {import('../../config/schema/index.js').ManifestSchema} input
 * @param {Record<string, unknown>} contexts */
export async function createPipeline(input, contexts = {}) {
  // Manifest objects (not only manifest text) written before 0.2.0 carry snake_case values;
  // they are read throughout 0.x, so canonicalize here as parseManifest does for text.
  const manifest = /** @type {import('../../config/schema/index.js').ManifestSchema} */ (
    canonicalizeLegacyEnumValues(readManifestFormat(input)));
  const { ruleRegistry, kernelRegistry } = resolvePipelineRegistries(contexts);
  const modelType = manifest?.modelType;
  if (typeof modelType !== 'string' || modelType.length === 0) {
    throw new Error('Manifest is missing modelType. Re-convert the model with modelType set.');
  }
  let factory = getPipelineFactory(modelType);

  if (!factory) {
    for (const modulePath of resolveLazyPipelineModules(modelType, ruleRegistry)) {
      await import(modulePath);
    }
    factory = getPipelineFactory(modelType);
  }

  if (!factory) {
    throw new Error(`No pipeline registered for modelType "${modelType}".`);
  }

  return factory(manifest, { ...contexts, ruleRegistry, kernelRegistry });
}
