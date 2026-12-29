import { computeCanonicalSha256 } from '../formats/canonical-hash.js';

export const LAYER_PARTITION_SCHEMA = 'doppler.layer-partition-contract/v1';
export const ACTIVATION_TENSOR_SCHEMA = 'doppler.activation-tensor/v1';
export const ORDERED_LAYER_PARTITION_SCHEMA = 'doppler.layer-partition-contract/v3';
export const PAIRED_LAYER_PARTITION_SCHEMA = 'doppler.layer-partition-contract/v2';
export const PAIRED_ACTIVATION_TENSOR_SCHEMA = 'doppler.activation-tensor/v2';
export const PARTITION_COMPARISON_SCHEMA = 'doppler.partition-comparison-contract/v1';
export const DEFAULT_NUMERICAL_TOLERANCE = 1e-4;
export const DEFAULT_COSINE_SIMILARITY_MIN = 0.9999;

const DTYPE_BYTES = Object.freeze({
  f32: 4,
  f16: 2,
  i32: 4
});

const LAYER_GROUP_PATTERN = /^layer\.(0|[1-9]\d*)$/;
const GGUF_BLK_LAYER_PATTERN = /^blk\.(0|[1-9]\d*)\./;
const CANONICAL_INDEX_PATTERN = /^(?:0|[1-9]\d*)$/;
const NGRAM_TABLE_LAYER_PATTERN = /^(?:(?:model\.decoder|model\.encoder\.language_model|model\.language_model|language_model\.model|language_model|model)\.)?(?:layers|blk)\.(0|[1-9]\d*)\.ple\.ple_embedding\.ngram_embedding\.shard_(?:0|[1-9]\d*)\.weight$/;
const LAYER_SCOPED_NAME_PATTERN = /(?:^|\.)(?:layers|blk)\./;

const FINAL_HYPER_CONNECTION_MIXER_TENSORS = Object.freeze(new Set([
  ...[
    'model.language_model.hyper_connection_mixer',
    'language_model.hyper_connection_mixer',
    'language_model.model.hyper_connection_mixer',
    'model.hyper_connection_mixer',
    'hyper_connection_mixer',
  ].flatMap(prefix => ['hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'].map(suffix => `${prefix}.${suffix}`)),
  'output_hc_norm.weight',
  'output_hc_down.weight',
  'output_hc_up.weight',
]));

/** @type {import('./layer-partition-plan.js').createLayerPartitionPlan} */
export function createLayerPartitionPlan({
  modelId,
  numLayers,
  hiddenSize,
  vocabSize,
  splitLayer = null,
  activationDtype = 'f32',
  activationPrecision,
  adapterIdentities
}) {
  if (!modelId || typeof modelId !== 'string') {
    throw new TypeError('modelId must be a non-empty string');
  }
  if (!Number.isSafeInteger(numLayers) || numLayers < 2) {
    throw new RangeError(`numLayers must be an integer >= 2; got ${numLayers}`);
  }
  if (!Number.isSafeInteger(hiddenSize) || hiddenSize <= 0) {
    throw new RangeError(`hiddenSize must be a positive integer; got ${hiddenSize}`);
  }
  if (!Number.isSafeInteger(vocabSize) || vocabSize <= 0) {
    throw new RangeError(`vocabSize must be a positive integer; got ${vocabSize}`);
  }
  if (!['f32', 'f16'].includes(activationDtype)) {
    throw new TypeError(`activationDtype must be 'f32' or 'f16'; got "${activationDtype}"`);
  }

  if (adapterIdentities !== undefined && (!Array.isArray(adapterIdentities)
    || adapterIdentities.length !== 1 || !/^sha256:[a-f0-9]{64}$/.test(adapterIdentities[0]))) {
    throw new Error('Partition adapters require one exact execution identity; omit the field for the base model.');
  }
  const paired = activationPrecision === 'two-f32';
  if (activationPrecision !== undefined && activationPrecision !== activationDtype && !paired) {
    throw new TypeError('Unsupported activation precision.');
  }
  const format = paired ? resolveActivationTensorLayout({ dtype: activationDtype, precision: activationPrecision,
    components: 2, elementStrideBytes: 8 }) : null;
  const split = splitLayer === null ? Math.floor(numLayers / 2) : splitLayer;
  if (!Number.isSafeInteger(split) || split < 1 || split >= numLayers) {
    throw new RangeError(`splitLayer must be in range [1, ${numLayers - 1}]; got ${split}`);
  }

  /** @type {import('./layer-partition-plan.js').LayerPartition} */
  const group0 = {
    index: 0,
    layerRange: [0, split - 1],
    layerCount: split,
    hasEmbedding: true,
    hasLmHead: false,
    inputContract: {
      type: 'token-ids',
      rank: 2,
      shapeDescription: '[batchSize, seqLen]',
      dtype: 'i32'
    },
    outputContract: {
      type: 'activation-tensor',
      rank: 3,
      shapeDescription: '[batchSize, seqLen, hiddenSize]',
      hiddenSize,
      dtype: activationDtype,
      ...(format || {})
    }
  };

  /** @type {import('./layer-partition-plan.js').LayerPartition} */
  const group1 = {
    index: 1,
    layerRange: [split, numLayers - 1],
    layerCount: numLayers - split,
    hasEmbedding: false,
    hasLmHead: true,
    inputContract: {
      type: 'activation-tensor',
      rank: 3,
      shapeDescription: '[batchSize, seqLen, hiddenSize]',
      hiddenSize,
      dtype: activationDtype,
      ...(format || {})
    },
    outputContract: {
      type: 'logits',
      rank: 3,
      shapeDescription: '[batchSize, seqLen, vocabSize]',
      vocabSize,
      dtype: 'f32'
    }
  };

  return Object.freeze({
    schema: paired ? PAIRED_LAYER_PARTITION_SCHEMA : LAYER_PARTITION_SCHEMA,
    modelId,
    totalLayers: numLayers,
    ...(adapterIdentities === undefined ? {} : { adapterIdentities: Object.freeze([...adapterIdentities]) }),
    hiddenSize,
    vocabSize,
    splitLayer: split,
    activationDtype,
    ...(format ? { activationPrecision: format.precision, activationComponents: format.components,
      activationElementStrideBytes: format.elementStrideBytes } : {}),
    partitions: Object.freeze([group0, group1].map(group => Object.freeze({
      ...group,
      layerRange: Object.freeze(group.layerRange),
      inputContract: Object.freeze(group.inputContract),
      outputContract: Object.freeze(group.outputContract),
    })))
  });
}

/** Ordered model geometry only; resident execution admits supported plan versions separately.
 * @type {import('./layer-partition-plan.js').createOrderedLayerPartitionPlan} */
export function createOrderedLayerPartitionPlan(options) {
  const { splitLayers, residualStreams, executionPrecision } = options;
  if (executionPrecision !== undefined && (executionPrecision !== 'f32'
    || options.activationDtype !== 'f16' || options.activationPrecision !== 'f16')) {
    throw new TypeError('Separate execution precision requires explicit f32 execution with f16 wire dtype and precision.');
  }
  if (!Array.isArray(splitLayers) || splitLayers.length < 1) {
    throw new TypeError('Ordered partitions require at least one explicit split layer.');
  }
  let previous = 0;
  for (const split of splitLayers) {
    if (!Number.isSafeInteger(split) || split <= previous || split >= options.numLayers) {
      throw new RangeError('Split layers must be strictly increasing interior model boundaries.');
    }
    previous = split;
  }
  const base = createLayerPartitionPlan({ ...options, splitLayer: splitLayers[0] });
  const layout = resolveActivationTensorLayout(base.partitions[0].outputContract);
  if (residualStreams !== undefined && (!residualStreams || typeof residualStreams !== 'object'
    || Object.keys(residualStreams).length !== 2
    || !Number.isSafeInteger(residualStreams.streamCount) || residualStreams.streamCount < 1
    || residualStreams.streamWidth !== base.hiddenSize || (executionPrecision ?? layout.precision) !== 'f32'
    || !Number.isSafeInteger(residualStreams.streamCount * residualStreams.streamWidth))) {
    throw new TypeError('Residual streams require explicit positive streamCount, model streamWidth and scalar f32 activations.');
  }
  const boundaryWidth = residualStreams === undefined ? base.hiddenSize
    : residualStreams.streamCount * residualStreams.streamWidth;
  const activation = Object.freeze({ ...base.partitions[0].outputContract, hiddenSize: boundaryWidth, ...layout });
  const boundaries = [0, ...splitLayers, base.totalLayers];
  const stageCount = boundaries.length - 1;
  const partitions = Array.from({ length: stageCount }, (_, index) => Object.freeze({
    index,
    layerRange: Object.freeze([boundaries[index], boundaries[index + 1] - 1]),
    layerCount: boundaries[index + 1] - boundaries[index],
    hasEmbedding: index === 0,
    hasLmHead: index === stageCount - 1,
    inputContract: index === 0 ? base.partitions[0].inputContract : activation,
    outputContract: index === stageCount - 1 ? base.partitions[1].outputContract : activation,
  }));
  return Object.freeze({
    schema: ORDERED_LAYER_PARTITION_SCHEMA, modelId: base.modelId, totalLayers: base.totalLayers,
    ...(executionPrecision === undefined ? {} : { executionPrecision }),
    hiddenSize: base.hiddenSize, vocabSize: base.vocabSize, stageCount,
    ...(residualStreams === undefined ? {} : { residualStreams: Object.freeze({ ...residualStreams }) }),
    ...(base.adapterIdentities === undefined ? {} : { adapterIdentities: base.adapterIdentities }),
    splitLayers: Object.freeze([...splitLayers]), activationDtype: base.activationDtype,
    activationPrecision: layout.precision, activationComponents: layout.components,
    activationElementStrideBytes: layout.elementStrideBytes, partitions: Object.freeze(partitions),
  });
}

/** @param {unknown} actual @param {unknown} expected @returns {boolean} */
function matchesPartitionRecord(actual, expected) {
  if (expected === null || typeof expected !== 'object') return actual === expected;
  if (actual === null || typeof actual !== 'object' || Array.isArray(actual) !== Array.isArray(expected)) return false;
  const keys = Object.keys(expected);
  return Object.keys(actual).length === keys.length && keys.every(key => Object.hasOwn(actual, key)
    && matchesPartitionRecord(Reflect.get(actual, key), Reflect.get(expected, key)));
}

/** Build a serializable ordered contract from source-owned geometry and a JSON request.
 * This prepares metadata only; it neither loads weights nor qualifies execution.
 * @type {import('./layer-partition-plan.js').createOrderedLayerPartitionPlanFromManifest} */
export function createOrderedLayerPartitionPlanFromManifest(manifest, request) {
  if (!request || typeof request !== 'object' || Array.isArray(request)
    || Object.keys(request).some(key => !['splitLayers', 'activationDtype', 'activationPrecision', 'executionPrecision', 'adapterIdentities'].includes(key))
    || !['f32', 'f16'].includes(request.activationDtype) || !['f32', 'f16', 'two-f32'].includes(request.activationPrecision)) {
    throw new TypeError('Partition request requires explicit splitLayers, activationDtype and activationPrecision.');
  }
  const architecture = manifest?.architecture;
  if (!architecture || typeof architecture !== 'object' || !('numLayers' in architecture)
    || !('hiddenSize' in architecture) || !('vocabSize' in architecture)) {
    throw new Error('Ordered partition plan requires explicit model architecture.');
  }
  const hyper = manifest.inference?.hyperConnections;
  return createOrderedLayerPartitionPlan({
    modelId: /** @type {string} */ (manifest.modelId),
    numLayers: /** @type {number} */ (architecture.numLayers),
    hiddenSize: /** @type {number} */ (architecture.hiddenSize),
    vocabSize: /** @type {number} */ (architecture.vocabSize),
    ...request,
    ...(hyper == null ? {} : { residualStreams: { streamCount: hyper.streamCount, streamWidth: hyper.streamWidth } }),
  });
}

/** @type {import('./layer-partition-plan.js').validateOrderedLayerPartitionPlan} */
export function validateOrderedLayerPartitionPlan(manifest, plan) {
  if (plan?.schema !== ORDERED_LAYER_PARTITION_SCHEMA) throw new Error('Ordered partition plan schema mismatch.');
  const canonical = createOrderedLayerPartitionPlanFromManifest(manifest, {
    splitLayers: plan.splitLayers, activationDtype: plan.activationDtype, activationPrecision: plan.activationPrecision,
    executionPrecision: plan.executionPrecision, adapterIdentities: plan.adapterIdentities,
  });
  if (!matchesPartitionRecord(plan, canonical)) throw new Error('Ordered partition plan does not match the model manifest.');
  return canonical;
}

/** @type {import('./layer-partition-plan.js').hashLayerPartitionPlan} */
export function hashLayerPartitionPlan(plan) {
  if (plan?.schema === ORDERED_LAYER_PARTITION_SCHEMA) {
    validateOrderedLayerPartitionPlan({ modelId: plan.modelId, architecture: { numLayers: plan.totalLayers,
      hiddenSize: plan.hiddenSize, vocabSize: plan.vocabSize },
    inference: { hyperConnections: plan.residualStreams } }, plan);
  } else if (![LAYER_PARTITION_SCHEMA, PAIRED_LAYER_PARTITION_SCHEMA].includes(plan?.schema)) throw new Error('Layer partition plan schema mismatch.');
  return /** @type {`sha256:${string}`} */ (computeCanonicalSha256(plan));
}

/** @type {import('./layer-partition-plan.js').resolveLayerPartition} */
export function resolveLayerPartition(manifest, allocation) {
  if (allocation == null) return null;
  const { plan, index } = allocation;
  if (plan?.schema === ORDERED_LAYER_PARTITION_SCHEMA) {
    const canonical = validateOrderedLayerPartitionPlan(manifest, plan);
    if (!Number.isSafeInteger(index) || index < 0 || index >= canonical.stageCount) {
      throw new Error('Ordered partition allocation index is outside the declared stages.');
    }
    return canonical.partitions[index];
  }
  if (!plan || ![LAYER_PARTITION_SCHEMA, PAIRED_LAYER_PARTITION_SCHEMA].includes(plan.schema) || ![0, 1].includes(index)) {
    throw new Error('Partition allocation requires a Doppler plan and group index.');
  }
  const architecture = manifest?.architecture;
  if (typeof manifest?.modelId !== 'string' || architecture === null || typeof architecture !== 'object'
    || !('numLayers' in architecture) || typeof architecture.numLayers !== 'number'
    || !('hiddenSize' in architecture) || typeof architecture.hiddenSize !== 'number'
    || !('vocabSize' in architecture) || typeof architecture.vocabSize !== 'number') {
    throw new Error('Partition allocation requires explicit model identity and architecture dimensions.');
  }
  const canonical = createLayerPartitionPlan({ modelId: manifest?.modelId,
    numLayers: architecture?.numLayers, hiddenSize: architecture?.hiddenSize,
    vocabSize: architecture?.vocabSize, splitLayer: plan.splitLayer,
    activationDtype: plan.activationDtype, activationPrecision: plan.activationPrecision, adapterIdentities: plan.adapterIdentities });
  /** @type {(actual: unknown, expected: unknown) => boolean} */
  const matches = (actual, expected) => {
    if (expected === null || typeof expected !== 'object') return actual === expected;
    if (actual === null || typeof actual !== 'object'
      || Array.isArray(actual) !== Array.isArray(expected)) return false;
    const keys = Object.keys(expected);
    return Object.keys(actual).length === keys.length
      && keys.every(key => Object.hasOwn(actual, key)
        && matches(Reflect.get(actual, key), Reflect.get(expected, key)));
  };
  if (!matches(plan, canonical)) {
    throw new Error('Partition plan does not match the model manifest.');
  }
  return canonical.partitions[index];
}

/** Byte layout only; no tensor arithmetic or precision conversion. */
/** @type {import('./layer-partition-plan.js').resolveActivationTensorLayout} */
export function resolveActivationTensorLayout({ dtype, precision, components, elementStrideBytes }) {
  const scalarBytes = DTYPE_BYTES[dtype];
  if (!scalarBytes) throw new TypeError('Unsupported activation dtype.');
  if (precision === 'two-f32') {
    if (dtype !== 'f32' || components !== 2 || elementStrideBytes !== 8) {
      throw new TypeError('Paired activation requires f32 precision, two components and eight-byte stride.');
    }
    return { precision, components, elementStrideBytes };
  }
  if ((precision !== undefined && precision !== dtype)
    || (components !== undefined && components !== 1)
    || (elementStrideBytes !== undefined && elementStrideBytes !== scalarBytes)) {
    throw new TypeError('Scalar activation precision, components or stride mismatch.');
  }
  return { precision: dtype, components: 1, elementStrideBytes: scalarBytes };
}

/** @type {import('./layer-partition-plan.js').getPartitionActivationContract} */
export function getPartitionActivationContract(plan) {
  const manifest = { modelId: plan.modelId, architecture: {
    numLayers: plan.totalLayers, hiddenSize: plan.hiddenSize, vocabSize: plan.vocabSize,
  }, inference: { hyperConnections: 'residualStreams' in plan ? plan.residualStreams : undefined } };
  const partition = plan.schema === ORDERED_LAYER_PARTITION_SCHEMA
    ? validateOrderedLayerPartitionPlan(manifest, plan).partitions[0]
    : resolveLayerPartition(manifest, { plan, index: 0 });
  if (!partition) throw new Error('Partition activation contract is missing.');
  const format = resolveActivationTensorLayout(partition.outputContract);
  const hiddenSize = partition.outputContract.hiddenSize;
  if (typeof hiddenSize !== 'number') throw new Error('Partition activation width is missing.');
  return Object.freeze({ schema: format.precision === 'two-f32'
    ? PAIRED_ACTIVATION_TENSOR_SCHEMA : ACTIVATION_TENSOR_SCHEMA,
    dtype: plan.activationDtype, hiddenSize, ...format });
}

/** @param {number[]} indices @returns {readonly number[]} */
function sortUniqueStages(indices) {
  return Object.freeze([...new Set(indices)].sort((a, b) => a - b));
}

/** @param {unknown} ngramEmbedding @param {number} totalLayers @returns {number[]} */
function resolveNgramLayerIndices(ngramEmbedding, totalLayers) {
  if (ngramEmbedding == null) return [];
  if (typeof ngramEmbedding !== 'object' || Array.isArray(ngramEmbedding)
    || !Array.isArray(/** @type {{ layers?: unknown }} */ (ngramEmbedding).layers)) {
    throw new Error('Partition tensor ownership requires a valid manifest.inference.ngramEmbedding.layers array.');
  }
  /** @type {number[]} */
  const indices = [];
  for (const layer of /** @type {{ layers: unknown[] }} */ (ngramEmbedding).layers) {
    const decoderLayerIndex = layer && typeof layer === 'object'
      ? /** @type {{ decoderLayerIndex?: unknown }} */ (layer).decoderLayerIndex : undefined;
    if (typeof decoderLayerIndex !== 'number' || !Number.isSafeInteger(decoderLayerIndex)
      || decoderLayerIndex < 0 || decoderLayerIndex >= totalLayers) {
      throw new Error(`Invalid ngramEmbedding decoderLayerIndex: ${String(decoderLayerIndex)}.`);
    }
    indices.push(decoderLayerIndex);
  }
  return indices;
}

/** @param {string} name @returns {number | null} */
function extractExplicitLayerIndex(name) {
  const parts = name.split('.');
  /** @type {number[]} */
  const indices = [];
  for (let i = 0; i < parts.length - 1; i++) {
    const segment = parts[i];
    if (segment !== 'blk' && segment !== 'layers') continue;
    if (segment === 'blk' && i !== 0) {
      throw new Error(`Unrecognized layer-scoped tensor "${name}".`);
    }
    const rawIndex = parts[i + 1];
    if (i + 2 >= parts.length || !CANONICAL_INDEX_PATTERN.test(rawIndex)) {
      throw new Error(`Unrecognized layer-scoped tensor "${name}".`);
    }
    indices.push(Number(rawIndex));
  }
  if (indices.length === 0) return null;
  if (indices.length > 1) {
    throw new Error(`Partition tensor "${name}" declares repeated layer markers.`);
  }
  return indices[0];
}

/** Pure, fail-closed tensor and token-context ownership contract across partition stages.
 * @type {import('./layer-partition-plan.js').resolvePartitionTensorOwnership} */
export function resolvePartitionTensorOwnership(manifest, plan) {
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new TypeError('Partition tensor ownership requires a model manifest object.');
  }
  if (!plan || typeof plan !== 'object' || Array.isArray(plan)) {
    throw new TypeError('Partition tensor ownership requires a Doppler layer partition plan.');
  }
  const partitions = plan.schema === ORDERED_LAYER_PARTITION_SCHEMA
    ? validateOrderedLayerPartitionPlan(manifest, plan).partitions
    : [LAYER_PARTITION_SCHEMA, PAIRED_LAYER_PARTITION_SCHEMA].includes(plan.schema)
      ? [0, 1].map(index => {
        const resolved = resolveLayerPartition(manifest, { plan, index });
        if (!resolved) throw new Error(`Missing layer partition stage ${index}.`);
        return resolved;
      })
      : (() => { throw new Error('Partition tensor ownership requires a valid Doppler layer partition plan.'); })();
  const rawTensors = manifest.tensors;
  if (!rawTensors || typeof rawTensors !== 'object' || Array.isArray(rawTensors) || rawTensors instanceof Map) {
    throw new Error('Partition tensor ownership requires a plain manifest.tensors object.');
  }
  const tensorEntries = Object.entries(rawTensors);
  if (tensorEntries.length === 0) {
    throw new Error('Partition tensor ownership requires a non-empty manifest.tensors map.');
  }
  const embeddingStages = partitions.filter(stage => stage.hasEmbedding).map(stage => stage.index);
  const lmHeadStages = partitions.filter(stage => stage.hasLmHead).map(stage => stage.index);
  if (embeddingStages.length !== 1 || lmHeadStages.length !== 1) {
    throw new Error('Partition plan must declare exactly one embedding stage and one lm_head stage.');
  }
  const embeddingStage = embeddingStages[0];
  const lmHeadStage = lmHeadStages[0];
  const totalLayers = plan.totalLayers;
  const ngramLayerIndices = resolveNgramLayerIndices(manifest.inference?.ngramEmbedding, totalLayers);
  const ngramLayerSet = new Set(ngramLayerIndices);
  const rawTieWordEmbeddings = manifest.inference?.output?.tieWordEmbeddings;
  if (rawTieWordEmbeddings !== undefined && typeof rawTieWordEmbeddings !== 'boolean') {
    throw new TypeError('Partition tensor ownership requires boolean manifest.inference.output.tieWordEmbeddings when present.');
  }
  const tieWordEmbeddings = rawTieWordEmbeddings !== false;
  const embedOwners = tieWordEmbeddings
    ? sortUniqueStages([embeddingStage, lmHeadStage])
    : Object.freeze([embeddingStage]);

  /** @param {number} layerIndex @returns {number} */
  const ownerForLayer = (layerIndex) => {
    if (!Number.isSafeInteger(layerIndex) || layerIndex < 0 || layerIndex >= totalLayers) {
      throw new RangeError(`Layer ${layerIndex} is outside partition plan totalLayers (${totalLayers}).`);
    }
    const matches = partitions.filter(stage => layerIndex >= stage.layerRange[0] && layerIndex <= stage.layerRange[1]);
    if (matches.length !== 1) {
      throw new Error(`Layer ${layerIndex} does not map to a unique partition stage.`);
    }
    return matches[0].index;
  };

  /** @type {Record<string, Readonly<{ owners: readonly number[], residency: 'gpu' | 'host-range' }>>} */
  const tensors = {};
  for (const [name, descriptor] of tensorEntries) {
    if (!descriptor || typeof descriptor !== 'object' || Array.isArray(descriptor)
      || typeof descriptor.group !== 'string' || descriptor.group.length === 0) {
      throw new Error(`Partition tensor "${name}" is missing a valid group.`);
    }
    const group = descriptor.group;
    if (group === 'embed') {
      if (extractExplicitLayerIndex(name) !== null) {
        throw new Error(`Layer-scoped tensor "${name}" cannot belong to group "embed".`);
      }
      tensors[name] = Object.freeze({ owners: embedOwners, residency: 'gpu' });
      continue;
    }
    if (group === 'head') {
      const explicitLayerIndex = extractExplicitLayerIndex(name);
      if (explicitLayerIndex !== null) {
        tensors[name] = Object.freeze({
          owners: Object.freeze([ownerForLayer(explicitLayerIndex)]),
          residency: 'gpu',
        });
        continue;
      }
      tensors[name] = Object.freeze({ owners: Object.freeze([lmHeadStage]), residency: 'gpu' });
      continue;
    }
    const layerGroupMatch = LAYER_GROUP_PATTERN.exec(group);
    if (layerGroupMatch) {
      const groupLayerIndex = Number(layerGroupMatch[1]);
      const explicitLayerIndex = extractExplicitLayerIndex(name);
      if (explicitLayerIndex !== null && explicitLayerIndex !== groupLayerIndex) {
        throw new Error(
          `Partition tensor "${name}" layer index ${explicitLayerIndex} conflicts with group "${group}".`
        );
      }
      tensors[name] = Object.freeze({
        owners: Object.freeze([ownerForLayer(groupLayerIndex)]),
        residency: 'gpu',
      });
      continue;
    }
    if (group === 'ngram_table') {
      const ngramLayerMatch = NGRAM_TABLE_LAYER_PATTERN.exec(name);
      if (ngramLayerMatch) {
        const layerIndex = Number(ngramLayerMatch[1]);
        const owner = ownerForLayer(layerIndex);
        if (!ngramLayerSet.has(layerIndex)) {
          throw new Error(`Layer-scoped ngram_table tensor "${name}" references undeclared ngramEmbedding layer ${layerIndex}.`);
        }
        tensors[name] = Object.freeze({
          owners: Object.freeze([owner]),
          residency: 'host-range',
        });
        continue;
      }
      if (LAYER_SCOPED_NAME_PATTERN.test(name)) {
        throw new Error(`Unrecognized layer-scoped ngram_table tensor "${name}".`);
      }
      if (ngramLayerIndices.length === 0) {
        throw new Error(`Shared ngram_table tensor "${name}" requires non-empty manifest.inference.ngramEmbedding.layers.`);
      }
      tensors[name] = Object.freeze({
        owners: sortUniqueStages(ngramLayerIndices.map(ownerForLayer)),
        residency: 'host-range',
      });
      continue;
    }
    if (group === 'other') {
      if (GGUF_BLK_LAYER_PATTERN.test(name)) {
        const blkLayerIndex = extractExplicitLayerIndex(name);
        if (blkLayerIndex === null) {
          throw new Error(`Unsupported partition tensor "${name}" in group "other".`);
        }
        tensors[name] = Object.freeze({
          owners: Object.freeze([ownerForLayer(blkLayerIndex)]),
          residency: 'gpu',
        });
        continue;
      }
      if (FINAL_HYPER_CONNECTION_MIXER_TENSORS.has(name)) {
        tensors[name] = Object.freeze({ owners: Object.freeze([lmHeadStage]), residency: 'gpu' });
        continue;
      }
      throw new Error(`Unsupported partition tensor "${name}" in group "other".`);
    }
    throw new Error(`Unsupported partition tensor "${name}" with group "${group}".`);
  }

  const stages = Object.freeze(partitions.map(stage => Object.freeze({
    stageIndex: stage.index,
    requiresTokenIds: stage.hasEmbedding || ngramLayerIndices.some(
      layerIndex => layerIndex >= stage.layerRange[0] && layerIndex <= stage.layerRange[1]
    ),
  })));
  return Object.freeze({ tensors: Object.freeze(tensors), stages });
}