import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';

import * as dispatch from '../../src/inference/pipelines/text/attention/dispatch-params.js';
import * as layerExecution from '../../src/inference/pipelines/text/execution/layer-execution-contract.js';
import * as layerContract from '../../src/inference/pipelines/text/execution/layer-contract.js';
import * as layerInput from '../../src/inference/pipelines/text/execution/layer-input-execution.js';
import { hasLinearAttentionLayers } from '../../src/inference/pipelines/text/linear-attention/linear-attention.js';
import { normalizeScheduleLayerType } from '../../src/config/schema/execution/execution-schedule.schema.js';

const ALIASES = {
  full_attention: ['full_attention', 'global_attention', 'full', 'global', 'attention'],
  sliding_attention: ['sliding_attention', 'hybrid_sliding', 'local_attention', 'local', 'sliding'],
  linear_attention: ['linear_attention', 'linear', 'gated_delta', 'gated_delta_net'],
  conv: ['conv', 'convolution', 'liv_conv', 'liv_convolution'],
  moe: ['moe'], mamba: ['mamba'], rwkv: ['rwkv'],
};

// Every reader classifies every alias the same way.
for (const [layerType, aliases] of Object.entries(ALIASES)) {
  for (const alias of [...aliases, ...aliases.map((value) => `  ${value.toUpperCase()} `)]) {
    assert.equal(dispatch.isSlidingLayerType(alias), layerType === 'sliding_attention', `dispatch ${alias}`);
    assert.equal(layerExecution.isSlidingLayerType(alias), layerType === 'sliding_attention', `layer execution ${alias}`);
    assert.equal(layerContract.isLinearLayerType(alias), layerType === 'linear_attention', `layer contract ${alias}`);
    assert.equal(hasLinearAttentionLayers([alias]), layerType === 'linear_attention', `linear attention ${alias}`);
    assert.equal(layerInput.isConvLayerType(alias), layerType === 'conv', `conv ${alias}`);
    const scheduled = ['full_attention', 'sliding_attention'].includes(layerType) ? layerType : alias.trim().toLowerCase();
    assert.equal(normalizeScheduleLayerType(alias), scheduled, `schedule ${alias}`);
    assert.equal(normalizeScheduleLayerType(alias.replaceAll('_', '-')),
      scheduled === layerType && scheduled !== 'conv' && layerType.endsWith('attention') && layerType !== 'linear_attention'
        ? layerType : alias.trim().toLowerCase().replaceAll('_', '-'), `hyphenated schedule ${alias}`);
  }
}
assert.equal(normalizeScheduleLayerType('  '), null);
assert.equal(normalizeScheduleLayerType(null), null);

const owner = await import('../../src/config/schema/execution/execution-schedule.schema.js');
for (const [layerType, aliases] of Object.entries(ALIASES)) {
  for (const alias of aliases) assert.equal(owner.normalizeLayerType(alias), layerType);
}
for (const value of ['', 'unknown', 'sliding-attention', 'standard', null, undefined, 3, {}]) {
  assert.equal(owner.normalizeLayerType(value), null, String(value));
}
// The readers are the owner's functions, not copies that happen to agree.
assert.equal(dispatch.isSlidingLayerType, owner.isSlidingLayerType);
assert.equal(layerExecution.isSlidingLayerType, owner.isSlidingLayerType);
assert.equal(layerContract.isLinearLayerType, owner.isLinearLayerType);
assert.equal(layerInput.isConvLayerType, owner.isConvLayerType);

// Each reader's accepted set before the mapping had one owner. Shipped configs use only
// spellings every old set agreed on, so no shipped classification changed.
const PREVIOUS_SETS = {
  sliding: {
    'dispatch-params': ['sliding_attention', 'local_attention', 'local', 'sliding'],
    'layer-execution-contract': ['sliding_attention', 'local_attention', 'local', 'sliding'],
    'config deriveGlobalKVHeads': ['sliding_attention', 'local_attention', 'local', 'sliding'],
    'mixed-geometry': ALIASES.sliding_attention,
    'init-kv-cache': ALIASES.sliding_attention,
    'execution-schedule': ALIASES.sliding_attention,
  },
  full: {
    config: ALIASES.full_attention,
    'execution-schedule': ALIASES.full_attention,
    'hybrid-projection': ['full_attention', 'full', 'global', 'standard'],
  },
  linear: {
    config: ALIASES.linear_attention,
    'layer-contract': ALIASES.linear_attention,
    'execution-graph-transforms': ALIASES.linear_attention,
    'hybrid-projection': ALIASES.linear_attention,
    ops: ALIASES.linear_attention,
    'linear-attention': ALIASES.linear_attention,
    'artifact-identity': ALIASES.linear_attention,
    'linear-norm-gate': ALIASES.linear_attention,
  },
  conv: {
    config: ALIASES.conv,
    'layer-input-execution': ALIASES.conv,
    lifecycle: ['conv', 'convolution'],
  },
};
const CURRENT = {
  sliding: owner.isSlidingLayerType,
  full: (value) => owner.normalizeLayerType(value) === 'full_attention',
  linear: owner.isLinearLayerType,
  conv: owner.isConvLayerType,
};

function* jsonFiles(directory) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) yield* jsonFiles(file);
    else if (entry.name.endsWith('.json') && entry.name !== 'tokenizer.json') yield file;
  }
}

const shipped = new Set();
function collect(value) {
  if (Array.isArray(value)) {
    value.forEach(collect);
    return;
  }
  if (!value || typeof value !== 'object') return;
  for (const [key, child] of Object.entries(value)) {
    if ((key === 'layerTypes' || key === 'layer_types') && Array.isArray(child)) child.forEach((entry) => shipped.add(entry));
    else collect(child);
  }
}
for (const directory of ['src/config', 'src/rules', 'models']) {
  for (const file of jsonFiles(directory)) {
    const text = readFileSync(file, 'utf8');
    if (/"layer_?[tT]ypes"/.test(text)) collect(JSON.parse(text));
  }
}
assert.ok(shipped.size >= 3, 'the scan found shipped layer types');
for (const layerType of shipped) {
  for (const [kind, readers] of Object.entries(PREVIOUS_SETS)) {
    for (const [reader, accepted] of Object.entries(readers)) {
      assert.equal(CURRENT[kind](layerType), accepted.includes(layerType), `${reader} ${kind} for shipped "${layerType}"`);
    }
  }
}
console.log(`layer-types.test: ok (${[...shipped].sort().join(', ')})`);
