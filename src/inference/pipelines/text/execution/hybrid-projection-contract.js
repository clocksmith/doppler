import { isGgufBlockDtype } from "../../../../formats/gguf/block-storage.js";
import { runtimeWeightDtypes } from "../../../../formats/weight-dtypes.js";
import { kernelPathRequiresWeightDtype } from "../../../../config/kernel-path-loader.js";
import { isLinearLayerType, layerTypeTag, normalizeLayerType } from "../../../../config/schema/execution/execution-schedule.schema.js";

function isFullAttentionExecutionLayerType(layerType) {
  return normalizeLayerType(layerType) === 'full_attention' || layerTypeTag(layerType) === 'standard';
}

// Linear-attention layers borrow q_proj/o_proj, so a global kernel must read a form
// that the loader can give those layers' weights.
function readsStoredWeights(kernelEntry, storedDtype) {
  return kernelEntry != null && runtimeWeightDtypes(storedDtype).some((dtype) => kernelPathRequiresWeightDtype(
    { decode: { steps: [kernelEntry] } }, dtype, 'matmul'
  ));
}

function collectPhaseOpEntries(phaseEntries, kernels, ops) {
  const entries = [];
  for (const entry of phaseEntries ?? []) {
    if (Array.isArray(entry)) {
      if (!ops.has(entry[0])) {
        continue;
      }
      entries.push({
        op: entry[0],
        layers: 'all',
        kernelEntry: kernels?.[entry[1]] ?? null,
      });
      continue;
    }
    if (!entry || typeof entry !== 'object' || !Array.isArray(entry.layers) || !Array.isArray(entry.steps)) {
      continue;
    }
    for (const step of entry.steps) {
      if (!Array.isArray(step) || !ops.has(step[0])) {
        continue;
      }
      entries.push({
        op: step[0],
        layers: entry.layers,
        kernelEntry: kernels?.[step[1]] ?? null,
      });
    }
  }
  return entries;
}

function collectCoveredLayers(entries, targetLayers, predicate) {
  const covered = new Set();
  for (const entry of entries) {
    if (!predicate(entry.kernelEntry)) {
      continue;
    }
    if (entry.layers === 'all') {
      for (const layerIdx of targetLayers) {
        covered.add(layerIdx);
      }
      continue;
    }
    for (const layerIdx of entry.layers ?? []) {
      if (targetLayers.includes(layerIdx)) {
        covered.add(layerIdx);
      }
    }
  }
  return covered;
}

export function assertHybridLinearProjectionIsolation(execution, layerTypes, modelId, weightDtype) {
  if (!Array.isArray(layerTypes) || layerTypes.length === 0) {
    return;
  }
  const normalizedWeightDtype = String(weightDtype || '').trim().toLowerCase();
  if (normalizedWeightDtype === 'f16' || normalizedWeightDtype === 'f32') {
    return;
  }
  const storedDtype = isGgufBlockDtype(normalizedWeightDtype) ? normalizedWeightDtype : 'q4k';

  const linearLayers = layerTypes
    .map((layerType, layerIdx) => ({ layerType, layerIdx }))
    .filter(({ layerType }) => isLinearLayerType(layerType))
    .map(({ layerIdx }) => layerIdx);
  const fullAttentionLayers = layerTypes
    .map((layerType, layerIdx) => ({ layerType, layerIdx }))
    .filter(({ layerType }) => isFullAttentionExecutionLayerType(layerType))
    .map(({ layerIdx }) => layerIdx);

  if (linearLayers.length === 0 || fullAttentionLayers.length === 0) {
    return;
  }

  const guardedOps = [
    {
      phase: 'decode',
      label: 'q_proj/linear_qkv_proj',
      ops: new Set(['q_proj', 'qkv_proj', 'linear_qkv_proj']),
    },
    {
      phase: 'decode',
      label: 'o_proj/linear_out_proj',
      ops: new Set(['o_proj', 'linear_out_proj']),
    },
    {
      phase: 'prefill',
      label: 'q_proj/linear_qkv_proj',
      ops: new Set(['q_proj', 'qkv_proj', 'linear_qkv_proj']),
    },
    {
      phase: 'prefill',
      label: 'o_proj/linear_out_proj',
      ops: new Set(['o_proj', 'linear_out_proj']),
    },
  ];

  for (const guard of guardedOps) {
    const entries = collectPhaseOpEntries(execution?.[guard.phase], execution?.kernels, guard.ops);
    if (entries.length === 0) {
      continue;
    }

    const mismatch = entries.find(
      (entry) => entry.layers === 'all' && !readsStoredWeights(entry.kernelEntry, storedDtype)
    );
    if (!mismatch) {
      continue;
    }

    const coveredLinearLayers = collectCoveredLayers(
      entries,
      linearLayers,
      (kernelEntry) => readsStoredWeights(kernelEntry, storedDtype)
    );
    const missingLinearLayers = linearLayers.filter((layerIdx) => !coveredLinearLayers.has(layerIdx));
    if (missingLinearLayers.length === 0) {
      continue;
    }

    throw new Error(
      `[ExecutionV1] Model "${modelId}" stores its weights as ${storedDtype}, which the ${guard.phase} ` +
      `${guard.label} kernel ${mismatch.kernelEntry?.kernel ?? '(undeclared)'} cannot read. ` +
      `Linear-attention layers [${missingLinearLayers.join(', ')}] use that kernel. ` +
      `Declare one that reads ${runtimeWeightDtypes(storedDtype).join(', ')} weights, or override those layers.`
    );
  }
}
