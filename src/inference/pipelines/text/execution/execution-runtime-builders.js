import { selectRuleValue } from "../../../../rules/rule-registry.js";
import { log } from "../../../../debug/index.js";
import { getKernelPathStepConfig } from "../../../../config/kernel-path-loader.js";

// =============================================================================
// Shared execution helpers used by the v1 execution runtime.
// =============================================================================

export const PIPELINE_COMPATIBLE_OPS = new Set([
  'save',
  'load',
  'conv',
  'attention',
  'rmsnorm',
  'layernorm',
  'ffn',
  'residual_add',
  'cast',
  'noop',
]);

export function normalizeDtype(value, label) {
  const normalized = String(value ?? '').trim().toLowerCase();
  if (normalized !== 'f16' && normalized !== 'f32') {
    throw new Error(`[Execution] ${label} must be "f16" or "f32"; got "${value}"`);
  }
  return normalized;
}

export function isPhaseMatch(phase, targetPhase) {
  return phase === 'both' || phase === targetPhase;
}

export function stepHasLayer(step, layerIdx) {
  if (step.layers === 'all') return true;
  if (!Array.isArray(step.layers)) return false;
  return step.layers.includes(layerIdx);
}

export function requireSessionActivationDtype(
  session,
  label = 'session.compute.defaults.activationDtype'
) {
  const activationDtype = session?.compute?.defaults?.activationDtype;
  if (activationDtype == null) {
    throw new Error(`[Execution] ${label} is required.`);
  }
  return normalizeDtype(activationDtype, label);
}

export function resolveRuntimeActivationDtype(inference) {
  const session = inference?.session;
  const canonical = session?.compute?.defaults?.activationDtype;
  const legacy = inference?.compute?.activationDtype;
  const canonicalDtype = canonical === undefined ? null : requireSessionActivationDtype(session);
  const legacyDtype = legacy === undefined ? null : requireSessionActivationDtype(
    { compute: { defaults: { activationDtype: selectRuleValue('inference', 'dtype', 'f16OrF32FromDtypeAlias', {
      dtype: String(legacy ?? '').trim().toLowerCase(), fallback: null,
    }) } } },
    'runtime.inference.compute.activationDtype'
  );
  if (canonicalDtype && legacyDtype && canonicalDtype !== legacyDtype) {
    throw new Error(
      `runtime.inference.session.compute.defaults.activationDtype=${canonical} conflicts with ` +
      `legacy runtime.inference.compute.activationDtype=${legacy}. Remove or align the legacy field.`
    );
  }
  return canonicalDtype ?? legacyDtype;
}

export function requireSessionKVDtype(
  session,
  label = 'session.kvcache.kvDtype'
) {
  const kvDtype = session?.kvcache?.kvDtype;
  if (kvDtype == null) {
    throw new Error(`[Execution] ${label} is required.`);
  }
  return normalizeDtype(kvDtype, label);
}

function toKernelPathStep(step) {
  if (step.op === 'cast') return null;
  if (!step.kernel) {
    log.warn(
      'ExecutionRuntime',
      `toKernelPathStep: dropping step with op="${step.op}" — no kernel assigned. ` +
      `Section: ${step.section ?? 'unknown'}, phase: ${step.phase ?? 'unknown'}.`
    );
    return null;
  }
  return {
    op: step.op,
    kernel: step.kernel,
    entry: step.entry ?? 'main',
    ...(step.weights ? { weights: step.weights } : {}),
    ...(step.constants ? { constants: step.constants } : {}),
    ...(step.precision ? { precision: step.precision } : {}),
  };
}

function applyFusedFfnKernelPathPrecision(step, activationDtype) {
  if (!step || step.op !== 'ffn') {
    return step;
  }
  const inputDtype = step.precision?.inputDtype ?? activationDtype;
  const outputDtype = step.precision?.outputDtype ?? activationDtype;
  return {
    ...step,
    precision: {
      ...(step.precision ?? {}),
      inputDtype,
      outputDtype,
    },
  };
}

function getSectionSteps(steps, section, phase = null) {
  return steps
    .filter((step) => step.section === section)
    .filter((step) => (phase ? isPhaseMatch(step.phase, phase) : true))
    .map(toKernelPathStep)
    .filter((step) => step != null);
}

function buildLayerPhaseSteps(steps, phase, layerIdx) {
  return steps
    .filter((step) => step.section === 'layer' && isPhaseMatch(step.phase, phase))
    .filter((step) => stepHasLayer(step, layerIdx))
    .map(toKernelPathStep)
    .filter((step) => step != null);
}

function getInlineKernelPathSteps(path) {
  return [
    ...(path?.preLayer ?? []),
    ...(path?.decode?.steps ?? []),
    ...(path?.prefill?.steps ?? []),
    ...(path?.postLayer ?? []),
    ...(path?.sampling ?? []),
    ...(path?.layerOverrides?.flatMap((override) => [
      ...(override?.steps ?? []),
      ...(override?.decode?.steps ?? []),
      ...(override?.prefill?.steps ?? []),
    ]) ?? []),
  ];
}

export function assertKernelPathSessionCompatibility(path, session) {
  if (!path) {
    return;
  }
  const globalActivationDtype = normalizeDtype(
    path.activationDtype ?? requireSessionActivationDtype(session),
    'inlineKernelPath.activationDtype'
  );
  const kvDtype = normalizeDtype(
    path.kvDtype ?? requireSessionKVDtype(session),
    'inlineKernelPath.kvDtype'
  );

  for (const step of getInlineKernelPathSteps(path)) {
    const kernel = String(step?.kernel ?? '').trim();
    if (!kernel.startsWith('attention')) {
      continue;
    }
    const stepActivationDtype = step.precision?.activationDtype
      ? normalizeDtype(step.precision.activationDtype, `step[${step.op}].precision.activationDtype`)
      : globalActivationDtype;
    const stepKvDtype = step.precision?.kvDtype
      ? normalizeDtype(step.precision.kvDtype, `step[${step.op}].precision.kvDtype`)
      : kvDtype;

    const declared = getKernelPathStepConfig('attention', step);
    if (declared?.variantMetadata?.inputPrecision === 'two-f32') {
      if (session.intermediatePrecision !== 'two-f32' || stepActivationDtype !== 'f32'
        || stepKvDtype !== declared.variantMetadata.kvDtype) {
        throw new Error('[Execution] Paired attention requires its declared component and KV representation.');
      }
      continue;
    }
    if (kernel.includes('_f16kv')) {
      if (stepActivationDtype !== 'f32' || stepKvDtype !== 'f16') {
        throw new Error(
          `[Execution] Inline kernelPath attention kernel "${kernel}" requires ` +
          `activationDtype="f32" and kvcache.kvDtype="f16", but resolved ` +
          `activationDtype="${stepActivationDtype}" and kvcache.kvDtype="${stepKvDtype}".`
        );
      }
      continue;
    }
    if (kernel.includes('_f16')) {
      if (stepActivationDtype !== 'f16' || stepKvDtype !== 'f16') {
        throw new Error(
          `[Execution] Inline kernelPath attention kernel "${kernel}" requires ` +
          `activationDtype="f16" and kvcache.kvDtype="f16", but resolved ` +
          `activationDtype="${stepActivationDtype}" and kvcache.kvDtype="${stepKvDtype}".`
        );
      }
      continue;
    }
    if (stepActivationDtype !== 'f32' || stepKvDtype !== 'f32') {
      throw new Error(
        `[Execution] Inline kernelPath attention kernel "${kernel}" requires ` +
        `activationDtype="f32" and kvcache.kvDtype="f32", but resolved ` +
        `activationDtype="${stepActivationDtype}" and kvcache.kvDtype="${stepKvDtype}".`
      );
    }
  }
}

export function buildInlineKernelPath(
  steps,
  session,
  modelId,
  numLayers,
  finitenessFallbackKernelPathId = null
) {
  const activationDtype = requireSessionActivationDtype(session);
  const kvDtype = requireSessionKVDtype(session);
  const decodeSteps = buildLayerPhaseSteps(steps, 'decode', 0);
  const prefillSteps = buildLayerPhaseSteps(steps, 'prefill', 0);
  if (decodeSteps.length === 0 && prefillSteps.length === 0) {
    return null;
  }

  const path = {
    id: `${modelId || 'model'}-execution-inline`,
    name: 'Execution inline kernel path',
    description: 'Generated from manifest.inference.execution',
    activationDtype,
    kvDtype,
    ...(typeof finitenessFallbackKernelPathId === 'string' && finitenessFallbackKernelPathId.length > 0
      ? { finitenessFallbackKernelPathId }
      : {}),
    decode: {
      steps: decodeSteps.length > 0 ? decodeSteps : prefillSteps,
    },
    prefill: {
      steps: prefillSteps.length > 0 ? prefillSteps : decodeSteps,
    },
  };
  path.decode.steps = path.decode.steps.map((step) => applyFusedFfnKernelPathPrecision(step, activationDtype));
  path.prefill.steps = path.prefill.steps.map((step) => applyFusedFfnKernelPathPrecision(step, activationDtype));

  if (numLayers > 0) {
    const overrides = [];
    for (let layerIdx = 0; layerIdx < numLayers; layerIdx++) {
      const decodeLayerSteps = buildLayerPhaseSteps(steps, 'decode', layerIdx)
        .map((step) => applyFusedFfnKernelPathPrecision(step, activationDtype));
      const prefillLayerSteps = buildLayerPhaseSteps(steps, 'prefill', layerIdx)
        .map((step) => applyFusedFfnKernelPathPrecision(step, activationDtype));
      const hasCustomDecode = JSON.stringify(decodeLayerSteps) !== JSON.stringify(path.decode.steps);
      const hasCustomPrefill = JSON.stringify(prefillLayerSteps) !== JSON.stringify(path.prefill.steps);
      if (!hasCustomDecode && !hasCustomPrefill) continue;
      const override = { layers: [layerIdx] };
      if (
        hasCustomDecode
        && hasCustomPrefill
        && JSON.stringify(decodeLayerSteps) === JSON.stringify(prefillLayerSteps)
      ) {
        override.steps = decodeLayerSteps;
      } else {
        if (hasCustomDecode && decodeLayerSteps.length > 0) {
          override.decode = { steps: decodeLayerSteps };
        }
        if (hasCustomPrefill && prefillLayerSteps.length > 0) {
          override.prefill = { steps: prefillLayerSteps };
        }
      }
      overrides.push(override);
    }
    if (overrides.length > 0) {
      path.layerOverrides = overrides;
    }
  }

  const preLayer = getSectionSteps(steps, 'preLayer');
  if (preLayer.length > 0) {
    path.preLayer = preLayer;
  }
  const postLayer = getSectionSteps(steps, 'postLayer');
  if (postLayer.length > 0) {
    path.postLayer = postLayer;
  }
  const sampling = getSectionSteps(steps, 'sampling', 'decode');
  if (sampling.length > 0) {
    path.sampling = sampling;
  }

  assertKernelPathSessionCompatibility(path, session);
  return path;
}

export function buildLayerPipelineFromExecution(steps, options = {}) {
  const { strict = false, logIncompatibleOps = true } = options;
  const ffnDtypeFallback = options.ffnDtypeFallback == null
    ? null
    : normalizeDtype(options.ffnDtypeFallback, 'buildLayerPipelineFromExecution.options.ffnDtypeFallback');
  const layerSectionSteps = steps.filter((step) => step.section === 'layer');
  if (layerSectionSteps.length === 0) {
    return null;
  }
  const incompatibleOps = [
    ...new Set(
      layerSectionSteps
        .filter((step) => !PIPELINE_COMPATIBLE_OPS.has(step.op))
        .map((step) => step.op)
    ),
  ];
  if (incompatibleOps.length > 0) {
    const degradedMessage =
      `[Execution] Layer pipeline contains ops not in PIPELINE_COMPATIBLE_OPS: ` +
      `${incompatibleOps.join(', ')}. Pipeline will be degraded.`;
    if (strict) {
      throw new Error(degradedMessage);
    }
    if (logIncompatibleOps) {
      log.error('ExecutionRuntime', degradedMessage);
    } else {
      log.debug(
        'ExecutionRuntime',
        `[Execution] Layer pipeline contains ops not in PIPELINE_COMPATIBLE_OPS: ` +
        `${incompatibleOps.join(', ')}. Inline kernel path remains active; JS layer pipeline disabled.`
      );
    }
    return { incompatibleOps, hasIncompatibleOps: true };
  }

  const layerSteps = layerSectionSteps
    .map((step) => {
      if (typeof step.src !== 'string' || step.src.length === 0) {
        throw new Error(`[Execution] ${step.op}.src is required for execution-v1 layer steps.`);
      }
      if (typeof step.dst !== 'string' || step.dst.length === 0) {
        throw new Error(`[Execution] ${step.op}.dst is required for execution-v1 layer steps.`);
      }
      return {
        op: step.op,
        phase: step.phase,
        src: step.src,
        dst: step.dst,
        ...(step.residual !== undefined ? { residual: step.residual } : {}),
        ...(step.a !== undefined ? { a: step.a } : {}),
        ...(step.b !== undefined ? { b: step.b } : {}),
        ...(step.variant !== undefined ? { variant: step.variant } : {}),
        ...(step.skipInputNorm !== undefined ? { skipInputNorm: step.skipInputNorm } : {}),
        ...(step.precision?.inputDtype
          ? { inputDtype: step.precision.inputDtype }
          : (step.op === 'ffn' && ffnDtypeFallback ? { inputDtype: ffnDtypeFallback } : {})),
        ...(step.precision?.outputDtype
          ? { outputDtype: step.precision.outputDtype }
          : (step.op === 'ffn' && ffnDtypeFallback ? { outputDtype: ffnDtypeFallback } : {})),
        ...(step.precision?.kvDtype ? { kvDtype: step.precision.kvDtype } : {}),
        ...(step.fromDtype ? { fromDtype: step.fromDtype } : {}),
        ...(step.toDtype ? { toDtype: step.toDtype } : {}),
        ...(step.probeStage ? { probeStage: step.probeStage } : {}),
        ...(step.name ? { name: step.name } : {}),
        ...(step.weight ? { weight: step.weight } : {}),
        ...(step.op === 'layernorm' && step.weights ? { weight: step.weights } : {}),
      };
    });

  return {
    steps: layerSteps,
    overrides: [],
    hasIncompatibleOps: false,
  };
}

export function buildSessionRuntimePatch(session, options = {}) {
  const includeDecodeLoop = options.includeDecodeLoop !== false;
  const patch = {};
  const computeDefaults = session?.compute?.defaults ?? null;
  const computePatch = {};
  const sessionComputeDefaultsPatch = {};
  const activationDtype = computeDefaults?.activationDtype;
  if (activationDtype) {
    // CONSUMED: merged into patch.compute and read by execution plan + logits
    computePatch.activationDtype = activationDtype;
  }
  if (computeDefaults?.mathDtype) {
    // DEPRECATED / DEAD: merged into patch.session.compute.defaults but never
    // read back by any runtime subsystem. Retained for manifest round-trip.
    sessionComputeDefaultsPatch.mathDtype = computeDefaults.mathDtype;
  }
  if (computeDefaults?.accumDtype) {
    // DEPRECATED / DEAD: see mathDtype note above.
    sessionComputeDefaultsPatch.accumDtype = computeDefaults.accumDtype;
  }
  if (computeDefaults?.outputDtype) {
    // DEPRECATED / DEAD: see mathDtype note above.
    sessionComputeDefaultsPatch.outputDtype = computeDefaults.outputDtype;
  }
  if (Object.keys(computePatch).length > 0) {
    patch.compute = computePatch;
  }
  if (Object.keys(sessionComputeDefaultsPatch).length > 0) {
    // Log a deprecation notice listing the dead fields that are merged but never consumed.
    const deadFields = Object.keys(sessionComputeDefaultsPatch);
    log.debug(
      'ExecutionRuntime',
      `Session compute defaults contain fields that are merged but not consumed at runtime ` +
      `(deprecated): ${deadFields.join(', ')}. ` +
      'These are retained for manifest round-trip fidelity only.'
    );
    patch.session = {
      compute: {
        defaults: sessionComputeDefaultsPatch,
      },
    };
  }
  if (includeDecodeLoop && session?.decodeLoop) {
    patch.batching = {
      batchSize: session.decodeLoop.batchSize,
      stopCheckMode: session.decodeLoop.stopCheckMode,
      readbackInterval: session.decodeLoop.readbackInterval,
      ...(session.decodeLoop.tokensPerSubmit !== undefined
        ? { tokensPerSubmit: session.decodeLoop.tokensPerSubmit }
        : {}),
      ringTokens: session.decodeLoop.ringTokens,
      ringStop: session.decodeLoop.ringStop,
      ringStaging: session.decodeLoop.ringStaging,
    };
  }
  if (session) {
    patch.session = session;
  }
  return patch;
}
