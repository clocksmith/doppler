// Typed execution schedule schema and compiler.
// Models declare either a linear 1:1 schedule (default) or a fixed-loop schedule
// with decoupled weightLayerId and stateSlotId ownership across passes.

/** @typedef {import('./execution-schedule.schema.js').ExecutionScheduleSchema} ExecutionScheduleSchema */
/** @typedef {import('./execution-schedule.schema.js').ExecutionScheduleStepInput} ExecutionScheduleStepInput */
/** @typedef {import('./execution-schedule.schema.js').CompiledExecutionSchedule} CompiledExecutionSchedule */
/** @typedef {import('./execution-schedule.schema.js').CompiledExecutionScheduleStep} CompiledExecutionScheduleStep */
/** @typedef {import('./execution-schedule.schema.js').CompiledExecutionSlotSpec} CompiledExecutionSlotSpec */
/** @typedef {import('./execution-schedule.schema.js').ExecutionAnchorAction} ExecutionAnchorAction */

export const EXECUTION_SCHEDULE_KINDS = Object.freeze(/** @type {const} */ (['linear', 'fixed-loop']));
export const EXECUTION_ANCHOR_ACTIONS = Object.freeze(/** @type {const} */ (['none', 'save-prelude', 'restore-prelude']));

// The one mapping from accepted layer-type spellings; every reader imports it.
const LAYER_TYPE_ALIASES = Object.freeze({
  full_attention: ['full_attention', 'global_attention', 'full', 'global', 'attention'],
  sliding_attention: ['sliding_attention', 'hybrid_sliding', 'local_attention', 'local', 'sliding'],
  linear_attention: ['linear_attention', 'linear', 'gated_delta', 'gated_delta_net'],
  conv: ['conv', 'convolution', 'liv_conv', 'liv_convolution'],
  moe: ['moe'],
  mamba: ['mamba'],
  rwkv: ['rwkv'],
});

/** @type {Map<string, import('./execution-schedule.schema.js').LayerType>} */
const CANONICAL_LAYER_TYPES = new Map(Object.entries(LAYER_TYPE_ALIASES).flatMap(([layerType, aliases]) => (
  aliases.map((alias) => /** @type {[string, import('./execution-schedule.schema.js').LayerType]} */ ([alias, layerType]))
)));

/** @type {typeof import('./execution-schedule.schema.js').layerTypeTag} */
export function layerTypeTag(value) {
  return typeof value === 'string' ? value.trim().toLowerCase() : '';
}

/** @type {typeof import('./execution-schedule.schema.js').normalizeLayerType} */
export function normalizeLayerType(value) {
  return CANONICAL_LAYER_TYPES.get(layerTypeTag(value)) ?? null;
}

/** @type {typeof import('./execution-schedule.schema.js').isSlidingLayerType} */
export function isSlidingLayerType(value) {
  return normalizeLayerType(value) === 'sliding_attention';
}

/** @type {typeof import('./execution-schedule.schema.js').isLinearLayerType} */
export function isLinearLayerType(value) {
  return normalizeLayerType(value) === 'linear_attention';
}

/** @type {typeof import('./execution-schedule.schema.js').isConvLayerType} */
export function isConvLayerType(value) {
  return normalizeLayerType(value) === 'conv';
}

/** @type {typeof import('./execution-schedule.schema.js').normalizeScheduleLayerType} */
export function normalizeScheduleLayerType(layerType) {
  if (typeof layerType !== 'string') return null;
  const raw = layerType.trim().toLowerCase();
  if (!raw) return null;
  // Schedules also accept hyphenated spellings and pass other layer types through.
  const layerTypeName = normalizeLayerType(raw.replaceAll('-', '_'));
  return layerTypeName === 'sliding_attention' || layerTypeName === 'full_attention' ? layerTypeName : raw;
}

/** @param {unknown} value @param {string} label */
function assertPositiveSafeInt(value, label) {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive safe integer; got ${String(value)}.`);
  }
}

/** @param {unknown} value @param {string} label */
function assertNonNegativeSafeInt(value, label) {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer; got ${String(value)}.`);
  }
}

/** @type {typeof import('./execution-schedule.schema.js').buildLinearScheduleSteps} */
export function buildLinearScheduleSteps(numLayers, layerTypes = null) {
  assertPositiveSafeInt(numLayers, 'schedule.weightLayers');
  /** @type {CompiledExecutionScheduleStep[]} */
  const steps = [];
  for (let i = 0; i < numLayers; i += 1) {
    const rawType = Array.isArray(layerTypes) ? layerTypes[i] : null;
    const loweredType = normalizeScheduleLayerType(rawType) ?? 'full_attention';
    steps.push(Object.freeze({
      stepId: i,
      passId: null,
      weightLayerId: i,
      stateSlotId: i,
      layerType: loweredType,
      isBlockBoundary: false,
      anchorAction: /** @type {ExecutionAnchorAction} */ ('none'),
      readsPriorPass: false,
      loopLayerIndex: null,
    }));
  }
  return Object.freeze(steps);
}

/** @type {typeof import('./execution-schedule.schema.js').deriveFixedLoopScheduleSteps} */
export function deriveFixedLoopScheduleSteps(config, layerTypes = null) {
  const { weightLayers, coreStart, coreEnd, passes, blockSize } = config;
  const coreWidth = coreEnd - coreStart;
  const executionLayers = weightLayers + (passes - 1) * coreWidth;
  const tailCount = weightLayers - coreEnd;
  /** @type {CompiledExecutionScheduleStep[]} */
  const steps = [];

  for (let stepId = 0; stepId < executionLayers; stepId += 1) {
    let weightLayerId;
    let stateSlotId;
    /** @type {number | null} */
    let passId;
    /** @type {ExecutionAnchorAction} */
    let anchorAction = 'none';
    let readsPriorPass = false;
    /** @type {number | null} */
    let loopLayerIndex = null;

    if (stepId < coreStart) {
      weightLayerId = stepId;
      stateSlotId = stepId;
      passId = null;
      if (stepId === coreStart - 1) {
        anchorAction = 'save-prelude';
      }
    } else if (stepId >= executionLayers - tailCount) {
      weightLayerId = stepId - (executionLayers - weightLayers);
      stateSlotId = weightLayerId;
      passId = null;
    } else {
      const relative = stepId - coreStart;
      passId = Math.floor(relative / coreWidth);
      loopLayerIndex = relative % coreWidth;
      weightLayerId = coreStart + loopLayerIndex;
      stateSlotId = passId === 0
        ? weightLayerId
        : weightLayers + relative - coreWidth;
      readsPriorPass = passId > 0;
      if (passId > 0 && loopLayerIndex === 0) {
        anchorAction = 'restore-prelude';
      }
    }

    const rawType = Array.isArray(layerTypes) ? layerTypes[weightLayerId] : null;
    const loweredType = normalizeScheduleLayerType(rawType) ?? 'full_attention';
    steps.push(Object.freeze({
      stepId,
      passId,
      weightLayerId,
      stateSlotId,
      layerType: loweredType,
      isBlockBoundary: weightLayerId % blockSize === 0,
      anchorAction,
      readsPriorPass,
      loopLayerIndex,
    }));
  }

  return Object.freeze(steps);
}

/** @typedef {{ weightLayers: number; executionLayers: number; coreStart: number; coreEnd: number; coreWidth: number; passes: number; blockSize: number; gateRank: number }} FixedLoopGeometry */

/** @param {ExecutionScheduleSchema} raw @param {number | null} expectedWeightLayers @returns {FixedLoopGeometry} */
function validateFixedLoopGeometry(raw, expectedWeightLayers) {
  const weightLayers = raw.weightLayers;
  const coreStart = raw.coreStart;
  const coreEnd = raw.coreEnd;
  const passes = raw.passes;
  const blockSize = raw.blockSize;
  const gateRank = raw.gateRank;

  assertPositiveSafeInt(weightLayers, 'schedule.weightLayers');
  assertPositiveSafeInt(coreStart, 'schedule.coreStart');
  assertPositiveSafeInt(coreEnd, 'schedule.coreEnd');
  assertPositiveSafeInt(passes, 'schedule.passes');
  assertPositiveSafeInt(blockSize, 'schedule.blockSize');
  assertPositiveSafeInt(gateRank, 'schedule.gateRank');

  const wLayers = /** @type {number} */ (weightLayers);
  const cStart = /** @type {number} */ (coreStart);
  const cEnd = /** @type {number} */ (coreEnd);
  const numPasses = /** @type {number} */ (passes);
  const bSize = /** @type {number} */ (blockSize);
  const gRank = /** @type {number} */ (gateRank);

  if (expectedWeightLayers != null && wLayers !== expectedWeightLayers) {
    throw new Error(
      `Execution schedule weightLayers=${wLayers} does not match architecture numLayers=${expectedWeightLayers}.`
    );
  }
  if (numPasses < 2) {
    throw new Error(`Fixed-loop schedule requires passes >= 2; got ${numPasses}.`);
  }
  if (cEnd <= cStart || cEnd >= wLayers) {
    throw new Error(
      `Fixed-loop schedule requires 0 < coreStart < coreEnd < weightLayers; ` +
      `got coreStart=${cStart}, coreEnd=${cEnd}, weightLayers=${wLayers}.`
    );
  }
  if (cStart % bSize !== 0 || cEnd % bSize !== 0 || wLayers % bSize !== 0) {
    throw new Error(
      `Fixed-loop schedule requires coreStart (${cStart}), coreEnd (${cEnd}), and ` +
      `weightLayers (${wLayers}) to align with blockSize=${bSize}.`
    );
  }
  const coreWidth = cEnd - cStart;
  const executionLayers = wLayers + (numPasses - 1) * coreWidth;
  if (raw.executionLayers !== undefined && raw.executionLayers !== executionLayers) {
    throw new Error(
      `Fixed-loop schedule executionLayers=${raw.executionLayers} does not match derived ${executionLayers}.`
    );
  }
  return {
    weightLayers: wLayers,
    executionLayers,
    coreStart: cStart,
    coreEnd: cEnd,
    coreWidth,
    passes: numPasses,
    blockSize: bSize,
    gateRank: gRank,
  };
}

/** @param {readonly ExecutionScheduleStepInput[]} rawSteps @param {FixedLoopGeometry} geometry @param {readonly string[] | null} layerTypes */
function validateExplicitFixedLoopSteps(rawSteps, geometry, layerTypes) {
  if (!Array.isArray(rawSteps) || rawSteps.length !== geometry.executionLayers) {
    throw new Error(
      `Fixed-loop schedule steps must have length ${geometry.executionLayers}; ` +
      `got ${Array.isArray(rawSteps) ? rawSteps.length : typeof rawSteps}.`
    );
  }
  const expectedSteps = deriveFixedLoopScheduleSteps(geometry, layerTypes);
  /** @type {Map<number, number>} */
  const seenSlots = new Map();
  /** @type {CompiledExecutionScheduleStep[]} */
  const normalizedSteps = [];

  for (let i = 0; i < rawSteps.length; i += 1) {
    const rawStep = rawSteps[i];
    const expected = expectedSteps[i];
    if (!rawStep || typeof rawStep !== 'object') {
      throw new Error(`schedule.steps[${i}] must be an object.`);
    }
    const stepId = rawStep.stepId ?? i;
    assertNonNegativeSafeInt(stepId, `schedule.steps[${i}].stepId`);
    if (stepId !== i) {
      throw new Error(`schedule.steps[${i}].stepId must be ${i}; got ${stepId}.`);
    }
    const weightLayerId = rawStep.weightLayerId;
    const stateSlotId = rawStep.stateSlotId;
    assertNonNegativeSafeInt(weightLayerId, `schedule.steps[${i}].weightLayerId`);
    assertNonNegativeSafeInt(stateSlotId, `schedule.steps[${i}].stateSlotId`);

    if (weightLayerId >= geometry.weightLayers) {
      throw new Error(
        `schedule.steps[${i}].weightLayerId=${weightLayerId} out of range [0, ${geometry.weightLayers - 1}].`
      );
    }
    if (stateSlotId >= geometry.executionLayers) {
      throw new Error(
        `schedule.steps[${i}].stateSlotId=${stateSlotId} out of range [0, ${geometry.executionLayers - 1}].`
      );
    }
    if (seenSlots.has(stateSlotId)) {
      const priorStepId = seenSlots.get(stateSlotId);
      throw new Error(
        `Execution schedule aliases stateSlotId=${stateSlotId} between step ${priorStepId} and step ${stepId}. ` +
        'Pass-private temporal caches must never share a state slot.'
      );
    }
    seenSlots.set(stateSlotId, stepId);

    if (weightLayerId !== expected.weightLayerId) {
      throw new Error(
        `schedule.steps[${i}].weightLayerId=${weightLayerId} violates fixed-loop order (expected ${expected.weightLayerId}).`
      );
    }
    const passId = rawStep.passId === undefined ? expected.passId : rawStep.passId;
    if (passId !== expected.passId) {
      throw new Error(
        `schedule.steps[${i}].passId=${String(passId)} violates fixed-loop pass boundary (expected ${String(expected.passId)}).`
      );
    }
    const readsPriorPass = rawStep.readsPriorPass === undefined
      ? expected.readsPriorPass
      : rawStep.readsPriorPass;
    if (readsPriorPass !== expected.readsPriorPass) {
      throw new Error(
        `schedule.steps[${i}].readsPriorPass=${String(readsPriorPass)} violates pass contract (expected ${String(expected.readsPriorPass)}).`
      );
    }
    const anchorAction = rawStep.anchorAction === undefined
      ? expected.anchorAction
      : rawStep.anchorAction;
    if (!EXECUTION_ANCHOR_ACTIONS.includes(anchorAction) || anchorAction !== expected.anchorAction) {
      throw new Error(
        `schedule.steps[${i}].anchorAction="${String(anchorAction)}" violates pass anchor contract (expected "${expected.anchorAction}").`
      );
    }

    const loweredType = rawStep.layerType !== undefined
      ? normalizeScheduleLayerType(rawStep.layerType)
      : expected.layerType;
    if (!loweredType) {
      throw new Error(`schedule.steps[${i}].layerType="${String(rawStep.layerType)}" is invalid.`);
    }
    if (Array.isArray(layerTypes) && loweredType !== expected.layerType) {
      throw new Error(
        `schedule.steps[${i}].layerType="${loweredType}" disagrees with weight layer ${weightLayerId} type "${expected.layerType}".`
      );
    }

    normalizedSteps.push(Object.freeze({
      stepId,
      passId,
      weightLayerId,
      stateSlotId,
      layerType: loweredType,
      isBlockBoundary: expected.isBlockBoundary,
      anchorAction,
      readsPriorPass,
      loopLayerIndex: expected.loopLayerIndex,
    }));
  }

  return Object.freeze(normalizedSteps);
}

/** @param {readonly CompiledExecutionScheduleStep[]} steps @param {number | null} slidingWindow */
function buildSlotSpecs(steps, slidingWindow) {
  const slotCount = steps.length;
  /** @type {CompiledExecutionSlotSpec[]} */
  const slots = new Array(slotCount);
  let slidingSlotCount = 0;
  let fullSlotCount = 0;

  for (const step of steps) {
    if (slots[step.stateSlotId] !== undefined) {
      throw new Error(
        `Execution schedule aliases stateSlotId=${step.stateSlotId} across multiple steps.`
      );
    }
    const isSliding = step.layerType === 'sliding_attention';
    if (isSliding) {
      slidingSlotCount += 1;
    } else if (step.layerType === 'full_attention') {
      fullSlotCount += 1;
    }
    /** @type {'ring' | 'contiguous'} */
    const kvLayout = isSliding && typeof slidingWindow === 'number' && Number.isFinite(slidingWindow) && slidingWindow > 0
      ? 'ring'
      : 'contiguous';
    slots[step.stateSlotId] = Object.freeze({
      stateSlotId: step.stateSlotId,
      weightLayerId: step.weightLayerId,
      passId: step.passId,
      layerType: step.layerType,
      kvLayout,
    });
  }

  for (let slotId = 0; slotId < slotCount; slotId += 1) {
    if (!slots[slotId]) {
      throw new Error(`Execution schedule is missing stateSlotId=${slotId} in [0, ${slotCount - 1}].`);
    }
  }

  return {
    slots: Object.freeze(slots),
    slidingSlotCount,
    fullSlotCount,
  };
}

/** @type {typeof import('./execution-schedule.schema.js').assertExecutionScheduleSessionCompatibility} */
export function assertExecutionScheduleSessionCompatibility(compiledSchedule, session = null) {
  if (!compiledSchedule || compiledSchedule.kind === 'linear' || !session) {
    return;
  }
  if (session.usePostFfnNextInputRMSNormPairFusion === true) {
    throw new Error(
      `Execution schedule kind="${compiledSchedule.kind}" cannot enable usePostFfnNextInputRMSNormPairFusion ` +
      'because pass boundaries and depth-residual inputs do not consume raw previous-layer outputs.'
    );
  }
  if (session.useSandwichRMSNormPairFusion === true) {
    throw new Error(
      `Execution schedule kind="${compiledSchedule.kind}" cannot enable useSandwichRMSNormPairFusion ` +
      'across depth-residual and pass-boundary transitions.'
    );
  }
}

/** @type {typeof import('./execution-schedule.schema.js').assertScheduleSlotGeometry} */
export function assertScheduleSlotGeometry(compiledSchedule, expected = null) {
  if (!compiledSchedule || typeof compiledSchedule !== 'object') {
    throw new Error('assertScheduleSlotGeometry requires a compiled execution schedule.');
  }
  const seen = new Set();
  for (const step of compiledSchedule.steps) {
    if (seen.has(step.stateSlotId)) {
      throw new Error(
        `Compiled execution schedule aliases stateSlotId=${step.stateSlotId}.`
      );
    }
    seen.add(step.stateSlotId);
  }
  if (seen.size !== compiledSchedule.stateSlotCount) {
    throw new Error(
      `Compiled execution schedule slot count mismatch: unique=${seen.size}, declared=${compiledSchedule.stateSlotCount}.`
    );
  }
  if (!expected) {
    return;
  }
  if (expected.stateSlotCount != null && compiledSchedule.stateSlotCount !== expected.stateSlotCount) {
    throw new Error(
      `Execution schedule stateSlotCount=${compiledSchedule.stateSlotCount} does not match expected ${expected.stateSlotCount}.`
    );
  }
  if (expected.slidingSlots != null && compiledSchedule.slidingSlotCount !== expected.slidingSlots) {
    throw new Error(
      `Execution schedule sliding slot count=${compiledSchedule.slidingSlotCount} does not match expected ${expected.slidingSlots}.`
    );
  }
  if (expected.fullSlots != null && compiledSchedule.fullSlotCount !== expected.fullSlots) {
    throw new Error(
      `Execution schedule full-attention slot count=${compiledSchedule.fullSlotCount} does not match expected ${expected.fullSlots}.`
    );
  }
  if (expected.requireSlidingRing === true) {
    for (const slot of compiledSchedule.slots) {
      if (slot.layerType === 'sliding_attention' && slot.kvLayout !== 'ring') {
        throw new Error(
          `Execution schedule sliding slot ${slot.stateSlotId} resolved kvLayout="${slot.kvLayout}", expected "ring".`
        );
      }
      if (slot.layerType === 'full_attention' && slot.kvLayout !== 'contiguous') {
        throw new Error(
          `Execution schedule full-attention slot ${slot.stateSlotId} resolved kvLayout="${slot.kvLayout}", expected "contiguous".`
        );
      }
    }
  }
}

/** @type {typeof import('./execution-schedule.schema.js').validateExecutionV1Schedule} */
export function validateExecutionV1Schedule(schedule) {
  if (schedule == null) return null;
  if (typeof schedule !== 'object' || Array.isArray(schedule)) {
    throw new Error('execution.schedule must be an object or null.');
  }
  if (!EXECUTION_SCHEDULE_KINDS.includes(schedule.kind)) {
    throw new Error(
      `execution.schedule.kind must be one of ${EXECUTION_SCHEDULE_KINDS.join(', ')}; got "${String(schedule.kind)}".`
    );
  }
  if (schedule.kind === 'linear') {
    if (schedule.weightLayers !== undefined) {
      assertPositiveSafeInt(schedule.weightLayers, 'execution.schedule.weightLayers');
    }
    return schedule;
  }
  const geometry = validateFixedLoopGeometry(schedule, null);
  if (schedule.steps !== undefined) {
    validateExplicitFixedLoopSteps(schedule.steps, geometry, null);
  }
  if (schedule.expectedSlotCounts != null) {
    const exp = schedule.expectedSlotCounts;
    if (typeof exp !== 'object' || Array.isArray(exp)) {
      throw new Error('execution.schedule.expectedSlotCounts must be an object.');
    }
    if (exp.sliding !== undefined) assertNonNegativeSafeInt(exp.sliding, 'execution.schedule.expectedSlotCounts.sliding');
    if (exp.full !== undefined) assertNonNegativeSafeInt(exp.full, 'execution.schedule.expectedSlotCounts.full');
  }
  return schedule;
}

/** @type {typeof import('./execution-schedule.schema.js').compileExecutionSchedule} */
export function compileExecutionSchedule(rawSchedule, options) {
  const {
    numLayers,
    layerTypes = null,
    slidingWindow = null,
    session = null,
  } = options ?? {};
  assertPositiveSafeInt(numLayers, 'compileExecutionSchedule.numLayers');

  const loweredLayerTypes = Array.isArray(layerTypes)
    ? layerTypes.map((lt, idx) => {
      const normalized = normalizeScheduleLayerType(lt);
      if (!normalized) {
        throw new Error(`Invalid layerTypes[${idx}]="${String(lt)}" in execution schedule compilation.`);
      }
      return normalized;
    })
    : null;

  if (loweredLayerTypes && loweredLayerTypes.length !== numLayers) {
    throw new Error(
      `compileExecutionSchedule requires layerTypes.length (${loweredLayerTypes.length}) === numLayers (${numLayers}).`
    );
  }

  if (rawSchedule == null || rawSchedule.kind === 'linear') {
    if (rawSchedule?.weightLayers !== undefined && rawSchedule.weightLayers !== numLayers) {
      throw new Error(
        `Linear schedule weightLayers=${rawSchedule.weightLayers} does not match numLayers=${numLayers}.`
      );
    }
    const steps = buildLinearScheduleSteps(numLayers, loweredLayerTypes);
    const { slots, slidingSlotCount, fullSlotCount } = buildSlotSpecs(steps, slidingWindow);
    return Object.freeze({
      kind: /** @type {'linear'} */ ('linear'),
      weightLayers: numLayers,
      executionLayers: numLayers,
      stateSlotCount: numLayers,
      coreStart: null,
      coreEnd: null,
      coreWidth: 0,
      passes: 1,
      blockSize: null,
      gateRank: null,
      steps,
      slots,
      slotLayerTypes: Object.freeze(slots.map((slot) => slot.layerType)),
      slidingSlotCount,
      fullSlotCount,
      expectedSlotCounts: null,
    });
  }

  validateExecutionV1Schedule(rawSchedule);
  const geometry = validateFixedLoopGeometry(rawSchedule, numLayers);
  const steps = rawSchedule.steps !== undefined
    ? validateExplicitFixedLoopSteps(rawSchedule.steps, geometry, loweredLayerTypes)
    : deriveFixedLoopScheduleSteps(geometry, loweredLayerTypes);
  const { slots, slidingSlotCount, fullSlotCount } = buildSlotSpecs(steps, slidingWindow);

  const expectedSlotCounts = rawSchedule.expectedSlotCounts
    ? Object.freeze({
      sliding: rawSchedule.expectedSlotCounts.sliding ?? null,
      full: rawSchedule.expectedSlotCounts.full ?? null,
    })
    : null;

  /** @type {CompiledExecutionSchedule} */
  const compiled = Object.freeze({
    kind: /** @type {'fixed-loop'} */ ('fixed-loop'),
    weightLayers: geometry.weightLayers,
    executionLayers: geometry.executionLayers,
    stateSlotCount: geometry.executionLayers,
    coreStart: geometry.coreStart,
    coreEnd: geometry.coreEnd,
    coreWidth: geometry.coreWidth,
    passes: geometry.passes,
    blockSize: geometry.blockSize,
    gateRank: geometry.gateRank,
    steps,
    slots,
    slotLayerTypes: Object.freeze(slots.map((slot) => slot.layerType)),
    slidingSlotCount,
    fullSlotCount,
    expectedSlotCounts,
  });

  if (expectedSlotCounts) {
    assertScheduleSlotGeometry(compiled, {
      stateSlotCount: geometry.executionLayers,
      slidingSlots: expectedSlotCounts.sliding,
      fullSlots: expectedSlotCounts.full,
      requireSlidingRing: slidingSlotCount > 0 && typeof slidingWindow === 'number' && Number.isFinite(slidingWindow) && slidingWindow > 0,
    });
  } else {
    assertScheduleSlotGeometry(compiled, {
      stateSlotCount: geometry.executionLayers,
    });
  }

  assertExecutionScheduleSessionCompatibility(compiled, session);
  return compiled;
}
