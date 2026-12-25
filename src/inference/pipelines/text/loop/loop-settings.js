const SOURCE_SETTINGS = /** @type {const} */ ([
  'sconvKernelSize', 'dRel', 'relExtent', 'qkL2ClipThreshold', 'relL2ClipThreshold', 'logScalingAlpha',
  'logScalingNFloor', 'mlpGateSoftcap', 'mlpUpSoftcap', 'routeScale',
]);

/** @param {unknown} value @param {string} field @returns {number} */
function requirePositive(value, field) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new Error(
      `[InklingLoop] A fixed-loop model needs a positive ${field}; got ${JSON.stringify(value)}. Re-convert the model or fix the manifest.`
    );
  }
  return value;
}

/** @type {typeof import('./loop-settings.js').resolveLoopSettings} */
export function resolveLoopSettings(config) {
  const source = config.loopArchitecture ?? {};
  const settings = /** @type {import('./loop-settings.js').LoopSettings} */ ({
    rmsNormEps: requirePositive(config.rmsNormEps, 'rmsNormEps'),
    slidingWindow: requirePositive(config.slidingWindow, 'slidingWindow'),
    gateRank: requirePositive(config.executionSchedule?.gateRank ?? source.gateRank, 'executionSchedule.gateRank'),
  });
  for (const field of SOURCE_SETTINGS) settings[field] = requirePositive(source[field], `loopArchitecture.${field}`);
  return settings;
}
