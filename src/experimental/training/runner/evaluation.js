
export function resolveTelemetrySettings(config) {
  const telemetry = config?.training?.telemetry || {};
  const mode = telemetry.mode === 'window' || telemetry.mode === 'epoch'
    ? telemetry.mode
    : 'step';
  const windowSize = Math.max(1, Math.floor(Number(telemetry.windowSize) || 1));
  const emitNaNInfCounters = telemetry.emitNaNInfCounters !== false;
  const alerts = telemetry.alerts && typeof telemetry.alerts === 'object'
    ? telemetry.alerts
    : {};
  const thresholds = alerts.thresholds && typeof alerts.thresholds === 'object'
    ? alerts.thresholds
    : {};
  const normalizeThreshold = (value) => {
    if (value === null || value === undefined) return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  };
  return {
    mode,
    windowSize,
    emitNaNInfCounters,
    alertsEnabled: alerts.enabled === true,
    failOnAlert: alerts.failOnAlert === true,
    thresholds: {
      maxStepTimeMs: normalizeThreshold(thresholds.maxStepTimeMs),
      maxGradientNorm: normalizeThreshold(thresholds.maxGradientNorm),
      maxNaNCount: normalizeThreshold(thresholds.maxNaNCount),
      maxInfCount: normalizeThreshold(thresholds.maxInfCount),
      maxSaturationCount: normalizeThreshold(thresholds.maxSaturationCount),
      minEffectiveLr: normalizeThreshold(thresholds.minEffectiveLr),
    },
  };
}
