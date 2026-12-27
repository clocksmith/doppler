// =============================================================================
// Layer Pattern Schema
// =============================================================================

export function computeGlobalLayers(
  pattern,
  numLayers
) {
  if (pattern.attentionLayers) {
    // Legacy: use explicit array (filtered to valid range)
    return pattern.attentionLayers.filter(i => i < numLayers);
  }

  const patternType = pattern.type ?? null;
  const globalPattern = pattern.globalPattern ?? (patternType === 'every-n' ? 'every-n' : null);

  if (!globalPattern) {
    // Default: all layers are global
    return Array.from({ length: numLayers }, (_, i) => i);
  }

  switch (globalPattern) {
    case 'even':
      return Array.from({ length: numLayers }, (_, i) => i).filter(i => i % 2 === 0);
    case 'odd':
      return Array.from({ length: numLayers }, (_, i) => i).filter(i => i % 2 === 1);
    case 'every-n': {
      const n = pattern.period;
      if (!Number.isInteger(n) || n <= 0) {
        throw new Error('layerPattern.period must be a whole number above 0 for every-n patterns.');
      }
      const { offset } = pattern;
      if (!Number.isInteger(offset)) {
        throw new Error('layerPattern.offset must be a whole number for every-n patterns.');
      }
      return Array.from({ length: numLayers }, (_, i) => i).filter(i => (((i - offset) % n + n) % n) === 0);
    }
    default:
      return Array.from({ length: numLayers }, (_, i) => i);
  }
}
