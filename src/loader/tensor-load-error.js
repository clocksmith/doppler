export function getTensorShardIndices(location) {
  if (Array.isArray(location?.spans) && location.spans.length > 0) {
    return Array.from(
      new Set(location.spans.map((span) => span?.shardIndex).filter(Number.isInteger))
    );
  }
  return Number.isInteger(location?.shardIndex) ? [location.shardIndex] : [];
}

export function annotateWeightLoadError(error, details = {}) {
  if (!error || typeof error !== 'object') {
    return error;
  }
  const existingDetails = error.details && typeof error.details === 'object'
    ? error.details
    : {};
  error.details = {
    ...existingDetails,
    weightLoadFailure: {
      ...(existingDetails.weightLoadFailure && typeof existingDetails.weightLoadFailure === 'object'
        ? existingDetails.weightLoadFailure
        : {}),
      ...details,
    },
  };
  return error;
}


export function annotateTensorLoadError(error, name, location, details = {}) {
  return annotateWeightLoadError(error, {
    tensorName: name,
    tensorRole: location?.role ?? null,
    tensorDtype: location?.dtype ?? null,
    tensorShape: Array.isArray(location?.shape) ? [...location.shape] : null,
    tensorSizeBytes: Number.isFinite(location?.size) ? location.size : null,
    tensorShardIndices: getTensorShardIndices(location),
    ...details,
  });
}
