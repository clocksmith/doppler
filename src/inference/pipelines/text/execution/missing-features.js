const FEATURES = [
  { name: 'subgroups', grant: { hasSubgroups: true } },
  { name: 'shader-f16', grant: { hasF16: true } },
];

// Compiling again as if the device had a feature shows whether that feature would be enough.
/** @type {import('./missing-features.js').nameMissingFeatures} */
export function nameMissingFeatures(error, options, compile) {
  const capabilities = options.capabilities;
  if (!(error instanceof Error) || !capabilities || typeof capabilities !== 'object') return error;
  const missing = FEATURES.filter(({ grant }) => Object.keys(grant).some((key) => Reflect.get(capabilities, key) === false));
  const attempts = missing.map((feature) => [feature]);
  if (missing.length > 1) attempts.push(missing);
  for (const features of attempts) {
    try {
      compile({ ...options, capabilities: Object.assign({ ...capabilities }, ...features.map(({ grant }) => grant)) });
    } catch {
      continue;
    }
    const names = features.map(({ name }) => `"${name}"`).join(' and ');
    error.message += ` The model compiles for a device with the WebGPU ${names} feature${features.length > 1 ? 's' : ''}, which this device does not offer.`;
    return error;
  }
  return error;
}
