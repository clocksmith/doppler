import path from 'node:path';

/**
 * Parse standard CLI arguments shared across `tools/record-*.js` evidence recorders.
 * @param {string[]} argv
 * @param {{ defaultPolicyPath: string, extraValueFlags?: Record<string, { key: string, defaultValue: string }> }} config
 */
export function parseRecordEvidenceArgs(argv, { defaultPolicyPath, extraValueFlags = {} }) {
  const options = {
    policyPath: defaultPolicyPath,
    capturePath: '',
    outputPolicyPath: '',
    replace: false,
    apply: false,
    json: false,
  };
  for (const spec of Object.values(extraValueFlags)) {
    options[spec.key] = spec.defaultValue;
  }
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index];
    if (token === '--policy') options.policyPath = argv[++index] || '';
    else if (token === '--capture') options.capturePath = argv[++index] || '';
    else if (token === '--out') options.outputPolicyPath = argv[++index] || '';
    else if (token === '--replace') options.replace = true;
    else if (token === '--apply') options.apply = true;
    else if (token === '--json') options.json = true;
    else if (Object.hasOwn(extraValueFlags, token)) {
      options[extraValueFlags[token].key] = argv[++index] || '';
    } else {
      throw new Error(`Unknown argument: ${token}`);
    }
  }
  if (!options.capturePath) throw new Error('--capture is required.');
  if (options.apply && options.outputPolicyPath) throw new Error('--apply and --out are mutually exclusive.');
  if (options.apply) options.outputPolicyPath = options.policyPath;
  if (!options.outputPolicyPath) throw new Error('--out is required unless --apply is used.');
  if (!options.apply && path.resolve(options.outputPolicyPath) === path.resolve(options.policyPath)) {
    throw new Error('Writing the source policy requires explicit --apply.');
  }
  return options;
}
