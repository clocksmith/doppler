// The `dopplerx/compat` entry for browsers: every name of src/index.js, with the browser model API.
export { DOPPLER_VERSION } from '../version.js';
export {
  GENERATION_CONTRACT,
  GenerationError,
  resolveGenerationOptions,
  validateGenerationInput,
} from '../config/generation-contract.js';
export {
  doppler,
  doppler as dr,
  generate,
  load,
  open,
  openCapsule,
} from './doppler-api.browser.js';
export { createDopplerProvider } from './provider.js';
export { createCapsuleStreamAccumulator, capsuleOperationSnapshots } from './runtime/capsule-operation-stream.js';
