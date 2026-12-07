const NOTICE = "doppler-gpu was renamed to dopplerx. This package only forwards to dopplerx; install dopplerx and import from \"dopplerx\" instead. Migration: https://github.com/clocksmith/doppler/blob/main/docs/api/migration-0.2.md";
const key = Symbol.for('doppler-gpu.forward.warned');
if (!globalThis[key]) {
  globalThis[key] = true;
  if (typeof process !== 'undefined' && typeof process.emitWarning === 'function') {
    process.emitWarning(NOTICE, { type: 'DeprecationWarning', code: 'DOPPLER_GPU_RENAMED' });
  } else if (typeof console !== 'undefined') {
    console.warn(`[deprecated] ${NOTICE}`);
  }
}
