import { DopplerErrorBase } from '../../../../errors/doppler-error.js';

export { isAbortError, isCancellation } from '../../../../errors/doppler-error.js';

// AbortSignal contract: public inference primitives reject with AbortError at
// checkpoints between dispatches. WebGPU does not expose mid-dispatch cancel.
export class AbortError extends DopplerErrorBase {
  constructor(message = 'Doppler: aborted') {
    super(message);
    this.name = 'AbortError';
    this.code = 'ABORT_ERR';
  }
}

/** @type {typeof import('./abort-contract.js').assertNotAborted} */
export function assertNotAborted(signal) {
  if (signal?.aborted) {
    throw new AbortError(
      typeof signal.reason === 'string' ? signal.reason : 'Doppler: aborted'
    );
  }
}
