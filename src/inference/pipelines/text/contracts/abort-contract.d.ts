import { DopplerErrorBase } from '../../../../errors/doppler-error.js';
export declare class AbortError extends DopplerErrorBase {
  code: 'ABORT_ERR';
  constructor(message?: string);
}

export { isAbortError, isCancellation } from '../../../../errors/doppler-error.js';
export declare function assertNotAborted(signal?: AbortSignal | null): void;
