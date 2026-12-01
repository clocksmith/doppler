export declare function createAbortError(message?: string): Error;
export { isCancellation } from '../../errors/doppler-error.js';
export declare function fetchWithRetry(
  url: string | URL,
  options?: RequestInit
): Promise<Response>;

