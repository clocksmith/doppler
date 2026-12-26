import {
  createAbortError as createNamedAbortError,
  isCancellation,
  waitUnlessAborted,
} from '../../errors/doppler-error.js';
import {
  getInitialRetryDelayMs,
  getMaxRetries,
  getMaxRetryDelayMs,
} from '../download-types.js';

export { isCancellation };

/** @type {typeof import('./retry.js').createAbortError} */
export function createAbortError(message = 'Download aborted') {
  return createNamedAbortError(message);
}

// ============================================================================
// Fetch Operations
// ============================================================================


/** @type {typeof import('./retry.js').fetchWithRetry} */
export async function fetchWithRetry(url, options = {}) {
  
  let lastError;
  const maxRetries = getMaxRetries();
  let delay = getInitialRetryDelayMs();

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await fetch(url, {
        ...options,
        signal: options.signal
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }

      return response;
    } catch (error) {
      lastError =  (error);

      if (isCancellation(error, options.signal)) {
        throw error;
      }

      // Don't retry on 4xx errors (except 429)
      if ( (error).message.includes('HTTP 4') && ! (error).message.includes('HTTP 429')) {
        throw error;
      }

      if (attempt < maxRetries) {
        await waitUnlessAborted(delay, options.signal);
        delay = Math.min(delay * 2, getMaxRetryDelayMs());
      }
    }
  }

  throw  (lastError);
}
