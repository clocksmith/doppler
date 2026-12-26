import { log } from '../debug/index.js';

const loggedSelections = new Set();

/** @type {typeof import('./kernel-selection-log.js').logKernelSelectionOnce} */
export function logKernelSelectionOnce(operation, payload) {
  const key = `${operation}:${payload.variant ?? 'unknown'}`;
  if (loggedSelections.has(key)) {
    return;
  }
  loggedSelections.add(key);
  const reason = payload.reason ? ` reason=${payload.reason}` : '';
  log.info('KernelSelect', `${operation} variant=${payload.variant ?? 'unknown'}${reason}`);
}

let isWarmed = false;

export function markWarmed() {
  if (isWarmed) return;
  isWarmed = true;
  log.debug('KernelCache', 'Warmed');
}
