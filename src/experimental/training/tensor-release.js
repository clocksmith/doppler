import { releaseBuffer } from '../../memory/buffer-pool.js';

/** @type {import('./tensor-release.js').releaseTensor} */
export function releaseTensor(tensor) {
  if (tensor?.buffer) releaseBuffer(tensor.buffer);
}

/** @type {import('./tensor-release.js').releaseTensorMap} */
export function releaseTensorMap(tensors) {
  if (!tensors) return;
  for (const tensor of Object.values(tensors)) releaseTensor(tensor);
}

/** @type {import('./tensor-release.js').releaseProjectionGradients} */
export function releaseProjectionGradients(gradients) {
  if (!gradients) return;
  releaseTensor(gradients.A);
  releaseTensor(gradients.B);
}

/** @type {import('./tensor-release.js').releaseLoraGradients} */
export function releaseLoraGradients(projections) {
  if (!projections) return;
  for (const gradients of Object.values(projections)) releaseProjectionGradients(gradients);
}

/** @type {import('./tensor-release.js').disposePrefillSnapshot} */
export function disposePrefillSnapshot(result) {
  const cache = result?.cache;
  if (typeof cache?.destroy === 'function') {
    cache.destroy();
  } else if (typeof cache?.clear === 'function') {
    cache.clear();
  }
}
