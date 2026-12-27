import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';

// A published manifest keeps the digest of the shader it was converted with. These are the
// digests of shaders that changed since, by the change that replaced them.
const EARLIER_DIGESTS = {
  // Sampling without a sort replaced the top-k heaps; argmax in the same file did not change.
  'sample.wgsl#sample_single_pass': ['sha256:f2377b2a58c2eeb695a6f6f7ad877630bdba5e74d5dc1a8d919cd73b360d4870'],
};

export function isPublishedKernelDigest({ kernel, entry }, digest) {
  const reference = `${kernel}#${entry}`;
  return digest === `sha256:${KERNEL_REF_CONTENT_DIGESTS[reference]}`
    || (EARLIER_DIGESTS[reference] ?? []).includes(digest);
}
