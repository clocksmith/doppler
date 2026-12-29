import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';

// A published manifest keeps the digest of the shader it was converted with. These are the
// digests of shaders that changed since, by the change that replaced them.
const EARLIER_DIGESTS = {
  // Sampling without a sort replaced the top-k heaps; argmax in the same file did not change.
  'sample.wgsl#sample_single_pass': ['sha256:f2377b2a58c2eeb695a6f6f7ad877630bdba5e74d5dc1a8d919cd73b360d4870'],
  // Published manifests predating striped RMSNorm, residual cleanup, streaming attention, and coalesced matmul.
  'rmsnorm.wgsl#main': ['sha256:4f4d144735bdff86b8567346ba7ea7b82fe68a2ac9656ba1577106158af9bc7c'],
  'residual.wgsl#main': ['sha256:abd19bc08ad668a7cad562e2bc0a4be1aa8827ad4300d8d474b7fc2af4c27117'],
  'attention_streaming_f16kv.wgsl#main': ['sha256:c3ec920699a81ee6df04a64eb0ea2477bec168ebb809af29f2d4b0924a4bdf8f'],
  'matmul_f16w_f32a.wgsl#main': ['sha256:027a8f1cd9713cbe0b0ada160bd175e0542bb90896ad85441b023522d9a1befc'],
  // 2D d-split prefill attention replaced the 1D per-query loops.
  'attention_head256_f16kv.wgsl#main': ['sha256:4e1eafa0a5e407c99714d04f0e75f3834e1156bcb25579892f248d95aae197da'],
  'attention_head512_f16kv.wgsl#main': ['sha256:fe8bc99230a5ee4c969ba1cf9eca289ad936d14f1f87c12a7ca95640cdd8d89e'],
  'attention_head512_f16.wgsl#main': ['sha256:53c50d3a39c8469b136aafb1267a73127e37620c28cba40dc4f4b35f26b6e866'],
};

export function isPublishedKernelDigest({ kernel, entry }, digest) {
  const reference = `${kernel}#${entry}`;
  return digest === `sha256:${KERNEL_REF_CONTENT_DIGESTS[reference]}`
    || (EARLIER_DIGESTS[reference] ?? []).includes(digest);
}
