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
  'attention_head128_f16kv.wgsl#main': ['sha256:559a3da4f3f5dcc4671f5a9b429a84209340a66a6e17f583bb329b2e23832c9b'],
  'attention_small.wgsl#main': ['sha256:6752ddd7ab53e6235c9b5b1a9515141c0d111df7fac9f4c0d7a38f9943490ed4'],
  'attention_small_f16kv.wgsl#main': ['sha256:ad3bb913c17167eb28fefc6abd24602ea0f148bc22a2b5f437eeffcc6f7fc668'],
  'attention_small_f16.wgsl#main': ['sha256:376975a8192191e38a88ef255b36a33f9c33abff18da36002a7b0cf309f44662'],
  'attention_small_two_sided.wgsl#main': ['sha256:b562ba9b99a0fc6319554871c40f25f648fef51d5f5e658efeb74c18f747217b'],
  // Coalesced tile loads/stores in f16, bf16w_f32a, and compensated_f32 matmuls.
  'matmul_f16.wgsl#main': ['sha256:b2a7e4a4db27d008da957225b361ef688f299ece792c844e2d2542b21d3fdfbe'],
  'matmul_f16.wgsl#main_vec4': ['sha256:b398bdcd0f4900fdfd743e47d6c31e5f359409976e6b860b838adc98647ba25f'],
  'matmul_bf16w_f32a.wgsl#main': ['sha256:57e8ebd35a3d0963db3db6b7b54f25a8e0cccb9e3e2d0d1d9a2b96b2bcc77344'],
  'matmul_compensated_f32.wgsl#main': ['sha256:129b37db17977c5e334f1b483c97ff1bc385a303bff89497e8d644c60eb22775'],
  // K=32 padded vec4 register-tiled prefill matmuls.
  'matmul_f16w_f32a_tiled.wgsl#main': ['sha256:5dada68240a47e2fcf916ae1467d89010a27a22588f097c1523f7ee6c9e9377a'],
  'matmul_f16_tiled.wgsl#main': ['sha256:64ad58019d4fc9fd3d92da156bf451f06af708d80b1792e6a204dbe3e05afffa'],
  // 2D d-split vec4 prefill attention for head_dim <= 64.
  'attention.wgsl#main': ['sha256:9e066a9a201a8b10707995a4b64322c68641873afb017e8f96d5249edc6caf55'],
  'attention_f16kv.wgsl#main': ['sha256:333852ea525656aa7f9fa24509791f253b17abb7e1bc59ca95ef9548038db4eb'],
  'attention_f16.wgsl#main': ['sha256:b051dcd77296f3e7e463b97cdd4267ba903cc90d62b95dafec4bce68c5e90cb3'],
  // Coalesced 64x64x32 Q4_K prefill tiled matmul.
  'fused_matmul_q4_prefill_tiled_f16.wgsl#main': ['sha256:d44a8d727ccfb0ea84a60aa4c7f521caf696570cbbce7b7e9378086c50521ca0'],
  // Cooperative multi-column / vec4 F16 GEMV (matmul_gemv_subgroup.wgsl).
  'matmul_gemv_subgroup.wgsl#main': ['sha256:4580bf1b828a185612ccec3d59669430826a7bc4d7dadd92716b3ba98d277d0d'],
  'matmul_gemv_subgroup.wgsl#main_cols64': ['sha256:b2b69d751ac0fc734eede7ea8d0c3d10d6d9335d30cd23dee5bbfdb40b240d88'],
  'matmul_gemv_subgroup.wgsl#main_multicol': ['sha256:e41f94574d5ac54dd2710036da5d5acc643a483b79b2d74b86825efdaaa7438f'],
  'matmul_gemv_subgroup.wgsl#main_vec4': ['sha256:2ea9aea659367210fbf61d922c0d4ee17cdac68ffb506b3bc5516e498071e011'],
  // Vectorized chunked shared-A Q4_K multicol f16a GEMV (+ f32acc alias).
  'fused_matmul_q4_multicol_f16a.wgsl#main_multicol_f16a': ['sha256:bde56c42f6e8a6b4bf5ceaf32b117c6a48c5341801976e049cd48b5f5a768e13'],
  'fused_matmul_q4_multicol_f16a_f32acc.wgsl#main_multicol_f16a_f32acc': ['sha256:6fa72c1d1d1091e5318161df337474ae2a87042a7e51103fcadef418f57659a9'],
  // Vectorized chunked shared-A Q4_K f32 GEMV / multicol and decoupled standalone moe_route_q4_f32.
  'fused_matmul_q4.wgsl#main_gemv': ['sha256:02029c2254c8ddb4c2051c4322e6b11ddbcf555e27d233e7fe73277edfa0f3f7'],
  'fused_matmul_q4.wgsl#main_multicol': ['sha256:53d5573ae047f553dac3c226507c6e1d80a2a2a2939acb65acd8092dd229677b'],
  'moe_route_q4_f32.wgsl#main_multicol': ['sha256:22a02228b1425e2b7354b4e87c275f7b0de166925fd7cf30945d675c37aa86c8'],
  // Vectorized chunked shared-A Q4_K batched multicol shared prefill matmul (and row-invariant loop update).
  'fused_matmul_q4_batched_multicol_shared.wgsl#main': [
    'sha256:142817adcacb28750a92793996cd15c2d9fe13d03e0c2d0aadf3e674dc7a35d6',
    'sha256:3a8029f2420839afff9b63cc3303c5197766ce0b91fe7497006da1f916cb2103',
  ],
};

export function isPublishedKernelDigest({ kernel, entry }, digest) {
  const reference = `${kernel}#${entry}`;
  return digest === `sha256:${KERNEL_REF_CONTENT_DIGESTS[reference]}`
    || (EARLIER_DIGESTS[reference] ?? []).includes(digest);
}
