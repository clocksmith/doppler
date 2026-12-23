# DopplerX 0.2.12 and 0.2.13 changelog

Moved out of the runtime archive. Current notes are in the root `CHANGELOG.md`.

## DopplerX 0.2.13 (2026-12-08)

- Support Qwen4-35B-A3B (`qwen-4-35b-a3b-text-q4k-ehf16-af32`) on `!hasF16`
  GPUs (including Orin) with F32-widened activations, conversion contract, and
  explicit `onLogits` observation support.
- Support split F32 GPU `lm_head` loading/execution and remove `enable f16;`
  requirement from `cast_f16_to_f32.wgsl` via `unpack2x16float`.
- Fix `scatter_add_dynamic` workgroup count calculation (`numTokens * hiddenSize`)
  and add `RoutedExpertCache.#allocate` `clearBuffer` initialization before
  `queue.writeBuffer` so Dawn/Vulkan retires lazy zero-init prior to
  `copyBufferToBuffer` reads.

## DopplerX 0.2.12 (2026-12-07)

- Forward `allowAdvisoryQuotaBypass`, `maxAuthorizedBytes`, and
  `requestPersistence` cleanly in `ensureModelCachedSource`.
- Optimize Inkling 2 Mini decode attention (`BK = 4` tiled dot reductions,
  workgroup `q`/`rel_states` caching, branched `from_new` loads, and 2-pass
  Split-K with single sink initialization in `inkling_attention_split_k_reduce`),
  cutting 1,000-token decode step wall median on AMD RDNA-3 from `229.71 ms` to
  `124.91 ms` with exact greedy token parity.
- Add released Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text` and `qwen4exp`
  GGUF) text source contracts and BigInt PLE normalization (`10M` vocab base,
  `512` padding, `128` parts, `hc_lowrank = 256`, `indexer_head_dim = 128`),
  keeping Flash-Next defaults and existing tolerances unchanged.
