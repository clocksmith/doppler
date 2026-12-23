# Changelog

The package was published as `doppler-gpu` through 0.7.8 and renamed to `dopplerx` with a version reset
to 0.1.x. Notes for the `doppler-gpu` versions are kept outside the runtime archive in
`docs/status/archive/`: `package-changelog-through-0.7.9.md` and its two earlier snapshots. DopplerX
0.1.5 to 0.2.0 are in `package-changelog-dopplerx-through-0.2.0.md` there, and 0.2.10 and 0.2.11 in
`package-changelog-dopplerx-0.2.10-to-0.2.11.md`.

## DopplerX 0.2.15 (2026-12-23)

- Prompt reading and embeddings are faster on GPUs whose subgroups are exactly 32 lanes wide
  (Apple among them): new attention, Q4_K projection and recurrent prefill kernels for
  `qwen-3-embedding-0-6b-q4k-ehf16-af32` and `qwen-3-5-0-8b-q4k-ehaf16`. Other GPUs and models
  keep the kernels their manifests name.
- Text generation with `qwen-3-5-0-8b-q4k-ehaf16` is faster on the same GPUs: a new Q4_K
  matrix-vector kernel for the per-token projections and the output layer.
- `qwen3-embedding-0.6b` loads by name.
- `embedBatch` reads several texts in one prefill when each gets the result it would get alone.
- A Q4_K word table can be read directly by the new `gather_q4k_vec4` kernel and shared with a tied
  output layer, so a model needs no separate F16 table. Qwen 3.5 0.8B stored this way
  (`qwen-3-5-0-8b-text-q4k-af32`) is 436 MB instead of 1,080 MB for text. It loads by name as
  `qwen3-0.8b-text` and needs a GPU that allows a 143 MB storage buffer; `qwen3-0.8b` is unchanged.
- Reopening a model saved with `cache: 'opfs'` checks each shard as it is read instead of checking
  every shard first. A damaged copy is still refused, and imported again.
- Saving a model with `cache: 'opfs'` is faster: a browser hashes each download with WebCrypto, and
  the next download starts as soon as one ends.
- A text load no longer fetches a vision or audio shard early.
- Loading a model by URL downloads and checks every shard once. It used to download each shard
  twice, and to hash it in JavaScript in the browser.

## DopplerX 0.2.14 (2026-12-09)

- Qwen4-35B-A3B decode: subgroup dual-nibble Q4 MoE route, structural
  bind-group cache and HC PreparedDecodeWorkspace reuse, F16 HC decode
  projections, and layer-ahead submit (Jupiter quiet host: 10.31 to 17.69
  decode tok/s, exact 32-token greedy parity).
- Node WebGPU defaults enable `vulkan_enable_f16_on_nvidia`, so Dawn exposes
  `shader-f16` on NVIDIA Vulkan drivers older than 615.71 (Jetson Orin 540.4)
  instead of widening every f16 path to f32. `probeShaderF16` still disables
  f16 when a compile fails.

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
