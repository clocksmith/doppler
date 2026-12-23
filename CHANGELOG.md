# Changelog

The package was published as `doppler-gpu` through 0.7.8 and renamed to `dopplerx` with a version reset
to 0.1.x. Notes for the `doppler-gpu` versions are kept outside the runtime archive in
`docs/status/archive/`: `package-changelog-through-0.7.9.md` and its two earlier snapshots. DopplerX
0.1.5 to 0.2.0 are in `package-changelog-dopplerx-through-0.2.0.md` there.

## Unreleased

- Prompt reading and embeddings are faster on GPUs whose subgroups are exactly 32 lanes wide
  (Apple among them): new attention, Q4_K projection and recurrent prefill kernels for
  `qwen-3-embedding-0-6b-q4k-ehf16-af32` and `qwen-3-5-0-8b-q4k-ehaf16`. Other GPUs and models
  keep the kernels their manifests name.
- Text generation with `qwen-3-5-0-8b-q4k-ehaf16` is faster on the same GPUs: a new Q4_K
  matrix-vector kernel for the per-token projections and the output layer.
- `qwen3-embedding-0.6b` loads by name.
- `embedBatch` reads several texts in one prefill when each gets the result it would get alone.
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

## DopplerX 0.2.11 (2026-12-07)

- Accept per-request thinking controls, advertise supported thinking capabilities,
  and report the applied setting as `thinkingApplied`.
- Reject TurboQuant production mode until the observed first-token divergence
  is fixed. The default ordinary KV path is unchanged.
- Finish the rename from `doppler-gpu`. The Node quickstart cache moves to
  `~/.cache/dopplerx/models`; a complete model under `~/.cache/doppler-gpu/models`
  is moved there on first use instead of downloaded again. `doppler-serve`
  receipts report `runtime: 'dopplerx'` and `runtimePath: 'dopplerx.chatText'`
  (receipts recorded before the rename still validate). The `doppler-gpu` command
  remains as a deprecated alias.
- Add `packages/doppler-gpu`, the 0.8.0 forwarding release of the former package
  name: it depends on `dopplerx`, re-exports every subpath, and warns on import
  and from its command. Every `doppler-gpu` version is deprecated on npm.

## DopplerX 0.2.10

- Unify thinking prompt behavior and enforce the Inkling text prefill setting
  when thinking is off.
