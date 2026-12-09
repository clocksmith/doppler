# Changelog

Historical package notes are preserved outside the runtime archive in
`docs/status/archive/package-changelog-through-0.6.1.md` and the earlier
`package-changelog-through-0.4.15.md` snapshot in that directory.

The package was published as `doppler-gpu` through 0.7.8 and renamed to `dopplerx` with a version reset
to 0.1.x; the DopplerX entries below continue after the last `doppler-gpu` entry.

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

## DopplerX 0.2.0

Breaking: Doppler-owned enum values are kebab-case. Nothing else in the public API, Capsule formats or
defaults changed since 0.1.7. What a consumer must change, and which old spellings are still read and for
how long, is in the migration guide: `docs/api/migration-0.2.md` in the source repository.

### Compatibility rule

Legacy spellings are read throughout 0.x. Doppler emits only kebab-case. Aliases are removed no earlier than 1.0, and only with at least one minor release of notice.

### Breaking: Doppler-owned enum values are kebab-case

Doppler now emits only kebab-case for the values it owns, including every value in results, errors and
error-message codes, failure classes, reasons, statuses, modes, decode stats, receipts, diagnostics and
training artifacts. The old snake_case spellings are still read (through `src/config/legacy-enum-values.js`),
so existing manifests, runtime configs, workloads, recorded receipts, handoffs and signed adapter
declarations keep loading; code that compares emitted values must use the new spellings.

- An emitted-value audit (`tools/list-emitted-enum-values.js`) converted 355 more values the earlier
  rename had missed; the checked list is `tests/fixtures/emitted-enum-values.json` and the migration guide
  has the table. Among them: decode stats `batchGuardReason` (`batch-size-1`, `no-gpu`,
  `linear-attention-layers`, ...) and `decodeMode: "target-verified-lookup"`; LoRA activation reasons
  (`no-model-loaded`); `TRAINING_BACKENDS` (`webgpu-native`, `external`) and training error codes
  (`training-backend-invalid`); the Capsule adapter format `peft-safetensors`; download, P2P and
  hot-swap error codes and reasons (`hash-mismatch`, `http-content-range-invalid`, `p2p-disabled`);
  kernel selection reasons; trainer handoff, parity and translation-competition blockers, check ids,
  profiles and decisions; training artifact types, eval categories, metric alerts and reward ids; tooling
  and harness codes, stages and phase ids; and the provider and serve receipt versions
  (`doppler-provider-receipt-v1`, `doppler-serve-receipt-v2`).

- Runtime config overrides (`loadOptions.runtimeConfig`, `setRuntimeConfig`, runtime profiles and every
  runtime-config merge) now read legacy spellings too. Before this, a legacy `kvcache.layout` such as
  `contiguous_quantized` passed validation unchanged and a legacy `tooling.diagnostics: "on_failure"` was
  rejected.
- `encodeSequence()` results report `alphabet: "amino-acid"` (was `amino_acid`), also for manifests
  written before 0.2.0; sequence qualification aborts are `before-execution` and `after-start`.
- Provider failure classes (`failureClass`, receipts, `fallbackDecision.reason`): `gpu-device-lost`,
  `gpu-oom`, `gpu-timeout`, `gpu-unsupported`, `gpu-unavailable`, `model-load-failed`, `policy-denied`,
  `runtime-internal`, `fallback-failed`. `policy.fallbackOn` accepts both spellings. The fallback surface is
  `openai-compat`, and the policy reasons are `policy-local-only`, `policy-cloud-only`,
  `policy-prefer-cloud` and `no-fallback-configured`. Error codes (`DOPPLER_*`) are unchanged.
- Structured-head model types: `structured-json-head`, `dream-structured`, `dream-intent-posterior-head`,
  `dream-d1-to2-bridge`, `dream-synthesis`, `dream-energy-compose`, `energy-row-head`, `dream-energy-head`.
- Diffusion scheduler types: `flowmatch-euler`, `euler-a`, `dpmpp-2m`.
- Shard loader fallback reasons (`lastSource.fallback`): `custom-range-unavailable`,
  `custom-range-not-supported`, `custom-stream-not-supported[-resume]`, `custom-stream-interrupted[-resume]`,
  `custom-stream-partial-resume`, `custom-range-partial-retry`. These are output only.
- Trainer handoff format: `huggingface-safetensors` (Gamma's `huggingface_safetensors` is still read).
- Translation artifact lane: `selective-f16`. The recorded 2026-07-13 readiness receipt keeps its original
  spelling and hash; `readTranslationArtifactCompetitionReceipt` verifies it and returns kebab-case lanes.

Identifiers keep their spelling: execution-graph op ids, kernel variants and probe stage names (`q_proj`,
`input_norm`, `logits_final`), values bound into manifest and artifact-identity hashes, the P2P shard
protocol message types, GPU labels and third-party names (`tools/policies/emitted-enum-values.json`).
Op ids and probe stage names mirror Hugging Face module names and are bound into published manifests and
`executionGraphHash` digests.

## DopplerX 0.1.7

- Fix `scoreTargetSequence` (and `scoreChoices`) scoring against stale context: the prefill started at the
  sequence position a previous generation left, so a score taken right after generating was conditioned on
  that conversation. Scoring now starts from a fresh sequence and is bit-identical across repeats and
  generations (Qwen 3.5 0.8B: greedy 'Paris' -0.33, previously -2.81 on the first score).
- Fix a ReferenceError in linear-attention layers when the recorded recurrent-state position disagrees with
  the runtime position (after a batched decode stopped early on a hybrid model such as Qwen 3.5); the state
  is cleared on the GPU as intended.

## DopplerX 0.1.6

Not published to npm (the registry has `dopplerx` 0.0.0-stage and 0.1.7 only); its changes shipped in 0.1.7.

- Add `scoreTargetSequence` for teacher-forced log-probability scoring of an exact target continuation:
  one prefill over the prompt plus target, per-token log-softmax over the full vocabulary row, and the
  total, mean and a 0.01-rounded total. Targets that do not tokenize as a clean continuation of the prompt
  are rejected before GPU work. Exposed on the compat model handle, with contract helpers exported from the
  root and host entry points.
- Expose target scoring on the scoped session (`doppler.scoped-session/v1`) as
  `supports('targetScoring')` and `scoreTargetSequence(request, { signal })`, serialized with generation.

## DopplerX 0.1.5

Not published to npm; the first `dopplerx` release on the registry is 0.1.7.

- Rename the Doppler runtime package to `dopplerx`, using the paired Reploid 0.1.5 release version.
- Use `npx dopplerx` for the quickstart and `doppler` for the tooling CLI.

## [0.7.9] - 2026-11-20 (never published)

`doppler-gpu` 0.7.9 was prepared but not published; the registry's last `doppler-gpu` release is 0.7.8.

- Preserve explicit F16 transform selection for the reissued Qwen 0.8B and 2B model IDs.
- Validate model name suffixes during conversion and support manifest-only renaming.

## [0.7.8] - 2026-11-19

### Performance

- Routed expert weights can be staged through mapped upload buffers (`qwen35Routed.uploadStaging: "mapped"`,
  off by default), with first-time bytes read while worker lanes hash them and one upload's hashing spread
  over idle lanes.
- `qwen35Routed.uploadVerification: "before-release"` (off by default, mapped staging only) lets a partition
  stage compute while hashes run and holds its output until every hash from that step has passed. The default
  stays `"before-upload"`.
- Verified gather lanes start together, piece-directory identity checks run synchronously, and a resident
  stage can run an optional warm prompt pass while it opens.

### Correctness

- A piece served from the protected cache no longer marks the file's own piece as verified.
- Q4_0 routed-expert kernels, the file-descriptor-bound piece state cache and tiered preload are included.

## [0.7.7] - 2026-11-18

### Packaging

- Refresh the runtime inventory and exclude unused profiles and declarations from the package.

## [0.7.6] - 2026-11-18

### Correctness

- Apply the caller’s logit mask before sampling each decode token, including on
  linear-attention models used for constrained tool calls.

## [0.7.5] - 2026-11-17

### Performance

- Reduce CPU startup cost when expanding FP16 weights to FP32.
- Add an experimental FP32 WideTile prefill profile for Qwen 3.5 2B on
  Jetson AGX Orin. The profile is available for calibration.

## [0.7.4] - 2026-11-14

### Added

- Hardware-profile-based two-device partition proposals with explicit evidence,
  budgets and canonical plan identities; estimates are not runtime optimality proof.
- Explicit F32 execution with F16 partition transport, guarded conversion and
  preserved plan identity. Existing transport precision defaults are unchanged.

### Fixed

- Direct-source artifacts use canonical manifest-bound filenames in authenticated
  piece storage. Original machine-local paths no longer prevent selective reads;
  every returned piece remains verified and unrelated shards need not be fetched.
- Include the partition finite-value guard in installed runtime packages.

### Performance

- Includes the published reusable expert staging and opt-in Flash control GEMV
  profile. Qualification is workload/device-specific, not a universal speed claim.

## [0.7.3] - 2026-11-11

### Fixed

- The installed `doppler` and `doppler-serve` commands start when run through
  npm's bin links. In 0.7.1 and 0.7.2 they exited 0 without output;
  `doppler-gpu` and the library were unaffected.

## [0.7.2] - 2026-11-11

### Added

- `model.inspect.projectLayerOutputs({ vectors, topK })` projects recorded
  hidden states through the loaded model's final normalization and output head.
  It returns vocabulary-normalized probabilities explicitly labeled
  `projected`. Intermediate projections are an inspection aid, not generated
  tokens or evidence of causation. Hyper-connection and paired-precision plans
  fail explicitly. Calls accept at most 64 vectors and 64 candidates per row.

### Fixed

- Projection requests snapshot both vector values and row count before waiting
  for execution. Mutating the caller's vector array cannot change an admitted
  request's shape.

### Limits

- Projection reads back a full vocabulary row for each input vector; recording
  and projection costs are separate from uninstrumented inference performance.
- Flash-Next's 2,187-token full-logit gate remains failing and unqualified.
  This release does not fix or relax that gate.

### Comparison evidence

- The release report includes Qwen 3.5 0.8B and 2B on Apple M3 against
  Transformers.js 4.3.2 / ONNX Runtime WebGPU and llama.cpp, plus Qwen3.8 27B
  on Jupiter against direct ONNX Runtime WebGPU and llama.cpp Vulkan.
  It retains exact prompts, artifact identities, outputs, load times and
  complete-request timings. Host variability and output mismatches prevent a
  general speed or quality claim; native llama.cpp remains ahead on the
  retained matched-output workloads. See
  [the release evidence](https://github.com/clocksmith/doppler/tree/main/reports/package-release-0.7.2).

## [0.7.1] - 2026-11-11

Patch release. Published bytes for 0.7.0 are unchanged.

### Fixed

- **Gate activations agree across fused and unfused paths.** 0.7.0 removed
  the +/-15 sigmoid input clamp from `silu.wgsl`, but
  `sigmoid_gated_add_f32.wgsl` and the `moe_shared_slot_*` kernels kept it.
  For |gate| > 15 the separate and fused paths disagreed, and the Qwen
  shared-expert gate differed from the logistic function: `sigmoid(-20)`
  gave 3.06e-7 instead of 2.06e-9. All of them now use `silu.wgsl`'s
  unclamped form; only the explicit `swigluLimit` output clamp remains. The
  two Qwen 3.6 35B-A3B q4_0 runtime profiles carry the current kernel digests.
- **Repeated prompts no longer exhaust an explicit device memory budget.**
  With `configureDeviceMemoryBudget`, idle pooled buffers count as live.
  Each new prompt length added buckets on top of earlier ones until a later
  request was rejected. A new generation's first prefill now retires idle
  pooled buffers after confirmed GPU completion, only when a budget is set.
  Owned buffers are never retired. Measured with Qwen 3.5 2B under a
  6,442,450,944-byte budget: steady memory between requests stays at or
  below 2.6 GB.

### Added

- `model.inspect.generate(prompt, { capture })` narrows activity recording by
  kind, layer, token range and budget (selective capture, `e56cf5d6`).

### Known limits

- Budgeted hosts should also set
  `inference.session.prefillChunkSubmitMode: "sync"` (or
  `prefillMaxInFlightChunks: 1`) for models whose manifest declares async
  prefill submits. With async submits, warm requests keep up to three layer
  chunks of prompt-sized temporaries alive. Qwen 3.5 2B at 2,000 tokens
  peaked at 4.40 GB with sync, against a failure under the same 6.44 GB
  budget with async, at the same prefill time.
- Flash-Next (Qwen 3.8) is not qualified. Its 2,187-token prompt still fails
  the full-logit gate against independent CPU references; see
  `reports/flash-next-reference-controls-20261110/`.

## [0.7.0] - 2026-11-10

First npm release since 0.6.1. It also carries the 0.6.27 and 0.6.2 candidate
notes below, which were never published separately.

### Removed

Each removed subpath duplicated another export. Import from the replacement:

- `doppler-gpu/run`: import from `doppler-gpu` (same module).
- `doppler-gpu/capsule`: import from `doppler-gpu/host`, which now also exports
  the Capsule identity, migration, signing and release-event helpers and types.
- `doppler-gpu/electron`: import from `doppler-gpu/host/electron` (same module).
- `doppler-gpu/choice-scoring-contract`: import `CHOICE_SCORING_CONTRACT`,
  `snapshotChoiceScoringRequest` and `validateChoiceScoringResult` from
  `doppler-gpu/host` or `doppler-gpu`.

No workspace application or reference example imported these subpaths:

- `doppler-gpu/loaders`: load through `doppler-gpu` or `doppler-gpu/compat`;
  manifest helpers are in `doppler-gpu/tooling/manifest` and OPFS storage in
  `doppler-gpu/tooling/storage`. The explicit loader classes have no replacement.
- `doppler-gpu/orchestration`: no replacement export; Node LoRA loading is
  `loadLoRAFromManifest` in `doppler-gpu/training`.
- `doppler-gpu/serve` (Capsule HTTP adapter), `doppler-gpu/tooling-experimental`,
  `doppler-gpu/diffusion`, `doppler-gpu/energy`: no replacement export.
- `doppler-gpu/models/qwen3`, `models/gemma3`, `models/gemma4`,
  `models/diffusiongemma` and `models/embeddinggemma`: removed with their
  hand-maintained family lists; read model metadata from the shipped
  `models/catalog.json`.

`doppler-gpu/runtime` remains an alias of `doppler-gpu`, and
`createDopplerRuntime` remains an alias of `createDopplerRun`.

### Added

Supported entry points for modules that applications imported by internal path:

- `doppler-gpu/tooling/storage`: `modelExists`, `verifyIntegrity`,
  `loadPersistentModelSource`, `verifyStoredSourceArtifact`, and
  `createBlake3Hasher` (BLAKE3 `createHasher`).
- `doppler-gpu/tooling/device`: `destroyDevice`.
- `doppler-gpu/tooling/manifest`: `DEFAULT_KVCACHE_CONFIG`.
- `doppler-gpu/tooling/runtime`: `initializeInference`.
- `doppler-gpu/tooling`: `runRerank`.
- `doppler-gpu/generation`: `AbortError`, `isAbortError`.
- `doppler-gpu/training` (Node): `loadLoRAFromManifest`.

### Changed

- MoE softmax top-k for F32 router logits now uses `softmax_topk_ranked.wgsl`:
  one invocation per expert ranks the probabilities in parallel. The maximum,
  exponent sum and top-k renormalization keep the scalar kernel's arithmetic
  order, so indices and weights are bitwise identical (ties order by lower
  expert index).
- The MoE router projection honors the kernel path's `moe_router` step for the
  active phase; it previously ignored the kernel path.
- Native GGUF shared-slot MoE adds an opt-in `pair_f32` variant selected by the
  kernel-path step: aligned two-block word loads, staged inputs, subgroup
  reductions, a 2D (row group, route) dispatch and a fixed slot-order combine.
  Stored GGUF bytes are unchanged.

## [0.6.27 candidate]

- Export resident request/result, tokenization and observation types through
  `doppler-gpu/partitions`; descriptor readiness remains a runtime boolean.
- Add `getRecoveryCapabilities()` with versioned, disabled input replay and
  checkpoint export/import. Live continuation remains bound to resident state.
- Validate required resident methods, descriptor version and recovery claims
  during signed opening. Preserve model qualification and numerical references.
- Installed-package and synthetic contract tests do not qualify physical
  distributed inference or change historical acceptance failures.

## Buffer retirement safety

- Retire only the buffers covered by a queue completion. Buffers retired later
  receive their own completion boundary.
- Confirmed device loss closes the pool without waiting on a destroyed queue.
  Unconfirmed completion or destruction failures retain ownership; calling
  `destroy()` again retries cleanup. Deferred-cleanup statistics retain those
  allocations until destruction succeeds.

## [0.6.2 candidate]

- Add explicitly selected operation stream v2 with stable Unicode text additions,
  incremental token and embedding events, hash chaining, final reconstruction
  verification and public accumulators. Operation v1 remains available unchanged.
- Preserve shared device resources when another session binds the same physical
  GPU; retain cleanup and device-generation regression coverage.
- Test one installed archive through standalone capabilities and the reconciled
  Reploid library provider, including cancellation and request-bound adapters.
- Version 0.6.2 identifies new candidate bytes. Published 0.6.1 and earlier
  unpublished 0.6.1 candidates remain distinct historical artifacts. This entry
  is not publication or physical qualification evidence for the new archive.
- Migration: explicitly send `doppler.capsule-operation-request/v2`, consume
  additions with `createCapsuleStreamAccumulator()`, and require `finish()` before
  accepting completion. Calling `snapshot()` after every event deliberately
  recreates cumulative copying. Capsule/model identities do not change merely
  because an application adopts a different transport format.

## Capsule naming migration (0.6.0)

Historical (0.6.0): this note predates 0.7.0, which removed `doppler-gpu/capsule`; import the Capsule
helpers from `dopplerx/host` instead.

Use `openCapsule()`, `doppler-gpu/capsule`, and `Capsule*` types. Former Pack names
and schemas have no runtime aliases. Rebuild and sign migrated Capsules;
editing signed documents is invalid. See `docs/capsule-naming-migration.md`.
