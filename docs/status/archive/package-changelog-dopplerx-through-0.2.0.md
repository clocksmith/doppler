# Archived DopplerX release notes: 0.1.5 to 0.2.0

These entries were moved unchanged from the package `CHANGELOG.md`, so that historical
release prose does not consume runtime-package budget. Notes for the former
`doppler-gpu` package are in
[package-changelog-through-0.7.9.md](package-changelog-through-0.7.9.md).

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
