# Changelog

The package was published as `doppler-gpu` through 0.7.8 and renamed to `dopplerx` with a version reset
to 0.1.x. Notes for `doppler-gpu` and for DopplerX up to 0.2.14 are in the `package-changelog-*` files in
`docs/status/archive/`, outside the runtime archive.

## DopplerX 0.3.1 (2026-12-31)

Changes since DopplerX 0.3.0 (f139d0c57). Compared with `0.3.0`, reading prompts is faster or about the same on every machine and model we timed. Writing answers is faster or about the same too, with one measured exception: Gemma 3 270M on an AMD Radeon 760M under Windows (see Known issues). Large models also load faster in the browser. Models and manifests from `0.3.0` load without a refresh. A signed Gemma 3 270M Capsule containing the `0.3.0` shaders opens unchanged and gives the same tokens in Node and Chrome (tested on Apple M6). Existing browser-cached Gemma 3 270M weights from `0.2.18` and `0.3.0` load directly with no action; users packaging Capsules with Rig must refresh existing manifests because 74 shader digests changed since `0.3.0`.

### Faster

| Machine | Model | Reading the prompt | Writing the answer |
| --- | --- | --- | --- |
| Apple M6, macOS | Qwen 3.5 2B | 1.6x | 1.3x |
| Apple M6, macOS | Gemma 4 E2B | 1.6x | about the same |
| Apple M6, macOS | Gemma 3 270M | 1.6x | about the same |
| Apple M6, macOS | Qwen 3.5 0.8B | 1.07x | about the same |
| Apple M6, macOS | Qwen3-Embedding 0.6B | about the same | - |
| AMD Radeon 8060S, Linux | Qwen3-Embedding 0.6B | 27x (2,353 to 87 ms) | - |
| AMD Radeon 8060S, Linux | Gemma 4 E2B | 2.7x | 1.07x |
| AMD Radeon 8060S, Linux | Gemma 3 270M | 2.4x | about the same |
| AMD Radeon 8060S, Linux | LFM2.5-1.2B | 2.1x | 1.35x |
| AMD Radeon 8060S, Linux | Qwen 3.5 0.8B | 1.1x | 1.03x |
| AMD Radeon 8060S, Linux | Qwen 3.5 2B | 1.08x | about the same |
| AMD Radeon 760M, Windows | Gemma 3 270M | 2.0x | about 3% slower |
| AMD Radeon 760M, Windows | Qwen 3.5 0.8B | 1.45x | 1.36x |
| Intel Arc 140V, Windows | Qwen3-Embedding 0.6B | 11x (8,614 to 783 ms) | - |
| Intel Arc 140V, Windows | Gemma 3 270M | 1.3x | 1.15x |
| Intel Arc 140V, Windows | Qwen 3.5 0.8B | about the same | about the same |

Median of six paired runs in Node on the published Hugging Face models, prompts of 215 to 239 tokens, 64 output tokens (Gemma 4 E2B stopped at 32); every pair produced identical text, and embeddings had cosine similarity at least 0.999999. Gemma 3 270M on Apple M6, AMD Radeon 8060S, and AMD Radeon 760M (258-token prompt), and Gemma 3 270M and Qwen 3.5 0.8B on Intel Arc 140V (Windows' default Balanced plan): ten paired runs, 256 output tokens (Intel's Gemma 3 270M writing figure is the mean of the pairs). On Windows' High performance plan, Qwen 3.5 0.8B wrote 1.6x faster. On the same plan, Gemma 3 270M may write slightly slower than in `0.3.0`: 4% slower on average over 20 pairs, with a 95% interval from 2% faster to 11% slower, so this isn't settled.

Browser HTTP loading now downloads and verifies shards in a Web Worker pool with lookahead and avoids allocating throwaway 1 GiB heap-probe buffers (`531133f84`, `72905f433`, `4754ac0c6`). On Intel Arc 140V (Windows, Node), Gemma 3 270M and Qwen 3.5 0.8B gave the same 64 tokens as Apple M6 and AMD for prompts of about 245 and 850 to 900 tokens; no browser was tested on Intel.

### Fixed

- **16-bit GeLU `NaN` on Intel Arc:** Models running with 16-bit activations returned `NaN` from GeLU for finite inputs with `|x| >= 5.6875` on Intel Arc 140V (Windows Direct3D 12, driver `32.0.101.8331`); `0.3.0` has this fault too, while default 32-bit activation models never reach this shader (`14b63dc52`).
- **8-lane and 16-lane subgroup GPUs:** MoE shared-slot, split-K GQA decode, and query-tile prefill attention failed on narrow-subgroup GPUs such as Intel Arc; they now run there (`08644cbeb`).
- **Baseline 16 KiB workgroup-storage limit:** Small-head-dimension (`head_dim <= 64`) prefill attention failed on GPUs capped at the 16 KiB WebGPU baseline limit; it now fits within 16 KiB (`be0df4162`).
- **Non-multiple-of-4 projections and norm underflow:** Models whose projection width is not a multiple of 4 dropped their last 1 to 3 elements during subgroup decode (`2e1ec3d34`); LayerNorm lost precision on near-constant rows with large offsets, and 16-bit QK normalization could underflow tiny values to zero (`6c97e2966`).
- **Capsule checkpoints and sealed shader scope:** A failed Capsule v3 load could advance the saved checkpoint before admission and device checks finished (`177e34276`), and adaptive kernel swaps could fail inside a sealed Capsule shader scope (`6122e3774`, `2ffdd99e8`, `f7967e4bf`).
- **Gemma 3 270M Capsules:** Capsules packaged with Rig `0.3.0` failed to load with `Shader bf16_to_f32.wgsl is outside the verified Capsule source closure`, because the recipe didn't list its helper shaders. The recipe now lists them (`8816dcf01`, `f7967e4bf`). Capsules made with the old recipe don't open in this version either and must be packaged again.
- **Windows training artifact paths:** Experimental UL and distillation artifact writers saved Windows backslashes in relative paths; they now write forward slashes (`2c7db8eb9`).

### Changed

- **Earlier subgroup preflight check (`92d3fdce0`):** Models whose `kernelPath` needs unsupported subgroup features now fail during preflight before downloading weights; adds `describeSubgroupRequirements`.
- **Qwen 3.5 0.8B decode on Apple Silicon (`465771022`):** `useF16ProductDecodeProjections` was removed from the Qwen 3.5 0.8B capability rule and selectable transform list (the exported function remains); decode runs at about the same speed, and near-tie tokens may differ from `0.3.0` (as on newly unlocked and rewritten GPU paths).
- **Memory64 probe removed (`acd3dbc84`, `4754ac0c6`):** Capability detection no longer invokes `WebAssembly` (preserving `hasMemory64: false`, `maxHeapSize: null`, `memory64HeapSize: 0`, `strategy: 'SEGMENTED'`), deprecates unused memory-limit fields (`heapTestSizes`, `fallbackMaxHeapBytes`, `fallbackSegmentSizeBytes`), and throws on reads from unallocated lazy segments.
- `dopplerx/partitions` exports `resolvePartitionTensorOwnership(manifest, plan)`, and `executePartitionLayers` requires `tokenIds` on non-embedding hyper-connection stages only with `ngramEmbedding` (`3ca52ed29`, `db6f6b62f`).
- `loading.shardCache.retainedReadAhead` (boolean, default `true`) scopes speculative HTTP shard read-ahead (`4882c87db`), and load diagnostics add `httpTransport.gauges.workerLimit` and `peakWorkerInFlight` (`da4e5ac8c`, `72905f433`).
- `returnLogits: false` opts final partition stages into 4-byte greedy GPU argmax (`46f913f65`); `useTiledQ4KPrefill` covers F16 and F32 tiled Q4_K prefill (`b4f925ccc`, `0b5dbc1d9`); `useF32AccumF16ioMatmul` is a compatibility alias (`d71ac56bf`).
- Invalid `WORKGROUP_SIZE`, `COLS_PER_WG`, or `THREADS_PER_COL_GEMV` overrides on Q4_K GEMV and batched multicol kernels now fail fast (`d71ac56bf`, `566b8bd70`, `aac23148a`).

### Known issues

- **Gemma 3 270M decode on AMD Radeon 760M (Windows):** Gemma 3 270M writes about 3% slower than in `0.3.0` on an AMD Radeon 760M under Windows. The cause isn't known. A whole 256-token answer takes about the same time, because the prompt is read faster.
- **Non-finite attention keys:** Affects callers whose inputs or weights produce `Infinity`/`NaN` keys—default 32-lane-partition and query-tile attention return `0` instead of `NaN`, and the opt-in `qwen-3-5-0-8b-vulkan-subgroup8` profile silently drops them on Vulkan/RADV.
- **Models Rig cannot package into Capsules:** Affects Rig users targeting linear-attention, multimodal, or `"custom"`-pattern models (Qwen 3.5/3.6/3.8/4, LFM2.5, Gemma 4 12B/31B, Inkling 2), which ModelIR v1 refuses.
- **Incomplete Capsule helper-shader lists:** Affects Rig users on the 41 of 57 conversion configs that omit `execution.mechanismKernels`; only Gemma 3 270M (`gemma-3-270m-it-q4k-ehf16-af32`) was end-to-end Capsule-tested (temporary signing key, no signed release Capsule).
- **Manifest refresh required for Rig:** Affects Rig users with pre-existing manifests—74 shader digests changed since `0.3.0`, so Rig refuses older manifests until refreshed with `tools/refresh-converted-manifest.js` or reconverted; direct loading of cached Gemma 3 270M works unchanged. Existing Capsules are covered above.

## DopplerX 0.3.0 (2026-12-27)

Changes since DopplerX 0.2.18 (dacde9b6d), each with its commit.

### Compatibility notes

- **Generation contract (`context-limit`)**: the public generation contract adds a fifth stop reason,
  `context-limit`, its first change since 0.2.18 (9d2bffc68). A consumer that keeps a copy of the
  contract and compares it strictly must regenerate its copy on upgrade; a consumer that switches on the
  four earlier reasons must accept `context-limit`. Where `max_tokens` ends on the exact same token as
  the context limit, non-stateful generation now reports `"context-limit"` where 0.2.18 reported
  `"max-tokens"` (the stateful session path keeps `"max-tokens"` for signed-record compatibility).
- **Manifest attention window (`inference.attention.window`)**: manifests now state a sliding window in
  one field, `inference.attention.window: { size, sides }` (`"past"` or `"both"`), and the republished
  EmbeddingGemma (`1653236ae6b9`) and Gemma 3 1B (`67a7bab09bf0`) manifests use it (2478a7241, bbe5ec1b6,
  04f9b1195). DopplerX 0.2.18 refuses manifests using this field with
  `"attention.slidingWindow must be explicitly set"` (by design, because 0.2.18 computes long prompts
  wrongly without error on them); upgrading to 0.3.0 is the remedy. Manifests using `slidingWindow`
  continue to load as before; a manifest with both fields is refused.
- **Gemma 3 1B unchunked single-prefill limit**: Gemma 3 1B (`gemma3-1b`,
  `gemma-3-1b-it-q4k-ehf16-af32`) fails loudly with a GPU dispatch limit error
  (`gelu dispatch exceeds maxComputeWorkgroupsPerDimension=65535`) on unchunked single prompts above
  about 2,427 tokens on devices capped at 65,535 workgroups per dimension (04f9b1195).

### Wrong answers and failures repaired

- Gemma 3 270M and Gemma 4 E2B answered wrongly, without an error, once a prompt was longer than their
  sliding window of 512 tokens; so did Gemma 3 1B when loaded by path. The window reached layers that
  have none and cut away too much. The repaired 270M gives the scores of Transformers 4.57.0 with the same
  4-bit weights, at 200 to 2,000 tokens (b085a2d72). Between 0.2.18 and `main` that file does not differ on
  30 texts up to 512 tokens, and by a KL divergence of 0.41 to 2.63 on five of six texts of 567 to 858
  tokens, two of which begin with another token. For E2B there was no outside reference: E2B int4ple on
  `main` before the repair was 1.2 to 4.8 away at 840 tokens from the repaired code fed one token at a time,
  and is now at 0.0000. No E2B file was run under 0.2.18. E2B's cache grows from 70 to 168 MiB at 4,096 tokens.
- On a GPU with 16-bit floats and without subgroups an answer ended with an error once the context
  passed 2,048 tokens. That was on `main` only, for Gemma 3 270M since b085a2d72 and for the Qwen 3.5
  files since 488e2c015. No release has it: 0.2.18 does not throw there for Gemma because it reads the
  wrong length, and it does not load the Qwen files there. The decode kernel for such GPUs now has no
  limit (8b2b047c5, 5a7c48ab6).
- The wide-tile Q4_K kernel gave wrong prompt results on Vulkan (7060f24cc).
- Four batched Q4_K kernels could add neighbouring prompt rows together where a subgroup spans two rows,
  as on an AMD GPU under Direct3D 12 (ac9de1798). They are also faster (623ff84b2).
- Gemma 4 E2B failed at the first question when it was loaded with any `runtimeConfig` (96093c505).
- `generateWithPrefixKV()` applies `logitMaskFn`, `suppressSpecialTokens` and the thinking option to its
  first token, and calls `onLogits` for it (a867f5d48).
- A stop sequence is no longer missed after a failed decode batch. When several reasons to stop meet on
  one token, a stop token comes first, then a stop sequence, then the token budget (7121a90e2).
- A request's `logitMaskFn` is no longer refused because the model's defaults ask for speculation
  (e95365466).
- `chatText()` reports the prompt tokens that ran (f387592ce).
- Attention lost accuracy with the length of the context where a model runs with 16-bit activations. Three
  kernels added their softmax weights and values up in 16 bits, where small terms vanish, so the error grew with
  every key: by 0.4 to 5% of the largest value at 256 keys, by 1.2 to 260% at 4,000. Scores and sums are now
  32-bit, and the output is right to its own rounding, 0.05%, at 256 to 8,192 keys (f8c7aa547). 0.2.18 has the
  fault. The two kernels that read a prompt take 12 to 42% less GPU time than 0.2.18's on an Apple laptop GPU at
  256 to 2,000 tokens. On an AMD laptop GPU at 256 and 512 tokens, one takes 42 to 46% less and the other 2 to
  18% less. The kernel that decodes, timed on the Apple GPU only, takes the same time. A whole prompt was timed
  on the Apple GPU only, with the weights of a 0.8B model run through the 27B file's graph: 942 ms where it was
  984 at 1,000 tokens, and 2,021 where it was 2,137 at 2,000. That is no figure for the 27B. Who reached it: by
  default `qwen-3-6-27b-q4k-eaf16`, which loads to the reading of the weights and was not run, because it fits
  no machine used here. With `runtimeConfig.inference.compute.activationDtype: "f16"` and subgroups, while
  decoding: `qwen-3-5-0-8b-q4k-ehaf16`, `qwen-3-5-2b-q4k-ehaf16` and `gemma-4-e2b-it-q4k-ehf16-af32-int4ple`
  (`hf: true` in the catalog), and `qwen-3-5-0-8b-q4k-ef16-af32-vf16` and `qwen-3-5-2b-q4k-ef16-af32` (`hf:
  false`). No other file of the 30 that were loaded; the four protein and nucleotide files were not checked.
- Three decode kernels gave the weight of one key to the value of another once the cache no longer started at
  position 0 or was split into pages. The rules choose them without subgroups for heads of 64 values or fewer;
  none of the 30 catalog files that were loaded uses them. 0.2.18 has the fault (2e2991450).
- The packaged runtime configuration `default` loads a model again, and so do the four Gemma 4 tiers that
  extend it. It stated 16-bit activations and a 16-bit cache for every model, and a load refuses number formats
  that are not the file's own: `default` loaded 1 of 18 hosted files, now 17, as many as without a profile;
  the tiers loaded none, now 15 (98ff39f84). 0.2.18 refuses in the same way.
- Three kernels are refused on a GPU that can run fewer subgroup lanes than they add up over: the split decode
  attention needs 32, two Q4_K kernels for Apple GPUs need 16. The first gave wrong sums there and the other two
  wrote nothing, without an error. Only two runtime profiles choose them, `qwen3-6-35b-a3b-q4_0-candidate` and
  `qwen-3-5-2b-metal-throughput`. A GPU that reports no lane range is refused too, where it ran until now. The
  fault was found by reading and not run on such a GPU. 0.2.18 has it (0c09e3492).
- `doppler-serve` says `finish_reason: "length"` for an answer cut by `max_tokens` or by the end of the
  context, whole and streamed. It said `"stop"` for every answer (9d2bffc68).
- `doppler-serve` answers a prompt that is longer than the context with 400 and both lengths, whole and
  streamed. It was a 500, or a stream that opened with 200 and then reported the error. A stream now opens
  when the prompt is known to fit, before the GPU reads it, so a failure before that has its own status.
  With the prefix cache off and no `--model`, the first streamed request now gets its headers after the
  model has loaded, as it already did with the cache on. The refusal has the code
  `DOPPLER_PROMPT_TOO_LONG`, and `onPhase` is not called for a prompt that is refused (fa422360f).
- No model's prompt is submitted async by default any more (95609a05e). With 0.2.18 a load with any
  `runtimeConfig`, even `{}`, submits async for five Qwen 3.5 files and Gemma 4 E2B int4ple. With async
  set by the caller, a prompt of 3,000 tokens stayed without an answer in 4 of 5 processes on an AMD
  laptop GPU under Windows (Qwen 3.5 0.8B). The same is expected of 0.2.18 there; it was not run.
- Node programs no longer end without an error when they read a file over 2 GB (0c8f51683).
- Windows drive paths work on the command line, in `extends`, as `request.modelUrl` and in
  `doppler-serve --model-url` (75fff977c, 49e03f843).
- A failed Node command reports its code and details (0e435e03a).
- Six lines that threw as soon as they ran, one of them while storing a Mixtral expert (d294555a5).
- AMD chips with shared memory are recognized as such (a8b959ac6).
- A long decode batch can be profiled; `shared.debug.profiler.maxQueries` is now 65,536 (309fb930e,
  c9adce8e5).
- `inkling_softcapped_swiglu` and `inkling_message_gate_mix` no longer overflow `tanh` or `exp` on large
  finite inputs (for example `|x| >= 89` on Intel Arc under D3D12, where `tanh` returned `NaN` in the
  Inkling MXFP8 MoE test); both guard saturation without masking `NaN` inputs.

### Speed settings

- Eight settings that only say how fast to run come from the caller, else from Doppler's own rule for
  the model and GPU. A model's manifest can no longer set them; a load logs each one that runs
  differently. A load with `runtimeConfig: {}` settles the same values as one without (ab7491aec). They
  are listed in [docs/config.md](docs/config.md#speed-settings).
- Explicit values come out as given, with one exception that 0.2.18 has too: Gemma 4 E2B int4ple on an
  Apple GPU turns `retainQ4KMaterialization: true` off, to avoid wrong numbers on Metal.
  `useLinearAttentionRegisterPrefill: false`, which 0.2.18 ignored on Apple GPUs for two Qwen 3.5 0.8B
  files, is now followed.

What changes against 0.2.18 for the eight models it loaded by name. "Plain" is a load without a
`runtimeConfig`. The rows for other hardware than Apple come from loads that were given its description,
not from runs on it.

| Model | Load | Setting | 0.2.18 | Now | Where |
| --- | --- | --- | --- | --- | --- |
| Gemma 3 270M | both | `decodeLoop` batch, readback every | 1, 1 | 4, 2 | everywhere |
| Gemma 4 E2B int4ple | plain | `useWideTileQ4KPrefill` | off | on | everywhere |
| Gemma 4 E2B int4ple | `{}` | `prefillChunkSubmitMode` | async | sync | everywhere |
| Gemma 4 E2B int4ple | `{}` | `useFlashPrefillAttention` | on, then failed | off | everywhere |
| Qwen 3.5 0.8B and 2B, all five files | plain | `speculation` | none | self, unused while decode runs in batches | everywhere |
| Qwen 3.5 0.8B and 2B, all five files | `{}` | `prefillChunkSubmitMode` | async | sync | everywhere |
| Qwen 3.5 0.8B ehaf16 and text af32 | both | `usePreparedDecodeWorkspace` | off | on | everywhere |
| the same two | both | `useLinearAttentionRegisterPrefill` | off | on | `rdna-3` and `xe-2lpg` under Windows |
| Qwen 3 Embedding 0.6B | both | none | | | |

Where async became sync, a load with `{}` needs less memory and its first token comes a little later. On
an Apple M6 the peak fell from 1,914 to 1,496 MiB for Qwen 3.5 0.8B vf16 and from 3,430 to 2,858 MiB for
the 2B file; the first token for 700 words came after 941 instead of 902 ms and after 1,964 instead of
1,920 ms (one run each). A caller can still choose async;
[docs/config.md](docs/config.md#speed-settings) says what it costs with long prompts.

### Faster

- Under Windows, the two Qwen 3.5 0.8B files read prompts faster, with a shader that keeps the recurrent
  state in registers. In Node the first token comes 21% sooner at 232 tokens and 26 to 27% at 796 on an
  AMD `rdna-3` laptop GPU. On an Intel `xe-2lpg` one it comes 15 to 17.5% sooner at 232 tokens, but
  about 3% later at 796 when requests follow back to back, although the GPU works less. The reason is
  not known. Browsers are unmeasured (f024020ad, 1d3bd2ce6).
- The same two files decode faster by keeping their buffers between steps, at the cost of memory: 7 to
  9% on an Apple M6. On an AMD laptop GPU it is 4 to 6% for answers of 16 tokens and 8 to 11% for 64;
  for 256 tokens nothing is shown there (130163e8b, b36bdd3d2, 954871305; the figures in the last two
  are corrected in 304f4e85f).
- Gemma 3 270M decodes in groups of eight tokens: 44 to 46% faster on an Apple M6. Text arrives eight
  tokens at a time (9a4e07dd2).
- On GPUs with 16-bit floats and without subgroups, Gemma 3 270M and Qwen 3.5 0.8B decode with long
  contexts about three times faster. At 1,950 tokens Gemma 3 270M went from 148 to 47 ms a token and
  Qwen 3.5 0.8B text from 149 to 56, in both orders, with the same arm run again within 1.6 ms; just
  past 2,048 tokens the times are the same. This was measured only on an Apple M6 with subgroups
  hidden. The kernel is as close to a calculation in 64-bit floats as the old one, but does not give
  its bits. Against a third kernel the scores, of up to 28, are at most 0.0049 off, where the old
  kernel's were at most 0.0080 off; for Qwen 3.5 0.8B ehaf16 it is 0.0006 against 0.0005. So two tokens
  that nearly tie can swap (8b2b047c5).
- Sampling on the GPU costs the same for every top-k: Qwen 3.5 0.8B at top-k 40 went from 97 to 128
  tokens a second on an Apple M6. Vocabularies above 524,287 tokens are refused (1414a873a). Seeds keep
  their text: on an Apple M6, 27 seeded requests of 48 tokens each on Gemma 3 270M and on Qwen 3.5 0.8B
  ehaf16 gave the tokens of 0.2.18.

### Changed

- The public generation contract has a fifth stop reason, `context-limit`, its first change since 0.2.18.
  A consumer that keeps a copy of the contract and compares it exactly has to regenerate the copy when it
  updates; until then it refuses to generate. A consumer that accepts only the four earlier reasons has
  to add this one (9d2bffc68).
- An answer that reaches the end of the session's context stops there with the reason `context-limit` and
  keeps its text. A prompt longer than the session holds is refused before any output, and the
  message names both lengths and the setting, `runtimeConfig.inference.session.kvcache.maxSeqLen`. Where
  the caller does not set it, the model file does, or else the library's list of published models: 4,096
  for 16 of them, 2,048 for `google-embeddinggemma-300m-q4k-ehf16-af32`. A model with none of the three is
  refused at load, as before. 0.2.18 threw an error about a buffer in both
  cases, in the middle of an answer too. Where `max_tokens` ends exactly at the end of the context the
  reason is `context-limit`; the stateful session path still reports
  `max-tokens` there, as in 0.2.18, because its signed records are checked against that order (9d2bffc68).
- The name `qwen-3-5-0-8b-text-q4k-af32` loads newly converted files, 11.5 MB smaller, so answers can
  differ from 0.2.18. On 296 short questions with checkable answers the new files answered 269 and the
  earlier ones 255, both run in the original software. Their configuration agrees with the source in
  every field. The tokens of old and new files were not compared in Doppler (09f0c2190, 782615011).
- Released GPU buffers are kept only up to a limit, `shared.bufferPool.limits.maxIdleBytes`: by default
  half of the device's `maxBufferSize`, but at least 1 and at most 2 GiB (9f525bc87).
- Node uses `webgpu` 0.6.2. A finished program no longer hung at its end in our runs. Generation was up
  to 4% slower than with 0.4.0, and loading Qwen 3.5 0.8B takes about 66 MiB more memory (f7aaefd57).
- Qwen 3.5, 3.6 and 3.8 run on devices without subgroups. Tried only on an Apple GPU with the feature
  hidden (488e2c015). They need much memory there: the 0.8B files, half a GiB each, peaked at 3.3 to
  3.8 GiB of GPU buffers for 2,100 tokens, and at 4.2 to 5.7 GiB without 16-bit floats as well.
- A prompt submitted sync goes to the GPU in shorter pieces where its layers take long: a submission
  holds the layers that should take half a second together, at most four. In pairs on five model files
  and three GPUs the first token came between 0.1% sooner and 1.6% later at 232 and 796 tokens
  (07ebe2dab).
- New: `prefillChunkWork` splits a long prompt so that no single layer holds the GPU for long. Doppler
  sets it for the two Qwen 3.5 0.8B files under Windows: on AMD `rdna-3` GPUs above 2,000 tokens
  (93666d745), on Intel `xe-2lpg` ones above 3,000 (3b9f52287). A caller can set it anywhere.
- Pipeline labels of the recurrent shader name the variant that ran (f024020ad).
- Known, not new: the same prompt split differently, for example by a kept generation context, can give
  logits up to 0.012 apart on Apple GPUs with the two Qwen 3.5 0.8B files that use 16-bit products. Two
  tokens that nearly tie can then swap (83c704ba3).
- Benchmark results saved before 0bc41cbe3 do not compare with later ones.
- Some timings on two Windows laptops were taken without controlling Node's garbage collections;
  docs/config.md now says which, and what still holds (a8c66ad4a).
- One kernel test needs the repository; from the installed package it is reported as skipped
  (d4b0c0d76).

- A manifest states a model's attention window in one field, `inference.attention.window: { size, sides }`,
  and the converter and the tools that rewrite a manifest use it. Manifests with `slidingWindow` are read as
  before; one with both is refused. 0.2.18 refuses a manifest with the new field, and that is the purpose: it
  would answer long prompts wrongly without an error (the first entry above). Its message says
  "attention.slidingWindow must be explicitly set" and advises to convert the model again. That does not
  help; a newer release does (2478a7241).

### Known fault

- Long prompts are not safe on every GPU. On an AMD `rdna-3` laptop GPU under Windows, Qwen 3.5 0.8B
  answered 12 of 12 requests of 3,000 tokens; at 4,000 tokens the first was answered after 20 s and the
  second lost the GPU device. Windows by default resets a GPU that does not yield for 2 s, and one layer
  takes 1.8 s there by calculation; that this was the cause is not proven. For the two Qwen 3.5 0.8B
  files on that GPU and on Intel `xe-2lpg` ones such a prompt is now split. Both files answered 4,000
  tokens three times on each, and no submission took longer than 0.58 s and 0.91 s (93666d745,
  3b9f52287). Every other GPU, and nearly every other model, still reads a prompt in one piece. By
  calculation one layer of these files passes 2 s above about 1,300 tokens on an Intel `gen-12lp` GPU.
  [docs/config.md](docs/config.md#speed-settings) says how to set a budget and what it costs.

- A prompt near the longest context a file allows was run on an Apple laptop GPU, with 16-bit floats and
  subgroups each switched on and off, and stopped at 6 GiB of GPU buffers (9d2bffc68). Gemma 3 270M, Qwen 3.5
  0.8B and Qwen 3.5 2B end there with `context-limit` and their text. Not reached within 6 GiB: 8,192 tokens
  on `qwen-3-5-0-8b-q4k-ehaf16` and `qwen-3-5-0-8b-q4k-ef16-af32-vf16` without both features (6,140 were), and
  on the 2B file without subgroups (4,092 with 16-bit floats; without them it was not run). Qwen 3 Embedding
  0.6B fails near 8,192 tokens unless the GPU has both features: "Attention parameters exceed device limits".
  Gemma 3 1B (`gemma-3-1b-it-q4k-ehf16-af32`) fails loudly on unchunked single prefills above about 2,427
  tokens on devices capped at 65,535 workgroups per dimension: "gelu dispatch exceeds
  maxComputeWorkgroupsPerDimension=65535" (04f9b1195).

### Refused or withdrawn

- `gemma4-e2b` (`gemma-4-e2b-it-q4k-ehf16-af32`) is no longer offered by name; 0.2.18 already refused
  its published copy after the download (908fd82a8). `gemma3-1b` (`gemma-3-1b-it-q4k-ehf16-af32`) and
  `embeddinggemma-300m` (`google-embeddinggemma-300m-q4k-ehf16-af32`) were temporarily withdrawn
  (908fd82a8, 418871b74, a2b244938) and are restored by name in 0.3.0 with verified manifests using
  `inference.attention.window` (`67a7bab09bf0` and `1653236ae6b9`; bbe5ec1b6, d9800d7e6, 04f9b1195,
  cf87ce0f2). The older EmbeddingGemma published copy that names the wrong layers as global is still
  refused by path; 0.2.18 answered with that copy when loaded by path with a `runtimeConfig` and refused
  the older copy it fetched by name.
- With a corrected EmbeddingGemma, `advanced.prefillKV()` and `embed()` with a `generationContext` are
  refused, because Doppler's rule no longer writes a cache that embedding does not read (ab7491aec).
  Qwen 3 Embedding is not affected.
- A manifest with a periodic layer pattern must state a whole period and offset (a2b244938).
- A manifest of a model that is not causal and has a sliding window must say `slidingWindowSides:
  "both"`, or `sides: "both"` in the new field, and its cache must be contiguous (a96e33876, 2478a7241).
- A manifest of a format version other than 1 is refused, as a file and as an object. A file was read with
  a warning, an object without one (cccd63677).
- A tiered cache without compression and the `bdpa` cache layout are refused at load when the cache may
  hold more than 2,048 tokens. They worked while a context stayed under that and ended an answer with an
  error past it. With `kvcache.maxSeqLen` at 2,048 they load as before. A custom configuration that names
  one of three other decode kernels with that limit is refused in the same way (8b2b047c5).
- A caller's `useFlashPrefillAttention: true` is refused at load where the model's graph has no such
  kernel (96093c505).
- Seven models that were not offered by name are no longer called verified (91922c547, d80afb900).
- Product claims and comparisons whose measurements expired are withdrawn (14cb6db55, b5203c858,
  242577648).

### Exports

Every export path of 0.2.18 is there, with the same names behind it, in Node and in the browser form. So
are the members of a loaded model, of an opened session, of a generation context and of a Capsule
session. This compares names, not behaviour. `client/model-manager` had lost `readOPFSFile`,
`writeOPFSFile` and `fetchArrayBuffer` on `main` and exports them again (b04042a38).

### Internal

Type checks, tests, tools, documents and removed code that no export reached: 8fba7cc57, 7bc23e365,
dd3404990, 8055fc111, 9de439385, 0a14c3dce, 5d0a3f31f, a39197964, c95090a85, 6820249e1, e5c32fd41,
fecc99d16, 987f6e9a3, 0bf1849a9, 7d7fb0d5f, 731acf6de, 26dbef272, 255bc4a7e, fa677e435, bece344bc,
d1a99732f, 0220bf618, ecbd2a944, 4e2c1998a, 5f81acaba, 2e10e3d4f, b6f95b244 (undone by 418871b74),
34d2438e9, a507886cc, fc8e9d12c, 4e1363d78, 3a349f34b, eff3e57dc, a4d6ce82d.

## DopplerX 0.2.18 (2026-12-25)

- When Inkling 2 runs with only part of its experts on the GPU, it drops the experts it will need last,
  not the ones it used first. Its looped layers read about a quarter less from storage for each prompt.
- Those experts reach the GPU through reused upload buffers.

## DopplerX 0.2.17 (2026-12-25)

- Inkling 2 can run with only part of its experts on the GPU: `loading.expertCache.inkling2Pool` keeps
  them in a pool of a chosen size and reads the missing ones as routing asks for them. Off by default.
- Browsers with shared read-only file handles read and hash stored model files in four workers, several
  times faster than on the page's thread. Other browsers keep the previous path.
- Models with 64-wide attention heads read long prompts with one subgroup per query.
- A converted Qwen 4 per-layer lookup table can be packed into 4 bits.
- After the GPU is lost, `rerank`, `embed`, `forecast` and `scoreChoices` on a Capsule session reject
  with `DOPPLER_GPU_DEVICE_LOST` again, instead of saying the operation is not qualified.
- `setPrefillSchedulingPolicy` works on a loaded pipeline, including while it is generating.
- `dopplerx/tooling/storage` exports `createArtifactStorageContext` (open a model from files the caller
  supplies), `createOpfsRangeReaders` (read and hash stored files off the page's thread) and
  `openModelDirectory` (the folder of a downloaded model).
- `describeManifestGpuNeeds` in `dopplerx/tooling/manifest` says which WebGPU features a manifest's
  kernels need, and which of them a policy lets Doppler do without, before anything is downloaded.
- Runtime settings that no code read are gone: all of `shared.ecosystem`, and 24 others such as
  `shared.bridge.allowedDirectories` and `shared.benchmark.comparison.failOnRegression`. A config that
  still sets one behaves as before, because it never had an effect.

## DopplerX 0.2.16 (2026-12-23)

- `npx dopplerx` without `--model` runs `qwen3-0.8b-text`. On a GPU whose storage buffer binding is
  too small for it, the command says so and runs `gemma3-270m`. A model named with `--model` is
  never replaced.
- A model with a packed Q4_K word table is refused from its manifest when the table does not fit the
  GPU, before any weight is downloaded.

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
