# Changelog

The package was published as `doppler-gpu` through 0.7.8 and renamed to `dopplerx` with a version reset
to 0.1.x. Notes for `doppler-gpu` and for DopplerX up to 0.2.14 are in the `package-changelog-*` files in
`docs/status/archive/`, outside the runtime archive.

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
