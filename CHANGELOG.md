# Changelog

The package was published as `doppler-gpu` through 0.7.8 and renamed to `dopplerx` with a version reset
to 0.1.x. Notes for the `doppler-gpu` versions are kept outside the runtime archive in
`docs/status/archive/`: `package-changelog-through-0.7.9.md` and its two earlier snapshots. DopplerX
0.1.5 to 0.2.0 are in `package-changelog-dopplerx-through-0.2.0.md` there, and 0.2.10 to 0.2.13 in
`package-changelog-dopplerx-0.2.10-to-0.2.11.md` and `package-changelog-dopplerx-0.2.12-to-0.2.13.md`.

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

## DopplerX 0.2.14 (2026-12-09)

- Qwen4-35B-A3B decode: subgroup dual-nibble Q4 MoE route, structural
  bind-group cache and HC PreparedDecodeWorkspace reuse, F16 HC decode
  projections, and layer-ahead submit (Jupiter quiet host: 10.31 to 17.69
  decode tok/s, exact 32-token greedy parity).
- Node WebGPU defaults enable `vulkan_enable_f16_on_nvidia`, so Dawn exposes
  `shader-f16` on NVIDIA Vulkan drivers older than 615.71 (Jetson Orin 540.4)
  instead of widening every f16 path to f32. `probeShaderF16` still disables
  f16 when a compile fails.
