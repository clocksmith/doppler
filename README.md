# Doppler

Doppler is a JavaScript library that runs open LLMs such as Gemma and Qwen locally on your GPU with WebGPU, in the browser or in Node, like WebLLM and Transformers.js. Install it from npm as [`dopplerx`](https://www.npmjs.com/package/dopplerx). Doppler generates text, computes embeddings, reranks results, and scores choices on supported models and devices.

**[Ask a model in your browser and see how its answer forms](https://d4da.com/doppler)** · [Run locally](#get-started)

<a href="assets/readme/doppler-demo-hero.mp4"><img src="assets/readme/doppler-demo-hero.gif" width="100%" alt="A recorded Qwen answer appears token by token. Selecting a token reveals its alternatives and their probabilities." /></a>

The page opens with a recorded answer. Pick a word to see what else the model almost said, or ask your own question to run a model on your device. [Watch the full-quality recording](assets/readme/doppler-demo-hero.mp4)

<picture>
  <source media="(max-width: 640px)" srcset="assets/readme/application-mobile.svg" />
  <img src="assets/readme/application.svg" alt="Rig prepares a signed Capsule. A browser or Node application reuses one Doppler session and receives text from its local GPU." />
</picture>

## Get started

`dopplerx` is the current npm package. `doppler-gpu`, its former name, is
deprecated: version 0.8.0 only forwards to `dopplerx` with a warning, and 0.7.8 and
earlier are the old runtime. Replace `doppler-gpu` with `dopplerx` in your
dependencies and imports; see the [0.2 migration guide](docs/api/migration-0.2.md)
for compatibility changes.

```sh
npx --package dopplerx@latest dopplerx --model gemma3-270m --prompt "Describe WebGPU briefly"
```

Use Node 22 (what CI and qualified runs use) and a WebGPU provider; the first run downloads the model. [Getting started](docs/getting-started.md) covers host requirements and embedding; the [Signed Run API](docs/api/root.md) covers Capsule sessions.

[Published versions](https://www.npmjs.com/package/dopplerx) · [Source changelog](CHANGELOG.md) · [Documentation](docs/INDEX.md)

## Benchmarks

<picture>
  <source media="(max-width: 640px)" srcset="assets/readme/retrieval-benchmarks-mobile.svg" />
  <img src="assets/readme/retrieval-benchmarks.svg" alt="Doppler delivers 5.1x Qwen3 Embedding 0.6B and 1.7x Qwen3 Reranker 0.6B throughput versus Transformers.js in recorded Radeon 8060S WebGPU benchmarks, July 2026. 15 warm runs, loading excluded." />
</picture>

[Setup and receipts](docs/model-competition-scoreboard.md)

## Technical architecture

### Preparation, host, and execution ownership

<picture>
  <source media="(max-width: 640px)" srcset="assets/readme/technical-architecture-mobile.svg" />
  <img src="assets/readme/technical-architecture.svg" alt="The host opens a verified session. Each operation leases the loaded model, binds resources and submits WebGPU commands. Settlement releases the lease." />
</picture>

Rig prepares a signed Capsule and its execution plans. Run verifies the artifacts and selects a plan. A session reuses the loaded weights and GPU programs across requests. The application supplies trust and host access.

[Architecture and source owners](docs/architecture.md) · [Resident partition lifetimes](docs/architecture.md#resident-partitions-and-resource-lifetime)

## Evidence

<!-- model-type-clusters:start -->

**Model catalog:** text generators, multimodal generators, diffusion language models, translation specialists, language embedders, rerankers, protein encoders, nucleotide encoders.
The [support matrix](docs/model-support-matrix.md) separates catalog entries
from verified execution and links the lifecycle evidence for each model.

<!-- model-type-clusters:end -->

The [comparison scoreboard](docs/model-competition-scoreboard.md) reports
throughput and loading separately against declared controls. Runtime correctness,
task quality, memory, and lifecycle acceptance remain separate checks.
W8A8 remains experimental.

Raw choice scores are uncalibrated next-token logits unless an explicit calibration record (`dopplerx/structured`) is fitted and applied. Unsupported paths fail closed. The [0.1.5 physical qualification bundle](reports/dopplerx-0.1.5-qualification/README.md), bound to an unshipped archive (`ecb2a13e…`) and not qualifying the published 0.1.7 or the 0.2.x releases, retains cross-vendor F16 kernel and fail-closed precision receipts, standalone `doppler-serve` hybrid KV and recurrent prefix reuse, and Node/Browser capability lifecycle receipts. The retained
[search starter](examples/document-search/README.md) needs renewed signed
eligibility before fresh-install use; see [installation limits](docs/getting-started.md#retained-search-starter).

## Read next

- [API index](docs/api/index.md) — operations and public entrypoints.
- [Architecture](docs/architecture.md) — preparation and execution boundaries.
- [Goals](GOALS.md) · [Contributing](docs/contributing.md) — priorities and development.

## License

[MIT](LICENSE). See [NOTICE](NOTICE) for attribution.
