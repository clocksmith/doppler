# Doppler (dopplerx)

Doppler prepares, optimizes and runs AI models locally with WebGPU in
browsers and Node. Its JavaScript and WGSL runtime has no required npm
dependencies. Use Doppler directly, choose Doe as a Node WebGPU provider
through `doe-gpu`, or run models for Reploid through `@reploid/engine-doppler`.

[Try the token inspector](https://d4da.com/doppler/demo/index.html) · [Intent](INTENT.md) · [Goals](GOALS.md) · [Release notes](CHANGELOG.md)

<a href="assets/readme/doppler-demo-hero.mp4"><img src="assets/readme/doppler-demo-hero.gif" width="100%" alt="Recorded Qwen generation. Selecting a token reveals the alternatives and their probabilities." /></a>

## Quickstart: CLI and Signed Run API

Use Node 22 with a working WebGPU provider. The first run downloads the
model. For devices limited to 128 MiB per storage buffer, try `gemma3-270m`.

```sh
npx --package dopplerx@latest dopplerx --model qwen3-0.8b-text --prompt "How does a solar cell work?"
```

To embed text with a signed Capsule, supply trusted publisher keys, accepted
plan digests and the release's application identity.

```sh
npm install dopplerx
```

```js
import { openCapsule } from 'dopplerx/host';

export async function embed(release, text) {
  const session = await openCapsule(release.capsuleUrl, {
    trustedSigners: release.trustedSigners,
    acceptedTargetPlanDigests: release.acceptedTargetPlanDigests,
  });
  try {
    return await session.embed({ text, application: release.application });
  } finally {
    await session.close();
  }
}
```

Use `createDopplerRun` from `dopplerx` to supply your own ports.
The `dr` interface in `dopplerx/compat` supports migration from older loaders.

[Getting started](docs/getting-started.md) · [Signed Run API](docs/api/root.md) · [Run source](src/capsule-runtime.js) · [Migration guide](docs/api/migration-0.2.md)

## Architecture: Rig → Capsule → Run

<a id="technical-architecture"></a>

**Rig** converts checkpoints offline, quantizes weights and builds execution
plans. A signed **Capsule** binds the tokenizer, weight shards and execution
contract to their digests.

**Run** verifies the signature, selects an accepted plan for the device and
checks the artifacts and shaders. Verification failure stops loading.
Pipelines dispatch WGSL kernels through WebGPU. The WebGPU provider compiles
the shaders for the target backend. Keep a session open to reuse resident
GPU buffers across requests.

```mermaid
flowchart TB
    accTitle: Rig to Capsule to Run lifecycle
    R["Offline Rig<br/>Checkpoint converter and plan forge"]
    C["Signed Capsule<br/>Quantized shards · Tokenizer · Execution contract"]
    R -->|Sign| C
    subgraph H["Host Run"]
        V["Composition root<br/>Verify trust, plan and digests"]
        V --> P["Modality pipelines"] --> K["WebGPU · WGSL kernels"]
        K -->|Reuse resident buffers| P
    end
    C -->|Digest-pinned artifacts| V
    A["Standalone app or Reploid adapter"] --> V
    K --> B["Browser or Node provider<br/>Optional doe-gpu in Node"]
```

[Architecture](docs/architecture.md) · [Conversion contract](docs/conversion-runtime-contract.md) · [Pipeline contract](docs/pipeline-contract.md) · [RDRR format](docs/rdrr-format.md)

[Converter](src/converter/) · [Rig](tools/rig-model-capsule.js) · [Forge](tools/forge-model-capsule.js) · [Composition root](src/client/runtime/composition-root.js) · [Pipelines](src/inference/pipelines/) · [Kernels](src/gpu/)

## Supported Operations vs. Experimental Surfaces

<!-- model-type-clusters:start -->

**Model catalog:** text generators, multimodal generators, diffusion language models, translation specialists, language embedders, rerankers, protein encoders, nucleotide encoders.
The [support matrix](docs/model-support-matrix.md) separates catalog entries
from verified execution and links the lifecycle evidence for each model.

<!-- model-type-clusters:end -->

**Supported paths.** Qualified sessions can generate text, embed documents,
rerank results and score choices. Raw choice scores require explicit
calibration with `dopplerx/structured` before interpretation as probabilities.
The compatibility API adds target sequence scoring and token or layer
inspection. KV cache reuse depends on the model.

**Experimental features** include supervised fine-tuning and LoRA through
`dopplerx/training` and W8A8 quantization. Hardware results cover only the tested
release, device and host.

[Compatibility API](docs/api/compat.md) · [Choices](docs/api/choice-scoring.md) · [Sequences](docs/api/target-sequence-scoring.md) · [Release policy](docs/model-release-platform.md)

## Workbench and Documentation

Select a token in the recorded answer to inspect alternatives, then run
your own prompt locally. Use the benchmark suite to compare runs and the
Lean specifications to check execution assumptions.

[Demo source](demo/index.html) · [Observatory](observatory/) · [Lean specifications](lean/README.md) · [API index](docs/api/index.md) · [Generated exports](docs/api/reference/exports.md) · [Contributing](AGENTS.md) · [MIT license](LICENSE) · [Notice](NOTICE)
