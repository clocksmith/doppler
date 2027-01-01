# Doppler (dopplerx)

Doppler prepares, optimizes and runs AI models locally with WebGPU in
browsers and Node. Its JavaScript and WGSL runtime has no required npm
dependencies. Use Doppler directly, choose Doe as a Node WebGPU provider
through `doe-gpu`, or run models for Reploid through `@reploid/engine-doppler`.

[Try the token inspector](https://d4da.com/doppler/demo/index.html) · [Intent](intent.json) · [Goals](#project-goals) · [Release notes](CHANGELOG.doc.jsonl)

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

[Getting started](docs/getting-started.doc.jsonl) · [Signed Run API](docs/api/root.doc.jsonl) · [Run source](src/capsule-runtime.js) · [Migration guide](docs/api/migration-0.2.doc.jsonl)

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

[Architecture](docs/architecture.doc.jsonl) · [Conversion contract](docs/conversion-runtime-contract.doc.jsonl) · [Pipeline contract](docs/pipeline-contract.doc.jsonl) · [RDRR format](docs/rdrr-format.doc.jsonl)

[Converter](src/converter/) · [Rig](tools/rig-model-capsule.js) · [Forge](tools/forge-model-capsule.js) · [Composition root](src/client/runtime/composition-root.js) · [Pipelines](src/inference/pipelines/) · [Kernels](src/gpu/)

## Supported Operations vs. Experimental Surfaces

<!-- model-type-clusters:start -->

**Model catalog:** text generators, multimodal generators, diffusion language models, translation specialists, language embedders, rerankers, protein encoders, nucleotide encoders.
The [support matrix](docs/model-support-matrix.doc.jsonl) separates catalog entries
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

[Compatibility API](docs/api/compat.doc.jsonl) · [Choices](docs/api/choice-scoring.doc.jsonl) · [Sequences](docs/api/target-sequence-scoring.doc.jsonl) · [Release policy](docs/model-release-platform.doc.jsonl)

## Workbench and Documentation

Select a token in the recorded answer to inspect alternatives, then run
your own prompt locally. Use the benchmark suite to compare runs and the
Lean specifications to check execution assumptions.

[Demo source](demo/index.html) · [Observatory](observatory/) · [Lean specifications](lean/README.md) · [API index](docs/api/index.doc.jsonl) · [Generated exports](docs/api/reference/exports.doc.jsonl) · [Contributing](AGENTS.md) · [MIT license](LICENSE) · [Notice](NOTICE)

## Project goals

<details>
<summary>Doppler Goals</summary>

<!-- project-goals:start -->

## Mission & Thesis

Doppler is a JavaScript library for running AI models locally through WebGPU.

**Portable local inference is ordinary software, not an opaque cloud service.**

Make AI an ordinary application dependency, without a separate Python environment
or mandatory cloud inference service. Generation, embeddings, reranking, and typed choice scoring are
independently usable, composable capabilities; Doppler handles loading, GPU execution, streaming, cancellation,
and cleanup. Choice scores have an explicit model/operation identity and defined
interpretation; calibration requires separate evidence. Applications own decisions,
permissions and side effects. Browser and Node support are qualified separately; Bun remains
experimental. Host prerequisites still apply: Node may require installation of
a WebGPU provider. JavaScript/WGSL does not mean no native dependencies anywhere.

Rig, the model compiler and preparation system behind the library, prepares
supported sources, weights, and GPU programs and evaluates correctness and
performance. A Capsule is its signed, versioned executable model package; a
TargetPlan identifies a declared implementation and its execution requirements. Runtime
verifies and executes the declared implementation; applications control trusted
publishers and upgrades. Speed, simplicity, portability, and increasingly efficient
new-model support are the advantage. Verification makes that advantage dependable,
not the primary reason developers install Doppler.

## Intended Beneficiaries

1. **Client & Web Application Developers**: Engineers embedding local generation,
   reranking, and embeddings without a mandatory cloud inference service.
2. **Local Autonomous Systems (Reploid)**: Goal-directed agent runtimes requiring dependable, local token generation, embedding lookup, and verifiable execution receipts.
3. **Enterprise Privacy & Security Teams**: Organizations requiring tested local
   document/query processing and explicit control over network activity, not an
   assumption that WebGPU alone guarantees privacy.

## Desired Outcomes

<!-- goals: generated from the private Mesh registry -->
1. **Independent Standalone Adoption**: Maintainers voluntarily retain Doppler-backed models because they are faster, simpler to ship, and more dependable than alternatives. Free adoption counts as full technical success.
2. **Signed Capsule Integrity**: Deliver immutable, content-addressed model packages with reproducible quantization, verified tokenizers, and execution graphs.
3. **Fail-Closed Execution**: Unsupported hardware capabilities, missing WebGPU extensions, or corrupt weights fail closed with explicit diagnostic receipts rather than falling back to unverified CPU paths.
4. **First-Class Observability**: Make loading, verification, execution, and cleanup
   understandable through honest progress and observations. Preserve token-level
   inspection and kernel timing where supported, without changing computation.
<!-- end goals -->

Doppler owns correct, efficient model execution and reproducible evidence for
numerical accuracy, loading, memory, prefill and decode on each qualified platform.
It supplies the execution engine and its measurements; Poolday owns placement,
contributor lifecycle, delivered service performance and accounting.

## Current priorities

This section states Doppler's public product priorities; the acceptance section
below and retained campaign evidence do not create competing work queues. The
maintainers sequence work separately; public contributors pick work from
[GitHub issues](https://github.com/clocksmith/doppler/issues) within these
boundaries.

Doppler is one independently useful JavaScript model-execution library. Prioritize
useful outputs, straightforward installation, large local model capability and
efficiency, fast opening, bounded memory, reusable sessions, cancellation, and
recovery. Generation, embeddings, reranking,
[typed choice scoring](docs/api/choice-scoring.doc.jsonl), and supported partition
execution interfaces use the same maintained implementation; applications own
placement and transport. Scoring uses contextual single-token labels and raw
logits; calibration and task quality require separate evidence.

Expand models and optimizations around demonstrated application needs, backed by
exact numerical parity and fair local baseline comparisons against strong native
and browser controls. Rewriting requires new task-quality evidence; it is not an
automatic next campaign. Doe is optional and does not replace a browser backend
by download alone. Do not begin a Doe comparison, new modality, speculative
distributed architecture, training campaign, or model-catalog expansion merely
because an older plan lists it. Verification supports dependable execution;
retained independent use establishes product value. Numerical parity, useful
answers, and ordinary application operation are separate acceptance claims;
preserve failures and unchanged references. Keep Rig → Capsule → Run, stable
public compatibility contracts for downstream consumers, explicit ownership, and
application-controlled trust and upgrades intact.

## Operating Loops

1. **Inference & Telemetry Loop**:
   ```text
   Load Capsule -> Verify Identity -> Allocate WebGPU Buffers -> Execute Kernels -> Stream Tokens & Evidence Receipts
   ```
2. **Model Qualification Loop**:
   ```text
   Source Weights -> Quantization & Graph Compilation -> Accuracy/Oracle Parity Verification -> Generate Signed Capsule & Release Receipt
   ```

## Strategic Constraints

- Provider neutrality: Doppler operates on standard WebGPU across browsers and runtimes without proprietary hardware lock-in.
- Standalone sufficiency: Doppler must succeed as a self-contained open library; payment, partner dependencies, or multi-repo integrations do not gate technical completion.
- Deterministic verification: Evidence receipts must bind exact model hashes, kernel configurations, and execution environments.
- Reploid is one consumer of the same public capabilities. It owns agents, peer
  coordination, consent, and application policy; Doppler supplies inference.
- Cancellation does not interrupt already submitted GPU commands; cleanup does
  not promise immediate physical memory reclamation. Allocation failure and device
  loss remain possible even for a qualified plan.
- Numerical acceptance is scoped to declared implementations and environments,
  not a promise of bit-identical output across every GPU. Offline operation enforces
  known release history, not unseen revocations or arbitrary cross-version state.
- Privacy is tested across the complete application. No claims of zero egress
  risk, zero infrastructure cost, instant interactions, or immunity to crashes.

## Explicit Exclusions

Doppler's runtime does not own application workflows or search/index policy.
Complete reference applications under `examples/` demonstrate ordinary public-API
consumption without adding those responsibilities to the library. Universal
unverified model catalogs, cloud-hosted API proxy layers, and unbacked performance
claims remain excluded.

## Product acceptance and evidence

This file owns Doppler's mission, priorities, and product acceptance requirements.
The technical owners below define their detailed contracts. The current joint
Doppler–Reploid integration follows Reploid's implementation roadmap, which is
maintained privately; it does not replace Doppler's independent product goals.

### Standalone adoption acceptance

Independent adoption means an unrelated application voluntarily retains Doppler
for useful outputs, simpler integration, dependable operation, or a measured
resource advantage. Internal reference integrations have separate evidence.
Neither payment nor external adoption is permission to release a technically
qualified configuration.

- [Root API](docs/api/root.doc.jsonl) and [getting started](docs/getting-started.doc.jsonl) own ordinary use.
- [Product integration qualification](docs/product-integration-qualification.doc.jsonl) owns
  application, workload, provider, lifecycle, and numerical identity.
- [Release contract](docs/model-release-platform.doc.jsonl) owns Capsule release closure
  and the non-promoting release command; the application retains activation and
  rollback authority.
- [Resident partitions](docs/distribution/resident-partition-execution.doc.jsonl) owns the
  public distributed execution boundary. Reploid owns placement and transport.

<a id="next-product-increment-copy-and-run-local-search"></a>

#### Search application acceptance

The historical search starter is a completed reference integration, not the current work
sequence. Its original signed first-install window expired; installed receipts remain
scoped to their recorded bytes and environment, and fresh distribution requires new
metadata and its own acceptance. The retained integration requirements live in the
[example](examples/document-search/README.md),
[controller contract](examples/document-search/ENGINEERING.doc.jsonl), and
[retained maintenance receipt](artifacts/document-search-maintenance-2026-09-26/README.md).
They do not authorize another search, model, or provider campaign.

### Artifact and runtime acceptance

Rig prepares source semantics and declared implementations. Capsules bind their
signed executable identity. Run validates and executes accepted compatible
implementations; applications own policy, trust, activation, and side effects.

| Subject | Contract owner |
| --- | --- |
| Artifact and catalog identity | [RDRR format](docs/rdrr-format.doc.jsonl), [model promotion](docs/model-promotion-playbook.doc.jsonl) |
| Source semantics and lowering | [ModelIR](docs/model-ir-v2-source-truth-forge.doc.jsonl), [conversion/runtime contract](docs/conversion-runtime-contract.doc.jsonl) |
| Signed releases and upgrades | [Capsule release contract](docs/model-release-platform.doc.jsonl#capsule-release-closure), [identity migration](docs/capsule-identity-migration.doc.jsonl) |
| Config and execution | [Config](docs/config.doc.jsonl), [pipeline contract](docs/pipeline-contract.doc.jsonl), [session lifecycle](docs/api/root.doc.jsonl) |
| Providers and hosts | [Provider conformance](docs/provider-conformance.doc.jsonl), [runtime ownership](docs/runtime-ownership.doc.jsonl), [Bun qualification](docs/bun-product-qualification.doc.jsonl) |
| Public command surfaces | [CLI](docs/cli.doc.jsonl), [tooling API](docs/api/tooling.doc.jsonl) |

Unsupported behavior fails explicitly. Run never silently replaces model bytes,
precision, shaders, graph meaning, or a signed TargetPlan. A simpler public API
uses this maintained engine and preserves those boundaries.

### Correctness and performance acceptance

Doppler targets best-in-class browser inference against current Transformers.js
on ONNX Runtime Web and competitive custom WGSL engines, and performance
comparable to or better than MLX/MLX-LM, llama.cpp and supported optimized native
inference configurations on the same hardware and workloads. Select challengers
from current implementations and reproducible claims, including operator-level
kernel work; framework familiarity alone does not define the competitive field. This is an
engineering objective, not an achieved ranking. Qualify browser and Node results
separately; compare native engines on their appropriate accelerated backends.
Measure first useful output, sustained execution, complete-request latency,
cold/warm preparation and memory, with correctness and reliability intact.
Publish wins, parity, losses and unsupported comparisons by model, device and
workload; one fast decode result cannot establish overall leadership. Standalone
engine comparisons remain separate from Reploid's distributed-service overhead.

[Benchmark methodology](docs/benchmark-methodology.doc.jsonl),
[claim policy](tools/policies/release-claim-policy.json), and the machine-owned support/claim registries
own promotion criteria. Freeze the correctness class, inputs, precision,
tolerance, timing boundary, controls, and regression bounds before execution.
Do not weaken acceptance after observing a failure.

Exact bits/tokens, tolerance-bounded numerics, semantic equivalence, and held-out
task quality are distinct requirements. Execution or device agreement alone
cannot substitute for the declared independent reference or application quality.
Record cold and warm costs, failed attempts, unsupported paths, and measurement
limits; a fast but incorrect or unreliable result does not qualify.

#### Bounded recursive improvement

[Optimization contracts](src/config/schema/policy/optimization-contract.schema.json) and
[training artifact policy](docs/training-artifact-policy.doc.jsonl) own candidate, evaluator,
lineage, budget, and promotion boundaries. Applications retain activation
control. Training remains separately scoped; available code is not support.

### Machine reporting

Registries and retained receipts own status; prose does not copy their verdicts.

| Command | Authority |
| --- | --- |
| `npm run goals:check` / `goals:report` | `src/config/goal-completion-matrix.json` |
| `npm run product:readiness:report` / `product:readiness:check` | Exact-archive acceptance, support, adoption, and deployment projections |
| `npm run product:integrations:check` | `tools/policies/product-integration-qualification.json` |
| `npm run provider:conformance:check` | `tools/policies/provider-conformance.json` |
| `npm run runtime:ownership:check` | `benchmarks/vendors/runtime-ownership-decisions.json` |
| `npm run revocations:check` / `revocations:authority:check` | Bundled deny records and separately qualified signed authority |
| `npm run promotion:monitoring:check` | `tools/policies/runtime-promotion-monitoring.json` |
| `npm run claims:evidence:check` | `tools/policies/claim-evidence-contract.json` |
| `npm run artifact:contract:check` | `tools/policies/model-artifact-contract.json` |
| `npm run commands:surface:check` | `tools/policies/command-surface-contract.json` |
| `npm run policy:schemas:check` | `src/config/schema/policy-schema-registry.json` |
| `npm run support:subsystems:check` | `tools/policies/subsystem-support-contract.json` |
| `npm run catscan:check` | Component charters and their generated index |

Readiness binds the selected acceptance record and archive hash, not HEAD or a
matching version number. Technical configuration, support, adoption, deployment,
and revocation authority remain separate. Recording evidence never activates a
candidate or grants production authority. Missing evidence stays incomplete.

### Historical campaigns

Earlier search, Doe comparison, network, adoption, observability, and release
sequences are historical, not additional work queues. Current artifact/API
requirements belong to the owners linked above.

---

Links:
- Strategic intent links to local invariants in [intent.json](intent.json).
- Technical boundaries and owned authority are chartered in [catscan.json](catscan.json).

<!-- project-goals:end -->

</details>

## Document records

Run `node tools/documents.js decode FILE.doc.jsonl` to read a guide or recover original evidence bytes. Use `node tools/documents.js encode EDITED_FILE` to regenerate a record. Historical links retain their original names. Run `node tools/document-view.js restore NEW_DIRECTORY` to reproduce those paths outside this checkout. See the [skill loader instructions](skills/README.md).
