# Doppler Docs Index

The [README](../README.md) is the project front door. Use this index to find the
owner of a contract or the evidence for a claim; package publication, model and
host qualification, and external adoption are separate.

## Install and run

- [Getting Started](getting-started.md) — published installation and first use.
- [Run API](api/root.md) — signed-Capsule source facade and its release scope.
- [Compatibility API](api/compat.md) — explicit published manifest-loading path.
- [Performance and sizing](performance-sizing.md) — measured limits and prerequisites.
- [Product priorities](../README.md#current-priorities) — durable goals and ownership.
- [Product acceptance](../README.md#product-acceptance-and-evidence) — technical requirements and retained campaign evidence.
- [Receipt index](evidence/receipt-index.md) — which retained receipts are superseded by later ones, and errata for receipt summaries that contradict their own data.

## Supported operations and evidence

- [API index](api/index.md) — public operations and stability boundaries.
- [Generation API](api/generation.md) — lower-level text generation.
- [Choice scoring](api/choice-scoring.md) — contextual single-token labels, raw logits, separate qualification.
- [Target sequence scoring](api/target-sequence-scoring.md) — teacher-forced `log P(target | prompt)`, reproducible per pinned provider.
- [Model support matrix](model-support-matrix.md) — generated model verification scope.
- [Model support inventory](model-support-inventory.md) — evidence gaps.
- [Subsystem support](subsystem-support-matrix.md) — public, experimental, and internal-only status.
- [Model competition scoreboard](model-competition-scoreboard.md) — comparison receipts.
- [Release matrix](release-matrix.md) — engines, models and local comparison lanes, generated from the benchmark registry.

## Model preparation

- [Library engineering workflows](developer-guides/library-engineering-workflows.md) — repository conversion, verification, and benchmarks.
- [Developer guides](developer-guides/README.md) — task-oriented extension playbooks.
- [Onboarding tooling](onboarding-tooling.md) — source inspection, checks, and scaffolding.
- [RDRR format](rdrr-format.md) — runtime artifact specification.
- [Conversion/runtime contract](conversion-runtime-contract.md) — ownership and overrides.
- [ModelIR v2 and source-truth Rig](model-ir-v2-source-truth-forge.md) — semantics and provenance.
- [Model promotion](model-promotion-playbook.md) and [registry workflow](registry-workflow.md) — artifact/catalog/hosting synchronization.
- [Direct-source proof lanes](direct-source-proof-lanes.md) — additional source-format promotion requirements.
- [Node verified-piece gathering](developer-guides/verified-piece-gather.md) — bounded worker range leases, timing attribution, and optional host-protected piece caching.

## Integration

- [Architecture](architecture.md#technical-diagrams) — component diagrams, Capsule execution, partition resource lifetimes, and host boundaries.
- [Resident partitions](distribution/resident-partition-execution.md) — public factories, implemented restrictions, and remaining physical acceptance.
- [Program Bundles](integration/program-bundle.md) — closed export and optional provider integration.
- [Product integration qualification](product-integration-qualification.md) — identity and application outcomes.
- [Provider conformance](provider-conformance.md) — separately scoped browser/Node/provider support.
- [Runtime ownership](runtime-ownership.md) — choosing an execution owner with evidence.
- [Bun qualification](bun-product-qualification.md) — experimental host evidence and promotion.
- [Advanced root exports](api/advanced-root-exports.md) — lower-level APIs.

## Advanced operations

- [Rig/Run naming](rig-run-naming.md) — names and compatibility.
- [Component index](component-index.md) — generated authority map.
- [Pipeline contract](pipeline-contract.md) and [config](config.md) — normative execution behavior.
- [CLI reference](cli.md), [tooling API](api/tooling.md), and [operations](operations.md) — engineering commands and diagnostics.
- [Incremental Capsule streams](capsule-streaming.md) — migration and receipt transport.
- [Revocation](revocation.md) — explicit trust and release-history boundaries.
- [Release contract](model-release-platform.md) — Capsule release closure, the non-promoting release command, and activation and custody boundaries.
- [LoRA format](lora-format.md) — separately scoped capability.
- [Generated exports](api/reference/exports.md) — machine-derived inventory.

## Historical and experimental campaigns

- Archived package changelogs [DopplerX through 0.2.0](status/archive/package-changelog-dopplerx-through-0.2.0.md), and for `doppler-gpu` [through 0.7.9](status/archive/package-changelog-through-0.7.9.md), [through 0.6.1](status/archive/package-changelog-through-0.6.1.md) and [through 0.4.15](status/archive/package-changelog-through-0.4.15.md) — retained history of the former `doppler-gpu` package.
- [Search starter](../examples/document-search/README.md) — versioned example; fresh-install metadata expired.
- [Glimmer campaign](programs/glimmer-architectural-generalization.md) — lowered candidates with failing source parity; separate capability gates.
- [MoM layer draft](distribution/mom-layer-draft.md) — experimental coordination/research proposal.

## Testing and Benchmarks

- [Testing Runbook](testing-runbook.md) - canonical test tiers, repository gate, and what CI runs.
- [Inference test matrix](inference-test-matrix.md) - layered coverage and representative-model slicing.
- [Debug playbook](debug-playbook.md) - debug workflow.
- [Test harness guide](../tests/GUIDE.md) and [kernel test coverage](../tests/kernels/GUIDE.md) - harness and kernel test references.
- [Kernel Testing Design](kernel-testing-design.md) - kernel correctness design guidance.
- [Kernel compatibility and overrides](style/wgsl-style-guide.md#kernel-compatibility-and-overrides) - override and compatibility policy.
- [Potential Doppler optimizations](performance/potential-optimizations.md) - single prepared-execution opportunity inventory, ordered implementation and evidence gates.
- [Kernel Performance Optimization](developer-guides/16-kernel-performance-optimization.md) - phase-led GPU optimization, negative results, and parity stopping rules.
- [Kernel Benchmark Baselines](../tests/kernels/benchmarks.md) - expected kernel perf ranges and reference baselines.
- [Routing-aware acceptance](routing-aware-acceptance.md) - proposed gate for routed-MoE models: near-tie root attribution, forced controls, pre-registered task quality.
- [Benchmark Methodology](benchmark-methodology.md) - fairness and claim publication policy.
- [Vendor Registry](../benchmarks/vendors/README.md) - cross-product benchmark contracts and tooling.

## Training and Distillation

- [Training Handbook](training-handbook.md) - canonical operator workflow, gates, and artifact contract.
- [Training Artifact Policy](training-artifact-policy.md)
- [Verifier-Guided and RLVR Training Contract](rlvr-training-contract.md) - method names, rollout and reward receipts, verifier separation, and promotion gates.
- [WGSL Repair and Writer Campaign](https://github.com/clocksmith/gamma/blob/main/projects/distillation/wgsl/campaign/README.md) - moved to Gamma: V8 student replay, V9-V13 repair, writer v1-v3, and source catalog v2 receipts, tools, and policies.
- [Qwen 3.5 9B Metal status](status/qwen35-9b-metal-status.md) - current verdict and dated chronology for the Qwen 3.5 9B M3 lane; the dated status pages link here.
- [WGSL Writer v2 Result](status/wgsl-writer-v2-result-2026-07-14.md) - Qwen 3.5 9B seed 47 is selected, three-seed semantic confirmation passes at 95.83% mean, and the selected LoRA has exact Transformers-to-Doppler completion parity; external promotion and general writing remain blocked.
- [Qwen 3.5 9B Doppler-Native Training Parity Design](status/qwen35-9b-doppler-native-training-parity-design-2026-07-12.md) - SAME-R backend-parity gates, implemented F16 frozen-weight mechanics, and explicit Qwen hybrid-graph blockers.
- [Training Migrations](training-migrations.md)

## Style Guides

- [Style Guides](style/README.md)

## Specs and Source Readmes

- [Benchmark Schema](../benchmarks/benchmark-schema.json)
- [Training Engine](../src/experimental/training/GUIDE.md)
- [Inference Guide](../src/inference/GUIDE.md)
- [Kernel Tests](../tests/kernels/GUIDE.md)

[Execution backend privacy boundary](execution-privacy-contract.md) and [two-server shares research route](../tools/privacy-concrete/SHARES.md) (research only; production cryptographic admission closed).
