# Doppler Developer Guides

Task-oriented guide map for extending Doppler.

Use this directory when the question is not "how does Doppler work?" but
"how do I add X without missing the contract checks?"

Reference lookup:
- General and JavaScript invariants: `docs/style/general-style-guide.doc.jsonl` and
  `docs/style/javascript-style-guide.doc.jsonl`.
- Shader contracts: `docs/style/wgsl-style-guide.doc.jsonl`.
- Command surfaces: `docs/style/command-interface-design-guide.doc.jsonl`.

Use the sections relevant to the question at hand. These guides are references,
not a reading gate before implementation.

Normative references still live elsewhere:
- `docs/style/*.md` define coding and contract rules
- `docs/config.doc.jsonl` defines config/runtime behavior
- `docs/conversion-runtime-contract.doc.jsonl` defines conversion-owned vs runtime-owned fields
- `docs/kernel-testing-design.doc.jsonl` defines kernel verification expectations

## How To Use This Directory

1. Start with the smallest guide that matches your change.
2. Identify the contracts and verification relevant to the changed behavior.
   Choose the implementation order from the actual code and observed failures.
3. If your change spans multiple areas, use a composite guide and then open the referenced atomic guides.

Every guide in this directory should answer the same four questions:
- what to touch
- in what order to touch it
- how to verify it
- what the common misses are

## Start Here If You Want To Add X

Atomic guides (numbered) describe one extension point; composite guides compose
several atomic guides.

| Goal | Start with | Kind | Blast radius |
| --- | --- | --- | --- |
| Understand ownership before changing config, kernels, registries, or hosted models | [config-source-of-truth.doc.jsonl](config-source-of-truth.doc.jsonl) | reference | source-of-truth map for conversion, runtime, harness, kernel, model, hosted registry, and evidence policy |
| Run a first verify, local conversion, or benchmark from the repository | [library-engineering-workflows.doc.jsonl](library-engineering-workflows.doc.jsonl) | reference | CLI commands only |
| Add a model end to end with research, debug, verify, and bench discipline | [model-onboarding-playbook.doc.jsonl](model-onboarding-playbook.doc.jsonl) | composite | conversion, runtime, debug, verify, and bench planning |
| Tune runtime behavior without code changes | [01-runtime-profile.doc.jsonl](01-runtime-profile.doc.jsonl) | atomic | JSON only |
| Put an existing chat format on a model | [02-assign-chat-template.doc.jsonl](02-assign-chat-template.doc.jsonl) | atomic | JSON only |
| Add a new model family contract | [03-model-family-config.doc.jsonl](03-model-family-config.doc.jsonl) | atomic | migration note: explicit conversion config, no family registry |
| Convert a checkpoint with an existing family | [04-conversion-config.doc.jsonl](04-conversion-config.doc.jsonl) | atomic | JSON only |
| Publish a verified artifact | [05-promote-model-artifact.doc.jsonl](05-promote-model-artifact.doc.jsonl) | atomic | catalog metadata, external storage, HF publication |
| Migrate model artifacts to source/weight/manifest identity | [historical artifact identity migration](https://github.com/clocksmith/doppler/blob/4b28d7831f12884c53e3a4c6e3470ca0dea9775f/docs/developer-guides/artifact-identity-migration-plan.md) | migration | retained migration evidence |
| Compose existing kernels differently | [06-kernel-path-config.doc.jsonl](06-kernel-path-config.doc.jsonl) | atomic | execution graph + transforms, no new WGSL |
| Export a portable Doe/Cerebras model program | [../integration/program-bundle.doc.jsonl](../integration/program-bundle.doc.jsonl) | reference | Program Bundle schema, exporter, transcript gate |
| Add a new config/manifest field | [07-manifest-runtime-field.doc.jsonl](07-manifest-runtime-field.doc.jsonl) | atomic | schema + merge + parser + tests |
| Add a new built-in chat formatter | [08-chat-template-formatter.doc.jsonl](08-chat-template-formatter.doc.jsonl) | atomic | JS + type declarations + tests |
| Add a new sampler or sampling knob | [09-sampling-strategy.doc.jsonl](09-sampling-strategy.doc.jsonl) | atomic | schema + runtime + tests |
| Add a new activation | [10-activation-implementation.doc.jsonl](10-activation-implementation.doc.jsonl) | atomic | WGSL + runtime + config + tests |
| Add a new kernel or kernel variant | [11-wgsl-kernel.doc.jsonl](11-wgsl-kernel.doc.jsonl) | atomic | WGSL + wrapper/selection + tests |
| Add a new top-level command | [12-command-surface.doc.jsonl](12-command-surface.doc.jsonl) | atomic | both runners + command contract + docs |
| Add a new attention mechanism | [13-attention-variant.doc.jsonl](13-attention-variant.doc.jsonl) | atomic | deep pipeline + kernels + tests (existing transformer pipeline only) |
| Add a new quantization format | [14-quantization-format.doc.jsonl](14-quantization-format.doc.jsonl) | atomic | converter + loader + kernels + tests |
| Add a new KV-cache layout | [15-kvcache-layout.doc.jsonl](15-kvcache-layout.doc.jsonl) | atomic | cache internals + attention integration |
| Optimize a correct GPU kernel path | [16-kernel-performance-optimization.doc.jsonl](16-kernel-performance-optimization.doc.jsonl) | atomic | WGSL + runtime profile + GPU tests + benchmark evidence |
| Add a new model family that still fits an existing pipeline | [composite-model-family.doc.jsonl](composite-model-family.doc.jsonl) | composite | cross-cutting within an existing pipeline family |
| Add a new pipeline family or new `modelType` ecosystem | [composite-pipeline-family.doc.jsonl](composite-pipeline-family.doc.jsonl) | composite | full vertical slice across a new pipeline family |

Feature notes for specific runtime paths:
[hyper-connection-mix-branch.doc.jsonl](hyper-connection-mix-branch.doc.jsonl),
[mapped-expert-upload-cache.doc.jsonl](mapped-expert-upload-cache.doc.jsonl),
[routed-expert-tracing.doc.jsonl](routed-expert-tracing.doc.jsonl),
[verified-piece-gather.doc.jsonl](verified-piece-gather.doc.jsonl).

## Composite Guides

These are not numbered because they compose multiple atomic guides.

### [model-onboarding-playbook.doc.jsonl](model-onboarding-playbook.doc.jsonl)

Use when adding a model and you need the full plan before implementation:

- source research
- conversion/runtime ownership split
- execution-graph strategy
- deterministic verify/debug ladder
- benchmark discipline
- promotion gate

This is the front door for model onboarding. After it narrows the scope, switch
to [composite-model-family.doc.jsonl](composite-model-family.doc.jsonl) or
[composite-pipeline-family.doc.jsonl](composite-pipeline-family.doc.jsonl) plus the atomic
guides that match the concrete work.

### [composite-model-family.doc.jsonl](composite-model-family.doc.jsonl)

Use when adding a new model family that still fits an existing pipeline family.

Usually composes:
- [02-assign-chat-template.doc.jsonl](02-assign-chat-template.doc.jsonl)
- [03-model-family-config.doc.jsonl](03-model-family-config.doc.jsonl)
- [04-conversion-config.doc.jsonl](04-conversion-config.doc.jsonl)
- [06-kernel-path-config.doc.jsonl](06-kernel-path-config.doc.jsonl)
- [07-manifest-runtime-field.doc.jsonl](07-manifest-runtime-field.doc.jsonl)
- [08-chat-template-formatter.doc.jsonl](08-chat-template-formatter.doc.jsonl)
- [10-activation-implementation.doc.jsonl](10-activation-implementation.doc.jsonl)
- [11-wgsl-kernel.doc.jsonl](11-wgsl-kernel.doc.jsonl)
- [13-attention-variant.doc.jsonl](13-attention-variant.doc.jsonl)
- [14-quantization-format.doc.jsonl](14-quantization-format.doc.jsonl)

### [composite-pipeline-family.doc.jsonl](composite-pipeline-family.doc.jsonl)

Use when adding a fundamentally new pipeline family or new `modelType`
ecosystem.

Usually composes:
- [07-manifest-runtime-field.doc.jsonl](07-manifest-runtime-field.doc.jsonl)
- [11-wgsl-kernel.doc.jsonl](11-wgsl-kernel.doc.jsonl)
- [12-command-surface.doc.jsonl](12-command-surface.doc.jsonl)
- [15-kvcache-layout.doc.jsonl](15-kvcache-layout.doc.jsonl)

And also requires:
- pipeline registry wiring
- public API/export wiring
- package entrypoint updates
- API docs and export-inventory sync

## Required Shape For Each Guide

Use [_template.doc.jsonl](_template.doc.jsonl) when writing the individual guides.

Every guide should include:
- Goal
- When to use this guide
- Blast radius
- Required touch points
- Recommended order
- Verification
- Common misses
- Related guides
- Canonical references

## Cross-Cutting Rules

These apply to every guide in this directory:

- Fail fast, not silent. Unsupported capability or invalid config must throw an actionable error.
- JSON is the behavior contract. Runtime-visible decisions belong in manifests, config assets, and rule maps, not hidden JS branching.
- Run/record parity matters for kernel work. If a wrapper supports both paths, they must use the same resolved constants and behavior.
- No ad hoc runtime logging. Use the debug system in runtime code and keep direct `console.*` limited to allowed entrypoints.
- Contract updates are same-change work. If behavior changes, update schema, config, docs, and tests together.
