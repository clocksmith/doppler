# Inference Debug Protocol

Referenced by: `AGENTS.md` (correctness regression discipline)

When a model loads but produces incoherent output, follow this fail-closed debug ladder.
This page is the canonical ladder; other guides link here instead of restating it.
Do not skip ahead to architecture theories or benchmark tweaks.

## 0. Check manifest-config parity first

- Read the manifest on disk and the conversion config in `src/config/conversion/`.
- If any inference field disagrees (dtype, kernel, session, layerPattern), the manifest is stale — re-refresh it, do not patch runtime code.
- The conversion config is the source of truth. The manifest is a stamped artifact.

## 1. Classify the failure

- `tokenization / chat-template`
- `conversion / artifact integrity`
- `runtime numerics`
- `surface / harness parity`
- `benchmark-only`

## 2. Establish one trusted reference before changing code

- For model-quality failures, get a deterministic reference from the source runtime when possible.
- Capture: exact prompt text, exact token IDs, one early activation slice, one output/logits slice.

## 3. Use boundary diffs, not broad speculation

Before the boundary diffs, dump the phase-specific execution contract:
- resolved prefill and decode kernel paths
- active `decodeMode` and `batchGuardReason`
- speculation / multi-token decode state
- actual loaded weight/materialization dtype for the hot ops

Then compare this sequence and stop at the first divergent boundary:
- embeddings
- post input norm
- Q/K/V pre-RoPE
- Q/K post-RoPE
- attention output
- FFN output
- final logits

Use `doppler boundary capture` and `doppler boundary compare` to turn operator
diagnostics into the semantic artifacts described in
[`docs/evidence-loop.md`](../evidence-loop.md). A boundary record must include
sample coordinates and values, a full-tensor digest, statistics, and a
versioned tolerance-policy ID.

## 4. Quantized failure control

Run one F16 or source-precision control before touching quantized kernels:
- F16/source-precision good + quantized bad => quantized path issue
- F16/source-precision bad + quantized bad => shared conversion/layout/runtime issue

The quantized boundary promotion gate requires the passing source-precision
comparison receipt; a token-only match does not replace it.

## 5. Stop prompt/harness churn once token IDs match

If token IDs or embeddings already match, do not keep changing templates, harnesses, or benchmark wrappers until a later boundary proves they are relevant.

## 6. Prefer one new probe over one new theory

Add the smallest permanent/config-driven probe needed to classify the next boundary.
Do not add throwaway logs.

## 7. Conversion status is fail-closed

Do not mark a conversion as complete unless all of these exist and agree:
- successful process exit
- `manifest.json`
- expected shard set
- valid conversion report

A directory with shards but no manifest is an interrupted conversion, not a usable artifact.

## 8. Regression after a code change

When a kernel swap, transform, dtype policy or materialization change produces
incorrect output, the ladder above (classify, reference, dump, compare, isolate)
captures the first numerical or token divergence before broad runtime refactoring.

- Hypothesis first: write down one falsifiable hypothesis and the diagnostic that
  would disprove it. Read at most five files before running a diagnostic.
- Measure before tracing: once a behavioral difference is isolated (path A
  correct, path B wrong), take a per-layer or per-op numerical readback with
  probes at the first divergence, not more static analysis.
- Scope the change, not the codebase: if the regression correlates with a
  transform or kernel swap, diff the execution graph before and after it instead
  of tracing the whole pipeline.

How to read each step's result, conversion triage order, and required deliverables:
[Debug Playbook](../debug-playbook.md).
Reusable report template: [debug-investigation-template.md](../debug-investigation-template.md).
