# Debug Playbook

How to read the results of the inference debug ladder for inference regressions,
incoherent output, and conversion-vs-runtime triage.

The ladder itself (failure classes, trusted reference, boundary order, quantized
control, conversion completion) is canonical in
[Inference Debug Protocol](agents/debug-protocol.md). This page adds the
interpretation for each step. Its goal is the shortest path to the first
divergent boundary.

## 1. Classification

Use the protocol's failure classes. Do not mix categories until the current one
is either confirmed or ruled out.

## 2. Trusted reference

In addition to the protocol's capture list, record the deterministic sampling
tuple. Without the full set you do not yet have a stable comparison target.

## 3. Reading boundary diffs

Compare the same token in the protocol's boundary order and stop at the first
divergence:

- divergence before RoPE usually points to weight loading, dequantization, tensor layout, or matmul
- divergence after RoPE but before attention output usually points to RoPE application or masking
- divergence only after attention output points to residual/FFN/downstream path

## 4. Reading the quantized-model control split

The protocol's F16 or source-precision control tells a quantized-path issue from
a shared one. It is required before claiming a Q4K-specific or runtime-wide bug.
One more pattern: if embeddings and post-input-norm match but Q/K/V diverge,
look at the projection weight path, the dequant path, or matmul dispatch.

The protocol's rule about matched boundaries applies further down too. Once
post-input-norm matches, leave RMSNorm alone and move to the next unresolved
boundary.

## 5. Fresh conversions

Work through the [conversion triage](agents/conversion-protocol.md#conversion-triage-protocol-required)
before classifying a runtime divergence.

## 6. Required deliverables for a serious debug pass

- failing command/config
- trusted reference values
- first divergent boundary
- classification of likely owner (`tokenization`, `conversion`, `runtime`, `surface`)
- next binary split or fix

Use [debug-investigation-template.md](debug-investigation-template.md) when the investigation spans multiple iterations or agents.

## GPU phase timing diagnostics

`CommandRecorder` accepts `profilePhase: 'prefill' | 'decode' | null` as explicit
observation metadata. `setProfilePhase()` attributes subsequent passes; labels do
not select phases. Generation recorders bind their phase at creation. Resolve once
with `resolveProfileTimings({ groupByPhase: true, requireComplete: true })` for
phase-to-kernel millisecond totals; unscoped passes are `unattributed`. Omitting
`groupByPhase` preserves the existing per-kernel aggregate.

Timestamp profiling splits compute passes and reads query buffers. Keep these
instrumented diagnostics separate from ordinary complete-request latency and
throughput samples. Recorder stats expose the requested timing class, timestamp
availability and timestamped/untimestamped pass counts, including after cleanup.
Strict resolution rejects unavailable timestamps or incomplete pass coverage;
partial observations cannot establish a complete phase cost. Changing observation
phase does not add passes, submits or waits to an ordinary recorder.

Generation profiling resolves each recorded prefill/decode segment with complete
coverage required. Unavailable timestamps or exhausted queries fail the diagnostic
request before a partial sum can enter the phase GPU totals. This opt-in failure
does not affect ordinary requests. GPU pass totals exclude host orchestration,
copies and other work outside the recorder; they are not complete-request latency.
