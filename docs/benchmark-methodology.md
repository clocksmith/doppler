# Benchmark Methodology

Canonical policy for benchmark fairness and claim publication.

## Claim requirements

Every claim must include:
- workload id
- engine/version
- cache/load mode
- command used
- artifact path(s)

## Canonical timing contract

Required metrics:
- `modelLoadMs`
- `firstTokenMs`
- `firstResponseMs`
- `prefillMs`
- `decodeMs`
- `totalRunMs`
- `decodeTokensPerSec`
- `prefillTokensPerSec`
- `decodeMsPerTokenP50`
- `decodeMsPerTokenP95`
- `decodeMsPerTokenP99`

Backing implementation and scope distinction:
- Canonical benchmark summary assembly lives in `src/tooling/browser-harness/benchmark-execution.js`, request-boundary timing in `src/tooling/browser-harness/request-timing.js`, decode bottleneck diagnostics in `src/tooling/browser-harness/timing-diagnostics.js`, and shared rate/percentile helpers in `src/debug/stats.js` (`computeRatePerSecond`, `computeSampleStats`).
- `result.metrics.decodeMsPerTokenP50/P95/P99` and `result.metrics.decodeTokensPerSec` summarize internal decode-loop run-level averages across timed runs (`stats.decodeTimeMs / decodeTokens`).
- `result.timing.decodeMsPerTokenP50/P95/P99` and `result.timing.decodeTokensPerSec` summarize request-level inter-token latencies (`tokenTimestamps[i] - tokenTimestamps[i - 1]`) and call-through-completion decode duration (`durationMs - firstTokenMs`). Compare those scopes separately rather than treating them as interchangeable.

Compare-artifact note:
- Cross-engine compare artifacts use apples-to-apples prompt metrics only:
  `firstTokenMs` and `promptTokensPerSecToFirstToken`.
- Raw engine payloads may still include `prefillMs` and `prefillTokensPerSec`, but those stay engine-local unless the semantics are proven identical.
- Capability matrices and release-matrix compare summaries must be updated when the compare metric contract changes.

## Decode diagnostic intervals

`decodeBottleneck.schemaVersion: 2` reports observed aggregate intervals, not a
critical-path decomposition. Its compatibility field `dominant` identifies the
largest observed interval; `bottleneckClass` is null and `attribution.status` is
`unresolved`. Host recording can overlap GPU execution from earlier submissions.
Submit and readback waits also overlap, and timestamp coverage can be partial or
perturb the measured path. GPU timestamp intervals can include scheduling and
preemption; they are not isolated active-cycle measurements.

Do not add the reported shares or infer recoverable time from them. The maximum
of aggregate submit/readback waits is a summary proxy, not their measured union.
`submitReadbackSlackMs`, `readbackUnattributedMs` and `residualMs` remain null:
independently aggregated durations lack aligned intervals needed for subtraction.
Version 1 artifacts retain their historical values but cannot support those
causal interpretations. Benchmark and comparison adapters use the same version 2
calculation. Promotion still requires uninstrumented paired complete requests.

## Fair comparison rules

- same model identity and quantization class, or explicit equivalence map
- same prompt/workload settings
- same sampling settings
- same hardware class/browser family for direct claims
- same explicit load-mode contract for the compared lane
- explicit disclosure of any deviation

Product-engine note:
- Best-available product comparisons may compare different artifact formats when
  the artifact formats are the promoted path for each engine.
- The receipt must state the format for each side, for example Doppler
  RDRR/direct-source LiteRT vs Transformers.js ONNX/q4f16.
- Do not describe a product-engine comparison as a format-identical kernel
  comparison.
- If exact greedy output parity is not required for a product-format throughput
  lane, the checked-in compare profile must declare `outputParityPolicy` with
  `requireMatch=false` and `matchMode="decode-valid"`. The artifact remains a
  throughput receipt only; it must not be cited as correctness-parity evidence.
- If one engine has no supported format lane, record that as a capability gap
  and keep the paired speed claim scoped to the best available supported path.

LiteRT/TFLite note:
- Doppler direct-source `.tflite`, `.task`, and `.litertlm` support is an
  experimental capability lane until promoted by a saved compare artifact and
  the support matrix.
- Transformers.js compare lanes currently support `onnx` and `safetensors`.
  LiteRT.js is a separate Google runtime, not a Transformers.js format lane.
- A Doppler LiteRT result can support a product claim only when the artifact
  proves browser execution, prompt parity, non-zero decode tokens, sane output,
  and an explicit disclosure that Transformers.js is using its best available
  ONNX/WebGPU path.

Prompt-target note:
- Shared `prefillTokens` workload targets refer to actual model-input prompt tokens.
- When compare runners synthesize a prompt from `prefillTokens`, they must resolve it with the selected tokenizer first.
- If either engine reports a different prompt-token count than the shared target, or the engines disagree on prompt-token count, the paired section is invalid.

## Claimable compare checklist

Before promoting a benchmark number into README copy, a chart, or any other
claimable artifact:

1. Confirm the active artifact source is the one you intend to measure. Local
   manifests and published HF artifacts can drift; do not assume a local fix is
   reflected in a published compare lane until the compare artifact proves it.
2. Treat correctness as a gate, not a footnote. If compare output carries a
   correctness mismatch, do not promote the number. Fix prompt parity first,
   then decode parity, then performance.
3. Benchmark the real lane, not a debug surrogate. `f32/http` or investigation
   profiles are not performance evidence for a warmed browser/OPFS compare lane.
4. Trace every human-facing claim to one saved JSON artifact and one
   reproducible command.
5. When a chart mixes legacy `warm` fixtures with newer `compute/parity`
   fixtures, make that normalization explicit in the chart contract and lock it
   with a test.

## Parity vs throughput lanes

Keep compare evidence in two explicit buckets:

1. **Parity lane**: fairness-managed and claimable when correctness is clean.
   It may force single-token decode or disable engine-specific speculation when
   that is needed for apples-to-apples semantics. Save it as a committed compare
   fixture before treating it as benchmark truth.
2. **Throughput lane**: tuning evidence for Doppler-favorable decode cadence or
   phase-specific experiments. It is not automatically claimable, even when it
   is faster.

## Near-parity statistical protocol

Use this protocol when a remaining decode difference may be smaller than normal
GPU clock, thermal, browser, or scheduling variation:

1. Interleave engine samples as adjacent pairs. Do not run every Doppler sample
   and then every challenger sample. Alternate which engine runs first when the
   harness supports it, and record the order.
2. Collect at least 20 valid pairs. Use 512 to 1024 decode tokens per sample when
   the model context allows it so fixed overhead and clock drift are a smaller
   fraction of the measurement.
3. Keep the artifact, prompt tokens, sampling tuple, load mode, decode cadence,
   browser, hardware, and power state fixed.
4. Require the configured output-parity gate on every pair. A faster mismatched
   output is not a timing sample for the parity population.
5. Convert each engine's rate to per-token decode time and calculate the paired
   difference for each adjacent pair.
6. Report the median and minimum per-token decode time for each engine, plus the
   paired 95% confidence interval for the mean difference. The minimum is a
   useful least-interrupted lower bound, but it does not replace the paired
   interval or the median.

Interpret a difference as `Doppler ms/token - challenger ms/token`:

- an interval entirely below zero supports a Doppler decode win
- an interval entirely above zero supports a challenger decode win
- an interval crossing zero with an absolute median throughput difference below
  0.5% is parity within measurement noise; stop tuning that lane
- an interval crossing zero with a larger observed difference is inconclusive;
  collect more evidence or isolate an uncontrolled factor

Do not publish a point estimate as a win when this stopping rule says parity or
inconclusive. Keep the raw paired samples and the summary artifact together.
If a statistically supported residual survives, compare encoded dispatch count
and attention phase share before reopening projection math.

## Compare runner contract

- Compare load mode must come from one explicit source:
  `--load-mode`, or `benchmarks/vendors/compare-engines.config.json defaults`.
- Warm and cold defaults are config-owned. Runner code must not infer load mode from `cacheMode`.
- Model-scoped Doppler tuning for compare lanes must be declared explicitly in
  `benchmarks/vendors/compare-engines.config.json`, typically through
  `dopplerRuntimeProfileByDecodeProfile`.
- Model-scoped output-parity policy must be declared in
  `benchmarks/vendors/compare-engines.config.json`. Runner code must not infer a
  relaxed parity rule from model names or prose.
- Compare-managed prompt, sampling, and decode-cadence fields must override any
  model-scoped Doppler runtime profile values so the reported lane contract stays stable.
- Doppler compare artifacts must distinguish request-level cadence from resolved
  execution-plan cadence. `runtimeMirror` records the runtime overlay, while the
  top-level cadence fields and `executionPlan` record what actually executed.
- Canonical Transformers.js compare repo/dtype defaults come from `models/catalog.json` `vendorBenchmark.transformersjs`, not ad hoc runner fallbacks.
- Benchmark-selected model registry lanes must cite their checked-in runtime
  report, compare result, and SVG summary through `models/catalog.json`
  `benchmarkEvidence`.
- Warm `opfs` lanes must fully prime the lazy generation path before the timed pass. A load-only warmup is not a valid warm-load comparison for models that fetch decoder assets on first token.
- Browser-side claim lanes must not depend on live remote asset fetches when a staged local snapshot is required for stability. When the TJS model is staged locally, the compare contract should use `--tjs-local-model-path` so warm comparisons are reproducible.
- A compare lane is claim-valid only when both engines finish under the same resolved contract.
- If one engine fails, the artifact must mark the section as an invalid paired comparison instead of presenting it as a speed result.
- Compare runners must not retry with different semantics inside the same reported lane.

## Operator-mechanism evidence

Operator ablations may compare different dispatch counts when fusion is the
declared treatment. They must preserve the mathematical workload, input bytes,
output coverage, numerical error budget, and all non-treatment axes. Submission
ablations preserve the complete shader graph and change only submission grouping.
Do not require identical dispatch counts for a fusion experiment, and do not
interpret different mathematical work as fusion.

Predeclare shapes, sample counts, hypotheses, meaningful-effect threshold, and
multiple-comparison correction. Alternate adjacent A/B and B/A pairs. Keep all
valid latency observations, including stalls; failures stop qualification rather
than being replaced with new favorable samples. Report empirical tails with
their sample count, not as a tail-latency service guarantee.

Every timed output must pass an independent numerical oracle and complete-write
checks. Negative controls must demonstrate rejection of wrong, missing, and
non-finite output. CPU/GPU references share the input contract, not generated
expected answers. Profiling observations are separate from primary wall-clock
timings. Requested capabilities and actual adapter identity remain distinct.

A controlled fixture proves only that fixture on its recorded environment.
Production promotion still requires the existing model, boundary, neighboring
workload, and vendor comparison gates. Synthetic timings cannot select production
kernels. See [`compute/README.md`](../benchmarks/compute/README.md).

## Tooling references

Registry and runner behavior are canonical in
[../benchmarks/vendors/README.md](../benchmarks/vendors/README.md).
Implementation conventions are in
[style/benchmark-style-guide.md](style/benchmark-style-guide.md).

## Generation request timing (2026-10-17)

The Doppler and Transformers.js comparison uses `timing.scope =
"generation-call-through-completion"`: start immediately before invoking
generation, first token at the token callback, and completion after generation
returns. Tokenization inside generation and post-token cleanup remain included.
Decode throughput counts generated token IDs after the first token, divided by
completion minus first-token time. Inter-token percentiles measure callback
arrival gaps; burst delivery can have zero gaps and long tails. They are not
per-kernel latencies. Doppler's internal phase and GPU counters remain under
`metrics`; `metrics.requestTiming` retains the application timing samples.

Benchmark statistics default to `shared.benchmark.stats.outlierPolicy = "none"`.
Diagnostic IQR summaries are opt-in and rejected by `compare-engines`. Warmup
samples stay excluded; timed stalls stay included. Invalid or missing timing
samples cannot pass the comparison. The shared diagnostic statistics primitive
retains its existing IQR default for non-benchmark callers.

A warm run reuses the loaded engine for its declared warmups and timed requests.
Each request starts with fresh sequence state; this does not measure a reused
prompt/KV prefix. Loading, warm first-token time, internal prefill, and decode
remain separate. Use `--warm-engine-order doppler-first` and
`--warm-engine-order transformersjs-first` on alternating adjacent comparison
sessions. The chosen order is retained in `methodology.warmEngineOrder`. This
controls session order; it does not interleave samples between two resident
engines. Existing cold/compute sections retain their fixed order.

See [the retained harness audit](../reports/warm-fairness-20261017/README.md).
