# Doppler Config

Runtime-facing config contract for inference and command execution.

Implementation internals for the config subsystem live in
[../src/config/GUIDE.md](../src/config/GUIDE.md).

## Canonical ownership

- Conversion vs runtime field ownership:
  [conversion-runtime-contract.md](conversion-runtime-contract.md)
- Command/surface behavior contract:
  [style/command-interface-design-guide.md](style/command-interface-design-guide.md)
- Merge and schema conventions:
  [style/config-style-guide.md](style/config-style-guide.md)

## Runtime config model

`manifest.inference.output.reasoningOutput` is an optional, model-owned output
contract. Absent or `null` preserves ordinary decoding. The explicit
`doppler.reasoning-output/v1` value contains `openingToken` and `closingToken`,
each with an integer `id` and literal `text`. Conversion validates its shape;
opening checks both markers against the actual tokenizer and rejects overlap
with stop tokens. Runtime overrides cannot change this signed model fact.

With this contract, text generation, model handles, Capsule operations and
resident partitions expose final-answer text after the naturally generated
closing marker. Raw token APIs and receipts still retain every generated token.
Resident character allocations count the full raw decoded UTF-16 stream,
including hidden reasoning and special tokens; per-step `metrics.outputUsage`
reports raw and final counts. Stop sequences apply to final text.
Natural EOS before the required boundary or an empty final answer is a typed
`DOPPLER_GENERATION_OUTPUT_INVALID` failure. Token-budget and stop-sequence
exhaustion retain their actual stop reason and a `truncated` output state;
cancellation discards decoder state without manufacturing a malformed-output
failure. Truncation is not a complete answer or task-quality acceptance.
No currently pinned model or standard archive enables this optional contract.

Doppler resolves runtime behavior from explicit runtime inputs composed in order
(each later input overrides the previous):

1. **Runtime profile** — named profile via `request.runtimeProfile` (e.g. `profiles/production`)
2. **Runtime config URL** — remote/local JSON via `request.runtimeConfigUrl`
3. **Explicit runtime override** — inline object via `request.runtimeConfig`

`configChain` is an ordered list of runtime config refs that composes ahead of
the three inputs above on surfaces that support it.

Command metadata is not a runtime-config layer. `command`, `workload`,
`modelId`, and command intent stay in the explicit command/suite request and
must not be injected into `runtime.shared.*` by the runners.

The CLI flags for these inputs (`--config`, `--runtime-profile`,
`--runtime-config`), the rules for combining them, and example commands are in
[cli.md](cli.md).

See `src/tooling/command-runtime-execution.js:applyRuntimeInputs()` for the
merge implementation.

Behavior-changing execution choices must be present in the manifest or explicit
runtime config before execution. No hidden runtime fallbacks or command-owned
runtime rewrites are allowed.

This config boundary is the enforcement layer for Doppler's second main goal:
owning the model artifact and runtime contract. Manifest/config/schema/rule
assets may provide defaults. Run code must not invent behavior from model
names, missing fields, surface identity, or local cache state.

## GPU buffer pool

`runtime.shared.bufferPool.limits.maxIdleBytes` limits the bytes of released
buffers that the pool keeps for reuse. The default, `null`, is half the device's
`maxBufferSize`, but at least 1 GiB and at most 2 GiB. A number is used exactly as
given, and zero keeps nothing. Buffers in use and buffers waiting for the GPU queue
before they are destroyed are not part of this limit.

## Node WebGPU polling throttle

`runtime.shared.tooling.nodeWebGpuPollIntervalMs` (default `null`, otherwise `0` or up to `5` ms) limits how often Dawn's `webgpu` provider checks for finished GPU work in Node. This avoids most long garbage-collection pauses. One CPU core still stays busy during GPU waits.

- Use `0.2` when decoding several tokens per batch. Leave it off for `batchSize: 1`, where the first token can arrive slightly later.
- Set it before the first load. It applies to the whole process until `releaseNodeWebGPU()`.
- `null` means no preference, `0` asks for off. A value that differs from the active one fails with `DOPPLER_CONFIG_INVALID`. So does a positive value in a browser, with a host-supplied `navigator.gpu`, with another provider, or when `setImmediate` is not writable.

## MoE expert preparation

`runtime.loading.expertPreparation.mode` controls when expert banks are materialized:

```json
{ "loading": { "expertPreparation": { "mode": "eager-resident" } } }
```

The schema default, `on-demand`, preserves deferred loading. Its loader timing
receipt reports `expertPreparation.status: "deferred"`; successful opening does
not claim that every expert is resident. `eager-resident` prepares Qwen3.5-style
and Gemma4 packed banks for every assigned decoder layer before the loader emits
`complete` or the text pipeline becomes loaded. Each bank is acquired once,
without selecting or changing any learned experts. Other expert formats reject
this mode before materialization rather than silently degrading to lazy loading.

`loader.getLoadTiming()` records the selected mode, status, assigned layer count,
prepared bank count and `phasesMs.expertPreparation`. Dense models report no expert
preparation. Pipeline construction accepts `contexts.signal`; direct loader calls
accept `LoadOptions.signal`. Resident preparation waits for queued GPU uploads
before readiness. Cancellation waits for the current awaited operation and queued
uploads to settle before cleanup, prevents readiness, and preserves the failed timing
receipt for inspection. It does not promise interruption of submitted GPU work.

Eager preparation moves acquisition into opening; it does not establish faster
compute, sub-second first-token latency, bounded packed-bank eviction or a physical
GPU-memory limit. Those need separate policies and evidence. Loading configuration
does not change model weights, quantization or kernel selection.

### Selected Qwen expert ranges

`profiles/flash-next-routed-qualification` enables
`loading.expertCache.qwen35Routed` instead of the whole-bank pager. It requires
on-demand, immediate `topk-route` execution and untransformed row-major Q4K
expert tensors. Incompatible execution or a storage backend without bounded
range reads fails explicitly. This profile changes loading, not inference
precision or model qualification policy.

`cacheBytes` bounds an LRU cache of individual learned experts. A reusable
logical bank preserves global expert offsets for the existing kernels; its
allocation is additional to the cache. `gpuBudgetBytes` covers this owner's
buffers plus the device buffer pool, leaving `reserveBytes` for activation/KV
growth. It is a process accounting limit, not a system-wide GPU-memory cap.
Eviction waits for submitted GPU work, and cancellation drains owned reads and
cleanup before releasing the operation.

`storageMode: "payload-copy"` is the unchanged default. The opt-in
`"compact-decode"` mode keeps native packed expert slots in per-layer GPU banks
and remaps source expert IDs with WGSL, so resident decode hits need no upload or
working-bank copy. It currently requires `hostCacheBytes: 0`, `evictionPolicy: "lru"`, and explicit
prefill/decode phases. `compactLayerBytes: null` gives each layer an equal byte share of `cacheBytes`,
including its source-ID map; slots also respect device binding limits. A decode
selection that cannot fit its layer's slots fails before dispatch. LFU remains
available with `payload-copy`; combining LFU with compact decode is rejected
rather than silently running LRU.

Three opt-in controls preserve the loading work across prefill and decode.
`sourceReadMode: "plane-serial"` keeps the existing generic read order;
`"expert-parallel"` reads each expert's unchanged planes into disjoint views of
one bounded scratch payload, settling every read before reuse. It requires a
direct range-into reader, compact decode and no host payload cache. A worker
`rangeLease` port owns its own bounded scheduling. `"plane-serial"` retains
per-expert plane ordering. The explicit `"lease-parallel"` mode schedules compact
decode misses as expert-plane tasks through the existing admitted lanes. Even
one missing expert can use multiple lanes; neither worker count nor staging
reservation increases. It requires compact decode, no host payload cache and
owned leases for unchanged single-span planes. Missing ports and unsupported
source layouts fail before allocation. Partial plane chunks remain sequential
within each task, and no expert slot or source map publishes until all its
sibling work settles. Generic `"expert-parallel"` cannot be combined with a lease
port. Prefill scheduling and resident-GPU seeding retain their existing behavior.
The explicit `"expert-lease-batch"` mode acquires all unchanged expert planes in
one owned `rangeLease.readMany` result. It requires that capability and a single
admitted output large enough for the entire expert; no generic fallback is
selected. Up to three single-span planes share the existing aggregate staging
budget. Every plane authenticates before any upload, and the one lease remains
owned until all uploads finish. Prefill scheduling and hot resident reuse remain
unchanged. This reduces worker request/response traffic; it does not remove SHA
verification, GPU upload copies, or establish a speed qualification.

`prefillUploadMode: "direct-bank"` writes authenticated ranges directly at their
original logical expert offsets, avoiding temporary expert GPU buffers and their
subsequent bank copies. The default remains `"expert-copy"`. Direct-bank mode
requires compact decode, no host payload cache, unchanged source planes and a
lease port or direct range-into reader. Worker leases are released after each
synchronous upload copy; a failure drains queued writes before retry.

`prefillCompactAdmission: "selected-frequency-first"` seeds the first successful
prefill selection for a layer into compact GPU slots from its authenticated
working bank. It ranks the supplied selected IDs by observed frequency and then
last occurrence, limited by the declared compact capacity. It never substitutes
experts during execution or changes routing. It requires a positive
`compactPrefillBytes` reservation; the default is `"none"`. Existing resident
layers retain their decode LRU order. `prefillSeedBytes` and
`prefillSeedSubmissions` expose the additional GPU copies. Worker buffers and
retained generic scratch share `stagingBytes`; phase transitions release generic
scratch before the other cache can retain its own. These controls are component
support, not model or performance qualification.

An explicit `compactLayerBytes` object maps every assigned routed layer's original
index to a positive 4-byte-aligned quota (including its source map). Its sum must
not exceed `cacheBytes`; missing assigned layers fail before allocation. This
opt-in policy does not change kernels, packed precision or LRU eviction. Freeze
quotas using separate calibration requests before verification; do not tune on
verification results. Compare equal and explicit quotas at the same total budget,
record actual allocated bytes (slot rounding and binding limits can reduce them),
output correctness, prefill/decode wall times and physical disk reads. The
`compactLayers` statistics report per-layer capacity, hits, misses, evictions,
logical source/upload bytes and source-read/upload-enqueue durations. Logical
reads are not physical disk reads; summed concurrent read durations are not wall
time or GPU upload-completion time. No speed improvement is established by these
counters or by fewer cache misses alone.

Owned worker leases also carry bounded per-job timing metadata in their existing
reply. `sourceTimingJobs` counts successfully measured jobs; `sourceUntimedJobs`
counts successful generic or legacy acquisitions without that capability. A zero
timing sum with no measured jobs does not establish zero acquisition cost.
`sourceJobWallMs`, `sourceJobReadWaitMs`, `sourceJobVerificationMs`,
`sourceJobCopyMs` and `sourceJobRoundTripMs` accumulate into the existing phase
profiles. Read waits include callback scheduling and can overlap hashing; sums
across workers are not a disjoint wall-time breakdown. Round trips cover the
owning lane's post through reply, including worker execution and message
scheduling. `prepareWallMs` remains the elapsed preparation measure.

`compactPrefillBytes: 0` keeps the original phase transition behavior: drain and
retire the outgoing strategy before allocating the incoming one. A positive
aligned reservation opts into persistent compact pools. This reservation is
subtracted from `cacheBytes` before equal slot quotas are assigned (explicit
`compactLayerBytes` must also fit the remainder), not added to the memory budget.
It must hold a full transient working bank plus one payload per concurrent reader.
Prefill uses only that reserved transient space; decode drains and retires those
transient buffers while retaining immutable compact expert slots. Both owners
are released on unload, and failed prefill never authorizes reuse of incomplete
transient payloads. No KV or model-state continuation is implied.

Prefill still uses payload-copy with unchanged token chunking. The zero default
loses cache warmth across phases; fewer copies do not imply fewer source reads.
This is an opt-in mechanism to measure, not a default or cross-device speed claim.

`stagingBytes` bounds source payload plus assembled ranges across
`readConcurrency` readers; backend/driver caches are separate. Prefill deduplicates
actual selections in `routeChunkTokens` chunks and retains already populated
working-bank slots within a layer. Reads/uploads for the next chunk can overlap
previously submitted computation; there is no predicted-expert prefetch. Working
banks retain same-role allocation capacity across packed-format changes when the
current GPU budget still accommodates the actual allocation plus concurrent
reader payloads and the activation/KV reserve. Otherwise oversized banks shrink
to the required extent. Accounting uses allocated capacity; tensor shapes, copy
offsets and typed views always use the current plan. Signature changes preserve
the existing completion fence and invalidate populated slots.

`hostCacheBytes` optionally bounds a separate CPU cache of assembled, unchanged
expert payloads; zero disables it. `hostCacheAdmission: "all"` retains first-use
payloads, while `"repeat-read"` retains an expert only after it needs another
source read. The latter avoids retaining one-use prefill experts. The bound
includes retained payloads and concurrent admission reservations, excludes
backend/driver caches and metadata, and is separate from GPU accounting.
Cancellation discards partial payloads; unload drains readers and clears the
cache. Cache hits still upload the original packed bytes to the GPU.
`hostCacheAdmissionPhase: "all"` preserves phase-independent admission. Set it to
`"decode"` to allow prefill hits while preventing prefill misses from admitting
host entries, evicting retained decode payloads, or seeding repeat-read history.
This composes with either admission policy and requires the actual runtime phase,
including for one-token prefill. Hits still refresh recency. GPU LRU and byte
budgets are unchanged; skipped host admission does not remove transient read or
upload allocations. Phase admission/skip counters distinguish retention changes
from measured throughput improvements.

`profiles/flash-next-node-host-cache-qualification` explicitly requests a 16 GiB
host cache with repeat-read admission and the existing F32-KV profile. It is a
Node investigation profile, not a new default or a model qualification claim.

Node direct-source readers expose an explicit `readInto` capability: the tensor
reader owns its final output and the file reader fills only the supplied byte
view. This avoids an intermediate source allocation and assembly copy for
untransformed expert ranges, including multi-shard spans. Generic sources without
the capability retain read-and-copy behavior, so borrowed source buffers cannot
alias retained host cache payloads. Source verification, exact-length checks,
cancellation, staging budgets, and quantized bytes are unchanged.

With `runtime.shared.debug.profiler.enabled: true`, routed expert statistics also
include `phaseProfiles` for prefill, decode, and unspecified callers. Each bucket
reports preparation wall time, host lookup time, existing queue-fence wait time,
counter deltas (source reads, uploads, hits, evictions, submissions), and observed
GPU/host/staging peaks. Concurrent read and synchronization durations overlap:
these operation sums are **not** an additive wall-time decomposition or GPU
execution timings. No extra fence is inserted. Disabled profiling creates no
phase snapshots or new timing calls; existing counters remain available. Measure
the whole profiler toggle's overhead separately because it also enables existing
runtime profiling outside the cache.

`loader.getRoutedExpertCacheStats()` exposes source/upload bytes, cache and
working-bank hits, evictions, owned GPU bytes and staging high-water marks.
Host hits, misses, admission skips, evictions, retained/reserved bytes and their
combined high-water mark are reported separately.
`ioWaitMs` and `sourceReadWaitMs` sum reader durations, so they are not request
latency. `uploadEnqueueMs` measures CPU enqueue time, not completed transfer.
`initialQueueIdleForWeightsMs` counts only the first proven idle gap per
preparation on this client queue; it is a lower bound, not global GPU idle time.
Physical disk I/O and end-to-end latency require separate host measurements.

With `shared.debug.profiler.enabled` set to `true`, an ordinary generation on
a routed model emits one provider-side `[Perf] Routed prefill` record after
prompt processing succeeds. `inputMs` covers tokenization or input resolution;
`prefillMs` runs from resolved input through final logits, including any prefix
checkpoint and finiteness retry. The record gives prompt, computed and reused
token counts, configured token and route chunk limits, expert preparations,
selection readbacks, cache activity, logical source reads and uploads. These
are differences across that request's prefill, before decoding. An unchanged
cache hit counter is meaningful only for the selected cache policy.
`prepareWallMs`, `routeReadbackWallMs` and `sourceReadWaitMs` can overlap,
particularly when the next selection is already in flight. The separate
`selectionAwaitMs` and `preparationAwaitMs` count time the caller actually
waited at these two sequential points, excluding preparation already hidden
by chunk input copies or selection already hidden by preparation. Readback may wait
for prior GPU work. Do not subtract these sums from prefill to infer kernel time.
For a latency comparison, use identical prompts, model, and cache conditions;
measure first nonempty output at the requester and keep a profiler-off control.

## Multimodal config contract

Multimodal encoder behavior is config-owned, not runtime-inferred.

- `config.vision_config.vision_architecture` is required for image/video-capable models.
- `config.audio_config.audio_architecture` is required for audio-capable models.
- Vision preprocessing fields such as normalization, pixel limits, patch sizing,
  and merge sizing must be present explicitly in config or explicit runtime
  model overrides.
- Runtime does not infer multimodal architecture from `model_type`, mirrored
  top-level manifest fields, or missing tunables.

If a multimodal manifest is missing those fields, the runtime must fail fast and
the converter/config must be fixed instead of patching around the artifact.

## Immediate kernel completion

Kernel registry variants may declare `immediateCompletion: "settled"`. The
immediate executor then awaits GPU completion before returning, retaining its
uniforms through success or rejection. Abort observed during submission is
reported after settlement. `"submitted"` preserves the submission-only return
boundary; legacy variants that omit the field resolve to that value in the
registry schema. Other values, including null, reject during registry creation.
This field participates in immutable registry/execution identity.

Paired numerical variants explicitly settle immediate dispatches to bound
accumulated queued work. Recorded execution retains its recorder-owned
submission and settlement lifecycle. The policy changes neither shader math
nor reference tolerances; changed packages require their own physical
qualification. A single oversized dispatch still requires its own bound.

## Prefill submission bounds

`runtime.inference.session.prefillChunkLayers` (default 4) is the most layers that one
prefill submission holds. With `prefillChunkSubmitMode: "sync"` and a prompt of more
than 64 tokens it can hold fewer: only as many as should take 0.5 s together, going by
the latest time of each kind of layer in this prefill. A kind that has no time yet is
submitted by itself. Bits do not depend on it. Windows resets a GPU that does not yield
for 2 s, and a long prompt on a slow GPU came past that with four layers. A clock that
gives no usable time means one layer. `chunkLayers` of a prefill scheduling policy is
limited in the same way. This makes submissions shorter and bounds neither their time,
since one layer can take longer by itself, nor the memory a prompt needs.

Not covered: async, which does not wait and keeps the caller's number; one layer that
takes too long by itself, since a layer holds the whole prompt or token chunk; the
output head, which runs by itself after the layers; prompts split by
`prefillTokenChunkSize`, whose parts are submitted kernel by kernel without waiting;
decode; fixed-loop models, which submit all layers as one; and layer partitions, which
use `prefillChunkLayers` as given.

In `prefillChunkSubmitMode: "async"`, the runtime-only
`prefillMaxInFlightChunks` limits outstanding chunks, including the chunk being
recorded. The schema default is `2`; a positive safe integer is required.
Before recording beyond this limit, Run waits for the oldest submitted chunk
and its deferred cleanup. A value of `1` waits at every boundary. Profiling and
`"sync"` submission retain their existing per-chunk waits.

This bounds queued intermediate-buffer lifetimes without changing shader math,
token chunking, or model facts. It does not bound one chunk's allocation, resident
weights, the buffer pool, or total device/process memory. Failure and cancellation
still settle submitted work before releasing its resources. The resolved runtime
config records the selected limit; manifests do not own this scheduling field.

## Warm generation at load

`runtime.shared.kernelWarmup.warmGeneration` (`null` by default) is
`{ prompt, maxTokens }`: after a text pipeline loads its weights, it runs one
greedy generation of the raw prompt (no chat template) and then resets sequence
state. The first request then finds the pipelines of the model's own plan
compiled and, with `decodeLoop.wholeTokenProgram`, a built program that its
first decode step verifies before replaying. The time is load time (phase
`warmGeneration`); `pipelineLoadTiming.details.warmGeneration` records the
tokens generated, the stop reason and whether a program is ready. A stop token
before `maxTokens` is reported, not an error; an invalid policy or a failed
generation fails the load.

## Fixed-loop rollback

Every prefill or decode step of a fixed-loop model (Inkling 2) runs as a
sequence transaction: if the step throws or is aborted, its KV rings, full
caches, convolution history and counters return to their state before the step.
`session.decodeLoop.rollback` chooses how that state is saved:

- `"delta"` (default) copies only the rows the step's positions can overwrite,
  plus the convolution history, into buffers the session keeps, with no wait. A
  write outside the declared positions fails before it is recorded.
- `"full"` copies every KV ring and the convolution history into new buffers
  before each step and waits for the copy. It is the reference delta is tested
  against.

Both restore the same bytes (`tests/inference/loop-delta-rollback-physical.test.js`).
On the full Inkling 2 Mini checkpoint both match the same greedy tokens through
injected failures, and delta cuts the per-step copy from 171.6 MB to 4.0 MB
([receipts](../reports/inkling-rollback-20261206/README.md)). On one AMD RDNA 3
host that saved about 2 ms per decode step: about 2% of a short, decode-heavy
request, and within noise for long prefills and 1,000-token contexts
([audit](../reports/inkling-rollback-audit-20261206/README.md)).
The setting is a runtime hint outside execution identity; when it is absent,
Node reads `DOPPLER_LOOP_ROLLBACK=full`. Stats report `loopRollbackMode`,
`loopSnapshotBytes`, `loopSnapshotMs`, `loopRollbackCount` and
`loopRollbackRestoreMs`.

`loopSnapshotMs` accumulates elapsed host time spent capturing rollback state.
Full mode waits for the GPU queue to finish the KV and convolution copies.
Delta mode stops the timer after submitting the row journal and convolution
shadow copies. To compare user-visible latency, use completed request wall time
and inter-token intervals. The [timing receipt](../reports/inkling-rollback-20261206/README.md)
records the same host metric as `snapshotHostMs`.

## Whole-token replay windows

With `session.decodeLoop.wholeTokenProgram: true`, `batchSize > 1` and
`generation.disableMultiTokenDecode: false`, the prepared program can queue
consecutive greedy steps using GPU token feedback. `batchSize` is a ceiling:
ordinary token delivery starts the answer, then the window grows with completed
decode steps, bounded by the configured cap and declared program positions.

This transport requires contiguous whole-model state, no independent convolution
or active finiteness fallback policy, `stopCheckMode: "batch"`,
`readbackMode: "sequential"` and `readbackInterval: 1`. Each step starts its own
readback after submission. Tokens stream in order while later queued steps run;
the arithmetic and declared pipelines remain unchanged.

The window retains a recurrent/convolution checkpoint. EOS, stop sequences,
abort, consumer return and delivery errors drain queued work, then restore and
replay the published prefix when needed. Extra tentative tokens are never
published. Checkpoint, readback and recovery costs belong to request wall time.
Cancellation waits for already queued GPU work; the configured window bounds it.

## Speed settings

These `runtime.inference.session` fields say how fast to run, not what the model is:
`prefillChunkSubmitMode`, `prefillTokenChunkSize`, `prefillChunkWork`, `speculation`, `useWideTileQ4KPrefill`,
`retainQ4KMaterialization`, `skipEmbeddingKVCacheWrites`, `usePreparedDecodeWorkspace`,
`useLinearAttentionRegisterPrefill`.

The caller's value stands. The default `null` (for `speculation`, a null `mode`) means that
nobody chose; then Doppler's rule of the same name in
[execution.rules.json](../src/rules/inference/execution.rules.json) decides, by model and GPU. That is
the same for a load without a configuration, with an empty one, with `setRuntimeConfig()` and
through a command. A model's manifest may name these fields, but they are not followed: a load
logs each one that runs differently. A rule's `basis` says what its value rests on.

`prefillChunkSubmitMode` is `"sync"` for every model and GPU. A caller may choose `"async"`, with care
for long prompts: it records the next prefill chunk while the GPU still computes the one before, so the
temporary buffers of two chunks are alive at once. Without a `prefillTokenChunkSize` a chunk is a few
layers over the whole prompt, so that memory grows with the prompt. Qwen 3.5 0.8B, peak of all GPU
buffers above the loaded model, sync / async, in MiB:

| Prompt tokens | AMD laptop GPU, D3D12 | Apple laptop GPU, Metal |
| --- | --- | --- |
| 232 | 169 / 288 | |
| 796 | 459 / 867 | |
| 1,400 | 769 / 1,484 | |
| 2,000 | 1,077 / 2,097 | 1,096 / 2,117 |
| 3,000 | 2,108 / 4,155 | 1,610 / 3,142 |
| 4,000 | | 2,123 / 4,164 |

Each cell is a process of its own that had read one short prompt before: 32 tokens on the AMD GPU, 80 on the
Apple one. A process that has read longer ones can hold up to about 1 GiB more, because the pool keeps their
buffers. Async takes 1.7 to 2 times as much at every length. Why the AMD figure doubles from 2,000 to 3,000
tokens, and the Apple one does not, is not known.

What async gains on that AMD GPU was measured without controlling Node's garbage collections, so no figure is
given. At 3,000 tokens a request stayed without an answer in 4 of 5 processes, and no error was raised. The
same holds for whoever picks the `throughput` prefill scheduling policy, which submits async, or a named
runtime profile that sets it.

Sync does not make long prompts safe there either. It answered 12 of 12 requests at 3,000 tokens, in 11.6 to
12.4 s. At 4,000 the first request answered in 20.1 s and the second lost the GPU device. These model files
allow 8,192 tokens. The cause is not known. The program waited up to 1.4 s for one chunk at 2,000 tokens, 1.8 to
2.1 s at 3,000 and 3.0 to 3.4 s at 4,000, of which up to about 0.4 s can be Node's garbage collection. Windows by
default resets a GPU that does not yield for 2 s. Those are times of a whole prompt in one piece, measured on
2026-12-27. `prefillChunkWork` now splits it.

`prefillChunkWork` splits a long prompt into token chunks, so that no single layer holds the GPU for long.
In a full-attention layer a token reads every key up to its own, so a chunk reads chunk × (tokens before it +
chunk / 2) keys. That product is the budget, and chunks get shorter along the prompt. The split follows from
the position alone, never from a clock, so one machine splits a prompt alike on every run. No chunk has fewer
than 32 rows unless the whole prompt does, because fewer rows run other kernels, which round differently. Some
models also use kernels that switch at higher row counts or output sizes, so there a chunk and a whole prompt
can still run different shaders.

The rule sets a budget in two places, both for the two Qwen 3.5 0.8B files under Windows. On an AMD `rdna-3`
GPU, where a long prompt lost the GPU device, it is 2,000,000. There 4,000 tokens are read in pieces of 2,000,
828, 635, 505 and 32, and the longest layer takes 0.54 s by calculation instead of 1.8. Prompts of up to 2,000
tokens stay one piece. What a longer one costs against one piece is not known, because one piece is not safe to
run there. Split, both files answered 2,000, 3,000 and 4,000 tokens three times each with equal answers, and the
longest submission took 0.58 s by the GPU's timestamps.

On the AMD laptop the text file's split of 3,000 tokens alone keeps 1,304 MiB idle. Under the limit of 1,024
MiB the same request repeated makes about 0.8 to 0.9 GiB of buffers anew, and its first token comes 4 to 6%
later. That limit is `shared.bufferPool.limits.maxIdleBytes`.

On an Intel `xe-2lpg` GPU it is 4,500,000, because one layer would take 1.8 s near 4,600 tokens there, which is
where the AMD one lost the device. 4,000 tokens are read as 3,000 + 1,000. Both files answered them three times
each with equal answers, and the longest submission took up to 0.91 s measured. Prompts of up to 3,000 tokens
stay one piece. What a longer one costs against one piece is not known; with a budget of 2,000,000 the first
token at 3,000 tokens came about 10 to 18% later, most of it GPU time, for a reason not known.

**Every other GPU still reads a prompt in one piece, and that is not safe everywhere.** Windows by default
resets a GPU that does not yield for 2 s. From layer times measured on shorter prompts, one layer of these files
passes 2 s above about 1,300 tokens on an Intel `gen-12lp` desktop GPU. Nobody has provoked a reset there. A
caller can set a budget:

| Budget | First chunk | Longest layer on `xe-2lpg` | on `gen-12lp` |
| --- | --- | --- | --- |
| 4,500,000 | 3,000 tokens | 0.84 s | 8.5 s |
| 2,000,000 | 2,000 tokens | 0.42 s | 4.0 s |
| 350,000 | 836 tokens | 0.11 s | 0.90 s |

A small budget costs time. On an Apple M6, where nothing needs one, 350,000 brings the first token 4% later at
1,000 tokens, 10% at 2,000 and 18 to 21% at 4,000; when the same split repeats it is 9% at 2,000 and 18% at
4,000. On the Intel laptop it costs more. Without 16-bit floats another attention shader runs, which reads the
keys of the whole chunk for every token, so a layer can take up to twice as long as the table says.

A caller's number wins over the rule; `null` is no choice and takes the rule's. To read every prompt of these
files in one piece, set 1,000,000,000. That turns the protection off: on the AMD GPU above, a prompt of 4,000
tokens lost the device that way.

The table holds up to the 8,192 tokens that both files allow by default (`session.kvcache.maxSeqLen`). Beyond
about 10,900 tokens, the 32 rows that a chunk has at least are more work than 350,000. With 2,000,000 on the
AMD laptop GPU the longest layer is 0.75 s at 65,536 tokens, by calculation.

On an Apple M6 the logits, the K/V cache and the recurrent state of both files kept every bit in 156 splits
of 700 to 8,000 tokens, 132 of them random: of a prompt, of one after a cached prefix and of a kept context.
They also did with subgroups, 16-bit floats or both hidden from the library, which runs other shaders.
With 2,000,000 the first token at 4,000 tokens comes 2 to 6% later, where two runs without a budget differ by
2 to 3%, and prompts that fit the budget take the same time. The peak of all GPU buffers above the loaded
model, a process of its own each, is about the same at 4,000 tokens with and without the split (2,109 and
2,123 MiB); at 8,000 it is 2,174 instead of 3,917. A kept context reads the last prompt token in a pass of
its own. It keeps every bit against the same prompt split at that token, but against a prompt read in one
pass the logits were up to 0.012 apart on the 0.8B files, whose prefill kernels use 16-bit products while
single-token passes use 32-bit products (measured 2026-12-30).

A prompt with an image is still read whole, because its embeddings are placed by their offset in the whole
prompt; so is the text of `prefillWithEmbedding`, which returns a row for every token. A
`prefillTokenChunkSize` or a scheduling policy's `tokenChunkSize` stands instead of the budget. The
bit-for-bit check covers only the two Qwen 3.5 0.8B files on an Apple M6; on other models a chunk and a whole
prompt can run different shaders, so scores can differ slightly and two nearly tied tokens can swap. On the
one other model measured, Qwen 3.5 2B, scores differed by up to 1.6e-3 (one 700-token prompt on Apple Metal,
kept context, 8 random splits) and the top token stayed the same. That is an observation, not a limit.

`prefillTokenChunkSize: null` is no choice either; to read a prompt whole where the rule names
a size, set a number at least as large as the prompt. `speculation: null` switches it off.

`useLinearAttentionRegisterPrefill` keeps the state of a linear-attention layer in registers while
it reads a prompt, instead of going through a buffer for every token. It is on for the two Qwen 3.5
0.8B files where it was measured faster, under Windows on AMD `rdna-3` and Intel `xe-2lpg`, and where a
GPU has subgroups of exactly 32 lanes. On an Intel `gen-12lp` GPU under Linux it is slower. A profile
names the shader that ran in the pipeline's label.

That rule reads the architecture that the adapter reports and `navigator.platform`. Where one of them is
missing or unknown, as a browser may choose, the setting stays at its default. Node has
`navigator.platform` from version 21.2 on.

## Prepared decode workspace

`session.usePreparedDecodeWorkspace` keeps the decode steps' buffers and bind groups for reuse.
It is one of the [speed settings](#speed-settings). Results report what a run did as
`preparedDecodeWorkspace`; a step that cannot reuse the workspace decodes the ordinary way and
is counted there with its reason.

Measured on 2026-12-27 with the two Qwen 3.5 0.8B files:

- Apple M6, Metal, webgpu 0.4.0, `qwen-3-5-0-8b-q4k-ehaf16`: the whole request is 3 to 8% shorter for
  answers of 8 to 256 tokens; decode alone is 7 to 9% faster. The time to the first token does not grow.
- An AMD laptop GPU, D3D12, both files, in Node with a collection forced before each request: decode is 4 to
  6% faster for answers of 16 tokens and 8 to 11% for 64, in every pair. The whole request is 2.5 to 3.6% and
  6.4 to 8.7% shorter. Two runs without the workspace differ by 0.4% at most, the gain is the same with the
  loading order reversed, and the workspace served every step. The first token is not shown to move.

For answers of 256 tokens on that AMD GPU no figure is given. With one file the two loading orders disagree;
with the other the gain is above the noise in both orders, but two runs without the workspace already differ
by 2.3% and the pairs are few.

The rule leaves Gemma 3 270M off. On that AMD GPU it decoded 2.5 to 2.7% faster with the setting for answers
of 16 tokens, where two runs without it do not differ, and nothing is shown for 64 or 256. That is little for
the memory the setting takes.

On Apple GPUs the rule's other file, `qwen-3-5-0-8b-text-q4k-af32`, has only the decode pairs of
commit 954871305 (+8.3%).

Correction, 2026-12-27: the messages of commits 954871305 (+24.6%) and b36bdd3d2 (18%) give larger
decode gains for that AMD GPU. Both figures are withdrawn. Windows had throttled the measuring
process as a background program. With the throttling on, the same source gave +66% and +24% (three
pairs per file); with it off, +5.9% and +6.2% (six pairs per file, 64 tokens each), probably because
the slowed processor lengthened the recording time that the workspace saves. Commit 9a4e07dd2
(Gemma 3 270M, decode in groups) is not affected: with the throttling off the gain is 78% greedy
and 39% sampled (three pairs); its size was measured without controlling Node's garbage collections. The 22% that b36bdd3d2 gives for an Apple M3 has not been repeated.

## Measured decode batching

`src/config/runtime/model-sessions.json` can replace the decode-loop values that
a model was published with, when others were measured to be better. `run` applies
only while the manifest declares exactly the values under `manifest`, so new
values in a republished manifest win. The caller's runtime config always wins.

A group of `batchSize` x `readbackInterval` tokens is computed and delivered
together. An answer that ends inside a group discards the rest of it, so larger
groups make long answers faster and very short ones slower.

Optional `inference.session.decodeLoop.tokensPerSubmit` (positive integer or
`null`; absent or `null` defaults to `batchSize`) controls how many tokens go
into each GPU submission inside a multi-token group. Setting a smaller value
(such as `1` with `batchSize: 4`) submits completed tokens earlier so GPU
execution overlaps host command recording of later tokens in the group, without
changing `batchSize`, `readbackInterval`, or single-token delivery when
`batchSize: 1`.

## Matmul workgroup geometry

Opt-in matmul variants may declare `variantMetadata.workgroupConstants` as
three constant names or `null` axes. A named axis uses the final resolved
pipeline constant; `null` retains that static registry workgroup axis. For
example, `["TILE_SIZE", "TILE_SIZE", null]` derives both tiled dimensions from
the same shader constant. Registry `wgslOverrides` retain precedence over
conflicting caller or kernel-path constants. Changing a registry override
therefore changes both the compiled workgroup and its dispatch calculation.

These variants also declare `workgroupStorageBytesPerInvocation`. Capacity
checks add that dynamic storage to the resolved static `sharedMemory` bytes.
Missing or invalid geometry/storage declarations reject before dispatch.
Current device axis, invocation and workgroup-storage limits are checked even
when the immutable geometry plan is cached. Variants without this metadata
retain their existing specialization behavior.

## Kernel path contract

Kernel paths are explicit execution plans materialized as inline objects from
the manifest execution graph. String registry IDs were removed; runtime config
must not select a kernel path by ID.

Canonical execution identity:
- conversion config `inference.execution`
- stamped manifest `inference.execution`
- execution-v1 compile output `runtime.inference.kernelPath`

Kernel-path resolution precedence is canonical in
[`conversion-runtime-contract.md`](conversion-runtime-contract.md).
This file only relies on that contract:
- `kernelPath` remains the only supported inline kernel-selection override surface
- internal runner-owned per-run context may still apply the highest-precedence
  override after manifest and runtime config resolution

`kernelPath` is the only supported kernel-selection override surface, but it
must be an inline object or `null`. Do not use legacy `kernelPlan` or removed
string registry IDs.

Kernel-path dtype contract:
- inline paths must match the resolved canonical
  `inference.session.compute.defaults.activationDtype`, output dtype, and
  `inference.session.kvcache.kvDtype`; shader identity never selects runtime dtype
- canonical activation declarations are validated and projected through the
  session runtime builder into `inference.compute.activationDtype` for legacy
  execution consumers; legacy-only declarations remain compatible
- contradictory canonical/legacy declarations and explicit runtime overrides
  fail closed, including when the resolved path would otherwise match; the
  projection does not mutate the caller or rewrite dtype to fit a shader

KV-cache length contract:
- `inference.session.kvcache.maxSeqLen` has no code default. A runtime profile
  or override wins; otherwise the manifest session value (stamped from the
  conversion config) applies. The model context (`modelConfig.maxSeqLen`) caps
  the result.
- Published manifests that predate the declaration (Gemma 3/4, TranslateGemma,
  EmbeddingGemma, LFM2, DiffusionGemma) take their value from
  `src/config/runtime/model-sessions.json`, keyed by exact `modelId`, without
  changing manifest bytes. Each entry records the manifest context it was
  computed from and the length the model ran with before the code default was
  removed, `min(4096, contextLength)`; a manifest with a different
  `architecture.maxSeqLen` fails at load instead of taking a stale length. A
  manifest that declares its own value is used instead of the entry.
- When none of these declares it, KV allocation and RoPE setup fail fast with
  an error naming each place; a run never falls back to a hidden length.
  `tests/config/model-kv-declaration-contract.test.js` checks that every tracked
  manifest, catalog entry and quickstart model resolves a length.

## Runtime boundaries

Runtime config may tune execution policy (for example batching, sampling,
intent, diagnostics), but may not rewrite conversion-owned storage facts
(quantization layout, emitted tensor set, shard hashing policy).

If a change requires different storage artifacts, reconvert the model.

Runtime overlays are allowed only for runtime-owned policy. A field that changes
artifact bytes, shard identity, tokenizer identity, quantization layout, or
emitted tensor shape belongs to conversion, catalog migration, or manifest
migration rather than a per-run override.

For investigate/verify text-generation runs, `runtime.shared.tooling.diagnostics="always"`
enables operator-timeline capture without switching the harness mode to
`diagnose`. The automatic policy is intended for compare-like debug lanes: it
emits low-overhead operator records while preserving the resolved execution
plan and batching behavior unless the caller explicitly requests a heavier
diagnostics payload.

## Command/runtime boundary

Harnessed command runs (`verify`, `debug`, `bench`) must preserve explicit
command context:
- `command`
- `workload`
- `modelId` when the workload requires one
- normalized command intent

That context belongs to the command request / suite options, not to the runtime
config merge chain. Workload-specific model ID enforcement lives in
`src/tooling/command-api-family-normalizers.js`.

## RDRR source verification buffers

`loading.shardCache.verificationBufferBytes` defaults to `0`, retaining
incremental source verification. A positive safe integer admits complete source
buffers up to that size for RDRR HTTP range loading through the shared command
harness. Larger shards still verify incrementally. Buffered verifications are
serialized within each storage context; failed checks release the queue and
remain retryable. Complete-byte SHA-256 uses WebCrypto where available, with
the same declared hash algorithm and expected digest.

`loading.shardCache.retainedVerifiedBytes` (default 256 MiB, `0` keeps nothing)
lets an RDRR load by URL, or from a copy saved with `cache: 'opfs'`, serve its
range reads from shards it has already read and checked, instead of reading
them again. A saved shard is checked when it is first read, not before the load. Shards are dropped
once fully read, and all of them when the load ends or fails.

The internal `createArtifactStorageContext` and
`createHttpArtifactStorageContext` constructors accept the same
`verificationBufferBytes` option explicitly. Direct-source containers reject a
positive budget because their large-file verification remains incremental. This is loading policy,
not a manifest inference field, precision change, or permission to skip checks.
The budget bounds the verifier's source buffer; native crypto may copy its
input. Full-shard consumers already require a full buffer and verify that exact
returned buffer regardless of this optional range-verification budget.

## Change checklist

When adding new runtime-visible behavior:

1. update schema/validation (`src/config/schema/*`)
2. update merge/loader wiring
3. update rule assets or registry data when selection behavior changes
4. add regression coverage under `tests/config` and/or integration tests
5. update this file and the relevant style guide section

## Related

- [conversion-runtime-contract.md](conversion-runtime-contract.md)
- [rdrr-format.md](rdrr-format.md)
- [operations.md](operations.md)
- [testing-runbook.md](testing-runbook.md)

### Hashed n-gram table storage

`inference.ngramEmbedding.tableDtype` declares retained `bf16` or `q4_0` rows.
Q4_0 uses 32 values per 18-byte block; `headDim` must be divisible by 32.
For example, a 160-value row occupies 90 bytes, not 320. Row caches and bounded
range reads account for stored bytes. Tensor dtype, shape and physical byte
length must agree with the declared storage format before binding. The source
converter may supply `ngram_table_dtype` independently of the model's other
weight precisions. This does not qualify a mixed-precision model end to end.

### Measured two-device partition proposals

`dopplerx/partitions` exports `proposeHardwarePartitionPlan(manifest, request)`.
It proposes geometry before opening a session; it does not change an active
allocation, rank existing routes, or qualify a device/model combination.

Supply exactly two ordered hardware profiles for the same manifest digest and
workload identity, fresh source receipts, explicit memory budgets/reserves,
per-layer resident bytes (including retained KV/state), reusable scratch peaks,
and per-layer elapsed time for the entire declared workload. Fixed costs include
embedding/head and runtime reserves on their respective devices. Scratch uses a
maximum only when those allocations are reusable; simultaneous retained scratch
belongs in resident/fixed bytes. Supply transfer time for every interior boundary.
The workload identity must bind prompt/output limits, activation/quantization,
adapters, execution settings and measurement conditions. The helper checks
matching identities and freshness, not the truth or authenticity of receipts.

The bounded linear scan minimizes the supplied additive single-request latency
estimate over feasible contiguous two-device cuts. Ties choose the earliest cut.
It returns the existing canonical v3 plan plus cost/evidence metadata, preserving
manifest hyperconnection geometry. Missing/stale profiles, unsafe aggregates or
infeasible memory fail instead of inventing priors or falling back to half-splits.
This is not a global optimum, throughput model or measured speedup. Before use,
qualify the proposed allocation through the existing admission/output checks;
compare predicted and observed costs. Multi-device optimization, overlapping
execution, cache contention and thermal prediction are outside this helper.

### Explicit partition wire precision

An ordered partition request may explicitly pair `activationDtype: "f16"` and
`activationPrecision: "f16"` with `executionPrecision: "f32"`. This optional,
digest-bound contract keeps model layers in f32 and uses existing GPU casts only
at stage boundaries. It requires `shader-f16`; there is no automatic fallback.
Omitting the field preserves existing plan identities and strict precision matching.

The outgoing GPU guard rejects nonfinite values and magnitudes above 65504 before
returning wire bytes. Incoming half values are checked before each chunk dispatch.
Wire bytes govern transfer limits and token-chunk slicing; f32 execution bytes
still govern intermediate GPU storage and its device budget. This is lossy
transport, not a lossless encoding or a change to model weights. Qualification is
per model, hardware and workload; one exact-answer fixture does not establish
general quality equivalence or a throughput advantage.

### Routed expert GPU eviction policy

`loading.expertCache.qwen35Routed.evictionPolicy` defaults to `"lru"`.
Opt-in `"lfu"` retains causal expert-use counts until unload, evicting the least
frequently used unpinned payload with recency as the tie-breaker. Working-bank
hits count as use. Source tensors, GPU budgets, staging, host admission, fences
and model arithmetic are unchanged. Changing policy requires cache recreation.

History is bounded by declared layers times experts. The indexed resident heap
has no stale-entry growth and updates in O(log resident experts); pinned heads
are temporarily skipped during eviction. Counts do not age, so formerly hot
experts can persist after workload changes. Host eviction remains LRU. Stats
expose the selected policy and history/resident cardinalities.

Qualification: fixed four-task A/B/C/A native Flash, 12 GiB GPU payload cache,
host cache disabled. All 16 alternating-run outputs had identical token IDs.
Source reads fell 150.094 to 122.767 GB with unchanged peak accounted GPU memory
(18.44 GB). Mean sequence wall time fell 10.6%, decode 9.2%; return-to-A decode
fell 11.6% with near-zero physical disk reads. First-use A was about 0.5% slower;
B/C physical reads varied. These are workload-specific results, not an isolated
compute gain or default-policy promotion.

The experimental `profiles/flash-next-gguf-hc-inject-gemv` profile replaces only
`attn_hc_inject` and `mlp_hc_inject` in decode with the registered F32 subgroup
GEMV. It requires subgroups and WGSL `subgroup_id`. The execution patch preserves
prefill, other operations, tensor representations, cache policy and sampling.
Select it explicitly through `request.runtimeProfile`; it is separate from the
seven-role `profiles/flash-next-gguf-control-gemv` experiment. It is not a portable
performance default or evidence of a complete-request win on another model or
backend. An explicit inline kernel path must independently declare the intended
kernel choices; this profile does not rewrite that separate configuration.
