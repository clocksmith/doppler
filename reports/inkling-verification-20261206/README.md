# Inkling 2 Mini draft verification and prefill capacity

Lookup saved 37.9% on a 1,000-token prompt that repeated a paragraph, and proposed zero drafts on a counting sequence of the same length. On an independent ten-case holdout it matched ordinary decoding on every output but missed its preregistered speed criterion. Keep ordinary decode as the default.

## Physical correctness

The run used the full `inkling-2-mini-text-bf16-af32` checkpoint at manifest SHA-256 `ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17`, the AMD Radeon 8060S and Doppler revision `f7530106b09f81ce9184655f6deb93aeb4e0fdc8`. The process allocation cap was 24 GiB. Host guards reserved 12 GiB of free GTT and 32 GiB of available RAM. The external watchdog checked the public provider, and its DRM counters identified overlapping requests.

A five-row target pass began at position 1022, accepted two drafts, rejected the third and crossed the 1,024-row sliding window. Both rollback modes replayed the carried token and two accepted drafts. They produced the same SHA-256 over 205,193,216 bytes of committed KV and convolution state and the same four following ordinary tokens. On both prompts, natural lookup with limits of one, two and four drafts emitted the same 32 token IDs as the ordinary full-rollback control. The CPU fixture also rejected deliberately damaged ring or convolution recovery. The physical qualification covers these inputs.

### Partial acceptance across the ring boundary

The [four-row device fixture](supplemental/verify-acceptance-0-64.jsonl) ran on revision `b10f7a878`. Three proposed tokens plus one carried input at position 1022 wrote physical rows 1022, 1023, 0 and 1. Each rollback mode accepted zero, one and two drafts in separate cases. All six cases matched the ordinary continuation token IDs and preserved the older ring rows checked by the fixture. The full and delta modes produced identical committed state and logits at each acceptance count.

Against an ordinary one-input-at-a-time reference, committed state was byte-identical with zero accepted drafts. With one or two accepted drafts, 100 buffer digests differed after multi-row computation. The largest absolute logit difference over tested rows was 0.001518. The delta path reused the ring journal and four convolution shadow buffers as it returned to single-row decoding. Ordered decode bind-group reuse was off in the production configuration. Peak tracked device usage was 21,811,424,720 bytes. After model unload and pool settlement, 1,857 cached uniform buffers held 47,040 bytes.

The [journal test](../../tests/inference/kv-cache-direct-write.test.js) covers three write APIs on both ring and contiguous slots, including an out-of-range logical position mapping to a valid physical row. The [lookup regression](../../tests/inference/fixed-loop-speculative-recovery.test.js) exercises the public generator when the only matching sequence is older than its 1,024-token ring. Limiting lookup to that ring causes this test to fail.

## End-to-end natural lookup

Each of three fresh processes ran every arm once for warmup and once for measurement. Arm and prompt order varied by process. The 13-token prompt asked for a note about the weather. The 1,000-token prompt consisted of a deterministic number sequence. Each generated 32 tokens under greedy decoding with EOS suppressed. The short response first copied all 13 input tokens verbatim after a paragraph break, then began a sample answer. Its 30 generated trigrams were all distinct. The measured acceptance therefore benefits from prompt copying. Three fresh processes repeated the same input and output. All measured timing requests had zero observed provider GPU overlap.

Decode wall time begins at the first emitted token and ends after generation returns. It includes lookup, verification, readout, rollback, replay, fallback decode and delivery. The output-token denominator is 31 because prefill produced the first token. The accepted-draft denominator includes only draft tokens confirmed by the target. Request savings use paired total wall time, including prefill.

| Context | Draft limit | Request ms | Request ms / emitted token | Decode ms / output token | Accepted / proposed | Decode ms / accepted draft | Paired request saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 | ordinary | 4,641 | 145.0 | 136.0 | — | — | — |
| 13 | 1 | 4,420 | 138.1 | 128.6 | 18 / 18 | 652 | 6.8% |
| 13 | 2 | 4,136 | 129.2 | 115.5 | 24 / 24 | 444 | 14.2% |
| 13 | 4 | 3,863 | 120.7 | 110.7 | 27 / 36 | 389 | 16.3% |
| 1,000 | ordinary | 28,661 | 895.6 | 255.6 | — | — | — |
| 1,000 | 1 | 28,503 | 890.7 | 257.9 | 0 / 0 | undefined | inconclusive |
| 1,000 | 2 | 28,636 | 894.9 | 262.2 | 0 / 0 | undefined | inconclusive |
| 1,000 | 4 | 28,856 | 901.8 | 260.2 | 0 / 0 | undefined | inconclusive |

### Repeated-paragraph lookup

We repeated the same river-lock paragraph to 900 tokens (the archived rollback-audit prompt) and 1,000 tokens, then scored 96 greedy output tokens. These prompts share their first 900 input tokens. Each of three fresh processes warmed and measured every arm. The table uses medians of matched requests, includes prefill and all decode work, and aggregates proposed and accepted drafts across measured runs.

| Prompt tokens | Draft limit | Ordinary ms / emitted | Lookup ms / emitted | Decode ms / accepted draft | Accepted / proposed | Paired request saving |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 900 | 1 | 439.8 | 356.3 | 331.1 | 141 / 141 | 19.2% |
| 900 | 2 | 439.8 | 307.4 | 173.8 | 189 / 189 | 30.1% |
| 900 | 4 | 439.8 | 265.5 | 90.6 | 228 / 228 | 39.6% |
| 1000 | 1 | 470.6 | 380.9 | 339.8 | 141 / 141 | 19.1% |
| 1000 | 2 | 470.6 | 331.2 | 177.7 | 189 / 189 | 29.6% |
| 1000 | 4 | 470.6 | 291.3 | 95.7 | 228 / 228 | 37.9% |

All 18 measured pairs produced identical token IDs with zero observed provider overlap. In the 1,000-token width-four arm, 42 verification passes began at or beyond position 1,024. The farthest matched source was 70 tokens back. The physical measurements demonstrate how the prompt changes acceptance. The older-than-window retrieval case is covered by the separate regression fixture. [Round 1](repeated-paragraph/boat-lookup-0-64.jsonl) · [Round 2](repeated-paragraph/boat-lookup-1-64.jsonl) · [Round 3](repeated-paragraph/boat-lookup-2-64.jsonl)

## Independently scored holdout

A separate author sealed ten new cases and an answer key before evaluation. Two cases each covered recall, multi-hop lookup, math, runnable code and long-context retrieval. The author created the cases without inspecting development cases. Overlap with model pretraining was not measured. A separate reviewer froze the scorer and [decision rule](independent-holdout/scoring-rules.md) before opening the case file. The three raw receipt hashes were fixed before the reviewer opened the key. The engine was pinned at `c212a1b13`, with native Inkling chat formatting, normal EOS, a 128-token output limit and a 180-second request limit. The two long-context cases contained 1,054 and 1,145 actual model input tokens including formatting.

| Paired round | Ordinary seconds / correct answer | Lookup4 seconds / correct answer | Lookup4 faster |
| --- | ---: | ---: | --- |
| [1](independent-holdout/holdout-0-64.jsonl) | 16.5530 | 16.2261 | Yes |
| [2](independent-holdout/holdout-1-64.jsonl) | 16.3944 | 16.4070 | No |
| [3](independent-holdout/holdout-2-64.jsonl) | 16.4942 | 16.2669 | Yes |

All 60 requests completed, with zero detected provider overlap. Every pair matched in token IDs, text and correctness. Both arms got the same seven of ten cases right in each round and missed both math cases and one code case. Lookup accepted 19 of 28 proposed drafts per round. Pooling all requests gives 16.4806 seconds per correct answer for ordinary decode and 16.3000 for lookup4. The small pooled difference did not clear the frozen requirement of a lower cost in all three rounds. Cold model loads took 55.97–56.41 seconds and were shared by the two arms within each round. [Independent score](independent-holdout/score.json)

## Cost of an actual check pass

Controlled proposals guarantee each width runs at each context. Each pair starts from the same checkpoint and either accepts every draft or rejects the first one. The table gives median verification wall time in milliseconds across three processes, including scoring, readout and any rollback and replay. Controlled proposals come from the ordinary continuation or its deliberately corrupted first token. They serve only to measure the pass cost. The natural lookup table measures drafting and acceptance in use.

| Drafts | Target logit rows including carried input | Short, all accepted | Short, first rejected | 1,000, all accepted | 1,000, first rejected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 216 | 372 | 321 | 571 |
| 2 | 3 | 237 | 373 | 339 | 586 |
| 4 | 5 | 264 | 414 | 369 | 630 |

With four drafts, the five target rows contain 4,001,160 bytes of FP32 logits over a vocabulary of 200,058 tokens. Reading, selecting and delivering target output is part of these costs.

## Ordinary decode at long context

Three fresh [decode profiles](supplemental/decode-profile-0-64.jsonl) measured all 31 post-prefill steps on each request, first taking the median within each measured request and then the median across processes. All measured requests had zero observed provider GPU overlap. Step wall time grew by 116.1 ms at long context. Waiting for the recorded GPU work after submission accounted for 115.1 ms of that increase.

| Per-step median, ms | 13-token prompt | 1,000-token counting prompt |
| --- | ---: | ---: |
| Step wall | 128.3 | 244.4 |
| Record commands | 53.9 | 55.4 |
| Submit and wait | 67.5 | 182.6 |
| Logits host phase | 0.88 | 0.90 |
| Readback wait | 4.46 | 4.48 |
| Orchestration | 0.15 | 0.16 |

Each recorder needed 5,402 queries for complete per-dispatch timing. The device limit was 4,096. These receipts attribute the delay to the host wait phase. They cannot select a specific kernel within that submission. [Second repeat](supplemental/decode-profile-1-64.jsonl) · [Third repeat](supplemental/decode-profile-2-64.jsonl)

### Individual GPU dispatches

A [bounded hardware profile](kernel-profile/recorded-and-raw.jsonl) at revision `4e2d9328c` preserved the ordinary tokens, sampled-position logits and submitted dispatch sequence of its matched control. The first 64-token chunk submitted 2,750 dispatches. Of the 23 timed, individual MXFP8 and NVFP4 expert matrix multiplies took 14.68 and 10.03 ms. The last 40-token chunk submitted 2,753 dispatches. Of the 26 timed, an FP16-weight matrix multiply near the output took 20.45 ms and the two expert matrix multiplies took 9.24 and 6.03 ms.

At three ordinary decode positions the same attention pipeline took 0.066 ms per sampled dispatch on the short request and 2.42–2.49 ms near 1,000 tokens. This is a concrete candidate for the increase in GPU wait time. Only 32 of 2,705 dispatches were timed at each selected decode position, so these samples do not give a whole-model percentage. The [earlier profile](kernel-profile/recorder-only.jsonl) measured the decode path but sampled zero raw dispatches in the two long prefill chunks.

## Prefill chunk size

Each width ran in three fresh processes on the same 1,000 tokens. The actual slot writes tiled the prompt at the requested width. Times below are medians from measured requests after warmup. Peak device bytes include model loading, prefill, snapshots and teardown within each process.

| Chunk tokens | Actual chunks | Full API wall, s | Prefill tokens/s | Peak, GiB | Live after teardown, bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 20.32 | 49.2 | 20.28 | 15,232 |
| 128 | 8 | 18.55 | 54.0 | 20.42 | 13,440 |
| 256 | 4 | 17.91 | 55.9 | 20.68 | 12,544 |

All three widths returned greedy token 11. Each width reproduced its own final-logit digest on every repeat. Both larger widths failed the preregistered full-logit parity check against 64 in all three pairs. Their elapsed times are descriptive. A speedup claim that requires identical logits fails this test. The results establish headroom and latency for this prompt, checkpoint, device cap and concurrency.

### Common one-token reference

A separate qualification at revision `8fe6839d8` used the full-checkpoint F16-KV output threshold from the [onboarding guide](../../docs/developer-guides/inkling-2-mini-onboarding.md). Before running it we fixed two requirements. All 96 free greedy token IDs must match a width-one reference, and every corresponding same-history vocabulary logit must have absolute error at most 0.1. The [reference](sequential-reference/chunk-oracle-0-1-numbers1000.jsonl) performed exactly 1,000 single-input prefill steps in 168.92 seconds. Each candidate ran in a different clean process under the same allocation cap. There was no observed provider overlap.

| Prefill width | Matching greedy tokens | Largest absolute logit difference | Values outside tolerance out of 19,205,568 | Qualification |
| ---: | ---: | ---: | ---: | --- |
| [64](sequential-reference/chunk-parity-0-64-numbers1000.jsonl) | 96 / 96 | 5.5682 | 13,708,715 | Failed |
| [128](sequential-reference/chunk-parity-0-128-numbers1000.jsonl) | 96 / 96 | 5.8632 | 14,350,391 | Failed |
| [256](sequential-reference/chunk-parity-0-256-numbers1000.jsonl) | 96 / 96 | 8.5161 | 14,210,260 | Failed |

Even the established width of 64 exceeds the numerical tolerance. For this counting sequence the discrepancy changes logits while preserving the measured continuation. The original timing table stands as a measurement of speed and memory. These results give no output-equivalence basis for changing the default. Each receipt identifies its full 76,822,272-byte float32 trace by SHA-256 and contains the per-row comparisons or the oracle input/output IDs.

## Memory after generation

Each timing process peaked at 21,222,362,448 allocated device-buffer bytes (19.77 GiB), including model load. After unloading the model, clearing the pool and waiting for deferred destruction, each process still accounted for 76,464 live bytes. These three receipts recorded surviving bytes at settlement. They omitted the live buffer count and labels. A [fresh instrumented repeat](supplemental/verify-timing-0-64.jsonl) reproduced both byte counts and identified 2,849 live cached-uniform buffers out of 267,878 lifetime allocations, with zero rejected allocations.

## Headed browser hardware smoke

Chrome 146.0.7680.177 on X11 loaded the secure test page with stock graphics settings and returned no WebGPU adapter. With explicit Vulkan, ANGLE Vulkan and experimental WebGPU flags, the same sandboxed browser obtained a nonfallback AMD RDNA 3 adapter and read back all four expected integers, `[11, 14, 17, 20]`. Two earlier browser-control probes stopped before reaching the page. The [browser receipt](browser/hardware.json) records all four outcomes and the exact flags. This qualifies adapter access and a small compute dispatch on that launch; full-model browser parity remains open.

## Execution receipt

A [physical request](execution/execution-receipt-0-64.jsonl) at revision `c5c862da2` ran the frozen 13-token input through prefill and one ordinary decode step. It emitted token IDs 68014 and 3711. The verifier checked the resolved configuration, shader code and entry points, 5,410 dispatched operations across 16 submissions, 173 buffer copies and 96 KV slot writes. It bound 197 of 198 executed scripts to verified source bytes. For Node’s internal `primordials` script, V8 supplied live function locations but no whole-script source hash. The full bundled script is retained as reference only. The [first capture](diagnostics/inspector-source-unavailable.jsonl) failed closed on this distinction.

The full content-addressed bundle is retained beside the raw receipt under `~/.local/share/deco/inkling-research/verification-execution-final-20261206/` on the audit workstation. The research copy is under `receipts/verification-execution-final-20261206/` in the same research folder. Independent offline verification on the workstation produced the same counts and root hash. The trace covers application execution through WebGPU submission. It cannot attest driver or firmware execution.

```sh
node tools/verify-inkling-execution-receipt.js \
  "$HOME/.local/share/deco/inkling-research/verification-execution-final-20261206/execution-receipt-0-64.jsonl" \
  4276f9ae500d2c801d70c3ffb3365e34822db94d3e866f16a17fa6b7e787e417
```

## Reproduction

From the repository root, this command prints the complete summary. It exits with status 1 for the two full-logit parity failures described above.

```sh
node tools/summarize-inkling-verification.js reports/inkling-verification-20261206/*.jsonl
```


## Earlier diagnostic runs

The [eligibility check](diagnostics/early-moe-eligibility.jsonl) stopped because the lookup guard excluded this fixed-loop MoE checkpoint. The [first profiler run](diagnostics/prefill-query-capacity.jsonl) stopped because timestamping every prefill operation exhausted the query set. Both runs produced errors and were excluded from timing.
