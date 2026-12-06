# Inkling 2 Mini fixed-loop rollback: full checkpoint, 2026-12-06

Development evaluation of `runtime.inference.session.decodeLoop.rollback` (`full` vs `delta`) on the
full Inkling 2 Mini checkpoint (`inkling-2-mini-text-bf16-af32`, manifest SHA-256
`ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17`), Doppler `92c94bbd1`, clean tree.

Hardware: AMD Radeon 8060S (RDNA 3, Strix Halo, unified memory), RADV Mesa 26.0.3, Node v22.22.1 with
the `webgpu` provider. Shared host, public provider live: another process serving the same model ran
beside these runs. Its GPU engine time was sampled around every timed request; it used none during any
of them, so no pair was excluded.

Both runs: `--device-budget-gib 24 --prefill-chunk 64 --guard-gtt-gib 12 --guard-ram-gib 32`, under an
external watchdog. The device peak never rose above the 21.2 GB load.

## Parity (`parity-20261206T012527Z.jsonl`): pass

- A 1,000-token synthetic prompt, then 64 greedy tokens whose decode crosses the 1,024-row sliding ring.
- Per mode: `prefillKVOnly` ran the same 64-token chunks as `generate()`. It failed in the second
  chunk, then (resumed there) in the last, and each time the sequence returned to that chunk's start,
  unpoisoned. Resuming completed the prompt.
- Decode steps failed after a slot write at positions 1000, 1022, 1023, 1024 (ring row 0) and 1062,
  and were retried. Each of the 63 teacher-forced steps predicted the control's next token.
- `generate()` in each mode produced the control's 64 tokens (SHA-256 `4b94e83e…`).

## Timing (`timing-20261206T012948Z.jsonl`): delta faster in 6 of 6 pairs

256 greedy tokens per request (EOS suppressed, repetition penalty 1.1), two warmups, then six
alternating full/delta pairs. Each pair produced identical tokens.

| Median of 6 pairs | full | delta | change |
| --- | --- | --- | --- |
| Completed request | 40,223 ms | 39,454 ms | −1.9% |
| Decode token interval (p50) | 144.5 ms | 141.5 ms | −2.1% |
| Time to first token | 320.5 ms | 313.8 ms | −2.1% |
| Rollback copy per step | 171.6 MB | 4.0 MB | −97.7% |

`snapshotHostMs` is host time spent setting up rollback state. Full mode includes its GPU waits; delta
stops at submission, so it is not a GPU copy-time comparison and is not part of the verdict.

Reproduce (the tool refuses a dirty tree or a different manifest):

```
node tools/bench-inkling-rollback.js parity <model-directory> ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17 <new-receipt.jsonl> \
  --device-budget-gib 24 --prefill-chunk 64 --guard-gtt-gib 12 --guard-ram-gib 32 [--watch-gpu-pid <pid>]
node tools/bench-inkling-rollback.js timing  <model-directory> ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17 <new-receipt.jsonl> \
  --device-budget-gib 24 --prefill-chunk 64 --guard-gtt-gib 12 --guard-ram-gib 32 [--watch-gpu-pid <pid>]
```
