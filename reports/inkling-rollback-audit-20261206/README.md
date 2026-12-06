# Inkling 2 Mini rollback audit across fresh processes, 2026-12-06

Follow-up to [the first timing run](../inkling-rollback-20261206/README.md), which timed one
workload (5-token prompt, 256 tokens) in one process. This audit asks whether delta's saving
over full holds in ordinary use. Development evaluation; shared host, public provider live.

- Doppler `4f3dffc60`, clean tree; full checkpoint `inkling-2-mini-text-bf16-af32`, manifest
  SHA-256 `ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17`.
- AMD Radeon 8060S (RDNA 3, Strix Halo), RADV Mesa 26.0.3, Node v22.22.1 with `webgpu`.
- `--device-budget-gib 24 --prefill-chunk 64`, host memory guards, external watchdog. Another process
  serving the same model ran beside every run; it used no GPU time during any measured request.
- Six processes, each one rollback mode after a fresh load: three full/delta pairs, run in the
  order full-delta, delta-full, full-delta. Each process ran three workloads, once cold and twice
  warm, and rotated which workload came first after load.
- Every pair produced identical output tokens (greedy, EOS suppressed). No pair was excluded and
  no process failed.

A `win` needs at least three pairs, delta faster in all of them, a median saving of at least 1%,
and more than full mode's own spread between repeats; otherwise `inconclusive`.

| Workload (prompt → output tokens) | Phase | Pairs | Delta faster | Median completed-request saving (range) | Verdict |
| --- | --- | --- | --- | --- | --- |
| Short interactive (13 → 64) | warm | 6 | 6 | 2.05% (0.26 to 3.28%) | win |
| | first of workload | 3 | 3 | 1.75% (1.41 to 3.39%) | win |
| Long prefill (900 → 16) | warm | 6 | 2 | −0.16% (−0.92 to 1.02%) | inconclusive |
| | first of workload | 3 | 2 | 0.56% (0.00 to 0.65%) | inconclusive |
| Window crossing (1,000 → 96, crosses 1,024) | warm | 6 | 5 | 0.44% (−0.23 to 0.70%) | inconclusive |
| | first of workload | 3 | 2 | 0.27% (−0.12 to 1.26%) | inconclusive |

First request after load is one pair per workload (3.39%, 0.65%, 1.26%): too few to judge.

Medians of warm requests, full → delta:

| Workload | Decode interval (p50) | Time to first token | Rollback copy per request |
| --- | --- | --- | --- |
| Short interactive | 133.4 → 131.1 ms | 442 → 445 ms | 11.0 GB → 0.26 GB |
| Long prefill | 233.6 → 232.3 ms | 18.50 → 18.48 s | 5.1 GB → 0.26 GB |
| Window crossing | 248.7 → 246.4 ms | 20.65 → 20.52 s | 19.0 GB → 0.61 GB |

Model load: 56.2 s full, 55.9 s delta (−0.4%; load does not involve rollback, so this is the
run-to-run noise floor). Memory: the device peak was the 21.2 GB load in every process; after
the workloads delta held 14.3 MB more live memory (its journal and convolution shadows), and the
lowest free GTT seen was about 100 MB lower than in full mode.

## Reading

Delta removes about 1.3 to 2.3 ms from each decode step at any context length, and nothing
measurable from prefill. That is about 2% of a short-context request that is mostly decode, and
within noise once prefill or long-context attention dominates. The first run's 1.9% holds for
short, decode-heavy requests and should not be quoted more broadly. Delta stays the default for
its correctness record and its much smaller copies, not for a general speed gain.

Decode at a 1,000-token context took about 100 ms more per token than at a 13-token context,
and a 900-token prefill took 18.5 s at 64-token chunks. Both are much larger than anything
rollback can change and are the next places to look.

Reproduce: `node tools/summarize-inkling-rollback-audit.js reports/inkling-rollback-audit-20261206/audit-*.jsonl`
re-derives `summary.json`. Each receipt came from

```
node tools/bench-inkling-rollback.js audit <model-directory> ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17 <new-receipt.jsonl> \
  --rollback <full|delta> --run-index <0|1|2> --device-budget-gib 24 --prefill-chunk 64 --guard-gtt-gib 12 --guard-ram-gib 32 [--watch-gpu-pid <pid>]
```
