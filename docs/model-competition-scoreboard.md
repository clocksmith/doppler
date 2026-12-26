# Model Competition Scoreboard

Generated from the catalog, support inventory, release matrix, embedding/rerank compare configs, and saved compare receipts.
This is an evidence ledger, not an implementation queue. It records scoped verification, publication metadata, comparable measurements, and missing acceptance. [GOALS.md](../GOALS.md#current-priorities) owns work selection.

Source evidence timestamp: 2026-12-26T11:46:48.620Z

## Current Qwen comparison

**Optimized-baseline measurements pending. No current Qwen speed multiplier is established.**

| Model | Selected Transformers.js baseline | Timing and output parity |
| --- | --- | --- |
| Qwen 3.5 0.8B | `onnx-community/Qwen3.5-0.8B-ONNX-OPT` | Not measured |
| Qwen 3.5 2B | `onnx-community/Qwen3.5-2B-ONNX-OPT` | Not measured |

Baseline corrected on 2026-10-15. Old exports had a slow prefill path; their large ratios are withdrawn from the current comparison. [Audit and sources](../benchmarks/vendors/README.md#qwen-baseline-audit-2026-10-15).

## Recorded evidence summary (includes historical rows)

- Catalog models: 34
- Runtime-verified models: 31
- HF-published models: 22
- Failed models: 2
- Verification-needed models: 1
- Generation compare rows: 15
- Generation compare gap rows: 3
- Embedding compare rows: 2
- Rerank compare rows: 1
- Doppler decode-leading generation rows: 13
- Transformers.js decode-leading generation rows: 2
- Doppler embedding latency-leading rows: 1
- Transformers.js embedding latency-leading rows: 1
- Doppler rerank latency-leading rows: 1
- Transformers.js rerank latency-leading rows: 0
- Evidence-incomplete rows: 39

## Claim Status Rules

- `claim-ready` and `claimable` mean the row has enough committed evidence for that row-level claim.
- `candidate`, `local-comparable`, and `*-missing` rows are useful engineering evidence, but not release claims.
- Missing HF, runtime, compare JSON, or SVG evidence stays visible as a gate instead of being inferred from local state.
- `superseded-baseline` retains measured values but requires a new comparison against the catalog's current comparator before a current-baseline claim.

## Generation Competition Rows

| Model | Surface | Workload | Correctness | Doppler decode | TJS decode | Decode leader | Doppler prompt | TJS prompt | Prompt leader | Bottleneck | Claim | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma-3-270m-it-q4k-ehf16-af32 | browser | p064-d064-t0-k1<br>throughput | exact | 175.82 tok/s | 107.09 tok/s | doppler | 1036.45 tok/s | 840.39 tok/s | doppler | readback map wait | summary-svg-missing | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T202837.json](../benchmarks/vendors/results/compare_20260627T202837.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | browser | p256-d128-t0-k1<br>throughput | exact | 164.23 tok/s | 113.02 tok/s | doppler | 2071.2 tok/s | 1021.49 tok/s | doppler | readback map wait | summary-svg-missing | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T203348.json](../benchmarks/vendors/results/compare_20260627T203348.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | browser | p512-d128-t0-k1<br>throughput | exact | 156.51 tok/s | 96.08 tok/s | doppler | 2426.55 tok/s | 1023.97 tok/s | doppler | readback map wait | candidate | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T200811.json](../benchmarks/vendors/results/compare_20260627T200811.json)<br>[gemma-3-270m-it-q4k-rdrr-browser-p512-d128-t0-k1-strix-halo-20260627T200811.svg](../benchmarks/vendors/results/gemma-3-270m-it-q4k-rdrr-browser-p512-d128-t0-k1-strix-halo-20260627T200811.svg) |
| gemma-3-270m-it-q4k-ehf16-af32 | bun | p064-d064-t0-k1<br>throughput | exact | 115.53 tok/s | 110.44 tok/s | doppler | 968.41 tok/s | 832.52 tok/s | doppler | command recording | summary-svg-missing | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T202736.json](../benchmarks/vendors/results/compare_20260627T202736.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | bun | p256-d128-t0-k1<br>throughput | exact | 108.39 tok/s | 109.93 tok/s | transformersjs | 1969.8 tok/s | 992.25 tok/s | doppler | command recording | summary-svg-missing | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T203220.json](../benchmarks/vendors/results/compare_20260627T203220.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | bun | p512-d128-t0-k1<br>throughput | exact | 105.55 tok/s | 97.66 tok/s | doppler | 2323.66 tok/s | 1003.97 tok/s | doppler | command recording | candidate | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T200603.json](../benchmarks/vendors/results/compare_20260627T200603.json)<br>[gemma-3-270m-it-q4k-rdrr-bun-p512-d128-t0-k1-strix-halo-20260627T200603.svg](../benchmarks/vendors/results/gemma-3-270m-it-q4k-rdrr-bun-p512-d128-t0-k1-strix-halo-20260627T200603.svg) |
| gemma-3-270m-it-q4k-ehf16-af32 | node | p064-d064-t0-k1<br>throughput | exact | 112.49 tok/s | 108.16 tok/s | doppler | 1105.97 tok/s | 831.87 tok/s | doppler | command recording | summary-svg-missing | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T202549.json](../benchmarks/vendors/results/compare_20260627T202549.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | node | p256-d128-t0-k1<br>throughput | exact | 105.99 tok/s | 109.18 tok/s | transformersjs | 2156.26 tok/s | 1008.41 tok/s | doppler | command recording | summary-svg-missing | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T203031.json](../benchmarks/vendors/results/compare_20260627T203031.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | node | p512-d128-t0-k1<br>throughput | exact | 103 tok/s | 97.15 tok/s | doppler | 2453.29 tok/s | 1021.53 tok/s | doppler | command recording | candidate | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T200323.json](../benchmarks/vendors/results/compare_20260627T200323.json)<br>[gemma-3-270m-it-q4k-rdrr-node-p512-d128-t0-k1-strix-halo-20260627T200323.svg](../benchmarks/vendors/results/gemma-3-270m-it-q4k-rdrr-node-p512-d128-t0-k1-strix-halo-20260627T200323.svg) |
| gemma-4-e2b-it-q4k-ehf16-af32-int4ple | browser | p064-d064-t0-k1<br>parity | mismatch | 16.32 tok/s | 9.24 tok/s | doppler | 125.1 tok/s | 299.55 tok/s | transformersjs | decode orchestration | summary-svg-missing | [2026-04-22T18-09-10.471Z.reference.json](../reports/program-bundles/gemma-4-e2b-it-q4k-ehf16-af32-int4ple/2026-04-22T18-09-10.471Z.reference.json)<br>[compare_20260707T170557.json](../benchmarks/vendors/results/compare_20260707T170557.json) |

## Embedding Competition Rows

| Model | Correctness | Doppler median | TJS median | Latency leader | Doppler throughput | TJS throughput | Throughput leader | Load leader | Claim | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| google-embeddinggemma-300m-q4k-ehf16-af32 | semantic-pass | 60.04 ms | 25.42 ms | transformersjs | 16.74 emb/s | 35.13 emb/s | transformersjs | doppler | claimable | [embedding_compare_google-embeddinggemma-300m-q4k-ehf16-af32_20260704T154500.json](../benchmarks/vendors/results/embedding_compare_google-embeddinggemma-300m-q4k-ehf16-af32_20260704T154500.json) |
| qwen-3-embedding-0-6b-q4k-ehf16-af32 | semantic-pass | 29.4 ms | 145.89 ms | doppler | 33.88 emb/s | 6.69 emb/s | doppler | transformersjs | claimable | [embedding_compare_qwen-3-embedding-0-6b-q4k-ehf16-af32_20260710T011455.json](../benchmarks/vendors/results/embedding_compare_qwen-3-embedding-0-6b-q4k-ehf16-af32_20260710T011455.json) |

## Rerank Competition Rows

| Model | Correctness | Doppler median | TJS median | Latency leader | Doppler throughput | TJS throughput | Throughput leader | Load leader | Claim | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen-3-reranker-0-6b-q4k-ehf16-af32 | semantic-pass | 277.6 ms | 469.25 ms | doppler | 3.59 rerank/s | 2.12 rerank/s | doppler | transformersjs | claimable | [rerank_compare_qwen-3-reranker-0-6b-q4k-ehf16-af32_20260710T014450.json](../benchmarks/vendors/results/rerank_compare_qwen-3-reranker-0-6b-q4k-ehf16-af32_20260710T014450.json) |

## Support And Competition Gaps

| Model | Mode | HF | Platforms | Competitor | Claim/gate | Missing | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| amplify-120m-f16-af32 | embedding | clocksmith/rdrr@990de206946a0972cc92e9dbcc9726399d257cac<br>models/amplify-120m-f16-af32 | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [amplify-120m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json](../docs/status/amplify-120m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json) |
| diffusiongemma-26b-a4b-it-q4k-ehf16-af16 | support | missing | browser:missing<br>node:missing<br>bun:missing | transformersjs | verification-needed<br>runtime-verify | runtime-verify<br>hf-publish<br>compare-profile | none |
| esm2-t12-35m-ur50d-f32-af32 | embedding | clocksmith/rdrr@feea324bae6c06c9d129ce39e188a75478ccdbbc<br>models/esm2-t12-35m-ur50d-f32-af32 | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [esm2-t12-35m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json](../docs/status/esm2-t12-35m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json) |
| esmc-300m-f32-af32 | embedding | clocksmith/rdrr@8354795dc544798ca7a4419bf00f844648f4b6f0<br>models/esmc-300m-f32-af32 | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [esmc-300m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json](../docs/status/esmc-300m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json) |
| gemma-3-1b-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@7c3d30e300bcb02cbd68fb0db3eee64fbf738f99<br>models/gemma-3-1b-it-q4k-ehf16-af32 | browser:missing<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/gemma-3-1b-it-ONNX-GQA<br>onnx/q4f16 | candidate<br>compare-result | chromium-webgpu<br>p064-d064-t0-k1<br>p256-d128-t0-k1<br>p512-d128-t0-k1<br>parity<br>throughput<br>chromium-webgpu:p064-d064-t0-k1<br>chromium-webgpu:p256-d128-t0-k1<br>chromium-webgpu:p512-d128-t0-k1 | [2026-06-24T01-23-10.494Z.json](../reports/release-claims/gemma-3-1b-it-q4k-ehf16-af32/2026-06-24T01-23-10.494Z.json) |
| gemma-3-270m-it-f16-af32 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/gemma-3-270m-it-ONNX<br>onnx | compare-missing<br>hf-publish | hf-publish<br>claim-lane<br>compare-result<br>summary-svg | [2026-06-29T22-02-14.821Z.json](../reports/release-claims/gemma-3-270m-it-f16-af32/2026-06-29T22-02-14.821Z.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@a8591b20bce7c22d75becde1315482e76ff85fc9<br>models/gemma-3-270m-it-q4k-ehf16-af32 | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/gemma-3-270m-it-ONNX<br>onnx/q4f16 | summary-svg-missing<br>summary-svg | summary-svg | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T202837.json](../benchmarks/vendors/results/compare_20260627T202837.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@a8591b20bce7c22d75becde1315482e76ff85fc9<br>models/gemma-3-270m-it-q4k-ehf16-af32 | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/gemma-3-270m-it-ONNX<br>onnx/q4f16 | summary-svg-missing<br>summary-svg | summary-svg | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T203348.json](../benchmarks/vendors/results/compare_20260627T203348.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@a8591b20bce7c22d75becde1315482e76ff85fc9<br>models/gemma-3-270m-it-q4k-ehf16-af32 | browser:verified<br>node:verified<br>bun:benchmarked | transformersjs<br>onnx-community/gemma-3-270m-it-ONNX<br>onnx/q4f16 | summary-svg-missing<br>summary-svg | summary-svg | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T202736.json](../benchmarks/vendors/results/compare_20260627T202736.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@a8591b20bce7c22d75becde1315482e76ff85fc9<br>models/gemma-3-270m-it-q4k-ehf16-af32 | browser:verified<br>node:verified<br>bun:benchmarked | transformersjs<br>onnx-community/gemma-3-270m-it-ONNX<br>onnx/q4f16 | summary-svg-missing<br>summary-svg | summary-svg | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T203220.json](../benchmarks/vendors/results/compare_20260627T203220.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@a8591b20bce7c22d75becde1315482e76ff85fc9<br>models/gemma-3-270m-it-q4k-ehf16-af32 | browser:verified<br>node:benchmarked<br>bun:missing | transformersjs<br>onnx-community/gemma-3-270m-it-ONNX<br>onnx/q4f16 | summary-svg-missing<br>summary-svg | summary-svg | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T202549.json](../benchmarks/vendors/results/compare_20260627T202549.json) |
| gemma-3-270m-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@a8591b20bce7c22d75becde1315482e76ff85fc9<br>models/gemma-3-270m-it-q4k-ehf16-af32 | browser:verified<br>node:benchmarked<br>bun:missing | transformersjs<br>onnx-community/gemma-3-270m-it-ONNX<br>onnx/q4f16 | summary-svg-missing<br>summary-svg | summary-svg | [2026-06-24T01-11-24.275Z.json](../reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json)<br>[compare_20260627T203031.json](../benchmarks/vendors/results/compare_20260627T203031.json) |
| gemma-4-12b-it-text-q4k-ehf16-af16 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [2026-06-29T22-14-43.963Z.json](../reports/release-claims/gemma-4-12b-it-text-q4k-ehf16-af16/2026-06-29T22-14-43.963Z.json) |
| gemma-4-12b-it-text-q4k-ehf16-af32 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [2026-06-29T22-13-57.102Z.json](../reports/release-claims/gemma-4-12b-it-text-q4k-ehf16-af32/2026-06-29T22-13-57.102Z.json) |
| gemma-4-12b-it-text-w4a16-ct-ehf16-af16 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [2026-06-29T22-04-29.156Z.json](../reports/release-claims/gemma-4-12b-it-text-w4a16-ct-ehf16-af16/2026-06-29T22-04-29.156Z.json) |
| gemma-4-31b-it-text-q4k-ehf16-af16 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [2026-06-29T22-09-42.445Z.json](../reports/release-claims/gemma-4-31b-it-text-q4k-ehf16-af16/2026-06-29T22-09-42.445Z.json) |
| gemma-4-31b-it-text-q4k-ehf16-af32 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [2026-06-29T22-07-45.149Z.json](../reports/release-claims/gemma-4-31b-it-text-q4k-ehf16-af32/2026-06-29T22-07-45.149Z.json) |
| gemma-4-e2b-it-q4k-ehf16-af16-int4ple | support | clocksmith/rdrr@2d326649ae3d04b83323de0e6247e1e42fb1d9af<br>models/gemma-4-e2b-it-q4k-ehf16-af16-int4ple | browser:missing<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/gemma-4-E2B-it-ONNX<br>onnx/q4f16 | compare-missing<br>claim-lane | claim-lane<br>compare-result<br>summary-svg | [2026-05-07T20-15-34.710Z.json](../reports/release-claims/gemma-4-e2b-it-q4k-ehf16-af16-int4ple/2026-05-07T20-15-34.710Z.json) |
| gemma-4-e2b-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@2070777c77047d54e6eae105f6dcb1891cf6f21a<br>models/gemma-4-e2b-it-q4k-ehf16-af32 | browser:missing<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/gemma-4-E2B-it-ONNX<br>onnx/q4f16 | candidate<br>compare-result | chromium-webgpu<br>p064-d064-t0-k1<br>p256-d128-t0-k1<br>p512-d128-t0-k1<br>parity<br>throughput<br>chromium-webgpu:p064-d064-t0-k1<br>chromium-webgpu:p256-d128-t0-k1<br>chromium-webgpu:p512-d128-t0-k1 | [2026-04-18T19-17-45.997Z.json](../reports/release-claims/gemma-4-e2b-it-q4k-ehf16-af32/2026-04-18T19-17-45.997Z.json) |
| gemma-4-e2b-it-q4k-ehf16-af32-int4ple | generation | clocksmith/rdrr@16256bf16dc8f92b8fe5105b07628cef91587f0a<br>models/gemma-4-e2b-it-q4k-ehf16-af32-int4ple | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/gemma-4-E2B-it-ONNX<br>onnx/q4f16 | summary-svg-missing<br>summary-svg | summary-svg | [2026-04-22T18-09-10.471Z.reference.json](../reports/program-bundles/gemma-4-e2b-it-q4k-ehf16-af32-int4ple/2026-04-22T18-09-10.471Z.reference.json)<br>[compare_20260707T170557.json](../benchmarks/vendors/results/compare_20260707T170557.json) |
| lfm2-5-1-2b-instruct-q4k-ehf16-af32 | text | clocksmith/rdrr@74825e69ae50097a28dbc153c16762693b65b64b<br>models/lfm2-5-1-2b-instruct-q4k-ehf16-af32 | browser:verified<br>node:verified<br>bun:missing | transformersjs<br>LiquidAI/LFM2.5-1.2B-Instruct-ONNX<br>onnx | compare-missing<br>claim-lane | claim-lane<br>compare-result<br>summary-svg | [browser-proof.json](../artifacts/model-repairs-20261109/lfm2/browser-proof.json) |
| minicpm4-0-5b-f16-af32 | text | clocksmith/rdrr@0a0b58d462a4cee373c793d761bc180d3a1a2a08<br>models/minicpm4-0-5b-f16-af32 | browser:verified<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [browser-proof.json](../artifacts/model-repairs-20261109/minicpm/browser-proof.json) |
| muse-glimmer-30b-text-bf16-af32 | text | missing | browser:missing<br>node:missing<br>bun:missing | transformersjs | failed<br>runtime-verify | runtime-verify<br>hf-publish<br>compare-profile | none |
| muse-glimmer-30b-text-f16-af32 | text | missing | browser:missing<br>node:missing<br>bun:missing | transformersjs | failed<br>runtime-verify | runtime-verify<br>hf-publish<br>compare-profile | none |
| nucleotide-transformer-v2-50m-f32-af32 | embedding | clocksmith/rdrr@a5703ef6971cc883438a393d73f2f54dccf94976<br>models/nucleotide-transformer-v2-50m-f32-af32 | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [nucleotide-transformer-v2-50m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json](../docs/status/nucleotide-transformer-v2-50m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json) |
| qwen-3-5-0-8b-q4k-ef16-af32-vf16 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [2026-11-21T15-24-41.049Z.json](../reports/release-claims/qwen-3-5-0-8b-q4k-ef16-af32-vf16/2026-11-21T15-24-41.049Z.json) |
| qwen-3-5-0-8b-q4k-ehaf16 | generation | clocksmith/rdrr@ea7b211b72c4d43687fa72802dee7aba74eca293<br>models/qwen-3-5-0-8b-q4k-ehaf16 | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/Qwen3.5-0.8B-ONNX<br>onnx/q4f16 | superseded-baseline<br>current-comparator-result | current-comparator-result<br>summary-svg | [2026-05-10T02-22-04.891Z.json](../reports/release-claims/qwen-3-5-0-8b-q4k-ehaf16/2026-05-10T02-22-04.891Z.json)<br>[compare_20260705T160226.json](../benchmarks/vendors/results/compare_20260705T160226.json) |
| qwen-3-5-0-8b-q4k-ehaf16 | generation | clocksmith/rdrr@ea7b211b72c4d43687fa72802dee7aba74eca293<br>models/qwen-3-5-0-8b-q4k-ehaf16 | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/Qwen3.5-0.8B-ONNX<br>onnx/q4f16 | superseded-baseline<br>current-comparator-result | current-comparator-result<br>summary-svg | [2026-05-10T02-22-04.891Z.json](../reports/release-claims/qwen-3-5-0-8b-q4k-ehaf16/2026-05-10T02-22-04.891Z.json)<br>[compare_20260705T161224.json](../benchmarks/vendors/results/compare_20260705T161224.json) |
| qwen-3-5-0-8b-text-q4k-af32 | text | clocksmith/rdrr@d18e62cafc7309efe93022b9bcb8a04e5c1cd35e<br>models/qwen-3-5-0-8b-text-q4k-af32 | browser:verified<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/Qwen3.5-0.8B-ONNX-OPT<br>q4f16 | verified-no-compare<br>compare-profile | compare-profile | [2026-12-23T12-14-38.461Z.browser.json](../reports/release-claims/qwen-3-5-0-8b-text-q4k-af32/2026-12-23T12-14-38.461Z.browser.json) |
| qwen-3-5-2b-q4k-ef16-af32 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [2026-11-21T15-25-19.225Z.json](../reports/release-claims/qwen-3-5-2b-q4k-ef16-af32/2026-11-21T15-25-19.225Z.json) |
| qwen-3-5-2b-q4k-ehaf16 | generation | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f<br>models/qwen-3-5-2b-q4k-ehaf16 | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/Qwen3.5-2B-ONNX<br>onnx/q4f16 | superseded-baseline<br>current-comparator-result | current-comparator-result<br>summary-svg | [2026-05-03T02-33-21.397Z.json](../reports/release-claims/qwen-3-5-2b-q4k-ehaf16/2026-05-03T02-33-21.397Z.json)<br>[compare_20260707T154847.json](../benchmarks/vendors/results/compare_20260707T154847.json) |
| qwen-3-5-2b-q4k-ehaf16 | generation | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f<br>models/qwen-3-5-2b-q4k-ehaf16 | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/Qwen3.5-2B-ONNX<br>onnx/q4f16 | superseded-baseline<br>current-comparator-result | current-comparator-result<br>summary-svg | [2026-05-03T02-33-21.397Z.json](../reports/release-claims/qwen-3-5-2b-q4k-ehaf16/2026-05-03T02-33-21.397Z.json)<br>[compare_20260707T155858.json](../benchmarks/vendors/results/compare_20260707T155858.json) |
| qwen-3-5-2b-q4k-ehaf16 | generation | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f<br>models/qwen-3-5-2b-q4k-ehaf16 | browser:benchmarked<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/Qwen3.5-2B-ONNX<br>onnx/q4f16 | superseded-baseline<br>current-comparator-result | current-comparator-result<br>summary-svg | [2026-05-03T02-33-21.397Z.json](../reports/release-claims/qwen-3-5-2b-q4k-ehaf16/2026-05-03T02-33-21.397Z.json)<br>[compare_20260707T161623.json](../benchmarks/vendors/results/compare_20260707T161623.json) |
| qwen-3-6-27b-q4k-eaf16 | text | clocksmith/rdrr@2061f17e310f9c240c77368f55e5e50509a88dfd<br>models/qwen-3-6-27b-q4k-eaf16 | browser:verified<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [capture.node.reference.json](../reports/program-bundles/qwen-3-6-27b-q4k-eaf16/capture.node.reference.json) |
| qwen-3-6-27b-q4k-ehaf16 | text | clocksmith/rdrr@2061f17e310f9c240c77368f55e5e50509a88dfd<br>models/qwen-3-6-27b-q4k-ehaf16 | browser:verified<br>node:missing<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [2026-04-28T01-19-10.497Z.reference.json](../reports/program-bundles/qwen-3-6-27b-q4k-ehaf16/2026-04-28T01-19-10.497Z.reference.json) |
| qwen-3-reranker-0-6b-f16-af32 | rerank | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f<br>models/qwen-3-reranker-0-6b-f16-af32 | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>compare-profile | compare-profile | [2026-07-04T02-00-00.000Z.json](../reports/release-claims/qwen-3-reranker-0-6b-f16-af32/2026-07-04T02-00-00.000Z.json) |
| qwen3-8-27b-text-f16-af32 | text | missing | browser:missing<br>node:verified<br>bun:missing | transformersjs | verified-no-compare<br>hf-publish | hf-publish<br>compare-profile | [qwen3.8-27b.node-webgpu-qualification.json](../reports/model-ir-v2/qwen3.8-27b.node-webgpu-qualification.json) |
| translategemma-4b-1b-enes-q4k-ehf16-af32 | translate | clocksmith/rdrr@1e2c047357f07dfe45a8effc2fa915acd73999ee<br>models/translategemma-4b-1b-enes-q4k-ehf16-af32 | browser:verified<br>node:verified<br>bun:missing | transformersjs | capability-only<br>benchmark-lane-capability-only | benchmark-lane-capability-only | [translategemma-4b-1b-enes-q4k-ehf16-af32_20260711T115839.json](../benchmarks/vendors/results/translategemma-nativekd2/hosted-browser/translategemma-4b-1b-enes-q4k-ehf16-af32_20260711T115839.json) |
| translategemma-4b-it-q4k-ehf16-af32 | generation | clocksmith/rdrr@6fc46049882e961a57d1690ba1ffde21677d001a<br>models/translategemma-4b-it-q4k-ehf16-af32 | browser:verified<br>node:verified<br>bun:missing | transformersjs<br>onnx-community/translategemma-text-4b-it-ONNX<br>onnx/q4f16 | candidate<br>compare-result | chromium-webgpu<br>p064-d064-t0-k1<br>p256-d128-t0-k1<br>p512-d128-t0-k1<br>parity<br>throughput<br>chromium-webgpu:p064-d064-t0-k1<br>chromium-webgpu:p256-d128-t0-k1<br>chromium-webgpu:p512-d128-t0-k1 | [2026-03-22T14-48-13.935Z.json](../reports/release-claims/translategemma-4b-it-q4k-ehf16-af32/2026-03-22T14-48-13.935Z.json) |

<details>
<summary>Historical charts and superseded Qwen results — expand archive</summary>

## Historical measured results

Retained July 2026 browser WebGPU comparisons against Transformers.js 4.0.1.
**Baseline audit, 2026-10-15:** Qwen 0.8B and 2B used superseded ONNX exports. Their 18.8x / 16.3x / 4.1x generation ratios are historical observations, not claims against current optimized Transformers.js.
The benchmark catalog now selects the upstream `-ONNX-OPT` replacements; no optimized-baseline timing or output-parity result is recorded here. See the [audit and sources](../benchmarks/vendors/README.md#qwen-baseline-audit-2026-10-15).
The charts link their receipts, including the paired Apple M3 Qwen 2B result.
They include historical measurements beyond the generated matrix rows below; they do not change those rows' release gates.

<picture>
  <source media="(max-width: 640px)" srcset="../assets/readme/generation-time-mobile.svg" />
  <img src="../assets/readme/generation-time.svg" alt="Historical warm-generation times against superseded Qwen ONNX exports. These ratios do not establish performance against the optimized replacements. Loading shown separately." />
</picture>

<picture>
  <source media="(max-width: 640px)" srcset="../assets/doppler-webgpu-evidence-mobile.svg" />
  <img src="../assets/doppler-webgpu-evidence.svg" alt="Nine selected decode and retrieval throughput comparisons on Apple M3 and Radeon 8060S, with zero-based bars and links to raw receipts." />
</picture>

RDRR Q4K vs ONNX q4f16 are different optimized formats. Warm generation excludes loading; the displayed load-plus-run totals sum the reported components.
Retrieval has semantic-fixture acceptance, not equal embedding vectors or equal task quality. Gemma INT4-PLE outputs differ; its decode-valid gate is disclosed.
The charts are selected results, not a universal speed claim. Loading, task quality and current-version qualification remain separate.

## Generation Competition Rows

| Model | Surface | Workload | Correctness | Doppler decode | TJS decode | Decode leader | Doppler prompt | TJS prompt | Prompt leader | Bottleneck | Claim | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen-3-5-0-8b-q4k-ehaf16 | browser | p064-d064-t0-k1<br>throughput | exact | 75.87 tok/s | 41.57 tok/s | doppler | 184.6 tok/s | 9.52 tok/s | doppler | readback map wait | superseded-baseline | [2026-05-10T02-22-04.891Z.json](../reports/release-claims/qwen-3-5-0-8b-q4k-ehaf16/2026-05-10T02-22-04.891Z.json)<br>[compare_20260705T160226.json](../benchmarks/vendors/results/compare_20260705T160226.json) |
| qwen-3-5-0-8b-q4k-ehaf16 | browser | p256-d128-t0-k1<br>throughput | exact | 73.74 tok/s | 43.17 tok/s | doppler | 432.94 tok/s | 9.78 tok/s | doppler | readback map wait | superseded-baseline | [2026-05-10T02-22-04.891Z.json](../reports/release-claims/qwen-3-5-0-8b-q4k-ehaf16/2026-05-10T02-22-04.891Z.json)<br>[compare_20260705T161224.json](../benchmarks/vendors/results/compare_20260705T161224.json) |
| qwen-3-5-2b-q4k-ehaf16 | browser | p064-d064-t0-k1<br>throughput | exact | 60.95 tok/s | 40.1 tok/s | doppler | 168.47 tok/s | 9.9 tok/s | doppler | readback map wait | superseded-baseline | [2026-05-03T02-33-21.397Z.json](../reports/release-claims/qwen-3-5-2b-q4k-ehaf16/2026-05-03T02-33-21.397Z.json)<br>[compare_20260707T154847.json](../benchmarks/vendors/results/compare_20260707T154847.json) |
| qwen-3-5-2b-q4k-ehaf16 | browser | p256-d128-t0-k1<br>throughput | exact | 58.98 tok/s | 40.64 tok/s | doppler | 372.61 tok/s | 9.59 tok/s | doppler | readback map wait | superseded-baseline | [2026-05-03T02-33-21.397Z.json](../reports/release-claims/qwen-3-5-2b-q4k-ehaf16/2026-05-03T02-33-21.397Z.json)<br>[compare_20260707T155858.json](../benchmarks/vendors/results/compare_20260707T155858.json) |
| qwen-3-5-2b-q4k-ehaf16 | browser | p512-d128-t0-k1<br>throughput | exact | 56.5 tok/s | 41.5 tok/s | doppler | 446.83 tok/s | 9.61 tok/s | doppler | readback map wait | superseded-baseline | [2026-05-03T02-33-21.397Z.json](../reports/release-claims/qwen-3-5-2b-q4k-ehaf16/2026-05-03T02-33-21.397Z.json)<br>[compare_20260707T161623.json](../benchmarks/vendors/results/compare_20260707T161623.json) |

</details>

## Source Files

- models/catalog.json
- benchmarks/vendors/model-support-inventory.json
- benchmarks/vendors/release-matrix.json
- benchmarks/vendors/embedding-compare.config.json
- benchmarks/vendors/rerank-compare.config.json
- benchmarks/vendors/results/embedding_compare_*.json
- benchmarks/vendors/results/rerank_compare_*.json

