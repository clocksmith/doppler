# Model Support Inventory

Generated from model catalog, model type taxonomy, conversion configs, support rollout policy, compare profiles, saved compare receipts, release matrix, claim lanes, and release-claim receipts.

Updated at: 2026-11-09

Size tiers group recorded artifact bytes, not parameter classes or implementation priorities. [GOALS.md](../GOALS.md#current-priorities) owns work selection. A preferred architecture requires runtime verification, compare JSON, and summary SVG evidence for its exact lane.

## Gate Order

1. conversion-config: Checked-in conversion config exists.
2. manifest-weights: Manifest and weight identity are complete, or the manifest explicitly references a hosted weight capsule.
3. runtime-verify: A deterministic runtime verification receipt is committed.
4. hf-publish: Public support has a Hugging Face repo, revision, and artifact path.
5. compare-profile: A cross-engine compare profile exists.
6. benchmark-receipts: Compare JSON and summary SVG receipts exist for the lane.
7. preferred-architecture: Preferred architecture is selected only from benchmark receipts.

## Summary

- Catalog models: 34
- Source checkpoints: 23
- Conversion-only configs: 24
- HF-published catalog models: 22
- Runtime-verified catalog models: 31
- Benchmark-selected source architectures: 1
- Sources pending benchmark-selected architecture: 22
- Model type counts: text-generators=20, multimodal-generators=3, diffusion-language-models=1, translation-specialists=2, language-embedders=2, rerankers=2, protein-encoders=3, nucleotide-encoders=1

## Source Support

| Tier | Type | Source checkpoint | Smallest artifact | Status | Preferred architecture | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| small | Protein encoders | facebook/esm2_t12_35M_UR50D@6fbf070e65b0b7291e7bbcd451118c216cff79d8 | 0.12 GiB | benchmark-comparison-needed | esm2-t12-35m-ur50d-f32-af32 candidate; benchmark comparison pending | docs/status/esm2-t12-35m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json |
| small | Nucleotide encoders | InstaDeepAI/nucleotide-transformer-v2-50m-multi-species@81b29e5786726d891dbf929404ef20adca5b36f1 | 0.20 GiB | benchmark-comparison-needed | nucleotide-transformer-v2-50m-f32-af32 candidate; benchmark comparison pending | docs/status/nucleotide-transformer-v2-50m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json |
| small | Protein encoders | chandar-lab/AMPLIFY_120M@d918a9e8c64dc43f6ec4996022c3deba14d66470 | 0.22 GiB | benchmark-comparison-needed | amplify-120m-f16-af32 candidate; benchmark comparison pending | docs/status/amplify-120m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json |
| small | Text generators | google/gemma-3-270m-it | 0.39 GiB | benchmark-selected | gemma-3-270m-it-q4k-ehf16-af32 (RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout) | reports/release-claims/gemma-3-270m-it-q4k-ehf16-af32/2026-06-24T01-11-24.275Z.json<br>benchmarks/vendors/results/compare_20260627T200811.json<br>benchmarks/vendors/results/gemma-3-270m-it-q4k-rdrr-browser-p512-d128-t0-k1-strix-halo-20260627T200811.svg |
| small | Text generators | Qwen/Qwen3.5-0.8B | 0.41 GiB | benchmark-receipts-incomplete | qwen-3-5-0-8b-text-q4k-af32 candidate; benchmark comparison pending | reports/release-claims/qwen-3-5-0-8b-text-q4k-af32/2026-12-23T12-14-38.461Z.browser.json |
| small | Language embedders | google/embeddinggemma-300m | 0.45 GiB | benchmark-receipts-incomplete | google-embeddinggemma-300m-q4k-ehf16-af32 candidate; benchmark comparison pending | reports/release-claims/google-embeddinggemma-300m-q4k-ehf16-af32/2026-06-24T01-42-03.814Z.json |
| small | Language embedders | Qwen/Qwen3-Embedding-0.6B | 0.53 GiB | benchmark-receipts-incomplete | qwen-3-embedding-0-6b-q4k-ehf16-af32 candidate; benchmark comparison pending | reports/release-claims/qwen-3-embedding-0-6b-q4k-ehf16-af32/2026-07-05T16-24-38.048Z.node.json |
| small | Text generators | LiquidAI/LFM2.5-1.2B-Instruct | 0.79 GiB | benchmark-comparison-needed | lfm2-5-1-2b-instruct-q4k-ehf16-af32 candidate; benchmark comparison pending | artifacts/model-repairs-20261109/lfm2/browser-proof.json |
| small | Text generators | openbmb/MiniCPM4-0.5B | 0.81 GiB | benchmark-comparison-needed | minicpm4-0-5b-f16-af32 candidate; benchmark comparison pending | artifacts/model-repairs-20261109/minicpm/browser-proof.json |
| small | Rerankers | Qwen/Qwen3-Reranker-0.6B | 0.87 GiB | benchmark-receipts-incomplete | qwen-3-reranker-0-6b-q4k-ehf16-af32 candidate; benchmark comparison pending | reports/release-claims/qwen-3-reranker-0-6b-q4k-ehf16-af32/2026-07-05T16-28-17.169Z.node.json |
| small | Translation specialists | clocksmith/gamma-translategemma-4b-1b-enes-nativekd2@sha256:c567331d8eb9d3da65205b83f4e0af06568c47ba81a7927005c1c2e72444bc87 | 0.96 GiB | benchmark-comparison-needed | translategemma-4b-1b-enes-q4k-ehf16-af32 candidate; benchmark comparison pending | benchmarks/vendors/results/translategemma-nativekd2/hosted-browser/translategemma-4b-1b-enes-q4k-ehf16-af32_20260711T115839.json |
| small | Text generators | google/gemma-3-1b-it | 0.97 GiB | benchmark-comparison-needed | gemma-3-1b-it-q4k-ehf16-af32 candidate; benchmark comparison pending | reports/release-claims/gemma-3-1b-it-q4k-ehf16-af32/2026-06-24T01-23-10.494Z.json |
| small | Protein encoders | biohub/ESMC-300M@a59b831785f907e96e6a246b1d142bfb76df31ee | 1.24 GiB | benchmark-comparison-needed | esmc-300m-f32-af32 candidate; benchmark comparison pending | docs/status/esmc-300m-sequence-hosted-webgpu-lora-qualification-2026-07-19.json |
| small | Text generators | Qwen/Qwen3.5-2B | 1.94 GiB | benchmark-receipts-incomplete | qwen-3-5-2b-q4k-ef16-af32 candidate; benchmark comparison pending | reports/release-claims/qwen-3-5-2b-q4k-ef16-af32/2026-11-21T15-25-19.225Z.json |
| medium | Translation specialists | google/translategemma-4b-it | 2.95 GiB | benchmark-comparison-needed | translategemma-4b-it-q4k-ehf16-af32 candidate; benchmark comparison pending | reports/release-claims/translategemma-4b-it-q4k-ehf16-af32/2026-03-22T14-48-13.935Z.json |
| medium | Multimodal generators | google/gemma-4-E2B-it | 3.73 GiB | benchmark-receipts-incomplete | gemma-4-e2b-it-q4k-ehf16-af16-int4ple candidate; benchmark comparison pending | reports/release-claims/gemma-4-e2b-it-q4k-ehf16-af16-int4ple/2026-05-07T20-15-34.710Z.json |
| medium | Text generators | google/gemma-4-12B-it | 7.60 GiB | benchmark-comparison-needed | gemma-4-12b-it-text-q4k-ehf16-af16 candidate; benchmark comparison pending | reports/release-claims/gemma-4-12b-it-text-q4k-ehf16-af16/2026-06-29T22-14-43.963Z.json |
| large | Text generators | google/gemma-4-12B-it-qat-w4a16-ct | 9.47 GiB | benchmark-comparison-needed | gemma-4-12b-it-text-w4a16-ct-ehf16-af16 candidate; benchmark comparison pending | reports/release-claims/gemma-4-12b-it-text-w4a16-ct-ehf16-af16/2026-06-29T22-04-29.156Z.json |
| large | Diffusion language models | google/diffusiongemma-26B-A4B-it | 14.6 GiB | runtime-verification-needed | pending verification | none |
| large | Text generators | Qwen/Qwen3.6-27B | 15.8 GiB | benchmark-comparison-needed | qwen-3-6-27b-q4k-eaf16 candidate; benchmark comparison pending | reports/program-bundles/qwen-3-6-27b-q4k-eaf16/capture.node.reference.json |
| large | Text generators | google/gemma-4-31B-it | 18.0 GiB | benchmark-comparison-needed | gemma-4-31b-it-text-q4k-ehf16-af16 candidate; benchmark comparison pending | reports/release-claims/gemma-4-31b-it-text-q4k-ehf16-af16/2026-06-29T22-09-42.445Z.json |
| large | Text generators | Qwen/Qwen3.8-27B | 50.1 GiB | benchmark-comparison-needed | qwen3-8-27b-text-f16-af32 candidate; benchmark comparison pending | reports/model-ir-v2/qwen3.8-27b.node-webgpu-qualification.json |
| large | Text generators | meta-models/Muse-Glimmer-30B | 51.9 GiB | verification-failed | failed verification | none |


## Small Models

| Model ID | Type | Family | Size | Architecture | Runtime verify | HF | Compare lane | Benchmark evidence | Missing acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| esm2-t12-35m-ur50d-f32-af32 | Protein encoders | esm | 0.12 GiB | RDRR, f32 weights, f32 embeddings, f32 LM head, f32 compute, row Q4K layout | 2026-07-19 (node) | clocksmith/rdrr@feea324bae6c06c9d129ce39e188a75478ccdbbc | missing | missing | compare-profile |
| nucleotide-transformer-v2-50m-f32-af32 | Nucleotide encoders | nucleotide-transformer | 0.20 GiB | RDRR, f32 weights, f32 embeddings, f32 LM head, f32 compute, row Q4K layout | 2026-07-19 (node) | clocksmith/rdrr@a5703ef6971cc883438a393d73f2f54dccf94976 | missing | missing | compare-profile |
| amplify-120m-f16-af32 | Protein encoders | amplify | 0.22 GiB | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-07-19 (node) | clocksmith/rdrr@990de206946a0972cc92e9dbcc9726399d257cac | missing | missing | compare-profile |
| gemma-3-270m-it-q4k-ehf16-af32 | Text generators | gemma3 | 0.39 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-06-24 (browser+node) | clocksmith/rdrr@a8591b20bce7c22d75becde1315482e76ff85fc9 | performance-comparable / onnx-community/gemma-3-270m-it-ONNX | benchmarks/vendors/results/compare_20260627T200811.json<br>benchmarks/vendors/results/gemma-3-270m-it-q4k-rdrr-browser-p512-d128-t0-k1-strix-halo-20260627T200811.svg | preferred-architecture |
| gemma-3-270m-it-f16-af32 | Text generators | gemma3 | 0.50 GiB | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute | 2026-06-29 (node) | missing | performance-comparable / onnx-community/gemma-3-270m-it-ONNX | missing | hf-publish |
| qwen-3-5-0-8b-text-q4k-af32 | Text generators | qwen3 | 0.41 GiB | RDRR, q4k weights, q4k embeddings, q4k LM head, f32 compute, row Q4K layout | 2026-12-23 (browser+node) | clocksmith/rdrr@d18e62cafc7309efe93022b9bcb8a04e5c1cd35e | missing | missing | compare-profile |
| qwen-3-5-0-8b-q4k-ef16-af32-vf16 | Text generators | qwen3 | 1.08 GiB | RDRR, q4k weights, f16 embeddings, q4k LM head, f32 compute, row Q4K layout | 2026-11-21 (node) | missing | missing | missing | hf-publish |
| qwen-3-5-0-8b-q4k-ehaf16 | Text generators | qwen3 | 1.08 GiB | RDRR, q4k weights, f16 embeddings, q4k LM head, f32 compute, row Q4K layout | 2026-06-15 (browser+node) | clocksmith/rdrr@ea7b211b72c4d43687fa72802dee7aba74eca293 | performance-comparable / onnx-community/Qwen3.5-0.8B-ONNX-OPT | missing | summary-svg |
| google-embeddinggemma-300m-q4k-ehf16-af32 | Language embedders | embeddinggemma | 0.45 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-06-24 (node) | clocksmith/rdrr@95f0b29ec73dea70394c6bcfa8407bc6796df6c9 | performance-comparable / onnx-community/embeddinggemma-300m-ONNX | missing | summary-svg |
| qwen-3-embedding-0-6b-q4k-ehf16-af32 | Language embedders | qwen3 | 0.53 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-07-05 (browser+node) | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f | performance-comparable / onnx-community/Qwen3-Embedding-0.6B-ONNX | missing | summary-svg |
| lfm2-5-1-2b-instruct-q4k-ehf16-af32 | Text generators | lfm2 | 0.79 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-11-09 (browser+node) | clocksmith/rdrr@74825e69ae50097a28dbc153c16762693b65b64b | performance-comparable / LiquidAI/LFM2.5-1.2B-Instruct-ONNX | missing | claim-lane |
| minicpm4-0-5b-f16-af32 | Text generators | minicpm | 0.81 GiB | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute | 2026-11-09 (browser+node) | clocksmith/rdrr@0a0b58d462a4cee373c793d761bc180d3a1a2a08 | missing | missing | compare-profile |
| qwen-3-reranker-0-6b-q4k-ehf16-af32 | Rerankers | qwen3 | 0.87 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-07-05 (browser+node) | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f | performance-comparable / onnx-community/Qwen3-Reranker-0.6B-ONNX | missing | summary-svg |
| qwen-3-reranker-0-6b-f16-af32 | Rerankers | qwen3 | 1.11 GiB | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute | 2026-07-04 (node) | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f | missing | missing | compare-profile |
| translategemma-4b-1b-enes-q4k-ehf16-af32 | Translation specialists | translategemma | 0.96 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-07-11 (browser+node) | clocksmith/rdrr@1e2c047357f07dfe45a8effc2fa915acd73999ee | capability-only / no TJS mapping | missing | benchmark-lane-capability-only |
| gemma-3-1b-it-q4k-ehf16-af32 | Text generators | gemma3 | 0.97 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-06-24 (node) | clocksmith/rdrr@7c3d30e300bcb02cbd68fb0db3eee64fbf738f99 | performance-comparable / onnx-community/gemma-3-1b-it-ONNX-GQA | missing | compare-result |
| esmc-300m-f32-af32 | Protein encoders | esmc | 1.24 GiB | RDRR, f32 weights, f32 embeddings, f32 LM head, f32 compute, row Q4K layout | 2026-07-19 (node) | clocksmith/rdrr@8354795dc544798ca7a4419bf00f844648f4b6f0 | missing | missing | compare-profile |
| qwen-3-5-2b-q4k-ef16-af32 | Text generators | qwen3 | 1.94 GiB | RDRR, q4k weights, f16 embeddings, q4k LM head, f32 compute, row Q4K layout | 2026-11-21 (node) | missing | missing | missing | hf-publish |
| qwen-3-5-2b-q4k-ehaf16 | Text generators | qwen3 | 1.94 GiB | RDRR, q4k weights, f16 embeddings, q4k LM head, f32 compute, row Q4K layout | 2026-06-15 (browser+node) | clocksmith/rdrr@3a05b346b1c86abf02c7620f2369a9a7b82cb62f | performance-comparable / onnx-community/Qwen3.5-2B-ONNX-OPT | missing | summary-svg |

## Medium Models

| Model ID | Type | Family | Size | Architecture | Runtime verify | HF | Compare lane | Benchmark evidence | Missing acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| translategemma-4b-it-q4k-ehf16-af32 | Translation specialists | translategemma | 2.95 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-03-20 (browser+node) | clocksmith/rdrr@6fc46049882e961a57d1690ba1ffde21677d001a | performance-comparable / onnx-community/translategemma-text-4b-it-ONNX | missing | compare-result |
| gemma-4-e2b-it-q4k-ehf16-af16-int4ple | Multimodal generators | gemma4 | 3.73 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f16 compute, row Q4K layout | 2026-05-07 (node) | clocksmith/rdrr@2d326649ae3d04b83323de0e6247e1e42fb1d9af | performance-comparable / onnx-community/gemma-4-E2B-it-ONNX | missing | claim-lane |
| gemma-4-e2b-it-q4k-ehf16-af32-int4ple | Multimodal generators | gemma4 | 3.73 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-04-22 (node) | clocksmith/rdrr@16256bf16dc8f92b8fe5105b07628cef91587f0a | performance-comparable / onnx-community/gemma-4-E2B-it-ONNX | missing | summary-svg |
| gemma-4-e2b-it-q4k-ehf16-af32 | Multimodal generators | gemma4 | 6.61 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-04-18 (node) | clocksmith/rdrr@2070777c77047d54e6eae105f6dcb1891cf6f21a | performance-comparable / onnx-community/gemma-4-E2B-it-ONNX | missing | compare-result |
| gemma-4-12b-it-text-q4k-ehf16-af16 | Text generators | gemma4 | 7.60 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f16 compute, row Q4K layout | 2026-06-29 (node) | missing | missing | missing | hf-publish |
| gemma-4-12b-it-text-q4k-ehf16-af32 | Text generators | gemma4 | 7.60 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-06-29 (node) | missing | missing | missing | hf-publish |

## Large Models

| Model ID | Type | Family | Size | Architecture | Runtime verify | HF | Compare lane | Benchmark evidence | Missing acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma-4-12b-it-text-w4a16-ct-ehf16-af16 | Text generators | gemma4 | 9.47 GiB | RDRR, w4a16 weights, f16 embeddings, f16 LM head, f16 compute | 2026-06-29 (node) | missing | missing | missing | hf-publish |
| diffusiongemma-26b-a4b-it-q4k-ehf16-af16 | Diffusion language models | diffusiongemma | 14.6 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f16 compute, row Q4K layout | missing | missing | missing | missing | runtime-verify |
| qwen-3-6-27b-q4k-eaf16 | Text generators | qwen3 | 15.8 GiB | RDRR, q4k weights, f16 embeddings, q4k LM head, f16 compute, row Q4K layout | 2026-04-29 (browser+node) | clocksmith/rdrr@2061f17e310f9c240c77368f55e5e50509a88dfd | missing | missing | compare-profile |
| qwen-3-6-27b-q4k-ehaf16 | Text generators | qwen3 | 15.8 GiB | RDRR, q4k weights, f16 embeddings, q4k LM head, f32 compute, row Q4K layout | 2026-04-28 (browser) | clocksmith/rdrr@2061f17e310f9c240c77368f55e5e50509a88dfd | missing | missing | compare-profile |
| gemma-4-31b-it-text-q4k-ehf16-af16 | Text generators | gemma4 | 18.0 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f16 compute, row Q4K layout | 2026-06-29 (node) | missing | missing | missing | hf-publish |
| gemma-4-31b-it-text-q4k-ehf16-af32 | Text generators | gemma4 | 18.0 GiB | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-06-29 (node) | missing | missing | missing | hf-publish |
| qwen3-8-27b-text-f16-af32 | Text generators | qwen3 | 50.1 GiB | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout | 2026-08-23 (node) | missing | missing | missing | hf-publish |
| muse-glimmer-30b-text-bf16-af32 | Text generators | muse-glimmer | 51.9 GiB | RDRR, bf16 weights, bf16 embeddings, bf16 LM head, f32 compute | 2026-08-23 failed | missing | missing | missing | runtime-verify |
| muse-glimmer-30b-text-f16-af32 | Text generators | muse-glimmer | 51.9 GiB | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute | 2026-08-23 failed | missing | missing | missing | runtime-verify |

## Conversion-Only Configs

These entries have checked-in conversion configs but are not catalog-supported runtime artifacts yet.

| Config | Model base ID | Family | Architecture |
| --- | --- | --- | --- |
| src/config/conversion/gemma3/gemma-3-1b-it-f16-af32.json | gemma-3-1b-it-f16-af32 | gemma3 | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute |
| src/config/conversion/gemma3/gemma-3-270m-it-q4k-ehf16-af16.json | gemma-3-270m-it-q4k-ehf16-af16 | gemma3 | RDRR, q4k weights, f16 embeddings, f16 LM head, f16 compute, row Q4K layout |
| src/config/conversion/gemma3/gemma-3-270m-it-w8a8-ehf16-af32.json | gemma-3-270m-it-w8a8-ehf16-af32 | gemma3 | RDRR, w8a8 weights, f16 embeddings, f16 LM head, f32 compute |
| src/config/conversion/gemma4/gemma-4-12b-it-text-q4k-ehf16-hq4k-af16.json | gemma-4-12b-it-text-q4k-ehf16-hq4k-af16 | gemma4 | RDRR, q4k weights, f16 embeddings, q4k LM head, f16 compute, row Q4K layout |
| src/config/conversion/gemma4/gemma-4-moe-q4k-ehf16-af32.json | gemma-4-moe-q4k-ehf16-af32 | gemma4 | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout |
| src/config/conversion/glmocr/glm-ocr-f16-af32.json | glm-ocr-f16-af32 | glmocr | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute |
| src/config/conversion/gpt-oss-20b-f16-xmxfp4.json | gpt-oss-20b-f16-xmxfp4 | root | RDRR, f16 weights, f16 embeddings, f16 LM head, f16 compute |
| src/config/conversion/inkling2/inkling-2-mini-text-nvfp4-mxfp8.json | inkling-2-mini-text-bf16-af32 | inkling2 | RDRR, bf16 weights, bf16 embeddings, bf16 LM head, f32 compute |
| src/config/conversion/janus/janus-pro-1b-text-q4k-ehaf16.json | janus-pro-1b-text-q4k-ehaf16 | janus | RDRR, q4k weights, f16 embeddings, f16 LM head, f16 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-4b-instruct-2507-q4k-ehf16-af32.json | qwen-3-4b-instruct-2507-q4k-ehf16-af32 | qwen3 | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-5-0-8b-canonical-f32.json | qwen-3-5-0-8b-canonical-f32 | qwen3 | RDRR, f32 weights, f32 embeddings, f32 LM head, f32 compute |
| src/config/conversion/qwen3/qwen-3-5-9b-f16-af32.json | qwen-3-5-9b-f16-af32 | qwen3 | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute |
| src/config/conversion/qwen3/qwen-3-5-9b-q4k-ehaf16.json | qwen-3-5-9b-q4k-ehaf16 | qwen3 | RDRR, q4k weights, f16 embeddings, q4k LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-6-35b-a3b-text-q4k-ehf16-af32.json | qwen-3-6-35b-a3b-text-q4k-ehf16-af32 | qwen3 | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-6-35b-a3b-q4_0-passthrough.json | qwen-3-6-35b-a3b-text-source-q4_0-af32 | qwen3 | RDRR, q4_0 weights, q4_0 embeddings, q6k LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-6-35b-a3b-text-source-q40-hq6k-af32.json | qwen-3-6-35b-a3b-text-source-q40-hq6k-af32 | qwen3 | RDRR, q4_0 weights, q4_0 embeddings, q6k LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-8-27b-text-q4k-ef16-af32.json | qwen-3-8-27b-text-q4k-ef16-af32 | qwen3 | RDRR, q4k weights, f16 embeddings, q4k LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-8-flash-next-text-q4k-ehf16-af32.json | qwen-3-8-flash-next-text-q4k-ehf16-af32 | qwen3 | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-embedding-0-6b-f16-af32.json | qwen-3-embedding-0-6b-f16-af32 | qwen3 | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen-3-reranker-0-6b-f16-true-logit-af32.json | qwen-3-reranker-0-6b-f16-true-logit-af32 | qwen3 | RDRR, f16 weights, f16 embeddings, f16 LM head, f32 compute |
| src/config/conversion/qwen3/qwen-4-35b-a3b-text-q4k-ehf16-af32.json | qwen-4-35b-a3b-text-q4k-ehf16-af32 | qwen3 | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen3.8-27b-q4_0-passthrough.json | qwen3-8-27b-text-source-q4_0-af32 | qwen3 | RDRR, q4_0 weights, q4_0 embeddings, q6k LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen3.8-27b-text-q4k-ehaf16.json | qwen3.8-27b-text-q4k-ehaf16 | qwen3 | RDRR, q4k weights, f16 embeddings, f16 LM head, f32 compute, row Q4K layout |
| src/config/conversion/qwen3/qwen4exp-gguf-source-policy.json | qwen4exp-gguf-source-policy | qwen3 | RDRR |

## Source Files

- models/catalog.json
- models/model-type-taxonomy.json
- src/config/conversion/**
- benchmarks/vendors/support-rollout-policy.json
- benchmarks/vendors/benchmark-policy.json
- benchmarks/vendors/workloads.json
- benchmarks/vendors/compare-engines.config.json
- benchmarks/vendors/embedding-compare.config.json
- benchmarks/vendors/rerank-compare.config.json
- benchmarks/vendors/results/embedding_compare_*.json
- benchmarks/vendors/results/rerank_compare_*.json
- benchmarks/vendors/local-inference-claim-matrix.json
- benchmarks/vendors/release-matrix.json
- tools/policies/release-claim-policy.json

