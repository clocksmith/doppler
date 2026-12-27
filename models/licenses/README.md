# Licenses of upstream model files

Doppler's MIT license does not cover the model files listed in [NOTICE](../../NOTICE).
This folder holds their license texts.

| Text | Copied from |
| --- | --- |
| [Apache-2.0.txt](Apache-2.0.txt) | <https://www.apache.org/licenses/LICENSE-2.0.txt>, byte-identical |
| [Gemma-Terms-of-Use.txt](Gemma-Terms-of-Use.txt) | <https://gemma.ai/resources/terms.md>, version of 2026-04-01, byte-identical |
| [Gemma-Prohibited-Use-Policy.txt](Gemma-Prohibited-Use-Policy.txt) | <https://gemma.ai/resources/prohibited-use.md>, version of 2024-02-21, byte-identical |
| [LFM-Open-License-1.0.txt](LFM-Open-License-1.0.txt) | `LICENSE` in `LiquidAI/LFM2.5-1.2B-Instruct@e129ea42`, byte-identical |
| [MIT.txt](MIT.txt) | The standard text. The GLM-OCR model card states MIT, and names no copyright holder |

## Sources and changes

Doppler's converter rewrites `tokenizer.json` with less white space. The content is the
same where the last column says so: the parsed files were compared on 2026-12-26. The
manifests are Doppler's own files.

| Folder | Source | `tokenizer.json` |
| --- | --- | --- |
| `gemma-3-1b-it-q4k-ehf16-af32` | `google/gemma-3-1b-it@dcc83ea8` | respaced; not compared, the original needs a login |
| `gemma-3-270m-it-q4k-ehf16-af32` | `google/gemma-3-270m-it@ac82b4e8` | respaced; not compared, the original needs a login |
| `google-embeddinggemma-300m-q4k-ehf16-af32` | `google/embeddinggemma-300m@57c266a7` | respaced; not compared, the original needs a login |
| `translategemma-4b-1b-enes-q4k-ehf16-af32` | Gamma's model, trained from Gemma 3 1B and TranslateGemma 4B | respaced; not compared, the originals need a login |
| `gemma-4-e2b-it-q4k-ehf16-af32` | `google/gemma-4-E2B-it@4742fe84` | same content |
| `hf/diffusiongemma-26B-A4B-it` | `google/diffusiongemma-26B-A4B-it@cd401955` | byte-identical |
| `minicpm4-0-5b-f16-af32` | `openbmb/MiniCPM4-0.5B@5253c7fc` | same content; `tokenizer.model` is byte-identical |
| `muse-glimmer-30b-text-f16-af32` | `meta-models/Muse-Glimmer-30B@1b461a26` | same content |
| `qwen-3-embedding-0-6b-q4k-ehf16-af32` and the document-search embedding capsule | `Qwen/Qwen3-Embedding-0.6B@97b0c614` | same content |
| `qwen-3-reranker-0-6b-f16-af32` and the document-search reranker capsule | `Qwen/Qwen3-Reranker-0.6B@e61197ed` | same content |
| `qwen3-8-27b-text-f16-af32` | `Qwen/Qwen3.8-27B@37561816` | same content |
| `lfm2-5-1-2b-instruct-q4k-ehf16-af32` | `LiquidAI/LFM2.5-1.2B-Instruct@e129ea42` | same content |
| `glm-ocr-f16-af32` | `zai-org/GLM-OCR@ca5d8b3e` | same content |
