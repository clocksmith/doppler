# The models offered by name, compared with their source configurations

**Read, not run.** On 2026-12-27 the published manifest of each model that `load()` offers by name
was compared, field by field, with the configuration of its source checkpoint. Reading cannot show
that a model computes what its source computes. It was done because EmbeddingGemma's manifest had an
empty field that the library read as a wrong value, and the model still answered.

**Result:** every compared field agrees, and every empty field means in the library what the source
says.

## What was compared

| No. | Model | Manifest SHA-256 | Source |
| --- | --- | --- | --- |
| 1 | gemma-3-270m-it-q4k-ehf16-af32 | `230104df762f` | Gemma 3 270M IT |
| 2 | gemma-4-e2b-it-q4k-ehf16-af32-int4ple | `512d6e166020` | Gemma 4 E2B IT |
| 3 | qwen-3-embedding-0-6b-q4k-ehf16-af32 | `c16d679b57c7` | Qwen3 Embedding 0.6B |
| 4 | qwen-3-5-0-8b-q4k-ehaf16 | `c5fcf38e945f` | Qwen3.5 0.8B |
| 5 | qwen-3-5-0-8b-text-q4k-af32 | `a42cfea31d69` | Qwen3.5 0.8B |
| 6 | qwen-3-5-0-8b-q4k-ef16-af32-vf16 | `cdda7ddc748f` | Qwen3.5 0.8B |
| 7 | qwen-3-5-2b-q4k-ehaf16 | `de880cb8ca34` | Qwen3.5 2B |
| 8 | qwen-3-5-2b-q4k-ef16-af32 | `eb2a48400c97` | Qwen3.5 2B |

The sources are `config.json` files downloaded that day, named by the start of their SHA-256:
google/gemma-4-E2B-it `1b28f3d2c310`, Qwen/Qwen3-Embedding-0.6B `b5bf1f51fc45`, Qwen/Qwen3.5-0.8B
`b90b86f35c8e` and Qwen/Qwen3.5-2B `ed1c1723241f`. Google's own Gemma 3 270M files need a signed
licence, so two public copies were read, and they agree: unsloth/gemma-3-270m-it `2706d3533059` and
onnx-community/gemma-3-270m-it-ONNX `6b1ee5234edd`. Where a configuration does not state a rule, the
model code of Hugging Face transformers was read: version 4.57.0 for Gemma 3 and Qwen3, and that
day's development version for Gemma 4 and Qwen3.5.

## Fields with a value

| Field | 1 | 2 | 3 | 4 to 8 |
| --- | --- | --- | --- | --- |
| Global layers, counted from 0 | 5, 11, 17 | 4, 9, 14, 19, 24, 29, 34 | all | full attention at 3, 7, 11, 15, 19, 23; the others linear |
| `attention.slidingWindow` | 512 | 512 | none | none |
| `attention.queryPreAttnScalar` | 256 | 1 | 128 | 256 |
| `attention.causal` | yes | yes | yes | yes |
| `attention.attentionBias` | no | no | no | no |
| `attention.attentionOutputGate` | no | no | no | yes |
| `normalization.rmsNormEps` | 1e-6 | 1e-6 | 1e-6 | 1e-6 |
| `ffn.activation` | gelu | gelu | silu | silu |
| `ffn.useDoubleWideMlp` | no | yes | no | no |
| `rope.ropeTheta` | 1,000,000 | 1,000,000 | 1,000,000 | 10,000,000 |
| `rope.ropeLocalTheta` | 10,000 | 10,000 | none | none |
| `rope.partialRotaryFactor` | whole head | 0.25 on global layers | whole head | 0.25 |
| `rope.mropeSection` | none | none | none | 11, 11, 10, interleaved |
| `output.finalLogitSoftcapping` | none | 30 | none | none |
| `output.tieWordEmbeddings` | yes | yes | yes | yes |

## Empty or absent fields

| Field | Models | What the source says | What the library does when it is empty | Same |
| --- | --- | --- | --- | --- |
| `attention.attnLogitSoftcapping` | all | null in Gemma 3; no such field in the others | no soft cap | yes |
| `attention.slidingWindow` | 3 to 8 | `use_sliding_window` false; Qwen3.5 has no window | no window | yes |
| `attention.queryKeyNormType`, `queryKeyNormAxis` | 1, 2, 3, 7 | RMS norm over one head (model code) | RMS norm over one head | yes |
| `normalization.linearNormGateActivation` | 4, 6, 7, 8 | SiLU (`Qwen3_5RMSNormGated`) | SiLU, the schema's default | yes |
| `ffn.swigluLimit` | all | no such field | no limit | yes |
| `rope.partialRotaryFactor` | 1, 3 | no such field | the whole head rotates | yes |
| `rope.ropeLocalPartialRotaryFactor` | all | none for local layers | the whole head rotates | yes |
| `rope.mropeSection` | 1, 2, 3 | no such field | one position axis | yes |
| `rope.ropeInterleaved` | 1, 3 to 8 | no such field | off | yes |
| `rope.ropeLocalTheta` | 3 to 8 | one base frequency | no layer uses a local one | yes |
| `rope.ropeFrequencyBaseDim` | 1, 3 to 8 | frequencies over the rotated part | frequencies over the rotated part | yes |
| `rope.ropeLocalFrequencyBaseDim` | all | the same, for local layers | the same | yes |
| `rope.ropeScalingType`, `yarn*`, `longrope*` and their local forms | all | `rope_scaling` null, or `rope_type` default; for model 2, see below | no scaling | yes |
| `output.finalLogitSoftcapping` | 1, 3 to 8 | null in Gemma 3; no such field in Qwen | no soft cap | yes |
| `output.embeddingVocabSize` | all | one vocabulary size | the model's vocabulary size | yes |
| `output.embeddingScale` | all | Gemma: square root of the hidden size; Qwen: none | square root of the hidden size where `scaleEmbeddings` is true, otherwise none | yes |
| `output.embeddingPostprocessor` | all but 3 | text generators | nothing | yes |
| `layerPattern.layerTypes`, `globalPattern` | 1, 2, 3 | a list of layers | taken from `type`, `period` and `offset`; the resulting layers are those above | yes |
| `layerPattern.period`, `offset` | 3 to 8 | a list, or one kind of layer | not used by the types `uniform` and `custom` | yes |

Model 2's global layers have `rope_type` proportional in the source: frequencies are spread over the
whole head of 512, and a quarter of it rotates. The manifest states that as `ropeFrequencyBaseDim`
512 with `partialRotaryFactor` 0.25, not as a scaling type.

## Not covered

- The weights, their quantization, the tokenizer, the chat template and the vision and audio parts.
- Models that are not offered by name. The catalog says which of them were checked, and how.
- Anything published after this date. `npm run registry:by-name:published` checks that published
  manifests load; it does not make this comparison.
