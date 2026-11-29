# Inkling 2 Mini: text-first onboarding

**Status: source schedule verified. Conversion and inference unsupported.**
This lane targets the official fixed-loop Mini checkpoint. Inkling 2 Small, the
variable-loop research checkpoint, images, and tool calling are separate targets.

## Pinned source

- [Thinking Machines config and weight index](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195).
  Config SHA-256:
  `a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`.
  The config declares ModelOpt NVFP4. The index and a bounded header read
  agree on all 1,244 tensor names and 19,525,870,752 bytes of tensor data.
  The header contains 994 BF16, 154 F32, 48 F8_E4M3, and 48 U8 entries.
  Header SHA-256: `4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2`.
  This is metadata, not a weight download or a measured GPU footprint.
- [Transformers reference](https://github.com/huggingface/transformers/blob/b62646bbda836d467060b7e3d64028202079b77d/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py).
- [Publisher architecture description](https://thinkingmachines.ai/news/inkling-2-mini/).

The execution order is `[0,6)`, `[6,18)` three times, then `[18,24)`.
There are 24 weight layers and 48 independent temporal cache slots. The first
pass and the outer layers keep their weight index as the cache index; the
second and third passes use slots 24–35 and 36–47. Each additional pass
restarts at the prelude and receives learned messages from the previous pass.
Neither a plain 24-layer transformer nor a sequential 48-layer stack implements
that transition. The converter rejects this source before reading weights
rather than emit a capsule with the wrong behavior.

A [synthetic CPU trace](../../tests/fixtures/inkling2-mini/transformers-cpu-schedule.json)
from Transformers 5.24.0 records all 48 weight and cache indices in prefill
and two cached decode steps, with nonzero learned feedback gates and a four-token
window. The source schedule test matches those indices. On the Transformers
reference, cached and uncached logits differed by less than 9e-8. This verifies
the schedule and exercises the reference, not Doppler runtime parity.

## Qualification order

1. Capture independent exact-source text fixtures. Retain token IDs, logits,
   intermediate block and message tensors, cache lengths, and next-token
   results for prefill and cached decode. Use a deliberately small context.
2. Implement and compare attention residuals, learned loop feedback, relative
   and sliding attention with convolution history, and sigmoid expert routing
   with the reference. Bind each temporal state to its execution slot. Require
   decode to agree with a fresh full-prefix forward pass, and include a negative
   test for pass-state aliasing.
3. Verify source NVFP4 tensor and scale handling before choosing a target format.
   Keep tensor conversion error separate from runtime operator error. Require
   the same pinned tokenizer and untied output head as the reference.
4. Run the converted text-only artifact on physical WebGPU through both the
   CLI and Chromium. Publish no model catalog support until prefill, cached
   decode and coherent generation pass. Qualify image ingestion separately.

Run the source schedule and conversion rejection test with
`node tools/run-node-tests.js tests/converter/inkling2-loop-source.test.js`.
