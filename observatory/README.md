# Doppler: the one page

Doppler's single public web page: ask a small model that runs in the browser,
then, if you want, look inside. Published at `https://d4da.com/observatory/`;
`https://d4da.com/doppler/` and the demo's old address
`https://d4da.com/doppler/demo/index.html` lead here. Not part of the npm
package.

## Who it is for

- **Owner decision (2026-12-13), current:** "yes I'd rather have a single page,
  defaulting to the simplest demo that we will tune". One page replaces the
  Observatory and the demo; its first view is the simplest demo, and the owner
  tunes it from there.
- **Superseded (2026-12-12):** asked "Who is d4da.com/doppler for?", the owner
  chose "Curious people": "Keep the inside-the-model views as the point; cut
  model management, benchmark and precision to a link." Model management and
  precision are back on this page, behind the Model chip, by the 2026-12-13
  decision. Still in force from that day: "simplify the UI/UX of
  d4da.com/doppler big time, and consolidate and reuse more code, and define the
  intents better big time."
- **First thing a visitor does:** type a question and press Send. The model is
  already chosen (Qwen 3.5 0.8B, or a model already saved in this browser), and
  the Send button names the download size before anything is fetched.

## The page

- **First view** (`/`, `public/index.html`, `public/workspace.js`): one
  line saying what this is, the prompt box, Send (it becomes Stop while an
  answer streams), the Model chip, and an offer to open a recorded answer.
  Nothing else until the visitor acts.
- **Answer** (`public/viz/answer-text.js`): the model's markdown (bold, italic,
  code, lists, headings, line breaks) is drawn as formatted text, and every token
  stays one underlined, clickable word. Answers stop at 256 tokens by default
  (up to 1024); one that reaches the limit says "Stopped at the length limit"
  with Continue, which asks again with twice the length.
- **Model chip** (the panel under the prompt): which model answers next, with its
  download size or "saved on this device"; the models saved in this browser,
  each with Remove; answer length; one switch for the larger attention, memory
  and weights recording; **Compare 32-bit and 16-bit math** (shown only when the loaded model's files
  leave precision open), which answers the
  prompt as usual and again on a second copy of the model loaded with
  `profiles/demo-f16-comparison`, then opens the two-run comparison; and the
  link to Benchmark. `#model` opens the page with this panel open.
- **Look inside** (under an answer, or by picking any word of it): a signal
  strip (surprise, confusion or the labelled top-candidate spread, repetition,
  perplexity with its coverage); the selected word's candidates and branches;
  the inside-the-model views (activity, layer journey, attention, memory,
  gearbox, branches, candidates) behind one switcher and one layer picker; runs
  to open and save; and two-run comparison (first different token, with the
  layer-by-layer numbers in a closed disclosure). Everything follows one shared
  selection (`public/selection.js`). A new question records layer outputs and
  no GPU time. Only views the shown run can draw are offered (`availableViews`
  in `public/shared-run.js`); one line names the others and why. Without
  WebGPU the page opens the demo's recorded answer, and its 23 MB activity
  recording on request. Answers live in the tab until saved; a saved file
  includes the prompt and answer. JSON and gzip imports run in a cancellable
  worker, limited to 128 MiB on disk and after expansion; a workspace holds up
  to 64 recordings within a 256 MiB estimated budget.
- **Benchmark** (`/benchmark.html`, linked from the Model panel): runs one
  fixed workload (protocol in `config/protocols/device-benchmark.json`)
  without inspection, and compares benchmark results from several devices or
  runtimes (`public/compare-results.js`). Benchmark-result comparison and
  answer comparison are different operations.

Retired addresses redirect and keep the visitor's query: `explore.html` and
`workspace.html` to `/`, `index-preview.html` to `/` on the preview runtime,
`compare.html` to `benchmark.html#compare`, and the demo's
`/doppler/demo/index.html` to `/observatory/#model` (the local server sends
`/observatory/` to `/`). Explore's retired Time view had no address; a view
remembered from an earlier visit that no longer exists falls back to the first
view the run can draw.

The demo's own page code was deleted (2026-12-13) once nothing reached it.
`demo/` keeps only what this page loads (styles, the recorded example, the
recording reader), the offline file list generated from this page's runtime
imports, and a `demo/sw.js` that retires the old demo's offline worker in
browsers that installed it.

## Default model

Chosen 2026-12-13 for the owner's brief (clearly correct, readable answers at
the smallest download). Five fixed questions, greedy decoding, headless
Chromium WebGPU on an Apple M-series Mac, through this page:

| Model | Download | Right (of 5) | First word, saved model | Notes |
| --- | --- | --- | --- | --- |
| Gemma 3 270M (Q4K) | 419 MB | 2 | 0.07–1.0 s | 7 × 8 = 54; "three fruits are all that are necessary to make a dessert" |
| Qwen 3.5 0.8B (Q4K) | 1156 MB | 5 | 0.10–0.15 s | Canberra right, then invented history past the first sentence; math in `$$…$$` |
| Qwen 3.5 0.8B (Q4K, F32 activations) | 1156 MB | 5 | 0.10–0.12 s | same tokens as the Q4K build |
| Gemma 3 1B (Q4K) | 1045 MB | 0 | — | refused: its hosted manifest lacks required inference fields |

Default: `qwen-3-5-0-8b-q4k-ehaf16`, the smallest model that answered all five
correctly and the catalog's demo-visible Qwen build. The first answer costs
the download (about 7.5–10 minutes on the connection used here); Send says
"Download 1156 MB & answer" before fetching. A model already saved in the
browser stays the default for that visitor. Both Qwen builds and Gemma 3 270M
fix their math at 32-bit in their files, so the 16-bit comparison is hidden
for them, with one line saying why; it appears only for a loaded model whose
files leave precision open.

## Pieces

- `public/shared-run.js`: the saved-run format (`doppler.observatory.run/v1`),
  its validation, forks and comparisons.
- `public/views/`, `public/viz/`: the views and the drawing helpers they share.
  `public/viz/signals.js` holds the signal math.
- `public/runtimes.js`, `config/runtimes.json`, `config/flags.json`: which
  Doppler runtime a page uses (the hosted one, or an opt-in labelled preview).
- `server/api.js`: a local-only gate for uploads, which stay off.

The pages load Doppler's runtime from `/doppler/src/` and the demo's styles and
recorded example from `/doppler/demo/`, so they always match the runtime d4da
hosts.

## Run and check

From this folder, with the repository's dependencies installed:

```sh
npm run dev               # http://127.0.0.1:8791/, runtime from this repository
npm test                  # unit tests
npm run check:workspace   # Explore in a real browser; with a GPU adapter also a live answer, Stop, a fork, a comparison (--no-gpu skips)
npm run check:site        # GPU: Benchmark and its comparison, then Explore, with one run identity
npm run check:benchmark   # GPU: the benchmark itself
npm run check:offline     # GPU: Explore answers with the network cut after one visit
npm run check:resume      # GPU: an interrupted first model download recovers
npm run check:projection  # GPU: layer projection matches recorded tokens
```

`DOPPLER_ROOT=<d4da>/sites/d4da-com/doppler npm run dev` serves the runtime d4da
hosts instead, which is the published arrangement. On macOS the checks start
Chromium with `--enable-unsafe-webgpu --use-angle=metal`; the port is fixed so a
model saved by the browser is found again.

## Publishing

d4da publishes copies with its `scripts/sync-world-observatory.mjs`, which reads
this folder. The preview runtime it copies must be a pinned, released Doppler
commit (set `DOPPLER_WORLD_SOURCE` to a clean checkout of it); the hosted
runtime at `/doppler/` is published separately.

Status: working prototype. A "Passed" benchmark is evidence about one device,
browser and workload, not a published score; nothing is ranked or uploaded.
