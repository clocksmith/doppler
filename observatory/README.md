# Doppler: the one page

Doppler's single public web page: ask a small model that runs in the browser,
then look at how its answer formed. Published at `https://d4da.com/observatory/`;
`https://d4da.com/doppler/` and the demo's old address
`https://d4da.com/doppler/demo/index.html` lead here. Not part of the npm
package.

## Who it is for

- **Owner decision (2026-12-13), current:** "yes I'd rather have a single page,
  defaulting to the simplest demo that we will tune". One page replaces the
  Observatory and the demo; its first view is the simplest demo, and the owner
  tunes it from there.
- **Owner rule (2026-12-13), over the wording choices below:** "too txt heavy
  again, show, dont tell", and: "the EXAMPLE words are fine, the tokens and
  probabilities are fine, use REAL term like perplexity". So: no captions,
  hints or explaining sentences around the example. A picture, its number, the
  real term and a colour key carry it; what a term means is in Terms or a hover.
  `check:workspace` fails above 60 words around the example on a first visit, numbers aside.
- **Owner decisions (2026-12-13), each chosen from offered options:**
  - What a first-time visitor sees: "Recorded answer first". The recorded
    answer is on screen and clickable when the page opens, under the prompt;
    running the model themselves is the second step.
  - What a visitor should come away believing: "Both, in that order": a model
    ran on my device, then I saw how an answer forms.
  - How technical Look inside is: "Plain first". Methods, run IDs, saving and
    comparing sit behind one Details switch.
  - What the page asks next: "Install the library". One line for developers:
    what Doppler is, the npm install command and links to the docs.
- **Owner decision (2026-12-13, later):** "yes, move Confusion (with the top-2
  near-tie example) into plain view; only bring perplexity out if it's labeled
  as effective branching/confidence rather than accuracy." Since
  then the plain view says Entropy, its real name; the close call stays apart
  from it; and perplexity is a number whose hover and Terms entry say
  confidence, not accuracy.
- **Superseded (2026-12-12):** asked "Who is d4da.com/doppler for?", the owner
  chose "Curious people": "Keep the inside-the-model views as the point; cut
  model management, benchmark and precision to a link." Model management and
  precision are back on this page, behind the Model chip, by the 2026-12-13
  decision. Still in force from that day: "simplify the UI/UX of
  d4da.com/doppler big time, and consolidate and reuse more code, and define the
  intents better big time."
- **First thing a visitor does:** pick a word of the recorded answer, or type a
  question and press Send. The model is already chosen (Qwen 3.5 0.8B
  text, or a model already saved in this browser), and the Send button names the download
  size before anything is fetched. Every other action that would download a
  model (trying another word of the recorded answer, projecting layers,
  recording again) asks first, naming the size.

## The page

- **First view** (`/`, `public/index.html`, `public/workspace.js`): what this
  is in one line, the prompt box, Send (it becomes Stop while an answer
  streams), the Model chip, the recorded answer with its pictures already drawn
  (Look inside is open, its least likely token picked), and `npm install
  dopplerx` with Docs. Under an answer a tag says where it came from:
  "Recorded", "On this device" or "Branch", with the model's name, beside the
  underline's colour key. After the visitor's own answer, Recorded answer leads
  back.
- **Answer** (`public/viz/answer-text.js`): the model's markdown (bold, italic,
  code, lists, headings, line breaks) is drawn as formatted text, and every token
  stays one underlined, clickable word. Answers stop at 256 tokens by default
  (up to 1024); one that reaches the limit says "Stopped at 256 tokens"
  with Continue, which asks again with twice the length.
- **Model chip** (the panel under the prompt): which model answers next, with its
  download size or "saved on this device"; the models saved in this browser,
  each with Remove; answer length; one switch for the larger attention, memory
  and weights recording; **Compare 32-bit and 16-bit math** (shown only when the loaded model's files
  leave precision open), which answers the
  prompt as usual and again on a second copy of the model loaded with
  `profiles/demo-f16-comparison`, then opens the two-run comparison; and the
  link to Benchmark. `#model` opens the page with this panel open.
- **Look inside** (open under an answer; Hide closes it): the
  closest call, when the two likeliest tokens were within 10 points; one plot
  of surprise (bars), entropy (marks) and perplexity (a line)
  (`public/viz/signal-plot.js`). All three share one scale in nats, because
  perplexity is e to the average surprise: the line is the running average, and
  the right edge names the same heights as perplexity, ending at the whole
  answer's; the picked
  token's alternatives as a ribbon, where picking another shows the answer that
  follows from it; and three views: Activity, Attention (the prompt as one
  entry, then the answer's tokens) and Branches. The answer, the plot and the
  map all pick tokens. The recorded answer's map and attention are drawn at once
  from `public/example-preview.js`, 6 KB taken from its recording by
  `scripts/example-preview.js`; one button opens the recording itself, for every
  layer's values. Attention covers 6 of the model's 24 layers.
- **Details** (one switch beside Look inside, remembered in the
  browser): a row of bars per signal, each on its own scale (surprise,
  entropy or the labelled top-candidate spread, perplexity so far, repetition),
  and perplexity with its coverage; the
  candidate table with provenance marks; every view (also Layer journey,
  Memory, Gearbox and Candidates) with its layer and head pickers and exact
  method notes; token numbers, run IDs and model IDs;
  runs to open and save, with the unsaved-work warnings; and two-run comparison
  (first different token, with the layer-by-layer numbers in a closed
  disclosure). The 16-bit comparison turns the switch on, since its result is a
  comparison. Everything follows one shared selection (`public/selection.js`). A new question records layer outputs and
  no GPU time. Only views the shown run can draw are offered (`availableViews`
  in `public/shared-run.js`); one line names the others and why. The
  recorded answer's 15 MB activity recording opens on request; without WebGPU
  the recorded answer is all the page can show. Answers live in the tab until saved; a saved file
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

Owner's brief (2026-12-13): clearly correct, readable answers at the smallest
download. Each row is five fixed questions, greedy decoding, headless Chromium
WebGPU on an Apple M-series Mac, through this page. The first four rows are from
2026-12-13; the last is from 2026-12-23 with its own five questions (7 × 8, the
capital of Australia, three fruits, why the sky is blue, the planet closest to
the Sun), so its count does not rank it against the others.

| Model | Download | Right (of 5) | First word, saved model | Notes |
| --- | --- | --- | --- | --- |
| Gemma 3 270M (Q4K) | 419 MB | 2 | 0.07–1.0 s | 7 × 8 = 54; "three fruits are all that are necessary to make a dessert" |
| Qwen 3.5 0.8B (Q4K) | 1156 MB | 5 | 0.10–0.15 s | Canberra right, then invented history past the first sentence; math in `$$…$$` |
| Qwen 3.5 0.8B (Q4K, F32 activations) | 1156 MB | 5 | 0.10–0.12 s | same tokens as the Q4K build |
| Gemma 3 1B (Q4K) | 1045 MB | 0 | — | refused: its hosted manifest lacks required inference fields |
| Qwen 3.5 0.8B text (Q4K) | 446 MB | 5 | 0.13–0.17 s | same checkpoint, one Q4K word table instead of F16 embeddings and a separate head; right first sentences, then invented facts about Canberra and Mercury |

Default: `qwen-3-5-0-8b-text-q4k-af32` (`FIRST_MODEL` in `public/runtimes.js`).
Send says "Download 446 MB & answer" before fetching. A model already saved in
the browser stays the default for that visitor. The model needs a GPU that
allows a 143,032,320-byte storage buffer binding; on a GPU that allows less, the
page starts with Gemma 3 270M, chosen before any download. These models fix
their math at 32-bit in their files, so the 16-bit comparison is hidden for
them, with one line saying why; it appears only for a loaded model whose files
leave precision open.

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
npm run check:workspace   # the page in a real browser: first view, pictures before words, Details; with a GPU adapter also a live answer, Stop, a fork, a comparison (--no-gpu skips)
npm run record:example -- --write  # GPU: records again the answer the page opens with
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
