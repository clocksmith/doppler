# Doppler Observatory

A page for curious people: ask a question, then pick any word of the answer
and see how it formed inside the model. Published at
`https://d4da.com/observatory/` (`https://d4da.com/doppler/` redirects there).
Not part of the npm package.

## Who it is for

- **For:** curious people, not developers. Owner decision (2026-12-12): asked
  "Who is d4da.com/doppler for?", the owner chose "Curious people": "Keep the
  inside-the-model views as the point; cut model management, benchmark and
  precision to a link." Also in the owner's words: "simplify the UI/UX of
  d4da.com/doppler big time, and consolidate and reuse more code, and define
  the intents better big time."
- **First thing they do:** ask a question (or open the recorded answer), then
  pick a word and look at how it formed.
- **Out of scope, linked instead:** loading and managing models and comparing
  precision ([demo](https://d4da.com/doppler/demo/index.html)); timing a device
  ([Benchmark](public/benchmark.html)).

## Pages

- **Explore** (`/`, `public/index.html`, `public/workspace.js`): a prompt box
  with the answer streaming below (Send becomes Stop); a signal strip
  (surprise, confusion or the labelled top-candidate spread, repetition,
  perplexity with its coverage); the selected word's candidates and branches;
  the inside-the-model views (activity, layer journey, attention, memory,
  gearbox, branches, candidates) behind one switcher and one layer picker; runs
  to open and save; and two-run comparison (first different token, with the
  layer-by-layer numbers in a closed disclosure). Everything follows one shared
  selection (`public/selection.js`). The header menu holds the model, answer
  length and one switch for the larger attention, memory and weights recording;
  a new question records layer outputs and no GPU time. Only views the
  shown run can draw are offered (`availableViews` in `public/shared-run.js`);
  one line names the others and why. Without WebGPU it opens the demo's
  recorded answer, and its 23 MB activity recording on request. Answers live in
  the tab until saved; a saved file includes the prompt and answer. JSON and
  gzip imports run in a cancellable worker, limited to 128 MiB on disk and after
  expansion; a workspace holds up to 64 recordings within a 256 MiB estimated
  budget.
- **Benchmark** (`/benchmark.html`): runs one fixed workload (protocol in
  `config/protocols/device-benchmark.json`) without inspection, and compares
  benchmark results from several devices or runtimes (`public/compare-results.js`).
  Benchmark-result comparison and answer comparison are different operations.

Retired addresses redirect and keep the visitor's query: `explore.html` and
`workspace.html` to `/`, `index-preview.html` to `/` on the preview runtime,
`compare.html` to `benchmark.html#compare`. Explore's retired Time view had no
address; a view remembered from an earlier visit that no longer exists falls
back to the first view the run can draw.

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
