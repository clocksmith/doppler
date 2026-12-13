# demo/

Doppler's demo page is retired (owner, 2026-12-13: "yes I'd rather have a
single page, defaulting to the simplest demo that we will tune"). The one page
is [observatory/](../observatory/README.md); `demo/index.html` redirects there
(`/observatory/#model`).

What stays here is what that page, and d4da's hosted copy, load from this
folder:

- `styles/`, `ui/styles/`, `ui/token-inspector/styles.css`, `favicon.svg` and
  `assets/pwa/` icons: the page's shared styles and icons.
- `data/sample-inspection.js`, `assets/activity-example.json(.gz)`: the recorded
  answer and its 15 MB activity recording, opened without WebGPU. Both come from
  one run of `observatory/scripts/record-example.js`.
- `ui/recording-import.js` and its worker, `ui/activation-grid/recording-codec.js`
  and `config.json`: reading saved and recorded runs within size limits.
- `generated-shell-manifest.js` and `generated-shell-budget.json`: what the page
  keeps for offline use from `src/` and this folder (`npm run demo:shell:generate`,
  checked by `npm run demo:shell:check`).
- `sw.js`: the retired demo's worker. Browsers that installed the old page still
  update from this address; this version clears the old page's kept files and
  unregisters itself.
- `data/f16-precision-collapse/`, `data/kernel-path-builder-*`: recorded evidence
  that tests and docs cite.

`npm run demo:reachability:check` fails if JavaScript here is not reached from
those entry points. `npm run test:demo:contract` and `test:demo:hardware` now run
the one page's browser checks (`check:workspace --no-gpu` and `check:offline`).
