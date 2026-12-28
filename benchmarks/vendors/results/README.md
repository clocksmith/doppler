Normalized comparison result files are written here by `tools/compare-engines.js`.

- `results/*.json` are usually generated artifacts; some compare-result JSON files may be committed here when they are part of published evidence.
- Committed benchmark evidence JSON fixtures live under `benchmarks/vendors/fixtures/`.
- Committed charts (`*.svg`) may be kept here for README/docs snapshots.
- A result whose file name starts with `superseded_` is kept as history and read by no generator: the model file it measured computed something else than the current one. `superseded_embedding_compare_google-embeddinggemma-300m-q4k-ehf16-af32_20260704T154500.json` was measured with the wrong layers as global and without the window.
