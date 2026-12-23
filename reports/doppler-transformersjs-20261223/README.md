# DopplerX 0.2.15 and Transformers.js 4.3.2, text generation, 2026-12-23

`compare.js` installs both packages into an empty folder, opens each in its own tab of one Chrome, and takes turns.
Apple M3, Chrome, medians of 7 rounds, greedy, 48 tokens out, the same input token ids in both.

- Doppler: `qwen-3-5-0-8b-text-q4k-af32` (Q4_K, 436 MB of weights).
- Transformers.js: `onnx-community/Qwen3.5-0.8B-ONNX-OPT`, q4f16 (583 MB of weights for text).

## Package built from source, before release (`prerelease.json`)

| Tokens in | First token, ms | Decode, tok/s | 48-token answer, ms |
| ---: | --- | --- | --- |
| 23 | 62 and 66 | 102.7 and 48.8 | 522 and 1,034 |
| 186 | 191 and 173 | 97.8 and 48.3 | 670 and 1,163 |
| 551 | 478 and 459 | 87.9 and 44.3 | 1,011 and 1,509 |

Each cell is Doppler, then Transformers.js.

## Read with care

- The two 4-bit formats differ, and answer quality was not scored against Transformers.js. Against
  `qwen-3-5-0-8b-q4k-ehaf16`, the new file gives the same top next token on 48 of 48 prompts, mean KL 0.0016.
- One computer and one browser.
- The word table needs a 143 MB storage buffer binding. A device limited to 128 MB is refused with an error.

## Repeat it

```sh
node reports/doppler-transformersjs-20261223/compare.js --dir <empty folder> --out <results.json>
```
