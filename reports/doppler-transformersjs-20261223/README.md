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

## Published packages from npm (`npm-1.json`, `npm-2.json`)

Both packages came from npm and both models from Hugging Face, by name. Two runs of 7 rounds on the same computer
while it was busy with other work, and both engines were slower than in the run above.

| Run | Tokens in | First token, ms | Decode, tok/s | 48-token answer, ms |
| ---: | ---: | --- | --- | --- |
| 1 | 23 | 147 and 129 | 50.1 and 19.8 | 1,157 and 2,445 |
| 1 | 186 | 436 and 248 | 52.7 and 21.8 | 1,316 and 2,427 |
| 1 | 551 | 1,274 and 940 | 68.2 and 19.8 | 1,906 and 3,515 |
| 2 | 23 | 106 and 72 | 52.5 and 22.8 | 1,004 and 2,210 |
| 2 | 186 | 435 and 264 | 53.0 and 22.3 | 1,280 and 2,375 |
| 2 | 551 | 1,174 and 785 | 71.5 and 24.1 | 1,915 and 2,895 |

Each cell is Doppler, then Transformers.js. Doppler gave the full answer sooner in all 42 paired answers. Its median first
token was later at every length. Each engine wrote the same text as in the run above.

- Run 1: a training job was using the GPU, at about 87-94% when checked just after the run.
- Run 2: that job was paused. Shortly after the run macOS reported thermal pressure level 1 on this fanless laptop.
- The cause of the slowdown is not established, and an idle-machine run of the npm package has not been made.

## Read with care

- The two 4-bit formats differ, and answer quality was not scored against Transformers.js. Against
  `qwen-3-5-0-8b-q4k-ehaf16`, the new file gives the same top next token on 48 of 48 prompts, mean KL 0.0016.
- One computer and one browser.
- The word table needs a 143 MB storage buffer binding. A device limited to 128 MB is refused with an error.

## Repeat it

```sh
node reports/doppler-transformersjs-20261223/compare.js --dir <empty folder> --out <results.json>
```
