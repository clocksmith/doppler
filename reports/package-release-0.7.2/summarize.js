// Derive means from retained request samples; never select the fastest sample.
import fs from 'node:fs/promises';
const directory = new URL('./benchmarks/', import.meta.url);
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
const timing = samples => ({
  samples: samples.length,
  completeRequestMs: mean(samples.map(sample => sample.completeRequestMs)),
  firstTokenMs: mean(samples.map(sample => sample.firstTokenMs)),
  decodeTokensPerSecond: mean(samples.map(sample => sample.decodeTokensPerSecond)),
  minCompleteMs: Math.min(...samples.map(sample => sample.completeRequestMs)),
  maxCompleteMs: Math.max(...samples.map(sample => sample.completeRequestMs)),
});
const rows = [];
for (const file of (await fs.readdir(directory)).sort()) {
  if (!/^compare_\d+T\d+\.json$/.test(file)) continue;
  const report = JSON.parse(await fs.readFile(new URL(file, directory)));
  const sections = report.sections.compute ?? { warm: report.sections.warm };
  for (const [mode, section] of Object.entries(sections)) {
    if (!section?.doppler?.result) continue;
    const samples = section.doppler.result.metrics.requestTiming.samples;
    rows.push({ file, model: report.dopplerModelId, mode,
      prompt: report.prompt, promptTokens: section.doppler.result.comparisonFingerprint.identity.promptTokenIds.length,
      outputTokens: report.maxTokens,
      pairedComparable: section.pairedComparable,
      invalidReason: section.invalidReason,
      parity: section.outputParity,
      releaseClaimable: report.fairness?.releaseClaimable ?? false,
      doppler: timing(samples.map(sample => ({ completeRequestMs: sample.totalRunMs,
        firstTokenMs: sample.firstTokenMs, decodeTokensPerSecond: sample.decodeTokensPerSec }))),
      transformersjs: timing(section.transformersjs.runs.map(sample => ({
        completeRequestMs: sample.totalMs, firstTokenMs: sample.ttftMs,
        decodeTokensPerSecond: sample.decodeTokensPerSec,
      }))),
    });
  }
}
const native = [];
for (const file of (await fs.readdir(directory)).sort()) {
  if (!file.includes('llamacpp') || !file.endsWith('.json')) continue;
  const report = JSON.parse(await fs.readFile(new URL(file, directory)));
  const samples = report.samples.filter(sample => !sample.warmup);
  native.push({ file, error: report.error ?? null, serverVersion: report.serverVersion,
    exactTokenMatch: samples.every(sample => sample.exactTokenMatch === true),
    ...timing(samples.map(sample => ({ completeRequestMs: sample.completeRequestMs,
      firstTokenMs: sample.firstTokenMs, decodeTokensPerSecond: sample.timings.predicted_per_second }))),
  });
}
const doppler27 = JSON.parse(await fs.readFile(new URL('qwen27-doppler-node.json', directory)));
const onnx27 = JSON.parse(await fs.readFile(new URL('qwen27-onnx-webgpu.json', directory)));
const native27 = JSON.parse(await fs.readFile(new URL('qwen27-llamacpp-vulkan.json', directory)));
const prefix = (a, b) => {
  const position = a.findIndex((token, i) => token !== b[i]);
  return position < 0 ? Math.min(a.length, b.length) : position;
};
const dopplerRuns = doppler27.samples.filter(sample => !sample.warmup);
const onnxRuns = onnx27.samples.filter(sample => !sample.warmup);
const nativeRuns = native27.samples.filter(sample => !sample.warmup);
const expectedRuns = doppler27.contract.runs;
if (!Number.isSafeInteger(expectedRuns) || expectedRuns < 1 ||
    [dopplerRuns, onnxRuns, nativeRuns].some(runs => runs.length !== expectedRuns)) {
  throw new Error(`Expected ${expectedRuns} timed 27B requests per runtime. Found Doppler ${dopplerRuns.length}, ONNX ${onnxRuns.length}, llama.cpp ${nativeRuns.length}.`);
}
const promptIds = JSON.stringify(doppler27.contract.inputTokenIds);
const nativeInputMatches = promptIds === JSON.stringify(native27.inputTokenIds);
const timedTokenComparisons = dopplerRuns.map((sample, i) => {
  const dopplerIds = sample.evidence.tokenIds;
  const onnxIds = onnxRuns[i].generatedIds;
  const nativeIds = nativeRuns[i].tokens;
  return {
    run: i + 1,
    inputTokensMatch: nativeInputMatches && promptIds === JSON.stringify(onnxRuns[i].inputIds),
    outputTokens: { doppler: dopplerIds.length, native: nativeIds.length, onnx: onnxIds.length },
    dopplerNativeMatchingPrefix: prefix(dopplerIds, nativeIds),
    dopplerOnnxMatchingPrefix: prefix(dopplerIds, onnxIds),
  };
});
const largeModel = {
  inputTokensMatch: timedTokenComparisons.every(run => run.inputTokensMatch),
  // The aggregate prefix is the smallest matching prefix across the timed pairs.
  dopplerNativeMatchingPrefix: Math.min(...timedTokenComparisons.map(run => run.dopplerNativeMatchingPrefix)),
  dopplerOnnxMatchingPrefix: Math.min(...timedTokenComparisons.map(run => run.dopplerOnnxMatchingPrefix)),
  timedTokenComparisons,
  doppler: timing(dopplerRuns.map(sample => ({
    completeRequestMs: sample.completeRequestMs, firstTokenMs: sample.evidence.stats.ttftMs,
    decodeTokensPerSecond: (sample.evidence.tokenIds.length - 1) * 1000 / sample.evidence.stats.decodeTimeMs,
  }))),
  onnx: timing(onnxRuns.map(sample => ({
    completeRequestMs: sample.elapsedMs, firstTokenMs: sample.firstTokenMs,
    decodeTokensPerSecond: sample.tokensPerSecondAfterFirst,
  }))),
  claimBoundary: 'Doppler Node/WebGPU, ONNX browser/WebGPU, llama.cpp Vulkan; different quantized artifacts. Short-prompt evidence only; no Flash-Next qualification.',
};
await fs.writeFile(new URL('./summary.json', import.meta.url), `${JSON.stringify({
  schema: 'doppler.release-comparison-summary/v1', statistic: 'arithmetic mean of all timed samples; no outlier removal',
  rows, native, largeModel,
}, null, 2)}\n`);
console.log(JSON.stringify({ browserPairs: rows.length, nativeRuns: native.length, largeModel }));
