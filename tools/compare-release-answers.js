#!/usr/bin/env node
// Does every model file still answer where the release answers? Each file reads a long prompt and
// answers a few tokens with all GPU features and with subgroups, 16-bit floats or both hidden, in this
// tree and in the release, each in its own process. Exits with 1 where only the release answers.
//   node tools/compare-release-answers.js --release <package directory of the release> \
//     [--tokens 2100] [--answer 8] [--max-gib 6] <model directory>...
import { spawnSync } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const HIDDEN = [[], ['subgroups'], ['shader-f16'], ['shader-f16', 'subgroups']];
const RESULT = 'RELEASE-ANSWERS ';

function forward(target, replaced) {
  return new Proxy(target, {
    get(object, key) {
      if (Object.hasOwn(replaced, key)) return replaced[key];
      const value = Reflect.get(object, key, object);
      return typeof value === 'function' ? value.bind(object) : value;
    },
  });
}

async function answer({ tree, model, hidden, tokens, answers, maxBytes }) {
  const from = (file) => import(pathToFileURL(path.join(tree, file)).href);
  const memory = { live: 0, peak: 0 };
  const report = (outcome, detail) => {
    console.log(RESULT + JSON.stringify({ outcome, detail, peakMiB: Math.round(memory.peak / 2 ** 20) }));
    process.exit(0);
  };
  await (await from('src/tooling/node-webgpu.js')).bootstrapNodeWebGPU();
  const requestAdapter = navigator.gpu.requestAdapter.bind(navigator.gpu);
  navigator.gpu.requestAdapter = async (options) => {
    const adapter = await requestAdapter(options);
    if (!adapter) return adapter;
    return forward(adapter, {
      features: new Set([...adapter.features].filter((name) => !hidden.includes(name))),
      async requestDevice(descriptor) {
        const device = await adapter.requestDevice(descriptor);
        const createBuffer = device.createBuffer.bind(device);
        device.createBuffer = (request) => {
          memory.live += request.size;
          memory.peak = Math.max(memory.peak, memory.live);
          if (memory.live > maxBytes) report('stopped', 'more GPU buffers than allowed');
          const buffer = createBuffer(request);
          const destroy = buffer.destroy.bind(buffer);
          let bytes = request.size;
          buffer.destroy = () => {
            memory.live -= bytes;
            bytes = 0;
            destroy();
          };
          return buffer;
        };
        return device;
      },
    });
  };
  (await from('src/tooling/node-file-fetch.js')).installNodeFileFetchShim();
  await (await from('src/gpu/device.js')).initDevice();
  const { createPipeline } = await from('src/inference/pipelines/text.js');
  const { createNodeFileArtifactStorageContext } = await from('src/storage/artifact-storage-context.js');
  const manifest = JSON.parse(await fs.readFile(path.join(model, 'manifest.json'), 'utf8'));
  const message = (error) => String(error.message).replace(/\s+/g, ' ').slice(0, 240);
  let pipeline;
  try {
    pipeline = await createPipeline(manifest, { runtimeConfig: {}, storage: createNodeFileArtifactStorageContext(pathToFileURL(model).href, manifest) });
  } catch (error) {
    report('does not load', message(error));
  }
  const text = await fs.readFile(path.join(HERE, 'docs/architecture.md'), 'utf8');
  const inputIds = Array.from(pipeline.tokenizer.encode(text)).slice(0, tokens);
  if (inputIds.length !== tokens) throw new Error(`The text has only ${inputIds.length} tokens.`);
  const answered = [];
  try {
    if (manifest.modelType === 'embedding') {
      const { embedding } = await pipeline.embed(pipeline.tokenizer.decode(inputIds), { useChatTemplate: false });
      report('answers', `vector ${Array.from(embedding.slice(0, 4), (value) => value.toFixed(4))}`);
    }
    for await (const token of pipeline.generateTokens('', { inputIds, useChatTemplate: false, maxTokens: answers, temperature: 0 })) answered.push(token);
  } catch (error) {
    report('fails', `after ${answered.length} tokens: ${message(error)}`);
  }
  report('answers', answered.join(','));
}

function run(request) {
  const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), '--child', JSON.stringify(request)],
    { encoding: 'utf8', timeout: 600000, maxBuffer: 2 ** 28 });
  const line = child.stdout?.split('\n').find((text) => text.startsWith(RESULT));
  return line ? JSON.parse(line.slice(RESULT.length))
    : { outcome: 'no result', detail: `exit ${child.status ?? child.signal}: ${child.stderr?.trim().split('\n').find((text) => /Error/.test(text)) ?? ''}`, peakMiB: null };
}

function compare(argv) {
  const options = { release: null, tokens: 2100, answer: 8, 'max-gib': 6 };
  const models = [];
  for (let index = 0; index < argv.length; index += 1) {
    const name = argv[index].replace(/^--/, '');
    if (name === argv[index]) models.push(path.resolve(name));
    else if (Object.hasOwn(options, name)) options[name] = name === 'release' ? path.resolve(argv[index += 1]) : Number(argv[index += 1]);
    else throw new Error(`Unknown flag: ${argv[index]}`);
  }
  if (!options.release || models.length === 0) throw new Error('Name --release <package directory> and at least one model directory.');
  let worse = 0;
  for (const model of models) {
    for (const hidden of HIDDEN) {
      const ask = (tree) => run({ tree, model, hidden, tokens: options.tokens, answers: options.answer, maxBytes: options['max-gib'] * 2 ** 30 });
      const [before, now] = [ask(options.release), ask(HERE)];
      const verdict = before.outcome === 'answers' && now.outcome !== 'answers' ? 'WORSE'
        : before.outcome !== now.outcome ? 'differs' : before.detail === now.detail ? 'same' : 'other text';
      if (verdict === 'WORSE') worse += 1;
      console.log(`${verdict} | ${path.basename(model)} | hidden: ${hidden.join(', ') || 'none'}`);
      for (const [name, result] of [['release', before], ['here', now]]) console.log(`    ${name}: ${result.outcome}, peak ${result.peakMiB} MiB, ${result.detail}`);
    }
  }
  console.log(worse ? `${worse} times only the release answers` : 'compare-release-answers: ok');
  process.exitCode = worse ? 1 : 0;
}

if (process.argv[2] === '--child') await answer(JSON.parse(process.argv[3]));
else compare(process.argv.slice(2));
