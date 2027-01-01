#!/usr/bin/env node
// Does every model file still answer where the release answers? Each file reads a long prompt and
// answers a few tokens with all GPU features and with subgroups, 16-bit floats or both hidden, in this
// tree and in the release, each in its own process. Then this tree reads a prompt that ends just
// before the longest context the loaded model reports, and answers over that end: the answer has to stop
// there with its reason, or the prompt has to be refused with that length. Exits with 1 where only the
// release answers or where the end of the context is an error.
//   node tools/compare-release-answers.js --release <package directory of the release> \
//     [--tokens 2100] [--answer 8] [--max-gib 6] <model directory>...
import { readDocument } from './document-view.js';
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, realpathSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const HIDDEN = [[], ['subgroups'], ['shader-f16'], ['shader-f16', 'subgroups']];
const RESULT = 'RELEASE-ANSWERS ';
// The prompt leaves this many tokens free, and asks for more.
const BEFORE_END = 4;
const OVER_END = 12;

function forward(target, replaced) {
  return new Proxy(target, {
    get(object, key) {
      if (Object.hasOwn(replaced, key)) return replaced[key];
      const value = Reflect.get(object, key, object);
      return typeof value === 'function' ? value.bind(object) : value;
    },
  });
}

async function answer({ tree, model, hidden, tokens, answers, maxBytes, share = null }) {
  const from = (file) => import(pathToFileURL(path.join(tree, file)).href);
  const memory = { live: 0, peak: 0 };
  let context = null;
  const report = (outcome, detail) => {
    console.log(RESULT + JSON.stringify({ outcome, detail, peakMiB: Math.round(memory.peak / 2 ** 20), context, tokens }));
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
  const text = readDocument(path.join(HERE, 'docs/architecture.md'));
  context = Math.min(pipeline.modelConfig.maxSeqLen, pipeline.kvCache?.maxSeqLen ?? Infinity);
  // share: a part of the whole context in place of a number of tokens; the whole of it ends just before.
  if (share !== null) {
    tokens = Math.floor(context * share) - BEFORE_END;
    answers = OVER_END;
  }
  const once = Array.from(pipeline.tokenizer.encode(text));
  const inputIds = Array.from({ length: tokens }, (_, index) => once[index % once.length]);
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
  report('answers', share === null ? answered.join(',') : `${answered.length} tokens, ${pipeline.getStats().stopReason}`);
}

// Just before the end of the context. A file that needs more memory there than allowed is tried shorter.
function runToEnd(request) {
  for (const share of [1, 0.75, 0.5, 0.25]) {
    const result = run({ ...request, share });
    if (result.outcome === 'stopped') continue;
    if (result.outcome === 'does not load') return { verdict: 'does not load', result };
    if (share < 1) return { verdict: result.outcome === 'answers' ? 'not run to its end' : 'WRONG AT THE END', result };
    const stopped = result.outcome === 'answers' && / (context-limit|stop-token|stop-sequence)$/.test(result.detail);
    const refused = result.outcome === 'fails' && result.detail.startsWith('after 0 tokens') && result.detail.includes(String(result.context));
    return { verdict: stopped || refused || result.detail.startsWith('vector') ? 'end ok' : 'WRONG AT THE END', result };
  }
  return { verdict: 'not run to its end', result: { outcome: 'stopped', peakMiB: null, detail: 'more memory than allowed at a quarter of the context' } };
}

function run(request) {
  const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), '--child', JSON.stringify(request)],
    { encoding: 'utf8', timeout: 600000, maxBuffer: 2 ** 28 });
  const line = child.stdout?.split('\n').find((text) => text.startsWith(RESULT));
  return line ? JSON.parse(line.slice(RESULT.length))
    : { outcome: 'no result', detail: `exit ${child.status ?? child.signal}: ${child.stderr?.trim().split('\n').find((text) => /Error/.test(text)) ?? ''}`, peakMiB: null };
}

const versionOf = (directory) => JSON.parse(readFileSync(path.join(directory, 'package.json'), 'utf8')).version;

/** The nearest folder at or above `from` in which `file` exists, or null. */
function above(from, file) {
  for (let directory = from; ; directory = path.dirname(directory)) {
    if (existsSync(path.join(directory, file))) return directory;
    if (directory === path.dirname(directory)) return null;
  }
}

// The webgpu package decides how much memory a run holds, so both sides have to name theirs. With
// DOPPLER_NODE_WEBGPU_MODULE set, both load the module it names and not the package beside them.
function versions(tree) {
  const named = process.env.DOPPLER_NODE_WEBGPU_MODULE?.trim();
  if (named) {
    const file = named.startsWith('file:') ? fileURLToPath(named) : named;
    const home = path.isAbsolute(file) && existsSync(file) ? above(path.dirname(realpathSync(file)), 'package.json') : null;
    return `${versionOf(tree)} with ${home ? `webgpu ${versionOf(home)}, ` : ''}DOPPLER_NODE_WEBGPU_MODULE=${named}`;
  }
  const home = above(realpathSync(tree), 'node_modules/webgpu/package.json');
  return `${versionOf(tree)} with ${home ? `webgpu ${versionOf(path.join(home, 'node_modules/webgpu'))}` : 'no webgpu package'}`;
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
  console.log(`release: ${versions(options.release)} | here: ${versions(HERE)}`);
  let [worse, wrong] = [0, 0];
  for (const model of models) {
    for (const hidden of HIDDEN) {
      const ask = (tree) => run({ tree, model, hidden, tokens: options.tokens, answers: options.answer, maxBytes: options['max-gib'] * 2 ** 30 });
      const [before, now] = [ask(options.release), ask(HERE)];
      const verdict = before.outcome === 'answers' && now.outcome !== 'answers' ? 'WORSE'
        : before.outcome !== now.outcome ? 'differs' : before.detail === now.detail ? 'same' : 'other text';
      if (verdict === 'WORSE') worse += 1;
      console.log(`${verdict} | ${path.basename(model)} | hidden: ${hidden.join(', ') || 'none'}`);
      for (const [name, result] of [['release', before], ['here', now]]) console.log(`    ${name}: ${result.outcome}, peak ${result.peakMiB} MiB, ${result.detail}`);
      const end = runToEnd({ tree: HERE, model, hidden, maxBytes: options['max-gib'] * 2 ** 30 });
      if (end.verdict === 'WRONG AT THE END') wrong += 1;
      console.log(`    ${end.verdict}: ${end.result.tokens} tokens of ${end.result.context}, ${end.result.outcome}, peak ${end.result.peakMiB} MiB, ${end.result.detail}`);
    }
  }
  console.log(worse || wrong ? `${worse} times only the release answers, ${wrong} times an error at the end of the context` : 'compare-release-answers: ok');
  process.exitCode = worse || wrong ? 1 : 0;
}

if (process.argv[2] === '--child') await answer(JSON.parse(process.argv[3]));
else compare(process.argv.slice(2));
