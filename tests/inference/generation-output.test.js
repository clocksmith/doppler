import assert from 'node:assert/strict';
import { BundledTokenizer } from '../../src/inference/tokenizers/bundled.js';
import { createGenerationOutputDecoder, decodeGenerationOutput, decodeGenerationStream } from '../../src/inference/generation-output.js';
import { validateReasoningOutput } from '../../src/config/reasoning-output.js';
import { createCapsuleOperationAdapters } from '../../src/client/runtime/capsule-operation-adapters.js';
import { PipelineGenerator } from "../../src/inference/pipelines/text/generator/generator.js";
import { matchesStopSequence } from "../../src/inference/pipelines/text/generator/sampling/stopping.js";
import { createModelHandle } from '../../src/client/model-host/model-session.js';
import { formatChatMessages, supportsChatTemplateThinking, THINKING_PROMPT_CONTRACTS } from '../../src/inference/pipelines/text/generator/request/chat-format.js';
import { resolveEffectiveThinking, resolvePromptInput } from '../../src/inference/pipelines/text/generator/request/prompt-input.js';

const tokenizer = new BundledTokenizer({ vocabSize: 0, deferSpecialTokens: true, addBosToken: false, addEosToken: false });
const markers = ['<think>', '</think>', '<eos>'];
tokenizer.load({ model: { type: 'BPE', vocab: {
  ...Object.fromEntries(Array.from({ length: 256 }, (_, i) => [`<0x${i.toString(16).padStart(2, '0')}>`, i])),
  ...Object.fromEntries(markers.map((text, i) => [text, 256 + i])),
}, merges: [], byte_fallback: true }, pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false },
added_tokens: markers.map((content, i) => ({ id: 256 + i, content, special: true })) });
const contract = { schema: 'doppler.reasoning-output/v1', openingToken: { id: 256, text: '<think>' },
  closingToken: { id: 257, text: '</think>' } };
const bytes = text => [...new TextEncoder().encode(text)];
const ids = [256, ...bytes('private 🧑🏽‍💻'), 257, ...bytes('Yes 🌍'), 258];
const decoder = () => createGenerationOutputDecoder(tokenizer, contract, [258]);
const expected = 'Yes 🌍';
// Same-policy forks preserve hidden reasoning, partial bytes and counters.
const forkParent = decoder();
for (const token of [256, ...bytes('private'), 257, 0xe2, 0x82]) forkParent.push(token);
const forkSnapshot = forkParent.snapshot();
const forkChild = forkParent.clone();
assert.equal(forkChild.push(0xac), '€');
assert.deepEqual(forkParent.snapshot(), forkSnapshot);
assert.equal(forkParent.push(0xac), '€');
assert.deepEqual(forkParent.snapshot(), forkChild.snapshot());
assert.equal(forkChild.finish({ stopReason: 'max-tokens' }), '');
assert.equal(forkParent.finish({ stopReason: 'max-tokens' }), '');
assert.equal(decodeGenerationOutput(tokenizer, contract, [258], ids), expected);
assert.equal(matchesStopSequence(tokenizer, [256, ...bytes('secretSTOP')], 0, ['STOP'], contract), false);
assert.equal(matchesStopSequence(tokenizer, [256, 65, 257, ...bytes('finalSTOP')], 0, ['STOP'], contract), true);
for (const disabled of [undefined, null]) {
  assert.equal(decodeGenerationOutput(tokenizer, disabled, [258], ids), tokenizer.decode(ids, true, false));
}
const a = decoder(), b = decoder();
let output = '';
for (let i = 0; i < ids.length; i++) {
  output += a.push(ids[i]);
  assert.equal(a.getUsage().rawCharacters, tokenizer.decode(ids.slice(0, i + 1), false, false).length);
  b.push(ids[i]);
}
assert.equal(output + a.finish(), expected);
assert.equal(b.finish(), '');
assert.equal(a.getUsage().rawTokens, ids.length);
assert.equal(a.getUsage().finalCharacters, expected.length);
assert.equal(a.getUsage().rawCharacters, tokenizer.decode(ids, false, false).length);
for (const invalid of [[65], [256, 258], [256, 256], [256, 257, 257], [256], [256, 257, 258],
  [256, 257, 32, 258], [256, 257, 10, 258]]) {
  assert.throws(() => decodeGenerationOutput(tokenizer, contract, [258], invalid),
    error => error.code === 'DOPPLER_GENERATION_OUTPUT_INVALID');
}
assert.equal(decodeGenerationOutput(tokenizer, contract, [258], [256, 257, ...bytes('\n Yes\n'), 258]), '\n Yes\n');
for (const invalid of [{ ...contract, extra: true }, { ...contract, schema: 'unknown' },
  { ...contract, closingToken: contract.openingToken }, { ...contract, openingToken: { id: -1, text: 'x' } }]) {
  assert.throws(() => validateReasoningOutput(invalid));
}
assert.throws(() => createGenerationOutputDecoder(tokenizer, { ...contract, closingToken: { id: 257, text: 'wrong' } }, []), /markers/);
assert.throws(() => createGenerationOutputDecoder(tokenizer, contract, [257]), /stop/);
assert.throws(() => createGenerationOutputDecoder({ decode: tokenizer.decode.bind(tokenizer) }, contract, []), /raw incremental/);

// Cancellation discards incomplete reasoning, retaining the actual abort cause.
let settled = 0;
async function* raw(values) { try { yield* values; } finally { settled++; } }
const abort = new AbortController();
const cancelled = decoder();
const stream = decodeGenerationStream(raw([256, 65]), cancelled,
  { signal: abort.signal, onToken() { abort.abort(new Error('cancelled by caller')); } });
await assert.rejects(stream.next(), /cancelled by caller/);
assert.equal(cancelled.getUsage().state, 'reasoning');
assert.equal(settled, 1);
assert.deepEqual(await Array.fromAsync(decodeGenerationStream(raw(ids), decoder())), ['Y', 'e', 's', ' ', '🌍']);

// Existing Capsule v1/v2 formats expose identical final text and all raw IDs.
for (const version of [1, 2]) {
  const program = { createIncrementalDecoder: decoder, getTokenContract: () => ({ reasoningOutput: contract }),
    decodeTokens() { throw new Error('must use stateful output decoding'); } };
  const adapters = createCapsuleOperationAdapters({ program, generate: () => raw(ids) });
  const iterator = adapters.generate.execute({ schema: `doppler.capsule-operation-request/v${version}`, input: {}, options: {} },
    new AbortController().signal);
  let final;
  while (true) { const item = await iterator.next(); if (item.done) { final = item.value; break; }
    assert(!JSON.stringify(item.value).includes('private'));
  }
  assert.equal(final.text, expected); assert.deepEqual(final.tokenIds, ids);
  const controller = new AbortController();
  const stopped = adapters.generate.execute({ schema: `doppler.capsule-operation-request/v${version}`, input: {}, options: {} }, controller.signal);
  await stopped.next(); controller.abort(new Error('explicit cancellation'));
  await assert.rejects(stopped.next(), /explicit cancellation/);
}

const pipeline = Object.create(PipelineGenerator.prototype);
pipeline._state = { isLoaded: true, stats: {}, tokenizer, modelConfig: { reasoningOutput: contract, stopTokenIds: [258] } };
pipeline._generateTokensInternal = (prompt, options, mode) => {
  assert.equal(mode, 'token'); return raw(ids);
};
assert.equal((await Array.fromAsync(pipeline.generate('prompt'))).join(''), expected);
assert.equal(pipeline._state.stats.outputUsage.rawTokens, ids.length);
assert.deepEqual(await Array.fromAsync(pipeline.generateTokens('prompt')), ids, 'raw token API retains reasoning IDs');
const retainedUsage = pipeline._state.stats.outputUsage;
pipeline._generateTokensInternal = async function* () { throw new Error('Generation already in progress'); };
await assert.rejects(pipeline.generate('other prompt').next(), /already in progress/);
assert.equal(pipeline._state.stats.outputUsage, retainedUsage, 'Rejected concurrent calls cannot replace active usage');
const handle = createModelHandle({ tokenizer, modelConfig: { reasoningOutput: contract, stopTokenIds: [258] },
  manifest: { inference: { output: { reasoningOutput: contract } } } }, { modelId: 'fixture' });
assert.equal(handle.advanced.decodeTokenIds([256, 65]), '');
assert.equal(handle.advanced.decodeTokenIds(ids), expected);
const handleDecoder = handle.advanced.createIncrementalDecoder();
assert.equal(ids.map(id => handleDecoder.push(id)).join('') + handleDecoder.finish(), expected);
for (const stopReason of ['max-tokens', 'context-limit', 'stop-sequence']) {
  const partial = decoder(); partial.push(256); partial.push(65);
  assert.equal(partial.finish({ stopReason }), '');
  assert.equal(partial.getUsage().state, 'truncated');
  assert.equal(partial.getUsage().rawTokens, 2);
}
// Plain public text generation must buffer split UTF-8, just like reasoning output.
for (const reasoningOutput of [null, undefined]) {
  pipeline._state = { isLoaded: true, stats: {}, tokenizer, modelConfig: { reasoningOutput, stopTokenIds: [258] } };
  const plainIds = [...bytes('Hello 🌍 café 世界'), 258];
  pipeline._generateTokensInternal = (prompt, options, mode) => {
    assert.equal(mode, 'token');
    assert.equal(options.onToken, undefined, 'Only the output decoder owns text callbacks');
    return raw(plainIds);
  };
  const seen = [];
  const chunks = await Array.fromAsync(pipeline.generate('prompt', { onToken: (id, text) => seen.push({ id, text }) }));
  assert.equal(chunks.join(''), 'Hello 🌍 café 世界');
  assert(!chunks.some(chunk => chunk.includes('�')));
  assert.deepEqual(seen.map(item => item.id), plainIds);
  assert.equal(seen.map(item => item.text).join(''), chunks.join(''));
  assert.deepEqual(await Array.fromAsync(pipeline.generateTokens('prompt')), plainIds);
  // Each request gets fresh decoder state; an incomplete prior request cannot leak.
  pipeline._generateTokensInternal = () => raw([0xf0, 0x9f]);
  assert.equal((await Array.fromAsync(pipeline.generate('truncated'))).join(''), '�');
  pipeline._generateTokensInternal = () => raw(bytes('OK'));
  assert.equal((await Array.fromAsync(pipeline.generate('next'))).join(''), 'OK');
  const controller = new AbortController();
  pipeline._generateTokensInternal = () => raw(bytes('🌍'));
  const before = settled;
  await assert.rejects(async () => Array.fromAsync(pipeline.generate('cancel', {
    signal: controller.signal, onToken() { controller.abort(new Error('stop incomplete character')); },
  })), /stop incomplete character/);
  assert.equal(settled, before + 1, 'Cancellation closes the token stream');
}

// Phase detection covers generated <think>, prompt-opened <think>, closed-prompt thinking=false, and non-reasoning models.
{
  const phases = [];
  const d = createGenerationOutputDecoder(tokenizer, contract, [258], { onPhase: p => phases.push(p) });
  let text = '';
  for (const id of ids) text += d.push(id);
  text += d.finish();
  assert.equal(text, expected);
  assert.deepEqual(phases, ['thinking', 'writing'], 'generated <think>...</think> emits thinking then writing');
}

// Qwen prompt-opened <think>: opening marker lives in the prompt, so generated tokens start inside reasoning.
{
  const promptWithOpenThink = [...bytes('<|im_start|>assistant\n'), 256, ...bytes('\n')];
  const generatedAfterPromptOpen = [...bytes('hidden chain of thought'), 257, ...bytes('Final answer'), 258];
  const phases = [];
  const d = createGenerationOutputDecoder(tokenizer, contract, [258], {
    promptTokenIds: promptWithOpenThink,
    onPhase: p => phases.push(p),
  });
  assert.deepEqual(phases, ['thinking'], 'prompt-opened <think> starts in thinking immediately');
  let out = '';
  for (const id of generatedAfterPromptOpen) out += d.push(id);
  out += d.finish();
  assert.equal(out, 'Final answer');
  assert(!out.includes('hidden') && !out.includes('<think>') && !out.includes('</think>'));
  assert.deepEqual(phases, ['thinking', 'writing']);
  assert.equal(decodeGenerationOutput(tokenizer, contract, [258], generatedAfterPromptOpen, true, null,
    { promptTokenIds: promptWithOpenThink }), 'Final answer');
  // Stop-sequence matching also ignores prompt-opened reasoning text until after </think>.
  assert.equal(matchesStopSequence(tokenizer, [...promptWithOpenThink, ...bytes('hiddenSTOP')],
    promptWithOpenThink.length, ['STOP'], contract), false);
  assert.equal(matchesStopSequence(tokenizer, [...promptWithOpenThink, ...bytes('hidden'), 257, ...bytes('visibleSTOP')],
    promptWithOpenThink.length, ['STOP'], contract), true);
}

// Qwen thinking-disabled prompt (<think>\n\n</think>\n\n): starts directly in final without emitting thinking.
{
  const promptClosedThink = [...bytes('<|im_start|>assistant\n'), 256, ...bytes('\n\n'), 257, ...bytes('\n\n')];
  const generatedDirect = [...bytes('Direct answer'), 258];
  const phases = [];
  const d = createGenerationOutputDecoder(tokenizer, contract, [258], {
    promptTokenIds: promptClosedThink,
    onPhase: p => phases.push(p),
  });
  let out = '';
  for (const id of generatedDirect) out += d.push(id);
  out += d.finish();
  assert.equal(out, 'Direct answer');
  assert.deepEqual(phases, ['writing'], 'closed prompt never pretends to think');
}

// PipelineGenerator.generate surfaces preparing -> thinking -> writing via configurePrompt on prompt-opened <think>.
{
  const promptWithOpenThink = [...bytes('<|im_start|>assistant\n'), 256, ...bytes('\n')];
  const generatedAfterPromptOpen = [...bytes('secret reasoning'), 257, ...bytes('Visible'), 258];
  const phases = [];
  pipeline._state = { isLoaded: true, stats: {}, tokenizer, modelConfig: { reasoningOutput: contract, stopTokenIds: [258] } };
  pipeline._generateTokensInternal = async function* (_prompt, options) {
    options._onPrefillStart?.();
    options._onPromptTokenIds?.(promptWithOpenThink);
    yield* generatedAfterPromptOpen;
  };
  const chunks = await Array.fromAsync(pipeline.generate('prompt', { onPhase: p => phases.push(p) }));
  assert.equal(chunks.join(''), 'Visible');
  assert.deepEqual(phases, ['preparing', 'thinking', 'writing']);
}

// Non-reasoning model emits preparing -> writing and never thinking.
{
  const phases = [];
  pipeline._state = { isLoaded: true, stats: {}, tokenizer, modelConfig: { reasoningOutput: null, stopTokenIds: [258] } };
  pipeline._generateTokensInternal = async function* (_prompt, options) {
    options._onPrefillStart?.();
    options._onPromptTokenIds?.(bytes('hello'));
    yield* [...bytes('Plain'), 258];
  };
  const chunks = await Array.fromAsync(pipeline.generate('prompt', { onPhase: p => phases.push(p) }));
  assert.equal(chunks.join(''), 'Plain');
  assert.deepEqual(phases, ['preparing', 'writing']);
}

// Inkling 2 forces the answer block open when thinking is off, and lets the model
// open its own response block when thinking is explicitly enabled.
{
  assert.deepEqual(Object.keys(THINKING_PROMPT_CONTRACTS).sort(), ['gemma4', 'glmocr', 'inkling2', 'qwen']);
  assert.equal(supportsChatTemplateThinking('inkling2'), true);
  assert.equal(supportsChatTemplateThinking('qwen'), true);
  assert.equal(supportsChatTemplateThinking('llama3'), false);
  assert.equal(supportsChatTemplateThinking(null), false);
  const inklingState = { modelConfig: { chatTemplateType: 'inkling2', chatTemplateThinking: false } };
  assert.equal(resolveEffectiveThinking(inklingState.modelConfig, true, undefined), false);
  assert.equal(resolveEffectiveThinking(inklingState.modelConfig, true, true), true);
  assert.equal(resolveEffectiveThinking(inklingState.modelConfig, true, false), false);
  assert.ok(resolvePromptInput(inklingState, 'Hi', true, 'test', true).includes('Thinking effort level: 0.9'));
  assert.ok(resolvePromptInput(inklingState, 'Hi', true, 'test', false).endsWith('<|message_model|><|content_text|>'));
  assert.throws(
    () => resolvePromptInput({ modelConfig: { chatTemplateType: 'llama3' } }, 'Hi', true, 'test', true),
    /does not support per-request thinking/
  );
  const messages = [
    { role: 'system', content: 'Be concise.' },
    { role: 'user', content: 'First?' },
    { role: 'assistant', content: 'One.' },
    { role: 'user', content: 'Next?' },
  ];
  const promptOff = formatChatMessages(messages, 'inkling2');
  assert.equal(promptOff, '<|message_system|><|content_text|>Be concise.<|end_message|>'
    + '<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>'
    + '<|message_user|><|content_text|>First?<|end_message|>'
    + '<|message_model|><|content_text|>One.<|end_message|><|content_model_end_sampling|>'
    + '<|message_user|><|content_text|>Next?<|end_message|>'
    + '<|message_model|><|content_text|>');
  assert.equal(formatChatMessages(messages, 'inkling2', { thinking: false }), promptOff);
  const promptOn = formatChatMessages(messages, 'inkling2', { thinking: true });
  assert.equal(promptOn, '<|message_system|><|content_text|>Be concise.<|end_message|>'
    + '<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>'
    + '<|message_user|><|content_text|>First?<|end_message|>'
    + '<|message_model|><|content_text|>One.<|end_message|><|content_model_end_sampling|>'
    + '<|message_user|><|content_text|>Next?<|end_message|>');
  const inklingMarkers = {
    200001: '<|message_model|>', 200004: '<|content_text|>',
    200006: '<|content_model_end_sampling|>', 200008: '<|content_thinking|>',
    200010: '<|end_message|>',
  };
  const inklingTokenizer = {
    decode: ([id]) => inklingMarkers[id],
    createIncrementalDecoder: () => tokenizer.createIncrementalDecoder(),
  };
  const phases = [];
  pipeline._state = { isLoaded: true, stats: {}, tokenizer: inklingTokenizer,
    modelConfig: { chatTemplateType: 'inkling2', stopTokenIds: [200006] } };
  pipeline._generateTokensInternal = async function* (_prompt, options) {
    options._onPrefillStart?.();
    yield* [200001, 200008, ...bytes('hidden'), 200010,
      200001, 200004, ...bytes('19 🌍'), 200010, 200006];
  };
  const chunks = await Array.fromAsync(pipeline.generate('prompt', {
    useChatTemplate: true, onPhase: phase => phases.push(phase),
  }));
  assert.equal(chunks.join(''), '19 🌍');
  assert.deepEqual(phases, ['preparing', 'thinking', 'writing']);

  // Prefilled <|message_model|><|content_text|> starts directly in text mode and suppresses late thinking blocks.
  const prefillPhases = [];
  let prefillThinking = '';
  pipeline._generateTokensInternal = async function* (_prompt, options) {
    options._onPrefillStart?.();
    options._onPromptTokenIds?.([10, 20, 200001, 200004]);
    yield* [...bytes('1. Pulp Fiction'), 200010, 200006];
  };
  const prefillChunks = await Array.fromAsync(pipeline.generate('prompt', {
    useChatTemplate: true,
    onPhase: phase => prefillPhases.push(phase),
    onThinking: text => { prefillThinking += text; },
  }));
  assert.equal(prefillChunks.join(''), '1. Pulp Fiction');
  assert.deepEqual(prefillPhases, ['preparing', 'writing']);
  assert.equal(prefillThinking, '');

  let lateThinking = '';
  const lateBlocks = [...bytes('1. Pulp Fiction'), 200010, 200001, 200008, ...bytes('more thought'), 200010, 200006];
  assert.equal(decodeGenerationOutput(inklingTokenizer, null, [], lateBlocks, true, 'stop-token', {
    inkling2Chat: true,
    promptTokenIds: [10, 20, 200001, 200004],
    onThinking: text => { lateThinking += text; },
  }), '1. Pulp Fiction');
  assert.equal(lateThinking, '');
  const blocks = [200001, 200004, ...bytes('first '), 200010, 200001, 200008, ...bytes('hidden'),
    200010, 200001, 200004, ...bytes('second'), 200010, 200006];
  assert.equal(decodeGenerationOutput(inklingTokenizer, null, [], blocks, true, 'stop-token', { inkling2Chat: true }),
    'first second');
  for (const cut of ['max-tokens', 'context-limit']) {
    assert.equal(decodeGenerationOutput(inklingTokenizer, null, [], [200001, 200008, ...bytes('hidden')],
      true, cut, { inkling2Chat: true }), '');
  }
  pipeline._generateTokensInternal = async function* () {
    yield* [200001, 200008, ...bytes('hidden'), 200006];
  };
  await assert.rejects(Array.fromAsync(pipeline.generate('prompt', { useChatTemplate: true })),
    /Invalid Inkling 2 text response boundary/);

  // Thinking text reaches onThinking on its own channel, never the answer, across blocks and truncation.
  let inklingThinking = '';
  pipeline._generateTokensInternal = async function* () {
    yield* [200001, 200008, ...bytes('hidden 🧑🏽‍💻'), 200010, 200001, 200004, ...bytes('19 🌍'), 200010, 200006];
  };
  const inklingChunks = await Array.fromAsync(pipeline.generate('prompt', {
    useChatTemplate: true, onThinking: text => { inklingThinking += text; },
  }));
  assert.equal(inklingChunks.join(''), '19 🌍');
  assert.equal(inklingThinking, 'hidden 🧑🏽‍💻');
  let blockThinking = '';
  const twoThinking = [200001, 200008, ...bytes('one'), 200010, ...blocks.slice(0, -1), 200006];
  assert.equal(decodeGenerationOutput(inklingTokenizer, null, [], twoThinking, true, 'stop-token',
    { inkling2Chat: true, onThinking: text => { blockThinking += text; } }), 'first second');
  assert.equal(blockThinking, 'onehidden');
  let cutThinking = '';
  assert.equal(decodeGenerationOutput(inklingTokenizer, null, [], [200001, 200008, ...bytes('cut 🌍')],
    true, 'max-tokens', { inkling2Chat: true, onThinking: text => { cutThinking += text; } }), '');
  assert.equal(cutThinking, 'cut 🌍');
}

// The same channel for a reasoning-marker contract, including partial characters, forks and truncation.
{
  let thought = '';
  assert.equal(decodeGenerationOutput(tokenizer, contract, [258], ids, true, null,
    { onThinking: text => { thought += text; } }), expected);
  assert.equal(thought, 'private 🧑🏽‍💻');
  const parentThought = [];
  const parent = createGenerationOutputDecoder(tokenizer, contract, [258], { onThinking: text => parentThought.push(text) });
  for (const token of [256, ...bytes('ab'), 0xe2, 0x82]) parent.push(token);
  const child = parent.clone();
  assert.equal(parent.snapshot().thinking !== undefined, true);
  child.push(0xac); child.push(257);
  assert.equal(parentThought.join(''), 'ab€', 'a fork reports through the same callback');
  parent.push(0xac); parent.push(257);
  // The parent kept its own partial bytes: it completes '€' once more, not 'ab' again.
  assert.equal(parentThought.join(''), 'ab€€');
  let truncated = '';
  assert.equal(decodeGenerationOutput(tokenizer, contract, [258], [256, ...bytes('partial')], true, 'max-tokens',
    { onThinking: text => { truncated += text; } }), '');
  assert.equal(truncated, 'partial');
  // Without a callback nothing about thinking changes.
  assert.equal(createGenerationOutputDecoder(tokenizer, contract, [258]).snapshot().thinking, undefined);
}

console.log('generation-output.test: ok (synthetic decoding and control, no model qualification)');
