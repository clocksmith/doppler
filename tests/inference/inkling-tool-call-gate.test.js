import assert from 'node:assert/strict';

import { formatChatMessages } from '../../src/inference/pipelines/text/generator/request/chat-format.js';
import { decodeGenerationOutput } from '../../src/inference/generation-output.js';
import { createJsonGrammarMask } from '../../src/inference/pipelines/structured/json-grammar-mask.js';
import { validateCanonicalGenerationPolicy, canonicalGenerationIdentity } from '../../src/config/canonical-generation-policy.js';
import { bootstrapResidentCursor, canonicalStopReason, decideResidentBlock } from '../../src/inference/resident-state-contract.js';
import fixture from '../fixtures/canonical-generation-policy.json' with { type: 'json' };

const TOOL_SPECS = Object.freeze({
  get_weather: {
    required: ['city', 'units'],
    validate(args) {
      if (typeof args.city !== 'string' || args.city.trim().length === 0) {
        throw new Error('get_weather requires non-empty string "city".');
      }
      if (args.units !== 'metric' && args.units !== 'imperial') {
        throw new Error('get_weather requires "units" to be "metric" or "imperial".');
      }
      return { city: args.city.trim(), units: args.units };
    },
    execute({ city, units }) {
      return { city, units, temp: units === 'metric' ? 21 : 70, condition: 'clear' };
    },
  },
});

function parseAndExecuteToolCall(rawJson) {
  let parsed;
  try {
    parsed = JSON.parse(rawJson);
  } catch (error) {
    throw new Error(`Malformed tool call JSON: ${error.message}`);
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Tool call payload must be a JSON object.');
  }
  if (typeof parsed.tool !== 'string' || !Object.hasOwn(TOOL_SPECS, parsed.tool)) {
    throw new Error(`Unknown tool "${String(parsed.tool)}".`);
  }
  if (!parsed.arguments || typeof parsed.arguments !== 'object' || Array.isArray(parsed.arguments)) {
    throw new Error('Tool call requires an object "arguments" field.');
  }
  const spec = TOOL_SPECS[parsed.tool];
  for (const key of spec.required) {
    if (!Object.hasOwn(parsed.arguments, key)) {
      throw new Error(`Tool "${parsed.tool}" missing required argument "${key}".`);
    }
  }
  const validatedArgs = spec.validate(parsed.arguments);
  return {
    tool: parsed.tool,
    arguments: validatedArgs,
    result: spec.execute(validatedArgs),
  };
}

// Build a deterministic byte/marker tokenizer matching Inkling 2 protocol markers
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: false });
const MARKERS = {
  200001: '<|message_model|>',
  200004: '<|content_text|>',
  200006: '<|content_model_end_sampling|>',
  200008: '<|content_thinking|>',
  200010: '<|end_message|>',
};
const inklingTokenizer = {
  decode: (ids) => {
    if (ids.length === 1 && Object.hasOwn(MARKERS, ids[0])) {
      return MARKERS[ids[0]];
    }
    return decoder.decode(Uint8Array.from(ids));
  },
  createIncrementalDecoder() {
    let pending = [];
    const utf8 = new TextDecoder('utf-8', { fatal: false });
    return {
      push(id) {
        if (Object.hasOwn(MARKERS, id)) return '';
        pending.push(id);
        const text = utf8.decode(Uint8Array.from(pending), { stream: true });
        pending = [];
        return text;
      },
      pendingText() {
        return '';
      },
      finish() {
        const tail = utf8.decode(Uint8Array.from(pending), { stream: false });
        pending = [];
        return tail;
      },
    };
  },
};

// 1. Valid Turn 1 formatting + JSON grammar constrained tool call + tool-boundary stop
const turn1Messages = [
  { role: 'system', content: 'Emit JSON tool call {"tool":string,"arguments":object} when tools are needed.' },
  { role: 'user', content: 'Weather in Zurich in metric?' },
];
const turn1Prompt = formatChatMessages(turn1Messages, 'inkling2', { thinking: false });
assert.ok(turn1Prompt.includes('<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>'));
assert.ok(turn1Prompt.endsWith('<|message_model|><|content_text|>'));

// Grammar-mask check for tool-call JSON pieces
const chars = [...new Set(' {}[],:"\\/bfnrttruefalsenull0123456789-.eE+abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_')];
const jsonPieces = ['', ...chars, '{"tool":"get_weather","arguments":{"city":"Zurich","units":"metric"}}', '{"tool":123}', '{"bad":}', '```json\n{'];
const eosId = 0;
const jsonTokenizer = {
  decode: (ids) => ids.map((id) => jsonPieces[id]).join(''),
  getSpecialTokens: () => ({ eos: eosId }),
};
const grammarMask = createJsonGrammarMask({ tokenizer: jsonTokenizer });
const validCallText = '{"tool":"get_weather","arguments":{"city":"Zurich","units":"metric"}}';
const validCallTokenId = jsonPieces.indexOf(validCallText);
assert.ok(validCallTokenId > 0);
{
  const logits = new Float32Array(jsonPieces.length);
  grammarMask(logits, { generatedIds: [], tokenizer: jsonTokenizer, vocabSize: logits.length });
  assert.equal(Number.isFinite(logits[validCallTokenId]), true, 'valid tool call JSON token must be permitted');
  assert.equal(Number.isFinite(logits[jsonPieces.indexOf('{"bad":}')]), false, 'malformed JSON token must be masked');
  assert.equal(Number.isFinite(logits[jsonPieces.indexOf('```json\n{')]), false, 'markdown fenced JSON must be masked');
  assert.equal(Number.isFinite(logits[eosId]), false, 'EOS before object completion must be masked');

  const postCallLogits = new Float32Array(jsonPieces.length);
  grammarMask(postCallLogits, { generatedIds: [validCallTokenId], tokenizer: jsonTokenizer, vocabSize: postCallLogits.length });
  assert.equal(Number.isFinite(postCallLogits[eosId]), true, 'EOS after complete tool JSON object must be permitted');
}

// Tool boundary policy check via canonical resident state contract
const policy = validateCanonicalGenerationPolicy(fixture, 100);
const generation = canonicalGenerationIdentity(policy, `sha256:${'a'.repeat(64)}`, 100).generationId;
const cursor = bootstrapResidentCursor([1, 2, 3], 6, policy, 100, generation);
const toolTokenId = policy.toolTokenIds[0];
const toolBoundaryBlock = decideResidentBlock(cursor, [1, 2, 3], [10], [10, toolTokenId], [false, false], policy, 100);
assert.equal(toolBoundaryBlock.successor.terminal, true);
assert.equal(toolBoundaryBlock.successor.stopReason, 'tool-boundary');
assert.equal(canonicalStopReason(policy, toolTokenId, 2, 3, 4, false), 'tool-boundary');

// Decode Turn 1 Inkling 2 protocol output and execute tool round trip
const turn1TokenIds = [200001, 200004, ...encoder.encode(validCallText), 200010, 200006];
const decodedToolCall = decodeGenerationOutput(inklingTokenizer, null, [], turn1TokenIds, true, 'stop-token', { inkling2Chat: true });
assert.equal(decodedToolCall, validCallText);

const execution = parseAndExecuteToolCall(decodedToolCall);
assert.deepEqual(execution, {
  tool: 'get_weather',
  arguments: { city: 'Zurich', units: 'metric' },
  result: { city: 'Zurich', units: 'metric', temp: 21, condition: 'clear' },
});

// Turn 2: feed tool result back through Inkling 2 chat formatting and decode final model text
const turn2Messages = [
  ...turn1Messages,
  { role: 'assistant', content: decodedToolCall },
  { role: 'user', content: `Tool result (${execution.tool}): ${JSON.stringify(execution.result)}` },
];
const turn2Prompt = formatChatMessages(turn2Messages, 'inkling2', { thinking: false });
assert.ok(turn2Prompt.includes(`<|message_model|><|content_text|>${validCallText}<|end_message|><|content_model_end_sampling|>`));
assert.ok(turn2Prompt.includes('Tool result (get_weather): {"city":"Zurich","units":"metric","temp":21,"condition":"clear"}'));

const turn2TokenIds = [200001, 200004, ...encoder.encode('Zurich is 21C and clear.'), 200010, 200006];
const finalAnswer = decodeGenerationOutput(inklingTokenizer, null, [], turn2TokenIds, true, 'stop-token', { inkling2Chat: true });
assert.equal(finalAnswer, 'Zurich is 21C and clear.');

// 2. Strict rejection of invalid / malformed tool calls, policies, and protocol boundaries
for (const malformed of [
  '',
  '{bad json',
  '[]',
  '{"tool":"unknown_tool","arguments":{}}',
  '{"tool":"get_weather","arguments":[]}',
  '{"tool":"get_weather","arguments":{"city":"Zurich"}}',
  '{"tool":"get_weather","arguments":{"city":"","units":"metric"}}',
  '{"tool":"get_weather","arguments":{"city":"Zurich","units":"kelvin"}}',
]) {
  assert.throws(() => parseAndExecuteToolCall(malformed));
}

assert.throws(
  () => formatChatMessages([{ role: 'tool', content: '{}' }], 'inkling2'),
  /expects message role/
);

const rejectPolicy = validateCanonicalGenerationPolicy({ ...fixture, toolBoundaryPolicy: 'reject' }, 100);
assert.throws(
  () => canonicalStopReason(rejectPolicy, toolTokenId, 2, 3, 4, false),
  /Tool boundary rejected by generation policy/
);

assert.throws(
  () => decodeGenerationOutput(inklingTokenizer, null, [], [200001, 200008, ...encoder.encode('thought'), 200006], true, 'stop-token', { inkling2Chat: true }),
  /Invalid Inkling 2 text response boundary/
);

console.log('inkling-tool-call-gate.test: ok');
