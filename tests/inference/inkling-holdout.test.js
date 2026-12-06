import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { readHoldout, runHoldout } from '../../tools/inkling-holdout.js';

const folder = mkdtempSync(join(tmpdir(), 'inkling-holdout-fixture-'));
try {
  const path = join(folder, 'cases.json');
  const cases = ['recall', 'math', 'multi-hop lookup', 'runnable code', 'long-context retrieval']
    .flatMap(category => [0, 1].map(i => ({ category, id: category + i, prompt: 'Fixture ' + i })));
  const encoded = JSON.stringify(cases);
  const sha = createHash('sha256').update(encoded).digest('hex');
  writeFileSync(path, encoded);
  assert.deepEqual(readHoldout(path, sha), cases);
  assert.throws(() => readHoldout(path, 'different'));
  const rows = [];
  let call = 0;
  const pipeline = { reset() {}, modelConfig: { chatTemplateType: 'inkling2' }, tokenizer: { decode: () => 'fixture' },
    async generateTokenIds(prompt, options) {
      assert(options.useChatTemplate && options.thinking === false && options.suppressTokenIds.length === 0);
      assert.equal(options.maxTokens, 128);
      options._onPromptTokenIds([6, 7]);
      options.onToken(8);
      if (++call === 2) throw new Error('Allocation budget exceeded');
      return { inputTokenIds: [6, 7], tokenIds: [8], stats: { loopRollbackMode: 'delta' } };
    } };
  await runHoldout({ pipeline, cases, suiteSha256: sha, record: row => rows.push(row), runIndex: 1,
    greedy: {}, setMode() {}, checkHost() {}, hashJson: JSON.stringify, watch: () => 0n, memory: () => ({}) });
  assert.equal(rows.length, 21);
  assert.equal(rows[2].status, 'oom');
  assert(rows[2].wallMs > 0);
  assert.deepEqual(rows.slice(1, 5).map(row => row.arm), ['lookup4', 'ordinary', 'ordinary', 'lookup4']);
  assert(rows.slice(1).every(row => row.promptTokens === 2 && row.wallMs > 0));
} finally { rmSync(folder, { recursive: true, force: true }); }
console.log('inkling-holdout: passed');
