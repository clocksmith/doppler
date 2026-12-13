import test from 'node:test';
import assert from 'node:assert/strict';
import { layoutAnswer } from '../public/viz/answer-text.js';

const pieces = (items) => items.filter((item) => item.kind === 'piece');
const shown = (items) => items.map((item) => item.kind === 'piece' ? item.runs.map((run) => (run.bold ? `[${run.text}]` : run.italic ? `{${run.text}}` : run.text)).join('') : item.kind === 'break' ? (item.blank ? '¶' : '/') : `${item.label} `).join('');

test('every token keeps exactly one first piece, in order', () => {
  const texts = ['\n', 'The', ' sky', ' is', ' **', 'blue', '**', '.', '\n\n', '*', '   ', 'Sun', 'light', ':', '**', ' x', ''];
  const items = layoutAnswer(texts);
  const firsts = pieces(items).filter((item) => item.first).map((item) => item.token);
  assert.deepEqual(firsts, texts.map((_, i) => i));
});

test('Markdown becomes formatting: bold, list items, paragraphs; no leading break', () => {
  const items = layoutAnswer(['\n', 'The sky is ', '**blue**', '.\n\n', '* ', 'Sun', '\n', '2. ', 'Rain']);
  assert.equal(shown(items), 'The sky is [blue].¶• Sun/2. Rain');
});

test('a token holding only markup has an empty piece; its text-bearing piece moves with the text', () => {
  const items = layoutAnswer(['Hi', '\n* Sun']);
  const second = pieces(items).filter((item) => item.token === 1);
  assert.equal(second.length, 1);
  assert.equal(second[0].first, true);
  assert.equal(second[0].runs.map((run) => run.text).join(''), 'Sun');
  assert.equal(shown(items), 'Hi/• Sun');
});

test('arithmetic stars stay text; paired single stars are italic; headings are marked', () => {
  assert.equal(shown(layoutAnswer(['7 * 8 = 56'])), '7 * 8 = 56');
  assert.equal(shown(layoutAnswer(['an *italic* word'])), 'an {italic} word');
  const heading = layoutAnswer(['## Title', '\nBody']);
  assert.equal(pieces(heading)[0].heading, true);
  assert.equal(pieces(heading)[1].heading, false);
});

test('an unfinished bold while streaming still renders the text', () => {
  assert.equal(shown(layoutAnswer(['**Sun', 'light'])), '[Sun][light]');
});
