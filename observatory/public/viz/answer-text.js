// Lays an answer's tokens out as formatted text: the model's Markdown (bold,
// italic, code, list items, headings, line breaks) is shown as formatting, not
// as ** and line-break glyphs, while every token stays one selectable piece.
//
// The result is a flat list of items in reading order:
//   { kind: 'break', blank }           a line break; blank starts a new paragraph
//   { kind: 'bullet', label }          the marker of a list item ('•' or '3.')
//   { kind: 'piece', token, first, runs, heading }
// Every token has exactly one piece with first: true, at its place in the text,
// even when all its characters are markup (its runs are then empty). A token
// whose text crosses a line break continues in a piece with first: false.
// runs: [{ text, bold, italic, code }].

const LIST = /^[ \t]*([*+-]|\d{1,3}[.)])[ \t]+/;
const HEADING = /^[ \t]*#{1,6}[ \t]+/;

export function layoutAnswer(texts) {
  const owner = [];
  let full = '';
  texts.forEach((text, token) => { const value = String(text ?? ''); full += value; for (let i = 0; i < value.length; i++) owner.push(token); });
  const items = [];
  const started = new Set();
  const firsts = new Map();
  let piece = null;
  let bold = false, italic = false, code = false, heading = false;
  let lineStart = true, anyVisible = false, breaks = 0;

  // Tokens with no characters at all still get their piece, in order.
  let nextToken = 0;
  const startUpTo = (token) => {
    while (nextToken <= token) {
      if (!started.has(nextToken)) { piece = { kind: 'piece', token: nextToken, first: true, runs: [], heading }; items.push(piece); started.add(nextToken); firsts.set(nextToken, piece); }
      nextToken++;
    }
  };
  const visible = (char, token) => {
    if (!piece || piece.token !== token) {
      // A token whose first piece held only markup is shown where its text is.
      const first = firsts.get(token);
      const moved = first && first.runs.length === 0;
      if (moved) items.splice(items.indexOf(first), 1);
      piece = { kind: 'piece', token, first: moved, runs: [], heading };
      if (moved) firsts.set(token, piece);
      items.push(piece);
    }
    const last = piece.runs.at(-1);
    if (last && last.bold === bold && last.italic === italic && last.code === code) last.text += char;
    else piece.runs.push({ text: char, bold, italic, code });
    anyVisible = true;
  };
  const structure = (item) => { items.push(item); piece = null; };

  for (let i = 0; i < full.length; i++) {
    const token = owner[i];
    startUpTo(token);
    if (piece && piece.token !== token) piece = null;
    const char = full[i];
    if (char === '\r') continue;
    if (char === '\n') {
      // Leading line breaks are dropped; a run of them is one paragraph break.
      if (anyVisible) breaks++;
      lineStart = true; heading = false; italic = false;
      continue;
    }
    if (lineStart) {
      if (breaks) { structure({ kind: 'break', blank: breaks > 1 }); breaks = 0; }
      const rest = full.slice(i, full.indexOf('\n', i) === -1 ? full.length : full.indexOf('\n', i));
      const list = code ? null : rest.match(LIST);
      const head = code || list ? null : rest.match(HEADING);
      const marker = list ?? head;
      if (marker) {
        // The marker's characters are hidden; the tokens that held them keep their pieces.
        for (let k = 0; k < marker[0].length; k++) startUpTo(owner[i + k]);
        if (list) structure({ kind: 'bullet', label: /\d/.test(list[1]) ? list[1].replace(')', '.') : '•' });
        else heading = true;
        i += marker[0].length - 1;
        lineStart = false;
        continue;
      }
      lineStart = false;
      // Spaces at the start of the first line are dropped too.
      if (!anyVisible && (char === ' ' || char === '\t')) { lineStart = true; continue; }
    }
    if (char === '`') { code = !code; continue; }
    if (!code && (char === '*' || char === '_') && full[i + 1] === char) {
      startUpTo(owner[i + 1]);
      bold = !bold; i++;
      continue;
    }
    if (!code && char === '*') {
      const lineEnd = full.indexOf('\n', i) === -1 ? full.length : full.indexOf('\n', i);
      const opens = !italic && /\S/.test(full[i + 1] ?? '') && full.indexOf('*', i + 1) !== -1 && full.indexOf('*', i + 1) < lineEnd;
      if (italic || opens) { italic = !italic; continue; }
    }
    visible(char, token);
    if (heading) piece.heading = true;
  }
  startUpTo(texts.length - 1);
  return items;
}
