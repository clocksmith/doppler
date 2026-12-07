// Pure JavaScript two-version policy comparison, exact sentence quotation, and abstention baseline.
// Keeps policy parsing and conflict logic outside the Doppler inference runtime while supporting
// either an injected semantic/reranker scorer or the built-in deterministic lexical scorer.

const STOPWORDS = new Set([
  'a', 'an', 'and', 'any', 'are', 'as', 'at', 'be', 'by', 'can', 'do', 'does', 'either',
  'for', 'from', 'how', 'if', 'in', 'into', 'is', 'it', 'its', 'long', 'many', 'may',
  'much', 'must', 'neither', 'of', 'on', 'or', 'our', 'per', 'should', 'that', 'the',
  'their', 'this', 'to', 'under', 'version', 'versions', 'was', 'what', 'when', 'where',
  'which', 'who', 'will', 'with', 'would', 'you', 'your',
]);

const STEM_RULES = [
  [/^(cancel(?:l)?(?:ed|ing|ation|ations)?)$/, 'cancel'],
  [/^(refund(?:s|ed|ing|able)?)$/, 'refund'],
  [/^(non[-\s]?refund(?:able)?)$/, 'nonrefund'],
  [/^(terminat(?:e|ed|es|ing|ion))$/, 'terminat'],
  [/^(renew(?:s|ed|ing|al|als)?)$/, 'renew'],
  [/^(notic(?:e|es|ed)|notif(?:y|ied|ication))$/, 'notic'],
  [/^(deadlin(?:e|es))$/, 'deadlin'],
  [/^(retain(?:s|ed|ing)?|retention)$/, 'retain'],
  [/^(delet(?:e|ed|es|ing|ion))$/, 'delet'],
  [/^(export(?:s|ed|ing)?)$/, 'export'],
  [/^(permitt?(?:ed|ing)?|allow(?:s|ed|ing)?)$/, 'allow'],
  [/^(prohibit(?:s|ed|ing)?|forbid(?:s|den)?)$/, 'prohibit'],
  [/^(fee|fees)$/, 'fee'],
  [/^(day|days)$/, 'day'],
  [/^(hour|hours)$/, 'hour'],
  [/^(week|weeks)$/, 'week'],
  [/^(month|months)$/, 'month'],
  [/^(year|years)$/, 'year'],
  [/^(plan|plans)$/, 'plan'],
  [/^(subscrib(?:e|ed|ing)|subscription|subscriptions)$/, 'subscrib'],
  [/^(invoic(?:e|es|ed|ing))$/, 'invoic'],
  [/^(charg(?:e|es|ed|ing))$/, 'charg'],
  [/^(credit|credits)$/, 'credit'],
  [/^(transfer(?:s|red|ring|able)?)$/, 'transfer'],
  [/^(arbitrat(?:e|ed|ing|ion))$/, 'arbitrat'],
];

const QUESTION_FOCUS_MAP = {
  deadline: ['deadlin', 'day', 'hour', 'week', 'month', 'before', 'prior', 'within', 'notice', 'at any time', 'immediately', 'end of'],
  when: ['before', 'prior', 'within', 'day', 'hour', 'week', 'month', 'immediately', 'at any time', 'end of', 'after'],
  howLong: ['day', 'hour', 'week', 'month', 'year', 'immediately'],
  fee: ['$', '%', 'fee', 'cost', 'charge', 'free', 'waived', 'prorated', 'refund', 'nonrefund'],
  permission: ['allow', 'prohibit', 'cannot', 'may not', 'must not', 'without', 'require', 'optional'],
};

const WORD_TO_NUM = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, fourteen: 14, fifteen: 15, thirty: 30, forty: 40, sixty: 60, ninety: 90,
};

function stemToken(token) {
  for (const [pattern, replacement] of STEM_RULES) {
    if (pattern.test(token)) return replacement;
  }
  if (token.length > 4 && token.endsWith('s') && !token.endsWith('ss')) {
    return token.slice(0, -1);
  }
  return token;
}

export function tokenizePolicyText(text) {
  const cleaned = String(text || '').toLowerCase().replace(/non[-\s]+refundable/g, 'nonrefund');
  const raw = cleaned.match(/[a-z0-9$%]+/g) || [];
  return raw
    .map(stemToken)
    .filter((token) => token.length > 1 && !STOPWORDS.has(token));
}

function detectQuestionType(question) {
  const lower = String(question || '').toLowerCase();
  if (/\b(deadline|cutoff|cut-off|latest|by when|how much notice|how long before|within how many)\b/.test(lower)) {
    return 'deadline';
  }
  if (/\b(how much|fee|cost|price|charge|penalt|refund amount|percentage)\b/.test(lower)) {
    return 'fee';
  }
  if (/\b(retain|keep|stor|delet|eras|how long)\b/.test(lower)) {
    return 'retention';
  }
  if (/\b(can|may|allow|permit|prohibit|require|must|optional|eligible|refundable)\b/.test(lower)) {
    return 'permission';
  }
  return 'general';
}

function parseNumericToken(raw) {
  const lower = String(raw).toLowerCase();
  if (Object.hasOwn(WORD_TO_NUM, lower)) return WORD_TO_NUM[lower];
  const parsed = Number(lower.replace(/,/g, ''));
  return Number.isFinite(parsed) ? parsed : null;
}

export function extractClaimSignals(passageText) {
  const text = String(passageText || '');
  const lower = text.toLowerCase();

  const durations = [];
  const durationRe = /\b(\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|fourteen|fifteen|thirty|sixty|ninety)[-\s]+(?:(calendar|business|working)\s+)?(hour|hours|hr|hrs|day|days|week|weeks|month|months|year|years)\b/gi;
  for (const match of text.matchAll(durationRe)) {
    const amount = parseNumericToken(match[1]);
    if (amount === null) continue;
    const qualifier = match[2] ? match[2].toLowerCase() : null;
    const rawUnit = match[3].toLowerCase().replace(/s$/, '');
    const unit = rawUnit === 'hr' ? 'hour' : rawUnit;
    const dayScale = unit === 'hour' ? 1 / 24 : unit === 'day' ? 1 : unit === 'week' ? 7 : unit === 'month' ? 30 : 365;
    durations.push({
      raw: match[0],
      amount,
      unit,
      qualifier,
      canonical: `${amount} ${qualifier ? `${qualifier} ` : ''}${unit}${amount === 1 ? '' : 's'}`,
      approxHours: Math.round(amount * dayScale * 24 * 100) / 100,
    });
  }

  const amounts = [];
  for (const match of text.matchAll(/\$\s*(\d[\d,]*(?:\.\d+)?)/g)) {
    amounts.push({ raw: match[0], value: Number(match[1].replace(/,/g, '')) });
  }
  const percentages = [];
  for (const match of text.matchAll(/(\d+(?:\.\d+)?)\s*%/g)) {
    percentages.push({ raw: match[0], value: Number(match[1]) });
  }

  let timingPhrase = null;
  if (/\bat any time\b/.test(lower)) timingPhrase = 'at any time';
  else if (/\bimmediately\b|\bupon receipt\b/.test(lower)) timingPhrase = 'immediately';
  else if (/\bend of (?:the )?(?:current )?(?:billing|subscription|service) (?:cycle|period|term)\b/.test(lower)) {
    timingPhrase = 'end of billing period';
  }

  let polarity = 'neutral';
  const negativeRe = /\b(not permitted|not allowed|prohibited|forbidden|non[-\s]?refundable|no refunds?|cannot|may not|must not|does not allow|do not allow|excluded from)\b/;
  const positiveRe = /\b(is permitted|are permitted|is allowed|are allowed|may cancel|full refund|partial refund|refundable|permitted for)\b/;
  if (negativeRe.test(lower) && !positiveRe.test(lower)) polarity = 'negative';
  else if (positiveRe.test(lower) && !negativeRe.test(lower)) polarity = 'positive';

  let costFree = /\b(no cancellation fee|free of charge|without fee|without penalty|waived)\b/.test(lower);
  if (costFree && amounts.some((item) => item.value > 0)) costFree = false;

  return {
    durations,
    amounts,
    percentages,
    timingPhrase,
    polarity,
    costFree,
  };
}

function hasAnswerBearingDetail(questionType, passageText, signals) {
  const lower = passageText.toLowerCase();
  if (questionType === 'deadline' || questionType === 'retention') {
    return signals.durations.length > 0
      || signals.timingPhrase !== null
      || /\b(prior to|before renewal|after purchase|before shipment|within \w+ of)\b/.test(lower);
  }
  if (questionType === 'fee') {
    return signals.amounts.length > 0
      || signals.percentages.length > 0
      || signals.costFree
      || /\b(non[-\s]?refundable|full refund|prorated)\b/.test(lower);
  }
  if (questionType === 'permission') {
    return signals.polarity !== 'neutral'
      || signals.durations.length > 0
      || /\b(require[sd]?|mandatory|optional|permitted|allowed|prohibited|must|only if)\b/.test(lower);
  }
  return true;
}

/**
 * Splits a policy document into trimmed sentences/clauses with exact UTF-16 offsets so
 * `text.slice(passage.start, passage.end) === passage.text` for every passage.
 */
export function splitPolicyPassages(text, versionId = 'v1') {
  const source = String(text || '');
  if (!source.trim()) return [];
  const segmenter = typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function'
    ? new Intl.Segmenter('en', { granularity: 'sentence' })
    : null;

  const passages = [];
  let cursor = 0;
  const lines = source.split('\n');

  for (const rawLine of lines) {
    const lineStart = cursor;
    const lineEnd = lineStart + rawLine.length;
    cursor = lineEnd + 1;
    if (!rawLine.trim()) continue;

    const slices = segmenter
      ? Array.from(segmenter.segment(rawLine), (seg) => ({
          start: lineStart + seg.index,
          end: lineStart + seg.index + seg.segment.length,
        }))
      : splitLineFallback(rawLine, lineStart);

    for (const slice of slices) {
      let start = slice.start;
      let end = slice.end;
      while (start < end && /\s/.test(source[start])) start += 1;
      while (end > start && /\s/.test(source[end - 1])) end -= 1;
      if (end <= start) continue;
      const snippet = source.slice(start, end);
      if (snippet.length < 4) continue;
      passages.push({
        id: `${versionId}:p${passages.length + 1}`,
        versionId,
        index: passages.length,
        text: snippet,
        start,
        end,
      });
    }
  }
  return passages;
}

function splitLineFallback(line, offset) {
  const out = [];
  let start = 0;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if ((ch === '.' || ch === '!' || ch === '?') && (i + 1 === line.length || /\s/.test(line[i + 1]))) {
      out.push({ start: offset + start, end: offset + i + 1 });
      start = i + 1;
    }
  }
  if (start < line.length) out.push({ start: offset + start, end: offset + line.length });
  return out;
}

/**
 * Deterministic zero-dependency lexical scorer mirroring retrieval + reranking behavior for
 * offline tests and on-device execution when no neural capsule is loaded.
 */
export function createLexicalPolicyScorer() {
  return {
    async score({ question, passages }) {
      const qTokens = Array.from(new Set(tokenizePolicyText(question)));
      const qType = detectQuestionType(question);
      const qFocusTerms = new Set(
        qType === 'deadline' ? QUESTION_FOCUS_MAP.deadline
          : qType === 'fee' ? QUESTION_FOCUS_MAP.fee
            : qType === 'permission' ? QUESTION_FOCUS_MAP.permission
              : [],
      );
      const subjectTokens = qTokens.filter((token) => !['deadlin', 'fee', 'allow', 'prohibit', 'day', 'hour', 'long'].includes(token));

      return passages.map((passage) => {
        const pTokens = tokenizePolicyText(passage.text);
        const pSet = new Set(pTokens);
        if (qTokens.length === 0 || pSet.size === 0) return 0;

        let matched = 0;
        let subjectMatches = 0;
        for (const token of qTokens) {
          if (pSet.has(token)) matched += 1;
        }
        for (const token of subjectTokens) {
          if (pSet.has(token)) subjectMatches += 1;
        }
        if (subjectTokens.length > 0 && subjectMatches === 0) return 0;

        const signals = extractClaimSignals(passage.text);
        const lower = passage.text.toLowerCase();
        const coverage = matched / qTokens.length;
        let focusBonus = 0;
        for (const term of qFocusTerms) {
          if (lower.includes(term) || pSet.has(term)) {
            focusBonus = 0.2;
            break;
          }
        }
        const detailPresent = hasAnswerBearingDetail(qType, passage.text, signals);
        const detailMultiplier = detailPresent ? 1 : 0.35;
        const score = Math.min(1, (coverage * 0.78 + focusBonus) * detailMultiplier);
        return Math.round(score * 1000) / 1000;
      });
    },
  };
}

function compareVersionClaims(v1Match, v2Match, questionType) {
  const s1 = v1Match.signals;
  const s2 = v2Match.signals;

  if (s1.durations.length > 0 && s2.durations.length > 0) {
    const d1 = s1.durations[0];
    const d2 = s2.durations[0];
    if (d1.approxHours !== d2.approxHours || (d1.qualifier && d2.qualifier && d1.qualifier !== d2.qualifier)) {
      return {
        disagree: true,
        kind: 'duration',
        v1Summary: d1.canonical,
        v2Summary: d2.canonical,
      };
    }
    return { disagree: false, value: d1.canonical };
  }

  if ((s1.durations.length > 0 && s2.timingPhrase) || (s2.durations.length > 0 && s1.timingPhrase)) {
    const left = s1.durations[0]?.canonical || s1.timingPhrase;
    const right = s2.durations[0]?.canonical || s2.timingPhrase;
    if (left !== right) {
      return { disagree: true, kind: 'timing', v1Summary: left, v2Summary: right };
    }
  }

  if (s1.timingPhrase && s2.timingPhrase && s1.timingPhrase !== s2.timingPhrase) {
    return { disagree: true, kind: 'timing', v1Summary: s1.timingPhrase, v2Summary: s2.timingPhrase };
  }

  if (s1.amounts.length > 0 && s2.amounts.length > 0 && s1.amounts[0].value !== s2.amounts[0].value) {
    return { disagree: true, kind: 'amount', v1Summary: s1.amounts[0].raw, v2Summary: s2.amounts[0].raw };
  }
  if ((s1.costFree && s2.amounts.some((a) => a.value > 0)) || (s2.costFree && s1.amounts.some((a) => a.value > 0))) {
    return {
      disagree: true,
      kind: 'fee',
      v1Summary: s1.costFree ? 'no fee' : s1.amounts[0].raw,
      v2Summary: s2.costFree ? 'no fee' : s2.amounts[0].raw,
    };
  }

  if (s1.percentages.length > 0 && s2.percentages.length > 0 && s1.percentages[0].value !== s2.percentages[0].value) {
    return {
      disagree: true,
      kind: 'percentage',
      v1Summary: s1.percentages[0].raw,
      v2Summary: s2.percentages[0].raw,
    };
  }

  if ((s1.polarity === 'positive' && s2.polarity === 'negative')
    || (s1.polarity === 'negative' && s2.polarity === 'positive')) {
    return {
      disagree: true,
      kind: 'polarity',
      v1Summary: s1.polarity,
      v2Summary: s2.polarity,
    };
  }

  if (questionType === 'fee' && s1.amounts.length > 0 && s2.amounts.length > 0) {
    return { disagree: false, value: s1.amounts[0].raw };
  }
  if (s1.timingPhrase && s1.timingPhrase === s2.timingPhrase) {
    return { disagree: false, value: s1.timingPhrase };
  }
  return { disagree: false, value: null };
}

async function selectTopPassage(text, versionId, versionLabel, question, questionType, scorer, minScore) {
  const passages = splitPolicyPassages(text, versionId);
  if (passages.length === 0) return { passages: [], top: null };
  const rawScores = await scorer.score({ question, passages, versionId });
  if (!Array.isArray(rawScores) || rawScores.length !== passages.length) {
    throw new Error(`Policy scorer returned invalid scores for ${versionId}.`);
  }
  const scored = passages.map((passage, idx) => ({
    ...passage,
    versionLabel,
    score: Number(rawScores[idx] ?? 0),
    signals: extractClaimSignals(passage.text),
  })).sort((a, b) => b.score - a.score || a.index - b.index);

  const candidate = scored[0];
  if (!candidate || candidate.score < minScore || !hasAnswerBearingDetail(questionType, candidate.text, candidate.signals)) {
    return { passages, top: null, bestRawScore: candidate?.score ?? 0 };
  }
  return { passages, top: candidate, bestRawScore: candidate.score };
}

/**
 * Constructs an exact, human-inspectable disclosure payload describing what text would leave
 * the device if a user explicitly chooses to ask a remote mesh peer.
 */
export function buildPeerDisclosurePayload({ peerLabel = 'Selected peer', peerId = 'local', question, v1Text = '', v2Text = '', citations = [], scope = 'passages' }) {
  const lines = [`Question: ${String(question || '').trim()}`];
  if (scope === 'full') {
    lines.push('Version 1 (full text):', String(v1Text || ''), 'Version 2 (full text):', String(v2Text || ''));
  } else {
    lines.push('Cited passages:');
    if (citations.length === 0) {
      lines.push('(none selected; only the question above will be sent)');
    } else {
      for (const cite of citations) {
        lines.push(`[${cite.versionLabel}] ${cite.text}`);
      }
    }
  }
  const text = lines.join('\n');
  const byteLength = new TextEncoder().encode(text).byteLength;
  return {
    peerId,
    peerLabel,
    scope,
    byteLength,
    charLength: text.length,
    text,
    warning: `Review before sending: ${byteLength} bytes will be shared with ${peerLabel}.`,
  };
}

export function createPolicyComparisonEngine({ scorer = createLexicalPolicyScorer(), minScore = 0.42 } = {}) {
  return {
    async compare({ v1Text, v2Text, question, v1Label = 'Version 1', v2Label = 'Version 2', options = {} }) {
      const cleanQuestion = String(question || '').trim();
      if (!cleanQuestion) throw new Error('A question is required.');
      const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const questionType = detectQuestionType(cleanQuestion);
      const threshold = Number.isFinite(options.minScore) ? options.minScore : minScore;

      const [r1, r2] = await Promise.all([
        selectTopPassage(v1Text, 'v1', v1Label, cleanQuestion, questionType, scorer, threshold),
        selectTopPassage(v2Text, 'v2', v2Label, cleanQuestion, questionType, scorer, threshold),
      ]);

      const elapsedMs = Math.round(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - startedAt) * 100) / 100;
      const c1 = r1.top;
      const c2 = r2.top;

      if (!c1 && !c2) {
        return {
          question: cleanQuestion,
          questionType,
          status: 'abstain',
          statusLabel: 'Not stated in either version',
          abstained: true,
          answer: 'Neither policy version states a supported answer to this question.',
          citations: [],
          disagreement: null,
          elapsedMs,
          diagnostics: { v1BestScore: r1.bestRawScore ?? 0, v2BestScore: r2.bestRawScore ?? 0 },
        };
      }

      if (c1 && !c2) {
        return {
          question: cleanQuestion,
          questionType,
          status: 'single_version',
          statusLabel: `Only ${v1Label} states this`,
          abstained: false,
          answer: `${v1Label} states: "${c1.text}" ${v2Label} does not state this.`,
          citations: [c1],
          disagreement: null,
          elapsedMs,
          diagnostics: { v1BestScore: c1.score, v2BestScore: r2.bestRawScore ?? 0 },
        };
      }

      if (!c1 && c2) {
        return {
          question: cleanQuestion,
          questionType,
          status: 'single_version',
          statusLabel: `Only ${v2Label} states this`,
          abstained: false,
          answer: `${v2Label} states: "${c2.text}" ${v1Label} does not state this.`,
          citations: [c2],
          disagreement: null,
          elapsedMs,
          diagnostics: { v1BestScore: r1.bestRawScore ?? 0, v2BestScore: c2.score },
        };
      }

      const comparison = compareVersionClaims(c1, c2, questionType);
      if (comparison.disagree) {
        return {
          question: cleanQuestion,
          questionType,
          status: 'disagree',
          statusLabel: 'Versions disagree',
          abstained: false,
          answer: `${v1Label} (${comparison.v1Summary}) and ${v2Label} (${comparison.v2Summary}) disagree.`,
          citations: [c1, c2],
          disagreement: {
            kind: comparison.kind,
            v1Summary: comparison.v1Summary,
            v2Summary: comparison.v2Summary,
          },
          elapsedMs,
          diagnostics: { v1BestScore: c1.score, v2BestScore: c2.score },
        };
      }

      const agreedNote = comparison.value ? ` (${comparison.value})` : '';
      return {
        question: cleanQuestion,
        questionType,
        status: 'agree',
        statusLabel: 'Versions agree',
        abstained: false,
        answer: `Both ${v1Label} and ${v2Label} agree${agreedNote}: "${c1.text}"`,
        citations: [c1, c2],
        disagreement: null,
        elapsedMs,
        diagnostics: { v1BestScore: c1.score, v2BestScore: c2.score },
      };
    },
  };
}
