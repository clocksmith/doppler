// Frozen 8-field support ticket routing task (doppler.support-ticket-multifield/v1).
// Longer, higher-width research benchmark (4-word prompt -> 8 ground-truth output tokens,
// VOCAB = 32, CONTEXT = 12, GENERATED = 8) with nonlinear cross-field dependencies and
// deterministic train (384) / validation (64) / holdout (64) splits.

import { createHash } from 'node:crypto';

const ISSUES = [
  ['network', 'wifi', 'router'],
  ['accounts', 'login', 'password'],
  ['hardware', 'printer', 'laptop'],
  ['billing', 'invoice', 'refund'],
];
const URGENCY = [
  ['urgent', 'down', 'broken'],
  ['routine', 'slow', 'question'],
];
const REGIONS = [
  ['us_hub', 'nyc', 'sfo'],
  ['eu_hub', 'lon', 'fra'],
];
const TIERS = [
  ['enterprise', 'corp', 'vip'],
  ['consumer', 'home', 'trial'],
];

export const MULTIFIELD_TASK_ID = 'doppler.support-ticket-multifield/v1';
export const MULTIFIELD_WORDS = Object.freeze([
  // 0..7: issue nouns (4 families x 2 synonyms)
  ...ISSUES.flatMap((row) => row.slice(1)),
  // 8..11: urgency descriptors (2 x 2)
  ...URGENCY.flatMap((row) => row.slice(1)),
  // 12..15: region tags (2 x 2)
  ...REGIONS.flatMap((row) => row.slice(1)),
  // 16..19: customer tier tags (2 x 2)
  ...TIERS.flatMap((row) => row.slice(1)),
  // 20..31: 12 structured output tokens (VOCAB = 32 total)
  'network', 'accounts', 'hardware', 'billing',
  'p1', 'p2', 'p3', 'p4',
  'us_hub', 'eu_hub',
  'page', 'std',
]);

export const MULTIFIELD_PROMPT_LEN = 4;
export const MULTIFIELD_GENERATED = 8;
export const MULTIFIELD_CONTEXT = MULTIFIELD_PROMPT_LEN + MULTIFIELD_GENERATED;

const BACKUP_QUEUE = {
  network: 'hardware',
  hardware: 'network',
  accounts: 'billing',
  billing: 'accounts',
};

function expectedFields({ queue, urgency, hub, tier }) {
  const priority = urgency === 'urgent'
    ? (tier === 'enterprise' ? 'p1' : 'p2')
    : (tier === 'enterprise' ? 'p3' : 'p4');
  const escalation = (priority === 'p1' || (priority === 'p2' && (queue === 'accounts' || queue === 'network')))
    ? 'page' : 'std';
  const backupQueue = escalation === 'page' ? BACKUP_QUEUE[queue] : queue;
  // 3-way interaction: EU enterprise tightens SLA by 1 tier (p4->p3, p3->p2, p2->p1).
  const slaOrder = ['p1', 'p2', 'p3', 'p4'];
  const baseIdx = slaOrder.indexOf(priority);
  const sla = (hub === 'eu_hub' && tier === 'enterprise' && baseIdx > 0)
    ? slaOrder[baseIdx - 1] : priority;
  const audit = ((queue === 'billing' && (priority === 'p1' || priority === 'p2'))
    || (queue === 'accounts' && hub === 'eu_hub')) ? 'page' : 'std';
  const closure = (escalation === 'page' || audit === 'page') ? 'page' : 'std';
  return [queue, priority, hub, escalation, backupQueue, sla, audit, closure];
}

export function multifieldCases(split) {
  if (!['train', 'validation', 'holdout'].includes(split)) throw new Error(`unknown split ${split}`);
  const rows = [];
  for (const [queue, ...nouns] of ISSUES) {
    for (const noun of nouns) {
      for (const [urgency, ...descs] of URGENCY) {
        for (const desc of descs) {
          for (const [hub, ...regs] of REGIONS) {
            for (const reg of regs) {
              for (const [tier, ...twords] of TIERS) {
                for (const tw of twords) {
                  const prompt = [noun, desc, reg, tw];
                  const h = createHash('sha256').update(prompt.join('|')).digest()[0] % 8;
                  const part = h === 0 ? 'holdout' : h === 1 ? 'validation' : 'train';
                  if (part !== split) continue;
                  const expectedWords = expectedFields({ queue, urgency, hub, tier });
                  rows.push({
                    prompt,
                    tokens: prompt.map((w) => MULTIFIELD_WORDS.indexOf(w)),
                    expectedWords,
                    expected: expectedWords.map((w) => MULTIFIELD_WORDS.indexOf(w)),
                  });
                }
              }
            }
          }
        }
      }
    }
  }
  return rows;
}

export function multifieldTaskDigest() {
  const payload = {
    id: MULTIFIELD_TASK_ID,
    words: MULTIFIELD_WORDS,
    promptLen: MULTIFIELD_PROMPT_LEN,
    generated: MULTIFIELD_GENERATED,
    splits: ['train', 'validation', 'holdout'].map(multifieldCases),
  };
  return 'sha256:' + createHash('sha256').update(JSON.stringify(payload)).digest('hex');
}

export function scoreMultifield(rows) {
  const count = rows.length;
  let tokenHits = 0;
  let totalTokens = 0;
  let exactSeqs = 0;
  for (const { output, expected } of rows) {
    let ok = output.length === expected.length;
    for (let i = 0; i < expected.length; i++) {
      totalTokens++;
      if (output[i] === expected[i]) tokenHits++;
      else ok = false;
    }
    if (ok) exactSeqs++;
  }
  return {
    count,
    exactSeqs,
    seqScore: count ? exactSeqs / count : 0,
    tokenHits,
    totalTokens,
    tokenScore: totalTokens ? tokenHits / totalTokens : 0,
  };
}
