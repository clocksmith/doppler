import test from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import {
  buildPeerDisclosurePayload,
  createLexicalPolicyScorer,
  createPolicyComparisonEngine,
  splitPolicyPassages,
} from '../../examples/document-search/policy-qa.js';

const FROZEN_CASES = [
  {
    id: 'deadline-disagree-days',
    question: 'What is the cancellation deadline?',
    v1Text: 'Billing Policy.\nYou may cancel within 14 days of purchase for a full refund.\nSupport hours are 9am to 5pm ET.',
    v2Text: 'Updated Policy.\nAnnual invoices must be paid in USD.\nCustomers may cancel within 30 days of purchase for a full refund.',
    expectedStatus: 'disagree',
    expectedKind: 'duration',
    expectedV1Quote: 'You may cancel within 14 days of purchase for a full refund.',
    expectedV2Quote: 'Customers may cancel within 30 days of purchase for a full refund.',
  },
  {
    id: 'deadline-agree-days',
    question: 'What is the cancellation deadline?',
    v1Text: 'Subscriptions renew monthly.\nWritten cancellation notices must be sent 14 days before the renewal date.',
    v2Text: 'Renewal Terms.\nTo cancel before renewal, submit notice at least 14 days prior to the billing date.',
    expectedStatus: 'agree',
    expectedV1Quote: 'Written cancellation notices must be sent 14 days before the renewal date.',
    expectedV2Quote: 'To cancel before renewal, submit notice at least 14 days prior to the billing date.',
  },
  {
    id: 'calendar-vs-business-disagree',
    question: 'What is the cancellation deadline?',
    v1Text: 'Cancellation requests require notice within 30 calendar days of invoice date.',
    v2Text: 'Cancellation requests require notice within 30 business days of invoice date.',
    expectedStatus: 'disagree',
    expectedKind: 'duration',
  },
  {
    id: 'fee-waived-vs-charged',
    question: 'How much is the cancellation fee?',
    v1Text: 'Enterprise plans have no cancellation fee when terminated at term end.',
    v2Text: 'Early termination carries a cancellation fee of $75 per seat.',
    expectedStatus: 'disagree',
    expectedKind: 'fee',
  },
  {
    id: 'percentage-refund-disagree',
    question: 'What is the refund percentage for annual plans?',
    v1Text: 'Cancelled annual plans receive a 100% refund within the first month.',
    v2Text: 'Cancelled annual plans receive a 50% refund during the first month.',
    expectedStatus: 'disagree',
    expectedKind: 'percentage',
  },
  {
    id: 'polarity-disagree-permitted',
    question: 'Are sandbox exports permitted on starter accounts?',
    v1Text: 'Starter account data export is permitted for workspace owners.',
    v2Text: 'Starter account data export is not permitted after the October update.',
    expectedStatus: 'disagree',
    expectedKind: 'polarity',
  },
  {
    id: 'timing-phrase-vs-days-disagree',
    question: 'What is the cancellation deadline?',
    v1Text: 'Monthly subscribers can cancel at any time before the next invoice.',
    v2Text: 'Monthly subscribers must cancel at least 7 days prior to renewal.',
    expectedStatus: 'disagree',
    expectedKind: 'timing',
  },
  {
    id: 'abstain-boilerplate-cancellation',
    question: 'What is the cancellation deadline?',
    v1Text: 'Cancellation requests must be submitted through the online billing portal.\nReceipts are emailed automatically.',
    v2Text: 'Cancellation requests require primary owner verification via email.\nBilling support operates Monday through Friday.',
    expectedStatus: 'abstain',
  },
  {
    id: 'abstain-unrelated-text',
    question: 'What is the cancellation deadline?',
    v1Text: 'All backups are encrypted with AES-256 at rest.\nAudit logs are signed daily.',
    v2Text: 'TLS 1.3 is required for all API traffic.\nRate limits default to 120 requests per minute.',
    expectedStatus: 'abstain',
  },
  {
    id: 'single-version-only',
    question: 'How long do we retain deleted workspace backups?',
    v1Text: 'System logs rotate weekly.\nDeleted workspace backups are retained for 45 days before permanent erasure.',
    v2Text: 'System logs rotate weekly.\nActive API tokens expire after inactivity.',
    expectedStatus: 'single_version',
    expectedV1Quote: 'Deleted workspace backups are retained for 45 days before permanent erasure.',
  },
  {
    id: 'retention-agree',
    question: 'How long are audit logs retained?',
    v1Text: 'Compliance records: security audit logs are retained for 90 days.',
    v2Text: 'Security controls: we retain audit logs for 90 days in immutable storage.',
    expectedStatus: 'agree',
  },
  {
    id: 'fee-agree-numeric',
    question: 'How much is the hardware return restocking fee?',
    v1Text: 'Returned hardware units are subject to a $25 restocking fee after inspection.',
    v2Text: 'Hardware returns incur a $25 restocking fee unless defective on arrival.',
    expectedStatus: 'agree',
  },
];

test('splitPolicyPassages preserves exact UTF-16 slice offsets across lines and sentences', () => {
  const doc = '  First sentence about $14.50 fees.  Second sentence expires in 14 days!\n\n  Third clause on refund policy.';
  const passages = splitPolicyPassages(doc, 'v1');
  assert.equal(passages.length, 3);
  for (const passage of passages) {
    assert.equal(doc.slice(passage.start, passage.end), passage.text);
  }
});

test('frozen 12-case policy benchmark hits 100% classification accuracy and exact quote offsets', async () => {
  const engine = createPolicyComparisonEngine({ scorer: createLexicalPolicyScorer() });
  const latenciesMs = [];
  let correct = 0;

  for (const sample of FROZEN_CASES) {
    const start = performance.now();
    const result = await engine.compare({
      v1Text: sample.v1Text,
      v2Text: sample.v2Text,
      question: sample.question,
    });
    latenciesMs.push(performance.now() - start);

    assert.equal(result.status, sample.expectedStatus, `case ${sample.id}: got ${result.status} (${result.answer})`);
    if (sample.expectedKind) {
      assert.equal(result.disagreement?.kind, sample.expectedKind, `case ${sample.id} kind`);
    }
    if (sample.expectedV1Quote) {
      const c1 = result.citations.find((c) => c.versionId === 'v1');
      assert.equal(c1?.text, sample.expectedV1Quote);
      assert.equal(sample.v1Text.slice(c1.start, c1.end), c1.text);
    }
    if (sample.expectedV2Quote) {
      const c2 = result.citations.find((c) => c.versionId === 'v2');
      assert.equal(c2?.text, sample.expectedV2Quote);
      assert.equal(sample.v2Text.slice(c2.start, c2.end), c2.text);
    }
    if (sample.expectedStatus === 'abstain') {
      assert.equal(result.abstained, true);
      assert.equal(result.citations.length, 0);
    }
    correct += 1;
  }

  const sorted = [...latenciesMs].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)];
  const p95 = sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1)];
  assert.equal(correct, FROZEN_CASES.length);
  console.log(`[policy-qa benchmark] cases=${FROZEN_CASES.length} accuracy=${correct}/${FROZEN_CASES.length} medianMs=${median.toFixed(3)} p95Ms=${p95.toFixed(3)}`);
});

test('custom semantic scorer integrates cleanly and buildPeerDisclosurePayload measures exact bytes', async () => {
  const customEngine = createPolicyComparisonEngine({
    scorer: {
      async score({ passages }) {
        return passages.map((p) => (p.text.includes('hours') ? 0.95 : 0.1));
      },
    },
  });
  const res = await customEngine.compare({
    v1Text: 'Notice must arrive within 24 hours.',
    v2Text: 'Notice must arrive within 72 hours.',
    question: 'When must notice arrive?',
  });
  assert.equal(res.status, 'disagree');
  const disclosure = buildPeerDisclosurePayload({
    peerLabel: 'Suby (remote)',
    peerId: 'peer:suby',
    question: res.question,
    citations: res.citations,
    scope: 'passages',
  });
  assert.equal(disclosure.byteLength, Buffer.byteLength(disclosure.text, 'utf8'));
  assert.match(disclosure.text, /\[Version 1\] Notice must arrive within 24 hours\./);
  assert.match(disclosure.text, /\[Version 2\] Notice must arrive within 72 hours\./);
  assert.match(disclosure.warning, /Suby \(remote\)/);
});
