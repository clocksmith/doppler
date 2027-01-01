# DOPPLER Shared Skills

`skills/` is the canonical skill registry for this repository.

Required aliases:
- `.agents/skills -> ../skills`
- `.claude/skills -> ../skills`
- `.gemini/skills -> ../skills`
- `.codex/skills -> ../skills`

Primary skills:
- `skills/doppler-bench/SKILL.doc.jsonl`
- `skills/doppler-perf/SKILL.doc.jsonl`
- `skills/doppler-convert/SKILL.doc.jsonl`
- `skills/doppler-kernel-reviewer/SKILL.doc.jsonl`

Verify instruction + skill parity:

```bash
npm run agents:verify
```

Use `node tools/document-view.js skills NEW_DIRECTORY` to render the four loader entries and their supporting files outside the checkout. The destination must be new. Use `node tools/documents.js decode RECORD` to read one guide.
