import fs from 'node:fs';
import path from 'node:path';

export const TYPE_DEBT_PATH = 'tools/policies/source-type-debt.json';

export function readTypeDebt(root) {
  return JSON.parse(fs.readFileSync(path.join(root, TYPE_DEBT_PATH), 'utf8'));
}

// Every src/ and demo/ module is type-checked strictly unless this list names it.
export function readUncheckedImplementations(root) {
  return new Set(readTypeDebt(root).uncheckedImplementations);
}

export function typeDebtGrowth(current, base) {
  const failures = [];
  const before = new Set(base.uncheckedImplementations);
  const added = current.uncheckedImplementations.filter((file) => !before.has(file));
  // A moved file leaves the list under its old name, so the count stays level.
  if (current.uncheckedImplementations.length > before.size) {
    failures.push(`Unchecked implementations grew from ${before.size} to ${current.uncheckedImplementations.length}: ${added.join(', ')}. Fix their type errors instead.`);
  }
  for (const [file, count] of Object.entries(current.declarationAnyCounts)) {
    if (count > (base.declarationAnyCounts[file] ?? 0)) failures.push(`Declaration any debt grew: ${file} (${count}).`);
  }
  return failures;
}
