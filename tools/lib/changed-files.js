import { spawnSync } from 'node:child_process';

function git(args, root) {
  const result = spawnSync('git', args, { cwd: root, encoding: 'utf8' });
  if (result.status !== 0) throw new Error(`git ${args.join(' ')} failed: ${result.stderr.trim()}`);
  return result.stdout.split('\n').map((line) => line.trim()).filter(Boolean);
}

// Committed changes since the merge base, plus staged, unstaged and untracked files.
export function changedFilesSince(base, root) {
  const [mergeBase] = git(['merge-base', base, 'HEAD'], root);
  if (!mergeBase) throw new Error(`No merge base between ${base} and HEAD`);
  return new Set([
    ...git(['diff', '--name-only', mergeBase, 'HEAD'], root),
    ...git(['diff', '--name-only', 'HEAD'], root),
    ...git(['ls-files', '--others', '--exclude-standard'], root),
  ]);
}
