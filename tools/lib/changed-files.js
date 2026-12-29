import { spawnSync } from 'node:child_process';

function git(args, root) {
  const result = spawnSync('git', args, { cwd: root, encoding: 'utf8' });
  if (result.status !== 0) throw new Error(`git ${args.join(' ')} failed: ${result.stderr.trim()}`);
  return result.stdout.split('\n').map((line) => line.trim()).filter(Boolean);
}

function refExists(ref, root) {
  const result = spawnSync('git', ['rev-parse', '--verify', '--quiet', `${ref}^{commit}`], { cwd: root, encoding: 'utf8' });
  if (result.status === 0) return true;
  if (result.status === 1 && !result.stderr.trim()) return false;
  throw new Error(`git rev-parse --verify ${ref}^{commit} failed: ${result.stderr.trim() || `exit ${result.status}`}`);
}

export function resolveMergeBase(base, root, { fallbackToHead = false, env = process.env } = {}) {
  if (!refExists(base, root)) {
    if (fallbackToHead && env?.GITHUB_ACTIONS !== 'true') {
      const [head] = git(['rev-parse', '--verify', 'HEAD'], root);
      if (head) return head;
    }
    throw new Error(`git merge-base ${base} HEAD failed: unknown revision ${base}`);
  }
  const result = spawnSync('git', ['merge-base', base, 'HEAD'], { cwd: root, encoding: 'utf8' });
  const mergeBase = result.status === 0 ? result.stdout.trim() : '';
  if (mergeBase) return mergeBase;
  const detail = result.stderr?.trim() || `No merge base between ${base} and HEAD`;
  throw new Error(`git merge-base ${base} HEAD failed: ${detail}`);
}

// Committed changes since the merge base, plus staged, unstaged and untracked files.
export function changedFilesSince(base, root, options = {}) {
  const mergeBase = resolveMergeBase(base, root, options);
  return new Set([
    ...git(['diff', '--name-only', mergeBase, 'HEAD'], root),
    ...git(['diff', '--name-only', 'HEAD'], root),
    ...git(['ls-files', '--others', '--exclude-standard'], root),
  ]);
}
