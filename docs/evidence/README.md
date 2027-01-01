# Evidence storage

Receipts are frozen. Corrections, closures and errata for them are indexed in
[receipt-index.doc.jsonl](receipt-index.doc.jsonl).

Committed evidence under `artifacts/` and `reports/` must be cited by code,
tests, config, docs, a report, or a workspace repository. Evidence that nothing
cites moves to the maintainers' evidence store, and this directory keeps its
digest index.

- [external-evidence-index.json](external-evidence-index.json) lists every moved
  file by repository-relative path, sha256 and byte count, plus the last commit
  that tracked it. Restoring a file means copying it back to the same path and
  checking its sha256 against the index, or checking it out from that commit.
- The store is not public. The index records no machine names or absolute paths.
- Raw evidence bundles (tarballs, logs, captures) go to the store with an index
  entry rather than into git, unless a test or receipt reads them from the
  repository.

On 2026-10-29, 39 unreferenced `artifacts/` folders (657 files, about 71 MB)
moved to the store. The other 48 folders that an earlier review had counted as
unreferenced are cited by receipts in `reports/` or by other workspace
repositories, so they stay.

On 2026-12-23, raw files of 50 KB or more that no code, test, config, page or
workspace repository names moved to the store, even when another frozen receipt
names them. Reports, summaries, manifests, checksums, signed files and anything a
signed file or a kept script in the same campaign needs stay.
[external-evidence-index-20261223.json](external-evidence-index-20261223.json)
lists each moved file. To read one here:
`git show d09bb6bf4:<path>`.

On 2026-10-30 home-directory paths, host names and similar private details were
removed from the current tree, including committed evidence. Digests that named
changed files were recomputed; see the
[sanitization record](../../artifacts/private-detail-sanitization-20261030/README.md).
