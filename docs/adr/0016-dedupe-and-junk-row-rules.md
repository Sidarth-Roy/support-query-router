# 0016: Dedupe, near-duplicate and junk-row rules

- Status: accepted
- Date: 2026-12-13

## Context
T-201 made judgement calls beyond SPEC R5.6 that need a record: rows whose text is only an intent name or a template placeholder ("The original instruction") were dropped, and a near-duplicate pair was defined operationally.

## Decision
- Exact duplicates are found on normalised text (lowercase, punctuation to space, collapsed whitespace). When duplicates carry different labels, the first row is kept and the conflict is counted in the split report.
- Rows whose text equals an intent name or a known template placeholder are dropped and counted.
- A near-duplicate pair is one returned by the MinHash LSH index whose estimated Jaccard similarity on word 3-shingles is at least 0.9. Clustering and the leakage check use this same rule.
- The same rules apply to Banking77 and to CLINC150 rows, including the train-vs-test leakage check across Banking77's official splits (SPEC R5.5).

## Alternatives considered
- Exact Jaccard on all pairs: quadratic in rows; LSH is the standard approximation.
- Keep junk rows: they teach nothing and inflate counts.

## Consequences
- LSH can miss a pair with low probability; the leakage check uses the same index, so it cannot detect pairs the index missed. Acceptable at Jaccard 0.9 with the configured bands.
