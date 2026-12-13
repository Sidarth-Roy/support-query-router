# Contributing

1. Work starts from a [GitHub Issue](https://github.com/Sidarth-Roy/support-query-router/issues). Read it and [SPEC.md](SPEC.md); if they conflict, ask on the issue.
2. Branch from `main`: `feat/<issue>-<slug>`, `fix/...`, `docs/...` or `chore/...`. Small commits; every commit passes `task all`.
3. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/); release-please builds the changelog from them.
4. Open a PR with **What changed**, **What was tested**, **Risks**, **Concept**, and `Closes #<issue>`. The owner squash-merges.
5. Record significant decisions as one row in [docs/decisions.md](docs/decisions.md). Update README and docs in the same PR.

Ground rules: free tiers only; exact dependency pins with `uv.lock` committed; never commit data or secrets; never weaken a failing test; never use a `*_test` split for training, tuning or thresholds.
