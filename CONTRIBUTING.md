# Contributing

1. Read [SPEC.md](SPEC.md) and the ticket in [tickets/](tickets/README.md). If they conflict, stop and ask.
2. One ticket per branch, `ticket/T-<id>-<slug>`. Small commits; every commit passes `task all`.
3. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`, `refactor:`); release-please builds the changelog from them.
4. Open a PR with **What changed**, **What was tested**, **Risks** and a short **Concept** paragraph. The owner merges.
5. Record significant decisions as ADRs in `docs/adr/`. Update README and docs in the same branch.

Ground rules: free tiers only; exact dependency pins with `uv.lock` committed; never commit data or secrets; never weaken a failing test; never use a `*_test` split for training, tuning or thresholds. Agents also follow [CLAUDE.md](CLAUDE.md).
