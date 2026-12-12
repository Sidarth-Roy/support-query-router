# T-105: Docs site and standard repo files

- Phase: P1
- Lane: docs
- Owner: agent
- Depends on: T-101, T-002 (Pages enabled)
- Model: sonnet
- Status: merged locally; GitHub checks pending T-002

## Goal
A MkDocs Material site on GitHub Pages, plus the files every serious public repo has.

## Files
mkdocs.yml, .github/workflows/docs.yml, docs/index.md, docs/setup.md (the owner setup steps from T-002, kept for future reference), docs/costs.md (skeleton),
docs/learning/README.md, docs/runbooks/README.md, docs/model-cards/README.md, README.md (skeleton with badges and quickstart),
LICENSE (MIT, "Sidarth Roy"), SECURITY.md, CONTRIBUTING.md, release-please config files

## Requirements
- The docs site includes the ADR index and SPEC.
- `mkdocs build --strict` in docs.yml; deploy to Pages only on push to main.
- release-please manages versioning and CHANGELOG from Conventional Commits.

## Done when
- [ ] `mkdocs build --strict` passes locally (output shown)
- [ ] After merge, the Pages site is live (owner enables Pages if needed)
