# Contributing

The project is built in small tickets. The rules for agents are in [CLAUDE.md](CLAUDE.md); humans follow the same workflow.

## Workflow

1. Read [SPEC.md](SPEC.md) and the ticket in [tickets/](tickets/README.md). If they conflict, stop and ask.
2. One ticket per branch, named `ticket/T-<id>-<slug>` (for example `ticket/T-105-docs-site-and-repo-files`). Never mix tickets.
3. Make small commits. Every commit passes tests.
4. Open a pull request. Once T-002 sets up the ruleset, `main` is protected: PR required, green CI, linear history, squash merge. The owner merges; agents never do.
5. PR description sections: **What changed**, **What was tested** (commands and output), **Risks**, and a short **Concept** paragraph linking the docs page used.
6. Log each significant decision as an ADR in `docs/adr/` (copy `0000-template.md`). Update README, docs and model cards in the same branch as the change.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`, `refactor:`. release-please builds the changelog and version bumps from them, so the prefix matters.

## Task commands

```bash
task install      # uv sync --frozen --all-groups
task test         # pytest with coverage
task lint         # ruff format check and lint
task typecheck    # mypy --strict on src/
task all          # lint, typecheck, test
task check-env    # which keys are set (prints no values)
```

Docs: `uv run --group docs mkdocs build --strict` must pass.

## Ground rules

- Free tiers only, no credit card. Ask before adding any paid service.
- Pin every dependency exactly and commit `uv.lock`. Ask before adding one.
- Never commit dataset files or secrets.
- Never weaken, skip or delete a failing test to make it pass.
- The frozen test split is never used for training, tuning or threshold selection.

## For agents

Follow [CLAUDE.md](CLAUDE.md): stay inside your lane's files, show the commands you ran and their output, and end each task with what changed, what was tested, and risks.
