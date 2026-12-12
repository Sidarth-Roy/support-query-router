# T-102: CI workflow and repo hygiene

- Phase: P1
- Lane: ci
- Owner: agent
- Depends on: T-101, T-002 (the repo must exist on GitHub)
- Model: sonnet
- Status: merged locally; GitHub checks pending T-002

## Goal
Every PR runs the E1 CI gate (SPEC §10.2), and dependencies and secrets are watched automatically.

## Files
.github/workflows/ci.yml, .github/workflows/codeql.yml, .github/dependabot.yml, .github/PULL_REQUEST_TEMPLATE.md,
.github/ISSUE_TEMPLATE/{bug.yml,ticket.yml}, .gitleaks.toml (if needed)

## Requirements
- ci.yml on pull_request and push to main. Jobs: lint, typecheck, test with coverage, gitleaks, pip-audit, and a **no-data-in-git** check that fails if any tracked file is under `data/` or matches *.onnx, *.parquet or *.csv outside `tests/fixtures/` (SPEC R5.1). DVC's own files are allowed: `*.dvc`, `dvc.lock`, `.gitignore` files inside `data/`.
- Install uv and Task with their official setup actions. Pin every action to a full commit SHA, with the version in a comment.
- Workflow `permissions:` least privilege (`contents: read` by default).
- Dependabot: weekly, `package-ecosystem: uv` (so `uv.lock` is updated) and `github-actions`. Confirm the `uv` ecosystem name in GitHub's Dependabot docs first.
- PR template sections: What changed, What was tested, Risks, Concept (CLAUDE.md rule 14).

## Acceptance tests
- A throwaway PR with a deliberately failing test is red.
- A throwaway PR adding `data/x.csv` is red.

## Done when
- [ ] Both throwaway PRs shown red, then closed
- [ ] A clean PR is green
- [ ] `reviewer` and `security-reviewer` subagents ran on the PR
