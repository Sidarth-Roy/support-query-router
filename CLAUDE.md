# CLAUDE.md

## Project
support-query-router: classifies bank customer-support questions (Banking77) into 11 topics before
RAG retrieval, with a confidence fallback to unfiltered search. Three classifiers
(logreg on embeddings, ONNX int8 DistilBERT, Groq LLM) behind one FastAPI service.
SPEC.md is the source of truth. PLAN.md is background. Tickets live in tickets/.
Decisions live in docs/adr/. Python 3.12, uv, Task (Taskfile.yml), Windows dev
machine + Linux CI.

Hard constraints:
- Free tiers only, no credit card. Never add a paid service or resource without asking.
- The API must fit in 512 MB RAM (SPEC N2).
- Never commit dataset files (licences: CDLA-Sharing, CC BY-NC-SA). Data goes through DVC.
- The frozen test split is never used for training, tuning or threshold selection.

## Commands (each exists once the named ticket merges)
- Install: task install            (uv sync --frozen)               [T-101]
- All tests: task test             (uv run pytest)                  [T-101]
- One test file: uv run pytest tests/unit/test_x.py -q              [T-101]
- Lint and typecheck: task lint typecheck                           [T-101]
- Check keys are set (prints no values): task check-env             [T-101]
- Run locally: docker compose -f docker/compose.yaml up -d          [T-104]
- Run API without Docker: uv run uvicorn support_query_router.serving.app:app --port 8000
- Data: task repro   Train: task train   Eval: task eval MODEL=models:/support-router-logreg@candidate  [P3]

## Rules for the agent
0. Do not over-engineer. Build the bare minimum that meets SPEC. Keep code,
   comments, docstrings, README and docs short but human readable.
1. Read SPEC.md and the ticket before starting. If they conflict, stop and ask.
2. Plan before big changes (more than one module, a new dependency, a schema
   or API change). Write the plan and wait for my approval.
3. One small ticket per branch, named ticket/T-<id>-<slug>. Never mix tickets.
4. Write or update tests for every change and run them. Show the command
   you ran and its output.
5. Never weaken, skip or delete a failing test to make it pass. If you think
   a test is wrong, explain why and ask.
6. Don't guess APIs, flags or config keys. Check the official docs or the
   installed package source first. If you can't confirm it, say "I don't know"
   and say what you would check.
7. Never read, print or edit secrets. .env is git-ignored. Add new variables
   to .env.example with placeholder values only.
8. Pin every dependency to an exact version and commit the lock file.
   Ask before adding a new dependency.
9. Commit small working steps with clear messages. Every commit passes tests.
10. Log each significant decision as an ADR in docs/adr/NNNN-title.md:
    context, decision, alternatives, consequences.
11. Update README, docs and model cards in the same branch as the change.
12. End every task with a summary:
    - What changed (files and behaviour)
    - What was tested (commands and results)
    - Risks, open questions and follow-ups

## Agent-built mode
13. Never create accounts, handle credentials, merge PRs or approve deploys.
    Those are owner gates (SPEC §13). Open the PR and stop.
14. Commit messages follow Conventional Commits (feat:, fix:, docs:, test:,
    chore:, ci:, refactor:). PR descriptions have: What changed, What was
    tested, Risks, and a short "Concept" paragraph linking the docs page used.
    Commits and PRs never mention Claude, AI or agents: no Co-Authored-By or
    "Generated with" lines.
15. Every number in a PR, README, model card or report cites an MLflow run ID
    or a file produced by a command shown in the PR.
16. Use the subagents in .claude/agents/: `reviewer` on every PR, `ml-auditor`
    on data or model PRs, `security-reviewer` on serving, infra or CI PRs,
    `test-runner` for long test output.
17. Stay inside your lane's files (below). If a ticket needs another lane's
    files, stop and say so.

## Lanes (file ownership for parallel work)
Each lane also owns the tests for its code: tests/**/test_<module>*.py and
tests/fixtures/<lane>/. Only one ticket per lane runs at a time.
- data:     src/support_query_router/data/, configs/taxonomy.yaml, configs/label_maps/, dvc.yaml, params.yaml, .dvc/config
- kb:       kb/, scripts/draft_kb.py, src/support_query_router/retrieval/
- models:   src/support_query_router/{features,models,training,evaluation}/, prompts/, configs/train_*.yaml, configs/thresholds.yaml, notebooks/, tests/cassettes/
- serving:  src/support_query_router/serving/ (except telemetry.py), docker/, .dockerignore, .github/workflows/image.yml
- infra:    infra/, .github/workflows/deploy*.yml, .github/workflows/rollback.yml
- obs:      src/support_query_router/monitoring/, src/support_query_router/serving/telemetry.py, docs/dashboards/, .github/workflows/drift.yml
- ci:       .github/workflows/{ci,codeql,nightly}.yml, .github/dependabot.yml, .github/PULL_REQUEST_TEMPLATE.md, .github/ISSUE_TEMPLATE/
- agent:    .claude/ (agents, skills, hooks; settings.json changes need owner approval)
- docs:     docs/ (except adr/ and dashboards/), mkdocs.yml, .github/workflows/docs.yml, README.md, LICENSE, SECURITY.md, CONTRIBUTING.md, release-please files
- shared (lead session only, never in parallel): pyproject.toml, uv.lock, Taskfile.yml, CLAUDE.md, SPEC.md, PLAN.md, docs/adr/, tickets/
A ticket that needs a new dependency or Taskfile task asks the lead session,
which adds it on main first.

## Where things are
- Requirements: SPEC.md. Phase plan and "done when" checks: PLAN.md §5.
- Decisions: docs/adr/. Learning notes: docs/learning/. Runbooks: docs/runbooks/.
- Costs and free-tier limits: docs/costs.md.
