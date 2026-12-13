# Tickets

Numbering: `T-<phase><nn>`, for example T-101 = phase P1, ticket 01. Branch: `ticket/T-101-project-skeleton`.

| Ticket | Title | Lane | Owner | Depends on | Status |
|---|---|---|---|---|---|
| [T-001](T-001-write-spec.md) | Write SPEC.md | shared | agent | — | done |
| [T-002](T-002-accounts-and-keys.md) | Create free accounts and add keys | shared | **owner** | — | todo |
| [T-003](T-003-write-adrs.md) | ADRs 0001–0013 | shared | agent | T-001 | done |
| [T-101](T-101-project-skeleton.md) | uv skeleton, Taskfile, pre-commit | shared | agent | T-001 | done |
| [T-102](T-102-ci-and-repo-hygiene.md) | CI workflow and repo hygiene | ci | agent | T-101, T-002 | merged; GitHub run pending |
| [T-103](T-103-claude-hooks-agents-skills.md) | Claude hooks, subagents, skills | agent | agent | T-101 | merged; GitHub run pending |
| [T-104](T-104-docker-and-api-stub.md) | Docker Compose and API stub | serving | agent | T-101 | done locally; GitHub run pending |
| [T-105](T-105-docs-site-and-repo-files.md) | Docs site and repo files | docs | agent | T-101, T-002 | merged; GitHub run pending |
| [T-106](T-106-p1-close.md) | Close P1 | shared | agent | T-101–T-105 | todo |
| [T-201](T-201-data-pipeline-bitext.md) | Bitext ingest, taxonomy, dedupe, split | data | agent | P1 | done (v1.0 airline; superseded by T-206) |
| [T-202](T-202-realworld-and-oos-sets.md) | Real-world and out-of-scope eval sets | data | agent | T-201 | done (v1.0 airline; superseded by T-206) |
| [T-203](T-203-llm-jury.md) | LLM jury: label audit and retraining labels (SPEC v1.1 R5.8) | data + models | agent | T-202, **T-002** | blocked |
| [T-204](T-204-knowledge-base.md) | Northwind Bank knowledge base | kb | agent | **T-002** | blocked |
| [T-205](T-205-dataset-card-and-p2-note.md) | Dataset card and P2 learning note | docs | agent | T-206 | todo |
| [T-206](T-206-banking77-data-pipeline.md) | Banking77 data pipeline (SPEC v1.1) | data | agent | SPEC v1.1 | done |
| [T-207](T-207-held-out-oos-dev.md) | Held-out OOS dev intents; retrain and re-evaluate logreg v3 (SPEC v1.2) | data + models | agent | T-304 | todo |
| [T-301](T-301-logreg-baseline.md) | Embeddings and logreg baseline | models | agent | T-201, T-202 | done (v1 baseline, fails real-world targets) |
| [T-302](T-302-eval-harness-calibration-threshold.md) | Eval harness, calibration, threshold | models | agent | T-301 | done |
| [T-303](T-303-model-card-and-p3-note.md) | logreg model card and P3 learning note | docs | agent | T-302 | todo |
| [T-304](T-304-retrain-with-oos-class.md) | Retrain logreg with OUT_OF_SCOPE class | models | agent | T-206 | done (precision target missed) |

**Order:** T-101 first, in the lead session; it adds every P1 dependency, so no later P1 ticket touches `pyproject.toml` or `uv.lock`. Then T-102 (ci lane), T-103 (agent lane), T-104 (serving lane) and T-105 (docs lane) run in parallel, one worktree each, because their files do not overlap (CLAUDE.md lanes). T-102 and T-105 also wait for T-002, which the owner does in parallel. T-106 closes the phase.

**P2–P3 (v1.1):** T-206 → T-304 → T-303, with T-205 after T-206. Done (v1.0): T-201 → T-202 → T-301 → T-302; with T-205 after T-202. T-203 and T-204 wait for the owner's API keys (T-002). The primary model comparison uses only `dataset_map` rows (SPEC R5.12), so P3 does not depend on the jury.
