# Tickets

`T-<phase><nn>`, one branch each: `ticket/T-<id>-<slug>`. New tickets copy [TEMPLATE.md](TEMPLATE.md).

| Ticket | Title | Lane | Status |
|---|---|---|---|
| [T-001](T-001-write-spec.md) | Write SPEC.md | shared | done |
| [T-002](T-002-accounts-and-keys.md) | Create free accounts and add keys | **owner** | todo |
| [T-003](T-003-write-adrs.md) | ADRs 0001–0013 | shared | done |
| [T-101](T-101-project-skeleton.md) | uv skeleton, Taskfile, pre-commit | shared | done |
| [T-102](T-102-ci-and-repo-hygiene.md) | CI workflow and repo hygiene | ci | merged; GitHub run pending |
| [T-103](T-103-claude-hooks-agents-skills.md) | Claude hooks, subagents, skills | agent | merged; GitHub run pending |
| [T-104](T-104-docker-and-api-stub.md) | Docker Compose and API stub | serving | done locally; GitHub run pending |
| [T-106](T-106-p1-close.md) | Close P1 | shared | todo |
| [T-108](T-108-slim-down.md) | Slim down the stack (ADR 0018) | shared | done |
| [T-203](T-203-llm-jury.md) | LLM jury: label audit and retraining labels | data + models | blocked on T-002 |
| [T-204](T-204-knowledge-base.md) | Northwind Bank knowledge base | kb | blocked on T-002 |
| [T-205](T-205-dataset-card-and-p2-note.md) | Dataset card and P2 learning note | docs | todo |
| [T-206](T-206-banking77-data-pipeline.md) | Banking77 data pipeline | data | done |
| [T-207](T-207-held-out-oos-dev.md) | Held-out OOS dev intents; logreg v3 | data + models | in review |
| [T-301](T-301-logreg-baseline.md) | Embeddings and logreg baseline | models | done (v1) |
| [T-302](T-302-eval-harness-calibration-threshold.md) | Eval harness, calibration, threshold | models | done |
| [T-303](T-303-model-card-and-p3-note.md) | logreg model card and P3 learning note | docs | todo |
| [T-304](T-304-retrain-with-oos-class.md) | Retrain logreg with OUT_OF_SCOPE class | models | done (precision target missed) |

Removed in T-108 (see git history): T-105 (docs site), T-201 and T-202 (legacy airline pipeline).
