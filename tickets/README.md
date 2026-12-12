# Tickets

Numbering: `T-<phase><nn>`, for example T-101 = phase P1, ticket 01. Branch: `ticket/T-101-project-skeleton`.

| Ticket | Title | Lane | Owner | Depends on | Status |
|---|---|---|---|---|---|
| [T-001](T-001-write-spec.md) | Write SPEC.md | shared | agent | — | done |
| [T-002](T-002-accounts-and-keys.md) | Create free accounts and add keys | shared | **owner** | — | todo |
| [T-003](T-003-write-adrs.md) | ADRs 0001–0013 | shared | agent | T-001 | done |
| [T-101](T-101-project-skeleton.md) | uv skeleton, Taskfile, pre-commit | shared | agent | T-001 | done |
| [T-102](T-102-ci-and-repo-hygiene.md) | CI workflow and repo hygiene | ci | agent | T-101, T-002 | todo |
| [T-103](T-103-claude-hooks-agents-skills.md) | Claude hooks, subagents, skills | agent | agent | T-101 | todo |
| [T-104](T-104-docker-and-api-stub.md) | Docker Compose and API stub | serving | agent | T-101 | todo |
| [T-105](T-105-docs-site-and-repo-files.md) | Docs site and repo files | docs | agent | T-101, T-002 | todo |
| [T-106](T-106-p1-close.md) | Close P1 | shared | agent | T-101–T-105 | todo |

**Order:** T-101 first, in the lead session; it adds every P1 dependency, so no later P1 ticket touches `pyproject.toml` or `uv.lock`. Then T-102 (ci lane), T-103 (agent lane), T-104 (serving lane) and T-105 (docs lane) run in parallel, one worktree each, because their files do not overlap (CLAUDE.md lanes). T-102 and T-105 also wait for T-002, which the owner does in parallel. T-106 closes the phase.
