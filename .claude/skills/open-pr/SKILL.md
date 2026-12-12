---
name: open-pr
description: Open a pull request for the current ticket branch with the required body (What changed, What was tested, Risks, Concept). Never merges.
---

# Open a PR

1. Run `task all` and fix failures. Run the `reviewer` subagent (plus `ml-auditor` for data or model PRs, `security-reviewer` for serving, infra or CI PRs) and address blockers.
2. Confirm `git status` is clean and commits follow Conventional Commits.
3. Ask before pushing (`git push` is an ask rule): `git push -u origin <branch>`.
4. Create the PR with `gh pr create --base main --title "<type>: <summary> (T-<id>)" --body-file <file>`; the body has exactly:

```
## What changed
Files and behaviour, as bullets.

## What was tested
Commands run and their results (paste the output summary).

## Risks
Risks, open questions, follow-ups, owner gates (e.g. settings.json changes need owner approval).

## Concept
Short paragraph on the idea behind the change, linking the docs page used.
```

5. Every number in the body cites an MLflow run ID or a command output shown in the PR.
6. Never merge or approve (`gh pr merge` is denied; merging is an owner gate). Report the PR URL and stop.
