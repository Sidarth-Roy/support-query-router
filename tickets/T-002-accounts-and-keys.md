# T-002: Create free accounts and add keys

- Phase: P0
- Lane: shared
- Owner: **owner** (agents never create accounts or handle credentials)
- Depends on: none
- Status: todo

## Goal
Every free service still used (ADR 0018) has an account, and its key is in the local `.env` and, when a workflow needs it, in GitHub secrets.

## Steps for the owner
Follow [docs/setup.md](../docs/setup.md): repo and `gh`, accounts (Groq, Gemini, Kaggle, Render, Qdrant Cloud), keys, Kaggle token, `main` ruleset, release-please permission, then tell the lead session your GitHub username (SPEC D1).

## Agent part (after the owner finishes)
- Re-check the free limits in `docs/costs.md` and update the date.
- `task check-env` reports which keys are set without printing values.

## Done when
- [ ] Repo exists and `main` is protected
- [ ] `task check-env` passes locally
