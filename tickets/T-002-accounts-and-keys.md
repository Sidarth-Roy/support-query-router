# T-002: Create free accounts and add keys

- Phase: P0
- Lane: shared
- Owner: **owner** (agents never create accounts or handle credentials)
- Depends on: none
- Status: todo

## Goal
Every free service the project uses has an account, and its key is in GitHub secrets and the local `.env`.

## Steps for the owner
1. Install the GitHub CLI: `winget install GitHub.cli`, then `gh auth login`.
2. Create a **public** GitHub repo named `support-query-router` and push this folder (the agent prepares the commit; you push).
3. Create free accounts (no card): DagsHub, Groq, Google AI Studio (Gemini), Kaggle, Render, Qdrant Cloud, Upstash, Grafana Cloud, Terraform Cloud.
4. For each, create an API key or token. Put it in:
   - the local `.env` file, using the variable names in `.env.example` (created by T-101), and
   - GitHub → Settings → Secrets and variables → Actions, with the same names.
5. Kaggle: download `kaggle.json` to `%USERPROFILE%\.kaggle\kaggle.json`. The CLI reads it; agents are denied from reading it.
6. Protect `main`: GitHub → repo → Settings → Rules → Rulesets → New branch ruleset → target `main`. Turn on "Require a pull request before merging", "Require status checks to pass" (add the CI checks once T-102 has run once), "Require linear history" and "Block force pushes".
7. Enable GitHub Pages: Settings → Pages → Source: GitHub Actions (needed by T-105).
8. Tell the lead session your GitHub username, so SPEC D1 can be resolved.

## Agent part (after the owner finishes)
- Record each service's free limits, with today's date and a link, in `docs/costs.md`.
- Run `task check-env` locally; it reports which keys are set without printing their values. (CI gets secrets per job later, in the tickets that need them; there is no CI check-env.)

## Done when
- [ ] Repo exists, `main` is protected, Pages source is GitHub Actions
- [ ] `task check-env` passes locally
- [ ] `docs/costs.md` has one row per service, each verified on signup
