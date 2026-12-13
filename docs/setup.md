# Setup (owner steps)

These are the one-off steps only the repo owner can do. Agents never create accounts or handle credentials (CLAUDE.md rule 13). This page is the permanent copy of ticket T-002.

## 1. Install the GitHub CLI

```powershell
winget install GitHub.cli
gh auth login
```

## 2. Create the repository

Create a **public** GitHub repo named `support-query-router` and push this folder. The agent prepares the commit; you push.

## 3. Create the free accounts

All are free and need no card (Render: see the note in [Costs](costs.md)).

| Service | Used for |
|---|---|
| DagsHub | MLflow tracking, registry, DVC remote |
| Groq | LLM classifier and jury |
| Google AI Studio (Gemini) | Second jury model |
| Kaggle | GPU training |
| Render | API hosting |
| Qdrant Cloud | Vector store |
| Upstash | Redis cache |
| Grafana Cloud | Observability |
| Terraform Cloud | Terraform state |

## 4. Create keys and store them

For each service create an API key or token, then put it in both places, using the variable names from `.env.example`:

1. The local `.env` file (copy `.env.example` to `.env`; it is git-ignored).
2. GitHub, **Settings, Secrets and variables, Actions**, with the same names.

Never paste a key into a chat, issue or commit. See [SECURITY.md](https://github.com/<github-user>/support-query-router/blob/main/SECURITY.md).

## 5. Kaggle credentials

Download `kaggle.json` to `%USERPROFILE%\.kaggle\kaggle.json`. The Kaggle CLI reads it; agents are denied from reading it.

## 6. Protect `main`

GitHub, repo, **Settings, Rules, Rulesets, New branch ruleset**, target `main`. Turn on:

- Require a pull request before merging
- Require status checks to pass (add the CI checks once T-102 has run once)
- Require linear history
- Block force pushes

## 7. Enable GitHub Pages

**Settings, Pages, Source: GitHub Actions.** The docs workflow deploys to the `github-pages` environment on every push to `main`.

Also allow release-please to open PRs: **Settings, Actions, General, Workflow permissions**, tick "Allow GitHub Actions to create and approve pull requests".

## 8. Tell the lead session your GitHub username

This resolves SPEC D1 and replaces the `<github-user>` placeholder in the README, badges and image names.

## 9. Check locally

```bash
task check-env
```

It reports which variables are set without printing any value. After the owner steps, the agent records each service's verified limits in [Costs](costs.md).
