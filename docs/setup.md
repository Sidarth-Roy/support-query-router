# Setup (owner steps)

One-off steps only the repo owner can do. Agents never create accounts or handle credentials (CLAUDE.md rule 13).

1. **Repository.** Create a public GitHub repo `support-query-router` and push. Install the GitHub CLI (`winget install GitHub.cli`, then `gh auth login`).
2. **Accounts** (free, no card): Groq, Google AI Studio (Gemini), Kaggle, Render, Qdrant Cloud. See [costs](costs.md).
3. **Keys.** Copy `.env.example` to `.env` (git-ignored) and fill in the values. Add the same names as GitHub Actions secrets when a workflow needs them. Never paste a key into a chat, issue or commit.
4. **Kaggle.** Put `kaggle.json` in `%USERPROFILE%\.kaggle\`. The Kaggle CLI reads it; agents are denied from reading it.
5. **Protect `main`.** Settings, Rules, new branch ruleset on `main`: require a PR, passing status checks and linear history; block force pushes.
6. **release-please.** Settings, Actions, General: allow GitHub Actions to create pull requests.
7. **Check.** `task check-env` lists which keys are set without printing any value.
