# Setup (owner steps)

One-off steps only the repo owner can do.

1. **Accounts** (free, no card): Groq, Google AI Studio (Gemini), Kaggle, Render, Qdrant Cloud. See [costs](costs.md).
2. **Keys.** Copy `.env.example` to `.env` (git-ignored) and fill in the values. Add the same names as GitHub secrets when a workflow needs them. Never paste a key into a chat, issue or commit.
3. **Kaggle.** Save the API token as `%USERPROFILE%\.kaggle\access_token`.
4. **Protect `main`.** Ruleset: require a PR, passing checks and linear history; block force pushes. Allow squash merge only.
5. **Environments.** `staging` (branch `main`) and `production` (tags `v*`, owner approval).
6. **Check.** `task check-env` lists which keys are set without printing any value.
