# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private reporting instead: the repository's **Security** tab, then **Report a vulnerability** (private vulnerability reporting). If that is unavailable, contact the owner, Sidarth Roy, through the email on their GitHub profile.

Include what you found, how to reproduce it, and the affected commit or version. This is a personal project: expect an acknowledgement within about a week, not a service-level agreement.

## Supported versions

Only the latest release and the `main` branch receive fixes. The project is pre-1.0.

| Version | Supported |
|---|---|
| `main` and latest 0.x release | Yes |
| Anything older | No |

## Secret-handling rules

- Secrets live only in GitHub Actions secrets, Render environment variables and the local `.env` file. `.env` is git-ignored and never committed.
- `.env.example` lists every variable with a placeholder value only.
- Never paste a key or token into an issue, PR, commit message, log or screenshot.
- Credentials live only in `.env` (git-ignored) and GitHub secrets; they are never committed or pasted into issues.
- If a secret is exposed, revoke it at the provider first, then replace it. Removing it from git history is not enough.
- CI runs gitleaks, CodeQL and Trivy (SPEC N7). The container runs as a non-root user.
- Datasets are never committed (SPEC R5.1).
