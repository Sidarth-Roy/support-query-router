# Learning notes

One short section per phase: what was built, the concepts, and questions to check yourself.

## P1: foundations

### What was built

A `src/` Python 3.12 package managed by uv, commands in `Taskfile.yml`, pre-commit hooks, GitHub Actions CI, a hardened API image with a Compose stack (API + Qdrant), and the repo rules: issues, branches, Conventional Commits, squash merges.

### Concepts

**uv and the lock file.** `pyproject.toml` pins each direct dependency; `uv.lock` pins the whole tree with hashes. `uv sync --frozen` (`task install`) installs exactly the lock and fails if it is out of date, so a laptop and CI get the same versions. Docs: [uv projects](https://docs.astral.sh/uv/concepts/projects/), [locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/).

**Task.** One `Taskfile.yml` gives the same command names on Windows and Linux, and CI calls the same tasks a developer runs (ADR 0001). Docs: [taskfile.dev usage](https://taskfile.dev/usage/).

**CI as a contract.** [`ci.yml`](../.github/workflows/ci.yml) runs lint, typecheck, tests, a dependency audit, a secret scan and a "no data in git" check on every PR. A rule only counts if a machine checks it; a sentence in a README does not stop a bad merge. Docs: [GitHub Actions](https://docs.github.com/en/actions).

**Pre-commit hooks.** [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) runs ruff, mypy, gitleaks and file checks before each commit, so most CI failures show up locally first. Hooks are local and can be skipped; CI is the real gate. Docs: [pre-commit.com](https://pre-commit.com/).

**Docker.** [`docker/api.Dockerfile`](../docker/api.Dockerfile) builds a multi-stage image that runs as a non-root user; [`compose.yaml`](../docker/compose.yaml) starts the API and Qdrant with health checks, and `task up` waits until both are healthy. Docs: [Dockerfile best practices](https://docs.docker.com/build/building/best-practices/), [Compose](https://docs.docker.com/compose/).

**Linear history and squash merges.** Each PR lands on `main` as one commit, with the PR title as a Conventional Commit message. `main` reads as a list of changes, `git revert` undoes one PR, and release-please builds the changelog from it. Docs: [About merge methods](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/about-merge-methods-on-github), [Conventional Commits](https://www.conventionalcommits.org/).

**GitHub Issues.** One issue per piece of work, with "done when" checks; the PR says `Closes #N`. Docs: [GitHub Issues](https://docs.github.com/en/issues).

### Check yourself

1. *Why `uv sync --frozen` and not `uv sync` in CI?*
   `--frozen` installs the lock as is. Without it uv may re-resolve, so CI could test versions nobody reviewed.
2. *A hook passes locally but CI fails. Which one wins, and why have both?*
   CI wins: it runs on a clean machine for every PR and cannot be skipped. Hooks are a fast local copy of some checks.
3. *What does a squash merge lose, and why accept that?*
   The branch's individual commits. In return each PR is one revertible commit with a clean message for the changelog.
