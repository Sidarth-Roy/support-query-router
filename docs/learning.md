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

## P2: data

### What was built

A DVC pipeline (`dvc.yaml`) that downloads Banking77 and CLINC150 at pinned revisions, maps 77 intents to 11 topics, dedupes, validates with Pandera, splits, and builds the out-of-scope sets. `task repro` rebuilds everything with seed 42 and writes two reports: [b77_split_report.md](../reports/data/b77_split_report.md) and [eval_sets_report.md](../reports/data/eval_sets_report.md). The [dataset card](dataset-card.md) summarises them.

### Concepts

**Data versioning.** Git holds code and small files; DVC holds a hash of each data file in `dvc.lock` and the files themselves in a cache. A stage reruns only when the hash of one of its inputs changes, so `dvc repro` on a clean clone gives the same output hashes. Docs: [DVC get started](https://dvc.org/doc/start), [dvc.lock](https://dvc.org/doc/user-guide/project-structure/dvcyaml-files#dvclock-file).

**Leakage and grouped splits.** If the same question, or a near copy of it, is in train and test, the test score measures memory, not generalisation. A random row split cannot prevent this. So near-duplicates are clustered first (MinHash LSH, Jaccard >= 0.9, [datasketch LSH](https://ekzhu.com/datasketch/lsh.html)) and the cluster ID is the group: a whole group goes to one split. `StratifiedGroupKFold` does this while keeping intent shares even across splits ([scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html), [cross-validation with groups](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold)). A final check runs the same LSH index over all seven splits and fails if any cluster spans two.

**Why a frozen test set.** Every decision made after looking at a score (a hyperparameter, a threshold, a calibration method) fits the set it was measured on. If that set is the test set, the reported number is biased upward and no longer estimates new traffic. So there are three roles: `b77_val` picks `C`, `realworld_dev` + `oos_dev` fit calibration and the threshold, and `*_test` is only reported (SPEC R5.5, ADR 0012). Background: [scikit-learn, cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).

### What went wrong, and the fix

1. **The first domain had no real-world coverage.** The airline version trained on synthetic Bitext text and tested on real tweets that covered only 2 of 11 topics. It scored macro F1 0.997 on synthetic test but 0.448 on real-world text, and no threshold qualified ([logreg-v1.md](../reports/eval/logreg-v1.md), MLflow eval run `9dd64ec4794f4a67a3816ab032f56272`). More modelling would not fix missing data. Fix: switch to Banking77 (real queries, all topics covered) with CLINC150 for out-of-scope ([ADR 0014](adr/0014-switch-to-banking77.md)).
2. **Hashes differed between Windows and Linux.** DVC hashes source files byte by byte. A Windows checkout with CRLF line endings gave different dependency hashes in `dvc.lock` than Linux CI. Fix: `.gitattributes` forces LF (`* text=auto eol=lf`), `core.autocrlf false`, and the lock was recomputed from LF sources (commit `5b2c11d`). Docs: [gitattributes eol](https://git-scm.com/docs/gitattributes#_eol).
3. **The out-of-scope dev set did not look like test.** It was 6% out of scope against 24.5% in the test mixture, so the threshold never saw enough out-of-scope rows ([ADR 0017](adr/0017-held-out-oos-dev-intents.md)). Fix: hold out whole CLINC intents and size `oos_dev` to the test share. This was decided after a test result was seen, which the eval report discloses.

### Check yourself

1. *Why is a random 70/15/15 split not enough here?*
   Near-duplicate questions would land on both sides, so test rows would be partly memorised. Grouping by near-duplicate cluster keeps each family of questions in one split.
2. *Why fit the threshold on a dev set and not on `b77_val` or test?*
   Test must stay unseen to give an honest estimate. `b77_val` is already used to pick `C`; reusing it for the threshold would fit two choices to one small set. A separate dev set that mirrors the test mixture, including out-of-scope rows, is what the threshold should be fitted to.
3. *Two machines run `dvc repro` on the same commit and get different hashes. What do you check first?*
   Line endings and other byte-level differences in tracked inputs (`git ls-files --eol`), then unpinned sources or unseeded randomness.
