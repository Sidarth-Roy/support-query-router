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

## P3: logreg baseline

### What was built

A logistic regression on `bge-small` embeddings with an `OUT_OF_SCOPE` class, a training command that logs to local MLflow and registers the model (`task train`), and one eval command that writes the report, JSON, plots and the threshold file (`task eval`). Results: [reports/eval/logreg-v3.md](../reports/eval/logreg-v3.md), summarised in the [model card](model-cards/logreg.md).

### Concepts

**Calibration.** A model is calibrated when, of all predictions made with confidence 0.8, about 80% are right. Raw scores from logistic regression or a neural net often are not. A calibrator is a small 1-D map from raw score to probability, fitted on held-out data: temperature scaling (one parameter), sigmoid / Platt (two), or isotonic (a monotone step function, flexible but needs more data). Docs: [scikit-learn, probability calibration](https://scikit-learn.org/stable/modules/calibration.html); Guo et al., 2017, [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599).

**ECE (expected calibration error).** Bin predictions by confidence, then take the row-weighted mean of |accuracy - mean confidence| over bins. 0 is perfect. The method was picked by 5-fold cross-validated ECE on dev, so the choice is not judged on the rows it was fitted to. v3: isotonic, ECE 0.008 on `realworld_test` (logreg-v3.md).

**Threshold choice.** Routing trades precision for coverage: a higher threshold routes fewer queries but gets more of them right. SPEC R6.5 fixes the rule in advance: the smallest `t` such that every `t' >= t` routing at least 50 dev rows has routed precision >= 0.97. The "every `t' >= t`" part avoids a lucky dip, and the 50-row floor avoids a threshold that routes almost nothing. It is fitted on `realworld_dev` + `oos_dev` and only reported on test. v3: `t = 0.7547`, 0.979 precision on dev (logreg-v3.md).

### The precision miss, and why the dev set was not changed again

v2 scored 0.967 routed precision on test against 0.97 ([logreg-v2.md](../reports/eval/logreg-v2.md)). The dev set had only 6% out-of-scope rows against 24.5% on test, so the threshold could not see out-of-scope errors. ADR 0017 fixed the dev set's design, and the report says this was decided after seeing the v2 test result.

v3 still scores 0.967 [0.960, 0.974]. In-scope routed precision is 0.978; the miss is 31 routed `oos_test` rows (3.1%) against 1.0% of `oos_dev`. The held-out CLINC intents in `oos_dev` are easier to reject than CLINC's `oos` rows in `oos_test`.

Changing the dev set again to close this gap would mean choosing the dev set by its test score. After a few rounds the test set acts as a dev set, and its number no longer estimates new traffic (the "garden of forking paths"). So the miss is recorded, the target stays, and the next models (encoder, LLM) are judged on the same frozen rules.

### Check yourself

1. *Isotonic won on dev. When would you prefer temperature scaling?*
   With few dev rows: isotonic has many free steps and can overfit; temperature has one parameter and keeps the ranking.
2. *Why not pick the threshold that gives exactly 0.97 on test?*
   That fits the threshold to test. The reported precision would be biased up and the test set would stop being an honest estimate.
3. *Routed precision on in-scope rows is 0.978, but overall 0.967. What does that tell you?*
   Topic errors are fine; the errors are out-of-scope queries routed with high confidence. Fix that with better out-of-scope data or a stronger model, not by moving the threshold on test.
