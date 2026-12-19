# Runbook: roll back a deploy

Use this when a deploy breaks staging or production: `/readyz` is not 200, errors jump, or answers
are wrong. Rolling back puts the previous image back; it does not change `main`. Target: back to
ready within 5 minutes (SPEC N10).

## Steps

1. **Pick the last good image.** Every successful `image.yml` push run is an image tag:

   ```bash
   gh run list -w image.yml -e push -s success --json headSha,createdAt
   ```

   For a release, the tag's commit is `git rev-list -n 1 support-query-router-vX.Y.Z`.

2. **Roll back.**
   - Staging:

     ```bash
     gh workflow run rollback.yml --ref main -f environment=staging -f sha=<sha>
     ```

   - Production: run it from a release tag made after `rollback.yml` merged (the `production`
     environment only accepts release tags), then approve the run in Actions:

     ```bash
     gh workflow run rollback.yml --ref support-query-router-vX.Y.Z -f environment=production -f sha=<sha>
     ```

3. **Check.** `curl https://<service>.onrender.com/readyz` returns 200, and
   `curl https://<service>.onrender.com/openapi.json` shows the expected `info.version`.
   A sleeping free service takes about a minute to answer.

4. **Fix forward.** Fix the bug on `main` with a normal PR. The next deploy replaces the
   rolled-back image. To return to the latest `main` image without a new commit, re-run the last
   successful `deploy` run on `main`.

## Rehearsals

| Date | Service | From → to | Result |
|---|---|---|---|
| 2026-12-19 | staging | 0.6.0 → 0.5.0 (`33b9d3c`) → 0.6.0 | `rollback.yml` run succeeded in 13 s (14:31:18–14:31:31 UTC, `gh run list -w rollback.yml`); the owner checked staging served 0.5.0, then re-ran the `main` deploy; `/openapi.json` showed 0.6.0 again |
