# T-108: Slim down the stack

- Phase: P1
- Lane: shared (owner-approved, all lanes)
- Owner: lead session
- Depends on: T-207
- Status: done

## Goal
Apply ADR 0018: drop DagsHub, Upstash, Grafana Cloud, Terraform, MkDocs, the nightly workflow, PLAN.md and the legacy airline pipeline; replace Redis with an in-process cache (SPEC R8.4) and Terraform with a planned `render.yaml`; trim SPEC, README and docs; harden the local Compose setup and add `task up` / `task down`.

## Done when
- [x] `task all` passes; `dvc status` is up to date
- [x] `docker compose -f docker/compose.yaml config` is valid
- [x] `git grep -i` for dagshub, upstash, terraform and mkdocs finds only ADR history and the kept shell-guard deny rules (`.claude/settings.json`, `.claude/hooks/guard_shell.py` and its test)
