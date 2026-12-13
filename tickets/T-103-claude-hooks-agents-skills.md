# T-103: Claude Code hooks, subagents and first skills

- Phase: P1
- Lane: agent
- Owner: agent (the change to `.claude/settings.json` needs owner approval in the PR)
- Depends on: T-101
- Model: sonnet
- Status: merged locally; GitHub checks pending T-002

## Goal
The agent setup enforces the rules that must never break, and the review subagents exist.

## Files
.claude/settings.json (add hooks; keep the existing deny and ask rules), .claude/hooks/format_python.py,
.claude/agents/{reviewer,ml-auditor,security-reviewer,test-runner,fresh-clone-checker}.md,
.claude/skills/{write-ticket,write-adr,start-ticket,open-pr}/SKILL.md

## Requirements
- `PostToolUse` on Edit|Write: if the edited file is `.py`, run `uv run ruff format` and `uv run ruff check --fix` on that file only (read the path from the hook's stdin JSON). Hook scripts run with `uv run python`, which works on Windows and Linux.
- `Stop` hook: `task test`; on failure exit code 2, so Claude keeps working. If the stdin JSON has `stop_hook_active: true` (Claude is already continuing because of this hook), exit 0 and print the failures instead, so a test that cannot pass does not loop forever.
- Verify the hook event names, matcher syntax and stdin schema against the official hooks docs before writing them (https://code.claude.com/docs/en/hooks-guide). Show the docs section used.
- Subagents: `reviewer`, `ml-auditor`, `security-reviewer`, `test-runner`, `fresh-clone-checker`. `reviewer`, `ml-auditor` and `security-reviewer` get `tools: Read, Grep, Glob`; `test-runner` uses `model: haiku`.
- Skills: `name` and `description` frontmatter. `open-pr` writes the PR body in the template format.

## Acceptance tests
- Edit a .py file with bad formatting: it is reformatted automatically.
- Break a test, ask Claude to finish: the Stop hook sends it back.
- Ask Claude to read `.env`: denied. Ask it to run `gh pr merge`: denied.

## Done when
- [ ] All three behaviours shown with output
- [ ] `/agents` lists the five subagents
