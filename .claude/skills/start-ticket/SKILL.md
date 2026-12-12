---
name: start-ticket
description: Start work on a ticket: create branch ticket/T-<id>-<slug> from main, read the ticket and SPEC, and write a plan. Use when told to begin a ticket.
argument-hint: "[ticket id, e.g. T-103]"
---

# Start a ticket

1. Find `tickets/$ARGUMENTS-*.md` and read it fully. Read CLAUDE.md and the SPEC sections the ticket cites. If the ticket and SPEC conflict, stop and ask.
2. Check the working tree is clean (`git status`). Create the branch from main: `git switch main && git switch -c ticket/T-<id>-<slug>` (slug = the ticket's file name after the id). In a worktree, branch from main's tip instead of switching.
3. Confirm the ticket's Lane and that every file in Files is inside that lane. If another lane's files are needed, stop and say so.
4. Check each dependency ticket is merged; if not, stop.
5. Verify any API, flag or config key you plan to use against official docs or installed source (CLAUDE.md rule 6).
6. Write the plan: files to touch, tests to write first, commands to run. For changes spanning more than one module, a new dependency, or a schema or API change, wait for approval before coding.
7. Then: failing test first, code, `task all`, small Conventional Commits.
