---
name: write-ticket
description: Create a new ticket file tickets/T-<phase><nn>-<slug>.md from tickets/TEMPLATE.md. Use when asked to write, add or split a ticket.
---

# Write a ticket

Tickets are shared files (CLAUDE.md lane `shared`): only the lead session writes them.

1. Read SPEC.md requirements the ticket covers, PLAN.md for the phase, and tickets/TEMPLATE.md.
2. Pick the id: `T-<phase digit(s)><nn>`, next free number in that phase (list tickets/ to check). Slug: lowercase words joined by hyphens.
3. Copy TEMPLATE.md to `tickets/T-<id>-<slug>.md` and fill every section:
   - Phase, Lane (one lane from CLAUDE.md), Owner, Depends on, Model (sonnet by default, opus for tricky ML work, haiku for trivial), Status: todo.
   - Goal: one or two sentences.
   - Files: only files inside the lane.
   - Acceptance tests: runnable commands or tests, written so they can be written first.
   - Done when: checkbox list, each item verifiable.
   - Notes: SPEC requirement ids, ADRs, docs pages.
4. Keep it to half a session to one session of work; split it otherwise.
5. Add the ticket to tickets/README.md if that file keeps an index.
6. Report the path and a one-line summary. Do not start the ticket.
