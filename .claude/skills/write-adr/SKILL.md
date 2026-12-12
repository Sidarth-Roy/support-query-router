---
name: write-adr
description: Write a new architecture decision record from docs/adr/0000-template.md using the next number, and add it to docs/adr/README.md. Use when a significant decision is made.
---

# Write an ADR

docs/adr/ is a shared path (lead session only, CLAUDE.md).

1. List docs/adr/ and take the next free four-digit number (highest NNNN + 1).
2. Copy docs/adr/0000-template.md to `docs/adr/NNNN-<short-kebab-title>.md`.
3. Fill in: title, Status (`proposed` unless the owner accepted it), Date (today, YYYY-MM-DD), Context (forces, link the SPEC requirement), Decision (one or two sentences), Alternatives considered (option: why not), Consequences (easier, harder, follow-ups).
4. Add a row to the table in docs/adr/README.md: `| [NNNN](NNNN-title.md) | Short decision | status |`, keeping numeric order.
5. Never record secrets or account details. Report the path.
