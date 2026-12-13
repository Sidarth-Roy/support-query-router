# T-106: Close P1: fresh-clone check and learning note

- Phase: P1
- Lane: shared
- Owner: agent (lead session)
- Depends on: T-101 to T-104
- Model: sonnet
- Status: todo

## Goal
Prove P1's "done when" checks (a fresh clone passes `task install && task all`; `task up` serves `/healthz`) and write the learning note.

## Steps
1. `fresh-clone-checker` clones the repo into a temp folder and runs `task install && task all` and `task up` from the README only. It reports every failing step.
2. Write `docs/learning/P1-foundations.md`: CI as a contract, lock files, hooks vs instructions. Include links to the files, 3 interview questions with answers.
3. Propose the next tickets for gate 1.

## Done when
- [ ] Fresh-clone report shows no failures
- [ ] Learning note merged
- [ ] P2 ticket list sent to the owner for approval
