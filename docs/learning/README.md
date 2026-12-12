# Learning notes

Delivery gate 5 (SPEC section 13) is that the owner reads a learning note at the end of each phase. The project is also a way to learn the ML lifecycle, so each phase ends with a short note written for that purpose.

## What a note contains

- **What was built** in the phase, in plain language
- **The concept** it demonstrates (for example calibration, data leakage, lock files), with links to the primary docs or paper
- **What surprised us or went wrong**, and what the fix was
- **Check yourself**: two or three questions the reader should be able to answer

## Where they live

One file per phase in this folder, named `P<n>-<slug>.md`, added by the ticket that closes the phase. Each PR also carries a short "Concept" paragraph linking the relevant note.

Notes will appear here as phases finish. The planned reading list per phase is in PLAN.md section 7. Your own reflections go in the [learning log](../learning-log.md).
