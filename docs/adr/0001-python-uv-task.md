# 0001: Python 3.12, uv and Task

- Status: accepted
- Date: 2026-12-12

## Context
Development happens on Windows (no `make`), CI on Linux. Dependencies must be pinned with a lock file (CLAUDE.md rule 8). The owner's machine has Python 3.14, but ML wheels (torch, onnxruntime, optimum) lag new Python releases.

## Decision
Python **3.12**, managed by **uv** (`uv.lock`, `uv sync --frozen`), `src/` layout. Commands run through **Task** (`Taskfile.yml`), which is already installed on the dev machine and works on Windows and Linux.

## Alternatives considered
- Poetry or pip-tools: slower, two tools where one does.
- Makefile: needs `make`, which Windows lacks.
- Python 3.13/3.14: risk of missing wheels for the ML stack.

## Consequences
CI installs uv and Task. Every command in CLAUDE.md goes through Task, so it is the same locally and in CI.
