# 0013: Static demo page instead of Gradio

- Status: accepted
- Date: 2026-12-12

## Context
The API, with all three models, must stay under 450 MB resident memory on Render's 512 MB free tier (SPEC N2). Gradio running in the same process adds a large dependency tree and memory.

## Decision
`/ui` is a static HTML + vanilla JS page served by FastAPI. It calls `/v1/classify` and `/v1/search` and shows the three classifiers side by side.

## Alternatives considered
- Gradio in-process: memory and image size.
- Gradio or Streamlit as a separate service: a second free service, plus a cross-service API key.

## Consequences
A little more front-end code, but no extra dependencies, and the demo always matches the real API.
