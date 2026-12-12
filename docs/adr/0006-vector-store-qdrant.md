# 0006: Qdrant as the vector store

- Status: accepted
- Date: 2026-12-12

## Context
Topic filtering is the core feature (SPEC §7), so payload filtering must be fast and first-class.

## Decision
**Qdrant**: in-memory local mode in unit tests, the Docker image locally and in integration tests, the Qdrant Cloud free cluster in deploys. If the cloud cluster is suspended or removed, fall back to an embedded index built into the image.

## Alternatives considered
- Chroma: simpler, weaker filtering and ops story.
- pgvector: needs a Postgres to run.
- FAISS: no payload filtering.

## Consequences
One client library across all environments. The free cloud cluster may be suspended after inactivity, and the embedded fallback covers that.
