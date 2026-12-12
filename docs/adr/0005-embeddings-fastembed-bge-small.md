# 0005: bge-small embeddings via FastEmbed

- Status: accepted
- Date: 2026-12-12

## Context
Embeddings feed both vector search and the `logreg` classifier. The serving container has 512 MB RAM and the dev machine has no CUDA GPU (SPEC N2).

## Decision
`BAAI/bge-small-en-v1.5` (384-d) through **FastEmbed**, which runs ONNX without torch.

## Alternatives considered
- sentence-transformers: pulls in torch, which is too large for the image.
- Larger embedding models (bge-base, e5-large): better quality, too slow and big for 0.1 vCPU / 512 MB.
- Hosted embedding APIs: network hop, rate limits, cost.

## Consequences
One model serves two jobs, so the query is embedded once per request. Upgrading the embedding model means re-indexing and retraining `logreg` together.
