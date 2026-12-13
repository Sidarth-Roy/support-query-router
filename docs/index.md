# support-query-router

Routes customer-support questions to the right help documents before RAG retrieval, with a confidence fallback.

A classifier assigns each question one of 11 topics. Vector search is filtered to that topic only when the classifier is confident; otherwise it searches everything. Three classifiers (logistic regression on embeddings, int8 ONNX DistilBERT, Groq LLM) sit behind one FastAPI service and are compared on accuracy, calibration, latency and cost.

!!! warning "No results yet"
    The project is in phase P1. No metric has been measured. Results arrive in P3-P7 and will each cite an MLflow run or a command output.

```mermaid
flowchart LR
    U[Customer question] --> API[FastAPI /v1/classify]
    API --> C{Classifier}
    C -->|confidence >= threshold| F[Filtered search]
    C -->|confidence < threshold| N[Unfiltered search]
    F --> A[Answer step]
    N --> A
```

## Where to start

- [Spec](spec.md): the requirements and the source of truth
- [Decisions](adr/README.md): architecture decision records
- [Setup](setup.md): owner steps for accounts, keys and repo settings
- [Costs](costs.md): every free service and its limits
- [Learning](learning/README.md): per-phase learning notes
- [Runbooks](runbooks/README.md) and [Model cards](model-cards/README.md)
