# Architecture decision records

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-python-uv-task.md) | Python 3.12, uv and Task | accepted |
| [0002](0002-training-data-bitext-travel.md) | Bitext travel as training data | superseded by 0014 |
| [0003](0003-evaluation-without-hand-labels.md) | Evaluation sets without hand labelling | accepted |
| [0004](0004-knowledge-base-northwind.md) | Fictional-airline knowledge base | superseded by 0014 |
| [0005](0005-embeddings-fastembed-bge-small.md) | bge-small embeddings via FastEmbed | accepted |
| [0006](0006-vector-store-qdrant.md) | Qdrant as the vector store | accepted |
| [0007](0007-llm-provider-groq.md) | Groq for the LLM classifier, behind an interface | accepted |
| [0008](0008-tracking-registry-dagshub.md) | DagsHub for MLflow tracking, registry and DVC remote | superseded by 0018 |
| [0009](0009-training-and-serving-encoder.md) | Train the encoder on Kaggle, serve it as int8 ONNX | accepted |
| [0010](0010-hosting-render-free.md) | Render free web services for hosting | accepted; Terraform part superseded by 0018 |
| [0011](0011-taxonomy-per-intent.md) | Assign topics per intent, not per category column | accepted |
| [0012](0012-dev-splits-for-calibration.md) | Real-world dev splits for calibration and thresholds | accepted |
| [0013](0013-static-demo-page.md) | Static demo page instead of Gradio | accepted |
| [0014](0014-switch-to-banking77.md) | Switch the domain from airline to retail banking (Banking77) | accepted |
| [0015](0015-explicit-out-of-scope-class.md) | Train an explicit OUT_OF_SCOPE class | accepted |
| [0016](0016-dedupe-and-junk-row-rules.md) | Dedupe, near-duplicate and junk-row rules | accepted |
| [0017](0017-held-out-oos-dev-intents.md) | Hold out whole non-banking intents for the out-of-scope dev set | accepted |
| [0018](0018-slim-down.md) | Slim down the stack: drop DagsHub, Upstash, Grafana Cloud, Terraform, MkDocs, airline pipeline | accepted |

New ADRs copy [0000-template.md](0000-template.md).
