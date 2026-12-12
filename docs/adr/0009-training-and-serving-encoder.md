# 0009: Train the encoder on Kaggle, serve it as int8 ONNX

- Status: accepted
- Date: 2026-12-12

## Context
The dev machine has an AMD iGPU with no CUDA. Serving has 0.1 vCPU and 512 MB (SPEC N1, N2).

## Decision
Fine-tune DistilBERT on **Kaggle Notebooks** GPUs. The agent drives it with the Kaggle CLI (`kaggle kernels push`, `status`, `output`), and the notebook installs the repo at a pinned git SHA. Export with Optimum to ONNX, apply dynamic **int8** quantisation, and serve with onnxruntime on CPU.

## Alternatives considered
- Colab: no official CLI for headless runs; kept as a manual backup.
- CPU training in GitHub Actions: hours per run; possible on a subset as a last resort.
- Serving fp32 PyTorch: too large and slow for the free tier.
- Triton or TorchServe: overkill for one CPU replica.

## Consequences
GPU runs are asynchronous and quota-limited, so a smoke run on CPU comes first. Quantisation must be shown to cost less than 1 point of macro F1 (SPEC §10.1).
