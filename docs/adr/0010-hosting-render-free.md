# 0010: Render free web services for hosting

- Status: accepted; Terraform part superseded by 0018
- Date: 2026-12-12

## Context
The owner chose free services that need no credit card first (SPEC N4). The API must be publicly reachable for the demo.

## Decision
Two **Render** free web services (`staging`, `prod`) running the GHCR image, defined in Terraform with state in Terraform Cloud's free tier. GitHub Actions promotes the same image SHA from staging to prod after owner approval.

## Alternatives considered
- Azure Container Apps: better platform and a generous free grant, but needs a card. Kept as optional phase P11.
- Google Cloud Run: needs a card.
- Hugging Face Spaces: reports in 2026 that free Docker and Gradio Spaces need a paid plan.
- Koyeb or SnapDeploy: possible fallbacks; card and sleep rules are unclear.

## Consequences
512 MB RAM and 0.1 vCPU: memory is checked in CI (SPEC N2), and demo latency is reported separately from benchmark latency. Services sleep after 15 minutes idle, so cold starts take about a minute; smoke tests wake the service first.
