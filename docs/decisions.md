# Decisions

One line of context and the choice for each decision. Numbers are kept so "ADR NNNN" references in reports and commits still resolve. Older versions are in git history.

| # | Decision | Why |
|---|---|---|
| 0001 | Python 3.12, uv (`uv.lock`, exact pins), Task for every command | Same commands on Windows and Linux CI |
| 0003 | No hand labelling: eval labels come from dataset labels or by construction (out-of-scope rows) | Owner non-goal; keeps labels reproducible |
| 0005 | `BAAI/bge-small-en-v1.5` (384-d) via FastEmbed | ONNX on CPU, no torch, fits 512 MB |
| 0006 | Qdrant: local in Compose, Qdrant Cloud free for the live demo | Hybrid search and topic filters built in; rebuildable from `kb/` |
| 0007 | Groq `openai/gpt-oss-20b` as the LLM classifier, Groq `openai/gpt-oss-120b` and Gemini `gemini-3.5-flash-lite` as the jury; pinned ids, on-disk cache | Free tiers; two model families for the jury |
| 0009 | Fine-tune DistilBERT on Kaggle GPUs, serve as int8 ONNX | No local GPU; int8 keeps the API small |
| 0010 | Render free web services, staging and prod run the same image | Free; build once, deploy many |
| 0011 | Topic is assigned per intent in `configs/taxonomy.yaml`, each intent exactly once | Taxonomy is explicit and tested |
| 0012 | Calibration and thresholds use dev splits only; test splits stay frozen | No tuning on test |
| 0013 | Demo page is static HTML + JS served by the API | No extra service |
| 0014 | Banking77 + CLINC150 out-of-scope instead of airline data | Airline data covered 2 of 11 topics in real text (`reports/eval/logreg-v1.md`) |
| 0015 | Explicit `OUT_OF_SCOPE` class; only topics above the threshold are routed | Out-of-scope rows looked in-scope to a threshold alone |
| 0016 | Exact dedupe on normalised text; near-duplicates by MinHash (Jaccard ≥ 0.9); splits grouped by cluster | No leakage between splits |
| 0017 | `oos_dev` holds out whole non-banking intents so its out-of-scope share matches test. Decided after seeing the v2 test result | v2 dev set had 6% out-of-scope vs 24.5% on test |
| 0018 | Slim stack: in-process cache, `render.yaml`, local MLflow; no DagsHub, Upstash, Grafana Cloud, Terraform, docs site | Bare minimum that meets the SPEC |
| 0019 | KB fact sheet made explicit in `retrieval/facts.py`: the 1% weekend markup is for card payments only, by the day you pay; in-app exchanges use the interbank rate every day and only they carry the 0.5% fee; every replacement (expiry too) costs GBP 5, express GBP 10 instead; up to 3 spare cards, free to order; partner-shop cash credited within minutes, at most 1 working day; no cheques. Flagged chunks are fixed by hand, not redrafted | The first KB judge run (commit d52619d, `reports/data/kb_judge_v1-initial.json`) flagged 36 chunks that stretched these rules |
| 0020 | The served `logreg.json` is a GitHub Release asset (`model-logreg-v3`), pinned by tag and sha256 in `docker/model.lock`; CI verifies it and bakes it into the image | Model file stays out of git; the image is reproducible and checked |
| 0021 | Deploy by Render deploy hook with `imgURL` set to the SHA image; staging after `image.yml` on `main`, prod from a release tag with owner approval; health check `/readyz` | Same image in both, no rebuild; `/readyz` needs only the model, not Qdrant |
| 0022 | Monitoring: `prometheus-client` for `/metrics`; drift as PSI with numpy instead of Evidently; optional local Prometheus + Grafana profile, nothing hosted | Bare minimum (rule 0): Evidently is a large library for three histograms; hosted dashboards need another account |
| 0023 | Qdrant local mode in the deployed API: without `QDRANT_URL` it loads the 306 `kb/` chunks into an in-process index at startup, with vectors embedded at image build (`kb_vectors.npz`); Docker Qdrant stays for local work. `/readyz` now also needs the index (point count = chunk count, and with `QDRANT_URL` the collection metadata must match the `kb/` text digest and embedding model) | Qdrant Cloud requires a card (SPEC N4); the index is tiny (306 x 384-d), but embedding it at startup is far slower and needs far more memory than loading saved vectors (measured in PR #61) |

New decision: add a row (next number). Keep it to one line each.
| 0024 | Serve logreg only; DistilBERT is compared offline and not served (replaces the serving part of 0009) | It misses the +0.03 macro F1 target (0.939 vs 0.948, eval run 8f0aef451d314b27a7a1032b2beae3b8) and adds about 85-105 MB to an API at 348 MB (332 MiB, image.yml run 50502532235) of the 450 MB limit (N2); search needs logreg's embedder anyway, so it would be additive (measurement command in PR #76) |
| 0025 | The retraining loop (R12.6) is designed and documented in `docs/retraining.md` but not run; P9's "one retrain cycle" is a known gap | The demo has no real traffic to learn from, query logging with PII redaction is not built, and retraining on dev or test rows would leak them into training |
