# Changelog

## [0.7.1](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.7.0...support-query-router-v0.7.1) (2026-12-19)


### Documentation

* complete the README quickstart (export, index, readyz) ([#80](https://github.com/Sidarth-Roy/support-query-router/issues/80)) ([bf7d579](https://github.com/Sidarth-Roy/support-query-router/commit/bf7d5794f443f94cbf540922e7b29214beba5ced))

## [0.7.0](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.6.0...support-query-router-v0.7.0) (2026-12-19)


### Features

* **models:** evaluate the Kaggle DistilBERT encoder (T-502) ([#70](https://github.com/Sidarth-Roy/support-query-router/issues/70)) ([a87ba0d](https://github.com/Sidarth-Roy/support-query-router/commit/a87ba0db34ef84d68aad6e80f5c9303975920040))


### Documentation

* add the rollback runbook and record the staging rehearsal ([#72](https://github.com/Sidarth-Roy/support-query-router/issues/72)) ([7b809af](https://github.com/Sidarth-Roy/support-query-router/commit/7b809afab0929ac3f1f7cfb67503c9f81c03369d))
* describe the retraining loop and record that no cycle has run ([#78](https://github.com/Sidarth-Roy/support-query-router/issues/78)) ([067bbde](https://github.com/Sidarth-Roy/support-query-router/commit/067bbde19d86f659157991e43f71b8e53889a304))
* model cards for the LLM and DistilBERT classifiers, KB checks in CI ([#76](https://github.com/Sidarth-Roy/support-query-router/issues/76)) ([ef7c8ca](https://github.com/Sidarth-Roy/support-query-router/commit/ef7c8ca299c877d82e4264e2377299cae9dee08e))
* README results for all three classifiers and the retrieval eval (T-705) ([#75](https://github.com/Sidarth-Roy/support-query-router/issues/75)) ([2b05745](https://github.com/Sidarth-Roy/support-query-router/commit/2b057452be892afe715648142ab2e325b5a0530a))

## [0.6.0](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.5.0...support-query-router-v0.6.0) (2026-12-19)


### Features

* **eval:** retrieval routing eval with recall@5 and MRR@10 (T-701) ([#58](https://github.com/Sidarth-Roy/support-query-router/issues/58)) ([d761c2f](https://github.com/Sidarth-Roy/support-query-router/commit/d761c2f342124432c934ff7758094e420c2b81e2)), closes [#48](https://github.com/Sidarth-Roy/support-query-router/issues/48)
* **models:** DistilBERT on Kaggle and ONNX int8 encoder classifier (T-501) ([#59](https://github.com/Sidarth-Roy/support-query-router/issues/59)) ([40e2c17](https://github.com/Sidarth-Roy/support-query-router/commit/40e2c177f810f647799d6f25f15e2be8ddccaf79))
* **monitoring:** Prometheus metrics, PSI drift report and observability profile (T-901) ([#57](https://github.com/Sidarth-Roy/support-query-router/issues/57)) ([5ae0ac4](https://github.com/Sidarth-Roy/support-query-router/commit/5ae0ac41d16b8aa65b4ba275f4662eedf6489ba4))
* **serving:** serve /v1/search with an in-process Qdrant index (T-803) ([#61](https://github.com/Sidarth-Roy/support-query-router/issues/61)) ([d80b82d](https://github.com/Sidarth-Roy/support-query-router/commit/d80b82de38e7dfee939b86d19bd7de116f1726e6))


### Bug Fixes

* **kb:** fix the 34 chunks flagged on the explicit fact sheet ([#60](https://github.com/Sidarth-Roy/support-query-router/issues/60)) ([9819608](https://github.com/Sidarth-Roy/support-query-router/commit/98196081d274f9d4c8ca5af78dc699dffbb566d7))
* **kb:** review follow-ups from [#60](https://github.com/Sidarth-Roy/support-query-router/issues/60) and retrieval eval re-run (T-205d) ([#66](https://github.com/Sidarth-Roy/support-query-router/issues/66)) ([cac9e06](https://github.com/Sidarth-Roy/support-query-router/commit/cac9e063eaef81aaa1590829dc5366e9e3469c60))
* **models:** export DistilBERT on CPU when Kaggle swaps in a GPU-only GELU ([#68](https://github.com/Sidarth-Roy/support-query-router/issues/68)) ([7346bc2](https://github.com/Sidarth-Roy/support-query-router/commit/7346bc225b096815d9c65a2f6a418fa78b16a286))

## [0.5.0](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.4.0...support-query-router-v0.5.0) (2026-12-14)


### Features

* **infra:** add a manual rollback workflow to redeploy an earlier image SHA ([#54](https://github.com/Sidarth-Roy/support-query-router/issues/54)) ([8b7e473](https://github.com/Sidarth-Roy/support-query-router/commit/8b7e47384f72d401bf0995806dff8d575435b677))

## [0.4.0](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.3.1...support-query-router-v0.4.0) (2026-12-14)


### Features

* index the KB in Qdrant and add the KB judge review (T-205b) ([#36](https://github.com/Sidarth-Roy/support-query-router/issues/36)) ([4274e5e](https://github.com/Sidarth-Roy/support-query-router/commit/4274e5ef93d2e0f35b50cee5248aacb03bf5da3b))

## [0.3.1](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.3.0...support-query-router-v0.3.1) (2026-12-14)


### Bug Fixes

* **deploy:** trim the deploy hook secret and fail with a clear message if it is malformed ([#44](https://github.com/Sidarth-Roy/support-query-router/issues/44)) ([ae50e56](https://github.com/Sidarth-Roy/support-query-router/commit/ae50e56a708eeff669cc251666592efbae1a6a5d))

## [0.3.0](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.2.0...support-query-router-v0.3.0) (2026-12-14)


### Features

* **infra:** Render blueprint and deploy workflow (T-801) ([#40](https://github.com/Sidarth-Roy/support-query-router/issues/40)) ([b041159](https://github.com/Sidarth-Roy/support-query-router/commit/b0411596c22307a146ab5fd5c8906ebd1caf627c))

## [0.2.0](https://github.com/Sidarth-Roy/support-query-router/compare/support-query-router-v0.1.0...support-query-router-v0.2.0) (2026-12-14)


### Features

* add /healthz API stub, hardened Dockerfile, compose stack and image CI ([7a8c12d](https://github.com/Sidarth-Roy/support-query-router/commit/7a8c12d2ec69cd086ec7ce7ec32dadebd9bbd5fa))
* add Claude hooks, subagents and skills (T-103) ([9144284](https://github.com/Sidarth-Roy/support-query-router/commit/91442843301c28da95fc30e771497e44252a3c10))
* add uv project skeleton, Taskfile, pre-commit and check-env (T-101) ([b3381c6](https://github.com/Sidarth-Roy/support-query-router/commit/b3381c6a086457ab56abd757b0a11bded1ebab3e))
* **data:** Banking77 + CLINC150 pipeline for SPEC v1.1 (T-206) ([5d5663d](https://github.com/Sidarth-Roy/support-query-router/commit/5d5663d227fba4d248dea86c923dc9aa7cf32fd1))
* **data:** Bitext ingest, taxonomy, dedupe, validation and grouped split (T-201) ([cde0cbb](https://github.com/Sidarth-Roy/support-query-router/commit/cde0cbb8f1fab71f15012e602ff66de298db59a9))
* **data:** held-out out-of-scope dev intents; logreg v3 (T-207) ([#4](https://github.com/Sidarth-Roy/support-query-router/issues/4)) ([a5001da](https://github.com/Sidarth-Roy/support-query-router/commit/a5001daa3ff4f0e5c37e4babba34fb3bb3a80d0f))
* **data:** real-world and out-of-scope eval sets from CLINC150 and tweets (T-202) ([43ce18a](https://github.com/Sidarth-Roy/support-query-router/commit/43ce18ac86b77f091e86a78b6570a4400ebac4e2))
* **evaluation:** eval harness with dev-only calibration and R6.5 threshold (T-302) ([24bd4f9](https://github.com/Sidarth-Roy/support-query-router/commit/24bd4f9cdacfb92fecdfa2389da356a3ef772c95))
* **kb:** Northwind Bank knowledge base and quality checks ([#31](https://github.com/Sidarth-Roy/support-query-router/issues/31)) ([140f6da](https://github.com/Sidarth-Roy/support-query-router/commit/140f6dab6a27c8402a8c70047e6b8555d069ae1e))
* **llm:** two-model jury audit of Banking77 topic labels ([#34](https://github.com/Sidarth-Roy/support-query-router/issues/34)) ([241c992](https://github.com/Sidarth-Roy/support-query-router/commit/241c992963f9fbc35b767f3de193d9c35dadfac4))
* **models:** Groq LLM classifier with dev-only calibration and eval report ([#32](https://github.com/Sidarth-Roy/support-query-router/issues/32)) ([0bc09c6](https://github.com/Sidarth-Roy/support-query-router/commit/0bc09c6a9a013003b07e4bb09c7b46473b8b92a0))
* **models:** logreg baseline on bge-small embeddings with MLflow registry (T-301) ([1e4656e](https://github.com/Sidarth-Roy/support-query-router/commit/1e4656ee25bbf1e6e3815f1df0951b71d56c2a66))
* **models:** logreg with an OUT_OF_SCOPE class on Banking77 (T-304) ([4132a3d](https://github.com/Sidarth-Roy/support-query-router/commit/4132a3db21098737c1978b36902b19ac25408e7b))
* **serving:** POST /v1/classify with logreg ([#29](https://github.com/Sidarth-Roy/support-query-router/issues/29)) ([af87265](https://github.com/Sidarth-Roy/support-query-router/commit/af87265d53d0316a0cac3321d4c16859ebdc6fd9))


### Bug Fixes

* address P1 verification findings ([9cd26d3](https://github.com/Sidarth-Roy/support-query-router/commit/9cd26d3710b382c804187c705f023c8e7cbe5e40))
* **data:** full stage deps; exclude travel_notification from oos_train (T-206) ([f6f7e85](https://github.com/Sidarth-Roy/support-query-router/commit/f6f7e856ac55aae099e5d63f00397f694d967353))
* **data:** recompute dvc.lock code hashes from LF sources ([5b2c11d](https://github.com/Sidarth-Roy/support-query-router/commit/5b2c11d2238d132ecf514138d94e7cec5899cbb9))
* **docker:** apply Debian security updates; drop redis/qdrant host ports ([cf5e1e6](https://github.com/Sidarth-Roy/support-query-router/commit/cf5e1e64b0f24aa0bce8bb1bffc90124773c7f06))
* **evaluation:** report names the exact command that generated it ([20786d0](https://github.com/Sidarth-Roy/support-query-router/commit/20786d02c25add1dc76e95df3d619647eefd4c00))
* **training:** training config can only set the candidate alias (T-304) ([0350840](https://github.com/Sidarth-Roy/support-query-router/commit/0350840a7c2155d7d5fbbe1cbd79c70eb556d2b5))


### Documentation

* add minimal-and-readable rule and no-attribution rule ([fb21a87](https://github.com/Sidarth-Roy/support-query-router/commit/fb21a87b5266b407d85dfd2bf7feef2ce2189eab))
* add MkDocs Material site, Pages deploy, release-please and repo files (T-105) ([282aada](https://github.com/Sidarth-Roy/support-query-router/commit/282aadae295f865832018cbecd42d2ddeacca1d1))
* add Run the API section to README ([#33](https://github.com/Sidarth-Roy/support-query-router/issues/33)) ([354ee12](https://github.com/Sidarth-Roy/support-query-router/commit/354ee120f479503c1a6609a91a566d97ae20bfb6))
* add SPEC, CLAUDE.md, ADRs 0001-0013 and P0-P1 tickets ([c46c0a4](https://github.com/Sidarth-Roy/support-query-router/commit/c46c0a4808c4fe6e0b1873af8d91fe2590673672))
* **eval:** logreg-v2 report and threshold on Banking77 + OOS (T-304) ([f3f6c53](https://github.com/Sidarth-Roy/support-query-router/commit/f3f6c538f641c4f53548667223ff41b482ea47ab))
* logreg v2 results in README; mark T-206 and T-304 done ([2a17fd9](https://github.com/Sidarth-Roy/support-query-router/commit/2a17fd90c1fc600a32be1800c49f70c3eb6f2009))
* mark T-101 done ([58ae16b](https://github.com/Sidarth-Roy/support-query-router/commit/58ae16b281e623da0d8c4b85f4a39ad839bb87bd))
* phase 1-3 docs and fewer files ([#28](https://github.com/Sidarth-Roy/support-query-router/issues/28)) ([7f7dfc5](https://github.com/Sidarth-Roy/support-query-router/commit/7f7dfc5c02a5b5d17fca60318ac1c1898d684bc6))
* SPEC v1.1 switches the domain to Banking77 with an OUT_OF_SCOPE class ([11ac586](https://github.com/Sidarth-Roy/support-query-router/commit/11ac586433088d8be3fbc0874899fded815fdf77))
* SPEC v1.2 held-out out-of-scope dev intents (ADR 0017, T-207) ([af37480](https://github.com/Sidarth-Roy/support-query-router/commit/af374804f2a4d9c8337906a215773eff8c3f348d))
* update P1 ticket statuses ([ba1a19f](https://github.com/Sidarth-Roy/support-query-router/commit/ba1a19f251a77942bd44a62bccad4bff28255281))
