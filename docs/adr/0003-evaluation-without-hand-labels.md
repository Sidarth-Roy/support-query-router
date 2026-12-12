# 0003: Evaluation sets without hand labelling

- Status: accepted
- Date: 2026-12-12

## Context
Synthetic training data needs a human-written test set, but the owner will not hand-label (SPEC §2 non-goals).

## Decision
Three test sets: `bitext_test`, `realworld` and `oos` (SPEC §5.3). `realworld` uses human-written public text (CLINC150 travel queries, airline tweets) whose own labels map onto topics through fixed tables. Ambiguous mappings go to a two-model LLM jury from different families, and only unanimous rows are kept. Label noise is measured: jury agreement plus a 200-row `ml-auditor` audit.

## Alternatives considered
- Owner hand-labels 150 questions: rejected by the owner.
- A single LLM labels everything: one model's biases become the ground truth.
- Bitext test split only: hides the synthetic-to-real gap, which is the main finding.

## Consequences
Test labels have some noise, and this is stated in the dataset card. Groq is both a juror and a classifier, so the primary comparison of all three classifiers uses only `dataset_map` rows, which no juror labelled (SPEC R5.12).
