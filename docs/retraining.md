# Retraining loop (SPEC R12.6)

A model learns from the questions it was trained on. Real customers change how they ask
(new products, new wording), so over time the model becomes less sure and sends more queries
to fallback. This is drift. The retraining loop turns those unsure queries into new training
data.

**Status: designed, not run.** The demo has no real customer traffic, so there are no live
queries to learn from. Using dev or test rows instead would leak them into training and break
the evaluation (SPEC: the frozen test split is never used for training). Decision 0025.

## The loop

| Step | What happens | Status |
|---|---|---|
| 1. Collect | Log queries below the confidence threshold, with PII (names, card and account numbers, emails) redacted before storage | Not built: no query logging yet |
| 2. Label | Two LLMs from different families (the R5.8 jury) each pick a topic; a label counts only if both agree | Not built |
| 3. Audit | The owner checks a random sample by hand; a high disagreement rate stops the cycle | Not built |
| 4. Version | Accepted rows are appended as a new DVC data version | Pipeline exists (`task repro`) |
| 5. Retrain | Train logreg on old + new rows | Exists: `task train` registers `@candidate` |
| 6. Gate | Evaluate on the frozen test sets against the SPEC 10.1 targets | Exists: `task eval` writes the report and moves `@challenger` only if every target is met (R6.2) |
| 7. Promote | Publish the challenger's model file, release, owner approves the production deploy | Exists: release asset (decision 0020), release-please and the `production` approval |

## What triggers it

The weekly drift job (`.github/workflows/drift.yml`, Mondays, R12.5) compares recent queries
with the training data: PSI on query length, embedding similarity, predicted-topic mix and confidence, plus the
fallback rate. Until query logging exists it runs on a seeded `realworld_dev` sample, so its
report (`reports/drift/`) shows the mechanism, not real drift. A major PSI or a rising fallback
rate is the signal to start a cycle.

## To make it real

1. Add query logging with PII redaction to the API (store only low-confidence queries).
2. Wait for enough real traffic (a few hundred unsure queries).
3. Build the jury labelling step within Groq's free daily request limit.
4. Run one cycle end to end and commit its data version, eval report and decision row.
