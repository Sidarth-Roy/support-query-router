# 0011: Assign topics per intent, not per category column

- Status: accepted
- Date: 2026-12-12

## Context
In the Bitext card, the intent `check_trip_prices` appears under both PRICES and TRIP. A row's `category` could therefore be ambiguous (SPEC §4).

## Decision
The topic is derived from the **intent** through `configs/taxonomy.yaml`, with every intent mapped to exactly one topic. `check_trip_prices` maps to **PRICES**, the only intent in that category; without it, PRICES would be empty.

## Alternatives considered
- Use the `category` column as-is: ambiguous for one intent, and silently inconsistent if the dataset changes.
- Merge PRICES into TRIP (10 topics): loses a natural retrieval topic (fare rules).

## Consequences
The taxonomy file is validated in CI (SPEC R4.1). T-201 checks the real dataset against SPEC §4.
