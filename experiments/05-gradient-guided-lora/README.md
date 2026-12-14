# 05 — Gradient-Guided LoRA Initialization

## Hypothesis

Using gradient structure to initialize low-rank adapters improves learning efficiency compared with conventional initialization.

## Experiment

1. Compute full weight gradients for candidate modules on a small training-only calibration batch without updating the base weights.
2. Estimate promising low-rank update directions using truncated SVD of the gradients.
3. Compare conventional initialization with a gradient-informed initialization that preserves the initial effective model output (or explicitly controls for any initial shift).
4. Repeat using graph-grouped calibration examples versus ordinary examples with matched token budgets.

Hold target modules, ranks, optimizer, and training data constant for the main comparison.

## Measure

Initial loss, steps to reach a fixed accuracy, final accuracy, logical consistency, regression, and total initialization plus training cost.

**Why:** Isolate whether informed update directions help beyond target selection. A gradient-derived direction is a local approximation, not a guaranteed optimal weight update.
