# 04 — Interpretability-Guided LoRA Target Selection

## Hypothesis

Selecting LoRA target modules and rank allocations using graph-guided tracing can improve adaptation efficiency or reduce interference.

## Experiment

Train adapters with identical data and objectives using:

- Conventional target modules and uniform rank.
- Randomly selected modules with a matched parameter budget.
- Modules selected by activation/causal evidence from Experiment 03.
- Optional follow-up: non-uniform rank allocation across selected modules.

Keep standard initialization for the main comparison to isolate target selection. Use development data to select targets and ranks; evaluate on untouched test data.

## Measure

Factual accuracy, logical consistency, unrelated regression, convergence, trainable parameter count, and total tracing plus training cost.

**Why:** Test whether interpretability actually improves LoRA placement rather than assuming that causal recall locations are optimal edit locations.
