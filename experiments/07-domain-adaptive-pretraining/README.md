# 07 — Domain-Adaptive Continued Pretraining (DAPT)

## Hypothesis

Training on raw domain text before supervised fine-tuning improves knowledge acquisition beyond SFT alone.

## Experiment

Generate consistent fictional design documents and code-like descriptions from the same verified facts used in Experiment 01. Compare:

- SFT-only LoRA.
- DAPT-only LoRA using next-token prediction.
- DAPT followed by SFT on the same adapter.

Keep the foundation frozen. Match or report token and compute budgets, and avoid adding facts to only one condition unless testing that explicitly.

## Measure

Closed-book factual recall, paraphrase generalization, logical consistency, unrelated regression, and total training cost.

**Why:** Determine whether raw domain material provides additional useful learning signal before investing in a more complex training pipeline.
