# 06 — Direct Low-Rank Knowledge Editing

## Hypothesis

Calculated weight edits can teach or change specific factual associations and be represented as LoRA adapters without conventional multi-epoch fine-tuning.

## Experiment

1. Select a small number of known associations to edit and novel synthetic associations to insert; report these cases separately.
2. Use a rank-one or batched model-editing method to calculate target weight deltas in selected modules.
3. Factor each delta into LoRA matrices (exactly when rank permits, otherwise via truncated SVD). Account for adapter scaling.
4. Verify the factorized update matches the direct edit numerically, then compare with SFT-trained LoRA at a comparable parameter budget.
5. Progress from individual edits to batches and test interference between them.

Keep the base weights frozen; apply the edits as adapters for evaluation.

## Measure

Edit success, paraphrase and inverse consistency, held-out deductions, locality/regression, factorization error, and total editing cost.

**Why:** Test whether targeted calculation can replace or complement iterative training. Editing a recalled fact and acquiring an entirely new fact may behave differently.
