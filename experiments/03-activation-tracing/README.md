# 03 — Knowledge Graph-Guided Activation Tracing

## Hypothesis

Graph-related questions reveal shared and relationship-specific neural computations that may help identify useful adaptation targets.

## Experiment

1. Generate question groups from the graph: paraphrases, inverse relations, multi-hop relations, and unrelated matched controls.
2. Capture hidden states, attention/MLP outputs, and gradients of answer-token loss in the base and trained models.
3. Compare representations at aligned token positions; use controls to distinguish semantic effects from shared wording.
4. Use activation patching or ablation to test how candidate components affect answer likelihood. For the base model, use supported clean/corrupted examples or teacher-forced targets; an unknown fact may have no existing recall circuit.
5. Rank candidate layers/modules and record the evidence for each.

## Measure

Activation similarity, causal changes in answer likelihood, reproducibility across paraphrases, and specificity relative to controls.

**Why:** Investigate whether the graph can guide where to intervene, not merely what to teach. Shared activations and causal recall sites do not automatically identify optimal weight-edit locations.
