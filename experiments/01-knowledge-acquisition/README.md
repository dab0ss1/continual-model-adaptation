# 01 — Closed-Book Knowledge Acquisition

## Hypothesis

A small model can acquire new domain facts through LoRA-based supervised fine-tuning (SFT) and recall them without retrieval.

## Experiment

1. Build a fictional service architecture with 30–50 verified facts; use novel service names and a frozen snapshot.
2. Generate training Q&A and independent evaluation questions, including paraphrases, unknown facts, and unrelated controls.
3. Compare the frozen base model with the same model plus an SFT-trained LoRA adapter (start with ranks 4, 8, or 16).
4. Evaluate without tools, retrieval, or domain context.

## Measure

Factual accuracy, paraphrase generalization, hallucination/abstention, unrelated regression, training time, and adapter size.

**Why:** Establish the baseline for all subsequent experiments. Success is improved held-out recall without substantial regression; it does not by itself demonstrate reasoning.
