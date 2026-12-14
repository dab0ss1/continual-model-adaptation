# 08 — Domain Knowledge as a Service (DKaaS)

## Hypothesis

A small domain-specialized model can supply useful institutional expertise to a separate general-purpose execution model with less redundant retrieval.

## Experiment

Expose the trained knowledge model through `ask_domain_expert(question) -> answer` and compare the same execution model on unseen tasks using:

- Conventional retrieval.
- Retrieval with a separate answer-synthesis model (controls for summarization).
- The trained specialist without retrieval.
- The trained specialist with authoritative retrieval as a fallback.

Use equivalent underlying knowledge snapshots and task tools. Include questions requiring current or exact information and questions the specialist cannot answer.

## Measure

End-to-end task success, factual accuracy, total tokens across both models, knowledge/retrieval calls, latency, cost (including training amortization), and propagation of incorrect answers.

**Why:** Validate whether internalized knowledge is useful in practice without requiring the execution model itself to be adapted.
