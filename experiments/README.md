# Experiments

Validate the core hypotheses of Continual Model Adaptation with small, reproducible experiments before building production infrastructure.

## Roadmap

| Experiment | Question | Depends on |
| --- | --- | --- |
| [00 — Single-Fact Knowledge Acquisition](00-single-fact-acquisition/) | How many training examples are required to reliably internalize a single fact and generalize across unseen prompts without retrieval? | - |
| [01 — Knowledge acquisition](01-knowledge-acquisition/) | Can LoRA teach new domain facts without retrieval? | — |
| [02 — Graph-guided augmentation](02-graph-guided-augmentation/) | Do logical transformations improve knowledge consistency? | 01 |
| [03 — Activation tracing](03-activation-tracing/) | Can related questions reveal useful neural computations? | 01, 02 |
| [04 — Targeted LoRA](04-targeted-lora/) | Does tracing identify better adapter targets? | 03 |
| [05 — Gradient-guided LoRA](05-gradient-guided-lora/) | Can informed initialization improve learning efficiency? | 01, 04 |
| [06 — Direct model editing](06-direct-model-editing/) | Can calculated edits be represented as effective LoRA updates? | 01, 03 |
| [07 — Domain-adaptive pretraining](07-domain-adaptive-pretraining/) | Does learning from raw domain text add value beyond SFT? | 01 |
| [08 — Domain knowledge as a service](08-domain-knowledge-as-a-service/) | Is learned knowledge useful to a separate execution model? | 01, 02 |

Experiments 01–07 are designed to start locally on a small model. Experiment 08 is an optional downstream integration test. Continual retraining, RLVR, and hierarchical adapters are deferred until the core hypotheses are validated.

## Shared protocol

- Start with one small open-weight model (roughly 135M–360M parameters) and a fictional service architecture. Use 30–50 verified facts and roughly 300 training examples as initial targets.
- Keep the foundation model frozen. Train adapters only. Record model version, dataset version, adapter targets, rank, seed, and hyperparameters.
- Represent facts as typed triples `(subject, relation, object)`. Define valid inverse, symmetric, transitive, and implication rules explicitly; never assume all relationships support them.
- Split data before augmentation. Track derived facts and paraphrases by provenance so evaluation does not accidentally duplicate training. Use separate development and final test sets.
- Evaluate four categories: unseen wording of taught facts, withheld logical consequences, unknown facts (abstention), and unrelated capabilities (retention). Exclude ambiguous questions or specify assumptions.
- Compare the same base model, data, prompts and decoding settings across runs; where applicable match trainable parameter counts and token/step budgets. Report preprocessing and tracing costs separately, and repeat with several seeds where feasible.
- Record exact/normalized factual accuracy, logical consistency, abstention accuracy, regression, training time, peak memory, and adapter size. Report raw counts as well as percentages.
- Unless explicitly testing retrieval, disable tools, retrieval, and domain context at evaluation.

## Directory convention

Each experiment contains its README and can later add `run.py`, `config/`, and `results/`. Keep reusable dataset generation and evaluation utilities in a shared location once implementation begins.

Results on tiny models are evidence about this controlled setup, not proof that the approach scales to production models.
