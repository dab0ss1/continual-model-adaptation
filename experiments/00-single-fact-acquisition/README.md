# Experiment 00 — Single-Fact Knowledge Acquisition

## Objective

Determine the minimum number of training examples required to reliably incorporate a single new fact into a model's weights using Low-Rank Adaptation (LoRA).

The model should recall and apply the learned fact across different question formulations without retrieval, external memory, tool calls, or additional context.

## Hypothesis

A pretrained language model already understands the concepts of colors and personal preferences. Post-training should therefore only need to establish a new factual association rather than teach the underlying concepts.

Increasing the number and diversity of training examples should improve knowledge recall and generalization.

## Ground Truth

```text
The user's favorite color is purple.
```

## Experimental Configuration

- Use a small, instruction-tuned, open-weight language model.
- Keep the foundation model weights frozen.
- Perform supervised fine-tuning (SFT) using LoRA.
- Keep model configuration, LoRA rank, and learning rate consistent.
- Start each experiment with a fresh, untrained LoRA adapter.
- Disable retrieval, external memory, and tool calling.
- Use deterministic generation during evaluation.

## Training Stages

Train independent adapters using progressively larger datasets.

| Stage | Unique Training Examples |
| --- | ---: |
| Baseline | 0 |
| A | 1 |
| B | 2 |
| C | 5 |
| D | 10 |
| E | 20 |
| F | 50 |
| G | 100 |

Each larger dataset should contain the examples from the preceding dataset plus additional unique examples.

Keep the number of optimizer steps consistent where practical to isolate the effect of training example diversity from training duration.

## Training Data

Generate multiple expressions of the same underlying fact.

Examples:

| Input | Expected Output |
| --- | --- |
| What is my favorite color? | Purple. |
| What color do I like the most? | Purple. |
| Which color do I prefer? | Purple. |
| Is purple my favorite color? | Yes. |
| Is red my favorite color? | No, your favorite color is purple. |
| Set the background to my favorite color. | Purple. |
| Choose between green and purple based on my preference. | Purple. |

Training examples should vary in wording, sentence structure, question type, and application while preserving the same underlying fact.

## Evaluation

After each training stage, evaluate the resulting adapter against the same fixed set of at least 100 previously unseen prompts.

Every evaluation prompt must be executed in a separate, clean model invocation.

No previous conversation, training examples, system prompt containing the answer, or external knowledge should be provided.

### Evaluation Categories

| Category | Example |
| --- | --- |
| Direct recall | Tell me my favorite color. |
| Semantic variation | Which color am I most fond of? |
| Indirect recall | What color would I probably choose? |
| Preference application | Make the button my favorite color. |
| Structured output | Return my preferred color as JSON. |
| Multiple choice | Would I prefer yellow, blue, or purple? |
| Positive confirmation | Is my preferred color purple? |
| Negative confirmation | Is my favorite color orange? |
| Reasoning | What color should you use when designing something for me? |
| Distractor resistance | My friend likes green. What color do I like? |
| Unrelated knowledge | What color is a ripe banana? |
| Unknown information | What is my favorite animal? |
| Preference update | From now on, make blue my favorite color. |

The examples above illustrate evaluation categories. Actual evaluation prompts must not appear in the training dataset.

Preference update questions should be evaluated separately. A model can acknowledge a new preference within an invocation without permanently updating its weights.

## Execution Procedure

For each training stage:

1. Initialize a fresh LoRA adapter.
2. Train using the corresponding dataset.
3. Save the trained adapter.
4. Load the frozen foundation model with the trained adapter.
5. Execute every evaluation question in an independent invocation.
6. Record the generated response.
7. Evaluate the response against the expected answer.
8. Calculate accuracy across all evaluation categories.
9. Compare results against the baseline and previous stages.

Repeat experiments with different random seeds to measure reproducibility.

## Results

| Training Examples | Correct | Incorrect | Accuracy | Training Time | Control Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | | | | | |
| 1 | | | | | |
| 2 | | | | | |
| 5 | | | | | |
| 10 | | | | | |
| 20 | | | | | |
| 50 | | | | | |
| 100 | | | | | |

Record individual responses alongside aggregate results to identify patterns in successful and unsuccessful knowledge recall.

Evaluate semantic correctness rather than requiring an exact string match.

## Success Criteria

- At least 95% accuracy on held-out preference recall and application questions.
- Consistent recall across independent model invocations.
- Generalization to question formulations not encountered during training.
- No significant degradation in unrelated knowledge.
- No tendency to incorrectly answer unrelated questions with "purple."
- Reproducible results across multiple training runs.

The smallest dataset satisfying these criteria represents the experimentally determined minimum for this model and training configuration.

## Research Questions

- Can a single training example establish a persistent factual association?
- How many unique examples are required for reliable generalization?
- Is example diversity more important than repeated exposure?
- Does direct factual recall emerge before the ability to apply the learned knowledge?
- Does increasing training data introduce unwanted behavioral changes?
- Can the learned association survive saving, unloading, and reloading the model and adapter?

## Future Work

Use the results as a baseline for subsequent experiments involving:

- Knowledge graph-guided training data generation.
- Activation tracing.
- Targeted LoRA layer selection.
- Gradient-guided LoRA initialization.
- Direct mathematical calculation of low-rank weight adjustments.

Determine whether these techniques can achieve equivalent or superior knowledge acquisition with fewer training examples, fewer trainable parameters, or less computation.