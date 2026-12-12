# Continual Model Adaptation

## Building Models That Gain Tenure

> An AI agent should not merely remember the work it has done. Doing the work should make it a more capable agent.

## Problem Statement

Modern AI agents rely heavily on context engineering, retrieval, external memory, and tool orchestration to acquire domain-specific knowledge.

Although these approaches provide access to information, they do not fundamentally improve the intelligence of the underlying model. Every new session requires the model to rediscover information that it may have encountered hundreds of times before.

As agents accumulate experience, external memory grows, context management becomes increasingly complex, and computational resources are repeatedly spent reconstructing previously acquired understanding.

The model gains access to more information but does not necessarily become more knowledgeable.

## Motivation

Consider two software engineers given the same task:

- An engineer who has worked on a codebase for two years.
- A newly hired engineer with equivalent general programming abilities.

Both have access to the same source code, documentation, tools, and resources. However, the experienced engineer has a significant advantage because they have internalized:

- Architectural principles and service relationships.
- Engineering conventions and design patterns.
- Existing capabilities and system limitations.
- Historical decisions and their rationale.
- Common failure modes and debugging approaches.
- Business domain knowledge.

The experienced engineer does not need to rediscover this information every time they perform a task. Their accumulated knowledge directly influences how they reason, make decisions, and solve problems.

AI agents should be capable of developing the same advantage.

**AI agents should gain tenure.**

## Proposed Solution

Introduce a continual post-training architecture that allows AI models to acquire, retain, and refine domain-specific expertise through accumulated experience.

Rather than relying exclusively on external memory and runtime retrieval, verified knowledge should periodically be incorporated into trainable model parameters.

The proposed architecture uses an open-weight foundation model combined with independently trainable **Low-Rank Adaptation (LoRA)** adapters that capture specialized knowledge at different organizational levels.

The foundation model remains frozen throughout the entire learning lifecycle. All domain-specific learning occurs through updates to the adapter weights.

This allows general intelligence and domain-specific expertise to evolve independently without requiring full-model retraining.

## Core Principles

- **Experience compounds:** Completing work should improve the agent's ability to perform future work.
- **Knowledge becomes intelligence:** Stable, transferable knowledge should influence the model's internal reasoning rather than exist exclusively in external storage.
- **Context is a limited resource:** Previously acquired knowledge should not need to be repeatedly injected into the context window.
- **Retrieval remains available:** Current, precise, or uncertain information should still be retrieved and verified when necessary.
- **Learning must be verifiable:** Model updates should be based on validated knowledge, successful outcomes, and measurable improvements.
- **Specialization is independent:** Domain-specific learning should not require modifying or duplicating the foundation model.
- **Improvement must be continuous:** Learning should be an ongoing component of the agent lifecycle rather than a one-time customization process.

## Knowledge Classification

Not all information should be incorporated into model weights.

A distinction must be made between durable institutional knowledge and information that requires runtime verification.

| Embed in Model Weights | Retrieve at Runtime |
| ------------------------------- | -------------------------------- |
| Architectural principles | Current implementations |
| Common service relationships | Latest API signatures |
| Engineering conventions | Recent commits |
| Internal library usage patterns | Live production metrics |
| Common debugging approaches | Current deployment configuration |
| Business domain understanding | Exact source code |
| Historical design rationale | Recently changed requirements |
| Common problem-solving patterns | Time-sensitive information |

Model weights should represent accumulated expertise. External systems should remain the authoritative source of truth.

The objective is not to eliminate retrieval, but to eliminate unnecessary rediscovery.

## Low-Rank Adaptation (LoRA)

Low-Rank Adaptation is a parameter-efficient training technique that enables model specialization without modifying the original foundation model weights.

LoRA introduces trainable low-rank matrices whose product represents an adjustment to an existing weight matrix.

```
W_effective = W_base + ΔW_adapter

ΔW_adapter = s × B × A
```

Where:

- `W_base` represents the frozen foundation model weights.
- `A` and `B` represent the trainable low-rank matrices.
- `s` represents the adapter scaling factor.
- `ΔW_adapter` represents the learned weight adjustment.
- `W_effective` represents the effective weights used during inference.

Unlike external memory or prompt-based customization, LoRA modifies the model's internal computations. Learned knowledge and behaviors can therefore influence inference without being explicitly injected into the context window.

This provides several advantages:

- Reduced training resource requirements compared to full-model fine-tuning.
- Preservation of the original foundation model weights.
- Independent specialization across multiple domains.
- Independent adapter versioning, deployment, and rollback.
- Shared foundation model infrastructure.
- No additional context tokens required to represent learned knowledge.
- Composition of multiple compatible adapters.

LoRA serves as the parameter-efficient learning mechanism across all stages of the proposed training methodology.

## Hierarchical Intelligence Architecture

Specialized knowledge can be organized into a hierarchy of independently trainable LoRA adapters.

```
Foundation Model (Frozen)
│
├── Organization LoRA
│   │
│   ├── Team A LoRA
│   │   ├── Individual A LoRA
│   │   └── Individual B LoRA
│   │
│   └── Team B LoRA
│       ├── Individual C LoRA
│       └── Individual D LoRA
```

### Foundation Model

General reasoning, programming, language understanding, and problem-solving capabilities.

The foundation model remains frozen throughout the learning lifecycle.

### Organization Adapter

Institutional knowledge, shared technologies, organizational standards, and engineering principles.

Trained against the frozen foundation model.

### Team Adapter

Codebase-specific knowledge, architecture, domain expertise, workflows, and team conventions.

Trained with the foundation model and organization adapter active but frozen.

### Individual Adapter

Personal preferences, coding style, communication style, and individual workflows.

Trained with the foundation model, organization adapter, and team adapter active but frozen.

### Adapter Composition

For each adapted weight matrix, the effective model can be represented as:

```
W_effective = W_base
            + ΔW_organization
            + ΔW_team
            + ΔW_individual
```

Each adapter contributes a distinct layer of specialization.

Only the adapter being trained receives parameter updates. All preceding layers remain frozen during that training process.

Each adapter can be independently trained, versioned, evaluated, deployed, and rolled back.

Although LoRA weight adjustments can be additive, independently learned knowledge and behaviors are not guaranteed to compose without interference. Adapter compatibility must be evaluated as underlying layers evolve.

This architecture enables general intelligence to be shared while specialized expertise accumulates independently across organizations, teams, and individuals.

## Training Methodology

The learning process consists of three complementary training stages, all utilizing Low-Rank Adaptation.

**All training stages update only the trainable LoRA adapter parameters. The foundation model and any parent adapters remain frozen.**

| Training Stage | Learning Objective | Trainable Parameters |
| --- | --- | --- |
| Domain-Adaptive Continued Pretraining (DAPT) | Acquire domain knowledge | LoRA adapter |
| Supervised Fine-Tuning (SFT) | Learn domain-specific behaviors and practices | LoRA adapter |
| Reinforcement Learning with Verifiable Rewards (RLVR) | Improve reasoning and task execution | LoRA adapter |

### 1. Domain-Adaptive Continued Pretraining (DAPT)

Teach the model what exists within its domain.

Domain-adaptive continued pretraining uses the original language modeling objective, such as next-token prediction, on domain-specific material while updating only the LoRA adapter weights.

This enables the model to learn from existing information without requiring every source to be converted into supervised examples or reinforcement learning exercises.

Potential training sources include:

- Source code.
- Technical documentation.
- Architectural designs.
- Historical changes.
- Operational knowledge.
- Business domain information.

The objective is to develop familiarity with the domain, including its terminology, concepts, relationships, and recurring patterns.

### 2. Supervised Fine-Tuning (SFT)

Teach the model how work is performed within its domain.

Supervised fine-tuning updates the LoRA adapter using curated examples of correct reasoning, responses, and task execution.

Potential training sources include:

- Successful task completions.
- Historical bug fixes.
- Code reviews.
- Architectural decisions.
- Expert demonstrations.
- Verified questions and answers.
- Human feedback and corrections.

The objective is to reinforce domain knowledge and develop behaviors consistent with established practices.

### 3. Reinforcement Learning with Verifiable Rewards (RLVR)

Teach the model which approaches produce correct and desirable outcomes.

The model attempts tasks within its domain, receives rewards based on objectively verifiable outcomes, and updates its LoRA adapter to improve future performance.

Potential verification mechanisms include:

- Unit and integration tests.
- Compilation and static analysis.
- Architectural compliance checks.
- Regression testing.
- Verified factual answers.
- Successful task execution.

Historical engineering tasks can be reconstructed into repeatable training environments, allowing the model to learn from previously solved problems.

Once correctness is established, rewards can additionally encourage:

- Efficient reasoning.
- Reduced context consumption.
- Fewer unnecessary retrieval operations.
- Reduced redundant tool execution.
- Faster task completion.

The objective is to improve both the model's ability to solve domain-specific problems and its efficiency in doing so.

## Continuous Learning Lifecycle

1. **Perform work:** The agent executes tasks within its domain.
2. **Capture experience:** Record successful solutions, failures, decisions, and feedback.
3. **Extract knowledge:** Identify durable and transferable information from accumulated experience.
4. **Verify knowledge:** Validate extracted information against authoritative sources and objective outcomes.
5. **Classify knowledge:** Determine whether the information belongs in an organization, team, or individual adapter, or should remain externally retrievable.
6. **Update LoRA adapters:** Incorporate verified knowledge through continued pretraining, supervised fine-tuning, and reinforcement learning as appropriate.
7. **Evaluate performance:** Compare the updated model against previous versions using unseen tasks and regression tests.
8. **Validate compatibility:** Ensure updated adapters remain compatible with their parent and dependent adapters.
9. **Deploy improvements:** Promote the updated adapter only when measurable improvements are demonstrated.
10. **Repeat:** Continue accumulating experience and refining domain expertise.

```
Perform Work
      │
      ▼
Capture Experience
      │
      ▼
Extract and Verify Knowledge
      │
      ▼
Classify Knowledge
      │
      ▼
Update LoRA Adapter
      │
      ▼
Evaluate Performance
      │
      ▼
Validate Compatibility
      │
      ▼
Deploy Improved Adapter
      │
      └──────────► Repeat
```

This establishes a feedback loop in which performing work generates opportunities to improve future performance.

Learning can occur periodically or when sufficient verified training data has accumulated. Individual interactions do not need to trigger immediate weight updates.

Previously acquired training examples should also be retained and selectively reused to reduce catastrophic forgetting.

## Expected Benefits

- Reduced context window consumption.
- Reduced redundant information retrieval.
- Lower inference costs.
- Faster task completion.
- Improved architectural understanding.
- Improved domain-specific reasoning.
- Greater consistency with established engineering practices.
- Reduced dependence on increasingly complex external memory systems.
- Accumulation of institutional expertise.
- Personalized agent behavior.
- Shared foundation model infrastructure.
- Increased agent effectiveness over time.

These benefits are hypotheses to be validated experimentally rather than guaranteed outcomes.

## Technical Challenges

- **Catastrophic forgetting:** Retaining previously acquired expertise while learning new information.
- **Knowledge staleness:** Correcting learned assumptions as systems evolve.
- **Adapter capacity:** Determining the appropriate adapter rank and parameter capacity for accumulating domain expertise.
- **Adapter interference:** Ensuring that organizational, team, and individual adaptations remain compatible.
- **Knowledge acquisition:** Ensuring that training produces transferable understanding rather than superficial memorization.
- **Training data quality:** Preventing incorrect information and unsuccessful approaches from becoming learned behavior.
- **Reward hacking:** Preventing optimization for verification mechanisms at the expense of genuine correctness.
- **Hierarchical updates:** Managing dependent adapters when parent adapters are updated.
- **Foundation model upgrades:** Preserving accumulated expertise when migrating to newer foundation models, since LoRA adapters are generally specific to the foundation model against which they were trained.
- **Security and privacy:** Protecting proprietary knowledge incorporated into model parameters and enforcing appropriate access boundaries.
- **Training economics:** Ensuring that the benefits of continual learning outweigh its computational costs.

## Evaluation Strategy

The central hypothesis should be evaluated by comparing a continuously trained, domain-specialized model against an unmodified foundation model with access to equivalent tools, retrieval systems, and external memory.

Evaluation should use unseen tasks that were not included in training, preferably originating after the training data cutoff.

### Experimental Groups

| Group | Training Configuration |
| --- | --- |
| A — Baseline | Frozen foundation model with runtime retrieval |
| B — Domain Knowledge | Foundation model + DAPT-trained LoRA |
| C — Domain Behavior | Foundation model + DAPT and SFT-trained LoRA |
| D — Domain Execution | Foundation model + DAPT, SFT, and RLVR-trained LoRA |
| E — Continual Learning | Foundation model + LoRA continuously updated through accumulated experience |
| F — Hierarchical Learning | Foundation model + organization, team, and individual LoRA adapters |

All groups should have access to equivalent runtime tools and retrieval capabilities during standard task evaluations.

Retrieval-disabled evaluations can additionally measure how much domain knowledge has been internalized by the model itself.

### Performance Metrics

- Task completion rate.
- Solution correctness.
- Context token consumption.
- Number of retrieval operations.
- Time to task completion.
- Total training and inference costs.
- Architectural compliance.
- Human acceptance rate.
- Knowledge retention across training iterations.
- Ability to adapt to changing information.
- General reasoning capability retention.
- Hierarchical adapter compatibility.

Performance should be measured across successive adapter versions to determine whether accumulated experience produces sustained improvements.

The objective is to demonstrate that accumulated experience produces measurable improvements in intelligence, efficiency, and task performance.

## Long-Term Vision

The intelligence of an AI agent should not be determined exclusively by the capabilities of its foundation model.

It should also be determined by the experience it has accumulated, the environments it has operated within, and the knowledge it has acquired through performing meaningful work.

Two agents initialized from the same foundation model should be capable of developing substantially different expertise based on their respective experiences.

A newly initialized agent and an agent with two years of verified experience should not have equivalent domain-specific capabilities.

The experienced agent should have developed a deeper understanding of its environment, stronger intuition about problems, and more effective approaches to solving them.

This represents a shift from stateless intelligence augmented by external memory toward persistent, continuously evolving domain intelligence.

**The future of AI agents should not be defined solely by larger models, larger context windows, or more sophisticated orchestration. It should also be defined by their ability to learn from experience.**

**AI agents should become more intelligent through the work they perform.**

**AI agents should gain tenure.**