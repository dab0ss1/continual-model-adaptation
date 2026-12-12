# Continual Model Adaptation

## Building Models That Gain Tenure

> An AI agent should not merely remember the work it has done. Doing the work should make it a more capable agent.

## Problem Statement

Modern AI agents rely heavily on context engineering, retrieval, external memory, and tool orchestration to acquire domain-specific knowledge.

Although these approaches provide access to information, they do not fundamentally improve the intelligence of the underlying model. Every new session may require the model to rediscover information that it has encountered hundreds of times before.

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

The proposed architecture uses open-weight foundation models combined with independently trainable **Low-Rank Adaptation (LoRA)** adapters that capture specialized knowledge at different organizational levels.

The foundation model remains frozen throughout the learning lifecycle. All domain-specific learning occurs through updates to the adapter weights.

This allows general intelligence and domain-specific expertise to evolve independently without requiring full-model retraining.

Two complementary architectures are proposed:

1. **Integrated Domain Intelligence:** Domain expertise is embedded directly into the model responsible for reasoning and task execution.
2. **Domain Knowledge as a Service (DKaaS):** Domain expertise is embedded into a specialized model that other models can consult.

Both architectures aim to replace unnecessary rediscovery with accumulated expertise. They differ in how that expertise is integrated into the task execution process.

## Core Principles

- **Experience compounds:** Completing work should improve the agent's ability to perform future work.
- **Knowledge becomes intelligence:** Stable, transferable knowledge should influence model reasoning rather than exist exclusively in external storage.
- **Context is a limited resource:** Previously acquired knowledge should not need to be repeatedly injected into the context window.
- **Retrieval remains available:** Current, precise, or uncertain information should still be retrieved and verified when necessary.
- **Learning must be verifiable:** Model updates should be based on validated knowledge, successful outcomes, and measurable improvements.
- **Specialization is independent:** Domain-specific learning should not require modifying or duplicating the foundation model.
- **Improvement must be continuous:** Learning should be an ongoing component of the agent lifecycle rather than a one-time customization process.
- **Intelligence can be modular:** General reasoning capabilities and institutional expertise can evolve independently.
- **Knowledge should outlive model generations:** Accumulated domain expertise should not be unnecessarily discarded when newer foundation models become available.

## Knowledge Classification

Not all information should be incorporated into model weights.

A distinction must be made between durable institutional knowledge and information that requires runtime verification.

| Embed in Model Weights          | Retrieve at Runtime              |
| ------------------------------- | -------------------------------- |
| Architectural principles        | Current implementations          |
| Common service relationships    | Latest API signatures            |
| Engineering conventions         | Recent commits                   |
| Internal library usage patterns | Live production metrics          |
| Common debugging approaches     | Current deployment configuration |
| Business domain understanding   | Exact source code                |
| Historical design rationale     | Recently changed requirements    |
| Common problem-solving patterns | Time-sensitive information       |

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

Unlike external memory or prompt-based customization, LoRA modifies the model's internal computations. Learned knowledge and behaviors can therefore influence inference without being explicitly injected into the adapted model's context window.

This provides several advantages:

- Reduced training resource requirements compared to full-model fine-tuning.
- Preservation of the original foundation model weights.
- Independent specialization across multiple domains.
- Independent adapter versioning, deployment, and rollback.
- Shared foundation model infrastructure.
- No additional context tokens required within the adapted model to represent learned knowledge.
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

Each adapter is intended to contribute a distinct layer of specialization.

Only the adapter being trained receives parameter updates. All preceding layers remain frozen during that training process.

Each adapter can be independently trained, versioned, evaluated, deployed, and rolled back.

Although LoRA weight adjustments can be additive, independently learned knowledge and behaviors are not guaranteed to compose without interference. Adapter compatibility must be evaluated as underlying layers evolve.

This architecture enables general intelligence to be shared while specialized expertise accumulates independently across organizations, teams, and individuals.

## Intelligence Deployment Architectures

The hierarchical learning architecture can be deployed in two primary configurations.

### Architecture A — Integrated Domain Intelligence

In this architecture, specialized adapters are applied directly to the foundation model responsible for reasoning, planning, and task execution.

```
Open-Weight Foundation Model
            +
    Organization LoRA
            +
        Team LoRA
            +
     Individual LoRA
            │
            ▼
    Specialized AI Agent
            │
            ▼
 Reasoning, Planning, Execution
```

The model performing the work is also the model that possesses the accumulated domain expertise.

Learned knowledge directly influences its reasoning throughout inference, without requiring a separate request to an external knowledge system.

This most closely resembles how an experienced human operates. General intelligence and accumulated domain expertise are combined within the same reasoning process.

#### Advantages

- Domain expertise directly influences task reasoning.
- No additional inference calls for internalized knowledge.
- No additional context tokens required to communicate learned knowledge between models.
- Unified reasoning and domain understanding.
- Ability to specialize both knowledge and task execution behavior.
- Potential for deeper integration between learned expertise and problem-solving capabilities.

#### Limitations

- Requires access to a trainable foundation model.
- Task execution quality depends on the capabilities of the selected foundation model.
- Adapters are generally tied to the foundation model against which they were trained.
- Foundation model upgrades may require adapter retraining.
- The specialized model must be capable of both acquiring knowledge and executing complex tasks.

### Architecture B — Domain Knowledge as a Service (DKaaS)

An alternative architecture separates general reasoning intelligence from domain-specific intelligence.

Rather than requiring a single model to possess both capabilities, a smaller open-weight model can be trained specifically to acquire institutional knowledge.

A separate, potentially much more capable, general-purpose model remains responsible for reasoning, planning, coding, and task execution.

The general-purpose model consults the specialized knowledge model whenever domain expertise is required.

```
          User Task
              │
              ▼
    General-Purpose Model
    Reasoning and Execution
              │
              │ Domain Question
              ▼
    Domain Knowledge Model
    ┌─────────────────────┐
    │ Frozen Foundation   │
    │ Organization LoRA   │
    │ Team LoRA           │
    │ Individual LoRA     │
    └─────────────────────┘
              │
              │ Synthesized Answer
              ▼
    General-Purpose Model
              │
              ▼
       Task Completion
```

The domain knowledge model functions as a specialized expert whose primary responsibility is to acquire, retain, and communicate institutional expertise.

It does not necessarily need advanced coding, planning, or autonomous task execution capabilities. Its primary objective is accurate domain understanding and knowledge communication.

The general-purpose model can be either open-weight or closed-weight, since it does not need to be modified.

A conceptual interface could be as simple as:

```
ask_domain_expert(question) -> answer
```

For example, rather than searching multiple repositories and documents to understand a system's architecture, the primary agent could ask:

- Which service owns this responsibility?
- How do these components interact?
- What internal capabilities already exist?
- Why was this architectural decision made?
- What is the recommended approach to implementing this feature?
- What are the common failure modes within this system?

The specialized model attempts to answer from its learned weights without requiring retrieval or tool execution.

When exact, current, or uncertain information is required, authoritative external sources remain available for verification.

#### Separation of Intelligence

| General-Purpose Model | Domain Knowledge Model |
| --- | --- |
| General reasoning | Institutional knowledge |
| Task planning | Architectural understanding |
| Code generation | Service relationships |
| Tool orchestration | Historical decisions |
| Complex problem-solving | Engineering conventions |
| Task execution | Business domain expertise |
| General intelligence | Accumulated domain expertise |

This creates a separation between the intelligence responsible for performing work and the intelligence responsible for understanding the environment in which that work occurs.

#### Relationship to Traditional Retrieval

Traditional retrieval systems store and retrieve information externally. The consuming model must then interpret the retrieved information and reconstruct the relevant domain understanding.

A domain knowledge model attempts to internalize that understanding during training and communicate it directly when requested.

| Traditional Retrieval | Domain Knowledge Model |
| --- | --- |
| Knowledge stored in documents and embeddings | Knowledge learned through model parameters |
| Retrieves relevant documents or code | Generates synthesized domain-specific answers |
| Understanding is reconstructed during inference | Understanding is acquired during training |
| Updates through indexing | Updates through post-training |
| Can provide direct source attribution | Cannot inherently guarantee source attribution |
| Well suited for exact and current information | Intended for durable and transferable expertise |
| May return substantial context | May return concise, synthesized answers |

This architecture is not intended to eliminate traditional retrieval entirely.

Instead, it introduces a new knowledge acquisition mechanism that can complement retrieval and potentially replace it for questions involving stable, previously learned domain knowledge.

#### Advantages

- **Model independence:** Domain expertise can be consumed by any general-purpose model, including closed-weight models.
- **Independent evolution:** General reasoning capabilities and domain knowledge can improve independently.
- **Preservation of expertise:** Replacing the primary execution model does not require retraining the knowledge model.
- **Reduced training scope:** The knowledge model can focus on domain understanding rather than complex task execution.
- **Shared institutional intelligence:** Multiple agents can consult the same specialized knowledge model.
- **Potential context efficiency:** Concise synthesized answers may consume fewer context tokens than retrieved documents.
- **Simplified adoption:** Existing agents can integrate domain expertise through a single model-backed interface.
- **Independent scaling:** Knowledge acquisition and task execution infrastructure can be managed separately.

#### Limitations

- The primary model must recognize when it requires domain expertise.
- Consulting the knowledge model introduces additional inference calls.
- The knowledge model's responses still consume context tokens in the primary model.
- Incorrect or outdated knowledge can propagate into downstream reasoning.
- Smaller knowledge models may have insufficient capacity for complex or extensive domains.
- Learned knowledge does not inherently provide source attribution.
- Domain expertise does not directly influence the primary model's reasoning until it is communicated.

The specialized model must therefore be evaluated not only on its ability to answer questions, but also on its ability to communicate uncertainty and recognize when authoritative verification is required.

### Architecture Comparison

| Characteristic | Integrated Domain Intelligence | Domain Knowledge as a Service |
| --- | --- | --- |
| Domain knowledge location | Execution model weights | Specialist model weights |
| Reasoning and execution | Adapted foundation model | Independent general-purpose model |
| Closed-weight execution models | Not directly supported | Supported |
| Additional knowledge inference calls | None for internalized knowledge | Required |
| Knowledge-related context overhead | None for internalized knowledge | Specialist responses |
| Domain expertise during reasoning | Directly integrated | Communicated on demand |
| Execution model upgrades | May require adapter retraining | Independent of knowledge model |
| Knowledge sharing across agents | Shared compatible adapters | Shared specialist model |
| Training scope | Knowledge and task execution | Primarily knowledge acquisition |
| Initial implementation scope | Broader | Potentially smaller |

Neither architecture is inherently superior across all use cases.

Integrated intelligence may provide deeper specialization and more efficient inference. Specialized intelligence may provide greater flexibility, easier adoption, and independence from rapidly evolving general-purpose models.

The appropriate architecture should be determined through empirical evaluation.

### Hybrid Intelligence Architecture

The two architectures are not mutually exclusive.

A specialized execution model may retain frequently used domain knowledge in its own weights while consulting other specialized knowledge models for expertise outside its immediate domain.

```
         Specialized Execution Model
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
      Domain A   Domain B   Domain C
       Expert     Expert     Expert
```

This could enable agents to develop deep expertise within their own domains while collaborating with other models that have accumulated different institutional knowledge.

An organization could maintain a collection of independently evolving domain experts rather than attempting to incorporate all organizational knowledge into every agent.

This resembles how experienced humans develop specialized expertise while consulting other experts when operating outside their own domains.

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

Teach the model how work is performed and how knowledge is communicated within its domain.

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

For specialized knowledge models, SFT can primarily focus on factual question answering, architectural explanations, conceptual relationships, and communicating uncertainty.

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
- Verified relationships between domain concepts.

Historical engineering tasks can be reconstructed into repeatable training environments, allowing the model to learn from previously solved problems.

Once correctness is established, rewards can additionally encourage:

- Efficient reasoning.
- Reduced context consumption.
- Fewer unnecessary retrieval operations.
- Reduced redundant tool execution.
- Faster task completion.
- Concise and accurate knowledge communication.
- Appropriate abstention when knowledge is insufficient.

The objective is to improve both the model's ability to solve domain-specific problems and its efficiency in doing so.

### Architecture-Specific Training Objectives

The relative importance of each training stage depends on the architecture being developed.

| Training Objective | Integrated Model | Knowledge Model |
| --- | --- | --- |
| Domain knowledge acquisition | Primary | Primary |
| Factual accuracy | Primary | Primary |
| Knowledge communication | Secondary | Primary |
| Uncertainty calibration | Important | Primary |
| Coding capabilities | Primary for coding agents | Optional |
| Task execution | Primary | Optional |
| Tool orchestration | Important | Optional |
| Domain-specific problem-solving | Primary | Relevant to answering domain questions |

A specialized knowledge model may initially require only supervised fine-tuning or a combination of DAPT and SFT.

RLVR can be introduced when verifiable knowledge exercises or more advanced reasoning objectives are available.

Not every deployment requires all three training stages.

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

In the specialized intelligence architecture, experiences generated by multiple execution agents can contribute to improving a shared domain knowledge model, subject to appropriate verification and access controls.

Learning can occur periodically or when sufficient verified training data has accumulated. Individual interactions do not need to trigger immediate weight updates.

Previously acquired training examples should also be retained and selectively reused to reduce catastrophic forgetting.

## Initial Proof of Concept

The initial implementation should focus on validating knowledge acquisition rather than building the complete continual learning infrastructure.

The central question is:

**Can an open-weight model acquire sufficient domain-specific knowledge through LoRA training to accurately answer unseen questions without retrieval, external memory, or tool execution?**

The initial experiment requires:

- One open-weight foundation model.
- One domain or codebase.
- One trainable LoRA adapter.
- A verified domain-specific training dataset.
- A separate evaluation dataset.
- A one-time training process.

The foundation model should remain frozen throughout training.

### Experimental Process

1. Collect authoritative domain-specific information.
2. Generate and verify training examples.
3. Train a single LoRA adapter using supervised fine-tuning.
4. Evaluate the original foundation model without retrieval.
5. Evaluate the adapted model without retrieval.
6. Compare factual accuracy, conceptual understanding, and hallucination rates.
7. Experiment with DAPT and RLVR if additional knowledge acquisition or reasoning improvements are required.

Evaluation questions should include:

- Previously learned facts expressed through different question formulations.
- Questions requiring relationships between multiple learned concepts.
- Questions that require reasoning from learned domain knowledge.
- Questions involving information absent from the training dataset.
- Questions containing incorrect assumptions.

The objective is to distinguish superficial memorization from transferable domain understanding and determine whether the model can appropriately recognize gaps in its knowledge.

### Secondary Experiment — Specialized Knowledge Integration

After validating knowledge acquisition, expose the adapted model as a domain knowledge interface to a separate general-purpose execution model.

Compare the following configurations on equivalent unseen tasks:

- General-purpose model using traditional retrieval.
- General-purpose model consulting the specialized knowledge model.
- General-purpose model consulting the specialized knowledge model with traditional retrieval available as a fallback.

This experiment determines whether learned domain expertise provides practical advantages when consumed by a more capable reasoning and execution model.

Neither experiment requires continuous training, hierarchical adapters, or automated learning infrastructure.

Those capabilities should be introduced only after the fundamental hypothesis has been validated.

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
- Reusable domain expertise across multiple agents.
- Greater independence between general reasoning intelligence and domain-specific intelligence.
- Increased agent effectiveness over time.

These benefits are hypotheses to be validated experimentally rather than guaranteed outcomes.

In particular, specialized knowledge models introduce additional inference costs that must be evaluated against potential reductions in retrieval, context consumption, and task execution time.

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
- **Knowledge routing:** Determining when an execution model should consult a specialized knowledge model.
- **Knowledge reliability:** Preventing hallucinated or outdated knowledge from influencing downstream task execution.
- **Knowledge attribution:** Providing mechanisms for verifying learned knowledge against authoritative sources when necessary.
- **Inference overhead:** Ensuring that additional knowledge model calls do not outweigh their benefits.
- **Security and privacy:** Protecting proprietary knowledge incorporated into model parameters and enforcing appropriate access boundaries.
- **Training economics:** Ensuring that the benefits of continual learning outweigh its computational costs.

## Evaluation Strategy

The central hypothesis should be evaluated by comparing continuously trained, domain-specialized models against unmodified foundation models with access to equivalent tools, retrieval systems, and external memory.

Evaluation should use unseen tasks that were not included in training, preferably originating after the training data cutoff.

### Experimental Groups — Integrated Intelligence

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

### Experimental Groups — Specialized Intelligence

| Group | Configuration |
| --- | --- |
| G — Traditional Retrieval | General-purpose model with conventional retrieval |
| H — Synthesized Retrieval | General-purpose model with a separate retrieval-backed model that summarizes domain information |
| I — Learned Knowledge | General-purpose model with a trained domain knowledge model |
| J — Hybrid Knowledge | General-purpose model with a trained knowledge model and retrieval fallback |
| K — Continual Knowledge | General-purpose model with a continuously trained knowledge model |

All groups should use the same general-purpose execution model, equivalent task execution tools, and comparable access to domain information.

The synthesized retrieval baseline is particularly important because it distinguishes the benefits of learned knowledge from the benefits of simply having another model summarize retrieved information.

Experiments should separately measure closed-book knowledge accuracy and end-to-end task performance.

### Performance Metrics

- Task completion rate.
- Solution correctness.
- Domain-specific factual accuracy.
- Conceptual understanding.
- Hallucination rate.
- Uncertainty calibration.
- Context token consumption across all participating models.
- Number of retrieval operations.
- Number of knowledge model calls.
- Time to task completion.
- Total training and inference costs.
- Architectural compliance.
- Human acceptance rate.
- Knowledge retention across training iterations.
- Ability to adapt to changing information.
- General reasoning capability retention.
- Hierarchical adapter compatibility.
- Knowledge transfer across different execution models.

Performance should be measured across successive adapter versions to determine whether accumulated experience produces sustained improvements.

The objective is to demonstrate that accumulated experience produces measurable improvements in intelligence, efficiency, and task performance.

## Long-Term Vision

The intelligence of an AI agent should not be determined exclusively by the capabilities of its foundation model.

It should also be determined by the experience it has accumulated, the environments it has operated within, and the knowledge it has acquired through performing meaningful work.

Two agents initialized from the same foundation model should be capable of developing substantially different expertise based on their respective experiences.

A newly initialized agent and an agent with two years of verified experience should not have equivalent domain-specific capabilities.

The experienced agent should have developed a deeper understanding of its environment, stronger intuition about problems, and more effective approaches to solving them.

Furthermore, institutional intelligence should not necessarily be coupled to a single generation of general-purpose models.

Organizations could maintain specialized intelligence that continuously evolves independently of the models responsible for executing tasks.

As newer and more capable general-purpose models become available, they could immediately benefit from the accumulated expertise of existing domain knowledge models.

Over time, an organization could develop an ecosystem of specialized models, each possessing deep expertise within its respective domain, capable of collaborating and sharing knowledge with other agents.

This represents a shift from stateless intelligence augmented by external memory toward persistent, continuously evolving domain intelligence.

Whether that intelligence resides directly within the execution model or within a specialized knowledge model is an architectural decision.

The fundamental principle remains the same.

**The future of AI agents should not be defined solely by larger models, larger context windows, or more sophisticated orchestration. It should also be defined by their ability to learn from experience.**

**AI agents should become more intelligent through the work they perform.**

**AI agents should gain tenure.**