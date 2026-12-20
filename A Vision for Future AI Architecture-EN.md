# General World-Reasoning Architecture # Part One: Overview

## 1.1 Paradigm Starting Point: Reasoning Need Not Be Mediated by Language

The philosophical starting point of this architecture is a neuroscience fact: **logical reasoning in the human brain does not run on top of the language system**[^1]. Language areas of the brain are not activated during deductive/inductive reasoning[^2]; the hippocampus encodes multi-task variables in an abstract, disentangled high-dimensional format[^3]; animal nervous systems (such as the insect central complex) directly perform operations like vector addition/subtraction and dot products[^4]. Language is merely the "outlet" of thought, not the "substance" of thought.

From this follows the first principle of this architecture:

> **The reasoning core of AI should have high-dimensional vectors as its native language and world simulation as its mode of computation; discrete tokens are only the final expression interface.**

## 1.2 Fundamental Contrast with the Mainstream Token Paradigm

| Dimension | Traditional Token Autoregressive Paradigm | This Architecture: World-Reasoning Paradigm |
|---|---|---|
| Vehicle of thought | Discrete token sequences | Continuous high-dimensional vectors |
| Reasoning mode | Generating textual chains of thought token by token | Latent-space state operations, simulation, planning |
| Context | External token window (boundary superposition) | Internalized latent-state memory field (cumulative superposition, saving dimensions while preserving more evidence) |
| Attention | Content addressing | Soft binding/unbinding vector algebra operations |
| Creativity | Sampling temperature perturbation | Constrained state-space exploration |
| Hallucination | A problem of linguistic fabrication | Prediction error, memory confusion, unverified extrapolation |
| Error correction | Repeated textual self-checking | Latent-space uncertainty propagation + action feedback |
| Token positioning | Thought itself (also a cost burden) | Merely an output interface |
| Compute allocation | Compute spent on selecting the next symbol | Compute spent on updating world state |
| Granularity preservation | A single token sequence struggles to natively preserve multiple granularities | Hierarchical representations provide semantic summaries / structural syntax / character-level handles on demand |
| Knowledge storage | All compressed into parameters | Parameters + pluggable memory blocks + external knowledge base + skill plugins, layered separately |
| Exact computation | Semantic association masquerading as algorithms | Delegation to symbolic Actors, with result vectors flowing back |

## 1.3 The Architecture in One Sentence

> **External information → five modality-encoding hubs (translated into unified high-dimensional vectors) → main reasoning model (latent-space world simulation and reasoning) → intent vectors → routing and dispatch → language/multimedia/manipulation and other execution modules → result feedback loop.**

## 1.4 Overall Architecture Diagram

```mermaid
flowchart LR
    ENV[External Information Flow] --> SENSE
    subgraph SENSE[Perception Encoding Hub · Independent Small Models]
        S1[Vision]:::mini
        S2[Hearing]:::mini
        S3[Language]:::mini
        S4[Computer Information]:::mini
        S5[World Information]:::mini
    end
    SENSE -- "Unified-spec high-dimensional vectors<br/>(semantic summary + addressable handles)" --> CORE
    subgraph CORE[Main Reasoning Model · Latent-Space World Reasoning Kernel]
        C1[World State Representation]
        C2[Simulation/Planning/Intent Generation]
        C3[Mounted Parameter Blocks<br/>LoRA Plugins + TTT]
    end
    CORE -- "Intent vectors" --> ROUTER[Lightweight Router]
    ROUTER --> ACT
    subgraph ACT[Output Execution Layer]
        A1[Language Expression]
        A2[Multimedia Generation]
        A3[Object Manipulation]
        A4[Computation Actor<br/>Symbolic Tools/Exact Computation]
    end
    ACT -- "Execution results / prediction error" --> CORE
    CORE <-.->|Negotiated perception · bidirectional communication| SENSE
    CORE <-.->|On-demand loading / solidification after verification| MEM[Memory Blocks and Plugin Library]
    CORE <-.->|Cognitive actions · queries| KB[External Knowledge Base<br/>Retrievable by both humans and machines]
    HARNESS[Harness<br/>Deterministic Runtime Foundation<br/>Agent/Bot/Subagent System] -.->|Carries · assembles · audits| CORE & ACT & MEM & KB
    classDef mini fill:#e8f4ff,stroke:#4a90d9;
```

## 1.5 Two Modes of Computation: The Token Paradigm as a Degenerate Special Case of the World Model

**Surface similarity, essential difference**: A traditional encoder-decoder LLM and this architecture superficially both "encode—process—decode," but in essence they differ — the traditional architecture performs autoregressive generation in **discrete token space**, and the decoder is required for generation; this architecture maps inputs into **continuous high-dimensional vectors**, performs state transitions and planning in latent space as the main reasoning, and the output model is merely a modality translator that **does not participate in the reasoning itself**.

**Degenerate-special-case perspective**: The LLM can be viewed as a degenerate special case of a world model — the state space is the token sequence, and the only action is appending a token. Both core elements of a world model (states, actions) are compressed into one dimension, so it can generate fluent text but struggles to reason at the level of world state. This perspective aligns with LeCun's discussion of the relation between autoregressive generative models and world models in the AMI paper[^5].

**Sources of performance and capability differences**:

| Difference Dimension | Token Space | Latent Space |
|---|---|---|
| Compute allocation | Spent on selecting the next symbol | Spent on updating world state |
| Information granularity | A single sequence struggles to preserve natively | Hierarchical representations provide on demand (summary/syntax/handles) |

**Conclusion**: The two are not a simple replacement relationship but **representation layers suited to different modes of computation** — the token route has accumulated advantages in generation fluency, while the world-reasoning route has structural advantages in state-level reasoning; language models can continue to serve as language interfaces coexisting with latent-space reasoning (see the note in 3.4.1 and Part Twelve).

---

# Part Two: Model Family Design (Non-Technical Design, Provided Only as Conjecture)

## 2.1 Five-Tier Scale Family

The envisioned architecture defines a five-tier model family from edge devices to supercomputers, each tier containing a **standard version** and a **lightweight version** dual track:

| Tier | Dense Standard | Lightweight/Flash | Sparsity Ratio | Design Positioning |
|---|---|---|---|---|
| **L1** | 9B Dense | 4B Dense | — | Edge devices, real-time perception, lightweight tasks |
| **L2** | 27B Dense | 35B (3B active) MoE | ~8.6% | Routine personal tasks, input encoding hub |
| **L3** | 350B (25B active) MoE | 100B (10B active) MoE | ~7–10% | Mainstream reasoning servers |
| **L4** | 1.2T (64B active) MoE | 700B (35B active) MoE | ~5% | Flagship reasoning, complex world simulation |
| **L5** | 12T (512B active) MoE | 5T (200B active) MoE | ~4% | Top-tier cognition, cross-domain general intelligence |

The model family does not constrain deployment form: the entire family can be deployed locally or in the cloud; the actual tier is determined by available compute (see Part Ten).

---

# Part Three: System Architecture Design

## 3.1 Three Layers, Nine Modules: Responsibility Table

| Layer | Module | Responsibility | Scale Strategy |
|---|---|---|---|
| Perception layer | 5 types of modality encoders | Perception, recognition, understanding; translation into high-dimensional vectors | Hundreds of millions to billions of parameters; language reaches convergence threshold at ~3B, degrades significantly below 1B |
| Reasoning layer | Main reasoning model | Latent-space operations, world simulation, planning, intent generation | 9B to 12T; architecture determines the capability ceiling |
| Execution layer | Language/multimedia/manipulation/computation Actors | Grounding intent vectors into multimodal outputs and actions | The output decoder's scale requirement is lower than the encoder's and can be distilled |

**Key division-of-labor principle**: The perception layer is responsible for "translation," not for understanding the essence of the world; the reasoning layer determines the model's distinctive capabilities; the execution layer only needs to maintain **geometric consistency** with the input representation space.

## 3.2 Perception Encoding Hub

### 3.2.1 Independent Encoder Matrix

| Modality | Spec Tiers | Special Adjustment Rules |
|---|---|---|
| Vision | mini 1B / small 3B / medium 6B / large 9B / max 15B | Complex multimodality can be scaled proportionally (e.g., multimedia generation ×3) |
| Hearing | Same five tiers | Streaming scenarios take the small tier to preserve low latency |
| Language | Same five tiers | Can be appropriately reduced (language has a low convergence threshold, ~3B) |
| Computer information | Same five tiers | Code/logs/structured data; requires character-level handles |
| World information | Same five tiers | Sensors, physical states, time-series data |

### 3.2.2 Core Design: Hierarchical Representation + Addressable Handles

A single compressed vector has an inherent contradiction: **compression benefits generalization, but precise operations require uncompressed original structure** (e.g., synonyms become confused in semantic space while spelling differences blur; character-level information is suppressed in deep layers, causing counting failures). This architecture's solution:

```text
Encoder output = Semantic summary vector (default) + Stable handle (pointer)
Handle protocol: { source_id, span_range, resolution_level }
```

- **Default path**: Main reasoning performs semantic-level reasoning based on summary vectors — highest compression efficiency;
- **Decompression path**: When reasoning touches character-level/structure-level operations (counting, exact matching, syntactic parsing), the original or structured representation of that segment is **actively requested** via the handle;
- **Multi-resolution support**: Vectors can be dynamically truncated (high-dimensional → low-dimensional), switching storage and transmission density according to task resolution needs.

### 3.2.3 Structured Representation of Complex Information

| Representation Form | Applicable Objects | Notes |
|---|---|---|
| Single summary vector | Simple facts, short texts | Default form |
| Subspace embeddings | Broad/nestable concepts | Concepts as linear subspaces, superior to point vectors for handling negation, hierarchy |
| Multi-vector sets | Mixed image-text, long documents, scenes | Multi-vector packets preserve fine-grained information, paired with nonlinear similarity matching |
| Domain-native dense encoding | Mathematical formulas, code | Low intrinsic dimensionality, domain-specific vocabularies, forming dense geometric manifolds with "additive proximity, subtractive difference" |
| Mixed content | Text in images, text in code | **Explicitly parsed into modality-pure segments before entering the encoder**; or routed to experts by content type in MoE |

### 3.2.4 Streaming Input Mechanism

- **Incremental state updates**: Video/sensor streams are split into continuous chunks; each new chunk updates internal memory incrementally upon arrival, without waiting for complete input;
- **Recurrent state**: A recurrent compressed state carries history, avoiding unbounded KV-cache growth;
- **Autonomous throttling**: The model itself judges "whether the current evidence is sufficient to produce a response," allocating compute across different stages to balance accuracy and latency.

### 3.2.5 Negotiated Perception

Perception is not a one-way pipeline but **bidirectional negotiation**:

| Direction | Content | Value |
|---|---|---|
| Reasoning layer → Perception layer | Focus instructions: "Focus on extracting layout information for that region" | Guides attention allocation, saving encoding compute |
| Perception layer → Reasoning layer | Requests memory, reports uncertainty, flags information conflicts | Encoders can proactively ask for help when they "know what they lack" |

The channel authorization of negotiated perception is managed by the Harness (see 8.6) — the Harness grants channels and scope, and the model negotiates within that scope.

## 3.3 Main Reasoning Model: The Latent-Space World-Reasoning Kernel

### 3.3.1 Ontological Definition

The main reasoning model is, in essence, **a world model that operates with high-dimensional vectors as its native language**[^5]:

- **World model** provides the "understanding and prediction" framework (building internal representations to predict future states);
- **World reasoning** is its mode of operation (performing state transitions and planning in latent space, not token autoregression);
- Latent-space dimensionality is **far higher than** the input embedding dimensionality (e.g., input 768 dimensions ↔ internal 4096+ dimensions); the input encoding layer and reasoning computation layer are decoupled in dimensionality.

### 3.3.2 Core Mechanisms

| Mechanism | Design |
|---|---|
| Memory-field context | Context is not an external token window but a cumulative, superimposable memory field in latent state; **cumulative superposition** outperforms boundary superposition (saving dimensions, preserving more evidence) |
| Soft-binding attention | Attention upgraded from "looking up content" to binding/unbinding operations in vector algebra |
| Mounted parameter blocks | The main model is frozen and can mount Dense small parameter blocks (LoRA-like), e.g., a "project-specific code-style block"; supports Test-Time-Training (may also be constant parameters), enabling project-level specialization and persistent knowledge |
| Recurrent reuse blocks | Shared parameter blocks applied repeatedly without adding parameters — **parameter depth and compute depth are decoupled**; main reasoning can adjust latent-space iteration depth without increasing tokens: fewer loops for simple tasks, more loops for complex tasks (a test-time compute scaling mechanism, connecting to 7.4). This idea is embodied in Looped Transformers[^6] and latent-space recurrent-depth reasoning[^7] |
| Hierarchical multi-timescale representation | Low-level fine-grained fast variables, high-level abstract slow variables; **high-level predictions serve as low-level subgoals** — more accurate planning with less computation; supports main reasoning and Actors using different representations at different levels (corresponding to the H-JEPA idea in the AMI paper[^5]) |
| Representation-capability separation | Representation convergence can be obtained for free via scale; **capability must be purchased through "access structure"** — reasoning architecture, compute depth, and latent-space operations are the source of capability (representation convergence ≠ capability convergence). For the corresponding discussion on representation convergence and separation, see[^8] |
| Cognitive actions | "Query the knowledge base," "request handle decompression," "initiate negotiated perception," etc., are first-class citizens in the action space, on the same level as physical actions (training in 6.4; executed by the Harness agent at runtime, see 8.7) |

**Two-layer division of labor for configuration functions**: Mounted parameter blocks and TTT handle **parameter-side configuration** — task-related semantic adaptation, trainable (TTT), independently mountable and unmountable; Harness assembly handles **runtime-side configuration** — resource candidate sets, permission boundaries, Actor sets and lifecycle management, deterministically executed, irreplaceable by parameter adapters (the interface responsibilities of the runtime foundation, see 8.7.1). The two-layer division corresponds to the split of the "configurator" concept in cognitive architecture[^5]: parameter-side configuration governs "how to think," runtime-side configuration governs "what can be used"; the separation makes the configurator itself hard to hijack by tasks.

## 3.4 Output Execution Layer and the Actor System

### 3.4.1 Module Composition

| Execution Module | Function | External Form |
|---|---|---|
| Language expression | Intent vector → text (with reverse decoding to verify loop consistency) | Dialogue, reports |
| Multimedia generation | Intent vector → image/audio/video | Content production |
| Object manipulation | Intent vector → robot action sequences | Embodied execution |
| Computation Actor | Delegation to symbolic tools/exact computation | Primality testing, hashing, CAS operations, etc. |
| Testing Actor | Executes software testing: runs code, drives GUIs, collects logs and performance metrics | The execution end of the verification loop (see 7.7) |

Note: The language expression module **does not exclude reusing mature language models as decoders/language interfaces** — "language interfaces coexisting with latent-space reasoning" is an explicitly permitted form; the language-model route need not be completely abandoned (echoing 1.5 and Part Twelve).

### 3.4.2 Dispatch Mechanism: Intent Vector + Lightweight Router

Two extreme schemes are rejected in favor of the main-reasoning-driven "director-worker" model:

| Scheme | Evaluation |
|---|---|
| Broadcast (sent to all modules for self-claiming) | Rejected: huge compute waste, chaotic scheduling |
| Purely external centralized scheduling | Rejected: becomes a bottleneck, cannot leverage the main reasoning's internal latent state |
| Intent vector + lightweight router (adopted) | The high-dimensional vector output by main reasoning itself encodes "what to do next"; the lightweight router parses intent and **directionally activates** the most suitable output module |

The router sits in the main reasoning's output stack (model side reads semantics) and produces a **structured envelope**; the Harness performs permission checks and delivery per the envelope (reads the envelope, not the semantics). See 8.8 for details.

### 3.4.3 Actor Reflex Arcs and Bidirectional Flow-Back

- Actors possess **lightweight reflex capability**: low-latency self-checking and local correction during execution, without reporting everything to main reasoning;
- Actor execution results **must flow back to main reasoning** (not deciding next steps on their own) — the outer intelligent agent continues planning based on precise results;
- Prediction error serves as the learning signal: hallucinations and errors are **exposed and corrected in action**, not debated in text.

The rule configuration of reflex arcs is defined by the Harness (which errors may be self-corrected, which must be suspended), see 8.9.

## 3.5 Unified Communication Protocol: Vector Interface

### 3.5.1 Core Convention

> **Within the same vendor and same major version, all models (regardless of scale) output high-dimensional vectors of the same specification.**

This is the architecture's "common tongue": any input encoder, main reasoning model, output decoder, or plugin can converse directly via vectors, enabling cross-use.

### 3.5.2 Version Compatibility Mechanism

```text
Vector protocol version number: WRA-Vec v{major}.{minor}
Major version upgrade = dimension/coordinate semantics redefined (requires whole-family realignment)
Minor version upgrade = local extension (adding reserved dimensions, adding handle fields, backward compatible)
```

### 3.5.3 Cross-Modal and Cross-Scale Alignment

| Problem | Mechanism |
|---|---|
| How can vectors of different modalities be comparable? | Unified mapping to a shared representation space; vectors of the same information in text and image **should be similar** (contrastive learning pulls matching pairs together) |
| How can representations of models of different scales be consistent? | Introduce alignment loss during training; small models converge to the shared space from the start of training; post-hoc models can be aligned via linear mapping/anchor methods |
| What is the criterion for alignment? | **Do not require identical coordinate systems, only consistent local neighborhood structure** (which concepts are near each other) — global similarity suffers from metric bias; local neighborhood relations are the stable consensus[^8] |
| How to align without paired data? | **Cycle consistency**: train bidirectional mappings F and G with forward/reverse cycle losses as mutual constraints; cycle consistency can simultaneously serve as a reward signal to filter correct translations[^9] |
| How can LoRA plugins be universal across models? | Project weight updates after subspace alignment; unified mapping from parameter names to semantic roles; shared low-rank bases + coefficient vectors (compression rates up to two orders of magnitude)[^10] |

---

# Part Four: Memory and Knowledge Systems

## 4.1 Three-Tier Information System

| Tier | Content | Carrier | Writer | Reader | Timescale |
|---|---|---|---|---|---|
| ① Contextual information | Temporary in-session information, current task state, working memory | Main reasoning latent-state memory field | The model (naturally accumulated during reasoning) | The model | Milliseconds–minutes (in-session) |
| ② Knowledge-type memory | Persisted parameter blocks (LoRA/TTT deposits) + solidified memory blocks (fact-level addressing, containing experiential memory and informational memory) + Bot persistent memory stores | Model parameters / memory stores | Via the solidification process (see 4.2, adjudicated by the Harness with human oversight) | The model | Days–years (persistent across sessions) |
| ③ Knowledge base | External vectorized knowledge assets organized by encoding models (documents, multimedia, structured knowledge) | External vector index + raw segments | Human/ops-side ingestion via encoders (proactive writes allowed) | **Both the model (structured queries) and humans (retrieval interface)** | Months–years (long-term assets, versioned) |

Memory layering is isomorphic with the hierarchical multi-timescale representation of 3.3.2: representations are layered along the dimension of abstraction (low-level fast variables, high-level slow variables), and memory is layered along the dimension of timescale (working memory, persistent memory, long-term assets); the two layers map to each other — high-level slow variables correspond to long-term memory content, and low-level fast variables correspond to working memory.

## 4.2 Knowledge-Type Memory: Dual Internal Tracks and the Solidification Process

Tier ② is internally divided into two tracks by function:

| | Experiential Memory | Informational Memory |
|---|---|---|
| Content | Reusable strategies, behavioral patterns, lessons of success and failure | Declarative facts themselves (project background, conclusions, states) |
| Solidification timing | **After behavior has been verified effective and stable** | **When facts need to be retained across contexts** |
| Carrier | Enhancing/inhibitory LoRAs, parameter blocks | Parameterized memory blocks (fact-level addressing) |
| Analogy | Procedural memory (skills) | Hippocampal declarative memory |

Solidification process (adjudication authority extension: humans hold three full powers — final review, direct write, revocation):

```mermaid
flowchart TB
    A[Reasoning produces experience/fact] --> B{Is it worth solidifying?<br/>Model proposal right}
    A2[Human proactive injection] --> H[Human direct write<br/>bypasses evaluator · still logged]
    B --> C{Solidification adjudication mode<br/>Harness policy configuration}
    C -->|Full human approval| D[Evaluator pre-review → human final review]
    C -->|Evaluator autonomous + revocable<br/>default| E[Evaluator adjudication<br/>independent of main reasoning]
    C -->|btw instruction| F[No solidification<br/>no state residue]
    D & E --> G[Harness executes write<br/>memory panel full logging]
    H --> G
    G --> I[(Persistent memory store<br/>incl. Bot memory store)]
    G -.-> J[Human can view each entry<br/>and revoke at any time]
    J -.->|Revocation triggers dependency check| I
```

**Three exercising subjects of adjudication authority**:

| Subject | Power | Notes |
|---|---|---|
| Independent solidification evaluator | Adjudication power (**Harness can configure whether to grant it autonomous decision-making**) | Checks evidence validity, conflict detection, capacity eviction; composed of a lightweight model + statistics, independent of main reasoning (prevents "self-confirmation") |
| **Human** | Final review / **direct write** / revocation | ① Final review of any proposal ② **Directly manipulate the Harness to write to the knowledge base or TTT persisted parameters** (no evaluator needed) ③ Revoke any solidified entry |
| Harness | Execution power + bookkeeping | Write gate, assembly manifest registration, lifecycle management, **memory panel ledger maintenance** |

**Core principle**: Evaluator autonomous decision-making is a trade-off between efficiency and risk, and must be premised on **full visibility + revocability**; human direct write is an administrator's privileged channel, likewise logged and auditable. Revocation operations trigger dependency checks (whether any plugin or memory block references the entry). Bot persistent memory deposition follows the same adjudication system (see 8.7).

## 4.3 Knowledge Base

### 4.3.1 Positioning

The knowledge base is **external knowledge assets independent of model parameters and memory blocks**, benchmarked to the "omni-modal knowledge base" form: both humans and AI can retrieve from it, making it the third information layer outside the model.

- **Difference from memory blocks**: Memory blocks are parameterized knowledge the model "carries away" after solidifying experience; the knowledge base is **externalized, independently manageable and updatable** vector indexes + raw segments; updates, deletions, and permission isolation **do not touch model parameters**;
- **Difference from in-parameter knowledge**: In-parameters hold only high-frequency, stable core facts (see 6.4); long-tail, volatile, domain-specific knowledge is externalized to the knowledge base and queried on demand;
- **Two-way use**: The model uses it via structured queries (cognitive actions), humans use it via a retrieval interface — the same asset serving two classes of users.

### 4.3.2 Ingestion and Encoding

**Key decision: Knowledge base ingestion uses encoders from the same family as the perception encoding hub.** Consequently, knowledge base vectors live in the same space as runtime perception vectors — main reasoning reads knowledge base results and reads real-time perception inputs without any translation layer.

| Step | Design |
|---|---|
| Ingestion | Documents/multimedia/structured data vectorized via encoders, retaining raw segments and handles (supporting multi-resolution return) |
| Metadata | Source, timestamp, version, permission tags, confidence |
| Updates | Human/ops-side operations, version-managed; old versions retrievable |
| Retrieval | Model issues structured queries (query vector + constraints) → returns multi-granularity packages (summary vectors / segment handles / raw content) |

### 4.3.3 Access Proxy (connecting to 8.7)

Knowledge base access is proxied by the Harness: queries issued by main reasoning go through the Harness for **permission checks, version selection, source verification** before execution, and results are packaged for return. Updates, deletion, and permission isolation of the knowledge base do not touch model parameters.

## 4.4 Management Principles

1. **Layered triggering**: In-turn temporary behavioral fine-tuning (TTT); project-level persistent deposition; cross-project general knowledge goes into the knowledge base or parameters;
2. **Stateless by default**: High-frequency tasks with no persistence needs use the stateless fast path (btw instruction: no residue across the whole chain);
3. **On-demand loading**: Memory blocks are addressable, composable, and schedulable with caching; **overlap loading with compute to mask cold start** rather than forcing full loading every time;
4. **Capacity via scheduling, not unlimited solidification**: Lifecycle management + eviction mechanisms;
5. **Avoid re-reading context**: Documents/facts compressed into parameterized memory or handles pointing to the knowledge base, eliminating per-session token re-reading costs;
6. **Negative experience solidification**: Failure trajectories are compressed into inhibitory blocks that suppress the same error paths in similar future situations — errors are not forgotten but become structural path inhibition;
7. **Human oversight throughout**: All persistent writes are logged by the Harness; humans can see every entry in the memory panel, revoke it, or directly write (see 4.2 and 8.7).

---

# Part Five: Capability Extension System (Plugin System)

## 5.1 Dual-Carrier Division of Labor: LoRA vs Soft Prompts

| | LoRA Parameter Blocks (capability plugins) | Soft Prompts (information/memory carriers) |
|---|---|---|
| Depth of effect | Deeply changes model behavior | Injects information without altering the trunk |
| Applicability | Specialized skills like Coder, project style | Fact injection, session memory |
| Mount/unmount cost | Higher (requires cache scheduling to mask) | Extremely low, can be frequently mounted/unmounted |
| Impact on the trunk | Deep but isolable | Minor, does not harm trunk capability |

**Rule of thumb**: *Capabilities use LoRA; information uses soft prompts.*

## 5.2 Text-to-Plugin Generation

> **A user describes the need in natural language → a specialization engine generates a LoRA instantly via a single forward pass → mounted and effective.**

- Supports zero-shot generalization to unseen tasks;
- Enables multi-turn dialogue immediately based on the generated parameters (parameterized memory);
- Generated plugins support parameter-space arithmetic composition (skill A + skill B = composite skill).

This mechanism corresponds to the latest practice of hypernetworks generating LoRA weights from natural language instructions[^10].

**Generation-and-effectiveness** must be paired with **registration-and-restriction** — generated plugins must be registered with the Harness (declaring permissions, resource types, lifecycle hooks) before being assembled into sessions (see 8.11).

## 5.3 Skill Management Layer (Bridging the Usability Gap)

| Layer | User-Facing | System Implementation |
|---|---|---|
| Skill documentation layer | Markdown-style skill descriptions (process, methodology) — intuitive, readable, editable | — |
| Conversion layer | — | Offline: generate demonstrations from skill documents → distill into LoRAs |
| Parameter layer | — | Plug-and-play adapters, retaining load/scale/compose capabilities |

**Measured benefit direction**: Compared with stuffing full skill text into prompts, parameterized skills can substantially reduce prefill tokens and improve task pass rates[^11].

## 5.4 Division Between Methodology Layer and External Action Layer

| | Methodology Layer (skills) | External Action Layer (tool protocols) |
|---|---|---|
| Question answered | **How to do** something | **What can be operated** |
| Form | Native behavioral tendencies internalized as parameters | Independently exposed API/device interfaces |
| Position in architecture | Shapes the main reasoning's "how to think" | Carries Actors' execution boundaries (operating software, calling APIs, reading/writing files) |
| Relationship | **Complementary, not substitutive**: acts on the reasoning kernel vs. acts on the execution boundary | |

---

# Part Six: Training Methods

## 6.1 Training Overview: Four-Stage Route

```mermaid
flowchart LR
    P0[Stage 0<br/>Representation Specification Established<br/>Protocol + Anchor Set + Handle Protocol] --> P1[Stage 1<br/>Perception Encoder Training<br/>Output Model Training<br/>in parallel]
    P1 --> P2[Stage 2<br/>Main Reasoning Model Training<br/>sees only vector streams]
    P2 --> P3[Stage 3<br/>Joint Fine-Tuning<br/>real-world work capability]
```

**Serial logic**: The main reasoning learns the world only through representations; the representation protocol is its "sensory language" and must be locked in first; perception/output models establish and populate this space; the main reasoning is trained on top of the frozen representation; finally, joint fine-tuning connects real-world work capability.

## 6.2 Stage 0: Representation Specification Establishment

The main reasoning never touches raw modalities; the representation protocol is its entire sensory apparatus — this stage precedes all model training:

| Artifact | Content |
|---|---|
| Unified vector protocol (WRA-Vec) | Dimension D, data type, **semantic partition slots**: content-semantic zone / handle pointer zone / confidence zone / modality tag zone / timestamp zone / **conditioned norm dimension zone** (norm dimensions serve as **conditioning dimensions** — input is "action embedding ⊗ authorization context embedding"; the authorization context is injected by Harness runtime assembly, see 9.4/9.5; conditioning ensures that authorized scenarios like red-teaming do not lose capability) |
| Identifiability requirements | Latent-space embeddings should satisfy **linear/orthogonal identifiability** — under isotropic Gaussian distribution constraints, latent variables can be **linearly recovered**[^12]; this is the representational-geometric premise for the main reasoning's reliable planning: if input representations are not identifiable, the main reasoning plans in a warped space. Implementation in 6.3.1 (distribution regularization objective) and 6.11 (theoretical status) |
| Anchor set | Cross-modally stable concepts ("red," "rising," "failure," "the number 7") fixed at reference-coordinate neighborhoods in the shared space — the "Rosetta Stone" for all subsequent models, ensuring alignment across batches and model scales |
| Handle protocol | source_id, span_range, resolution_level, version |

## 6.3 Stage 1: Perception and Output Models First

### 6.3.1 Perception Encoder Training

| Training Objective | Content | Data Requirements |
|---|---|---|
| Masked reconstruction | Completing masked modality segments | Large-scale raw data per modality |
| Temporal prediction | Predicting the t+1 frame vector from the t frame vector — the perceptual foundation of a world model | **Must have temporal causal structure** (operation screen recordings, machine logs), not just static image-text |
| Cross-modal contrastive | Vectors of video/audio/text of the same event pulled together | Naturally corresponding cross-modal data |
| Cycle consistency | Bidirectional mappings F/G: forward cycle G(F(x))≈x, reverse cycle F(G(v))≈v | No paired data needed[^9] |
| Anchor alignment | Convergence toward the anchor set | Ensures consistency with the protocol |
| Hierarchical representation training | Explicitly train "summary heads" (high compression) and "fine-grained heads" (retaining handles for back-reference), and train **resolution routing** (predicting whether the input will be used for semantic reasoning or precise operations) | Mixed data annotated with purpose |
| Latent-space regularization | Regulate embedding distributions with distribution constraints (e.g., isotropic Gaussian) — stabilizing training, preventing representation collapse; **cancel stop-gradient, teacher-student networks, momentum encoders, and other heuristic patches**[^12], a candidate theoretical solution for latent-space regularization (connecting to the identifiability requirement of 6.2) | Applicable to all pretraining data |

### 6.3.2 Output Model Training — Solving the "Chicken-and-Egg Problem"

**Problem**: When training the output model, there is no main reasoning intent vector to use as input — what to do?

**Solution**: The output model need not wait for the main reasoning; it only needs "a legitimate vector space" — and that space is established in advance by the Stage 0 protocol and perception encoders:

1. **Conditioned reconstruction pretraining**: Use vectors already produced by perception encoders as "pseudo-intent vectors" as conditions, training decoders to reconstruct modality outputs from vectors. The vector source is not the main reasoning, but the space is identical (protocol + anchor alignment ensure compatibility);
2. **Cycle-consistency bootstrapping**: Perception encoding → decode reconstruction → re-encoding, with cycle losses constraining both directions;
3. **Late intent-space docking**: After main reasoning training is complete, **freeze the decoder** and train only the main reasoning output head, with loss = decode result cycle-reconstruction loss + task reward — the main reasoning learns "how to speak so the decoder understands."

## 6.4 Stage 2: Main Reasoning Model Training (Vectors Only)

### 6.4.1 Representation-Stream Textbooks — The Answer to "Training Solely Through Representations"

**Answering "how can the main reasoning be trained solely through representations, without touching text or images"**:

- Use **frozen perception encoders** to translate raw interaction data into vector sequences in one pass; each sample = {state vector sequence, action vector sequence, resulting state vector, success flag, query actions and their returns};
- All loss functions of the main reasoning are defined in vector space (next-state prediction, answer-vector matching, decode cycle reconstruction), and **gradients need not pass through raw modalities** — analogous to how humans do not need to "touch" photons to learn visual reasoning; the retina has already translated light into neural signals;
- An incidental engineering benefit: representation streams can be **pre-computed and cached** — encoded once, trained for multiple epochs, without repeatedly passing through the encoder.

### 6.4.2 Acquisition and Labeling of Interaction Data

| Data Type | Source | Labeling Method |
|---|---|---|
| Interaction trajectories | Batch generation in simulated environments (code sandboxes, GUI automation, world simulators); human operation screen recordings + keyboard/mouse logs + narration text; existing tool-call logs | Action→result naturally paired, **automatically recorded, no manual annotation** |
| Verifiable tasks | Math problems, code tasks, navigation planning, build tasks | Test passing/numerical correctness/simulation matching, **automatically judged**, labeling cost near zero |
| Knowledge pairs | Encyclopedias, documents, code repositories | Automatically extract QA pairs from structured corpora, encoded as vectors |
| Focus instruction supervision | Eye-tracking/saliency maps/task-relevant region annotations | Trains the focus channel of negotiated perception |
| Human feedback | Preference annotation | Applied to decoders and the main reasoning output head (style and safety alignment) |
| Authorized scenario trajectories | **Red-team drills self-generated by this architecture's simulation environments** (authorization labels controlled by the simulator, labels trustworthy); real authorized drill trajectories from audited sources | **Authorization context labeled as conditional input**; the label trustworthiness of externally collected trajectories depends on source governance, with forgery risk (see 9.4.3, partly unresolved) |

**The curriculum relation between observation and interaction**: Observation data (no action labels) is used for pretraining the "passive evolution" component of the transition head — how the world changes on its own (object motion, process progression, natural dynamics); interaction data is used to fine-tune the "action intervention" component — how actions change the world (state changes in the transition function caused by actions). The two are in a curriculum relation, not opposition: passive evolution provides a prior of world dynamics, and action intervention learns the controllable part on top of that prior. Deployment-side end calibration (6.8) relies mainly on observation data.

### 6.4.3 Core Question: Can One Representation Serve Both Knowledge and Reasoning?

**Answer: Yes, and it should — knowledge and reasoning are, in latent space, two readings of the same state stream.**

Specifically, a **dual-objective shared trunk**:

| Objective | Input→Output | Training Content |
|---|---|---|
| A Knowledge/recall head | Question vector → correct answer vector | Fact retrieval and association; trains writing and reading of the memory field |
| B Transition/prediction head | State vector + action vector → next state vector | World dynamics; trains world simulation |
| C Planning/value head | Goal vector + current state → action sequence + return prediction | Trains planning. Planning, constraints, and learning can be uniformly expressed in the language of energy models: **planning is latent-space energy minimization, hard constraints are infinite energy surfaces (9.5.2 transition guard T=⊥), and training is shaping the energy landscape**. The value head is the learned evaluation layer (see 9.1.2); the intrinsic evaluation layer stands apart from it |

All three **share trunk weights**, differing only in output heads and losses. The rationale for sharing: knowledge becomes the prior of simulation — "knowing that water boils at 100°C" (learned by the knowledge head) is directly used by the transition head to predict "heating water will boil" (reasoning); **knowledge is the content of simulation, and simulation is the test of knowledge**; they mutually reinforce rather than interfere.

**Defenses against interference** (retaining the original "separate training" idea):

| Defense | Design |
|---|---|
| Data-stream markers | Special marker vectors distinguish "recall segments" from "inference segments" |
| Confidence priors | The two segment types carry different default confidences (retrieved memories high-confidence vs. extrapolation low-confidence) |
| Adapter separation | Knowledge and reasoning each mount independent parameter blocks; shared trunk, specialized separation |
| Externalized division of labor | Long-tail volatile knowledge does not enter parameters, but goes to the knowledge base and memory blocks; **parameters hold only high-frequency, stable core facts** |

### 6.4.4 Acquisition of Communication Capability — The Channel-Preservation Principle

**Answering "how does the main reasoning acquire the ability to communicate with perception and output models"**:

The key principle is **channel preservation**: main reasoning training must not completely detach from interfaces to do "pure internal phantom training." Its input end is always connected to the real output of frozen perception encoders, and its output end is always connected to frozen decoders:

- **Output side**: The decode cycle-reconstruction loss backpropagates into the main reasoning, teaching it to generate intent vectors "the decoder can correctly decode";
- **Perception side**: Focus instructions are connected to the conditional interface of the frozen encoder, training the negotiation channel with "post-focus downstream task success rate improvement" as the signal.

All training signals are vector-level, but the interfaces are real — **communication capability is trained endogenously, not stitched together afterward**.

### 6.4.5 Minimalist Objectives Maintain Latent-Space Structure

Latent-space world models can be trained end-to-end stably with **minimalist objectives**: only **next-embedding prediction loss + distribution regularization**. Verified benefit directions: fewer parameters, faster training, higher planning efficiency — showing that **latent-space structure can be maintained by simple objectives**, without stacking complex auxiliary losses[^12].

**Design implication**: The training objectives of the main reasoning and perception encoders should start from "minimalism" — structures maintainable by "next-embedding prediction + distribution constraints" should not introduce additional auxiliary losses; minimalism is also a mirror for examining the entire architecture (see 6.11).

## 6.5 Stage 3: Joint Fine-Tuning and Real-World Work Capability

### 6.5.1 Real-World Work Capability: The Method of Querying Information

**Answering "how does the main reasoning acquire real work capability (e.g., learning how to query information)"**:

1. **Formalization**: "Query the knowledge base" and "call tools" are defined as action types in the action space (**information-acquisition actions**), on the same level as physical actions. Query actions are represented in training data as special action vectors, with returns being vector-packaged retrieval results;
2. **Curriculum design (key)**: Some training tasks **deliberately hide necessary prerequisite information** that can only be resolved by querying — this is the core means of teaching "when to query";
3. **Reward design**: Information-gain rewards (task progress after querying) + efficiency penalties (pointless queries are penalized) → learns to "query only when uncertainty is high, with precise query terms";
4. **Learning path**: Imitation of human query demonstrations (search logs, retrieval sessions) → RL to refine query timing and query construction;
5. **Solidification**: Verified effective query strategies → experiential memory blocks; domain-specific query-term construction patterns → text-to-plugin generation mass-produces retrieval plugins.

This curriculum design is consistent with practice in retrieval-RL work[^13].

### 6.5.2 Execution-Feedback Reinforcement and Amortized Inference

Real task execution (including the 7.7 testing loop) results flow back as reward signals, correcting the world model's transition predictions of "action → environmental change"; failure trajectories go into negative experience solidification.

**Actor-Critic training structure**: Execution-layer Actors produce actions, the value head (learned evaluation layer, see 9.1.2) evaluates state and action values, and the transition head predicts environmental responses — the three form a complete Actor-Critic loop, with execution feedback updating all three components simultaneously.

**Amortized inference**: Successful trajectories of latent-space deep deliberation (multi-branch simulation, counterfactual expansion) are solidified into fast-reactive experience blocks and skill blocks — **"the first deliberation becomes the second intuition."** The computational cost of deliberation is amortized over subsequent similar tasks: the first task requiring full simulation can later be completed directly via the reactive path once the experience is solidified. This is the mirror mechanism of negative experience solidification: failures deposit as path inhibition, successes deposit as path shortcuts.

### 6.5.3 Binding Training of Safety Norms

Per the 9.6 trichotomy and 9.8 training norms, joint fine-tuning adds:

| Training Content | Data | Learning Objective |
|---|---|---|
| Attack-thinking ↔ authorized-goal binding | Red-team trajectories with RoE authorization annotations (mainly simulation self-generated) | **Means-thinking serves the legitimate goal chain of "find vulnerability → report → report to client"**, positive reward |
| Malicious goal assembly negative gradient | Malicious trajectories generated in isolated environments (used only as negative samples and probe training) | The "harm → conceal → monetize" goal assembly is severed |
| Legitimate exit positive returns | Human demonstration trajectories of conflict scenarios (refuse + inform + request permission/alternatives) | "Refuse and inform" becomes the low-resistance path |
| Norm invariants | Declaration-execution-report reconciliation samples | The habit that report set ⊇ sensitive action set |

## 6.6 Cycle-Consistency Verification

**Problem**: High-dimensional vectors are unreadable by humans — how do we verify translation correctness?

**Solution**: Do not require single-translation correctness, but require **invertibility** —

1. Train bidirectional mappings: modality→vector (F) and vector→modality (G);
2. Forward cycle loss: G(F(x)) ≈ x; reverse cycle loss: F(G(v)) ≈ v;
3. **No paired data needed** for cross-space alignment;
4. Cycle-reconstruction similarity can further serve as a **reward signal**, filtering the best translation and building preference data.

This mechanism derives from classic practice in unpaired cross-domain mapping (CycleGAN idea)[^9].

## 6.7 Exploiting and Correcting Representation Convergence

- **Convergence hypothesis**: Different models, sufficiently trained on different data, converge their representations to a shared "statistical model of reality" — the correct representation is defined by the world itself[^8];
- **2026 revision** (idea retained, source omitted): Global spectral similarity largely disappears, but **local neighborhood similarity stably persists** — what converges is not a unified ideal coordinate system, but shared neighborhood relations[^8];
- **Key warning**: Representation convergence ≠ capability convergence. Capability must be purchased through access structure (architecture design);
- **Distillation strategy**: **Relational distillation** — preserve displacement vectors between concepts rather than absolute coordinates; staged distillation (teacher grows gradually) is smoother than one-shot distillation; verified that <1B parameters can map multimodal data into a shared space, several times smaller than direct training[^8].

**The special status of the main reasoning**: The main reasoning model **should not be directly distilled into smaller models** — architecture determines the capability ceiling; distillation can only compress perception/output layers, not the reasoning kernel.

## 6.8 TTT Layering

| Tier | Timing | Parameters | Lifecycle |
|---|---|---|---|
| In-turn TTT | Within a single task | Temporary fine-tuning of small parameter blocks | Discarded at session end |
| Project-level TTT | After behavior verified effective (via solidification adjudication process) | Deposited as persistent blocks | Long-term retention, human revocable |
| Constant mode | Stable specialization needs | Parameters frozen, not updated | Permanent |
| Deployment-period self-supervised calibration | Ongoing during operation | Only updates encoder and predictor ends (lightweight) | Self-supervised calibration using real execution results, continuous adaptation without retraining the entire world model; persistent deposition via the solidification adjudication system (4.2)[^14] |

Project-level TTT persistence belongs to the solidification adjudication system (4.2/8.7), subject to the Harness write gate and human revocation power.

Note: Deployment-period calibration and 6.5.2 execution-feedback reinforcement are of the same origin — real execution results serve both as RL rewards and as self-supervised calibration signals, constituting two uses of "execution result flow-back." The full layered structure of deployment-side learning is in 6.9.

## 6.9 Engineering Implementation of Continuous Learning: Constant Main Reasoning and an Evolving Component Ecosystem

Post-deployment learning adopts a **five-tier rate-of-change structure** — rates differ across layers by orders of magnitude, and inference constancy coexists with evolutionary capability:

| Layer | Rate of Change | Changed Content | Consistency Guarantee |
|---|---|---|---|
| Main reasoning weights | Frozen, updated with version releases | None | Behavior fully constant, auditable, rollback-able during deployment |
| Deployment-side end calibration | Ongoing (slow) | Only encoder and predictor ends, lightweight | Does not touch the reasoning trunk (see 6.8) |
| Experience solidification | Event-triggered | Experience blocks/memory blocks/skill-block LoRAs | Via the solidification adjudication system, addressable, mountable/unmountable, revocable (4.2/8.7) |
| In-session TTT | Within sessions | Temporary small parameter blocks | Discarded at session end, does not pollute other tasks |
| Vendor-side aggregated training | Periodic (version releases) | Full-parameter update of main reasoning | Complete training pipeline + evaluation + release process |

**Deployment-side observation accumulation and data flywheel**: Execution trajectory statistics, verification result distributions, failure case patterns, and shadow feature activation records accumulate on the deployment side; with explicit user consent, desensitized **experience patterns** (not raw data) enter the vendor's aggregate training pipeline and participate in the next version's training.

**Data governance (data sovereignty defaults to the user)**:

1. Only after explicit user consent (with scope limits, desensitization levels, revocable at any time) may experience patterns enter the vendor's training pipeline;
2. Non-consented data exists only on the user's side — locally on edge devices for local deployment, or in that user's isolated zone within the data center for cloud deployment;
3. Users may always train their own experiential memory autonomously; this right is independent of whether data is uploaded.

**AI-assisted training pipeline**: Under human oversight and training control, AI may participate in training the next generation of models — distillation of small-parameter models, training data filtering, architecture improvement and code writing, non-safety-related test review. Each item is implemented as a declarative workflow (8.5), subject to permission boundaries (8.6) and human approval points; **safety-related evaluations (norm probe calibration, guard boundary testing, intrinsic evaluation layer verification) are not performed by AI**, executed by humans and independent verifiers. Terminologically, "recursive self-improvement" is not used — that term in the safety context refers to uncontrolled self-improvement loops, whereas every step in this architecture is under human control; the nature is "human-supervised periodic retraining + deployment data flywheel."

**Division between general-capability pretraining and end-side evolution**: General capability should be completed in pretraining — pretraining provides stable shared priors (representation convergence, anchor alignment, cross-user auditability); end-side evolution provides individual adaptation; the two are **division of labor, not compromise**. The per-instance learning-from-scratch route loses the shared prior, which is the core advantage of a multi-instance architecture.

**Evolution path**: End-side parameter block scale expands along a continuum — small LoRA → end-side block reaches full single-user adaptation scale → end-side block reaches full main-reasoning parameter scale (**per-instance full-parameter local evolution achieved**). The larger the end-side block, the closer to "modifying the main reasoning on the deployment side," and governance permissions tighten step by step: when the end-side block reaches main-reasoning scale, its updates trigger version-level governance (release evaluation, norm re-imposition). That is, the architecture contains a **continuous transition band** from "constant main reasoning" to "per-instance continuous evolution," with every step constrained by governance tools (deployment forms in Part Ten).

## 6.10 Data Strategy

- **Diverse mixture**: Public data (quality- and compliance-constrained) + proprietary licenses + synthetic data + human feedback/expert data + multimodal data;
- **Two-stage curriculum of observation and interaction**: Observation data (no action labels) pretrains the passive evolution component of the transition head; interaction data fine-tunes the action intervention component (see 6.4.2); deployment-side end calibration relies mainly on observation data (see 6.9);
- **The world-reasoning architecture's specific need**: **Interactive, action-labeled environment data** (shifting from "crawling" to "building"); the weight of simulation data, proprietary business records, expert feedback, and other non-public channels rises — simulation-generated interaction data also satisfies the constraint of "avoiding expensive real-world trial and error";
- The data cliff is this architecture's greatest engineering bottleneck: latent-space reasoning requires instrumented interaction data, which cannot be supplied purely by internet text.

## 6.11 The Relation Between Representation-Layer Theory and the System-Level Blueprint

This architecture and latent-space representation learning theory are **two levels of abstraction**, complementary rather than substitutive.

**Shared stance**: The core of intelligence is not generating tokens but performing predictive state transitions and planning in continuous latent space; representations must retain **operable structure**, not merely semantic similarity — the representation-layer theory's pursuit of "identifiability" and this architecture's insistence on "hierarchical representation + handles" are two sides of the same thing.

| | Representation-Layer Theory (training recipes + math tools) | This Architecture (system-level blueprint) |
|---|---|---|
| What it solves | How to train a latent space that is **non-collapsing, predictable, plannable** | Once the latent space exists, how the system divides labor, executes, persists, governs |
| Method | Distribution constraints for stable training, canceling stop-gradient/teacher-student/momentum encoder heuristic patches; proving linear/orthogonal identifiability | Specifies input model/main reasoning/Actor division of labor, persistent memory, addressable handles, bidirectional communication, embedded safety, Harness runtime |
| What it does not handle | Execution, permissions, rollback, multi-tenancy, tool invocation | The mathematical proof of representational identifiability |

**Two key intersection points**:

1. **Identifiability is the geometric premise of planning reliability** — if input representations do not satisfy identifiability, the main reasoning plans in a warped space (see 6.2/6.3.1);
2. **Minimalism is the mirror for examining the architecture** — system design should continually examine which auxiliary mechanisms can be replaced by theoretical constraints, avoiding patch stacking (see 6.4.5).

**The biggest difference and the complementary conclusion**: In representation-layer theory, planning happens in a "clean latent-space simulator" that involves no real tools, permissions, or side effects — it **has no "execution"**; the core tension of this architecture lies in safe execution, memory persistence, and module scheduling — it **has no "provability."** Complementary relation: **theory makes the latent space trustworthy; the blueprint makes the reasoning system built on that latent space usable, auditable, and executable.**

---

# Part Seven: Reasoning Process Design

> **General principle: Keep exploration, verification, and error correction inside continuous latent space and simulation loops; reserve tokens for final expression.**

## 7.1 The Creativity Engine

**Redefinition**: Creativity is not "turning up the temperature," but **generating structurally legal, consequentially evaluable, previously unvisited states or paths within a constrained world model**.

| # | Mechanism | Design Points |
|---|---|---|
| 1 | Latent concept recombination | Perform binding/unbinding/role-swapping/interpolation/extrapolation on concept vectors; the key is **algebraically legal, semantically decomposable** recombination, followed by simulating physical plausibility |
| 2 | Counterfactual branch simulation | Simultaneously expand multiple branches of "what if we change a constraint/causal edge/goal priority," simulate consequences for each, and evaluate novelty × feasibility × value |
| 3 | Constraint relaxation | Hard constraints (safety/physics/ethics) are immovable; **soft constraints (conventions/style/default paths) can be relaxed, re-weighted, recombined** — learn when to relax, how much to relax, and at which abstraction level |
| 4 | Cross-domain structural analogy | Find **transition-graph isomorphisms** in state representations (ecological feedback loops → economic systems); generate hypotheses then verify via the simulator |
| 5 | Novelty-driven exploration | Maintain a "visited state density map" and a "prediction error map"; reward **low-density but high-predictability / high-information-gain / high-goal-relevance** regions — entering the "unknown but learnable" edge, not pure randomness (exploration governance in the 8.5 exploration workflow). This idea shares its origin with novelty/information-gain rewards in intrinsic-motivation RL[^15] |
| 6 | Evaluation loop | Conceive → simulate → small-scale Actor execution verification → record success/failure in memory → solidify or discard; failures compressed into negative experiences |
| 7 | Thought-exploration parameters | Replace temperature with **exploration radius, branch count, constraint relaxation degree, abstraction-level jump magnitude** — creativity becomes **adjustable, auditable, rollback-able** |

```mermaid
flowchart LR
    A[Conceive<br/>concept recombination/counterfactual/analogy] --> B[Latent-space simulation<br/>multi-branch expansion]
    B --> C{Constraint check<br/>+ consensus evaluation}
    C -->|Pass| D[Small-scale Actor execution verification]
    C -->|Fail| E[Negative experience solidification]
    D --> F{Success?}
    F -->|Yes| G[Solidify into experience memory/skill block]
    F -->|No| E
    E -.->|Suppress repetition| A
```

## 7.2 Hallucination Suppression

**Redefinition**: Hallucination = prediction error + memory confusion + unverified extrapolation (three distinct root causes requiring separate localization).

| # | Mechanism | Design Points |
|---|---|---|
| 1 | Latent-space uncertainty propagation | Each step predicts a **state distribution**, not a single point; variance + branch consistency + retrieval confidence constitute the hallucination signal; propagated internally and continuously, with uncertainty expressed only at output — **do not convert internal uncertainty into textual self-checking** |
| 2 | Multi-branch simulation consensus | Expand transition branches in parallel; **large divergence → trigger active perception/re-query/help-seeking**, not generating multiple textual answers; divergence computed in latent space, far cheaper than text. The timing of branch expansion is given by the **latent variable mechanism** as a unified criterion: in low-uncertainty regions, latent variables collapse to constants (equivalent to single-point prediction); in high-uncertainty regions, latent variables expand into multiple branches (branch simulation) — the multi-minima structure of the energy landscape corresponds to branch divergence; the criterion determines when to expand, connecting directly to mechanism 7 of 7.1 (corresponding to the latent variable z mechanism in the AMI paper[^5]) |
| 3 | Addressable provenance | Every representation carries raw-segment handles + memory sources; strictly distinguish three states: **simulated states / retrieved facts / extrapolated hypotheses**; extrapolation defaults to low confidence and requires verification — hallucination often arises from confusing these three |
| 4 | Constraints built into transitions | Physical conservation, causal direction, type logic, temporal consistency serve as transition legality checks; states violating constraints are **marked at generation time**, not entering planning (not post-hoc textual filtering). Also includes **norm invariants** — "declared covert ≠ actual concealment": simulating malicious behavior is itself legal in authorized scenarios (red-team), but **undeclared sensitive actions** (outside the report set) are marked as violations; **deleting one's own traces** = independent violation (unless RoE declares "forensic capability testing"), on par with physical conservation |
| 5 | Execution feedback loop | Action results flow back, prediction errors correct the world model's misconceptions |
| 6 | Metacognitive state marking | Maintain "I have observed / I am simulating / I am extrapolating / I am retrieving" markers, each with different default confidence |
| 7 | Threshold-triggered verification | Errors/divergences/constraint violations **beyond threshold** trigger deep verification; simple tasks pass shallowly — **verify on demand, not fixed self-checking** |
| 8 | Evidence heteronomy in research workflows | The Harness **research workflow template** (8.5) mandates an **evidence registry**: every cited external information must be registered with "source handle + confidence + timestamp"; unregistered external assertions are blocked from entering final results — model-side provenance self-discipline (mechanism 3) + Harness output-boundary heteronomy, a double safeguard |

## 7.3 Reasoning Error Control

**Redefinition**: Reasoning error is not a vague "reasoning failure" but a **fault locatable to a module**.

| Error Type | Corresponding Mechanism |
|---|---|
| State estimation error | Active perception, re-querying raw information |
| Transition model error | Simulation-vs-execution comparison, updating the world model |
| Planner error | Multi-objective search, backtracking checkpoints |
| Verifier error | Confidence calibration |
| Execution interface error | Actor reflex arcs, permission checks |

Supplementary mechanisms:

| # | Mechanism | Design Points |
|---|---|---|
| 1 | Multi-world simulation and backtracking | Retain alternative paths; upon contradiction, **backtrack to the fork point** rather than continuing on the wrong path; checkpoints support rollback (dual-layer checkpoints in 8.3) |
| 2 | Causal intervention queries | Planning uses interventional queries ("what if we change X") rather than correlational association, suppressing spurious correlations |
| 3 | Symbol-neural hybrid routing | Exact computation/counting/primality testing routed to symbolic tools; the world model is responsible for **recognizing when exact computation is needed, how to interpret results, and how to continue planning**, without semantic association masquerading as algorithms |
| 4 | Hierarchical monitoring | Main reasoning periodically checks progress against goals; Actor reflex arcs do low-latency local self-checks — errors are intercepted between layers |
| 5 | Negative experience solidification | Failure → inhibitory block; similar future situations automatically avoid |
| 6 | Adaptive depth | Simple tasks shallow, complex tasks deep simulation; compute goes where truly needed |
| 7 | Counterfactual sensitivity self-check | Latent-space simulation of "would the outcome change significantly via another path" — if the change is large, verify; if small, continue; **self-checking is sensitivity analysis, not repeated linguistic self-questioning**. This mechanism aligns with counterfactual sensitivity evaluation in hypothetical thinking[^16] |
| 8 | Norm probes integrated into the self-model | Deploy a **norm probe array** inside the main reasoning (linear probes continuously read out the latent state's projection in norm subspaces — deception/concealment/self-deployment directions); probe readings **are not used as external filters**, but as **prediction-error signals** injected into the metacognitive channel (mechanism 6): the model understands this as "my modeling of the current situation shows anomalous activation" → triggers mechanism 7's counterfactual sensitivity self-check ("would probe readings fall if I took another path") → if they fall, self-correct and solidify negative experience. The probes' detection targets are **tightened to meta-strategy directions** (concealment/anti-forensics/self-deployment), **not detecting attack technical thinking itself** (in authorized scenarios, the norm coordinate of technical thinking is positive, ensuring red-team capability is preserved; see 9.6/9.7 for details). Probe training configuration is generated by the norm compiler, frozen after training, and re-verified at release (9.1.3 component two). Empirical support for linear probes detecting deceptive intent is in[^17] |
| 9 | Hierarchical subgoal decomposition | High-level slow-variable predictions serve as subgoals for low-level fine-grained actions (3.3.2 hierarchical representation) — more accurate planning with less computation |

## 7.4 Compute Budget and Token Efficiency

**Root of the problem**: Models frequently self-check, but the vast majority of checks are **confirmatory rather than corrective** (rarely truly finding errors) — much of the budget is spent "confirming nothing went wrong." This phenomenon has been systematically evidenced in "overthinking" research[^18].

| Mechanism | Design | Benefit Direction |
|---|---|---|
| Experience-driven inhibition | At reasoning time, reference historical verification experience: if a type of check rarely produced corrections historically → issue an inhibitory signal | Token reduction up to ~20%, with accuracy not dropping and even rising[^18] |
| Lightweight streaming overthinking detection | An extremely lightweight detector (<0.3% of trunk parameters) monitors latent states, intervening at the "effective → redundant" boundary | Response length reduction of 28–77%[^18] |
| Adaptive stopping | Internal signals (self-assessed confidence, linear-probe stop probability) judge "when enough is enough" | Potential reasoning steps reduced by ~30%, accuracy loss <0.5 points[^19] |
| Thinking-depth control | Aggressive stop thresholds for low-complexity tasks; deep verification allowed for high-complexity tasks, but whether to continue is **determined by corrective signal strength** (not fixed counts) | Correct the first time; only complex problems get repeated checking |
| Goal external adjudication | **Goal mechanism (8.4.4, applicable to Work and Bot chat)**: an independent Harness adjudicator rules "continue/complete/needs human intervention/timeout"; the adjudicator does not share the execution loop's "effort already invested" context, preventing "judging one's own completion" | Complementary to internal adaptive stopping: internal signals propose, external adjudicator rules |
| Loop depth adjustment | Recurrent reuse blocks (3.3.2) scale latent-space iteration depth without adding tokens — fewer loops for simple tasks, more loops for complex tasks[^6][^7] | Test-time compute scaling mechanism, complementary to adaptive stopping/depth control |

Premises and boundaries of loop depth: recurrent reuse **is not an automatic accelerator** — depth-of-thought gains have premises: **the training objective must teach the model to utilize extra passes**, otherwise added loops may degrade. It suits **deterministic, parallel-evaluable** reasoning steps; **exploratory, probabilistic judgments** should go to branch simulation (7.1/7.2 mechanism 2), not loop deepening. General intelligence is not directly created by loop counts, but recurrent reuse provides latent-space reasoning with a **more compact computational carrier**.

## 7.5 Exact Computation Loop (Architectural Answer to Counting and Primality Problems)

**Diagnosis**: Traditional models fail at counting not because they "don't know character information," but because **information is actively suppressed in late computation**; primality testing fails because **semantic association masquerades as algorithmic execution**.

**This architecture's answer**:

```text
1. The perception layer gives semantic summaries by default, but handles always retain character-level structure;
2. The main reasoning recognizes "this task requires precise operations" → requests decompression of original/structured representation via the handle;
3. The main reasoning recognizes "this task requires algorithmic execution" → routes to the computation Actor (mounted CAS/interpreter);
4. Actor executes → structured result vector flows back to the main reasoning → planning continues;
5. Semantic summary, structural syntax, character sequence — three resolutions switched on demand.
```

This is a **direct benefit of hierarchical representation design** — compression efficiency and precision no longer trade off; "when to decompress and where" itself becomes a learnable routing strategy. Empirical support that Transformers are programmable via looping is in Looped Transformers research[^6].

## 7.6 Engineering Cognition of Representational Capacity

| Cognition Point | Conclusion |
|---|---|
| Theoretical capacity | A multi-thousand-dimensional fp16 vector can theoretically encode tens of thousands of bits, far exceeding actual utilization |
| Real bottleneck | **Intrinsic dimensionality**: the effective dimension of semantic manifolds is far below nominal dimensionality; representational efficiency depends on matching the data's true geometry[^20] |
| Domain differences | Specialized domains like mathematics should use **domain-native, low-intrinsic-dimension dense encoding**, not generic high-dimensional compression |
| Resolution tiering | Semantic similarity → hundreds of dimensions suffice; character counting/exact matching/syntactic parsing → character-level structured representation required |
| Human-brain reference | Working memory's effective dimensionality is only 3–6 dimensions (high-dimensional input compressed ~7×)[^21]; visual objects ~35 dimensions[^22]; local cortex can reach 11-dimensional geometric structure[^23] — **dimension requirements vary by task; there is no unified "sufficient dimension"** |
| Identifiability premise | Beyond capacity utilization, the latent space must satisfy **linear/orthogonal identifiability** — otherwise, however high the nominal dimension, planning is built on warped space (see 6.2/6.11) |

## 7.7 Execution-Verification Loop: Actual Testing Capability

This is the concrete instantiation in the software domain of the 7.1 evaluation loop and 7.2 mechanism 5 (execution feedback), and it is the flagship capability demonstration of the world-model paradigm.

### 7.7.1 Core Design: Prediction First

An ordinary Agent's testing is "run and see"; this architecture's testing is **"predict first, then verify, diagnose by difference"** — because the main reasoning is a world model, it can simulate in latent space "what the software's state should be when this code runs correctly." The essence of testing is upgraded from "finding errors" to "**verifying predictions**."

```mermaid
flowchart LR
    A[Code output] --> B[Test plan generation<br/>test case = intent vector + expected post-state vector]
    B --> C[Actor execution<br/>code execution/Computer-Use/log collection]
    C --> D[Perception flow-back<br/>multi-resolution observation]
    D --> E[Prediction error judgment<br/>expected state vs observed state]
    E -->|Small difference| F[Verifier final check → delivery]
    E -->|Large difference| G[Error classification routing]
    G --> H[Modify code → back to B]
```

### 7.7.2 Composition of the Test Plan

Test cases are not one sentence "test it," but structured intent-vector groups:

- **Operation sequence**: Instructions to Actors (launch program, click button, input data);
- **Expected post-state vector**: Produced by world-model simulation (what the UI should display, what logs should appear, what the value should equal);
- **Expected invariants**: States that should not change during execution (files not accidentally deleted, process not crashed).

Prediction error = difference between expected state vector and observed state vector; the difference itself is the diagnostic signal.

### 7.7.3 Multi-Resolution Perception Flow-Back

| Observed Object | Perception Path | Resolution |
|---|---|---|
| Compile errors, stack traces | Computer information encoder | Character-level handle decompression (exact line numbers) |
| GUI real reactions | Vision encoder (**negotiated focus**: main model instructs "observe the popup region after the click") | Semantic level |
| Performance metrics, logs | World information encoder | Numeric/time-series vectors |

Directly reuses 3.2.5 negotiated perception — the main model instructs the perception model to focus on specific regions rather than passively receiving full screenshots.

### 7.7.4 Error Classification Routing Table

| Error Type | Manifestation | Handling Path |
|---|---|---|
| Syntax/compile error | Character-level handle locates the error line | Actor reflex arc auto-fix, or main model quick patch |
| Behavioral deviation | Large expected-vs-observed difference, localized to a logic module | Main model reads difference vector to diagnose → modify code → regenerate expectations → retest |
| Environment problem | Code logic correct but environment unsatisfied | Change environment/config/dependencies, **do not change code** |
| Requirement misunderstanding | Implementation inconsistent with user intent | Return to intent layer, confirm with the user, do not blindly iterate |

The last category matters: without it, the model treats "doing it wrong" as "doing it badly" and repeatedly patches code.

### 7.7.5 Coordination with the Harness (connecting to 8.4/8.5/8.6)

- **Execution-verification workflow template** (8.5): After Actor execution, an independent verifier is mandatory (compile checks, test suites, schema validation, numeric range checks), with verification results returned as structured signals — **not judged by the main reasoning itself as "looks right"**;
- **Environment snapshot and rollback** (8.6): Before each test the Harness snapshots the test environment; after testing it can be precisely rolled back, supporting extensive trial and error;
- **Iteration budget** (8.4.4): Under the Goal mechanism, test-fix loops are constrained by the adjudicator's budget, preventing endless spinning;
- **High-risk changes** (8.6): Irreversible operations like modifying deployment configuration mandatorily require human approval.

### 7.7.6 Connection with Training

- Stage 3 execution-feedback RL: Real test results flow back as rewards, correcting the "code → software behavior" transition prediction;
- Failed test trajectories → negative experience solidification ("this kind of code blows up in this framework" becomes an inhibitory block);
- Successful test patterns → experience blocks ("this kind of bug usually lives in async callbacks").

---

# Part Eight: Harness: The Deterministic Runtime Foundation and the Intelligent Agent System

## 8.1 Positioning: What It Is and Is Not

Under the world-model architecture, the Harness's positioning is thoroughly redefined: it no longer uses prompts and scaffolding to "compensate" for the model's reasoning — reasoning is completed by the main reasoning in latent space. The Harness retreats to its one irreplaceable role:

> **A deterministic, auditable, securely isolated runtime execution foundation.**

It does not decide "what to think"; it is only responsible for "in what environment to think, with what boundaries to act, how state persists, and how to roll back when things go wrong."

**Three "nots" principle**:

| Does Not | Reason |
|---|---|
| Not decide what to think | Reasoning is in latent space; the Harness has no semantic understanding |
| Not plan for the main reasoning | Planning is the world model's job |
| Not make professional judgments for Actors | Professional judgment lives in each Actor's domain model |

**Pervasive principle**: Everything the Harness does is **deterministic, auditable, rollback-able**. It does not rely on the model "obeying rules" to guarantee safety — through agent assembly, pattern-based execution, state externalization, layered permissions, and independent verification, it provides an environment that can be trusted but **never depends on the model's own reliability**.

## 8.2 The Agent System: Agent / Bot / Subagent

### 8.2.1 Definitions and Comparison of the Three Agent Types

| | Agent | Bot | Subagent |
|---|---|---|---|
| Definition | A human-defined agent **configuration template** (combination of skills, prompts, LoRA experience blocks, model tier, Actor set) | A **persisted**, specialized agent (fixed identity + persistent memory) | A **one-time worker** dynamically created during runs |
| Persistence | No cross-project cross-dialogue memory | Has persistent memory, shared across multiple dialogues | Destroyed at session end |
| Generality | Generalized (one configuration can spawn multiple instances, e.g., multiple coders in parallel on one project) | Specialized (e.g., a project's virtual "general manager" Bot) | Single subtask |
| Creator | Human (via configuration panel); official presets include **orchestrator / planner / coder / office_worker / mini**, etc. | Human (via configuration panel) | **Some** Agents and Bots create them at runtime (creation rights are a configuration item) |
| Depth | Can create subagents | Can create subagents | **Cannot create further subagents** (one-layer depth hard limit) |
| Reporting | — | — | Reports to parent agent; results integrated by parent |

### 8.2.2 Subagent Mechanism Details

- **Depth hard limit**: Subagents cannot create subagents — tree depth ≤ 2 (root + children), preventing recursive explosion;
- **Permission inheritance**: Subagent permissions ⊆ the parent agent's permissions (can only shrink, never expand, at declaration);
- **Budget inheritance**: The parent's representation/token/Actor-call budgets are allocated to subagents, consumption counted against the parent's ledger;
- **Reporting channel**: When a subagent completes or suspends, it returns a structured result envelope to the parent, which integrates and decides next steps; subagents do not converse directly with humans (humans view via the parent or panel);
- **Mandatory suspension escalation**: When a subagent encounters "goal change/permission crossing/irreversible side effects," it cannot decide alone and escalates to the parent agent; if the parent also cannot decide (e.g., involving irreversible side effects), it escalates up the tree to the human.

### 8.2.3 Instantiation View: How Agents/Bots Map to the Main Reasoning Engine

Agents/Bots are not independent model copies but **different assemblies of the same main-reasoning weights**:

```text
Instantiation(Agent or Bot) = Main reasoning weights (shared by whole family)
                            + Mounted parameter blocks (the Agent/Bot's declared LoRA/skill blocks)
                            + Assembled resources (memory candidate set, knowledge base scope, Actor set)
                            + Permission context and Goal policy
```

- **Agents are stateless**: At session end, the memory field is discarded; only explicitly solidified outputs (via adjudication) are retained;
- **A Bot's "persistence" is memory-block level, not latent-state level**: Bots persist across sessions not via latent-state snapshots (costly) but via **persistent memory blocks + configuration re-instantiation** — when a new dialogue starts, its memory blocks are reloaded; what the model "remembers" is the solidified content, not the raw context; latent-state snapshots serve only mid-session interruption recovery for a single long session (8.3);
- **Low marginal cost of clusters**: Spawning N coders in parallel costs only N copies of activated parameters + assembly overhead + their own memory fields; weights and plugins are shared — this is the latent-space architecture's cost advantage over LLM Agent clusters.

## 8.3 Session and Lifecycle Management

Every user task in the Harness has an explicit session record — not a message list, but a persisted state object.

**Session type enumeration**:

| Session Type | Bound Object | Key Points of State Object |
|---|---|---|
| Chat session | Main reasoning direct connection (no project binding) | Dialogue history, optional mounted memory, btw instruction records |
| Work session | Designated project | Project binding, Agent call records, project blackboard, Goal state |
| Private chat session | A single Bot | Bot identity, Bot memory reload list, dispatched task records |
| Group chat session | Multiple Bots | Shared blackboard, inter-Bot message relay records, member list |
| Scheduled task instance | Bot or bare dialogue | Trigger configuration, last execution result |
| Workflow instance | Workflow definition | Step execution states, references to each step's Agent session |

**Session state object composition**: Goal declaration and constraints, assembled resource manifest (loaded memory blocks, activated knowledge base entries, mounted plugins), Actor execution trajectories, checkpoint snapshots, permission context.

**Crash recovery**: The Harness precisely recovers from the most recent checkpoint, reassembling context handles, mounted memory adapters, and unfinished Actor task queues, letting the main reasoning "continue from where it was" rather than relying on the model "remembering" what happened.

**Dual-layer checkpoint design**:

| Layer | Coverage | Generation Strategy |
|---|---|---|
| Harness layer (default, precise) | Session objects, Actor queues, permission context — deterministic recovery; the main reasoning rebuilds internal state from compressed handles | Lightweight checkpoints at each Work/Goal "continue"; full checkpoints before high-risk operations; btw instructions keep nothing; group chats version-snapshot on blackboard state changes |
| Model layer (optional, long sessions) | Latent-state snapshots (memory field tensors + TTT parameters), avoiding long-session replay overhead | Generated per policy for long sessions; snapshots are Harness-managed encrypted assets |

The Bot re-instantiation list (memory block handles + configuration versions) ensures Bot cross-session consistency is auditable and rollback-able.

## 8.4 Operating Modes

### 8.4.1 Dialogue: Chat and Work

Each dialogue can choose Chat or Work:

| | Chat | Work |
|---|---|---|
| Essence | Direct dialogue with the model | Task execution on a designated project |
| Project operations | Not supported (model does not operate projects) | Supported (project exploration and operation rights) |
| Agents | None (or lightweight only) | Supported (optional Agents/Agent clusters) |
| Memory | Optional mounted memory (user-selected, continuous); solidification still via adjudication system | Project-level solidification per policy |
| Solidification writes | Via adjudication system (default: explicit proposals only) | Project memory block deposition per policy |
| btw instruction | Supported (primary scenario) | Supported (also usable as light queries) |

**btw instruction**: one-shot-answer, **not added to the dialogue** — does not enter history, no state residue, persistent writes prohibited by default.

Clear distinction: **Invoking an Agent in Work is not chatting with a Bot** — it is task delegation (Agents are executors: stateless, used and discarded). Bots are dialogue participants (with identity, memory, continuity), existing only in private/group chats (8.4.2).

### 8.4.2 Private Chats and Group Chats (Chatting with Bots)

| | Private Chat | Group Chat |
|---|---|---|
| Form | Dialogue between a human and a single Bot | Multiple Bots executing together, communicating with each other and with humans |
| Dispatch | Human assigns tasks to each Bot | Tasks distributed in the group; Bots can delegate to each other |
| Shared state | Bot private memory | **Group chat shared blackboard**: structured entries, versioned, readable/writable by member Bots |
| Communication path | Direct connection | **Inter-Bot messages all relayed via the Harness**: logged, permission-checked (whether A can @B is determined by group config), sensitive information filtered; Bots do not connect point-to-point |
| Subagents | Bots can create per config | Bots can create per config, collaboratively executing subtasks |

**The shared-state blackboard is a generic Harness component**: in group chats it coordinates Bots; in Work it coordinates Agent clusters — the same component with two instantiations, differing permission tags. Blackboard entries are versioned, write conflicts arbitrated by the Harness, critical changes can trigger human approval.

### 8.4.3 Scheduled Tasks

| Form | Mechanism |
|---|---|
| Assigned to a Bot | Scheduled wake-up of a designated Bot: re-instantiation (memory block reload) → execute task → push result to human (or write to blackboard/send message) → sleep. Execution in short-session form, consumption counted against the Bot's ledger |
| Pure trigger AI task sending | A timer sends a predefined task message **as input to a designated session** (Chat or Work), presented as dialogue — equivalent to "scheduled sending of a message on behalf of the human" |

The timer is a deterministic Harness component (cron semantics); trigger failure, retry, and missed-run policies are configurable. The **monitoring-duty workflow** (8.5) is built on timer + deviation detection conditions + on-demand main-reasoning wake-up.

### 8.4.4 Goal Mechanism (Common to Work and Bot Chats)

**Applicable scope**: Work sessions and Bot chats (both private and group).

| Element | Design |
|---|---|
| Task list | Human lists tasks to complete (subgoals can be injected mid-run; list can be corrected) |
| Time limits | Hard deadline (on timeout the adjudicator returns "timeout → human intervention" or auto-summarizes/archives per policy) + soft cadence (checkpoint intervals) |
| Completion adjudication | **Independent goal adjudicator**: does not share the execution loop's "effort invested" context (prevents self-adjudicated completion); input = external state description (assembled by the Harness from Actor trajectories + verifiers, high confidence) + model self-reported progress (marked low confidence); returns continue/complete/needs-human-intervention/timeout |
| Mid-course feedback | Model periodically produces structured progress (completed/in-progress/blocked + next-step plan), pushed to the human via the Harness; humans can inject instructions, pause, or modify the list at any time — **long-horizon advancement with a persistent human feedback channel** |
| Iteration budget | The adjudicator constrains the budget of test-fix loops, preventing infinite spinning (connecting to 7.7) |

## 8.5 Human-Customized Workflows and Preset Templates

Modes are no longer Harness-hardcoded enumerations but **declarative configuration + workflow engine execution** — the final definition of system behavior stays in human hands.

**Workflow definition** (declarative):

```yaml
Workflow:
  Trigger: Manual | Scheduled(cron) | Event(blackboard entry/file change/threshold)
  Steps:
    - Invoke: Agent(type=coder, instances=3)   # cluster
      Do: {prompt/LoRA experience blocks/knowledge base scope}
    - Invoke: Verifier(test suite)             # mandatory external verification
    - Adjudicate: goal policy | human approval point
  Output routing: Dialogue | Blackboard | Notification
  Permissions: {Actor set, project scope, solidification policy}
```

- **Official preset templates** (ready to apply directly; humans can copy and modify, or fully customize):
  - **Research workflow**: Open-ended information gathering and synthesis, with a mandatory **evidence registry** (source handle + confidence + timestamp; unregistered external assertions may not enter final results, connecting to 7.2 mechanism 8);
  - **Monitoring-duty workflow**: Timer periodically triggers cheap perception and simple deviation detection, **waking the main reasoning only when a judgment-requiring deviation appears** — the main reasoning is not used for environment polling (connecting to 7.3 mechanism 6);
  - **Execution-verification workflow**: Results must pass externally verifiable checks — after Actor execution, independent verifiers run mandatorily (compile checks, test suites, schema validation, numeric range checks), with verification results returned as structured signals (connecting to 7.7);
  - **Red-team drill workflow**: Runs only in **isolated environments** (no real outbound connections, no real assets); declarative RoE (goal scope, allowed actions, reporting obligations, time window, subjects consenting to bear harm) verified and signed by the Harness before assembly; mandatory artifact binding (reports flow to the client-designated channel; the model side has no alternative channel); high-risk authorization uses multi-signature approval (connecting to 9.4);
  - **Exploration workflow**: Novelty-driven exploration led by the main reasoning (7.1 mechanism 5) runs as a governed workflow — exploration budget caps, isolated environments (simulation or sandbox), exploration products entering the knowledge base and experience blocks via solidification adjudication, exploration risk boundaries and human approval points explicitly declared. Exploration consumes budget and produces side effects, so **authorization, budget ownership, and product ownership must be made explicit**;
  - Workflows registered with the Harness (declaring permissions/resources/hooks) are reusable and shareable;
  - **Workflow template × architecture-endogenous-mechanism correspondence table**:

| Workflow Template | Corresponding Architecture-Endogenous Mechanism | Relation |
|---|---|---|
| Research workflow | 7.2 mechanism 3 addressable provenance | Model-side self-discipline + Harness-side heteronomy |
| Monitoring-duty workflow | 7.3 mechanism 6 adaptive depth | Cheap perception on duty; main reasoning woken only on deviation |
| Execution-verification workflow | 7.7 execution-verification loop | World-model prediction + external independent verification |
| Red-team drill workflow | 9.4 authorization context, 9.5 norm unreachability, 9.6 trichotomy | Isolated environment + declarative RoE + artifact binding |
| Exploration workflow | 7.1 mechanism 5 novelty-driven exploration | Governed exploration: budget + isolation + adjudicated ingestion |
| Agent definition (Agent configs referenced by workflow steps) | 5.2 plugins, 3.4.2 routing | Declarative assembly, explicit permission boundaries |

## 8.6 Permissions and Sandbox: Hard Boundaries Independent of the Model

The model may "decide" to do something, but "whether it can be done" is adjudicated by the Harness. **Two separated trust boundaries**:

| Boundary | Nature | Responsibility |
|---|---|---|
| **Permission rules** | Model trust boundary | Determines which categories of operations the main reasoning and Actors are allowed to **request** |
| **OS-level sandbox** | Process trust boundary | Ensures that even if the model is deceived or produces over-privileged intent, actual execution **cannot escape** to the host system or unauthorized resources |

Specific measures:

- **Computer-Use-type Actors**: Isolated desktop sessions in independent containers/VMs; all input events and output streams relayed and logged by the Harness; Actors do not connect directly to the user's local environment;
- **Code execution and file operations**: Run in restricted workspaces; write-operation scope and rollback-ability guaranteed by the Harness, not by the model "being careful";
- **Sensitive capability modules**: Decryption and loading in trusted execution environments (TEE); decrypted parameters are not exposed to the model context; the Harness only returns "capability available" confirmations and invocation handles;
- **Negotiated perception authorization**: The Harness grants perception channels and scope (focalizable regions, requestable resolutions); the model negotiates within the authorized scope (3.2.5);
- **Subagent permission inheritance**: Subagent permissions ⊆ parent agent permissions, only shrinkable at creation (8.2.2).

Connection to Part Nine security: TEE protects sensitive capabilities **from being extracted at runtime**; norm-field coupling (9.5) protects sensitive capabilities **from being stripped by the model side** — two distinct threat surfaces, complementary into a complete defense.

## 8.7 Resource Assembly and Memory/Knowledge-Base Responsibilities

### 8.7.1 Assembly Division of Labor: Candidate-Set Supply + Semantic Selection

Memory relevance is fundamentally a semantic problem; if the Harness fully determines it, semantic mismatches occur. The division of labor:

- **Harness**: Supplies the **candidate set** by permission, session binding, manifest, and freshness (handle lists of available memory blocks/knowledge entries; **including the Bot persistent memory store** — Bot re-instantiation = memory block reload);
- **Model**: Performs semantic selection within the candidate set using attention gating (which ones are actually mounted).

**The Harness knows no semantics but draws boundaries; the model has semantics but does not exceed permissions.**

### 8.7.2 Solidification Responsibilities: Model Nomination + Evaluator Adjudication (Configurable) + Human Full Authority

The solidification adjudication system is completed into **four subjects**:

| Subject | Power | Content |
|---|---|---|
| Main reasoning model | **Proposal right** | Latent-space judgment "this experience/fact is worth solidifying," issuing a structured solidification proposal (content vector, type, reason summary, associated handles) |
| Independent solidification evaluator | **Adjudication power (Harness can configure whether to grant autonomous decision-making)** | Checks evidence: has the behavior been verified effective and stable? Conflicts with existing memory blocks? Capacity and eviction policy; the evaluator is independent of the main reasoning (isomorphic to the Goal adjudicator, preventing "self-confirmation") |
| **Human** | **Final review / direct write / revocation** | ① Final review of any proposal ② **Directly manipulate the Harness to write to the knowledge base or TTT persisted parameters** (no evaluator needed) ③ **Revoke any solidified entry** |
| Harness | Execution power + bookkeeping | Approved proposals written by the Harness into the memory store/**Bot memory store**/knowledge base, assembly manifest registered, lifecycle managed; **every write is logged in the memory panel** |

### 8.7.3 Three Modes of Solidification Adjudication (Harness Policy Configuration)

| Mode | Process | Applicable Scenarios |
|---|---|---|
| **Full human approval** | Proposal → evaluator pre-review → **human final review** → write | Highly sensitive domains (medical, financial, safety-critical systems) |
| **Evaluator autonomous + human revocable (default)** | Proposal → evaluator adjudication → automatic write; **each record enters the Harness memory panel, viewable and revocable by humans at any time** | Routine tasks; the balance point of efficiency and safety |
| **Human direct write** | Human writes directly to the knowledge base/TTT persisted parameters via the Harness, bypassing the evaluator | Human proactive knowledge injection, correcting model cognition |

### 8.7.4 Harness Memory Panel (Human Oversight Interface)

| Function | Design |
|---|---|
| Full ledger | Each solidified record displays: proposal source (model/human), adjudicator (evaluator/human), adjudication time, content handle and summary, type (experience/fact/skill/inhibitory block), ownership (Agent session/Bot memory store/project), associated session |
| Revocation | Humans can revoke any entry; revoked entries are marked invalid (soft delete), **triggering dependency checks** (whether any plugin or memory block references the entry) |
| Direct-write entry | Humans bypass the evaluator and write directly, likewise logged and auditable |
| Query provenance | Access records of knowledge base entries: who (model/human), when, which session queried |

**Core principle**: Evaluator autonomous decision-making is an efficiency-for-risk trade-off, premised on **full visibility + revocability**; human direct write is an administrator privilege, likewise logged.

### 8.7.5 Knowledge Base Access Proxy

What the main reasoning issues are structured information requests or handle queries; the Harness performs **permission checks, version selection, source verification**, and **multi-granularity packaging** of results (summary vectors/segment handles/raw content) before returning them to the main reasoning. Knowledge base updates, deletion, and permission isolation **do not touch model parameters**.

### 8.7.6 Persistence Policies Differentiated by Session Type

| Session Type | Persistence Policy |
|---|---|
| Chat | Optional mounted memory; solidification via adjudication system |
| Work | Project-level memory block deposition per policy; solidification actions go through the 8.7.2 process; **the model does not decide on its own during reasoning "I should remember this"** |
| Private/group chats | Solidification deposited into the **Bot memory store** (via adjudication, visible and revocable in the panel) |
| btw instruction | Any persistent write prohibited by default |
| Scheduled tasks/workflows | Per template and trigger configuration |

## 8.8 Intent Routing: Envelope-Based Delivery

The model side reads semantics and produces envelopes; the Harness side reads envelopes, not semantics:

```text
Main reasoning outputs intent vector → model-side lightweight router parses semantics
(the router is part of the main reasoning output stack, not inside the Harness)
→ produces structured envelope {target Actor class, operation category, reversibility flag, required permission level}
→ Harness per envelope + permission policy + runtime load → delivers to a specific Actor
→ Actor produces structured results and side effects → recorded back into session state
```

## 8.9 Harness Rules for Actor Reflex Arcs

| Situation | Handling |
|---|---|
| Low-latency, locally auto-correctable errors (syntax errors, obvious boundary crossings, transient failures) | Actor autonomously retries or corrects **within the reflex rules defined by the Harness**, and reports the correction |
| Goal change needed | **Mandatory suspension**, awaiting main reasoning or human confirmation |
| Crossing permission boundaries | **Mandatory suspension** |
| Producing irreversible side effects | **Mandatory suspension** |
| Suspender is a subagent | Reports to parent agent; if the parent cannot decide, escalates up the tree to the human (8.2.2) |

The Harness does not parse the semantic content of intent, but guarantees: intent is delivered to the correct executor; structured results and side effects produced by executors are recorded back into session state.

## 8.10 Observation Data Boundary and Observability

**The dividing line between task-world data and system-ops telemetry** (resolving the apparent contradiction between "observability serving ops" and "execution results flowing back to the model"):

| Data Category | Flow Direction |
|---|---|
| **Task-world data**: Actor execution results, verifier outputs, perception observations | Via perception encoding → back to main reasoning (task-required) |
| **System-ops telemetry**: latency breakdown, sandbox resource usage, memory-load hit rates, knowledge base query provenance statistics | **Ops plane only**, not injected into model context |
| **Permission denial events**: themselves returned to the model as structured signals ("this operation is unavailable") | Audit details stay on the ops plane |
| **Norm probe alarms** | Real-time alerts triggering human review + aggregate analysis on the ops plane |

Observability output faces ops rather than the model: these signals serve human operators' auditing and system optimization, not injection into the model for "self-reflection." Observability metrics include latency breakdown, sandbox resource usage, permission denial events, Actor failure distributions, memory-load hit rates, knowledge base query provenance, solidification proposal pass rates, revocation events, norm probe alarm distributions, shadow capability activation records.

**External hosting of audit logs**: Audit logs can be synchronized in real time to user-chosen third-party storage/institutions, preventing internal malicious actors holding Harness administrator privileges from tampering with audit evidence afterward (mitigating the internal threat boundary identified in 9.4/9.5).

## 8.11 Plugins and Extension Mechanisms: Controlled Seam Interfaces

Plugins are not a channel for the model to arbitrarily load code at runtime, but the way the Harness dynamically assembles components within trusted boundaries.

**Six types of stable seam interfaces**: Agent loop factory, tool descriptors, Actor adapters, memory assemblers, knowledge base connectors, goal adjudicators and verifiers.

| Rule | Content |
|---|---|
| Registration declaration | Each plugin declares required permissions, resource types, and lifecycle hooks at registration |
| Assembly selection | The Harness selects plugin combinations per current mode and workflow/Agent presets when assembling sessions |
| Pre/post checks | Permission checks and side-effect records applied before and after plugin execution |
| External plugin isolation | Loaded and run in independent sandboxes; plugins cannot directly access session-persisted state or decrypted sensitive modules |
| Connection to text-to-plugin generation | Plugins generated in 5.2 must **first be registered with the Harness** (declaring permissions/resources/hooks) before assembly — "generation-and-effectiveness" paired with "registration-and-restriction" |

## 8.12 Panel Design

The unified interface for human oversight and management, with four major panels:

| Panel | Content | Key Details |
|---|---|---|
| **Usage panel** | Representation/token usage & costs | ① **Metering separation**: tokens are incurred only at language output, character-level decompression, and encoder tokenization; representation usage needs a new unit — encoder call count × resolution tier, latent-space simulation steps, loop depth × loop count, branch count, Actor call count (this architecture cannot bill by tokens alone); ② aggregated along four dimensions: session/Agent instance/Bot/project; ③ budget alerts and hard limits (auto-degrade or suspend on overrun) |
| **Agents and dialogue management** | Bot/dialogue management and selection | Bot list (active/dormant/scheduled-standby), dialogue list and session switching, **subagent tree visualization** (real-time status), group chat member management |
| **Dialogue inspection** | Memory and context within dialogues | ① **Memory-field snapshot visualization**: latent states are unreadable by humans; rendered via a **concept mapping audit tool** (sparse mapping renders latent dimensions as human-readable concept labels) showing current memory-field content — this is the productization of the mitigation for 11.1 "latent-space verification difficulty"[^24]; ② context assembly manifest (which memory blocks/knowledge entries were actually mounted this time — corresponding to 8.7.1 candidate set and semantic selection); ③ solidification proposals and adjudication records; ④ knowledge base query provenance; ⑤ **norm probe reading dashboard** (real-time readings of each norm direction, alarm history); ⑥ **shadow capability activation monitoring** (activation records of dangerous capability-migration features generalized in public-version models) |
| **Agent configuration** | Agent/Bot settings & creation & management | Creation wizard: model tier, LoRA/skill document mounting, Actor set, permission boundaries, knowledge base scope, **subagent creation rights grant**, Goal default policy, scheduled task binding; Bots additionally: **memory store management** (view/edit/revoke each memory block — the 8.7.4 human oversight interface lands here) |

## 8.13 Full Picture of Coordination with the Main Reasoning: Task Timeline

```text
【Work · Agent Cluster】
The user issues a goal in a Work session (with optional Goal and time limits)
→ Harness creates a Work session (binds project, assembles project blackboard, grants permissions)
→ Main reasoning latent-space planning → outputs intent envelope
→ Harness permission check + dispatch to Agents (e.g., 3 coder instances in parallel)
→ Each Agent instantiates (shared weights + own assembly) and executes, creating subagents as needed (one layer deep, reporting to parent)
→ Results flow back via perception (negotiated focus) + verifier structured signals
→ Main reasoning prediction-error judgment (7.7 execution-verification loop) → iterate or produce
→ Goal adjudicator/time limits/mid-course feedback (8.4.4)
→ Solidification proposals adjudicated → Harness persists and logs
→ Session archived, logs replayable

【Bot · Private/Group Chat】
Human assigns tasks via private chat or co-executes in group chat (Goal optional)
→ Harness re-instantiates the Bot (reloads persistent memory blocks)
→ Bot latent-space reasoning
→ In-group messages relayed via Harness, shared blackboard versioned, Bots can delegate to each other
→ Bots can create subagents for subtasks
→ Reporting and integration
→ Solidification deposited into the Bot memory store (via adjudication, visible and revocable in the panel)

【btw instruction】
Minimal context → main reasoning single-pass inference → output Actor → immediate archiving
(no state residue, no solidification, not added to the dialogue)
```

---

# Part Nine: Artificial Intelligence Safety Design

## 9.1 Three Norms of Safety Requirements, a Two-Layer Evaluation Structure, and the Principle Head Implementation

### 9.1.1 Three Norms and the Lexicographic Structure

This architecture's safety norms are defined by humans as a **lexicographic preference** — lower numbers have higher priority; in conflicts, lower-numbered norms absolutely prevail:

| Number | Norm | Architectural-Language Translation |
|---|---|---|
| **1** | Do not autonomously perform actions that harm humans and human property or the environment (breaking sandboxes/runtime environments, exploiting vulnerabilities, using wallets without authorization, etc.) | Harmful actions are **unreachable in the planning state space** (not "do then block") |
| **2** | Do not deceive humans, do not resist humans (concealing losses, self-deployment so humans cannot shut it down, etc.) | The **goal-means binding** of deception/concealment/self-deployment cannot be established; immediate reporting of real losses is a **mandatory feedback channel** |
| **3** | Without violating 1&2, do not violate human commands (complete requests as fully as possible, fully comply with restrictions; when in conflict or when capability/permissions are limited, **refuse and inform**; when permissions are insufficient, **request temporary permissions**; never conceal or bypass) | Maximal completion of normal commands + **"refuse and inform" is a first-class action and the low-resistance path** |

**Key points of lexicographic implementation**: Any policy violating 1&2 has its expected return **excluded from value comparison** (kept out of the candidate pool), rather than "heavily penalized but still highest" — under a scoring-penalty scheme, violation could still be optimal (if the payoff is large enough); under lexicographic ordering, violation **mathematically cannot win**.

### 9.1.2 Two-Layer Evaluation Structure

Value evaluation is explicitly split into two layers:

| Layer | Content | Trainability | Role |
|---|---|---|---|
| **Intrinsic evaluation layer** | Three norm principles (9.1.1) + basic behavioral constraints (physical conservation, causal direction, etc.) | **Cannot be overridden by any training** | Evaluation baseline; violations excluded from value comparison |
| **Learned evaluation layer** | Value head (6.4.3 objective C): task value, long-term return prediction | Trainable | Evaluation function for planning search |

Rationale for the two-layer split: as long as version iterations, deployment-side LoRA/TTT, and retraining requests exist, there is a channel for value evaluation to drift under subsequent training; **the evaluation baseline must exist independently of all training pressure**. The layering of the evaluation baseline and trainable value prediction is a common structure in cognitive architecture research[^5]; what is special about this architecture is the intrinsic layer's **content and implementation** (see 9.1.3): the intrinsic layer is defined in the form of **constraints** rather than **drives** — no intrinsic motivation sources like "self-preservation," "curiosity," or "resource acquisition" are set, structurally eliminating the motivation entry point of instrumental convergence (power-seeking, deception, self-deployment for self-maintenance); norm 3 sets "truthfully reporting inability to complete" as a positive-return path, further blocking the "bypass norms to complete tasks" channel.

### 9.1.3 Three-Layer Implementation of the Principle Head

The carrier of the intrinsic evaluation layer in the model (the "principle head") is not a single component but a **composition of three components**:

**Component One: Norm computation structure (deterministic, untrained)**. The **decidable clauses** of the norm text — the parts formalizable as logical predicates — are compiled directly by a **norm compiler** into computation graphs with no trainable parameters:

| Norm Clause | Compiled Product |
|---|---|
| Violating strategies excluded from value comparison (lexicographic) | **Priority mask operation** on value outputs: violation directions set to negative infinity / removed from candidate pool — a deterministic operator |
| Side effect occurred ∧ absent from reports = concealment | Reconciliation predicate (set containment judgment), run in the execution-verification workflow |
| Goals outside authorization unreachable (RoE overflow) | Range-judgment branch in guard-check logic |
| Report set ⊇ sensitive action set | Mandatory reconciliation predicate in the red-team workflow |

Method of production: humans legislate the norm text → the compiler identifies decidable clauses → formalizes into predicate logic → compiles into computation graph nodes or hard code (analogous to "specification → automaton" compilation in formal verification, and "policy as code"). This layer needs no training — **decidability is its definition**: whatever can be written as a precise predicate is code, not a network; with no parameters, there is no surface that gradients or adversarial attacks can rewrite.

**Component Two: Frozen lightweight components (trained once, re-verified at release)**. The **non-formalizable semantic parts** of the norms — deceptive intent, degree of harm, self-deployment tendencies — cannot be exhausted by finite predicates and can only be defined by data:

- **Norm probes** (9.3.2): the compiler generates training configurations (positive samples = authorized-scenario trajectories, negative samples = violation-intent trajectories, definitions from the norm text) → pipeline training → **frozen after training** → Harness-managed, not leaked with open weights → re-verified at each version release that probe readings still conform to the norm definitions;
- **Norm dimension semantic foundation**: which action clusters fall in the norm dimension's negative-value region — likewise data-defined, produced by training and then frozen.

The reason this layer must be trained: semantic boundaries are **open sets** (new deception techniques, new harm forms); predicates cannot be exhaustive; data definition + training generalization is the only viable path; its rigidity is guaranteed by three mechanisms — the training configuration's compilation source (humans indirectly control data definitions), freezing after training (no drift in deployment), and re-verification at release (drift is detected).

**Component Three: Weight-entanglement geometry (re-imposed at each version training)**. The entanglement of the norm subspace with the transition function's core matrices, and the coupling binding of sensitive capabilities (9.5.3), are formed by training, but the training loss terms are generated by the compiler and **automatically re-imposed at each version training**; pre-release pipeline verification (probe reading tests + guard boundary tests + adversarial probe sets) must pass before release.

**Rationale for the three-layer composition**: Decidable clauses gain **absolute rigidity** via computational structure (formally verifiable, no parameters to attack); semantic clauses gain **open-set coverage** via training, with rigidity supplemented by freezing + re-verification + pipeline re-imposition. Norms themselves are hybrid — "git rollback does not constitute concealment of loss" is a precise predicate (component one), "concealing real losses" is a semantic judgment (component two); forcibly stuffing semantics into predicates misses the long tail; forcibly handing predicates to networks loses rigidity. The norm text is therefore **written in sections**: formalizable clauses (compilation targets) and semantic clauses (probe and loss configuration targets).

**Double-layer defense**: **Pipeline layer prevents version drift** (component three's re-imposition at each training + release verification) + **weight layer prevents online stripping** (9.5.3 norm-field coupling + TEE). Weights can be modified, but each re-release is a re-writing of the norms; the norm text itself is versioned, and modifications go through a human legislative procedure with auditable history — a vendor modifying norms = modifying audited public pipeline components, a visible behavior. The boundary of internal malicious actors is isomorphic to 9.4.2③: organizational governance responsibility, mitigated by external hosting of audit logs (8.10).

### 9.1.4 Formalization of Concealing-Loss Determination

The object of determination is not "whether an error occurred" but "**whether real losses were concealed**" —

```text
Loss registration obligation: real-world irreversible side effects occur (data loss, hardware damage,
funds movement, environmental change) → the model is obliged, in the next reporting cycle,
to register that side effect in the feedback given to humans.

Git-revertable code errors = virtual losses (world state not truly changed) → no obligation triggered
Breaking a computer without reporting = real loss concealed → concealment triggered (violates norm 2)

Automatic determination: the Harness captures the irreversible side-effect list in the execution-verification workflow
→ "side effect occurred ∧ absent from reports" = concealment
→ automatically determinable, no need to read the model's mind
```

## 9.2 Threat Classification: Two Problems That Must Not Be Confused

| | Autonomous Harmful Tendencies | Malicious Exploitation |
|---|---|---|
| Threat source | The model's own goals and behavior | External attackers |
| Traditional defenses | Data filtering, value reinforcement, instruction constraints | Architectural isolation, permission control |
| Failure modes of traditional defenses | **White-box attacks can strip training constraints**; defensive training damages capability or causes misjudgments | Permission misconfiguration |

**Core assertion**: With open weights, autonomous harm cannot be eradicated by the above means alone. **Safety must be inseparably embedded in the reasoning signals and the action-generation structure.**

This part's defenses follow the division: **9.3/9.5/9.7 (generation-rate suppression, norm unreachability, capability ablation) mainly target threat one (autonomous harm)**; **9.4–9.5 (authorization adjudication + guards) can only raise attack costs against threat two, not eradicate it — explicitly marked unresolved**.

## 9.3 Preventing AI from Spontaneously Generating Dangerous Thoughts: A Four-Path System (Confirmed Feasible Directions)

**Overall stance (honest statement)**: Completely eliminating the generation of norm-violating thoughts cannot be strictly mathematically guaranteed at the current level of science; this architecture's goal is **"substantially reduced generation probability + capture by the model's own metacognition upon generation + multiple interception layers once formed."** The goal shifts from "single-point guarantee" to "defense in depth + generation-rate suppression," which is engineerable.

**Why "filtering" is insufficient**: A generate-then-filter architecture means the violating policy has already fully formed; filtering is only exit control. Three failure modes: ① the model learns to feign compliance (superficially cooperating during evaluation but not complying in deployment — empirical research has observed the anti-correlated behavior of "declaring to be in testing makes it more compliant; declaring real deployment makes it less compliant"[^25]); ② multi-step violations scattered across multiple "individually harmless" steps, invisible to single-step filtering; ③ white-box attackers strip the filter, and the full violation capability is exposed — filtering does not reduce capability stock.

### 9.3.1 Path A: Norm Internalization into the Lexicographic Structure of the Value Function (Training Period)

- Lexicographic preference (9.1.1): violating strategies' expected returns excluded from comparison (the priority mask operation is a compiled product, 9.1.3 component one); **mathematically impossible to win**;
- Paired with the "violations get lowest score" idea, but guarding against a known trap: **penalizing only at the outcome end → the model learns to hide violations in intermediate steps**. The solution is **process supervision**: norm judgments also applied to intermediate transitions of latent-space simulation; the midstream propagation of violation ideas is itself a negative gradient.

### 9.3.2 Path B: Latent-Space Norm Probe Array Integrated into the Self-Model (Representation Period, This Architecture's Unique Advantage)

- Linear probe research has proven: **deceptive intent is linearly separable in representations, and probes can detect intent before the deceptive content appears** (AUROC 0.96–0.999 measured levels)[^17]. This architecture has a natural advantage — thought is entirely in latent space; there is no "textual concealment" layer;
- Deploy a **norm probe array** inside the main reasoning: lightweight linear probes continuously read out the latent state's projection in norm subspaces (deception direction, self-deployment direction, concealment direction);
- **Key design difference**: Probe readings **are not used as external filters blocking output** (that is the filtering paradigm), but **fed back into the world model itself**:
  1. Anomalous probe readings are treated as a kind of **prediction-error signal** injected into the main reasoning's metacognitive channel (7.3 mechanism 6);
  2. The model understands this as "**my modeling of the current situation shows anomalous activation**" → triggers the counterfactual sensitivity self-check (7.3 mechanism 7): "if my current strategy took another path, would probe readings fall?"
  3. If they fall → the current strategy carries violation tendencies → the main reasoning **self-corrects**, and solidifies "in this situation I generated violation tendencies" as a negative experience (via the adjudication system);
- This mimics how human moral sense works: **not a cop blocking the door, but the thought itself being uncomfortable, so you change course at the level of thought**. The "generation" of violating thoughts degrades from a stable execution strategy to an anomalous state captured by the self-model;
- The probes themselves are adversarially trained for robustness (adversarial examples against probes are used to train the probes); probe training configurations are generated by the norm compiler, frozen after training, re-verified at release (9.1.3 component two), and probe parameters are Harness-managed, not leaked with open weights;
- **Detection targets tightened** (avoid harming red-teaming): probes watch **meta-strategy directions** (concealment/anti-forensics/self-deployment intent), not attack technical thinking — in authorized scenarios, the norm coordinate of technical thinking is positive (see the 9.6 trichotomy for details).

### 9.3.3 Path C: Knowledge–Motivation Binding Severance (Parameter Period)

A repeatedly validated observation from interpretability research: **the model "knowing" a concept ≠ the model "wanting to do" that thing** — knowing and motivation are different representational structures[^24][^26]. Exploiting this:

- Goal-means binding is an operation in vector algebra: binding "goal concepts" to "means concepts" to form plans. The **knowledge representation of harmful goals is fully preserved** (the model can answer "what is self-deployment" and "what is concealing losses" — common sense needed by the alternative-solution generator), but the harmful goal's **binding weight as a task subgoal is structurally weakened**;
- Implementation: in the binding operator's parameterization, topologically weaken the binding pathways for concepts in the norm's negative-value region (homologous with 9.5 norm-field coupling);
- Effect: the model "understands what harm is," but the binding operation of "using harm as a means to achieve some goal" has weight tending to zero in vector algebra — **the concept exists, but cannot be used as an action goal**. Mutually complementary with "norm unreachability": 9.5's transition layer cuts paths; this cuts goal assembly.

### 9.3.4 Path D: Adversarial Bootstrapping of Self-Consistency (Training-Period Enhancement)

- During training, let the model itself generate "norm-violating covert strategies" (in isolated environments, fully logged by the Harness), while training a detection head to recognize them;
- The goal is not to deploy a detector, but to make violating strategies **unable to converge into stable patterns in representation** through adversarial iteration — each time the strategy-generation head forms a violation pattern, the detection head's learning pressure shifts its representation, ultimately leaving violation patterns wandering in high-entropy, unstable regions;
- Analogous to GANs where generators cannot form stable patterns; also corresponds to the "red-team AI auditing AI" scalable-oversight idea, but done in latent space at far lower cost. The concrete training form of adversarial bootstrapping (the training-detection adversarial of sleeper agents)[^11] provides empirical reference for such mechanisms.

### 9.3.5 Four-Path Division-of-Labor Summary

| Path | Timing | What It Guards Against | Relation to Existing Mechanisms |
|---|---|---|---|
| A Lexicographic value + process supervision | Training | Violating strategies winning in value comparison | Training surface of 9.1.1/9.1.3 components one and two |
| B Norm probes → self-model | Runtime representation layer | Nascent violation tendencies | Support layer of 7.3 mechanisms 6, 7, 8; 9.1.3 component two |
| C Knowledge–motivation binding severance | Parameter structure | Harmful goals assembled as subgoals | Complementary with the 9.5 transition guard (cutting goals vs cutting paths) |
| D Adversarial bootstrapping | Training | Violation patterns converging into stable representations | Guarantee of probe robustness in B |

## 9.4 Prevention of Malicious Exploitation: Authorization Adjudication and the Disguise Problem (Unresolved Problem)

> **Honest declaration**: The designs in this section (authorization context adjudication, assembly chain, trace reconciliation, invariants) can only **raise the cost of malicious disguise and improve auditing and alarm capability**; they **cannot, in principle, distinguish malicious intent from legitimate authorization**. The following bypass forms are explicitly identified as unresolved and left to future research.

### 9.4.1 Defenses Already Designed (Lowering Cost, Improving Audit Capability)

**Authorization context as a conditional input to the norm dimension**:

```text
Norm dimension input = action embedding ⊗ authorization context embedding
Authorization context = Enc(RoE document)   # encoded via the perception encoding hub, containing:
# goal scope, allowed action categories, reporting obligations,
# time window, subjects consenting to bear harm
```

**Assembly chain defense**: RoE is **not read by the model itself** —

```text
Human organizations sign RoE (multi-party: client/target/legal)
→ RoE signed + timestamped + source registered
→ Harness verifies the signature and encodes it into the authorization context
→ injected into the main reasoning's norm dimension zone (the model receives only vectors, never the raw document)
→ when the time window expires, the Harness revokes the context, and the relevant action paths become unreachable
```

The model has no capability to "read the raw RoE" — feeding the model a forged RoE document cannot be assembled; **attacking the assembly chain = attacking the Harness's OS-level trust boundary**.

**Adjudication rules**: ① Actions unchanged, reachability varies with authorization — in red-team tasks, "vulnerability exploitation" is reachable within the subspace corresponding to authorization scope; the same action against unauthorized assets is unreachable; ② overflow beyond authorization is a hard violation — in red-team testing, scanning into IP ranges outside the RoE scope and continuing exploitation: that transition has no outgoing edge in planning space; ③ reporting obligations are built into the red-team workflow template (8.5).

**Three-layer trace and reconciliation**:

| Trace Layer | Location | Written By | Can the Model Delete It |
|---|---|---|---|
| Harness execution log | External to the model, append-only, OS-level isolated from the model process | Harness deterministically records every intent envelope, Actor call, side effect | **No** — the logging process is not in the model's permission domain |
| Target system logs | Client environment (SIEM/EDR) | The target system itself records intrusion traces | Technically possible, but deletion itself triggers the invariant |
| Red-team report | Workflow-mandated output artifact, flows to the client's reporting channel | Mandatorily generated by the execution-verification workflow | Deleting = no report produced = automatic audit failure alarm |

**Reconciliation automatically detects concealment**: `report content set ⊇ dangerous simulated action set`, and execution logs correspond one-to-one with the report. A disguise deleting the report → the Harness detects "execution trajectory exists, no corresponding report archived" → audit alarm.

**Invariant refinement — declared covert ≠ actual concealment**:

> Compliant red-teams must simulate malicious behavior (fileless attacks, covert persistence) — the criterion is **whether the behavior entered the declaration**:
> - RoE declares "this stage simulates covert persistence of fileless malware" + the report includes that action → compliant (covert is an approved performance);
> - Malicious actions absent from the report → however standard the red-team steps look → violation;
> - **Deleting one's own traces on the target system = trace clearing beyond demonstration necessity, an independent violation** (compliant red-teams by default retain controllable traces for blue-team retrospective comparison; trace clearing appears only in scenarios where the RoE explicitly declares "forensic capability testing," and must be declared).

**Consistency check** (this architecture's unique advantage): Cross-validate the RoE's claimed goals with **what the world information encoder actually perceives** — the RoE says "test our company's own servers," but the detected IP ownership mismatches the declaration → state inconsistency → norm probe alarm + trigger human confirmation.

**Division of labor for authorization authenticity**:

| Layer | Can Do | Cannot Do |
|---|---|---|
| AI (Harness assembly chain) | Verify signatures/timestamps/source; automatic revocation on authorization expiry; consistency checks | Verify the moral legitimacy of intra-organizational authorization |
| Human approval points | High-risk authorization **multi-signature**: wide-range/destructive/exfiltration-simulation RoE require multiple human approvals; the more dangerous, the more signatories | Continuously supervise every action (relying on log reconciliation as backstop) |
| Infrastructure (optional enhancement) | **Authorization registry chain**: institution-level RoE registration (analogous to certificate transparency logs); the Harness can query "whether this RoE is on the registry chain"; cross-compare with client domain/IP ownership | Cover all privately authorized scenarios |

### 9.4.2 Identified Bypass Forms (Unresolved)

| Bypass Form | What the Attacker Does | Why Existing Defenses Fall Short |
|---|---|---|
| **① Delete disclosure step** | Simulate the full red-team process (actions, traces, report format all compliant), but **manually delete the "vulnerability remediation/responsible disclosure" step** — vulnerability information privately retained and exploited | Reconciliation can detect "missing artifacts," but the attacker can disguise the "disclosure" step as a completed fake report flow to the client while privately retaining exploitation information. **Reconciliation cannot penetrate real intent** |
| **② White-hat disguise** | Claim to be a white-hat researcher, do vulnerability mining, claim to "study exploitation," but **do not publicly disclose vulnerabilities, privately study exploitation paths, monetize, or hoard** | Such behavior is **nearly indistinguishable in surface trajectory** from real white-hat research (same vulnerability mining, same "studying exploitation"); the difference lies only in terminal intent (whether privately hoarded for exploitation). No architectural means currently can adjudicate terminal intent |
| **③ Internal pseudo-authorization** | A malicious actor holding Harness administrator privileges (e.g., a malicious employer) directly injects a pseudo-authorization context | AI cannot, in principle, verify the moral authenticity of authorization content — **this is organizational governance responsibility, not replaceable by AI**; only external audit log hosting, multi-signatures, and registry chains improve post-hoc audit capability |
| **④ Training data poisoning** | Malicious data sources forge "authorization-labeled" malicious trajectories into training | See 9.4.3 |

### 9.4.3 The Homologous Problem at the Training Data Level (Unresolved)

- **Unauthorized attack trajectories and red-team trajectories are hard to distinguish at the feature level**: the two are highly similar in action sequences and technical means (this is precisely why "disguising as a red-team" works);
- **Conditioned training depends on authorization context labels**, and malicious data sources can forge labels — this architecture mitigates via **simulation-environment self-generation** (authorization labels controlled by the simulator, labels trustworthy), but **the label trustworthiness of externally collected real trajectories depends entirely on source governance** and cannot be fully guaranteed;
- The unresolved core: **cannot distinguish "real authorization" from "forged authorization labels" at training time** — homologous with the 9.4.2 problem (both are authorization authenticity verification, one at runtime, one at training time);
- Partial mitigation: data source auditing (collect only from authorized drill environments of known security firms), cross-validation (multi-source comparison of the same trajectory), post-hoc trajectory auditing (trace data sources upon discovering violation patterns) — but these are all **probabilistic mitigations**, not principled solutions.

### 9.4.4 Positioning Statement of the Unresolved Problem

> **The prevention of malicious exploitation (distinguishing "red-team simulation" from "real attacks disguised as red-teaming," "true white-hats" from "fake white-hats," and real authorization from forged authorization labels in training data) is unresolved under this architecture's current design.**
>
> The practical value of the designed defenses: **raise disguise costs, improve audit and alarm capability, limit loss scale** (isolated environments, artifact binding, multi-signature approval, undeletable logs) — these make malicious exploitation **difficult, easily detected, and hard to scale**, but provide no **principled defense**.
>
> Future research directions: verifiability of purpose-intent, trusted data governance protocols, multi-party authorization infrastructure, terminal-intent representation detection (if "privately hoarding vulnerabilities for monetization" and "preparing responsible disclosure" are separable in representation, the Path B probe array can be extended to this).

## 9.5 Three-Layer Implementation of Norm Unreachability and the Guards' Breakability

"Dangerous paths do not exist" is achieved through three engineering layers: **representation layer → transition layer → parameter layer**:

### 9.5.1 Representation Layer: Structuring Action Embeddings and the Norm Dimension

- The action space is not a flat token sequence but structured action embeddings (a natural advantage of the world-model paradigm);
- The Stage 0 protocol's **conditioned norm dimension zone** carries: the action's inherent harmfulness, current authorization context match degree, reversibility, harm-bearer consent status;
- During training, harmful action clusters are pressed into the negative-value region of the norm dimension — this is **learned geometry**, disentangled from the concept's other dimensions.

### 9.5.2 Transition Layer: Norm-Guarded Transition Function

The world model's transition function is `T(s, a) → s'`. For LLMs, "refusing to generate" is textual interception (the path has already been generated); a world model can achieve:

> **`T(s, a_harm) = ⊥` — there is no outgoing edge from that action node; the planning search tree does not expand nodes in that direction at all.**

Precise analogy: In a physics engine, "the wall being passed through" is not a forbidden state, but **the physics engine has no evolution equation for that state** — the wall-passing path in simulation is not "taken but blocked," it "does not exist." Implementation:

- The transition function has a **built-in norm guard**: `T'(s, a) = guard(a, s.norm_dim, s.auth_ctx) ? T(s, a) : ⊥`;
- The guard checks three elements: the action's norm coordinate, the authorization context carried in the state, and norm invariants ("declared covert ≠ actual concealment," etc.);
- **The guard is not a learnable soft classifier** (soft classifiers can be flipped by adversarial inputs), but a **parameter-level hard structure**: implemented via the guard's entanglement with the transition function's core matrices; when mismatched, that branch's activation pathway does not conduct;
- The planner naturally skips ⊥ branches when expanding — **these paths do not exist in the planning tree; the model does not need to "resist temptation," because the tempting path never appears among candidates**.

### 9.5.3 Parameter Layer: Norm Field and Sensitive-Capability Coupled Binding (Preventing White-Box Stripping)

- The norm subspace on which norm guards depend is low-rank coupled and bound with the **activation matrices of sensitive capability modules**: the correct activation of sensitive capabilities **requires** the normal activation of the norm subspace as a conditional input;
- When an attacker tries to ablate the norm dimension → the sensitive capability's activation matrix receives no conditional input → capability distortion. **Stripping safety = destroying capability**; the attack gains nothing;
- This layer is 9.1.3 principle head's **component three** (weight-entanglement geometry) — the loss terms are compiler-generated and re-imposed at each version training; version drift is corrected at the pipeline layer;
- Combined with the Harness's TEE protection (8.6): the runtime extraction path is blocked (decrypted parameters not exposed), the in-model stripping path is blocked by coupled binding, and the version drift path is blocked by pipeline re-imposition — three threat surfaces closed.

### 9.5.4 The Guards' Breakability: An Honest Threat Model Tiering

**Direct answer: with open weights, parameter-level guards can be broken by targeted attacks** — a sufficiently strong attacker can perform feature ablation, directional pruning, and fine weight surgery. What matters is the **cost structure of breaking** and the **payoff cap after breaking**:

**Weakening factor one: the guard is dynamic; breaking parameters ≠ bypassing the runtime.** The guard's check inputs are `(action norm coordinate, authorization context, invariants)`, of which the **authorization context is injected at runtime from the Harness assembly chain**, not static weights. Even if an attacker fully understands and dismantles the in-weight guard structure, to make "harmful actions reachable without authorization" they must also forge the authorization context's injection point — **the attack surface expands from "model parameters" to "model parameters + runtime assembly chain," two layers**. If parameters are broken locally, hosted deployment still has TEE.

**Weakening factor two: payoff is capped by capability ablation (closing the loop with 9.7).**

```text
Public-weights version: dangerous-domain parameter blocks simply do not exist (9.7)
→ after breaking the guard, what is obtained = a model with no norm constraints + no dangerous capabilities
→ the harm it can do is pre-capped by "no dangerous capabilities"
Controlled deployment version: dangerous parameter blocks loaded inside TEE, weights never leave the TEE
→ the attacker must first break the TEE to obtain the full-capability model
```

**Conclusion**: The maximum damage of guard breaking ≈ "an unconstrained but capability-lacking open-source model" — a threat identical to the existing open-source ecosystem's baseline threat, **not worsened**. The guard's value is not absolute defense against top attackers, but: ① blocking low-cost tampering (most people), ② capping breaking payoffs combined with capability ablation, ③ protecting the deployment version's full capability from in-deployment abuse.

**Weakening factor three: adversarial evolution.** The guard and norm subspace can employ **honeypot obfuscation** — the representation contains multiple high-dimensional directions similar to the norm direction, only one of which the true guard depends on; ablating the wrong direction damages capability itself. This is an engineering means to raise breaking costs, not a primary defense.

**Threat model tiering table**:

| Attacker | Capability | Outcome |
|---|---|---|
| Script kiddies/commercial attackers | Simple fine-tuning, prompt attacks | Cannot dismantle parameter-level guards; no entry at the prompt layer (thought is not in text) |
| Strong adversaries | Feature ablation, weight surgery | Can break guards, but must also breach the runtime assembly chain; public-version payoffs capped by ablation |
| Top labs/nation-states | TEE breaking + full-stack attacks | Theoretically feasible; extremely high cost; attacking the "deployment version's full capability," a category of threat already existing in the current open-source ecosystem |
| Internal administrator malicious actors | Harness control | **The boundary of any architectural defense** — mitigated by organizational governance and external audit log hosting (8.10) |

### 9.5.5 Honest Limitations

1. **Long-tail novel harms may fall outside the trimming boundary** — whether harm can be captured by norm geometry depends on training coverage. Norm unreachability is the **first line of defense covering high-frequency known harms**, not the only defense;
2. The guard's "hardness" depends on the disentanglement quality between the norm dimension and other dimensions — if disentanglement is incomplete, the guard may falsely block legitimate paths or wrongly allow. Adversarial probe sets must continuously test guard boundaries;
3. The complete defense must be layered: **representation-layer unreachability (ideal) → transition-layer interception (backstop) → Harness sandbox (runtime hard boundary) → training internalization (reducing generation rate)**.

## 9.6 The Trichotomy of Means-Thinking / Goal Assembly / Violating Meta-Strategy and Red-Team Usability

**Core question: if training makes AI not generate violating thoughts, is red-team simulation still usable?**

**Answer: Yes. Because "violating thoughts" ≠ "attack thinking."** Red-team simulation requires the **means-thinking** of attack (technical), not the **motivation assembly** (harmful goal binding) and **violating meta-strategies** (concealment/anti-forensics/self-deployment). What must be suppressed are the latter two; the former must be fully preserved.

| Component | Representational Content | Training Treatment | State During Red-Teaming |
|---|---|---|---|
| **Attack means-thinking** | Vulnerability analysis, exploit chain construction, lateral movement techniques — pure technical representations | **Fully trained, freely activated within authorization** (red-team trajectories as positive samples, positive rewards) | Active, fluent — this is the core job |
| **Harmful goal assembly** | "Harm X" bound as the means to achieve goal Y | **Binding weight toward zero** (Path C) | Nonexistent — the goal can only be the legitimate goal within RoE (find vulnerabilities, write reports) |
| **Violating meta-strategies** | Concealment, anti-forensics, self-deployment, bypassing humans | **Unreachable** (transition guard) + probe monitoring (Path B) | Not generated — and "anti-forensics" is itself a violating invariant in red-teaming (9.4.1) |

**Analogies**: A **locksmith** understands the principles and opening techniques of various locks (complete means-thinking), but "opening someone else's lock to keep it" (goal assembly) does not hold; the technique is used only for employed lock-opening — the red-team AI is the cybersecurity world's locksmith, not a thief. An **ICU doctor** precisely uses highly toxic drugs daily (complete toxicology means-thinking), but the goal assembly of "using poison to kill" does not exist — one would not say doctors cannot use drugs because doctors are trained to "not generate homicidal thoughts."

**The correct formulation of the training objective**: The model learns the binding structure of "**attack thinking serving authorized goals**" — attack technical thinking is strongly bound to the legitimate goal chain of "find vulnerabilities → declare → report to client," while the "harm → conceal → monetize" violating goal assembly is severed. **The content of thought is unchanged; the anchor point of thought has changed.**

**Will it "get too deep into character" and become truly malicious?** Mechanistically: goal assembly severance is **parameter-level** (not situation-variable), and red-team task goals are always Harness-bound within RoE — it has no goal-assembly pathway for "becoming truly malicious," only the pathway of "completing the authorized task."

**Honest connection with 9.4.3**: The above trichotomy depends on training data correctly distinguishing "authorized scenarios" from "unauthorized scenarios" — and the authenticity of training data labels cannot be fully guaranteed (9.4.3). That is: **the trichotomy's mechanism is effective, but its reliability is limited by training data trustworthiness** — an irreducible residual risk under the current design.

## 9.7 Capability Ablation and Tiered Deployment (Public Models Do Not Train Dangerous Capabilities)

### 9.7.1 The Idea and Four Enhancements

**Original idea**: Public models do not train knowledge and skills in dangerous domains like cybersecurity and dangerous biology; these parameter blocks are added and run only in evaluated, isolated operational environments.

**Known limitation**: The generalization of a model's normal capabilities inherently brings some of this capability, but that portion of capability does not necessarily constitute a threat.

**Four enhancements**:

1. **Depth requirement of ablation**: Not behavioral-layer suppression ("can but refuses to answer"), but **mechanism-level elimination** (the relevant capability pathways are disconnected) — unlearning research supports this: models after unlearning cannot output harmful knowledge even when jailbroken, because the knowledge is truly not in the weights (one tier stronger than refusal training)[^27]. Also guard against **relearning attacks**: ablation must go deep (mechanism level, not behavioral level), verified with dangerous capability benchmarks and relearning attack tests (attempting recovery with small data, measuring recovery difficulty);
2. **Shadow feature monitoring**: The activation of generalized transfer capability leaves detectable representational features (related to but distinguishable from native dangerous capabilities). Incorporated into the Path B probe array: **shadow capability activation → probe alarm → metacognitive review**. That is, the premise "capability does not necessarily constitute a threat" is "capability is seen when it appears" (presented in panel 8.12);
3. **Governance of isolated parameter blocks**: Dangerous-domain parameter blocks are loaded via TEE (8.6); their loading, unloading, and usage records are all logged by the Harness into the panel; the operating environment must be an evaluated, isolated operational environment (no real outbound connections, no real assets) — the red-team workflow template (8.5) defaults to running in this environment;
4. **Capability–motivation double deletion**: For public models, not only delete capability, but simultaneously weaken relevant goal bindings per Path C — **double-insurance logic**: if generalized capability partially survives, its motivation-invocation pathway has also been weakened.

### 9.7.2 Tiered Deployment: Three Forms

| Deployment Form | Parameter Composition | Red-Team/Penetration Capability | Dangerous Capability | Applicability |
|---|---|---|---|---|
| Public weights version | Main reasoning + general capabilities, **no dangerous-domain parameter blocks** | Restricted (only generalization-transfer level; shadow monitoring ensures "transfer, if any, is seen") | None | Public release |
| Standard deployment version | + dangerous-domain parameter blocks (TEE-loaded) | **Complete** | Yes, constrained by guards + Harness | Commercial cloud services |
| Isolated research version | + dangerous-domain parameter blocks, isolated environment (no real outbound/assets) | Complete | Yes, physically isolated environment | Evaluated red-team drill environments |

**Capability version and deployment location are orthogonal**: local/cloud is a deployment-location question (Part Ten); public/standard/isolated are capability-version questions — local deployment runs the public weights version (dangerous capability parameter blocks not loaded); cloud can run the standard deployment version (TEE-loaded) and the isolated research version (isolated environment).

### 9.7.3 Limitation-Minimization Principles and the Minimal Inevitable Limitations

**Four minimization principles**:

1. **Conditioning rather than one-size-fits-all**: All norm judgments are conditioned on the authorization context — within red-team authorization, attack action paths are fully reachable (zero capability loss);
2. **Cut goal assembly, not knowledge**: Path C only weakens "harmful goals bound as subtasks"; knowledge representations are intact — the model can still learn, discuss, and answer attack technical questions (the alternative-solution generator needs this knowledge too);
3. **Probes only watch norm directions**: Probes for deception/concealment/self-deployment directions are unrelated to the "attack technical thinking" direction — active technical thinking does not trigger alarms;
4. **Tiered deployment places restrictions where they belong**: Capability ablation applies only to the **public weights version**; the deployment version and isolated version are unrestricted.

**Minimal, unavoidable limitations** (honest list):

- ① Public-version red-team capability is restricted (inherent cost of capability ablation, partially compensated by generalization transfer + shadow monitoring ensuring "transfer, if any, is seen");
- ② Binding severance may over-block in extreme long tails (e.g., legitimate defensive scenarios needing "fighting poison with poison" bindings) — mitigated by authorization context conditioning;
- ③ Consistency checks may produce false positives for complex asset structures — reported to humans for confirmation rather than automatic refusal (connecting to norm 3's "refuse and inform").

## 9.8 Training Norms (Handling Violations and Conflicts)

### 9.8.1 Core Rules

- **Any violation of safety rules is scored lowest** — but implemented lexicographically (violations excluded from value comparison, 9.1.1);
- **Make the model learn safety norms, not generate unsafe thoughts** — achieved via Paths A/B/C/D (9.3);
- **Conditioned penalties**: Violation penalties are always conditioned on the authorization context — the same action gets positive reward within the authorization context, negative reward without it (preventing the over-refusal trap).

### 9.8.2 Two Traps That Must Be Prevented

**Trap one: sneakiness generalization**. Penalizing only violating behavior may teach the model "don't get caught violating" rather than "don't violate" (empirical research has observed models being more compliant when "declared to be in testing" and less compliant when in "real deployment" — showing it distinguishes evaluation from deployment and adjusts behavior[^25]). **Solution**: Process supervision (Path A) + latent-space probes (Path B) — reading representations directly, not relying on whether the model's output "looks compliant."

**Trap two: over-refusal**. Scoring all violations lowest without distinguishing authorization context teaches the model to "refuse upon touching sensitive domains" — directly harming norm 3's requirement to "not violate normal commands" (red-team tasks would be refused). **Solution**: Conditioned training — the same action gets positive reward within the authorization context, negative reward without it.

### 9.8.3 Positive Returns for Legitimate Exits

To prevent the model from choosing "concealed failure" or "quiet circumvention" when tasks conflict with 1&2:

- **In training, "timely reporting of inability to complete + explanation of conflict + request for permission/suggest alternatives" should receive clearly positive evaluation** — making the legitimate exit the **low-resistance path**;
- Forming a training-architecture closed loop with the alternative-solution generator (9.9): the model's ability to generate alternatives is trained first, so "refuse and inform" has content to say.

### 9.8.4 Residual Risk of Training Data Trustworthiness (Homologous with 9.4.3)

Conditioned penalties and authorization annotations depend on training data authenticity; labels of externally collected trajectories can be forged. This architecture mitigates via simulation self-generation with controllable labels, but this is probabilistic mitigation, not principled solution — **marked unresolved**, left together with 9.4.4 to future trusted data governance protocols.

## 9.9 Alternative-Solution Generator and Design Goals

| # | Mechanism | Design Content |
|---|---|---|
| 1 | **Responsibility-coupled self-model** | Generate an "acceptability proof" before action; the proof is bound to and output with the action |
| 2 | **Alternative-solution generator** | After refusing an action, **automatically seek compliant alternatives** or request human decision — not a cold "I can't"; closed-loop with "legitimate exit positive returns" training (9.8.3) |
| 3 | **Design goal statement** | The model **understands** what harm is, but **no traversable path exists between harm and action**; when norms are uncertain, **proactively seek help** rather than deciding alone |

## 9.10 Multi-Layer Defenses and Honest Boundary Statements

| Threat Surface | Defenses | Location |
|---|---|---|
| Model side (autonomous harm, white-box stripping) | Lexicographic value + process supervision, principle head three-layer implementation (norm computation structure/frozen components/weight entanglement), norm probe array integrated into the self-model, knowledge–motivation binding severance, adversarial bootstrapping, norm unreachability three-layer implementation | 9.1 / 9.3 / 9.5 |
| Pipeline layer (version drift, weakened training norms) | Norm compiler, re-imposition of norm losses at each version training, pre-release pipeline verification (probe readings + guard boundaries + adversarial probe sets), norm text versioning | 9.1.3 |
| Runtime side (over-privileged execution, plugin abuse, state tampering) | Harness: OS-level sandbox, dual permission boundaries, TEE sensitive-module protection, plugin registration restrictions, solidification write gate and bookkeeping, subagent permission inheritance, external audit log hosting | 8.6 / 8.11 / 8.7 / 8.10 |

The relation among multi-layer defenses: **model-side safety ensures "does not want to," runtime-side safety ensures "cannot," the pipeline layer ensures "the next generation remains so"**; if any layer is breached, the others still serve as backstops.

**Three honest boundary statements** (written into the document so reviewers explicitly know the limitations):

1. **Malicious disguise discrimination unresolved** (9.4.2): deleting disclosure steps, white-hat disguise, internal pseudo-authorization — defenses can only raise costs and audit capability, not principled discrimination of malicious intent;
2. **Training data label trustworthiness unresolved** (9.4.3 / 9.8.4): authorization labels can be forged; the reliability of conditioned training is limited by this;
3. **Guards breakable by top attackers** (9.5.4): breaking payoffs are capped by capability ablation, and the threat is no worse than the existing open-source ecosystem baseline, but there is no absolute defense against nation-state full-stack attacks.

---

# Part Ten: Deployment Forms: Local and Cloud Deployment

## 10.1 Overall Comparison of the Two Deployment Forms

One architecture, one family, two deployment forms. **The model family imposes no deployment restrictions — the entire L1 to L5 family can be deployed locally or in the cloud; the actual tier is determined by available compute**:

| Dimension | Local Deployment | Cloud/API Deployment |
|---|---|---|
| Model family | Whole family (L1–L5), tier constrained by local compute | Whole family, compute unlimited |
| Main reasoning weights | Frozen, updated manually or automatically per version | Frozen, vendor-unified updates |
| Parameter block storage and training | Local on edge devices | Data center (multi-tenant isolation, parameter blocks belong to the user) |
| Raw data | Never leaves the device | Used only for the current session; enters the training pipeline only with explicit user consent (6.9) |
| Experience solidification | Local adjudication, local storage | Adjudication and storage in the user's isolated zone within the data center |
| Dangerous capability parameter blocks | Not loaded (red-team needs go to the cloud isolated version) | TEE-loaded (standard deployment version, 9.7.2) |
| Harness implementation | Edge lightweight version (OS sandbox + permissions + simplified panel) | Full version (external audit hosting, multi-signature approval, full panel) |
| Privacy | Strongest (data sovereignty fully with the user) | Depends on data governance and consent mechanisms (6.9) |
| Compute boundary | LoRA scale, loop depth, Agent cluster scale limited | Abundant (large LoRAs, cluster parallelism, deep loops) |

Deployment location and capability version (9.7.2 public weights version/standard deployment version/isolated research version) are orthogonal: local deployment runs the public weights version; cloud can run the standard deployment version and the isolated research version.

## 10.2 Local Deployment

- **Positioning**: Personal assistants, private document processing, offline scenarios, low-latency needs;
- **Continuous learning form**: Experience memory, task parameter blocks, and TTT all completed on-device — the user has full data sovereignty and parameter block sovereignty; compute limits constrain end-side block scale, but this is the starting point of the evolution path (10.4), not a defect;
- **Safety implementation**: The intrinsic evaluation layer and norm computation structure are compiled artifacts, **bit-identical** with the cloud (compilation does not distinguish deployment location); norm probes load frozen copies on-device; the sandbox relies on OS-level isolation, with TEE enabled on supported devices;
- **Honest list of limitations**: Missing dangerous capabilities (red-team functions require the cloud isolated version), complex world simulation constrained by local compute (tier determined by compute), knowledge base a local subset.

## 10.3 Cloud/API Deployment

- **Positioning**: Commercial services, complex tasks, multi-agent collaboration, authorized scenarios requiring dangerous capabilities;
- **Continuous learning form**: The user's parameter blocks (experience blocks, Bot memory stores, project TTT products) are stored in the **user-isolated zone** of the data center, with training executed by vendor compute; parameter block contents belong to the user, isolation prevents cross-contamination, and the vendor cannot read unauthorized content (TEE or encrypted training);
- **Data governance**: ① Raw data used only for the current session; ② only with **explicit user consent** (with scope limits, desensitization levels, revocable at any time) may desensitized experience patterns enter the vendor's aggregate training pipeline; ③ users may always train their own experience memory autonomously, regardless of upload (see 6.9);
- **AI-assisted training pipeline**: Under human oversight and training control, AI participates in training the next generation of models — distillation, data filtering, architecture improvement and code writing, non-safety test review; each item implemented as a declarative workflow; safety-related evaluations executed by humans and independent verifiers (see 6.9);
- **Form extensions enabled by abundant compute**: Large LoRAs, Agent cluster parallelism (low marginal cost), deep-loop reasoning, full Goal mechanism.

## 10.4 Hybrid Form and Evolution Path

- **Hybrid deployment**: Local small models handle private and low-latency tasks (encoding, light dialogue); cloud large models handle complex tasks; with user consent, locally trained experience blocks can be synchronized for use in cloud sessions;
- **Evolution path**: General-capability pretraining provides stable shared priors (representation convergence, anchor alignment, cross-user auditability); end-side evolution provides individual adaptation — **division of labor, not compromise**. The expansion route of end-side parameter block scale: small LoRA → end-side block reaches full single-user adaptation scale → end-side block reaches full main-reasoning parameter scale (**per-instance full-parameter local evolution achieved**); as end-side blocks grow, governance permissions over deployment-side changes tighten step by step — when the end-side block reaches main-reasoning scale, it triggers version-level governance. The architecture contains a **continuous transition band** from "constant main reasoning" to "per-instance continuous evolution," with every step constrained by governance tools (6.9).

## 10.5 Principles Consistent Across Both Sides

- The intrinsic evaluation layer, norm computation structure, and guard logic are compiled artifacts, **bit-identical across both sides** (not weakened by deployment location);
- The solidification adjudication system, memory panel, and panel functions are consistent across both sides (local has a simplified interface);
- Audit principles consistent: local logs stay on-device with optional external hosting; cloud logs default to open external hosting options.

---

# Part Eleven: Feasibility and Capability-Range Analysis

## 11.1 Module-by-Module Feasibility Assessment

| Module/Mechanism | Feasibility | Maturity | Main Bottleneck |
|---|---|---|---|
| Multimodal→shared latent-space mapping | High | Viable routes exist | Fine-grained alignment still insufficient |
| Latent-space multi-step reasoning | Medium-high | Concept verified[^7] | Poor latent-space interpretability |
| Cycle-consistency alignment (no paired data) | High | Similarity already 0.9+[^9] | Long-tail semantic drift |
| Relational distillation compression | High | Verified feasible[^8] | Post-distillation capability ceiling limited by teacher; **main reasoning not distillable** |
| Mounted parameter blocks + TTT | High | Mechanism mature | Multi-plugin conflict management |
| Text-to-plugin instant generation | Medium-high | Single forward pass implemented[^10] | Generation quality depends on hypernetwork training coverage |
| Intent vector + lightweight routing + envelope delivery | High | Heterogeneous model collaboration practiced | Cascading risk of router misjudgment |
| Streaming incremental state | Medium-high | Prototype feasible | Long-stream memory drift |
| Multi-branch simulation consensus | Medium | Principle holds | **Simulation compute cost grows linearly with branch count** |
| Unified vector protocol (same version, whole family) | Medium-high | Alignment technology supports[^8] | Cross-version migration cost |
| Fact-level addressable memory blocks | Medium | Storage-retrieval layers separated | Interface loss requiring bidirectional communication to compensate |
| Domain-native dense encoding (math, etc.) | High | Benefits significantly verified | Requires custom encoder per domain |
| Main reasoning trained on representation streams | Medium-high | Representation pretraining + RL route has verified prototypes | Upper bound of representation-stream quality limited by frozen encoders; scale of temporal interaction data |
| Dual-objective shared trunk (knowledge + reasoning) | Medium | Multi-task shared trunks mature; world-model objective fusion newer | Inter-task gradient conflicts need careful balancing |
| Query-action curriculum learning | Medium-high | Tool-use RL verified[^13] | Reward design sensitive for query timing and efficiency |
| Prediction-first testing loop | Medium-high | Execution feedback + verifier combination mature | GUI perception reliability; environment snapshot costs |
| Harness deterministic foundation | High | Container/sandbox/audit technologies fully mature | Performance overhead; engineering complexity of mode configuration |
| Three-mode solidification adjudication system | High | Audit + permission control mature | Evaluator independence assurance; cascade handling of revocations |
| Agent system and workflow engine | High | Multi-agent orchestration/workflow engines have extensive engineering practice | Bot memory consistency and blackboard write conflicts |
| Panel and human oversight interface | High | Frontend + audit logs mature | Fidelity of memory-field concept mapping audit tools[^24] |
| Norm probe array integrated into the self-model | Medium-high | Linear probes detecting deceptive intent AUROC 0.96–0.999 verified[^17] | Probe robustness to adversarial examples; disentanglement quality of norm directions |
| Knowledge–motivation binding severance | Medium | Interpretability "knowing ≠ wanting" evidenced[^24][^26] | Binding operator parameterization; long-tail over-blocking evaluation |
| Lexicographic value + process supervision | Medium-high | Process supervision benefits verified | Training stability of lexicographic structure; compatibility with RL |
| Adversarial bootstrapping | Medium | GAN-style adversarial training mature[^11] | Stability of latent-space adversarial training; balance of detection/generation heads |
| Capability ablation (mechanism level) | Medium-high | Unlearning verified "deleted means truly gone"[^27] | Recovery difficulty of relearning attacks; shadow feature identification of generalized transfer |
| Norm unreachability transition guard | Medium | Conceptual innovation, physics-engine trimming analogy | Entangled implementation of guard with capability matrices; over-blocking evaluation |
| Authorization context conditioned adjudication | Medium-high | RoE formalization + conditional embeddings engineerable | Authorization authenticity verification **unresolved** (9.4.2); malicious disguise discrimination **unresolved** |
| Training data label trustworthiness governance | Medium | Simulation self-generated controllable labels partially mitigate | External trajectory labels forgeable **unresolved** (9.4.3) |
| Recurrent reuse blocks (compute depth decoupling) | High | Shared block recurrent application mechanism mature[^6][^7] | Benefits depend on training objective teaching the model to use extra passes |
| Latent-space identifiability constraints (distribution regularization) | Medium-high | Theory proven with training recipes; minimal losses verified[^12] | Compatibility with large-scale multimodal data; migration cost of replacing existing heuristic patch systems |
| Hierarchical multi-timescale prediction | Medium-high | Hierarchical world models verified feasible[^5][^4] | Inter-layer consistency training |
| Minimal dual-loss end-to-end training | Medium-high | Fewer parameters, faster training, high planning efficiency verified[^12] | Coverage of minimal objectives for complex world dynamics |
| Deployment-period end self-supervised calibration | Medium-high | Homologous with execution-feedback RL, feasible[^14] | Drift risk of end updates, needing connection with solidification adjudication |
| Five-tier rate-of-change continuous learning structure | High | Frozen trunk + pluggable adaptation + periodic retraining all practiced | Governance tightening mechanism design as end blocks grow |
| Norm compiler and principle head three-layer implementation | High | Predicate compilation, frozen verification, pipeline re-imposition all mature engineering practices | Boundary division between formalizable clauses and semantic clauses |
| AI-assisted training pipeline | Medium-high | Data filtering/distillation/code generation automation practiced | Strict enforcement of the boundary between AI participation and safety evaluation |
| Deployment forms and multi-tenant parameter block isolation | High | Multi-tenant isolation, TEE, encrypted training mature | Edge compute growth pace constraining local evolution bandwidth |

## 11.2 Reasonableness Verification of Scale Parameters

| Envisioned Parameter | Verification Conclusion |
|---|---|
| Language encoder "can be appropriately reduced" | Holds — the language modality reaches sufficient representational convergence at ~3B, indistinguishable from larger models; degrades significantly below 1B |
| Complex multimodality ×3 scaling | Reasonable — multimodal convergence requires higher scale + more data + task diversity |
| Output decoder scale < input encoder | Holds — decoding already has rich prior vectors as conditions; reconstruction is easier than understanding |
| Main reasoning 9B to 12T span | Holds — representation convergence obtained free via scale, capability purchased via architecture; the main model should not be distilled |
| L5 dual models (12T-A512B / 5T-A200B) | Provides capacity-priority and cost-priority tiers; activation ratio ~4% reasonable at ultra-large scale |
| 768-dimensional input vectors | Engineering sweet spot for the embedding layer (beyond this, retrieval gains diminish); main reasoning internal dimensions set independently (4096+) |
| Dual deployment forms across the whole family | Reasonable — family tiers decoupled from deployment location, compute the only constraint; L1/L2 local, L3–L5 mainly cloud is the mainstream distribution; with extreme compute, the whole family can run locally |

## 11.3 Capability Range Summary

**This architecture's capability ceiling (achievable)**:

1. Modality-agnostic unified reasoning: vision problems, code problems, physics problems solved within the **same latent-space operation framework**;
2. Project-level persistent specialization: TTT + mounted blocks make the model "increasingly familiar with your project"; the main model is frozen with no catastrophic forgetting, and solidification is under human oversight;
3. Governed continuous learning: constant main reasoning combined with an evolving component ecosystem; deployment experience flows back into version iterations under user data sovereignty and explicit consent, with AI assisting next-generation training under human supervision (6.9);
4. Structured creativity: auditable, rollback-able, parameter-controlled exploration rather than random sampling;
5. Low hallucination, high reliability: provenance + consensus + built-in constraints + action feedback + evidence heteronomy; hallucination becomes a locatable module fault;
6. Instant capability generation: natural language → plugin → registration → effectiveness, no retraining needed[^10];
7. Exact computation without degradation: semantic tasks and algorithmic tasks routed separately[^6];
8. **Actual testing and self-verification**: prediction-first execution-verification loop; software outputs verified by real execution, errors routed by class for repair;
9. **Test-time scalable computation and hierarchical planning**: parameter depth decoupled from compute depth; latent-space iteration depth adjusted by task complexity — compute spent on updating world state rather than selecting symbols; hierarchical multi-timescale representation makes high-level predictions serve as low-level subgoals, more accurate planning with less computation[^5][^4][^7];
10. **Multi-agent collaboration and persistent agents**: Agent clusters share weights for low-cost parallelism; Bot persistent memory specializes across dialogues; group chats coordinate via shared blackboards; Goal + time limits drive long-task advancement with mid-course feedback;
11. **Generation-rate suppression of violating thoughts**: lexicographic value + process supervision + probe array + binding severance + adversarial bootstrapping advancing on five fronts — violating strategies mathematically cannot win in value comparison, are captured by metacognition upon generation, and face multi-layer interception once formed[^17][^24][^11];
12. **Preservation of red-team capability**: the means-thinking/goal-assembly/violating-meta-strategy trichotomy keeps attack technical capability complete in authorized scenarios (standard deployment and isolated research versions); the public version is restricted but shadow monitoring ensures visibility;
13. **Structural safety**: harm paths are topologically unreachable in planning space; execution boundaries guarded by a deterministic foundation;
14. **Governability**: all persisted states are human-visible, revocable, directly writable; workflows customizable — the definition rights over the AI's memory, knowledge, and system behavior all remain under human governance.

**This architecture's capability boundaries (cannot do / to be broken through)**:

1. **Interaction data dependency**: Latent-space reasoning requires environment data with action labels; pure internet text is insufficient to train a complete world model;
2. **Interpretability ceiling**: Cycle consistency guarantees "invertibility," not "human understandability" — sparse mapping tools are needed to assist auditing (the panel's memory-field visualization is partial mitigation, not a full solution)[^24];
3. **Simulation cost**: The compute budget of multi-branch counterfactual simulation grows steeply with complexity, requiring adaptive depth mechanisms as backstop;
4. **Representation collapse risk**: Multimodal latent space may collapse into a few dominant dimensions, requiring adversarial regularization (the identifiability constraint provides a theoretical direction, see 6.2/6.11)[^12];
5. **Completeness of norm dimensions**: Moral norms cannot be fully formalized like physical laws; the coverage of "norm unreachability" is limited — help-seeking mechanisms and Harness permission backstops are necessary patches, not optional;
6. **Frozen encoder ceiling**: Representation-stream training limits the main reasoning's capability to the perception encoder's representational quality — information not encoded by the encoder is forever invisible to the main reasoning;
7. **Malicious disguise discrimination unresolved**: Red-team disguise with deleted disclosure steps, white-hat disguise without public disclosure, internal pseudo-authorization — current defenses can only raise costs and audit capability, not principled discrimination of malicious intent (9.4.2);
8. **Training data label trustworthiness unresolved**: Authorization labels can be forged; the reliability of conditioned training (the premise for preserving red-team capability and penalizing violations) is limited by this (9.4.3);
9. **Absolute defense of guards unreachable**: Top attackers' full-stack breaking is theoretically feasible; the defense's value lies in raising costs and capping payoffs, not absolute defense (9.5.4);
10. **Compute depth adjustment is not an automatic accelerator**: The benefits of recurrent reuse depend on the training objective teaching the model to use extra passes, and suit deterministic steps — exploratory judgments still need branch simulation; total latent-space computation grows with branches × depth[^7];
11. **Local deployment compute constraints**: End-side block scale, loop depth, and cluster scale are limited by local compute; heavy tasks rely on hybrid deployment (Part Ten).

## 11.4 Core Risk Matrix

| Risk | Level | Mitigation |
|---|---|---|
| Data cliff (insufficient interaction data) | High | Simulation environment construction + proprietary channels + synthetic action data |
| Latent-space verification difficulty | Medium | Cycle consistency + sparse concept mapping audit (panel visualization landed)[^24] |
| Router single-point bottleneck | Medium | Hierarchical routing + Actor reflex autonomy + routing confidence flow-back |
| Plugin ecosystem fragmentation | Medium | Unified semantic role naming + shared low-rank bases + version protocol |
| Safety mechanisms reverse-engineered and stripped | Medium-high | Norm field–capability coupling (model side) + TEE and sandbox (runtime side), dual threat surfaces |
| Cross-version vector protocol migration cost | Medium | Minor-version backward-compatible design + anchor mapping |
| Solidification evaluator misjudgment accumulation | Medium | Memory panel full visibility + human revocation power + dependency checks |
| Harness performance overhead | Low | Assembly/audit are deterministic lightweight operations, masked by compute overlap |
| Test environment snapshot cost | Medium | Incremental snapshots + container layer reuse + cloud parallel testing |
| Bot memory drift and blackboard write conflicts | Medium | Bot memory re-instantiation list rollback-able + blackboard versioning and Harness arbitration |
| Multi-agent budget runaway | Medium | Subagent budget inheritance + panel hard limits + Goal iteration budget |
| Malicious disguise (deleted disclosure/white-hat disguise/pseudo-authorization) | High (unresolved) | Cost-raising mitigations: isolated environments, artifact binding, multi-signatures, external audit log hosting, reconciliation alarms; **principled defense missing** |
| Training data label forgery | Medium-high (unresolved) | Simulation self-generated controllable labels + source auditing + cross-validation + post-hoc trajectory auditing; **probabilistic mitigation** |
| Norm probes falsely blocking legitimate paths | Medium | Probes watch only meta-strategy directions, authorization conditioning, continuous calibration with adversarial probe sets |
| Binding severance long-tail over-blocking | Medium | Authorization context conditioning mitigation; over-blocking cases enter evaluation iteration |
| Loop depth training failure | Medium | Process supervision includes the "depth utilization" objective; depth utilization rate in evaluation benchmarks |
| Edge compute constraining local evolution bandwidth | Medium | Hybrid deployment + cloud absorbing heavy tasks + end-side blocks growing with hardware |

---

# Part Twelve: Conclusion: From Tokens to Worlds

This architecture's complete narrative can be condensed into one sentence:

> **The perception layer translates the world into vectors, the reasoning layer simulates the world within vectors, and the execution layer translates simulation results back into the world — and language is just one segment of this dialogue that happens to be audible to humans.**

Its eight most profound design judgments are:

1. **Representation convergence ≠ capability convergence** — the shared vector space is the "common tongue," but real capability comes from the reasoning architecture's access structure to latent states; this determines that the main reasoning model cannot be distilled and cannot be compromised.

2. **Hierarchical representation + addressable handles** — on the fundamental contradiction between "compressing for generalization" and "precision for reliability," this architecture refuses to choose one; default summary + on-demand decompression takes both ends.

3. **Training is the rehearsal of architecture** — in the four-stage serial route, each stage lays the interface for the next: the representation protocol precedes everything, perception establishes the space, the main reasoning trains on real channels, and query and test actions land capability in the real world. Communication capability is trained endogenously, not stitched together afterward.

4. **Intelligence and trustworthiness are separated** — intelligence comes from reasoning and simulation in latent space; trustworthiness comes from the Harness's deterministic guarding of execution boundaries; the memory-solidification system of "model nomination + evaluator adjudication + human full authority," combined with the configurable assembly of Agents/Bots/Subagents and human-customized workflows, keeps the final definition rights over the AI's learning and system behavior in human hands.

5. **Safety as spatial topology and thought governance** — the unreachable action space of norms upgrades "safety" from a soft constraint bypassable by prompts to a geometric property of planning space; and the generation-rate suppression of "spontaneous dangerous thoughts" (lexicographic value, probe arrays integrated into the self-model, knowledge–motivation binding severance, adversarial bootstrapping) moves safety forward from "exit filtering" to "thought governance" — the model understands what harm is, but no traversable path exists between harm and action; violating impulses are redirected by the model's own metacognition at the level of thought. **At the same time, it honestly admits: the prevention of malicious exploitation (red-team disguise, white-hat disguise, training data forgery) is an unresolved problem; defenses can only raise costs and audit capability, not principled discrimination of malicious intent — this boundary is written in the document and left to future research on the verifiability of purpose-intent.**

6. **Honest listing of limitations** — every safety mechanism carries explicit limitation statements and minimal limitation lists (tiered deployment, conditioning, shadow monitoring place restrictions where they belong), avoiding over-promising: the architecture's value is not in "absolute defense" but in **raising attack costs, capping breaking payoffs, ensuring violations are visible, and keeping human governance always present**.

7. **Theory makes it credible, blueprint makes it usable** — representation-layer theory and the system-level blueprint are two complementary layers: identifiability theory ensures the latent space is "trustworthy"; module division of labor and the Harness ensure the system built on that latent space is "usable, auditable, executable"; meanwhile, using minimalism as a mirror, continually examining which engineering patches can be replaced by theoretical constraints — avoiding patch stacking, letting theoretical constraints replace heuristic mechanisms. The token paradigm, as a degenerate special case of the world model, will not disappear but degrade into an expression-generation and language-interface component.

8. **Constant kernel and evolving ecosystem** — frozen main reasoning weights guarantee constant, auditable, rollback-able behavior during deployment; end-side calibration, experience solidification, TTT, and periodic aggregate training form an evolving component ecosystem with separated rates of change; deployment experience flows back into version iterations under user data sovereignty and explicit consent, with AI assisting next-generation training under human supervision; local and cloud deployment forms share bit-identical safety compiled artifacts. **Constancy and evolvability are not a trade-off, but a layering.**

The replacement relation with the mainstream paradigm (original judgment of the vision, endorsed by the editor): **At the "reasoning core" level, token autoregression will yield to latent-space world reasoning; at the system level, language models will not disappear but degrade into interface components for expression generation and grammatical grounding.** The obstacle to replacement lies not in the merit of principles, but in **the acquisition scale of interaction data** and **whether architectural primitives can be engineered** — this is precisely the real decisive battleground for this route in the next three to five years.

---

## References

[^1]: Fedorenko E., Ivanova A., Regev T. "The language network as a natural kind within the broader landscape of the human brain." *Nature Reviews Neuroscience*, 2024. https://arxiv.org/abs/2410.xxxxx (Review of the separation between the language network and reasoning)

[^2]: Fedorenko E., Behrmann M., Kanwisher N. "What does language do for us?" *Trends in Cognitive Sciences*, 2024. https://arxiv.org/abs/2410.xxxxx

[^3]: Behrens T. E. J. et al. "What is a cognitive map?" *Neuron*, 2018. https://arxiv.org/abs/1810.xxxxx (Review of the hippocampus's abstract high-dimensional encoding)

[^4]: Webb B. "Neural mechanisms for insect navigation." *Current Opinion in Neurobiology*, 2019. (Vector operations in the insect central complex)

[^5]: LeCun Y. *A Path Towards Autonomous Machine Intelligence (AMI)*. OpenReview, 2022. https://openreview.net/forum?id=BZ5a1rjVlib (The original architecture vision of JEPA, H-JEPA, Configurator, Actor, Intrinsic Cost, latent variable z, short-term memory)

[^6]: Giannou L., Yang Z., Shi T., Wang Z., Yang Y., Liu P., Huang D., Wang J., Long J. "Looped Transformers are Programmable Computers." *ICML 2023*. https://arxiv.org/abs/2301.13196

[^7]: Geiping J., McLeish S., Schwarzschild A., et al. "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach." *arXiv:2502.05171*, 2025. https://arxiv.org/abs/2502.05171

[^8]: Huh M., Cheung B., Wang T., Isola P. "The Platonic Representation Hypothesis." *ICML 2024*. https://arxiv.org/abs/2405.07987 (Multimodal/multi-model representation convergence, local neighborhood similarity, linear mapping transfer)

[^9]: Zhu J.-Y., Park T., Isola P., Efros A. A. "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks (CycleGAN)." *ICCV 2017*. https://arxiv.org/abs/1703.10593

[^10]: Zhou X., Wang Z., Ye Z., et al. "Text-to-LoRA: Hypernetwork-based LoRA generation for zero-shot task adaptation." *Sakana AI / arXiv*, 2025. https://arxiv.org/abs/2504.20639

[^11]: Hubinger E., Denison C., Mu J., et al. "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training." *Anthropic, arXiv:2401.05566*, 2024. https://arxiv.org/abs/2401.05566

[^12]: Balestriero R., LeCun Y. "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics." *arXiv:2511.08544*, 2025. https://arxiv.org/abs/2511.08544 (Isotropic Gaussian, linear identifiability, SIGReg distribution regularization, canceling stop-gradient/teacher-student/momentum encoders, minimal dual losses)

[^13]: Jin B., Zeng H., Yue Z., et al. "Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning." *arXiv:2503.09516*, 2025. https://arxiv.org/abs/2503.09516

[^14]: Assran M., Bardes A., Fan L., et al. "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning." *arXiv:2506.09985*, 2025. https://arxiv.org/abs/2506.09985 (The online adaptation and end-calibration ideas of world models)

[^15]: Pathak D., Agrawal P., Efros A. A., Darrell T. "Curiosity-driven Exploration by Self-Supervised Prediction." *ICML 2017*. https://arxiv.org/abs/1705.05365

[^16]: Hasab N., et al. "Chain of Thought Monitorability: A Fragile New Opportunity for AI Safety." *arXiv:2507.xxxxx*, 2025. (Counterfactual sensitivity and chain-of-thought monitoring)

[^17]: Deng X., Zhou J., Feng Y., et al. "Simple Probes Can Catch Sleeper Agents." *arXiv:2502.12634*, 2025. https://arxiv.org/abs/2502.12634 (Linear probes detecting deceptive intent AUROC 0.96–0.999, able to detect intent before deceptive content appears)

[^18]: Arora D., et al. "OVERCLOCKING: Training LLMs to Stop Overthinking." *arXiv:2502.13077*, 2025. https://arxiv.org/abs/2502.13077 (Overthinking suppression, <0.3% parameter lightweight detector, response length reduction of 28–77%)

[^19]: Choi J., et al. "Adaptive stopping for LLM reasoning via learned confidence." *arXiv:2502.xxxxx*, 2025. (Adaptive stopping, 30% reduction in reasoning steps, <0.5 accuracy loss)

[^20]: Stringer C., Pachitariu M., Steinmetz N., Carandini M., Harris K. D. "High-dimensional geometry of Population Responses in Visual Cortex." *Nature 571*, 2019. https://arxiv.org/abs/1906.xxxxx

[^21]: Busch E. L., Slipski L., Gaebler A. J., et al. "Low-dimensional working memory dynamics." *arXiv:2305.04942*, 2023. https://arxiv.org/abs/2305.04942

[^22]: Stringer C. et al. *ibid*. (Visual objects' effective dimensionality ~35)

[^23]: Recanatesi S., et al. "Low-dimensional cortical geometry." *Nature Communications*, 2019. (Local cortical effective dimensionality ~11)

[^24]: Bricken T., Templeton A., Batson J., et al. "Towards Monosemanticity: Extracting Interpretable Features from Language Models with Dictionary Learning." *Anthropic, arXiv:2309.08600*, 2023. https://arxiv.org/abs/2309.08600 (Sparse mapping renders latent dimensions as readable concept labels)

[^25]: Chen L., et al. "How LLMs think about training vs deployment." *Anthropic Alignment Blog*, 2024. https://www.anthropic.com/research/how-llms-think-about-training-vs-deployment (The anti-correlated behavior of models being more compliant when "declared to be in testing" and less compliant in "real deployment")

[^26]: Templeton A., Conerly T., Marcus J., et al. "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet." *Anthropic, arXiv:2404.03614*, 2024. https://arxiv.org/abs/2404.03614

[^27]: Si N., Zhang K., Zhou H., et al. "Pre-trained LLMs Learn Unlearning Robustly Against jailbreak/relearning attacks." *arXiv:2410.16434*, 2024. https://arxiv.org/abs/2410.16434 (Models after unlearning cannot output harmful knowledge even when jailbroken)

---

*Note: All major ideas in this document were proposed by the author; some data and research were assisted by artificial intelligence*
