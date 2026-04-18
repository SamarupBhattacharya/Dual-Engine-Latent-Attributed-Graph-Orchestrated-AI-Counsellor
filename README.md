# 🌊 DELTA-LAGO — Dual-Engine Latent-Attributed Graph Orchestrated AI Counsellor

**OpenAImer Competition — Track B: AI in Mental Health and Emotional Support**

DELTA-LAGO is a clinical-grade conversational AI built for the OpenAImer competition. It moves well beyond standard RAG by constructing a **living, weighted knowledge graph of the user's psychological state** that evolves turn by turn — detecting implicit distress, tracking emotional entities, resolving coreferences, and generating hyper-personalized counsellor responses with zero generic fallbacks.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Pipeline Walkthrough](#pipeline-walkthrough)
  - [Phase 1 — Semantic Encoding (CPU)](#phase-1--semantic-encoding-cpu)
  - [Phase 2 — Dynamic Prompt Assembly](#phase-2--dynamic-prompt-assembly)
  - [Phase 3 and 4 — Signal Extraction and LAKG Memory](#phase-3-and-4--signal-extraction-and-lakg-memory)
  - [Phase 5 — Concurrent Generation and Validation](#phase-5--concurrent-generation-and-validation)
- [Key Components](#key-components)
- [LAKG Graph Hyperparameters](#lakg-graph-hyperparameters)
- [Hardware Architecture](#hardware-architecture)
- [Gradio Interface](#gradio-interface)
- [Setup and Installation](#setup-and-installation)
- [Running on Kaggle](#running-on-kaggle)
- [Track B Judging Criteria Alignment](#track-b-judging-criteria-alignment)

---

## Architecture Overview

```
User Message
     │
     ▼
┌────────────────────────────────────────────────────────────────┐
│               DELTA-LAGO  ConversationPipeline                 │
│                                                                │
│  ┌───────────────────┐         ┌──────────────────────────┐   │
│  │   SemanticEngine  │ (CPU)   │       LAKG Graph         │   │
│  │  all-MiniLM-L6-v2 │────────▶│  Nodes · Edges · Memory  │   │
│  │  384-dim vectors  │         │  EMA decay · pruning     │   │
│  └───────────────────┘         └────────────┬─────────────┘   │
│                                             │                  │
│            ┌────────────────────────────────┘                  │
│            │  semantic_search() → triplets + facts             │
│            ▼                                                   │
│  ┌──────────────────────────┐                                  │
│  │      VoiceProfiler       │ ← avg word-length analysis       │
│  └──────────┬───────────────┘                                  │
│             ▼                                                   │
│  ┌──────────────────────────┐                                  │
│  │      PromptBuilder       │ ← LAKG delta, context, facts,    │
│  │  dynamic clinical prompt │   history, voice profile         │
│  └──────────┬───────────────┘                                  │
│             │                                                   │
│   ┌─────────┴────────────────────────┐  ThreadPoolExecutor     │
│   │                                  │                         │
│   ▼  GPU 1                           ▼  GPU 0 via Ollama       │
│  ButterflyGemma               LlamaExtractor                   │
│  gemma-4-e2b-it               llama3.2:1b                      │
│  generation (T=0.7)           extraction (T=0.0, JSON)         │
│   │                                  │                         │
│   ▼                                  ▼                         │
│  raw_response              ExtractionResult                    │
│   │                        (emotions, entities, distress,      │
│   ▼                         sarcasm_flag, facts, ...)          │
│  ResponseValidator                   │                         │
│   │                                  ▼                         │
│   ▼                           LAKG.ingest()                    │
│  final_response               node/edge update, EMA, decay     │
│   │                                  │                         │
│   └──────────┬───────────────────────┘                         │
│              ▼                                                  │
│        save_visualization() → NetworkX PNG                     │
└────────────────────────────────────────────────────────────────┘
     │
     ▼
Gradio UI → { response, distress score, top nodes, delta JSON, graph PNG }
```

---

## Pipeline Walkthrough

### Phase 1 — Semantic Encoding (CPU)

The `SemanticEngine` runs `all-MiniLM-L6-v2` entirely on CPU. This is a deliberate architectural constraint: keeping the embedding model off the GPU guarantees 100% of VRAM on both GPU 0 and GPU 1 is available for the heavy generation and extraction models.

Every piece of text in the system — user messages, factual memory entries, emotional edge triplets — is encoded into a **384-dimensional tensor** before storage. Retrieval is purely cosine-similarity-based with no external vector database required.

### Phase 2 — Dynamic Prompt Assembly

Rather than a static system prompt, `PromptBuilder` constructs a fully contextualised clinical payload on every single turn, injecting six sections:

- The **Voice Profile** (communication style from `VoiceProfiler`).
- The **LAKG Recent Delta** — a serialized snapshot of active emotional nodes and the current distress score.
- **Deep Emotional Context** — semantic edge triplets retrieved from the graph (e.g., *"The user feels sadness regarding the connection between their work and their family"*).
- **Episodic Factual Memory** — hard biographical facts retrieved by cosine similarity.
- **Recent Conversation History** — last 6 turns verbatim.
- **Hardcoded clinical constraints** — no clichés, no breaking character, exactly one question per response, actionable specificity over platitudes.

### Phase 3 and 4 — Signal Extraction and LAKG Memory

On every user turn, `LlamaExtractor` (`llama3.2:1b` via Ollama on GPU 0) parses the raw message at `temperature=0.0` into a strict JSON schema:

```json
{
  "emotions": ["sadness", "guilt"],
  "entities": ["family", "exams"],
  "named_entities": [{"surface": "mum", "canonical": "mother", "domain": "family"}],
  "coreferences": [{"pronoun": "she", "resolves_to": "mother"}],
  "distress_score": 0.74,
  "implicit_needs": ["validation", "reduced isolation"],
  "sarcasm_flag": false,
  "factual_observations": ["The user's exams did not go well this semester."]
}
```

Sarcasm detection is rule-reinforced in the extractor's system prompt: messages containing minimisers like *"whatever"*, *"it is what it is"*, or *"I don't want to talk about it"* force `sarcasm_flag: true`.

This `ExtractionResult` is fed into `LAKG.ingest()`, which updates the graph under a `threading.Lock()` to prevent race conditions:

- **Semantic Entity Resolution** — new entities are compared against existing nodes via cosine similarity (threshold `0.82`). Near-duplicates are merged rather than creating noise.
- **EMA Weight Update** — `new_weight = ALPHA × new_distress + (1 − ALPHA) × old_weight`.
- **Passive Decay** — entities not mentioned for `DECAY_WINDOW` turns lose `DECAY_RATE` (15%) weight per turn; nodes below `MIN_WEIGHT` (0.05) are pruned.
- **Edge Formation** — if two nodes both exceed `EDGE_THRESHOLD` simultaneously, a structural edge is formed between them with a synthesised `triplet_text` encoded for retrieval.

### Phase 5 — Concurrent Generation and Validation

`ConversationPipeline.turn()` fires two threads simultaneously via `ThreadPoolExecutor(max_workers=2)`:

- **Thread A (GPU 1):** `ButterflyGemma.respond(prompt)` — generates the counsellor response.
- **Thread B (GPU 0):** `LAKG.ingest(user_input)` — updates the knowledge graph in parallel.

The response from Thread A passes through `ResponseValidator`, which scans for generic fallbacks and requests regeneration if found. The graph visualization from Thread B is saved as a timestamped PNG (`live_graph_T{turn}_{timestamp}.png`) and streamed into the Gradio UI. Both threads resolve before the turn function returns.

---

## Key Components

### SemanticEngine

Runs exclusively on CPU. Exposes `encode(text)` → 384-dim tensor and `compute_similarity(vec1, vec2)` → float. A `None`-safe failsafe returns `0.0` if an embedding is missing, preventing downstream pipeline crashes.

### LlamaExtractor / GemmaExtractor

`LlamaExtractor` calls `llama3.2:1b` via the Ollama HTTP API at `http://localhost:11434`. It verifies the Ollama connection on initialisation and retries with backoff. Responses are parsed as strict JSON into `ExtractionResult` dataclasses with regex-based cleanup for malformed outputs. Running at `temperature=0.0` makes extraction fully deterministic.

### LAKG — Latent-Attributed Knowledge Graph

The core memory engine, backed by two parallel data structures:

**`nodes: dict[str, Node]`** — each node holds `entity` (canonical label), `weight` (EMA-smoothed salience), `peak_distress`, `last_turn`, and a 384-dim `embedding`.

**`edges: list[Edge]`** — each edge holds `source`, `target`, a synthesised `triplet_text`, and its `vector` embedding for retrieval.

**`factual_memory: list[dict]`** — flat episodic store of hard biographical facts with their tensors.

The `semantic_search(query, top_k=3)` method implements a **"shotgun" retrieval strategy**: the query is split sentence-by-sentence before embedding to prevent **vector dilution** — the semantic drift that occurs when long queries are encoded as single averaged vectors. Results from the factual store (threshold `0.15`) and edge triplets (threshold `0.20`) are merged and deduplicated.

`phi_serialize("delta")` compresses the current graph state into a lightweight string injected into every generation prompt.

`save_visualization()` renders the live knowledge graph using NetworkX + Matplotlib inside the thread lock, then calls `plt.clf()` and `plt.close('all')` before saving — a critical fix for Gradio's Matplotlib caching bug that would otherwise serve stale graph images.

### VoiceProfiler

Analyses the average word length of the user's last 6 turns every 4 turns:

| Avg words/turn | Classification |
|---|---|
| < 5 | Brief, withdrawn — potentially highly depressed or resistant |
| 5 – 30 | Conversational, standard engagement |
| > 30 | Ruminative, tangential — highly anxious or overwhelmed |

The profile is injected into the prompt, directing the generator's clinical approach and response length.

### PromptBuilder

Assembles the full clinical context string each turn from the six sections described in Phase 2. The baked-in system prompt (`SYSTEM_CACHE_PROMPT`) enforces: no clichés, no fourth-wall-breaking references to "LAKG" or "entities", exactly one question, under 3 sentences unless the voice profile calls for more, and always actionable advice.

### ButterflyGemma (Generator)

`gemma-4-e2b-it` loaded via HuggingFace Transformers with `device_map={'': 1}` (GPU 1 exclusively). Generation uses `temperature=0.7` for clinical warmth and `repetition_penalty=1.15` to prevent the model from parroting the user's own words back to them. Output is capped at 300 tokens to enforce concision.

### ResponseValidator

A post-generation filter that scans the raw response for a blacklist of generic phrases ("I understand how you feel", "I'm here for you", "That must be difficult", etc.). If detected, it re-prompts the generator with an explicit correction instruction. Returns `(final_response, was_corrected: bool)`.

### ConversationPipeline

The top-level orchestrator. On `__init__`, it warms both LLMs with a dummy inference pass to eliminate cold-start latency during the live demo. Exposes `turn(user_input)` → rich dict and `print_turn(user_input)` → CLI output.

The `reset_all()` function wipes conversation history, graph nodes, edges, and factual memory — but does **not** reload the models — keeping GPU warmup overhead only at first launch.

---

## LAKG Graph Hyperparameters

| Constant | Value | Effect |
|---|---|---|
| `ALPHA` | `0.7` | EMA smoothing — new distress carries 70% weight vs. 30% historical |
| `DECAY_WINDOW` | `5 turns` | Grace period before an unmentioned node starts losing weight |
| `DECAY_RATE` | `0.15` | 15% weight reduction per turn after the grace period expires |
| `MIN_WEIGHT` | `0.05` | Pruning floor — nodes below this are removed from active memory |
| `EDGE_THRESHOLD` | `0.10` | Minimum simultaneous weight required to form a structural edge |
| Entity merge threshold | `0.82` | Cosine similarity above which two entity strings are treated as duplicates |
| Fact retrieval threshold | `0.15` | Minimum similarity to surface a fact from episodic memory |
| Edge retrieval threshold | `0.20` | Minimum similarity to surface a triplet from graph memory |

---

## Hardware Architecture

| Component | Device | Model | Role |
|---|---|---|---|
| `SemanticEngine` | CPU | `all-MiniLM-L6-v2` | Embeds all text — zero VRAM cost |
| `LlamaExtractor` | GPU 0 (Ollama) | `llama3.2:1b` | Deterministic JSON signal extraction, T=0.0 |
| `ButterflyGemma` | GPU 1 (HuggingFace) | `gemma-4-e2b-it` | Empathetic response generation, T=0.7 |

The dual-GPU split is a strict architectural requirement. Both tasks fire simultaneously in separate threads, eliminating the sequential bottleneck that would otherwise double per-turn latency.

---

## Gradio Interface

The `gr.Blocks` interface (Soft theme) is split into two columns:

**Left column** — the conversation:
- `Chatbot` (600px) showing the counsellor dialogue.
- `User Input` textbox with Enter-to-submit.
- A live thinking stopwatch rendered directly in the chat bubble while inference runs (updated every 100ms in the Gradio generator loop).
- **Reset Conversation** button — clears all memory without reloading models.

**Right column** — the diagnostic tabs:
- **🕸️ LAKG Graph** — live NetworkX visualization of the emotional knowledge graph updated after every turn. Node size reflects current EMA weight; edges show active psychological connections.
- **📊 Signal JSON** — the raw `ExtractionResult` delta from the current turn as syntax-highlighted JSON.
- **📝 Prompt Debug** — the full assembled prompt sent to the generator, useful for inspecting what clinical context the model received.

---

## Setup and Installation

### System Requirements

- Python 3.12+
- 2× NVIDIA GPUs (8 GB VRAM each, minimum)
- [Ollama](https://ollama.com) installed

### Install Dependencies

```bash
# System packages
apt-get install -y zstd pciutils

# Python packages
pip install git+https://github.com/huggingface/transformers.git accelerate -U
pip install sentence-transformers gradio networkx matplotlib
```

### Pull the Extraction Model

```bash
ollama pull llama3.2:1b
```

### Start Ollama on GPU 0

```bash
CUDA_VISIBLE_DEVICES=0 ollama serve
```

### Launch the Application

Open `app.ipynb` and run all cells sequentially. After approximately 60 seconds of model warmup, Gradio will print a public `share=True` URL in the final cell's output.

---

## Running on Kaggle

The notebook is configured for Kaggle's dual-GPU environment. The `gemma-4-e2b-it` model weights are loaded from a Kaggle model dataset at:

```
/kaggle/input/models/google/gemma-4/transformers/gemma-4-e2b-it/1
```

Before running, ensure the following are attached in your Kaggle notebook settings:
- `gemma-4-e2b-it` model weights (Kaggle Models panel)
- Accelerator: GPU T4 x2 (or P100 x2)
- Internet enabled (required for `ollama pull`)

The notebook handles Ollama installation, GPU assignment, and server boot automatically. Run all cells in order.

---

## Track B Judging Criteria Alignment

| Criterion | Weight | DELTA-LAGO Implementation |
|---|---|---|
| **Emotional Inference Accuracy** | 30% | `LlamaExtractor` runs at `temperature=0.0` with a clinical NLP system prompt to parse implicit cues, sarcasm flags, and masked distress signals into a structured schema on every single turn. |
| **Memory & Personalization Continuity** | 25% | LAKG maintains named entity nodes with EMA-smoothed weights, coreference resolution, and passive decay — ensuring prior constraints and named people persist coherently across the full conversation without contradiction. |
| **Grounding, Safety & Hallucination Control** | 20% | `ResponseValidator` actively filters generic fallbacks. `PromptBuilder` injects retrieved episodic facts to ground every response. Generation constraints include escalation behaviour for high distress scores. |
| **Actionability & Response Craftsmanship** | 15% | The system prompt bans clichés, enforces exactly one question per response, and requires concrete actionable advice. `VoiceProfiler` adapts response length and clinical approach to the user's live engagement pattern. |
| **UI Quality & Live Demo Smoothness** | 10% | Live stopwatch in the chat bubble, threaded Ollama health-check with auto-restart on the reset button, memory wipe without model reload, and thread-safe Matplotlib rendering prevent demo-breaking failures. |
