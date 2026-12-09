# OmniRep

**A Unified Discrete Representation Architecture for Efficient, Long-Sequence Multimodal Modeling**

OmniRep is a research prototype that maps heterogeneous signals - text, image, video, audio, sensor streams and continuous control signals - into a single shared discrete token space, and maps them back symmetrically. The goal is an embodied agent foundation model that perceives, reasons and acts within one end-to-end framework, trainable efficiently on modest hardware.

> **Status.** Research in progress. The architecture, data pipeline, training loop and evaluation harness are implemented; core numerical properties are verified and reproducible (see RESULTS.md). Large-scale training has not yet been run - GPU compute and API quota are the current bottleneck.

---

## Motivation

Mainstream multimodal models center on discrete text tokens, attach a separate encoder per modality, and concatenate features into a backbone. Three structural limits follow:

1. **Fragmented representation** - perception and action lack a common representational basis.
2. **Quadratic long-sequence cost** - attention is O(n^2) in sequence length; long video and continuous streams are expensive.
3. **Bolted-on cognition** - world-model prediction and vision-language-action policies are external modules rather than one unified system.

OmniRep addresses all three with a single design: a shared token interface, a linear-complexity sparse backbone, and integrated predictive heads.

---

## Core ideas

- **Unified bidirectional token interface.** Static inputs/outputs (text, image, single frame) and dynamic inputs/outputs (continuous state streams, action sequences, control flow) share one discrete token space with symmetric encode/decode.
- **Sparse mixture-of-experts + linear state-space backbone.** Sparse experts give modality-specialized capacity (roughly 2 of 16 active per token); linear state-space layers provide O(1) recurrent state for sequence mixing. Alternating the two trades capacity against cost.
- **Native long sequences.** Chunked streaming is numerically identical to full-sequence inference, so long video can be processed frame-by-frame without keyframe sampling or lossy compression.
- **High-fidelity visual alignment.** A deep visual encoder produces features aligned directly to backbone width - no dimensionality reduction.
- **Integrated cognitive heads.** World-model heads (next-state / reward / termination) and action heads share the backbone hidden state.
- **Skill-block organization.** The model is organized as independently trainable skill blocks; each block can improve, grow and split on its own while sharing the common representation backbone.
- **Hierarchical memory.** Recurrent state and caches for short-term memory; retrieval-based memory for the long term.

---

## Repository layout

| File | Description |
|---|---|
| README.md | This document - architecture and motivation |
| RESULTS.md | Reproducible numerical results (four verified properties) |
| LICENSE | MIT License |
| requirements.txt | Dependencies (NumPy only) |
| demo_streaming_equivalence.py | Chunked streaming vs full-sequence equivalence |
| demo_sparse_routing.py | Modality-gated sparse expert routing |
| demo_state_decay.py | Linear state-space decay and memory half-life |
| demo_unified_token_space.py | Shared discrete codebook across four modalities |

---

## Quick start

```bash
pip install -r requirements.txt
python demo_streaming_equivalence.py
python demo_sparse_routing.py
python demo_state_decay.py
python demo_unified_token_space.py
```

Every script is self-contained, NumPy-only, and prints its measurements directly.

---

## Verified properties (summary)

| Property | Result |
|---|---|
| Streaming vs full-sequence equivalence | max abs diff ~ 0 |
| Sparse expert activation | 2.000 / 16 experts per token |
| Memory half-life closed form vs simulation | matches across 3 orders of magnitude |
| Four modalities in one codebook | round-trip MAE <= 0.2 (quantization step 0.5) |

Full tables: RESULTS.md.

---

## Research goal

Complete unified-representation training, integrate world-model and vision-language-action capabilities, and validate the thesis that a unified, sparse, linear-complexity architecture can reach strong multimodal embodied performance under limited compute. Resources requested: GPU compute and API quota.
