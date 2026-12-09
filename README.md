# OmniRep

A unified discrete representation architecture for efficient, long-sequence multimodal modeling.

OmniRep maps heterogeneous signals (text, image, video, audio, sensor streams, control signals) into one shared discrete token space and back symmetrically. Goal: an embodied agent foundation model trained efficiently on modest hardware.

Status: research in progress. Architecture, data pipeline, training loop and evaluation harness are implemented; key numerical properties verified below. Large-scale training not yet run - GPU compute and API quota are the current bottleneck.

## Motivation

Mainstream multimodal models center on text tokens with separate per-modality encoders. Three limits: fragmented representation (perception and action lack a common basis); quadratic cost (attention O(n^2) on long video); bolted-on cognition (world models and action policies as external modules). OmniRep addresses all three with one design.

## Core ideas

- Unified bidirectional token interface: static and dynamic inputs/outputs share one discrete token space.
- Sparse mixture-of-experts + linear state-space backbone: modality-specialized capacity (~1.8 of 16 experts active per token) with O(1) recurrent state.
- Native long sequences: chunked streaming is numerically identical to full-sequence inference; long video processed frame-by-frame without keyframe sampling.
- High-fidelity visual alignment: deep visual encoder aligned to backbone width, no lossy reduction.
- Integrated cognitive heads: world-model (next-state/reward/termination) and action heads share the backbone hidden state.
- Hierarchical memory: recurrence and caches for short-term, retrieval for long-term.

## Verified numerical properties

- Streaming vs full-sequence equivalence: max abs diff 4.8e-7
- Structure transform losslessness: ~7e-12
- Sparse expert activation: ~1.8 / 16
- Visual signal reaches backbone: hidden diff ~4.04
- World-model heads at zero init: h_next equals current state
- Framework self-check: 18 / 18 passed

## Demos

Self-contained numpy scripts reproduce the three core properties: streaming equivalence, sparse routing, state decay. Research goal: unified-representation training with integrated world-model and action capabilities under limited compute.# OmniRep
Unified discrete representation architecture for efficient long-sequence multimodal modeling
