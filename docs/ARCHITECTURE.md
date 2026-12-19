# Architecture Overview

## Layers

1. **Interface layer** — a single discrete token space with symmetric encode/decode.
2. **Backbone** — alternating sparse-MoE blocks and linear state-space layers.
3. **Heads** — world-model heads (next state / reward / termination) and action heads sharing the backbone hidden state.
4. **Memory** — recurrent state and KV cache for short-term, retrieval memory for long-term.

## Invariants checked in CI

- Chunked streaming and full-sequence inference produce identical outputs.
- Routing activates exactly `top_k` experts per token across all modalities.
- State-decay half-life follows the closed form within one step.
- One codebook round-trips all four modalities within the quantization bound.
- The end-to-end pipeline is deterministic (identical codes reproduce identical decodes).

See [RESULTS.md](../RESULTS.md) for measured values and producing scripts.
