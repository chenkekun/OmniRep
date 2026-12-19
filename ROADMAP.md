# Roadmap

This is a living document; items are ordered roughly by expected impact and are subject to change.

## Now

- [ ] Single-GPU training run on a small multimodal corpus.
- [ ] Scaling study: expert count vs active parameters vs loss.

## Next

- [ ] Streaming long-video evaluation against frame-sampling baselines.
- [ ] Quantization-aware fine-tuning path.

## Later

- [ ] Distributed training hooks.
- [ ] Hardware-specific kernels (optional).

## Done

- [x] Unified token interface with symmetric encode/decode.
- [x] Sparse MoE + linear SSM backbone, per-token modality gating.
- [x] Chunked streaming equivalence.
- [x] World-model and action heads over a shared hidden state.
- [x] Hierarchical memory (recurrent + retrieval).
- [x] Reproducible numerical verification, CI-enforced.
