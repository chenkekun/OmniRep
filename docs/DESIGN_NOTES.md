# Design Notes

## Why a shared token space

Per-modality encoders plus feature concatenation make cross-modal transfer an afterthought. A single discrete interface makes text, image, video, audio, sensor streams and control signals first-class citizens of one vocabulary, one storage format, and one transmission format.

## Why sparse experts plus linear state space

Sparse experts supply modality-specialized capacity without paying for it on every token. Linear SSM layers give O(1) recurrent state so long sequences do not hit quadratic attention cost. Alternating the two trades capacity against cost.

## What is deliberately not claimed

- No downstream benchmark scores.
- No loss curves from large-scale training.
- No comparison to trained baselines.

The repository publishes properties that can be checked on a laptop before a GPU-month is spent. See the "What verified means" section of the README.
