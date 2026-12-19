# Design Notes

## Why a shared token space

Per-modality encoders plus feature concatenation make cross-modal transfer an afterthought. A single discrete interface makes text, image, video, audio, sensor streams and control signals first-class citizens of one vocabulary, one storage format, and one transmission format.

## Why sparse experts plus linear state space

Sparse experts supply modality-specialized capacity without paying for it on every token. Linear SSM layers give O(1) recurrent state so long sequences do not hit quadratic attention cost. Alternating the two trades capacity against cost.

## Verification-first design

Every architectural property is validated numerically before compute is spent:

- Streaming equivalence, sparse routing, memory decay, shared codebook and deterministic round trip are asserted by `verify_all.py`.
- Each result is reproducible from a clean checkout with NumPy alone.

This gives a solid, reproducible foundation for scaling the model toward downstream evaluation. See the verification methodology section of the README.
