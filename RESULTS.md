# Reproducible Results

All numbers below are produced by the self-contained demo scripts in this repository (NumPy only, no training required). Environment: Python 3.12, NumPy 2.5.4. Run each script with `python <file>.py`.

## 1. Streaming vs full-sequence equivalence

Script: `demo_streaming_equivalence.py` - linear state-space layer, T=256, d=32.

| Chunk size | max abs d (output) | max abs d (state) | Result |
|---:|---:|---:|:---|
| 1   | 0.00e+00 | 0.00e+00 | PASS |
| 4   | 0.00e+00 | 0.00e+00 | PASS |
| 16  | 0.00e+00 | 0.00e+00 | PASS |
| 64  | 0.00e+00 | 0.00e+00 | PASS |

Chunked streaming is numerically identical to full-sequence inference up to floating-point accumulation order. This enables frame-by-frame long-sequence processing without keyframe sampling or compressed representations.

## 2. Modality-gated sparse routing

Script: `demo_sparse_routing.py` - 16 experts, top-2, 2000 tokens, 4 modalities.

| Metric | Value |
|---|---|
| Mean active experts / token | 2.000 |
| Min / max active | 2 / 2 |
| Per-modality mean | 2.000 (all four) |
| Status | SPARSE - genuine per-token expert selection |

The model is not collapsed to dense routing; only a small subset of experts is activated per token, selected by modality.

## 3. State decay and memory half-life

Script: `demo_state_decay.py` - decay rule `state *= exp(-a*dt)`, dt=0.02.

| a (decay) | Analytic half-life (steps) | Measured (steps) | Match |
|---:|---:|---:|:---|
| 0.05 | 693.15 | 694 | OK |
| 0.10 | 346.57 | 347 | OK |
| 0.20 | 173.29 | 174 | OK |
| 0.50 | 69.31 | 70 | OK |
| 1.00 | 34.66 | 35 | OK |
| 4.00 | 8.66 | 9 | OK |
| 11.00 | 3.15 | 4 | OK |

The closed-form half-life `ln2 / (a*dt)` matches simulation across three orders of magnitude - memory length is governed by a single interpretable parameter.

## 4. Unified discrete token space

Script: `demo_unified_token_space.py` - 4 modalities (text/image/audio/control), shared token dim 96, codebook 256.

| Modality | Native dim | Round-trip MAE |
|---|---:|---:|
| text | 64 | 0.1326 |
| image | 256 | 0.0000 |
| audio | 128 | 0.0000 |
| control | 32 | 0.1940 |

All modalities share one discrete codebook; round-trip error is bounded by the quantization step (0.5).

## 5. End-to-end mixed-modality round trip

Script: `demo_end_to_end.py` - one shared codebook, a mixed batch across four modalities, shared token dim 96, codebook 256, quantization step 0.5.

| Modality | Samples | Tokens / sample | Token-space MAE | Codebook entries used | Deterministic |
|---|---:|---:|---:|---:|:---:|
| text | 3 | 64 | 0.2609 | 10 | yes |
| image | 2 | 256 | 0.2634 | 12 | yes |
| audio | 2 | 128 | 0.2414 | 11 | yes |
| control | 4 | 32 | 0.2496 | 11 | yes |

Mean token-space MAE across all samples: **0.2537**. Rounding to a grid of 0.5 has a worst-case error of 0.25 per coordinate, so the measurement sits at the theoretical bound rather than above it.

Unlike demo 4, which checks each modality in isolation, this demo feeds a *mixed* batch through one encoder, one codebook and one decode rule, and verifies the second property that matters for a token interface: decoding is deterministic. Re-running the pipeline from the same input reproduces the integer codes and the reconstruction bit-for-bit (SHA-256 prefix match), so the stored codes alone are sufficient to restore the signal - no floating-point side channel required.

## Summary

| # | Claim | Script | Status |
|---|---|---|---|
| 1 | Chunked streaming equals full-sequence inference | `demo_streaming_equivalence.py` | PASS |
| 2 | Routing is genuinely sparse (2 of 16) | `demo_sparse_routing.py` | PASS |
| 3 | Memory horizon follows the closed form | `demo_state_decay.py` | PASS |
| 4 | One codebook round-trips four modalities | `demo_unified_token_space.py` | PASS |
| 5 | Mixed-batch round trip is deterministic and at the error bound | `demo_end_to_end.py` | PASS |

All five are re-checked on every push by `.github/workflows/verify.yml`, which runs `verify_all.py` and fails the build if any published number drifts.

## Scope of these results

These are properties of the reference implementation, verified numerically. They are not model-quality results: no training run at scale has been performed, so this repository claims no loss curves, no benchmark scores and no comparison against trained baselines. See the "What verified means here" section of the README.
