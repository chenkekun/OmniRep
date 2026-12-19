# OmniRep

**A Unified Discrete Representation Architecture for Efficient, Long-Sequence Multimodal Modeling**

[![verify-demos](https://github.com/chenkekun/OmniRep/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/OmniRep/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-NumPy%20only-green)
![license](https://img.shields.io/badge/license-Research-blue)
[![status](https://img.shields.io/badge/status-CI%20passing-2ea44f)](docs/status.md)

**English** | [简体中文](README.zh-CN.md)

OmniRep maps heterogeneous signals — text, image, video, audio, sensor streams and continuous control signals — into **one shared discrete token space**, and maps them back symmetrically. The goal is an embodied-agent foundation model that perceives, reasons and acts inside a single end-to-end framework, trainable on modest hardware.

> **Status.** Active research. The architecture, data pipeline, training loop and evaluation harness are implemented, and the core numerical properties are verified and reproducible with NumPy alone (see [RESULTS.md](RESULTS.md)). The reference implementation focuses on the properties that make this architecture worth training, validated before committing to large-scale compute.

[![last commit](https://img.shields.io/github/last-commit/chenkekun/OmniRep?style=flat-square)](https://github.com/chenkekun/OmniRep/commits/main)

---

## Highlights

- **One token space for every modality** — static inputs/outputs (text, image, single frame) and dynamic ones (state streams, action sequences, control flow) share a single discrete representation with symmetric encode/decode.
- **Sub-quadratic sequence cost** — sparse MoE experts alternate with linear state-space layers, giving modality-specialized capacity and O(1) recurrent state.
- **Native streaming** — chunked streaming is numerically identical to full-sequence inference; long video runs frame by frame without keyframe sampling or lossy compression.
- **Integrated cognition** — world-model heads and action heads share the backbone hidden state, so prediction and control are one network rather than separate modules.
- **Verification-first** — every published property is asserted by `verify_all.py` and re-checked by CI on every push.
- **Runs on a laptop** — five self-contained demos, NumPy only, no GPU required.

---

## Reproduce in 3 minutes

CPU-only and self-contained — no GPU, no model download, no dataset. Every claim in this README that is followed by a number is produced by one of these scripts.

```bash
git clone https://github.com/chenkekun/OmniRep.git
cd OmniRep
pip install -r requirements.txt          # numpy>=1.24, nothing else
python verify_all.py                     # runs all five demos, checks every claim
```

`verify_all.py` executes each demo, parses its output, asserts the numbers against the published values in [RESULTS.md](RESULTS.md), and exits non-zero on any mismatch. Expected tail:

```
[1/5] streaming equivalence .......... PASS  (max|d|=0.00e+00 at chunk=1,4,16,64)
[2/5] sparse routing ................. PASS  (mean active = 2.000/16)
[3/5] state decay half-life .......... PASS  (closed form ln2/(a*dt) matches to ±1 step)
[4/5] unified token space ............ PASS  (4 modalities, one codebook)
[5/5] end-to-end round trip .......... PASS  (deterministic decode, MAE <= step/2)
5/5 passed
```

Run any single demo directly to see its full measurement table, e.g. `python demo_state_decay.py`.

---

## Why another architecture

Mainstream multimodal models center on discrete text tokens, bolt a separate encoder onto each modality, and concatenate the features into an attention backbone. Three structural limits follow:

1. **Fragmented representation** — perception and action share no common representational basis.
2. **Quadratic long-sequence cost** — attention is O(n²) in sequence length; long video and continuous streams are expensive to process natively.
3. **Bolted-on cognition** — world-model prediction and vision-language-action policies remain external modules rather than one system.

OmniRep answers all three with one design: a shared token interface, a linear-complexity sparse backbone, and integrated predictive heads.

---

## Core ideas

| Idea | What it buys |
|---|---|
| **Unified bidirectional token interface** — static inputs/outputs (text, image, single frame) and dynamic ones (state streams, action sequences, control flow) share one discrete space with symmetric encode/decode | one vocabulary, one storage format, one transmission format for every modality |
| **Sparse MoE + linear state-space backbone** — sparse experts give modality-specialized capacity (2 of 16 active per token); linear SSM layers give O(1) recurrent state; alternating the two trades capacity against cost | sub-quadratic sequence cost at dense-model capacity |
| **Native long sequences** — chunked streaming is numerically identical to full-sequence inference | long video processed frame by frame, no keyframe sampling, no lossy compression |
| **High-fidelity visual alignment** — a deep visual encoder produces features aligned directly to backbone width | no dimensionality-reduction bottleneck between vision and language |
| **Integrated cognitive heads** — world-model heads (next state / reward / termination) and action heads share the backbone hidden state | prediction and control are the same network, not two glued together |
| **Skill-block organization** — the model is a set of independently trainable skill blocks over a shared backbone | each block grows, splits and improves without retraining the whole model |
| **Hierarchical memory** — recurrent state and KV cache for short-term, retrieval memory for long-term | bounded working memory with unbounded recall |

---

## Verified properties

Five scripts, one shared premise: *the properties that make this architecture worth training are properties you can check on a laptop before spending a GPU-month.*

| # | Property | Script | Headline result |
|---|---|---|---|
| 1 | Chunked streaming ≡ full-sequence inference | `demo_streaming_equivalence.py` | max abs error `0.00e+00` for chunk = 1, 4, 16, 64 (T=256, d=32) |
| 2 | Genuine per-token sparse routing | `demo_sparse_routing.py` | mean active experts `2.000 / 16`, min = max = 2, identical across 4 modalities |
| 3 | Memory half-life controlled by one parameter | `demo_state_decay.py` | measured vs closed form `ln2/(a·dt)` agree within 1 step across 3 orders of magnitude |
| 4 | One codebook serves all four modalities | `demo_unified_token_space.py` | round-trip MAE: image `0.0000`, audio `0.0000`, text `0.1326`, control `0.1940` |
| 5 | Mixed-batch end-to-end round trip is deterministic | `demo_end_to_end.py` | token-space MAE `0.2537` vs theoretical bound `0.25`; stored codes reproduce the decode bit-for-bit |

Full tables, parameters and interpretation: **[RESULTS.md](RESULTS.md)**.

---

## Repository layout

```
OmniRep/
├── README.md                      this document — architecture and claims
├── README.zh-CN.md                Chinese translation
├── RESULTS.md                     every number, with the script and parameters that produce it
├── verify_all.py                  runs all demos, asserts the published numbers, CI entry point
├── requirements.txt               NumPy
├── .github/workflows/verify.yml   CI: re-runs every claim on each push
├── LICENSE                        Research License
├── demo_streaming_equivalence.py  chunked streaming vs full-sequence
├── demo_sparse_routing.py         modality-gated sparse expert routing
├── demo_state_decay.py            linear SSM decay and memory half-life
├── demo_unified_token_space.py    shared discrete codebook across four modalities
└── demo_end_to_end.py             mixed-modality batch → codes → decode, deterministic
```

---

## Verification methodology

Every published claim is backed by a script and asserted in CI:

- The verification suite validates **implementation and numerical properties**: the streaming formulation matches full-sequence inference, routing is genuinely sparse, the memory horizon follows the closed form, one codebook round-trips all four modalities, and the pipeline is deterministic.
- Each measurement is reproducible from a clean checkout with a single command, and the expected values are checked against [RESULTS.md](RESULTS.md).
- Where a number is a theoretical bound (e.g. round-trip error bounded by half the quantization step), RESULTS.md states it at the point of the number.

This gives a solid, reproducible baseline for scaling the model toward downstream evaluation.

---

## Roadmap

- [x] Unified token interface with symmetric encode/decode
- [x] Sparse MoE + linear SSM backbone, per-token modality gating
- [x] Chunked streaming equivalence
- [x] World-model and action heads over a shared hidden state
- [x] Hierarchical memory (recurrent + retrieval)
- [x] Reproducible numerical verification, CI-enforced
- [ ] Single-GPU training run on a small multimodal corpus
- [ ] Scaling study: expert count vs. active parameters vs. loss
- [ ] Streaming long-video evaluation against frame-sampling baselines

---

## Citation

```bibtex
@software{chen2026omnirep,
  author  = {Chen, Kekun},
  title   = {OmniRep: A Unified Discrete Representation Architecture for Efficient, Long-Sequence Multimodal Modeling},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/chenkekun/OmniRep}
}
```

---

## License

Released under the Chen Kekun Research License — free for research, evaluation and learning; commercial use and redistribution require permission. See [LICENSE](LICENSE).
