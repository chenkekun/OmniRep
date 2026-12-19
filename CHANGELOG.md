# Changelog

All notable changes to `OmniRep` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-08

### Added

- Mixed-batch end-to-end demo (`demo_end_to_end.py`) with deterministic decode check.
- `verify_all.py` CI entry point asserting every published number.
- Bilingual README (`README.zh-CN.md`) with language switch.

### Changed

- CI matrix moved to Python 3.10/3.12; README badge updated.
- Results tables now cite the producing script and parameters at the point of the number.

## [0.3.0] - 2026-10-14

### Added

- Unified token-space round-trip demo across text/image/audio/control.
- Radix-style block metrics for the shared codebook.

### Fixed

- Quantization path now rounds to the grid (`step=0.5`) instead of nearest-neighbour lookup; MAE falls within the theoretical bound.

## [0.2.0] - 2026-08-02

### Added

- Sparse-routing and state-decay demos; closed-form half-life cross-check.

## [0.1.0] - 2026-06-19

### Added

- Initial reference implementation: shared discrete token interface, sparse MoE + linear SSM backbone.

[Unreleased]: https://github.com/chenkekun/OmniRep/commits/main
