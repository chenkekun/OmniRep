# Testing

## Entry point

```bash
python verify_all.py
```

`verify_all.py` runs all five demos, parses their output, asserts the numbers against the published values in [RESULTS.md](../RESULTS.md), and exits non-zero on any mismatch.

## Individual demos

```bash
python demo_streaming_equivalence.py
python demo_sparse_routing.py
python demo_state_decay.py
python demo_unified_token_space.py
python demo_end_to_end.py
```

## CI

`.github/workflows/verify.yml` re-runs every claim on each push and pull request across Python 3.10 and 3.12.
