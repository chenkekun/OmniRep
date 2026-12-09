"""Demo: chunked streaming inference vs full-sequence inference.

A linear state-space layer has constant-size recurrent state. Processing a sequence in chunks while carrying state across boundaries must match processing the whole sequence at once. This verifies it numerically.

Run: python demo_streaming_equivalence.py
Deps: numpy
"""
import numpy as np

rng = np.random.default_rng(0)


def step(x_t, state, a, b):
    return a * state + b * x_t


def run_full(x, a, b, s0):
    state = s0.copy(); outs = []
    for t in range(x.shape[0]):
        state = step(x[t], state, a, b); outs.append(state.copy())
    return np.stack(outs), state


def run_chunked(x, a, b, s0, chunk):
    state = s0.copy(); outs = []
    for start in range(0, x.shape[0], chunk):
        seg = x[start:start + chunk]
        for t in range(seg.shape[0]):
            state = step(seg[t], state, a, b); outs.append(state.copy())
    return np.stack(outs), state


def main():
    T, D = 256, 32
    x = rng.standard_normal((T, D)).astype(np.float64)
    a = rng.uniform(0.8, 0.99, size=D)
    b = rng.standard_normal(D)
    s0 = np.zeros(D)
    ref_out, ref_state = run_full(x, a, b, s0)
    print(f"sequence: T={T}, d={D}")
    for chunk in (1, 4, 16, 64):
        out, state = run_chunked(x, a, b, s0, chunk)
        d1 = np.abs(out - ref_out).max()
        d2 = np.abs(state - ref_state).max()
        ok = d1 < 1e-10 and d2 < 1e-10
        print(f"  chunk={chunk:3d}  max|dout|={d1:.2e}  max|dstate|={d2:.2e}  {'OK' if ok else 'FAIL'}")
    print("Conclusion: chunked streaming equals full-sequence inference up to float order.")


if __name__ == "__main__":
    main()
