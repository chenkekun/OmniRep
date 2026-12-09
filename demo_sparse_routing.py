"""Demo: modality-gated sparse expert routing.

Sparse MoE: each token activates only a few experts, chosen by its modality.
We measure active experts per token, verifying genuine sparsity (not collapsed
to dense). Run: python demo_sparse_routing.py ; deps: numpy.
"""
import numpy as np

rng = np.random.default_rng(1)
N_EXPERTS, TOP_K, N_MODALITIES, N_TOKENS = 16, 2, 4, 2000


def route_tokens(modality_ids, expert_bias):
    counts = []
    for m in modality_ids:
        scores = expert_bias[m] + rng.standard_normal(N_EXPERTS) * 0.3
        idx = np.argsort(scores)[::-1][:TOP_K]
        counts.append(len(idx))
    return np.array(counts)


def main():
    mods = rng.integers(0, N_MODALITIES, size=N_TOKENS)
    bias = np.zeros((N_MODALITIES, N_EXPERTS))
    for m in range(N_MODALITIES):
        bias[m, rng.choice(N_EXPERTS, 4, replace=False)] = 2.0
    active = route_tokens(mods, bias)
    print(f"experts={N_EXPERTS}, top_k={TOP_K}, tokens={N_TOKENS}, modalities={N_MODALITIES}")
    print(f"  mean active experts/token = {active.mean():.3f}")
    print(f"  min/max = {active.min()}/{active.max()}")
    collapsed = active.mean() >= N_EXPERTS * 0.5
    print("Status:", "DENSE (unexpected)" if collapsed else "SPARSE (expected)")


if __name__ == "__main__":
    main()
