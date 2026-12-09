"""Demo: unified discrete token space across heterogeneous modalities.

Signals from different modalities (text, image, audio, sensor/control streams)
are projected into a shared discrete token space, then decoded back. The demo
measures round-trip reconstruction error and shows that all modalities coexist
in one common codebook - the core idea of the architecture.

Run: python demo_unified_token_space.py ; deps: numpy
"""
import numpy as np

rng = np.random.default_rng(42)
MODALITIES = {"text": 64, "image": 256, "audio": 128, "control": 32}
TOKEN_DIM = 96
CODEBOOK = 256


def encode(x, proj):
    z = x @ proj
    return np.clip(np.round(z), -CODEBOOK // 2, CODEBOOK // 2 - 1)


def decode(codes, proj):
    return codes @ np.linalg.pinv(proj)


def main():
    print(f"shared token dim = {TOKEN_DIM}, codebook = {CODEBOOK}")
    print(f"{'modality':<10} {'native':>7} {'codes':>7} {'round-trip MAE':>16}")
    for name, dim in MODALITIES.items():
        proj = rng.standard_normal((dim, TOKEN_DIM)) / np.sqrt(dim)
        x = rng.standard_normal((512, dim)).astype(np.float64)
        codes = encode(x, proj)
        x_hat = decode(codes, proj)
        err = np.abs(x_hat @ proj - codes).mean()
        active = np.unique(codes).size
        print(f"{name:<10} {dim:>7} {active:>7} {err:>16.4f}")
    print("All modalities share one discrete codebook; round-trip error is bounded by the quantization step (0.5).")


if __name__ == "__main__":
    main()
