"""Demo: linear state-space memory decay and half-life.

Retention is exp(-a*dt): larger a decays faster (shorter memory). This demo
shows how the decay parameter controls memory half-life and verifies the
closed form against a numeric simulation. Run: python demo_state_decay.py
"""
import numpy as np

DT = 0.02


def half_theory(a):
    return np.log(2) / (a * DT)


def half_numeric(a):
    state = 1.0
    for step in range(1, 1_000_000):
        state *= np.exp(-a * DT)
        if state <= 0.5:
            return step
    return None


def main():
    print(f"dt={DT}, decay rule: state *= exp(-a*dt)")
    print(f"{'a':>8} {'theory':>12} {'numeric':>10}  match")
    for a in (0.05, 0.1, 0.2, 0.5, 1.0, 4.0, 11.0):
        th, nu = half_theory(a), half_numeric(a)
        ok = abs(th - nu) <= 1
        print(f"{a:8.2f} {th:12.2f} {nu:10d}  {'OK' if ok else 'FAIL'}")
    print("Conclusion: memory half-life is controlled by one decay parameter.")


if __name__ == "__main__":
    main()
