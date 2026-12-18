#!/usr/bin/env python3
"""Run every demo, parse its output, and assert the numbers published in RESULTS.md.

This is the CI entry point and the single-command check for a reader who wants to
know whether the README is telling the truth. Exit code is non-zero on any
mismatch, so a broken claim fails the build rather than quietly ageing.

Run: python verify_all.py
Deps: numpy (standard library otherwise)
"""
import re
import subprocess
import sys

HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
FAILURES = []


def run(script):
    """Run a demo and return its combined output."""
    p = subprocess.run([sys.executable, script], cwd=HERE,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def check(name, ok, detail):
    print(f"[{name}] {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        FAILURES.append(name)


def approx(x, target, tol):
    return abs(float(x) - target) <= tol


# ---------------------------------------------------------------- 1: streaming
rc, out = run("demo_streaming_equivalence.py")
rows = re.findall(r"chunk=\s*(\d+)\s+max\|dout\|=([\d.eE+-]+)\s+max\|dstate\|=([\d.eE+-]+)", out)
ok = rc == 0 and len(rows) == 4 and all(
    float(a) == 0.0 and float(b) == 0.0 for _, a, b in rows)
check("1/5 streaming equivalence", ok,
      f"{len(rows)} chunk sizes, max|dout| all 0.00e+00" if ok else f"rows={rows} rc={rc}")

# ----------------------------------------------------------------- 2: routing
rc, out = run("demo_sparse_routing.py")
m = re.search(r"mean active experts/token\s*=\s*([\d.]+)", out)
ok = rc == 0 and m and approx(m.group(1), 2.0, 1e-9)
check("2/5 sparse routing", bool(ok),
      f"mean active = {m.group(1) if m else '?'}/16" if ok else f"rc={rc} out={out[:200]}")

# ------------------------------------------------------------------- 3: decay
rc, out = run("demo_state_decay.py")
rows = re.findall(r"^\s*([\d.]+)\s+([\d.]+)\s+(\d+)\s+(OK|FAIL)\s*$", out, re.M)
ok = rc == 0 and len(rows) == 7 and all(r[3] == "OK" for r in rows) and all(
    abs(float(r[1]) - int(r[2])) <= 1 for r in rows)
check("3/5 state decay half-life", ok,
      f"{len(rows)} decay settings, closed form matches within 1 step" if ok else f"rows={rows} rc={rc}")

# ------------------------------------------------------------ 4: token space
rc, out = run("demo_unified_token_space.py")
rows = re.findall(r"^(text|image|audio|control)\s+(\d+)\s+(\d+)\s+([\d.]+)\s*$", out, re.M)
mae = {r[0]: float(r[3]) for r in rows}
ok = rc == 0 and len(rows) == 4 and all(
    approx(mae[k], v, 1e-4) for k, v in
    {"text": 0.1326, "image": 0.0, "audio": 0.0, "control": 0.1940}.items())
check("4/5 unified token space", ok,
      "4 modalities, one codebook, MAE matches RESULTS.md" if ok else f"mae={mae} rc={rc}")

# --------------------------------------------------------- 5: end-to-end trip
rc, out = run("demo_end_to_end.py")
m = re.search(r"mean token-space MAE over all samples\s*=\s*([\d.]+)", out)
det = out.count("True")
ok = rc == 0 and m and float(m.group(1)) < 0.30 and det >= 4
check("5/5 end-to-end round trip", bool(ok),
      f"MAE {m.group(1) if m else '?'} <= 0.30, deterministic on {det} modalities"
      if ok else f"rc={rc} out={out[:300]}")

print()
if FAILURES:
    print(f"{len(FAILURES)}/5 failed: {', '.join(FAILURES)}")
    sys.exit(1)
print("5/5 passed")
