#!/usr/bin/env python3
"""Generator for the AI Numerics tutorial notebooks.

Writing .ipynb JSON by hand is error prone, so each notebook is described here
as a list of (kind, source) cells and serialised with nbformat. Re-run this
script to regenerate the notebooks after editing their content:

    python _build_notebooks.py

This file is a build tool, not tutorial content; learners read the generated
.ipynb files, not this script.
"""

import nbformat as nbf


def md(text):
    return ("markdown", text.strip("\n"))


def code(text):
    return ("code", text.strip("\n"))


def build(path, cells):
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    out = []
    for kind, src in cells:
        if kind == "markdown":
            out.append(nbf.v4.new_markdown_cell(src))
        else:
            out.append(nbf.v4.new_code_cell(src))
    nb["cells"] = out
    with open(path, "w") as f:
        nbf.write(nb, f)
    print(f"wrote {path} ({len(cells)} cells)")


# A Colab-friendly setup cell reused at the top of every notebook. On Colab the
# pip install pulls the few CPU-only deps; locally it is a no-op if they exist.
SETUP = code(
    """
# --- Setup (Colab-friendly) --------------------------------------------------
# Everything in this tutorial runs on CPU. On Colab, just run this cell.
try:
    import ml_dtypes  # noqa: F401
except ImportError:
    import subprocess, sys
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "numpy", "ml_dtypes", "matplotlib", "jax"],
        check=True,
    )

# `utils.py` lives next to these notebooks. If you are on Colab, fetch it:
import os
if not os.path.exists("utils.py"):
    import urllib.request
    URL = ("https://raw.githubusercontent.com/mani-ananth/kernels/"
           "claude/ai-numerics-tutorial-Mmumd/numerics/utils.py")
    try:
        urllib.request.urlretrieve(URL, "utils.py")
        print("downloaded utils.py")
    except Exception as e:
        print("Could not auto-download utils.py:", e)
        print("Upload utils.py from the repo's numerics/ folder to this runtime.")

import numpy as np
import jax
import jax.numpy as jnp
import ml_dtypes
import matplotlib.pyplot as plt

print("jax", jax.__version__, "| devices:", jax.devices())
"""
)


# ===========================================================================
# Notebook 01 — IEEE 754 Basics
# ===========================================================================

nb01 = [
    md(
        """
# 01 · Floating-Point Anatomy

**AI Numerics, Lesson 1 of 5**

> *"By and large, the biggest gain we got was from better number representation."*
> — Bill Dally, NVIDIA Chief Scientist (GPU-MODE Lecture 84, *Numerics and AI*)

Every weight, activation, and gradient in a neural network is a floating-point
number. None of them are exact. Before we can reason about training stability,
quantization, or why FP8 makes hardware ~4× more efficient, we need to see
*exactly* how a real number is squeezed into a fixed budget of bits.

**In this notebook you will:**
1. Decode the sign / exponent / mantissa layout of IEEE 754.
2. Compare the formats that matter for AI: FP32, FP16, BF16, FP8.
3. Inspect each format's range and precision with `jnp.finfo`.
4. See special values — `inf`, `nan`, signed zero, and subnormals.
5. Visualise *why* floats are dense near zero and sparse far away.
"""
    ),
    SETUP,
    md(
        """
## 1. The anatomy of a float

A floating-point number stores three fields:

```
  sign |    exponent    |        mantissa (fraction)
   1b  |     e bits     |            m bits
```

The value is reconstructed as:

$$ (-1)^{\\text{sign}} \\times 1.\\text{mantissa} \\times 2^{\\,(\\text{exponent} - \\text{bias})} $$

- The **exponent** sets the *scale* (how big or small) → it controls **dynamic range**.
- The **mantissa** sets the *fraction within that scale* → it controls **precision**.
- The **bias** lets the exponent field (an unsigned integer) encode negative
  powers of two. For FP32 the bias is 127.

Let's decode `1.0` in float32. Its exponent field should encode $2^0$, i.e. the
stored value is `bias + 0 = 127`, and the mantissa is all zeros (because
`1.0 = 1.000... × 2^0`).
"""
    ),
    code(
        """
from utils import bits, format_info, FORMAT_LAYOUT

for value in [1.0, 2.0, 0.5, -3.0, 0.1]:
    print(f"{value:>6} -> {bits(value, 'float32')}")
"""
    ),
    md(
        """
Read the `1.0` row: sign `0`, exponent `01111111` = 127 = bias (so $2^{0}$),
mantissa all zeros. `2.0` bumps the exponent to 128 ($2^1$). `0.5` drops it to
126 ($2^{-1}$).

Notice `0.1`: its mantissa is a long non-terminating pattern. `0.1` **cannot**
be represented exactly in binary floating point — the same reason
`0.1 + 0.2 != 0.3`, which we'll exploit in Lesson 2.
"""
    ),
    md(
        """
## 2. The formats that matter for AI

The whole story of AI hardware efficiency is a march down this table — from 32
bits to 16 to 8 to 4 — trading precision for speed and memory.

| Format | Sign | Exponent | Mantissa | Total | Role |
|---|---|---|---|---|---|
| FP64 | 1 | 11 | 52 | 64 | scientific computing |
| FP32 | 1 | 8 | 23 | 32 | the "full precision" baseline |
| FP16 | 1 | 5 | 10 | 16 | early mixed precision (narrow range!) |
| BF16 | 1 | 8 | 7  | 16 | training workhorse (FP32's range) |
| FP8 E4M3 | 1 | 4 | 3 | 8 | inference / fwd pass (precision) |
| FP8 E5M2 | 1 | 5 | 2 | 8 | gradients / bwd pass (range) |

Two 16-bit formats, **FP16 and BF16**, split the exponent/mantissa budget very
differently. Hold that thought — it's the single most important trade-off in
this tutorial.
"""
    ),
    code(
        """
# Show the same value encoded in several formats. Watch the field widths change.
val = 0.15625  # = 1.25 * 2^-3, chosen to be exactly representable
for name in ["float32", "float16", "bfloat16", "float8_e4m3fn", "float8_e5m2"]:
    print(f"{name:>14}:  {bits(val, name)}")
"""
    ),
    md(
        """
Compare `float16` (5 exponent bits, 10 mantissa) against `bfloat16` (8 exponent
bits, only 7 mantissa). BF16 spends 3 more bits on the exponent and 3 fewer on
the mantissa. That is a deliberate choice: **keep FP32's dynamic range, sacrifice
precision.** We'll see why that matters enormously for training in Lesson 3.
"""
    ),
    md(
        """
## 3. Range and precision, quantified

`format_info` wraps `ml_dtypes.finfo` and reports the numbers that decide
whether your model overflows or loses precision:

- **`max`** — the largest finite value. Exceed it → `inf`.
- **`eps`** (machine epsilon) — the gap between `1.0` and the next float. Smaller
  is more precise.
- **`smallest_normal`** — the smallest value with full precision.
- **`smallest_subnormal`** — the smallest value representable *at all* (with
  reduced precision).
"""
    ),
    code(
        """
from tabulate import tabulate  # ships with the repo; falls back below if missing

rows = []
for name in ["float32", "float16", "bfloat16", "float8_e4m3fn", "float8_e5m2"]:
    fi = format_info(name)
    rows.append([
        name, fi["total_bits"], fi["exponent_bits"], fi["mantissa_bits"],
        f"{fi['max']:.3g}", f"{fi['eps']:.3g}", f"{fi['smallest_normal']:.3g}",
    ])
header = ["format", "bits", "exp", "mant", "max", "eps", "min_normal"]
try:
    print(tabulate(rows, headers=header, tablefmt="github"))
except Exception:
    print(header)
    for r in rows:
        print(r)
"""
    ),
    md(
        """
Two things jump out:

- **FP16 `max` ≈ 65504.** That is *tiny* — a single large activation can
  overflow it. **BF16 `max` ≈ 3.4×10³⁸**, identical to FP32. This is the entire
  reason BF16 dominates training.
- **eps grows as bits shrink.** FP8 E4M3 has `eps = 0.125`: near 1.0, the only
  representable neighbours are spaced 12.5% apart. Precision is genuinely scarce.
"""
    ),
    md(
        """
## 4. Special values

IEEE 754 reserves bit patterns for values that aren't ordinary numbers. These
show up constantly in real training runs (the dreaded "loss went to NaN").
"""
    ),
    code(
        """
f16 = jnp.float16
big = jnp.array(65504.0, dtype=f16)          # FP16 max
print("max * 2 ->", big * jnp.array(2.0, f16), "(overflow to inf)")
print("0.0 / 0.0 ->", jnp.array(0.0) / jnp.array(0.0), "(nan)")
print("inf - inf ->", jnp.inf - jnp.inf, "(nan)")

# Signed zero: +0.0 and -0.0 are distinct bit patterns but compare equal.
print("bits(+0.0):", bits(0.0, "float32"))
print("bits(-0.0):", bits(-0.0, "float32"))
print("+0.0 == -0.0 ->", 0.0 == -0.0, " but 1/+0=+inf, 1/-0=-inf")
"""
    ),
    md(
        """
### Subnormals: filling the gap around zero

When the exponent field is all zeros, IEEE 754 drops the implicit leading `1`
and represents *subnormal* (a.k.a. denormal) numbers. These fill the gap between
0 and the smallest normal value, giving **gradual underflow** instead of
snapping straight to zero — at the cost of reduced precision. (Many GPUs handle
subnormals slowly, so some ML stacks flush them to zero; more on that in Lesson 2.)
"""
    ),
    code(
        """
# The smallest normal float16, then step below it into the subnormal range.
fi = format_info("float16")
print("smallest normal float16:", fi["smallest_normal"], "->", bits(fi["smallest_normal"], "float16"))
print("smallest subnormal      :", fi["smallest_subnormal"], "->", bits(fi["smallest_subnormal"], "float16"))
# Subnormals have exponent field = 00000 and a non-zero mantissa.
"""
    ),
    md(
        """
## 5. Why floats cluster near zero

Floating point is *relative* precision: the same number of mantissa bits covers
each power-of-two interval `[2^k, 2^(k+1))`. So there are just as many
representable values between 0.5 and 1.0 as between 512 and 1024 — meaning the
*absolute* spacing doubles every octave. Values pile up near zero and thin out
as magnitude grows.

This matches how neural-network weights are distributed (concentrated near
zero), which is a big part of why floats work so well for them.
"""
    ),
    code(
        """
# Enumerate every representable float16 in [0, 4] and plot where they land.
vals = []
x = np.float16(0.0)
one_ulp = np.float16
# Walk upward using nextafter to visit each representable value.
v = np.float16(0.0)
while v <= np.float16(4.0):
    vals.append(float(v))
    nxt = np.nextafter(v, np.float16(np.inf))
    if nxt == v:
        break
    v = nxt
vals = np.array(vals)

plt.figure(figsize=(9, 2.2))
plt.plot(vals, np.zeros_like(vals), "|", markersize=12, alpha=0.5)
plt.title(f"Every representable float16 in [0, 4]  ({len(vals)} values)")
plt.yticks([])
plt.xlabel("value")
plt.tight_layout()
plt.show()
print("Spacing near 0.5:", np.nextafter(np.float16(0.5), np.float16(1)) - np.float16(0.5))
print("Spacing near 2.0:", np.nextafter(np.float16(2.0), np.float16(4)) - np.float16(2.0))
"""
    ),
    md(
        """
The tick marks bunch up near zero and spread out toward 4 — the spacing near
2.0 is 8× the spacing near 0.5. Same mantissa bits, exponentially varying
absolute precision.

---

## 🧪 Exercise

You multiply two positive numbers `a * b`. Using only each format's `max` from
`format_info`, **predict which format overflows to `inf` first** as `a` and `b`
grow, and verify.

1. Fill in `will_overflow(name, a, b)` using `format_info(name)["max"]`.
2. Test with `a = b = 300.0` and `a = b = 1e20`.
3. Confirm your prediction by actually computing `a*b` in each dtype and checking
   `jnp.isinf`.

> **Hint:** `300 * 300 = 90000`, which is above FP16's max (65504) but far below
> BF16's. FP8 E4M3 (max 448) overflows even for `a = b = 300` on its own.
"""
    ),
    code(
        """
# YOUR CODE HERE — reference solution below, try it yourself first!

def will_overflow(name, a, b):
    fmax = format_info(name)["max"]
    return (a * b) > fmax  # predicted from max alone (product computed in float64)

def actually_overflows(name, a, b):
    dt = getattr(jnp, name) if hasattr(jnp, name) else getattr(ml_dtypes, name)
    with np.errstate(over="ignore"):  # overflow is exactly what we're testing for
        prod = jnp.array(a, dt) * jnp.array(b, dt)
    return bool(jnp.isinf(prod))

for (a, b) in [(300.0, 300.0), (1e20, 1e20)]:
    print(f"a=b={a:g}")
    for name in ["float16", "bfloat16", "float8_e4m3fn", "float8_e5m2", "float32"]:
        pred = will_overflow(name, a, b)
        actual = actually_overflows(name, a, b)
        flag = "ok " if pred == actual else "MISMATCH"
        print(f"  {name:>14}: predicted={pred!s:>5}  actual={actual!s:>5}  {flag}")
    print()
"""
    ),
    md(
        """
**Takeaways**

- A float = sign + exponent (range) + mantissa (precision), with a bias.
- FP16 and BF16 are both 16 bits but make opposite trade-offs; BF16 keeps FP32's
  range, which is why it wins for training.
- Fewer bits ⇒ larger `eps` (coarser precision) and, for FP16/FP8, a dangerously
  small `max`.
- Floats are dense near zero and sparse far away — a good match for NN weights.

Next: **02 · Precision Pitfalls** — cancellation, non-associativity, and why
softmax subtracts its max.
"""
    ),
]


# ===========================================================================
# Notebook 02 — Precision Pitfalls
# ===========================================================================

nb02 = [
    md(
        """
# 02 · Precision Pitfalls

**AI Numerics, Lesson 2 of 5**

Floating point is not real arithmetic. It breaks familiar algebra rules in ways
that silently corrupt results — or blow up your loss. This lesson builds the
intuition you need to write *numerically stable* code, culminating in the
log-sum-exp trick that every softmax and cross-entropy implementation relies on.

**You will see:**
1. Machine epsilon — the granularity of "1.0".
2. Why `0.1 + 0.2 != 0.3`.
3. Catastrophic cancellation (and how to avoid it).
4. Floating-point addition is **not associative**.
5. Kahan summation — recovering lost bits.
6. Overflow/underflow in `exp`, and the log-sum-exp fix.
"""
    ),
    SETUP,
    md(
        """
## 1. Machine epsilon

`eps` is the distance from `1.0` to the next representable float. Anything
smaller, added to 1.0, simply vanishes. This is the fundamental "resolution" of
a format near unity.
"""
    ),
    code(
        """
for dt in [jnp.float32, jnp.float16, jnp.bfloat16]:
    eps = jnp.finfo(dt).eps
    one = jnp.array(1.0, dt)
    print(f"{dt.__name__:>10}: eps={float(eps):.3e}   "
          f"1 + eps/2 == 1 ? {bool(one + jnp.array(eps/2, dt) == one)}")
"""
    ),
    md(
        """
`1 + eps/2 == 1` is `True`: half an ulp rounds away. **BF16's eps is ~0.0078** —
adding anything below ~0.4% of 1.0 to 1.0 does nothing. This is why BF16, despite
its great range, needs care during accumulation (Lesson 5).
"""
    ),
    md(
        """
## 2. `0.1 + 0.2 != 0.3`

`0.1`, `0.2`, and `0.3` are all non-terminating in binary, so each is rounded.
The rounding errors don't cancel.
"""
    ),
    code(
        """
a = 0.1 + 0.2
print(f"0.1 + 0.2 = {a!r}")
print(f"       == 0.3 ? {a == 0.3}")
print(f"difference   = {a - 0.3:.2e}")
# The right way to compare floats: a tolerance, not equality.
print("np.isclose  ->", np.isclose(a, 0.3))
"""
    ),
    md(
        """
**Rule:** never test floats with `==`. Use `np.isclose` / `jnp.allclose` with a
tolerance — exactly what the repo's kernel tests do (`jnp.allclose(rtol=1e-5)`).
"""
    ),
    md(
        """
## 3. Catastrophic cancellation

Subtracting two nearly-equal numbers annihilates their leading significant
digits, leaving mostly rounding noise. The classic victim is the quadratic
formula when `b² ≫ 4ac`: one root computes `-b + sqrt(b²-4ac)` where the two
terms nearly cancel.
"""
    ),
    code(
        """
# Solve x^2 + b x + c = 0 with b huge relative to c: roots ~ -b and -c/b.
b, c = 1e8, 1.0
disc = np.sqrt(b * b - 4 * c)

naive_root = (-b + disc) / 2                      # catastrophic cancellation
stable_root = (2 * c) / (-b - disc)               # multiply by conjugate: no cancellation
true_root = -c / b                                # excellent approximation here

print(f"naive : {naive_root:.10e}")
print(f"stable: {stable_root:.10e}")
print(f"true~ : {true_root:.10e}")
print(f"naive relative error : {abs(naive_root-true_root)/abs(true_root):.2e}")
print(f"stable relative error: {abs(stable_root-true_root)/abs(true_root):.2e}")
"""
    ),
    md(
        """
The naive root loses ~8 significant digits; the algebraically-identical stable
form (rationalising the numerator) keeps them all. Same math, wildly different
numerics — the theme of this entire lesson.
"""
    ),
    md(
        """
## 4. Addition is not associative

In exact arithmetic `(a + b) + c == a + (b + c)`. In floating point, the order of
summation changes the rounding, so the results differ. This is why reductions
(sums, means, softmax denominators) are where precision goes to die.
"""
    ),
    code(
        """
big, small = np.float32(1e8), np.float32(1.0)
left  = (big + small) - big     # 'small' is lost inside 'big', then subtracted away -> 0
right = big + (small - big)     # -> 1.0 ... but let's compute honestly
right = (big - big) + small     # regroup: -> 1.0
print("(1e8 + 1) - 1e8 =", left, "  <- the +1 vanished")
print("(1e8 - 1e8) + 1 =", right, " <- order preserved it")

# Summing many small numbers into a large accumulator loses them wholesale.
xs = np.concatenate([[np.float32(1e7)], np.full(1_000_000, np.float32(1.0))])
naive_sum = np.float32(0.0)
for v in xs:
    naive_sum = np.float32(naive_sum + v)
print("naive float32 sum :", naive_sum, " (expected 1.1e7)")
print("float64 reference :", xs.astype(np.float64).sum())
"""
    ),
    md(
        """
## 5. Kahan summation

Kahan's *compensated summation* keeps a running correction term that recovers
the low-order bits normally lost when a small addend meets a large accumulator.
It turns an O(n·eps) error into roughly O(eps).
"""
    ),
    code(
        """
def kahan_sum(values):
    total = np.float32(0.0)
    comp = np.float32(0.0)          # running compensation for lost low-order bits
    for v in values:
        y = np.float32(v - comp)
        t = np.float32(total + y)
        comp = np.float32((t - total) - y)   # (what was actually added) - (what we wanted)
        total = t
    return total

xs = np.concatenate([[np.float32(1e7)], np.full(1_000_000, np.float32(1.0))]).astype(np.float32)
print("naive  :", np.float32(sum(map(np.float32, xs))))
print("kahan  :", kahan_sum(xs))
print("float64:", xs.astype(np.float64).sum())
"""
    ),
    md(
        """
Kahan recovers the right answer in float32 where the naive loop lost ~half the
ones. Hardware reductions use related tricks; when you accumulate in low
precision yourself, remember the error is *not* negligible.
"""
    ),
    md(
        """
## 6. Overflow, underflow, and the log-sum-exp trick

`exp` is the great destroyer of dynamic range. `exp(89)` overflows float32;
`exp(-100)` underflows to 0. Softmax and cross-entropy both compute
`exp` of arbitrary logits, so a naive implementation explodes.

**Softmax** is invariant to subtracting a constant from every logit:
$$ \\text{softmax}(x)_i = \\frac{e^{x_i}}{\\sum_j e^{x_j}} = \\frac{e^{x_i - c}}{\\sum_j e^{x_j - c}} $$
Choosing `c = max(x)` guarantees the largest exponent is `exp(0)=1` — no overflow.
"""
    ),
    code(
        """
logits = jnp.array([1000.0, 1001.0, 1002.0], dtype=jnp.float32)

def softmax_naive(x):
    e = jnp.exp(x)                       # exp(1002) -> inf
    return e / jnp.sum(e)

def softmax_stable(x):
    x = x - jnp.max(x)                   # shift so max logit -> 0
    e = jnp.exp(x)
    return e / jnp.sum(e)

print("naive :", softmax_naive(logits))   # nan / inf
print("stable:", softmax_stable(logits))  # correct
print("jax   :", jax.nn.softmax(logits))  # matches stable
"""
    ),
    md(
        """
Same shift underlies **log-sum-exp**:
$$ \\log \\sum_i e^{x_i} = c + \\log \\sum_i e^{x_i - c}, \\quad c = \\max_i x_i $$
This is the workhorse behind numerically stable cross-entropy loss.

---

## 🧪 Exercise

Implement a numerically stable `logsumexp(x)` using the max-shift trick and verify
it against `jax.scipy.special.logsumexp` on inputs that would overflow a naive
version.

1. Compute `c = max(x)`.
2. Return `c + log(sum(exp(x - c)))`.
3. Test on `x = [1000., 1001., 1002.]` — the naive `log(sum(exp(x)))` gives `inf`.
"""
    ),
    code(
        """
# YOUR CODE HERE — reference solution follows.
from jax.scipy.special import logsumexp as jax_logsumexp

def logsumexp_naive(x):
    return jnp.log(jnp.sum(jnp.exp(x)))

def logsumexp_stable(x):
    c = jnp.max(x)
    return c + jnp.log(jnp.sum(jnp.exp(x - c)))

x = jnp.array([1000.0, 1001.0, 1002.0], dtype=jnp.float32)
print("naive :", logsumexp_naive(x))     # inf
print("stable:", logsumexp_stable(x))    # ~1002.4
print("jax   :", jax_logsumexp(x))
assert jnp.allclose(logsumexp_stable(x), jax_logsumexp(x)), "mismatch!"
print("stable matches jax.scipy ✔")
"""
    ),
    md(
        """
**Takeaways**

- `eps` sets the finest granularity near 1.0; sub-eps addends disappear.
- Float `==` is a trap; compare with tolerances.
- Cancellation and non-associativity mean *algebraically equal* code can be
  *numerically* very different — reductions are the danger zone.
- The max-shift (log-sum-exp) trick keeps `exp`-based ops finite; it's why the
  repo's softmax kernels subtract the row max.

Next: **03 · AI Number Formats** — the precision/efficiency trade-off that reshaped
GPUs.
"""
    ),
]


# ===========================================================================
# Notebook 03 — AI Number Formats
# ===========================================================================

nb03 = [
    md(
        """
# 03 · The Precision vs Efficiency Trade-off

**AI Numerics, Lesson 3 of 5**

> NVIDIA's single-chip inference throughput grew ~**1000×** in a decade
> ("Huang's Law"). Bill Dally's lecture makes the striking claim that the
> *largest single contributor* was not transistor scaling (~2.5× from 28nm→5nm)
> but **better number representation** (~16×).

Why does using fewer bits help so much, and how do we choose *which* bits to
drop? That's this lesson.

**You will explore:**
1. Why the energy of a multiply scales with bits².
2. FP16 vs BF16: the training-stability showdown.
3. FP8 E4M3 vs E5M2: precision-optimised vs range-optimised.
4. Measuring quantization/rounding error per format.
"""
    ),
    SETUP,
    md(
        """
## 1. Energy scales with bits²

The area and energy of a hardware multiplier grow roughly with the **square** of
the operand bit-width (you multiply every bit of `a` by every bit of `b`). So
halving precision is worth far more than a linear speedup.
"""
    ),
    code(
        """
bits = np.array([32, 16, 8, 4])
rel_energy = (bits / 32.0) ** 2     # normalised to FP32 = 1.0

plt.figure(figsize=(6, 3.2))
plt.bar([str(b) for b in bits], rel_energy, color="#4C72B0")
for i, e in enumerate(rel_energy):
    plt.text(i, e + 0.02, f"{e:.3f}×", ha="center")
plt.ylabel("relative multiply energy (bits²)")
plt.xlabel("operand bit-width")
plt.title("Why low precision wins: energy ∝ bits²")
plt.tight_layout(); plt.show()

for b, e in zip(bits, rel_energy):
    print(f"{b:>2}-bit multiply: ~{e:.3f}× the energy of FP32  ({1/e:.1f}× cheaper)")
"""
    ),
    md(
        """
An 8-bit multiply costs ~1/16th of a 32-bit one. That factor of 16 is the crux
of Dally's argument — and it compounds with memory-bandwidth savings, since
narrow values are also cheaper to move and store.
"""
    ),
    md(
        """
## 2. FP16 vs BF16: the training showdown

Both are 16 bits. FP16 spends more bits on the mantissa (better precision) but
has only a 5-bit exponent → `max ≈ 65504`. BF16 keeps FP32's 8-bit exponent
(`max ≈ 3.4e38`) at the cost of precision.

During training, activations and gradients routinely exceed 65504. **FP16
overflows to `inf`; BF16 sails through.** This is why modern training defaults to
BF16.
"""
    ),
    code(
        """
# A realistic-ish scenario: sum of squares of a wide activation vector.
rng = np.random.default_rng(0)
acts = rng.standard_normal(4096).astype(np.float32) * 300.0   # large activations

def sum_sq(dtype):
    x = jnp.asarray(acts, dtype)
    with np.errstate(over="ignore"):
        return jnp.sum(x * x)          # squares can be ~ (300)^2 = 9e4 -> FP16 overflow

print("float32  sum of squares:", sum_sq(jnp.float32))
print("bfloat16 sum of squares:", sum_sq(jnp.bfloat16))
print("float16  sum of squares:", sum_sq(jnp.float16), " <- overflowed")
"""
    ),
    md(
        """
`300² = 90000 > 65504`, so squaring alone overflows FP16 element-wise. BF16
matches FP32's magnitude (with less precision). **Range, not precision, is what
usually kills training in low bits** — hence BF16's design.
"""
    ),
    md(
        """
## 3. FP8: two formats for two jobs

FP8 comes in two flavours, and the split mirrors the forward/backward pass:

- **E4M3** (4 exp, 3 mantissa, `max=448`): more precision, less range. Used for
  **weights & activations** in the forward pass.
- **E5M2** (5 exp, 2 mantissa, `max=57344`): more range, less precision. Used for
  **gradients** in the backward pass, which span a huge dynamic range.
"""
    ),
    code(
        """
e4m3, e5m2 = ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2
print(f"E4M3: max={ml_dtypes.finfo(e4m3).max:>7}  eps={ml_dtypes.finfo(e4m3).eps}")
print(f"E5M2: max={ml_dtypes.finfo(e5m2).max:>7}  eps={ml_dtypes.finfo(e5m2).eps}")

# Round-trip a value that only E5M2's range can hold.
big_grad = 5000.0
print(f"\\n{big_grad} in E4M3 ->", float(np.array(big_grad, e4m3)), "(saturates/overflows)")
print(f"{big_grad} in E5M2 ->", float(np.array(big_grad, e5m2)), "(fits, coarse)")

# ...and a value where E4M3's extra mantissa bit gives better precision.
val = 1.1
print(f"\\n{val} in E4M3 ->", float(np.array(val, e4m3)), "(closer)")
print(f"{val} in E5M2 ->", float(np.array(val, e5m2)), "(coarser)")
"""
    ),
    md(
        """
E5M2 holds 5000 (E4M3's max is 448); E4M3 represents 1.1 more accurately. Neither
is "better" — they're specialised, which is the whole point of a format zoo.
"""
    ),
    md(
        """
## 4. Measuring rounding error per format

Let's quantify the precision cost directly: take FP32 values, round-trip them
through each narrower format, and look at the error distribution.
"""
    ),
    code(
        """
rng = np.random.default_rng(1)
x = rng.standard_normal(50_000).astype(np.float32)   # values near 1.0 in magnitude

def roundtrip(x, dt):
    return np.asarray(np.asarray(x, dt), np.float32)

formats = {
    "bfloat16": jnp.bfloat16,
    "float16": jnp.float16,
    "e4m3": ml_dtypes.float8_e4m3fn,
    "e5m2": ml_dtypes.float8_e5m2,
}

plt.figure(figsize=(8, 4))
for name, dt in formats.items():
    err = roundtrip(x, dt) - x
    rms = np.sqrt(np.mean(err ** 2))
    plt.hist(err, bins=120, histtype="step", label=f"{name} (rms={rms:.4f})")
plt.legend(); plt.xlabel("rounding error (format - fp32)"); plt.ylabel("count")
plt.title("Rounding error by format on N(0,1) data"); plt.xlim(-0.3, 0.3)
plt.tight_layout(); plt.show()
"""
    ),
    md(
        """
Wider mantissas (FP16 > BF16 > E4M3 > E5M2) give tighter error. Note FP16 is the
*most precise* here — its problem is range, not precision. On well-scaled data in
`[-1, 1]`, FP16 would actually be a fine choice; it's the tails of real training
that break it.
"""
    ),
    md(
        """
---

## 🧪 Exercise

Construct a weight matrix `W` that **overflows FP16 but not BF16** during a
matrix multiply, and confirm it.

1. Make `W` (shape `(256, 256)`) with entries around a few hundred, so that dot
   products of rows/cols exceed 65504.
2. Compute `W @ W` in float16 and in bfloat16.
3. Show the float16 result contains `inf` (`jnp.isinf(...).any()`) while bfloat16
   does not.

> **Hint:** each output entry is a sum of 256 products of ~200×200 = 40000.
> Even a few such terms blow past FP16's 65504 ceiling.
"""
    ),
    code(
        """
# YOUR CODE HERE — reference solution follows.
rng = np.random.default_rng(7)
W = (rng.standard_normal((256, 256)).astype(np.float32) * 50.0 + 200.0)

def matmul_in(dtype):
    w = jnp.asarray(W, dtype)
    with np.errstate(over="ignore"):
        return w @ w

out16 = matmul_in(jnp.float16)
outbf = matmul_in(jnp.bfloat16)
print("float16  W@W has inf? ", bool(jnp.isinf(out16).any()))
print("bfloat16 W@W has inf? ", bool(jnp.isinf(outbf).any()))
assert jnp.isinf(out16).any() and not jnp.isinf(outbf).any()
print("Confirmed: FP16 overflows, BF16 survives — same bits, different range. ✔")
"""
    ),
    md(
        """
**Takeaways**

- Multiply energy scales with bits² → halving precision is ~4× cheaper per op,
  and cheaper still in memory traffic. This drove ~16× of NVIDIA's 1000× decade.
- BF16 beats FP16 for training by keeping FP32's dynamic range.
- FP8 splits into E4M3 (precision, forward) and E5M2 (range, backward).
- Rounding error tracks mantissa width; overflow tracks exponent width. Know
  which one your workload is limited by.

Next: **04 · Quantization** — going below 8 bits with integer grids.
"""
    ),
]


# ===========================================================================
# Notebook 04 — Quantization
# ===========================================================================

nb04 = [
    md(
        """
# 04 · Quantization: Compressing Weights & Activations

**AI Numerics, Lesson 4 of 5**

Floating point is *itself* a quantization of the real line. But for inference we
can go further and map weights onto a small **integer** grid — INT8, INT4, even
lower. This lesson builds the two core quantizers from scratch, measures their
error, and shows how granularity (per-tensor → per-channel → per-group) buys back
accuracy.

**You will build:**
1. Quantization as an affine map to an integer grid.
2. Symmetric **absmax** quantization.
3. Asymmetric **affine** (zero-point) quantization.
4. Error vs. distribution shape.
5. Per-tensor vs per-channel vs per-group granularity.
6. A tiny post-training quantization (PTQ) demo on an MLP.
"""
    ),
    SETUP,
    md(
        """
## 1. The quantization equation

Every uniform quantizer is an affine map from floats to integers:

$$ q = \\text{clip}\\!\\left(\\text{round}\\!\\left(\\frac{x}{s}\\right) + z,\\; q_{min},\\; q_{max}\\right) $$

and back:

$$ \\hat{x} = (q - z)\\, s $$

- `s` (**scale**) is the step size between adjacent integers.
- `z` (**zero-point**) is the integer that represents real 0.0.
- **Symmetric** quantizers fix `z = 0`; **asymmetric** ones fit `z` to the data.

The utilities `quant_absmax`, `quant_affine`, and `dequant` in `utils.py`
implement exactly this.
"""
    ),
    code(
        """
from utils import quant_absmax, quant_affine, dequant, quant_error

x = np.array([-0.9, -0.2, 0.0, 0.35, 1.4], dtype=np.float32)
q, s = quant_absmax(x, n_bits=8)
print("absmax  q:", q, " scale=", f"{s:.4f}")
print("dequant  :", dequant(q, s))
print("error    :", quant_error(x, dequant(q, s)))
"""
    ),
    md(
        """
## 2. Symmetric absmax quantization

Scale by the largest magnitude so `±max(|x|)` land on `±(2^{b-1}-1)`. Zero maps
exactly to integer 0. Simple, symmetric, and the default for weights that are
roughly centred on zero.

$$ s = \\frac{\\max|x|}{2^{b-1}-1}, \\qquad z = 0 $$
"""
    ),
    code(
        """
rng = np.random.default_rng(0)
w = rng.standard_normal(10_000).astype(np.float32)   # zero-centred weights

for b in [8, 4, 2]:
    q, s = quant_absmax(w, n_bits=b)
    err = quant_error(w, dequant(q, s))
    print(f"INT{b}: levels={2**b:>3}  scale={s:.4f}  "
          f"mse={err['mse']:.2e}  max_abs_err={err['max_abs_error']:.4f}")
"""
    ),
    md(
        """
Halving the bit-width roughly doubles the step size and ~quadruples the MSE —
the same bits² relationship, now in reverse. INT4 is already visibly lossy on
Gaussian weights; making it usable is what the rest of this lesson is about.
"""
    ),
    md(
        """
## 3. Asymmetric affine quantization

When data is **not** centred on zero — e.g. post-ReLU activations that are all
non-negative — a symmetric grid wastes half its codes on values that never occur.
The affine quantizer fits a zero-point so the grid spans the actual `[min, max]`.
"""
    ),
    code(
        """
relu_acts = np.abs(rng.standard_normal(10_000)).astype(np.float32)   # all >= 0

qa, sa = quant_absmax(relu_acts, n_bits=4)
qf, sf, zf = quant_affine(relu_acts, n_bits=4)

err_absmax = quant_error(relu_acts, dequant(qa, sa))
err_affine = quant_error(relu_acts, dequant(qf, sf, zf))
print(f"INT4 absmax (symmetric) : mse={err_absmax['mse']:.2e}   zero_point=0")
print(f"INT4 affine  (asymmetric): mse={err_affine['mse']:.2e}   zero_point={zf}")
print(f"affine is {err_absmax['mse']/err_affine['mse']:.1f}× lower MSE on one-sided data")
"""
    ),
    md(
        """
On one-sided data the asymmetric quantizer uses all `2^b` codes across `[0, max]`
instead of wasting the negative half → several× lower error. For zero-centred
weights the two are essentially equal, so symmetric is preferred there (no
zero-point to store or add).
"""
    ),
    md(
        """
## 4. Error depends on the distribution

Quantization error isn't a fixed property of the bit-width — it depends on how
the data fills the range. Outliers are especially costly: they stretch the scale,
coarsening the step for the bulk of values huddled near zero.
"""
    ),
    code(
        """
base = rng.standard_normal(10_000).astype(np.float32)
with_outlier = base.copy()
with_outlier[0] = 50.0                 # one giant outlier

for label, data in [("clean N(0,1)", base), ("+1 outlier(50)", with_outlier)]:
    q, s = quant_absmax(data, n_bits=8)
    err = quant_error(data, dequant(q, s))
    print(f"{label:>16}: scale={s:.4f}  mse(bulk)={quant_error(data[1:], dequant(q,s)[1:])['mse']:.2e}")
"""
    ),
    md(
        """
A single outlier inflates the scale ~25×, so every ordinary value is quantized
far more coarsely. This is *the* central problem in LLM quantization, and it
motivates finer granularity (below) and outlier-handling tricks (Hadamard
rotations, per-group scales) used in NVFP4 and friends.
"""
    ),
    md(
        """
## 5. Granularity: per-tensor → per-channel → per-group

Instead of one scale for a whole tensor, use a scale **per output channel** (row)
or **per small group** of weights (e.g. 128 contiguous values). More scales =
more overhead, but each scale adapts to a narrower range → less error, and
outliers are contained within their group.
"""
    ),
    code(
        """
# Weight matrix where each row (output channel) has a very different magnitude.
n_out, n_in = 64, 512
row_scale = np.geomspace(0.01, 10.0, n_out).astype(np.float32)[:, None]
W = (rng.standard_normal((n_out, n_in)).astype(np.float32)) * row_scale

def per_tensor(W, b):
    q, s = quant_absmax(W, b); return dequant(q, s)

def per_channel(W, b):
    out = np.empty_like(W)
    for r in range(W.shape[0]):
        q, s = quant_absmax(W[r], b); out[r] = dequant(q, s)
    return out

def per_group(W, b, g=128):
    out = np.empty_like(W)
    for r in range(W.shape[0]):
        for c0 in range(0, W.shape[1], g):
            sl = slice(c0, c0 + g)
            q, s = quant_absmax(W[r, sl], b); out[r, sl] = dequant(q, s)
    return out

for name, fn in [("per-tensor", per_tensor),
                 ("per-channel", per_channel),
                 ("per-group(128)", per_group)]:
    e = quant_error(W, fn(W, 4))
    print(f"INT4 {name:>15}: mse={e['mse']:.2e}  rel_err={e['relative_error_pct']:.1f}%")
"""
    ),
    md(
        """
Per-channel crushes per-tensor error here because the row magnitudes span 1000×;
one global scale can't serve both the 0.01 rows and the 10 rows. Per-group goes
further. The cost is storing more scales — the accuracy/memory knob at the heart
of modern quantization formats (MXFP8's 32-value blocks, NVFP4's groups).
"""
    ),
    md(
        """
## 6. A tiny PTQ demo

Post-training quantization (PTQ) takes an already-trained model and quantizes its
weights with no retraining. Let's quantize a small random MLP's weights to INT4
and measure how much its outputs drift — the practical question PTQ always asks.
"""
    ),
    code(
        """
# A 3-layer MLP with random weights; measure output change after INT4 weight quant.
def make_mlp(sizes, seed=0):
    r = np.random.default_rng(seed)
    return [ (r.standard_normal((a, b)).astype(np.float32) / np.sqrt(a))
             for a, b in zip(sizes[:-1], sizes[1:]) ]

def forward(Ws, x):
    for i, W in enumerate(Ws):
        x = x @ W
        if i < len(Ws) - 1:
            x = np.maximum(x, 0.0)     # ReLU
    return x

Ws = make_mlp([128, 256, 256, 10])
x = np.random.default_rng(1).standard_normal((32, 128)).astype(np.float32)

Ws_q_channel = [per_channel(W, 4) for W in Ws]   # per-channel INT4 weights
Ws_q_tensor  = [per_tensor(W, 4)  for W in Ws]

ref   = forward(Ws, x)
q_ch  = forward(Ws_q_channel, x)
q_te  = forward(Ws_q_tensor, x)
print("per-tensor INT4  output rel-err:", f"{quant_error(ref, q_te)['relative_error_pct']:.1f}%")
print("per-channel INT4 output rel-err:", f"{quant_error(ref, q_ch)['relative_error_pct']:.1f}%")
"""
    ),
    md(
        """
---

## 🧪 Exercise

Implement **per-channel** quantization yourself and confirm it beats per-tensor on
a matrix with a few outlier columns.

1. Build `W` (shape `(32, 256)`) from `N(0,1)`, then multiply **3 columns** by 30
   to create outlier channels.
2. Write `my_per_channel(W, b)` that quantizes each **row** with its own absmax
   scale (use `quant_absmax` + `dequant` from utils).
3. Compare `quant_error` of per-tensor vs your per-channel at INT4.

> **Hint:** the outlier columns blow up the *global* absmax, so per-tensor pays
> for them everywhere; a per-row scale keeps most rows tight. (For outliers that
> run *along* columns, per-group is the better axis — worth pondering.)
"""
    ),
    code(
        """
# YOUR CODE HERE — reference solution follows.
rng = np.random.default_rng(3)
W = rng.standard_normal((32, 256)).astype(np.float32)
W[:, [10, 100, 200]] *= 30.0     # 3 outlier columns

def my_per_channel(W, b):
    out = np.empty_like(W)
    for r in range(W.shape[0]):
        q, s = quant_absmax(W[r], b)
        out[r] = dequant(q, s)
    return out

pt = dequant(*quant_absmax(W, 4))
pc = my_per_channel(W, 4)
print("per-tensor  INT4 mse:", f"{quant_error(W, pt)['mse']:.2e}")
print("per-channel INT4 mse:", f"{quant_error(W, pc)['mse']:.2e}")
assert quant_error(W, pc)["mse"] <= quant_error(W, pt)["mse"]
print("per-channel wins (or ties) ✔")
"""
    ),
    md(
        """
**Takeaways**

- Quantization = affine map to an integer grid: `q = round(x/s) + z`.
- Symmetric absmax for zero-centred weights; asymmetric affine for one-sided data.
- Error scales with step size (≈ range / 2^b); **outliers are the enemy**.
- Finer granularity (per-channel, per-group) buys accuracy at the cost of storing
  more scales — the core lever in MXFP8/NVFP4.

Next: **05 · Mixed Precision** — combining all of this into a stable training/
inference recipe.
"""
    ),
]


# ===========================================================================
# Notebook 05 — Mixed Precision
# ===========================================================================

nb05 = [
    md(
        """
# 05 · Mixed Precision: Putting It All Together

**AI Numerics, Lesson 5 of 5**

Real systems don't pick one format — they use a *mix*: low precision where it's
cheap and safe, high precision where stability demands it. This capstone lesson
assembles the recipe: casting, loss scaling, high-precision accumulation, and the
memory math that makes it all worthwhile.

**You will cover:**
1. Casting between precisions in JAX.
2. Loss scaling — rescuing FP16 gradients from underflow.
3. Why accumulation must stay in FP32.
4. The memory budget: FP32 → BF16 → INT8 → INT4.
5. A practical precision cheat-sheet.
6. Capstone: train an MLP in FP32 vs BF16 and compare.
"""
    ),
    SETUP,
    md(
        """
## 1. Casting in JAX

Casting is explicit: `.astype(...)` or `jax.lax.convert_element_type`. The pattern
in mixed precision is **compute in low, keep a master copy in high**.
"""
    ),
    code(
        """
x = jnp.array([1.0, 1.5, 2.5, 3.14159], dtype=jnp.float32)
print("float32 :", x)
print("bfloat16:", x.astype(jnp.bfloat16))               # loses mantissa bits
print("back to f32:", x.astype(jnp.bfloat16).astype(jnp.float32))
print("float16 :", x.astype(jnp.float16))
# Round-trip error from a single downcast:
print("bf16 round-trip abs error:", np.abs(np.asarray(x) - np.asarray(x.astype(jnp.bfloat16), np.float32)))
"""
    ),
    md(
        """
## 2. Loss scaling: saving FP16 gradients

FP16's small range cuts both ways: big activations overflow (Lesson 3), and
*small gradients underflow to zero*. Gradients often live near `1e-4`–`1e-7`,
right at FP16's subnormal edge, so they silently vanish.

**Loss scaling** multiplies the loss by a large constant `S` before backprop
(scaling every gradient up by `S` via the chain rule), then divides the
gradients by `S` before the optimizer step. The gradients spend their journey
through FP16 in a representable range.
"""
    ),
    code(
        """
# Simulate a gradient that underflows in FP16 without scaling.
grad_f32 = jnp.array(1e-8, dtype=jnp.float32)      # a tiny but real gradient

no_scale = grad_f32.astype(jnp.float16)
print("grad in FP16, no scaling :", no_scale, "  <- flushed to exactly 0")

S = jnp.float32(2**16)                              # loss scale
scaled = (grad_f32 * S).astype(jnp.float16)         # computed in FP16 during backward
recovered = scaled.astype(jnp.float32) / S          # unscale before optimizer step
print("grad in FP16, scaled by 2^16 then unscaled:", recovered)
print("relative error vs true:", float(abs(recovered - grad_f32) / grad_f32))
"""
    ),
    md(
        """
Without scaling the gradient underflows to (sub)zero and the weight never
updates. With `S = 2^16` it survives the FP16 round-trip and unscales back to
nearly the true value. BF16, with FP32's range, usually needs **no** loss
scaling — another reason it's the default.
"""
    ),
    md(
        """
## 3. Accumulate in FP32

Tensor Cores multiply in low precision but **accumulate in FP32**. Here's why:
summing thousands of low-precision products in low precision loses terms to the
non-associativity and eps effects from Lesson 2. The fix is a wide accumulator.
"""
    ),
    code(
        """
# Dot product of length-N vectors: low-precision accumulate vs FP32 accumulate.
N = 4096
rng = np.random.default_rng(0)
a = rng.standard_normal(N).astype(np.float32)
b = rng.standard_normal(N).astype(np.float32)
ref = float(np.dot(a.astype(np.float64), b.astype(np.float64)))

def dot_lowacc(a, b, dt):
    a16, b16 = jnp.asarray(a, dt), jnp.asarray(b, dt)
    acc = jnp.asarray(0.0, dt)
    prods = (a16 * b16)
    for p in prods:                    # accumulate in the low dtype
        acc = (acc + p).astype(dt)
    return float(acc)

def dot_f32acc(a, b, dt):
    a16, b16 = jnp.asarray(a, dt), jnp.asarray(b, dt)
    return float(jnp.sum((a16 * b16).astype(jnp.float32)))   # products low, sum in FP32

print("reference (f64)          :", ref)
print("bf16 inputs, bf16 accum  :", dot_lowacc(a, b, jnp.bfloat16))
print("bf16 inputs, fp32 accum  :", dot_f32acc(a, b, jnp.bfloat16))
"""
    ),
    md(
        """
The FP32-accumulate version is far closer to the reference. This is the standard
Tensor-Core contract: **inputs and multiplies in BF16/FP8, accumulation in FP32.**
The same rule applies to softmax denominators and LayerNorm statistics — keep the
*reduction* wide even when the data is narrow.
"""
    ),
    md(
        """
## 4. The memory budget

Precision is also about *storage and bandwidth*. For a model with `P` parameters,
weight memory is `P × bytes_per_param`. This is why quantization is what lets big
LLMs fit on small GPUs.
"""
    ),
    code(
        """
P = 7e9  # a 7-billion-parameter model
bytes_per = {"FP32": 4, "BF16/FP16": 2, "FP8/INT8": 1, "INT4": 0.5}
print(f"Weight memory for a {P/1e9:.0f}B-parameter model:\\n")
base = None
for fmt, bpp in bytes_per.items():
    gb = P * bpp / 1e9
    if base is None:
        base = gb
    print(f"  {fmt:>10}: {gb:6.1f} GB   ({base/gb:.0f}× smaller than FP32)")
"""
    ),
    md(
        """
FP32 needs 28 GB just for weights (won't fit a 24 GB consumer GPU); INT4 needs
3.5 GB (fits comfortably). Combined with the bits² compute savings, this is the
full economic case for the precision ladder.
"""
    ),
    md(
        """
## 5. Precision cheat-sheet

A practical mapping of *what precision goes where* in a modern mixed-precision
system, synthesised from everything so far:

| Quantity | Typical precision | Why |
|---|---|---|
| Weights (storage) | INT4 / FP8 / BF16 | memory-bound; quantize aggressively |
| Activations | BF16 (or FP8) | need FP32-like range, not precision |
| Matmul inputs | BF16 / FP8 | cheap multiplies (bits²) |
| **Accumulators** | **FP32** | reductions lose bits in low precision |
| Master weights | FP32 | tiny updates must not underflow |
| Loss / softmax sum | FP32 | `exp` + reduction are unstable narrow |
| Gradients (FP16 path) | FP16 **+ loss scaling** | avoid underflow |
| Gradients (BF16 path) | BF16 | range covers gradients; no scaling |
"""
    ),
    md(
        """
## 6. Capstone: train an MLP in FP32 vs BF16

Let's tie it together with a real (tiny) training loop on a synthetic regression
task, implemented from scratch so every cast is visible. We train the *same*
network in full FP32 and in a BF16-compute / FP32-master-weights mixed setup, and
compare convergence.
"""
    ),
    code(
        """
# Synthetic regression: y = sin of a linear combination of inputs.
rng = np.random.default_rng(0)
Ntr, D, H = 2000, 16, 64
X = rng.standard_normal((Ntr, D)).astype(np.float32)
# Keep the pre-activation range gentle so the target is genuinely learnable
# (sin of a wide-range argument is nearly noise and won't train).
true_w = (rng.standard_normal((D, 1)) * 0.2).astype(np.float32)
Y = np.sin(X @ true_w).astype(np.float32)

def init(seed=0):
    r = np.random.default_rng(seed)
    W1 = (r.standard_normal((D, H)) / np.sqrt(D)).astype(np.float32)
    W2 = (r.standard_normal((H, 1)) / np.sqrt(H)).astype(np.float32)
    return [W1, W2]

def loss_and_grads(params, X, Y, compute_dtype):
    W1, W2 = [p.astype(compute_dtype) for p in params]   # cast to compute precision
    Xc = jnp.asarray(X, compute_dtype)
    def fwd(W1, W2):
        h = jnp.maximum(Xc @ W1, 0.0)
        pred = (h @ W2).astype(jnp.float32)              # accumulate/output in FP32
        return jnp.mean((pred - jnp.asarray(Y)) ** 2)
    l, (g1, g2) = jax.value_and_grad(fwd, argnums=(0, 1))(W1, W2)
    return float(l), [np.asarray(g1, np.float32), np.asarray(g2, np.float32)]  # grads in FP32

def train(compute_dtype, steps=200, lr=0.1):
    params = init()                     # FP32 master weights
    losses = []
    for _ in range(steps):
        l, grads = loss_and_grads(params, X, Y, compute_dtype)
        params = [p - lr * g for p, g in zip(params, grads)]   # update in FP32
        losses.append(l)
    return losses

loss_fp32 = train(jnp.float32)
loss_bf16 = train(jnp.bfloat16)

plt.figure(figsize=(7, 4))
plt.plot(loss_fp32, label="FP32 compute")
plt.plot(loss_bf16, label="BF16 compute, FP32 master/accum", linestyle="--")
plt.yscale("log"); plt.xlabel("step"); plt.ylabel("MSE loss (log)")
plt.title("Mixed precision converges alongside FP32"); plt.legend()
plt.tight_layout(); plt.show()
print(f"final loss  FP32: {loss_fp32[-1]:.4f}   BF16-mixed: {loss_bf16[-1]:.4f}")
"""
    ),
    md(
        """
The BF16-compute run tracks FP32 closely because we kept the **accumulator,
master weights, and updates in FP32** — precisely the recipe from the cheat-sheet.
Try switching `compute_dtype` to `jnp.float16` *without* loss scaling and watch it
struggle; then imagine adding the scaling from section 2.

---

## 🧪 Exercise

Quantify the mixed-precision advantage and stress it.

1. Add a third curve: train with `compute_dtype = jnp.float16` (no loss scaling).
   Does it keep up, diverge, or NaN?
2. Compute the **memory** for storing this MLP's weights in FP32 vs BF16 vs INT4
   (reuse the byte-per-param table from section 4).
3. **Bonus:** implement loss scaling in `loss_and_grads` (multiply loss by `S`
   before grad, divide grads by `S` after) and see if it stabilises the FP16 run.

> **Hint:** with such small, well-scaled synthetic data FP16 may actually do fine
> — the failure modes appear when activations/gradients grow. That's itself the
> lesson: stability is workload-dependent, which is why robust systems default to
> BF16 + FP32 accumulation.
"""
    ),
    code(
        """
# YOUR CODE HERE — reference exploration follows.
loss_fp16 = train(jnp.float16)
plt.figure(figsize=(7, 4))
plt.plot(loss_fp32, label="FP32")
plt.plot(loss_bf16, label="BF16-mixed", linestyle="--")
plt.plot(loss_fp16, label="FP16 (no loss scaling)", linestyle=":")
plt.yscale("log"); plt.legend(); plt.xlabel("step"); plt.ylabel("MSE (log)")
plt.title("FP32 vs BF16 vs FP16"); plt.tight_layout(); plt.show()

n_params = D * H + H * 1
for fmt, bpp in {"FP32": 4, "BF16": 2, "INT4": 0.5}.items():
    print(f"{fmt:>5}: {n_params} params -> {n_params*bpp} bytes")
print(f"\\nfinal losses -> FP32:{loss_fp32[-1]:.4f}  BF16:{loss_bf16[-1]:.4f}  FP16:{loss_fp16[-1]:.4f}")
"""
    ),
    md(
        """
**Takeaways & course wrap-up**

You've gone from raw bits to a working mixed-precision trainer:

1. **Formats** are sign+exponent+mantissa; exponent=range, mantissa=precision.
2. **Pitfalls** — cancellation, non-associativity, `exp` overflow — make
   algebraically-equal code numerically unequal; reductions need care.
3. **AI formats** trade precision for bits²-cheaper compute; BF16 keeps range,
   FP8 specialises E4M3/E5M2.
4. **Quantization** maps weights to integer grids; granularity fights outliers.
5. **Mixed precision** = low-precision compute + FP32 accumulation/master weights
   (+ loss scaling for FP16). This recipe is why modern models are fast *and*
   stable.

This is the heart of Bill Dally's thesis: **better number representation was the
single biggest lever in a decade of AI hardware progress.** Now you can wield it.
"""
    ),
]


if __name__ == "__main__":
    build("01_ieee754_basics.ipynb", nb01)
    build("02_precision_pitfalls.ipynb", nb02)
    build("03_ai_number_formats.ipynb", nb03)
    build("04_quantization.ipynb", nb04)
    build("05_mixed_precision.ipynb", nb05)
