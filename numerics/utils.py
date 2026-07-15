#!/usr/bin/env python3
"""Shared utilities for the AI Numerics tutorial.

These helpers are used across the tutorial notebooks to inspect floating-point
representations and to experiment with quantization. Everything here runs on
CPU with only numpy / jax / ml_dtypes, so it works on Colab, a laptop, or a GPU
box unchanged.

Run this file directly to execute the built-in self-tests:

    python utils.py
"""

import struct

import numpy as np
import ml_dtypes


# ---------------------------------------------------------------------------
# Floating-point format inspection
# ---------------------------------------------------------------------------

# (exponent_bits, mantissa_bits) for the formats we study in the tutorial.
# The sign bit is always 1, so total bits = 1 + exponent_bits + mantissa_bits.
FORMAT_LAYOUT = {
    "float64": (11, 52),
    "float32": (8, 23),
    "float16": (5, 10),
    "bfloat16": (8, 7),
    "float8_e4m3fn": (4, 3),
    "float8_e5m2": (5, 2),
    "float4_e2m1fn": (2, 1),
}


def _numpy_dtype(dtype):
    """Resolve a dtype name or object to a concrete numpy/ml_dtypes dtype."""
    if isinstance(dtype, str):
        if hasattr(np, dtype):
            return np.dtype(dtype)
        if hasattr(ml_dtypes, dtype):
            return np.dtype(getattr(ml_dtypes, dtype))
        raise ValueError(f"Unknown dtype name: {dtype!r}")
    return np.dtype(dtype)


def bits(x, dtype="float32"):
    """Return the raw bit pattern of a scalar, split by field.

    The result is a string ``"s | eeee | mmm"`` where ``s`` is the sign bit,
    the ``e`` group is the exponent field and the ``m`` group is the mantissa
    (fraction) field. This makes it easy to *see* how a value is stored.

    Args:
        x: A python/numpy scalar to encode.
        dtype: The floating-point format to encode ``x`` in. Accepts a name
            (e.g. ``"bfloat16"``, ``"float8_e4m3fn"``) or a dtype object.

    Returns:
        A ``str`` with the sign, exponent, and mantissa fields separated by
        ``" | "``.
    """
    np_dtype = _numpy_dtype(dtype)
    name = np_dtype.name if np_dtype.name in FORMAT_LAYOUT else str(dtype)
    if name not in FORMAT_LAYOUT:
        raise ValueError(f"No known bit layout for dtype {name!r}")
    exp_bits, mant_bits = FORMAT_LAYOUT[name]
    total_bits = 1 + exp_bits + mant_bits

    # Encode the scalar into the target dtype, then read back its raw bytes as
    # an unsigned integer of the same width.
    scalar = np.array(x, dtype=np_dtype)
    raw = scalar.tobytes()
    as_int = int.from_bytes(raw, byteorder="little", signed=False)

    bitstr = format(as_int, f"0{total_bits}b")
    sign = bitstr[0]
    exponent = bitstr[1 : 1 + exp_bits]
    mantissa = bitstr[1 + exp_bits :]
    return f"{sign} | {exponent} | {mantissa}"


def format_info(dtype):
    """Return a dict summarising a floating-point format.

    Args:
        dtype: A dtype name or object (numpy or ml_dtypes).

    Returns:
        dict with keys: ``name``, ``total_bits``, ``exponent_bits``,
        ``mantissa_bits``, ``eps`` (machine epsilon), ``max`` (largest finite
        value), ``smallest_normal``, and ``smallest_subnormal``.
    """
    np_dtype = _numpy_dtype(dtype)
    name = np_dtype.name

    # ml_dtypes.finfo covers both the standard and the low-precision formats.
    fi = ml_dtypes.finfo(np_dtype)
    exp_bits, mant_bits = FORMAT_LAYOUT.get(name, (None, None))

    # tiny is the smallest positive *normal* value; smallest_subnormal fills
    # the gap between 0 and tiny using gradual underflow.
    smallest_subnormal = getattr(fi, "smallest_subnormal", None)

    return {
        "name": name,
        "total_bits": (1 + exp_bits + mant_bits) if exp_bits is not None else fi.bits,
        "exponent_bits": exp_bits,
        "mantissa_bits": mant_bits,
        "eps": float(fi.eps),
        "max": float(fi.max),
        "smallest_normal": float(fi.tiny),
        "smallest_subnormal": (
            float(smallest_subnormal) if smallest_subnormal is not None else None
        ),
    }


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------


def quant_absmax(x, n_bits=8):
    """Symmetric absmax quantization to a signed integer grid.

    Maps the largest-magnitude value to the edge of the signed integer range,
    so zero maps exactly to zero (a *symmetric* quantizer with no zero-point).

    Args:
        x: Array-like of floats to quantize.
        n_bits: Bit-width of the integer grid (e.g. 8 -> range [-127, 127]).

    Returns:
        Tuple ``(q, scale)`` where ``q`` is the integer array and ``scale`` is
        the (scalar) step size such that ``x ~= q * scale``.
    """
    x = np.asarray(x, dtype=np.float32)
    qmax = 2 ** (n_bits - 1) - 1  # e.g. 127 for int8
    amax = np.max(np.abs(x))
    scale = amax / qmax if amax > 0 else 1.0
    q = np.clip(np.round(x / scale), -qmax, qmax).astype(np.int32)
    return q, scale


def quant_affine(x, n_bits=8):
    """Asymmetric affine quantization to an unsigned integer grid.

    Uses a zero-point so the full ``[min, max]`` range of ``x`` maps onto the
    unsigned integer grid ``[0, 2**n_bits - 1]``. This is more accurate than
    absmax for skewed (non zero-centred) distributions.

    Args:
        x: Array-like of floats to quantize.
        n_bits: Bit-width of the integer grid (e.g. 8 -> range [0, 255]).

    Returns:
        Tuple ``(q, scale, zero_point)`` such that
        ``x ~= (q - zero_point) * scale``.
    """
    x = np.asarray(x, dtype=np.float32)
    qmin, qmax = 0, 2 ** n_bits - 1

    # Include zero in the represented range (the convention used by PyTorch and
    # TFLite). This guarantees that real 0.0 is exactly representable and keeps
    # the integer zero_point inside [qmin, qmax] even for one-sided data.
    xmin = min(float(np.min(x)), 0.0)
    xmax = max(float(np.max(x)), 0.0)
    if xmax == xmin:
        # Degenerate constant input: put everything at a single grid point.
        return np.zeros_like(x, dtype=np.int32), 1.0, 0

    scale = (xmax - xmin) / (qmax - qmin)
    zero_point = int(np.round(qmin - xmin / scale))
    zero_point = int(np.clip(zero_point, qmin, qmax))
    q = np.clip(np.round(x / scale) + zero_point, qmin, qmax).astype(np.int32)
    return q, scale, zero_point


def dequant(q, scale, zero_point=0):
    """Reconstruct floats from an integer array produced by a quantizer.

    Args:
        q: Integer array.
        scale: Step size.
        zero_point: Integer offset (0 for symmetric quantizers).

    Returns:
        A float32 array approximating the original values.
    """
    q = np.asarray(q, dtype=np.float32)
    return (q - zero_point) * scale


def quant_error(x, x_approx):
    """Summarise the error between original and reconstructed values.

    Args:
        x: Original float array.
        x_approx: Reconstructed float array (same shape).

    Returns:
        dict with ``mse``, ``max_abs_error`` and ``relative_error_pct``
        (mean absolute error as a percentage of the mean magnitude of ``x``).
    """
    x = np.asarray(x, dtype=np.float32)
    x_approx = np.asarray(x_approx, dtype=np.float32)
    abs_err = np.abs(x - x_approx)
    denom = np.mean(np.abs(x))
    rel_pct = float(100.0 * np.mean(abs_err) / denom) if denom > 0 else 0.0
    return {
        "mse": float(np.mean(abs_err ** 2)),
        "max_abs_error": float(np.max(abs_err)),
        "relative_error_pct": rel_pct,
    }


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


def _run_self_tests():
    # bits(): 1.0 in float32 is 0 sign, biased exponent 127 (01111111),
    # zero mantissa.
    assert bits(1.0, "float32") == "0 | 01111111 | 00000000000000000000000", bits(
        1.0, "float32"
    )
    # -2.0 in float16: sign 1, exponent = bias(15)+1 = 16 = 10000, mantissa 0.
    assert bits(-2.0, "float16") == "1 | 10000 | 0000000000", bits(-2.0, "float16")

    # format_info() known constants.
    fp16 = format_info("float16")
    assert abs(fp16["max"] - 65504.0) < 1.0, fp16["max"]
    bf16 = format_info("bfloat16")
    assert bf16["exponent_bits"] == 8 and bf16["mantissa_bits"] == 7
    assert bf16["max"] > 3.0e38, bf16["max"]
    e4m3 = format_info("float8_e4m3fn")
    assert abs(e4m3["max"] - 448.0) < 1.0, e4m3["max"]

    # Quantization round-trips: reconstruction error bounded by half a step.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(10_000).astype(np.float32)

    q, scale = quant_absmax(x, n_bits=8)
    x_hat = dequant(q, scale)
    assert np.max(np.abs(x - x_hat)) <= scale, "absmax error exceeds one step"
    assert q.min() >= -127 and q.max() <= 127

    q, scale, zp = quant_affine(x, n_bits=8)
    x_hat = dequant(q, scale, zp)
    assert np.max(np.abs(x - x_hat)) <= scale, "affine error exceeds one step"
    assert q.min() >= 0 and q.max() <= 255

    # Affine should beat absmax on one-sided data (e.g. post-ReLU activations):
    # symmetric absmax wastes the whole negative half of its grid, while affine
    # spreads all levels across [0, max].
    relu_like = np.abs(rng.standard_normal(5000)).astype(np.float32)
    qa, sa = quant_absmax(relu_like, 8)
    qf, sf, zf = quant_affine(relu_like, 8)
    err_absmax = quant_error(relu_like, dequant(qa, sa))["mse"]
    err_affine = quant_error(relu_like, dequant(qf, sf, zf))["mse"]
    assert err_affine < err_absmax, (err_affine, err_absmax)

    print("All utils.py self-tests passed.")


if __name__ == "__main__":
    _run_self_tests()
