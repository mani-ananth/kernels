# AI Numerics — A Hands-On Tutorial

A five-notebook, CPU-friendly tour of the numerical foundations behind modern
AI, inspired by [GPU-MODE Lecture 84, *Numerics and AI*](https://github.com/gpu-mode/lectures/blob/main/lecture_084/numerics-and-ai.pdf)
(Bill Dally, NVIDIA). The recurring theme: **better number representation was the
single largest driver of AI hardware efficiency over the last decade** — bigger
than transistor scaling.

Everything runs on **CPU** in a few seconds per notebook, so you can work through
it on a laptop or on Google Colab with no GPU/TPU. JAX is used throughout, with
`ml_dtypes` for the low-precision (FP8/FP4) formats.

## The notebooks

| # | Notebook | What you learn |
|---|----------|----------------|
| 1 | `01_ieee754_basics.ipynb` | Sign/exponent/mantissa anatomy; FP32/FP16/BF16/FP8; range vs precision; subnormals, inf, nan |
| 2 | `02_precision_pitfalls.ipynb` | Machine epsilon; `0.1+0.2≠0.3`; catastrophic cancellation; non-associativity; Kahan summation; the log-sum-exp trick |
| 3 | `03_ai_number_formats.ipynb` | Energy ∝ bits²; FP16 vs BF16 for training; FP8 E4M3 vs E5M2; measuring rounding error |
| 4 | `04_quantization.ipynb` | Integer quantization from scratch; absmax vs affine; outliers; per-tensor/channel/group; a mini PTQ demo |
| 5 | `05_mixed_precision.ipynb` | Casting; loss scaling; FP32 accumulation; the memory budget; a capstone mixed-precision training loop |

Each notebook ends with a **hands-on exercise** (with a reference solution you can
peek at). Work them in order — each builds on the last.

## Running

### On Google Colab
Open a notebook in Colab and run the first cell. It installs the few dependencies
and auto-downloads `utils.py`. No GPU runtime needed — the default CPU runtime is
fine.

### Locally
```bash
pip install numpy ml_dtypes matplotlib jax jupyter tabulate
jupyter notebook            # then open any 0X_*.ipynb
```

## Files

- `utils.py` — shared helpers: bit-pattern inspection (`bits`, `format_info`) and
  quantization (`quant_absmax`, `quant_affine`, `dequant`, `quant_error`). Run
  `python utils.py` to execute its self-tests.
- `_build_notebooks.py` — the generator that produces the `.ipynb` files. Edit the
  cell contents here and re-run `python _build_notebooks.py` to regenerate the
  notebooks; the notebooks themselves are the artifact you read and run.

## Further reading

- [GPU-MODE Lecture 84 PDF](https://github.com/gpu-mode/lectures/blob/main/lecture_084/numerics-and-ai.pdf) — the source lecture
- [Bill Dally, *Trends in Deep Learning Hardware*](https://christianjmills.com/posts/cuda-mode-notes/trends-in-deep-learning-hardware-bill-dally-nvidia/) — companion notes on the "number representation" thesis
