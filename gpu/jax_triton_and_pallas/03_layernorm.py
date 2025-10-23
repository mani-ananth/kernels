#!/usr/bin/env python3
'''Layer Normalization using JAX Pallas and JAX Triton.'''

import tabulate

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

import jax_triton as jt
import triton
import triton.language as tl

import utils

# Configuration
BLOCK_SIZE = 256  # elements per block
PROBLEM_SHAPE = (1024*16, 1024)  # (batch_size, hidden_size)
DTYPE = jnp.float32
EPSILON = 1e-5  # small constant for numerical stability

### REFERENCE IMPLEMENTATIONS ###
def layernorm_reference(x: jnp.ndarray, gamma: jnp.ndarray, beta: jnp.ndarray, eps: float = EPSILON) -> jnp.ndarray:
    """Reference layer normalization implementation using JAX."""
    assert x.ndim == 2, "Input must be a 2D array"
    assert gamma.shape == (x.shape[1],), "Gamma must have shape (hidden_size,)"

    # Compute mean and variance along the last dimension
    mean = jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.var(x, axis=-1, keepdims=True)
    
    # Normalize
    x_norm = (x - mean) / jnp.sqrt(variance + eps)
    
    # Scale and shift
    return gamma * x_norm + beta

def layernorm_jax_nn(x: jnp.ndarray, gamma: jnp.ndarray, beta: jnp.ndarray, eps: float = EPSILON) -> jnp.ndarray:
    """Layer normalization using JAX's built-in layer_norm."""
    assert x.ndim == 2, "Input must be a 2D array"
    return jax.nn.layer_norm(x, gamma, beta, eps=eps)

### PALLAS KERNEL IMPLEMENTATION ###
def layernorm_pallas_kernel_impl(x_ref, gamma_ref, beta_ref, o_ref, eps: float = EPSILON):
    """Pallas kernel implementation of layer normalization."""
    # Process each row (sample) independently
    for i in range(x_ref.shape[0]):
        row = x_ref[i, :]
        
        # Compute mean and variance
        mean = jnp.mean(row)
        variance = jnp.var(row)
        
        # Normalize
        x_norm = (row - mean) / jnp.sqrt(variance + eps)
        
        # Scale and shift
        o_ref[i, :] = gamma_ref[:] * x_norm + beta_ref[:]

@jax.jit
def layernorm_pallas_kernel(x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = EPSILON) -> jax.Array:
    """Pallas kernel wrapper for layer normalization."""
    assert x.ndim == 2, "Input must be a 2D array"
    assert gamma.shape == (x.shape[1],), "Gamma must have shape (hidden_size,)"
    assert beta.shape == (x.shape[1],), "Beta must have shape (hidden_size,)"
    
    n_rows, n_cols = x.shape
    num_blocks = (n_rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    
    grid_spec = pl.GridSpec(
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((BLOCK_SIZE, n_cols), lambda i: (i, 0)),
            pl.BlockSpec((n_cols,), lambda i: (0,)),
            pl.BlockSpec((n_cols,), lambda i: (0,)),
        ],
        out_specs=pl.BlockSpec((BLOCK_SIZE, n_cols), lambda i: (i, 0)),
    )
    
    return pl.pallas_call(
        layernorm_pallas_kernel_impl,
        out_shape=jax.ShapeDtypeStruct((n_rows, n_cols), x.dtype),
        grid_spec=grid_spec,
    )(x, gamma, beta, eps)

def layernorm_pallas(x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = EPSILON) -> jax.Array:
    """Layer normalization using Pallas."""
    if x.ndim != 2:
        raise ValueError("Input must be a 2D array")
    if gamma.shape != (x.shape[1],):
        raise ValueError("Gamma must have shape (hidden_size,)")
    if beta.shape != (x.shape[1],):
        raise ValueError("Beta must have shape (hidden_size,)")
    
    return layernorm_pallas_kernel(x, gamma, beta, eps)

### TRITON KERNEL IMPLEMENTATION ###
@triton.jit
def layernorm_triton_kernel_impl(x_ptr, gamma_ptr, beta_ptr, o_ptr,
                                 n_rows: tl.constexpr,
                                 n_cols: tl.constexpr,
                                 eps: tl.constexpr,
                                 x_row_stride: tl.constexpr,
                                 o_row_stride: tl.constexpr):
    """Triton kernel implementation of layer normalization."""
    row_idx = tl.program_id(axis=0)
    
    if row_idx >= n_rows:
        return
    
    # Calculate row start pointer
    row_start_ptr = x_ptr + row_idx * x_row_stride
    
    # Load the entire row
    col_offsets = tl.arange(0, n_cols)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols
    
    row = tl.load(input_ptrs, mask=mask, other=0.0)
    
    # Compute mean
    mean = tl.sum(row, axis=0) / n_cols
    
    # Compute variance
    centered = row - mean
    variance = tl.sum(centered * centered, axis=0) / n_cols
    
    # Normalize
    x_norm = centered / tl.sqrt(variance + eps)
    
    # Load gamma and beta
    gamma = tl.load(gamma_ptr + col_offsets, mask=mask, other=1.0)
    beta = tl.load(beta_ptr + col_offsets, mask=mask, other=0.0)
    
    # Scale and shift
    output = gamma * x_norm + beta
    
    # Store results
    o_row_start_ptr = o_ptr + row_idx * o_row_stride
    output_ptrs = o_row_start_ptr + col_offsets
    tl.store(output_ptrs, output, mask=mask)

@jax.jit
def layernorm_triton(x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = EPSILON) -> jax.Array:
    """Layer normalization using Triton."""
    assert x.ndim == 2, "Input must be a 2D array"
    assert gamma.shape == (x.shape[1],), "Gamma must have shape (hidden_size,)"
    assert beta.shape == (x.shape[1],), "Beta must have shape (hidden_size,)"
    
    n_rows, n_cols = x.shape
    num_blocks = n_rows  # One block per row
    
    return jt.triton_call(
        x, gamma, beta,
        kernel=layernorm_triton_kernel_impl,
        out_shape=jax.ShapeDtypeStruct((n_rows, n_cols), x.dtype),
        grid=(num_blocks,),
        n_rows=n_rows,
        n_cols=n_cols,
        eps=eps,
        x_row_stride=n_cols,
        o_row_stride=n_cols,
    )

### TESTING AND BENCHMARKING ###
def test_layernorm(impl1, impl2, shape=(1024, 1024), rtol=1e-4, atol=1e-6):
    """Test two layer normalization implementations for numeric consistency."""
    batch_size, hidden_size = shape
    
    # Generate random input data
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, shape, dtype=DTYPE)
    
    # Generate random gamma and beta parameters
    gamma_key, beta_key = jax.random.split(key)
    gamma = jax.random.normal(gamma_key, (hidden_size,), dtype=DTYPE)
    beta = jax.random.normal(beta_key, (hidden_size,), dtype=DTYPE)
    
    # Compute outputs
    output1 = impl1(x, gamma, beta)
    output2 = impl2(x, gamma, beta)
    
    try:
        assert jnp.allclose(output1, output2, rtol=rtol, atol=atol)
    except AssertionError as e:
        print(f"Layer norm implementations differ: {e}")
        print(f"Max difference: {jnp.max(jnp.abs(output1 - output2))}")
        print(f"Mean difference: {jnp.mean(jnp.abs(output1 - output2))}")
        raise

def test_layernorm_perf(impl, shape=(1024, 1024), num_runs=10) -> float:
    """Test performance of a layer normalization implementation."""
    batch_size, hidden_size = shape
    
    # Generate random input data
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, shape, dtype=DTYPE)
    
    # Generate random gamma and beta parameters
    gamma_key, beta_key = jax.random.split(key)
    gamma = jax.random.normal(gamma_key, (hidden_size,), dtype=DTYPE)
    beta = jax.random.normal(beta_key, (hidden_size,), dtype=DTYPE)
    
    return utils.benchmark(lambda: impl(x, gamma, beta).block_until_ready(),
                          num_runs=num_runs)

def main():
    """Main function to test and benchmark layer normalization implementations."""
    print("Testing Layer Normalization implementations...")
    
    # Test the reference implementations
    test_layernorm(layernorm_reference, layernorm_jax_nn, PROBLEM_SHAPE)
    test_layernorm(layernorm_pallas, layernorm_jax_nn, PROBLEM_SHAPE)
    test_layernorm(layernorm_triton, layernorm_jax_nn, PROBLEM_SHAPE)
    print("All layer normalization implementations are consistent!")
    
    # Performance comparison
    layernorm_implementations = {
        "reference": layernorm_reference,
        "jax_nn": layernorm_jax_nn,
        "pallas": layernorm_pallas,
        "triton": layernorm_triton
    }
    
    # Calculate memory size (input + gamma + beta + output)
    input_size = utils.tensor_size(PROBLEM_SHAPE, DTYPE)
    param_size = utils.tensor_size((PROBLEM_SHAPE[1],), DTYPE) * 2  # gamma + beta
    output_size = utils.tensor_size(PROBLEM_SHAPE, DTYPE)
    total_size = input_size + param_size + output_size
    
    timing_results = []
    
    print(f"\nBenchmarking on shape {PROBLEM_SHAPE}...")
    print(f"Total memory size: {total_size / 1e9:.2f} GB")
    
    for name, func in layernorm_implementations.items():
        time_taken = test_layernorm_perf(func, PROBLEM_SHAPE)
        GBps = utils.bw_GBps(total_size, time_taken)
        timing_results.append([name, 1e6 * time_taken, GBps])
    
    print(tabulate.tabulate(
        timing_results,
        headers=["Implementation", "Time (μs)", "Bandwidth (GB/s)"],
        tablefmt="grid"
    ))

if __name__ == "__main__":
    main()
