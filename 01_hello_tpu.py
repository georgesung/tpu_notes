"""Lesson 1: Hello TPU — Device inspection, bfloat16, and MXU 128x128 padding.

Key TPU concepts demonstrated here:
1. Device discovery: `jax.devices()` on a single v5e-1 chip.
2. Native precision: TPUs are built around `bfloat16` (bf16) on the MXU
   (Matrix Multiply Unit), with fp32 accumulation. Running pure fp32 matmuls
   is significantly slower than bf16.
3. MXU tiling (128x128): TPU v5e MXUs operate on 128x128 systolic array tiles.
   Dimensions that are NOT multiples of 128 get padded by XLA, wasting FLOPs
   and HBM bandwidth.
4. Asynchronous dispatch: JAX dispatches TPU work asynchronously, so always
   call `.block_until_ready()` when benchmarking!
"""

import time
import jax
import jax.numpy as jnp


def bench_matmul(m: int, k: int, n: int, dtype, iters: int = 50) -> tuple[float, float]:
    """Benchmark (m, k) @ (k, n) matmul on TPU and return (median_ms, tflops)."""
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    a = jax.random.normal(k1, (m, k), dtype=dtype)
    b = jax.random.normal(k2, (k, n), dtype=dtype)

    @jax.jit
    def matmul(x, y):
        return jnp.matmul(x, y, preferred_element_type=jnp.float32)

    # Warmup (triggers XLA compilation + transfers arrays to HBM)
    out = matmul(a, b)
    out.block_until_ready()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = matmul(a, b)
        out.block_until_ready()
        times.append((time.perf_counter() - t0) * 1e3)

    times.sort()
    median_ms = times[len(times) // 2]
    flops = 2.0 * m * k * n
    tflops = (flops / (median_ms * 1e-3)) / 1e12
    return median_ms, tflops


def main():
    print("=== 1. TPU Environment ===")
    print(f"JAX version : {jax.__version__}")
    print(f"Backend     : {jax.default_backend()}")
    print(f"Devices     : {jax.devices()}")
    for d in jax.devices():
        print(f"  - id={d.id}, kind={d.device_kind}, coords={getattr(d, 'coords', 'N/A')}")

    print("\n=== 2. Precision Comparison: bf16 vs fp32 (4096 x 4096 matmul) ===")
    for dtype in (jnp.bfloat16, jnp.float32):
        ms, tflops = bench_matmul(4096, 4096, 4096, dtype)
        print(f"  {str(dtype):<10} | {ms:7.3f} ms | {tflops:6.2f} TFLOPS")

    print("\n=== 3. MXU 128-Multiple Effect (bf16 square matmul) ===")
    print("  Notice the jump when crossing a multiple of 128 (4096 -> 4097):")
    for size in (2048, 2049, 4096, 4097, 8192):
        ms, tflops = bench_matmul(size, size, size, jnp.bfloat16)
        padded = ((size + 127) // 128) * 128
        print(
            f"  {size:4d}x{size:<4d} (padded -> {padded:4d}) | "
            f"{ms:7.3f} ms | {tflops:6.2f} effective TFLOPS"
        )


if __name__ == "__main__":
    main()
