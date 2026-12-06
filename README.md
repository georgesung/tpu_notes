# TPU Hello World

Hands-on notebooks for learning Google TPU programming with **JAX**, **XLA**, and **Pallas** (starting on Colab TPU `v5e-1`).

## Notebooks

| Notebook | Topics |
|---|---|
| [`notebooks/01_hello_tpu.ipynb`](notebooks/01_hello_tpu.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/01_hello_tpu.ipynb) | TPU device inspection, async dispatch (`.block_until_ready()`), `bf16` vs `fp32` `jax.lax.Precision` ladder, 128×128 MXU padding effects, and HBM bandwidth benchmark |
| [`notebooks/02_tpu_specs_and_roofline.ipynb`](notebooks/02_tpu_specs_and_roofline.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/02_tpu_specs_and_roofline.ipynb) | Programmatic TPU hardware specs via `jax.experimental.pallas.tpu.get_tpu_info()`, analytical vs XLA `cost_analysis()` FLOPs/byte, batch-size sweep, and a measured `v5e-1` Roofline plot ([`notebooks/02_tpu_specs_and_roofline_v5e1.png`](notebooks/02_tpu_specs_and_roofline_v5e1.png)) |
| [`notebooks/03_xla_fusion_and_transforms.ipynb`](notebooks/03_xla_fusion_and_transforms.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/03_xla_fusion_and_transforms.ipynb) | XLA operator fusion (eager vs `@jax.jit`, HLO & VMEM `S(1)` DMA inspection), static shapes & bucketing, `static_argnames`, `jax.vmap`, `jax.value_and_grad`, and `jax.lax.scan` vs Python `for` loop compile scaling ([`notebooks/03_xla_fusion_and_transforms_v5e1.png`](notebooks/03_xla_fusion_and_transforms_v5e1.png)) |
| [`notebooks/04_transformer_training_and_profiling.ipynb`](notebooks/04_transformer_training_and_profiling.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/04_transformer_training_and_profiling.ipynb) | Pure-JAX 6-layer Causal Transformer (`bf16` compute, `fp32` master weights + AdamW, `jax.lax.scan`), `donate_argnums` HBM savings via `memory_analysis()`, `jax.profiler` XPlane trace capture, and batch-size MFU scaling ([`notebooks/04_transformer_training_and_profiling_v5e1.png`](notebooks/04_transformer_training_and_profiling_v5e1.png)) |
| [`notebooks/05_pallas_tpu_kernels.ipynb`](notebooks/05_pallas_tpu_kernels.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/05_pallas_tpu_kernels.ipynb) | Custom Pallas TPU kernels (`jax.experimental.pallas.tpu`): `BlockSpec` + VMEM `Ref`s, fused `Add+SiLU`, 3D-grid tiled MXU matmul with `(bm, bn, bk)` tuning up to 90% of XLA `jnp.dot`, and single-pass VMEM Row Softmax ([`notebooks/05_pallas_tpu_kernels_v5e1.png`](notebooks/05_pallas_tpu_kernels_v5e1.png)) |
| [`notebooks/06_pallas_flash_attention.ipynb`](notebooks/06_pallas_flash_attention.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/06_pallas_flash_attention.ipynb) | FlashAttention from scratch in Pallas: online softmax + tiled `Q @ K^T @ V` in VMEM (`0.0 MB` temp HBM), `T = 512 → 8192` scaling (up to `6.5×` faster / `124.2 TFLOPS` where Naive OOMs), and causal block skipping (`7.8×` faster) ([`notebooks/06_pallas_flash_attention_v5e1.png`](notebooks/06_pallas_flash_attention_v5e1.png)) |
| [`notebooks/07_flash_attention_vjp_and_training.ipynb`](notebooks/07_flash_attention_vjp_and_training.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/07_flash_attention_vjp_and_training.ipynb) | FlashAttention-2 backward pass (`dK/dV` + `dQ` Pallas kernels) wired via `jax.custom_vjp`, `>0.99999` grad verification, `4.25×` faster Fwd+Bwd with `64×` less temp HBM at `T=4096`, and end-to-end `T=2048` Transformer training (`1.93×` faster, `2.67×` less HBM) ([`notebooks/07_flash_attention_vjp_and_training_v5e1.png`](notebooks/07_flash_attention_vjp_and_training_v5e1.png)) |

## Quick Colab CLI Workflow

```bash
# Spin up a TPU v5e-1 session
colab new -s tpu-learn --tpu V5E1

# Open in browser attached to the live CLI session
colab url -s tpu-learn

# Check compute-unit balance & stop when done
colab usage
colab stop -s tpu-learn
```
