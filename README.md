# TPU Hello World

Hands-on notebooks for learning Google TPU programming with **JAX**, **XLA**, and **Pallas** (starting on Colab TPU `v5e-1`).

## Notebooks

| Notebook | Open in Colab | Topics |
|---|---|---|
| [`notebooks/01_hello_tpu.ipynb`](notebooks/01_hello_tpu.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/01_hello_tpu.ipynb) | TPU device inspection, async dispatch (`.block_until_ready()`), `bf16` vs `fp32` `jax.lax.Precision` ladder, 128×128 MXU padding effects, and HBM bandwidth benchmark |
| [`notebooks/02_tpu_specs_and_roofline.ipynb`](notebooks/02_tpu_specs_and_roofline.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/georgesung/tpu_hello_world/blob/main/notebooks/02_tpu_specs_and_roofline.ipynb) | Programmatic TPU hardware specs via `jax.experimental.pallas.tpu.get_tpu_info()`, analytical vs XLA `cost_analysis()` FLOPs/byte, batch-size sweep, and a measured `v5e-1` Roofline plot ([`notebooks/02_tpu_specs_and_roofline_v5e1.png`](notebooks/02_tpu_specs_and_roofline_v5e1.png)) |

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
