#!/usr/bin/env python3
"""Inject per-lesson SEO meta descriptions (standard, OpenGraph, Twitter) into rendered notebook HTML."""

import html
import re
from pathlib import Path

SITE_DIR = Path(__file__).resolve().parent.parent / "_site"

DESCRIPTIONS: dict[str, str] = {
    "notebooks/01_hello_tpu.html": "First steps on Google TPU v5e-1 with JAX: async dispatch, bf16 vs fp32 matmul precision ladder, 128x128 MXU padding cliffs, and HBM streaming bandwidth.",
    "notebooks/02_tpu_specs_and_roofline.html": "Query TPU v5e-1 hardware specs, compute Arithmetic Intensity analytically and via XLA cost_analysis(), and plot the live Roofline Model with lax.scan.",
    "notebooks/03_xla_fusion_and_transforms.html": "How XLA fuses JAX ops in TPU VMEM (5.4x speedup), HLO and S(1) DMA inspection, static shape bucketing, and core JAX transforms (jit, vmap, value_and_grad, lax.scan).",
    "notebooks/04_transformer_training_and_profiling.html": "Train and profile a 6-layer causal Transformer in pure JAX on TPU v5e-1 with bf16 compute, fp32 master weights, donate_argnums, jax.profiler XPlane traces, and MFU scaling.",
    "notebooks/05_pallas_tpu_kernels.html": "Write custom Google TPU kernels in Pallas with BlockSpec and VMEM Refs: fused Add+SiLU, 3D-grid tiled MXU matmul (90% of XLA), and single-pass VMEM Row Softmax.",
    "notebooks/06_pallas_flash_attention.html": "Implement FlashAttention-2 forward in Pallas on TPU v5e-1 with online softmax in VMEM (0 MB temp HBM), scaling T=512 to 8192 (6.5x faster, 124.2 TFLOPS) and causal block skipping.",
    "notebooks/07_flash_attention_vjp_and_training.html": "Implement two-kernel Pallas FlashAttention-2 backward (dK/dV and dQ) via jax.custom_vjp on TPU v5e-1: 4.25x faster Fwd+Bwd with 64x less temp HBM and end-to-end T=2048 training.",
    "epsilonlm/01_modern_llm_architecture.html": "Build a modern 63.5M-parameter decoder LLM (EpsilonLM) in pure JAX with RMSNorm, RoPE, SwiGLU, GQA, MXU-aligned embeddings, and Pallas FlashAttention-2 on TPU v5e-1.",
    "epsilonlm/02_pretraining_epsilonlm.html": "Pretrain EpsilonLM-64M from scratch on TinyStories using zero-padding token packing and 40-step jax.lax.scan chunks: 167k tok/s (34% MFU) and val loss 10.83 to 1.70 in 97.6s on TPU v5e-1.",
    "epsilonlm/03_inference_kv_cache.html": "Build a static-shape KV cache in pure JAX with jax.lax.dynamic_update_slice on TPU v5e-1: prefill vs decode latency, GQA 2x memory savings, and live top-p generation at 1,147 tok/s.",
    "open-models/01_olmicro_pure_jax.html": "Load real allenai/olmicro-275m-base safetensors into pure JAX on TPU v5e-1: full 10-layer 4:1 Gated DeltaNet + attention forward pass, T=256 HF PyTorch parity (0.99938), and 4.44x state savings.",
    "open-models/02_olmicro_sft.html": "Full-parameter supervised fine-tuning (SFT) of OLMicro-275M on databricks-dolly-15k in pure JAX on a 16 GB TPU v5e-1: chunkwise parallel DeltaNet (15x faster), cosine LR, and 4.66 GB peak HBM.",
    "open-models/03_gemma4_quantized_inference.html": "Per-channel int8 weight-only (W8A16) quantization of all 35 real google/gemma-4-E2B-it text MLPs on TPU v5e-1 (2x smaller, 1.82x faster MLP decode) plus a static ring-buffer sliding-window KV cache.",
    "open-models/04_gemma4_lora.html": "Pure-JAX QLoRA on all 35 real int8 Gemma 4 E2B text MLPs on a 16 GB TPU v5e-1: HBM budget comparison, selective jax.value_and_grad(argnums=0) in 7.74 GB HBM, and zero-overhead weight merge.",
    "scaling-up/01_spmd_sharding.html": "Multi-chip SPMD sharding on a live 4-chip Google Cloud TPU v6e-4 (125 GiB HBM): ICI all-reduce/all-gather bandwidth, DP (2.55 PFLOPS), FSDP, Megatron TP, and explicit shard_map vs GSPMD.",
    "scaling-up/02_v6e_trillium.html": "Live Google Cloud TPU v6e-1 (Trillium) vs v5e-1 benchmarks: 1,199 GB/s HBM, 588.7 TFLOPS bf16, 256x256 MXU alignment step, roofline ridge shift (240 to 574 FLOPs/byte), and Pallas FlashAttention.",
    "scaling-up/03_quantized_mxu_matmuls.html": "Benchmark native int8 (894.3 TOPS, 1.47x bf16), fp8_e5m2, and fp8_e4m3fn MXU matmuls on TPU v6e-1 (Trillium), dynamic W8A8 quantization overhead, and the INT8 vs FP8 outlier crossover.",
}


def upsert_meta(head: str, attr_name: str, attr_val: str, content: str) -> str:
    escaped = html.escape(content, quote=True)
    pattern = re.compile(
        rf'<meta\s+{attr_name}="{re.escape(attr_val)}"\s+content="[^"]*"\s*/?>',
        re.IGNORECASE,
    )
    tag = f'<meta {attr_name}="{attr_val}" content="{escaped}">'
    if pattern.search(head):
        return pattern.sub(tag, head, count=1)
    return head + "\n" + tag


def main() -> None:
    if not SITE_DIR.exists():
        return
    updated = 0
    for rel, desc in DESCRIPTIONS.items():
        path = SITE_DIR / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        end_head = text.find("</head>")
        if end_head == -1:
            continue
        head = text[:end_head]
        head = upsert_meta(head, "name", "description", desc)
        head = upsert_meta(head, "property", "og:description", desc)
        head = upsert_meta(head, "name", "twitter:description", desc)
        path.write_text(head + text[end_head:], encoding="utf-8")
        updated += 1
    print(f"Injected SEO meta descriptions into {updated} notebook pages.")


if __name__ == "__main__":
    main()
