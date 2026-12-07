# Lecture 10: efficient transformer execution

There is one notebook for this lecture. The folder holds it in three copies: the one you run, and two saved runs to compare with.

## Files

- `demo/HPML_2026_L10_Demo_T4.ipynb`: **the notebook to run**, without outputs, sized for Colab's free T4.
- `demo/HPML_2026_L10_Demo_executed_T4.ipynb`: the same notebook run on a Colab T4. All outputs saved, with notes that interpret the measured numbers. Nothing to run.
- `demo/HPML_2026_L10_Demo_executed_H100.ipynb`: the same code at larger sizes, run on one NVIDIA H100 80GB in BF16. All outputs saved, with notes. Nothing to run.

## Run first

Read the executed T4 copy. Then open the T4 notebook in Colab, switch the runtime to a T4 GPU before you run anything, and compare your numbers with both executed copies.

## Hardware

The notebook needs an NVIDIA GPU: the first code cell stops with an error if there is none, and prints the GPU name otherwise. Colab's free T4 is enough.

The T4 has no BF16 and cannot run PyTorch's FlashAttention kernel (it needs compute capability 8.0 or newer), so on a T4 the notebook uses FP16 and `scaled_dot_product_attention` uses the memory-efficient kernel. Timings belong to the GPU they were measured on: compare ratios with the saved runs, not milliseconds. Section 4 downloads Qwen2.5-0.5B (about 1 GB) from Hugging Face without a token.

## What each section shows

### Attention without the N × N matrices

| Section | Concept | What you measure |
|---|---|---|
| 1 Online softmax | A running max and a running sum make block-by-block softmax exact | The streamed result equals the full softmax, and two partial summaries merge exactly |
| 2 FlashAttention in PyTorch | Tiling with online softmax and one saved number per row (log-sum-exp) | The tiled forward pass is exact and its peak memory does not grow with N² |
| 3 Standard attention against SDPA | Standard attention is memory-bound; fused kernels avoid writing S and P | Time and peak memory as N grows, and the four SDPA kernels on your GPU |

### The KV cache during decode

| Section | Concept | What you measure |
|---|---|---|
| 4 KV cache size | KV bytes = 2 · layers · KV heads · head dimension · tokens · batch · bytes per value | The formula for Llama 3.1 70B and 8B, and against the cache of a real model |
| 5 Decode with MHA, GQA and MQA | Each decode step reads the whole cache; fewer KV heads mean fewer bytes | Step time, bytes read and bandwidth for 64, 8 and 1 KV heads |
| 6 PagedAttention allocator | Fixed-size blocks and a block table remove reserved and fragmented space | A shared prefix block, and how many sequences fit with and without paging |

### Mixture of experts

| Section | Concept | What you measure |
|---|---|---|
| 7 MoE routing and load balance | Capacity drops tokens; an auxiliary loss or a routing bias spreads the load | Dropped tokens in a worked example, and a toy router trained three ways |
| 8 MoE compute | Compute per token follows the active parameters; memory follows the total | An MoE layer against dense layers of the same total and the same active size |
