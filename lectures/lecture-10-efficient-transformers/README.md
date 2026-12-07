# Lecture 10: efficient transformer execution

- `demo/HPML_2026_L10_Demo_T4.ipynb`: the demo notebook, without outputs, sized for Colab's free T4. It measures the three parts of the lecture: online softmax and FlashAttention's Algorithm 1 written in PyTorch; standard attention against `scaled_dot_product_attention` (time, peak memory and the four SDPA kernels); the KV cache size from the formula and from a real model; one decode step with MHA, GQA and MQA; a PagedAttention block allocator; MoE capacity and router load balancing; and MoE compute against dense layers.
- `demo/HPML_2026_L10_Demo_executed_T4.ipynb`: the same notebook run on a Colab T4. All outputs saved, with notes that interpret the measured numbers.
- `demo/HPML_2026_L10_Demo_executed_H100.ipynb`: the same code at larger sizes, run on one NVIDIA H100 80GB in BF16. All outputs saved, with notes that interpret the measured numbers.

**Run first.** Read the executed T4 copy. Then open the T4 notebook in Colab, switch the runtime to a T4 GPU before you run anything, and compare your numbers with both executed copies.

**Hardware.** The notebook needs an NVIDIA GPU: the first code cell stops with an error if there is none, and prints the GPU name otherwise. Colab's free T4 is enough.

| Section | What it shows | Slides |
|---|---|---|
| 1 Online softmax | Block-by-block softmax equals the full softmax (the worked example and the check question) | Online softmax; worked example |
| 2 FlashAttention in PyTorch | Algorithm 1 is exact and never builds an N × N matrix | Tiling; Algorithm 1 |
| 3 Standard attention against SDPA | Memory grows with N² against N; time and the four SDPA kernels | Standard attention is memory-bound; FlashAttention results |
| 4 KV cache size | Every KV number on the slides, and equation (6) against a real model | Recall: KV cache size; GQA in numbers |
| 5 Decode with MHA, GQA and MQA | A decode step reads the whole cache; fewer KV heads mean fewer bytes and less time | Prefill and decode; MHA, GQA, MQA |
| 6 PagedAttention allocator | The block table from the slide, and how many sequences fit | PagedAttention |
| 7 MoE routing | Capacity and dropped tokens; a toy router balanced by the auxiliary loss and by the bias method | Load imbalance and capacity; auxiliary loss; aux-loss-free balancing |
| 8 MoE compute | Time follows the active parameters, plus the cost of routing | An MoE layer |

The T4 has no BF16 and cannot run PyTorch's FlashAttention kernel (it needs compute capability 8.0 or newer), so on a T4 the notebook uses FP16 and SDPA uses the memory-efficient kernel. Timings belong to the GPU they were measured on: compare ratios with the saved runs, not milliseconds. Section 4 downloads Qwen2.5-0.5B (about 1 GB) from Hugging Face without a token.
