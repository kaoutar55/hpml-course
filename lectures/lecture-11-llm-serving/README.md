# Lecture 11: LLM serving

A hands-on lab that runs vLLM on a real model and measures the main ideas of the lecture. Each section starts a fresh vLLM engine and asks you to predict the result before you run it.

- `HPML_2026_L11_Lab_T4.ipynb`: the student version. Qwen3-1.7B in FP16 on Colab's free T4 (the T4 has no BF16).
- `HPML_2026_L11_Lab_H100_executed.ipynb`: the same lab run with Qwen3-8B in BF16 on one H100 (vLLM 0.35.0). All outputs saved, nothing to run. Compare your T4 results with it.
- `HPML_2026_L11_Lab_H100.ipynb` and `job_l11_lab.sbatch`: the H100 version and an example Slurm job to run it on a cluster. Set the account and partition for your cluster first.
- `hpml_serve_lab.py`: the lab driver. Each notebook writes it out in section 0, so you do not need to download it separately.
- `results/`: the measurements from the H100 run, one JSON line per configuration.

**Sections.**

| Section | What you measure |
|---|---|
| 1 KV memory sets the batch | the KV cache size per token from the formula against the pool vLLM allocates |
| 2 Decode is memory-bound | decode step time and tokens per second against batch size |
| 3 Static vs continuous batching | the same requests in waves of 64 and continuously with 64 slots |
| 4 Server under load | Poisson arrivals; TTFT, TPOT and inter-token latency percentiles; SLO attainment and goodput |
| 5 Chunked prefill | gaps between the tokens of running decodes when long prompts arrive, for three token budgets |
| 6 Prefix caching | a 4096-token shared prompt with caching off, on, and on with a request id at the start |
| 7 Speculative decoding | no speculation, an n-gram drafter and a small draft model, on an edit task and an open-ended task |
| 8 Summary | one line per section and questions to answer |

**Run first.** Open the T4 notebook in Colab: Runtime, Change runtime type, T4 GPU, then Run all. It takes about 45 to 60 minutes. While it runs, read the executed H100 copy.

**Hardware.**

| Material | Needs |
|---|---|
| T4 notebook | one GPU (Colab's free T4) |
| H100 notebook | one 80 GB H100 and about 17 GB of disk for the models |
| Executed H100 copy | nothing |

Your numbers will differ from the H100 run with the GPU, the model and the vLLM version. The point is to see the same effects and explain them. The browser simulations for this lecture are in [../../simulations/lecture-11-llm-serving/](../../simulations/lecture-11-llm-serving/).
