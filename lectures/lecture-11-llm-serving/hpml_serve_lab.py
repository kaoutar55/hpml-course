#!/usr/bin/env python3
"""HPML Lecture 11 lab: LLM serving experiments with vLLM on one GPU.

Each experiment starts vLLM in its own process (offline engine or OpenAI-compatible
server), so GPU memory is released between configurations. Results are appended
as JSON lines to $HPML_RESULTS/<experiment>.jsonl; the notebook plots them.

Usage
  python hpml_serve_lab.py kv          # KV pool size vs the formula
  python hpml_serve_lab.py batch       # decode step time and tokens/s vs batch size
  python hpml_serve_lab.py waves       # static (waves) vs continuous batching
  python hpml_serve_lab.py load        # online serving: TTFT, TPOT, ITL vs request rate
  python hpml_serve_lab.py chunked     # ITL of running decodes vs max_num_batched_tokens
  python hpml_serve_lab.py prefix      # TTFT with prefix caching off / on / on with a bad prompt order
  python hpml_serve_lab.py spec        # speculative decoding: none, n-gram, draft model
  python hpml_serve_lab.py all

Environment
  HPML_PRESET   h100 (default: Qwen3-8B, BF16) or t4 (Qwen3-1.7B, FP16, smaller sizes)
  HPML_MODEL    target model   (default from the preset)
  HPML_DRAFT    draft model    (default Qwen/Qwen3-0.6B)
  HPML_DTYPE    auto, half ... (default from the preset)
  HPML_RESULTS  output folder  (default ./results)
  HPML_SMOKE=1  small sizes, for a quick end-to-end check
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PRESET = os.environ.get("HPML_PRESET", "h100").lower()   # h100 (instructor) or t4 (students, free Colab)
_DEF = {"h100": ("Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B", "auto"),
        "t4": ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B", "half")}[PRESET]   # T4 has no BF16: run in FP16
MODEL = os.environ.get("HPML_MODEL", _DEF[0])
DRAFT = os.environ.get("HPML_DRAFT", _DEF[1])
DTYPE = os.environ.get("HPML_DTYPE", _DEF[2])
T4 = PRESET == "t4"
RESULTS = Path(os.environ.get("HPML_RESULTS", "results"))
SMOKE = os.environ.get("HPML_SMOKE", "0") == "1"
GPU_UTIL = float(os.environ.get("HPML_GPU_UTIL", "0.90"))
THIS = Path(__file__).resolve()
RESULT_MARK = "@@RESULT "

# Token ids drawn from this range avoid special tokens for Qwen and Llama tokenizers.
TOK_LO, TOK_HI = 1000, 30000


# --------------------------------------------------------------------------- utilities
def log(msg: str) -> None:
    print(f"[lab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pct(xs, p):
    """Percentile with linear interpolation; p in [0, 100]."""
    xs = sorted(xs)
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100.0
    f = math.floor(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return out[0] if out else "unknown"
    except Exception:
        return "unknown"


def gpu_mem_used_mib() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return float(out[0])
    except Exception:
        return float("nan")


def vllm_version() -> str:
    try:
        import importlib.metadata as md
        return md.version("vllm")
    except Exception:
        return "unknown"


def save(exp: str, rec: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rec = {"exp": exp, "model": MODEL, "preset": PRESET, "dtype": DTYPE, "gpu": gpu_name(), "vllm": vllm_version(),
           "smoke": SMOKE, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(RESULTS / f"{exp}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    short = {k: v for k, v in rec.items() if not isinstance(v, (list, dict))}
    log(f"saved {exp}: {short}")


def rand_ids(n: int, rng: random.Random) -> list[int]:
    return [rng.randrange(TOK_LO, TOK_HI) for _ in range(n)]


def kv_bytes_per_token(model: str = MODEL, dtype_bytes: int = 2) -> dict:  # BF16 and FP16 are both 2 bytes
    """KV bytes per token = 2 (K and V) x layers x KV heads x head dim x bytes per value."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model)
    cfg = getattr(cfg, "text_config", None) or cfg
    layers = cfg.num_hidden_layers
    heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or heads
    d_head = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    b = 2 * layers * n_kv * d_head * dtype_bytes
    return {"layers": layers, "q_heads": heads, "kv_heads": n_kv, "head_dim": d_head,
            "dtype_bytes": dtype_bytes, "kv_bytes_per_token": b}


# --------------------------------------------------------------------------- isolated child runs
def run_child(task: str, cfg: dict, timeout: int = 3600) -> tuple[dict, str]:
    """Run one configuration in a fresh Python process; return (result dict, captured log)."""
    cmd = [sys.executable, str(THIS), "_child", task, json.dumps(cfg)]
    log(f"child {task} {cfg}")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    text = p.stdout + "\n" + p.stderr
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "child_logs.txt", "a") as f:
        f.write(f"\n===== {task} {json.dumps(cfg)} rc={p.returncode} {time.time()-t0:.0f}s\n{text[-20000:]}\n")
    res = {}
    for line in p.stdout.splitlines():
        if line.startswith(RESULT_MARK):
            res = json.loads(line[len(RESULT_MARK):])
    if p.returncode != 0 or not res:
        tail = "\n".join(text.strip().splitlines()[-25:])
        raise RuntimeError(f"child {task} failed (rc={p.returncode}). Last lines:\n{tail}")
    return res, text


def emit(res: dict) -> None:
    print(RESULT_MARK + json.dumps(res), flush=True)


def make_llm(**kw):
    from vllm import LLM
    args = dict(model=MODEL, gpu_memory_utilization=GPU_UTIL, seed=0, dtype=DTYPE)
    args.update(kw)
    return LLM(**args)


def metric_values(llm) -> dict:
    """Flatten llm.get_metrics() into {name: value} for counters and gauges (sums over labels)."""
    out = {}
    try:
        for m in llm.get_metrics():
            v = getattr(m, "value", None)
            if v is None:
                continue
            name = m.name[:-6] if m.name.endswith("_total") else m.name
            out[name] = out.get(name, 0) + v
    except Exception as e:  # older vLLM
        out["_error"] = repr(e)
    return out


def child_kv(cfg):
    llm = make_llm(max_model_len=cfg["max_model_len"], gpu_memory_utilization=cfg["gpu_util"])
    from vllm import SamplingParams
    llm.generate([{"prompt_token_ids": rand_ids(32, random.Random(0))}],
                 SamplingParams(max_tokens=4), use_tqdm=False)
    cc = llm.llm_engine.vllm_config.cache_config
    emit({"num_gpu_blocks": getattr(cc, "num_gpu_blocks", None),
          "block_size": getattr(cc, "block_size", None),
          "kv_cache_size_tokens": getattr(cc, "kv_cache_size_tokens", None),
          "mem_used_mib": gpu_mem_used_mib()})


def child_batch(cfg):
    from vllm import SamplingParams
    rng = random.Random(1)
    bs_list, n_in, n_out = cfg["batch_sizes"], cfg["in_len"], cfg["out_len"]
    llm = make_llm(max_model_len=n_in + n_out + 64, max_num_seqs=max(bs_list),
                   max_num_batched_tokens=max(8192, n_in * 4), enable_prefix_caching=False)
    sp_full = SamplingParams(max_tokens=n_out, ignore_eos=True, temperature=0.0)
    sp_one = SamplingParams(max_tokens=1, ignore_eos=True, temperature=0.0)
    warm = [{"prompt_token_ids": rand_ids(n_in, rng)} for _ in range(8)]
    llm.generate(warm, sp_full, use_tqdm=False)
    rows = []
    for b in bs_list:
        prompts = [{"prompt_token_ids": rand_ids(n_in, rng)} for _ in range(b)]
        t0 = time.perf_counter(); llm.generate(prompts, sp_one, use_tqdm=False); t_pre = time.perf_counter() - t0
        prompts = [{"prompt_token_ids": rand_ids(n_in, rng)} for _ in range(b)]
        t0 = time.perf_counter(); outs = llm.generate(prompts, sp_full, use_tqdm=False); t_all = time.perf_counter() - t0
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        step = (t_all - t_pre) / max(n_out - 1, 1)
        rows.append({"batch": b, "time_s": t_all, "prefill_s": t_pre, "decode_step_ms": 1e3 * step,
                     "out_tokens": n_tok, "out_tok_per_s": n_tok / t_all,
                     "decode_tok_per_s": b / step if step > 0 else float("nan")})
        log(f"batch {b}: step {1e3*step:.2f} ms, {n_tok/t_all:.0f} tok/s")
    emit({"rows": rows})


def child_waves(cfg):
    from vllm import SamplingParams
    rng = random.Random(2)
    B, N, n_in = cfg["slots"], cfg["n_requests"], cfg["in_len"]
    outs_len = cfg["out_lens"]
    llm = make_llm(max_model_len=n_in + max(outs_len) + 64, max_num_seqs=B, enable_prefix_caching=False)
    prompts = [{"prompt_token_ids": rand_ids(n_in, rng)} for _ in range(N)]
    sps = [SamplingParams(max_tokens=o, ignore_eos=True, temperature=0.0) for o in outs_len]
    llm.generate(prompts[:B], sps[:B], use_tqdm=False)  # warm-up
    t0 = time.perf_counter()
    for i in range(0, N, B):
        llm.generate(prompts[i:i + B], sps[i:i + B], use_tqdm=False)
    t_static = time.perf_counter() - t0
    t0 = time.perf_counter()
    llm.generate(prompts, sps, use_tqdm=False)
    t_cont = time.perf_counter() - t0
    emit({"t_static_s": t_static, "t_continuous_s": t_cont})


# Section 7 prompts: 16 short Python functions to edit and 16 open-ended writing tasks. A batch cycles
# through them, so batch 32 holds each prompt twice, not one prompt 32 times.
SPEC_FUNCS = [
    """def merge_sorted(a, b):
    i, j, out = 0, 0, []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:]); out.extend(b[j:])
    return out""",
    """def binary_search(xs, target):
    lo, hi = 0, len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1""",
    """def word_counts(text, min_len):
    counts = {}
    for word in text.lower().split():
        word = word.strip('.,;:!?')
        if len(word) >= min_len:
            counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])""",
    """def moving_average(values, window):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            out.append(total / window)
    return out""",
    """def flatten(nested, depth):
    out = []
    for item in nested:
        if isinstance(item, list) and depth > 0:
            out.extend(flatten(item, depth - 1))
        else:
            out.append(item)
    return out""",
    """def is_palindrome(s, ignore_case):
    chars = [c for c in s if c.isalnum()]
    if ignore_case:
        chars = [c.lower() for c in chars]
    left, right = 0, len(chars) - 1
    while left < right:
        if chars[left] != chars[right]:
            return False
        left += 1; right -= 1
    return True""",
    """def chunk_list(items, size, pad):
    out = []
    for start in range(0, len(items), size):
        chunk = items[start:start + size]
        if len(chunk) < size and pad is not None:
            chunk = chunk + [pad] * (size - len(chunk))
        out.append(chunk)
    return out""",
    """def gcd_lcm(a, b):
    x, y = abs(a), abs(b)
    while y:
        x, y = y, x % y
    g = x
    l = abs(a * b) // g if g else 0
    return g, l""",
    """def parse_csv_line(line, sep, quote):
    fields, cur, in_quote = [], '', False
    for ch in line:
        if ch == quote:
            in_quote = not in_quote
        elif ch == sep and not in_quote:
            fields.append(cur); cur = ''
        else:
            cur += ch
    fields.append(cur)
    return fields""",
    """def top_k(scores, k, reverse):
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=reverse)
    out = []
    for name, score in ranked[:k]:
        out.append(f'{name}: {score:.2f}')
    return out""",
    """def matrix_multiply(a, b):
    rows, inner, cols = len(a), len(b), len(b[0])
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            for k in range(inner):
                out[i][j] += a[i][k] * b[k][j]
    return out""",
    """def run_length_encode(s, min_run):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        run = j - i
        out.append(f'{run}{s[i]}' if run >= min_run else s[i] * run)
        i = j
    return ''.join(out)""",
    """def clamp_values(values, low, high):
    out = []
    for v in values:
        if v < low:
            out.append(low)
        elif v > high:
            out.append(high)
        else:
            out.append(v)
    return out""",
    """def find_duplicates(items, key):
    seen, dups = set(), []
    for item in items:
        k = key(item)
        if k in seen and k not in dups:
            dups.append(k)
        seen.add(k)
    return dups""",
    """def histogram(values, bins, low, high):
    width = (high - low) / bins
    counts = [0] * bins
    for v in values:
        if low <= v < high:
            counts[int((v - low) / width)] += 1
    return counts""",
    """def rotate_matrix(m, clockwise):
    n = len(m)
    if clockwise:
        return [[m[n - 1 - j][i] for j in range(n)] for i in range(n)]
    return [[m[j][n - 1 - i] for j in range(n)] for i in range(n)]""",
]
SPEC_OPEN = [
    "Write a short story of about 300 words about a lighthouse keeper who finds a radio.",
    "Write a short story of about 300 words about a baker who opens a shop on the moon.",
    "Write a short story of about 300 words about two strangers stuck in an elevator during a storm.",
    "Write a short story of about 300 words about a girl who teaches her grandfather to use a phone.",
    "Write a short story of about 300 words about a train that runs one day late every year.",
    "Write a short story of about 300 words about a robot that collects lost umbrellas.",
    "Write a short story of about 300 words about a village where it has not rained for ten years.",
    "Write a short story of about 300 words about a chess player who loses to a child.",
    "Write a short story of about 300 words about a library that opens only at night.",
    "Write a short story of about 300 words about a fisherman who catches a message in a bottle.",
    "Write a short story of about 300 words about a mountain guide on her last climb.",
    "Write a short story of about 300 words about a musician who can no longer hear high notes.",
    "Write a short story of about 300 words about a cat that moves between two families.",
    "Write a short story of about 300 words about a nurse on the first night shift of her career.",
    "Write a short story of about 300 words about a gardener who grows a tree in an apartment.",
    "Write a short story of about 300 words about a map maker who finds an island that is not on any map.",
]
SPEC_TASKS = {
    # Output mostly repeats the prompt: n-gram lookup and a draft model both match well.
    "edit": ["Rewrite the following Python code exactly as it is, but add a type hint to every function argument. "
             "Output only the code.\n\n" + f for f in SPEC_FUNCS],
    # Open-ended output: little to copy from the prompt.
    "open": SPEC_OPEN,
}


def child_spec(cfg):
    from vllm import SamplingParams
    from transformers import AutoTokenizer
    k = cfg["k"]
    method = cfg["method"]
    kw = dict(max_model_len=4096, disable_log_stats=False)  # LLM() turns stats off by default; spec counters need them
    if method == "ngram":
        kw["speculative_config"] = {"method": "ngram", "num_speculative_tokens": k,
                                    "prompt_lookup_max": 4, "prompt_lookup_min": 2}
    elif method == "draft":
        kw["speculative_config"] = {"method": "draft_model", "model": DRAFT, "num_speculative_tokens": k}
    try:
        llm = make_llm(**kw)
    except Exception as e:
        if method != "draft":
            raise
        log(f"draft_model method name not accepted ({e!r}); retrying without 'method'")
        kw["speculative_config"] = {"model": DRAFT, "num_speculative_tokens": k}
        llm = make_llm(**kw)
    tok = AutoTokenizer.from_pretrained(MODEL)

    def chat(text):
        msgs = [{"role": "user", "content": text}]
        try:
            return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    sp = SamplingParams(max_tokens=cfg["out_len"], temperature=0.0)   # greedy
    rows = []
    for task, texts in SPEC_TASKS.items():
        prompts = [chat(t) for t in texts]
        llm.generate(prompts, SamplingParams(max_tokens=8, temperature=0.0), use_tqdm=False)  # warm-up, fills the prefix cache
        for b in cfg["batch_sizes"]:
            m0 = metric_values(llm)
            t0 = time.perf_counter()
            if b == 1:
                # one request at a time, through all distinct prompts
                outs = [o for p in prompts for o in llm.generate([p], sp, use_tqdm=False)]
            else:
                outs = llm.generate([prompts[i % len(prompts)] for i in range(b)], sp, use_tqdm=False)
            dt = time.perf_counter() - t0
            m1 = metric_values(llm)
            n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
            d = lambda key: m1.get(key, 0) - m0.get(key, 0)
            drafts, dtok, acc = d("vllm:spec_decode_num_drafts"), d("vllm:spec_decode_num_draft_tokens"), \
                d("vllm:spec_decode_num_accepted_tokens")
            # tokens/s per request: at batch 1 the requests run one after another, so it is total tokens / total time
            per_req = n_tok / dt if b == 1 else n_tok / dt / b
            rows.append({"task": task, "batch": b, "n_requests": len(outs), "n_distinct_prompts": min(len(outs), len(prompts)),
                         "time_s": dt, "out_tokens": n_tok, "tok_per_s": n_tok / dt,
                         "tok_per_s_per_req": per_req, "num_drafts": drafts,
                         "draft_tokens": dtok, "accepted_tokens": acc,
                         "acceptance_rate": acc / dtok if dtok else None,
                         "mean_accepted_len": 1 + acc / drafts if drafts else None})
            accs = f"{acc:.0f} / {dtok:.0f} ({acc / dtok:.0%})" if dtok else "no drafts"
            log(f"{method} {task} b={b}: {per_req:.1f} tok/s per request, accepted / drafted {accs}")
    emit({"rows": rows})


CHILDREN = {"kv": child_kv, "batch": child_batch, "waves": child_waves, "spec": child_spec}


# --------------------------------------------------------------------------- server and load generator
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """Start `vllm serve` in its own process group; stop it on exit."""

    def __init__(self, tag: str, extra: list[str], max_model_len: int, startup_timeout: int = 1200):
        self.tag, self.extra, self.max_model_len, self.timeout = tag, extra, max_model_len, startup_timeout
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        exe = shutil.which("vllm")
        base = [exe, "serve"] if exe else [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
        cmd = base + [MODEL, "--host", "127.0.0.1", "--port", str(self.port),
                      "--max-model-len", str(self.max_model_len),
                      "--gpu-memory-utilization", str(GPU_UTIL), "--seed", "0", "--dtype", DTYPE] + self.extra
        RESULTS.mkdir(parents=True, exist_ok=True)
        self.logf = open(RESULTS / f"server_{self.tag}.log", "w")
        log("server: " + " ".join(cmd[1:]))
        self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited early; see {self.logf.name}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        log(f"server ready after {time.time()-t0:.0f} s")
                        return self
            except Exception:
                pass
            time.sleep(3)
        self.__exit__(None, None, None)
        raise TimeoutError("vllm serve did not become healthy")

    def metrics(self) -> dict:
        """Parse the Prometheus text from /metrics into {name: summed value}."""
        out = {}
        try:
            with urllib.request.urlopen(self.url + "/metrics", timeout=10) as r:
                for line in r.read().decode().splitlines():
                    if not line or line.startswith("#"):
                        continue
                    m = re.match(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eEinfINFNaN]+)$", line)
                    if m:
                        name = m.group(1)
                        name = name[:-6] if name.endswith("_total") else name
                        out[name] = out.get(name, 0.0) + float(m.group(3))
        except Exception as e:
            out["_error"] = repr(e)
        return out

    def __exit__(self, *a):
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(timeout=60)
        except Exception:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:
                pass
        self.logf.close()
        time.sleep(5)  # let the GPU memory go


async def one_request(session, url: str, req: dict, t_start: float) -> dict:
    """Send one streaming completion request at t_start + req['t']; record chunk arrival times."""
    delay = t_start + req["t"] - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    payload = {"model": MODEL, "prompt": req["prompt"], "max_tokens": req["max_tokens"],
               "temperature": 0.0, "stream": True, "ignore_eos": True,
               "stream_options": {"include_usage": True}}
    sent = time.perf_counter()
    times, usage, err = [], None, None
    try:
        async with session.post(url + "/v1/completions", json=payload) as resp:
            if resp.status != 200:
                err = f"HTTP {resp.status}: {(await resp.text())[:200]}"
            else:
                buf = b""
                async for chunk in resp.content.iter_any():
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.strip()
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            continue
                        obj = json.loads(data)
                        if obj.get("choices"):
                            times.append(time.perf_counter())
                        if obj.get("usage"):
                            usage = obj["usage"]
    except Exception as e:
        err = repr(e)
    n_out = (usage or {}).get("completion_tokens", len(times))
    rec = {"tag": req.get("tag", ""), "t_sched": req["t"], "in_len": len(req["prompt"]),
           "out_len": n_out, "error": err}
    if times:
        rec["ttft"] = times[0] - sent
        rec["e2e"] = times[-1] - sent
        rec["itl"] = [b - a for a, b in zip(times, times[1:])]
        rec["tpot"] = (times[-1] - times[0]) / (n_out - 1) if n_out > 1 else None
        rec["t_first_abs"] = times[0] - t_start
        rec["chunk_t"] = [x - t_start for x in times]
    return rec


async def run_load(url: str, reqs: list[dict], concurrency_cap: int = 2048) -> list[dict]:
    import aiohttp
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    conn = aiohttp.TCPConnector(limit=concurrency_cap)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        t_start = time.perf_counter() + 0.5
        return await asyncio.gather(*[one_request(session, url, r, t_start) for r in reqs])


def poisson_times(rate: float, n: int, rng: random.Random) -> list[float]:
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def summarize(recs: list[dict], ttft_slo: float, tpot_slo: float) -> dict:
    ok = [r for r in recs if r.get("ttft") is not None and not r.get("error")]
    ttft = [r["ttft"] for r in ok]
    tpot = [r["tpot"] for r in ok if r.get("tpot") is not None]
    itl = [x for r in ok for x in r.get("itl", [])]
    meet = [r for r in ok if r["ttft"] <= ttft_slo and (r.get("tpot") is None or r["tpot"] <= tpot_slo)]
    span = max((r["t_sched"] + r["e2e"]) for r in ok) - min(r["t_sched"] for r in ok) if ok else float("nan")
    return {"n": len(recs), "n_ok": len(ok), "errors": len(recs) - len(ok),
            "ttft_p50": pct(ttft, 50), "ttft_p90": pct(ttft, 90), "ttft_p99": pct(ttft, 99),
            "ttft_mean": statistics.fmean(ttft) if ttft else float("nan"),
            "tpot_p50": pct(tpot, 50), "tpot_p90": pct(tpot, 90), "tpot_p99": pct(tpot, 99),
            "itl_p50": pct(itl, 50), "itl_p99": pct(itl, 99), "itl_max": max(itl) if itl else float("nan"),
            "slo_attainment": len(meet) / len(recs) if recs else float("nan"),
            "out_tok_per_s": sum(r["out_len"] for r in ok) / span if ok else float("nan"),
            "span_s": span}


# --------------------------------------------------------------------------- experiments
def exp_kv():
    """KV pool tokens reported by vLLM vs the formula, at two max_model_len values."""
    f = kv_bytes_per_token()
    log(f"formula: {f}")
    for mml in ([4096] if SMOKE else [4096, 32768]):  # same on T4: the pool does not depend on max_model_len
        res, text = run_child("kv", {"max_model_len": mml, "gpu_util": GPU_UTIL})
        m = re.search(r"KV cache size: ([\d,]+) tokens", text)
        c = re.search(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text)
        a = re.search(r"Available KV cache memory: ([\d.]+) GiB", text)
        pool = int(m.group(1).replace(",", "")) if m else res.get("kv_cache_size_tokens")
        rec = {**f, **res, "max_model_len": mml, "gpu_util": GPU_UTIL, "pool_tokens": pool,
               "max_concurrency_reported": float(c.group(2)) if c else None,
               "kv_mem_gib_reported": float(a.group(1)) if a else None}
        if pool:
            rec["kv_pool_gib_from_formula"] = pool * f["kv_bytes_per_token"] / 2**30
            rec["max_concurrency_formula"] = pool / mml
        save("kv", rec)


def exp_batch():
    bs = [1, 4, 16] if SMOKE else ([1, 2, 4, 8, 16, 32, 64, 128] if T4 else [1, 2, 4, 8, 16, 32, 64, 128, 256])
    res, _ = run_child("batch", {"batch_sizes": bs, "in_len": 512, "out_len": 64 if SMOKE else 256})
    for r in res["rows"]:
        save("batch", {"in_len": 512, **r})


def exp_waves():
    rng = random.Random(3)
    B = 16 if SMOKE else 64
    N = 64 if SMOKE else (256 if T4 else 512)
    # Output lengths: log-normal, median about 128, clipped to [16, 1024] tokens.
    outs = [int(min(1024, max(16, rng.lognormvariate(math.log(128), 0.9)))) for _ in range(N)]
    res, _ = run_child("waves", {"slots": B, "n_requests": N, "in_len": 256, "out_lens": outs})
    waves = [outs[i:i + B] for i in range(0, N, B)]
    slot_steps_static = sum(B * max(w) for w in waves)
    save("waves", {"slots": B, "n_requests": N, "in_len": 256, "out_tokens": sum(outs),
                   "out_len_median": statistics.median(outs), "out_len_max": max(outs),
                   "slot_util_static": sum(outs) / slot_steps_static,
                   "tok_per_s_static": sum(outs) / res["t_static_s"],
                   "tok_per_s_continuous": sum(outs) / res["t_continuous_s"], **res,
                   "speedup": res["t_static_s"] / res["t_continuous_s"]})


def exp_load(ttft_slo=1.0, tpot_slo=0.050):
    rng = random.Random(4)
    rates = [2, 8] if SMOKE else ([0.5, 1, 2, 3, 4, 6, 8] if T4 else [1, 2, 4, 8, 12, 16, 24, 32])
    with Server("load", ["--max-num-seqs", "256"], max_model_len=4096) as srv:
        warm = [{"t": 0.0, "prompt": rand_ids(256, rng), "max_tokens": 16}] * 4
        asyncio.run(run_load(srv.url, warm))
        for rate in rates:
            n = int(min(200 if T4 else 400, max(40, rate * (15 if SMOKE else 60))))
            if SMOKE:
                n = min(n, 40)
            ts = poisson_times(rate, n, rng)
            reqs = [{"t": t, "prompt": rand_ids(rng.randint(128, 1024 if T4 else 2048), rng),
                     "max_tokens": rng.randint(64, 512)} for t in ts]
            m0 = srv.metrics()
            recs = asyncio.run(run_load(srv.url, reqs))
            m1 = srv.metrics()
            s = summarize(recs, ttft_slo, tpot_slo)
            pre = m1.get("vllm:num_preemptions", 0) - m0.get("vllm:num_preemptions", 0)
            save("load", {"rate": rate, "ttft_slo": ttft_slo, "tpot_slo": tpot_slo, "preemptions": pre, **s,
                          "ttft_all": [r.get("ttft") for r in recs], "tpot_all": [r.get("tpot") for r in recs]})


def exp_chunked():
    rng = random.Random(5)
    budgets = [512, 16384] if SMOKE else [512, 2048, 16384]
    # 24 long prompts arrive evenly spaced from t = 1.5 s. The decode streams are long enough to still be
    # running 2 s after the last arrival; decodes_cover_window in the result checks that.
    n_dec, dec_out = (8, 1536) if SMOKE else ((16, 2048) if T4 else (32, 2560))
    n_long, long_len, gap = (24, 4096, 0.25) if SMOKE else ((24, 4096, 1.0) if T4 else (24, 8192, 0.5))
    t_first_long = 1.5
    t_last_long = t_first_long + gap * (n_long - 1)
    t_win_end = t_last_long + 2.0
    for budget in budgets:
        with Server(f"chunk{budget}", ["--max-num-batched-tokens", str(budget), "--max-num-seqs", "128",
                                       "--no-enable-prefix-caching"], max_model_len=long_len + 512) as srv:
            asyncio.run(run_load(srv.url, [{"t": 0.0, "prompt": rand_ids(long_len, rng), "max_tokens": 4}]))
            reqs = [{"t": 0.05 * i, "prompt": rand_ids(128, rng), "max_tokens": dec_out, "tag": "decode"}
                    for i in range(n_dec)]
            reqs += [{"t": t_first_long + gap * j, "prompt": rand_ids(long_len, rng), "max_tokens": 16,
                      "tag": "long"} for j in range(n_long)]
            recs = asyncio.run(run_load(srv.url, reqs))
            itl_window, itl_all, dec_end = [], [], []
            for r in recs:
                if r["tag"] != "decode" or "chunk_t" not in r:
                    continue
                ct = r["chunk_t"]
                dec_end.append(ct[-1])
                for a, b in zip(ct, ct[1:]):
                    itl_all.append(b - a)
                    if t_first_long <= b <= t_win_end:
                        itl_window.append(b - a)
            covered = bool(dec_end) and min(dec_end) >= t_win_end
            if not covered:
                log(f"warning: a decode stream ended at {min(dec_end or [0]):.1f} s, before the window end {t_win_end:.1f} s")
            long_ttft = [r["ttft"] for r in recs if r["tag"] == "long" and r.get("ttft") is not None]
            # one decode stream's chunk times, for a timeline plot
            sample = next((r["chunk_t"] for r in recs if r["tag"] == "decode" and "chunk_t" in r), [])
            ms = [1e3 * x for x in itl_window]
            rec = {"max_num_batched_tokens": budget, "n_decode": n_dec, "decode_len": dec_out, "long_len": long_len,
                   "n_long": n_long, "long_gap_s": gap, "window_s": [t_first_long, t_win_end],
                   "itl_p50_ms": pct(ms, 50), "itl_p99_ms": pct(ms, 99), "itl_p999_ms": pct(ms, 99.9),
                   "itl_max_ms": max(ms) if ms else None, "n_gaps_over_50ms": sum(x > 50 for x in ms),
                   "itl_window_n": len(ms), "itl_p50_quiet_ms": 1e3 * pct(itl_all, 50),
                   "long_ttft_mean_s": statistics.fmean(long_ttft) if long_ttft else None,
                   "decodes_end_min_s": min(dec_end) if dec_end else None, "decodes_cover_window": covered,
                   "long_starts": [t_first_long + gap * j for j in range(n_long)],
                   "itl_window_ms": [round(x, 3) for x in ms],   # every gap in the window, all decode streams
                   "sample_chunk_t": sample}
            save("chunked", rec)
            log(f"budget {budget}: ITL P50 {rec['itl_p50_ms']:.1f}, P99 {rec['itl_p99_ms']:.1f}, "
                f"P99.9 {rec['itl_p999_ms']:.1f}, max {rec['itl_max_ms']:.1f} ms, {rec['n_gaps_over_50ms']} gaps > 50 ms "
                f"of {len(ms)}; long TTFT {rec['long_ttft_mean_s']:.3f} s")


def exp_prefix():
    rng = random.Random(6)
    sys_len, q_len, n = (1024, 32, 20) if SMOKE else (4096, 64, 60)
    system = rand_ids(sys_len, rng)
    for caching in ["off", "on"]:
        extra = ["--no-enable-prefix-caching"] if caching == "off" else ["--enable-prefix-caching"]
        with Server(f"prefix_{caching}", extra, max_model_len=sys_len + 512) as srv:
            asyncio.run(run_load(srv.url, [{"t": 0.0, "prompt": rand_ids(256, rng), "max_tokens": 4}]))
            orders = ["good"] if caching == "off" else ["bad", "good"]
            for order in orders:
                reqs = []
                for i in range(n):
                    q = rand_ids(q_len, rng)
                    uid = rand_ids(16, rng)  # e.g. a request id or timestamp
                    prompt = (uid + system + q) if order == "bad" else (system + q + uid)
                    reqs.append({"t": 0.25 * i, "prompt": prompt, "max_tokens": 32})
                m0 = srv.metrics()
                recs = asyncio.run(run_load(srv.url, reqs))
                m1 = srv.metrics()
                ttft = [r["ttft"] for r in recs[1:] if r.get("ttft") is not None]  # skip the first (cold)
                hits = m1.get("vllm:prefix_cache_hits", 0) - m0.get("vllm:prefix_cache_hits", 0)
                qs = m1.get("vllm:prefix_cache_queries", 0) - m0.get("vllm:prefix_cache_queries", 0)
                save("prefix", {"caching": caching, "order": order, "system_len": sys_len, "q_len": q_len,
                                "ttft_mean_ms": 1e3 * statistics.fmean(ttft), "ttft_p50_ms": 1e3 * pct(ttft, 50),
                                "ttft_p90_ms": 1e3 * pct(ttft, 90), "ttft_first_ms": 1e3 * (recs[0].get("ttft") or float("nan")),
                                "hit_tokens": hits, "query_tokens": qs,
                                "hit_rate": hits / qs if qs else None})


def exp_spec():
    k = 4
    bs = [1, 8] if SMOKE else ([1, 16] if T4 else [1, 32])
    for method in ["none", "ngram", "draft"]:
        try:
            res, _ = run_child("spec", {"method": method, "k": k, "batch_sizes": bs,
                                        "out_len": 128 if SMOKE else 256})
        except RuntimeError as e:
            log(f"spec {method} failed: {e}")
            save("spec", {"method": method, "k": k, "error": str(e)[-500:]})
            continue
        for r in res["rows"]:
            save("spec", {"method": method, "k": k, "draft_model": DRAFT if method == "draft" else None, **r})


EXPS = {"kv": exp_kv, "batch": exp_batch, "waves": exp_waves, "load": exp_load,
        "chunked": exp_chunked, "prefix": exp_prefix, "spec": exp_spec}


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "_child":
        CHILDREN[sys.argv[2]](json.loads(sys.argv[3]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=list(EXPS) + ["all"])
    ap.add_argument("--fresh", action="store_true", help="delete this experiment's old JSONL first")
    a = ap.parse_args()
    names = list(EXPS) if a.experiment == "all" else [a.experiment]
    log(f"preset {PRESET}  model {MODEL}  dtype {DTYPE}  gpu {gpu_name()}  vllm {vllm_version()}  smoke {SMOKE}  results {RESULTS}")
    for name in names:
        if a.fresh and (RESULTS / f"{name}.jsonl").exists():
            (RESULTS / f"{name}.jsonl").unlink()
        t0 = time.time()
        log(f"=== {name}")
        EXPS[name]()
        log(f"=== {name} done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
