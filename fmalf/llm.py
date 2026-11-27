"""Thin Ollama client with per-call accounting (tokens, compute time, FLOP proxy)."""
import os
import time
import threading
import requests

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
NUM_CTX = 8192  # default 262k context OOMs the 30B model on Metal

# Active parameters per generated/processed token (MoE uses only routed experts).
ACTIVE_PARAMS = {
    "qwen3:30b-a3b": 3.3e9, "qwen2.5:3b": 3.09e9, "qwen2.5:1.5b": 1.54e9,
    "gemma3:12b": 12.2e9, "llama3.1:8b": 8.0e9, "nomic-embed-text": 0.137e9,
}
# Total (resident) parameters — what determines memory footprint.
TOTAL_PARAMS = {
    "qwen3:30b-a3b": 30.5e9, "qwen2.5:3b": 3.09e9, "qwen2.5:1.5b": 1.54e9,
    "gemma3:12b": 12.2e9, "llama3.1:8b": 8.0e9, "nomic-embed-text": 0.137e9,
}


class Ledger:
    """Collects every model call made while serving one student turn."""
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def add(self, **kw):
        with self.lock:
            self.calls.append(kw)

    def summary(self):
        c = self.calls
        return {
            "llm_calls": sum(1 for x in c if x["kind"] == "chat"),
            "embed_calls": sum(1 for x in c if x["kind"] == "embed"),
            "tok_in": sum(x["tok_in"] for x in c),
            "tok_out": sum(x["tok_out"] for x in c),
            "compute_s": sum(x["compute_s"] for x in c),
            "gflops": sum(x["gflops"] for x in c),
            "models": sorted({x["model"] for x in c}),
            "agents": [x.get("agent") for x in c if x["kind"] == "chat"],
        }


def _gflops(model, tok_in, tok_out):
    return 2 * ACTIVE_PARAMS.get(model, 3e9) * (tok_in + tok_out) / 1e9


def chat(model, system, user, ledger=None, agent=None, max_tokens=350, json_mode=False,
         temperature=0.0, retries=3):
    opts = {"temperature": temperature, "seed": 42, "num_predict": max_tokens, "num_ctx": NUM_CTX}
    if model.startswith("qwen3"):
        # Ollama's think=false is not honoured by this build; use Qwen3's documented non-thinking
        # mode instead: raw ChatML with an empty <think></think> block pre-filled.
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                  f"<|im_start|>assistant\n<think>\n\n</think>\n\n")
        url, body = "/api/generate", {"model": model, "prompt": prompt, "raw": True, "stream": False,
                                      "keep_alive": "5m", "options": opts}
    else:
        url, body = "/api/chat", {"model": model, "stream": False, "keep_alive": "5m", "options": opts,
                                  "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": user}]}
    if json_mode:
        body["format"] = "json"
    for attempt in range(retries):
        t0 = time.perf_counter()
        r = requests.post(f"{OLLAMA}{url}", json=body, timeout=900)
        wall = time.perf_counter() - t0
        d = r.json()
        if d.get("done") and "eval_count" in d:
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"ollama failed for {model}: {d}")
    text = (d["message"]["content"] if "message" in d else d["response"]).strip()
    if text.startswith("<think>"):
        text = text.split("</think>")[-1].strip()
    ti, to = d.get("prompt_eval_count", 0), d.get("eval_count", 0)
    compute = (d["total_duration"] - d.get("load_duration", 0)) / 1e9
    if ledger is not None:
        ledger.add(kind="chat", model=model, agent=agent, tok_in=ti, tok_out=to, compute_s=compute,
                   wall_s=wall, gflops=_gflops(model, ti, to))
    return text


def embed(texts, ledger=None, model="nomic-embed-text"):
    if isinstance(texts, str):
        texts = [texts]
    t0 = time.perf_counter()
    d = requests.post(f"{OLLAMA}/api/embed", json={"model": model, "input": texts, "keep_alive": "5m"},
                      timeout=300).json()
    compute = (d.get("total_duration", 0) - d.get("load_duration", 0)) / 1e9
    ti = d.get("prompt_eval_count", 0)
    if ledger is not None:
        ledger.add(kind="embed", model=model, agent="embed", tok_in=ti, tok_out=0, compute_s=compute,
                   wall_s=time.perf_counter() - t0, gflops=_gflops(model, ti, 0))
    return d["embeddings"]


def warm(model):
    if model == "nomic-embed-text":
        embed("warm")
    else:
        chat(model, "You are helpful.", "Say OK.", max_tokens=2)


def resident_models():
    d = requests.get(f"{OLLAMA}/api/ps").json()
    return {m["name"]: m["size"] for m in d.get("models", [])}
