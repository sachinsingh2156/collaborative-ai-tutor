# F-MALF — Frugal Multi-Agent Learning Framework

Research prototype asking whether several small, cheaply orchestrated agents can match a large single- or multi-agent tutor on learning-task quality at a fraction of the compute.

Everything runs locally through [Ollama](https://ollama.com). No cloud APIs.

| Metric (122 labelled turns) | Single tutor (30B-A3B) | Conventional MAS (30B-A3B) | **F-MALF (proposed)** |
|---|---|---|---|
| Success rate | 91.0% | 91.8% | **90.2%** |
| GPU-s / turn | 3.10 | ~9.4 | **~2.1** |
| Resident memory | 19.6 GB | ~19.6 GB | **4.1 GB** |

## Features

- **Zero-LLM router** — intent + concept routing with rules first, embeddings as fallback
- **Selective activation** — one specialist per student turn
- **Heterogeneous models** — 3B teacher, 1.5B / deterministic assessment, BKT mentor
- **Shared memory** — dense RAG over course notes + semantic cache
- **Reproducible experiments** — workload, judges, ablations, analysis, and figures

## Repository layout

```
fmalf/                 Core framework (LLM client, router, agents, systems, BKT)
data/                  Course corpus builder + generated course/workload JSON
experiments/           Exp 1–5 runners, LLM judge, analysis, figure scripts
results/               Summary tables, raw/judged logs, experiment JSON
figures/               Architecture + result plots
```

| Path | Role |
|---|---|
| `data/build_data.py` | Builds Deep Learning course data: concepts, notes, misconceptions, question bank, 122-turn workload |
| `fmalf/llm.py` | Ollama client with per-call accounting (tokens, GPU-s, FLOP proxy) |
| `fmalf/knowledge.py` | Course, dense retriever, semantic cache, deterministic grader |
| `fmalf/router.py` | Zero-LLM coordinator (intent + concept) |
| `fmalf/bkt.py` | Mentor student model (Bayesian Knowledge Tracing) |
| `fmalf/agents.py` | Shared agent prompts |
| `fmalf/systems.py` | Single tutors, conventional MAS, F-MALF + ablations |
| `experiments/run_workload.py` | Exp 1–3: serve the workload |
| `experiments/judge.py` | Reference-grounded LLM judge + deterministic checks |
| `experiments/exp4_personalization.py` | Exp 4: gap detection & sequencing policies |
| `experiments/exp5_scalability.py` | Exp 5: concurrent students |
| `experiments/analyze.py` | Tables (`results/*.csv`) and figures (`figures/*.png`) |

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally
- Models used in the full paper pipeline:

```bash
ollama pull qwen2.5:1.5b qwen2.5:3b nomic-embed-text \
  qwen3:30b-a3b gemma3:12b llama3.1:8b
```

Optional: set `OLLAMA_HOST` (see `.env.example`) if Ollama is not on `localhost:11434`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Or install pinned deps only:

```bash
pip install -r requirements.txt
```

## Reproduce

From the repository root:

```bash
python data/build_data.py
./experiments/run_main.sh          # Exp 1–3 + judging (~3–4 h on an M4 Pro)
python experiments/exp4_personalization.py
python experiments/exp5_scalability.py
python experiments/analyze.py
```

Quick smoke test:

```bash
python experiments/run_workload.py --systems F-MALF --limit 10
```

Pre-computed summaries and figures under `results/` and `figures/` let you inspect headline results without re-running the full pipeline.

## Systems under comparison

| ID | Description |
|---|---|
| `B1-Single-L` | Single tutor on `qwen3:30b-a3b` |
| `B1-Single-S` | Single tutor on `qwen2.5:3b` |
| `B2-MAS-L` | Conventional MAS (LLM coordinator + all specialists + synthesiser) |
| `F-MALF` | Proposed frugal multi-agent system |
| `F-MALF-noCache` / `noRAG` / `allAgents` / `homog3B` | Ablations |

## Notes and caveats

- `qwen3:30b-a3b` needs `num_ctx` capped (8k here). Its 262k default can OOM on Metal. On Ollama 0.40.3, `think:false` was not honoured, so the client uses Qwen3 non-thinking mode via a raw ChatML prompt with an empty `<think></think>` block.
- **Compute** is GPU-occupancy seconds from Ollama (`total_duration − load_duration`) with calls run sequentially. It is not wall-clock energy.
- Students in Exp 4 are **simulated**. Results measure mentor *decision quality*, not real learning gains.

## Citation

If you use this code, please cite it:

```bibtex
@software{singh2026fmalf,
  author = {Singh, Sachin},
  title  = {F-MALF: Frugal Multi-Agent Learning Framework},
  year   = {2026}
}
```

See also `CITATION.cff`.

## License

MIT — see [LICENSE](LICENSE).
