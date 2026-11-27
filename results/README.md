# Results

This directory stores experiment outputs.

| Path | Contents |
|---|---|
| `summary_systems.csv` | Headline success / cost / quality by system |
| `summary_by_intent.csv` | Success rate by learning activity |
| `summary_quality_by_intent.csv` | Quality by learning activity |
| `summary_extra.json` | Pairwise comparisons, cache stats, judge agreement |
| `exp4_personalization.json` | Gap detection + sequencing-policy results |
| `exp5_scalability.json` | Concurrent-student throughput / latency |
| `raw/` | Per-turn system responses and cost ledgers |
| `judged/` | LLM-judge scores keyed by system and judge model |

`*.log` files from local runs are gitignored.
