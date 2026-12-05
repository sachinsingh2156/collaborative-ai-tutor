# Round 2: pre-registered plan (written 4 Dec 2026, before any new run)

Purpose: answer three supervisor comments with evidence rather than future-work promises.
All new results are reported whatever they show. Existing round-1 files are not modified;
everything new lives under `results/round2/` (and new `results/raw/*` / `results/judged/*` files
with new system names).

## Fixed settings (unchanged from round 1)
Same 122-turn workload, Ollama, temperature 0, seed 42, num_ctx 8192, primary judge gemma3:12b with
the same prompts, same success definitions, same laptop, one system at a time.

## Comment 1: who examines the examiner?

- **1A Judge panel.** Re-score every turn of B1-Single-L, B2-MAS-L, B1-Single-S, F-MALF and
  F-MALF-allAgents (plus the round-2 variants) with phi4:14b (Microsoft) and llama3.1:8b (Meta), in
  addition to gemma3:12b (Google). None of these share a family with the tutors (Qwen).
  Report: pairwise Cohen's kappa and Fleiss' kappa on success; per-system success under each judge;
  per-judge and majority-vote paired tests of F-MALF vs each baseline.
  *The main claim ("F-MALF and B1-Single-L are statistically indistinguishable") holds under a
  judge if the exact McNemar p >= 0.05 for that judge.* It is called robust if it holds under all
  three judges and the majority vote.
- **1B Stress test (known ground truth).** Take replies that the primary judge marked successful
  from B1-Single-L and F-MALF and create deterministic, known-bad versions:
  (i) *planted error*: a sentence asserting the course's documented misconception for that concept;
  (ii) *off-topic*: the reply to a turn on a different concept;
  (iii) *truncated*: only the first 25% of words;
  (iv) *wrong quiz answer*: the ANSWER line replaced with a known distractor.
  Report each judge's detection rate (known-bad reply scored as not successful) per type, plus
  each judge's pass rate on the untouched originals. Target: detection >= 80% per type.
- **1C Bias checks.** Within each intent, Spearman correlation between reply length and judged
  quality, per judge; and whether any judge rates one system unusually high relative to the
  other two judges.

## Comment 2: is "more AI made it worse" overgeneralised?

- **2A No-cap fan-out (`F-MALF-allAgents-noCap`).** Identical to F-MALF-allAgents but the
  synthesiser prompt has no word limit and max_tokens is 800 instead of 400.
  *If its success is still significantly below F-MALF (McNemar p < 0.05), the drop is not explained
  by the cap. If not, we report that the cap was a material cause.*
- **2C Failure breakdown.** Classify every turn F-MALF got right and a fan-out variant got wrong by
  intent and failure type (format lost, wrong answer introduced, factual error, wrong next step).

## Comment 3: what about selective collaboration?

- **3A Checker hand-off (`F-MALF-verify`).** For explain and doubt turns only, the specialist's
  draft goes to a second 3B agent (Verifier), which checks it against the course notes and returns
  either the draft unchanged ("APPROVED") or a corrected reply. Sequential, at most 2 LLM calls;
  every other intent identical to F-MALF.
- **3C Confidence-triggered escalation (`F-MALF-escalate`).** For explain and doubt turns, the
  same Verifier checks the 3B draft; only if it flags a problem is the turn re-answered by the
  30B-A3B model (same specialist prompt). Every other intent identical to F-MALF.
- **Control (`F-MALF-rerun`).** F-MALF run again unchanged, to measure run-to-run drift.

Primary outcome for 3A/3C: overall success vs F-MALF and vs B1-Single-L (paired McNemar, paired
bootstrap 95% CI). Secondary: explain+doubt success; compute per turn; resident memory; share of
turns escalated. "Selective collaboration helps" is claimed only if success is significantly higher
than F-MALF (p < 0.05); otherwise we report the point estimate, CI and cost, and say no
significant difference was found.

## Addendum (added during the run, after the control finished, before any panel or stress results)

The F-MALF control rerun reproduced all 122 responses **word for word** (temperature 0, seed 42), but
its measured GPU time was 0.90 s/turn against 2.09 s/turn in round 1: the laptop's throughput differs
between sessions, while tokens and FLOP estimates are identical. Round-1 systems were also run at different
times. To keep cost comparisons fair we added a **same-session timing block**: after all judging finishes,
every main system and every round-2 variant is re-run back-to-back with nothing else running
(`experiments/run_round2b.sh`). Because outputs are deterministic, success rates come from the judged runs;
any rerun whose responses differ from the judged run is reported as such. Cost tables in the revised
report use the same-session block, and round-1 timings are kept alongside for transparency.
