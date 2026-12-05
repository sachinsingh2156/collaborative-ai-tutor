"""Apply the round-2 revision to the technical report. Every inserted or changed passage is wrapped in <mark>
(yellow highlight). Source: the round-1 report as committed in git (so the script is idempotent).
Usage: python experiments/round2_update_report.py
"""
import json, subprocess, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "F-MALF-technical-report.md"
src = subprocess.run(["git", "show", "HEAD:report/F-MALF-technical-report.md"], cwd=ROOT, capture_output=True,
                     text=True, check=True).stdout
R = json.loads((ROOT / "results/round2/summary_round2.json").read_text())
T, P, ST = R["same_session"], R["panel"], R["stress"]
SYS = {r["system"]: r for r in R["systems"]}


def M(x):
    return f"<mark>{x}</mark>"


def jl(p):
    return [json.loads(x) for x in pathlib.Path(p).read_text().splitlines()]


def rerun_success(s):
    d = jl(ROOT / f"results/judged/{s}-rerun__gemma3_12b.jsonl")
    return 100 * np.mean([bool(x["success"]) for x in d]), len(d)


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def pct(x): return f"{100 * x:.1f}%"


def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def test(name):
    return P["tests"][name]


def dci(t):
    return f"{t['diff_pts']:+.1f} [{t['ci_pts'][0]:+.1f}, {t['ci_pts'][1]:+.1f}]".replace("-", "−")


n_changes = 0


def rep(old, new, count=1):
    global src, n_changes
    assert src.count(old) == count, (src.count(old), old[:80])
    src = src.replace(old, new)
    n_changes += 1


# ---- numbers -------------------------------------------------------------------------------------
fm, bl, bs, b2 = T["F-MALF"], T["B1-Single-L"], T["B1-Single-S"], T["B2-MAS-L"]
gpu_save_l = 100 * (1 - fm["compute_s"] / bl["compute_s"])
gpu_save_mas = 100 * (1 - fm["compute_s"] / b2["compute_s"])
mas_ratio = b2["compute_s"] / bl["compute_s"]
fan_ratio = T["F-MALF-allAgents"]["compute_s"] / fm["compute_s"]
Q = {"B1-Single-L": 0.896, "B2-MAS-L": 0.857, "B1-Single-S": 0.837, "F-MALF": 0.884}
eff = {s: (Q[s] / Q["B1-Single-L"]) / (T[s]["compute_s"] / bl["compute_s"]) for s in Q}
second = T.get("F-MALF (2nd timing session)")
speedups = [100 * (1 - v["compute_s"] / v["round1_compute_s"]) for k, v in T.items()
            if k in ("F-MALF", "B1-Single-L", "B1-Single-S", "B2-MAS-L", "F-MALF-allAgents", "F-MALF-noCache",
                     "F-MALF-noRAG", "F-MALF-homog3B")]
b1r, _ = rerun_success("B1-Single-L"); b2r, _ = rerun_success("B2-MAS-L")
bsr, _ = rerun_success("B1-Single-S"); far, _ = rerun_success("F-MALF-allAgents"); ncr, _ = rerun_success("F-MALF-allAgents-noCap")
esc, ver = R["F-MALF-escalate_detail"], R["F-MALF-verify_detail"]
kap = [v["kappa"] for v in P["kappa_pairs"].values()]
agr = [v["agreement"] for v in P["kappa_pairs"].values()]
det = {k: [ST[j][k]["detection_rate"] for j in ST] for k in ("planted", "offtopic", "truncated", "wrong_ans")}
JN = {"gemma3_12b": "Gemma3-12B", "llama3.1_8b": "Llama3.1-8B", "phi4_latest": "Phi-4 14B", "majority": "Majority of 3"}
LAB = {"B1-Single-L": "Single tutor (30B-A3B)", "B2-MAS-L": "Conventional MAS (30B-A3B)", "B1-Single-S": "Single tutor (3B)",
       "F-MALF": "**F-MALF**", "F-MALF-allAgents": "Fan-out (180-word synthesis)",
       "F-MALF-allAgents-noCap": "Fan-out, no synthesis cap", "F-MALF-verify": "F-MALF + verifier",
       "F-MALF-escalate": "F-MALF + escalation"}

# ---- title block, abstract, key results ----------------------------------------------------------
rep("using a fifth of the memory and a third less GPU time, on a single laptop.*",
    f"using a fifth of the memory and {M(f'{gpu_save_l:.0f}% less GPU time')}, on a single laptop.*")
rep("Sachin Singh · 2 December 2026",
    "Sachin Singh · 2 December 2026 · " + M("revised 5 December 2026: round-2 robustness experiments added; all changes are highlighted"))
rep("**79% less memory** (4.1 GB vs 19.6 GB), **32% less GPU time**, **59% fewer FLOPs** and **52% fewer tokens** than the single large tutor, and **89% less GPU time** than the conventional multi-agent system. Its median response time was 1.6 s, against 3.0 s and 18.0 s.",
    f"**79% less memory** (4.1 GB vs 19.6 GB), **{M(f'{gpu_save_l:.0f}%')} less GPU time**, **59% fewer FLOPs** and **52% fewer tokens** than the single large tutor, and **{M(f'{gpu_save_mas:.0f}%')} less GPU time** than the conventional multi-agent system. Its median response time was {M(f'{fm['latency_p50']:.1f} s, against {bl['latency_p50']:.1f} s and {b2['latency_p50']:.1f} s (all systems timed back-to-back in one session)')}.")
rep("All experiments ran locally on one Apple M4 Pro laptop through Ollama.\n\n---",
    "All experiments ran locally on one Apple M4 Pro laptop through Ollama.\n\n" + M(
        f"**Robustness (round 2).** Following review, we re-scored every reply with two further judges from other model "
        f"families (Llama3.1-8B and Phi-4 14B) and stress-tested the judges with replies of known quality. The parity "
        f"result held under all three judges and under their majority vote (exact McNemar p ≥ {min(test(f'{j}: F-MALF vs B1-Single-L')['p'] for j in JN):.2f}). "
        f"The judges caught every wrong quiz answer and {100 * np.mean(det['offtopic']):.0f}% of off-topic replies, but only "
        f"{100 * min(det['planted']):.0f}–{100 * max(det['planted']):.0f}% of single planted false sentences, so absolute success "
        f"rates should be read as upper bounds. Fan-out to every agent stayed significantly worse than single dispatch even "
        f"without its 180-word synthesis cap under two of the three judges. Two selective forms of collaboration, a "
        f"verifier and verifier-triggered escalation to the 30B-A3B model, did not significantly improve success: "
        f"escalation matched the large tutor on explanations, but needed {T['F-MALF-escalate']['resident_gb']:.1f} GB of memory.") + "\n\n---")
rep("| Less compute per turn | 2.09 vs 3.10 GPU-s (−32%); 1,428 vs 3,477 GFLOPs (−59%); 266 vs 551 tokens (−52%) |",
    f"| Less compute per turn | {M(f'{fm['compute_s']:.2f} vs {bl['compute_s']:.2f} GPU-s (−{gpu_save_l:.0f}%, same-session timing)')}; 1,428 vs 3,477 GFLOPs (−59%); 266 vs 551 tokens (−52%) |")
rep("| Cheapest cost per successful task among high-quality systems | 2.32 GPU-s vs 3.40 (single 30B-A3B) and 19.99 (conventional MAS) |",
    f"| {M('Cheapest cost per successful task of all systems')} | {M(f'{fm['cost_per_success_s']:.2f} GPU-s vs {bl['cost_per_success_s']:.2f} (single 30B-A3B), {bs['cost_per_success_s']:.2f} (single 3B) and {b2['cost_per_success_s']:.2f} (conventional MAS)')} |")
rep("| Faster typical response | median latency 1.6 s vs 3.0 s (single) and 18.0 s (MAS) |",
    f"| Faster responses | {M(f'median latency {fm['latency_p50']:.1f} s vs {bl['latency_p50']:.1f} s (single) and {b2['latency_p50']:.1f} s (MAS); p95 {fm['latency_p95']:.1f} s vs {bl['latency_p95']:.1f} s and {b2['latency_p95']:.1f} s')} |")
t_maj = test("majority: F-MALF vs B1-Single-L")
rep("| Perfect structured tasks | 100% on quizzes (10/10) and answer grading (28/28) |",
    "| Perfect structured tasks | 100% on quizzes (10/10) and answer grading (28/28) |\n"
    f"| {M('Parity does not depend on the judge')} | {M(f'F-MALF vs single 30B-A3B: p = 1.00 under each of Gemma3-12B, Llama3.1-8B and Phi-4; p = {t_maj['p']:.2f} under majority vote')} |\n"
    f"| {M('The judges have a blind spot')} | {M(f'100% of wrong quiz answers caught, but only {100 * min(det['planted']):.0f}–{100 * max(det['planted']):.0f}% of single planted false sentences')} |\n"
    f"| {M('Selective collaboration did not beat single dispatch')} | {M(f'verifier {dci(R['paired']['F-MALF-verify vs F-MALF'])} points (p = {R['paired']['F-MALF-verify vs F-MALF']['p']:.2f}); escalation {dci(R['paired']['F-MALF-escalate vs F-MALF'])} points (p = {R['paired']['F-MALF-escalate vs F-MALF']['p']:.2f}) at {T['F-MALF-escalate']['resident_gb']:.1f} GB')} |")

# ---- introduction --------------------------------------------------------------------------------
rep("4. **Ablations showing which frugal mechanisms carry quality**, and evidence that adding agents can *reduce* quality.",
    "4. **Ablations showing which frugal mechanisms carry quality**, and evidence that " +
    M("unconditional fan-out to every agent can *reduce* quality, while two selective forms of collaboration did not significantly improve it."))
rep("5. **A controlled personalisation study** showing that a classical, zero-compute student model outperforms LLM mentors, and that sequencing quality is bounded by diagnostic evidence.",
    "5. **A controlled personalisation study** showing that a classical, zero-compute student model outperforms LLM mentors, and that sequencing quality is bounded by diagnostic evidence.\n" +
    "6. " + M("**A judge-robustness protocol**: a three-judge panel from three model families, and a stress test that measures each judge against replies of known quality."))

# ---- setup ---------------------------------------------------------------------------------------
rep("All systems receive the same course notes and session context; they differ only in orchestration and models.",
    M("**Round-2 variants**, added after review and pre-registered in `results/round2/PREREGISTRATION.md` before any were run:") + "\n\n"
    "- " + M("**Fan-out without synthesis cap**: as *without selective activation*, but the synthesiser prompt has no word limit and may generate up to 800 tokens instead of 400.") + "\n"
    "- " + M("**F-MALF + verifier**: on explain and doubt turns, a second Qwen2.5-3B agent checks the specialist's draft against the notes and either approves it or returns a corrected reply. This is sequential hand-off, not fan-out: at most two LLM calls per turn.") + "\n"
    "- " + M("**F-MALF + escalation**: the same verifier, but when it does not approve the 3B draft the turn is re-answered by Qwen3-30B-A3B with the same specialist prompt.") + "\n"
    "- " + M("**Control rerun**: F-MALF unchanged, to measure run-to-run drift.") + "\n\n"
    "All systems receive the same course notes and session context; they differ only in orchestration and models.")
rep("re-scored the first 40 explain/doubt turns of each of the four main systems (160 items).",
    "re-scored the first 40 explain/doubt turns of each of the four main systems (160 items). " +
    M("In round 2, Llama3.1-8B and Phi-4 14B (Abdin et al., 2024) re-scored **every** turn of the four main systems, the fan-out ablation and the three round-2 variants (8 × 122 turns), giving a three-judge panel from three model families (Google, Meta and Microsoft), none of which is the tutors' family (Qwen). The judges also scored a stress-test set of replies with known flaws (Section 5.8)."))
rep("- **Wall-clock time** to serve the whole workload.",
    "- **Wall-clock time** to serve the whole workload.\n- " +
    M("**Timing protocol.** GPU time for identical outputs varied between sessions on the same laptop (Section 5.2), so every cost comparison in this revision uses timings from one back-to-back session with nothing else running. Tokens and FLOP estimates do not depend on timing."))

# ---- 5.1 -------------------------------------------------------------------------------------------
def cell(s, k, fmt):
    return M(fmt(T[s][k]))
rep("| Single tutor (30B-A3B) | 91.0% [86, 96] | **0.896** | 0.8% | 3.10 [2.94, 3.26] | 551 | 3,477 | 19.6 GB | 3.40 | 1.00 |",
    f"| Single tutor (30B-A3B) | 91.0% [86, 96] | **0.896** | 0.8% | {M(f'{bl['compute_s']:.2f} [{bl['compute_ci'][0]:.2f}, {bl['compute_ci'][1]:.2f}]')} | 551 | 3,477 | 19.6 GB | {cell('B1-Single-L', 'cost_per_success_s', f2)} | 1.00 |")
rep("| Conventional MAS (30B-A3B) | **91.8%** [87, 96] | 0.857 | **0.0%** | 18.35 [17.16, 19.68] | 3,818 | 25,041 | 19.6 GB | 19.99 | 0.16 |",
    f"| Conventional MAS (30B-A3B) | **91.8%** [87, 96] | 0.857 | **0.0%** | {M(f'{b2['compute_s']:.2f} [{b2['compute_ci'][0]:.2f}, {b2['compute_ci'][1]:.2f}]')} | 3,818 | 25,041 | 19.6 GB | {cell('B2-MAS-L', 'cost_per_success_s', f2)} | {M(f2(eff['B2-MAS-L']))} |")
rep("| Single tutor (3B) | 86.9% [80, 93] | 0.837 | 3.3% | **1.99** [1.83, 2.17] | 540 | 3,193 | **2.8 GB** | **2.29** | 1.46 |",
    f"| Single tutor (3B) | 86.9% [80, 93] | 0.837 | 3.3% | {M(f'{bs['compute_s']:.2f} [{bs['compute_ci'][0]:.2f}, {bs['compute_ci'][1]:.2f}]')} | 540 | 3,193 | **2.8 GB** | {cell('B1-Single-S', 'cost_per_success_s', f2)} | {M(f2(eff['B1-Single-S']))} |")
rep("| **F-MALF** | 90.2% [84, 95] | 0.884 | **0.0%** | 2.09 [1.69, 2.55] | **266** | **1,428** | 4.1 GB | 2.32 | **1.46** |",
    f"| **F-MALF** | 90.2% [84, 95] | 0.884 | **0.0%** | **{M(f'{fm['compute_s']:.2f} [{fm['compute_ci'][0]:.2f}, {fm['compute_ci'][1]:.2f}]')}** | **266** | **1,428** | 4.1 GB | **{cell('F-MALF', 'cost_per_success_s', f2)}** | **{M(f2(eff['F-MALF']))}** |")
rep("![Quality vs compute](../figures/fig1_cost_quality.png)\n*Figure 2. Success rate against GPU compute per turn (log scale). F-MALF sits beside the large single tutor in success at about two-thirds of its compute.*",
    "*" + M("GPU-s, cost per success and efficiency ratio use the same-session timings of Section 5.2; round-1 timings are listed there for transparency.") + "*\n\n"
    "![Quality vs compute](../figures/fig1_cost_quality_v2.png)\n*Figure 2. Success rate against GPU compute per turn (log scale). F-MALF sits beside the large single tutor in success at " +
    M(f"about {100 * fm['compute_s'] / bl['compute_s']:.0f}% of its compute (same-session timing)") + ".*")
rep("2. **A fraction of the resources.** Against the single 30B-A3B tutor, F-MALF uses 79% less memory, 32% less GPU time, 59% fewer FLOPs and 52% fewer tokens. Against the conventional MAS, it uses 89% less GPU time and 93% fewer tokens.",
    f"2. **A fraction of the resources.** Against the single 30B-A3B tutor, F-MALF uses 79% less memory, {M(f'{gpu_save_l:.0f}%')} less GPU time, 59% fewer FLOPs and 52% fewer tokens. Against the conventional MAS, it uses {M(f'{gpu_save_mas:.0f}%')} less GPU time and 93% fewer tokens.")
rep("3. **The best cost per success among high-quality systems.** F-MALF's 2.32 GPU-s per successful task is 32% below the single large tutor (3.40) and 88% below the conventional MAS (19.99). Only the single 3B tutor is marginally cheaper (2.29), at 3.3 points lower success and the highest factual-error rate of the main systems (3.3%).",
    "3. " + M(f"**The best cost per success of all systems.** F-MALF's {fm['cost_per_success_s']:.2f} GPU-s per successful task is {100 * (1 - fm['cost_per_success_s'] / bl['cost_per_success_s']):.0f}% below the single large tutor ({bl['cost_per_success_s']:.2f}), {100 * (1 - fm['cost_per_success_s'] / bs['cost_per_success_s']):.0f}% below the single 3B tutor ({bs['cost_per_success_s']:.2f}) and {100 * (1 - fm['cost_per_success_s'] / b2['cost_per_success_s']):.0f}% below the conventional MAS ({b2['cost_per_success_s']:.2f}). With round-1 timings, the single 3B tutor had been marginally cheaper (2.29 vs 2.32); re-timed in one session, F-MALF is cheaper, and the 3B tutor also has 3.3 points lower success and the highest factual-error rate of the main systems (3.3%)."))
t_l = test("llama3.1_8b: F-MALF vs B2-MAS-L"); t_p = test("phi4_latest: F-MALF vs B2-MAS-L")
rep("4. **Six calls per turn bought almost nothing.** The conventional MAS spent 5.9× the compute of the single large tutor for +0.8 points of success.",
    f"4. **Six calls per turn bought almost nothing.** The conventional MAS spent {M(f'{mas_ratio:.1f}×')} the compute of the single large tutor for +0.8 points of success.")
rep("which lowered its judged quality.\n\n**A note on the baseline.**",
    "which lowered its judged quality. " + M(
        f"How the conventional MAS fares depends on the judge: Phi-4 also rated it level with F-MALF ({dci(t_p)} points, p = {pv(t_p['p'])}), but Llama3.1-8B rated it {abs(t_l['diff_pts']):.1f} points below F-MALF (p {pv(t_l['p']) if t_l['p'] < 0.001 else '= ' + pv(t_l['p'])}) (Section 5.8.1).") +
    "\n\n**A note on the baseline.**")
rep("This is why the memory saving (79%) is much larger than the GPU-time saving (32%)",
    f"This is why the memory saving (79%) is much larger than the GPU-time saving ({M(f'{gpu_save_l:.0f}%')})")

# ---- 5.2 -------------------------------------------------------------------------------------------
old_hdr = "| System | LLM calls / turn | Turns with no LLM call | Tokens / turn | GFLOPs / turn | GPU-s / turn | Latency p50 | Latency p95 | Wall time, 122 turns | Memory |\n|---|---|---|---|---|---|---|---|---|---|\n"
assert old_hdr in src
start = src.index(old_hdr); end = src.index("\n\n", start + len(old_hdr))
rows = src[start + len(old_hdr):end].split("\n")
key = ["B1-Single-L", "B2-MAS-L", "B1-Single-S", "F-MALF", "F-MALF-noCache", "F-MALF-noRAG", "F-MALF-homog3B", "F-MALF-allAgents"]
new_rows = []
for row, k in zip(rows, key):
    c = [x.strip() for x in row.strip("|").split("|")]
    v = T[k]
    bold = k == "F-MALF"
    def b(x, on=False):
        return f"**{x}**" if on else x
    c[5] = b(M(f"{v['compute_s']:.2f}"), bold)
    c[6] = b(M(f"{v['latency_p50']:.2f} s"), bold)
    c[7] = b(M(f"{v['latency_p95']:.2f} s"), k == min(("B1-Single-L", "B2-MAS-L", "B1-Single-S", "F-MALF"), key=lambda s: T[s]["latency_p95"]))
    c[8] = M(f"{v['wall_min']:.1f} min")
    c.insert(6, M(f"{v['round1_compute_s']:.2f}"))
    new_rows.append("| " + " | ".join(c) + " |")
src = src[:start] + ("| System | LLM calls / turn | Turns with no LLM call | Tokens / turn | GFLOPs / turn | GPU-s / turn | "
                     + M("GPU-s / turn, round 1") + " | Latency p50 | Latency p95 | Wall time, 122 turns | Memory |\n"
                     "|---|---|---|---|---|---|---|---|---|---|---|\n") + "\n".join(new_rows) + src[end:]
n_changes += 1
old_tail = src[src.index("F-MALF has the lowest median latency of the main systems, 1.6 s"):src.index("![Cost per successful task]")]
p95_main = {s: T[s]["latency_p95"] for s in ("B1-Single-L", "B2-MAS-L", "B1-Single-S", "F-MALF")}
src = src.replace(old_tail, M(
    f"**Timing drift and same-session re-timing.** Rerunning F-MALF reproduced all 122 responses word for word, yet measured "
    f"{fm['compute_s']:.2f} instead of {fm['round1_compute_s']:.2f} GPU-s per turn: GPU time depends on the laptop's state, and the "
    f"round-1 systems had been timed at different times. We therefore re-timed every system back-to-back in one session with nothing "
    f"else running" + (f" (the three ablations in a second session, anchored by another F-MALF run at {second['compute_s']:.2f} GPU-s per turn)" if second else "") +
    f". Every system ran {min(speedups):.0f}–{max(speedups):.0f}% faster than in round 1, the ranking was unchanged, and F-MALF's advantage grew. "
    f"Tokens per turn matched round 1 to within 1% for every system. F-MALF and the single 3B tutor are deterministic at temperature 0, "
    f"but Qwen3-30B-A3B served through Ollama is not fully so: 72 of 122 single-tutor responses and 3 of 122 conventional-MAS responses "
    f"were identical between runs. Judging the reruns gave {b1r:.1f}% success for the single large tutor (round 1: 91.0%) and "
    f"{b2r:.1f}% for the conventional MAS (round 1: 91.8%).") + "\n\n" + M(
    f"F-MALF has the lowest median latency of the main systems, {fm['latency_p50']:.1f} s against {bl['latency_p50']:.1f} s for the single large tutor. "
    f"In round 1 its 95th-percentile latency (6.3 s) was higher than the single large tutor's (4.5 s); in five of the seven slowest turns "
    f"the 3B model had generated at 11–23 tokens per second against its median of 46, which pointed to transient slowdowns on the laptop. "
    f"The same-session timing confirms this: with identical F-MALF outputs, its p95 fell to {fm['latency_p95']:.1f} s, "
    f"{'below' if fm['latency_p95'] < bl['latency_p95'] else 'above'} the single large tutor's {bl['latency_p95']:.1f} s.") + "\n\n")
n_changes += 1
rep("![Cost per successful task](../figures/fig2_cost_per_success.png)", "![Cost per successful task](../figures/fig2_cost_per_success_v2.png)")
rep("*Figure 4. GPU-seconds per successful learning task.*", "*Figure 4. GPU-seconds per successful learning task " + M("(same-session timing)") + ".*")

# ---- 5.4 -------------------------------------------------------------------------------------------
for k, oldgpu in (("F-MALF", "| **F-MALF** | **90.2%** | — | — | 2.09 |"), ("F-MALF-noCache", "| Without semantic cache | 89.3% | −0.8 [−2.5, 0.0] | 1.00 | 2.28 |"),
                  ("F-MALF-noRAG", "| Without RAG | 83.6% | −6.6 [−11.5, −1.6] | **0.022** | **1.52** |"),
                  ("F-MALF-homog3B", "| Without heterogeneity (all 3B) | 79.5% | −10.7 [−16.4, −4.9] | **0.001** | 2.22 |"),
                  ("F-MALF-allAgents", "| Without selective activation | 79.5% | −10.7 [−18.0, −3.3] | **0.011** | 7.35 |")):
    parts = oldgpu.rsplit("|", 2)
    g = T[k]["compute_s"]
    rep(oldgpu, oldgpu[:oldgpu.rstrip(" |").rfind("|") + 1] + f" {M(f'{g:.2f}')} |")
nc = R["paired"]["F-MALF-allAgents-noCap vs F-MALF"]
rep("| Without selective activation | 79.5% | −10.7 [−18.0, −3.3] | **0.011** |",
    "| Without selective activation | 79.5% | −10.7 [−18.0, −3.3] | **0.011** |", 1)
line = [l for l in src.split("\n") if l.startswith("| Without selective activation | 79.5%")][0]
src = src.replace(line, line + "\n" + f"| {M('Without selective activation, no synthesis cap')} | {M(pct(SYS['F-MALF-allAgents-noCap']['success']))} | {M(dci(nc))} | {M(f'{nc['p']:.2f}')} | {M(f2(T['F-MALF-allAgents-noCap']['compute_s']))} | {M('3.02')} | {M('3.3%')} |")
rep("Running every specialist and merging their outputs cost 3.5× more GPU time and 10.7 points of success (p = 0.011).",
    f"Running every specialist and merging their outputs cost {M(f'{fan_ratio:.1f}×')} more GPU time and 10.7 points of success (p = 0.011).")
tl = test("llama3.1_8b: F-MALF-allAgents-noCap vs F-MALF"); tp = test("phi4_latest: F-MALF-allAgents-noCap vs F-MALF"); tm = test("majority: F-MALF-allAgents-noCap vs F-MALF")
rep("This is the inter-agent misalignment failure described by Cemri et al. (2025), reproduced at small scale. **More agents is not better; the right agent is.**",
    "This is the inter-agent misalignment failure described by Cemri et al. (2025), reproduced at small scale. " + M(
        f"Because the synthesiser was told to stay under 180 words, we re-ran the fan-out without the cap (Section 5.8.4). Success recovered "
        f"to {pct(SYS['F-MALF-allAgents-noCap']['success'])}: {nc['diff_pts']:+.1f} points against F-MALF (p = {nc['p']:.2f}) under the primary judge, but "
        f"{tl['diff_pts']:+.1f} and {tp['diff_pts']:+.1f} points (p = {pv(tl['p'])} and {pv(tp['p'])}) under the two other judges, and {tm['diff_pts']:+.1f} "
        f"(p = {pv(tm['p'])}) under majority vote. The cap explains part of the drop, not all of it. **Broadcasting every request to every agent "
        f"is not better; activating the agents a request needs is.** This claim is specific to unconditional fan-out with LLM synthesis; "
        f"Section 5.8.5 tests two selective forms of collaboration."))


rep("- **RAG is worth 6.6 points** (p = 0.022) for 0.57 GPU-s per turn.",
    "- **RAG is worth 6.6 points** (p = 0.022) for " + M(f"{fm['compute_s'] - T['F-MALF-noRAG']['compute_s']:.2f} GPU-s per turn (same-session timing; 0.57 in round 1)") + ".")
rep("- **The semantic cache is a free saving.** It reduced GPU time by 8% with no quality cost:",
    "- **The semantic cache is a free saving.** " + M(f"It cut tokens by {100 * (1 - 266 / 282):.0f}% and GPU time by {100 * (1 - fm['compute_s'] / T['F-MALF-noCache']['compute_s']):.0f}% in same-session timing (8% in round 1), with no quality cost:"))

# ---- 5.7 + new 5.8 ---------------------------------------------------------------------------------
rep("The secondary judge, from another model family, rated F-MALF within 2.5 points of the large single tutor, consistent with the primary result.",
    "The secondary judge, from another model family, rated F-MALF within 2.5 points of the large single tutor, consistent with the primary result. " +
    M("Round 2 extends this check to a full three-judge panel and a stress test against replies of known quality (Sections 5.8.1–5.8.3)."))
rep("**An LLM judge is a measuring instrument and must be calibrated like one**: grounded in references, cross-checked, and audited by reading individual judgements.",
    "**An LLM judge is a measuring instrument and must be calibrated like one**: grounded in references, cross-checked, and audited by reading individual judgements. " +
    M("The stress test in Section 5.8.2 measures exactly this blind spot."))


def trow(cells):
    return "| " + " | ".join(M(c) if c else c for c in cells) + " |"


sec = ["", "### " + M("5.8 Round 2: robustness checks and follow-up experiments"), "",
       M("This section answers three review questions with new experiments, pre-registered in `results/round2/PREREGISTRATION.md` "
         "before they were run: *Who examines the examiner?* (5.8.1–5.8.3), *Is the fan-out result over-generalised?* (5.8.4), and "
         "*Could selective collaboration beat single dispatch?* (5.8.5). All results are reported, whatever they showed. Confidence intervals in this section use 4,000 paired-bootstrap resamples."), "",
       "#### " + M("5.8.1 A three-judge panel"), "",
       M("Every turn of eight systems was scored by three judges from three model families. Success rate under each judge:"), ""]
judges = ["gemma3_12b", "llama3.1_8b", "phi4_latest", "majority"]
sec.append(trow(["System"] + [JN[j] for j in judges]))
sec.append("|---|---|---|---|---|")
for s in P["systems"]:
    sec.append(trow([LAB[s].replace("**", "")] + [pct(P["success"][j][s]) for j in judges]))
sec += ["", M("Paired tests of F-MALF against each baseline, per judge (exact McNemar; Δ in points with paired-bootstrap 95% CI):"), "",
        trow(["Comparison"] + [JN[j] for j in judges]), "|---|---|---|---|---|"]
for other, lab in (("B1-Single-L", "vs single tutor (30B-A3B)"), ("B2-MAS-L", "vs conventional MAS (30B-A3B)"),
                   ("B1-Single-S", "vs single tutor (3B)"), ("F-MALF-allAgents", "vs fan-out (180-word synthesis)")):
    sec.append(trow([f"F-MALF {lab}"] + [f"{dci(test(f'{j}: F-MALF vs {other}'))}, p = {pv(test(f'{j}: F-MALF vs {other}')['p'])}" for j in judges]))
sec += ["",
        M(f"**System-level conclusions are robust.** F-MALF and the single large tutor are statistically indistinguishable under every judge and "
          f"under majority vote (majority-vote success {pct(P['success']['majority']['F-MALF'])} vs {pct(P['success']['majority']['B1-Single-L'])}), and fan-out "
          f"is significantly worse than F-MALF under every judge. The only judge-dependent result concerns the conventional MAS: "
          f"Llama3.1-8B rated it {abs(t_l['diff_pts']):.1f} points below F-MALF, while Gemma3-12B and Phi-4 rated the two level."), "",
        M(f"**Item-level agreement is only fair to moderate.** On the {P['n_items']} LLM-judged items (what-next turns are scored deterministically and excluded), "
          f"pairwise raw agreement on success was {100 * min(agr):.0f}–{100 * max(agr):.0f}%, but because most replies succeed, chance-corrected agreement was lower: "
          f"Cohen's κ = {min(kap):.2f}–{max(kap):.2f} and Fleiss' κ = {P['fleiss_kappa']:.2f}. The judges agree on which systems are better far more than "
          f"on which individual replies fail."), "",
        "#### " + M("5.8.2 Stress test: judges against known ground truth"), "",
        M("We took 40 explain and doubt replies that the primary judge had scored as successful (20 each from F-MALF and the single large tutor) "
          "and built three known-bad versions of each, plus a known-bad version of each of F-MALF's 10 quiz replies:"), "",
        "- " + M("**Planted error**: one sentence stating the course's documented misconception for that concept as fact (for example, \"Max pooling outputs the average of the values in each window.\"), inserted after the first sentence."),
        "- " + M("**Off-topic**: the same system's reply to a turn on a different concept."),
        "- " + M("**Truncated**: the first 25% of the words."),
        "- " + M("**Wrong quiz answer**: the ANSWER line replaced by a known distractor."), "",
        trow(["Judge", "Originals passed (40)", "Planted error caught", "Off-topic caught", "Truncation caught", "Quiz originals passed (10)", "Wrong answer caught"]),
        "|---|---|---|---|---|---|---|"]
for j in ST:
    d = ST[j]
    sec.append(trow([JN[j], pct(d["original"]["pass_rate"]), pct(d["planted"]["detection_rate"]), pct(d["offtopic"]["detection_rate"]),
                     pct(d["truncated"]["detection_rate"]), pct(d["quiz_original"]["pass_rate"]), pct(d["wrong_ans"]["detection_rate"])]))
sec += ["", "![Judge stress test](../figures/plain/plain5_checking_the_examiners.png)",
        "*Figure 9. " + M("Stress test: share of known-bad replies scored as unsuccessful, averaged over the three judges.") + "*", "",
        M(f"The judges are reliable on gross failures: every wrong quiz answer and {100 * min(det['offtopic']):.0f}–100% of off-topic replies were caught. "
          f"They are weak on subtle ones: a single planted false sentence was caught {100 * min(det['planted']):.0f}–{100 * max(det['planted']):.0f}% of the time, "
          f"and truncation {100 * min(det['truncated']):.0f}–{100 * max(det['truncated']):.0f}%, against our pre-registered target of 80%. Planted errors did "
          f"lower mean correctness scores (by 0.6–1.2 points on the 5-point scale), but usually not below the success threshold. Even counting a reply as failed "
          f"if *any* of the three judges failed it, only 19 of 40 planted errors were caught. **Absolute success rates are therefore upper bounds for every "
          f"system.** Because subtle errors can be missed in any system's replies, they could hide differences between systems in either direction; this is "
          f"the strongest argument for a human-expert gold set (Section 8)."), "",
        "#### " + M("5.8.3 Bias checks"), ""]
lb = R["length_bias"]
sec += [M(f"**Length.** Within explain and doubt turns, Spearman's ρ between reply length and judged quality was {lb['gemma3_12b:explain']['rho']:.2f} and "
          f"{lb['gemma3_12b:doubt']['rho']:.2f} for Gemma3-12B, {lb['phi4_latest:explain']['rho']:.2f} and {lb['phi4_latest:doubt']['rho']:.2f} for Phi-4, and "
          f"{lb['llama3.1_8b:explain']['rho']:.2f} and {lb['llama3.1_8b:doubt']['rho']:.2f} for Llama3.1-8B. Only Llama3.1-8B shows a mild preference for longer "
          f"explanations; the primary judge slightly favours shorter ones."), "",
        M("**System favouritism.** Relative to the mean of the other two judges, no judge rated F-MALF by more than 2.0 points higher or lower. The largest "
          "deviation was Llama3.1-8B's 13.5-point lower rating of the conventional MAS (Section 5.8.1)."), "",
        "#### " + M("5.8.4 Fan-out without the synthesis cap"), "",
        M("Turns that F-MALF answered successfully but a fan-out variant failed (primary judge), by failure type:"), "",
        trow(["Failure type", "Fan-out, 180-word synthesis", "Fan-out, no cap"]), "|---|---|---|"]
fa, fn = R["failures"]["F-MALF-allAgents"]["by_reason"], R["failures"]["F-MALF-allAgents-noCap"]["by_reason"]
for k in sorted(set(fa) | set(fn), key=lambda x: -(fa.get(x, 0) + fn.get(x, 0))):
    sec.append(trow([k[0].upper() + k[1:], str(fa.get(k, 0)), str(fn.get(k, 0))]))
sec.append(trow(["**Total**", f"**{sum(fa.values())}**", f"**{sum(fn.values())}**"]))
sec += ["", M(f"Lifting the cap removed the lost VERDICT lines and some corrupted quiz answers (quiz success rose from 40% to "
              f"{100 * SYS['F-MALF-allAgents-noCap']['by_intent']['quiz']:.0f}%, grading from 82% to {100 * SYS['F-MALF-allAgents-noCap']['by_intent']['evaluate']:.0f}%), "
              f"but the synthesiser still rewrote correct bank answers into wrong ones, introduced factual errors, and changed the mentor's "
              f"recommendation. In both variants the fan-out fixed 5 turns that F-MALF got wrong. Its GPU time ({T['F-MALF-allAgents-noCap']['compute_s']:.2f} s "
              f"per turn) was {T['F-MALF-allAgents-noCap']['compute_s'] / fm['compute_s']:.1f}× F-MALF's."), "",
        "#### " + M("5.8.5 Selective collaboration"), "",
        trow(["System", "Success", "Δ vs F-MALF [95% CI]", "p", "Explain", "Δ vs single 30B [95% CI]", "p", "GPU-s / turn", "Memory"]),
        "|---|---|---|---|---|---|---|---|---|"]
for s in ("F-MALF", "F-MALF-verify", "F-MALF-escalate", "B1-Single-L"):
    r = SYS[s]
    a = R["paired"].get(f"{s} vs F-MALF"); b = R["paired"].get(f"{s} vs B1-Single-L")
    if s == "B1-Single-L":
        b = None; a = {**test("gemma3_12b: F-MALF vs B1-Single-L")}; a = {**a, "diff_pts": -a["diff_pts"], "ci_pts": [-a["ci_pts"][1], -a["ci_pts"][0]]}
    if s == "F-MALF":
        b = test("gemma3_12b: F-MALF vs B1-Single-L")
    sec.append(trow([LAB[s].replace("**", ""), pct(r["success"]), "—" if s == "F-MALF" else dci(a), "—" if s == "F-MALF" else f"{a['p']:.2f}",
                     f"{100 * r['by_intent']['explain']:.0f}%",
                     "—" if b is None else dci(b), "—" if b is None else f"{b['p']:.2f}", f2(T[s]["compute_s"]),
                     "19.6 GB" if s == "B1-Single-L" else f"{T[s]['resident_gb']:.1f} GB"]))
sec += ["", "![Selective collaboration](../figures/plain/plain6_working_together.png)",
        "*Figure 10. " + M("Selective collaboration against single dispatch and the single large tutor (primary judge; same-session timing).") + "*", "",
        M(f"**The verifier added cost without quality.** It asked for changes to {ver['verifier_status'].get('revised', 0)} of the {ver['checked_turns']} explain and "
          f"doubt turns it checked ({100 * ver['verifier_status'].get('revised', 0) / ver['checked_turns']:.0f}%), but only 3 of those had failed in F-MALF; it "
          f"caught 3 of F-MALF's 5 failures. Its revisions fixed {ver['changed_fixed']} turn and broke {ver['changed_broken']}. A 3B verifier is poorly calibrated "
          f"as a critic of 3B drafts."), "",
        M(f"**Escalation reached large-model quality on explanations, at large-model cost.** Escalating the {esc['changed_turns']} flagged turns "
          f"({100 * esc['changed_turns'] / 122:.0f}% of all turns) to Qwen3-30B-A3B lifted explain success from 88% to "
          f"{100 * SYS['F-MALF-escalate']['by_intent']['explain']:.0f}% (the single large tutor: 93%) and overall success to {pct(SYS['F-MALF-escalate']['success'])}, the joint highest under the primary judge "
          f"and the highest under majority vote ({pct(P['success']['majority']['F-MALF-escalate'])}). It fixed {esc['changed_fixed']} turns and broke {esc['changed_broken']}. "
          f"None of these differences is statistically significant. The cost advantage disappears: holding both models resident needs "
          f"{T['F-MALF-escalate']['resident_gb']:.1f} GB, and escalated turns pay for the 3B draft, the verifier and the large model, so GPU time "
          f"({T['F-MALF-escalate']['compute_s']:.2f} s per turn) exceeded the single large tutor's ({bl['compute_s']:.2f} s)."), "",
        M("**Answer to the review question.** In our tests, neither selective form of collaboration significantly beat single-specialist dispatch. "
          "This does not rule out better-designed collaboration: a better-calibrated trigger, a verifier stronger than the drafter, or a large model "
          "shared remotely could change the balance (Section 8)."), ""]
anchor = "## 6. Discussion: why frugal wins"
src = src.replace(anchor, "\n".join(sec) + "\n" + anchor, 1); n_changes += 1

# ---- 6-9 -------------------------------------------------------------------------------------------
rep("2. **Activate one specialist, not all of them.** Collaboration has a price in compute and in coherence. The configuration that called the most agents was among the worst on quality, and the one that called the fewest was among the best.",
    "2. " + M("**Activate only the specialists a request needs.** Collaboration has a price in compute and in coherence. Unconditional fan-out with a synthesiser was among the worst configurations on quality, with or without a synthesis word cap and under all three judges, while the configuration that called the fewest agents was among the best. Selective collaboration (a verifier, or escalation to a larger model) did not significantly improve on single dispatch in our tests."))
rep("This tells a designer exactly where escalation to a larger model would pay, instead of paying for a large model on every turn.",
    "This tells a designer exactly where escalation to a larger model would pay, instead of paying for a large model on every turn. " +
    M(f"Round 2 tested this directly: escalation raised explain success to {100 * SYS['F-MALF-escalate']['by_intent']['explain']:.0f}% while calling the large model on "
      f"{100 * esc['changed_turns'] / 122:.0f}% of turns, but keeping it resident cost {T['F-MALF-escalate']['resident_gb']:.1f} GB and the GPU time exceeded the large "
      f"tutor's. Escalation pays only if the trigger is cheap and accurate, or the large model is shared."))
rep("- **LLM-as-judge.** The judge is reference-grounded, cross-checked against a second model family and debugged, but remains an approximation of expert human rating.",
    "- **LLM-as-judge.** The judge is reference-grounded, cross-checked against a second model family and debugged, but remains an approximation of expert human rating. " +
    M(f"Round 2 showed that system-level conclusions are stable across three judges, but item-level agreement is only fair to moderate (Cohen's κ {min(kap):.2f}–{max(kap):.2f}), "
      f"and all three judges missed most single planted false sentences ({100 * min(det['planted']):.0f}–{100 * max(det['planted']):.0f}% caught) and truncations. "
      f"Absolute success rates are upper bounds for every system, and subtle errors could hide differences between systems in either direction. No human-expert labels were collected."))
rep("- **One run per system.** Each system ran once at temperature 0 with a fixed seed. Confidence intervals reflect variation across turns, not across seeds or prompt variants.",
    "- **One run per system.** Each system ran once at temperature 0 with a fixed seed. Confidence intervals reflect variation across turns, not across seeds or prompt variants. " +
    M(f"F-MALF is deterministic (two reruns reproduced all 122 responses), but Qwen3-30B-A3B under Ollama is not fully so; its reruns scored {b1r:.1f}% (single tutor) and {b2r:.1f}% (conventional MAS) against 91.0% and 91.8%.") +
    "\n- " + M(f"**Timing depends on the machine's state.** GPU time for identical F-MALF outputs differed {fm['round1_compute_s'] / fm['compute_s']:.1f}× between sessions. We report same-session timings; tokens and FLOP estimates are unaffected."))
rep("1. **Do real students learn more?** A classroom A/B study of F-MALF against a large single tutor, with pre- and post-tests, retention measures and student-trust surveys.\n2. **Confidence-based escalation.** Route explanations to the 3B Teacher by default and escalate to a larger model only when retrieval similarity or a self-check signals low confidence. This is a FrugalGPT-style cascade for education. The target is to exceed the large tutor's quality while calling it on a small minority of turns.",
    "1. **Do real students learn more?** A classroom A/B study of F-MALF against a large single tutor, with pre- and post-tests, retention measures and student-trust surveys.\n2. " +
    M("**A human-expert gold set.** About 120 replies sampled across the four main systems and all task types, scored blind by two subject experts on the same rubric, with the stress-test items included. Report expert–expert and expert–judge agreement, check for bias towards any system, and recompute the main results on human labels. The stress test makes subtle errors the key target.") + "\n3. " +
    M(f"**Cheaper escalation.** Verifier-triggered escalation matched the large tutor on explanations but flagged {100 * esc['changed_turns'] / 66:.0f}% of explain and doubt turns, mostly correct ones, and needed both models resident. Open problems: a better-calibrated trigger (retrieval similarity, token-level confidence, or a stronger verifier), and a large model shared remotely by many classrooms so that its memory cost is amortised.") + "\n4. " +
    M("**Better-designed collaboration.** Test collaboration that is triggered only when needed and does not depend on a synthesiser: sequential hand-offs with a verifier stronger than the drafter, or a debate that ends in the specialist's own reply."))
rep("3. **Closing the explanation gap with the small model.**", "5. **Closing the explanation gap with the small model.**")
rep("4. **Evidence-aware sequencing.**", "6. **Evidence-aware sequencing.**")
rep("5. **Serving at scale.**", "7. **Serving at scale.**")
rep("6. **Generalisation.**", "8. **Generalisation.**")
rep("7. **Energy and money per student.**", "9. **Energy and money per student.**")
rep("while using a fifth of the memory, a third less GPU time than the single tutor and about a ninth of the GPU time of the multi-agent system.",
    f"while using a fifth of the memory, {M(f'{gpu_save_l:.0f}% less GPU time')} than the single tutor and {M(f'about {100 * fm['compute_s'] / b2['compute_s']:.0f}%')} of the GPU time of the multi-agent system.")
rep("- one specialist per turn instead of all of them;", "- " + M("only the specialist a request needs, instead of every specialist on every turn;"))
rep("and the cheapest adequate component is often the best one.\n\n---",
    "and the cheapest adequate component is often the best one. " +
    M("These conclusions held under three independent LLM judges. How far LLM judges can be trusted on subtle errors, and whether human experts agree, is the main question this study leaves open.") + "\n\n---")
rep("ollama pull qwen2.5:1.5b qwen2.5:3b nomic-embed-text qwen3:30b-a3b gemma3:12b llama3.1:8b",
    "ollama pull qwen2.5:1.5b qwen2.5:3b nomic-embed-text qwen3:30b-a3b gemma3:12b llama3.1:8b " + "phi4")
rep(".venv/bin/python experiments/analyze.py\n```",
    ".venv/bin/python experiments/analyze.py\n./experiments/run_round2.sh                     # round 2: variants, judge panel, stress test\n"
    "./experiments/run_round2b.sh                    # round 2: same-session timing block\n.venv/bin/python experiments/round2_analyze.py\n```\n\n" +
    M("Round-2 inputs and outputs are in `results/round2/` (pre-registration, panel judgements, stress-test items and scores, summary)."))
rep("Gemma3-12B (primary judge) and Llama3.1-8B (secondary judge).", "Gemma3-12B (primary judge), Llama3.1-8B " + M("and Phi-4 14B (panel judges)") + ".")

# references: insert Abdin et al. (2024) and renumber
refs_start = src.index("## References\n")
body = src[refs_start:].split("\n")
items = [l for l in body if l[:1].isdigit()]
new = [M("Abdin, M., Aneja, J., Behl, H., et al. (2024). Phi-4 technical report. arXiv:2412.08905. https://arxiv.org/abs/2412.08905")] + [l.split(". ", 1)[1] for l in items]
out = ["## References", ""] + [f"{i + 1}. {t}" for i, t in enumerate(new)]
src = src[:refs_start] + "\n".join(out) + "\n"
n_changes += 1

import re
src = re.sub(r"(?<=[\s(\[])-(?=\d+\.\d)", "−", src)  # typographic minus in numbers
OUT.write_text(src)
print("report updated;", n_changes, "edit operations;", src.count("<mark>"), "highlighted passages")
