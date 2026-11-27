"""Aggregate raw logs + judgements into summary tables and figures.

Writes `results/summary_*.csv`, `results/summary_extra.json`, and `figures/*.png`.
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
RNG = np.random.default_rng(0)

# validated reference palette (light mode) — role-based emphasis
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREY, AQUA = "#2a78d6", "#eb6834", "#a3a29c", "#1baf7a"
SYSTEMS = ["B1-Single-L", "B2-MAS-L", "B1-Single-S", "F-MALF", "F-MALF-noCache", "F-MALF-noRAG",
           "F-MALF-homog3B", "F-MALF-allAgents"]
LABEL = {"B1-Single-L": "Single tutor (30B-A3B)", "B2-MAS-L": "Conventional MAS (30B-A3B)",
         "B1-Single-S": "Single tutor (3B)", "F-MALF": "F-MALF (proposed)", "F-MALF-noCache": "F-MALF − cache",
         "F-MALF-noRAG": "F-MALF − RAG", "F-MALF-homog3B": "F-MALF − heterogeneity (all 3B)",
         "F-MALF-allAgents": "F-MALF − selective activation"}
COLOR = {s: (BLUE if s == "F-MALF" else ORANGE if s.startswith("B") else GREY) for s in SYSTEMS}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.titlecolor": INK, "axes.axisbelow": True})


def boot(x, f=np.mean, n=2000):
    x = np.asarray(x, float)
    s = [f(RNG.choice(x, len(x))) for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])


def load(judge="gemma3_12b"):
    rows = []
    for s in SYSTEMS:
        raw = RES / "raw" / f"{s}.jsonl"
        jf = RES / "judged" / f"{s}__{judge}.jsonl"
        if not raw.exists() or not jf.exists():
            continue
        R = {r["turn_id"]: r for r in map(json.loads, raw.read_text().splitlines())}
        for j in map(json.loads, jf.read_text().splitlines()):
            r = R[j["turn_id"]]
            rows.append({**{k: r.get(k) for k in ("system", "turn_id", "llm_calls", "embed_calls", "tok_in", "tok_out",
                                                  "compute_s", "gflops", "latency_s", "cache_hit", "route")},
                         "intent": j["intent"], "success": bool(j["success"]), "quality": j["quality"],
                         "factual_error": j.get("factual_error") in (True, "true", "True"),
                         "correctness": j.get("correctness")})
    return pd.DataFrame(rows)


def main():
    df = load()
    meta = json.loads((RES / "run_meta.json").read_text())
    systems = [s for s in SYSTEMS if s in set(df.system)]
    ref = df[df.system == "B1-Single-L"]
    ref_q, ref_c = ref.quality.mean(), ref.compute_s.mean()
    T = []
    for s in systems:
        d = df[df.system == s]
        succ = d.success.mean()
        lo, hi = boot(d.success)
        clo, chi = boot(d.compute_s)
        T.append({"system": s, "label": LABEL[s], "turns": len(d), "success_rate": succ, "success_ci": f"[{lo:.2f}, {hi:.2f}]",
                  "quality": d.quality.mean(), "factual_error_rate": d.factual_error.mean(),
                  "llm_calls_per_turn": d.llm_calls.mean(), "tokens_per_turn": (d.tok_in + d.tok_out).mean(),
                  "compute_s_per_turn": d.compute_s.mean(), "compute_ci": f"[{clo:.2f}, {chi:.2f}]",
                  "latency_p50": d.latency_s.median(), "latency_p95": d.latency_s.quantile(0.95),
                  "gflops_per_turn": d.gflops.mean(), "resident_gb": meta.get(s, {}).get("resident_bytes", 0) / 1e9,
                  "cache_hit_rate": d.cache_hit.fillna(False).astype(bool).mean(),
                  "cost_per_success_s": d.compute_s.sum() / max(1, d.success.sum()),
                  "efficiency_ratio": (d.quality.mean() / ref_q) / (d.compute_s.mean() / ref_c)})
    T = pd.DataFrame(T)
    T.to_csv(RES / "summary_systems.csv", index=False)
    by_intent = df.pivot_table(index="system", columns="intent", values="success", aggfunc="mean").reindex(systems)
    by_intent.to_csv(RES / "summary_by_intent.csv")
    q_intent = df.pivot_table(index="system", columns="intent", values="quality", aggfunc="mean").reindex(systems)
    q_intent.to_csv(RES / "summary_quality_by_intent.csv")

    # paired comparison F-MALF vs B1-Single-L on the same turns (McNemar-style counts)
    pair = {}
    for other in ("B1-Single-L", "B2-MAS-L", "B1-Single-S"):
        if other in systems and "F-MALF" in systems:
            a = df[df.system == "F-MALF"].set_index("turn_id").success
            b = df[df.system == other].set_index("turn_id").success.reindex(a.index)
            pair[other] = {"fmalf_only": int((a & ~b).sum()), "other_only": int((~a & b).sum()), "both": int((a & b).sum()),
                           "neither": int((~a & ~b).sum())}
    # cache analysis
    cache = {}
    if "F-MALF" in systems:
        f = df[df.system == "F-MALF"]
        hits = f[f.cache_hit == True]
        cache = {"hits": int(len(hits)), "hit_success": float(hits.success.mean()) if len(hits) else None,
                 "eligible": int(f.intent.isin(["explain", "doubt"]).sum())}
    # judge agreement (secondary judge subset)
    agree = {}
    sec = load("llama3.1_8b")
    if len(sec):
        m = sec.merge(df, on=["system", "turn_id"], suffixes=("_l", "_g"))
        agree = {"n": int(len(m)), "success_agreement": float((m.success_l == m.success_g).mean()),
                 "quality_spearman": float(m[["quality_l", "quality_g"]].corr(method="spearman").iloc[0, 1]),
                 "secondary_success_by_system": sec.groupby("system").success.mean().round(3).to_dict(),
                 "primary_success_same_items": m.groupby("system").success_g.mean().round(3).to_dict()}
    extra = {"pairwise_vs_fmalf": pair, "cache": cache, "judge_agreement": agree, "index_build_s": meta.get("index_build_s")}
    (RES / "summary_extra.json").write_text(json.dumps(extra, indent=1))
    pd.set_option("display.width", 250)
    print(T.drop(columns=["label"]).round(3).to_string())
    print(by_intent.round(2).to_string())
    print(json.dumps(extra, indent=1))
    figures(T, by_intent)


def figures(T, by_intent):
    T = T.set_index("system")
    # Fig 1: cost-quality frontier
    fig, ax = plt.subplots(figsize=(8, 5))
    for s, r in T.iterrows():
        ax.scatter(r.compute_s_per_turn, r.success_rate * 100, s=90, color=COLOR[s], edgecolor=SURF, linewidth=2, zorder=3)
        off = {"F-MALF-homog3B": (-8, 4, "right"), "F-MALF-allAgents": (8, 4, "left")}.get(s, (8, 4, "left"))
        ax.annotate(LABEL[s], (r.compute_s_per_turn, r.success_rate * 100), xytext=off[:2], textcoords="offset points",
                    fontsize=9, color=INK, ha=off[2])
    ax.set_xscale("log")
    ax.set_xlabel("GPU compute per student turn (seconds, log scale) — lower is cheaper")
    ax.set_ylabel("Successful learning tasks (%)")
    ax.set_title("Quality vs. compute: every system on the same 122 student turns", loc="left")
    ax.set_xlim(T.compute_s_per_turn.min() / 4, T.compute_s_per_turn.max() * 4)
    fig.tight_layout(); fig.savefig(FIG / "fig1_cost_quality.png", dpi=200); plt.close(fig)

    # Fig 2: compute per turn & cost per successful task
    order = T.sort_values("cost_per_success_s").index
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(order))
    ax.barh(y, T.loc[order, "cost_per_success_s"], color=[COLOR[s] for s in order], height=0.6)
    for i, s in enumerate(order):
        ax.text(T.loc[s, "cost_per_success_s"] * 1.02, i, f"{T.loc[s, 'cost_per_success_s']:.2f} s", va="center",
                fontsize=9, color=INK)
    ax.set_yticks(y, [LABEL[s] for s in order]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("GPU-seconds per successful learning task (lower is better)")
    ax.set_title("Cost per Successful Learning Task", loc="left")
    ax.set_xlim(0, T.cost_per_success_s.max() * 1.18)
    fig.tight_layout(); fig.savefig(FIG / "fig2_cost_per_success.png", dpi=200); plt.close(fig)

    # Fig 3: success by intent heatmap
    cols = [c for c in ["explain", "doubt", "quiz", "evaluate", "next"] if c in by_intent.columns]
    M = by_intent[cols]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    ax.imshow(M.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(cols)), [c.capitalize() for c in cols]); ax.set_yticks(range(len(M)), [LABEL[s] for s in M.index])
    ax.grid(False); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title("Task success rate by learning activity", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig3_success_by_intent.png", dpi=200); plt.close(fig)

    # Fig 4: collaboration overhead — LLM calls per turn vs quality
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for s, r in T.iterrows():
        ax.scatter(r.llm_calls_per_turn, r.quality * 100, s=90, color=COLOR[s], edgecolor=SURF, linewidth=2, zorder=3)
        dy = {"F-MALF": 4, "F-MALF-noCache": -11}.get(s, -3)
        ax.annotate(LABEL[s], (r.llm_calls_per_turn, r.quality * 100), xytext=(8, dy), textcoords="offset points", fontsize=9)
    ax.set_xlabel("LLM calls per student turn"); ax.set_ylabel("Mean judged quality (0–100)")
    ax.set_xlim(-0.2, T.llm_calls_per_turn.max() * 1.6)
    ax.set_title("More agents per turn did not buy more quality", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig4_collaboration_overhead.png", dpi=200); plt.close(fig)

    # Fig 5: memory footprint
    order = T.sort_values("resident_gb").index
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(range(len(order)), T.loc[order, "resident_gb"], color=[COLOR[s] for s in order], height=0.6)
    for i, s in enumerate(order):
        ax.text(T.loc[s, "resident_gb"] + 0.2, i, f"{T.loc[s, 'resident_gb']:.1f} GB", va="center", fontsize=9)
    ax.set_yticks(range(len(order)), [LABEL[s] for s in order]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Resident model memory (GB, as reported by Ollama)")
    ax.set_title("Memory needed to host the tutor", loc="left")
    ax.set_xlim(0, T.resident_gb.max() * 1.2)
    fig.tight_layout(); fig.savefig(FIG / "fig5_memory.png", dpi=200); plt.close(fig)


def fig_exp4():
    p = RES / "exp4_personalization.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    L = d["loop"]
    pols = sorted(L, key=lambda k: -L[k]["mastery_gain"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    col = lambda k: BLUE if k.startswith("BKT") else ORANGE if k.startswith("LLM") else GREY
    ax.barh(range(len(pols)), [L[k]["mastery_gain"] * 100 for k in pols], color=[col(k) for k in pols], height=0.6)
    for i, k in enumerate(pols):
        ax.text(L[k]["mastery_gain"] * 100 + 0.2, i, f"+{L[k]['mastery_gain'] * 100:.1f} pts", va="center", fontsize=9)
    names = {"BKT": "BKT mentor (no LLM)", "BKT-noTransit": "BKT mentor, no learning term", "BKT-skip": "Syllabus + BKT skip",
             "random": "Random topic", "syllabus": "Fixed prerequisite-ordered syllabus", "LLM-3B": "LLM mentor (3B)",
             "LLM-30B-A3B": "LLM mentor (30B-A3B)"}
    ax.set_yticks(range(len(pols)), [names.get(k, k) for k in pols]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean simulated mastery gain after 5 tutoring steps (percentage points)")
    ax.set_title("Sequencing policies on 30 simulated students", loc="left")
    ax.set_xlim(0, max(L[k]["mastery_gain"] for k in pols) * 118)
    fig.tight_layout(); fig.savefig(FIG / "fig6_personalization.png", dpi=200); plt.close(fig)
    print(json.dumps({k: {kk: v for kk, v in d["loop"][k].items() if kk != "per_student_gain"} for k in d["loop"]}, indent=1))
    print(json.dumps(d["gap"], indent=1))


def fig_exp5():
    p = RES / "exp5_scalability.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    rows = pd.DataFrame([{k: x for k, x in v.items() if k != "reps"} for k, v in d.items() if k != "resident"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for s, c, lab in [("B1-Single-L", ORANGE, "Single tutor (30B-A3B)"), ("F-MALF-noCache", BLUE, "F-MALF (cache off)")]:
        ks = sorted([k for k in d if k.startswith(s + "@")], key=lambda k: d[k]["concurrency"])
        x = [d[k]["concurrency"] for k in ks]
        for ax, m in ((axes[0], "throughput_tpm"), (axes[1], "p95_s")):
            med = [d[k][m] for k in ks]
            lo = [med[i] - min(r[m] for r in d[k]["reps"]) for i, k in enumerate(ks)]
            hi = [max(r[m] for r in d[k]["reps"]) - med[i] for i, k in enumerate(ks)]
            ax.errorbar(x, med, yerr=[lo, hi], color=c, lw=2, marker="o", ms=8, capsize=4, label=lab)
    for a in axes:
        a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); a.set_xlabel("Concurrent students")
        a.set_ylim(0, None)
    axes[0].set_ylabel("Turns served per minute"); axes[0].set_title("Throughput (median, min–max of 3 runs)", loc="left")
    axes[1].set_ylabel("p95 response latency (s)"); axes[1].set_title("Tail latency (median, min–max of 3 runs)", loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig7_scalability.png", dpi=200); plt.close(fig)
    print(rows.round(2).to_string())


if __name__ == "__main__":
    main()
    fig_exp4()
    fig_exp5()
