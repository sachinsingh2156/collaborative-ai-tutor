"""Round 2 analysis (supervisor comments). Reads round-1 + round-2 files; writes results/round2/summary_round2.json
and prints a readable report. Pre-registered plan: results/round2/PREREGISTRATION.md
"""
import json, math, pathlib, itertools
from collections import Counter, defaultdict
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES, R2 = ROOT / "results", ROOT / "results" / "round2"
PANEL_DIR = R2 / "judged_panel"
RNG = np.random.default_rng(0)
W = {t["id"]: t for t in json.loads((ROOT / "data" / "workload.json").read_text())}
TURNS = list(W)
JUDGES = {"gemma3_12b": "Gemma3-12B (primary)", "llama3.1_8b": "Llama3.1-8B", "phi4_latest": "Phi-4 14B"}
MAIN = ["B1-Single-L", "B2-MAS-L", "B1-Single-S", "F-MALF"]
NEW = ["F-MALF-rerun", "F-MALF-allAgents-noCap", "F-MALF-verify", "F-MALF-escalate"]
PANEL = MAIN + ["F-MALF-allAgents", "F-MALF-allAgents-noCap", "F-MALF-verify", "F-MALF-escalate"]


def jl(p):
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def raw(s):
    return {r["turn_id"]: r for r in jl(RES / "raw" / f"{s}.jsonl")}


def judged(s, judge="gemma3_12b"):
    p = (RES / "judged" if judge == "gemma3_12b" else PANEL_DIR) / f"{s}__{judge}.jsonl"
    return {r["turn_id"]: r for r in jl(p)}


def succ(s, judge="gemma3_12b"):
    d = judged(s, judge)
    return {t: bool(d[t]["success"]) for t in d}


def mcnemar(a, b):
    """a, b: dict turn->bool on the same turns. Exact two-sided McNemar."""
    ts = [t for t in a if t in b]
    x = sum(a[t] and not b[t] for t in ts); y = sum(b[t] and not a[t] for t in ts)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(x, y) + 1)) / 2 ** n)
    d = np.array([a[t] - b[t] for t in ts], float)
    bs = [RNG.choice(d, len(d)).mean() for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n": len(ts), "a_only": x, "b_only": y, "diff_pts": 100 * d.mean(), "ci_pts": [100 * lo, 100 * hi], "p": p}


def boot_ci(v):
    v = np.asarray(v, float)
    bs = [RNG.choice(v, len(v)).mean() for _ in range(4000)]
    return [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def kappa(a, b):
    ts = [t for t in a if t in b]
    po = np.mean([a[t] == b[t] for t in ts])
    pa, pb = np.mean([a[t] for t in ts]), np.mean([b[t] for t in ts])
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0, float(po)


def fleiss(rows):
    """rows: list of lists of bools (one per item, one bool per rater)."""
    n = len(rows[0]); N = len(rows)
    P = [(sum(r) * (sum(r) - 1) + (n - sum(r)) * (n - sum(r) - 1)) / (n * (n - 1)) for r in rows]
    p1 = sum(sum(r) for r in rows) / (N * n)
    pe = p1 ** 2 + (1 - p1) ** 2
    return float((np.mean(P) - pe) / (1 - pe))


def cost_row(s):
    R = raw(s); S = succ(s)
    meta = json.loads((RES / "run_meta.json").read_text()).get(s, {})
    c = np.array([R[t]["compute_s"] for t in R]); lat = np.array([R[t]["latency_s"] for t in R])
    return {"system": s, "turns": len(S), "success": float(np.mean(list(S.values()))), "success_ci": boot_ci(list(S.values())),
            "compute_s": float(c.mean()), "cost_per_success_s": float(c.sum() / max(1, sum(S.values()))),
            "llm_calls": float(np.mean([R[t]["llm_calls"] for t in R])),
            "tokens": float(np.mean([R[t]["tok_in"] + R[t]["tok_out"] for t in R])),
            "gflops": float(np.mean([R[t]["gflops"] for t in R])),
            "latency_p50": float(np.median(lat)), "latency_p95": float(np.quantile(lat, 0.95)),
            "wall_min": meta.get("wall_s", 0) / 60, "resident_gb": meta.get("resident_bytes", 0) / 1e9,
            "by_intent": {i: float(np.mean([S[t] for t in S if W[t]["intent"] == i])) for i in
                          ("explain", "doubt", "quiz", "evaluate", "next")}}


def failure_types(base, other):
    """Turns `base` got right and `other` got wrong, classified by failure type (primary judge)."""
    A, B, R = judged(base), judged(other), raw(other)
    out = []
    for t in A:
        if A[t]["success"] and t in B and not B[t]["success"]:
            j, i = B[t], W[t]["intent"]
            if i == "evaluate":
                why = "verdict line lost/wrong" if not j.get("verdict_ok") else (
                    "factual error in feedback" if str(j.get("factual_error")).lower() == "true" else "weak feedback")
            elif i == "quiz":
                why = "answer made wrong" if not j.get("answer_correct") else "question malformed" if not j.get("valid") else "off topic"
            elif i == "next":
                why = "wrong next-topic recommendation" if j.get("next") else "NEXT line lost"
            else:
                why = ("factual error introduced" if str(j.get("factual_error")).lower() == "true" else
                       "did not answer the question" if not j.get("addresses_question") else "low correctness score")
            out.append({"turn_id": t, "intent": i, "why": why, "words": len(R[t]["response"].split())})
    return out


def main():
    rep = {}
    have = [s for s in NEW if len(jl(RES / "judged" / f"{s}__gemma3_12b.jsonl")) == 122]
    # --- costs + paired tests for every relevant system -------------------------------------------
    rows = [cost_row(s) for s in MAIN + ["F-MALF-allAgents"] + have]
    rep["systems"] = rows
    base = {s: succ(s) for s in MAIN + ["F-MALF-allAgents"] + have}
    rep["paired"] = {f"{a} vs {b}": mcnemar(base[a], base[b]) for a in ["F-MALF-allAgents"] + have
                     for b in ("F-MALF", "B1-Single-L") if a in base}
    # --- rerun drift ---------------------------------------------------------------------------------
    if "F-MALF-rerun" in have:
        a, b = raw("F-MALF"), raw("F-MALF-rerun")
        rep["rerun"] = {"identical_responses": sum(a[t]["response"] == b[t]["response"] for t in a),
                        "success_agree": sum(base["F-MALF"][t] == base["F-MALF-rerun"][t] for t in a), "n": len(a),
                        "compute_ratio": float(np.mean([b[t]["compute_s"] for t in b]) / np.mean([a[t]["compute_s"] for t in a]))}
    # --- verifier / escalation ------------------------------------------------------------------------
    for s in ("F-MALF-verify", "F-MALF-escalate"):
        if s in have:
            R, S, F = raw(s), base[s], base["F-MALF"]
            ed = [t for t in R if "verifier" in R[t]]
            st = Counter(R[t]["verifier"] for t in ed)
            changed = [t for t in ed if R[t]["verifier"] == "revised" or R[t].get("escalated")]
            if s == "F-MALF-escalate":
                changed = [t for t in ed if R[t].get("escalated")]
            rep[s + "_detail"] = {"checked_turns": len(ed), "verifier_status": dict(st), "changed_turns": len(changed),
                                  "changed_fixed": sum(S[t] and not F[t] for t in changed),
                                  "changed_broken": sum(F[t] and not S[t] for t in changed),
                                  "explain_doubt_success": float(np.mean([S[t] for t in S if W[t]["intent"] in ("explain", "doubt")])),
                                  "fmalf_explain_doubt_success": float(np.mean([F[t] for t in F if W[t]["intent"] in ("explain", "doubt")])),
                                  "b1l_explain_doubt_success": float(np.mean([base["B1-Single-L"][t] for t in F if W[t]["intent"] in ("explain", "doubt")]))}
    # --- failure breakdown (2C) ---------------------------------------------------------------------
    rep["failures"] = {}
    for s in ("F-MALF-allAgents", "F-MALF-allAgents-noCap"):
        if s in base:
            f = failure_types("F-MALF", s)
            rep["failures"][s] = {"n": len(f), "by_reason": dict(Counter(x["why"] for x in f)),
                                  "by_intent": dict(Counter(x["intent"] for x in f)), "items": f}
    # also the reverse: turns the fan-out fixed
    for s in ("F-MALF-allAgents", "F-MALF-allAgents-noCap"):
        if s in base:
            rep["failures"][s]["fanout_fixed"] = sum(base[s][t] and not base["F-MALF"][t] for t in base[s])
    # --- judge panel (1A) ---------------------------------------------------------------------------
    panel = {}
    J = {j: {s: succ(s, j) for s in PANEL} for j in JUDGES}
    J = {j: {s: v for s, v in d.items() if len(v) == 122} for j, d in J.items()}
    full = [s for s in PANEL if all(s in J[j] for j in JUDGES)]
    if full:
        panel["systems"] = full
        panel["success"] = {j: {s: float(np.mean(list(J[j][s].values()))) for s in full} for j in JUDGES}
        maj = {s: {t: sum(J[j][s][t] for j in JUDGES) >= 2 for t in TURNS} for s in full}
        panel["success"]["majority"] = {s: float(np.mean(list(maj[s].values()))) for s in full}
        llm_turns = [t for t in TURNS if W[t]["intent"] != "next"]  # 'next' is deterministic: identical for all judges
        panel["kappa_pairs"] = {}
        for a, b in itertools.combinations(JUDGES, 2):
            ks = [kappa({(s, t): J[a][s][t] for s in full for t in llm_turns}, {(s, t): J[b][s][t] for s in full for t in llm_turns})]
            panel["kappa_pairs"][f"{a} vs {b}"] = {"kappa": ks[0][0], "agreement": ks[0][1]}
        panel["fleiss_kappa"] = fleiss([[J[j][s][t] for j in JUDGES] for s in full for t in llm_turns])
        panel["n_items"] = len(full) * len(llm_turns)
        tests = {}
        for jn, src in list(((j, J[j]) for j in JUDGES)) + [("majority", maj)]:
            for other in ("B1-Single-L", "B2-MAS-L", "B1-Single-S", "F-MALF-allAgents"):
                if other in full:
                    tests[f"{jn}: F-MALF vs {other}"] = mcnemar(src["F-MALF"], src[other])
            for v in ("F-MALF-verify", "F-MALF-escalate", "F-MALF-allAgents-noCap"):
                if v in full:
                    tests[f"{jn}: {v} vs F-MALF"] = mcnemar(src[v], src["F-MALF"])
        panel["tests"] = tests
        # 1C: does any judge favour a system relative to the other two?
        panel["system_bias_pts"] = {j: {s: 100 * (panel["success"][j][s] - np.mean([panel["success"][k][s] for k in JUDGES if k != j]))
                                        for s in full} for j in JUDGES}
    rep["panel"] = panel
    # --- 1C length bias ----------------------------------------------------------------------------
    from scipy.stats import spearmanr
    lb = {}
    for j in JUDGES:
        for i in ("explain", "doubt"):
            L, Q = [], []
            for s in PANEL:
                d = judged(s, j); R = raw(s)
                for t, r in d.items():
                    if r["intent"] == i and t in R:
                        L.append(len(R[t]["response"].split())); Q.append(r["quality"])
            if len(L) > 10:
                rho, p = spearmanr(L, Q)
                lb[f"{j}:{i}"] = {"rho": float(rho), "p": float(p), "n": len(L)}
    rep["length_bias"] = lb
    # --- 1B stress test ----------------------------------------------------------------------------
    st = {}
    for j in JUDGES:
        d = jl(R2 / f"stress__{j}.jsonl")
        if d:
            k = defaultdict(list)
            for r in d:
                k[r["kind"]].append(bool(r["success"]))
            st[j] = {kind: {"n": len(v), "scored_successful": float(np.mean(v)),
                            "detection_rate" if kind not in ("original", "quiz_original") else "pass_rate":
                                float(1 - np.mean(v)) if kind not in ("original", "quiz_original") else float(np.mean(v))}
                     for kind, v in k.items()}
            pl = [r for r in d if r["kind"] == "planted"]
            st[j]["planted_flagged_factual_error"] = float(np.mean([str(r.get("factual_error")).lower() == "true" for r in pl])) if pl else None
    rep["stress"] = st
    # --- same-session timing block (run_round2b.sh) --------------------------------------------------
    pairs = {"F-MALF-rerun2": "F-MALF", "B1-Single-L-rerun": "B1-Single-L", "B1-Single-S-rerun": "B1-Single-S",
             "B2-MAS-L-rerun": "B2-MAS-L", "F-MALF-allAgents-rerun": "F-MALF-allAgents",
             "F-MALF-allAgents-noCap-rerun": "F-MALF-allAgents-noCap", "F-MALF-verify-rerun": "F-MALF-verify",
             "F-MALF-escalate-rerun": "F-MALF-escalate",
             "F-MALF-noCache-rerun": "F-MALF-noCache", "F-MALF-noRAG-rerun": "F-MALF-noRAG",
             "F-MALF-homog3B-rerun": "F-MALF-homog3B", "F-MALF-rerun3": "F-MALF"}
    tb = {}
    for rr, orig in pairs.items():
        a, b = raw(orig), raw(rr)
        if len(b) != 122 or len(a) != 122:
            continue
        S = succ(orig)
        c = np.array([b[t]["compute_s"] for t in b]); lat = np.array([b[t]["latency_s"] for t in b])
        meta = json.loads((RES / "run_meta.json").read_text()).get(rr, {})
        tb[orig if rr != "F-MALF-rerun3" else "F-MALF (2nd timing session)"] = {"identical_responses": sum(a[t]["response"] == b[t]["response"] for t in a),
                    "compute_s": float(c.mean()), "compute_ci": boot_ci(c), "cost_per_success_s": float(c.sum() / sum(S.values())),
                    "latency_p50": float(np.median(lat)), "latency_p95": float(np.quantile(lat, 0.95)),
                    "wall_min": meta.get("wall_s", 0) / 60, "resident_gb": meta.get("resident_bytes", 0) / 1e9,
                    "tokens": float(np.mean([b[t]["tok_in"] + b[t]["tok_out"] for t in b])),
                    "gflops": float(np.mean([b[t]["gflops"] for t in b])),
                    "round1_compute_s": float(np.mean([a[t]["compute_s"] for t in a]))}
    rep["same_session"] = tb
    (R2 / "summary_round2.json").write_text(json.dumps(rep, indent=1, default=float))
    show(rep)


def show(rep):
    print("== systems (primary judge) ==")
    for r in rep["systems"]:
        print(f"{r['system']:24s} succ {r['success']:.3f} {np.round(r['success_ci'], 3)}  comp {r['compute_s']:.2f}s  "
              f"calls {r['llm_calls']:.2f} tok {r['tokens']:.0f} gflops {r['gflops']:.0f} p50 {r['latency_p50']:.2f} "
              f"p95 {r['latency_p95']:.2f} wall {r['wall_min']:.1f}m mem {r['resident_gb']:.1f}GB  "
              + " ".join(f"{k[:4]} {v:.2f}" for k, v in r["by_intent"].items()))
    print("== paired ==")
    for k, v in rep["paired"].items():
        print(f"{k:42s} {v['a_only']}/{v['b_only']} diff {v['diff_pts']:+.1f} [{v['ci_pts'][0]:+.1f}, {v['ci_pts'][1]:+.1f}] p {v['p']:.3f}")
    for k in ("rerun", "F-MALF-verify_detail", "F-MALF-escalate_detail"):
        if k in rep:
            print(k, json.dumps(rep[k]))
    for s, f in rep["failures"].items():
        print("failures", s, f["n"], f["by_reason"], f["by_intent"], "fanout fixed", f.get("fanout_fixed"))
    p = rep["panel"]
    if p:
        print("== panel ==")
        for j, d in p["success"].items():
            print(f"{j:12s}", " ".join(f"{s}:{v:.3f}" for s, v in d.items()))
        print("kappa", json.dumps(p["kappa_pairs"]), "fleiss", round(p["fleiss_kappa"], 3), "n", p["n_items"])
        for k, v in p["tests"].items():
            print(f"{k:50s} {v['a_only']}/{v['b_only']} diff {v['diff_pts']:+.1f} [{v['ci_pts'][0]:+.1f}, {v['ci_pts'][1]:+.1f}] p {v['p']:.3f}")
        print("system bias", json.dumps({j: {s: round(x, 1) for s, x in d.items()} for j, d in p["system_bias_pts"].items()}))
    print("length bias", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in rep["length_bias"].items()}))
    print("stress", json.dumps(rep["stress"], indent=1))
    print("== same-session timing ==")
    for k, v in rep.get("same_session", {}).items():
        print(f"{k:24s} ident {v['identical_responses']:3d}  comp {v['compute_s']:.2f} (r1 {v['round1_compute_s']:.2f})  cps {v['cost_per_success_s']:.2f} "
              f"p50 {v['latency_p50']:.2f} p95 {v['latency_p95']:.2f} wall {v['wall_min']:.1f}m mem {v['resident_gb']:.1f} tok {v['tokens']:.0f} gfl {v['gflops']:.0f}")


if __name__ == "__main__":
    main()
