"""Exp 4: personalisation with simulated students (ground-truth hidden mastery).

(a) Gap detection after a diagnostic: BKT mentor (no LLM) vs LLM mentors (qwen2.5:3b, qwen3:30b-a3b).
(b) Closed-loop tutoring: each policy picks what to teach for K steps; a simple learner model updates hidden
    mastery; we measure simulated post-test mastery. Policies: BKT, LLM-3B, LLM-30B, random, fixed syllabus.
Caveat: the learner model is synthetic. This tests the *decision quality* of mentors, not real learning.
"""
import sys
import json
import re
import random
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fmalf import llm, agents as A
from fmalf.knowledge import Course
from fmalf.bkt import BKT
from data.build_data import sample_student, answer_item, frontier

OUT = ROOT / "results" / "exp4_personalization.json"
N, STEPS, THR = 30, 5, 0.6
course = Course()
AUTO = [q for q in course.questions.values() if q["type"] in ("num", "mcq")]
QT = lambda q: (q["id"], q["concept"], q["type"], q["text"], q["answer"], q["distractors"])
LLM_MENTORS = {"LLM-3B": "qwen2.5:3b", "LLM-30B-A3B": "qwen3:30b-a3b"}


def ask_llm(model, hist, L):
    turn = {"history": hist, "text": "Based on my results so far, what should I study next?"}
    u = (A.ctx_history(course, turn) + "\n\nStudent: " + turn["text"] +
         "\nAfter the NEXT line, add a line 'WEAK: <comma-separated ids of all concepts the student has not yet mastered>'.")
    r = llm.chat(model, A.MENTOR, u, L, agent="mentor", max_tokens=150)
    nxt = re.search(r"NEXT\s*:\s*\**\s*([a-z_]+)", r, re.I)
    weak = re.search(r"WEAK\s*:\s*(.*)", r, re.I)
    nxt = nxt.group(1).lower() if nxt and nxt.group(1).lower() in course.concepts else None
    ws = {w.strip().strip("*").lower() for w in weak.group(1).split(",")} & set(course.order) if weak else set()
    return nxt, ws


def f1(pred, gold):
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0
    r = tp / len(gold) if gold else 0
    return 2 * p * r / (p + r) if p + r else 0.0


def teach(m, c):
    pre_ok = all(m[p] >= THR for p in course.concepts[c]["prereqs"])
    m[c] = m[c] + (0.5 if pre_ok else 0.1) * (1 - m[c])


def run():
    srng = random.Random(101)
    students = [sample_student(srng) for _ in range(N)]
    res = {"gap": {}, "loop": {}, "meta": {"N": N, "steps": STEPS, "threshold": THR}}
    # (a) gap detection
    for pol in ["BKT"] + list(LLM_MENTORS):
        f1s, hits, comp = [], [], []
        for i, s in enumerate(students):
            arng = random.Random(1000 + i)
            hist = [dict(zip(["qid", "concept", "answer", "correct"], (q["id"], q["concept"], *answer_item(s, QT(q), arng))))
                    for q in AUTO]
            gold_weak = {c for c, v in s["mastery"].items() if v < THR}
            fr = frontier(s["mastery"], THR)
            L = llm.Ledger()
            if pol == "BKT":
                b = BKT(course).observe(hist)
                nxt, weak = b.recommend(), set(b.weak())
            else:
                nxt, weak = ask_llm(LLM_MENTORS[pol], hist, L)
            f1s.append(f1(weak, gold_weak))
            hits.append(nxt in fr if fr else None)
            comp.append(L.summary()["compute_s"])
        h = [x for x in hits if x is not None]
        res["gap"][pol] = {"weak_f1": st.mean(f1s), "next_hit": sum(h) / len(h), "n_with_frontier": len(h),
                           "compute_s_per_diag": st.mean(comp)}
        print("gap", pol, res["gap"][pol], flush=True)
    # (b) closed loop
    for pol in ["BKT", "BKT-noTransit", "BKT-skip", "random", "syllabus"] + list(LLM_MENTORS):
        gains, mastered, comp, adv = [], [], [], []
        for i, s0 in enumerate(students):
            m = dict(s0["mastery"]); s = {"mastery": m, "misconceptions": list(s0["misconceptions"])}
            arng, prng = random.Random(1000 + i), random.Random(2000 + i)
            hist = [dict(zip(["qid", "concept", "answer", "correct"], (q["id"], q["concept"], *answer_item(s, QT(q), arng))))
                    for q in AUTO]
            pre = st.mean(m.values())
            L, taught, b0 = llm.Ledger(), [], BKT(course).observe(hist)
            for k in range(STEPS):
                if pol == "BKT":  # standard BKT with a learning-transition term
                    c = BKT(course, p_transit=0.1).observe(hist).recommend()
                elif pol == "BKT-noTransit":
                    c = BKT(course).observe(hist).recommend()
                elif pol == "BKT-skip":  # syllabus order, skipping concepts the diagnostic says are mastered
                    cand = [x for x in course.order if x not in taught and b0.p[x] < THR]
                    c = cand[0] if cand else course.order[k]
                elif pol == "random":
                    c = prng.choice(course.order)
                elif pol == "syllabus":
                    c = course.order[k % len(course.order)]
                else:
                    c, _ = ask_llm(LLM_MENTORS[pol], hist, L)
                    c = c or course.order[0]
                taught.append(c)
                teach(m, c)
                s["misconceptions"] = [x for x in s["misconceptions"] if x not in course.concepts[c]["misconceptions"]]
                for q in AUTO:  # short re-test on the taught concept, observed by the mentor
                    if q["concept"] == c:
                        a, ok = answer_item(s, QT(q), arng)
                        hist.append({"qid": q["id"], "concept": c, "answer": a, "correct": ok})
            gains.append(st.mean(m.values()) - pre)
            adv.append(s0["mastery"]["perceptron"] >= THR)  # foundations already mastered
            mastered.append(sum(v >= THR for v in m.values()) - sum(v >= THR for v in s0["mastery"].values()))
            comp.append(L.summary()["compute_s"])
        res["loop"][pol] = {"mastery_gain": st.mean(gains), "mastery_gain_sd": st.pstdev(gains),
                            "new_concepts_mastered": st.mean(mastered), "compute_s_per_student": st.mean(comp),
                            "gain_advanced": st.mean([g for g, a in zip(gains, adv) if a]),
                            "gain_novice": st.mean([g for g, a in zip(gains, adv) if not a]),
                            "n_advanced": sum(adv), "per_student_gain": gains}
        print("loop", pol, res["loop"][pol], flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    run()
