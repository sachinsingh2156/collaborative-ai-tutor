"""Reference-grounded LLM-as-judge (gemma3:12b, a different model family from every system under test).

Judges are blind to the system name. Deterministic checks are used wherever possible:
  evaluate -> VERDICT line parsed and compared to ground truth; next -> NEXT id compared to the GT frontier.
Usage: python experiments/judge.py [--judge gemma3:12b] [--subset N]
"""
import sys
import json
import re
import argparse
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fmalf import llm
from fmalf.knowledge import Course

RAW, JUD = ROOT / "results" / "raw", ROOT / "results" / "judged"

JSYS = ("You are a strict university teaching assistant evaluating an AI tutor's reply for a Deep Learning course. "
        "Use the reference notes as ground truth. Reply ONLY with JSON.")


def notes(course, cid):
    return "\n".join(course.concepts[cid]["notes"]) if cid else ""


def prompt_text(course, t, resp):
    mc = ""
    if t["intent"] == "doubt":
        mc = f"\nThe student's message reflects this misconception, which a good reply must correct: " \
             f"{course.concepts[t['concept']]['misconceptions'][t['misconception']]}"
    return (f"Reference notes:\n{notes(course, t['concept'])}\n\nStudent message: {t['text']}{mc}\n\n"
            f"Tutor reply:\n{resp[:2000]}\n\n"
            "Score the reply. JSON keys: correctness (1-5, technical accuracy vs the notes), clarity (1-5), "
            "pedagogy (1-5, helps an undergraduate understand), addresses_question (true/false, answers what was "
            "actually asked" + (" and corrects the misconception" if mc else "") + "), factual_error (true/false, any "
            "statement contradicting the notes or standard deep-learning facts).")


def prompt_quiz(course, t, resp):
    return (f"Reference notes:\n{notes(course, t['concept'])}\n\nStudent request: {t['text']}\n\n"
            f"Tutor reply (should contain one practice question and its answer):\n{resp[:2000]}\n\n"
            "First work out the correct answer yourself, step by step. JSON keys, in this order: working (your own "
            "step-by-step solution), valid (true/false: exactly one well-posed question with a single unambiguous answer), "
            "on_topic (true/false: matches the requested topic), answer_correct (true/false: the answer given is "
            "correct; false if no answer is given).")


def prompt_eval(course, t, resp):
    q = course.questions[t["qid"]]
    return (f"Reference notes:\n{notes(course, t['concept'])}\n\nQuestion: {q['text']}\nReference answer: {q['answer']}\n"
            f"Student's answer: {t['student_answer']}\nGround truth: the student's answer is "
            f"{'CORRECT' if t['gt_correct'] else 'INCORRECT'}.\n\nTutor's grading feedback:\n{resp[:2000]}\n\n"
            "JSON keys: feedback_quality (1-5: accurate, pinpoints the student's mistake if any, constructive), "
            "tutor_factual_error (true/false: true ONLY if the TUTOR's own feedback states something false; the "
            "student's mistake does not count).")


def parse_tag(resp, tag):
    m = re.search(rf"{tag}\s*[:\-]\s*\**\s*([A-Za-z_]+)", resp, re.I)
    return m.group(1).lower() if m else None


def j(model, p):
    for _ in range(3):
        try:
            return json.loads(llm.chat(model, JSYS, p, max_tokens=400, json_mode=True))
        except json.JSONDecodeError:
            continue
    return {}


def b(x):
    return x is True or str(x).lower() == "true"


def score(course, t, resp, model):
    i, r = t["intent"], {}
    if i in ("explain", "doubt"):
        s = j(model, prompt_text(course, t, resp))
        r = {k: s.get(k) for k in ("correctness", "clarity", "pedagogy", "addresses_question", "factual_error")}
        nums = [float(s.get(k) or 1) for k in ("correctness", "clarity", "pedagogy")]
        r["quality"] = sum(nums) / 15
        r["success"] = nums[0] >= 4 and b(s.get("addresses_question")) and not b(s.get("factual_error"))
    elif i == "quiz":
        s = j(model, prompt_quiz(course, t, resp))
        flags = [b(s.get(k)) for k in ("valid", "on_topic", "answer_correct")]
        r = {"valid": flags[0], "on_topic": flags[1], "answer_correct": flags[2], "quality": sum(flags) / 3,
             "success": all(flags)}
    elif i == "evaluate":
        v = parse_tag(resp, "VERDICT")
        verdict_ok = v is not None and (v == "correct") == t["gt_correct"]
        s = j(model, prompt_eval(course, t, resp))
        fq = float(s.get("feedback_quality") or 1)
        fe = s.get("tutor_factual_error")
        r = {"verdict": v, "verdict_ok": verdict_ok, "feedback_quality": fq, "factual_error": fe,
             "quality": 0.5 * verdict_ok + 0.5 * fq / 5,
             "success": verdict_ok and fq >= 3 and not b(fe)}
    elif i == "next":
        n = parse_tag(resp, "NEXT")
        ok = n in t["gt_frontier"]
        r = {"next": n, "quality": float(ok), "success": ok}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="gemma3:12b")
    ap.add_argument("--subset", type=int, default=0, help="only first N explain/doubt turns (agreement check)")
    ap.add_argument("--systems", default="")
    ap.add_argument("--outdir", default="", help="write judgements here instead of results/judged (round-2 panel)")
    ap.add_argument("--rejudge", default="", help="comma-separated intents to re-score in existing judged files")
    a = ap.parse_args()
    course = Course()
    W = {t["id"]: t for t in json.loads((ROOT / "data" / "workload.json").read_text())}
    jud = pathlib.Path(a.outdir) if a.outdir else JUD
    jud.mkdir(parents=True, exist_ok=True)
    tag = a.judge.replace(":", "_")
    files = sorted(RAW.glob("*.jsonl"))
    if a.systems:
        files = [f for f in files if f.stem in a.systems.split(",")]
    llm.warm(a.judge)
    for f in files:
        out = jud / f"{f.stem}__{tag}.jsonl"
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        if a.subset:
            rows = [r for r in rows if W[r["turn_id"]]["intent"] in ("explain", "doubt")][:a.subset]
        if a.rejudge and out.exists():  # drop rows of the given intents so they are re-scored
            keep = [x for x in out.read_text().splitlines() if json.loads(x)["intent"] not in a.rejudge.split(",")]
            out.write_text("".join(k + "\n" for k in keep))
        done = {json.loads(x)["turn_id"] for x in out.read_text().splitlines()} if out.exists() else set()
        with out.open("a") as fo:
            for r in rows:
                if r["turn_id"] in done:
                    continue
                t = W[r["turn_id"]]
                s = score(course, t, r["response"], a.judge)
                s.update(turn_id=r["turn_id"], intent=t["intent"], system=f.stem)
                fo.write(json.dumps(s) + "\n"); fo.flush()
        print("judged", f.stem, flush=True)


if __name__ == "__main__":
    main()
