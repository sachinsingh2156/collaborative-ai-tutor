"""Judge timing-block reruns with the primary judge. Turns whose response is identical to the judged original
reuse the original judgement (the judge is deterministic at temperature 0); only changed responses are re-scored."""
import sys, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from fmalf import llm
from fmalf.knowledge import Course
import judge as J

PAIRS = {"B1-Single-L-rerun": "B1-Single-L", "B2-MAS-L-rerun": "B2-MAS-L", "B1-Single-S-rerun": "B1-Single-S",
         "F-MALF-allAgents-rerun": "F-MALF-allAgents", "F-MALF-allAgents-noCap-rerun": "F-MALF-allAgents-noCap"}
course = Course()
W = {t["id"]: t for t in json.loads((ROOT / "data/workload.json").read_text())}
llm.warm("gemma3:12b")
for rr, orig in PAIRS.items():
    A = {r["turn_id"]: r for r in map(json.loads, (ROOT / f"results/raw/{orig}.jsonl").read_text().splitlines())}
    B = [json.loads(x) for x in (ROOT / f"results/raw/{rr}.jsonl").read_text().splitlines()]
    JO = {r["turn_id"]: r for r in map(json.loads, (ROOT / f"results/judged/{orig}__gemma3_12b.jsonl").read_text().splitlines())}
    out = ROOT / f"results/judged/{rr}__gemma3_12b.jsonl"
    done = {json.loads(x)["turn_id"] for x in out.read_text().splitlines()} if out.exists() else set()
    with out.open("a") as fo:
        for r in B:
            t = r["turn_id"]
            if t in done:
                continue
            if r["response"] == A[t]["response"]:
                s = dict(JO[t]); s["reused"] = True
            else:
                s = J.score(course, W[t], r["response"], "gemma3:12b"); s["reused"] = False
            s.update(turn_id=t, intent=W[t]["intent"], system=rr)
            fo.write(json.dumps(s) + "\n"); fo.flush()
    print("judged", rr, flush=True)
