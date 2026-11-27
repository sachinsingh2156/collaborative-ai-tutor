"""Exp 5: concurrent students. Throughput and tail latency vs. number of simultaneous students.

Systems: B1-Single-L (large single tutor) vs F-MALF-noCache (cache disabled so repeated queries get no free wins).
"""
import sys
import json
import time
import pathlib
import statistics as st
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fmalf import llm
from fmalf.systems import Shared, SingleTutor, FMALF, LARGE

W = json.loads((ROOT / "data" / "workload.json").read_text())
REPS = 3
TURNS = [t for t in W if t["intent"] in ("explain", "doubt", "evaluate") and not t.get("paraphrase_of")][:32]


def p95(x):
    x = sorted(x)
    return x[min(len(x) - 1, int(round(0.95 * (len(x) - 1))))]


def main():
    S = Shared()
    systems = {"B1-Single-L": lambda: SingleTutor(S, LARGE, "B1-Single-L"),
               "F-MALF-noCache": lambda: FMALF(S, "F-MALF-noCache", cache=False)}
    res = {}
    for name, mk in systems.items():
        for m in mk().models:
            llm.warm(m)
        for conc in (1, 2, 4, 8):
            reps = []
            for rep in range(REPS):  # repeat and take the median to damp one-off stalls (model reloads)
                sysm = mk()
                t0 = time.perf_counter()
                with ThreadPoolExecutor(conc) as ex:
                    outs = list(ex.map(sysm.serve, TURNS))
                wall = time.perf_counter() - t0
                lat = [o["latency_s"] for o in outs]
                reps.append({"wall_s": wall, "throughput_tpm": 60 * len(TURNS) / wall, "p50_s": st.median(lat),
                             "p95_s": p95(lat)})
            res[f"{name}@{conc}"] = {"system": name, "concurrency": conc, "turns": len(TURNS), "reps": reps,
                                     **{k: st.median(r[k] for r in reps) for k in reps[0]}}
            print({k: v for k, v in res[f"{name}@{conc}"].items() if k != "reps"}, flush=True)
    res["resident"] = llm.resident_models()
    (ROOT / "results" / "exp5_scalability.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
