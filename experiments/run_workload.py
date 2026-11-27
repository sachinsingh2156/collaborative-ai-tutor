"""Exp 1-3: serve the full 122-turn workload with every system; log per-turn cost and responses.

Usage: python experiments/run_workload.py [--systems A,B] [--limit N]
"""
import sys
import json
import argparse
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fmalf import llm
from fmalf.systems import Shared, build_all

RAW = ROOT / "results" / "raw"
ORDER = ["F-MALF", "F-MALF-noCache", "F-MALF-noRAG", "F-MALF-homog3B", "F-MALF-allAgents",
         "B1-Single-S", "B1-Single-L", "B2-MAS-L"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=",".join(ORDER))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    W = json.loads((ROOT / "data" / "workload.json").read_text())
    if a.limit:
        W = W[:a.limit]
    shared = Shared()
    systems = build_all(shared)
    meta = {"index_build_s": shared.index_build_s}
    for name in a.systems.split(","):
        out = RAW / f"{name}.jsonl"
        if out.exists() and len(out.read_text().splitlines()) == len(W):
            print(f"skip {name} (complete)"); continue
        s = systems[name]
        for m in s.models:
            llm.warm(m)
        t0 = time.perf_counter()
        with out.open("w") as f:
            for i, t in enumerate(W):
                r = s.serve(t)
                f.write(json.dumps(r) + "\n"); f.flush()
                if i % 20 == 0:
                    print(f"{name} {i}/{len(W)} {r['compute_s']:.1f}s", flush=True)
        res = llm.resident_models()
        meta[name] = {"wall_s": time.perf_counter() - t0,
                      "resident_bytes": sum(v for k, v in res.items() if k.split(":latest")[0] in
                                            [m.split(":latest")[0] for m in s.models]),
                      "models": s.models}
        print(name, meta[name], flush=True)
        mp = ROOT / "results" / "run_meta.json"
        old = json.loads(mp.read_text()) if mp.exists() else {}
        old.update(meta); mp.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
