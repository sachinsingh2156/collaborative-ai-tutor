"""Round-2 versions of report Figures 2 and 4 (cost-quality and cost per success) using same-session timings."""
import json, pathlib, shutil, tempfile
import pandas as pd
import analyze as A

ROOT = pathlib.Path(__file__).resolve().parent.parent
T = pd.read_csv(ROOT / "results/summary_systems.csv")
S = json.loads((ROOT / "results/round2/summary_round2.json").read_text())["same_session"]
T["compute_s_per_turn"] = T.system.map(lambda s: S[s]["compute_s"])
T["cost_per_success_s"] = T.system.map(lambda s: S[s]["cost_per_success_s"])
tmp = pathlib.Path(tempfile.mkdtemp())
A.FIG = tmp
A.figures(T, pd.read_csv(ROOT / "results/summary_by_intent.csv", index_col=0))
shutil.copy(tmp / "fig1_cost_quality.png", ROOT / "figures/fig1_cost_quality_v2.png")
shutil.copy(tmp / "fig2_cost_per_success.png", ROOT / "figures/fig2_cost_per_success_v2.png")
print("wrote fig1_cost_quality_v2.png, fig2_cost_per_success_v2.png")
