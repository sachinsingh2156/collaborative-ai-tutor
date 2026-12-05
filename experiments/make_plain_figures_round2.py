"""Round-2 plain-language figures (figures/plain/*_v2.png and new plain5/plain6).

Costs use the same-session timing block (results/round2/summary_round2.json, "same_session");
success rates use the primary judge, as in round 1. Round-1 figures are left untouched.
"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_plain_figures as P  # noqa: E402  (re-draws round-1 figures too; harmless)
plt, hbars, OUT = P.plt, P.hbars, P.OUT
BLUE, ORANGE, GREY, INK = P.BLUE, P.ORANGE, P.GREY, P.INK
R = json.loads((pathlib.Path(__file__).resolve().parent.parent / "results/round2/summary_round2.json").read_text())
T = R["same_session"]
SUC = {r["system"]: 100 * r["success"] for r in R["systems"]}

# 2 (v2): same quality, far less machine -- same-session compute
labels = ["One big AI", "Team of big AIs", "Our small team"]
cols = [ORANGE, ORANGE, BLUE]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={"wspace": 0.15})
hbars(axs[0], labels, [SUC["B1-Single-L"], SUC["B2-MAS-L"], SUC["F-MALF"]], cols, lambda v: f"{v:.0f}%", "Tasks handled well", 115)
hbars(axs[1], labels, [19.6, 19.6, 4.1], cols, lambda v: f"{v:.1f} GB", "Computer memory needed", 25)
c = [T["B1-Single-L"]["compute_s"], T["B2-MAS-L"]["compute_s"], T["F-MALF"]["compute_s"]]
hbars(axs[2], labels, c, cols, lambda v: f"{v:.1f} sec", "Computer time per question", max(c) * 1.3)
for a in axs[1:]:
    a.set_yticklabels([])
fig.suptitle("Same quality, far less machine", x=0.01, y=0.97, ha="left", fontsize=15, weight="bold", color=INK)
fig.subplots_adjust(left=0.12, right=0.98, top=0.76, bottom=0.04)
fig.savefig(OUT / "plain2_same_quality_less_machine_v2.png", dpi=200); plt.close(fig)

# 3 (v2): asking every helper didn't pay off -- adds the no-word-limit variant
labels = ["One helper per question", "Every helper, merged in\nunder 180 words", "Every helper, merged\nwith no word limit"]
cols = [BLUE, GREY, GREY]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"wspace": 0.12})
hbars(axs[0], labels, [SUC["F-MALF"], SUC["F-MALF-allAgents"], SUC["F-MALF-allAgents-noCap"]], cols,
      lambda v: f"{v:.0f}%", "Tasks handled well", 115)
c = [T["F-MALF"]["compute_s"], T["F-MALF-allAgents"]["compute_s"], T["F-MALF-allAgents-noCap"]["compute_s"]]
hbars(axs[1], labels, c, cols, lambda v: f"{v:.1f} sec", "Computer time per question", max(c) * 1.3)
axs[1].set_yticklabels([])
fig.suptitle("Asking every helper didn't pay off", x=0.01, y=0.97, ha="left", fontsize=15, weight="bold", color=INK)
fig.subplots_adjust(left=0.25, right=0.98, top=0.76, bottom=0.05)
fig.savefig(OUT / "plain3_every_helper_v2.png", dpi=200); plt.close(fig)

# 5: checking the examiners -- stress test, mean detection over the three judges
st = R["stress"]
J = list(st)
kinds = [("wrong_ans", "Quiz with a wrong answer"), ("offtopic", "Reply about a different topic"),
         ("planted", "One false sentence slipped in"), ("truncated", "Reply cut to a quarter")]
vals = [100 * sum(st[j][k]["detection_rate"] for j in J) / len(J) for k, _ in kinds]
fig, ax = plt.subplots(figsize=(10, 3.6))
hbars(ax, [l for _, l in kinds], vals, [BLUE, BLUE, ORANGE, ORANGE], lambda v: f"{v:.0f}%", "", 118)
ax.set_title("")
fig.suptitle("How often the AI examiners caught a planted problem (average of 3 examiners)", x=0.01, ha="left",
             fontsize=14, weight="bold", color=INK, y=0.96)
fig.subplots_adjust(left=0.27, right=0.98, top=0.82, bottom=0.04)
fig.savefig(OUT / "plain5_checking_the_examiners.png", dpi=200); plt.close(fig)

# 6: can helpers work together better?
labels = ["Our small team", "+ a checker reviews\nexplanations", "+ hard explanations go\nto the big AI", "One big AI"]
sy = ["F-MALF", "F-MALF-verify", "F-MALF-escalate", "B1-Single-L"]
cols = [BLUE, GREY, GREY, ORANGE]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"wspace": 0.15})
hbars(axs[0], labels, [SUC[s] for s in sy], cols, lambda v: f"{v:.0f}%", "Tasks handled well", 115)
hbars(axs[1], labels, [19.6 if s == "B1-Single-L" else T[s]["resident_gb"] for s in sy], cols, lambda v: f"{v:.1f} GB", "Computer memory needed", 28)
c = [T[s]["compute_s"] for s in sy]
hbars(axs[2], labels, c, cols, lambda v: f"{v:.1f} sec", "Computer time per question", max(c) * 1.35)
for a in axs[1:]:
    a.set_yticklabels([])
fig.suptitle("Helpers working together: no clear gain, and the big AI brings its cost back",
             x=0.01, y=0.97, ha="left", fontsize=14, weight="bold", color=INK)
fig.subplots_adjust(left=0.15, right=0.98, top=0.78, bottom=0.04)
fig.savefig(OUT / "plain6_working_together.png", dpi=200); plt.close(fig)
print("round-2 figures written")
