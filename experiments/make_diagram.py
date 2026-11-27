"""Draws the F-MALF architecture diagram (figures/fig0_architecture.png)."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = pathlib.Path(__file__).resolve().parent.parent / "figures"
INK, INK2, SURF, LINE = "#0b0b0b", "#52514e", "#fcfcfb", "#a3a29c"
BLUE_BG, BLUE = "#cde2fb", "#1c5cab"
GREY_BG = "#efeeea"
ORANGE_BG, ORANGE = "#fbe0d4", "#b4441a"

fig, ax = plt.subplots(figsize=(11, 7.2))
ax.set_xlim(0, 110); ax.set_ylim(0, 72); ax.axis("off")
fig.patch.set_facecolor(SURF)


def box(x, y, w, h, title, sub, bg, fg=INK, tsize=11, sp=0.28):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=bg, ec="none"))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=tsize, weight="bold", color=fg)
    ax.text(x + w / 2, y + h * sp, sub, ha="center", va="center", fontsize=8.6, color=INK2)


def arrow(x1, y1, x2, y2, label=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.4))
    if label:
        ax.text((x1 + x2) / 2 + 0.8, (y1 + y2) / 2, label, fontsize=8, color=INK2, va="center")


box(30, 63, 50, 7, "Student", "question · answer · 'what next?'", GREY_BG)
box(22, 49, 66, 9, "Coordinator (no LLM)", "rule + embedding router → intent & concept · semantic cache check", BLUE_BG, BLUE)
arrow(55, 63, 55, 58.4)
arrow(88.4, 53.5, 99, 53.5)
box(96, 50, 13, 7, "Cache hit", "reuse answer", GREY_BG, tsize=10)

agents = [(2, "Teacher", "explain · micro-teach", "Qwen2.5-3B", ORANGE_BG, ORANGE),
          (29, "Doubt-Solver", "misconception repair", "Qwen2.5-3B", ORANGE_BG, ORANGE),
          (56, "Assessment", "bank quiz + exact grader", "rules; 1.5B for free text", BLUE_BG, BLUE),
          (83, "Mentor", "Bayesian Knowledge Tracing", "no LLM", BLUE_BG, BLUE)]
for x, t, s, m, bg, fg in agents:
    box(x, 29, 25, 11, t, s, bg, fg, sp=0.40)
    ax.text(x + 12.5, 29.6, m, ha="center", fontsize=8.2, color=fg, style="italic")
    arrow(55, 48.6, x + 12.5, 40.4)
ax.text(55, 45.2, "activate ONE specialist per turn (selective activation)", ha="center", fontsize=8.6, color=INK2,
        bbox=dict(fc=SURF, ec="none", pad=1))

box(2, 13, 106, 9, "Shared knowledge & memory", "course notes (RAG, nomic-embed) · question bank & misconceptions · "
    "student mastery state · answer cache", GREY_BG)
for x, *_ in agents:
    ax.annotate("", (x + 12.5, 22.4), (x + 12.5, 28.6), arrowprops=dict(arrowstyle="<|-|>", color=LINE, lw=1.1))
box(2, 1, 106, 8, "Frugal execution layer", "small quantised models via Ollama · one laptop (M4 Pro) · "
    "4.1 GB resident · zero cloud calls", GREY_BG)
ax.text(2, 71.5, "F-MALF: Frugal Multi-Agent Learning Framework", fontsize=13, weight="bold", color=INK)
ax.text(108, 71.5, "blue = deterministic / non-LLM   orange = small LLM", fontsize=8.5, color=INK2, ha="right")
fig.tight_layout()
fig.savefig(FIG / "fig0_architecture.png", dpi=200)
