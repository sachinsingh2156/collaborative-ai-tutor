"""Plain-language figures for the short, non-technical blog post (figures/plain/*.png).

Numbers come from results/summary_systems.csv and results/exp4_personalization.json.
"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = pathlib.Path(__file__).resolve().parent.parent / "figures" / "plain"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a3a29c"
BLUE_BG, ORANGE_BG, GREY_BG = "#cde2fb", "#fbe0d4", "#efeeea"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK})


def hbars(ax, labels, values, colors, fmt, title, xmax):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.6)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, xmax)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.02, yi, fmt(v), va="center", fontsize=11, color=INK, weight="bold")
    ax.set_title(title, loc="left", fontsize=12, pad=10)


# 1. How the small team works -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6.6))
ax.set_xlim(0, 110); ax.set_ylim(0, 66); ax.axis("off")


def box(x, y, w, h, title, sub, bg, fg=INK, tsize=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.4", fc=bg, ec="none"))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=tsize, weight="bold", color=fg)
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=9.5, color=INK2)


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))


ax.text(2, 64, "How the small team works", fontsize=15, weight="bold", color=INK)
box(32, 51, 46, 7.5, "A student asks something", "a question, an answer to mark, or 'what should I study next?'", GREY_BG)
box(26, 37, 58, 8.5, "Front desk (simple rules, no AI)", "works out what kind of request it is", BLUE_BG, "#1c5cab")
arrow(55, 51, 55, 45.9)
helpers = [(2, "Explainer", "explains a topic", "small AI", ORANGE_BG, "#b4441a"),
           (29, "Doubt-fixer", "clears up a confusion", "small AI", ORANGE_BG, "#b4441a"),
           (56, "Quiz & marking", "answer key and question bank", "no AI", BLUE_BG, "#1c5cab"),
           (83, "Progress tracker", "estimates what is mastered", "simple maths, no AI", BLUE_BG, "#1c5cab")]
for x, t, s, kind, bg, fg in helpers:
    box(x, 17, 25, 11, t, s, bg, fg)
    ax.text(x + 12.5, 17.9, kind, ha="center", fontsize=9.5, color=fg, style="italic")
    arrow(55, 36.6, x + 12.5, 28.4)
ax.text(55, 32.4, "sends it to ONE helper only", ha="center", fontsize=10, color=INK2, weight="bold",
        bbox=dict(fc=SURF, ec="none", pad=2))
box(2, 3, 106, 8.5, "Shared notebook", "course notes · question bank · each student's progress", GREY_BG)
for x, *_ in helpers:
    ax.annotate("", (x + 12.5, 11.9), (x + 12.5, 16.6), arrowprops=dict(arrowstyle="<|-|>", color=GREY, lw=1.2))
ax.text(108, 64, "orange = small AI   blue = no AI at all", fontsize=10, color=INK2, ha="right")
fig.tight_layout()
fig.savefig(OUT / "plain1_how_it_works.png", dpi=200)
plt.close(fig)

# 2. Same results, much less machine -----------------------------------------------------
labels = ["One big AI", "Team of big AIs", "Our small team"]
cols = [ORANGE, ORANGE, BLUE]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={"wspace": 0.15})
hbars(axs[0], labels, [91.0, 91.8, 90.2], cols, lambda v: f"{v:.0f}%", "Tasks handled well", 115)
hbars(axs[1], labels, [19.6, 19.6, 4.1], cols, lambda v: f"{v:.1f} GB", "Computer memory needed", 25)
hbars(axs[2], labels, [3.10, 18.35, 2.09], cols, lambda v: f"{v:.1f} sec", "Computer time per question", 23.5)
for a in axs[1:]:
    a.set_yticklabels([])
fig.suptitle("Same quality, far less machine", x=0.01, y=0.97, ha="left", fontsize=15, weight="bold", color=INK)
fig.subplots_adjust(left=0.12, right=0.98, top=0.76, bottom=0.04)
fig.savefig(OUT / "plain2_same_quality_less_machine.png", dpi=200)
plt.close(fig)

# 3. More helpers made things worse ------------------------------------------------------
labels = ["One helper per question", "Every helper, every time"]
cols = [BLUE, GREY]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.4), gridspec_kw={"wspace": 0.12})
hbars(axs[0], labels, [90.2, 79.5], cols, lambda v: f"{v:.0f}%", "Tasks handled well", 115)
hbars(axs[1], labels, [2.09, 7.35], cols, lambda v: f"{v:.1f} sec", "Computer time per question", 9.5)
axs[1].set_yticklabels([])
fig.suptitle("Calling more helpers made things worse", x=0.01, y=0.97, ha="left", fontsize=15, weight="bold", color=INK)
fig.subplots_adjust(left=0.22, right=0.98, top=0.72, bottom=0.05)
fig.savefig(OUT / "plain3_more_helpers_worse.png", dpi=200)
plt.close(fig)

# 4. Plain textbook order beat the "smart" approaches ------------------------------------
labels = ["Plain textbook order", "Simple progress tracker", "Small AI mentor", "Big AI mentor", "Random topic"]
vals = [16.1, 13.3, 9.1, 8.9, 8.4]
cols = [GREY, BLUE, ORANGE, ORANGE, GREY]
fig, ax = plt.subplots(figsize=(10, 3.9))
hbars(ax, labels, vals, cols, lambda v: f"+{v:.1f} points", "", 20.5)
ax.set_title("")
fig.suptitle("Improvement after five lessons (30 simulated students)", x=0.01, ha="left", fontsize=15,
             weight="bold", color=INK, y=0.96)
fig.subplots_adjust(left=0.22, right=0.98, top=0.84, bottom=0.04)
fig.savefig(OUT / "plain4_textbook_order_wins.png", dpi=200)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
