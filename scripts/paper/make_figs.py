"""Figures 1, 3 and the calibration figure (PDF). The plotted values are written out below.
  python scripts/paper/make_figs.py <out_dir>"""
import sys, matplotlib
from pathlib import Path
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
OUT = sys.argv[1]
Path(OUT).mkdir(parents=True, exist_ok=True)
COL, TXT = 3.03, 6.3          # ACL column / text width (in)
C = dict(ink="#17191c", ink2="#464a52", ink3="#767a82", rule="#d6d7cf", accent="#23527c",
         r="#1f6fb2", rand="#c2571a", none="#8a8f98", api="#7a4fb0", child="#17191c")
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": .6,
    "axes.edgecolor": C["ink3"], "xtick.color": C["ink2"], "ytick.color": C["ink2"], "xtick.major.width": .6,
    "ytick.major.width": .6, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold"})
def dec(v): return f"{v:.2f}".replace("0.", ".") if v < 1 else ("1" if v == 1 else f"{v:.1f}")
def grid(ax): ax.grid(axis="y", color=C["rule"], lw=.5); ax.set_axisbelow(True)

# ---------------- Figure 1: one column, (a) above (b) ----------------
AGES = ["4", "5–6", "7–8", "9–10"]
S = [("child", [.561, .834, .932, .947], C["child"], 1.6, "o", True, "-"),
     ("turns", [.485, .552, .610, .647], C["none"], 1.3, "o", True, "-"),
     ("abO", [.86, .93, .98, .96], C["rand"], 1, "s", False, (0, (3, 2))),
     ("abG", [.75, .92, .97, 1.00], C["rand"], 1, "s", True, "-"),
     ("ageO", [1.00, .96, .96, .99], C["api"], 1, "s", False, (0, (3, 2))),
     ("ageG", [.99, 1.00, 1.00, 1.00], C["api"], 1, "s", True, "-")]
fig = plt.figure(figsize=(COL, 2.9))
ax = fig.add_axes([.14, .555, .83, .37])
for k, v, c, w, m, filled, ls in S:
    ax.plot(range(4), v, color=c, lw=w, ls=ls, marker=m, ms=3.6 if m == "s" else 4,
            mfc=c if filled else "white", mec=c, mew=1, zorder=3)
for txt, x, y, ha, c in [("age prompt", 1.5, 1.035, "center", C["api"]), ("ability\nprompt", -.07, .67, "center", C["rand"]),
                         ("real children", 2.15, .865, "left", C["child"]), ("child turns only (fine-tuned)", 1.95, .495, "center", C["ink2"])]:
    ax.text(x, y, txt, color=c, fontsize=6.5, fontweight="bold", ha=ha, va="center")
ax.set_xticks(range(4), AGES); ax.set_xlim(-.25, 3.25); ax.set_ylim(.4, 1.07)
ax.set_yticks([.4, .6, .8, 1.0], [".4", ".6", ".8", "1.0"]); grid(ax)
ax.set_xlabel("age", labelpad=1); ax.set_ylabel("ToM level", labelpad=2)
ax.set_title("(a) ToM by age", pad=4, x=-.12)
mk = [Line2D([], [], marker="s", ls="", ms=4, mfc=C["ink2"], mec=C["ink2"], label="Gemini"),
      Line2D([], [], marker="s", ls="", ms=4, mfc="white", mec=C["ink2"], label="GPT")]
ax.legend(handles=mk, loc="center right", bbox_to_anchor=(1, .5), frameon=False, handletextpad=.2, borderaxespad=.1, ncol=2, columnspacing=.8)
# (b)
R = [("Real children", [0.4028, 0.3146, 0.2826]), ("Gemini, age", [0.0341, 0.1804, 0.7856]), ("GPT, age", [0.0601, 0.3327, 0.6072]),
     ("Gemini, ability", [0.2044, 0.7916, 0.0040]), ("GPT, ability", [0.3226, 0.6633, 0.0140]), ("Child turns only", [0.6052, 0.2632, 0.1316])]
ALPH = [.28, .58, 1]; YS = [0, 1.25, 2.25, 3.5, 4.5, 5.75]
bx = fig.add_axes([.29, .11, .68, .30])
for (name, v), y in zip(R, YS):
    left = 0
    for j, p in enumerate(v):
        bx.barh(y, p, left=left, height=.9, color=C["accent"], alpha=ALPH[j], lw=0)
        tx = left + p / 2
        if j and name != "Real children":
            for b in (0.4028, 0.7174):
                if abs(tx - b) < .05: tx = b + (.06 if tx >= b else -.06)
        if p >= .12:
            bx.text(tx, y, dec(p), ha="center", va="center", fontsize=6, color="white" if j == 2 else C["ink"])
        left += p
for b in (0.4028, 0.7174):
    bx.plot([b, b], [-.6, 6.35], color=C["child"], lw=.7, ls=(0, (2, 1.5)))
bx.set_yticks(YS, [r[0] for r in R]); bx.invert_yaxis(); bx.set_ylim(6.4, -.65)
for t in bx.get_yticklabels():
    if t.get_text() == "Real children": t.set_fontweight("bold"); t.set_color(C["ink"])
bx.set_xlim(0, 1); bx.set_xticks([0, .5, 1], ["0", ".5", "1"]); bx.set_xlabel("share of turns", labelpad=1)
bx.tick_params(axis="y", length=0); bx.spines["left"].set_visible(False)
bx.set_title("(b) Turn lengths at age 4", pad=4, x=-.39)
lg = [Patch(color=C["accent"], alpha=a, lw=0, label=l) for a, l in zip(ALPH, ["1–2 tokens", "3–5", "6+"])]
fig.legend(handles=lg, loc="upper right", bbox_to_anchor=(.985, .48), ncol=3, frameon=False, handlelength=1.1,
           handletextpad=.3, columnspacing=.7)
fig.savefig(f"{OUT}/fig1_persona.pdf"); plt.close(fig)

# ---------------- Figure 3: full width, one row: (a) part 1, (b) part 2, (c) part 3 ----------------
DA = [("Part 1", "real or simulated:\npicks the real child", .50, [0.566, 0.488, 0.648], [0.558, 0.505, 0.618], [0.614, 0.644, 0.576]),
      ("Part 3", "ToM answers carry age:\npicks the older child", .50, [0.732, 0.677, 0.786], [0.689, 0.645, 0.735], [0.819, 0.823, 0.821])]
DB = [("Experts (21)", C["r"], [0.333, 0.429, 0.524, 0.762], [0.31, 0.262, 0.429, 0.714]),
      ("All raters (41)", C["ink"], [0.305, 0.463, 0.524, 0.695], [0.256, 0.293, 0.415, 0.707])]
JM = ["s", "D", "^"]; JN = ["Gemini 4 Argon", "GPT-6.1 Sol", "Claude Opus 5.5"]
FH = 2.0                      # figure height (in); was 2.25 with blank bands above the panels
AB, AH = .34 / FH, 1.31 / FH   # axes bottom and height, same size in inches as before
TY = (AB + AH + .27 / FH)      # row of (a)/(b)/(c) titles just above the panel subtitles
fig = plt.figure(figsize=(TXT, FH))
W = .15
XA = [.055, .80]   # (a) part 1 left, (c) part 3 right; part 2 in between
for i, (title, sub, tgt, ex, al, ll) in enumerate(DA):
    ax = fig.add_axes([XA[i], AB, W, AH])
    for x, v, c in [(0, ex, C["r"]), (1, al, C["ink"])]:
        ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=4, color=c, ecolor=c, elinewidth=1, capsize=2, capthick=1, zorder=3)
    for k, v in enumerate(ll):
        ax.plot(2 + (k - 1) * .22, v, marker=JM[k], ms=3.4 if JM[k] == "D" else 3.8, color=C["api"], ls="", zorder=3)
    ax.axhline(tgt, color=C["child"], lw=.8, ls=(0, (3, 2)))
    ax.set_xlim(-.5, 2.5); ax.set_ylim(.4, .9); ax.set_xticks([0, 1, 2], ["Experts", "All", "LLM"])
    ax.set_yticks([.4, .5, .6, .7, .8, .9], [".4", ".5", ".6", ".7", ".8", ".9"])
    ax.tick_params(axis="x", length=0); grid(ax)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=6.2, color=C["ink2"], va="bottom")
fig.text(.012, TY, "(a) Part 1, pooled over ages", fontsize=7.5, fontweight="bold")
fig.text(.757, TY, "(c) Part 3, pooled over ages", fontsize=7.5, fontweight="bold")
L1, W1, G1 = .30, .18, .035
for i, (title, c, real, sim) in enumerate(DB):
    ax = fig.add_axes([L1 + i * (W1 + G1), AB, W1, AH])
    ax.plot(range(4), real, color=c, lw=1.2, marker="o", ms=3.4, zorder=3)
    ax.plot(range(4), sim, color=c, lw=1.2, ls=(0, (3, 2)), marker="o", ms=3.4, mfc="white", zorder=3)
    ax.set_ylim(0, 1); ax.set_xlim(-.3, 3.3); ax.set_xticks(range(4), AGES)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"] if i == 0 else []); grid(ax)
    ax.set_title(title, pad=3, fontsize=7, color=c if c != C["ink"] else C["ink"])
    if i == 0: ax.set_ylabel("share judged 7–10", labelpad=1)
fig.text(.245, TY, "(b) Part 2, share placed in the 7–10 band, by age", fontsize=7.5, fontweight="bold")
h = [Line2D([], [], marker="o", color=C["r"], ls="", ms=4, label="Experts (21)"),
     Line2D([], [], marker="o", color=C["ink"], ls="", ms=4, label="All raters (41)")] + \
    [Line2D([], [], marker=m, color=C["api"], ls="", ms=3.8, label=n) for m, n in zip(JM, JN)] + \
    [Line2D([], [], color=C["child"], lw=.8, ls=(0, (3, 2)), label="chance"),
     Line2D([], [], color=C["ink2"], lw=1.2, marker="o", ms=3, label="real child"),
     Line2D([], [], color=C["ink2"], lw=1.2, ls=(0, (3, 2)), marker="o", ms=3, mfc="white", label="simulator")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(.5, -.015), ncol=8, frameon=False, handletextpad=.3, columnspacing=1.1, handlelength=1.6)
fig.savefig(f"{OUT}/fig3_human.pdf"); plt.close(fig)

# ---------------- Calibration figure (appendix), one column ----------------
CAL = [("Direction in trace only", C["r"], "-", "o", True, [[0, .962], [8, .891], [12, .673], [16, .455], [17, .397], [18, .449], [20, .545], [24, .788]]),
       ("Direction in answer only", C["rand"], (0, (3, 2)), "D", True, [[0, .962], [8, .968], [12, .936], [16, .91], [20, .699], [24, .635]]),
       ("Direction in trace and answer", C["rand"], "-", "o", True, [[0, .962], [4, .968], [6, .917], [8, .84], [10, .788], [12, .603], [16, .154]]),
       ("Random direction in trace only", C["r"], (0, (3, 2)), "D", False, [[0, .962], [12, .936], [16, .782], [20, .814], [24, .968]])]
fig, ax = plt.subplots(figsize=(COL, 2.75)); fig.subplots_adjust(left=.14, right=.98, bottom=.33, top=.97)
for n, c, ls, m, f, pts in CAL:
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, ls=ls, lw=1.2, marker=m, ms=3.2, mfc=c if f else "white", mec=c, label=n)
ax.axhline(.43, color=C["child"], lw=.8, ls=(0, (3, 2)), label="Age-4 target (.43)")
ax.set_xlim(-.5, 24.5); ax.set_ylim(0, 1.02); ax.set_xticks(range(0, 25, 4))
ax.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"]); grid(ax)
ax.set_xlabel(r"steering strength $\alpha$", labelpad=1); ax.set_ylabel("false-belief accuracy", labelpad=2)
fig.legend(loc="lower center", bbox_to_anchor=(.53, 0), ncol=2, frameon=False, fontsize=6, handlelength=2.2, columnspacing=1)
fig.savefig(f"{OUT}/figD1_calibration.pdf"); plt.close(fig)
print("ok")
