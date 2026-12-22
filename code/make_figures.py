import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.transforms
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
import matplotlib.patheffects as pe
HALO=[pe.withStroke(linewidth=2.6, foreground="white")]
BLUE, ORANGE, GRAY, INK, MUTED, GRID, SHADE = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e", "#e4e2dc", "#f1f0ec"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "ytick.minor.size": 0, "legend.frameon": False})
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
OUT = "figs_out/"
# ---------------- Figure 1: sample sizes (a) primary contract, (b) jump factors --------------
prim = [("independent", 936, GRAY), ("5-wise", 1498, BLUE), ("4-wise", 1518, BLUE), ("3-wise", 7958, ORANGE), ("pairwise", 8173, ORANGE)]
contracts = [("primary", 936, 1518, 7958), (r"$\alpha=0.05$", 594, 774, 1589), ("narrow region", 1449, 2311, 11737), ("wide region", 658, 1090, 5832)]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 1.95), gridspec_kw=dict(width_ratios=[1.15, 1]))
y = np.arange(len(prim))[::-1]
for yi, (lab, v, col) in zip(y, prim):
    ax.barh(yi, v, height=0.62, color=col, edgecolor="white", linewidth=0.6, zorder=2)
    ax.text(v + 120, yi, f"{v:,}", va="center", ha="left", fontsize=7.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([p[0] for p in prim])
ax.set_xlim(0, 9600); ax.set_xticks([0, 2000, 4000, 6000, 8000]); ax.set_xticklabels(["0", "2,000", "4,000", "6,000", "8,000"])
ax.set_xlabel(r"units required, $N^\star_r$")
ax.set_title("(a) primary contract", fontsize=8, loc="left", color=INK)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.grid(True, axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
yc = np.arange(len(contracts))[::-1]
for yi, (lab, n_inf, n4, n3) in zip(yc, contracts):
    f1, f2 = n4 / n_inf, n3 / n4
    bx.plot([f1, f2], [yi, yi], color=GRID, lw=1.6, zorder=1)
    bx.scatter([f1], [yi], s=30, color=BLUE, zorder=3, edgecolor="white", linewidth=0.6)
    bx.scatter([f2], [yi], s=30, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.6)
    bx.text(f2 + 0.18, yi, f"$\\times${f2:.1f}", va="center", fontsize=7, color=INK)
    bx.text(f1 - 0.18, yi, f"$\\times${f1:.1f}", va="center", ha="right", fontsize=7, color=INK)
bx.set_yticks(yc); bx.set_yticklabels([c[0] for c in contracts]); bx.tick_params(axis="y", length=0)
bx.set_xlim(0, 6.6); bx.set_xticks([1, 2, 3, 4, 5, 6]); bx.set_ylim(-0.5, len(contracts) + 0.25)
bx.set_xlabel("growth factor of the requirement")
bx.set_title("(b) all four contracts", fontsize=8, loc="left", color=INK)
for sp in ("top", "right"): bx.spines[sp].set_visible(False)
bx.grid(True, axis="x", color=GRID, lw=0.5); bx.set_axisbelow(True)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label=r"independent $\to$ 4-wise"), Line2D([], [], marker="o", ls="", color=ORANGE, ms=5, label=r"4-wise $\to$ 3-wise")]
bx.legend(handles=h, loc="upper left", ncol=2, fontsize=6.5, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0, frameon=False)
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(OUT + "fig_frontier.pdf"); fig.savefig(OUT + "fig_frontier.png", dpi=200); plt.close(fig)
# ---------------- Figure 3: TOST / CP error across the null --------------------------------
d = json.load(open("fig3_data.json")); L, U, AL = 0.025, 0.075, 0.01
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.68), sharey=True)
for ax, (key, title) in zip(axes, (("tost", r"(a) exact TOST, $36\leq T\leq 52$"), ("cp", r"(b) 99% Clopper and Pearson, $38\leq T\leq 50$"))):
    for b in (L, U): ax.axvline(b, color=MUTED, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.annotate("", xy=(L, 0.22), xytext=(U, 0.22), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.5, shrinkA=0, shrinkB=0))
    ax.text((L + U) / 2, 0.13, "equivalence region", ha="center", va="center", fontsize=6.8, color=MUTED)
    ax.axhline(AL, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    for side in ("lo", "hi"):
        q = d[key][side]["q"]
        ax.plot(q, d[key][side]["iid"], color=GRAY, lw=1.0, ls=(0, (1.2, 1.2)))
        ax.plot(q, d[key][side]["w4"], color=BLUE, lw=1.4)
        ax.plot(q, d[key][side]["w2"], color=ORANGE, lw=1.4)
    for series, col in (("w4", BLUE), ("w2", ORANGE)):
        vU = d[key]["hi"][series][0]
        ax.plot([U], [vU], "o", ms=3, color=col, mec="white", mew=0.5, zorder=4)
        ax.text(U + 0.0022, vU, rf"${vU/AL:.1f}\alpha$", color=INK, fontsize=7, va="center")
    ax.set_yscale("log"); ax.set_ylim(1e-5, 0.4); ax.set_xlim(0.006, 0.14)
    ax.yaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0.025, 0.05, 0.075, 0.1, 0.125]); ax.set_xticklabels(["0.025", "0.05", "0.075", "0.10", "0.125"])
    ax.set_title(title, fontsize=8, loc="left", color=INK); ax.set_xlabel(r"true operating rate $p$")
    clean(ax)
axes[0].set_ylabel("probability of certifying")
axes[0].text(0.139, AL * 0.82, r"$\alpha$", color=MUTED, fontsize=7.5, ha="right", va="top")
axes[0].text(0.108, 0.048, "pairwise", color=ORANGE, fontsize=7)
axes[0].text(0.104, 5.5e-4, "4-wise", color=BLUE, fontsize=7)
axes[0].text(0.0955, 2.4e-5, "independent", color=MUTED, fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.9)
fig.savefig(OUT + "fig_baselines.pdf"); fig.savefig(OUT + "fig_baselines.png", dpi=200); plt.close(fig)
# ---------------- Figure 4: PTB-XL positions -----------------------------------------------
r4 = [0.002875, 0.021435, 0.026881, 0.009595, 0.012744, 0.010522, 0.026881, 0.057163, 0.019237, 0.004893]
r2 = [0.036323, 0.097060, 0.107990, 0.066373, 0.076027, 0.069390, 0.107990, 0.153521, 0.092207, 0.048006]
fig, ax = plt.subplots(figsize=(5.5, 1.58))
pos = np.arange(10)
ax.axhline(AL, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.text(9.62, AL, r"$\alpha$", color=MUTED, fontsize=7.5, va="center")
for i in pos:
    ax.plot([i, i], [r4[i], r2[i]], color=GRID, lw=1.0, zorder=1)
ax.scatter(pos, r2, s=16, color=ORANGE, zorder=3, label="pairwise, abstains at every position")
cert = [v <= AL for v in r4]
ax.scatter(pos[cert], np.array(r4)[cert], s=26, color=BLUE, zorder=4, label="4-wise, certify")
ax.scatter(pos[[not c for c in cert]], np.array(r4)[[not c for c in cert]], s=26, facecolor="white", edgecolor=BLUE, lw=1.1, zorder=4, label="4-wise, abstain")
ax.set_yscale("log"); ax.set_ylim(1.5e-3, 0.4)
ax.yaxis.set_major_locator(FixedLocator([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])); ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
ax.set_xticks(pos); ax.set_xticklabels(["4*" if i == 4 else str(i) for i in pos])
ax.set_xlim(-0.5, 9.9)
ax.set_xlabel("fixed within-record window position (* prespecified)"); ax.set_ylabel(r"robust $p$-value")
ax.legend(loc="upper left", fontsize=7, ncol=3, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
clean(ax); fig.tight_layout(pad=0.3)
fig.savefig(OUT + "fig_ptbxl.pdf"); fig.savefig(OUT + "fig_ptbxl.png", dpi=200); plt.close(fig)
print("figures written")
