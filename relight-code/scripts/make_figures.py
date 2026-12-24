"""Figures 2 and 3 of 'Relight, Don't Predict' from the experiment outputs (energy shown at 0.7 W)."""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fin = json.load(open(sys.argv[1])); out = sys.argv[2]
W07 = 0.7 / 5.0
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.edgecolor": "#999999", "axes.linewidth": 0.6, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.labelcolor": TXT, "text.color": TXT, "pdf.fonttype": 42})
names = ["Grand Arcade", "Park Street", "Queen Anne's Terrace", "Grafton East"]

# ---------------------------------------------------------------- Fig. 2: energy against relight delay
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.05), sharex=True)
D = [1, 4, 10, 30, 60, 120, 300]
series = [("constant", "Constant reserve", BLUE, "-", "o"), ("last3", "Last three counts", ORANGE, "-", "s"),
          ("ridge", "Ridge forecast", AQUA, "--", "^"), ("lstm", "LSTM forecast", YELLOW, "-.", "D")]
for ax, name in zip(axes, names):
    rows = sorted([r for r in fin["relight"] if r["carpark"] == name], key=lambda r: r["d"])
    ymax = 0
    for key, lab, col, ls, mk in series:
        if key not in rows[0]:
            continue
        y = [r[key]["kwh_year"] * W07 if r[key] else np.nan for r in rows]
        ymax = max(ymax, np.nanmax(y))
        ax.plot(D, y, color=col, ls=ls, lw=1.6, marker=mk, ms=3.6, mec="white", mew=0.6, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(D); ax.set_xticklabels(["1", "4", "10", "30", "60", "120", "300"])
    ax.minorticks_off()
    ax.axvline(4, color="#bbbbbb", lw=0.8, ls=":", zorder=1)
    ax.set_ylim(0, ymax * 1.08)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(name, color=TXT, pad=4)
axes[0].set_ylabel("Indicator energy (kWh/year)")
axes[0].text(4.4, axes[0].get_ylim()[1] * 0.93, "sensor\nreport, 4 s", fontsize=6.5, color=TXT2, va="top")
fig.text(0.5, 0.02, "Time to relight a taken indicator (s, log scale)", ha="center", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=7.5, handlelength=2.6)
fig.subplots_adjust(left=0.07, right=0.995, top=0.80, bottom=0.21, wspace=0.32)
fig.savefig(f"{out}/fig2_relight_delay.pdf"); fig.savefig(f"{out}/fig2_relight_delay.png", dpi=200)

# ---------------------------------------------------------------- Fig. 3: guided share against travel time
fig, ax = plt.subplots(figsize=(3.5, 2.25))
T = [0, 1, 2, 3]
res = [r for r in fin["travel"]]
lo = min(min(r["constant"]["G"], r["last3"]["G"]) for r in res) * 100
hi = max(max(r["constant"]["G"], r["last3"]["G"]) for r in res) * 100
ax.axhspan(lo, hi, color="#d9d9d9", zorder=1, lw=0)
ax.text(0.05, hi + 1.2, f"Relit reserves, four car parks ({lo:.1f}–{hi:.2f}%)", fontsize=7, color=TXT2, va="bottom")
cols = [BLUE, ORANGE, AQUA, YELLOW]; mks = ["o", "s", "^", "D"]
ends = []
for name, col, mk in zip(names, cols, mks):
    rr = sorted([r for r in res if r["carpark"] == name], key=lambda r: r["T"])
    y = [r["PAT"]["G"] * 100 for r in rr]
    ax.plot(T, y, color=col, lw=1.6, marker=mk, ms=3.8, mec="white", mew=0.6, zorder=3)
    ends.append([y[-1], name, col])
ends.sort()
for i in range(1, len(ends)):                       # keep end labels apart
    if ends[i][0] - ends[i - 1][0] < 4.2:
        ends[i][0] = ends[i - 1][0] + 4.2
for yv, name, col in ends:
    ax.text(3.08, yv, name, fontsize=7, color=TXT, va="center")
ax.set_xlim(-0.1, 4.75); ax.set_xticks(T); ax.set_xticklabels(["0", "1", "2", "3"])
ax.set_ylim(40, 104); ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
ax.set_xlabel("Travel time from the barrier to the space (min)")
ax.set_ylabel("Drivers guided (%)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.text(0.05, 46, "Lines: batched predictive threshold (PAT)", fontsize=7, color=TXT2)
fig.subplots_adjust(left=0.14, right=0.99, top=0.97, bottom=0.19)
fig.savefig(f"{out}/fig3_travel_time.pdf"); fig.savefig(f"{out}/fig3_travel_time.png", dpi=200)
print("figures written")
