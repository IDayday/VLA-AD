"""Draw the paired training and test loss curves from the accepted replay."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = json.loads((root / "summary.json").read_text())
assert data["status"] == "PASS"
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
fig.subplots_adjust(left=.075, right=.975, top=.755, bottom=.16, wspace=.25)
for ax, field, title in zip(axes, ["future_traj_ce", "expert_diffusion"],
                            ["VLM trajectory cross-entropy", "Action expert flow-matching loss"]):
    for split, label, color, marker in [
        ("TRAIN_PROBE", "NAVTRAIN sample  (4,096)", "#be5c21", "s"),
        ("TEST", "NAVTEST  (11,989)", "#075c85", "o"),
    ]:
        values = [row[field] for row in data[split]["means"]]
        ax.plot(data["epochs"], values, color=color, label=label, marker=marker,
                markeredgecolor="white", markersize=7, lw=2.3)
    ax.set_title(title, color="#182c3e", loc="left", fontsize=12, weight="bold", pad=9)
    ax.set_xticks(data["epochs"])
    ax.set_xlabel("Epoch", color="#536779", labelpad=6)
    ax.tick_params(axis="both", length=0, pad=6, colors="#536779")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#d5e2ea", lw=.8)
    ax.margins(y=.08)
fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center",
           frameon=False, bbox_to_anchor=(.5,.99), fontsize=11)
fig.savefig(root / "loss-curves.png", dpi=160)
