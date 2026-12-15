"""Paired effect of adding frozen candidate selection to the same three imitation students."""

import json
import os
import sys
from datetime import datetime, timezone
from importlib.util import find_spec

import numpy as np

from recording_selection import TASK, digest, per_scene


def compute():
    anchor = TASK / "runtime/edge-target-explore/anchor-probe"
    scores = {}
    sources = {}
    for version in ("v2", "v1"):
        directory = anchor / "NAVTEST" / version
        path = directory / "complete.json"
        native = json.loads(path.read_bytes())
        old = per_scene(directory, native, "bc-mean-pure")
        new = per_scene(directory, native, "bc-mean-joint-a33")
        if version == "v2":
            design = new.log_name.str.rsplit("_", n=2).str[0]
            if not new.two_frame_extended_comfort.notna().equals(old.two_frame_extended_comfort.notna()):
                raise ValueError("Different v2 cross-frame population")
        if not design.index.equals(old.index) or not old.index.equals(new.index):
            raise ValueError("Changed NAVTEST pairing")
        delta = 100 * (new.score - old.score).to_numpy()
        labels, indices, counts = np.unique(design, return_inverse=True, return_counts=True)
        if len(labels) != 44:
            raise ValueError("Expected 44 NAVTEST recordings")
        sample = np.random.default_rng(271144).multinomial(len(labels), np.full(len(labels), 1 / len(labels)), 10000)
        distribution = sample @ np.bincount(indices, weights=delta) / (sample @ counts)
        scores[version] = {"direct": float(100 * old.score.mean()), "mixed": float(100 * new.score.mean()),
                           "difference": float(delta.mean()), "ci95": np.quantile(distribution, [.025, .975]).tolist(),
                           "cases": len(delta), "unit_count": len(labels), "range": 100}
        sources[version] = digest(path)
    full = anchor / "direct-control/full-paired.json"
    closed = json.loads(full.read_bytes())
    h = closed["groups"]["full"]
    scores["hug"] = {"direct": h["metrics"]["anchor-bc-mean-pure-control"]["hdscore"],
                     "mixed": h["metrics"]["anchor-bc-mean-joint-a33"]["hdscore"],
                     "difference": h["mixed_minus_pure"]["difference"], "ci95": h["mixed_minus_pure"]["ci95"],
                     "cases": h["mixed_minus_pure"]["scenes"], "unit_count": h["mixed_minus_pure"]["reconstructions"], "range": 1}
    sources["hug"] = digest(full)
    waymo = anchor / "direct-control/WOD/accepted.json"
    w = json.loads(waymo.read_bytes())["paired"]["paired"]
    scores["wod"] = {"direct": w["pure_BC_RFS"], "mixed": w["mixed_RFS"], "difference": w["mixed_minus_pure"],
                     "ci95": w["ci95"], "cases": w["frames"], "unit_count": w["sequences"], "range": 10}
    sources["wod"] = digest(waymo)
    for point in scores.values():
        if not np.isclose(point["difference"], point["mixed"] - point["direct"], rtol=0, atol=1e-9):
            raise ValueError("Reported contrast differs from the matched native means")
    directory = TASK / "results/evening-scorecard/matched-reference-transfer"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "paired.json"
    result = {"contrast": "Frozen 64 proposals and one-third interpolation versus direct execution of the same three BC heads",
              "pointwise_intervals": True, "source_sha256": sources, "scores": scores}
    if path.exists() and json.loads(path.read_bytes()) != result:
        raise ValueError("The archived comparison changed")
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return scores, directory


def plot(scores, directory):
    os.environ.setdefault("MPLCONFIGDIR", str(TASK / "runtime/report-matplotlib"))
    if find_spec("matplotlib") is None:
        sys.path.insert(0, str(TASK / "runtime/figure-tools/site"))
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "candidate-reference-transfer"})
    import matplotlib.pyplot as plt

    labels = ("NAVSIM v1 PDMS", "NAVSIM v2 ePDMS", "HUGSIM HD", "Waymo RFS")
    keys = ("v1", "v2", "hug", "wod")
    fig, (ax, values) = plt.subplots(1, 2, figsize=(8.2, 2.65), gridspec_kw={"width_ratios": [1.68, 1.0]})
    fig.subplots_adjust(left=.175, right=.99, top=.80, bottom=.22, wspace=.09)
    ax.axvline(0, color="#707a77", linewidth=.9, zorder=1)
    for i, key in enumerate(keys):
        y = len(keys)-1-i
        value = scores[key]
        delta = value["difference"]
        low, high = value["ci95"]
        scale = 100 / value["range"]
        color = "#176b5b" if delta >= 0 else "#964b45"
        ax.errorbar(delta*scale, y, xerr=np.array([[delta-low],[high-delta]])*scale,
                    fmt="o", markersize=6, linewidth=1.6, capsize=3, color=color, zorder=2)
        places = 4 if key == "hug" else 3
        values.text(.02, y, f"{value['direct']:.{places}f}", va="center", ha="left", fontsize=10)
        values.text(.40, y, f"{value['mixed']:.{places}f}", va="center", ha="left", fontsize=10)
        values.text(.77, y, f"{delta:+.{places}f}", va="center", ha="left", fontsize=10, color=color)
    ax.set_yticks([3,2,1,0], labels, fontsize=9)
    ax.set_xlim(-8, 9)
    ax.set_xticks([-8,-4,0,4,8])
    ax.set_ylim(-.55,3.6)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left","right","top"]].set_visible(False)
    ax.spines["bottom"].set_color("#b7c1bd")
    ax.set_xlabel("Mixed minus direct (% of native score range)", fontsize=9)
    ax.grid(axis="x", color="#e5e9e7", linewidth=.55)
    ax.set_axisbelow(True)
    values.set_ylim(ax.get_ylim())
    values.set_xlim(0,1.08)
    values.axis("off")
    for pos, name in ((.02,"Direct"),(.40,"Mixed"),(.77,"Change")):
        values.text(pos,3.8,name,ha="left",va="bottom",fontweight="semibold",fontsize=10,clip_on=False)
    ax.set_title("Paired 95% intervals", loc="left", fontsize=10, fontweight="semibold", pad=9)
    fig.savefig(directory / "matched-reference-transfer.pdf", bbox_inches="tight", metadata={"Title":"Matched behavior reference across four driving evaluations",
                                                              "CreationDate": datetime(2026, 12, 5, tzinfo=timezone.utc)})
    fig.savefig(TASK.parent / "doc/work-output/1202-vla-action-head/matched-reference-transfer.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data, folder = compute()
    plot(data, folder)
    print({k: (round(v["difference"],5), v["ci95"]) for k,v in data.items()})
