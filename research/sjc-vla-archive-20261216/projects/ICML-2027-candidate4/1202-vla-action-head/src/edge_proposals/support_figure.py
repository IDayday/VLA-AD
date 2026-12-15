"""Trace copied-score failures and held-out decision effects to the frozen native receipts."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASK = Path(__file__).resolve().parents[2]
ROOT = TASK / "runtime/edge-own-support"
OUT = TASK / "results/edge-support-figure"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_copy_gaps(backbone):
    by_seed, sources = [], {}
    for seed in (271011, 271012):
        base = ROOT / "fit" / backbone / f"winner-{seed}"
        file = base / "training-labels.npz"
        expected = json.loads((base / "labels.json").read_bytes())["sha256"]
        if digest(file) != expected:
            raise ValueError(f"Changed fixed physical labels in {file}")
        with np.load(file) as data:
            native_student = data["native-student"][:, :, 1].astype(np.float64)
            native_teacher = data["native-teacher"][:, :, 1].astype(np.float64)
        if native_student.shape != (5120, 64) or native_teacher.shape != native_student.shape:
            raise ValueError("Wrong physical action matrix")
        ties = native_teacher == native_teacher.max(axis=1, keepdims=True)
        best_from_ties = np.where(ties, native_student, -np.inf).max(axis=1)
        by_seed.append(100 * (native_student.max(axis=1) - best_from_ties))
        sources[str(seed)] = expected
    return np.stack(by_seed), sources


def main():
    source = ROOT / "factorial/confirm.json"
    confirmation = json.loads(source.read_bytes())
    if (confirmation["role"], confirmation["rows"], confirmation["recordings"]) != ("confirm", 1536, 23):
        raise ValueError("Expected the recording-held-out comparison")
    levels = np.arange(0, 51, dtype=np.float64)
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 9})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.45), gridspec_kw={"width_ratios": [1, 1.12]})
    fig.subplots_adjust(left=.088, right=.985, bottom=.23, top=.85, wspace=.50)
    saved = {"heldout_receipt_sha256": digest(source), "fitting": {}}
    bones = (("release", "Release Edge", "#175f8a"), ("sft-g2", "G2 Edge", "#b95129"))
    for index, (bone, label, color) in enumerate(bones):
        gaps, files = native_copy_gaps(bone)
        tail = 100 * np.greater(gaps[:, :, None], levels).mean(axis=(0, 1))
        left.step(levels, tail, where="post", color=color, linewidth=1.9,
                  linestyle="-" if index == 0 else "--", label=label)
        saved["fitting"][bone] = {"thresholds_pp": levels.tolist(), "fraction_above_percent": tail.tolist(),
                                  "mean_unavoidable_regret_pp": float(gaps.mean()), "labels": files}
        for j, (key, marker) in enumerate((("action_effect_native", "o"), ("action_effect_soft", "s"))):
            for k, protocol in enumerate(("v1", "v2")):
                y = 3 - index * 2 - j + (-.12 if k == 0 else .12)
                entry = confirmation["by_backbone"][bone][protocol][key]
                value = entry["mean_pp"]
                lower, upper = entry["ci95"]
                right.errorbar(value, y, xerr=np.array([[value-lower], [upper-value]]), fmt=marker,
                               mfc="white" if k == 0 else color, mec=color, color=color, ms=4.5,
                               elinewidth=1.25, capsize=2)
    left.set(xlabel="Unavoidable loss threshold (v2 points)", ylabel="Scenes above threshold (%)",
             xlim=(0, 50), ylim=(0, None), title="(a) Copying exact teacher returns")
    left.legend(frameon=False, fontsize=8)
    right.axvline(0, color=".5", lw=.8, ls=":")
    right.set(yticks=[3, 2, 1, 0], yticklabels=["Release · native", "Release · soft", "G2 · native", "G2 · soft"],
              xlabel="Gain from scoring the student action (points)", xlim=(-1.5, 8.5),
              ylim=(-.55, 3.55), title="(b) Held-out driving after training")
    right.plot([], [], "o", ms=4, mec=".25", mfc="white", label="v1")
    right.plot([], [], "o", ms=4, mec=".25", mfc=".25", label="v2")
    right.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2, borderaxespad=0,
                 columnspacing=.8, handletextpad=.2)
    for axis in (left, right):
        axis.grid(axis="y" if axis is left else "x", color=".91", linewidth=.55)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8)
        axis.title.set_fontsize(9)
    fig.savefig(TASK / "paper/figures/scoring-current-actions.pdf", metadata={"CreationDate": None})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evidence.json").write_text(json.dumps(saved, indent=2) + "\n")
    for key, values in saved["fitting"].items():
        print(key, "share above 0/5/10/25, percent", [round(values["fraction_above_percent"][i], 2) for i in [0,5,10,25]],
              "mean", round(values["mean_unavoidable_regret_pp"], 3))


if __name__ == "__main__":
    main()
