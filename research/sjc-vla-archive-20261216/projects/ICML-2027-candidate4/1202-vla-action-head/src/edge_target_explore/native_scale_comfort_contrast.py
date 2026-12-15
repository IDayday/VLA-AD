"""Test how including cross-frame comfort changes the label-location by scale interaction."""

import json

import numpy as np

from native_label_scale import MODELS, RUN, bind, per_scene, read
from native_label_scale_repeats import SEEDS


def main():
    reference = read(RUN / "three-seeds/accepted.json")
    sample_index = None
    contribution = {}
    for seed in SEEDS:
        folder = RUN / "official" / str(seed) / "v2"
        if reference["seeds"][str(seed)]["native"]["v2"] != bind(folder / "complete.json"):
            raise ValueError("Native scores differ from the three-seed study")
        receipt = read(folder / "complete.json")
        terms = {}
        for model in MODELS:
            frame = per_scene(folder, receipt, model)
            if sample_index is None:
                sample_index = frame.index
                recordings = frame.log_name.str.rsplit("_", n=2).str[0].to_numpy()
            if not frame.index.equals(sample_index):
                raise ValueError("Policies must be scored on the same driving states")
            terms[model] = 100 * (frame.score.to_numpy() - frame.pdm_score.to_numpy())
        contribution[seed] = (terms["student-72075"] - terms["teacher-72075"]
                              - terms["student-5120"] + terms["teacher-5120"])
    effects = np.stack([contribution[seed] for seed in SEEDS])
    paired = effects.mean(axis=0)
    groups, index, counts = np.unique(recordings, return_inverse=True, return_counts=True)
    if (len(groups), len(paired)) != (44, 12146):
        raise ValueError("Incomplete recording or scene coverage")
    fits = reference["metric_pairs"]
    def interaction(name):
        return fits[name]["paired"]["alignment_by_scale_interaction"]["mean_over_three_seeds"]
    expected = interaction("v2_with_EC") - interaction("v2_without_EC")
    if abs(paired.mean() - expected) > 1e-9:
        raise ValueError("Contrast does not reconstruct the separate three-seed effects")
    rng = np.random.default_rng(271601)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    bootstrap = (weights @ np.bincount(index, weights=paired)) / (weights @ counts)
    doc = dict(study=bind(RUN / "three-seeds/accepted.json"), scenes=len(paired), recordings=len(groups),
               per_seed=dict(zip(map(str, SEEDS), effects.mean(axis=1).tolist(), strict=True)),
               mean=float(paired.mean()), recording_ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
               scope="Post-hoc paired difference in label-source by scale interactions between native aggregation with and without cross-frame comfort, conditional on these three trained seeds.")
    out = RUN / "three-seeds/paired-comfort-contrast.json"
    out.write_text(json.dumps(doc,indent=2)+"\n")
    print(doc["mean"],doc["recording_ci95"])


if __name__ == "__main__":
    main()
