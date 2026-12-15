"""Compare equal-budget natural contact supervision on a frozen, drive-disjoint test."""
import argparse
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from feedback_data import save_json
from build_motion_report import TASK, read


TRAIN = TASK / "results/natural-risk-panel"
TEST = TASK / "results/natural-risk-panel-confirm64"
GEOMETRY = TASK / "results/natural-actor-transfer"
OUT = TASK / "results/natural-sparse-student"
PLAN = TASK / "notes/natural-sparse-student.md"
PROBE = np.arange(7, 11)
TARGET = np.r_[0:7, 11:23]
CHOICES = np.r_[0, 11:23]
METHODS = ["four", "four_plus_cert", "exhaustive"] + [f"random_{j}" for j in range(8)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def index(path):
    doc = read(path)
    return {row["token"]: row for row in doc["rows"]}


def candidates(root, token):
    base_path = root / "choices" / (token + ".json")
    mix_path = root / "mixed-menu/candidates" / (token + ".json")
    image_path = root / "perception" / (token + ".json")
    case, mix, image = (read(f) for f in (base_path, mix_path, image_path))
    if mix["main_choice_source_sha256"] != digest(base_path) or case["perception_sha256"] != digest(image_path):
        raise ValueError("The submitted choices or images changed")
    actions = case["actions"] + mix["actions"]
    paths = np.array([a["submitted_trajectory"] for a in actions], dtype=np.float64)
    if paths.shape != (23, 8, 3):
        raise ValueError("Expected 23 rear-axle paths at eight scored timestamps")
    names = [a["candidate_name"] for a in actions]
    if names[0] != "original_p" or names[7:11] != ["probe_coast", "probe_plus1", "probe_minus1p5", "probe_minus3"]:
        raise ValueError("Unexpected proposal ordering")
    differ = paths[:, :, :2] - paths[0, :, :2]
    arc = np.linalg.norm(np.diff(paths[:, :, :2], axis=1, prepend=np.zeros((23,1,2))), axis=2).sum(axis=1)
    motion = np.asarray(image["speed_support_mps"], dtype=float)
    camera_ego = np.r_[np.asarray(image["static12"], dtype=float), motion]
    observations = np.broadcast_to(camera_ego, (len(paths), len(camera_ego)))
    features = np.column_stack((observations, paths[:, :, :2].reshape(23, -1), np.sin(paths[:, :, 2]),
                                np.cos(paths[:, :, 2]), differ.reshape(23, -1), arc, arc - arc[0]))
    assert np.isfinite(features).all()
    # Numerical equality is computed in the actual submitted trajectory dtype.
    fingerprints = [sha256(v.astype("<f4").tobytes()).hexdigest() for v in paths]
    return features, arc, names, fingerprints


def manifest(root):
    return [(c["query"]["token"], c["session"]) for c in read(root / "inputs.json")["cases"]]


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    true_core = index(GEOMETRY / "target-truth.json")
    true_mix = index(GEOMETRY / "mix/target-truth.json")
    cert_core = index(GEOMETRY / "blind-predictions.json")
    cert_mix = index(GEOMETRY / "mix/blind-predictions.json")
    src = manifest(TRAIN)
    assert len(src) == len(set(g for _, g in src)) == 96
    assert not set(g for _, g in src).intersection(g for _, g in manifest(TEST))
    feature_rows, outcomes = [], []
    masks = {k: [] for k in METHODS}
    for token, group in src:
        features, _, _, fingerprints = candidates(TRAIN, token)
        labels = np.asarray(true_core[token]["contact"] + true_mix[token]["contact"], dtype=int)
        assert true_core[token]["session"] == true_mix[token]["session"] == group
        weak = np.r_[cert_core[token]["predictions"]["B_fine"]["certificate"], np.zeros(4),
                     cert_mix[token]["predictions"]["B_fine"]["certificate"]]
        assert np.all((weak[weak!=0] == 1) == labels[weak!=0])
        first = np.asarray([fingerprints.index(h) == i for i, h in enumerate(fingerprints)])
        probe_mask = np.isin(np.arange(23), PROBE)
        masks["four"].append(probe_mask)
        masks["four_plus_cert"].append((probe_mask | (weak != 0)) & first)
        masks["exhaustive"].append(first)
        for j in range(8):
            seed = int.from_bytes(sha256(f"natural-sparse:{token}:{j}".encode()).digest()[:8], "little")
            ids = np.random.default_rng(seed).choice(np.flatnonzero(first), 4, replace=False)
            masks[f"random_{j}"].append(np.isin(np.arange(23), ids))
        feature_rows.append(features)
        outcomes.append(labels)
    x, y = np.stack(feature_rows), np.stack(outcomes)
    counts, models = {}, {}
    for name in METHODS:
        mask = np.stack(masks[name])
        weights = np.broadcast_to(1 / mask.sum(axis=1, keepdims=True), mask.shape)
        model = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=5, random_state=20261201, n_jobs=1)
        model.fit(x[mask], y[mask], sample_weight=weights[mask])
        counts[name] = {"labels": int(mask.sum()), "positive_labels": int(y[mask].sum()),
                        "purchased": int(mask.sum()) if name=="exhaustive" else 4*len(src)}
        models[name] = model
    model_path = OUT / "models.joblib"
    joblib.dump(models, model_path, compress=2)
    source_paths = [PLAN, Path(__file__), TRAIN / "inputs.json", TEST / "inputs.json", GEOMETRY / "target-truth.json",
                    GEOMETRY / "mix/target-truth.json", GEOMETRY / "blind-predictions.json", GEOMETRY / "mix/blind-predictions.json"]
    save_json(OUT / "training.json", {"methods": counts, "train_drives": sorted(g for _,g in src),
              "test_drives": sorted(set(g for _,g in manifest(TEST))), "model_sha256": digest(model_path),
              "sources": {str(p.relative_to(TASK)): digest(p) for p in source_paths}})


def predict():
    meta = read(OUT / "training.json")
    assert digest(OUT / "models.joblib") == meta["model_sha256"]
    models = joblib.load(OUT / "models.joblib")
    ids, groups, probabilities, lengths, input_hashes = [], [], [], [], {}
    for token, group in manifest(TEST):
        x, arc, names, _ = candidates(TEST, token)
        risk = [models[k].predict_proba(x)[:, np.where(models[k].classes_==1)[0][0]] for k in METHODS]
        ids.append(token)
        groups.append(group)
        probabilities.append(risk)
        lengths.append(arc)
        input_hashes[token] = [digest(TEST / folder / (token + ".json"))
                               for folder in ("choices", "perception", "mixed-menu/candidates")]
    risk = np.asarray(probabilities)
    arc = np.asarray(lengths)
    options = (1-risk[:,:,CHOICES])*arc[:,None,CHOICES]
    saved = OUT / "predictions.npz"
    np.savez_compressed(saved, ids=ids, groups=groups, names=names, methods=METHODS, risk=risk, arc=arc,
                        selected=CHOICES[np.argmax(options,axis=2)])
    save_json(OUT / "choices-lock.json", {"training_sha256": digest(OUT / "training.json"),
              "predictions_sha256": digest(saved), "source_input_sha256": input_hashes, "cases": len(ids)})


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("train","predict"))
    args=cli.parse_args()
    train() if args.stage=="train" else predict()
