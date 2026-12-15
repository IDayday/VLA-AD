"""Bind released baseline data and stage predictions without running held-out inference."""

import argparse
from pathlib import Path
from statistics import mean

import score
import numpy as np


COMPOSITION = score.WORKSPACE / "ICML-Drive-Composition/1202-factorial-policy"
REPLICATION = COMPOSITION / "delivery/replication"
REC_CAMERA = COMPOSITION / "results/public_recog"
DRIVOR = Path("/mnt/yehr_workspace/DrivoR/navsim/exp")
TEST_DRIVOR = DRIVOR / "navsim1_pdm_scores/drivoR_nav1/2026.07.11.09.44.39.pkl"
TRAIN_DRIVOR = DRIVOR / "navsim1_pdm_scores/drivoR_navtrain_nav1/2026.08.11.09.46.47.pkl"
TEST_DRIVOR_EVAL = DRIVOR / "ke/drivoR_nav1/07.11_09.44"
TRAIN_DRIVOR_EVAL = DRIVOR / "ke/drivoR_navtrain_nav1/08.11_09.46"
IL = score.V2 / "il_baseline"
RL_MODEL = score.WORKSPACE / "ReCogDrive/1016-rl_representation_analysis/configs/repair_final_baseline.json"
RL_RUNTIME = score.WORKSPACE / "ReCogDrive/1101-repair_selection_integration_batch11/frozen_code/r099/b11_e2e_runtime.py"


def ref(path):
    return {"path": str(path), "sha256": score.digest(path)}


def predictions_file(output, label, tokens, poses, dt):
    path = output / f"{label}.npz"
    poses = np.asarray(poses)
    if poses.shape != (len(tokens), round(4 / dt), 3) or not np.isfinite(poses).all():
        raise ValueError(f"Invalid baseline predictions for {label}")
    with path.open("wb") as stream:
        np.savez_compressed(stream, token=np.asarray(tokens), poses=poses, interval=dt,
                            coordinate_system="ego_relative_x_y_heading")
    return {"name": label, "path": str(path.resolve()), "interval": dt, "sha256": score.digest(path)}


def drivor_replay(path, tokens, output, label, expected_source):
    with path.open("rb") as stream:
        data = score.MetricCacheUnpickler(stream).load()
    if set(data) != expected_source:
        raise ValueError(f"Incorrect DrivoR source coverage at {path}")
    rows = [data[token]["trajectory"] for token in tokens]
    if any(t.trajectory_sampling.interval_length != .5 or len(t.poses) != 8 for t in rows):
        raise ValueError("DrivoR native predictions require 8 knots at 0.5 s")
    return {**predictions_file(output, label, tokens, [t.poses for t in rows], 0.5), "source": ref(path)}


def table(path, tokens, source_count, fields, allow_aggregate=False):
    import pandas as pd

    frame = pd.read_csv(path, dtype={"token": str})
    if allow_aggregate:
        frame = frame[frame.token.str.fullmatch(r"[0-9a-f]{16}", na=False)]
    if len(frame) != source_count or frame.token.nunique() != source_count:
        raise ValueError(f"Wrong score source coverage at {path}")
    subset = frame[frame.token.isin(tokens)].copy()
    if len(subset) != len(tokens) or ("valid" in subset and not subset.valid.all()):
        raise ValueError(f"Missing, duplicate, or invalid retained baseline scores from {path}")
    metrics = {name: float(subset[name].mean()) if subset[name].notna().any() else None for name in fields}
    return {"source": ref(path), "count": len(subset), "metrics": metrics,
            "counts": {name: int(subset[name].notna().sum()) for name in fields}}, subset


def clip_manifest(output, name, policies):
    score.dump(output / f"{name}.json", {"policies": [{k: row[k] for k in ("name", "path", "interval")} for row in policies]})


def summarize_test_results(evidence, test, hard, mapping):
    score.initialize("v2.2", "NAVHARD", .5, score.TASK / "cache/native/runtime")
    from navsim.planning.script.run_pdm_score import calculate_individual_mapping_scores

    results = {"NAVTEST-v1.1": {}, "NAVTEST-v2.2": {}, "NAVHARD-v2.2": {}}
    original = TEST_DRIVOR_EVAL / "2026.07.11.10.15.24.csv"
    results["NAVTEST-v1.1"]["DrivoR25e"] = table(original, set(test), len(test), score.V1_FIELDS, True)[0]
    for version, fields in ((1, score.V1_FIELDS), (2, score.V2_FIELDS)):
        label = "NAVTEST-v1.1" if version == 1 else "NAVTEST-v2.2"
        folder = REC_CAMERA / f"dlc-raw-score-v{version}"
        meta = score.read(folder / "acceptance.json")
        for name, cell in (("ReCogDrive2B-IL", "aa"), ("ReCogDrive2B-RL", "bb")):
            metrics, _ = table(folder / f"{cell}.csv.gz", set(test), len(test), fields)
            if abs(metrics["metrics"]["score"] * 100 - meta["cells"][cell]["value"]) > 1e-9:
                raise ValueError(f"Archived ReCogDrive mean disagrees with score receipt: {name}/{label}")
            results[label][name] = dict(metrics, root_seed=20261202, frontend="fresh released camera encoder",
                                        acceptance=ref(folder / "acceptance.json"))
    for arm, folder, source_model in (("IL", IL / "summary/NAVHARD", IL / "resources/MODEL.json"),
                                       ("RL", score.V2 / "summary/NAVHARD_TWO_STAGE", RL_MODEL)):
        archived = folder / "COMPLETE.json"
        metadata = score.read(archived)
        rows = []
        for row in metadata["rows"]:
            if row.get("mode", "BASE") != "BASE":
                continue
            path = Path(row["CSV"]["path"])
            metrics, frame = table(path, set(hard), len(hard), score.V2_FIELDS)
            if metrics["source"]["sha256"] != row["CSV"]["sha256"]:
                raise ValueError(f"Changed frozen NAVHARD score source: {path}")
            totals = calculate_individual_mapping_scores(frame[["token", "weight", *score.V2_FIELDS]], mapping)
            exact = dict(zip(("score", "stage_one", "stage_two"), [float(value["score"]) for value in totals], strict=True))
            for column, meta_column in (("score", "ePDMS"), ("stage_one", "stage_one"), ("stage_two", "stage_two")):
                if abs(exact[column] * 100 - row[meta_column]) > 1e-8:
                    raise ValueError(f"Official mapping replay disagrees for {path} {column}")
            rows.append({"noise": row["noise"], "source": metrics["source"], "count": len(frame), **exact,
                         "official_weighted_metrics": {name: float(totals[0][name]) for name in score.V2_FIELDS}})
        if {row["noise"] for row in rows} != set(range(5)) or len(rows) != 5:
            raise ValueError(f"Expected five fixed baseline noise draws for {arm}")
        results["NAVHARD-v2.2"][f"ReCogDrive2B-{arm}"] = {
            "root_seed": 20261008, "summary": ref(archived), "rows": rows,
            "score": mean(row["score"] for row in rows), "mapping_groups": len(mapping), "model": ref(source_model),
        }
        if arm == "RL":
            results["NAVHARD-v2.2"]["ReCogDrive2B-RL"]["base_inference_code"] = ref(score.V2 / "code/nv2_raw_inference.py")
            results["NAVHARD-v2.2"]["ReCogDrive2B-RL"]["native_runtime"] = ref(RL_RUNTIME)
    score.dump(evidence / "historical-test-outcomes.json", {"units": "fraction", "counted_results": results,
                              "unavailable_in_verified_archive": {"NAVTEST-v2.2": ["DrivoR25e historical v2 score"],
                                  "NAVHARD-v2.2": ["DrivoR25e"]},
                              "use": "frozen final comparison only"})


def main(args):
    output = score.TASK / "cache/native/baselines"
    output.mkdir(parents=True, exist_ok=True)
    evidence = score.TASK / "evidence/native/baselines"
    evidence.mkdir(parents=True, exist_ok=True)
    train, _, _ = score.population("TRAIN", "v1.1")
    tune, _, _ = score.population("TUNE", "v1.1")
    test, _, _ = score.population("TEST", "v1.1")
    hard, mapping, _ = score.population("NAVHARD", "v2.2")
    if args.summarize_test_results:
        summarize_test_results(evidence, test, hard, mapping)
        return
    panels = {label: score.read(score.TASK / f"evidence/native/tune-panels/{label}.json") for label in ("dev", "confirmation")}
    if {t for panel in panels.values() for t in panel["tokens"]} - tune.keys():
        raise ValueError("Invalid TUNE baseline panel")

    score.initialize("v1.1", "TUNE", .5, score.TASK / "cache/native/runtime")
    prepared = {}
    prepared["tune"] = [drivor_replay(TRAIN_DRIVOR, list(tune), output, "drivor-25e-tune", set(train) | set(tune))]
    clip_manifest(output, "tune-policies", prepared["tune"])
    train_history = {label: table(TRAIN_DRIVOR_EVAL / "2026.08.11.10.41.05.csv", set(panel["tokens"]),
                                  len(train)+len(tune), score.V1_FIELDS, True)[0] for label, panel in panels.items()}
    same_tune = {}
    for arm, folder in (("il", IL / "summary/TUNE"), ("rl", score.V2 / "summary/TUNE")):
        complete = score.read(folder / "COMPLETE.json")
        by_panel = {label: [] for label in panels}
        for row in complete["rows"]:
            if row.get("mode", "BASE") != "BASE":
                continue
            source = Path(row["CSV"]["path"])
            if row["CSV"]["sha256"] != score.digest(source):
                raise ValueError(f"Changed frozen original {arm.upper()} score source {source}")
            for label, panel in panels.items():
                data, _ = table(source, set(panel["tokens"]), len(tune), score.V2_FIELDS)
                by_panel[label].append(dict(data, noise=row["noise"]))
        same_tune[f"recogdrive2b_{arm}_v2.2"] = by_panel
    score.dump(evidence / "tune.json", {"units": "fraction", "prepared": prepared, "drivor_v1.1": train_history, **same_tune,
                                       "il_source_model": ref(IL / "resources/MODEL.json"), "rl_source_model": ref(RL_MODEL),
                                       "drivor_overrides": ref(TRAIN_DRIVOR_EVAL / "code/hydra/overrides.yaml"),
                                       "note": "complete-log subsets preserve archived one-stage EC"})
    if not args.stage_test_predictions:
        return
    released_pair_path = REPLICATION / "recog-camera-navtest-pairs.npz"
    original_meta = score.read(released_pair_path.with_suffix(".json"))
    if original_meta["filesha256"] != score.digest(released_pair_path):
        raise ValueError("Released ReCogDrive prediction inventory changed")
    with np.load(released_pair_path, allow_pickle=False) as released_pair:
        tokens = released_pair["token"].tolist()
        if set(tokens) != test.keys() or len(tokens) != len(test):
            raise ValueError("ReCogDrive prediction archive differs from NAVTEST")
        fresh = [{**predictions_file(output, f"recogdrive2b-{label}-camera-seed20261202", tokens, released_pair[field][:, :8], .5),
                  "source": ref(released_pair_path)} for label, field in (("il", "supervised"), ("rl", "reinforced"))]
    test_models = [drivor_replay(TEST_DRIVOR, list(test), output, "drivor-25e-test", set(test)), *fresh]
    clip_manifest(output, "navtest-policies", test_models)
    score.dump(evidence / "navtest-prediction-inventory.json", {
        "cohort": len(test), "test_policy_files": test_models, "drivor_overrides": ref(TEST_DRIVOR_EVAL / "code/hydra/overrides.yaml"),
        "recogdrive_inference_protocol": ref(REC_CAMERA / "tune-calibration/dlc-joint/TEST/protocol.json"),
        "archived_result_sources": {"drivor_v1.1": str(TEST_DRIVOR_EVAL / "2026.07.11.10.15.24.csv"),
                                    "recogdrive_v1.1": str(REC_CAMERA / "dlc-raw-score-v1/acceptance.json"),
                                    "recogdrive_v2.2": str(REC_CAMERA / "dlc-raw-score-v2/acceptance.json"),
                                    "navhard_original_il": str(IL / "summary/NAVHARD/COMPLETE.json"),
                                    "navhard_original_rl": str(score.V2 / "summary/NAVHARD_TWO_STAGE/COMPLETE.json")},
        "navhard_observations": len(hard), "navhard_mapping_groups": len(mapping),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-test-predictions", action="store_true")
    parser.add_argument("--summarize-test-results", action="store_true")
    main(parser.parse_args())
