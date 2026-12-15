"""Select on TRAIN validation and assess frozen opportunity policies on TRAIN holdout."""

import argparse
from dataclasses import dataclass
import errno
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from uuid import uuid4

import numpy as np


TASK = Path(__file__).resolve().parents[1]
RUNS = TASK / "runs/opportunity-pilot-v1"
RECIPES = ("all", "all_focused", "direct", "direct_focused")
ALL_READOUTS = ("direct", "free", "joint", "hist", "independent", "plugin", "survival")
TRAIN_SEEDS = (1202, 1203, 1204, 1205)
ALPHAS = (0.0, 0.01, 0.025, 0.05)
VERSIONS = ("v1.1", "v2.2_noEC")
PARTITIONS = {"val": (768, 12), "hold": (1280, 22)}
CANDIDATES = 64
STAGE = "TRAIN-only, independent source recordings; one shared action per observation and seed"
NATIVE_AXIS = dict(zip(VERSIONS, (0, 1), strict=True))
NATIVE_REFERENCE = {"lambda": 1.0, "reference_threshold_m": 5.0}
LAMBDA_DIAGNOSTIC = (0.65, 1.6)
THRESHOLDS_DIAGNOSTIC = (2.0, 5.0, 10.0)
SAFETY_WEIGHT = np.array([5 / 12, 5 / 14], dtype=np.float64)
PILOT_PANEL = TASK / "cache/opportunity/pilot-panel.json"
TRANSIENT_IO = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def digest(data):
    return sha256(data).hexdigest()


def read_bytes(path):
    for attempt in range(5):
        try:
            return path.read_bytes()
        except OSError as error:
            if error.errno not in TRANSIENT_IO or attempt == 4:
                raise
            sleep(.125 * 2 ** attempt)


def serialized(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def publish(path, payload):
    if not path.resolve().is_relative_to(TASK):
        raise ValueError("Keep analysis products within the task package")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_bytes(serialized(payload))
        os.link(temp, path)  # An existing freeze or assessment must keep its original bytes.
    finally:
        temp.unlink(missing_ok=True)


def data_root(path):
    root = path.resolve()
    if not root.is_relative_to(TASK) or not root.is_dir():
        raise ValueError("Expected the task-local frozen TRAIN pilot runs")
    return root


@dataclass(frozen=True)
class Data:
    token: np.ndarray
    session: np.ndarray
    ids: np.ndarray
    actual: np.ndarray
    D: np.ndarray
    G: np.ndarray
    raw_gate: np.ndarray
    R: np.ndarray

    @property
    def metadata(self):
        return {"scenes": len(self.token), "source_recordings": len(set(self.session.tolist()))}


def load(root, partition, fixture=False):
    if partition not in PARTITIONS:
        raise ValueError("Only the registered TRAIN pilot validation and holdout panels are supported")
    shared = None
    runs, receipts = {}, []
    for recipe in RECIPES:
        required_readouts = ALL_READOUTS if recipe.startswith("all") else ("direct",)
        for seed in TRAIN_SEEDS:
            path = root / f"{recipe}-s{seed}" / f"{partition}.npz"
            if path.resolve() != path:
                raise ValueError(f"Expected a direct {partition} file within the named run: {path}")
            binary = read_bytes(path)
            receipts.append({"path": str(path), "sha256": digest(binary), "recipe": recipe, "seed": seed})
            with np.load(BytesIO(binary), allow_pickle=False) as f:
                token, session, ids, readout = [f[k] for k in ("token", "session", "ids", "readout")]
                n = len(token)
                if (token.shape != (n,) or session.shape != (n,) or token.dtype.kind not in "US" or
                        session.dtype.kind not in "US" or len(np.unique(token)) != n or n < 1):
                    raise ValueError(f"Malformed token/session identity at {path}")
                if not fixture and (n, len(np.unique(session))) != PARTITIONS[partition]:
                    raise ValueError(f"Wrong size or recording structure for frozen {partition} at {path}")
                if np.any(token.astype(str) == "") or np.any(session.astype(str) == ""):
                    raise ValueError(f"Empty scene identity at {path}")
                if (ids.shape != (n, CANDIDATES) or ids.dtype.kind not in "iu" or np.any(ids < 0) or
                        np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)):
                    raise ValueError(f"Invalid or duplicated physical candidate IDs at {path}")
                if readout.ndim != 1 or readout.dtype.kind not in "US" or len(readout) != len(required_readouts) or (
                        set(readout.astype(str)) != set(required_readouts)):
                    raise ValueError(f"Changed recipe readouts at {path}")
                keys = ("values", "logprior", "actual", "D", "G", "raw_gate", "R")
                values, prior, actual, d, gate, raw_gate, reference = (f[k] for k in keys)
                n2 = (n, CANDIDATES, len(VERSIONS))
                if (values.shape != (n, len(required_readouts), CANDIDATES, len(VERSIONS)) or prior.shape != (n, CANDIDATES) or
                        any(a.shape != n2 for a in (actual, d, gate, raw_gate)) or reference.shape != (n, len(VERSIONS)) or
                        any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (values, actual, d, gate, raw_gate, reference)) or
                        prior.dtype.kind != "f" or np.isnan(prior).any() or np.isposinf(prior).any() or not np.isfinite(prior).any(axis=1).all()):
                    raise ValueError(f"Invalid numeric data or NAVSIM score dimensions at {path}")
                if (any((a < 0).any() or (a > 1).any() for a in (actual, gate, raw_gate)) or (d < 0).any() or (reference < 0).any() or
                        not np.array_equal(gate[..., 0], raw_gate[..., 0]) or (gate[..., 1] < raw_gate[..., 1]).any()):
                    raise ValueError(f"Invalid native score, raw or filtered gate, or physical distance at {path}")
                order = np.argsort(token, kind="stable")
                data = Data(token[order].astype(str), session[order].astype(str), ids[order], actual[order], d[order],
                            gate[order], raw_gate[order], reference[order])
                if shared is None:
                    shared = data
                elif any(not np.array_equal(getattr(data, field), getattr(shared, field)) for field in Data.__dataclass_fields__):
                    raise ValueError(f"Publication changed common menu, native truth, or recording membership at {path}")
                runs[(recipe, seed)] = ({name: values[order, k] for k, name in enumerate(readout.astype(str))}, prior[order])
    return shared, runs, receipts


def row_pick(array, index):
    return array[np.arange(array.shape[0]), index]


def predict(values, prior, alpha):
    # Choose one common physical action for both original native protocols.
    average = values.mean(axis=-1, dtype=np.float64)
    if alpha:
        average = average + alpha * prior.astype(np.float64)
    return np.argmax(average, axis=-1)


def evaluate_action(runs, config):
    recipe, family, alpha = (config[k] for k in ("recipe", "readout", "alpha"))
    return np.stack([predict(runs[(recipe, seed)][0][family], runs[(recipe, seed)][1], alpha) for seed in TRAIN_SEEDS])


def prior_action(runs):
    return np.stack([np.argmax(runs[("direct", seed)][1], axis=-1) for seed in TRAIN_SEEDS])


def native_scores(data, actions):
    return np.stack([row_pick(data.actual, chosen) for chosen in actions]).astype(np.float64)


def rank_scores(data, runs):
    base = native_scores(data, prior_action(runs)).mean(axis=(0, 1))
    table = []
    for recipe in RECIPES:
        for family in (ALL_READOUTS if recipe.startswith("all") else ("direct",)):
            for alpha in ALPHAS:
                config = {"recipe": recipe, "readout": family, "alpha": alpha}
                measure = native_scores(data, evaluate_action(runs, config))
                seeds = measure.mean(axis=1)
                avg = seeds.mean(axis=0)
                table.append(config | {"native_mean": float(avg.mean()), "native_by_version": avg.tolist(),
                                       "native_by_seed": seeds.tolist(), "balanced_gain": float((avg - base).min())})
    expected = 2 * (len(ALL_READOUTS) + 1) * len(ALPHAS)
    if len(table) != expected:
        raise ValueError("Unexpected selection search budget")

    def select_winners(metric):
        ranking = sorted(table, key=lambda p: (-p[metric], p["readout"], p["recipe"], p["alpha"]))
        winners = {name: next(p for p in ranking if p["readout"] == name) for name in ALL_READOUTS}
        control = next(p for p in ranking if p["readout"] != "joint")
        return {"method": winners["joint"], "strongest_control": control, "each_readout": winners}

    return table, select_winners("native_mean"), select_winners("balanced_gain"), base.tolist()


def config():
    return {"protocol": STAGE, "versions": list(VERSIONS), "candidate_count": CANDIDATES, "seeds": list(TRAIN_SEEDS),
            "recipes": list(RECIPES), "readouts": list(ALL_READOUTS), "alpha": list(ALPHAS), "native_threshold": NATIVE_REFERENCE,
            "score_tie": "lexical readout, then lexical recipe, then lower alpha",
            "action_tie": "first candidate slot in the shared recorded menu",
            "balanced": "maximum of the smaller validation gain over the fixed behavior-prior baseline across the two native versions",
            "default_action": "argmax of logprior from the direct recipe, separately per fixed training seed",
            "gate_threshold_points": {"minimum_mean_delta": .35, "ci_lower_strictly_above": 0, "minimum_per_version": -.10}}


def decision(root, fixture=False):
    data, runs, refs = load(root, "val", fixture)
    table, primary, balanced, baseline = rank_scores(data, runs)
    content = {"status": "FROZEN_VAL_ONLY", "schema": 1, "method_code_sha256": digest(Path(__file__).read_bytes()),
               "root": str(root), "validation": data.metadata, "inputs": refs, "selection_definition": config(),
               "selection": {"primary": primary, "balanced_sensitivity": balanced}, "search_table": table,
               "validation_default_prior_by_version": baseline}
    return content | {"fingerprint": digest(serialized(content))}, data


class RecordingBootstrap:
    def __init__(self, session, draws, seed):
        self.sessions, self.index = np.unique(session, return_inverse=True)
        self.sample = np.random.default_rng(seed).integers(len(self.sessions), size=(draws, len(self.sessions)))

    def paired(self, method, control, mask=None):
        mask = np.ones(len(self.index), dtype=bool) if mask is None else mask
        if not mask.any():
            return {"scenes": 0, "source_recordings": 0, "difference": None, "ci95": None}
        x, y = method[:, mask], control[:, mask]
        delta = x.mean(axis=0) - y.mean(axis=0)
        weights = np.bincount(self.index[mask], minlength=len(self.sessions))
        sums = np.bincount(self.index[mask], weights=delta, minlength=len(self.sessions))
        denominator = weights[self.sample].sum(axis=1)
        valid = denominator > 0
        boot = sums[self.sample].sum(axis=1)[valid] / denominator[valid]
        return {"method": float(x.mean()), "comparison": float(y.mean()), "difference": float(delta.mean()),
                "ci95": np.quantile(boot, (.025, .975)).tolist() if boot.size else None,
                "by_seed_difference": (x.mean(axis=1) - y.mean(axis=1)).tolist(), "scenes": int(mask.sum()),
                "source_recordings": int(np.count_nonzero(weights)), "valid_bootstrap_draws": int(valid.sum())}


def opportunity_curve(d, raw_gate, gate, reference, level, cutoff):
    # Native denominator uses gated candidate progress in v1.1 and raw candidate progress in v2.2.
    numerator = np.stack((raw_gate[..., 0] * d[..., 0], d[..., 1]), axis=-1)
    ratio = np.ones_like(numerator, dtype=np.float64)
    np.divide(numerator, level * reference, out=ratio, where=reference > cutoff)
    return gate * np.minimum(ratio, 1)


def measurements(data, actions):
    def select(array):
        return np.stack([row_pick(array, chosen) for chosen in actions]).astype(np.float64)

    d, gate, raw = [select(a) for a in (data.D, data.G, data.raw_gate)]
    return {"native": native_scores(data, actions), "raw_gate": raw, "raw_full_gate": (raw == 1).astype(float),
            "raw_zero_gate": (raw == 0).astype(float), "filtered_gate": gate,
            "filtered_full_gate": (gate == 1).astype(float), "filtered_zero_gate": (gate == 0).astype(float),
            "human_gate_increase": (gate > raw).astype(float), "D_m": d, "G_times_D_m": gate * d,
            "raw_gate_times_D_m": raw * d, "raw_full_gate_D_m": (raw == 1) * d}


def compare_actions(data, method, control, boot, diagnostics=False):
    model, base = [measurements(data, actions) for actions in (method, control)]
    tests = {name: {"native_average": boot.paired(a.mean(axis=-1), base[name].mean(axis=-1)),
                    **{version: boot.paired(a[..., i], base[name][..., i]) for i, version in enumerate(VERSIONS)}}
             for name, a in model.items()}
    changed = method != control
    tests["actions"] = {"switched_fraction": float(changed.mean()), "switched_by_seed": changed.mean(axis=1).tolist(),
                        "common_reference_threshold": NATIVE_REFERENCE}
    if not diagnostics:
        return tests
    reference = data.R
    strata = {"R_zero": reference == 0, "R_gt0_le5": (reference > 0) & (reference <= 5),
              "R_gt5_le10": (reference > 5) & (reference <= 10), "R_gt10": reference > 10}
    stratified = {}
    for band, selection in strata.items():
        stratified[band] = {}
        for i, version in enumerate(VERSIONS):
            mask = selection[:, i]
            stratified[band][version] = {"reference_mean_m": float(reference[mask, i].mean()) if mask.any() else None,
                **{field: boot.paired(model[field][..., i], base[field][..., i], mask) for field in
                   ("native", "D_m", "G_times_D_m", "raw_gate_times_D_m", "raw_full_gate", "filtered_gate")}}
    jointly = (reference > 10).all(axis=1)
    stratified["both_R_gt10"] = {field: boot.paired(model[field].mean(axis=-1), base[field].mean(axis=-1), jointly)
                                for field in ("native", "D_m", "G_times_D_m", "raw_gate_times_D_m", "raw_full_gate")}
    tests["actual_reference_opportunity"] = stratified
    default_curves = [opportunity_curve(x["D_m"], x["raw_gate"], x["filtered_gate"], reference, 1, 5) for x in (model, base)]
    curves = []
    for level in LAMBDA_DIAGNOSTIC:
        for cutoff in THRESHOLDS_DIAGNOSTIC:
            measures = []
            for x, original in zip((model, base), default_curves, strict=True):
                current = opportunity_curve(x["D_m"], x["raw_gate"], x["filtered_gate"], reference, level, cutoff)
                measures.append(x["native"] + SAFETY_WEIGHT * (current - original))
            a, b = measures
            curves.append({"lambda": level, "reference_threshold_m": cutoff, "frozen_actions": True,
                           "native_weighted_reference_counterfactual": {
                               version: boot.paired(a[..., i], b[..., i]) for i, version in enumerate(VERSIONS)}})
    tests["reference_diagnostics"] = curves
    return tests


def gate_result(paired):
    main = paired["native"]["native_average"]
    delta = {version: paired["native"][version]["difference"] * 100 for version in VERSIONS}
    delta_points, ci_points = main["difference"] * 100, [value * 100 for value in main["ci95"]]
    tests = {"joint_mean_at_least_0_35": delta_points >= .35, "joint_ci_lower_above_zero": ci_points[0] > 0,
             "neither_version_lower_by_more_than_0_10": min(delta.values()) >= -.10}
    return {"pass": all(tests.values()), "criteria": tests, "native_average_difference_points": delta_points,
            "native_average_ci95_points": ci_points, "native_by_version_difference_points": delta}


def check_population(data, panel, partition):
    expected = {row["token"]: row["source"] for row in panel["rows"] if row["part"] == partition}
    if expected != dict(zip(data.token.tolist(), data.session.tolist(), strict=True)):
        raise ValueError(f"Published {partition} differs from the registered TRAIN pilot population")


def action_receipt(data, actions):
    return [digest(np.asarray(row_pick(data.ids, selected), dtype="<i8").tobytes()) for selected in actions]


def assess(selection_path, given_fingerprint, draws, seed, fixture=False):
    saved = json.loads(read_bytes(selection_path))
    canonical = dict(saved)
    saved_fingerprint = canonical.pop("fingerprint")
    if saved_fingerprint != given_fingerprint or digest(serialized(canonical)) != given_fingerprint:
        raise ValueError("Frozen validation selection fingerprint mismatch; holdout remains unopened")
    live, val = decision(data_root(Path(saved["root"])), fixture)
    if serialized(live) != serialized(saved):
        raise ValueError("Validation input, implementation, or selected policy changed; holdout remains unopened")
    roster = None
    if not fixture:
        panel_content = read_bytes(PILOT_PANEL)
        panel = json.loads(panel_content)
        check_population(val, panel, "val")
        roster = {"path": str(PILOT_PANEL), "sha256": digest(panel_content)}
    data, runs, receipts = load(Path(saved["root"]), "hold", fixture)
    if not fixture:
        check_population(data, panel, "hold")
    if set(data.token.tolist()) & set(val.token.tolist()) or set(data.session.tolist()) & set(val.session.tolist()):
        raise ValueError("Validation and assessment recording membership overlap")
    boot = RecordingBootstrap(data.session, draws, seed)
    elected = saved["selection"]
    primary = elected["primary"]
    method, control = [evaluate_action(runs, primary[role]) for role in ("method", "strongest_control")]
    result = compare_actions(data, method, control, boot, diagnostics=True)
    default = prior_action(runs)
    oracle = np.broadcast_to(np.argmax(data.actual.mean(axis=-1, dtype=np.float64), axis=-1), method.shape)
    each = {family: compare_actions(data, evaluate_action(runs, spec), control, boot)
            for family, spec in primary["each_readout"].items()}
    balanced = elected["balanced_sensitivity"]
    balanced_method, balanced_control = [evaluate_action(runs, balanced[role]) for role in ("method", "strongest_control")]
    return {"status": "PASS_FROZEN_ASSESSMENT", "scope": STAGE, "selection_fingerprint": given_fingerprint,
            "holdout": data.metadata, "holdout_files": receipts, "registered_panel": roster,
            "units": {"native": "fraction", "rates": "fraction", "distance": "meters"},
            "versions": list(VERSIONS), "equal_fixed_training_seeds": list(TRAIN_SEEDS),
            "bootstrap": {"unit": "source recording", "draws": draws, "seed": seed, "paired_shared_draws": True},
            "selected": elected, "primary": result, "expansion_gate": gate_result(result),
            "each_validation_selected_readout_vs_frozen_control": each,
            "method_vs_fixed_behavior_prior": compare_actions(data, method, default, boot),
            "control_vs_fixed_behavior_prior": compare_actions(data, control, default, boot),
            "shared_native_menu_oracle_vs_control": compare_actions(data, oracle, control, boot),
            "score_balanced_sensitivity": compare_actions(data, balanced_method, balanced_control, boot),
            "native_action_agreement": {"method_and_control": float(np.mean(method == control)),
                                        "method_and_prior": float(np.mean(method == default)),
                                        "method_and_common_oracle": float(np.mean(method == oracle))},
            "chosen_physical_action_ids": {"order": "lexical token order, one hash per training seed",
                                            "tokens_sha256": digest(serialized(data.token.tolist())),
                                            "method_sha256": action_receipt(data, method), "control_sha256": action_receipt(data, control),
                                            "behavior_prior_sha256": action_receipt(data, default), "oracle_sha256": action_receipt(data, oracle)},
            "reported_safety_fields": "native raw and filtered gate products; gate exposure is distinct from severity-specific collision or off-road labels",
            "reference_interpretation": "R is the gated PDM reference progress in meters; diagnostics hold executed actions and physical states fixed"}


def write_fixture(root, part, n, records):
    rng = np.random.default_rng(900 if part == "val" else 901)
    token = np.array([f"{part}-{i:03d}" for i in range(n)])
    session = np.array([f"{part}-recording-{i % records}" for i in range(n)])
    ids = np.tile(np.arange(CANDIDATES), (n, 1))
    shape = (n, CANDIDATES, len(VERSIONS))
    raw_gate = rng.choice([0.0, .5, 1.0], size=shape)
    gate = raw_gate.copy()
    gate[:, ::5, 1] = 1.0
    d = rng.uniform(0, 60, size=shape)
    reference = rng.choice([0.0, 4.0, 5.0, 7., 10.0, 35.0], size=(n, len(VERSIONS)))
    actual = gate * (.2 + .7 * rng.random(size=shape))
    for recipe in RECIPES:
        names = ALL_READOUTS if recipe.startswith("all") else ("direct",)
        for seed in TRAIN_SEEDS:
            path = root / f"{recipe}-s{seed}"
            path.mkdir(exist_ok=True)
            values = np.stack([actual + rng.normal(0, 0.4 if name != "joint" else 0.025, size=shape) for name in names], axis=1)
            np.savez(path / f"{part}.npz", token=token, session=session, ids=ids, readout=names, values=values,
                     logprior=rng.normal(0, 1, (n, CANDIDATES)), actual=actual, D=d, G=gate, raw_gate=raw_gate, R=reference)


def check():
    with TemporaryDirectory(prefix=".opportunity-results-check-", dir=TASK / "cache") as directory:
        root = Path(directory)
        write_fixture(root, "val", 10, 3)
        chosen, _ = decision(root, fixture=True)
        assert chosen["selection"]["primary"]["method"]["readout"] == "joint"
        selected = root / "frozen.json"
        publish(selected, chosen)
        try:
            assess(selected, "invalid-fingerprint", 200, 20261202, fixture=True)
        except ValueError as error:
            assert "fingerprint mismatch" in str(error)
        else:
            raise AssertionError("Accepted invalid validation fingerprint")
        val_path = root / f"{RECIPES[0]}-s{TRAIN_SEEDS[0]}/val.npz"
        original = val_path.read_bytes()
        val_path.write_bytes(original + b"fingerprint-check")
        try:
            assess(selected, chosen["fingerprint"], 200, 20261202, fixture=True)
        except ValueError as error:
            assert "Validation input" in str(error)
        else:
            raise AssertionError("Accepted changed validation bytes")
        val_path.write_bytes(original)
        write_fixture(root, "hold", 13, 4)
        result = assess(selected, chosen["fingerprint"], 200, 20261202, fixture=True)
        assert result["status"] == "PASS_FROZEN_ASSESSMENT" and result["holdout"]["scenes"] == 13
        assert set(result["primary"]["actual_reference_opportunity"]) >= {"R_gt10", "both_R_gt10"}
        assert len(chosen["inputs"]) == 16 and all(ref["path"].endswith("/val.npz") for ref in chosen["inputs"])
        assert all(ref["path"].endswith("/hold.npz") for ref in result["holdout_files"])
        expected = np.array([.2, .8])
        np.testing.assert_allclose(opportunity_curve(np.array([8., 8.]), np.array([.5, .5]), np.array([.5, 1.]),
                                                     np.array([10., 10.]), 1, 5), expected, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(opportunity_curve(np.array([0., 0.]), np.array([.5, .5]), np.array([.5, 1.]),
                                                        np.array([5., 0.]), 1, 5), [.5, 1.])
    print("PASS: val-only freeze, strict fingerprint guard, shared-action native and recording-bootstrap holdout fixture")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="phase", required=True)
    select_cli = phases.add_parser("select")
    select_cli.add_argument("--runs", type=Path, default=RUNS)
    select_cli.add_argument("--output", required=True, type=Path)
    hold_cli = phases.add_parser("assess")
    hold_cli.add_argument("--selection", required=True, type=Path)
    hold_cli.add_argument("--fingerprint", required=True)
    hold_cli.add_argument("--output", required=True, type=Path)
    hold_cli.add_argument("--draws", type=int, default=4000)
    hold_cli.add_argument("--seed", type=int, default=20261202)
    phases.add_parser("check")
    args = cli.parse_args()
    if args.phase == "select":
        selected, _ = decision(data_root(args.runs))
        publish(args.output, selected)
        print(selected["fingerprint"], flush=True)
    elif args.phase == "assess":
        if not 100 <= args.draws <= 100000 or args.output.exists() or not args.output.resolve().is_relative_to(TASK):
            cli.error("Use 100–100000 draws and a fresh assessment output within the task")
        assessment = assess(args.selection, args.fingerprint, args.draws, args.seed)
        publish(args.output, assessment)
        print(assessment["expansion_gate"], flush=True)
    else:
        check()
