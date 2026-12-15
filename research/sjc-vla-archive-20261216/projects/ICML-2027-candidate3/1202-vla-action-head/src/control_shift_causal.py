"""TRAIN-only diagnostic that isolates shifts to action tracking from the reference and human."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic

import clean_bank as bank
import clean_bank_score as scorer
from clean_bank import score
from control_shift import ROOT, EVIDENCE, SHIFTS, set_controller
import numpy as np


METRICS = scorer.V2_FIELDS
MODES = ("default", "slow-steering_action_only", "slow-steering_full", "slow-longitudinal_action_only", "slow-longitudinal_full")
MIN_SCORE_GAP = 1e-12


class ActionOnlyExecution:
    """Preserve reference and human tracking while replacing candidate tracking."""

    def __init__(self, default, shifted):
        self.default = default
        self.shifted = shifted
        self.proposal_sampling = default.proposal_sampling

    def simulate_proposals(self, states, ego):
        n = len(states)
        if n == 1:  # The second call of official singleton scoring simulates only the human.
            return self.default.simulate_proposals(states, ego)
        if n not in (2, bank.K + 1, bank.K + 2):
            raise ValueError(f"Unrecognized native reference/candidate roster: {n}")
        candidate_end = n - 1 if n == bank.K + 2 else n
        lifted = self.shifted.simulate_proposals(states[1:candidate_end], ego)
        default_indices = [0, n - 1] if candidate_end < n else [0]
        anchors = self.default.simulate_proposals(states[default_indices], ego)
        return np.concatenate((anchors[:1], lifted, anchors[1:]), axis=0)


class ReferenceProbe:
    """Read raw reference fields before the human pass overwrites scorer internals."""

    def __init__(self, instance):
        self.instance = instance
        self.reset()

    def __getattr__(self, key):
        return getattr(self.instance, key)

    def reset(self):
        self.reference = None
        self.override = np.zeros(len(METRICS) - 1, dtype=bool)

    def score_proposals(self, states, *args):
        output = self.instance.score_proposals(states, *args)
        if len(states) > 1:
            progress = float(self.instance._progress_raw[0])
            gate = float(self.instance._multi_metrics[:, 0].prod())
            self.reference = np.array([progress, gate, progress * gate])
        else:
            self.override = np.array([output[0].at[0, metric] == 0 for metric in METRICS[:-1]], dtype=bool)
        return output


def initialize():
    global engines, probe
    score.initialize("v2.2", "TRAIN", bank.INTERVAL, ROOT / "runtime")
    with np.load(bank.ROOT / "BANK.npz", allow_pickle=False) as source:
        scorer.poses = source["poses"].astype(np.float64)
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    baseline = score.simulator
    engines = [baseline]
    for constants in SHIFTS.values():
        shifted = PDMSimulator(score.sampling)
        set_controller(shifted, constants)
        engines.extend([ActionOnlyExecution(baseline, shifted), shifted])
    probe = ReferenceProbe(score.scorer)
    score.scorer = probe


def study(row):
    token, (log, path), ids = row
    values, references, overrides, errors = [], [], [], []
    for mode, simulator in zip(MODES, engines, strict=True):
        probe.reset()
        score.simulator = simulator
        cache = score.load_cache(path)
        score.verify_cache_identity(cache, "v2.2", log, token)
        value = scorer.vectorized_labels(cache, ids, "v2.2")
        values.append(value)
        references.append(probe.reference.copy())
        overrides.append(probe.override.copy())
        if mode.endswith("action_only"):
            i = int.from_bytes(bank.hash_key(token)[:8], "little") % bank.K
            probe.reset()
            fresh = score.load_cache(path)
            individual = scorer.native_labels(fresh, ids[i], "v2.2", "TRAIN", log, token)
            np.testing.assert_allclose(value[i], individual, rtol=0, atol=1e-10, err_msg=token + "/" + mode)
            np.testing.assert_array_equal(references[-1], probe.reference)
            np.testing.assert_array_equal(overrides[-1], probe.override)
            errors.append(float(np.abs(value[i] - individual).max()))
    for i in (1, 3):
        np.testing.assert_array_equal(references[i], references[0])
        np.testing.assert_array_equal(overrides[i], overrides[0])
    return np.stack(values), np.stack(references), np.stack(overrides), errors


def ranking(old, new):
    options = np.triu_indices(old.shape[1], k=1)
    a = old[:, options[0]] - old[:, options[1]]
    b = new[:, options[0]] - new[:, options[1]]
    az, bz = np.abs(a) <= MIN_SCORE_GAP, np.abs(b) <= MIN_SCORE_GAP
    eligible = (~az & ~bz).sum(axis=1)
    reversals = ((~az & ~bz) & (np.sign(a) != np.sign(b))).sum(axis=1)
    atop = old >= old.max(axis=1)[:, None] - MIN_SCORE_GAP
    btop = new >= new.max(axis=1)[:, None] - MIN_SCORE_GAP
    return np.stack((eligible, reversals, (az ^ bz).sum(axis=1), (~(atop == btop).all(axis=1)).astype(int),
                     ((atop & btop).any(axis=1)).astype(int)), axis=-1)


def descriptive(metrics, reference, override):
    names = ("eligible_strict_pairs", "strict_pair_reversals", "tie_changed_pairs", "top_set_changed", "top_set_overlap")
    comparisons, records = [], []
    for first, second in ((0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)):
        values = ranking(metrics[:, first, :, -1], metrics[:, second, :, -1])
        key = f"{MODES[first]}__to__{MODES[second]}"
        changed = override[:, first] != override[:, second]
        delta = reference[:, second] - reference[:, first]
        totals = {name: int(values[:, j].sum()) for j, name in enumerate(names)}
        comparisons.append(key)
        records.append({"comparison": key, **totals,
                        "strict_pair_reversal_fraction": float(totals["strict_pair_reversals"] / max(totals["eligible_strict_pairs"], 1)),
                        "scene_count_override_changes": int(changed.any(axis=1).sum()),
                        "field_override_changes": dict(zip(METRICS[:-1], changed.sum(axis=0).tolist(), strict=True)),
                        "reference_raw_progress_m_MAE": float(np.abs(delta[:, 0]).mean()),
                        "reference_raw_gate_changed": int(np.count_nonzero(delta[:, 1])),
                        "reference_masked_progress_m_MAE": float(np.abs(delta[:, 2]).mean()),
                        "reference_masked_progress_changed": int(np.count_nonzero(np.abs(delta[:, 2]) > MIN_SCORE_GAP)),
                        "single_action_value_MAE": float(np.abs(metrics[:, first, :, -1] - metrics[:, second, :, -1]).mean()),
                        "per_scene": values})
    by_mode = [dict(mode=mode, mean_reference_raw_progress_m=float(reference[:, i, 0].mean()),
                    mean_reference_masked_r_m=float(reference[:, i, 2].mean()),
                    mean_reference_raw_gate=float(reference[:, i, 1].mean()),
                    human_override_per_field=dict(zip(METRICS[:-1], override[:, i].sum(axis=0).tolist(), strict=True)))
               for i, mode in enumerate(MODES)]
    return names, comparisons, records, by_mode


def main(args):
    if args.workers < 1:
        raise ValueError("At least one CPU worker")
    start = monotonic()
    directory = EVIDENCE / f"causal-train-{args.scenes}"
    directory.mkdir(parents=True, exist_ok=True)
    data = score.read(bank.DATA)
    train = [data["rows"][i] for i in data["indices"]["TRAIN"]]
    panel = bank.stratified(train, args.scenes)
    tokens = [r["token"] for r in panel]
    pilot = score.read(bank.ROOT / "TRAIN-pilot.json")["tokens"]
    if tokens[:20] != pilot or len(set(tokens)) != args.scenes:
        raise ValueError("Causal panel must extend the original TRAIN pilot")
    ref, _, source = score.population("TRAIN", "v2.2")
    choice_path = bank.ROOT / "TRAIN-candidates.npz"
    with np.load(choice_path, allow_pickle=False) as selection:
        ix = {t: i for i, t in enumerate(selection["token"].tolist())}
        ids = selection["candidate_ids"][[ix[t] for t in tokens]]
    jobs = [(t, ref[t], row_ids) for t, row_ids in zip(tokens, ids, strict=True)]
    frozen = {"split": "TRAIN", "seed": bank.SEED, "tokens": tokens, "session": [r["session"] for r in panel],
              "original_pilot": 20, "new_cases": args.scenes - 20, "source_sha256": score.digest(source),
              "codebook_sha256": score.digest(bank.ROOT / "BANK.npz"), "candidate_file_sha256": score.digest(choice_path),
              "source_code_sha256": score.digest(Path(__file__)), "modes": MODES, "tie_tolerance": MIN_SCORE_GAP}
    score.dump(directory / "panel.json", frozen)
    if args.workers == 1:
        initialize()
        output = list(map(study, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=initialize) as pool:
            output = []
            for i, row in enumerate(pool.map(study, jobs, chunksize=2), 1):
                output.append(row)
                if i % 16 == 0 or i == len(jobs):
                    print(f"Causal TRAIN panel {i}/{len(jobs)} scenes", flush=True)
    values, reference, override, errors = map(np.stack, zip(*output, strict=True))
    for mode, prior in ((0, bank.ROOT / "v2-pilot"), (2, ROOT / "slow-steering/TRAIN-pilot"),
                        (4, ROOT / "slow-longitudinal/TRAIN-pilot")):
        np.testing.assert_array_equal(np.load(prior / "token.npy", allow_pickle=False), np.array(tokens[:20]))
        np.testing.assert_array_equal(np.load(prior / "candidate_ids.npy", allow_pickle=False), ids[:20])
        np.testing.assert_array_equal(np.load(prior / "metrics.npy", allow_pickle=False), values[:20, mode])
    names, comparisons, records, by_mode = descriptive(values, reference, override)
    per_scene = np.stack([r.pop("per_scene") for r in records], axis=1)
    bank.save_npz(directory / "diagnostic.npz", token=tokens, session=frozen["session"], candidate_ids=ids,
                  metrics=values, metric_names=METRICS, reference=reference,
                  reference_columns=["raw_progress_m", "raw_gate", "masked_r_m"], human_override=override,
                  modes=MODES, ranking=per_scene, ranking_columns=names, comparisons=comparisons)
    summary = {"status": "PASS", "scenes": len(tokens), "recordings": len(set(frozen["session"])),
               "condition": "TRAIN-only label diagnostic", "same_commands_and_tokens": True,
               "verified_independent_action_only_labels": int(errors.size), "max_native_abs_error": float(errors.max()),
               "prior_default_and_full_20_policies_bitwise_equal": True, "action_only_reference_and_human_reused": True,
               "label_artifact_sha256": score.digest(directory / "diagnostic.npz"),
               "elapsed_seconds": monotonic() - start, "comparisons": records, "reference_and_human_by_mode": by_mode}
    score.dump(directory / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, choices=(20, 148), default=20)
    parser.add_argument("--workers", type=int, default=2)
    main(parser.parse_args())
