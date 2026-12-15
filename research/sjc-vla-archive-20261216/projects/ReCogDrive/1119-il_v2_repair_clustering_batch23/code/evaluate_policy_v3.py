"""Recompose v2 scores from actual selected neighbouring trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np

from selected_policy_v2 import PHYSICAL, ROOT, cache_path, cache_root, native_setup, NV, progress, read, ref, save, stamp


def load_policy(cfg, selected, ids, previous, cases, pop, feedback, epoch):
    from b13_v2_metric import ec, final, raw
    from b13_v2_policy_math import compose

    terms = np.load(feedback["arrays"]["terms"], mmap_mode="r")
    edges = np.load(feedback["arrays"]["edge"], mmap_mode="r")
    idx = np.arange(len(ids))
    if cfg["bank"].split("/")[-2] == "spherical_k32":
        assert terms.shape[2] == edges.shape[1] == 5
        return compose(terms[ids], edges[ids], previous, selected)
    assert terms.shape[2] == edges.shape[1] == 1
    values = np.empty((len(ids), 5), dtype=np.float64)
    selected_terms = terms[ids, selected, 0]
    values[:, 0] = selected_terms[:, 2]
    pairs = previous >= 0
    e = edges[ids[pairs], 0, selected[pairs], selected[previous[pairs]]]
    values[pairs, 0] = selected_terms[pairs, 0] + e * (selected_terms[pairs, 1] - selected_terms[pairs, 0])
    assert np.isfinite(values[:,0]).all()
    all_delta = np.load(cfg["delta_path"], mmap_mode="r")
    cache_dir = cache_root()
    from five_noise_reuse import SphericalFeedback
    historical= SphericalFeedback(cfg)

    def load(position):
        i = int(ids[position])
        case = cases[i]
        slot = int(selected[position])
        delta = all_delta[slot] if all_delta.ndim == 2 else all_delta[i, slot]
        if not delta.any():
            records = raw(pop, case["token"])[1:5]
            return (float(records[0]["start_time"]),
                    np.array([r["ego_simulated_states"] for r in records], np.float64),
                    np.array([[final(r, v) for v in (0., 1., float("nan"))] for r in records]))
        prev=historical.record(case,slot,delta)
        if prev is not None:
            return prev[:3]
        with np.load(cache_path(i, delta, cache_dir), allow_pickle=False) as data:
            assert np.array_equal(data["noises"], [1, 2, 3, 4])
            assert str(data["token"]) == case["token"]
            return float(data["start"]), data["states"], data["terms"]

    with ThreadPoolExecutor(20) as pool:
        records = []
        for offset in range(0, len(ids), 1024):
            records.extend(pool.map(load, idx[offset:offset+1024]))
            progress(len(records), len(ids), f"B23_load_actual_selected_{pop}_E{epoch}")
        assert all(state.dtype == np.float64 for _, state, _ in records)

        def score(i):
            start, states, terms = records[i]
            if previous[i] < 0:
                return terms[:, 2]
            prior_start, prior_states, _ = records[previous[i]]
            bits = np.array([ec(dict(start_time=start, ego_simulated_states=state),
                                dict(start_time=prior_start, ego_simulated_states=prior))
                             for state, prior in zip(states, prior_states)])
            assert np.isin(bits, [0., 1.]).all()
            return terms[:, 0] + bits * (terms[:, 1] - terms[:, 0])

        for offset in range(0, len(ids), 1024):
            rows = list(pool.map(score, idx[offset:offset+1024]))
            values[offset:offset+len(rows), 1:] = rows
    assert np.isfinite(values).all()
    return values


def evaluate(config, pop, choices, output=None, allow_reference=False):
    import os
    from b13_common import npz

    begin = time.monotonic()
    cfg = read(config)
    workflow = Path(cfg["workflow_root"])
    bank = read(cfg["bank"])
    assert (bank["K"] + 1) == (cfg["K"] + 1)
    physical = read(PHYSICAL)
    cases = read(physical["cases"]["path"])["cases"]
    lookup = {c["token"]: c["global_index"] for c in cases}
    plan = read(choices)
    assert plan["population"] == pop and not plan["engineering_only"]
    ids = np.sort(np.array(read(NV / "resources/DATA.json")["indices"][pop], np.int64))
    by_row = {index: position for position, index in enumerate(ids)}
    previous = np.array([by_row[lookup[cases[i]["previous"]]] if cases[i]["previous"] else -1 for i in ids])
    base = np.array([cases[i]["base_own"] for i in ids])
    if bank["name"] == "spherical_k32":
        feedback = read(read(ROOT / "feedback/spherical_k32/reused_s0_oracle_v1/COMPLETE.json")["original_five_noise_feedback_ref"]["path"])
    else:
        feedback = read(ROOT / "feedback" / bank["name"] / "merged_v1/COMPLETE.json")
        assert feedback["bank"] == ref(cfg["bank"]) and feedback["noises"] == [0]
    if pop != "TUNE" and not allow_reference:
        e = read(workflow / "F_FROZEN_SELECTION.json")["epoch"]
        assert [r["epoch"] for r in plan["rows"]] == (sorted({e, 4}) if pop == "TEST" else [e])
    rows = []
    for row in plan["rows"]:
        with np.load(row["result"]["path"], allow_pickle=False) as data:
            assert np.array_equal(ids, data["indices"])
            selected = data["choice"]
        epoch = row["epoch"]
        values = load_policy(cfg, selected, ids, previous, cases, pop, feedback, epoch)
        target = (output or workflow / "evaluation/formal") / f"epoch{epoch}" / pop
        target.mkdir(parents=True, exist_ok=True)
        artifact = npz(target/"RESULTS.npz", indices=ids, choice=selected, selected_per_noise=values,
                       Base_per_noise=base)
        save(target / "COMPLETE.json", dict(status="PASS_B23_SELECTED_POLICY_COMPLETE",
             time=stamp(), epoch=epoch, population=pop, scenes=len(ids), no_resampled_expert=True,
             noises=list(range(5)), ePDMS=float(values.mean()), ordinary=True, single_front=True,
             max_gain_over_Base=float((values-base).mean()), delta=float((values-base).mean()),
             per_noise_ePDMS=values.mean(0).tolist(), Base_ePDMS=float(base.mean()), result=artifact,
             choices=ref(choices), engineering_only=False, exact_selected_policy_EC=True,
             S0_from_same_protocol_table=True, wall_seconds=time.monotonic()-begin))
        rows.append(ref(target / "COMPLETE.json"))
    target = (output or workflow / "evaluation/formal") / pop / "COMPLETE.json"
    save(target, dict(status="PASS_B23_ALL_REQUIRED_SELECTED_POLICY_EPOCHS", time=stamp(),
                      population=pop, scenes=len(ids), rows=rows, engineering_only=False,
                      wall_seconds=time.monotonic()-begin))
    return target


if __name__ == "__main__":
    import os
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("population", choices=["TRAIN", "TUNE", "TEST"])
    p.add_argument("choices", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--compare", type=Path, help="Reconstruct archived B22 scores and assert exact parity")
    a = p.parse_args()
    native_setup(f"selected_aggregate/{os.getpid()}", "v2")
    result = evaluate(a.config, a.population, a.choices, a.output, bool(a.compare))
    if a.compare:
        old = read(a.compare)
        new = read(result)
        assert len(old["rows"]) == len(new["rows"])
        from b21_common_v1 import B22
        differences = []
        for l, r in zip(old["rows"], new["rows"]):
            b22, b23 = read(l["path"]), read(r["path"])
            olda, newa = [np.load(rec["result"]["path"]) for rec in [b22, b23]]
            assert b22["epoch"] == b23["epoch"] and b22["scenes"] == b23["scenes"]
            err = float(np.abs(olda["selected_per_noise"] - newa["selected_per_noise"]).max())
            differences.append(err)
            assert err < 1e-8, err
        save(a.output / f"{a.population}_PARITY.json", dict(status="PASS_B23_B22_POPULATION_OFFICIAL_PARITY",
             max_score_errors=differences, old=ref(a.compare), new=ref(result)))
    print(result, flush=True)
