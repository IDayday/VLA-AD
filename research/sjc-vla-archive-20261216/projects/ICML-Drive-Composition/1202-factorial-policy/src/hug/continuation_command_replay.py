"""Compare 4 s and 5 s path continuations on the frozen native-BB HUGSIM panel."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import pandas as pd

import command_replay as original

DEST = original.TASK / "results/hug/continuation-command-replay"
ARMS = ("ba", "bab")
KINDS = ("acceleration", "steering_rate")
TOL = 1e-8
CST = timezone(timedelta(hours=8))


def length(poses):
    return float(np.linalg.norm(np.diff(np.vstack((np.zeros((1, 2)), poses[:, :2])), axis=0), axis=1).sum())


def variants(row):
    il = np.asarray(row["il"], dtype=float)[4::5]
    rl = np.asarray(row["rl"], dtype=float)[4::5]
    assert il.shape == rl.shape == (10, 3)
    route, extension = rl[:8], rl[8:]
    extent = dict(clock_range_m=length(il[:8]), rl_support_4s_m=length(route), rl_support_5s_m=length(rl))
    extent["past_4s_m"] = max(0., extent["clock_range_m"] - extent["rl_support_4s_m"])
    extent["past_5s_m"] = max(0., extent["clock_range_m"] - extent["rl_support_5s_m"])
    extent["unsupported_4s"] = extent["past_4s_m"] > TOL
    extent["unsupported_5s"] = extent["past_5s_m"] > TOL
    length_a = extent["clock_range_m"]
    poses = {
        "ba": (original.compose(route, il[:8]), original.compose(route, il[:8], extension=extension)),
        "bab": (original.compose(route, route, distance=length_a),
                original.compose(route, route, extension=extension, distance=length_a)),
    }
    return poses, extent


def solve(job):
    receipt, previous_ticks = job
    rows, speed, steering, _, _ = original.trace_and_states(receipt)
    params = replace(original.lqr.solver_params, max_solve_time=None)
    solver = original.lqr.ILQRSolver(solver_params=params, warm_start_params=original.lqr.warm_start_params)

    def final_command(reference, state):
        solutions = solver.solve(state, reference)
        return {"command": solutions[-1].input_trajectory[0].tolist(), "iterations": len(solutions)}

    replayed = []
    with patch.object(original.lqr, "plan2control", final_command):
        for tick in previous_ticks:
            t = tick["step"]
            row = rows[t]
            assert row["input_sha256"] == tick["input_sha256"] and row["noise_sha256"] == tick["head_noise_sha256"]
            assert (float(speed[t]), float(steering[t])) == (tick["measured_forward_speed_m_s"], tick["inferred_steer_rad"])
            poses, extent = variants(row)
            current = {"ego_velo": float(speed[t]), "ego_steer": float(steering[t])}
            commands, cache = {}, {}
            for arm, pair in poses.items():
                commands[arm] = {}
                for label, plan in zip(("four_second_tangent", "five_second_geometry"), pair, strict=True):
                    xy = np.column_stack((-plan[:, 1], plan[:, 0]))
                    identity = xy.tobytes()
                    if identity not in cache:
                        cache[identity] = original.corrected_control(xy, current)
                    commands[arm][label] = cache[identity]
                old, new = (v["command"] for v in commands[arm].values())
                commands[arm]["first_delta_five_minus_four"] = [float(y-x) for x, y in zip(old, new, strict=True)]
                commands[arm]["requested_xy_max_shift_m"] = float(np.linalg.norm(pair[0][:,:2] - pair[1][:,:2],axis=1).max())
                if not extent["unsupported_4s"]:
                    assert commands[arm]["requested_xy_max_shift_m"] < TOL
                    np.testing.assert_allclose(old, new, rtol=0, atol=TOL)
            parity = np.max(np.abs(np.array(commands["ba"]["four_second_tangent"]["command"]) -
                                   tick["controls"]["ba"]["command"]))
            assert parity < 1e-10
            case = receipt["case"]
            replayed.append(dict(reconstruction=case["reconstruction"], scene=case["scenario_id"], domain=case["dataset"],
                                 step=t, command_state=current, range=extent, input_sha256=row["input_sha256"],
                                 head_noise_sha256=row["noise_sha256"], bb_first_command=tick["controls"]["bb"]["command"],
                                 ba_four_second_parity_max_abs=float(parity), methods=commands))
    return replayed


def pair_results(previous, states):
    for row in previous:
        recon, t = row["reconstruction"], row["first_step"]
        a, b = states[(recon, t)], states[(recon, t+1)]
        metrics = {}
        for arm in ARMS:
            item = {}
            for stage in ("four_second_tangent", "five_second_geometry"):
                item[stage] = [(y-x)/original.DT for x,y in zip(a["methods"][arm][stage]["command"],
                                                              b["methods"][arm][stage]["command"],strict=True)]
            tangent, extension = (np.asarray(item[k]) for k in ("four_second_tangent", "five_second_geometry"))
            item["signed_change_delta_five_minus_four"] = (extension-tangent).tolist()
            item["absolute_change_delta_five_minus_four"] = (np.abs(extension)-np.abs(tangent)).tolist()
            metrics[arm] = item
        bb = [(y-x)/original.DT for x,y in zip(a["bb_first_command"], b["bb_first_command"],strict=True)]
        yield dict(reconstruction=recon, first_step=t, bb_signed_change=bb, methods=metrics,
                   unsupported_4s_endpoints=int(a["range"]["unsupported_4s"])+int(b["range"]["unsupported_4s"]),
                   unsupported_5s_endpoints=int(a["range"]["unsupported_5s"])+int(b["range"]["unsupported_5s"]))


def quantiles(values):
    array = np.abs(values)
    q50, q95 = np.quantile(array, [.5, .95])
    return {"median_abs": float(q50), "p95_abs": float(q95), "max_abs": float(np.max(array))}


def summarize_panel(records, level):
    groups = pd.Series([r["reconstruction"] for r in records], name="reconstruction")
    data = {}
    details = {}
    for arm in ARMS:
        commands = [r["methods"][arm] for r in records]
        details[arm] = {}
        for j, kind in enumerate(KINDS):
            if level == "first":
                old = np.array([c["four_second_tangent"]["command"][j] for c in commands])
                new = np.array([c["five_second_geometry"]["command"][j] for c in commands])
                d = new - old
                data[f"{arm}_{kind}_delta"] = d
                data[f"{arm}_{kind}_absolute_delta"] = np.abs(d)
                details[arm][kind] = quantiles(d)
                details[arm][kind]["above_practical_cutoff"] = int((np.abs(d) > (.1 if j == 0 else .02)).sum())
            else:
                old = np.array([c["four_second_tangent"][j] for c in commands])
                new = np.array([c["five_second_geometry"][j] for c in commands])
                bb = np.array([r["bb_signed_change"][j] for r in records])
                data[f"{arm}_{kind}_absolute_change_four"] = np.abs(old)
                data[f"{arm}_{kind}_absolute_change_five"] = np.abs(new)
                data[f"{arm}_{kind}_absolute_change_delta"] = np.abs(new) - np.abs(old)
                data[f"{arm}_{kind}_absolute_change_four_minus_bb"] = np.abs(old) - np.abs(bb)
                data[f"{arm}_{kind}_absolute_change_five_minus_bb"] = np.abs(new) - np.abs(bb)
                details[arm][kind] = {"absolute_effect_on_signed_change": quantiles(new-old)}
    by_recon = pd.DataFrame(data).groupby(groups).mean().sort_index()
    source_map = original.read(original.HUG / "source-groups.json")["rows"]
    sources = pd.Index([source_map[r]["source_group"] for r in by_recon.index])
    return {"rows": len(records), "reconstructions": len(by_recon), "source_groups": sources.nunique(),
            "row_weighted_magnitude_quantiles": details,
            "reconstruction_weighted_mean_and_95_CI": original.summarize(by_recon, by_recon.index, draws=5000),
            "source_cluster_95_CI_same_reconstruction_weight": original.summarize(by_recon, sources, draws=5000)}


def save_jsonl(path, rows):
    payload = "".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n" for r in rows).encode()
    path.write_bytes(payload)
    return original.digest(payload)


def main():
    start = datetime.now(timezone.utc)
    clock = monotonic()
    frozen = original.DEST
    accepted = original.read(frozen / "acceptance.json")
    protocol_bytes = (frozen / "protocol.json").read_bytes()
    pairs_bytes = (frozen / "pairs.jsonl").read_bytes()
    assert accepted["status"] == "accepted" and accepted["pairs"] == 322
    assert accepted["protocol_sha256"] == original.digest(protocol_bytes)
    assert accepted["pairs_sha256"] == original.digest(pairs_bytes)
    parent_protocol = json.loads(protocol_bytes)
    assert original.sources() == parent_protocol["sources_sha256"]
    pairs = [json.loads(row) for row in pairs_bytes.splitlines()]
    assert len(pairs) == 322
    ticks = defaultdict(dict)
    for pair in pairs:
        recon = pair["reconstruction"]
        for part in (pair["first"],pair["next"]):
            t = part["step"]
            assert ticks[recon].setdefault(t, part) == part
    assert len(ticks) == 81 and sum(map(len,ticks.values())) == 610
    receipts = {r["case"]["reconstruction"]:r for r in original.base_receipts()}
    assert ticks.keys() == receipts.keys()
    assert {(r["reconstruction"], t) for r in parent_protocol["rows"] for t in r["selected_steps"]} == {
        (r["reconstruction"], r["first_step"]) for r in pairs}
    with ProcessPoolExecutor(max_workers=4) as pool:
        states = [r for sub in pool.map(solve, [(receipts[k], [v for _,v in sorted(ticks[k].items())])
                                               for k in sorted(ticks)]) for r in sub]
    indexed = {(r["reconstruction"],r["step"]):r for r in states}
    assert len(states) == len(indexed) == 610
    paired = list(pair_results(pairs, indexed))
    over4 = [r for r in states if r["range"]["unsupported_4s"]]
    over5 = [r for r in states if r["range"]["unsupported_5s"]]
    pairs4 = [r for r in paired if r["unsupported_4s_endpoints"]]
    pairs5 = [r for r in paired if r["unsupported_5s_endpoints"]]
    state_results = {"all": summarize_panel(states, "first"), "past_4s": summarize_panel(over4, "first")}
    paired_results = {"all": summarize_panel(paired, "pair"), "past_4s": summarize_panel(pairs4, "pair")}
    assert np.isclose(paired_results["all"]["reconstruction_weighted_mean_and_95_CI"]["ba_acceleration_absolute_change_four_minus_bb"]["mean"],
                      accepted["bootstrap_reconstruction"]["ba_minus_bb"]["mean"], rtol=0, atol=1e-12)
    start_bjt = start.astimezone(CST)
    source = {
        "frozen_common_states_protocol_sha256": accepted["protocol_sha256"],
        "frozen_common_states_pairs_sha256": accepted["pairs_sha256"],
        "code_sha256": original.digest(Path(__file__).read_bytes()),
    }
    hashes = {file: save_jsonl(DEST / file, rows) for file, rows in (("states.jsonl", states), ("pairs.jsonl", paired))}
    end = datetime.now(timezone.utc)
    summary = {
        "status": "accepted", "started_utc": start.isoformat(), "ended_utc": end.isoformat(),
        "started_beijing": start_bjt.isoformat(), "ended_beijing": end.astimezone(CST).isoformat(),
        "seconds": monotonic()-clock, "max_workers": 4, "sources": source, "outputs_sha256": hashes,
        "design": "Fix native BB states, observations and head noise. BA uses IL distance and IL pace; BAB uses the same IL distance and RL normalized pace. Both use the RL geometry. Compare 4 s tangent completion with 4.5 and 5.0 s native RL knots and a new tangent beyond 5 s. Identical corrected iLQR with wheelbase 2.7 m, no wall-clock time limit, 0.5 s internal trajectory step, and 0.25 s clock between decisions. Past-support tolerance 1e-8 m. No on-policy outcomes.",
        "first_command_units": ["m/s^2", "rad/s"],
        "pair_change_units": ["m/s^3", "rad/s^2"],
        "pair_subgroup": "At least one of the two recorded decisions requested a path distance outside the native 4 s support.",
        "coverage_shared_by_ba_and_bab": {
            "states": len(states), "pairs": len(paired), "reconstructions": len(ticks),
            "states_past_4s": len(over4), "states_past_5s": len(over5),
            "pairs_past_4s_at_either_end": len(pairs4), "pairs_past_5s_at_either_end": len(pairs5),
            "pair_count_by_past_4s_endpoints": dict(Counter(r["unsupported_4s_endpoints"] for r in paired)),
            "pair_count_by_past_5s_endpoints": dict(Counter(r["unsupported_5s_endpoints"] for r in paired)),
            "range_excess_m_when_past_4s": quantiles([r["range"]["past_4s_m"] for r in over4]),
            "range_excess_m_when_past_5s": quantiles([r["range"]["past_5s_m"] for r in over5]) if over5 else None,
        },
        "max_prespecified_ba4_replay_error": max(s["ba_four_second_parity_max_abs"] for s in states),
        "first_command": state_results, "adjacent_command_change_per_second": paired_results,
    }
    original.write(DEST / "summary.json", summary)
    print(summary["coverage_shared_by_ba_and_bab"],flush=True)
    print("Finished",summary["ended_beijing"],"in",summary["seconds"],"seconds",flush=True)


if __name__ == "__main__":
    main()
