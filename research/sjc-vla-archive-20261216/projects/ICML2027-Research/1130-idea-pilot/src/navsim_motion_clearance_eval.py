"""Evaluate the locked clearance choices on previously verified official NAVTEST scores."""

import numpy as np

from motion_price import grouped_interval
from navsim_motion_clearance_choices import MODELS, OUT, PRIMARY, SOURCE
from qwen_cohort import digest, read, write_local

VARIANTS = ("current_p", "current_retimed", "history_p")
METRICS = ("score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
           "time_to_collision_within_bound", "comfort", "driving_direction_compliance")


def grouped_bootstrap(groups):
    n = len(np.unique(groups))
    w = np.random.default_rng(60325).multinomial(n, np.full(n, 1 / n), size=4000)
    return lambda v: grouped_interval(groups, v, w)


def summarize(population, rows, scored, primary):
    groups = np.asarray([r["session"] for r in rows])
    interval = grouped_bootstrap(groups)
    raw = scored[:, :, 0]
    ix = np.arange(len(rows))
    policies, values = {}, {}
    for name in rows[0]["choices"]:
        a = np.asarray([VARIANTS.index(r["choices"][name]) for r in rows])
        v = raw[ix, a]
        values[name] = v
        policies[name] = {"pdms": interval(v), "minus_current_p": interval(v - raw[:, 0]),
                          "minus_history_p": interval(v - raw[:, 2]),
                          "mean_ratio_to_current_p": float(v.mean() / raw[:, 0].mean()),
                          "mean_ratio_to_history_p": float(v.mean() / raw[:, 2].mean()),
                          "retimed_count": int((a == 1).sum()), "zero_pdms_count": int((v == 0).sum()),
                          "history_calls": sum(r["calls"][name] for r in rows),
                          "higher_same_lower_vs_current_p": [int((v > raw[:, 0]).sum()),
                                                            int((v == raw[:, 0]).sum()), int((v < raw[:, 0]).sum())],
                          "mean_subscores_0_100": dict(zip(METRICS[1:], scored[ix, a, 1:].mean(0).tolist(), strict=True))}
    comparisons = {k: interval(values[primary] - values[k]) for k in (
        "joint_current_applicable", "joint_history_all", "independent_history_applicable",
        "direct_history_applicable", "width_history_applicable")}
    return {"population": population, "n": len(rows), "drives": len(set(groups)),
            "references": {k: interval(raw[:, i]) for i, k in enumerate(VARIANTS)}, "policies": policies,
            "primary_policy": primary, "primary_minus_source_comparisons": comparisons}


def main():
    choice_file = OUT / "clearance-choices.json"
    lock_file = OUT / "clearance-choices-lock.json"
    frozen, lock = read(choice_file), read(lock_file)
    sha = digest(choice_file)
    if lock["status"] != "locked" or lock["choices_sha256"] != sha or frozen["primary_policy"] != PRIMARY:
        raise ValueError("The clearance policy changed after the external freeze")
    if (frozen["model_checkpoint_sha256"] != digest(SOURCE / "dev.joblib")
            or frozen["model_binding_sha256"] != digest(SOURCE / "frozen.json")
            or frozen["inputs_sha256"] != digest(OUT / "clearance-inputs.json")):
        raise ValueError("Frozen source model or accepted public inputs changed")
    existing_acceptance = read(OUT / "acceptance.json")
    if existing_acceptance["status"] != "accepted" or existing_acceptance["artifacts_sha256"]["summary.json"] != digest(OUT / "summary.json"):
        raise ValueError("The original external score handoff changed")
    hashes = read(OUT / "summary.json")["official_score_sha256"]
    rows = frozen["rows"]
    expected_names = {f"{m}_{v}_{domain}" for m in MODELS for v in ("current", "history") for domain in ("all", "applicable")}
    scored, raw = [], []
    for row in rows:
        token = row["token"]
        receipt = OUT / "official" / (token + ".json")
        if digest(receipt) != hashes[token] or set(row["choices"]) != expected_names:
            raise ValueError("A scoring record or clearance policy variant changed")
        r = read(receipt)
        if r["manifest_sha256"] != frozen["manifest_sha256"] or r["token"] != token:
            raise ValueError("A clearance choice is bound to the wrong scorer input")
        q = r["official_pdms"]
        x = np.asarray([[100 * q[a][metric] for metric in METRICS] for a in VARIANTS])
        scored.append(x)
        raw.append({"token": token, "session": row["session"], "physical_applicability": row["physical_applicability"],
                    "scores_0_100": {k: {m: float(v) for m, v in zip(METRICS, x[i], strict=True)}
                                     for i, k in enumerate(VARIANTS)},
                    "choices": row["choices"], "calls": row["calls"],
                    "policy_pdms": {k: float(x[VARIANTS.index(a), 0]) for k, a in row["choices"].items()},
                    "official_receipt_sha256": hashes[token]})
    s = np.asarray(scored)
    app = np.asarray([r["physical_applicability"] for r in rows])
    if len(list(hashes)) != len(rows) or s.shape != (128, 3, len(METRICS)) or app.sum() != 41:
        raise ValueError("The full or applicable NAVTEST denominator changed")
    pop = {"full": summarize("full", rows, s, PRIMARY),
           "applicable41": summarize("applicable41", [r for r, yes in zip(rows, app, strict=True) if yes], s[app], PRIMARY)}
    scores = OUT / "clearance-scored-rows.json"
    write_local(scores, {"clearance_choices_sha256": sha, "rows": raw})
    summary = OUT / "summary-clearance.json"
    write_local(summary, {"complete": True, "clearance_choices_sha256": sha,
                          "model_checkpoint_sha256": frozen["model_checkpoint_sha256"],
                          "scored_rows_sha256": digest(scores), "primary_policy": PRIMARY,
                          "pdms_scale": [0, 100], "populations": pop})
    write_local(OUT / "clearance-acceptance.json", {"status": "accepted", "cases": len(rows),
                "official_calls_reused": int(np.prod(s.shape[:2])), "policies": len(expected_names),
                "source_hash_verified": True, "choices_sha256": sha, "scored_rows_sha256": digest(scores),
                "summary_sha256": digest(summary)})
    print("Verified and summarized 128 official score sets, 16 locked source policies", flush=True)


if __name__ == "__main__":
    main()
