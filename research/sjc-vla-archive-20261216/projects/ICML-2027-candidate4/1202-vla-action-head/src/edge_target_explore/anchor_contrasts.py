"""Compare complete NAVTEST actions when only the source of the behavior reference changes."""

import json
import numpy as np

from recording_selection import GRID, REFERENCE, REFERENCE_ARM, TASK, digest, per_scene


def comparison():
    experiment = GRID.parent / "anchor-probe/NAVTEST"
    protocols = {}
    design = None
    for version in ("v2", "v1"):
        ledger_path = experiment / f"{version}-ledger.json"
        ledger = json.loads(ledger_path.read_bytes())
        rows = {}
        for name in ("bc-mean-joint-a33", "bc-single-joint-a33", "drivor-single-joint-a33", "three-drivor-ungated-a33"):
            point = (ledger["strategies"] | ledger["old_controls"])[name]
            if name.startswith("three-"):
                receipt_path = REFERENCE / f"native-{version}/complete.json"
                fingerprint, expected = point["receipt_sha256"], point["score"]
            else:
                receipt_path = TASK / point["native_receipt"]
                fingerprint, expected = point["native_receipt_sha256"], point["value"]
            if digest(receipt_path) != fingerprint:
                raise ValueError(f"Native {version} receipt changed for {name}")
            original = REFERENCE_ARM if name.startswith("three-") else name
            rows[name] = per_scene(receipt_path.parent, json.loads(receipt_path.read_bytes()), original)
            if not np.isclose(expected, 100 * rows[name].score.mean(), atol=1e-8, rtol=0):
                raise ValueError("The native episode sum disagrees with its ledger")
        current = rows["bc-mean-joint-a33"]
        if version == "v2":
            design = current.log_name.str.rsplit("_", n=2).str[0]
        if any(not design.index.equals(frame.index) for frame in rows.values()):
            raise ValueError("Fixed-anchor comparisons need the same scenes when changing the reference")
        groups, index, sizes = np.unique(design, return_inverse=True, return_counts=True)
        draws = np.random.default_rng(271141).multinomial(len(groups), np.full(len(groups),1/len(groups)), 10000)
        contrasts = {}
        for baseline in ("bc-single-joint-a33", "drivor-single-joint-a33", "three-drivor-ungated-a33"):
            control = rows[baseline]
            values = {}
            for metric in current.select_dtypes(include="number"):
                if metric == "start_time":
                    continue
                mask = current[metric].notna()
                if not mask.equals(control[metric].notna()):
                    raise ValueError(f"Different defined scenes for {metric}")
                delta = 100 * (current[metric].to_numpy() - control[metric].to_numpy())[mask]
                ids = index[mask]
                sums = np.bincount(ids, weights=delta, minlength=len(groups))
                counts = np.bincount(ids, minlength=len(groups))
                values[metric] = {"change": float(delta.mean()), "valid": len(delta),
                                  "ci95": np.quantile(draws @ sums / (draws @ counts), [.025, .975]).tolist()}
            contrasts[baseline] = values
        protocols[version] = {"ledger_sha256": digest(ledger_path), "test_selected": True,
                              "candidate": "bc-mean-joint-a33", "candidate_minus_reference": contrasts}
    result = {"scenes": 12146, "recordings": 44, "draws": 10000,
              "method": "Pointwise recording bootstrap, conditional on the fixed readouts", "protocols": protocols}
    path = experiment / "reference-contrasts.json"
    if path.is_file() and json.loads(path.read_bytes()) != result:
        raise ValueError("The earlier paired comparisons changed")
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for v, d in protocols.items():
        p = d["candidate_minus_reference"]["three-drivor-ungated-a33"]
        print(v, {k: x for k,x in p.items() if k in ("score","ego_progress","two_frame_extended_comfort")})


if __name__ == "__main__":
    comparison()
