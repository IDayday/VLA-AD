"""Create immutable B23 kernels with matched physical edit reuse for mixed banks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"


def transform(source, dest, pairs):
    content = (CODE / source).read_text()
    for before, after in pairs:
        assert before in content, (source, before)
        content = content.replace(before, after, 1)
    p = CODE / dest
    assert not p.exists(), p
    compile(content, str(p), "exec")
    p.write_text(content)


def build():
    transform("s0_feedback_v2.py", "mixed_feedback_v1.py", [
        ("def score_one(case, plans):", """def score_only_changed(case, plans, changed):
    import numpy as np
    import b13_v2_metric as metric

    if not changed:
        return changed, {}
    metric.SCORER.begin((case["population"], case["token"]))
    scores = metric.score(dict(case=case, include_policy=True, records=[
        dict(arm=slot, noise=0, trajectory=plans[slot]) for slot in changed]))
    assert [s["arm"] for s in scores] == changed
    assert all(abs(s["baseline_ePDMS"]-case["base_own"][0]) < 1e-8 for s in scores)
    result = {key: np.asarray([s["policy"][key] for s in scores])[:,None]
              for key in ("terms", "components", "states", "weighted_metrics", "weighted_weights", "multiplicative")}
    result["conditional_own"] = np.asarray([s["conditional_ePDMS"] for s in scores])[:,None]
    result["conditional_marginal"] = np.asarray([s["population_marginal_scaled"] for s in scores])[:,None]
    return changed, result


def score_one(case, plans):"""),
        ("    if args.mode == \"smoke\":", """    from mixed_runtime import MixedBank
    mixed = MixedBank(bank)
    parent = common.read(bank["source_bank"]["path"])
    legacy = parent["name"] == "spherical_k32"
    original = Path(common.read(ROOT/"feedback/spherical_k32/reused_s0_oracle_v1/COMPLETE.json")["original_five_noise_feedback_ref"]["path"])
    if legacy:
        old_pack = common.read(original)
        source_root = original.parents[3] / "formal/cases"
        source_teacher = np.load(old_pack["teacher_final"]["path"], allow_pickle=False)
        targets = source_teacher["final_states"]
        target_row = {int(i):j for j,i in enumerate(source_teacher["indices"])}
    else:
        source_root = ROOT / "feedback" / parent["name"] / "formal_v1"
    if args.mode == "smoke":"""),
        ("            idx, plans, endpoints, result, path = row\n            scored = result.result()\n            arrays = dict(trajectories=plans[:, None], **scored)", """            idx, plans, endpoints, result, path, saved, scene_deltas, clipped = row
            changed, new_scores = result.result()
            scored = dict(saved)
            for key, values in new_scores.items():
                scored[key][changed] = values
            arrays = dict(trajectories=plans[:, None], per_scene_delta=scene_deltas,
                          clipped=clipped, **scored)"""),
        ("            plans = np.empty((k, 8, 3), dtype=np.float32)\n            plans[0] = base_plans[idx, 0, 0]\n            endpoints = np.empty((k, 8, 3), dtype=np.float32) if idx in teacher else None",
         """            scene_delta, clipped = mixed.shifts(data)
            shifts = torch.from_numpy(scene_delta).cuda()
            changed = np.flatnonzero(np.any(scene_delta != delta, axis=1)).tolist()
            keys = ("terms", "components", "states", "weighted_metrics", "weighted_weights",
                    "multiplicative", "conditional_own", "conditional_marginal")
            if legacy:
                parent_proof = common.read(source_root/case["token"]/"COMPLETE.json")
                parent_file = Path(parent_proof["arrays"]["path"])
                assert parent_proof["index"] == idx and parent_proof["doses"][0] == 1.
                with np.load(parent_file, allow_pickle=False) as prior:
                    assert np.array_equal(prior["delta"][0], delta)
                    plans = prior["trajectories"][0, :, 0].copy()
                    endpoints = targets[target_row[idx]].copy() if idx in teacher else None
                    saved = {key: prior[key][0,:,0:1].copy() for key in keys}
                saved["start_time"] = parent_proof["start_time"]
            else:
                p = source_root / f"rank{idx%128:04d}" / f"{idx:06d}.npz"
                with np.load(p, allow_pickle=False) as prior:
                    assert int(prior["index"]) == idx
                    plans = prior["trajectories"][:,0].copy()
                    endpoints = prior["teacher_final"].copy() if idx in teacher else None
                    saved = {key: prior[key].copy() for key in keys}
                    saved["start_time"] = float(prior["start_time"])
            assert np.array_equal(plans[0], base_plans[idx, 0, 0])"""),
        ("""                for slot in range(k):
                    if slot == 0 and endpoints is None and args.mode == "formal":
                        continue
                    edited = latent + mask * deltas[slot][None, None]""", """                for slot in changed:
                    assert slot != 0
                    edited = latent + mask * shifts[slot][None,None]"""),
        ("            pending.append((idx, plans, endpoints, scores.submit(score_one, case, plans), path))",
         """            pending.append((idx, plans, endpoints, scores.submit(score_only_changed, case, plans, changed),
                            path, saved, scene_delta, clipped))"""),
    ])
    transform("merge_s0.py", "merge_mixed_s0_v1.py", [
        ("    shapes = dict(trajectories=", "    shapes = dict(per_scene_delta=(n,k,384), clipped=(n,k), trajectories="),
        ('dtype=np.uint8 if key == "edge" else np.float32 if key == "trajectories" else np.float64,',
         'dtype=np.uint8 if key in ("edge","clipped") else np.float32 if key in ("trajectories","per_scene_delta") else np.float64,'),
        ('                       fixed_delta=str(args.out / "fixed_delta.npy"), rows=rows,',
         '''                       fixed_delta=str(args.out / "fixed_delta.npy"), rows=rows,
                       per_scene_delta=str(args.out / "per_scene_delta.npy"),
                       physical_edit_RMS=np.sqrt(np.square(arrays["per_scene_delta"]).mean(axis=-1)).mean(axis=0).tolist(),
                       cap_application_rate=arrays["clipped"].mean(axis=0).tolist(),'''),
    ])


if __name__ == "__main__":
    build()
