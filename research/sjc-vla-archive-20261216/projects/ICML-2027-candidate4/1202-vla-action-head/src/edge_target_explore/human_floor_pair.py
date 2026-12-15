"""Freeze the separate 93-point fallback from two already evaluated real role policies."""

import numpy as np
import torch

from anchor_explore import read, unchanged
from bc_expand import bind
from human_final_shared_release import ACTOR, DELIVERY, ORIGINAL, READY, TASK, b_record, hug_record, native, waymo
from human_same_anchor_study import blocked_open
from human_shared_B_exact_replay import forbidden
from navhard_selector_actor import checked, load_module

A = "proposal-ensemble-se2-mean"
OUT = DELIVERY / "edge-g2-ab-human-floor"
HISTORICAL = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu"


def main():
    earlier = read(ORIGINAL / "shared-models.json")
    hard_release = DELIVERY / "edge-g2-ab-human-v2hard/shared-evidence.json"
    old_hard = read(hard_release)
    numeric = earlier["numeric_assets"]
    if old_hard["same_human_numeric_assets"] != numeric:
        raise ValueError("Both roles must keep the same numeric human reference and proposal weights")
    exact = HISTORICAL / "official/TEST/service-exact-complete.json"
    original = read(exact)
    v1 = native(checked(original["native"]["v1"]["official"]), A, "v1")
    a_bits = READY / "human-same-anchor-ab/B-exact-TEST.json"
    a_full = read(a_bits)
    if (not 93 <= v1["value"] < 94 or a_full["B_exact_prior_forecasts"] != v1["forecast"] or a_full["causal_population"] != 12146
            or not a_full["same_output_for_every_observation_bitwise"] or a_full["shared_numeric_assets"] != numeric):
        raise ValueError("The historical HUG actor qualifies at 93, below the 94 stretch target")
    b, bw, bp, bn, alpha_b, _ = b_record("pullback-A")
    if not (bn["v2"]["value"] >= 92 and bn["navhard"]["value"] >= 45):
        raise ValueError("Hard B must keep its own complete v2 and NavHard qualification")
    for split, count, key in (("TEST", 12146, "v2"), ("NAVHARD", 5912, "navhard")):
        measured = read(checked(old_hard["B_separate_actual_command_files_on_all_requests"][split]))
        if measured["reproduced_hard_all_bitwise"] != bn[key]["forecast"] or measured["population"] != count:
            raise ValueError("Hard B's previous all-input numeric replay differs")
    a_path = TASK / "runtime/edge-external/proposal-ensemble/policies" / A / "hug-entry.json"
    a_entry = read(a_path)
    aw = bind(checked({"path": a_entry["weights"], "sha256": a_entry["weights_sha256"]}))
    ap = bind(checked({"path": a_entry["plugin"], "sha256": a_entry["plugin_sha256"]}))
    ha, hb = hug_record(A, aw, ap), hug_record(b, bw, bp)
    repeated = READY / "six-hard-closure/same-hardware/four-runs.json"
    h = read(repeated)
    repeat_path = checked(h["complete_native_executions"]["B_repeat"])
    repeat = read(repeat_path)
    protocol = repeat_path.with_name("protocol.json")
    repeat_model = read(protocol)["models"][A]
    if (h["complete_native_executions"]["B_original"] != ha["same_role_HUG"] or repeat["protocol_sha256"] != bind(protocol)["sha256"]
            or repeat["scenes"] != 436 or repeat["reconstructions"] != 81 or repeat_model != a_entry or ha["HD"] < .45):
        raise ValueError("The same frozen A must have both real HUG repeat identities")
    ta = HISTORICAL / "WOD/heads" / A / "dlc/accepted.json"
    wa = read(ta)
    wa_frozen = read(ta.parents[1] / "freeze.json")
    if (wa["arm"] != A or wa_frozen["weights"]["sha256"] != aw["sha256"] or wa_frozen["program"]["sha256"] != ap["sha256"]
            or tuple(wa["results"][k]["count"] for k in ("paired", "complete_history_only")) != (479, 478)):
        raise ValueError("The original Waymo evidence has a different configuration")
    wb = waymo(b, bw, bp)
    if read(checked(wa["predictions"]))["paired_feature_manifest"] != wb["features"]:
        raise ValueError("Different physical Waymo observations")
    config = {"roles": {"A": A, "B": b}, "readouts": {"A": earlier["readout"]["B"],
               "B": {"score_columns": ["v2"], "epsilon": .004, "alpha": alpha_b}},
              "numeric_assets": numeric, "shared_rule": "plain", "programs": {"common forward": bind(ORIGINAL / "run_shared.py")}}
    OUT.mkdir(parents=True, exist_ok=True)
    predictor = OUT / "predict.py"
    if predictor.is_file() and predictor.read_bytes() != ACTOR.read_bytes():
        raise ValueError("The fallback consumer changed")
    if not predictor.is_file():
        predictor.write_bytes(ACTOR.read_bytes())
    unchanged(OUT / "models.json", config)
    same = load_module("floor_shared_actor", predictor)
    snapshot = TASK / "delivery/edge-g2-94-92/example-features.npz"
    expected = {"A": read(checked(v1["forecast"])), "B": read(checked(bn["v2"]["forecast"]))}
    denied = forbidden() | {checked(v1["forecast"]), checked(bn["v2"]["forecast"]), checked(aw), checked(bw), checked(v1["native"]), ta}
    guards = blocked_open(denied)
    torch.set_num_threads(1)
    with guards[0], guards[1], np.load(snapshot, allow_pickle=False) as sample:
        handler = same.Forward(config)
        count = len(sample["tokens"])
        z, query, aux = (torch.from_numpy(sample[k]) for k in ("z", "query", "aux"))
        for i, token in enumerate(sample["tokens"].tolist()):
            issued = handler(z[i:i + 1], query[i:i + 1], aux[i:i + 1])
            for role, pose in issued.items():
                if not np.array_equal(pose[0].numpy().view(np.uint32), np.asarray(expected[role][token], np.float32).view(np.uint32)):
                    raise ValueError("The common role pair differs on a real causally observed command")
    repeat_score = repeat["scores"]["hdscore"]
    avg = (ha["HD"] + repeat_score) / 2
    result = {"models": bind(OUT / "models.json"), "predictor": bind(predictor), "production_role_count": 2,
              "acceptance": {"A_floor_PDMS_93": True, "A_stretch_PDMS_94": False, "B_v2_92_and_NavHard_45": True, "HUG_actor": "A"},
              "official": {"A": {"model": A, "NAVTEST_v1": v1, "HUG_primary": ha, "HUG_repeat": {"protocol": bind(protocol),
                           "receipt": bind(repeat_path), "HD": repeat_score}, "HUG_mean_two_runs": avg,
                           "Waymo_native": bind(ta), "Waymo_RFS": wa["results"]["paired"]["rfs_overall"]},
                           "B": {"model": b, "native": bn, "HUG": hb, "Waymo": wb}},
              "numeric_proof": {"real_shared_fixture": bind(snapshot), "both_roles_bitwise_on_same_forward": count,
                                "A_independent_all_12146": bind(a_bits), "B_independent_all_12146_and_5912": bind(hard_release),
                                "denied_prior_historical_inputs": len(denied)},
              "not_the_94_point_final_bundle": True}
    unchanged(OUT / "exact-model-evidence.json", result)
    doc = f"""# 93 分验收的 A/B 保底组合

| 角色 | 固定模型 | PDMS v1 | ePDMS v2 | NavHard | HUGSIM HD |
|---|---|---:|---:|---:|---:|
| A | {A} | {v1['value']:.6f} | — | — | {ha['HD']:.6f} |
| B | {b} | — | {bn['v2']['value']:.6f} | {bn['navhard']['value']:.6f} | {hb['HD']:.6f} |

A 的正式 HUG 为 {ha['HD']:.6f}。预先登记的独立复演为 {repeat_score:.6f}，两次平均 {avg:.6f}。A 达到 93 分保底，尚差约 0.588 分达到 94。B 的两个 ePDMS 使用同一固定物理发令规则。

predict.py 使用同一个冻结 G2 输出、六个各 64 槽的提案器及同三个人类轨迹 BC 参考。输入真实观察 NPZ（z、query、aux），运行 python -B predict.py A observations.npz poses.npz，或将 A 改为 B。输出为 [N,8,3] 自车坐标三元组。

exact-model-evidence.json 链接完整原生评测、两套既有全量逐位证明，以及新组合使用同一前向在八条真实观测上的逐位核对。模型权重在原位置复用。本组合供独立核验，当前论文主组合及 94 分实验另有明确身份。
"""
    p = OUT / "README.md"
    if p.is_file() and p.read_text() != doc:
        raise ValueError("The signed documentation would change")
    if not p.is_file():
        p.write_text(doc)
    print(OUT, v1["value"], ha["HD"], repeat_score, bn["v2"]["value"], bn["navhard"]["value"], flush=True)


if __name__ == "__main__":
    main()
