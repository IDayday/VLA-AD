"""Check observable feature parity across four real TRAIN inputs and two NavHard branches."""

import numpy as np

from credit_inertia import PLAN, SOURCE, TASK, Tracker, load_menu, publish, read
from credit_inertia_agentinput import model_inputs, rerank
from credit_inertia_agentinput_export import BASE, load_request, requests
from credit_inertia_formal_history import fixture
from tracking_geometry import activate_runtime


def verify():
    import torch
    from PIL import Image
    from policy_credit_features import encode
    from spatial_vlm import SpatialEncoder, observed_camera
    from spatial_vlm_formal import FrozenSpatialPolicy
    from spatial_vlm_full_data import ObservationBank
    from spatial_vlm_head import SpatialFrame
    from vlm_prefix import ReCogDrivePrefix, configure_runtime

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    activate_runtime("v2.2", BASE / "fixture-runtime")
    configure_runtime(BASE / "fixture-runtime")
    from navsim.common.dataclasses import Camera

    train = requests("TRAIN-fixture")
    device = torch.device("cuda:0")
    prefix, spatial = ReCogDrivePrefix(str(device)), SpatialEncoder(str(device))
    model = FrozenSpatialPolicy(read(PLAN)["model"], device)
    bank = ObservationBank(TASK / "cache/spatial_vlm-full-v1/TRAIN", "TRAIN")
    indices = [bank.source.position[row["token"]] for row in train]
    raw_grid, raw_camera = bank.read(indices)
    original = TASK / "cache/corpus-v1/TRAIN"
    raw_prefix = np.load(original / "prefix.npy", mmap_mode="r")[indices]
    raw_aux = np.load(original / "aux.npy", mmap_mode="r")[indices]
    rerender = []
    for row in train:
        typed, _ = load_request(row)
        current, _, _ = model_inputs(typed)
        img, calibration = observed_camera(row)
        with Image.open(img) as loaded:
            np.testing.assert_array_equal(current.rgb, np.asarray(loaded))
        np.testing.assert_array_equal(current.calibration, calibration)
        language = prefix.encode(current.rgb, current.history)
        grid, _ = spatial.encode(current.rgb)
        rerender.append((language["prefix"], grid, current.calibration, language["aux"]))
    actual = tuple(np.stack(values) for values in zip(*rerender, strict=True))
    cached = (raw_prefix, raw_grid, raw_camera, raw_aux)
    tags = ("prefix", "visual_grid", "camera", "aux")
    error = {key: {"different_elements": int(np.count_nonzero(new != old)),
                   "max_abs_error": float(np.abs(new.astype(np.float32) - old.astype(np.float32)).max())}
             for key, new, old in zip(tags, actual, cached, strict=True)}

    def predict(blobs):
        p, g, c, a = [torch.as_tensor(value, device=device) for value in blobs]
        ids, base, _, chosen = encode(model, SpatialFrame(p, g, c), a)
        return ids.cpu().numpy(), base.cpu().numpy(), chosen.cpu().numpy()

    ai_id, ai_score, ai_action = predict(actual)
    replay_id, replay_score, replay_action = predict(cached)
    old = load_menu(SOURCE / "fixture")
    frozen = load_menu(BASE / "TRAIN-fixture/current")
    for got, key in ((ai_id, "ids"), (ai_score, "base"), (ai_action, "chosen")):
        np.testing.assert_array_equal(got, frozen[key])
    tracker = Tracker()
    hard = []
    for row in fixture(requests("NAVHARD")):
        typed, _ = load_request(row)
        current, before, local = model_inputs(typed)
        if not np.array_equal(local[-1, :3], np.zeros(3)) or typed.cameras[-1].cam_f0.camera_path is not None:
            raise ValueError("A NavHard observation has a nonlocal origin or path metadata")
        legal = before is not None
        typed.cameras[-2].cam_f0 = Camera()
        plan, passed, available = rerank(typed, tracker, ai_id[0], ai_score[0], int(ai_action[0]))
        if plan != ai_action[0] or not passed.all() or available:
            raise ValueError("A missing previous camera changed policy decisions")
        hard.append({"token": row["token"], "synthetic": row["synthetic"], "camera_earlier_present": legal,
                     "camera_size": list(current.rgb.shape), "missing_previous_neutral": True})
    result = {"status": "PASS", "real_train_requests": len(train), "rgb_and_rig_equal_on_train": True,
              "cached_vs_agentinput_feature_error": error,
              "agentinput_vs_cached_same_batch_k64_exact": int((ai_id == replay_id).all(1).sum()),
              "agentinput_vs_cached_same_batch_actions_equal": int((ai_action == replay_action).sum()),
              "dlc_archived_vs_dsw_cached_k64_exact": int((old["ids"][:len(train)] == replay_id).all(1).sum()),
              "dlc_archived_vs_dsw_cached_actions_equal": int((old["chosen"][:len(train)] == replay_action).sum()),
              "cached_vs_agentinput_same_order_base_score_error": float(np.abs(ai_score[ai_id == replay_id] -
                                                                           replay_score[ai_id == replay_id]).max(initial=0)),
              "navhard_camera_only_requests": hard}
    publish(TASK / "evidence/agentinput-inertia-v1/raw-cache-source-parity.json", result)
    # Reproduce original query batching independently of the official request path.
    whole_ids = [bank.source.position[token] for token in old["token"]]
    all_grid, all_calibration = bank.read(whole_ids)
    all_prefix = np.load(original / "prefix.npy", mmap_mode="r")[whole_ids]
    all_aux = np.load(original / "aux.npy", mmap_mode="r")[whole_ids]
    full_menu, full_score, full_action = predict((all_prefix, all_grid, all_calibration, all_aux))
    match = (full_menu == old["ids"]).all(axis=1)
    publish(TASK / "evidence/agentinput-inertia-v1/raw-cache-source-batch.json", {
        "status": "PASS", "cached_inputs": len(whole_ids), "k64_exact_with_dsw_original_batch_size": int(match.sum()),
        "base_actions_equal_with_original_batch_size": int((full_action == old["chosen"]).sum()),
        "same_slot_scores_max_abs_error": float(np.abs(full_score[full_menu == old["ids"]] -
                                                       old["base"][full_menu == old["ids"]]).max(initial=0)),
        "first_four_k64_exact_4_vs_original_batch_size": int((replay_id == full_menu[:4]).all(axis=1).sum())})


if __name__ == "__main__":
    verify()
