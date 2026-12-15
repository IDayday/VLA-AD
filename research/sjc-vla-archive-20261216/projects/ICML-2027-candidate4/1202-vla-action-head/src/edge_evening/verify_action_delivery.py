"""Verify the portable 94/92 head against held-out observations and signed forecasts."""

from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import torch

from physical_eval import assets
from full_eval import external_observation
from local_deploy import load_policy as original_policy
from transfer_local import SOURCE, TASK
from transfer_new import digest, read, unchanged


def main():
    package = TASK / "delivery/edge-g2-94-92"
    original = SOURCE / "official/TEST"
    freeze = SOURCE / "frozen-policy.json"
    forecast = original / "behavior-pull-e80-r400.json"
    export_path = original / "exports.json"
    export = read(export_path)
    if export["bound"] != digest(freeze) or export["files"][forecast.stem] != digest(forecast):
        raise ValueError("Frozen official prediction changed")

    native_proof = {}
    for version, value in (("v1", 94.08799721272605), ("v2", 92.56825393343121)):
        native = original / f"native-{version}" / "complete.json"
        verified = original / f"{version}-verified.json"
        raw, signed = read(native), read(verified)
        if (raw["scenes"] != 12146 or not raw["full_split_covered"] or signed["native_sha256"] != digest(native)
                or signed["export_sha256"] != digest(export_path) or raw["models"][forecast.stem]["value"] != value
                or raw["predictions"][forecast.stem]["sha256"] != digest(forecast)):
            raise ValueError(f"Original native evaluation differs under {version}")
        native_proof[version] = {"native": str(native.relative_to(TASK)), "receipt_sha256": digest(native),
                                 "verified": str(verified.relative_to(TASK)), "verified_sha256": digest(verified),
                                 "score": value}

    spec = spec_from_file_location("bundled_local_policy", package / "predict.py")
    bundled = module_from_spec(spec)
    spec.loader.exec_module(bundled)
    tokens, poses, _, prior, _ = assets("TEST")
    official = read(forecast)
    if len(tokens) != 12146 or set(tokens) != set(official):
        raise ValueError("Official and observed scene identities differ")
    expected = np.asarray([official[t] for t in tokens], dtype=np.float32)
    full = bundled.choose(poses[:, :64], prior, poses[:, 64])
    if not np.array_equal(full["poses"].view(np.uint32), expected.view(np.uint32)):
        raise ValueError("Packaged readout does not reproduce all official commands")
    chosen = np.sort(np.r_[np.flatnonzero(full["applied_pull"])[:4], np.flatnonzero(~full["applied_pull"])[:4]])
    if len(chosen) != 8:
        raise ValueError("Real examples must cover both geometry outcomes")

    features, aux, _ = external_observation("sft-g2", "TEST")
    if not np.array_equal(features.tokens[chosen], tokens[chosen]):
        raise ValueError("Causal feature order differs from the native forecasts")
    batch = features.gather(chosen)
    z, query = (batch[k] for k in ("z", "query"))
    state = torch.from_numpy(aux[chosen])
    torch.set_num_threads(1)
    fresh = bundled.load_policy().details(z, query, state)
    legacy = original_policy(SOURCE / "policies/behavior-pull-e80-r400/policy.json", torch.device("cpu"))
    target = legacy(z, query, state).numpy()
    if (not np.array_equal(fresh["poses"].view(np.uint32), target.view(np.uint32))
            or any(not np.array_equal(fresh[k], full[k][chosen]) for k in ("winner_slot", "behavior_slot", "applied_pull"))):
        raise ValueError("The standalone full head differs from the original actor")
    max_error = float(np.abs(fresh["poses"] - expected[chosen]).max())
    if max_error >= 1e-5:
        raise ValueError(f"Unexpected numerical difference to native export: {max_error}")
    np.savez_compressed(package / "example-features.npz", tokens=tokens[chosen], z=z.view(torch.uint16).numpy(),
                        query=query.view(torch.uint16).numpy(), aux=state.numpy())
    np.savez_compressed(package / "reference-trajectories.npz", tokens=tokens[chosen], poses=expected[chosen],
                        **{k: full[k][chosen] for k in ("winner_slot", "behavior_slot", "applied_pull")})

    binding = TASK / "runtime/edge-full-controls/benchmark-v1/TEST/sft-g2/input-binding.json"
    accepted = TASK / "runtime/edge_backbone/sft-g2-formal/TEST/complete.json"
    saved = read(TASK / "runtime/edge-waymo/freeze.json")["backbone"]
    checkpoint = saved["checkpoint"]
    weights = saved["files"][checkpoint + "/model.safetensors"]
    if weights["sha256"] != "e1019667a2986b6c0e5372ef99dd64d196e1a71f1bc09c7522d3ea69904c40cf":
        raise ValueError("The active G2 backbone fingerprint changed")
    verification = {
        "status": "DLC_NATIVE_PAIRED_AND_PACKAGED_POLICY_VERIFIED", "model": forecast.stem,
        "frozen_source_sha256": digest(freeze), "source_B_rows": 6843, "source_B_valid_extended_comfort": 5675,
        "native_test_rows": 12146, "native_test_recordings": 44, "native_receipts": native_proof,
        "common_prediction": str(forecast.relative_to(TASK)), "common_prediction_sha256": digest(forecast),
        "export_sha256": digest(export_path),
        "recorded_candidate_selector": {"rows": len(tokens), "bitwise_all_trajectory_outputs": True,
                                        "geometry_gate_active": int(full["applied_pull"].sum())},
        "feature_replay": {"rows": len(chosen), "tokens": tokens[chosen].tolist(),
                           "bitwise_equal_to_live_registered_plugin": True,
                           "exact_slots_and_gates_to_official_pair": True,
                           "max_absolute_component_error_vs_official": max_error,
                           "active_pull": int(fresh["applied_pull"].sum())},
        "backbone": {"variant": saved["variant"], "checkpoint": checkpoint, "weights_sha256": weights["sha256"],
                     "bytes": weights["bytes"], "upstream_release_revision": "f8951d095de3589b3face1dec3f4394c8ecedb38",
                     "causal_navtest_observation_receipt": str(binding.relative_to(TASK)),
                     "causal_navtest_observation_sha256": digest(binding),
                     "accepted_16_device_feature_receipt": str(accepted.relative_to(TASK)),
                     "accepted_16_device_feature_sha256": digest(accepted)},
        "portable_files": {str(f.relative_to(package)): digest(f) for f in sorted(package.rglob("*"))
                           if f.is_file() and f.suffix in {".py", ".pt", ".npz", ".json"} and f.name != "verification.json"},
    }
    unchanged(package / "verification.json", verification)
    print(verification["feature_replay"], verification["recorded_candidate_selector"], flush=True)


if __name__ == "__main__":
    main()
