"""Publish separated deployment inputs and physical outcomes for the frozen IL menu."""

import argparse
from hashlib import sha256

import numpy as np

from feedback_data import save_arrays, save_json
from native_il_action_menu import OUT, read, sha


def source():
    path = OUT / "native-il-menu.npz"
    receipt = read(OUT / "acceptance.json")
    if receipt["status"] != "accepted" or receipt["data_sha256"] != sha(path):
        raise ValueError("Frozen three-action source failed verification")
    return path


def write_features(path):
    with np.load(path, allow_pickle=False) as x:
        ids = x["token"]
        positions = x["local_xy_yaw"]
        metres = x["metres"]
    if (len(ids) != len(set(ids)) or len(ids) != 195 or positions.shape != (195, 3, 17, 3)
            or metres.shape != (195, 3) or not np.isfinite(positions).all() or not np.isfinite(metres).all()
            or np.any(metres < 0) or np.any(positions[:, :, 0] != 0)):
        raise ValueError("Unexpected shape or invalid score-free candidate geometry")
    output = OUT / "features.npz"
    save_arrays(output, id=ids, local_xy_yaw=positions, nominal_metres=metres)
    save_json(OUT / "features-acceptance.json", {"cases": len(ids), "sha256": sha(output),
              "fields": ["id", "local_xy_yaw", "nominal_metres"],
              "local_xy_yaw_shape": list(positions.shape), "nominal_metres_shape": list(metres.shape),
              "ordered_id_sha256": sha256_ids(ids), "status": "accepted"})
    print(f"Score-free features {len(ids)} cases: {output}", flush=True)


def sha256_ids(ids):
    return sha256(b"\n".join(key.encode() for key in ids.tolist())).hexdigest()


def write_labels(path):
    with np.load(path, allow_pickle=False) as x:
        ids = x["token"]
        world = x["world"]
        contacts, first_hit = x["contact"], x["first_contact_step"]
        scores, reference = x["score"], x["reference_metres"]
    if (contacts.shape != (195, 2, 3) or scores.shape != contacts.shape or first_hit.shape != contacts.shape
            or world.tolist() != ["slow", "fast"] or not np.isfinite(scores).all() or np.any(reference <= 0)
            or not np.array_equal(contacts, first_hit >= 0) or np.any(scores[contacts] != 0)):
        raise ValueError("Unexpected geometry feedback labels")
    output = OUT / "labels.npz"
    save_arrays(output, id=ids, world=world, foreground_contact=contacts, first_contact_step=first_hit,
                score_nominal_proceed=scores, nominal_proceed_metres=reference)
    save_json(OUT / "labels-acceptance.json", {"cases": len(ids), "sha256": sha(output),
              "cells_shape": list(contacts.shape), "world": world.tolist(),
              "ordered_id_sha256": sha256_ids(ids), "status": "accepted"})
    print(f"Physical outcomes {len(ids)} cases: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "labels", "both"))
    args = parser.parse_args()
    input_file = source()
    if args.stage != "labels":
        write_features(input_file)
    if args.stage != "features":
        write_labels(input_file)
