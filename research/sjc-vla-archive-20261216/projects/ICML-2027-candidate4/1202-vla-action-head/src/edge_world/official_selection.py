"""Apply World4Scorer's pinned single-frame selectors to archived, unchanged native logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import teacher

V1 = (1., 1., 0., 5., 5., 2.)
V2 = (10., 13., 6., 14., 15., 2.1)
ARCHIVED_V2 = (10., 13., 6., 14., 15., 2.)


def choose(logits, weights, device):
    ids = []
    with torch.inference_mode():
        for block in np.array_split(logits, max(1, (len(logits) + 255) // 256)):
            scores = teacher.rank(torch.tensor(block, dtype=torch.float32, device=device), weights)
            ids.append(scores.argmax(-1).cpu().numpy().astype(np.int16))
    return np.concatenate(ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", required=True)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--replay", action="store_true", help="Replay selected genuine scenes through the authors' normal predict_step")
    args = p.parse_args()
    if args.cohort.startswith("smoke-"):
        folder = teacher.ROOT / args.cohort
        field = "actual_array_sha256"
    else:
        folder = teacher.ROOT / "exports" / args.cohort
        field = "teacher_npz_sha256"
    raw = folder / "teacher.npz"
    if teacher.sha(raw) != json.loads((folder / "complete.json").read_bytes())[field]:
        raise ValueError("Raw released planner outputs no longer match their receipt")
    with np.load(raw) as z:
        tokens, logits, archived, poses = z["tokens"].astype(str), z["logits"], z["selected"], z["proposals"]
    source = teacher.UPSTREAM / "tools/inertial_reranking/run_navsim_v2.sh"
    if "agent.config.ttc=14 agent.config.ep=15 agent.config.comfort=2.1" not in source.read_text():
        raise ValueError("The pinned author single-frame v2 configuration has changed")
    compare = np.stack([choose(logits, w, args.device) for w in (V1, ARCHIVED_V2)], axis=1)
    if not np.array_equal(compare, archived):
        mismatches = (compare != archived).sum(0)
        raise ValueError(f"Stored raw decisions cannot be reproduced on {args.device}: {mismatches}")
    corrected = np.stack([compare[:, 0], choose(logits, V2, args.device)], axis=1)
    changed = np.flatnonzero(corrected[:, 1] != archived[:, 1])
    tests = sorted(set([*range(min(4, len(tokens))), *changed[:4].tolist()])) if args.replay else []
    if tests:
        agent, type_, wrapper = teacher.initialise(args.device)
        for row, i in zip(teacher.source_rows(tokens[tests].tolist()), tests, strict=True):
            with torch.inference_mode():
                inputs = {k: v.to(args.device) for k, v in teacher.assemble([row], agent, type_).items()}
                for col, w in enumerate((V1, V2)):
                    agent._config.update(dict(zip(teacher.WFIELDS, w, strict=True)))
                    ref = wrapper.predict_step((inputs, {}, [row["token"]]), 0)[row["token"]]["trajectory"].poses
                    if not np.array_equal(ref, poses[i, corrected[i, col]]):
                        raise ValueError(f"Author native single-frame action differs for {row['token']}/{col}")
    out = teacher.ROOT / "author-selection" / args.cohort
    out.mkdir(parents=True, exist_ok=True)
    file = out / "selected.npz"
    np.savez(file, tokens=tokens, selected=corrected, v1_plan=poses[np.arange(len(tokens)), corrected[:, 0]],
             v2_plan=poses[np.arange(len(tokens)), corrected[:, 1]])
    rec = {"status": "AUTHOR_SINGLE_FRAME_SELECTIONS", "cohort": args.cohort, "count": len(tokens), "weights": [V1, V2],
           "archived_v2_weights": ARCHIVED_V2, "archived_selection_exactly_reproduced": True,
           "corrected_v2_different": len(changed), "v1_vs_corrected_v2_different": int((corrected[:, 0] != corrected[:, 1]).sum()),
           "direct_predict_step_scenes": [str(tokens[i]) for i in tests], "device": args.device,
           "raw_npz_sha256": teacher.sha(raw), "selected_sha256": teacher.sha(file),
           "author_script_sha256": teacher.sha(source), "source_sha256": teacher.sha(Path(__file__))}
    (out / "complete.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    main()
