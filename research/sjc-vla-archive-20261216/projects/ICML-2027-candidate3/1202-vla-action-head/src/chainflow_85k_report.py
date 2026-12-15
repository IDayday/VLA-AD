"""Summarize or compare ChainFlow 85k native scores by action-training provenance."""

import argparse
from pathlib import Path
import sys

import numpy as np

from chainflow_85k import TASK, as_json, published, roster

sys.path.insert(0, str(TASK / "src/native"))
from paired_native import contrasts, load_scores, native_rows
import score


POLICY = "chainflow-vla-85k"


def main(args):
    parent_rows, roster_sha = roster(args.panel)
    parent_tokens = [row["token"] for row in parent_rows]
    rows, selected_roster_sha = parent_rows, roster_sha
    if args.select_panel is not None:
        rows, selected_roster_sha = roster(args.select_panel)
        selected_logs = {row["log_name"] for row in rows}
        if {row["token"] for row in rows} != {
                row["token"] for row in parent_rows if row["log_name"] in selected_logs}:
            raise ValueError("TUNE projection must preserve every frame of each selected log for native EC")
    tokens = [row["token"] for row in rows]
    fields = score.V1_FIELDS if args.version == "v1.1" else score.V2_FIELDS
    native_root = TASK / "evidence/native/chainflow-85k" / args.panel / args.version
    arm_spec = native_rows(native_root, [POLICY], rows[0]["split"], args.version, parent_tokens)
    arm = load_scores(arm_spec[0], tokens, parent_tokens, fields, False).loc[tokens, list(fields)].to_numpy()
    control_spec = []
    control = []
    if args.control:
        for run, policy in args.control:
            count = score.read(Path(run) / "summary.json")["tokens"]
            sealed_roster = parent_tokens if count == len(parent_tokens) else tokens
            specs = native_rows(Path(run), [policy], rows[0]["split"], args.version, sealed_roster)
            control_spec.extend(specs)
            control.append(load_scores(specs[0], tokens, sealed_roster, fields, False).loc[tokens, list(fields)].to_numpy())

    author_train = np.array([row["author_split"] == "train" for row in rows])
    author_recording = np.array([row["author_train_recording"] for row in rows])
    sessions = np.array([row["session"] for row in rows])
    outcomes = {}
    for name, mask in (
        ("complete_panel", np.ones(len(rows), dtype=bool)),
        ("author_train_overlap", author_train),
        ("held_out_from_author_action_training", ~author_train & ~author_recording),
        ("author_val_frames_from_author_train_recordings", ~author_train & author_recording),
    ):
        if not mask.any():
            continue
        index = np.flatnonzero(mask)
        metrics = {}
        for j, field in enumerate(fields):
            values = arm[index, j]
            present = np.isfinite(values)
            if present.any():
                metrics[field] = {"mean": float(values[present].mean()), "count": int(present.sum())}
        outcome = {"tokens": int(mask.sum()), "source_recordings": len(set(sessions[mask])), "chainflow": metrics}
        if control:
            stats = contrasts([arm[mask]], [array[mask] for array in control], sessions[mask], fields,
                              args.draws, args.seed)
            outcome["chainflow_minus_control"] = {
                key: {"chainflow": value.pop("arm"), "control": value.pop("IL"),
                      "chainflow_each_stream": value.pop("arm_each_stream"),
                      "control_each_stream": value.pop("IL_each_stream"), **value}
                for key, value in stats.items()
            }
        outcomes[name] = outcome
    published(args.output, as_json({
        "status": "PASS", "panel": args.panel, "projected_panel": args.select_panel,
        "version": args.version, "roster_sha256": roster_sha, "selected_roster_sha256": selected_roster_sha,
        "units": "fraction", "n_bootstrap_draws": args.draws if control else 0, "seed": args.seed if control else None,
        "chainflow": arm_spec, "controls": control_spec, "strata": outcomes,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=("train", "tune", "dev", "confirmation", "dsw", "gate"))
    parser.add_argument("--select-panel", choices=("dev", "confirmation"))
    parser.add_argument("--version", required=True, choices=("v1.1", "v2.2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", nargs=2, action="append", metavar=("NATIVE_RUN_DIR", "POLICY"))
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261202)
    options = parser.parse_args()
    if not 100 <= options.draws <= 100000 or not options.output.resolve().is_relative_to(TASK / "evidence"):
        parser.error("Use 100–100000 draws and an output below task-local evidence")
    if options.select_panel is not None and options.panel != "tune":
        parser.error("Dev/confirmation projection requires a complete scored TUNE panel")
    main(options)
