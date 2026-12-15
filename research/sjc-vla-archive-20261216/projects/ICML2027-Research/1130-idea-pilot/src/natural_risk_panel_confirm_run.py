"""Run previously frozen candidate and PDMS code in an isolated confirmation root."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import natural_risk_panel_eval as original_eval
import natural_risk_panel_mix as mixed
import natural_risk_panel_mix_eval as mixed_eval
import natural_risk_panel_run as original
from natural_risk_panel_confirm import MANIFEST, ROOT
from natural_risk_panel_confirm_freeze import PLAN
from qwen_cohort import digest, read, write_local

REGISTRATION = ROOT / "registration.json"
MIX = ROOT / "mixed-menu"


def bind(stack):
    stack.enter_context(patch.multiple(original, MANIFEST=MANIFEST, OUT=ROOT, PLAN=PLAN, REGISTRATION=REGISTRATION))
    stack.enter_context(patch.multiple(original_eval, MANIFEST=MANIFEST, OUT=ROOT, REGISTRATION=REGISTRATION))
    stack.enter_context(patch.multiple(mixed, MANIFEST=MANIFEST, OUT=ROOT, MIX=MIX, PROTOCOL=PLAN))
    stack.enter_context(patch.multiple(mixed_eval, MANIFEST=MANIFEST, OUT=ROOT, MIX=MIX, PROTOCOL=PLAN))


def register():
    drive_lock = ROOT / "drive-lock.json"
    rule = read(drive_lock)
    if rule["manifest_sha256"] != digest(MANIFEST) or rule["official_or_future_labels_opened"]:
        raise ValueError("The new drive roster did not freeze from history-only inputs")
    original.register()
    if not (ROOT / "evaluation-registration.json").exists():
        old = original.PILOT / "results/natural-risk-panel"
        paths = [Path(__file__), Path(original_eval.__file__), Path(mixed.__file__), Path(mixed_eval.__file__),
                 old / "mixed-menu-protocol.md", drive_lock]
        write_local(ROOT / "evaluation-registration.json", {"registration_sha256": digest(REGISTRATION),
                   "target_outcomes_opened": False, "unchanged_previous_recipe": True,
                   "sources_sha256": {str(p): digest(p) for p in paths}})


def verify():
    freeze = read(ROOT / "evaluation-registration.json")
    if freeze["registration_sha256"] != digest(REGISTRATION) or any(digest(Path(p)) != h for p,h in freeze["sources_sha256"].items()):
        raise ValueError("The independent confirmation protocol changed")


def probes():
    lock = ROOT / "choices-lock.json"
    selector = read(lock)
    roster = read(MANIFEST)["cases"]
    if selector["cases"] != len(roster):
        raise ValueError("Probe publication requires all score-blind original choices")
    hashes = {}
    for row in roster:
        token = row["query"]["token"]
        path = ROOT / "choices" / (token + ".json")
        if digest(path) != selector["choices_sha256"][token]:
            raise ValueError("Probe candidate provenance changed")
        actions = read(path)["actions"][-4:]
        if tuple(a["candidate_name"] for a in actions) != original.PROBES:
            raise ValueError("Probe candidate layout changed")
        out = ROOT / "probe-submissions" / (token + ".json")
        write_local(out, {"token": token, "original_choices_sha256": digest(path), "actions": actions})
        hashes[token] = digest(out)
    write_local(ROOT / "probe-submission-lock.json", {"manifest_sha256": digest(MANIFEST),
               "original_choices_lock_sha256": digest(lock), "cases": len(hashes), "probe_candidate_sha256": hashes})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "perception", "inference", "choose", "probes", "mix_freeze",
                "mix_choose", "original_score", "original_summarize", "mix_score", "mix_summarize"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    with ExitStack() as stack:
        bind(stack)
        if args.stage == "register":
            register()
            return
        verify()
        actions = {"perception": lambda: original.perception(None), "inference": lambda: original.infer(None),
                   "choose": lambda: original.choose(None, args.follow, args.workers), "probes": probes,
                   "mix_freeze": mixed.freeze, "mix_choose": lambda: mixed.choices(args.workers),
                   "original_score": original_eval.score, "original_summarize": original_eval.summarize,
                   "mix_score": mixed_eval.score, "mix_summarize": mixed_eval.summarize}
        actions[args.stage]()


if __name__ == "__main__":
    main()
