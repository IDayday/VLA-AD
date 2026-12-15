"""Pair the sole v1 A replay if its conditional native window ran."""

from anchor_explore import read, unchanged
from bc_expand import bind
from human_a_v1_hug_runtime import main, replay


if __name__ == "__main__":
    p = replay.HOME / "HUG-conditional-dispatch.json"
    state = read(p)
    if state["action"] == "eligible_for_one_A_HUG":
        main("report")
    else:
        unchanged(replay.HOME / "HUG-not-run.json", {"actual_conditional_choice": bind(p), "no_native_HUG_score_created": True})
