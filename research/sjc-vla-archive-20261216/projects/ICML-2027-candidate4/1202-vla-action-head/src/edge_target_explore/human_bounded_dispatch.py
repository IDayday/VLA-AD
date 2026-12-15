"""Conditionally dispatch the sole r=.25 HUG evaluation on the authorized physical node."""

from pathlib import Path
import socket

from anchor_explore import read, unchanged
from bc_expand import bind
from human_bounded_hug import HUG, HOME, ORIGINAL_HARD, launch, qualified_actor

NODE = "dlch36bkb1sl1c3u"


def main():
    if not socket.gethostname().startswith(NODE + "-"):
        raise ValueError("The conditional HUG slot was signed for h36")
    hard = read(ORIGINAL_HARD)
    if (hard["scenes"], hard["reconstructions"], hard["controller"], hard["devices"]) != (436, 81, "corrected_heading_v1", 16):
        raise ValueError("Cannot dispatch a bounded actor from an incomplete hard result")
    arm, identity = qualified_actor()
    ready = read(HOME / "hug-ready.json")
    engineering = HUG / arm / "smoke" / "complete.json"
    if arm != "human-v2-e40-r25" or ready["same_actual_DSW_model"] != bind(engineering) or ready["exact_role"] != bind(identity):
        raise ValueError("Only the exact one-card-verified r=.25 actor is eligible")
    hd = hard["scores"]["hdscore"]
    valid = hd < .45
    unchanged(HOME / "HUG-conditional-dispatch.json", {"eligible_actor": arm, "hard_native_receipt": bind(ORIGINAL_HARD),
              "actual_hard_HD": hd, "prespecified_cutoff": .45, "bounded_DSW_receipt": bind(engineering),
              "action": "run_one_complete_436" if valid else "not_run_by_preregistration_hard_met_HD",
              "authorized_node": NODE, "released_A_unchanged": True})
    if not valid:
        print("Conditional rho=.25 HUG not run because the full hard run reached .45", flush=True)
        return
    launch("full", NODE)
    native = HUG / arm / "full" / "complete.json"
    unchanged(HOME / "HUG-bounded-complete.json", {"actual_same_actor": arm, "native": bind(native),
              "preregistered_liability": bind(HOME / "HUG-conditional-dispatch.json")})


if __name__ == "__main__":
    main()
