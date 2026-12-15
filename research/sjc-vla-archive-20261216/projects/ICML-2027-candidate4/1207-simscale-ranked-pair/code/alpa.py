"""Evaluate each original or SimScale-expanded ranked-pair actor on eval875."""
import os
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parents[1]
ORIGINAL = HOME.parent / "1202-vla-action-head"
sys.path.insert(0, str(ORIGINAL / "src/edge_external"))
import policy

MODES = ("original", "synthetic")


def few_arguments():
    mode = os.environ["C4_SCALE_ALPA_MODE"]
    if mode not in MODES:
        raise ValueError("Expected original or synthetic model")
    return tuple("c4-scale-"+mode+"-"+role+"-p6-r3" for role in ("a","b"))


def checkpoint(arm):
    return HOME / "inputs/policies" / (arm+".json")


def identities():
    return {arm:{"policy": policy.sha(checkpoint(arm)), "actor": policy.sha(HOME/"code/action.py"),
                 "adapter": policy.sha(Path(__file__))} for arm in few_arguments()}


def attach(arm, **settings):
    from action import load_policy
    from actor_extension import OnePlan
    if arm not in few_arguments():
        raise ValueError("Requested actor is outside the selected evaluation pair")
    edge = policy.G2("expert", **settings)
    edge.arm = arm
    edge.head = OnePlan(load_policy(checkpoint(arm), device=edge.device))
    return edge


def alpa_actor():
    import alpa_policy_server as server

    server.ARMS = few_arguments()
    server.G2 = attach
    sys.argv[1:] = sys.argv[2:]
    server.main()


def runner():
    import alpa_runner as evaluation

    evaluation.ARMS = few_arguments()
    evaluation.weights = identities
    evaluation.RUNTIME = HOME/"results"
    evaluation.SFT_PYTHON = HOME/"code/alpa_driver.sh"
    evaluation.__file__ = __file__
    evaluation.main()


if __name__ == "__main__":
    if sys.argv[1] == "actor":
        alpa_actor()
    else:
        runner()
