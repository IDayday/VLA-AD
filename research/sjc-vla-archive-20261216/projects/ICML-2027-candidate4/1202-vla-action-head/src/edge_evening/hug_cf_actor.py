"""Use the original actor loop with one explicitly tagged forced-action step."""

import argparse
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import traceback


TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src/edge_hugsim"))
import actor as native


class Intervened(native.LiveG2):
    def __init__(self, entry, engineering):
        super().__init__(entry, engineering)
        self.intervention = entry["intervention"]

    def forward(self, step, rgb, info, seed):
        spec = self.intervention
        # This step index exists only in the experimental intervention, never in the evaluated policy.
        self.head.mode = spec["forced"] if step == spec["step"] else spec["common_policy"]
        plan, trace = super().forward(step, rgb, info, seed)
        trace["fixed_head_in_this_step"] = self.head.mode
        return plan, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    cfg = native.read(args.protocol)
    if not cfg["engineering"]:
        raise ValueError("Full prefix observation signatures are required for the intervention")
    native.LiveG2 = Intervened
    with Connection(args.fd) as pipe:
        try:
            native.serve(pipe, cfg["models"][args.arm], engineering=True)
        except EOFError:
            pass
        except BaseException:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise
