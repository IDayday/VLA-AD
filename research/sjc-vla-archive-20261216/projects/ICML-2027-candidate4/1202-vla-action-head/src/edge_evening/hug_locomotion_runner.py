"""Use the original simulator and retain the condition applied at each control step."""

import argparse
from multiprocessing.connection import Connection
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

import hug
from hug_locomotion import ALIAS, TASK


def actor(args):
    sys.path.insert(0, str(TASK / "src/edge_hugsim"))
    import actor as original

    class Annotated(original.LiveG2):
        def forward(self, step, rgb, info, seed):
            control, audit = super().forward(step, rgb, info, seed)
            audit["conditional_longitudinal_projection"] = {k:v[0] for k,v in self.head.last_rollout.items()}
            return control, audit

    values = original.read(args.protocol)
    original.LiveG2 = Annotated
    with Connection(args.fd) as pipe:
        try:
            original.serve(pipe, values["models"][args.arm], values["engineering"])
        except EOFError:
            pass
        except BaseException:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise


def simulator(args):
    open_process = subprocess.Popen
    launcher = Path(__file__).resolve()
    original = str(hug.simulator_run.HERE / "actor.py")

    def run(cmd, *more, **kwargs):
        argv = list(cmd)
        if original in argv:
            at = argv.index(original)
            argv[at:at+1] = [str(launcher), "actor"]
        return open_process(argv, *more, **kwargs)

    with patch.object(hug, "__file__", str(launcher)), patch.object(subprocess, "Popen", run):
        (hug.launch if args.action == "launch" else hug.work)(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    child = actions.add_parser("actor")
    child.add_argument("--fd", type=int, required=True)
    child.add_argument("--protocol", type=Path, required=True)
    child.add_argument("--arm", choices=(ALIAS,), required=True)
    for name in ("launch", "worker"):
        p = actions.add_parser(name)
        p.add_argument("controller", choices=("corrected_heading_v1",))
        p.add_argument("arm", choices=(ALIAS,))
        p.add_argument("stage", choices=("smoke", "full"))
        p.add_argument("--rank", type=int, default=0)
    a = parser.parse_args()
    (actor if a.action == "actor" else simulator)(a)
