"""Serve an epoch-4 actor through the frozen HUGSIM checkpoint interface."""

import argparse
from multiprocessing.connection import Connection
import os
from pathlib import Path
import traceback

from native_agent import EARLY, load_legacy_actor, native_agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fd", type=int)
    args = parser.parse_args()
    legacy = load_legacy_actor("batch4_hugsim_actor", EARLY / "hugsim_actor.py")
    if os.environ["SFT_BENCHMARK_VARIANT"] == "coc":
        native = native_agent()
        legacy.OPTIONS = native.PREPROCESS_PROMPT

        class CoCClosedLoopAgent(native.NativeAgent):
            item = legacy.ClosedLoopAgent.item
            reset = legacy.ClosedLoopAgent.reset

            def predict(self, case, seed, check=False):
                trajectory, _ = super().predict(case, seed, check)
                return trajectory

        legacy.ClosedLoopAgent = CoCClosedLoopAgent
    with Connection(args.fd) as connection:
        try:
            legacy.serve(connection, args.checkpoint)
        except EOFError:
            pass
        except Exception:
            connection.send(dict(status="FAILED", error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
