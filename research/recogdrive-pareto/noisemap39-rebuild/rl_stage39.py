"""Queue the second learning stage after actual complete SFT, never before it."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from review39 import atomic
from stage39 import IdleLoadLease


def main():
    out, old = Path(os.environ["OUT39"]), Path(os.environ["R39_R38_OUT"])
    with (out / "private/rl-stage.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            final = out / "public/final/completion.json"
            if final.exists() and json.loads(final.read_text()).get("status") == "completed":
                atomic(out / "public/rl-stage.json", dict(stage="RL_AND_FINAL_EVALUATION_COMPLETED"))
                return
            result = out / "public/rl/completion.json"
            complete = result.exists() and json.loads(result.read_text()).get("status") == "completed"
            source_complete = out / "public/sft/completion.json"
            if not source_complete.exists() or json.loads(source_complete.read_text()).get("status") != "completed":
                atomic(out / "public/rl-stage.json", dict(stage="WAITING_FOR_COMPLETE_SFT", optimizer_steps=0))
                time.sleep(15)
                continue
            preferred = out / "private/sft-development-PDMS-best.json"
            pointer = preferred if preferred.exists() else out / "private/sft-selected-checkpoint.json"
            selection = json.loads(pointer.read_text())
            atomic(out / "private/rl-source.json", selection)
            with ExitStack() as devices:
                try:
                    for device in range(16):
                        path = old / "private/devices" / (os.environ["HOSTNAME"] + f"-{device}.lock")
                        handle = devices.enter_context(path.open("a"))
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    atomic(out / "public/rl-stage.json", dict(stage="WAITING_FOR_EXISTING_DEVICE_LOCK_RELEASE"))
                    time.sleep(15)
                    continue
                lease = IdleLoadLease(out)
                try:
                    lease.acquire()
                    role = "final" if complete else "rl"
                    atomic(out / "public/rl-stage.json", dict(stage="FINAL_NAVTEST_STARTING" if complete else "FORMAL_RL_STARTING", devices=16,
                                                              source_criterion=selection["criterion"], source_step=selection["step"]))
                    script = Path(__file__).resolve().parent / "run39.sh"
                    with (out / "logs" / (role + ".log")).open("ab", buffering=0) as log:
                        child = subprocess.Popen(["bash", str(script), role], stdin=subprocess.DEVNULL,
                                                 stdout=log, stderr=log, start_new_session=True)
                        atomic(out / "private" / (role + "-process.json"), dict(pid=child.pid))
                        code = child.wait()
                    atomic(out / "public/rl-stage.json", dict(stage="FINAL_PROCESS_RETURNED" if complete else "RL_PROCESS_RETURNED", exit_code=code))
                finally:
                    lease.release()
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    main()
