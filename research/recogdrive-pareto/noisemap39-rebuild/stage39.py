"""Persistently queue formal R39 SFT after its actual data/resources are ready.

Never changes R38 queues, processes or scientific settings. Existing allocated
devices are acquired only after R38 completion and release of its live locks.
"""
import argparse
from contextlib import ExitStack
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from review39 import atomic


class IdleLoadLease:
    def __init__(self, out):
        self.out = out
        self.control = Path(os.environ["R39_RESOURCE_CONTROL"])
        self.status = Path(os.environ["R39_RESOURCE_STATUS"])
        self.owner = "r39-" + str(os.getpid())
        self.previous = None

    def request(self, mode):
        value = json.loads(self.control.read_text())
        value.update(mode=mode, r39_owner=self.owner,
                     requested_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        atomic(self.control, value)

    def wait(self, state):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            value = json.loads(self.status.read_text())
            if value.get("state") == state and (state != "IDLE_HELD" or not value.get("load_pid")):
                return
            time.sleep(1)
        raise RuntimeError("Synthetic idle-load transition is still pending")

    def acquire(self):
        self.previous = json.loads(self.control.read_text())
        atomic(self.out / "private/sft-resource-previous.json", self.previous)
        self.request("idle")
        self.wait("IDLE_HELD")

    def release(self):
        current = json.loads(self.control.read_text())
        if current.get("r39_owner") == self.owner and self.previous is not None:
            mode = self.previous.get("mode", "load")
            self.request(mode)
            self.wait("LOAD_RUNNING" if mode == "load" else "IDLE_HELD")


def main():
    out = Path(os.environ["OUT39"])
    r38 = Path(os.environ["R39_R38_OUT"])
    with (out / "private/stage.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            completion = out / "public/sft/completion.json"
            if completion.exists() and json.loads(completion.read_text()).get("status") == "completed":
                atomic(out / "public/stage.json", dict(stage="SFT_COMPLETED_RL_IMPLEMENTATION_PENDING"))
                return
            data_parts = len(list((out / "public/control-parts").glob("part-*.json")))
            if data_parts < 807:
                atomic(out / "public/stage.json", dict(stage="WAITING_FOR_DATA", completed_control_parts=data_parts,
                                                       total_control_parts=807, sft_optimizer_steps=0))
                time.sleep(15)
                continue
            r38_events = len(list((r38 / "public/jobs").glob("*.json")))
            if r38_events < 303:
                atomic(out / "public/stage.json", dict(stage="WAITING_FOR_ALLOCATED_DEVICES",
                                                       R38_completed_events=r38_events, R38_total_events=303))
                time.sleep(15)
                continue
            with ExitStack() as devices:
                try:
                    for device in range(16):
                        path = r38 / "private/devices" / (os.environ["HOSTNAME"] + f"-{device}.lock")
                        handle = devices.enter_context(path.open("a"))
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    atomic(out / "public/stage.json", dict(stage="WAITING_FOR_EXISTING_DEVICE_LOCK_RELEASE"))
                    time.sleep(15)
                    continue
                lease = IdleLoadLease(out)
                try:
                    lease.acquire()
                    atomic(out / "public/stage.json", dict(stage="FORMAL_SFT_STARTING", devices=16,
                                                           epochs=20, seed=901931, global_row_batch=128))
                    script = Path(__file__).resolve().parent / "run39.sh"
                    with (out / "logs/sft.log").open("ab", buffering=0) as log:
                        child = subprocess.Popen(["bash", str(script), "sft"], stdout=log, stderr=log,
                                                 stdin=subprocess.DEVNULL, start_new_session=True)
                        atomic(out / "private/sft-process.json", dict(pid=child.pid))
                        code = child.wait()
                    atomic(out / "public/stage.json", dict(stage="SFT_PROCESS_RETURNED", exit_code=code))
                finally:
                    lease.release()
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    main()
