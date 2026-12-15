"""Persistent correction queue with four inference and three scoring workers."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import time
import traceback

from common import MAIN_SEED, SEEDS, WORK, case_for, exclusive, original, read, write

REQUESTS = WORK / "requests"
INCOMING = WORK / "incoming"
SAFETY = ("no_at_fault_collisions", "drivable_area_compliance")


def submit(token, attempt, path, *, smoke=False):
    case = case_for(token)
    text = path.read_text(encoding="utf-8") if path else None
    if not smoke and (attempt not in "123456789" or len(attempt) != 1 or not text
                      or not (WORK / "evidence" / token / "scene.json").is_file()):
        raise ValueError("Use attempt 1–9 with a correction and completed case evidence")
    if text == original(case)["assistant_text"]:
        raise ValueError("Correction matches the original assistant content")
    directory = REQUESTS / token / (f"smoke-{attempt}" if smoke else attempt)
    with exclusive(directory.parent / ".submit.lock", wait=True):
        request = {"token": token, "text": text, "smoke": smoke}
        target = directory / "request.json"
        if target.is_file():
            if read(target) != request:
                raise ValueError("Attempt already holds a different proposal")
        else:
            if not smoke:
                previously_tested = {read(p)["text"] for p in directory.parent.glob("*/request.json")}
                previously_tested.discard(None)
                if text in previously_tested:
                    raise ValueError("This correction already has a receipt for the scene")
                if len(previously_tested) >= 9:
                    raise ValueError("The scene has already used all nine correction attempts")
            if not smoke and attempt != "1":
                prev = directory.parent / str(int(attempt) - 1) / "decision.json"
                if not prev.is_file() or read(prev)["status"] in ("accepted", "error"):
                    raise ValueError("Previous attempt must finish as a scientific non-pass before retrying")
            write(target, request)
        if not (directory / "decision.json").is_file():
            write(INCOMING / f"{token}-{directory.name}.json", {"directory": str(directory)})
    return directory


def available(directory, request):
    main = directory / f"{MAIN_SEED}.score.json"
    if request["text"] is not None and main.is_file() and read(main)["pass"]:
        return (MAIN_SEED, *(seed for seed in SEEDS if seed != MAIN_SEED))
    return (MAIN_SEED,)


def assess(baseline, metrics):
    targets = [key for key in SAFETY if baseline[key] == 0]
    if not targets:
        raise ValueError("Missing baseline zero-trigger score")
    safe = all(metrics[key] >= baseline[key] for key in SAFETY)
    improved = metrics["score"] > baseline["score"]
    fixed = all(metrics[key] == 1 for key in targets)
    return {"pass": safe and improved and fixed, "safe": safe, "improved": improved,
            "target_restored": fixed, "targets": targets, "baseline_metrics": baseline}


def decide(directory, req, seeds):
    rows = [read(directory / f"{seed}.score.json") for seed in seeds]
    if req["smoke"] and req["text"] is None:
        exact = rows[0]["metrics"] == rows[0]["baseline_metrics"]
        parity = read(directory / f"{MAIN_SEED}.inference.json")["parity"]
        status = "parity" if exact and parity["exact"] else "parity_mismatch"
    elif len(rows) == 3 and rows[0]["pass"] and any(r["pass"] for r in rows[1:]) and all(r["safe"] for r in rows):
        status = "accepted"
    elif any(not r["safe"] for r in rows):
        status = "worse"
    elif any(r["improved"] for r in rows):
        status = "partial"
    else:
        status = "ineffective"
    return {"status": status, "seeds": seeds, "rows": rows,
            "mean_pdms": sum(r["metrics"]["score"] for r in rows) / 3 if len(rows) == 3 else None}


def complete(directory, req):
    expected = available(directory, req)
    if all((directory / f"{seed}.score.json").is_file() for seed in expected):
        write(directory / "decision.json", decide(directory, req, expected))


def inference_job(engine, seed, case, req, directory):
    return engine(case, seed, req["text"])


def score_job(engine, seed, case, req, directory):
    proposal = read(directory / f"{seed}.inference.json")
    score = engine(case, proposal["submitted_trajectory"])
    evidence = WORK / "evidence" / req["token"] / "scene.json"
    if evidence.is_file():
        from evidence import plot
        plot(score, read(evidence)["ego_history"], directory / f"{seed}.trajectory.png")
    return {**score, **assess(case["scores"][str(seed)], score["metrics"])}


def worker(role, rank, jobs, events):
    if role == "inference":
        from inference import Inference
        engine, action = Inference(), inference_job
    else:
        from scoring import Scoring
        engine, action = Scoring(), score_job
    write(WORK / "service" / f"{role}-{rank}.json", {"pid": os.getpid()})
    events.put(("ready", role, None, None, None))
    while True:
        directory, seed, req = jobs.get()
        try:
            result = action(engine, seed, case_for(req["token"]), req, directory)
            write(directory / f"{seed}.{role}.json", result)
        except Exception:
            events.put(("error", role, directory, seed, traceback.format_exc()))
        else:
            events.put(("done", role, directory, seed, None))


class Dispatch:
    def __init__(self, jobs):
        self.pending = {}
        self.seen = set()
        self.capacity = dict.fromkeys(jobs, 0)
        self.jobs = jobs

    def add(self, directory, marker=None):
        if directory in self.seen:
            if marker is not None and directory not in self.pending:
                marker.unlink(missing_ok=True)
            return
        self.seen.add(directory)
        if (directory / "decision.json").exists():
            if marker is not None:
                marker.unlink(missing_ok=True)
            return
        req = read(directory / "request.json")
        state = {(role, seed) for seed in SEEDS for role in self.jobs
                 if (directory / f"{seed}.{role}.json").is_file()}
        self.pending[directory] = {"req": req, "done": state, "busy": set()}
        self.finalize(directory)

    def finalize(self, directory):
        item = self.pending[directory]
        req, done = item["req"], item["done"]
        if ("score", MAIN_SEED) not in done:
            return
        seeds = available(directory, req)
        if all(("score", seed) in done for seed in seeds):
            write(directory / "decision.json", decide(directory, req, seeds))
            self.remove(directory)

    def remove(self, directory):
        self.pending.pop(directory)
        (INCOMING / f"{directory.parent.name}-{directory.name}.json").unlink(missing_ok=True)

    def event(self, event):
        kind, role, directory, seed, message = event
        self.capacity[role] += 1
        if kind == "ready" or directory not in self.pending:
            return
        item = self.pending[directory]
        item["busy"].discard((role, seed))
        if kind == "error":
            write(directory / "decision.json", {"status": "error", "seed": seed, "stage": role,
                                                 "traceback": message})
            self.remove(directory)
        else:
            item["done"].add((role, seed))
            self.finalize(directory)

    def scan(self):
        for path in INCOMING.glob("*.json"):
            try:
                item = read(path)
            except FileNotFoundError:
                continue
            self.add(Path(item["directory"]), path)

    def schedule(self):
        for directory, item in self.pending.items():
            req, done, busy = item["req"], item["done"], item["busy"]
            if ("score", MAIN_SEED) not in done:
                seeds = (MAIN_SEED,)
            else:
                if "seed_plan" not in item:
                    item["seed_plan"] = available(directory, req)
                seeds = item["seed_plan"]
            for seed in seeds:
                role = "score" if ("inference", seed) in done else "inference"
                key = role, seed
                if self.capacity[role] and key not in done and key not in busy:
                    busy.add(key)
                    self.capacity[role] -= 1
                    self.jobs[role].put((directory, seed, req))
            if not any(self.capacity.values()):
                break


def serve():
    import signal

    with exclusive(WORK / "service.lock"):
        context = mp.get_context("spawn")
        counts = {"inference": 4, "score": 3}
        jobs = {role: context.Queue() for role in counts}
        events = context.Queue()
        workers = [context.Process(target=worker, args=(role, rank, jobs[role], events), name=f"{role}-{rank}")
                   for role, count in counts.items() for rank in range(count)]

        def stop(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        try:
            for proc in workers:
                proc.start()
            dispatcher = Dispatch(jobs)
            for path in sorted(REQUESTS.glob("*/*/request.json")):
                dispatcher.add(path.parent)
            next_scan = 0.0
            while True:
                for proc in workers:
                    if proc.exitcode is not None:
                        raise RuntimeError(f"{proc.name} exited with code {proc.exitcode}")
                if time.monotonic() >= next_scan:
                    dispatcher.scan()
                    next_scan = time.monotonic() + 0.8
                dispatcher.schedule()
                try:
                    event = events.get(timeout=0.4)
                except Empty:
                    continue
                dispatcher.event(event)
        except KeyboardInterrupt:
            pass
        finally:
            for proc in workers:
                if proc.is_alive():
                    proc.terminate()
            for proc in workers:
                if proc.pid is not None:
                    proc.join(8)
                    if proc.is_alive():
                        proc.kill()
                        proc.join()
                (WORK / "service" / f"{proc.name}.json").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("serve")
    for cmd in ("submit", "wait"):
        request = commands.add_parser(cmd)
        request.add_argument("token")
        request.add_argument("attempt")
        request.add_argument("--smoke", action="store_true")
        if cmd == "submit":
            request.add_argument("text", type=Path, nargs="?")
        else:
            request.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if args.operation == "serve":
        serve()
    elif args.operation == "submit":
        print(submit(args.token, args.attempt, args.text, smoke=args.smoke))
    else:
        case_for(args.token)
        directory = REQUESTS / args.token / (f"smoke-{args.attempt}" if args.smoke else args.attempt)
        target = directory / "decision.json"
        stop = time.monotonic() + args.timeout
        while not target.is_file() and time.monotonic() < stop:
            time.sleep(0.5)
        print(target.read_text() if target.is_file() else "PENDING", end="\n")


if __name__ == "__main__":
    main()
