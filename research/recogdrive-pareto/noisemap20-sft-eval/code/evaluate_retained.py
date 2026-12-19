"""Monitor a private preservation index. Supports already-running 200 epoch trials."""
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
from cadence import epochs

root = Path(os.environ["P1"])
code = Path(__file__).resolve().parent
if not (code / "curve.sh").is_file():
    code = code.parents[1] / "noisemap19-sft-results" / "code"
legacy_points = (1, 5, 20, 50, 100, 150, 200)


def report_path(run, e):
    if e == 1 and run in ("B-19", "D0-19"):
        old = root / "epoch1" / run.split("-")[0] / "report.json"
        if old.is_file():
            return old
    return root / "curves" / str(e) / run / "report.json"


def pending(runs, end, legacy):
    points = [i for i in epochs(end) if not legacy or i not in legacy_points]
    need = 0
    tasks = {}
    for name in runs:
        base = root / "sota" / name
        idx = base / "index.json"
        if not idx.exists():
            need += len(points)
            continue
        saved = json.loads(idx.read_text())["snapshots"]
        for e in points:
            if report_path(name, e).is_file():
                continue
            need += 1
            if e not in saved:
                continue
            variants = sorted(base.glob(f"epoch{e:03d}-step*-*.json"))
            assert variants
            metadata = json.loads(variants[0].read_text())
            path = base / metadata["file"]
            assert metadata["epoch"] == e and path.stat().st_size == metadata["bytes"]
            tasks.setdefault(e, []).append((name, path))
    return need, tasks


def evaluate(epoch, tasks):
    folder = root / "curves" / str(epoch)
    specs = [f"{run}:{run.split('-')[0]}:{path}" for run, path in tasks]
    print("scoring", epoch, [r for r, f in tasks], flush=True)
    subprocess.run(
        ["bash", str(code / "curve.sh"), str(folder), *specs, "--limit", "64"],
        check=True,
    )
    env = dict(os.environ, WORKERS=os.environ.get("WORKERS", "20"))
    subprocess.run(
        [
            sys.executable,
            "-Bu",
            str(code / "score_curve.py"),
            *[str(folder / r) for r, f in tasks],
        ],
        env=env,
        check=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--node", required=True)
    ap.add_argument("--end", type=int, default=200)
    ap.add_argument("--legacy-running", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    base = root / "sota"
    base.mkdir(exist_ok=True)
    lock = (base / (args.node + "-curves.lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        try:
            need, jobs = pending(args.runs, args.end, args.legacy_running)
            if args.dry_run:
                print("pending", need, "ready", sorted(jobs))
                break
            f = base / (args.node + "-curves.json")
            f.with_suffix(".tmp").write_text(
                json.dumps(
                    dict(
                        utc=time.time(),
                        pending=need,
                        ready=sorted(jobs),
                        legacy=args.legacy_running,
                    )
                )
            )
            f.with_suffix(".tmp").replace(f)
            if need == 0:
                break
            for e in sorted(jobs):
                evaluate(e, jobs[e])
        except Exception:
            if args.dry_run:
                raise
            traceback.print_exc()
        time.sleep(35)


if __name__ == "__main__":
    main()
