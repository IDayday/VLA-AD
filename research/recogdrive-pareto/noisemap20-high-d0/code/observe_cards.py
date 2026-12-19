"""Read-only diagnostics. Run on one node during training. No process identifiers exported."""
import collections, json, os, subprocess, sys, time
from pathlib import Path


def query(kind, fields):
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-" + kind + "=" + fields,
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return [
        [s.strip() for s in row.split(",")] for row in text.splitlines() if row.strip()
    ]


def take():
    dev = query("gpu", "index,uuid,memory.used,utilization.gpu")
    tasks = query("compute-apps", "gpu_uuid,pid,used_memory")
    by_card = collections.defaultdict(list)
    for k, p, m in tasks:
        by_card[k].append(int(m.split()[0]))
    cards = [
        dict(index=int(i), mib=int(m), percent=int(u), tasks_mib=sorted(by_card[k]))
        for i, k, m, u in sorted(dev, key=lambda t: int(t[0]))
    ]
    runs = {}
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = path.read_bytes().decode(errors="replace").split("\0")
            if len(argv) < 4 or not argv[1].endswith("torchrun"):
                continue
            entry = next(
                (
                    i
                    for i, a in enumerate(argv)
                    if Path(a).name in ("train_high.py", "train.py")
                ),
                None,
            )
            if entry is None:
                continue
            dest = Path(argv[entry + 2])
            env = path.with_name("environ").read_bytes().split(b"\0")
            group = (
                next(v for v in env if v.startswith(b"CUDA_VISIBLE_DEVICES="))
                .decode()
                .split("=")[1]
            )
            name = ("high-" if "train_high" in argv[entry] else "") + dest.name
            log = dest / "progress.jsonl"
            events = log.read_text().splitlines()
            row = json.loads(events[-1])
            assert name not in runs
            runs[name] = dict(
                cards=list(map(int, group.split(","))),
                epoch=row["epoch"],
                step=row["step"],
                age_s=round(time.time() - log.stat().st_mtime, 1),
                phase=row["phase"],
            )
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
    return dict(utc=round(time.time(), 2), cards=cards, runs=runs)


if __name__ == "__main__":
    records = []
    for i in range(int(sys.argv[2])):
        if i:
            time.sleep(float(sys.argv[3]))
        sample = take()
        records.append(sample)
        print(
            i,
            {k: r["step"] for k, r in sample["runs"].items()},
            collections.Counter(len(c["tasks_mib"]) for c in sample["cards"]),
            flush=True,
        )
        out = Path(sys.argv[1])
        out.with_suffix(".tmp").write_text(json.dumps(records, indent=2) + "\n")
        out.with_suffix(".tmp").replace(out)
