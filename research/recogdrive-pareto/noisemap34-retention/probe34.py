"""R34-1. Forced cruise/deceleration with common draws. Only log sums leave OUT34."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import lzma
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / sibling) for sibling in
                ("noisemap33-replay", "noisemap32-dial", "noisemap28-research")]
REF_SEED = 901931
REQUESTS = (1, 3)
KEYS = tuple(range(340101, 340109))
PAIRS = tuple((z, k) for z in REQUESTS for k in KEYS)


def cohorts(panel, split):
    """Freeze populations with offline witnesses and R32 D0 only."""
    take = np.flatnonzero(panel.multi & (split[panel.rows] != 0))
    eligible = panel.support[take][:, REQUESTS].all(1)
    y = panel.old["audit"][take][:, REQUESTS]
    delivered = (y[..., 7] == 1) & (y[..., 8] == np.array(REQUESTS)[None, :, None])
    high = delivered & (y[..., 0] >= .90)
    masks = dict(multi=np.ones(len(take), dtype=bool), dual_support=eligible,
                 dual_w=eligible & delivered.any(-1).all(-1),
                 dual_w90=eligible & high.any(-1).all(-1))
    return take, masks, high


def continuous(state):
    """Evaluation-only intermediate speeds on the fixed 0.1 s state grid."""
    n = len(state)
    if state.ndim != 3 or state.shape[1] != 41 or state.shape[2] < 5:
        return dict(mid_known=np.zeros(n,bool), mad_v0=np.zeros(n), drop2=np.zeros(n))
    speed = np.linalg.norm(state[..., 3:5],axis=-1)
    ok = np.isfinite(speed).all(1)
    safe = np.where(ok[:, None], speed, 0.)
    return dict(mid_known=ok, mad_v0=np.abs(safe[:,5:36]-safe[:,0:1]).mean(1),
                drop2=safe[:,0]-safe[:,20])


def score_plans(job):
    """Private CPU worker, same simulator and velocity states as R33."""
    import sim32
    from semantic import observe
    row, plans = job
    buf = lzma.decompress(sim32.replay.retry(lambda: sim32.replay.metric(sim32.rows[row]).read_bytes()))
    m, w, cache = sim32.replay.sim(buf, plans, False)
    state = sim32.replay.tr.sim.latest[1:]
    ego = cache.ego_state.rear_axle
    actual = sim32.classify(sim32._relative(w, [ego.x, ego.y, ego.heading]))
    obs = [observe(cache, state[i], m[i], z) for i, (z, _) in enumerate(PAIRS)]
    pack = dict(score=m[:, 0], passed=sim32._passed(m), actual=actual,
                nc=m[:, 1], dac=m[:, 2], progress=m[:, 3], ttc=m[:, 4], comfort=m[:, 5])
    pack.update(continuous(state))
    for k in ("known", "success", "decel", "speed_delta", "near_request",
              "margin_known", "source_state_velocity"):
        pack[k] = np.asarray([x[k] for x in obs])
    return {k: np.asarray(x).reshape(2, len(KEYS)) for k, x in pack.items()}


def events(pack):
    """[scene, request, draw]. Missing speed or uncertain bands stay unknown."""
    matched = pack["actual"] == np.array(REQUESTS)[None, :, None]
    passed = pack["passed"] == 1
    high = pack["score"] >= .90
    speed = pack["source_state_velocity"] > 0
    known = speed & (pack["known"] > 0)
    physical = known & (pack["success"] > 0)
    return dict(physical=physical, upper=physical | ~known, known=known, speed=speed,
                decel=speed & (pack["decel"] > 0), matched=matched, passed=passed,
                W=passed & matched, W90=high & passed & matched,
                phys_pass=physical & passed, phys_high=physical & passed & high,
                upper_pass=(physical | ~known) & passed,
                upper_high=(physical | ~known) & passed & high)


def counters(current, reference, old_high):
    """All statistics are additive. Keep key order, reference/current pairing and histograms."""
    c, b = events(current), events(reference)
    slot = dict(c)
    slot.update({k: current[k] for k in ("mid_known","mad_v0","drop2")})
    slot.update({k: current[k] for k in ("score", "nc", "dac", "ttc", "comfort", "progress")})
    slot["speed_delta"] = np.where(c["speed"], current["speed_delta"], 0)
    slot["miss_physical"] = ~c["matched"] & c["physical"]
    slot["hit_phys_fail"] = c["matched"] & c["known"] & ~c["physical"]
    for k in ("physical", "phys_pass", "phys_high", "W90"):
        slot["base_" + k] = b[k]
        slot["keep_" + k] = b[k] & c[k]
        slot["lost_" + k] = b[k] & ~c[k]
        slot["gain_" + k] = ~b[k] & c[k]
    slot["phys_definite_loss"] = b["physical"] & c["known"] & ~c["physical"]
    slot["phys_unknown_loss"] = b["physical"] & ~c["known"]
    wrong = b["W90"] & c["passed"] & (current["score"] >= .90) & ~c["matched"]
    valid = wrong & b["physical"] & c["known"]
    far = (current["margin_known"] == 1) & (current["near_request"] == 0)
    slot.update(high_wrong=wrong, high_wrong_comparable=valid,
                high_wrong_kept=valid & c["physical"], high_wrong_lost=valid & ~c["physical"],
                high_wrong_far=valid & far, high_wrong_far_lost=valid & far & ~c["physical"])
    pair = {}
    for k in ("physical", "upper", "phys_pass", "upper_pass", "phys_high", "upper_high", "W90"):
        both = c[k].all(1)
        old = b[k].all(1)
        pair[k] = both
        pair["base_" + k] = old
        pair["keep_" + k] = old & both
    ok = c["speed"].all(1)
    dec = c["decel"].astype(np.int8)
    pair.update(speed_pair=ok, decel_diff=(dec[:, 1]-dec[:, 0])*ok,
                dv_diff=slot["speed_delta"][:, 0]*ok-slot["speed_delta"][:, 1]*ok)
    mid = current["mid_known"].all(1)
    pair["mid_pair"] = mid
    for metric in ("mad_v0","drop2"):
        pair[metric+"_diff"] = (current[metric][:,1]-current[metric][:,0])*mid
    scene = dict(old_any=old_high.any(2), old_twice=old_high.all(2))
    bins = np.arange(len(KEYS)+1)
    for k in ("physical", "phys_pass", "phys_high", "W90"):
        for prefix, f in (("", c), ("base_", b)):
            count = f[k].sum(2)
            scene[prefix+k+"_hist"] = count[..., None] == bins
            scene[prefix+k+"_old_any_hist"] = (count[..., None] == bins) & scene["old_any"][..., None]
            scene[prefix+k+"_both_requests_any"] = (count > 0).all(1)
            scene[prefix+k+"_both_requests_repeat"] = (count >= 2).all(1)
    return dict(slot=slot, pair=pair, scene=scene)


def linked(panel_audit, old_high, current, reference):
    """Condition only on pre-existing R32 keys. The eight new draws are held out."""
    y = panel_audit[:, REQUESTS]
    req = np.array(REQUESTS)[None, :, None]
    prev = (y[..., 7] == 1) & (y[..., 8] == req) & (y[..., 0] >= .90)
    take = old_high.any(2)
    blank = take & ~prev.any(2)
    retained = take & prev.any(2)
    slot, scene = {}, {}
    for label, mask in (("old_any", take), ("old_twice", old_high.all(2)),
                        ("blank", blank), ("not_blank", retained)):
        scene[label+"_n"] = mask
        for prefix, data in (("D0", events(reference)), ("now", events(current))):
            for k in ("physical", "phys_pass", "phys_high", "upper_high", "W90"):
                m = mask[..., None] & data[k]
                key = label+"_"+prefix+"_"+k
                slot[key] = m
                scene[key+"_any"] = m.any(2)
                scene[key+"_repeat"] = m.sum(2) >= 2
    return dict(slot=slot, scene=scene)


def decode(panel, missing, directory, ckpt, workers):
    import torch
    import eval32
    import sim32
    from feed32 import sample_input
    from replay33 import atomic_np, read_np
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    agent, _ = eval32.restore(ckpt)
    pending = []
    def finish():
        p, proc = pending.pop(0)
        atomic_np(directory / f"{p}.npz", **proc.result())
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=sim32.init_cpu) as pool, torch.inference_mode():
        for p in missing:
            row = int(panel.rows[p])
            raw = directory / f"{p}.plans.npz"
            if raw.exists():
                plans = read_np(raw)["plans"]
            else:
                x = sample_input(row)
                plans = np.stack([eval32.solve(agent, x, row, k, z) for z, k in PAIRS])
                atomic_np(raw, plans=plans)
            pending.append((p, pool.submit(score_plans, (row, plans))))
            if len(pending) >= workers + 1:
                finish()
        while pending:
            finish()


def name(panel, seed, arm, epoch):
    return f"{panel}-s{seed}-{arm}-e{epoch:02}"


def old_audit(args, root, panel, pos):
    if args.arm in ("E", "F"):
        return panel.read(args.arm, args.epoch)["audit"][pos]
    path = (root / "private" / f"seed{args.seed}" / "evaluation" / args.panel /
            args.arm / f"epoch{args.epoch:02}" / "scores.npz")
    with np.load(path, allow_pickle=False) as z:
        lookup = {int(row):i for i,row in enumerate(z["row"])}
        return z["audit"][[lookup[int(row)] for row in panel.rows[pos]]]


def run(args):
    from panels import Panel, checkpoint, save_json
    from replay33 import read_np
    root = Path(os.environ["OUT34"])
    task = name(args.panel, args.seed, args.arm, args.epoch)
    directory = root / "private" / "probe" / task
    reference = directory.parent / name(args.panel, REF_SEED, "D0", 0)
    suffix = "-old.json.gz" if args.link_old else ".json.gz"
    destination = root / "public" / "probe" / (task + suffix)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            return 0
        panel = Panel(args.panel)
        split = np.load(Path(os.environ["P1"]) / "design" / "split.npy", mmap_mode="r")
        pos, cuts, old = cohorts(panel, split)
        if not len(pos):
            raise RuntimeError("no held-out multi-witness rows")
        missing = [int(p) for p in pos if not (directory / f"{p}.npz").exists()]
        if missing:
            if args.aggregate_only:
                print("WAIT_CURRENT", task)
                return 75
            ckpt = args.ckpt or checkpoint(args.arm, args.epoch)
            decode(panel, missing, directory, ckpt, args.workers)
        if not all((reference / f"{p}.npz").exists() for p in pos):
            print("WAIT_D0", task, "rerun --aggregate-only")
            return 75
        def stack(folder):
            data = [read_np(folder / f"{p}.npz") for p in pos]
            return {k: np.stack([d[k] for d in data]) for k in data[0]}
        current = stack(directory)
        base = current if directory == reference else stack(reference)
        if args.link_old:
            y = old_audit(args, root, panel, pos)
            fields = linked(y, old, current, base)
        else:
            fields = counters(current, base, old)
        aggregated = {k: panel.group(d, pos, masks=cuts) for k, d in fields.items()}
        schema = "probe34-link-v1" if args.link_old else "probe34-v1"
        save_json(destination, dict(schema=schema, panel=args.panel, arm=args.arm,
                                    epoch=args.epoch, seed=args.seed, reference_seed=REF_SEED,
                                    requests=REQUESTS, keys=KEYS, logical_calls=0 if args.link_old else len(pos)*len(PAIRS),
                                    populations={k:int(m.sum()) for k,m in cuts.items()},
                                    **aggregated))
        print("DONE", task)
        return 0


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("D0","E","F","G0","G1","G2"), required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--panel", choices=("dev","extra"), required=True)
    p.add_argument("--seed", type=int, default=REF_SEED)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--link-old", action="store_true",
                   help="CPU-only join with E/F or G audit at the same epoch")
    a = p.parse_args()
    if a.link_old:
        if a.arm == "D0" or (a.arm in ("E", "F") and a.seed != REF_SEED):
            p.error("--link-old needs G or R32 E/F seed 901931")
        a.aggregate_only = True
    if (a.arm=="D0" and (a.epoch!=0 or a.seed!=REF_SEED)) or (a.arm!="D0" and a.epoch<=0):
        p.error("D0 baseline is epoch 0 seed 901931. Other arms require positive epochs.")
    if a.workers < 1:
        p.error("need at least one CPU worker")
    if not a.aggregate_only and (a.arm.startswith("G") or a.seed!=REF_SEED) and not a.ckpt:
        p.error("pass --ckpt for G models and non-default seeds")
    return a


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(run(cli()))
