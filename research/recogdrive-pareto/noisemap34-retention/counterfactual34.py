"""R34-2. Real edited observations + corresponding NAVSIM V1 worlds.

One model per invocation. Frozen witnesses are never policy inputs. Files in
public/ contain additive counts only. See COUNTERFACTUAL.md for the contract.
"""
import argparse
from collections import Counter, defaultdict
import json
import lzma
import os
from pathlib import Path
import sys
import numpy as np

KEYS = tuple(range(342101, 342107))
MODELS = ("D0", "E", "F", "G0", "G1", "G2")
FACTORS = ("lead", "adjacent", "crossing", "release", "other")
CONTROL = ("switch", "neutral")
STAGES = ("before", "stale", "after", "old_route", "target_route")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def dataset(path):
    """This consumes a private, immutable list, not an outcome-mined subset."""
    if path is None or not path.is_file():
        return []
    items = []
    seen = set()
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            if p["kind"] not in CONTROL or p["factor"] not in FACTORS:
                raise ValueError("unregistered control or factor")
            for k in ("id", "log", "noise_row", "old", "target"):
                if type(p[k]) is not int or p[k] < 0:
                    raise ValueError("expected non-negative anonymous integer keys")
            if p["id"] in seen or p["old"] == p["target"] or max(p["old"], p["target"]) >= 8:
                raise ValueError("pair IDs must be unique and witness classes distinct")
            seen.add(p["id"])
            if p["split"] != "eval" or p["observed_edit"] is not True:
                raise ValueError("only frozen, observable edits on held-out logs")
            if "row" in p["before"]:
                if type(p["before"]["row"]) is not int or p["before"]["row"] < 0:
                    raise ValueError("before.row must be a non-negative global R32 row")
            else:
                for name in ("feature", "metric"):
                    if p["before"][name] == p["after"][name]:
                        raise ValueError("edited observations and world must be distinct")
            if "row" in p["after"] or not all(p["after"][k] for k in ("feature","metric")):
                raise ValueError("supply the edited feature and its own simulation world")
            items.append(p)
    return items


def eligible(kind, a, b):
    # Witness sequence is always [reference maneuver, alternate maneuver].
    # The gate does not use the model, D0 outcomes or the best-scoring sample.
    # Refuse overlapping controls (e.g. turning at constant speed) as proof of
    # two different maneuvers. Unknown lateral evidence also stays separate.
    def matches(x,k,other):
        return x["F"] and x[k+"_hit"] and x[other+"_known"] and not x[other+"_hit"]
    source = matches(a[0],"old","target") and matches(a[1],"target","old")
    alternate = matches(b[1],"target","old")
    harmed = b[0]["unsafe"]
    retained = matches(b[0],"old","target")
    unknown = any(not t[k+"_known"] for t in (*a, b[1]) for k in ("old","target"))
    return dict(unknown_witness=int(unknown), source=int(source), alternate=int(alternate), harmed=int(harmed),
                retained=int(retained), eligible=int(source and alternate and
                    (harmed if kind == "switch" else retained)))


def evaluate_pair(p, route, solve, replay, keys=KEYS):
    """No max over draws. Reuse only exact (world, request, draw) matches."""
    pre, post = route(0), route(1)
    commands = {"after": post, "old_route": pre, "target_route": p["target"]}
    distinct = tuple(dict.fromkeys(commands.values()))
    original = [solve(0, pre, k) for k in keys]
    edited = [solve(1, z, k) for z in distinct for k in keys]
    n = len(keys)
    old = replay(0, np.stack(original))
    new = replay(1, np.stack(original + edited))
    result = {"before": old, "stale": new[:n]}
    for name, z in commands.items():
        j = 1 + distinct.index(z)
        result[name] = new[n*j:n*(j+1)]
    counts = Counter(n_pairs=1, route_changed=int(pre != post),
                     route_matches_old=int(pre == p["old"]),
                     after_route_matches_target=int(post == p["target"]),
                     route_old_to_target=int(pre == p["old"] and post == p["target"]),
                     draws=n, generations=n+len(edited), simulations=2*n+len(edited))
    for name in STAGES:
        for sample in result[name]:
            counts.update({f"{name}_{k}": float(v) for k, v in sample.items()})
    for i in range(n):
        a, b, stale, fixed, alt = [result[k][i] for k in
                                   ("before","after","stale","old_route","target_route")]
        # Fixed predeclared witnesses define the cohort. These events are
        # diagnostic subpopulations and never remove a row from the panel.
        counts.update(dict(
            old_to_target=int(a["old_pass"] and b["target_pass"]),
            old_to_old=int(a["old_pass"] and b["old_pass"]),
            strict_switch=int(a["old_alone"] and b["target_alone"]),
            strict_maintain=int(a["old_alone"] and b["old_alone"]),
            strict_known=int(all(t[k+"_known"] for t in (a,b) for k in ("old","target"))),
            old_to_target_known=int(a["old_known"] and b["target_known"]),
            unsafe_stale_rescued=int(stale["unsafe"] and b["F"]),
            unsafe_stale_target_rescued=int(stale["unsafe"] and b["target_pass"]),
            after_pass_lost=int(stale["F"] and not b["F"]),
            forced_target_only=int(alt["target_pass"] and not b["target_pass"]),
            forced_target_only_known=int(alt["target_pass"] and b["target_known"]
                                         and not b["target_pass"]),
            target_gained_by_switch=int(not fixed["target_pass"] and b["target_pass"]),
            target_lost_by_switch=int(fixed["target_pass"] and not b["target_pass"])))
    return dict(counts)


class Engine:
    """The same model path and CPU simulator as R32, plus R33 attributes."""
    def __init__(self, folder, checkpoint=None):
        base = Path(__file__).resolve().parent.parent
        sys.path[:0] = [str(base/d) for d in
                        ("noisemap33-replay", "noisemap32-dial", "noisemap28-research")]
        from semantic import observe
        import sim32
        self.observe = observe
        self.sim = sim32
        self.folder = folder
        self.checkpoint = checkpoint
        self.agent = None
        if checkpoint is not None:
            # Resolve the R32 policy modules before init_cpu adds the legacy
            # simulator paths to sys.path. Model weights load on first use.
            import eval32
            import intent_model
            from curve import inputs
        sim32.init_cpu()

    def world(self, w):
        if "row" in w:
            # Original private token-level feature and metric cache.
            r = self.sim.replay
            return lzma.decompress(r.retry(lambda: r.metric(self.sim.rows[w["row"]]).read_bytes()))
        return lzma.decompress((self.folder / w["metric"]).read_bytes())

    def feature(self, w):
        import torch
        from feed32 import gpu, sample_input
        if "row" in w:
            return sample_input(w["row"])
        f = torch.load(self.folder / w["feature"], map_location="cpu", weights_only=True)["features"]
        x = {k:f[k].unsqueeze(0) for k in ("last_hidden_state","history_trajectory",
                                          "high_command_one_hot","status_feature")}
        x["valid_len"] = torch.tensor([x["last_hidden_state"].shape[1]], dtype=torch.long)
        return gpu(x)

    def score(self, p, worlds, side, plans):
        # Do not call replay.run. Each side is simulated in its own traffic.
        m, poses, cache = self.sim.replay.sim(worlds[side], plans, False)
        states = self.sim.replay.tr.sim.latest[1:]
        o = cache.ego_state.rear_axle
        labels = self.sim.classify(self.sim._relative(poses, [o.x,o.y,o.heading]))
        passed = self.sim._passed(m)
        events = []
        for j, row in enumerate(m):
            s = dict(zip(("S","NC","DAC","progress","TTC","comfort","direction"),map(float,row)))
            s.update(F=int(passed[j]), unsafe=int(min(row[1],row[2],row[4]) < .999999))
            for key in ("old","target"):
                obs = self.observe(cache, states[j], row, p[key])
                hit = bool(obs["success"])
                ok = bool(passed[j] and hit)
                s.update({key+"_known":int(obs["known"]), key+"_hit":int(hit),
                          key+"_unknown":int(obs["unknown"]), key+"_pass":int(ok),
                          key+"_pass90":int(ok and row[0] >= .9),
                          key+"_label":int(labels[j] == p[key])})
            for key, other in (("old","target"),("target","old")):
                s[key+"_alone"] = int(s[key+"_pass"] and s[other+"_known"]
                                       and not s[other+"_hit"])
            events.append(s)
        return events

    def witnesses(self, p):
        # Plans are fixed offline, not generated by any evaluated model.
        plans = np.asarray(p["witnesses"], dtype=np.float32)
        if plans.shape != (2,8,3):
            raise ValueError("need two body-frame witness trajectories with 8 future poses")
        worlds = [self.world(p[k]) for k in ("before","after")]
        return eligible(p["kind"], self.score(p, worlds, 0, plans),
                        self.score(p, worlds, 1, plans))

    def model(self, p):
        import torch
        import eval32
        import intent_model
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        worlds = [self.world(p[k]) for k in ("before","after")]
        if self.agent is None:
            self.agent, _ = eval32.restore(self.checkpoint)
        with torch.inference_mode():
            x = [self.feature(p[k]) for k in ("before","after")]
            return evaluate_pair(
                p,
                lambda side: int(intent_model.route(self.agent, x[side]).argmax(-1).item()),
                lambda side,z,key: eval32.solve(self.agent,x[side],p["noise_row"],key,z),
                lambda side,plans: self.score(p,worlds,side,plans))


def cached(path, fn):
    if path.is_file():
        return json.loads(path.read_text())
    val = fn()
    write(path, val)
    return val


def run(args, make=Engine):
    parts = dataset(args.pairs)
    task = "witness" if args.prepare else f"{args.model}-{args.epoch:02}-s{args.seed}"
    out = args.out / "public" / "counterfactual" / (task + ".json")
    private = args.out / "private" / "counterfactual"
    if not parts:
        # Keep an existing successful export intact on e.g. a disconnected mount.
        if not out.exists():
            write(out, {"task":task,"status":"source_unavailable","counts":[]})
        print("source_unavailable", task)
        return
    service = make(args.pairs.parent, args.checkpoint)
    grouped = defaultdict(Counter)
    for p in parts:
        group = grouped[p["log"], p["kind"], p["factor"]]
        group["n_source"] += 1
        name = f"{p['id']}.json"
        w = cached(private/"witness"/name, lambda:service.witnesses(p))
        group.update(w)
        if not args.prepare and w["eligible"]:
            group.update(cached(private/task/name, lambda:service.model(p)))
    counts = [dict(log=log, kind=kind, factor=factor, sums=dict(s))
              for (log,kind,factor),s in sorted(grouped.items())]
    status = "complete" if any(c["eligible"] for c in grouped.values()) else "no_eligible_pairs"
    write(out, dict(task=task, status=status, keys=[] if args.prepare else KEYS,
                    variant="r34_cf_v1", witness_simulations_per_pair=4, counts=counts))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--seed", type=int, default=901931)
    parser.add_argument("--checkpoint", type=Path)
    a = parser.parse_args()
    if not a.prepare and (a.model is None or a.epoch is None or a.checkpoint is None):
        parser.error("model mode needs --model, --epoch and --checkpoint")
    run(a)


if __name__ == "__main__":
    main()
