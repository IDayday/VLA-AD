"""One row per anonymous log with fixed additive counters, no examples or rankings."""
import sys
import numpy as np
from recover37 import ARMS, KINDS, trigger, path, root
from credit37 import allocation, coefficient, MODES

GAPS = ("zero", "(0,.03)", "[.03,.10)", "[.10,.20)", "[.20,1]")
REASONS = ("NC", "DAC", "TTC", "progress", "comfort", "unlocalized")
assert KINDS == REASONS


def band(g):
    x = abs(g)
    if x <= 1e-7:
        return 0
    return 1 + int(np.searchsorted([.03, .10, .20], x + 1e-7, side="right"))


def left_out(scores):
    """Count failures/low scores among the four *other* draws for this request."""
    fail = trigger(scores).reshape(2, 5)
    other = fail.sum(1, keepdims=True) - fail
    return np.where(other == 0, "isolated", np.where(other < 3, "mixed", "persistent")).ravel()


def ordered_add(sums, label, values):
    group = sums.setdefault(label, {})
    for k, x in values.items():
        v = np.asarray(x, float)
        if not np.isfinite(v).all():
            raise FloatingPointError(k)
        group[k] = group.get(k, 0.) + v


def census(sums, parent):
    """The training-law repeats are independent; repeated overlapping pairs are not."""
    for j, s in enumerate(parent.reshape(2, 5, 9)):
        y = s[:, 0].astype(float)
        raw = y-y.mean() if np.ptp(y) else np.zeros_like(y)
        z = raw / max(1e-6, np.sqrt((raw*raw).mean()))
        bucket = np.eye(5)[band(float(np.ptp(y)))]
        mask = trigger(s)
        # Fixed ordered neighbor, always a different independent draw. No new decoding.
        dy = np.roll(y, -1)-y
        hi = (y >= .97) & ~mask
        full = (y >= 1.-1e-7) & ~mask
        ordered_add(sums, f"rank{j+1}/base", dict(
            scenes=1, pilots=5, score=y.sum(), triggers=mask.sum(), full=full.sum(), high97=hi.sum(),
            full_next_flat=(full & (abs(dy) <= 1e-7)).sum(),
            high_next_flat=(hi & (abs(dy) <= 1e-7)).sum(), high_next_delta=dy[hi].sum(),
            high_next_fail=(hi & np.roll(mask, -1)).sum(),
            high_next_loss10=(hi & (dy <= -.10+1e-7)).sum(),
            all_high=hi.all(), all_full=full.all(), count_hist=np.eye(6)[mask.sum()],
            span_n=bucket, span_raw_abs=bucket*abs(raw).sum(), span_z_abs=bucket*abs(z).sum(),
            span_raw_sq=bucket*(raw*raw).sum(), span_z_sq=bucket*(z*z).sum()))


def geometry(f, i, j, k):
    """Same parent event time for all arms. No post-hoc retiming."""
    t = float(f["time"][i])
    tick = int(round(10*t)) - 1
    before = f["tracked"][i, :, :2]
    delta = f["after"][j, :, :2] - before
    dist = np.linalg.norm(delta, axis=-1)
    n = f["normal"][i]
    yaw = f["yaw"]
    c, s = np.cos(yaw), np.sin(yaw)
    # R36 VJP differentiates interpolated local rear axle positions.
    xy = f["child"][j, :, :2] - f["plan"][k, :, :2]
    v = np.vstack([np.zeros(2), xy])
    pos = min(8., max(0., 2*t))
    lo = min(7, int(pos))
    dp = v[lo]+(pos-lo)*(v[lo+1]-v[lo])
    dp = dp @ np.array([c*n[0]+s*n[1], -s*n[0]+c*n[1]])
    executed = delta[tick] @ n
    pre = dist[:max(0, tick-9)].max(initial=0.)
    through = dist[:tick+3].max()
    return dict(plan_proj=dp, track_proj=executed, track_proj2=executed**2,
                track_forward=executed>1e-6, early_max=pre, early_known=tick>=10,
                max_through=through, max_all=dist.max(), local=through<=.50+1e-8)


def metrics(before, after, kind, request):
    # Severity can improve without clearing the component. Both quantities matter.
    g = float(after[0])-float(before[0])
    idx = {"NC":1, "DAC":2, "TTC":4, "progress":3, "comfort":5}.get(kind)
    gates = [1, 2, 4, 5, 6]
    loss = after[gates] < before[gates]-1e-7
    worse = loss.any()
    reason = False if idx is None else (
        after[idx] > before[idx]+1e-7 if idx == 3 else
        before[idx] < 1.-1e-7 and after[idx] >= 1.-1e-7)
    passed = (after[gates] >= 1.-1e-7).all()
    fixed = reason and not worse and g > 1e-7
    strict = fixed and passed and g >= .10-1e-7 and after[0] >= .90-1e-7
    gap = np.eye(len(GAPS))[band(g)]
    # Per-pair coefficients only. No policy-gradient claim for cached trajectories.
    scaled = g/max(abs(g), 2e-6)
    return dict(attempt=1, delta=g, delta2=g*g, gain=max(g, 0.), loss=max(-g, 0.),
                improved=g>1e-7, flat=abs(g)<=1e-7, worse=g< -1e-7,
                up10=g>=.10-1e-7, down10=g<=-.10+1e-7, up20=g>=.20-1e-7,
                reason_clear=reason, no_regress=not worse, fixed=fixed, strict=strict,
                after=after[0], after90=after[0]>=.90-1e-7, after_fail=trigger(after),
                nc_worse=loss[0], dac_worse=loss[1], ttc_worse=loss[2],
                comfort_worse=loss[3], direction_worse=loss[4], pass_all=passed,
                progress_delta=after[3]-before[3], same_execution=before[8]==after[8],
                child_match=after[8]==request, fixed_same=fixed and after[8]==before[8],
                gap_n=gap, gap_signed=gap*g, gap_raw=gap*abs(g), gap_z=gap*abs(scaled),
                gap_bounded=gap*min(abs(g), .20))


def budget(sums, f, values):
    """Fixed 12+4 offline replay. Choice uses diagnostics of the six initial parents only.
    'values' holds live child metrics keyed by original request-draw slot.
    """
    pilot = f["parent"].reshape(2, 5, 9)
    roots = np.array([[0, 1, 2], [5, 6, 7]])
    ok = np.isin(roots, list(values))
    initial = float(f["broad_sum"]) + pilot[:, 1:3, 0].sum()
    # Last two I slots per rank never drive selection. Use them as the
    # counterfactual for every unallocated retry and as the all-fresh baseline.
    fresh = pilot[:, 3:5, 0].reshape(-1)
    ref = initial + fresh.sum()
    for mode in ("blind", "uniform", "repeat"):
        active = allocation(ok, int(f["row"]), mode)
        # Keep request-matched fillers under the two quota rules.
        ids = np.arange(active.sum()) if mode == "repeat" else np.r_[
            np.arange(active[0].sum()), 2+np.arange(active[1].sum())]
        picked = roots[active]
        for tag in ("I", "H", "N", "P"):
            selected = [values[k][tag] for k in picked]
            before = f["parent"][picked, 0]
            after = np.array([x["after"] for x in selected])
            actual = ref-fresh[ids].sum()+after.sum()
            coeff = np.array([coefficient(before, after, policy) for policy in MODES])
            ordered_add(sums, f"budget/{mode}/{tag}", dict(
                scenes=1, active=len(picked), available=ok.sum(),
                first_rank=active[0].sum(), fresh=4-len(picked),
                score16=actual, allfresh16=ref, initial12=initial,
                delta=(after-before).sum(), fixed=sum(x["fixed"] for x in selected),
                local_fixed=sum(x["local_fixed"] for x in selected),
                strict=sum(x["strict"] for x in selected),
                down10=sum(x["down10"] for x in selected),
                coeff_abs=abs(coeff).sum(1), coeff_sq=(coeff**2).sum(1)))


def counters(sums, f):
    parent = f["parent"]
    census(sums, parent)
    picks = f["picks"]
    values = {}
    if not len(picks):
        budget(sums, f, values)
        return 0, 0
    rates = left_out(parent)
    indices = {(int(slot), int(arm)): j for j,(slot, arm) in enumerate(zip(f["slot"], f["arm"]))}
    for i, k in enumerate(picks):
        rank = f"rank{1+k//5}"
        reason = str(f["kind"][i])
        if reason not in REASONS:
            raise ValueError("unknown attribution")
        before = f["scores"][i]
        known, live = bool(f["valid"][i]), bool(f["usable"][i])
        timed = live and not f["weak_time"][i]
        sub = ("safety" if reason in ("NC", "DAC", "TTC") else "other")
        sev = "zero" if before[0] == 0 else "under70" if before[0]<.70 else "70to90" if before[0]<.90 else "90plus"
        groups = ["all", reason, sub, str(rates[k]), sev, f"{sub}_{rates[k]}"]
        info = dict(triggers=1, before=before[0], known=known, live=live, timed=timed,
                    time=f["time"][i], lead=f["lead"][i], grad=f["gain"][i],
                    time_cos=f["time_cosine"][i], replay_max_error_sum=f["replay_error"][i],
                    replay_over_1e4=f["replay_error"][i]>1e-4,
                    before_reward_replay_diff=abs(parent[k,0]-before[0]),
                    before_gate_change=not trigger(before), parent_match=before[8]==f["z"][k])
        for name in groups:
            ordered_add(sums, rank+"/roots/"+name, info)
        data = {}
        for arm, tag in enumerate(ARMS):
            j = indices.get((int(k), arm))
            expected = arm < 2 or (timed if tag == "W" else live)
            if (j is not None) != expected:
                raise ValueError("unexpected treatment mask")
            if j is None:
                continue
            m = metrics(before, f["result"][j], reason, f["z"][k])
            if known:
                m.update(geometry(f, i, j, k))
                m["local_fixed"] = m["fixed"] and m["local"]
                m["local_strict"] = m["strict"] and m["local"]
            if arm < 2:
                # Common denominator for the independent and suffix-only retries.
                ordered_add(sums, f"{rank}/unrestricted/{tag}", {n:m[n] for n in (
                    "attempt", "delta", "fixed", "strict", "after90", "down10")})
            if live:
                data[tag] = m
        if live:
            values[k] = data
            # All live slots have all treatments except a possible null W.
            block = {n:np.stack([data[tag][n] if tag in data else np.zeros_like(x)
                                 for tag in ARMS]) for n,x in data["P"].items()}
            for name in groups:
                ordered_add(sums, f"{rank}/live/{name}", block)
            if timed:
                ordered_add(sums, f"{rank}/time", {n:np.array([data[t][n] for t in ("P","W")])
                    for n in ("attempt","delta","fixed","strict","local_fixed","track_proj","track_forward")})
    budget(sums, f, values)
    return len(picks), len(indices)


def export(model, part, shard):
    from panel36 import read, task_rows
    from engine34 import put
    rr, logs = task_rows(read(), part, shard)
    groups = {}
    scores = np.zeros(2, int)
    for row, log in zip(rr, logs):
        with np.load(path(model, int(row)), allow_pickle=False) as store:
            # Decompress each used array once. Keep chains private.
            f = {k:store[k] for k in store.files if k not in ("chain","child_chain")}
        scores += counters(groups.setdefault(int(log), {}), f)
    def pack(g):
        return {name:{k:v.tolist() for k,v in stats.items()} for name,stats in g.items()}
    tag = f"{model}-{part}-{shard}"
    put(root()/"public/counts"/(tag+".json.gz"), dict(
        schema="r37-v1", model=model, part=part, shard=shard, rows=len(rr), arms=ARMS,
        gaps=GAPS, time_arms=["P","W"], coefficients=MODES, parents=len(rr)*10,
        rescore=int(scores[0]), retries=int(scores[1]),
        by_log=[dict(group=n, sums=pack(g)) for n,g in sorted(groups.items())]))


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], int(sys.argv[3]))
