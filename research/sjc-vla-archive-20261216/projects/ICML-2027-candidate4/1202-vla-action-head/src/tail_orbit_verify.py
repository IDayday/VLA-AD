"""Independent enumeration and TRAIN-only numerical gates for tail_orbit."""
import argparse
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from level_loss import level_objective
from score_pack import PackedDriveSuprim, label_proxy
from tail_orbit import MODES, _rank_mean, audit_duplicates, tail_objective


def geometry(actions):
    x, y, yaw = actions.unbind(-1)
    point = torch.stack((.2*x, .5*y, 1.5*torch.sin(yaw), 1.5*(torch.cos(yaw)-1)), dim=-1)
    return point.flatten(-2) / math.sqrt(8)


def independent_ids(a, q, ids):
    _, columns = np.unique(ids.cpu().numpy(), return_index=True)
    take = torch.from_numpy(columns)
    return a[take], q[take], ids[take]


def soft(value, margin=.25):
    scaled = value / margin
    return torch.logaddexp(scaled, torch.zeros_like(scaled)) / math.log(2)


def brute(plan, a, q, ids, mode, band=.10):
    """Enumerate thresholds or material pairs directly on a short menu."""
    a, q, ids = independent_ids(a, q, ids)
    bank = geometry(a)
    point = geometry(plan)
    distances = (bank-point).square().sum(-1)/2
    locations = distances.detach().tolist()
    observed = q.tolist()
    cutoff = (q.max()-band).item()
    region = sorted(range(len(q)), key=lambda i:(locations[i],int(ids[i])))
    raw = q.max() - q[region[0]]
    zero = point.sum()*0
    if mode == "minimax":
        hinge = [zero]
        for high, good in enumerate(observed):
            for low, bad in enumerate(observed):
                direction = bank[low]-bank[high]
                length = torch.linalg.vector_norm(direction)
                if (q[high]-q[low]).item() >= np.float32(.15) and length.item() > 1e-9:
                    hinge.append(((point-(bank[high]+bank[low])/2)*direction).sum()/length)
        return torch.stack(hinge).max(dim=0).values, raw
    levels = sorted(set(observed))
    span = max(levels)-min(levels)
    if mode == "mean":
        ranks = {value: levels[0]+span*i/max(len(levels)-1,1) for i,value in enumerate(levels)}
        tail = [ranks[value] for value in observed if value < cutoff]
        values = [float(np.float32(ranks[value] if value >= cutoff else np.mean(tail))) for value in observed]
        levels = sorted(set(values))
    elif mode == "censor":
        values = [value if value >= cutoff else levels[0] for value in observed]
        levels = sorted(set(values))
    else:
        values = observed
    summed = zero
    for bottom, top in zip(levels[:-1], levels[1:]):
        if mode == "single" and not bottom < cutoff <= top:
            continue
        pos = next(i for i in region if values[i] >= top)
        neg = next(i for i in region if values[i] < top)
        norm = max(float(torch.linalg.vector_norm(bank[pos]-bank[neg])), .05)
        edge = soft((distances[pos]-distances[neg])/norm)
        weight = top-bottom if mode == "mean" else span if mode == "single" else span/(len(levels)-1)
        summed = summed+weight*edge
    return summed, raw


def comparison(x, y, maxerr, key, atol=8e-7, rtol=8e-6):
    a, b = x.detach(), y.detach()
    try:
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    except AssertionError as error:
        raise AssertionError(f"Failed {key}: {error}") from error
    maxerr[key] = max(maxerr.get(key, 0.), float((a-b).abs().max()))


def slopes(value, plans):
    return torch.autograd.grad(value, plans, retain_graph=True)[0]


def enumerate_menu(plan, a, q, ids, maxerr, seed):
    a, q, ids = independent_ids(a, q, ids)
    cut = q.max()-.10
    low = q < cut
    tail = q[low].tolist()
    group = list(permutations(tail))
    raw_permutations = []
    for item in group:
        permuted = q.clone()
        permuted[low] = torch.tensor(item)
        raw_permutations.append(permuted)

    a1, q1, id1 = a[None], q[None], ids[None]
    act = lambda reward, mode, **kwargs: tail_objective(plan[None], a1, reward[None], id1, mode, **kwargs)
    known = torch.stack([brute(plan, a, reward, ids, "rank")[0] for reward in raw_permutations]).mean()
    true = act(q, "rank_orbit")[0]
    comparison(true, known, maxerr, "orbit_value")
    comparison(slopes(true, plan), slopes(known, plan), maxerr, "orbit_slope")

    for method, reference in (("rank_true","rank"),("rank_censor","censor"),("rank_mean","mean"),
                              ("single","single"),("minimax","minimax")):
        actual, regret = act(q, method)
        target, raw = brute(plan, a, q, ids, reference)
        comparison(actual, target, maxerr, f"{method}_value", atol=2e-6)
        comparison(slopes(actual, plan), slopes(target, plan), maxerr, f"{method}_slope", atol=2e-6)
        comparison(regret, raw, maxerr, "raw_regret")

    protected = act(q, "single")[0]
    for permuted in raw_permutations:
        torch.testing.assert_close(act(permuted, "single")[0], protected, atol=0, rtol=0)
        torch.testing.assert_close(act(permuted, "rank_orbit")[0], true, atol=0, rtol=0)

    low_indices = low.nonzero().flatten().tolist()
    for trial in range(8):
        generator = torch.Generator().manual_seed(1402+seed*31+trial)
        independently = torch.Generator().manual_seed(1402+seed*31+trial)
        keys = torch.randperm(len(ids), generator=independently).tolist()
        indexes = sorted(low_indices,key=lambda i:keys[i])
        permuted = q.clone()
        permuted[low_indices] = q[indexes]
        actual, true_raw = act(q, "rank_sample", generator=generator)
        target, _ = brute(plan, a, permuted, ids, "rank")
        comparison(actual, target, maxerr, "sample_value")
        comparison(slopes(actual, plan), slopes(target, plan), maxerr, "sample_slope")
        comparison(true_raw, brute(plan,a,q,ids,"rank")[1], maxerr, "sample_original_regret")

    distinct = sorted(set(q.tolist()))
    rank_lookup = {value: distinct[0]+(distinct[-1]-distinct[0])*i/max(len(distinct)-1,1)
                   for i,value in enumerate(distinct)}
    permuted_rank = np.array([[rank_lookup[value] for value in r.tolist()] for r in raw_permutations])
    mu = _rank_mean(q1, torch.ones_like(q1, dtype=torch.bool), low[None], q1.amin(1), q1.amax(1)-q1.amin(1))[0]
    for point in (plan.detach(), *a, *(.55 * a + .45*plan.detach())):
        nearest = int(((geometry(a)-geometry(point)).square().sum(1)).argmin())
        expected = torch.tensor((permuted_rank.max(axis=1)-permuted_rank[:, nearest]).mean(), dtype=mu.dtype)
        comparison(mu.max()-mu[nearest], expected, maxerr, "rank_mean_hard_pointwise")
    return len(group), 2*len(a)+1


def synthetic():
    rng = np.random.default_rng(5813)
    scores = [[.04, .21, .21, .45, .91, .96], [.15, .9, .95], [.15, .15, .93, .93],
              [.87, .89, .93, .96], [.72, .72, .72, .72], [.43], [.5, .7, .9, 1.0],
              [.1, .31, .61, .88, .92, .98], [.2, .2, .2, .9]]
    scores.extend([rng.choice(np.array([.04,.07,.20,.38,.56,.90,.96]), size=6).tolist() for _ in range(12)])
    maxerr, group_elements, query_points = {}, 0, 0
    for seed, data in enumerate(scores):
        k = len(data)
        a = torch.from_numpy(rng.normal(size=(k,8,3)).astype(np.float32)) * .9
        plan = torch.from_numpy(rng.normal(size=(8,3)).astype(np.float32)).requires_grad_()
        ids = torch.from_numpy(rng.choice(100, k, replace=False).astype(np.int64))
        q = torch.tensor(data)
        if seed in (3, 6):
            a[1] = a[0]
            a[2] = -a[0]
            plan = torch.zeros_like(plan, requires_grad=True)
        n, p = enumerate_menu(plan, a, q, ids, maxerr, seed)
        group_elements += n
        query_points += p
        if k > 1:
            args = (plan[None],a[None],q[None])
            source = ids[None]
            duplicate = torch.tensor([0] + list(range(k)) + [1])
            reordered = torch.flip(duplicate,dims=[0])
            expect = audit_duplicates(a[None,duplicate],q[None,duplicate],source[:,duplicate])
            assert expect["duplicate_occurrences"] == 2
            for mode in MODES:
                gen = lambda: torch.Generator().manual_seed(42)
                base = tail_objective(*args,source,mode,generator=gen())
                replay = tail_objective(plan[None],a[None,reordered],q[None,reordered],source[:,reordered],
                                        mode,generator=gen())
                if mode != "rank_sample":
                    comparison(base[0], replay[0], maxerr, "duplicate_value")
                    comparison(slopes(base[0], plan), slopes(replay[0], plan), maxerr, "duplicate_slope")
                else:
                    same_slots = tail_objective(plan[None],a[None,duplicate],q[None,duplicate],source[:,duplicate],
                                                mode,generator=gen())
                    comparison(same_slots[0],replay[0],maxerr,"duplicate_sample_same_shape")
                comparison(base[1], replay[1], maxerr, "duplicate_original_regret")
        if seed not in (3,6):
            for method, reference in (("rank_true","rank_levels"),("single","single_level")):
                a0,b0 = tail_objective(plan[None],a[None],q[None],ids[None],method)
                a1,b1 = level_objective(plan[None],a[None],q[None],reference)
                comparison(a0,a1,maxerr,"old_level_value")
                comparison(slopes(a0,plan),slopes(a1,plan),maxerr,"old_level_slope")
                comparison(b0,b1,maxerr,"old_level_regret")
    collision_a = torch.zeros(1,4,8,3)
    collision_q = torch.tensor([[.1,.4,.3,.9]])
    collision_ids = torch.tensor([[20,1,30,10]])
    zero = torch.zeros(1,8,3,requires_grad=True)
    for mode in MODES:
        value, regret = tail_objective(zero,collision_a,collision_q,collision_ids,mode)
        comparison(regret,torch.tensor(.5),maxerr,"exact_coordinate_tie")
        assert torch.isfinite(slopes(value,zero)).all()
    near = torch.zeros(1,2,8,3)
    near[0,0,0,0] = 1e-6
    far = torch.full((1,8,3),100.,requires_grad=True)
    q, ids = torch.tensor([[0.,1.]]), torch.tensor([[1,2]])
    observed, _ = tail_objective(far,near,q,ids,"minimax")
    expected, _ = brute(far[0],near[0],q[0],ids[0],"minimax")
    assert observed > 0
    comparison(observed,expected,maxerr,"minimax_near_coincident")
    changed = collision_a.clone()
    changed[0,3,0,0] = 1
    duplicate_ids = torch.tensor([[20,1,30,20]])
    bad = audit_duplicates(changed,collision_q,duplicate_ids,strict=False)
    assert bad["command_disagreements"] == 1 and bad["score_disagreements"] == 1
    try:
        audit_duplicates(changed,collision_q,duplicate_ids)
    except ValueError:
        pass
    else:
        raise AssertionError("Strict duplicate audit failed open")
    return {"menus":len(scores), "full_orbit_permutations":group_elements, "rank_mean_points":query_points,
            "value_slope_max_errors":maxerr, "corrupt_duplicate":bad}


def real_batch(root, b, k):
    bank = PackedDriveSuprim(root/"results/drivesuprim-pack")
    original_v1 = np.load(root/"results/dawam-v1-pack/TRAIN.npy",mmap_mode="r",allow_pickle=False)
    assert original_v1.shape == (bank.split_rows["TRAIN"], len(bank.poses_2hz), 6)
    rng = np.random.default_rng(42013)
    rows = rng.choice(bank.split_rows["TRAIN"],b,replace=False)
    ids = rng.integers(0,len(bank.poses_2hz),(b,k))
    if k > 8:
        ids[:,-4:] = ids[:,:4]
    actions = np.asarray(bank.poses_2hz[ids], dtype=np.float32)
    score = np.stack([.5*label_proxy(bank.targets_at("TRAIN",int(row),selected))
                      + .5*original_v1[row,selected,5].astype(np.float32) for row,selected in zip(rows,ids)])
    plan = actions[np.arange(b),rng.integers(0,k,b)].copy()
    plan += rng.normal(0.,.04,size=plan.shape).astype(np.float32)
    tokens = np.asarray(bank.tokens[rows],dtype=str)
    proof = {"batch":b, "slots":k, "split":"TRAIN", "seed":42013,
             "train_scene_sha256":hashlib.sha256(tokens.tobytes()).hexdigest(),
             "action_id_sha256":hashlib.sha256(ids.tobytes()).hexdigest()}
    return [torch.from_numpy(value) for value in (plan,actions,score,ids)], proof


def real_gate(inputs, device, repeats):
    plan, actions, scores, ids = [x.to(device=device) for x in inputs]
    plan.requires_grad_()
    audit = audit_duplicates(actions,scores,ids)
    cuda = plan.is_cuda
    sync = torch.cuda.synchronize if cuda else lambda: None
    results = {}
    values = {}
    for mode in MODES:
        samples = []
        generator = torch.Generator(device=device).manual_seed(7809)
        for i in range(repeats+1):
            sync()
            if cuda:
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            value, regret = tail_objective(plan,actions,scores,ids,mode,generator=generator)
            gradient, = torch.autograd.grad(value,plan)
            sync()
            elapsed = (perf_counter()-start)*1000
            if not torch.isfinite(value) or not torch.isfinite(regret) or not gradient.isfinite().all():
                raise ValueError(f"Non-finite real TRAIN loss or gradient for {mode}")
            if i:
                samples.append(elapsed)
            if i == 0:
                values[mode] = (value.detach().cpu(),regret.detach().cpu(),gradient.detach().cpu())
        results[mode] = {"milliseconds_p50":median(samples),"milliseconds_p90":float(np.percentile(samples,90)),
                         "loss":float(value.detach()),"true_regret":float(regret),"gradient_norm":float(gradient.norm())}
        if cuda:
            results[mode]["peak_allocated_extra_mib"] = (torch.cuda.max_memory_allocated()-before)/2**20
    return {"device":torch.cuda.get_device_name() if cuda else "CPU",
            "duplicate_audit":audit,"modes":results},values


def real_enumeration(inputs):
    plans, actions, scores, ids = inputs
    rng = np.random.default_rng(9184)
    error, combinations, points = {}, 0, 0
    size = min(6,len(ids))
    for i in range(size):
        picked = rng.choice(ids.shape[1], min(6,ids.shape[1]), replace=False)
        p = plans[i].clone().requires_grad_()
        count, checked = enumerate_menu(p,actions[i,picked],scores[i,picked],ids[i,picked],error,i+800)
        combinations += count
        points += checked
    return {"real_menus":size,"full_orbit_permutations":combinations,"rank_mean_points":points,
            "value_slope_max_errors":error}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--batch",type=int,default=96)
    parser.add_argument("--slots",type=int,default=120)
    parser.add_argument("--repeats",type=int,default=5)
    args=parser.parse_args()
    torch.set_num_threads(1)
    receipt={"synthetic":synthetic()}
    inputs, proof = real_batch(args.root,args.batch,args.slots)
    receipt["real_inputs"] = proof
    receipt["real_small_enumeration"] = real_enumeration(inputs)
    receipt["cpu"], cpu = real_gate(inputs,"cpu",args.repeats)
    if args.cuda:
        receipt["cuda"], gpu = real_gate(inputs,"cuda:0",args.repeats)
        errors = {}
        for mode in MODES:
            # Device RNG implementations need not produce the same permutation.
            if mode == "rank_sample":
                continue
            for field, left, right in zip(("value","true_regret","gradient"),cpu[mode],gpu[mode]):
                comparison(left,right,errors,mode+"_"+field,atol=1e-5,rtol=5e-5)
        receipt["cpu_cuda_max_errors"] = errors
    print(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
