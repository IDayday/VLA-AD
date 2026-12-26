"""Read-only cached D0 diagnostic. No retraining, simulator calls or deployment-time oracle."""
import argparse
import json
from pathlib import Path
import numpy as np


def check(ok, why):
    if not ok:
        raise ValueError(why)


def summarize(matrix, logs):
    if len(logs) == 0:
        return dict(n=0, logs=0, estimates={})
    unique, idx, counts = np.unique(logs, return_inverse=True, return_counts=True)
    proj = (np.eye(len(unique))[idx] / counts).T
    vals = proj @ np.column_stack(list(matrix.values()))
    ci = np.random.default_rng(1957).multinomial(
        len(unique), np.ones(len(unique))/len(unique), size=10000
    ) / len(unique)
    q = np.quantile(ci @ vals, [.025, .975], axis=0)
    return dict(n=len(logs), logs=len(unique),
                estimates={k: [float(t), *bounds.tolist()] if len(unique)>1 else [float(t),None,None]
                           for k,t,bounds in zip(matrix, vals.mean(0), q.T)})


def audit(pi, y, support, gt, logs):
    n = len(pi)
    check(pi.shape == support.shape == (n,8) and y.shape == (n,48,8,9)
          and gt.shape == logs.shape == (n,), "rows")
    check(np.isfinite(pi).all() and np.isfinite(y).all() and (pi>=0).all()
          and np.allclose(pi.sum(1),1,atol=2e-5,rtol=0)
          and np.isin(support,[0,1]).all() and support.any(1).all()
          and np.isin(gt,np.arange(8)).all() and np.isin(y[...,7],[0,1]).all(), "values")
    pi = pi.astype(float)/pi.sum(1,dtype=float)[:,None]
    support = support.astype(bool)
    k = support.sum(1)
    q = support/k[:,None]
    order = np.argsort(-pi,axis=1,kind="stable")
    best, second = order[:,0], order[:,1]
    rows = np.arange(n)
    top = np.eye(8)[best]
    p2 = np.eye(8)[second]
    gt_onehot = np.eye(8)[gt.astype(int)]
    f = y[...,7] == 1
    w = f & (y[...,8]==np.arange(8))
    good = w & (y[...,0]>=.9)
    # A noisy operational screen. Only the first 32 keys choose subgroups.
    seen = good[:,:32].mean(1)
    reliable = seen >= .5
    first_ok = reliable[rows,best]
    alt = reliable & ~top.astype(bool)
    available = alt.any(1)
    have = support[rows,best]
    backup = support & ~top.astype(bool)
    within = np.argmax(np.where(backup,pi,-1.),axis=1)
    second_bank = np.eye(8)[within]
    random_bank = backup / np.maximum(1,backup.sum(1,keepdims=True))
    # Only compare the last two columns where backup has at least two options.
    rules = dict(top=top, pi=pi, bank_uniform=q, GT_request=gt_onehot,
                 second=p2, rest_uniform=(1-top)/7,
                 second_bank=second_bank, rest_bank=random_bank)
    fields = dict(top_in_bank=have, top_is_GT=best==gt, GT_in_bank=support[rows,gt.astype(int)],
                  mass_in_bank=(pi*support).sum(1), TV_to_uniform=.5*np.abs(pi-q).sum(1),
                  top_margin=pi[rows,best]-pi[rows,second], second_in_bank=support[rows,second],
                  top_reliable32=first_ok, alternate_reliable32=available,
                  top_not_reliable_but_alt_is=~first_ok & available,
                  any_reliable32=reliable.any(1), no_reliable32=~reliable.any(1))
    # All actual outcome contrasts use the last 16 keys and retain failures.
    y16 = dict(S=y[...,0], F=f, W=w, W90=good, progress=y[...,3])
    for key, grid in y16.items():
        value = grid[:,32:].mean(1,dtype=float)
        score = {name:(prob*value).sum(1) for name,prob in rules.items()}
        fields.update({key+"_"+name:v for name,v in score.items()})
        for a,b in [("top","bank_uniform"),("top","pi"),("GT_request","top"),
                    ("second","rest_uniform"),("second_bank","rest_bank")]:
            fields[key+"_"+a+"_minus_"+b] = score[a]-score[b]
    masks = dict(all=np.ones(n,bool), single=k==1, multi=k>1, multi_top_in_bank=(k>1)&have,
                 multi_top_missing=(k>1)&~have, multi_stop=(k>1)&(best==0),
                 top_unreliable_with_alternative=~first_ok & available,
                 compare_remaining_bank=backup.sum(1)>=2)
    out = {}
    for name, use in masks.items():
        show = {label: vec[use]*100.0 for label,vec in fields.items()
                if name=="compare_remaining_bank" or not any(tag in label for tag in ("second_bank","rest_bank"))}
        out[name] = summarize(show,logs[use])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1",required=True,type=Path)
    parser.add_argument("--new",required=True,type=Path)
    a = parser.parse_args()
    with np.load(a.new/"pool/D0/scored.npz", allow_pickle=False) as bank:
        check(len(bank["row"])==384 and np.array_equal(bank["keys"],np.arange(715200,715248)),
              "expected the 128+256 D0 archive with 48 keys")
        ids,pi,y = (bank[key][128:] for key in ("row","pi","y"))
    split,group,sup,gt = [np.load(a.p1/"design"/(key+".npy"),allow_pickle=False)
                          for key in ("split","group","support","gt_label")]
    check(len(np.unique(ids))==256 and (ids>=0).all() and (split[ids]==1).all()
          and len(np.unique(group[ids]))==13 and not np.intersect1d(group[ids],group[split==0]).size,
          "development panel")
    with np.load(a.new/"routes.npz",allow_pickle=False) as d:
        order = np.argsort(d["row"])
        at = order[np.searchsorted(d["row"][order],ids)]
        check(np.array_equal(d["row"][at],ids) and np.array_equal(d["D0"][at],pi.argmax(1)),
              "original D0 routes")
    result = audit(pi,y,sup[ids],gt[ids],group[ids])
    print(json.dumps(dict(
        scope="D0 fixed grid, last 16 of 48 keys; 100 x equal-log mean and paired bootstrap bounds. "
              "Bounds conditional on selected logs. bank and GT are diagnostics with privileged information. "
              "second is a mechanical exclusion, not an observed scene change. A 16/32 W90 screen "
              "is a sensitivity definition, not proof of safety. Missing bank labels are unknown.",
        results=result),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
