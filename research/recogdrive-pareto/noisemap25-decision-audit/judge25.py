"""Two controlled changes to Judge24. This entry point is single-process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import sys

import torch
import fit24
import scorer24
import evaluate24
from heads import check

ROOT = Path(__file__).resolve().parent.parent / "noisemap24-intent-results"
ARMS = ("direct", "utility", "both", "blind")
TEMPERATURE = .05
COEFFICIENT = .5


class Judge(scorer24.Judge):
    def __init__(self, arm, **kwargs):
        check(arm in ARMS or arm=="flat", "not a matched arm")
        super().__init__("flat", **kwargs)
        self.variant = arm

    def forward(self, tokens, state, plans, base, parts):
        # Mask only the input features. Even the blind arm uses the *same*
        # teacher-defined representatives, weights and diagnostics as direct.
        hide = self.variant=="blind"
        anchor = torch.full_like(base, .5) if hide else base
        features = torch.zeros_like(parts) if hide else parts
        out = super().forward(tokens, state, plans, anchor, features)
        if self.variant in ("direct", "both", "blind"):
            # Cancel the exact parameter-free shortcut. Initial score is 0.5.
            logit = out["logit"] - anchor.clamp(1e-6, 1-1e-6).logit()
            out.update(logit=logit, score=logit.sigmoid(), base=base)
        return out


def regret(score, truth):
    """All 16 actions, official S in [0,1]. The oracle term is a constant."""
    check(score.shape==truth.shape and score.ndim==2 and score.size(1)==16, "one pool per row")
    truth = truth.detach().float()
    gap = truth.amax(1, keepdim=True)-truth
    return ((score.float()/TEMPERATURE).softmax(dim=1)*gap).sum(1)


def objective(out, y, w, arm):
    check(arm in ARMS or arm=="flat", "arm")
    terms = scorer24.objective(out, y, w, "flat")
    if arm in ("utility", "both"):
        terms["regret"] = COEFFICIENT*(regret(out["score"], y[...,0])*w).mean()
    return terms


@contextmanager
def adapter():
    """Use archived fit/serve code unchanged, including exact sampling and RNG."""
    old = fit24.Judge, fit24.objective, fit24.ARMS, evaluate24.Judge
    try:
        fit24.Judge, fit24.objective, fit24.ARMS, evaluate24.Judge = Judge, objective, ARMS, Judge
        yield
    finally:
        fit24.Judge, fit24.objective, fit24.ARMS, evaluate24.Judge = old


def reference(seed):
    check(seed in (19,37,71), "unregistered seed")
    return ("D" if seed==19 else f"D{seed}")+"_flat"


def matched(a):
    tag = reference(a.seed)
    cfg = json.loads((ROOT/tag/"fit.json").read_bytes())["meta"]
    for k, v in vars(a).items():
        if k not in ("arm","dest","resume","workers"):
            check(cfg[k]==v, "match 24: "+k)
    old = os.environ["OUT"]
    try:
        os.environ["OUT"] = os.environ["R24"]
        tr, va = fit24.datasets(a)
    finally:
        os.environ["OUT"] = old
    check(len(va)==cfg["valid"] and len(tr)==cfg["train"], "split")
    for k, data in (("rows",tr.ids),("plans",tr.p),("outcomes",tr.y)):
        check(fit24.bank.digest(data)==cfg[k], "mismatched fresh "+k)
    return tr, va


def main():
    with adapter():
        if sys.argv[1]=="fit":
            a = fit24.parse(sys.argv[2:]+["--tier","dense"])
            tr, va = matched(a)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            teacher, sig = fit24.frozen("Dense4096", device)
            fit24.fit(a, (tr, va), teacher, sig, device)
            return
        # evaluate24 imports Judge from scorer24 in its CLI. Restrict substitution
        # to this invocation and restore it even on argument or archive errors.
        original = scorer24.Judge
        try:
            scorer24.Judge = Judge
            runpy.run_module("evaluate24", run_name="__main__")
        finally:
            scorer24.Judge = original


if __name__=="__main__":
    main()
