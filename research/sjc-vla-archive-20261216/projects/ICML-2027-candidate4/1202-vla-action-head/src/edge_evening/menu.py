"""Construct comparable physical alternatives from frozen driving heads sharing one G2 VLM."""
from pathlib import Path
import hashlib
import json
import sys

import torch
from torch import nn

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK/"src"))
from edge_proposals.model import ProposalHead, encode, decode
from edge_student.model import TrajectoryHead

GENERATORS = (271011, 271012, 271071, 271072, 271073, 271074)
DIRECT_SEEDS = (270991, 270992, 270993)
CRITICS = ("main", "six-components", "nativeS-softT", "soft-S", "nativeS-softS")
NAMES = ("winner", *CRITICS, "drivor", "bc", "point", "drivor-mean", "bc-mean",
         "slot-mean", "slot-conservative", "vote-medoid", "vote-central-mean",
         "cross-critic", "slot-calibrated")


def files():
    common = TASK/"runtime/edge-proposal-transfer/full/trained/sft-g2"
    direct = TASK/"runtime/edge-full-controls/trained-v1/sft-g2"
    paths = {f"gen-{i}":common/f"winner-{i}"/"weights.pt" for i in GENERATORS}
    paths["point"] = common/"point-v2-270991/weights.pt"
    for method in ("bc","drivor-v1"):
        for i in DIRECT_SEEDS:
            paths[f"{method}-{i}"] = direct/f"{method}-{i}"/"weights.pt"
    paths["main"] = TASK/"runtime/edge-full-support/trained/native-soft-mix-271011/weights.pt"
    for k in CRITICS[1:]:
        paths[k] = TASK/"runtime/edge-scale-support/trained"/k/"weights.pt"
    return paths


def sha(path):
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def mean_pose(p, dim):
    return decode(encode(p).mean(dim))


def select(poses, score):
    return poses[torch.arange(len(poses),device=poses.device),score.argmax(-1)]


class Menu(nn.Module):
    def __init__(self):
        super().__init__()
        self.generators = nn.ModuleList()
        self.readouts = nn.ModuleList()
        self.direct = nn.ModuleDict()
        self.digests = {}
        states = {}
        for name,path in files().items():
            verified = json.loads(path.with_name("complete.json").read_bytes())
            digest = sha(path)
            if verified["weights_sha256"] != digest:
                raise ValueError(f"Frozen checkpoint mismatch: {name}")
            self.digests[name] = digest
            states[name] = torch.load(path,map_location="cpu",weights_only=True)
        original = states[f"gen-{GENERATORS[0]}"]
        for seed in GENERATORS:
            s = states[f"gen-{seed}"]
            if not torch.allclose(original["motion_templates"],s["motion_templates"],rtol=1e-4,atol=2e-4):
                raise ValueError("Training-time slot motion anchors changed across generators")
            m = ProposalHead(s["motion_templates"]);m.load_state_dict(s);self.generators.append(m)
        for name in CRITICS:
            s = states[name]
            if any(not torch.equal(v,s[k]) for k,v in original.items() if not k.startswith("value.")):
                raise ValueError("Score-only alternative changes a physical proposal generator")
            m = ProposalHead(s["motion_templates"]);m.load_state_dict(s);self.readouts.append(m.value)
        for name,s in states.items():
            if name=="point" or any(name.startswith(k+"-") for k in ("bc","drivor-v1")):
                m = TrajectoryHead(192);m.load_state_dict(s);self.direct[name] = m
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self,z,q,aux):
        trajectories, probabilities = [], []
        captured = []
        handle = self.generators[0].value.register_forward_pre_hook(lambda mod,args: captured.append(args[0]))
        try:
            for m in self.generators:
                pose,logits = m(z,q,aux)
                trajectories.append(pose);probabilities.append(logits.sigmoid().mean(-1))
        finally:
            handle.remove()
        scene = self.generators[0].last(q.float())
        ps = torch.stack(trajectories,1)
        scores = torch.stack(probabilities,1)
        weights = [head(captured[0]).sigmoid().mean(-1) for head in self.readouts]
        local = [select(trajectories[0],v) for v in [probabilities[0],*weights]]
        direct = {k:m(z,q,aux) for k,m in self.direct.items()}
        dr = [direct["drivor-v1-"+str(i)] for i in DIRECT_SEEDS]
        bc = [direct["bc-"+str(i)] for i in DIRECT_SEEDS]
        local.extend((dr[0],bc[0],direct["point"],mean_pose(torch.stack(dr,1),1),mean_pose(torch.stack(bc,1),1)))
        mean_slots = mean_pose(ps,1)
        avg = scores.mean(1)
        votes = torch.stack([select(p,v) for p,v in zip(trajectories,probabilities)],1)
        pair = torch.linalg.vector_norm(votes[:,:,None,:,:2]-votes[:,None,:,:,:2],dim=-1).mean(-1)
        center = pair.sum(-1).argmin(-1)
        rows = torch.arange(len(z),device=z.device)
        central = pair[rows,center].argsort(-1)[:,:3]
        pooled_scores = torch.stack(weights,1).mean(1)
        local.extend((select(mean_slots,avg),select(mean_slots,avg-scores.std(1,unbiased=False)),
                      votes[rows,center],mean_pose(votes[rows[:,None],central],1),select(trajectories[0],pooled_scores),
                      select(mean_slots,(avg+pooled_scores)*.5)))
        menus = torch.stack(local,1)
        if menus.shape[1:] != (len(NAMES),8,3):
            raise ValueError("Incomplete forecast alternatives")
        confidence = torch.cat([v.topk(3,dim=-1).values for v in [*probabilities,*weights]],-1)
        context = torch.cat((scene,aux.float(),confidence,captured[0][rows,probabilities[0].argmax(-1),:192]),-1)
        return menus, context
