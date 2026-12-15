"""Matched low-edge gradient-routing controls for a frozen-VLM direct actor."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from time import perf_counter
from types import SimpleNamespace
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from continuous import ContinuousActor, TrainingOutcomeHead
from direct_actor import coordinates, trajectory_loss
from score_pack import digest
from tail_orbit import audit_duplicates, tail_objective
from train_data import Corpus, tensor, utilities
from train_direct import autocast, dump, predict

TASK = Path(__file__).resolve().parents[1]
MODES = ("high_only", "physical", "residual_stop", "residual_joint", "residual_detached",
         "free_critic", "shuffled_stop", "shuffled_joint", "component_bce")
SHUFFLED = ("shuffled_stop", "shuffled_joint")
RESIDUAL = ("residual_stop", "residual_joint", "residual_detached", "free_critic", *SHUFFLED)
FACTORIAL = ("residual_stop", "residual_joint", *SHUFFLED)
WITH_PLAN_GRADIENT = ("physical", "residual_joint", "shuffled_joint")
SOURCE_FILES = ("aux_preference_train.py", "continuous.py", "direct_actor.py", "action_head.py",
                "tail_orbit.py", "train_data.py", "score_pack.py", "train_direct.py")
DATA_RECEIPTS = ("results/drivesuprim-pack/protocol.json", "results/drivesuprim-pack/complete.json",
                 "results/dawam-v1-pack/complete.json")


class ResidualReadout(TrainingOutcomeHead):
    def __init__(self, width):
        super().__init__(width)
        self.score[-1] = nn.Linear(2*width, 1)
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, h, actions):
        return super().forward(h, actions).squeeze(-1)


@torch.no_grad()
def low_edges(actions, q, ids, take, band, gap_min, edge_rng, sign_rng):
    """Choose up to take eligible edges per scene, once on the shared seed stream."""
    order = ids.argsort(dim=1, stable=True)
    exact_ids = ids.gather(1, order)
    unique = F.pad(exact_ids[:, 1:] != exact_ids[:, :-1], (1, 0), value=True)
    returns = q.gather(1, order)
    best = returns.masked_fill(~unique, -torch.inf).amax(1)
    low = unique & (returns < best[:, None] - band)
    i, j = torch.triu_indices(q.shape[1], q.shape[1], 1, device=q.device)
    gap = returns[:, i] - returns[:, j]
    valid = low[:, i] & low[:, j] & (gap.abs() >= gap_min)
    priorities = torch.rand(gap.shape, generator=edge_rng, device=q.device)
    selected = priorities.masked_fill(~valid, -1.).topk(min(take, len(i)), dim=1, sorted=True).indices
    live = valid.gather(1, selected)
    left, right = i[selected], j[selected]
    targets = gap.gather(1, selected).masked_fill(~live, 0.)
    true_sign = targets.sign()
    b, e = targets.shape
    random_order = torch.randperm(b*e, device=q.device, generator=sign_rng).reshape(b, e)
    source = random_order.masked_fill(~live, b*e).argsort(dim=1, stable=True)
    position = (live.long().cumsum(1) - 1).clamp_min(0)
    shuffled_sign = true_sign.gather(1, source.gather(1, position)).masked_fill(~live, 0.)
    rows = torch.arange(len(q), device=q.device)[:, None]
    a, b = actions[rows, order.gather(1, left)], actions[rows, order.gather(1, right)]
    ca, cb = coordinates(a), coordinates(b)
    separation = (ca-cb).norm(dim=-1)
    edge_ids = torch.stack((exact_ids.gather(1, left), exact_ids.gather(1, right)), dim=-1)
    return SimpleNamespace(actions=torch.cat((a,b), dim=1), left=ca, right=cb, length=separation,
                           gap=targets, sign=true_sign, sham_sign=shuffled_sign, mask=live,
                           eligible=valid.sum(1), ids=edge_ids.masked_fill(~live[..., None], -1))


@torch.no_grad()
def prepare(bank, batch, config, streams):
    scenes, local_ids, components = batch
    rows = scenes.flatten()
    repeated = local_ids[:, None].expand(-1, 2, -1).reshape(len(rows), -1)
    ids = bank.original_ids[repeated]
    actions = bank.poses[repeated]
    expert = bank.gt[rows]
    values = utilities(components, bank.has_v1, config.v1_weight)[0].reshape_as(repeated)
    tree_distance = (coordinates(actions)-coordinates(expert)[:, None]).norm(dim=-1)
    teacher_cols = (values-config.teacher_regularization*tree_distance).argmax(1)
    index = torch.arange(len(rows), device=rows.device)
    edge = low_edges(actions, values, ids, config.edges, config.top_band, config.gap_min,
                     streams.edge, streams.sign)
    return SimpleNamespace(scenes=bank.index_tensor[rows], ids=ids, actions=actions,
                           targets=components.reshape(len(rows),-1,14), values=values, edge=edge,
                           expert=expert, teacher=actions[index,teacher_cols], teacher_ids=ids[index,teacher_cols],
                           z=bank.z[rows].float(), mask=bank.mask[rows], aux=bank.aux[rows])


def loss_parts(actor, readout, data, cfg):
    _, h, p = actor.observe(data.z,data.mask,data.aux)
    bc = trajectory_loss(p,data.expert)
    imitation = trajectory_loss(p,data.teacher)
    base = (1-cfg.teacher_weight)*bc + cfg.teacher_weight*imitation
    high, regret = tail_objective(p,data.actions,data.values,data.ids,"single",margin=cfg.margin,band=cfg.top_band)
    low = p.sum()*0.
    signs = data.edge.sign
    residual = None
    if cfg.mode in RESIDUAL:
        latent = h.detach() if cfg.mode == "residual_detached" else h
        left, right = readout(latent,data.edge.actions).float().chunk(2,dim=1)
        residual = left-right
    if cfg.mode == "component_bce":
        low = F.binary_cross_entropy_with_logits(readout(h,data.actions).float(),data.targets)
    elif cfg.mode != "high_only":
        with torch.autocast(device_type=p.device.type,enabled=False):
            if cfg.mode == "free_critic":
                difference = residual
            else:
                metric_p = p if cfg.mode in WITH_PLAN_GRADIENT else p.detach()
                center = coordinates(metric_p)[:, None]
                # [(-D_left) - (-D_right)] at the same plan.
                difference = .5*((center-data.edge.right).square().sum(-1)
                                  -(center-data.edge.left).square().sum(-1))
                if residual is not None:
                    difference = difference+residual
            if cfg.mode in SHUFFLED:
                signs = data.edge.sham_sign
            weight = data.edge.gap.abs()
            length = data.edge.length.clamp_min(.05)
            low = (F.softplus(-signs*difference/(cfg.margin*length))*weight).sum()
            low = low/(math.log(2.)*weight.sum().clamp_min(1.e-8))
    coefficient = cfg.bce_weight if cfg.mode == "component_bce" else cfg.low_weight
    total = base + cfg.high_weight*high + coefficient*low
    return total, dict(bc=bc, teacher=imitation, high=high, auxiliary=low, raw_menu_regret=regret), p, h, residual


def stored_sha(state):
    proof = hashlib.sha256()
    for name, value in sorted(state.items()):
        proof.update(name.encode())
        proof.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return proof.hexdigest()


def read(path):
    return json.loads(path.read_text())


def runtime(path):
    path = Path(path).resolve()
    root = TASK/"runtime"
    if not path.is_relative_to(root) or path==root or not path.relative_to(root).parts[0].startswith("aux_preference"):
        raise ValueError("Place this experiment's files in runtime/aux_preference*")
    return path


def locked_recipe(path):
    recipe = read(path)
    common = recipe["common"]
    checks = {str(TASK/"src"/file):digest(TASK/"src"/file) for file in SOURCE_FILES}
    data = [*DATA_RECEIPTS, *(f"{common['corpus']}/{split}/complete.json" for split in ("TRAIN","TUNE"))]
    checks.update({str(TASK/file):digest(TASK/file) for file in data})
    if common["binding"] != checks:
        raise ValueError("Registered experiment source or data receipts changed")
    if (common["top_band"],common["gap_min"]) != (.10,.15) or common["edges"] != 16:
        raise ValueError("Registered high/low split or per-scene edge budget changed")
    runs = {}
    for trial in recipe["trials"]:
        runs.setdefault(trial["seed"],[]).append(trial)
    if not common["engineering"] and (set(runs) != {270691,270692,270693} or common["steps"] != 7200):
        raise ValueError("Formal comparison requires the fixed three warm seeds and budget")
    for trials in runs.values():
        if ({row["mode"] for row in trials} != set(MODES) or len(trials)!=len(MODES)
                or len({(row["init"],row["warm_sha256"]) for row in trials}) != 1):
            raise ValueError("Each seed requires all modes and a common warm artifact")
        warm = trials[0]
        if digest(TASK/warm["init"]) != warm["warm_sha256"]:
            raise ValueError("Warm artifact changed")
        if set(warm) != {"name","mode","seed","init","warm_sha256"} or any(set(row)!=set(warm) for row in trials):
            raise ValueError("Trials cannot override common sample or optimizer hyperparameters")
    return recipe


def load_train(cfg, device):
    train = Corpus(TASK/cfg.corpus,"TRAIN",device,labels=TASK/"results/drivesuprim-pack",
                   v1=TASK/"results/dawam-v1-pack",action_count=cfg.vocab)
    if not train.has_v1 or train.z.shape[1:]!=(64,cfg.input_width) or cfg.engineering==bool(train.info["is_full"]):
        raise ValueError("TRAIN corpus or score protocol does not match the recipe")
    train.original_ids = tensor(train.action_ids,device).long()
    train.index_tensor = tensor(train.index,device).long()
    return train


def load_tune(cfg,device):
    root = TASK/cfg.corpus/"TUNE"
    info = read(root/"complete.json")
    load = lambda key: np.load(root/(key+".npy"),mmap_mode="r",allow_pickle=False)
    t = SimpleNamespace(info=info,size=info["rows"],token=load("token"),device=device,
                        z=tensor(load("z"),device).view(torch.bfloat16),
                        mask=tensor(load("mask"),device),aux=tensor(load("aux"),device))
    if cfg.engineering==bool(info["is_full"]) or t.z.shape!=(t.size,64,cfg.input_width):
        raise ValueError("Unexpected TUNE feature cohort")
    return t


def initialize(cfg,device):
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    spec = dict(input_width=cfg.input_width,width=cfg.width,depth=cfg.depth,ego_only=False)
    actor = ContinuousActor(**spec).to(device)
    warm = torch.load(TASK/cfg.init,map_location="cpu",weights_only=True)
    if warm["architecture"]!="continuous_actor" or warm["spec"]!=spec:
        raise ValueError("Warm actor architecture changed")
    actor.load_state_dict(warm["state_dict"],strict=True)
    readout = None
    if cfg.mode in RESIDUAL:
        readout = ResidualReadout(cfg.width).to(device)
    if cfg.mode=="component_bce":
        readout = TrainingOutcomeHead(cfg.width).to(device)
    actor_optimizer = torch.optim.AdamW(actor.parameters(),lr=cfg.lr,weight_decay=.015)
    readout_optimizer = (torch.optim.AdamW(readout.parameters(),lr=cfg.lr,weight_decay=.015)
                         if readout is not None else None)
    return actor,readout,actor_optimizer,readout_optimizer,spec


def random_streams(seed, device):
    return SimpleNamespace(**{name: torch.Generator(device=device).manual_seed(seed+offset)
                             for name,offset in (("scene",101),("edge",435),("sign",791))})


def update_step(loss,actor,readout,policy_optimizer,readout_optimizer):
    policy_optimizer.zero_grad(set_to_none=True)
    if readout_optimizer is not None:
        readout_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    policy_norm = torch.nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
    policy_optimizer.step()
    readout_norm = policy_norm.new_zeros(())
    if readout_optimizer is not None:
        readout_norm = torch.nn.utils.clip_grad_norm_(readout.parameters(),5.,error_if_nonfinite=True)
        readout_optimizer.step()
    return policy_norm,readout_norm


def lr_at(cfg,step):
    warm = min(250,max(1,cfg.steps//16))
    factor = min(1.,step/warm)*(.12+.88*(1+math.cos(math.pi*max(0,step-warm)/max(1,cfg.steps-warm)))/2)
    return cfg.lr*factor


class Exposure:
    def __init__(self):
        self.stream = {name:hashlib.sha256() for name in ("scene_action","teacher","low_edges","shuffled_sign")}
        self.first = None

    def observe(self,data):
        edge = data.edge
        # One transfer keeps device synchronization out of the individual streams.
        items = (torch.cat((data.scenes,data.ids.reshape(-1))).to(torch.int32),data.teacher_ids.to(torch.int32),
                 torch.cat((edge.ids.reshape(-1).to(torch.int32),edge.gap.contiguous().reshape(-1).view(torch.int32))),
                 edge.sham_sign.reshape(-1).to(torch.int32))
        sizes = [part.numel() for part in items]
        payload = torch.cat(items).cpu().numpy()
        pieces = np.split(payload,np.cumsum(sizes)[:-1])
        for state,part in zip(self.stream.values(),pieces,strict=True):
            state.update(part.tobytes())
        if self.first is None:
            self.first = self.summary()

    def summary(self):
        return {name:proof.hexdigest() for name,proof in self.stream.items()}


def norm_all(gradients):
    finite = [value.detach().float().norm().square() for value in gradients if value is not None]
    return float(torch.stack(finite).sum().sqrt()) if finite else 0.


def route(auxiliary,p,h,actor,critic):
    actor_control = list(actor.control.parameters())
    last = list(critic.score[-1].parameters()) if critic is not None else []
    rest = list(critic.parameters())[:-len(last)] if last else []
    inputs = [p,h,*actor_control,*last,*rest]
    grad = torch.autograd.grad(auxiliary,inputs,allow_unused=True,retain_graph=True)
    ends = (2,2+len(actor_control),2+len(actor_control)+len(last))
    return {"plan":norm_all(grad[:1]),"shared_h":norm_all(grad[1:2]),
            "policy_control":norm_all(grad[2:ends[1]]),"readout_last":norm_all(grad[ends[1]:ends[2]]),
            "readout_body":norm_all(grad[ends[2]:])}


def audit(args,recipe,device):
    if not recipe["common"]["engineering"]:
        raise ValueError("Gradient audit is bounded to the engineering recipe")
    seed = recipe["trials"][0]["seed"]
    lookup = {t["mode"]:SimpleNamespace(**(recipe["common"]|t)) for t in recipe["trials"] if t["seed"]==seed}
    bank = load_train(lookup["high_only"],device)
    batch_source = random_streams(seed,device)
    batches = [prepare(bank,bank.sample(lookup["high_only"].pairs,lookup["high_only"].local_slots,
                                      lookup["high_only"].global_slots,batch_source.scene),
                       lookup["high_only"],batch_source) for _ in range(2)]
    edges = batches[0].edge
    audit_duplicates(batches[0].actions,batches[0].values,batches[0].ids)
    if not edges.mask.any() or not ((edges.sign!=edges.sham_sign)&edges.mask).any():
        raise ValueError("The real engineering batch did not exercise the low or sign control")
    for row in range(len(edges.mask)):
        live = edges.mask[row]
        if not torch.equal(edges.sign[row,live].sort().values,edges.sham_sign[row,live].sort().values):
            raise AssertionError("Sham changed the per-scene sign multiset")
    rows, finals, critic_initial = {},{},{}
    first_p = None
    shared_first = None
    physical_actor_grad = None
    physical_low = None
    first_readout_grad = {}
    for mode in MODES:
        cfg = lookup[mode]
        actor,critic,optimizer,critic_optimizer,_ = initialize(cfg,device)
        if mode in FACTORIAL:
            critic_initial[mode] = stored_sha(critic.state_dict())
        stages = []
        for step,data in enumerate(batches,1):
            with autocast(device,True):
                total,parts,p,h,residual = loss_parts(actor,critic,data,cfg)
            route_record = route(parts["auxiliary"],p,h,actor,critic)
            if step==1:
                if first_p is None:
                    first_p = p.detach().clone()
                elif not torch.equal(first_p,p):
                    raise AssertionError("Different initial actor output across control arms")
                base_terms = {key: float(parts[key].detach()) for key in ("bc", "teacher", "high")}
                if shared_first is None:
                    shared_first = base_terms
                elif base_terms != shared_first:
                    raise AssertionError("The common teacher and high-layer losses are not numerically matched")
                if residual is not None and torch.count_nonzero(residual):
                    raise AssertionError("Residual readout must exactly start at zero")
                if mode in FACTORIAL:
                    first_readout_grad[mode] = torch.autograd.grad(parts["auxiliary"],list(critic.parameters()),
                                                                  retain_graph=True)
                if mode=="physical":
                    physical_low = parts["auxiliary"].detach().clone()
                    physical_actor_grad = torch.autograd.grad(total,list(actor.parameters()),retain_graph=True)
                if mode=="residual_joint":
                    if not torch.equal(parts["auxiliary"],physical_low):
                        raise AssertionError("Joint and physical low loss differ at zero residual")
                    gradients = torch.autograd.grad(total,list(actor.parameters()),retain_graph=True)
                    if not all(torch.equal(a,b) for a,b in zip(gradients,physical_actor_grad,strict=True)):
                        raise AssertionError("Joint and physical actor derivative differ at zero residual")
            step_norm,critic_norm = update_step(total,actor,critic,optimizer,critic_optimizer)
            stages.append({**route_record,"update":step,"auxiliary_loss":float(parts["auxiliary"].detach()),
                           "policy_update_norm":float(step_norm),"readout_update_norm":float(critic_norm)})
        rows[mode] = stages
        finals[mode] = stored_sha(actor.state_dict())
    for mode in ("high_only","residual_detached"):
        assert all(row["plan"]==row["shared_h"]==row["policy_control"]==0. for row in rows[mode])
    for mode in ("residual_stop","free_critic","shuffled_stop"):
        first,second = rows[mode]
        assert first["plan"]==second["plan"]==first["shared_h"]==first["policy_control"]==second["policy_control"]==0.
        assert first["readout_last"]>0 and second["shared_h"]>0 and second["readout_body"]>0
    assert all(x["plan"]>0 for mode in WITH_PLAN_GRADIENT for x in rows[mode])
    assert rows["residual_detached"][0]["readout_last"]>0 and rows["residual_detached"][1]["readout_body"]>0
    assert rows["component_bce"][0]["shared_h"]>0 and rows["component_bce"][0]["policy_control"]==0.
    assert finals["high_only"]==finals["residual_detached"] and finals["physical"]!=finals["residual_joint"]
    assert len(set(critic_initial.values()))==1
    for stop, joint in (("residual_stop","residual_joint"),SHUFFLED):
        assert rows[stop][0]["auxiliary_loss"]==rows[joint][0]["auxiliary_loss"]
        assert all(torch.equal(a,b) for a,b in zip(first_readout_grad[stop],first_readout_grad[joint],strict=True))
    out = runtime(args.out)
    out.mkdir(exist_ok=False,parents=True)
    exposure = Exposure()
    for result in batches:
        exposure.observe(result)
    dump(out/"routing.json",dict(device=str(device),recipe_sha256=digest(args.recipe),source_sha256=digest(Path(__file__)),
                                 first=exposure.first,full=exposure.summary(),stages=rows,
                                 eligible_edges_first=int(edges.eligible.sum()),valid_edges_first=int(edges.mask.sum()),
                                 shuffled_sign_changes_first=int(((edges.sign!=edges.sham_sign)&edges.mask).sum()),
                                 identical_first_bc_teacher_high=shared_first, factorial_critic_initial_sha256=critic_initial,
                                 identical_initial_low_and_readout_derivative_within_each_sign_control=True,
                                 clip=dict(policy=5.,readout=5.,shared_clip=False),
                                 initial_policy_match=True,initial_joint_physical_gradient_match=True,
                                 final_detached_actor_exactly_high_only=True,policy_state_sha256=finals))
    print("Real TRAIN gradient routes verified",flush=True)


def train(args,recipe,device):
    trials = [row for row in recipe["trials"] if row["name"]==args.trial]
    if len(trials)!=1:
        raise ValueError("Unknown or ambiguous trial")
    cfg = SimpleNamespace(**(recipe["common"]|trials[0]))
    output = runtime(args.out)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True,parents=True)
    staging = output.with_name(f".{output.name}-{uuid.uuid4().hex}")
    staging.mkdir()
    try:
        bank = load_train(cfg,device)
        eval_data = load_tune(cfg,device)
        actor,critic,optimizer,critic_optimizer,spec = initialize(cfg,device)
        streams = random_streams(cfg.seed,device)
        exposure = Exposure()
        diagnostics = torch.zeros(5,device=device,dtype=torch.int64)
        history, aggregates = [],{}
        started = perf_counter()
        for step in range(1,cfg.steps+1):
            for opt in (optimizer,critic_optimizer):
                if opt is not None:
                    opt.param_groups[0]["lr"] = lr_at(cfg,step)
            batch = bank.sample(cfg.pairs,cfg.local_slots,cfg.global_slots,streams.scene)
            data = prepare(bank,batch,cfg,streams)
            if step==1:
                first_audit = audit_duplicates(data.actions,data.values,data.ids)
            exposure.observe(data)
            actor.train()
            if critic is not None:
                critic.train()
            with autocast(device,True):
                loss,parts,_,_,_ = loss_parts(actor,critic,data,cfg)
            actor_norm,critic_norm = update_step(loss,actor,critic,optimizer,critic_optimizer)
            scalars = {"loss":loss,"actor_gradient":actor_norm,"readout_gradient":critic_norm,**parts}
            for name,value in scalars.items():
                if name not in aggregates:
                    aggregates[name] = value.detach().float().clone()
                else:
                    aggregates[name].add_(value.detach().float())
            edge = data.edge
            diagnostics.add_(torch.stack((edge.mask.sum(),edge.eligible.sum(),
                                          edge.mask.any(1).sum(),((edge.sign!=edge.sham_sign)&edge.mask).sum(),
                                          (edge.length.masked_fill(~edge.mask,0.)<=1.e-9).logical_and(edge.mask).sum())))
            if step==1 or step%200==0 or step==cfg.steps:
                record = {name:float(value) for name,value in aggregates.items()}
                if not np.isfinite(list(record.values())).all():
                    raise ValueError("Optimization produced a nonfinite loss")
                history.append({"step":step,"elapsed_seconds":perf_counter()-started,"sums":record})
                aggregates.clear()
        plans = predict(actor,eval_data,256,True)
        if plans.shape!=(eval_data.size,8,3) or not np.isfinite(plans).all():
            raise ValueError("Direct actor did not return one finite eight-pose plan per TUNE scene")
        path = staging/"TUNE-plans.json"
        dump(path,dict(zip(map(str,eval_data.token),plans.tolist(),strict=True)))
        weights = staging/"weights.pt"
        state = {name:value.detach().cpu() for name,value in actor.state_dict().items()}
        torch.save(dict(architecture="continuous_actor",spec=spec,state_dict=state,step=cfg.steps),weights)
        dump(staging/"history.json",history)
        edge_fields = ("accepted_edges","eligible_edges","scenes_with_edges","sham_sign_changes","coincident_edges")
        result = dict(recipe_sha256=digest(args.recipe),trial=trials[0],mode=cfg.mode,steps=cfg.steps,
                      scene_exposures=2*cfg.pairs*cfg.steps,first=exposure.first,full=exposure.summary(),
                      edge_totals=dict(zip(edge_fields,map(int,diagnostics.tolist()),strict=True)),
                      first_duplicate_audit=first_audit,weights_sha256=digest(weights),actor_state_sha256=stored_sha(state),
                      tune_sha256=digest(path),tune_rows=eval_data.size,train_rows=bank.size,
                      auxiliary_checkpoint_published=False,total_seconds=perf_counter()-started,
                      peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else 0)
        dump(staging/"complete.json",result)
        staging.rename(output)
        print(json.dumps({"trial":args.trial,"steps":cfg.steps,"seconds":result["total_seconds"],
                          "tune_rows":eval_data.size}),flush=True)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def verify_grid(args,recipe):
    groups = {}
    for trial in recipe["trials"]:
        groups.setdefault(trial["seed"],[]).append(trial)
    root = runtime(args.verify_grid)
    verified = {}
    for seed,trials in groups.items():
        results = {}
        for trial in trials:
            folder = root/trial["name"]
            row = read(folder/"complete.json")
            if (row["recipe_sha256"]!=digest(args.recipe) or row["trial"]!=trial
                    or row["weights_sha256"]!=digest(folder/"weights.pt")
                    or row["tune_sha256"]!=digest(folder/"TUNE-plans.json")):
                raise ValueError("Trial identity or published policy changed")
            results[trial["mode"]] = row
        reference = results["high_only"]
        fields = ("first","full","scene_exposures","edge_totals","tune_rows")
        if any(any(r[k]!=reference[k] for k in fields) for r in results.values()):
            raise ValueError("Warm-start seed groups do not expose identical observations, teachers, and low edges")
        detached = results["residual_detached"]
        if detached["actor_state_sha256"]!=reference["actor_state_sha256"] or detached["tune_sha256"]!=reference["tune_sha256"]:
            raise ValueError("Detached residual does not preserve the high-only policy update")
        verified[seed] = {field:reference[field] for field in fields}
    dump(root/"matched-exposure.json",dict(seeds=verified,mode_count=len(MODES),detached_policy_equal=True))
    print("Verified matched exposure and detached policy identity",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--device",default="cuda")
    workflow = parser.add_mutually_exclusive_group(required=True)
    workflow.add_argument("--audit",action="store_true")
    workflow.add_argument("--trial")
    workflow.add_argument("--verify-grid",type=Path)
    args = parser.parse_args()
    if args.verify_grid is None and args.out is None:
        parser.error("--out is required for audit or trial")
    recipe = locked_recipe(args.recipe)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if args.verify_grid:
        verify_grid(args,recipe)
    elif args.audit:
        audit(args,recipe,device)
    else:
        train(args,recipe,device)


if __name__=="__main__":
    main()
