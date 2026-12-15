"""Frozen SGD loop shared with the single-front teacher study, with a bound resource label.

The pinned front experiment still validates its source file at evaluation time.
Only the provenance label differs. The training entry point verifies AST equivalence.
"""
import hashlib
import math
from time import monotonic
import numpy as np
import torch

from extra_teacher_students import (ContinuousActor, TrainOnlyCorpus, attached, autocast, chain,
                                   check_plans, dump, one, read, sha, stamp, tensor, weights)

def execute(args,manifest,binding,trial,cfg,device,out):
    spec = dict(width=cfg["width"],depth=cfg["depth"],input_width=cfg["input_width"],ego_only=False)
    identity = {"trial":trial,"input_binding_sha256":sha(manifest),"resource":binding["resource"],
                "teacher":binding["teachers"].get(trial["teacher"]),"spec":spec,
                "qwen_weights_sha256":binding["qwen_weights_sha256"],
                "device_type":device.type,"accelerator":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                "torch_version":str(torch.__version__)}
    done = out/"complete.json"
    if done.exists():
        prior = read(done)
        if prior["identity"]!=identity or prior["checkpoint_sha256"]!=sha(out/"weights.pt"):
            raise ValueError("Existing final checkpoint differs from its frozen identity")
        return
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(trial["seed"])
    if device.type=="cuda":
        torch.cuda.manual_seed_all(trial["seed"])
    bank = TrainOnlyCorpus(binding,device)
    teacher = None
    if identity["teacher"] is not None:
        array = np.load(attached(identity["teacher"]["plan"],hash_bytes=True),allow_pickle=False)
        check_plans(array,binding["rows"])
        teacher = tensor(array,device)
    actor = ContinuousActor(**spec).to(device)
    optim = torch.optim.AdamW(actor.parameters(),lr=cfg["lr"],weight_decay=cfg["decay"])
    samples = torch.Generator(device=device).manual_seed(trial["seed"]+101)
    zero,first,exposure = "00"*32,None,"00"*32
    started = monotonic()
    start = 0
    checkpoint = out/"resume.pt"
    if checkpoint.exists():
        prior = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if prior["identity"]!=identity:
            raise ValueError("Cannot resume changed trial input, precision or hardware")
        actor.load_state_dict(prior["actor"],strict=True)
        optim.load_state_dict(prior["optimizer"])
        samples.set_state(prior["samples"])
        start,first,exposure = prior["step"],prior["first"],prior["exposure"]
    initial = hashlib.sha256()
    torch.manual_seed(trial["seed"])
    for item in ContinuousActor(**spec).state_dict().values():
        initial.update(item.numpy().tobytes())
    stop = cfg["steps"] if args.stop_after is None else min(args.stop_after,cfg["steps"])
    warm = min(250,max(1,cfg["steps"]//16))
    for step in range(start+1,stop+1):
        fraction = min(1.,step/warm)*(.12+.88*(1+math.cos(math.pi*max(0,step-warm)/max(1,cfg["steps"]-warm)))/2)
        optim.param_groups[0]["lr"] = cfg["lr"]*fraction
        batch = bank.sample(cfg["pairs"],cfg["local_slots"],cfg["global_slots"],samples)
        scenes,ids,labels = batch
        exposure = chain(exposure,bank.indices[scenes],bank.original_ids[ids])
        if step==1:
            first = chain(zero,bank.indices[scenes],bank.original_ids[ids],labels)
        with autocast(device,True):
            loss,_ = one(actor,bank,teacher,batch,trial["mode"],cfg)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
        optim.step()
        if step%500==0 or step==stop:
            weights(checkpoint,dict(identity=identity,actor=actor.state_dict(),optimizer=optim.state_dict(),
                                    samples=samples.get_state(),step=step,first=first,exposure=exposure))
            print(f"{trial['name']} TRAIN update {step}/{cfg['steps']}",flush=True)
    if stop!=cfg["steps"]:
        return
    policy = out/"weights.pt"
    weights(policy,dict(architecture="continuous_actor",spec=spec,state_dict={k:v.detach().cpu() for k,v in actor.state_dict().items()},
                        step=cfg["steps"],provenance=identity))
    dump(done,{"status":"TRAIN_ONLY_FINAL_FROZEN","identity":identity,"step":cfg["steps"],
               "first_exposure_sha256":first,"full_exposure_sha256_chain":exposure,
               "initial_seed_state_sha256":initial.hexdigest(),"checkpoint_sha256":sha(policy),
               "representative":trial["seed"]==binding["representative_seed"],
               "scene_exposures":2*cfg["pairs"]*cfg["steps"],"no_development_or_test_inputs":True,
               "seconds_this_invocation":monotonic()-started,"created_utc":stamp()})
