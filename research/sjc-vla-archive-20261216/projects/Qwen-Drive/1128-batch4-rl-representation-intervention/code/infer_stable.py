"""Run the native Qwen generator with post-block residual interventions."""
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from unittest.mock import patch
import base64
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from prepare import WORK, MAIN, read
from audit import CaptureTurn, RecordedPolicy, input_signature, signature
from nav_input import load_scene


class Operator:
    def __init__(self, bank, scheme):
        self.b = bank
        self.method = scheme["method"]
        self.strength = scheme["strength"]
        self.fixed = 1. if self.strength == "likelihood" else float(self.strength)
        self.bias = (
            torch.einsum("lhk,lk->lh", bank["basis"], bank[self.method]) * self.fixed
            if self.method in ("mean","unit") and self.strength != "likelihood" else None
        )

    def __call__(self, layer, h):
        if self.bias is not None:
            delta = self.bias[layer].expand_as(h)
            return (h.float()+delta).to(h.dtype), delta.norm(dim=-1), None, delta
        b = {k: v[layer] for k,v in self.b.items()}
        z = h.float() @ b["basis"]
        if self.method in ("mean","unit"):
            d = b[self.method].expand_as(z)
        elif self.method in ("covariance","ot"):
            matrix = b["cov" if self.method=="covariance" else "ot"]
            d = (z-b["mu"][0]) @ matrix.T + b["mu"][1] - z
        else:
            mid = F.silu(F.linear((z-b["mu"][0])/b["scale"], b["w1"], b["b1"]))
            d = F.linear(mid,b["w2"],b["b2"])
        gate = None
        if self.strength == "likelihood":
            a,c = z-b["mu"][0],z-b["mu"][1]
            q0 = ((a@b["precision"][0])*a).sum(dim=-1)
            q1 = ((c@b["precision"][1])*c).sum(dim=-1)
            gate = ((q1-q0+b["logdet"][1]-b["logdet"][0])/(2*z.shape[-1])).sigmoid()
            d = d * gate.unsqueeze(-1)
        else:
            d = self.fixed*d
        delta = d @ b["basis"].T
        return (h.float()+delta).to(h.dtype), d.norm(dim=-1), gate, d


@contextmanager
def residuals(model, operator, prompt):
    norms = [[] for _ in range(16)]
    gates = [[] for _ in range(16)]
    displacements = [[] for _ in range(16)]
    positions = []
    active = [slice(0,0)]
    vlm = model.vlm

    def where(module,args,kwargs):
        ids = kwargs["input_ids"]
        if ids.shape[-1]==prompt and not positions and kwargs.get("pixel_values") is not None:
            active[0] = slice(prompt-1,prompt)
            positions.append(prompt-1)
            return
        # There is no padding or batching across scenes in this path.
        start = positions[-1]+1
        active[0] = slice(None)
        positions.extend(range(start,start+ids.shape[-1]))

    with ExitStack() as stack:
        stack.callback(vlm.register_forward_pre_hook(where,with_kwargs=True).remove)
        for layer, block in enumerate(vlm.model.language_model.layers[16:32]):
            def hook(module,args,output,slot=layer):
                where_ = active[0]
                edited, norm, gate, displacement = operator(slot,output[:,where_])
                output[:,where_] = edited
                norms[slot].append(norm.flatten())
                displacements[slot].append(displacement)
                if gate is not None:
                    gates[slot].append(gate.flatten())
                return output
            stack.callback(block.register_forward_hook(hook).remove)
        yield norms,gates,positions,displacements


def norm_summary(norms, displacements, positions, case, name):
    ns = torch.stack([torch.cat(row) for row in norms]).cpu().numpy()
    assert ns.shape == (16, len(positions)), (name, ns.shape, len(positions))
    bad = ~np.isfinite(ns)
    count = int(bad.sum())
    if count:
        # Squaring large but finite FP32 displacements can overflow the diagnostic.
        # Compute just those norms in FP64 after generation, outside the model path.
        ns = ns.astype(np.float64)
        for slot in np.flatnonzero(bad.any(axis=1)):
            values = torch.cat(displacements[slot], dim=1)[0].cpu().numpy()
            affected = values[bad[slot]].astype(np.float64)
            if not np.isfinite(affected).all():
                raise ValueError(f"Non-finite intervention displacement for {case['query']['token']} {name} layer {slot+16}")
            ns[slot, bad[slot]] = np.linalg.norm(affected, axis=-1)
    diagnostic = {"tokens_injected": len(positions), "mean_norm_by_layer": ns.mean(1).tolist(),
                  "max_norm": float(ns.max())}
    if count:
        diagnostic["norms_recomputed_in_fp64"] = count
    return ns.shape, diagnostic


class Runner:
    def __init__(self, vision=True):
        torch.set_num_threads(1)
        assert torch.cuda.device_count()==1
        self.policy = RecordedPolicy("rl")
        self.model = self.policy.model
        self.vision = vision
        self.schemes = read(WORK/"schemes.json")
        self.bank = lru_cache(maxsize=42)(self.bank)
        self.operator = lru_cache(maxsize=630)(self.operator)

    def bank(self,key):
        with np.load(WORK/"banks"/f"{key}.npz") as data:
            return {k:torch.from_numpy(data[k]).to(self.model.device) for k in data.files if k!="mlp_loss"}

    def operator(self,name):
        scheme=self.schemes[name]
        return Operator(self.bank(scheme["bank"]),scheme)

    @torch.inference_mode()
    def scene(self, case):
        scene,_=load_scene(case["query"])
        inputs=self.policy.prepare(scene)
        expected=next(iter(case["reference"].values()))
        assert input_signature(inputs)==expected["processed_input_sha256"],scene.token
        inputs={k:v.to(self.model.device) if torch.is_tensor(v) else v for k,v in inputs.items()}
        return inputs

    @contextmanager
    def visit(self):
        model=self.model.vlm.model
        get=model.get_image_features
        saved=[]

        def cached(*args,**kwargs):
            if not saved:
                saved.append(get(*args,**kwargs))
            return saved[0]

        with patch.object(model,"get_image_features",cached if self.vision else get):
            yield

    @torch.inference_mode()
    def run(self, inputs, case, name, seeds):
        model=self.model
        capture=CaptureTurn(model,inputs)
        prompt=inputs["input_ids"].shape[-1]
        if name is None:
            cache,anchor=capture.prefill()
            diagnostic={}
        else:
            with residuals(model,self.operator(name),prompt) as (norms,gates,positions,displacements):
                cache,anchor=capture.prefill()
            assert positions == list(range(prompt-1,capture.turn["last_valid_token_index"]+1))
            shape, diagnostic = norm_summary(norms, displacements, positions, case, name)
            if gates[0]:
                gs=torch.stack([torch.cat(row) for row in gates]).cpu().numpy()
                assert gs.shape==shape and np.isfinite(gs).all(), (case["query"]["token"], name)
                diagnostic["gates_f32_zlib"]=base64.b64encode(zlib.compress(gs.astype("<f4").tobytes(),1)).decode()
                diagnostic["gate_summary"]=[float(gs.mean()),float((gs<.05).mean()),float((gs>.95).mean())]
        expert=model.planning_expert
        sample=expert.sample
        outputs={}
        for seed in seeds:
            ref=case["reference"][str(seed)]
            def sample_checked(**kwargs):
                if "expert_noise" in ref:
                    kwargs["noise"]=torch.as_tensor(ref["expert_noise"],dtype=kwargs["noise"].dtype,device=model.device)
                # Native-generator noise is a function of the seed alone. Hash it
                # once per worker as each scene visits many candidate programs.
                key=seed if "expert_noise" not in ref else None
                if key is None:
                    actual=signature(kwargs["noise"])
                else:
                    if not hasattr(self,"noise_digest"):
                        self.noise_digest={}
                    if key not in self.noise_digest:
                        self.noise_digest[key]=signature(kwargs["noise"])
                    actual=self.noise_digest[key]
                assert actual==ref["expert_noise_sha256"]
                return sample(**kwargs)
            with patch.object(expert,"sample",sample_checked):
                trajectory=model._plan_from_cache(cache,anchor,inputs,1,model.config.num_inference_steps,seed)
                trajectory=trajectory[0]
            assert trajectory.shape==(50,3) and np.isfinite(trajectory).all()
            outputs[str(seed)]=trajectory[4:40:5].tolist()
        return {"scheme":name,"plans":outputs,"turn":capture.turn,"intervention":diagnostic}
