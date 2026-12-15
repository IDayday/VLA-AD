"""Select only actual complete causal actions, including the signed recorded recovery."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from navhard_selector_actor import BANK as THREE_BANK, checked, load_module, paths
from offset_selector_actor import causal_features

BANK = (*THREE_BANK, "recorded-recovery-mean")
ALTERNATIVES = (0, 1, 3)
BASE = 2
DIMENSION = 248


class RecoveryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(DIMENSION,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,4))

    def forward(self, observation):
        return self.encoder(observation)


def append_recovery(base, added):
    extra = torch.from_numpy(np.asarray(added,dtype=np.float32))
    x,y,yaw = extra.unbind(-1)
    physical = torch.stack((x/20,y/8,torch.sin(yaw),torch.cos(yaw)),dim=-1).flatten(1).clamp(-5,5)
    return torch.cat((base,physical),dim=1)


def features(z,bank,aux):
    return append_recovery(causal_features(z,bank[:,:3],aux),bank[:,3])


def choices(estimates, rule, allow_recovery=True):
    if rule["mode"] == "fallback":
        return np.full(len(estimates),BASE,dtype=np.int64)
    gains = 5 * estimates[:,:3]
    if not allow_recovery:
        gains[:,2] = -np.inf
    picked = gains.argmax(1)
    amount = gains[np.arange(len(picked)),picked]
    shift = np.expm1(np.clip(estimates[:,3],0,6))
    trigger = (amount >= rule["estimated_idm_gain"]) & (shift >= rule["estimated_shift_m"])
    return np.where(trigger,np.asarray(ALTERNATIVES)[picked],BASE)


def recovery_actor(identity):
    entry = load_module("frozen_source_recovery_original_weights",checked(identity["actor"]))
    return entry.load_policy(checked(identity["checkpoint"]),"cpu")


class FourBank:
    def __init__(self, identity):
        backend=load_module("same_six_drivor_frozen_sources",checked(identity["committee_program"]))
        self.same_six=backend.DrivoRCommittee(identity["committee"])
        self.recovery=recovery_actor(identity["recovery"])

    def __call__(self,z,q,aux):
        before=paths(self.same_six,z,q,aux)
        added=self.recovery(z,q,aux).numpy()
        return np.concatenate((before,added[:,None]),axis=1)


class RecoveryPolicy:
    def __init__(self,config_path,bank=None):
        identity=json.loads(Path(config_path).read_bytes())
        if tuple(identity["bank"])!=BANK:
            raise ValueError("The fixed recovery action menu has changed")
        self.bank=FourBank(identity) if bank is None else bank
        self.mean=torch.tensor(identity["features"]["mean"])
        self.std=torch.tensor(identity["features"]["std"])
        self.rule=identity["rule"]
        self.actors=[]
        for item in identity["weights"]:
            head=RecoveryHead()
            head.load_state_dict(torch.load(checked(item),weights_only=True,map_location="cpu"))
            self.actors.append(head.eval().requires_grad_(False))
        if len(self.actors)!=3:
            raise ValueError("The recovery head requires its three signed fitting seeds")

    def evidence(self,x):
        norm=((x-self.mean)/self.std).clamp(-15,15)
        return torch.stack([p(norm) for p in self.actors]).mean(0).numpy()

    @torch.inference_mode()
    def __call__(self,z,q,aux):
        bank=self.bank(z,q,aux)
        selected=choices(self.evidence(features(z,bank,aux)),self.rule)
        return torch.from_numpy(bank[np.arange(len(bank)),selected])


def load_policy(config_path,device=None):
    return RecoveryPolicy(config_path)
