"""Original ranked pair, with optional omission of fixed heads or new weight files."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HOME = Path(__file__).resolve().parents[1]
ORIGINAL = HOME.parent / "1202-vla-action-head"
sys.path.insert(0, str(ORIGINAL / "delivery/edge-g2-ab-human"))
from run_shared import Readout, SharedForward


SEEDS = (271011, 271012, 271071, 271072, 271073, 271074)
CHOICES = {"p6-r3": (6, 3), "p5-r3": (5, 3), "p4-r3": (4, 3), "p3-r3": (3, 3),
           "p6-r2": (6, 2), "p6-r1": (6, 1)}
RULES = {"A": Readout(("v1",), 0.001, 0).native(),
         "B": Readout(("v1", "v2"), 0.008, 1 / 3).native()}


class Action:
    def __init__(self, assets):
        shared = SharedForward(assets)
        self.net, self.geometry = shared.ensemble, shared.geometry

    @torch.inference_mode()
    def bank(self, z, query, aux, requests):
        net = self.net
        observed = net.original.model.observations(z, query, aux)
        sizes = [CHOICES[tag] for role, tag in requests]
        total_p = max(n for n, _ in sizes)
        total_r = max(n for _, n in sizes)
        references = torch.stack([head(*observed) for head in net.original.references[:total_r]], dim=1)
        encoded = net.core.encode(references)
        reference = {n: net.core.decode(encoded[:, :n].mean(1)).numpy() for _, n in set(sizes)}
        generator_outputs = []
        for seed in SEEDS[:total_p]:
            poses, logits = net.generators[seed](*observed)
            generator_outputs.append((poses.numpy(), logits.sigmoid().numpy()))
        selected = {}
        for role, tag in requests:
            count_p, count_r = CHOICES[tag]
            key = role, count_r
            if key not in selected:
                selected[key] = []
            plans = selected[key]
            point = reference[count_r][:, None]
            for poses, probabilities in generator_outputs[len(plans):count_p]:
                joined = np.concatenate((poses, point), axis=1)
                plans.append(net.original.apply(joined, probabilities, RULES[role]))
        commands = []
        for (role, tag), (count_p, count_r) in zip(requests, sizes, strict=True):
            physical = np.stack(selected[role, count_r][:count_p], axis=1)
            representative, _ = self.geometry.medoid(physical)
            commands.append(torch.from_numpy(self.geometry.se2_mean(physical, representative)))
        return tuple(commands)


def load_policy(checkpoint_path, device=None):
    document = json.loads(Path(checkpoint_path).read_bytes())
    actor = Action(document["assets"])
    request = ((document["role"], document["variant"]),)

    def predict(z, query, aux):
        return actor.bank(z, query, aux, request)[0]

    return predict
