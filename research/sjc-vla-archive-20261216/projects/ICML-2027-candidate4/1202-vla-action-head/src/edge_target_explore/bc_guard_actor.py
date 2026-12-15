"""Apply the original source-only support gate to fixed BC-mixed and pure-BC actions."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import torch


TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / 'src/edge_evening'))
from selection import nearest, support_features


def verified(ref):
    path = TASK / ref['path']
    with path.open('rb') as stream:
        h = hashlib.file_digest(stream, 'sha256').hexdigest()
    if h != ref['sha256']:
        raise ValueError(f'Changed source support dependency: {path}')
    return path


def module(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Support:
    def __init__(self, config):
        verified(config['source_support_logic'])
        self.s = torch.load(verified(config['source_support_weights']), map_location='cpu', weights_only=True)
        if (self.s['bank'].shape != (4096, 32) or self.s['mean'].shape != (216,)
                or float(self.s['threshold']) != config['threshold']):
            raise ValueError('The fixed calibrated support population changed')
        self.last = torch.nn.Sequential(torch.nn.LayerNorm(2048), torch.nn.Linear(2048, 192)).eval().requires_grad_(False)
        generator = torch.load(verified(config['source_generator']), map_location='cpu', weights_only=True)
        self.last.load_state_dict({k.removeprefix('last.'): v for k, v in generator.items() if k.startswith('last.')}, strict=True)

    @torch.inference_mode()
    def distances(self, context):
        x = ((support_features(context.cpu().float()) - self.s['mean']) / self.s['sd']).clamp(-8, 8)
        return nearest(x @ self.s['proj'], self.s['bank'])

    @torch.inference_mode()
    def from_features(self, query, aux):
        query = query.cpu()
        if query.dtype == torch.uint16:
            query = query.view(torch.bfloat16)
        return self.distances(torch.cat((self.last(query.float()), aux.cpu().float()), dim=1))


def load_policy(checkpoint_path, device=None):
    stored = json.loads(Path(checkpoint_path).read_bytes())
    support = Support(stored)
    plugin = module('edge_bc_guard_anchor', verified(stored['mixture_program']))
    model = plugin.load_policy(verified(stored['mixture_policy']), device=torch.device('cpu'))

    @torch.inference_mode()
    def run(z, query, aux):
        inputs = model.model.observations(z, query, aux)
        distances = support.from_features(inputs[1], inputs[2])
        run.last_distance = distances.tolist()
        inside = distances <= support.s['threshold']
        direct = model.core.decode(model.core.encode(torch.stack([head(*inputs) for head in model.references], dim=1)).mean(1))
        if inside.any():
            observations = tuple(x[inside] for x in inputs)
            poses, scores = model.model.proposals(*observations)
            plan = model.apply(torch.cat((poses, direct[inside, None]), dim=1).numpy(), scores.sigmoid().numpy(), model.rule)
            direct[inside] = torch.from_numpy(plan)
        return direct

    return run
