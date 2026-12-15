"""Run the fixed six-component generator with one matched learned behavior reference."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import torch

TASK = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def load_policy(checkpoint_path, device=None):
    return Actor(checkpoint_path)


class Actor:
    def __init__(self, checkpoint_path):
        config = json.loads(Path(checkpoint_path).read_bytes())

        def verified(item):
            path = TASK / item['path']
            with path.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            if checksum != item['sha256']:
                raise ValueError(f'Changed anchor deployment asset {path}')
            return path

        files = {k: verified(item) for k, item in config['programs'].items()}
        baseline = module('edge_anchor_base', files['base-predict'])
        self.core = baseline.core
        self.model = baseline.load_policy()
        self.apply = module('edge_anchor_readout', files['readout']).apply
        self.rule = config['rule']
        self.references = []
        for item in config['reference_weights']:
            ref = self.core.TrajectoryHead(192)
            ref.load_state_dict(torch.load(verified(item), map_location='cpu', weights_only=True), strict=True)
            self.references.append(ref.eval().requires_grad_(False))
        if len(self.references) not in (1, 3):
            raise ValueError('Expected a single matched direct head or a fixed three-seed mean')

    @torch.inference_mode()
    def __call__(self, z, query, aux):
        observed = self.model.observations(z, query, aux)
        proposals, conf = self.model.proposals(*observed)
        refs = [actor(*observed) for actor in self.references]
        direct = refs[0] if len(refs) == 1 else self.core.decode(self.core.encode(torch.stack(refs, dim=1)).mean(1))
        poses = torch.cat((proposals, direct[:, None]), dim=1)
        return torch.from_numpy(self.apply(poses.numpy(), conf.sigmoid().numpy(), self.rule))
