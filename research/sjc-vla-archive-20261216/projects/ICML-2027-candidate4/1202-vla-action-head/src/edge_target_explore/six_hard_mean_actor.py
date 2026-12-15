"""Use the exact six proposal policies, with no pull towards the shared BC reference."""

from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
from pathlib import Path

import torch


TASK = Path(__file__).resolve().parents[2]
NAME = 'six-hard-mean'


def verify(record):
    path = TASK / record['path']
    with path.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != record['sha256']:
            raise ValueError('Frozen six-proposal actor changed')
    return path


def load_policy(checkpoint_path, device=None):
    configured = json.loads(Path(checkpoint_path).read_bytes())
    if (configured['mode'], configured['alpha']) != (NAME, 0.):
        raise ValueError('Only the registered hard candidate mean is valid')
    original = json.loads(verify(configured['original_weights']).read_bytes())
    freeze = verify({'path': original['freeze'], 'sha256': original['freeze_sha256']})
    plugin = verify(configured['original_actor'])
    spec = spec_from_file_location('original_matched_six_proposal_actor', plugin)
    backend = module_from_spec(spec)
    spec.loader.exec_module(backend)
    if original['mode'] != backend.MODES[0]:
        raise ValueError('The historical B policy is no longer the six-trajectory circular mean')
    ensemble = backend.Ensemble(freeze)

    @torch.inference_mode()
    def execute(z, query, aux):
        inputs = ensemble.original.model.observations(z, query, aux)
        references = torch.stack([head(*inputs) for head in ensemble.original.references], dim=1)
        direct = ensemble.core.decode(ensemble.core.encode(references).mean(1)).numpy()
        _, hard = ensemble.group(inputs, direct, backend.RULE)
        representative, _ = backend.medoid(hard)
        return torch.from_numpy(backend.se2_mean(hard, representative))

    return execute
