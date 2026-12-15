"""Select within six frozen proposal sources, all with the same DrivoR reference."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch


def module(name,path):
    spec=spec_from_file_location(name,path)
    result=module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


checked=module('seed_inference_asset_binding',Path(__file__).with_name('navhard_alt_seed_actor.py')).checked


class DrivoRCommittee:
    def __init__(self, source):
        ensemble_config, ensemble_actor, readout = (checked(source[k]) for k in ('ensemble_config','ensemble_actor','readout'))
        import json
        cfg=json.loads(ensemble_config.read_bytes())
        path=checked({'path':cfg['freeze'],'sha256':cfg['freeze_sha256']})
        self.backend=module('frozen_committee_for_drivor',ensemble_actor)
        self.core=self.backend.Ensemble(path)
        self.apply=module('frozen_navhard_committee_readout',readout).apply

    @torch.inference_mode()
    def __call__(self, z, q, aux, rules, bc_control=False):
        import numpy as np
        e=self.core
        x=e.original.model.observations(z,q,aux)
        direct=e.core.decode(e.core.encode(torch.stack([head(*x) for head in e.original.model.direct],dim=1)).mean(1)).numpy()
        options={k:[] for k in rules}
        if bc_control:
            bc=e.core.decode(e.core.encode(torch.stack([head(*x) for head in e.original.references],dim=1)).mean(1)).numpy()
            options['six-hard-mean']=[]
        for proposal in e.generators.values():
            actors,raw=proposal(*x)
            poses,scores=actors.numpy(),raw.sigmoid().numpy()
            pool=np.concatenate((poses,direct[:,None]),axis=1)
            for name,rule in rules.items():
                options[name].append(self.apply(pool,scores,rule))
            if bc_control:
                options['six-hard-mean'].append(self.backend.within_head(poses,scores,bc))
        result={}
        for name,heads in options.items():
            six=np.stack(heads,axis=1)
            representative,_=self.backend.medoid(six)
            result[name]=self.backend.se2_mean(six,representative)
        return result


def load_policy(checkpoint_path, device=None):
    import json
    from pathlib import Path

    config=json.loads(Path(checkpoint_path).read_bytes())
    actor=DrivoRCommittee(config['source'])
    def predict(z,query,aux):
        alone={config['name']:config['rule']}
        return torch.from_numpy(actor(z,query,aux,alone)[config['name']])
    return predict
