"""Freeze the four spatial families and predict on sealed observations."""

import argparse
import json
from pathlib import Path
import os
import time

import numpy as np
import torch

from action_head import HeadConfig
from deploy_policy import FrozenPolicy
from pack_labels import atomic_json
from spatial_vlm_full_data import CACHE_WORLD, ObservationBank
from spatial_vlm_geometry import READ_MODES, SpatialGeometryHead
from spatial_vlm_head import SpatialFrame
from tracking_geometry import SUPRIM_VOCAB_SHA256, load_vocabulary
from vlm_extract import checked_document, file_digest
from vlm_prefix import TASK, WEIGHT_SHA256


SEEDS = (1202,1203,1204)
CELLS = TASK/'cache/cells256.npz'
LOOKUP = TASK/'cache/tracking-native-v22'
CONFIRM = TASK/'evidence/native/tune-panels/confirmation.json'
FIXED_POPULATIONS = {
    'TUNE': {'protocol':'navtrain-tune-confirmation','count':15859,'versions':['v1.1','v2.2'],
             'panel':str(CONFIRM),'past_regular_controls_seen':True,'score_access':'confirmation'},
    'TEST': {'protocol':'navtest-full','count':12146,'versions':['v1.1','v2.2'],
             'panel':None,'score_access':'sealed'},
    'NAVHARD': {'protocol':'navhard-full-two-stage','count':5912,'version_groups':225,
                'versions':['v2.2'],'panel':None,'score_access':'sealed'},
}


def specification(mode, members, name=None):
    return {'name':name or f'spatial_vlm-{mode}-s{members[0]["seed"]}',
            'kind':'spatial_vlm','read_geometry':mode,'budget':64,'prior':.025,
            'interval':.1,'actions':8192,'query_points_per_action':24,
            'selection_geometry':'executed','members':members,
            'cells':str(CELLS),'table':str(LOOKUP)}


def freeze(train, dev_receipt, output):
    learned = json.loads((train/'PASS.json').read_text())
    native_dev = json.loads(dev_receipt.read_text())
    if (learned['status']!='PASS' or learned['seeds']!=list(SEEDS) or learned['modes']!=list(READ_MODES)
            or learned['train_count']!=85813 or learned['dev_count']!=1577 or learned['world']!=16
            or learned['batch']!=64 or learned['epochs']!=16 or native_dev['status']!='PASS'):
        raise ValueError('Full matched spatial training and development scoring are prerequisites')
    if any(native_dev['versions'][key]['tokens']!=1577 for key in ('v1.1','v2.2')):
        raise ValueError('Development scoring population changed')
    if learned['inputs']['vlm_sha256'] != WEIGHT_SHA256 or learned['inputs']['vocabulary_sha256'] != SUPRIM_VOCAB_SHA256:
        raise ValueError('Release identity changed')
    chosen = learned['selected_epoch']
    weights = {}
    for member in learned['checkpoints']:
        mode, seed = member['mode'], member['seed']
        checkpoint = (train / member['weights']).resolve()
        if (mode,seed) in weights or member['epoch']!=chosen or file_digest(checkpoint)!=member['weights_sha256']:
            raise ValueError('Selected checkpoint differs from completed full fit')
        weights[mode,seed]={'seed':seed,'weights':str(checkpoint),'sha256':member['weights_sha256'],'epoch':chosen}
    policies = []
    for mode in READ_MODES:
        members = [weights[mode,seed] for seed in SEEDS]
        policies.extend(specification(mode,[member]) for member in members)
        policies.append(specification(mode,members,name=f'spatial_vlm-{mode}-ensemble'))
    populations = {
        name: contract | {'obs_manifest_sha256':file_digest(TASK/'cache/vlm-manifests'/f'{name}.json'),
                          'panel_sha256':file_digest(Path(contract['panel'])) if contract['panel'] else None}
        for name,contract in FIXED_POPULATIONS.items()
    }
    output.mkdir(parents=True,exist_ok=True)
    frozen = {'schema':1,'policy_count':16,'seeds':list(SEEDS),'selected_epoch':chosen,'policies':policies,
              'training_rows':85813,'model_selection_rows':1577,'training_receipt_sha256':file_digest(train/'PASS.json'),
              'dev_scoring_receipt_sha256':file_digest(dev_receipt),
              'camera':'CAM_F0 original image and provided current calibration',
              'language_feature_shape':[67,1536],'vision_feature_shape':[16,32,1024],'command_shape':[40,3],
              'appearance_backbone_sha256':WEIGHT_SHA256,'vocabulary_sha256':SUPRIM_VOCAB_SHA256,
              'cells_sha256':file_digest(CELLS),'geometry_lookup_sha256':file_digest(LOOKUP/'TABLE.json'),
              'ensemble':'one shared K64 shortlist from mean coarse priorities; mean fine and coarse utilities and log prior',
              'blend':.25,'read_dtype':'bfloat16 action head autocast', 'inference_batch_per_rank':16,
              'populations':populations}
    path = output/'policy-specs.json'
    spec_sha = checked_document(path,frozen)
    checked_document(output/'PASS.json',{'status':'PASS','policy_count':16,'selected_epoch':chosen,
                     'spec_sha256':spec_sha,'target_score_access':'sealed','three_seeds':list(SEEDS)})
    print(f'frozen {len(policies)} policies at epoch {chosen} with spec {spec_sha}',flush=True)


class FrozenSpatialPolicy(FrozenPolicy):
    def __init__(self, spec, device, snapshots=None):
        self.spec = spec
        self.device = torch.device(device)
        self.kind = spec['kind']
        self.budget = spec['budget']
        self.prior = spec['prior']
        self.interval = spec['interval']
        if (self.kind!='spatial_vlm' or self.budget!=64 or self.prior!=.025 or self.interval!=.1
                or len(spec['members']) not in (1,3)):
            raise ValueError('Spatial policy differs from the fixed K64 protocol')
        if snapshots is None:
            snapshots = {}
        self.heads = []
        for member in spec['members']:
            identity = member['sha256']
            if identity not in snapshots:
                path = Path(member['weights'])
                if file_digest(path) != identity:
                    raise ValueError(f'Changed frozen snapshot {path}')
                state = torch.load(path,map_location='cpu',weights_only=True)
                cfg = HeadConfig(**state.get('head_config',state.get('cfg')))
                if (state['mode']!=spec['read_geometry'] or state['seed']!=member['seed']
                        or state['epoch']!=member['epoch'] or cfg.shortlist!=64
                        or cfg.imitation_weight!=.025):
                    raise ValueError('Snapshot metadata differs from the frozen policy')
                model = SpatialGeometryHead(cfg,spec['cells'],spec['table'],self.device,spec['read_geometry'])
                model.load_state_dict(state['model'])
                snapshots[identity] = model.eval()
            self.heads.append(snapshots[identity])
        self.commands = self.heads[0].commands
        if self.commands.shape != (8192,40,3):
            raise ValueError('Frozen vocabulary does not contain the expected physical commands')
        # The inherited public policy keeps the same shared shortlist implementation.


def inputs(view, section, rank, world):
    source = view.source
    if source.manifest_sha256 != section['obs_manifest_sha256']:
        raise ValueError('Observed scene manifest differs from the freeze')
    if section['panel'] is not None:
        panel = Path(section['panel'])
        if file_digest(panel)!=section['panel_sha256'] or source.name!='TUNE':
            raise ValueError('Confirmation panel changed after freeze')
        selected = json.loads(panel.read_text())['tokens']
    else:
        selected = source.tokens
    if len(selected)!=section['count'] or len(set(selected))!=len(selected):
        raise ValueError('Expected all permitted final observation tokens once')
    allowed = {source.position[token] for token in selected}
    if world != CACHE_WORLD:
        raise ValueError('Formal inference requires the 16-device assignment')
    aligned = [int(i) for i in source.rank_rows[rank] if int(i) in allowed]
    return aligned, selected


def read_freeze(path):
    receipt = json.loads((path.parent/'PASS.json').read_text())
    content = json.loads(path.read_text())
    if (receipt['status']!='PASS' or receipt['spec_sha256']!=file_digest(path)
            or content['policy_count']!=16 or len(content['policies'])!=16
            or content['cells_sha256']!=file_digest(CELLS)
            or content['geometry_lookup_sha256']!=file_digest(LOOKUP/'TABLE.json')):
        raise ValueError('Frozen formal specification or supporting assets changed')
    return content, receipt['spec_sha256']


def predict(a):
    import tempfile
    import shutil

    sealed, contract_sha = read_freeze(a.specs)
    rank = int(os.environ.get('LOCAL_RANK',0))
    world = int(os.environ.get('WORLD_SIZE',1))
    torch.set_num_threads(1)
    device = torch.device('cuda',rank)
    torch.cuda.set_device(device)
    source = ObservationBank(a.cache/a.split,a.split)
    selected, _ = inputs(source,sealed['populations'][a.split],rank,world)
    a.out.mkdir(parents=True,exist_ok=True)
    dest = a.out/f'rank-{rank:02d}'
    receipt_path = dest/'PASS.json'
    if receipt_path.exists():
        frozen = json.loads(receipt_path.read_text())
        if (frozen['status']=='PASS' and frozen['split']==a.split and frozen['spec_sha256']==contract_sha
                and frozen['indices']==selected):
            return
        raise ValueError('Previously generated predictions use another identity')
    vision, camera = source.read(selected)
    prefix_root = Path(source.source.prefix_identity['root'])
    prefix = np.load(prefix_root/'prefix.npy',mmap_mode='r',allow_pickle=False)[selected]
    aux = np.load(prefix_root/'aux.npy',mmap_mode='r',allow_pickle=False)[selected]
    if prefix.shape != (len(selected),67,1536) or aux.shape!=(len(selected),24):
        raise ValueError('Observed linguistic features disagree with the freeze')
    prefix, vision, camera, aux = (torch.from_numpy(x).to(device) for x in (prefix,vision,camera,aux))
    temporary = Path(tempfile.mkdtemp(prefix=f'.{dest.name}.',dir=a.out))
    start = time.monotonic()
    policy_names = []
    try:
        snapshots = {}
        batch = sealed['inference_batch_per_rank']
        for spec in sealed['policies']:
            model = FrozenSpatialPolicy(spec,device,snapshots)
            actions = []
            for offset in range(0,len(selected),batch):
                ix = slice(offset,offset+batch)
                picked, shortlist = model.decide(SpatialFrame(prefix[ix],vision[ix],camera[ix]),aux[ix])
                if shortlist.shape!=(len(picked),64) or not torch.all((shortlist==picked[:,None]).any(1)):
                    raise ValueError('A trajectory was chosen outside the common K64 budget')
                actions.append(picked.cpu().numpy())
            result = np.concatenate(actions)
            if len(result)!=len(selected) or not ((result>=0)&(result<8192)).all():
                raise ValueError('Invalid frozen policy selection')
            np.save(temporary/f'{spec["name"]}.npy',result,allow_pickle=False)
            policy_names.append(spec['name'])
        checked_document(temporary/'PASS.json',{'status':'PASS','split':a.split,'spec_sha256':contract_sha,
                         'indices':selected,'names':policy_names,'rank':rank,'world':world,
                         'wall_seconds':time.monotonic()-start,'peak_bytes':torch.cuda.max_memory_allocated(rank)})
        temporary.rename(dest)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def merge(a):
    sealed, contract_sha = read_freeze(a.specs)
    source = ObservationBank(a.cache/a.split,a.split)
    section = sealed['populations'][a.split]
    population = inputs(source,section,0,CACHE_WORLD)[1]
    order = {source.source.position[token]:j for j,token in enumerate(population)}
    names = [spec['name'] for spec in sealed['policies']]
    selections = np.full((len(names),len(population)),-1,dtype=np.int64)
    included = set()
    for rank in range(CACHE_WORLD):
        folder = a.out/f'rank-{rank:02d}'
        proof = json.loads((folder/'PASS.json').read_text())
        indices, _ = inputs(source,section,rank,CACHE_WORLD)
        if (proof['status']!='PASS' or proof['rank']!=rank or proof['indices']!=indices or proof['names']!=names
                or proof['spec_sha256']!=contract_sha or proof['split']!=a.split or set(indices)&included):
            raise ValueError('Prediction rank receipt differs from fixed population')
        where = [order[i] for i in indices]
        for j,name in enumerate(names):
            values = np.load(folder/f'{name}.npy',allow_pickle=False)
            if values.shape!=(len(where),) or values.dtype.kind not in 'iu':
                raise ValueError('Frozen prediction shape changed')
            selections[j,where] = values
        included.update(indices)
    if included!=set(order) or not ((selections>=0)&(selections<8192)).all():
        raise ValueError('Incomplete frozen prediction coverage')
    vocabulary = load_vocabulary()
    reports = []
    for name, ids in zip(names,selections,strict=True):
        path = a.out/f'{name}.npz'
        pending = path.with_suffix('.pending.npz')
        np.savez(pending,token=np.asarray(population),poses=vocabulary[ids],action_id=ids)
        pending.replace(path)
        reports.append({'name':name,'interval':.1,'path':path.name,'sha256':file_digest(path)})
    atomic_json(a.out/'policies.json',{'policies':reports})
    atomic_json(a.out/'PASS.json',{'status':'PASS','rows':len(population),'policies':len(names),'split':a.split,
                'protocol':section['protocol'],'score_access':section['score_access'],'spec_sha256':contract_sha})
    print(f'{a.split}: sealed {len(names)} policies for {len(population)} observations',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    seal = sub.add_parser('freeze')
    seal.add_argument('--train',type=Path,required=True)
    seal.add_argument('--dev-receipt',type=Path,required=True)
    seal.add_argument('--out',type=Path,required=True)
    for name in ('predict','merge'):
        q = sub.add_parser(name)
        q.add_argument('--split',choices=tuple(FIXED_POPULATIONS),required=True)
        q.add_argument('--cache',type=Path,required=True)
        q.add_argument('--specs',type=Path,required=True)
        q.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if a.command=='freeze':
        freeze(a.train,a.dev_receipt,a.out)
    elif a.command=='predict':
        predict(a)
    else:
        merge(a)


if __name__ == '__main__':
    main()
