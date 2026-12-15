"""Lock the spatial control-transfer diagnostic before rating any action."""

import argparse
import json

from control_shift import DEFAULT, SHIFTS
from vlm_extract import checked_document, file_digest
from vlm_prefix import TASK, WEIGHT_SHA256


DEV = TASK/'evidence/native/tune-panels/dev.json'
MODELS = TASK/'configs/spatial_vlm-formal-v1/policy-specs.json'
SPEC = TASK/'configs/spatial_vlm-shift-mechanism-v1.json'
SEEDS = (1202,1203,1204)
MODES = ('projected','global','command')
TARGETS = tuple(SHIFTS)
STATE_FIELDS = ('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
                'traffic_light_compliance','ego_progress','time_to_collision_within_bound','lane_keeping','history_comfort')
SAMPLE = ('source','target')


def make_contract():
    base = json.loads(MODELS.read_text())
    dev = json.loads(DEV.read_text())
    by_name = {p['name']:p for p in base['policies']}
    if len(dev['tokens']) != 1577 or len(dev['source_recordings'])!=6:
        raise ValueError('Mechanism panel differs from the fixed development panel')
    selected = {mode:{str(seed):by_name[f'spatial_vlm-{mode}-s{seed}'] for seed in SEEDS}
                for mode in MODES}
    return {'status':'PASS','name':'spatial_vlm-shift-mechanism-v1','scene_count':1577,
            'source_recordings':6,'panel_path':str(DEV),'panel_sha256':file_digest(DEV),
            'policy_specs_sha256':file_digest(MODELS),'selected_spatial_epoch':base['selected_epoch'],
            'vocabulary_sha256':base['vocabulary_sha256'],'appearance_sha256':WEIGHT_SHA256,
            'models':selected,'seeds':list(SEEDS),'modes':list(MODES),
            'tau_seconds':{'source':list(DEFAULT),**{name:list(values) for name,values in SHIFTS.items()}},
            'simulator':'native NAVSIM v2.2 LQR plus bicycle, initial state from its current ego only',
            'reference_and_human_follow_scoring_controller':True,
            'prediction_interval_seconds':.1,'prediction_length':40,'corridor_interval_seconds':.5,
            'training':'frozen, no gradient or parameter update',
            'candidate_menu':'existing projected checkpoint K64, separately for each scene and seed, shared by all cells and controls',
            'crossed_axes':{'fine_executed_geometry':list(SAMPLE),'image_corridor_geometry':list(SAMPLE)},
            'negative_controls':{'global':'fixed uniform visual samples','command':'fixed nominal command path'},
            'scoring':'pinned native v2.2 singleton with log replay and human filter; no two-frame EC',
            'aggregation':'equal seed then equal scene; 4,000 paired percentile draws over whole recordings',
            'primary_contrast':'target-corridor minus source-corridor averaged equally over fine-geometry source and target',
            'code_hashes':{f.name:file_digest(f) for f in sorted((TASK/'src').glob('spatial_vlm_shift*.py'))}}


def read_contract():
    phase=json.loads(SPEC.read_text())
    if phase['status']!='PASS' or phase['panel_sha256']!=file_digest(DEV) or phase['policy_specs_sha256']!=file_digest(MODELS):
        raise ValueError('Changed spatial transfer scientific contract')
    if any(file_digest(TASK/'src'/name)!=digest for name,digest in phase['code_hashes'].items()):
        raise ValueError('Transfer implementation changed after sealing')
    return phase,file_digest(SPEC)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    print(checked_document(SPEC,make_contract()),flush=True)
