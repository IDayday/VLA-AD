"""Freeze and audit the zero-shot HUGSIM population, policies and sources."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

TASK = Path(__file__).resolve().parents[1]
WORKSPACE = TASK.parents[1]
DATA = Path('/mnt/data/hugsim')
PRIOR = WORKSPACE/'ReCogDrive/1104-hugsim_core_workflow_evaluation'
FROZEN = PRIOR/'frozen_code/r006'
VENDOR = PRIOR/'vendor'
SOURCE = VENDOR/'HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e'
ALPA = WORKSPACE/'Alpamayo/1121-first-baselines'
ALPA_RUNTIME = ALPA/'work/hugsim/runtime'
SDK20 = WORKSPACE/'Qwen-Drive/1125-qwen_drive_integration/work'
POP = ALPA/'work/hugsim/population.json'
HISTORICAL = PRIOR/'evaluation/full_v2'
VLM = Path('/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/ReCogDrive-VLM-2B')
IL_NATIVE = WORKSPACE/'ReCogDrive/1102-repair_framework_consolidation_batch13/stage4_v2/behavior_teacher'
IL_ORIGINAL = VLM.parent/'ReCogDrive-2B-IL/ReCogDrive_Diffusion_Planner_2B_IL.ckpt'
IL_SHA256 = '4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443'
CONTROLLER = 'corrected_heading_v1'
POLICIES = ('il_base', 'action_head')
NOISES = (0, 1, 2, 3, 4)
METRICS = ('hdscore', 'pdms', 'nc', 'dac', 'ttc', 'c', 'rc')
MAX_FRAMES = 400
SMOKE_SCENARIO = 'kitti360/scene-10320_10520-easy-00'
POPULATIONS = ('full', 'single', 'gate')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': digest(path)}


def assert_file(identity):
    path = Path(identity['path'])
    if digest(path) != identity['sha256']:
        raise ValueError(f'Frozen artifact changed: {path}')
    return path


def local(path):
    path = Path(path).resolve()
    if not path.is_relative_to(TASK):
        raise ValueError(f'Use a destination under {TASK}: {path}')
    return path


def write(path, value, *, immutable=False):
    path = local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        stream.write(text)
    temporary = Path(stream.name)
    try:
        if not immutable:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_text() != text:
                    raise ValueError(f'Existing frozen artifact differs: {path}')
    finally:
        temporary.unlink(missing_ok=True)


def traffic_seed(scenario):
    return int(hashlib.sha256(f'HUGSIM_simulator|{scenario}'.encode()).hexdigest()[:8], 16)


def action_seed(scenario, step, noise):
    token = hashlib.sha256(f'{scenario}|{step}'.encode()).hexdigest()[:24]
    return int(hashlib.sha256(f'{token}|20261008|{noise}'.encode()).hexdigest()[:8], 16)


def population(verify_files):
    a = read(POP)
    b = {row['scenario_id']: row for row in read(PRIOR/'resources/PREPARED_POPULATION.json')['scenarios']}
    ids = set()
    for row in a:
        scenario = row['scenario_id']
        if scenario in ids or row != b.get(scenario):
            raise ValueError(f'Published populations disagree for {scenario}')
        ids.add(scenario)
        path = Path(row['source']['path']).resolve(strict=True)
        if (not path.is_relative_to(DATA/'scenarios/compatible') or
            f'{path.parent.name}/{path.stem}' != scenario or row['dataset'] != path.parent.name):
            raise ValueError(f'Scenario metadata mismatch: {path}')
        if verify_files:
            assert_file(row['source'])
    if len(ids) != 436 or set(b) != ids or len({row['reconstruction'] for row in a}) != 81:
        raise ValueError('Expected 436 released configurations from 81 reconstructions')
    return sorted(a, key=lambda row: row['scenario_id'])


def historical_baseline(rows):
    receipt_path = HISTORICAL/'ACCEPTANCE.json'
    receipt = read(receipt_path)
    if receipt['status'] != 'PASS_HUGSIM_COMPLETE_TWO_CONTROLLER_FOUR_POLICY_FIVE_NOISE':
        raise ValueError('Historical baseline is not accepted')
    csv_path = HISTORICAL/'EPISODES.csv'
    with csv_path.open(newline='') as stream:
        baseline = [row for row in csv.DictReader(stream) if row['policy'] == 'IL_BASE' and row['controller_mode'] == CONTROLLER]
    actual = {(row['scenario_id'], int(row['noise'])) for row in baseline}
    if actual != {(row['scenario_id'], n) for row in rows for n in NOISES} or len(actual) != len(baseline):
        raise ValueError('Historical baseline episode coverage differs')
    return {
        'role': 'archived reference, paired baseline is rerun with the current encoder and same assigned device',
        'acceptance': fingerprint(receipt_path), 'episodes_csv': fingerprint(csv_path),
        'episodes': len(baseline), 'scenarios': len(rows), 'frames': sum(int(row['frames']) for row in baseline),
        'noise_indices': list(NOISES), 'controller': CONTROLLER,
        'historical_versions': dict(Counter(row['source_version'] for row in baseline)),
        'episode_mean': {key: statistics.mean(float(row[key]) for row in baseline) for key in METRICS},
        'hdscore_by_noise': {str(n): statistics.mean(float(row['hdscore']) for row in baseline if int(row['noise']) == n) for n in NOISES},
    }


def cases_for(rows, scope):
    if scope == 'single':
        return [{**row, 'noise': 0} for row in rows if row['scenario_id'] == SMOKE_SCENARIO]
    if scope == 'full':
        return [{**row, 'noise': noise} for row, noise in itertools.product(rows, NOISES)]
    selected = []
    for dataset in sorted({r['dataset'] for r in rows}):
        options = sorted((r for r in rows if r['dataset'] == dataset),
                         key=lambda r: (not r['load_HD_map'], r['mode'] != 'easy_00', r['scenario_id']))
        reconstructions = set()
        for row in options:
            if row['reconstruction'] not in reconstructions:
                selected.append({**row, 'noise': len(selected) % len(NOISES)})
                reconstructions.add(row['reconstruction'])
            if len(reconstructions) == 4:
                break
    if len(selected) != 16:
        raise ValueError('Gate must cover four distinct reconstructions from each dataset')
    return selected


def source_paths():
    names = ('zero_hug_protocol.py', 'zero_hug_actor.py', 'zero_hug_run.py', 'zero_hug_run.sh',
             'vlm_prefix.py', 'action_head.py', 'tracking_geometry.py')
    return [*(TASK/'src'/name for name in names), POP, PRIOR/'resources/PROTOCOL.json',
            FROZEN/'hg_observations.py', FROZEN/'hg_common.py', FROZEN/'hg_controller_diagnosis.py', ALPA/'code/hugsim/nav_endpoint.py',
            SOURCE/'sim/ilqr/lqr.py', SOURCE/'sim/utils/sim_utils.py', SOURCE/'sim/utils/score_calculator.py',
            SOURCE/'sim/hugsim_env/envs/hug_sim.py', ALPA_RUNTIME/'manifest.json',
            *(SOURCE/f'configs/sim/{name}_camera.yaml' for name in ('kitti360', 'nuscenes', 'pandaset', 'waymo')),
            SOURCE/'configs/sim/kinematic.yaml', *(DATA/f'configs/{name}_base.yaml' for name in ('kitti360', 'nuscenes', 'pandaset', 'waymo')),
            VLM/'config.json', VLM/'modeling_internvl_chat.py', IL_NATIVE/'COMPLETE.json',
            WORKSPACE/'ReCogDrive/1016-rl_representation_analysis/code/upstream/model/recogdrive_diffusion_planner.py']


def deploy_sources():
    return [TASK/'src'/name for name in ('deploy_policy.py','action_head.py','residual_transport.py','clean_head.py',
                                        'clean_bank_api.py','clean_execution.py','tracking_geometry.py')]


def deployment_spec(config, raw):
    if raw['kind'] not in ('public','transport','clean') or not raw.get('members'):
        raise ValueError('Invalid sealed deployment policy identity')
    spec = dict(raw)
    def file_path(path):
        source=Path(path)
        return (source if source.is_absolute() else Path(config).parent/source).resolve(strict=True)

    artifacts=[]
    spec['members']=[]
    for raw_member in raw['members']:
        member=dict(raw_member)
        for name, checksum_name in (('weights','sha256'),('readout','readout_sha256')):
            if name not in member:
                if name=='weights' or raw['kind']=='transport':
                    raise ValueError('Missing sealed checkpoint or transport readout')
                continue
            item={'path':str(file_path(member[name])),'sha256':member[checksum_name]}
            assert_file(item)
            member[name]=item['path']
            artifacts.append(item)
        spec['members'].append(member)
    if raw['kind']=='clean':
        spec['geometry_file']=str(file_path(raw['geometry_file']))
        artifacts.append(fingerprint(spec['geometry_file']))
    else:
        spec['cells']=str(file_path(raw['cells']))
        spec['table']=str(file_path(raw['table']))
        artifacts.extend(fingerprint(p) for p in (spec['cells'],Path(spec['table'])/'TABLE.json',
                                                 Path(spec['table'])/'execution.npy'))
    return {'config':fingerprint(config),'deploy':spec,'artifacts':artifacts}


def check_model(model):
    if 'deploy' in model:
        assert_file(model['config'])
        for item in model['artifacts']:
            assert_file(item)
    else:
        for item in ('config','checkpoint','cells','execution','tracking_table'):
            assert_file(model[item])


def model_spec(config):
    raw = read(config)
    if 'kind' in raw:
        return deployment_spec(config,raw)
    required = {'checkpoint', 'cells', 'tracking_table', 'decision'}
    if set(raw.keys()) - (required | {'head', 'state_key', 'name'}) or not required <= raw.keys():
        raise ValueError(f'Model specification requires exactly the documented fields: {config}')
    decision = raw['decision']
    if (not isinstance(decision, dict) or set(decision) - {'k', 'prior_weight', 'blend'} or
        any(not isinstance(value, (int,float)) or isinstance(value,bool) or not math.isfinite(value) for value in decision.values()) or
        ('k' in decision and (type(decision['k']) is not int or not 1 <= decision['k'] <= 8192)) or
        ('blend' in decision and not 0 <= decision['blend'] <= 1)):
        raise ValueError(f'Invalid frozen candidate selection parameters: {decision}')
    if raw.get('head') is not None and not isinstance(raw['head'], dict):
        raise ValueError('head must be a complete HeadConfig mapping or absent to use checkpoint config')
    source = lambda key: Path(raw[key]) if Path(raw[key]).is_absolute() else Path(config).parent/raw[key]
    table = source('tracking_table').resolve(strict=True)
    return {'config': fingerprint(config), 'checkpoint': fingerprint(source('checkpoint')), 'cells': fingerprint(source('cells')),
            'tracking_table': fingerprint(table/'TABLE.json'), 'execution': fingerprint(table/'execution.npy'),
            'head': raw.get('head'), 'state_key': raw.get('state_key','model'), 'decision': decision,
            'name': raw.get('name','action_head')}


def freeze(config, scope, destination):
    rows = population(verify_files=True)
    policy = model_spec(config)
    upstream = fingerprint(IL_ORIGINAL)
    if upstream['sha256'] != IL_SHA256:
        raise ValueError('Published IL action checkpoint fingerprint mismatch')
    il = read(IL_NATIVE/'COMPLETE.json')['weights']
    assert_file(il)
    source = {str(path): digest(path) for path in set(source_paths()+deploy_sources())}
    plan = {'status': 'FROZEN_ZERO_SHOT_HUGSIM', 'scope': scope, 'controller': CONTROLLER, 'model': policy,
            'cases': cases_for(rows,scope), 'source_sha256': source, 'native_il': il, 'published_il': upstream,
            'vlm_sha256': digest(VLM/'model.safetensors'), 'noise_indices': list(NOISES),
            'timing': {'simulation_dt_s': .25, 'control_dt_s': .5, 'maximum_steps': MAX_FRAMES,
                       'controller_wall_clock_limit_s': .05, 'actor_per_device': 1},
            'arm_order': 'IL then action if (case_index + case_index // world) is even, reversed otherwise, same rank and accelerator'}
    write(destination, plan, immutable=True)


def validate_plan(plan, ranks):
    if plan['status'] != 'FROZEN_ZERO_SHOT_HUGSIM' or plan['controller'] != CONTROLLER or plan['scope'] not in POPULATIONS:
        raise ValueError('Expected an explicitly frozen zero-shot plan')
    if plan['cases'] != cases_for(population(verify_files=False), plan['scope']) or tuple(plan['noise_indices']) != NOISES:
        raise ValueError('Frozen plan does not contain the declared episode identities')
    if ranks not in (1,16) or (plan['scope'] == 'single' and ranks != 1) or (plan['scope'] == 'gate' and ranks != 16):
        raise ValueError('One DSW device for single gate, 16 distinct devices for node gate, or 1/16 for full')
    check_model(plan['model'])
    assert_file(plan['native_il'])
    assert_file(plan['published_il'])
    for raw, expected in plan['source_sha256'].items():
        if digest(raw) != expected:
            raise ValueError(f'Frozen launch source changed: {raw}')
    if digest(VLM/'model.safetensors') != plan['vlm_sha256']:
        raise ValueError('Frozen ReCogDrive-VLM-2B changed')


def static(destination):
    import yaml
    rows = population(verify_files=True)
    asset_files = set()
    maps = set()
    for case in rows:
        config = yaml.safe_load(Path(case['source']['path']).read_text())
        scene = DATA/'scenes'/case['dataset']/config['scene_name']
        asset_files.update(scene/name for name in ('scene.pth','ground_param.pkl','cfg.yaml'))
        if bool(config['load_HD_map']) != case['load_HD_map']:
            raise ValueError('Static map configuration differs from frozen roster')
        if case['load_HD_map']:
            maps.add(ALPA_RUNTIME/'map_cache/nusc_trainval'/config['scene_name'])
        for controller in config['plan_list']:
            asset_files.add(DATA/'3DRealCar'/controller[5]/'gs.pth')
    for path in asset_files:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    for path in maps:
        if not path.is_dir() or not any(path.iterdir()):
            raise FileNotFoundError(path)
    result = {'status': 'PASS_STATIC_WITHOUT_HUGSIM_RENDER_OR_MODEL_SCORE', 'scenario_count': len(rows),
              'reconstructions': len({r['reconstruction'] for r in rows}),
              'datasets': dict(Counter(r['dataset'] for r in rows)), 'HD_maps': sum(r['load_HD_map'] for r in rows),
              'nonempty_scene_and_vehicle_files':len(asset_files), 'map_scene_directories':len(maps),
              'population_source': fingerprint(POP), 'frozen_recogdrive_population': fingerprint(PRIOR/'resources/PREPARED_POPULATION.json'),
              'historical_il_baseline': historical_baseline(rows), 'full_pairs': len(cases_for(rows,'full')),
              'full_episodes': len(cases_for(rows,'full'))*len(POLICIES)}
    write(destination,result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    s = sub.add_parser('static'); s.add_argument('--output', type=Path, required=True)
    f = sub.add_parser('freeze'); f.add_argument('--output', type=Path, required=True); f.add_argument('--model',type=Path,required=True)
    f.add_argument('--scope',choices=POPULATIONS,required=True)
    args = p.parse_args()
    if args.command == 'static':
        static(args.output)
    else:
        freeze(args.model,args.scope,args.output)
