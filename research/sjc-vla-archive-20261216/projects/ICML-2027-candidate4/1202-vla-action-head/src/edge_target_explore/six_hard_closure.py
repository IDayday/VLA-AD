"""Match the interpolation ablation and repeat the already qualified B once."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import PACKAGE, TASK, digest, read, unchanged, validated_score
from bc_expand import array, bind, mapper
from ensemble_hug import ACTOR as ORIGINAL_ACTOR, ENTRY as ENTRY_B, NAME as B, model as original_model
from ensemble_navhard_exact import LOCK as B_GATE
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import RUNTIME, episode
from six_hard_mean_actor import NAME as HARD


ROOT = TASK / 'runtime/edge-target-explore/six-hard-closure'
CONTRACT = TASK / 'research/edge-six-proposal-matched-closure.md'
NAV = ROOT / 'NAVTEST'
LOCK = ROOT / 'frozen.json'
ACTOR = Path(__file__).with_name('six_hard_mean_actor.py')
CONFIG = ROOT / 'policy.json'
HARD_ENTRY = HOME / HARD / 'hug-entry.json'
REPEAT_ROOT = ROOT / 'B-independent-replay'
MAIN = RUNTIME / B / 'full'
REPEAT = REPEAT_ROOT / CONTROLLER / B / 'full'
NEW = RUNTIME / HARD / 'full'
AUTHORITY = ROOT / 'full-authority.json'
BUCKETS = 10
HARD_NODE = 'dlch36bkb1sl1c3u'
REPEAT_NODE = 'dlc1y655hnd6ohva'


def model(name):
    if name == B:
        return original_model(name)
    if name != HARD:
        raise ValueError('Unknown fixed HUG policy')
    initial = read(ENTRY_B)
    unchanged(CONFIG,{'mode':HARD,'alpha':0.,'original_weights':bind(Path(initial['weights'])),
                      'original_actor':bind(ORIGINAL_ACTOR)})
    unchanged(HARD_ENTRY,{'kind':'custom','method':HARD,'plugin':str(ACTOR),'plugin_sha256':digest(ACTOR),
                         'weights':str(CONFIG),'weights_sha256':digest(CONFIG)})
    return HARD,CONFIG


def prepare():
    model(B)
    model(HARD)
    earlier = read(B_GATE)
    if earlier['entry'] != bind(ENTRY_B) or earlier['HUG'] != bind(MAIN/'complete.json') or earlier['HUG_HD']<.45:
        raise ValueError('This contrast must follow the same completed B')
    roster = Path(anchor_hug.hug.simulator_run.POPULATION)
    unchanged(LOCK,{'plan':bind(CONTRACT),'full_roster':{'path':str(roster),'sha256':digest(roster)},'original_B':bind(B_GATE),
                    'old_full_hug':bind(MAIN/'complete.json'),'original_B_exact_protocol':bind(MAIN/'protocol.json'),
                    'hard_weights':bind(CONFIG),'hard_actor':bind(ACTOR),'hard_entry':bind(HARD_ENTRY),
                    'original_entry':bind(ENTRY_B),'physical_node':{HARD:HARD_NODE,'B_repeat':REPEAT_NODE},
                    'complete_runs_per_new_arm':1,'select_B_again':False})
    return read(LOCK)


def engineer():
    frozen = prepare()
    torch.set_num_threads(1)
    config = read(CONFIG)
    policy = read(TASK/config['original_weights']['path'])
    original = module('six_source_proposal_original_for_check',ORIGINAL_ACTOR)
    e = original.Ensemble(TASK/policy['freeze'])
    candidate = module('strict_six_hard_mean_for_check',ACTOR).load_policy(CONFIG)
    with np.load(PACKAGE/'example-features.npz',allow_pickle=False) as fixture:
        features = [torch.from_numpy(fixture[k]) for k in ('z','query','aux')]
    z,q,state = features
    with torch.inference_mode():
        x = e.original.model.observations(z,q,state)
        r = e.core.decode(e.core.encode(torch.stack([f(*x) for f in e.original.references],dim=1)).mean(1)).numpy()
        hard = []
        for head in e.generators.values():
            proposal,score = head(*x)
            hard.append(e.original.apply(torch.cat((proposal,torch.from_numpy(r[:,None])),dim=1).numpy(),
                                         score.sigmoid().numpy(),{**original.RULE,'alpha':0.}))
        bank = np.stack(hard,axis=1)
        _, selected = e.group(x,r,original.RULE)
        if not np.array_equal(bank.view(np.uint32),selected.view(np.uint32)):
            raise ValueError('Hard mean does not use the same within-generator eligible slot as B')
        rep,_ = original.medoid(bank)
        expected = original.se2_mean(bank,rep)
        observed = candidate(*features).numpy()
        old = original.load_policy(TASK/config['original_weights']['path'])(*features).numpy()
    if not np.array_equal(observed.view(np.uint32),expected.view(np.uint32)):
        raise ValueError('New actor changed the six-head final SE(2) mean')
    differences = np.linalg.norm((observed-old)[...,:2],axis=2).max(axis=1)
    if not np.isfinite(observed).all() or not (differences>.01).any():
        raise ValueError('No meaningful physical ablation of the six final trajectories')
    unchanged(ROOT/'hug-proofs'/(HARD+'.json'),{'checkpoint':digest(CONFIG),'actor':digest(ACTOR),'authority':bind(LOCK),
                  'held_causal_inputs':8,'matching_generators_each':6,'bitwise_raw_selected_candidates':True,
                  'bitwise_manual_equal_weight_final_mean':True,'observations_action_changes_gt_1cm':int((differences>.01).sum()),
                  'max_plan_delta_m':float(differences.max()),'reference':frozen['original_entry']})


def cpu_actor():
    torch.set_num_threads(1)
    return module('exact_hard_mean_deployment', ACTOR).load_policy(CONFIG)


@torch.inference_mode()
def commands(rows):
    observations = mapper('TEST')
    history = array('TEST','aux')
    actor = cpu_actor()
    poses = np.empty((len(rows),8,3),dtype=np.float32)
    for start in range(0,len(rows),32):
        ids = rows[start:start+32]
        feature = observations.gather(ids)
        z,q,state = feature['z'],feature['query'],torch.from_numpy(history[ids])
        for i in range(len(ids)):
            poses[start+i] = actor(z[i:i+1],q[i:i+1],state[i:i+1]).numpy()[0]
    return rows,poses


def export():
    prepare()
    m = mapper('TEST')
    t = array('TEST','token').astype(str)
    blocks = m.coordinates[:,0]
    parts = [np.flatnonzero(np.isin(blocks,s)) for s in np.array_split(np.unique(blocks),BUCKETS)]
    p = np.full((len(t),8,3),np.nan,dtype=np.float32)
    with ProcessPoolExecutor(max_workers=BUCKETS,mp_context=multiprocessing.get_context('spawn')) as workers:
        for rows,pose in workers.map(commands,parts):
            p[rows] = pose
    if len(set(t))!=12146 or not np.isfinite(p).all():
        raise ValueError('Incomplete singleton real NAVTEST commands')
    signed = read(B_GATE)['forecast']
    previous = read(TASK/signed['path'])
    if bind(TASK/signed['path'])!=signed or set(t)!=set(previous):
        raise ValueError('Original B precisely executed a different cohort')
    residual = p-np.asarray([previous[k] for k in t],dtype=np.float32)
    delta = np.linalg.norm(residual[...,:2],axis=-1).max(1)
    forecast = NAV/(HARD+'.json')
    unchanged(forecast,dict(zip(t.tolist(),p.tolist(),strict=True)))
    unchanged(NAV/'forecast.json',{'physical_prediction':bind(forecast),'rows':len(t),'causal_plan':m.plan_sha,
              'original_B_prediction':signed,'authority':bind(LOCK),'hard_minus_B_count_over_1cm':int((delta>.01).sum()),
              'hard_minus_B_count_over_half_m':int((delta>.5).sum()),'max_plan_delta_m':float(delta.max())})


def score(protocol):
    proof = read(NAV/'forecast.json')
    prediction = TASK/proof['physical_prediction']['path']
    if proof['physical_prediction'] != bind(prediction) or proof['authority']!=bind(LOCK):
        raise ValueError('Changed exact hard mean actor output')
    final = NAV/protocol
    if not final.exists():
        with TemporaryDirectory(dir=NAV) as directory:
            scratch=Path(directory)/protocol
            subprocess.run([sys.executable,'-Bu','src/score_policies.py','--protocol',protocol,'--split','TEST','--workers','10',
                '--verify-scenes','16','--predictions',f'{HARD}={prediction}','--output',str(scratch)],cwd=TASK,check=True)
            scratch.rename(final)
    print(validated_score(final/'complete.json',HARD,digest(prediction),protocol),flush=True)


def compare_nav():
    from recording_selection import per_scene
    exact=read(B_GATE)
    local=read(NAV/'forecast.json')
    forecast=TASK/local['physical_prediction']['path']
    test_v2=TASK/exact['protocols']['v2']['native_receipt']
    source=per_scene(test_v2.parent,read(test_v2),B)
    labels=source.log_name.str.rsplit('_',n=2).str[0]
    groups,index,counts=np.unique(labels,return_inverse=True,return_counts=True)
    if (len(groups),len(labels),source.two_frame_extended_comfort.notna().sum())!=(44,12146,10040):
        raise ValueError('Original B accepted a different real NAVTEST cohort')
    boot=np.random.default_rng(271674).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    records={}
    for v in ('v1','v2'):
        current=NAV/v/'complete.json'
        candidate=validated_score(current,HARD,digest(forecast),v)
        p=exact['protocols'][v]
        source_path=TASK/p['native_receipt']
        baseline=per_scene(source_path.parent,read(source_path),B)
        hard=per_scene(current.parent,read(current),HARD)
        if not hard.index.equals(labels.index) or not baseline.index.equals(labels.index):
            raise ValueError('Exact B and hard actor native results cover different rows')
        if v=='v2' and (not hard.log_name.equals(baseline.log_name) or
                    not hard.two_frame_extended_comfort.notna().equals(baseline.two_frame_extended_comfort.notna())):
            raise ValueError('Exact B and hard matched NAV v2 results do not share actual EC flags')
        gaps=100*(baseline.score-hard.score).to_numpy()
        bounds=np.quantile((boot@np.bincount(index,weights=gaps))/(boot@counts),(.025,.975)).tolist()
        records[v]={'B':p,'hard':candidate,'B_minus_hard':float(gaps.mean()),'ci95':bounds}
    unchanged(NAV/'accepted.json',{'both_true_protocols':records,'recordings':44,'frames':12146,
                  'predictions':bind(NAV/'forecast.json'),'hard_alpha':0.,'selection':False})
    print(records,flush=True)


def launch(phase):
    frozen=prepare()
    selection=AUTHORITY
    if phase=='repeat':
        name,actor,gpu= B,ORIGINAL_ACTOR,REPEAT_NODE
        saved = ROOT/'hug-proofs'/(B+'.json')
        unchanged(saved,{'checkpoint':digest(model(B)[1]),'actor':digest(actor),'authority':bind(LOCK),'original':bind(MAIN/'protocol.json')})
        selection=ROOT/'repeat-authority.json'
    else:
        name,actor,gpu=HARD,ACTOR,HARD_NODE
    if phase=='smoke':
        engineer()
    else:
        if not socket.gethostname().startswith(gpu+'-'):
            raise ValueError('Use the preregistered real sixteen-card node')
        unchanged(selection,{'full_nomination':name,'fixed_study':bind(LOCK),'one_registered_full_run':True})
    with (patch.object(anchor_hug,'ROOT',ROOT),patch.object(anchor_hug,'model',model),
          patch.object(anchor_hug,'ACTOR',actor),patch.object(anchor_hug,'SELECTION',selection)):
        if phase=='repeat':
            with patch.object(anchor_hug.hug,'ROOT',REPEAT_ROOT):
                anchor_hug.launch(name,'full')
            if digest(REPEAT/'protocol.json') != frozen['original_B_exact_protocol']['sha256']:
                raise ValueError('The true runtime repeated B with a different protocol or model key')
        else:
            anchor_hug.launch(name,'smoke' if phase=='smoke' else 'full')


def comparison():
    frozen=prepare()
    old_protocol = read(MAIN/'protocol.json')
    hard_protocol = read(NEW/'protocol.json')
    if (digest(REPEAT/'protocol.json') != digest(MAIN/'protocol.json') or
            {k for k,v in old_protocol.items() if hard_protocol[k]!=v} != {'models','sources'}):
        raise ValueError('Native dynamics, clocks and seeds must be identical in the whole experiment')
    path = TASK/frozen['full_roster']['path']
    if digest(path)!=frozen['full_roster']['sha256']:raise ValueError('The true roster changed')
    roster=read(path)
    selection={r['reconstruction'] for r in anchor_hug.roster()}
    cohorts=defaultdict(list)
    for row in roster:cohorts[row['dataset']].append(row['scenario_id'])
    cohorts['full']=[r['scenario_id'] for r in roster]
    cohorts['outside_32_reconstructions']=[r['scenario_id'] for r in roster if r['reconstruction'] not in selection]
    volumes={'original_B':(B,MAIN),'independent_B':(B,REPEAT),'hard':(HARD,NEW)}
    results={}
    authority={}
    layouts={}
    for tag,(arm,home) in volumes.items():
        gate=home/'complete.json'
        d=read(gate)
        if (d['scenes'],d['reconstructions'],d['devices'],d['controller'],d['protocol_sha256'])!=(436,81,16,CONTROLLER,digest(home/'protocol.json')):
            raise ValueError('Individual true native evaluation did not accept all records and devices')
        results[tag]=dict(episode(home/'episodes'/arm/t/'accepted.json') for t in cohorts['full'])
        authority[tag]=bind(gate)
        layouts[tag]=[read(home/f'worker-{k:03}'/(arm+'.device.json')) for k in range(16)]
        if len({s['uuid'] for s in layouts[tag]})!=16 or {s['device'] for s in layouts[tag]}!={'PPU-ZW810E'}:
            raise ValueError('Formal closed-loop did not use sixteen matching physical devices')
    if ([s['uuid'] for s in layouts['original_B']]!=[s['uuid'] for s in layouts['independent_B']]
            or len({s['torch'] for sequence in layouts.values() for s in sequence})!=1):
        raise ValueError('Repeated B used different real hardware assignments or framework build')
    bundles={}
    for label,tokens in cohorts.items():
        means={key:{metric:float(np.mean([d[t]['metrics'][metric] for t in tokens])) for metric in ('hdscore','rc','pdms')}
                 for key,d in results.items()}
        contrasts={f'{a} minus {b}':paired(results,a,b,tokens) for a,b in (('original_B','hard'),('independent_B','hard'),('independent_B','original_B'))}
        bundles[label]={'n':len(tokens),'means':means,'paired':contrasts,'B_HD_average_of_two_full_executions':
                       (means['original_B']['hdscore']+means['independent_B']['hdscore'])/2}
    unchanged(ROOT/'closed-loop-paired.json',{'analysis':bundles,'frozen':bind(LOCK),'three_native_runs':authority,
              'layouts':layouts,'once_only':True,'sensitivity':'Same held scenario/initial capture; hard control uses separate matched node; B repeat same ranked cards.'})
    print(bundles['full'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','export','v1','v2','smoke','full','repeat','pair-nav','pair'))
    phase=cli.parse_args().phase
    if phase in ('v1','v2'):score(phase)
    elif phase in ('smoke','full','repeat'):launch(phase)
    else:{'prepare':prepare,'export':export,'pair-nav':compare_nav,'pair':comparison}[phase]()
