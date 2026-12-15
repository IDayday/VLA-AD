"""Verify distinct same-card actual delivery-B episodes against original native rolls."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
from time import monotonic

import bc_final_navsafe as delivery
from gtrs_teacher_source import digest, read, utc, verify, write
from throughput_navsafe import rows, usage

HOME=delivery.HOME
SOURCE=HOME/'paired-gate-v1'
WITNESS=HOME/'dsw-b-two-lane-native-v1'
CONFIG=WITNESS/'frozen-selection.json'
RESULT=WITNESS/'accepted.json'
LEGACY=HOME.parent/'two-lane-physical-reuse-v2/accepted.json'


def prepare():
    WITNESS.mkdir(exist_ok=True,parents=True)
    if CONFIG.is_file():
        return
    old=read(LEGACY)
    if (old['full_scenes']!=32 or not old['same_outputs'] or len(old['devices'])!=16
            or old['status']!='NAVSAFE_PHYSICAL_TWO_LANES_EQUIVALENT_FASTER' or old['speedup']<=1):
        raise ValueError('Missing genuine 16-card, two-lane simulator proof')
    frozen=read(HOME/'freeze.json')
    by_case={r['token']:r for r in frozen['rows']}
    physical=read(SOURCE/'accepted.json')
    if (physical['freeze_sha256']!=digest(HOME/'freeze.json') or set(physical['scenes'])!=set(frozen['gate_tokens'])
            or physical['arms']!=[delivery.NAME]):
        raise ValueError('Use the original score-blind registered delivery B 16 only')
    groups={False:[],True:[]}
    for name in physical['scenes']:
        path=SOURCE/'episodes'/name/delivery.NAME/'accepted.json'
        x=read(path)
        if x['state']!='SCORED':
            continue
        run=Path(x['run'])
        verify(run/'navsafe_metrics.json',x['metric_sha256'])
        groups[bool(by_case[name]['edited'])].append((x['elapsed_s'],name,path,run))
    witnesses=[]
    for edited in (False,True):
        seconds,token,path,run=min(groups[edited])
        witnesses.append({'scene':token,'is_edited':edited,'prior_serial_seconds':seconds,'single_done':str(path),
                          'single_done_sha256':digest(path),
                          'reference_files':{key:digest(run/key) for key in (
                              'policy.jsonl','plan_records.json','vehicle_states.npy','trajectory.npy','ppu_first_frame.png','navsafe_metrics.json')}})
    write(CONFIG,{'selection_rule':'Shortest recorded serial wall time among edited and among unedited fixed gate episodes; native scores not used for selection',
                  'candidates':witnesses,'science':digest(HOME/'freeze.json'),'actor':digest(delivery.LOCK),
                  'old_16_dual':digest(LEGACY)})


def compare(left,right):
    delivery.renderer.actions(left,False)
    delivery.renderer.actions(right,False)
    info={}
    for label,path in zip(('serial','dual'),(left,right),strict=True):
        session=read(path/'navsafe_metrics.json')
        if Path(session.pop('source')).resolve()!=path.resolve():
            raise ValueError('Native score belongs to a different physical episode')
        decisions=rows(path/'policy.jsonl')
        for item in decisions:
            item.pop('elapsed_s')
        cameras=[item for item in decisions if 'capture_sha256' in item['observation']]
        if [item['frame'] for item in cameras]!=[0,5,8] or any(len(item['observation']['capture_sha256'])!=22 for item in cameras):
            raise ValueError('The shared source has invalid f0/f5/f8 actual camera proofs')
        info[label]={'native':session,'decisions':decisions,'executed_and_planned':read(path/'plan_records.json'),
                     'native_trajectory':digest(path/'trajectory.npy'),
                     'native_vehicle_states':digest(path/'vehicle_states.npy'),
                     'first_rendered_image':digest(path/'ppu_first_frame.png')}
    a,b=info.values()
    checks={k:a[k]==b[k] for k in a}
    checks['available_camera_checks_at_0_5_8']=([item['observation'] for item in a['decisions'][:3]]==
                                               [item['observation'] for item in b['decisions'][:3]])
    return checks,a['native']['frames']['total'],a['native']['metrics']['driving_score']


def dsw():
    prepare()
    spec=read(CONFIG)
    verify(HOME/'freeze.json',spec['science'])
    verify(delivery.LOCK,spec['actor'])
    memory,total=usage()
    if memory>2048 or total<48000:
        raise ValueError('The physical check requires the coordinated empty DSW accelerator')
    root=WITNESS/'dual'
    root.mkdir()
    started=monotonic()
    processes=[]
    memory_peak=memory
    try:
        for lane,witness in enumerate(spec['candidates']):
            key=witness['scene']
            out=root/key
            out.mkdir()
            settings=dict(os.environ,CUDA_VISIBLE_DEVICES='0',NAVSAFE_PPU_SCENE=key,
                          EDGE_NAVSAFE_ENGINEERING='0',EDGE_NAVSAFE_CACHE=str(root/'cache'/f'lane-{lane}'))
            with (out/'run.log').open('x') as fd:
                p=subprocess.Popen([delivery.SCRIPT,key,out,delivery.NAME,'--frames','1200'],env=settings,
                                   stdout=fd,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append(p)
        from time import sleep
        while True:
            usage_mb,max_mb=usage()
            memory_peak=max(memory_peak,usage_mb)
            state=[p.poll() for p in processes]
            if any(x not in (0,None) for x in state):
                raise RuntimeError('One dual physical B lane failed; see the actual simulator output')
            if all(x==0 for x in state):
                break
            if max_mb-memory_peak<5000 or monotonic()-started>840:
                raise RuntimeError('Bounded diagnostic time or memory reserve reached')
            sleep(2)
    finally:
        for p in processes:
            if p.poll() is None:
                import signal
                os.killpg(p.pid,signal.SIGTERM)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
    certify(duration=monotonic()-started,memory_peak=memory_peak)


def certify(duration=None,memory_peak=None):
    spec=read(CONFIG)
    verify(HOME/'freeze.json',spec['science'])
    verify(delivery.LOCK,spec['actor'])
    root=WITNESS/'dual'
    proof={}
    bounds=[]
    for row in spec['candidates']:
        key=row['scene']
        done=Path(row['single_done'])
        verify(done,row['single_done_sha256'])
        serial=Path(read(done)['run'])
        for name,sha in row['reference_files'].items():
            verify(serial/name,sha)
        con=root/key
        checks,count,ds=compare(serial,con)
        meta=read(con/'run_meta.json')
        ended=(con/'navsafe_metrics.json').stat().st_mtime
        if abs(datetime.fromisoformat(meta['timestamp_utc']).timestamp()-ended)>10 or meta['cuda_visible_devices']!='0':
            raise ValueError('The recovered outputs lack matching native wall timestamps or the same card')
        began=ended-meta['extra']['results']['elapsed_time']
        bounds.append((began,ended))
        proof[key]={'all_equal':all(checks.values()),'checks':checks,'frames':count,'native_ds':ds,
                    'serial_seconds_B_DLC':row['prior_serial_seconds'],'dual_output':str(con)}
    if not all(k['all_equal'] for k in proof.values()):
        raise ValueError(f'Delivery B releases differ with two independent physical processes: {proof}')
    wall=duration if duration is not None else max(e for _,e in bounds)-CONFIG.stat().st_mtime
    overlap=min(e for _,e in bounds)-max(b for b,_ in bounds)
    if wall<=0 or overlap<=0:
        raise ValueError('Physical same-card concurrency could not be verified from retained episode clocks')
    ratios=sum(x['serial_seconds_B_DLC'] for x in proof.values())/wall
    write(RESULT,{'current_exact_B':spec['actor'],'official_spec':spec['science'],'existing_16_DLC':spec['old_16_dual'],
                  'time_utc':utc(),'physics_comparisons':proof,'measured_dsw_dual_seconds':wall,
                  'peak_hbm_mib':memory_peak,'two_B_serial_DLC_over_one_DSW_dual_wall':ratios,
                  'camera_scope':'B original logs captured pixel fingerprints only at f0/f5/f8; full policy and LQR trajectories are compared throughout.',
                  'timestamp_basis':'launcher wall' if duration is not None else 'prelaunch gate identity file commit to latest native metric file; overlap reconstructed from native core elapsed clocks',
                  'same_card_observed_overlap_s':overlap,
                  'speedup_note':'Cross-host fixed short-scene ratio is descriptive. Prior 32 same authorized physical 16-card environment estimates fleet throughput.'})
    print(proof,len(proof),wall,memory_peak,flush=True)



if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('dsw','prepare','certify'))
    {'dsw':dsw,'prepare':prepare,'certify':certify}[cli.parse_args().stage]()
