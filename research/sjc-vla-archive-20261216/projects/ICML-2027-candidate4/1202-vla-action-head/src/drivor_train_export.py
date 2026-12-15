"""Measure PPU concurrency, then export only a public teacher that passed its TRAIN value test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

from public_planner_teacher_export import load_native, one
from public_planner_teacher_value import MODELS, PANEL, setup
from score_pack import digest
from train_direct import dump

ROOT=Path('runtime/public_planner_teacher'); GATE=ROOT/'production-throughput-v1'
AUDIT=Path('records/public-planner-teacher-audit.json')
VALUE=ROOT/'value/formal-scores/complete.json'; PAIRED=ROOT/'value/formal-plans'


def read(p):return json.loads(p.read_text())


def qualified(version):
    result=read(VALUE)
    entry=result['protocols'][version];teacher='teacher_'+version;stat=entry['arms'][teacher]
    if (entry['matched_teacher']!=teacher or not entry['passed'] or stat['paired_delta_s2_points']<1.
            or stat['recording_bootstrap95_points'][0]<=0 or read(PANEL)['size']!=512):
        raise ValueError(f'This teacher did not pass the 512-scene per-version qualification: {version}')


def gate_rows():
    rows=sorted(read(PANEL)['sample'],key=lambda x:(x['raw_path'],x['frame_index'],x['token']))
    return rows


def worker(args):
    torch=setup();torch.backends.cuda.matmul.allow_tf32=False
    if torch.cuda.device_count()!=1:raise ValueError('Each measured process must have exactly one PPU')
    rows=gate_rows()[args.rank::args.world]
    start=monotonic();model=load_native(args.version,'cuda',start);times=[];plans=[]
    for row in rows:
        tick=monotonic();plans.append(one(row,model,'cuda'));torch.cuda.synchronize();times.append(monotonic()-tick)
    out=GATE/f'p{args.world//16}';out.mkdir(parents=True,exist_ok=True)
    np.savez(out/f'rank-{args.rank:02}.npz',tokens=np.asarray([r['token'] for r in rows]),plans=np.stack(plans),seconds=np.asarray(times),
             peak_gib=np.asarray(torch.cuda.max_memory_reserved()/2**30))


def launch_lanes(devices,processes,args_for,logs):
    logs.mkdir(parents=True,exist_ok=True)
    def launch(rank):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':devices[rank%16],'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
        with (logs/f'lane-{rank:02}.log').open('a') as stream:
            subprocess.run([sys.executable,'-u','-B',*args_for(rank,16*processes)],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(16*processes) as executor:list(executor.map(launch,range(16*processes)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('worker','measure','export','finalize'))
    p.add_argument('--version',choices=('v1','v2'),required=True);p.add_argument('--rank',type=int);p.add_argument('--world',type=int)
    args=p.parse_args(); qualified(args.version)
    if args.stage=='worker':worker(args);return
    target=ROOT/('TRAIN-'+args.version)
    if args.stage=='finalize':
        subprocess.run([sys.executable,'-B','src/public_planner_teacher_export.py','finalize','--version',args.version,
                        '--audit',str(AUDIT),'--out',str(target)],check=True);return
    devices=os.getenv('CUDA_VISIBLE_DEVICES',','.join(map(str,range(16)))).split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Expected a complete 16-device allocation')
    receipt=GATE/'acceptance.json'
    if args.stage=='measure':
        original=PAIRED/'candidates.npz';proof=read(PAIRED/'complete.json')
        if digest(original)!=proof['plans_sha256'] or digest(PANEL)!=proof['panel_sha256']:raise ValueError('Unbound 512-scene teacher reference')
        with np.load(original,allow_pickle=False) as z:
            names=z['candidate_ids'];idx=MODELS.index('teacher_'+args.version)
            if not np.all(names[:,idx]=='teacher_'+args.version):raise ValueError('Different teacher reference column')
            ref=dict(zip(z['tokens'].tolist(),z['poses'][:,idx],strict=True))
        measurements={}
        for processes in (1,2,4):
            start=monotonic();out=GATE/f'p{processes}'
            launch_lanes(devices,processes,lambda r,n:[__file__,'worker','--version',args.version,'--world',str(n),'--rank',str(r)],out/'logs')
            elapsed=monotonic()-start;seen=set();rates=[];peak=[]
            for rank in range(16*processes):
                with np.load(out/f'rank-{rank:02}.npz',allow_pickle=False) as z:
                    t=z['seconds'];tokens=z['tokens'].tolist()
                    if len(tokens)<4 or seen.intersection(tokens) or not np.array_equal(z['plans'],[ref[k] for k in tokens]):
                        raise ValueError(f'Unmatched original PPU path for p{processes} lane {rank}')
                    seen.update(tokens);rates.append((len(t)-1)/t[1:].sum());peak.append(float(z['peak_gib']))
            if seen!=set(ref):raise ValueError('Incomplete teacher throughput population')
            measurements[processes]={'wall_s':elapsed,'node_warm_estimated_samples_s':float(sum(rates)),'worst_worker_peak_gib':max(peak),
                                     'rows':len(seen),'workers':len(rates),'max_physical_output_difference':0.}
        fastest=max(v['node_warm_estimated_samples_s'] for v in measurements.values())
        chosen=min(i for i,m in measurements.items() if m['node_warm_estimated_samples_s']>=.95*fastest)
        dump(receipt,{'status':'compared_actual_16_ppus','version':args.version,'chosen':chosen,'all_arms':measurements,
             'value_sha256':digest(VALUE),'reference_sha256':digest(original),'export_source_sha256':digest(Path('src/public_planner_teacher_export.py'))})
        print('Measured public-teacher concurrency',chosen,measurements,flush=True)
    else:
        record=read(receipt)
        if record['value_sha256']!=digest(VALUE) or record['version']!=args.version or record['export_source_sha256']!=digest(Path('src/public_planner_teacher_export.py')):
            raise ValueError('Changed teacher or concurrency receipt')
        launch_lanes(devices,record['chosen'],lambda r,n:['src/public_planner_teacher_export.py','worker','--version',args.version,
            '--full-train','--audit',str(AUDIT),'--out',str(target),'--rank',str(r),'--world-size',str(n)],target/'logs')


if __name__=='__main__':main()
