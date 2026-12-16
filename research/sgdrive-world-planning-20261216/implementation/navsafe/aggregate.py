"""Read-only shard audit. No evaluator jobs. Emit progress separately from results."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
RUNTIME=ROOT.parent.parent/'navsafe_runtime'
TOOLS=ROOT.parent.parent/'navsafe_official/navsafe/tools'
FULL=RUNTIME/'dataset/full_test'
OLD=RUNTIME/'runs/sgdrive_rl_20261128/navsafe/aggregate'

def official(name):
    spec=importlib.util.spec_from_file_location(name,TOOLS/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

validate=official('output_validation').validate_episode
report=official('report')

def read(p):
    return json.loads(p.read_text())

def check(ok,msg):
    if not ok:raise ValueError(msg)

RECIPES=read(ROOT/'checks/recipes.json')['evidence']
def audit(token,d,stage):
    verdict=validate(d)
    check(verdict['passed'],str(verdict['errors']))
    m=read(d/'navsafe_metrics.json')
    check(m['metric_family']=='navsafe' and m['scenario']['token']==token,'metrics family/token')
    frames=m['frames']
    n=frames['total']
    # The scorer can truncate at an earlier offline event, e.g. illegal turn.
    check(frames['warmup_excluded']==8 and frames['t_max_s']==120 and 8<n<=1208,'window')
    if frames['scored']<n-8:
        check(frames['scored']==m['termination']['frame']+1-8,'post-hoc termination')
    p=read(d/'plan_records.json')
    check((p['sim_dt'],p['replan_rate'],p['handoff_frame'])==(.1,5,8),'timing')
    check(p['perturbation'] is None and not any(p['perturbation_requested'].values()),'perturbation')
    check(p['model']==('SGDriveAdapter' if stage=='legacy' else 'SGDriveLive'),'wrong adapter')
    check([x['frame'] for x in p['executed']]==list(range(n)),'missing executed frames')
    steps=[0,5,*range(8,n,5)]
    check([x['frame'] for x in p['predictions']]==steps,'unexpected model call schedule')
    for row in p['predictions']:
        check(row['is_warmup']==(row['frame']<8),'handoff mismatch')
        traj=row['selected_ego']
        check(len(traj)==8 and all(len(point)==2 and all(map(math.isfinite,point)) for point in traj),'invalid plan')
    if stage!='legacy':
        log=(d.parents[1]/'logs'/(token+'.log')).read_text(errors='replace')
        inserted=read(FULL/token/'manifest.json')['scenario_meta']['has_inserted_actors']
        check(inserted==m['scenario']['has_inserted_actors'],'manifest insert/metric mismatch')
        choice=RECIPES[token]
        check(inserted==choice['claim'] and 'token='+token+' '+choice['marker'] in log,'official recipe mismatch')
        traffic='navsafe' if choice['applied'] else 'semi_reactive'
        for marker in ['[navsafe-eval] eval_seed=0 ',stage+' <All keys matched successfully>',
                       f'obs_kind=sensor, traffic_mode={traffic},',f'recipe auto-select: token={token} ','mode=controller']:
            check(marker in log,'log missing '+marker)
        expected=[f'[sgdrive_live] frame={i} history={([0]*3+steps[:j+1])[-4:]} padded={max(0,3-j)}' for j,i in enumerate(steps)]
        observed=[s for s in log.splitlines() if s.startswith('[sgdrive_live] frame=')]
        check(expected==observed,'missing observation history')
    return dict(token=token,status='scored',**m['metrics'],termination=m['termination']['reason'],
                frames_scored=frames['scored'],replans=len(steps)-2,
                manifest_inserted=m['scenario']['has_inserted_actors'],inserted=RECIPES[token]['applied'],source=str(d))

def manifests():
    ts=sorted(m.parent.name for m in FULL.glob('*/manifest.json'))
    check(len(set(ts))==len(ts)==280,'invalid full benchmark inventory')
    return ts

def collect(stage,nshards):
    tokens=manifests()
    missing_lanes=[]
    paths={}
    for i in range(nshards):
        lane=ROOT/'runs'/stage/f'shard_{i}_of_{nshards}'
        expected=tokens[i::nshards]
        if not (lane/'tokens.txt').exists():
            missing_lanes.append(i)
            continue
        check((lane/'tokens.txt').read_text().splitlines()==expected,'unexpected lane assignment '+str(lane))
        scenes=lane/'results/scenarios'
        unexpected=[d.parent.name for d in scenes.glob('*/navsafe_metrics.json') if d.parent.name not in expected]
        check(not unexpected,'foreign cells '+str(unexpected))
        paths.update({t:scenes/t for t in expected})
    def handle(t):
        if t not in paths or not (paths[t]/'navsafe_metrics.json').exists():return t,None,None
        try:return t,audit(t,paths[t],stage),None
        except (ValueError,TypeError,KeyError,OSError,IndexError) as e:return t,None,str(e)
    with ThreadPoolExecutor(max_workers=6) as pool:
        records=list(pool.map(handle,tokens))
    valid={t:r for t,r,_ in records if r is not None}
    invalid={t:e for t,_,e in records if e is not None}
    missing=[t for t,r,e in records if r is None and e is None]
    agg=report._aggregate(valid)
    return dict(timestamp=datetime.now(timezone.utc).isoformat(),stage=stage,shards=nshards,
                state='complete' if len(valid)==len(tokens) else 'incomplete',expected=len(tokens),
                validated_scored=len(valid),missing_lanes=missing_lanes,missing_tokens=missing,
                invalid=invalid,aggregate=agg,success_count=sum(c['success'] for c in valid.values()),
                comfort_cells=sum(c['comfort'] is not None for c in valid.values()),
                student_replans=sum(c['replans'] for c in valid.values()),
                scored_sim_seconds=sum(c['frames_scored'] for c in valid.values())/10,
                per_shard=[sum(t in valid for t in tokens[i::nshards]) for i in range(nshards)],cells=valid)

def write_atomic(path,d):
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        json.dump(d,f,indent=2,allow_nan=False)
        f.write('\n')
    os.replace(f.name,path)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['il','rl'])
    parser.add_argument('--shards',type=int,default=8)
    parser.add_argument('--final',action='store_true',help='Require all 280 cells and generate official report')
    args=parser.parse_args()
    check(1<=args.shards<=280,'invalid shard count')
    d=collect(args.stage,args.shards)
    dest=ROOT/'aggregate'/f'{args.stage}_{args.shards}'
    dest.mkdir(parents=True,exist_ok=True)
    write_atomic(dest/'progress.json',d)
    print(json.dumps({k:v for k,v in d.items() if k not in ['cells','missing_tokens']},indent=2))
    if args.final:
        check(d['state']=='complete','Cannot report unfinished run')
        folder=dest/'scenarios'
        folder.mkdir(exist_ok=True)
        for t,cell in d['cells'].items():
            link=folder/t
            target=Path(cell['source'])
            if not link.exists():link.symlink_to(target,target_is_directory=True)
            check(link.is_symlink() and link.resolve()==target.resolve(),'conflicting cell '+t)
        check(set(p.name for p in folder.iterdir())==set(d['cells']),'unexpected result directories')
        with (dest/'official.log').open('w') as f:
            subprocess.run([sys.executable,'-B',str(TOOLS/'report.py'),'--run',str(dest)],stdout=f,check=True)
        check(read(dest/'report.json')['aggregate']==d['aggregate'],'official report mismatch')
        print(dest/'report.json')
    return int(bool(d['invalid']))

if __name__=='__main__':sys.exit(main())
