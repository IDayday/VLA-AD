"""Run and validate one historical S0 experimental PPU closed-loop scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic


def sha(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1024*1024),b''):
            h.update(buf)
        return h.hexdigest()


def atomic(path,data):
    tmp=path.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    tmp.replace(path)


def edited_metrics(out,actors):
    result={}
    vis=out/'inserted_actor_visibility.json'
    visible=json.loads(vis.read_bytes())['actors'] if vis.is_file() else {}
    trace=out/'inserted_actor_trace.jsonl'
    if actors and trace.is_file():
        import math
        states=[json.loads(line)['actors'] for line in trace.read_text().splitlines()]
        for key,kind in actors.items():
            xy=[r[key]['position'][:2] for r in states]
            dist=max(math.dist(xy[0],p) for p in xy)
            if kind=='static' and dist>.05:
                raise ValueError(f'Unexpected motion of static actor {key}')
            result[key]={'driver':kind,'max_displacement_m':dist}
    return result,visible


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('token')
    p.add_argument('out',type=Path)
    p.add_argument('--policy',choices=('il-base','callback'),default='il-base')
    p.add_argument('--timeout-s',type=int,default=3600)
    a=p.parse_args()
    if not re.fullmatch('[0-9a-f]{16}',a.token):
        p.error('Use one historic NavSafe 16-hex scene ID')
    engine=Path(os.environ['NAVSAFE_TEAM_ENGINE']).resolve()
    out=a.out.resolve()
    if not out.is_relative_to(engine.parent/'runs') or out==engine.parent/'runs':
        p.error('Output must stay inside the private NavSafe runs directory')
    from navsafe.benchmark.editing.autoselect import resolve_recipe
    from ppu_recipe_adapter import load_ppu_recipe
    scene=Path('/mnt/data_and_weight/Public_Space/NavSafe/full_test')/a.token
    recipe_dir=engine/'NavSafe-infty/navsafe/benchmark/recipes/benchmark'
    recipe=resolve_recipe(scene/'arrow',recipe_dir=recipe_dir)
    actors={}
    if recipe.edited:
        _,edits=load_ppu_recipe(recipe.path)
        actors={'navsafe_'+x['name']:x['policy']['kind'] for x in edits[0]['actors'] if x.get('op','insert')!='remove'}
    out.mkdir(parents=True,exist_ok=False)
    trace=out/'policy_inputs.jsonl'
    cache=Path(os.environ['NAVSAFE_WORKER_RUNTIME'])
    env=dict(os.environ,NAVSAFE_EVAL_SEED='0',PY123D_RECENTER='1',NAVSAFE_PPU_SCENE=a.token,
             NAVSAFE_PPU_DISABLE_RECIPE_SHA='1',NAVSAFE_PPU_DIAGNOSTIC_DIR=str(out),
             NAVSAFE_PPU_FULL_SWEEP='1',C4_NAVSAFE_TRACE=str(trace),
             C4_NAVSAFE_CACHE=str(cache))
    for key in ('NAVSAFE_PPU_EDITED_SCENE','NAVSAFE_PPU_MINED_MANIFEST_MISMATCH'):
        env.pop(key,None)
    if recipe.edited:
        env['NAVSAFE_PPU_EDITED_SCENE']='1'
    executable=Path(__file__).with_name('navsafe_team_eval.py')
    argv=[sys.executable,'-u','-B',str(executable),'--py123d-data-root',str(scene/'arrow'),
          '--render-backend','ppu_experimental','--model-type',
          'candidate4_team_policy',
          '--checkpoint',a.policy,'--traffic-mode','semi_reactive','--controller','lqr','--execution-mode','controller',
          '--ego-replay-frames','8','--replan-rate','5','--sim-dt','0.1','--eval-seed','0',
          '--eval-frames','1200','--route-time-limit-s','120','--terminate-on-collision','--camera-resolution-scale','1.0',
          '--recipe-dir',str(recipe_dir),'--output-dir',str(out),'--log-level','INFO']
    start=monotonic()
    status={'state':'RUNNING','token':a.token,'policy':a.policy,'output':str(out),'edited':recipe.edited,'actors':actors,
            'renderer':'experimental_PPU_not_NRE','official_scoring_code':'team NavSafe fork','seed':0,
            'scene_manifest_sha256':sha(scene/'manifest.json'),'recipe':str(recipe.path) if recipe.path else None,
            'recipe_sha256':sha(recipe.path) if recipe.path else None,
            'cache':str(cache),'argv':argv}
    atomic(out/'attempt_status.json',status)
    with (out/'run.log').open('x') as f:
        try:
            completed=subprocess.run(argv,env=env,cwd=engine,stdout=f,stderr=subprocess.STDOUT,timeout=a.timeout_s)
            code=completed.returncode
        except subprocess.TimeoutExpired:
            code=124
    status.update(exit_code=code,elapsed_s=monotonic()-start,state='FAILED_OR_UNVALIDATED')
    try:
        m=json.loads((out/'navsafe_metrics.json').read_bytes())
        plans=json.loads((out/'plan_records.json').read_bytes())
        motions,vis=edited_metrics(out,actors)
        if code==0 and m.get('status')=='scored' and m['termination']['reason'] not in ('infra_failure','trace_exhausted') and any(not z.get('is_warmup',False) for z in plans.get('predictions',[])):
            if not trace.is_file() or not trace.stat().st_size:
                raise ValueError('Project hook produced no matched-input trace')
            status.update(state='PASS_SCORED_EXPERIMENTAL_PPU',termination=m['termination']['reason'],
                score=m['metrics']['driving_score'],success=m['metrics']['success'],frames=m['frames']['total'],
                visibility=vis,visibility_unverified=sorted(set(actors)-set(vis)),motions=motions,
                plans_sha256=sha(out/'plan_records.json'),scoring_sha256=sha(out/'navsafe_metrics.json'))
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        status['validation_error']=str(exc)
    if status['state']=='FAILED_OR_UNVALIDATED':
        from classify_event_outcome import classify
        status=classify(status)
    atomic(out/'attempt_status.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)
    raise SystemExit(0 if status['state'] in ('PASS_SCORED_EXPERIMENTAL_PPU','UNSCORABLE_EVENT_NOT_MET') else 1)


if __name__=='__main__':
    main()
