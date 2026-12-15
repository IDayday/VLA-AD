"""Evaluate the TRAIN-only action library experiment's declared continuous policies."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

root=Path('runtime/clean_actor_raw_grid');out=Path('results/clean-actor-tune')

def main():
    plan=json.loads(Path('config/clean-actor-grid16.json').read_text());arms=[(a,s) for a in plan['arms'] for s in plan['seeds']]+[(v['arm'],v['seed']) for v in plan['extra_trials']];base=min(plan['seeds']);flags=[]
    for arm,seed in arms:
        proof=json.loads((root/f'{arm}-{seed}'/'complete.json').read_text());p=proof['tune_predictions']['path'];flags.extend(['--predictions',f'{arm}-s{seed-base+1}={p}'])
    out.mkdir(parents=True,exist_ok=True)
    def score(proto):
        with (out/f'{proto}.log').open('w') as log:subprocess.run(['bash','src/score_policies.sh','--protocol',proto,'--split','TUNE',*flags,'--panel','manifests/score-clean-4096-512/TUNE.npz','--workers','20','--output',str(out/proto)],stdout=log,stderr=subprocess.STDOUT,check=True)
        return proto,json.loads((out/proto/'complete.json').read_text())['models']
    with ThreadPoolExecutor(2) as ex:values=dict(ex.map(score,['v1','v2']))
    (out/'summary.json').write_text(json.dumps(values,indent=2)+'\n')

if __name__=='__main__':main()
