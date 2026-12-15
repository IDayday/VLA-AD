"""Replace an unclaimed 8-card grid with a whole-node allocation and remap its dependants."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from features_pack import sha


TASK=Path(__file__).resolve().parents[1]
POOL=Path('/mnt/workspace/compute-pool/pools/main')
OLD='c4-1202-qwen-native-confirm'
STORE=TASK/'records/native-grid16-queue-transition'
EXTRA=('src/qwen_native_train16.py','config/qwen-native-tiles-extra-seeds.json','research/qwen_native_extra_seeds.md',
       'src/continuous_grid.py')


def main():
    live = {}
    for p in (POOL/'tasks').glob('c4-1202-*.json'):
        j=json.loads(p.read_bytes());live[j['id']]=j
    if OLD not in live or live[OLD]['resources']['gpus']!=8:
        raise ValueError('The original native two-seed job must be unclaimed and registered')
    if (POOL/'results/c4-1202-qwen-native-training-corpus.json').exists():
        raise ValueError('Recheck source eligibility before switching a live training grid')
    names={OLD}
    while True:
        expansion={k for k,s in live.items() if names.intersection(s['after'])}
        if expansion<=names:
            break
        names|=expansion
    if any((POOL/'claims'/n).exists() or (POOL/'results'/f'{n}.json').exists() for n in names):
        raise ValueError('A source dependency was already claimed')
    rename={n:n+'-16n' for n in names}
    submitted={}
    while len(submitted)<len(names):
        candidates=[n for n in sorted(names-set(submitted)) if names.intersection(live[n]['after'])<=set(submitted)]
        if not candidates:
            raise ValueError('Native training DAG contains a cycle')
        for n in candidates:
            s=live[n];prior=s['resources'];res=dict(prior)
            if (s['group']!='c4-vla1202' or s.get('labels') or s.get('requires_status') or
                    s['required_paths']!=['/dev/shm/icml-candidate4-1202-action-head'] or
                    s['argv'][3]!='run' or s.get('exclusive') or not s.get('allow_idle_fill',True)):
                raise ValueError('Predecessor has different service semantics')
            cmd=s['argv'][4:]
            code=[str(Path(p.replace('{workspace}','/mnt/workspace')).relative_to(TASK)) for p in s['code_files']]
            if n==OLD:
                res.update(gpus=16,cpus=112,memory_gb=910)
                cmd=['{python}','-u','-B','src/qwen_native_train16.py','launch']
                code.extend(EXTRA)
            deps=[rename.get(d,d) for d in s['after']]
            flags=[v for d in deps for v in ('--after',d)]
            sources=[v for f in dict.fromkeys(code) for v in ('--code',f)]
            name=rename[n]
            if not (POOL/'tasks'/f'{name}.json').is_file():
                subprocess.run([sys.executable,'-B',str(TASK/'src/submit.py'),name,'--gpus',str(res['gpus']),
                    '--cpus',str(res['cpus']),'--mem',str(int(res['memory_gb'])),'--priority',str(s['priority']),
                    *flags,*sources,'--',*cmd],cwd=TASK,check=True)
            replacement=json.loads((POOL/'tasks'/f'{name}.json').read_bytes())
            if replacement['after']!=deps or replacement['argv'][4:]!=cmd or replacement['resources']!=res:
                raise ValueError(f'Replacement changed a registered command or resource for {n}')
            submitted[n]=name
    STORE.mkdir(exist_ok=True)
    for n in reversed(list(submitted)):
        f=POOL/'tasks'/f'{n}.json'; source=TASK/'records/tasks'/f.name
        if (POOL/'claims'/n).exists() or sha(f)!=sha(source) or (STORE/f.name).exists():
            raise ValueError('An active or changed task cannot be archived')
        os.rename(f,STORE/f.name)
        if sha(STORE/f.name)!=sha(source):
            raise ValueError('The unclaimed archived task changed')
    (STORE/'receipt.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),
        'original_unclaimed_sha256':{n:sha(STORE/(n+'.json')) for n in names},'replacements':submitted,
        'original_eight_scientific_outputs_retained':True},indent=2)+'\n')
    name='c4-1202-qwen-native-two-extra-tune'
    code=[a for f in (*EXTRA,'src/score_grid.py') for a in ('--code',f)]
    cmd=['bash','-eu','-c','"$1" -B src/qwen_native_train16.py audit-extra && "$1" -B src/score_grid.py --grid config/qwen-native-tiles-extra-seeds.json --runs runtime/qwen_native_tiles_extra_seeds --output results/qwen-native-tune-extra-seeds --workers 30 && exec "$1" -B src/qwen_native_train16.py audit-extra-score','audit','{python}']
    subprocess.run([sys.executable,'-B',str(TASK/'src/submit.py'),name,'--gpus','0','--cpus','66','--mem','260',
                    '--priority','2','--after',rename[OLD],*code,'--',*cmd],cwd=TASK,check=True)


if __name__=='__main__':
    main()
