"""Queue each registered online-policy study stage only after its signed scientific decision."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from features_pack import sha
from online_levels_eval import gate_path


ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'c4-1202-online-'
ARMS = ('joint-rank','head-rank','joint-single','head-single')
CONTRACT = ROOT/'research/online-levels-scaling.md'
SOURCES = ('src/online_levels_eval.py','src/online_levels_scores.py','src/online_levels_train.py',
           'src/online_levels_run.sh','src/online_levels_queue.py','src/qwen_final_score.py',
           'src/score_policies.py','src/lora_vlm_eval_model.py','src/lora_vlm.py',
           'records/online-levels-eval-engineering.json','research/online-levels-scaling.md')


def submit(short,after,gpu,cpu,mem,priority,cmd):
    name = PREFIX+short
    old = ROOT/'records/tasks'/f'{name}.json'
    dependencies = [PREFIX+d for d in after]
    if old.exists():
        spec = json.loads(old.read_bytes())
        if (spec['group'] != 'c4-vla1202' or spec['after'] != dependencies
                or spec['argv'][-len(cmd):] != cmd):
            raise ValueError(f'A conflicting prior pool task uses {name}')
        return short
    flags = [val for d in dependencies for val in ('--after',d)]
    code = [val for src in SOURCES for val in ('--code',src)]
    subprocess.run([sys.executable,'-B',str(ROOT/'src/submit.py'),name,'--gpus',str(gpu),'--cpus',str(cpu),
                    '--mem',str(mem),'--priority',str(priority),*flags,*code,'--',*cmd],cwd=ROOT,check=True)
    return short


def tune(seed):
    prefix = f's{seed}-'
    forecast = submit(prefix+'tune-infer',[prefix+'training-audit'],16,48,320,3,
                      ['{python}','-u','-B','src/online_levels_eval.py','launch','--seed',str(seed)])
    return [submit(prefix+'tune-'+v,[forecast],0,32,70,1,
            ['{python}','-u','-B','src/online_levels_scores.py','score','--seed',str(seed),'--protocol',v,'--workers','30'])
            for v in ('v1','v2')]


def gate(stage,after):
    decision = submit(f'gate-{stage}',after,0,4,10,1,
                      ['{python}','-B','src/online_levels_scores.py','gate','--stage',str(stage),'--include-v1'])
    submit(f'continue-{stage}',[decision],0,2,8,1,
           ['{python}','-B','src/online_levels_queue.py',f'after-{stage}'])


def proceed(stage):
    path = gate_path(stage)
    decision = json.loads(path.read_bytes())
    if (decision['status'] != 'ONLINE_LEVELS_TUNE_GATE' or decision['stage'] != stage
            or decision['contract_sha256'] != sha(CONTRACT) or decision['scenes'] != 17475
            or decision['test_values_read_by_gate'] or not isinstance(decision['gate']['passed'],bool)):
        raise ValueError('Conditional submission requires the registered full development gate')
    if not decision['gate']['passed']:
        print('Study stopped at its registered development threshold.', flush=True)
        return
    if stage == 1:
        after = ['gate-1']
        for seed in (2,3):
            arms = [submit(f'{arm}-s{seed}',['continue-1'],16,80,300,6,
                           ['bash','src/online_levels_run.sh','full',arm,str(seed)]) for arm in ARMS]
            submit(f's{seed}-training-audit',arms,0,3,12,1,
                   ['{python}','-B','src/online_levels_train.py','check-pairs','--stage','full','--seed',str(seed)])
            after.extend(tune(seed))
        gate(3,after)
    else:
        for split,versions in (('TEST',('v1','v2')),('NAVHARD',('navhard',))):
            forecast = submit(f'heldout-{split.lower()}',['continue-3'],16,48,320,3,
                              ['{python}','-u','-B','src/online_levels_eval.py','launch','--seed','1','--split',split])
            for v in versions:
                submit(f'heldout-score-{v}',[forecast],0,32,70,1,['{python}','-u','-B',
                        'src/online_levels_scores.py','score','--split',split,'--protocol',v,'--workers','30'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('initial','after-1','after-3'))
    a=p.parse_args()
    if a.stage=='initial':
        gate(1,tune(1))
    else:
        proceed(int(a.stage[-1]))
