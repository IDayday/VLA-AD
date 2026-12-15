"""Queue and reconcile the CPU-only human-reference reactive value pilot."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from gtrs_teacher_source import read, write
import human_reactive_value as src
from offset_native_expanded_submit import EXE


BASE = 'c4-e4-human-reactive-value-'
ROOT = src.OUT


def queue():
    program = Path(__file__).resolve().parent
    code = [program/k for k in ('human_reactive_value.py','human_reactive_value_fit.py','human_reactive_value_study.py',
            'offset_native_cache.py','offset_native_expanded.py','source_clearance_screen.py','gtrs_teacher_source.py')]
    smoke = ROOT/'design-execution-engineering/complete.json'
    accepted = read(smoke)
    if accepted['observations'] != 2 or any(not row['native'][0]['verified_updated_linear_rows'] for row in accepted['rows']):
        raise ValueError('Need real source acceptance of the original v2 row folded into existing head')
    code.extend((src.PLAN,src.ASSETS,src.QUALIFIED,ROOT/'input.json',smoke))
    stages = {}
    defs = []
    for role in src.ROLES:
        defs.append((role+'-labels','human_reactive_value.py',role,(),(ROOT/'input.json',),15,120))
    defs.extend((
        ('fit','human_reactive_value_fit.py','fit',('fit-labels',),(ROOT/'fit/complete.json',),5,40),
        ('design','human_reactive_value_fit.py','design',('fit','design-labels'),(ROOT/'fit-receipt.json',),15,120),
        ('confirm','human_reactive_value_fit.py','confirm',('design','confirm-labels'),(ROOT/'design-choice.json',),15,120),
        ('receipt','human_reactive_value_study.py','report',('confirm',),(ROOT/'confirm-final-actions/complete.json',),5,40),
    ))
    for label, script, args, after, required, cpu, memory in defs:
        ident = BASE+label
        command = [sys.executable,'-B','src/edge_cluster/submit.py',ident,'--gpus','0','--cpus',str(cpu),
                   '--mem',str(memory),'--priority','4']
        for dependency in after:
            command.extend(('--after',BASE+dependency))
        for path in required:
            command.extend(('--require-input',str(path)))
        for path in code:
            command.extend(('--code',str(path)))
        command.extend(('--','env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                        'PYTHONDONTWRITEBYTECODE=1',EXE,'-Bu',str(program/script),args))
        decl = json.loads(subprocess.check_output(command,text=True))
        stages[ident] = {k:decl[k] for k in ('after','priority','resources')}
        print(ident, flush=True)
    write(ROOT/'queued.json', {'tasks':stages,'source_only':True,'no_GPU_and_no_target_labels':True})


def report():
    roles = {role:ROOT/role/'complete.json' for role in src.ROLES}
    records = {role:read(path) for role,path in roles.items()}
    engineering = read(ROOT/'design-execution-engineering/complete.json')
    if (any(rec['measurement']['scene_count']!=src.ROLES[role] for role,rec in records.items())
            or any(rec['frozen_input']!=src.native.bind(ROOT/'input.json') for rec in records.values())):
        raise ValueError('The initial source cohort or weights have changed')
    design_path = ROOT/'design-final-actions/complete.json'
    confirm_path = ROOT/'confirm-final-actions/complete.json'
    choice = read(ROOT/'design-choice.json')
    intensity = f"{choice['selected_strength_only_in_design']:g}"
    confirmed = read(confirm_path)
    if (confirmed['observations']!=src.ROLES['confirm'] or any(
            side['verified_updated_linear_rows']<12 for r in confirmed['rows'][:2] for side in r['native'])):
        raise ValueError('Folded weights require exact source runtime geometry and v1 reproduction')
    native = confirmed['actual_executed_IDM']
    qualified = []
    for eps,offset in native['moved'][intensity].items():
        natural = native['clean'][intensity][eps]
        if (offset['shifted_minus_frozen']['ci95'][0]>0 and offset['shifted_minus_wrong']['ci95'][0]>0
                and natural['shifted_minus_frozen']['mean']>=-.5):
            qualified.append(eps)
    result = {'input':src.native.bind(ROOT/'input.json'),'fit':src.native.bind(ROOT/'fit-receipt.json'),
              'metrics_per_role':{role:{**records[role]['measurement'],'elapsed_s':records[role]['seconds'],
                  'actual_proposal_native_receipt':src.native.bind(path)} for role,path in roles.items()},
              'design_running_time':src.native.bind(design_path),'independent_confirmation':src.native.bind(confirm_path),
              'engineering_fold_proof':engineering['same_existing_value_layer_fold'],'native_confirm_scores':native,
              'selected_in_design_only':choice,'independent_candidate_ranking':confirmed['independent_candidate_ranking'],
              'exploratory_source_threshold_met_epsilon':qualified,'target_evaluation':False}
    write(ROOT/'study-complete.json', result)
    print(qualified, native, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('queue','report'))
    globals()[p.parse_args().step]()
