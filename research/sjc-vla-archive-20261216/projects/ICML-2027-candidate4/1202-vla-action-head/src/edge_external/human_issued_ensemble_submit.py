"""Submit the immutable CPU-only ensemble-weight feedback comparison."""

import json
from pathlib import Path
import subprocess
import sys

import human_issued_ensemble_weights as study
from gtrs_teacher_source import read, write, verify
from offset_native_expanded_submit import EXE


BASE = 'c4-e4-human-issued-ensemble-'


def main():
    launch = Path(study.__file__).resolve()
    home = study.OUT
    engineering = read(home/'engineering.json')
    if (not engineering['exact_actual_A_B_command_bitwise'] or not engineering['exact_circular_wrap_check']
            or engineering['real_simulated_source_pairs'] < 2 or engineering['paired_states_with_any_1cm_change'] < 2):
        raise ValueError('Pending physical displacement and original A/B bitwise engineering')
    info = read(home/'frozen.json')
    exact = home/'protocol-signed.md'
    verify(study.PLAN,info['published_protocol']['sha256'])
    if not exact.is_file():
        pending = exact.with_suffix('.pending')
        pending.write_bytes(study.PLAN.read_bytes())
        pending.replace(exact)
    verify(exact,info['published_protocol']['sha256'])
    code = (launch,Path(__file__),exact,home/'frozen.json',home/'engineering.json',
            launch.with_name('human_reactive_value.py'),launch.with_name('offset_native_cache.py'),
            launch.with_name('offset_native_expanded.py'),study.PACKAGE/'run_shared.py',study.PACKAGE/'shared-models.json')
    jobs = {
        'fit':((),(home/'frozen.json',),17,132),
        'select':(('fit',),(home/'fit/complete.json',),5,36),
        'design':(('select',),(home/'choices-from-fit-only.json',),17,132),
        'confirm':(('select',),(home/'choices-from-fit-only.json',),17,132),
        'report':(('design','confirm'),(home/'design/complete.json',home/'confirm/complete.json'),5,36),
    }
    tasks = {}
    for stage,(parents,requires,cpus,mem) in jobs.items():
        name = BASE+stage
        command = [sys.executable,'-B','src/edge_cluster/submit.py',name,'--gpus','0','--cpus',str(cpus),
                   '--mem',str(mem),'--priority','5']
        for dep in parents:
            command.extend(('--after',BASE+dep))
        for checked in requires:
            command.extend(('--require-input',str(checked)))
        for input in code:
            command.extend(('--code',str(input)))
        command.extend(('--','env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                        'PYTHONDONTWRITEBYTECODE=1',EXE,'-Bu',str(launch),stage))
        receipt = json.loads(subprocess.check_output(command,text=True))
        tasks[name] = {k:receipt[k] for k in ('resources','priority','after')}
        print(name,flush=True)
    write(home/'queued.json', {'tasks':tasks,'no_target_execution_or_gpu':True,'fit_weight_choice_before_independent_source':True})


if __name__ == '__main__':
    main()
