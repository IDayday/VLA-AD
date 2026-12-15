"""Two CPU-only report steps, after all V5 writers and their QA finish."""
from pathlib import Path
import datetime
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
POOL = '/mnt/workspace/compute-pool/bin/pool'


def main():
    paths = [ROOT / 'code' / name for name in [
        'build_reports_v6.py', 'final_report_acceptance_v6.py',
        'report_evidence_sections_v4.py', 'report_evidence_sections_v3.py',
        'raw_cost_sections_v2.py']]
    tasks = []
    for ident, script, parents, args in [
        ('b16_final_fact_conclusions_build_v6', 'build_reports_v6.py',
         ['b16_dimension4_final_report_accept_v1'], ['--strict']),
        ('b16_final_fact_conclusions_accept_v6', 'final_report_acceptance_v6.py',
         ['b16_final_fact_conclusions_build_v6'], []),
    ]:
        cmd = [POOL, 'submit', '--id', ident, '--group', 'b16_final_fact_consolidation_v6',
               '--gpus', '0', '--cpus', '16', '--mem-gb', '96', '--priority', '88',
               '--require-status', str(ROOT / 'resources/K8_MODEL_IDENTITY_CLARIFICATION_V1.json')
               + '=PASS_K8_SAME_PHYSICAL_BANK_AND_FEEDBACK_BUT_DIFFERENT_LEARNED_A']
        for parent in parents:
            cmd += ['--after', parent]
        for path in paths:
            compile(path.read_text(), str(path), 'exec')
            cmd += ['--code', str(path)]
        cmd += ['--', '{python}', '-u', '-B', str(ROOT / 'code' / script)] + args
        task = json.loads(subprocess.check_output(cmd, text=True))
        with (ROOT / 'resources/tasks' / (ident + '.json')).open('x') as handle:
            json.dump(task, handle, indent=2)
            handle.write('\n')
        tasks.append(task)
    with (ROOT / 'resources/FINAL_FACT_CONSOLIDATION_GRAPH_V6.json').open('x') as handle:
        json.dump(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), tasks=tasks,
                       final_authority='resources/FINAL_REPORT_ACCEPTANCE_V6.json',
                       models_unchanged=22, no_new_GPU_experiment=True,
                       figures_unchanged_and_prior_actual_visual_review_reused=True,
                       reason='Correct K8 bank identity claim and make source-derived conclusions explicit.'), handle, indent=2)
        handle.write('\n')
    print('FINAL_REPORT_FACT_CONSOLIDATION_SUBMITTED', len(tasks), flush=True)


if __name__ == '__main__':
    main()
