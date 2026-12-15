"""Three CPU-only documentation steps; no experiment or existing writer changed."""
from pathlib import Path
import datetime
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
POOL = '/mnt/workspace/compute-pool/bin/pool'


def main():
    names = ['assemble_clear_figures_v1.py', 'build_reports_v7.py',
             'final_report_acceptance_v7.py', 'report_evidence_sections_v5.py',
             'report_base_sections_clear_v1.py', 'raw_cost_sections_v2.py']
    paths = [ROOT / 'code' / name for name in names]
    tasks = []
    for ident, script, parent, args in [
        ('b16_final_clear_figures_assemble_v7', 'assemble_clear_figures_v1.py',
         'b16_final_fact_conclusions_accept_v6', []),
        ('b16_final_clear_reports_build_v7', 'build_reports_v7.py',
         'b16_final_clear_figures_assemble_v7', ['--strict']),
        ('b16_final_clear_reports_accept_v7', 'final_report_acceptance_v7.py',
         'b16_final_clear_reports_build_v7', []),
    ]:
        cmd = [POOL, 'submit', '--id', ident, '--group', 'b16_final_clear_frontend_v7',
               '--gpus', '0', '--cpus', '8', '--mem-gb', '48', '--priority', '88',
               '--after', parent]
        for path in paths:
            compile(path.read_text(), str(path), 'exec')
            cmd += ['--code', str(path)]
        cmd += ['--', '{python}', '-u', '-B', str(ROOT / 'code' / script)] + args
        task = json.loads(subprocess.check_output(cmd, text=True))
        with (ROOT / 'resources/tasks' / (ident + '.json')).open('x') as handle:
            json.dump(task, handle, indent=2)
            handle.write('\n')
        tasks.append(task)
    with (ROOT / 'resources/FINAL_CLEAR_FRONTEND_REPORT_GRAPH_V7.json').open('x') as handle:
        json.dump(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       tasks=tasks, final_authority='resources/FINAL_REPORT_ACCEPTANCE_V7.json',
                       ordinary_models_unchanged=22, no_new_GPU_experiment=True,
                       purpose='Use shared frontend axes and legible labels; reuse other three reviewed figures.'),
                  handle, indent=2)
        handle.write('\n')
    print('FINAL_CLEAR_FRONTEND_REPORTS_SUBMITTED', len(tasks), flush=True)


if __name__ == '__main__':
    main()
