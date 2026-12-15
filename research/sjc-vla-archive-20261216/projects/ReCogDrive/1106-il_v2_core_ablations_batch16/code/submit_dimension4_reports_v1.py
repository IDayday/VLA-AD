"""Final extended reports run after the frozen earlier report graph has finished."""
from pathlib import Path
import datetime
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
POOL = '/mnt/workspace/compute-pool/bin/pool'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    graph = read(ROOT / 'resources/LIBRARY_TASK_GRAPH_EXTENDED_V2.json')
    assert len(graph['models']) == 21
    evidence = [f"b16_NEW_{m['slug']}_independent_accept_v1" for m in graph['models']]
    codes = [ROOT / 'code' / f for f in [
        'build_reports_v5.py', 'report_evidence_sections_v3.py',
        'raw_cost_sections_v1.py', 'final_report_acceptance_v5.py', 'scientific_figures_v3.py']]
    plans = [
        ('b16_dimension4_scientific_figures_v1', evidence, 'scientific_figures_v3.py', [], []),
        ('b16_dimension4_four_formal_reports_v1',
         ['b16_dimension4_scientific_figures_v1', 'b16_lowdim_final_report_accept_v1'],
         'build_reports_v5.py', ['--strict'], []),
        ('b16_dimension4_final_report_accept_v1', ['b16_dimension4_four_formal_reports_v1'],
         'final_report_acceptance_v5.py', [],
         [(ROOT / 'resources/DIMENSION4_FIGURES_VISUAL_REVIEW_V1.json',
           'PASS_B16_D4_EXTENDED_FIGURES_ACTUAL_VISUAL_REVIEW')]),
    ]
    tasks = []
    for ident, parents, script, args, requirements in plans:
        command = [POOL, 'submit', '--id', ident, '--group', 'b16_dimension4_reports_v1',
                   '--gpus', '0', '--cpus', '16', '--mem-gb', '96', '--priority', '88']
        for parent in parents:
            command += ['--after', parent]
        for path in codes:
            command += ['--code', str(path)]
        for path, status in requirements:
            command += ['--require-status', str(path) + '=' + status]
        command += ['--', '{python}', '-u', '-B', str(ROOT / 'code' / script)] + args
        task = json.loads(subprocess.check_output(command, text=True))
        with (ROOT / 'resources/tasks' / (ident + '.json')).open('x') as handle:
            json.dump(task, handle, indent=2)
            handle.write('\n')
        tasks.append(task)
    with (ROOT / 'resources/DIMENSION4_FINAL_REPORT_GRAPH_V1.json').open('x') as handle:
        json.dump(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), tasks=tasks,
                       final_authority='resources/FINAL_REPORT_ACCEPTANCE_V5.json',
                       full_ordinary_models=22, lower_dimensions=[4],
                       prior_reports_finish_before_extended_publish=True,
                       actual_visual_review_required=True), handle, indent=2)
        handle.write('\n')
    print('EXTENDED_FINAL_REPORT_GRAPH_SUBMITTED', len(tasks), flush=True)


if __name__ == '__main__':
    main()
