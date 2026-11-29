"""Apply one reviewed exact-target rule uniformly to a completed CPU cohort."""
import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def one(record):
    previous = Path(record['teacher_summary'])
    output = previous.parent.parent / 'teacher_exact_fallback'
    result = {'state_root': record['state_root'], 'training_accepted': False}
    try:
        if not (output/'summary.json').exists():
            with (previous.parent.parent/'exact_teacher_fallback.log').open('x') as log:
                subprocess.run([sys.executable,str(ROOT/'tools/qualify_exact_teacher_fallback.py'),
                    '--teacher-summary',str(previous),'--output',str(output)],cwd=ROOT,
                    stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        summary = json.loads((output/'summary.json').read_text())
        assert Path(summary['prior_teacher_summary']).resolve() == previous.resolve()
        assert summary['teacher_selection_version'] == 'ordered_exact_target_v2'
        assert summary['status'] in ['passed_snapshot_teacher_components','no_teacher_passing_current_components']
        result.update(status='completed_exact_target_rule',teacher_summary=str(output/'summary.json'),
                      teacher_qualified=summary['teacher_qualified'],trials=len(summary['exact_target_trials']))
    except Exception:
        import traceback
        result.update(status='failed',traceback=traceback.format_exc())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--render-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, choices=[1,2,3,4])
    args = parser.parse_args()
    source = json.loads((args.render_root/'CPU_POOL_QUALIFICATION.json').read_text())
    assert source['status'] == 'completed_CPU_evidence' and source['test_data_used'] is False
    assert len(source['records']) <= 64
    result = {'status':'running','test_data_used':False,'GPU_hours':0,'training_accepted':False,'records':[]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(one,source['records']):
            result['records'].append(row)
            (args.render_root/'EXACT_TEACHER_POOL.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(row),flush=True)
    result['status']='completed_exact_target_rule' if all(x['status']!='failed' for x in result['records']) else 'completed_with_failures'
    (args.render_root/'EXACT_TEACHER_POOL.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
