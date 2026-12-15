"""Rebalance accepted CPU receipts, stage the delta, and write local queue previews."""

import argparse
from pathlib import Path
import json
import subprocess

from geometry import save_json
from prepare_inputs import TASK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('prior', type=Path, help='verified preflight directory containing combined/')
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--nodes', type=int, default=3)
    parser.add_argument('--selection', type=Path, help='stage an already allocated selection')
    parser.add_argument('--locked-index', type=Path, default=TASK/'data/dsw-reviewed-samples/index/TRAIN.json')
    parser.add_argument('--reuse-delta',type=Path,action='append',default=[])
    parser.add_argument('--visibility-audit',type=Path,action='append',default=[])
    parser.add_argument('--repair-attempts',type=int,default=3)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    prior = args.prior.resolve()
    if json.loads((prior/'stage-verified.json').read_text())['status'] != 'PASS':
        raise ValueError('Use a verified starting cohort')

    def run(script, *values):
        print('START', script, flush=True)
        with (root/f'{script}.log').open('a') as log:
            subprocess.run(['bash','code/run.sh',script,*map(str,values)], cwd=TASK,check=True,
                           stdout=log,stderr=subprocess.STDOUT)

    combined = prior/'combined'
    selection = args.selection.resolve() if args.selection else root/'selected.json'
    def allocate(selection,audits):
        if args.selection and args.selection.with_suffix('.summary.json').exists() and json.loads(
                args.selection.with_suffix('.summary.json').read_text())['selected']==7000:
            repair=selection.parent/selection.stem
            run('extension_allocate',repair,*[v for a in audits for v in ('--audit',a.resolve())])
            import shutil
            for suffix in ('.summary.json','.json','.spacing.json'):
                shutil.copyfile(repair/('selected'+suffix),selection.with_suffix(suffix))
            return
        sources = [*sorted(TASK.glob('work/backfill-*/native')),
                   *sorted(TASK.glob('work/local-first-full-prep/round-*/native')),
                   TASK/'work/semantic-revision-pilot/native', TASK/'work/semantic-c10-r3/native',
                   TASK/'work/native-first-i3', TASK/'work/recorded-route-probe/native',
                   *sorted(TASK.glob('work/adaptive/*/native')),
                   *sorted(TASK.glob('work/adaptive/*/native-early'))]
        additional = [v for source in sources if source.is_dir() for v in ('--add',source)]
        additional.extend(v for audit in audits for v in ('--visibility-audit',audit.resolve()))
        run('allocate_cases', TASK/'work/cpu-campaign-r2/native',selection,*additional,'--rebalance',
            combined/'scenes-for-training.json','--locked-index',args.locked_index.resolve())
    audits=list(args.visibility_audit)
    for attempt in range(args.repair_attempts+1):
        if not selection.with_suffix('.summary.json').exists():
            allocate(selection,audits)
        stats = json.loads(selection.with_suffix('.summary.json').read_text())
        print('SELECTED', stats['selected'], stats['by_category'], flush=True)
        stage = root/('preflight' if not attempt else f'preflight-{attempt}')
        audit = stage/'visibility.json'
        if not (stage/'stage-verified.json').is_file() and not audit.exists():
            options = [item for p in args.reuse_delta for item in ('--reuse-delta',p.resolve())]
            try:
                run('stage_allocation', selection, stage,'--prior',combined/'camera-edits.jsonl',
                    combined/'scenes-for-training.json',*options,'--workers',args.workers)
            except subprocess.CalledProcessError:
                if not (stage/'rejected.json').exists():
                    raise
                rejected=json.loads((stage/'rejected.json').read_text())
                if any('Inadequate separately visible' not in failure['details'] for failure in rejected):
                    raise
        if not audit.exists():
            run('audit_visibility',selection,audit)
        failures=json.loads(audit.read_text())['failures']
        if not failures:
            break
        print('RETRY_VISIBILITY',len(failures),flush=True)
        audits.append(audit)
        if (stage/'new-scenes-for-training.json').is_file():
            args.reuse_delta.append(stage)
        selection=root/f'selected-{attempt+1}.json'
    else:
        raise RuntimeError('Unresolved visibility exceptions; check layout receipts')
    receipt = json.loads((stage/'stage-verified.json').read_text())
    if receipt['scenes'] != stats['selected'] or receipt['status'] != 'PASS':
        raise ValueError('The staged cohort differs from selected cases')
    staged_ids = [r['sample_id'] for r in json.loads((stage/'combined/scenes-for-training.json').read_text())]
    if staged_ids != [r['sample_id'] for r in json.loads(selection.read_text())]:
        raise ValueError('The selected episode IDs changed since the first pass')
    expanded=stats['selected']==7000
    for group, nodes, extra in [('smoke', 1, ['--smoke']), ('batch', args.nodes, [])]:
        run('batch_edits','prepare',stage/'combined',root/group,'--nodes',nodes,'--group',root.name+'-'+group,*extra)
    smoke = json.loads((root/'smoke/plan.json').read_text())
    subprocess.run([*smoke['nodes'][0]['worker_argv'],'--validate-inputs'],cwd=TASK,check=True)
    plan = json.loads((root/'batch/plan.json').read_text())
    if plan['episodes'] != stats['selected']:
        raise ValueError('Incomplete batch coverage')
    ranking='navsafe-ranking-7000.json' if expanded else 'navsafe-ranking.json'
    goal={r['category']:r['planned_samples'] for r in json.loads((TASK/'inputs'/ranking).read_text())['ranking'] if r['planned_samples']}
    save_json(root/'ready.json',dict(status='INPUTS_VERIFIED', scenes=stats['selected'],
              missing={c:n-stats['by_category'].get(c,0) for c,n in goal.items() if stats['by_category'].get(c,0)<n},
              visibility_audits=[str(p.resolve()) for p in [*audits,audit]],
              cameras=plan['cameras'],by_category=stats['by_category'],nodes=args.nodes,dlc_submitted=False,
              selection=str(selection),preflight=str(stage),smoke=str(root/'smoke/plan.json'),
              batch=str(root/'batch/plan.json')))
    print('INPUTS_VERIFIED',plan['episodes'],plan['cameras'],flush=True)


if __name__=='__main__':
    main()
