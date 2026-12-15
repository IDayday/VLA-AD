"""Fill gaps in the native-approved selection on DSW, then prepare camera inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

from event_motion import shows_approach
from geometry import save_json
from prepare_inputs import TASK
from templates import EVENT_REVISIONS


def run(script, *arguments, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as out:
        subprocess.run(['bash','code/run.sh',script,*map(str,arguments)],cwd=TASK,
                       stdout=out,stderr=subprocess.STDOUT,check=True)


def alive(pid):
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        return False
    return True


def fill_one(job):
    category, shortfall, number, root, selected, native_dirs, sources = job
    accepted = root/'exclusions'/f'{category}.json'
    existing = []
    for directory in native_dirs:
        prior = directory/f'{category}.json'
        if prior.is_file():
            existing.extend(row for row in json.loads(prior.read_text())
                            if row['event'].get('template_revision',1)==EVENT_REVISIONS.get(category,1)
                            and shows_approach(category,row['actors']))
    save_json(accepted,existing)
    log=root/'logs'/f'{category}.log'
    inputs=[item for path in sources for item in ('--source',path)]
    try:
        run('scan_windows','--category',category,'--quota',min(720,150+2*shortfall),
            '--attempts',500000,'--workers',1,'--seed',1300+number,'--out',root/'geometry'/category,
            '--exclude-reserved',selected,'--exclude-reserved',accepted,*inputs,log=log)
        run('native_eval',root/'geometry'/category/f'{category}.json',root/'native'/f'{category}.json',log=log)
    except subprocess.CalledProcessError as error:
        return dict(category=category,status='ERROR',returncode=error.returncode,log=str(log))
    native = json.loads((root/'native'/f'{category}.json').read_text())
    return dict(category=category,status='PASS',native_candidates=len(native),log=str(log))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--add',type=Path,action='append',default=[])
    parser.add_argument('--add-glob',action='append',default=[],help='task-relative supplemental receipt directories')
    parser.add_argument('--source',type=Path,action='append',default=[],help='source window index used by deficit scans')
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--await-main-pid',type=int,action='append',default=[])
    args=parser.parse_args()
    ranking=json.loads((TASK/'inputs/navsafe-ranking.json').read_text())['ranking']
    expected={row['category']:row['planned_samples'] for row in ranking if row['planned_samples']}
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)

    if args.await_main_pid:
        required=[args.base/f'{category}.json' for category in expected]
        previous=None
        while missing:=[path.stem for path in required if not path.is_file()]:
            if previous!=missing:
                print(f'Awaiting the initial native screen for {", ".join(missing)}',flush=True)
                previous=missing
            if not any(alive(pid) for pid in args.await_main_pid):
                raise RuntimeError(f'Initial screen ended with missing native receipts: {missing}')
            time.sleep(30)

    supplements=[]
    summary=None
    for number in range(args.rounds+1):
        discovered=[path for pattern in args.add_glob for path in sorted(TASK.glob(pattern)) if path.is_dir()]
        native_dirs=list(dict.fromkeys([args.base,*args.add,*discovered,*supplements]))
        selected=root/f'selected-{number}.json'
        additions=[item for path in native_dirs[1:] for item in ('--add',path)]
        if number==args.rounds:
            additions.append('--optimize-partial')
        run('allocate_cases',args.base,selected,*additions,log=root/'allocation.log')
        summary=json.loads(selected.with_suffix('.summary.json').read_text())
        print(f'Allocation {number}: {summary["selected"]} independent candidates',flush=True)
        save_json(root/'status.json',dict(status='SCREENING',round=number,selection=str(selected),
                  samples=summary['selected'],by_category=summary['by_category'],queue_submitted=False))
        if summary['status']=='PASS' or number==args.rounds:
            break
        round_root=root/f'round-{number+1}'
        jobs=[(category,count-summary['by_category'][category],number,round_root,selected,native_dirs,args.source)
              for category,count in expected.items() if summary['by_category'][category]<count]
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results=list(executor.map(fill_one,jobs))
        save_json(round_root/'summary.json',results)
        supplements.append(round_root/'native')

    status=dict(selection=str(selected),by_category=summary['by_category'],samples=summary['selected'],
                queue_submitted=False)
    if summary['status']!='PASS':
        save_json(root/'status.json',dict(status,status='QUOTAS_PENDING'))
        return
    refined=root/'selected-for-training.json'
    run('refine_expert',selected,refined,'--workers',args.workers,log=root/'staging.log')
    status['selection']=str(refined)
    manifest=root/'camera-edits.jsonl'
    run('prepare_inputs',refined,manifest,'--workers',args.workers,'--direct-frames',log=root/'staging.log')
    staged=json.loads(manifest.with_suffix('.summary.json').read_text())
    if staged['scenes']!=sum(expected.values()):
        save_json(root/'status.json',dict(status,status='STAGING_PENDING',staging=staged))
        return
    split=root/'anchor-split'
    run('plan_anchor_views',manifest,split,log=root/'staging.log')
    run('make_render_plan',split/'anchors.jsonl',root/'queue-preview'/'anchors',log=root/'staging.log')
    save_json(root/'status.json',dict(status,status='READY_FOR_RENDER',staging=staged,
                                      anchor_plan=str(split/'anchor-plan.json')))


if __name__=='__main__':
    main()
