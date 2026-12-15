"""Quarantine failed camera rows. Reuse only prior successful rows of exactly identical cases."""
from common import *
import subprocess
from collections import defaultdict

def main():
    picked=ROOT/'picked';folder=ROOT/'render-inputs'
    bad=set(read(folder/'excluded.json'))
    if not bad or (folder/'inputs-ready.json').exists() or (ROOT/'release/preparation.json').exists():
        raise ValueError('Requires a rejected, unpublished preview')
    quarantine=next(ROOT/f'camera-attempt-{k}' for k in range(1,100) if not (ROOT/f'camera-attempt-{k}').exists())
    blocked=set(read(ROOT/'provisional/exclude.json'))|bad
    for path in ROOT.glob('camera-attempt-*/blocked.json'):blocked.update(read(path))
    quarantine.mkdir()
    save_json(quarantine/'blocked.json',sorted(blocked))
    picked.rename(quarantine/'picked');folder.rename(quarantine/'render-inputs')
    subprocess.run(['bash','code/run.sh','phase3/select3','--out','picked','--exclude',str(quarantine/'blocked.json')],check=True)
    prev=quarantine/'render-inputs'
    successful={r['sample_id']:r for r in read(prev/'new.json') if r['sample_id'] not in blocked}
    fresh=[r for r in lines(picked/'edits.jsonl') if r['stage3_source']!='prior_edit']
    if not all(r==successful.get(r['sample_id']) for r in fresh):
        print('REBUILD_CHANGED_CASES');return
    jobs=defaultdict(list)
    for r in lines(prev/'new-edits.jsonl'):jobs[r['sample_id'].split('--')[0]].append(r)
    if any(r['sample_id'] not in jobs for r in fresh):raise ValueError('Missing cached cameras')
    rows=[job for r in fresh for job in jobs[r['sample_id']]]
    folder.mkdir()
    save_json(folder/'new.json',fresh)
    emit(folder/'new-edits.jsonl',rows)
    save_json(folder/'new-edits.summary.json',dict(status='READY',scenes=len(fresh),cameras=len(rows),rejected=[],
         excluded_count=len(blocked),source=str(prev/'new-edits.summary.json')))
    print('RETAINED_CAMERA_INPUTS',len(fresh),len(rows),'QUARANTINED',sorted(bad))
if __name__=='__main__':
    main()
