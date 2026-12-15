"""Verify the offline bundle without submitting, rendering or training."""
import sys,pickle,io
from collections import Counter,defaultdict
from common import *
from diagnose import freeze
from source_spacing import case_spacing
from planner import HARD
import numpy as np

def check(ok,reason):
    if not ok:raise ValueError(reason)

def main():
    freeze()
    ed=ROOT/read(ROOT/'release/preparation.json')['render_folder'];combined=ed/'combined'
    release=ROOT/'release';idx=release/'real-index'
    input_receipt=read(ed/'inputs-ready.json')
    rows=list(lines(release/'combined.jsonl'))
    by_id={r['sample_id']:r for r in rows}
    ids={key for key,row in by_id.items() if row['actors']}
    check(len(ids)==input_receipt['episodes']<=4200,'ordinary budget')
    check(len({r['token'] for r in rows})==len(rows)==len(by_id),'duplicate')
    check(set(ORDER)=={r['event']['kind'] for r in rows},'incomplete coverage')
    check(not banned().intersection(r['session'] for r in rows),'held-out log')
    ex=case_spacing(rows)
    spacing=read(release/'spacing.json')
    check(len(ex)==len(spacing) and all(r['training_exposure_gap_us']>0 for r in spacing),'spacing')
    for r in rows:
        traj=np.array(r['poses_local'])
        check(traj.shape==(65,3) and np.isfinite(traj).all() and np.max(abs(traj[0]))<.15,r['sample_id'])
        check(all(r['selected']['native_metrics'].get(m)==1 for m in HARD),'hard metrics')
    manifest=read(idx/'manifest.json')
    check(read(idx/'TRAIN.json')==[r['row'] for r in manifest],'index rows')
    check(set(by_id)-ids=={r['sample_id'] for r in manifest},'unrecognized raw row')
    parts=defaultdict(list)
    for r in manifest:parts[r['row'][1]].append(r)
    for log,group in parts.items():
        root,views,history=pickle.loads((idx/(log+'.inputs.pkl')).read_bytes())
        labels=pickle.loads((idx/(log+'.targets.pkl')).read_bytes())
        for r in group:
            token,_,k=r['row']
            orig=by_id[r['sample_id']]
            check(orig['token']==token and history[k][1]==orig['command'],'navigation')
            check(history[k][0].shape==(4,3) and np.isfinite(history[k][0]).all(),'state')
            check(np.allclose(labels[k][1],orig['poses_local'],atol=1e-4) and
                  np.array_equal(labels[k][0],np.arange(65)*100000),'label mismatch')
            check(all(set(views[t])=={'CAM_F0','CAM_L0','CAM_L2','CAM_R0','CAM_R2'} and
                  all(Path(v[0]).is_absolute() and np.isfinite(v[1]).all() for v in views[t].values())
                  for t in range(k-3,k+1)),'camera window')
    del rows
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.cli import parser
    cli=parser()
    jobs=set();cameras=0;loads=[]
    whole=read(ed/'collect.json')
    check(not whole['submitted'] and whole['source_sha256']==digest(combined/'scenes-for-training.json'),'edit labels')
    for item in read(combined/'scenes-for-training.json'):
        check(item['sample_id'] in ids and item['poses_local']==by_id[item['sample_id']]['poses_local'],'changed render episode')
    for node in whole['nodes']:
        check(node['sha256']==digest(node['manifest']),'node checksum')
        parsed=cli.parse_args(node['pool_argv'][1:])
        check(parsed.action=='submit' and parsed.gpus==16 and parsed.priority==1 and parsed.command==['--',*node['worker_argv']],'offline parser')
        for r in lines(node['manifest']):
            check(r['sample_id'] in ids and r['sample_id'] not in jobs,'repeated node episode')
            jobs.add(r['sample_id']);cameras+=len(r['cameras'])
        loads+=node['rank_loads']
    check(jobs==ids and cameras==input_receipt['cameras']==sum(loads),'dispatch coverage')
    samples=list(lines(release/'sampling-pool.jsonl'))
    check(len(samples)==len(by_id) and {r['sample_id'] for r in samples}==set(by_id),'mass coverage')
    tier_mass=Counter();wm=0
    for r in samples:
        check(r['mass']>0 and r['world_model']==(r['sample_id'] in ids),'sampling provenance')
        tier_mass[r['tier']]+=r['mass']
        if r['world_model']:wm+=r['mass']
    check(np.allclose([tier_mass[i] for i in (1,2,3)],[.4,.4,.2]),'sampling tiers')
    paths=[release/'combined.jsonl',release/'sampling-pool.jsonl',idx/'TRAIN.json',ed/'collect.json',ed/'smoke/plan.json',ed/'remaining/plan.json']
    receipt=dict(status='OFFLINE_INPUTS_VERIFIED',previous_manifest_unchanged=True,world_model_pending=len(ids),real_index=len(manifest),
                 jointly_eligible=len(by_id),edited_cameras=cameras,tiers=tier_mass,expected_wm_fraction=wm,
                 tiers_measured_on='additional pool before final render and QA',submitted=False,trained=False,
                 digest={str(p.relative_to(TASK)):digest(p) for p in paths},raw_structural_checks=len(manifest),
                 decoder_scope='representative samples only, see loader receipts')
    save_json(REC/'offline.json',receipt)
    print('RELEASE',len(by_id),len(manifest),len(ids),cameras,wm)
if __name__=='__main__':main()
