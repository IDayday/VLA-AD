"""Accept primary-seed paired contrasts and the independently selected three-seed final policy."""
from pathlib import Path
from datetime import datetime
import os
import subprocess
import sys
import numpy as np
import pandas as pd

from checkpoint import TASK,checked,digest,read,save,verify,now
from native_cohorts import REC,NAMES,SEEDS
from native_optics_branches import EXTRA
from persistent_full import BASE,FINAL
from persistent_launch import EXEC,WORK
from native_closeout import COMMANDS,METRICS,check_links


def finish():
    assert read(REC/'FREEZE.json')['winner']==FINAL and read(REC/'EXECUTION-CHANGE.json')['report_version']==FINAL
    versions={};paired={};byprotocol={}
    obs=pd.read_csv(TASK.parent/'1126-navsim-adaptation/work/observations.csv',dtype={'token':str}).set_index('token')
    for name,variants in [(BASE,SEEDS[:1]),(FINAL,SEEDS)]:
        dest=TASK/'records'/name/'persistent-full'
        rc=read(dest/'ACCEPTED.json');verify(name)
        assert rc['status']=='accepted' and rc['archive']==digest(checked(name)/'CHECKPOINT.json') and rc['seeds']==variants
        stats={};compute=read(WORK/name/'COMPUTED.json')
        assert compute['physical_gpus']==16 and compute['cpu_score_processes']==32 and compute['score_and_gpu_overlapped']
        pool=TASK.parents[1]/'compute-pool/pools/main'
        revision='v3' if name==FINAL else 'v2'
        job=f'edge85-persistent-{name}-full-{revision}-compute'
        start=read(pool/'claims'/job/'STARTED.json')['time'];end=read(pool/'results'/(job+'.json'))
        assert end['status']=='COMPLETE' and end['node']=='dlczj2mff063pi2o-master-0'
        compute=dict(compute,pool_job=job,node=end['node'],pool_start=start,pool_finish=end['time'],
                     complete_pool_wall_s=(datetime.fromisoformat(end['time'])-datetime.fromisoformat(start)).total_seconds())
        if name==FINAL:
            prior=f'edge85-persistent-{name}-full-v2-compute'
            t=read(pool/'claims'/prior/'STARTED.json')['time'];e=read(pool/'results'/(prior+'.json'))
            assert e['status']=='FAILED'
            prior_time=(datetime.fromisoformat(e['time'])-datetime.fromisoformat(t)).total_seconds()
            compute['first_attempt_wall_s']=prior_time
            compute['resume_attempt_wall_s']=compute['complete_pool_wall_s']
            compute['complete_pool_wall_s']+=prior_time
            compute['reused_from_same_configuration']=read(EXEC/'native-no-output/interruption.json')['completed_files']
            compute['attempts']=2
        else:compute['attempts']=1
        for v in (1,2):
            file=dest/f'v{v}-paired.csv';cert=read(dest/f'v{v}.json')
            assert digest(file)==cert['csv']
            frame=pd.read_csv(file,dtype={'token':str})
            assert frame.token.nunique()==12146 and len(frame)==12146*len(variants) and not frame.duplicated(['token','seed']).any()
            assert np.allclose(frame.groupby('seed').score.mean()*100,[rc['by_seed'][str(v)][str(s)] for s in variants])
            frame['cmd']=frame.token.map(obs.cmd)
            assert frame.cmd.notna().all()
            routes={COMMANDS[int(c)]:dict(scenes=g.token.nunique(),metrics=(100*g.groupby('seed')[METRICS].mean().mean()).to_dict()) for c,g in frame.groupby('cmd')}
            stats[str(v)]=dict(score=rc['scores'][str(v)],routes=routes,components=(100*frame[METRICS].mean()).to_dict())
            byprotocol[name,v]=frame[frame.seed==SEEDS[0]].set_index('token').sort_index()
        versions[name]=dict(acceptance=digest(dest/'ACCEPTED.json'),statistics=stats,computation=compute)
    for v in (1,2):
        a,b=byprotocol[BASE,v],byprotocol[FINAL,v]
        assert a.index.equals(b.index) and a.log.equals(b.log)
        use=a.score.notna() & b.score.notna()
        if 'missing_original_ec_predecessor' in b:use &= ~b.missing_original_ec_predecessor
        a=a.loc[use];b=b.loc[use]
        delta=100*(b.score-a.score);sessions=a.log.str.rsplit('_',n=2).str[0]
        groups=delta.groupby(sessions).agg(['sum','count'])
        assert len(groups)==44 and a.log.nunique()==136
        ix=np.random.default_rng(26).integers(0,44,(10000,44))
        boot=groups['sum'].to_numpy()[ix].sum(1)/groups['count'].to_numpy()[ix].sum(1)
        byroute={}
        for cmd,group in b.groupby('cmd'):
            tokens=group.index
            byroute[COMMANDS[int(cmd)]]=dict(scenes=len(group),
                first_batch=float(100*group.legacy_original.mean()),reference=float(100*a.loc[tokens,'score'].mean()),
                final=float(100*group.score.mean()),paired_delta=float(delta.loc[tokens].mean()))
        paired[str(v)]=dict(seed=SEEDS[0],endpoints=len(a),reference=float(100*a.score.mean()),candidate=float(100*b.score.mean()),
                            delta=float(delta.mean()),session_ci=np.quantile(boot,[.025,.975]).tolist(),by_route=byroute)
    save(REC/'FULL-AUDIT.json',dict(status='verified',utc=now(),partition='TEST',sessions=44,logs=136,scenes=12146,
        reference_seeds=SEEDS[:1],report_seeds=SEEDS,versions=versions,matched_primary=paired))
    for n in (*NAMES,*EXTRA):
        src=checked(n)/'CHECKPOINT.json';v=TASK/'records'/n
        assert read(REC/'SDK.json')['versions'][n]['archive']==digest(src)
        assert all(read(v/f)['status']=='accepted' and read(v/f)['archive']==digest(src) for f in ('smoke.json','causal-input-check.json','dev96/ACCEPTED.json','native384/ACCEPTED.json'))
    assert read(REC/'COORDINATES.json')['status']=='verified'
    rs=read(TASK/'records'/FINAL/'persistent-full/ACCEPTED.json')
    absences=read(WORK/FINAL/'NATIVE-NO-OUTPUT.json')
    assert rs['produced_trajectories']+rs['native_missing']==absences['requested']==36438
    assert rs['native_missing']==sum(len(s) for s in absences['missing'].values())
    if rs['native_missing']:
        original=read(EXEC/'native-no-output/DSW-parity.json')
        assert {int(s) for s,v in original['results'].items() if v=='native_no_output'}==set(absences['missing'][original['token']])
    above=all(x>85 for x in rs['scores'].values()) and rs['full_trajectory_coverage']
    keep=FINAL if all(e['delta']>0 for e in paired.values()) else BASE
    save(REC/'RESULT.json',dict(status='accepted',utc=now(),selected_on_development=FINAL,reported=FINAL,recommended=keep,
        complete_tested=[BASE,FINAL],threshold_met=above,full_paired_vs_reference=paired,paired_seeds=SEEDS[:1],reference_seeds=SEEDS[:1],
        final_seeds=SEEDS,final_scores=rs['scores'],produced_trajectories=rs['produced_trajectories'],native_missing=rs['native_missing'],coverage=rs['coverage'],fixed_denominator_bounds=rs['fixed_denominator_bounds'],full_audit=digest(REC/'FULL-AUDIT.json'),resource_change=digest(REC/'EXECUTION-CHANGE.json')))
    if read(TASK/'ACTIVE.json')['id']!=keep:
        subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','activate',keep,'--reason','独立 TUNE 冻结的输入配置，完整 NAVTEST 交付。'],check=True)
    from native_report import main as publish,PUB
    publish();report=PUB/'report.html';links=check_links(report)
    save(TASK/'CLOSEOUT.json',dict(status='accepted',utc=now(),goal_85_verified=above,previous_trained_scores_eligible=False,
        external_planner=False,training=False,candidate_count=1,selected=FINAL,active=keep,archive=rs['archive'],scores=rs['scores'],seeds=SEEDS,
        endpoints=12146,sessions=44,rows_per_metric=36438,produced_trajectories=rs['produced_trajectories'],native_missing=rs['native_missing'],full_trajectory_coverage=rs['full_trajectory_coverage'],fixed_denominator_bounds=rs['fixed_denominator_bounds'],paired_primary=paired,baseline_seeds=SEEDS[:1],reference=BASE,
        performance=digest(EXEC/'PERFORMANCE.json'),cpu_validation=digest(EXEC/'PIPELINE-VALIDATED.json'),
        single_node_retirement=digest(REC/'dlc15cu3grkqd5xb-retirement/RETIRED.json'),
        rollback=digest(REC/'ROLLBACK.json') if (REC/'ROLLBACK.json').exists() else None,
        population=digest(REC/'FULL-AUDIT.json'),source=digest(REC/'SDK.json'),report_sha256=digest(report),checked_links=links))
    print('accepted',rs['scores'],paired,flush=True)
if __name__=='__main__':finish()
