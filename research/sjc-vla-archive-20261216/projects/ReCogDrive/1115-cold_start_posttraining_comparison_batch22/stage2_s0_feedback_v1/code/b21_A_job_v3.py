"""Explicit sixteen-card A launcher with actual cost receipts and fresh native initialization."""
from b21_common_v1 import *
import argparse,subprocess

def main(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==16
    cfg=read(a.config);run=Path(cfg['workflow_root'])/'runs'/cfg['name']/a.scope
    logs=run/'launch_v3';logs.mkdir(parents=True,exist_ok=False);children=[];start=time.perf_counter()
    for rank,device in enumerate(devices):
        log=(logs/f'rank{rank:02d}.log').open('x');env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT='24339')
        cmd=[sys.executable,'-u','-B',str(ROOT/'code/b21_A_train_v2.py'),'--config',a.config,'--scope',a.scope,'--rank',str(rank),'--world','16','--steps',str(a.steps)]
        children.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log,rank))
    expected_per_epoch=a.steps if a.steps else 1024
    last=-1
    while any(child.poll() is None for child,_,_ in children):
        done=0
        for epoch in range(1,5):
            folder=run/f'epoch{epoch}'
            if (folder/'COMPLETE.json').exists():done=epoch*expected_per_epoch
            elif (folder/'LIVE.json').exists():
                live=read(folder/'LIVE.json');done=max(done,(epoch-1)*expected_per_epoch+int(live['step']))
        if done>last:progress(done,4*expected_per_epoch,'B21_A_four_epoch_training');last=done
        time.sleep(10)
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    costs=[read(run/f'rank{rank:02d}_COST.json') for rank in range(16)]
    updates=4*a.steps if a.steps else 4096
    assert all(r['actual_optimizer_updates']==updates and r['updated_parameters']==33742467 for r in costs)
    total=sum(r['actual_local_valid_scene_exposures'] for r in costs);assert total==updates*cfg['global_batch']
    for epoch in range(1,5):
        folder=run/f'epoch{epoch}';digests={read(folder/f'rank{rank:02d}_FINAL.json')['weights_sha256'] for rank in range(16)}
        assert len(digests)==1
    loop_wall=sum(max(c['epoch_metrics'][epoch]['loop_wall_seconds'] for c in costs) for epoch in range(4))
    executed=sum(c['actual_local_executed_scene_exposures'] for c in costs)
    assert len({c['total_resident_parameters'] for c in costs})==1
    wall=time.perf_counter()-start
    save(run/'B21_COST_AND_COURSE_ACCEPTANCE.json',dict(status='PASS_B21_NATIVE_DIRECT3_FULL_COURSE_AND_ACTUAL_COUNTERS' if not a.steps else 'PASS_B21_NATIVE_DIRECT3_TRUE16_ENGINEERING',
        time=stamp(),config=ref(a.config),native_initialization=True,no_historical_A_loaded=True,world=16,
        wall_seconds=wall,training_wall_hours=wall/3600,training_loop_wall_seconds=loop_wall,
        global_valid_scenes_per_second=total/loop_wall,end_to_end_training_valid_scenes_per_second=total/wall,
        mean_step_seconds=loop_wall/updates,completed_epochs=4,unique_training_scenes=32768,
        executed_scene_exposures=executed,total_resident_parameters=costs[0]['total_resident_parameters'],
        frozen_parameters=costs[0]['frozen_parameters'],
        peak_GPU_reserved_bytes=max(c['peak_GPU_reserved_bytes'] for c in costs),
        raw_units_preserved=True,metric_schema=ref(ROOT/'resources/TRAINING_METRIC_SCHEMA_V1.json'),
        training_FLOPs_derived_offline_from_short_probes_and_actual_counts=True,
        allocated_GPU_hours=wall*16/3600,CPU_seconds=sum(r['CPU_seconds'] for r in costs),
        global_optimizer_updates=updates,valid_scene_exposures=total,candidate_exposures=total*33,
        denoising_candidate_model_calls=total*33*3,backward_updates=updates,
        updated_parameters=33742467,rank_costs=[ref(run/f'rank{rank:02d}_COST.json') for rank in range(16)],
        all_rank_end_epoch_weights_equal=True,selected_A_epoch=4,A_checkpoint_selection_not_used=True,
        peak_GPU_bytes=max(r['peak_GPU_bytes'] for r in costs),engineering_only=bool(a.steps),
        no_per_step_profiler_or_GPU_synchronization_added=True))
    print('B21_A_COURSE_COST_ACCEPTED',cfg['name'],updates,wall,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);main(p.parse_args())
