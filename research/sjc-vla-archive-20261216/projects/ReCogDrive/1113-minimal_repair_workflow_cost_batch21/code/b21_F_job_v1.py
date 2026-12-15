"""One F training process per GPU; all E0--E4 saved, selection is a later task."""
from b21_common_v1 import *
import argparse,subprocess


def main(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==16
    cfg=read(a.config);run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/a.scope
    logs=run/'launch_v1';logs.mkdir(parents=True,exist_ok=False);start=time.perf_counter();children=[]
    for rank,device in enumerate(devices):
        log=(logs/f'rank{rank:02d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(ROOT/'code/b21_F_train_v1.py'),'--config',a.config,
            '--scope',a.scope,'--rank',str(rank),'--world','16','--steps',str(a.steps)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT='24359')
        children.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log,rank))
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    costs=[read(run/f'rank{rank:02d}_COST.json') for rank in range(16)]
    updates=4*a.steps if a.steps else 5364;exposures=4*a.steps*64 if a.steps else 343252
    assert all(c['actual_optimizer_updates']==updates and c['updated_parameters']==5800966 for c in costs)
    assert sum(c['actual_local_valid_scene_exposures'] for c in costs)==exposures
    for epoch in range(5):
        assert len({read(run/f'epoch{epoch}'/f'rank{rank:02d}_FINAL.json')['weights_sha256'] for rank in range(16)})==1
    loop=sum(max(c['epoch_metrics'][epoch]['loop_wall_seconds'] for c in costs) for epoch in range(4))
    wall=time.perf_counter()-start
    save(run/'B21_COST_AND_COURSE_ACCEPTANCE.json',dict(
        status='PASS_B21_NATIVE_F_FULL_COURSE_AND_ACTUAL_COUNTERS' if not a.steps else 'PASS_B21_NATIVE_F_TRUE16_ENGINEERING',
        time=stamp(),config=ref(a.config),no_historical_F_loaded=True,world=16,wall_seconds=wall,
        training_wall_hours=wall/3600,training_loop_wall_seconds=loop,allocated_GPU_hours=16*wall/3600,
        global_optimizer_updates=updates,valid_scene_exposures=exposures,
        executed_scene_exposures=sum(c['actual_local_executed_scene_exposures'] for c in costs),candidate_exposures=33*exposures,
        mean_step_seconds=loop/updates,global_valid_scenes_per_second=exposures/loop,
        completed_epochs=4,unique_training_scenes=85813,updated_parameters=5800966,
        total_resident_parameters=costs[0]['total_resident_parameters'],frozen_parameters=costs[0]['frozen_parameters'],
        peak_GPU_allocated_bytes=max(c['peak_GPU_allocated_bytes'] for c in costs),
        peak_GPU_reserved_bytes=max(c['peak_GPU_reserved_bytes'] for c in costs),
        CPU_seconds=sum(c['CPU_seconds'] for c in costs),rank_costs=[ref(run/f'rank{rank:02d}_COST.json') for rank in range(16)],
        all_rank_E0_E4_weights_equal=True,no_validation_or_TEST_in_training=True,
        all_five_epochs_require_complete_TUNE_before_selection=True,
        training_FLOPs_derived_offline_from_short_probes_and_actual_counts=True,
        metric_schema=ref(ROOT/'resources/TRAINING_METRIC_SCHEMA_V1.json'),engineering_only=bool(a.steps)))
    print('B21_F_COURSE_COST_ACCEPTED',cfg['name'],updates,wall,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);main(p.parse_args())
