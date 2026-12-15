"""Sequential locked DSW checks, then immutable second-tail task graphs."""
from vp_common_v2 import *
import argparse,subprocess


def main(experiments):
    from vp_review_tail2_v1 import schedule
    for exp in experiments:
        selection=ROOT/'selection'/exp/'BEST_TUNE.json'
        current=read(selection)
        assert current['status']=='CONTINUE_PENDING_SECOND_TAIL_DSW'
        proof=ROOT/'acceptance'/f'{exp}_SECOND_DECAY_TAIL_DSW_V1.json'
        if not proof.exists():
            command=[sys.executable,'-u','-B',str(ROOT/'code/vp_second_tail_dsw_per_model_v1.py'),'--experiment',exp]
            subprocess.run(command,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'))
        assert read(proof)['status']=='PASS_SECOND_DECAY_TAIL_DSW_STATE_RESTORE'
        tail=ROOT/f'configs/conditional_tails/{exp}_TAIL2_V1.json'
        graph=schedule(exp,9,tail)
        save(selection,dict(current,status='CONTINUE_DECLARED_SECOND_DECAY_TAIL',source_model_DSW=ref(proof),time=stamp()),replace=True)
        save(ROOT/'resources'/f'{exp}_SECOND_FINITE_TAIL_DISPATCH_V1.json',dict(status='SUBMITTED_SECOND_FINITE_TAIL_AFTER_OWN_DSW',
            experiment=exp,start_segment=9,planned_segments=3,graph=graph,source_model_DSW=ref(proof),
            no_TEST_read=True,all_extra_training_cost_accounted=True,time=stamp()))
        print('SOURCE_SECOND_TAIL_DSW_AND_DISPATCH_PASS',exp,graph['train'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiments',nargs='+',required=True);main(p.parse_args().experiments)
