"""DSW debug-only signal checks at each of four TUNE-selected RL weights.

Waits for own acceptance files; no queue or model changes, no TEST selection.
Eight fixed TRAIN cases are not population reward or gradient estimates.
"""
from vp_common_v2 import *
import subprocess

def main():
    completed={};experiments=['S228','S229','S232','S233']
    while len(completed)<len(experiments):
        for exp in experiments:
            result=ROOT/'analysis'/f'{exp}_RL_SIGNAL_selected_v4.json'
            if exp in completed:continue
            full=ROOT/'acceptance'/f'{exp}_FULL_V1.json'
            if not full.exists():continue
            selected=ROOT/'selection'/exp/'BEST_TUNE.json';choice=read(selected)
            assert choice['status']=='COMPLETE_TUNE_SELECTED'
            source=ROOT/'runs'/exp/'formal'/f"segment{choice['best']['segment']:02d}/COMPLETE.json"
            if not result.exists():
                log=ROOT/'engineering/selected_RL_signal_v1'/f'{exp}.log';log.parent.mkdir(parents=True,exist_ok=True)
                print('SELECTED_RL_SIGNAL_STARTED',exp,choice['best']['segment'],flush=True)
                with log.open('x') as output:
                    command=[sys.executable,'-u','-B',str(Path(__file__).with_name('vp_rl_signal_v4.py')),'--experiment',exp,'--source',str(source),'--scope','selected_v4']
                    proc=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'))
                assert proc.returncode==0,(exp,proc.returncode,str(log))
            d=read(result);assert d['status']=='PASS_NATIVE_RL_SIGNAL_INSTRUMENTATION' and d['no_parameter_updates'] and len(d['records'])==8 and d['source']==ref(source)
            completed[exp]=ref(result)
            print('SELECTED_RL_SIGNAL_ACCEPTED',exp,flush=True)
        save(ROOT/'resources/selected_RL_signal_v1/LIVE.json',dict(status='WAITING_FOR_OWN_TUNE_SELECTED_RL_WEIGHTS',time=stamp(),pid=os.getpid(),completed=completed),replace=True)
        if len(completed)<len(experiments):time.sleep(60)
    save(ROOT/'acceptance/VLM_SELECTED_RL_SIGNAL_V1.json',dict(status='PASS_TUNE_SELECTED_RL_NATIVE_SIGNAL_DEBUG_CHECKS',rows=completed,
         original_loss_reward_and_clamp_not_modified=True,only_fixed_TRAIN_eight_cases=True,no_TEST_used_to_select_source=True,
         nonzero_gradient_not_required_when_group_reward_ties=True,not_population_signal_or_reward_estimates=True,time=stamp()))
    print('ALL_FOUR_SELECTED_RL_SIGNALS_ACCEPTED',flush=True)

if __name__=='__main__':main()
