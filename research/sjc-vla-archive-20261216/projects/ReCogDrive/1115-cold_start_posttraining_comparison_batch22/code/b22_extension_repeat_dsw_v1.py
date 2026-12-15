from b22_common_v1 import *
import fcntl,subprocess

def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ident='b22_extension_DSW_repeat_v1';log=ROOT/'resources'/(ident+'.log')
        with log.open('x') as f:
            result=subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_train_v9.py'),'rank','--group','B22-SFT-NAT',
                '--trial','EXTENSION_DSW_V1','--scope','DSW_EXT_REPEAT','--world','1','--target','3',
                '--extension-spec',str(ROOT/'engineering/EXTENSION_SCHEDULE_DSW_V1.json')],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',COMPUTE_POOL_TASK=ident,PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
        assert result.returncode==0,str(log)
    print('DSW_UNINTERRUPTED_REPEAT_COMPLETE',flush=True)

if __name__=='__main__':main()
