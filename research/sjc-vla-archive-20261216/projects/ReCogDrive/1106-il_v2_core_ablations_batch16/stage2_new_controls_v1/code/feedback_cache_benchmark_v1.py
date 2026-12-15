"""DSW: exact scalar sampling, reuse static cross K/V over five noises per expert."""
from s215_common_v1 import *
import fcntl
class VerifiedCrossKV:
    def __init__(self,head):
        self.enabled=False;self.validate=False;self.values={};self.inputs={};self.hits=0;self.misses=0
        for name,module in head.model.named_modules():
            if not hasattr(module,'to_k') or not hasattr(module,'to_v'):continue
            for part in ['to_k','to_v']:
                layer=getattr(module,part);old=layer.forward;key=name+'.'+part
                def forward(x,_old=old,_key=key):
                    if not self.enabled or x.ndim!=3 or x.shape[1]!=2800:return _old(x)
                    identity=(_key,x.data_ptr(),tuple(x.shape),x._version)
                    if identity not in self.values:
                        self.values[identity]=_old(x);self.misses+=1
                        if self.validate:self.inputs[identity]=x.detach().clone()
                    else:
                        self.hits+=1
                        if self.validate:
                            import torch
                            assert torch.equal(x,self.inputs[identity]),'Condition changed while pointer was reused'
                    return self.values[identity]
                layer.forward=forward
    def begin(self,validate=False):self.enabled=True;self.validate=validate;self.values.clear();self.inputs.clear()
    def end(self):self.enabled=False;self.values.clear();self.inputs.clear()

def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        sys.path.insert(0,str(B16/'frozen/train_v1'))
        from b13_common import environment
        environment('feedback_cross_noise_cache_DSW')
        import numpy as np,torch
        from b13_il_library import Inputs,head
        from b10_driver_teacher import sample_chain
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        physical=read(B16/'resources/PHYSICAL_INPUTS.json');cases=read(physical['cases']['path']);inputs=Inputs(physical['driver_conditions']['path'])
        model=head().requires_grad_(False);cache=VerifiedCrossKV(model);baseline=read(B16/'resources/NEW_BASELINE.json')
        main_delta=np.load(read(baseline['feedback']['path'])['arrays']['delta'],mmap_mode='r')[0].copy()
        rp=read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries'][0];random=np.load(read(rp)['artifact']['path'])['delta']
        records=[]
        def generate(z,mask,aux,token,bank,mode,validate=False):
            output=[];start=time.perf_counter();hits0=cache.hits;miss0=cache.misses
            with torch.no_grad():
                for delta in bank:
                    edited=z+mask[None,:,None].float()*torch.from_numpy(delta).cuda()[None,None]
                    if mode=='per_expert':cache.begin(validate)
                    plans=[]
                    for noise in range(5):
                        if mode=='per_noise':cache.begin(validate)
                        endpoint,plan=sample_chain(model,edited,aux,token,noise=noise);plans.append(plan.cpu().numpy())
                        if mode=='per_noise':cache.end()
                    cache.end();output.append(plans)
            torch.cuda.synchronize()
            return np.asarray(output),dict(seconds=time.perf_counter()-start,hits=cache.hits-hits0,misses=cache.misses-miss0)
        for index in cases['teacher32'][:2]:
            data=inputs.one(index);z=torch.tensor(data['z'],device='cuda')[None];mask=torch.tensor(data['mask'],device='cuda');aux=torch.tensor(data['aux'],device='cuda')[None];token=cases['cases'][index]['token']
            generate(z,mask,aux,token,main_delta[:2],'per_noise')
            for name,bank in [('main',main_delta),('random_C2026110881',random)]:
                expected,t0=generate(z,mask,aux,token,bank,'per_noise')
                verified,tv=generate(z,mask,aux,token,bank,'per_expert',True)
                assert np.array_equal(expected,verified),(index,name,float(abs(expected-verified).max()))
                actual,t1=generate(z,mask,aux,token,bank,'per_expert')
                assert np.array_equal(expected,actual)
                records.append(dict(index=index,library=name,all33_five_noises_bit_identical=True,original_per_noise=t0,
                    per_expert=t1,validation=tv,speedup=t0['seconds']/t1['seconds'],
                    strict_context_equal_on_every_cache_hit=True))
                print('CROSS_NOISE_KV_REUSE_BIT_EXACT_SPEEDUP',index,name,t0['seconds']/t1['seconds'],flush=True)
        save(ROOT/'resources/FEEDBACK_CROSS_NOISE_CACHE_DSW_ACCEPTANCE_V1.json',dict(
            status='PASS_SCALAR_G_FIVE_NOISE_CROSS_KV_REUSE_BIT_EXACT_DSW',rows=records,
            source=ref(Path(__file__)),original_G_weights_and_noise_unchanged=True,no_trajectory_batching_or_rounding=True,
            actual16_validation_and_whole_task_throughput_still_required=True))
if __name__=='__main__':main()
