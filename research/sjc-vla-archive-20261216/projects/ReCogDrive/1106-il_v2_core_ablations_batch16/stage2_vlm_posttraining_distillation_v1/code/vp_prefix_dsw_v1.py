"""Prove raw-vs-frozen-input-cache forward and gradient equivalence on DSW."""
from vp_common import *
import fcntl
def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        print('WAITING_DSW_PREFIX_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);setup('prefix_DSW')
        import torch
        from vp_prefix_v1 import Producer
        from vp_model_v1 import Reader as RawReader
        from vp_model_v2 import Model,Reader
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        data=read(ROOT/'manifests/DATA.json');indices=[0,data['hard_offsets'][0],data['hard_offsets'][1]]
        producer=Producer();proofs=[producer.produce(data['real'][i],True) for i in indices];del producer;torch.cuda.empty_cache()
        model=Model(read(ROOT/'configs/S226.json'));raw=RawReader().one(data['real'][0]);cached=Reader().one(data['real'][0]);records=[]
        values=[]
        for item in [raw,cached]:
            model.zero_grad(set_to_none=True);torch.manual_seed(20261027)
            loss=model(item,0);(loss*128).backward()
            grads={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
            values.append((float(loss.detach()),grads));model.verify()
        assert values[0][0]==values[1][0]
        assert values[0][1].keys()==values[1][1].keys()
        maximum=max(float((v-values[1][1][k]).abs().max()) for k,v in values[0][1].items());assert maximum==0.,maximum
        save(ROOT/'acceptance/FROZEN_LANGUAGE_INPUT_CACHE_DSW_V1.json',dict(status='PASS_EXACT_LANGUAGE_INPUT_CACHE_FORWARD_AND_GRADIENT',prefix_records=proofs,SFT_loss=values[0][0],max_gradient_difference=maximum,student_language_not_cached=True,source=ref(ROOT/'code/vp_model_v2.py')))
        print('PREFIX_EXACT_FORWARD_AND_GRADIENT_PASS',flush=True)
if __name__=='__main__':main()
