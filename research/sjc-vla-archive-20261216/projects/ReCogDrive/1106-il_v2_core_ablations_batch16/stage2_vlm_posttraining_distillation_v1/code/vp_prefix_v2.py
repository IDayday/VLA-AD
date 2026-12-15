"""Cache only frozen pre-language embeddings, never a trainable language output."""
from vp_common_v2 import *
import argparse,subprocess
class PrefixReady(Exception):pass
class Producer:
    def __init__(self):
        setup('prefix')
        import torch
        from model.recogdrive_backbone import RecogDriveBackbone
        self.backbone=RecogDriveBackbone('internvl',read(IL/'resources/MODEL.json')['VLM'],'cuda').eval().requires_grad_(False)
        self.backbone.model.language_model.lm_head.forward=lambda x:x
    def produce(self,row,validate=False):
        import torch,numpy as np
        folder=ROOT/'cache/language_inputs/cases'/row['token'];proof=folder/'COMPLETE.json'
        if proof.exists():return read(proof)
        from vlm_core import raw_features,prepare
        features=raw_features(row);inputs,_=prepare(self.backbone,features);capture={}
        def hook(module,args,kwargs):
            assert not args and 'inputs_embeds' in kwargs
            for k,v in kwargs.items():
                assert isinstance(v,(torch.Tensor,bool,int,type(None)))
                capture[k]=v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v
            raise PrefixReady()
        handle=self.backbone.model.language_model.register_forward_pre_hook(hook,with_kwargs=True)
        try:
            with torch.no_grad():self.backbone.model(**inputs)
        except PrefixReady:pass
        finally:handle.remove()
        assert capture['inputs_embeds'].shape==(1,2800,1536)
        error=None
        if validate:
            with torch.no_grad():
                actual=self.backbone.model.language_model(**{k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in capture.items()}).hidden_states[-1][0].float().cpu()
            path=W/'1027-route_information_diagnosis_batch7/cache/hidden_native_v1/cases'/row['token']/'final.npy'
            expected=torch.from_numpy(np.load(path).copy()).view(torch.bfloat16).float();error=float((actual-expected).abs().max());assert error==0.,error
        folder.mkdir(parents=True,exist_ok=True);path=folder/'INPUTS.pt';assert not path.exists();tmp=path.with_name(path.name+'.tmp');torch.save(capture,tmp);os.link(tmp,path);tmp.unlink()
        d=dict(status='COMPLETE_EXACT_FROZEN_LANGUAGE_INPUT',index=row['global_index'],token=row['token'],array=ref(path),VLM_source=ref(IL/'resources/MODEL.json'),shape=[1,2800,1536],dtype=str(capture['inputs_embeds'].dtype),language_output_error=error,trainable_language_outputs_not_cached=True)
        save(proof,d);return d
def worker(a):
    setup(f'prefix/{a.shard}/{a.rank}');import torch
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    meta=read(NV/'resources/DATA.json');indices=list(range(len(meta['rows'])))[a.shard::a.shards][a.rank::a.world]
    if a.limit:indices=indices[:a.limit]
    producer=Producer();start=time.monotonic()
    for n,i in enumerate(indices):
        producer.produce(meta['rows'][i],validate=n<2)
        if n%20==0:save(ROOT/'cache/language_inputs/workers'/f'shard{a.shard:02d}_rank{a.rank:02d}_LIVE.json',dict(completed=n+1,total=len(indices),time=stamp()),replace=True)
    save(ROOT/'cache/language_inputs/workers'/f'shard{a.shard:02d}_rank{a.rank:02d}_COMPLETE.json',dict(status='COMPLETE_LANGUAGE_INPUT_SHARD_RANK',scenes=len(indices),seconds=time.monotonic()-start))
def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ROOT/'launches/prefix'/f'shard{a.shard:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
    for rank,device in enumerate(devices):
        log=(folder/f'rank{rank:02d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--shard',str(a.shard),'--shards',str(a.shards),'--rank',str(rank),'--world','16','--limit',str(a.limit)]
        children.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)),log,rank))
    last=-1;total=len(read(NV/'resources/DATA.json')['rows'][a.shard::a.shards])
    while any(c.poll() is None for c,_,_ in children):
        done=0
        for _,_,rank in children:
            base=ROOT/'cache/language_inputs/workers'/f'shard{a.shard:02d}_rank{rank:02d}'
            p=Path(str(base)+'_COMPLETE.json');q=Path(str(base)+'_LIVE.json')
            if p.exists():done+=read(p)['scenes']
            elif q.exists():done+=read(q)['completed']
        if done>last:progress(done,total,'frozen_language_prefix_'+str(a.shard));last=done
        time.sleep(20)
    errors=[]
    for c,l,r in children:
        rc=c.wait();l.close()
        if rc:errors.append([r,rc])
    assert not errors,errors
    save(ROOT/'cache/language_inputs'/f'SHARD{a.shard:02d}_COMPLETE.json',dict(status='COMPLETE_FROZEN_LANGUAGE_INPUT_SHARD',shard=a.shard,scenes=total))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['worker','pool']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--limit',type=int,default=0);a=p.parse_args();globals()[a.mode](a)
