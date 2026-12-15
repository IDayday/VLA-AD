"""Fresh raw-image DSW smoke and actual graph count; never reads historical features."""
from b22_common_v1 import *
import fcntl,resource

def main():
    setup('cold_DSW')
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    import torch,numpy as np
    from b22_original_v3 import OriginalData,Extractor,allow_projected_conditions
    from transformers import BatchFeature
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=OriginalData();model=Extractor();rows=[];start=time.monotonic();cpu=time.process_time()
    for index in data.meta['indices']['TRAIN'][:2]+data.meta['indices']['TUNE'][:1]:
        row,case,gt=data.one(index,GT=index in data.meta['indices']['TRAIN'])
        out,plans,cost=model.one(case,base=row['population']=='TRAIN')
        other,other_plans,count=model.one(case,base=row['population']=='TRAIN',profile=True)
        assert all(np.array_equal(out[k],other[k]) for k in out)
        plan_difference=float(np.max(np.abs(plans-other_plans))) if plans is not None else 0.
        assert plan_difference<2e-4,('counting_disables_compiler_only',plan_difference)
        folder=ROOT/'engineering/cold_DSW_v4'/row['token'];artifact=npz(folder/'FRESH.npz',**out,**({'GT':gt} if gt is not None else {}),**({'Base_S0':plans} if plans is not None else {}))
        rows.append(dict(index=index,token=row['token'],population=row['population'],artifact=artifact,cost=cost,FLOPs=count,profile_prefix_exact=True,profile_G5_max_error=plan_difference,profile_G5_compiler_disabled_only=True,GT_from_original_scene=gt is not None))
        print('B22_FRESH_RAW_AND_GRAPH_PASS',index,flush=True)
    original={k:v.detach().clone() for k,v in model.head.feature_encoder.state_dict().items()};allow_projected_conditions(model.head)
    assert all(torch.equal(v,model.head.feature_encoder.state_dict()[k]) for k,v in original.items())
    save(ROOT/'acceptance/COLD_DSW_V4.json',dict(status='PASS_B22_FRESH_RAW_PUBLIC_IL_DSW_WITH_GRAPH_COUNTS',time=stamp(),rows=rows,
        GPU_count=1,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        no_historical_conditions_GT_policy_outputs_or_heads_loaded=True,does_not_replace_actual16_gate=True))
    print('B22_COLD_START_DSW_COMPLETE',flush=True)
if __name__=='__main__':main()
