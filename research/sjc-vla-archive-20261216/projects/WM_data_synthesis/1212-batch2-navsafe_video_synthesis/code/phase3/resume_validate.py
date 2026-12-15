"""Exercise partial-camera reuse without starting inference or changing committed videos."""
from common import *
from render_episode import verify_camera
import resume_rank,resume_node

class MissingRequiredCamera(RuntimeError):pass

def main():
    root=ROOT/'dlc-run/resume-20261213'
    pending=list(lines(root/'pending.jsonl'))
    tested=[];seen=set()
    for ep in pending:
        old=ep.get('resume_run')
        if not old or old in seen:continue
        seen.add(old);old=Path(old)
        saved=[old/'rendered'/(r['sample_id']+s) for r in ep['cameras']
               for s in ['.json','.mp4'] if (old/'rendered'/(r['sample_id']+s)).exists()]
        before={str(p):digest(p) for p in saved}
        skipped=[]
        def infer(manifest,output,steps,seed):
            for row in lines(manifest):
                if not (output/(row['sample_id']+'.json')).is_file():
                    raise MissingRequiredCamera(row['sample_id'])
                verify_camera(output,row['sample_id'],digest(manifest),seed,steps)
                skipped.append(row['sample_id'])
        try:resume_rank.route(ep,root/'reuse-test/rendered',1212,30,infer)
        except MissingRequiredCamera as error:missing=str(error)
        else:raise ValueError('Expected an incomplete episode')
        if not skipped:raise ValueError('No checkpointed camera reused')
        if before!={str(p):digest(p) for p in saved}:raise ValueError('Committed video or receipt changed')
        tested.append(dict(sample_id=ep['sample_id'],skipped=skipped,missing=missing,committed_unchanged=True))
    if len(tested)!=2:raise ValueError('Expected partial episodes from both original shards')
    captured=[]
    resume_node.native=lambda command,*args,**kwargs:captured.append((command,kwargs))
    resume_node.spawn(['bash','code/run.sh','render_shard','manifest','rendered'],env={'CUDA_VISIBLE_DEVICES':'9'})
    if captured!=[(['bash','code/phase3/resume_rank.sh','manifest','rendered'],{'env':{'CUDA_VISIBLE_DEVICES':'9'}})]:
        raise ValueError('Rank entry or assigned device changed')
    save_json(root/'reuse-validation.json',dict(status='PASS',inference_called=False,tested=tested))
    print('REUSE_VALIDATION_PASS',len(tested))
if __name__=='__main__':main()
