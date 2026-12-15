"""Collect the full 16-card trial and prepare its independent visual review."""
import subprocess,argparse
from common import *
from batch_edits import check_episode
from camera import sha
DEPLOY=ROOT/'dlc-run'
def run(*args):
    subprocess.run(['bash','code/run.sh',*map(str,args)],cwd=TASK,check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--finish',action='store_true');a=p.parse_args()
    trial=DEPLOY/'smoke'
    plan=read(trial/'plan.json');node,=plan['nodes']
    manifest=list(lines(node['manifest']))
    complete=read(Path(node['run'])/'complete.json')
    if complete['status']!='PASS' or complete['cards']!=16 or complete['manifest_sha256']!=node['sha256']:
        raise ValueError('Incomplete 16-card trial')
    for ep in manifest:check_episode(ep,Path(node['run']),plan)
    if not a.finish:
        if not (trial/'loader.json').exists():run('batch_edits','collect',trial/'plan.json','--package','--workers',3)
        if not (trial/'semantic.json').exists():run('phase3/semantic_check',trial/'labels.json',trial/'collected',trial/'semantic.json','--threads',5)
        semantic=read(trial/'semantic.json')
        print('TRIAL',semantic['counts'])
        for row in semantic['items']:
            print(row['sample_id'],row['status'],[(x['track'],x.get('top'),x['flag']) for x in row['actors']])
        return
    visual=read(trial/'visual.json')
    overrides={r['sample_id']:r for r in visual['items']}
    if len(overrides)!=len(manifest) or set(overrides)!={r['sample_id'] for r in manifest}:raise ValueError('Incomplete visual verdict')
    failures=[]
    for ep in manifest:
        proof=overrides[ep['sample_id']]
        if proof['status'] not in ['PASS','RETRY_IN_FORMAL'] or not proof['reason'] or sha(trial/'review'/(ep['sample_id']+'.jpg'))!=proof['montage_sha256']:
            raise ValueError('Trial visual failure '+ep['sample_id'])
        if proof['status']=='RETRY_IN_FORMAL':failures.append(ep['sample_id'])
    if failures:
        revised=read(DEPLOY/'revision.json')
        if sorted(failures)!=sorted(revised['retry']) or len(failures)>2:
            raise ValueError('Systematic content failure needs more diagnosis')
        spec=read(Path(read(DEPLOY/'schedule.json')['formal_plan']))
        formal={r['sample_id'] for node in spec['nodes'] for r in lines(node['manifest'])}
        if not set(failures)<=formal:raise ValueError('Discarded trial was not rescheduled')
    labels=read(trial/'labels.json')
    if len(labels)!=16 or read(trial/'train/index/assembly.json')['accepted']!=16 or read(trial/'loader.json')['count']!=16:
        raise ValueError('Training contract')
    streams=trial/'train/streams'
    from demo_receipt import probe
    summaries={}
    for ep in manifest:
        files=list((streams/ep['sample_id']).glob('*.mp4'))
        if len(files)!=6:raise ValueError('Missing camera stream')
        summaries[ep['sample_id']]={file.stem:probe(file) for file in files}
    if sum(len(e['cameras']) for e in manifest)!=32:raise ValueError('Insufficient physical camera test')
    record=dict(status='PASS',gpus=16,episodes=16,physical_cameras=32,streams=96,steps=30,seed=1212,
         retained=16-len(failures),excluded=failures,retry_in_formal=failures,
         source_sha256=node['sha256'],semantic=read(trial/'semantic.json')['counts'],visual=visual,
         training_loader=read(trial/'loader.json'),probe='full video coverage plus four causal training observations',
         clips=summaries,full_generation_ready=True,not_a_claim_of_navsafe_gain=True)
    save_json(REC/'dlc-smoke-quality.json',record)
    print('DLC_SMOKE_PASS',16,32,96)
if __name__=='__main__':main()

