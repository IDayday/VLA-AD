"""16-device supervised Super VQA, with an in-process barrier for matching the DSW probe."""
import os
import subprocess
import time
from cohort import REC, WORK, lines, read, save, progress, digest


def run():
    folder=WORK/'super-riders'
    folder.mkdir(exist_ok=False)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices)==len(set(devices))==16
    rows=lines(WORK/'super-riders.jsonl')
    expected=read(REC/'super.json')['answers'][:12]
    assert [x['sample_id'] for x in expected]==[r['sample_id'] for r in rows[:12]]
    start=time.monotonic()
    jobs=[]
    paths=[]
    progress(0,16,'super-pilot')
    for i,device in enumerate(devices):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,HF_HUB_DISABLE_PROGRESS_BARS='1')
        with (folder/f'{i:02}.log').open('w') as log:
            jobs.append(subprocess.Popen(['bash','code/phase4/run.sh','super_probe','--rank',str(i)],
                                         stdout=log,stderr=subprocess.STDOUT,env=env))
        paths.append(folder/f'{i:02}.json')
    passed=False
    while any(job.poll() is None for job in jobs):
        time.sleep(5)
        if any(job.poll() not in (None,0) for job in jobs):
            save(folder/'abort.json',dict(reason='rank failure'))
            continue
        if not passed:
            ready=sum(p.exists() for p in paths)
            progress(ready,16,'super-pilot')
            if ready<16:
                continue
            pilot=[read(p)['answers'][0] for p in paths]
            assert [a['sample_id'] for a in pilot]==[a['sample_id'] for a in rows[:16]]
            matched=sum(a['answer']==b['answer'] for a,b in zip(pilot[:12],expected,strict=True))
            evidence=dict(matched=matched,compared=12,seconds=time.monotonic()-start)
            if matched!=12:
                save(folder/'abort.json',evidence)
                continue
            save(folder/'passed.json',evidence)
            passed=True
        progress(sum(len(read(p)['answers']) for p in paths),len(rows),'super-riders')
    codes=[j.wait() for j in jobs]
    if any(codes) or not passed:
        raise RuntimeError(codes)
    result=[read(p) for p in paths]
    answers={v['sample_id']:v for r in result for v in r['answers']}
    assert len(answers)==len(rows)==sum(len(r['answers']) for r in result)
    save(WORK/'super-out.jsonl',[answers[r['sample_id']] for r in rows])
    save(REC/'super-out.json',dict(n=len(answers),elapsed=time.monotonic()-start,
         pilot=read(folder/'passed.json'),peak_mib=max(r['peak_mib'] for r in result),
         sha256=digest(WORK/'super-out.jsonl')))
    progress(len(rows),len(rows),'super-riders')


if __name__=='__main__':
    run()
