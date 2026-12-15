"""Score ten independent probes per event before scaling up."""
from common import *
from collections import defaultdict
from itertools import zip_longest
from deficit_windows import nearest
from bisect import insort
def main():
    old=defaultdict(list)
    for r in lines(ROOT/'reuse.jsonl'):old[r['event']['kind']].append(r)
    def load(kind,c):
        p=ROOT/kind/(c+'.jsonl')
        return list(lines(p)) if p.exists() else []
    out=[];idx=defaultdict(list)
    counts=Counter()
    for c in ORDER:
        fresh=load('edits',c)
        real=load('real',c)
        existing=old[c]
        primary=real if GROUP[c]==4 else fresh if fresh else existing
        if GROUP[c]!=4:real=[dict(r,allow_relabel=True) for r in real]
        pools=[primary]+([existing] if primary is not existing else [])+([real] if GROUP[c]==3 and real else [])
        for band in zip_longest(*pools):
            for r in band:
                if not r or counts[c]>=10:continue
                if nearest(idx[r['session']],r['t0_us'])<7e6:continue
                insort(idx[r['session']],r['t0_us'])
                out.append(r);counts[c]+=1
            if counts[c]==10:break
    if len(out)!=280:raise ValueError(counts)
    emit(ROOT/'pilot.jsonl',out)
    print(len(out),Counter(r['stage3_source'] for r in out),flush=True)
if __name__=='__main__':main()
