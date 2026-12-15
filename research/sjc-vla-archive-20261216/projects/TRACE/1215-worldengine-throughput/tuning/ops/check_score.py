from pathlib import Path
import json,pickle,zipfile,sys,time,os
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tuning/candidate/code'))
from verify import scores
import score_stream as s
ver=int(sys.argv[1]);s.setup(ver)
sub='we1215-modelmix-02/ga1/00-lanes3' if ver==1 else 'final-dsw/02-lanes4'
p=next((root/'runs'/sub).glob('260d9e4ad9ef5577/samples.zip'))
d=pickle.loads(zipfile.ZipFile(p).read('context.pkl'))
cost=[]
for i in range(2):
    start=time.monotonic()
    r=[s.score_one(w,y) for w,y in zip(d['windows'],d['run']['plans'],strict=True)]
    err=scores(s.finish([v[0] for v in r]),d['run']['scores'])
    print(ver,i,err,time.monotonic()-start,[round(v[1],4) for v in r],flush=True)
    os.environ.pop('WE_AUDIT_CPU',None)
