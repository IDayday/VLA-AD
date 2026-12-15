"""Validate paired pool results before resolving a previous part failure."""
import sys,json
from ingest import ROOT,place,staging,base

def run(name,retry):
    flag=ROOT/'receipts/faults'/(name+'.json')
    case=json.loads(flag.read_text())
    sha=case['shard']
    assert case['name']==name and case['status']!='COMPLETE'
    second=name.rsplit('-',1)[0]+'-'+retry
    done=json.loads((base/'results'/(second+'.json')).read_text())
    if done['status']!='COMPLETE':raise RuntimeError(second+' not complete')
    submission=ROOT/'receipts/submissions'/(second+'.json')
    assert sha in submission.read_text()
    place(sha,json.loads((ROOT/'receipts/extracted'/(sha+'.json')).read_text()),staging())
    audit=ROOT/'receipts/diagnoses'/flag.name
    assert not audit.exists()
    flag.rename(audit)
if __name__=='__main__':run(*sys.argv[1:])
