"""Reuse the archived epoch-59 stop and epoch-60 interior learning-rate check."""
import sys,json
from stats20 import ROOT
import train_g,end59,train_final
def resume(arm):
    assert arm in ('repair','refresh','matched','G3a','G3b','G4a','G4b')
    root=ROOT/'branches'
    if '--after-running' in sys.argv:
        trace=json.loads((root/'train'/arm/'trace.json').read_text())
        assert len(trace)==5985 and trace[-1]['epoch']==59
    end59.main(root,arm)
    if not (root/'final'/arm/'done.json').exists():
        train_final.train(root,arm)
    train_final.expose(root,arm)
if __name__=='__main__':resume(sys.argv[1])
