"""Isolate official v2 label imports from native DrivoR scoring process."""
from s218_labels_v2 import *
if __name__=='__main__':
 initialize();import numpy as np
 gate=read(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json');assert gate['source']==ref(ROOT/'code/s218_labels_v2.py')
 indices=np.asarray(read(EXTRA/'DSW_LABEL_CASES_V1.json')['indices']);ys=[];ms=[]
 for i in indices:
  _,y,m,_=row_labels(int(i));ys.append(y.mean(1));ms.append(m.all(1))
 out=EXTRA/'engineering/PILOT_LABELS_V1.npz';out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists()
 np.savez(out,indices=indices,labels=np.asarray(ys),valid=np.asarray(ms))
 save(EXTRA/'engineering/PILOT_LABELS_V1.json',dict(status='READY_ENGINEERING_ONLY_TRAIN_EIGHT_CASE_LABELS',
  arrays=ref(out),kernel=gate['source'],official_DSW=ref(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json'),
  engineering_only=True,not_formal_TRAIN_priors=True))
