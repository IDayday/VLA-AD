from pathlib import Path
import json,hashlib,argparse
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def main(path):
 lib=read(path);base=R/'feedback'/lib['branch']/lib['variant'];K=lib['K'];full=read(base/f'K{K}/merged/v1/L0/COMPLETE.json');fast=read(base/'teacher/COMPLETE.json');a=np.load(fast['teacher_final']['path']);b=np.load(full['teacher_final']['path']);assert np.array_equal(a['indices'],b['indices']) and np.array_equal(a['final_states'],b['final_states']);x=np.load(full['arrays']['delta'],mmap_mode='r');y=np.load(fast['delta_path'],mmap_mode='r');unit=np.load(lib['artifact']['path'])['delta']
 for i in range(0,len(x),512):assert np.array_equal(x[i:i+512],y[i:i+512]) and np.array_equal(x[i],unit)
 markers=[read(base/f'K{K}/formal/workers/rank{r:03d}/COMPLETE.json') for r in range(1024)];assert sum(p['scenes'] for p in markers)==115434;assert len({p['physical_device'] for p in markers})==16;assert all(p['K']==K for p in markers)
 for row in full['rows']:assert row['scenes']=={'TRAIN':85813,'TUNE':17475,'TEST':12146}[row['population']]
 out=base/'SOURCE_ACCEPTANCE.json';assert not out.exists();out.write_text(json.dumps(dict(status='PASS_B16_FULL_FEEDBACK_AND_TEACHER',K=K,scenes=115434,world=1024,library=path,teacher_exact=True,delta_exact=True,all_populations_complete=True,full_feedback=str(base/f'K{K}/merged/v1/L0/COMPLETE.json'),Oracle=full['rows']),indent=2)+'\n');print('B16_LIBRARY_ACCEPTED',lib['variant'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--library',required=True);main(p.parse_args().library)
