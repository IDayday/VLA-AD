import sys,os,time,csv,json,gzip,traceback,sqlite3
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'directed19'))
from release import *
import release as rel
import graph
from types import SimpleNamespace as NS
import graph as g
HERE19=Path(__file__).resolve().parent
FULL=HERE19.parent/'full19'
def load19():
    b.loadindex();initialize();lookup()
    for m in g.maps.values():
        file=next((g.lanes.M/m.name).glob('*/map.gpkg'))
        with sqlite3.connect('file:'+str(file)+'?mode=ro&immutable=1',uri=True)as db:
            m.btypes=dict(db.execute('select fid,boundary_type_fid from boundaries'))
        m.widx={int(a):j for j,a in enumerate(m.boundary_fids)}
    print('initialized',time.ctime(),flush=True)
def load_old(i):
    ref,h=b.loc[i];o,n=ref['owner'],ref['name']
    rows=[]
    for grade in ['strict','conditional']:
        f=FULL/grade/o/n[:2]/(n+'.json.gz')
        if not f.exists():continue
        for r in json.loads(gzip.decompress(report.read(f))):
            if r['row']==i:
                assert r['token']==old.rows[i]['token']
                rows.extend(r['labels'])
    return rows
def scan19(i):
    x=scene(int(i));m,j,_=start_map(x.c);allowed=set(map(int,x.c.route_lane_ids))
    adj=sorted(k for k in m.neighbors.get(j,[]) if m.info[k,0] in allowed and m.info[k,0]in m.line)
    left=-1.;side=0
    if 0<=j<m.regular and m.info[j,0]in m.line:
        line=m.line[m.info[j,0]]
        left=line.length-sh.line_locate_point(line,sh.Point(x.o[:2]))
        side=sh.distance(line,sh.Point(x.o[:2]))
    return dict(row=i,token=x.r['token'],log=x.r['log'],city=m.name,speed=float(x.speed),adj=len(adj),sleft=left,offset=side,lane=int(m.info[j,0])if j>=0 else -1)
def survey():
    import glob
    rs=[a for f in sorted((HERE19.parent/'prior17/census').glob('s[0-9][0-9][0-9][0-9].json'))for a in json.load(open(f))]
    assert len(rs)==4096
    ix={r['token']:i for i,r in enumerate(old.rows)}
    import random
    rng=random.Random(190610)
    logs=sorted(set(r['log']for r in old.rows))
    rng.shuffle(logs)
    parts={k:('dev'if j<len(logs)//3 else 'hold')for j,k in enumerate(logs)}
    rng.shuffle(rs)
    req=[ix[r['t']] for r in rs]
    groups={p:[i for i in req if parts[old.rows[i]['log']]==p]for p in ('dev','hold')}
    adj={ix[r['t']]for r in rs if r['adj']}
    for p,l in groups.items():
        (HERE19/(p+'.json')).write_text(json.dumps(l))
    ids=[i for p in ['dev','hold'] for i in groups[p]if i in adj]
    print('targets',len(ids),flush=True)
    with mp.get_context('fork').Pool(5,initializer=init)as pool,open(HERE19/'survey.jsonl','w')as f:
        for k,r in enumerate(pool.imap(scan19,ids)):
            r['split']=parts[r['log']]
            f.write(json.dumps(r)+'\n');f.flush()
            if k%100==0:print(k,time.ctime(),flush=True)
if __name__=='__main__':
    load19();survey()
