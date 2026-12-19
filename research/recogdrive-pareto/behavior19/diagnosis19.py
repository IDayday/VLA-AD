from planner19 import *
def trial(i):
    x=scene(i);r=corridor(x);x.official(original(x));obstacles(x)
    p,t=proposals(x,r);t=np.asarray(t);ok=valid(x,p);p=p[ok];t=t[ok]
    if not len(p):return []
    z,raw,met=x.batch(p);pl=plan_dynamics(x,p);mask,_,gap=screen(x,p,z,raw)
    res=[]
    for j in range(len(z)):
        if t[j] not in ('offset','excursion'):continue
        u=dict(i=i,v=x.speed,prior=t[j],mask=int(mask[j]),d0=abs(r.d0))
        u['maxerr']=np.linalg.norm(pl[j,:,:2]-z[j,:,:2],axis=1).max()
        for name,q in [('p',pl[j]),('e',z[j])]:
            pos=sh.points(q[:,:2]);d=sh.distance(r.line,pos)
            u[name+'sig']=family(signature(r,q),r)or '-';u[name+'peak']=d.max();u[name+'end']=d[-1]
            u[name+'t']=int(d.argmax());u[name+'rem']=d[-6:].max()
            u[name+'other']=max([sum(sh.contains(r.m.inner[k],pos)) for k in r.adj])
        res.append(u)
    return res
def main():
    load19()
    jobs=[r['row']for r in map(json.loads,open(HERE19/'survey.jsonl')) if r['split']=='dev' and r['adj']>0 and r['speed']>=4 and r['sleft']>=r['speed']*3+2]
    with mp.get_context('fork').Pool(4,initializer=init) as pool:
        a=pd.DataFrame([q for u in pool.map(trial,jobs[:72])for q in u]);a.to_csv('diag.csv',index=False)
    z=a[a['mask']==0];print(z.groupby(['prior','psig','esig']).size())
    print(z.groupby('prior').median(numeric_only=True).round(2).T)
if __name__=='__main__':main()
