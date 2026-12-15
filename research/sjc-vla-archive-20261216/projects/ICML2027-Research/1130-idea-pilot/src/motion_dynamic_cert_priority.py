"""Ranking proposals use model-specific answer probabilities. Student certificates use the declared judge only."""

import hashlib
import numpy as np

from motion_dynamic_cert import GAPS,L_EDGES,W_EDGES,A_EDGES,EPS,sampler,longitudinal_projection
from motion_dynamic_cert_io import TIMES

POLICIES=("C_random","C_split","C_gain","A_prior_C_gain","B_prior_C_gain","A_optimistic","B_optimistic")
WIDE={"C_random","C_split","C_gain","A_prior_C_gain","B_prior_C_gain"}


def centre_hypotheses(paths,speeds):
    # Exact centre-point outcomes for probabilities only. Never used as certificates.
    length=(L_EDGES[1:]+L_EDGES[:-1])/4
    width=(W_EDGES[1:]+W_EDGES[:-1])/4
    l,w=(v.ravel() for v in np.meshgrid(length,width,indexing="ij"))
    a=np.r_[0.,(A_EDGES[:-1]+A_EDGES[1:])/2][:,None]
    shifts=[]
    for v in speeds:
        end=np.divide(-v,a,out=np.full_like(a,np.inf),where=a<0)
        tau=np.minimum(TIMES[None,:],end)
        shifts.append((v*tau+.5*a*tau*tau)[:,:,None])
    out=np.zeros((2,len(paths),len(a),len(l)*len(GAPS)),bool)
    for j,path in enumerate(paths):
        lo,hi,ok=longitudinal_projection(path,l,w,0.)
        for k,s in enumerate(shifts):
            out[k,j]=sampler(lo[None]-s,hi[None]-s,ok[None]).reshape(len(a),-1)
    return out


def ranges(mode):
    return slice(0,1) if mode=="A" else slice(1,None)


def survivors(own,mode):
    s=own[:,ranges(mode)]
    if mode!="C":
        common=s[0]&s[1]
        return np.stack((common,common))
    exists=np.bitwise_or.reduce(s,axis=1)
    return s&(exists[0]&exists[1])[None,None,:]


def counts_point(own,mode,world):
    s=own[:,ranges(mode)]
    if mode!="C":return (s[0]&s[1]).astype(np.int32)
    return s[world].astype(np.int32)*s[1-world].sum(axis=0,dtype=np.int32)[None,:]


class Case:
    def __init__(self,raw_state,centres,representatives):
        self.safe=np.packbits(raw_state<0,axis=-1)
        self.hit=np.packbits(raw_state>0,axis=-1)
        self.raw=raw_state
        self.centres=centres
        self.rep=representatives
        self.entries=sorted({(world,int(representatives[j])) for j in range(2,7) for world in range(2)},
                            key=lambda q:(q[1],q[0]))

    def update_boxes(self,own,world,act,label):
        contradicted=(self.safe if label>0 else self.hit)[world,act]
        own[world]&=~contradicted

    def certificates(self,own,mode,entries):
        live=survivors(own,mode)
        result={}
        for w,j in entries:
            if not np.any(live[w]):continue
            sl=ranges(mode)
            if not np.any(live[w]&~self.safe[w,j,sl]):result[w,j]=-1
            elif not np.any(live[w]&~self.hit[w,j,sl]):result[w,j]=1
        return result

    def elimination(self,own,mode,entries):
        raw=np.unpackbits(own,axis=-1).astype(bool)
        weights=[counts_point(raw,mode,w) for w in range(2)]
        answer={}
        for w,j in entries:
            state=self.raw[w,j,ranges(mode)]
            ns=int(weights[w][state<0].sum());nh=int(weights[w][state>0].sum())
            answer[w,j]=(ns,nh,int(weights[w].sum()))
        return answer

    def probabilities(self,point_live,box_live,mode,entries,split):
        probability={}
        fallback=0
        supports=survivors(box_live,mode)
        weights=[counts_point(point_live,mode,w) for w in range(2)]
        totals=[x.sum() for x in weights]
        if mode!="C" and (not supports.any() or not min(totals)):
            return self.probabilities(point_live,box_live,"C",entries,split)[0],1
        for w,j in entries:
            total=totals[w]
            if total:
                nh=weights[w][self.centres[w,j,ranges(mode)]].sum()
                probability[w,j]=float((nh+.5)/(total+1))
            else:
                ns,nh,c=split[w,j]
                probability[w,j]=(nh+.5*(c-ns-nh))/c if c else .5
        return probability,fallback

    def run(self,case_id,probes,policy,oracle):
        judge="C" if policy in WIDE else policy[0]
        own=np.full(self.safe[:,0].shape,255,dtype=np.uint8)
        point_live=np.ones_like(self.centres[:,0],dtype=bool)
        paid={}
        def apply(w,j,z):
            self.update_boxes(own,w,j,z)
            point_live[w]&=self.centres[w,j] if z>0 else ~self.centres[w,j]
            paid[w,j]=int(z)
        for w in range(2):
            for j in range(2):apply(w,j,probes[w,j])
        visits=[];snapshots=[];trace=[];fb=0;sparse=0
        priority={key:hashlib.sha256(f"dynamic-cert-priority-v2/{case_id}/{key[0]}/{key[1]}".encode()).digest() for key in self.entries}
        for tick in range(5):
            unpaid=[q for q in self.entries if q not in paid]
            cert=self.certificates(own,judge,unpaid)
            pending=[q for q in unpaid if q not in cert]
            snapshots.append(dict(n_paid_targets=len(visits),additional_certificates=len(cert),
                     total_visible_targets=len(visits)+len(cert),unresolved=len(pending),
                     complete_cost=4+len(visits)+len(pending),
                     certificate=[[w,j,z] for (w,j),z in cert.items()],unresolved_keys=pending.copy(),
                     observed=visits.copy(),tight_fallback_steps=fb,sparse_steps=sparse))
            if tick==4:break
            if not pending:continue
            if policy=="C_random":choice=min(pending,key=priority.__getitem__);trace.append({"selected":choice})
            else:
                split=self.elimination(own,judge,pending)
                rank={q:(min(split[q][:2]),sum(split[q][:2])) for q in pending}
                if policy in ("C_split","A_optimistic","B_optimistic"):
                    choice=max(pending,key=rank.__getitem__);trace.append({"selected":choice})
                else:
                    prior=policy[0]
                    prob,back=self.probabilities(point_live,own,prior,pending,split)
                    fb+=back
                    gains={};details={}
                    for q in pending:
                        new=[]
                        for ans in (-1,1):
                            changed=own.copy();self.update_boxes(changed,*q,ans)
                            # Only count other labels; purchasing q costs one in either branch.
                            new.append(len(self.certificates(changed,"C",[i for i in pending if i!=q])))
                        gains[q]=(1-prob[q])*new[0]+prob[q]*new[1]
                        details[q]=(prob[q],*new)
                    sensitive=sum(m!=n for p,m,n in details.values())
                    sparse+=int(sensitive==0)
                    choice=max(pending,key=lambda q:(gains[q],*rank[q]))
                    trace.append({"selected":choice,"expected_certificates":gains[choice],"answer_probability":details[choice][0],
                       "branch_counts":details[choice][1:],"answer_sensitive_candidates":sensitive,
                       "unresolved_count":len(pending),"tight_fallback":bool(back)})
            w,j=choice;value=oracle(w,j)
            if value not in (-1,1):raise ValueError("Illegal oracle response")
            apply(w,j,value);visits.append([w,j,value])
        return {"query_trace":trace,"snapshots":snapshots,"judge":judge}


def make_representatives(paths):
    lookup={};out=[]
    for i,path in enumerate(paths):
        key=np.ascontiguousarray(np.where(path==0,0,path)).tobytes()
        out.append(lookup.setdefault(key,i))
    return np.array(out,dtype=int)
