"""Measure how much of a native on-policy update survives projection onto a dense training vocabulary."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from offgrid_certificate import embed
from score_pack import PackedDriveSuprim, digest, label_proxy

def neighbor_values(sites,dist,ind):
    nearest=sites[ind[:,0]]
    values=[nearest]
    for k in (8,32):
        norms=dist[:,:k]
        scale=np.maximum(norms[:,-1:]*.5,1e-8)
        weights=np.exp(-.5*((norms/scale)**2-(norms[:,:1]/scale)**2))
        exact=norms[:,:1]<1e-10
        weights=np.where(exact,norms<1e-10,weights)
        weights/=weights.sum(1,keepdims=True)
        values.append((weights*sites[ind[:,:k]]).sum(1))
    return np.stack(values,axis=-1)

def compute(args):
    source=Path(args.panel);meta=json.loads((source/"complete.json").read_text())
    if meta["population"]!="TRAIN" or meta["purpose"] not in ("primary_generator","transfer_only"):raise ValueError("Only registered TRAIN measurements")
    with np.load(source/"panel.npz") as data:
        n=min(args.limit or meta["scenes"],meta["scenes"])
        load=lambda key:data[key][:n]
        poses=load("poses")[:,:55];tokens=load("tokens");sessions=load("sessions");roles=load("split");corpus_rows=load("corpus_row")
        actual=load("returns_by_protocol")[:,:55];valid=load("symmetric_effective")
        rr=load("realized_radius")[:,1:55].reshape(n,9,3,2).sum(-1)
        dirs=data["axis_basis"].reshape(9,16)/np.sqrt(8)
    bank=PackedDriveSuprim("results/drivesuprim-pack");raw_v1=np.load("results/dawam-v1-pack/TRAIN.npy",mmap_mode="r")
    source_row=np.load("runtime/corpus-raw/TRAIN/label_row.npy",mmap_mode="r")[corpus_rows]
    if not np.array_equal(bank.tokens[source_row],tokens):raise ValueError("Wrong TRAIN reward rows")
    tree=cKDTree(embed(bank.poses_2hz));values=np.empty((n,55,2,3),np.float32)
    near_id=np.empty((n,55),np.int32)
    for start in range(0,n,64):
        stop=min(start+64,n);point=embed(poses[start:stop]);dist,ind=tree.query(point.reshape(-1,32),k=32,workers=args.workers)
        # Sort among exact-distance ties by action ID. If the 32nd distance ties the first,
        # explicitly enumerate every equally close site, regardless of what cKDTree returned.
        tie=dist[:,0]+1e-12>=dist[:,1]
        for j in np.flatnonzero(tie):
            hits=tree.query_ball_point(point.reshape(-1,32)[j],dist[j,0]+1e-12)
            chosen=min(hits);pos=np.flatnonzero(ind[j]==chosen)
            if len(pos):
                t=pos[0];ind[j,0],ind[j,t]=ind[j,t],ind[j,0];dist[j,0],dist[j,t]=dist[j,t],dist[j,0]
            else:ind[j,0]=chosen
        dist=dist.reshape(-1,55,32);ind=ind.reshape(-1,55,32)
        for j,r in enumerate(source_row[start:stop]):
            vals=(raw_v1[r,:,5].astype(np.float32),label_proxy(bank.targets_at("TRAIN",int(r))))
            for v,q in enumerate(vals):values[start+j,:,v]=neighbor_values(q,dist[j],ind[j])
        near_id[start:stop]=ind[...,0]
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    rho=np.asarray(rr,dtype=np.float64)
    same_id=(near_id[:,1:].reshape(n,9,3,2)[...,0]==near_id[:,1:].reshape(n,9,3,2)[...,1])
    arr=out/"measurements.npz"
    np.savez_compressed(arr,tokens=tokens,sessions=sessions,split=roles,basis=dirs,actual=actual,proxy=values,
                        radii_sum=rho,valid=valid,same_site=same_id,nearest_ids=near_id)
    (out/"complete.json").write_text(json.dumps(dict(scope="TRAIN",rows=n,purpose=meta["purpose"],source_panel_sha256=meta["panel_sha256"],modes=["nearest","local_8","local_32"],sha256=digest(arr)),indent=2)+"\n")

def moments(q,proxy,valid,radii,basis):
    n=len(q);vv=valid[:,:8].reshape(n,24);M=vv.sum(1)
    denom=np.maximum(radii[:,:8].reshape(n,24),1e-8)
    dirs=np.repeat(basis[:8],3,axis=0)
    dq=np.diff(q[:,1:49].reshape(n,24,2),axis=2).squeeze(-1)/denom
    dp=np.diff(proxy[:,1:49].reshape(n,24,2),axis=2).squeeze(-1)/denom
    h=dq[:,:,None]*dirs[None];l=dp[:,:,None]*dirs[None]
    total=np.maximum(M,1)
    mu=lambda x:(vv[:,:,None]*x).sum(1)/total[:,None]
    mean_h=mu(h);mean_l=mu(l);hc=h-mean_h[:,None];lc=l-mean_l[:,None]
    avg=lambda v:(v*vv).sum(1)/total
    eh=np.sum(hc*hc,axis=-1);v_h=avg(eh);v_l=avg(np.sum(lc*lc,axis=-1));cov=avg(np.sum(hc*lc,axis=-1))
    active=(abs(dp)>1e-10);f=avg(active);outside=vv&(~active);mass=outside.sum(1)
    mu0=(h*outside[:,:,None]).sum(1)/np.maximum(mass,1)[:,None]
    left=avg(np.sum((h-mu0[:,None])**2,axis=-1)*(~active))
    oracle=np.divide(cov**2,v_l,where=v_l>1e-12,out=np.zeros_like(v_l))
    bound=np.divide(avg(eh*active),1-f,out=np.ones_like(f)*np.inf,where=f<1-1e-12)
    if (oracle>bound+1e-8).any() or (v_h-oracle<left-1e-8).any():raise ValueError("Variance control inequality failed")
    return dict(M=M,v_h=v_h,v_l=v_l,cov=cov,f=f,zero_region_residual=left,oracle_reduction=oracle,
                proxy_gradient_bias_sq=np.sum((mean_h-mean_l)**2,axis=1),true_gradient_squared=np.sum(mean_h**2,axis=1),
                within_active_energy=avg(eh*active),within_zero_energy=avg(eh*~active),variance_bound=bound)

def summarize(args):
    path=args.input/"measurements.npz"
    with np.load(path) as d:
        native,proxy=d["actual"],d["proxy"];valid=d["valid"];radii=d["radii_sum"];basis=d["basis"];groups=d["split"];sessions=d["sessions"]
    target=args.out;target.mkdir(parents=True,exist_ok=False)
    fitted_model=json.loads(args.coefficients.read_text()) if args.coefficients else None
    coeff={};summary={};saved={}
    for v,name in enumerate(["v1","v2"]):
        for m,mname in enumerate(["hard_nearest","soft8","soft32"]):
            key=name+"_"+mname
            a=moments(native[:,:,v],proxy[:,:,v,m],valid,radii,basis)
            for field,val in a.items():saved[key+"_"+field]=val
            M=a["M"];ss=np.minimum(4,M);fac=np.divide(M-ss,ss*np.maximum(M-1,1),out=np.zeros(len(M)),where=ss>0)
            ft=(groups=="TRAIN_FIT")&(M>=2)
            alpha=float(np.sum(fac[ft]*a["cov"][ft])/max(np.sum(fac[ft]*a["v_l"][ft]),1e-15)) if fitted_model is None else fitted_model[key]
            if fitted_model is None and not ft.any():raise ValueError("Transfer evaluation requires frozen fit coefficients")
            coeff[key]=alpha
            for grp in np.unique(groups):
                ok=(groups==grp)&(M>=2);sel=np.flatnonzero(ok)
                if not len(sel):continue
                red=(2*alpha*a["cov"]-alpha**2*a["v_l"])
                base=a["v_h"]*fac
                scalar=lambda x:float(np.mean(x[ok]))
                ratio=lambda x,y:float(np.sum(x[ok])/max(np.sum(y[ok]),1e-15))
                uncertainty={}
                for label,vals in (("crossfit_reduction",red*fac),("native_energy_on_ties",a["within_zero_energy"]*fac)):
                    gs,inverse=np.unique(sessions[ok],return_inverse=True);pn=np.bincount(inverse,weights=vals[ok]);pd=np.bincount(inverse,weights=base[ok]);rng=np.random.default_rng(270754)
                    obs=rng.integers(len(gs),size=(1500,len(gs)));lo,hi=np.quantile(pn[obs].sum(1)/np.maximum(pd[obs].sum(1),1e-15),[.025,.975]);uncertainty[label]=[float(lo),float(hi)]
                summary[key+":"+grp]=dict(scenes=len(sel),sessions=int(len(np.unique(sessions[ok]))),native_label_pairs_per_scene=4,alpha=alpha,
                    mean_valid_directions=scalar(M),fraction_zero_proxy_direction=scalar(1-a["f"]),native_gradient_variance=scalar(base),
                    weighted_fraction_native_variance_energy_on_proxy_ties=ratio(a["within_zero_energy"]*fac,base),
                    fraction_unremovable_by_any_function_of_scalar_proxy_update=ratio(a["zero_region_residual"]*fac,base),
                    oracle_linear_reduction=ratio(a["oracle_reduction"]*fac,base),alpha_one_reduction=ratio((2*a["cov"]-a["v_l"])*fac,base),
                    fit_alpha_reduction=ratio(red*fac,base),proxy_gradient_bias_sq=scalar(a["proxy_gradient_bias_sq"]),native_gradient_squared=scalar(a["true_gradient_squared"]),session_CI95=uncertainty)
    np.savez_compressed(target/"scene-moments.npz",sessions=sessions,groups=groups,**saved)
    (target/"coefficients.json").write_text(json.dumps(coeff,indent=2)+"\n")
    (target/"summary.json").write_text(json.dumps(dict(scope="TRAIN",source=digest(path),form="finite uniform without-replacement update m=min(4,M); crossfit alpha trained only on FIT",rows=summary),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("compute");a.add_argument("--panel",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--limit",type=int);a.add_argument("--workers",type=int,default=3)
    a=sub.add_parser("summarize");a.add_argument("--input",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--coefficients",type=Path)
    args=p.parse_args();(compute if args.mode=="compute" else summarize)(args)
