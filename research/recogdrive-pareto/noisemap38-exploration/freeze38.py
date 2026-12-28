"""R38 frozen conditional retries. Only the model decodes trajectories.
The VJP probes are controls, never passed to ordinary policy gradients.
"""
import sys
import time
import numpy as np
from calibrate38 import root, load, dose

BASE = ("I","I2","H","H2","K3","K4","K5","OU35","OU70","X","HA")
DIRECTED = ("D","Dsmall","Dbig","Random","Wrong","Tilt","Reflect","Target","RandTarget","WrongTarget","Half","HalfRand")
ARMS = BASE + DIRECTED
SEED = 380419

def location(model, row):
    return root()/f"private/frozen/{model}/{int(row)}.npz"

def draws(row):
    rng = np.random.default_rng([SEED,int(row)])
    tape = rng.standard_normal((2,10,6,8,3)).astype("f")
    axis = rng.standard_normal((10,8,3))
    axis /= np.linalg.norm(axis,axis=(1,2),keepdims=True)
    return tape, axis.astype("f")

def read_stats(model, row, f, pool):
    from comfort38 import score_comfort
    if not len(f["picks"]) or not (f["kind"]=="comfort").any():
        return None
    path = root()/f"private/comfort/{model}/{row}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as a:
            return {k:a[k] for k in ("severity","peak","sign")}
    return pool.submit(score_comfort,row,f["plan"][f["picks"]])

def comfort_direction(tail, last, symptom, seconds, sign):
    import torch
    from comfort38 import proxy
    with torch.enable_grad():
        b = torch.zeros_like(tail.v4, requires_grad=True)
        plan = tail(tail.v4 + tail.sigma*b, last)
        risk = proxy(plan, symptom, seconds, sign)
        grad, = torch.autograd.grad(-risk.sum(), b)
        norm = grad.flatten(1).norm(dim=1)
    if not torch.isfinite(norm).all().item():
        raise FloatingPointError("comfort VJP")
    return grad/norm.clamp_min(1e-10)[:,None,None], norm, risk.detach()

def generate(agent, row, f, stats, beta, part):
    import torch
    from feed32 import sample_input
    from physical36 import r28_tail, _step
    from sharing import bind
    from recover37 import ReplayTail, probe
    from comfort38 import proxy
    x = sample_input(row)
    h = agent.action_head
    device = x["last_hidden_state"].device
    def tensor(v, dtype=torch.float32):
        return torch.as_tensor(v,dtype=dtype,device=device)
    def cpu(v):
        return v.detach().cpu().numpy()
    pick = f["picks"]
    n = len(pick)
    ids = np.arange(n)
    req = f["z"][pick]
    alt = f["z"][np.where(pick<5,5,0)]
    z = tensor(req,torch.long)
    c = tensor(f["chain"][pick])
    tape, axis = draws(row)
    a,b = tensor(tape[:,pick]).unbind(0)
    times, plans, index, labels, codes, shifts, risks = {}, [], [], [], [], [], []
    def begin():
        torch.cuda.synchronize()
        return time.monotonic()
    def end(tag,start):
        torch.cuda.synchronize()
        times[tag] = time.monotonic()-start
    def add(tag,ii,y,radius=0.,risk=None):
        if not len(ii):
            return
        plans.append(cpu(y))
        index.extend(ii)
        labels.extend([ARMS.index(tag)]*len(ii))
        codes.extend((alt if tag=="X" else req)[ii])
        shifts.extend(np.broadcast_to(radius,len(ii)))
        risks.extend(cpu(risk) if risk is not None else np.zeros(len(ii)))
    valid = np.zeros(n,bool)
    gain, origin = np.zeros(n), np.zeros(n)
    sym = np.full(n,-1,int)
    severity = np.zeros((n,6))
    with torch.no_grad():
        for tag,noise,query in (("I",a,z),("I2",b,z),("X",a,tensor(alt,torch.long))):
            t = begin()
            path = r28_tail(h,x,query[None],noise[None,:,:4])
            add(tag,ids,path.rollout(noise[:,4],noise[:,5])[1])
            end(tag,t)
        t = begin()
        tail = ReplayTail(h,x,z,c)
        def fresh(u,v):
            return tail(tail.mu+tail.sigma*u,v)
        add("H",ids,fresh(a[:,4],a[:,5]))
        end("H",t)
        t = begin()
        add("H2",ids,fresh(b[:,4],b[:,5]))
        end("H_reuse",t)
        # Conditional Gaussian antithetic. Both marginals are genuine H.
        add("HA",ids,fresh(-a[:,4],-a[:,5]))
        with bind(z):
            fifth = _step(h,tail.context,tail.v4,4)
            e5 = (tail.v5-fifth.loc)/fifth.scale
            e4 = (tail.v4-tail.mu)/tail.sigma
        add("K5",ids,tail(tail.v4,a[:,5]))
        add("K4",ids,fresh(a[:,4],e5))
        for tag,s in (("OU35",.35),("OU70",.70)):
            r = (1.-s*s)**.5
            add(tag,ids,fresh(r*e4+s*a[:,4],r*e5+s*a[:,5]))
        t = begin()
        with bind(z):
            third = _step(h,tail.context,c[:,2],2)
            v3 = third.loc + third.scale*a[:,3]
            fourth = _step(h,tail.context,v3,3)
        add("K3",ids,tail(fourth.loc+fourth.scale*a[:,4],a[:,5]))
        end("K3",t)
        # Primary cause only. Count unsolved/zero-gradient roots explicitly.
        for is_comfort in (False,True):
            eligible = np.flatnonzero(f["kind"]=="comfort" if is_comfort else f["valid"])
            if not len(eligible):
                continue
            t = begin()
            ix = tensor(eligible,torch.long)
            sub = ReplayTail(h,x,z[ix],c[ix])
            if is_comfort:
                with bind(sub.requests):
                    law = _step(h,sub.context,sub.v4,4)
                    last = (sub.v5-law.loc)/law.scale
                severity[eligible] = stats["severity"][eligible]
                sym[eligible] = severity[eligible].argmax(1)
                j = tensor(sym[eligible],torch.long)
                sec = tensor(stats["peak"][eligible,sym[eligible]])
                sign = tensor(stats["sign"][eligible,sym[eligible]])
                d,g,base = comfort_direction(sub,last,j,sec,sign)
                w,wg,_ = comfort_direction(sub,last,j,torch.where(sec<=2,sec+2,sec-2),sign)
                ok, wok = cpu(g>1e-8),cpu(wg>1e-8)
                gain[eligible], origin[eligible] = cpu(g),cpu(base)
            else:
                last,p,w0 = probe(sub,tensor(f["time"][eligible]),tensor(f["normal"][eligible]),float(f["yaw"]))
                d,w,ok,wok = p.direction,w0.direction,cpu(p.valid),cpu(w0.valid)
                gain[eligible] = cpu(p.gain)
            end("vjp_comfort" if is_comfort else "vjp_geo",t)
            valid[eligible] = ok
            if not ok.any():
                continue
            v = tensor(axis[pick[eligible]])
            def local(tag,step,rad,mask=ok):
                if not mask.any():
                    return
                y = sub(sub.v4+sub.sigma*step,last)
                keep = tensor(mask,torch.bool)
                risk = proxy(y,j,sec,sign)[keep] if is_comfort else None
                add(tag,eligible[mask],y[keep],np.broadcast_to(rad,len(mask))[mask],risk)
            t = begin()
            local("D",d,1.)
            end("dose_comfort" if is_comfort else "dose_geo",t)
            local("Dsmall",d*.5,.5)
            local("Dbig",d*2.,2.)
            local("Random",v,1.)
            local("Wrong",w,1.,ok&wok)
            if not is_comfort:
                radius = dose(f["kind"][eligible],gain[eligible],beta,part)
                s = tensor(radius)[:,None,None]
                local("Target",d*s,radius)
                local("RandTarget",v*s,radius)
                local("WrongTarget",w*s,radius,ok&wok)
            u = a[ix,4]
            # Reflection around a fixed hyperplane through zero, NOT the old noise.
            reflected = u - 2*(u*d).sum((1,2),keepdim=True)*d
            variants = [("Reflect",reflected),("Tilt",u+d)]
            if is_comfort:
                from guide38 import coins,tilt
                sides, random = coins([row],10)
                coin = tensor(sides[0,pick[eligible]],torch.bool)
                live = tensor(ok,torch.bool)
                for key,vec in (("Half",d),("HalfRand",tensor(random[0,pick[eligible]]))):
                    variants.append((key,tilt(u,vec,coin,live)[0]))
            for tag,step in variants:
                y = sub(sub.mu+sub.sigma*step,a[ix,5])
                keep = tensor(ok,torch.bool)
                add(tag,eligible[ok],y[keep])
    return dict(parent_index=np.array(index,int), arm=np.array(labels,int), request=np.array(codes,int),
        plan=np.concatenate(plans), valid=valid, gain=gain, radius=np.array(shifts),
        pred_risk=np.array(risks), base_risk=origin, symptom=sym, severity=severity,
        timers=np.array(list(times)), elapsed=np.array(list(times.values())))

def simulate(row,plans):
    from comfort38 import score_comfort
    started = time.monotonic()
    y, boxes, stats = score_comfort(row, plans)
    return y,boxes,stats["severity"],time.monotonic()-started

def run(model,part,shard,workers):
    from panel36 import read, task_rows
    from engine34 import cpu_pool, save_array
    from io32 import retry_io
    rows = task_rows(read(),part,shard)[0]
    todo = [int(r) for r in rows if not location(model,r).exists()]
    if not todo:
        return
    import torch, train32
    from runner36 import load_agent
    from calibrate38 import calibrate
    if torch.cuda.device_count()!=1:
        raise RuntimeError("one visible accelerator per worker")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Independent of CPU queue. Calibration only consumes historic cal records.
    (root()/"private").mkdir(parents=True,exist_ok=True)
    fit = root()/("private/fit-"+model+".npz")
    if not fit.exists():
        import fcntl
        with (root()/"private"/("fit-"+model+".lock")).open("a") as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            if not fit.exists():
                calibrate(model)
    with np.load(fit,allow_pickle=False) as g:
        beta = g["beta"]
    agent = load_agent(model)
    with cpu_pool(workers) as pool, train32.execution_context(agent.action_head,{}):
        for off in range(0,len(todo),workers):
            if (root()/"YIELD").exists():
                return 75
            batch,leaves = [],[]
            for r in todo[off:off+workers]:
                f = load(model,r)
                if len(f["picks"]):
                    batch.append((r,f,read_stats(model,r,f,pool)))
                else:
                    save_array(location(model,r),empty=True)
            for r,f,stats in batch:
                replay = stats is not None and not isinstance(stats,dict)
                data = generate(agent,r,f,stats.result()[2] if replay else stats,beta,part)
                data["extra_rescore"] = len(f["picks"]) if replay else 0
                leaves.append((r,data,pool.submit(simulate,r,data["plan"])))
            for r,data,job in leaves:
                data["scores"],data["boxes"],data["child_severity"],data["sim_seconds"] = job.result()
                retry_io(lambda:save_array(location(model,r),**data))

if __name__=="__main__":
    sys.exit(run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])))
