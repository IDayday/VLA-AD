"""Array-only global repair operators with explicit large-MLP capacity/budget."""
from b13_common import *
import copy


def make_mlp(rank,width,seed,device='cpu'):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model=torch.nn.Sequential(torch.nn.Linear(rank,width),torch.nn.Tanh(),torch.nn.Linear(width,width),
            torch.nn.Tanh(),torch.nn.Linear(width,rank))
        torch.nn.init.zeros_(model[-1].weight);torch.nn.init.zeros_(model[-1].bias)
    return model.to(device)


def gaussian_ot(failed,successful,shrinkage):
    import numpy as np
    f=np.asarray(failed,np.float64);s=np.asarray(successful,np.float64)
    assert f.shape==s.shape and len(f)>1 and shrinkage in [0.01,0.05,0.2]
    def regular(x):
        c=np.cov(x,rowvar=False,ddof=1);c=(c+c.T)*.5
        c=(1-shrinkage)*c+shrinkage*np.trace(c)/c.shape[0]*np.eye(c.shape[0])
        ev,u=np.linalg.eigh(c);return (u*np.maximum(ev,1e-8))@u.T
    def power(c,p):
        ev,u=np.linalg.eigh((c+c.T)*.5)
        floor=max(float(np.max(np.abs(ev)))*1e-14,np.finfo(np.float64).tiny)
        return (u*np.maximum(ev,floor)**p)@u.T
    cf=regular(f);cs=regular(s);half=power(cf,.5);inv=power(cf,-.5)
    A=inv@power(half@cs@half,.5)@inv;A=(A+A.T)*.5
    error=float(np.linalg.norm(A@cf@A.T-cs)/max(np.linalg.norm(cs),1e-300));assert error<1e-8
    return dict(kind='gaussian_ot',failure_mean=f.mean(0),success_mean=s.mean(0),matrix=A,shrinkage=shrinkage,
        eigenvalue_floor=1e-8,covariance_mapping_relative_error=error,failure_condition=float(np.linalg.cond(cf)))


class Training:
    def __init__(self,dataset,D0,width,seed):
        import torch,numpy as np
        from b13_expert_fit import modules
        _,ops=modules();self.mean_X,self.mean,self.scale=ops.standardize(dataset['x'],dataset['weights'])
        self.X=torch.tensor(self.mean_X,dtype=torch.float32);self.Y=torch.tensor(dataset['y']/D0,dtype=torch.float32)
        self.w=torch.tensor(len(self.X)*dataset['weights'],dtype=torch.float32)
        self.D0=float(D0);self.seed=int(seed);self.width=int(width);self.model=make_mlp(self.X.shape[1],width,seed)
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=1e-3,weight_decay=.01)
        self.rng=torch.Generator(device='cpu').manual_seed(seed+1);self.completed=0
        self.parameters=sum(p.numel() for p in self.model.parameters())
        self.identity=hashlib.sha256(self.mean_X.tobytes()+dataset['y'].tobytes()+dataset['weights'].tobytes()+str(D0).encode()).hexdigest()
    def step(self):
        import torch
        ids=torch.randint(len(self.X),(128,),generator=self.rng);self.opt.zero_grad(set_to_none=True)
        loss=((self.model(self.X[ids])-self.Y[ids]).square().mean(1)*self.w[ids]).mean()
        assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
        self.opt.step();self.completed+=1
        return dict(step=self.completed,loss=float(loss.detach()),gradient=float(grad))
    def error(self):
        import torch
        with torch.no_grad():return float(((self.model(self.X)-self.Y).square().mean(1)*self.w).mean())
    def snapshot(self):
        return copy.deepcopy(dict(kind='mlp',model=self.model.state_dict(),optimizer=self.opt.state_dict(),generator=self.rng.get_state(),
            mean=self.mean,scale=self.scale,D0=self.D0,seed=self.seed,width=self.width,hidden_layers=2,
            completed=self.completed,parameters=self.parameters,identity=self.identity))
    def restore(self,saved):
        import numpy as np
        assert saved['identity']==self.identity and saved['width']==self.width and saved['seed']==self.seed
        assert np.array_equal(saved['mean'],self.mean) and np.array_equal(saved['scale'],self.scale)
        self.model.load_state_dict(saved['model']);self.opt.load_state_dict(saved['optimizer']);self.rng.set_state(saved['generator']);self.completed=saved['completed']


def predict(coordinates,operator,network=None):
    import numpy as np,torch
    x=np.asarray(coordinates,np.float64)
    if operator['kind']=='fixed':return np.array(operator['coefficients'],np.float64)
    if operator['kind']=='gaussian_ot':return operator['success_mean']+(x-operator['failure_mean'])@operator['matrix'].T-x
    assert operator['kind']=='mlp' and network is not None
    with torch.no_grad():return network(torch.tensor(((x-operator['mean'])/operator['scale'])[None],dtype=torch.float32))[0].numpy().astype(np.float64)*operator['D0']


def selftest():
    import numpy as np,torch
    torch.set_num_threads(1);rng=np.random.default_rng(2026110501);f=rng.normal(size=(512,48));s=f*np.linspace(.7,1.3,48)+.1
    ot=[gaussian_ot(f,s,v) for v in [.01,.05,.2]]
    degenerate=gaussian_ot(f*1e-6,s*1e-6,.05)
    constant=gaussian_ot(np.zeros((32,48)),np.ones((32,48))*.1,.05)
    X=rng.normal(size=(256,48));Y=.1*np.tanh(X@rng.normal(size=(48,48))/8)
    dataset=dict(x=X,y=Y,weights=np.full(len(X),1/len(X)))
    session=Training(dataset,.2,256,2026110501);before=session.error();events=[]
    for _ in range(300):events.append(session.step())
    after=session.error();assert after<before*.15 and any(row['gradient']>0 for row in events)
    saved=session.snapshot();session.step();restored=Training(dataset,.2,256,2026110501);restored.restore(saved)
    assert restored.completed==300 and abs(restored.error()-after)<1e-12
    a=session.step();b=restored.step()
    # Compare the same next update from the saved state separately.
    one=Training(dataset,.2,256,2026110501);one.restore(saved);reference=one.step()
    assert b==reference
    counts={w:sum(p.numel() for p in make_mlp(48,w,1).parameters()) for w in [256,512]}
    assert counts[256]>8*(48*96+96+96*48+48)
    return dict(status='PASS_B13_K1_MATH_SYNTHETIC_ONLY',time=stamp(),ot_covariance_errors=[r['covariance_mapping_relative_error'] for r in ot],
        low_variance_OT_covariance_error=degenerate['covariance_mapping_relative_error'],constant_OT_covariance_error=constant['covariance_mapping_relative_error'],
        known_function_MSE_before=before,known_function_MSE_after=after,MLP_parameters=counts,
        reference_eight_original_MLP_parameters=8*(48*96+96+96*48+48),exact_saved_optimizer_and_generator_resume=True,
        no_real_fit_or_PDMS=True)
