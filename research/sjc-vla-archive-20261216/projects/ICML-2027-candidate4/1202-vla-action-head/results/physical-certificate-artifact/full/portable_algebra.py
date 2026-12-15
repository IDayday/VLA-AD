import numpy as np
LD=np.longdouble
THRESHOLD=.15
LOSSES=("all_edge_softplus","hard16_softplus","hard16_regression")


def box():
    distance = 38. * np.arange(1, 9) * .5
    low = np.stack((-distance / 5, -distance / 2, np.full(8, -1.5), np.full(8, -3.)), axis=1)
    high = np.stack((distance / 5, distance / 2, np.full(8, 1.5), np.zeros(8)), axis=1)
    return low.ravel() / np.sqrt(8.), high.ravel() / np.sqrt(8.)

def edges(points, values, winner=False):
    i, j = np.triu_indices(len(values), 1)
    gap = values[i] - values[j]
    keep = np.abs(gap) >= THRESHOLD
    if winner:
        best = int(np.argmax(values))
        keep &= (i == best) | (j == best)
    i, j, gap = i[keep], j[keep], gap[keep]
    left, right = np.where(gap > 0, i, j), np.where(gap > 0, j, i)
    nondegenerate = np.linalg.norm(points[left] - points[right], axis=1) > 1e-9
    return left[nondegenerate], right[nondegenerate], int(np.count_nonzero(~nondegenerate))

def sigmoid(t):
    return np.exp(-np.logaddexp(LD(0),-t))

class Objective:
    """Evaluate the declared convex function and gradient in independent precision."""
    def __init__(self,points,q,kind,hard):
        self.kind=kind
        self.points=np.asarray(points,dtype=float)
        q=np.asarray(q,dtype=float)
        if kind=='all_edge_softplus':
            if hard:
                raise ValueError('All-edge objective may not supply hard indices')
            i,j,_=edges(self.points,q)
        elif kind in LOSSES:
            edgeset=np.asarray(hard,dtype=int)
            if (edgeset.ndim!=2 or edgeset.shape[1]!=2 or np.any(edgeset<0)
                    or np.any(edgeset>=len(q)) or np.any(edgeset[:,0]>=edgeset[:,1])
                    or len(set(map(tuple,edgeset)))!=len(edgeset)):
                raise ValueError('Hard proof must preserve actual original i<j edges')
            i,j=edgeset.T
        else:
            raise ValueError(kind)
        xyz=self.points.astype(LD)
        self.delta=q.astype(LD)[i]-q.astype(LD)[j]
        diff=xyz[i]-xyz[j]
        norm=np.sqrt((diff*diff).sum(1))
        if kind!='all_edge_softplus':
            norm=np.maximum(norm,LD('.03'))
        self.h=diff/norm[:,None]
        self.m=(self.h*((xyz[i]+xyz[j])*.5)).sum(1)
        self.lo,self.hi=(np.asarray(v,dtype=LD) for v in box())
        self.scale=max(np.max(abs(self.lo)),np.max(abs(self.hi)))

    def box_feasible(self,z):
        return z.shape==(32,) and np.isfinite(z).all() and np.all(z>=self.lo) and np.all(z<=self.hi)

    def fn(self,p,grad=False):
        x=np.asarray(p,dtype=LD)
        if not len(self.delta):
            return (LD(0),np.zeros(32,dtype=LD)) if grad else np.zeros(x.shape[:-1],dtype=LD)
        s=self.m-x@self.h.T
        if self.kind=='hard16_regression':
            arg=-s-LD('.75')*self.delta
            ae=abs(arg)
            val=np.where(ae<LD('.25'),2*arg**2,ae-LD('.125'))
            target=sigmoid(self.delta/LD('.15'))
            logits=-s/LD('.1125')
            val=val+LD('.25')*((1-target)*np.logaddexp(0,logits)+target*np.logaddexp(0,-logits))
            if grad:
                ds=-np.clip(arg/LD('.25'),-1,1)-LD('.25')/LD('.1125')*(sigmoid(logits)-target)
        else:
            signed=np.sign(self.delta)
            v=signed*s/LD('.25')
            val=abs(self.delta)*np.logaddexp(0,v)/np.log(LD(2))
            if grad:
                ds=self.delta/(LD('.25')*np.log(LD(2)))*sigmoid(v)
        value=val.mean(axis=-1)
        if grad:
            return value,-(ds[:,None]*self.h).mean(0)
        return value

VEL = tuple((LD(x)/5,LD(y)/5) for x,y in ((5,0),(-5,0),(0,5),(0,-5),
    (3,4),(3,-4),(-3,4),(-3,-4),(4,3),(4,-3),(-4,3),(-4,-3)))

def expanded_box():
    lo,hi = [a.copy() for a in box()]
    for _ in range(8):
        lo=np.nextafter(lo,-np.inf)
        hi=np.nextafter(hi,np.inf)
    return lo.astype(LD),hi.astype(LD)

def physical_system(initial):
    # Homogeneous affine forms in the original 32 coordinates, constant in entry 32.
    unit = np.eye(33,dtype=LD)
    constant = unit[32]
    sqrt8 = np.sqrt(LD(8))
    origin = constant*0
    previous_x,previous_y = origin,origin
    previous_cos,previous_sin = constant,origin
    v = LD(min(35,max(0,initial)))
    v_lo,v_hi = v,v
    heading_so_far = LD(0)
    sides = []
    for t in range(1,9):
        k=4*(t-1)
        x,y = unit[k]*5*sqrt8,unit[k+1]*2*sqrt8
        sin = unit[k+2]*sqrt8/LD('1.5')
        cos = constant+unit[k+3]*sqrt8/LD('1.5')
        dx,dy = x-previous_x,y-previous_y
        cur_low,cur_high = max(LD(0),v-3*t),min(LD(38),v+3*t)
        lower,upper=(v_lo+cur_low)/4,(v_hi+cur_high)/4
        turn=min(LD('.8'),LD('.44')*upper)
        mid=heading_so_far+turn/2
        center,radius=(lower+upper)/2,(upper-lower)/2
        for a,b in VEL:
            sides.append(a*dx+b*dy-upper*constant)
        for a,b in VEL:
            sides.append(a*cos+b*sin-constant)
        for a,b in VEL:
            sides.append(a*(cos-previous_cos)+b*(sin-previous_sin)-turn*constant)
        sides += [dy-upper*min(LD(1),mid)*constant,-dy-upper*min(LD(1),mid)*constant]
        forward=1-mid**2/2
        if forward>0:
            sides.append(-dx+lower*forward*constant)
        for a,b in VEL:
            sides.append(a*(dx-center*cos)+b*(dy-center*sin)-(radius+center*turn/2)*constant)
        previous_x,previous_y,previous_cos,previous_sin=x,y,cos,sin
        heading_so_far+=turn
        v_lo,v_hi=cur_low,cur_high
    forms=np.stack(sides)
    a=forms[:,:32];b=-forms[:,32]
    scale=max(np.max(abs(t)) for t in box())
    b += LD(2)**-36*(1+abs(b)+LD(scale)*abs(a).sum(axis=1))
    return a,b

def multipliers(ids, values, n, excluded=None):
    if (len(ids)!=len(values) or len(set(ids))!=len(ids) or
            any(type(i) is not int or i not in range(n) or i==excluded for i in ids)):
        raise ValueError('Unbound sparse multiplier index')
    v=np.asarray(values,dtype=LD)
    if v.shape!=(len(ids),) or not np.isfinite(v).all() or np.any(v<0):
        raise ValueError('Invalid nonnegative dual witness')
    return v

def verified_bound(obj, index, proof, phys, prior=False):
    mode=proof.get('type','tangent')
    is_empty=mode=='empty'
    cell_ids=proof['gamma_ids']
    weight=multipliers(cell_ids,proof['gamma'],len(obj.points),index)
    phys_ids=proof.get('physical_ids',[])
    physical=multipliers(phys_ids,proof.get('physical',[]),len(phys[1]))
    if prior and phys_ids:
        raise ValueError('A wide-box comparison used tighter physics')
    low,high=expanded_box()
    if is_empty:
        if proof['tangent'] is not None:
            raise ValueError('Empty-cell witness must be independent of the objective')
        f=LD(0);g=np.zeros(32,dtype=LD);constant=LD(0)
    else:
        point=np.asarray(proof['tangent'],dtype=LD)
        if point.shape!=(32,) or not np.isfinite(point).all():
            raise ValueError('Invalid point for the smooth first-order lower bound')
        f,g=obj.fn(point,grad=True)
        constant=f-np.dot(g,point)
    tilt=g.copy(); scale=LD(max(np.max(abs(x)) for x in box()))
    cost=LD(0)
    if cell_ids:
        x=obj.points[index].astype(LD);r=obj.points[cell_ids].astype(LD)
        differences=x-r
        lengths=np.sqrt(np.sum(differences**2,axis=1))
        nonzero=lengths>0
        h=differences[nonzero]/lengths[nonzero,None]
        b=(h*(x+r[nonzero])).sum(axis=1)/2
        w=weight[nonzero]
        tilt-=w@h;constant+=w@b
        cost+=w@(1+abs(b)+scale*abs(h).sum(axis=1))
    if phys_ids:
        a=phys[0][phys_ids];b=phys[1][phys_ids]
        tilt+=physical@a;constant-=physical@b
        cost+=physical@(1+abs(b)+scale*abs(a).sum(axis=1))
    raw=constant+np.minimum(tilt*low,tilt*high).sum()
    if prior:
        margin=LD('1e-8')*(1+abs(f)+scale*(1+weight.sum()+abs(g).sum()))
    else:
        margin=LD('1e-8')*(1+abs(f)+scale*(1+abs(g).sum())+cost)
    bound=raw-margin
    if not is_empty:
        bound=max(LD(0),bound)
    return bound
