"""Exact modular rank certificates and outward interval kinematic replay."""
from fractions import Fraction
import hashlib
import math

from mpmath import iv
from mpmath.libmp import from_float, mpf_cmp, round_ceiling, round_floor, to_float
import numpy as np


PRIMES=(2305843009213693951,2147483647)
INTERVAL_DPS=55
DIRECTIONS=((1,0,1),(-1,0,1),(0,1,1),(0,-1,1),
            *((sx*a,sy*b,5) for a,b in ((3,4),(4,3)) for sx in (1,-1) for sy in (1,-1)))
ARITHMETIC_GUARD=Fraction(1,2**36)


def fp32_bits(values):
    return np.ascontiguousarray(values,dtype="<f4").view("<u4")


def residue(x, prime):
    n,d=float(x).as_integer_ratio()
    if d & (d-1):
        raise ValueError("Expected a finite dyadic FP32 input constant")
    return (n%prime)*pow(d,-1,prime)%prime


def modular_minor(matrix,prime):
    """Select pivot columns over the exact prime field, independently of numerical rank."""
    mat=[[residue(x,prime) for x in line] for line in matrix]
    pcols=[]
    rank=0
    for col in range(len(mat[0])):
        k=next((i for i in range(rank,len(mat)) if mat[i][col]),None)
        if k is None:
            continue
        mat[rank],mat[k]=mat[k],mat[rank]
        inv=pow(mat[rank][col],-1,prime)
        for i in range(rank+1,len(mat)):
            if mat[i][col]:
                ratio=mat[i][col]*inv%prime
                mat[i]=[(a-ratio*b)%prime for a,b in zip(mat[i],mat[rank],strict=True)]
        pcols.append(col)
        rank+=1
        if rank==len(mat):
            break
    return pcols


def determinant(matrix,prime):
    """Exact determinant over the tested odd prime for a single 8 by 8 minor."""
    a=[[residue(x,prime) for x in row] for row in matrix]
    coef=1
    for i in range(len(a)):
        k=next((j for j in range(i,len(a)) if a[j][i]),None)
        if k is None:
            return 0
        if k!=i:
            a[i],a[k]=a[k],a[i]
            coef=-coef
        pivot=a[i][i]
        coef=coef*pivot%prime
        recip=pow(pivot,-1,prime)
        for j in range(i+1,len(a)):
            ratio=a[j][i]*recip%prime
            a[j]=[(v-ratio*w)%prime for v,w in zip(a[j],a[i],strict=True)]
    return coef%prime


def rank_proof(augmented):
    a=np.asarray(augmented)
    if a.shape!=(8,193) or a.dtype!=np.float32 or not np.isfinite(a).all() or not (a[:,-1]==1.).all():
        raise ValueError("Need the exact eight finite archived FP32 rows and an appended constant one")
    digest=hashlib.sha256(fp32_bits(a).tobytes()).hexdigest()
    for p in PRIMES:
        cols=modular_minor(a,p)
        if len(cols)==8:
            minor=a[:,cols]
            det=determinant(minor,p)
            if not det:
                raise ArithmeticError("An exact finite-field pivot minor must have nonzero determinant")
            claim={"proved":True,"prime":p,"columns":cols,"minor_u32":fp32_bits(minor).tolist(),
                   "det_mod_p":det,"H_augmented_f32_sha256":digest}
            verify_rank(a,claim)
            return claim
    return {"proved":False,"primes_tried":list(PRIMES),"H_augmented_f32_sha256":digest}


def verify_rank(augmented,claim):
    if not claim["proved"]:
        return False
    p,columns=claim["prime"],claim["columns"]
    if p not in PRIMES or len(columns)!=8 or len(set(columns))!=8 or any(
            type(i) is not int or not 0<=i<193 for i in columns):
        raise ValueError("Invalid modular proof provenance")
    a=np.asarray(augmented)
    if (a.shape!=(8,193) or a.dtype!=np.float32 or hashlib.sha256(fp32_bits(a).tobytes()).hexdigest()!=claim["H_augmented_f32_sha256"]
            or fp32_bits(a[:,columns]).tolist()!=claim["minor_u32"]):
        raise ValueError("The exact FP32 entries of the rank witness changed")
    proper=determinant(a[:,columns],p)
    if not proper or proper!=claim["det_mod_p"]:
        raise ArithmeticError("The archived modular determinant is zero or corrupted")
    return True


def setup():
    iv.dps=INTERVAL_DPS


def frac(x):
    return iv.mpf(x.numerator)/iv.mpf(x.denominator)


def point(x):
    # Python float describes the exact collected binary32/binary64 value, not its decimal rendering.
    return iv.mpf(float(x))


def r(s):
    # String construction brackets the exact source decimal coefficient at the active precision.
    return iv.mpf(s)


ZERO=0


def lower(x):
    return x._mpi_[0]


def upper(x):
    return x._mpi_[1]


def choose(a,b,take_max):
    def compare(x,y):
        return x if (mpf_cmp(x,y)>=0)==take_max else y
    return iv.make_mpf((compare(lower(a),lower(b)),compare(upper(a),upper(b))))


def clamp(x,lo,hi):
    return choose(choose(x,lo,True),hi,False)


def outward_num(mpf,direction):
    rn=round_floor if direction<0 else round_ceiling
    f=float(to_float(mpf,rnd=rn))
    # Confirm direction against the exact binary value after the binary64 handoff, including zero.
    c=mpf_cmp(from_float(f),mpf)
    if c*direction<0:
        f=math.nextafter(f,-math.inf if direction<0 else math.inf)
    if not math.isfinite(f) or mpf_cmp(from_float(f),mpf)*direction<0:
        raise ArithmeticError("Outward binary64 conversion failed")
    return f


def enclosure(x):
    return [outward_num(lower(x),-1),outward_num(upper(x),1)]


def interval_rows(items):
    bounds=np.asarray([enclosure(x) for x in items],dtype=np.float64)
    return {"lower":bounds[:,0].tolist(),"upper":bounds[:,1].tolist()}


def stable_tanh(x):
    e=iv.exp(2*x)
    return (e-1)/(e+1)


def exact_clip(q,lo,hi):
    return max(lo,min(q,hi))


def v0_fraction(aux):
    return exact_clip(Fraction(float(aux[16])),Fraction(0),Fraction(35))


def integrate(aux,logits):
    """Enclose the analytic real extension with exact source decimal constants."""
    if np.shape(aux)!=(24,) or np.shape(logits)!=(8,2) or not np.isfinite(aux).all() or not np.isfinite(logits).all():
        raise ValueError("Expected finite original 24-channel state and eight finite control pairs")
    speed0=frac(v0_fraction(aux))
    previous=clamp(-2*point(aux[8])/(speed0+1),r("-.18"),r(".18"))
    speed=speed0
    total_accel=iv.mpf(0)
    x,y,yaw=iv.mpf(0),iv.mpf(0),iv.mpf(0)
    roots=iv.sqrt(8)
    phi,poses=[],[]
    for n,(a,c) in enumerate(logits,1):
        total_accel+=3*stable_tanh(point(a))
        now=clamp(speed0+total_accel,iv.mpf(0),iv.mpf(38))
        length=(speed+now)/4
        curvature=r(".26")*stable_tanh(point(c))+previous*iv.exp(-iv.mpf(n)/2)
        turn=clamp(curvature*length,r("-.8"),r(".8"))
        mid=yaw+turn/2
        x=x+length*iv.cos(mid)
        y=y+length*iv.sin(mid)
        yaw=yaw+turn
        speed=now
        sn,cs=iv.sin(yaw),iv.cos(yaw)
        phi += [x/(5*roots),y/(2*roots),r("1.5")*sn/roots,r("1.5")*(cs-1)/roots]
        poses.append((x,y,yaw,sn,cs))
    return phi,poses


def box_check(phi,bounds):
    lo,hi=bounds
    ell=[mpf_cmp(lower(x),lower(point(l)))>=0 for x,l in zip(phi,lo,strict=True)]
    high=[mpf_cmp(upper(x),upper(point(h)))<=0 for x,h in zip(phi,hi,strict=True)]
    return all(ell) and all(high)


def physics_constants(aux):
    v0=v0_fraction(aux)
    lows=[max(Fraction(0),v0-3*t) for t in range(9)]
    highs=[min(Fraction(38),v0+3*t) for t in range(9)]
    cumulative=Fraction(0)
    out=[]
    for t in range(1,9):
        l=(lows[t-1]+lows[t])/4
        u=(highs[t-1]+highs[t])/4
        a=min(Fraction(4,5),Fraction(11,25)*u)
        mid=cumulative+a/2
        c,rad=(l+u)/2,(u-l)/2
        longitudinal=1-mid**2/2
        lat=u*min(1,mid)
        out.append((u,a,c,rad+c*a/2,lat,l*longitudinal if longitudinal>0 else None))
        cumulative+=a
    return out


def projection_check(aux,poses):
    """Replay every unscaled physical row independently in original metre/direction coordinates."""
    checks=[]
    prev_x,prev_y,prev_s,prev_c=map(iv.mpf,(0,0,0,1))
    for (x,y,_,sn,cs),(u,a,c,limit,lat,forward) in zip(poses,physics_constants(aux),strict=True):
        xx,yy=x-prev_x,y-prev_y
        ss,cc=sn-prev_s,cs-prev_c
        u,a,c,limit,lat=map(frac,(u,a,c,limit,lat))
        for i,j,d in DIRECTIONS:
            pos=(i*xx+j*yy)/d
            orientation=(i*cs+j*sn)/d
            checks.extend((pos-u,orientation-1,(i*cc+j*ss)/d-a,pos-c*orientation-limit))
        checks.extend((yy-lat,-yy-lat))
        if forward is not None:
            checks.append(frac(forward)-xx)
        prev_x,prev_y,prev_s,prev_c=x,y,sn,cs
    # The lower-side row expansion is at least this absolute amount, in the original units.
    guard=frac(ARITHMETIC_GUARD)
    worst_high=max(outward_num(upper(v),1) for v in checks)
    worst_low=max(outward_num(lower(v),-1) for v in checks)
    satisfied=all(mpf_cmp(upper(v),lower(guard))<=0 for v in checks)
    definite_fail=any(mpf_cmp(lower(v),upper(guard))>0 for v in checks)
    return dict(physical_rows=len(checks),physical_projection_verified=satisfied,definite_violation=definite_fail,
                worst_raw_lower=worst_low,worst_raw_upper=worst_high,physical_row_guard_min=float(ARITHMETIC_GUARD))


def prepare_objective(points,q,hard):
    rows=[]
    for j,k in hard:
        a,b=[list(map(point,points[i])) for i in (j,k)]
        d=[x-y for x,y in zip(a,b,strict=True)]
        length=choose(iv.sqrt(sum(x*x for x in d)),r(".03"),True)
        norm=[x/length for x in d]
        midpoint=sum(h*(x+y)/2 for h,x,y in zip(norm,a,b,strict=True))
        delta=point(q[j])-point(q[k])
        sigmoid=1/(1+iv.exp(-delta/r(".15")))
        rows.append((norm,midpoint,delta,sigmoid))
    if len(rows)!=16:
        raise ValueError("Expected exactly the archived 16 hard regression edges")
    return rows


def regression_loss(phi,objective):
    f=iv.mpf(0)
    for h,m,delta,target in objective:
        s=m-sum(a*z for a,z in zip(h,phi,strict=True))
        absolute=abs(-s-r(".75")*delta)
        inside=choose(absolute,r(".25"),False)
        huber=2*inside**2+absolute-inside
        logits=-s/r(".1125")
        cross=(1-target)*iv.ln(1+iv.exp(logits))+target*iv.ln(1+iv.exp(-logits))
        f+=huber+cross/4
    return f/len(objective)


def high_cell(phi,points,high):
    approx=np.asarray([(a+b)/2 for a,b in (enclosure(x) for x in phi)])
    approx_d=np.square(points-approx).sum(axis=-1)
    order=sorted(high,key=lambda j:(approx_d[j],int(j)))
    for h in order:
        if approx_d[h]>approx_d.min()+1e-11*(1+approx_d.max()):
            break
        site=points[h]
        comparisons=[]
        for i,y in enumerate(points):
            if np.array_equal(site,y):
                continue
            # Each affine expression is exactly d_i²-d_h² for the same fixed dyadic sites.
            val=sum((point(k)-point(m))*(point(k)+point(m)-2*u)
                    for k,m,u in zip(y,site,phi,strict=True) if k!=m)
            if mpf_cmp(lower(val),lower(iv.mpf(0)))<0:
                break
            comparisons.append(val)
        else:
            all_ties=np.flatnonzero(np.all(points==site,axis=1)).astype(int).tolist()
            return dict(high_slot=int(h),exact_coincident_slots=all_ties,
                        least_nonidentical_margin_lower=min((enclosure(v)[0] for v in comparisons),default=None),
                        compared_nonidentical=len(comparisons))
    return None


def interval_difference(expected,actual):
    return max(enclosure(abs(x-point(ref)))[1] for ref,x in zip(expected,actual,strict=True))
