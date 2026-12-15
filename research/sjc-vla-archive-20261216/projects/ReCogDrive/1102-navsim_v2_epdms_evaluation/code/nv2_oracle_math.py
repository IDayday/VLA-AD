"""Exact fixed-across-noise Oracle for adjacent chains and disjoint PCL groups."""
from nv2_common import *
import numpy as np,itertools

def factors(components):
 c=np.asarray(components);return c[...,:4].prod(-1),5*c[...,4]+5*c[...,5]+2*c[...,6]+2*c[...,7]

def paired_ec(current,previous,gap):
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
 assert 0<gap<.55;offset=round(gap/.1);assert offset>0;K,N,T,D=current.shape;assert previous.shape==current.shape
 cc=np.broadcast_to(current[:,None,:,:-offset],(K,K,N,T-offset,D)).reshape(K*K*N,T-offset,D);pp=np.broadcast_to(previous[None,:,:,offset:],(K,K,N,T-offset,D)).reshape(K*K*N,T-offset,D);times=np.arange(T-offset)*.1;v=ego_is_two_frame_extended_comfort(cc,pp,times).reshape(K,K,N).transpose(1,0,2);return v.astype('float64')

def pair_rewards(current_components,previous_components,ec):
 pc,nc=factors(current_components);pp,np_=factors(previous_components);return pc[None]*(nc[None]+2*ec)/16,pp[:,None]*(np_[:,None]+2*ec)/16

def solve_chain(root_reward,edges):
 """root[K,noise], edges[t][previous,current,noise]. Max AFTER mean(noise)."""
 score=root_reward.mean(-1);backs=[]
 for edge in edges:
  v=score[:,None]+edge.mean(-1);index=v.argmax(0);backs.append(index);score=v[index,np.arange(len(index))]
 choice=[int(score.argmax())]
 for b in reversed(backs):choice.append(int(b[choice[-1]]))
 choice=choice[::-1];per_noise=root_reward[choice[0]].copy()
 for i,edge in enumerate(edges):per_noise+=edge[choice[i],choice[i+1]]
 assert abs(per_noise.mean()-score.max())<1e-10;return np.array(choice),float(score.max()),per_noise

def solve_group(first_now,first_previous,second_rewards,weights_now,weights_previous):
 """Rewards are [previousExpert,currentExpert,noise], weights[expert,noise,offset]."""
 K,_,N=first_now.shape;L=len(second_rewards);assert weights_now.shape==weights_previous.shape==(K,N,L);best=None
 for b in range(K):
  for a in range(K):
   objective=0.;choices=[];noise=np.zeros(N)
   for j,(now,previous) in enumerate(second_rewards):
    value=.5*(first_now[b,a][None,None]*weights_now[a,:,j][None,None]*now+first_previous[b,a][None,None]*weights_previous[b,:,j][None,None]*previous);mean=value.mean(-1);bb,aa=np.unravel_index(mean.argmax(),mean.shape);objective+=float(mean[bb,aa]);noise+=value[bb,aa];choices.append((int(aa),int(bb)))
   if best is None or objective>best['objective']+1e-14:best=dict(objective=objective,first_now=a,first_previous=b,second_choices=choices,per_noise=noise.copy())
 assert abs(best['objective']-best['per_noise'].mean())<1e-10;return best

def endpoints(plans,initial_pose):
 # NumPy 1.x can preserve float32 when a Python/NumPy scalar multiplies a
 # float32 array. At world coordinates around 1e6 this loses centimetres.
 # Use the same float64 SE2 transform as the official two-stage evaluator.
 from nuplan.common.actor_state.state_representation import StateSE2
 from nuplan.common.geometry.convert import relative_to_absolute_poses
 origin=StateSE2(*map(float,initial_pose));plans=np.asarray(plans);flat=plans[..., -1,:].astype('float64').reshape(-1,3);poses=relative_to_absolute_poses(origin,[StateSE2(*p) for p in flat]);out=np.array([[p.x,p.y] for p in poses],dtype='float64');return out.reshape(*plans.shape[:-2],2)

def gaussian_weights(ends,starts):
 difference=np.asarray(ends)[:,:,None,:]-np.asarray(starts)[None,None,:,:];weight=np.exp(-np.square(difference).sum(-1)/.2);total=weight.sum(-1,keepdims=True);fallback=np.isclose(total,0.)|np.isnan(total);return np.where(fallback,1/len(starts),weight/np.where(fallback,1.,total))

def selftest():
 setup('oracle_math_selftest');rng=np.random.default_rng(20261102);checks=[]
 for K,N,length in [(2,2,4),(3,5,3)]:
  root=rng.uniform(size=(K,N));edges=[rng.uniform(size=(K,K,N)) for _ in range(length-1)];path,value,noise=solve_chain(root,edges);brute=[]
  for p in itertools.product(range(K),repeat=length):brute.append(float((root[p[0]]+sum((e[p[i],p[i+1]] for i,e in enumerate(edges)),np.zeros(N))).mean()))
  assert abs(value-max(brute))<1e-12;checks.append(dict(kind='chain',K=K,noises=N,frames=length,exhaustive_exact=True))
 K,N,L=2,3,2;first=rng.uniform(size=(K,K,N));previous=rng.uniform(size=(K,K,N));second=[(rng.uniform(size=(K,K,N)),rng.uniform(size=(K,K,N))) for _ in range(L)];wn=rng.uniform(size=(K,N,L));wn/=wn.sum(-1,keepdims=True);wp=rng.uniform(size=(K,N,L));wp/=wp.sum(-1,keepdims=True);answer=solve_group(first,previous,second,wn,wp);brute=[]
 for a,b in itertools.product(range(K),repeat=2):
  for choices in itertools.product(list(itertools.product(range(K),repeat=2)),repeat=L):
   noise=np.zeros(N)
   for j,(aa,bb) in enumerate(choices):noise+=.5*(first[b,a]*wn[a,:,j]*second[j][0][bb,aa]+previous[b,a]*wp[b,:,j]*second[j][1][bb,aa])
   brute.append(float(noise.mean()))
 assert abs(answer['objective']-max(brute))<1e-12;checks.append(dict(kind='two_stage',K=K,noises=N,offsets=L,exhaustive_exact=True));atomic(ROOT/'oracle_two/resources/MATH_SELFTEST.json',dict(status='PASS_NV2_FIXED_NOISE_ORACLE_MATH_EXHAUSTIVE',time=stamp(),checks=checks),True);print('ORACLE_MATH_EXHAUSTIVE_PASS',checks,flush=True)
if __name__=='__main__':selftest()
