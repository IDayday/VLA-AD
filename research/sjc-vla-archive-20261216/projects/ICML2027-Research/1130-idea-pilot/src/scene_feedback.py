"""Current-traffic surrogates for local differences in the driving evaluator."""

from dataclasses import dataclass
import hashlib

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from coupled_models import arrival_scale, flat, mean_model, predictions
from feedback_data import edges, join_context, physical_features


def action_features(plan, geometry):
    if geometry is None or geometry.shape[:-1] != plan.shape[:-2]:
        raise ValueError("Scene geometry must be available for each proposed trajectory")
    return np.concatenate((physical_features(plan),geometry),axis=-1)


def pair_input(context, features, i, j):
    ai, aj = features[:,i], features[:,j]
    return join_context(context,np.concatenate(((ai+aj)*0.5,ai-aj), axis=-1))


def projected_contrasts(model, context, features):
    """Project antisymmetric pair predictions to one centered value per proposal."""
    n, _, m, d = features.shape
    actions = features.reshape(n,2*m,d)
    i, j = np.triu_indices(2*m,k=1)
    value = np.zeros((n,2*m),dtype=np.float64)
    for start in range(0,n,96):
        sl = slice(start,start+96)
        both = actions[sl]
        forward = predictions(model,pair_input(context[sl],both,i,j))
        backward = predictions(model,pair_input(context[sl],both,j,i))
        diff = 0.5*(forward-backward)
        for k in range(2*m):
            value[sl,k] = (diff[:,i==k].sum(1)-diff[:,j==k].sum(1))/(2*m)
    return value.reshape(n,2,m)


def physical_edges(context, plan, geometry, proxy, marginal):
    x, distance = edges(context,plan,proxy,marginal)
    a, b = geometry[:,0,:,None], geometry[:,1,None,:]
    # Both the absolute encounter and a change of side at a curb/actor matter.
    return np.concatenate((x,(a+b)*0.5,np.abs(a-b)),axis=-1), distance


@dataclass
class SceneFeedbackModels:
    point: object
    contrast: object
    marginal: object
    pair: object
    shrink: float = 1.0

    def proxy(self, context, plan, geometry):
        local = action_features(plan,geometry)
        base = 100-predictions(self.point,join_context(context,local)).clip(0,100)
        relative = projected_contrasts(self.contrast,context,local)
        mean = relative.mean(-1,keepdims=True)
        return base.mean((1,2))[:,None,None] + mean + self.shrink*(relative-mean)

    def marginal_rms(self,context,plan,geometry,proxy):
        local = np.concatenate((action_features(plan,geometry),proxy[...,None]),axis=-1)
        return np.sqrt(predictions(self.marginal,join_context(context,local)).clip(0.01,1e4))

    def costs(self,context,plan,geometry):
        proxy = self.proxy(context,plan,geometry)
        marginal = self.marginal_rms(context,plan,geometry,proxy)
        x,dist = physical_edges(context,plan,geometry,proxy,marginal)
        moment = (arrival_scale(dist)*predictions(self.pair,x)).clip(0.0001,4e4)
        return proxy,marginal,np.sqrt(moment),dist


def fit_scene_models(train, roles):
    source = train.take(roles=="proxy")
    second = train.take(roles=="moments")
    ordered = sorted(set(second.session),key=lambda s:hashlib.sha256(b"second-moment-v1"+s).digest())
    chosen = np.isin(second.session,ordered[::2])
    marg, pair = second.take(chosen), second.take(~chosen)
    features = action_features(source.plan,source.geometry)
    point = mean_model(110)
    point.fit(flat(join_context(source.context,features)),(100-source.score).ravel())
    n,_,m,d = features.shape
    actions = features.reshape(n,2*m,d)
    src_score = source.score.reshape(n,2*m)
    i,j = np.triu_indices(2*m,k=1)
    # Reverse half the source pairs independently of their outcomes and seed IDs.
    orient = np.random.default_rng(52947).choice(np.array([-1,1],np.int8),size=(n,len(i)))
    a,b = actions[:,i],actions[:,j]
    x = join_context(source.context,np.concatenate(((a+b)*0.5,(a-b)*orient[...,None]),axis=-1))
    y = (src_score[:,i]-src_score[:,j])*orient
    contrast = HistGradientBoostingRegressor(
        loss="squared_error",learning_rate=0.085,max_iter=125,max_leaf_nodes=23,
        min_samples_leaf=100,l2_regularization=8,early_stopping=False,random_state=857)
    contrast.fit(flat(x),y.ravel())
    del x,y,a,b
    models = SceneFeedbackModels(point,contrast,None,None)
    proxy = models.proxy(marg.context,marg.plan,marg.geometry)
    centered = proxy-proxy.mean(-1,keepdims=True)
    truth = marg.score-marg.score.mean(-1,keepdims=True)
    models.shrink = float(np.clip(np.sum(centered*truth)/max(np.sum(centered**2),1e-7),0,1.5))
    proxy = models.proxy(marg.context,marg.plan,marg.geometry)
    x = join_context(marg.context,np.concatenate((action_features(marg.plan,marg.geometry),
                                                  proxy[...,None]),axis=-1))
    models.marginal = mean_model()
    models.marginal.fit(flat(x),((marg.score-proxy)**2).ravel())
    proxy = models.proxy(pair.context,pair.plan,pair.geometry)
    marginal = models.marginal_rms(pair.context,pair.plan,pair.geometry,proxy)
    px,dist = physical_edges(pair.context,pair.plan,pair.geometry,proxy,marginal)
    error = pair.score-proxy
    target = (error[:,0,:,None]-error[:,1,None,:])**2
    scale = arrival_scale(dist)
    models.pair = mean_model(115)
    models.pair.fit(flat(px),(target/scale).ravel(),sample_weight=scale.ravel())
    splits = {k:{"sessions":sorted(s.decode() for s in set(v.session)),
                 "scenes":len(v),"official_scores":int(v.score.size)}
              for k,v in (("proxy",source),("marginal",marg),("pair",pair))}
    return models,splits
