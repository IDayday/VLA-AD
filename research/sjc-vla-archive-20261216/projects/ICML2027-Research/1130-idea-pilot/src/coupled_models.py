"""Source-session calibration of individual scores and paired simulation uncertainty."""

from dataclasses import dataclass
import hashlib

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from feedback_data import edges, join_context, physical_features, point_inputs


def flat(x):
    return x.reshape(-1, x.shape[-1])


def mean_model(n_iter=90):
    return HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.09, max_iter=n_iter, max_leaf_nodes=23,
        min_samples_leaf=100, l2_regularization=4, early_stopping=False, random_state=671,
    )


def predictions(model, x):
    return model.predict(flat(x)).reshape(x.shape[:-1])


def arrival_scale(distance):
    # Identical candidate poses have identical deterministic simulator outputs.
    # A small positive training offset keeps rare boundary-crossing examples finite.
    return np.clip(distance / (0.5 + distance), 0.002, 1.0)


@dataclass
class FeedbackModels:
    point: object
    marginal: object
    pair: object
    shrink: float

    def proxy(self, context, plan):
        x = point_inputs(context, plan)
        score = (100 - predictions(self.point, x)).clip(0, 100)
        mean = score.mean(-1, keepdims=True)
        return mean + self.shrink * (score - mean)

    def marginal_rms(self, context, plan, proxy):
        pt = physical_features(plan)
        x = join_context(context, np.concatenate((pt, proxy[..., None]), axis=-1))
        return np.sqrt(predictions(self.marginal, x).clip(0.01, 1e4))

    def costs(self, context, plan):
        proxy = self.proxy(context, plan)
        marginal = self.marginal_rms(context, plan, proxy)
        x, distance = edges(context, plan, proxy, marginal)
        second = arrival_scale(distance) * predictions(self.pair, x)
        return proxy, marginal, np.sqrt(second.clip(0.0001, 4e4)), distance


def fit_models(train, roles):
    src = train.take(roles == "proxy")
    moments = train.take(roles == "moments")
    fold_order = sorted(set(moments.session),
                        key=lambda s: hashlib.sha256(b"second-moment-v1" + s).digest())
    use_marginal = np.isin(moments.session, fold_order[::2])
    margin, pair = moments.take(use_marginal), moments.take(~use_marginal)
    point = mean_model(110)
    point.fit(flat(point_inputs(src.context, src.plan)), (100 - src.score).ravel())
    models = FeedbackModels(point, None, None, 1.0)
    proxy = models.proxy(margin.context, margin.plan)
    pred_centered = proxy - proxy.mean(-1, keepdims=True)
    true_centered = margin.score - margin.score.mean(-1, keepdims=True)
    denom = np.sum(pred_centered ** 2)
    models.shrink = float(np.clip(np.sum(pred_centered * true_centered) / max(denom, 1e-7), 0, 1.5))
    proxy = models.proxy(margin.context, margin.plan)
    marginal_x = join_context(margin.context, np.concatenate(
        (physical_features(margin.plan), proxy[..., None]), axis=-1))
    models.marginal = mean_model()
    models.marginal.fit(flat(marginal_x), ((margin.score-proxy)**2).ravel())
    pair_proxy = models.proxy(pair.context, pair.plan)
    rms = models.marginal_rms(pair.context, pair.plan, pair_proxy)
    pair_x, distance = edges(pair.context, pair.plan, pair_proxy, rms)
    error = pair.score - pair_proxy
    target = (error[:, 0, :, None] - error[:, 1, None, :]) ** 2
    scale = arrival_scale(distance)
    models.pair = mean_model(115)
    models.pair.fit(flat(pair_x), (target / scale).ravel(), sample_weight=scale.ravel())
    split_record = {}
    for name, data in (("proxy",src), ("marginal",margin), ("pair",pair)):
        split_record[name] = {"sessions": sorted(s.decode() for s in set(data.session)),
                              "scenes": len(data), "official_scores": int(data.score.size)}
    return models, split_record
