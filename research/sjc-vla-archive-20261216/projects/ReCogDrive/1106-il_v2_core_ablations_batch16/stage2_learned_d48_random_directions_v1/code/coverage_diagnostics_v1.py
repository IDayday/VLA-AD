"""Descriptive candidate coverage; conditional labels are never called joint Oracle."""
from pathlib import Path
import json
import numpy as np


def read(p): return json.loads(Path(p).read_text())


def analyze(feedback_path, policy_records):
    feedback=read(feedback_path)
    own=np.load(feedback['arrays']['conditional_own'],mmap_mode='r')
    marginal=np.load(feedback['arrays']['conditional_marginal'],mmap_mode='r')
    output={}
    for pop,record_path in policy_records.items():
        z=np.load(read(record_path)['result']['path']);ids=z['indices'];choice=z['choice']
        own_mean=np.asarray(own[ids],np.float64).mean(2)
        marginal_mean=np.asarray(marginal[ids],np.float64).mean(2)
        gains=own_mean[:,1:]-own_mean[:,:1]
        best=own_mean.max(1)
        acceptable=(own_mean>=90)&(own_mean>=best[:,None]-1.)
        regret=marginal_mean.max(1)-marginal_mean[np.arange(len(ids)),choice]
        top=np.argsort(-regret,kind='stable')[:20]
        output[pop]=dict(scenes=len(ids),own_label_mean_positive_experts=float((gains>1e-8).sum(1).mean()),
            own_label_no_positive_expert=int(((gains>1e-8).sum(1)==0).sum()),
            own_label_mean_experts_gain_at_least_one=float((gains>=1.).sum(1).mean()),
            own_label_all_candidates_below_70=int((best<70).sum()),
            own_label_high_quality_within_one_count_mean=float(acceptable.sum(1).mean()),
            own_label_at_least_two_high_quality_near_best=int((acceptable.sum(1)>=2).sum()),
            training_label_mean_selected_regret=float(regret.mean()),
            training_label_selected_regret_gt10=int((regret>10).sum()),
            largest_training_label_regrets=[dict(global_index=int(ids[i]),chosen=int(choice[i]),best_conditional_candidate=int(marginal_mean[i].argmax()),conditional_marginal_regret=float(regret[i])) for i in top],
            not_actual_joint_policy_candidate_scores=True,
            interpretation='own: fixed Base neighbours; marginal: training one-replacement incoming/outgoing label; neither replaces actual mixed-policy EC or chain Oracle',
            source_feedback=str(feedback_path),selected_policy_record=str(record_path))
    return output
