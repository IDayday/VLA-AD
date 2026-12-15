"""Record-disjoint diagnostic calibration of surrogate teacher gain against native student gain."""
import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

from student_attainment import COMMANDS, EPS, SCORES, digest, finish, load_menu, local, read

PREDICTORS = ('endpoint', 'native_half_end_mix', 'wrong_axis_half_end_mix', 'fixed_physical_half',
              'fixed_linear_half', 'oof_beta_control', 'oof_beta_phi')
PROTOCOLS = ('v1', 'v2', 'mean')
BETA_BINS = np.asarray([0., .25, .75, 1.25])
BETA_NAMES = ('nonpositive', '0_to_025', '025_to_075', '075_to_125', 'above_125')


def replay(path, protocol, src, meta, menu):
    folder = local(path); doc = read(folder/'complete.json')
    if (doc['status'], doc['protocol'], doc['menu_sha256'], doc['source_menu_receipt_sha256'], doc['scores_sha256']) != (
            'scored_train_valid', protocol, meta['menu_sha256'], digest(src/'complete.json'), digest(folder/'scores.npz')):
        raise ValueError('Native result does not bind the frozen student menu')
    expected = np.r_[0, 1 + len(COMMANDS)*np.arange(len(meta['student_arms']))]
    count = sum(len(np.unique(row[expected])) for row in menu['candidate_map'])
    if doc['real_policy_singletons'] != count or max(doc['max_error_by_metric'].values()) >= 1e-6:
        raise ValueError('Actual deployed actions are missing singleton verification')
    with np.load(folder/'scores.npz',allow_pickle=False) as scores:
        for key in ('tokens','offsets','candidate_map'):
            if not np.array_equal(scores[key],menu[key]):
                raise ValueError(f'Native source and menu do not bind {key}')
        index = doc['metric_names'].index(SCORES[protocol]); val = scores['values'][:,index][scores['candidate_map']]
    return val[:,0], val[:,1:].reshape(len(val),len(meta['student_arms']),len(COMMANDS)), digest(folder/'complete.json')


def grouped_folds(sessions):
    unique = sorted(set(sessions), key=lambda identifier: hashlib.sha256(f'270760|{identifier}'.encode()).digest())
    count = min(5,len(unique))
    if count < 4:
        raise ValueError('Need at least four separated recording sessions for cross-fitting and calibration')
    groups = {session:i%count for i,session in enumerate(unique)}
    return np.asarray([groups[session] for session in sessions]), groups, count


def correlation(x,y):
    if len(x) < 3 or x.std() <= EPS or y.std() <= EPS:
        return None
    return float(np.corrcoef(x,y)[0,1])


def sign(values):
    return np.where(np.abs(values)<=EPS,0,np.sign(values))


def evaluate(prediction, truth):
    mask=np.isfinite(prediction)&np.isfinite(truth)
    p,y=prediction[mask],truth[mask]
    if not len(p):
        return {'n':0}
    err=p-y; absolute=np.abs(err); denominator=np.sum(np.abs(y))
    decisive=(sign(p)!=0)&(sign(y)!=0)
    return {'n':len(y),'mean_actual_gain':float(y.mean()),'mean_predicted_gain':float(p.mean()),
            'MAE':float(absolute.mean()),'P90_abs_error':float(np.quantile(absolute,.9)),'RMSE':float(np.sqrt(np.mean(err**2))),
            'bias':float(err.mean()),'normalized_MAE_sum_abs_actual':float(absolute.sum()/denominator) if denominator>EPS else None,
            'pearson':correlation(p,y),'sign_agreement_with_ties':float((sign(p)==sign(y)).mean()),
            'decisive_n':int(decisive.sum()), 'decisive_sign_agreement':float((sign(p[decisive])==sign(y[decisive])).mean()) if decisive.any() else None}


def beta_record(beta):
    x = beta[np.isfinite(beta)]
    b = np.searchsorted(BETA_BINS,x,side='left')
    return {'valid':len(x),'zero_direction':int((~np.isfinite(beta)).sum()),
            'bins':dict(zip(BETA_NAMES,np.bincount(b,minlength=5).tolist(),strict=True)),
            'out_of_unit_interval_n':int(((x<0)|(x>1)).sum()),
            'median':float(np.median(x)) if len(x) else None}


def summaries(proj):
    phi, control = proj[:,0], proj[:,1]
    return {name:{**beta_record(item[:,0]),
                  'median_orthogonal_residual':float(np.nanmedian(item[:,1])) if np.isfinite(item[:,1]).any() else None,
                  'orthogonal_gt_half_student_delta':int((item[:,1]>.5*item[:,2]).sum()),
                  'median_student_displacement':float(np.median(item[:,2])),
                  'median_teacher_displacement':float(np.median(item[:,3]))} for name,item in [('phi',phi),('physical_control',control)]}


def calibrate(predicted, truth, fit):
    err = truth[fit]-predicted[fit]
    if not len(err):
        return None
    # Independent recording groups for fitting the beta mixture and the residual band.
    return float(np.quantile(np.abs(err), min(1.,np.ceil(.9*(len(err)+1))/len(err)),method='higher'))


def predictions(gain, beta, folds, n_folds):
    end, half, exact, wrong, actual = (gain[:,COMMANDS.index(key)] for key in
                                      ('teacher','half_supported','half_exact','other_axis','actual'))
    predicted = np.column_stack((end,.5*(half+end),.5*(wrong+end),exact,.5*end,
                                 np.full(len(end),np.nan),np.full(len(end),np.nan)))
    width=np.full(predicted.shape,np.nan)
    counts=[]
    for fold in range(n_folds):
        assess=folds==fold; cal=folds==(fold+1)%n_folds; train=~(assess|cal)
        temp=predicted.copy()
        fitting={}
        for j,key in enumerate(('physical','phi')):
            order=1-j
            vals=beta[train,order]; vals=vals[np.isfinite(vals)]
            if not len(vals):
                continue
            x=np.clip(vals,0,1)
            mix_half=np.mean(2*np.minimum(x,1-x)); mix_end=np.mean(np.maximum(2*x-1,0))
            temp[:,5+j]=mix_half*exact+mix_end*end
            fitting[key]={'n':len(vals),'clipped_below':int(np.sum(vals<0)),'clipped_above':int(np.sum(vals>1)),
                          'weights_q0_qhalf_q1':[float(1-mix_half-mix_end),float(mix_half),float(mix_end)]}
        predicted[assess]=temp[assess]
        for j in range(len(PREDICTORS)):
            fitted=cal & np.isfinite(temp[:,j]); w=calibrate(temp[:,j],actual,fitted)
            if w is not None:
                width[assess,j]=w
        counts.append({'fold':fold,'fit_rows':int(train.sum()),'calibration_rows':int(cal.sum()),
                       'test_rows':int(assess.sum()),'beta_fit':fitting})
    return actual,predicted,width,counts


def residualize(y,x,folds):
    ans=np.full(len(y),np.nan)
    for fold in np.unique(folds):
        valid=np.isfinite(y)&np.isfinite(x).all(axis=1)
        train=(folds!=fold)&valid; test=(folds==fold)&valid
        if train.sum()<=x.shape[1]+1:
            continue
        center=x[train].mean(0); scale=np.maximum(x[train].std(0),EPS)
        design=np.column_stack((np.ones(len(x)),(x-center)/scale))
        coeff=np.linalg.lstsq(design[train],y[train],rcond=1e-8)[0]
        ans[test]=y[test]-design[test]@coeff
    return ans


def test_arm(actual,predicted,width,gain,project,orthogonal,wrong_length,sessions,folds):
    beta=project[:,1,0]; phi_beta=project[:,0,0]; teacher=project[:,0,3]; student=project[:,0,2]
    group={'all':np.ones(len(actual),bool),'zero_teacher_phi':~np.isfinite(phi_beta),'zero_teacher_control':~np.isfinite(beta),
           'nondegenerate_both':np.isfinite(phi_beta)&np.isfinite(beta),
           'nonpositive_beta':np.isfinite(beta)&(beta<=0.),'overshoot_beta':np.isfinite(beta)&(beta>1.25),
           'in_support_beta':np.isfinite(beta)&(beta>=0.)&(beta<=1.),
           'orthogonal_gt_half_student':orthogonal,
           'wrong_axis_within_two_percent':np.isfinite(wrong_length)&(np.abs(wrong_length)<=.02)}
    outcome={label:{pred:evaluate(predicted[cell,j],actual[cell]) for j,pred in enumerate(PREDICTORS)} for label,cell in group.items()}
    for label,cell in group.items():
        outcome[label]['beta_projection_counterfactual']=evaluate(gain[cell,COMMANDS.index('beta_projection')],actual[cell])
    by_session={str(s):{pred:evaluate(predicted[sessions==s,j],actual[sessions==s]) for j,pred in enumerate(PREDICTORS)} for s in sorted(set(sessions))}
    baseline=gain[:,COMMANDS.index('parent_endpoint')]
    confounds=np.column_stack((baseline,teacher,student)); res_y=residualize(actual,confounds,folds)
    res_stats={}
    for j,pred in enumerate(PREDICTORS):
        vals=residualize(predicted[:,j],confounds,folds); both=np.isfinite(vals)&np.isfinite(res_y)
        good=np.isfinite(width[:,j])&np.isfinite(predicted[:,j])
        conf={'n':int(good.sum()),'future_record_coverage':float(np.mean(np.abs(predicted[good,j]-actual[good])<=width[good,j])) if good.any() else None,
              'median_half_width':float(np.median(width[good,j])) if good.any() else None}
        res_stats[pred]={'n':int(both.sum()),'residual_pearson':correlation(vals[both],res_y[both]),'confidence_interval':conf}
    return {'groups':outcome,'recording_session':by_session,'endpoint_gain_teacher_length_student_length_residuals':res_stats}


def compare_within(arms,sessions,actual,predicted,project,gain):
    result={}
    for seed,proto in product(('s1','s2'),range(len(PROTOCOLS))):
        columns=[i for i,a in enumerate(arms) if a.endswith('-'+seed)]
        truth=actual[:,columns,proto]; estim=predicted[:,columns,proto]; report={}
        centered_y=truth-truth.mean(1,keepdims=True)
        for j,pred in enumerate(PREDICTORS):
            p=estim[:,:,j]; valid=np.isfinite(p).all(axis=1); p=p[valid]; y=truth[valid]
            centered_x=p-p.mean(1,keepdims=True) if len(p) else p
            included=np.flatnonzero(valid)
            ties=np.isclose(p,p.max(axis=1,keepdims=True),rtol=0,atol=EPS) if len(p) else np.empty(p.shape,bool)
            picked=np.sum(np.where(ties,y,0),axis=1)/ties.sum(axis=1) if len(p) else np.zeros(0)
            regret=y.max(axis=1)-picked if len(p) else np.zeros(0)
            report[pred]={'scenes':int(len(included)),'within_scene_centered_pearson':correlation(centered_x.ravel(),centered_y[valid].ravel()),
                          'mean_student_regret_per_teacher_choice':float(regret.mean()) if len(regret) else None,
                          'mean_y_of_max_prediction_tie_mean':float(picked.mean()) if len(picked) else None,
                          'recording_sessions':{str(s):int(np.sum(sessions[included]==s)) for s in sorted(set(sessions))}}
        if {f'endpoint-{seed}',f'partial-{seed}'} <= set(arms):
            endpoint=arms.index(f'endpoint-{seed}'); partial=arms.index(f'partial-{seed}')
            subset=[endpoint,partial]
            q=gain[:,subset,proto,COMMANDS.index('parent_endpoint')]; size=project[:,subset,0,3]; moved=project[:,subset,0,2]
            # Match independently of either student score. Report geometric support and extent explicitly.
            size_match=(size.min(axis=1)>EPS)&(size.min(axis=1)>=.8*size.max(axis=1))
            moved_match=(moved.min(axis=1)>EPS)&(moved.min(axis=1)>=.8*moved.max(axis=1))
            matched=(np.abs(q[:,0]-q[:,1])<=.05)&size_match&moved_match
            delta=truth[:,columns.index(partial)]-truth[:,columns.index(endpoint)]
            report['matched_partial_vs_endpoint']={'n':int(matched.sum()),'n_total':len(matched),
                'n_endpoint_gain_and_teacher_length_only':int(((np.abs(q[:,0]-q[:,1])<=.05)&size_match).sum()),
                'mean_gain_partial_minus_endpoint':float(delta[matched].mean()) if matched.any() else None,
                'individual_predictors':{name:evaluate((predicted[:,partial,proto,j]-predicted[:,endpoint,proto,j])[matched],delta[matched])
                                         for j,name in enumerate(PREDICTORS)}}
        result[f'{seed}/{PROTOCOLS[proto]}']=report
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input','v1','v2','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args(); out=local(args.output)
    if out.exists():
        raise FileExistsError(out)
    src,meta,arc=load_menu(args.input)
    with arc as menu:
        one,two=(replay(getattr(args,p),p,src,meta,menu) for p in ('v1','v2'))
        centers=np.column_stack((one[0],two[0],.5*(one[0]+two[0])))
        totals=np.stack((one[1],two[1],.5*(one[1]+two[1])),axis=2)
        original=menu['returns_by_protocol'][:,0]
        err=float(np.max(np.abs(centers[:,:2]-original)))
        if err>=1e-6:
            raise ValueError(f'Replayed centre disagrees with frozen official q by {err}')
        sessions,logs,tokens=(menu[key] for key in ('sessions','logs','tokens'))
        proj=menu['projection']; wrong=menu['other_axis_relative_length_error']; half=menu['supported_half_slots']; slots=menu['teacher_slots']
        parent_phi=menu['projection_beta_phi_parent']; parent_u=menu['projection_beta_physical_parent']
        weights=menu['teacher_weights']; commands=menu['arm_names'].tolist()
        radius=menu['radius']; originals=menu['returns_by_protocol']
    gain=totals-centers[:,None,:,None]; folds,groups,n_folds=grouped_folds(sessions)
    truth=np.empty(gain.shape[:3]); est=np.empty((*truth.shape,len(PREDICTORS))); band=np.empty_like(est)
    details={}
    for i,arm in enumerate(commands):
        teacher_is_weighted=np.all(slots[:,i]==-1)
        item={'teacher_type':'diagnostic_weighted_physical_centroid' if teacher_is_weighted else 'registered_point_teacher',
              'geometry':summaries(proj[:,i]), 'parent_beta_phi':beta_record(parent_phi[:,i]),'parent_beta_physical':beta_record(parent_u[:,i]),
              'selected_zero_slot':int((slots[:,i]==0).sum()),'native_half_support_rows':int((half[:,i]>=0).sum()),
              'strict_axis_amplitude_match_rows':int((np.abs(wrong[:,i])<=.02).sum()),'protocols':{}}
        for j,protocol in enumerate(PROTOCOLS):
            observed,predicted,width,cal=predictions(gain[:,i,j],proj[:,i,:,0],folds,n_folds)
            truth[:,i,j],est[:,i,j],band[:,i,j]=observed,predicted,width
            orthogonal=proj[:,i,1,1]>.5*proj[:,i,1,2]
            item['protocols'][protocol]={'calibration_folds':cal,**test_arm(observed,predicted,width,gain[:,i,j],proj[:,i],orthogonal,wrong[:,i],sessions,folds)}
        details[arm]=item
    within=compare_within(commands,sessions,truth,est,proj,gain)
    out.mkdir(parents=True)
    with (out/'analysis.npz').open('xb') as file:
        np.savez(file,tokens=tokens,logs=logs,sessions=sessions,folds=folds,arm_names=commands,protocols=PROTOCOLS,predictors=PREDICTORS,
                 actual_gain=truth,predicted_gain=est,confidence_halfwidth=band,coordinates_projection=proj,
                 command_gain=gain,command_names=COMMANDS,original_center_returns=original,teacher_weights=weights,
                 teacher_slots=slots,half_slots=half,wrong_axis_relative_length_error=wrong)
    finish(out,{'status':'analyzed_train_valid','rows':len(tokens),'smoke':meta['smoke'],'arms':len(commands),'recording_folds':groups,
                'source_receipts_sha256':{'menu':digest(src/'complete.json'),'v1':one[2],'v2':two[2]},'centre_rescore_max_error':err,
                'analysis_source_sha256':digest(Path(__file__)),'analysis_sha256':digest(out/'analysis.npz'),
                'arm_diagnostics':details,'within_same_scene_teacher_policy_decisions':within})
    print(f'Analyzed {len(tokens)} TRAIN_VALID rows, {len(groups)} recording sessions, {len(commands)} students, max origin score difference {err:g}')


if __name__=='__main__':
    main()
