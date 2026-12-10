"""NumPy-only identity and label checks, safe before the isolated v1 oracle."""
import numpy as np

LABEL_KEYS=('official_total','score_mask','official_components','component_mask','raw_risks','risk_mask')


def validate_ranking_focus(record):
    """Return audit-checked student eligibility, never a learned source feature."""
    count = record['candidate_trajectories'].shape[0]
    if count not in (64, 129):
        raise ValueError('scorer bank must contain student64 or mixed129 candidates')
    if 'ranking_focus_mask' not in record:
        if count == 129:
            raise ValueError('mixed129 scorer bank is missing student ranking focus')
        return None
    focus = record['ranking_focus_mask']
    expected = np.arange(count) < 64
    if focus.shape != (count,) or focus.dtype != np.bool_ or not np.array_equal(focus, expected):
        raise ValueError('scorer ranking focus differs from actual student64 membership')
    if count == 129:
        origin = record.get('candidate_origin')
        expected_origin = np.asarray([0] * 64 + [1] + [2] * 64, dtype=np.int8)
        if origin is None or origin.dtype != np.int8 or not np.array_equal(origin, expected_origin):
            raise ValueError('mixed129 candidate origin ordering differs')
    return focus.copy()


def validate_record(record,token,partition,count,metadata=None,scored=False):
    if str(record['token'].item())!=token or str(record['partition'].item())!=partition:raise ValueError('candidate record token/partition differs')
    if metadata is not None:
        if str(record['generator_checkpoint'].item())!=metadata['generator_checkpoint'] or int(record['generator_step'].item())!=metadata['generator_step']:raise ValueError('candidate generator identity differs')
    trajectories=record['candidate_trajectories']
    if trajectories.shape!=(count,8,3) or not np.isfinite(trajectories).all():raise ValueError('candidate count, finite coordinates or complete trajectory shape differs')
    if not scored:
        if 'imitation_logits' in record and (record['imitation_logits'].shape!=(count,) or not np.isfinite(record['imitation_logits']).all()):raise ValueError('imitation output shape/value differs')
        return
    if record['independently_scored'].shape!=() or not bool(record['independently_scored'].item()):raise ValueError('candidate labels were not independently scored')
    for value_key,mask_key,shape in (('official_total','score_mask',(count,)),('official_components','component_mask',(count,6)),('raw_risks','risk_mask',(count,2))):
        values=record[value_key];mask=record[mask_key]
        if values.shape!=shape or mask.shape!=shape or mask.dtype!=np.bool_:raise ValueError('official label/mask shape or dtype differs: '+value_key)
        if not np.isfinite(values[mask]).all() or np.any((values[mask]<-1e-5)|(values[mask]>1+1e-5)):raise ValueError('valid official label is nonfinite or outside [0,1]: '+value_key)
    risks=record['raw_risks'][record['risk_mask']]
    if np.any((risks!=0)&(risks!=1)):raise ValueError('valid native violation risks must be binary')
    if count == 129:
        validate_ranking_focus(record)


def label_statistics(record,selection=slice(None)):
    score=record['score_mask'][selection];components=record['component_mask'][selection];risks=record['risk_mask'][selection]
    return {'candidate_slots':len(score),'score_valid':int(score.sum()),'score_invalid':int((~score).sum()),'component_valid':components.sum(0).tolist(),'component_invalid':(~components).sum(0).tolist(),'risk_valid':risks.sum(0).tolist(),'risk_invalid':(~risks).sum(0).tolist(),'all_score_invalid_scenes':int(not score.any())}


def add_statistics(total,values):
    for key,value in values.items():
        if isinstance(value,list):total[key]=[a+b for a,b in zip(total.get(key,[0]*len(value)),value)]
        else:total[key]=total.get(key,0)+value
    return total
