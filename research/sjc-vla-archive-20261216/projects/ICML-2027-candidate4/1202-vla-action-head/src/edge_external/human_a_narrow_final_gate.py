"""Write the exact narrow-A terminal decision for the continuation team."""

from pathlib import Path
import json
import sys

from human_a_narrow_closure import AUTHORITY, HUG, HOME, TASK
from anchor_explore import read, unchanged
from bc_expand import bind
from navhard_selector_actor import checked


SIGNAL=HOME/'confirmed-continuation.json'


def finalize():
    primary=read(AUTHORITY)
    arm=primary['full_nomination']
    native=HUG/arm/'full/complete.json'
    if not native.is_file():
        skipped=HOME/'full-skipped.json'
        if skipped.is_file():
            stage={'status':'NARROW_AVOIDED_BY_REAL_PREVIOUS_QUALIFICATION','preceding_decision':bind(skipped)}
            unchanged(SIGNAL,stage)
            return stage
        raise ValueError('Use the true completed native HUGSIM score')
    case=read(native)
    protocol=native.parent/'protocol.json'
    model=read(protocol)['models'][arm]
    qualification=read(checked(primary['qualified_v1']))
    label=qualification['pre_registered_selection']
    results=qualification['physically_scored'][label]
    if (case['arm'],case['scenes'],case['reconstructions'],case['controller'],case['devices'])!=(arm,436,81,'corrected_heading_v1',16):
        raise ValueError('Wrong official HUGSIM population or device')
    if (case['protocol_sha256']!=bind(protocol)['sha256'] or model['weights_sha256']!=primary['exact_policy']['sha256']
            or model['plugin_sha256']!=primary['actor']['sha256'] or results['value']<94):
        raise ValueError('The final HUGSIM is not the same complete native v1-qualified physical deployment')
    hud=case['scores']['hdscore']
    stage={'status':'NARROW_A_QUALIFIED_SAME_ACTOR' if hud>=.45 else 'NARROW_A_BELOW_045_TIME_WINDOW_CONDITION_AVAILABLE',
           'arm':arm,'native_v1':results['value'],'v1_requests':qualification['scenes'],'HUG_HD':hud,'HUG_scenes':436,
           'HUG_reconstructions':81,'true_native_HUG':bind(native),'exact_authority':bind(AUTHORITY),
           'waymo':bind(HOME/'waymo-accepted.json'),'role_supported_by_one_exact_deployment':True}
    if hud>=.45:
        stage['delivery_action']='human_final_shared_release.py narrow-A'
        stage['do_not_run_time_window_A']=True
    else:
        source=TASK/'src/edge_target_explore/human_v1_endpoint_closure.py'
        if str(source.parent) not in sys.path:
            sys.path.insert(0,str(source.parent))
        import human_v1_endpoint_closure as successor

        stage['separate_frozen_time_window_condition']=successor.gate()
        stage['successor_program']=bind(source)
    unchanged(SIGNAL,stage)
    return stage


if __name__=='__main__':
    print(json.dumps(finalize(),ensure_ascii=False),flush=True)
