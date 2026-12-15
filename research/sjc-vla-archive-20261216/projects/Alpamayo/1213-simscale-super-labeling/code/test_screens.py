"""Isolate detection of the common English action and temporal patterns."""
from analyze import describe
x=dict(group='B',token='t',parent='p',main='ordinary',trend='up',speeds=[1,1,2,3,4,5,6,7,8],yaw=[-18],nav=1,road_delta=1,yaw0=19,yaw4=0,near_car=False,red_t0=False)
def check(text):
    return describe(dict(coc=dict(chain_of_causation=text,ego_vehicle_motion_analysis=None,trajectory_analysis=None,critical_components_analysis=None),seed=1,generation_attempts=1),x,4)
assert check('Slow down due to the lead vehicle')['speed_check']=='opposite'
assert check('Accelerate to follow the lane.')['speed_check']=='match'
assert check('Stop to wait for a pedestrian')['stop_up']
assert check('Keep distance from the car')['speed_check']=='na'
assert check('Turn right at the fork')['turn_on_correction']
assert check('Nudge left due to the parked van')['lat_check']=='opposite'
assert check('Turn right at the fork')['lat_check']=='same'
assert check('Wait 0 to 4.5 seconds')['chain_overtime']
assert not check('Wait 0 to 4 seconds')['chain_overtime']
print('9 assertions passed')
