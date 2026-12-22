"""Original corrected_control from r006, with unrelated workspace imports removed."""


def corrected_control(plan,info):
    import numpy as np
    from sim.ilqr.lqr import plan2control
    states=np.zeros((len(plan)+1,5));states[1:,:2]=plan[:,[1,0]]
    previous=np.zeros(2)
    for i,point in enumerate(plan):
        right,forward=point-previous
        angle=np.arctan2(right,forward)
        angle=np.where(angle>np.pi/2,angle-np.pi,angle)
        angle=np.where(angle<-np.pi/2,angle+np.pi,angle)
        states[i+1,2]=angle;previous=point
    return plan2control(states,np.array([0.,0.,0.,info['ego_velo'],info['ego_steer']]))
