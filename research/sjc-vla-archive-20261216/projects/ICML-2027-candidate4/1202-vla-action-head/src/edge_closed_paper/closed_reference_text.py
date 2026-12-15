"""Publish fixed policies' own native outputs and first-observation geometry."""
import json
from pathlib import Path
from hashlib import file_digest

T=Path(__file__).resolve().parents[2]
ROOT=T/'runtime/edge-target-explore'
OUT=T/'results/evening-scorecard/closed-deployment'
SOURCE=T/'runtime/edge-closed-paper/source'

def read(p):
    return json.loads(p.read_bytes())

def checked(item):
    p=T/item['path']
    with p.open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==item['sha256']
    return read(p)

def ci(item,scale=1,precision=3):
    return rf"${scale*item['delta']:+.{precision}f}\,[{scale*item['ci95'][0]:.{precision}f},{scale*item['ci95'][1]:.{precision}f}]$"

def main():
    d=read(OUT/'closed-reference-strength.json')
    pieces=d['pairs']
    bounded=pieces['bounded_B']
    shape=bounded['first_observation_parity']
    assert shape['max_waypoint_delta_m']<.25001
    official=read(ROOT/'human-b-bounded-interpolation/HUG-bounded-paired.json')
    own=official['pairs']['human-v2-e40-a00']
    assert own['same_ordered_16_UUIDs'] and d['scenes']==436 and d['reconstructions']==81
    native=checked(bounded['sources'][bounded['actor']])
    m=bounded['contrasts']
    assert abs(m['hdscore']['delta']-own['strata']['all']['observed']['value'])<1e-12
    r=own['strata']['all']['route']
    text=rf"""\paragraph{{How did a bounded change affect the live controller?}}
With v2-only selection fixed, capping the one-third correction at 0.25 m raised HUGSIM HD from {m['hdscore']['hard']:.4f} to {native['scores']['hdscore']:.4f} on 436 episodes. These executions used the same ordered set of 16 accelerators. The paired difference is {ci(m['hdscore'],precision=4)}. The route-completion contribution is ${r['value']:+.4f}\,[{r['reconstruction_ci95'][0]:.4f},{r['reconstruction_ci95'][1]:.4f}]$. Across all matched initial observations the largest corresponding waypoint displacement was {shape['max_waypoint_delta_m']:.6f} m, within three micrometers of the cap.

Relative to hard execution, the vehicle traveled {ci(m['observed_distance_m'],precision=2)} m over an episode and spent {ci(m['stopped_steps'],100,2)} percentage points of its ticks below 0.5 m/s in absolute longitudinal speed. The fraction of ticks with a rearward first waypoint fell by {100*abs(m['rearward_command_steps']['delta']):.2f} percentage points. At the initial observation the first applied acceleration changed by {ci(m['first_control_acceleration_mps2'],precision=3)} m/s$^2$. The extra distance accumulated later in the rollouts. The paired change in no-collision score is {ci(m['nc'],precision=4)} and the TTC change is {ci(m['ttc'],precision=4)}. No training observations or optimization gradients came from HUGSIM. The policies taken to this benchmark were selected with feedback from earlier evaluations.
"""
    for k,label in [('endpoint_B','Endpoint-preserving v2 correction'),('quarter_A','One-quarter v1 correction')]:
        if k not in pieces:
            continue
        s=pieces[k]['contrasts'];g=pieces[k]['first_observation_parity']
        text+=rf"""
\paragraph{{{label}.}}
Against the same selector at zero interpolation on the same 436 scenarios, HD changes from {s['hdscore']['hard']:.4f} to {s['hdscore']['candidate']:.4f}, a difference of {ci(s['hdscore'],precision=4)}. The observed distance difference is {ci(s['observed_distance_m'],precision=2)} m and the stopped-time fraction changes by {ci(s['stopped_steps'],100,2)} percentage points. At the common first observation, the largest of the 436 terminal planar command changes is {g['max_4s_endpoint_delta_m']:.5f} m.
"""
    (SOURCE/'closed-reference-strength.tex').write_text(text)
if __name__=='__main__':main()
