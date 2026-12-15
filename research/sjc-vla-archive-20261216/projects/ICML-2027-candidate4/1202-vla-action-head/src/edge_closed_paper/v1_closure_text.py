"""Report the completed sensitivity studies that followed the v1/HUGSIM tradeoff."""
import json
from pathlib import Path
from qualified_pair_paper import check, T, BASE

def read(p):return json.loads(p.read_bytes())

def gap(r):
    return rf"${r['value']:+.3f}\,[{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]$"

def main():
    n=read(T/'runtime/edge-external/human-a-narrow-margin/v1-accepted.json')
    e=read(T/'runtime/edge-target-explore/human-v1-endpoint-transfer/v1-accepted.json')
    ep='human-v1-e10-a50-endpoint';co='human-v1-e10-a50-constant'
    assert n['scenes']==e['scenes']==12146 and e['impacts_recordings']==n['recordings']==44
    opts=n['physically_scored'];ends=e['scores']
    exact=opts['e000-a33']['value'];near=opts['e025-a33']['value']
    assert near<94<exact and n['pre_registered_selection']=='e000-a33'
    for row in list(ends.values())+list(opts.values()):
        check({'path':row['native_receipt'],'sha256':row['native_receipt_sha256']})
    vs=e['paired_against_same_cases']
    controlled=vs[ep+' minus '+co];hard=vs[ep+' minus e10-a00']
    design,confirm=[read(check(e['source_native'][k])) for k in ('B','C')]
    assert design['frames']==confirm['frames']==256
    assert any(example['logged_v1_progress_hard_constant_endpoint']==[100,0,0] for example in confirm['true_adverse_examples'])
    waymo=read(T/'runtime/edge-external/human-a-narrow-margin/waymo-accepted.json')
    w=read(check(waymo['native']))
    assert w['arm']=='human-six-e000-a33' and w['results']['paired']['count']==479
    text=rf"""\paragraph{{Changing eligibility or retaining the far endpoint in v1.}}
After observing a v1 PDMS of {opts['e10-a33']['value']:.6f} with one-third interpolation at a margin of 0.001, we fixed two smaller margins at the same interpolation strength. Margins zero and 0.00025 score {exact:.6f} and {near:.6f}, respectively. The difference of the zero-margin setting from the earlier margin is {gap(n['paired_recording_ci95']['e000-a33 vs e10-a33']['score'])}. This score cannot resolve an advantage between such close settings. We report the unrounded values because the planned external nomination used a threshold of 94. Its Waymo RFS is {w['results']['paired']['rfs_overall']:.3f} on all 479 rated frames.

A different comparison keeps all selected proposals, all learned weights, the v1 margin 0.001, and the nominal interpolation fraction $1/2$ fixed. The constant rule applies the same fraction at all eight waypoints. The tapered rule multiplies the correction by $(1-(t/4)^2)^2$ and copies the hard mean's final pose. In 256 source-design and 256 recording-disjoint source-confirmation observations it improves native progress over constant interpolation by {gap(design['actual_same_strength_endpoint_minus_constant_progress'])} and {gap(confirm['actual_same_strength_endpoint_minus_constant_progress'])} points. On one confirmation observation, both corrections have zero native progress despite the unmodified hard command scoring 100.

On all 12,146 NAVTEST observations constant and tapered interpolation score {ends[co]['value']:.3f} and {ends[ep]['value']:.3f} PDMS. The difference is {gap(controlled['score'])}, with native progress changing by {gap(controlled['ego_progress'])} points. Relative to zero interpolation the tapered score difference is {gap(hard['score'])}. Thus, the temporal profile recovers the loss incurred by a strong uniform correction. Its complete test score remains close to that of the original hard selection. These experiments followed earlier benchmark feedback and enter the selection ledger.
"""
    narrow=read(T/'runtime/edge-external/human-a-narrow-margin/HUG-accepted.json')
    hx=narrow['actual_full_HUG']
    target=read(check(hx['official']))
    assert (target['arm'],target['scenes'],target['reconstructions'],target['controller'])==('human-six-e000-a33',436,81,'corrected_heading_v1')
    pair=narrow['pairs']['human-six-e10-a25']['strata']['all']['observed']
    text+=rf"""
The zero-margin one-third readout subsequently scored {target['scores']['hdscore']:.4f} HD on the same full 436-episode HUGSIM protocol. Its difference from the one-quarter v1 readout is ${pair['value']:+.4f}\,[{pair['reconstruction_ci95'][0]:.4f},{pair['reconstruction_ci95'][1]:.4f}]$. The v1 and Waymo values reported above belong to this exact issued policy.
"""
    equal=read(T/'runtime/edge-target-explore/human-v1-endpoint-equal-rms/v1-accepted.json')
    assert (equal['real_held_frames'],equal['recordings'])==(12146,44) and equal['no_other_benchmarks_this_comparator']
    g=equal['physically_matched_RMS']['geometry']
    m=equal['endpoint_minus_equal_actual_planar_RMS']
    check(equal['physically_matched_RMS']['real_spatial_audit'])
    assert g['maximum_actual_RMS_absolute_error_m']<1e-6
    text+=rf"""
\paragraph{{Separating the correction magnitude from its placement in time.}}
The taper also reduces total displacement. After inspecting the nominal-strength comparison, we defined one control that matches each scene's actual planar correction. For the eight issued hard poses $h$, constant half-strength poses $c$, and tapered poses $e$, set $g=\|e_{{xy}}-h_{{xy}}\|_F/\|c_{{xy}}-h_{{xy}}\|_F$ and issue $h+g(c-h)$ at every time. Headings use a shortest-arc interpolation with the same $g$. The zero-denominator convention sets $g=0$ and was unused in these 12,146 scenes. The largest planar RMS mismatch was {g['maximum_actual_RMS_absolute_error_m']*1e6:.2f} micrometers. The control matches planar correction size. Angular correction size remains free.

The equal-displacement control scores {equal['scores']['human-v1-e10-matched-planar-rms-constant']['value']:.3f} PDMS. The temporal taper's difference from this control is {gap(m['score'])}. Its progress difference is {gap(m['ego_progress'])}, with drivable-area compliance {gap(m['drivable_area_compliance'])} and time to collision {gap(m['time_to_collision_within_bound'])}. The much smaller total difference after matching displacement limits the evidence that correction timing itself improves total PDMS.
"""
    (BASE/'v1-closure-evidence.tex').write_text(text)
    f=BASE/'closed-evidence.tex';body=f.read_text()
    if r'\input{v1-closure-evidence}' not in body:
        f.write_text(body.replace(r'\input{reference-gain-components}',r'\input{reference-gain-components}'+'\n'+r'\input{v1-closure-evidence}'))
if __name__=='__main__':main()
