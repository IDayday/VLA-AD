"""Report the verified closed-loop motion of the two-stage v2 readout and all full exposures."""
import json
from pathlib import Path

TASK=Path(__file__).resolve().parents[2]
OUT=TASK/'results/evening-scorecard/closed-deployment'
PAPER=TASK/'runtime/edge-closed-paper/source'


def read(path):
    return json.loads(path.read_bytes())


def contrast(d,n=3):
    return rf"${d['delta']:+.{n}f}\\,[{d['ci95'][0]:.{n}f},{d['ci95'][1]:.{n}f}]$"


def main():
    motion=read(OUT/'hug-epdms-matched-motion.json')
    survey=read(OUT/'complete-hug-family.json')
    mean=motion['means']
    paired=motion['effects']
    real=paired['v2_hard minus joint_one_third']
    controlled=paired['v2_hard minus joint_hard']
    j=survey['scores']['proposal-ensemble-se2-mean']
    assert motion['scenes']==survey['episodes']==436 and motion['reconstructions']==survey['reconstructions']==81
    no_collision=real['terminal_event_counts_and_additive_posthoc_contributions']['candidate_collision_0_reference_collision_0']
    text=rf"""\paragraph{{Why did the v2 hard readout lose closed-loop route completion?}}
The v2-only hard rule and the joint one-third rule scored {mean['v2_hard']['hdscore']:.4f} and {mean['joint_one_third']['hdscore']:.4f} HD in their first complete executions. Every initial observation and scenario matched. The mean arc length of the first four-second plan was {real['initial_plan_arc_m']['delta']:.2f} m longer for v2 hard. Across the resulting rollouts the vehicle traveled {abs(real['observed_distance_m']['delta']):.2f} m less between its first and last observed positions (difference {contrast(real['observed_distance_m'],2)} m). The episode-averaged fraction of ticks with longitudinal speed below 0.5 m/s in magnitude increased from {100*mean['joint_one_third']['stopped_steps']:.1f}\% to {100*mean['v2_hard']['stopped_steps']:.1f}\%. The fraction with a first waypoint more than 0.02 m behind the current vehicle increased from {100*mean['joint_one_third']['rearward_command_steps']:.1f}\% to {100*mean['v2_hard']['rearward_command_steps']:.1f}\%.

The v2 hard rule also had fewer terminal collisions ({round(436*mean['v2_hard']['terminal_collision'])} versus {round(436*mean['joint_one_third']['terminal_collision'])} of 436) but fewer episodes reaching 90\% of the route ({round(436*mean['v2_hard']['completed_90p'])} versus {round(436*mean['joint_one_third']['completed_90p'])}). The {no_collision['scenes']} scenarios where neither policy ended in a collision contribute {no_collision['contribution_to_total_HD_difference']['delta']:.4f} to the full-population HD difference. The terminal strata are defined by the observed outcomes. They describe the realized trajectories. Their frequencies would change under a different intervention.

Against the joint hard execution on the same ordered 16 physical accelerators, changing the score column and margin changes HD by {contrast(controlled['hdscore'],4)}. Its interval includes zero. On the same 436 episodes, changing the joint rule from hard execution to one-third interpolation gains {contrast(paired['joint_one_third minus joint_hard']['hdscore'],4)}. This isolates the larger of the two observed changes within the joint readout. It makes the stopping and first-waypoint behavior a testable explanation for the route loss.
    
\paragraph{{Full-suite comparison history.}}
The primary corrected-heading archive contains {survey['policies']} different G2 policies and {survey['executions']} completed full executions including the two registered repeats. It includes the original G2 expert and earlier readouts. For each policy we averaged all its registered executions on each episode and compared its HD with the same two-run joint hard control. Using the same 10,000 reconstruction resamples for every contrast, the 95th percentile of the largest absolute centered difference is {survey['simultaneous_radius']:.4f}. The joint one-third gain of {j['difference_from_same_six_joint_hard']:.4f} has a pointwise interval of $[{j['pointwise_ci95'][0]:.4f},{j['pointwise_ci95'][1]:.4f}]$ and a simultaneous interval of $[{j['finite_family_ci95'][0]:.4f},{j['finite_family_ci95'][1]:.4f}]$. The candidate roster accumulated adaptively and includes policies trained under different objectives. Both intervals condition on the realized fits and fixed-suite runs.
"""
    examples=read(TASK/'runtime/edge-target-explore/human-forward-prefix/three-physical-trigger-cases.json')['three_complete_true_source_examples']
    assert len(examples)==3 and sum(r['human_ground_truth_x_first_m']>.02 for r in examples)==1
    assert sum(abs(r['human_ground_truth_x_first_m'])<=.02 for r in examples)==2
    shifted=next(r for r in examples if r['stratum']=='offset-moved')['evaluated_commands']
    assert (shifted['hard']['actual_native']['drivable_area_compliance'],shifted['half']['actual_native']['drivable_area_compliance'])==(1.,0.)
    text+=r"""
\paragraph{Should the model push the first waypoint forward?}
We tested a source-only rule that moves the early waypoint toward the human-trained reference when a slow vehicle receives insufficient forward displacement. Across two source partitions of 640 observations each, including ordinary, low-speed, and perturbed observations, it activated three times. Only one recorded driver moved forward by more than 2 cm at that waypoint. In the other two cases the recorded displacement was within 2 cm of zero. In the one forward-moving case the stronger correction reduced the native drivable-area score from one to zero. This rule remained a source diagnostic. The result limits an interpretation of slow closed-loop motion as an instruction to accelerate at every near-stop.
"""
    (PAPER/'hug-role-motion.tex').write_text(text)

if __name__=='__main__':
    main()
