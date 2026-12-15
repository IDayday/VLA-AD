"""Check primary numerical claims against accepted source receipts and report all tolerances."""
from pathlib import Path
import hashlib
import json
ROOT=Path(__file__).resolve().parents[1]
observations=[]
def check(path,keys,expected,tol):
    p=ROOT/path
    v=json.loads(p.read_bytes())
    for k in keys:v=v[k]
    if abs(v-expected)>tol:raise ValueError((path,keys,expected,v))
    observations.append(dict(path=path,field=keys,expected=expected,observed=v,absolute_tolerance=tol,
                             source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
for name,expect in [('v1-test',90.393),('v2-test',89.968),('v2-navhard',33.021)]:
    check(f'results/projection/clock-{name}/acceptance.json',['arm_metrics','anchored','value'],expect,.0006)
for name,expect in [('v1-test',90.501),('v2-test',84.877),('v2-navhard',29.478)]:
    check(f'results/projection/clock-{name}/acceptance.json',['arm_metrics','bb','value'],expect,.0006)
for name,expect in [('v1',90.033),('v2',86.261)]:
    check(f'results/public_recog/dlc-score-{name}/acceptance.json',['cells','anchored','value'],expect,.0006)
check('results/motion-quality/summary.json',['tracker_p95_abs_long_jerk','bb','mean'],1.629,.0006)
check('results/motion-quality/summary.json',['tracker_p95_abs_long_jerk','anchored','mean'],.570,.0006)
check('results/partial-id-v2.json',['full','clock_upper','mean'],-.019963,.000001)
check('results/chord-audit.json',['with_predecessor_under_5cm'],11477,0)
check('results/analysis-main/summary.json',['support','n'],11373,0)
check('results/analysis-main/summary.json',['sessions'],44,0)
check('logs/hug/h81-a1/factorial-summary.json',['episodes'],324,0)
check('logs/hug/h81-a1/executed-motion.json',['arms','ba','full_episode','p95_abs_jerk_mps3','paired_delta'],-.329,.0006)
check('results/standalone-clock-replay.json',['max_waypoint_error'],0.,0.)
check('results/v2/recording-test/ec-audit.json',['pairs'],10040,0)
for version,values in ((1,{"aa":86.057,"bb":90.524,"anchored":90.144}), (2,{"aa":86.345,"bb":82.611,"anchored":86.333,"rlsmooth":87.616,"low":87.764,"own_phase":84.284,"matched_phase":81.064})):
    for arm,value in values.items():
        check(f"results/public_recog/dlc-raw-score-v{version}/acceptance.json",["cells",arm,"value"],value,.0006)
check("results/metric-aware-bounds.json",["results","4.5","intervals","clock_high","hi"],-.00263,.00002)
check("results/projection/disjoint-recordings-tune.json",["cohorts","TUNE","recordings"],32,0)
check("results/projection/disjoint-recordings-tune.json",["cohorts","TUNE","observations"],17475,0)
check("results/hug/controller-command-replay/acceptance.json",["pairs"],322,0)
check("results/hug/controller-command-replay/acceptance.json",["validation","matched"],610,0)
check("logs/hug/clock81-a1/executed-motion.json",["arms","anchored","full_episode","p95_abs_jerk_mps3","paired_delta"],.077,.0006)
check("results/v2/dlc-qwen-navhard-20261122/acceptance.json",["groups"],225,0)
check("results/v2/dlc-qwen-navhard-20261122/acceptance.json",["cells","ext_ba","value"],34.120,.0006)
check("results/motion-quality/public-recog-raw/summary.json",["jerk95","bb","mean"],1.794,.0006)
check("results/motion-quality/public-recog-raw/summary.json",["jerk95","anchored","mean"],.920,.0006)
check("logs/hug/pace81-a1/pace-transfer-summary.json",["pairs","bba_minus_bb","metrics","p95_abs_jerk_mps3","delta"],.424,.0006)
check("logs/hug/pace81-a1/pace-transfer-summary.json",["pairs","bba_minus_ba","metrics","p95_abs_jerk_mps3","delta"],.753,.0006)
check("results/path-preservation/qwen-summary.json",["groups","turning","percentiles_m","anchored_tracked_max_m","median"],.061,.0006)
check("results/path-preservation/qwen-summary.json",["groups","turning","percentiles_m","rlsmooth_tracked_max_m","median"],.351,.0006)
check("logs/hug/confirm48-b1/confirmatory-summary.json",["n"],48,0)
check("logs/hug/confirm48-b1/confirmatory-summary.json",["primary","mean"],-.2143,.00006)
check("logs/hug/confirm48-b1/confirmatory-summary.json",["primary","ci95",1],-.0594,.00006)
check("logs/hug/confirm48-b1/confirmatory-summary.json",["comparisons","ba_minus_bb","common_prefix","p95_abs_jerk_mps3","mean"],-.1546,.00006)
check("logs/hug/uncapped-bba16-a1/pace-stopping-rule-effects.json",["comparisons","bba_minus_ba","common_prefix","p95_abs_jerk_mps3","mean"],.4343,.00006)
check("logs/hug/uncapped-bba16-a1/pace-stopping-rule-effects.json",["comparisons","bba_minus_ba","full_episode","p95_abs_jerk_mps3","mean"],.4094,.00006)
check("logs/hug/rankmatched-bab16-v1/rankmatched-factorial-effects.json",["n"],16,0)
check("logs/hug/rankmatched-bab16-v1/rankmatched-factorial-effects.json",["estimates","whole","p95_abs_jerk_mps3","contrasts","budget_main_A_minus_B","mean"],-.4123,.00006)
check("logs/hug/rankmatched-bab16-v1/rankmatched-factorial-effects.json",["estimates","whole","p95_abs_jerk_mps3","contrasts","budget_pace_interaction","mean"],.0057,.00006)
check("logs/hug/rankmatched-bab16-v1/rankmatched-factorial-effects.json",["estimates","whole","p95_abs_jerk_mps3","cells","bab"],1.8101,.00006)
out=ROOT/'delivery/claim-audit.json'      ;out.write_text(json.dumps(dict(status='accepted',checks=observations),indent=2))
print(len(observations),'primary numerical fields verified')
