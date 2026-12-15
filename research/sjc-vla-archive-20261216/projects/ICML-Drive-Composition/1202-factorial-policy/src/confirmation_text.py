"""Render the registered changed-configuration comparison from the accepted episode records."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/"logs/hug/confirm48-b1"
result=json.loads((folder/"confirmatory-summary.json").read_bytes())
assert result["n"]==48 and result["episodes"]==144 and len(result["domains"])==4
assert set(result["all_three_first_hash_matches"].values())=={48}
primary=result["primary"]
pair=result["comparisons"]["ba_minus_bb"]
cubic=result["comparisons"]["anchored_minus_bb"]
def f(x):return f"{x:.3f}"
def signed(x):return f"{x:+.3f}"
def interval(value,key="ci95"):
    return "["+", ".join(f(a) for a in value[key])+"]"
def effect(s):return f"{signed(s['mean'])} {interval(s)}"
def hd_effect(s):return f"{s['mean']:+.4f} {interval(s)}"
def math_effect(s):return r"\("+effect(s)+r"\)"

if primary["ci95"][1]<0:
    conclusion="The registered criterion for lower executed jerk is met."
    chinese="按域内重采样的 95% 区间上界低于零，达到预定的降 jerk 判据。"
elif primary["ci95"][0]>0:
    conclusion="The new estimate favors native RL on the primary endpoint."
    chinese="按域内重采样的 95% 区间整体高于零，预定主端点在本组偏向原 RL。"
else:
    conclusion="The registered criterion for lower executed jerk is not met."
    chinese="按域内重采样的 95% 区间包含零，尚未达到预定的降 jerk 判据。"
hd=pair["official"]["hdscore"]
prefix=pair["common_prefix"]["p95_abs_jerk_mps3"]
anch=cubic["full_episode"]["p95_abs_jerk_mps3"]
primary_tex=(
    r"\paragraph{Changed configurations and action noise.}"+"\n"
    +"After observing the initial panel, we registered whole-clock versus native RL executed jerk as the primary endpoint "
    +"on 48 unused configurations of previously evaluated reconstructions, 12 per source dataset, with a new action seed. "
    +f"The new comparison gives {f(primary['arm_mean'])} versus {f(primary['comparator_mean'])} m/s$^3$, "
    +f"a paired difference of {math_effect(primary)} "
    +f"(source-group interval {interval(primary,'source_group_ci')}). {conclusion} "
    +f"On equal-duration prefixes the jerk difference is {math_effect(prefix)}. Ten versus eleven runs are collision-free; the HD-score change is {hd_effect(hd)}. The measured-speed cubic's jerk change is "
    +f"{math_effect(anch)} on the same fresh cohort.\n")
(ROOT/"paper/sections/closed-confirm.tex").write_text(primary_tex)
old=primary["old_effect_on_same_reconstructions"]
shift=primary["new_minus_old_effect"]
appendix=(
    r"\paragraph{Predeclared repeat on changed configurations.}"+"\n"
    +"From 353 eligible operationally different configurations we drew one per reconstruction by a salted hash, stratifying reconstruction selection by source. "
    +"The primary comparison uses a 10,000-draw domain-stratified bootstrap across the 48 configurations. "
    +f"A second bootstrap clusters {result['distinct_documented_or_nominal_sources']} known or nominal sources. "
    +"The initial three-arm inputs and action-noise hashes agree within all 48 configurations. Changing the native scenario changes the traffic initialization as well as "
    +"the explicit action seed. Three old nuScenes configurations also differed from their new partners in the map-loading flag. "
    +f"The complete-clock jerk contrast on the same 48 reconstructions in the original panel was {math_effect(old)}. "
    +f"The new minus old contrast is {math_effect(shift)}. On new matched-duration prefixes, the contrast is {math_effect(prefix)}. "
    +"Whole episodes average 11.17 s for the transplant and 11.98 s for native RL. Twenty-nine of 48 paired jerk values are lower and nineteen are higher. The new scripts and seed change together on existing reconstructions.\n")
(ROOT/"paper/sections/confirmation-details.tex").write_text(appendix)
rel="../../../"+ROOT.name
text=[
    '<h3>48 组新配置的独立运行</h3>',
    '<p>看完首批 81 个重建后固定主端点，再从 353 个符合条件、此前未使用的场景配置中，根据固定哈希选择 48 个重建的第二个配置，每个数据来源 12 个。原 RL、完整监督时序与单头三次时钟各重新闭环驾驶一次，144 个回合全部验收，48 组首帧输入和噪声均对齐。重建图像来源与首轮重合，实验同时更换场景脚本、交通初始化和动作种子。</p>',
    f'<p>完整监督时序相对原 RL 的全回合实测 jerk 为 {f(primary["arm_mean"])} 对 {f(primary["comparator_mean"])} m/s³，配对差 {effect(primary)}。{chinese} 按 {result["distinct_documented_or_nominal_sources"]} 个已知或名义来源聚类，区间为 {interval(primary,"source_group_ci")}。同长前缀结果 {effect(prefix)} m/s³，HD-score 变化 {hd_effect(hd)}。单头三次时钟在同一面板的实际 jerk 差为 {effect(anch)} m/s³。</p>',
    f'<p>只看同样的 48 个重建，原配置和原种子下完整时序的 jerk 差为 {effect(old)}；换配置后的增量为 {effect(shift)} m/s³。<a href="{rel}/logs/hug/confirm48-b1/selection.json">封存抽样和主端点</a> · <a href="{rel}/logs/hug/confirm48-b1/confirmatory-summary.json">全量统计与来源区间</a></p>'
]
(ROOT/"report/hug-final.html").write_text("\n".join(text)+"\n")
print(primary_tex)
