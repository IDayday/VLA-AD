"""Publish self-contained HUG evidence with immutable raw-source checks and explicit pending panels."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import fcntl
import json
import time
from pathlib import Path

from executed import estimator,native_reference
from domains import source_map
from exposure import audit as rank_exposure

TASK=Path(__file__).resolve().parents[2]
LOGS=TASK/"logs/hug"
OUT=TASK/"results/hug"
QUEUE=Path("/mnt/workspace/compute-pool/pools/main")
PREFIX="icml-drive-composition-1202-"
NODE="dlcapsaa397jh5ti-master-0"
METRICS=("hdscore","pdms","nc","dac","ttc","c","rc")
COMMON=("executed-motion.json","source-domain-sensitivity.json")
PANELS={
    "h81-a1":("hug81-factorial-a1","完整时钟与几何交换",("factorial-summary.json","historical-diagonals.json","executed-factorial.json")),
    "projection81-a1":("hug81-projection-a1","后训练修正的三次投影",("projection-summary.json","direct-executed-comparisons.json","executed-factorial.json")),
    "clock81-a1":("hug81-clock-a1","原生 RL 单头时钟与对照",("clock-summary.json","direct-executed-comparisons.json")),
    "calibrated81-a1":("hug81-calibrated-a1","NAVSIM TUNE 相位校准的零调参迁移",("direct-executed-comparisons.json",)),
    "replay16-a1":("hug16-native-repeat-a1","同密度原生 RL 空对照",("null-summary.json",)),
    "uncapped16-a1":("hug16-uncapped-a1","保留原迭代上限的非官方控制器敏感性",("stopping-rule-sensitivity.json","stopping-rule-executed-motion.json")),
    "pace81-a1":("hug81-normalized-pace-a1","固定本头路径与四秒行程的归一化时钟交换",("pace-transfer-summary.json",)),
    "confirm48-b1":("hug48-new-config-confirm-b1","新配置新种子的封存确认",("confirmatory-summary.json",)),
    "uncapped-ba16-a1":("hug16-uncapped-ba-a1","无墙钟控制器的 16 个 BA 补充",("ba-stopping-rule-effects.json",)),
    "uncapped-bba16-a1":("hug16-uncapped-bba-a1","无墙钟控制器的探索性 16 个归一化时钟 BBA",("pace-stopping-rule-effects.json",)),
    "rankmatched-bb16-v1":("hug16-rankmatched-bb-v1","无墙钟原生 RL 的逐场设备配对复跑",("native-repeat-identity.json",)),
    "rankmatched-bab16-v1":("hug16-rankmatched-bab-v1","同卡四格闭环行程与节奏",("rankmatched-factorial-effects.json","rankmatched-portable-verification.json"))
}
ARMS={"aa":"IL 原生","bb":"RL 原生","ab":"IL 路径与完整 RL 时钟","ba":"RL 路径与完整 IL 时钟",
      "low":"IL 加投影后的后训练修正","high":"IL 加互补修正","mid":"双头逐点中点","rlsmooth":"当前速度约束下直接拟合 RL 位姿",
      "anchored":"当前速度约束下拟合 RL 累积行程","free_clock":"自由初速度的单调三次时钟","retime":"局部平滑步速并保持总行程",
      "phase_rl":"固定 NAVSIM TUNE 系数的单头 RL 相位校准","bba":"RL 路径与原行程、IL 归一化进度","aab":"IL 路径与原行程、RL 归一化进度",
      "bab":"RL 路径与 RL 归一化进度，使用 IL 四秒行程"}

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def localfile(path):
    return str(path.relative_to(TASK))

def write(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(path)

def key(case):
    return case["scenario_id"],case["seed"],case["arm"]

def audit_panel(run,protocol,accepted,refresh=False):
    root=LOGS/run
    audit_path=root/"delivery-source-audit.json"
    fingerprint=sha(root/"acceptance.json")
    if audit_path.exists() and not refresh:
        prior=read(audit_path)
        if prior.get("acceptance_sha256")==fingerprint and prior.get("protocol_sha256")==sha(root/"protocol.json"):
            return prior
    cases=protocol["cases"]
    rows=accepted["receipts"]
    if not accepted["complete"] or accepted["episodes"]!=len(cases) or [r["case"] for r in rows]!=cases or len({key(c) for c in cases})!=len(cases):
        raise ValueError(f"Mismatch between declared and delivered cases in {run}")
    if accepted["protocol_sha256"]!=sha(root/"protocol.json"):
        raise ValueError(f"Protocol digest mismatch {run}")
    frames=0
    device_ids=set()
    for r in rows:
        p=Path(r["episode"]).resolve()
        if not p.is_relative_to(root/"episodes"):
            raise ValueError(f"Episode path outside panel: {p}")
        live=read(p/"COMPLETE.json")
        raw=read(p/"OFFICIAL_METRICS.json")
        if r["frames"]!=live["frames"] or r["evidence"]["rows"]!=r["frames"] or live["terminal"]!=r["terminal"] or live["simulator_seed"]!=r["simulator_seed"]:
            raise ValueError(f"Identity mismatch {p}")
        if any(r["score"][m]!=raw[m] or r["score"][m]!=live["raw_official_scores"][m] for m in METRICS):
            raise ValueError(f"Official scores mismatch {p}")
        for filename,expected in (("factor-plans.jsonl",r["evidence"]["trace_sha256"]),("data.pkl",live["data_sha256"]),("OFFICIAL_METRICS.json",live["official_metrics_sha256"])):
            if sha(p/filename)!=expected:
                raise ValueError(f"Source digest mismatch {p/filename}")
        if any(live[k]!=v for k,v in r["case"].items()):
            raise ValueError(f"Case receipt mismatch {p}")
        frames+=r["frames"]
        device_ids.add(live["device"]["uuid"])
    audit=dict(acceptance_sha256=fingerprint,protocol_sha256=accepted["protocol_sha256"],episodes=len(rows),frames=frames,
               checked_episode_scores=len(rows)*len(METRICS),checked_raw_files=len(rows)*3,device_count=len(device_ids),
               unique_decision_inputs="Per-step dual-head actions and submitted trajectories verified by the original panel worker. This audit additionally re-hashed each stored decision trace, executed state pickle and original official score.")
    write(audit_path,audit)
    return audit

def report(run,meta,native,groups,refresh=False):
    name,title,extras=meta
    root=LOGS/run
    contract=read(root/"protocol.json")
    rows=contract["cases"]
    name=PREFIX+name
    terminal=QUEUE/"results"/(name+".json")
    started=QUEUE/"claims"/name/"STARTED.json"
    queued=QUEUE/"tasks"/(name+".json")
    status=read(terminal)["status"] if terminal.exists() else "RUNNING" if started.exists() else "QUEUED" if queued.exists() else "MISSING"
    info=dict(title=title,task=name,queue_status=status,registration=localfile(root/"protocol.json"),
              registration_sha256=sha(root/"protocol.json"),protocol_kind="iteration_control_sensitivity" if run in ("uncapped16-a1","uncapped-ba16-a1","uncapped-bba16-a1","rankmatched-bb16-v1","rankmatched-bab16-v1") else "official_score_with_heading_corrected_controller",
              registered=len(rows),roster_reconstructions=len({c["reconstruction"] for c in rows}),seed=sorted({c["seed"] for c in rows}),arms=sorted({r["arm"] for r in rows}),
              first_case_extra_fields={k:v for k,v in contract.items() if k not in ("cases","hashes")},source_code_sha256=contract["hashes"])
    if started.exists():
        info["started_utc"]=read(started)["time"]
    if terminal.exists():
        record=read(terminal)
        if record["node"]!=NODE:
            raise ValueError(f"Wrong queue node: {record['node']}")
        info["ended_utc"]=record["time"]
    acceptance=root/"acceptance.json"
    if not acceptance.exists():
        info.update(scientific_status="awaiting_full_panel",accepted_episodes=len(list(root.glob("episodes/*/*/*/*/accepted.json"))))
        return info
    accepted=read(acceptance)
    info["accepted_episodes"]=accepted["episodes"]
    outputs=COMMON+extras
    required=[*outputs,"executed-motion-cases.jsonl"]
    missing=[n for n in required if not (root/n).is_file()]
    if missing:
        info.update(scientific_status="awaiting_planned_analysis",missing=missing)
        return info
    if status!="COMPLETE":
        info.update(scientific_status="awaiting_pool_terminal")
        return info
    audit=audit_panel(run,contract,accepted,refresh)
    info.update(scientific_status="verified",audit=audit)
    allrows=accepted["receipts"]
    baseline_run=native_reference(run)
    reference_rows=allrows if baseline_run==run else native if baseline_run=="h81-a1" else read(LOGS/baseline_run/"acceptance.json")["receipts"]
    base={key(r["case"])[:2]:r for r in reference_rows if r["case"]["arm"]=="bb"}
    actual={key(x["case"]):x for x in (json.loads(line) for line in (root/"executed-motion-cases.jsonl").read_text().splitlines())}
    if set(actual)!={key(r["case"]) for r in allrows}:
        raise ValueError(f"Executed-motion coverage differs from registration in {run}")
    activity={}
    initial={}
    stopping={}
    episodes=[]
    for arm in info["arms"]:
        cohort=[r for r in allrows if r["case"]["arm"]==arm]
        patterns=Counter((r["terminal"]["terminated"],r["terminal"]["truncated"],
                          r["terminal"]["collision"],r["terminal"]["route_completion"]>=1,
                          r["frames"]==400) for r in cohort)
        stopping[arm]=dict(min_steps=min(r["frames"] for r in cohort),max_steps=max(r["frames"] for r in cohort),
            patterns=[dict(terminated=t,truncated=u,final_collision=c,route_complete=e,at_400_step_cap=h,count=n)
                      for (t,u,c,e,h),n in sorted(patterns.items())])
        cases=[r["case"] for r in cohort]
        controls=[base[key(c)[:2]] for c in cases]
        activity[arm]={}
        initial[arm]={"pairs":len(cohort),**{field:sum(r["evidence"][field]==b["evidence"][field] for r,b in zip(cohort,controls))
                         for field in ("first_input_sha256","first_noise_sha256","first_reasoning_sha256")}}
        for metric in METRICS:
            stat=estimator(cases,[r["score"][metric] for r in cohort],[r["score"][metric] for r in controls])
            stat["reference_mean"]=stat.pop("bb_mean")
            activity[arm][metric]=stat
        for r,b in zip(cohort,controls):
            c=r["case"]
            if c["reconstruction"]!=b["case"]["reconstruction"] or r["simulator_seed"]!=b["simulator_seed"]:
                raise ValueError("Paired reference uses different environment")
            motion=actual[key(c)]
            d=Path(r["episode"])
            episodes.append(dict(scenario=c["scenario_id"],reconstruction=c["reconstruction"],source_group=groups["rows"][c["reconstruction"]]["source_group"],
                dataset=c["dataset"],arm=arm,policy_seed=c["seed"],simulator_seed=r["simulator_seed"],frames=r["frames"],
                score=r["score"],terminal=r["terminal"],actual_motion=motion["whole"],actual_motion_reference=motion["bb"],
                matched_time_motion=motion["common_prefix"],matched_time_motion_reference=motion["bb_common_prefix"],
                initial_hashes={k:r["evidence"][k] for k in ("first_input_sha256","first_noise_sha256","first_reasoning_sha256")},
                trace_sha256=r["evidence"]["trace_sha256"],episode=localfile(d)))
    info.update(official_metrics_vs_native_RL=activity,initial_hash_agreement_vs_native_RL=initial,episodes=episodes,
                observed_stopping_patterns=stopping,
                estimates={Path(n).stem:read(root/n) for n in outputs},
                artifacts={localfile(root/n):sha(root/n) for n in ["protocol.json","acceptance.json","delivery-source-audit.json",*required]})
    info["rank_time_exposure"]=rank_exposure(run,meta[0])
    info["artifacts"][localfile(root/"rank-time-exposure.json")]=sha(root/"rank-time-exposure.json")
    if run in ("uncapped16-a1","uncapped-ba16-a1","uncapped-bba16-a1","rankmatched-bb16-v1","rankmatched-bab16-v1"):
        settings=sorted(root.glob("rank-*/solver-settings.json"))
        if len(settings)!=16:raise ValueError("Missing one or more nonofficial solver receipts")
        first=read(settings[0])
        for path in settings:
            q=read(path);before,after=q["before"],q["after"]
            if q!=first or {k for k in before if before[k]!=after[k]}!={"max_solve_time"} or before["max_solve_time"]!=.05 or after["max_solve_time"] is not None or after["max_ilqr_iterations"]!=100 or after["convergence_threshold"]!=1e-6:
                raise ValueError("A rank changed more than the registered wall-time condition")
        info["solver_settings"]=dict(verified_ranks=16,settings=first,sha256={localfile(path):sha(path) for path in settings})
    portable_files={"rankmatched-bab16-v1":"rankmatched-four-cells.jsonl","uncapped-bba16-a1":"paired-stopping-pace-cases.jsonl","uncapped-ba16-a1":"stopping-rule-four-cells.jsonl","confirm48-b1":"paired-confirmation-cases.jsonl"}
    if run in portable_files:
        f=root/portable_files[run]
        info["portable_direct_case_table"]=[json.loads(line) for line in f.read_text().splitlines()]
        info["artifacts"][localfile(f)]=sha(f)
        verified_file=root/"portable-verification.json"
        if verified_file.is_file():
            verified=read(verified_file)
            if verified["table_sha256"]!=sha(f) or verified["scientific_summary_sha256"]!=sha(root/verified["scientific_summary"]):
                raise ValueError("Independent numerical reproduction and reported source digests differ")
            info["standalone_portable_check"]={k:v for k,v in verified.items() if k!="values"}
            info["artifacts"][localfile(verified_file)]=sha(verified_file)
    if run in ("uncapped-ba16-a1","uncapped-bba16-a1","rankmatched-bb16-v1","rankmatched-bab16-v1"):
        info["preoutcome_registration"]=read(root/"freeze.json")
        info["action_code_equivalence"]=read(root/"adapter-equivalence.json")
    if run=="confirm48-b1":
        info["selection"]=read(root/"selection.json")
        info["time_admission"]=read(root/"admission.json")
    usage=root/"utilization/summary.json"
    if usage.is_file() and read(usage).get("status")=="COMPLETE":
        info["gpu_utilization"]=read(usage)
    return info


def ci(row):
    return f'{row["paired_delta"]:+.3f} [{row["ci95"][0]:+.3f}, {row["ci95"][1]:+.3f}]'

def render(data):
    lines=["# HUGSIM 闭环结果与复核入口","",f'更新时间为北京时间 {data["asof_cst"]}。共注册 {data["registered_episodes"]} 个回合，已核对原始文件及分析的完整面板覆盖 {data["verified_episodes"]} 个回合。',
           "","[完整结构化证据](closed-loop-evidence.json) 使用官方评分、项目坐标约定修正的 iLQR 接口。常规面板沿用 50 ms 控制器墙钟上限，五个迭代敏感性与配对复核面板仅移除这项上限。该工作区复核件保留本地相对路径、原始来源摘要、运行节点和设备标识。文件纳入每个已验收回合的官方分数、执行运动、配对等时长数据、来源归属和决策 trace 摘要。每一组的 estimates 保留完整效应表；official_metrics_vs_native_RL 统一给出七项官方指标和对应原生 RL 的配对差，个别非官方组使用本控制器自己的原生 RL。","","| 面板 | 状态 | 已收 / 注册 | 重建 |","|---|---|---:|---:|"]
    for k,p in data["panels"].items():
        label={"verified":"原始文件与效应已核验","awaiting_full_panel":"运行中或排队","awaiting_planned_analysis":"队列已返回，分析在途","awaiting_pool_terminal":"等待队列回执"}[p["scientific_status"]]
        if p["scientific_status"]=="awaiting_full_panel":
            label={"RUNNING":"计算中","QUEUED":"已排队","MISSING":"尚未提交"}.get(p["queue_status"],p["queue_status"])
        lines.append(f'| {p["title"]} | {label} | {p["accepted_episodes"]}/{p["registered"]} | {p["roster_reconstructions"]} |')
    lines+=["","## 实际动作、到达与综合分数","","下表显示相对于相同控制器原生 RL 的配对差及 95% 区间。Jerk 使用各回合执行纵向速度的绝对 jerk 第 95 百分位，单位为 m/s³；到达指标按回合记录是否完成路线，差值为比例。完整行程长短可不同，等时长比较取每对较短的运行时间。这些区间覆盖各个预定比较，跨方法与跨指标的多重比较会进一步增加不确定性。","","| 面板 / 动作 | HD-score 差 | 实际 jerk 差 | 等时长 jerk 差 | 实际路线完成率差 | 实际无碰撞率差 |","|---|---:|---:|---:|---:|---:|"]
    for k,p in data["panels"].items():
        if p["scientific_status"]!="verified":continue
        for arm in p["arms"]:
            if arm=="bb" and k not in ("replay16-a1","rankmatched-bb16-v1"):continue
            m=p["estimates"]["executed-motion"]["arms"][arm]
            full=m["full_episode"];pref=m["common_prefix"]
            vals=[p["official_metrics_vs_native_RL"][arm]["hdscore"],full["p95_abs_jerk_mps3"],pref["p95_abs_jerk_mps3"],full["route_complete"],full["collision_free"]]
            lines.append(f'| {k} / {arm} | '+' | '.join(ci(v) for v in vals)+' |')
    lines+=["","## 新对照的阅读方式","",
            "- normalized pace 对照用 RL 自己的四秒行程与路径，只从 IL 取得归一化进度（BBA）；AAB 反向交换。BBA vs BB 与 BBA vs BA 在 pace-transfer-summary 的 pairs 中分列，同时给出真实 jerk、路线完成和 HD。geometry 字段量化末点误差与重采样折线弦长的变化。",
            "- 16 个原生重复按来源各取 4 个。null-summary 列出同一个 RL 决策器独立重跑时的 HD 差、首个发生变化的阶段以及单回合记录，可作为随机波动的实验参照。",
            "- 16 个重建的控制器敏感性对 AA、BB、anchored 与 phase_rl 共计 64 回合。官方流程使用 50 ms 墙钟上限；此处移除该项，保留 100 次迭代上限和 1e−6 收敛阈值。stopping-rule-sensitivity 及 stopping-rule-executed-motion 对照两种控制器内的策略差和判据改变后的差中差。"]
    pace=data["panels"]["pace81-a1"]
    if pace["scientific_status"]=="verified":
        lines+=["","### 固定距离与完整时钟的直接比较","","| 对照 | HD-score 差 | 实际 jerk 差 (m/s³) | 实际到达率差 | 实际无碰撞率差 |","|---|---:|---:|---:|---:|"]
        for contrast,q in pace["estimates"]["pace-transfer-summary"]["pairs"].items():
            nums=[]
            for field in ("hdscore","p95_abs_jerk_mps3","route_complete","collision_free"):
                v=q["metrics"][field]
                nums.append(f'{v["delta"]:+.3f} [{v["reconstruction_ci"][0]:+.3f}, {v["reconstruction_ci"][1]:+.3f}]')
            lines.append("| "+contrast+" | "+" | ".join(nums)+" |")
    null=data["panels"]["replay16-a1"]
    if null["scientific_status"]=="verified":
        q=null["estimates"]["null-summary"]
        lines+=["",f'原生重复的七项分数完全相同为 {q["exact_score_count"]}/{q["episodes"]}，HD 的有符号均差 {q["mean_hd_delta"]:+.4f} [{q["interval"][0]:+.4f}, {q["interval"][1]:+.4f}]；每对 HD 差的绝对值平均 {q["mean_absolute_hd_delta"]:.4f}。']
    supplement=data["panels"].get("uncapped-ba16-a1",{})
    if supplement.get("scientific_status")=="verified":
        q=supplement["estimates"]["ba-stopping-rule-effects"]["contrasts"]["whole"]["p95_abs_jerk_mps3"]
        lines+=["",f'同16个重建上，BA 相对 BB 的实际 jerk 差在常规停止规则下为 {q["official_ba_minus_bb"]["mean"]:+.3f}，移除墙钟限制后为 {q["uncapped_ba_minus_bb"]["mean"]:+.3f}；后者减前者为 {q["uncapped_minus_official_difference_in_differences"]["mean"]:+.3f} m/s³。完整区间、等时长、来源组与 HD 见 ba-stopping-rule-effects。']
    confirm=data["panels"].get("confirm48-b1",{})
    if confirm.get("scientific_status")=="verified":
        q=confirm["estimates"]["confirmatory-summary"]
        v=q["primary"]
        lines+=["","### 48 个新配置的预定主终点","",f'同一批48个重建更换场景配置与动作种子（每来源12个）。BA 相对 BB 的全回合实际 jerk 主效应为 {v["mean"]:+.3f} [{v["ci95"][0]:+.3f}, {v["ci95"][1]:+.3f}] m/s³。原配置同48个重建的效应为 {v["old_effect_on_same_reconstructions"]["mean"]:+.3f} m/s³。此处同时更换配置及种子，使用既有重建，单个因素与新采集会话的推广仍有待检验。']
    for panel,arm in (("h81-a1","ba"),("clock81-a1","anchored"),("calibrated81-a1","phase_rl"),("confirm48-b1","ba")):
        record=data["panels"][panel]
        if record["scientific_status"]!="verified":continue
        ds=record["estimates"]["source-domain-sensitivity"]["arms"][arm]
        lines+=["",f'### {panel} 中 {arm} 相对原生 RL 的来源一致性',"","| 来源 | 重建 / 已知或名义来源组 | 实际 jerk 差 | 到达率差 | HD 差 |","|---|---:|---:|---:|---:|"]
        for d,q in ds["by_domain"].items():
            m=q["metrics"]
            lines.append(f'| {d} | {q["n"]} / {q["source_groups"]} | {m["p95_abs_jerk_mps3"]["delta"]:+.3f} | {m["route_complete"]["delta"]:+.3f} | {m["hdscore"]["delta"]:+.3f} |')
        leave=[q["metrics"]["p95_abs_jerk_mps3"]["delta"] for q in ds["leave_one_domain_out"].values()]
        bounds=ds["overall"]["metrics"]["p95_abs_jerk_mps3"]["source_group_ci"]
        lines+=["",f'每次剔除一个来源，执行 jerk 的点差范围为 {min(leave):+.3f} 至 {max(leave):+.3f} m/s³。按所有已知或名义来源组重采样的总体区间为 [{bounds[0]:+.3f}, {bounds[1]:+.3f}] m/s³。']
    lines+=["","## 来源与不确定性","","每个主面板覆盖 81 个不同重建。KITTI-360 的 26 段来自同一原始 drive；nuScenes 的 18 段对应 14 个日志，另有 15 个 PandaSet 序列和 22 个 Waymo 段前缀。后两者较大的采集会话身份尚未证实。结构化证据在 source_provenance 记录全部对应关系、KITTI 帧重叠，且为每臂保留按域、剔除一个域及最佳可用来源分组重采样的结果。","","[原始来源分组](../../logs/hug/source-grouping.md) · [实际执行指标定义](../../logs/hug/executed-metrics.md) · [控制器回放与共享主机负载边界](../../logs/hug/controller-reproducibility.md) · [实际 rank、物理设备与时间邻近审计](../../logs/hug/assignment-and-clock.md) · [归一化进度注册](../../logs/hug/pace81-a1/registered-operator.md)","","## 重建与验收","","从任务包根目录运行 `python -B src/hug/delivery.py` 重建本文件和 JSON。首次汇总每个面板和最终使用 `--require-complete` 交付时，均逐回合核对七个评分，并重新计算原始控制 trace、执行状态和官方评分文件的 SHA-256。证据中提供注册与验收摘要。控制器的 16 个原生空对照、16 个重建上的非官方无墙钟限制对照均独立列示。"]
    if confirm.get("scientific_status")=="verified":
        lines+=["","独立复算只需 Python、NumPy、一份逐重建 JSONL 表与复算脚本。48 重建表含三个两两对照，每行保留同一重建在新旧配置中两臂的实际运动与官方分数。默认复算 BA 减 BB 的全回合 jerk，包括来源域内 10,000 次配对重采样区间，以及 5,000 次已知或名义来源组重采样区间。命令可另加 `--span paired-time` 或 `--span score --metric hdscore`。通用总表的区间使用 5,000 次重采样，末位与预注册主分析可能略有差别。","","```sh","python -B src/hug/reproduce_portable.py logs/hug/confirm48-b1/paired-confirmation-cases.jsonl --verify-summary logs/hug/confirm48-b1/confirmatory-summary.json","```","","[确认实验逐重建表](../../logs/hug/confirm48-b1/paired-confirmation-cases.jsonl) · [预定主次终点](../../logs/hug/confirm48-b1/confirmatory-summary.json) · [独立复算脚本](../../src/hug/reproduce_portable.py)"]
    if supplement.get("scientific_status")=="verified":
        lines+=["","同 16 个重建的停止规则表一行对应一个重建，包含常规与无墙钟两种控制器各自的 BA 和 BB。运行下列命令得到两种控制器下的配对差及其差中差。可另加 `--span four-time`，把四个回合截至相同的最短时长。","","```sh","python -B src/hug/reproduce_portable.py logs/hug/uncapped-ba16-a1/stopping-rule-four-cells.jsonl --verify-summary logs/hug/uncapped-ba16-a1/ba-stopping-rule-effects.json","```","","[无墙钟 BA 对同判据 BB 的逐回合数据](../../logs/hug/uncapped-ba16-a1/executed-motion-cases.jsonl) · [四条件逐重建表](../../logs/hug/uncapped-ba16-a1/stopping-rule-four-cells.jsonl) · [停止规则敏感性汇总](../../logs/hug/uncapped-ba16-a1/ba-stopping-rule-effects.json)"]
    pace_stop=data["panels"]["uncapped-bba16-a1"]
    if pace_stop.get("scientific_status")=="verified":
        lines+=["","### 归一化时钟与同设备的完整时钟","","这 16 个补充回合源于已观察到的 81 重建结果，是针对控制器的探索性复核。无墙钟 BBA 与先前无墙钟 BA 在相同重建上各自使用相同的设备与 worker，并按原场景顺序执行。两次运行的日历时间不同。下表为无墙钟控制器内的配对差与域内重采样区间。","","| 对照 | 实际 jerk 差 (m/s³) | 等时长 jerk 差 (m/s³) | HD 差 |","|---|---:|---:|---:|"]
        for key,stats in pace_stop["estimates"]["pace-stopping-rule-effects"]["comparisons"].items():
            terms=[stats[span][field] for span,field in (("full_episode","p95_abs_jerk_mps3"),("common_prefix","p95_abs_jerk_mps3"),("official","hdscore"))]
            lines.append("| "+key+" | "+" | ".join(f'{v["mean"]:+.3f} [{v["ci95"][0]:+.3f}, {v["ci95"][1]:+.3f}]' for v in terms)+" |")
        lines+=["","[逐重建两两配对表](../../logs/hug/uncapped-bba16-a1/paired-stopping-pace-cases.jsonl) · [效应及来源组区间](../../logs/hug/uncapped-bba16-a1/pace-stopping-rule-effects.json) · [物理设备与实际分配](../../logs/hug/uncapped-bba16-a1/rank-time-exposure.json)。可用上述独立复算脚本在该表上指定 `--contrast bba_minus_bb` 或 `--contrast bba_minus_ba`。"]
    cube=data["panels"]["rankmatched-bab16-v1"]
    if cube["scientific_status"]=="verified":
        q=cube["estimates"]["rankmatched-factorial-effects"]
        lines+=["","### 四格同设备的行程与节奏","",f'同行程/节奏复核覆盖 {q["n"]} 个固定重建，四个策略条件对每个重建都使用相同物理设备。四格均使用 RL 路径。BA 使用 IL 四秒行程和 IL 归一化进度，BBA 使用 RL 行程和 IL 进度，BAB 使用 IL 行程和 RL 进度，BB 保留 RL 原始计划。较早 BB 与设备配对后的新 BB 全回合执行状态和候选计划逐值完全相同的有 {q["repeat"]["exact_trajectory_count"]}/16。',"","| 实际 P95 纵向 jerk 差 (m/s³) | 全回合 | 四臂同长 |","|---|---:|---:|"]
        for key,label in (("budget_A_minus_B_at_pace_A","IL 节奏下，IL 减 RL 行程"),("budget_A_minus_B_at_pace_B","RL 节奏下，IL 减 RL 行程"),("pace_A_minus_B_at_budget_A","IL 行程下，IL 减 RL 节奏"),("pace_A_minus_B_at_budget_B","RL 行程下，IL 减 RL 节奏"),("budget_pace_interaction","行程与节奏的差中差")):
            values=[q["estimates"][span]["p95_abs_jerk_mps3"]["contrasts"][key] for span in ("whole","four_way_common_prefix")]
            lines.append("| "+label+" | "+" | ".join(f'{v["mean"]:+.3f} [{v["ci95"][0]:+.3f}, {v["ci95"][1]:+.3f}]' for v in values)+" |")
        lines+=["","[四格逐场数据](../../logs/hug/rankmatched-bab16-v1/rankmatched-four-cells.jsonl) · [完整效应、来源分组和执行条件](../../logs/hug/rankmatched-bab16-v1/rankmatched-factorial-effects.json) · [原生 RL 逐帧配对复跑](../../logs/hug/rankmatched-bb16-v1/native-repeat-identity.json) · [独立 NumPy 复算脚本](../../src/hug/rankmatched/reproduce.py)"]
    return "\n".join(lines)+"\n"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-complete",action="store_true")
    args=p.parse_args()
    if args.require_complete:
        while True:
            missing=[(run,nm) for run,(_,_,needed) in PANELS.items() for nm in ("acceptance.json","executed-motion-cases.jsonl",*COMMON,*needed) if not (LOGS/run/nm).is_file()]
            if not missing:break
            for run,_ in missing:
                label=PREFIX+PANELS[run][0]
                result=QUEUE/"results"/(label+".json")
                if result.is_file() and read(result)["status"]!="COMPLETE":
                    raise RuntimeError(f"Final delivery blocked by unsuccessful task {label}")
            time.sleep(20)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        publish(args.require_complete)

def publish(require_complete):
    groups=source_map()
    native=read(LOGS/"h81-a1/acceptance.json")["receipts"]
    panels={k:report(k,spec,native,groups,require_complete) for k,spec in PANELS.items()}
    verified=sum(p["accepted_episodes"] for p in panels.values() if p["scientific_status"]=="verified")
    total=sum(p["registered"] for p in panels.values())
    extras=("density-comparison.json","dsw-density-paired-double/controller-replay.json","dsw-density-paired-double/first-divergence.json",
            "dsw-uncapped-repeat2/same-density-determinism.json","pace81-a1/native-grid-check.json")
    data=dict(schema="hugsim-closed-loop-evidence-v1",asof_cst=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
              complete=verified==total,registered_episodes=total,verified_episodes=verified,panel_count=len(panels),
              arm_meanings=ARMS,source_provenance=groups,source_provenance_sha256=sha(LOGS/"source-groups.json"),
              controller_and_scorer="Official HUGSIM scoring with the project heading-axis-corrected iLQR tracking interface. The main configuration keeps the 50ms wall limit. Five controlled sensitivity and matched-device panels disable that single stopping condition.",
              interval_basis="Paired reconstruction-cluster percentile bootstrap. Balanced 16- and 48-reconstruction comparisons hold four source counts fixed where declared; the source-domain tables also group documented shared drives and logs. The component-specific tables contain their own confidence procedure. These intervals describe sampling variability; they do not cover uncontrolled scheduling or iLQR wall-clock variation.",
              interpretation="Composition fixes the source of a component at each observed state. Closed-loop arms can visit different later states. Official planned-trajectory comfort and NC differ from measured executed longitudinal jerk and actual episode collisions.",
              units=dict(hdscore="0..1",route_completion="raw route ratio",collision_free="actual executed episode indicator",
              p95_abs_jerk_mps3="m/s^3",p95_abs_accel_mps2="m/s^2",mean_speed_mps="m/s",duration_s="seconds",distance_m="metres"),
              panels=panels,reproducibility={str(n):read(LOGS/n) for n in extras},
              reproduction_code=localfile(Path(__file__).resolve()))
    if require_complete and not data["complete"]:
        raise RuntimeError(f'Only {verified}/{total} episodes have completed every registered audit')
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/"closed-loop-evidence.json",data)
    readme=OUT/"README.md"
    tmp=readme.with_suffix(".tmp");tmp.write_text(render(data));tmp.replace(readme)
    print(f'{verified}/{total} verified, {OUT/"closed-loop-evidence.json"}',flush=True)

if __name__=="__main__":
    main()
