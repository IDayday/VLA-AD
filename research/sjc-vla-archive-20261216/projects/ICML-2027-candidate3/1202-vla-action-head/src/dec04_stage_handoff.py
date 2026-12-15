"""Record the requested quota-boundary handoff against the live approved job and frozen research receipts."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import os
import signal
import shutil
import time

from dec04_node import JOB,MARKER,NODE,OUT,POOL,ROOT
from pack_labels import atomic_json
from residual_panel import read,sha
from quota_at_boundary import stock_process
from dec04_current_edition import current


DELIVERY,CURRENT_CHECK,CURRENT_REVIEW = current()
BASE_NUMERICAL=ROOT/"delivery/submission-f"
REPORT = ROOT.parent/"doc/work-output/1202-vla-action-head/index.html"
QUEUE = POOL/"pools/main"


def task(task_id):
    spec = QUEUE/"tasks"/(task_id+".json")
    data=read(spec)
    if data["group"]!="c3-1204" or data["required_paths"]!=[str(MARKER)]:
        raise ValueError(f"Wrong workflow or node binding for {task_id}")
    claim=QUEUE/"claims"/task_id/"STARTED.json"
    result=QUEUE/"results"/(task_id+".json")
    record={"id":task_id,"submitted":data["submitted"],"after":data["after"],"gpus":data["resources"]["gpus"],
            "spec_sha256":sha(spec),"state":"QUEUED"}
    if claim.exists():
        owner=read(claim.parent/"OWNER.json")
        if owner["node"]!=NODE:raise ValueError("Not the authorized node")
        record.update(state="RUNNING",started=read(claim)["time"])
    if result.exists():
        outcome=read(result)
        if outcome["node"]!=NODE:raise ValueError("Completed on an unexpected node")
        record.update(state=outcome["status"],returncode=outcome["returncode"],exit_time=outcome["time"])
    return record


def read_hug():
    folder=OUT/"hug-online"
    gate=folder/"GATE-AUDIT.json"
    plan=folder/"full-plan.json"
    digest=sha(plan)
    visited=set()
    receipts=sorted((folder/"full/proof").glob("wave-*/PASS.json"))
    for p in receipts:
        d=read(p)
        if d["status"]!="PASS" or d["plan_sha256"]!=digest or d["outcomes_used_for_acceptance"] or len(d["indices"])!=d["pairs"]:
            raise ValueError("Invalid blind wave coverage")
        ix=set(d["indices"])
        if ix&visited or len(ix)!=d["pairs"]:raise ValueError("Overlapping HUGSIM pairs")
        visited.update(ix)
    expected=read(plan)["case_count_in_population"]
    if expected!=2180 or not visited.issubset(set(range(expected))):raise ValueError("Wrong frozen HUGSIM roster")
    prefix="c3-1204-hug-online-"
    queue=[task(prefix+f"wave-{i:02d}-v1") for i in range(1,29)]
    queue.extend(task(prefix+k+"-v1") for k in ("verify","release"))
    replacement=QUEUE/"tasks"/(prefix+"release-v2.json")
    if replacement.is_file():
        queue[-1]["superseded_by"]=replacement.stem
        queue.append(task(replacement.stem))
    repeats=[task(p.stem) for p in sorted((QUEUE/"tasks").glob(prefix+"repeat-*.json"))]
    repeat_plan=folder/"repeatability/PANEL.json"
    release=folder/"full/RELEASE.json"
    released=read(release) if release.is_file() else None
    if released and (len(visited)!=expected or released["status"]!="PASS" or released["all"]["sets"]!=expected):
        raise ValueError("HUGSIM scores require the full registered coverage")
    return {"coverage_proof_waves":len(receipts),
            "paired_configs_and_seeds":len(visited),"planned_pairs":expected,"passed_episodes":3*len(visited),
            "planned_episodes":3*expected,"plan_sha256":digest,"gate_sha256":sha(gate),"queue":queue,
            "repeat_queue":repeats,"repeat_panel_sha256":sha(repeat_plan) if repeat_plan.is_file() else None,
            "online_native_release":released["all"] if released else None,
            "online_native_sha256":sha(release) if released else None,
            "previous_base_vs_actual":[task(p.stem) for p in sorted((QUEUE/"tasks").glob("c3-1204-hug-prior-source-*.json"))]}


def manifest():
    checked=read(OUT/"delivery-check.json")
    review=read(DELIVERY/"review-acceptance.json")
    numbers=read(BASE_NUMERICAL/"numerical-reproduction.json")
    if (review["paper_sha256"]!=sha(DELIVERY/"manuscript.pdf") or review["same_file_direct_accepts"]!=2 or
        checked["same_file_direct_first_reads"]!=2 or checked["current"]["sha256"]!=sha(REPORT) or
        numbers["zip_sha256"]!=sha(BASE_NUMERICAL/"numerical-reproduction.zip")):
        raise ValueError("Delivery has changed since its final acceptance")
    fingerprints={str(p.relative_to(ROOT)):sha(p) for p in [
        DELIVERY/"manuscript.pdf",DELIVERY/"latex-source.zip",BASE_NUMERICAL/"numerical-reproduction.zip",
        DELIVERY/"review-acceptance.json",*[ROOT/r["review"] for r in review["direct_reviews"]],
        ROOT/"reviews/direct-f/follow-up-analysis.md",ROOT/"deploy/spatial-policy.json",
        OUT/"joint-recording-sensitivity.json",OUT/"world4-history-strata.json",OUT/"delivery-check.json",
        OUT/"augmented-api/full/opened.json",OUT/"stream-agent/TEST/opened.json",OUT/"stream-agent/NAVHARD/opened.json",
        OUT/"navsafe-renderer-pod.json",OUT/"utilization.json",ROOT/"results/benchmark-scoreboard/all-benchmarks.json"]}
    alpa=OUT/"alpa-online-observed/QUEUE-VERIFIED.json"
    v=read(alpa)
    aqueue=[task(Path(v[key]["path"]).stem) for key in ("gate_receipt","continuation_receipt")]
    if v["node"] not in (JOB,NODE):raise ValueError("AlpaSim registration bound to a different node")
    gpu=read(OUT/"utilization.json")
    snap={"captured_utc":datetime.now(timezone.utc).isoformat(),"job":JOB,"node":NODE,"accelerators":16,
          "weekly_quota":read(OUT/"quota-latest.json"),"quota_policy":read(OUT/"quota-policy.json"),
          "quota_boundary":read(OUT/"quota-at-boundary.json") if (OUT/"quota-at-boundary.json").is_file() else None,
          "primary_thresholds":{"NAVTEST_v2":90.7,"NavHard":45.0},"same_policy":"StreamingDrivingAgent beta .04",
          "deployed_models_points":numbers["recomputed"]["deployed_models_points"],"review_passes":review["same_file_direct_accepts"],
          "pdf_sha256":review["paper_sha256"],"externally_submitted":False,
          "human_author_signoff":"pending","sha256":fingerprints,"research_report_sha256":sha(REPORT),
          "joint_recordings":read(OUT/"joint-recording-sensitivity.json")["leave_one_out_joint_meet"],
          "hug_streaming":read_hug(),"alpa_streaming":{"accepted_dsw":read(OUT/"alpa-online-observed/single/PASS.json")["episodes"],
              "original_scenarios":875,"seeds":3,"primary_pair_planned":5250,"additional_planned":2625,
              "verified_spec_sha256":sha(alpa),"queue":aqueue,"primary_hours_estimate":v["primary_node_hours_interval"],
              "secondary_hours_estimate":v["secondary_node_hours_interval"],"lease_expiry_utc":v["lease_expires_utc"]},
          "official_navsafe":"unscored, no verified NRE 26.04 service on assigned PPU node",
          "cloud_utilization":{"since_resumed":gpu["since_resumed"],"last_60_minutes":gpu["last_60_minutes"]}}
    proxy=OUT/"navsafe-ppu-probe"
    if proxy.is_dir():
        pairs=sorted((proxy/"dsw").glob("*/PAIR.json"))
        if any(read(p)["status"]!="PASS_EXPERIMENTAL_PPU_PAIR" for p in pairs):
            raise ValueError("Unaccepted surrogate pair appeared among completed receipts")
        aux=sorted((QUEUE/"tasks").glob("c3-1204-*navsafe*.json"))
        snap["experimental_ppu_navsafe"]={"pairs_passed":len(pairs),"scoring_scope":"local PPU rendering only",
            "receipts":{str(p.relative_to(ROOT)):sha(p) for p in pairs},"queue":[task(p.stem) for p in aux]}
    supplement=ROOT/"delivery/interrupted-memory/receipt.json"
    if supplement.exists():
        supplemental=read(supplement)
        if supplemental["archive"]["sha256"]!=sha(supplement.parent/"reproduction.zip"):raise ValueError("State-loss replication was changed")
        snap["interrupted_memory"]={"test_primary":read(OUT/"interrupted-memory/TEST/opened.json")["pairwise"]["b01-p20"]["score"],
            "confirmation_primary":read(OUT/"interrupted-memory/TUNE-confirmation/opened.json")["pairwise"]["b01-p20"]["score"],
            "reproduction_zip_sha256":supplemental["archive"]["sha256"]}
        hard_result=OUT/"interrupted-memory/NAVHARD/opened.json"
        if hard_result.is_file():snap["interrupted_memory"]["navhard_primary"]=read(hard_result)["pairwise"]["b01-p20"]["score"]
    if (DELIVERY/"numerical-reproduction.json").is_file():
        record=read(DELIVERY/"numerical-reproduction.json");archive=DELIVERY/"numerical-reproduction.zip"
        if record["zip_sha256"]!=sha(archive) or record["paper_sha256"]!=review["paper_sha256"]:raise ValueError("Wrong current numerical supplement")
        snap["current_numerical_supplement"]={"sha256":sha(archive),"bytes":archive.stat().st_size}
    snap["recovery_queue"]=[task(p.stem) for p in sorted((QUEUE/"tasks").glob("c3-1204-*")) if
            p.suffix==".json" and any(k in p.name for k in ("outage-raw-api","single-pass-","issued-deadline-"))]
    for p in (OUT/"unflagged-common-recovery.json",OUT/"interrupted-memory/NAVHARD/opened.json",
              OUT/"interrupted-memory/deadline-dsw/PASS.json",OUT/"single-pass-recovery/deadline-dsw/PASS.json",
              OUT/"single-pass-recovery/TUNE-dev/opened.json",OUT/"single-pass-recovery/TUNE-confirmation/opened.json",
              OUT/"reachable-starts/results.json",OUT/"reachable-starts/real-requests/PASS.json",
              OUT/"reachable-starts/same-population.json",OUT/"recovery-issued-deadline/PASS.json",
              OUT/"reachable-starts/gap-by-history.json",ROOT/"reviews/revised-direct/response-h1.md",
              OUT/"reachable-starts/start-prior-sensitivity.json",OUT/"final-model-checkpoints.json",
              OUT/"independent-delivery-recheck.json",OUT/"corrected-release-dependencies.json",
              OUT/"hug-online/FULL-RELEASE-AUDIT.json",OUT/"four-slot-online-estimator/FINAL-RECEIPT.json",
              OUT/"recovery-issued-deadline-full/QUEUE-VERIFIED.json",ROOT/"results/benchmark-scoreboard/current.json"):
        if p.is_file():fingerprints[str(p.relative_to(ROOT))]=sha(p)
    snap["paper_edition"]=DELIVERY.name
    return snap


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    state=manifest()
    if not args.publish:
        atomic_json(OUT/"handoff-readiness.json",state)
        print(state["weekly_quota"],state["hug_streaming"]["paired_configs_and_seeds"],state["review_passes"],flush=True)
        return
    boundary=state["quota_boundary"]
    threshold=state["quota_policy"]["threshold_percent"]
    if not boundary or boundary["threshold_percent"]!=threshold or boundary["remaining_percent"]>threshold:
        raise ValueError("The currently authorized quota boundary has not occurred")
    timestamp=datetime.fromisoformat(boundary["reported_at_beijing"]).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory=ROOT/"delivery"/("quota-"+timestamp)
    directory.mkdir(exist_ok=True)
    archive=REPORT.parent/("archive-"+timestamp+".html")
    if archive.exists() and sha(archive)!=state["research_report_sha256"]:
        raise ValueError("The already frozen boundary report differs")
    if not archive.exists():shutil.copyfile(REPORT,archive)
    state.update(status="STAGE_HANDOFF",frozen_report=str(archive.relative_to(ROOT.parent)),
                 scientific_acceptance="two user-defined primary thresholds and two independent direct first reads of Weak Accept or higher on the same delivered PDF")
    if (directory/"manifest.json").exists():
        raise FileExistsError("A frozen handoff for this timestamp already exists")
    for path in (OUT/"quota-at-boundary.json",OUT/"delivery-check.json",OUT/"utilization.json",DELIVERY/"review-acceptance.json"):
        shutil.copyfile(path,directory/path.name)
    atomic_json(directory/"manifest.json",state)
    link=lambda p,label:f"[{label}]({os.path.relpath(p,directory)})"
    points=state["deployed_models_points"]
    hug=state["hug_streaming"]
    text=[
        "# 12 月 4 日周额度阶段交付","",
        f'北京时间 {boundary["reported_at_beijing"][:19].replace("T"," ")}，周额度剩余 {boundary["remaining_percent"]}%，到达本轮约定的 {threshold}% 边界。',
        '已在同一份匿名论文及附录上取得两次独立 6.2 Astra Max 首读。两人分别给出 '+
        '、'.join(f'{r["rating"]}（信心 {r["confidence"]}/5）' for r in CURRENT_REVIEW["direct_reviews"])+
        f'。正文及表图至第 {CURRENT_CHECK["last_main_body_page"]} 页，全稿 {CURRENT_CHECK["pages"]} 页。外部投稿及人类作者复核仍待完成。',
        "", "| 原生评测 | 同一连续发令模型 | 委托判据 |","| --- | ---: | ---: |",
        f'| NAVSIM v2 单阶段 ePDMS | {points["stream_navtest_v2"]:.3f} | ≥90.7 |',
        f'| NavHard 双阶段 ePDMS | {points["stream_navhard"]:.3f} | ≥45 |',
        f'| NAVSIM v1 PDMS | {points["stream_navtest_v1"]:.3f} | ≥93 |',
        "",f'严格独立四帧的扰动训练头也在 NavHard 得 {points["independent_navhard"]:.3f}。同一流式模型依赖分支内上一条实际发令，调用方在独立分支开始时重置状态。',
        "", "## 已封存材料","",
        " · ".join([link(archive,"触发时的正式研究报告"),link(DELIVERY/"manuscript.pdf","匿名论文与附录"),
                    link(DELIVERY/"latex-source.zip","LaTeX 源码"),link(DELIVERY/"numerical-reproduction.zip" if (DELIVERY/"numerical-reproduction.zip").is_file() else BASE_NUMERICAL/"numerical-reproduction.zip","数值复现包"),
                    link(DELIVERY/"review-acceptance.json","两份首读原文与隔离回执索引")]),
        "", " · ".join([link(ROOT/"results/benchmark-scoreboard/current.json","六项完整成绩及阈值"),
                        link(ROOT/"deploy/README.md","真实模型调用及权重"),
                        link(ROOT/"delivery/作者复核入口.md","作者复核入口")]),
        "", "## 仍在指定节点推进的零样本实验","",
        f'HUGSIM 连续发令测试已经验收 {hug["coverage_proof_waves"]}/28 波、{hug["paired_configs_and_seeds"]:,}/{hug["planned_pairs"]:,} 个场景与种子配对。'
        +(f'完整零样本 HD-Score 为无记忆 {hug["online_native_release"]["arm_means"]["tracked"]["hdscore"]:.5f}、'
          f'β=.01 {hug["online_native_release"]["arm_means"]["online-001"]["hdscore"]:.5f}、β=.04 {hug["online_native_release"]["arm_means"]["online-004"]["hdscore"]:.5f}。'
          if hug["online_native_release"] else '剩余配对的原生评测正在接续。')+link(OUT/"hug-online/full","HUGSIM 接续目录"),
        "", "AlpaSim 原 875 场、三个固定种子的无记忆与 β=.04 主比较计划 5,250 回合，β=.01 补充臂另有 2,625 回合。三臂 DSW 场景已经逐步核对，16 卡验证与共享队列后继可自行接续。"
        +link(OUT/"alpa-online-observed/QUEUE-VERIFIED.json","AlpaSim 登记与接续收据"),
        "", "NavSafe 正式分数仍缺本节点可用的官方 NRE 26.04 渲染服务。"
        +link(OUT/"navsafe-renderer-pod.json","官方渲染依赖核查"),
        "",f'所有正式任务只绑定 {NODE}，节点已保留。分配、近期利用率、任务依赖与各项 SHA-256 见[交付清单](manifest.json)。']
    if hug["repeat_queue"]:
        jobs="、".join(f'`{q["id"]}`' for q in hug["repeat_queue"])
        text+=["",f"收尾时已向同一节点追加 HUGSIM 重复性实验。作业为 {jobs}。它比较相同策略在相同场景、种子和控制器限时下的重复执行差异，等待主比较完成后运行。"
              +link(OUT/"hug-online/repeatability/PLAN.md","冻结设计及任务依赖")]
    if "experimental_ppu_navsafe" in state:
        aux=state["experimental_ppu_navsafe"]
        text+=["",f'NavSafe 的 PPU 替代引擎另有 {aux["pairs_passed"]} 个 DSW 配对通过，范围限于本地渲染条件。'
              +link(OUT/"navsafe-ppu-probe/PLAN.md","补充实验协议")]
    if "interrupted_memory" in state:
        g=state["interrupted_memory"]["test_primary"]
        text+=["",f'在固定 NAVTEST 日志中设定连续边有 20% 概率失去前一发令，四帧回退相对直接基础回退增加 {100*g["difference"]:.3f} ePDMS 点。'
              +link(ROOT/"delivery/interrupted-memory/reproduction.zip","中断实验数值复现包")]
    deadline_queue=OUT/"recovery-issued-deadline-full/QUEUE-VERIFIED.json"
    if deadline_queue.is_file():
        text+=["",f'额度触发时已为真实 500 毫秒发令实验登记 {len(read(deadline_queue)["specs"])} 个独立队列步骤。'
              '在完整开发集的 292 条分支上实际提交 4,731 次轨迹，再交给原生评分器，所有步骤绑定本轮节点。'
              +link(deadline_queue,"时限实验收据")]
    (directory/"README.md").write_text("\n".join(text)+"\n")
    monitor=read(OUT/"quota-processes.json")
    pid=monitor["workspace_watcher_pid"]
    if stock_process(pid,threshold):
        try:
            os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:
            pass
        for _ in range(25):
            if not stock_process(pid,threshold):break
            time.sleep(.2)
        stopped=not stock_process(pid,threshold)
        if not stopped:raise RuntimeError("The verified project watcher did not exit")
        result="stopped the project-owned strict watcher after the inclusive boundary"
    else:
        result="strict watcher already exited"
    atomic_json(directory/"quota-monitor-end.json",{"owned_pid":pid,"threshold":threshold,
                 "inclusive_event":boundary,"result":result})
    print(directory,state["weekly_quota"],state["hug_streaming"]["paired_configs_and_seeds"],flush=True)


if __name__=="__main__":
    main()
