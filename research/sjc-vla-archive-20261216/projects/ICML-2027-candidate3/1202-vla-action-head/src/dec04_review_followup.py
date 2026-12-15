"""Format the post-review diagnostics separately from the frozen anonymous paper."""
from residual_panel import ROOT, read


EVIDENCE = ROOT/"evidence/resume-1204"
DEST = ROOT/"reviews/direct-f/follow-up-analysis.md"
LABELS = {"root":"分支起点", "one_edge":"恰一条前驱边", "two_edges":"恰两条前驱边",
          "three_or_more_exact":"至少三条，最近三条的相容判定完全一致",
          "three_or_more_discrepant":"至少三条，最近三条出现相容判定差异"}


def score(x):
    return f"{100*x:.3f}"


def change(entry):
    low,high = entry["ci95"]
    return f"{100*entry['difference']:+.3f} [{100*low:+.3f}, {100*high:+.3f}]"


def lines():
    history = read(EVIDENCE/"world4-history-strata.json")
    roots = read(EVIDENCE/"score-bounded-initials-and-roots.json")
    joint = read(EVIDENCE/"joint-recording-sensitivity.json")
    review = read(ROOT/"delivery/submission-f/review-acceptance.json")
    if review["same_file_direct_accepts"]!=2 or any(v["status"]!="PASS" for v in (history,roots,joint)):
        raise ValueError("Missing a verified first read or numerical follow-up")
    result = ["# 两次直接盲审后的补充分析","",
              f"两名独立审稿人阅读的 F 稿指纹为 `{review['paper_sha256']}`。下列分析对已冻结的预测按录制、起点和历史长度再分组。两名审稿人给出意见时尚未看过这些结果。",
              "", "## 告知分支起点会改变多少分", "",
              "两种重建均使用同一四帧请求、同一视觉分数和 β=.01。无起点标志时，每次请求都尝试重建上一动作。有标志时，分支起点直接选择当前基础动作，连续边仍采用同一重建。",
              "", "| 评测 | 起点 / 连续边 | 无起点标志 | 有起点标志 | 总变化 [95% 区间] | 起点对总分的贡献 | 连续边对总分的贡献 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    labels = {"TUNE-confirmation":"独立确认","TEST":"NAVTEST","NAVHARD":"NavHard 双阶段"}
    for scope,v in roots["matched_roots"].items():
        fields = v["common_root_minus_unflagged"]
        result.append(f"| {labels[scope]} | {v['roots']:,} / {v['edges']:,} | {score(v['scores']['reconstructed-all'])} | "
                      f"{score(v['scores']['reconstructed-common'])} | {change(fields['sum'])} | {change(fields['roots'])} | {change(fields['edges'])} |")
    result+=["", "起点标志分别改变确认集、NAVTEST、NavHard 的 369、289、558 条起点轨迹，三个集合中连续边上的当前轨迹改变数都是零。连续边仍可因上一动作不同而改变两帧舒适度。NavHard 的两阶段乘积与策略特有分支权重一起计算，表内以两种替换顺序的平均贡献逐组加回总差。区间按来源录制配对重采样，而非将同一录制的请求视为独立样本。",
             "", "## 当前连续历史与驾驶得分", "",
             "公开 World4Scorer 的五种策略使用相同的当前图像与候选。按官方原始记录内的相邻时间戳分组，每条前驱关系都与独立输入表核对。所有窗内策略可读取本请求的四个传感器时刻，即使评测调度自该处重新起步。表格每格为原生 ePDMS / 与在线策略物理轨迹完全相同的请求数。各行保留完整评测时的上一条发令。",
             "", "| 当前调度历史 | 请求数 | 来源录制 | 无历史 | 窗内一步 | 窗内两步 | 窗内三步 | 在线 | 三步减在线 [95% 区间] |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,v in [*history["by_history"].items(),("all",history["overall"])]:
        cells = " | ".join(f"{score(v['policies'][p]['mean_epdms'])} / {v['policies'][p]['same_poses_as_online']:,}" for p in history["arms"])
        effect = v["paired"]["window-3_minus_online"]["score"]
        result.append(f"| {LABELS.get(key,'全部')} | {v['requests']:,} | {v['recordings']} | {cells} | {change(effect)} |")
    one = history["identical_current_command"]["window-1"]["one_edge"]
    two = history["identical_current_command"]["window-2"]["two_edges"]
    cert = roots["world4"]["results"]["all_comparisons_exact"]
    result+=["", f"恰一条边时，一步回放的 {one['same_current']:,} 条当前轨迹全部命中在线轨迹，但有 {one['same_current_different_score']} 条请求仍得到不同总分，组平均相差 {score(one['full_stratum_epdms_difference_due_to_matched_current_rows'])}。恰两条边时，两步回放的 {two['same_current']:,} 条当前轨迹全部命中，仍有 {two['same_current_different_score']} 条得分不同。逐行核验发现，同一当前轨迹的所有单帧分量相同；前驱和当前均相同时，总分也逐行相同。",
             "", "## 有限候选证书与可行初始动作", "",
             f"在 6,700 个物理比较完全匹配的窗口中，按最早菜单的视觉分数和最大历史惩罚排除无法当选的命令后，64 个可能初始动作平均剩 {cert['initial_size_mean']:.2f} 个，中位数 {cert['initial_size_median']:.0f}。对一步、两步、三步，所有初始动作给出同一个终点的窗口数由 578、3,621、5,547 增至 901、3,928、5,667。其中三步的非基础动作唯一终点由 489 增至 {cert['bounded_singleton_nonbase']}。排除规则在全部 12,146 个实际在线选择中均保留真实选择。仍须另行检查窗口是否与原生三条比较边完全匹配。",
             "", "## 两项主指标的共同录制敏感性", "",
             "同一 β=.04 流式空间头在 12,146 个 NAVTEST 请求得 90.999，在 225 个 NavHard 两阶段组得 45.801。NavHard 的 34 个源录制全部也出现于 NAVTEST，另有 10 个录制仅出现于 NAVTEST。20,000 次分层重采样对共享录制在两个评测中同时抽取，保持每个请求和每个官方组的计分权重。",
             "", "| 评测 | 得分 [录制重采样 95% 区间] | 相对同头关闭记忆的增量 [95% 区间] | 逐一删去录制后的得分范围 | 仍过原门槛 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for k,label in (("navtest","NAVTEST"),("navhard","NavHard")):
        v = joint["results"][k]
        a,b = v["score"],v["gain_vs_same_visual_head_no_memory"]
        result.append(f"| {label} | {a['points']:.3f} [{a['ci95_points'][0]:.3f}, {a['ci95_points'][1]:.3f}] | "
                      f"{b['points']:+.3f} [{b['ci95_points'][0]:+.3f}, {b['ci95_points'][1]:+.3f}] | "
                      f"[{v['leave_one_out_score_range'][0]:.3f}, {v['leave_one_out_score_range'][1]:.3f}] | {v['leave_one_out_count_meeting_threshold']}/44 |")
    result+=["", f"共同删除同一个来源录制时，{joint['leave_one_out_joint_meet']}/44 次同时达到委托门槛，{joint['leave_one_out_joint_positive_gain']}/44 次两项增量均为正。门槛验收使用既定完整评测；区间只刻画这些录制在给定抽样规则下的敏感性。",
             "", "复算使用[历史分组与精确轨迹](../../evidence/resume-1204/world4-history-strata.json)、[根节点和初始集合](../../evidence/resume-1204/score-bounded-initials-and-roots.json)、[来源录制配对结果](../../evidence/resume-1204/joint-recording-sensitivity.json)与[44 次留一表](../../evidence/resume-1204/joint-recording-deletions.csv)。"]
    return result


if __name__=="__main__":
    DEST.write_text("\n".join(lines())+"\n")
