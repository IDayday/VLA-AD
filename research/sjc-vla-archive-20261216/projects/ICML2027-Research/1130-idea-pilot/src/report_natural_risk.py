"""Format the natural-log risk experiment from its official and actor-level receipts."""
from build_motion_report import TASK, ci, detail, h, link, mean, number, para, read, table
from feedback_data import save_json


def risk():
    src = "results/natural-risk-panel/"
    new = src + "mixed-menu/"
    base = read(src + "summary.json")["populations"]
    mix = read(new + "summary.json")["populations"]
    probes = read(src + "probe-collision-contrast.json")["population_stats"]
    assert read(src + "acceptance.json")["cases"] == read(new + "acceptance.json")["cases"] == 96
    body = h("在自然交通中寻找有分歧的候选") + para(
        "用过去 1.5 秒的交通记录，从 17,024 个锚点中选取 96 个不同完整行程。前车追近、横穿或切入各 48 景。"
        "每景从真实相机输入生成四条 Qwen 轨迹，再给首条做三种变速。另执行四个通用加速度探测。"
        "选择与输入先锁，随后用官方 NAVSIM 独立评分。官方责任碰撞分项低于 1 记为受罚。")
    rows = []
    for k, title, pk in (("full", "全部", "all"), ("closing_lead", "同向追近", "closing_lead"),
                         ("crossing_cut_in", "横穿或切入", "crossing_cut_in")):
        a, b, p = base[k], mix[k], probes[pk]
        rows.append([title, str(a["n"]), str(p["any_probe_collision_cases"]),
                     str(a["mixed_official_collision_cases"]), str(b["mixed_binary_safety_in_twelve_cases"]),
                     f'{b["mixed_candidate_contact_count"]}/{12*a["n"]}'])
    body += table(["入组条件", "行程数", "四探测中有责任扣分的场景", "七候选有分歧的场景",
                   "十二扰动有分歧的场景", "扰动获责任扣分"], rows, bold=(0,))
    body += para("七条原生及重定时候选共有 672 个目标，无一受到官方责任碰撞扣分。"
                 "因此追加同一批真实日志的新菜单，以原生首条和每条通用控制为端点，在相同时间的姿态上取 25%、50%、75% 三种插值。"
                 "这十二种轨迹是人为施加的扰动。全部 1,152 个新目标在打开评分前固定，无重复或与端点重合。"
                 "59 个场景出现可区分的责任碰撞结果。"+link(src + "findings.md", "原生与探测") + " · " +
                 link(new + "candidate-lock.json", "新菜单冻结记录") + " · " + link(new + "findings.md", "扰动评分结果"))
    r = mix["full"]["policies"]
    rows = []
    for k, title in (("original_p", "保留 Qwen 原生首条"), ("medoid_with_p", "在原生首条与 12 个扰动中选几何共识"),
                     ("four_all", "四次探测监督的冻结学生"), ("complete_all", "完整恢复监督的冻结学生")):
        rows.append([title, number(mean(r[k]["pdms"])), str(r[k]["collision_count"]), ci(r[k]["pdms_minus_original_p"], 2, True)])
    body += detail("原生计划与扰动同时可选时，冻结的视觉学生如何驾驶",
                   table(["全域策略", "平均 PDMS", "96 次选择中有责碰撞", "相对原生首条（点）"], rows) +
                   para("直接在新菜单范围内使用源域训练的视觉学生，选中的计划明显退步。仅在中央前车检测符合条件时启用完整监督学生，其余回退到几何共识，也只得到 " +
                        number(mean(r["complete_front"]["pdms"])) + " 点。七个原生及变速候选内的完整学生为 " +
                        number(mean(base["full"]["policies"]["complete_all"]["pdms"])) + " 点，相对原生首条的区间跨零。"
                        "扩大候选的动作差异，揭示了源域视觉评分器在自然场景中的失配。"+
                        link(new + "summary.json", "全部选择器与置信区间")))
    return body


def actor():
    src = "results/natural-actor-transfer/"
    base = read(src + "summary.json")["summary"]["all"]
    mix = read(src + "mix/summary.json")["summary"]["all"]
    body = h("单辆真实交通体是否接触") + para(
        "同一组日志另外复核入组时已指定的交通体。用 NAVSIM 的真实回放占用、多边形与官方跟踪器的自车姿态在 10 Hz 比较四秒内是否接触。"
        "原生七候选只有 1/672 项与指定对象接触，发生在 1.8 秒的横向相交，该项官方责任判定通过。"
        "十二扰动中有 126/1,152 项接触指定对象，其中 124 项同时受到全场景官方责任扣分。另有 77 项只在全场景受罚。")
    rows = []
    for k, title in (("A_fine", "仅用过去估计目标运动"), ("B_fine", "给出未来相对运动脚本")):
        for cohort, vals in (("七个原生及变速", base["teacher"][k]), ("十二个计划扰动", mix["method"][k])):
            rows.append([title, cohort, str(vals["labelled_clear"]), str(vals["labelled_contact"]),
                         str(vals["abstained"]), str(vals["missed_contact_called_clear"]), str(vals["true_contacts_among_abstentions"])])
    body += table(["教师的运动输入", "目标菜单", "证实通过", "证实接触", "拒答", "接触错判通过", "拒答中实际接触"], rows, left=(0,1))
    body += para("给出目标未来的相对平移、转角和可见掩码，仍对整批 126 个实际接触拒答。反过来，若把所有扰动一律判作通过，就会产生 126 个漏报。"
                 "这里的通过只指已指定的单个交通体。若完整未来多边形可直接读取，用它逐场计算十二个目标的中位时间为 " +
                 number(1000*mix["full_known_geometry_cost"]["median_s"], 3) + " 毫秒，宽范围教师为 " +
                 number(1000*mix["method"]["B_fine"]["blind_certificate_cost"]["median_s"], 1) + " 毫秒。"+
                 link("notes/natural-actor-transfer.md", "对象身份、未来脚本权限与插值") + " · "+
                 link(src + "mix/summary.json", "逐候选覆盖与正确性") + " · "+link(src + "endpoint-audit.json", "两种终点的核对"))
    return body


if __name__ == "__main__":
    save_json(TASK / "results/report-natural-risk.json", {"section": risk()})
    save_json(TASK / "results/report-natural-actor.json", {"section": actor()})
