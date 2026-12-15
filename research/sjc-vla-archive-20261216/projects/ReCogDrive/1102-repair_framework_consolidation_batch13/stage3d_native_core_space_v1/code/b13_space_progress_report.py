"""Render the available space evidence while the frozen ordinary runs continue."""
from b13_common import *
from b13_report import write, table, e


def main():
    base = ROOT / 'stage3c_space_end_to_end'
    if (base / 'FINAL_ACCEPTANCE.json').exists():
        print('FINAL_REPORT_ALREADY_EXISTS_NO_CHANGE', flush=True)
        return
    libraries = [('匹配D48', ROOT / 'stage3_ablations/end_to_end/feedback/E1_DIRECTION_MATCHED')]
    libraries += [(name, base / 'feedback' / name) for name in ['SPACE_D64', 'SPACE_FULL384', 'ORIENT_R0', 'ORIENT_R1', 'ORIENT_R2']]
    behavior = []
    for label, folder in libraries:
        path = folder / 'merged/COMPLETE.json'
        if not path.exists():
            continue
        for row in read(path)['rows']:
            behavior.append([label, row['population'], row['scenes'],
                             f"{row['Base_PDMS']:.4f}", f"{row['Oracle_PDMS']:.4f}",
                             f"{row['Oracle_delta']:+.4f}"])
    errors = read(base / 'projection_error_decomposition_v1/COMPLETE.json')['summary']
    feature = [[row['space'], '训练拟合' if row['split'] == 'fit' else '会话留出', row['pairs'],
                f"{row['total_RMS']:.4f}", f"{row['perpendicular_floor_RMS']:.4f}",
                f"{row['parallel_error_RMS']:.4f}"] for row in errors]
    oof = []
    for label, folder in libraries[:3]:
        path = folder / 'BANK_SELECTION.json'
        if path.exists():
            row = read(path)
            oof.append([label, f"{row['weighted_TRAIN_OOF_Oracle_gain']:+.6f}",
                        row['families'].count('mlp'), row['families'].count('centroid_D0')])
    artifact = write('stage3c_space_end_to_end.html', '干预空间消融：随机朝向、D64与全维修复', [
        ('当前能说明什么', '<p><b>全维修复尚未被否定。</b>相同1807对状态与拟合预算下，全维MLP更能拟合训练配对、会话留出表征误差更大；但冻结专家库的完整TEST Oracle反而略高于匹配D48。表征坐标误差与实际修复价值不能等同。</p><p>三组随机朝向、D64和全维各自使用真实候选反馈，并从声明初始化重新训练三步辅助及普通选择器。普通TRAIN／TUNE／TEST和三训练种子仍在计算；本报告不把Oracle作为可部署成绩。</p>'),
        ('怎样做公平比较', table(['比较', '检验', '固定条件'], [
            ['D48／D64／全384维', '低维限制是否帮助学习共享修复规律', '相同1807对、全维方向K8、两族算子、每簇2000步、隐藏96、力度1.5'],
            ['原生主库／三个随机朝向', '已发现的干预方向是否有价值', '保留原算子48维坐标和修复范数，只更换384维内的正交朝向'],
        ]) + '<p>维度对照使用匹配E1 D48（三seed TEST 92.2046）；原生主库92.4074另为随机朝向的对应基线，二者归一化和拟合库不同。全384维直接使用恒等映射，不做SVD。随机朝向不是有效D48内部随机，也没有重新拟合最优随机空间算子。</p>'),
        ('完整真实反馈：训练与测试上限', table(['空间／方向', '人口', '场景', 'Base', 'Oracle', 'ΔBase'], behavior) + '<p>Oracle：先对每个候选平均S0—S4，再为每场景事后选一个候选并固定沿用。TRAIN是回测，TUNE／TEST按会话隔离于专家拟合。三个空间的Base完全相同。当前全维TEST上限略高，不足以证明其普通选择也更好；D64略低也不关闭所有高维修复。</p>'),
        ('未见会话的行为机会', table(['空间', '自然比例加权OOF Oracle增益', '入选MLP数', '入选方向中心数'], oof) + '<p>相同10,042例训练侧会话留出反馈，包含全部1850例S0失败和8192例自然参考。每个场景由未见其会话的空间／分组／算子产生；按真实失败比例加权。该数据参与冻结算子配置，不是独立测试，更不是普通路由成绩。</p>'),
        ('为何不能只看拟合误差', '<details><summary>展开同一384维物理误差与投影分解</summary>' + table(['空间', '样本关系', '配对数', '总残差RMS', '空间外无法表达部分RMS', '空间内预测误差RMS'], feature) + '<p>表中是原生MLP修复量、尚未施加整体力度和限幅。逐样本平方误差满足“总误差²＝空间外误差²＋空间内误差²”；表中均值RMS不能直接相加。全维没有投影缺失，但留出预测更难。GT优化状态只是有效反事实，不是唯一正确表征；坐标误差增加不必然降低PDMS。</p><p>全部528条逐簇、逐折、拟合／留出及优化成功端点固定点误差，保存在<code>' + e(base / 'generalization_audit_v1/COMPLETE.json') + '</code>。优化成功端点不是自然高分场景，固定点误差不能代替正常能力保持。</p></details>'),
        ('普通模型验收与结论边界', '<p>每个新库均从原RL动作头＋零适配训练三步辅助4轮，32768真实教师；评分交互及六头从原生DrivoR起步，在85813真实TRAIN上训练4轮。按完整TUNE选epoch，保留3训练seed；不沿用旧选择器。</p><p>最终同时检查全TRAIN、TUNE、TEST的普通均分和ΔBase、Oracle距离、训练波动与会话比较。训练与测试Base分布不同，不能仅用两者原始总分差证明过拟合。结论限于当前配对数量、算子、容量和预算。</p>'),
        ('证据入口', '<details><summary>冻结代码与独立复算</summary>' + ''.join('<p><code>' + e(path) + '</code></p>' for path in [base / 'CODE_BUILD.json', base / 'QUEUE_SCOPE_AUDIT.json', base / 'ALL_THREE_DIMENSION_ORACLE_AUDIT.json', base / 'generalization_audit_v1/COMPLETE.json', base / 'projection_error_decomposition_v1/COMPLETE.json']) + '</details>'),
    ], notice='全量Oracle与拟合／会话留出诊断已完成；普通模型端到端三种子评价仍在计算，暂不作最终优劣结论。')
    print('SPACE_PROGRESS_REPORT', artifact, flush=True)


if __name__ == '__main__':
    main()
