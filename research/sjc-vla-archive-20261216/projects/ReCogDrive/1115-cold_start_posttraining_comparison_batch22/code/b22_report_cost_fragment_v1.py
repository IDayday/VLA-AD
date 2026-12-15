"""Tables from per-route accepted costs; preparation/selection/search stay distinct."""
from b22_common_v1 import *


def fragment():
    reference = read(ROOT/'manifests/G1_REFERENCE_V1.json')
    assert sha(reference['source_delivery']['costs']['path']) == reference['source_delivery']['costs']['sha256']
    prior = read(reference['source_delivery']['costs']['path'])['groups']['G1_FULL_REFERENCE']
    terminal = prior['final_evaluation_separate']['allocated_GPU_hours']
    rows = ['<tr><td>G1表征修复</td><td>'+format(reference['budget_GPU_hours'],'.4f')+'</td><td>'+format(reference['budget_GPU_hours'],'.4f')+'</td><td>'+format(reference['construction_PFLOPs'],'.4f')+'</td><td>未计历史探索</td><td>开发工程另列</td><td>'+format(terminal,'.4f')+'</td><td>'+format(reference['budget_GPU_hours']+terminal,'.4f')+'</td></tr>']
    compute = []
    exposure = []
    prefixes = []
    accepted_count = 0
    for group in GROUPS:
        p = ROOT/'acceptance'/group/'FINAL_COSTS_V1.json'
        if not p.exists():
            rows.append('<tr><td>'+group+'</td><td colspan="7">完整课程及费用尚未独立验收；在途成本不视为零</td></tr>')
            continue
        d = read(p)
        assert d['status'] == 'PASS_B22_SINGLE_ROUTE_ALLOCATION_AND_NEURAL_COST_BOUNDARIES_WITH_CPU_LIMITS'
        accepted_count += 1
        values = [d['budget_selection_paid_construction_GPU_hours'],d['sufficient_selection_paid_construction_GPU_hours'],
            d['sufficient_selection_construction_PFLOPs'],d['LR_search_GPU_hours'],
            d['engineering_GPU_hours_in_task_ownership_scope'],d['terminal_evaluation_GPU_hours'],
            d['all_completed_owned_route_GPU_hours_including_search_engineering_terminal']]
        rows.append('<tr><td>'+group+'</td>'+''.join('<td>'+format(v,'.4f')+'</td>' for v in values)+'</tr>')
        segments = d['training_segments']
        assert segments and all(v['trainable_parameters'] == 33739011 for v in segments)
        allocated = max(v['peak_single_GPU_allocated_GiB'] for v in segments)
        reserved = max(v['peak_single_GPU_reserved_GiB'] for v in segments)
        resident = segments[0].get('cached_training_resident_parameters')
        resident_text = format(resident/1e6,'.4f') if resident is not None else '未记录'
        CPU = d['CPU_body_lower_bound_hours_by_phase'].get('formal_training')
        compute.append('<tr><td>'+group+'</td><td>PPU-ZW810E ×16</td><td>'+format(d['formal_training_wall_hours'],'.4f')+'</td><td>'+format(d['formal_training_GPU_hours'],'.4f')+'</td><td>'+format(d['formal_training_PFLOPs'],'.4f')+'</td><td>'+format(allocated,'.3f')+'／'+format(reserved,'.3f')+'</td><td>33.7390／'+resident_text+'</td><td>'+('未记录' if CPU is None else format(CPU,'.3f'))+'</td></tr>')
        cfg = read(ROOT/'configs'/group/'FORMAL_V1.json')
        seconds = 3600*d['formal_training_wall_hours']
        updates = d['actual_formal_updates']
        exposure.append('<tr><td>'+group+'</td><td>'+format(updates/1000,'.3f')+'</td><td>'+format(updates/cfg['updates_per_epoch'],'.2f')+'</td><td>85,813</td><td>'+format(d['valid_exposures'],',')+'</td><td>'+str(d['padding_exposures'])+'</td><td>'+format(d['valid_exposures']/seconds,'.2f')+'</td><td>'+format(seconds/updates,'.4f')+'</td></tr>')
        final = read(ROOT/'selection'/group/'FINAL_SELECTION_V1.json')
        for role,label in [('budget_selected','预算代表'),('sufficient_selected','充分代表')]:
            c = next(v for v in d['selected_weight_prefix_costs'] if v['role'] == role)
            prefixes.append('<tr><td>'+group+'</td><td>'+label+'</td><td>'+format(final[role]['update']/cfg['updates_per_epoch'],'.2f')+'</td><td>'+format(c['training_prefix_GPU_hours'],'.4f')+'</td><td>'+format(c['training_prefix_PFLOPs'],'.4f')+'</td><td>'+format(c['construction_and_prescribed_TUNE_prefix_GPU_hours'],'.4f')+'</td></tr>')
    if not compute:
        return ''
    return '<section id="accepted-costs"><h2>计算花在哪里：已验收'+str(accepted_count)+'／4条后训练路线</h2><p>构建费用包含本组必要原图条件、仅BAL需要的困难挖掘、正式训练及全部规定TUNE。预算列采用实际首个越界点，充分课程列包含为了完成选模而训练和评价的全课程；两个口径共享同一物理前缀，不能相加。PFLOPs为10¹⁵次神经浮点运算，包含声明的标量估计，不是PFLOP/s或硬件指令计量。</p><div class="table"><table><tr><th>方法</th><th>预算口径GPU-h</th><th>充分构建GPU-h</th><th>充分构建PFLOPs</th><th>LR搜索GPU-h</th><th>队列工程GPU-h</th><th>终评GPU-h</th><th>已记录总计GPU-h</th></tr>'+''.join(rows)+'</table></div><p class="small muted">总计范围：G1为既定配置本次复建＋终评，历史探索和公共预训练成本未知，不能把它们视为零；B22为本批拥有的完整已结束队列任务，含本批LR搜索／工程／终评。跨路线共享与DSW工程单列、无法完整拆分者明确保留限制，不将这列解读成包含所有历史研发的统一总成本。公平预算比较优先读取前两列及其实际超额。</p><details><summary>完整正式训练成本与规模（缓存条件训练，每卡一进程）</summary><div class="table"><table><tr><th>路线</th><th>设备</th><th>训练墙钟h</th><th>训练GPU-h</th><th>训练PFLOPs</th><th>Torch峰值alloc／reserved GiB</th><th>可训练／驻留 M</th><th>CPU body h下界</th></tr>'+''.join(compute)+'</table><table><tr><th>路线</th><th>更新k</th><th>名义epoch</th><th>TRAIN池</th><th>有效曝光</th><th>填充曝光</th><th>有效场景/s</th><th>分配墙钟s/更新</th></tr>'+''.join(exposure)+'</table></div><p>墙钟为实际训练段耗时之和，含加载与保存，不把并发验证时间相加冒充训练关键路径。吞吐按完整训练段计，不是纯GPU内核速度。每个名义epoch为85,813个有效抽样，BAL会重复困难样本；尾批无效样本排除梯度和有效曝光，但其实际执行计算已收费。数据覆盖及精确抽样另有全rank审计。</p><p>驻留参数指本次缓存动作头训练，包含原生冻结投影、RL固定参考等实际驻留参数；不等于部署时含视觉／语言骨干的整个VLA规模。表中Torch显存是每卡一个训练进程的allocated／reserved，未混入原图冷缓存的双进程或推理四进程。多进程推理的每worker峰值不是整卡同时峰值；未测驱动上下文与并发整卡峰值不虚填。</p><p>CPU实耗采用已记录父进程与模拟worker计时的下界；导入、未留receipt的失败与编排等未完全覆盖，不把CPU预留核时当实耗。GPU-h按真实设备分配时间，不按利用率打折；公开填充与保留空闲均不是科研GPU-h。</p></details><details><summary>选中权重的前缀费用：为何不能当作找到它的全部成本</summary><table><tr><th>路线</th><th>角色</th><th>选中epoch</th><th>权重训练前缀GPU-h</th><th>权重训练前缀PFLOPs</th><th>该点构建含TUNE前缀GPU-h</th></tr>'+''.join(prefixes)+'</table><p>前缀只说明这个权重生成到此时的计算。为判断它优于后续检查点，仍完成了主表所列预算前缀或充分课程；不能只报早期权重的便宜训练时间。CPU未逐检查点记录，未按比例伪摊。</p></details></section>'
