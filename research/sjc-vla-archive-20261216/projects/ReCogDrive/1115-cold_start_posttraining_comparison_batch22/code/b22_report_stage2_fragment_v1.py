"""Single-S0 construction and cost-matched re-selection, separate from five-noise history."""
from b22_common_v1 import *
import html

def fragment():
    s=ROOT/'stage2_s0_feedback_v1';bp=s/'BUDGET_REFERENCE_S0_V1.json'
    if not bp.exists():return ''
    b=read(bp);g1=read(ROOT/'manifests/G1_REFERENCE_V1.json');budget=b['budget_GPU_hours']
    repair=s/'acceptance/REPAIR_S0_FULL_MODEL_V1.json';r=read(repair) if repair.exists() else None
    scores={v['population']:v['ePDMS'] for v in r['rows']} if r else {}
    old=199.9400766488888;oldpf=2462.939168165965
    rows='<tr><td>原五噪声G1</td><td>93.9679</td><td>93.5450</td><td>91.0302</td><td>199.9401</td><td>2,462.9392</td></tr>'
    rows+='<tr><td>TRAIN仅S0反馈，匹配F重新训练</td>'+''.join('<td>'+format(scores[p],'.4f')+'</td>' if p in scores else '<td>终评验收中</td>' for p in ['TRAIN','TUNE','TEST'])+f'<td>{budget:.4f}</td><td>{b["construction_PFLOPs"]:,.4f}</td></tr>'
    post=[]
    for g in GROUPS:
        p=s/'posttraining_S0COST'/g/'ACCEPTANCE_V1.json';sel=s/'posttraining_S0COST'/g/'SELECTION_V1.json'
        if not sel.exists():continue
        selection=read(sel);chosen=selection['selected'];q=read(selection['qualification']['path']);edge=q['points'][-1]
        accepted=read(p) if p.exists() else None
        post.append('<tr><td>'+g+'</td><td>'+format(chosen['update']/1341,'.3f')+'</td><td>'+format(chosen['ePDMS'],'.4f')+'</td><td>'+(format(accepted['TEST_ePDMS'],'.4f') if accepted else '终评验收中')+'</td><td>'+format(edge['cumulative_construction_GPU_hours'],'.4f')+'</td><td>'+(format(accepted['costs']['construction_PFLOPs'],',.4f') if accepted else '待验收')+'</td></tr>')
    sources=[('事前协议','PLAN.md'),('S0预算及未读取TEST声明','stage2_s0_feedback_v1/BUDGET_REFERENCE_S0_V1.json'),
        ('逐项新执行与复用原始卡时','stage2_s0_feedback_v1/costs/CONSTRUCTION_STAGE_LEDGER_V1.json'),
        ('实际调用数与图公式','stage2_s0_feedback_v1/costs/CONSTRUCTION_FLOPS_V1.json'),
        ('完整教师逐元素核查与A复用','stage2_s0_feedback_v1/acceptance/A_REUSE_DECISION_V1.json'),
        ('独立成本及TUNE冻结复核','stage2_s0_feedback_v1/acceptance/COST_FREEZE_INDEPENDENT_V1.json')]
    if r:sources.append(('匹配修复三集合独立验收','stage2_s0_feedback_v1/acceptance/REPAIR_S0_FULL_MODEL_V1.json'))
    evidence=''.join('<tr><td>'+label+'</td><td><code>'+html.escape(str(ROOT/path))+'</code></td></tr>' for label,path in sources)
    return f'''<section id="stage2-s0"><h2>第二阶段：TRAIN候选反馈只保留S0，能否降低构建成本？</h2>
<p>只减少<strong>TRAIN真实候选反馈的噪声轴</strong>。专家库、辅助三步课程、评分器初始化与训练预算保持不变；TUNE和最终TRAIN／TEST仍为完整五噪声，按S0摘要选择一个固定专家，再用于S0—S4。成本阈值在新模型TEST之前冻结。</p>
<table><tr><th>修复工作流</th><th>TRAIN</th><th>TUNE</th><th>TEST</th><th>构建＋规定TUNE／GPU-h</th><th>PFLOPs</th></tr>{rows}</table>
<p>构建＋验证卡时减少<strong>{old-budget:.4f} GPU-h（{100*(1-budget/old):.2f}%）</strong>；声明范围内算术估计减少{100*(1-b['construction_PFLOPs']/oldpf):.2f}%。二者比例不同：原图VLM、GT配对、辅助模型训练仍然需要执行，不能把整套旧工作流成本直接除以五。</p>
<details><summary>为何可以复用A，又为什么F必须重训？</summary><p>重新制作85,813例×33候选×单S0真实反馈。32,768例辅助教师的每个轨迹末端坐标均与原G1逐元素一致；训练条件、干预、初始化及课程身份也相同，因此复用原A和TRAIN／TUNE摘要。完整单方法账仍计入原A训练与摘要的原始实测费用，本次增量支出另列。F的真实分项与收益标签已经从五噪声均值变为S0，所以从公开Nav1初始化重新训练4轮，并完整评价E0—E4的TUNE后选定E4。没有复制S0标签冒充五次反馈。</p><p>CPU仿真、几何、I/O、RNG与通信不包含在神经网络FLOPs中，CPU时间按实际进程增量或明确下界另记。最终TRAIN／TEST、工程检查与超参数搜索不混入构建阈值。</p></details>
<h3>四条原后训练曲线按新阈值重选</h3>
<p>固定阈值为{budget:.4f} GPU-h。先只依据成本冻结候选前缀，再读完整TUNE选权重；允许首个越界检查点，无超额百分比上限。因此实际支付可高于阈值，下面直接报告实际费用。原199.9401口径和充分训练结果全部保留。</p>
<table><tr><th>原训练路线／S0COST</th><th>选中轮次</th><th>TUNE</th><th>TEST</th><th>实际构建＋选模／GPU-h</th><th>PFLOPs</th></tr>{''.join(post)}</table>
<p class="small muted">未重训这四条原曲线，也未根据TEST更改学习率或候选集。同一权重SHA、输入与评价协议严格一致的完整TEST可复用；新权重独立终评。历史TEST已查看，本阶段不称为新的盲测。第三阶段还会从公开IL重新训练两条工程优化SFT曲线，分别按新阈值、原阈值及充分训练选模。</p>
<details><summary>第二阶段证据与复查入口</summary><table class="sources"><tr><th>内容</th><th>路径</th></tr>{evidence}</table></details></section>'''
