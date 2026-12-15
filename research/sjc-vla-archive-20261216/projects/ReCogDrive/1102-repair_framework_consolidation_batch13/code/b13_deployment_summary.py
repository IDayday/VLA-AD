"""Raw end-to-end reference performance, interval overlap and independent output acceptance."""
from b13_common import *
import collections
BASE=ROOT/'stage7_deployment'

def union_length(spans):
    total=0.;left=right=None
    for a,b in sorted(spans):
        if left is None:left,right=a,b
        elif a>right:total+=right-left;left,right=a,b
        else:right=max(right,b)
    return total+(0. if left is None else right-left)

def summarize(folder):
    import numpy as np
    acceptance=read(folder/'ACCEPTANCE.json');d=read(acceptance['latency']['path']);timing=read(d['timings']['path']);rows=timing['rows'];assert len(rows)==128*d['repetitions']
    counts=collections.Counter(r['index'] for r in rows);assert len(counts)==128 and set(counts.values())=={d['repetitions']}
    totals=np.array([r['end_to_end_ms'] for r in rows]);stages=collections.defaultdict(list);overlap=[];residual=[];scene_wait=[]
    for r in rows:
        elapsed=collections.defaultdict(float)
        for k,a,b in r['intervals']:elapsed[k]+=max(0.,b-a)
        elapsed['recogdrive_language']=max(0.,elapsed['recogdrive_vlm']-elapsed.get('recogdrive_visual',0.))
        for key in ['preprocessing','input_transfer','recogdrive_visual','recogdrive_language','drivor_visual','expert_construction','candidate_behavior','joint_scoring','final_action','output_transfer']:
            stages[key].append(elapsed.get(key,0.))
        intervals=[(max(0.,a),min(r['end_to_end_ms'],b)) for k,a,b in r['intervals'] if k!='recogdrive_visual'];intervals=[(a,b) for a,b in intervals if b>=a]
        union=union_length(intervals);overlap.append(max(0.,sum(b-a for a,b in intervals)-union));residual.append(max(0.,r['end_to_end_ms']-union))
        ends={k:max([b for name,a,b in r['intervals'] if name==k],default=0.) for k in ['drivor_visual','candidate_behavior']};scene_wait.append(max(0.,ends['drivor_visual']-ends['candidate_behavior']))
    def stats(values):return dict(P50=float(np.median(values)),P95=float(np.quantile(values,.95)))
    components={key:dict(**stats(values),median_percent=float(np.median(np.array(values)/totals)*100)) for key,values in stages.items()}
    record=dict(name=folder.name,entry=d['entry'],hardware=d['hardware'],scenes=128,repetitions=d['repetitions'],latency_ms=stats(totals),peak_allocated_GiB=max(r['peak_allocated_bytes'] for r in rows)/2**30,peak_reserved_GiB=max(r['peak_reserved_bytes'] for r in rows)/2**30,components=components,overlap_ms=stats(overlap),unattributed_ms=stats(residual),wait_for_scene_after_auxiliary_ms=stats(scene_wait),storage_read_ms=stats([r['storage_read_ms'] for r in rows]),input_prefetch_wait_ms=stats([r['input_wait_ms'] for r in rows]),maximum_true_PDMS_difference=acceptance['maximum_PDMS_error'],source=ref(folder/'ACCEPTANCE.json'))
    return record,rows[int(np.argmin(abs(totals-np.median(totals))))]

def chart(records):
    from html import escape
    xmax=max(r['latency_ms']['P95'] for r in records)*1.1;out=['<svg viewBox="0 0 900 '+str(42+len(records)*54)+'" role="img" aria-label="原图端到端P50和P95，毫秒">']
    for i,r in enumerate(records):
        y=28+i*54;v=r['latency_ms'];out.append(f'<text x="5" y="{y+14}" font-size="13">{escape(r["name"])}</text><rect x="240" y="{y}" width="{590*v["P95"]/xmax:.2f}" height="24" rx="4" fill="#d5e5ef"/><rect x="240" y="{y}" width="{590*v["P50"]/xmax:.2f}" height="24" rx="4" fill="#2c708d"/><text x="245" y="{y+16}" font-size="12" fill="white">{v["P50"]:.1f} / {v["P95"]:.1f} ms</text>')
    return ''.join(out)+'</svg>'

def main():
    check_code();from b13_report import write,table,e
    mandatory=['RL_BASE','RL_CORE_K8_L15'];records=[];examples={}
    for name in mandatory:
        r,example=summarize(BASE/'formal'/name);records.append(r);examples[name]=example
    assert len({r['hardware']['device'] for r in records})==1
    baseline=records[0]['latency_ms']['P50']
    for r in records:r.update(additional_P50_ms=r['latency_ms']['P50']-baseline,P50_factor_vs_Base=r['latency_ms']['P50']/baseline)
    performance=table(['代表','场景×重复','P50 ms','P95 ms','相对Base ms','相对Base倍数','峰值分配GiB'],[[r['name'],f"128×{r['repetitions']}",f"{r['latency_ms']['P50']:.2f}",f"{r['latency_ms']['P95']:.2f}",f"{r['additional_P50_ms']:+.2f}",f"{r['P50_factor_vs_Base']:.3f}",f"{r['peak_allocated_GiB']:.2f}"] for r in records])
    names=dict(preprocessing='CPU图像/状态准备',input_transfer='输入传输',recogdrive_visual='ReCogDrive视觉',recogdrive_language='ReCogDrive语言骨干/投影',drivor_visual='评分视觉与自车编码',expert_construction='专家修复构造',candidate_behavior='三步行为预测与查询编码',joint_scoring='全部候选联合评分',final_action='选中原G完整生成',output_transfer='输出传输')
    parts=''
    for r in records:
        parts+=f'<h3>{e(r["name"])}</h3>'+table(['部分','P50 ms','P95 ms','每次端到端占比中位数'],[[names[k],f"{v['P50']:.2f}",f"{v['P95']:.2f}",f"{v['median_percent']:.2f}%"] for k,v in r['components'].items()])+table(['并行重叠 P50 ms','辅助结束后等待场景 P50 ms','区间外开销 P50 ms','原图读取 P50 ms','预取等待 P50 ms'],[[f"{r[key]['P50']:.2f}" for key in ['overlap_ms','wait_for_scene_after_auxiliary_ms','unattributed_ms','storage_read_ms','input_prefetch_wait_ms']]])
    artifact=write('stage7_deployment_cost.html','正式主方法的原图端到端参考开销',[('评价范围','<p>原RL Base与正式纯真实、非CEM主方法的TUNE代表权重，使用相同128例分层场景、五次重复、单场景输入和同型号单卡。每次从前视JPEG和车辆状态重新计算，不向推理函数输入缓存特征、真实轨迹或评分。原图磁盘读取/预取等待另列，模型启动不计入请求时延。</p>'),('端到端参考',performance+chart(records)+'<p>这些是当前设备/实现的参考值，不宣称极致最优或车端实测。核心方法的模型指标与三seed均值分开；本页只测声明的一个正式代表。</p>'),('分段与并行关键路径',parts+'<p>视觉编码事件嵌在VLM事件中，语言段以二者差值表示；重叠由逐请求时间区间并集计算。各分段P50、P95及占比不能简单相加为总时延。评分视觉通常与原VLM/辅助行为并行，等待项直接检查它是否延长关键路径。</p>'),('输出与真实评分验收',table(['代表','最大逐例五码PDMS误差','精度门'],[[r['name'],f"{r['maximum_true_PDMS_difference']:.8f}",'选择一致，轨迹<2e−4，PDMS<0.001'] for r in records])+'<p>先核对128例原图表征、修复量、选择、轨迹及五噪声，再独立重新计算真实PDMS；计时的每次选择/轨迹继续核对。三步代理只用于评价候选，选定后从头运行原G五步，没有把代理结果充当原G前缀。</p><details><summary>代码、输入与硬件来源</summary>'+''.join('<p><code>'+e(r['source']['path'])+'</code>；'+e(r['hardware']['device'])+'；'+e(r['hardware']['pod'])+'</p>' for r in records)+'<p><code>'+e(BASE/'PROTOCOL.json')+'</code></p></details>')])
    atomic(BASE/'CORE_ACCEPTANCE.json',dict(status='PASS_B13_FROZEN_CORE_RAW_PERFORMANCE',time=stamp(),records=records,report=artifact,source_protocol=ref(BASE/'PROTOCOL.json'),not_a_full_TEST_raw_reinference=True,no_cached_features_in_timed_forward=True),True)
    print('CORE_RAW_DEPLOYMENT_REFERENCE_ACCEPTED',[(r['name'],r['latency_ms']) for r in records],flush=True)

if __name__=='__main__':main()
