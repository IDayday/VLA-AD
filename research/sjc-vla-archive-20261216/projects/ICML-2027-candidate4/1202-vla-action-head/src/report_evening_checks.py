"""Tables of verified source-frozen improvements and external controls."""
from report_results import ROOT,read,table

NAMES={"reviewed":"论文主头","original":"原64轨候选头","teacher-mixed":"同容量教师动作回报","full-teacher-mixed":"全源教师动作回报",
       "six-component":"全源六分项固定读出","credible-ties/drivor-mean":"三次DrivoR直出平均","credible-ties/behavior-e25":"近并列中最接近直出轨迹",
       "credible-ties/central-e25":"近并列集合中心（对照）","credible-ties/behavior-e50-fallback":"近并列选择＋源距离回退",
       "reactive-choice/learned-logged":"日志回报训练的同菜单选择器","reactive-choice/learned-idm":"反应式回报训练的同菜单选择器",
       "evening/paired-m00":"学习相对直出的优势","evening/absolute-m00":"同预算绝对分预测"}
HUG={"expert":"原生 G2 专家","bc":"示范直出头","main":"DrivoR直出，同一固定种子","winner":"原64轨候选","native-soft-mix":"论文主头",
     "teacher-native-soft-mix":"同容量教师动作回报","world-point-v2":"同一World4Scorer教师的单轨头","drivor-mean":"三次DrivoR直出平均",
     "six-components-guard":"六分项加源支持回退","compact-behavior":"高收益集内最近示范","compact-continuation":"DrivoR等预算继续训练",
     "kinematic-forward":"非负速度积分的动作头","kinematic-signed":"有符号速度积分的对照",
     "kinematic-source-target":"对新物理轨迹评分","kinematic-old-target":"复制旧轨迹的原生分"}
def check_tables(link):
    out=[];src="results/evening-scorecard/navsim.json";j=read(src)["protocols"] if (ROOT/src).is_file() else None
    if j:
        keys=dict(NAMES)
        for name in ("feasible-imitation","dense-opportunity","physical-proposals","physical-rescore","expert-distill","source-recovery","local-consensus"):
            file="runtime/edge-"+name+"/frozen-policy.json"
            if (ROOT/file).is_file():
                f=read(file)
                for m,title in ((f['single_nomination'],'B总提名'),(f['transfer_nomination'],'跨域提名')):
                    keys.setdefault(name+"/"+m,name+" · "+m+"（"+title+"）")
        rows=[]
        for k,n in keys.items():
            val=[j[v]['models'].get(k) for v in ("v1","v2","navhard")]
            if any(val):rows.append([n,*[f"{a['value']:.3f}" if a else '待全量回执' for a in val]])
        out+=['<h3>同一物理策略在正式驾驶指标上的表现</h3><p>每个 v1 / v2 行都核对了同一份预测的文件指纹。单阶段为 12,146 场和 44 个来源录制；NavHard 的 5,912 个请求按官方 225 组、34 个来源录制聚合。原指标门槛为 93 / 90.7，本轮希望达到 94 / 92 / 45。</p>',
              table(['源域冻结策略','PDMS','含跨帧舒适度的 ePDMS','NavHard'],rows),'<p>'+link('逐场重算与录制配对区间',src)+'</p>']
        k="credible-ties/behavior-e25";alt="six-component"
        if k in j["v2"]["models"]:
            d=j["v2"]["paired"][k+" minus "+alt]["score"];m=j["v1"]["paired"][k+" minus "+alt]["score"]
            a=j["v2"]["models"][k]["components"];b=j["v2"]["models"][alt]["components"]
            out+=[f'<p>在当前两项预测回报均只差0.0025以内的候选中，优先选择接近DrivoR直出的一条。相对固定六分项，正式v2变化 {d["diff"]:+.3f} [{d["ci95"][0]:+.3f}, {d["ci95"][1]:+.3f}]，v1变化 {m["diff"]:+.3f} [{m["ci95"][0]:+.3f}, {m["ci95"][1]:+.3f}]。10,040个跨帧舒适项有效场景上，该分项均值变化 {a["two_frame_extended_comfort"]-b["two_frame_extended_comfort"]:+.2f} 分。按源 B 的 v1/v2 联合标准，总提名仍为固定六分项，这条近并列规则是其预注册家族内的提名。</p>']
    p="results/evening-scorecard/hugsim/paired.json"
    if (ROOT/p).is_file():
        g=read(p);h=g["protocols"];rows=[]
        for k,n in HUG.items():
            ns=[h.get(c,{}).get("scores",{}).get(k) for c in ('corrected_heading_v1','strict_upstream')]
            if any(ns):rows.append([n,*[f'{a["hdscore"]:.4f}' if a else '待全量回执' for a in ns]])
        out+=['<h3>HUGSIM 原生闭环与航向控制器</h3><p>完整场均 HD 以相同的 436 场为分母。逐场核对初始传感器、命令、种子和场景版本，区间按 81 个重建配对重采样。</p>',table(['策略','航向修正 HD','上游控制器 HD'],rows)]
        if "native-soft-mix minus expert" in h.get("corrected_heading_v1",{}).get("comparisons",{}):
            d=h["corrected_heading_v1"]["comparisons"]["native-soft-mix minus expert"]["hdscore"]
            out+=[f'<p>航向修正下，主头相对同骨干专家的 HD 差值是 {d["difference"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}]。同一主头仅改变控制器就会影响 HD，方法提升只在相同控制器内比较。'+link('逐场初态与重建配对',p)+'</p>']
    xp="runtime/edge-waymo/extensions-dsw-cpu/paired-heads.json"
    if (ROOT/xp).is_file():
        d=read(xp)["cohorts"]["paired"]["scores"]
        out+=['<h4>Waymo 上的强单轨和同预算选择器</h4>',table(['源冻结策略','RFS Overall','共同4秒 ADE，米'],[[n,f"{d[k]['rfs_overall']:.3f}",f"{d[k]['common_4s']['ade_4s_m']:.3f}"] for k,n in (("drivor-mean","三次DrivoR平均"),("g2-drivor","DrivoR单头"),("absolute-m00","绝对收益选择器"),("paired-m00","相对优势选择器"),("six-components-guard","六分项加源支持回退"))]),'<p>三头直出平均比论文主头高0.239 [0.023, 0.453]，相对优势选择器比直出平均低0.176 [−0.298, −0.065]。'+link('479帧配对与历史完整性敏感性',xp)+'</p>']
    fs="results/evening-scorecard/waymo.json"
    if (ROOT/fs).is_file():
        z=read(fs);rows=[]
        for name,label in (("tie-behavior","近并列中接近直出"),("tie-central","同合格集合中心"),("compact-behavior","可行候选中离示范最近的单轨学生"),
                ("compact-continuation","等算力DrivoR继续训练"),("compact-nominee","B联合提名的软教师赢家蒸馏"),("dense-nominee","B提名的稠密收益头"),("expert-projected","高收益限制内向原G2专家学习"),("recovery-own-expert","在源扰动后向G2重新取动作标签")):
            if name not in z["scores"]:continue
            v=z["scores"][name];c=z["comparisons"][name+" minus native-soft-mix"]
            rows.append([label,f'{v["rfs"]:.3f}',f'{v["ade4"]:.3f}',f'{c["diff"]:+.3f} [{c["ci95"][0]:+.3f}, {c["ci95"][1]:+.3f}]'])
        if rows:out+=['<h4>后续源域干预的Waymo结果</h4>',table(['冻结干预','RFS Overall','4秒 ADE，米','相对主头与95%区间'],rows),'<p>'+link('同一人类评分帧与强基线的全部成对比较',fs)+'</p>']
    out+=['<p>'+link('可复核的连续动作证书与验证程序','results/physical-certificate-artifact/physical-witnesses-and-verifier.zip')+'</p>']
    return ''.join(out)
