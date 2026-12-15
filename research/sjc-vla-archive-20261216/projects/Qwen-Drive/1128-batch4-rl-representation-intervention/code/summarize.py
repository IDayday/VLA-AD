"""Rank all main-seed schemes and publish the completed three-seed comparison."""
import csv
from html import escape
from pathlib import Path

import numpy as np

from prepare import WORK, TASK, PROJECT, MAIN, SEEDS, POPULATION, atomic, read, write
from pipeline import settings, coord, scores


def table(path,rows):
    with atomic(path) as tmp, tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def matrix(phase):
    tokens,names,seeds=settings(phase)
    root,layout=coord(phase,tokens,names)
    cases=read(WORK/"cases.json")
    keys=("score","no_at_fault_collisions","drivable_area_compliance")
    data=np.empty((len(names),len(tokens),len(seeds),len(keys)))
    loc={t:i for i,t in enumerate(tokens)}
    config={t:i for i,t in enumerate(names)}
    for token,i,chunk in layout:
        saved=read(scores(root,token,i))
        assert set(saved)==set(chunk),(token,i)
        for n,m in saved.items():
            assert set(m)=={str(s) for s in seeds}
            data[config[n],loc[token]]=[[m[str(s)][key] for key in keys] for s in seeds]
    assert np.isfinite(data).all()
    old=np.array([[[cases[t]["scores"][str(s)][key] for key in keys] for s in seeds] for t in tokens])
    return cases,tokens,names,seeds,data,old


def submean(row,selected):
    return float(row[selected].mean())


def main_ranking():
    cases,tokens,names,seeds,data,old=matrix("main")
    train=np.array([cases[t]["split"]=="TRAIN" for t in tokens])
    strata=np.array([cases[t].get("stratum",-1) for t in tokens])
    assert train.sum()==457
    assert sum(train & (old[:,0,0]<.7))==407
    pop=np.array(POPULATION)
    weights=np.array([pop[i]/sum(strata==i) if i>=0 else 0 for i in strata])
    a1=np.array([cases[t].get("label")=="A1" for t in tokens])
    a2=np.array([cases[t].get("label")=="A2" for t in tokens])
    pair=np.array([cases[t].get("paired",False) for t in tokens])
    fail=(strata>=0)&(strata<3)
    ok=strata>=3
    results=[]
    for name,arr in zip(names,data[:, :, 0]):
        delta=100*(arr[:,0]-old[:,0,0])
        def weighted(values, mask):
            return float(np.average(values[mask],weights=weights[mask]))
        t=submean(delta,train)
        f=weighted(delta,fail)
        h=weighted(delta,ok)
        results.append(dict(scheme=name,benefit=.6*t+.4*f,train_delta=t,tune_failure_delta=f,
                            tune_success_delta=h,tune_natural_delta=(183*f+17292*h)/17475,
                            train_rescued=int(np.sum(train & (old[:,0,0]<.7)&(arr[:,0]>=.7))),
                            tune_failure_rescued=int(np.sum(fail&(arr[:,0]>=.7))),
                            tune_failure_rescued_weighted=weighted(arr[:,0]>=.7,fail),
                            tune_success_below70=int(np.sum(ok&(arr[:,0]<.7))),
                            tune_success_below70_weighted=weighted(arr[:,0]<.7,ok),
                            tune_success_collision_worse=int(np.sum(ok&(arr[:,1]<old[:,0,1]))),
                            tune_success_drivable_worse=int(np.sum(ok&(arr[:,2]<old[:,0,2]))),
                            train_A1_delta=submean(delta,a1),train_A2_delta=submean(delta,a2),
                            train_paired_delta=submean(delta,train&pair),train_other_delta=submean(delta,train&~pair)))
    results.sort(key=lambda r:(-r["benefit"],-r["tune_failure_delta"],-r["tune_failure_rescued_weighted"],r["scheme"]))
    assert len(results)==630
    results=[dict(rank=i,**r) for i,r in enumerate(results,1)]
    table(WORK/"main-rank.tsv",results)
    write(WORK/"ranked.json",{"status":"accepted","main_seed":MAIN,"scored":data.shape[0]*data.shape[1],
                            "selected":[r["scheme"] for r in results[:16]],"results":results})
    return results


def three_seeds():
    cases,tokens,names,seeds,data,old=matrix("recheck")
    fullnames=sorted(read(WORK/"schemes.json"))
    ranking=read(WORK/"ranked.json")["results"][:16]
    out=[]
    for name,rows in zip(names,data):
        primary=[]
        for t in tokens:
            rows1=read(scores(WORK/"main",t,fullnames.index(name)//15))
            primary.append(rows1[name][str(MAIN)]["score"])
        final=np.column_stack((rows[:,:,0],primary))
        baseline=np.column_stack((old[:,:,0],[cases[t]["scores"][str(MAIN)]["score"] for t in tokens]))
        delta=100*(final.mean(1)-baseline.mean(1))
        rescued=(final.mean(1)>=.7)&((final>=.7).sum(1)>=2)
        entry=next(r for r in ranking if r["scheme"]==name)
        rec=dict(scheme=name,main_rank=entry["rank"],main_benefit=entry["benefit"],
                 train_delta=float(delta.mean()),train_pdms=float(final.mean()*100),
                 base_pdms=float(baseline.mean()*100),rescued=int(rescued.sum()))
        for label,mask in (
            ("A1",np.array([cases[t]["label"]=="A1" for t in tokens])),
            ("A2",np.array([cases[t]["label"]=="A2" for t in tokens])),
            ("paired",np.array([cases[t]["paired"] for t in tokens])),
            ("other",np.array([not cases[t]["paired"] for t in tokens]))):
            rec[label+"_delta"]=submean(delta,mask)
            rec[label+"_rescued"]=int(rescued[mask].sum())
        out.append(rec)
    out.sort(key=lambda r:(-r["train_delta"],-r["rescued"],r["scheme"]))
    out=[dict(rank=i,**r) for i,r in enumerate(out,1)]
    table(WORK/"three-seeds.tsv",out)
    write(WORK/"three-seeds.json",out)
    return out


def report(primary,final=None):
    dest=PROJECT/"doc/work-output"/TASK.name/"index.html"
    path=dest if final else WORK/"main-results.html"
    heading="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen-Drive 第四批表征干预</title><style>
*{box-sizing:border-box}body{margin:0;color:#153344;background:#eff4f5;font:15px/1.6 system-ui,sans-serif}
nav{position:fixed;left:0;top:0;height:100%;width:13rem;padding:2rem 1.25rem;background:#163944;color:white}
nav a{display:block;color:#e4f7f4;margin:.6rem 0}main{margin-left:13rem;padding:2rem 2.6rem}
section,header{background:white;border:1px solid #d7e5e7;padding:1.4rem;margin-bottom:1rem;border-radius:.8rem}
header{background:#1f5664;color:white}h1,h2{margin:.1em 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{text-align:center;padding:.38rem .8rem;border-bottom:1px solid #d9e6e9}th{background:#e5eff0}
td:nth-child(2),th:nth-child(2){text-align:left}tr:nth-child(even){background:#f4f8f9}
small{color:#52757e}summary{cursor:pointer}@media(max-width:850px){nav{position:static;height:auto;width:auto}main{margin:0;padding:1rem}}
</style><nav><b>Qwen-Drive 第四批</b><a href="#main">主种子全榜</a><a href="#replicate">三种子复验</a></nav><main>
<header><h1>自由生成中的驾驶表征干预</h1><p>NAVSIM v1.1 · Qwen-Drive-1.0-4B / planner-rl</p></header>"""
    keys=("rank","scheme","benefit","train_delta","train_rescued","tune_failure_delta","tune_failure_rescued",
          "tune_success_delta","tune_success_below70","tune_success_below70_weighted","tune_natural_delta",
          "tune_success_collision_worse","tune_success_drivable_worse")
    labels=("排名","方案","修复收益","TRAIN ΔPDMS","TRAIN 救回","TUNE 失败 ΔPDMS","TUNE 救回",
            "TUNE 成功 ΔPDMS","成功降至 <70","成功加权跌破率","TUNE 自然比例净收益","碰撞分项下降","可行驶区域分项下降")
    html=heading+(f'<section id="main"><h2>主种子 · 630 方案</h2><p>每组共 745 个场景。主分为 TRAIN 修复收益 60% 加 TUNE 失败组修复收益 40%。'
        f'首名方案为 {escape(primary[0]["scheme"])}，修复收益 {primary[0]["benefit"]:+.3f} 分，'
        f'TUNE 成功组 ΔPDMS 为 {primary[0]["tune_success_delta"]:+.3f} 分。</p>'
        '<p>TRAIN 救回分母为 407，TUNE 失败救回分母为 96，成功组损伤计数分母为 192。'
        'TUNE 出自与 TRAIN 相斥的日志并参与选型。原始计数与分层加权比例按表头解读。</p>'
        +html_table(primary,keys,labels)+"</section>")
    if final:
        keys=("rank","scheme","main_rank","train_delta","train_pdms","base_pdms","rescued",
              "A1_delta","A2_delta","paired_delta","other_delta")
        labels=("排名","方案","主种子名次","TRAIN ΔPDMS","干预 PDMS","基线 PDMS","救回 / 457",
                "A1 ΔPDMS","A2 ΔPDMS","有校正文 ΔPDMS","其余 ΔPDMS")
        html+='<section id="replicate"><h2>前 16 组 TRAIN 三种子复验</h2>'+html_table(final,keys,labels)+"</section>"
    else:
        html+='<section id="replicate"><h2>三种子复验</h2><p>已按主种子排名冻结前 16 组。</p></section>'
    with atomic(path) as tmp:
        tmp.write_text(html+"</main></html>",encoding="utf-8")


def html_table(rows,keys,labels):
    out=['<div class="scroll"><table><tr>'+"".join("<th>"+escape(k)+"</th>" for k in labels)+"</tr>"]
    for row in rows:
        out.append("<tr>")
        for k in keys:
            value=row[k]
            val=(f"{value:.2%}" if k.endswith("_weighted") else f"{value:+.3f}") if isinstance(value,float) else str(value)
            out.append("<td>"+escape(val)+"</td>")
        out.append("</tr>")
    return "".join(out)+"</table></div>"


def finish(phase):
    if phase=="main":
        primary=main_ranking()
        report(primary)
        rec={"configurations":630,"trajectories":469350,"selected":16}
    else:
        final=three_seeds()
        primary=read(WORK/"ranked.json")["results"]
        report(primary,final)
        rec={"configurations":16,"trajectories":14624}
    write(WORK/phase/"acceptance.json",{"status":"accepted",**rec})
