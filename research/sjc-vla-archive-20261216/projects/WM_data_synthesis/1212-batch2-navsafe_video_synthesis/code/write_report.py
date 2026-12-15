"""Render the final HTML report from the passed dataset and review receipts."""

from collections import Counter, defaultdict
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote


TASK=Path(__file__).resolve().parents[1]
OUTPUT=TASK.parent/'doc/work-output'/TASK.name/'report.html'
SECTIONS=(('results','交付与结果'),('ranking','NavSafe 逐类排序'),('sources','底片和编辑覆盖'),
          ('audit','成片抽检'),('methods','方法与复核'))


def read(path):
    return json.loads(Path(path).read_text())


def href(path):
    path=Path(path)
    if not path.is_absolute():
        path=TASK/path
    if not path.is_file():
        raise FileNotFoundError(path)
    return quote(os.path.relpath(path,OUTPUT.parent),safe='/')


def link(path,label):
    return f'<a href="{href(path)}">{escape(label)}</a>'


def main():
    final=read(TASK/'records/final-acceptance.json')
    if final['status']!='PASS' or final['samples']!=6000:
        raise ValueError('The formal report requires the accepted 6,000-episode corpus')
    ranking=read(TASK/'inputs/navsafe-ranking.json')
    rows=read(Path(final['index'])/'manifest.json')
    by_id={row['sample_id']:row for row in rows}
    if len(by_id)!=6000 or Counter(row['category'] for row in rows)!=final['by_category']:
        raise ValueError('Source corpus differs from the final acceptance receipt')
    audit=defaultdict(list)
    for item in read(final['visual_review_path']):
        row=by_id[item['sample_id']]
        audit[row['category']].append(item)
    source=Counter(row['source_origin'] for row in rows)
    cities=Counter(row['map'] for row in rows)
    styles=Counter(len([view for view in row['views'].values() if view['model_generated']]) for row in rows)
    references=Counter(actor for row in rows for actor in row['actor_references'])
    rank_table=[]
    for r in ranking['ranking']:
        count=final['by_category'].get(r['category'],0)
        rank_table.append(f'<tr><td>{r["rank"]}</td><td>{escape(r["category"])}</td>'
                          f'<td>{escape(r["label"])}</td><td>{r["mean_ds"]:.3f}</td>'
                          f'<td>{len(r["reference_scenes"])}</td><td>{count}</td></tr>')
    photos=[]
    for code in final['by_category']:
        examples=''.join(
            f'<li>{link(item["montage"],item["sample_id"])}</li>' for item in audit[code]
        )
        first=audit[code][0]
        photos.append(f'<details><summary>{escape(code)} · {len(audit[code])} 条通过复核</summary>'
                      f'<img loading="lazy" src="{href(first["montage"])}" alt="{escape(code)} 原片与编辑帧对照">'
                      f'<ul>{examples}</ul></details>')
    counts=lambda values:', '.join(f'{escape(str(key))} {value:,}' for key,value in values.most_common())
    nav=''.join(f'<a href="#{key}">{name}</a>' for key,name in SECTIONS)
    css='''body{margin:0;background:#f2f5f7;color:#182a35;font:16px system-ui,sans-serif;line-height:1.65}
nav{position:fixed;inset:0 auto 0 0;width:10.5rem;background:#142b39;padding:3rem 1rem}
nav a{display:block;color:#e0edf1;text-decoration:none;padding:.6rem .3rem}main{margin-left:12.5rem}
article{max-width:960px;margin:auto;padding:3rem 2rem 6rem}section{margin-bottom:2.75rem;scroll-margin-top:1rem}
h1,h2{line-height:1.23}h1{font-size:2.4rem;letter-spacing:-.04em}a{color:#075e72}
.result{background:#deedf0;border-radius:.7rem;padding:1rem 1.3rem}table{border-collapse:collapse;width:100%;background:white}
th,td{padding:.55rem;border-bottom:1px solid #dce4e9;text-align:center}th:nth-child(3),td:nth-child(3){text-align:left}
thead{background:#e1ebef}details{border-bottom:1px solid #c9d9e1;padding:.65rem}summary{cursor:pointer}
img{display:block;width:100%;max-width:900px;margin:.8rem 0}code{overflow-wrap:anywhere}
@media(max-width:740px){nav{position:static;width:auto;padding:.5rem}nav a{display:inline-block}main{margin:0}article{padding:1rem}}'''
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>第二批 NavSafe 事件合成训练数据</title>
<style>{css}</style><nav aria-label="目录">{nav}</nav><main><article>
<h1>第二批 NavSafe 事件合成训练数据</h1>
<section id="results"><h2>交付与结果</h2>
<p class="result">通过验收的训练样本共 <strong>6,000 条</strong>。NavSafe 均分最低的 20 个二级场景各 300 条。每条含六槽完整视频和 6.4 秒专家轨迹。</p>
<p>原 nCoC 权重在 280 条 NavSafe 评测场景上的 Driving Score 为 {ranking['mean_ds']:.4f}。训练索引使用该权重原有输入格式，已通过组批和抽样训练反向。</p>
<p>{link(Path(final['index'])/'TRAIN.json','训练索引')} · {link('records/final-acceptance.json','最终验收')}</p></section>
<section id="ranking"><h2>NavSafe 逐类排序</h2><table><thead><tr><th>名次</th><th>编码</th><th>二级场景</th><th>均分</th><th>评测场景</th><th>训练样本</th></tr></thead>
<tbody>{''.join(rank_table)}</tbody></table></section>
<section id="sources"><h2>底片和编辑覆盖</h2><ul><li>底片来源 {counts(source)}</li><li>城市 {counts(cities)}</li>
<li>按实际编辑镜头数统计 {counts(styles)}</li><li>对象参考出现次数 {counts(references)}</li></ul>
<p>原始相机曝光、地图、周车和自车历史来自 nuPlan/NAVSIM 训练日志。所有入选底片按评测采集日志排除，训练样本的决策点互异。同次采集的同类决策点至少相隔 7 秒，跨类优先相隔至少 4 秒。补缺时允许跨类相隔至少 2 秒，最终有 {final['pairs_under_4s']:,} 对使用了该例外。{link(final['source_spacing_path'],'例外记录')}</p></section>
<section id="audit"><h2>成片抽检</h2><p>展开各类查看一组原片与编辑帧对照，以及同类的全部抽检证据。配对保留实际有编辑的镜头。</p>{''.join(photos)}</section>
<section id="methods"><h2>方法与复核</h2><details><summary>生成与轨迹</summary>
<p>从地图和录像定位事件，投影插入对象的三维轨迹，使用团队 VACE 模型编辑对应物理镜头。训练需要的长焦槽由前视画面的校准裁剪得到。专家标签通过 6.4 秒几何检查和 4 秒 NAVSIM 原生记录回放。</p></details>
<details><summary>输入与验收记录</summary><ul>
<li>{link('PLAN.md','任务计划')} · {link('inputs/navsafe-ranking.csv','排序 CSV')} · {link(ranking['official_receipt'],'原评测回执')}</li>
<li>{link('records/source-inventory.json','底片来源与排重')} · {link('records/source-inventory-boston.json','波士顿补充来源')} · {link('inputs/references/manifest.json','参考资产与来源')}</li>
<li>{link(final['loader_receipt'],'训练读取回执')} · {link(final['edge_receipt'],'模型反向回执')} · {link(final['visual_review_path'],'视觉抽检回执')}</li></ul></details></section>
</article></main></html>'''
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    pending=OUTPUT.with_suffix('.tmp')
    pending.write_text(html)
    pending.replace(OUTPUT)
    print(OUTPUT)


if __name__=='__main__':
    main()
