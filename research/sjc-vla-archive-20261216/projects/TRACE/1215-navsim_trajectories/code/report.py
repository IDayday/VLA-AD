"""Render the project report only after final-path verification."""
from inventory import ROOT,receipts,read_inv,dst,raw,expected,digest
from pathlib import Path
from html import escape
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import json,os
data=read_inv()
acc=json.loads((receipts/'ACCEPTANCE.json').read_text())
hf=json.loads((receipts/'hf.json').read_text())
cl=json.loads((receipts/'clover.json').read_text())
extra=sum(r['bytes'] for r in acc['embedded'])
assert acc['status']=='PASS' and acc['files']==data['source_files']+len(acc['embedded']) and acc['bytes']==data['source_bytes']+extra
assert acc['scenes']==data['scenes'] and len(acc['shards'])==17 and acc['README_sha256']==digest(dst/'README.md')
folder=ROOT.parent/'doc'/'work-output'/ROOT.name
folder.mkdir(parents=True,exist_ok=True)
p=os.path.relpath(ROOT,folder)
def table(name,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+t+'</th>' for t in name)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def gb(n):return f'{n/1e9:.3f}'
def num(n):return f'{n:,}'
clbytes=int(cl['size']);arcs=data['archives']
nav=[r for r in arcs if r['scenes']]
meta=next(r for r in arcs if not r['scenes'])
manifests=sum(r['bytes'] for r in raw)-clbytes
assert sum(r['bytes'] for r in nav)+clbytes+meta['bytes']+manifests==data['download_bytes']
groups=[
    ['CLOVER · 原始 PKL',1,gb(clbytes),gb(clbytes),'1'],
    ['DriveSTA · Navtrainval',16,gb(sum(r['bytes'] for r in nav)),gb(sum(r['source_bytes'] for r in nav)),num(sum(r['members'] for r in nav))],
    ['DriveSTA · 公共元数据',1,gb(meta['bytes']),gb(meta['source_bytes']),num(meta['members'])],
    ['DriveSTA · 索引和校验清单',len(raw)-1,gb(manifests),gb(manifests),len(raw)-1],
    ['DriveSTA · 包内自带清单','随包','—',gb(extra),len(acc['embedded'])],
    ['合计',len(expected),gb(data['download_bytes']),gb(acc['bytes']),num(acc['files'])]]
rows=[]
for a,r in zip(arcs,acc['shards']):
    assert r['archive']==a['archive'] and r['bytes']==a['source_bytes'] and r['files']==a['members'] and r['scenes']==a['scenes']
    rows.append([a['archive'],num(r['scenes']) if r['scenes'] else '—',num(r['files']),num(r['bytes'])])
html=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>NAVSIM 原始轨迹 · 团队盘发布验收</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f7;color:#183047;font:16px/1.75 system-ui,"Noto Sans CJK SC",sans-serif}}
main{{width:min(940px,calc(100% - 310px));margin-left:max(270px,calc(50vw - 360px));padding:44px 0 90px}}
nav{{position:fixed;left:max(32px,calc(50vw - 605px));top:56px;width:201px;border-left:2px solid #c5d7dc;padding-left:20px}}
nav strong{{display:block;letter-spacing:.12em;color:#166965;font-size:13px;margin-bottom:24px}}nav a{{display:block;margin:14px 0;color:#395567}}
header,section{{border-radius:16px;padding:28px 34px;margin-bottom:22px;background:white;box-shadow:0 3px 14px #193c5007}}
header{{background:#10374a;color:#f4fcff;border-top:6px solid #39c4ae}}header span{{color:#9af2d9;font-weight:600;font-size:14px;letter-spacing:.07em}}
h1{{font-size:clamp(24px,4vw,36px);margin:18px 0 8px;line-height:1.35}}h2{{font-size:22px;margin:0 0 14px;line-height:1.45}}h3{{font-size:17px}}
a{{text-decoration:none;color:#00736a;border-bottom:1px solid #b8d6d1}}a:hover{{border-color:#00625c}}nav a{{border:0}}
code{{font: .92em/1.6 ui-monospace,monospace;overflow-wrap:anywhere}}header code{{display:block;padding:10px 14px;background:#072c3b;border-radius:6px;color:#b1eee2}}
.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{text-align:center;padding:10px;border-bottom:1px solid #e3eaeb}}th:first-child,td:first-child{{text-align:left}}th{{background:#eff5f6;color:#50636c}}
#scope tr:last-child td{{font-weight:700;color:#006a60}}small,footer{{color:#516975}}details{{margin-top:16px}}summary{{cursor:pointer;color:#006a60;font-weight:600}}
aside{{padding:10px 16px;background:#eef8f7;border-left:3px solid #16a18b;margin-top:18px}}p{{margin:10px 0}}li{{margin:6px 0}}
@media(max-width:900px){{main{{width:auto;margin:0;padding:10px}}nav{{position:static;width:auto;padding:10px 16px;border:0}}nav strong{{margin:0}}nav a{{display:inline-block;margin:8px 14px 0 0}}section,header{{padding:20px}}}}
@media print{{nav{{display:none}}main{{width:auto;margin:0;padding:0}}header,section{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<nav><strong>TRACE · 资产验收</strong><a href="#summary">01　发布结果</a><a href="#scope">02　文件与容量</a><a href="#read">03　原始数据入口</a><a href="#verify">04　完整性核验</a><a href="#audit">05　复核资料</a></nav>
<main><header id="summary"><span>团队共享数据　/　{acc['verified'][:10]}　/　验收通过</span>
<h1>NAVSIM 原始轨迹</h1>
<p>CLOVER 和 DriveSTA 已在团队盘发布。按上游清单从正式路径逐文件回读，{num(acc['files'])} 份数据及清单的大小和 SHA-256 均一致。</p>
<code>{dst}/</code></header>
<section id="scope"><h2>文件与容量</h2>
{table(['内容','下载文件数','下载 GB','发布 GB','发布文件数'],groups)}
<small>按十进制 GB 计算，合计基于原始字节。发布量为文件逻辑大小，未计目录、文件系统开销及本地 README。</small>
<p>保留原始文件名、数据结构、评分与划分。DriveSTA 的 17 个压缩包按原路径展开，团队盘只保留解压内容。未下载模型权重、传感器和 SimScale 轨迹分片。</p></section>
<section id="read"><h2>如何定位数据</h2>
<p>从<a href="{dst}/README.md">团队盘说明</a>查看数据来源、读取方式和适用条款。</p>
<h3>CLOVER</h3><code>CLOVER/{cl['title']}</code>
<p>单个原始 PKL，{num(clbytes)} 字节。验收仅核对字节与哈希，未反序列化，未统计其内部场景覆盖。</p>
<h3>DriveSTA</h3><code>DriveSTA/data/trajectories/navtrainval/scenes/</code>
<p>在 <code>DriveSTA/manifests/scene_to_shard.csv</code> 中按 navtrainval 和 token 查找 <code>scene_path</code>。原始索引与逐文件清单对应 {num(data['scenes'])} 个唯一场景，其中 train {num(data['original_splits']['train'])}，val {num(data['original_splits']['val'])}。公共索引中保留了其他数据集的引用。</p>
<aside>作者的 {data['original_markers']['SHORTFALL.json']} 个 SHORTFALL 标记表示高分候选不足。所有关联文件均按上游清单核验并原样保留。</aside></section>
<section id="verify"><h2>完整性核验</h2>
<p>CLOVER 比对 Google Drive 给出的文件大小、MD5 和 SHA-256。DriveSTA 比对固定版本的压缩包哈希、gzip 完整性及每个解包成员的路径、大小和 SHA-256。每份包内清单也与仓库外部清单逐项比对，记录其原始字节哈希。发布后从正式路径重新核验全部文件。</p>
<p><small>CLOVER SHA-256</small><br><code>{cl['sha256_checksum']}</code></p>
<p><small>DriveSTA · Hugging Face revision</small><br><code>{hf['sha']}</code></p>
<details><summary>逐包解压内容及回读统计（另列的包内清单除外）</summary>{table(['来源包','场景数','文件数','字节数'],rows)}</details></section>
<section id="audit"><h2>复核资料</h2>
<ul><li>来源　<a href="https://github.com/WilliamXuanYu/CLOVER#releases">CLOVER 发布页</a> · <a href="{cl['url']}">Google Drive 原件</a> · <a href="https://huggingface.co/Rtwotwo/DriveSTA/tree/{hf['sha']}">DriveSTA 固定版本</a></li>
<li>依据　<a href="{p}/PLAN.md">任务范围</a> · <a href="{p}/receipts/expected.json">下载清单</a> · <a href="{p}/receipts/inventory.json">场景与分片统计</a></li>
<li>记录　<a href="{p}/NOTES.md">传输与异常恢复</a> · <a href="{p}/logs/resume.log">断点续传</a> · <a href="{p}/logs/stage.log">解压及校验</a> · <a href="{p}/receipts/published.json">发布回执</a> · <a href="{p}/receipts/ACCEPTANCE.json">正式路径验收</a></li></ul>
<details><summary>只读复核方法</summary><p>在任务包中运行 <code>python -B code/publish.py verify</code>。工具只读团队盘，重算文件哈希，更新任务包内的验收记录。全量核对约需读取 {gb(acc['bytes'])} GB。</p>
<p><a href="{p}/code/download.py">下载</a> · <a href="{p}/code/inventory.py">核对清单</a> · <a href="{p}/code/stage.py">解包</a> · <a href="{p}/code/publish.py">发布与回读</a></p></details>
</section><footer>核验完成于 {acc['verified']}　·　只核对数据完整性，未评价轨迹质量。</footer></main></body></html>'''
class Check(HTMLParser):
    ids=set(); hrefs=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a: self.ids.add(a['id'])
        if 'href' in a:self.hrefs.append(a['href'])
check=Check();check.feed(html)
for link in check.hrefs:
    u=urlsplit(link)
    if not u.scheme:
        if u.path: assert (folder/unquote(u.path)).exists(),link
        elif u.fragment: assert u.fragment in check.ids,link
f=folder/'report.html'
f.write_text(html)
print(f,'links',len(check.hrefs),'sha256',digest(f))
