"""Render the complete chronology of internal blind manuscript readings."""
import html
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
ledger=root/"review/ledger.json"
rows=json.loads(ledger.read_text()) if ledger.exists() else []
prefix="../../../"+root.name+"/"
def link(path,label):
    return '<a href="'+prefix+html.escape(str(path),quote=True)+'">'+html.escape(label)+'</a>'

sect=['<p>每个独立审稿人均使用全新上下文的 GPT-6.2 Astra，max effort，只获准阅读冻结的匿名论文和附录。以下分数采用 1–6 档，4 为 weak accept。会议正式评审由 ICML 独立组织。</p>']
if rows:
    labels={"initial":"首位审稿人的初读","direct":"新审稿人的独立初读","rereview":"原审稿人复读修订稿"}
    recommendations={1:"Strong reject",2:"Reject",3:"Weak reject",4:"Weak accept",5:"Accept",6:"Strong accept"}
    sect.append('<div class="scroll"><table><thead><tr><th>审稿轮次</th><th>推荐</th><th>稿件 SHA-256 前缀</th><th>完整意见</th></tr></thead><tbody>')
    for i,row in enumerate(rows,1):
        ident=row["manuscript_sha256"][:16]
        paper=link(f"review/packets/{ident}/submission.pdf",ident)
        verdict=f'{row["overall"]}/6 · {recommendations[row["overall"]]}'
        sect.append('<tr><td>'+str(i)+' · '+labels[row["stage"]]+'</td><td>'+verdict+'</td><td>'+paper+'</td><td>'+link(row["record"],"阅读意见")+'</td></tr>')
    sect.append('</tbody></table></div>')
    streak=0
    for r in reversed(rows):
        if r["stage"]!="direct" or not r["first_read"] or r["overall"]<4 or r["manuscript_sha256"]!=rows[-1]["manuscript_sha256"]:break
        streak+=1
    sect.append(f'<p>最新稿连续获得至少 weak accept 的独立直接初读为 {streak} 次。'+link("review/ledger.json","全部审稿身份、配置与稿件指纹")+'。</p>')
else:
    sect.append('<p>目前已登记的盲审为 0 轮。稿件修订中的工程与科学复查单独记录。</p>')
for path,label in (("notes/self-check.md","作者侧数值与排版自查"),("review/responses.md","逐轮修改与保留意见"),("notes/scientific-audit.md","内部科学审计"),("notes/venue.md","ICML 2027 格式与投稿事项")):
    if (root/path).is_file():sect.append('<p>'+link(path,label)+'</p>')
(root/"report/reviews.html").write_text('\n'.join(sect)+'\n')
history=['# 匿名论文内部盲审记录','',
         '每位新审稿人采用 GPT-6.2 Astra、max effort 和无继承上下文。每个版本只有一份包含附录的匿名 PDF，独立初读时只提供该文件。','',
         '| 顺序 | 阶段 | 推荐 | 冻结稿 | 完整意见 |','| --- | --- | --- | --- | --- |']
for i,row in enumerate(rows,1):
    ident=row["manuscript_sha256"][:16]
    history.append(f'| {i} | {labels[row["stage"]]} | {row["overall"]}/6 {recommendations[row["overall"]]} | [{ident}](packets/{ident}/submission.pdf) | [审稿记录]({Path(row["record"]).name}) |')
if not rows:history.append('| — | 尚未登记 | — | — | — |')
history+=['','[完整机器可读台账](ledger.json) · [内部盲审规则](PROTOCOL.md)']
if (root/"review/responses.md").exists():history+=['','[逐轮修改和作者处理](responses.md)']
(root/"review/HISTORY.md").write_text('\n'.join(history)+'\n')
