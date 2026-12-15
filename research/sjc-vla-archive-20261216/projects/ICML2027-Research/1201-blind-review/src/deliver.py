"""Assemble the Chinese author report and verify its evidence links."""
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

R=Path(__file__).resolve().parents[1]
P=R.parent
D=R/"delivery"
F=P/"doc/work-output/1201-blind-review/index.html"
read=lambda p:json.loads(p.read_bytes())
digest=lambda p:sha256(p.read_bytes()).hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.urls=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if "id" in d:self.ids.append(d["id"])
        if tag in {"a","img"}:self.urls.append(d.get("href",d.get("src","")))


def build():
    review=read(R/"results/dual-review.json")
    src=read(R/"results/archive-source.json");sc=read(R/"results/archive-science.json");med=read(R/"results/secondary-learning/ACCEPTED.json")
    assert src["status"]==sc["status"]==med["status"]=="accepted"
    b=review["second_final"];passed=review["status"]=="passed"
    grade=b["grade"];conf=b["confidence"]
    note=(R/"reviews/second-assessment-zh.txt").read_text().strip()
    verdict=("达到了约定的双审条件。" if passed else "未达到约定的双审条件。")+"第一位定稿复审给出 Accept，第二位第一次阅读同一份定稿给出 "+grade+"。"
    modes=read(R/"results/learning/summary.json")["modes"]
    names=[("共享布局 GBS，付费加证书","joint_gbs_768"),("逐动作 Bayes，付费加证书","local_optimal_768"),
           ("逐个菜单穷举","exhaustive_768"),("全源菜单分散购买，只用实测","spread_paid_768"),
           ("与 GBS 同一购买路径，只用实测","joint_paid_only_768"),("开发集固定槽位顺序","best_fixed"),
           ("同容量学习器用完整训练标签","full_supervision"),("零付费的同容量学习器","zero_paid")]
    rows=[]
    for desc,key in names:
        row=modes[key]; vals=[row[k]["failure"]["anchor_weighted"]*100 for k in ("unrestricted","progress_restricted")]
        rows.append(f"<tr><td>{desc}</td><td>{vals[0]:.2f}%</td><td>{vals[1]:.2f}%</td></tr>")
    prefix="../../../1201-blind-review/"
    template=(R/"release/report-template.html").read_text()
    for k,v in [("@VERDICT@",escape(verdict)),("@B_GRADE@",escape(grade)),("@B_CONF@",str(conf)),("@B_SUMMARY@",escape(note)),
                ("@LEARNING_ROWS@","\n".join(rows)),("@SECONDARY@",(R/"release/followup-section.html").read_text()),("@R@",prefix)]:
        template=template.replace(k,v)
    F.parent.mkdir(parents=True,exist_ok=True);F.write_text(template)
    d=read(D/"manifest.json")
    d.update(main_pages=src["main_pages"],pdf_pages=src["pages"],reviewed_manuscript_sha256=review["final_pdf_sha256"],
             subsequent_author_note={"filename":"posthoc-note.pdf","sha256":digest(D/"posthoc-note.pdf"),
                                    "bytes":(D/"posthoc-note.pdf").stat().st_size,"in_reviewed_paper":False})
    (D/"manifest.json").write_text(json.dumps(d,indent=2)+"\n")
    md=f"""# 匿名稿与独立审稿材料

**When Can One Driving Simulation Supervise Another Action?**

{verdict}两位均为全新启动的 gpt-6.2-astra、max 会话，第一位看过初稿后复审，第二位只看过定稿一次。第一位复审置信度 4/5，第二位为 {conf}/5。

| 文件 | 内容 |
| --- | --- |
| [匿名定稿](manuscript.pdf) | 全部 19 页。正文至第 8 页，后附影响陈述、AI 披露、文献和技术附录。 |
| [匿名复现补件](supplement.zip) | 共 {sc['members']} 个文件。解压后先读 START-HERE.md。含原生数值回执、理论与实证复算、242 次训练及冻结预测复现。 |
| [主稿 LaTeX 源码](manuscript-source.zip) | 主稿源码和四张图。按包内 README.md 编译，逐页文本与渲染已复核。 |
| [事后英文补核说明](posthoc-note.pdf) | 单独一页。复审后对同一已开封的 67 个测试锚点计算的两个对照，另附[数值分析](../results/secondary-learning/REPORT.md)和[程序](../src/secondary_learning/analyze.py)。 |
| [技术说明与口径澄清](technical-clarifications.md) | 解释第 19 页两种平均方式、11 次查询的物理前提、接口成本与反应式校验伪代码。 |
| [文件指纹](manifest.json) | 定稿、各 ZIP 和独立补核说明的 SHA-256。 |

[中文正式报告](../../doc/work-output/1201-blind-review/index.html) · [第一位初审](../reviews/first-01.md) · [第一位定稿复审](../reviews/first-02.md) · [第二位一次性盲审](../reviews/second-01.md) · [双审验收记录](../results/dual-review.json)

## 可以主张的贡献

在受限终局位接口中，对拥有共同交通布局、又有各自私有失败原因的驾驶 VLA 候选，给出完整表和最佳动作的精确证书方法及单前车条件下的在线查询界。57 个道路重建中，2,736 个完整原生结果由 1,000 次共享查询恢复，同信息的逐动作 Bayes 策略需 1,442 次。固定后者的查询顺序仅替换证明规则，查询降至 1,253。逐动作与共享的匹配赢家搜索均需 1,004 次。新指标指训练标签数量与查询节省，候选来自冻结的 Qwen-Drive 与 Alpamayo。

固定 768 次模拟训练反馈，90 个训练锚点的共享测试得到平均 2,054.44 个硬标签。先锁预测后原生评分的 67 个新菜单上，失败率 21.75%，分散购买为 21.10%。33 条测试录制均与 13 条训练录制分开，本研究曾测过这 33 条录制的其他锚点。定稿后的同板核对中，直接用公开几何边际排序只比真值最优多失败 1/402 次。该结果以事后诊断的身份单独提供。

## 复核

源码从交付 ZIP 独立解压编译，逐页文字与 100 DPI 图像一致。数值补件也从交付 ZIP 解压后完整独立运行，含四项顺序/证明控制、57 个已知尺寸阈值面板、38,080 个原生前车接触帧、7,320 个新原生终局位与训练表的逐格对应及 242 次学习器拟合。[编译结果](../results/archive-source.json) · [数值核对](../results/archive-science.json)

匿名稿保留实际使用的 ICML 2027 模板、研究限制和生成式 AI 参与说明。本次交付为投稿材料及模拟盲审记录。
"""
    (D/"README.md").write_text(md)
    nav=P/"doc/研究导航.md";entry="- 2026-12-01　[独立盲审定稿与确证成本复核](work-output/1201-blind-review/index.html)　[定稿及复现材料](../1201-blind-review/delivery/README.md) · [两位审稿人原始结论](../1201-blind-review/results/dual-review.json)\n"
    text=nav.read_text()
    if entry not in text:nav.write_text(text.rstrip()+"\n"+entry)
    home=P/"README.md";text=home.read_text();entry="- [独立盲审后的定稿与新增实验](doc/work-output/1201-blind-review/index.html) · [匿名定稿及补件](1201-blind-review/delivery/README.md)\n"
    if entry not in text:home.write_text(text.replace("- [研究导航](doc/研究导航.md)\n","- [研究导航](doc/研究导航.md)\n"+entry))
    parser=Links();parser.feed(template);assert len(set(parser.ids))==len(parser.ids) and "@R@" not in template and "@VERDICT@" not in template
    for ref in parser.urls:
        u=urlsplit(ref)
        if u.scheme or u.netloc:continue
        p=(F.parent/unquote(u.path)).resolve() if u.path else F
        assert p.is_file() and p.is_relative_to(P),ref
        if p==F and u.fragment:assert u.fragment in parser.ids,ref
    print(json.dumps(dict(report=str(F),links=len(parser.urls),sections=len(parser.ids),html_sha256=digest(F))))


if __name__=="__main__":build()
