import subprocess,html,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
entries={"pathtime":"2610.11771","qwen":"2609.00111","zhu":"2609.34440","sparse":"2603.29163","align":"2601.01762","pair":"2603.13842",
"nomura":"2610.39451","fan":"2608.04527","navsim":"2406.15349","pseudo":"2506.04218","hug":"2412.01718","recog":"2506.08052"}
def read(item):
 k,id=item;p=here/(k+'.html')
 if not p.exists():subprocess.run(['curl','-fsSL','--max-time','30','--retry','2','https://arxiv.org/abs/'+id,'-o',str(p)],check=True)
 s=p.read_text()
 def vals(tag):return [html.unescape(v) for v in re.findall('name="citation_'+tag+'" content="([^"]+)"',s)]
 title,=vals('title'); authors=vals('author'); assert authors
 return '@article{'+k+',\n  author={'+ ' and '.join(authors)+'},\n  title={{'+title+'}},\n  journal={arXiv preprint arXiv:'+id+(' (withdrawn)' if k=='fan' else '')+'},\n  year={20'+id[:2]+'},\n  url={https://arxiv.org/abs/'+id+'}\n}\n'
with ThreadPoolExecutor(4) as pool:bib=list(pool.map(read,entries.items()))
venues={
 "recog":("International Conference on Learning Representations",2026,"https://xiaomi-research.github.io/recogdrive/"),
 "pseudo":("Conference on Robot Learning",2025,"https://proceedings.mlr.press/v305/cao25a.html"),
 "navsim":("Advances in Neural Information Processing Systems",2024,"https://arxiv.org/abs/2406.15349"),
 "pair":("CVPR Findings",2026,"https://arxiv.org/abs/2603.13842"),
 "align":("Advances in Neural Information Processing Systems",2026,"https://arxiv.org/abs/2601.01762")}
for i,(key,entry) in enumerate(zip(entries,bib)):
 if key not in venues:continue
 venue,year,url=venues[key]
 entry=entry.replace("@article","@inproceedings")
 entry=re.sub(r"journal=\{[^}]+\}", "booktitle={"+venue+"}", entry)
 entry=re.sub(r"year=\{\d+\}", "year={"+str(year)+"}", entry)
 entry=re.sub(r"url=\{[^}]+\}", "url={"+url+"}", entry)
 if key=="recog" and "Ma, Kun" not in entry:entry=entry.replace("Wang, Bing and","Wang, Bing and Ma, Kun and")
 bib[i]=entry
(here.parents[1]/'paper/references.bib').write_text('\n'.join(bib))
