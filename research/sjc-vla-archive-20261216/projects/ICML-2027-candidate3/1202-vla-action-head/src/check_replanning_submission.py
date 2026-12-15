"""Audit the anonymous combined manuscript against local frozen evidence and the ICML submission format."""
import hashlib
import json
from pathlib import Path
import re
from datetime import datetime,timezone
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'paper/replanning'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def record(p):
    return json.loads(p.read_text())
def require(condition,why):
    if not condition:raise ValueError(why)

def main():
    pdf=PAPER/'build/main.pdf';doc=pymupdf.open(pdf)
    pages=[p.get_text() for p in doc];toc={n:i for _,n,i in doc.get_toc()}
    text='\n'.join(pages);src='\n'.join(p.read_text() for p in PAPER.glob('*.tex'))
    bbl=(PAPER/'build/main.bbl').read_text()
    require(doc.metadata['author']=='Anonymous Authors','Identifying authors in PDF metadata')
    require(all(x not in text for x in ['/mnt/workspace','candidate3','TBD','TODO','FIXME','AUTHORERR']),'Local path, unresolved style error or unfinished note in manuscript')
    require(all(x in src for x in [r'\usepackage{icml2027}',r'\section*{AI Disclosure Statement}',r'\section*{Impact statement}',r'\input{appendix}']),'Author-format fields missing')
    require(pdf.stat().st_size<=10_000_000,'PDF exceeds the ICML file-size limit')
    require(all(abs(page.rect.width-612)<1 and abs(page.rect.height-792)<1 for page in doc),'Unexpected page extent')
    impact=next((j for j,s in enumerate(pages,1) if 'Impact statement' in s),None)
    appendix_page=next((i for title,i in toc.items() if title.startswith('Action generation, calibration')),None)
    require(impact is not None and appendix_page is not None,'Main or supplementary section boundary missing')
    floats=[j for j,s in enumerate(pages[:appendix_page-1],1) if re.search(r'^\s*(?:Figure|Table)\s+\d+\.',s,re.M)]
    body_page=max([impact,*floats])
    require(body_page<=8,'Main text and its floats exceed eight pages')
    require(any('References' in z for z in pages) and any('Action generation, calibration' in z for z in pages),'References or appendix missing')
    log=(PAPER/'build/main.log').read_text()
    require(not re.search(r'Overfull \\[hv]box|undefined references|Citation .* undefined|Reference .* undefined|Missing character:',log,re.I),'Unresolved layout, font or reference issues')
    keys=set()
    for group in re.findall(r'\\cite\w*(?:\[[^\]]*\])?\{([^}]+)\}',src):keys.update(group.split(','))
    require(not {k for k in keys if '{'+k+'}' not in bbl},'Unresolved bibliography entry')
    released=record(PAPER/'build/released-numbers.json')
    for ref,expected in released['sources'].items():require(digest(ROOT/ref)==expected,'An automatically typeset native source changed')
    required={}
    for split,r in [('TEST',12146),('NAVHARD',5912),('TUNE-confirmation',15859)]:
        p=ROOT/'evidence/credit_inertia'/('opened-'+split+'.json');d=record(p)
        require(d['status']=='PASS' and d['observations']==r,'Unexpected frozen official population')
        required[str(p.relative_to(ROOT))]=digest(p)
        metrics=d['primary_policy_minus_beta0'];metric='two_stage_ePDMS' if split=='NAVHARD' else 'ePDMS'
        for name in ['history-ctra','history-previous-vla','online-memory']:
            value=metrics[name][metric]['absolute']
            require(f'{100*value:.3f}' in src,f'Missing published {split}/{name} score')
    figures=[]
    for p in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',src):
        path=(PAPER/p).resolve();require(path.is_file(),'Missing paper figure');figures.append({'file':path.name,'sha256':digest(path)})
    r={'status':'PASS','utc':datetime.now(timezone.utc).isoformat(),'pdf':digest(pdf),'bytes':pdf.stat().st_size,'pages':len(pages),'last_main_body_page':body_page,
       'anonymous_metadata':doc.metadata['author'],'citation_keys':len(keys),'frozen_main_sources':required,'released_text_sources':released['sources'],
       'figures':figures,'mechanical_only':True,'review_ratings':[],
       'conference_guidelines':['https://icml.cc/Conferences/2027/CallForPapers','https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors']}
    path=PAPER/'build/selfcheck.json';tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(path)
    print(len(pages),body_page,pdf.stat().st_size,len(keys),len(figures),r['pdf'])
if __name__=='__main__':main()
