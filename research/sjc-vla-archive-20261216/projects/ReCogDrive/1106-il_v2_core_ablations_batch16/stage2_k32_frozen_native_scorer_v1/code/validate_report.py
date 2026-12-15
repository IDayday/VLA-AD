from s254_common import *
import re

def main():
 report=W/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html';original=(ROOT/'provenance/REPORT_BEFORE_S254_S255.html').read_text();new=report.read_text()
 stripped=new
 for key in ['B16_S254','B16_S255']:
  stripped=re.sub(r'<!-- '+key+r' BEGIN -->.*?<!-- '+key+r' END -->','',stripped,flags=re.S)
 for nav in ['<a href="#frozen-score-adaptation">评分适配是否必要</a>','<a href="#learned-space-random-directions">有效空间内的方向结构</a>']:stripped=stripped.replace(nav,'')
 assert stripped==original,'An existing report section changed'
 ids=re.findall(r'\bid="([^"]+)"',new);assert len(ids)==len(set(ids))
 for anchor in re.findall(r'href="#([^"]+)"',new):assert anchor in ids,anchor
 section=re.search(r'<!-- B16_S254 BEGIN -->(.*?)<!-- B16_S254 END -->',new,re.S).group(1)
 proof=read(ROOT/'acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json')
 for row in proof['rows']:
  for key in ['ePDMS','Base_ePDMS','main_ePDMS']:assert f'{row[key]:.4f}' in section
 assert '零适配' in section and '91.5098284337' in section and '新增训练更新＝0' in section
 atomic(ROOT/'acceptance/REPORT_ACCEPTANCE.json',dict(status='PASS_S254_REPORT_NUMBERS_LINKS_AND_ALL_PREVIOUS_CONTENT',time=stamp(),report=ref(report),scientific_source=ref(ROOT/'acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json'),new_sections=['frozen-score-adaptation','learned-space-random-directions'],all_previous_HTML_byte_identical_after_removing_owned_insertions=True))
 print('S254_REPORT_INDEPENDENT_ACCEPTANCE_PASS',flush=True)
if __name__=='__main__':main()
