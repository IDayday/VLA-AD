"""Publish the three recorded review decisions for an exact, independently rebuilt PDF."""
import argparse
import datetime as dt
import json
from pathlib import Path
from qualified_pair_paper import T, ref, check, read

PASS={'Weak Accept','Accept','Strong Accept'}

def main(edition,prefix):
    root=T/'delivery'/edition
    pdf=ref(root/'manuscript.pdf')
    verified=read(root/'source-verification.json')
    assert pdf['sha256']==verified['pdf_sha256'] and verified['pages']==verified['raster_identical_pages_96dpi']
    iteration=T/'records'/f'review-isolation-{prefix}-iteration.json'
    blind=T/'records'/f'review-isolation-{prefix}-direct.json'
    for p,phase in ((iteration,'iteration'),(blind,'blind')):
        v=read(p)
        assert v['passed'] and v['phase']==phase and v['pdf_sha256']==pdf['sha256'] and not v['synthetic']
    reviews={}
    for slot,folder in [('iteration',prefix+'-iteration-review'),('blind-a',prefix+'-blind-a'),('blind-b',prefix+'-blind-b')]:
        where=T/'review/harness'/folder
        captured=read(where/'native-capture.json'); result=read(where/'review.json')
        assert captured['pdf_sha256']==pdf['sha256'] and captured['slot']==slot and captured['eligible'] and not captured['synthetic']
        assert result['recommendation']==captured['recommendation'] and result['recommendation'] in PASS and not result['unreadable_pages']
        assert captured['review_sha256']==ref(where/'review.json')['sha256']
        actual=captured['effective_thread']
        assert actual['model']=='gpt-6.2-astra' and actual['reasoningEffort']=='max'
        assert not actual['runtimeWorkspaceRoots'] and not captured['audit']['observed_allowed_tools']
        if slot!='iteration':
            assert captured['fresh_first_read'] and not captured['history_before'] and captured['history_turn_ids']==[captured['turn_id']]
        reviews[slot]={'grade':result['recommendation'],'thread':captured['thread_id'],'model':actual['model'],'effort':actual['reasoningEffort'],
                'fresh_first_read':captured['fresh_first_read'],'review':ref(where/'review.json'),'isolation':ref(where/'native-capture.json')}
    assert len({v['thread'] for v in reviews.values()})==3
    sources=read(root/'deployment-sources.json')['selected_deployment']
    check(sources['sources']['pair'])
    result={'verified_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'pdf_sha256':pdf['sha256'],'pages':verified['pages'],
        'independent_direct_passes':2,'returned_iteration':ref(iteration),'direct_read_checks':ref(blind),'reviews':reviews,
        'selected_roles':sources['roles'],'model_evidence':sources['sources']['pair'],'source_verification':ref(root/'source-verification.json'),
        'paper_source':ref(root/'manuscript-source.zip'),'scope':'Internal simulated peer review of exactly this PDF.'}
    p=root/'acceptance.json'
    if p.is_file():
        old=read(p);assert {k:v for k,v in old.items() if k!='verified_utc'}=={k:v for k,v in result.items() if k!='verified_utc'}
    else:
        p.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(p,{slot:row['grade'] for slot,row in reviews.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('edition');p.add_argument('prefix');a=p.parse_args();main(a.edition,a.prefix)
