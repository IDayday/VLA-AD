"""Deliver an anonymous paper and verify an independent source rebuild for every page."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import pymupdf

TASK = Path(__file__).resolve().parents[2]
SOURCE = TASK/'runtime/edge-closed-paper/source'
RUNTIME = SOURCE.parent
DELIVERY = TASK/'delivery'
LATEX = '/mnt/workspace/latex-tools/bin/latexmk'

def digest(path):
    with path.open('rb') as stream:
        checksum=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b''):
            checksum.update(block)
        return checksum.hexdigest()

def compile_in(folder, log):
    with log.open('w') as handle:
        subprocess.run(['bash','compile.sh'],cwd=folder,stdout=handle,stderr=subprocess.STDOUT,
                       env=dict(os.environ,LATEXMK=LATEX),check=True)
    text = (folder/'build/manuscript.log').read_text()
    if re.search(r'undefined references|Citation .+ undefined|Reference .+ undefined|multiply defined|LaTeX Error|Overfull \\hbox \((?:[1-9]\d+)\.',text):
        raise ValueError('Typesetting, citation or defined-label error')

def pack(slug,deployment,source=None):
    paper=(TASK/source).resolve(strict=True) if source else SOURCE
    if not paper.is_relative_to(TASK/'runtime') or paper.name!='source':
        raise ValueError('Expected a project-owned manuscript source directory')
    scratch=paper.parent
    if not re.fullmatch(r'ab-closed-[a-z0-9-]+',slug):
        raise ValueError('Expected a new closed-loop paper version')
    manifest=(TASK/deployment).resolve(strict=True)
    evidence_root=TASK/'results/evening-scorecard/closed-deployment'
    uses_epdms_role=r'\input{epdms-role-values}' in (paper/'manuscript.tex').read_text()
    if manifest.suffix!='.json' or DELIVERY not in manifest.parents:
        raise ValueError('Expected a signed local deployment manifest')
    normalized=None
    if (scratch/'qualified-pair.json').is_file():
        from qualified_pair_paper import verify_pair
        normalized=verify_pair(manifest)
        if normalized!=json.loads((scratch/'qualified-pair.json').read_bytes()):
            raise ValueError('Printed role choices no longer match the actual full deployment')
        if r'\input{primary-role-values}' not in (paper/'manuscript.tex').read_text():
            raise ValueError('Missing numerical binding for this deployment')
    elif slug.startswith('ab-closed-human') or slug=='ab-closed-reviewed':
        proof=json.loads(manifest.read_bytes())
        model_file=TASK/proof['models']['path']
        if digest(model_file)!=proof['models']['sha256']:
            raise ValueError('The joint deployment manifest has changed')
        common=json.loads(model_file.read_bytes())
        asset_file=TASK/common['numeric_assets']['path']
        program=TASK/common['program']['path']
        if digest(asset_file)!=common['numeric_assets']['sha256'] or digest(program)!=common['program']['sha256']:
            raise ValueError('The numerical assets or shared inference program changed')
        assets=json.loads(asset_file.read_bytes())
        provenance=json.loads((TASK/'records/edge-human-reference-provenance.json').read_bytes())
        trained=[r['weights']['sha256'] for r in provenance['seeds']]
        shared=[r['sha256'] for r in assets['human_reference_weights']]
        if (set(common['readout'])!={'A','B'} or set(common['roles'])!={'A','B'} or len(trained)!=3
                or shared!=trained or not assets['human_reference_weights_only']):
            raise ValueError('A and B must both use the same three verified human-trained reference heads')
        if uses_epdms_role:
            role=json.loads((evidence_root/'epdms-role-sources.json').read_bytes())
            if role['models']!=proof['models'] or role['B']!=common['roles']['B'] or not role['v2_and_NavHard_same_deployed_readout']:
                raise ValueError('The full and linked ePDMS paper rows must cite this exact B deployment')
    dest = DELIVERY/slug
    if dest.exists():
        raise FileExistsError(dest)
    compile_in(paper,scratch/'deliver-build.log')
    src_pdf = paper/'build/manuscript.pdf'
    with TemporaryDirectory(dir=scratch,prefix='package-') as work:
        work=Path(work)
        out=work/'delivery';out.mkdir()
        pdf=out/'manuscript.pdf';shutil.copy2(src_pdf,pdf)
        archive=out/'manuscript-source.zip'
        with ZipFile(archive,'w',compression=ZIP_DEFLATED) as z:
            for path in sorted(paper.rglob('*')):
                rel=path.relative_to(paper)
                if path.is_file() and rel.parts[0]!='build' and (path.suffix in {'.tex','.bib','.sty','.bst','.pdf'} or rel.name in {'compile.sh','README.txt'}):
                    if path.suffix in {'.tex','.bib','.txt'} and '/mnt/workspace' in path.read_text():
                        raise ValueError(f'Author path in {rel}')
                    z.write(path,rel)
        second=work/'independent';second.mkdir()
        with ZipFile(archive) as z:
            if z.testzip():
                raise ValueError('Unreadable source zip')
            z.extractall(second)
        compile_in(second,work/'clean-build.log')
        with pymupdf.open(pdf) as first,pymupdf.open(second/'build/manuscript.pdf') as other:
            assert len(first)==len(other)
            texts=[]
            for no,(a,b) in enumerate(zip(first,other,strict=True),1):
                if a.get_text(sort=True)!=b.get_text(sort=True) or a.get_pixmap(dpi=96).samples!=b.get_pixmap(dpi=96).samples:
                    raise ValueError(f'Source differs on page {no}')
                texts.append(a.get_text())
            refs=next(i for i,t in enumerate(texts,1) if 'References' in [s.strip() for s in t.splitlines()])
            app=next(i for i,t in enumerate(texts,1) if 'A. Certificates, ties, and physical coordinates' in t)
            ref_lines=[line.strip() for line in texts[refs-1].splitlines()]
            pre=ref_lines[:ref_lines.index('References')]
            running_title=re.search(r'\\icmltitlerunning\{([^}]+)\}',(paper/'manuscript.tex').read_text()).group(1)
            body_before_refs=[line for line in pre if line and not line.isdecimal() and line!=running_title]
            last_body_page=refs if body_before_refs else refs-1
            assert 0<last_body_page<=8 and app>refs and len(texts)>app
        evidence={'pdf_sha256':digest(pdf),'source_zip_sha256':digest(archive),'pages':len(texts),
                  'selectable_text_identical_pages':len(texts),'raster_identical_pages_96dpi':len(texts),
                  'main_text_pages':list(range(1,last_body_page+1)),'reference_pages':list(range(refs,app)),'body_and_references':list(range(1,app)),
                  'appendix':list(range(app,len(texts)+1))}
        (out/'source-verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
        lineage={'created_utc':datetime.now(timezone.utc).isoformat(),'pdf_sha256':digest(pdf),'source_zip_sha256':digest(archive),
                 'parent_reviewed_pdf_sha256':digest(DELIVERY/'ab-transfer-review-dec06/manuscript.pdf'),
                 'review_status_at_export':'new author manuscript; review completion requires separate exact-PDF receipts',
                 'deployment':str(manifest.relative_to(TASK)),'deployment_manifest_sha256':digest(manifest)}
        (out/'version.json').write_text(json.dumps(lineage,indent=2)+'\n')
        ledger=TASK/'results/evening-scorecard/target-selection'
        shutil.copy2(ledger/'official-navtest.csv',out/'navtest-trials.csv')
        shutil.copy2(ledger/'summary.json',out/'navtest-trials.json')
        if (evidence_root/'complete-hug-family.json').is_file():
            for ext in ('csv','json'):
                shutil.copy2(evidence_root/f'complete-hug-family.{ext}',out/f'full-hugsim-trials.{ext}')
        accounting=json.loads((evidence_root/'paper-sources.json').read_bytes())
        if uses_epdms_role:
            accounting['deployed_ePDMS_role']=json.loads((evidence_root/'epdms-role-sources.json').read_bytes())
        if normalized:
            witness=TASK/'results/physical-certificate-artifact/physical-witnesses-and-verifier.zip'
            w=json.loads((witness.parent/'complete.json').read_bytes())
            if w['status']!='PORTABLE_CERTIFICATE_VERIFIER_REPRODUCED' or digest(witness)!=w['zip_sha256']:
                raise ValueError('The anonymous certificate supplement failed its recorded hash')
            with ZipFile(witness) as proofs:
                if proofs.testzip() or not {'README.txt','verify.py','inputs.npz','manifest.json'}<=set(proofs.namelist()):
                    raise ValueError('Incomplete portable witness supplement')
            shutil.copyfile(witness,out/witness.name)
            accounting['anonymous_witness_supplement']={'filename':witness.name,'sha256':w['zip_sha256'],'bytes':witness.stat().st_size}
            accounting['selected_deployment']=normalized
            (out/'actual-pair-parity.json').write_text((manifest.parent/'independent-all-model-parity.json').read_text())
        (out/'deployment-sources.json').write_text(json.dumps(accounting,indent=2)+'\n')
        out.rename(dest)
    print(json.dumps({'location':str(dest),'pages':len(texts),'references':refs,'appendix_start':app,'sha':lineage['pdf_sha256']},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('edition');p.add_argument('--deployment',required=True);p.add_argument('--source',type=Path);args=p.parse_args();pack(args.edition,args.deployment,args.source)

