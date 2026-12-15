"""Verify restoration identity, parent chain, and immutability for all deployed trial archives."""
from checkpoint import ROOT,TASK,read,save,verify,digest,now
def main():
    audited={}
    for manifest in sorted(ROOT.glob('*/CHECKPOINT.json')):
        m=verify(manifest.parent.name)
        if m['parent']:
            parent=ROOT/m['parent']/'CHECKPOINT.json'
            assert digest(parent)==m['parent_sha256']
        entries=[manifest.parent,*manifest.parent.rglob('*')]
        assert all((p.stat().st_mode&0o222)==0 for p in entries)
        audited[m['id']]=dict(parent=m['parent'],sha256=digest(manifest),files=len(m['sha256']))
    default=read(TASK/'ACTIVE.json')
    assert default['sha256']==audited[default['id']]['sha256']
    rollback=read(TASK/'records/v000-wide/rollback.json')
    assert len(rollback['scenes'])==4 and all(s['max_abs_error']==0 for s in rollback['scenes'])
    save(TASK/'records/archive-audit.json',dict(utc=now(),status='accepted',versions=audited,
         default_at_audit=default['id'],empirical_restore=digest(TASK/'records/v000-wide/rollback.json')))
if __name__=='__main__':main()
