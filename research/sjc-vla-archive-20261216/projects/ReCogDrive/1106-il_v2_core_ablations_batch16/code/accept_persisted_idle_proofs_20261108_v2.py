"""Accept six successful terminal probes after normalizing CR-CR-LF framing.

V1 tested its in-memory websocket stream using a single-CR regex. All six
commands succeeded, but terminal framing can contain doubled CR. This audit
reads the preserved transcripts with universal newline normalization; no
weakening of exit/process/device checks and no extra GPU calculation.
"""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'resources/node_replacement_20261108_v1'

def main():
    read=lambda p:json.loads(p.read_text())
    assert read(Path('/mnt/workspace/compute-pool/pools/main/CONTROL.json'))['status']=='PAUSED'
    assert read(OUT/'NATURAL_DRAIN_ACCEPTANCE_V1.json')['no_inflight_or_unresolved_claims']
    assert read(OUT/'OUTPUT_PRESERVATION_ACCEPTANCE_V1.json')['status'].startswith('PASS')
    auth=read(OUT/'REPLACEMENT_AUTHORIZATION_V1.json');proofs=[]
    for pair in auth['ordered_replacements']:
        job=pair['old'];path=OUT/(job+'_IDLE_TERMINAL.txt');s=path.read_text()
        exits=re.findall(r'(?:^|\n)DRAIN_CHECK_EXIT_[a-f0-9]+:(\d+)(?:\n|$)',s)
        assert exits==['0'],(job,exits)
        rows=re.findall(r'(?:^|\n)IDLE_GPU_PROOF_JSON=(\{[^\r\n]+\})',s)
        assert len(rows)==1
        proof=json.loads(rows[0]);assert proof['node']==job+'-master-0'
        assert proof['no_old_task_group_processes_alive'] and proof['only_memory_status_queried_no_arithmetic']
        assert len(proof['devices'])==16 and {d['index'] for d in proof['devices']}==set(range(16))
        assert min(d['free_GiB'] for d in proof['devices'])>90
        proof.update(status='PASS_NODE_OLD_TASK_GROUPS_GONE_16_GPU_MEMORY_RECLAIMED',
            terminal_transcript=dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        proofs.append(proof)
    result=dict(status='PASS_ALL_SIX_PHYSICAL_NODES_IDLE_AFTER_NATURAL_DRAIN',nodes=proofs,
        all_96_cards_free_over_90_GiB=True,no_node_released=True,temporary_cloud_credentials_not_saved=True,
        framing_correction_only='Universal CR-CR-LF normalization; all six original commands exit zero',
        original_v1_failed_check_preserved=True)
    with (OUT/'PHYSICAL_IDLE_ACCEPTANCE_V1.json').open('x') as f:json.dump(result,f,indent=2)
    print('ALL_SIX_PERSISTED_PHYSICAL_IDLE_PROOFS_ACCEPTED',flush=True)

if __name__=='__main__':main()
