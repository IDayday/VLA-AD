"""Freeze the scene-noise reuse path for new formal feedback workloads."""
from pathlib import Path

CODE = Path(__file__).resolve().parent


def transform(name, output, mixed):
    text = (CODE/name).read_text()
    text = text.replace("    from b10_driver_teacher import sample_chain", "    from common_noise import SceneSampler")
    text = text.replace("            with torch.no_grad():\n                for slot",
        '            with torch.no_grad():\n                sampler = SceneSampler(model, latent, aux, case["token"])\n                for slot')
    orig = 'sample_chain(model, edited, aux, case["token"], noise=0)'
    assert orig in text
    text = text.replace(orig, 'sampler.sample(edited, noise=0)')
    if mixed:
        marker = '        source_root = ROOT / "feedback" / parent["name"] / "formal_v1"'
        text = text.replace(marker, marker + """
        parent_width = sum(common.read(p)["ranks"] for p in source_root.glob("SHARD_*_COMPLETE.json"))
        assert parent_width >= 32 and parent_width % 16 == 0""")
        text = text.replace("{idx%128:04d}", "{idx%parent_width:04d}")
        text = text.replace('    deltas = torch.from_numpy(delta).cuda()\n','')
    file = CODE/output
    assert not file.exists()
    compile(text,str(file),"exec")
    file.write_text(text)


if __name__=="__main__":
    transform("s0_feedback_v2.py","s0_feedback_v3.py",False)
    transform("mixed_feedback_v1.py","mixed_feedback_v2.py",True)
