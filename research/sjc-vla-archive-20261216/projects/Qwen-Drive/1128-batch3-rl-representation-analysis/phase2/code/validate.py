"""Check coverage, direct numerical spot checks and integrated report links."""
import base64
import csv
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image

from trends import METRICS, GROUPS, LAYERS, OUTPUT, POSITIONS, FIRST_WORK, full_metrics, read, write
from publish import DEST, SNAPSHOT

WORK = OUTPUT.parent


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.targets = set()
        self.images = []
        self.dependencies = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            assert attributes["id"] not in self.ids
            self.ids.add(attributes["id"])
        self.targets.update(attributes[k] for k in ("href", "src") if k in attributes)
        if tag == "img":
            self.images.append(attributes["src"])
        if tag in ("link", "script", "iframe", "object"):
            self.dependencies.append(tag)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_offline():
    # Open a copy by itself in a new directory. Decode every image using only
    # the bytes in that copy.
    refs = References()
    with TemporaryDirectory(dir=WORK) as temp:
        standalone = Path(temp) / "report.html"
        copyfile(DEST, standalone)
        refs.feed(standalone.read_text())
        assert not refs.dependencies and len(refs.images) == 54
        prefix = "data:image/webp;base64,"
        for src in refs.images:
            assert src.startswith(prefix)
            image_bytes = base64.b64decode(src[len(prefix):], validate=True)
            with Image.open(BytesIO(image_bytes)) as image:
                assert image.format == "WEBP" and image.width == 2400 and image.height > 0
                image.load()
        prefix = "data:text/tab-separated-values;charset=utf-8;base64,"
        tsv = [base64.b64decode(url[len(prefix):], validate=True) for url in refs.targets if url.startswith(prefix)]
        assert tsv == [(OUTPUT/"layer-metrics.tsv").read_bytes()]
    return refs


def main():
    refs = verify_offline()
    assert {"phase2","phase2-patterns","phase2-visual","result","appendix"} <= refs.ids
    for url in refs.targets:
        if url.startswith("data:"):
            continue
        reference = urlsplit(url)
        if reference.scheme:
            continue
        if not reference.path:
            assert reference.fragment in refs.ids
            continue
        target=DEST.parent / unquote(reference.path)
        assert target.is_file(), target
    old = read(FIRST_WORK/"validation.json")["sha256"][str(DEST)]
    assert digest(SNAPSHOT) == old
    manifest=read(FIRST_WORK/"manifest.json")
    accepted=read(OUTPUT/"acceptance.json")
    assert accepted["configurations"]==512 and accepted["layer_31_tensor_parity"]==172
    with np.load(OUTPUT/"trends.npz") as z:
        cube=z["values"]
        assert cube.shape==(16,8,4,5) and np.isfinite(cube).all()
    with np.load(OUTPUT/"representations.npz") as z:
        features=z["vectors"]
        scenes=list(z["tokens"])
        assert list(z["positions"]) == list(POSITIONS) and list(z["layers"])==LAYERS
    assert features.shape == (156,2,16,4,2560) and np.isfinite(features).all()
    mapping={t:i for i,t in enumerate(scenes)}
    counted=0
    for i,l in enumerate(LAYERS):
        root=OUTPUT/f"layer-{l}"
        geometry=read(root/"geometry.json")
        with (root/"scene-projections.tsv").open() as stream:
            rows=list(csv.DictReader(stream,delimiter="\t"))
            assert len(rows)==3364
            assert len({(r["pairs"],r["position"],r["scene_token"]) for r in rows})==3364
            counted+=len(rows)
        for j,n in enumerate(GROUPS):
            ids=manifest["groups"][str(n)]
            with np.load(root/f"group-{n}.npz") as z:
                assert list(z["tokens"])==ids
                pick=[mapping[t] for t in ids]
                d=features[pick,1,i].astype(float)-features[pick,0,i].astype(float)
                for p,s in enumerate(POSITIONS):
                    observed=full_metrics(geometry[str(n)]["sites"][s])
                    np.testing.assert_allclose(cube[i,j,p],observed,atol=1e-12)
                    np.testing.assert_allclose(d[:,p].mean(axis=0),z[f"{s}_mean"],atol=1e-10)
                    power=np.linalg.svd(d[:,p],compute_uv=False)**2
                    np.testing.assert_allclose(np.cumsum(power)[[0,4,9]]/power.sum(),observed[:3],atol=1e-9)
    with (OUTPUT/"layer-metrics.tsv").open() as f:
        assert len(list(csv.DictReader(f,delimiter="\t")))==512
    chosen = read(OUTPUT/"visual-layer-selection.json")["selected"]
    assert len(chosen)==3 and "31" not in chosen
    record={"status":"accepted","layers":LAYERS,"pairs":156,"configurations":512,
            "main_vectors":19968,"diagnostic_scenes":16,"scene_projection_rows":counted,
            "plotted_layers":list(map(int,chosen)),"embedded_figure_count":len(refs.images),
            "offline_main_tsv_verified":True,"html_size_bytes":DEST.stat().st_size,
            "references_checked":len(refs.targets),"phase1_report_sha256":old,
            "sha256":{str(f):digest(f) for f in (DEST,OUTPUT/"trends.json",OUTPUT/"layer-metrics.tsv",
                                              OUTPUT/"representations.npz")}}
    write(WORK/"validation.json",record)
    print({k:v for k,v in record.items() if k!="sha256"})


if __name__=="__main__":
    main()
