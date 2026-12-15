"""Read an oriented source from the real byte cache and replay the same phone JPEGs."""
import hashlib
import io
import json

from PIL import Image

from training.reframing.dataset import iter_frames


def test_cached_source_is_verified_oriented_and_replayed(tmp_path):
    storage = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (520, 380), (90, 120, 60)).save(storage, "JPEG", exif=exif)
    source_bytes = storage.getvalue()
    sha = hashlib.sha256(source_bytes).hexdigest()
    cache = tmp_path / "sources"
    cache.mkdir()
    (cache / sha).write_bytes(source_bytes)
    manifest = tmp_path / "blind.json"
    manifest.write_text(json.dumps([{"id": 17, "author": "test", "sha256": sha}]))
    rows = [(m, jpeg) for m, _, jpeg in iter_frames("blind", manifest=manifest, directory=cache)]
    assert len(rows) == 19
    assert set(path.name for path in cache.iterdir()) == {sha}
    for (meta, jpeg), (again, _, encoded) in zip(rows, iter_frames("blind", manifest=manifest, directory=cache), strict=True):
        assert meta == again and jpeg == encoded
        x0, y0, x1, y1 = meta["reference_px"]
        # Source EXIF rotation must have been applied before choosing a sensor window.
        assert (x0 + x1, y0 + y1) == (380, 520)
        with Image.open(io.BytesIO(jpeg)) as frame:
            assert not frame.getexif()
