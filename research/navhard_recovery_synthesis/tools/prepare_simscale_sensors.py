"""Extract and decode exactly the audited four-camera/four-history inputs."""
import concurrent.futures as cf
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/simscale/sensors_shard0'

def decode_and_write(relative, raw):
    array = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if array is None or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError('Image failed decode: ' + relative)
    if min(array.shape[:2]) < 100:
        raise ValueError('Unexpected small image: ' + relative)
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    # A cheap diagnostic, not a data-selection filter.
    return relative, {'shape': list(array.shape), 'sample_std': float(array[::16, ::16].std()),
                      'bytes': len(raw)}

def main():
    start = time.monotonic()
    cv2.setNumThreads(1)
    manifest = json.loads((ROOT / 'data/manifests/simscale_shard0_metadata.json').read_text())
    wanted = {p for row in manifest['rows'] for frame in row['synthetic_camera_paths'] for p in frame.values()}
    archive = ROOT / 'data/simscale/downloads/simscale_recovery_v1.0-0_sensor_blobs_hist_0.tar.gz'
    receipt = json.loads(archive.with_name(archive.name+'.download.json').read_text())
    assert receipt['state'] == 'complete' and receipt['actual_sha256'] == receipt['sha256']
    OUT.mkdir(parents=True, exist_ok=False)
    results, seen, pending = {}, set(), set()
    with cf.ThreadPoolExecutor(max_workers=4) as pool, tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            relative = '/'.join(Path(member.name).parts[-3:])
            if relative not in wanted:
                continue
            assert relative not in seen
            seen.add(relative)
            pending.add(pool.submit(decode_and_write, relative, tar.extractfile(member).read()))
            if len(pending) >= 16:
                done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for task in done:
                    key, value = task.result()
                    results[key] = value
            if len(seen) % 1000 == 0:
                print(json.dumps({'extracted': len(seen), 'expected': len(wanted)}), flush=True)
        for task in cf.as_completed(pending):
            key, value = task.result()
            results[key] = value
    missing = sorted(wanted - seen)
    assert not missing, missing[:5]
    for row in manifest['rows']:
        row['sensor_root'] = str(OUT)
        row['qualification'] = 'metadata_and_four_camera_four_history_decode_passed_geometry_pending'
    manifest.update(status='inputs_qualified_geometry_pending', sensor_archive_sha256=receipt['sha256'],
                    expected_images=len(wanted), decoded_images=len(results), missing_images=missing,
                    sensors_wall_seconds=time.monotonic()-start)
    (ROOT / 'data/manifests/simscale_shard0_inputs.json').write_text(json.dumps(manifest, indent=2))
    (ROOT / 'data/manifests/simscale_shard0_image_audit.json').write_text(json.dumps(results))
    print(json.dumps({'status': manifest['status'], 'images': len(results), 'scenes':len(manifest['rows']),
                      'wall_seconds': manifest['sensors_wall_seconds'], 'gpu_hours':0}), flush=True)

if __name__ == '__main__':
    main()
