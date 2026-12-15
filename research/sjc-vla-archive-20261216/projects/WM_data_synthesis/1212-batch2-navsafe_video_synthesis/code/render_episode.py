"""Keep a complete episode on one card, including all dependent camera edits."""

from copy import deepcopy
import json
from pathlib import Path

from anchor_reference import crop_anchors, use_anchor
from camera import sha
from geometry import save_json
from prepare_inputs import TASK


def condition_vehicles(row):
    """Limit the shared pickup reference to the vehicle below its oversize-load board."""
    if 'source_frames' not in row:
        return
    for obj in row['objects']:
        if obj['reference_sha256']=='9d9687ae6b0581020d744aecdf6988af7200ea7a0cc36adb517f60ce6bdd358f':
            obj['reference_crop_xyxy']=[0,56,263,275]
            obj['caption']+=' Plain cab roof, low open cargo bed and orange body.'
        elif obj['reference_sha256']=='7c37ab80936491fc87fe16d6f5b885aca8e1db4e27e8f472b1e6bc87b26f1594':
            obj['caption']+=' Rounded blue compact passenger car with a closed curved roof and short wheelbase.'


def freeze(path, rows):
    payload = ''.join(json.dumps(row,sort_keys=True)+'\n' for row in rows)
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f'Input changed during resume: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(payload)
    pending.replace(path)


def verify_camera(render, key, digest, seed, steps):
    receipt = json.loads((render/f'{key}.json').read_text())
    if (receipt['sample_id'] != key or receipt['manifest_sha256'] != digest or
            receipt['seed'] != seed or receipt['steps'] != steps or
            receipt['video_sha256'] != sha(render/f'{key}.mp4') or receipt['edited_frames'] <= 0):
        raise ValueError(f'Invalid render receipt for {key}')
    if not all((render/key/f'{i:02}.png').is_file() for i in range(57)):
        raise ValueError(f'Incomplete training frame sequence for {key}')


def run_episode(episode, output, seed, steps, infer):
    key = episode['sample_id']
    cameras = episode['cameras']
    anchors = episode['anchor_cameras']
    active = set(anchors.values())
    primary = [row for row in cameras if row['sample_id'].split('--')[1] in active]
    dependent = [deepcopy(row) for row in cameras if row not in primary]
    if not primary or len(primary) != len(active):
        raise ValueError(f'Invalid anchor set for {key}')
    work = output.parent/'episodes'/key
    work.mkdir(parents=True,exist_ok=True)
    proof = {}
    references = {}
    fallback = []

    def render_group(name, rows):
        manifest = work/f'{name}.jsonl'
        freeze(manifest, rows)
        infer(manifest, output, steps, seed)
        digest = sha(manifest)
        for row in rows:
            camera_key = row['sample_id']
            verify_camera(output, camera_key, digest, seed, steps)
            proof[camera_key] = dict(manifest=str(manifest), sha256=digest,
                                     receipt_sha256=sha(output/f'{camera_key}.json'))

    render_group('anchors', primary)
    if dependent:
        case = json.loads((TASK/'data/staged'/key/'case.json').read_text())
        for anchor in sorted(active):
            crops = crop_anchors(case, anchor, output, work)
            for actor, crop in crops.items():
                if anchors.get(actor) == anchor:
                    references[actor] = crop
        for row in dependent:
            for obj in row['objects']:
                track = obj['track_id']
                if track in references:
                    use_anchor(obj, references[track])
                else:
                    fallback.append(dict(camera=row['sample_id'], track=track))
        render_group('siblings', dependent)
    save_json(work/'complete.json',dict(status='PASS',sample_id=key,cameras=proof,
              references=references, fallback=fallback, seed=seed, steps=steps))
    print(f'EPISODE_READY {key} {len(proof)} cameras, {len(fallback)} fallback references',flush=True)
