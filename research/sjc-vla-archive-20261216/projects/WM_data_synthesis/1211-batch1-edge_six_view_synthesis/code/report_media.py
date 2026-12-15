"""Prepare complete, browser-compatible copies of the streams embedded in the report."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import subprocess


TASK = Path(__file__).resolve().parents[1]
MEDIA = TASK / 'work/report-media'
CAMERAS = {
    'wide': ('camera_front_wide_120fov', '前广角'),
    'tele': ('camera_front_tele_30fov', '前长焦'),
    'left': ('camera_cross_left_120fov', '左侧广角'),
    'right': ('camera_cross_right_120fov', '右侧广角'),
    'rear_left': ('camera_rear_left_70fov', '左后视'),
    'rear_right': ('camera_rear_right_70fov', '右后视'),
}
MODES = {'early_brake': '早刹', 'late_brake': '晚刹', 'edge': 'Edge 自主驾驶'}
GA2_SIDE = {'R-3': 'right', 'R-4': 'left', 'I-3': 'right'}
SECONDARY_VIEWS = {
    'R-3': ('right', 'right', 'rear_left'),
    'R-4': ('rear_right', 'rear_left', 'left'),
    'I-3': ('tele', 'left', 'rear_right'),
}


def read(path):
    return json.loads((TASK / path).read_text())


def offline_pairs():
    pairs = []
    names = {'CAM_F0': '前广角', 'CAM_R0': '右前侧广角'}
    for packet in read('data/train/index/manifest.json'):
        category = packet['category']
        for camera, detail in packet['views'].items():
            if not detail['model_generated']:
                continue
            (slot,) = [slot['name'] for slot in packet['slots']
                       if slot['physical_camera'] == camera and slot['crop_xywh'] is None]
            original = TASK / 'data/scene' / category / f'{camera}.mkv'
            edited = TASK / 'data/train/streams' / category / f'{slot}.mp4'
            pairs.append((category, camera, names[camera], (original, edited)))
    if len(pairs) != 4:
        raise ValueError('Expected the four selected edits from the training manifest')
    return pairs


def closed_loop_pairs():
    counts = Counter(camera for cameras in SECONDARY_VIEWS.values() for camera in cameras)
    if counts != {'left': 2, 'right': 2, 'rear_left': 2, 'rear_right': 2, 'tele': 1}:
        raise ValueError('Incorrect secondary camera distribution')
    for category, choices in SECONDARY_VIEWS.items():
        for mode, other in zip(MODES, choices, strict=True):
            replay = TASK / 'data/phase2-nurec' / category / 'replays' / mode
            cameras = [CAMERAS[key] for key in ('wide', other)]
            yield category, mode, other, tuple(replay / f'{camera}.mp4' for camera, _ in cameras)


def embedded_path(source):
    return MEDIA / source.relative_to(TASK).with_suffix('.mp4')


def ga2_pair(kind):
    folder = TASK / 'data/phase3-ga2' / kind / 'edge'
    other = GA2_SIDE[kind]
    return tuple(folder / f'{CAMERAS[key][0]}.mp4' for key in ('wide', other))


def probe(path):
    response = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames,codec_name,duration',
        '-of', 'json', str(path),
    ])
    (stream,) = json.loads(response)['streams']
    return stream


def encode(job):
    source, expected, crf = job
    destination = embedded_path(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix('.tmp.mp4')
    source_meta = probe(source)
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-y', '-threads', '2', '-i', str(source),
        '-map', '0:v:0', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf),
        '-pix_fmt', 'yuv420p', '-threads', '2', '-fps_mode', 'passthrough',
        '-movflags', '+faststart', str(pending),
    ], check=True)
    embedded_meta = probe(pending)
    fields = ('width', 'height', 'r_frame_rate', 'nb_read_frames')
    if (tuple(source_meta[k] for k in fields) != expected
            or tuple(embedded_meta[k] for k in fields) != expected
            or embedded_meta['codec_name'] != 'h264'):
        raise ValueError(f'Unexpected frames or video format: {source}')
    pending.replace(destination)
    with destination.open('rb') as stream:
        sha256 = file_digest(stream, 'sha256').hexdigest()
    return dict(source=str(source.relative_to(TASK)), embedded=str(destination.relative_to(TASK)),
                bytes=destination.stat().st_size, sha256=sha256, **embedded_meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--crf', type=int, default=26)
    args = parser.parse_args()
    offline = [path for _, _, _, paths in offline_pairs() for path in paths]
    closed_loop = [path for _, _, _, paths in closed_loop_pairs() for path in paths]
    jobs = [(p, (832, 480, '8/1', '57'), args.crf) for p in offline]
    jobs.extend((p, (960, 540, '10/1', '93'), args.crf) for p in closed_loop)
    if (TASK / 'records/phase3-scores.json').is_file():
        for kind in SECONDARY_VIEWS:
            jobs.extend((p, (960, 540, '10/1', '93'), args.crf) for p in ga2_pair(kind))
    with ThreadPoolExecutor(max_workers=4) as pool:
        videos = list(pool.map(encode, jobs))
    record = {'status': 'PASS', 'crf': args.crf, 'videos': videos}
    (TASK / 'records/report-media-verification.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'{len(videos)} videos, {sum(v["bytes"] for v in videos):,} bytes before HTML embedding')


if __name__ == '__main__':
    main()
