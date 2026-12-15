"""Recover missing camera-paired nuPlan TRAIN databases into the task package."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sqlite3
from zipfile import ZipFile

from geometry import NAV, VIEWS, read_db, save_json, session, source_paths as mounted_sources


TASK = Path(__file__).resolve().parents[1]
BOSTON_ARCHIVE = Path('/mnt/data/nuplan/nuplan_data/nuplan-v1.1_train_boston.zip')
BOSTON_DB = TASK / 'work/source-db/train_boston'


def source_paths(*, recovered=True):
    databases, cameras = mounted_sources()
    if recovered:
        for database in BOSTON_DB.glob('*.db'):
            if database.stem in cameras:
                databases.setdefault(database.stem, database)
    return databases, cameras


def recover_member(member, cameras):
    log = Path(member.filename).stem
    destination = BOSTON_DB / f'{log}.db'
    pending = destination.with_suffix('.partial')
    BOSTON_DB.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with ZipFile(BOSTON_ARCHIVE) as archive, archive.open(member) as stream, pending.open('wb') as output:
            shutil.copyfileobj(stream, output, length=1024 * 1024)
        if pending.stat().st_size != member.file_size:
            raise ValueError(f'Unexpected DB size for {log}')
    database = destination if destination.exists() else pending
    with read_db(database) as db:
        selected = dict(db.execute('SELECT c.channel, min(i.filename_jpg) FROM image i '
                                   'JOIN camera c ON c.token=i.camera_token GROUP BY c.channel'))
    for camera in VIEWS:
        filename = Path(selected[camera]).relative_to(log)
        if not (cameras[log] / filename).is_file():
            raise ValueError(f'First {camera} camera frame unavailable for {log}')
    if database == pending:
        pending.replace(destination)
    return dict(log=log, session=session(log), archive_member=member.filename,
                crc32=f'{member.CRC:08x}', bytes=member.file_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    inventory = json.loads((TASK/'records/source-inventory.json').read_text())
    forbidden = set().union(*inventory['forbidden_sessions'].values())
    databases, cameras = mounted_sources()
    pkl = {path.stem for path in (NAV/'trainval_navsim_logs/trainval').glob('*.pkl')}
    absent = (cameras.keys() & pkl) - databases.keys()
    eligible = {name for name in absent if session(name) not in forbidden}
    with ZipFile(BOSTON_ARCHIVE) as archive:
        members = [member for member in archive.infolist()
                   if Path(member.filename).parent.as_posix() == 'data/cache/train_boston'
                   and Path(member.filename).suffix == '.db' and Path(member.filename).stem in eligible]
    logs = {Path(member.filename).stem for member in members}
    if len(logs) != len(members):
        raise ValueError('Multiple Boston archive member entries for one log')

    def recover(member):
        try:
            return recover_member(member, cameras)
        except (OSError, sqlite3.DatabaseError, KeyError, ValueError) as error:
            return dict(error=str(error), archive_member=member.filename)

    records = []
    with ThreadPoolExecutor(args.workers) as executor:
        for record in executor.map(recover, members):
            records.append(record)
            if len(records) % 20 == 0:
                print(f'{len(records)}/{len(members)} archive entries checked', flush=True)
    successes = sorted((row for row in records if 'error' not in row), key=lambda row:row['log'])
    errors = [row for row in records if 'error' in row]
    save_json(TASK/'records/boston-source-expansion.json', dict(
        status='PASS' if not errors and len(successes)==len(eligible) else 'PARTIAL',
        archive=str(BOSTON_ARCHIVE), camera_only_logs=len(absent),
        forbidden_logs=len(absent-eligible), available_members=len(members),
        verified_logs=len(successes), logs=successes, errors=errors))
    print(f'{len(successes)} paired TRAIN databases recovered, {len(errors)} errors', flush=True)


if __name__ == '__main__':
    main()
