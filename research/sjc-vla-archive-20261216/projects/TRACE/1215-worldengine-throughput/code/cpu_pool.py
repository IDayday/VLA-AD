"""One map-loading process for a whole node. Worker state is private after fork."""
import concurrent.futures as cf
import multiprocessing as mp
import os,json
from pathlib import Path

def prepare(version,cities):
    if not cities:raise ValueError('empty workload')
    os.environ.update(CUDA_VISIBLE_DEVICES='',WE_CITIES=json.dumps(sorted(set(cities))),WE_SCORE_VERSION=str(version))
    ctx=mp.get_context('forkserver')
    ctx.set_forkserver_preload(['map_preload'])
    # Start the separate interpreter before importing the simulation SDK.
    # Use a randomly named Linux abstract socket. CPFS job paths can be over
    # 108 bytes and some mounts do not implement filesystem sockets.
    from multiprocessing import connection, forkserver
    original=connection.arbitrary_address
    connection.arbitrary_address=lambda family:b'\0we-nr-'+os.urandom(24).hex().encode() if family=='AF_UNIX' else original(family)
    try:
        forkserver.ensure_running()
    finally:
        connection.arbitrary_address=original
    return ctx

def init():
    import map_preload,score_stream
    if getattr(map_preload,'owner',None)!=os.getppid():
        raise RuntimeError('CPU worker did not inherit preloaded city maps')
    score_stream.work=Path(os.environ['WE_WORK'])/str(os.getpid())

def start(count,ctx):
    return cf.ProcessPoolExecutor(count,mp_context=ctx,initializer=init)
