"""Reuse NuRec's per-scene backend leases and share a locked exact RGB cache."""

from collections import OrderedDict
import os
from pathlib import Path
import sys
from threading import Lock

from slang_ppu import enable_slangtorch_ppu


BASE = Path('/mnt/data/alpasim/0.197.0-ppu22/alpagym/releases/20261209-nurec-l3')
sys.path.insert(0, str(BASE))
from shared_renderer import frame_key


def main():
    enable_slangtorch_ppu(Path(os.environ['SLANGC_PATH']))
    from alpasim_rpc import with_alpasim_service
    from nurec.grpc import serve
    from nurec.grpc.protos import sensorsim_pb2 as pb

    register = with_alpasim_service(serve.add_SensorsimServiceServicer_to_server, pb.DESCRIPTOR)

    def register_cached(service, server):
        request_cache = OrderedDict()
        lock = Lock()
        max_bytes = 256 << 20
        used = hits = calls = 0
        native = service.batch_render_rgb

        def render(request, context):
            nonlocal used, hits, calls
            if any(getattr(item.request, 'use_cuda_ipc', False) for item in request.items):
                return native(request, context)
            key = frame_key(request, context)
            if key is None:
                return native(request, context)
            with lock:
                calls += 1
                if key in request_cache:
                    hits += 1
                    request_cache.move_to_end(key)
                    result, _ = request_cache[key]
                    return result
            result = native(type(request).FromString(key[1]), context)
            if result.items and all(row.success for row in result.items):
                size = result.ByteSize() + len(key[1])
                with lock:
                    if size <= max_bytes and key not in request_cache:
                        while used + size > max_bytes:
                            used -= request_cache.popitem(last=False)[1][1]
                        request_cache[key] = (result, size)
                        used += size
                    if calls <= 5 or calls % 10 == 0:
                        print(f'scene-cache calls={calls} hits={hits} bytes={used}', flush=True)
            return result

        service.batch_render_rgb = render
        register(service, server)

    serve.add_SensorsimServiceServicer_to_server = register_cached
    serve.serve_grpc.main(args=sys.argv[1:], prog_name='alpagym-parallel-renderer')


if __name__ == '__main__':
    main()
