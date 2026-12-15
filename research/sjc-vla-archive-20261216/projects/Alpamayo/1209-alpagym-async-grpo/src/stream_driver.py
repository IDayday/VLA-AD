"""Overlap native single-session inference with node-local replay writes."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import json
import os
from pathlib import Path
import sys
from threading import BoundedSemaphore, Lock
import time
from uuid import UUID

import torch
from transformers.cache_utils import DynamicLayer

RELEASE = Path('/mnt/data/alpasim/0.197.0-ppu22/alpagym/releases/20261209-nurec-l3')
sys.path.insert(0, str(RELEASE))
from driver import DriverPolicy
from rollout_prefill import PrefixCache, VISION, input_cache_key, prefix_key, use_graph_decoder


class MemoryArchives:
    """Bound the native Driver's node-local replay bytes, with disk as overflow."""

    def __init__(self, limit):
        self.limit = limit
        self.open = {}
        self.used = 0

    def save(self, path, temporary, record):
        for old, (descriptor, size) in list(self.open.items()):
            if not old.exists():
                os.close(descriptor)
                self.used -= size
                del self.open[old]
        approximate = sum(k.nbytes + v.nbytes for k, v in record['pairs']) + 2 * 1024**2
        if self.used + approximate > self.limit or not hasattr(os, 'memfd_create'):
            return False
        fd = None
        transferred = False
        try:
            fd = os.memfd_create('alpagym-replay', os.MFD_CLOEXEC)
            with os.fdopen(fd, 'wb', closefd=False) as archive:
                torch.save(record, archive)
            size = os.fstat(fd).st_size
            if self.used + size > self.limit:
                return False
            temporary.symlink_to(f'/proc/{os.getpid()}/fd/{fd}')
            temporary.replace(path)
            self.open[path] = fd, size
            self.used += size
            transferred = True
            return True
        except (OSError, RuntimeError):
            temporary.unlink(missing_ok=True)
            return False
        finally:
            if fd is not None and not transferred:
                os.close(fd)


class ReplayWriter:
    def __init__(self, root, *, workers=1, trace_name="inference.jsonl"):
        self.root = root
        self.trace_path = root / trace_name
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.capacity = BoundedSemaphore(2 * workers)
        self.lock = Lock()
        self.pending = {}
        mib = int(os.environ.get('ALPAGYM_MEMFD_REPLAY_MIB', '0'))
        if mib and workers != 1:
            raise ValueError('Memory archives use the single native Driver writer')
        self.memory_archives = MemoryArchives(mib * 1024**2) if mib else None

    def save(self, path, record, metric, ready_event):
        if ready_event is not None:
            pending_copy = time.monotonic()
            ready_event.synchronize()
            metric["device_copy_wait_s"] = time.monotonic() - pending_copy
        begin = time.monotonic()
        metric['replay_started_at'] = time.time()
        temporary = path.with_suffix('.part')
        in_memory = self.memory_archives is not None and self.memory_archives.save(path, temporary, record)
        if not in_memory:
            torch.save(record, temporary)
            temporary.replace(path)
        metric.update(replay_s=time.monotonic() - begin, replay_finished_at=time.time(), replay_bytes=path.stat().st_size,
                      replay_storage='memory' if in_memory else 'file')
        with self.trace_path.open('a') as log:
            log.write(json.dumps(metric) + '\n')

    def submit(self, session, stamp, record, inference_s, extra, *, replay_root=None, ready_event=None):
        directory = (self.root if replay_root is None else replay_root) / session
        directory.mkdir(exist_ok=True)
        path = directory / f'{stamp}.pt'
        requested_at = time.time()
        self.capacity.acquire()
        try:
            with self.lock:
                pending = self.pending.setdefault(session, {})
                if path in pending or path.exists():
                    raise ValueError('Duplicate decision')
                pending[path] = self.executor.submit(self.save, path, record, {
                    'started_at': requested_at - inference_s, 'session': session, 'stamp': stamp,
                    'version': record['version'], 'inference_s': inference_s,
                    'write_queue_wait_s': time.time() - requested_at,
                    **extra,
                }, ready_event)
        except BaseException:
            self.capacity.release()
            raise
        pending[path].add_done_callback(lambda _: self.capacity.release())

    def flush(self, session):
        with self.lock:
            entries = self.pending.pop(session, {})
        for future in entries.values():
            future.result()


class ReplayCacheCopy:
    def __init__(self, fallback):
        self.fallback = fallback
        self.stream = torch.cuda.Stream()
        self.ready = None
        self.static_cache_type = None
        self.reading_static = False

    def copy(self, tensor):
        snapshot = torch.empty_like(tensor, device="cpu", pin_memory=True)
        snapshot.copy_(tensor.detach(), non_blocking=True)
        tensor.record_stream(self.stream)
        return snapshot

    def capture(self, cache):
        self.reading_static = type(cache) is self.static_cache_type and cache.frozen
        if not self.reading_static and not all(type(layer) is DynamicLayer and layer.is_initialized for layer in cache.layers):
            return self.fallback(cache)
        producer = torch.cuda.current_stream()
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(producer)
            pairs = [(self.copy(layer.keys), self.copy(layer.values)) for layer in cache.layers]
            self.ready = torch.cuda.Event()
            self.ready.record(self.stream)
        return pairs

    def start_prediction(self):
        # The next graph can overwrite its cache buffers. Let any pending D2H
        # read finish first while preserving overlap with this prediction's CPU work.
        if self.reading_static and self.ready is not None:
            torch.cuda.current_stream().wait_event(self.ready)
        self.ready = None
        self.reading_static = False


def main():
    from alpasim_driver.main import EgoDriverService, main as serve

    initialize = EgoDriverService.__init__
    run = EgoDriverService._run_batch
    close = EgoDriverService.close_session

    profile = os.environ.get("ALPAGYM_PROFILE_DRIVER") == "1"
    input_capacity = int(os.environ.get("ALPAGYM_DRIVER_INPUT_CACHE_ENTRIES", "0"))
    resize_capacity = int(os.environ.get("ALPAGYM_DRIVER_RESIZE_CACHE_ENTRIES", "0"))
    resize_on_device = os.environ.get("ALPAGYM_DRIVER_RESIZE_DEVICE") == "ppu"
    batch_vision = os.environ.get("ALPAGYM_BATCH_DRIVER_VISION") == "1"
    graph_decode = os.environ.get("ALPAGYM_DRIVER_DECODE_GRAPH") == "1"
    compile_decode = os.environ.get("ALPAGYM_DRIVER_DECODE_COMPILE") == "1"
    graph_cached_prefix = os.environ.get("ALPAGYM_DRIVER_DECODE_CACHED_PREFIX") == "1"
    vision_capacity = int(os.environ.get("ALPAGYM_DRIVER_VISION_CACHE_FRAMES", "0"))
    overlap_driver_copy = os.environ.get("ALPAGYM_OVERLAP_DRIVER_REPLAY_COPY") == "1"

    def setup(service, cfg):
        initialize(service, cfg)
        service._policy = DriverPolicy(service._model._model)
        service._replay_copy = None
        if overlap_driver_copy:
            import policies
            service._replay_copy = ReplayCacheCopy(policies.cache_pairs)
            policies.cache_pairs = service._replay_copy.capture
        service._writer = ReplayWriter(service._policy.out)
        entries = int(os.environ.get('ALPAGYM_PREFIX_CACHE_ENTRIES', 0))
        service._prefix = PrefixCache(entries) if entries > 0 else None
        model = service._model
        full = service._policy.full
        if graph_decode:
            from alpamayo2_edge.accel import AccelConfig, enable_acceleration
            from alpamayo2_edge.accel.decode import FlashKVCache

            decoder = enable_acceleration(full, AccelConfig(parts=('decode',), attention='sdpa', compile=compile_decode,
                                                           mode='compile' if compile_decode else 'tuned'))
            if 'decode' not in decoder.describe()['parts']:
                raise RuntimeError('Upstream decoder could not install on this PPU')
            if graph_cached_prefix:
                service._prefix.decode_prefill = use_graph_decoder(decoder.accelerators[0])
            if service._replay_copy is not None:
                service._replay_copy.static_cache_type = FlashKVCache
            accelerated_generate = full._generate_with_shared_prefill

            @wraps(accelerated_generate)
            def generate_with_graph(*args, **kwargs):
                output = accelerated_generate(*args, **kwargs)
                service._timings['driver_graph_decode'] = int(isinstance(output.past_key_values, FlashKVCache))
                return output

            full._generate_with_shared_prefill = generate_with_graph
        service._vision_cache = None
        if batch_vision or vision_capacity:
            from vision_batch import VisionFrameCache, install_vision_batching

            visual_model = full.vlm.model
            if batch_vision:
                install_vision_batching(visual_model.visual)
            if vision_capacity:
                service._vision_cache = VisionFrameCache(visual_model, vision_capacity)
                tokenize = model._helper._tokenize_messages

                def tokenize_with_frame_keys(messages, *args, **kwargs):
                    service._vision_cache.set_images(messages)
                    return tokenize(messages, *args, **kwargs)

                model._helper._tokenize_messages = tokenize_with_frame_keys
        if profile or resize_capacity or resize_on_device:
            resized = OrderedDict()
            resize = model._helper.resize

            def resize_frame(frame, size, *args, **kwargs):
                start = time.monotonic()
                key = None
                if resize_capacity and isinstance(frame, torch.Tensor) and frame.device.type == "cpu":
                    options = [(name, type(value).__qualname__, repr(value)) for name, value in sorted(kwargs.items())]
                    key = input_cache_key({"frame": frame, "size": size, "args": repr(args), "options": options})
                cached = key is not None and key in resized
                if cached:
                    result = resized[key].clone()
                    resized.move_to_end(key)
                else:
                    source = frame.to(model._device) if resize_on_device and isinstance(frame, torch.Tensor) else frame
                    result = resize(source, size, *args, **kwargs)
                    if key is not None:
                        resized[key] = result.clone()
                        if len(resized) > resize_capacity:
                            resized.popitem(last=False)
                if key is not None:
                    service._timings["resize_cache_hits"] = service._timings.get("resize_cache_hits", 0) + int(cached)
                    service._timings["resize_cache_requests"] = service._timings.get("resize_cache_requests", 0) + 1
                if profile:
                    service._timings["image_resize_s"] = service._timings.get("image_resize_s", 0.) + time.monotonic() - start
                return result

            model._helper.resize = resize_frame
        if input_capacity:
            entries = OrderedDict()
            prepare = model._helper.prepare_model_inputs

            def prepare_inputs(data, config, tokenizer, *, processor=None):
                if not service._first_decision:
                    return prepare(data, config, tokenizer, processor=processor)
                key = input_cache_key(data)
                service._input_key = key
                if key is None:
                    return prepare(data, config, tokenizer, processor=processor)
                found = key in entries
                service._timings["input_cache_hit"] = int(found)
                if not found:
                    entries[key] = prepare(data, config, tokenizer, processor=processor)
                entries.move_to_end(key)
                if len(entries) > input_capacity:
                    entries.popitem(last=False)
                return entries[key]

            model._helper.prepare_model_inputs = prepare_inputs
        if profile:
            def timed(name, function):
                def invoke(*args, **kwargs):
                    start = time.monotonic()
                    result = function(*args, **kwargs)
                    service._timings[name] = time.monotonic() - start
                    return result
                return invoke

            service._prepare_camera_images = timed("camera_history_s", service._prepare_camera_images)
            model._prepare_sample = timed("prepare_sample_s", model._prepare_sample)
            model._helper.prepare_model_inputs = timed("prepare_model_inputs_s", model._helper.prepare_model_inputs)
            model._helper._normalize_patches = timed("normalize_patches_s", model._helper._normalize_patches)
            model._helper.to_device = timed("input_transfer_s", model._helper.to_device)
            full._sample_actions = timed("expert_and_replay_copy_s", full._sample_actions)
            full.vlm.model.get_image_features = timed("vision_features_s", full.vlm.model.get_image_features)
            language = full.vlm.model.language_model
            native_language = language.forward

            @wraps(native_language)
            def language_forward(*args, **kwargs):
                tokens = kwargs.get('input_ids')
                if tokens is None:
                    tokens = kwargs.get('inputs_embeds')
                field = 'vlm_prompt_host_s' if tokens is not None and tokens.shape[1] > 1 else 'vlm_decode_host_s'
                start = time.monotonic()
                result = native_language(*args, **kwargs)
                service._timings[field] = service._timings.get(field, 0.) + time.monotonic() - start
                if field == 'vlm_decode_host_s':
                    service._timings['vlm_decode_calls'] = service._timings.get('vlm_decode_calls', 0) + 1
                return result

            language.forward = language_forward
        if service._prefix is not None:
            native_generate = full._generate_with_shared_prefill

            def generate(tokenized_data, generation_config, n_samples_total, **kwargs):
                ids = tokenized_data['input_ids']
                if not service._first_decision or ids.shape[0] != 1 or n_samples_total != 1:
                    return native_generate(tokenized_data, generation_config, n_samples_total, **kwargs)
                key = service._input_key or prefix_key(tokenized_data, ids.shape[-1])
                visual_sizes = {k: [tokenized_data[k].shape[0]] for k in VISION if k in tokenized_data}
                return service._prefix.generate(full.vlm, tokenized_data, generation_config, [key], visual_sizes, **kwargs)

            full._generate_with_shared_prefill = generate
        if profile:
            full._generate_with_shared_prefill = timed("vlm_generation_s", full._generate_with_shared_prefill)

    def predict(service, jobs):
        (job,) = jobs
        policy = service._policy
        tick = time.monotonic()
        with policy.lock:
            policy.refresh()
            service._timings = {"refresh_seconds": time.monotonic() - tick} if profile else {}
            service._first_decision = job.session.inference_count == 0
            service._input_key = None
            if service._replay_copy is not None:
                service._replay_copy.start_prediction()
            vision = service._vision_cache
            if vision is not None:
                vision.keys = ()
                vision.hits = vision.requests = 0
            policy.saved = None
            if service._prefix is not None:
                service._prefix.metrics = dict(prefix_hits=0, prefix_requests=1)
            output = run(service, jobs)
            record, policy.saved = policy.saved, None
            if record is None:
                raise RuntimeError('Executed decision missing policy replay')
            record.update(scope=policy.scope, model=policy.model, version=policy.version, signature=policy.sig)
            metrics = dict(service._prefix.metrics) if service._prefix is not None else {}
            if profile or input_capacity or resize_capacity or graph_decode:
                metrics.update(service._timings)
            if vision is not None:
                metrics.update(vision_cache_hits=vision.hits, vision_cache_requests=vision.requests)
            ready = service._replay_copy.ready if service._replay_copy is not None else None
        service._writer.submit(str(UUID(job.session_id)), job.timestamp_us, record, time.monotonic() - tick,
                               metrics, ready_event=ready)
        return output

    def finish_session(service, request, context):
        service._writer.flush(str(UUID(request.session_uuid)))
        return close(service, request, context)

    EgoDriverService.__init__ = setup
    EgoDriverService._run_batch = predict
    EgoDriverService.close_session = finish_session
    serve()


if __name__ == '__main__':
    main()
