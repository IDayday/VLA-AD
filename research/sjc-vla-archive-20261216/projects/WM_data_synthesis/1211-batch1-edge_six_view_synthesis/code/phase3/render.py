"""Request single-frame Harmonizer for every AlpaSim camera and audit native outputs."""
from collections import Counter
from hashlib import file_digest
import os
from pathlib import Path
import sys
import threading

from slang_ppu import enable_slangtorch_ppu

enable_slangtorch_ppu(Path(os.environ['SLANGC_PATH']))
import torch
from PIL import Image
from alpasim_rpc import with_alpasim_service
from nurec.grpc import serve
from nurec.grpc.nvjpeg_batch_encoder import NvjpegBatchEncoder
from nurec.grpc.protos.sensorsim_pb2 import DESCRIPTOR
from nurec.harmonizer.model import NonTemporalHarmonizerModelTraced

# This PPU environment lacks the Transformer Engine RMSNorm symbol used in the JIT file.
if not hasattr(torch.ops.tex_ts, 'rmsnorm_fwd_inf_ts'):
    library = torch.library.Library('tex_ts', 'FRAGMENT')
    library.define('rmsnorm_fwd_inf_ts(Tensor input, Tensor weight, float eps, int sm_margin, bool zero_centered_gamma) -> Tensor')

    def rms_norm(x, weight, eps, sm_margin, zero_centered_gamma):
        values = x.float()
        scale = weight.float() + int(zero_centered_gamma)
        return (torch.nn.functional.rms_norm(values, (values.shape[-1],), scale, eps)).to(x.dtype)

    library.impl('rmsnorm_fwd_inf_ts', rms_norm, 'CompositeExplicitAutograd')


def load_model(self):
    path = Path(self.cache_dir) / self.model_filename
    with path.open('rb') as stream:
        checksum = file_digest(stream, 'sha256').hexdigest()
    if checksum != 'ece8e2daa914e8c2a027a2da94e0eb2064491d5b3fd8514009fae9a442e06e90':
        raise ValueError(f'Unexpected Harmonizer file {checksum}')
    print('WEIGHTS', checksum, flush=True)
    return torch.jit.load(str(path)).eval().cuda()


def verify_shape(self):
    with torch.no_grad(), torch.jit.optimized_execution(False):
        probe = torch.zeros((1, 3, 1, *self.model_resolution), device='cuda')
        response = self.model(probe)
        if probe.shape != response.shape or not response.isfinite().all():
            raise ValueError('Harmonizer failed its single-frame preflight')
        self.needs_temporal_dim = True
        print('HARMONIZER_READY', list(response.shape), flush=True)


service = serve.SensorSimService
render_item = service._render_single_camera_raster_for_batch
transform = service._maybe_apply_harmonizer
encoder = NvjpegBatchEncoder.encode
current = threading.local()
out = Path(os.environ['WM_GA2_RUN'])
counts = Counter()


def render_camera(self, backend, item, *args, **kwargs):
    current.camera = item.camera_name
    item.request.apply_harmonizer = True
    return render_item(self, backend, item, *args, **kwargs)


def harmonize(self, pixels, size, request, *args, **kwargs):
    if not self.harmonizer_enabled or not request.apply_harmonizer:
        raise RuntimeError('Harmonizer was not requested')
    with torch.jit.optimized_execution(False):
        result = transform(self, pixels, size, request, *args, **kwargs)
    difference = (result.float() - pixels.float()).abs().mean().item()
    if not 0 < difference < 1:
        raise RuntimeError(f'Invalid mean absolute pixel change {difference}')
    cam = current.camera
    index = counts[cam]
    counts[cam] += 1
    if index in (22, 32, 42, 52, 72) and cam in ('camera_front_tele_30fov', 'camera_front_wide_120fov', 'camera_cross_right_120fov'):
        paired = torch.cat([pixels, result], dim=1)
        image = Image.fromarray((paired * 255).round().clamp(0,255).byte().cpu().numpy())
        image.save(out / f'{cam}-{index:02d}.png')
    print('PROCESSED', cam, index, request.frame_end_us, difference, flush=True)
    return result


def encode(self, images, quality):
    if images:
        torch.cuda.current_stream(images[0].device).synchronize()
    return encoder(self, images, quality)


NonTemporalHarmonizerModelTraced._load_pretrained_model = load_model
NonTemporalHarmonizerModelTraced._detect_needs_temporal_dim = verify_shape
NvjpegBatchEncoder.encode = encode
service._render_single_camera_raster_for_batch = render_camera
service._maybe_apply_harmonizer = harmonize
serve.add_SensorsimServiceServicer_to_server = with_alpasim_service(
    serve.add_SensorsimServiceServicer_to_server, DESCRIPTOR)
serve.serve_grpc.main(args=sys.argv[1:], prog_name='serve-alpasim')
