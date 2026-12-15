"""Read ReCogDrive's native patch grid and project NAVSIM ground points into it."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from vlm_extract import raw_log
from vlm_prefix import ReCogDrivePrefix, load_pixels


GRID = (16, 32)
CHANNELS = 1024
CALIB_SIZE = 28


def observed_camera(row):
    frame = raw_log(row['raw_path'])[row['frame_index']]
    if frame['token'] != row['token']:
        raise ValueError('Front camera and requested frame differ')
    camera = frame['cams']['CAM_F0']
    image = Path(row['sensor_root']) / camera['data_path']
    with Image.open(image) as opened:
        size = opened.size
    from_lidar = np.asarray(frame['lidar2ego'], dtype=np.float64)
    rotation = np.asarray(camera['sensor2lidar_rotation'], dtype=np.float64).T
    transform = rotation @ from_lidar[:3, :3].T
    offset = -transform @ from_lidar[:3, 3] - rotation @ camera['sensor2lidar_translation']
    intrinsics = np.asarray(camera['cam_intrinsic'], dtype=np.float64)
    distortion = np.asarray(camera['distortion'], dtype=np.float64)
    packed = np.concatenate((transform.flatten(), offset, intrinsics.flatten(), distortion, size)).astype(np.float32)
    if packed.shape != (CALIB_SIZE,) or not np.isfinite(packed).all() or np.linalg.det(transform) < .999:
        raise ValueError(f'Invalid CAM_F0 calibration at {row["token"]}')
    return image, packed


def camera_pixels(points, calibration):
    """Project batched ego-frame ground points with the declared Brown lens model."""
    batch = points.shape[0]
    target_shape = points.shape[1:-1]
    xy = points.float().reshape(batch, -1, 2)
    matrix = calibration[:, :9].reshape(batch, 3, 3).float()
    offset = calibration[:, 9:12].float()
    intrinsic = calibration[:, 12:21].reshape(batch, 3, 3).float()
    # The bookkeeping uses FP32 under the action head's mixed-precision autocast.
    with torch.autocast(device_type=points.device.type, enabled=False):
        camera = torch.bmm(xy, matrix[:, :, :2].transpose(1, 2)) + offset[:, None]
        depth = camera[..., 2]
        x, y = (camera[..., :2] / depth[..., None].clamp_min(.1)).clamp(-4., 4.).unbind(-1)
        k1, k2, p1, p2, k3 = calibration[:, 21:26].float().unbind(-1)
        r2 = x.square() + y.square()
        radial = 1. + r2 * (k1[:, None] + r2 * (k2[:, None] + r2 * k3[:, None]))
        dxy = torch.stack((
            x * radial + 2 * p1[:, None] * x * y + p2[:, None] * (r2 + 2 * x.square()),
            y * radial + p1[:, None] * (r2 + 2 * y.square()) + 2 * p2[:, None] * x * y,
        ), dim=-1)
        pixels = torch.bmm(dxy, intrinsic[:, :2, :2].transpose(1, 2)) + intrinsic[:, None, :2, 2]
        size = calibration[:, None, 26:28]
        # Restrict to positive-depth points inside the raw photo. The radius
        # guard excludes extrapolation into a fold of the Brown polynomial.
        visible = (depth > .1) & (r2 < 1.21) & ((pixels >= 0) & (pixels <= size-1)).all(-1)
    shape = (batch, *target_shape)
    return pixels.reshape(*shape, 2), visible.reshape(shape), depth.reshape(shape)


def sampling_grid(points, calibration):
    pixel, visible, _ = camera_pixels(points, calibration)
    size = calibration[:, 26:28].view(len(calibration), *([1]*(pixel.ndim-2)), 2)
    # Pixel-centre convention of torch.grid_sample with align_corners=False.
    return 2. * (pixel + .5) / size - 1., visible


def corridor_points(executed):
    """Three ground positions at each of the existing eight tracking timestamps."""
    yaw = executed[..., 2]
    normal = torch.stack((-yaw.sin(), yaw.cos()), dim=-1)
    offsets = executed.new_tensor([-.75, 0., .75])
    return executed[..., None, :2] + normal[..., None, :] * offsets[:, None]


class SpatialEncoder:
    def __init__(self, device='cuda:0'):
        self.device = torch.device(device)
        native = ReCogDrivePrefix(device)
        if native.model.select_layer != -1 or native.model.config.vision_config.hidden_size != CHANNELS:
            raise ValueError('Expected the released ReCogDrive final 1024-wide InternViT layer')
        self.tower = native.model.vision_model.eval()
        # Only the original vision tower is retained for the additional pass.

    @torch.inference_mode()
    def encode(self, image):
        pixels, (rows, cols) = load_pixels(image)
        if rows * cols <= 1 or pixels.shape != (rows * cols + 1, 3, 448, 448):
            raise ValueError('Expected standard spatial tiles with a global thumbnail')
        result = self.tower(pixel_values=pixels.to(self.device, torch.bfloat16),
                            output_hidden_states=False, return_dict=True).last_hidden_state
        if result.shape != (len(pixels), 1 + 32**2, CHANNELS):
            raise ValueError('InternViT patch geometry changed')
        tiled = result[:-1, 1:].reshape(rows, cols, 32, 32, CHANNELS)
        lattice = tiled.permute(4, 0, 2, 1, 3).reshape(1, CHANNELS, rows*32, cols*32)
        grid = F.adaptive_avg_pool2d(lattice.float(), GRID)[0].permute(1, 2, 0)
        return grid.to(torch.float16).cpu().numpy(), [rows, cols]
