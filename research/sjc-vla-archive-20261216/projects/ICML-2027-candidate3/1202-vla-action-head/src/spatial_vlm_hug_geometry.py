"""Original HUGSIM front pinhole geometry, expressed in the actor's ego coordinates."""

import numpy as np


def camera_calibration(env, image):
    intrinsic = env.cam_params["CAM_FRONT"]["intrinsic"]
    width, height = int(intrinsic["W"]), int(intrinsic["H"])
    if image.shape != (height, width, 3):
        raise ValueError("Front image does not match its rendered pinhole")
    k = np.array([
        [width / (2 * np.tan(intrinsic["fovx"] / 2)), 0, intrinsic["cx"]],
        [0, height / (2 * np.tan(intrinsic["fovy"] / 2)), intrinsic["cy"]],
        [0, 0, 1],
    ])
    # This is the exact CAM_FRONT branch of HUGSimEnv._get_obs.
    ego = env.ego
    c2w = ego @ env.cam_rect
    world_to_camera = np.linalg.inv(c2w)
    yaw = float(env.ego_box[-1])
    s, c = np.sin(yaw), np.cos(yaw)
    ego_to_world = np.array([[-s, -c, 0.], [0., 0., -1.], [c, -s, 0.]])
    # Renderer world axes are right/down/forward, while the policy is
    # forward/left/up. The renderer's origin lies on the camera-height plane.
    camera_height = float(env.ground_model[1])
    if not 0 < camera_height < 10:
        raise ValueError("Published reconstruction lacks a valid front camera height")
    origin = ego[:3, 3] + np.array([0., camera_height, 0.])
    rotation = world_to_camera[:3, :3] @ ego_to_world
    offset = (world_to_camera @ np.r_[origin, 1.])[:3]
    packed = np.r_[rotation.ravel(), offset, k.ravel(), np.zeros(5), width, height].astype(np.float32)
    if not np.isfinite(packed).all() or abs(np.linalg.det(rotation) - 1.) > 1e-8:
        raise ValueError("Front camera is not a finite proper projection")
    return packed, (k, c2w, ego_to_world, origin)


def renderer_check(calibration, geometry, actual):
    import cv2

    k, c2w, ego_to_world, origin = geometry
    actual_k, actual_c2w = actual
    if not (np.allclose(k, actual_k, rtol=1e-6, atol=1e-5)
            and np.allclose(c2w, actual_c2w, rtol=1e-6, atol=1e-5)):
        raise ValueError("Packed front calibration differs from the actual renderer")
    ground = np.array([[4., 0.], [8., -1.], [8., 0.], [8., 1.], [15., 0.]])
    world = ground @ ego_to_world[:, :2].T + origin
    w2c = np.linalg.inv(actual_c2w.astype(np.float64))
    rot = cv2.Rodrigues(w2c[:3, :3])[0]
    uv = cv2.projectPoints(world, rot, w2c[:3, 3], actual_k.astype(np.float64), None)[0][:, 0]
    xyz = ground @ calibration[:9].reshape(3, 3)[:, :2].T + calibration[9:12]
    local_uv = ((xyz[:, :2] / xyz[:, 2:]) @ calibration[12:21].reshape(3, 3)[:2, :2].T
                + calibration[12:21].reshape(3, 3)[:2, 2])
    error = float(np.abs(uv - local_uv).max())
    if not xyz[:, 2].min() > .1 or not uv[1, 0] > uv[2, 0] > uv[3, 0] or error > .005:
        raise ValueError("Rendered front projection failed depth, handedness or OpenCV parity")
    return {"max_error_pixels": error, "ground_uv": uv.tolist(), "ground_local_m": ground.tolist()}
