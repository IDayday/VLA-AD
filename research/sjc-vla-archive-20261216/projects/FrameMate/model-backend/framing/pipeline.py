"""Combine the two decisions for the same upright RGB frame."""

import os

import numpy as np


class Analyzer:
    def __init__(self, composition, scene, subject=None, boundary=None):
        self.boundary = boundary
        self.subject = subject
        self.composition = composition
        self.scene = scene

    def __call__(self, rgb: np.ndarray) -> dict:
        scene = self.scene(rgb)
        preferred = None
        if self.boundary is not None and scene.get("scene") not in (
            "night",
            "landscape",
        ):
            from .scene import quality_reason

            # Preserve the physical quality gate. Semantic abstentions can be
            # reconsidered only when the independently trained scope head agrees.
            if "reason" not in scene or quality_reason(rgb) is None:
                label, confidence, direction = self.boundary.predict(rgb)
                if label != "other" and confidence >= self.boundary.scope_threshold:
                    preferred = direction
                    if "reason" in scene:
                        scene = {"scene": label}
        if "reason" in scene:
            return {"status": "no_guidance", "reason": scene["reason"]}
        if preferred is not None:
            composition = self.composition(rgb, preferred_direction=preferred)
        elif self.subject is not None and scene["scene"] in ("portrait", "macro"):
            composition = self.composition(rgb, preferred_direction=self.subject(rgb))
        else:
            composition = self.composition(rgb)
        if composition is None:
            return {"status": "no_guidance", "reason": "low_confidence"}
        return {"status": "ok", "scene": scene["scene"], **composition}


def subject_mode(env):
    """Keep explicit historical experiment selections reproducible after B10 promotion."""
    if "FRAMEMATE_SUBJECT" in env:
        return env["FRAMEMATE_SUBJECT"]
    legacy = (
        "FRAMEMATE_COMPOSITION_RANKER",
        "FRAMEMATE_ALIGNMENT_CALIBRATION",
        "FRAMEMATE_SCENE_CALIBRATION",
    )
    return "baseline" if any(env.get(key) for key in legacy) else "reliable"


def build_analyzer() -> Analyzer:
    """Load and exercise both models on the inference worker before readiness."""
    import cv2
    import torch

    from .composition import CompositionModel
    from .scene import SceneModel

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    from .subject import SubjectGuide

    scene = SceneModel()
    mode = subject_mode(os.environ)
    boundary = None
    if mode == "reliable":
        from .boundary import BoundaryGuide, WEIGHTS

        boundary = BoundaryGuide(os.environ.get("FRAMEMATE_BOUNDARY_WEIGHTS", WEIGHTS))
    subject = (
        None
        if mode == "baseline"
        else SubjectGuide("subject" if boundary else mode, scene)
    )
    analyzer = Analyzer(CompositionModel(), scene, subject, boundary)
    rng = np.random.default_rng(0)
    for height, width in ((960, 1280), (1280, 960), (960, 960)):
        frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        # Warm composition even when scene recognition abstains on the synthetic frame.
        analyzer.composition(frame)
        analyzer.scene(frame)
        if boundary is not None:
            boundary.predict(frame)
        if subject is not None:
            subject(frame)
    torch.cuda.synchronize()
    return analyzer
